// Wave-67B Track 2 CPU-only verification test suite (0% GPU, pure LF).
// Tests nefon/include/nemochonk_lazy_norm_plan.hpp (Opus #19 Invention 5A):
//   1. norm_order_free: 100 random tile arrival permutations for dim=3072 (24 tiles x 128)
//      produce bit-identical (0 ULP) int64 fixed-point sums and final RMS; also verifies
//      overflow/NaN/Inf/negative guards and demonstrates float atomic order-dependence.
//   2. norm_commutes: standard W(RMSNorm(x)) vs LazyNorm (2^-e FP16 prescale + int64 tile sum
//      + postscale) over 32 synthetic GDP blocks spanning 1e-3 to 1e+3 -> max rel error
//      <= 1e-3 (FP16) and <= 1e-5 (FP32), zero mantissa-bit loss under power-of-2 prescale,
//      and FP16 massive-activation overflow protection.
//   3. DP Region Partitioner: realistic 12-stage GDP+MoE block (mixed 48-VGPR norms/elwise and
//      128-VGPR GEMMs) strictly beats both 1-megakernel and 12-separate-dispatches, matches
//      brute-force optimum over all 2048 partitions, respects max_region_vgpr <= 144 and
//      max_region_lds <= 65536, and rejects reversed dependencies / cap violations / slots <= w.
//   4. numbered_progress: 200 random stage graphs with overtaking w verify 0 deadlocks when
//      slots > w, detect deadlocks on reversed numbering (incl. Lean counterexample), and
//      verify the partitioned 12-stage plan directly.

#include "nemochonk_lazy_norm_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace hf::nemochonk::lazy_norm;

namespace {

int g_pass = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        std::abort();
    }
    ++g_pass;
}

#define CHECK(cond) check((cond), #cond, __LINE__)

// Portable IEEE-754 binary32 -> binary16 (round-to-nearest-even).
uint16_t f32_to_f16_bits(float v) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &v, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000U);
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127;
    const uint32_t mant = x & 0x007FFFFFU;

    if (exp == 128) {
        // Inf or NaN
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00U);
        }
        return static_cast<uint16_t>(sign | 0x7C00U | (mant >> 13) | 1U);
    }
    if (exp > 15) {
        // Overflow -> Inf
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exp >= -14) {
        // Normal FP16
        const uint32_t round_bit = 0x00001000U;
        const uint32_t sticky = mant & 0x00000FFFU;
        const uint32_t half_mant = mant >> 13;
        uint32_t rounded = half_mant;
        if ((mant & round_bit) != 0U && (sticky != 0U || (half_mant & 1U) != 0U)) {
            ++rounded;
        }
        int32_t h_exp = exp + 15;
        if (rounded == 0x400U) {
            rounded = 0;
            ++h_exp;
            if (h_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00U);
            }
        }
        return static_cast<uint16_t>(sign | (static_cast<uint16_t>(h_exp) << 10) |
                                     static_cast<uint16_t>(rounded));
    }
    if (exp >= -25) {
        // Subnormal FP16 (including rounding up to smallest normal)
        const uint32_t full_mant = mant | 0x00800000U;
        const int shift = -1 - exp;  // 13 .. 24
        const uint32_t shifted = full_mant >> shift;
        const uint32_t rem_mask = (1U << shift) - 1U;
        const uint32_t rem = full_mant & rem_mask;
        const uint32_t half = 1U << (shift - 1);
        uint32_t rounded = shifted;
        if (rem > half || (rem == half && (shifted & 1U) != 0U)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(rounded));
    }
    return sign;
}

// Portable IEEE-754 binary16 -> binary32.
float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400U) == 0U) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | (static_cast<uint32_t>(exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

float round_fp16(float v) noexcept {
    return f16_bits_to_f32(f32_to_f16_bits(v));
}

uint64_t double_bits(double v) noexcept {
    uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

uint32_t float_bits(float v) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// ---------------------------------------------------------------------------
// Test 1: norm_order_free
// ---------------------------------------------------------------------------
void test_norm_order_free() {
    constexpr int kDim = kDefaultDim;      // 3072
    constexpr int kTile = kDefaultTileWidth;  // 128
    constexpr int kNumTiles = kDim / kTile;   // 24
    constexpr float kEps = 1e-5f;
    constexpr int kPerms = 100;

    std::mt19937 rng(0x5A011900U);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build a realistic residual vector with varying tile energies (including outliers).
    std::vector<float> x(static_cast<size_t>(kDim));
    for (int t = 0; t < kNumTiles; ++t) {
        const float tile_gain = (t == 0 || t == 11) ? 8.0f : (t % 3 == 0 ? 0.1f : 1.0f);
        for (int i = 0; i < kTile; ++i) {
            x[static_cast<size_t>(t * kTile + i)] = nd(rng) * tile_gain;
        }
    }

    // Prescale x into safe FP16 range.
    double x_ss = 0.0;
    for (float v : x) {
        x_ss += static_cast<double>(v) * static_cast<double>(v);
    }
    const float rms_est = static_cast<float>(std::sqrt(x_ss / kDim + kEps));
    const int e = choose_prescale_exp(rms_est);
    const float ps = prescale_factor(e);

    std::vector<float> y(static_cast<size_t>(kDim));
    for (int i = 0; i < kDim; ++i) {
        y[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] * ps;
    }

    std::array<float, kNumTiles> tile_ss{};
    for (int t = 0; t < kNumTiles; ++t) {
        tile_ss[static_cast<size_t>(t)] =
            compute_tile_ss_fp32(&y[static_cast<size_t>(t * kTile)], kTile);
    }

    // Verify both Q39.24 and Q20.43 fixed-point formats are bit-identical across 100 permutations.
    for (int frac : {kFixedFracBitsQ24, kFixedFracBitsQ43}) {
        FixedNormAccumulator ref_acc(frac);
        for (int t = 0; t < kNumTiles; ++t) {
            ref_acc.add_tile_ss(static_cast<double>(tile_ss[static_cast<size_t>(t)]));
        }
        CHECK(ref_acc.is_exact_and_valid());
        const int64_t ref_sum = ref_acc.sum;
        const double ref_rms = ref_acc.to_rms(e, kDim, kEps);
        const uint64_t ref_rms_bits = double_bits(ref_rms);

        std::vector<int> perm(kNumTiles);
        std::iota(perm.begin(), perm.end(), 0);
        for (int p = 0; p < kPerms; ++p) {
            std::shuffle(perm.begin(), perm.end(), rng);
            FixedNormAccumulator acc(frac);
            for (int t : perm) {
                acc.add_tile_ss(static_cast<double>(tile_ss[static_cast<size_t>(t)]));
            }
            CHECK(acc.is_exact_and_valid());
            CHECK(acc.sum == ref_sum);
            CHECK(double_bits(acc.to_rms(e, kDim, kEps)) == ref_rms_bits);
        }
    }

    // Verify float atomic order-dependence counterexample (Opus #19 GB check).
    {
        std::vector<uint32_t> fp32_bit_patterns;
        std::vector<int> perm(kNumTiles);
        std::iota(perm.begin(), perm.end(), 0);
        for (int p = 0; p < kPerms; ++p) {
            std::shuffle(perm.begin(), perm.end(), rng);
            float fsum = 0.0f;
            for (int t : perm) {
                fsum += tile_ss[static_cast<size_t>(t)];
            }
            fp32_bit_patterns.push_back(float_bits(fsum));
        }
        std::sort(fp32_bit_patterns.begin(), fp32_bit_patterns.end());
        const auto uniq = std::unique(fp32_bit_patterns.begin(), fp32_bit_patterns.end());
        const size_t distinct_fp32_sums =
            static_cast<size_t>(std::distance(fp32_bit_patterns.begin(), uniq));
        CHECK(distinct_fp32_sums > 1);
    }

    // Verify overflow, NaN, Inf, and negative guards remain safe and order-independent.
    {
        const double q_nan = std::numeric_limits<double>::quiet_NaN();
        const double p_inf = std::numeric_limits<double>::infinity();
        const double huge = 1e20;
        const std::array<double, 5> bad_tiles = {10.0, huge, q_nan, p_inf, -5.0};

        FixedNormAccumulator ref_bad(kFixedFracBitsQ24);
        for (double v : bad_tiles) {
            ref_bad.add_tile_ss(v);
        }
        CHECK(ref_bad.overflow);
        CHECK(ref_bad.invalid);
        CHECK(!ref_bad.is_exact_and_valid());
        CHECK(ref_bad.sum == (std::numeric_limits<int64_t>::max)());
        CHECK(ref_bad.to_rms(0, kDim, kEps) == 0.0);

        std::vector<int> perm(bad_tiles.size());
        std::iota(perm.begin(), perm.end(), 0);
        for (int p = 0; p < 32; ++p) {
            std::shuffle(perm.begin(), perm.end(), rng);
            FixedNormAccumulator acc(kFixedFracBitsQ24);
            for (int idx : perm) {
                acc.add_tile_ss(bad_tiles[static_cast<size_t>(idx)]);
            }
            CHECK(acc.sum == ref_bad.sum);
            CHECK(acc.overflow == ref_bad.overflow);
            CHECK(acc.invalid == ref_bad.invalid);
        }

        // Accumulator saturation when individual tiles fit (< 2^62) but their sum exceeds INT64_MAX.
        FixedNormAccumulator sat_acc(kFixedFracBitsQ43);
        sat_acc.add_tile_ss(400000.0);  // ~3.52e18 < 2^62
        CHECK(sat_acc.is_exact_and_valid());
        sat_acc.add_tile_ss(400000.0);  // ~7.04e18 < INT64_MAX
        CHECK(sat_acc.is_exact_and_valid());
        sat_acc.add_tile_ss(400000.0);  // ~1.06e19 > INT64_MAX -> saturates
        CHECK(sat_acc.overflow);
        CHECK(!sat_acc.invalid);
        CHECK(sat_acc.sum == (std::numeric_limits<int64_t>::max)());
    }

    std::printf("[PASS] Test 1 (norm_order_free): 100 perms bit-identical (Q24 & Q43, dim=3072)\n");
}

// ---------------------------------------------------------------------------
// Test 2: norm_commutes
// ---------------------------------------------------------------------------
void test_norm_commutes() {
    constexpr int kBlocks = 32;
    constexpr int kDim = 3072;
    constexpr int kTile = 128;
    constexpr int kOutDim = 16;
    constexpr float kEps = 1e-5f;

    std::mt19937 rng(0x5A021900U);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    double max_rel_err_fp32 = 0.0;
    double max_rel_err_fp16 = 0.0;

    // 32 synthetic GDP blocks spanning RMS scales logarithmically from 1e-3 to 1e+3.
    for (int blk = 0; blk < kBlocks; ++blk) {
        const double log10_scale =
            -3.0 + (6.0 * static_cast<double>(blk)) / static_cast<double>(kBlocks - 1);
        const float block_scale = static_cast<float>(std::pow(10.0, log10_scale));

        std::vector<float> x(kDim);
        double true_ss = 0.0;
        for (int i = 0; i < kDim; ++i) {
            const float val = nd(rng) * block_scale;
            x[static_cast<size_t>(i)] = val;
            true_ss += static_cast<double>(val) * static_cast<double>(val);
        }
        const double true_rms = std::sqrt(true_ss / kDim + static_cast<double>(kEps));

        // Previous step RMS estimate perturbed by up to 2x.
        const float prev_rms_est = static_cast<float>(true_rms * (blk % 2 == 0 ? 0.7 : 1.4));
        const int e = choose_prescale_exp(prev_rms_est);
        const float ps = prescale_factor(e);
        const float scaled_rms_est = prev_rms_est * ps;
        if (prev_rms_est < kSafeFp16RangeLo || prev_rms_est > kSafeFp16RangeHi) {
            CHECK(scaled_rms_est >= kSafeFp16RangeLo && scaled_rms_est <= kSafeFp16RangeHi);
        }

        // Random projection matrix W (kOutDim x kDim).
        std::vector<float> w(static_cast<size_t>(kOutDim * kDim));
        for (float& wi : w) {
            wi = nd(rng) * 0.02f;
        }

        // Reference: standard W(RMSNorm(x)) in FP64.
        std::vector<double> ref_out(kOutDim, 0.0);
        double ref_norm_sq = 0.0;
        for (int o = 0; o < kOutDim; ++o) {
            double acc = 0.0;
            const float* row = &w[static_cast<size_t>(o * kDim)];
            for (int i = 0; i < kDim; ++i) {
                const double xn = static_cast<double>(x[static_cast<size_t>(i)]) / true_rms;
                acc += static_cast<double>(row[i]) * xn;
            }
            ref_out[static_cast<size_t>(o)] = acc;
            ref_norm_sq += acc * acc;
        }
        const double ref_norm = std::sqrt(ref_norm_sq);

        // FP32 LazyNorm path: y = 2^-e * x -> int64 tile sum -> W(y) -> postscale.
        std::vector<float> y_f32(kDim);
        for (int i = 0; i < kDim; ++i) {
            y_f32[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] * ps;
        }
        FixedNormAccumulator acc_f32(kFixedFracBitsQ24);
        for (int t = 0; t < kDim; t += kTile) {
            acc_f32.add_tile_elements(&y_f32[static_cast<size_t>(t)], kTile);
        }
        CHECK(acc_f32.is_exact_and_valid());
        const double ss_f32 = acc_f32.to_double();

        double err_sq_f32 = 0.0;
        for (int o = 0; o < kOutDim; ++o) {
            float raw = 0.0f;
            const float* row = &w[static_cast<size_t>(o * kDim)];
            for (int i = 0; i < kDim; ++i) {
                raw += row[i] * y_f32[static_cast<size_t>(i)];
            }
            const float got = lazy_norm_postscale(raw, e, ss_f32, kDim, kEps);
            const double diff = static_cast<double>(got) - ref_out[static_cast<size_t>(o)];
            err_sq_f32 += diff * diff;
        }
        const double rel_f32 = std::sqrt(err_sq_f32) / ref_norm;
        if (rel_f32 > max_rel_err_fp32) {
            max_rel_err_fp32 = rel_f32;
        }

        // FP16 LazyNorm path: y_h = fp16(2^-e * x) -> int64 tile sum -> W(y_h) -> postscale.
        // Zero mantissa-bit loss: verify normal FP16 entries match bit-for-bit after unscaling.
        std::vector<float> y_f16(kDim);
        for (int i = 0; i < kDim; ++i) {
            y_f16[static_cast<size_t>(i)] = round_fp16(x[static_cast<size_t>(i)] * ps);
            // Check exact mantissa preservation when both x and scaled x are normal FP16.
            const float orig_h = round_fp16(x[static_cast<size_t>(i)]);
            const float abs_x = std::fabs(x[static_cast<size_t>(i)]);
            const float abs_y = std::fabs(y_f16[static_cast<size_t>(i)]);
            if (std::isfinite(orig_h) && abs_x >= 6.2e-5f && abs_x <= 60000.0f &&
                abs_y >= 6.2e-5f && abs_y <= 60000.0f) {
                const float unscaled = y_f16[static_cast<size_t>(i)] * unscale_factor(e);
                CHECK(float_bits(unscaled) == float_bits(orig_h));
            }
        }
        FixedNormAccumulator acc_f16(kFixedFracBitsQ24);
        for (int t = 0; t < kDim; t += kTile) {
            acc_f16.add_tile_elements(&y_f16[static_cast<size_t>(t)], kTile);
        }
        CHECK(acc_f16.is_exact_and_valid());
        const double ss_f16 = acc_f16.to_double();

        double err_sq_f16 = 0.0;
        for (int o = 0; o < kOutDim; ++o) {
            float raw = 0.0f;
            const float* row = &w[static_cast<size_t>(o * kDim)];
            for (int i = 0; i < kDim; ++i) {
                raw += row[i] * y_f16[static_cast<size_t>(i)];
            }
            const float got = lazy_norm_postscale(raw, e, ss_f16, kDim, kEps);
            const double diff = static_cast<double>(got) - ref_out[static_cast<size_t>(o)];
            err_sq_f16 += diff * diff;
        }
        const double rel_f16 = std::sqrt(err_sq_f16) / ref_norm;
        if (rel_f16 > max_rel_err_fp16) {
            max_rel_err_fp16 = rel_f16;
        }
    }

    CHECK(max_rel_err_fp32 <= 1e-5);
    CHECK(max_rel_err_fp16 <= 1e-3);

    // Verify massive activations (9000, -7000, 8000) overflow FP16 without prescale,
    // and stay completely finite with power-of-2 prescale (Opus #19 GB check).
    {
        std::vector<float> xm(kDim);
        for (float& v : xm) {
            v = nd(rng);
        }
        xm[7] = 9000.0f;
        xm[900] = -7000.0f;
        xm[2100] = 8000.0f;
        std::vector<float> wm(kDim);
        for (float& v : wm) {
            v = nd(rng) * 0.02f;
        }
        wm[7] = 4.0f;
        wm[900] = -4.0f;
        wm[2100] = 4.0f;

        float acc_unscaled = 0.0f;
        bool saw_inf_unscaled = false;
        for (int i = 0; i < kDim; ++i) {
            acc_unscaled = round_fp16(acc_unscaled + round_fp16(wm[static_cast<size_t>(i)] * xm[static_cast<size_t>(i)]));
            if (!std::isfinite(acc_unscaled)) {
                saw_inf_unscaled = true;
            }
        }
        CHECK(saw_inf_unscaled);

        const int em = choose_prescale_exp(250.0f);  // 2^-7 = 1/128
        const float psm = prescale_factor(em);
        float acc_prescaled = 0.0f;
        bool saw_inf_prescaled = false;
        for (int i = 0; i < kDim; ++i) {
            acc_prescaled = round_fp16(
                acc_prescaled +
                round_fp16(wm[static_cast<size_t>(i)] * xm[static_cast<size_t>(i)] * psm));
            if (!std::isfinite(acc_prescaled)) {
                saw_inf_prescaled = true;
            }
        }
        CHECK(!saw_inf_prescaled);
    }

    std::printf("[PASS] Test 2 (norm_commutes): 32 blocks [1e-3..1e+3], max_rel fp32=%.2e fp16=%.2e\n",
                max_rel_err_fp32, max_rel_err_fp16);
}

// Brute-force optimal partitioner for small N (<= 14) to verify DP exactness.
double brute_force_optimal(const std::vector<StageSpec>& stages, const PartitionConfig& cfg) {
    const int n = static_cast<int>(stages.size());
    const int num_cuts = n - 1;
    const uint32_t total_masks = 1U << num_cuts;
    double best = 1e300;
    for (uint32_t mask = 0; mask < total_masks; ++mask) {
        double cost = 0.0;
        bool ok = true;
        int start = 0;
        for (int bit = 0; bit < num_cuts; ++bit) {
            if ((mask & (1U << bit)) != 0U) {
                const RegionCost rc = compute_region_cost(stages, start, bit + 1, cfg, true);
                if (!rc.feasible) {
                    ok = false;
                    break;
                }
                cost += rc.cost_us;
                start = bit + 1;
            }
        }
        if (ok) {
            const RegionCost rc = compute_region_cost(stages, start, n, cfg, true);
            if (!rc.feasible) {
                ok = false;
            } else {
                cost += rc.cost_us;
            }
        }
        if (ok && cost < best) {
            best = cost;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Test 3: Numbered Stages DP Partitioner
// ---------------------------------------------------------------------------
void test_dp_partitioner() {
    // Realistic 12-stage GDP+MoE block: mixed 48-VGPR norms/elwise and 128-VGPR GEMMs.
    const std::vector<StageSpec> stages = {
        {"resid_norm_prep",    24,  48,  4096,  10.0, {}},
        {"gdp_qkv_proj",      128, 128, 32768,  14.0, {0}},
        {"gdp_gate_elwise",    48,  48,  4096,   3.0, {1}},
        {"gdp_state_update",   48,  48, 16384,   3.0, {2}},
        {"gdp_wo_proj",       128, 128, 32768,  12.0, {3}},
        {"post_attn_norm",     24,  48,  4096,  10.0, {4}},
        {"router_topk",        16,  48,  8192,  10.0, {5}},
        {"moe_gate_up_gemm",  272, 128, 49152,  16.0, {6}},
        {"moe_swiglu_elwise",  96,  48,  4096,   3.0, {7}},
        {"moe_act_quant",      96,  48,  4096,   3.0, {8}},
        {"moe_down_gemm",     192, 128, 49152,  14.0, {9}},
        {"shexp_epilogue",     48,  48,  4096,  10.0, {10}},
    };

    PartitionConfig cfg{};
    cfg.boundary_us = 3.0;
    cfg.intra_wait_us = 1.0;
    cfg.occ_sensitivity = 0.5;
    cfg.max_region_vgpr = 144;
    cfg.max_region_lds = 65536;
    cfg.hw_overtaking_bound_w = 16;
    cfg.resident_slots_per_gpu = 192;

    const PartitionPlan plan = plan_numbered_regions(stages, cfg);
    CHECK(plan.valid);
    CHECK(plan.topo_monotonic);
    CHECK(plan.regions.size() > 1 && plan.regions.size() < stages.size());

    // Strictly beats BOTH 1-megakernel (register bloat) and 12-separate-dispatches (boundary bloat).
    CHECK(plan.total_cost_us < plan.single_dispatch_us - 0.5);
    CHECK(plan.total_cost_us < plan.separate_cost_us - 0.5);

    // Exact match against brute force over all 2^11 = 2048 partitions.
    const double bf = brute_force_optimal(stages, cfg);
    CHECK(std::fabs(plan.total_cost_us - bf) < 1e-9);

    // Verify full coverage, VGPR <= 144, LDS <= 65536 on every chosen region.
    int next_expected = 0;
    for (const RegionPlan& rp : plan.regions) {
        CHECK(rp.start_stage == next_expected);
        CHECK(rp.end_stage > rp.start_stage);
        CHECK(rp.max_vgpr <= 144);
        CHECK(rp.max_lds_bytes <= 65536);
        next_expected = rp.end_stage;
    }
    CHECK(next_expected == static_cast<int>(stages.size()));

    // Verify Opus #19 Packet 19 exact 12-stage example reproduces 4 dispatches.
    {
        const std::vector<StageSpec> pkt19_stages = {
            {"s0", 1,  64, 0,  4.0, {}},
            {"s1", 1, 134, 0, 14.0, {0}},
            {"s2", 1, 110, 0,  6.0, {1}},
            {"s3", 1,  64, 0,  4.0, {2}},
            {"s4", 1, 134, 0, 14.0, {3}},
            {"s5", 1,  72, 0,  5.0, {4}},
            {"s6", 1,  92, 0,  6.0, {5}},
            {"s7", 1, 202, 0, 16.0, {6}},
            {"s8", 1,  64, 0,  4.0, {7}},
            {"s9", 1, 134, 0, 12.0, {8}},
            {"s10", 1, 110, 0, 6.0, {9}},
            {"s11", 1, 17, 0,  3.0, {10}},
        };
        PartitionConfig pcfg{};
        pcfg.boundary_us = 3.865 - 0.876;
        pcfg.intra_wait_us = 1.0;
        pcfg.occ_sensitivity = 0.5;
        pcfg.max_region_vgpr = 256;
        const PartitionPlan pplan = plan_numbered_regions(pkt19_stages, pcfg);
        CHECK(pplan.valid);
        CHECK(pplan.regions.size() == 4);
        CHECK(std::fabs(pplan.total_cost_us - brute_force_optimal(pkt19_stages, pcfg)) < 1e-9);
        CHECK(pplan.total_cost_us < pplan.single_dispatch_us - 0.5);
    }

    // Rejection tests:
    // 1. Reversed-order dependency (stage 1 depends on stage 2).
    {
        auto bad = stages;
        bad[1].deps.push_back(2);
        const PartitionPlan bp = plan_numbered_regions(bad, cfg);
        CHECK(!bp.valid);
        CHECK(!bp.topo_monotonic);
    }
    // 2. Self dependency (stage 3 depends on stage 3).
    {
        auto bad = stages;
        bad[3].deps.push_back(3);
        const PartitionPlan bp = plan_numbered_regions(bad, cfg);
        CHECK(!bp.valid);
        CHECK(!bp.topo_monotonic);
    }
    // 3. Out-of-range dependency.
    {
        auto bad = stages;
        bad[0].deps.push_back(99);
        const PartitionPlan bp = plan_numbered_regions(bad, cfg);
        CHECK(!bp.valid);
        CHECK(!bp.topo_monotonic);
    }
    // 4. Exceeds max_region_vgpr (202 > 144).
    {
        auto bad = stages;
        bad[7].vgpr = 202;
        const PartitionPlan bp = plan_numbered_regions(bad, cfg);
        CHECK(!bp.valid);
        CHECK(bp.topo_monotonic);
    }
    // 5. Exceeds max_region_lds (131072 > 65536).
    {
        auto bad = stages;
        bad[4].lds_bytes = 131072;
        const PartitionPlan bp = plan_numbered_regions(bad, cfg);
        CHECK(!bp.valid);
        CHECK(bp.topo_monotonic);
    }
    // 6. Fails resident_slots > hw_overtaking_bound_w (both == and <).
    {
        PartitionConfig bad_cfg = cfg;
        bad_cfg.resident_slots_per_gpu = 16;
        bad_cfg.hw_overtaking_bound_w = 16;
        CHECK(!plan_numbered_regions(stages, bad_cfg).valid);
        bad_cfg.resident_slots_per_gpu = 12;
        CHECK(!plan_numbered_regions(stages, bad_cfg).valid);
    }

    std::printf("[PASS] Test 3 (DP Partitioner): %zu dispatches, %.2f us (vs 1-mega %.2f, 12-sep %.2f)\n",
                plan.regions.size(), plan.total_cost_us,
                plan.single_dispatch_us, plan.separate_cost_us);
}

// ---------------------------------------------------------------------------
// Test 4: numbered_progress & progress_with_overtaking
// ---------------------------------------------------------------------------
void test_numbered_progress() {
    constexpr int kTrials = 200;
    constexpr int kNodes = 60;
    std::mt19937 rng(0x5A041900U);
    std::uniform_int_distribution<int> slots_dist(1, 11);

    int ok_in_order = 0;
    int ok_overtaking = 0;
    int deadlocked_reversed = 0;

    for (int t = 0; t < kTrials; ++t) {
        const int slots = slots_dist(rng);
        std::vector<std::vector<int>> deps(kNodes);
        for (int g = 1; g < kNodes; ++g) {
            std::uniform_int_distribution<int> dep_dist(0, g - 1);
            for (int k = 0; k < 3; ++k) {
                const int d = dep_dist(rng);
                if (std::find(deps[static_cast<size_t>(g)].begin(),
                              deps[static_cast<size_t>(g)].end(), d) ==
                    deps[static_cast<size_t>(g)].end()) {
                    deps[static_cast<size_t>(g)].push_back(d);
                }
            }
        }

        // Strict in-order (w = 0, slots >= 1 > 0): MUST never deadlock.
        const ProgressSimResult r_in = simulate_numbered_progress(deps, 0, slots, rng, false);
        if (r_in.completed && !r_in.deadlocked) {
            ++ok_in_order;
        }

        // Bounded overtaking (w = slots - 1 < slots): MUST never deadlock.
        const int w = slots - 1;
        const ProgressSimResult r_ov = simulate_numbered_progress(deps, w, slots, rng, false);
        if (r_ov.completed && !r_ov.deadlocked) {
            ++ok_overtaking;
        }

        // Reversed numbering injected: MUST deadlock on the vast majority of graphs.
        const ProgressSimResult r_rev = simulate_numbered_progress(deps, 0, slots, rng, true);
        if (r_rev.deadlocked) {
            ++deadlocked_reversed;
        }
    }

    CHECK(ok_in_order == kTrials);
    CHECK(ok_overtaking == kTrials);
    CHECK(deadlocked_reversed > 180);

    // Explicit deterministic Lean counterexample: `reversed_numbering_deadlocks`.
    {
        const std::vector<std::vector<int>> tiny_deps = {{}, {0}};
        const std::vector<int> bad_order = {1, 0};
        const ProgressSimResult r_bad = simulate_dependency_graph(tiny_deps, bad_order, 1, rng);
        CHECK(r_bad.deadlocked);
        CHECK(!r_bad.completed);

        const std::vector<int> good_order = {0, 1};
        const ProgressSimResult r_good = simulate_dependency_graph(tiny_deps, good_order, 1, rng);
        CHECK(r_good.completed);
        CHECK(!r_good.deadlocked);
    }

    // Verify `simulate_numbered_progress(plan, stages, overtaking_w, resident_slots, rng)`
    // directly on a multi-stage fused PartitionPlan.
    {
        std::vector<StageSpec> stages(8);
        for (int i = 0; i < 8; ++i) {
            stages[static_cast<size_t>(i)] = {
                "stage_" + std::to_string(i), 16, 48, 4096, 2.0,
                i == 0 ? std::vector<int>{} : std::vector<int>{i - 1}
            };
        }
        PartitionConfig cfg{};
        cfg.boundary_us = 3.0;
        cfg.intra_wait_us = 1.0;
        cfg.max_region_vgpr = 144;
        cfg.resident_slots_per_gpu = 8;
        cfg.hw_overtaking_bound_w = 3;
        const PartitionPlan plan = plan_numbered_regions(stages, cfg);
        CHECK(plan.valid);
        CHECK(plan.regions.size() == 1);  // all same 48 VGPR -> fused into 1 region

        // Valid numbering with overtaking w=3 < slots=4 -> MUST complete.
        const ProgressSimResult r_ok =
            simulate_numbered_progress(plan, stages, 3, 4, rng, false);
        CHECK(r_ok.completed && !r_ok.deadlocked);

        // Reversed numbering injected with slots=4 < 8 stages -> MUST deadlock.
        const ProgressSimResult r_dl =
            simulate_numbered_progress(plan, stages, 0, 4, rng, true);
        CHECK(r_dl.deadlocked && !r_dl.completed);
    }

    std::printf("[PASS] Test 4 (numbered_progress): %d/200 in-order, %d/200 overtaking, %d/200 reversed deadlocked\n",
                ok_in_order, ok_overtaking, deadlocked_reversed);
}

}  // namespace

int main() {
    test_norm_order_free();
    test_norm_commutes();
    test_dp_partitioner();
    test_numbered_progress();
    std::printf("ALL TESTS PASSED (%d checks)\n", g_pass);
    return 0;
}
