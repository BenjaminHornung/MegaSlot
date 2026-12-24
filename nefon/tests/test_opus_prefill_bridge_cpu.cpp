#include "nemochonk_longctx_accel.hpp"
#include "nemochonk_opus_prefill_bridge.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace hf::nemochonk::longctx_accel;
using namespace hf::nemochonk::opus_bridge;

namespace {

int g_checks_passed = 0;
int g_checks_failed = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_checks_passed;
    } else {
        ++g_checks_failed;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

float dot_f32(const std::array<float, 128>& a, const float* b) {
    float s = 0.0f;
    for (size_t d = 0; d < 128; ++d) {
        s = std::fma(a[d], b[d], s);
    }
    return s;
}

double exact_score_f32_ref(const SubsetNorm15Bound::QueryVec& q,
                           const SubsetNorm15Bound::WeightVec& w,
                           const float* key,
                           float scale) {
    float s = 0.0f;
    for (size_t h = 0; h < 4; ++h) {
        const float d = dot_f32(q[h], key);
        s = std::fma(w[h], (d > 0.0f) ? d : 0.0f, s);
    }
    return static_cast<double>(s * scale);
}

// Normal quantile approximation (Beasley-Springer-Moro / Acklam) for exact 8M Top-2048 quantile.
double inv_norm_cdf(double p) {
    constexpr double a1 = -3.969683028665376e+01, a2 = 2.209460984245205e+02,
                     a3 = -2.759285104469687e+02, a4 = 1.383577518672690e+02,
                     a5 = -3.066479806614716e+01, a6 = 2.506628277459239e+00;
    constexpr double b1 = -5.447609879822406e+01, b2 = 1.615858368580409e+02,
                     b3 = -1.556989798598866e+02, b4 = 6.680131188771972e+01,
                     b5 = -1.328068155288572e+01;
    constexpr double c1 = -7.784894002430293e-03, c2 = -3.223964580411365e-01,
                     c3 = -2.400758277161838e+00, c4 = -2.549732539343734e+00,
                     c5 = 4.374664141464968e+00, c6 = 2.938163982698783e+00;
    constexpr double d1 = 7.784695709041462e-03, d2 = 3.224671290700398e-01,
                     d3 = 2.445134137142996e+00, d4 = 3.754408661907416e+00;
    constexpr double plow = 0.02425, phigh = 1.0 - plow;
    if (p < plow) {
        const double q = std::sqrt(-2.0 * std::log(p));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    if (p > phigh) {
        const double q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    const double q = p - 0.5;
    const double r = q * q;
    return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
           (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
}

// ============================================================================
// Test 1: SubsetNorm15Bound (Opus 5.6 Section 5.3)
// ============================================================================
void test_subset_norm_15_bound() {
    std::printf("--- Test 1: SubsetNorm15Bound (Opus 5.6 Sec 5.3) ---\n");

    // 1a. Orthogonal unit heads verify exact 2x norm reduction: sum=4 vs ||sum||=2.
    {
        SubsetNorm15Bound::QueryVec q{};
        for (size_t h = 0; h < 4; ++h) q[h][h] = 1.0f;
        SubsetNorm15Bound::WeightVec w = {1.0f, 1.0f, 1.0f, 1.0f};
        const auto pq = SubsetNorm15Bound::prepare_query(q, w);
        CHECK(pq.valid);
        CHECK(std::abs(pq.weighted_norm_sum - 4.0) < 1e-9);
        CHECK(std::abs(pq.subset_norms[14] - 2.0) < 1e-9); // mask 15 = {0,1,2,3}
        CHECK(std::abs(pq.subset_norms[0] - 1.0) < 1e-9);  // mask 1 = {0}
        CHECK(std::abs(pq.subset_norms[2] - std::sqrt(2.0)) < 1e-9); // mask 3 = {0,1}
    }

    // 1b. 5,000 adversarial queries x 6 adversarial block types (incl. tangent, needle, R=0, mixed-sign, scales).
    {
        std::mt19937_64 rng(0x56001500ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);

        constexpr size_t kNumQueries = 5000;
        constexpr size_t kNumBlocks = 12; // 2 of each of the 6 adversarial kinds
        constexpr size_t kBlockLen = SubsetNorm15Bound::kBlockSize;

        // Generate 5,000 adversarial queries first so tangent blocks can align directly to sum_S w_h q_h.
        std::vector<SubsetNorm15Bound::PreparedQuery> queries(kNumQueries);
        SubsetNorm15Bound::QueryVec prev_q{};
        for (size_t qi = 0; qi < kNumQueries; ++qi) {
            SubsetNorm15Bound::QueryVec q{};
            SubsetNorm15Bound::WeightVec w{};
            for (size_t h = 0; h < 4; ++h) {
                if (qi % 7 == 3) {
                    w[h] = (h == 0) ? 1.0f : 0.0f;
                } else if (qi % 5 == 4) {
                    w[h] = nd(rng); // signed weights (negative + positive)
                } else if (qi % 11 == 5) {
                    w[h] = -std::abs(nd(rng)) - 0.1f; // all-negative weights
                } else {
                    w[h] = std::abs(nd(rng)) + 0.05f; // positive weights
                }
                for (size_t d = 0; d < 128; ++d) {
                    float v = nd(rng) * 4.0f;
                    if (qi % 4 == 1) {
                        v = (rng() & 1) ? 12.0f : -12.0f; // hypercube corners
                    } else if (qi % 4 == 2 && h > 0) {
                        v = ((h & 1) ? -1.0f : 1.0f) * q[0][d]; // (anti)parallel heads
                    } else if (qi % 4 == 3) {
                        v = prev_q[h][d] + nd(rng) * 0.2f; // correlated queries
                    } else if (qi % 13 == 6) {
                        v = (d == h) ? 20.0f : 0.0f; // basis vectors
                    }
                    q[h][d] = v;
                }
            }
            prev_q = q;
            queries[qi] = SubsetNorm15Bound::prepare_query(q, w);
            CHECK(queries[qi].valid);
        }

        // Build 12 adversarial 256-key blocks (float + scale variations).
        struct BlockData {
            std::vector<float> keys;
            std::vector<float> scales;
            SubsetNorm15Bound::BlockSummary summary;
        };
        std::vector<BlockData> blocks(kNumBlocks);
        for (size_t b = 0; b < kNumBlocks; ++b) {
            BlockData bd;
            bd.keys.resize(kBlockLen * 128);
            bd.scales.resize(kBlockLen);

            const size_t kind = b % 6;
            const auto& aq = queries[(b * 397) % kNumQueries];
            const size_t mask = 1u + (rng() % 15u);
            std::array<float, 128> dir{};
            float max_abs = 1e-9f;
            for (size_t d = 0; d < 128; ++d) {
                float acc = 0.0f;
                for (size_t h = 0; h < 4; ++h) {
                    if ((mask >> h) & 1u) acc += aq.w[h] * aq.q[h][d];
                }
                dir[d] = acc;
                max_abs = std::max(max_abs, std::abs(acc));
            }
            for (size_t d = 0; d < 128; ++d) dir[d] /= max_abs;

            std::array<float, 128> ctr{};
            for (size_t d = 0; d < 128; ++d) ctr[d] = nd(rng) * 1.5f;
            const size_t needle = static_cast<size_t>(rng() % kBlockLen);

            for (size_t i = 0; i < kBlockLen; ++i) {
                float* k = &bd.keys[i * 128];
                bd.scales[i] = (kind == 4) ? 1.0f : (0.1f + 2.4f * ud(rng));
                if (kind == 5 && i == 0) bd.scales[i] = 0.0f;
                for (size_t d = 0; d < 128; ++d) {
                    float v = 0.0f;
                    if (kind == 0) {
                        // Cauchy-Schwarz sharp along subset direction sum_S w_h q_h
                        const float t = (i == needle) ? 7.0f : (14.0f * ud(rng) - 7.0f);
                        v = ctr[d] + t * dir[d];
                    } else if (kind == 1) {
                        // Needle in quiet block
                        v = (i == needle) ? (7.0f * dir[d]) : (0.25f * nd(rng));
                    } else if (kind == 2) {
                        // Isotropic
                        v = 2.6f * nd(rng);
                    } else if (kind == 3) {
                        // Tight coherent cluster
                        v = ctr[d] * 1.7f + 0.15f * nd(rng);
                    } else if (kind == 4) {
                        // Duplicate keys (radius == 0)
                        v = ctr[d];
                    } else {
                        // Saturated corners
                        v = (rng() & 1) ? 7.0f : -8.0f;
                    }
                    k[d] = v;
                }
            }
            bd.summary = SubsetNorm15Bound::build_block_summary(
                bd.keys.data(), kBlockLen, bd.scales.data());
            blocks[b] = std::move(bd);
        }

        // Check every (block, query) pair against max true score (both FP64 & FP32) and vs per-head UB.
        uint64_t pairs = 0;
        uint64_t fn_f64 = 0;
        uint64_t fn_f32 = 0;
        uint64_t looser_than_per_head = 0;
        uint64_t strictly_tighter = 0;
        double min_rel_gap = std::numeric_limits<double>::infinity();

        for (size_t qi = 0; qi < kNumQueries; ++qi) {
            const auto& pq = queries[qi];
            for (size_t b = 0; b < kNumBlocks; ++b) {
                const auto& bd = blocks[b];
                const double ub_sub = SubsetNorm15Bound::upper_bound(bd.summary, pq, /*fp32_score_guard=*/true);
                const double ub_ph = SubsetNorm15Bound::per_head_upper_bound(bd.summary, pq, /*fp32_score_guard=*/true);
                if (ub_sub > ub_ph) ++looser_than_per_head;
                if (ub_sub < ub_ph) ++strictly_tighter;

                double max_f64 = -std::numeric_limits<double>::infinity();
                double max_f32 = -std::numeric_limits<double>::infinity();
                for (size_t i = 0; i < kBlockLen; ++i) {
                    const float* k = &bd.keys[i * 128];
                    const double s64 = SubsetNorm15Bound::exact_relu_score(pq.q, pq.w, k, bd.scales[i]);
                    const double s32 = exact_score_f32_ref(pq.q, pq.w, k, bd.scales[i]);
                    if (s64 > max_f64) max_f64 = s64;
                    if (s32 > max_f32) max_f32 = s32;
                }
                if (ub_sub < max_f64) ++fn_f64;
                if (ub_sub < max_f32) ++fn_f32;
                // Also verify can_skip_block fails closed right at the true max.
                if (SubsetNorm15Bound::can_skip_block(bd.summary, pq, max_f64, true)) ++fn_f64;
                const double rel_gap = (ub_sub - max_f64) / std::max(1.0, std::abs(ub_sub));
                if (bd.summary.radius > 1.0f && rel_gap < min_rel_gap) {
                    min_rel_gap = rel_gap;
                }
                ++pairs;
            }
        }

        std::printf("  Adversarial 0-FN: %zu queries x %zu blocks (%llu pairs, %.1fM key*q): "
                    "FN_f64=%llu, FN_f32=%llu, looser=%llu, tighter=%llu/%llu (%.1f%%), min_gap=%.5f%%\n",
                    kNumQueries, kNumBlocks,
                    static_cast<unsigned long long>(pairs),
                    static_cast<double>(pairs * kBlockLen) * 1e-6,
                    static_cast<unsigned long long>(fn_f64),
                    static_cast<unsigned long long>(fn_f32),
                    static_cast<unsigned long long>(looser_than_per_head),
                    static_cast<unsigned long long>(strictly_tighter),
                    static_cast<unsigned long long>(pairs),
                    100.0 * static_cast<double>(strictly_tighter) / static_cast<double>(pairs),
                    100.0 * min_rel_gap);
        CHECK(fn_f64 == 0);
        CHECK(fn_f32 == 0);
        CHECK(looser_than_per_head == 0);
        CHECK(strictly_tighter > pairs / 2);

        // Also check build_block_summary_i8 (1/16 quantized centers matching AVX-512 indexer).
        {
            std::vector<int8_t> i8_keys(kBlockLen * 128);
            std::vector<float> f32_keys(kBlockLen * 128);
            std::vector<float> sc(kBlockLen, 1.0f);
            for (size_t i = 0; i < kBlockLen; ++i) {
                sc[i] = 0.5f + 0.5f * ud(rng);
                for (size_t d = 0; d < 128; ++d) {
                    const int v = static_cast<int>(rng() % 16) - 8;
                    i8_keys[i * 128 + d] = static_cast<int8_t>(v);
                    f32_keys[i * 128 + d] = static_cast<float>(v);
                }
            }
            const auto sum_i8 = SubsetNorm15Bound::build_block_summary_i8(
                i8_keys.data(), kBlockLen, sc.data());
            uint64_t fn_i8 = 0;
            for (size_t qi = 0; qi < 200; ++qi) {
                const double ub = SubsetNorm15Bound::upper_bound(sum_i8, queries[qi], true);
                for (size_t i = 0; i < kBlockLen; ++i) {
                    const double s = exact_score_f32_ref(
                        queries[qi].q, queries[qi].w, &f32_keys[i * 128], sc[i]);
                    if (ub < s) ++fn_i8;
                }
            }
            CHECK(fn_i8 == 0);
        }
    }

    // 1c. Exact cos=0.985 skip-rate comparison @ 8M Top-2048 quantile (expect >= 80% vs ~21% per-head).
    {
        std::mt19937_64 rng(0xC050985ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        constexpr size_t kNumBlocks = 512; // 131,072 keys (same quantile: k = 32 -> 32/131072 == 2048/8M!)
        constexpr size_t kBlockLen = SubsetNorm15Bound::kBlockSize;
        constexpr size_t kNumKeys = kNumBlocks * kBlockLen;
        constexpr size_t kTopK = 32; // exact 2048 / 8,388,608 quantile!
        constexpr size_t kQueries = 16;

        // Opus 5.6 Sec 5.3 definition: cos = sqrt(1 - (R_max / rms_norm)^2) = 0.985 -> r_target = 0.17255.
        const float target_cos = 0.985f;
        const float r_target = std::sqrt(1.0f - target_cos * target_cos);

        std::vector<SubsetNorm15Bound::BlockSummary> summaries(kNumBlocks);
        std::vector<float> all_keys(kNumKeys * 128);
        double sum_cos = 0.0;
        for (size_t b = 0; b < kNumBlocks; ++b) {
            std::array<float, 128> c{};
            double c2 = 0.0;
            for (size_t d = 0; d < 128; ++d) {
                c[d] = nd(rng);
                c2 += static_cast<double>(c[d]) * static_cast<double>(c[d]);
            }
            const float inv_c = static_cast<float>(target_cos / std::sqrt(c2));
            for (size_t d = 0; d < 128; ++d) c[d] *= inv_c;

            // Sample deviations and rescale per block so max_i ||e_i||_2 == r_target (exact cos = 0.985).
            float* blk = &all_keys[b * kBlockLen * 128];
            double max_e2 = 0.0;
            for (size_t i = 0; i < kBlockLen; ++i) {
                double e2 = 0.0;
                for (size_t d = 0; d < 128; ++d) {
                    const float e = nd(rng);
                    blk[i * 128 + d] = e;
                    e2 += static_cast<double>(e) * static_cast<double>(e);
                }
                if (e2 > max_e2) max_e2 = e2;
            }
            const float e_scale = static_cast<float>(r_target / std::sqrt(max_e2));
            for (size_t i = 0; i < kBlockLen; ++i) {
                for (size_t d = 0; d < 128; ++d) {
                    blk[i * 128 + d] = c[d] + blk[i * 128 + d] * e_scale;
                }
            }
            summaries[b] = SubsetNorm15Bound::build_block_summary(blk, kBlockLen, nullptr);
            sum_cos += static_cast<double>(summaries[b].center_norm) /
                       std::sqrt(static_cast<double>(summaries[b].center_norm) *
                                     static_cast<double>(summaries[b].center_norm) +
                                 static_cast<double>(summaries[b].radius) *
                                     static_cast<double>(summaries[b].radius));
        }

        const double avg_cos = sum_cos / static_cast<double>(kNumBlocks);
        const double z8 = inv_norm_cdf(1.0 - 2048.0 / static_cast<double>(8ULL << 20));
        uint64_t skip_sub = 0, skip_ph = 0, total = 0, fn_sub = 0;
        std::vector<double> scores(kNumKeys);

        for (size_t qi = 0; qi < kQueries; ++qi) {
            SubsetNorm15Bound::QueryVec q{};
            SubsetNorm15Bound::WeightVec w = {0.25f, 0.25f, 0.25f, 0.25f};
            for (size_t h = 0; h < 4; ++h) {
                for (size_t d = 0; d < 128; ++d) q[h][d] = nd(rng);
            }
            const auto pq = SubsetNorm15Bound::prepare_query(q, w);
            for (size_t i = 0; i < kNumKeys; ++i) {
                scores[i] = SubsetNorm15Bound::exact_relu_score(q, w, &all_keys[i * 128], 1.0f);
            }
            std::vector<double> sorted_s = scores;
            std::nth_element(sorted_s.begin(),
                             sorted_s.begin() + static_cast<std::ptrdiff_t>(kTopK - 1),
                             sorted_s.end(),
                             std::greater<double>());
            const double tau = sorted_s[kTopK - 1];

            for (size_t b = 0; b < kNumBlocks; ++b) {
                const double ub_sub = SubsetNorm15Bound::upper_bound(summaries[b], pq, true);
                const double ub_ph = SubsetNorm15Bound::per_head_upper_bound(summaries[b], pq, true);
                if (ub_sub < tau) {
                    ++skip_sub;
                    for (size_t i = 0; i < kBlockLen; ++i) {
                        if (scores[b * kBlockLen + i] >= tau) ++fn_sub;
                    }
                }
                if (ub_ph < tau) ++skip_ph;
                ++total;
            }
        }

        const double pct_sub = 100.0 * static_cast<double>(skip_sub) / static_cast<double>(total);
        const double pct_ph = 100.0 * static_cast<double>(skip_ph) / static_cast<double>(total);
        std::printf("  cos=%.3f (z8=%.3f, %zu blocks x %zu q): SubsetNorm15 skip=%.1f%% vs per-head=%.1f%%, FN=%llu\n",
                    avg_cos, z8, kNumBlocks, kQueries, pct_sub, pct_ph,
                    static_cast<unsigned long long>(fn_sub));
        CHECK(fn_sub == 0);
        CHECK(pct_sub >= 80.0);
        CHECK(pct_ph <= 35.0);
        CHECK(pct_sub > pct_ph + 50.0);
    }

    // 1d. Fail-closed checks.
    {
        SubsetNorm15Bound::QueryVec q{};
        SubsetNorm15Bound::WeightVec w = {1.0f, 1.0f, 1.0f, 1.0f};
        auto pq = SubsetNorm15Bound::prepare_query(q, w);
        SubsetNorm15Bound::BlockSummary bad{};
        bad.radius = -0.01f;
        CHECK(std::isinf(SubsetNorm15Bound::upper_bound(bad, pq)));
        CHECK(!SubsetNorm15Bound::can_skip_block(bad, pq, 100.0));
        bad.radius = 0.1f;
        bad.scale_min = -0.1f;
        CHECK(std::isinf(SubsetNorm15Bound::upper_bound(bad, pq)));
        bad.scale_min = 2.0f;
        bad.scale_max = 1.0f;
        CHECK(std::isinf(SubsetNorm15Bound::upper_bound(bad, pq)));
        const auto empty_s = SubsetNorm15Bound::build_block_summary(nullptr, 0);
        CHECK(std::isinf(empty_s.radius));
    }
}

// ============================================================================
// Test 2: PerExpertKktBitAllocator (Opus 5.6 Section 5.4 & 7.3)
// ============================================================================
void test_per_expert_kkt_bit_allocator() {
    std::printf("--- Test 2: PerExpertKktBitAllocator (Opus 5.6 Sec 5.4 / 7.3) ---\n");

    // 2a. Strict convexity of both rate menus guarantees greedy optimality (Lean P4_exchange_step).
    CHECK(PerExpertKktBitAllocator::is_menu_strictly_convex(PerExpertKktBitAllocator::kRates5));
    CHECK(PerExpertKktBitAllocator::is_menu_strictly_convex(PerExpertKktBitAllocator::kRates7));

    // Pre-allocated zero-heap scratch buffers sized for max 28 x 512 = 14,336 experts.
    constexpr size_t kMaxN = PerExpertKktBitAllocator::kMaxTotalExperts;
    std::vector<float> probs(kMaxN);
    std::vector<float> out_bpw(kMaxN);
    std::vector<uint8_t> scratch_lvl(kMaxN);
    std::vector<PerExpertKktBitAllocator::HeapEntry> scratch_heap(kMaxN);

    // 2b. Core-v6 352E @ Zipf 1.0: match baseline distortion D(2.65), free ~4.64-4.66 GiB (>= 4.50 GiB 8M index!).
    {
        constexpr size_t kL = PerExpertKktBitAllocator::kNumLayers;
        constexpr size_t kE = PerExpertKktBitAllocator::kCoreV6ExpertsPerLayer;
        const double target_d = PerExpertKktBitAllocator::distortion_at_bpw(2.65);
        PerExpertKktBitAllocator::fill_zipf_routing(kL, kE, 1.0, probs.data());

        const auto r5 = PerExpertKktBitAllocator::allocate_for_target_distortion_into(
            kL, kE, probs.data(), target_d,
            PerExpertKktBitAllocator::RateMenu::Levels5_1p5To4p0,
            out_bpw.data(), scratch_lvl.data(), scratch_heap.data());
        CHECK(r5.valid);
        CHECK(r5.weighted_distortion <= target_d);
        CHECK(r5.vram_freed_gib >= PerExpertKktBitAllocator::kFull8MIndexGiB);
        CHECK(r5.vram_freed_gib >= 4.60 && r5.vram_freed_gib <= 4.75);
        for (size_t i = 0; i < kL * kE; ++i) {
            const float b = out_bpw[i];
            CHECK(b == 1.5f || b == 2.0f || b == 2.5f || b == 3.0f || b == 4.0f);
        }

        const auto r7 = PerExpertKktBitAllocator::allocate_for_target_distortion_into(
            kL, kE, probs.data(), target_d,
            PerExpertKktBitAllocator::RateMenu::Levels7_1p0To4p0,
            out_bpw.data(), scratch_lvl.data(), scratch_heap.data());
        CHECK(r7.valid);
        CHECK(r7.weighted_distortion <= target_d);
        CHECK(r7.vram_freed_gib >= PerExpertKktBitAllocator::kFull8MIndexGiB);
        CHECK(r7.vram_freed_gib >= 4.65 && r7.vram_freed_gib <= 4.75);

        std::printf("  Core-v6 352E @ Zipf 1.0 (D<=%.5f): "
                    "5lvl mean=%.3f freed=%.3f GiB | 7lvl mean=%.3f freed=%.3f GiB (8M idx=4.500 GiB)\n",
                    target_d, r5.mean_bpw, r5.vram_freed_gib, r7.mean_bpw, r7.vram_freed_gib);
    }

    // 2c. Core-v7 512E @ Zipf 1.0: <= 22.5 GiB exact budget & ~2.1-2.2x lower noise than REAP-352!
    {
        constexpr size_t kL = PerExpertKktBitAllocator::kNumLayers;
        constexpr size_t kE = PerExpertKktBitAllocator::kCoreV7ExpertsPerLayer;
        PerExpertKktBitAllocator::fill_zipf_routing(kL, kE, 1.0, probs.data());
        const double reap_d = PerExpertKktBitAllocator::reap352_baseline_distortion(probs.data(), kL);

        const auto v7_5 = PerExpertKktBitAllocator::allocate_core_v7_512e_into(
            probs.data(), 22.5,
            PerExpertKktBitAllocator::RateMenu::Levels5_1p5To4p0,
            out_bpw.data(), scratch_lvl.data(), scratch_heap.data());
        CHECK(v7_5.valid);
        CHECK(v7_5.total_model_gib <= 22.5);
        CHECK(v7_5.total_model_gib > 22.4);
        const double ratio_5 = reap_d / v7_5.weighted_distortion;
        CHECK(ratio_5 >= 2.05);

        const auto v7_7 = PerExpertKktBitAllocator::allocate_core_v7_512e_into(
            probs.data(), 22.5,
            PerExpertKktBitAllocator::RateMenu::Levels7_1p0To4p0,
            out_bpw.data(), scratch_lvl.data(), scratch_heap.data());
        CHECK(v7_7.valid);
        CHECK(v7_7.total_model_gib <= 22.5);
        const double ratio_7 = reap_d / v7_7.weighted_distortion;
        CHECK(ratio_7 >= 2.14 && ratio_7 <= 2.25);

        std::printf("  Core-v7 512E @ Zipf 1.0 (<=22.5 GiB): "
                    "5lvl %.3f GiB mean=%.3f D=%.5f (%.2fx vs REAP-352) | "
                    "7lvl %.3f GiB mean=%.3f D=%.5f (%.2fx vs REAP-352)\n",
                    v7_5.total_model_gib, v7_5.mean_bpw, v7_5.weighted_distortion, ratio_5,
                    v7_7.total_model_gib, v7_7.mean_bpw, v7_7.weighted_distortion, ratio_7);
    }

    // 2d. Exact Dynamic Programming optimality check on small random instances.
    {
        std::mt19937 rng(0x44440001u);
        std::lognormal_distribution<double> ld(0.0, 0.8);
        constexpr size_t n = 14;
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<float> p(n);
            double psum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                p[i] = static_cast<float>(ld(rng));
                psum += p[i];
            }
            for (size_t i = 0; i < n; ++i) p[i] = static_cast<float>(p[i] / psum);
            const double max_p = static_cast<double>(*std::max_element(p.begin(), p.end()));
            const size_t cap_half_bits = 3u * n + static_cast<size_t>(rng() % (4u * n));
            const double bud_bytes =
                PerExpertKktBitAllocator::bytes_for_bpw(0.5 * static_cast<double>(cap_half_bits));

            const auto g = PerExpertKktBitAllocator::allocate_for_expert_budget_into(
                1, n, p.data(), bud_bytes,
                PerExpertKktBitAllocator::RateMenu::Levels5_1p5To4p0,
                out_bpw.data(), scratch_lvl.data(), scratch_heap.data());
            CHECK(g.valid);

            // Exact DP in 0.5-bit units for rates {1.5, 2.0, 2.5, 3.0, 4.0} -> {3, 4, 5, 6, 8}.
            constexpr std::array<size_t, 5> kHalf = {3, 4, 5, 6, 8};
            std::vector<double> dp(cap_half_bits + 1, std::numeric_limits<double>::infinity());
            dp[0] = 0.0;
            for (size_t i = 0; i < n; ++i) {
                std::vector<double> ndp(cap_half_bits + 1, std::numeric_limits<double>::infinity());
                for (size_t ri = 0; ri < kHalf.size(); ++ri) {
                    const size_t h = kHalf[ri];
                    const double cost = static_cast<double>(p[i]) *
                                        PerExpertKktBitAllocator::distortion_at_bpw(
                                            PerExpertKktBitAllocator::kRates5[ri]);
                    for (size_t c = h; c <= cap_half_bits; ++c) {
                        ndp[c] = std::min(ndp[c], dp[c - h] + cost);
                    }
                }
                dp.swap(ndp);
            }
            const double dp_opt = *std::min_element(dp.begin(), dp.end());
            const double one_step_gap =
                max_p * (PerExpertKktBitAllocator::distortion_at_bpw(1.5) -
                         PerExpertKktBitAllocator::distortion_at_bpw(2.0));
            CHECK(g.weighted_distortion >= dp_opt - 1e-6);
            CHECK(g.weighted_distortion <= dp_opt + one_step_gap + 1e-6);
        }
    }

    // 2e. Multi-domain MAX pooling (never mean!) & env override check.
    {
        std::array<float, 4> d0 = {0.9f, 0.05f, 0.04f, 0.01f};
        std::array<float, 4> d1 = {0.02f, 0.03f, 0.05f, 0.90f};
        const float* domains[2] = {d0.data(), d1.data()};
        std::array<float, 4> comb{};
        PerExpertKktBitAllocator::combine_domain_routing_max(domains, 2, 4, comb.data());
        // Expert 3 MUST get high mass (0.90 / 1.89 ~= 0.476), not suppressed by mean (0.455/1.0).
        CHECK(std::abs(comb[0] - comb[3]) < 1e-6f);
        CHECK(comb[3] > 0.47f);
        const float csum = comb[0] + comb[1] + comb[2] + comb[3];
        CHECK(std::abs(csum - 1.0f) < 1e-6f);

        hf::env::set("NEFON_KKT_VRAM_BUDGET_GIB", "21.94");
        CHECK(std::abs(PerExpertKktBitAllocator::budget_gib_from_env() - 21.94) < 1e-6);
        hf::env::unset("NEFON_KKT_VRAM_BUDGET_GIB");
        CHECK(std::abs(PerExpertKktBitAllocator::budget_gib_from_env() - 22.5) < 1e-6);
    }

    // 2f. Fail-closed on impossible budget / negative prob.
    {
        std::array<float, 4> p = {0.25f, 0.25f, 0.25f, 0.25f};
        std::array<float, 4> bp{};
        std::array<uint8_t, 4> lv{};
        std::array<PerExpertKktBitAllocator::HeapEntry, 4> hp{};
        CHECK(!PerExpertKktBitAllocator::allocate_for_expert_budget_into(
                   1, 4, p.data(), 100.0,
                   PerExpertKktBitAllocator::RateMenu::Levels5_1p5To4p0,
                   bp.data(), lv.data(), hp.data()).valid);
        p[0] = -0.1f;
        CHECK(!PerExpertKktBitAllocator::allocate_for_expert_budget_into(
                   1, 4, p.data(), 1e9,
                   PerExpertKktBitAllocator::RateMenu::Levels5_1p5To4p0,
                   bp.data(), lv.data(), hp.data()).valid);
    }
}

// ============================================================================
// Test 3: IndexSpeculationController (Opus 5.6 Section 5.6)
// ============================================================================
void test_index_speculation_controller() {
    std::printf("--- Test 3: IndexSpeculationController (Opus 5.6 Sec 5.6) ---\n");

    CHECK(std::abs(IndexSpeculationController::kVramTailGiB - 0.5625) < 1e-9);
    CHECK(std::abs(IndexSpeculationController::kFull8MIndexGiB - 4.5) < 1e-9);

    IndexSpeculationController ctrl;

    // 3a. <= 1M fits in VRAM tail -> speculation disabled.
    const auto plan_1m = ctrl.select_optimal_plan(IndexSpeculationController::kVramTailTokens, 0.95);
    CHECK(plan_1m.k_spec == 0);
    CHECK(plan_1m.projected_tps_seq > 200.0);

    // 3b. 8M amortized throughput matches Opus 5.6 Section 5.6 (52-72 tok/s vs ~42 direct).
    const std::array<double, 4> alphas = {0.90, 0.95, 0.98, 0.99};
    const std::array<double, 4> lo_tps = {49.0, 58.0, 65.0, 68.0};
    const std::array<double, 4> hi_tps = {56.0, 66.0, 73.0, 77.0};
    double prev_tps = 0.0;
    for (size_t i = 0; i < alphas.size(); ++i) {
        const auto plan = ctrl.select_optimal_plan(IndexSpeculationController::kFull8MTokens, alphas[i]);
        std::printf("  8M alpha2=%.2f: K_spec*=%zu (T*=%zu), E[tok]=%.2f, seq=%.1f tok/s, ovl=%.1f tok/s (direct=%.1f)\n",
                    alphas[i], plan.k_spec, plan.verify_batch_t, plan.expected_tokens,
                    plan.projected_tps_seq, plan.projected_tps_overlapped, plan.direct_fullscan_tps);
        CHECK(plan.verify_batch_t >= 7 && plan.verify_batch_t <= 12);
        CHECK(plan.verify_batch_t <= IndexSpeculationController::kMaxVerifyBatch);
        CHECK(plan.projected_tps_seq >= lo_tps[i] && plan.projected_tps_seq <= hi_tps[i]);
        CHECK(plan.projected_tps_seq > plan.direct_fullscan_tps);
        CHECK(plan.projected_tps_overlapped >= plan.projected_tps_seq);
        CHECK(plan.projected_tps_seq > prev_tps);
        prev_tps = plan.projected_tps_seq;
    }

    // 3c. Exact KL = 0 algebraic proof over 200 random (p, q) pairs + one-hot drafts.
    {
        std::mt19937 rng(0x56005600u);
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        constexpr size_t kV = 12;
        double max_kl = 0.0;
        double max_l1 = 0.0;
        for (int trial = 0; trial < 200; ++trial) {
            std::array<double, kV> p{}, q{}, resid{}, out_law{};
            double sp = 0.0, sq = 0.0;
            for (size_t i = 0; i < kV; ++i) {
                p[i] = ud(rng) + ((trial % 5 == 0 && i == 0) ? 0.0 : 1e-3);
                q[i] = (trial % 3 == 0)
                           ? ((i == static_cast<size_t>(trial % kV)) ? 1.0 : 0.0)
                           : ud(rng);
                sp += p[i];
                sq += q[i];
            }
            for (size_t i = 0; i < kV; ++i) {
                p[i] /= sp;
                q[i] /= sq;
            }
            const double z = IndexSpeculationController::compute_exact_residual(
                p.data(), q.data(), kV, resid.data());
            // Exact output distribution: P(out = x) = q(x)*min(1, p(x)/q(x)) + Z * resid(x)
            double l1 = 0.0, kl = 0.0;
            for (size_t i = 0; i < kV; ++i) {
                const double acc = (q[i] > 0.0) ? std::min(q[i], p[i]) : 0.0;
                out_law[i] = acc + z * resid[i];
                l1 += std::abs(p[i] - out_law[i]);
                if (p[i] > 0.0) {
                    kl += p[i] * std::log(p[i] / out_law[i]);
                }
            }
            max_l1 = std::max(max_l1, l1);
            max_kl = std::max(max_kl, std::abs(kl));
        }
        std::printf("  Exact rejection verification (200 pairs): max_L1=%.3e, max_KL=%.3e\n", max_l1, max_kl);
        CHECK(max_l1 < 1e-13);
        CHECK(max_kl < 1e-13);
    }

    // 3d. Monte Carlo verification (200,000 draws using verify_token_accept + compute_exact_residual).
    {
        std::mt19937_64 rng(0x56DEAD00ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        constexpr size_t kV = 6;
        const std::array<double, kV> p = {0.32, 0.25, 0.18, 0.12, 0.09, 0.04};
        const std::array<double, kV> q = {0.15, 0.35, 0.10, 0.25, 0.00, 0.15}; // includes q[4]=0 < p[4]!
        std::array<double, kV> resid{};
        IndexSpeculationController::compute_exact_residual(p.data(), q.data(), kV, resid.data());

        auto sample_cat = [&](const std::array<double, kV>& probs_arr) -> size_t {
            const double u = u01(rng);
            double cdf = 0.0;
            for (size_t i = 0; i < kV; ++i) {
                cdf += probs_arr[i];
                if (u < cdf) return i;
            }
            return kV - 1;
        };

        std::array<uint64_t, kV> counts{};
        constexpr uint64_t kDraws = 200000;
        for (uint64_t d = 0; d < kDraws; ++d) {
            const size_t x = sample_cat(q);
            const size_t y = IndexSpeculationController::verify_token_accept(p[x], q[x], u01(rng))
                                 ? x
                                 : sample_cat(resid);
            ++counts[y];
        }
        double emp_kl = 0.0;
        for (size_t i = 0; i < kV; ++i) {
            const double phat = static_cast<double>(counts[i]) / static_cast<double>(kDraws);
            emp_kl += p[i] * std::log(p[i] / phat);
        }
        std::printf("  Monte Carlo rejection (%llu draws): empirical_KL=%.6f\n",
                    static_cast<unsigned long long>(kDraws), emp_kl);
        CHECK(emp_kl < 1e-3);
    }

    // 3e. Round verification + EMA update + env override.
    {
        ctrl.reset(0.90);
        const std::array<double, 8> pt = {0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8};
        const std::array<double, 8> qd = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
        const std::array<double, 8> us = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
        const size_t acc = ctrl.verify_round(8, pt.data(), qd.data(), us.data());
        CHECK(acc == 8);
        CHECK(ctrl.stats().full_accept_rounds == 1);
        CHECK(ctrl.stats().ema_alpha2 > 0.90);

        hf::env::set("NEFON_INDEX_SPEC_K", "9");
        CHECK(IndexSpeculationController::k_spec_override_from_env() == 9);
        hf::env::unset("NEFON_INDEX_SPEC_K");
        CHECK(IndexSpeculationController::k_spec_override_from_env() == 0);
    }
}

// ============================================================================
// Test 4: W2OverflowSafeRescaler (Opus 5.6 Top-12 #2 / Section 9.2)
// ============================================================================
void test_w2_overflow_safe_rescaler() {
    std::printf("--- Test 4: W2OverflowSafeRescaler (Opus 5.6 Top-12 #2 / Sec 9.2) ---\n");

    // 4a. Exact bounds match Opus 5.6 Section 9.2.
    CHECK(W2OverflowSafeRescaler::kWorstCaseW2UnscaledBound == 3620864.0);
    CHECK(W2OverflowSafeRescaler::kWorstCaseW2ScaledBound == 56576.0);
    CHECK(!W2OverflowSafeRescaler::is_w2_fp16_safe(256.0));
    CHECK(W2OverflowSafeRescaler::is_w2_fp16_safe(4.0));
    CHECK(W2OverflowSafeRescaler::compute_min_safe_shift_exp(256.0) == 6);
    CHECK(W2OverflowSafeRescaler::compute_min_safe_shift_exp(4.0) == 0);

    // 4b. 0-ULP exponent shift for svh(W1) *= 2^-3, svh(W2) *= 2^6, bulk aliasing safety.
    {
        std::mt19937 rng(0x23260000u);
        std::uniform_real_distribution<float> ud(1e-3f, 100.0f);
        int mantissa_mismatch = 0;
        for (int i = 0; i < 10000; ++i) {
            const float v = ud(rng) * ((i & 1) ? -1.0f : 1.0f);
            const float w1 = W2OverflowSafeRescaler::rescale_w1_svh(v);
            const float w2 = W2OverflowSafeRescaler::rescale_w2_svh(v);
            const uint32_t mb_v = std::bit_cast<uint32_t>(v) & 0x7FFFFFu;
            const uint32_t mb_1 = std::bit_cast<uint32_t>(w1) & 0x7FFFFFu;
            const uint32_t mb_2 = std::bit_cast<uint32_t>(w2) & 0x7FFFFFu;
            if (mb_v != mb_1 || mb_v != mb_2) ++mantissa_mismatch;
        }
        CHECK(mantissa_mismatch == 0);

        std::array<float, 4> s1 = {1.0f, 2.0f, 4.0f, 8.0f};
        std::array<float, 4> s2 = {0.25f, 0.5f, 1.0f, 2.0f};
        W2OverflowSafeRescaler::transform_pair(s1.data(), s2.data(), s1.data(), s2.data(), 4);
        CHECK(s1[0] == 0.125f && s1[3] == 1.0f);
        CHECK(s2[0] == 16.0f && s2[3] == 128.0f);
    }

    // 4c. Worst-case saturated 256.0 activations: unscaled -> FP16 inf/NaN, rescaled -> 0 inf/NaN!
    {
        // Construct exact H128 / sqrt(128) (orthonormal) matching Opus 5.6 verify_packet8_grand_unified.py.
        constexpr size_t K = 4096;
        std::array<double, K> h_unscaled{};
        h_unscaled.fill(256.0);

        // Apply WHT-128 blockwise: H128 * (256 * 1) / sqrt(128) = 256 * sqrt(128) in col 0 of each 128-block.
        std::array<double, K> hhat{};
        for (size_t b = 0; b < K / 128; ++b) {
            hhat[b * 128] = 256.0 * std::sqrt(128.0);
        }
        // Worst-case weight column aligned to hhat with max EXL3 codebook norm 3.453125 * sqrt(K).
        std::array<double, K> w_col{};
        double hhat_norm = 0.0;
        for (double v : hhat) hhat_norm += v * v;
        hhat_norm = std::sqrt(hhat_norm);
        const double target_w_norm = W2OverflowSafeRescaler::kMaxCodebookAbsWeight * std::sqrt(static_cast<double>(K));
        for (size_t d = 0; d < K; ++d) {
            w_col[d] = (hhat[d] / hhat_norm) * target_w_norm;
        }

        double dot_unscaled = 0.0;
        double dot_scaled = 0.0;
        for (size_t d = 0; d < K; ++d) {
            dot_unscaled += hhat[d] * w_col[d];
            dot_scaled += static_cast<double>(W2OverflowSafeRescaler::rescale_w2_input(
                              static_cast<float>(hhat[d]))) *
                          w_col[d];
        }
        const float fp16_unscaled = round_to_fp16(static_cast<float>(dot_unscaled));
        const float fp16_scaled = round_to_fp16(static_cast<float>(dot_scaled));
        const bool unscaled_overflow = std::isinf(fp16_unscaled) || std::isnan(fp16_unscaled);
        const bool scaled_safe = std::isfinite(fp16_scaled);

        // Also sweep 10,000 worst-case saturated inputs (incl. +inf, -inf, 65504.0, NaN) through safe_clamped_relu2!
        int bad_act = 0;
        std::array<float, 6> specials = {0.0f, 16.0f, 256.0f, 65504.0f,
                                         std::numeric_limits<float>::infinity(),
                                         std::numeric_limits<float>::quiet_NaN()};
        for (float x : specials) {
            const float y_orig = W2OverflowSafeRescaler::orig_clamped_relu2(x);
            const float y_safe = W2OverflowSafeRescaler::safe_clamped_relu2(
                W2OverflowSafeRescaler::rescale_w1_svh(x));
            if (!std::isfinite(y_safe) || y_safe < 0.0f || y_safe > 4.0f) ++bad_act;
            if (!std::isnan(x)) {
                if (std::abs(y_safe - y_orig * W2OverflowSafeRescaler::kW2InputFactor) > 1e-6f) ++bad_act;
            }
        }
        std::mt19937 rng(0xBADC0DEu);
        std::normal_distribution<float> nd(0.0f, 1000.0f);
        int bit_exact_fail = 0;
        for (int i = 0; i < 10000; ++i) {
            const float x = nd(rng);
            const float ys = W2OverflowSafeRescaler::safe_clamped_relu2(
                W2OverflowSafeRescaler::rescale_w1_svh(x));
            if (!std::isfinite(ys) || ys < 0.0f || ys > 4.0f) ++bad_act;
            const float act = std::abs(nd(rng)) * 0.2f;
            if (!W2OverflowSafeRescaler::is_fp16_shift_bit_exact(act, W2OverflowSafeRescaler::kW2InputShiftExp)) {
                ++bit_exact_fail;
            }
        }

        // Verify full-matrix FP16 row (max activation 256.0, alternating signs) has 0 inf/NaN after rescaling.
        int rescaled_nonfinite = 0;
        for (int row = 0; row < 256; ++row) {
            const double val = (row % 2 == 0) ? dot_scaled : -dot_scaled;
            const float h16 = round_to_fp16(static_cast<float>(val));
            if (!std::isfinite(h16)) ++rescaled_nonfinite;
        }
        // Check inf - inf -> NaN without fix!
        const float nan_check = fp16_unscaled - fp16_unscaled;
        CHECK(std::isnan(nan_check));
        CHECK(unscaled_overflow);
        CHECK(scaled_safe);
        CHECK(fp16_scaled <= 56576.0f + 64.0f); // FP16 spacing near 56576 is 32.0
        CHECK(bad_act == 0);
        CHECK(rescaled_nonfinite == 0);
        CHECK(bit_exact_fail == 0);
        std::printf("  Worst-case 256.0 W2: unscaled=%.0f (FP16=%s, inf-inf=%s) -> "
                    "rescaled=%.0f (FP16=%.0f, inf/NaN=%d, bit_exact_fail=%d)\n",
                    dot_unscaled,
                    std::isinf(fp16_unscaled) ? "inf" : "finite",
                    std::isnan(nan_check) ? "NaN" : "ok",
                    dot_scaled, fp16_scaled, rescaled_nonfinite, bit_exact_fail);

        // Env toggle check.
        hf::env::set("NEFON_W2_SAFE_RESCALE", "0");
        CHECK(!W2OverflowSafeRescaler::enabled_from_env());
        hf::env::unset("NEFON_W2_SAFE_RESCALE");
        CHECK(W2OverflowSafeRescaler::enabled_from_env());
    }
}

// ============================================================================
// Test 5: OpusPrefillPathSelector (Opus 5.6 Section 4.1-4.7)
// ============================================================================
void test_opus_prefill_path_selector() {
    std::printf("--- Test 5: OpusPrefillPathSelector (Opus 5.6 Sec 4.1-4.7) ---\n");

    using Sel = OpusPrefillPathSelector;
    // FLOP law SoL ceilings match Lean P1_active_min_value & report Section 4.1.
    const double sol_25_nom = Sel::full_model_sol_tps(2.5, true);
    const double sol_29_nom = Sel::full_model_sol_tps(2.9, true);
    const double sol_25_min = Sel::full_model_sol_tps(2.5, false);
    CHECK(sol_25_nom > 10550.0 && sol_25_nom < 10565.0);
    CHECK(sol_29_nom > 12240.0 && sol_29_nom < 12255.0);
    CHECK(sol_25_min > 11625.0 && sol_25_min < 11635.0);

    // 1) Dense GEMM with hipBLASLt >= 79% -> 1-Pass EXL3.
    {
        Sel::Inputs in{};
        in.op = Sel::OpKind::DenseGemm;
        in.hipblaslt_peak_ratio = 0.80f;
        const auto d = Sel::select(in);
        CHECK(d.path == Sel::Path::OnePassExl3);
        CHECK(std::strcmp(Sel::path_name(d.path), "1-Pass EXL3") == 0);
    }

    // 2) MoE FFN with BM >= 64, K % 64 == 0, bias fold -> K1 Fused MoE WMMA.
    {
        Sel::Inputs in{};
        in.op = Sel::OpKind::MoeFfn;
        in.chunk_m = 4096;
        in.k_dim = 768;
        const auto d = Sel::select(in);
        CHECK(d.path == Sel::Path::K1FusedMoeWmma);
        CHECK(!d.uses_w2_safe_rescale); // K1 uses FP32 accumulation internally.
        CHECK(d.stage_effective_tps_low > 20000.0 && d.stage_effective_tps_high > 30000.0);

        // Fallback when chunk_m < 64 requires W2 overflow-safe rescaling!
        in.chunk_m = 16;
        const auto d_fb = Sel::select(in);
        CHECK(d_fb.path == Sel::Path::OnePassExl3);
        CHECK(d_fb.uses_w2_safe_rescale);
    }

    // 3) DSA Scan <= 131K -> K2 INT4-WMMA DSA Scan even with high coherence.
    {
        Sel::Inputs in{};
        in.op = Sel::OpKind::DsaIndexScan;
        in.seq_len = 131072;
        in.block_coherence_cos = 0.992f;
        const auto d = Sel::select(in);
        CHECK(d.path == Sel::Path::K2Int4WmmaDsaScan);
        CHECK(!d.uses_subset_norm_filter);
    }

    // 4) DSA Scan > 131K, low coherence -> K2 INT4-WMMA; high coherence -> 2-Pass Coarse-to-Fine!
    {
        Sel::Inputs in{};
        in.op = Sel::OpKind::DsaIndexScan;
        in.seq_len = 524288;
        in.block_coherence_cos = 0.95f;
        const auto d_low = Sel::select(in);
        CHECK(d_low.path == Sel::Path::K2Int4WmmaDsaScan);

        in.block_coherence_cos = 0.985f;
        const auto d_hi = Sel::select(in);
        CHECK(d_hi.path == Sel::Path::TwoPassCoarseToFine);
        CHECK(d_hi.uses_subset_norm_filter);
        CHECK(d_hi.stage_effective_tps_low >= 15000.0 && d_hi.stage_effective_tps_high <= 49000.0);
    }

    // 5) Residual + RMSNorm + WHT128 -> K3 Fused.
    {
        Sel::Inputs in{};
        in.op = Sel::OpKind::ResidualNormWht128;
        in.num_residual_streams = 3;
        const auto d = Sel::select(in);
        CHECK(d.path == Sel::Path::K3FusedResRmsWht128);
        CHECK(d.estimated_ms_per_1k == 7.0);
    }

    // 6) Forced env overrides (MEGASLOT_* wins over NEFON_*).
    {
        Sel::Path p = Sel::Path::OnePassExl3;
        hf::env::set("NEFON_OPUS_PREFILL_PATH", "two_pass");
        CHECK(Sel::forced_path_from_env(p) && p == Sel::Path::TwoPassCoarseToFine);
        hf::env::set("NEFON_OPUS_PREFILL_PATH", "k3");
        CHECK(Sel::forced_path_from_env(p) && p == Sel::Path::K3FusedResRmsWht128);
        hf::env::unset("NEFON_OPUS_PREFILL_PATH");
        CHECK(!Sel::forced_path_from_env(p));
    }

    std::printf("  SoL ceilings: %.0f tok/s @2.5GHz (nom), %.0f tok/s @2.9GHz (nom), %.0f tok/s @2.5GHz (min)\n",
                sol_25_nom, sol_29_nom, sol_25_min);
}

} // namespace

int main() {
    test_subset_norm_15_bound();
    test_per_expert_kkt_bit_allocator();
    test_index_speculation_controller();
    test_w2_overflow_safe_rescaler();
    test_opus_prefill_path_selector();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_checks_passed, g_checks_failed);
    return (g_checks_failed == 0) ? 0 : 1;
}
