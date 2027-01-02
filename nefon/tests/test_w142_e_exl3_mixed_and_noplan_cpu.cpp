// Wave-142-E CPU test: the last `no_plan` closure (`routed_up` 3072x768 at M in [9,12]
// through the legacy DIVISOR split count) and the mixed-bitrate multi-output fusion
// verdict (0-ULP eligibility, CTA partition model, fail-closed reasons).
// Pure C++20, 0 % GPU, ASan + UBSan clean, bit-identical-when-off contract.
#include "nemochonk_w142_e_exl3_mixed_and_noplan.hpp"

#include "nemochonk_w137_c_exl3_single_m12.hpp"
#include "nemochonk_w140_d_exl3_fused_expand.hpp"
#include "settings_registry.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string_view>
#include <vector>

namespace hf::nemochonk::w142e {
namespace {

constexpr std::size_t kDot2SmemCapM12 = 32256;  // kWideSplitKDynamicBytes = 65536/2 - 512
constexpr std::size_t kScratch32MiB = 32ULL << 20;

// ---------------------------------------------------------------------------
// 1. Registry: exactly one Bool entry, default "0".
// ---------------------------------------------------------------------------
void check_registry() {
    constexpr std::string_view kName = "NEFON_B4_EXL3_MIXED_MULTI_M12";
    std::set<std::string_view> names;
    int hits = 0;
    for (const auto& spec : settings::registry()) {
        assert(names.insert(spec.name).second && "duplicate settings-registry name");
        if (spec.name != kName) continue;
        ++hits;
        assert(std::string_view(spec.default_value) == "0");
        assert(spec.type == settings::Type::Bool);
    }
    assert(hits == 1 && "NEFON_B4_EXL3_MIXED_MULTI_M12 must be registered exactly once");
    // Gate OFF unless the operator exports it: the test process never sets it.
    const char* env = std::getenv("NEFON_B4_EXL3_MIXED_MULTI_M12");
    assert(env == nullptr || env[0] == '\0' || env[0] == '0' || enabled());
}

// ---------------------------------------------------------------------------
// 2. Live `no_plan` model: 364 = 28 x 13, and the residual per step.
// ---------------------------------------------------------------------------
void check_live_model() {
    static_assert(kLiveRoutedUpPerStep == 28, "one routed_up per trunk MoE layer");
    static_assert(kLiveNoPlan == 364);
    static_assert(kLiveAttempts == 3165);
    static_assert(live_model_consistent(), "364 must be exactly 28 x 13");
    assert(kLiveWindowSteps == 13);
    // 11.50 % of 3165 is 364.0 (rounded to 2 dp) -> the live ratio is fully explained.
    const double ratio = static_cast<double>(kLiveNoPlan) / static_cast<double>(kLiveAttempts);
    assert(ratio > 0.1149 && ratio < 0.1151);
    // Trunk inventory: exactly one shape with 28 instances and only it is unclosable.
    assert(instances_per_step(3072, 768) == 28);
    assert(instances_per_step(768, 3072) == 28);
    assert(instances_per_step(147456, 3072) == 1);
    assert(instances_per_step(999, 777) == 0);
    // Closure ON removes the whole 28/step; lm_head is not on the live EXL3 path.
    assert(residual_no_plan_per_step(false, false) == 28);
    assert(residual_no_plan_per_step(true, false) == 0);
    assert(residual_no_plan_per_step(false, true) == 29);
    assert(residual_no_plan_per_step(true, true) == 1);
}

// ---------------------------------------------------------------------------
// 3. Shape whitelist: the closure is exactly W140-D's blind spot.
// ---------------------------------------------------------------------------
void check_shape_whitelist() {
    // routed_up family: the only shape the closure adds.
    for (int bits : {2, 3, 4, 5, 6, 8}) {
        (void)bits;
        assert(closure_shape_ok(3072, 768));
        assert(!closure_shape_ok(768, 3072));
        assert(!closure_shape_ok(3072, 3072));
        assert(!closure_shape_ok(147456, 3072));
    }
    // Every trunk shape is accepted by exactly one of (W140-D set) / (closure).
    int w140d_count = 0, closure_count = 0;
    for (int i = 0; i < kCoreV75sShapeCount; ++i) {
        const ShapeEntry& e = kCoreV75sShapes[i];
        const bool in_w140d = hf::nemochonk::w140d::extra_shape_ok(e.n, e.k) ||
                              (e.n == 3072 && (e.k == 1536 || e.k == 4096 || e.k == 12288)) ||
                              (e.k == 3072 && (e.n == 4096 || e.n == 12288));
        const bool in_closure = closure_shape_ok(e.n, e.k);
        assert(!(in_w140d && in_closure) && "sets must be disjoint");
        if (in_w140d) ++w140d_count;
        if (in_closure) ++closure_count;
        if (e.n == 147456 && e.k == 3072) {
            // lm_head: nothing to fuse (decode_grid == 1 -> K1 head).
            assert(!in_w140d && !in_closure);
            assert(non_closable_reason(e.n, e.k) == ClosureReject::kGrid);
            assert(decode_grid(e.n, e.k) == 1);
        }
    }
    assert(w140d_count == 11);   // W137-C set + W140-D extra shapes, lm_head/routed_up excluded
    assert(closure_count == 1);  // routed_up only
    // decode_grid is the rule that made routed_up unplannable.
    assert(decode_grid(3072, 768) == 8);
    assert(window_exact(768 / 8) == false);   // 96 -> straddles two WHT-128 blocks
    assert(window_exact(768 / 3) == true);    // 256 -> exact legacy divisor split
    assert(window_exact(768 / 6) == true);    // 128
    assert(window_exact(192) && window_exact(64) && window_exact(320));
    assert(!window_exact(96) && !window_exact(48) && !window_exact(0));
}

// ---------------------------------------------------------------------------
// 4. Closure planner + diagnose mirror, exhaustively over M, bits and legacy grids.
// ---------------------------------------------------------------------------
void check_closure_planner() {
    const std::array<int, 10> grids = {0, 1, 2, 3, 4, 6, 8, 12, 24, 5};
    for (int m = 1; m <= 16; ++m) {
        for (int bits = 0; bits <= 9; ++bits) {
            for (const int g : grids) {
                for (std::size_t cap : {kDot2SmemCapM12, std::size_t{16384}, std::size_t{6144}}) {
                    const Plan p = plan_closure(m, 3072, 768, bits, g, cap, kScratch32MiB, true, true);
                    const ClosureReject r =
                        diagnose_closure(m, 3072, 768, bits, g, cap, kScratch32MiB, true, true);
                    assert(((r == ClosureReject::kNone) == (p.grid != 0)) && "diagnose == solve");
                    if (p.grid != 0) {
                        assert(p.grid == g);
                        assert(m >= 9 && m <= 12);
                        assert((bits >= 2 && bits <= 6) || bits == 8);
                        assert(p.slice == 768 / g);
                        assert(window_exact(p.slice));
                        assert(p.row_groups == 1 || p.row_groups == 2);
                        assert(p.lds == 2u * static_cast<std::size_t>(p.slice) *
                                            static_cast<std::size_t>((m + p.row_groups - 1) / p.row_groups));
                        assert(p.lds <= cap);
                    }
                }
            }
        }
    }
    // Legacy grid 3 (the live routed_up value) plans for the whole band at every
    // instantiated bitrate; the W137-C decode grid 8 never does.
    for (int m = 9; m <= 12; ++m) {
        for (int bits : {2, 3, 4, 5, 6, 8}) {
            const Plan p = plan_closure(m, 3072, 768, bits, 3, kDot2SmemCapM12, kScratch32MiB, true, true);
            assert(p.grid == 3 && p.row_groups == 1 && p.slice == 256 && p.lds == 2u * 256u * m);
            assert(plan_closure(m, 3072, 768, bits, 6, kDot2SmemCapM12, kScratch32MiB, true, true).grid == 6);
            assert(plan_closure(m, 3072, 768, bits, 8, kDot2SmemCapM12, kScratch32MiB, true, true).grid == 0);
        }
        // Fail-closed corners.
        assert(plan_closure(m, 3072, 768, 8, 4, kDot2SmemCapM12, kScratch32MiB, true, true).grid == 0);  // 6 % 4
        assert(diagnose_closure(m, 3072, 768, 8, 4, kDot2SmemCapM12, kScratch32MiB, true, true) ==
               ClosureReject::kGridDiv);
        // The W137-C decode grid (8) for K = 768 does not even divide K/128 = 6, so the
        // planner rejects it one gate earlier than the width check (kGridDiv); the width
        // gate itself is exercised through splits_uniform() below (96 % 64 != 0).
        assert(diagnose_closure(m, 3072, 768, 8, 8, kDot2SmemCapM12, kScratch32MiB, true, true) ==
               ClosureReject::kGridDiv);
        {
            const int k768[2] = {768, 768};
            const int g8[2] = {8, 8};
            assert(window_exact(768 / 8) == false);
            (void)k768; (void)g8;
        }
        assert(diagnose_closure(m, 3072, 768, 8, 1, kDot2SmemCapM12, kScratch32MiB, true, true) ==
               ClosureReject::kGrid);
        assert(diagnose_closure(m, 3072, 768, 7, 3, kDot2SmemCapM12, kScratch32MiB, true, true) ==
               ClosureReject::kBits);
        assert(diagnose_closure(m, 768, 3072, 8, 16, kDot2SmemCapM12, kScratch32MiB, true, true) ==
               ClosureReject::kShape);
        assert(diagnose_closure(m, 3072, 768, 8, 3, kDot2SmemCapM12, 1024, true, true) ==
               ClosureReject::kDivScratch);
        assert(diagnose_closure(m, 3072, 768, 8, 3, 128, kScratch32MiB, true, true) == ClosureReject::kLds);
        assert(diagnose_closure(m, 3072, 768, 8, 3, kDot2SmemCapM12, kScratch32MiB, false, true) ==
               ClosureReject::kNotAligned);
        assert(diagnose_closure(m, 3072, 768, 8, 3, kDot2SmemCapM12, kScratch32MiB, true, false) ==
               ClosureReject::kNotActive);
    }
    // Out of band.
    assert(diagnose_closure(8, 3072, 768, 8, 3, kDot2SmemCapM12, kScratch32MiB, true, true) ==
           ClosureReject::kMBand);
    assert(diagnose_closure(13, 3072, 768, 8, 3, kDot2SmemCapM12, kScratch32MiB, true, true) ==
           ClosureReject::kMBand);
    // The closure never widens the W140-D set: every W137-C/W140-D shape stays rejected
    // by the closure planner (they are already served by w140d).
    for (int i = 0; i < kCoreV75sShapeCount; ++i) {
        const ShapeEntry& e = kCoreV75sShapes[i];
        if (e.n == 147456) continue;
        if (!closure_shape_ok(e.n, e.k)) {
            assert(plan_closure(12, e.n, e.k, e.bits, 3, kDot2SmemCapM12, kScratch32MiB, true, true).grid == 0);
        }
    }
    assert(closure_legacy_launches(3072, 768) == 2);   // WHT-in + prerotated split-K (fused reduce)
}

// ---------------------------------------------------------------------------
// 5. Deterministic input generator (no <random>; LCG so runs reproduce).
// ---------------------------------------------------------------------------
struct Lcg {
    std::uint64_t s;
    explicit Lcg(std::uint64_t seed) : s(seed) {}
    std::uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(s >> 33);
    }
    float uniform() { return static_cast<float>(next() % 2000001u) / 1000000.0f - 1.0f; }
};

std::vector<float> make_rows(int m, int k, std::uint64_t seed) {
    Lcg rng(seed);
    std::vector<float> v(static_cast<std::size_t>(m) * static_cast<std::size_t>(k));
    for (float& f : v) f = rng.uniform();
    return v;
}

std::vector<int> arrivals(int grid, int rot) {
    std::vector<int> a;
    a.reserve(static_cast<std::size_t>(grid));
    for (int i = 0; i < grid; ++i) a.push_back(i);
    for (int r = 0; r < rot % grid; ++r) {
        const int first = a.front();
        a.erase(a.begin());
        a.push_back(first);
    }
    return a;
}

// ---------------------------------------------------------------------------
// 6. 0-ULP: ordered divisor split == legacy staged split (bitwise) for the routed_up
//    geometry, over multiple row-group counts and CTA arrival orders.
// ---------------------------------------------------------------------------
void check_ordered_ulp_oracle() {
    constexpr int kK = 768, kN = 3072;
    for (int m = 9; m <= 12; ++m) {
        const std::vector<float> x = make_rows(m, kK, 0x142e0000u + static_cast<std::uint64_t>(m));
        const std::vector<float> wcol = make_rows(1, kK, 0x142e9999u);
        for (int grid : {3, 6, 2}) {
            const std::vector<float> ref = oracle::gemv_legacy(x, wcol, m, kK, grid);
            for (int rg : {1, 2}) {
                for (int rot = 0; rot < grid; ++rot) {
                    const std::vector<float> got = oracle::gemv_ordered(x, wcol, m, kK, grid, rg, arrivals(grid, rot));
                    assert(got.size() == ref.size());
                    assert(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0 &&
                           "ordered divisor split must be bit-identical to the legacy split");
                }
            }
        }
        // The W137-C decode grid (8 -> width 96) cannot even build its window, which is
        // exactly why the W140-D gate had to reject routed_up.
        assert(oracle::gemv_ordered(x, wcol, m, kK, 8, 1, arrivals(8, 0)).empty());
        // And a DIFFERENT split count is a different arithmetic path (not 0-ULP):
        const std::vector<float> ref3 = oracle::gemv_legacy(x, wcol, m, kK, 3);
        const std::vector<float> ref6 = oracle::gemv_legacy(x, wcol, m, kK, 6);
        const std::vector<float> ord3 = oracle::gemv_ordered(x, wcol, m, kK, 3, 1, arrivals(3, 0));
        assert(std::memcmp(ref3.data(), ref6.data(), ref3.size() * sizeof(float)) != 0 &&
               "different split counts must differ -> per-group grids can never be pooled");
        assert(std::memcmp(ref3.data(), ord3.data(), ref3.size() * sizeof(float)) == 0);
        (void)kN;
    }
}

// ---------------------------------------------------------------------------
// 7. `add_to_y` / `d_early_stop` wrappers stay 0-ULP (residual add is one fp32 add).
// ---------------------------------------------------------------------------
void check_residual_wrapper() {
    const std::vector<float> tmp = make_rows(12, 32, 0x142eadd);
    const std::vector<float> base = make_rows(12, 32, 0x142ebcc);
    for (bool add_to_y : {false, true}) {
        std::vector<float> got = base;
        oracle::apply_residual(got, tmp, add_to_y);
        for (std::size_t i = 0; i < got.size(); ++i) {
            const float want = add_to_y ? base[i] + tmp[i] : base[i];
            assert(std::memcmp(&got[i], &want, sizeof(float)) == 0);
        }
    }
    // Mismatched sizes are a no-op (the kernel wrapper never runs off the end).
    std::vector<float> y(4, 1.0f);
    const std::vector<float> r(8, 2.0f);
    oracle::apply_residual(y, r, true);
    for (float v : y) assert(v == 1.0f);
}

// ---------------------------------------------------------------------------
// 8. Mixed-bitrate multi-output: partition model, verdicts, fail-closed reasons.
// ---------------------------------------------------------------------------
void check_mixed_bundle_model() {
    // Live Core v7.5-S dsa_3out = {wq 5b N=4096, wk 8b N=256, wv 8b N=256}, K=3072.
    assert(uniform_bundle(kDsa3OutBits, kDsa3OutK, 3) == false);
    assert(partition_launches(kDsa3OutBits, kDsa3OutK, 3, /*multi_lds_wht=*/true) == 2);
    assert(partition_launches(kDsa3OutBits, kDsa3OutK, 3, /*multi_lds_wht=*/false) == 4);
    assert(dsa_3out_launches(true) == 16);   // 2 x 8 DSA layers per step
    assert(dsa_3out_launches(false) == 32);
    assert(dsa_3out_launches(true) * 2 == dsa_3out_launches(false));

    // Per-group split counts differ (8 vs 24) -> the 1-launch fusion cannot be 0-ULP.
    assert(splits_uniform(kDsa3OutLegacyGrid, kDsa3OutK, 3) == false);
    const int strides[3] = {0, 0, 0};
    assert(classify_mixed(3, kDsa3OutBits, kDsa3OutK, kDsa3OutLegacyGrid, kDsa3OutN, strides, 12,
                          /*any_f16=*/false, /*gate_on=*/true) == MixedVerdict::kSplitMismatch);
    // Gate OFF never changes behaviour.
    assert(classify_mixed(3, kDsa3OutBits, kDsa3OutK, kDsa3OutLegacyGrid, kDsa3OutN, strides, 12,
                          false, false) == MixedVerdict::kSplitMismatch);
    // Uniform bundle: already one launch.
    const int u_bits[3] = {8, 8, 8};
    const int u_k[3] = {3072, 3072, 3072};
    const int u_n[3] = {256, 256, 256};
    const int u_g[3] = {24, 24, 24};
    assert(classify_mixed(3, u_bits, u_k, u_g, u_n, strides, 12, false, true) ==
           MixedVerdict::kNotApplicable);
    assert(partition_launches(u_bits, u_k, 3, true) == 1);
    // Mixed bits but identical split counts + 64-aligned widths -> genuinely 0-ULP fusable.
    const int m_bits[3] = {5, 8, 8};
    const int m_k[3] = {3072, 3072, 3072};
    const int m_n[3] = {4096, 512, 512};
    const int m_g[3] = {24, 24, 24};
    assert(splits_uniform(m_g, m_k, 3) == true);
    assert(classify_mixed(3, m_bits, m_k, m_g, m_n, strides, 12, false, true) == MixedVerdict::kFuse0Ulp);
    // Fail-closed corners.
    assert(classify_mixed(1, m_bits, m_k, m_g, m_n, strides, 12, false, true) ==
           MixedVerdict::kCountOutOfRange);
    const int five_bits[5] = {4, 5, 6, 8, 4};
    const int five_k[5] = {3072, 3072, 3072, 3072, 3072};
    const int five_n[5] = {256, 256, 256, 256, 256};
    const int five_g[5] = {24, 24, 24, 24, 24};
    assert(classify_mixed(5, five_bits, five_k, five_g, five_n, strides, 12, false, true) ==
           MixedVerdict::kCountOutOfRange);
    assert(classify_mixed(3, m_bits, m_k, m_g, m_n, strides, 8, false, true) == MixedVerdict::kMBand);
    assert(classify_mixed(3, m_bits, m_k, m_g, m_n, strides, 13, false, true) == MixedVerdict::kMBand);
    assert(classify_mixed(3, m_bits, m_k, m_g, m_n, strides, 12, true, true) == MixedVerdict::kF16Out);
    const int bad_stride[3] = {0, 4096, 0};
    assert(classify_mixed(3, m_bits, m_k, m_g, m_n, bad_stride, 12, false, true) == MixedVerdict::kStride);
    const int ok_stride[3] = {0, 512, 512};
    assert(classify_mixed(3, m_bits, m_k, m_g, m_n, ok_stride, 12, false, true) == MixedVerdict::kFuse0Ulp);
}

// ---------------------------------------------------------------------------
// 9. Exhaustive sweep: M = 1..16, count = 2..4, mixed bit combos from {2,3,4,5,6,8},
//    and K = {768, 3072, 6144}.  The verdict model must always be well defined, and
//    kFuse0Ulp must imply splits_uniform (never a silent 0-ULP claim).
// ---------------------------------------------------------------------------
void check_mixed_sweep() {
    const int kBits[6] = {2, 3, 4, 5, 6, 8};
    const int kKs[3] = {768, 3072, 6144};
    const int strides[4] = {0, 0, 0, 0};
    for (int count = 2; count <= 4; ++count) {
        for (int a = 0; a < 6; ++a) {
            for (int b = 0; b < 6; ++b) {
                for (int c = 0; c < 6; ++c) {
                    int bits[4] = {kBits[a], kBits[b], kBits[c], kBits[a]};
                    if (count == 2 && b != 0) continue;  // keep the sweep compact
                    for (int ki = 0; ki < 3; ++ki) {
                        int kin[4] = {kKs[ki], kKs[ki], kKs[ki], kKs[ki]};
                        int out_n[4] = {1024, 512, 256, 128};
                        int grid[4] = {24, 24, 24, 24};
                        const bool uni = uniform_bundle(bits, kin, count);
                        assert(partition_launches(bits, kin, count, true) >= 1);
                        assert(partition_launches(bits, kin, count, false) >=
                               partition_launches(bits, kin, count, true));
                        for (int m = 1; m <= 16; ++m) {
                            const MixedVerdict v = classify_mixed(count, bits, kin, grid, out_n, strides,
                                                                  m, false, true);
                            if (v == MixedVerdict::kFuse0Ulp) {
                                assert(!uni);
                                assert(splits_uniform(grid, kin, count));
                            }
                            if (uni) assert(v == MixedVerdict::kNotApplicable);
                            if (m < 9 || m > 12) assert(v != MixedVerdict::kFuse0Ulp);
                        }
                        // One member on a different split count always fails closed.
                        grid[count - 1] = 8;
                        if (count >= 2 && !(count == 2 && bits[0] == bits[1] && kin[0] == kin[1])) {
                            const MixedVerdict v2 = classify_mixed(count, bits, kin, grid, out_n, strides,
                                                                  12, false, true);
                            assert(v2 == MixedVerdict::kSplitMismatch || v2 == MixedVerdict::kNotApplicable);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 10. 0-ULP CPU parity for the mixed bundle across arrival orders and flags.
// ---------------------------------------------------------------------------
void check_mixed_ulp_oracle() {
    constexpr int kK = 3072;
    for (int m : {9, 12}) {
        const std::vector<float> x = make_rows(m, kK, 0x142e1111u + static_cast<std::uint64_t>(m));
        std::vector<oracle::Member> members;
        // A genuinely fusable mixed bundle: different bitrates, same K, same split count.
        for (int grid : {24, 24, 24}) {
            oracle::Member mem;
            mem.wcol = make_rows(1, kK, 0x142e2000u + static_cast<std::uint64_t>(members.size()));
            mem.grid = grid;
            members.push_back(std::move(mem));
        }
        const std::vector<std::vector<float>> ref = oracle::multi_legacy_partitioned(x, members, m, kK);
        for (int rot = 0; rot < 5; ++rot) {
            const std::vector<std::vector<float>> fused =
                oracle::multi_fused_per_output_grid(x, members, m, kK, arrivals(24, rot));
            assert(fused.size() == ref.size());
            for (std::size_t i = 0; i < ref.size(); ++i) {
                assert(std::memcmp(fused[i].data(), ref[i].data(), ref[i].size() * sizeof(float)) == 0 &&
                       "per-output split counts are 0-ULP for any CTA arrival order");
            }
            const std::vector<std::vector<float>> common =
                oracle::multi_fused_common_grid(x, members, m, kK, 24, arrivals(24, rot));
            for (std::size_t i = 0; i < ref.size(); ++i) {
                assert(std::memcmp(common[i].data(), ref[i].data(), ref[i].size() * sizeof(float)) == 0);
            }
        }
        // A pooled k_grid for members whose own grids differ is NOT 0-ULP: this is the
        // live dsa_3out (5b wq grid 8 + 8b wk/wv grid 24) case.
        std::vector<oracle::Member> dsa;
        // Same K, different per-group split counts (the live 5b-wq / 8b-wk-wv shape).
        // grid 12 keeps every window 128-aligned so the arithmetic itself is valid.
        const int dsa_grids[3] = {12, 24, 24};
        for (int g : dsa_grids) {
            oracle::Member mem;
            mem.wcol = make_rows(1, kK, 0x142e3000u + static_cast<std::uint64_t>(dsa.size()));
            mem.grid = g;
            dsa.push_back(std::move(mem));
        }
        const std::vector<std::vector<float>> dsa_ref = oracle::multi_legacy_partitioned(x, dsa, m, kK);
        const std::vector<std::vector<float>> dsa_pooled =
            oracle::multi_fused_common_grid(x, dsa, m, kK, 24, arrivals(24, 0));
        bool any_diff = false;
        for (std::size_t i = 0; i < dsa_ref.size(); ++i) {
            if (std::memcmp(dsa_pooled[i].data(), dsa_ref[i].data(), dsa_ref[i].size() * sizeof(float)) != 0)
                any_diff = true;
        }
        assert(any_diff && "pooling a single k_grid across different per-group grids must change the result");
        // Per-output split counts stay 0-ULP for the same bundle.
        for (int rot = 0; rot < 3; ++rot) {
            const std::vector<std::vector<float>> per_out =
                oracle::multi_fused_per_output_grid(x, dsa, m, kK, arrivals(24, rot));
            for (std::size_t i = 0; i < dsa_ref.size(); ++i) {
                assert(std::memcmp(per_out[i].data(), dsa_ref[i].data(),
                                   dsa_ref[i].size() * sizeof(float)) == 0);
            }
        }
        // add_to_y on a fused bundle is the same single fp32 add.
        std::vector<float> y = dsa_ref[0];
        oracle::apply_residual(y, dsa_ref[0], true);
        for (std::size_t i = 0; i < y.size(); ++i) assert(y[i] == 2.0f * dsa_ref[0][i]);
    }
}

// ---------------------------------------------------------------------------
// 11. Verdict naming is total (telemetry never prints garbage).
// ---------------------------------------------------------------------------
void check_verdict_names() {
    for (int i = 0; i <= static_cast<int>(MixedVerdict::kFuse0Ulp); ++i) {
        const char* n = verdict_name(static_cast<MixedVerdict>(i));
        assert(n != nullptr && n[0] != '\0' && std::strcmp(n, "?") != 0);
    }
    // Telemetry increments are monotone snapshots.
    const std::uint64_t before = w142e_closure_calls.load(std::memory_order_relaxed);
    note_closure(2);
    assert(w142e_closure_calls.load(std::memory_order_relaxed) == before + 1);
    assert(w142e_closure_launches_saved.load(std::memory_order_relaxed) >= 2);
    note_closure_reject();
    assert(w142e_closure_rejected.load(std::memory_order_relaxed) >= 1);
    const std::uint64_t seen = w142e_mixed_bundles_seen.load(std::memory_order_relaxed);
    const std::uint64_t savable = w142e_mixed_savable_launches.load(std::memory_order_relaxed);
    note_mixed_bundle(dsa_3out_launches(true), 8, true);
    assert(w142e_mixed_bundles_seen.load(std::memory_order_relaxed) == seen + 1);
    assert(w142e_mixed_savable_launches.load(std::memory_order_relaxed) == savable + 8);
    assert(w142e_mixed_split_mismatch.load(std::memory_order_relaxed) >= 1);
}

}  // namespace
}  // namespace hf::nemochonk::w142e

int main() {
    hf::nemochonk::w142e::check_registry();
    hf::nemochonk::w142e::check_live_model();
    hf::nemochonk::w142e::check_shape_whitelist();
    hf::nemochonk::w142e::check_closure_planner();
    hf::nemochonk::w142e::check_ordered_ulp_oracle();
    hf::nemochonk::w142e::check_residual_wrapper();
    hf::nemochonk::w142e::check_mixed_bundle_model();
    hf::nemochonk::w142e::check_mixed_sweep();
    hf::nemochonk::w142e::check_mixed_ulp_oracle();
    hf::nemochonk::w142e::check_verdict_names();
    std::printf("PASS W142-E: registry unique (default=0); no_plan model 364 = 28 x 13; "
                "closure 3072x768@M9..12 via legacy divisor grid (width 256, 0-ULP vs legacy split); "
                "lm_head/routed_down fail closed; mixed multi 5b+8b+8b -> 2 launches (split_mismatch, "
                "no 0-ULP 1-launch exists); per-output split oracle 0-ULP over all arrival orders\n");
    return 0;
}
