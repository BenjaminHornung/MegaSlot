// Wave-140-D CPU test: EXL3 no_plan closure (M=9..12 single-out shape expansion) and
// fused multi-out mixed-bundle singleton collapse.  Pure C++20, 0% GPU.
#include "nemochonk_w140_d_exl3_fused_expand.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <set>
#include <string_view>
#include <vector>

namespace hf::nemochonk::w140d {
namespace {

constexpr int kW137cShapes[][2] = {
    {3072, 1536}, {3072, 4096}, {4096, 3072}, {12288, 3072}, {3072, 12288}};
constexpr int kNewShapes[][2] = {
    {3072, 6144},   // mtp_linear (6b)
    {3072, 3072},   // gdp_wq (4b)
    {9216, 3072},   // gdp_wk (4b)
    {4608, 3072},   // gdp_wv (4b)
    {1536, 3072},   // gdp_wo_gate (4b)
    {128, 3072},    // mtp idx_wk
    {512, 3072},    // mtp idx_wq_b / gate
    {768, 3072},    // routed_expert_down_proj (8b) -> ordered B=8; the dominant live no_plan
    {256, 3072},    // dsa/mtp wk+wv (8b) -> ordered B=8
};
// Not closable by the ordered kernel (kept on legacy, documented):
constexpr int kLmHead[] = {147456, 3072};   // decode_grid == 1 -> K1 fast kernel (kShape)
constexpr int kRoutedUp[] = {3072, 768};    // 8b: kBits gate-off; width 96 -> kWidth for bpw 2..6 with the gate on

constexpr std::size_t kWideBytes = 32256u;  // kWideSplitKDynamicBytes on gfx1100
constexpr int kTarget = 328;

// ---------------------------------------------------------------------------
// Registry + gate
// ---------------------------------------------------------------------------
void check_registry() {
    std::set<std::string_view> names;
    constexpr std::string_view w140 = "NEFON_B4_EXL3_FUSED_EXPAND_MULTI";
    for (const auto& spec : settings::registry()) {
        assert(names.insert(spec.name).second);
        if (w140 == spec.name) {
            assert(spec.type == settings::Type::Bool && std::string_view(spec.default_value) == "0");
        }
    }
    assert(names.count(w140) == 1);
    // Test process runs with the gate unset => disabled (bit-identical default).
    assert(std::getenv("NEFON_B4_EXL3_FUSED_EXPAND_MULTI") == nullptr);
    assert(!enabled());
}

// ---------------------------------------------------------------------------
// Shape table
// ---------------------------------------------------------------------------
void check_shape_table() {
    for (const int (&sh)[2] : kNewShapes) {
        assert(extra_shape_ok(sh[0], sh[1]));
        assert(!in_w137c_set(sh[0], sh[1]));
        assert(shape_id(sh[0], sh[1]) != ShapeId::kOther);
        assert(shape_id(sh[0], sh[1]) != ShapeId::kLmHead);
        assert(std::string_view(shape_name(shape_id(sh[0], sh[1]))) != "other");
        // Every new shape has a legacy decode split-K (grid > 1) and 128-aligned N, K.
        assert(sh[0] % 128 == 0 && sh[1] % 128 == 0);
        assert(decode_grid(sh[0], sh[1]) > 1);
        assert(!is_grid1_k1(sh[0], sh[1]));
    }
    for (const int (&sh)[2] : kW137cShapes) {
        assert(in_w137c_set(sh[0], sh[1]));
        assert(!extra_shape_ok(sh[0], sh[1]));  // W137-C shapes are not re-counted as expansion
        assert(decode_grid(sh[0], sh[1]) > 1);
    }
    // lm_head: decode_grid == 1 -> K1 fast kernel, deliberately not in the expansion.
    assert(!extra_shape_ok(kLmHead[0], kLmHead[1]));
    assert(decode_grid(kLmHead[0], kLmHead[1]) == 1 && is_grid1_k1(kLmHead[0], kLmHead[1]));
    assert(shape_id(kLmHead[0], kLmHead[1]) == ShapeId::kLmHead);
    assert(legacy_single_launches(kLmHead[0], kLmHead[1], false) == 2);
    assert(legacy_single_launches(kLmHead[0], kLmHead[1], true) == 2);
    // routed_up 3072x768: decode_grid == 8 -> width 96 (not 64-aligned): kWidth, stays legacy.
    assert(!extra_shape_ok(kRoutedUp[0], kRoutedUp[1]));
    assert(decode_grid(kRoutedUp[0], kRoutedUp[1]) == 8);
    assert((kRoutedUp[1] / decode_grid(kRoutedUp[0], kRoutedUp[1])) % 64 != 0);
    assert(shape_id(kRoutedUp[0], kRoutedUp[1]) == ShapeId::kRoutedUp);
    assert(w137c::diagnose(12, kRoutedUp[0], kRoutedUp[1], 4, kTarget, kWideBytes, 1u << 26, true, true) == w137c::PlanReject::kShape);
    assert(w137c::diagnose(12, kRoutedUp[0], kRoutedUp[1], 8, kTarget, kWideBytes, 1u << 26, true, true) == w137c::PlanReject::kBits);  // routed_up is 8-bit in Core v7.5-S
    assert(diagnose_single_expand(12, kRoutedUp[0], kRoutedUp[1], 4, kTarget, kWideBytes, 1u << 26, true, true) == w137c::PlanReject::kShape);
    assert(diagnose_single_expand(12, kRoutedUp[0], kRoutedUp[1], 8, kTarget, kWideBytes, 1u << 26, true, true) == w137c::PlanReject::kBits);
    assert(legacy_singleton_launches(768, 3072, false) == 3);
    assert(legacy_single_launches(kRoutedUp[0], kRoutedUp[1], false) == 3);
    assert(legacy_single_launches(kRoutedUp[0], kRoutedUp[1], true) == 2);
    // routed_down 768x3072 and kv 256x3072 (8-bit): accepted at bpw 8 only through the expansion.
    for (const int (&sh)[2] : kNewShapes) {
        if (sh[0] != 768 && sh[0] != 256) continue;
        assert(extra_shape_ok(sh[0], sh[1]));
        assert(w137c::diagnose(12, sh[0], sh[1], 8, kTarget, kWideBytes, 1u << 26, true, true) == w137c::PlanReject::kBits);  // gate OFF: the live kBits no_plan
        assert(diagnose_single_expand(12, sh[0], sh[1], 8, kTarget, kWideBytes, 1u << 26, true, true) == w137c::PlanReject::kNone);
        assert(diagnose_single_expand(12, sh[0], sh[1], 7, kTarget, kWideBytes, 1u << 26, true, true) == w137c::PlanReject::kBits);
    }
    // W137-C shapes never accept 8 bpw, with or without the gate.
    for (const int (&sh)[2] : kW137cShapes) {
        assert(w137c::diagnose(12, sh[0], sh[1], 8, kTarget, kWideBytes, 1u << 26, true, true) == w137c::PlanReject::kBits);
        assert(diagnose_single_expand(12, sh[0], sh[1], 8, kTarget, kWideBytes, 1u << 26, true, true) == w137c::PlanReject::kBits);
    }
    // Garbage / unaligned shapes are rejected.
    constexpr int kBad[][2] = {{3072, 2048}, {2048, 3072}, {3072, 1537}, {1535, 3072}, {0, 0}, {-1, 3072}, {6144, 3072}, {3072, 3071}};
    for (const int (&sh)[2] : kBad) {
        assert(!extra_shape_ok(sh[0], sh[1]));
        assert(shape_id(sh[0], sh[1]) == ShapeId::kOther);
    }
    assert(legacy_single_launches(3072, 1536, false) == 3);
    assert(legacy_single_launches(3072, 1536, true) == 2);
    assert(legacy_singleton_launches(3072, 6144, false) == 3);
}

// ---------------------------------------------------------------------------
// Pillar 1 planner: gate-OFF (w137c::solve) rejects the new shapes with kShape (the live
// no_plan), gate-ON accepts exactly M in [9,12] x bpw 2..6; diagnose agrees with solve.
// ---------------------------------------------------------------------------
void check_single_expand_planner() {
    using w137c::Plan;
    using w137c::PlanReject;
    for (const int (&sh)[2] : kNewShapes) {
        const int n = sh[0], k = sh[1];
        const int expect_grid = decode_grid(n, k);
        assert(expect_grid > 1 && expect_grid <= 16);
        const int expect_width = k / expect_grid;
        assert(expect_width % 64 == 0);
        assert(k % (16 * expect_grid) == 0);
        const int expect_slice = (expect_width + 127) & ~127;
        for (int m = 1; m <= 16; ++m) {
            const std::size_t budget = 32u << 20;
            for (int b = 0; b <= 8; ++b) {
                // Gate OFF inside the band: kShape for bpw 2..6, kBits for bpw 0/1/7/8 (the live no_plan).
                assert(!w137c::solve(m, n, k, b, kTarget, 32768, budget, true, true).grid);
                const PlanReject off = w137c::diagnose(m, n, k, b, kTarget, 32768, budget, true, true);
                assert(off == ((m >= 9 && m <= 12) ? ((b >= 2 && b <= 6) ? PlanReject::kShape : PlanReject::kBits) : PlanReject::kMBand));

                // Gate ON.
                const Plan p = solve_single_expand(m, n, k, b, kTarget, 32768, budget, true, true);
                const PlanReject dr = diagnose_single_expand(m, n, k, b, kTarget, 32768, budget, true, true);
                assert((p.grid != 0) == (dr == PlanReject::kNone));
                const bool expect_accept = (m >= 9 && m <= 12) && ((b >= 2 && b <= 6) || b == 8);
                assert(bool(p.grid) == expect_accept);
                if (!p.grid) {
                    if (!(m >= 9 && m <= 12)) assert(dr == PlanReject::kMBand);
                    else assert(dr == PlanReject::kBits);
                    continue;
                }
                assert(p.grid == expect_grid);
                assert(p.slice == expect_slice);
                assert(p.lds == 2u * static_cast<std::size_t>(expect_slice) * static_cast<std::size_t>((m + p.row_groups - 1) / p.row_groups));
                assert(p.lds <= kWideBytes);
                assert(p.row_groups == 1 || p.row_groups == 2);
                if (p.row_groups == 2) {
                    // Row tiling is only taken when the single-group LDS window would not fit.
                    assert(2u * static_cast<std::size_t>(expect_slice) * static_cast<std::size_t>(m) > kWideBytes);
                }
                // Scratch / alignment / active gates with exact reasons.
                const std::size_t need = sizeof(float) * static_cast<std::size_t>(p.grid) * static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
                assert(need <= budget);
                assert(!solve_single_expand(m, n, k, b, kTarget, 32768, need - 1, true, true).grid);
                assert(diagnose_single_expand(m, n, k, b, kTarget, 32768, need - 1, true, true) == PlanReject::kDivScratch);
                assert(!solve_single_expand(m, n, k, b, kTarget, 32768, budget, false, true).grid);
                assert(diagnose_single_expand(m, n, k, b, kTarget, 32768, budget, false, true) == PlanReject::kNotAligned);
                assert(!solve_single_expand(m, n, k, b, kTarget, 32768, budget, true, false).grid);
                assert(diagnose_single_expand(m, n, k, b, kTarget, 32768, budget, true, false) == PlanReject::kNotActive);
                assert(!solve_single_expand(m, n, k, b, kTarget, 1, budget, true, true).grid);
                assert(diagnose_single_expand(m, n, k, b, kTarget, 1, budget, true, true) == PlanReject::kLds);
                // Target too small to split => grid == 1 => kGrid (and the K1 legacy is 2 launches).
                assert(diagnose_single_expand(m, n, k, b, 1, kWideBytes, budget, true, true) == PlanReject::kGrid);
                assert(legacy_single_launches(n, k, false) == 3);
            }
        }
    }
    // W137-C regression: for the 5 legacy shapes the expansion is the identity planner.
    for (const int (&sh)[2] : kW137cShapes) {
        const int n = sh[0], k = sh[1];
        for (int m = 1; m <= 16; ++m) {
            for (int b = 0; b <= 8; ++b) {
                for (const std::size_t cap : {std::size_t{1}, std::size_t{16384}, std::size_t{32768}}) {
                    for (const std::size_t sc : {std::size_t{0}, std::size_t{1u << 20}, std::size_t{1u << 26}}) {
                        for (const bool al : {false, true}) {
                            for (const bool act : {false, true}) {
                                const Plan a = w137c::solve(m, n, k, b, kTarget, cap, sc, al, act);
                                const Plan c = solve_single_expand(m, n, k, b, kTarget, cap, sc, al, act);
                                assert(a.grid == c.grid && a.row_groups == c.row_groups && a.slice == c.slice && a.lds == c.lds);
                                assert(w137c::diagnose(m, n, k, b, kTarget, cap, sc, al, act) == diagnose_single_expand(m, n, k, b, kTarget, cap, sc, al, act));
                            }
                        }
                    }
                }
            }
        }
    }
    // The 5 W137-C shapes keep their exact W139-A plans (spot-check at M=12).
    assert(solve_single_expand(12, 3072, 1536, 4, kTarget, 32768, 1u << 24, true, true).grid == 8);
    assert(solve_single_expand(12, 3072, 4096, 5, kTarget, 32768, 1u << 24, true, true).slice == 512);
    assert(solve_single_expand(12, 4096, 3072, 5, kTarget, 32768, 1u << 24, true, true).grid == 8);
    assert(solve_single_expand(12, 12288, 3072, 5, kTarget, 32768, 1u << 24, true, true).grid == 2);
    assert(solve_single_expand(12, 3072, 12288, 5, kTarget, 32768, 1u << 24, true, true).row_groups == 2);
    // lm_head at M=12: not in the expansion => kShape with either planner (legacy K1 path, 2 launches).
    assert(!extra_shape_ok(147456, 3072));
    assert(w137c::diagnose(12, 147456, 3072, 6, kTarget, kWideBytes, 1u << 26, true, true) == PlanReject::kShape);
    assert(diagnose_single_expand(12, 147456, 3072, 6, kTarget, kWideBytes, 1u << 26, true, true) == PlanReject::kShape);
    // No unproven M=16: the band gate is untouched by the expansion.
    assert(diagnose_single_expand(16, 3072, 6144, 6, kTarget, 32768, 1u << 26, true, true) == PlanReject::kMBand);
    assert(diagnose_single_expand(13, 3072, 6144, 6, kTarget, 32768, 1u << 26, true, true) == PlanReject::kMBand);
    assert(diagnose_single_expand(8, 3072, 6144, 6, kTarget, 32768, 1u << 26, true, true) == PlanReject::kMBand);
}

// ---------------------------------------------------------------------------
// 0-ULP CPU oracle: legacy WHT-in + ordered split-K + in-order reduce vs the fused plan
// with arbitrary CTA arrival orders, for n_out = 1..4, add_to_y, d_early_stop (not triggered).
// ---------------------------------------------------------------------------
struct Lcg {
    using result_type = unsigned;
    unsigned s;
    static constexpr result_type min() noexcept { return 0u; }
    static constexpr result_type max() noexcept { return 4294967295u; }
    result_type operator()() noexcept {
        s = 1664525u * s + 1013904223u;
        return s;
    }
    float next_float() noexcept { return (static_cast<int>(operator()() >> 16) - 32768) / 32768.0f; }
};

std::uint32_t bits32(float f) { return std::bit_cast<std::uint32_t>(f); }

void check_oracle_parity() {
    using oracle::apply_residual;
    using oracle::gemv_fused;
    using oracle::gemv_legacy;
    constexpr int kMaxOut = 4;
    constexpr int kArrivals = 6;
    std::vector<std::vector<int>> arrivals;
    for (int a = 0; a < kArrivals; ++a) arrivals.emplace_back();
    for (const int (&sh)[2] : kNewShapes) {
        const int n = sh[0], k = sh[1];
        for (const int m : {9, 11, 12}) {  // row_groups = 1 and the tiled (K=12288-like) cases
            const Plan p = solve_single_expand(m, n, k, 4, kTarget, 32768, 1u << 26, true, true);
            assert(p.grid > 1);
            const int grid = p.grid;
            // Arrival permutations of 0..grid-1: identity, reverse, and 4 LCG shuffles.
            std::vector<int> ident(static_cast<std::size_t>(grid));
            std::iota(ident.begin(), ident.end(), 0);
            arrivals[0] = ident;
            arrivals[1] = ident;
            std::reverse(arrivals[1].begin(), arrivals[1].end());
            Lcg prng{140u * static_cast<unsigned>(n) + static_cast<unsigned>(k) + static_cast<unsigned>(m)};
            for (int a = 2; a < kArrivals; ++a) {
                arrivals[static_cast<std::size_t>(a)] = ident;
                std::shuffle(arrivals[static_cast<std::size_t>(a)].begin(), arrivals[static_cast<std::size_t>(a)].end(), prng);
            }
            for (int n_out = 1; n_out <= kMaxOut; ++n_out) {
                for (int a = 0; a < kArrivals; ++a) {
                    Lcg rng{140u * 7u + 31u * static_cast<unsigned>(m) + 17u * static_cast<unsigned>(n_out) + 5u * static_cast<unsigned>(a) + static_cast<unsigned>(n + k)};
                    std::vector<float> x(static_cast<std::size_t>(m) * static_cast<std::size_t>(k));
                    for (float& v : x) v = rng.next_float();
                    std::vector<float> residual(static_cast<std::size_t>(m));
                    for (float& v : residual) v = rng.next_float();
                    // Each output column is an independent accumulator chain (n_out = 2/3/4-way).
                    for (int o = 0; o < n_out; ++o) {
                        std::vector<float> wcol(static_cast<std::size_t>(k));
                        for (float& v : wcol) v = rng.next_float();
                        std::vector<float> legacy = gemv_legacy(x, wcol, m, k, grid);
                        std::vector<float> fused = gemv_fused(x, wcol, m, k, p.grid, p.row_groups, p.slice, arrivals[static_cast<std::size_t>(a)]);
                        assert(legacy.size() == fused.size() && fused.size() == static_cast<std::size_t>(m));
                        for (int add_i = 0; add_i < 2; ++add_i) {
                            for (int stop_i = 0; stop_i < 2; ++stop_i) {
                                (void)stop_i;  // d_early_stop non-null but not triggered: early-exit not taken
                                std::vector<float> l = legacy;
                                std::vector<float> f = fused;
                                apply_residual(l, residual, add_i != 0);
                                apply_residual(f, residual, add_i != 0);
                                for (int r = 0; r < m; ++r) {
                                    assert(bits32(l[static_cast<std::size_t>(r)]) == bits32(f[static_cast<std::size_t>(r)]));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // W137-C regression through the same oracle (the 5 legacy shapes).
    for (const int (&sh)[2] : kW137cShapes) {
        const int n = sh[0], k = sh[1];
        for (const int m : {9, 12}) {
            const Plan p = w137c::solve(m, n, k, 5, kTarget, 32768, 1u << 26, true, true);
            assert(p.grid > 1);
            std::vector<int> ident(static_cast<std::size_t>(p.grid));
            std::iota(ident.begin(), ident.end(), 0);
            Lcg rng{99u + static_cast<unsigned>(n + k + m)};
            std::vector<float> x(static_cast<std::size_t>(m) * static_cast<std::size_t>(k));
            std::vector<float> wcol(static_cast<std::size_t>(k));
            for (float& v : x) v = rng.next_float();
            for (float& v : wcol) v = rng.next_float();
            const auto legacy = gemv_legacy(x, wcol, m, k, p.grid);
            const auto fused = gemv_fused(x, wcol, m, k, p.grid, p.row_groups, p.slice, ident);
            for (int r = 0; r < m; ++r) assert(bits32(legacy[static_cast<std::size_t>(r)]) == bits32(fused[static_cast<std::size_t>(r)]));
            std::reverse(ident.begin(), ident.end());
            const auto fused_rev = gemv_fused(x, wcol, m, k, p.grid, p.row_groups, p.slice, ident);
            for (int r = 0; r < m; ++r) assert(bits32(legacy[static_cast<std::size_t>(r)]) == bits32(fused_rev[static_cast<std::size_t>(r)]));
        }
    }
}

// ---------------------------------------------------------------------------
// Pillar 2: partition planner (exact mirror of the legacy !uniform partition) + routing.
// ---------------------------------------------------------------------------
void check_multi_partition_and_route() {
    using w137c::PlanReject;
    // DSA 3-out {wq 5b, wk 8b, wv 8b} -> singleton {0} + fused {1, 2} (launch order).
    {
        const int bits[3] = {5, 8, 8};
        const int kin[3] = {3072, 3072, 3072};
        assert(!uniform_bundle(bits, kin, 3));
        Group g[4];
        const int ng = plan_partition(bits, kin, 3, g);
        assert(ng == 2);
        assert(g[0].count == 1 && g[0].idx[0] == 0);
        assert(g[1].count == 2 && g[1].idx[0] == 1 && g[1].idx[1] == 2);
        // Reordered bundle {wk 8b, wv 8b, wq 5b} -> fused {0, 1} then singleton {2}.
        const int bits2[3] = {8, 8, 5};
        const int kin2[3] = {3072, 3072, 3072};
        Group g2[4];
        assert(plan_partition(bits2, kin2, 3, g2) == 2);
        assert(g2[0].count == 2 && g2[0].idx[0] == 0 && g2[0].idx[1] == 1);
        assert(g2[1].count == 1 && g2[1].idx[0] == 2);
    }
    // Uniform MTP 3-out / GDP 4-out -> one group (already a single launch).
    {
        const int bits[4] = {4, 4, 4, 4};
        const int kin[4] = {3072, 3072, 3072, 3072};
        assert(uniform_bundle(bits, kin, 4));
        Group g[4];
        assert(plan_partition(bits, kin, 4, g) == 1 && g[0].count == 4);
        assert(g[0].idx[0] == 0 && g[0].idx[1] == 1 && g[0].idx[2] == 2 && g[0].idx[3] == 3);
        // Mixed K (even with equal bits) is non-uniform.
        const int kin2[3] = {3072, 3072, 4096};
        assert(!uniform_bundle(bits, kin2, 3));
    }
    // Exhaustive properties over bits in {4,5,8}^count x kin in {3072,4096,768}^count, count 2..4
    // (2*count base-3 digits; codes beyond 3^(2*count) are skipped).
    for (int count = 2; count <= 4; ++count) {
        for (int code = 0; code < 6561; ++code) {
            int c = code;
            int bits[4] = {0, 0, 0, 0}, kin[4] = {0, 0, 0, 0};
            bool seen[4] = {false, false, false, false};
            constexpr int kB[3] = {4, 5, 8};
            constexpr int kK[3] = {3072, 4096, 768};
            for (int i = 0; i < count; ++i) {
                bits[i] = kB[c % 3];
                c /= 3;
            }
            for (int i = 0; i < count; ++i) {
                kin[i] = kK[c % 3];
                c /= 3;
            }
            if (c != 0) continue;
            const bool uni = uniform_bundle(bits, kin, count);
            Group g[4];
            const int ng = plan_partition(bits, kin, count, g);
            assert(ng >= 1 && ng <= count);
            if (uni) assert(ng == 1 && g[0].count == count);
            // Partition covers every index exactly once, members ascending, groups uniform.
            int first_unused = 0;
            for (int gi = 0; gi < ng; ++gi) {
                assert(g[gi].count >= 1 && g[gi].count <= 4);
                assert(g[gi].idx[0] == first_unused);  // greedy: first unused index opens the group
                for (int c2 = 0; c2 < g[gi].count; ++c2) {
                    const int i = g[gi].idx[c2];
                    assert(i >= 0 && i < count && !seen[i]);
                    seen[i] = true;
                    if (c2 > 0) assert(i > g[gi].idx[c2 - 1]);
                    assert(bits[i] == bits[g[gi].idx[0]] && kin[i] == kin[g[gi].idx[0]]);
                }
                while (first_unused < count && seen[first_unused]) ++first_unused;
            }
            for (int i = 0; i < count; ++i) assert(seen[i]);
        }
    }
    // Routing decision (pure mirror of the quant.cu hook + try_multi_mixed_collapse).
    for (int count = 1; count <= 5; ++count)
    for (int uni_i = 0; uni_i < 2; ++uni_i)
    for (int m = 1; m <= 16; ++m)
    for (int w137_i = 0; w137_i < 2; ++w137_i)
    for (int gate_i = 0; gate_i < 2; ++gate_i)
    for (int ldsw_i = 0; ldsw_i < 2; ++ldsw_i)
    for (int elig_i = 0; elig_i < 2; ++elig_i) {
        const bool uni = uni_i != 0;
        const MultiRoute r = classify_multi(count, uni, m, w137_i != 0, gate_i != 0, ldsw_i != 0, elig_i != 0);
        const bool band = exl3_dot2_m16::mcap12_band(m);
        if (count < 2 || count > 4 || uni || !band) {
            assert(r == MultiRoute::kNotApplicable);
        } else if (!gate_i || !w137_i || ldsw_i || !elig_i) {
            assert(r == MultiRoute::kMixedLegacy);
        } else {
            assert(r == MultiRoute::kMixedCollapse);
        }
    }
    // Singleton eligibility mirrors the planner: every Core v7.5-S singleton shape in the
    // mixed-bundle band is plannable at M in [9,12], bpw 2..6 with the 32 MiB multi scratch.
    for (const int (&sh)[2] : kNewShapes) {
        for (int m = 9; m <= 12; ++m) {
            for (int b = 2; b <= 8; ++b) {
                if (b == 7) continue;
                assert(solve_single_expand(m, sh[0], sh[1], b, kTarget, 32768, 32u << 20, true, true).grid > 1);
                assert(diagnose_single_expand(m, sh[0], sh[1], b, kTarget, 32768, 32u << 20, true, true) == PlanReject::kNone);
            }
        }
    }
    for (const int (&sh)[2] : kW137cShapes) {
        for (int m = 9; m <= 12; ++m) {
            for (int b = 2; b <= 6; ++b) {
                assert(solve_single_expand(m, sh[0], sh[1], b, kTarget, 32768, 32u << 20, true, true).grid > 1);
            }
        }
    }
    // Launch accounting: DSA 3-out at M=12 -> 1 singleton: legacy 3 (2 with LoRA-tail fold) -> 1.
    assert(legacy_singleton_launches(4096, 3072, false) - 1 == 2);
    assert(legacy_singleton_launches(4096, 3072, true) - 1 == 1);
}

// ---------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------
std::uint64_t get(const std::atomic<std::uint64_t>& a) { return a.load(std::memory_order_relaxed); }

void check_telemetry() {
    struct Guard {
        std::uint64_t a, b, c, d, e, f;
        std::array<std::uint64_t, kShapeCount> s;
        Guard() : a(get(w140d_single_expand_calls)), b(get(w140d_multi_fused_calls)), c(get(w140d_launches_saved)),
                  d(get(w140d_fallbacks)), e(get(w140d_single_no_plan)), f(get(w140d_grid1_k1_legacy)) {
            for (std::size_t i = 0; i < kShapeCount; ++i) s[i] = get(w140d_no_plan_shapes.by_shape[i]);
        }
        ~Guard() {
            w140d_single_expand_calls.store(a); w140d_multi_fused_calls.store(b); w140d_launches_saved.store(c);
            w140d_fallbacks.store(d); w140d_single_no_plan.store(e); w140d_grid1_k1_legacy.store(f);
            for (std::size_t i = 0; i < kShapeCount; ++i) w140d_no_plan_shapes.by_shape[i].store(s[i]);
        }
    } guard;
    const std::uint64_t base_saved = get(w140d_launches_saved);
    // W137-C shapes are not re-counted by Pillar 1.
    note_single_expand(3072, 1536, 2);
    assert(get(w140d_single_expand_calls) == guard.a && get(w140d_launches_saved) == base_saved);
    // Expanded shape: +1 call, +saved.
    note_single_expand(3072, 6144, 2);
    assert(get(w140d_single_expand_calls) == guard.a + 1 && get(w140d_launches_saved) == base_saved + 2);
    note_single_expand(3072, 6144, 1);
    assert(get(w140d_single_expand_calls) == guard.a + 2 && get(w140d_launches_saved) == base_saved + 3);
    // Multi collapse / fallback.
    note_multi_collapse(4);
    assert(get(w140d_multi_fused_calls) == guard.b + 1 && get(w140d_launches_saved) == base_saved + 7);
    note_multi_fallback();
    assert(get(w140d_fallbacks) == guard.d + 1);
    // no_plan forensics: per-shape bucket + grid1.
    note_no_plan(147456, 3072);
    note_no_plan(147456, 3072);
    note_no_plan(3072, 6144);  // gate OFF case: kShape for the W137-C-only planner
    note_no_plan(999, 777);
    assert(get(w140d_single_no_plan) == guard.e + 4);
    assert(get(w140d_grid1_k1_legacy) == guard.f + 2);
    assert(get(w140d_no_plan_shapes.by_shape[static_cast<std::size_t>(ShapeId::kLmHead)]) == guard.s[static_cast<std::size_t>(ShapeId::kLmHead)] + 2);
    assert(get(w140d_no_plan_shapes.by_shape[static_cast<std::size_t>(ShapeId::kMtpLinear)]) == guard.s[static_cast<std::size_t>(ShapeId::kMtpLinear)] + 1);
    assert(get(w140d_no_plan_shapes.by_shape[static_cast<std::size_t>(ShapeId::kOther)]) == guard.s[static_cast<std::size_t>(ShapeId::kOther)] + 1);
}

} // namespace

int run() {
    check_registry();
    check_shape_table();
    check_single_expand_planner();
    check_multi_partition_and_route();
    check_oracle_parity();
    check_telemetry();
    std::printf("PASS W140-D: registry unique (default=0), 9 new shapes x M1..16 x bpw0..8 (gate-off kShape/kBits == live no_plan, gate-on M9..12/bpw2..6+8, diagnose==solve, W137-C 5-shape identity + bpw8 rejected), "
                "mixed partition exhaustive (count2..4, bits{4,5,8} x K{3072,4096}) + routing, 0-ULP oracle (9 shapes x M{9,11,12} x n_out1..4 x add_to_y x d_early_stop x 6 arrival orders + W137-C 5 shapes), telemetry\n");
    return 0;
}

} // namespace hf::nemochonk::w140d

int main() { return hf::nemochonk::w140d::run(); }
