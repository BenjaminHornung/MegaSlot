// Wave-143-F CPU test: Elastic-16 EXL3 M=13..16 fused single-out + residual +
// routed_up + HAS_TAIL planner, registry uniqueness, diagnose==solve exhaustiveness,
// and 0-ULP CPU numerical oracle over all CTA arrival rotations.
// Pure C++20, 0% GPU, ASan+UBSan & Clang-strict clean.
#include "nemochonk_w143_f_exl3_m16_fused.hpp"

#include "graph_tail_fusion.hpp"
#include "nemochonk_w137_c_exl3_single_m12.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <set>
#include <string_view>
#include <vector>

namespace hf::nemochonk::w143f {
namespace {

static_assert(kM16MinM == 13 && kM16MaxM == 16);
static_assert(kMaxRowCap == 8 && kMinRowGroups == 2);
static_assert(kMaxDynamicLdsBytes == 32256u);
static_assert(kTailArgIndex == hf::any_order::ProducerArgs::tail);

void check_registry() {
    constexpr std::string_view kName = "NEFON_B4_EXL3_M16_FUSED";
    std::set<std::string_view> names;
    int hits = 0;
    for (const auto& spec : settings::registry()) {
        assert(names.insert(spec.name).second && "duplicate settings-registry name");
        if (spec.name != kName) continue;
        ++hits;
        assert(spec.type == settings::Type::Bool);
        assert(std::string_view(spec.default_value) == "0");
    }
    assert(hits == 1 && "NEFON_B4_EXL3_M16_FUSED must be registered exactly once");
    const char* env = std::getenv("NEFON_B4_EXL3_M16_FUSED");
    assert(env == nullptr || env[0] == '\0' || env[0] == '0' || enabled());
}

void check_exhaustive_planner() {
    constexpr int kTarget = 328;
    constexpr std::size_t kCap = kMaxDynamicLdsBytes;
    constexpr std::size_t kScratch = kScratchMaxBytes;

    int trunk_closable = 0;
    int mtp_closable = 0;
    int lm_head_rejected = 0;
    int checks = 0;

    for (int i = 0; i < kM16ShapeCount; ++i) {
        const ShapeSpec& s = kM16Shapes[i];
        const int ru_grid = s.is_routed_up ? 3 : 0;

        if (s.closable && s.n == 3072 && s.k == 6144) ++mtp_closable;
        else if (s.closable) ++trunk_closable;

        for (int m = 1; m <= 20; ++m) {
            for (int b = 0; b <= 9; ++b) {
                for (bool aligned : {false, true}) {
                    for (bool active : {false, true}) {
                        const Plan p = solve_m16(m, s.n, s.k, b, kTarget, kCap, kScratch, aligned, active, ru_grid);
                        const PlanReject r = diagnose_m16(m, s.n, s.k, b, kTarget, kCap, kScratch, aligned, active, ru_grid);
                        assert((p.grid != 0) == (r == PlanReject::kNone));
                        ++checks;

                        if (!active) { assert(r == PlanReject::kNotActive); continue; }
                        if (!aligned) { assert(r == PlanReject::kNotAligned); continue; }
                        if (!m16_band(m)) { assert(r == PlanReject::kMBand); continue; }
                        if (!s.closable) {
                            assert(r == PlanReject::kShape);
                            if (s.n == 147456 && s.k == 3072 && m == 16 && b == 6) ++lm_head_rejected;
                            continue;
                        }
                        if (!bits_ok(s.n, s.k, b)) { assert(r == PlanReject::kBits); continue; }

                        assert(r == PlanReject::kNone);
                        assert(p.grid > 1 && p.row_groups == 2);
                        assert(p.rows_per_group == (m + 1) / 2);
                        assert(p.rows_per_group <= kMaxRowCap);
                        assert(p.lds <= kMaxDynamicLdsBytes);
                        assert(p.lds <= 24576u);  // all Core v7.5-S shapes <= 24 KiB at M=13..16
                        assert(p.scratch_bytes <= kScratchMaxBytes);
                        assert(p.routed_up == s.is_routed_up);
                        assert(p.tail_eligible == (s.n == kWideResTailH && hf::nemochonk::w141e::ordered_tail_bits(b)));
                        assert(rg_join_counters_ok(s.n, p.row_groups));
                    }
                }
            }
        }
    }
    assert(trunk_closable == kCoreTrunkClosableCount);
    assert(mtp_closable == 1);
    assert(lm_head_rejected == 1);

    // MTP 3072x6144 at b=6 as well
    for (int m = 13; m <= 16; ++m) {
        const Plan p4 = solve_m16(m, 3072, 6144, 4, kTarget, kCap, kScratch, true, true);
        const Plan p6 = solve_m16(m, 3072, 6144, 6, kTarget, kCap, kScratch, true, true);
        assert(p4.grid == 8 && p4.row_groups == 2 && p4.tail_eligible);
        assert(p6.grid == 8 && p6.row_groups == 2 && p6.tail_eligible);
        // W137-C must remain untouched (rejects M=13..16).
        assert(w137c::solve(m, 3072, 6144, 4, kTarget, kCap, kScratch, true, true).grid == 0);
    }

    // Fail-closed: routed_up invalid grids, tiny scratch, tiny LDS, bad N/K, M>16.
    assert(diagnose_m16(16, 3072, 768, 8, kTarget, kCap, kScratch, true, true, 0) == PlanReject::kGrid);
    assert(diagnose_m16(16, 3072, 768, 8, kTarget, kCap, kScratch, true, true, 1) == PlanReject::kGrid);
    assert(diagnose_m16(16, 3072, 768, 8, kTarget, kCap, kScratch, true, true, 4) == PlanReject::kGridDiv);
    assert(diagnose_m16(16, 3072, 768, 8, kTarget, kCap, kScratch, true, true, 8) == PlanReject::kGridDiv);
    assert(solve_m16(16, 3072, 768, 8, kTarget, kCap, kScratch, true, true, 6).grid == 6);  // nw_cta=8 divisor
    assert(solve_m16(16, 3072, 768, 8, kTarget, kCap, kScratch, true, true, 3).grid == 3);  // nw_cta=4 divisor
    assert(diagnose_m16(16, 3072, 12288, 5, kTarget, kCap, 1024, true, true) == PlanReject::kScratch);
    assert(diagnose_m16(16, 3072, 12288, 5, kTarget, 1024, kScratch, true, true) == PlanReject::kLds);
    assert(diagnose_m16(17, 3072, 4096, 5, kTarget, kCap, kScratch, true, true) == PlanReject::kMBand);
    assert(diagnose_m16(12, 3072, 4096, 5, kTarget, kCap, kScratch, true, true) == PlanReject::kMBand);
    assert(diagnose_m16(16, 147456, 3072, 6, kTarget, kCap, kScratch, true, true) == PlanReject::kShape);
    assert(!rg_join_counters_ok(3072, 200));
    assert(tail_join_counter_slot(3072, 2, 0) == 48);
    assert(tail_join_counter_slot(3072, 2, 23) == 71);
    assert(tail_arrivals_posted(3072) == 24);

    std::printf("  planner: %d exhaustive cases OK (12 trunk + MTP closable, lm_head rejected)\n", checks);
}

void check_tail_and_residual_gates() {
    int tail_ok_cases = 0;
    for (int m = 1; m <= 20; ++m) {
        for (int b : {2, 3, 4, 5, 6, 7, 8}) {
            for (bool add_y : {false, true}) {
                for (bool tail_env : {false, true}) {
                    for (bool gate_on : {false, true}) {
                        const bool got = ordered_tail_m16_dispatch(
                            TailM16Query{m, 3072, 3072, 2, b, add_y, tail_env, gate_on});
                        const bool want = gate_on && tail_env && m16_band(m) && !add_y &&
                                          (b == 4 || b == 5 || b == 6 || b == 8);
                        assert(got == want);
                        if (got) ++tail_ok_cases;
                    }
                }
            }
        }
    }
    assert(tail_ok_cases == 4 * 4);
    assert(!ordered_tail_m16_dispatch(TailM16Query{16, 4096, 3072, 2, 5, false, true, true}));
    assert(!ordered_tail_m16_dispatch(TailM16Query{16, 3072, 3072, 0, 5, false, true, true}));
    assert(!ordered_tail_m16_dispatch(TailM16Query{16, 3072, 3072, 5, 5, false, true, true}));
    assert(!ordered_tail_m16_dispatch(TailM16Query{16, 3072, 3000, 2, 5, false, true, true}));

    for (int m = 1; m <= 20; ++m) {
        for (bool gate_on : {false, true}) {
            for (bool limited : {false, true}) {
                for (bool add_y : {false, true}) {
                    for (bool es : {false, true}) {
                        for (bool res : {false, true}) {
                            const ResidualDispatch d = classify_m16_dispatch(m, gate_on, limited, add_y, es, res);
                            if (!m16_band(m) || !gate_on) assert(d == ResidualDispatch::kNotBand);
                            else if (limited) assert(d == ResidualDispatch::kFallbackLimited);
                            else if (add_y && !res) assert(d == ResidualDispatch::kFallbackAddToY);
                            else if (es && !res) assert(d == ResidualDispatch::kFallbackEarlyStop);
                            else assert(d == ResidualDispatch::kTryPath);
                        }
                    }
                }
            }
        }
    }

    // Telemetry accounting sanity
    note_fused_call(2, true, false);
    note_fused_call(1, true, true);
    note_fallback(true);
    assert(w143f_m16_fused_calls.load() == 2);
    assert(w143f_m16_launches_saved.load() == 3);
    assert(w143f_m16_tail_calls.load() == 2);
    assert(w143f_m16_routed_up_calls.load() == 1);
    assert(w143f_m16_fallbacks.load() == 1);
    assert(w143f_m16_no_plan.load() == 1);

    // Trunk launches saved per step (unfolded: 11 non-routed shapes x 2 + routed_up x 1)
    assert(trunk_launches_saved_per_step(false) > 500);
    std::printf("  tail/residual/telemetry: OK (trunk launches saved/step=%d)\n",
                trunk_launches_saved_per_step(false));
}

void check_cpu_oracle_0ulp() {
    struct TestCase { int n; int k; int b; int ru_grid; };
    constexpr TestCase kCases[] = {
        {256, 3072, 8, 0}, {768, 3072, 8, 0}, {3072, 768, 8, 3}, {3072, 768, 8, 6},
        {3072, 1536, 4, 0}, {3072, 3072, 4, 0}, {3072, 4096, 5, 0}, {3072, 6144, 4, 0},
        {3072, 12288, 5, 0}, {12288, 3072, 5, 0},
    };
    std::uint32_t seed = 143u;
    auto sample = [&]() -> float {
        seed = 1664525u * seed + 1013904223u;
        return (static_cast<int>(seed >> 16) - 32768) / 32768.0f;
    };

    int total_rotations = 0;
    for (const TestCase& tc : kCases) {
        for (int m = 13; m <= 16; ++m) {
            const Plan p = solve_m16(m, tc.n, tc.k, tc.b, 328, kMaxDynamicLdsBytes, kScratchMaxBytes,
                                     true, true, tc.ru_grid);
            assert(p.grid > 1);
            std::vector<float> x(static_cast<std::size_t>(m) * tc.k);
            std::vector<float> w(static_cast<std::size_t>(tc.k));
            std::vector<float> res(static_cast<std::size_t>(m));
            for (float& v : x) v = sample();
            for (float& v : w) v = sample();
            for (float& v : res) v = sample();

            std::vector<float> ref = oracle::gemv_legacy(x, w, m, tc.k, p.grid);
            std::vector<float> ref_add = ref;
            oracle::apply_residual(ref_add, res, true);

            // Test ALL cyclic arrival rotations + reversed order.
            std::vector<int> base_arr(static_cast<std::size_t>(p.grid));
            std::iota(base_arr.begin(), base_arr.end(), 0);
            for (int rot = 0; rot <= p.grid; ++rot) {
                std::vector<int> arr = base_arr;
                if (rot < p.grid) {
                    std::rotate(arr.begin(), arr.begin() + rot, arr.end());
                } else {
                    std::reverse(arr.begin(), arr.end());
                }
                int tail_posts = -1;
                std::vector<float> got = oracle::gemv_m16_fused(
                    x, w, m, tc.k, p, arr, &tail_posts, p.tail_eligible ? tc.n : 0);
                assert(got.size() == ref.size());
                for (std::size_t r = 0; r < ref.size(); ++r) {
                    assert(std::bit_cast<std::uint32_t>(got[r]) == std::bit_cast<std::uint32_t>(ref[r]));
                }
                if (p.tail_eligible) {
                    assert(tail_posts == (tc.n >> 7));  // EXACTLY 24 arrivals for N=3072!
                } else {
                    assert(tail_posts == 0);
                }
                std::vector<float> got_add = got;
                oracle::apply_residual(got_add, res, true);
                for (std::size_t r = 0; r < ref_add.size(); ++r) {
                    assert(std::bit_cast<std::uint32_t>(got_add[r]) == std::bit_cast<std::uint32_t>(ref_add[r]));
                }
                ++total_rotations;
            }
        }
    }
    std::printf("  oracle: %d arrival-rotation 0-ULP checks passed (with row-group join == N>>7)\n",
                total_rotations);
}

int run() {
    check_registry();
    check_exhaustive_planner();
    check_tail_and_residual_gates();
    check_cpu_oracle_0ulp();
    std::printf("PASS W143-F: Elastic-16 EXL3 M=13..16 fused planner, tail join, 0-ULP oracle\n");
    return 0;
}

}  // namespace
}  // namespace hf::nemochonk::w143f

int main() { return hf::nemochonk::w143f::run(); }
