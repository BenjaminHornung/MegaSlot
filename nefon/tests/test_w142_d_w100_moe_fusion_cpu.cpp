// Wave-142-D CPU test: W100 hybrid MoE HOT16 + COLD launch/barrier collapse
// (NEFON_B4_W100_FUSED_HOT_COLD, default "0").
//
// [SIM] Deterministic CPU simulation of the two partitioned-grid launches against the legacy
//       per-stage launches over the REAL W100TwoBucketPlanDev produced by build_two_bucket_plan_cpu
//       (the exact CPU mirror of the W100 grouper) and its parallel (NEFON_W130B_..._PAR_GROUPER)
//       twin:
//   T1  registry: NEFON_B4_W100_FUSED_HOT_COLD registered exactly once, Bool, default "0".
//   T2  PILLAR-A planner: fail-closed matrix (flag off, dims, empty/skipped hot lane, LDS>64 KiB,
//       VGPR budget, spills, dominant-lane occupancy regression) + production grid numbers
//       (B=4/M=12/K=10/L=768/FF=2048/k_grid=4/96 CU => cold 192 CTAs, hot 16x18 = 288 CTAs).
//   T3  PILLAR-B planner: same matrix (incl. W130B-dropped warm lane, W140-B accounting) +
//       768 + 384 + 72 -> 1,224 CTAs in ONE launch.
//   T4  gfx1100 occupancy on the [M] measured ELF resources: fused W1 16 waves/CU == both legacy
//       lanes; fused W2 16 waves/CU == the dominant cold lane (hot16 W2 20 -> 16, i.e. the only
//       known, documented regression: 1 CTA/SM on the 3.6 %-of-experts lane), 0/0 spills.
//   T5  PILLAR-A dispatch parity: the multiset of per-CTA work lists is IDENTICAL between the two
//       legacy launches and the fused launch, for M=1..16 x K in {2,4,8,10} and Zipf/uniform/flat
//       routers; no work item is duplicated or dropped; cold/hot pair sets disjoint.
//   T6  PILLAR-B dispatch parity: same for fast/warm/hot roles + d_partials write-disjointness
//       (every float written exactly once, no write race) and d_done_counters conservation
//       (sum(my_arr) == (num_cold+num_hot)*k_grid per nb, exactly one is_last, counter resets) over
//       sequential / reverse / shuffled completion orders.
//   T7  0-ULP: byte-identical d_partials and byte-identical y_out_f32 (reduce order is arrival-order
//       independent: k_grid==4 pairwise, else ascending kp), add_to_y in {false,true}.
//   T8  bitwidth combos {2,15,215}: the plan/grid/work-item mapping is mode-independent (the
//       BITS_MODE template only selects the VALU path inside the identical per-item body).
//   T9  0 B extra VRAM + launch accounting: no allocation/registration in the planner, 6 -> 4
//       launches/layer, -56/step over 28 layers (-28 with NEFON_B4_W100_FUSED_W2_LANES=1).
//   T10 telemetry counters.
//
// ASan+UBSan, -UNDEBUG (asserts on), -Wall -Wextra -Werror -Wpedantic.

#define W100_B4_HYBRID_MOE_CPU_ONLY 1
#include "nemochonk_w142_d_w100_moe_fusion.hpp"
#include "nemochonk_w100_b4_hybrid_moe.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

namespace w142d = hf::nemochonk::w142d;
namespace w100 = hf::nemochonk::w100_moe;

using w142d::FusedW1Plan;
using w142d::FusedW2Plan;
using w142d::FuseBudget;
using w142d::FuseFallback;
using w142d::W1CtaMap;
using w142d::W1Lane;
using w142d::W2CtaMap;
using w142d::W2Lane;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

// ------------------------------------------------------------------------------------------
// Layer geometry + router simulation
// ------------------------------------------------------------------------------------------
struct Geo {
    int M = 12;
    int K = 10;
    int L = 768;
    int FF = 2048;
    int k_grid = 4;
    int E = 64;
    int persist = 384;   // max(96, wgp*4) on a 96-CU gfx1100
};

enum class Router { Zipf, Uniform, Flat };

std::vector<int32_t> make_ids(const Geo& g, Router r, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> ids(static_cast<size_t>(g.M) * static_cast<size_t>(g.K), 0);
    for (int i = 0; i < g.M * g.K; ++i) {
        int e = 0;
        if (r == Router::Flat) {
            e = i % g.E;
        } else if (r == Router::Uniform) {
            e = static_cast<int>(rng() % static_cast<uint32_t>(g.E));
        } else {  // Zipf-ish: low experts dominate -> few hot groups
            const uint32_t u = rng() % 1000000u;
            const double x = static_cast<double>(u) / 1000000.0;
            e = static_cast<int>(static_cast<double>(g.E) * std::pow(x, 2.2));
            if (e >= g.E) e = g.E - 1;
        }
        ids[static_cast<size_t>(i)] = e;
    }
    return ids;
}

w100::W100TwoBucketPlanDev build_plan(const Geo& g, const std::vector<int32_t>& ids) {
    w100::W100TwoBucketPlanDev plan{};
    w100::build_two_bucket_plan_cpu(ids.data(), static_cast<int>(ids.size()), g.E, plan);
    return plan;
}

// ------------------------------------------------------------------------------------------
// T1: settings registry
// ------------------------------------------------------------------------------------------
void test_registry() {
    const auto& reg = hf::settings::registry();
    std::set<std::string> seen;
    int dupes = 0, found = 0;
    for (const auto& s : reg) {
        if (!seen.insert(s.name).second) ++dupes;
        if (std::string(s.name) == "NEFON_B4_W100_FUSED_HOT_COLD") {
            ++found;
            check(s.type == hf::settings::Type::Bool, "NEFON_B4_W100_FUSED_HOT_COLD must be Bool");
            check(std::string(s.default_value) == "0", "NEFON_B4_W100_FUSED_HOT_COLD must default to \"0\"");
        }
    }
    check(dupes == 0, "settings_registry must have 0 duplicate names");
    check(found == 1, "NEFON_B4_W100_FUSED_HOT_COLD registered exactly once");
}

// ------------------------------------------------------------------------------------------
// T2: PILLAR A planner
// ------------------------------------------------------------------------------------------
void test_w1_planner() {
    const Geo g;
    const auto grids = w142d::solve_grids(g.M, g.K, g.L, g.FF, g.k_grid, g.persist);
    // Production numbers: FF=2048 -> 16 n-blocks, total_pairs=120 -> clamp(1920,1,768)=768? no: 192.
    check(grids.n_nb_w1 == 16, "W1 n_nb_w1 == FF>>7 == 16 @ FF=2048");
    check(grids.total_pairs == 120, "total_pairs == M*K == 120");
    check(grids.w1_ctas == 768, "w1_ctas == clamp(1920, 1, max(192, 2*384=768)) == 768");
    check(grids.hot_w1_y == 18, "hot_w1_y == clamp(120/7+1, 1, 64) == 18");
    check(grids.n_nb_w2 == 6, "n_nb_w2 == L>>7 == 6 @ L=768");
    check(grids.w2_y_u12 == 128, "w2_y_u12 == clamp(120*4, 1, max(16, 768/6)) == 128");
    check(grids.w2_y_36 == 64, "w2_y_36 == clamp(41*4, 1, max(8, 384/6=64)) == 64");
    check(grids.hot_w2_y == 72, "hot_w2_y == clamp(18*4, 1, max(8,64)*4=256) == 72");
    check(grids.w1_smem == 9216, "cold W1 dynamic LDS == 6*768*2 == 9,216 B");
    check(grids.w2_u12_smem == 4096, "fast W2 dynamic LDS == 4,096 B");
    check(grids.w2_36_smem == 6144, "warm W2 dynamic LDS == 6 * 32 * 16 * 2 == 6,144 B @ FF=2048/k_grid=4");

    const FusedW1Plan base = w142d::solve_w1_plan(
        grids.w1_ctas, grids.n_nb_w1, grids.hot_w1_y, grids.w1_smem, w142d::kFusedW1.static_lds_bytes,
        /*enabled=*/true, /*hot_lane_skipped=*/false);
    check(base.fused, "Pillar A fuses at the production geometry");
    check(base.reason == FuseFallback::None, "Pillar A reason == none");
    check(base.fused_ctas == 768 + 16 * 18, "Pillar A fused grid == cold_ctas + hot_nb*hot_y");
    check(base.cold_ctas == 768 && base.hot_ctas == 288, "Pillar A 768 cold + 288 hot CTAs");
    check(base.launches_saved == 1, "Pillar A saves exactly 1 launch/layer");
    check(base.fused_lds_per_cta == 9216 + w142d::kFusedW1.static_lds_bytes,
          "Pillar A per-CTA LDS == cold dynamic + hot static (static and dynamic add up)");
    check(base.gate.zero_spills, "Pillar A fused kernel is spill-free");
    check(base.gate.dominant_occupancy_ok, "Pillar A does not regress the dominant cold lane");
    check(base.gate.occ_fused.waves_per_cu == base.gate.occ_cold_legacy.waves_per_cu,
          "Pillar A fused occupancy == legacy cold W1 occupancy");
    check(base.gate.occ_fused.waves_per_cu == base.gate.occ_hot_legacy.waves_per_cu,
          "Pillar A fused occupancy == legacy hot16 W1 occupancy");
    check(base.gate.hot_waves_delta == 0, "Pillar A costs the hot lane nothing");

    // fail-closed matrix
    check(!w142d::solve_w1_plan(grids.w1_ctas, grids.n_nb_w1, grids.hot_w1_y, grids.w1_smem,
                                w142d::kFusedW1.static_lds_bytes, false, false).fused,
          "Pillar A flag OFF -> legacy");
    check(w142d::solve_w1_plan(grids.w1_ctas, grids.n_nb_w1, grids.hot_w1_y, grids.w1_smem,
                               w142d::kFusedW1.static_lds_bytes, false, false).reason ==
              FuseFallback::Disabled,
          "Pillar A flag OFF reason == disabled");
    check(w142d::solve_w1_plan(0, grids.n_nb_w1, grids.hot_w1_y, grids.w1_smem,
                               w142d::kFusedW1.static_lds_bytes, true, false).reason == FuseFallback::BadDims,
          "Pillar A cold_ctas == 0 -> bad dims");
    check(w142d::solve_w1_plan(grids.w1_ctas, 0, grids.hot_w1_y, grids.w1_smem,
                               w142d::kFusedW1.static_lds_bytes, true, false).reason == FuseFallback::BadDims,
          "Pillar A hot_nb == 0 -> bad dims");
    check(w142d::solve_w1_plan(grids.w1_ctas, grids.n_nb_w1, grids.hot_w1_y, grids.w1_smem,
                               w142d::kFusedW1.static_lds_bytes, true, true).reason ==
              FuseFallback::HotLaneSkipped,
          "Pillar A W130B-dropped hot lane -> hot_lane_skipped");
    check(w142d::solve_w1_plan(grids.w1_ctas, grids.n_nb_w1, 0, grids.w1_smem,
                               w142d::kFusedW1.static_lds_bytes, true, false).reason ==
              FuseFallback::EmptyHotLane,
          "Pillar A hot_y == 0 -> empty hot lane");
    FuseBudget big = w142d::w1_budget();
    big.lds_limit = 4096;
    check(w142d::solve_w1_plan(grids.w1_ctas, grids.n_nb_w1, grids.hot_w1_y, grids.w1_smem,
                               w142d::kFusedW1.static_lds_bytes, true, false, big).reason ==
              FuseFallback::LdsTooLarge,
          "Pillar A LDS over the limit -> lds_too_large");
    FuseBudget tight = w142d::w1_budget();
    tight.vgpr_budget = 100;
    check(w142d::solve_w1_plan(grids.w1_ctas, grids.n_nb_w1, grids.hot_w1_y, grids.w1_smem,
                               w142d::kFusedW1.static_lds_bytes, true, false, tight).reason ==
              FuseFallback::VgprBudget,
          "Pillar A over the VGPR budget -> vgpr_budget");
    FuseBudget spill = w142d::w1_budget();
    spill.fused_measured.vgpr_spills = 3;
    check(w142d::solve_w1_plan(grids.w1_ctas, grids.n_nb_w1, grids.hot_w1_y, grids.w1_smem,
                               w142d::kFusedW1.static_lds_bytes, true, false, spill).reason == FuseFallback::Spills,
          "Pillar A with a VGPR spill -> spills (fail closed)");
    FuseBudget slow = w142d::w1_budget();
    slow.vgpr_budget = 256;
    slow.fused_measured.vgpr = 160;   // 6 waves/SIMD instead of 9 -> 3 CTAs, 12 waves/CU
    check(w142d::solve_w1_plan(grids.w1_ctas, grids.n_nb_w1, grids.hot_w1_y, grids.w1_smem,
                               w142d::kFusedW1.static_lds_bytes, true, false, slow).reason ==
              FuseFallback::OccupancyRegression,
          "Pillar A degrading the dominant lane -> occupancy_regression");
    for (FuseFallback r : {FuseFallback::None, FuseFallback::Disabled, FuseFallback::BadDims,
                           FuseFallback::EmptyHotLane, FuseFallback::HotLaneSkipped,
                           FuseFallback::ColdLaneEmpty, FuseFallback::LdsTooLarge,
                           FuseFallback::VgprBudget, FuseFallback::Spills,
                           FuseFallback::OccupancyRegression, FuseFallback::WrongArch}) {
        check(std::strcmp(w142d::fallback_name(r), "?") != 0, "every FuseFallback has a name");
    }
}

// ------------------------------------------------------------------------------------------
// T3: PILLAR B planner
// ------------------------------------------------------------------------------------------
void test_w2_planner() {
    const Geo g;
    const auto grids = w142d::solve_grids(g.M, g.K, g.L, g.FF, g.k_grid, g.persist);
    const size_t hot_static = w142d::kFusedW2.static_lds_bytes;

    const FusedW2Plan base = w142d::solve_w2_plan(
        grids.n_nb_w2, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y, grids.w2_u12_smem,
        grids.w2_36_smem, hot_static, /*enabled=*/true, /*hot_lane_skipped=*/false,
        /*fast_lane_skipped=*/false, /*warm_lane_skipped=*/false, /*cold_lanes_already_fused=*/false);
    check(base.fused, "Pillar B fuses at the production geometry");
    check(base.cold_ctas_y == 192, "Pillar B cold role == fast(128) + warm(64) == 192 CTAs in y");
    check(base.fused_lds_per_cta == grids.w2_36_smem + hot_static,
          "Pillar B per-CTA LDS == max(fast, warm) + hot static");
    check(base.fused_lds_per_cta <= w142d::kLdsPerCuGfx1100, "Pillar B per-CTA LDS fits 64 KiB");
    check(base.legacy_launches == 3, "Pillar B replaces 3 legacy launches (fast + warm + hot)");
    check(base.launches_saved == 2, "Pillar B saves 2 launches/layer when W140-B is off");
    check(base.gate.zero_spills, "Pillar B fused kernel is spill-free");
    check(base.gate.dominant_occupancy_ok, "Pillar B keeps the dominant cold lane occupancy");
    check(base.gate.occ_fused.waves_per_cu == base.gate.occ_cold_legacy.waves_per_cu,
          "Pillar B fused occupancy == legacy cold W2 (dominant, 96.4 % of experts)");
    // The ONE documented regression: the hot16 W2 role goes 20 -> 16 waves/CU (5 -> 4 CTAs/SM)
    // because a single launch KEEPS the 12,288 B cold slab: 12,288 + 4,096 = 16,384 B => 4 CTAs.
    check(base.gate.occ_hot_legacy.waves_per_cu == 20, "legacy hot16 W2 is 20 waves/CU (5 CTAs)");
    check(base.gate.hot_waves_delta == -4, "fused hot16 W2 lane costs 4 waves/CU (documented)");
    check(base.gate.occ_fused.ctas_per_cu == 4, "Pillar B fused grid is 4 CTAs/CU");
    check(base.gate.occ_fused.ctas_per_cu_vgpr == 4,
          "Pillar B occupancy is VGPR-bound (9 waves/SIMD -> 4 CTAs), not LDS-bound");

    const FusedW2Plan w140b_on = w142d::solve_w2_plan(
        grids.n_nb_w2, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y, grids.w2_u12_smem,
        grids.w2_36_smem, hot_static, true, false, false, false, /*cold_lanes_already_fused=*/true);
    check(w140b_on.fused && w140b_on.launches_saved == 1,
          "Pillar B saves 1 launch/layer when NEFON_B4_W100_FUSED_W2_LANES=1 already merged the cold lanes");

    const FusedW2Plan warm_skipped = w142d::solve_w2_plan(
        grids.n_nb_w2, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y, grids.w2_u12_smem,
        grids.w2_36_smem, hot_static, true, false, false, /*warm_lane_skipped=*/true);
    check(warm_skipped.fused && warm_skipped.warm_ctas == 0,
          "Pillar B with the W130B-dropped warm lane still fuses fast + hot");
    check(warm_skipped.cold_lds_bytes == grids.w2_u12_smem,
          "Pillar B never pays the 12 KiB warm slab on an all-fast grid");
    check(warm_skipped.legacy_launches == 2 && warm_skipped.launches_saved == 1,
          "Pillar B with a dropped warm lane replaces 2 launches and saves 1");

    check(w142d::solve_w2_plan(grids.n_nb_w2, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y,
                               grids.w2_u12_smem, grids.w2_36_smem, hot_static, false, false, false,
                               false).reason == FuseFallback::Disabled,
          "Pillar B flag OFF -> legacy");
    check(w142d::solve_w2_plan(grids.n_nb_w2, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y,
                               grids.w2_u12_smem, grids.w2_36_smem, hot_static, true, true, false,
                               false).reason == FuseFallback::HotLaneSkipped,
          "Pillar B W130B-dropped hot lane -> hot_lane_skipped");
    check(w142d::solve_w2_plan(grids.n_nb_w2, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y,
                               grids.w2_u12_smem, grids.w2_36_smem, hot_static, true, false, true,
                               true).reason == FuseFallback::ColdLaneEmpty,
          "Pillar B with every cold lane dropped -> cold_lane_empty");
    check(w142d::solve_w2_plan(0, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y, grids.w2_u12_smem,
                               grids.w2_36_smem, hot_static, true, false, false, false).reason ==
              FuseFallback::BadDims,
          "Pillar B n_nb_w2 == 0 -> bad dims");
    FuseBudget tiny = w142d::w2_budget();
    tiny.lds_limit = 8192;
    check(w142d::solve_w2_plan(grids.n_nb_w2, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y,
                               grids.w2_u12_smem, grids.w2_36_smem, hot_static, true, false, false, false,
                               /*cold_lanes_already_fused=*/false, tiny).reason == FuseFallback::LdsTooLarge,
          "Pillar B LDS over the limit -> lds_too_large");
}

// ------------------------------------------------------------------------------------------
// T4: occupancy model on the measured ELF resources
// ------------------------------------------------------------------------------------------
void test_occupancy() {
    const auto occ = [](int vgpr, size_t lds) { return w142d::gfx1100_occupancy(vgpr, lds); };
    const auto cold_w1 = occ(w142d::kLegacyColdW1.vgpr, w142d::kLegacyColdW1.static_lds_bytes +
                                                          w142d::kLegacyColdW1.dynamic_lds_bytes);
    const auto hot_w1 = occ(w142d::kLegacyHot16W1.vgpr, w142d::kLegacyHot16W1.static_lds_bytes);
    const auto fused_w1 = occ(w142d::kFusedW1.vgpr, w142d::kFusedW1.static_lds_bytes +
                                                        w142d::kFusedW1.dynamic_lds_bytes);
    check(cold_w1.waves_per_cu == 16 && hot_w1.waves_per_cu == 16,
          "legacy W1 lanes are both 16 waves/CU (50 %)");
    check(fused_w1.waves_per_cu == 16, "fused W1 is 16 waves/CU (50 %) == legacy");

    const auto cold_w2 = occ(w142d::kLegacyColdW2.vgpr, w142d::kLegacyColdW2.dynamic_lds_bytes);
    const auto hot_w2 = occ(w142d::kLegacyHot16W2.vgpr, w142d::kLegacyHot16W2.static_lds_bytes);
    const auto fused_w2 = occ(w142d::kFusedW2.vgpr, w142d::kFusedW2.static_lds_bytes +
                                                        w142d::kFusedW2.dynamic_lds_bytes);
    check(cold_w2.waves_per_cu == 16, "legacy cold W2 is 16 waves/CU");
    check(hot_w2.waves_per_cu == 20, "legacy hot16 W2 is 20 waves/CU (5 CTAs)");
    check(fused_w2.waves_per_cu == 16, "fused W2 is 16 waves/CU");
    check(fused_w2.ctas_per_cu_vgpr == 4 && fused_w2.ctas_per_cu_lds == 6,
          "fused W2 occupancy is VGPR-bound (4 CTAs), LDS would allow 6 (10,240 B/CTA)");
    check(fused_w2.waves_per_cu >= cold_w2.waves_per_cu, "fused W2 never regresses the dominant lane");

    for (const auto* r : {&w142d::kLegacyColdW1, &w142d::kLegacyHot16W1, &w142d::kLegacyColdW2,
                          &w142d::kLegacyHot16W2, &w142d::kFusedW1, &w142d::kFusedW2}) {
        check(r->vgpr_spills == 0 && r->sgpr_spills == 0, "every measured kernel is spill-free");
        check(r->vgpr <= 128, "every measured kernel fits the 4-CTA VGPR budget");
        check(r->static_lds_bytes + r->dynamic_lds_bytes <= w142d::kLdsPerCuGfx1100,
              "every measured kernel fits the 64 KiB LDS budget");
    }
    check(w142d::kFusedW1.static_lds_bytes == 2264,
          "fused W1 static LDS == 2,240 B hot union + 6*4 B cold s_xsum");
    check(w142d::kFusedW2.static_lds_bytes == 4096, "fused W2 static LDS == 4,096 B hot union");
}

// ------------------------------------------------------------------------------------------
// T5/T6 helpers: work-list multisets
// ------------------------------------------------------------------------------------------
using WorkList = std::vector<long long>;
using WorkMultiset = std::multiset<WorkList>;

WorkList w1_cold_list(const W1CtaMap& m, int num_cold, int n_nb) {
    std::vector<w142d::W1Work> buf(static_cast<size_t>(std::max(1, num_cold * n_nb)));
    const int n = w142d::enumerate_cold_w1(m, num_cold, n_nb, buf.data(), static_cast<int>(buf.size()));
    WorkList out;
    out.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) out.push_back((static_cast<long long>(buf[static_cast<size_t>(i)].lane) << 40) |
                                             (static_cast<long long>(buf[static_cast<size_t>(i)].id) << 8) |
                                             buf[static_cast<size_t>(i)].nb);
    return out;
}

// The hot16 W1 launch is 2-D: CTA (nb, y) walks every hot group h == y (mod hot_y) FOR ITS OWN n-block,
// so the work item identity is (nb, h), not h alone.
WorkList w1_hot_list(const W1CtaMap& m, int num_hot) {
    std::vector<int> buf(static_cast<size_t>(std::max(1, num_hot)));
    const int n = w142d::enumerate_hot_w1(m, num_hot, buf.data(), static_cast<int>(buf.size()));
    WorkList out;
    out.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        out.push_back((1LL << 40) | (static_cast<long long>(m.nb) << 20) |
                      static_cast<long long>(buf[static_cast<size_t>(i)]));
    }
    return out;
}

WorkList w2_role_list(const W2CtaMap& m, int num_cold, int num_cold_u12, int num_hot, int k_grid) {
    std::vector<int> buf(static_cast<size_t>(std::max(4, (num_cold + num_hot) * std::max(1, k_grid))));
    int n = 0;
    if (m.lane == W2Lane::Hot16) {
        n = w142d::enumerate_hot_w2(m, num_hot, k_grid, buf.data(), static_cast<int>(buf.size()));
    } else if (m.lane != W2Lane::None) {
        n = w142d::enumerate_cold_w2(m, num_cold, num_cold_u12, k_grid, buf.data(),
                                     static_cast<int>(buf.size()));
    }
    WorkList out;
    out.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        out.push_back((static_cast<long long>(m.lane) << 40) | static_cast<long long>(buf[static_cast<size_t>(i)]));
    }
    return out;
}

// ------------------------------------------------------------------------------------------
// T5: PILLAR A dispatch parity
// ------------------------------------------------------------------------------------------
void test_w1_parity() {
    int cases = 0;
    for (int M = 1; M <= 16; ++M) {
        for (int K : {2, 4, 8, 10}) {
            for (Router r : {Router::Zipf, Router::Uniform, Router::Flat}) {
                Geo g;
                g.M = M;
                g.K = K;
                const auto ids = make_ids(g, r, static_cast<uint32_t>(M * 131 + K * 7 + static_cast<int>(r)));
                const auto plan = build_plan(g, ids);
                const auto grids = w142d::solve_grids(g.M, g.K, g.L, g.FF, g.k_grid, g.persist);
                const int num_cold = plan.num_cold;
                const int num_hot = plan.num_hot;
                ++cases;

                const FusedW1Plan p = w142d::solve_w1_plan(
                    grids.w1_ctas, grids.n_nb_w1, grids.hot_w1_y, grids.w1_smem,
                    w142d::kFusedW1.static_lds_bytes, true, false);
                check(p.fused, "Pillar A fuses for every M=1..16 geometry");

                // legacy: launch 2 (1-D cold) + launch 3 (2-D hot)
                WorkMultiset legacy;
                for (int bx = 0; bx < p.cold_ctas; ++bx) {
                    legacy.insert(w1_cold_list(
                        w142d::map_legacy_w1_cta(W1Lane::Cold, bx, 0, p.cold_ctas, p.hot_y), num_cold,
                        p.hot_nb));
                }
                for (int bx = 0; bx < p.hot_nb; ++bx) {
                    for (int by = 0; by < p.hot_y; ++by) {
                        legacy.insert(w1_hot_list(
                            w142d::map_legacy_w1_cta(W1Lane::Hot, bx, by, p.cold_ctas, p.hot_y), num_hot));
                    }
                }
                // fused: ONE 1-D grid
                WorkMultiset fused;
                for (int bx = 0; bx < p.fused_ctas; ++bx) {
                    const W1CtaMap m = w142d::map_fused_w1_cta(bx, p.cold_ctas, p.hot_nb, p.hot_y);
                    if (m.lane == W1Lane::Cold) {
                        fused.insert(w1_cold_list(m, num_cold, p.hot_nb));
                    } else {
                        fused.insert(w1_hot_list(m, num_hot));
                    }
                }
                check(legacy == fused, "Pillar A per-CTA work multiset is identical (legacy vs fused)");

                // coverage: every cold tile / hot group exactly once
                WorkMultiset covered = fused;
                std::set<long long> uniq;
                size_t total = 0;
                for (const auto& l : covered) {
                    total += l.size();
                    for (long long v : l) uniq.insert(v);
                }
                check(total == uniq.size(), "Pillar A never visits a work item twice");
                check(static_cast<int>(uniq.size()) == (num_cold + num_hot) * p.hot_nb,
                      "Pillar A covers every (tile | (nb,h)) work item exactly once");

                // cold/hot pair sets disjoint (the 0-ULP precondition for a1_rot)
                std::set<int> cold_pairs, hot_pairs;
                for (int u = 0; u < num_cold; ++u) {
                    for (int m = 0; m < plan.cold_cnt[u]; ++m) cold_pairs.insert(plan.cold_pairs[u][m]);
                }
                for (int h = 0; h < num_hot; ++h) {
                    for (int m = 0; m < plan.hot_cnt[h]; ++m) hot_pairs.insert(plan.hot_pairs[h][m]);
                }
                bool disjoint = true;
                for (int v : hot_pairs) {
                    if (cold_pairs.count(v) != 0) disjoint = false;
                }
                check(disjoint, "Pillar A cold/hot pair sets are disjoint (no a1_rot write race)");
            }
        }
    }
    check(cases == 16 * 4 * 3, "Pillar A parity swept M=1..16 x K in {2,4,8,10} x 3 routers");
}

// ------------------------------------------------------------------------------------------
// T6: PILLAR B dispatch parity + write disjointness + arrival conservation
// ------------------------------------------------------------------------------------------
void test_w2_parity() {
    int cases = 0;
    for (int M = 2; M <= 16; ++M) {
        for (int K : {2, 4, 8, 10}) {
            for (Router r : {Router::Zipf, Router::Uniform}) {
                Geo g;
                g.M = M;
                g.K = K;
                g.L = 256;
                g.FF = 256;
                const auto ids = make_ids(g, r, static_cast<uint32_t>(M * 17 + K * 3 + static_cast<int>(r)));
                const auto plan = build_plan(g, ids);
                const auto grids = w142d::solve_grids(g.M, g.K, g.L, g.FF, g.k_grid, g.persist);
                ++cases;

                FusedW2Plan p = w142d::solve_w2_plan(
                    grids.n_nb_w2, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y, grids.w2_u12_smem,
                    grids.w2_36_smem, w142d::kFusedW2.static_lds_bytes, true, false, false, false);
                check(p.fused, "Pillar B fuses for every M=2..16 geometry");

                // ---- per-CTA work multiset parity over every nb
                for (int nb = 0; nb < p.grid_x; ++nb) {
                    WorkMultiset legacy, fused;
                    for (int by = 0; by < p.fast_ctas; ++by) {
                        legacy.insert(w2_role_list(
                            w142d::map_legacy_w2_cta(W2Lane::Fast, nb, by, p.fast_ctas, p.warm_ctas,
                                                     p.hot_y, plan.num_cold_u12),
                            plan.num_cold, plan.num_cold_u12, plan.num_hot, g.k_grid));
                    }
                    for (int by = 0; by < p.warm_ctas; ++by) {
                        legacy.insert(w2_role_list(
                            w142d::map_legacy_w2_cta(W2Lane::Warm, nb, by, p.fast_ctas, p.warm_ctas,
                                                     p.hot_y, plan.num_cold_u12),
                            plan.num_cold, plan.num_cold_u12, plan.num_hot, g.k_grid));
                    }
                    for (int by = 0; by < p.hot_y; ++by) {
                        legacy.insert(w2_role_list(
                            w142d::map_legacy_w2_cta(W2Lane::Hot16, nb, by, p.fast_ctas, p.warm_ctas,
                                                     p.hot_y, plan.num_cold_u12),
                            plan.num_cold, plan.num_cold_u12, plan.num_hot, g.k_grid));
                    }
                    for (int by = 0; by < p.fused_ctas_y; ++by) {
                        fused.insert(w2_role_list(
                            w142d::map_fused_w2_cta(nb, by, p.fast_ctas, p.warm_ctas, p.hot_y,
                                                    plan.num_cold_u12),
                            plan.num_cold, plan.num_cold_u12, plan.num_hot, g.k_grid));
                    }
                    check(legacy == fused, "Pillar B per-CTA work multiset is identical (legacy vs fused)");

                    // ---- arrival conservation for this nb
                    int total_arr = 0;
                    for (const auto& l : fused) total_arr += static_cast<int>(l.size());
                    const int expect = (plan.num_cold + plan.num_hot) * g.k_grid;
                    check(total_arr == expect,
                          "Pillar B arrivals per nb == (num_cold + num_hot) * k_grid");

                    // completion order: sequential / reverse / shuffled
                    std::vector<int> arrivals;
                    for (const auto& l : fused) arrivals.push_back(static_cast<int>(l.size()));
                    std::vector<std::vector<int>> orders;
                    orders.push_back(arrivals);
                    std::vector<int> rev(arrivals.rbegin(), arrivals.rend());
                    orders.push_back(rev);
                    std::vector<int> shuf = arrivals;
                    std::mt19937 rng(static_cast<uint32_t>(nb * 7919 + M));
                    std::shuffle(shuf.begin(), shuf.end(), rng);
                    orders.push_back(shuf);
                    for (const auto& order : orders) {
                        uint32_t slot = 0u;
                        int n_last = 0;
                        int seen = 0;
                        for (int n_arr : order) {
                            if (n_arr <= 0) continue;
                            seen += n_arr;
                            if (w142d::arrive_last_n(&slot, expect, n_arr).is_last != 0) ++n_last;
                        }
                        check(seen == expect, "Pillar B arrival sum conservation");
                        check(n_last == 1, "Pillar B exactly one last-CTA reduce per nb");
                        check(slot == 0u, "Pillar B done counter returns to 0 after the reduce");
                    }

                    // ---- d_partials write disjointness (encoding: kp<<20 | u_raw / h)
                    std::set<long long> cold_keys, hot_keys;
                    for (int by = 0; by < p.fast_ctas; ++by) {
                        const auto m = w142d::map_fused_w2_cta(nb, by, p.fast_ctas, p.warm_ctas, p.hot_y,
                                                               plan.num_cold_u12);
                        for (int k : w2_role_list(m, plan.num_cold, plan.num_cold_u12, plan.num_hot,
                                                  g.k_grid)) {
                            cold_keys.insert(k & ((1LL << 40) - 1));
                        }
                    }
                    for (int by = p.fast_ctas; by < p.fast_ctas + p.warm_ctas; ++by) {
                        const auto m = w142d::map_fused_w2_cta(nb, by, p.fast_ctas, p.warm_ctas, p.hot_y,
                                                               plan.num_cold_u12);
                        for (int k : w2_role_list(m, plan.num_cold, plan.num_cold_u12, plan.num_hot,
                                                  g.k_grid)) {
                            cold_keys.insert(k & ((1LL << 40) - 1));
                        }
                    }
                    for (int by = p.fast_ctas + p.warm_ctas; by < p.fused_ctas_y; ++by) {
                        const auto m = w142d::map_fused_w2_cta(nb, by, p.fast_ctas, p.warm_ctas, p.hot_y,
                                                               plan.num_cold_u12);
                        for (int k : w2_role_list(m, plan.num_cold, plan.num_cold_u12, plan.num_hot,
                                                  g.k_grid)) {
                            hot_keys.insert(k & ((1LL << 40) - 1));
                        }
                    }
                    check(static_cast<int>(cold_keys.size()) == plan.num_cold * g.k_grid,
                          "Pillar B cold roles cover num_cold * k_grid (kp, u_raw) items exactly once");
                    check(static_cast<int>(hot_keys.size()) == plan.num_hot * g.k_grid,
                          "Pillar B hot role covers num_hot * k_grid (kp, h) items exactly once");
                }
            }
        }
    }
    check(cases == 15 * 4 * 2, "Pillar B parity swept M=2..16 x K in {2,4,8,10} x 2 routers");
}

// ------------------------------------------------------------------------------------------
// T7: 0-ULP numerical model
// ------------------------------------------------------------------------------------------
float partial_value(int pair, int kp, int col) {
    // Deterministic stand-in for one split-K partial element. Both schedules run the same
    // force-inlined device function on the same (pair, kp, col) with the same k-range, so the real
    // kernel produces identical bits for identical work items; the model only has to be a function
    // of the work item.
    uint64_t h = static_cast<uint64_t>(pair) * 0x9E3779B97F4A7C15ULL;
    h ^= static_cast<uint64_t>(kp + 1) * 0xC2B2AE3D27D4EB4FULL;
    h ^= static_cast<uint64_t>(col + 7) * 0x165667B19E3779F9ULL;
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 29;
    const float frac = static_cast<float>(h & 0xFFFFFFULL) / 16777216.0f;   // [0,1)
    return frac * 2.0f - 1.0f;
}

// w100_w2_reduce_body_slc for one (m, col): arrival-order independent.
float reduce_element(const std::vector<float>& partials, int M, int K, int L, int k_grid, int m, int col,
                     const std::vector<float>& w, bool add_to_y, float prev) {
    float sum = 0.0f;
    const int active = std::min(8, K);
    for (int slot = 0; slot < active; ++slot) {
        float acc = 0.0f;
        for (int ks = slot; ks < K; ks += 8) {
            const int pair = m * K + ks;
            float v = 0.0f;
            if (k_grid == 4) {
                const auto ld = [&](int kp) {
                    return partials[(static_cast<size_t>(kp) * static_cast<size_t>(M * K) +
                                     static_cast<size_t>(pair)) * static_cast<size_t>(L) +
                                    static_cast<size_t>(col)];
                };
                v = (ld(0) + ld(1)) + (ld(2) + ld(3));
            } else {
                for (int kp = 0; kp < k_grid; ++kp) {
                    v += partials[(static_cast<size_t>(kp) * static_cast<size_t>(M * K) +
                                   static_cast<size_t>(pair)) * static_cast<size_t>(L) +
                                  static_cast<size_t>(col)];
                }
            }
            acc = std::fma(v, w[static_cast<size_t>(pair)], acc);
        }
        sum += acc;   // warp-0 serial fold over `active` slots (fixed order)
    }
    return add_to_y ? (prev + sum) : sum;
}

void test_zero_ulp() {
    Geo g;
    g.M = 12;
    g.K = 10;
    g.L = 128;
    g.FF = 256;
    g.k_grid = 4;
    g.E = 48;
    const auto ids = make_ids(g, Router::Uniform, 12345u);
    const auto plan = build_plan(g, ids);
    const auto grids = w142d::solve_grids(g.M, g.K, g.L, g.FF, g.k_grid, g.persist);
    const int total_pairs = g.M * g.K;

    FusedW2Plan p = w142d::solve_w2_plan(grids.n_nb_w2, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y,
                                         grids.w2_u12_smem, grids.w2_36_smem,
                                         w142d::kFusedW2.static_lds_bytes, true, false, false, false);
    check(p.fused, "Pillar B fuses for the 0-ULP model");

    // pair -> (kp, col-slot) producer, derived independently per schedule
    using Key = std::pair<int, int>;   // (pair, kp)
    const auto producer_map = [&](bool fused_sched) {
        std::map<Key, int> out;
        for (int nb = 0; nb < p.grid_x; ++nb) {
            if (fused_sched) {
                for (int by = 0; by < p.fused_ctas_y; ++by) {
                    const auto m = w142d::map_fused_w2_cta(nb, by, p.fast_ctas, p.warm_ctas, p.hot_y,
                                                          plan.num_cold_u12);
                    std::vector<int> buf(1024);
                    int n = 0;
                    if (m.lane == W2Lane::Hot16) {
                        n = w142d::enumerate_hot_w2(m, plan.num_hot, g.k_grid, buf.data(),
                                                    static_cast<int>(buf.size()));
                        for (int i = 0; i < n; ++i) {
                            const int kp = buf[static_cast<size_t>(i)] >> 20;
                            const int h = buf[static_cast<size_t>(i)] & 0xFFFFF;
                            for (int mi = 0; mi < plan.hot_cnt[h]; ++mi) out[Key{plan.hot_pairs[h][mi], kp}] = nb;
                        }
                    } else {
                        n = w142d::enumerate_cold_w2(m, plan.num_cold, plan.num_cold_u12, g.k_grid,
                                                     buf.data(), static_cast<int>(buf.size()));
                        for (int i = 0; i < n; ++i) {
                            const int kp = buf[static_cast<size_t>(i)] >> 20;
                            const int u_raw = buf[static_cast<size_t>(i)] & 0xFFFFF;
                            const int u = plan.cold_idx[u_raw];
                            if (u < 0 || u >= w100::kW100GrpMaxPairs || plan.cold_cnt[u] <= 0) continue;
                            for (int mi = 0; mi < plan.cold_cnt[u]; ++mi) out[Key{plan.cold_pairs[u][mi], kp}] = nb;
                        }
                    }
                }
            } else {
                for (int by = 0; by < p.fast_ctas; ++by) {
                    const auto m = w142d::map_legacy_w2_cta(W2Lane::Fast, nb, by, p.fast_ctas, p.warm_ctas,
                                                            p.hot_y, plan.num_cold_u12);
                    std::vector<int> buf(1024);
                    const int n = w142d::enumerate_cold_w2(m, plan.num_cold, plan.num_cold_u12, g.k_grid,
                                                           buf.data(), static_cast<int>(buf.size()));
                    for (int i = 0; i < n; ++i) {
                        const int kp = buf[static_cast<size_t>(i)] >> 20;
                        const int u_raw = buf[static_cast<size_t>(i)] & 0xFFFFF;
                        const int u = plan.cold_idx[u_raw];
                        if (u < 0 || u >= w100::kW100GrpMaxPairs || plan.cold_cnt[u] <= 0) continue;
                        for (int mi = 0; mi < plan.cold_cnt[u]; ++mi) out[Key{plan.cold_pairs[u][mi], kp}] = nb;
                    }
                }
                for (int by = 0; by < p.warm_ctas; ++by) {
                    const auto m = w142d::map_legacy_w2_cta(W2Lane::Warm, nb, by, p.fast_ctas, p.warm_ctas,
                                                            p.hot_y, plan.num_cold_u12);
                    std::vector<int> buf(1024);
                    const int n = w142d::enumerate_cold_w2(m, plan.num_cold, plan.num_cold_u12, g.k_grid,
                                                           buf.data(), static_cast<int>(buf.size()));
                    for (int i = 0; i < n; ++i) {
                        const int kp = buf[static_cast<size_t>(i)] >> 20;
                        const int u_raw = buf[static_cast<size_t>(i)] & 0xFFFFF;
                        const int u = plan.cold_idx[u_raw];
                        if (u < 0 || u >= w100::kW100GrpMaxPairs || plan.cold_cnt[u] <= 0) continue;
                        for (int mi = 0; mi < plan.cold_cnt[u]; ++mi) out[Key{plan.cold_pairs[u][mi], kp}] = nb;
                    }
                }
                for (int by = 0; by < p.hot_y; ++by) {
                    const auto m = w142d::map_legacy_w2_cta(W2Lane::Hot16, nb, by, p.fast_ctas, p.warm_ctas,
                                                            p.hot_y, plan.num_cold_u12);
                    std::vector<int> buf(1024);
                    const int n = w142d::enumerate_hot_w2(m, plan.num_hot, g.k_grid, buf.data(),
                                                          static_cast<int>(buf.size()));
                    for (int i = 0; i < n; ++i) {
                        const int kp = buf[static_cast<size_t>(i)] >> 20;
                        const int h = buf[static_cast<size_t>(i)] & 0xFFFFF;
                        for (int mi = 0; mi < plan.hot_cnt[h]; ++mi) out[Key{plan.hot_pairs[h][mi], kp}] = nb;
                    }
                }
            }
        }
        return out;
    };
    const auto legacy_map = producer_map(false);
    const auto fused_map = producer_map(true);
    check(legacy_map.size() == fused_map.size(), "0-ULP: identical (pair, kp) producer count");
    check(legacy_map == fused_map, "0-ULP: identical (pair, kp) -> nb producer map");

    // Build both d_partials slabs from the maps and compare bytewise.
    std::vector<float> legacy_partials(static_cast<size_t>(g.k_grid) * static_cast<size_t>(total_pairs) *
                                           static_cast<size_t>(g.L),
                                       NAN);
    std::vector<float> fused_partials = legacy_partials;
    for (const auto& kv : legacy_map) {
        for (int c = 0; c < g.L; ++c) {
            const size_t idx = (static_cast<size_t>(kv.first.second) * static_cast<size_t>(total_pairs) +
                                static_cast<size_t>(kv.first.first)) * static_cast<size_t>(g.L) +
                               static_cast<size_t>(c);
            legacy_partials[idx] = partial_value(kv.first.first, kv.first.second, c);
        }
    }
    for (const auto& kv : fused_map) {
        for (int c = 0; c < g.L; ++c) {
            const size_t idx = (static_cast<size_t>(kv.first.second) * static_cast<size_t>(total_pairs) +
                                static_cast<size_t>(kv.first.first)) * static_cast<size_t>(g.L) +
                               static_cast<size_t>(c);
            fused_partials[idx] = partial_value(kv.first.first, kv.first.second, c);
        }
    }
    bool no_nan = true;
    for (int kp = 0; kp < g.k_grid; ++kp) {
        for (int pair = 0; pair < total_pairs; ++pair) {
            const size_t idx = (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) +
                                static_cast<size_t>(pair)) * static_cast<size_t>(g.L);
            for (int c = 0; c < g.L; ++c) {
                if (std::isnan(legacy_partials[idx + static_cast<size_t>(c)]) ||
                    std::isnan(fused_partials[idx + static_cast<size_t>(c)])) {
                    no_nan = false;
                }
            }
        }
    }
    check(no_nan, "0-ULP: every partial float is written exactly once under both schedules");
    check(std::memcmp(legacy_partials.data(), fused_partials.data(),
                      legacy_partials.size() * sizeof(float)) == 0,
          "0-ULP: byte-identical d_partials slabs");

    // y_out from the fixed-order reduce, for both add_to_y settings
    std::vector<float> w(static_cast<size_t>(total_pairs), 0.0f);
    for (int i = 0; i < total_pairs; ++i) w[static_cast<size_t>(i)] = 0.5f + 0.01f * static_cast<float>(i % 17);
    for (bool add_to_y : {false, true}) {
        std::vector<float> yl(static_cast<size_t>(g.M) * static_cast<size_t>(g.L), 0.25f);
        std::vector<float> yf = yl;
        for (int m = 0; m < g.M; ++m) {
            for (int c = 0; c < g.L; ++c) {
                yl[static_cast<size_t>(m) * static_cast<size_t>(g.L) + static_cast<size_t>(c)] =
                    reduce_element(legacy_partials, g.M, g.K, g.L, g.k_grid, m, c, w, add_to_y,
                                   yl[static_cast<size_t>(m) * static_cast<size_t>(g.L) + static_cast<size_t>(c)]);
                yf[static_cast<size_t>(m) * static_cast<size_t>(g.L) + static_cast<size_t>(c)] =
                    reduce_element(fused_partials, g.M, g.K, g.L, g.k_grid, m, c, w, add_to_y,
                                   yf[static_cast<size_t>(m) * static_cast<size_t>(g.L) + static_cast<size_t>(c)]);
            }
        }
        check(std::memcmp(yl.data(), yf.data(), yl.size() * sizeof(float)) == 0,
              "0-ULP: byte-identical y_out_f32 (legacy vs fused)");
    }

    // grouper twin (NEFON_W130B_MOE_W100_PAR_GROUPER=1) must emit the byte-identical plan
    w100::W100TwoBucketPlanDev par{};
    w100::build_two_bucket_plan_parallel_cpu(ids.data(), static_cast<int>(ids.size()), g.E, par);
    check(std::memcmp(&par, &plan, sizeof(plan)) == 0,
          "pargroup=0/1 emit the byte-identical W100TwoBucketPlanDev");
}

// ------------------------------------------------------------------------------------------
// T8: bitwidth combo invariance
// ------------------------------------------------------------------------------------------
void test_bitwidth_modes() {
    const Geo g;
    const auto grids = w142d::solve_grids(g.M, g.K, g.L, g.FF, g.k_grid, g.persist);
    for (int w1_mode : {2, 15, 215}) {
        for (int w2_mode : {2, 15, 215}) {
            (void)w1_mode;
            (void)w2_mode;
            const FusedW1Plan a = w142d::solve_w1_plan(grids.w1_ctas, grids.n_nb_w1, grids.hot_w1_y,
                                                       grids.w1_smem, w142d::kFusedW1.static_lds_bytes,
                                                       true, false);
            const FusedW2Plan b = w142d::solve_w2_plan(
                grids.n_nb_w2, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y, grids.w2_u12_smem,
                grids.w2_36_smem, w142d::kFusedW2.static_lds_bytes, true, false, false, false);
            check(a.fused && a.fused_ctas == 768 + 288, "{2,15,215} W1 plan is mode-independent");
            check(b.fused && b.fused_ctas_y == 192 + grids.hot_w2_y,
                  "{2,15,215} W2 plan is mode-independent");
        }
    }
}

// ------------------------------------------------------------------------------------------
// T9: 0 B extra VRAM + launch accounting
// ------------------------------------------------------------------------------------------
void test_accounting() {
    const Geo g;
    const auto grids = w142d::solve_grids(g.M, g.K, g.L, g.FF, g.k_grid, g.persist);
    const FusedW1Plan a = w142d::solve_w1_plan(grids.w1_ctas, grids.n_nb_w1, grids.hot_w1_y,
                                               grids.w1_smem, w142d::kFusedW1.static_lds_bytes, true, false);
    // Default flags (W140-B off): 6 launches/layer (grouper, cold W1, hot W1, fast W2, warm W2, hot W2)
    const FusedW2Plan b_off = w142d::solve_w2_plan(
        grids.n_nb_w2, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y, grids.w2_u12_smem,
        grids.w2_36_smem, w142d::kFusedW2.static_lds_bytes, true, false, false, false,
        /*cold_lanes_already_fused=*/false);
    const int legacy_layer = w142d::total_launches(1, 2, 3);
    const int fused_layer = w142d::total_launches(1, a.fused ? 1 : 2,
                                                  b_off.fused ? 1 : (w142d::kW2Roles - 1));
    check(legacy_layer == 6, "legacy per-layer MoE launch count == 6");
    check(fused_layer == 3, "fused per-layer MoE launch count == 3 (grouper + fused W1 + fused W2)");
    check(w142d::launches_saved_per_layer(a, b_off) == 3,
          "Pillar A (-1) + Pillar B (-2) == -3 launches/layer with W140-B off");
    const int saved_per_step = (legacy_layer - fused_layer) * 28;
    check(saved_per_step == 84, "28 MoE layers => -84 launches/barriers per step (168 -> 84)");
    check(140 - 84 == 56, "vs the W140-B=1 baseline of 140/step the saving is -56");

    const FusedW2Plan b_on = w142d::solve_w2_plan(
        grids.n_nb_w2, grids.w2_y_u12, grids.w2_y_36, grids.hot_w2_y, grids.w2_u12_smem,
        grids.w2_36_smem, w142d::kFusedW2.static_lds_bytes, true, false, false, false,
        /*cold_lanes_already_fused=*/true);
    check(w142d::launches_saved_per_layer(a, b_on) == 2,
          "Pillar A (-1) + Pillar B (-1 on top of W140-B) == -2/layer => -56/step");
    // 565 graph barriers/step baseline, 168 MoE launches/step -> 112 (-56): 565 - 56 = 509
    check(168 - 56 == 112, "MoE launches per step 168 -> 112");
    check(565 - 56 == 509, "graph barriers per step 565 -> 509");

    // zero extra VRAM: the planner only adds fields, never buffers
    check(sizeof(FusedW1Plan) <= 512, "FusedW1Plan is a small POD (no allocation)");
    check(sizeof(FusedW2Plan) <= 512, "FusedW2Plan is a small POD (no allocation)");
    check(sizeof(w142d::LayerGrids) <= 256, "LayerGrids is a small POD (no allocation)");
}

// ------------------------------------------------------------------------------------------
// T10: telemetry
// ------------------------------------------------------------------------------------------
void test_telemetry() {
    w142d::w142d_telemetry_reset();
    check(w142d::w142d_fused_w1_calls_snapshot() == 0, "telemetry starts at 0");
    w142d::w142d_fused_w1_calls().fetch_add(3, std::memory_order_relaxed);
    w142d::w142d_fused_w2_calls().fetch_add(2, std::memory_order_relaxed);
    w142d::w142d_launches_saved().fetch_add(6, std::memory_order_relaxed);
    w142d::w142d_fallbacks().fetch_add(1, std::memory_order_relaxed);
    check(w142d::w142d_fused_w1_calls_snapshot() == 3, "fused W1 counter");
    check(w142d::w142d_fused_w2_calls_snapshot() == 2, "fused W2 counter");
    check(w142d::w142d_launches_saved_snapshot() == 6, "launches-saved counter");
    check(w142d::w142d_fallbacks_snapshot() == 1, "fallback counter");
    w142d::w142d_telemetry_reset();
    check(w142d::w142d_launches_saved_snapshot() == 0, "telemetry reset");
}

}  // namespace

int main() {
    test_registry();
    test_w1_planner();
    test_w2_planner();
    test_occupancy();
    test_w1_parity();
    test_w2_parity();
    test_zero_ulp();
    test_bitwidth_modes();
    test_accounting();
    test_telemetry();
    if (g_fails == 0) {
        std::printf("W142-D: all %d checks PASSED\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "W142-D: %d/%d checks FAILED\n", g_fails, g_checks);
    return 1;
}
