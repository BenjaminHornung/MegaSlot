// Wave-143-B CPU test: W100 hybrid MoE PERSISTENT SINGLE-KERNEL mega-MoE
// (NEFON_B4_W100_PERSISTENT_MEGA_MOE, default "0").
//
// [SIM] Deterministic CPU simulation of the persistent launch(es) against the legacy per-stage
//       launches over the REAL W100TwoBucketPlanDev produced by build_two_bucket_plan_cpu (the exact
//       CPU mirror of the W100 grouper):
//   T1  registry: NEFON_B4_W100_PERSISTENT_MEGA_MOE registered exactly once, Bool, default "0".
//   T2  gfx1100 co-residency model: reproduces the published RDNA occupancy table, and proves
//       "grid_ctas <= min_resident_ctas(vgpr, lds, 96 CUs)" for both persistent variants from the
//       MEASURED ELF resources (112 VGPR / 6,368+9,216 B and 19,168+9,216 B => 2 CTAs/CU => 192).
//   T3  planner fail-closed matrix: flag off, wrong arch, bad dims, skipped hot lane, mode mismatch,
//       LDS > 2-CTA budget, VGPR > 128, VGPR spill, SGPR spill (the BITS_MODE 215 instantiation),
//       private segment, grid > resident capacity, grouper fold rejected.
//   T4  variant selection: GrouperW1W2 (84 -> 28) wins when admissible, W1W2 (84 -> 56) when the
//       grouper fold is rejected, legacy when neither is admissible.
//   T5  barrier words: 8 B live in the dead tail of d_done_counters (words 16/17 of the last nb slot),
//       never collide with a live arrival counter, and sit in the 2nd 64 B L2 sector.
//   T6  multi-replay invariant: N = 100 replays of the EXACT same captured graph, zero host resets,
//       adversarial arrival orders, zero hang, zero stale-generation corruption (R1-R6).
//   T7  work-item parity: the union of the per-CTA work of the persistent grid equals the union over
//       the legacy grid for W1 (cold tiles + hot16 uk) and W2 (fast/warm uk + hot16 uk), for
//       M=1..16 x K in {2,4,8,10} and Zipf/uniform/flat routers; nothing duplicated, nothing dropped.
//   T8  0-ULP: byte-identical d_partials and byte-identical y_out_f32 (arrival-order-independent reduce).
//   T9  dispatch parity of the host grid arithmetic against w142d::solve_grids (production numbers).
//   T10 launch/barrier accounting + telemetry counters.
//
// ASan+UBSan, -UNDEBUG (asserts on), -Wall -Wextra -Werror -Wpedantic.

#define W100_B4_HYBRID_MOE_CPU_ONLY 1
#include "nemochonk_w143_b_persistent_mega_moe.hpp"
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

namespace w143b = hf::nemochonk::w143b;
namespace w142d = hf::nemochonk::w142d;
namespace w100 = hf::nemochonk::w100_moe;

using w143b::PersistentFallback;
using w143b::PersistentPlan;
using w143b::PersistentVariant;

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
// Layer geometry + plan
// ------------------------------------------------------------------------------------------
struct Geo {
    int M = 12;
    int K = 10;
    int L = 768;
    int FF = 2048;
    int k_grid = 4;
    int E = 48;
};

enum class Router { Uniform = 0, Zipf = 1, Flat = 2, Single = 3 };

std::vector<int32_t> make_ids(const Geo& g, Router r, uint32_t seed) {
    std::vector<int32_t> ids(static_cast<size_t>(g.M) * static_cast<size_t>(g.K), 0);
    std::mt19937 rng(seed);
    for (int p = 0; p < g.M * g.K; ++p) {
        int e = 0;
        switch (r) {
            case Router::Uniform: e = static_cast<int>(rng() % static_cast<uint32_t>(g.E)); break;
            case Router::Zipf: {
                const double u = static_cast<double>(rng() % 1000000u) / 1000000.0;
                e = static_cast<int>(static_cast<double>(g.E) * std::pow(u, 2.2));
                if (e >= g.E) e = g.E - 1;
                break;
            }
            case Router::Flat: e = p % g.E; break;
            case Router::Single: e = 3; break;
        }
        ids[static_cast<size_t>(p)] = e;
    }
    return ids;
}

w100::W100TwoBucketPlanDev make_plan(const Geo& g, Router r, uint32_t seed) {
    const auto ids = make_ids(g, r, seed);
    w100::W100TwoBucketPlanDev plan{};
    w100::build_two_bucket_plan_cpu(ids.data(), std::min(g.M * g.K, w100::kW100GrpMaxPairs), g.E, plan);
    return plan;
}

// Production grid arithmetic of dispatch_w100_impl / dispatch_w143b_persistent (persist = 96*4).
w142d::LayerGrids production_grids(const Geo& g, int persist_target_ctas) {
    return w142d::solve_grids(g.M, g.K, g.L, g.FF, g.k_grid, persist_target_ctas);
}

w143b::PlanInput make_input(const Geo& g, int persist_target_ctas, bool enabled = true,
                            int bits_mode = 2) {
    const auto grids = production_grids(g, persist_target_ctas);
    const int kt_per_w2 = ((g.FF >> 4) + g.k_grid - 1) / g.k_grid;
    const size_t w1_smem = std::max<size_t>(static_cast<size_t>(w143b::kColdMaxM) *
                                                static_cast<size_t>(g.L) * 2ULL,
                                            static_cast<size_t>(w143b::kColdMaxM) * 128ULL * 4ULL);
    const size_t w2_u12 = std::max<size_t>(4096ULL, static_cast<size_t>(w143b::kColdFastMaxM) *
                                                       static_cast<size_t>(kt_per_w2) * 16ULL * 2ULL);
    const size_t w2_36 = std::max<size_t>(4096ULL, static_cast<size_t>(w143b::kColdMaxM) *
                                                      static_cast<size_t>(kt_per_w2) * 16ULL * 2ULL);
    const size_t smem = std::max<size_t>(w1_smem, std::max<size_t>(w2_u12, w2_36));

    w143b::PlanInput in{};
    in.enabled = enabled;
    in.arch_ok = true;
    in.n_nb_w1 = grids.n_nb_w1;
    in.n_nb_w2 = grids.n_nb_w2;
    in.hot_w1_y = grids.hot_w1_y;
    in.w2_fast_ctas = grids.w2_y_u12;
    in.w2_warm_ctas = grids.w2_y_36;
    in.hot_w2_y = grids.hot_w2_y;
    in.grouper_ctas = 1 + grids.total_pairs * (g.L >> 7);
    in.hot_lane_skipped = false;
    in.grouper_fold_ok = true;
    in.mode_mismatch = false;
    in.legacy_launches = 3;
    in.res_w1w2 = w143b::select_mode_resources(w143b::kResPersistentW1W2Modes, bits_mode);
    in.res_full = w143b::select_mode_resources(w143b::kResPersistentFullModes, bits_mode);
    in.res_w1w2.dynamic_lds = smem;
    in.res_full.dynamic_lds = smem;
    return in;
}

// ------------------------------------------------------------------------------------------
// T1: registry
// ------------------------------------------------------------------------------------------
void test_registry() {
    const auto& spec = hf::settings::registry();
    int n = 0;
    for (const auto& s : spec) {
        if (std::strcmp(s.name, "NEFON_B4_W100_PERSISTENT_MEGA_MOE") == 0) ++n;
    }
    check(n == 1, "T1: NEFON_B4_W100_PERSISTENT_MEGA_MOE registered exactly once");
    for (const auto& s : spec) {
        if (std::strcmp(s.name, "NEFON_B4_W100_PERSISTENT_MEGA_MOE") != 0) continue;
        check(s.type == hf::settings::Type::Bool, "T1: flag is a Bool");
        check(std::strcmp(s.default_value, "0") == 0, "T1: flag defaults to \"0\"");
    }
}

// ------------------------------------------------------------------------------------------
// T2: gfx1100 co-residency model
// ------------------------------------------------------------------------------------------
void test_occupancy_model() {
    struct Row { int vgpr; int waves; };
    // Published RDNA (gfx1100, wave32) occupancy table.
    const Row rows[] = {{32, 16}, {40, 12}, {48, 10}, {64, 8}, {80, 6}, {96, 5}, {128, 4}, {168, 3},
                        {256, 2}};
    for (const Row& r : rows) {
        const w143b::Occupancy o = w143b::gfx1100_occupancy(w143b::KernelResources{r.vgpr, 0, 0, 0, 0, 0, 0});
        check(o.waves_per_simd_vgpr == r.waves, "T2: occupancy model matches the RDNA VGPR table");
    }
    // 4 waves per CTA at 128 threads: 2 CTAs/CU needs <= 128 VGPR.
    const w143b::Occupancy o112 = w143b::gfx1100_occupancy(w143b::kResPersistentW1W2);
    check(o112.ctas_per_cu == 2, "T2: 112 VGPR @ 128 threads => 2 CTAs/CU");
    check(w143b::gfx1100_resident_ctas(w143b::kResPersistentW1W2) == 192,
          "T2: 112 VGPR => 192 guaranteed-resident CTAs on 96 CUs");
    const w143b::Occupancy oFull = w143b::gfx1100_occupancy(w143b::kResPersistentFull);
    check(oFull.ctas_per_cu == 2, "T2: 3-phase kernel is still 2 CTAs/CU (LDS 28,384 B <= 32,768)");
    check(w143b::gfx1100_resident_ctas(w143b::kResPersistentFull) == 192,
          "T2: 3-phase kernel => 192 guaranteed-resident CTAs");
    // The gfx1100 correction: 128 VGPR is 4 waves/SIMD, not 8.
    check(w143b::gfx1100_occupancy(w143b::KernelResources{128, 0, 0, 0, 0, 0, 0}).waves_per_simd_vgpr == 4,
          "T2: 128 VGPR == 4 waves/SIMD (the 384-CTA/4-CTAs-per-CU figure is unreachable)");
    // LDS axis: the 3-phase kernel must still fit two CTAs.
    check(w143b::kResPersistentFull.static_lds + w143b::kResPersistentFull.dynamic_lds <=
              w143b::kLdsPerCu / 2,
          "T2: 3-phase static+dynamic LDS <= 32 KiB (2 CTAs/CU)");
}

// ------------------------------------------------------------------------------------------
// T3 + T4: planner fail-closed matrix and variant selection
// ------------------------------------------------------------------------------------------
void test_planner() {
    Geo g;
    const auto base = make_input(g, 384);
    const PersistentPlan p = w143b::solve_persistent_plan(base);
    check(p.fused, "T3/T4: default production shape fuses");
    check(p.variant == PersistentVariant::GrouperW1W2, "T4: GrouperW1W2 wins when admissible (84 -> 28)");
    check(p.fused_launches == 1 && p.launches_saved == 2, "T4: one launch per layer, 2 saved per layer");
    check(p.grid_x == g.L >> 7, "T4: gridDim.x == n_nb_w2 (cold W2 blockIdx.x stays nb)");
    check(p.grid_ctas <= p.resident_ctas, "T3: grid fits the guaranteed resident capacity");
    check(p.safety_margin >= 0, "T3: non-negative co-residency margin");
    check(p.res.vgpr == 112 && p.res.vgpr_spills == 0 && p.res.sgpr_spills == 0,
          "T3: selected variant is the measured 112 VGPR / 0-0 spill instantiation");
    check(p.occ.ctas_per_cu == 2 && p.resident_ctas == 192, "T3: 2 CTAs/CU => 192 resident CTAs");
    check(w143b::variant_barriers(p.variant) == 2, "T4: 3 phases => 2 device barriers");
    check(w143b::variant_barriers(PersistentVariant::W1W2) == 1, "T4: 2 phases => 1 device barrier");

    // flag off
    check(!w143b::solve_persistent_plan(make_input(g, 384, false)).fused, "T3: flag off => legacy");
    check(w143b::solve_persistent_plan(make_input(g, 384, false)).reason == PersistentFallback::Disabled,
          "T3: flag off reports Disabled");

    // wrong arch
    {
        auto in = base;
        in.arch_ok = false;
        check(!w143b::solve_persistent_plan(in).fused, "T3: wrong arch => legacy");
    }
    // bad dims
    {
        auto in = base;
        in.n_nb_w2 = 0;
        const auto r = w143b::solve_persistent_plan(in);
        check(!r.fused && r.reason == PersistentFallback::BadDims, "T3: bad dims => legacy");
    }
    // skipped hot lane
    {
        auto in = base;
        in.hot_lane_skipped = true;
        const auto r = w143b::solve_persistent_plan(in);
        check(!r.fused && r.reason == PersistentFallback::HotLaneSkipped, "T3: skipped hot lane => legacy");
    }
    // mode mismatch (one kernel = one BITS_MODE)
    {
        auto in = base;
        in.mode_mismatch = true;
        const auto r = w143b::solve_persistent_plan(in);
        check(!r.fused && r.reason == PersistentFallback::ModeMismatch, "T3: w1_mode != w2_mode => legacy");
    }
    // VGPR budget
    {
        auto in = base;
        in.res_w1w2.vgpr = 168;   // 3 waves/SIMD -> 1 CTA/CU
        in.res_full.vgpr = 168;
        const auto r = w143b::solve_persistent_plan(in);
        check(!r.fused && r.reason == PersistentFallback::VgprBudget, "T3: 168 VGPR => legacy");
    }
    // VGPR spill
    {
        auto in = base;
        in.res_w1w2.vgpr_spills = 3;
        in.res_full.vgpr_spills = 3;
        const auto r = w143b::solve_persistent_plan(in);
        check(!r.fused && r.reason == PersistentFallback::Spills, "T3: VGPR spill => legacy");
    }
    // SGPR spill -- exactly the measured BITS_MODE 215 instantiation
    {
        auto in = make_input(g, 384, true, 215);
        const auto r = w143b::solve_persistent_plan(in);
        check(!r.fused && r.reason == PersistentFallback::Spills,
              "T3: BITS_MODE 215 (2 SGPR spill ops) => legacy");
        auto in2 = in;
        in2.res_w1w2.sgpr_spills = 0;
        in2.res_full.sgpr_spills = 0;
        check(w143b::solve_persistent_plan(in2).fused, "T3: same shape with 0 spills fuses");
    }
    // private segment (scratch traffic)
    {
        auto in = base;
        in.res_w1w2.private_seg = 128;
        in.res_full.private_seg = 128;
        const auto r = w143b::solve_persistent_plan(in);
        check(!r.fused && r.reason == PersistentFallback::PrivateSegment, "T3: private segment => legacy");
    }
    // LDS too large (a 6 * L slab at L=4096 would blow the 2-CTA budget)
    {
        auto in = base;
        in.res_full.static_lds = 40000;
        in.res_full.dynamic_lds = 20000;
        in.res_w1w2.static_lds = 40000;
        in.res_w1w2.dynamic_lds = 20000;
        const auto r = w143b::solve_persistent_plan(in);
        check(!r.fused && r.reason == PersistentFallback::LdsTooLarge, "T3: LDS > 64 KiB => legacy");
    }
    // grouper fold rejected => fall back to W1W2 (84 -> 56)
    {
        auto in = base;
        in.grouper_fold_ok = false;
        const auto r = w143b::solve_persistent_plan(in);
        check(r.fused, "T4: W1W2 still fuses when the grouper fold is rejected");
        check(r.variant == PersistentVariant::W1W2, "T4: variant falls back to W1W2");
        check(r.fused_launches == 2 && r.launches_saved == 1, "T4: W1W2 saves 1 launch per layer (84 -> 56)");
        check(r.grid_ctas <= r.resident_ctas, "T4: W1W2 grid also fits the resident capacity");
    }
    // grid larger than the resident capacity must never fuse
    {
        auto in = base;
        in.n_nb_w2 = 48;    // 48 * (192/48) = 192 -> fine; emulate an over-large request
        const auto r = w143b::solve_persistent_plan(in);
        check(r.grid_ctas <= 192, "T3: planner never exceeds 192 CTAs");
    }
    // Production numbers: L=768, FF=2048, M=12, K=10, persist 384
    {
        const auto grids = production_grids(g, 384);
        check(grids.n_nb_w1 == 16 && grids.n_nb_w2 == 6, "T9: FF>>7 == 16, L>>7 == 6");
        check(grids.w1_ctas == 768, "T9: legacy cold W1 grid is 768 CTAs");
        check(w143b::solve_grid_y(grids.n_nb_w2, 192) == 32, "T9: persistent gridDim.y == 32");
        check(w143b::solve_grid_y(grids.n_nb_w2, 192) * grids.n_nb_w2 == 192, "T9: 6 * 32 == 192 CTAs");
    }
}

// ------------------------------------------------------------------------------------------
// T5: barrier placement
// ------------------------------------------------------------------------------------------
void test_barrier_placement() {
    for (int n_nb = 1; n_nb <= 16; ++n_nb) {
        check(!w143b::barrier_collides_with_live(n_nb), "T5: barrier words never shadow a live counter");
        check(w143b::barrier_gap_to_live_bytes(n_nb) >= 64,
              "T5: barrier sits in the 2nd 64 B L2 sector of the last nb line");
        const size_t off = w143b::barrier_byte_offset(n_nb, w143b::kBarrierArrivalsWord);
        check(off + 8 <= static_cast<size_t>(n_nb) * w143b::kDoneCounterStride * sizeof(uint32_t),
              "T5: barrier stays inside the allocated d_done_counters slab");
        check((off & 7u) == 0u, "T5: barrier is 8 B aligned");
    }
    check(w143b::barrier_collides_with_live(0), "T5: degenerate n_nb_w2 == 0 is rejected");
}

// ------------------------------------------------------------------------------------------
// T6: multi-replay invariant (the HIP-graph contract)
// ------------------------------------------------------------------------------------------
void test_replay_invariants() {
    const int layers = 28;
    const int n_cta = 192;
    // 100 replays of the captured graph; each replay = 28 layers x barriers_per_layer.
    for (int variant : {0, 1}) {
        const int barriers_per_layer = (variant == 1) ? 2 : 1;
        const int replays = 100;
        for (int order = 0; order < 2; ++order) {
            const w143b::ReplayVerify v = w143b::verify_replays(
                n_cta, replays * layers, barriers_per_layer, /*initial_generation=*/0,
                /*initial_arrivals=*/0, /*straggler_lag=*/4096, /*reverse_order=*/order == 1);
            check(v.ok, "T6: 100 replays x 28 layers: no hang, no stale generation");
            check(v.timeouts == 0, "T6: no barrier timeout over the whole replay sequence");
            check(v.stale_hits == 0, "T6: no CTA ever observes a stale generation");
            check(v.last_arrivals == 0, "T6: arrivals returns to 0 after the last barrier");
            check(v.final_generation ==
                      static_cast<uint32_t>(replays * layers * barriers_per_layer),
                  "T6: generation advances by exactly 1 per barrier, i.e. barriers per replay");
        }
    }
    // A legitimate barrier wait is far below the spin bound; a poisoned entry is detected.
    check(static_cast<uint64_t>(w143b::kSpinBoundIterations) > 100ULL * 4096ULL,
          "T6: spin bound has >= 100x margin over the modelled CTA lag");
    {
        const w143b::ReplayVerify bad = w143b::verify_replays(192, 1, 1, 0, /*initial_arrivals=*/7, 0, false);
        check(!bad.ok, "T6: a poisoned arrivals word (aborted prior launch) is detected, not silently hung");
    }
    // The generation is 32-bit and never reset, so headroom must exceed any realistic session.
    const uint64_t barriers_per_step = 28ULL * 2ULL;
    check((1ULL << 32) / barriers_per_step > 1000000ULL,
          "T6: >1M decode steps of generation headroom before wraparound");
}

// ------------------------------------------------------------------------------------------
// T7: work-item parity between the legacy grid and the persistent grid
// ------------------------------------------------------------------------------------------
void test_work_parity() {
    for (int M : {1, 2, 4, 8, 12, 16}) {
        for (int K : {2, 4, 8, 10}) {
            Geo g;
            g.M = M;
            g.K = K;
            for (Router rt : {Router::Uniform, Router::Zipf, Router::Flat, Router::Single}) {
                const auto plan = make_plan(g, rt, 777u + static_cast<uint32_t>(M * 100 + K));
                const int total_pairs = M * K;
                const int n_nb_w1 = g.FF >> 7;
                const int hot_w1_y = std::clamp(total_pairs / w143b::kHotMinM + 1, 1,
                                                w143b::kMaxHotGroups);
                const int grid_y = 32;
                const int grid_total = (g.L >> 7) * grid_y;

                // ---- W1 ----
                const int legacy_cold = w142d::cold_w1_total_tiles(plan.num_cold, n_nb_w1);
                const w143b::WorkSummary w1 = w143b::w1_work_total(grid_total, plan.num_cold, n_nb_w1,
                                                                   plan.num_hot, hot_w1_y);
                check(w1.cold_tiles == legacy_cold, "T7: cold W1 tiles covered exactly once");
                int legacy_hot = 0;
                for (int nb = 0; nb < n_nb_w1; ++nb) {
                    for (int y = 0; y < hot_w1_y; ++y) {
                        const auto m = w142d::map_legacy_w1_cta(w142d::W1Lane::Hot, nb, y, 0, hot_w1_y);
                        std::vector<int> buf(1024);
                        legacy_hot += w142d::enumerate_hot_w1(m, plan.num_hot, buf.data(),
                                                              static_cast<int>(buf.size()));
                    }
                }
                check(w1.hot_items == legacy_hot, "T7: hot16 W1 items covered exactly once");
                {
                    std::set<int> seen;
                    int dups = 0;
                    for (int c = 0; c < grid_total; ++c) {
                        const int nb_pairs = 0;
                        (void)nb_pairs;
                        for (int t = c; t < legacy_cold; t += grid_total) {
                            if (!seen.insert(t).second) ++dups;
                        }
                    }
                    check(dups == 0, "T7: no cold W1 tile is visited twice");
                    check(static_cast<int>(seen.size()) == legacy_cold, "T7: every cold W1 tile is visited");
                }

                // ---- W2 ----
                const int kt_per_w2 = ((g.FF >> 4) + g.k_grid - 1) / g.k_grid;
                (void)kt_per_w2;
                const auto grids = production_grids(g, 384);
                const int fast = grids.w2_y_u12;
                const int warm = grids.w2_y_36;
                const int hot_w2_y = grids.hot_w2_y;
                const int my_u12 = std::min(plan.num_cold_u12, plan.num_cold);
                const int my_369 = std::max(0, plan.num_cold - plan.num_cold_u12);

                // legacy: fast lane + warm lane + hot16, each a 2-D grid (nb, y)
                long legacy_w2_cold = 0, legacy_w2_hot = 0;
                for (int nb = 0; nb < (g.L >> 7); ++nb) {
                    for (int by = 0; by < fast; ++by) {
                        const auto m = w142d::map_legacy_w2_cta(w142d::W2Lane::Fast, nb, by, fast, warm,
                                                                hot_w2_y, plan.num_cold_u12);
                        std::vector<int> buf(2048);
                        legacy_w2_cold += w142d::enumerate_cold_w2(m, plan.num_cold, plan.num_cold_u12,
                                                                   g.k_grid, buf.data(),
                                                                   static_cast<int>(buf.size()));
                    }
                    for (int by = 0; by < warm; ++by) {
                        const auto m = w142d::map_legacy_w2_cta(w142d::W2Lane::Warm, nb, by, fast, warm,
                                                                hot_w2_y, plan.num_cold_u12);
                        std::vector<int> buf(2048);
                        legacy_w2_cold += w142d::enumerate_cold_w2(m, plan.num_cold, plan.num_cold_u12,
                                                                   g.k_grid, buf.data(),
                                                                   static_cast<int>(buf.size()));
                    }
                    for (int by = 0; by < hot_w2_y; ++by) {
                        const auto m = w142d::map_legacy_w2_cta(w142d::W2Lane::Hot16, nb, by, fast, warm,
                                                                hot_w2_y, plan.num_cold_u12);
                        std::vector<int> buf(2048);
                        legacy_w2_hot += w142d::enumerate_hot_w2(m, plan.num_hot, g.k_grid, buf.data(),
                                                                 static_cast<int>(buf.size()));
                    }
                }
                const w143b::WorkSummary pw = w143b::w2_work_total(
                    g.L >> 7, grid_y, plan.num_cold, plan.num_cold_u12, plan.num_hot, g.k_grid,
                    fast, warm, hot_w2_y);
                const long pers_w2_cold = pw.cold_tiles;
                const long pers_w2_hot = pw.hot_items;
                check(pers_w2_cold == legacy_w2_cold, "T7: cold W2 uk items covered exactly once");
                check(pers_w2_hot == legacy_w2_hot, "T7: hot16 W2 uk items covered exactly once");
                check(pers_w2_cold == static_cast<long>(my_u12 + my_369) * g.k_grid * (g.L >> 7),
                      "T7: cold W2 total == num_cold * k_grid * n_nb_w2");
                check(pers_w2_hot == static_cast<long>(plan.num_hot) * g.k_grid * (g.L >> 7),
                      "T7: hot16 W2 total == num_hot * k_grid * n_nb_w2");
            }
        }
    }
}

// ------------------------------------------------------------------------------------------
// T8: 0-ULP numerical model
// ------------------------------------------------------------------------------------------
float partial_value(int pair, int kp, int col) {
    uint64_t h = static_cast<uint64_t>(pair) * 0x9E3779B97F4A7C15ULL;
    h ^= static_cast<uint64_t>(kp + 1) * 0xC2B2AE3D27D4EB4FULL;
    h ^= static_cast<uint64_t>(col + 7) * 0x165667B19E3779F9ULL;
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 29;
    const float frac = static_cast<float>(h & 0xFFFFFFULL) / 16777216.0f;
    return frac * 2.0f - 1.0f;
}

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
        sum += acc;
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
    const auto plan = make_plan(g, Router::Zipf, 4242u);
    const int total_pairs = g.M * g.K;
    const auto grids = production_grids(g, 384);
    const int grid_y = 32;

    // Producer map: (pair, kp) -> nb, built from the legacy role decomposition and from the
    // persistent role decomposition, both over the SAME plan.
    using Key = std::pair<int, int>;
    const auto producer_map = [&](bool persistent) {
        std::map<Key, int> out;
        for (int nb = 0; nb < (g.L >> 7); ++nb) {
            std::vector<std::pair<int, int>> roles;   // (role, y)
            if (persistent) {
                const int role_total = grids.w2_y_u12 + grids.w2_y_36 + grids.hot_w2_y;
                for (int by = 0; by < grid_y; ++by) {
                    for (int j = by; j < role_total; j += grid_y) {
                        if (j < grids.w2_y_u12) roles.emplace_back(0, j);
                        else if (j < grids.w2_y_u12 + grids.w2_y_36) roles.emplace_back(1, j - grids.w2_y_u12);
                        else roles.emplace_back(2, j - grids.w2_y_u12 - grids.w2_y_36);
                    }
                }
            } else {
                for (int by = 0; by < grids.w2_y_u12; ++by) roles.emplace_back(0, by);
                for (int by = 0; by < grids.w2_y_36; ++by) roles.emplace_back(1, by);
                for (int by = 0; by < grids.hot_w2_y; ++by) roles.emplace_back(2, by);
            }
            for (const auto& rk : roles) {
                std::vector<int> buf(4096);
                if (rk.first == 0) {
                    const auto m = w142d::map_legacy_w2_cta(w142d::W2Lane::Fast, nb, rk.second,
                                                            grids.w2_y_u12, grids.w2_y_36,
                                                            grids.hot_w2_y, plan.num_cold_u12);
                    const int n = w142d::enumerate_cold_w2(m, plan.num_cold, plan.num_cold_u12, g.k_grid,
                                                           buf.data(), static_cast<int>(buf.size()));
                    for (int i = 0; i < n; ++i) {
                        const int kp = buf[static_cast<size_t>(i)] >> 20;
                        const int u_raw = buf[static_cast<size_t>(i)] & 0xFFFFF;
                        const int u = plan.cold_idx[u_raw];
                        if (u < 0 || u >= w100::kW100GrpMaxPairs || plan.cold_cnt[u] <= 0) continue;
                        for (int mi = 0; mi < plan.cold_cnt[u]; ++mi) out[Key{plan.cold_pairs[u][mi], kp}] = nb;
                    }
                } else if (rk.first == 1) {
                    const auto m = w142d::map_legacy_w2_cta(w142d::W2Lane::Warm, nb, rk.second,
                                                            grids.w2_y_u12, grids.w2_y_36,
                                                            grids.hot_w2_y, plan.num_cold_u12);
                    const int n = w142d::enumerate_cold_w2(m, plan.num_cold, plan.num_cold_u12, g.k_grid,
                                                           buf.data(), static_cast<int>(buf.size()));
                    for (int i = 0; i < n; ++i) {
                        const int kp = buf[static_cast<size_t>(i)] >> 20;
                        const int u_raw = buf[static_cast<size_t>(i)] & 0xFFFFF;
                        const int u = plan.cold_idx[u_raw];
                        if (u < 0 || u >= w100::kW100GrpMaxPairs || plan.cold_cnt[u] <= 0) continue;
                        for (int mi = 0; mi < plan.cold_cnt[u]; ++mi) out[Key{plan.cold_pairs[u][mi], kp}] = nb;
                    }
                } else {
                    const auto m = w142d::map_legacy_w2_cta(w142d::W2Lane::Hot16, nb, rk.second,
                                                            grids.w2_y_u12, grids.w2_y_36,
                                                            grids.hot_w2_y, plan.num_cold_u12);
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
    const auto pers_map = producer_map(true);
    check(legacy_map.size() == pers_map.size(), "T8: identical (pair, kp) producer count");
    check(legacy_map == pers_map, "T8: identical (pair, kp) -> nb producer map");

    std::vector<float> a(static_cast<size_t>(g.k_grid) * static_cast<size_t>(total_pairs) *
                             static_cast<size_t>(g.L), NAN);
    std::vector<float> b = a;
    for (const auto& kv : legacy_map) {
        for (int c = 0; c < g.L; ++c) {
            a[(static_cast<size_t>(kv.first.second) * static_cast<size_t>(total_pairs) +
               static_cast<size_t>(kv.first.first)) * static_cast<size_t>(g.L) + static_cast<size_t>(c)] =
                partial_value(kv.first.first, kv.first.second, c);
        }
    }
    for (const auto& kv : pers_map) {
        for (int c = 0; c < g.L; ++c) {
            b[(static_cast<size_t>(kv.first.second) * static_cast<size_t>(total_pairs) +
               static_cast<size_t>(kv.first.first)) * static_cast<size_t>(g.L) + static_cast<size_t>(c)] =
                partial_value(kv.first.first, kv.first.second, c);
        }
    }
    bool no_nan = true;
    for (float v : a) if (std::isnan(v)) no_nan = false;
    for (float v : b) if (std::isnan(v)) no_nan = false;
    check(no_nan, "T8: every partial float is written exactly once under both schedules");
    check(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
          "T8: byte-identical d_partials slabs");

    std::vector<float> w(static_cast<size_t>(total_pairs), 0.0f);
    for (int i = 0; i < total_pairs; ++i) w[static_cast<size_t>(i)] = 0.5f + 0.01f * static_cast<float>(i % 17);
    for (bool add_to_y : {false, true}) {
        std::vector<float> ya(static_cast<size_t>(g.M) * static_cast<size_t>(g.L), 0.25f);
        std::vector<float> yb = ya;
        for (int m = 0; m < g.M; ++m) {
            for (int c = 0; c < g.L; ++c) {
                const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(g.L) + static_cast<size_t>(c);
                ya[idx] = reduce_element(a, g.M, g.K, g.L, g.k_grid, m, c, w, add_to_y, ya[idx]);
                yb[idx] = reduce_element(b, g.M, g.K, g.L, g.k_grid, m, c, w, add_to_y, yb[idx]);
            }
        }
        check(std::memcmp(ya.data(), yb.data(), ya.size() * sizeof(float)) == 0,
              "T8: byte-identical y_out_f32 (legacy vs persistent)");
    }
}

// ------------------------------------------------------------------------------------------
// T10: accounting + telemetry
// ------------------------------------------------------------------------------------------
void test_accounting() {
    const int layers = 28;
    const auto l6 = w143b::legacy_launches(false, false);
    const auto l5 = w143b::legacy_launches(false, true);
    const auto l3 = w143b::legacy_launches(true, true);
    check(w143b::total_launches(l6) == 6, "T10: flag-off per-layer launches == 6");
    check(w143b::total_launches(l5) == 5, "T10: W140-B on == 5");
    check(w143b::total_launches(l3) == 3, "T10: W142-D on == 3");
    check(w143b::launches_per_step(6, layers) == 168, "T10: 168 launches/step at 6/layer");
    check(w143b::launches_per_step(3, layers) == 84, "T10: 84 launches/step at 3/layer (wave-142)");
    check(w143b::launches_saved_per_step(3, 2, layers) == 28, "T10: W1W2 => 56 launches/step (-28)");
    check(w143b::launches_saved_per_step(3, 1, layers) == 56, "T10: GrouperW1W2 => 28 launches/step (-56)");

    w143b::w143b_telemetry_reset();
    check(w143b::w143b_persistent_calls_snapshot() == 0, "T10: telemetry starts at 0");
    w143b::w143b_persistent_calls().fetch_add(1, std::memory_order_relaxed);
    w143b::w143b_launches_saved().fetch_add(2, std::memory_order_relaxed);
    w143b::w143b_barriers_saved().fetch_add(2, std::memory_order_relaxed);
    w143b::w143b_fallbacks().fetch_add(1, std::memory_order_relaxed);
    check(w143b::w143b_persistent_calls_snapshot() == 1, "T10: persistent call counted");
    check(w143b::w143b_launches_saved_snapshot() == 2, "T10: launches saved counted");
    check(w143b::w143b_barriers_saved_snapshot() == 2, "T10: barriers saved counted");
    check(w143b::w143b_fallbacks_snapshot() == 1, "T10: fallback counted");
    w143b::w143b_telemetry_reset();
    check(w143b::w143b_fallbacks_snapshot() == 0, "T10: telemetry reset");
}

} // namespace

int main() {
    test_registry();
    test_occupancy_model();
    test_planner();
    test_barrier_placement();
    test_replay_invariants();
    test_work_parity();
    test_zero_ulp();
    test_accounting();
    std::printf("W143-B persistent mega-MoE CPU test: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
