// Wave-140-B CPU test: W100 hybrid MoE FUSED cold-W2 lanes (NEFON_B4_W100_FUSED_W2_LANES, default "0").
//
// [SIM] Deterministic CPU simulation of the partitioned-grid launch vs the legacy two-launch
//       (fast slice_mode=0 / warm slice_mode=1) schedule over the REAL W100TwoBucketPlanDev built by
//       build_two_bucket_plan_cpu (the exact CPU mirror of the W100 grouper):
//   T1 fail-closed launch planner (flag off, empty fast/warm lane, warm lane skipped by W130B dead
//      buckets, bad grid, > 64 KiB LDS) + production B=4/M=12/K=10 grid numbers (768 + 384 -> 1152 CTAs).
//   T2 CTA mapping: for every (nb, blockIdx.y) the fused kernel's (lane, y_idx, step_uk, slice_begin,
//      slice_mode, MAX_C) equals the legacy launch's mapping and the visited work items (uk, kp, u_raw)
//      are identical.
//   T3 d_partials write-disjointness: every float of the cold partials slab is written by exactly ONE
//      CTA/work-item (no write race); cold/hot pair sets disjoint.
//   T4 d_done_counters conservation: sum(my_arr) == (num_cold + num_hot) * k_grid per nb, exactly one
//      is_last crossing per nb, counter returns to 0, for sequential / reverse / shuffled completion
//      orders (CPU replica of nc_exl3_splitk_arrive_last_n), plus the zero-arrival early return.
//   T5 0-ULP bit identity: byte-identical partials and fused-reduce y_out (k_grid==4 pairwise, other
//      k_grid linear ascending kp order, add_to_y in {false,true}) between legacy and fused schedules.
//      The per-item VALU math is a deterministic stand-in keyed on (pid, kp, col, k-range, cnt); the
//      real kernel calls the same force-inline device functions with identical arguments for identical
//      items ([C]), so identical items => identical bits.
//   T6 gfx1100 occupancy model on the [M] compiler .vgpr_count values (base.dev.co / new.dev.co census).
//   T7 settings registry: NEFON_B4_W100_FUSED_W2_LANES registered once, Bool, default "0", 0 duplicates.
//   T8 telemetry counters.

#define W100_B4_HYBRID_MOE_CPU_ONLY 1
#include "nemochonk_w140_b_w100_fused_w2.hpp"
#include "nemochonk_w100_b4_hybrid_moe.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using hf::nemochonk::w140b::CtaMap;
using hf::nemochonk::w140b::FusedW2Fallback;
using hf::nemochonk::w140b::W100FusedW2Plan;
using hf::nemochonk::w140b::W2Lane;
using hf::nemochonk::w140b::WorkItem;
using hf::nemochonk::w100_moe::build_two_bucket_plan_cpu;
using hf::nemochonk::w100_moe::W100TwoBucketPlanDev;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

// --- contract constants must mirror the W100 kernel header -------------------------------
static_assert(hf::nemochonk::w140b::kColdFastMaxM == hf::nemochonk::w100_moe::kW100ColdFastMaxM, "kColdFastMaxM");
static_assert(hf::nemochonk::w140b::kColdMaxM == hf::nemochonk::w100_moe::kW100ColdMaxM, "kColdMaxM");
static_assert(hf::nemochonk::w140b::kThreadsPerCta == 128, "128 threads/CTA");

// --- production geometry (B=4, M=12, K=10, L=768, FF=4096, k_grid2=4, persist_target_ctas=384) ---
constexpr int kL = 768;
constexpr int kFF = 4096;
constexpr int kE = 512;
constexpr int kNNbW2 = kL >> 7;          // 6
constexpr int kPersistTargetCtas = 384;  // max(96, 96 CUs * 4)

// Exact replica of dispatch_w100_impl grid math for the W2 lanes.
struct LegacyGrid {
    int w2_y_u12;
    int w2_y_36;
    int hot_w2_y;
    size_t w2_u12_smem;
    size_t w2_36_smem;
};
LegacyGrid legacy_grid(int total_pairs, int k_grid2) {
    LegacyGrid g{};
    const int kt_per_w2 = ((kFF >> 4) + k_grid2 - 1) / k_grid2;
    g.w2_u12_smem = std::max<size_t>(4096ULL, static_cast<size_t>(hf::nemochonk::w100_moe::kW100ColdFastMaxM) * static_cast<size_t>(kt_per_w2) * 16ULL * sizeof(unsigned short));
    g.w2_36_smem  = std::max<size_t>(4096ULL, static_cast<size_t>(hf::nemochonk::w100_moe::kW100ColdMaxM) * static_cast<size_t>(kt_per_w2) * 16ULL * sizeof(unsigned short));
    g.w2_y_u12 = std::clamp(total_pairs * k_grid2, 1, std::max(16, (kPersistTargetCtas * 2) / std::max(1, kNNbW2)));
    g.w2_y_36  = std::clamp((total_pairs / 3 + 1) * k_grid2, 1, std::max(8, kPersistTargetCtas / std::max(1, kNNbW2)));
    g.hot_w2_y  = std::clamp((total_pairs / hf::nemochonk::w100_moe::kW100HotMinM + 1) * k_grid2, 1, hf::nemochonk::w100_moe::kW100MaxHotGroups * 4);
    return g;
}

// --- schedule model ----------------------------------------------------------------------
struct CtaWork {
    int nb;
    int block_idx_y;   // fused: blockIdx.y in [0, fast+warm); legacy: blockIdx.y within its own launch
    CtaMap map;
    int my_arr;
    std::vector<WorkItem> items;
};

std::vector<CtaWork> schedule_fused(const W100TwoBucketPlanDev& plan, const LegacyGrid& g, int k_grid) {
    std::vector<CtaWork> out;
    const int fused_ctas = g.w2_y_u12 + g.w2_y_36;
    std::vector<WorkItem> buf(1024);
    for (int nb = 0; nb < kNNbW2; ++nb) {
        for (int by = 0; by < fused_ctas; ++by) {
            CtaWork w{};
            w.nb = nb;
            w.block_idx_y = by;
            w.map = hf::nemochonk::w140b::map_fused_cta(by, g.w2_y_u12, g.w2_y_36, plan.num_cold_u12);
            w.my_arr = hf::nemochonk::w140b::enumerate_lane_work(w.map, k_grid, plan.num_cold, plan.num_cold_u12, buf.data(), static_cast<int>(buf.size()));
            w.items.assign(buf.begin(), buf.begin() + std::min<int>(w.my_arr, static_cast<int>(buf.size())));
            out.push_back(w);
        }
    }
    return out;
}

std::vector<CtaWork> schedule_legacy(const W100TwoBucketPlanDev& plan, const LegacyGrid& g, int k_grid, bool warm_skipped) {
    std::vector<CtaWork> out;
    std::vector<WorkItem> buf(1024);
    for (int nb = 0; nb < kNNbW2; ++nb) {
        for (int by = 0; by < g.w2_y_u12; ++by) {  // launch 4a (fast)
            CtaWork w{};
            w.nb = nb;
            w.block_idx_y = by;
            w.map = hf::nemochonk::w140b::map_legacy_cta(W2Lane::Fast, by, g.w2_y_u12, g.w2_y_36, plan.num_cold_u12);
            w.my_arr = hf::nemochonk::w140b::enumerate_lane_work(w.map, k_grid, plan.num_cold, plan.num_cold_u12, buf.data(), static_cast<int>(buf.size()));
            w.items.assign(buf.begin(), buf.begin() + std::min<int>(w.my_arr, static_cast<int>(buf.size())));
            out.push_back(w);
        }
        if (!warm_skipped) {
            for (int by = 0; by < g.w2_y_36; ++by) {  // launch 4b (warm)
                CtaWork w{};
                w.nb = nb;
                w.block_idx_y = by;
                w.map = hf::nemochonk::w140b::map_legacy_cta(W2Lane::Warm, by, g.w2_y_u12, g.w2_y_36, plan.num_cold_u12);
                w.my_arr = hf::nemochonk::w140b::enumerate_lane_work(w.map, k_grid, plan.num_cold, plan.num_cold_u12, buf.data(), static_cast<int>(buf.size()));
                w.items.assign(buf.begin(), buf.begin() + std::min<int>(w.my_arr, static_cast<int>(buf.size())));
                out.push_back(w);
            }
        }
    }
    return out;
}

// --- router-style top-k with distinct ids per token (W100 contract: cnt <= M <= 16) -------------
std::vector<int32_t> gen_router(int M, int K, int E, std::mt19937_64& rng, double zipf) {
    std::vector<int32_t> ids(static_cast<size_t>(M) * static_cast<size_t>(K), -1);
    std::exponential_distribution<double> exp(zipf > 0.0 ? zipf : 1.0);
    for (int t = 0; t < M; ++t) {
        std::set<int32_t> used;
        int placed = 0;
        for (int tries = 0; tries < 64 && placed < K; ++tries) {
            const int e = (zipf > 0.0) ? std::min(E - 1, static_cast<int>(exp(rng))) : static_cast<int>(rng() % static_cast<uint64_t>(E));
            if (e < 0 || e >= E || !used.insert(e).second) continue;
            ids[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(placed)] = e;
            ++placed;
        }
        for (int e = 0; e < E && placed < K; ++e) {  // fill remainder with fresh distinct experts
            if (used.insert(e).second) {
                ids[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(placed)] = e;
                ++placed;
            }
        }
        while (placed < K) {  // K > E degenerate: pad with -1 (invalid id, skipped by grouper)
            ids[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(placed)] = -1;
            ++placed;
        }
    }
    return ids;
}

// ------------------------------------------------------------------------------------------
// T1: planner
// ------------------------------------------------------------------------------------------
void test_planner() {
    using hf::nemochonk::w140b::solve_plan;
    {
        const W100FusedW2Plan p = solve_plan(128, 64, 4096, 12288, /*enabled=*/true, 6, false);
        check(p.fused, "planner: production numbers must fuse");
        check(p.reason == FusedW2Fallback::None, "planner: reason none");
        check(p.grid_x == 6 && p.fast_ctas_y == 128 && p.warm_ctas_y == 64, "planner: grid fields preserved");
        check(p.fused_ctas_y == 192, "planner: fused gridDim.y = 192");
        check(p.fused_lds_bytes == 12288, "planner: fused LDS = max(4096, 12288)");
        check(p.launches_saved == 1, "planner: 1 launch saved");
    }
    {
        const W100FusedW2Plan p = solve_plan(128, 64, 4096, 12288, /*enabled=*/false, 6, false);
        check(!p.fused && p.reason == FusedW2Fallback::Disabled, "planner: flag off -> Disabled");
        check(p.launches_saved == 0, "planner: 0 saved when disabled");
    }
    check(!solve_plan(0, 64, 4096, 12288, true, 6, false).fused && solve_plan(0, 64, 4096, 12288, true, 6, false).reason == FusedW2Fallback::EmptyFastLane, "planner: fast_ctas==0 fail-closed");
    check(!solve_plan(128, 0, 4096, 12288, true, 6, false).fused && solve_plan(128, 0, 4096, 12288, true, 6, false).reason == FusedW2Fallback::EmptyWarmLane, "planner: warm_ctas==0 fail-closed");
    check(!solve_plan(128, 0, 4096, 12288, true, 6, /*warm_lane_skipped=*/true).fused &&
          solve_plan(128, 0, 4096, 12288, true, 6, true).reason == FusedW2Fallback::WarmLaneSkipped, "planner: warm skipped takes precedence (never 12 KiB on an all-fast grid)");
    check(!solve_plan(128, 64, 4096, 12288, true, 0, false).fused && solve_plan(128, 64, 4096, 12288, true, 0, false).reason == FusedW2Fallback::BadGridX, "planner: n_nb_w2==0 fail-closed");
    check(!solve_plan(128, 64, 4096, 65537, true, 6, false).fused && solve_plan(128, 64, 4096, 65537, true, 6, false).reason == FusedW2Fallback::LdsTooLarge, "planner: > 64 KiB LDS fail-closed");
    check(solve_plan(128, 64, 4096, 65536, true, 6, false).fused, "planner: exactly 64 KiB LDS is allowed");
    check(solve_plan(128, 64, 16384, 8192, true, 6, false).fused && solve_plan(128, 64, 16384, 8192, true, 6, false).fused_lds_bytes == 16384, "planner: fused LDS = max even if fast is larger");
    // production B=4/M=12/K=10/k_grid2=4 grid numbers (dispatch_w100_impl @ persist_target_ctas=384)
    {
        const LegacyGrid g = legacy_grid(12 * 10, 4);
        check(g.w2_y_u12 == 128 && g.w2_y_36 == 64, "legacy grid: w2_y_u12=128 (768 CTAs), w2_y_36=64 (384 CTAs)");
        check(g.w2_u12_smem == 4096 && g.w2_36_smem == 12288, "legacy grid: 4,096 B / 12,288 B dynamic LDS");
        check(g.hot_w2_y == 72, "legacy grid: hot_w2_y=72 (432 CTAs)");
        const W100FusedW2Plan p = solve_plan(g.w2_y_u12, g.w2_y_36, g.w2_u12_smem, g.w2_36_smem, true, kNNbW2, false);
        check(p.fused && p.fused_ctas_y * kNNbW2 == 1152, "production: fused launch = 1152 CTAs = 768 + 384");
        check(p.fused_lds_bytes == 12288, "production: fused dynamic LDS = 12,288 B");
    }
    {
        constexpr W100FusedW2Plan cp = solve_plan(1, 1, 1, 1, true, 1, false);
        static_assert(cp.fused && cp.launches_saved == 1, "solve_plan must be constexpr");
    }
    check(std::string(hf::nemochonk::w140b::fallback_name(FusedW2Fallback::WarmLaneSkipped)) == "warm_lane_skipped", "fallback_name");
}

// ------------------------------------------------------------------------------------------
// T2: CTA mapping == legacy mapping, identical work items
// ------------------------------------------------------------------------------------------
long long cta_key(const CtaWork& w) {
    return (static_cast<long long>(w.nb) << 40) ^ (static_cast<long long>(static_cast<int>(w.map.lane) + 1) << 32) ^ static_cast<long long>(w.map.y_idx);
}

void run_case(const std::vector<int32_t>& ids, int M, int K, int k_grid, std::mt19937_64& rng, const char* tag,
               int& out_num_cold, int& out_u12, int& out_num_hot) {
    const int total_pairs = M * K;
    W100TwoBucketPlanDev plan{};
    build_two_bucket_plan_cpu(ids.data(), total_pairs, kE, plan);
    out_num_cold = plan.num_cold; out_u12 = plan.num_cold_u12; out_num_hot = plan.num_hot;
    const LegacyGrid g = legacy_grid(total_pairs, k_grid);
    const std::vector<CtaWork> fused = schedule_fused(plan, g, k_grid);
    const std::vector<CtaWork> legacy = schedule_legacy(plan, g, k_grid, false);

    // T2: same CTA set + identical per-CTA mapping and items
    check(fused.size() == legacy.size(), tag);
    std::vector<long long> kf, kl;
    for (const auto& w : fused) kf.push_back(cta_key(w));
    for (const auto& w : legacy) kl.push_back(cta_key(w));
    std::sort(kf.begin(), kf.end());
    std::sort(kl.begin(), kl.end());
    check(kf == kl, "mapping: same (nb, lane, y_idx) CTA set");
    std::size_t mism = 0;
    for (const auto& wf : fused) {
        for (const auto& wl : legacy) {
            if (cta_key(wf) != cta_key(wl)) continue;
            const bool same_map = wf.map.step_uk == wl.map.step_uk && wf.map.slice_begin == wl.map.slice_begin &&
                                  wf.map.slice_mode == wl.map.slice_mode && wf.map.max_c == wl.map.max_c &&
                                  wf.map.y_idx == wl.map.y_idx && wf.map.lane == wl.map.lane;
            if (!same_map || wf.my_arr != wl.my_arr || wf.items != wl.items) ++mism;
            break;
        }
    }
    check(mism == 0, "mapping: identical (lane, y_idx, step_uk, slice_begin, slice_mode, MAX_C) + identical uk items per CTA");
    int n_fast = 0, n_warm = 0;
    for (const auto& w : fused) {
        if (w.map.lane == W2Lane::Fast) { ++n_fast; check(w.block_idx_y < g.w2_y_u12, "fused: fast CTAs have blockIdx.y < fast_ctas"); check(w.map.max_c == 2 && w.map.slice_mode == 0 && w.map.step_uk == g.w2_y_u12, "fused: fast map fields"); }
        else { ++n_warm; check(w.block_idx_y >= g.w2_y_u12 && w.block_idx_y < g.w2_y_u12 + g.w2_y_36, "fused: warm CTAs in [fast_ctas, fast_ctas + warm_ctas)"); check(w.map.max_c == 6 && w.map.slice_mode == 1 && w.map.step_uk == g.w2_y_36 && w.map.slice_begin == plan.num_cold_u12, "fused: warm map fields"); }
    }
    check(n_fast == kNNbW2 * g.w2_y_u12 && n_warm == kNNbW2 * g.w2_y_36, "fused: CTA counts = 6 * (fast_ctas + warm_ctas)");
    check(hf::nemochonk::w140b::map_fused_cta(g.w2_y_u12 + g.w2_y_36, g.w2_y_u12, g.w2_y_36, plan.num_cold_u12).lane == W2Lane::None, "mapping: blockIdx.y == fused_ctas -> None");
    check(hf::nemochonk::w140b::map_fused_cta(-1, g.w2_y_u12, g.w2_y_36, plan.num_cold_u12).lane == W2Lane::None, "mapping: blockIdx.y < 0 -> None");

    // T3: d_partials write disjointness over the fused schedule
    {
        const size_t slab = static_cast<size_t>(k_grid) * static_cast<size_t>(total_pairs) * static_cast<size_t>(kL);
        std::vector<uint8_t> writes(slab, 0);
        std::set<int> cold_pids, hot_pids;
        for (const auto& w : fused) {
            for (const WorkItem& it : w.items) {
                const int u = plan.cold_idx[it.u_raw];
                check(u >= 0 && u < plan.num_cold, "partials: cold_idx[u_raw] in range");
                const int cnt = plan.cold_cnt[u];
                check(cnt >= 1 && cnt <= hf::nemochonk::w100_moe::kW100ColdMaxM, "partials: cnt in [1, 6]");
                check((w.map.slice_mode == 0) == (cnt <= hf::nemochonk::w100_moe::kW100ColdFastMaxM), "partials: fast lane holds cnt<=2, warm holds cnt>=3");
                for (int m = 0; m < cnt; ++m) {
                    const int pid = plan.cold_pairs[u][m];
                    cold_pids.insert(pid);
                    const size_t row = (static_cast<size_t>(it.kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid)) * static_cast<size_t>(kL);
                    for (int c = 0; c < 128; ++c) ++writes[row + static_cast<size_t>(w.nb) * 128u + static_cast<size_t>(c)];
                }
            }
        }
        for (int h = 0; h < plan.num_hot; ++h)
            for (int m = 0; m < plan.hot_cnt[h]; ++m) hot_pids.insert(plan.hot_pairs[h][m]);
        size_t over = 0;
        for (size_t i = 0; i < slab; ++i) if (writes[i] > 1) ++over;
        check(over == 0, "partials: no float written twice (write-race free)");
        size_t full_rows = 0;
        for (int pid : cold_pids) {
            for (int kp = 0; kp < k_grid; ++kp) {
                bool full = true;
                for (int c = 0; c < kL; ++c) if (writes[(static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid)) * kL + static_cast<size_t>(c)] != 1) { full = false; break; }
                if (full) ++full_rows;
            }
        }
        check(full_rows == cold_pids.size() * static_cast<size_t>(k_grid), "partials: every (cold pair, kp) row fully written exactly once");
        for (int p : cold_pids) check(hot_pids.count(p) == 0, "partials: cold/hot pair sets disjoint");
    }

    // T4: d_done_counters conservation (cold fused + unchanged hot launch) over 3 completion orders
    {
        const int total_arr = hf::nemochonk::w140b::total_arrivals(plan.num_cold, plan.num_hot, k_grid);
        std::vector<int> hot_arr;
        for (int by = 0; by < g.hot_w2_y; ++by) {
            int my = 0;
            for (int uk = by; uk < plan.num_hot * k_grid; uk += g.hot_w2_y) ++my;
            hot_arr.push_back(my);
        }
        struct Arr { int nb; int n; };
        std::vector<Arr> base;
        for (const auto& w : fused) if (w.my_arr > 0) base.push_back({w.nb, w.my_arr});
        for (int nb = 0; nb < kNNbW2; ++nb) for (int a : hot_arr) if (a > 0) base.push_back({nb, a});
        long long sum_all = 0;
        for (const Arr& a : base) sum_all += a.n;
        check(sum_all == static_cast<long long>(total_arr) * kNNbW2, "arrivals: total over all nb == kNNbW2 * (num_cold+num_hot)*k_grid");
        for (int order = 0; order < 3; ++order) {
            std::vector<Arr> arr = base;
            if (order == 1) std::reverse(arr.begin(), arr.end());
            if (order == 2) std::shuffle(arr.begin(), arr.end(), rng);
            std::vector<uint32_t> counters(static_cast<size_t>(kNNbW2), 0u);
            std::vector<int> last_per_nb(static_cast<size_t>(kNNbW2), 0);
            for (const Arr& a : arr) {
                const auto r = hf::nemochonk::w140b::arrive_last_n(&counters[static_cast<size_t>(a.nb)], total_arr, a.n);
                last_per_nb[static_cast<size_t>(a.nb)] += r.is_last;
            }
            for (int nb = 0; nb < kNNbW2; ++nb) {
                check(last_per_nb[static_cast<size_t>(nb)] == (total_arr > 0 ? 1 : 0), "arrivals: exactly one is_last crossing per nb when any work exists");
                check(counters[static_cast<size_t>(nb)] == 0u, "arrivals: counter returns to 0 for the next layer/step");
            }
        }
        // zero-arrival early return: when total_arr == 0 and !add_to_y, exactly ONE fast CTA with y_idx==0
        // per nb zero-fills y (legacy: launch 4a blockIdx.y==0; fused: blockIdx.y==0 -> Fast, y_idx==0).
        int zero_fillers = 0;
        for (const auto& w : fused) {
            const int my_n = hf::nemochonk::w140b::lane_my_n(w.map.slice_mode, plan.num_cold, plan.num_cold_u12);
            if (my_n <= 0 && w.map.slice_mode == 0 && total_arr <= 0 && w.map.y_idx == 0) ++zero_fillers;
        }
        check(zero_fillers == (total_arr <= 0 ? kNNbW2 : 0), "zero-fill: exactly one y_idx==0 fast CTA per nb iff no arrivals at all");
    }
}

// ------------------------------------------------------------------------------------------
// T5: 0-ULP bit identity
// ------------------------------------------------------------------------------------------
float item_value(uint32_t pid, int kp, int col, int k_start, int k_end, int cnt) {
    float acc = 0.0f;
    uint32_t h = (static_cast<uint32_t>(pid) * 2654435761u) ^ (static_cast<uint32_t>(kp) * 40503u) ^ (static_cast<uint32_t>(col) * 2246822519u) ^ static_cast<uint32_t>(cnt);
    for (int k = k_start; k < k_end; ++k) {  // ascending k order (kernel: exact ascending k-tile FMA order)
        h ^= h << 13; h ^= h >> 17; h ^= h << 5;
        const float w = static_cast<float>(static_cast<int>(h & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
        const float x = static_cast<float>(static_cast<int>((h >> 16) & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
        acc = std::fma(x, w, acc);
    }
    return acc;
}

void wht128(float* v) {  // 128-point butterfly (hf::wht128_warp_f32 stand-in; deterministic)
    for (int off = 16; off > 0; off >>= 1)
        for (int i = 0; i < 128; ++i) if ((i & off) == 0) { const float a = v[i], b = v[i ^ off]; v[i] = a + b; v[i ^ off] = a - b; }
}

void run_numeric(const std::vector<int32_t>& ids, int M, int K, int k_grid, const W100TwoBucketPlanDev& plan,
                 const std::vector<CtaWork>& sched, std::vector<float>& partials, std::vector<float>& y, bool add_to_y) {
    const int total_pairs = M * K;
    const size_t stride_kp = static_cast<size_t>(total_pairs) * static_cast<size_t>(kL);
    partials.assign(static_cast<size_t>(k_grid) * stride_kp, 0.0f);
    const int total_kt = kFF >> 4;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    for (const auto& w : sched) {
        for (const WorkItem& it : w.items) {
            const int u = plan.cold_idx[it.u_raw];
            const int cnt = plan.cold_cnt[u];
            const int k_start = it.kp * kt_per, k_end = std::min(total_kt, k_start + kt_per);
            for (int m = 0; m < cnt; ++m) {
                const int pid = plan.cold_pairs[u][m];
                float* row = &partials[static_cast<size_t>(it.kp) * stride_kp + static_cast<size_t>(pid) * kL];
                for (int c = 0; c < 128; ++c) row[w.nb * 128 + c] = item_value(static_cast<uint32_t>(pid), it.kp, w.nb * 128 + c, k_start, k_end, cnt);
            }
        }
    }
    // fused reduce replica of w100_w2_reduce_body_slc: per (m, pair): v[col] = sum_kp partials (k_grid==4:
    // (f0+f1)+(f2+f3), else ascending), WHT-128, x half scale, fmaf(v*scale, topk_w), ascending slot sum,
    // y = add_to_y ? prev + t : t.
    y.assign(static_cast<size_t>(M) * kL, 0.0f);
    std::vector<float> prev(y.size());
    for (size_t i = 0; i < prev.size(); ++i) prev[i] = static_cast<float>(static_cast<int>((i * 7919u) & 0xFFu) - 128) * 0.01f;
    for (int m = 0; m < M; ++m) {
        for (int nb = 0; nb < kNNbW2; ++nb) {
            std::vector<float> t(128, 0.0f);
            const int active = std::min(8, K);
            for (int slot = 0; slot < active; ++slot) {
                std::vector<float> s(128, 0.0f);
                for (int ks = slot; ks < K; ks += 8) {
                    const int pair = m * K + ks;
                    const int e = ids[static_cast<size_t>(pair)];
                    if (e < 0 || e >= kE) continue;
                    const float wt = static_cast<float>(static_cast<int>((static_cast<uint32_t>(pair) * 31u) & 0x3Fu) - 32) * 0.125f;
                    std::vector<float> v(128, 0.0f);
                    for (int c = 0; c < 128; ++c) {
                        const size_t col = static_cast<size_t>(nb) * 128u + static_cast<size_t>(c);
                        if (k_grid == 4) {
                            const float f0 = partials[0 * stride_kp + static_cast<size_t>(pair) * kL + col], f1 = partials[1 * stride_kp + static_cast<size_t>(pair) * kL + col];
                            const float f2 = partials[2 * stride_kp + static_cast<size_t>(pair) * kL + col], f3 = partials[3 * stride_kp + static_cast<size_t>(pair) * kL + col];
                            v[c] = (f0 + f1) + (f2 + f3);
                        } else {
                            float a = 0.0f;
                            for (int kp = 0; kp < k_grid; ++kp) a += partials[static_cast<size_t>(kp) * stride_kp + static_cast<size_t>(pair) * kL + col];
                            v[c] = a;
                        }
                    }
                    wht128(v.data());
                    for (int c = 0; c < 128; ++c) {
                        const float sc = static_cast<float>(static_cast<int>((static_cast<uint32_t>(e) * 131u + static_cast<uint32_t>(c)) & 0x7Fu) - 64) * 0.03125f;
                        s[c] = std::fma(v[c] * sc, wt, s[c]);
                    }
                }
                for (int c = 0; c < 128; ++c) t[c] += s[c];
            }
            for (int c = 0; c < 128; ++c) {
                float* dst = &y[static_cast<size_t>(m) * kL + static_cast<size_t>(nb) * 128u];
                dst[c] = add_to_y ? (prev[static_cast<size_t>(m) * kL + static_cast<size_t>(nb) * 128u + static_cast<size_t>(c)] + t[c]) : t[c];
            }
        }
    }
}

void test_bit_identity(const std::vector<int32_t>& ids, int M, int K, int k_grid, const char* tag) {
    const int total_pairs = M * K;
    W100TwoBucketPlanDev plan{};
    build_two_bucket_plan_cpu(ids.data(), total_pairs, kE, plan);
    const LegacyGrid g = legacy_grid(total_pairs, k_grid);
    const std::vector<CtaWork> fused = schedule_fused(plan, g, k_grid);
    const std::vector<CtaWork> legacy = schedule_legacy(plan, g, k_grid, false);
    for (int add = 0; add < 2; ++add) {
        std::vector<float> pf, yf, pl, yl;
        run_numeric(ids, M, K, k_grid, plan, fused, pf, yf, add != 0);
        run_numeric(ids, M, K, k_grid, plan, legacy, pl, yl, add != 0);
        check(pf.size() == pl.size() && std::memcmp(pf.data(), pl.data(), pf.size() * sizeof(float)) == 0, tag);
        check(yf.size() == yl.size() && std::memcmp(yf.data(), yl.data(), yf.size() * sizeof(float)) == 0, "bit-identity: y_out_f32 identical (fused reduce on identical partials)");
        // sanity: the oracle is non-trivial (not all zeros) whenever any cold work exists
        if (plan.num_cold > 0) {
            bool nz = false;
            for (float v : pf) if (v != 0.0f) { nz = true; break; }
            check(nz, "bit-identity: partials oracle non-degenerate");
        }
    }
}

// ------------------------------------------------------------------------------------------
// T6: gfx1100 occupancy model on the [M] compiler VGPR counts (AMDHSA .vgpr_count, base/new.dev.co)
// ------------------------------------------------------------------------------------------
void test_occupancy() {
    using hf::nemochonk::w140b::gfx1100_occupancy;
    {
        constexpr auto o = gfx1100_occupancy(64, 4096);   // legacy fast <2,*,2,true>: V=64, 4,096 B
        static_assert(o.ctas_per_cu_vgpr == 8 && o.ctas_per_cu_lds == 16 && o.ctas_per_cu_wave == 8 && o.ctas_per_cu == 8 && o.pct_occupancy == 100, "fast<2>");
    }
    {
        constexpr auto o = gfx1100_occupancy(73, 4096);   // legacy fast <215,*,2,true>: V=73
        static_assert(o.ctas_per_cu_vgpr == 6 && o.ctas_per_cu == 6, "fast<215>");
    }
    {
        constexpr auto o = gfx1100_occupancy(104, 12288);  // legacy warm <215,*,6,true> == fused <215,*,true>
        static_assert(o.ctas_per_cu_vgpr == 4 && o.ctas_per_cu_lds == 5 && o.ctas_per_cu == 4, "warm/fused<215>");
    }
    {
        constexpr auto o = gfx1100_occupancy(95, 12288);   // fused <2,*,true> (V=95): LDS-bound at 5
        static_assert(o.ctas_per_cu_vgpr == 5 && o.ctas_per_cu_lds == 5 && o.ctas_per_cu == 5 && o.pct_occupancy == 63, "fused<2>");
    }
    check(gfx1100_occupancy(1, 65537).ctas_per_cu == 0, "occupancy: > 64 KiB LDS -> 0 resident CTAs");
    check(gfx1100_occupancy(300, 0).ctas_per_cu_vgpr == 1, "occupancy: V=300 -> alloc 304 -> 3 waves/EU -> 6 waves/CU -> 1 CTA");
    check(gfx1100_occupancy(14, 3264, 32).ctas_per_cu == 19, "occupancy: legacy grouper V=14, 3,264 B, 32 thr -> LDS-bound 19 CTAs/CU");
    check(gfx1100_occupancy(14, 9540, 32).ctas_per_cu == 6, "occupancy: par-grouper V=14, 9,540 B, 32 thr -> LDS-bound 6 CTAs/CU");
}

// ------------------------------------------------------------------------------------------
// T7: settings registry
// ------------------------------------------------------------------------------------------
void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::set<std::string> seen;
    int dupes = 0, found = 0;
    for (const auto& s : reg) {
        if (!seen.insert(s.name).second) ++dupes;
        if (std::string(s.name) == "NEFON_B4_W100_FUSED_W2_LANES") {
            ++found;
            check(s.type == hf::settings::Type::Bool, "NEFON_B4_W100_FUSED_W2_LANES must be Bool");
            check(std::string(s.default_value) == "0", "NEFON_B4_W100_FUSED_W2_LANES must default to \"0\"");
        }
    }
    check(dupes == 0, "settings_registry must have 0 duplicate names");
    check(found == 1, "NEFON_B4_W100_FUSED_W2_LANES registered exactly once");
}

// ------------------------------------------------------------------------------------------
// T8: telemetry
// ------------------------------------------------------------------------------------------
void test_telemetry() {
    hf::nemochonk::w140b::w140b_w100_fused_w2_telemetry_reset();
    check(hf::nemochonk::w140b::w140b_w100_fused_w2_calls_snapshot() == 0 && hf::nemochonk::w140b::w140b_w100_fused_w2_launches_saved_snapshot() == 0 && hf::nemochonk::w140b::w140b_w100_fused_w2_fallbacks_snapshot() == 0, "telemetry: reset to 0");
    hf::nemochonk::w140b::w140b_w100_fused_w2_calls().fetch_add(1, std::memory_order_relaxed);
    hf::nemochonk::w140b::w140b_w100_fused_w2_launches_saved().fetch_add(1, std::memory_order_relaxed);
    hf::nemochonk::w140b::w140b_w100_fused_w2_fallbacks().fetch_add(1, std::memory_order_relaxed);
    check(hf::nemochonk::w140b::w140b_w100_fused_w2_calls_snapshot() == 1 && hf::nemochonk::w140b::w140b_w100_fused_w2_launches_saved_snapshot() == 1 && hf::nemochonk::w140b::w140b_w100_fused_w2_fallbacks_snapshot() == 1, "telemetry: atomics count");
    hf::nemochonk::w140b::w140b_w100_fused_w2_telemetry_reset();
}

} // namespace

int main() {
    std::mt19937_64 rng(2026140);
    test_planner();
    test_occupancy();
    test_settings_registry();
    test_telemetry();

    // sweep: router-style random plans, M=2..16 (M=1 never reaches w100_launch_b4_hybrid_moe: args.M < 2 -> false),
    // K in {2,4,8,10}, k_grid2 in {2,4,8,10}, uniform + Zipf (hot experts) mixing.
    int cases = 0, saw_empty_fast = 0, saw_empty_warm = 0, saw_full = 0, saw_hot = 0, saw_nothing = 0;
    for (int M = 2; M <= 16; ++M) {
        for (int K : {2, 4, 8, 10}) {
            for (int k_grid : {2, 4, 8, 10}) {
                for (int it = 0; it < 3; ++it) {
                    const std::vector<int32_t> ids = gen_router(M, K, kE, rng, (it & 1) ? 1.5 : 0.0);
                    int nc = 0, nu12 = 0, nh = 0;
                    run_case(ids, M, K, k_grid, rng, "case", nc, nu12, nh);
                    ++cases;
                    if (nu12 == 0 && nc > 0) ++saw_empty_fast;
                    if (nc > 0 && nu12 == nc) ++saw_empty_warm;
                    if (nu12 > 0 && nu12 < nc) ++saw_full;
                    if (nh > 0) ++saw_hot;
                    if (nc == 0 && nh == 0) ++saw_nothing;
                    if (it == 0) test_bit_identity(ids, M, K, k_grid, "bit-identity: d_partials identical (legacy vs fused schedule)");
                }
            }
        }
    }
    // adversarial: all-same expert (cnt = M): M=2 -> fast only, M=3..6 -> warm only (empty fast lane)
    for (int M = 2; M <= 6; ++M) {
        std::vector<int32_t> ids(static_cast<size_t>(M), 5);
        int nc = 0, nu12 = 0, nh = 0;
        run_case(ids, M, 1, 4, rng, "all-same", nc, nu12, nh);
        test_bit_identity(ids, M, 1, 4, "bit-identity: all-same expert");
        check(nc == 1 && nu12 == (M <= 2 ? 1 : 0), "all-same: one cold group, fast iff M<=2");
    }
    // adversarial: hot experts (cnt >= 7) + fast + warm in one plan
    {
        const int M = 12, K = 10;
        std::vector<int32_t> ids(static_cast<size_t>(M) * K, -1);
        for (int t = 0; t < M; ++t) ids[static_cast<size_t>(t) * K] = 7;              // expert 7: cnt 12 -> hot
        for (int t = 0; t < 6; ++t) ids[static_cast<size_t>(t) * K + 1] = 9;          // expert 9: cnt 6 -> warm
        for (int t = 0; t < 3; ++t) ids[static_cast<size_t>(t) * K + 2] = 11;         // expert 11: cnt 3 -> warm
        for (int t = 0; t < 2; ++t) ids[static_cast<size_t>(t) * K + 3] = 13;         // expert 13: cnt 2 -> fast
        for (int t = 0; t < M; ++t) ids[static_cast<size_t>(t) * K + 4] = 100 + t;    // cnt 1 each -> fast
        int nc = 0, nu12 = 0, nh = 0;
        run_case(ids, M, K, 4, rng, "hot+full", nc, nu12, nh);
        test_bit_identity(ids, M, K, 4, "bit-identity: hot + warm + fast plan");
        check(nh == 1 && nu12 == 13 && nc == 15, "hot+full: 1 hot, 13 fast (12 x cnt1 + cnt2), 2 warm");
    }
    // adversarial: no valid experts at all (all -1) -> zero arrivals -> zero-fill path
    {
        const int M = 4, K = 2;
        std::vector<int32_t> ids(static_cast<size_t>(M) * K, -1);
        int nc = 0, nu12 = 0, nh = 0;
        run_case(ids, M, K, 4, rng, "nothing", nc, nu12, nh);
        test_bit_identity(ids, M, K, 4, "bit-identity: all-invalid ids");
        check(nc == 0 && nh == 0, "nothing: empty plan");
    }
    std::printf("W140-B fused W2 CPU test: cases=%d checks=%d fails=%d (empty_fast=%d empty_warm=%d full=%d hot=%d nothing=%d)\n",
                cases, g_checks, g_fails, saw_empty_fast, saw_empty_warm, saw_full, saw_hot, saw_nothing);
    check(saw_empty_fast > 0 && saw_empty_warm > 0 && saw_full > 0 && saw_hot > 0, "coverage: all lane configurations exercised");
    return g_fails == 0 ? 0 : 1;
}
