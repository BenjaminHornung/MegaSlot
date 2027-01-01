#pragma once

// Wave-100 Patch 03 (W100-P1): B=4 M_tot=8..16 Two-Bucket Hybrid MoE
// (Bucket A: 1 <= cnt <= 6 VALU 2n pipe + split dynamic LDS;
//  Bucket B: 7 <= cnt <= 16 IU8 V_WMMA <= 4 KiB LDS, 0 splits, 0 VOPD, 0 spills).
//
// Pure header: zero heavy device includes so both nemochonk_moe_pool.cu and CPU tests include it cleanly.
// Strictly gated behind NEFON_B4_HYBRID_MOE_W100 (default "0" = 100% bit-identical f90c8858).

#ifndef W100_B4_HYBRID_MOE_CPU_ONLY
#include "nemochonk_moe_pool.cuh"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hf {
namespace nemochonk {
namespace w100_moe {

inline constexpr int    kW100GrpMaxPairs   = 272;      // matches EXL3_GRP_MAX_PAIRS
inline constexpr size_t kW100GrpPlanBytes  = 16384ULL; // matches EXL3_GRP_PLAN_BYTES
#ifndef W100_B4_HYBRID_MOE_CPU_ONLY
static_assert(kW100GrpMaxPairs == EXL3_GRP_MAX_PAIRS, "kW100GrpMaxPairs must match EXL3_GRP_MAX_PAIRS");
static_assert(kW100GrpPlanBytes == EXL3_GRP_PLAN_BYTES, "kW100GrpPlanBytes must match EXL3_GRP_PLAN_BYTES");
#endif
inline constexpr int kW100ColdMaxM     = 6;   // Bucket A: 1 <= cnt <= 6 (96.4% of experts @ M_tot=16)
inline constexpr int kW100HotMinM      = 7;   // Bucket B: 7 <= cnt <= 16 (IU8 V_WMMA, 0 splits)
inline constexpr int kW100HotMaxM      = 16;  // single RDNA3 16x16x16 WMMA M-tile
inline constexpr int kW100ColdFastMaxM = 2;   // Bucket A fast lane (4 KiB dynamic LDS -> 16w/S)
inline constexpr int kW100MaxHotGroups = 64;  // >= ceil(272/7) + max M=17 overflow = 54 <= 64

static_assert(kW100ColdMaxM + 1 == kW100HotMinM, "Bucket A and Bucket B must partition [1..16] cleanly");
static_assert(kW100MaxHotGroups * kW100HotMinM >= kW100GrpMaxPairs,
              "kW100MaxHotGroups must hold all possible hot groups without overflow");

// Compact two-bucket plan fitting entirely inside the existing 16,384 B EXL3_GRP_PLAN_BYTES prefix
// (0 B extra VRAM, zero modification to Exl3GroupPlanDev or legacy =0 path).
struct alignas(256) W100TwoBucketPlanDev {
    int32_t num_cold;
    int32_t num_hot;
    int32_t num_cold_u12; // count of cold entries with cnt in {1, 2} at cold_idx[0 .. num_cold_u12-1]
    int32_t pad0;
    int32_t cold_e[kW100GrpMaxPairs];
    int32_t cold_cnt[kW100GrpMaxPairs];
    int32_t cold_pairs[kW100GrpMaxPairs][kW100ColdMaxM];
    int32_t hot_e[kW100MaxHotGroups];
    int32_t hot_cnt[kW100MaxHotGroups];
    int32_t hot_pairs[kW100MaxHotGroups][kW100HotMaxM];
    int32_t cold_idx[kW100GrpMaxPairs];
};

static_assert(sizeof(W100TwoBucketPlanDev) <= kW100GrpPlanBytes,
              "W100TwoBucketPlanDev must fit inside EXL3_GRP_PLAN_BYTES (16 KiB)");
static_assert((offsetof(W100TwoBucketPlanDev, cold_e) & 15u) == 0u, "cold_e 16B aligned");
static_assert((offsetof(W100TwoBucketPlanDev, cold_cnt) & 15u) == 0u, "cold_cnt 16B aligned");
static_assert((offsetof(W100TwoBucketPlanDev, cold_pairs) & 15u) == 0u, "cold_pairs 16B aligned");
static_assert((offsetof(W100TwoBucketPlanDev, hot_e) & 15u) == 0u, "hot_e 16B aligned");
static_assert((offsetof(W100TwoBucketPlanDev, hot_cnt) & 15u) == 0u, "hot_cnt 16B aligned");
static_assert((offsetof(W100TwoBucketPlanDev, hot_pairs) & 15u) == 0u, "hot_pairs 16B aligned");
static_assert((offsetof(W100TwoBucketPlanDev, cold_idx) & 15u) == 0u, "cold_idx 16B aligned");

// Exact CPU mirror of the two-bucket partitioner (used by offline parity & invariant tests).
inline void build_two_bucket_plan_cpu(
    const int32_t* topk_ids,
    int total_pairs,
    int E,
    W100TwoBucketPlanDev& plan) noexcept
{
    std::memset(&plan, 0, sizeof(plan));
    if (!topk_ids || total_pairs <= 0 || E <= 0) return;
    const int safe_pairs = std::min(total_pairs, kW100GrpMaxPairs);

    int32_t raw_e[kW100GrpMaxPairs] = {};
    int32_t raw_cnt[kW100GrpMaxPairs] = {};
    int32_t raw_pairs[kW100GrpMaxPairs][kW100HotMaxM] = {};
    int num_u = 0;

    for (int p = 0; p < safe_pairs; ++p) {
        const int32_t e = topk_ids[p];
        if (e < 0 || e >= E) continue;
        int found = -1;
        for (int u = 0; u < num_u; ++u) {
            if (raw_e[u] == e && raw_cnt[u] < kW100HotMaxM) {
                found = u;
                break;
            }
        }
        if (found >= 0) {
            raw_pairs[found][raw_cnt[found]++] = p;
        } else if (num_u < kW100GrpMaxPairs) {
            raw_e[num_u] = e;
            raw_cnt[num_u] = 1;
            raw_pairs[num_u][0] = p;
            ++num_u;
        }
    }

    int n_cold = 0;
    int n_hot = 0;
    int n_u12 = 0;
    for (int u = 0; u < num_u; ++u) {
        const int c = raw_cnt[u];
        if (c >= kW100HotMinM) {
            if (n_hot >= kW100MaxHotGroups) continue;
            plan.hot_e[n_hot] = raw_e[u];
            plan.hot_cnt[n_hot] = c;
            for (int j = 0; j < c; ++j) plan.hot_pairs[n_hot][j] = raw_pairs[u][j];
            ++n_hot;
        } else {
            plan.cold_e[n_cold] = raw_e[u];
            plan.cold_cnt[n_cold] = c;
            for (int j = 0; j < c; ++j) plan.cold_pairs[n_cold][j] = raw_pairs[u][j];
            ++n_cold;
        }
    }
    // Bucket A order: cnt in {1, 2} first (4 KiB LDS lane), then cnt in {6, 5, 4, 3} descending (LPT).
    int ci = 0;
    for (int u = 0; u < n_cold; ++u) {
        if (plan.cold_cnt[u] <= kW100ColdFastMaxM) {
            plan.cold_idx[ci++] = u;
        }
    }
    n_u12 = ci;
    for (int target = kW100ColdMaxM; target > kW100ColdFastMaxM; --target) {
        for (int u = 0; u < n_cold; ++u) {
            if (plan.cold_cnt[u] == target) {
                plan.cold_idx[ci++] = u;
            }
        }
    }
    plan.num_cold = n_cold;
    plan.num_hot = n_hot;
    plan.num_cold_u12 = n_u12;
}

// ============================================================================
// Wave-130B: pure host-side helpers (C++20, zero GPU deps; unit-tested on CPU).
// ============================================================================

// (1) Provably-dead launch elimination for the W100 two-bucket pipeline.
//   Hot bucket (Bucket B, 7 <= cnt <= 16): an expert needs cnt >= kW100HotMinM rows but
//   cnt <= M_tot, so for M_tot <= kW100ColdMaxM (6) the hot W1/W2 IU8-WMMA kernels hit
//   `if (num_hot <= 0) return;` before touching a single byte.
//   Warm lane (Bucket A cnt 3..6): needs cnt >= kW100ColdFastMaxM + 1 (3), so for M_tot <= 2
//   num_cold == num_cold_u12 -> `my_n <= 0` early return (slice_mode == 1 never zeroes y).
struct W130BDeadBucketPlan {
    bool skip_hot_w1w2;
    bool skip_warm_w2;
};

[[nodiscard]] constexpr W130BDeadBucketPlan resolve_w130b_dead_buckets(int M, bool flag_on) noexcept {
    if (!flag_on || M < 2) return {false, false};
    return {M <= kW100ColdMaxM, M <= kW100ColdFastMaxM};
}

// (2) Parallel grouper direct-indexed expert->group table bound (4 KiB LDS at 1024).
inline constexpr int kW130BMaxDirectE = 1024;

// (2b) Grouper claim encoding: unseen lanes atomicMax(kW130bClaimBase + (31 - lane)) on the expert
//      word so (i) the LOWEST lane (largest 31 - lane) is the unique creator, and (ii) a claim code can
//      never collide with a published group index u in [0, 272) nor with the -1 "unseen" sentinel.
inline constexpr int32_t kW130bClaimBase = int32_t{0x40000000};
[[nodiscard]] constexpr int32_t w130b_claim_code(int lane) noexcept {
    return kW130bClaimBase + (31 - lane);
}
[[nodiscard]] constexpr bool w130b_parallel_grouper_supported(int E) noexcept {
    return E > 0 && E <= kW130BMaxDirectE;
}

// (3) Exact CPU mirror of w100_group_twobucket_and_prerot_pargroup_kernel block 0
//     (round-wise 32-lane atomicMax claim + creator ballot + lane-match rank). Emits the
//     byte-identical W100TwoBucketPlanDev as build_two_bucket_plan_cpu / the legacy serial
//     9-bank ballot grouper (first-seen group order, p-ascending pair lists).
inline void build_two_bucket_plan_parallel_cpu(
    const int32_t* topk_ids,
    int total_pairs,
    int E,
    W100TwoBucketPlanDev& plan) noexcept
{
    std::memset(&plan, 0, sizeof(plan));
    if (!topk_ids || total_pairs <= 0 || E <= 0 || E > kW130BMaxDirectE) return;
    const int safe_pairs = std::min(total_pairs, kW100GrpMaxPairs);

    int32_t s_ids[kW100GrpMaxPairs] = {};
    int32_t s_p_dst[kW100GrpMaxPairs] = {};
    int32_t s_u_map[kW100GrpMaxPairs] = {};
    int32_t s_e[kW100GrpMaxPairs] = {};
    int32_t s_cnt[kW100GrpMaxPairs] = {};
    int32_t s_claim[kW130BMaxDirectE];
    for (int i = 0; i < E; ++i) s_claim[i] = -1;
    for (int i = 0; i < safe_pairs; ++i) s_p_dst[i] = -1;

    for (int i = 0; i < safe_pairs; ++i) s_ids[i] = topk_ids[i];

    int s_num_u = 0;
    // Rounds of 32 pairs: p = base + lane (lane order == p order).
    for (int base = 0; base < safe_pairs; base += 32) {
        int u_lane[32];
        int cnt_lane[32];
        bool ok_lane[32];
        bool unseen_lane[32];
        // Phase A: load + claim. All same-e lanes observe the identical table word (one wavefront load),
        // so every unseen lane participates in atomicMax(31 - lane); the LOWEST lane wins deterministically.
        for (int lane = 0; lane < 32; ++lane) {
            const int p = base + lane;
            const bool valid = p < safe_pairs;
            const int32_t e = valid ? s_ids[p] : -1;
            const bool ok = valid && (e >= 0) && (e < E);
            ok_lane[lane] = ok;
            // "unseen" is evaluated by all lanes on the pre-claim word (-1): emulate the single wavefront load.
            const bool unseen = ok && (s_claim[e] < 0);
            unseen_lane[lane] = unseen;
        }
        for (int lane = 0; lane < 32; ++lane) {
            if (!unseen_lane[lane]) continue;
            const int p = base + lane;
            s_claim[s_ids[p]] = std::max(s_claim[s_ids[p]], w130b_claim_code(lane));   // atomicMax (claim code, never a published u)
        }
        // Phase B: exactly one creator per new expert (lowest unseen lane); publish group indices.
        int creator_cnt = 0;
        for (int lane = 0; lane < 32; ++lane) {
            const int p = base + lane;
            const int32_t e = (p < safe_pairs) ? s_ids[p] : -1;
            const bool creator = unseen_lane[lane] && (s_claim[e] == w130b_claim_code(lane));
            if (creator) {
                const int u = s_num_u + creator_cnt;   // popc(ballot(creators) & lower)
                ++creator_cnt;
                s_e[u] = e;
                s_cnt[u] = 0;
                s_claim[e] = u;                          // publish group index
            }
        }
        s_num_u += creator_cnt;
        // Phase C: lane-match rank among ok lanes sharing u (32-iteration __shfl_sync lane match on device).
        for (int lane = 0; lane < 32; ++lane) {
            const int p = base + lane;
            const int32_t e = (p < safe_pairs) ? s_ids[p] : -1;
            u_lane[lane] = ok_lane[lane] ? s_claim[e] : -1;
            cnt_lane[lane] = (u_lane[lane] >= 0) ? s_cnt[u_lane[lane]] : 0;   // single-instruction snapshot
        }
        for (int lane = 0; lane < 32; ++lane) {
            if (!ok_lane[lane]) continue;
            const int u = u_lane[lane];
            uint32_t mm = 0u;
            for (int l = 0; l < 32; ++l) {
                if (ok_lane[l] && u_lane[l] == u) mm |= (1u << l);
            }
            const uint32_t lower = (1u << lane) - 1u;
            const int rank = __builtin_popcount(static_cast<unsigned>(mm & lower));
            const int p = base + lane;
            s_p_dst[p] = (u << 8) | (cnt_lane[lane] + rank);
            if (rank == 0) s_cnt[u] = cnt_lane[lane] + __builtin_popcount(static_cast<unsigned>(mm));
        }
    }
    const int num_u = s_num_u;

    // Hot/cold split in u order (== legacy assign_bank over register banks).
    int n_cold = 0, n_hot = 0;
    for (int u = 0; u < num_u; ++u) {
        const int32_t my_e = s_e[u];
        const int32_t my_c = s_cnt[u];
        const bool is_hot = my_c >= kW100HotMinM;
        if (is_hot) {
            if (n_hot < kW100MaxHotGroups) {
                plan.hot_e[n_hot] = my_e;
                plan.hot_cnt[n_hot] = my_c;
                s_u_map[u] = 0x10000 | n_hot;
            } else {
                s_u_map[u] = -1;
            }
            ++n_hot;
        } else {
            plan.cold_e[n_cold] = my_e;
            plan.cold_cnt[n_cold] = my_c;
            s_u_map[u] = n_cold;
            ++n_cold;
        }
    }
    // Pair scatter (p ascending; s_p_dst < 0 -> invalid expert id, never read).
    for (int p = 0; p < safe_pairs; ++p) {
        const int32_t pd = s_p_dst[p];
        if (pd < 0) continue;
        const int raw_u = pd >> 8;
        const int pos = pd & 0xFF;
        const int32_t um = s_u_map[raw_u];
        if (um < 0) continue;
        const int dst = um & 0xFFFF;
        if (um & 0x10000) { if (dst < kW100MaxHotGroups && pos < kW100HotMaxM) plan.hot_pairs[dst][pos] = p; }
        else              { if (dst < kW100GrpMaxPairs && pos < kW100ColdMaxM) plan.cold_pairs[dst][pos] = p; }
    }
    // cold_idx: cnt in {1,2} first (u order), then {6,5,4,3} descending.
    int n_idx = 0;
    int n_u12 = 0;
    for (int u = 0; u < n_cold; ++u) {
        if (plan.cold_cnt[u] <= kW100ColdFastMaxM) plan.cold_idx[n_idx++] = u;
    }
    n_u12 = n_idx;
    for (int tc = kW100ColdMaxM; tc > kW100ColdFastMaxM; --tc) {
        for (int u = 0; u < n_cold; ++u) {
            if (plan.cold_cnt[u] == tc) plan.cold_idx[n_idx++] = u;
        }
    }
    plan.num_cold = n_cold;
    plan.num_hot = std::min(n_hot, kW100MaxHotGroups);
    plan.num_cold_u12 = n_u12;
}

#ifndef W100_B4_HYBRID_MOE_CPU_ONLY
struct W100HybridMoeArgs {
    const float* d_x_f32 = nullptr;
    float* d_y_out_f32 = nullptr;
    const int32_t* d_topk_ids = nullptr;
    const float* d_topk_weights = nullptr;
    const Exl3MoeExpertDev* d_experts = nullptr;
    W100TwoBucketPlanDev* d_plan = nullptr;
    float* d_partials = nullptr;
    half* d_a1_rot = nullptr;
    uint32_t* d_done_counters = nullptr;
    int L = 0;
    int FF = 0;
    int M = 0;
    int K = 0;
    int E = 0;
    int k_grid2 = 0;
    int w1_mode = 0;
    int w2_mode = 0;
    int persist_target_ctas = 192;
    float clamp_scale = 16.0f;
    bool add_to_y = false;
    bool use_nt = true;
    cudaStream_t compute_stream = nullptr;
};

// Launches the full W100-P1 two-bucket M=2..16 MoE pipeline (group+prerot -> Bucket A W1 ->
// Bucket B W1 IU8-WMMA -> Bucket A W2 split-LDS -> Bucket B W2 IU8-WMMA + fused last-CTA reduce).
// Returns false if unsupported (caller falls back cleanly to legacy path).
bool w100_launch_b4_hybrid_moe(const W100HybridMoeArgs& args);
#endif

} // namespace w100_moe
} // namespace nemochonk
} // namespace hf
