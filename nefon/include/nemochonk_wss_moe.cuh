#pragma once

// ============================================================================
// W87-T1: WSS-MoE Header-Only CUDA/HIP Device Helpers
//
// Zero mutable __device__ globals, zero host syncs, zero hipMemcpy,
// zero dynamic local-array indexing (0 VGPR spills, 0 B scratch).
// ============================================================================

#include <cuda_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace wss_moe {

#ifndef HF_NEMOCHONK_WSS_MOE_MAX_SINGLETON_EPS_DEFINED
#define HF_NEMOCHONK_WSS_MOE_MAX_SINGLETON_EPS_DEFINED
inline constexpr float kWssMoeMaxSingletonEps = 0.35f;
#endif

__device__ __forceinline__ float wss_apply_phi(
    const half* __restrict__ wss_phi_row,
    int32_t eid,
    float w,
    int num_experts) noexcept
{
    if (wss_phi_row != nullptr && eid >= 0 && eid < num_experts) {
        return w * __half2float(wss_phi_row[eid]);
    }
    return w;
}

// Warp-cooperative (32 lanes) in-place Batch-Aware Singleton-Only L1/Tangent-Sphere
// pruner over LDS arrays s_ids[max_pairs] and s_w[max_pairs].
// Exact device mirror of hf::nemochonk::wss_moe::singleton_prune_batch_cpu():
//   - Only runs when M >= 2 && eps > 0.
//   - Row-distinct multiplicity via uint32_t bitmask (exact for M <= 17).
//   - Shared multi-row experts (popc(rmask) >= 2) are NEVER pruned (Theorem T19).
//   - Top-1 expert of every row (max amplitude, tie-break min eid) is NEVER pruned.
//   - Per-row floor k_kept >= min(k_min, valid_k).
//   - Surviving weights untouched (scale-exact under RMSNorm(768), T18).
//   - Pruned entries written as s_ids[p] = -1, s_w[p] = 0.0f.
// Requires __syncthreads() or warp sync by caller before/after as appropriate;
// uses only warp-local __syncwarp() so Warp 0 can invoke it safely inside a
// 4-warp CTA while Warps 1..3 wait at the CTA barrier.
__device__ __forceinline__ void wss_moe_singleton_prune_lds_w32(
    int32_t* s_ids,
    float* s_w,
    float* s_amp,
    uint8_t* s_flags, // bit0 = is_singleton, bit1 = kept
    const half* __restrict__ nu_row,
    int M,
    int num_experts,
    int top_k,
    int k_min,
    int d_lat,
    float z_sigma,
    float eps,
    int lane) noexcept
{
    if (M < 2 || M > 17 || num_experts <= 0 || top_k <= 0 || top_k > 16 || eps <= 0.0f) {
        return;
    }
    const float eff_eps = fminf(eps, kWssMoeMaxSingletonEps);
    const int total_pairs = M * top_k;
    const int clamped_k_min = (k_min < 1) ? 1 : k_min;
    const float z_over_sqrt_d =
        (d_lat > 0 && z_sigma > 0.0f) ? (z_sigma / sqrtf(static_cast<float>(d_lat))) : 0.0f;

    // Step 1: parallel row-distinct multiplicity & precision-weighted amplitude a_p = |w_p| * nu_e.
    for (int p = lane; p < total_pairs; p += 32) {
        const int32_t e = s_ids[p];
        if (e < 0 || e >= num_experts) {
            s_flags[p] = 0u;
            s_amp[p] = 0.0f;
            continue;
        }
        uint32_t rmask = 0u;
        for (int qm = 0; qm < M; ++qm) {
            const int qbase = qm * top_k;
            for (int qk = 0; qk < top_k; ++qk) {
                if (s_ids[qbase + qk] == e) {
                    rmask |= (1u << qm);
                }
            }
        }
        const uint8_t is_sing = (rmask != 0u && (rmask & (rmask - 1u)) == 0u) ? 1u : 0u;
        const float nu = (nu_row != nullptr) ? __half2float(nu_row[e]) : 1.0f;
        s_amp[p] = fabsf(s_w[p]) * nu;
        s_flags[p] = static_cast<uint8_t>(2u | is_sing); // kept=1, is_singleton=is_sing
    }
    __syncwarp();

    // Step 2: 1 lane per row (M <= 17 < 32), zero dynamic register arrays (0 spills!).
    if (lane < M) {
        const int base = lane * top_k;
        int valid_k = 0;
        int top1_k = -1;
        float top1_a = -1.0f;
        int32_t top1_e = num_experts;
        float s2_all = 0.0f;

        for (int k = 0; k < top_k; ++k) {
            const int p = base + k;
            const int32_t e = s_ids[p];
            if (e < 0 || e >= num_experts) continue;
            const float a = s_amp[p];
            ++valid_k;
            s2_all = fmaf(a, a, s2_all);
            if (a > top1_a || (a == top1_a && e < top1_e)) {
                top1_a = a;
                top1_e = e;
                top1_k = k;
            }
        }

        if (valid_k > 1 && s2_all > 0.0f) {
            const int eff_k_min = (clamped_k_min < valid_k) ? clamped_k_min : valid_k;
            int kept_cnt = valid_k;
            float dropped_sum = 0.0f;

            for (int step = 0; step < top_k; ++step) {
                if (kept_cnt <= eff_k_min) break;
                int best_k = -1;
                float best_a = FLT_MAX;
                int32_t best_e = num_experts;

                for (int k = 0; k < top_k; ++k) {
                    const int p = base + k;
                    const uint8_t fl = s_flags[p];
                    if ((fl & 3u) != 3u || k == top1_k) continue; // must be kept && singleton && !top1
                    const float a = s_amp[p];
                    const int32_t e = s_ids[p];
                    if (a < best_a || (a == best_a && e < best_e)) {
                        best_a = a;
                        best_e = e;
                        best_k = k;
                    }
                }
                if (best_k < 0) break;

                // Exact recomputation over <= 16 kept elements avoids FP32 cancellation drift.
                float s2 = 0.0f;
                float s4 = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    if (k == best_k) continue;
                    const int p = base + k;
                    if ((s_flags[p] & 2u) == 0u) continue;
                    const float a = s_amp[p];
                    const float a2 = a * a;
                    s2 += a2;
                    s4 = fmaf(a2, a2, s4);
                }
                float hs_lb = 0.0f;
                if (d_lat <= 0 || z_over_sqrt_d <= 0.0f) {
                    hs_lb = sqrtf(fmaxf(0.0f, s2));
                } else {
                    const float var_term = fmaxf(0.0f, s2 * s2 - s4);
                    hs_lb = sqrtf(fmaxf(0.0f, s2 - z_over_sqrt_d * sqrtf(var_term)));
                }
                const float new_drop = dropped_sum + best_a;
                if (new_drop <= eff_eps * hs_lb) {
                    s_flags[base + best_k] = static_cast<uint8_t>(s_flags[base + best_k] & ~2u);
                    dropped_sum = new_drop;
                    --kept_cnt;
                } else {
                    break;
                }
            }

            for (int k = 0; k < top_k; ++k) {
                const int p = base + k;
                const int32_t e = s_ids[p];
                if (e >= 0 && e < num_experts && (s_flags[p] & 2u) == 0u) {
                    s_ids[p] = -1;
                    s_w[p] = 0.0f;
                }
            }
        }
    }
    __syncwarp();
}

} // namespace wss_moe
} // namespace nemochonk
} // namespace hf
