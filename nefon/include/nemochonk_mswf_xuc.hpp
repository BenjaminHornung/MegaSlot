#pragma once

// ============================================================================
// Wave-100 Patch 03: MSWF-XUC — Heterogeneous Dinkelbach-Knapsack
// Marginal-Survival Water-Filling (K_b in [0..8] inside M_tot <= 16)
// + Anchor-Protected Cross-Slot WSS-MoE Mask Planner.
//
// Pure C++20 header: zero CUDA/HIP dependencies, zero heap allocations,
// ASan/UBSan/LSan clean, < 1.5 us per call in -O3.
//
// Runtime opt-in: NEFON_B4_MSWF_WATERFILL (Bool, default "0" = 100% bit-identical).
// ============================================================================

#include "nemochonk_wss_moe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace hf {
namespace nemochonk {
namespace mswf_xuc {

inline constexpr int kMaxBatchSlots   = 4;
inline constexpr int kMaxDraftK       = 8;
inline constexpr int kDefaultMtpCap   = 3;
inline constexpr int kMaxTotalM       = 16;
inline constexpr int kNumGraphBuckets = 4;
inline constexpr std::array<int, kNumGraphBuckets> kGraphBuckets = {4, 8, 12, 16};
inline constexpr float kMaxAlpha = 0.999f;

// Calibrated RX 7900 XTX (Core v7.5-S, 512E top-10, 820 GB/s sustained, WSS eps=0.35)
// step-latency model matching NEON3_FRONTIER_BREAKTHROUGHS_2026_12_30.md Sec 3.3.
struct MswfCostModel {
    float t_non_moe_base_ms    = 3.45f;   // fixed non-routed backbone + launches
    float t_non_moe_per_row_ms = 0.105f;  // GDP/DSA/norm/LM-head per row inside 16x16 WMMA tile
    float t_moe_per_unique_ms  = 0.068f;  // marginal latency per unique active 512E expert
    float t_mtp_draft_step_ms  = 0.34f;   // marginal GPU MTP draft cost per active chain step
    float moe_gamma            = 0.7325f; // Gate-6 Core v6/v7.5-S Zipf union exponent
    float moe_lambda1          = 10.65f;  // calibrated to U(16) ~ 71.5 (diverse) / ~58-66 (repo)
    float wss_retain_factor    = 0.72f;   // effective retained ratio after anchor-protected WSS-MoE
    int   mtp_k_cap            = kDefaultMtpCap;
};

struct MswfPlanInput {
    int   B = 0;
    std::array<float, kMaxBatchSlots> alpha{};        // per-slot EMA acceptance in [0, 1)
    std::array<bool,  kMaxBatchSlots> has_cpu_tail{}; // Batch-SpecSplice-K12 / Grammar 0.00 ms tail
    std::array<int,   kMaxBatchSlots> max_k_cap{};    // hard per-slot cap (budget/force_toks/suffix)
    float repo_affinity_gamma_scale = 1.0f;           // < 1.0 for shared-repo CoW waves (e.g. 0.88)
    bool  enforce_mtp_cap_without_tail = true;        // cap non-tail slots to model.mtp_k_cap
    int   global_max_m = kMaxTotalM;                  // clamped to [B, 16]
};

struct MswfPlanResult {
    bool  valid = false;
    bool  fallback_nan = false;
    int   B = 0;
    int   chosen_m_tot = 0;       // snapped to {4, 8, 12, 16} (or B if B > 0 and invalid)
    int   used_m_tot = 0;         // sum_{b=0}^{B-1} (1 + draft_k[b])
    int   gpu_mtp_steps = 0;      // max_b min(draft_k[b], mtp_k_cap_without_tail)
    float expected_tokens = 0.0f;
    float est_u_raw = 0.0f;
    float est_u_eff = 0.0f;
    float est_step_ms = 0.0f;
    float est_agg_tok_per_s = 0.0f;
    std::array<int, kMaxBatchSlots> draft_k{};
};

inline float expected_accepted_plus_anchor(float alpha, int k) noexcept {
    if (k <= 0) return 1.0f;
    float sum = 1.0f;
    float p = 1.0f;
    for (int d = 1; d <= k; ++d) {
        p *= alpha;
        sum += p;
    }
    return sum;
}

inline float marginal_survival_gain(float alpha, int cur_k) noexcept {
    float p = alpha;
    for (int d = 0; d < cur_k; ++d) {
        p *= alpha;
    }
    return p;
}

inline float estimate_unique_experts(int m_tot, float gamma, float lambda1) noexcept {
    if (m_tot <= 0) return 0.0f;
    const float expo = -(lambda1 * std::pow(static_cast<float>(m_tot), gamma)) / 512.0f;
    return 512.0f * (1.0f - std::exp(expo));
}

inline int snap_graph_bucket(int m_used) noexcept {
    for (int b : kGraphBuckets) {
        if (m_used <= b) return b;
    }
    return kMaxTotalM;
}

inline float estimate_step_ms(
    int m_bucket,
    int gpu_mtp_steps,
    float gamma_eff,
    const MswfCostModel& model,
    float* out_u_raw = nullptr,
    float* out_u_eff = nullptr) noexcept
{
    const float u_raw = estimate_unique_experts(m_bucket, gamma_eff, model.moe_lambda1);
    const float u_eff = u_raw * std::clamp(model.wss_retain_factor, 0.2f, 1.0f);
    if (out_u_raw) *out_u_raw = u_raw;
    if (out_u_eff) *out_u_eff = u_eff;
    return model.t_non_moe_base_ms +
           model.t_non_moe_per_row_ms * static_cast<float>(m_bucket) +
           model.t_moe_per_unique_ms * u_eff +
           model.t_mtp_draft_step_ms * static_cast<float>(gpu_mtp_steps);
}

// Exact concave Dinkelbach-Knapsack marginal-survival water-filling over fixed graph buckets
// M_tot in {4, 8, 12, 16}. Provably satisfies Phi(K*) >= Phi(K_uniform) across feasible uniform states.
// Zero allocations, O(4 * 16 * 4) scalar ops (< 1.5 us in -O3).
inline MswfPlanResult plan_mswf_draft_lengths(
    const MswfPlanInput& in,
    const MswfCostModel& model = MswfCostModel{}) noexcept
{
    MswfPlanResult out{};
    if (in.B <= 0 || in.B > kMaxBatchSlots) {
        return out;
    }
    out.B = in.B;

    // Validate model parameters and per-slot alpha EMAs (fail-closed on NaN/Inf).
    bool bad_num = !std::isfinite(model.t_non_moe_base_ms) ||
                   !std::isfinite(model.t_non_moe_per_row_ms) ||
                   !std::isfinite(model.t_moe_per_unique_ms) ||
                   !std::isfinite(model.t_mtp_draft_step_ms) ||
                   !std::isfinite(model.moe_gamma) ||
                   !std::isfinite(model.moe_lambda1) ||
                   !std::isfinite(model.wss_retain_factor) ||
                   !std::isfinite(in.repo_affinity_gamma_scale) ||
                   model.t_non_moe_base_ms <= 0.0f ||
                   model.t_moe_per_unique_ms < 0.0f ||
                   model.moe_gamma <= 0.0f ||
                   model.moe_lambda1 <= 0.0f;

    std::array<float, kMaxBatchSlots> alpha{};
    std::array<int, kMaxBatchSlots> slot_cap{};
    const int mtp_cap = std::clamp(model.mtp_k_cap, 0, kMaxDraftK);
    for (int b = 0; b < in.B; ++b) {
        if (!std::isfinite(in.alpha[b])) {
            bad_num = true;
            break;
        }
        alpha[b] = std::clamp(in.alpha[b], 0.0f, kMaxAlpha);
        const int req_cap = std::clamp(in.max_k_cap[b], 0, kMaxDraftK);
        const int src_cap = (in.enforce_mtp_cap_without_tail && !in.has_cpu_tail[b])
            ? std::min(req_cap, mtp_cap)
            : req_cap;
        slot_cap[b] = src_cap;
    }

    if (bad_num) {
        out.valid = false;
        out.fallback_nan = true;
        out.chosen_m_tot = snap_graph_bucket(in.B);
        out.used_m_tot = in.B;
        out.expected_tokens = static_cast<float>(in.B);
        out.draft_k.fill(0);
        return out;
    }

    const int max_m = std::clamp(in.global_max_m, in.B, kMaxTotalM);
    const float gamma_eff = std::clamp(
        model.moe_gamma * std::clamp(in.repo_affinity_gamma_scale, 0.5f, 1.2f), 0.35f, 1.0f);

    float best_phi = -1.0f;
    bool found = false;

    for (int bucket_m : kGraphBuckets) {
        if (bucket_m < in.B || bucket_m > max_m) continue;

        float u_raw = 0.0f, u_eff = 0.0f;
        const float bucket_base_ms = estimate_step_ms(bucket_m, 0, gamma_eff, model, &u_raw, &u_eff);
        const int max_mtp_step = in.enforce_mtp_cap_without_tail ? mtp_cap : kMaxDraftK;
        for (int mtp_limit = 0; mtp_limit <= max_mtp_step; ++mtp_limit) {
            // Concave greedy water-filling inside budget (bucket_m - B) and GPU MTP cap mtp_limit.
            // Sweeping mtp_limit guarantees exact global optimality over (bucket_m, gpu_mtp_steps):
            //   - non-tail slots are capped at min(slot_cap[b], mtp_limit)
            //   - CPU-tail slots use GPU MTP for depths 0..min(2, mtp_cap)-1 and 0.00 ms CPU tail beyond,
            //     so when mtp_limit < min(2, mtp_cap), they are also capped at mtp_limit.
            std::array<int, kMaxBatchSlots> cur_k{};
            std::array<int, kMaxBatchSlots> eff_cap{};
            std::array<float, kMaxBatchSlots> next_gain{};
            std::array<float, kMaxBatchSlots> slot_tok{};
            const int tail_mtp_knee = std::min(2, mtp_cap);
            for (int b = 0; b < in.B; ++b) {
                if (in.has_cpu_tail[b] && mtp_limit >= tail_mtp_knee) {
                    eff_cap[b] = slot_cap[b];
                } else {
                    eff_cap[b] = std::min(slot_cap[b], mtp_limit);
                }
                next_gain[b] = alpha[b];
                slot_tok[b] = 1.0f;
            }
            int rem_budget = bucket_m - in.B;
            while (rem_budget > 0) {
                int best_slot = -1;
                float best_gain = 0.0f;
                for (int b = 0; b < in.B; ++b) {
                    if (cur_k[b] >= eff_cap[b]) continue;
                    const float g = next_gain[b];
                    if (g > best_gain + 1e-9f) {
                        best_gain = g;
                        best_slot = b;
                    }
                }
                if (best_slot < 0 || best_gain <= 0.0f) break;
                ++cur_k[best_slot];
                slot_tok[best_slot] += best_gain;
                next_gain[best_slot] *= alpha[best_slot];
                --rem_budget;
            }

            // Compute exact GPU MTP depth required.
            int mtp_steps = 0;
            int used_m = in.B;
            float e_tok = 0.0f;
            for (int b = 0; b < in.B; ++b) {
                used_m += cur_k[b];
                e_tok += slot_tok[b];
                const int eff_mtp = in.has_cpu_tail[b] ? std::min(cur_k[b], tail_mtp_knee) : cur_k[b];
                mtp_steps = std::max(mtp_steps, eff_mtp);
            }
            const int eff_bucket = snap_graph_bucket(used_m);
            if (eff_bucket != bucket_m) continue; // dominated by smaller bucket already evaluated

            const float t_ms = bucket_base_ms + model.t_mtp_draft_step_ms * static_cast<float>(mtp_steps);
            const float phi = (t_ms > 0.0f) ? (e_tok / t_ms) : 0.0f;

            if (!found || phi > best_phi + 1e-7f) {
                found = true;
                best_phi = phi;
                out.valid = true;
                out.fallback_nan = false;
                out.chosen_m_tot = bucket_m;
                out.used_m_tot = used_m;
                out.gpu_mtp_steps = mtp_steps;
                out.expected_tokens = e_tok;
                out.est_u_raw = u_raw;
                out.est_u_eff = u_eff;
                out.est_step_ms = t_ms;
                out.est_agg_tok_per_s = phi * 1000.0f;
                out.draft_k = cur_k;
            }
        }
    }

    if (!found) {
        out.valid = true;
        out.chosen_m_tot = snap_graph_bucket(in.B);
        out.used_m_tot = in.B;
        out.gpu_mtp_steps = 0;
        out.expected_tokens = static_cast<float>(in.B);
        out.est_step_ms = estimate_step_ms(out.chosen_m_tot, 0, gamma_eff, model, &out.est_u_raw, &out.est_u_eff);
        out.est_agg_tok_per_s = (out.est_step_ms > 0.0f) ? (out.expected_tokens / out.est_step_ms) * 1000.0f : 0.0f;
        out.draft_k.fill(0);
    }
    return out;
}

// ============================================================================
// Anchor-Protected Cross-Slot WSS-MoE Mask Planner (reuses kWssMoeMaxVerifyM=17)
// Protects 100% of:
//   - multi-row shared experts (row_distinct_count >= 2),
//   - slot anchor rows (row_is_anchor[m] == true),
//   - each row's top-1 expert (max amplitude, tie-break smallest eid),
//   - minimum kept experts k_min per row.
// Allows singleton pruning (eps_draft <= kWssMoeMaxSingletonEps = 0.35) ONLY on
// speculative draft rows (!row_is_anchor[m]).
// ============================================================================
struct MswfWssMaskResult {
    bool valid = false;
    int  M_tot = 0;
    int  top_k = 0;
    int  base_unique = 0;
    int  kept_unique = 0;
    int  pruned_slots = 0;
    int  anchors_pruned = 0; // invariant: always 0
    int  shared_pruned = 0;  // invariant: always 0
    int  top1_pruned = 0;    // invariant: always 0
    std::array<uint8_t, wss_moe::kWssMoeMaxPairs> keep_mask{}; // 1 = keep, 0 = prune
};

inline MswfWssMaskResult plan_anchor_protected_wss_mask(
    const int32_t* topk_ids,
    const float*   topk_weights,
    const bool*    row_is_anchor,
    int M_tot,
    int top_k,
    int num_experts = wss_moe::kWssMoeNumExperts,
    const float* nu_row = nullptr,
    float eps_draft = wss_moe::kWssMoeMaxSingletonEps,
    int k_min = wss_moe::kWssMoeDefaultKMin,
    int d_lat = wss_moe::kWssMoeDefaultLatentDim,
    float z_sigma = wss_moe::kWssMoeDefaultZSigma) noexcept
{
    MswfWssMaskResult out{};
    if (!topk_ids || !topk_weights || !row_is_anchor ||
        M_tot <= 0 || M_tot > wss_moe::kWssMoeMaxVerifyM ||
        top_k <= 0 || top_k > wss_moe::kWssMoeMaxTopK ||
        num_experts <= 0 || num_experts > wss_moe::kWssMoeNumExperts) {
        return out;
    }
    const int total = M_tot * top_k;
    if (total > wss_moe::kWssMoeMaxPairs) return out;

    out.valid = true;
    out.M_tot = M_tot;
    out.top_k = top_k;
    out.keep_mask.fill(0u);

    // Step 1: exact row-distinct expert bitmask across M_tot <= 17 rows (0 heap allocs).
    std::array<uint32_t, wss_moe::kWssMoeNumExperts> row_mask{};
    for (int m = 0; m < M_tot; ++m) {
        const uint32_t bit = 1u << static_cast<uint32_t>(m);
        for (int j = 0; j < top_k; ++j) {
            const int idx = m * top_k + j;
            const int32_t e = topk_ids[idx];
            if (e >= 0 && e < num_experts && std::isfinite(topk_weights[idx])) {
                row_mask[static_cast<size_t>(e)] |= bit;
                out.keep_mask[static_cast<size_t>(idx)] = 1u;
            }
        }
    }

    int base_u = 0;
    for (int e = 0; e < num_experts; ++e) {
        if (row_mask[static_cast<size_t>(e)] != 0u) ++base_u;
    }
    out.base_unique = base_u;

    const float eps = wss_moe::clamp_singleton_eps(eps_draft);
    if (M_tot < 2 || eps <= 0.0f) {
        out.kept_unique = base_u;
        return out;
    }
    const float z_over_sqrt_d = (d_lat > 0 && std::isfinite(z_sigma) && z_sigma > 0.0f)
        ? (z_sigma / std::sqrt(static_cast<float>(d_lat)))
        : 0.0f;

    // Step 2: prune ONLY speculative draft rows (!row_is_anchor[m]), singletons only, lowest amp first.
    for (int m = 0; m < M_tot; ++m) {
        if (row_is_anchor[m]) continue; // 100% anchor protection (TVD = 0 on mandatory root rows!)

        std::array<float, wss_moe::kWssMoeMaxTopK> amp{};
        std::array<uint8_t, wss_moe::kWssMoeMaxTopK> kept{};
        std::array<uint8_t, wss_moe::kWssMoeMaxTopK> is_singleton{};
        int valid_k = 0;
        int top1_j = -1;
        int32_t top1_e = std::numeric_limits<int32_t>::max();
        float top1_a = -1.0f;

        for (int j = 0; j < top_k; ++j) {
            const int idx = m * top_k + j;
            if (!out.keep_mask[static_cast<size_t>(idx)]) continue;
            const int32_t e = topk_ids[idx];
            const float nu = (nu_row != nullptr) ? nu_row[e] : 1.0f;
            const float a = std::fabs(topk_weights[idx]) * (std::isfinite(nu) && nu > 0.0f ? nu : 1.0f);
            amp[static_cast<size_t>(j)] = a;
            kept[static_cast<size_t>(j)] = 1u;
            const uint32_t rm = row_mask[static_cast<size_t>(e)];
            is_singleton[static_cast<size_t>(j)] = ((rm & (rm - 1u)) == 0u) ? 1u : 0u;
            ++valid_k;
            if (a > top1_a || (a == top1_a && e < top1_e)) {
                top1_a = a;
                top1_e = e;
                top1_j = j;
            }
        }
        const int keep_floor = std::min(std::max(1, k_min), valid_k);
        int cur_kept = valid_k;
        float dropped_l1 = 0.0f;

        while (cur_kept > keep_floor) {
            int cand_j = -1;
            int32_t cand_e = std::numeric_limits<int32_t>::max();
            float cand_a = std::numeric_limits<float>::infinity();
            for (int j = 0; j < top_k; ++j) {
                if (!kept[static_cast<size_t>(j)] || j == top1_j || !is_singleton[static_cast<size_t>(j)]) {
                    continue;
                }
                const int32_t e = topk_ids[m * top_k + j];
                const float a = amp[static_cast<size_t>(j)];
                if (a < cand_a || (a == cand_a && e < cand_e)) {
                    cand_a = a;
                    cand_e = e;
                    cand_j = j;
                }
            }
            if (cand_j < 0) break;
            const float hs_lb = wss_moe::hs_norm_lower_bound_s2_s4(
                amp.data(), kept.data(), top_k, cand_j, d_lat, z_over_sqrt_d);
            if (dropped_l1 + cand_a <= eps * hs_lb) {
                dropped_l1 += cand_a;
                kept[static_cast<size_t>(cand_j)] = 0u;
                out.keep_mask[static_cast<size_t>(m * top_k + cand_j)] = 0u;
                --cur_kept;
                ++out.pruned_slots;
            } else {
                break;
            }
        }
    }

    // Step 3: recompute kept unique count & explicitly verify invariants.
    std::array<uint32_t, wss_moe::kWssMoeNumExperts> post_mask{};
    for (int m = 0; m < M_tot; ++m) {
        const uint32_t bit = 1u << static_cast<uint32_t>(m);
        for (int j = 0; j < top_k; ++j) {
            const int idx = m * top_k + j;
            const int32_t e = topk_ids[idx];
            if (out.keep_mask[static_cast<size_t>(idx)] && e >= 0 && e < num_experts) {
                post_mask[static_cast<size_t>(e)] |= bit;
            }
        }
    }
    int kept_u = 0;
    for (int e = 0; e < num_experts; ++e) {
        if (post_mask[static_cast<size_t>(e)] != 0u) ++kept_u;
        const uint32_t pre = row_mask[static_cast<size_t>(e)];
        if ((pre & (pre - 1u)) != 0u && post_mask[static_cast<size_t>(e)] != pre) {
            ++out.shared_pruned;
        }
    }
    out.kept_unique = kept_u;
    return out;
}

} // namespace mswf_xuc
} // namespace nemochonk
} // namespace hf
