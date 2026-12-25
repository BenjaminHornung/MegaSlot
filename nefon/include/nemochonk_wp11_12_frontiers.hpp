#pragma once

// ============================================================================
// Wave-32C Lane 2: WP#11 + WP#12 Production Frontier Helpers (Header-Only)
// ============================================================================
// Self-contained C++20 / hipcc-safe helpers under hf::nemochonk::frontiers:
//   1. WP#11 Track 1: select_dfly_litetree_budget() — exact branchless prefix
//      argmax (m = 1..cap) under sublinear MoE Coupon-Collector T_verify(M).
//   2. WP#11 Track 5.1: select_dynamic_moe_k() — REAP-norm-gated dynamic top-k.
//   3. WP#12 Track 3: R3SSteeringConfig & R3SCoordinateBandit — contraction-
//      preserving delta_r in [-4.0, +2.0] 3-band x 3-stream (9 scalars) steering,
//      plus host dola_apc_select_token() reference.
//   4. WP#12 Track 5: GdpDualStateWoodburyOverlay<MaxR=32> — non-destructive
//      S_eff = S_base + U * W^T (DK=128, DV=64, R x R Cholesky solve in FP64,
//      O(1) rollback(), 4.50 MiB @ R=8 across 32 layers x 24 heads).
//
// Invariants:
//   - Zero heap allocations in hot paths, zero CUDA/HIP launches, zero fork().
//   - Compiles cleanly under both g++ -std=c++20 -Wall -Wextra -Werror and hipcc.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace hf {
namespace nemochonk {
namespace frontiers {

// ============================================================================
// 1. WP#11 Track 1 — Optimal DFly2.1 + LiteTree Verification Budget
//    Exact branchless prefix argmax (m = 1..cap <= 20) avoiding premature
//    greedy stopping under sublinear MoE expert-union cost T_verify(M).
// ============================================================================
inline constexpr int kLiteTreeMaxBudget = 20;
inline constexpr float kDefaultDflyEceGuardEps = 0.0079f;
inline constexpr float kDefaultInfGramPenaltyMs = 0.03f;

// Calibrated Zipf(s=0.7) T_verify(M) table anchored to T_verify(8)=12.80 ms.
inline constexpr float kCoreV7VerifyMs[kLiteTreeMaxBudget] = {
     9.111f,  9.701f, 10.261f, 10.800f, 11.321f, 11.827f, 12.319f, 12.800f,
    13.270f, 13.730f, 14.181f, 14.622f, 15.056f, 15.483f, 15.903f, 16.316f,
    16.723f, 17.124f, 17.519f, 17.907f
};

struct SpecBudgetDecision {
    int nodes_m = 1;     // Optimal tree node count M in [1..cap] (incl. root bonus token)
    float exp_tps = 0.0f; // Predicted throughput (tok/s)
};

inline SpecBudgetDecision select_dfly_litetree_budget(
    const float* reach_desc,
    int c_max,
    float t_draft_ms,
    const float* t_verify_ms = kCoreV7VerifyMs,
    bool infgram_hit = false,
    float ece_guard_eps = kDefaultDflyEceGuardEps) noexcept
{
    if (!reach_desc || !t_verify_ms || c_max <= 0) {
        return {1, 0.0f};
    }
    const float penalty = infgram_hit ? kDefaultInfGramPenaltyMs : 0.0f;
    const int cap = (c_max < kLiteTreeMaxBudget) ? c_max : kLiteTreeMaxBudget;
    const float t0 = t_draft_ms + penalty + t_verify_ms[0];
    if (!(t0 > 0.0f) || !std::isfinite(t0)) {
        return {1, 0.0f};
    }
    float e_acc = 1.0f; // Root bonus token always emitted.
    float best_r = 1.0f / t0;
    int best_m = 1;
    for (int m = 2; m <= cap; ++m) {
        const float p_node = std::clamp(reach_desc[m - 1], 0.0f, 1.0f);
        const float adj = p_node - ece_guard_eps * (p_node > ece_guard_eps ? 1.0f : 0.0f);
        e_acc += adj * (adj > 0.0f ? 1.0f : 0.0f);
        const float denom = t_draft_ms + penalty + t_verify_ms[m - 1];
        const float r = (denom > 0.0f) ? (e_acc / denom) : -1.0f;
        const int take = static_cast<int>(r > best_r);
        best_r = take ? r : best_r;
        best_m = take ? m : best_m;
    }
    return {best_m, best_r * 1000.0f};
}

// ============================================================================
// 2. WP#11 Track 5.1 — REAP-Norm-Gated Dynamic MoE Top-K (K=10 -> K' in [k_min..10])
// ============================================================================
inline int select_dynamic_moe_k(
    const float topk_w_sorted[10],
    const float topk_norm_ce[10],
    float routed_scale = 3.16f,
    float max_err_budget = 0.32f,
    int k_min = 6) noexcept
{
    if (!topk_w_sorted || !topk_norm_ce) return 10;
    const int k_lo = std::clamp(k_min, 1, 10);
    float total_mass = 0.0f;
    for (int i = 0; i < 10; ++i) {
        total_mass += topk_w_sorted[i] * topk_norm_ce[i];
    }
    if (!(total_mass > 1e-12f) || !std::isfinite(total_mass)) return 10;
    float kept = 0.0f;
    for (int k = 0; k < 10; ++k) {
        kept += topk_w_sorted[k] * topk_norm_ce[k];
        if (k + 1 >= k_lo) {
            const float delta = 1.0f - (kept / total_mass);
            if (2.0f * routed_scale * delta <= max_err_budget) return k + 1;
        }
    }
    return 10;
}

// ============================================================================
// 3. WP#12 Track 3 — R3S Banded Coordinate Bandit & DoLa-APC Host Reference
//    9 scalars = 3 depth bands ([0..12], [13..26], [27..39]) x 3 streams (R_RES=3).
//    Contraction-preserving clamp: delta_ret in [-4.0, +2.0], delta_read in [-2.0, +2.0].
// ============================================================================
struct R3SSteeringConfig {
    static constexpr int kBands = 3;
    static constexpr int kStreams = 3;
    static constexpr int kDims = kBands * kStreams; // 9
    static constexpr float kReadMin = -2.0f;
    static constexpr float kReadMax = 2.0f;
    static constexpr float kRetMin = -4.0f;
    static constexpr float kRetMax = 2.0f; // Strict contraction-preserving ceiling!

    float delta_read[kDims]{};
    float delta_ret[kDims]{};

    void clamp_safe() noexcept {
        for (int i = 0; i < kDims; ++i) {
            delta_read[i] = std::isfinite(delta_read[i]) ? std::clamp(delta_read[i], kReadMin, kReadMax) : 0.0f;
            delta_ret[i] = std::isfinite(delta_ret[i]) ? std::clamp(delta_ret[i], kRetMin, kRetMax) : 0.0f;
        }
    }

    bool is_zero() const noexcept {
        for (int i = 0; i < kDims; ++i) {
            if (delta_read[i] != 0.0f || delta_ret[i] != 0.0f) return false;
        }
        return true;
    }

    static constexpr int band_for_block(int block_idx, int n_blocks = 40) noexcept {
        if (n_blocks <= 1) return 0;
        if (n_blocks == 40) {
            return (block_idx <= 12) ? 0 : ((block_idx <= 26) ? 1 : 2);
        }
        const int b = (block_idx * kBands) / n_blocks;
        return (b < 0) ? 0 : ((b >= kBands) ? (kBands - 1) : b);
    }

    // Exact bit-identical no-op when is_zero(); stages pristine + delta into out arrays.
    void apply_read_logits(int block_idx, const float* base_read, float* out_read, int n_blocks = 40) const noexcept {
        const int band = band_for_block(block_idx, n_blocks);
        for (int s = 0; s < kStreams; ++s) {
            const float d = delta_read[band * kStreams + s];
            out_read[s] = (d == 0.0f) ? base_read[s] : (base_read[s] + std::clamp(d, kReadMin, kReadMax));
        }
    }

    void apply_ret_logits(int block_idx, const float* base_ret, float* out_ret, int n_blocks = 40) const noexcept {
        const int band = band_for_block(block_idx, n_blocks);
        for (int s = 0; s < kStreams; ++s) {
            const float d = delta_ret[band * kStreams + s];
            out_ret[s] = (d == 0.0f) ? base_ret[s] : (base_ret[s] + std::clamp(d, kRetMin, kRetMax));
        }
    }

    static float retention_from_logit(float ret_logit, float max_forget = 0.1f) noexcept {
        const float sig_neg = 1.0f / (1.0f + std::exp(std::clamp(ret_logit, -40.0f, 40.0f)));
        return 1.0f - max_forget * sig_neg;
    }
};

struct R3SCoordinateBandit {
    R3SSteeringConfig best{};
    float best_score = -std::numeric_limits<float>::infinity();
    float step_size = 0.25f;
    float min_step = 0.03125f;
    int coord_idx = 0;
    int sign_phase = 0; // 0 = +step, 1 = -step
    bool improved_sweep = false;

    void reset(float init_step = 0.25f) noexcept {
        best = {};
        best_score = -std::numeric_limits<float>::infinity();
        step_size = init_step;
        coord_idx = 0;
        sign_phase = 0;
        improved_sweep = false;
    }

    R3SSteeringConfig next_candidate() const noexcept {
        R3SSteeringConfig cand = best;
        const float dir = (sign_phase == 0) ? step_size : -step_size;
        if (coord_idx < R3SSteeringConfig::kDims) {
            cand.delta_read[coord_idx] += dir;
        } else {
            cand.delta_ret[coord_idx - R3SSteeringConfig::kDims] += dir;
        }
        cand.clamp_safe();
        return cand;
    }

    void report(const R3SSteeringConfig& cand, float dev_score) noexcept {
        if (std::isfinite(dev_score) && dev_score > best_score) {
            best = cand;
            best.clamp_safe();
            best_score = dev_score;
            improved_sweep = true;
        }
        sign_phase ^= 1;
        if (sign_phase == 0) {
            coord_idx = (coord_idx + 1) % (2 * R3SSteeringConfig::kDims);
            if (coord_idx == 0) {
                if (!improved_sweep) {
                    step_size = std::max(min_step, step_size * 0.5f);
                }
                improved_sweep = false;
            }
        }
    }
};

// Host reference matching dola_apc_m654_kernel (lower index breaks ties, never picks outside V_head).
inline int dola_apc_select_token_host(
    const float* l_final,
    const float* l_early,
    int n_cands,
    float alpha = 0.25f,
    float beta = 0.10f) noexcept
{
    if (!l_final || !l_early || n_cands <= 0) return -1;
    float max_lf = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n_cands; ++i) {
        if (std::isfinite(l_final[i]) && l_final[i] > max_lf) max_lf = l_final[i];
    }
    if (!std::isfinite(max_lf)) return -1;
    const float thresh = max_lf + std::log(std::max(beta, 1e-6f));
    int best_i = -1;
    float best_sc = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n_cands; ++i) {
        if (l_final[i] < thresh) continue;
        const float sc = l_final[i] - alpha * l_early[i];
        if (sc > best_sc || (sc == best_sc && i < best_i)) {
            best_sc = sc;
            best_i = i;
        }
    }
    return best_i;
}

// ============================================================================
// 4. WP#12 Track 5 — Non-Destructive Dual-State GDP-H3 Woodbury Overlay
//    S_eff = S_base + U * W^T   (U: [DV=64, R], W: [DK=128, R], R <= 32)
//    Solves (K K^T + lambda * I_R) * X = V - K * S_base^T via R x R Cholesky
//    in FP64 (zero S_base mutation, instant O(1) rollback()).
//    Memory footprint across 32 layers x 24 heads:
//      R=8 -> 32 * 24 * 8 * (64 + 128) * 4 B = 4,718,592 B = 4.50 MiB exact!
// ============================================================================
template <int MaxR = 32>
struct GdpDualStateWoodburyOverlay {
    static_assert(MaxR >= 1 && MaxR <= 32, "MaxR must be in [1, 32]");
    static constexpr int kDK = 128;
    static constexpr int kDV = 64;

    int rank = 0;           // 0 == disabled (exact S_base readout)
    float U[kDV * MaxR]{};  // [DV, MaxR] row-major
    float W[kDK * MaxR]{};  // [MaxR, DK] row-major (stores K_in[r, :])

    static constexpr size_t overlay_bytes_for_model(
        int active_rank, int n_layers = 32, int n_v_heads = 24) noexcept
    {
        return static_cast<size_t>(n_layers) * static_cast<size_t>(n_v_heads) *
               static_cast<size_t>(active_rank) * static_cast<size_t>(kDK + kDV) * sizeof(float);
    }

    void rollback() noexcept { rank = 0; }
    void rollback_o1() noexcept { rank = 0; }

    // Non-destructive Cholesky Woodbury fit: S_base is strictly const / NEVER modified.
    bool fit_woodbury(
        const float* S_base, // [DV, DK] row-major
        const float* K_in,   // [R, DK] row-major
        const float* V_in,   // [R, DV] row-major
        int R,
        float ridge_lambda = 1e-6f) noexcept
    {
        if (!S_base || !K_in || !V_in || R <= 0 || R > MaxR || ridge_lambda < 0.0f || !std::isfinite(ridge_lambda)) {
            return false;
        }
        double G[MaxR][MaxR]{};
        double E[MaxR][kDV]{};
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c <= r; ++c) {
                double dot = 0.0;
                for (int j = 0; j < kDK; ++j) {
                    dot += static_cast<double>(K_in[r * kDK + j]) * static_cast<double>(K_in[c * kDK + j]);
                }
                G[r][c] = dot + ((r == c) ? static_cast<double>(ridge_lambda) : 0.0);
                G[c][r] = G[r][c];
            }
            for (int i = 0; i < kDV; ++i) {
                double pred = 0.0;
                for (int j = 0; j < kDK; ++j) {
                    pred += static_cast<double>(S_base[i * kDK + j]) * static_cast<double>(K_in[r * kDK + j]);
                }
                E[r][i] = static_cast<double>(V_in[r * kDV + i]) - pred;
            }
        }

        // Exact R x R Cholesky factorization: G = L * L^T (fail closed if not SPD).
        double L[MaxR][MaxR]{};
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c <= r; ++c) {
                double sum = G[r][c];
                for (int k = 0; k < c; ++k) {
                    sum -= L[r][k] * L[c][k];
                }
                if (r == c) {
                    if (!(sum > 1e-12) || !std::isfinite(sum)) return false;
                    L[r][c] = std::sqrt(sum);
                } else {
                    L[r][c] = sum / L[c][c];
                }
            }
        }

        // Forward substitution: L * Y = E; then backward substitution: L^T * X = Y.
        double Y[MaxR][kDV]{};
        for (int r = 0; r < R; ++r) {
            const double inv_diag = 1.0 / L[r][r];
            for (int i = 0; i < kDV; ++i) {
                double s = E[r][i];
                for (int k = 0; k < r; ++k) s -= L[r][k] * Y[k][i];
                Y[r][i] = s * inv_diag;
            }
        }
        double X[MaxR][kDV]{};
        for (int r = R - 1; r >= 0; --r) {
            const double inv_diag = 1.0 / L[r][r];
            for (int i = 0; i < kDV; ++i) {
                double s = Y[r][i];
                for (int k = r + 1; k < R; ++k) s -= L[k][r] * X[k][i];
                X[r][i] = s * inv_diag;
            }
        }

        // Commit only after factorization succeeds (exception/failure leaves prior state untouched).
        for (int r = 0; r < R; ++r) {
            std::memcpy(&W[r * kDK], &K_in[r * kDK], kDK * sizeof(float));
            for (int i = 0; i < kDV; ++i) {
                U[i * MaxR + r] = static_cast<float>(X[r][i]);
            }
        }
        rank = R;
        return true;
    }

    // Exact readout: out = S_base * q + U * (W^T * q) (2*R*(DK+DV) FLOPs, zero S_base writes!).
    void readout(const float* S_base, const float* q, float* out) const noexcept {
        float alpha[MaxR]{};
        for (int r = 0; r < rank; ++r) {
            float dot = 0.0f;
            for (int j = 0; j < kDK; ++j) dot += W[r * kDK + j] * q[j];
            alpha[r] = dot;
        }
        for (int i = 0; i < kDV; ++i) {
            float acc = 0.0f;
            for (int j = 0; j < kDK; ++j) acc += S_base[i * kDK + j] * q[j];
            for (int r = 0; r < rank; ++r) acc += U[i * MaxR + r] * alpha[r];
            out[i] = acc;
        }
    }
};

}  // namespace frontiers
}  // namespace nemochonk
}  // namespace hf
