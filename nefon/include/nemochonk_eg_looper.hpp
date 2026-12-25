#pragma once

// ============================================================================
// W29-6: EG-Looper -- Entropy-Gated Ghost Looper v2 (blocks[16..23])
//        Controller with Scale-Invariant Halting & Frozen GDP-H3 Write Mask
//
// Exact contract shared with Core v7 512E-QAD + Modell's Helium-Lean-57:
//   - Adapter: ghost_looper_v2.safetensors (24.75 KiB, 12,294 BF16 params)
//     looping the contiguous 8-block span blocks[16..23] (8 / 40 = 20% trunk
//     per extra pass: 6 GDP-H3 blocks {16,18,19,20,21,23} + 2 DSA blocks
//     {17,22}).
//   - Unconditional looping to S=4 (3 extra passes) costs +60% trunk latency.
//     EG-Looper gates recurrence ONLY on the top ~8-10% hardest tokens using
//     two zero-matmul signals already in GPU registers:
//       1. 512E MoE Router Entropy (top-k, default k=10), normalized by log(k)
//            H_router(t) = -sum_{i=1..k} p_i log(p_i) / log(k)   in [0, 1]
//       2. GDP-H3 Prediction Residual (Surprise)
//            r_gdp(t) = ||v_t - S_{t-1} k_t||_2 / (||v_t||_2 + eps)
//     Resulting decode overhead at S=4:
//       (0.08..0.10) * 60% = +4.8% to +6.0% (10x-12.5x cheaper than always-loop).
//   - Helium-Lean-57 Halt Bug Fix (Scale-Invariant Convergence):
//     Never compare raw ||h_p - h_{p-1}||_2 < halt_eps (fails catastrophically
//     at ||h||_2 ~= 116.4 vs halt_eps = 0.001, causing 100% S=4 saturation).
//     Always use overflow-safe scale-invariant relative error:
//       rel_err = ||h_p - h_{p-1}||_2 / (||h_p||_2 + eps) < halt_eps_rel
//     plus a hard max_passes cap (default 3, supported 1..4).
//   - Critical Hybrid Invariant (Frozen GDP-H3 Write Mask):
//     gdp_write_mask == false (0) on ALL intermediate recurrence passes
//     (pass < final_pass) and true (1) ONLY on the final committed pass, so
//     the 32 GDP-H3 states NEVER double-write during latent thinking.
//
// Header-only C++20, zero heap allocation on hot path, hipcc-safe
// (__host__ __device__ math helpers + host adaptive controller).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define EG_LOOPER_HD __host__ __device__
#else
#define EG_LOOPER_HD
#endif

namespace hf {
namespace nemochonk {
namespace eg_looper {

// ----------------------------------------------------------------------------
// Core v7 / Ghost Looper v2 Architecture Constants
// ----------------------------------------------------------------------------
inline constexpr int kLoopStartBlock = 16;
inline constexpr int kLoopEndBlock = 24;   // exclusive: blocks[16..23]
inline constexpr int kLoopBlockCount = kLoopEndBlock - kLoopStartBlock;  // 8
inline constexpr int kNumModelBlocks = 40;
inline constexpr int kLoopGdpBlockCount = 6;  // {16, 18, 19, 20, 21, 23}
inline constexpr int kLoopDsaBlockCount = 2;  // {17, 22}
inline constexpr int kDefaultTopKExperts = 10;
inline constexpr int kDefaultMaxPasses = 3;
inline constexpr int kHardMaxPasses = 4;

inline constexpr float kPassOverheadFraction =
    static_cast<float>(kLoopBlockCount) / static_cast<float>(kNumModelBlocks);  // 0.20f
inline constexpr float kUnconditionalS4Overhead =
    static_cast<float>(kHardMaxPasses - 1) * kPassOverheadFraction;  // 0.60f

inline constexpr float kDefaultTargetLoopRate = 0.09f;  // top 9% (range 0.08..0.12)
inline constexpr float kDefaultEntropyWeight = 0.5f;
inline constexpr float kDefaultSurpriseScale = 1.0f;
inline constexpr float kDefaultHaltEpsRel = 0.02f;
inline constexpr float kDefaultEps = 1e-6f;
inline constexpr float kDefaultEmaAlpha = 0.20f;
inline constexpr size_t kWindowCapacity = 512;
inline constexpr uint32_t kDefaultWarmupTokens = 64;
inline constexpr uint32_t kDefaultUpdateInterval = 16;

// ----------------------------------------------------------------------------
// Portable __host__ __device__ scalar helpers (no host-only libstdc++ traps)
// ----------------------------------------------------------------------------
namespace detail {

EG_LOOPER_HD inline float eg_quiet_nan() noexcept {
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_nanf("");
#else
    return std::numeric_limits<float>::quiet_NaN();
#endif
}

EG_LOOPER_HD inline bool eg_isfinite(float x) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_isfinite(x);
#else
    return std::isfinite(x);
#endif
}

EG_LOOPER_HD inline float eg_fabsf(float x) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_fabsf(x);
#else
    return std::fabs(x);
#endif
}

EG_LOOPER_HD inline float eg_sqrtf(float x) noexcept {
    return ::sqrtf(x);
}

EG_LOOPER_HD inline float eg_logf(float x) noexcept {
    return ::logf(x);
}

EG_LOOPER_HD inline float eg_fmaxf(float a, float b) noexcept {
    return (a > b) ? a : b;
}

EG_LOOPER_HD inline float eg_clampf(float x, float lo, float hi) noexcept {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

}  // namespace detail

// ----------------------------------------------------------------------------
// Topology helpers for Core v7 blocks[16..23]
// ----------------------------------------------------------------------------
EG_LOOPER_HD inline constexpr bool is_loop_block(int block_idx) noexcept {
    return block_idx >= kLoopStartBlock && block_idx < kLoopEndBlock;
}

EG_LOOPER_HD inline constexpr bool is_loop_dsa_block(int block_idx) noexcept {
    return block_idx == 17 || block_idx == 22;
}

EG_LOOPER_HD inline constexpr bool is_loop_gdp_block(int block_idx) noexcept {
    return is_loop_block(block_idx) && !is_loop_dsa_block(block_idx);
}

// ----------------------------------------------------------------------------
// Zero-Matmul Signal #1: Normalized 512E Top-K Router Entropy
//
//   H_router(t) = -sum_{i=1..k} p_i * log(p_i) / log(k)   in [0, 1]
//
// Accepts either pre-normalized probabilities or non-negative unnormalized
// top-k router weights (re-normalizes internally). Returns NaN on any invalid
// input (null, k <= 0, negative/NaN/Inf weight, zero total weight).
// ----------------------------------------------------------------------------
EG_LOOPER_HD inline float compute_router_entropy_norm(const float* topk_weights,
                                                      int k) noexcept {
    if (topk_weights == nullptr || k <= 0) {
        return detail::eg_quiet_nan();
    }
    if (k == 1) {
        const float w0 = topk_weights[0];
        if (!detail::eg_isfinite(w0) || w0 < 0.0f) {
            return detail::eg_quiet_nan();
        }
        return 0.0f;
    }

    float max_w = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float w = topk_weights[i];
        if (!detail::eg_isfinite(w) || w < 0.0f) {
            return detail::eg_quiet_nan();
        }
        if (w > max_w) {
            max_w = w;
        }
    }
    if (max_w <= 0.0f) {
        return detail::eg_quiet_nan();
    }

    // Scale by max_w to avoid overflow/underflow when weights are very large or
    // very small (e.g. 1e20 or 1e-20).
    float sum_scaled = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum_scaled += topk_weights[i] / max_w;
    }
    if (!detail::eg_isfinite(sum_scaled) || sum_scaled <= 0.0f) {
        return detail::eg_quiet_nan();
    }

    const float inv_sum = 1.0f / sum_scaled;
    float entropy = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float p = (topk_weights[i] / max_w) * inv_sum;
        if (p > 0.0f) {
            entropy -= p * detail::eg_logf(p);
        }
    }
    if (!detail::eg_isfinite(entropy)) {
        return detail::eg_quiet_nan();
    }

    const float log_k = detail::eg_logf(static_cast<float>(k));
    if (!detail::eg_isfinite(log_k) || log_k <= 0.0f) {
        return detail::eg_quiet_nan();
    }
    return detail::eg_clampf(entropy / log_k, 0.0f, 1.0f);
}

// ----------------------------------------------------------------------------
// Zero-Matmul Signal #2: GDP-H3 Prediction Residual (Surprise)
//
//   r_gdp(t) = ||v_t - S_{t-1} k_t||_2 / (||v_t||_2 + eps)
//
// Returns NaN on any non-finite or negative norm / non-positive eps.
// ----------------------------------------------------------------------------
EG_LOOPER_HD inline float compute_gdp_surprise(float resid_l2, float v_l2,
                                               float eps = kDefaultEps) noexcept {
    if (!detail::eg_isfinite(resid_l2) || !detail::eg_isfinite(v_l2) ||
        !detail::eg_isfinite(eps)) {
        return detail::eg_quiet_nan();
    }
    if (resid_l2 < 0.0f || v_l2 < 0.0f || eps <= 0.0f) {
        return detail::eg_quiet_nan();
    }
    const float denom = v_l2 + eps;
    if (!detail::eg_isfinite(denom) || denom <= 0.0f) {
        return detail::eg_quiet_nan();
    }
    const float r = resid_l2 / denom;
    return detail::eg_isfinite(r) ? r : detail::eg_quiet_nan();
}

// Monotonic bounded compression mapping r_gdp in [0, inf) -> [0, 1).
EG_LOOPER_HD inline float normalize_gdp_surprise(
    float surprise, float scale = kDefaultSurpriseScale) noexcept {
    if (!detail::eg_isfinite(surprise) || !detail::eg_isfinite(scale) ||
        surprise < 0.0f || scale <= 0.0f) {
        return detail::eg_quiet_nan();
    }
    const float denom = surprise + scale;
    if (!detail::eg_isfinite(denom) || denom <= 0.0f) {
        return detail::eg_quiet_nan();
    }
    return detail::eg_clampf(surprise / denom, 0.0f, 1.0f);
}

// ----------------------------------------------------------------------------
// Helium-Lean-57 Fix: Scale-Invariant Relative Convergence Error
//
//   rel_err = ||h_curr - h_prev||_2 / (||h_curr||_2 + eps)
//
// Overflow/underflow-safe max-abs-scaled two-pass reduction. Immune to the
// raw-L2 norm trap (e.g. ||h||_2 == 116.4 vs raw halt_eps == 0.001).
// Returns NaN on null, dim <= 0, eps <= 0, or any NaN/Inf element.
// ----------------------------------------------------------------------------
EG_LOOPER_HD inline float compute_scale_invariant_halt_err(
    const float* h_prev, const float* h_curr, int dim,
    float eps = kDefaultEps) noexcept {
    if (h_prev == nullptr || h_curr == nullptr || dim <= 0 ||
        !detail::eg_isfinite(eps) || eps <= 0.0f) {
        return detail::eg_quiet_nan();
    }

    float max_abs = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float a = h_prev[i];
        const float b = h_curr[i];
        if (!detail::eg_isfinite(a) || !detail::eg_isfinite(b)) {
            return detail::eg_quiet_nan();
        }
        max_abs = detail::eg_fmaxf(
            max_abs, detail::eg_fmaxf(detail::eg_fabsf(a), detail::eg_fabsf(b)));
    }
    if (max_abs == 0.0f) {
        return 0.0f;
    }

    const float inv_scale = 1.0f / max_abs;
    float sum_diff_sq = 0.0f;
    float sum_curr_sq = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float sp = h_prev[i] * inv_scale;
        const float sc = h_curr[i] * inv_scale;
        const float d = sc - sp;
        sum_diff_sq += d * d;
        sum_curr_sq += sc * sc;
    }
    if (!detail::eg_isfinite(sum_diff_sq) || !detail::eg_isfinite(sum_curr_sq)) {
        return detail::eg_quiet_nan();
    }

    const float diff_norm_scaled = detail::eg_sqrtf(sum_diff_sq);
    const float curr_norm_scaled = detail::eg_sqrtf(sum_curr_sq);
    const float eps_scaled = eps * inv_scale;
    const float denom_scaled = curr_norm_scaled + eps_scaled;
    if (!detail::eg_isfinite(denom_scaled) || denom_scaled <= 0.0f) {
        return detail::eg_quiet_nan();
    }
    const float rel = diff_norm_scaled / denom_scaled;
    return detail::eg_isfinite(rel) ? rel : detail::eg_quiet_nan();
}

// ----------------------------------------------------------------------------
// Pass Decision & Token Plan Types
// ----------------------------------------------------------------------------
enum class EgLoopPassStatus : uint8_t {
    Pass1Base = 0,         // Fast path (1 pass): run once & commit GDP-H3
    LoopContinue = 1,      // Intermediate ponder pass: GDP-H3 write FROZEN (0)
    LoopCommitFinal = 2,   // Reached final/max pass: commit GDP-H3 (1) & halt
    LoopCommitHalted = 3,  // Converged via scale-invariant halt: commit (1)
    FailClosedGuard = 4,   // NaN/Inf/invalid input: fail-closed halt & commit
};

// Required per-pass decision contract.
// Invariant: for any completed token across passes 0..final_pass,
//   - gdp_write_mask == false (0) for all intermediate passes (pass < final_pass)
//   - gdp_write_mask == true  (1) ONLY on the final committed pass
//   - run_pass == false for any pass > final_pass
struct EgLoopPassDecision {
    bool run_pass = false;
    bool gdp_write_mask = false;
    bool should_halt = true;
    float rel_err = 0.0f;
    int pass_index = 0;
    bool fail_closed = false;
    EgLoopPassStatus status = EgLoopPassStatus::FailClosedGuard;
};

// Pure __host__ __device__ pre-pass planner for a known final pass count
// (1-indexed total_passes in [1, kHardMaxPasses]).
// Guarantees exactly one gdp_write_mask == true at pass_idx == total_passes - 1.
EG_LOOPER_HD inline EgLoopPassDecision plan_pass(int pass_idx,
                                                 int total_passes) noexcept {
    EgLoopPassDecision d{};
    d.pass_index = pass_idx;
    d.rel_err = detail::eg_quiet_nan();

    if (pass_idx < 0 || total_passes < 1 || total_passes > kHardMaxPasses) {
        d.run_pass = false;
        d.gdp_write_mask = false;
        d.should_halt = true;
        d.fail_closed = true;
        d.status = EgLoopPassStatus::FailClosedGuard;
        return d;
    }

    const int final_idx = total_passes - 1;
    if (pass_idx > final_idx) {
        d.run_pass = false;
        d.gdp_write_mask = false;
        d.should_halt = true;
        d.fail_closed = false;
        d.status = EgLoopPassStatus::LoopCommitFinal;
        return d;
    }

    d.run_pass = true;
    d.fail_closed = false;
    if (pass_idx < final_idx) {
        d.gdp_write_mask = false;
        d.should_halt = false;
        d.status = EgLoopPassStatus::LoopContinue;
    } else {
        d.gdp_write_mask = true;
        d.should_halt = true;
        d.status = (total_passes == 1) ? EgLoopPassStatus::Pass1Base
                                       : EgLoopPassStatus::LoopCommitFinal;
    }
    return d;
}

// Fill out_plan[0..max_passes-1] with the exact frozen-GDP pass schedule for
// total_passes (1-indexed, clamped to [1, max_passes]). Returns false if
// out_plan == nullptr or max_passes is outside [1, kHardMaxPasses].
EG_LOOPER_HD inline bool build_pass_plan(int total_passes, int max_passes,
                                         EgLoopPassDecision* out_plan) noexcept {
    if (out_plan == nullptr || max_passes < 1 || max_passes > kHardMaxPasses) {
        return false;
    }
    int eff_total = total_passes;
    if (eff_total < 1) {
        eff_total = 1;
    }
    if (eff_total > max_passes) {
        eff_total = max_passes;
    }
    for (int p = 0; p < max_passes; ++p) {
        out_plan[p] = plan_pass(p, eff_total);
    }
    return true;
}

// Pure __host__ __device__ dynamic step evaluator given precomputed rel_err.
// - pass_idx == 0 with max_passes == 1 -> Pass1Base (write_mask=1, halt=1).
// - pass_idx == 0 with max_passes >  1 -> LoopContinue (write_mask=0, halt=0).
// - pass_idx >= 1:
//     * Non-finite or negative rel_err -> FailClosedGuard (write_mask=1, halt=1).
//     * rel_err < halt_eps_rel         -> LoopCommitHalted (write_mask=1, halt=1).
//     * pass_idx == max_passes - 1     -> LoopCommitFinal (write_mask=1, halt=1).
//     * Otherwise                      -> LoopContinue (write_mask=0, halt=0).
//
// Integration note: when executing on GPU with read-only intermediate passes,
// run pass_idx < max_passes - 1 against frozen GDP-H3 state (write=0); if this
// evaluator returns should_halt == true with gdp_write_mask == true, perform
// the single canonical GDP-H3 write commit for this pass and stop looping.
EG_LOOPER_HD inline EgLoopPassDecision evaluate_pass_err(
    int pass_idx, int max_passes, float rel_err,
    float halt_eps_rel = kDefaultHaltEpsRel) noexcept {
    EgLoopPassDecision d{};
    d.pass_index = pass_idx;
    d.rel_err = rel_err;

    if (pass_idx < 0 || max_passes < 1 || max_passes > kHardMaxPasses ||
        pass_idx >= max_passes || !detail::eg_isfinite(halt_eps_rel) ||
        halt_eps_rel <= 0.0f) {
        d.run_pass = false;
        d.gdp_write_mask = false;
        d.should_halt = true;
        d.fail_closed = true;
        d.status = EgLoopPassStatus::FailClosedGuard;
        return d;
    }

    if (pass_idx == 0) {
        d.run_pass = true;
        d.fail_closed = false;
        d.rel_err = detail::eg_quiet_nan();
        if (max_passes == 1) {
            d.gdp_write_mask = true;
            d.should_halt = true;
            d.status = EgLoopPassStatus::Pass1Base;
        } else {
            d.gdp_write_mask = false;
            d.should_halt = false;
            d.status = EgLoopPassStatus::LoopContinue;
        }
        return d;
    }

    // Fail-closed on NaN/Inf/negative relative error: halt & commit once.
    if (!detail::eg_isfinite(rel_err) || rel_err < 0.0f) {
        d.run_pass = true;
        d.gdp_write_mask = true;
        d.should_halt = true;
        d.fail_closed = true;
        d.status = EgLoopPassStatus::FailClosedGuard;
        return d;
    }

    d.run_pass = true;
    d.fail_closed = false;
    if (rel_err < halt_eps_rel) {
        d.gdp_write_mask = true;
        d.should_halt = true;
        d.status = EgLoopPassStatus::LoopCommitHalted;
    } else if (pass_idx == max_passes - 1) {
        d.gdp_write_mask = true;
        d.should_halt = true;
        d.status = EgLoopPassStatus::LoopCommitFinal;
    } else {
        d.gdp_write_mask = false;
        d.should_halt = false;
        d.status = EgLoopPassStatus::LoopContinue;
    }
    return d;
}

// Convenience __host__ __device__ overload computing scale-invariant rel_err
// directly from hidden-state vectors (h_prev, h_curr).
EG_LOOPER_HD inline EgLoopPassDecision evaluate_pass(
    int pass_idx, int max_passes, const float* h_prev, const float* h_curr,
    int dim, float halt_eps_rel = kDefaultHaltEpsRel,
    float eps = kDefaultEps) noexcept {
    if (pass_idx == 0) {
        return evaluate_pass_err(0, max_passes, detail::eg_quiet_nan(),
                                 halt_eps_rel);
    }
    const float rel_err =
        compute_scale_invariant_halt_err(h_prev, h_curr, dim, eps);
    return evaluate_pass_err(pass_idx, max_passes, rel_err, halt_eps_rel);
}

// ----------------------------------------------------------------------------
// Host Controller Configuration, Token Decision & Telemetry
// ----------------------------------------------------------------------------
struct EgLooperConfig {
    // Target fraction of tokens triggering extra Ghost Looper v2 passes
    // (0.08..0.12 typical; 0.08..0.10 at S=4 yields +4.8..+6.0% overhead).
    float target_loop_rate = kDefaultTargetLoopRate;
    // Composite hardness weight on normalized router entropy; (1 - w) on GDP surprise.
    float entropy_weight = kDefaultEntropyWeight;
    // Scale constant for bounded surprise compression r / (r + scale).
    float surprise_scale = kDefaultSurpriseScale;
    // Scale-invariant halt threshold: ||h_p - h_{p-1}||_2 / (||h_p||_2 + eps).
    float halt_eps_rel = kDefaultHaltEpsRel;
    // Numerical stability epsilon for surprise & relative halt denominators.
    float eps = kDefaultEps;
    // Maximum total passes per triggered token (1..4; default 3).
    int max_passes = kDefaultMaxPasses;
    // EMA smoothing factor applied to empirical quantile threshold updates.
    float ema_alpha = kDefaultEmaAlpha;
    // Number of valid tokens collected before enabling recurrence.
    uint32_t warmup_tokens = kDefaultWarmupTokens;
    // Refresh empirical quantile every N valid tokens after warmup.
    uint32_t update_interval = kDefaultUpdateInterval;
    // Rolling quantile window size (clamped to [1, kWindowCapacity]).
    uint32_t window_size = static_cast<uint32_t>(kWindowCapacity);
    // Relative trunk latency cost per extra pass (blocks[16..23] = 8/40 = 0.20).
    float pass_overhead_fraction = kPassOverheadFraction;
};

struct EgLoopTokenDecision {
    bool trigger_loop = false;
    int planned_passes = 1;
    float router_entropy_norm = 0.0f;
    float gdp_surprise = 0.0f;
    float gdp_surprise_norm = 0.0f;
    float composite_score = 0.0f;
    float threshold = 0.0f;
    bool warmup_active = false;
    bool fail_closed = false;
    EgLoopPassDecision initial_pass{};
};

struct EgLooperTelemetry {
    uint64_t total_tokens = 0;
    uint64_t warmup_tokens = 0;
    uint64_t evaluated_tokens = 0;  // post-warmup, non-fail-closed
    uint64_t triggered_tokens = 0;
    uint64_t fail_closed_tokens = 0;
    uint64_t completed_tokens = 0;
    uint64_t early_halted_tokens = 0;
    uint64_t max_pass_tokens = 0;
    uint64_t total_passes_executed = 0;
    uint64_t extra_passes_executed = 0;
    uint64_t gdp_write_commits = 0;
    uint64_t gdp_intermediate_frozen_passes = 0;
    float current_threshold = 0.0f;
    float pass_overhead_fraction = kPassOverheadFraction;

    float trigger_rate() const noexcept {
        if (evaluated_tokens == 0) {
            return 0.0f;
        }
        return static_cast<float>(triggered_tokens) /
               static_cast<float>(evaluated_tokens);
    }

    float overall_trigger_rate() const noexcept {
        if (total_tokens == 0) {
            return 0.0f;
        }
        return static_cast<float>(triggered_tokens) /
               static_cast<float>(total_tokens);
    }

    float mean_passes_per_token() const noexcept {
        if (completed_tokens == 0) {
            return 0.0f;
        }
        return static_cast<float>(total_passes_executed) /
               static_cast<float>(completed_tokens);
    }

    float estimated_overhead_fraction() const noexcept {
        if (completed_tokens == 0) {
            return 0.0f;
        }
        const float mean_extra = static_cast<float>(extra_passes_executed) /
                                 static_cast<float>(completed_tokens);
        return mean_extra * pass_overhead_fraction;
    }

    float overhead_vs_unconditional_s4() const noexcept {
        if (kUnconditionalS4Overhead <= 0.0f) {
            return 0.0f;
        }
        return estimated_overhead_fraction() / kUnconditionalS4Overhead;
    }

    // Exact GDP-H3 hybrid invariant: every completed token commits ONCE.
    bool gdp_write_invariant_ok() const noexcept {
        return gdp_write_commits == completed_tokens;
    }
};

// ----------------------------------------------------------------------------
// EgLooperController: Adaptive Quantile/EMA Gate + Halt/Write-Mask Guard
// Zero heap allocation; fixed 512-float rolling ring buffer (~2 KiB).
// ----------------------------------------------------------------------------
class EgLooperController {
public:
    explicit EgLooperController(
        const EgLooperConfig& cfg = EgLooperConfig{}) noexcept
        : cfg_(sanitize_config(cfg)) {
        reset();
    }

    static EgLooperConfig sanitize_config(EgLooperConfig cfg) noexcept {
        if (!detail::eg_isfinite(cfg.target_loop_rate)) {
            cfg.target_loop_rate = kDefaultTargetLoopRate;
        }
        cfg.target_loop_rate =
            detail::eg_clampf(cfg.target_loop_rate, 0.0f, 1.0f);

        if (!detail::eg_isfinite(cfg.entropy_weight)) {
            cfg.entropy_weight = kDefaultEntropyWeight;
        }
        cfg.entropy_weight = detail::eg_clampf(cfg.entropy_weight, 0.0f, 1.0f);

        if (!detail::eg_isfinite(cfg.surprise_scale) ||
            cfg.surprise_scale <= 0.0f) {
            cfg.surprise_scale = kDefaultSurpriseScale;
        }

        if (!detail::eg_isfinite(cfg.halt_eps_rel) || cfg.halt_eps_rel <= 0.0f) {
            cfg.halt_eps_rel = kDefaultHaltEpsRel;
        }
        cfg.halt_eps_rel = detail::eg_clampf(cfg.halt_eps_rel, 1e-7f, 1.0f);

        if (!detail::eg_isfinite(cfg.eps) || cfg.eps <= 0.0f) {
            cfg.eps = kDefaultEps;
        }
        cfg.eps = detail::eg_clampf(cfg.eps, 1e-12f, 1e-1f);

        if (cfg.max_passes < 1) {
            cfg.max_passes = 1;
        }
        if (cfg.max_passes > kHardMaxPasses) {
            cfg.max_passes = kHardMaxPasses;
        }

        if (!detail::eg_isfinite(cfg.ema_alpha) || cfg.ema_alpha <= 0.0f) {
            cfg.ema_alpha = kDefaultEmaAlpha;
        }
        cfg.ema_alpha = detail::eg_clampf(cfg.ema_alpha, 1e-4f, 1.0f);

        if (cfg.window_size < 1) {
            cfg.window_size = 1;
        }
        if (cfg.window_size > static_cast<uint32_t>(kWindowCapacity)) {
            cfg.window_size = static_cast<uint32_t>(kWindowCapacity);
        }

        if (cfg.warmup_tokens < 1) {
            cfg.warmup_tokens = 1;
        }
        if (cfg.warmup_tokens > cfg.window_size) {
            cfg.warmup_tokens = cfg.window_size;
        }

        if (cfg.update_interval < 1) {
            cfg.update_interval = 1;
        }

        if (!detail::eg_isfinite(cfg.pass_overhead_fraction) ||
            cfg.pass_overhead_fraction < 0.0f) {
            cfg.pass_overhead_fraction = kPassOverheadFraction;
        }
        return cfg;
    }

    void reset() noexcept {
        window_.fill(0.0f);
        scratch_.fill(0.0f);
        window_count_ = 0;
        window_head_ = 0;
        valid_samples_ = 0;
        since_update_ = 0;
        threshold_initialized_ = false;
        threshold_ = 1.0f;  // fail-safe until warmup finishes
        telemetry_ = EgLooperTelemetry{};
        telemetry_.current_threshold = threshold_;
        telemetry_.pass_overhead_fraction = cfg_.pass_overhead_fraction;
    }

    void reconfigure(const EgLooperConfig& cfg) noexcept {
        cfg_ = sanitize_config(cfg);
        reset();
    }

    const EgLooperConfig& config() const noexcept { return cfg_; }
    float current_threshold() const noexcept { return threshold_; }
    bool threshold_ready() const noexcept { return threshold_initialized_; }
    const EgLooperTelemetry& telemetry() const noexcept { return telemetry_; }

    // Decide whether to trigger Ghost Looper v2 recurrence for the current
    // token from precomputed zero-matmul signals.
    // Fail-closed: any NaN/Inf/out-of-domain input bypasses looping without
    // poisoning the adaptive threshold window.
    EgLoopTokenDecision decide_token(float router_entropy_norm,
                                     float gdp_surprise) noexcept {
        EgLoopTokenDecision out{};
        out.router_entropy_norm = router_entropy_norm;
        out.gdp_surprise = gdp_surprise;
        out.gdp_surprise_norm = detail::eg_quiet_nan();
        out.composite_score = detail::eg_quiet_nan();
        out.threshold = threshold_;
        ++telemetry_.total_tokens;

        const bool entropy_ok = detail::eg_isfinite(router_entropy_norm) &&
                                router_entropy_norm >= 0.0f &&
                                router_entropy_norm <= 1.0f + 1e-5f;
        const bool surprise_ok =
            detail::eg_isfinite(gdp_surprise) && gdp_surprise >= 0.0f;
        if (!entropy_ok || !surprise_ok) {
            out.fail_closed = true;
            out.trigger_loop = false;
            out.planned_passes = 1;
            out.initial_pass = make_fail_closed_pass0();
            ++telemetry_.fail_closed_tokens;
            telemetry_.current_threshold = threshold_;
            return out;
        }

        const float h_clamped =
            detail::eg_clampf(router_entropy_norm, 0.0f, 1.0f);
        const float s_norm =
            normalize_gdp_surprise(gdp_surprise, cfg_.surprise_scale);
        if (!detail::eg_isfinite(s_norm)) {
            out.fail_closed = true;
            out.trigger_loop = false;
            out.planned_passes = 1;
            out.initial_pass = make_fail_closed_pass0();
            ++telemetry_.fail_closed_tokens;
            telemetry_.current_threshold = threshold_;
            return out;
        }

        const float score = detail::eg_clampf(
            cfg_.entropy_weight * h_clamped +
                (1.0f - cfg_.entropy_weight) * s_norm,
            0.0f, 1.0f);
        if (!detail::eg_isfinite(score)) {
            out.fail_closed = true;
            out.trigger_loop = false;
            out.planned_passes = 1;
            out.initial_pass = make_fail_closed_pass0();
            ++telemetry_.fail_closed_tokens;
            telemetry_.current_threshold = threshold_;
            return out;
        }

        out.router_entropy_norm = h_clamped;
        out.gdp_surprise_norm = s_norm;
        out.composite_score = score;

        // Warmup phase: record samples and run fast-path (pass 1 only).
        if (!threshold_initialized_) {
            push_sample(score);
            out.warmup_active = true;
            out.trigger_loop = false;
            out.planned_passes = 1;
            out.threshold = threshold_;
            out.initial_pass = plan_pass(0, 1);
            ++telemetry_.warmup_tokens;
            if (valid_samples_ >= cfg_.warmup_tokens) {
                update_threshold_from_window(/*snap=*/true);
            }
            telemetry_.current_threshold = threshold_;
            return out;
        }

        // Compare against current threshold BEFORE updating with this token
        // (strictly causal online gating).
        const float active_tau = threshold_;
        out.threshold = active_tau;
        ++telemetry_.evaluated_tokens;

        const bool budget_open =
            cfg_.max_passes > 1 && cfg_.target_loop_rate > 0.0f;
        const bool trigger =
            budget_open &&
            (cfg_.target_loop_rate >= 1.0f || score > active_tau);
        out.trigger_loop = trigger;
        out.planned_passes = trigger ? cfg_.max_passes : 1;
        out.initial_pass = plan_pass(0, out.planned_passes);
        if (trigger) {
            ++telemetry_.triggered_tokens;
        }

        // Update causal quantile/EMA threshold tracker.
        push_sample(score);
        ++since_update_;
        if (since_update_ >= cfg_.update_interval) {
            since_update_ = 0;
            update_threshold_from_window(/*snap=*/false);
        }
        telemetry_.current_threshold = threshold_;
        return out;
    }

    // Convenience overload directly consuming raw top-k router weights and
    // GDP-H3 prediction residual / value L2 norms.
    EgLoopTokenDecision decide_token_from_raw(const float* topk_weights, int k,
                                              float resid_l2,
                                              float v_l2) noexcept {
        const float h_norm = compute_router_entropy_norm(topk_weights, k);
        const float surprise = compute_gdp_surprise(resid_l2, v_l2, cfg_.eps);
        return decide_token(h_norm, surprise);
    }

    // Step-level scale-invariant halt evaluation using controller config.
    EgLoopPassDecision evaluate_step(int pass_idx, int planned_passes,
                                     const float* h_prev, const float* h_curr,
                                     int dim) const noexcept {
        return evaluate_pass(pass_idx, planned_passes, h_prev, h_curr, dim,
                             cfg_.halt_eps_rel, cfg_.eps);
    }

    // Record exact per-token pass & GDP-H3 write telemetry after executing the
    // token's pass loop.
    void record_pass_decision(const EgLoopPassDecision& dec) noexcept {
        if (!dec.run_pass) {
            return;
        }
        ++telemetry_.total_passes_executed;
        if (dec.pass_index > 0) {
            ++telemetry_.extra_passes_executed;
        }
        if (dec.gdp_write_mask) {
            ++telemetry_.gdp_write_commits;
        } else {
            ++telemetry_.gdp_intermediate_frozen_passes;
        }
        if (dec.should_halt) {
            ++telemetry_.completed_tokens;
            if (dec.status == EgLoopPassStatus::LoopCommitHalted) {
                ++telemetry_.early_halted_tokens;
            } else if (dec.status == EgLoopPassStatus::LoopCommitFinal) {
                ++telemetry_.max_pass_tokens;
            }
        }
    }

    // Record a full token's pass summary in one call.
    void record_token_outcome(int passes_executed, int gdp_writes,
                              bool early_halted, bool max_pass_hit) noexcept {
        if (passes_executed < 1) {
            return;
        }
        ++telemetry_.completed_tokens;
        telemetry_.total_passes_executed +=
            static_cast<uint64_t>(passes_executed);
        telemetry_.extra_passes_executed +=
            static_cast<uint64_t>(passes_executed - 1);
        telemetry_.gdp_write_commits +=
            static_cast<uint64_t>(std::max(0, gdp_writes));
        if (passes_executed > gdp_writes) {
            telemetry_.gdp_intermediate_frozen_passes +=
                static_cast<uint64_t>(passes_executed - std::max(0, gdp_writes));
        }
        if (early_halted) {
            ++telemetry_.early_halted_tokens;
        }
        if (max_pass_hit) {
            ++telemetry_.max_pass_tokens;
        }
    }

private:
    static EgLoopPassDecision make_fail_closed_pass0() noexcept {
        EgLoopPassDecision d{};
        d.run_pass = true;
        d.gdp_write_mask = true;
        d.should_halt = true;
        d.rel_err = detail::eg_quiet_nan();
        d.pass_index = 0;
        d.fail_closed = true;
        d.status = EgLoopPassStatus::FailClosedGuard;
        return d;
    }

    void push_sample(float score) noexcept {
        window_[window_head_] = score;
        window_head_ = (window_head_ + 1u) % cfg_.window_size;
        if (window_count_ < cfg_.window_size) {
            ++window_count_;
        }
        ++valid_samples_;
    }

    void update_threshold_from_window(bool snap) noexcept {
        if (window_count_ == 0) {
            return;
        }
        const size_t n = static_cast<size_t>(window_count_);
        for (size_t i = 0; i < n; ++i) {
            scratch_[i] = window_[i];
        }
        const float target_q =
            detail::eg_clampf(1.0f - cfg_.target_loop_rate, 0.0f, 1.0f);
        const float q_pos = target_q * static_cast<float>(n - 1);
        const size_t lo = static_cast<size_t>(q_pos);
        const size_t hi = (lo + 1 < n) ? (lo + 1) : lo;
        const float frac = q_pos - static_cast<float>(lo);

        std::nth_element(scratch_.begin(),
                         scratch_.begin() + static_cast<std::ptrdiff_t>(lo),
                         scratch_.begin() + static_cast<std::ptrdiff_t>(n));
        const float v_lo = scratch_[lo];
        float tau_q = v_lo;
        if (hi != lo) {
            const float v_hi = *std::min_element(
                scratch_.begin() + static_cast<std::ptrdiff_t>(lo + 1),
                scratch_.begin() + static_cast<std::ptrdiff_t>(n));
            tau_q = v_lo + frac * (v_hi - v_lo);
        }

        if (snap || !threshold_initialized_) {
            threshold_ = tau_q;
            threshold_initialized_ = true;
        } else {
            threshold_ = (1.0f - cfg_.ema_alpha) * threshold_ +
                         cfg_.ema_alpha * tau_q;
        }
        threshold_ = detail::eg_clampf(threshold_, 0.0f, 1.0f);
    }

    EgLooperConfig cfg_{};
    std::array<float, kWindowCapacity> window_{};
    std::array<float, kWindowCapacity> scratch_{};
    uint32_t window_count_ = 0;
    uint32_t window_head_ = 0;
    uint64_t valid_samples_ = 0;
    uint32_t since_update_ = 0;
    bool threshold_initialized_ = false;
    float threshold_ = 1.0f;
    EgLooperTelemetry telemetry_{};
};

}  // namespace eg_looper
}  // namespace nemochonk
}  // namespace hf
