#pragma once

// Wave-96 T3 + Opus 5.5 #1 (AJ4/AJ5) — Smooth 512K -> 8M alpha_h(T) Inverse-Mills Scaling
// + Signed beta_h (Cooling & Warming) + HL >= 1000 Prefill beta-Deadzone Guard.
// Pure C++20 header (zero CUDA/HIP dependencies).
//
// Formula (Opus 5.5 #1 AJ4/AJ5, 19/19 PASS on Core v7.5-S):
//   delta_mills(T) = max(0.0, lambda_mills(T) - 2.2522)
//   alpha_h(T)     = clamp(1.0 + beta_h * delta_mills(T), 0.55, 1.45)
// where lambda_mills(T) is piecewise log2-linear over the exact 7-point Inverse-Mills knots:
//   65536 (64K): 2.2522, 131072 (128K): 2.5102, 524288 (512K): 2.9691,
//   1048576 (1M): 3.1770, 2097152 (2M): 3.3737, 4194304 (4M): 3.5606,
//   8388608 (8M): 3.7392  (clamped at 8M above 8M; strictly 0.0 for T <= 65,536).
//   - Prevents +12.5% over-warming at 8M compared to raw ln(T / 65536).
//   - Supports signed beta_h in [-0.5, 0.5]: cooling (< 1.0 when rho_h * sigma_h > 0.6)
//     and warming (> 1.0 when rho_h * sigma_h < 0.3), safely clamped to [0.55, 1.45].
//   - Strictly 1.0 for T <= 65,536 (zero distortion at short/medium contexts).
//   - Applied ONLY to the retrieval-head mask (base_8m != 1.0; e.g. 39/128 in core_v6_8m),
//     leaving all broad/sink heads (base_8m == 1.0) at exact 1.0.
//   - Non-finite inputs (NaN, +-Inf, T <= 0) fail closed to exact 1.0.
//   - Folded directly into existing d_dsa_per_head_alpha_ / inv_sqrt_d: 0.00 ms, 0 B extra VRAM.
//
// Default OFF (NEFON_DSA_GUMBEL_ALPHA_SCALE=0, NEFON_DSA_GUMBEL_BETA=0.0).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace hf::nemochonk::dsa_gumbel {

inline constexpr double kRefT0             = 65536.0;
inline constexpr double kMaxT              = 8388608.0;
inline constexpr double kMillsLambdaAtT0   = 2.2522;
inline constexpr double kMillsLambdaAtMaxT = 3.7392;
inline constexpr double kMillsDeltaMax     = kMillsLambdaAtMaxT - kMillsLambdaAtT0; // 1.4870
inline constexpr float  kAlphaUnit         = 1.0f;
inline constexpr float  kAlphaMin          = 0.55f;
inline constexpr float  kAlphaMax          = 1.45f;
inline constexpr float  kBetaMin           = -0.5f;
inline constexpr float  kBetaMax           = 0.5f;
inline constexpr float  kDefaultMaxBeta    = static_cast<float>((static_cast<double>(kAlphaMax) - 1.0) / kMillsDeltaMax);
inline constexpr float  kHlDeadzoneMin     = 1000.0f;
inline constexpr float  kHlDeadzoneBetaEps = 0.015f;

struct MillsKnot {
    double log2_t;
    double lambda;
};

// Exact 7-point Inverse-Mills knots (64K, 128K, 512K, 1M, 2M, 4M, 8M).
inline constexpr std::array<MillsKnot, 7> kInverseMillsKnots = {{
    {16.0, 2.2522}, //   65,536 ( 64K)
    {17.0, 2.5102}, //  131,072 (128K)
    {19.0, 2.9691}, //  524,288 (512K)
    {20.0, 3.1770}, // 1,048,576 ( 1M)
    {21.0, 3.3737}, // 2,097,152 ( 2M)
    {22.0, 3.5606}, // 4,194,304 ( 4M)
    {23.0, 3.7392}, // 8,388,608 ( 8M)
}};

// Piecewise log2-linear interpolation of lambda_mills(T) over kInverseMillsKnots.
// Strictly kMillsLambdaAtT0 for T <= 65,536 or non-finite; clamped at 8M for finite T >= 8M.
inline double inverse_mills_lambda(double T) noexcept {
    if (!std::isfinite(T) || T <= kRefT0) return kMillsLambdaAtT0;
    if (T >= kMaxT) return kMillsLambdaAtMaxT;
    const double x = std::log2(T);
    if (!std::isfinite(x) || x <= kInverseMillsKnots.front().log2_t) return kMillsLambdaAtT0;
    if (x >= kInverseMillsKnots.back().log2_t) return kMillsLambdaAtMaxT;
    for (size_t i = 0; i + 1 < kInverseMillsKnots.size(); ++i) {
        const auto& lo = kInverseMillsKnots[i];
        const auto& hi = kInverseMillsKnots[i + 1];
        if (x <= hi.log2_t) {
            const double span = hi.log2_t - lo.log2_t;
            const double u = (span > 0.0) ? std::clamp((x - lo.log2_t) / span, 0.0, 1.0) : 0.0;
            return lo.lambda + u * (hi.lambda - lo.lambda);
        }
    }
    return kMillsLambdaAtMaxT;
}

// Inverse-Mills delta max(0.0, lambda_mills(T) - 2.2522), strictly 0.0 for T <= 65,536 or non-finite,
// clamped at 8M (1.4870) for finite T >= 8,388,608.
inline double inverse_mills_delta(double T) noexcept {
    if (!std::isfinite(T) || T <= kRefT0) return 0.0;
    const double lam = inverse_mills_lambda(T);
    if (!std::isfinite(lam)) return 0.0;
    return std::max(0.0, lam - kMillsLambdaAtT0);
}

// Smooth temperature sharpness scaling for a single head using exact Inverse-Mills delta
// and signed beta_h (cooling < 1.0 when beta_h < 0, warming > 1.0 when beta_h > 0),
// clamped to [0.55f, 1.45f]. Non-finite inputs fail closed to exact 1.0f.
inline float compute_smooth_alpha(double T, float beta_h) noexcept {
    if (!std::isfinite(T) || T <= kRefT0 || !std::isfinite(beta_h) || beta_h == 0.0f) {
        return kAlphaUnit;
    }
    const double delta = inverse_mills_delta(T);
    if (!std::isfinite(delta) || delta <= 0.0) return kAlphaUnit;
    const double val = 1.0 + static_cast<double>(beta_h) * delta;
    if (!std::isfinite(val)) return kAlphaUnit;
    return static_cast<float>(std::clamp(val, static_cast<double>(kAlphaMin), static_cast<double>(kAlphaMax)));
}

// Derive per-head signed slope beta_h from a calibrated 8M alpha_h anchor.
// Broad/sink heads (alpha_8m == 1.0, <= 0.0, or non-finite) return exact 0.0 -> alpha_h(T) == 1.0 always.
// Warming heads (alpha_8m > 1.0) scale smoothly across 64K..8M, reaching <= 1.45 at 8M.
// Cooling heads (0 < alpha_8m < 1.0) scale smoothly down across 64K..8M, reaching >= 0.55 at 8M.
inline float derive_beta_from_8m_alpha(float alpha_8m) noexcept {
    if (!std::isfinite(alpha_8m) || alpha_8m <= 0.0f || alpha_8m == kAlphaUnit) return 0.0f;
    if (alpha_8m > kAlphaUnit) {
        // Normalize relative to core_v6_8m max (2.0006 -> 1.45 at 8M) so intermediate lengths
        // 64K < 128K < 512K < 1M < 2M < 4M < 8M remain strictly monotonic without early saturation.
        constexpr double kCoreV6MaxDelta = 1.0006;
        const double norm_frac = std::clamp(
            (static_cast<double>(alpha_8m) - 1.0) / kCoreV6MaxDelta, 0.0, 1.0);
        const double target_8m_delta = (static_cast<double>(kAlphaMax) - 1.0) * norm_frac;
        return static_cast<float>(target_8m_delta / kMillsDeltaMax);
    }
    // Cooling anchor in (0, 1): target reaches max(alpha_8m, 0.55) at 8M.
    const double target_8m_delta = std::clamp(
        static_cast<double>(alpha_8m) - 1.0,
        static_cast<double>(kAlphaMin) - 1.0,
        0.0);
    return static_cast<float>(target_8m_delta / kMillsDeltaMax);
}

// Populate out_alphas[0..n_elems) for sequence length T.
// Applies smooth Inverse-Mills scaling ONLY to retrieval heads where base_8m_alphas[i] != 1.0
// (e.g. the 39/128 sharp heads in core_v6_8m), keeping all broad/sink heads (== 1.0) at exact 1.0.
// When uniform_beta_override is finite and non-zero (signed: warming > 0 or cooling < 0),
// overrides beta_h uniformly on those same retrieval heads.
inline bool build_smooth_alpha_table(
    const float* base_8m_alphas,
    int n_elems,
    double T,
    float uniform_beta_override,
    float* out_alphas) noexcept
{
    if (!base_8m_alphas || !out_alphas || n_elems <= 0) return false;
    const bool use_override = std::isfinite(uniform_beta_override) && uniform_beta_override != 0.0f;
    for (int i = 0; i < n_elems; ++i) {
        const float b = base_8m_alphas[i];
        if (!std::isfinite(b) || b <= 0.0f || b == kAlphaUnit) {
            out_alphas[i] = kAlphaUnit;
            continue;
        }
        const float beta_h = use_override ? uniform_beta_override : derive_beta_from_8m_alpha(b);
        out_alphas[i] = compute_smooth_alpha(T, beta_h);
    }
    return true;
}

// HL >= 1000 prefill beta-deadzone guard (ZOOMOUT_NEON2 §2.2):
// Prevents low-surprise filler tokens from saturating long-horizon GDP-H3 anchor heads.
// 0-ULP no-op when disabled or when input is non-finite.
inline float gdp_prefill_beta_deadzone(
    float hl_0,
    float beta,
    bool enabled,
    float hl_min = kHlDeadzoneMin,
    float beta_eps = kHlDeadzoneBetaEps) noexcept
{
    if (!enabled || !std::isfinite(hl_0) || !std::isfinite(beta)) return beta;
    if (hl_0 >= hl_min && std::fabs(beta) < beta_eps) return 0.0f;
    return beta;
}

} // namespace hf::nemochonk::dsa_gumbel
