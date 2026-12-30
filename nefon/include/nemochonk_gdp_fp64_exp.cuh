#pragma once

// ============================================================================
// Wave-101 [S1]: GDP-H3 Near-Zero FP64 Horner Taylor exp(g)
//
// Long-memory GDP heads (HL >= 1,000, alpha > 0.969, |g| < 0.03125) accumulate
// per-token decay over 100K-8M tokens. Hardware __expf(g) (v_exp_f32 on gfx11)
// carries a systematic +0.23..2 ulp/tok bias near zero that compounds linearly
// across long horizons.
//
// For |g| < 0.03125f, a 6th-order Horner Taylor polynomial in FP64 achieves
// truncation error < (1/32)^7 / 7! ~= 5.78e-15 (<< 0.5 FP32 ULP ~= 2.98e-8),
// yielding 0-ULP parity with std::exp((double)g) at ~0 ns (1 thread/head).
//
// Strictly opt-in via NEFON_GDP_FP64_EXP_DECAY=1 (default "0").
// When EXACT_EXP_DECAY == false, helpers expand identically to the legacy
// __expf(g) / std::exp(g) expressions for 100% bit-identical codegen.
// ============================================================================

#include "env_compat.hpp"

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEFON_GDP_FP64_EXP_HD __host__ __device__ inline
#else
#define NEFON_GDP_FP64_EXP_HD inline
#endif

namespace hf {
namespace nemochonk {

inline constexpr float kGdpFp64TaylorThreshold = 0.03125f; // 1/32 -> alpha > 0.96923

inline bool gdp_fp64_exp_decay_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* s = hf::env::get("NEFON_GDP_FP64_EXP_DECAY");
        return s && (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T');
    }();
    return enabled;
}

NEFON_GDP_FP64_EXP_HD float gdp_exact_exp_f32(float g) noexcept {
    if (fabsf(g) < kGdpFp64TaylorThreshold) {
        const double x = static_cast<double>(g);
        const double y = 1.0 + x * (1.0 + x * (0.5 + x * (
            (1.0 / 6.0) + x * ((1.0 / 24.0) + x * ((1.0 / 120.0) + x * (1.0 / 720.0))))));
        return static_cast<float>(y);
    }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __expf(g);
#else
    return std::exp(g);
#endif
}

template <bool EXACT_EXP_DECAY>
NEFON_GDP_FP64_EXP_HD float gdp_decay_exp_f32(float g) noexcept {
    if constexpr (EXACT_EXP_DECAY) {
        return gdp_exact_exp_f32(g);
    } else {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return __expf(g);
#else
        return std::exp(g);
#endif
    }
}

template <bool EXACT_EXP_DECAY>
NEFON_GDP_FP64_EXP_HD float gdp_alog_exp_f32(float a_log_val) noexcept {
    if constexpr (EXACT_EXP_DECAY) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return static_cast<float>(exp(static_cast<double>(a_log_val)));
#else
        return static_cast<float>(std::exp(static_cast<double>(a_log_val)));
#endif
    } else {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return __expf(a_log_val);
#else
        return std::exp(a_log_val);
#endif
    }
}

} // namespace nemochonk
} // namespace hf

#undef NEFON_GDP_FP64_EXP_HD
