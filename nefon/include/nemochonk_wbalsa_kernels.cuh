#pragma once

// ============================================================================
// Block 4B: W-BALSA-38 / RQ-BALSA-28 / Page-BALSA / GVR RDNA3 Wave32 Kernels
// ----------------------------------------------------------------------------
// Portable __host__ __device__ math helpers + HIP/CUDA kernel launch surface.
//   - Target: AMD RDNA3 RX 7900 XTX (gfx1100), Wave32, zero hipCUB.
//   - Strictly width-32 shuffles ONLY (ROCm #6384 safe).
//   - Zero post-barrier LDS races (LLVM #207883 safe).
//   - Zero unaligned / type-punning UB (all 38B/36B/68B accesses via wb_memcpy).
//   - HIP-graph-capture safe (d_pos_ptr / d_past_len / device counters, 0 syncs).
//   - Zero FP64 instructions on GPU (pure IEEE-754 FP32 + exact bit-level ceil).
//   - Feature gate: NEFON_DSA_WBALSA (default 0 opt-in; MEGASLOT_* takes priority
//     via hf::env::get()).
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__HIPCC__)
#  include <hip/hip_runtime.h>
#  define WBALSA_K_STREAM hipStream_t
#  define WBALSA_K_ERROR  hipError_t
#  define WBALSA_K_HD     __host__ __device__
#  define WBALSA_K_INLINE __forceinline__
#elif defined(__CUDACC__)
#  include <cuda_runtime.h>
#  define WBALSA_K_STREAM cudaStream_t
#  define WBALSA_K_ERROR  cudaError_t
#  define WBALSA_K_HD     __host__ __device__
#  define WBALSA_K_INLINE __forceinline__
#else
#  define WBALSA_K_STREAM void*
#  define WBALSA_K_ERROR  int
#  define WBALSA_K_HD
#  define WBALSA_K_INLINE inline
#endif

// NOTE (Block-4B 0-edit lock on b020fc7):
// nemochonk_wbalsa.hpp currently calls std::memcpy inside __host__ __device__
// functions (rejected by AMD clang 22 HIP device pass) and uses __forceinline__
// before runtime headers. To keep zero edits to b020fc7 while preserving 100%
// identical host/device C++ mangled symbol names (hf::nemochonk::wbalsa::*),
// host compilation includes nemochonk_wbalsa.hpp directly and device compilation
// provides exact ABI-identical layout/constant definitions in the same namespace.
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#  include "nemochonk_wbalsa.hpp"
#  include "env_compat.hpp"
#  include <cctype>
#  include <cstdlib>
#else
namespace hf {
namespace nemochonk {
namespace wbalsa {

inline constexpr int      kHeadDim                = 128;
inline constexpr int      kPrefixDim64            = 64;
inline constexpr int      kTailDim64              = 64;
inline constexpr int      kAngularBucketBits      = 10;
inline constexpr int      kAngularBuckets         = 1 << kAngularBucketBits;
inline constexpr float    kFp8E4M3FnMax           = 448.0f;
inline constexpr float    kFp16MaxFinite          = 65504.0f;
inline constexpr uint8_t  kWBalsaFlagTailOverflow = 1u << 0;
inline constexpr uint8_t  kWBalsaFlagOodVault     = 1u << 1;
inline constexpr uint8_t  kWBalsaFlagIsSink       = 1u << 2;
inline constexpr uint8_t  kWBalsaFlagTailZero     = 1u << 3;
inline constexpr uint16_t kRqBalsaVaultBit        = 0x8000u;

struct WBalsa38Row {
    uint8_t  prefix_i4[32];
    uint16_t prefix_sc[2];
    uint8_t  tail_norm_fp8;
    uint8_t  flags;
};
static_assert(sizeof(WBalsa38Row) == 38, "WBalsa38Row must be exactly 38 bytes");

struct RqBalsa28Row {
    uint8_t  prefix_i4[16];
    uint16_t prefix_sc;
    uint16_t tail_norm_fp16;
    uint8_t  sketch_bits[8];
};
static_assert(sizeof(RqBalsa28Row) == 28, "RqBalsa28Row must be exactly 28 bytes");

struct PageBalsaBucket68 {
    uint8_t  center_p_fp8[64];
    uint16_t radius_p_fp16;
    uint16_t max_tail_fp16;
};
static_assert(sizeof(PageBalsaBucket68) == 68, "PageBalsaBucket68 must be exactly 68 bytes");

} // namespace wbalsa
} // namespace nemochonk
} // namespace hf
#endif

namespace hf {
namespace nemochonk {
namespace wbalsa_gpu {

// ----------------------------------------------------------------------------
// Constants & Feature Gate (NEFON_DSA_WBALSA, default 0 opt-in)
// ----------------------------------------------------------------------------

inline constexpr int      kWBalsaHeads           = 4;
inline constexpr int      kWBalsaDim             = wbalsa::kHeadDim;         // 128
inline constexpr int      kWBalsaPrefixDim       = wbalsa::kPrefixDim64;     // 64
inline constexpr int      kWBalsaTailDim         = wbalsa::kTailDim64;       // 64
inline constexpr int      kWBalsaWaveSize        = 32;
inline constexpr int      kWBalsaBlockThreads    = 256;
inline constexpr int      kWBalsaRadixBins       = 256;
inline constexpr float    kWBalsaDefaultNormScale = 1.0f;
inline constexpr uint32_t kWBalsaMaxU32          = 0xFFFFFFFFu;
// Exact subnormal rounding error bound for <= 128 terms: 128 * 2^-149 = 0x00000080.
inline constexpr float    kWBalsaSubFloor128     = 1.793662034335766e-43f;
// Higham worst-case dot-product relative error slack covering BOTH:
//   - 64-term prefix dot error gamma_64 / (1 - gamma_64) ~= 3.815e-6
//   - 128-term exact dot error gamma_128 / (1 - gamma_128) ~= 7.630e-6
//   Total gamma_64 + gamma_128 ~= 1.145e-5; 3.0e-5 gives > 2.6x safety margin.
inline constexpr float    kWBalsaDotErrFactor128 = 3.0e-5f;
// Higham worst-case norm lower-bound inversion for n = 64:
//   1 / ((1 - u) * sqrt(1 - gamma_65)) - 1 ~= 1.997e-6; 1.0e-5 gives > 5x margin.
inline constexpr float    kWBalsaNormMargin64    = 1.0e-5f;
// Higham summation slack for 4-head signed-ReLU sum:
//   gamma_4 / (1 - gamma_4) ~= 2.384e-7; 1.0e-6 gives > 4x margin.
inline constexpr float    kWBalsaHeadSumSlack4   = 1.0e-6f;

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
inline bool parse_wbalsa_bool_env(const char* raw, bool default_val) noexcept {
    if (raw == nullptr || raw[0] == '\0') {
        return default_val;
    }
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            const unsigned char ca = static_cast<unsigned char>(*a++);
            const unsigned char cb = static_cast<unsigned char>(*b++);
            if (std::tolower(ca) != std::tolower(cb)) return false;
        }
        return (*a == '\0' && *b == '\0');
    };
    if (eq_ci(raw, "0") || eq_ci(raw, "off") || eq_ci(raw, "false") || eq_ci(raw, "no")) {
        return false;
    }
    if (eq_ci(raw, "1") || eq_ci(raw, "on") || eq_ci(raw, "true") || eq_ci(raw, "yes")) {
        return true;
    }
    return std::atoi(raw) != 0;
}

inline bool wbalsa_enabled_from_env() noexcept {
    // MEGASLOT_DSA_WBALSA takes precedence over NEFON_DSA_WBALSA via hf::env::get().
    return parse_wbalsa_bool_env(hf::env::get("NEFON_DSA_WBALSA"), false);
}

inline bool wbalsa_enabled_cached() noexcept {
    static const bool enabled = wbalsa_enabled_from_env();
    return enabled;
}
#endif

// ----------------------------------------------------------------------------
// Host/Device Layouts (Exact Byte Sizes, Zero Padding Ambiguity)
// ----------------------------------------------------------------------------

using WBalsa38Row       = wbalsa::WBalsa38Row;       // 38 B
using RqBalsa28Row      = wbalsa::RqBalsa28Row;      // 28 B
using PageBalsaBucket68 = wbalsa::PageBalsaBucket68; // 68 B

// Compact 36 B host-RAM tail row: 2x group-32 symmetric mid-riser INT4 [64..127].
//   [0..15]  INT4 nibbles group 2 ([64..95], even in [3:0], odd in [7:4])
//   [16..31] INT4 nibbles group 3 ([96..127], even in [3:0], odd in [7:4])
//   [32..33] FP16 scale group 2
//   [34..35] FP16 scale group 3
struct WBalsaTail36Row {
    uint8_t  tail_i4[32];
    uint16_t tail_sc[2];
};
static_assert(sizeof(WBalsaTail36Row) == 36, "WBalsaTail36Row must be exactly 36 bytes");

struct alignas(16) WbalsaGvrThreshold {
    float    tau_score;  // exact K-th best score from GVR seed (valid iff active != 0)
    uint32_t tau_key;    // wbalsa_dev_f32_to_sortable_u32(tau_score)
    int32_t  tau_idx;    // token index achieving tau_score (strict total order tie-break)
    int32_t  active;     // 1 iff >= topk valid unique seeds were evaluated && seq_len > topk
};
static_assert(sizeof(WbalsaGvrThreshold) == 16, "WbalsaGvrThreshold must be 16 bytes");

struct alignas(16) WbalsaFilterState {
    int32_t survivor_count; // atomic counter incremented by certified_filter
    int32_t overflow_flag;  // 1 if survivor_count ever exceeded max_survivors (forces exact full scan!)
    int32_t active_buckets; // optional telemetry from page_balsa_bucket_filter
    int32_t pad;
};
static_assert(sizeof(WbalsaFilterState) == 16, "WbalsaFilterState must be 16 bytes");

struct WbalsaFilterParams {
    int32_t  max_survivors     = 0;
    float    tensor_norm_scale = kWBalsaDefaultNormScale;
    uint64_t rwht_seed_p       = 0x9E3779B97F4A7C15ULL;
    uint64_t rwht_seed_t       = 0xBF58476D1CE4E5B9ULL;
    int32_t  buckets_per_chunk = wbalsa::kAngularBuckets; // 1024
    int32_t  bucket_chunk_size = 65536;                   // 64K tokens per bucket chunk
};

// ----------------------------------------------------------------------------
// Portable Unaligned-Safe Memory Copy & Bit-Level IEEE-754 Helpers
// (Zero FP64 instructions, zero s_setreg rounding-mode switches!)
// ----------------------------------------------------------------------------

WBALSA_K_HD WBALSA_K_INLINE void wb_memcpy(void* dst, const void* src, size_t n) noexcept {
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(dst, src, n);
#elif defined(__CUDA_ARCH__)
    memcpy(dst, src, n);
#else
    std::memcpy(dst, src, n);
#endif
}

WBALSA_K_HD WBALSA_K_INLINE uint32_t wb_f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    wb_memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

WBALSA_K_HD WBALSA_K_INLINE float wb_u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    wb_memcpy(&f, &u, sizeof(float));
    return f;
}

WBALSA_K_HD WBALSA_K_INLINE bool wb_is_nan(float f) noexcept {
    return (wb_f32_to_u32(f) & 0x7FFFFFFFu) > 0x7F800000u;
}

WBALSA_K_HD WBALSA_K_INLINE bool wb_is_finite(float f) noexcept {
    return (wb_f32_to_u32(f) & 0x7F800000u) != 0x7F800000u;
}

WBALSA_K_HD WBALSA_K_INLINE float wb_abs_f32(float f) noexcept {
    return wb_u32_to_f32(wb_f32_to_u32(f) & 0x7FFFFFFFu);
}

// Strict IEEE-754 RN arithmetic wrappers (prevent unsafe contraction on bound guards).
WBALSA_K_HD WBALSA_K_INLINE float wb_fadd_rn(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

WBALSA_K_HD WBALSA_K_INLINE float wb_fsub_rn(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

WBALSA_K_HD WBALSA_K_INLINE float wb_fmul_rn(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

WBALSA_K_HD WBALSA_K_INLINE float wb_fsqrt_rn(float a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}

WBALSA_K_HD WBALSA_K_INLINE float wb_fma_rn(float a, float b, float c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

// Exact IEEE-754 next representable float toward +inf for NON-NEGATIVE finite x >= 0.
// Single integer add on RDNA3 (zero s_setreg mode switch!).
//   - +0.0f / -0.0f -> +2^-149 (0x00000001u)
//   - +FLT_MAX      -> +inf     (0x7F800000u)
//   - +inf          -> +inf
//   - NaN           -> +inf (conservative!)
WBALSA_K_HD WBALSA_K_INLINE float wb_f32_next_up_nonneg(float x) noexcept {
    const uint32_t u = wb_f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return wb_u32_to_f32(0x7F800000u);
    }
    if ((u & 0x7FFFFFFFu) == 0u) {
        return wb_u32_to_f32(0x00000001u);
    }
    if (u >= 0x7F800000u) {
        return wb_u32_to_f32(0x7F800000u);
    }
    return wb_u32_to_f32(u + 1u);
}

// Exact IEEE-754 next representable float toward +inf for ANY float x.
// NaN maps conservatively to +inf.
WBALSA_K_HD WBALSA_K_INLINE float wb_f32_next_up(float x) noexcept {
    const uint32_t u = wb_f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return wb_u32_to_f32(0x7F800000u);
    }
    if ((u & 0x7FFFFFFFu) == 0u) {
        return wb_u32_to_f32(0x00000001u);
    }
    if ((u & 0x80000000u) == 0u) {
        return (u >= 0x7F800000u) ? wb_u32_to_f32(0x7F800000u) : wb_u32_to_f32(u + 1u);
    }
    // Negative finite or -inf: magnitude decreases by 1 ULP toward +inf.
    return wb_u32_to_f32(u - 1u);
}

// Exact IEEE-754 next representable float toward -inf for ANY float x.
// NaN maps conservatively to -inf.
WBALSA_K_HD WBALSA_K_INLINE float wb_f32_next_down(float x) noexcept {
    const uint32_t u = wb_f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return wb_u32_to_f32(0xFF800000u);
    }
    if ((u & 0x7FFFFFFFu) == 0u) {
        return wb_u32_to_f32(0x80000001u);
    }
    if ((u & 0x80000000u) != 0u) {
        return (u >= 0xFF800000u) ? wb_u32_to_f32(0xFF800000u) : wb_u32_to_f32(u + 1u);
    }
    return wb_u32_to_f32(u - 1u);
}

// Monotonic uint32_t sort key matching nemochonk_stream_index.hpp bit-for-bit:
//   - NaN -> 0u
//   - -0.0f canonicalizes to +0.0f (0x80000000u)
//   - Strict order over finite floats & +/-inf preserved.
WBALSA_K_HD WBALSA_K_INLINE uint32_t wb_f32_to_sortable_u32(float f) noexcept {
    uint32_t u = wb_f32_to_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0u;
    }
    if (u == 0x80000000u) {
        u = 0u;
    }
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// ----------------------------------------------------------------------------
// Bit-Exact FP16 & OCP FP8 E4M3FN Codecs (Pure FP32, Bit-for-Bit Parity!)
// ----------------------------------------------------------------------------

WBALSA_K_HD WBALSA_K_INLINE uint16_t wb_f32_to_fp16_rn_bits(float f) noexcept {
    const uint32_t u     = wb_f32_to_u32(f);
    const uint16_t sign  = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    if (abs_u > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu) | 1u);
    }
    if (abs_u >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u <= 0x33000000u) {
            return sign;
        }
        const uint32_t exp   = (abs_u >> 23) & 0xFFu;
        const uint32_t mant  = (abs_u & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 126u - exp;
        uint32_t sub         = mant >> shift;
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1u);
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    uint32_t exp       = ((abs_u >> 23) & 0xFFu) - 112u;
    uint32_t mant      = (abs_u >> 13) & 0x3FFu;
    const uint32_t rem = abs_u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) != 0u)) {
        ++mant;
        if (mant == 0x400u) {
            mant = 0u;
            ++exp;
            if (exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
}

WBALSA_K_HD WBALSA_K_INLINE float wb_fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t f_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            f_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return wb_u32_to_f32(f_bits);
}

WBALSA_K_HD WBALSA_K_INLINE uint16_t wb_f32_to_fp16_ceil_bits(float x) noexcept {
    if (wb_is_nan(x)) {
        return 0x7E00u;
    }
    if (x == 0.0f) {
        return 0x0000u;
    }
    if (x > wbalsa::kFp16MaxFinite) {
        return 0x7C00u;
    }
    const uint32_t ux = wb_f32_to_u32(x);
    if (ux == 0xFF800000u) {
        return 0xFC00u;
    }
    if (x < -wbalsa::kFp16MaxFinite) {
        return 0xFBFFu;
    }
    uint16_t h = wb_f32_to_fp16_rn_bits(x);
    const float f = wb_fp16_bits_to_f32(h);
    if (f < x) {
        if (h == 0x8000u || h == 0x0000u) {
            h = 0x0001u;
        } else if ((h & 0x8000u) == 0u) {
            h = static_cast<uint16_t>(h + 1u);
        } else {
            h = static_cast<uint16_t>(h - 1u);
        }
    }
    return h;
}

WBALSA_K_HD WBALSA_K_INLINE float wb_fp8_e4m3fn_code_to_f32(uint8_t code) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(code) & 0x80u) << 24;
    const uint32_t exp  = (static_cast<uint32_t>(code) >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(code) & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return wb_u32_to_f32(0x7FC00000u);
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return wb_u32_to_f32(sign);
        }
        const float mag = static_cast<float>(mant) * 0.001953125f; // exact 2^-9
        return (sign != 0u) ? -mag : mag;
    }
    return wb_u32_to_f32(sign | ((exp + 120u) << 23) | (mant << 20));
}

// Pure FP32 + bit-level OCP FP8 E4M3FN ceil (roundTowardPositive) encoder.
// Matches wbalsa::f32_to_fp8_e4m3fn_ceil_code() bit-for-bit across all floats.
WBALSA_K_HD WBALSA_K_INLINE uint8_t wb_f32_to_fp8_e4m3fn_ceil_code(
    float x,
    bool* overflow = nullptr) noexcept
{
    if (overflow != nullptr) *overflow = false;
    const uint32_t u = wb_f32_to_u32(x);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return 0x7Fu;
    }
    if (abs_u == 0u) {
        return 0x00u;
    }
    if ((u & 0x80000000u) == 0u) {
        // Positive finite or +inf
        if (abs_u > 0x43E00000u) { // > 448.0f
            if (overflow != nullptr) *overflow = true;
            return 0x7Eu;
        }
        if (abs_u < 0x3C800000u) { // < 2^-6 = 0.015625f (subnormal FP8)
            if (abs_u <= 0x3B000000u) { // <= 2^-9 = 0.001953125f
                return 0x01u;
            }
            // x * 512.0f is exact in IEEE-754 binary32 for x in (2^-9, 2^-6).
            const float scaled = wb_fmul_rn(x, 512.0f);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
            const uint32_t m = __float2uint_ru(scaled);
#else
            uint32_t m = static_cast<uint32_t>(scaled);
            if (static_cast<float>(m) < scaled) ++m;
#endif
            return static_cast<uint8_t>(m); // m in [2..8], 8 == 0x08 (normal 2^-6)
        }
        // Normal range [2^-6, 448.0f]
        uint32_t e8 = ((abs_u >> 23) & 0xFFu) - 120u; // [1..15]
        uint32_t m3 = (abs_u >> 20) & 0x07u;
        if ((abs_u & 0xFFFFFu) != 0u) {
            ++m3;
            if (m3 == 8u) {
                m3 = 0u;
                ++e8;
            }
        }
        const uint8_t code = static_cast<uint8_t>((e8 << 3) | m3);
        return (code > 0x7Eu) ? 0x7Eu : code;
    }
    // Negative finite or -inf: round toward +inf == truncate magnitude toward 0.
    if (abs_u >= 0x43E00000u) { // <= -448.0f
        return 0xFEu;
    }
    if (abs_u < 0x3B000000u) { // (-2^-9, 0)
        return 0x00u;
    }
    if (abs_u < 0x3C800000u) { // (-2^-6, -2^-9]
        const float ax = wb_u32_to_f32(abs_u);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        const uint32_t m = __float2uint_rd(wb_fmul_rn(ax, 512.0f));
#else
        const uint32_t m = static_cast<uint32_t>(wb_fmul_rn(ax, 512.0f));
#endif
        return static_cast<uint8_t>(0x80u | m);
    }
    const uint32_t e8 = ((abs_u >> 23) & 0xFFu) - 120u;
    const uint32_t m3 = (abs_u >> 20) & 0x07u;
    return static_cast<uint8_t>(0x80u | (e8 << 3) | m3);
}

// Pure FP32 scaled OCP FP8 E4M3FN ceil encoder (zero FP64!).
// For normal finite power-of-2 pow2_scale (from compute_fp8_e4m3fn_pow2_scale),
// matches wbalsa::f32_to_fp8_e4m3fn_ceil_scaled() bit-for-bit on ALL finite floats.
WBALSA_K_HD WBALSA_K_INLINE uint8_t wb_f32_to_fp8_e4m3fn_ceil_scaled(
    float x,
    float pow2_scale,
    bool* overflow = nullptr) noexcept
{
    if (overflow != nullptr) *overflow = false;
    if (wb_is_nan(x)) {
        return 0x7Fu;
    }
    if (x == 0.0f) {
        return 0x00u;
    }
    if (!(pow2_scale > 0.0f) || !wb_is_finite(pow2_scale)) {
        if (x > 0.0f) {
            if (overflow != nullptr) *overflow = true;
            return 0x7Eu;
        }
        return 0x00u;
    }

    const uint32_t sc_u = wb_f32_to_u32(pow2_scale);
    const bool exact_pow2_normal = ((sc_u & 0x007FFFFFu) == 0u) && ((sc_u & 0x7F800000u) != 0u);
    if (exact_pow2_normal) {
        if (pow2_scale == 1.0f) {
            return wb_f32_to_fp8_e4m3fn_ceil_code(x, overflow);
        }
        const float xs = x / pow2_scale;
        if (x > 0.0f) {
            // Monotonicity of IEEE-754 RN guarantees: if exact x/pow2_scale > 2^-9,
            // then RN(x/pow2_scale) >= 2^-9 (strictly normal, zero rounding error!).
            if (xs <= 0.001953125f) {
                return 0x01u;
            }
            if (!wb_is_finite(xs) || xs > wbalsa::kFp8E4M3FnMax) {
                if (overflow != nullptr) *overflow = true;
                return 0x7Eu;
            }
            return wb_f32_to_fp8_e4m3fn_ceil_code(xs, overflow);
        }
        // Negative x: if RN(x/pow2_scale) > -2^-9 (including underflow to -0.0f), exact ceil is 0x00u.
        if (xs > -0.001953125f) {
            return 0x00u;
        }
        if (!wb_is_finite(xs)) {
            return 0xFEu;
        }
        return wb_f32_to_fp8_e4m3fn_ceil_code(xs, overflow);
    }

    // Fallback for non-power-of-2 positive finite scale (still zero FP64).
    float xs = x / pow2_scale;
    if (wb_is_nan(xs)) return 0x7Fu;
    if (wb_is_finite(xs) && wb_fmul_rn(xs, pow2_scale) < x) {
        xs = wb_f32_next_up(xs);
    }
    if (x > 0.0f && xs <= 0.001953125f) {
        return 0x01u;
    }
    bool ov = false;
    uint8_t code = wb_f32_to_fp8_e4m3fn_ceil_code(xs, &ov);
    while (!ov && code < 0x7Eu &&
           wb_fmul_rn(wb_fp8_e4m3fn_code_to_f32(code), pow2_scale) < x)
    {
        ++code;
    }
    if (x > 0.0f && code == 0x7Eu &&
        wb_fmul_rn(wb_fp8_e4m3fn_code_to_f32(code), pow2_scale) < x)
    {
        ov = true;
    }
    if (overflow != nullptr) *overflow = ov;
    return code;
}

// Pure FP32 conservative upper bound on sqrt(sum_sq) where sum_sq = fl_32(sum_{i=0}^{63} (x_i / pow2_scale)^2).
// Guarantees result >= exact real ||x[0..63]||_2 (zero FP64!).
WBALSA_K_HD WBALSA_K_INLINE float wb_finalize_norm_upper_64(
    float sum_sq_scaled,
    float pow2_scale) noexcept
{
    if (!(sum_sq_scaled > 0.0f)) {
        return 0.0f;
    }
    if (!wb_is_finite(sum_sq_scaled)) {
        return wb_u32_to_f32(0x7F800000u);
    }
    const float root_rn = wb_fsqrt_rn(sum_sq_scaled);
    const float inflated = wb_fmul_rn(root_rn, 1.0f + kWBalsaNormMargin64);
    const float scaled = wb_fmul_rn(inflated, pow2_scale);
    return wb_f32_next_up_nonneg(scaled);
}

// Pure FP32 norm upper bound for n <= 64 (overflow/underflow-safe via exact power-of-2 scaling).
WBALSA_K_HD WBALSA_K_INLINE float wb_l2_norm_upper_64_f32(const float* x, int n) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float a = wb_abs_f32(x[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) return 0.0f;
    if (!wb_is_finite(amax)) return wb_u32_to_f32(0x7F800000u);

    float pow2_scale = 1.0f;
    float inv_scale  = 1.0f;
    // Exact power-of-2 rescale whenever outside [2^-50, 2^50] prevents square overflow/underflow.
    if (amax < 8.881784197001252e-16f || amax > 1.125899906842624e15f) {
        const uint32_t exp_bits = wb_f32_to_u32(amax) & 0x7F800000u;
        if (exp_bits == 0u) {
            pow2_scale = wb_u32_to_f32(0x00800000u); // 2^-126
            inv_scale  = wb_u32_to_f32(0x7E800000u); // 2^126
        } else {
            const int e = static_cast<int>(exp_bits >> 23) - 127;
            // Clamp exponent so inv_scale = 2^-e is a normal finite float (e in [-126, 126]).
            const int ec = (e < -126) ? -126 : ((e > 126) ? 126 : e);
            pow2_scale = wb_u32_to_f32(static_cast<uint32_t>(ec + 127) << 23);
            inv_scale  = wb_u32_to_f32(static_cast<uint32_t>(-ec + 127) << 23);
        }
    }

    float ss = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float v = wb_fmul_rn(x[i], inv_scale);
        ss = wb_fma_rn(v, v, ss);
    }
    return wb_finalize_norm_upper_64(ss, pow2_scale);
}

// Compute exact power-of-2 scaling pair (pow2_scale, inv_scale) for a non-negative amax.
WBALSA_K_HD WBALSA_K_INLINE void wb_norm_pow2_rescale(
    float amax,
    float& pow2_scale,
    float& inv_scale) noexcept
{
    pow2_scale = 1.0f;
    inv_scale  = 1.0f;
    if (amax > 0.0f && wb_is_finite(amax) &&
        (amax < 8.881784197001252e-16f || amax > 1.125899906842624e15f))
    {
        const uint32_t exp_bits = wb_f32_to_u32(amax) & 0x7F800000u;
        if (exp_bits == 0u) {
            pow2_scale = wb_u32_to_f32(0x00800000u); // 2^-126
            inv_scale  = wb_u32_to_f32(0x7E800000u); // 2^126
        } else {
            const int e  = static_cast<int>(exp_bits >> 23) - 127;
            const int ec = (e < -126) ? -126 : ((e > 126) ? 126 : e);
            pow2_scale = wb_u32_to_f32(static_cast<uint32_t>(ec + 127) << 23);
            inv_scale  = wb_u32_to_f32(static_cast<uint32_t>(-ec + 127) << 23);
        }
    }
}

// ----------------------------------------------------------------------------
// Pure FP32 Certified Signed-ReLU Upper Bound (Tight Negative-Weight Heads!)
// Provably contains BOTH exact real score AND FP32 RN 128-dim score!
// ----------------------------------------------------------------------------

// Accumulates a single head's certified signed-ReLU upper bound into (u_acc, abs_acc).
// Handles:
//   - Positive heads (w_h >= 0): w_h * ReLU(z_base + e_h) rounded upward
//   - Negative heads (w_h < 0):  w_h * ReLU(z_base - e_h) rounded toward +inf (<= 0)
//   - 0.0f * +inf guard (never emits NaN!)
WBALSA_K_HD WBALSA_K_INLINE float wb_head_upper_term_f32(
    float z_base_rn,
    float abs_dot_rn,
    float e_prod_rn,
    float w_h) noexcept
{
    if (w_h == 0.0f) {
        return 0.0f;
    }
    if (wb_is_nan(z_base_rn) || wb_is_nan(abs_dot_rn) || wb_is_nan(e_prod_rn) || wb_is_nan(w_h)) {
        return wb_u32_to_f32(0x7F800000u);
    }
    if (!wb_is_finite(e_prod_rn)) {
        return (w_h > 0.0f) ? wb_u32_to_f32(0x7F800000u) : 0.0f;
    }
    const float e_prod_up = wb_f32_next_up_nonneg(e_prod_rn);
    const float abs_tot   = wb_f32_next_up_nonneg(wb_fadd_rn(abs_dot_rn, e_prod_up));
    const float dot_err   = wb_f32_next_up_nonneg(
        wb_fma_rn(abs_tot, kWBalsaDotErrFactor128, kWBalsaSubFloor128));
    const float e_h = wb_f32_next_up_nonneg(wb_fadd_rn(e_prod_up, dot_err));

    if (w_h > 0.0f) {
        const float hi_arg = wb_f32_next_up(wb_fadd_rn(z_base_rn, e_h));
        if (!(hi_arg > 0.0f)) return 0.0f;
        return wb_f32_next_up_nonneg(wb_fmul_rn(w_h, hi_arg));
    }
    // Negative weight head: tight lower bound on ReLU penalty -> upper bound on w_h * ReLU!
    const float lo_arg = wb_f32_next_down(wb_fsub_rn(z_base_rn, e_h));
    if (!(lo_arg > 0.0f)) return 0.0f;
    const float prod_up = wb_f32_next_up(wb_fmul_rn(w_h, lo_arg));
    return (prod_up < 0.0f) ? prod_up : 0.0f;
}

// Certified 4-head signed-ReLU upper bound combiner (strictly conservative for both
// real FP64 evaluation and arbitrary FP32 FMA head summation order).
WBALSA_K_HD WBALSA_K_INLINE float wb_combine_4head_upper_f32(
    float t0, float t1, float t2, float t3) noexcept
{
    if (!wb_is_finite(t0) || !wb_is_finite(t1) || !wb_is_finite(t2) || !wb_is_finite(t3)) {
        if (wb_is_nan(t0) || wb_is_nan(t1) || wb_is_nan(t2) || wb_is_nan(t3)) {
            return wb_u32_to_f32(0x7F800000u);
        }
        if (t0 > 0.0f || t1 > 0.0f || t2 > 0.0f || t3 > 0.0f) {
            return wb_u32_to_f32(0x7F800000u);
        }
    }
    const float u01 = wb_f32_next_up(wb_fadd_rn(t0, t1));
    const float u23 = wb_f32_next_up(wb_fadd_rn(t2, t3));
    const float u_sum = wb_f32_next_up(wb_fadd_rn(u01, u23));
    const float abs_s = wb_f32_next_up_nonneg(
        wb_fadd_rn(wb_fadd_rn(wb_abs_f32(t0), wb_abs_f32(t1)),
                   wb_fadd_rn(wb_abs_f32(t2), wb_abs_f32(t3))));
    const float sum_slack = wb_f32_next_up_nonneg(
        wb_fma_rn(abs_s, kWBalsaHeadSumSlack4, 4.0f * 1.401298464324817e-45f));
    return wb_f32_next_up(wb_fadd_rn(u_sum, sum_slack));
}

// Host/device reference wrapper for W-BALSA-38 certified upper bound (pure FP32).
WBALSA_K_HD WBALSA_K_INLINE float wb_wbalsa38_upper_f32(
    const float*       q_heads,      // [4 * 128]
    const float*       q_tail_norms, // [4] upper bounds on ||q_h[64..127]||_2
    const float*       w_heads,      // [4]
    const WBalsa38Row& row,
    float              tensor_norm_scale = kWBalsaDefaultNormScale) noexcept
{
    if ((row.flags & (wbalsa::kWBalsaFlagTailOverflow | wbalsa::kWBalsaFlagOodVault)) != 0u) {
        return wb_u32_to_f32(0x7F800000u);
    }
    float k_tail_ceil = 0.0f;
    if ((row.flags & wbalsa::kWBalsaFlagTailZero) == 0u) {
        k_tail_ceil = wb_fmul_rn(wb_fp8_e4m3fn_code_to_f32(row.tail_norm_fp8), tensor_norm_scale);
        if (!wb_is_finite(k_tail_ceil)) {
            return wb_u32_to_f32(0x7F800000u);
        }
    }
    const float sc0 = wb_fp16_bits_to_f32(row.prefix_sc[0]);
    const float sc1 = wb_fp16_bits_to_f32(row.prefix_sc[1]);
    const float eff0 = (sc0 > 0.0f && wb_is_finite(sc0)) ? sc0 : 0.0f;
    const float eff1 = (sc1 > 0.0f && wb_is_finite(sc1)) ? sc1 : 0.0f;

    float t[4];
    for (int h = 0; h < 4; ++h) {
        const float* qh = q_heads + h * 128;
        float z_p = 0.0f;
        float abs_p = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = row.prefix_i4[j];
            const float k0 = (static_cast<float>(b & 0x0Fu) - 7.5f) * eff0;
            const float k1 = (static_cast<float>((b >> 4) & 0x0Fu) - 7.5f) * eff0;
            const float p0 = wb_fmul_rn(qh[2 * j], k0);
            const float p1 = wb_fmul_rn(qh[2 * j + 1], k1);
            z_p = wb_fadd_rn(z_p, p0);
            z_p = wb_fadd_rn(z_p, p1);
            abs_p = wb_fadd_rn(abs_p, wb_abs_f32(p0));
            abs_p = wb_fadd_rn(abs_p, wb_abs_f32(p1));
        }
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = row.prefix_i4[16 + j];
            const float k0 = (static_cast<float>(b & 0x0Fu) - 7.5f) * eff1;
            const float k1 = (static_cast<float>((b >> 4) & 0x0Fu) - 7.5f) * eff1;
            const float p0 = wb_fmul_rn(qh[32 + 2 * j], k0);
            const float p1 = wb_fmul_rn(qh[32 + 2 * j + 1], k1);
            z_p = wb_fadd_rn(z_p, p0);
            z_p = wb_fadd_rn(z_p, p1);
            abs_p = wb_fadd_rn(abs_p, wb_abs_f32(p0));
            abs_p = wb_fadd_rn(abs_p, wb_abs_f32(p1));
        }
        const float e_prod = wb_fmul_rn(q_tail_norms[h], k_tail_ceil);
        t[h] = wb_head_upper_term_f32(z_p, abs_p, e_prod, w_heads[h]);
    }
    return wb_combine_4head_upper_f32(t[0], t[1], t[2], t[3]);
}

// Host/device reference wrapper for PageBalsaBucket68 certified upper bound (pure FP32).
WBALSA_K_HD WBALSA_K_INLINE float wb_page_balsa_bucket68_upper_f32(
    const float*             q_heads,      // [4 * 128]
    const float*             q_pref_norms, // [4] upper bounds on ||q_h[0..63]||_2
    const float*             q_tail_norms, // [4] upper bounds on ||q_h[64..127]||_2
    const float*             w_heads,      // [4]
    const PageBalsaBucket68& bucket) noexcept
{
    const float radius_p = wb_fp16_bits_to_f32(bucket.radius_p_fp16);
    const float max_tail = wb_fp16_bits_to_f32(bucket.max_tail_fp16);
    if (!wb_is_finite(radius_p) || !wb_is_finite(max_tail)) {
        return wb_u32_to_f32(0x7F800000u);
    }
    float t[4];
    for (int h = 0; h < 4; ++h) {
        const float* qh = q_heads + h * 128;
        float z_c = 0.0f;
        float abs_c = 0.0f;
        for (int d = 0; d < 64; ++d) {
            const float mu = wb_fp8_e4m3fn_code_to_f32(bucket.center_p_fp8[d]);
            const float p  = wb_fmul_rn(qh[d], mu);
            z_c   = wb_fadd_rn(z_c, p);
            abs_c = wb_fadd_rn(abs_c, wb_abs_f32(p));
        }
        const float ep0 = wb_f32_next_up_nonneg(wb_fmul_rn(q_pref_norms[h], radius_p));
        const float ep1 = wb_f32_next_up_nonneg(wb_fmul_rn(q_tail_norms[h], max_tail));
        const float e_prod = wb_f32_next_up_nonneg(wb_fadd_rn(ep0, ep1));
        t[h] = wb_head_upper_term_f32(z_c, abs_c, e_prod, w_heads[h]);
    }
    return wb_combine_4head_upper_f32(t[0], t[1], t[2], t[3]);
}

// Host/device pure-FP32 certified upper bound for RQ-BALSA-28 (64-dim 1-bit RaBitQ sketch).
WBALSA_K_HD WBALSA_K_INLINE float wb_rqbalsa28_sign64_upper_f32(
    const float*        q_heads,     // [4 * 128]
    const float*        q_res_norms, // [4] upper bounds on ||q_h[32..127]||_2
    const float*        w_heads,     // [4]
    const RqBalsa28Row& row,
    float               alpha_m,
    const float*        exact_vault_tail_96 = nullptr) noexcept
{
    const bool is_vault = (row.tail_norm_fp16 & wbalsa::kRqBalsaVaultBit) != 0u;
    const float r_k = (exact_vault_tail_96 != nullptr)
        ? 0.0f
        : (is_vault
               ? wb_u32_to_f32(0x7F800000u)
               : wb_fp16_bits_to_f32(static_cast<uint16_t>(row.tail_norm_fp16 & 0x7FFFu)));
    if (!wb_is_finite(r_k)) {
        return wb_u32_to_f32(0x7F800000u);
    }
    const float sc = wb_fp16_bits_to_f32(row.prefix_sc);
    const float eff_sc = (sc > 0.0f && wb_is_finite(sc)) ? sc : 0.0f;

    float t[4];
    for (int h = 0; h < 4; ++h) {
        const float* qh = q_heads + h * 128;
        float z_v = 0.0f;
        float abs_v = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = row.prefix_i4[j];
            const float k0 = (static_cast<float>(b & 0x0Fu) - 7.5f) * eff_sc;
            const float k1 = (static_cast<float>((b >> 4) & 0x0Fu) - 7.5f) * eff_sc;
            const float p0 = wb_fmul_rn(qh[2 * j], k0);
            const float p1 = wb_fmul_rn(qh[2 * j + 1], k1);
            z_v = wb_fadd_rn(z_v, p0);
            z_v = wb_fadd_rn(z_v, p1);
            abs_v = wb_fadd_rn(abs_v, wb_abs_f32(p0));
            abs_v = wb_fadd_rn(abs_v, wb_abs_f32(p1));
        }
        if (exact_vault_tail_96 != nullptr) {
            for (int d = 0; d < 96; ++d) {
                const float p = wb_fmul_rn(qh[32 + d], exact_vault_tail_96[d]);
                z_v   = wb_fadd_rn(z_v, p);
                abs_v = wb_fadd_rn(abs_v, wb_abs_f32(p));
            }
        } else {
            for (int d = 0; d < 64; ++d) {
                const bool pos = ((row.sketch_bits[d >> 3] >> (d & 7)) & 1u) != 0u;
                const float kv = pos ? alpha_m : -alpha_m;
                const float p  = wb_fmul_rn(qh[32 + d], kv);
                z_v   = wb_fadd_rn(z_v, p);
                abs_v = wb_fadd_rn(abs_v, wb_abs_f32(p));
            }
        }
        const float e_prod = wb_fmul_rn(q_res_norms[h], r_k);
        t[h] = wb_head_upper_term_f32(z_v, abs_v, e_prod, w_heads[h]);
    }
    return wb_combine_4head_upper_f32(t[0], t[1], t[2], t[3]);
}

// Host/device exact 128-dim FP32 signed-ReLU reference score matching GPU refine kernel.
WBALSA_K_HD WBALSA_K_INLINE float wb_wbalsa38_exact_score_f32(
    const float*           q_heads, // [4 * 128]
    const float*           w_heads, // [4]
    const WBalsa38Row&     pref_row,
    const WBalsaTail36Row* tail_row) noexcept
{
    const float sc0 = wb_fp16_bits_to_f32(pref_row.prefix_sc[0]);
    const float sc1 = wb_fp16_bits_to_f32(pref_row.prefix_sc[1]);
    const float eff0 = (sc0 > 0.0f && wb_is_finite(sc0)) ? sc0 : 0.0f;
    const float eff1 = (sc1 > 0.0f && wb_is_finite(sc1)) ? sc1 : 0.0f;
    const bool zero_tail = (tail_row == nullptr) ||
                           ((pref_row.flags & wbalsa::kWBalsaFlagTailZero) != 0u);
    float eff2 = 0.0f, eff3 = 0.0f;
    if (!zero_tail) {
        const float sc2 = wb_fp16_bits_to_f32(tail_row->tail_sc[0]);
        const float sc3 = wb_fp16_bits_to_f32(tail_row->tail_sc[1]);
        eff2 = (sc2 > 0.0f && wb_is_finite(sc2)) ? sc2 : 0.0f;
        eff3 = (sc3 > 0.0f && wb_is_finite(sc3)) ? sc3 : 0.0f;
    }

    float total = 0.0f;
    for (int h = 0; h < 4; ++h) {
        const float* qh = q_heads + h * 128;
        float dot = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b0 = pref_row.prefix_i4[j];
            const uint8_t b1 = pref_row.prefix_i4[16 + j];
            dot = wb_fma_rn(qh[2 * j],      (static_cast<float>( b0       & 0xFu) - 7.5f) * eff0, dot);
            dot = wb_fma_rn(qh[2 * j + 1],  (static_cast<float>((b0 >> 4) & 0xFu) - 7.5f) * eff0, dot);
            dot = wb_fma_rn(qh[32 + 2 * j], (static_cast<float>( b1       & 0xFu) - 7.5f) * eff1, dot);
            dot = wb_fma_rn(qh[33 + 2 * j], (static_cast<float>((b1 >> 4) & 0xFu) - 7.5f) * eff1, dot);
        }
        if (!zero_tail) {
            for (int j = 0; j < 16; ++j) {
                const uint8_t b2 = tail_row->tail_i4[j];
                const uint8_t b3 = tail_row->tail_i4[16 + j];
                dot = wb_fma_rn(qh[64 + 2 * j], (static_cast<float>( b2       & 0xFu) - 7.5f) * eff2, dot);
                dot = wb_fma_rn(qh[65 + 2 * j], (static_cast<float>((b2 >> 4) & 0xFu) - 7.5f) * eff2, dot);
                dot = wb_fma_rn(qh[96 + 2 * j], (static_cast<float>( b3       & 0xFu) - 7.5f) * eff3, dot);
                dot = wb_fma_rn(qh[97 + 2 * j], (static_cast<float>((b3 >> 4) & 0xFu) - 7.5f) * eff3, dot);
            }
        }
        if (dot > 0.0f) {
            total = wb_fma_rn(w_heads[h], dot, total);
        }
    }
    return total;
}

WBALSA_K_HD WBALSA_K_INLINE void wb_quantize_int4_group32_midriser(
    const float src[32],
    uint8_t     packed_out[16],
    uint16_t*   scale_fp16_out,
    float       deq_out[32] = nullptr) noexcept
{
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = wb_abs_f32(src[i]);
        if (a > amax) amax = a;
    }
    const float raw_sc = (amax > 0.0f) ? wb_fmul_rn(amax, 1.0f / 7.5f) : 0.0f;
    const uint16_t h_sc = wb_f32_to_fp16_rn_bits(raw_sc);
    const float sc_f = wb_fp16_bits_to_f32(h_sc);
    const bool valid_sc = (amax > 0.0f && sc_f > 0.0f && wb_is_finite(sc_f));
    const float inv_sc = valid_sc ? (1.0f / sc_f) : 0.0f;
    const float eff_sc = valid_sc ? sc_f : 0.0f;

    *scale_fp16_out = h_sc;
    for (int j = 0; j < 16; ++j) {
        const float x0 = src[2 * j];
        const float x1 = src[2 * j + 1];
        int u0 = static_cast<int>(std::floor(wb_fma_rn(x0, inv_sc, 8.0f)));
        int u1 = static_cast<int>(std::floor(wb_fma_rn(x1, inv_sc, 8.0f)));
        u0 = (u0 < 0) ? 0 : ((u0 > 15) ? 15 : u0);
        u1 = (u1 < 0) ? 0 : ((u1 > 15) ? 15 : u1);
        packed_out[j] = static_cast<uint8_t>(u0 | (u1 << 4));
        if (deq_out != nullptr) {
            deq_out[2 * j]     = wb_fmul_rn(static_cast<float>(u0) - 7.5f, eff_sc);
            deq_out[2 * j + 1] = wb_fmul_rn(static_cast<float>(u1) - 7.5f, eff_sc);
        }
    }
}

// Host/device exact 128-dim pack helper matching wbalsa38_pack_store_kernel (for CPU parity).
WBALSA_K_HD WBALSA_K_INLINE void wb_encode_wbalsa38_with_tail36_f32(
    const float      k_rot[128],
    WBalsa38Row*     out_row,
    WBalsaTail36Row* out_tail,
    float            tensor_norm_scale = kWBalsaDefaultNormScale,
    uint8_t          extra_flags = 0u) noexcept
{
    float k_hat_t[64];
    wb_quantize_int4_group32_midriser(k_rot +  0, out_row->prefix_i4 +  0, &out_row->prefix_sc[0], nullptr);
    wb_quantize_int4_group32_midriser(k_rot + 32, out_row->prefix_i4 + 16, &out_row->prefix_sc[1], nullptr);

    uint8_t  tail_tmp[32];
    uint16_t tail_sc_tmp[2];
    wb_quantize_int4_group32_midriser(k_rot + 64, tail_tmp +  0, &tail_sc_tmp[0], k_hat_t +  0);
    wb_quantize_int4_group32_midriser(k_rot + 96, tail_tmp + 16, &tail_sc_tmp[1], k_hat_t + 32);
    if (out_tail != nullptr) {
        wb_memcpy(out_tail->tail_i4, tail_tmp, 32);
        wb_memcpy(out_tail->tail_sc, tail_sc_tmp, 4);
    }

    const float tail_norm_upper = wb_l2_norm_upper_64_f32(k_hat_t, 64);
    bool overflow = false;
    out_row->tail_norm_fp8 = wb_f32_to_fp8_e4m3fn_ceil_scaled(tail_norm_upper, tensor_norm_scale, &overflow);
    out_row->flags = extra_flags;
    if (tail_norm_upper == 0.0f) {
        out_row->flags |= wbalsa::kWBalsaFlagTailZero;
    }
    if (overflow) {
        out_row->flags |= wbalsa::kWBalsaFlagTailOverflow;
    }
}

// ----------------------------------------------------------------------------
// Kernel Launch Declarations (Defined in nemochonk_wbalsa_kernels.cu)
// All launchers are HIP-graph-capture safe (zero host syncs, zero mallocs).
// ----------------------------------------------------------------------------

// 1. Pack & store raw indexer keys k[M, 128] into WBalsa38Row (VRAM) + WBalsaTail36Row (host/VRAM).
//    Applies optional balanced-basis tk_matrix [128, 128] row-major, then subspace R-WHT-64 (+) R-WHT-64.
//    tail_norm_fp8 is computed STRICTLY from DEQUANTIZED INT4 tail k_hat_T with upward FP8-ceil!
void launch_wbalsa38_pack_store(
    const float*     k_raw,             // [M * 128]
    const float*     tk_matrix,         // optional [128 * 128] row-major (nullptr skips T_k)
    WBalsa38Row*     out_rows,          // [capacity]
    WBalsaTail36Row* out_tails,         // optional [capacity] (nullptr skips tail store)
    uint16_t*        out_bucket_ids,    // optional [capacity] 10-bit angular bucket IDs
    const float*     global_mean_p,     // optional [64] mean for angular bucket partitioning
    int              pos_base,
    int              M,
    const WbalsaFilterParams& params,
    WBALSA_K_STREAM  stream,
    const int32_t*   d_early_stop = nullptr,
    uint8_t          extra_flags  = 0u);

// Graph-safe _dpos variant: reads destination start index from *d_pos_ptr on device.
void launch_wbalsa38_pack_store_dpos(
    const float*     k_raw,
    const float*     tk_matrix,
    WBalsa38Row*     out_rows,
    WBalsaTail36Row* out_tails,
    uint16_t*        out_bucket_ids,
    const float*     global_mean_p,
    const int32_t*   d_pos_ptr,
    int              M,
    const WbalsaFilterParams& params,
    WBALSA_K_STREAM  stream,
    const int32_t*   d_early_stop = nullptr,
    uint8_t          extra_flags  = 0u);

// 2. GVR threshold seeding: evaluates exact full 128-dim INT4 scores on deduplicated
//    candidate indices (prev Top-K + recent + sink) and writes exact K-th best tau_K
//    to device memory (1-CTA 4-pass 8-bit MSB radix select, 0 host sync, 0 global scratch!).
//    CONTRACT: seed_indices[0..num_seeds) MUST contain unique token IDs (invalid IDs
//    outside [0, seq_len) are safely ignored).
void launch_wbalsa38_gvr_seed_threshold(
    const float*           q_heads,        // [4 * 128]
    const float*           w_heads,        // [4]
    const WBalsa38Row*     wbalsa_rows,
    const WBalsaTail36Row* tail_rows,      // optional nullptr only if all tails known zero
    const int32_t*         seed_indices,   // [num_seeds] unique candidate token indices
    int                    num_seeds,
    int                    past_len,
    int                    topk,
    WbalsaGvrThreshold*    out_thresh,     // [1] device output
    WBALSA_K_STREAM        stream,
    const int32_t*         d_past_len   = nullptr,
    const int32_t*         d_early_stop = nullptr);

// 3. Page-BALSA 68 B angular bucket filter: evaluates certified bucket upper bounds
//    U_bucket < tau_K and writes 1-bit active bucket mask (zero atomics!).
void launch_page_balsa_bucket_filter(
    const float*              q_heads,           // [4 * 128]
    const float*              q_pref_norms,      // [4] upper bound on ||q_h[0..63]||_2
    const float*              q_tail_norms,      // [4] upper bound on ||q_h[64..127]||_2
    const float*              w_heads,           // [4]
    const PageBalsaBucket68*  buckets,           // [total_buckets]
    int                       total_buckets,
    int                       past_len,
    const WbalsaGvrThreshold* d_thresh,          // optional nullptr => mark all active
    uint32_t*                 active_mask_words, // [(total_buckets + 31) / 32]
    int32_t*                  out_active_count,  // optional telemetry scalar (caller zeros or nullptr)
    const WbalsaFilterParams& params,
    WBALSA_K_STREAM           stream,
    const int32_t*            d_past_len   = nullptr,
    const int32_t*            d_early_stop = nullptr);

// 4. Certified Wave32 prefix filter: scans WBalsa38Row[0..seq_len) (optionally gated by
//    PageBalsaBucket68 active mask), rejects all U_i < tau_K, and compacts certified
//    survivors (key_idx, U_i) into bounded buffer with overflow-safe fallback flag.
//    Caller MUST zero d_state before launch (e.g., hipMemsetAsync, graph-safe).
void launch_wbalsa38_certified_filter(
    const float*              q_heads,            // [4 * 128]
    const float*              q_tail_norms,       // [4] upper bound on ||q_h[64..127]||_2
    const float*              w_heads,            // [4]
    const WBalsa38Row*        wbalsa_rows,
    const uint32_t*           bucket_active_mask, // optional nullptr disables bucket skip
    const uint16_t*           token_bucket_ids,   // optional nullptr disables bucket skip
    const WbalsaGvrThreshold* d_thresh,           // optional nullptr accepts all rows
    int                       past_len,
    int32_t*                  survivor_idx,       // [params.max_survivors]
    float*                    survivor_upper,     // optional [params.max_survivors]
    WbalsaFilterState*        d_state,            // [1] zeroed before launch
    const WbalsaFilterParams& params,
    WBALSA_K_STREAM           stream,
    const int32_t*            d_past_len   = nullptr,
    const int32_t*            d_early_stop = nullptr);

// 5. Exact 128-dim tail refinement: evaluates exact INT4 score (prefix VRAM + tail host-RAM)
//    ONLY for certified survivors (or falls back to exact full scan [0..seq_len) if
//    d_state->overflow_flag != 0 or d_state == nullptr!). Emits StreamIndex-compatible
//    (sortable_key, idx) pairs into out_keys / out_idx (plus optional FP32 out_scores).
void launch_wbalsa38_exact_tail_refine(
    const float*             q_heads,        // [4 * 128]
    const float*             w_heads,        // [4]
    const WBalsa38Row*       wbalsa_rows,
    const WBalsaTail36Row*   tail_rows,      // optional nullptr only if all tails known zero
    const int32_t*           survivor_idx,
    const WbalsaFilterState* d_state,        // optional nullptr => exact full scan [0..seq_len)
    int                      past_len,
    int                      max_survivors,
    uint32_t*                out_keys,       // [out_cap] StreamIndex ScorePair keys
    int32_t*                 out_idx,        // [out_cap] StreamIndex ScorePair indices
    float*                   out_scores,     // optional [out_cap] raw FP32 exact scores
    int32_t*                 out_count,      // optional [1] total emitted count
    int32_t*                 out_truncated,  // optional [1] set to 1 if n_eval > out_cap
    int                      out_cap,
    WBALSA_K_STREAM          stream,
    const int32_t*           d_past_len   = nullptr,
    const int32_t*           d_early_stop = nullptr);

} // namespace wbalsa_gpu
} // namespace nemochonk
} // namespace hf
