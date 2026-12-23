#pragma once

// ============================================================================
// W3B-PageBALSA-64: 130.0 MiB VRAM @ 4M Certified 0-FN Page Indexer
//                   + Cross-Layer Warm-Start tau_k + Dual-Page-BALSA Prefill
// ----------------------------------------------------------------------------
// Target: AMD RDNA3 RX 7900 XTX (gfx1100), Wave32, 24 GiB VRAM + 100% VRAM MoE
//         experts + FastMTP v3 + Slot 0+1+2.
//
// Core v6 Architecture Match (verified in nemochonk_kernels.cu):
//   - NoPE-DSA (no RoPE phase rotation across tokens inside a page).
//   - H = 4 indexer heads, D = 128 indexer head dim, topk = 2048, 8 trunk layers.
//   - Exact Core v6 scoring formula (fp8, i4, wmma, stream_decode, cpu):
//         S(q, k_t) = sum_{h=0}^{H-1} w_h * ReLU(q_h . k_t)
//     CRITICAL: iw_scaled = weights_proj(x) / sqrt(H * D) is an UNCONSTRAINED
//     linear projection — w_h CAN BE NEGATIVE!
//   - Soundness Theorem for signed w_h:
//       For ||k_t - c_f16||_2 <= R_out (with FP16 ceil + Higham error slack):
//         z_h = q_h . c_f16,  e_h = ||q_h||_2^up * R_out + delta_h^fp
//         w_h >= 0 => w_h * ReLU(q_h . k_t) <= w_h * ReLU(z_h + e_h)
//         w_h <  0 => w_h * ReLU(q_h . k_t) <= w_h * ReLU(z_h - e_h)  (tight!)
//
// Exact Memory Footprint (8 trunk DSA layers, P = 64 tokens/page, 260 B/page):
//   - 1M (1,048,576 tok, 16,384 pages/L):  34,078,720 B =  32.50 MiB
//   - 4M (4,194,304 tok, 65,536 pages/L): 136,314,880 B = 130.00 MiB
//
// Safety Guarantees:
//   - Strictly Wave32, CTA-uniform barriers, zero cooperative launch, zero FP64
//     on device, zero unaligned pointer casts, 100% HIP-graph-safe (d_pos).
//   - Opt-in env gate: NEFON_DSA_PAGE_BALSA64 (default 0; MEGASLOT_* wins via
//     hf::env::get()).
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__)
#  include <hip/hip_runtime.h>
#  define PB64_STREAM hipStream_t
#  define PB64_ERROR  hipError_t
#  define PB64_HD     __host__ __device__
#  define PB64_INLINE __forceinline__
#elif defined(__CUDACC__)
#  include <cuda_runtime.h>
#  define PB64_STREAM cudaStream_t
#  define PB64_ERROR  cudaError_t
#  define PB64_HD     __host__ __device__
#  define PB64_INLINE __forceinline__
#else
#  define PB64_STREAM void*
#  define PB64_ERROR  int
#  define PB64_HD
#  define PB64_INLINE inline
#endif

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#  include "env_compat.hpp"
#  include <cctype>
#  include <cstdlib>
#endif

namespace hf {
namespace nemochonk {
namespace page_balsa64 {

// ----------------------------------------------------------------------------
// Core v6 Constants & Byte-Budget Helpers
// ----------------------------------------------------------------------------

inline constexpr int      kPageSize             = 64;
inline constexpr int      kHeadDim              = 128;
inline constexpr int      kHeads                = 4;
inline constexpr int      kTrunkDsaLayers       = 8;
inline constexpr int      kDefaultTopK          = 2048;
inline constexpr int      kDefaultWarmLocal     = 256;
inline constexpr int      kDefaultWarmSink      = 256;
inline constexpr int      kMaxVerifyM           = 11;
inline constexpr int      kWaveSize             = 32;
inline constexpr int      kBlockThreads         = 256;

inline constexpr uint16_t kCountMask            = 0x007Fu; // low 7 bits: 0..64 tokens
inline constexpr uint16_t kFlagVaultedInf       = 0x8000u; // bit 15: NaN/Inf/overflow -> always survive
inline constexpr uint16_t kFp16PosInfBits       = 0x7C00u;
inline constexpr uint16_t kFp16CanonicalQNaN    = 0x7E00u;
inline constexpr float    kFp16MaxFinite        = 65504.0f;

// Higham IEEE-754 binary32 rounding-error constants (verified via SymPy):
//   u = 2^-24 = 5.9604644775390625e-8
//   gamma_128 = 128u / (1 - 128u) = 7.62945274e-6
//   gamma_4   =   4u / (1 -   4u) = 2.38418636e-7
//   rad_excess = (1+u)/((1-u)*sqrt((1-u)*(1-gamma_128))) - 1 = 3.96376039e-6
//   2 * gamma_128 = 1.52589055e-5
inline constexpr float    kSqrt128              = 11.313708498984760f;
inline constexpr float    kSubFloor128          = 1.793662034335766e-43f; // 128 * 2^-149
inline constexpr float    kSubFloor256          = 3.587324068671532e-43f; // 256 * 2^-149
inline constexpr float    kRadiusRelSlack       = 1.6e-5f;  // > 4.0x rad_excess
inline constexpr float    kDotFpErrFactor128    = 3.2e-5f;  // > 2.09x (2*gamma_128)
inline constexpr float    kHeadSumErrBase       = 2.0e-6f;  // > 8.3x gamma_4
inline constexpr float    kHeadSumErrPerHead    = 5.0e-7f;  // > 8x u per head for H > 4
inline constexpr float    kJointQErrFactor      = 4.0e-6f;  // > 13x gamma_5 for q_eff construction
inline constexpr float    kWarmStartRelGuard    = 3.2e-5f;  // guards reduction-order drift vs scorer
inline constexpr int      kMaxJointCombos       = 12;       // Model #3 Thm 1.4 cap for H <= 4
inline constexpr int      kMaxWarmCandidates    = 2560;     // 2048 top-K + 256 local + 256 sink

// Exact key row strides matching nemochonk_kernels.cuh
inline constexpr size_t   kKeyRowBytesF32       = 128u * sizeof(float);  // 512 B
inline constexpr size_t   kKeyRowBytesFp8       = 128u + sizeof(float);  // 132 B (E4M3FN + F32 scale)
inline constexpr size_t   kKeyRowBytesInt4      = 64u + 4u * 2u;         //  72 B (WHT-128 grp-32 + 4x FP16)

enum class KeyFormat : int32_t {
    kF32        = 0,
    kFp8E4M3Fn  = 1,
    kInt4Wht128 = 2,
};

// ----------------------------------------------------------------------------
// Opt-In Feature Gate (NEFON_DSA_PAGE_BALSA64, default 0; MEGASLOT_* wins)
// ----------------------------------------------------------------------------

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
inline bool parse_bool_env(const char* raw, bool default_val) noexcept {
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

inline bool page_balsa64_enabled_from_env() noexcept {
    // MEGASLOT_DSA_PAGE_BALSA64 takes precedence over NEFON_DSA_PAGE_BALSA64 via hf::env::get().
    return parse_bool_env(hf::env::get("NEFON_DSA_PAGE_BALSA64"), false);
}

inline bool page_balsa64_enabled_cached() noexcept {
    static const bool enabled = page_balsa64_enabled_from_env();
    return enabled;
}
#endif

// ----------------------------------------------------------------------------
// Exact Packed Struct Layouts (Compile-Time Verified)
// ----------------------------------------------------------------------------

// 260 B/page exact:
//   [0..255]   centroid_f16[128] : FP16 RN centroid coordinates c_f16
//   [256..257] radius_f16        : FP16 ceil (+inf) outward radius R_out >= max_t ||k_t - c_f16||_2
//   [258..259] flags_and_count   : low 7 bits = token count (0..64), bit 15 = vaulted_inf
struct alignas(4) PageBalsa64Entry {
    uint16_t centroid_f16[kHeadDim];
    uint16_t radius_f16;
    uint16_t flags_and_count;
};
static_assert(sizeof(PageBalsa64Entry) == 260, "PageBalsa64Entry must be exactly 260 bytes");
static_assert(alignof(PageBalsa64Entry) == 4, "PageBalsa64Entry alignment must be 4");
static_assert(offsetof(PageBalsa64Entry, centroid_f16) == 0, "centroid_f16 offset must be 0");
static_assert(offsetof(PageBalsa64Entry, radius_f16) == 256, "radius_f16 offset must be 256");
static_assert(offsetof(PageBalsa64Entry, flags_and_count) == 258, "flags_and_count offset must be 258");

// Dual-Page-BALSA query chunk envelope for sub-quadratic 1M-4M prefill.
// Bounds all M_Q queries m in chunk Q simultaneously across H <= 4 heads:
//   |q_{m,h} . k_t - c_{Q,h} . c_p| <= max_q_norm[h] * R_p + radius_q[h] * ||c_p||_2
//   w_{m,h} in [w_min[h], w_max[h]]
struct alignas(16) DualPageBalsaQueryEnvelope {
    float   centroid_q[kHeads][kHeadDim]; // 2048 B
    float   radius_q[kHeads];             //   16 B: max_m ||q_{m,h} - c_{Q,h}||_2^up
    float   max_q_norm[kHeads];           //   16 B: max_m ||q_{m,h}||_2^up
    float   w_min[kHeads];                //   16 B: min_m w_{m,h}
    float   w_max[kHeads];                //   16 B: max_m w_{m,h}
    float   tau_min;                      //    4 B: min_{m in chunk} tau_init[m]
    int32_t active;                       //    4 B: 0 => accept all causally visible pages
    int32_t q_vaulted;                    //    4 B: 1 => non-finite query/weight/radius -> keep all
    int32_t causal_end_pos;               //    4 B: exclusive end token pos (past_len + q_end)
    int32_t n_heads;                      //    4 B: active heads (1..4)
    int32_t pad[3];                       //   12 B
};
static_assert(sizeof(DualPageBalsaQueryEnvelope) == 2144, "DualPageBalsaQueryEnvelope size mismatch");
static_assert(alignof(DualPageBalsaQueryEnvelope) == 16, "DualPageBalsaQueryEnvelope align mismatch");

// Result record for CrossLayerWarmStartSeed (exact tau_init <= tau_k*).
struct CrossLayerWarmStartResult {
    float   tau_init      = -std::numeric_limits<float>::infinity();
    int32_t active        = 0; // 1 iff unique_count >= topk && seq_len > topk && topk > 0
    int32_t unique_count  = 0; // deduplicated valid causal candidate count evaluated
    int32_t dropped_dups  = 0; // duplicate/OOB/non-causal candidates discarded
    float   tau_raw_kth   = -std::numeric_limits<float>::infinity();
};

// Overflow-safe page count and exact VRAM byte budget helpers.
PB64_HD PB64_INLINE size_t page_balsa64_num_pages(size_t seq_len) noexcept {
    if (seq_len == 0u) return 0u;
    return ((seq_len - 1u) / static_cast<size_t>(kPageSize)) + 1u;
}

PB64_HD PB64_INLINE size_t page_balsa64_vram_bytes(
    size_t max_seq_len,
    int n_layers = kTrunkDsaLayers) noexcept
{
    if (max_seq_len == 0u || n_layers <= 0) return 0u;
    return page_balsa64_num_pages(max_seq_len) * sizeof(PageBalsa64Entry) *
           static_cast<size_t>(n_layers);
}

PB64_HD PB64_INLINE uint16_t page_balsa64_pack_meta(int count, bool vaulted_inf) noexcept {
    const uint16_t c = static_cast<uint16_t>(
        (count < 0 ? 0 : (count > kPageSize ? kPageSize : count)) & kCountMask);
    return vaulted_inf ? static_cast<uint16_t>(c | kFlagVaultedInf) : c;
}

PB64_HD PB64_INLINE int page_balsa64_count(const PageBalsa64Entry& e) noexcept {
    return static_cast<int>(e.flags_and_count & kCountMask);
}

PB64_HD PB64_INLINE bool page_balsa64_is_vaulted(const PageBalsa64Entry& e) noexcept {
    return (e.flags_and_count & kFlagVaultedInf) != 0u;
}

// ----------------------------------------------------------------------------
// Portable Unaligned-Safe Bit-Level Helpers (Zero FP64 on Device!)
// ----------------------------------------------------------------------------

PB64_HD PB64_INLINE void pb64_memcpy(void* dst, const void* src, size_t n) noexcept {
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(dst, src, n);
#elif defined(__CUDA_ARCH__)
    memcpy(dst, src, n);
#else
    std::memcpy(dst, src, n);
#endif
}

PB64_HD PB64_INLINE uint32_t pb64_f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    pb64_memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

PB64_HD PB64_INLINE float pb64_u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    pb64_memcpy(&f, &u, sizeof(float));
    return f;
}

PB64_HD PB64_INLINE bool pb64_is_nan(float f) noexcept {
    return (pb64_f32_to_u32(f) & 0x7FFFFFFFu) > 0x7F800000u;
}

PB64_HD PB64_INLINE bool pb64_is_finite(float f) noexcept {
    return (pb64_f32_to_u32(f) & 0x7F800000u) != 0x7F800000u;
}

PB64_HD PB64_INLINE float pb64_abs_f32(float f) noexcept {
    return pb64_u32_to_f32(pb64_f32_to_u32(f) & 0x7FFFFFFFu);
}

PB64_HD PB64_INLINE float pb64_pos_inf() noexcept {
    return pb64_u32_to_f32(0x7F800000u);
}

PB64_HD PB64_INLINE float pb64_neg_inf() noexcept {
    return pb64_u32_to_f32(0xFF800000u);
}

PB64_HD PB64_INLINE float pb64_neg_flt_max() noexcept {
    return pb64_u32_to_f32(0xFF7FFFFFu);
}

PB64_HD PB64_INLINE float pb64_fadd_rn(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

PB64_HD PB64_INLINE float pb64_fsub_rn(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

PB64_HD PB64_INLINE float pb64_fmul_rn(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

PB64_HD PB64_INLINE float pb64_fsqrt_rn(float a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}

PB64_HD PB64_INLINE float pb64_fma_rn(float a, float b, float c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

PB64_HD PB64_INLINE float pb64_fmax(float a, float b) noexcept {
    return (a < b) ? b : a;
}

// Exact IEEE-754 next representable binary32 toward +inf for x >= 0.
// NaN maps conservatively to +inf.
PB64_HD PB64_INLINE float pb64_f32_next_up_nonneg(float x) noexcept {
    const uint32_t u = pb64_f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return pb64_pos_inf();
    if ((u & 0x7FFFFFFFu) == 0u)         return pb64_u32_to_f32(0x00000001u);
    if ((u & 0x80000000u) != 0u)         return pb64_u32_to_f32(0x00000001u);
    if (u >= 0x7F800000u)                return pb64_pos_inf();
    return pb64_u32_to_f32(u + 1u);
}

// Exact IEEE-754 next representable binary32 toward +inf for any float.
// NaN maps conservatively to +inf.
PB64_HD PB64_INLINE float pb64_f32_next_up(float x) noexcept {
    const uint32_t u = pb64_f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return pb64_pos_inf();
    if ((u & 0x7FFFFFFFu) == 0u)         return pb64_u32_to_f32(0x00000001u);
    if ((u & 0x80000000u) == 0u) {
        return (u >= 0x7F800000u) ? pb64_pos_inf() : pb64_u32_to_f32(u + 1u);
    }
    return pb64_u32_to_f32(u - 1u);
}

// Exact IEEE-754 next representable binary32 toward -inf for any float.
// NaN maps conservatively to -inf.
PB64_HD PB64_INLINE float pb64_f32_next_down(float x) noexcept {
    const uint32_t u = pb64_f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return pb64_neg_inf();
    if ((u & 0x7FFFFFFFu) == 0u)         return pb64_u32_to_f32(0x80000001u);
    if ((u & 0x80000000u) != 0u) {
        return (u >= 0xFF800000u) ? pb64_neg_inf() : pb64_u32_to_f32(u + 1u);
    }
    return pb64_u32_to_f32(u - 1u);
}

// ----------------------------------------------------------------------------
// Bit-Exact IEEE-754 FP16 (RN & Exact Ceil / roundTowardPositive) + FP8 Decode
// ----------------------------------------------------------------------------

PB64_HD PB64_INLINE uint16_t f32_to_fp16_rn_bits(float f) noexcept {
    const uint32_t u     = pb64_f32_to_u32(f);
    const uint16_t sign  = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    if (abs_u > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu) | 1u);
    }
    if (abs_u >= 0x47800000u) {
        return static_cast<uint16_t>(sign | kFp16PosInfBits);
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
                return static_cast<uint16_t>(sign | kFp16PosInfBits);
            }
        }
    }
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
}

PB64_HD PB64_INLINE float fp16_bits_to_f32(uint16_t h) noexcept {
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
    return pb64_u32_to_f32(f_bits);
}

// Exact IEEE-754 roundTowardPositive (ceil) FP32 -> FP16.
// Guarantees fp16_bits_to_f32(f32_to_fp16_ceil(x)) >= x for all non-NaN x.
PB64_HD PB64_INLINE uint16_t f32_to_fp16_ceil(float x) noexcept {
    if (pb64_is_nan(x))        return kFp16PosInfBits; // conservative +inf for radius
    if (x == 0.0f)             return 0x0000u;
    if (x > kFp16MaxFinite)    return kFp16PosInfBits;
    if (x == pb64_neg_inf())   return 0xFC00u;
    if (x < -kFp16MaxFinite)   return 0xFBFFu;
    uint16_t h = f32_to_fp16_rn_bits(x);
    const float f = fp16_bits_to_f32(h);
    if (f < x) {
        if (h == 0x8000u || h == 0x0000u) {
            h = 0x0001u; // +2^-24
        } else if ((h & 0x8000u) == 0u) {
            h = static_cast<uint16_t>(h + 1u);
        } else {
            h = static_cast<uint16_t>(h - 1u);
        }
    }
    return h;
}

PB64_HD PB64_INLINE float fp8_e4m3fn_to_f32(uint8_t code) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(code) & 0x80u) << 24;
    const uint32_t exp  = (static_cast<uint32_t>(code) >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(code) & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return pb64_u32_to_f32(0x7FC00000u); // qNaN
    }
    if (exp == 0u) {
        if (mant == 0u) return pb64_u32_to_f32(sign);
        const float mag = static_cast<float>(mant) * 0.001953125f; // 2^-9
        return (sign != 0u) ? -mag : mag;
    }
    const uint32_t f_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return pb64_u32_to_f32(f_bits);
}

// Decode a single coordinate d in [0..127] from any Core v6 key cache row.
PB64_HD PB64_INLINE float decode_key_coord(
    const uint8_t* row,
    KeyFormat fmt,
    int d) noexcept
{
    if (fmt == KeyFormat::kF32) {
        float v = 0.0f;
        pb64_memcpy(&v, row + static_cast<size_t>(d) * sizeof(float), sizeof(float));
        return v;
    }
    if (fmt == KeyFormat::kFp8E4M3Fn) {
        float k_scale = 0.0f;
        pb64_memcpy(&k_scale, row + kHeadDim, sizeof(float));
        return pb64_fmul_rn(fp8_e4m3fn_to_f32(row[d]), k_scale);
    }
    // KeyFormat::kInt4Wht128: matches dsa_idx_k_quant_store_i4_d128_kernel bit-for-bit.
    const uint8_t byte = row[d >> 1];
    const uint32_t nib = ((d & 1) == 0) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
    const int g = d >> 5; // group-32
    uint16_t h_sc = 0u;
    pb64_memcpy(&h_sc, row + 64u + static_cast<size_t>(g) * sizeof(uint16_t), sizeof(uint16_t));
    const float sc_f = fp16_bits_to_f32(h_sc);
    return pb64_fmul_rn(static_cast<float>(nib) - 7.5f, sc_f);
}

PB64_HD PB64_INLINE size_t key_row_bytes(KeyFormat fmt) noexcept {
    if (fmt == KeyFormat::kF32)       return kKeyRowBytesF32;
    if (fmt == KeyFormat::kFp8E4M3Fn) return kKeyRowBytesFp8;
    return kKeyRowBytesInt4;
}

// ----------------------------------------------------------------------------
// Pure-FP32 Higham Upper-Bounded L2 Norm & Distance (Zero FP64!)
// ----------------------------------------------------------------------------

PB64_HD PB64_INLINE float l2_norm_upper_d128_f32(const float* x) noexcept {
    float max_abs = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        const float ax = pb64_abs_f32(x[d]);
        if (pb64_is_nan(ax) || !pb64_is_finite(ax)) {
            return pb64_pos_inf();
        }
        if (ax > max_abs) max_abs = ax;
    }
    if (max_abs == 0.0f) return 0.0f;
    if (max_abs < 1e-18f || max_abs > 1e18f) {
        const float up = pb64_fmul_rn(
            pb64_fmul_rn(max_abs, kSqrt128),
            pb64_fadd_rn(1.0f, kRadiusRelSlack));
        return pb64_f32_next_up_nonneg(up);
    }
    float sum_sq = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        sum_sq = pb64_fma_rn(x[d], x[d], sum_sq);
    }
    if (!pb64_is_finite(sum_sq)) return pb64_pos_inf();
    const float r = pb64_fmul_rn(
        pb64_fsqrt_rn(pb64_fadd_rn(sum_sq, kSubFloor128)),
        pb64_fadd_rn(1.0f, kRadiusRelSlack));
    return pb64_f32_next_up_nonneg(r);
}

PB64_HD PB64_INLINE float l2_dist_upper_d128_f32(const float* a, const float* b) noexcept {
    float max_abs = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        const float diff = pb64_fsub_rn(a[d], b[d]);
        if (!pb64_is_finite(diff)) {
            return pb64_pos_inf();
        }
        const float ax = pb64_abs_f32(diff);
        if (ax > max_abs) max_abs = ax;
    }
    if (max_abs == 0.0f) return 0.0f;
    if (max_abs < 1e-18f || max_abs > 1e18f) {
        const float up = pb64_fmul_rn(
            pb64_fmul_rn(max_abs, kSqrt128),
            pb64_fadd_rn(1.0f, kRadiusRelSlack));
        return pb64_f32_next_up_nonneg(up);
    }
    float sum_sq = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        const float diff = pb64_fsub_rn(a[d], b[d]);
        sum_sq = pb64_fma_rn(diff, diff, sum_sq);
    }
    if (!pb64_is_finite(sum_sq)) return pb64_pos_inf();
    const float r = pb64_fmul_rn(
        pb64_fsqrt_rn(pb64_fadd_rn(sum_sq, kSubFloor128)),
        pb64_fadd_rn(1.0f, kRadiusRelSlack));
    return pb64_f32_next_up_nonneg(r);
}

// Head-sum Higham slack factor covering gamma_H with > 8x margin.
PB64_HD PB64_INLINE float head_sum_err_factor(int n_heads) noexcept {
    const float f = pb64_fmul_rn(static_cast<float>(n_heads > 0 ? n_heads : 1), kHeadSumErrPerHead);
    return (f > kHeadSumErrBase) ? f : kHeadSumErrBase;
}

// ----------------------------------------------------------------------------
// Certified 0-FN Core v6 Indexer Scoring & Page Upper Bounds
// ----------------------------------------------------------------------------

// Exact Core v6 indexer score S(q, k) = sum_{h=0}^{H-1} w_h * ReLU(q_h . k).
PB64_HD PB64_INLINE float core_v6_exact_score_f32(
    const float* q_mh,   // [n_heads * 128]
    const float* w_m,    // [n_heads] (signed!)
    const float* k_vec,  // [128]
    int n_heads = kHeads) noexcept
{
    float total = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q_mh + static_cast<size_t>(h) * kHeadDim;
        float dot = 0.0f;
        for (int d = 0; d < kHeadDim; ++d) {
            dot = pb64_fma_rn(qh[d], k_vec[d], dot);
        }
        const float relu = pb64_fmax(0.0f, dot);
        total = pb64_fma_rn(w_m[h], relu, total);
    }
    return total;
}

// Single-head signed-w_h ReLU upper bound helper (shared by single-query & dual-page).
// Given dot center z_h, outward error e_h >= 0, weight w_h in [w_min, w_max]:
//   r_hi = max(0, next_up(z_h + e_h))
//   r_lo = max(0, next_down(z_h - e_h))
//   w_max >= 0 => term_hi = w_max * r_hi  (rounded toward +inf)
//   w_max <  0 => term_hi = w_max * r_lo  (rounded toward +inf, <= 0!)
// Also updates *abs_sum_hi with max(|w_min|, |w_max|) * r_hi for outer head-sum slack.
PB64_HD PB64_INLINE bool add_signed_relu_head_bound(
    float z_h,
    float e_h,
    float w_min,
    float w_max,
    float* acc_hi,
    float* abs_sum_hi) noexcept
{
    if (!pb64_is_finite(z_h) || !pb64_is_finite(e_h) ||
        !pb64_is_finite(w_min) || !pb64_is_finite(w_max) || e_h < 0.0f) {
        return false; // caller returns +inf (safe survival)
    }
    if (w_min == 0.0f && w_max == 0.0f) {
        return true;
    }
    const float z_plus  = pb64_f32_next_up(pb64_fadd_rn(z_h, e_h));
    const float z_minus = pb64_f32_next_down(pb64_fsub_rn(z_h, e_h));
    if (!pb64_is_finite(z_plus) || !pb64_is_finite(z_minus)) {
        return false;
    }
    const float r_hi = pb64_fmax(0.0f, z_plus);
    const float r_lo = pb64_fmax(0.0f, z_minus);

    float term_hi = 0.0f;
    if (w_max > 0.0f) {
        if (r_hi > 0.0f) {
            const float prod = pb64_fmul_rn(w_max, r_hi);
            if (!pb64_is_finite(prod)) return false;
            term_hi = pb64_f32_next_up(prod);
        }
    } else if (w_max < 0.0f) {
        if (r_lo > 0.0f) {
            const float prod = pb64_fmul_rn(w_max, r_lo);
            if (!pb64_is_finite(prod)) return false;
            // Negative product rounded up (toward 0): if underflowed to -0.0f, exact UB is 0.0f.
            term_hi = (prod == 0.0f) ? 0.0f : pb64_f32_next_up(prod);
        }
    }

    const float new_acc = pb64_f32_next_up(pb64_fadd_rn(*acc_hi, term_hi));
    if (!pb64_is_finite(new_acc)) return false;
    *acc_hi = new_acc;

    const float max_aw = pb64_fmax(pb64_abs_f32(w_min), pb64_abs_f32(w_max));
    const float mag = pb64_fmul_rn(max_aw, r_hi);
    if (!pb64_is_finite(mag)) return false;
    const float new_abs = pb64_f32_next_up(pb64_fadd_rn(*abs_sum_hi, pb64_f32_next_up_nonneg(mag)));
    if (!pb64_is_finite(new_abs)) return false;
    *abs_sum_hi = new_abs;
    return true;
}

// ============================================================================
// Model #3 Theorem 1.4: Joint-Head Active-Set Ball Bound (H <= 4, signed w_h)
// ----------------------------------------------------------------------------
// For S(q, k) = sum_{h in H+} w_h ReLU(q_h . k) + sum_{h in H-} w_h ReLU(q_h . k)
// over ||k - c||_2 <= R_p:
//   - For every active positive subset s in {0,1}^|H+| and ANY lambda in [0,1]^|H-|:
//       q_eff(s, lambda) = sum_{h in s} w_h q_h + sum_{h in H-} lambda_h w_h q_h
//       sum_{h in s} w_h (q_h . k) + sum_{h in H-} w_h ReLU(q_h . k)
//         <= q_eff(s, lambda) . c + ||q_eff(s, lambda)||_2 * R_p
//   - Singletons |s| == 1 start from exact per-head bound w_h ReLU(z_h + e_h)
//     (zero cross-head slack), so ALL (|H+|, |H-|) splits with H <= 4 require
//     <= 12 combined vectors while covering EVERY non-empty subset s!
//   - Taking min(bound_sep, bound_joint) is strictly 0-FN and cuts median slack
//     by ~30-50% at 0 B extra VRAM. H > 4 falls back cleanly to bound_sep.
// ============================================================================

struct JointHeadComboH4 {
    float   q_eff[kHeadDim];
    float   norm_up;         // Higham-guarded upper bound on exact ||q_eff||_2
    float   coeff[kHeads];   // exact FP32 coeffs: w_h (s), in [w_h, 0] (H-), else 0
    float   abs_c_qnorm_sum; // upper bound on sum_h |coeff[h]| * ||q_h||_2
    float   abs_c_sum;       // upper bound on sum_h |coeff[h]|
    uint8_t s_mask;          // bitmask of active positive heads (non-zero)
    uint8_t l_code;          // 2 bits/head: 0=0, 1=0.5, 2=1.0
    uint8_t pad[2];
};

struct JointHeadCombosH4 {
    JointHeadComboH4 combos[kMaxJointCombos];
    int32_t count;           // 0..12
    uint8_t valid;           // 1 if usable (H <= 4, all finite), 0 => use bound_sep
    uint8_t pos_mask;        // heads with w_h > 0
    uint8_t neg_mask;        // heads with w_h < 0
    uint8_t n_heads;         // 1..4
};

// Shared host/device generator of <= 12 (s_mask, l_code) patterns covering every
// non-empty s subset of H+ (singletons |s| == 1 are seeded by exact per-head bound).
PB64_HD PB64_INLINE void build_joint_head_combo_patterns_h4(
    uint8_t pos_mask,
    uint8_t neg_mask,
    const float* w_m,
    uint8_t* out_s_masks,
    uint8_t* out_l_codes,
    int* out_count) noexcept
{
    int pos_idx[kHeads] = {0, 0, 0, 0};
    int neg_idx[kHeads] = {0, 0, 0, 0};
    int np = 0, nn = 0;
    for (int h = 0; h < kHeads; ++h) {
        if ((pos_mask & static_cast<uint8_t>(1u << h)) != 0u) pos_idx[np++] = h;
        else if ((neg_mask & static_cast<uint8_t>(1u << h)) != 0u) neg_idx[nn++] = h;
    }

    int cnt = 0;
    auto emit = [&](uint8_t sm, uint8_t neg_lc) noexcept {
        if (cnt >= kMaxJointCombos) return;
        uint8_t full_lc = neg_lc;
        for (int h = 0; h < kHeads; ++h) {
            if ((sm & static_cast<uint8_t>(1u << h)) != 0u) {
                full_lc = static_cast<uint8_t>(full_lc | static_cast<uint8_t>(2u << (h * 2)));
            }
        }
        out_s_masks[cnt] = sm;
        out_l_codes[cnt] = full_lc;
        ++cnt;
    };
    auto neg_code_1 = [&](int c0) noexcept -> uint8_t {
        return static_cast<uint8_t>(c0 << (neg_idx[0] * 2));
    };
    auto neg_code_2 = [&](int c0, int c1) noexcept -> uint8_t {
        return static_cast<uint8_t>((c0 << (neg_idx[0] * 2)) | (c1 << (neg_idx[1] * 2)));
    };
    auto neg_code_3 = [&](int c0, int c1, int c2) noexcept -> uint8_t {
        return static_cast<uint8_t>((c0 << (neg_idx[0] * 2)) |
                                    (c1 << (neg_idx[1] * 2)) |
                                    (c2 << (neg_idx[2] * 2)));
    };

    if (np == 0) {
        *out_count = 0;
        return;
    }
    if (np == 4) {
        // 4 singletons exact from bound_sep; 6 pairs + 4 triples + 1 quad = 11 combos.
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                emit(static_cast<uint8_t>((1u << pos_idx[i]) | (1u << pos_idx[j])), 0u);
            }
        }
        for (int skip = 0; skip < 4; ++skip) {
            emit(static_cast<uint8_t>(pos_mask & static_cast<uint8_t>(~(1u << pos_idx[skip]))), 0u);
        }
        emit(pos_mask, 0u);
    } else if (np == 3) {
        const uint8_t s0 = static_cast<uint8_t>(1u << pos_idx[0]);
        const uint8_t s1 = static_cast<uint8_t>(1u << pos_idx[1]);
        const uint8_t s2 = static_cast<uint8_t>(1u << pos_idx[2]);
        const uint8_t p01 = static_cast<uint8_t>(s0 | s1);
        const uint8_t p02 = static_cast<uint8_t>(s0 | s2);
        const uint8_t p12 = static_cast<uint8_t>(s1 | s2);
        if (nn == 1) {
            // 3 (triple: 0,0.5,1) + 6 (pairs: 0,1) + 3 (singletons: 1; 0 free) = 12 combos.
            emit(pos_mask, neg_code_1(0));
            emit(pos_mask, neg_code_1(1));
            emit(pos_mask, neg_code_1(2));
            emit(p01, neg_code_1(0)); emit(p01, neg_code_1(2));
            emit(p02, neg_code_1(0)); emit(p02, neg_code_1(2));
            emit(p12, neg_code_1(0)); emit(p12, neg_code_1(2));
            emit(s0, neg_code_1(2));
            emit(s1, neg_code_1(2));
            emit(s2, neg_code_1(2));
        } else {
            // nn == 0: 3 pairs + 1 triple = 4 combos.
            emit(p01, 0u);
            emit(p02, 0u);
            emit(p12, 0u);
            emit(pos_mask, 0u);
        }
    } else if (np == 2) {
        const uint8_t s0 = static_cast<uint8_t>(1u << pos_idx[0]);
        const uint8_t s1 = static_cast<uint8_t>(1u << pos_idx[1]);
        if (nn == 2) {
            // 5 (pair) + 3 (s0; 00 free) + 3 (s1; 00 free) + 1 (pair half-corner) = 12 combos.
            emit(pos_mask, neg_code_2(0, 0));
            emit(pos_mask, neg_code_2(1, 1));
            emit(pos_mask, neg_code_2(2, 2));
            emit(pos_mask, neg_code_2(2, 0));
            emit(pos_mask, neg_code_2(0, 2));
            emit(s0, neg_code_2(2, 0));
            emit(s0, neg_code_2(0, 2));
            emit(s0, neg_code_2(2, 2));
            emit(s1, neg_code_2(2, 0));
            emit(s1, neg_code_2(0, 2));
            emit(s1, neg_code_2(2, 2));
            const bool n1_stronger = (w_m != nullptr) &&
                (pb64_abs_f32(w_m[neg_idx[1]]) >= pb64_abs_f32(w_m[neg_idx[0]]));
            emit(pos_mask, n1_stronger ? neg_code_2(1, 2) : neg_code_2(2, 1));
        } else if (nn == 1) {
            // 3 (pair: 0,0.5,1) + 2 (s0: 0.5,1) + 2 (s1: 0.5,1) = 7 combos.
            emit(pos_mask, neg_code_1(0));
            emit(pos_mask, neg_code_1(1));
            emit(pos_mask, neg_code_1(2));
            emit(s0, neg_code_1(1)); emit(s0, neg_code_1(2));
            emit(s1, neg_code_1(1)); emit(s1, neg_code_1(2));
        } else {
            emit(pos_mask, 0u);
        }
    } else {
        // np == 1: singleton (0,...,0) is free from exact per-head bound.
        const uint8_t s0 = static_cast<uint8_t>(1u << pos_idx[0]);
        if (nn == 3) {
            // 2 uniform + 3 single-1 + 3 single-0.5 + 3 pair-1 = 11 combos.
            emit(s0, neg_code_3(1, 1, 1));
            emit(s0, neg_code_3(2, 2, 2));
            emit(s0, neg_code_3(2, 0, 0));
            emit(s0, neg_code_3(0, 2, 0));
            emit(s0, neg_code_3(0, 0, 2));
            emit(s0, neg_code_3(1, 0, 0));
            emit(s0, neg_code_3(0, 1, 0));
            emit(s0, neg_code_3(0, 0, 1));
            emit(s0, neg_code_3(2, 2, 0));
            emit(s0, neg_code_3(2, 0, 2));
            emit(s0, neg_code_3(0, 2, 2));
        } else if (nn == 2) {
            for (int c0 = 0; c0 <= 2; ++c0) {
                for (int c1 = 0; c1 <= 2; ++c1) {
                    if (c0 == 0 && c1 == 0) continue;
                    emit(s0, neg_code_2(c0, c1));
                }
            }
        } else if (nn == 1) {
            emit(s0, neg_code_1(1));
            emit(s0, neg_code_1(2));
        }
    }
    *out_count = cnt;
}

PB64_HD PB64_INLINE float pb64_coeff_from_lcode(uint8_t l_code, int h, float w_h) noexcept {
    const uint32_t c = (static_cast<uint32_t>(l_code) >> (h * 2)) & 3u;
    if (c == 2u) return w_h;
    if (c == 1u) return pb64_fmul_rn(0.5f, w_h);
    return 0.0f;
}

// Precompute ONCE per query m the <= 12 combined query vectors q_eff(s, lambda)
// and Higham-guarded upward-safe L2 norms ||q_eff||_2^up (for H <= 4, signed w_h).
// Returns true iff valid (H <= 4 and all finite); false => fall back to bound_sep.
PB64_HD PB64_INLINE bool build_joint_head_combos_h4(
    const float* q_mh,     // [n_heads * 128]
    const float* w_m,      // [n_heads] (signed!)
    const float* q_norms,  // [n_heads] optional (nullptr computes inline)
    int n_heads,
    JointHeadCombosH4* out) noexcept
{
    out->count = 0;
    out->valid = 0u;
    out->pos_mask = 0u;
    out->neg_mask = 0u;
    out->n_heads = 0u;

    if (q_mh == nullptr || w_m == nullptr || n_heads <= 0 || n_heads > kHeads) {
        return false;
    }

    float local_qn[kHeads] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t pos_mask = 0u;
    uint8_t neg_mask = 0u;
    for (int h = 0; h < n_heads; ++h) {
        const float wh = w_m[h];
        if (!pb64_is_finite(wh)) return false;
        const float qn = (q_norms != nullptr)
            ? q_norms[h]
            : l2_norm_upper_d128_f32(q_mh + static_cast<size_t>(h) * kHeadDim);
        if (!pb64_is_finite(qn) || qn < 0.0f) return false;
        local_qn[h] = qn;
        if (wh > 0.0f) pos_mask = static_cast<uint8_t>(pos_mask | static_cast<uint8_t>(1u << h));
        else if (wh < 0.0f) neg_mask = static_cast<uint8_t>(neg_mask | static_cast<uint8_t>(1u << h));
    }

    out->pos_mask = pos_mask;
    out->neg_mask = neg_mask;
    out->n_heads = static_cast<uint8_t>(n_heads);

    uint8_t s_masks[kMaxJointCombos];
    uint8_t l_codes[kMaxJointCombos];
    int cnt = 0;
    build_joint_head_combo_patterns_h4(pos_mask, neg_mask, w_m, s_masks, l_codes, &cnt);

    for (int j = 0; j < cnt; ++j) {
        JointHeadComboH4& cb = out->combos[j];
        cb.s_mask = s_masks[j];
        cb.l_code = l_codes[j];
        cb.pad[0] = cb.pad[1] = 0u;

        float abs_c_qn = 0.0f;
        float abs_c = 0.0f;
        for (int h = 0; h < kHeads; ++h) {
            const float ch = (h < n_heads) ? pb64_coeff_from_lcode(cb.l_code, h, w_m[h]) : 0.0f;
            cb.coeff[h] = ch;
            const float ach = pb64_abs_f32(ch);
            abs_c = pb64_f32_next_up_nonneg(pb64_fadd_rn(abs_c, ach));
            abs_c_qn = pb64_f32_next_up_nonneg(
                pb64_fadd_rn(abs_c_qn, pb64_f32_next_up_nonneg(pb64_fmul_rn(ach, local_qn[h]))));
        }
        if (!pb64_is_finite(abs_c) || !pb64_is_finite(abs_c_qn)) return false;
        cb.abs_c_sum = abs_c;
        cb.abs_c_qnorm_sum = abs_c_qn;

        for (int d = 0; d < kHeadDim; ++d) {
            float acc = 0.0f;
            for (int h = 0; h < n_heads; ++h) {
                if (cb.coeff[h] != 0.0f) {
                    acc = pb64_fma_rn(cb.coeff[h], q_mh[static_cast<size_t>(h) * kHeadDim + d], acc);
                }
            }
            if (!pb64_is_finite(acc)) return false;
            cb.q_eff[d] = acc;
        }
        const float n_hat = l2_norm_upper_d128_f32(cb.q_eff);
        if (!pb64_is_finite(n_hat)) return false;
        const float q_err = pb64_f32_next_up_nonneg(
            pb64_fadd_rn(pb64_fmul_rn(kJointQErrFactor, abs_c_qn),
                         pb64_fmul_rn(pb64_fmax(1.0f, abs_c), kSubFloor128)));
        const float n_up = pb64_f32_next_up_nonneg(pb64_fadd_rn(n_hat, q_err));
        if (!pb64_is_finite(n_up)) return false;
        cb.norm_up = n_up;
    }

    out->count = cnt;
    out->valid = 1u;
    return true;
}

// Evaluate certified 0-FN joint-head upper bound given precomputed z_h = q_h . c_p
// and precomputed JointHeadCombosH4 (or returns +inf if invalid/overflow).
PB64_HD PB64_INLINE float eval_joint_head_bound_from_z_h4(
    const JointHeadCombosH4& jc,
    const float* z,        // [n_heads]
    const float* q_norms,  // [n_heads]
    const float* w_m,      // [n_heads]
    float r_p,
    float c_norm_up,
    float max_k_norm) noexcept
{
    if (jc.valid == 0u || jc.n_heads == 0u || jc.n_heads > kHeads ||
        !pb64_is_finite(r_p) || !pb64_is_finite(c_norm_up) || !pb64_is_finite(max_k_norm) ||
        r_p < 0.0f) {
        return pb64_pos_inf();
    }
    const int nh = static_cast<int>(jc.n_heads);
    if (jc.pos_mask == 0u) {
        return 0.0f; // All weights <= 0 => S(q, k) <= 0 identically (min with bound_sep keeps < 0 too).
    }

    const float h_err_factor = head_sum_err_factor(nh);

    // u_s[sm] holds certified upper bound for active positive set sm in {0..15}.
    float u_s[16];
    for (int sm = 0; sm < 16; ++sm) u_s[sm] = pb64_pos_inf();

    // s == 0: sum_{h in H-} w_h * ReLU(z_h - e_h) <= 0.
    {
        float acc_neg = 0.0f;
        float abs_neg = 0.0f;
        bool ok = true;
        for (int h = 0; h < nh; ++h) {
            if ((jc.neg_mask & static_cast<uint8_t>(1u << h)) == 0u) continue;
            const float qn = q_norms[h];
            const float e_rad = pb64_f32_next_up_nonneg(pb64_fmul_rn(qn, r_p));
            const float e_fp = pb64_f32_next_up_nonneg(
                pb64_fadd_rn(pb64_fmul_rn(kDotFpErrFactor128, pb64_fmul_rn(qn, max_k_norm)), kSubFloor256));
            const float e_h = pb64_f32_next_up_nonneg(pb64_fadd_rn(e_rad, e_fp));
            if (!add_signed_relu_head_bound(z[h], e_h, w_m[h], w_m[h], &acc_neg, &abs_neg)) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            u_s[0] = 0.0f;
        } else {
            const float h_err = pb64_f32_next_up_nonneg(pb64_fmul_rn(h_err_factor, abs_neg));
            const float tot = pb64_f32_next_up(pb64_fadd_rn(acc_neg, h_err));
            u_s[0] = (!pb64_is_finite(tot) || tot > 0.0f) ? 0.0f : tot;
        }
    }

    // Seed singletons |s| == 1 with exact per-head upper bound (lambda == 0).
    for (int h = 0; h < nh; ++h) {
        if ((jc.pos_mask & static_cast<uint8_t>(1u << h)) == 0u) continue;
        const float qn = q_norms[h];
        const float e_rad = pb64_f32_next_up_nonneg(pb64_fmul_rn(qn, r_p));
        const float e_fp = pb64_f32_next_up_nonneg(
            pb64_fadd_rn(pb64_fmul_rn(kDotFpErrFactor128, pb64_fmul_rn(qn, max_k_norm)), kSubFloor256));
        const float e_h = pb64_f32_next_up_nonneg(pb64_fadd_rn(e_rad, e_fp));
        float acc_s = 0.0f, abs_s = 0.0f;
        if (add_signed_relu_head_bound(z[h], e_h, w_m[h], w_m[h], &acc_s, &abs_s)) {
            const float h_err = pb64_f32_next_up_nonneg(pb64_fmul_rn(h_err_factor, abs_s));
            const float tot = pb64_f32_next_up(pb64_fadd_rn(acc_s, h_err));
            if (pb64_is_finite(tot)) u_s[1u << h] = tot;
        }
    }

    // Refine every covered subset s by taking min over its (s, lambda) combos.
    for (int j = 0; j < jc.count; ++j) {
        const JointHeadComboH4& cb = jc.combos[j];
        float z_eff = 0.0f;
        float z_abs = 0.0f;
        for (int h = 0; h < nh; ++h) {
            const float ch = cb.coeff[h];
            if (ch == 0.0f) continue;
            if (!pb64_is_finite(z[h])) return pb64_pos_inf();
            z_eff = pb64_fma_rn(ch, z[h], z_eff);
            z_abs = pb64_fma_rn(pb64_abs_f32(ch), pb64_abs_f32(z[h]), z_abs);
        }
        if (!pb64_is_finite(z_eff) || !pb64_is_finite(z_abs)) continue;
        const float e_rad = pb64_f32_next_up_nonneg(pb64_fmul_rn(cb.norm_up, r_p));
        (void)c_norm_up;
        const float e_dot = pb64_f32_next_up_nonneg(pb64_fma_rn(
            kDotFpErrFactor128, pb64_fmul_rn(cb.abs_c_qnorm_sum, max_k_norm),
            pb64_fmul_rn(pb64_fmax(1.0f, cb.abs_c_sum), kSubFloor256)));
        const float e_comb = pb64_f32_next_up_nonneg(pb64_fmul_rn(h_err_factor, z_abs));
        const float e_tot = pb64_f32_next_up_nonneg(pb64_fadd_rn(e_dot, e_comb));
        const float ub_j = pb64_f32_next_up(
            pb64_fadd_rn(pb64_f32_next_up(pb64_fadd_rn(z_eff, e_rad)), e_tot));
        if (pb64_is_finite(ub_j) && ub_j < u_s[cb.s_mask]) {
            u_s[cb.s_mask] = ub_j;
        }
    }

    // Take max over ALL subsets s subseteq H+.
    float best_max = u_s[0];
    for (uint8_t sm = 1u; sm < 16u; ++sm) {
        if ((sm & jc.pos_mask) != sm) continue;
        if (!pb64_is_finite(u_s[sm])) return pb64_pos_inf();
        if (u_s[sm] > best_max) best_max = u_s[sm];
    }
    return best_max;
}

// Separable per-head 0-FN upper bound U_sep(q, page) for any n_heads >= 1.
// Returns +inf whenever vaulted_inf, non-finite inputs, or FP overflow occur.
PB64_HD PB64_INLINE float page_balsa64_upper_bound_sep_f32(
    const PageBalsa64Entry& entry,
    const float* q_mh,     // [n_heads * 128]
    const float* w_m,      // [n_heads] (signed!)
    const float* q_norms,  // [n_heads] upper-bounded ||q_h||_2^up (optional nullptr computes inline)
    int n_heads = kHeads) noexcept
{
    const int cnt = page_balsa64_count(entry);
    if (page_balsa64_is_vaulted(entry)) {
        return pb64_pos_inf();
    }
    if (cnt <= 0) {
        return pb64_neg_inf();
    }
    if ((entry.radius_f16 & 0x8000u) != 0u || (entry.radius_f16 & 0x7C00u) == 0x7C00u) {
        return pb64_pos_inf();
    }
    const float r_p = fp16_bits_to_f32(entry.radius_f16);
    if (!pb64_is_finite(r_p) || r_p < 0.0f) {
        return pb64_pos_inf();
    }

    float c_p[kHeadDim];
    float c_norm_sq = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        const float cd = fp16_bits_to_f32(entry.centroid_f16[d]);
        if (!pb64_is_finite(cd)) {
            return pb64_pos_inf();
        }
        c_p[d] = cd;
        c_norm_sq = pb64_fma_rn(cd, cd, c_norm_sq);
    }
    if (!pb64_is_finite(c_norm_sq)) {
        return pb64_pos_inf();
    }
    const float c_norm_up = (c_norm_sq == 0.0f) ? 0.0f :
        pb64_f32_next_up_nonneg(pb64_fmul_rn(
            pb64_fsqrt_rn(pb64_fadd_rn(c_norm_sq, kSubFloor128)),
            pb64_fadd_rn(1.0f, kRadiusRelSlack)));
    const float max_k_norm = pb64_f32_next_up_nonneg(pb64_fadd_rn(c_norm_up, r_p));
    if (!pb64_is_finite(max_k_norm)) {
        return pb64_pos_inf();
    }

    float acc_hi = 0.0f;
    float abs_sum_hi = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float wh = w_m[h];
        if (!pb64_is_finite(wh)) return pb64_pos_inf();
        if (wh == 0.0f) continue;

        const float* qh = q_mh + static_cast<size_t>(h) * kHeadDim;
        const float qn = (q_norms != nullptr) ? q_norms[h] : l2_norm_upper_d128_f32(qh);
        if (!pb64_is_finite(qn) || qn < 0.0f) return pb64_pos_inf();

        float z_h = 0.0f;
        for (int d = 0; d < kHeadDim; ++d) {
            z_h = pb64_fma_rn(qh[d], c_p[d], z_h);
        }
        const float e_rad = pb64_f32_next_up_nonneg(pb64_fmul_rn(qn, r_p));
        const float e_fp  = pb64_f32_next_up_nonneg(
            pb64_fadd_rn(pb64_fmul_rn(kDotFpErrFactor128, pb64_fmul_rn(qn, max_k_norm)), kSubFloor256));
        const float e_h = pb64_f32_next_up_nonneg(pb64_fadd_rn(e_rad, e_fp));
        if (!add_signed_relu_head_bound(z_h, e_h, wh, wh, &acc_hi, &abs_sum_hi)) {
            return pb64_pos_inf();
        }
    }

    if (abs_sum_hi == 0.0f) {
        return 0.0f;
    }
    const float h_err = pb64_f32_next_up_nonneg(
        pb64_fmul_rn(head_sum_err_factor(n_heads), abs_sum_hi));
    const float total_hi = pb64_f32_next_up(pb64_fadd_rn(acc_hi, h_err));
    return pb64_is_finite(total_hi) ? total_hi : pb64_pos_inf();
}

// Certified 0-FN Joint-Head Active-Set Ball Bound U_joint(q, page) for n_heads <= 4.
// Falls back to +inf for n_heads > 4 (so min(bound_sep, bound_joint) == bound_sep).
PB64_HD PB64_INLINE float page_balsa64_upper_bound_joint_f32(
    const PageBalsa64Entry& entry,
    const float* q_mh,
    const float* w_m,
    const float* q_norms,
    const JointHeadCombosH4& jc,
    int n_heads = kHeads) noexcept
{
    if (n_heads <= 0 || n_heads > kHeads || jc.valid == 0u) {
        return pb64_pos_inf();
    }
    const int cnt = page_balsa64_count(entry);
    if (page_balsa64_is_vaulted(entry)) return pb64_pos_inf();
    if (cnt <= 0) return pb64_neg_inf();
    if ((entry.radius_f16 & 0x8000u) != 0u || (entry.radius_f16 & 0x7C00u) == 0x7C00u) {
        return pb64_pos_inf();
    }
    const float r_p = fp16_bits_to_f32(entry.radius_f16);
    if (!pb64_is_finite(r_p) || r_p < 0.0f) return pb64_pos_inf();

    float c_p[kHeadDim];
    float c_norm_sq = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        const float cd = fp16_bits_to_f32(entry.centroid_f16[d]);
        if (!pb64_is_finite(cd)) return pb64_pos_inf();
        c_p[d] = cd;
        c_norm_sq = pb64_fma_rn(cd, cd, c_norm_sq);
    }
    if (!pb64_is_finite(c_norm_sq)) return pb64_pos_inf();
    const float c_norm_up = (c_norm_sq == 0.0f) ? 0.0f :
        pb64_f32_next_up_nonneg(pb64_fmul_rn(
            pb64_fsqrt_rn(pb64_fadd_rn(c_norm_sq, kSubFloor128)),
            pb64_fadd_rn(1.0f, kRadiusRelSlack)));
    const float max_k_norm = pb64_f32_next_up_nonneg(pb64_fadd_rn(c_norm_up, r_p));
    if (!pb64_is_finite(max_k_norm)) return pb64_pos_inf();

    float local_qn[kHeads] = {0.0f, 0.0f, 0.0f, 0.0f};
    float z[kHeads] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q_mh + static_cast<size_t>(h) * kHeadDim;
        const float qn = (q_norms != nullptr) ? q_norms[h] : l2_norm_upper_d128_f32(qh);
        if (!pb64_is_finite(qn) || qn < 0.0f) return pb64_pos_inf();
        local_qn[h] = qn;
        float z_h = 0.0f;
        for (int d = 0; d < kHeadDim; ++d) {
            z_h = pb64_fma_rn(qh[d], c_p[d], z_h);
        }
        z[h] = z_h;
    }
    return eval_joint_head_bound_from_z_h4(jc, z, local_qn, w_m, r_p, c_norm_up, max_k_norm);
}

// Certified 0-FN upper bound U_page(q, page) = min(U_sep, U_joint) for H <= 4
// (falls back cleanly to U_sep for H > 4).
// Returns +inf whenever vaulted_inf, non-finite inputs, or FP overflow occur.
PB64_HD PB64_INLINE float page_balsa64_upper_bound_f32(
    const PageBalsa64Entry& entry,
    const float* q_mh,     // [n_heads * 128]
    const float* w_m,      // [n_heads] (signed!)
    const float* q_norms,  // [n_heads] upper-bounded ||q_h||_2^up (optional nullptr computes inline)
    int n_heads = kHeads) noexcept
{
    const float u_sep = page_balsa64_upper_bound_sep_f32(entry, q_mh, w_m, q_norms, n_heads);
    if (n_heads <= 0 || n_heads > kHeads || !pb64_is_finite(u_sep)) {
        return u_sep;
    }
    const int cnt = page_balsa64_count(entry);
    if (page_balsa64_is_vaulted(entry) || cnt <= 0) {
        return u_sep;
    }
    if ((entry.radius_f16 & 0x8000u) != 0u || (entry.radius_f16 & 0x7C00u) == 0x7C00u) {
        return u_sep;
    }
    const float r_p = fp16_bits_to_f32(entry.radius_f16);
    if (!pb64_is_finite(r_p) || r_p < 0.0f) return u_sep;

    float c_p[kHeadDim];
    float c_norm_sq = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        const float cd = fp16_bits_to_f32(entry.centroid_f16[d]);
        if (!pb64_is_finite(cd)) return u_sep;
        c_p[d] = cd;
        c_norm_sq = pb64_fma_rn(cd, cd, c_norm_sq);
    }
    if (!pb64_is_finite(c_norm_sq)) return u_sep;
    const float c_norm_up = (c_norm_sq == 0.0f) ? 0.0f :
        pb64_f32_next_up_nonneg(pb64_fmul_rn(
            pb64_fsqrt_rn(pb64_fadd_rn(c_norm_sq, kSubFloor128)),
            pb64_fadd_rn(1.0f, kRadiusRelSlack)));
    const float max_k_norm = pb64_f32_next_up_nonneg(pb64_fadd_rn(c_norm_up, r_p));
    if (!pb64_is_finite(max_k_norm)) return u_sep;

    float local_qn[kHeads] = {0.0f, 0.0f, 0.0f, 0.0f};
    float z[kHeads] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q_mh + static_cast<size_t>(h) * kHeadDim;
        const float qn = (q_norms != nullptr) ? q_norms[h] : l2_norm_upper_d128_f32(qh);
        if (!pb64_is_finite(qn) || qn < 0.0f) return u_sep;
        local_qn[h] = qn;
        float z_h = 0.0f;
        for (int d = 0; d < kHeadDim; ++d) {
            z_h = pb64_fma_rn(qh[d], c_p[d], z_h);
        }
        z[h] = z_h;
    }

    JointHeadCombosH4 jc{};
    if (!build_joint_head_combos_h4(q_mh, w_m, local_qn, n_heads, &jc)) {
        return u_sep;
    }
    const float u_joint = eval_joint_head_bound_from_z_h4(
        jc, z, local_qn, w_m, r_p, c_norm_up, max_k_norm);
    return (u_joint < u_sep) ? u_joint : u_sep;
}

// Certified 0-FN Dual-Page-BALSA upper bound U_dual(Q_chunk, K_page).
// Bound B: |q_{m,h} . k_t - c_{Q,h} . c_p| <= max_q_norm[h] * R_p + radius_q[h] * ||c_p||_2.
PB64_HD PB64_INLINE float dual_page_balsa64_upper_bound_f32(
    const PageBalsa64Entry& entry,
    const DualPageBalsaQueryEnvelope& qenv) noexcept
{
    const int cnt = page_balsa64_count(entry);
    if (qenv.q_vaulted != 0 || page_balsa64_is_vaulted(entry)) {
        return pb64_pos_inf();
    }
    if (cnt <= 0) {
        return pb64_neg_inf();
    }
    if ((entry.radius_f16 & 0x8000u) != 0u || (entry.radius_f16 & 0x7C00u) == 0x7C00u) {
        return pb64_pos_inf();
    }
    const float r_p = fp16_bits_to_f32(entry.radius_f16);
    if (!pb64_is_finite(r_p) || r_p < 0.0f) {
        return pb64_pos_inf();
    }
    const int nh = qenv.n_heads;
    if (nh <= 0 || nh > kHeads) {
        return pb64_pos_inf();
    }

    float c_p[kHeadDim];
    float c_norm_sq = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        const float cd = fp16_bits_to_f32(entry.centroid_f16[d]);
        if (!pb64_is_finite(cd)) return pb64_pos_inf();
        c_p[d] = cd;
        c_norm_sq = pb64_fma_rn(cd, cd, c_norm_sq);
    }
    if (!pb64_is_finite(c_norm_sq)) return pb64_pos_inf();
    const float c_norm_up = (c_norm_sq == 0.0f) ? 0.0f :
        pb64_f32_next_up_nonneg(pb64_fmul_rn(
            pb64_fsqrt_rn(pb64_fadd_rn(c_norm_sq, kSubFloor128)),
            pb64_fadd_rn(1.0f, kRadiusRelSlack)));
    const float max_k_norm = pb64_f32_next_up_nonneg(pb64_fadd_rn(c_norm_up, r_p));
    if (!pb64_is_finite(max_k_norm)) return pb64_pos_inf();

    float acc_hi = 0.0f;
    float abs_sum_hi = 0.0f;
    for (int h = 0; h < nh; ++h) {
        const float w_lo = qenv.w_min[h];
        const float w_hi = qenv.w_max[h];
        const float r_q  = qenv.radius_q[h];
        const float n_q  = qenv.max_q_norm[h];
        if (!pb64_is_finite(w_lo) || !pb64_is_finite(w_hi) ||
            !pb64_is_finite(r_q) || !pb64_is_finite(n_q) ||
            r_q < 0.0f || n_q < 0.0f || w_lo > w_hi) {
            return pb64_pos_inf();
        }
        if (w_lo == 0.0f && w_hi == 0.0f) continue;

        float z_h = 0.0f;
        for (int d = 0; d < kHeadDim; ++d) {
            z_h = pb64_fma_rn(qenv.centroid_q[h][d], c_p[d], z_h);
        }
        const float e_kr = pb64_f32_next_up_nonneg(pb64_fmul_rn(n_q, r_p));
        const float e_qr = pb64_f32_next_up_nonneg(pb64_fmul_rn(r_q, c_norm_up));
        const float e_fp = pb64_f32_next_up_nonneg(
            pb64_fadd_rn(pb64_fmul_rn(kDotFpErrFactor128, pb64_fmul_rn(n_q, max_k_norm)), kSubFloor256));
        const float e_h = pb64_f32_next_up_nonneg(pb64_fadd_rn(pb64_fadd_rn(e_kr, e_qr), e_fp));
        if (!add_signed_relu_head_bound(z_h, e_h, w_lo, w_hi, &acc_hi, &abs_sum_hi)) {
            return pb64_pos_inf();
        }
    }

    if (abs_sum_hi == 0.0f) {
        return 0.0f;
    }
    const float h_err = pb64_f32_next_up_nonneg(
        pb64_fmul_rn(head_sum_err_factor(nh), abs_sum_hi));
    const float total_hi = pb64_f32_next_up(pb64_fadd_rn(acc_hi, h_err));
    return pb64_is_finite(total_hi) ? total_hi : pb64_pos_inf();
}

// ----------------------------------------------------------------------------
// Host Reference Builders & Cross-Layer Warm-Start tau_k Helper
// ----------------------------------------------------------------------------

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

// Build one PageBalsa64Entry on host from exact decoded keys (count in 0..64).
// Also returns optional eps_c (||c_f32 - c_f16||_2^up) and r_f32 for diagnostics.
inline PageBalsa64Entry build_page_balsa64_entry_cpu(
    const uint8_t* key_cache_bytes,
    KeyFormat fmt,
    int page_start_pos,
    int count,
    float* out_eps_c = nullptr,
    float* out_r_f32 = nullptr) noexcept
{
    PageBalsa64Entry e{};
    if (out_eps_c) *out_eps_c = 0.0f;
    if (out_r_f32) *out_r_f32 = 0.0f;

    if (key_cache_bytes == nullptr || count <= 0) {
        e.radius_f16 = 0u;
        e.flags_and_count = page_balsa64_pack_meta(0, false);
        return e;
    }
    const int n = (count > kPageSize) ? kPageSize : count;
    const size_t stride = key_row_bytes(fmt);
    const float inv_n = 1.0f / static_cast<float>(n);

    float c_f32[kHeadDim] = {};
    float c_f16[kHeadDim] = {};
    bool vaulted = false;

    for (int i = 0; i < n; ++i) {
        const uint8_t* row = key_cache_bytes + static_cast<size_t>(page_start_pos + i) * stride;
        for (int d = 0; d < kHeadDim; ++d) {
            const float v = decode_key_coord(row, fmt, d);
            if (!pb64_is_finite(v)) {
                vaulted = true;
            } else {
                c_f32[d] = pb64_fma_rn(v, inv_n, c_f32[d]);
            }
        }
    }
    if (!vaulted) {
        for (int d = 0; d < kHeadDim; ++d) {
            if (!pb64_is_finite(c_f32[d])) {
                vaulted = true;
                break;
            }
            const uint16_t h = f32_to_fp16_rn_bits(c_f32[d]);
            const float cf = fp16_bits_to_f32(h);
            if (!pb64_is_finite(cf)) {
                vaulted = true;
                break;
            }
            e.centroid_f16[d] = h;
            c_f16[d] = cf;
        }
    }

    if (vaulted) {
        e.radius_f16 = kFp16PosInfBits;
        e.flags_and_count = page_balsa64_pack_meta(n, true);
        if (out_eps_c) *out_eps_c = pb64_pos_inf();
        if (out_r_f32) *out_r_f32 = pb64_pos_inf();
        return e;
    }

    float max_r_direct = 0.0f;
    float max_r_f32 = 0.0f;
    float kv[kHeadDim];
    for (int i = 0; i < n; ++i) {
        const uint8_t* row = key_cache_bytes + static_cast<size_t>(page_start_pos + i) * stride;
        for (int d = 0; d < kHeadDim; ++d) {
            kv[d] = decode_key_coord(row, fmt, d);
        }
        const float rd = l2_dist_upper_d128_f32(kv, c_f16);
        if (rd > max_r_direct) max_r_direct = rd;
        if (out_r_f32 != nullptr) {
            const float rf = l2_dist_upper_d128_f32(kv, c_f32);
            if (rf > max_r_f32) max_r_f32 = rf;
        }
    }
    if (out_eps_c) *out_eps_c = l2_dist_upper_d128_f32(c_f32, c_f16);
    if (out_r_f32) *out_r_f32 = max_r_f32;

    if (!pb64_is_finite(max_r_direct) || max_r_direct > kFp16MaxFinite) {
        e.radius_f16 = kFp16PosInfBits;
        e.flags_and_count = page_balsa64_pack_meta(n, true);
    } else {
        const uint16_t rh = f32_to_fp16_ceil(max_r_direct);
        const bool inf_out = (rh == kFp16PosInfBits);
        e.radius_f16 = rh;
        e.flags_and_count = page_balsa64_pack_meta(n, inf_out);
    }
    return e;
}

// Build a DualPageBalsaQueryEnvelope on host from M_Q queries [m][h][128] and signed weights [m][h].
inline DualPageBalsaQueryEnvelope build_dual_page_query_envelope_cpu(
    const float* q_chunk,       // [m_q * n_heads * 128]
    const float* w_chunk,       // [m_q * n_heads]
    const float* tau_init_rows, // [m_q] (optional nullptr => inactive)
    const int32_t* tau_active,  // [m_q] (optional nullptr => inactive)
    int m_q,
    int n_heads,
    int past_len,
    int q_start,
    int topk = kDefaultTopK) noexcept
{
    DualPageBalsaQueryEnvelope env{};
    env.tau_min = pb64_neg_inf();
    env.active = 0;
    env.q_vaulted = 0;
    env.causal_end_pos = past_len + q_start + (m_q > 0 ? m_q : 0);
    env.n_heads = n_heads;

    if (q_chunk == nullptr || w_chunk == nullptr || m_q <= 0 || n_heads <= 0 || n_heads > kHeads) {
        env.q_vaulted = 1;
        return env;
    }

    const float inv_m = 1.0f / static_cast<float>(m_q);
    for (int h = 0; h < n_heads; ++h) {
        env.w_min[h] = pb64_pos_inf();
        env.w_max[h] = pb64_neg_inf();
    }

    for (int m = 0; m < m_q; ++m) {
        for (int h = 0; h < n_heads; ++h) {
            const float w = w_chunk[static_cast<size_t>(m) * n_heads + h];
            if (!pb64_is_finite(w)) {
                env.q_vaulted = 1;
            } else {
                if (w < env.w_min[h]) env.w_min[h] = w;
                if (w > env.w_max[h]) env.w_max[h] = w;
            }
            const float* qmh = q_chunk + (static_cast<size_t>(m) * n_heads + h) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) {
                const float v = qmh[d];
                if (!pb64_is_finite(v)) {
                    env.q_vaulted = 1;
                } else {
                    env.centroid_q[h][d] = pb64_fma_rn(v, inv_m, env.centroid_q[h][d]);
                }
            }
        }
    }
    for (int h = 0; h < n_heads; ++h) {
        for (int d = 0; d < kHeadDim; ++d) {
            if (!pb64_is_finite(env.centroid_q[h][d])) env.q_vaulted = 1;
        }
    }

    if (env.q_vaulted == 0) {
        for (int h = 0; h < n_heads; ++h) {
            float max_r = 0.0f;
            float max_n = 0.0f;
            for (int m = 0; m < m_q; ++m) {
                const float* qmh = q_chunk + (static_cast<size_t>(m) * n_heads + h) * kHeadDim;
                const float r = l2_dist_upper_d128_f32(qmh, env.centroid_q[h]);
                const float n = l2_norm_upper_d128_f32(qmh);
                if (!pb64_is_finite(r) || !pb64_is_finite(n)) {
                    env.q_vaulted = 1;
                    break;
                }
                if (r > max_r) max_r = r;
                if (n > max_n) max_n = n;
            }
            env.radius_q[h] = max_r;
            env.max_q_norm[h] = max_n;
        }
    }

    // Active threshold is min_{m in chunk} tau_init[m]; any dense/inactive row disables pruning.
    bool all_active = (tau_init_rows != nullptr && tau_active != nullptr);
    float tau_min = pb64_pos_inf();
    for (int m = 0; m < m_q && all_active; ++m) {
        const int seq_len_m = past_len + q_start + m + 1;
        if (seq_len_m <= topk || tau_active[m] == 0 || pb64_is_nan(tau_init_rows[m])) {
            all_active = false;
            break;
        }
        if (tau_init_rows[m] < tau_min) {
            tau_min = tau_init_rows[m];
        }
    }
    if (all_active && pb64_is_finite(tau_min)) {
        env.tau_min = tau_min;
        env.active = 1;
    } else {
        env.tau_min = pb64_neg_inf();
        env.active = 0;
    }
    return env;
}

// Cross-Layer Warm-Start tau_k seeder (CPU reference & verification helper).
// Evaluates exact layer-l scores on the deduplicated union of:
//   1. prev_layer_topk[0..prev_topk_count-1] (layer l-1's top-2048)
//   2. local window [max(0, seq_len - local_window), seq_len)
//   3. sink window  [0, min(sink_window, seq_len))
// Theorem: Because all evaluated indices are DISTINCT valid causal tokens,
// if unique_count >= topk then tau_init <= tau_k* (0 False Negatives!).
inline CrossLayerWarmStartResult compute_cross_layer_warm_start_cpu(
    const uint8_t* key_cache_bytes,
    KeyFormat fmt,
    int seq_len,
    const float* q_mh,
    const float* w_m,
    const int32_t* prev_layer_topk,
    int prev_topk_count,
    int topk = kDefaultTopK,
    int local_window = kDefaultWarmLocal,
    int sink_window = kDefaultWarmSink,
    int n_heads = kHeads,
    bool apply_fp_guard = true)
{
    CrossLayerWarmStartResult res{};
    if (key_cache_bytes == nullptr || q_mh == nullptr || w_m == nullptr ||
        topk <= 0 || seq_len <= topk || n_heads <= 0) {
        return res;
    }

    const size_t cap = static_cast<size_t>(prev_topk_count > 0 ? prev_topk_count : 0) +
                       static_cast<size_t>(local_window > 0 ? local_window : 0) +
                       static_cast<size_t>(sink_window > 0 ? sink_window : 0);
    std::vector<int32_t> cands;
    cands.reserve(cap);

    int32_t raw_pushed = 0;
    auto push_if_valid = [&](int32_t idx) {
        ++raw_pushed;
        if (idx >= 0 && idx < seq_len) {
            cands.push_back(idx);
        }
    };
    if (prev_layer_topk != nullptr && prev_topk_count > 0) {
        for (int i = 0; i < prev_topk_count; ++i) {
            push_if_valid(prev_layer_topk[i]);
        }
    }
    const int loc_start = (local_window > 0 && seq_len > local_window) ? (seq_len - local_window) : 0;
    if (local_window > 0) {
        for (int i = loc_start; i < seq_len; ++i) {
            push_if_valid(i);
        }
    }
    const int snk_end = (sink_window > 0) ? ((sink_window < seq_len) ? sink_window : seq_len) : 0;
    for (int i = 0; i < snk_end; ++i) {
        push_if_valid(i);
    }

    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
    res.unique_count = static_cast<int32_t>(cands.size());
    res.dropped_dups = raw_pushed - res.unique_count;

    if (res.unique_count < topk) {
        return res; // active = 0, tau_init = -inf (safe full scan)
    }

    const size_t stride = key_row_bytes(fmt);
    std::vector<float> scores(static_cast<size_t>(res.unique_count));
    for (int h = 0; h < n_heads; ++h) {
        if (!pb64_is_finite(w_m[h])) return res;
        for (int d = 0; d < kHeadDim; ++d) {
            if (!pb64_is_finite(q_mh[static_cast<size_t>(h) * kHeadDim + d])) return res;
        }
    }
    float kv[kHeadDim];
    float max_abs_s = 0.0f;
    for (int i = 0; i < res.unique_count; ++i) {
        const uint8_t* row = key_cache_bytes + static_cast<size_t>(cands[i]) * stride;
        for (int d = 0; d < kHeadDim; ++d) {
            kv[d] = decode_key_coord(row, fmt, d);
            if (!pb64_is_finite(kv[d])) {
                return res; // non-finite candidate key => stay conservative (active = 0)
            }
        }
        const float s = core_v6_exact_score_f32(q_mh, w_m, kv, n_heads);
        if (!pb64_is_finite(s)) {
            return res; // non-finite seed score => stay conservative (active = 0)
        }
        scores[static_cast<size_t>(i)] = s;
        const float as = pb64_abs_f32(s);
        if (as > max_abs_s) max_abs_s = as;
    }

    // K-th largest score (0-indexed position topk - 1 in descending order).
    const size_t k_pos = static_cast<size_t>(topk - 1);
    std::nth_element(scores.begin(), scores.begin() + static_cast<std::ptrdiff_t>(k_pos),
                     scores.end(), std::greater<float>());
    const float tau_raw = scores[k_pos];
    res.tau_raw_kth = tau_raw;

    if (apply_fp_guard) {
        // Guard against minor FP32 reduction-order differences across scoring kernels.
        const float guard = pb64_f32_next_up_nonneg(
            pb64_fadd_rn(pb64_fmul_rn(kWarmStartRelGuard, max_abs_s), kSubFloor256));
        res.tau_init = pb64_f32_next_down(pb64_fsub_rn(tau_raw, guard));
    } else {
        res.tau_init = tau_raw;
    }
    if (pb64_is_finite(res.tau_init)) {
        res.active = 1;
    } else {
        res.tau_init = pb64_neg_inf();
        res.active = 0;
    }
    return res;
}

// Cross-Layer Warm-Start tau_k Rescore Helper (strictly <= 2560 candidates).
// Clamps candidate count to kMaxWarmCandidates (2560) and filters token IDs to
// [0, past_len + m + 1), deduplicates strictly so duplicates CANNOT inflate
// tau_init above tau_k*, evaluates exact layer-l scores, and returns the K-th
// largest score minus FP guard (or -FLT_MAX if fewer than K valid unique
// candidates or any non-finite score -> guaranteed 0-FN!).
inline float page_balsa64_warm_tau_from_candidates(
    const uint8_t* key_cache_bytes,
    KeyFormat fmt,
    int past_len,
    int m,
    const float* q_mh,
    const float* w_m,
    const int32_t* cand_ids,
    int cand_count,
    int topk = kDefaultTopK,
    int n_heads = kHeads,
    bool apply_fp_guard = true,
    int32_t* out_unique_count = nullptr,
    int32_t* out_dropped_count = nullptr)
{
    if (out_unique_count) *out_unique_count = 0;
    if (out_dropped_count) *out_dropped_count = 0;
    const float neg_max = pb64_neg_flt_max();
    const int seq_len = past_len + m + 1;
    if (key_cache_bytes == nullptr || q_mh == nullptr || w_m == nullptr ||
        cand_ids == nullptr || cand_count <= 0 || topk <= 0 ||
        seq_len <= topk || n_heads <= 0) {
        return neg_max;
    }
    const int eff_count = (cand_count > kMaxWarmCandidates) ? kMaxWarmCandidates : cand_count;
    const CrossLayerWarmStartResult r = compute_cross_layer_warm_start_cpu(
        key_cache_bytes, fmt, seq_len, q_mh, w_m,
        cand_ids, eff_count, topk, 0, 0, n_heads, apply_fp_guard);
    if (out_unique_count) *out_unique_count = r.unique_count;
    if (out_dropped_count) *out_dropped_count = r.dropped_dups + (cand_count - eff_count);
    if (r.active == 0 || !pb64_is_finite(r.tau_init) || r.tau_init < neg_max) {
        return neg_max;
    }
    return r.tau_init;
}

// CPU reference mirroring page_balsa64_prune_decode_kernel:
// evaluates min(U_sep, U_joint) per page (falling back to U_sep for n_heads > 4).
inline void page_balsa64_prune_pages_cpu(
    const PageBalsa64Entry* pages,
    const float* q,
    const float* w_scaled,
    const float* tau_init,
    const int32_t* tau_active,
    int32_t* out_active_pages,
    int32_t* out_active_count,
    int32_t* out_overflow_flag,
    int M,
    int max_pages,
    int past_len,
    int topk,
    int max_active_pages,
    int n_heads = kHeads)
{
    if (out_active_count) *out_active_count = 0;
    if (out_overflow_flag) *out_overflow_flag = 0;
    if (pages == nullptr || q == nullptr || w_scaled == nullptr ||
        tau_init == nullptr || tau_active == nullptr ||
        out_active_pages == nullptr || out_active_count == nullptr ||
        out_overflow_flag == nullptr || M <= 0 || max_pages <= 0) {
        return;
    }
    const int max_seq_len = past_len + M;
    if (max_seq_len <= 0) return;
    const int raw_pages = ((max_seq_len - 1) / kPageSize) + 1;
    const int num_pages = (raw_pages < max_pages) ? raw_pages : max_pages;
    const int tail_start_page = (past_len > 0) ? (past_len >> 6) : 0;
    const float neg_max = pb64_neg_flt_max();

    int cnt = 0;
    int ovf = 0;
    for (int p = 0; p < num_pages; ++p) {
        const PageBalsa64Entry& entry = pages[p];
        const int p_first_tok = p * kPageSize;
        const bool mutable_tail = (p >= tail_start_page);
        bool survive = false;
        if (mutable_tail) {
            // P0 guarantee: pages this step may have written or appended into MUST survive
            // regardless of stale/empty page metadata or warm-start threshold.
            survive = true;
        } else if (page_balsa64_is_vaulted(entry)) {
            survive = true;
        } else if (page_balsa64_count(entry) <= 0) {
            survive = false;
        } else {
            for (int m = 0; m < M; ++m) {
                const int seq_len_m = past_len + m + 1;
                if (p_first_tok >= seq_len_m) continue;
                const float tm = tau_init[m];
                if (seq_len_m <= topk || tau_active[m] == 0 ||
                    pb64_is_nan(tm) || tm <= neg_max) {
                    survive = true;
                    break;
                }
                const float* qm = q + static_cast<size_t>(m) * static_cast<size_t>(n_heads) * kHeadDim;
                const float* wm = w_scaled + static_cast<size_t>(m) * static_cast<size_t>(n_heads);
                const float ub = page_balsa64_upper_bound_f32(entry, qm, wm, nullptr, n_heads);
                if (!pb64_is_finite(ub) || ub >= tm) {
                    survive = true;
                    break;
                }
            }
        }
        if (survive) {
            if (cnt < max_active_pages) {
                out_active_pages[cnt] = p;
            } else {
                ovf = 1;
            }
            ++cnt;
        }
    }
    *out_active_count = cnt;
    *out_overflow_flag = ovf;
}

// CPU reference for Stage-2 Active-Page Indexer Scorer (exact parity vs HIP kernel).
inline void dsa_idx_score_active_pages_pb64_cpu(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    KeyFormat fmt,
    const int32_t* active_pages,
    int active_count,
    int overflow_flag,
    int max_active_pages,
    int max_pages,
    float* scores_out,
    size_t score_stride,
    int past_len,
    int M,
    int n_heads = kHeads)
{
    if (iq == nullptr || iw_scaled == nullptr || idx_k_cache_bytes == nullptr ||
        scores_out == nullptr || M <= 0 || n_heads <= 0 || score_stride == 0u) {
        return;
    }
    const size_t row_bytes = key_row_bytes(fmt);
    const float neg_max = pb64_neg_flt_max();
    const bool do_sparse = (active_pages != nullptr && overflow_flag == 0 &&
                            active_count > 0 && active_count <= max_active_pages);
    float kv[kHeadDim];

    if (do_sparse) {
        for (int m = 0; m < M; ++m) {
            const int seq_len_m = past_len + m + 1;
            const int lim = (static_cast<size_t>(seq_len_m > 0 ? seq_len_m : 0) < score_stride)
                ? (seq_len_m > 0 ? seq_len_m : 0)
                : static_cast<int>(score_stride);
            float* dst = scores_out + static_cast<size_t>(m) * score_stride;
            for (int t = 0; t < lim; ++t) {
                dst[t] = neg_max;
            }
        }
        for (int i = 0; i < active_count; ++i) {
            const int p = active_pages[i];
            if (p < 0 || p >= max_pages) continue;
            const int t_begin = p * kPageSize;
            const int t_end = t_begin + kPageSize;
            for (int t = t_begin; t < t_end; ++t) {
                if (static_cast<size_t>(t) >= score_stride || t >= past_len + M) break;
                const uint8_t* row = idx_k_cache_bytes + static_cast<size_t>(t) * row_bytes;
                for (int d = 0; d < kHeadDim; ++d) kv[d] = decode_key_coord(row, fmt, d);
                for (int m = 0; m < M; ++m) {
                    if (t >= past_len + m + 1) continue;
                    const float* qm = iq + static_cast<size_t>(m) * static_cast<size_t>(n_heads) * kHeadDim;
                    const float* wm = iw_scaled + static_cast<size_t>(m) * static_cast<size_t>(n_heads);
                    scores_out[static_cast<size_t>(m) * score_stride + static_cast<size_t>(t)] =
                        core_v6_exact_score_f32(qm, wm, kv, n_heads);
                }
            }
        }
    } else {
        const int max_seq = past_len + M;
        for (int t = 0; t < max_seq; ++t) {
            if (static_cast<size_t>(t) >= score_stride) break;
            const uint8_t* row = idx_k_cache_bytes + static_cast<size_t>(t) * row_bytes;
            for (int d = 0; d < kHeadDim; ++d) kv[d] = decode_key_coord(row, fmt, d);
            for (int m = 0; m < M; ++m) {
                if (t >= past_len + m + 1) continue;
                const float* qm = iq + static_cast<size_t>(m) * static_cast<size_t>(n_heads) * kHeadDim;
                const float* wm = iw_scaled + static_cast<size_t>(m) * static_cast<size_t>(n_heads);
                scores_out[static_cast<size_t>(m) * score_stride + static_cast<size_t>(t)] =
                    core_v6_exact_score_f32(qm, wm, kv, n_heads);
            }
        }
    }
}

// CPU reference for graph-safe cross-layer warm-start tau_k seeding from layer l-1's top-K.
// Mirrors launch_page_balsa64_seed_warm_tau_from_prev_topk exactly:
// For each query m in [0, M): requires seq_len_m > topk, 0 < topk <= kDefaultTopK,
// prev_counts[m] >= topk, strictly distinct valid causal IDs in [0, seq_len_m), and finite
// q/w/k/scores. Takes min_{t in S} S_l(q_m, w_m, k_t) (mathematically <= tau_k*(layer l) with
// zero sorting!) minus downward Higham guard kWarmStartRelGuard.
// On any invalid/duplicate/non-finite condition, outputs warm_tau_out[m] = -FLT_MAX and tau_active_out[m] = 0.
inline void page_balsa64_seed_warm_tau_from_prev_topk_cpu(
    const float* q,
    const float* w_scaled,
    const uint8_t* idx_k_cache_bytes,
    KeyFormat fmt,
    const int32_t* prev_topk_idx,
    const int32_t* prev_counts,
    int past_len,
    int M,
    int topk,
    int n_heads,
    float* warm_tau_out,
    int32_t* tau_active_out)
{
    if (warm_tau_out == nullptr || tau_active_out == nullptr || M <= 0) {
        return;
    }
    const float neg_max = pb64_neg_flt_max();
    for (int m = 0; m < M; ++m) {
        warm_tau_out[m] = neg_max;
        tau_active_out[m] = 0;
        if (q == nullptr || w_scaled == nullptr || idx_k_cache_bytes == nullptr ||
            prev_topk_idx == nullptr || prev_counts == nullptr ||
            topk <= 0 || topk > kDefaultTopK || n_heads != kHeads) {
            continue;
        }
        const int seq_len_m = past_len + m + 1;
        if (seq_len_m <= topk || prev_counts[m] < topk) {
            continue;
        }
        const float* qm = q + static_cast<size_t>(m) * static_cast<size_t>(n_heads) * kHeadDim;
        const float* wm = w_scaled + static_cast<size_t>(m) * static_cast<size_t>(n_heads);
        bool ok = true;
        for (int i = 0; i < n_heads * kHeadDim; ++i) {
            if (!pb64_is_finite(qm[i])) { ok = false; break; }
        }
        for (int h = 0; h < n_heads && ok; ++h) {
            if (!pb64_is_finite(wm[h])) { ok = false; break; }
        }
        if (!ok) continue;

        const int32_t* prev_row = prev_topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk);
        constexpr int kSeenCap = 4096;
        int32_t seen[kSeenCap];
        for (int i = 0; i < kSeenCap; ++i) seen[i] = -1;
        for (int i = 0; i < topk; ++i) {
            const int32_t cid = prev_row[i];
            if (cid < 0 || cid >= seq_len_m) { ok = false; break; }
            uint32_t slot = (static_cast<uint32_t>(cid) * 2654435761u) & static_cast<uint32_t>(kSeenCap - 1);
            bool placed = false;
            for (int probe = 0; probe < kSeenCap; ++probe) {
                if (seen[slot] == -1) {
                    seen[slot] = cid;
                    placed = true;
                    break;
                }
                if (seen[slot] == cid) {
                    ok = false; // duplicate token ID
                    break;
                }
                slot = (slot + 1u) & static_cast<uint32_t>(kSeenCap - 1);
            }
            if (!ok || !placed) { ok = false; break; }
        }
        if (!ok) continue;

        const size_t stride = key_row_bytes(fmt);
        float kv[kHeadDim];
        float min_s = pb64_pos_inf();
        float max_abs_s = 0.0f;
        for (int i = 0; i < topk; ++i) {
            const uint8_t* row = idx_k_cache_bytes + static_cast<size_t>(prev_row[i]) * stride;
            for (int d = 0; d < kHeadDim; ++d) {
                kv[d] = decode_key_coord(row, fmt, d);
                if (!pb64_is_finite(kv[d])) { ok = false; break; }
            }
            if (!ok) break;
            const float s = core_v6_exact_score_f32(qm, wm, kv, n_heads);
            if (!pb64_is_finite(s)) { ok = false; break; }
            if (s < min_s) min_s = s;
            const float as = pb64_abs_f32(s);
            if (as > max_abs_s) max_abs_s = as;
        }
        if (!ok || !pb64_is_finite(min_s)) continue;
        const float guard = pb64_f32_next_up_nonneg(
            pb64_fadd_rn(pb64_fmul_rn(kWarmStartRelGuard, max_abs_s), kSubFloor256));
        const float tau_init = pb64_f32_next_down(pb64_fsub_rn(min_s, guard));
        if (pb64_is_finite(tau_init) && tau_init > neg_max) {
            warm_tau_out[m] = tau_init;
            tau_active_out[m] = 1;
        }
    }
}

#endif // host-only helpers

// ----------------------------------------------------------------------------
// GPU Kernel Launch API (Implemented in nemochonk_page_balsa64.cu)
// ----------------------------------------------------------------------------

// 1. Build or incrementally update PageBalsa64Entry pages from exact INT4/FP8/F32 keys.
//    - Rebuilds explicit page range [start_page, start_page + num_pages), requiring
//      start_page >= 0 and num_pages > 0.
//    - Effective sequence length is eff_seq = (d_pos != nullptr) ? (*d_pos + seq_add) : host_seq_len.
//    - Batch prefill build: pass start_page = 0, num_pages = page_balsa64_num_pages(seq_len).
PB64_ERROR launch_page_balsa64_build(
    const uint8_t* d_key_cache,
    KeyFormat fmt,
    PageBalsa64Entry* d_pages,
    int max_pages,
    int host_seq_len,
    int start_page,
    int num_pages,
    int seq_add,
    const int32_t* d_pos,
    const int32_t* d_early_stop,
    PB64_STREAM stream);

// 2. Decode/Verify pruning (M in 1..11): evaluates certified U_page union against
//    per-row warm-start thresholds d_tau_init[m] / d_tau_active[m] and compacts
//    surviving page IDs into d_surviving_pages.
//    Caller MUST zero d_surviving_count and d_overflow_flag (e.g. hipMemsetAsync) before launch.
//    If *d_overflow_flag != 0 after launch, caller MUST fall back to full page scan.
PB64_ERROR launch_page_balsa64_prune_decode(
    const PageBalsa64Entry* d_pages,
    const float* d_q,             // [M * 4 * 128]
    const float* d_w_scaled,      // [M * 4] (signed!)
    const float* d_tau_init,      // [M]
    const int32_t* d_tau_active,  // [M]
    int32_t* d_surviving_pages,   // [max_surviving_pages]
    int32_t* d_surviving_count,   // [1]
    int32_t* d_overflow_flag,     // [1]
    int M,
    int max_pages,
    int host_past_len,
    int topk,
    int max_surviving_pages,
    const int32_t* d_pos,
    const int32_t* d_early_stop,
    PB64_STREAM stream);

// 3. Dual-Page-BALSA prefill pruning (Q_chunk x K_page): evaluates certified bound
//    across num_q_chunks query envelopes and writes surviving page IDs per chunk.
//    Caller MUST zero d_surviving_counts[num_q_chunks] and d_overflow_flags[num_q_chunks] before launch.
PB64_ERROR launch_page_balsa64_prune_prefill(
    const PageBalsa64Entry* d_pages,
    const DualPageBalsaQueryEnvelope* d_q_envelopes,
    int32_t* d_surviving_pages,   // [num_q_chunks * max_surviving_per_chunk]
    int32_t* d_surviving_counts,  // [num_q_chunks]
    int32_t* d_overflow_flags,    // [num_q_chunks]
    int num_q_chunks,
    int max_pages,
    int host_total_seq,
    int max_surviving_per_chunk,
    const int32_t* d_pos,
    const int32_t* d_early_stop,
    PB64_STREAM stream);

// 4. Stage-2 Active-Page Indexer Scorer:
//    Consumes d_active_pages[0..*d_active_count-1] and *d_overflow_flag (output of Stage-1).
//    - When overflow_flag == 0 and 0 < active_count <= max_active_pages:
//      fills causal score slots with -FLT_MAX and writes exact Core v6 FP32 scores ONLY
//      for tokens t in [page*64, min(past_len + m + 1, (page+1)*64)) of active pages.
//    - Otherwise (overflow / empty / null flags): falls back cleanly to full causal scan.
//    Supports kF32, kFp8E4M3Fn, kInt4Wht128, M in 1..11, zero host syncs (HIP-graph-safe).
PB64_ERROR launch_dsa_idx_score_active_pages_pb64(
    const float* d_iq,
    const float* d_iw_scaled,
    const uint8_t* d_idx_k_cache,
    KeyFormat fmt,
    const int32_t* d_active_pages,
    const int32_t* d_active_count,
    const int32_t* d_overflow_flag,
    int max_active_pages,
    int max_pages,
    float* d_scores_out,
    size_t score_stride,
    int host_past_len,
    int M,
    int idx_h,
    const int32_t* d_pos,
    const int32_t* d_early_stop,
    PB64_STREAM stream);

// 5. Graph-safe cross-layer warm-start tau_k seeder (O(K) min reduction + LDS uniqueness check).
//    Rescores layer l-1's d_prev_topk_idx[m, 0..topk-1] against layer l's (d_q, d_w_scaled, idx_k_cache).
//    Sets d_tau_active_out[m] = 1 iff seq_len_m > topk, prev_counts[m] >= topk, all topk indices are
//    strictly distinct and causally valid in [0, seq_len_m), and all scores are finite.
PB64_ERROR launch_page_balsa64_seed_warm_tau_from_prev_topk(
    const float* d_q,
    const float* d_w_scaled,
    const uint8_t* d_idx_k_cache,
    KeyFormat fmt,
    const int32_t* d_prev_topk_idx,
    const int32_t* d_prev_counts,
    int host_past_len,
    const int32_t* d_past_len,
    int M,
    int topk,
    int n_heads,
    float* d_warm_tau_out,
    int32_t* d_tau_active_out,
    const int32_t* d_early_stop,
    PB64_STREAM stream);

// 6. HIP-graph-safe exact radix Top-K consumer for Stage-2 Page-BALSA-64 scores.
//    Deterministic ascending-index tie-breaking matching dsa_idx_exact_radix_topk_kernel bit-for-bit.
PB64_ERROR launch_pb64_exact_radix_topk_dpos(
    const float* d_scores,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len,
    int M,
    int topk,
    size_t score_stride,
    const int32_t* d_past_len,
    PB64_STREAM stream);

// 7. Device-side monotonic counter of executed Stage-2 active-page scorer launches (graph-replay visible).
void pb64_reset_stage2_launch_counter(PB64_STREAM stream);
uint64_t pb64_read_stage2_launch_counter(PB64_STREAM stream);

} // namespace page_balsa64
} // namespace nemochonk
} // namespace hf
