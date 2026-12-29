#pragma once

// Wave-79 Active Multiplicity KV (Opus #19 Invention 5B) — standalone C++20 / HIP-compatible
// header-only active engine module.
//
// Background (Opus #19 §6.2; Lean 4.37.1 proved `merge_exact` & `mean_merge_second_order`):
//   Core v7++ uses NoPE-DSA (no positional RoPE on the 8 DSA KV layers) + AGSPEC-SAM suffix
//   matching. Whenever a repeated committed token span (match_len >= 16) satisfies
//     dist(K_t, K_s) + dist(V_t, V_s) < tau   (default tau = 0.5, normalized squared spread),
//   we do NOT append a duplicate KV row. Instead we merge into the canonical physical slot `s`
//   via running mean (frozen after `max_mean_update_copies`, default 4, to stop requantization
//   drift), increment multiplicity `m_s += 1` (saturating to Append at 255 for uint8_t or 65535
//   for uint16_t), and add `+ln(m_j)` to the DSA MQA attention logit:
//     logit_j = (q . K_j) * scale + log_m_lut[m_j]
//   (or base-2: `logit_base2_j = (q . K_j) * (scale * log2(e)) + log2_m_lut[m_j]` for FAST_EXP2).
//
// Safety invariants implemented here:
//   - Commit-only: draft/unverified tokens (`!is_committed || is_draft`) never mutate state.
//   - Saturation guard: `m_s` never wraps around 255 / 65535 (0 means masked / -inf); saturated
//     copies cleanly append a new canonical slot with m = 1, preserving exact total softmax mass.
//   - Lossless Undo Journal: raw pre-merge bytes are backed up ONLY when a merge modifies a
//     canonical row (`mean_updated == true`), guaranteeing 0-bit (`memcmp == 0`) lossless rollback
//     for arbitrary `truncate_to(new_len)` and speculative-verify rejection unwinding.
//   - Prefix-Snapshot Copy-on-Write (CoW): canonical slots covered by any pinned prefix-ring
//     snapshot are immutable (`s < max_pinned_phys_len_`); matches redirect to a fresh private
//     Append slot so cached prefix-ring snapshots are NEVER corrupted.
//   - Shared-Indexer Group Safety: `n_layers > 1` with `JointGroupPolicy` ensures all DSA layers
//     sharing one `IdxK` cache share identical canonical physical slot IDs.
//   - Fail-closed: non-finite values, zero/negative variance, invalid pointers/dims, out-of-range
//     candidates, or truncating below a journal watermark or active pin fail safely without
//     corrupting any canonical slot.
//
// Standalone: zero dependency on any other nemochonk header (namespace hf::nemochonk::multkv_active).
// HIP/CUDA device compilation exposes POD constants, exact 1 KiB logf LUT [0..255], log2f LUT
// [0..255], and `__host__ __device__` logit bias helpers cleanly with no STL host headers.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <algorithm>
#include <array>
#include <bit>
#include <string>
#include <vector>
#endif

#ifndef MULTKV_HD
#if defined(__HIPCC__) || defined(__CUDACC__)
#define MULTKV_HD __host__ __device__
#define MULTKV_FORCEINLINE __forceinline__
#else
#define MULTKV_HD
#define MULTKV_FORCEINLINE inline
#endif
#endif

namespace hf {
namespace nemochonk {
namespace multkv_active {

// ---------------------------------------------------------------------------
// Compile-Time Constants & Exact 1 KiB logf(m) / log2f(m) LUTs [0..255]
// ---------------------------------------------------------------------------

inline constexpr size_t   kLogMultLutEntries       = 256u;
inline constexpr size_t   kLogMultLutBytes         = kLogMultLutEntries * sizeof(float);
static_assert(kLogMultLutBytes == 1024u, "logf(m) LUT [0..255] must be exactly 1 KiB");

inline constexpr uint8_t  kMaxMultU8               = 255u;
inline constexpr uint16_t kMaxMultU16              = 65535u;
inline constexpr uint32_t kDefaultDsaLayers        = 8u;
inline constexpr uint32_t kDefaultMinMatchLen      = 16u;
inline constexpr float    kDefaultDistThresh       = 0.5f;
inline constexpr uint16_t kDefaultMaxMeanCopies    = 4u;
inline constexpr size_t   kEdenK4V2Dim             = 256u;
inline constexpr size_t   kEdenK4V2PayloadBytes    = 240u;
inline constexpr size_t   kEdenK4V2RowStrideBytes  = 256u;
inline constexpr size_t   kEdenK4Offset            = 0u;
inline constexpr size_t   kEdenV2Offset            = 128u;
inline constexpr size_t   kEdenKsOffset            = 192u;
inline constexpr size_t   kEdenVsOffset            = 208u;

inline constexpr uint64_t kActiveCacheKeyFeatureBit = (uint64_t{1} << 62);
inline constexpr uint64_t kActiveCacheKeyActiveBit  = (uint64_t{1} << 61);
inline constexpr uint64_t kActiveCacheDomainTag     = 0x4D554C544B564143ULL;  // "MULTKVAC"

namespace detail {

constexpr double kLn2   = 0.693147180559945309417232121458176568;
constexpr double kLog2E = 1.442695040888963407359924681001892137;
constexpr double kSqrt2 = 1.414213562373095048801688724209698079;

// Portable C++20 constexpr ln(m) for m in [0..255].
// Range reduction to [sqrt(0.5), sqrt(2)] + 14-term atanh series => < 1e-18 double error
// => exact IEEE-754 float (0 ULP vs std::logf across all m in [1..255]).
constexpr float constexpr_ln_u8(uint32_t m) noexcept {
    if (m == 0u) return -std::numeric_limits<float>::infinity();
    if (m == 1u) return 0.0f;
    double x = static_cast<double>(m);
    int    k = 0;
    while (x >= kSqrt2) {
        x *= 0.5;
        ++k;
    }
    const double y    = (x - 1.0) / (x + 1.0);
    const double y2   = y * y;
    double       term = y;
    double       sum  = y;
    for (int n = 1; n <= 14; ++n) {
        term *= y2;
        sum  += term / static_cast<double>(2 * n + 1);
    }
    return static_cast<float>(static_cast<double>(k) * kLn2 + 2.0 * sum);
}

// Portable C++20 constexpr log2(m) for m in [0..255] (for FAST_EXP2 / v_exp_f32 MQA kernels).
constexpr float constexpr_log2_u8(uint32_t m) noexcept {
    if (m == 0u) return -std::numeric_limits<float>::infinity();
    if (m == 1u) return 0.0f;
    double x = static_cast<double>(m);
    int    k = 0;
    while (x >= kSqrt2) {
        x *= 0.5;
        ++k;
    }
    const double y    = (x - 1.0) / (x + 1.0);
    const double y2   = y * y;
    double       term = y;
    double       sum  = y;
    for (int n = 1; n <= 14; ++n) {
        term *= y2;
        sum  += term / static_cast<double>(2 * n + 1);
    }
    return static_cast<float>(static_cast<double>(k) + (2.0 * sum) * kLog2E);
}

MULTKV_HD MULTKV_FORCEINLINE uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x  = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x  = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

}  // namespace detail

// POD 1 KiB table (safe for __constant__ memory in HIP/CUDA as well as host constexpr).
struct alignas(64) LogMultLut256 {
    float data[kLogMultLutEntries];

    constexpr LogMultLut256() noexcept : data{} {
        for (uint32_t m = 0u; m < 256u; ++m) {
            data[m] = detail::constexpr_ln_u8(m);
        }
    }

    MULTKV_HD MULTKV_FORCEINLINE constexpr float operator[](uint8_t m) const noexcept {
        return data[m];
    }
};

struct alignas(64) Log2MultLut256 {
    float data[kLogMultLutEntries];

    constexpr Log2MultLut256() noexcept : data{} {
        for (uint32_t m = 0u; m < 256u; ++m) {
            data[m] = detail::constexpr_log2_u8(m);
        }
    }

    MULTKV_HD MULTKV_FORCEINLINE constexpr float operator[](uint8_t m) const noexcept {
        return data[m];
    }
};

static_assert(sizeof(LogMultLut256) == kLogMultLutBytes, "LogMultLut256 must be 1024 B");
static_assert(sizeof(Log2MultLut256) == kLogMultLutBytes, "Log2MultLut256 must be 1024 B");

inline constexpr LogMultLut256  kLogMultLut{};
inline constexpr Log2MultLut256 kLog2MultLut{};
static_assert(kLogMultLut[1] == 0.0f, "ln(1) must be exact 0.0f");
static_assert(kLogMultLut[0] < -1e30f, "ln(0) must be -inf");
static_assert(kLog2MultLut[1] == 0.0f, "log2(1) must be exact 0.0f");
static_assert(kLog2MultLut[2] == 1.0f, "log2(2) must be exact 1.0f");
static_assert(kLog2MultLut[16] == 4.0f, "log2(16) must be exact 4.0f");
static_assert(kLog2MultLut[128] == 7.0f, "log2(128) must be exact 7.0f");

// Optional macro for kernel TUs (`nemochonk_kernels.cu`) to materialize exact 1 KiB constant LUTs.
// Usage (in one .cu TU): MULTKV_DEFINE_DEVICE_LOG_LUTS()
#if defined(__HIPCC__) || defined(__CUDACC__)
#define MULTKV_DEFINE_DEVICE_LOG_LUTS()                                                        \
    __device__ __constant__ alignas(64) float c_multkv_log_lut[256] = {                        \
        ::hf::nemochonk::multkv_active::kLogMultLut.data[0]                                    \
    };                                                                                         \
    /* Prefer cudaMemcpyToSymbol / hipMemcpyToSymbol from kLogMultLut.data (1024 B) at init. */
#endif

// __host__ __device__ scalar bias accessors (LUT fast path for m <= 255).
MULTKV_HD MULTKV_FORCEINLINE float multkv_log_bias_u8(uint8_t m, const float* lut_256) noexcept {
    if (lut_256 != nullptr) return lut_256[m];
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
    return kLogMultLut.data[m];
#else
    return (m == 0u) ? -INFINITY : ((m == 1u) ? 0.0f : logf(static_cast<float>(m)));
#endif
}

MULTKV_HD MULTKV_FORCEINLINE float multkv_log_bias_u16(uint16_t m, const float* lut_256) noexcept {
    if (m < 256u) {
        return multkv_log_bias_u8(static_cast<uint8_t>(m), lut_256);
    }
    return logf(static_cast<float>(m));
}

MULTKV_HD MULTKV_FORCEINLINE float multkv_log2_bias_u16(uint16_t m, const float* lut2_256) noexcept {
    if (m < 256u) {
        if (lut2_256 != nullptr) return lut2_256[m];
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
        return kLog2MultLut.data[m];
#else
        return (m == 0u) ? -INFINITY : ((m == 1u) ? 0.0f : log2f(static_cast<float>(m)));
#endif
    }
    return log2f(static_cast<float>(m));
}

// Applies +ln(m_j) directly to an unnormalized softmax logit (q . k_j) * scale.
// Slot m_j == 0 yields -FLT_MAX / -inf masking so dead slots contribute zero weight.
MULTKV_HD MULTKV_FORCEINLINE float multkv_apply_logit_bias_u8(
    float logit, uint8_t m, const float* lut_256) noexcept
{
    if (m == 0u) return -1.0e30f;
    if (m == 1u) return logit;
    return logit + multkv_log_bias_u8(m, lut_256);
}

// Base-2 variant for FAST_EXP2 (single-cycle v_exp_f32) kernels.
MULTKV_HD MULTKV_FORCEINLINE float multkv_apply_logit_bias_exp2_u8(
    float logit_base2, uint8_t m, const float* lut2_256) noexcept
{
    if (m == 0u) return -1.0e30f;
    if (m == 1u) return logit_base2;
    return logit_base2 + multkv_log2_bias_u16(static_cast<uint16_t>(m), lut2_256);
}

// ---------------------------------------------------------------------------
// Host-Side EDEN K4V2 Codec & Active Multiplicity-KV Engine
// ---------------------------------------------------------------------------

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)

namespace detail {

inline bool all_finite(const float* p, size_t n) noexcept {
    if (n == 0u) return true;
    if (!p) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

inline uint32_t canonical_float_bits(float v) noexcept {
    if (v == 0.0f) return 0u;
    if (std::isnan(v)) return 0x7FC00000u;
    return std::bit_cast<uint32_t>(v);
}

// IEEE-754 float32 -> float16 (round-to-nearest-even) with zero hardware intrinsics required.
inline uint16_t f32_to_f16_bits(float f) noexcept {
    const uint32_t x    = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u);  // quiet NaN
        return static_cast<uint16_t>(sign | 0x7C00u);                  // Inf
    }
    int32_t h_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (h_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> Inf
    }
    if (h_exp <= 0) {
        if (h_exp < -10) return static_cast<uint16_t>(sign);  // underflow -> +/-0
        const uint32_t m_full = mant | 0x00800000u;
        const uint32_t shift  = static_cast<uint32_t>(14 - h_exp);
        uint32_t       h_mant = m_full >> shift;
        const uint32_t rem    = m_full & ((1u << shift) - 1u);
        const uint32_t half   = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h_mant & 1u) != 0u)) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }
    uint32_t       h_mant = mant >> 13;
    const uint32_t rem    = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            ++h_exp;
            if (h_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(h_exp) << 10) | h_mant);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t       exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t       mant = static_cast<uint32_t>(h) & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        exp = 1u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            --exp;
        }
        mant &= 0x03FFu;
        return std::bit_cast<float>(sign | ((exp + 127u - 15u) << 23) | (mant << 13));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 127u - 15u) << 23) | (mant << 13));
}

inline uint64_t hash_bytes(uint64_t seed, const void* data, size_t nbytes) noexcept {
    uint64_t h = seed;
    const auto* p = static_cast<const uint8_t*>(data);
    size_t i = 0u;
    while (i + 8u <= nbytes) {
        uint64_t w = 0u;
        std::memcpy(&w, p + i, 8u);
        h = splitmix64(h ^ w);
        i += 8u;
    }
    if (i < nbytes) {
        uint64_t tail = 0u;
        std::memcpy(&tail, p + i, nbytes - i);
        h = splitmix64(h ^ (tail + (static_cast<uint64_t>(nbytes - i) << 56)));
    }
    return h;
}

}  // namespace detail

// Exact Lloyd-Max Gaussian codebooks matching nemochonk_kernels.cu:15124-15133.
inline constexpr std::array<float, 4> kEdenLloydMax2b = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

inline constexpr std::array<float, 16> kEdenLloydMax4b = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

// Host codec matching dsa_kv_quant_store_k4v2_eden_d256_kernel byte-for-byte in rotated WHT-256
// space. Because Rademacher + orthonormal WHT-256 is orthogonal, Euclidean distance and running
// means are strictly preserved in rotated space (`||R(x) - R(y)|| == ||x - y||`).
struct EdenK4V2Codec {
    static inline uint32_t quantize_2b(float u) noexcept {
        if (u < -0.9815988f) return 0u;
        if (u <  0.0f)       return 1u;
        if (u <  0.9815988f) return 2u;
        return 3u;
    }

    static inline uint32_t quantize_4b(float u) noexcept {
        uint32_t best = 0u;
        float best_d  = std::fabs(u - kEdenLloydMax4b[0]);
        for (uint32_t c = 1u; c < 16u; ++c) {
            const float d = std::fabs(u - kEdenLloydMax4b[c]);
            if (d < best_d) {
                best_d = d;
                best   = c;
            }
        }
        return best;
    }

    // Packs rotated D=256 (k_rot, v_rot) into exact 256 B EDEN K4V2 row layout:
    //   [0..127] K4 | [128..191] V2 | [192..207] 8x FP16 ks | [208..223] 8x FP16 vs | [224..255] 0
    static inline void pack_rotated_d256(
        const float* k_rot,
        const float* v_rot,
        uint8_t      row_out[kEdenK4V2RowStrideBytes]) noexcept
    {
        std::memset(row_out, 0, kEdenK4V2RowStrideBytes);

        // K4 pack + optimal alpha scale (clamped to [0.5, 2.0]).
        double k_ss = 0.0;
        for (size_t d = 0; d < kEdenK4V2Dim; ++d) {
            const float x = std::isfinite(k_rot[d]) ? k_rot[d] : 0.0f;
            k_ss += static_cast<double>(x) * static_cast<double>(x);
        }
        const float k_sigma = static_cast<float>(std::sqrt(k_ss) * 0.0625);
        uint16_t ks_bits = 0u;
        if (std::isfinite(k_sigma) && k_sigma > 1.0e-12f) {
            const float inv = 1.0f / k_sigma;
            double uu = 0.0, u_uhat = 0.0;
            for (size_t lane = 0; lane < 32u; ++lane) {
                uint32_t packed = 0u;
                for (size_t j = 0; j < 8u; ++j) {
                    const float x = std::isfinite(k_rot[lane * 8u + j]) ? k_rot[lane * 8u + j] : 0.0f;
                    const float u = x * inv;
                    const uint32_t c = quantize_4b(u);
                    packed |= (c & 0x0Fu) << (j * 4u);
                    uu     += static_cast<double>(u) * static_cast<double>(u);
                    u_uhat += static_cast<double>(u) * static_cast<double>(kEdenLloydMax4b[c]);
                }
                std::memcpy(row_out + kEdenK4Offset + lane * 4u, &packed, sizeof(uint32_t));
            }
            float alpha = (u_uhat > 1.0e-12) ? static_cast<float>(uu / u_uhat) : 1.0f;
            if (!std::isfinite(alpha)) alpha = 1.0f;
            alpha = std::clamp(alpha, 0.5f, 2.0f);
            float s_eff = std::clamp(alpha * k_sigma, 0.0f, 65504.0f);
            if (!std::isfinite(s_eff)) s_eff = 0.0f;
            ks_bits = detail::f32_to_f16_bits(s_eff);
        }

        // V2 pack + optimal alpha scale (clamped to [0.5, 2.0]).
        double v_ss = 0.0;
        for (size_t d = 0; d < kEdenK4V2Dim; ++d) {
            const float x = std::isfinite(v_rot[d]) ? v_rot[d] : 0.0f;
            v_ss += static_cast<double>(x) * static_cast<double>(x);
        }
        const float v_sigma = static_cast<float>(std::sqrt(v_ss) * 0.0625);
        uint16_t vs_bits = 0u;
        if (std::isfinite(v_sigma) && v_sigma > 1.0e-12f) {
            const float inv = 1.0f / v_sigma;
            double uu = 0.0, u_uhat = 0.0;
            for (size_t lane = 0; lane < 32u; ++lane) {
                uint16_t packed = 0u;
                for (size_t j = 0; j < 8u; ++j) {
                    const float x = std::isfinite(v_rot[lane * 8u + j]) ? v_rot[lane * 8u + j] : 0.0f;
                    const float u = x * inv;
                    const uint32_t c = quantize_2b(u);
                    packed = static_cast<uint16_t>(packed | ((c & 0x03u) << (j * 2u)));
                    uu     += static_cast<double>(u) * static_cast<double>(u);
                    u_uhat += static_cast<double>(u) * static_cast<double>(kEdenLloydMax2b[c]);
                }
                std::memcpy(row_out + kEdenV2Offset + lane * 2u, &packed, sizeof(uint16_t));
            }
            float alpha = (u_uhat > 1.0e-12) ? static_cast<float>(uu / u_uhat) : 1.0f;
            if (!std::isfinite(alpha)) alpha = 1.0f;
            alpha = std::clamp(alpha, 0.5f, 2.0f);
            float s_eff = std::clamp(alpha * v_sigma, 0.0f, 65504.0f);
            if (!std::isfinite(s_eff)) s_eff = 0.0f;
            vs_bits = detail::f32_to_f16_bits(s_eff);
        }

        for (size_t i = 0; i < 8u; ++i) {
            std::memcpy(row_out + kEdenKsOffset + i * 2u, &ks_bits, sizeof(uint16_t));
            std::memcpy(row_out + kEdenVsOffset + i * 2u, &vs_bits, sizeof(uint16_t));
        }
    }

    static inline void unpack_rotated_d256(
        const uint8_t row_in[kEdenK4V2RowStrideBytes],
        float*        k_rot_out,
        float*        v_rot_out) noexcept
    {
        uint16_t ks_bits = 0u, vs_bits = 0u;
        std::memcpy(&ks_bits, row_in + kEdenKsOffset, sizeof(uint16_t));
        std::memcpy(&vs_bits, row_in + kEdenVsOffset, sizeof(uint16_t));
        float ks = detail::f16_bits_to_f32(ks_bits);
        float vs = detail::f16_bits_to_f32(vs_bits);
        if (!std::isfinite(ks)) ks = 0.0f;
        if (!std::isfinite(vs)) vs = 0.0f;

        for (size_t lane = 0; lane < 32u; ++lane) {
            uint32_t k_raw = 0u;
            uint16_t v_raw = 0u;
            std::memcpy(&k_raw, row_in + kEdenK4Offset + lane * 4u, sizeof(uint32_t));
            std::memcpy(&v_raw, row_in + kEdenV2Offset + lane * 2u, sizeof(uint16_t));
            for (size_t j = 0; j < 8u; ++j) {
                k_rot_out[lane * 8u + j] = kEdenLloydMax4b[(k_raw >> (j * 4u)) & 0x0Fu] * ks;
                v_rot_out[lane * 8u + j] = kEdenLloydMax2b[(v_raw >> (j * 2u)) & 0x03u] * vs;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Configuration, Decisions, Snapshots & Telemetry
// ---------------------------------------------------------------------------

enum class MeanDomain : uint8_t {
    Fp32        = 0,  // Exact FP64-accumulated running mean in FP32 canonical storage.
    K4V2Requant = 1,  // Requantized running mean in 256 B EDEN K4V2 storage (requires D=256).
};

enum class DistMetric : uint8_t {
    NormalizedSpreadSq = 0,  // Opus #19: ||k_t - k_s||^2 / k_var + ||v_t - v_s||^2 / v_var < tau
    EuclideanL2        = 1,  // sqrt(||k_t - k_s||^2 + ||v_t - v_s||^2) < tau
};

enum class JointGroupPolicy : uint8_t {
    AllLayersPass = 0,  // Safest: every layer in the shared-indexer group must pass dist < tau.
    MeanPass      = 1,  // Mean distance across group < tau (also bounded by max_layer_dist_cap).
};

enum class CommitAction : uint8_t {
    AppendedNew       = 0,  // New canonical slot appended (no match / dist >= tau / invalid).
    MergedIntoSlot    = 1,  // Merged into existing canonical slot (mean updated or frozen).
    AppendedSaturated = 2,  // Match passed, but counter hit max_mult; appended fresh slot (m=1).
    AppendedCowPinned = 3,  // Match passed, but canonical slot is pinned by a prefix snapshot.
    RejectedDraft     = 4,  // `!is_committed || is_draft`: zero mutation performed.
    RejectedInvalid   = 5,  // Invalid input (e.g., bad dimensions, null pointers, non-finite).
};

struct ActiveMultKvConfig {
    uint32_t         n_layers                = 1u;
    size_t           k_dim                   = kEdenK4V2Dim;
    size_t           v_dim                   = kEdenK4V2Dim;
    size_t           kidx_dim                = 0u;  // 0 = caller manages IdxK externally or disabled
    uint32_t         min_match_len           = kDefaultMinMatchLen;
    float            dist_threshold          = kDefaultDistThresh;
    float            max_layer_dist_cap      = 1.0f;  // Used when JointGroupPolicy::MeanPass
    uint16_t         max_mean_update_copies  = kDefaultMaxMeanCopies;
    uint16_t         max_mult                = kMaxMultU8;
    MeanDomain       mean_domain             = MeanDomain::Fp32;
    DistMetric       dist_metric             = DistMetric::NormalizedSpreadSq;
    JointGroupPolicy joint_policy            = JointGroupPolicy::AllLayersPass;
    bool             enforce_cow_on_snapshots = true;
};

struct ActiveCommitInput {
    bool         is_committed    = true;
    bool         is_draft        = false;
    int32_t      match_len       = 0;
    size_t       candidate_pos   = 0u;
    bool         candidate_is_phys = false;  // false => logical pos mapped via logical_to_phys_
    // Per-layer contiguous buffers:
    //   k_t: [n_layers * k_dim], v_t: [n_layers * v_dim], optional kidx_t: [n_layers * kidx_dim]
    //   k_var / v_var: optional [n_layers] arrays; if null, scalar k_var_scalar / v_var_scalar used.
    const float* k_t             = nullptr;
    const float* v_t             = nullptr;
    const float* kidx_t          = nullptr;
    const float* k_var           = nullptr;
    const float* v_var           = nullptr;
    float        k_var_scalar    = 0.0f;
    float        v_var_scalar    = 0.0f;
};

struct ActiveCommitResult {
    CommitAction action        = CommitAction::RejectedInvalid;
    uint32_t     logical_pos   = 0u;
    uint32_t     phys_slot     = 0u;
    uint16_t     old_mult      = 0u;
    uint16_t     new_mult      = 0u;
    bool         mean_updated  = false;
    bool         mean_frozen   = false;
    bool         cow_redirect  = false;
    float        max_dist      = std::numeric_limits<float>::infinity();
    float        mean_dist     = std::numeric_limits<float>::infinity();
    float        log_mult_bias = 0.0f;
};

struct ActiveMultKvStats {
    uint64_t total_commits          = 0u;
    uint64_t appended_new           = 0u;
    uint64_t merged_into_slot       = 0u;
    uint64_t merged_mean_updated    = 0u;
    uint64_t merged_mean_frozen     = 0u;
    uint64_t saturated_appends      = 0u;
    uint64_t cow_redirect_appends   = 0u;
    uint64_t rejected_drafts        = 0u;
    uint64_t rejected_invalid       = 0u;
    uint64_t rollback_ops           = 0u;
    uint64_t rollback_tokens        = 0u;
    uint64_t rollback_merges_undone = 0u;
    uint64_t rollback_appends_undone = 0u;
    uint64_t snapshots_captured     = 0u;
    uint64_t snapshots_restored     = 0u;
    uint64_t nonfinite_fallbacks    = 0u;
};

// Portable serialized prefix-ring snapshot (simulates a PrefixRingCache checkpoint).
template <typename CounterT = uint8_t>
struct PrefixSnapshotBlob {
    uint64_t              config_hash   = 0u;
    uint64_t              content_hash  = 0u;
    uint32_t              logical_len   = 0u;
    uint32_t              phys_len      = 0u;
    std::vector<float>    k_fp32;
    std::vector<float>    v_fp32;
    std::vector<uint8_t>  k4v2_rows;
    std::vector<float>    kidx_fp32;
    std::vector<CounterT> mult;
    std::vector<uint32_t> logical_to_phys;
    std::vector<uint32_t> orig_logical_pos;
};

// Distinct non-zero cache key tag for Active Multiplicity-KV (never collides with Off=0 or Shadow).
inline uint64_t active_prefix_cache_key_bit(const ActiveMultKvConfig& cfg) noexcept {
    uint64_t h = kActiveCacheDomainTag;
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.n_layers));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.k_dim));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.v_dim));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.kidx_dim));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.min_match_len));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(detail::canonical_float_bits(cfg.dist_threshold)));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(detail::canonical_float_bits(cfg.max_layer_dist_cap)));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.max_mean_update_copies));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.max_mult));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.mean_domain));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.dist_metric));
    h = detail::splitmix64(h ^ static_cast<uint64_t>(cfg.joint_policy));
    const uint64_t clear_mask = kActiveCacheKeyFeatureBit | kActiveCacheKeyActiveBit | (uint64_t{1} << 63);
    return (h & ~clear_mask) | kActiveCacheKeyFeatureBit | kActiveCacheKeyActiveBit;
}

// Computes total squared spread E[||X - mean_X||^2] over n_vecs rows of dim (2.0 = unrelated).
inline float compute_spread_var(const float* vecs, size_t n_vecs, size_t dim) noexcept {
    if (!vecs || n_vecs < 2u || dim == 0u) return 0.0f;
    std::vector<double> mean(dim, 0.0);
    const double inv_n = 1.0 / static_cast<double>(n_vecs);
    for (size_t i = 0; i < n_vecs; ++i) {
        const float* row = vecs + i * dim;
        for (size_t d = 0; d < dim; ++d) {
            const double x = static_cast<double>(row[d]);
            if (!std::isfinite(x)) return 0.0f;
            mean[d] += x;
        }
    }
    for (size_t d = 0; d < dim; ++d) mean[d] *= inv_n;
    double ss = 0.0;
    for (size_t i = 0; i < n_vecs; ++i) {
        const float* row = vecs + i * dim;
        for (size_t d = 0; d < dim; ++d) {
            const double diff = static_cast<double>(row[d]) - mean[d];
            ss += diff * diff;
        }
    }
    const double var = ss * inv_n;
    if (!std::isfinite(var) || var <= 0.0) return 0.0f;
    const float out = static_cast<float>(var);
    return (std::isfinite(out) && out > 0.0f) ? out : 0.0f;
}

// ---------------------------------------------------------------------------
// ActiveMultKvTable<CounterT> (uint8_t default, uint16_t optional)
// ---------------------------------------------------------------------------

template <typename CounterT = uint8_t>
class ActiveMultKvTable {
    static_assert(std::is_same_v<CounterT, uint8_t> || std::is_same_v<CounterT, uint16_t>,
                  "CounterT must be uint8_t or uint16_t");

public:
    explicit ActiveMultKvTable(ActiveMultKvConfig cfg = ActiveMultKvConfig{})
        : cfg_(sanitize_config(cfg))
    {
        if (cfg_.mean_domain == MeanDomain::K4V2Requant &&
            (cfg_.k_dim != kEdenK4V2Dim || cfg_.v_dim != kEdenK4V2Dim)) {
            cfg_.mean_domain = MeanDomain::Fp32;
        }
        config_hash_ = active_prefix_cache_key_bit(cfg_);
        scratch_k_rot_.resize(cfg_.k_dim, 0.0f);
        scratch_v_rot_.resize(cfg_.v_dim, 0.0f);
    }

    const ActiveMultKvConfig& config() const noexcept { return cfg_; }
    uint64_t prefix_cache_key_bit() const noexcept { return config_hash_; }
    const ActiveMultKvStats& stats() const noexcept { return stats_; }

    uint32_t logical_len() const noexcept { return logical_len_; }
    uint32_t phys_len() const noexcept { return phys_len_; }
    uint32_t journal_floor() const noexcept { return journal_floor_; }
    uint32_t max_pinned_phys_len() const noexcept { return max_pinned_phys_len_; }
    uint32_t max_pinned_logical_len() const noexcept { return max_pinned_logical_len_; }
    bool     spec_verify_active() const noexcept { return spec_active_; }

    double compression_ratio() const noexcept {
        if (phys_len_ == 0u) return 1.0;
        return static_cast<double>(logical_len_) / static_cast<double>(phys_len_);
    }

    // Steady-state metadata footprint: 1 B/slot/layer (uint8_t) or 2 B/slot/layer (uint16_t).
    size_t mult_metadata_bytes() const noexcept {
        return mult_.size() * sizeof(CounterT);
    }

    // Metadata bytes per *logical* token (<= 8 B/tok for 8 DSA layers with uint8_t!).
    double metadata_bytes_per_logical_token() const noexcept {
        if (logical_len_ == 0u) return 0.0;
        return static_cast<double>(mult_metadata_bytes()) / static_cast<double>(logical_len_);
    }

    size_t journal_bytes() const noexcept {
        return journal_.size() * sizeof(JournalEntry) + backup_arena_.size();
    }

    size_t slot_stride_elems_k() const noexcept { return cfg_.k_dim; }
    size_t slot_stride_elems_v() const noexcept { return cfg_.v_dim; }

    void reserve_slots(size_t max_phys_slots, size_t max_logical_tokens = 0u) {
        const size_t L = static_cast<size_t>(cfg_.n_layers);
        mult_.reserve(L * max_phys_slots);
        orig_logical_pos_.reserve(max_phys_slots);
        if (cfg_.mean_domain == MeanDomain::Fp32) {
            k_fp32_.reserve(L * max_phys_slots * cfg_.k_dim);
            v_fp32_.reserve(L * max_phys_slots * cfg_.v_dim);
        } else {
            k4v2_rows_.reserve(L * max_phys_slots * kEdenK4V2RowStrideBytes);
        }
        if (cfg_.kidx_dim > 0u) {
            kidx_fp32_.reserve(L * max_phys_slots * cfg_.kidx_dim);
        }
        if (max_logical_tokens > 0u) {
            logical_to_phys_.reserve(max_logical_tokens);
            journal_.reserve(max_logical_tokens);
        }
    }

    void reset() {
        logical_len_            = 0u;
        phys_len_               = 0u;
        journal_floor_          = 0u;
        spec_active_            = false;
        spec_base_logical_      = 0u;
        max_pinned_phys_len_    = 0u;
        max_pinned_logical_len_ = 0u;
        k_fp32_.clear();
        v_fp32_.clear();
        k4v2_rows_.clear();
        kidx_fp32_.clear();
        mult_.clear();
        logical_to_phys_.clear();
        orig_logical_pos_.clear();
        journal_.clear();
        backup_arena_.clear();
        pins_.clear();
        stats_ = ActiveMultKvStats{};
    }

    // --- Accessors for Canonical Physical Slots ---------------------------

    uint32_t logical_to_phys(uint32_t logical_pos) const noexcept {
        if (logical_pos >= logical_len_) return std::numeric_limits<uint32_t>::max();
        return logical_to_phys_[logical_pos];
    }

    CounterT get_mult(uint32_t layer, uint32_t phys_slot) const noexcept {
        if (layer >= cfg_.n_layers || phys_slot >= phys_len_) return CounterT{0};
        return mult_[mult_index(layer, phys_slot)];
    }

    const CounterT* layer_mult_data(uint32_t layer) const noexcept {
        if (layer >= cfg_.n_layers || phys_len_ == 0u) return nullptr;
        // Layout is slot-major for O(1) append without reallocating all earlier layers:
        // mult_[phys_slot * n_layers + layer]. Use copy_layer_mult() for contiguous [0..phys_len).
        return mult_.data() + static_cast<size_t>(layer);
    }

    // Materializes contiguous [0..phys_len) multiplicity array for GPU upload / kernel testing.
    void copy_layer_mult(uint32_t layer, std::vector<CounterT>& out) const {
        out.clear();
        if (layer >= cfg_.n_layers) return;
        out.resize(phys_len_);
        for (uint32_t s = 0u; s < phys_len_; ++s) {
            out[s] = mult_[mult_index(layer, s)];
        }
    }

    const float* get_k_fp32(uint32_t layer, uint32_t phys_slot) const noexcept {
        if (cfg_.mean_domain != MeanDomain::Fp32 || layer >= cfg_.n_layers || phys_slot >= phys_len_) {
            return nullptr;
        }
        return k_fp32_.data() + slot_k_offset(layer, phys_slot);
    }

    const float* get_v_fp32(uint32_t layer, uint32_t phys_slot) const noexcept {
        if (cfg_.mean_domain != MeanDomain::Fp32 || layer >= cfg_.n_layers || phys_slot >= phys_len_) {
            return nullptr;
        }
        return v_fp32_.data() + slot_v_offset(layer, phys_slot);
    }

    const uint8_t* get_k4v2_row(uint32_t layer, uint32_t phys_slot) const noexcept {
        if (cfg_.mean_domain != MeanDomain::K4V2Requant || layer >= cfg_.n_layers || phys_slot >= phys_len_) {
            return nullptr;
        }
        return k4v2_rows_.data() + slot_k4v2_offset(layer, phys_slot);
    }

    const float* get_kidx_fp32(uint32_t layer, uint32_t phys_slot) const noexcept {
        if (cfg_.kidx_dim == 0u || layer >= cfg_.n_layers || phys_slot >= phys_len_) {
            return nullptr;
        }
        return kidx_fp32_.data() + slot_kidx_offset(layer, phys_slot);
    }

    // --- Commit Entry Point (Active Merge or Append) ----------------------

    ActiveCommitResult commit_token(const ActiveCommitInput& in) {
        ActiveCommitResult res;
        if (!in.is_committed || in.is_draft) {
            ++stats_.rejected_drafts;
            res.action = CommitAction::RejectedDraft;
            return res;
        }
        if (!validate_commit_pointers(in)) {
            ++stats_.rejected_invalid;
            ++stats_.nonfinite_fallbacks;
            res.action = CommitAction::RejectedInvalid;
            return res;
        }

        const uint32_t L      = cfg_.n_layers;
        const uint32_t t_log  = logical_len_;
        res.logical_pos       = t_log;
        ++stats_.total_commits;

        const bool has_match =
            in.match_len >= 0 && static_cast<uint32_t>(in.match_len) >= cfg_.min_match_len;

        uint32_t cand_phys = std::numeric_limits<uint32_t>::max();
        bool     cand_ok   = false;
        if (has_match) {
            if (in.candidate_is_phys) {
                if (in.candidate_pos < static_cast<size_t>(phys_len_)) {
                    cand_phys = static_cast<uint32_t>(in.candidate_pos);
                    cand_ok   = true;
                }
            } else {
                if (in.candidate_pos < static_cast<size_t>(logical_len_)) {
                    cand_phys = logical_to_phys_[in.candidate_pos];
                    cand_ok   = (cand_phys < phys_len_);
                }
            }
        }

        if (!cand_ok) {
            return do_append(in, t_log, CommitAction::AppendedNew, false);
        }

        // Current multiplicity (all layers share identical m_s in group-locked mode).
        const CounterT old_m = mult_[mult_index(0u, cand_phys)];
        if (old_m == CounterT{0}) {
            return do_append(in, t_log, CommitAction::AppendedNew, false);
        }

        // Evaluate distance across all layers in the group before mutating any byte.
        double sum_dist = 0.0;
        double max_dist = 0.0;
        bool   all_pass = true;
        bool   finite_ok = std::isfinite(cfg_.dist_threshold) && cfg_.dist_threshold > 0.0f;

        for (uint32_t l = 0u; l < L && finite_ok; ++l) {
            const float* kt = in.k_t + static_cast<size_t>(l) * cfg_.k_dim;
            const float* vt = in.v_t + static_cast<size_t>(l) * cfg_.v_dim;
            const float* ks_ptr = nullptr;
            const float* vs_ptr = nullptr;
            if (cfg_.mean_domain == MeanDomain::Fp32) {
                ks_ptr = k_fp32_.data() + slot_k_offset(l, cand_phys);
                vs_ptr = v_fp32_.data() + slot_v_offset(l, cand_phys);
            } else {
                EdenK4V2Codec::unpack_rotated_d256(
                    k4v2_rows_.data() + slot_k4v2_offset(l, cand_phys),
                    scratch_k_rot_.data(), scratch_v_rot_.data());
                ks_ptr = scratch_k_rot_.data();
                vs_ptr = scratch_v_rot_.data();
            }

            double d = std::numeric_limits<double>::infinity();
            if (cfg_.dist_metric == DistMetric::NormalizedSpreadSq) {
                const float kv = in.k_var ? in.k_var[l] : in.k_var_scalar;
                const float vv = in.v_var ? in.v_var[l] : in.v_var_scalar;
                d = compute_normalized_dist_sq(kt, ks_ptr, vt, vs_ptr, kv, vv);
            } else {
                d = compute_euclidean_l2_dist(kt, ks_ptr, vt, vs_ptr);
            }
            if (!std::isfinite(d) || d < 0.0) {
                finite_ok = false;
                break;
            }
            sum_dist += d;
            if (d > max_dist) max_dist = d;
            if (!(d < static_cast<double>(cfg_.dist_threshold))) {
                all_pass = false;
            }
        }

        if (!finite_ok) {
            ++stats_.nonfinite_fallbacks;
            return do_append(in, t_log, CommitAction::AppendedNew, false);
        }

        const double mean_dist = sum_dist / static_cast<double>(L);
        const bool dist_ok = (cfg_.joint_policy == JointGroupPolicy::AllLayersPass)
            ? all_pass
            : (mean_dist < static_cast<double>(cfg_.dist_threshold) &&
               max_dist <= static_cast<double>(cfg_.max_layer_dist_cap));

        if (!dist_ok) {
            ActiveCommitResult app = do_append(in, t_log, CommitAction::AppendedNew, false);
            app.max_dist  = static_cast<float>(max_dist);
            app.mean_dist = static_cast<float>(mean_dist);
            return app;
        }

        // Prefix-snapshot Copy-on-Write protection: NEVER mutate a pinned canonical slot.
        if (cfg_.enforce_cow_on_snapshots && cand_phys < max_pinned_phys_len_) {
            ActiveCommitResult app = do_append(in, t_log, CommitAction::AppendedCowPinned, true);
            app.max_dist  = static_cast<float>(max_dist);
            app.mean_dist = static_cast<float>(mean_dist);
            return app;
        }

        // Saturation guard: NEVER wrap uint8_t (255 -> 0) or uint16_t (65535 -> 0).
        if (static_cast<uint32_t>(old_m) >= static_cast<uint32_t>(cfg_.max_mult)) {
            ActiveCommitResult app = do_append(in, t_log, CommitAction::AppendedSaturated, false);
            app.max_dist  = static_cast<float>(max_dist);
            app.mean_dist = static_cast<float>(mean_dist);
            return app;
        }

        // Execute merge into canonical slot `cand_phys`, capturing exact raw backup if mutated.
        const bool want_mean_update =
            static_cast<uint32_t>(old_m) < static_cast<uint32_t>(cfg_.max_mean_update_copies);
        const uint64_t backup_off = backup_arena_.size();
        bool any_bytes_mutated = false;

        if (want_mean_update) {
            // Check whether every layer is already bit-identical to the incoming row(s);
            // if so, avoid backup allocation and preserve exact 0-ULP bits.
            bool needs_mutation = false;
            for (uint32_t l = 0u; l < L; ++l) {
                const float* kt = in.k_t + static_cast<size_t>(l) * cfg_.k_dim;
                const float* vt = in.v_t + static_cast<size_t>(l) * cfg_.v_dim;
                if (cfg_.mean_domain == MeanDomain::Fp32) {
                    const float* ks = k_fp32_.data() + slot_k_offset(l, cand_phys);
                    const float* vs = v_fp32_.data() + slot_v_offset(l, cand_phys);
                    if (!floats_exact_equal(kt, ks, cfg_.k_dim) ||
                        !floats_exact_equal(vt, vs, cfg_.v_dim)) {
                        needs_mutation = true;
                        break;
                    }
                } else {
                    uint8_t cand_row[kEdenK4V2RowStrideBytes];
                    EdenK4V2Codec::pack_rotated_d256(kt, vt, cand_row);
                    if (std::memcmp(cand_row, k4v2_rows_.data() + slot_k4v2_offset(l, cand_phys),
                                    kEdenK4V2RowStrideBytes) != 0) {
                        needs_mutation = true;
                        break;
                    }
                }
                if (cfg_.kidx_dim > 0u) {
                    const float* idx_t = in.kidx_t + static_cast<size_t>(l) * cfg_.kidx_dim;
                    const float* idx_s = kidx_fp32_.data() + slot_kidx_offset(l, cand_phys);
                    if (!floats_exact_equal(idx_t, idx_s, cfg_.kidx_dim)) {
                        needs_mutation = true;
                        break;
                    }
                }
            }

            if (needs_mutation) {
                save_slot_backup(cand_phys);
                const double dm  = static_cast<double>(old_m);
                const double inv = 1.0 / (dm + 1.0);
                for (uint32_t l = 0u; l < L; ++l) {
                    const float* kt = in.k_t + static_cast<size_t>(l) * cfg_.k_dim;
                    const float* vt = in.v_t + static_cast<size_t>(l) * cfg_.v_dim;
                    if (cfg_.mean_domain == MeanDomain::Fp32) {
                        float* ks = k_fp32_.data() + slot_k_offset(l, cand_phys);
                        float* vs = v_fp32_.data() + slot_v_offset(l, cand_phys);
                        for (size_t d = 0; d < cfg_.k_dim; ++d) {
                            if (ks[d] != kt[d]) {
                                ks[d] = static_cast<float>(
                                    (dm * static_cast<double>(ks[d]) + static_cast<double>(kt[d])) * inv);
                            }
                        }
                        for (size_t d = 0; d < cfg_.v_dim; ++d) {
                            if (vs[d] != vt[d]) {
                                vs[d] = static_cast<float>(
                                    (dm * static_cast<double>(vs[d]) + static_cast<double>(vt[d])) * inv);
                            }
                        }
                    } else {
                        uint8_t* row = k4v2_rows_.data() + slot_k4v2_offset(l, cand_phys);
                        EdenK4V2Codec::unpack_rotated_d256(row, scratch_k_rot_.data(), scratch_v_rot_.data());
                        for (size_t d = 0; d < cfg_.k_dim; ++d) {
                            scratch_k_rot_[d] = static_cast<float>(
                                (dm * static_cast<double>(scratch_k_rot_[d]) + static_cast<double>(kt[d])) * inv);
                        }
                        for (size_t d = 0; d < cfg_.v_dim; ++d) {
                            scratch_v_rot_[d] = static_cast<float>(
                                (dm * static_cast<double>(scratch_v_rot_[d]) + static_cast<double>(vt[d])) * inv);
                        }
                        EdenK4V2Codec::pack_rotated_d256(scratch_k_rot_.data(), scratch_v_rot_.data(), row);
                    }
                    if (cfg_.kidx_dim > 0u) {
                        const float* idx_t = in.kidx_t + static_cast<size_t>(l) * cfg_.kidx_dim;
                        float* idx_s = kidx_fp32_.data() + slot_kidx_offset(l, cand_phys);
                        for (size_t d = 0; d < cfg_.kidx_dim; ++d) {
                            if (idx_s[d] != idx_t[d]) {
                                idx_s[d] = static_cast<float>(
                                    (dm * static_cast<double>(idx_s[d]) + static_cast<double>(idx_t[d])) * inv);
                            }
                        }
                    }
                }
                any_bytes_mutated = true;
            }
        }

        const CounterT new_m = static_cast<CounterT>(static_cast<uint32_t>(old_m) + 1u);
        for (uint32_t l = 0u; l < L; ++l) {
            mult_[mult_index(l, cand_phys)] = new_m;
        }
        logical_to_phys_.push_back(cand_phys);
        ++logical_len_;

        JournalEntry je;
        je.logical_pos  = t_log;
        je.phys_slot    = cand_phys;
        je.old_mult     = static_cast<uint16_t>(old_m);
        je.flags        = any_bytes_mutated ? kFlagMergeMeanUpdated : kFlagMergeMeanFrozen;
        je.backup_off   = any_bytes_mutated ? backup_off : 0u;
        je.backup_bytes = any_bytes_mutated
            ? static_cast<uint32_t>(backup_arena_.size() - backup_off)
            : 0u;
        journal_.push_back(je);

        ++stats_.merged_into_slot;
        if (any_bytes_mutated) {
            ++stats_.merged_mean_updated;
        } else {
            ++stats_.merged_mean_frozen;
        }

        res.action        = CommitAction::MergedIntoSlot;
        res.phys_slot     = cand_phys;
        res.old_mult      = static_cast<uint16_t>(old_m);
        res.new_mult      = static_cast<uint16_t>(new_m);
        res.mean_updated  = any_bytes_mutated;
        res.mean_frozen   = !any_bytes_mutated;
        res.max_dist      = static_cast<float>(max_dist);
        res.mean_dist     = static_cast<float>(mean_dist);
        res.log_mult_bias = multkv_log_bias_u16(res.new_mult, kLogMultLut.data);
        return res;
    }

    // --- Lossless Rollback, Truncate & Speculative-Verify Bracketing ------

    // Unwinds all commits strictly at or after `new_logical_len` in exact reverse LIFO order.
    // Guarantees 0-bit (`memcmp == 0`) restoration of canonical K/V/K4V2/Kidx rows and m_s.
    // Fails closed (returns false, zero mutation) if out of range, below journal_floor_, or
    // below an active pinned prefix snapshot.
    bool truncate_to(uint32_t new_logical_len) {
        if (new_logical_len > logical_len_) return false;
        if (new_logical_len == logical_len_) return true;
        if (new_logical_len < journal_floor_) return false;
        if (new_logical_len < max_pinned_logical_len_) return false;

        const uint32_t target_delta = logical_len_ - new_logical_len;
        const uint32_t L = cfg_.n_layers;

        while (logical_len_ > new_logical_len) {
            const size_t j_idx = static_cast<size_t>(logical_len_ - 1u - journal_floor_);
            const JournalEntry je = journal_[j_idx];
            journal_.pop_back();
            logical_to_phys_.pop_back();
            --logical_len_;

            if (je.flags == kFlagAppend) {
                // LIFO invariant: last appended slot must be phys_len_ - 1.
                if (phys_len_ == 0u || je.phys_slot != phys_len_ - 1u) {
                    return false;
                }
                pop_last_phys_slot();
                ++stats_.rollback_appends_undone;
            } else {
                if (je.flags == kFlagMergeMeanUpdated) {
                    restore_slot_backup(je.phys_slot, je.backup_off, je.backup_bytes);
                    backup_arena_.resize(static_cast<size_t>(je.backup_off));
                }
                const CounterT restored_m = static_cast<CounterT>(je.old_mult);
                for (uint32_t l = 0u; l < L; ++l) {
                    mult_[mult_index(l, je.phys_slot)] = restored_m;
                }
                ++stats_.rollback_merges_undone;
            }
        }

        if (spec_active_ && new_logical_len < spec_base_logical_) {
            spec_active_ = false;
        }
        ++stats_.rollback_ops;
        stats_.rollback_tokens += target_delta;
        return true;
    }

    // Reclaims undo-journal entries strictly before `new_floor_logical_len`.
    // Fails closed if `new_floor_logical_len > logical_len_`.
    bool commit_watermark(uint32_t new_floor_logical_len) {
        if (new_floor_logical_len > logical_len_) return false;
        if (new_floor_logical_len <= journal_floor_) return true;
        const size_t drop_count = static_cast<size_t>(new_floor_logical_len - journal_floor_);
        if (drop_count >= journal_.size()) {
            journal_.clear();
            backup_arena_.clear();
            journal_floor_ = new_floor_logical_len;
            return true;
        }
        // Shift remaining backup bytes down to reclaim arena space cleanly.
        size_t first_keep_off = backup_arena_.size();
        for (size_t i = drop_count; i < journal_.size(); ++i) {
            if (journal_[i].flags == kFlagMergeMeanUpdated) {
                first_keep_off = static_cast<size_t>(journal_[i].backup_off);
                break;
            }
        }
        if (first_keep_off > 0u) {
            const size_t keep_bytes = backup_arena_.size() - first_keep_off;
            if (keep_bytes > 0u) {
                std::memmove(backup_arena_.data(), backup_arena_.data() + first_keep_off, keep_bytes);
            }
            backup_arena_.resize(keep_bytes);
            for (size_t i = drop_count; i < journal_.size(); ++i) {
                if (journal_[i].flags == kFlagMergeMeanUpdated) {
                    journal_[i].backup_off -= first_keep_off;
                }
            }
        }
        journal_.erase(journal_.begin(), journal_.begin() + static_cast<std::ptrdiff_t>(drop_count));
        journal_floor_ = new_floor_logical_len;
        return true;
    }

    // Bracket a speculative verification burst (allows lossless partial acceptance).
    void spec_verify_begin() noexcept {
        spec_base_logical_ = logical_len_;
        spec_active_       = true;
    }

    bool spec_verify_commit(uint32_t accepted_rows) {
        if (!spec_active_) return false;
        const uint32_t target = spec_base_logical_ + accepted_rows;
        if (target > logical_len_) return false;
        const bool ok = truncate_to(target);
        if (ok) spec_active_ = false;
        return ok;
    }

    bool spec_verify_abort() {
        if (!spec_active_) return false;
        const bool ok = truncate_to(spec_base_logical_);
        if (ok) spec_active_ = false;
        return ok;
    }

    // --- Prefix-Ring Snapshots & CoW Pinning ------------------------------

    // Captures a tamper-detectable snapshot handle. If `pin_cow == true`, canonical slots
    // [0, phys_len_) become immutable until release_prefix_snapshot(id) is called.
    uint64_t capture_prefix_snapshot(bool pin_cow = true) {
        const uint64_t id = next_pin_id_++;
        PinRecord rec;
        rec.id           = id;
        rec.logical_len  = logical_len_;
        rec.phys_len     = phys_len_;
        rec.content_hash = compute_content_hash(logical_len_, phys_len_);
        rec.pinned       = pin_cow;
        pins_.push_back(rec);
        if (pin_cow) {
            if (phys_len_ > max_pinned_phys_len_) max_pinned_phys_len_ = phys_len_;
            if (logical_len_ > max_pinned_logical_len_) max_pinned_logical_len_ = logical_len_;
        }
        ++stats_.snapshots_captured;
        return id;
    }

    // Verifies bit-exact immutability of every canonical row, counter, and mapping inside snapshot `id`.
    bool verify_snapshot_integrity(uint64_t snapshot_id) const noexcept {
        for (const PinRecord& rec : pins_) {
            if (rec.id == snapshot_id) {
                if (logical_len_ < rec.logical_len || phys_len_ < rec.phys_len) return false;
                return compute_content_hash(rec.logical_len, rec.phys_len) == rec.content_hash;
            }
        }
        return false;
    }

    bool release_prefix_snapshot(uint64_t snapshot_id) {
        for (size_t i = 0; i < pins_.size(); ++i) {
            if (pins_[i].id == snapshot_id) {
                pins_.erase(pins_.begin() + static_cast<std::ptrdiff_t>(i));
                recompute_pin_bounds();
                return true;
            }
        }
        return false;
    }

    // Exports a self-contained portable prefix-ring snapshot blob (host DRAM / disk spill safe).
    PrefixSnapshotBlob<CounterT> export_prefix_snapshot() const {
        PrefixSnapshotBlob<CounterT> blob;
        blob.config_hash      = config_hash_;
        blob.logical_len      = logical_len_;
        blob.phys_len         = phys_len_;
        blob.k_fp32           = k_fp32_;
        blob.v_fp32           = v_fp32_;
        blob.k4v2_rows        = k4v2_rows_;
        blob.kidx_fp32        = kidx_fp32_;
        blob.mult             = mult_;
        blob.logical_to_phys  = logical_to_phys_;
        blob.orig_logical_pos = orig_logical_pos_;
        blob.content_hash     = compute_content_hash(logical_len_, phys_len_);
        return blob;
    }

    // Restores a portable prefix-ring snapshot blob. Fails closed on config mismatch or corruption.
    bool restore_prefix_snapshot(const PrefixSnapshotBlob<CounterT>& blob) {
        if (blob.config_hash != config_hash_) return false;
        const size_t L = static_cast<size_t>(cfg_.n_layers);
        const size_t P = static_cast<size_t>(blob.phys_len);
        const size_t N = static_cast<size_t>(blob.logical_len);
        if (blob.mult.size() != L * P || blob.logical_to_phys.size() != N ||
            blob.orig_logical_pos.size() != P) {
            return false;
        }
        if (cfg_.mean_domain == MeanDomain::Fp32) {
            if (blob.k_fp32.size() != L * P * cfg_.k_dim ||
                blob.v_fp32.size() != L * P * cfg_.v_dim) {
                return false;
            }
        } else {
            if (blob.k4v2_rows.size() != L * P * kEdenK4V2RowStrideBytes) return false;
        }
        if (cfg_.kidx_dim > 0u && blob.kidx_fp32.size() != L * P * cfg_.kidx_dim) return false;

        // Validate digest on candidate blob before replacing live state.
        uint64_t h = compute_content_hash_raw(
            blob.k_fp32, blob.v_fp32, blob.k4v2_rows, blob.kidx_fp32,
            blob.mult, blob.logical_to_phys, blob.orig_logical_pos, blob.logical_len, blob.phys_len);
        if (h != blob.content_hash) return false;

        k_fp32_           = blob.k_fp32;
        v_fp32_           = blob.v_fp32;
        k4v2_rows_        = blob.k4v2_rows;
        kidx_fp32_        = blob.kidx_fp32;
        mult_             = blob.mult;
        logical_to_phys_  = blob.logical_to_phys;
        orig_logical_pos_ = blob.orig_logical_pos;
        logical_len_      = blob.logical_len;
        phys_len_         = blob.phys_len;
        journal_.clear();
        backup_arena_.clear();
        journal_floor_          = logical_len_;
        spec_active_            = false;
        spec_base_logical_      = 0u;
        pins_.clear();
        max_pinned_phys_len_    = 0u;
        max_pinned_logical_len_ = 0u;
        ++stats_.snapshots_restored;
        return true;
    }

    // --- Reference Multiplicity-Weighted Attention (FP64 Exactness Check) --

    bool compute_layer_attention(
        uint32_t     layer,
        const float* q,
        float        scale,
        float*       out,
        bool         use_exp2_lut = false) const noexcept
    {
        if (out && cfg_.v_dim > 0u) std::fill_n(out, cfg_.v_dim, 0.0f);
        if (layer >= cfg_.n_layers || phys_len_ == 0u || !q || !out || !std::isfinite(scale)) {
            return false;
        }
        if (!detail::all_finite(q, cfg_.k_dim)) return false;

        std::vector<double> logits(phys_len_, -std::numeric_limits<double>::infinity());
        double max_logit = -std::numeric_limits<double>::infinity();
        bool   any_valid = false;
        std::vector<float> tmp_k(cfg_.k_dim);
        std::vector<float> tmp_v(cfg_.v_dim);

        for (uint32_t s = 0u; s < phys_len_; ++s) {
            const uint16_t m = static_cast<uint16_t>(mult_[mult_index(layer, s)]);
            if (m == 0u) continue;
            const float* ks = nullptr;
            if (cfg_.mean_domain == MeanDomain::Fp32) {
                ks = k_fp32_.data() + slot_k_offset(layer, s);
            } else {
                EdenK4V2Codec::unpack_rotated_d256(
                    k4v2_rows_.data() + slot_k4v2_offset(layer, s), tmp_k.data(), tmp_v.data());
                ks = tmp_k.data();
            }
            double dot = 0.0;
            for (size_t d = 0; d < cfg_.k_dim; ++d) {
                dot += static_cast<double>(q[d]) * static_cast<double>(ks[d]);
            }
            const double logit = use_exp2_lut
                ? (dot * static_cast<double>(scale) * detail::kLog2E +
                   static_cast<double>(multkv_log2_bias_u16(m, kLog2MultLut.data)))
                : (dot * static_cast<double>(scale) +
                   static_cast<double>(multkv_log_bias_u16(m, kLogMultLut.data)));
            if (!std::isfinite(logit)) return false;
            logits[s] = logit;
            if (!any_valid || logit > max_logit) {
                max_logit = logit;
                any_valid = true;
            }
        }
        if (!any_valid) return false;

        std::vector<double> acc(cfg_.v_dim, 0.0);
        double denom = 0.0;
        for (uint32_t s = 0u; s < phys_len_; ++s) {
            if (logits[s] == -std::numeric_limits<double>::infinity()) continue;
            const double w = use_exp2_lut
                ? std::exp2(logits[s] - max_logit)
                : std::exp(logits[s] - max_logit);
            denom += w;
            const float* vs = nullptr;
            if (cfg_.mean_domain == MeanDomain::Fp32) {
                vs = v_fp32_.data() + slot_v_offset(layer, s);
            } else {
                EdenK4V2Codec::unpack_rotated_d256(
                    k4v2_rows_.data() + slot_k4v2_offset(layer, s), tmp_k.data(), tmp_v.data());
                vs = tmp_v.data();
            }
            for (size_t d = 0; d < cfg_.v_dim; ++d) {
                acc[d] += w * static_cast<double>(vs[d]);
            }
        }
        if (!std::isfinite(denom) || denom <= 0.0) return false;
        const double inv = 1.0 / denom;
        for (size_t d = 0; d < cfg_.v_dim; ++d) {
            out[d] = static_cast<float>(acc[d] * inv);
        }
        return true;
    }

private:
    static constexpr uint8_t kFlagAppend           = 0u;
    static constexpr uint8_t kFlagMergeMeanUpdated = 1u;
    static constexpr uint8_t kFlagMergeMeanFrozen  = 2u;

    struct JournalEntry {
        uint64_t backup_off   = 0u;
        uint32_t logical_pos  = 0u;
        uint32_t phys_slot    = 0u;
        uint32_t backup_bytes = 0u;
        uint16_t old_mult     = 0u;
        uint8_t  flags        = kFlagAppend;
        uint8_t  pad          = 0u;
    };

    struct PinRecord {
        uint64_t id           = 0u;
        uint64_t content_hash = 0u;
        uint32_t logical_len  = 0u;
        uint32_t phys_len     = 0u;
        bool     pinned       = true;
    };

    static ActiveMultKvConfig sanitize_config(ActiveMultKvConfig cfg) noexcept {
        if (cfg.n_layers == 0u) cfg.n_layers = 1u;
        if (cfg.k_dim == 0u) cfg.k_dim = kEdenK4V2Dim;
        if (cfg.v_dim == 0u) cfg.v_dim = kEdenK4V2Dim;
        constexpr uint32_t kTypeMax = static_cast<uint32_t>(std::numeric_limits<CounterT>::max());
        if (cfg.max_mult == 0u || static_cast<uint32_t>(cfg.max_mult) > kTypeMax) {
            cfg.max_mult = static_cast<uint16_t>(kTypeMax);
        }
        if (cfg.max_mean_update_copies == 0u) cfg.max_mean_update_copies = 1u;
        return cfg;
    }

    size_t mult_index(uint32_t layer, uint32_t phys_slot) const noexcept {
        return static_cast<size_t>(phys_slot) * static_cast<size_t>(cfg_.n_layers) + static_cast<size_t>(layer);
    }
    size_t slot_k_offset(uint32_t layer, uint32_t phys_slot) const noexcept {
        return (static_cast<size_t>(phys_slot) * static_cast<size_t>(cfg_.n_layers) + layer) * cfg_.k_dim;
    }
    size_t slot_v_offset(uint32_t layer, uint32_t phys_slot) const noexcept {
        return (static_cast<size_t>(phys_slot) * static_cast<size_t>(cfg_.n_layers) + layer) * cfg_.v_dim;
    }
    size_t slot_k4v2_offset(uint32_t layer, uint32_t phys_slot) const noexcept {
        return (static_cast<size_t>(phys_slot) * static_cast<size_t>(cfg_.n_layers) + layer) * kEdenK4V2RowStrideBytes;
    }
    size_t slot_kidx_offset(uint32_t layer, uint32_t phys_slot) const noexcept {
        return (static_cast<size_t>(phys_slot) * static_cast<size_t>(cfg_.n_layers) + layer) * cfg_.kidx_dim;
    }

    bool validate_commit_pointers(const ActiveCommitInput& in) const noexcept {
        if (!in.k_t || !in.v_t) return false;
        const size_t L = static_cast<size_t>(cfg_.n_layers);
        if (!detail::all_finite(in.k_t, L * cfg_.k_dim) ||
            !detail::all_finite(in.v_t, L * cfg_.v_dim)) {
            return false;
        }
        if (cfg_.kidx_dim > 0u) {
            if (!in.kidx_t || !detail::all_finite(in.kidx_t, L * cfg_.kidx_dim)) return false;
        }
        return true;
    }

    static bool floats_exact_equal(const float* a, const float* b, size_t n) noexcept {
        return std::memcmp(a, b, n * sizeof(float)) == 0;
    }

    double compute_normalized_dist_sq(
        const float* kt, const float* ks,
        const float* vt, const float* vs,
        float k_var, float v_var) const noexcept
    {
        constexpr double kInf = std::numeric_limits<double>::infinity();
        if (!std::isfinite(k_var) || !std::isfinite(v_var) || k_var <= 0.0f || v_var <= 0.0f) {
            return kInf;
        }
        double k_sq = 0.0, v_sq = 0.0;
        for (size_t d = 0; d < cfg_.k_dim; ++d) {
            const double diff = static_cast<double>(kt[d]) - static_cast<double>(ks[d]);
            k_sq += diff * diff;
        }
        for (size_t d = 0; d < cfg_.v_dim; ++d) {
            const double diff = static_cast<double>(vt[d]) - static_cast<double>(vs[d]);
            v_sq += diff * diff;
        }
        const double dist = k_sq / static_cast<double>(k_var) + v_sq / static_cast<double>(v_var);
        return (std::isfinite(dist) && dist >= 0.0) ? dist : kInf;
    }

    double compute_euclidean_l2_dist(
        const float* kt, const float* ks,
        const float* vt, const float* vs) const noexcept
    {
        double ss = 0.0;
        for (size_t d = 0; d < cfg_.k_dim; ++d) {
            const double diff = static_cast<double>(kt[d]) - static_cast<double>(ks[d]);
            ss += diff * diff;
        }
        for (size_t d = 0; d < cfg_.v_dim; ++d) {
            const double diff = static_cast<double>(vt[d]) - static_cast<double>(vs[d]);
            ss += diff * diff;
        }
        const double dist = std::sqrt(ss);
        return (std::isfinite(dist) && dist >= 0.0) ? dist : std::numeric_limits<double>::infinity();
    }

    ActiveCommitResult do_append(
        const ActiveCommitInput& in, uint32_t t_log, CommitAction action, bool cow_redirect)
    {
        const uint32_t L    = cfg_.n_layers;
        const uint32_t slot = phys_len_;

        if (cfg_.mean_domain == MeanDomain::Fp32) {
            const size_t k_base = k_fp32_.size();
            const size_t v_base = v_fp32_.size();
            k_fp32_.resize(k_base + static_cast<size_t>(L) * cfg_.k_dim);
            v_fp32_.resize(v_base + static_cast<size_t>(L) * cfg_.v_dim);
            std::memcpy(k_fp32_.data() + k_base, in.k_t, static_cast<size_t>(L) * cfg_.k_dim * sizeof(float));
            std::memcpy(v_fp32_.data() + v_base, in.v_t, static_cast<size_t>(L) * cfg_.v_dim * sizeof(float));
        } else {
            const size_t r_base = k4v2_rows_.size();
            k4v2_rows_.resize(r_base + static_cast<size_t>(L) * kEdenK4V2RowStrideBytes);
            for (uint32_t l = 0u; l < L; ++l) {
                EdenK4V2Codec::pack_rotated_d256(
                    in.k_t + static_cast<size_t>(l) * cfg_.k_dim,
                    in.v_t + static_cast<size_t>(l) * cfg_.v_dim,
                    k4v2_rows_.data() + r_base + static_cast<size_t>(l) * kEdenK4V2RowStrideBytes);
            }
        }
        if (cfg_.kidx_dim > 0u) {
            const size_t i_base = kidx_fp32_.size();
            kidx_fp32_.resize(i_base + static_cast<size_t>(L) * cfg_.kidx_dim);
            std::memcpy(kidx_fp32_.data() + i_base, in.kidx_t,
                        static_cast<size_t>(L) * cfg_.kidx_dim * sizeof(float));
        }
        mult_.insert(mult_.end(), static_cast<size_t>(L), CounterT{1});
        orig_logical_pos_.push_back(t_log);
        logical_to_phys_.push_back(slot);
        ++phys_len_;
        ++logical_len_;

        JournalEntry je;
        je.logical_pos = t_log;
        je.phys_slot   = slot;
        je.old_mult    = 0u;
        je.flags       = kFlagAppend;
        journal_.push_back(je);

        if (action == CommitAction::AppendedSaturated) {
            ++stats_.saturated_appends;
        } else if (action == CommitAction::AppendedCowPinned) {
            ++stats_.cow_redirect_appends;
        } else {
            ++stats_.appended_new;
        }

        ActiveCommitResult res;
        res.action       = action;
        res.logical_pos  = t_log;
        res.phys_slot    = slot;
        res.old_mult     = 0u;
        res.new_mult     = 1u;
        res.cow_redirect = cow_redirect;
        res.log_mult_bias = 0.0f;
        return res;
    }

    void pop_last_phys_slot() {
        const size_t L = static_cast<size_t>(cfg_.n_layers);
        if (cfg_.mean_domain == MeanDomain::Fp32) {
            k_fp32_.resize(k_fp32_.size() - L * cfg_.k_dim);
            v_fp32_.resize(v_fp32_.size() - L * cfg_.v_dim);
        } else {
            k4v2_rows_.resize(k4v2_rows_.size() - L * kEdenK4V2RowStrideBytes);
        }
        if (cfg_.kidx_dim > 0u) {
            kidx_fp32_.resize(kidx_fp32_.size() - L * cfg_.kidx_dim);
        }
        mult_.resize(mult_.size() - L);
        orig_logical_pos_.pop_back();
        --phys_len_;
    }

    void save_slot_backup(uint32_t phys_slot) {
        const size_t L = static_cast<size_t>(cfg_.n_layers);
        const size_t start = backup_arena_.size();
        const size_t kv_bytes = (cfg_.mean_domain == MeanDomain::Fp32)
            ? (L * (cfg_.k_dim + cfg_.v_dim) * sizeof(float))
            : (L * kEdenK4V2RowStrideBytes);
        const size_t kidx_bytes = L * cfg_.kidx_dim * sizeof(float);
        backup_arena_.resize(start + kv_bytes + kidx_bytes);
        uint8_t* dst = backup_arena_.data() + start;

        if (cfg_.mean_domain == MeanDomain::Fp32) {
            const size_t kb = L * cfg_.k_dim * sizeof(float);
            const size_t vb = L * cfg_.v_dim * sizeof(float);
            std::memcpy(dst, k_fp32_.data() + slot_k_offset(0u, phys_slot), kb);
            dst += kb;
            std::memcpy(dst, v_fp32_.data() + slot_v_offset(0u, phys_slot), vb);
            dst += vb;
        } else {
            std::memcpy(dst, k4v2_rows_.data() + slot_k4v2_offset(0u, phys_slot), kv_bytes);
            dst += kv_bytes;
        }
        if (kidx_bytes > 0u) {
            std::memcpy(dst, kidx_fp32_.data() + slot_kidx_offset(0u, phys_slot), kidx_bytes);
        }
    }

    void restore_slot_backup(uint32_t phys_slot, uint64_t backup_off, uint32_t /*backup_bytes*/) noexcept {
        const size_t L = static_cast<size_t>(cfg_.n_layers);
        const uint8_t* src = backup_arena_.data() + static_cast<size_t>(backup_off);
        if (cfg_.mean_domain == MeanDomain::Fp32) {
            const size_t kb = L * cfg_.k_dim * sizeof(float);
            const size_t vb = L * cfg_.v_dim * sizeof(float);
            std::memcpy(k_fp32_.data() + slot_k_offset(0u, phys_slot), src, kb);
            src += kb;
            std::memcpy(v_fp32_.data() + slot_v_offset(0u, phys_slot), src, vb);
            src += vb;
        } else {
            const size_t kv_bytes = L * kEdenK4V2RowStrideBytes;
            std::memcpy(k4v2_rows_.data() + slot_k4v2_offset(0u, phys_slot), src, kv_bytes);
            src += kv_bytes;
        }
        if (cfg_.kidx_dim > 0u) {
            const size_t kidx_bytes = L * cfg_.kidx_dim * sizeof(float);
            std::memcpy(kidx_fp32_.data() + slot_kidx_offset(0u, phys_slot), src, kidx_bytes);
        }
    }

    void recompute_pin_bounds() noexcept {
        uint32_t max_p = 0u, max_l = 0u;
        for (const PinRecord& rec : pins_) {
            if (rec.pinned) {
                if (rec.phys_len > max_p) max_p = rec.phys_len;
                if (rec.logical_len > max_l) max_l = rec.logical_len;
            }
        }
        max_pinned_phys_len_    = max_p;
        max_pinned_logical_len_ = max_l;
    }

    uint64_t compute_content_hash(uint32_t log_len, uint32_t phy_len) const noexcept {
        return compute_content_hash_raw(
            k_fp32_, v_fp32_, k4v2_rows_, kidx_fp32_,
            mult_, logical_to_phys_, orig_logical_pos_, log_len, phy_len);
    }

    uint64_t compute_content_hash_raw(
        const std::vector<float>&    k_fp,
        const std::vector<float>&    v_fp,
        const std::vector<uint8_t>&  k4v2,
        const std::vector<float>&    kidx,
        const std::vector<CounterT>& mult,
        const std::vector<uint32_t>& l2p,
        const std::vector<uint32_t>& orig_lp,
        uint32_t                     log_len,
        uint32_t                     phy_len) const noexcept
    {
        const size_t L = static_cast<size_t>(cfg_.n_layers);
        const size_t P = static_cast<size_t>(phy_len);
        const size_t N = static_cast<size_t>(log_len);
        uint64_t h = detail::splitmix64(config_hash_ ^ (static_cast<uint64_t>(log_len) << 32) ^ phy_len);
        if (cfg_.mean_domain == MeanDomain::Fp32) {
            h = detail::hash_bytes(h, k_fp.data(), L * P * cfg_.k_dim * sizeof(float));
            h = detail::hash_bytes(h, v_fp.data(), L * P * cfg_.v_dim * sizeof(float));
        } else {
            h = detail::hash_bytes(h, k4v2.data(), L * P * kEdenK4V2RowStrideBytes);
        }
        if (cfg_.kidx_dim > 0u) {
            h = detail::hash_bytes(h, kidx.data(), L * P * cfg_.kidx_dim * sizeof(float));
        }
        h = detail::hash_bytes(h, mult.data(), L * P * sizeof(CounterT));
        h = detail::hash_bytes(h, l2p.data(), N * sizeof(uint32_t));
        h = detail::hash_bytes(h, orig_lp.data(), P * sizeof(uint32_t));
        return h;
    }

    ActiveMultKvConfig       cfg_{};
    uint64_t                 config_hash_            = 0u;
    uint32_t                 logical_len_            = 0u;
    uint32_t                 phys_len_               = 0u;
    uint32_t                 journal_floor_          = 0u;
    bool                     spec_active_            = false;
    uint32_t                 spec_base_logical_      = 0u;
    uint64_t                 next_pin_id_            = 1u;
    uint32_t                 max_pinned_phys_len_    = 0u;
    uint32_t                 max_pinned_logical_len_ = 0u;

    std::vector<float>        k_fp32_;
    std::vector<float>        v_fp32_;
    std::vector<uint8_t>      k4v2_rows_;
    std::vector<float>        kidx_fp32_;
    std::vector<CounterT>     mult_;
    std::vector<uint32_t>     logical_to_phys_;
    std::vector<uint32_t>     orig_logical_pos_;
    std::vector<JournalEntry> journal_;
    std::vector<uint8_t>      backup_arena_;
    std::vector<PinRecord>    pins_;
    std::vector<float>        scratch_k_rot_;
    std::vector<float>        scratch_v_rot_;
    ActiveMultKvStats         stats_{};
};

#endif  // !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)

}  // namespace multkv_active
}  // namespace nemochonk
}  // namespace hf
