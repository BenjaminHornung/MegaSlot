#pragma once

// ============================================================================
// Opus 5.6 Top-12 #11 (K3): Fused Wide-Residual + RMSNorm + suh + WHT-128
// ============================================================================
// Port & productionization for RDNA3 (gfx1100, Wave32) in MegaSlot / NemoChonk.
//
// Fuses 4-5 separate kernel launches & intermediate HBM round-trips into one:
//   1. Wide-Residual stream read:
//        mix[m, d] = sum_{s=0}^{R-1} w_s * streams[m, s, d]
//        where w_s = sigmoid(read_logit[s]) by default (matching engine
//        wide_res_read_rmsnorm_cpu / launch_wide_res_read_rmsnorm), or raw
//        alpha_s when raw_read_weights == true (matching Opus 5.6 K3).
//   2. RMSNorm:
//        inv_rms = rsqrt(mean_d(mix[m, d]^2) + eps)
//        x_norm[m, d] = mix[m, d] * inv_rms * (norm_w ? norm_w[d] : 1.0f)
//   3. Optional suh sign/scale fold:
//        x_pre[m, d] = x_norm[m, d] * (suh_f16 ? f16(suh_f16[d]) : 1.0f)
//   4. Exact in-register orthonormal WHT-128 (Wave32 ds_swizzle XOR shuffles,
//      zero LDS bank conflicts, H * H = I):
//        x_wht[m, kb*128 : (kb+1)*128] = WHT_128(x_pre[m, kb*128 : (kb+1)*128])
//   5. Coalesced 16-byte (uint4) FP16 or BF16 output write (ready to feed
//      straight into EXL3-WMMA / hipBLASLt with zero HBM round-trip).
//
// Optional outputs:
//   - x_norm_out [M, dim] FP32: dual-output unrotated RMSNorm vector for
//     MoE router / LoRA / shared-expert consumers.
//   - xsum_out   [M]      FP32: row sum of the actually stored rounded x_wht
//     values, enabling Opus 5.6 K1 EXL3 bias elimination (WHT-DC identity).
//
// Direct-INT8 output mode (NEFON_OPUS_K3_DIRECT_I8, default 0; additive, opt-in):
//   Steps 1-4 as above, then FP16 round-to-nearest-even of the WHT output (the
//   exact value the FP16 x_wht_out write would store) followed by per-row
//   symmetric INT8 quantization in the same kernel:
//     amax = max_d |f16(x_wht[m, d])|,  s_x[m] = amax / 127,
//     x_q_i8[m, d]  = clamp(rn(f16_value * (amax > 0 ? 127 / amax : 0)), -127, 127),
//     row_sum_xq[m] = sum_d x_q_i8[m, d].
//   This is bit-for-bit what a subsequent exl3_mr_wht_quant_i8_only_kernel
//   computes from x_wht_out, minus the FP16 HBM round-trip and that launch.
//   (x_q_i8, s_x, row_sum_xq) feed the MR-WHT-I8 pre-quantized IU8 GEMM entry
//   points (launch_exl3_linear_prefill_budget_prequant_i8 /
//   launch_exl3_linear_clamped_relu2_wht128_prequant_i8).
//
// Invariants:
//   - Strictly NO __global__ or __device__ definitions in this header.
//   - Pure C++20 portable header: compiles cleanly with both hipcc and plain
//     g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined.
//   - Env gate: NEFON_OPUS_K3_FUSED_WHT (default 0 / disabled; MEGASLOT_*
//     spelling also honored via hf::env::get).
// ============================================================================

#include "env_compat.hpp"

#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define NEFON_OPUS_K3_HAS_HIP 1
#else
#define NEFON_OPUS_K3_HAS_HIP 0
#endif

namespace hf {
namespace nemochonk {
namespace opus_k3 {

#if NEFON_OPUS_K3_HAS_HIP
using StreamHandle = hipStream_t;
#else
using StreamHandle = void*;
#endif

// ----------------------------------------------------------------------------
// Constants & Geometry
// ----------------------------------------------------------------------------
inline constexpr int32_t kWhtBlockSize    = 128;
inline constexpr float   kWhtInvSqrt128   = 0.08838834764831845f; // 1 / sqrt(128)
inline constexpr double  kWhtInvSqrt128D  = 0.088388347648318436; // 1 / sqrt(128) in FP64
inline constexpr int32_t kWaveSize        = 32;
inline constexpr int32_t kBlockThreads    = 256; // 8 x Wave32 -> 16 waves/SIMD @ <= 96 VGPR
inline constexpr int32_t kWavesPerBlock   = kBlockThreads / kWaveSize; // 8
inline constexpr int32_t kDefaultDim      = 3072; // NemoChonkConfig::dim
inline constexpr int32_t kDefaultNumRes   = 4;
inline constexpr float   kDefaultEps      = 1e-5f; // NemoChonkConfig::norm_eps
inline constexpr int32_t kMaxVgprTarget   = 64;
inline constexpr const char* kEnvGateName = "NEFON_OPUS_K3_FUSED_WHT";
// Direct-INT8 output mode gate (default 0 / disabled; implies the gate above).
inline constexpr const char* kEnvDirectI8Name = "NEFON_OPUS_K3_DIRECT_I8";

static_assert(kDefaultDim % kWhtBlockSize == 0, "dim must be a multiple of 128");
static_assert(kBlockThreads == kWavesPerBlock * kWaveSize, "block threads must match waves");

// ----------------------------------------------------------------------------
// Data Types & Launcher Parameters
// ----------------------------------------------------------------------------
enum class K3Dtype : uint8_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
};

struct OpusK3Params {
    const void*     streams          = nullptr; // [M, num_res, dim] (stream_dtype)
    const float*    read_logit       = nullptr; // [num_res] FP32
    const float*    norm_w           = nullptr; // Optional [dim] FP32 1-centered gain (nullptr -> 1.0f)
    const uint16_t* suh_f16          = nullptr; // Optional [dim] FP16 bits sign/scale (nullptr -> skip)
    uint16_t*       x_wht_out        = nullptr; // [M, dim] FP16 or BF16 bits (out_dtype)
    float*          x_norm_out       = nullptr; // Optional [M, dim] FP32 unrotated RMSNorm output
    float*          xsum_out         = nullptr; // Optional [M] FP32 sum of rounded x_wht_out row
    int32_t         M                = 0;       // Tokens / rows (> 0)
    int32_t         dim              = 0;       // Hidden dim (>= 128, multiple of 128)
    int32_t         num_res          = 0;       // Wide-residual stream count (>= 1)
    float           eps              = kDefaultEps;
    K3Dtype         stream_dtype     = K3Dtype::FP32;
    K3Dtype         out_dtype        = K3Dtype::FP16;
    bool            raw_read_weights = false;   // false: sigmoid(read_logit[s]); true: raw alpha_s
};

// Dual-read mode (FP32 streams, FP16 WHT output): one pass over streams emits the attention
// RMSNorm (FP32) and the shortcut RMSNorm in FP32 and/or suh-folded WHT-128 FP16 form.
struct OpusK3DualReadParams {
    const float*    streams         = nullptr; // [M, num_res, dim]
    const float*    read_logit_attn = nullptr; // [num_res]
    const float*    norm_w_attn     = nullptr; // Optional [dim]
    float*          attn_norm_out   = nullptr; // [M, dim] FP32
    const float*    read_logit_sc   = nullptr; // [num_res]
    const float*    norm_w_sc       = nullptr; // Optional [dim]
    const uint16_t* suh_f16         = nullptr; // Optional [dim] FP16 bits
    uint16_t*       x_wht_out       = nullptr; // [M, dim] FP16 bits
    float*          sc_norm_out     = nullptr; // Optional [M, dim] FP32
    int32_t         M               = 0;
    int32_t         dim             = 0;
    int32_t         num_res         = 0;
    float           eps             = kDefaultEps;
};

// Write + read mode: streams[s] = streams[s] * ret_s + update * w_s, then K3 on the updated streams,
// touching every stream element once.
struct OpusK3WriteReadParams {
    float*          streams         = nullptr; // [M, num_res, dim], updated in place
    const float*    update          = nullptr; // [M, dim]
    const float*    write_logit     = nullptr; // [num_res]
    const float*    retention_logit = nullptr; // [num_res]
    float           max_forget      = 0.0f;
    const float*    read_logit      = nullptr; // [num_res]
    const float*    norm_w          = nullptr; // Optional [dim]
    const uint16_t* suh_f16         = nullptr; // Optional [dim] FP16 bits
    uint16_t*       x_wht_out       = nullptr; // [M, dim] FP16 bits
    float*          x_norm_out      = nullptr; // Optional [M, dim] FP32
    int32_t         M               = 0;
    int32_t         dim             = 0;
    int32_t         num_res         = 0;
    float           eps             = kDefaultEps;
};

// ----------------------------------------------------------------------------
// Split-Plane FP24 (E8M15) Additive Parameter Structs
// ----------------------------------------------------------------------------
// Each FP32 stream element is stored across two contiguous [M, num_res, dim]
// planes: hi = top 16 bits (uint16_t), lo = bits 15..8 (uint8_t), rounded to
// nearest-even at bit 7 (matches wide_res_fp32_to_fp24_rne bit-for-bit).
struct OpusK3Fp24Params {
    const uint16_t* streams_hi       = nullptr; // [M, num_res, dim] top 16 bits
    const uint8_t*  streams_lo       = nullptr; // [M, num_res, dim] bits 15..8
    const float*    read_logit       = nullptr; // [num_res] FP32
    const float*    norm_w           = nullptr; // Optional [dim] FP32 1-centered gain (nullptr -> 1.0f)
    const uint16_t* suh_f16          = nullptr; // Optional [dim] FP16 bits sign/scale (nullptr -> skip)
    uint16_t*       x_wht_out        = nullptr; // [M, dim] FP16 or BF16 bits (out_dtype)
    float*          x_norm_out       = nullptr; // Optional [M, dim] FP32 unrotated RMSNorm output
    float*          xsum_out         = nullptr; // Optional [M] FP32 sum of rounded x_wht_out row
    int32_t         M                = 0;       // Tokens / rows (> 0)
    int32_t         dim              = 0;       // Hidden dim (>= 128, multiple of 128)
    int32_t         num_res          = 0;       // Wide-residual stream count (>= 1)
    float           eps              = kDefaultEps;
    K3Dtype         out_dtype        = K3Dtype::FP16;
    bool            raw_read_weights = false;   // false: sigmoid(read_logit[s]); true: raw alpha_s
};

// Direct-INT8 output mode: one pass from Split-Plane FP24 wide-residual streams
// -> RMSNorm -> optional suh -> WHT-128 -> FP16-rounded per-row amax -> symmetric INT8 quant.
// The FP16 rounding before absmax matches the legacy FP16 x_rot write followed by
// exl3_mr_wht_quant_i8_only_kernel bit-for-bit, while skipping both HBM round-trips and
// the standalone quantization launch.
struct OpusK3Fp24ToI8Params {
    const uint16_t* streams_hi       = nullptr; // [M, num_res, dim] top 16 bits
    const uint8_t*  streams_lo       = nullptr; // [M, num_res, dim] bits 15..8
    const float*    read_logit       = nullptr; // [num_res] FP32
    const float*    norm_w           = nullptr; // Optional [dim] FP32 1-centered gain (nullptr -> 1.0f)
    const uint16_t* suh_f16          = nullptr; // Optional [dim] FP16 bits sign/scale (nullptr -> skip)
    int8_t*         x_q_i8           = nullptr; // [M, dim] symmetric INT8 output
    float*          s_x              = nullptr; // [M] row scale = row_amax / 127
    int32_t*        row_sum_xq       = nullptr; // [M] sum of quantized INT8 row values
    float*          x_norm_out       = nullptr; // Optional [M, dim] FP32 unrotated RMSNorm output
    int32_t         M                = 0;       // Tokens / rows (> 0)
    int32_t         dim              = 0;       // Hidden dim (>= 128, multiple of 128)
    int32_t         num_res          = 0;       // Wide-residual stream count (>= 1)
    float           eps              = kDefaultEps;
    bool            raw_read_weights = false;   // false: sigmoid(read_logit[s]); true: raw alpha_s
};

struct OpusK3DualReadFp24Params {
    const uint16_t* streams_hi      = nullptr; // [M, num_res, dim] top 16 bits
    const uint8_t*  streams_lo      = nullptr; // [M, num_res, dim] bits 15..8
    const float*    read_logit_attn = nullptr; // [num_res]
    const float*    norm_w_attn     = nullptr; // Optional [dim]
    float*          attn_norm_out   = nullptr; // [M, dim] FP32
    const float*    read_logit_sc   = nullptr; // [num_res]
    const float*    norm_w_sc       = nullptr; // Optional [dim]
    const uint16_t* suh_f16         = nullptr; // Optional [dim] FP16 bits
    uint16_t*       x_wht_out       = nullptr; // [M, dim] FP16 bits
    float*          sc_norm_out     = nullptr; // Optional [M, dim] FP32
    int32_t         M               = 0;
    int32_t         dim             = 0;
    int32_t         num_res         = 0;
    float           eps             = kDefaultEps;
};

struct OpusK3WriteReadFp24Params {
    uint16_t*       streams_hi      = nullptr; // [M, num_res, dim] top 16 bits, updated in place
    uint8_t*        streams_lo      = nullptr; // [M, num_res, dim] bits 15..8, updated in place
    const float*    update          = nullptr; // [M, dim]
    const float*    write_logit     = nullptr; // [num_res]
    const float*    retention_logit = nullptr; // [num_res]
    float           max_forget      = 0.0f;
    const float*    read_logit      = nullptr; // [num_res]
    const float*    norm_w          = nullptr; // Optional [dim]
    const uint16_t* suh_f16         = nullptr; // Optional [dim] FP16 bits
    uint16_t*       x_wht_out       = nullptr; // [M, dim] FP16 bits
    float*          x_norm_out      = nullptr; // Optional [M, dim] FP32
    int32_t         M               = 0;
    int32_t         dim             = 0;
    int32_t         num_res         = 0;
    float           eps             = kDefaultEps;
};

// ----------------------------------------------------------------------------
// Env Gate & Validation Helpers
// ----------------------------------------------------------------------------
inline bool parse_env_truthy(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    if ((v[0] == '1' && v[1] == '\0')) {
        return true;
    }
    auto eq_ci = [](const char* a, const char* b) noexcept {
        for (; *a != '\0' && *b != '\0'; ++a, ++b) {
            const unsigned char ca = static_cast<unsigned char>(*a);
            const unsigned char cb = static_cast<unsigned char>(*b);
            if (std::tolower(ca) != std::tolower(cb)) {
                return false;
            }
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(v, "true") || eq_ci(v, "yes") || eq_ci(v, "on");
}

inline bool opus_k3_fused_wht_enabled() noexcept {
    return parse_env_truthy(hf::env::get(kEnvGateName));
}

// Direct-INT8 output mode (read via hf::env::get, so the MEGASLOT_* spelling is honored too).
inline bool opus_k3_direct_i8_enabled() noexcept {
    return parse_env_truthy(hf::env::get(kEnvDirectI8Name));
}

inline bool validate_opus_k3_params(const OpusK3Params& p) noexcept {
    if (!p.streams || !p.read_logit || !p.x_wht_out) {
        return false;
    }
    if (p.M <= 0 || p.dim < kWhtBlockSize || (p.dim % kWhtBlockSize) != 0 || p.num_res <= 0) {
        return false;
    }
    if (!std::isfinite(p.eps) || p.eps < 0.0f) {
        return false;
    }
    if (p.stream_dtype != K3Dtype::FP32 &&
        p.stream_dtype != K3Dtype::FP16 &&
        p.stream_dtype != K3Dtype::BF16) {
        return false;
    }
    if (p.out_dtype != K3Dtype::FP16 && p.out_dtype != K3Dtype::BF16) {
        return false;
    }
    return true;
}

inline bool validate_opus_k3_dual_read_params(const OpusK3DualReadParams& p) noexcept {
    return p.streams && p.read_logit_attn && p.attn_norm_out && p.read_logit_sc && p.x_wht_out &&
           p.M > 0 && p.dim >= kWhtBlockSize && (p.dim % kWhtBlockSize) == 0 && p.num_res > 0 &&
           std::isfinite(p.eps) && p.eps >= 0.0f;
}

inline bool validate_opus_k3_write_read_params(const OpusK3WriteReadParams& p) noexcept {
    return p.streams && p.update && p.write_logit && p.retention_logit && p.read_logit && p.x_wht_out &&
           p.M > 0 && p.dim >= kWhtBlockSize && (p.dim % kWhtBlockSize) == 0 && p.num_res > 0 &&
           std::isfinite(p.eps) && p.eps >= 0.0f && std::isfinite(p.max_forget);
}

inline bool validate_opus_k3_fp24_params(const OpusK3Fp24Params& p) noexcept {
    if (!p.streams_hi || !p.streams_lo || !p.read_logit || !p.x_wht_out) {
        return false;
    }
    if (p.M <= 0 || p.dim < kWhtBlockSize || (p.dim % kWhtBlockSize) != 0 || p.num_res <= 0) {
        return false;
    }
    if (!std::isfinite(p.eps) || p.eps < 0.0f) {
        return false;
    }
    return p.out_dtype == K3Dtype::FP16 || p.out_dtype == K3Dtype::BF16;
}

inline bool validate_opus_k3_fp24_to_i8_params(const OpusK3Fp24ToI8Params& p) noexcept {
    if (!p.streams_hi || !p.streams_lo || !p.read_logit ||
        !p.x_q_i8 || !p.s_x || !p.row_sum_xq) {
        return false;
    }
    if (p.M <= 0 || p.dim < kWhtBlockSize || (p.dim % kWhtBlockSize) != 0 || p.num_res <= 0) {
        return false;
    }
    return std::isfinite(p.eps) && p.eps >= 0.0f;
}

inline bool validate_opus_k3_dual_read_fp24_params(const OpusK3DualReadFp24Params& p) noexcept {
    return p.streams_hi && p.streams_lo && p.read_logit_attn && p.attn_norm_out &&
           p.read_logit_sc && p.x_wht_out &&
           p.M > 0 && p.dim >= kWhtBlockSize && (p.dim % kWhtBlockSize) == 0 && p.num_res > 0 &&
           std::isfinite(p.eps) && p.eps >= 0.0f;
}

inline bool validate_opus_k3_write_read_fp24_params(const OpusK3WriteReadFp24Params& p) noexcept {
    return p.streams_hi && p.streams_lo && p.update && p.write_logit && p.retention_logit &&
           p.read_logit && p.x_wht_out &&
           p.M > 0 && p.dim >= kWhtBlockSize && (p.dim % kWhtBlockSize) == 0 && p.num_res > 0 &&
           std::isfinite(p.eps) && p.eps >= 0.0f && std::isfinite(p.max_forget);
}

// Split-Plane FP24 (E8M15) encode/decode helpers (matches nemochonk_kernels.cu:2030-2044 bit-for-bit).
inline void k3_fp32_to_fp24_rne(float v, uint16_t& hi, uint8_t& lo) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    const bool is_special = ((bits & 0x7F800000u) == 0x7F800000u);
    const uint32_t lsb = (bits >> 8) & 1u;
    const uint32_t rb = is_special ? bits : (bits + 0x7Fu + lsb);
    const uint32_t safe = (!is_special && ((rb & 0x7F800000u) == 0x7F800000u))
                              ? ((bits & 0x80000000u) | 0x7F7FFF00u)
                              : rb;
    hi = static_cast<uint16_t>(safe >> 16);
    lo = static_cast<uint8_t>((safe >> 8) & 0xFFu);
}

inline float k3_fp24_to_fp32(uint16_t hi, uint8_t lo) noexcept {
    return std::bit_cast<float>((static_cast<uint32_t>(hi) << 16) | (static_cast<uint32_t>(lo) << 8));
}

inline float k3_sigmoid_safe(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x)))
                       : (std::exp(x) / (1.0f + std::exp(x)));
}

inline double k3_sigmoid_safe_f64(double x) noexcept {
    return (x >= 0.0) ? (1.0 / (1.0 + std::exp(-x)))
                      : (std::exp(x) / (1.0 + std::exp(x)));
}

// ----------------------------------------------------------------------------
// Portable IEEE-754 Binary16 / BFloat16 Round-to-Nearest-Even Helpers (UB-free)
// ----------------------------------------------------------------------------
inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp        = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    uint32_t mant       = static_cast<uint32_t>(h & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        // Normalize subnormal FP16 value into FP32.
        exp = 1u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            --exp;
        }
        mant &= 0x03FFu;
        const uint32_t f_exp = exp + (127u - 15u);
        return std::bit_cast<float>(sign | (f_exp << 23) | (mant << 13));
    }
    if (exp == 0x1Fu) {
        const uint32_t f_mant = (mant != 0u) ? ((mant << 13) | 0x00400000u) : 0u;
        return std::bit_cast<float>(sign | 0x7F800000u | f_mant);
    }
    const uint32_t f_exp = exp + (127u - 15u);
    return std::bit_cast<float>(sign | (f_exp << 23) | (mant << 13));
}

inline uint16_t f32_to_f16_bits_rne(float x) noexcept {
    const uint32_t f    = std::bit_cast<uint32_t>(x);
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    const int32_t  exp  = static_cast<int32_t>((f >> 23) & 0xFFu);
    const uint32_t mant = f & 0x007FFFFFu;

    if (exp == 255) {
        if (mant != 0u) {
            uint16_t payload = static_cast<uint16_t>(mant >> 13);
            if (payload == 0u) payload = 1u;
            return static_cast<uint16_t>(sign | 0x7E00u | payload);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    const int32_t h_exp = exp - 127 + 15;
    if (h_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> inf
    }
    if (h_exp <= 0) {
        if (h_exp < -10) {
            return sign; // underflow -> signed zero
        }
        // Subnormal with IEEE round-to-nearest-even.
        const uint32_t m_full = mant | 0x00800000u;
        const uint32_t shift  = static_cast<uint32_t>(14 - h_exp); // in [14, 24]
        const uint32_t base   = m_full >> shift;
        const uint32_t rem    = m_full & ((1u << shift) - 1u);
        const uint32_t half   = 1u << (shift - 1u);
        const uint32_t inc    = (rem > half || (rem == half && (base & 1u) != 0u)) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (base + inc));
    }

    // Normal FP16 with IEEE round-to-nearest-even.
    const uint32_t base = (static_cast<uint32_t>(h_exp) << 10) | (mant >> 13);
    const uint32_t rem  = mant & 0x1FFFu;
    const uint32_t inc  = (rem > 0x1000u || (rem == 0x1000u && (base & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(sign | (base + inc));
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_bits_rne(float x) noexcept {
    const uint32_t f = std::bit_cast<uint32_t>(x);
    if ((f & 0x7F800000u) == 0x7F800000u && (f & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((f >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t lsb  = (f >> 16) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((f + bias) >> 16);
}

inline float load_stream_elem_f32(const void* streams, size_t idx, K3Dtype dt) noexcept {
    if (dt == K3Dtype::FP32) {
        return static_cast<const float*>(streams)[idx];
    }
    if (dt == K3Dtype::FP16) {
        return f16_bits_to_f32(static_cast<const uint16_t*>(streams)[idx]);
    }
    return bf16_bits_to_f32(static_cast<const uint16_t*>(streams)[idx]);
}

inline uint16_t encode_out_elem_rne(float x, K3Dtype dt) noexcept {
    return (dt == K3Dtype::FP16) ? f32_to_f16_bits_rne(x) : f32_to_bf16_bits_rne(x);
}

inline float decode_out_elem_f32(uint16_t bits, K3Dtype dt) noexcept {
    return (dt == K3Dtype::FP16) ? f16_bits_to_f32(bits) : bf16_bits_to_f32(bits);
}

// ----------------------------------------------------------------------------
// Exact CPU References (WHT-128, Wave32 Shuffle Mirror, and Fused K3)
// ----------------------------------------------------------------------------
inline void wht128_cpu_f32(float v[kWhtBlockSize]) noexcept {
    for (int st = 1; st < kWhtBlockSize; st <<= 1) {
        for (int i = 0; i < kWhtBlockSize; ++i) {
            if ((i & st) == 0) {
                const float a = v[i];
                const float b = v[i + st];
                v[i]      = a + b;
                v[i + st] = a - b;
            }
        }
    }
    for (int i = 0; i < kWhtBlockSize; ++i) {
        v[i] *= kWhtInvSqrt128;
    }
}

inline void wht128_cpu_f64(double v[kWhtBlockSize]) noexcept {
    for (int st = 1; st < kWhtBlockSize; st <<= 1) {
        for (int i = 0; i < kWhtBlockSize; ++i) {
            if ((i & st) == 0) {
                const double a = v[i];
                const double b = v[i + st];
                v[i]      = a + b;
                v[i + st] = a - b;
            }
        }
    }
    for (int i = 0; i < kWhtBlockSize; ++i) {
        v[i] *= kWhtInvSqrt128D;
    }
}

// Bit-accurate lane-by-lane mirror of the GPU kernel's Wave32 ds_swizzle WHT-128.
inline void wht128_wave32_emu_f32(float out[kWhtBlockSize], const float in[kWhtBlockSize]) noexcept {
    float r[32][4];
    for (int lane = 0; lane < 32; ++lane) {
        const float v0 = in[lane * 4 + 0];
        const float v1 = in[lane * 4 + 1];
        const float v2 = in[lane * 4 + 2];
        const float v3 = in[lane * 4 + 3];
        const float a0 = v0 + v1;
        const float a1 = v0 - v1;
        const float a2 = v2 + v3;
        const float a3 = v2 - v3;
        r[lane][0] = a0 + a2;
        r[lane][1] = a1 + a3;
        r[lane][2] = a0 - a2;
        r[lane][3] = a1 - a3;
    }
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float next[32][4];
        for (int lane = 0; lane < 32; ++lane) {
            const int peer = lane ^ mask;
            const bool neg = (lane & mask) != 0;
            for (int k = 0; k < 4; ++k) {
                const float x = r[lane][k];
                const float p = r[peer][k];
                next[lane][k] = neg ? (p - x) : (x + p);
            }
        }
        std::memcpy(r, next, sizeof(r));
    }
    for (int lane = 0; lane < 32; ++lane) {
        for (int k = 0; k < 4; ++k) {
            out[lane * 4 + k] = r[lane][k] * kWhtInvSqrt128;
        }
    }
}

// Exact FP32 CPU mirror of the fused K3 kernel.
inline bool opus_k3_fused_res_rmsnorm_wht128_cpu(const OpusK3Params& p) noexcept {
    if (!validate_opus_k3_params(p)) {
        return false;
    }
    const int32_t M        = p.M;
    const int32_t D        = p.dim;
    const int32_t R        = p.num_res;
    const int32_t n_blocks = D / kWhtBlockSize;
    const float   inv_d    = 1.0f / static_cast<float>(D);

    for (int32_t m = 0; m < M; ++m) {
        const size_t row_base = static_cast<size_t>(m) * static_cast<size_t>(R) * static_cast<size_t>(D);
        const size_t tok_off  = static_cast<size_t>(m) * static_cast<size_t>(D);

        float sq = 0.0f;
        for (int32_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int32_t s = 0; s < R; ++s) {
                const float w_s = p.raw_read_weights ? p.read_logit[s] : k3_sigmoid_safe(p.read_logit[s]);
                const float v   = load_stream_elem_f32(
                    p.streams, row_base + static_cast<size_t>(s) * static_cast<size_t>(D) + static_cast<size_t>(d),
                    p.stream_dtype);
                acc = std::fmaf(w_s, v, acc);
            }
            sq = std::fmaf(acc, acc, sq);
        }
        const float inv_rms = 1.0f / std::sqrt(sq * inv_d + p.eps);

        float row_sum = 0.0f;
        for (int32_t kb = 0; kb < n_blocks; ++kb) {
            float blk_in[kWhtBlockSize];
            float blk_out[kWhtBlockSize];
            const int32_t d0 = kb * kWhtBlockSize;
            for (int32_t i = 0; i < kWhtBlockSize; ++i) {
                const int32_t d = d0 + i;
                float acc = 0.0f;
                for (int32_t s = 0; s < R; ++s) {
                    const float w_s = p.raw_read_weights ? p.read_logit[s] : k3_sigmoid_safe(p.read_logit[s]);
                    const float v   = load_stream_elem_f32(
                        p.streams,
                        row_base + static_cast<size_t>(s) * static_cast<size_t>(D) + static_cast<size_t>(d),
                        p.stream_dtype);
                    acc = std::fmaf(w_s, v, acc);
                }
                const float nw = p.norm_w ? p.norm_w[d] : 1.0f;
                const float xn = acc * (inv_rms * nw);
                if (p.x_norm_out) {
                    p.x_norm_out[tok_off + static_cast<size_t>(d)] = xn;
                }
                const float su = p.suh_f16 ? f16_bits_to_f32(p.suh_f16[d]) : 1.0f;
                blk_in[i] = xn * su;
            }
            wht128_wave32_emu_f32(blk_out, blk_in);
            for (int32_t i = 0; i < kWhtBlockSize; ++i) {
                const uint16_t bits = encode_out_elem_rne(blk_out[i], p.out_dtype);
                p.x_wht_out[tok_off + static_cast<size_t>(d0 + i)] = bits;
                if (p.xsum_out) {
                    row_sum += decode_out_elem_f32(bits, p.out_dtype);
                }
            }
        }
        if (p.xsum_out) {
            p.xsum_out[m] = row_sum;
        }
    }
    return true;
}

// Independent double-precision ground truth (for verification without self-comparison).
inline bool opus_k3_fused_res_rmsnorm_wht128_cpu_f64_ref(
    const OpusK3Params& p,
    double* x_norm_f64,
    double* x_wht_f64,
    double* xsum_f64 = nullptr) noexcept
{
    if (!validate_opus_k3_params(p) || !x_wht_f64) {
        return false;
    }
    const int32_t M        = p.M;
    const int32_t D        = p.dim;
    const int32_t R        = p.num_res;
    const int32_t n_blocks = D / kWhtBlockSize;

    for (int32_t m = 0; m < M; ++m) {
        const size_t row_base = static_cast<size_t>(m) * static_cast<size_t>(R) * static_cast<size_t>(D);
        const size_t tok_off  = static_cast<size_t>(m) * static_cast<size_t>(D);

        double sq = 0.0;
        for (int32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int32_t s = 0; s < R; ++s) {
                const double w_s = p.raw_read_weights
                                       ? static_cast<double>(p.read_logit[s])
                                       : k3_sigmoid_safe_f64(static_cast<double>(p.read_logit[s]));
                const double v = static_cast<double>(load_stream_elem_f32(
                    p.streams,
                    row_base + static_cast<size_t>(s) * static_cast<size_t>(D) + static_cast<size_t>(d),
                    p.stream_dtype));
                acc += w_s * v;
            }
            sq += acc * acc;
        }
        const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(D) + static_cast<double>(p.eps));

        double row_sum = 0.0;
        for (int32_t kb = 0; kb < n_blocks; ++kb) {
            double blk[kWhtBlockSize];
            const int32_t d0 = kb * kWhtBlockSize;
            for (int32_t i = 0; i < kWhtBlockSize; ++i) {
                const int32_t d = d0 + i;
                double acc = 0.0;
                for (int32_t s = 0; s < R; ++s) {
                    const double w_s = p.raw_read_weights
                                           ? static_cast<double>(p.read_logit[s])
                                           : k3_sigmoid_safe_f64(static_cast<double>(p.read_logit[s]));
                    const double v = static_cast<double>(load_stream_elem_f32(
                        p.streams,
                        row_base + static_cast<size_t>(s) * static_cast<size_t>(D) + static_cast<size_t>(d),
                        p.stream_dtype));
                    acc += w_s * v;
                }
                const double nw = p.norm_w ? static_cast<double>(p.norm_w[d]) : 1.0;
                const double xn = acc * inv_rms * nw;
                if (x_norm_f64) {
                    x_norm_f64[tok_off + static_cast<size_t>(d)] = xn;
                }
                const double su = p.suh_f16 ? static_cast<double>(f16_bits_to_f32(p.suh_f16[d])) : 1.0;
                blk[i] = xn * su;
            }
            wht128_cpu_f64(blk);
            for (int32_t i = 0; i < kWhtBlockSize; ++i) {
                x_wht_f64[tok_off + static_cast<size_t>(d0 + i)] = blk[i];
                row_sum += blk[i];
            }
        }
        if (xsum_f64) {
            xsum_f64[m] = row_sum;
        }
    }
    return true;
}

// CPU mirrors of the dual-read and write+read modes.
inline bool opus_k3_dual_read_cpu(const OpusK3DualReadParams& p) noexcept {
    if (!validate_opus_k3_dual_read_params(p)) {
        return false;
    }
    const size_t D = static_cast<size_t>(p.dim);
    const size_t R = static_cast<size_t>(p.num_res);
    for (size_t m = 0; m < static_cast<size_t>(p.M); ++m) {
        const float* row = p.streams + m * R * D;
        float* out = p.attn_norm_out + m * D;
        float sq = 0.0f;
        for (size_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (size_t s = 0; s < R; ++s) {
                acc = std::fmaf(k3_sigmoid_safe(p.read_logit_attn[s]), row[s * D + d], acc);
            }
            out[d] = acc;
            sq = std::fmaf(acc, acc, sq);
        }
        const float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(p.dim) + p.eps);
        for (size_t d = 0; d < D; ++d) {
            out[d] = out[d] * inv_rms * (p.norm_w_attn ? p.norm_w_attn[d] : 1.0f);
        }
    }
    OpusK3Params k{};
    k.streams = p.streams;
    k.read_logit = p.read_logit_sc;
    k.norm_w = p.norm_w_sc;
    k.suh_f16 = p.suh_f16;
    k.x_wht_out = p.x_wht_out;
    k.x_norm_out = p.sc_norm_out;
    k.M = p.M;
    k.dim = p.dim;
    k.num_res = p.num_res;
    k.eps = p.eps;
    return opus_k3_fused_res_rmsnorm_wht128_cpu(k);
}

inline bool opus_k3_write_read_cpu(const OpusK3WriteReadParams& p) noexcept {
    if (!validate_opus_k3_write_read_params(p)) {
        return false;
    }
    const size_t D = static_cast<size_t>(p.dim);
    const size_t R = static_cast<size_t>(p.num_res);
    for (size_t m = 0; m < static_cast<size_t>(p.M); ++m) {
        for (size_t s = 0; s < R; ++s) {
            const float w_s = 2.0f * k3_sigmoid_safe(p.write_logit[s]);
            const float ret_s = 1.0f - p.max_forget * k3_sigmoid_safe(-p.retention_logit[s]);
            float* sp = p.streams + (m * R + s) * D;
            for (size_t d = 0; d < D; ++d) {
                sp[d] = std::fmaf(sp[d], ret_s, p.update[m * D + d] * w_s);
            }
        }
    }
    OpusK3Params k{};
    k.streams = p.streams;
    k.read_logit = p.read_logit;
    k.norm_w = p.norm_w;
    k.suh_f16 = p.suh_f16;
    k.x_wht_out = p.x_wht_out;
    k.x_norm_out = p.x_norm_out;
    k.M = p.M;
    k.dim = p.dim;
    k.num_res = p.num_res;
    k.eps = p.eps;
    return opus_k3_fused_res_rmsnorm_wht128_cpu(k);
}

// ----------------------------------------------------------------------------
// Split-Plane FP24 (E8M15) CPU Mirrors
// ----------------------------------------------------------------------------
inline bool opus_k3_fused_norm_wht_fp24_cpu(const OpusK3Fp24Params& p) noexcept {
    if (!validate_opus_k3_fp24_params(p)) {
        return false;
    }
    const int32_t M        = p.M;
    const int32_t D        = p.dim;
    const int32_t R        = p.num_res;
    const int32_t n_blocks = D / kWhtBlockSize;
    const float   inv_d    = 1.0f / static_cast<float>(D);

    for (int32_t m = 0; m < M; ++m) {
        const size_t row_base = static_cast<size_t>(m) * static_cast<size_t>(R) * static_cast<size_t>(D);
        const size_t tok_off  = static_cast<size_t>(m) * static_cast<size_t>(D);

        float sq = 0.0f;
        for (int32_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int32_t s = 0; s < R; ++s) {
                const float w_s = p.raw_read_weights ? p.read_logit[s] : k3_sigmoid_safe(p.read_logit[s]);
                const size_t idx = row_base + static_cast<size_t>(s) * static_cast<size_t>(D) + static_cast<size_t>(d);
                const float v   = k3_fp24_to_fp32(p.streams_hi[idx], p.streams_lo[idx]);
                acc = std::fmaf(w_s, v, acc);
            }
            sq = std::fmaf(acc, acc, sq);
        }
        const float inv_rms = 1.0f / std::sqrt(sq * inv_d + p.eps);

        float row_sum = 0.0f;
        for (int32_t kb = 0; kb < n_blocks; ++kb) {
            float blk_in[kWhtBlockSize];
            float blk_out[kWhtBlockSize];
            const int32_t d0 = kb * kWhtBlockSize;
            for (int32_t i = 0; i < kWhtBlockSize; ++i) {
                const int32_t d = d0 + i;
                float acc = 0.0f;
                for (int32_t s = 0; s < R; ++s) {
                    const float w_s = p.raw_read_weights ? p.read_logit[s] : k3_sigmoid_safe(p.read_logit[s]);
                    const size_t idx = row_base + static_cast<size_t>(s) * static_cast<size_t>(D) + static_cast<size_t>(d);
                    const float v   = k3_fp24_to_fp32(p.streams_hi[idx], p.streams_lo[idx]);
                    acc = std::fmaf(w_s, v, acc);
                }
                const float nw = p.norm_w ? p.norm_w[d] : 1.0f;
                const float xn = acc * (inv_rms * nw);
                if (p.x_norm_out) {
                    p.x_norm_out[tok_off + static_cast<size_t>(d)] = xn;
                }
                const float su = p.suh_f16 ? f16_bits_to_f32(p.suh_f16[d]) : 1.0f;
                blk_in[i] = xn * su;
            }
            wht128_wave32_emu_f32(blk_out, blk_in);
            for (int32_t i = 0; i < kWhtBlockSize; ++i) {
                const uint16_t bits = encode_out_elem_rne(blk_out[i], p.out_dtype);
                p.x_wht_out[tok_off + static_cast<size_t>(d0 + i)] = bits;
                if (p.xsum_out) {
                    row_sum += decode_out_elem_f32(bits, p.out_dtype);
                }
            }
        }
        if (p.xsum_out) {
            p.xsum_out[m] = row_sum;
        }
    }
    return true;
}

inline bool opus_k3_fused_norm_wht_fp24_to_i8_cpu(const OpusK3Fp24ToI8Params& p) noexcept {
    if (!validate_opus_k3_fp24_to_i8_params(p)) {
        return false;
    }
    const int32_t M        = p.M;
    const int32_t D        = p.dim;
    const int32_t R        = p.num_res;
    const int32_t n_blocks = D / kWhtBlockSize;
    const float   inv_d    = 1.0f / static_cast<float>(D);
    std::vector<uint16_t> rounded_half(static_cast<size_t>(D));

    for (int32_t m = 0; m < M; ++m) {
        const size_t row_base = static_cast<size_t>(m) * static_cast<size_t>(R) * static_cast<size_t>(D);
        const size_t tok_off  = static_cast<size_t>(m) * static_cast<size_t>(D);

        float sq = 0.0f;
        for (int32_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int32_t s = 0; s < R; ++s) {
                const float w_s = p.raw_read_weights ? p.read_logit[s] : k3_sigmoid_safe(p.read_logit[s]);
                const size_t idx = row_base + static_cast<size_t>(s) * static_cast<size_t>(D) + static_cast<size_t>(d);
                acc = std::fmaf(w_s, k3_fp24_to_fp32(p.streams_hi[idx], p.streams_lo[idx]), acc);
            }
            sq = std::fmaf(acc, acc, sq);
        }
        const float inv_rms = 1.0f / std::sqrt(sq * inv_d + p.eps);

        float row_amax = 0.0f;
        for (int32_t kb = 0; kb < n_blocks; ++kb) {
            float blk_in[kWhtBlockSize];
            float blk_out[kWhtBlockSize];
            const int32_t d0 = kb * kWhtBlockSize;
            for (int32_t i = 0; i < kWhtBlockSize; ++i) {
                const int32_t d = d0 + i;
                float acc = 0.0f;
                for (int32_t s = 0; s < R; ++s) {
                    const float w_s = p.raw_read_weights ? p.read_logit[s] : k3_sigmoid_safe(p.read_logit[s]);
                    const size_t idx = row_base + static_cast<size_t>(s) * static_cast<size_t>(D) + static_cast<size_t>(d);
                    acc = std::fmaf(w_s, k3_fp24_to_fp32(p.streams_hi[idx], p.streams_lo[idx]), acc);
                }
                const float nw = p.norm_w ? p.norm_w[d] : 1.0f;
                const float xn = acc * (inv_rms * nw);
                if (p.x_norm_out) {
                    p.x_norm_out[tok_off + static_cast<size_t>(d)] = xn;
                }
                const float su = p.suh_f16 ? f16_bits_to_f32(p.suh_f16[d]) : 1.0f;
                blk_in[i] = xn * su;
            }
            wht128_wave32_emu_f32(blk_out, blk_in);
            for (int32_t i = 0; i < kWhtBlockSize; ++i) {
                const uint16_t bits = f32_to_f16_bits_rne(blk_out[i]);
                rounded_half[static_cast<size_t>(d0 + i)] = bits;
                const float v = f16_bits_to_f32(bits);
                row_amax = std::fmax(row_amax, std::fabs(v));
            }
        }

        const float s_x = row_amax * (1.0f / 127.0f);
        const float inv_s = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        p.s_x[m] = s_x;

        int32_t row_sum = 0;
        for (int32_t d = 0; d < D; ++d) {
            const float v = f16_bits_to_f32(rounded_half[static_cast<size_t>(d)]);
            int32_t q = static_cast<int32_t>(std::nearbyint(v * inv_s));
            if (q > 127) q = 127;
            else if (q < -127) q = -127;
            p.x_q_i8[tok_off + static_cast<size_t>(d)] = static_cast<int8_t>(q);
            row_sum += q;
        }
        p.row_sum_xq[m] = row_sum;
    }
    return true;
}

inline bool opus_k3_dual_read_fp24_cpu(const OpusK3DualReadFp24Params& p) noexcept {
    if (!validate_opus_k3_dual_read_fp24_params(p)) {
        return false;
    }
    const size_t D = static_cast<size_t>(p.dim);
    const size_t R = static_cast<size_t>(p.num_res);
    for (size_t m = 0; m < static_cast<size_t>(p.M); ++m) {
        const size_t row_base = m * R * D;
        float* out = p.attn_norm_out + m * D;
        float sq = 0.0f;
        for (size_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (size_t s = 0; s < R; ++s) {
                const size_t idx = row_base + s * D + d;
                const float v = k3_fp24_to_fp32(p.streams_hi[idx], p.streams_lo[idx]);
                acc = std::fmaf(k3_sigmoid_safe(p.read_logit_attn[s]), v, acc);
            }
            out[d] = acc;
            sq = std::fmaf(acc, acc, sq);
        }
        const float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(p.dim) + p.eps);
        for (size_t d = 0; d < D; ++d) {
            out[d] = out[d] * inv_rms * (p.norm_w_attn ? p.norm_w_attn[d] : 1.0f);
        }
    }
    OpusK3Fp24Params k{};
    k.streams_hi = p.streams_hi;
    k.streams_lo = p.streams_lo;
    k.read_logit = p.read_logit_sc;
    k.norm_w     = p.norm_w_sc;
    k.suh_f16    = p.suh_f16;
    k.x_wht_out  = p.x_wht_out;
    k.x_norm_out = p.sc_norm_out;
    k.M          = p.M;
    k.dim        = p.dim;
    k.num_res    = p.num_res;
    k.eps        = p.eps;
    k.out_dtype  = K3Dtype::FP16;
    return opus_k3_fused_norm_wht_fp24_cpu(k);
}

inline bool opus_k3_write_read_fp24_cpu(const OpusK3WriteReadFp24Params& p) noexcept {
    if (!validate_opus_k3_write_read_fp24_params(p)) {
        return false;
    }
    const size_t D        = static_cast<size_t>(p.dim);
    const size_t R        = static_cast<size_t>(p.num_res);
    const int32_t n_blocks = p.dim / kWhtBlockSize;
    const float inv_d     = 1.0f / static_cast<float>(p.dim);

    // Match the GPU kernel & wide_res_write_and_dual_read_rmsnorm_fp24_kernel:
    // store RNE FP24 (hi, lo), and accumulate mix from the register FP32 updated value.
    // Pass 1 computes inv_rms without mutating streams; pass 2 mutates & emits from upd.
    for (size_t m = 0; m < static_cast<size_t>(p.M); ++m) {
        const size_t row_base = m * R * D;
        const size_t tok_off  = m * D;

        float sq = 0.0f;
        for (size_t d = 0; d < D; ++d) {
            const float u = p.update[tok_off + d];
            float mix = 0.0f;
            for (size_t s = 0; s < R; ++s) {
                const float w_s   = 2.0f * k3_sigmoid_safe(p.write_logit[s]);
                const float ret_s = 1.0f - p.max_forget * k3_sigmoid_safe(-p.retention_logit[s]);
                const float r_s   = k3_sigmoid_safe(p.read_logit[s]);
                const size_t idx  = row_base + s * D + d;
                const float prev  = k3_fp24_to_fp32(p.streams_hi[idx], p.streams_lo[idx]);
                const float upd   = std::fmaf(prev, ret_s, u * w_s);
                mix = std::fmaf(r_s, upd, mix);
            }
            sq = std::fmaf(mix, mix, sq);
        }
        const float inv_rms = 1.0f / std::sqrt(sq * inv_d + p.eps);

        for (int32_t kb = 0; kb < n_blocks; ++kb) {
            float blk_in[kWhtBlockSize];
            float blk_out[kWhtBlockSize];
            const size_t d0 = static_cast<size_t>(kb) * static_cast<size_t>(kWhtBlockSize);
            for (int32_t i = 0; i < kWhtBlockSize; ++i) {
                const size_t d = d0 + static_cast<size_t>(i);
                const float u = p.update[tok_off + d];
                float mix = 0.0f;
                for (size_t s = 0; s < R; ++s) {
                    const float w_s   = 2.0f * k3_sigmoid_safe(p.write_logit[s]);
                    const float ret_s = 1.0f - p.max_forget * k3_sigmoid_safe(-p.retention_logit[s]);
                    const float r_s   = k3_sigmoid_safe(p.read_logit[s]);
                    const size_t idx  = row_base + s * D + d;
                    const float prev  = k3_fp24_to_fp32(p.streams_hi[idx], p.streams_lo[idx]);
                    const float upd   = std::fmaf(prev, ret_s, u * w_s);
                    uint16_t hi = 0u;
                    uint8_t  lo = 0u;
                    k3_fp32_to_fp24_rne(upd, hi, lo);
                    p.streams_hi[idx] = hi;
                    p.streams_lo[idx] = lo;
                    mix = std::fmaf(r_s, upd, mix);
                }
                const float nw = p.norm_w ? p.norm_w[d] : 1.0f;
                const float xn = mix * (inv_rms * nw);
                if (p.x_norm_out) {
                    p.x_norm_out[tok_off + d] = xn;
                }
                const float su = p.suh_f16 ? f16_bits_to_f32(p.suh_f16[d]) : 1.0f;
                blk_in[i] = xn * su;
            }
            wht128_wave32_emu_f32(blk_out, blk_in);
            for (int32_t i = 0; i < kWhtBlockSize; ++i) {
                p.x_wht_out[tok_off + d0 + static_cast<size_t>(i)] =
                    f32_to_f16_bits_rne(blk_out[i]);
            }
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Production Launcher Declaration (defined in nemochonk_opus_k3_fused_norm_wht.cu)
// ----------------------------------------------------------------------------
// Returns true iff the kernel was launched (or executed on CPU stub build).
// Returns false when params are invalid, when gated off (force_enable == false
// && !opus_k3_fused_wht_enabled()), or on HIP launch error.
bool launch_opus_k3_fused_res_rmsnorm_wht128(
    const OpusK3Params& params,
    StreamHandle stream = nullptr,
    bool force_enable = false);

// Both return false only when nothing was launched (invalid params, dim not 3072/4096, or
// misaligned pointers), so the caller can run its separate kernels instead. The caller checks
// launch errors with hipPeekAtLastError.
bool launch_opus_k3_dual_read(const OpusK3DualReadParams& params, StreamHandle stream = nullptr);
bool launch_opus_k3_write_read(const OpusK3WriteReadParams& params, StreamHandle stream = nullptr);

// Split-Plane FP24 (E8M15) additive launchers (mirrors of the three FP32 launchers above).
bool launch_opus_k3_fused_norm_wht_fp24(
    const OpusK3Fp24Params& params,
    StreamHandle stream = nullptr,
    bool force_enable = false);
// Direct-INT8 variant: one pass FP24 streams -> RMSNorm -> suh -> WHT-128 ->
// FP16-rounded absmax -> symmetric INT8 quant (x_q_i8, s_x, row_sum_xq).
// Additive; existing signatures unchanged. Returns false (nothing launched) unless
// force_enable or both NEFON_OPUS_K3_DIRECT_I8 and NEFON_OPUS_K3_FUSED_WHT are on,
// or on invalid params / misaligned outputs / HIP launch error; x_norm_out stays optional.
bool launch_opus_k3_fused_norm_wht_fp24_to_i8(
    const OpusK3Fp24ToI8Params& params,
    StreamHandle stream = nullptr,
    bool force_enable = false);
bool launch_opus_k3_dual_read_fp24(
    const OpusK3DualReadFp24Params& params,
    StreamHandle stream = nullptr);
bool launch_opus_k3_write_read_fp24(
    const OpusK3WriteReadFp24Params& params,
    StreamHandle stream = nullptr);

}  // namespace opus_k3
}  // namespace nemochonk
}  // namespace hf
