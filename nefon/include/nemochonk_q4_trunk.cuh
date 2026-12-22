#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(NEFON_USE_HIP)
#include <cuda_runtime.h>
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(NEFON_USE_HIP)
#include <cuda_fp16.h>
#endif
#define NEMOCHONK_Q4_HAS_CUDA_STREAM 1
#elif defined(__has_include)
#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define NEMOCHONK_Q4_HAS_CUDA_STREAM 1
#endif
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEMOCHONK_Q4_HD __host__ __device__ __forceinline__
#else
#define NEMOCHONK_Q4_HD inline
#endif

namespace hf {
namespace nemochonk {

// ============================================================================
// Q4Sym32 Dense Trunk Format (Symmetric Group-32 4-Bit + FP16 Group Scales)
//
// Layout for weight matrix W[rows, cols] (cols % 32 == 0):
//   - q4     : uint8_t[rows * (cols / 2)]
//              Two signed 4-bit integers q0, q1 in [-7, +7], stored with +8
//              offset in [1, 15]:
//                byte = ((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4)
//              Exact zero encodes as nibble 8 (packed zero pair = 0x88).
//   - scales : uint16_t[rows * (cols / 32)]
//              IEEE-754 binary16 (FP16) per-32-element group scale
//              s = max_abs / 7.0f.
//
// Footprint: (32 * 4 + 16) / 32 = 4.50 bits/weight = 0.5625 bytes/param.
// ============================================================================

constexpr int    kQ4TrunkGroupSize      = 32;
constexpr int    kQ4TrunkZeroNibble     = 8;
constexpr float  kQ4TrunkBitsPerWeight  = 4.5f;
constexpr double kQ4TrunkBytesPerParam  = 0.5625;

constexpr size_t q4_trunk_q4_bytes(int rows, int cols) noexcept {
    return (rows > 0 && cols > 0)
        ? (static_cast<size_t>(rows) * static_cast<size_t>(cols >> 1))
        : 0u;
}

constexpr size_t q4_trunk_scale_bytes(int rows, int cols) noexcept {
    return (rows > 0 && cols > 0)
        ? (static_cast<size_t>(rows) * static_cast<size_t>(cols >> 5) * sizeof(uint16_t))
        : 0u;
}

constexpr size_t q4_trunk_total_bytes(int rows, int cols) noexcept {
    return q4_trunk_q4_bytes(rows, cols) + q4_trunk_scale_bytes(rows, cols);
}

// Required number of elements in d_scratch_vals and d_scratch_idx for
// launch_q4_trunk_gemv_argmax_f32 (Stage 1 evaluates 4 output rows per CTA).
constexpr int q4_trunk_argmax_scratch_elems(int rows) noexcept {
    return (rows > 0) ? ((rows + 3) / 4) : 0;
}

struct Q4TrunkWeight {
    uint8_t*  d_q4     = nullptr;
    uint16_t* d_scales = nullptr;
    int       rows     = 0;
    int       cols     = 0;

    bool valid() const noexcept {
        return d_q4 != nullptr && d_scales != nullptr && rows > 0 && cols > 0;
    }

    size_t q4_bytes() const noexcept {
        return valid() ? q4_trunk_q4_bytes(rows, cols) : 0u;
    }

    size_t scale_bytes() const noexcept {
        return valid() ? q4_trunk_scale_bytes(rows, cols) : 0u;
    }

    size_t vram_bytes() const noexcept {
        return valid() ? q4_trunk_total_bytes(rows, cols) : 0u;
    }
};

// ============================================================================
// Portable Bit-Exact BF16 / FP16 / FP32 Conversion Helpers
// ============================================================================

NEMOCHONK_Q4_HD float q4_bitcast_u32_f32(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

NEMOCHONK_Q4_HD uint32_t q4_bitcast_f32_u32(float f) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

NEMOCHONK_Q4_HD float q4_bf16_bits_to_f32(uint16_t b) noexcept {
    return q4_bitcast_u32_f32(static_cast<uint32_t>(b) << 16);
}

NEMOCHONK_Q4_HD uint16_t q4_f32_to_bf16_bits(float f) noexcept {
    uint32_t u = q4_bitcast_f32_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

NEMOCHONK_Q4_HD float q4_fp16_bits_to_f32(uint16_t h) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return q4_bitcast_u32_f32(sign);
        }
        const float mag = static_cast<float>(mant) * (1.0f / 16777216.0f);
        return sign ? -mag : mag;
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return q4_bitcast_u32_f32(sign | 0x7F800000u);
        }
        return q4_bitcast_u32_f32(sign | 0x7FC00000u | (mant << 13));
    }
    return q4_bitcast_u32_f32(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

NEMOCHONK_Q4_HD uint16_t q4_f32_to_fp16_bits(float f) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half_as_ushort(__float2half_rn(f));
#else
    const uint32_t u     = q4_bitcast_f32_u32(f);
    const uint32_t sign  = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    if (abs_u >= 0x7F800000u) {
        if (abs_u > 0x7F800000u) {
            const uint32_t payload = (abs_u & 0x007FFFFFu) >> 13;
            return static_cast<uint16_t>(sign | 0x7E00u | payload);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // >= 65536.0f overflows to Inf in IEEE-754 binary16
    if (abs_u >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Subnormal or underflow (|f| < 2^-14)
    if (abs_u < 0x38800000u) {
        // <= 2^-25 rounds to signed zero under RTNE
        if (abs_u <= 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp   = abs_u >> 23; // in [102, 112]
        const uint32_t mant  = 0x00800000u | (abs_u & 0x007FFFFFu);
        const uint32_t shift = 126u - exp; // in [14, 24]
        uint32_t sub         = mant >> shift;
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1u);
        if (rem > half || (rem == half && (sub & 1u))) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }

    // Normal binary16 range
    uint32_t exp       = (abs_u >> 23) - 112u;
    uint32_t mant      = (abs_u & 0x007FFFFFu) >> 13;
    const uint32_t rem = abs_u & 0x00001FFFu;
    if (rem > 0x00001000u || (rem == 0x00001000u && (mant & 1u))) {
        ++mant;
        if (mant == 0x0400u) {
            mant = 0u;
            ++exp;
        }
    }
    if (exp >= 31u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
#endif
}

namespace detail {

inline float eval_q4_sym32_candidate(
    const float* vals,
    uint16_t s_bits,
    int8_t* out_q,
    float* out_ls_scale) noexcept
{
    const float s_eff = q4_fp16_bits_to_f32(s_bits);
    if (!(s_eff > 0.0f)) {
        return 1.0e38f;
    }
    const float inv_s = 1.0f / s_eff;
    float mse = 0.0f;
    float sum_wq = 0.0f;
    float sum_qq = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float w = vals[i];
        float v = w * inv_s;
        if (!(v <= 7.0f)) {
            v = (v > 7.0f) ? 7.0f : 0.0f;
        } else if (v < -7.0f) {
            v = -7.0f;
        }
        const int q = static_cast<int>(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
        out_q[i] = static_cast<int8_t>(q);
        const float qf = static_cast<float>(q);
        const float diff = w - qf * s_eff;
        mse += diff * diff;
        sum_wq += w * qf;
        sum_qq += qf * qf;
    }
    if (out_ls_scale != nullptr) {
        *out_ls_scale = (sum_qq > 0.0f && sum_wq > 0.0f) ? (sum_wq / sum_qq) : s_eff;
    }
    return mse;
}

inline void quantize_q4_sym32_group_f32(
    const float* vals,
    uint8_t* out_q4_16,
    uint16_t* out_scale_f16) noexcept
{
    float max_abs = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float av = std::fabs(vals[i]);
        if (av > max_abs) {
            max_abs = av;
        }
    }
    if (!(max_abs > 0.0f)) {
        *out_scale_f16 = 0x0000u;
        std::memset(out_q4_16, 0x88, 16);
        return;
    }

    float s0 = max_abs * (1.0f / 7.0f);
    if (s0 > 65504.0f) {
        s0 = 65504.0f;
    }
    const uint16_t s0_bits = q4_f32_to_fp16_bits(s0);
    if (!(q4_fp16_bits_to_f32(s0_bits) > 0.0f)) {
        *out_scale_f16 = 0x0000u;
        std::memset(out_q4_16, 0x88, 16);
        return;
    }

    // MSE-optimal scale refinement around absmax scale s0 = max_abs / 7.0f:
    // tests clipped grid shrinkages + 1 closed-form least-squares polish so
    // outlier elements in a 32-weight group do not waste dynamic range.
    int8_t best_q[32] = {};
    int8_t cand_q[32] = {};
    uint16_t best_s_bits = s0_bits;
    float best_ls_scale = s0;
    float best_mse = eval_q4_sym32_candidate(vals, s0_bits, best_q, &best_ls_scale);

    constexpr float kAlphas[3] = {0.90f, 0.80f, 0.72f};
    for (int c = 0; c < 3; ++c) {
        float sc = s0 * kAlphas[c];
        if (sc > 65504.0f) sc = 65504.0f;
        const uint16_t s_bits = q4_f32_to_fp16_bits(sc);
        if (s_bits == best_s_bits) continue;
        float ls_scale = sc;
        const float mse = eval_q4_sym32_candidate(vals, s_bits, cand_q, &ls_scale);
        if (mse < best_mse) {
            best_mse = mse;
            best_s_bits = s_bits;
            best_ls_scale = ls_scale;
            std::memcpy(best_q, cand_q, 32);
        }
    }

    // 1-step closed-form least-squares polish
    if (best_ls_scale > 0.0f) {
        if (best_ls_scale > 65504.0f) best_ls_scale = 65504.0f;
        const uint16_t ls_bits = q4_f32_to_fp16_bits(best_ls_scale);
        if (ls_bits != best_s_bits) {
            const float mse = eval_q4_sym32_candidate(vals, ls_bits, cand_q, nullptr);
            if (mse < best_mse) {
                best_mse = mse;
                best_s_bits = ls_bits;
                std::memcpy(best_q, cand_q, 32);
            }
        }
    }

    *out_scale_f16 = best_s_bits;
    for (int i = 0; i < 16; ++i) {
        const uint8_t lo = static_cast<uint8_t>(static_cast<int>(best_q[2 * i + 0]) + 8);
        const uint8_t hi = static_cast<uint8_t>(static_cast<int>(best_q[2 * i + 1]) + 8);
        out_q4_16[i]     = static_cast<uint8_t>((lo & 0x0Fu) | (hi << 4));
    }
}

} // namespace detail

// ============================================================================
// CPU Quantizers, Dequantizer & Reference GEMV (Header-Inline, OpenMP-Ready)
// ============================================================================

inline void quantize_f32_to_q4_trunk_cpu(
    const float* w_f32,
    uint8_t* out_q4,
    uint16_t* out_scales_f16,
    int rows,
    int cols)
{
    if (rows == 0 || cols == 0) {
        return;
    }
    if (rows < 0 || cols < 0 || (cols & 31) != 0) {
        throw std::invalid_argument("quantize_f32_to_q4_trunk_cpu: cols must be a positive multiple of 32");
    }
    if (!w_f32 || !out_q4 || !out_scales_f16) {
        throw std::invalid_argument("quantize_f32_to_q4_trunk_cpu: null buffer");
    }

    const int ng = cols >> 5;
    const size_t row_q4_stride = static_cast<size_t>(cols >> 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<size_t>(rows) * static_cast<size_t>(cols) >= 65536u)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* src_row = w_f32 + static_cast<size_t>(r) * static_cast<size_t>(cols);
        uint8_t* q4_row      = out_q4 + static_cast<size_t>(r) * row_q4_stride;
        uint16_t* sc_row     = out_scales_f16 + static_cast<size_t>(r) * static_cast<size_t>(ng);
        for (int g = 0; g < ng; ++g) {
            detail::quantize_q4_sym32_group_f32(
                src_row + static_cast<size_t>(g) * 32u,
                q4_row + static_cast<size_t>(g) * 16u,
                sc_row + g);
        }
    }
}

inline void quantize_bf16_to_q4_trunk_cpu(
    const uint16_t* w_bf16,
    uint8_t* out_q4,
    uint16_t* out_scales_f16,
    int rows,
    int cols)
{
    if (rows == 0 || cols == 0) {
        return;
    }
    if (rows < 0 || cols < 0 || (cols & 31) != 0) {
        throw std::invalid_argument("quantize_bf16_to_q4_trunk_cpu: cols must be a positive multiple of 32");
    }
    if (!w_bf16 || !out_q4 || !out_scales_f16) {
        throw std::invalid_argument("quantize_bf16_to_q4_trunk_cpu: null buffer");
    }

    const int ng = cols >> 5;
    const size_t row_q4_stride = static_cast<size_t>(cols >> 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<size_t>(rows) * static_cast<size_t>(cols) >= 65536u)
#endif
    for (int r = 0; r < rows; ++r) {
        const uint16_t* src_row = w_bf16 + static_cast<size_t>(r) * static_cast<size_t>(cols);
        uint8_t* q4_row         = out_q4 + static_cast<size_t>(r) * row_q4_stride;
        uint16_t* sc_row        = out_scales_f16 + static_cast<size_t>(r) * static_cast<size_t>(ng);
        float vals[32];
        for (int g = 0; g < ng; ++g) {
            const uint16_t* src_g = src_row + static_cast<size_t>(g) * 32u;
            for (int i = 0; i < 32; ++i) {
                vals[i] = q4_bf16_bits_to_f32(src_g[i]);
            }
            detail::quantize_q4_sym32_group_f32(
                vals,
                q4_row + static_cast<size_t>(g) * 16u,
                sc_row + g);
        }
    }
}

inline void dequantize_q4_trunk_to_bf16_cpu(
    const uint8_t* q4,
    const uint16_t* scales_f16,
    uint16_t* out_bf16,
    int rows,
    int cols)
{
    if (rows == 0 || cols == 0) {
        return;
    }
    if (rows < 0 || cols < 0 || (cols & 31) != 0) {
        throw std::invalid_argument("dequantize_q4_trunk_to_bf16_cpu: cols must be a positive multiple of 32");
    }
    if (!q4 || !scales_f16 || !out_bf16) {
        throw std::invalid_argument("dequantize_q4_trunk_to_bf16_cpu: null buffer");
    }

    const int ng = cols >> 5;
    const size_t row_q4_stride = static_cast<size_t>(cols >> 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<size_t>(rows) * static_cast<size_t>(cols) >= 65536u)
#endif
    for (int r = 0; r < rows; ++r) {
        const uint8_t* q4_row  = q4 + static_cast<size_t>(r) * row_q4_stride;
        const uint16_t* sc_row = scales_f16 + static_cast<size_t>(r) * static_cast<size_t>(ng);
        uint16_t* dst_row      = out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int g = 0; g < ng; ++g) {
            const float sc        = q4_fp16_bits_to_f32(sc_row[g]);
            const uint8_t* q4_g   = q4_row + static_cast<size_t>(g) * 16u;
            uint16_t* dst_g       = dst_row + static_cast<size_t>(g) * 32u;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = q4_g[i];
                const float w0  = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
                const float w1  = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8) * sc;
                dst_g[2 * i + 0] = q4_f32_to_bf16_bits(w0);
                dst_g[2 * i + 1] = q4_f32_to_bf16_bits(w1);
            }
        }
    }
}

inline void q4_trunk_gemv_cpu_ref(
    const uint8_t* q4,
    const uint16_t* scales_f16,
    const float* x,
    float* y,
    int rows,
    int cols,
    int M,
    bool add_to_y = false)
{
    if (rows == 0 || cols == 0 || M == 0) {
        return;
    }
    if (rows < 0 || cols < 0 || M < 0 || (cols & 31) != 0) {
        throw std::invalid_argument("q4_trunk_gemv_cpu_ref: invalid dimensions (cols must be multiple of 32)");
    }
    if (!q4 || !scales_f16 || !x || !y) {
        throw std::invalid_argument("q4_trunk_gemv_cpu_ref: null buffer");
    }

    const int ng = cols >> 5;
    const size_t row_q4_stride = static_cast<size_t>(cols >> 1);
    for (int m = 0; m < M; ++m) {
        const float* x_m = x + static_cast<size_t>(m) * static_cast<size_t>(cols);
        float* y_m       = y + static_cast<size_t>(m) * static_cast<size_t>(rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<size_t>(rows) * static_cast<size_t>(cols) >= 65536u)
#endif
        for (int r = 0; r < rows; ++r) {
            const uint8_t* q4_row  = q4 + static_cast<size_t>(r) * row_q4_stride;
            const uint16_t* sc_row = scales_f16 + static_cast<size_t>(r) * static_cast<size_t>(ng);
            double acc = 0.0;
            for (int g = 0; g < ng; ++g) {
                const double sc       = static_cast<double>(q4_fp16_bits_to_f32(sc_row[g]));
                const uint8_t* q4_g   = q4_row + static_cast<size_t>(g) * 16u;
                const float* x_g      = x_m + static_cast<size_t>(g) * 32u;
                double g_dot = 0.0;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t b = q4_g[i];
                    const double q0 = static_cast<double>(static_cast<int>(b & 0x0Fu) - 8);
                    const double q1 = static_cast<double>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                    g_dot += q0 * static_cast<double>(x_g[2 * i + 0]);
                    g_dot += q1 * static_cast<double>(x_g[2 * i + 1]);
                }
                acc += g_dot * sc;
            }
            if (add_to_y) {
                y_m[r] += static_cast<float>(acc);
            } else {
                y_m[r] = static_cast<float>(acc);
            }
        }
    }
}

// ============================================================================
// Portable CUDA + AMD ROCm/HIP GPU Kernel Launchers
// ============================================================================

#if defined(NEMOCHONK_Q4_HAS_CUDA_STREAM)

// Computes Y[M, rows] = (add_to_y ? Y : 0) + X[M, cols] @ W_q4[rows, cols]^T.
// Uses vectorized streaming Q4Sym32 GEMV for M=1..8 (and tiles chunks of 8 if M > 8).
void launch_q4_trunk_linear(
    const Q4TrunkWeight& w,
    const float* d_x,
    float* d_y,
    int M,
    cudaStream_t stream,
    bool add_to_y = false);

// Dequantizes Q4Sym32 weight [rows, cols] into row-major raw BF16 [rows, cols]
// so M > 8 prefill can invoke cuBLAS/hipBLAS BF16 GEMM seamlessly.
void launch_q4_trunk_dequant_bf16(
    const Q4TrunkWeight& w,
    uint16_t* d_bf16,
    cudaStream_t stream);

// Fused M=1 GEMV + Argmax over Q4Sym32 LM-Head [rows, cols].
// d_scratch_vals and d_scratch_idx must hold at least q4_trunk_argmax_scratch_elems(w.rows) entries.
// d_out_val may be nullptr if only the winning index is needed.
void launch_q4_trunk_gemv_argmax_f32(
    const Q4TrunkWeight& w,
    const float* d_x,
    int32_t* d_out_idx,
    float* d_out_val,
    float* d_scratch_vals,
    int32_t* d_scratch_idx,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false);

// Gather `num_rows` rows indexed by d_row_ids[0..num_rows) from `src` into contiguous `dst`.
void launch_q4_trunk_gather_rows(
    const Q4TrunkWeight& src,
    const int32_t* d_row_ids,
    int num_rows,
    Q4TrunkWeight& dst,
    cudaStream_t stream);

// Fused M=1 GEMV + Argmax + Exact Online Softmax Top-1 Probability (exp(max - logsumexp)).
// If `d_row_ids != nullptr`:
//   - `indirect_rows == false`: `w` is a gathered shortlist of `num_rows` rows; d_row_ids maps local -> global token ID.
//   - `indirect_rows == true`:  `w` is the full matrix; Stage 1 gathers row `d_row_ids[r]` on-the-fly with 0 extra VRAM.
// d_scratch_vals, d_scratch_idx, d_scratch_sumexp each hold at least q4_trunk_argmax_scratch_elems(num_rows).
void launch_q4_trunk_gemv_argmax_prob_f32(
    const Q4TrunkWeight& w,
    const float* d_x,
    int32_t* d_out_idx,
    float* d_out_prob,
    float* d_scratch_vals,
    int32_t* d_scratch_idx,
    float* d_scratch_sumexp,
    cudaStream_t stream,
    const int32_t* d_row_ids = nullptr,
    int num_rows = 0,
    bool indirect_rows = false,
    bool mask_reserved_992_995 = false);

#endif // defined(NEMOCHONK_Q4_HAS_CUDA_STREAM)

} // namespace nemochonk
} // namespace hf

#undef NEMOCHONK_Q4_HD
