#include "nemochonk_quant.cuh"
#include "nontemporal_load.cuh"
#include "kernel_contract.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#define NEMO_CUBLAS_CHECK(call)                                                     \
    do {                                                                            \
        cublasStatus_t _st = (call);                                                \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                         \
            throw std::runtime_error(                                               \
                std::string("nemochonk cuBLAS error at ") + __FILE__ + ":" +        \
                std::to_string(__LINE__) + ": status=" + std::to_string(int(_st))); \
        }                                                                           \
    } while (0)

namespace hf {
namespace nemochonk {

namespace {

// 2x FP4 E2M1 LUT for integer __dp4a dot products (values in [-12, 12], exact int8_t).
// Multiplying by ue8m0_to_f32(s) * 0.5f recovers the exact E2M1 * UE8M0 product.
__constant__ int8_t kE2M1x2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int32_t unpack_e2m1x2_lo4(uint32_t p) {
    const uint32_t b0 = static_cast<uint8_t>(kE2M1x2[p & 0xFu]);
    const uint32_t b1 = static_cast<uint8_t>(kE2M1x2[(p >> 4) & 0xFu]);
    const uint32_t b2 = static_cast<uint8_t>(kE2M1x2[(p >> 8) & 0xFu]);
    const uint32_t b3 = static_cast<uint8_t>(kE2M1x2[(p >> 12) & 0xFu]);
    return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ int32_t unpack_e2m1x2_hi4(uint32_t p) {
    const uint32_t b0 = static_cast<uint8_t>(kE2M1x2[(p >> 16) & 0xFu]);
    const uint32_t b1 = static_cast<uint8_t>(kE2M1x2[(p >> 20) & 0xFu]);
    const uint32_t b2 = static_cast<uint8_t>(kE2M1x2[(p >> 24) & 0xFu]);
    const uint32_t b3 = static_cast<uint8_t>(kE2M1x2[(p >> 28) & 0xFu]);
    return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ int mxfp4_group32_dp4a(const uint4& w_packed, const int8_t* x_q32) {
    const int4 ax0 = *reinterpret_cast<const int4*>(x_q32);
    const int4 ax1 = *reinterpret_cast<const int4*>(x_q32 + 16);
    int isum = 0;
    isum = __dp4a(unpack_e2m1x2_lo4(w_packed.x), ax0.x, isum);
    isum = __dp4a(unpack_e2m1x2_hi4(w_packed.x), ax0.y, isum);
    isum = __dp4a(unpack_e2m1x2_lo4(w_packed.y), ax0.z, isum);
    isum = __dp4a(unpack_e2m1x2_hi4(w_packed.y), ax0.w, isum);
    isum = __dp4a(unpack_e2m1x2_lo4(w_packed.z), ax1.x, isum);
    isum = __dp4a(unpack_e2m1x2_hi4(w_packed.z), ax1.y, isum);
    isum = __dp4a(unpack_e2m1x2_lo4(w_packed.w), ax1.z, isum);
    isum = __dp4a(unpack_e2m1x2_hi4(w_packed.w), ax1.w, isum);
    return isum;
}

__device__ __forceinline__ float mxfp4_word_dot_f32(uint32_t p, const float4& x0, const float4& x1) {
    float s = 0.0f;
    s = fmaf(static_cast<float>(kE2M1x2[(p >>  0) & 0xFu]), x0.x, s);
    s = fmaf(static_cast<float>(kE2M1x2[(p >>  4) & 0xFu]), x0.y, s);
    s = fmaf(static_cast<float>(kE2M1x2[(p >>  8) & 0xFu]), x0.z, s);
    s = fmaf(static_cast<float>(kE2M1x2[(p >> 12) & 0xFu]), x0.w, s);
    s = fmaf(static_cast<float>(kE2M1x2[(p >> 16) & 0xFu]), x1.x, s);
    s = fmaf(static_cast<float>(kE2M1x2[(p >> 20) & 0xFu]), x1.y, s);
    s = fmaf(static_cast<float>(kE2M1x2[(p >> 24) & 0xFu]), x1.z, s);
    s = fmaf(static_cast<float>(kE2M1x2[(p >> 28) & 0xFu]), x1.w, s);
    return s;
}

__device__ __forceinline__ float mxfp4_group32_f32(const uint4& w_packed, const float* x32) {
    const float4* x4 = reinterpret_cast<const float4*>(x32);
    float s = mxfp4_word_dot_f32(w_packed.x, x4[0], x4[1]);
    s += mxfp4_word_dot_f32(w_packed.y, x4[2], x4[3]);
    s += mxfp4_word_dot_f32(w_packed.z, x4[4], x4[5]);
    s += mxfp4_word_dot_f32(w_packed.w, x4[6], x4[7]);
    return s;
}

__device__ __forceinline__ float mxfp8_word4_dot_f32(uint32_t packed, const float4& xv) {
    float s = 0.0f;
    s = fmaf(nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>(packed & 0xFFu)), xv.x, s);
    s = fmaf(nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 8) & 0xFFu)), xv.y, s);
    s = fmaf(nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 16) & 0xFFu)), xv.z, s);
    s = fmaf(nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 24) & 0xFFu)), xv.w, s);
    return s;
}

__device__ __forceinline__ float mxfp8_16_dot_f32(const uint4& w_vec, const float* x16) {
    const float4* x4 = reinterpret_cast<const float4*>(x16);
    float s = mxfp8_word4_dot_f32(w_vec.x, x4[0]);
    s += mxfp8_word4_dot_f32(w_vec.y, x4[1]);
    s += mxfp8_word4_dot_f32(w_vec.z, x4[2]);
    s += mxfp8_word4_dot_f32(w_vec.w, x4[3]);
    return s;
}

__device__ __forceinline__ float bf16_word2_dot_f32(uint32_t packed, float x0, float x1) {
    const float w0 = __uint_as_float(packed << 16);
    const float w1 = __uint_as_float(packed & 0xFFFF0000u);
    return fmaf(w0, x0, w1 * x1);
}

__device__ __forceinline__ float bf16_8_dot_f32(const uint4& w_vec, const float* x8) {
    const float4 x0 = reinterpret_cast<const float4*>(x8)[0];
    const float4 x1 = reinterpret_cast<const float4*>(x8)[1];
    float s = bf16_word2_dot_f32(w_vec.x, x0.x, x0.y);
    s += bf16_word2_dot_f32(w_vec.y, x0.z, x0.w);
    s += bf16_word2_dot_f32(w_vec.z, x1.x, x1.y);
    s += bf16_word2_dot_f32(w_vec.w, x1.z, x1.w);
    return s;
}

__host__ __device__ __forceinline__ uint8_t qscale_f32_to_ue8m0_clamped(float s, float& s_eff_out) noexcept {
    if (!(s > 0.0f)) {
        s_eff_out = nemochonk_ue8m0_to_f32(1u);
        return 1u;
    }
    const uint32_t bits = bitcast_f32_u32(s);
    uint32_t e = 1u;
    if ((bits & 0x7FFFFFu) == 0u) {
        e = (bits >> 23) & 0xFFu;
    } else {
        // Round up to power-of-two if caller supplied a non-exact power-of-two scale
        const uint32_t rounded = (bits + 0x007FFFFFu) & 0x7F800000u;
        e = (rounded >> 23) & 0xFFu;
    }
    if (e < 1u) e = 1u;
    if (e > 254u) e = 254u;
    const uint8_t e8 = static_cast<uint8_t>(e);
    s_eff_out = nemochonk_ue8m0_to_f32(e8);
    return e8;
}

__host__ __device__ __forceinline__ uint8_t amax_to_ue8m0_clamped(float amax, float& s_eff_out) noexcept {
    const float raw_scale = amax * (1.0f / 448.0f);
    if (!(raw_scale > 0.0f)) {
        s_eff_out = nemochonk_ue8m0_to_f32(1u);
        return 1u;
    }
    const uint32_t sbits = bitcast_f32_u32(raw_scale);
    const uint32_t pow2_bits = (sbits + 0x007FFFFFu) & 0x7F800000u;
    uint32_t e = (pow2_bits >> 23) & 0xFFu;
    if (e < 1u) e = 1u;
    if (e > 254u) e = 254u;
    const uint8_t e8 = static_cast<uint8_t>(e);
    s_eff_out = nemochonk_ue8m0_to_f32(e8);
    return e8;
}

// ============================================================================
// GPU Quantization & Conversion Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void quantize_bf16_with_qscale_to_mxfp8_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ qscale_f32,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0,
    int total_groups)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total_groups) return;

    float s_eff = 1.0f;
    const uint8_t e8 = qscale_f32_to_ue8m0_clamped(qscale_f32[g], s_eff);
    out_ue8m0[g] = e8;
    const float inv_s = 1.0f / s_eff;

    const uint16_t* src = w_bf16 + size_t(g) * 32;
    uint8_t* dst = out_fp8 + size_t(g) * 32;
    for (int i = 0; i < 32; ++i) {
        float v = nemochonk_bf16_bits_to_f32(src[i]) * inv_s;
        v = fminf(fmaxf(v, -448.0f), 448.0f);
        dst[i] = nemochonk_f32_to_fp8_e4m3fn_rtne(v);
    }
}

__global__ __launch_bounds__(256)
void quantize_bf16_online_to_mxfp8_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0,
    int total_groups)
{
    // 1 warp per 32-element group (8 groups per 256-thread CTA)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + warp;
    if (g >= total_groups) return;

    const size_t idx = size_t(g) * 32 + size_t(lane);
    const float w = nemochonk_bf16_bits_to_f32(w_bf16[idx]);
    const float amax = warp_max(fabsf(w));

    float s_eff = 1.0f;
    const uint8_t e8 = amax_to_ue8m0_clamped(amax, s_eff);
    if (lane == 0) {
        out_ue8m0[g] = e8;
    }
    const float inv_s = 1.0f / s_eff;
    const float v = fminf(fmaxf(w * inv_s, -448.0f), 448.0f);
    out_fp8[idx] = nemochonk_f32_to_fp8_e4m3fn_rtne(v);
}

__global__ __launch_bounds__(256)
void f32_to_bf16_vec4_kernel(
    const float4* __restrict__ src,
    uint2* __restrict__ dst,
    size_t n4)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 f = src[i];
    const uint32_t b0 = nemochonk_f32_to_bf16_bits(f.x);
    const uint32_t b1 = nemochonk_f32_to_bf16_bits(f.y);
    const uint32_t b2 = nemochonk_f32_to_bf16_bits(f.z);
    const uint32_t b3 = nemochonk_f32_to_bf16_bits(f.w);
    dst[i] = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
}

__global__ __launch_bounds__(256)
void f32_to_bf16_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t n)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = nemochonk_f32_to_bf16_bits(src[i]);
}

__global__ __launch_bounds__(256)
void mxfp8_dequant_bf16_kernel(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_ue8m0,
    uint16_t* __restrict__ dst_bf16,
    int total_groups)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total_groups) return;

    const float sc = nemochonk_ue8m0_to_f32(W_ue8m0[g]);
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W_fp8 + size_t(g) * 32);
    uint4* out_ptr = reinterpret_cast<uint4*>(dst_bf16 + size_t(g) * 32);

#pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const uint4 wv = w_ptr[half_idx];
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        uint32_t out_words[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t p = words[j];
            const float f0 = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>(p & 0xFFu)) * sc;
            const float f1 = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>((p >> 8) & 0xFFu)) * sc;
            const float f2 = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>((p >> 16) & 0xFFu)) * sc;
            const float f3 = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>((p >> 24) & 0xFFu)) * sc;
            out_words[j * 2 + 0] = static_cast<uint32_t>(nemochonk_f32_to_bf16_bits(f0)) |
                                   (static_cast<uint32_t>(nemochonk_f32_to_bf16_bits(f1)) << 16);
            out_words[j * 2 + 1] = static_cast<uint32_t>(nemochonk_f32_to_bf16_bits(f2)) |
                                   (static_cast<uint32_t>(nemochonk_f32_to_bf16_bits(f3)) << 16);
        }
        out_ptr[half_idx * 2 + 0] = make_uint4(out_words[0], out_words[1], out_words[2], out_words[3]);
        out_ptr[half_idx * 2 + 1] = make_uint4(out_words[4], out_words[5], out_words[6], out_words[7]);
    }
}

__global__ __launch_bounds__(256)
void mxfp4_dequant_bf16_kernel(
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    uint16_t* __restrict__ dst_bf16,
    int total_groups)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total_groups) return;

    const float sc = nemochonk_ue8m0_to_f32(W_s[g]) * 0.5f;
    const uint4 wv = reinterpret_cast<const uint4*>(W_q)[g];
    uint4* out_ptr = reinterpret_cast<uint4*>(dst_bf16 + size_t(g) * 32);

    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t p = words[j];
        uint32_t out_w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float f0 = static_cast<float>(kE2M1x2[(p >> (k * 8 + 0)) & 0xFu]) * sc;
            const float f1 = static_cast<float>(kE2M1x2[(p >> (k * 8 + 4)) & 0xFu]) * sc;
            out_w[k] = static_cast<uint32_t>(nemochonk_f32_to_bf16_bits(f0)) |
                       (static_cast<uint32_t>(nemochonk_f32_to_bf16_bits(f1)) << 16);
        }
        out_ptr[j] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
}

// ============================================================================
// MXFP8 GEMV (M=1) & Small-M (2..8) & Argmax Kernels
// ============================================================================

template <bool NT>
__global__ __launch_bounds__(128)
void mxfp8_gemv_m1_kernel(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_ue8m0,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int N,
    int K,
    bool add_to_y)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int n16 = K >> 4;
    const int ng = K >> 5;
    const uint4* w_row16 = reinterpret_cast<const uint4*>(W_fp8 + size_t(row) * size_t(K));
    const uint8_t* s_row = W_ue8m0 + size_t(row) * size_t(ng);

    float acc = 0.0f;
    for (int g16 = lane; g16 < n16; g16 += 32) {
        const uint4 w_vec = ld_weight<NT>(w_row16 + g16);
        const uint8_t s_byte = ld_weight<NT>(s_row + (g16 >> 1));
        const float sc = nemochonk_ue8m0_to_f32(s_byte);
        acc = fmaf(mxfp8_16_dot_f32(w_vec, x_f32 + (g16 << 4)), sc, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (add_to_y) y_f32[row] += acc;
        else y_f32[row] = acc;
    }
}

// Split-K M=1 MXFP8 GEMV for narrow N (e.g. N <= 256, K >= 1024): 4 warps cooperate on 1 row.
template <bool NT>
__global__ __launch_bounds__(128)
void mxfp8_gemv_m1_splitk_kernel(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_ue8m0,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int N,
    int K,
    bool add_to_y)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n16 = K >> 4;
    const int ng = K >> 5;
    const uint4* w_row16 = reinterpret_cast<const uint4*>(W_fp8 + size_t(row) * size_t(K));
    const uint8_t* s_row = W_ue8m0 + size_t(row) * size_t(ng);

    float acc = 0.0f;
    for (int g16 = tid; g16 < n16; g16 += 128) {
        const uint4 w_vec = ld_weight<NT>(w_row16 + g16);
        const uint8_t s_byte = ld_weight<NT>(s_row + (g16 >> 1));
        const float sc = nemochonk_ue8m0_to_f32(s_byte);
        acc = fmaf(mxfp8_16_dot_f32(w_vec, x_f32 + (g16 << 4)), sc, acc);
    }
    acc = warp_sum(acc);
    __shared__ float s_part[4];
    if (lane == 0) s_part[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        if (add_to_y) y_f32[row] += tot;
        else y_f32[row] = tot;
    }
}

template <bool NT, int M_BATCH>
__global__ __launch_bounds__(128)
void mxfp8_gemm_small_m_kernel(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_ue8m0,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int N,
    int K,
    bool add_to_y)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int n16 = K >> 4;
    const int ng = K >> 5;
    const uint4* w_row16 = reinterpret_cast<const uint4*>(W_fp8 + size_t(row) * size_t(K));
    const uint8_t* s_row = W_ue8m0 + size_t(row) * size_t(ng);

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int g16 = lane; g16 < n16; g16 += 32) {
        const uint4 w_vec = ld_weight<NT>(w_row16 + g16);
        const uint8_t s_byte = ld_weight<NT>(s_row + (g16 >> 1));
        const float sc = nemochonk_ue8m0_to_f32(s_byte);

        // Decode 16 FP8 weights once into registers for all M_BATCH tokens
        float w[16];
        const uint32_t words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t p = words[j];
            w[j * 4 + 0] = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>(p & 0xFFu)) * sc;
            w[j * 4 + 1] = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>((p >> 8) & 0xFFu)) * sc;
            w[j * 4 + 2] = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>((p >> 16) & 0xFFu)) * sc;
            w[j * 4 + 3] = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>((p >> 24) & 0xFFu)) * sc;
        }

        const int k_off = g16 << 4;
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(x_f32 + size_t(m) * size_t(K) + size_t(k_off));
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 xv = x4[j];
                s = fmaf(w[j * 4 + 0], xv.x, s);
                s = fmaf(w[j * 4 + 1], xv.y, s);
                s = fmaf(w[j * 4 + 2], xv.z, s);
                s = fmaf(w[j * 4 + 3], xv.w, s);
            }
            acc[m] += s;
        }
    }

#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = warp_sum(acc[m]);
        if (lane == 0) {
            const size_t y_idx = size_t(m) * size_t(N) + size_t(row);
            if (add_to_y) y_f32[y_idx] += acc[m];
            else y_f32[y_idx] = acc[m];
        }
    }
}

__global__ __launch_bounds__(128)
void mxfp8_gemv_argmax_stage1_kernel(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_ue8m0,
    const float* __restrict__ x_f32,
    float* __restrict__ block_max_val,
    int32_t* __restrict__ block_max_idx,
    int N,
    int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    float val = -3.402823466e+38f;
    if (row < N) {
        const int n16 = K >> 4;
        const int ng = K >> 5;
        const uint4* w_row16 = reinterpret_cast<const uint4*>(W_fp8 + size_t(row) * size_t(K));
        const uint8_t* s_row = W_ue8m0 + size_t(row) * size_t(ng);
        float acc = 0.0f;
        for (int g16 = lane; g16 < n16; g16 += 32) {
            const uint4 w_vec = w_row16[g16];
            const float sc = nemochonk_ue8m0_to_f32(s_row[g16 >> 1]);
            acc = fmaf(mxfp8_16_dot_f32(w_vec, x_f32 + (g16 << 4)), sc, acc);
        }
        val = warp_sum(acc);
    }

    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0) {
        s_v[warp] = val;
        s_i[warp] = (row < N) ? row : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_v[0];
        int32_t bi = s_i[0];
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (s_v[j] > bv) {
                bv = s_v[j];
                bi = s_i[j];
            }
        }
        block_max_val[blockIdx.x] = bv;
        block_max_idx[blockIdx.x] = bi;
    }
}

// ============================================================================
// BF16 GEMV (M=1), Small-M (2..8), Generic Fallback & Argmax Kernels
// ============================================================================

template <bool NT>
__global__ __launch_bounds__(128)
void bf16_gemv_m1_kernel(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int N,
    int K,
    bool add_to_y)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int n8 = K >> 3;
    const uint4* w_row8 = reinterpret_cast<const uint4*>(W_bf16 + size_t(row) * size_t(K));

    float acc = 0.0f;
    for (int g8 = lane; g8 < n8; g8 += 32) {
        const uint4 w_vec = ld_weight<NT>(w_row8 + g8);
        acc += bf16_8_dot_f32(w_vec, x_f32 + (g8 << 3));
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (add_to_y) y_f32[row] += acc;
        else y_f32[row] = acc;
    }
}

template <bool NT>
__global__ __launch_bounds__(128)
void bf16_gemv_m1_splitk_kernel(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int N,
    int K,
    bool add_to_y)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n8 = K >> 3;
    const uint4* w_row8 = reinterpret_cast<const uint4*>(W_bf16 + size_t(row) * size_t(K));

    float acc = 0.0f;
    for (int g8 = tid; g8 < n8; g8 += 128) {
        const uint4 w_vec = ld_weight<NT>(w_row8 + g8);
        acc += bf16_8_dot_f32(w_vec, x_f32 + (g8 << 3));
    }
    acc = warp_sum(acc);
    __shared__ float s_part[4];
    if (lane == 0) s_part[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        if (add_to_y) y_f32[row] += tot;
        else y_f32[row] = tot;
    }
}

template <bool NT, int M_BATCH>
__global__ __launch_bounds__(128)
void bf16_gemm_small_m_kernel(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int N,
    int K,
    bool add_to_y)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int n8 = K >> 3;
    const uint4* w_row8 = reinterpret_cast<const uint4*>(W_bf16 + size_t(row) * size_t(K));

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int g8 = lane; g8 < n8; g8 += 32) {
        const uint4 w_vec = ld_weight<NT>(w_row8 + g8);
        const float w0 = __uint_as_float(w_vec.x << 16);
        const float w1 = __uint_as_float(w_vec.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(w_vec.y << 16);
        const float w3 = __uint_as_float(w_vec.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(w_vec.z << 16);
        const float w5 = __uint_as_float(w_vec.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(w_vec.w << 16);
        const float w7 = __uint_as_float(w_vec.w & 0xFFFF0000u);

        const int k_off = g8 << 3;
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(x_f32 + size_t(m) * size_t(K) + size_t(k_off));
            const float4 xa = x4[0];
            const float4 xb = x4[1];
            float s = fmaf(w0, xa.x, w1 * xa.y);
            s = fmaf(w2, xa.z, s);
            s = fmaf(w3, xa.w, s);
            s = fmaf(w4, xb.x, s);
            s = fmaf(w5, xb.y, s);
            s = fmaf(w6, xb.z, s);
            s = fmaf(w7, xb.w, s);
            acc[m] += s;
        }
    }

#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = warp_sum(acc[m]);
        if (lane == 0) {
            const size_t y_idx = size_t(m) * size_t(N) + size_t(row);
            if (add_to_y) y_f32[y_idx] += acc[m];
            else y_f32[y_idx] = acc[m];
        }
    }
}

__global__ __launch_bounds__(128)
void bf16_gemm_generic_kernel(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int M,
    int N,
    int K,
    bool add_to_y)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const uint16_t* w_row = W_bf16 + size_t(row) * size_t(K);
    const float* x_row = x_f32 + size_t(m) * size_t(K);
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(nemochonk_bf16_bits_to_f32(w_row[k]), x_row[k], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        const size_t y_idx = size_t(m) * size_t(N) + size_t(row);
        if (add_to_y) y_f32[y_idx] += acc;
        else y_f32[y_idx] = acc;
    }
}

__global__ __launch_bounds__(128)
void bf16_gemv_argmax_stage1_kernel(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ block_max_val,
    int32_t* __restrict__ block_max_idx,
    int N,
    int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    float val = -3.402823466e+38f;
    if (row < N) {
        const uint16_t* w_row = W_bf16 + size_t(row) * size_t(K);
        float acc = 0.0f;
        if ((K & 7) == 0) {
            const int n8 = K >> 3;
            const uint4* w_row8 = reinterpret_cast<const uint4*>(w_row);
            for (int g8 = lane; g8 < n8; g8 += 32) {
                acc += bf16_8_dot_f32(w_row8[g8], x_f32 + (g8 << 3));
            }
        } else {
            for (int k = lane; k < K; k += 32) {
                acc = fmaf(nemochonk_bf16_bits_to_f32(w_row[k]), x_f32[k], acc);
            }
        }
        val = warp_sum(acc);
    }

    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0) {
        s_v[warp] = val;
        s_i[warp] = (row < N) ? row : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_v[0];
        int32_t bi = s_i[0];
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (s_v[j] > bv) {
                bv = s_v[j];
                bi = s_i[j];
            }
        }
        block_max_val[blockIdx.x] = bv;
        block_max_idx[blockIdx.x] = bi;
    }
}

__global__ __launch_bounds__(256)
void argmax_reduce_blocks_kernel(
    const float* __restrict__ vals,
    const int32_t* __restrict__ idxs,
    int32_t* __restrict__ out_argmax,
    int nblocks)
{
    const int tid = threadIdx.x;
    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    for (int i = tid; i < nblocks; i += 256) {
        const float v = vals[i];
        if (v > bv) {
            bv = v;
            bi = idxs[i];
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) {
        sv[tid >> 5] = bv;
        si[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv) {
                fv = sv[w];
                fi = si[w];
            }
        }
        *out_argmax = fi;
    }
}

// ============================================================================
// MXFP4 Activation Quantization & W4A8 GEMV/Small-M Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void mxfp4_quant_act_int8_kernel(
    const float* __restrict__ x_f32,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_s,
    int total_groups)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + warp;
    if (g >= total_groups) return;

    const size_t idx = size_t(g) * 32 + size_t(lane);
    const float v = x_f32[idx];
    const float amax = warp_max(fabsf(v));
    const float scale = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
    if (lane == 0) {
        x_s[g] = scale;
    }
    const float inv = 1.0f / scale;
    const int qi = max(-127, min(127, __float2int_rn(v * inv)));
    x_q[idx] = static_cast<int8_t>(qi);
}

__global__ __launch_bounds__(256)
void mxfp4_quant_act_int8_active_kernel(
    const float* __restrict__ x_f32,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_s,
    const int32_t* __restrict__ d_num_active,
    int max_k,
    int K)
{
    const int k_idx = blockIdx.y;
    const int num_active = min(*d_num_active, max_k);
    if (k_idx >= num_active) return;

    const int ng = K >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + warp;
    if (g >= ng) return;

    const size_t row_off = size_t(k_idx) * size_t(K) + size_t(g) * 32 + size_t(lane);
    const float v = x_f32[row_off];
    const float amax = warp_max(fabsf(v));
    const float scale = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
    if (lane == 0) {
        x_s[size_t(k_idx) * size_t(ng) + size_t(g)] = scale;
    }
    const float inv = 1.0f / scale;
    const int qi = max(-127, min(127, __float2int_rn(v * inv)));
    x_q[row_off] = static_cast<int8_t>(qi);
}

template <bool NT, int M_BATCH>
__global__ __launch_bounds__(128)
void mxfp4_w4a8_gemv_kernel(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    float* __restrict__ y_f32,
    int N,
    int K,
    bool add_to_y,
    float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int ng = K >> 5;
    const uint4* w_q_row = reinterpret_cast<const uint4*>(W_q + size_t(row) * size_t(K >> 1));
    const uint8_t* w_s_row = W_s + size_t(row) * size_t(ng);

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int g = lane; g < ng; g += 32) {
        const uint4 w_packed = ld_weight<NT>(w_q_row + g);
        const uint8_t s_byte = ld_weight<NT>(w_s_row + g);
        const float w_scale = nemochonk_ue8m0_to_f32(s_byte) * 0.5f;

        if constexpr (M_BATCH == 1) {
            const int isum = mxfp4_group32_dp4a(w_packed, x_q + (g << 5));
            acc[0] = fmaf(static_cast<float>(isum), w_scale * x_s[g], acc[0]);
        } else {
            const int32_t w4_0 = unpack_e2m1x2_lo4(w_packed.x);
            const int32_t w4_1 = unpack_e2m1x2_hi4(w_packed.x);
            const int32_t w4_2 = unpack_e2m1x2_lo4(w_packed.y);
            const int32_t w4_3 = unpack_e2m1x2_hi4(w_packed.y);
            const int32_t w4_4 = unpack_e2m1x2_lo4(w_packed.z);
            const int32_t w4_5 = unpack_e2m1x2_hi4(w_packed.z);
            const int32_t w4_6 = unpack_e2m1x2_lo4(w_packed.w);
            const int32_t w4_7 = unpack_e2m1x2_hi4(w_packed.w);

#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const int8_t* xqm = x_q + size_t(m) * size_t(K) + size_t(g << 5);
                const int4 ax0 = *reinterpret_cast<const int4*>(xqm);
                const int4 ax1 = *reinterpret_cast<const int4*>(xqm + 16);
                int isum = 0;
                isum = __dp4a(w4_0, ax0.x, isum);
                isum = __dp4a(w4_1, ax0.y, isum);
                isum = __dp4a(w4_2, ax0.z, isum);
                isum = __dp4a(w4_3, ax0.w, isum);
                isum = __dp4a(w4_4, ax1.x, isum);
                isum = __dp4a(w4_5, ax1.y, isum);
                isum = __dp4a(w4_6, ax1.z, isum);
                isum = __dp4a(w4_7, ax1.w, isum);
                const float xs = x_s[size_t(m) * size_t(ng) + size_t(g)];
                acc[m] = fmaf(static_cast<float>(isum), w_scale * xs, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = warp_sum(acc[m]);
        if (lane == 0) {
            const float v = scale * acc[m];
            const size_t y_idx = size_t(m) * size_t(N) + size_t(row);
            if (add_to_y) y_f32[y_idx] += v;
            else y_f32[y_idx] = v;
        }
    }
}

// ============================================================================
// Fused MoE M=1 Kernels (HIP/CUDA-Graph Capturable)
// ============================================================================

template <bool NT>
__global__ __launch_bounds__(128)
void mxfp4_moe_w1_clamped_relu2_m1_kernel(
    const Mxfp4MoeM1Desc* __restrict__ d_desc,
    const int32_t* __restrict__ d_num_active,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    float* __restrict__ inter_out_f32,
    int max_k,
    int L,
    int FF,
    float clamp_scale)
{
    const int k_idx = blockIdx.y;
    const int num_active = min(*d_num_active, max_k);
    if (k_idx >= num_active) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= FF) return;

    const int ng = L >> 5;
    const uint4* w1_q_row = reinterpret_cast<const uint4*>(
        d_desc->w1_q[k_idx] + size_t(n) * size_t(L >> 1));
    const uint8_t* w1_s_row = d_desc->w1_s[k_idx] + size_t(n) * size_t(ng);

    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const uint4 w_packed = ld_weight<NT>(w1_q_row + g);
        const uint8_t s_byte = ld_weight<NT>(w1_s_row + g);
        const int isum = mxfp4_group32_dp4a(w_packed, x_q + (g << 5));
        const float w_scale = nemochonk_ue8m0_to_f32(s_byte) * 0.5f;
        acc = fmaf(static_cast<float>(isum), w_scale * x_s[g], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        inter_out_f32[size_t(k_idx) * size_t(FF) + size_t(n)] =
            nemochonk_clamped_relu2(acc, clamp_scale);
    }
}

template <bool NT>
__global__ __launch_bounds__(128)
void mxfp4_moe_w2_accum_m1_kernel(
    const Mxfp4MoeM1Desc* __restrict__ d_desc,
    const int32_t* __restrict__ d_num_active,
    const int8_t* __restrict__ inter_q,
    const float* __restrict__ inter_s,
    float* __restrict__ y_out_f32,
    int max_k,
    int L,
    int FF,
    bool add_to_y)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= L) return;

    const int num_active = min(*d_num_active, max_k);
    const int ng = FF >> 5;
    float total_acc = 0.0f;

    for (int k_idx = 0; k_idx < num_active; ++k_idx) {
        const float expert_w = d_desc->w[k_idx];
        const uint4* w2_q_row = reinterpret_cast<const uint4*>(
            d_desc->w2_q[k_idx] + size_t(n) * size_t(FF >> 1));
        const uint8_t* w2_s_row = d_desc->w2_s[k_idx] + size_t(n) * size_t(ng);
        const int8_t* iq_k = inter_q + size_t(k_idx) * size_t(FF);
        const float* is_k = inter_s + size_t(k_idx) * size_t(ng);

        float k_acc = 0.0f;
        for (int g = lane; g < ng; g += 32) {
            const uint4 w_packed = ld_weight<NT>(w2_q_row + g);
            const uint8_t s_byte = ld_weight<NT>(w2_s_row + g);
            const int isum = mxfp4_group32_dp4a(w_packed, iq_k + (g << 5));
            const float w_scale = nemochonk_ue8m0_to_f32(s_byte) * 0.5f;
            k_acc = fmaf(static_cast<float>(isum), w_scale * is_k[g], k_acc);
        }
        k_acc = warp_sum(k_acc);
        total_acc = fmaf(expert_w, k_acc, total_acc);
    }

    if (lane == 0) {
        if (add_to_y) y_out_f32[n] += total_acc;
        else y_out_f32[n] = total_acc;
    }
}

// ============================================================================
// MoE M > 1 Grouped Direct Kernels & cuBLAS Helpers
// ============================================================================

template <bool USE_W4A8>
__global__ __launch_bounds__(128)
void mxfp4_moe_grouped_w1_clamped_relu2_kernel(
    const Mxfp4MoeExpertDesc* __restrict__ d_experts,
    int num_experts,
    const int32_t* __restrict__ d_sorted_slots,
    const float* __restrict__ x_f32,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    float* __restrict__ inter_out_f32,
    int L,
    int FF,
    float clamp_scale,
    int max_tok_for_direct)
{
    const int e = blockIdx.y;
    if (e >= num_experts) return;
    const Mxfp4MoeExpertDesc desc = d_experts[e];
    if (desc.tok_count <= 0) return;
    if (max_tok_for_direct > 0 && desc.tok_count >= max_tok_for_direct) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= FF) return;

    const int ng = L >> 5;
    const uint4* w1_q_row = reinterpret_cast<const uint4*>(
        desc.w1_q + size_t(n) * size_t(L >> 1));
    const uint8_t* w1_s_row = desc.w1_s + size_t(n) * size_t(ng);

    constexpr int TILE_T = 8;
    for (int t0 = 0; t0 < desc.tok_count; t0 += TILE_T) {
        const int cnt = min(TILE_T, desc.tok_count - t0);
        int32_t tok_ids[TILE_T];
        float acc[TILE_T];
#pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            tok_ids[t] = (t < cnt) ? d_sorted_slots[desc.tok_start + t0 + t] : 0;
            acc[t] = 0.0f;
        }

        for (int g = lane; g < ng; g += 32) {
            const uint4 w_packed = w1_q_row[g];
            const float w_scale = nemochonk_ue8m0_to_f32(w1_s_row[g]) * 0.5f;

            if constexpr (USE_W4A8) {
                const int32_t w4_0 = unpack_e2m1x2_lo4(w_packed.x);
                const int32_t w4_1 = unpack_e2m1x2_hi4(w_packed.x);
                const int32_t w4_2 = unpack_e2m1x2_lo4(w_packed.y);
                const int32_t w4_3 = unpack_e2m1x2_hi4(w_packed.y);
                const int32_t w4_4 = unpack_e2m1x2_lo4(w_packed.z);
                const int32_t w4_5 = unpack_e2m1x2_hi4(w_packed.z);
                const int32_t w4_6 = unpack_e2m1x2_lo4(w_packed.w);
                const int32_t w4_7 = unpack_e2m1x2_hi4(w_packed.w);

                for (int t = 0; t < cnt; ++t) {
                    const int tok = tok_ids[t];
                    const int8_t* xqm = x_q + size_t(tok) * size_t(L) + size_t(g << 5);
                    const int4 ax0 = *reinterpret_cast<const int4*>(xqm);
                    const int4 ax1 = *reinterpret_cast<const int4*>(xqm + 16);
                    int isum = 0;
                    isum = __dp4a(w4_0, ax0.x, isum);
                    isum = __dp4a(w4_1, ax0.y, isum);
                    isum = __dp4a(w4_2, ax0.z, isum);
                    isum = __dp4a(w4_3, ax0.w, isum);
                    isum = __dp4a(w4_4, ax1.x, isum);
                    isum = __dp4a(w4_5, ax1.y, isum);
                    isum = __dp4a(w4_6, ax1.z, isum);
                    isum = __dp4a(w4_7, ax1.w, isum);
                    const float xs = x_s[size_t(tok) * size_t(ng) + size_t(g)];
                    acc[t] = fmaf(static_cast<float>(isum), w_scale * xs, acc[t]);
                }
            } else {
                for (int t = 0; t < cnt; ++t) {
                    const int tok = tok_ids[t];
                    const float* xm = x_f32 + size_t(tok) * size_t(L) + size_t(g << 5);
                    acc[t] = fmaf(mxfp4_group32_f32(w_packed, xm), w_scale, acc[t]);
                }
            }
        }

        for (int t = 0; t < cnt; ++t) {
            const float sum = warp_sum(acc[t]);
            if (lane == 0) {
                const size_t slot = size_t(desc.tok_start + t0 + t);
                inter_out_f32[slot * size_t(FF) + size_t(n)] =
                    nemochonk_clamped_relu2(sum, clamp_scale);
            }
        }
    }
}

template <bool USE_W4A8>
__global__ __launch_bounds__(128)
void mxfp4_moe_grouped_w2_accum_kernel(
    const Mxfp4MoeExpertDesc* __restrict__ d_experts,
    int num_experts,
    const int32_t* __restrict__ d_sorted_slots,
    const float* __restrict__ d_sorted_weights,
    const float* __restrict__ inter_f32,
    const int8_t* __restrict__ inter_q,
    const float* __restrict__ inter_s,
    float* __restrict__ y_out_f32,
    int L,
    int FF,
    int max_tok_for_direct)
{
    const int e = blockIdx.y;
    if (e >= num_experts) return;
    const Mxfp4MoeExpertDesc desc = d_experts[e];
    if (desc.tok_count <= 0) return;
    if (max_tok_for_direct > 0 && desc.tok_count >= max_tok_for_direct) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 4 + warp;
    if (d >= L) return;

    const int ng = FF >> 5;
    const uint4* w2_q_row = reinterpret_cast<const uint4*>(
        desc.w2_q + size_t(d) * size_t(FF >> 1));
    const uint8_t* w2_s_row = desc.w2_s + size_t(d) * size_t(ng);

    constexpr int TILE_T = 8;
    for (int t0 = 0; t0 < desc.tok_count; t0 += TILE_T) {
        const int cnt = min(TILE_T, desc.tok_count - t0);
        int32_t tok_ids[TILE_T];
        float tok_ws[TILE_T];
        float acc[TILE_T];
#pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < cnt) {
                const int slot = desc.tok_start + t0 + t;
                tok_ids[t] = d_sorted_slots[slot];
                tok_ws[t] = d_sorted_weights[slot];
            } else {
                tok_ids[t] = 0;
                tok_ws[t] = 0.0f;
            }
            acc[t] = 0.0f;
        }

        for (int g = lane; g < ng; g += 32) {
            const uint4 w_packed = w2_q_row[g];
            const float w_scale = nemochonk_ue8m0_to_f32(w2_s_row[g]) * 0.5f;

            if constexpr (USE_W4A8) {
                const int32_t w4_0 = unpack_e2m1x2_lo4(w_packed.x);
                const int32_t w4_1 = unpack_e2m1x2_hi4(w_packed.x);
                const int32_t w4_2 = unpack_e2m1x2_lo4(w_packed.y);
                const int32_t w4_3 = unpack_e2m1x2_hi4(w_packed.y);
                const int32_t w4_4 = unpack_e2m1x2_lo4(w_packed.z);
                const int32_t w4_5 = unpack_e2m1x2_hi4(w_packed.z);
                const int32_t w4_6 = unpack_e2m1x2_lo4(w_packed.w);
                const int32_t w4_7 = unpack_e2m1x2_hi4(w_packed.w);

                for (int t = 0; t < cnt; ++t) {
                    const size_t slot = size_t(desc.tok_start + t0 + t);
                    const int8_t* iqm = inter_q + slot * size_t(FF) + size_t(g << 5);
                    const int4 ax0 = *reinterpret_cast<const int4*>(iqm);
                    const int4 ax1 = *reinterpret_cast<const int4*>(iqm + 16);
                    int isum = 0;
                    isum = __dp4a(w4_0, ax0.x, isum);
                    isum = __dp4a(w4_1, ax0.y, isum);
                    isum = __dp4a(w4_2, ax0.z, isum);
                    isum = __dp4a(w4_3, ax0.w, isum);
                    isum = __dp4a(w4_4, ax1.x, isum);
                    isum = __dp4a(w4_5, ax1.y, isum);
                    isum = __dp4a(w4_6, ax1.z, isum);
                    isum = __dp4a(w4_7, ax1.w, isum);
                    const float is = inter_s[slot * size_t(ng) + size_t(g)];
                    acc[t] = fmaf(static_cast<float>(isum), w_scale * is, acc[t]);
                }
            } else {
                for (int t = 0; t < cnt; ++t) {
                    const size_t slot = size_t(desc.tok_start + t0 + t);
                    const float* im = inter_f32 + slot * size_t(FF) + size_t(g << 5);
                    acc[t] = fmaf(mxfp4_group32_f32(w_packed, im), w_scale, acc[t]);
                }
            }
        }

        for (int t = 0; t < cnt; ++t) {
            const float sum = warp_sum(acc[t]);
            if (lane == 0) {
                atomicAdd(&y_out_f32[size_t(tok_ids[t]) * size_t(L) + size_t(d)], tok_ws[t] * sum);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void gather_f32_to_bf16_kernel(
    const float* __restrict__ src_f32,
    const int32_t* __restrict__ d_tok_ids,
    uint16_t* __restrict__ dst_bf16,
    int cnt,
    int K)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(cnt) * size_t(K);
    if (idx >= total) return;
    const int t = int(idx / size_t(K));
    const int k = int(idx - size_t(t) * size_t(K));
    const int tok = d_tok_ids[t];
    dst_bf16[idx] = nemochonk_f32_to_bf16_bits(src_f32[size_t(tok) * size_t(K) + size_t(k)]);
}

__global__ __launch_bounds__(256)
void apply_clamped_relu2_inplace_kernel(
    float* __restrict__ buf,
    size_t n,
    float clamp_scale)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    buf[i] = nemochonk_clamped_relu2(buf[i], clamp_scale);
}

__global__ __launch_bounds__(256)
void scatter_add_weighted_f32_kernel(
    const float* __restrict__ src_f32,
    const int32_t* __restrict__ d_tok_ids,
    const float* __restrict__ d_weights,
    float* __restrict__ y_out_f32,
    int cnt,
    int L)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(cnt) * size_t(L);
    if (idx >= total) return;
    const int t = int(idx / size_t(L));
    const int d = int(idx - size_t(t) * size_t(L));
    const int tok = d_tok_ids[t];
    const float w = d_weights[t];
    atomicAdd(&y_out_f32[size_t(tok) * size_t(L) + size_t(d)], w * src_f32[idx]);
}

// Dispatch helper for small-M (2..8) templated kernels
template <bool NT>
void dispatch_mxfp8_small_m(
    const uint8_t* W_fp8, const uint8_t* W_ue8m0,
    const float* x_f32, float* y_f32,
    int M, int N, int K, bool add_to_y, cudaStream_t stream)
{
    const int blocks = (N + 3) / 4;
    switch (M) {
        case 2: mxfp8_gemm_small_m_kernel<NT, 2><<<blocks, 128, 0, stream>>>(W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y); break;
        case 3: mxfp8_gemm_small_m_kernel<NT, 3><<<blocks, 128, 0, stream>>>(W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y); break;
        case 4: mxfp8_gemm_small_m_kernel<NT, 4><<<blocks, 128, 0, stream>>>(W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y); break;
        case 5: mxfp8_gemm_small_m_kernel<NT, 5><<<blocks, 128, 0, stream>>>(W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y); break;
        case 6: mxfp8_gemm_small_m_kernel<NT, 6><<<blocks, 128, 0, stream>>>(W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y); break;
        case 7: mxfp8_gemm_small_m_kernel<NT, 7><<<blocks, 128, 0, stream>>>(W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y); break;
        case 8: mxfp8_gemm_small_m_kernel<NT, 8><<<blocks, 128, 0, stream>>>(W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y); break;
        default: break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <bool NT>
void dispatch_bf16_small_m(
    const uint16_t* W_bf16,
    const float* x_f32, float* y_f32,
    int M, int N, int K, bool add_to_y, cudaStream_t stream)
{
    const int blocks = (N + 3) / 4;
    switch (M) {
        case 2: bf16_gemm_small_m_kernel<NT, 2><<<blocks, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
        case 3: bf16_gemm_small_m_kernel<NT, 3><<<blocks, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
        case 4: bf16_gemm_small_m_kernel<NT, 4><<<blocks, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
        case 5: bf16_gemm_small_m_kernel<NT, 5><<<blocks, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
        case 6: bf16_gemm_small_m_kernel<NT, 6><<<blocks, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
        case 7: bf16_gemm_small_m_kernel<NT, 7><<<blocks, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
        case 8: bf16_gemm_small_m_kernel<NT, 8><<<blocks, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
        default: break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <bool NT>
void dispatch_mxfp4_w4a8(
    const int8_t* x_q, const float* x_s,
    const uint8_t* W_q, const uint8_t* W_s,
    float* y_f32, int M, int N, int K,
    bool add_to_y, float scale, cudaStream_t stream)
{
    const int blocks = (N + 3) / 4;
    switch (M) {
        case 1: mxfp4_w4a8_gemv_kernel<NT, 1><<<blocks, 128, 0, stream>>>(x_q, x_s, W_q, W_s, y_f32, N, K, add_to_y, scale); break;
        case 2: mxfp4_w4a8_gemv_kernel<NT, 2><<<blocks, 128, 0, stream>>>(x_q, x_s, W_q, W_s, y_f32, N, K, add_to_y, scale); break;
        case 3: mxfp4_w4a8_gemv_kernel<NT, 3><<<blocks, 128, 0, stream>>>(x_q, x_s, W_q, W_s, y_f32, N, K, add_to_y, scale); break;
        case 4: mxfp4_w4a8_gemv_kernel<NT, 4><<<blocks, 128, 0, stream>>>(x_q, x_s, W_q, W_s, y_f32, N, K, add_to_y, scale); break;
        case 5: mxfp4_w4a8_gemv_kernel<NT, 5><<<blocks, 128, 0, stream>>>(x_q, x_s, W_q, W_s, y_f32, N, K, add_to_y, scale); break;
        case 6: mxfp4_w4a8_gemv_kernel<NT, 6><<<blocks, 128, 0, stream>>>(x_q, x_s, W_q, W_s, y_f32, N, K, add_to_y, scale); break;
        case 7: mxfp4_w4a8_gemv_kernel<NT, 7><<<blocks, 128, 0, stream>>>(x_q, x_s, W_q, W_s, y_f32, N, K, add_to_y, scale); break;
        case 8: mxfp4_w4a8_gemv_kernel<NT, 8><<<blocks, 128, 0, stream>>>(x_q, x_s, W_q, W_s, y_f32, N, K, add_to_y, scale); break;
        default: break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace

// ============================================================================
// Load-time BF16 -> MXFP8 Quantization (CPU + GPU)
// ============================================================================

void quantize_bf16_with_qscale_to_mxfp8_cpu(
    const uint16_t* w_bf16,
    const float* qscale_f32,
    uint8_t* out_fp8,
    uint8_t* out_ue8m0,
    int N,
    int K)
{
    if (N <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("quantize_bf16_with_qscale_to_mxfp8_cpu: K must be a multiple of 32");
    }
    const int ng = K >> 5;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 64)
#endif
    for (int n = 0; n < N; ++n) {
        const uint16_t* w_row = w_bf16 + size_t(n) * size_t(K);
        const float* qs_row = qscale_f32 + size_t(n) * size_t(ng);
        uint8_t* fp8_row = out_fp8 + size_t(n) * size_t(K);
        uint8_t* e8_row = out_ue8m0 + size_t(n) * size_t(ng);

        for (int g = 0; g < ng; ++g) {
            float s_eff = 1.0f;
            e8_row[g] = qscale_f32_to_ue8m0_clamped(qs_row[g], s_eff);
            const float inv_s = 1.0f / s_eff;
            const int base = g << 5;
            for (int i = 0; i < 32; ++i) {
                float v = nemochonk_bf16_bits_to_f32(w_row[base + i]) * inv_s;
                if (v > 448.0f) v = 448.0f;
                else if (v < -448.0f) v = -448.0f;
                fp8_row[base + i] = nemochonk_f32_to_fp8_e4m3fn_rtne(v);
            }
        }
    }
}

void quantize_bf16_online_to_mxfp8_cpu(
    const uint16_t* w_bf16,
    uint8_t* out_fp8,
    uint8_t* out_ue8m0,
    int N,
    int K)
{
    if (N <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("quantize_bf16_online_to_mxfp8_cpu: K must be a multiple of 32");
    }
    const int ng = K >> 5;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 64)
#endif
    for (int n = 0; n < N; ++n) {
        const uint16_t* w_row = w_bf16 + size_t(n) * size_t(K);
        uint8_t* fp8_row = out_fp8 + size_t(n) * size_t(K);
        uint8_t* e8_row = out_ue8m0 + size_t(n) * size_t(ng);

        for (int g = 0; g < ng; ++g) {
            const int base = g << 5;
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float w = nemochonk_bf16_bits_to_f32(w_row[base + i]);
                vals[i] = w;
                const float aw = std::fabs(w);
                if (aw > amax) amax = aw;
            }
            float s_eff = 1.0f;
            e8_row[g] = amax_to_ue8m0_clamped(amax, s_eff);
            const float inv_s = 1.0f / s_eff;
            for (int i = 0; i < 32; ++i) {
                float v = vals[i] * inv_s;
                if (v > 448.0f) v = 448.0f;
                else if (v < -448.0f) v = -448.0f;
                fp8_row[base + i] = nemochonk_f32_to_fp8_e4m3fn_rtne(v);
            }
        }
    }
}

void launch_quantize_bf16_with_qscale_to_mxfp8(
    const uint16_t* w_bf16,
    const float* qscale_f32,
    uint8_t* out_fp8,
    uint8_t* out_ue8m0,
    int N,
    int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("launch_quantize_bf16_with_qscale_to_mxfp8: K must be a multiple of 32");
    }
    const int total_groups = N * (K >> 5);
    const int blocks = (total_groups + 255) / 256;
    quantize_bf16_with_qscale_to_mxfp8_kernel<<<blocks, 256, 0, stream>>>(
        w_bf16, qscale_f32, out_fp8, out_ue8m0, total_groups);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_quantize_bf16_online_to_mxfp8(
    const uint16_t* w_bf16,
    uint8_t* out_fp8,
    uint8_t* out_ue8m0,
    int N,
    int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("launch_quantize_bf16_online_to_mxfp8: K must be a multiple of 32");
    }
    const int total_groups = N * (K >> 5);
    const int blocks = (total_groups + 7) / 8;
    quantize_bf16_online_to_mxfp8_kernel<<<blocks, 256, 0, stream>>>(
        w_bf16, out_fp8, out_ue8m0, total_groups);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// GPU Linear Kernels (MXFP8 + BF16) & Argmax
// ============================================================================

void launch_f32_to_bf16(
    const float* src,
    __nv_bfloat16* dst,
    size_t num_elems,
    cudaStream_t stream)
{
    if (num_elems == 0) return;
    if ((num_elems & 3ULL) == 0 &&
        (reinterpret_cast<uintptr_t>(src) & 15ULL) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0) {
        const size_t n4 = num_elems >> 2;
        f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(src),
            reinterpret_cast<uint2*>(dst),
            n4);
    } else {
        f32_to_bf16_kernel<<<int((num_elems + 255) / 256), 256, 0, stream>>>(
            src, reinterpret_cast<uint16_t*>(dst), num_elems);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mxfp8_dequant_bf16(
    const uint8_t* W_fp8,
    const uint8_t* W_ue8m0,
    __nv_bfloat16* dst_bf16,
    int N,
    int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("launch_mxfp8_dequant_bf16: K must be a multiple of 32");
    }
    const int total_groups = N * (K >> 5);
    const int blocks = (total_groups + 255) / 256;
    mxfp8_dequant_bf16_kernel<<<blocks, 256, 0, stream>>>(
        W_fp8, W_ue8m0, reinterpret_cast<uint16_t*>(dst_bf16), total_groups);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mxfp8_linear(
    const uint8_t* W_fp8,
    const uint8_t* W_ue8m0,
    const float* x_f32,
    float* y_f32,
    int M,
    int N,
    int K,
    bool add_to_y,
    __nv_bfloat16* d_scratch_bf16,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int nt_override)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("launch_mxfp8_linear: K must be a multiple of 32");
    }
    const bool use_nt = nefon_nontemporal_weight_loads(M, nt_override);

    if (M == 1) {
        if (N <= 256 && K >= 1024) {
            if (use_nt) {
                mxfp8_gemv_m1_splitk_kernel<true><<<N, 128, 0, stream>>>(
                    W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y);
            } else {
                mxfp8_gemv_m1_splitk_kernel<false><<<N, 128, 0, stream>>>(
                    W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y);
            }
        } else {
            const int blocks = (N + 3) / 4;
            if (use_nt) {
                mxfp8_gemv_m1_kernel<true><<<blocks, 128, 0, stream>>>(
                    W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y);
            } else {
                mxfp8_gemv_m1_kernel<false><<<blocks, 128, 0, stream>>>(
                    W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y);
            }
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    if (M <= 8) {
        if (use_nt) {
            dispatch_mxfp8_small_m<true>(W_fp8, W_ue8m0, x_f32, y_f32, M, N, K, add_to_y, stream);
        } else {
            dispatch_mxfp8_small_m<false>(W_fp8, W_ue8m0, x_f32, y_f32, M, N, K, add_to_y, stream);
        }
        return;
    }

    if (cublas != nullptr && d_scratch_bf16 != nullptr) {
        __nv_bfloat16* x_bf16 = d_scratch_bf16;
        __nv_bfloat16* w_bf16 = d_scratch_bf16 + size_t(M) * size_t(K);
        launch_f32_to_bf16(x_f32, x_bf16, size_t(M) * size_t(K), stream);

        // Chunk over N if [N, K] exceeds 8M BF16 elements (16 MiB) so huge matrices (e.g. lm_head) stay bounded.
        constexpr size_t MAX_W_TILE_ELEMS = 8ULL * 1024ULL * 1024ULL;
        int tile_n = N;
        if (size_t(N) * size_t(K) > MAX_W_TILE_ELEMS) {
            tile_n = std::max(1, int(MAX_W_TILE_ELEMS / size_t(K)));
        }

        NEMO_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        const float alpha = 1.0f;
        const float beta = add_to_y ? 1.0f : 0.0f;
        const int ng = K >> 5;

        for (int n0 = 0; n0 < N; n0 += tile_n) {
            const int tn = std::min(tile_n, N - n0);
            launch_mxfp8_dequant_bf16(
                W_fp8 + size_t(n0) * size_t(K),
                W_ue8m0 + size_t(n0) * size_t(ng),
                w_bf16, tn, K, stream);
            NEMO_CUBLAS_CHECK(cublasGemmEx(
                cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                tn, M, K,
                &alpha,
                w_bf16, CUDA_R_16BF, K,
                x_bf16, CUDA_R_16BF, K,
                &beta,
                y_f32 + n0, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        return;
    }

    // Fallback when cublas or scratch is omitted: stream M in slices of 8
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int bm = std::min(8, M - m0);
        launch_mxfp8_linear(
            W_fp8, W_ue8m0,
            x_f32 + size_t(m0) * size_t(K),
            y_f32 + size_t(m0) * size_t(N),
            bm, N, K, add_to_y, nullptr, nullptr, stream, nt_override);
    }
}

void launch_bf16_linear(
    const uint16_t* W_bf16,
    const float* x_f32,
    float* y_f32,
    int M,
    int N,
    int K,
    bool add_to_y,
    __nv_bfloat16* d_scratch_bf16,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int nt_override)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const bool use_nt = nefon_nontemporal_weight_loads(M, nt_override);

    if (M == 1 && (K & 7) == 0) {
        if (N <= 256 && K >= 1024) {
            if (use_nt) {
                bf16_gemv_m1_splitk_kernel<true><<<N, 128, 0, stream>>>(
                    W_bf16, x_f32, y_f32, N, K, add_to_y);
            } else {
                bf16_gemv_m1_splitk_kernel<false><<<N, 128, 0, stream>>>(
                    W_bf16, x_f32, y_f32, N, K, add_to_y);
            }
        } else {
            const int blocks = (N + 3) / 4;
            if (use_nt) {
                bf16_gemv_m1_kernel<true><<<blocks, 128, 0, stream>>>(
                    W_bf16, x_f32, y_f32, N, K, add_to_y);
            } else {
                bf16_gemv_m1_kernel<false><<<blocks, 128, 0, stream>>>(
                    W_bf16, x_f32, y_f32, N, K, add_to_y);
            }
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    if (M <= 8 && (K & 7) == 0) {
        if (M == 1) {
            // Already handled above; unreachable
            return;
        }
        if (use_nt) {
            dispatch_bf16_small_m<true>(W_bf16, x_f32, y_f32, M, N, K, add_to_y, stream);
        } else {
            dispatch_bf16_small_m<false>(W_bf16, x_f32, y_f32, M, N, K, add_to_y, stream);
        }
        return;
    }

    if (M > 8 && cublas != nullptr && d_scratch_bf16 != nullptr) {
        __nv_bfloat16* x_bf16 = d_scratch_bf16;
        launch_f32_to_bf16(x_f32, x_bf16, size_t(M) * size_t(K), stream);

        NEMO_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        const float alpha = 1.0f;
        const float beta = add_to_y ? 1.0f : 0.0f;
        NEMO_CUBLAS_CHECK(cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            reinterpret_cast<const __nv_bfloat16*>(W_bf16), CUDA_R_16BF, K,
            x_bf16, CUDA_R_16BF, K,
            &beta,
            y_f32, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return;
    }

    if ((K & 7) == 0 && M > 8) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int bm = std::min(8, M - m0);
            launch_bf16_linear(
                W_bf16,
                x_f32 + size_t(m0) * size_t(K),
                y_f32 + size_t(m0) * size_t(N),
                bm, N, K, add_to_y, nullptr, nullptr, stream, nt_override);
        }
        return;
    }

    // Generic unaligned K fallback
    dim3 grid((N + 3) / 4, M);
    bf16_gemm_generic_kernel<<<grid, 128, 0, stream>>>(W_bf16, x_f32, y_f32, M, N, K, add_to_y);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_linear(
    const MatrixWeight& w,
    const float* x_f32,
    float* y_f32,
    int M,
    bool add_to_y,
    __nv_bfloat16* d_scratch_bf16,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int nt_override)
{
    if (w.is_fp8) {
        launch_mxfp8_linear(
            static_cast<const uint8_t*>(w.ptr),
            w.ue8m0_scales,
            x_f32, y_f32, M, w.rows, w.cols,
            add_to_y, d_scratch_bf16, cublas, stream, nt_override);
    } else {
        launch_bf16_linear(
            static_cast<const uint16_t*>(w.ptr),
            x_f32, y_f32, M, w.rows, w.cols,
            add_to_y, d_scratch_bf16, cublas, stream, nt_override);
    }
}

void launch_mxfp8_gemv_argmax_f32(
    const uint8_t* W_fp8,
    const uint8_t* W_ue8m0,
    const float* x_f32,
    float* d_scratch,
    int32_t* d_argmax_out,
    int N,
    int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("launch_mxfp8_gemv_argmax_f32: K must be a multiple of 32");
    }
    const int blocks = (N + 3) / 4;
    float* b_vals = d_scratch;
    int32_t* b_idxs = reinterpret_cast<int32_t*>(d_scratch + blocks);
    mxfp8_gemv_argmax_stage1_kernel<<<blocks, 128, 0, stream>>>(
        W_fp8, W_ue8m0, x_f32, b_vals, b_idxs, N, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    argmax_reduce_blocks_kernel<<<1, 256, 0, stream>>>(
        b_vals, b_idxs, d_argmax_out, blocks);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_bf16_gemv_argmax_f32(
    const uint16_t* W_bf16,
    const float* x_f32,
    float* d_scratch,
    int32_t* d_argmax_out,
    int N,
    int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    const int blocks = (N + 3) / 4;
    float* b_vals = d_scratch;
    int32_t* b_idxs = reinterpret_cast<int32_t*>(d_scratch + blocks);
    bf16_gemv_argmax_stage1_kernel<<<blocks, 128, 0, stream>>>(
        W_bf16, x_f32, b_vals, b_idxs, N, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    argmax_reduce_blocks_kernel<<<1, 256, 0, stream>>>(
        b_vals, b_idxs, d_argmax_out, blocks);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// GPU Native MXFP4 Kernels
// ============================================================================

void launch_mxfp4_quant_act_int8(
    const float* x_f32,
    int8_t* x_q,
    float* x_s,
    int M,
    int K,
    cudaStream_t stream)
{
    if (M <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_quant_act_int8: K must be a multiple of 32");
    }
    const int total_groups = M * (K >> 5);
    const int blocks = (total_groups + 7) / 8;
    mxfp4_quant_act_int8_kernel<<<blocks, 256, 0, stream>>>(
        x_f32, x_q, x_s, total_groups);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mxfp4_quant_act_int8_active(
    const float* x_f32,
    int8_t* x_q,
    float* x_s,
    const int32_t* d_num_active,
    int max_k,
    int K,
    cudaStream_t stream)
{
    if (max_k <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_quant_act_int8_active: K must be a multiple of 32");
    }
    const int ng = K >> 5;
    dim3 grid((ng + 7) / 8, max_k);
    mxfp4_quant_act_int8_active_kernel<<<grid, 256, 0, stream>>>(
        x_f32, x_q, x_s, d_num_active, max_k, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mxfp4_w4a8_gemv(
    const int8_t* x_q,
    const float* x_s,
    const uint8_t* W_q,
    const uint8_t* W_s,
    float* y_f32,
    int M,
    int N,
    int K,
    bool add_to_y,
    float scale,
    cudaStream_t stream,
    int nt_override)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_w4a8_gemv: K must be a multiple of 32");
    }
    const int ng = K >> 5;
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int bm = std::min(8, M - m0);
        const bool use_nt = nefon_nontemporal_weight_loads(bm, nt_override);
        const int8_t* xqm = x_q + size_t(m0) * size_t(K);
        const float* xsm = x_s + size_t(m0) * size_t(ng);
        float* ym = y_f32 + size_t(m0) * size_t(N);
        if (use_nt) {
            dispatch_mxfp4_w4a8<true>(xqm, xsm, W_q, W_s, ym, bm, N, K, add_to_y, scale, stream);
        } else {
            dispatch_mxfp4_w4a8<false>(xqm, xsm, W_q, W_s, ym, bm, N, K, add_to_y, scale, stream);
        }
    }
}

void launch_mxfp4_dequant_bf16(
    const uint8_t* W_q,
    const uint8_t* W_s,
    __nv_bfloat16* dst_bf16,
    int N,
    int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_dequant_bf16: K must be a multiple of 32");
    }
    const int total_groups = N * (K >> 5);
    const int blocks = (total_groups + 255) / 256;
    mxfp4_dequant_bf16_kernel<<<blocks, 256, 0, stream>>>(
        W_q, W_s, reinterpret_cast<uint16_t*>(dst_bf16), total_groups);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mxfp4_moe_w1_clamped_relu2_m1(
    const Mxfp4MoeM1Desc* d_desc,
    const int32_t* d_num_active,
    const int8_t* x_q,
    const float* x_s,
    float* inter_out_f32,
    int max_k,
    int L,
    int FF,
    float clamp_scale,
    cudaStream_t stream)
{
    if (max_k <= 0 || L <= 0 || FF <= 0) return;
    if ((L & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_moe_w1_clamped_relu2_m1: L must be a multiple of 32");
    }
    const bool use_nt = nefon_nontemporal_weight_loads(1);
    dim3 grid((FF + 3) / 4, max_k);
    if (use_nt) {
        mxfp4_moe_w1_clamped_relu2_m1_kernel<true><<<grid, 128, 0, stream>>>(
            d_desc, d_num_active, x_q, x_s, inter_out_f32, max_k, L, FF, clamp_scale);
    } else {
        mxfp4_moe_w1_clamped_relu2_m1_kernel<false><<<grid, 128, 0, stream>>>(
            d_desc, d_num_active, x_q, x_s, inter_out_f32, max_k, L, FF, clamp_scale);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mxfp4_moe_w2_accum_m1(
    const Mxfp4MoeM1Desc* d_desc,
    const int32_t* d_num_active,
    const int8_t* inter_q,
    const float* inter_s,
    float* y_out_f32,
    int max_k,
    int L,
    int FF,
    cudaStream_t stream,
    bool add_to_y)
{
    if (max_k <= 0 || L <= 0 || FF <= 0) return;
    if ((FF & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_moe_w2_accum_m1: FF must be a multiple of 32");
    }
    const bool use_nt = nefon_nontemporal_weight_loads(1);
    const int blocks = (L + 3) / 4;
    if (use_nt) {
        mxfp4_moe_w2_accum_m1_kernel<true><<<blocks, 128, 0, stream>>>(
            d_desc, d_num_active, inter_q, inter_s, y_out_f32, max_k, L, FF, add_to_y);
    } else {
        mxfp4_moe_w2_accum_m1_kernel<false><<<blocks, 128, 0, stream>>>(
            d_desc, d_num_active, inter_q, inter_s, y_out_f32, max_k, L, FF, add_to_y);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mxfp4_moe_grouped_w1_clamped_relu2(
    const Mxfp4MoeExpertDesc* d_experts,
    int num_experts,
    const int32_t* d_sorted_slots,
    const float* x_f32,
    float* inter_out_f32,
    int L,
    int FF,
    float clamp_scale,
    cudaStream_t stream,
    const int8_t* x_q,
    const float* x_s,
    const Mxfp4MoeExpertDesc* h_experts,
    __nv_bfloat16* d_scratch_bf16,
    cublasHandle_t cublas)
{
    if (num_experts <= 0 || L <= 0 || FF <= 0) return;
    if ((L & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_moe_grouped_w1_clamped_relu2: L must be a multiple of 32");
    }

    const bool use_cublas = (h_experts != nullptr && cublas != nullptr && d_scratch_bf16 != nullptr);
    const int direct_cap = use_cublas ? 16 : 0;

    bool any_small = !use_cublas;
    if (use_cublas) {
        for (int e = 0; e < num_experts; ++e) {
            if (h_experts[e].tok_count > 0 && h_experts[e].tok_count < 16) {
                any_small = true;
                break;
            }
        }
    }

    if (any_small) {
        dim3 grid((FF + 3) / 4, num_experts);
        if (x_q != nullptr && x_s != nullptr) {
            mxfp4_moe_grouped_w1_clamped_relu2_kernel<true><<<grid, 128, 0, stream>>>(
                d_experts, num_experts, d_sorted_slots, x_f32, x_q, x_s,
                inter_out_f32, L, FF, clamp_scale, direct_cap);
        } else {
            mxfp4_moe_grouped_w1_clamped_relu2_kernel<false><<<grid, 128, 0, stream>>>(
                d_experts, num_experts, d_sorted_slots, x_f32, nullptr, nullptr,
                inter_out_f32, L, FF, clamp_scale, direct_cap);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }

    if (use_cublas) {
        NEMO_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        __nv_bfloat16* w_bf16 = d_scratch_bf16;
        __nv_bfloat16* x_gather_bf16 = d_scratch_bf16 + size_t(FF) * size_t(L);

        for (int e = 0; e < num_experts; ++e) {
            const auto& ed = h_experts[e];
            if (ed.tok_count < 16) continue;
            launch_mxfp4_dequant_bf16(ed.w1_q, ed.w1_s, w_bf16, FF, L, stream);
            const size_t x_elems = size_t(ed.tok_count) * size_t(L);
            gather_f32_to_bf16_kernel<<<int((x_elems + 255) / 256), 256, 0, stream>>>(
                x_f32, d_sorted_slots + ed.tok_start,
                reinterpret_cast<uint16_t*>(x_gather_bf16), ed.tok_count, L);
            HF_CUDA_CHECK(cudaPeekAtLastError());

            float* dst_inter = inter_out_f32 + size_t(ed.tok_start) * size_t(FF);
            NEMO_CUBLAS_CHECK(cublasGemmEx(
                cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                FF, ed.tok_count, L,
                &alpha,
                w_bf16, CUDA_R_16BF, L,
                x_gather_bf16, CUDA_R_16BF, L,
                &beta,
                dst_inter, CUDA_R_32F, FF,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            const size_t out_elems = size_t(ed.tok_count) * size_t(FF);
            apply_clamped_relu2_inplace_kernel<<<int((out_elems + 255) / 256), 256, 0, stream>>>(
                dst_inter, out_elems, clamp_scale);
            HF_CUDA_CHECK(cudaPeekAtLastError());
        }
    }
}

void launch_mxfp4_moe_grouped_w2_accum(
    const Mxfp4MoeExpertDesc* d_experts,
    int num_experts,
    const int32_t* d_sorted_slots,
    const float* d_sorted_weights,
    const float* inter_f32,
    float* y_out_f32,
    int L,
    int FF,
    cudaStream_t stream,
    const int8_t* inter_q,
    const float* inter_s,
    const Mxfp4MoeExpertDesc* h_experts,
    __nv_bfloat16* d_scratch_bf16,
    cublasHandle_t cublas)
{
    if (num_experts <= 0 || L <= 0 || FF <= 0) return;
    if ((FF & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_moe_grouped_w2_accum: FF must be a multiple of 32");
    }

    const bool use_cublas = (h_experts != nullptr && cublas != nullptr && d_scratch_bf16 != nullptr);
    const int direct_cap = use_cublas ? 16 : 0;

    bool any_small = !use_cublas;
    if (use_cublas) {
        for (int e = 0; e < num_experts; ++e) {
            if (h_experts[e].tok_count > 0 && h_experts[e].tok_count < 16) {
                any_small = true;
                break;
            }
        }
    }

    if (any_small) {
        dim3 grid((L + 3) / 4, num_experts);
        if (inter_q != nullptr && inter_s != nullptr) {
            mxfp4_moe_grouped_w2_accum_kernel<true><<<grid, 128, 0, stream>>>(
                d_experts, num_experts, d_sorted_slots, d_sorted_weights,
                inter_f32, inter_q, inter_s, y_out_f32, L, FF, direct_cap);
        } else {
            mxfp4_moe_grouped_w2_accum_kernel<false><<<grid, 128, 0, stream>>>(
                d_experts, num_experts, d_sorted_slots, d_sorted_weights,
                inter_f32, nullptr, nullptr, y_out_f32, L, FF, direct_cap);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }

    if (use_cublas) {
        NEMO_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        __nv_bfloat16* w_bf16 = d_scratch_bf16;
        const size_t w_elems = size_t(L) * size_t(FF);
        __nv_bfloat16* inter_bf16 = d_scratch_bf16 + w_elems;

        for (int e = 0; e < num_experts; ++e) {
            const auto& ed = h_experts[e];
            if (ed.tok_count < 16) continue;
            launch_mxfp4_dequant_bf16(ed.w2_q, ed.w2_s, w_bf16, L, FF, stream);

            const size_t in_elems = size_t(ed.tok_count) * size_t(FF);
            launch_f32_to_bf16(
                inter_f32 + size_t(ed.tok_start) * size_t(FF),
                inter_bf16, in_elems, stream);

            // Place FP32 GEMM temporary output after inter_bf16 (aligned up to 2 BF16 = 4 bytes)
            const size_t tmp_off = (w_elems + in_elems + 1ULL) & ~1ULL;
            float* y_tmp_f32 = reinterpret_cast<float*>(d_scratch_bf16 + tmp_off);

            NEMO_CUBLAS_CHECK(cublasGemmEx(
                cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                L, ed.tok_count, FF,
                &alpha,
                w_bf16, CUDA_R_16BF, FF,
                inter_bf16, CUDA_R_16BF, FF,
                &beta,
                y_tmp_f32, CUDA_R_32F, L,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            const size_t y_elems = size_t(ed.tok_count) * size_t(L);
            scatter_add_weighted_f32_kernel<<<int((y_elems + 255) / 256), 256, 0, stream>>>(
                y_tmp_f32,
                d_sorted_slots + ed.tok_start,
                d_sorted_weights + ed.tok_start,
                y_out_f32, ed.tok_count, L);
            HF_CUDA_CHECK(cudaPeekAtLastError());
        }
    }
}

} // namespace nemochonk
} // namespace hf
