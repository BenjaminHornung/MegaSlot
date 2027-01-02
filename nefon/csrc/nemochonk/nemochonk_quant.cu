#include "nemochonk_quant.cuh"
#include "nemochonk_w137_c_exl3_single_m12.hpp"
#include "nemochonk_w139_a_exl3_m12_residual.hpp"
#include "nemochonk_w140_d_exl3_fused_expand.hpp"
#include "nemochonk_w111_b4_turbo.hpp"
#include "nemochonk_w136_c_gdp_launch_collapse.hpp"
#include "env_compat.hpp"
#include "graph_any_order.hpp"
#include "nemochonk_q4_trunk.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "nontemporal_load.cuh"
#include "kernel_contract.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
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
void launch_exl3_linear_prefill_budget(
    const half* x,
    void* scratch,
    size_t explicit_scratch_bytes,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    bool input_prerotated,
    int y_row_stride);

bool exl3_mr_wht_i8_prefill_eligible(
    const Exl3Linear& w,
    int M,
    size_t scratch_bytes) noexcept;

bool launch_exl3_linear_prefill_budget_prequant_i8(
    const int8_t* x_q_i8,
    const float* s_x,
    const int32_t* row_sum_xq,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int y_row_stride = 0);

bool launch_exl3_linear_clamped_relu2_wht128_f16(
    const half* x_rot,
    void* scratch,
    size_t scratch_bytes,
    const Exl3Linear& w1,
    const half* w2_suh,
    float clamp_scale,
    half* a1_rot_out,
    int M,
    cudaStream_t stream);

bool launch_exl3_linear_prefill_cublas_budget(
    const half* x_rot,
    void* scratch,
    size_t scratch_bytes,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int y_row_stride,
    int min_m);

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

__device__ __forceinline__ int mxfp4_octo_dp4a(uint32_t w_word, int32_t q_lo, int32_t q_hi, int acc) {
    acc = __dp4a(unpack_e2m1x2_lo4(w_word), q_lo, acc);
    acc = __dp4a(unpack_e2m1x2_hi4(w_word), q_hi, acc);
    return acc;
}

__device__ __forceinline__ int mxfp4_group32_dp4a(const uint4& w_packed, const int8_t* x_q32) {
    const int4 ax0 = *reinterpret_cast<const int4*>(x_q32);
    const int4 ax1 = *reinterpret_cast<const int4*>(x_q32 + 16);
    int isum = 0;
    isum = mxfp4_octo_dp4a(w_packed.x, ax0.x, ax0.y, isum);
    isum = mxfp4_octo_dp4a(w_packed.y, ax0.z, ax0.w, isum);
    isum = mxfp4_octo_dp4a(w_packed.z, ax1.x, ax1.y, isum);
    isum = mxfp4_octo_dp4a(w_packed.w, ax1.z, ax1.w, isum);
    return isum;
}

// 256-entry Byte -> 2xFP16 LDS LUT for branch-free MXFP4 nibble unpack (1 KiB LDS).
// Maps packed byte b -> (nemochonk_fp4_e2m1_to_f32(b & 0xF), nemochonk_fp4_e2m1_to_f32(b >> 4)).
// Note: omit __restrict__ on CTA-shared LDS parameters for LLVM/HIP gfx1100 barrier safety.
__device__ __forceinline__ void init_mxfp4_e2m1_lut(__half2* s_lut) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int b = tid; b < 256; b += 128) {
        const float lo = nemochonk_fp4_e2m1_to_f32(static_cast<uint32_t>(b) & 0xFu);
        const float hi = nemochonk_fp4_e2m1_to_f32(static_cast<uint32_t>(b) >> 4);
        s_lut[b] = __floats2half2_rn(lo, hi);
    }
}

__device__ __forceinline__ float mxfp4_octo_w8_dot_i8(
    const float2& w01, const float2& w23, const float2& w45, const float2& w67,
    int32_t q_lo, int32_t q_hi)
{
    float s = w01.x * static_cast<float>(static_cast<int8_t>(q_lo & 0xFF));
    s = fmaf(w01.y, static_cast<float>(static_cast<int8_t>((q_lo >> 8) & 0xFF)), s);
    s = fmaf(w23.x, static_cast<float>(static_cast<int8_t>((q_lo >> 16) & 0xFF)), s);
    s = fmaf(w23.y, static_cast<float>(static_cast<int8_t>(q_lo >> 24)), s);
    s = fmaf(w45.x, static_cast<float>(static_cast<int8_t>(q_hi & 0xFF)), s);
    s = fmaf(w45.y, static_cast<float>(static_cast<int8_t>((q_hi >> 8) & 0xFF)), s);
    s = fmaf(w67.x, static_cast<float>(static_cast<int8_t>((q_hi >> 16) & 0xFF)), s);
    s = fmaf(w67.y, static_cast<float>(static_cast<int8_t>(q_hi >> 24)), s);
    return s;
}

__device__ __forceinline__ float mxfp4_octo_w8_dot_f32(
    const float2& w01, const float2& w23, const float2& w45, const float2& w67,
    const float4& x0, const float4& x1)
{
    float s = w01.x * x0.x;
    s = fmaf(w01.y, x0.y, s);
    s = fmaf(w23.x, x0.z, s);
    s = fmaf(w23.y, x0.w, s);
    s = fmaf(w45.x, x1.x, s);
    s = fmaf(w45.y, x1.y, s);
    s = fmaf(w67.x, x1.z, s);
    s = fmaf(w67.y, x1.w, s);
    return s;
}

__device__ __forceinline__ float mxfp4_octo_lut_dot_i8(
    uint32_t w_word, int32_t q_lo, int32_t q_hi, const __half2* s_lut)
{
    const float2 w01 = __half22float2(s_lut[w_word & 0xFFu]);
    const float2 w23 = __half22float2(s_lut[(w_word >> 8) & 0xFFu]);
    const float2 w45 = __half22float2(s_lut[(w_word >> 16) & 0xFFu]);
    const float2 w67 = __half22float2(s_lut[w_word >> 24]);
    return mxfp4_octo_w8_dot_i8(w01, w23, w45, w67, q_lo, q_hi);
}

__device__ __forceinline__ float mxfp4_group32_lut_i8(
    const uint4& w_packed, const int8_t* x_q32, const __half2* s_lut)
{
    const int4 ax0 = *reinterpret_cast<const int4*>(x_q32);
    const int4 ax1 = *reinterpret_cast<const int4*>(x_q32 + 16);
    float fsum = mxfp4_octo_lut_dot_i8(w_packed.x, ax0.x, ax0.y, s_lut);
    fsum += mxfp4_octo_lut_dot_i8(w_packed.y, ax0.z, ax0.w, s_lut);
    fsum += mxfp4_octo_lut_dot_i8(w_packed.z, ax1.x, ax1.y, s_lut);
    fsum += mxfp4_octo_lut_dot_i8(w_packed.w, ax1.z, ax1.w, s_lut);
    return fsum;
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
void f32_to_f16_vec4_kernel(
    const float4* __restrict__ src,
    uint2* __restrict__ dst,
    size_t n4)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 f = src[i];
    const half2 h0 = __floats2half2_rn(f.x, f.y);
    const half2 h1 = __floats2half2_rn(f.z, f.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    dst[i] = out;
}

__global__ __launch_bounds__(256)
void f32_to_f16_kernel(
    const float* __restrict__ src,
    half* __restrict__ dst,
    size_t n)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2half_rn(src[i]);
}

__global__ __launch_bounds__(256)
void add_f32_inplace_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] += src[i];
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
    bool add_to_y,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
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
    bool add_to_y,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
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
    int K,
    bool mask_reserved_992_995)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    float val = -3.402823466e+38f;
    if (row < N && !(mask_reserved_992_995 && N > 995 && row >= 992 && row <= 995)) {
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
// Fused multi-output M=1 GEMV over MXFP8 / BF16 projections (MTP draft step)
// ============================================================================

constexpr int kFp8MultiM1Rows = 4;  // Rows per 32-lane workgroup; all 4 share one x load.

struct Fp8MultiM1Proj {
    const uint8_t* W;       // MXFP8 payload or raw BF16 bits, row-major [N, K]
    const uint8_t* ue8m0;   // MXFP8 scales [N, K / 32]; nullptr for BF16
    const float* x;
    float* y;
    int N;
    int K;
    int block0;             // First workgroup of this projection
    uint32_t flags;
};

enum : uint32_t {
    kFp8MultiIsFp8  = 1u,
    kFp8MultiSplitK = 2u,   // Reproduce the summation order of the split-K single kernels
    kFp8MultiRelu2  = 4u,   // Apply nemochonk_clamped_relu2 before the store
};

struct Fp8MultiM1Args {
    Fp8MultiM1Proj p[kFp8LinearMultiM1Max];
    int count;
    float clamp_scale;
};
// Native-Linux pack: the graph pass reads the buffers of this kernel out of the struct (include/graph_any_order.hpp).
static_assert(sizeof(Fp8MultiM1Proj) == any_order::kFp8MultiProj && offsetof(Fp8MultiM1Proj, y) == 8 * any_order::kFp8MultiReads &&
              kFp8LinearMultiM1Max == any_order::kFp8MultiMax && offsetof(Fp8MultiM1Args, count) == any_order::kFp8MultiProj * any_order::kFp8MultiMax);

// 16-byte load tagged as global memory (pointers inside by-value structs lose the kernarg inference).
template <bool NT>
__device__ __forceinline__ uint4 ld_global_u4(const void* ptr) {
    const auto p = as_global_ptr(static_cast<const uint64_t*>(ptr));
    const uint64_t lo = ld_weight<NT>(p);
    const uint64_t hi = ld_weight<NT>(p + 1);
    return make_uint4(static_cast<uint32_t>(lo), static_cast<uint32_t>(lo >> 32),
                      static_cast<uint32_t>(hi), static_cast<uint32_t>(hi >> 32));
}

__device__ __forceinline__ float4 ld_global_f4(const float* ptr) {
    const uint4 u = ld_global_u4<false>(ptr);
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

// Branch-free E4M3FN decode of the byte in bits 31..24. Exact for every non-NaN code, including
// subnormals (needs FP32 denormals, which is the HIP and CUDA default). NaN codes are handled by
// mxfp8_word4_nan_bits.
__device__ __forceinline__ float mxfp8_top_byte_to_f32(uint32_t top) {
    const uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(top) >> 4) & 0x87F00000u;
    return __uint_as_float(bits) * 0x1p120f;
}

// Nonzero iff any byte of p is a NaN code (0x7F / 0xFF).
__device__ __forceinline__ uint32_t mxfp8_word4_nan_bits(uint32_t p) {
    return ((p & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
}

// Same operation order as mxfp8_word4_dot_f32.
__device__ __forceinline__ float mxfp8_word4_dot_bf_f32(uint32_t p, const float4& xv) {
    float s = fmaf(mxfp8_top_byte_to_f32(p << 24), xv.x, 0.0f);
    s = fmaf(mxfp8_top_byte_to_f32(p << 16), xv.y, s);
    s = fmaf(mxfp8_top_byte_to_f32(p << 8), xv.z, s);
    s = fmaf(mxfp8_top_byte_to_f32(p), xv.w, s);
    return s;
}

// Compiler-only barrier (emits no instruction): ties all weight words together so LLVM cannot sink
// some of the loads below the arithmetic of earlier rows.
__device__ __forceinline__ void fp8_multi_m1_pin_loads(uint4 (&w)[kFp8MultiM1Rows]) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    static_assert(kFp8MultiM1Rows == 4, "operand list below covers 4 rows");
    __asm__ __volatile__("" :
        "+v"(w[0].x), "+v"(w[0].y), "+v"(w[0].z), "+v"(w[0].w),
        "+v"(w[1].x), "+v"(w[1].y), "+v"(w[1].z), "+v"(w[1].w),
        "+v"(w[2].x), "+v"(w[2].y), "+v"(w[2].z), "+v"(w[2].w),
        "+v"(w[3].x), "+v"(w[3].y), "+v"(w[3].z), "+v"(w[3].w));
#else
    (void)w;
#endif
}

// Computes kFp8MultiM1Rows dot products starting at row0. Rows past N repeat row N - 1 and are not stored.
// Per-lane accumulation matches the single-projection kernels:
//   parts = 1: mxfp8_gemv_m1_kernel / bf16_gemv_m1_kernel
//   parts = 4: the *_splitk kernels; each of their 4 warps becomes one sequential partial sum.
template <bool NT, bool IS_FP8>
__device__ __forceinline__ void fp8_multi_m1_dot_rows(
    const Fp8MultiM1Proj& d, int row0, int parts, float* out)
{
    constexpr int R = kFp8MultiM1Rows;
    constexpr int LOG_E = IS_FP8 ? 4 : 3;
    const int lane = threadIdx.x & 31;
    const int n_grp = d.K >> LOG_E;
    const size_t row_bytes = IS_FP8 ? size_t(d.K) : size_t(d.K) * 2;

    const uint8_t* w_row[R];
    const uint8_t* s_row[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, d.N - 1);
        w_row[r] = d.W + size_t(row) * row_bytes;
        if constexpr (IS_FP8) s_row[r] = d.ue8m0 + size_t(row) * size_t(d.K >> 5);
    }

    for (int q = 0; q < parts; ++q) {
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;

#pragma unroll 1
        for (int g = lane + 32 * q; g < n_grp; g += 32 * parts) {
            const float* xg = d.x + (size_t(g) << LOG_E);
            const float4 x0 = ld_global_f4(xg);
            const float4 x1 = ld_global_f4(xg + 4);
            // Issue all weight loads before any arithmetic so the rows wait on memory together.
            uint4 wv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) wv[r] = ld_global_u4<NT>(w_row[r] + (size_t(g) << 4));
            if constexpr (IS_FP8) {
                uint8_t sv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) sv[r] = ld_weight<NT>(as_global_ptr(s_row[r] + (g >> 1)));
                const float4 x2 = ld_global_f4(xg + 8);
                const float4 x3 = ld_global_f4(xg + 12);
                fp8_multi_m1_pin_loads(wv);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint4 w = wv[r];
                    float s = mxfp8_word4_dot_bf_f32(w.x, x0);
                    s += mxfp8_word4_dot_bf_f32(w.y, x1);
                    s += mxfp8_word4_dot_bf_f32(w.z, x2);
                    s += mxfp8_word4_dot_bf_f32(w.w, x3);
                    const uint32_t nan_bits = mxfp8_word4_nan_bits(w.x) | mxfp8_word4_nan_bits(w.y) |
                                              mxfp8_word4_nan_bits(w.z) | mxfp8_word4_nan_bits(w.w);
                    s = (nan_bits != 0u) ? __uint_as_float(0x7FC00000u) : s;
                    acc[r] = fmaf(s, nemochonk_ue8m0_to_f32(sv[r]), acc[r]);
                }
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint4 w = wv[r];
                    float s = bf16_word2_dot_f32(w.x, x0.x, x0.y);
                    s += bf16_word2_dot_f32(w.y, x0.z, x0.w);
                    s += bf16_word2_dot_f32(w.z, x1.x, x1.y);
                    s += bf16_word2_dot_f32(w.w, x1.z, x1.w);
                    acc[r] += s;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float part = warp_sum(acc[r]);
            out[r] = (q == 0) ? part : out[r] + part;
        }
    }
}

// One 32-lane workgroup = one wave = 4 rows of one projection. No LDS and no barrier.
template <bool NT>
__global__ __launch_bounds__(32)
void fp8_linear_multi_m1_kernel(
    const Fp8MultiM1Args args,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int blk = blockIdx.x;
    int i = 0;
    while (i + 1 < args.count && blk >= args.p[i + 1].block0) ++i;
    const Fp8MultiM1Proj d = args.p[i];
    const int row0 = (blk - d.block0) * kFp8MultiM1Rows;
    if (row0 >= d.N) return;

    float out[kFp8MultiM1Rows];
    const int parts = (d.flags & kFp8MultiSplitK) != 0u ? 4 : 1;
    if ((d.flags & kFp8MultiIsFp8) != 0u) {
        fp8_multi_m1_dot_rows<NT, true>(d, row0, parts, out);
    } else {
        fp8_multi_m1_dot_rows<NT, false>(d, row0, parts, out);
    }

    // warp_sum leaves the total in every lane, so lane r stores row r.
    const int r = threadIdx.x;
    if (r < kFp8MultiM1Rows && row0 + r < d.N) {
        float v = out[0];
#pragma unroll
        for (int j = 1; j < kFp8MultiM1Rows; ++j) v = (r == j) ? out[j] : v;
        if ((d.flags & kFp8MultiRelu2) != 0u) v = nemochonk_clamped_relu2(v, args.clamp_scale);
        as_global_ptr(d.y)[row0 + r] = v;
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
    bool add_to_y,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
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
    bool add_to_y,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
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
void bf16_gemv_pair_splitk_kernel(
    const uint16_t* __restrict__ W0_bf16, int N0, float* __restrict__ y0_f32,
    const uint16_t* __restrict__ W1_bf16, int N1, float* __restrict__ y1_f32,
    const float* __restrict__ x_f32,
    int K,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int g_row = blockIdx.x;
    if (g_row >= N0 + N1) return;
    const bool is_w1 = (g_row >= N0);
    const int row    = is_w1 ? (g_row - N0) : g_row;
    const int N_cur  = is_w1 ? N1 : N0;
    const uint16_t* W_cur = is_w1 ? W1_bf16 : W0_bf16;
    float* y_cur          = is_w1 ? y1_f32  : y0_f32;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n8   = K >> 3;
    const uint4* w_row8 = reinterpret_cast<const uint4*>(W_cur + size_t(row) * size_t(K));

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int g8 = tid; g8 < n8; g8 += 128) {
        const uint4 w_vec = ld_weight<NT>(w_row8 + g8);
        if constexpr (M_BATCH == 1) {
            acc[0] += bf16_8_dot_f32(w_vec, x_f32 + (g8 << 3));
        } else {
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
    }

    __shared__ float s_part[M_BATCH][4];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = warp_sum(acc[m]);
        if (lane == 0) s_part[m][warp] = acc[m];
    }
    __syncthreads();
    if (tid < M_BATCH) {
        const float tot = s_part[tid][0] + s_part[tid][1] + s_part[tid][2] + s_part[tid][3];
        y_cur[size_t(tid) * size_t(N_cur) + size_t(row)] = tot;
    }
}

template <bool NT, int M_BATCH>
__global__ __launch_bounds__(128)
void bf16_gemm_small_m_splitk_kernel(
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

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int g8 = tid; g8 < n8; g8 += 128) {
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

    __shared__ float s_part[M_BATCH][4];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = warp_sum(acc[m]);
        if (lane == 0) s_part[m][warp] = acc[m];
    }
    __syncthreads();
    if (tid < M_BATCH) {
        const float tot = s_part[tid][0] + s_part[tid][1] + s_part[tid][2] + s_part[tid][3];
        if (add_to_y) y_f32[size_t(tid) * size_t(N) + size_t(row)] += tot;
        else          y_f32[size_t(tid) * size_t(N) + size_t(row)] = tot;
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
    bool add_to_y,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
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
    int K,
    bool mask_reserved_992_995)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    float val = -3.402823466e+38f;
    if (row < N && !(mask_reserved_992_995 && N > 995 && row >= 992 && row <= 995)) {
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

template <bool NT>
__device__ __forceinline__ void mxfp4_group32_w4a8_accum_skip(
    const uint4* w_q_group,
    const uint8_t* w_s_group,
    const int8_t* iq_g,
    float act_scale,
    float act_zero_thresh,
    float& acc)
{
    if (act_scale <= act_zero_thresh) {
        return;
    }
    const int4 ax0 = *reinterpret_cast<const int4*>(iq_g);
    const int4 ax1 = *reinterpret_cast<const int4*>(iq_g + 16);
    const uint32_t nz0 = static_cast<uint32_t>(ax0.x | ax0.y);
    const uint32_t nz1 = static_cast<uint32_t>(ax0.z | ax0.w);
    const uint32_t nz2 = static_cast<uint32_t>(ax1.x | ax1.y);
    const uint32_t nz3 = static_cast<uint32_t>(ax1.z | ax1.w);
    if ((nz0 | nz1 | nz2 | nz3) == 0u) {
        return;
    }

    const uint8_t s_byte = ld_weight<NT>(w_s_group);
    const float w_scale = nemochonk_ue8m0_to_f32(s_byte) * 0.5f;

    int isum = 0;
    if (nz0 && nz1 && nz2 && nz3) {
        const uint4 w_packed = ld_weight<NT>(w_q_group);
        isum = mxfp4_octo_dp4a(w_packed.x, ax0.x, ax0.y, isum);
        isum = mxfp4_octo_dp4a(w_packed.y, ax0.z, ax0.w, isum);
        isum = mxfp4_octo_dp4a(w_packed.z, ax1.x, ax1.y, isum);
        isum = mxfp4_octo_dp4a(w_packed.w, ax1.z, ax1.w, isum);
    } else {
        const uint32_t* w_words = reinterpret_cast<const uint32_t*>(w_q_group);
        if (nz0) isum = mxfp4_octo_dp4a(ld_weight<NT>(w_words + 0), ax0.x, ax0.y, isum);
        if (nz1) isum = mxfp4_octo_dp4a(ld_weight<NT>(w_words + 1), ax0.z, ax0.w, isum);
        if (nz2) isum = mxfp4_octo_dp4a(ld_weight<NT>(w_words + 2), ax1.x, ax1.y, isum);
        if (nz3) isum = mxfp4_octo_dp4a(ld_weight<NT>(w_words + 3), ax1.z, ax1.w, isum);
    }
    acc = fmaf(static_cast<float>(isum), w_scale * act_scale, acc);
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
        if constexpr (M_BATCH == 1) {
            mxfp4_group32_w4a8_accum_skip<NT>(
                w_q_row + g, w_s_row + g, x_q + (g << 5), x_s[g], 0.0f, acc[0]);
        } else {
            const uint4 w_packed = ld_weight<NT>(w_q_row + g);
            const uint8_t s_byte = ld_weight<NT>(w_s_row + g);
            const float w_scale = nemochonk_ue8m0_to_f32(s_byte) * 0.5f;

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
                const float xs = x_s[size_t(m) * size_t(ng) + size_t(g)];
                if (xs <= 0.0f) continue;
                const int8_t* xqm = x_q + size_t(m) * size_t(K) + size_t(g << 5);
                const int4 ax0 = *reinterpret_cast<const int4*>(xqm);
                const int4 ax1 = *reinterpret_cast<const int4*>(xqm + 16);
                if ((ax0.x | ax0.y | ax0.z | ax0.w | ax1.x | ax1.y | ax1.z | ax1.w) == 0) {
                    continue;
                }
                int isum = 0;
                isum = __dp4a(w4_0, ax0.x, isum);
                isum = __dp4a(w4_1, ax0.y, isum);
                isum = __dp4a(w4_2, ax0.z, isum);
                isum = __dp4a(w4_3, ax0.w, isum);
                isum = __dp4a(w4_4, ax1.x, isum);
                isum = __dp4a(w4_5, ax1.y, isum);
                isum = __dp4a(w4_6, ax1.z, isum);
                isum = __dp4a(w4_7, ax1.w, isum);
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

template <bool NT>
__device__ __forceinline__ void mxfp4_group32_lut_w4a8_accum_skip(
    const uint4* w_q_group,
    const uint8_t* w_s_group,
    const int8_t* iq_g,
    float act_scale,
    float act_zero_thresh,
    const __half2* s_lut,
    float& acc)
{
    if (act_scale <= act_zero_thresh) {
        return;
    }
    const int4 ax0 = *reinterpret_cast<const int4*>(iq_g);
    const int4 ax1 = *reinterpret_cast<const int4*>(iq_g + 16);
    const uint32_t nz0 = static_cast<uint32_t>(ax0.x | ax0.y);
    const uint32_t nz1 = static_cast<uint32_t>(ax0.z | ax0.w);
    const uint32_t nz2 = static_cast<uint32_t>(ax1.x | ax1.y);
    const uint32_t nz3 = static_cast<uint32_t>(ax1.z | ax1.w);
    if ((nz0 | nz1 | nz2 | nz3) == 0u) {
        return;
    }

    const uint8_t s_byte = ld_weight<NT>(w_s_group);
    const float w_scale = nemochonk_ue8m0_to_f32(s_byte);

    float fsum = 0.0f;
    if (nz0 && nz1 && nz2 && nz3) {
        const uint4 w_packed = ld_weight<NT>(w_q_group);
        fsum += mxfp4_octo_lut_dot_i8(w_packed.x, ax0.x, ax0.y, s_lut);
        fsum += mxfp4_octo_lut_dot_i8(w_packed.y, ax0.z, ax0.w, s_lut);
        fsum += mxfp4_octo_lut_dot_i8(w_packed.z, ax1.x, ax1.y, s_lut);
        fsum += mxfp4_octo_lut_dot_i8(w_packed.w, ax1.z, ax1.w, s_lut);
    } else {
        const uint32_t* w_words = reinterpret_cast<const uint32_t*>(w_q_group);
        if (nz0) fsum += mxfp4_octo_lut_dot_i8(ld_weight<NT>(w_words + 0), ax0.x, ax0.y, s_lut);
        if (nz1) fsum += mxfp4_octo_lut_dot_i8(ld_weight<NT>(w_words + 1), ax0.z, ax0.w, s_lut);
        if (nz2) fsum += mxfp4_octo_lut_dot_i8(ld_weight<NT>(w_words + 2), ax1.x, ax1.y, s_lut);
        if (nz3) fsum += mxfp4_octo_lut_dot_i8(ld_weight<NT>(w_words + 3), ax1.z, ax1.w, s_lut);
    }
    acc = fmaf(fsum, w_scale * act_scale, acc);
}

// ============================================================================
// Fused MoE M=1 Kernels (HIP/CUDA-Graph Capturable, 256-entry FP16x2 LDS LUT)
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

    __shared__ __half2 s_lut[256];
    init_mxfp4_e2m1_lut(s_lut);
    __syncthreads();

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
        const float fsum = mxfp4_group32_lut_i8(w_packed, x_q + (g << 5), s_lut);
        const float w_scale = nemochonk_ue8m0_to_f32(s_byte);
        acc = fmaf(fsum, w_scale * x_s[g], acc);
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
    bool add_to_y,
    float act_zero_thresh)
{
    __shared__ __half2 s_lut[256];
    init_mxfp4_e2m1_lut(s_lut);
    __syncthreads();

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
            mxfp4_group32_lut_w4a8_accum_skip<NT>(
                w2_q_row + g, w2_s_row + g, iq_k + (g << 5), is_k[g], act_zero_thresh, s_lut, k_acc);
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
// MoE M > 1 Grouped Direct Kernels (256-entry LDS LUT + EXPDEC LDS Staging)
// ============================================================================

constexpr size_t EXPDEC_LDS_STAGE_BYTES = 28672; // 28 KiB + 1 KiB LUT = 29 KiB <= 32 KiB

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

    __shared__ __half2 s_lut[256];
    __shared__ alignas(16) uint8_t s_act_buf[EXPDEC_LDS_STAGE_BYTES];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 4 + warp;
    const bool row_valid = (n < FF);

    init_mxfp4_e2m1_lut(s_lut);
    __syncthreads();

    const int ng = L >> 5;
    const uint4* w1_q_row = row_valid
        ? reinterpret_cast<const uint4*>(desc.w1_q + size_t(n) * size_t(L >> 1))
        : nullptr;
    const uint8_t* w1_s_row = row_valid ? (desc.w1_s + size_t(n) * size_t(ng)) : nullptr;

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

        const size_t q_bytes = size_t(cnt) * size_t(L);
        const size_t s_bytes = size_t(cnt) * size_t(ng) * sizeof(float);
        const size_t f_bytes = size_t(cnt) * size_t(L) * sizeof(float);
        const bool stage_in_lds = USE_W4A8
            ? (q_bytes + s_bytes <= EXPDEC_LDS_STAGE_BYTES)
            : (f_bytes <= EXPDEC_LDS_STAGE_BYTES);

        int8_t* s_xq = reinterpret_cast<int8_t*>(s_act_buf);
        float* s_xs = reinterpret_cast<float*>(s_act_buf + q_bytes);
        float* s_xf = reinterpret_cast<float*>(s_act_buf);

        if (stage_in_lds) {
            if constexpr (USE_W4A8) {
                const int l16 = L >> 4;
                const int tot_q16 = cnt * l16;
                int4* dst_q16 = reinterpret_cast<int4*>(s_xq);
                for (int idx = tid; idx < tot_q16; idx += 128) {
                    const int t = idx / l16;
                    const int k16 = idx - t * l16;
                    const int tok = tok_ids[t];
                    dst_q16[idx] = reinterpret_cast<const int4*>(x_q + size_t(tok) * size_t(L))[k16];
                }
                const int tot_s = cnt * ng;
                for (int idx = tid; idx < tot_s; idx += 128) {
                    const int t = idx / ng;
                    const int g = idx - t * ng;
                    const int tok = tok_ids[t];
                    s_xs[idx] = x_s[size_t(tok) * size_t(ng) + size_t(g)];
                }
            } else {
                const int l4 = L >> 2;
                const int tot_f4 = cnt * l4;
                float4* dst_f4 = reinterpret_cast<float4*>(s_xf);
                for (int idx = tid; idx < tot_f4; idx += 128) {
                    const int t = idx / l4;
                    const int k4 = idx - t * l4;
                    const int tok = tok_ids[t];
                    dst_f4[idx] = reinterpret_cast<const float4*>(x_f32 + size_t(tok) * size_t(L))[k4];
                }
            }
            __syncthreads();
        }

        if (row_valid) {
            for (int g = lane; g < ng; g += 32) {
                const uint4 w_packed = w1_q_row[g];
                const float w_scale = nemochonk_ue8m0_to_f32(w1_s_row[g]);
                const uint32_t w_words[4] = {w_packed.x, w_packed.y, w_packed.z, w_packed.w};

                float g_acc[TILE_T];
#pragma unroll
                for (int t = 0; t < TILE_T; ++t) g_acc[t] = 0.0f;

#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t ww = w_words[s];
                    const float2 w01 = __half22float2(s_lut[ww & 0xFFu]);
                    const float2 w23 = __half22float2(s_lut[(ww >> 8) & 0xFFu]);
                    const float2 w45 = __half22float2(s_lut[(ww >> 16) & 0xFFu]);
                    const float2 w67 = __half22float2(s_lut[ww >> 24]);

                    for (int t = 0; t < cnt; ++t) {
                        if constexpr (USE_W4A8) {
                            const int8_t* xqm = stage_in_lds
                                ? (s_xq + size_t(t) * size_t(L) + size_t(g << 5) + size_t(s << 3))
                                : (x_q + size_t(tok_ids[t]) * size_t(L) + size_t(g << 5) + size_t(s << 3));
                            const int2 q01 = *reinterpret_cast<const int2*>(xqm);
                            g_acc[t] += mxfp4_octo_w8_dot_i8(w01, w23, w45, w67, q01.x, q01.y);
                        } else {
                            const float4* x4 = reinterpret_cast<const float4*>(
                                stage_in_lds
                                    ? (s_xf + size_t(t) * size_t(L) + size_t(g << 5) + size_t(s << 3))
                                    : (x_f32 + size_t(tok_ids[t]) * size_t(L) + size_t(g << 5) + size_t(s << 3)));
                            g_acc[t] += mxfp4_octo_w8_dot_f32(w01, w23, w45, w67, x4[0], x4[1]);
                        }
                    }
                }

                for (int t = 0; t < cnt; ++t) {
                    if constexpr (USE_W4A8) {
                        const float xs = stage_in_lds
                            ? s_xs[size_t(t) * size_t(ng) + size_t(g)]
                            : x_s[size_t(tok_ids[t]) * size_t(ng) + size_t(g)];
                        acc[t] = fmaf(g_acc[t], w_scale * xs, acc[t]);
                    } else {
                        acc[t] = fmaf(g_acc[t], w_scale, acc[t]);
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

        if (stage_in_lds && (t0 + TILE_T < desc.tok_count)) {
            __syncthreads();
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
    int max_tok_for_direct,
    float act_zero_thresh)
{
    const int e = blockIdx.y;
    if (e >= num_experts) return;
    const Mxfp4MoeExpertDesc desc = d_experts[e];
    if (desc.tok_count <= 0) return;
    if (max_tok_for_direct > 0 && desc.tok_count >= max_tok_for_direct) return;

    __shared__ __half2 s_lut[256];
    __shared__ alignas(16) uint8_t s_act_buf[EXPDEC_LDS_STAGE_BYTES];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 4 + warp;
    const bool row_valid = (d < L);

    init_mxfp4_e2m1_lut(s_lut);
    __syncthreads();

    const int ng = FF >> 5;
    const uint4* w2_q_row = row_valid
        ? reinterpret_cast<const uint4*>(desc.w2_q + size_t(d) * size_t(FF >> 1))
        : nullptr;
    const uint8_t* w2_s_row = row_valid ? (desc.w2_s + size_t(d) * size_t(ng)) : nullptr;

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

        const size_t q_bytes = size_t(cnt) * size_t(FF);
        const size_t s_bytes = size_t(cnt) * size_t(ng) * sizeof(float);
        const size_t f_bytes = size_t(cnt) * size_t(FF) * sizeof(float);
        const bool stage_in_lds = USE_W4A8
            ? (q_bytes + s_bytes <= EXPDEC_LDS_STAGE_BYTES)
            : (f_bytes <= EXPDEC_LDS_STAGE_BYTES);

        int8_t* s_iq = reinterpret_cast<int8_t*>(s_act_buf);
        float* s_is = reinterpret_cast<float*>(s_act_buf + q_bytes);
        float* s_if = reinterpret_cast<float*>(s_act_buf);

        if (stage_in_lds) {
            const size_t base_slot = size_t(desc.tok_start + t0);
            if constexpr (USE_W4A8) {
                const int tot_q16 = cnt * (FF >> 4);
                const int4* src_q16 = reinterpret_cast<const int4*>(inter_q + base_slot * size_t(FF));
                int4* dst_q16 = reinterpret_cast<int4*>(s_iq);
                for (int idx = tid; idx < tot_q16; idx += 128) {
                    dst_q16[idx] = src_q16[idx];
                }
                const int tot_s = cnt * ng;
                const float* src_s = inter_s + base_slot * size_t(ng);
                for (int idx = tid; idx < tot_s; idx += 128) {
                    s_is[idx] = src_s[idx];
                }
            } else {
                const int tot_f4 = cnt * (FF >> 2);
                const float4* src_f4 = reinterpret_cast<const float4*>(inter_f32 + base_slot * size_t(FF));
                float4* dst_f4 = reinterpret_cast<float4*>(s_if);
                for (int idx = tid; idx < tot_f4; idx += 128) {
                    dst_f4[idx] = src_f4[idx];
                }
            }
            __syncthreads();
        }

        if (row_valid) {
            for (int g = lane; g < ng; g += 32) {
                if constexpr (USE_W4A8) {
                    uint32_t tok_mask_s[4] = {0u, 0u, 0u, 0u};
                    uint32_t active_tok_mask = 0u;
                    float is_vals[TILE_T];
                    for (int t = 0; t < cnt; ++t) {
                        const size_t slot = size_t(desc.tok_start + t0 + t);
                        const float is_t = stage_in_lds
                            ? s_is[size_t(t) * size_t(ng) + size_t(g)]
                            : inter_s[slot * size_t(ng) + size_t(g)];
                        is_vals[t] = is_t;
                        if (is_t <= act_zero_thresh) {
                            continue;
                        }
                        const int8_t* iqm = stage_in_lds
                            ? (s_iq + size_t(t) * size_t(FF) + size_t(g << 5))
                            : (inter_q + slot * size_t(FF) + size_t(g << 5));
                        const int4 ax0 = *reinterpret_cast<const int4*>(iqm);
                        const int4 ax1 = *reinterpret_cast<const int4*>(iqm + 16);
                        const uint32_t tbit = 1u << t;
                        if (ax0.x | ax0.y) tok_mask_s[0] |= tbit;
                        if (ax0.z | ax0.w) tok_mask_s[1] |= tbit;
                        if (ax1.x | ax1.y) tok_mask_s[2] |= tbit;
                        if (ax1.z | ax1.w) tok_mask_s[3] |= tbit;
                        if ((ax0.x | ax0.y | ax0.z | ax0.w | ax1.x | ax1.y | ax1.z | ax1.w) != 0) {
                            active_tok_mask |= tbit;
                        }
                    }
                    if (active_tok_mask == 0u) {
                        continue;
                    }

                    const float w_scale = nemochonk_ue8m0_to_f32(w2_s_row[g]);
                    uint32_t w_words[4] = {0u, 0u, 0u, 0u};
                    if (tok_mask_s[0] && tok_mask_s[1] && tok_mask_s[2] && tok_mask_s[3]) {
                        const uint4 w_packed = w2_q_row[g];
                        w_words[0] = w_packed.x; w_words[1] = w_packed.y;
                        w_words[2] = w_packed.z; w_words[3] = w_packed.w;
                    } else {
                        const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(w2_q_row + g);
                        if (tok_mask_s[0]) w_words[0] = w_ptr[0];
                        if (tok_mask_s[1]) w_words[1] = w_ptr[1];
                        if (tok_mask_s[2]) w_words[2] = w_ptr[2];
                        if (tok_mask_s[3]) w_words[3] = w_ptr[3];
                    }

                    float g_acc[TILE_T];
#pragma unroll
                    for (int t = 0; t < TILE_T; ++t) g_acc[t] = 0.0f;

#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t smask = tok_mask_s[s];
                        if (smask == 0u) continue;
                        const uint32_t ww = w_words[s];
                        const float2 w01 = __half22float2(s_lut[ww & 0xFFu]);
                        const float2 w23 = __half22float2(s_lut[(ww >> 8) & 0xFFu]);
                        const float2 w45 = __half22float2(s_lut[(ww >> 16) & 0xFFu]);
                        const float2 w67 = __half22float2(s_lut[ww >> 24]);

                        for (int t = 0; t < cnt; ++t) {
                            if ((smask & (1u << t)) == 0u) continue;
                            const int8_t* iqm = stage_in_lds
                                ? (s_iq + size_t(t) * size_t(FF) + size_t(g << 5) + size_t(s << 3))
                                : (inter_q + size_t(desc.tok_start + t0 + t) * size_t(FF) + size_t(g << 5) + size_t(s << 3));
                            const int2 q01 = *reinterpret_cast<const int2*>(iqm);
                            g_acc[t] += mxfp4_octo_w8_dot_i8(w01, w23, w45, w67, q01.x, q01.y);
                        }
                    }

                    for (int t = 0; t < cnt; ++t) {
                        if ((active_tok_mask & (1u << t)) == 0u) continue;
                        acc[t] = fmaf(g_acc[t], w_scale * is_vals[t], acc[t]);
                    }
                } else {
                    uint32_t tok_mask_s[4] = {0u, 0u, 0u, 0u};
                    uint32_t active_tok_mask = 0u;
                    for (int t = 0; t < cnt; ++t) {
                        const float4* x4 = reinterpret_cast<const float4*>(
                            stage_in_lds
                                ? (s_if + size_t(t) * size_t(FF) + size_t(g << 5))
                                : (inter_f32 + size_t(desc.tok_start + t0 + t) * size_t(FF) + size_t(g << 5)));
                        const uint32_t tbit = 1u << t;
                        auto slice_nz = [&](int s) -> bool {
                            const float4 a = x4[2 * s + 0];
                            const float4 b = x4[2 * s + 1];
                            return (fabsf(a.x) > act_zero_thresh || fabsf(a.y) > act_zero_thresh ||
                                    fabsf(a.z) > act_zero_thresh || fabsf(a.w) > act_zero_thresh ||
                                    fabsf(b.x) > act_zero_thresh || fabsf(b.y) > act_zero_thresh ||
                                    fabsf(b.z) > act_zero_thresh || fabsf(b.w) > act_zero_thresh);
                        };
                        if (slice_nz(0)) { tok_mask_s[0] |= tbit; active_tok_mask |= tbit; }
                        if (slice_nz(1)) { tok_mask_s[1] |= tbit; active_tok_mask |= tbit; }
                        if (slice_nz(2)) { tok_mask_s[2] |= tbit; active_tok_mask |= tbit; }
                        if (slice_nz(3)) { tok_mask_s[3] |= tbit; active_tok_mask |= tbit; }
                    }
                    if (active_tok_mask == 0u) {
                        continue;
                    }

                    const float w_scale = nemochonk_ue8m0_to_f32(w2_s_row[g]);
                    uint32_t w_words[4] = {0u, 0u, 0u, 0u};
                    if (tok_mask_s[0] && tok_mask_s[1] && tok_mask_s[2] && tok_mask_s[3]) {
                        const uint4 w_packed = w2_q_row[g];
                        w_words[0] = w_packed.x; w_words[1] = w_packed.y;
                        w_words[2] = w_packed.z; w_words[3] = w_packed.w;
                    } else {
                        const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(w2_q_row + g);
                        if (tok_mask_s[0]) w_words[0] = w_ptr[0];
                        if (tok_mask_s[1]) w_words[1] = w_ptr[1];
                        if (tok_mask_s[2]) w_words[2] = w_ptr[2];
                        if (tok_mask_s[3]) w_words[3] = w_ptr[3];
                    }

                    float g_acc[TILE_T];
#pragma unroll
                    for (int t = 0; t < TILE_T; ++t) g_acc[t] = 0.0f;

#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t smask = tok_mask_s[s];
                        if (smask == 0u) continue;
                        const uint32_t ww = w_words[s];
                        const float2 w01 = __half22float2(s_lut[ww & 0xFFu]);
                        const float2 w23 = __half22float2(s_lut[(ww >> 8) & 0xFFu]);
                        const float2 w45 = __half22float2(s_lut[(ww >> 16) & 0xFFu]);
                        const float2 w67 = __half22float2(s_lut[ww >> 24]);

                        for (int t = 0; t < cnt; ++t) {
                            if ((smask & (1u << t)) == 0u) continue;
                            const float4* x4 = reinterpret_cast<const float4*>(
                                stage_in_lds
                                    ? (s_if + size_t(t) * size_t(FF) + size_t(g << 5) + size_t(s << 3))
                                    : (inter_f32 + size_t(desc.tok_start + t0 + t) * size_t(FF) + size_t(g << 5) + size_t(s << 3)));
                            g_acc[t] += mxfp4_octo_w8_dot_f32(w01, w23, w45, w67, x4[0], x4[1]);
                        }
                    }

                    for (int t = 0; t < cnt; ++t) {
                        if ((active_tok_mask & (1u << t)) == 0u) continue;
                        acc[t] = fmaf(g_acc[t], w_scale, acc[t]);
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

        if (stage_in_lds && (t0 + TILE_T < desc.tok_count)) {
            __syncthreads();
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
    if (N <= 512 && K >= 1024) {
        switch (M) {
            case 2: bf16_gemm_small_m_splitk_kernel<NT, 2><<<N, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
            case 3: bf16_gemm_small_m_splitk_kernel<NT, 3><<<N, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
            case 4: bf16_gemm_small_m_splitk_kernel<NT, 4><<<N, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
            case 5: bf16_gemm_small_m_splitk_kernel<NT, 5><<<N, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
            case 6: bf16_gemm_small_m_splitk_kernel<NT, 6><<<N, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
            case 7: bf16_gemm_small_m_splitk_kernel<NT, 7><<<N, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
            case 8: bf16_gemm_small_m_splitk_kernel<NT, 8><<<N, 128, 0, stream>>>(W_bf16, x_f32, y_f32, N, K, add_to_y); break;
            default: break;
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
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

void launch_f32_to_f16(
    const float* src,
    half* dst,
    size_t num_elems,
    cudaStream_t stream)
{
    if (num_elems == 0) return;
    if ((num_elems & 3ULL) == 0 &&
        (reinterpret_cast<uintptr_t>(src) & 15ULL) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0) {
        const size_t n4 = num_elems >> 2;
        f32_to_f16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(src),
            reinterpret_cast<uint2*>(dst),
            n4);
    } else {
        f32_to_f16_kernel<<<int((num_elems + 255) / 256), 256, 0, stream>>>(
            src, dst, num_elems);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void nemochonk_wht128_in_f32_to_f16_kernel(
    const float* __restrict__ x_f32,
    const half* __restrict__ suh,
    half* __restrict__ x_rot,
    int M,
    int K)
{
    const int k_blocks = K >> 7;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_g >= M * k_blocks) return;

    const int m = warp_g / k_blocks;
    const int kb = warp_g - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const float4 xf = __ldg(reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K + col));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);

    float v0 = xf.x * __low2float(s0);
    float v1 = xf.y * __high2float(s0);
    float v2 = xf.z * __low2float(s1);
    float v3 = xf.w * __high2float(s1);
    hf::wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot + static_cast<size_t>(m) * K + col) = out_v;
}

// W37-1 (Fusion B): Shared bit-exact helpers matching nemochonk_wht128_in_f32_to_f16_kernel
// + exl3_mr_wht_quant_row_i8_impl (gemm_trellis_prefill.cu:5831-5847).
__device__ __forceinline__ uint2 nemochonk_wht128_chunk_to_h2_u2(
    const float* __restrict__ x_row,
    const half* __restrict__ suh,
    int col,
    int lane)
{
    const float4 xf = __ldg(reinterpret_cast<const float4*>(x_row + col));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);

    float v0 = xf.x * __low2float(s0);
    float v1 = xf.y * __high2float(s0);
    float v2 = xf.z * __low2float(s1);
    float v3 = xf.w * __high2float(s1);
    hf::wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    return out_v;
}

__device__ __forceinline__ float nemochonk_wht_i8_max_h2(float mx, uint32_t h2u) {
    const float2 f = __half22float2(*reinterpret_cast<const half2*>(&h2u));
    return fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
}

__device__ __forceinline__ uint32_t nemochonk_wht_i8_quant_pack4(
    uint32_t h2_0, uint32_t h2_1, float inv_s, int32_t& lsum)
{
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h2_0));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h2_1));
    const int32_t q0 = max(-127, min(127, __float2int_rn(f0.x * inv_s)));
    const int32_t q1 = max(-127, min(127, __float2int_rn(f0.y * inv_s)));
    const int32_t q2 = max(-127, min(127, __float2int_rn(f1.x * inv_s)));
    const int32_t q3 = max(-127, min(127, __float2int_rn(f1.y * inv_s)));
    lsum += (q0 + q1 + q2 + q3);
    return (static_cast<uint32_t>(q0) & 0xFFu) |
           ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

__device__ __forceinline__ void nemochonk_wht_i8_reduce_write_meta(
    float local_max,
    int m,
    float* __restrict__ s_x_out,
    float* s_red,
    float& s_inv_scale)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    local_max = warp_max(local_max);
    if (lane == 0) s_red[warp] = local_max;
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
        s_x_out[m] = mx * (1.0f / 127.0f);
        s_inv_scale = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    }
    __syncthreads();
}

__device__ __forceinline__ void nemochonk_wht_i8_reduce_write_sum(
    int32_t local_sum,
    int m,
    int32_t* __restrict__ row_sum_xq,
    int32_t* s_ired)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }
    if (lane == 0) s_ired[warp] = local_sum;
    __syncthreads();
    if (tid == 0) {
        int32_t sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_ired[w];
        row_sum_xq[m] = sum;
    }
}

// Register-resident single-read fused WHT-128 + suh + FP16-round + INT8 quant kernel for K <= 4096.
// Zero extra LDS (only 68 B reduction scalars); covers K=768 (1), 1536 (2), 3072 (3), 4096 (4).
template <int MAX_ITERS>
__global__ __launch_bounds__(256)
void nemochonk_wht128_in_f32_to_i8_reg_kernel(
    const float* __restrict__ x_f32,
    const half* __restrict__ suh,
    int8_t* __restrict__ x_q_i8,
    float* __restrict__ s_x_out,
    int32_t* __restrict__ row_sum_xq,
    int M,
    int K)
{
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int k_blocks = K >> 7;
    const float* x_row = x_f32 + static_cast<size_t>(m) * K;
    int8_t* q_row = x_q_i8 + static_cast<size_t>(m) * K;

    __shared__ float s_red[8];
    __shared__ int32_t s_ired[8];
    __shared__ float s_inv_scale;

    uint2 h_reg[MAX_ITERS];
    float local_max = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int kb = wave + it * 8;
        if (kb < k_blocks) {
            const int col = (kb << 7) + (lane << 2);
            const uint2 o = nemochonk_wht128_chunk_to_h2_u2(x_row, suh, col, lane);
            h_reg[it] = o;
            local_max = nemochonk_wht_i8_max_h2(local_max, o.x);
            local_max = nemochonk_wht_i8_max_h2(local_max, o.y);
        }
    }

    nemochonk_wht_i8_reduce_write_meta(local_max, m, s_x_out, s_red, s_inv_scale);
    const float inv_s = s_inv_scale;

    int32_t local_sum = 0;
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int kb = wave + it * 8;
        if (kb < k_blocks) {
            const int col = (kb << 7) + (lane << 2);
            const uint32_t packed = nemochonk_wht_i8_quant_pack4(h_reg[it].x, h_reg[it].y, inv_s, local_sum);
            *reinterpret_cast<uint32_t*>(q_row + col) = packed;
        }
    }
    nemochonk_wht_i8_reduce_write_sum(local_sum, m, row_sum_xq, s_ired);
}

// LDS-staged single-read fused WHT-128 + suh + FP16-round + INT8 quant kernel for 4096 < K <= 16384
// (e.g. dense_w2 K=12288 -> 24 KiB dynamic SOA LDS, 0-way bank conflicts, zero second HBM read).
__global__ __launch_bounds__(256)
void nemochonk_wht128_in_f32_to_i8_lds_kernel(
    const float* __restrict__ x_f32,
    const half* __restrict__ suh,
    int8_t* __restrict__ x_q_i8,
    float* __restrict__ s_x_out,
    int32_t* __restrict__ row_sum_xq,
    int M,
    int K)
{
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int k_blocks = K >> 7;
    const int n_slots = K >> 2;
    const float* x_row = x_f32 + static_cast<size_t>(m) * K;
    int8_t* q_row = x_q_i8 + static_cast<size_t>(m) * K;

    extern __shared__ uint32_t s_rot[];
    uint32_t* s_h0 = s_rot;
    uint32_t* s_h1 = s_rot + n_slots;
    __shared__ float s_red[8];
    __shared__ int32_t s_ired[8];
    __shared__ float s_inv_scale;

    float local_max = 0.0f;
    for (int kb = wave; kb < k_blocks; kb += 8) {
        const int col = (kb << 7) + (lane << 2);
        const int slot = (kb << 5) + lane;
        const uint2 o = nemochonk_wht128_chunk_to_h2_u2(x_row, suh, col, lane);
        s_h0[slot] = o.x;
        s_h1[slot] = o.y;
        local_max = nemochonk_wht_i8_max_h2(local_max, o.x);
        local_max = nemochonk_wht_i8_max_h2(local_max, o.y);
    }

    nemochonk_wht_i8_reduce_write_meta(local_max, m, s_x_out, s_red, s_inv_scale);
    const float inv_s = s_inv_scale;

    int32_t local_sum = 0;
    for (int kb = wave; kb < k_blocks; kb += 8) {
        const int col = (kb << 7) + (lane << 2);
        const int slot = (kb << 5) + lane;
        const uint32_t packed = nemochonk_wht_i8_quant_pack4(s_h0[slot], s_h1[slot], inv_s, local_sum);
        *reinterpret_cast<uint32_t*>(q_row + col) = packed;
    }
    nemochonk_wht_i8_reduce_write_sum(local_sum, m, row_sum_xq, s_ired);
}

// Generic 2-pass fallback for K > 16384 (still zero FP16 x_rot materialization).
__global__ __launch_bounds__(256)
void nemochonk_wht128_in_f32_to_i8_kernel(
    const float* __restrict__ x_f32,
    const half* __restrict__ suh,
    int8_t* __restrict__ x_q_i8,
    float* __restrict__ s_x_out,
    int32_t* __restrict__ row_sum_xq,
    int M,
    int K)
{
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int k_blocks = K >> 7;
    const float* x_row = x_f32 + static_cast<size_t>(m) * K;
    int8_t* q_row = x_q_i8 + static_cast<size_t>(m) * K;

    __shared__ float s_red[8];
    __shared__ int32_t s_ired[8];
    __shared__ float s_inv_scale;

    float local_max = 0.0f;
    for (int kb = wave; kb < k_blocks; kb += 8) {
        const int col = (kb << 7) + (lane << 2);
        const uint2 o = nemochonk_wht128_chunk_to_h2_u2(x_row, suh, col, lane);
        local_max = nemochonk_wht_i8_max_h2(local_max, o.x);
        local_max = nemochonk_wht_i8_max_h2(local_max, o.y);
    }

    nemochonk_wht_i8_reduce_write_meta(local_max, m, s_x_out, s_red, s_inv_scale);
    const float inv_s = s_inv_scale;

    int32_t local_sum = 0;
    for (int kb = wave; kb < k_blocks; kb += 8) {
        const int col = (kb << 7) + (lane << 2);
        const uint2 o = nemochonk_wht128_chunk_to_h2_u2(x_row, suh, col, lane);
        const uint32_t packed = nemochonk_wht_i8_quant_pack4(o.x, o.y, inv_s, local_sum);
        *reinterpret_cast<uint32_t*>(q_row + col) = packed;
    }
    nemochonk_wht_i8_reduce_write_sum(local_sum, m, row_sum_xq, s_ired);
}

bool launch_nemochonk_wht128_in_f32_to_i8(
    const float* x_f32,
    const half* suh,
    int8_t* x_q_i8,
    float* s_x_out,
    int32_t* row_sum_xq,
    int M,
    int K,
    cudaStream_t stream)
{
    if (M <= 0 || K <= 0 || (K & 127) != 0 ||
        x_f32 == nullptr || suh == nullptr ||
        x_q_i8 == nullptr || s_x_out == nullptr || row_sum_xq == nullptr ||
        (reinterpret_cast<uintptr_t>(x_f32) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(suh) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_q_i8) & 3u) != 0u) {
        return false;
    }
    const unsigned int grid = static_cast<unsigned int>(M);
    if (K <= 1024) {
        nemochonk_wht128_in_f32_to_i8_reg_kernel<1><<<grid, 256, 0, stream>>>(
            x_f32, suh, x_q_i8, s_x_out, row_sum_xq, M, K);
    } else if (K <= 2048) {
        nemochonk_wht128_in_f32_to_i8_reg_kernel<2><<<grid, 256, 0, stream>>>(
            x_f32, suh, x_q_i8, s_x_out, row_sum_xq, M, K);
    } else if (K <= 3072) {
        nemochonk_wht128_in_f32_to_i8_reg_kernel<3><<<grid, 256, 0, stream>>>(
            x_f32, suh, x_q_i8, s_x_out, row_sum_xq, M, K);
    } else if (K <= 4096) {
        nemochonk_wht128_in_f32_to_i8_reg_kernel<4><<<grid, 256, 0, stream>>>(
            x_f32, suh, x_q_i8, s_x_out, row_sum_xq, M, K);
    } else if (K <= 16384) {
        const size_t smem_bytes = static_cast<size_t>(K >> 1) * sizeof(uint32_t);
        nemochonk_wht128_in_f32_to_i8_lds_kernel<<<grid, 256, smem_bytes, stream>>>(
            x_f32, suh, x_q_i8, s_x_out, row_sum_xq, M, K);
    } else {
        nemochonk_wht128_in_f32_to_i8_kernel<<<grid, 256, 0, stream>>>(
            x_f32, suh, x_q_i8, s_x_out, row_sum_xq, M, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

__global__ __launch_bounds__(256)
void nemochonk_clamped_relu2_wht128_in_f32_to_f16_kernel(
    const float* __restrict__ inter_f32,
    const half* __restrict__ suh,
    half* __restrict__ a1_rot,
    int M,
    int K,
    float clamp_scale)
{
    const int k_blocks = K >> 7;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_g >= M * k_blocks) return;

    const int m = warp_g / k_blocks;
    const int kb = warp_g - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const float4 xf = __ldg(reinterpret_cast<const float4*>(inter_f32 + static_cast<size_t>(m) * K + col));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);

    float v0 = nemochonk_clamped_relu2(xf.x, clamp_scale) * __low2float(s0);
    float v1 = nemochonk_clamped_relu2(xf.y, clamp_scale) * __high2float(s0);
    float v2 = nemochonk_clamped_relu2(xf.z, clamp_scale) * __low2float(s1);
    float v3 = nemochonk_clamped_relu2(xf.w, clamp_scale) * __high2float(s1);
    hf::wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(m) * K + col) = out_v;
}

__global__ __launch_bounds__(256)
void nemochonk_clamped_relu2_wht128_in_f16_inplace_kernel(
    half* __restrict__ a1_io,
    const half* __restrict__ suh,
    int M,
    int K,
    float clamp_scale)
{
    const int k_blocks = K >> 7;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_g >= M * k_blocks) return;

    const int m = warp_g / k_blocks;
    const int kb = warp_g - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);
    const size_t off = static_cast<size_t>(m) * K + col;

    const uint2 xv = *reinterpret_cast<const uint2*>(a1_io + off);
    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);

    float v0 = nemochonk_clamped_relu2(x0.x, clamp_scale) * __low2float(s0);
    float v1 = nemochonk_clamped_relu2(x0.y, clamp_scale) * __high2float(s0);
    float v2 = nemochonk_clamped_relu2(x1.x, clamp_scale) * __low2float(s1);
    float v3 = nemochonk_clamped_relu2(x1.y, clamp_scale) * __high2float(s1);
    hf::wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(a1_io + off) = out_v;
}

// Upper bound for launch_exl3_matrix_linear prefill scratch while an async copy targets the top of the
// shared scratch buffer. Applies to scratch pointers inside [begin, end) on this thread.
static thread_local uintptr_t t_exl3_scratch_begin = 0;
static thread_local uintptr_t t_exl3_scratch_end = 0;

void set_exl3_linear_scratch_limit(const void* begin, const void* end) noexcept {
    t_exl3_scratch_begin = reinterpret_cast<uintptr_t>(begin);
    t_exl3_scratch_end = reinterpret_cast<uintptr_t>(end);
}

void launch_exl3_matrix_linear(
    const hf::Exl3Linear& w,
    const float* x_f32,
    float* y_f32,
    int M,
    bool add_to_y,
    void* d_scratch,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop)
{
    if (M <= 0 || w.in_features <= 0 || w.out_features <= 0) return;
    if (d_scratch == nullptr) {
        throw std::invalid_argument("launch_exl3_matrix_linear: d_scratch must not be null");
    }
    if ((w.in_features & 127) != 0 || (w.out_features & 127) != 0) {
        throw std::invalid_argument("launch_exl3_matrix_linear: EXL3 in_features and out_features must be multiples of 128");
    }

    auto align256 = [](size_t n) noexcept -> size_t {
        return (n + 255ULL) & ~255ULL;
    };

    uint8_t* base = static_cast<uint8_t*>(d_scratch);
    const size_t x_elems = static_cast<size_t>(M) * static_cast<size_t>(w.in_features);
    const size_t y_elems = static_cast<size_t>(M) * static_cast<size_t>(w.out_features);
    float* y_target = y_f32;
    float* y_tmp = nullptr;
    size_t y_off = 0ULL;
    if (add_to_y) {
        y_tmp = reinterpret_cast<float*>(base);
        y_off = align256(y_elems * sizeof(float));
        y_target = y_tmp;
    }

    if (M <= 8) {
        size_t off = align256(x_elems * sizeof(half));
        if (add_to_y) {
            y_tmp = reinterpret_cast<float*>(base + off);
            off += align256(y_elems * sizeof(float));
            y_target = y_tmp;
        }
        void* scratch_rest = static_cast<void*>(base + off);
        // 1-kernel zero-atomic fused LDS-WHT-in + EXL3 GEMV + WHT-out when eligible (fallback to split-K!)
        hf::launch_exl3_linear_f32(x_f32, scratch_rest, w, y_target, nullptr, M, stream, nt_override, d_early_stop);
    } else {
        const uintptr_t sc_base = reinterpret_cast<uintptr_t>(base);
        const bool limited = sc_base >= t_exl3_scratch_begin && sc_base < t_exl3_scratch_end;
        const size_t avail_after_y = limited
            ? ((t_exl3_scratch_end - sc_base > y_off) ? (t_exl3_scratch_end - sc_base - y_off) : 0ULL)
            : ((64ULL << 20) > y_off ? ((64ULL << 20) - y_off) : 0ULL);

        // Explicit scratch limits select the separate prefill GEMM arithmetic.
        // Keep it, residual adds and early-stop contracts on their original path.
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (exl3_dot2_m16::mcap12_band(M) && w137c::enabled()) {
            const bool residual_fused = hf::nemochonk::w139a::enabled();
            if (limited) {
                w137c::record_fallback(w137c::b4_exl3_single_m12_fallback_reasons.limited);
            } else if (add_to_y && !residual_fused) {
                w137c::record_fallback(w137c::b4_exl3_single_m12_fallback_reasons.add_to_y);
            } else if ((d_early_stop != nullptr) && !residual_fused) {
                w137c::record_fallback(w137c::b4_exl3_single_m12_fallback_reasons.d_early_stop);
            } else {
                // Wave-139-A (gate OFF = bit-identical): allow d_early_stop / add_to_y
                // through the 1-launch fused split-K path when residual_fused is on.
                // add_to_y uses the existing tmp+y_tmp post-add pattern (no kernel ABI change).
                float* out = add_to_y ? y_tmp : y_f32;
                void* sc = add_to_y ? static_cast<void*>(base + y_off) : base;
                // avail_after_y is already "bytes after y_off" (y_tmp reservation).
                const size_t sc_bytes = avail_after_y;
                if (w137c::try_single_m12(x_f32, sc, std::min<size_t>(sc_bytes, 32ULL << 20),
                                          w, out, M, stream, nt_override, d_early_stop)) {
                    if (add_to_y) {
                        const int blocks = static_cast<int>((y_elems + 255ULL) / 256ULL);
                        add_f32_inplace_kernel<<<blocks, 256, 0, stream>>>(y_f32, y_tmp, y_elems);
                        HF_CUDA_CHECK(cudaPeekAtLastError());
                    }
                    return;
                }
                // try_single_m12 recorded its own reason+total on failure.
            }
        }
#endif

        // W37-1 (Fusion B): Direct WHT-128 + suh + FP16-round + INT8 quant -> BM=256 IU8 WMMA.
        // Skips BOTH nemochonk_wht128_in_f32_to_f16_kernel AND exl3_mr_wht_quant_i8_only_kernel!
        const bool i8_aligned =
            ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w.suh) & 7u) == 0u) &&
            ((sc_base & 15u) == 0u) &&
            (add_to_y || ((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u));
        bool ran_fused_i8 = false;
        if (M >= 256 && i8_aligned &&
            hf::exl3_mr_wht_i8_prefill_eligible(w, M, avail_after_y)) {
            uint8_t* i8_base = base + y_off;
            const size_t xq_bytes = align256(x_elems * sizeof(int8_t));
            const size_t sx_bytes = align256(static_cast<size_t>(M) * sizeof(float));
            int8_t* x_q_i8 = reinterpret_cast<int8_t*>(i8_base);
            float* s_x = reinterpret_cast<float*>(i8_base + xq_bytes);
            int32_t* row_sum_xq = reinterpret_cast<int32_t*>(i8_base + xq_bytes + sx_bytes);
            if (launch_nemochonk_wht128_in_f32_to_i8(
                    x_f32, w.suh, x_q_i8, s_x, row_sum_xq, M, w.in_features, stream) &&
                hf::launch_exl3_linear_prefill_budget_prequant_i8(
                    x_q_i8, s_x, row_sum_xq, w, y_target, nullptr, M, stream, 0)) {
                ran_fused_i8 = true;
            }
        }

        if (!ran_fused_i8) {
            size_t off = align256(x_elems * sizeof(half));
            if (add_to_y) {
                y_tmp = reinterpret_cast<float*>(base + off);
                off += align256(y_elems * sizeof(float));
                y_target = y_tmp;
            }
            void* scratch_rest = static_cast<void*>(base + off);
            if (limited && off > t_exl3_scratch_end - sc_base) {
                throw std::runtime_error("launch_exl3_matrix_linear: scratch would overlap the staged KV prefetch");
            }
            // Fused F32 -> suh*x -> WHT128 -> FP16 (eliminates separate f32_to_f16 + wht128_in!)
            half* x_rot = reinterpret_cast<half*>(base);
            const int in_warps = M * (w.in_features >> 7);
            nemochonk_wht128_in_f32_to_f16_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
                x_f32, w.suh, x_rot, M, w.in_features);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            if (limited) {
                // 0 means "no limit" to the callee.
                const size_t rest_bytes = std::max<size_t>(t_exl3_scratch_end - sc_base - off, 1ULL);
                hf::launch_exl3_linear_prefill_budget(
                    x_rot, scratch_rest, rest_bytes, w, y_target, nullptr, M, stream,
                    /*input_prerotated=*/true, /*y_row_stride=*/0);
            } else {
                hf::launch_exl3_linear_prerotated(x_rot, scratch_rest, w, y_target, nullptr, M, stream, nt_override);
            }
        }
    }

    if (add_to_y) {
        const int blocks = static_cast<int>((y_elems + 255ULL) / 256ULL);
        add_f32_inplace_kernel<<<blocks, 256, 0, stream>>>(y_f32, y_tmp, y_elems);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

void launch_exl3_matrix_linear_multi(
    const hf::Exl3Linear* const* weights,
    float* const* y_f32,
    int count,
    const float* x_f32,
    int M,
    void* d_scratch,
    cudaStream_t stream,
    int nt_override,
    const int* y_row_stride,
    const int32_t* d_early_stop)
{
    if (M <= 0 || count <= 0 || !weights || !y_f32) return;
    if (d_scratch == nullptr) {
        throw std::invalid_argument("launch_exl3_matrix_linear_multi: d_scratch must not be null");
    }
    if (count == 1 && (!y_row_stride || y_row_stride[0] <= 0 || y_row_stride[0] == weights[0]->out_features)) {
        launch_exl3_matrix_linear(*weights[0], x_f32, y_f32[0], M, false, d_scratch, stream, nt_override, d_early_stop);
        return;
    }
    if (count > 4) {
        for (int i = 0; i < count; ++i) {
            launch_exl3_matrix_linear(*weights[i], x_f32, y_f32[i], M, false, d_scratch, stream, nt_override, d_early_stop);
        }
        return;
    }
    hf::Exl3MultiProj6 spec{};
    spec.count = count;
    for (int i = 0; i < count; ++i) {
        spec.w[i] = weights[i];
        spec.y_f32[i] = y_f32[i];
        spec.y_f16[i] = nullptr;
        spec.y_row_stride[i] = y_row_stride ? y_row_stride[i] : 0;
    }
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    // Wave-140-D Pillar 2 (NEFON_B4_EXL3_FUSED_EXPAND_MULTI, default 0 = bit-identical):
    // a mixed-(bits, K) bundle at M in [9, 12] spends WHT-in + split-K + reduce on every
    // singleton of the legacy partition.  Collapse routes those singletons through the
    // ordered 1-launch kernel (legacy decode split rule, 0-ULP) and relaunches the uniform
    // sub-bundles with identical arguments.  Any ineligible member => untouched legacy.
    if (hf::nemochonk::w140d::enabled() && hf::nemochonk::w137c::enabled() &&
        hf::nemochonk::w140d::try_multi_mixed_collapse(x_f32, d_scratch, spec, M, stream, nt_override, d_early_stop)) {
        return;
    }
#endif
    hf::launch_exl3_multi_linear_f32(x_f32, d_scratch, spec, M, stream, nt_override, d_early_stop);
}

void launch_exl3_ffn_clamped_relu2(
    const hf::Exl3Linear& w1,
    const hf::Exl3Linear& w2,
    const float* x_f32,
    float* y_f32,
    int M,
    float clamp_scale,
    void* d_scratch,
    cudaStream_t stream,
    int nt_override,
    float* d_inter_f32,
    size_t scratch_budget_bytes,
    const int32_t* d_early_stop)
{
    if (M <= 0 || w1.in_features <= 0 || w1.out_features <= 0 || w2.out_features <= 0) return;
    if (d_scratch == nullptr) {
        throw std::invalid_argument("launch_exl3_ffn_clamped_relu2: d_scratch must not be null");
    }
    const int ffn_decode_max_m =
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        hf::nemochonk::w111::b4_exl3_splitk_max_m(16, hf::nemochonk::w111::b4_m16_splitk_enabled());
#else
        8;
#endif
    auto ffn_k_fits_16k = [](int K_dim, int rows) noexcept -> bool {
        if (rows <= 8) return true;
        if (K_dim <= 0 || (K_dim & 127) != 0) return false;
        const int kb = K_dim >> 7;
        const int cap = std::min(kb, 32);
        for (int d = 1; d <= cap; ++d) {
            if ((kb % d) == 0 && static_cast<size_t>(rows) * static_cast<size_t>((kb / d) << 7) * sizeof(half) <= 16384ULL) {
                return true;
            }
        }
        return false;
    };
    if (M <= ffn_decode_max_m && ffn_k_fits_16k(w1.in_features, M) && ffn_k_fits_16k(w2.in_features, M)) {
        hf::launch_exl3_ffn_clamped_relu2_f32(
            x_f32, d_scratch, w1, w2, clamp_scale, y_f32, M, stream, nt_override, d_early_stop);
        return;
    }
    auto align256 = [](size_t n) noexcept -> size_t {
        return (n + 255ULL) & ~255ULL;
    };
    static const bool use_fused_ffn_prefill = []() {
        const char* s = hf::env::get("NEFON_EXL3_FFN_FUSED_PREFILL");
        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    static const int cublas_mode = []() {
        const char* s = std::getenv("HF_EXL3_CUBLAS");
        return s ? std::atoi(s) : 0;
    }();
    if (use_fused_ffn_prefill && cublas_mode == 0 &&
        (w1.in_features & 127) == 0 && (w1.out_features & 127) == 0 &&
        w2.in_features == w1.out_features && (w2.out_features & 127) == 0 &&
        w1.suh != nullptr && w1.svh != nullptr && w2.suh != nullptr && w2.svh != nullptr) {
        uint8_t* base = static_cast<uint8_t*>(d_scratch);
        half* a1_rot = reinterpret_cast<half*>(base);
        const size_t a1_off = align256(static_cast<size_t>(M) * static_cast<size_t>(w1.out_features) * sizeof(half));
        half* x_rot = reinterpret_cast<half*>(base + a1_off);
        const size_t x_off = align256(static_cast<size_t>(M) * static_cast<size_t>(w1.in_features) * sizeof(half));
        const size_t kScratchBudget = std::min<size_t>(64ULL << 20, scratch_budget_bytes);
        if (a1_off + x_off <= kScratchBudget) {
            void* w1_scratch = static_cast<void*>(base + a1_off + x_off);
            const size_t w1_scratch_bytes = kScratchBudget - (a1_off + x_off);
            const int in_warps = M * (w1.in_features >> 7);
            nemochonk_wht128_in_f32_to_f16_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
                x_f32, w1.suh, x_rot, M, w1.in_features);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            if (hf::launch_exl3_linear_clamped_relu2_wht128_f16(
                    x_rot, w1_scratch, w1_scratch_bytes, w1, w2.suh, clamp_scale, a1_rot, M, stream)) {
                void* w2_scratch = static_cast<void*>(base + a1_off);
                hf::launch_exl3_linear_prefill_budget(
                    a1_rot, w2_scratch, std::max<size_t>(scratch_budget_bytes - a1_off, 1ULL), w2, y_f32, nullptr,
                    M, stream, /*input_prerotated=*/true, /*y_row_stride=*/0);
                return;
            }
        }
    }
    if (use_fused_ffn_prefill && cublas_mode > 0 && M >= 128 &&
        clamp_scale > 0.0f && clamp_scale <= 255.0f &&
        (w1.in_features & 127) == 0 && (w1.out_features & 127) == 0 &&
        w2.in_features == w1.out_features && (w2.out_features & 127) == 0 &&
        w1.suh != nullptr && w1.svh != nullptr && w2.suh != nullptr && w2.svh != nullptr) {
        // FP16 intermediate clamped-ReLU2 + rocBLAS/cuBLAS path (avoids FP32 d_inter_f32 materialization!).
        uint8_t* base = static_cast<uint8_t*>(d_scratch);
        half* a1_rot = reinterpret_cast<half*>(base);
        const size_t a1_off = align256(static_cast<size_t>(M) * static_cast<size_t>(w1.out_features) * sizeof(half));
        half* x_rot = reinterpret_cast<half*>(base + a1_off);
        const size_t x_off = align256(static_cast<size_t>(M) * static_cast<size_t>(w1.in_features) * sizeof(half));
        const size_t kCublasScratchBudget = scratch_budget_bytes;
        if (a1_off + x_off + 4096ULL < kCublasScratchBudget) {
            void* w1_scratch = static_cast<void*>(base + a1_off + x_off);
            const size_t w1_scratch_bytes = kCublasScratchBudget - (a1_off + x_off);
            const int in_warps = M * (w1.in_features >> 7);
            nemochonk_wht128_in_f32_to_f16_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
                x_f32, w1.suh, x_rot, M, w1.in_features);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            bool w1_done = false;
            if (hf::launch_exl3_linear_prefill_cublas_budget(
                    x_rot, w1_scratch, w1_scratch_bytes, w1, nullptr, a1_rot, M, stream, 0, 128)) {
                const int mid_warps = M * (w1.out_features >> 7);
                nemochonk_clamped_relu2_wht128_in_f16_inplace_kernel<<<(mid_warps + 7) / 8, 256, 0, stream>>>(
                    a1_rot, w2.suh, M, w1.out_features, clamp_scale);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                w1_done = true;
            } else if (cublas_mode == 6 &&
                       hf::launch_exl3_linear_clamped_relu2_wht128_f16(
                           x_rot, w1_scratch, w1_scratch_bytes, w1, w2.suh, clamp_scale, a1_rot, M, stream)) {
                // W17-2: Mode-6 fallback when w1 does not fit single-chunk + 4 MiB hlt_ws (e.g. dense_w1 @ M=2048):
                // stay on 1-pass fused ReLU2+WHT128 BM=256 instead of spilling to FP32 d_inter_f32!
                w1_done = true;
            }
            if (w1_done) {
                void* w2_scratch = static_cast<void*>(base + a1_off);
                const size_t w2_scratch_bytes = kCublasScratchBudget - a1_off;
                if (!hf::launch_exl3_linear_prefill_cublas_budget(
                        a1_rot, w2_scratch, w2_scratch_bytes, w2, y_f32, nullptr, M, stream, 0, 128)) {
                    hf::launch_exl3_linear_prerotated(a1_rot, w2_scratch, w2, y_f32, nullptr, M, stream, nt_override);
                }
                return;
            }
        }
    }
    if (d_inter_f32 == nullptr) {
        throw std::invalid_argument("launch_exl3_ffn_clamped_relu2: d_inter_f32 required for M > 8");
    }
    launch_exl3_matrix_linear(w1, x_f32, d_inter_f32, M, false, d_scratch, stream, nt_override);
    uint8_t* base = static_cast<uint8_t*>(d_scratch);
    half* a1_rot = reinterpret_cast<half*>(base);
    const size_t a1_off = align256(static_cast<size_t>(M) * static_cast<size_t>(w1.out_features) * sizeof(half));
    void* rest = static_cast<void*>(base + a1_off);
    const int in_warps = M * (w1.out_features >> 7);
    nemochonk_clamped_relu2_wht128_in_f32_to_f16_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
        d_inter_f32, w2.suh, a1_rot, M, w1.out_features, clamp_scale);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    if (a1_off > scratch_budget_bytes) {
        throw std::runtime_error("launch_exl3_ffn_clamped_relu2: a1_rot exceeds scratch_budget_bytes");
    }
    hf::launch_exl3_linear_prefill_budget(
        a1_rot, rest, std::max<size_t>(scratch_budget_bytes - a1_off, 1ULL), w2, y_f32, nullptr,
        M, stream, /*input_prerotated=*/true, /*y_row_stride=*/0);
}

void launch_exl3_matrix_argmax(
    const hf::Exl3Linear& w,
    const float* x_f32,
    float* d_argmax_scratch,
    int32_t* d_out_argmax,
    void* d_scratch,
    cudaStream_t stream,
    int nt_override,
    int banned_tok,
    bool mask_reserved_992_995,
    int banned_tok2)
{
    if (w.in_features <= 0 || w.out_features <= 0) return;
    if (d_scratch == nullptr || d_argmax_scratch == nullptr || d_out_argmax == nullptr) {
        throw std::invalid_argument("launch_exl3_matrix_argmax: null scratch/output pointer");
    }
    hf::launch_exl3_linear_argmax_f32(
        x_f32, d_scratch, w, d_argmax_scratch, d_out_argmax, stream, nt_override, banned_tok,
        mask_reserved_992_995, banned_tok2);
}

void launch_exl3_matrix_argmax_prob(
    const hf::Exl3Linear& w,
    const float* x_f32,
    float* d_argmax_scratch,
    int32_t* d_out_argmax,
    float* d_out_prob,
    void* d_scratch,
    cudaStream_t stream,
    const int32_t* d_block_ids,
    int num_blocks,
    int nt_override,
    const int32_t* d_early_stop,
    bool mask_reserved_992_995)
{
    if (w.in_features <= 0 || w.out_features <= 0) return;
    if (d_scratch == nullptr || d_argmax_scratch == nullptr || d_out_argmax == nullptr) {
        throw std::invalid_argument("launch_exl3_matrix_argmax_prob: null scratch/output pointer");
    }
    hf::launch_exl3_linear_argmax_prob_f32(
        x_f32, d_scratch, w, d_argmax_scratch, d_out_argmax, d_out_prob, stream,
        d_block_ids, num_blocks, nt_override, d_early_stop, mask_reserved_992_995);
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
    int nt_override,
    const int32_t* d_early_stop)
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
                    W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y, d_early_stop);
            } else {
                mxfp8_gemv_m1_splitk_kernel<false><<<N, 128, 0, stream>>>(
                    W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y, d_early_stop);
            }
        } else {
            const int blocks = (N + 3) / 4;
            if (use_nt) {
                mxfp8_gemv_m1_kernel<true><<<blocks, 128, 0, stream>>>(
                    W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y, d_early_stop);
            } else {
                mxfp8_gemv_m1_kernel<false><<<blocks, 128, 0, stream>>>(
                    W_fp8, W_ue8m0, x_f32, y_f32, N, K, add_to_y, d_early_stop);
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

// Direct f32 x bf16 -> f32 skinny-N kernels (N <= 128, any M > 0).
// Eliminates f32_to_bf16 casts and skinny cublasGemmEx calls (e.g. GDP decay/beta N=24,72 & idx_weights N=4).
// 100% CUDA + ROCm/HIP portable; coalesced 128-B uint4 weight loads + shared-X tiling!
template <bool NT, int BM>
__global__ __launch_bounds__(128)
void bf16_linear_direct_n8_kernel(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int M,
    int N,
    int K,
    bool add_to_y)
{
    // 1 warp (32 lanes) per row, 4 warps = up to 4 rows/iter; lane loads 8 BF16s (uint4) = 256 BF16s/warp/step!
    constexpr int BK = 256;
    const int m0 = blockIdx.x * BM;
    const int m_cnt = min(BM, M - m0);
    if (m_cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) float s_x[BM][BK];

    const int k_tiles = (K + BK - 1) / BK;
    // Max 2 iterations cover N <= 8; loop handles up to N <= 128 safely if ever invoked directly.
    for (int n0 = 0; n0 < N; n0 += 4) {
        const int n = n0 + warp;
        const bool n_valid = (n < N);
        const uint16_t* w_row = n_valid ? (W_bf16 + size_t(n) * size_t(K)) : nullptr;

        float acc[BM];
#pragma unroll
        for (int mb = 0; mb < BM; ++mb) acc[mb] = 0.0f;

        for (int kt = 0; kt < k_tiles; ++kt) {
            const int k0 = kt * BK;
            const int k_rem = min(BK, K - k0);
            const int tot_f4 = (m_cnt * BK) >> 2;
            for (int i4 = tid; i4 < tot_f4; i4 += 128) {
                const int mb = i4 / (BK >> 2);
                const int col = (i4 - mb * (BK >> 2)) << 2;
                float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (col + 3 < k_rem) {
                    xv = *reinterpret_cast<const float4*>(x_f32 + size_t(m0 + mb) * size_t(K) + size_t(k0 + col));
                } else if (col < k_rem) {
                    const float* xp = x_f32 + size_t(m0 + mb) * size_t(K) + size_t(k0 + col);
                    xv.x = xp[0];
                    if (col + 1 < k_rem) xv.y = xp[1];
                    if (col + 2 < k_rem) xv.z = xp[2];
                }
                *reinterpret_cast<float4*>(&s_x[mb][col]) = xv;
            }
            __syncthreads();

            const int k_off = lane << 3;
            if (n_valid && k_off < k_rem) {
                uint4 w_vec = make_uint4(0u, 0u, 0u, 0u);
                if (k_off + 7 < k_rem) {
                    w_vec = ld_weight<NT>(reinterpret_cast<const uint4*>(w_row + k0 + k_off));
                } else {
                    uint16_t tmp[8] = {};
                    for (int t = 0; t < k_rem - k_off; ++t) tmp[t] = w_row[k0 + k_off + t];
                    w_vec.x = uint32_t(tmp[0]) | (uint32_t(tmp[1]) << 16);
                    w_vec.y = uint32_t(tmp[2]) | (uint32_t(tmp[3]) << 16);
                    w_vec.z = uint32_t(tmp[4]) | (uint32_t(tmp[5]) << 16);
                    w_vec.w = uint32_t(tmp[6]) | (uint32_t(tmp[7]) << 16);
                }
                const float w0 = __uint_as_float(w_vec.x << 16);
                const float w1 = __uint_as_float(w_vec.x & 0xFFFF0000u);
                const float w2 = __uint_as_float(w_vec.y << 16);
                const float w3 = __uint_as_float(w_vec.y & 0xFFFF0000u);
                const float w4 = __uint_as_float(w_vec.z << 16);
                const float w5 = __uint_as_float(w_vec.z & 0xFFFF0000u);
                const float w6 = __uint_as_float(w_vec.w << 16);
                const float w7 = __uint_as_float(w_vec.w & 0xFFFF0000u);
#pragma unroll
                for (int mb = 0; mb < BM; ++mb) {
                    if (mb < m_cnt) {
                        const float4 xa = *reinterpret_cast<const float4*>(&s_x[mb][k_off]);
                        const float4 xb = *reinterpret_cast<const float4*>(&s_x[mb][k_off + 4]);
                        float s = fmaf(w0, xa.x, w1 * xa.y);
                        s = fmaf(w2, xa.z, s);
                        s = fmaf(w3, xa.w, s);
                        s = fmaf(w4, xb.x, s);
                        s = fmaf(w5, xb.y, s);
                        s = fmaf(w6, xb.z, s);
                        s = fmaf(w7, xb.w, s);
                        acc[mb] += s;
                    }
                }
            }
            __syncthreads();
        }

        if (n_valid) {
#pragma unroll
            for (int mb = 0; mb < BM; ++mb) {
                float v = warp_sum(acc[mb]);
                if (lane == 0 && mb < m_cnt) {
                    float* dst = y_f32 + size_t(m0 + mb) * size_t(N) + size_t(n);
                    if (add_to_y) *dst += v;
                    else *dst = v;
                }
            }
        }
    }
}

template <bool NT, int BM, int MAX_NIT>
__global__ __launch_bounds__(256)
void bf16_linear_direct_small_n_pair_kernel(
    const uint16_t* __restrict__ W0_bf16, int N0, float* __restrict__ y0_f32,
    const uint16_t* __restrict__ W1_bf16, int N1, float* __restrict__ y1_f32,
    const float* __restrict__ x_f32,
    int M,
    int K,
    bool add_to_y)
{
    // 8 threads per row (each loads uint4 = 8 BF16s -> 64 BF16s = 128 B exact cache line per row!).
    // 256 threads = 32 rows per iteration; reads X[BM, 64] ONCE for ALL N0 + N1 <= 128 rows!
    constexpr int BK = 64;
    const int m0 = blockIdx.x * BM;
    const int m_cnt = min(BM, M - m0);
    if (m_cnt <= 0) return;

    const int N_tot = N0 + N1;
    const int tid = threadIdx.x;
    const int row_loc = tid >> 3;   // 0..31
    const int k_lane  = tid & 7;    // 0..7
    const int k_off   = k_lane << 3;

    __shared__ alignas(16) float s_x[BM][BK];

    float acc[MAX_NIT][BM];
#pragma unroll
    for (int ni = 0; ni < MAX_NIT; ++ni) {
#pragma unroll
        for (int mb = 0; mb < BM; ++mb) acc[ni][mb] = 0.0f;
    }

    const int k_tiles = (K + BK - 1) / BK;
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt * BK;
        const int k_rem = min(BK, K - k0);
        // Load s_x[m_cnt][BK] cooperatively as float4
        const int tot_f4 = m_cnt * (BK >> 2);
        for (int i4 = tid; i4 < tot_f4; i4 += 256) {
            const int mb = i4 / (BK >> 2);
            const int col = (i4 - mb * (BK >> 2)) << 2;
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (col + 3 < k_rem) {
                xv = *reinterpret_cast<const float4*>(x_f32 + size_t(m0 + mb) * size_t(K) + size_t(k0 + col));
            } else if (col < k_rem) {
                const float* xp = x_f32 + size_t(m0 + mb) * size_t(K) + size_t(k0 + col);
                xv.x = xp[0];
                if (col + 1 < k_rem) xv.y = xp[1];
                if (col + 2 < k_rem) xv.z = xp[2];
            }
            *reinterpret_cast<float4*>(&s_x[mb][col]) = xv;
        }
        __syncthreads();

        if (k_off < k_rem) {
#pragma unroll
            for (int ni = 0; ni < MAX_NIT; ++ni) {
                const int g_row = ni * 32 + row_loc;
                if (g_row < N_tot) {
                    const bool is_w1 = (g_row >= N0);
                    const int row = is_w1 ? (g_row - N0) : g_row;
                    const uint16_t* w_row = (is_w1 ? W1_bf16 : W0_bf16) + size_t(row) * size_t(K) + size_t(k0 + k_off);
                    uint4 w_vec;
                    if (k_off + 7 < k_rem) {
                        w_vec = ld_weight<NT>(reinterpret_cast<const uint4*>(w_row));
                    } else {
                        uint16_t tmp[8] = {};
                        for (int t = 0; t < k_rem - k_off; ++t) tmp[t] = w_row[t];
                        w_vec.x = uint32_t(tmp[0]) | (uint32_t(tmp[1]) << 16);
                        w_vec.y = uint32_t(tmp[2]) | (uint32_t(tmp[3]) << 16);
                        w_vec.z = uint32_t(tmp[4]) | (uint32_t(tmp[5]) << 16);
                        w_vec.w = uint32_t(tmp[6]) | (uint32_t(tmp[7]) << 16);
                    }
                    const float w0 = __uint_as_float(w_vec.x << 16);
                    const float w1 = __uint_as_float(w_vec.x & 0xFFFF0000u);
                    const float w2 = __uint_as_float(w_vec.y << 16);
                    const float w3 = __uint_as_float(w_vec.y & 0xFFFF0000u);
                    const float w4 = __uint_as_float(w_vec.z << 16);
                    const float w5 = __uint_as_float(w_vec.z & 0xFFFF0000u);
                    const float w6 = __uint_as_float(w_vec.w << 16);
                    const float w7 = __uint_as_float(w_vec.w & 0xFFFF0000u);
#pragma unroll
                    for (int mb = 0; mb < BM; ++mb) {
                        if (mb < m_cnt) {
                            const float4 xa = *reinterpret_cast<const float4*>(&s_x[mb][k_off]);
                            const float4 xb = *reinterpret_cast<const float4*>(&s_x[mb][k_off + 4]);
                            float s = fmaf(w0, xa.x, w1 * xa.y);
                            s = fmaf(w2, xa.z, s);
                            s = fmaf(w3, xa.w, s);
                            s = fmaf(w4, xb.x, s);
                            s = fmaf(w5, xb.y, s);
                            s = fmaf(w6, xb.z, s);
                            s = fmaf(w7, xb.w, s);
                            acc[ni][mb] += s;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < MAX_NIT; ++ni) {
        const int g_row = ni * 32 + row_loc;
        const bool is_w1 = (g_row >= N0);
        const int row = is_w1 ? (g_row - N0) : g_row;
        const int N_cur = is_w1 ? N1 : N0;
        float* y_cur = is_w1 ? y1_f32 : y0_f32;
#pragma unroll
        for (int mb = 0; mb < BM; ++mb) {
            float v = acc[ni][mb];
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            }
            if (k_lane == 0 && g_row < N_tot && mb < m_cnt) {
                float* dst = y_cur + size_t(m0 + mb) * size_t(N_cur) + size_t(row);
                if (add_to_y) *dst += v;
                else *dst = v;
            }
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11) && !defined(NEFON_HIP_WMMA_GFX12)
#define NEMO_HAS_BF16_WMMA 1
// W18-1/W18-1B: rocBLAS has no WMMA kernel for BF16 x BF16 -> FP32 on gfx1100: Type_BS_HPA ships
// only the *_fallback_gfx1100 source kernels (ISA000, scalar v_fmac_f32). The optimized Type_BB_HPA
// kernels need a BF16 output. This kernel replaces that path for prefill BF16 projections
// (gate N=352, idx_wq_b N=512, routed_up/down, etc.) and the scalar FP32 kernel for idx_wk (N=128)
// and GDP decay+beta (N=24+72).
using nemo_bf16x16_t = short __attribute__((ext_vector_type(16)));
using nemo_f32x8_t   = float __attribute__((ext_vector_type(8)));
using nemo_u32x8_t   = uint32_t __attribute__((ext_vector_type(8)));
using nemo_u32x4_t   = uint32_t __attribute__((ext_vector_type(4)));
using nemo_f32x4_t   = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ nemo_f32x8_t nemo_wmma_bf16_f32(nemo_bf16x16_t a, nemo_bf16x16_t b, nemo_f32x8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void)a; (void)b; return c;
#endif
}

// Workgroup barrier for LDS only: global inputs are read-only, so L0 needs no buffer_gl0_inv.
__device__ __forceinline__ void nemo_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Branchless bit-exact match with launch_f32_to_bf16 (nemochonk_f32_to_bf16_bits), including NaN quietening.
__device__ __forceinline__ uint32_t nemo_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t rne = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t mask = 0u - static_cast<uint32_t>((u & 0x7FFFFFFFu) > 0x7F800000u);
    return rne ^ ((rne ^ qnan) & mask);
}

// 16-byte chunk swizzle: spreads the 16 rows of one WMMA operand over the LDS banks (0-way load conflicts).
__device__ __forceinline__ int nemo_lds_swz(int row, int c8) {
    return (c8 ^ ((row >> 1) & 3)) << 3;
}

__device__ __forceinline__ nemo_bf16x16_t nemo_ld_bf16x16(const uint16_t* row_ptr, int row, int ks) {
    const nemo_u32x4_t a = *reinterpret_cast<const nemo_u32x4_t*>(row_ptr + nemo_lds_swz(row, ks * 2));
    const nemo_u32x4_t b = *reinterpret_cast<const nemo_u32x4_t*>(row_ptr + nemo_lds_swz(row, ks * 2 + 1));
    const nemo_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(nemo_bf16x16_t, v);
}

// y0[M,N0] = x @ W0^T, y1[M,N1] = x @ W1^T for arbitrary N0 >= 1, N1 >= 0, M >= 1, K % 32 == 0.
// Double-buffered LDS; WGP-mode occupancy >= 8 waves/SIMD with 0 scratch spills.
//   SPLIT_X=false, 64x128 (256t, 2x4 waves, 32x32/wave): 24 KiB LDS -> 10 waves/SIMD.
//   SPLIT_X=false, 32x64  (128t, 2x2 waves, 16x32/wave): 12 KiB LDS -> 10 waves/SIMD.
//   SPLIT_X=true,  32x64  (128t, 2x2 waves, 16x32/wave): 16 KiB LDS ->  8 waves/SIMD.
// SPLIT_X=false: x is rounded to BF16 bit-identically to launch_f32_to_bf16 (matches rocBLAS operands).
// SPLIT_X=true:  x = bf16(x) + bf16(x - bf16(x)) for ~16-17 significant bits (Inf/NaN/overflow safe).
template <bool SPLIT_X, int BM, int BN, int WM_WAVES, int WN_WAVES>
__global__ __launch_bounds__(WM_WAVES * WN_WAVES * 32)
void bf16_linear_wmma_pair_kernel(
    const uint16_t* __restrict__ W0_bf16, int N0, float* __restrict__ y0_f32,
    const uint16_t* __restrict__ W1_bf16, int N1, float* __restrict__ y1_f32,
    const float* __restrict__ x_f32,
    int M,
    int K,
    bool add_to_y)
{
    constexpr int BK = 32;
    constexpr int THREADS = WM_WAVES * WN_WAVES * 32;
    constexpr int WM = BM / WM_WAVES;
    constexpr int WN = BN / WN_WAVES;
    constexpr int TM = WM / 16;
    constexpr int TN = WN / 16;
    constexpr int NX = SPLIT_X ? 2 : 1;
    constexpr int X_ROWS_PER_PASS = THREADS / (BK / 4);
    constexpr int XJ = BM / X_ROWS_PER_PASS;
    constexpr int W_ROWS_PER_PASS = THREADS / (BK / 8);
    constexpr int WJ = BN / W_ROWS_PER_PASS;

    static_assert(BM % (WM_WAVES * 16) == 0, "BM must divide evenly across WM_WAVES x 16");
    static_assert(BN % (WN_WAVES * 16) == 0, "BN must divide evenly across WN_WAVES x 16");
    static_assert(BM % X_ROWS_PER_PASS == 0 && (X_ROWS_PER_PASS & 7) == 0, "X tile load alignment");
    static_assert(BN % W_ROWS_PER_PASS == 0 && (W_ROWS_PER_PASS & 7) == 0, "W tile load alignment");

    const int N_tot = N0 + N1;
    const int bn = blockIdx.x * BN;
    const int bm = blockIdx.y * BM;
    if (bn >= N_tot || bm >= M) return;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int warp_m = warp / WN_WAVES;
    const int warp_n = warp % WN_WAVES;

    __shared__ alignas(16) uint16_t s_x[2][NX][BM][BK];
    __shared__ alignas(16) uint16_t s_w[2][BN][BK];

    // Rows past M or N_tot alias the first row of the tile: their results are never stored.
    const int xr0 = tid >> 3;
    const int xc4 = tid & 7;
    const int x_col = nemo_lds_swz(xr0, xc4 >> 1) + ((xc4 & 1) << 2);
    const int wr0 = tid >> 2;
    const int wc8 = tid & 3;
    const int w_col = nemo_lds_swz(wr0, wc8);
    const float* xp[XJ];
    const uint16_t* wp[WJ];
#pragma unroll
    for (int j = 0; j < XJ; ++j) {
        const int m = bm + xr0 + j * X_ROWS_PER_PASS;
        xp[j] = x_f32 + size_t(m < M ? m : bm) * size_t(K) + size_t(xc4 << 2);
    }
#pragma unroll
    for (int j = 0; j < WJ; ++j) {
        const int gr = bn + wr0 + j * W_ROWS_PER_PASS;
        const int g = (gr < N_tot) ? gr : bn;
        wp[j] = ((g < N0) ? (W0_bf16 + size_t(g) * size_t(K))
                          : (W1_bf16 + size_t(g - N0) * size_t(K))) + size_t(wc8 << 3);
    }

    nemo_f32x4_t xv[XJ];
    nemo_u32x4_t wv[WJ];
    auto store_tile = [&](int buf) {
#pragma unroll
        for (int j = 0; j < XJ; ++j) {
            const uint32_t h0 = nemo_bf16_rne(xv[j].x), h1 = nemo_bf16_rne(xv[j].y);
            const uint32_t h2 = nemo_bf16_rne(xv[j].z), h3 = nemo_bf16_rne(xv[j].w);
            *reinterpret_cast<uint2*>(&s_x[buf][0][xr0 + j * X_ROWS_PER_PASS][x_col]) =
                make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
            if constexpr (SPLIT_X) {
                const float r0 = ((h0 & 0x7F80u) == 0x7F80u) ? 0.0f : (xv[j].x - __uint_as_float(h0 << 16));
                const float r1 = ((h1 & 0x7F80u) == 0x7F80u) ? 0.0f : (xv[j].y - __uint_as_float(h1 << 16));
                const float r2 = ((h2 & 0x7F80u) == 0x7F80u) ? 0.0f : (xv[j].z - __uint_as_float(h2 << 16));
                const float r3 = ((h3 & 0x7F80u) == 0x7F80u) ? 0.0f : (xv[j].w - __uint_as_float(h3 << 16));
                const uint32_t l0 = nemo_bf16_rne(r0), l1 = nemo_bf16_rne(r1);
                const uint32_t l2 = nemo_bf16_rne(r2), l3 = nemo_bf16_rne(r3);
                *reinterpret_cast<uint2*>(&s_x[buf][1][xr0 + j * X_ROWS_PER_PASS][x_col]) =
                    make_uint2(l0 | (l1 << 16), l2 | (l3 << 16));
            }
        }
#pragma unroll
        for (int j = 0; j < WJ; ++j) {
            *reinterpret_cast<nemo_u32x4_t*>(&s_w[buf][wr0 + j * W_ROWS_PER_PASS][w_col]) = wv[j];
        }
    };

    nemo_f32x8_t acc[TM][TN];
#pragma unroll
    for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            acc[mi][ni] = nemo_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    const int ar0 = warp_m * WM + l16;
    const int br0 = warp_n * WN + l16;
    auto mma_step = [&](int buf, int ks) {
#pragma unroll
        for (int xi = 0; xi < NX; ++xi) {
            nemo_bf16x16_t a[TM];
#pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                a[mi] = nemo_ld_bf16x16(&s_x[buf][xi][ar0 + mi * 16][0], l16, ks);
            }
#pragma unroll
            for (int ni = 0; ni < TN; ++ni) {
                const nemo_bf16x16_t b = nemo_ld_bf16x16(&s_w[buf][br0 + ni * 16][0], l16, ks);
#pragma unroll
                for (int mi = 0; mi < TM; ++mi) {
                    acc[mi][ni] = nemo_wmma_bf16_f32(a[mi], b, acc[mi][ni]);
                }
            }
        }
    };

    auto load_tile = [&](int k0) {
#pragma unroll
        for (int j = 0; j < XJ; ++j) {
            xv[j] = *reinterpret_cast<const nemo_f32x4_t*>(xp[j] + k0);
        }
#pragma unroll
        for (int j = 0; j < WJ; ++j) {
            wv[j] = *reinterpret_cast<const nemo_u32x4_t*>(wp[j] + k0);
        }
    };

    load_tile(0);
    store_tile(0);
    nemo_lds_barrier();
    int buf = 0;
    for (int k0 = BK; k0 < K; k0 += BK) {
        load_tile(k0);
        mma_step(buf, 0);
        store_tile(buf ^ 1);
        mma_step(buf, 1);
        nemo_lds_barrier();
        buf ^= 1;
    }
    mma_step(buf, 0);
    mma_step(buf, 1);

    const int m0_base = bm + warp_m * WM + hi;
    if (add_to_y) {
#pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            const int g = bn + br0 + ni * 16;
            if (g < N_tot) {
                const bool is_w1 = (g >= N0);
                float* y_col = is_w1 ? (y1_f32 + (g - N0)) : (y0_f32 + g);
                const size_t stride = size_t(is_w1 ? N1 : N0);
                float* dst = y_col + size_t(m0_base) * stride;
                int m = m0_base;
#pragma unroll
                for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (m < M) *dst += acc[mi][ni][i];
                        dst += 2 * stride;
                        m += 2;
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            const int g = bn + br0 + ni * 16;
            if (g < N_tot) {
                const bool is_w1 = (g >= N0);
                float* y_col = is_w1 ? (y1_f32 + (g - N0)) : (y0_f32 + g);
                const size_t stride = size_t(is_w1 ? N1 : N0);
                float* dst = y_col + size_t(m0_base) * stride;
                int m = m0_base;
#pragma unroll
                for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (m < M) *dst = acc[mi][ni][i];
                        dst += 2 * stride;
                        m += 2;
                    }
                }
            }
        }
    }
}
#endif

// Returns false when the caller must use its previous path.
// Opt-out: NEFON_BF16_WMMA_PREFILL=0 (fallback alias: NEFON_BF16_WMMA=0). Default: 1 on gfx1100.
static bool try_launch_bf16_linear_wmma(
    const uint16_t* W0_bf16, int N0, float* y0_f32,
    const uint16_t* W1_bf16, int N1, float* y1_f32,
    const float* x_f32,
    int M,
    int K,
    bool add_to_y,
    bool split_x,
    cudaStream_t stream)
{
#if defined(NEMO_HAS_BF16_WMMA)
    static const bool enabled = []() {
        const char* s = hf::env::get("NEFON_BF16_WMMA_PREFILL");
        if (!s || !s[0]) s = hf::env::get("NEFON_BF16_WMMA");
        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    if (!enabled || M <= 8 || K < 32 || (K & 31) != 0 || N0 <= 0 || N1 < 0 ||
        W0_bf16 == nullptr || y0_f32 == nullptr || x_f32 == nullptr ||
        (N1 > 0 && (W1_bf16 == nullptr || y1_f32 == nullptr)) ||
        ((reinterpret_cast<uintptr_t>(W0_bf16) | reinterpret_cast<uintptr_t>(x_f32) |
          (N1 > 0 ? reinterpret_cast<uintptr_t>(W1_bf16) : uintptr_t(0))) & 15u) != 0u) {
        return false;
    }
    static const int wgp_count = []() {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
            return prop.multiProcessorCount;
        }
        return 48;
    }();
    const int N_tot = N0 + N1;
    if (split_x) {
        dim3 grid((N_tot + 63) / 64, (M + 31) / 32);
        bf16_linear_wmma_pair_kernel<true, 32, 64, 2, 2><<<grid, 128, 0, stream>>>(
            W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, add_to_y);
    } else {
        const int ctas_large = ((N_tot + 127) / 128) * ((M + 63) / 64);
        const bool use_large = (M >= 64 && N_tot >= 128 &&
                                (ctas_large >= wgp_count * 3 ||
                                 (ctas_large >= wgp_count && (ctas_large % wgp_count) == 0)));
        if (use_large) {
            dim3 grid((N_tot + 127) / 128, (M + 63) / 64);
            bf16_linear_wmma_pair_kernel<false, 64, 128, 2, 4><<<grid, 256, 0, stream>>>(
                W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, add_to_y);
        } else {
            dim3 grid((N_tot + 63) / 64, (M + 31) / 32);
            bf16_linear_wmma_pair_kernel<false, 32, 64, 2, 2><<<grid, 128, 0, stream>>>(
                W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, add_to_y);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)W0_bf16; (void)N0; (void)y0_f32; (void)W1_bf16; (void)N1; (void)y1_f32;
    (void)x_f32; (void)M; (void)K; (void)add_to_y; (void)split_x; (void)stream;
    return false;
#endif
}

static bool nefon_bf16_direct_small_n_enabled() noexcept {
    static const bool enabled = []() {
        const char* s = hf::env::get("NEFON_BF16_DIRECT_SMALL_N");
        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    return enabled;
}

static bool nefon_bf16_pair_wmma_enabled() noexcept {
    static const bool enabled = []() {
        const char* s = hf::env::get("NEFON_BF16_PAIR_WMMA");
        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    return enabled;
}

// NEFON_BF16_WMMA_SPLIT_X: 1/0 forces the X-splitting kernel on/off for every BF16 WMMA prefill GEMM;
// unset keeps each call site's own choice.
static bool nefon_bf16_wmma_split_x(bool site_default) noexcept {
    static const int mode = []() {
        const char* s = hf::env::get("NEFON_BF16_WMMA_SPLIT_X");
        if (!s || !s[0]) return -1;
        return (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F') ? 0 : 1;
    }();
    return (mode < 0) ? site_default : (mode != 0);
}

void launch_bf16_linear_direct_small_n(
    const uint16_t* W_bf16,
    const float* x_f32,
    float* y_f32,
    int M,
    int N,
    int K,
    bool add_to_y,
    cudaStream_t stream,
    int nt_override)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 8 || N > 128 || (K & 7) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(x_f32) & 15u) != 0u)) {
        launch_bf16_linear(W_bf16, x_f32, y_f32, M, N, K, add_to_y, nullptr, nullptr, stream, nt_override);
        return;
    }
    const bool use_nt = nefon_nontemporal_weight_loads(M, nt_override);
    auto dispatch = [&]<bool NT>() {
        if (N <= 8) {
            constexpr int BM = 8;
            const int blocks = (M + BM - 1) / BM;
            bf16_linear_direct_n8_kernel<NT, BM><<<blocks, 128, 0, stream>>>(
                W_bf16, x_f32, y_f32, M, N, K, add_to_y);
        } else if (M >= 1024) {
            constexpr int BM = 8;
            const int blocks = (M + BM - 1) / BM;
            if (N <= 32)      bf16_linear_direct_small_n_pair_kernel<NT, BM, 1><<<blocks, 256, 0, stream>>>(W_bf16, N, y_f32, nullptr, 0, nullptr, x_f32, M, K, add_to_y);
            else if (N <= 64) bf16_linear_direct_small_n_pair_kernel<NT, BM, 2><<<blocks, 256, 0, stream>>>(W_bf16, N, y_f32, nullptr, 0, nullptr, x_f32, M, K, add_to_y);
            else if (N <= 96) bf16_linear_direct_small_n_pair_kernel<NT, BM, 3><<<blocks, 256, 0, stream>>>(W_bf16, N, y_f32, nullptr, 0, nullptr, x_f32, M, K, add_to_y);
            else              bf16_linear_direct_small_n_pair_kernel<NT, BM, 4><<<blocks, 256, 0, stream>>>(W_bf16, N, y_f32, nullptr, 0, nullptr, x_f32, M, K, add_to_y);
        } else {
            constexpr int BM = 4;
            const int blocks = (M + BM - 1) / BM;
            if (N <= 32)      bf16_linear_direct_small_n_pair_kernel<NT, BM, 1><<<blocks, 256, 0, stream>>>(W_bf16, N, y_f32, nullptr, 0, nullptr, x_f32, M, K, add_to_y);
            else if (N <= 64) bf16_linear_direct_small_n_pair_kernel<NT, BM, 2><<<blocks, 256, 0, stream>>>(W_bf16, N, y_f32, nullptr, 0, nullptr, x_f32, M, K, add_to_y);
            else if (N <= 96) bf16_linear_direct_small_n_pair_kernel<NT, BM, 3><<<blocks, 256, 0, stream>>>(W_bf16, N, y_f32, nullptr, 0, nullptr, x_f32, M, K, add_to_y);
            else              bf16_linear_direct_small_n_pair_kernel<NT, BM, 4><<<blocks, 256, 0, stream>>>(W_bf16, N, y_f32, nullptr, 0, nullptr, x_f32, M, K, add_to_y);
        }
    };
    if (use_nt) dispatch.template operator()<true>();
    else        dispatch.template operator()<false>();
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ---- Wave-136-C (NEFON_B4_GDP_LAUNCH_COLLAPSE): full-occupancy M=9..16 small-N BF16 pair GEMV ---------
// BIT-IDENTICAL twin of bf16_linear_direct_small_n_pair_kernel<NT, BM=4, NTILE> for the launch_bf16_linear_pair
// M>8 small-N branch (K % 64 == 0, no k_rem tail). The legacy kernel decomposes the grid over M only
// (ceil(M/4) CTAs at 256 threads: 3 CTAs at M=12 = 3.1% of 96 CUs, every CTA streaming all N0+N1 weight
// rows). Per output element y[m][g_row] its arithmetic is a pure function of (w_row[g_row], x_row[m]):
//   8 k_lanes (k_off = k_lane*8) each:  per 64-k tile  s = fmaf(w0,x0, w1*x1); s = fmaf(w2,x2,s); ...;
//   s = fmaf(w7,x7,s);  acc += s  (plain FP32 add)  ->  8-lane __shfl_down_sync butterfly
//   v0 = ((a0+a4) + (a2+a6)) + ((a1+a5) + (a3+a7))  written by k_lane 0.
// None of that depends on BM, NTILE or the CTA id. This kernel keeps the SAME 8-lane group (row_loc = tid>>3,
// k_lane = tid&7, 64 threads = 8 groups/CTA), BM = 1 (m = blockIdx.y) and g_row = blockIdx.x*8 + row_loc,
// reading x[m][k0+k_off .. +7] directly (the legacy smem staging is a pure copy of the same floats).
// Every output float is therefore bit-for-bit identical to the legacy kernel (0-ULP), on a
// dim3(ceil(N_tot/8), M) grid = 144 CTAs at M=12, N_tot=96 (GDP w_decay N0=24 + w_beta N1=72, K=3072).
// Reference oracle: nemochonk_w136_c_gdp_launch_collapse.hpp (ref_lane_dot / ref_lane_butterfly).
template <bool NT>
__global__ __launch_bounds__(64)
void w136c_bf16_pair_fullocc_kernel(
    const uint16_t* __restrict__ W0_bf16, int N0, float* __restrict__ y0_f32,
    const uint16_t* __restrict__ W1_bf16, int N1, float* __restrict__ y1_f32,
    const float* __restrict__ x_f32,
    int M,
    int K)
{
    const int m = blockIdx.y;
    const int n_tot = N0 + N1;
    const int tid = threadIdx.x;
    const int row_loc = tid >> 3;   // 0..7
    const int k_lane  = tid & 7;    // 0..7
    const int g_row = static_cast<int>(blockIdx.x) * 8 + row_loc;
    if (m >= M || g_row >= n_tot || N1 <= 0 || N0 <= 0) return;
    const bool is_w1 = (g_row >= N0);
    const int row = is_w1 ? (g_row - N0) : g_row;
    const int N_cur = is_w1 ? N1 : N0;
    const uint16_t* W_cur = is_w1 ? W1_bf16 : W0_bf16;
    float* y_cur = is_w1 ? y1_f32 : y0_f32;
    const int k_off = k_lane << 3;
    const uint4* w_row8 = reinterpret_cast<const uint4*>(W_cur + size_t(row) * size_t(K));
    const float* x_row = x_f32 + size_t(m) * size_t(K);

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 64) {
        const uint4 w_vec = ld_weight<NT>(w_row8 + (k0 >> 3) + k_lane);
        const float w0 = __uint_as_float(w_vec.x << 16);
        const float w1 = __uint_as_float(w_vec.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(w_vec.y << 16);
        const float w3 = __uint_as_float(w_vec.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(w_vec.z << 16);
        const float w5 = __uint_as_float(w_vec.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(w_vec.w << 16);
        const float w7 = __uint_as_float(w_vec.w & 0xFFFF0000u);
        const float4 xa = *reinterpret_cast<const float4*>(x_row + k0 + k_off);
        const float4 xb = *reinterpret_cast<const float4*>(x_row + k0 + k_off + 4);
        float s = fmaf(w0, xa.x, w1 * xa.y);
        s = fmaf(w2, xa.z, s);
        s = fmaf(w3, xa.w, s);
        s = fmaf(w4, xb.x, s);
        s = fmaf(w5, xb.y, s);
        s = fmaf(w6, xb.z, s);
        s = fmaf(w7, xb.w, s);
        acc += s;
    }
    float v = acc;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    if (k_lane == 0) {
        y_cur[size_t(m) * size_t(N_cur) + size_t(row)] = v;
    }
}

// Returns false (nothing launched) when ineligible; the caller then takes the legacy dispatcher.
bool launch_w136c_bf16_linear_pair_fullocc(
    const uint16_t* W0_bf16, int N0, float* y0_f32,
    const uint16_t* W1_bf16, int N1, float* y1_f32,
    const float* x_f32,
    int M,
    int K,
    cudaStream_t stream,
    int nt_override)
{
    hf::nemochonk::w136c::FulloccEligibilityInput in{};
    in.flag_on = 1;
    in.has_batch_pkt = 1;
    in.M = M;
    in.N0 = N0;
    in.N1 = N1;
    in.K = K;
    in.early_stop_nonnull = 0;
    in.w0 = reinterpret_cast<uintptr_t>(W0_bf16);
    in.w1 = reinterpret_cast<uintptr_t>(W1_bf16);
    in.x = reinterpret_cast<uintptr_t>(x_f32);
    in.add_to_y = 0;
    const auto d = hf::nemochonk::w136c::evaluate_fullocc(in);
    if (!d.eligible || y0_f32 == nullptr || y1_f32 == nullptr) return false;
    const dim3 grid(static_cast<unsigned>(d.grid_x), static_cast<unsigned>(d.grid_y));
    constexpr int kThreads = hf::nemochonk::w136c::kFulloccThreads;
    if (nefon_nontemporal_weight_loads(M, nt_override)) {
        w136c_bf16_pair_fullocc_kernel<true><<<grid, kThreads, 0, stream>>>(
            W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K);
    } else {
        w136c_bf16_pair_fullocc_kernel<false><<<grid, kThreads, 0, stream>>>(
            W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

void launch_bf16_linear_pair_direct_small_n(
    const uint16_t* W0_bf16, int N0, float* y0_f32,
    const uint16_t* W1_bf16, int N1, float* y1_f32,
    const float* x_f32,
    int M,
    int K,
    cudaStream_t stream,
    int nt_override)
{
    const int N_tot = N0 + N1;
    if (M <= 0 || K <= 0 || N_tot <= 0) return;
    if (N1 <= 0 || W1_bf16 == nullptr || y1_f32 == nullptr) {
        launch_bf16_linear_direct_small_n(W0_bf16, x_f32, y0_f32, M, N0, K, false, stream, nt_override);
        return;
    }
    if (N0 <= 0 || W0_bf16 == nullptr || y0_f32 == nullptr) {
        launch_bf16_linear_direct_small_n(W1_bf16, x_f32, y1_f32, M, N1, K, false, stream, nt_override);
        return;
    }
    // Wave-23: route small-N pair projections (e.g. gdp_w_decay N0=24 + gdp_w_beta N1=72, N_tot=96)
    // through lossless split-x BF16 WMMA when M >= 256 and K % 64 == 0 (NEFON_BF16_PAIR_WMMA=1 default).
    if (M >= 256 && N_tot >= 24 && N_tot <= 128 && (K & 63) == 0 &&
        nefon_bf16_pair_wmma_enabled() &&
        try_launch_bf16_linear_wmma(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K,
                                    /*add_to_y=*/false, nefon_bf16_wmma_split_x(true), stream)) {
        return;
    }
    if (M <= 8 || N_tot > 128 || (K & 7) != 0 ||
        ((reinterpret_cast<uintptr_t>(W0_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(W1_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(x_f32) & 15u) != 0u)) {
        launch_bf16_linear_pair(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, nullptr, nullptr, stream, nt_override);
        return;
    }
    const bool use_nt = nefon_nontemporal_weight_loads(M, nt_override);
    auto dispatch = [&]<bool NT>() {
        if (M >= 1024) {
            constexpr int BM = 8;
            const int blocks = (M + BM - 1) / BM;
            if (N_tot <= 32)      bf16_linear_direct_small_n_pair_kernel<NT, BM, 1><<<blocks, 256, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, false);
            else if (N_tot <= 64) bf16_linear_direct_small_n_pair_kernel<NT, BM, 2><<<blocks, 256, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, false);
            else if (N_tot <= 96) bf16_linear_direct_small_n_pair_kernel<NT, BM, 3><<<blocks, 256, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, false);
            else                  bf16_linear_direct_small_n_pair_kernel<NT, BM, 4><<<blocks, 256, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, false);
        } else {
            constexpr int BM = 4;
            const int blocks = (M + BM - 1) / BM;
            if (N_tot <= 32)      bf16_linear_direct_small_n_pair_kernel<NT, BM, 1><<<blocks, 256, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, false);
            else if (N_tot <= 64) bf16_linear_direct_small_n_pair_kernel<NT, BM, 2><<<blocks, 256, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, false);
            else if (N_tot <= 96) bf16_linear_direct_small_n_pair_kernel<NT, BM, 3><<<blocks, 256, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, false);
            else                  bf16_linear_direct_small_n_pair_kernel<NT, BM, 4><<<blocks, 256, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, false);
        }
    };
    if (use_nt) dispatch.template operator()<true>();
    else        dispatch.template operator()<false>();
    HF_CUDA_CHECK(cudaPeekAtLastError());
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
    int nt_override,
    const int32_t* d_early_stop)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    // N > 128: BF16-rounded x (bit-identical to launch_f32_to_bf16 + rocBLAS), replaces Type_BS fallback.
    // 24 <= N <= 128 (e.g. idx_wk N=128): hi+lo split-x BF16 WMMA, replaces scalar FP32 kernel.
    // N <= 8 (e.g. idx_weights_proj N=4): stays on bandwidth-bound FP32-exact bf16_linear_direct_n8_kernel.
    if (((M > 8 && N > 128) ||
         (((M >= 256 && N >= 24) || (M >= 128 && N >= 64)) && N <= 128 &&
          nefon_bf16_direct_small_n_enabled())) &&
        try_launch_bf16_linear_wmma(W_bf16, N, y_f32, nullptr, 0, nullptr, x_f32, M, K, add_to_y,
                                    nefon_bf16_wmma_split_x(N <= 128), stream)) {
        return;
    }
    if (M > 8 && N <= 128 && (K & 7) == 0 && nefon_bf16_direct_small_n_enabled() &&
        ((reinterpret_cast<uintptr_t>(W_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u)) {
        launch_bf16_linear_direct_small_n(W_bf16, x_f32, y_f32, M, N, K, add_to_y, stream, nt_override);
        return;
    }
    const bool use_nt = nefon_nontemporal_weight_loads(M, nt_override);

    if (M == 1 && (K & 7) == 0) {
        if (N <= 512 && K >= 1024) {
            if (use_nt) {
                bf16_gemv_m1_splitk_kernel<true><<<N, 128, 0, stream>>>(
                    W_bf16, x_f32, y_f32, N, K, add_to_y, d_early_stop);
            } else {
                bf16_gemv_m1_splitk_kernel<false><<<N, 128, 0, stream>>>(
                    W_bf16, x_f32, y_f32, N, K, add_to_y, d_early_stop);
            }
        } else {
            const int blocks = (N + 3) / 4;
            if (use_nt) {
                bf16_gemv_m1_kernel<true><<<blocks, 128, 0, stream>>>(
                    W_bf16, x_f32, y_f32, N, K, add_to_y, d_early_stop);
            } else {
                bf16_gemv_m1_kernel<false><<<blocks, 128, 0, stream>>>(
                    W_bf16, x_f32, y_f32, N, K, add_to_y, d_early_stop);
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
    bf16_gemm_generic_kernel<<<grid, 128, 0, stream>>>(W_bf16, x_f32, y_f32, M, N, K, add_to_y, d_early_stop);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_bf16_linear_pair(
    const uint16_t* W0_bf16, int N0, float* y0_f32,
    const uint16_t* W1_bf16, int N1, float* y1_f32,
    const float* x_f32,
    int M,
    int K,
    __nv_bfloat16* d_scratch_bf16,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop)
{
    if (M <= 0 || K <= 0 || (N0 + N1) <= 0) return;
    if (M <= 8 && (K & 7) == 0 && (N0 + N1) <= 512) {
        const bool use_nt = nefon_nontemporal_weight_loads(M, nt_override);
        auto launch_m = [&]<bool NT>() {
            switch (M) {
                case 1: bf16_gemv_pair_splitk_kernel<NT, 1><<<N0 + N1, 128, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, K, d_early_stop); break;
                case 2: bf16_gemv_pair_splitk_kernel<NT, 2><<<N0 + N1, 128, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, K, d_early_stop); break;
                case 3: bf16_gemv_pair_splitk_kernel<NT, 3><<<N0 + N1, 128, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, K, d_early_stop); break;
                case 4: bf16_gemv_pair_splitk_kernel<NT, 4><<<N0 + N1, 128, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, K, d_early_stop); break;
                case 5: bf16_gemv_pair_splitk_kernel<NT, 5><<<N0 + N1, 128, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, K, d_early_stop); break;
                case 6: bf16_gemv_pair_splitk_kernel<NT, 6><<<N0 + N1, 128, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, K, d_early_stop); break;
                case 7: bf16_gemv_pair_splitk_kernel<NT, 7><<<N0 + N1, 128, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, K, d_early_stop); break;
                default: bf16_gemv_pair_splitk_kernel<NT, 8><<<N0 + N1, 128, 0, stream>>>(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, K, d_early_stop); break;
            }
        };
        if (use_nt) launch_m.template operator()<true>();
        else        launch_m.template operator()<false>();
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if (d_early_stop == nullptr &&
        ((M >= 256 && (N0 + N1) >= 24) || (M >= 128 && (N0 + N1) >= 64)) &&
        (N0 + N1) <= 128 && nefon_bf16_direct_small_n_enabled() &&
        nefon_bf16_pair_wmma_enabled() &&
        try_launch_bf16_linear_wmma(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K,
                                    /*add_to_y=*/false, nefon_bf16_wmma_split_x(true), stream)) {
        return;
    }
    if (d_early_stop == nullptr &&
        M > 8 && (N0 + N1) <= 128 && (K & 7) == 0 && nefon_bf16_direct_small_n_enabled() &&
        ((reinterpret_cast<uintptr_t>(W0_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(W1_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u)) {
        launch_bf16_linear_pair_direct_small_n(W0_bf16, N0, y0_f32, W1_bf16, N1, y1_f32, x_f32, M, K, stream, nt_override);
        return;
    }
    if (d_early_stop == nullptr && M > 8 && cublas != nullptr && d_scratch_bf16 != nullptr) {
        // W17-2: Convert x_f32 -> x_bf16 once and reuse across both GEMMs.
        __nv_bfloat16* x_bf16 = d_scratch_bf16;
        launch_f32_to_bf16(x_f32, x_bf16, size_t(M) * size_t(K), stream);
        NEMO_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        if (N0 > 0 && W0_bf16 != nullptr && y0_f32 != nullptr) {
            NEMO_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N0, M, K, &alpha,
                reinterpret_cast<const __nv_bfloat16*>(W0_bf16), CUDA_R_16BF, K,
                x_bf16, CUDA_R_16BF, K, &beta,
                y0_f32, CUDA_R_32F, N0,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        if (N1 > 0 && W1_bf16 != nullptr && y1_f32 != nullptr) {
            NEMO_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N1, M, K, &alpha,
                reinterpret_cast<const __nv_bfloat16*>(W1_bf16), CUDA_R_16BF, K,
                x_bf16, CUDA_R_16BF, K, &beta,
                y1_f32, CUDA_R_32F, N1,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        return;
    }
    launch_bf16_linear(W0_bf16, x_f32, y0_f32, M, N0, K, false, d_scratch_bf16, cublas, stream, nt_override, d_early_stop);
    launch_bf16_linear(W1_bf16, x_f32, y1_f32, M, N1, K, false, d_scratch_bf16, cublas, stream, nt_override, d_early_stop);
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
    int nt_override,
    const int32_t* d_early_stop)
{
    if (w.is_exl3) {
        launch_exl3_matrix_linear(
            w.exl3, x_f32, y_f32, M, add_to_y,
            static_cast<void*>(d_scratch_bf16), stream, nt_override, d_early_stop);
        return;
    }
    if (w.is_q4) {
        if (M <= 0 || w.rows <= 0 || w.cols <= 0) return;
        Q4TrunkWeight qw{
            const_cast<uint8_t*>(static_cast<const uint8_t*>(w.ptr)),
            const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(w.ue8m0_scales)),
            w.rows,
            w.cols
        };
        if (M <= 8 || cublas == nullptr || d_scratch_bf16 == nullptr) {
            launch_q4_trunk_linear(qw, x_f32, y_f32, M, stream, add_to_y);
            return;
        }

        const int N = w.rows;
        const int K = w.cols;
        __nv_bfloat16* x_bf16 = d_scratch_bf16;
        __nv_bfloat16* w_bf16 = d_scratch_bf16 + size_t(M) * size_t(K);
        launch_f32_to_bf16(x_f32, x_bf16, size_t(M) * size_t(K), stream);

        // Bounded N-tile matching d_scratch_bf16 sizing (<= 8M BF16 elements = 16 MiB).
        constexpr size_t MAX_W_TILE_ELEMS = 8ULL * 1024ULL * 1024ULL;
        int tile_n = N;
        if (size_t(N) * size_t(K) > MAX_W_TILE_ELEMS) {
            tile_n = std::max(1, int(MAX_W_TILE_ELEMS / size_t(K)));
        }

        NEMO_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        const float alpha = 1.0f;
        const float beta = add_to_y ? 1.0f : 0.0f;
        const size_t q4_row_stride = size_t(K >> 1);
        const size_t sc_row_stride = size_t(K >> 5);

        for (int n0 = 0; n0 < N; n0 += tile_n) {
            const int tn = std::min(tile_n, N - n0);
            Q4TrunkWeight tile_w{
                qw.d_q4 + size_t(n0) * q4_row_stride,
                qw.d_scales + size_t(n0) * sc_row_stride,
                tn,
                K
            };
            launch_q4_trunk_dequant_bf16(tile_w, reinterpret_cast<uint16_t*>(w_bf16), stream);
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
    if (w.is_fp8) {
        launch_mxfp8_linear(
            static_cast<const uint8_t*>(w.ptr),
            w.ue8m0_scales,
            x_f32, y_f32, M, w.rows, w.cols,
            add_to_y, d_scratch_bf16, cublas, stream, nt_override, d_early_stop);
    } else {
        launch_bf16_linear(
            static_cast<const uint16_t*>(w.ptr),
            x_f32, y_f32, M, w.rows, w.cols,
            add_to_y, d_scratch_bf16, cublas, stream, nt_override, d_early_stop);
    }
}

namespace {

// Shared launcher. Returns false before launching anything if a projection is unsupported.
bool try_launch_fp8_multi_m1(
    const MatrixWeight* const* weights,
    const float* const* x_f32,
    float* const* y_f32,
    int count,
    uint32_t extra_flags,
    float clamp_scale,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop)
{
    if (weights == nullptr || x_f32 == nullptr || y_f32 == nullptr ||
        count < 1 || count > kFp8LinearMultiM1Max) {
        return false;
    }
    Fp8MultiM1Args args{};
    args.count = count;
    args.clamp_scale = clamp_scale;
    int blocks = 0;
    for (int i = 0; i < count; ++i) {
        const MatrixWeight* w = weights[i];
        if (w == nullptr || w->ptr == nullptr || x_f32[i] == nullptr || y_f32[i] == nullptr) return false;
        if (w->is_exl3 || w->is_q4 || w->rows <= 0 || w->cols <= 0) return false;
        if (w->is_fp8 ? (w->ue8m0_scales == nullptr || (w->cols & 31) != 0) : ((w->cols & 7) != 0)) return false;
        if (((reinterpret_cast<uintptr_t>(w->ptr) | reinterpret_cast<uintptr_t>(x_f32[i])) & 15u) != 0u) return false;
        const bool split = w->cols >= 1024 && w->rows <= (w->is_fp8 ? 256 : 512);
        args.p[i] = Fp8MultiM1Proj{
            static_cast<const uint8_t*>(w->ptr), w->is_fp8 ? w->ue8m0_scales : nullptr,
            x_f32[i], y_f32[i], w->rows, w->cols, blocks,
            extra_flags | (w->is_fp8 ? kFp8MultiIsFp8 : 0u) | (split ? kFp8MultiSplitK : 0u)};
        blocks += (w->rows + kFp8MultiM1Rows - 1) / kFp8MultiM1Rows;
    }
    // Projections run concurrently, so no output may overlap any input or another output.
    auto overlaps = [](const float* a, int na, const float* b, int nb) noexcept {
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(a), b0 = reinterpret_cast<uintptr_t>(b);
        return a0 < b0 + size_t(nb) * sizeof(float) && b0 < a0 + size_t(na) * sizeof(float);
    };
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < count; ++j) {
            if (overlaps(y_f32[i], weights[i]->rows, x_f32[j], weights[j]->cols)) return false;
            if (j > i && overlaps(y_f32[i], weights[i]->rows, y_f32[j], weights[j]->rows)) return false;
        }
    }

    if (nefon_nontemporal_weight_loads(1, nt_override)) {
        fp8_linear_multi_m1_kernel<true><<<blocks, 32, 0, stream>>>(args, d_early_stop);
    } else {
        fp8_linear_multi_m1_kernel<false><<<blocks, 32, 0, stream>>>(args, d_early_stop);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

} // namespace

bool launch_fp8_linear_multi_m1(
    const MatrixWeight* const* weights,
    const float* const* x_f32,
    float* const* y_f32,
    int count,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop)
{
    return try_launch_fp8_multi_m1(weights, x_f32, y_f32, count, 0u, 0.0f, stream, nt_override, d_early_stop);
}

bool launch_fp8_linear_multi_m1(
    const MatrixWeight* const* weights,
    const float* x_f32,
    float* const* y_f32,
    int count,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop)
{
    const float* xs[kFp8LinearMultiM1Max];
    std::fill(std::begin(xs), std::end(xs), x_f32);
    return try_launch_fp8_multi_m1(weights, xs, y_f32, count, 0u, 0.0f, stream, nt_override, d_early_stop);
}

bool launch_fp8_ffn_clamped_relu2_m1(
    const MatrixWeight& w1,
    const MatrixWeight& w2,
    const float* x_f32,
    float* d_inter_f32,
    float* y_f32,
    float clamp_scale,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop)
{
    // Validate w2 up front so that a false return means nothing was launched.
    if (w2.is_exl3 || w2.is_q4 || w2.ptr == nullptr || y_f32 == nullptr || w2.rows <= 0 || w2.cols != w1.rows ||
        (w2.is_fp8 ? (w2.ue8m0_scales == nullptr || (w2.cols & 31) != 0) : ((w2.cols & 7) != 0)) ||
        ((reinterpret_cast<uintptr_t>(w2.ptr) | reinterpret_cast<uintptr_t>(d_inter_f32)) & 15u) != 0u ||
        (y_f32 < d_inter_f32 + w2.cols && d_inter_f32 < y_f32 + w2.rows)) {
        return false;
    }
    const MatrixWeight* pw1 = &w1;
    const MatrixWeight* pw2 = &w2;
    const float* x_inter = d_inter_f32;
    if (!try_launch_fp8_multi_m1(&pw1, &x_f32, &d_inter_f32, 1, kFp8MultiRelu2, clamp_scale,
                                 stream, nt_override, d_early_stop)) {
        return false;
    }
    if (!try_launch_fp8_multi_m1(&pw2, &x_inter, &y_f32, 1, 0u, 0.0f, stream, nt_override, d_early_stop)) {
        throw std::logic_error("launch_fp8_ffn_clamped_relu2_m1: w2 rejected after w1 launch");
    }
    return true;
}

void launch_mxfp8_gemv_argmax_f32(
    const uint8_t* W_fp8,
    const uint8_t* W_ue8m0,
    const float* x_f32,
    float* d_scratch,
    int32_t* d_argmax_out,
    int N,
    int K,
    cudaStream_t stream,
    bool mask_reserved_992_995)
{
    if (N <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("launch_mxfp8_gemv_argmax_f32: K must be a multiple of 32");
    }
    const int blocks = (N + 3) / 4;
    float* b_vals = d_scratch;
    int32_t* b_idxs = reinterpret_cast<int32_t*>(d_scratch + blocks);
    mxfp8_gemv_argmax_stage1_kernel<<<blocks, 128, 0, stream>>>(
        W_fp8, W_ue8m0, x_f32, b_vals, b_idxs, N, K, mask_reserved_992_995);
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
    cudaStream_t stream,
    bool mask_reserved_992_995)
{
    if (N <= 0 || K <= 0) return;
    const int blocks = (N + 3) / 4;
    float* b_vals = d_scratch;
    int32_t* b_idxs = reinterpret_cast<int32_t*>(d_scratch + blocks);
    bf16_gemv_argmax_stage1_kernel<<<blocks, 128, 0, stream>>>(
        W_bf16, x_f32, b_vals, b_idxs, N, K, mask_reserved_992_995);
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

float nemochonk_w2_act_thresh_env() {
    static const float thresh = []() {
        const char* s = hf::env::get("NEFON_NEMOCHONK_W2_ACT_THRESH");
        if (!s || !*s) {
            return 0.0f;
        }
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v) || v < 0.0f) {
            return 0.0f;
        }
        return v;
    }();
    return thresh;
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
    bool add_to_y,
    float act_zero_thresh)
{
    if (max_k <= 0 || L <= 0 || FF <= 0) return;
    if ((FF & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_moe_w2_accum_m1: FF must be a multiple of 32");
    }
    const float eff_thresh = (act_zero_thresh > 0.0f) ? act_zero_thresh : nemochonk_w2_act_thresh_env();
    const bool use_nt = nefon_nontemporal_weight_loads(1);
    const int blocks = (L + 3) / 4;
    if (use_nt) {
        mxfp4_moe_w2_accum_m1_kernel<true><<<blocks, 128, 0, stream>>>(
            d_desc, d_num_active, inter_q, inter_s, y_out_f32, max_k, L, FF, add_to_y, eff_thresh);
    } else {
        mxfp4_moe_w2_accum_m1_kernel<false><<<blocks, 128, 0, stream>>>(
            d_desc, d_num_active, inter_q, inter_s, y_out_f32, max_k, L, FF, add_to_y, eff_thresh);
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
    cublasHandle_t cublas,
    float act_zero_thresh)
{
    if (num_experts <= 0 || L <= 0 || FF <= 0) return;
    if ((FF & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_moe_grouped_w2_accum: FF must be a multiple of 32");
    }

    const float eff_thresh = (act_zero_thresh > 0.0f) ? act_zero_thresh : nemochonk_w2_act_thresh_env();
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
                inter_f32, inter_q, inter_s, y_out_f32, L, FF, direct_cap, eff_thresh);
        } else {
            mxfp4_moe_grouped_w2_accum_kernel<false><<<grid, 128, 0, stream>>>(
                d_experts, num_experts, d_sorted_slots, d_sorted_weights,
                inter_f32, nullptr, nullptr, y_out_f32, L, FF, direct_cap, eff_thresh);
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

// ============================================================================
// OPT-GEMM-04: MXFP4-Screened LM-Head (2-Stage Exact Top-1 Argmax)
// ============================================================================

namespace {

inline uint8_t quantize_f32_to_e2m1_nib(float v) noexcept {
    const float a = std::fabs(v);
    uint8_t mag = 0u;
    if      (a >= 5.0f)  mag = 7u;
    else if (a >= 3.5f)  mag = 6u;
    else if (a >= 2.5f)  mag = 5u;
    else if (a >= 1.75f) mag = 4u;
    else if (a >= 1.25f) mag = 3u;
    else if (a >= 0.75f) mag = 2u;
    else if (a >= 0.25f) mag = 1u;
    else                 mag = 0u;
    const uint8_t sign = (v < 0.0f && mag != 0u) ? 8u : 0u;
    return static_cast<uint8_t>(sign | mag);
}

inline uint8_t amax_to_ue8m0_mxfp4_clamped(float amax, float& s_eff_out) noexcept {
    const float raw_scale = amax * (1.0f / 6.0f);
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

template <bool NT>
__global__ __launch_bounds__(128)
void lm_screen_w4a8_score_kernel(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    float* __restrict__ scores,
    int V,
    int H)
{
    constexpr int SMEM_MAX_H = 8192;
    __shared__ int32_t s_xq[SMEM_MAX_H >> 2];
    __shared__ float   s_xs[SMEM_MAX_H >> 5];

    const int tid = threadIdx.x;
    const int ng = H >> 5;
    const bool use_smem = (H <= SMEM_MAX_H);
    if (use_smem) {
        const int h4 = H >> 2;
        const int32_t* xq32 = reinterpret_cast<const int32_t*>(x_q);
        for (int i = tid; i < h4; i += 128) {
            s_xq[i] = xq32[i];
        }
        for (int i = tid; i < ng; i += 128) {
            s_xs[i] = x_s[i];
        }
        __syncthreads();
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= V) return;

    const uint4* w_q_row = reinterpret_cast<const uint4*>(W_q + size_t(row) * size_t(H >> 1));
    const uint8_t* w_s_row = W_s + size_t(row) * size_t(ng);
    const int8_t* xq_ptr = use_smem ? reinterpret_cast<const int8_t*>(s_xq) : x_q;
    const float* xs_ptr = use_smem ? s_xs : x_s;

    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const uint4 w_packed = ld_weight<NT>(w_q_row + g);
        const uint8_t s_byte = ld_weight<NT>(w_s_row + g);
        const int isum = mxfp4_group32_dp4a(w_packed, xq_ptr + (g << 5));
        const float w_scale = nemochonk_ue8m0_to_f32(s_byte) * 0.5f;
        acc = fmaf(static_cast<float>(isum), w_scale * xs_ptr[g], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        scores[row] = acc;
    }
}

__device__ __forceinline__ uint32_t lm_screen_order_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ __launch_bounds__(256)
void lm_screen_topk_kernel(
    const float* __restrict__ scores,
    int V,
    int K,
    int32_t* __restrict__ out_ids)
{
    const int tid = threadIdx.x;
    if (K >= V) {
        for (int i = tid; i < V; i += 256) {
            out_ids[i] = i;
        }
        return;
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_cum, s_prefix, s_eq, s_out_cnt;

    uint32_t prefix = 0;
    uint32_t rank = static_cast<uint32_t>(K);
    uint32_t eq_count = 0;

    for (int pass = 0; pass < 4; ++pass) {
        s_hist[tid] = 0;
        __syncthreads();
        const int shift = 24 - 8 * pass;
        const uint32_t high_shift = static_cast<uint32_t>(shift + 8);
        for (int i = tid; i < V; i += 256) {
            const uint32_t key = lm_screen_order_key(scores[i]);
            const bool ok = (pass == 0) || ((key >> high_shift) == prefix);
            if (ok) {
                const uint32_t b = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[b], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t cum = 0;
            uint32_t chosen = 0;
            uint32_t eq = 0;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (cum + c >= rank) {
                    chosen = static_cast<uint32_t>(b);
                    eq = c;
                    break;
                }
                cum += c;
            }
            s_cum = cum;
            s_eq = eq;
            s_prefix = (prefix << 8) | chosen;
        }
        __syncthreads();
        prefix = s_prefix;
        rank -= s_cum;
        eq_count = s_eq;
        __syncthreads();
    }

    if (tid == 0) s_out_cnt = 0;
    __syncthreads();

    if (eq_count <= rank) {
        for (int i = tid; i < V; i += 256) {
            if (lm_screen_order_key(scores[i]) >= prefix) {
                const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(K)) out_ids[pos] = i;
            }
        }
        __syncthreads();
    } else {
        for (int i = tid; i < V; i += 256) {
            if (lm_screen_order_key(scores[i]) > prefix) {
                const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(K)) out_ids[pos] = i;
            }
        }
        __syncthreads();
        const uint32_t gt_count = s_out_cnt;
        uint32_t tie_taken = 0;
        for (int base = 0; base < V; base += 256) {
            const int i = base + tid;
            const bool is_tie = (i < V) && (lm_screen_order_key(scores[i]) == prefix);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_tie);
            const uint32_t in_warp = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            if (lane == 0) s_warp_cnt[warp] = static_cast<uint32_t>(__popc(mask));
            __syncthreads();
            uint32_t warp_off = 0;
            uint32_t tile_total = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) warp_off += s_warp_cnt[w];
                tile_total += s_warp_cnt[w];
            }
            const uint32_t ord = warp_off + in_warp;
            if (is_tie && (tie_taken + ord) < rank) {
                const uint32_t pos = gt_count + tie_taken + ord;
                if (pos < static_cast<uint32_t>(K)) out_ids[pos] = i;
            }
            __syncthreads();
            tie_taken += tile_total;
            if (tie_taken >= rank) break;
        }
    }
}

template <bool IS_FP8>
__global__ __launch_bounds__(128)
void lm_screen_rescore_exact_kernel(
    const void* __restrict__ w_ptr,
    const uint8_t* __restrict__ w_ue8m0,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_vals,
    int top_k,
    int V,
    int H)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 4 + warp;
    if (c >= top_k) return;

    const int32_t tok = cand_ids[c];
    float acc = -3.402823466e+38f;
    if (tok >= 0 && tok < V) {
        acc = 0.0f;
        if constexpr (IS_FP8) {
            const uint8_t* W_fp8 = static_cast<const uint8_t*>(w_ptr);
            const int n16 = H >> 4;
            const int ng = H >> 5;
            const uint4* w_row16 = reinterpret_cast<const uint4*>(W_fp8 + size_t(tok) * size_t(H));
            const uint8_t* s_row = w_ue8m0 + size_t(tok) * size_t(ng);
            for (int g16 = lane; g16 < n16; g16 += 32) {
                const uint4 w_vec = w_row16[g16];
                const float sc = nemochonk_ue8m0_to_f32(s_row[g16 >> 1]);
                acc = fmaf(mxfp8_16_dot_f32(w_vec, x_f32 + (g16 << 4)), sc, acc);
            }
        } else {
            const uint16_t* W_bf16 = static_cast<const uint16_t*>(w_ptr);
            const int n8 = H >> 3;
            const uint4* w_row8 = reinterpret_cast<const uint4*>(W_bf16 + size_t(tok) * size_t(H));
            for (int g8 = lane; g8 < n8; g8 += 32) {
                acc += bf16_8_dot_f32(w_row8[g8], x_f32 + (g8 << 3));
            }
        }
        acc = warp_sum(acc);
    }
    if (lane == 0) {
        cand_vals[c] = acc;
    }
}

__global__ __launch_bounds__(256)
void lm_screen_reduce_cand_argmax_kernel(
    const float* __restrict__ cand_vals,
    const int32_t* __restrict__ cand_ids,
    int32_t* __restrict__ d_out_tok_i32,
    int top_k)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float bv = -3.402823466e+38f;
    int32_t bi = 0x7FFFFFFF;
    for (int i = tid; i < top_k; i += 256) {
        const float v = cand_vals[i];
        const int32_t g = cand_ids[i];
        if (v > bv || (v == bv && g < bi)) {
            bv = v;
            bi = g;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) {
                fv = sv[w];
                fi = si[w];
            }
        }
        d_out_tok_i32[0] = (fi == 0x7FFFFFFF) ? 0 : fi;
    }
}

// ============================================================================
// NanoSpec Sub-Vocab INT8 MTP-3 LM-Head Kernels (Unrotated)
// ============================================================================

constexpr float NEMOCHONK_NANOSPEC_NEG_INF = -3.402823466e+38f;
constexpr int   NEMOCHONK_NANOSPEC_MAX_SMEM_K = 4096;

__device__ __forceinline__ int nemochonk_clamp_i8(int q) {
    return (q < -127) ? -127 : ((q > 127) ? 127 : q);
}

__device__ __forceinline__ uint32_t nemochonk_pack4_i8(int q0, int q1, int q2, int q3) {
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1)));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2)));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3)));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__global__ __launch_bounds__(256)
void nemochonk_nanospec_quant_x_kernel(
    const float* __restrict__ x_f32,
    int8_t* __restrict__ d_x_i8,
    float* __restrict__ d_x_scale,
    int H)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int H4 = H >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x_f32);

    float amax = 0.0f;
    for (int i4 = tid; i4 < H4; i4 += 256) {
        const float4 v = __ldg(x4 + i4);
        const float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float gmax = s_red[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            gmax = fmaxf(gmax, s_red[w]);
        }
        s_red[0] = gmax;
    }
    __syncthreads();

    const float gmax = s_red[0];
    const float x_scale = (gmax > 1e-12f) ? (gmax / 127.0f) : 0.0f;
    const float x_inv = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) {
        *d_x_scale = x_scale;
    }

    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(d_x_i8);
    for (int i4 = tid; i4 < H4; i4 += 256) {
        const float4 v = __ldg(x4 + i4);
        const int q0 = nemochonk_clamp_i8(__float2int_rn(v.x * x_inv));
        const int q1 = nemochonk_clamp_i8(__float2int_rn(v.y * x_inv));
        const int q2 = nemochonk_clamp_i8(__float2int_rn(v.z * x_inv));
        const int q3 = nemochonk_clamp_i8(__float2int_rn(v.w * x_inv));
        dst_u32[i4] = nemochonk_pack4_i8(q0, q1, q2, q3);
    }
}

__global__ __launch_bounds__(256)
void nemochonk_nanospec_gemv_tile_argmax_kernel(
    const int8_t* __restrict__ d_x_i8,
    const float* __restrict__ d_x_scale,
    const int8_t* __restrict__ d_w_i8,
    const float* __restrict__ d_scales,
    const int32_t* __restrict__ d_active_to_global,
    float* __restrict__ d_blk_vals,
    int32_t* __restrict__ d_blk_gids,
    int active_count,
    int H)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_vec16 = H >> 4;
    const bool x_in_smem = (num_vec16 <= (NEMOCHONK_NANOSPEC_MAX_SMEM_K >> 4));

    __shared__ int4    s_x_i4[NEMOCHONK_NANOSPEC_MAX_SMEM_K >> 4];
    __shared__ float   s_tile_val[8];
    __shared__ int32_t s_tile_gid[8];

    const int4* d_x_i4 = reinterpret_cast<const int4*>(d_x_i8);
    if (x_in_smem) {
        if (tid < num_vec16) {
            s_x_i4[tid] = __ldg(d_x_i4 + tid);
        }
        __syncthreads();
    }

    const float x_scale = __ldg(d_x_scale);
    float best_val = NEMOCHONK_NANOSPEC_NEG_INF;
    int32_t best_gid = 0x7FFFFFFF;

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = blockIdx.x * 16 + r * 8 + warp;
        if (row < active_count) {
            const int4* w_row_i4 = reinterpret_cast<const int4*>(
                d_w_i8 + static_cast<size_t>(row) * static_cast<size_t>(H));
            int acc = 0;
            if (x_in_smem) {
                for (int v = lane; v < num_vec16; v += 32) {
                    const int4 wv = __ldg(w_row_i4 + v);
                    const int4 xv = s_x_i4[v];
                    acc = __dp4a(wv.x, xv.x, acc);
                    acc = __dp4a(wv.y, xv.y, acc);
                    acc = __dp4a(wv.z, xv.z, acc);
                    acc = __dp4a(wv.w, xv.w, acc);
                }
            } else {
                for (int v = lane; v < num_vec16; v += 32) {
                    const int4 wv = __ldg(w_row_i4 + v);
                    const int4 xv = __ldg(d_x_i4 + v);
                    acc = __dp4a(wv.x, xv.x, acc);
                    acc = __dp4a(wv.y, xv.y, acc);
                    acc = __dp4a(wv.z, xv.z, acc);
                    acc = __dp4a(wv.w, xv.w, acc);
                }
            }

#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }

            if (lane == 0) {
                const float logit = static_cast<float>(acc) * __ldg(d_scales + row) * x_scale;
                const int32_t gid = __ldg(d_active_to_global + row);
                if (logit > best_val || (logit == best_val && gid < best_gid)) {
                    best_val = logit;
                    best_gid = gid;
                }
            }
        }
    }

    if (lane == 0) {
        s_tile_val[warp] = best_val;
        s_tile_gid[warp] = best_gid;
    }
    __syncthreads();

    if (tid == 0) {
        float gv = s_tile_val[0];
        int32_t gi = s_tile_gid[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float v = s_tile_val[w];
            const int32_t g = s_tile_gid[w];
            if (v > gv || (v == gv && g < gi)) {
                gv = v;
                gi = g;
            }
        }
        d_blk_vals[blockIdx.x] = gv;
        d_blk_gids[blockIdx.x] = gi;
    }
}

__global__ __launch_bounds__(256)
void nemochonk_nanospec_argmax_stage2_kernel(
    const float* __restrict__ d_blk_vals,
    const int32_t* __restrict__ d_blk_gids,
    int32_t* __restrict__ d_out_tok_i32,
    int num_blocks)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float bv = NEMOCHONK_NANOSPEC_NEG_INF;
    int32_t bi = 0x7FFFFFFF;
    for (int i = tid; i < num_blocks; i += 256) {
        const float v = __ldg(d_blk_vals + i);
        const int32_t g = __ldg(d_blk_gids + i);
        if (v > bv || (v == bv && g < bi)) {
            bv = v;
            bi = g;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float s_val[8];
    __shared__ int32_t s_gid[8];
    if (lane == 0) {
        s_val[warp] = bv;
        s_gid[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = s_val[0];
        int32_t gi = s_gid[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float v = s_val[w];
            const int32_t g = s_gid[w];
            if (v > gv || (v == gv && g < gi)) {
                gv = v;
                gi = g;
            }
        }
        d_out_tok_i32[0] = (gi == 0x7FFFFFFF) ? 0 : gi;
    }
}

int nemochonk_mtp_nanospec_default_core(int cap) {
    const int half_cap = std::max(1, cap / 2);
    return std::min(half_cap, std::max(1, std::min(NemoChonkMtpNanoSpec::DEFAULT_CORE_SIZE, half_cap)));
}

int nemochonk_mtp_nanospec_env_core(int cap) {
    static const int raw_override = []() {
        const char* s = hf::env::get("NEFON_NEMOCHONK_MTP_NANOSPEC_CORE");
        if (!s || !*s) s = hf::env::get("NEFON_MTP_NANOSPEC_CORE");
        return (s != nullptr && *s != '\0') ? std::atoi(s) : -1;
    }();
    const int half_cap = std::max(1, cap / 2);
    const int min_core = std::min(256, half_cap);
    if (raw_override > 0) {
        return std::clamp(raw_override, min_core, half_cap);
    }
    return nemochonk_mtp_nanospec_default_core(cap);
}

} // namespace

void NemoChonkLmHeadScreen::release() {
    if (d_w_q != nullptr) {
        (void)cudaFree(d_w_q);
        d_w_q = nullptr;
    }
    if (d_w_s != nullptr) {
        (void)cudaFree(d_w_s);
        d_w_s = nullptr;
    }
    V = 0;
    H = 0;
}

bool nemochonk_lm_screen_env_enabled() {
    static const bool enabled = []() {
        const char* s = hf::env::get("NEFON_NEMOCHONK_LM_SCREEN");
        return (s != nullptr && *s != '\0' && std::atoi(s) != 0);
    }();
    return enabled;
}

bool build_nemochonk_lm_head_screen(
    const uint16_t* w_bf16_host,
    int V,
    int H,
    NemoChonkLmHeadScreen& out,
    cudaStream_t stream)
{
    out.release();
    if (w_bf16_host == nullptr || V <= 0 || H <= 0 || (H & 31) != 0) {
        return false;
    }

    const size_t q_stride = static_cast<size_t>(H >> 1);
    const size_t s_stride = static_cast<size_t>(H >> 5);
    const size_t total_q_bytes = static_cast<size_t>(V) * q_stride;
    const size_t total_s_bytes = static_cast<size_t>(V) * s_stride;

    uint8_t* d_q = nullptr;
    uint8_t* d_s = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_q), total_q_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_s), total_s_bytes) != cudaSuccess) {
        if (d_q != nullptr) (void)cudaFree(d_q);
        if (d_s != nullptr) (void)cudaFree(d_s);
        (void)cudaGetLastError();
        std::fprintf(stderr,
                     "[NemoChonkLmScreen] cudaMalloc %.2f MiB failed; screen disabled\n",
                     static_cast<double>(total_q_bytes + total_s_bytes) / (1024.0 * 1024.0));
        return false;
    }

    const int chunk_rows = std::min(4096, V);
    std::vector<uint8_t> h_q_chunk(static_cast<size_t>(chunk_rows) * q_stride);
    std::vector<uint8_t> h_s_chunk(static_cast<size_t>(chunk_rows) * s_stride);
    const int ng = H >> 5;

    for (int r0 = 0; r0 < V; r0 += chunk_rows) {
        const int cur = std::min(chunk_rows, V - r0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (cur >= 64)
#endif
        for (int r = 0; r < cur; ++r) {
            const uint16_t* w_row = w_bf16_host + static_cast<size_t>(r0 + r) * static_cast<size_t>(H);
            uint8_t* q_out = h_q_chunk.data() + static_cast<size_t>(r) * q_stride;
            uint8_t* s_out = h_s_chunk.data() + static_cast<size_t>(r) * s_stride;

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
                s_out[g] = amax_to_ue8m0_mxfp4_clamped(amax, s_eff);
                const float inv_s = 1.0f / s_eff;
                uint8_t* qg = q_out + static_cast<size_t>(g) * 16;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t lo = quantize_f32_to_e2m1_nib(vals[2 * i + 0] * inv_s);
                    const uint8_t hi = quantize_f32_to_e2m1_nib(vals[2 * i + 1] * inv_s);
                    qg[i] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
                }
            }
        }

        if (cudaMemcpyAsync(
                d_q + static_cast<size_t>(r0) * q_stride,
                h_q_chunk.data(),
                static_cast<size_t>(cur) * q_stride,
                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(
                d_s + static_cast<size_t>(r0) * s_stride,
                h_s_chunk.data(),
                static_cast<size_t>(cur) * s_stride,
                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            (void)cudaFree(d_q);
            (void)cudaFree(d_s);
            (void)cudaGetLastError();
            return false;
        }
    }

    out.d_w_q = d_q;
    out.d_w_s = d_s;
    out.V = V;
    out.H = H;
    return true;
}

size_t nemochonk_lm_head_screen_scratch_bytes(int V, int H) {
    const size_t v_floats = static_cast<size_t>((std::max(1, V) + 3) & ~3);
    const size_t h_eff = static_cast<size_t>((H > 0) ? ((H + 31) & ~31) : 16384);
    const size_t xs_floats = ((h_eff >> 5) + 3ULL) & ~3ULL;
    const size_t xq_floats = ((h_eff >> 2) + 3ULL) & ~3ULL;
    const size_t cand_floats = 256ULL * 2ULL; // cand_ids[256] + cand_vals[256]
    return (v_floats + cand_floats + xs_floats + xq_floats) * sizeof(float);
}

void launch_nemochonk_lm_head_screen_argmax(
    const NemoChonkLmHeadScreen& screen,
    const MatrixWeight& exact_lm_head,
    const float* x_f32,
    float* d_scratch_f32,
    int32_t* d_out_tok_i32,
    cudaStream_t stream,
    int top_k_candidates)
{
    if (!screen.valid() || exact_lm_head.ptr == nullptr ||
        x_f32 == nullptr || d_scratch_f32 == nullptr || d_out_tok_i32 == nullptr) {
        throw std::runtime_error("launch_nemochonk_lm_head_screen_argmax: invalid argument or screen");
    }
    if (exact_lm_head.rows != screen.V || exact_lm_head.cols != screen.H) {
        throw std::runtime_error("launch_nemochonk_lm_head_screen_argmax: exact_lm_head geometry mismatch");
    }
    if (exact_lm_head.is_fp8 && exact_lm_head.ue8m0_scales == nullptr) {
        throw std::runtime_error("launch_nemochonk_lm_head_screen_argmax: missing FP8 ue8m0_scales");
    }

    const int V = screen.V;
    const int H = screen.H;
    const int top_k = std::clamp(top_k_candidates, 1, std::min(256, V));

    const size_t v_floats = static_cast<size_t>((V + 3) & ~3);
    const size_t xs_floats = (static_cast<size_t>(H >> 5) + 3ULL) & ~3ULL;

    float* d_scores = d_scratch_f32;
    int32_t* d_cand_ids = reinterpret_cast<int32_t*>(d_scores + v_floats);
    float* d_cand_vals = reinterpret_cast<float*>(d_cand_ids + 256);
    float* d_x_s = d_cand_vals + 256;
    int8_t* d_x_q = reinterpret_cast<int8_t*>(d_x_s + xs_floats);

    // Phase 1a: Per-32 symmetric INT8 quantize x_f32.
    launch_mxfp4_quant_act_int8(x_f32, d_x_q, d_x_s, 1, H, stream);

    // Phase 1b: W4A8 MXFP4 score over all V rows.
    const bool use_nt = nefon_nontemporal_weight_loads(1);
    const int score_blocks = (V + 3) / 4;
    if (use_nt) {
        lm_screen_w4a8_score_kernel<true><<<score_blocks, 128, 0, stream>>>(
            d_x_q, d_x_s, screen.d_w_q, screen.d_w_s, d_scores, V, H);
    } else {
        lm_screen_w4a8_score_kernel<false><<<score_blocks, 128, 0, stream>>>(
            d_x_q, d_x_s, screen.d_w_q, screen.d_w_s, d_scores, V, H);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // Phase 1c: Radix top-K candidate selection (<= 256).
    lm_screen_topk_kernel<<<1, 256, 0, stream>>>(d_scores, V, top_k, d_cand_ids);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // Phase 2a: Exact BF16 or MXFP8 rescore of ONLY the K candidates.
    const int rescore_blocks = (top_k + 3) / 4;
    if (exact_lm_head.is_fp8) {
        lm_screen_rescore_exact_kernel<true><<<rescore_blocks, 128, 0, stream>>>(
            exact_lm_head.ptr, exact_lm_head.ue8m0_scales, x_f32, d_cand_ids, d_cand_vals, top_k, V, H);
    } else {
        lm_screen_rescore_exact_kernel<false><<<rescore_blocks, 128, 0, stream>>>(
            exact_lm_head.ptr, nullptr, x_f32, d_cand_ids, d_cand_vals, top_k, V, H);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // Phase 2b: Final candidate argmax -> d_out_tok_i32[0].
    lm_screen_reduce_cand_argmax_kernel<<<1, 256, 0, stream>>>(
        d_cand_vals, d_cand_ids, d_out_tok_i32, top_k);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// NanoSpec Sub-Vocab INT8 MTP-3 LM-Head Implementation
// ============================================================================

int nemochonk_mtp_nanospec_normalize_cap(int raw_cap) {
    if (raw_cap <= 0) raw_cap = NemoChonkMtpNanoSpec::DEFAULT_CAP;
    int rounded = ((raw_cap + 64) / 128) * 128;
    if (rounded < NemoChonkMtpNanoSpec::MIN_CAP) rounded = NemoChonkMtpNanoSpec::MIN_CAP;
    if (rounded > NemoChonkMtpNanoSpec::MAX_CAP) rounded = NemoChonkMtpNanoSpec::MAX_CAP;
    return rounded;
}

bool nemochonk_mtp_nanospec_env_enabled() {
    static const bool enabled = []() {
        const char* s = hf::env::get("NEFON_NEMOCHONK_MTP_NANOSPEC");
        if (!s || !*s) s = hf::env::get("NEFON_MTP_NANOSPEC");
        return (s != nullptr && *s != '\0' && std::atoi(s) != 0);
    }();
    return enabled;
}

int nemochonk_mtp_nanospec_env_cap() {
    static const int cap = []() {
        const char* s = hf::env::get("NEFON_NEMOCHONK_MTP_NANOSPEC_CAP");
        if (!s || !*s) s = hf::env::get("NEFON_MTP_NANOSPEC_CAP");
        if (s != nullptr && *s != '\0') {
            return nemochonk_mtp_nanospec_normalize_cap(std::atoi(s));
        }
        return NemoChonkMtpNanoSpec::DEFAULT_CAP;
    }();
    return cap;
}

void NemoChonkMtpNanoSpec::release() {
    if (ev_stage_done != nullptr) {
        if (stage_in_flight) {
            (void)cudaEventSynchronize(ev_stage_done);
        }
        (void)cudaEventDestroy(ev_stage_done);
        ev_stage_done = nullptr;
    }
    stage_in_flight = false;
    last_stage_stream = nullptr;

    if (stage_pinned) {
        if (h_stage_w_i8 != nullptr)   { (void)cudaFreeHost(h_stage_w_i8);   h_stage_w_i8   = nullptr; }
        if (h_stage_scales != nullptr) { (void)cudaFreeHost(h_stage_scales); h_stage_scales = nullptr; }
        if (h_stage_gids != nullptr)   { (void)cudaFreeHost(h_stage_gids);   h_stage_gids   = nullptr; }
    } else {
        delete[] h_stage_w_i8;   h_stage_w_i8   = nullptr;
        delete[] h_stage_scales; h_stage_scales = nullptr;
        delete[] h_stage_gids;   h_stage_gids   = nullptr;
    }
    stage_cap = 0;
    stage_cursor = 0;
    stage_pinned = false;

    if (d_w_i8 != nullptr)             { (void)cudaFree(d_w_i8);             d_w_i8             = nullptr; }
    if (d_scales != nullptr)           { (void)cudaFree(d_scales);           d_scales           = nullptr; }
    if (d_active_to_global != nullptr) { (void)cudaFree(d_active_to_global); d_active_to_global = nullptr; }

    std::vector<int8_t>().swap(h_w_i8);
    std::vector<float>().swap(h_scales);
    std::vector<int32_t>().swap(global_to_slot);
    std::vector<int32_t>().swap(slot_to_global);

    vocab_size = 0;
    hidden_size = 0;
    cap = 0;
    static_core_count = 0;
    active_count = 0;
    fifo_cursor = 0;
}

void NemoChonkMtpNanoSpec::upload_slot_range(int slot_begin, int count, cudaStream_t stream) {
    if (count <= 0 || d_w_i8 == nullptr || d_scales == nullptr || d_active_to_global == nullptr) return;
    if (slot_begin < 0 || slot_begin + count > cap) {
        throw std::runtime_error("NemoChonkMtpNanoSpec::upload_slot_range: slot range out of bounds");
    }

    const size_t row_bytes = static_cast<size_t>(hidden_size) * sizeof(int8_t);
    int done = 0;
    while (done < count) {
        const int batch = std::min(count - done, stage_cap);
        if (stage_cursor + batch > stage_cap) {
            if (stage_in_flight && ev_stage_done != nullptr) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_stage_done));
                stage_in_flight = false;
                last_stage_stream = nullptr;
            }
            stage_cursor = 0;
        } else if (stage_in_flight && ev_stage_done != nullptr && stream != last_stage_stream) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_stage_done));
            stage_in_flight = false;
            last_stage_stream = nullptr;
        }

        const int st_base = stage_cursor;
        int8_t*  st_w = h_stage_w_i8 + static_cast<size_t>(st_base) * static_cast<size_t>(hidden_size);
        float*   st_s = h_stage_scales + st_base;
        int32_t* st_g = h_stage_gids + st_base;

        for (int i = 0; i < batch; ++i) {
            const int slot = slot_begin + done + i;
            const int32_t gid = slot_to_global[static_cast<size_t>(slot)];
            std::memcpy(st_w + static_cast<size_t>(i) * static_cast<size_t>(hidden_size),
                        h_w_i8.data() + static_cast<size_t>(gid) * static_cast<size_t>(hidden_size),
                        row_bytes);
            st_s[i] = h_scales[static_cast<size_t>(gid)];
            st_g[i] = gid;
        }

        const int dst_slot = slot_begin + done;
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_w_i8 + static_cast<size_t>(dst_slot) * static_cast<size_t>(hidden_size),
            st_w,
            static_cast<size_t>(batch) * row_bytes,
            cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_scales + dst_slot,
            st_s,
            static_cast<size_t>(batch) * sizeof(float),
            cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_active_to_global + dst_slot,
            st_g,
            static_cast<size_t>(batch) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));

        stage_cursor += batch;
        if (stage_pinned && ev_stage_done != nullptr) {
            HF_CUDA_CHECK(cudaEventRecord(ev_stage_done, stream));
            last_stage_stream = stream;
            stage_in_flight = true;
        } else {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            stage_cursor = 0;
        }
        done += batch;
    }
}

void NemoChonkMtpNanoSpec::seed_static_core(cudaStream_t stream, int target_core) {
    if (d_w_i8 == nullptr || vocab_size <= 0 || cap <= 0) return;

    const int half_cap = std::max(1, cap / 2);
    const int max_core = std::max(1, std::min({target_core, half_cap, vocab_size}));
    std::fill(global_to_slot.begin(), global_to_slot.end(), -1);
    std::fill(slot_to_global.begin(), slot_to_global.end(), -1);
    static_core_count = 0;
    active_count = 0;
    fifo_cursor = 0;

    auto add_core_tok = [&](int32_t gid) {
        if (static_core_count >= max_core) return;
        if (gid < 0 || gid >= vocab_size) return;
        if (global_to_slot[static_cast<size_t>(gid)] >= 0) return;
        const int slot = static_core_count++;
        global_to_slot[static_cast<size_t>(gid)] = slot;
        slot_to_global[static_cast<size_t>(slot)] = gid;
    };

    // 1. Special/byte/ASCII tokens (0..255)
    for (int32_t t = 0; t < 256 && static_core_count < max_core; ++t) {
        add_core_tok(t);
    }
    // 2. Top BPE merges (256..)
    for (int32_t t = 256; t < vocab_size && static_core_count < max_core; ++t) {
        add_core_tok(t);
    }

    active_count = static_core_count;
    fifo_cursor = (static_core_count < cap) ? static_core_count : 0;

    if (static_core_count > 0) {
        upload_slot_range(0, static_core_count, stream);
    }
}

int NemoChonkMtpNanoSpec::ingest_tokens(const int64_t* ids, int n, cudaStream_t stream) {
    if (!valid() || ids == nullptr || n <= 0) return 0;
    const int dyn_cap = cap - static_core_count;
    if (dyn_cap <= 0) return 0;

    const int start_active = active_count;
    const int start_cursor = fifo_cursor;
    int num_writes = 0;

    for (int i = 0; i < n; ++i) {
        const int64_t raw = ids[i];
        if (raw < 0 || raw >= static_cast<int64_t>(vocab_size)) continue;
        const int32_t gid = static_cast<int32_t>(raw);
        if (global_to_slot[static_cast<size_t>(gid)] >= 0) continue;

        int slot = 0;
        if (active_count < cap) {
            slot = active_count++;
            slot_to_global[static_cast<size_t>(slot)] = gid;
            global_to_slot[static_cast<size_t>(gid)] = slot;
        } else {
            slot = fifo_cursor;
            const int32_t evicted = slot_to_global[static_cast<size_t>(slot)];
            if (evicted >= 0 && evicted < vocab_size) {
                global_to_slot[static_cast<size_t>(evicted)] = -1;
            }
            slot_to_global[static_cast<size_t>(slot)] = gid;
            global_to_slot[static_cast<size_t>(gid)] = slot;
            fifo_cursor = (fifo_cursor + 1 >= cap) ? static_core_count : (fifo_cursor + 1);
        }
        ++num_writes;
    }

    if (num_writes == 0) {
        return 0;
    }

    if (active_count < cap) {
        upload_slot_range(start_active, active_count - start_active, stream);
    } else if (num_writes >= dyn_cap) {
        upload_slot_range(static_core_count, dyn_cap, stream);
    } else if (start_active < cap) {
        const int fill_n = cap - start_active;
        const int ring_n = num_writes - fill_n;
        upload_slot_range(start_active, fill_n, stream);
        if (ring_n > 0) {
            upload_slot_range(static_core_count, ring_n, stream);
        }
    } else {
        if (start_cursor + num_writes <= cap) {
            upload_slot_range(start_cursor, num_writes, stream);
        } else {
            const int tail_n = cap - start_cursor;
            const int head_n = num_writes - tail_n;
            upload_slot_range(start_cursor, tail_n, stream);
            if (head_n > 0) {
                upload_slot_range(static_core_count, head_n, stream);
            }
        }
    }

    return num_writes;
}

bool build_nemochonk_mtp_nanospec(
    const uint16_t* w_bf16_host,
    int V,
    int H,
    NemoChonkMtpNanoSpec& head,
    cudaStream_t stream,
    int cap_override,
    bool force_enable)
{
    if (!force_enable && !nemochonk_mtp_nanospec_env_enabled()) {
        head.release();
        return false;
    }
    if (w_bf16_host == nullptr || V <= 0 || H <= 0 || (H & 15) != 0) {
        throw std::runtime_error("build_nemochonk_mtp_nanospec: invalid arguments (H must be a multiple of 16)");
    }

    const auto t0 = std::chrono::steady_clock::now();
    head.release();

    try {
        int resolved_cap = (cap_override > 0)
            ? nemochonk_mtp_nanospec_normalize_cap(cap_override)
            : nemochonk_mtp_nanospec_env_cap();
        if (resolved_cap > V) {
            resolved_cap = V;
        }

        head.vocab_size = V;
        head.hidden_size = H;
        head.cap = resolved_cap;

        // 1. Build Host RAM symmetric per-row INT8 shadow table (zero permanent full-vocab VRAM).
        head.h_w_i8.resize(static_cast<size_t>(V) * static_cast<size_t>(H));
        head.h_scales.resize(static_cast<size_t>(V));
        head.global_to_slot.assign(static_cast<size_t>(V), -1);
        head.slot_to_global.assign(static_cast<size_t>(resolved_cap), -1);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (V >= 256)
#endif
        for (int v = 0; v < V; ++v) {
            const uint16_t* src = w_bf16_host + static_cast<size_t>(v) * static_cast<size_t>(H);
            int8_t* dst = head.h_w_i8.data() + static_cast<size_t>(v) * static_cast<size_t>(H);

            float amax = 0.0f;
            for (int k = 0; k < H; ++k) {
                const float av = std::fabs(nemochonk_bf16_bits_to_f32(src[k]));
                if (av > amax) amax = av;
            }
            const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            head.h_scales[static_cast<size_t>(v)] = sc;

            for (int k = 0; k < H; ++k) {
                const float fv = nemochonk_bf16_bits_to_f32(src[k]) * inv;
                const long qi = std::lrint(fv);
                dst[k] = static_cast<int8_t>(std::max<long>(-127, std::min<long>(127, qi)));
            }
        }

        // 2. Allocate compact active GPU sub-vocab buffers.
        HF_CUDA_CHECK(cudaMalloc(&head.d_w_i8,
                                 static_cast<size_t>(resolved_cap) * static_cast<size_t>(H) * sizeof(int8_t)));
        HF_CUDA_CHECK(cudaMalloc(&head.d_scales,
                                 static_cast<size_t>(resolved_cap) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&head.d_active_to_global,
                                 static_cast<size_t>(resolved_cap) * sizeof(int32_t)));

        // 3. Allocate pinned host staging ring (pageable fallback).
        head.stage_cap = resolved_cap;
        head.stage_cursor = 0;
        const size_t st_w_bytes = static_cast<size_t>(head.stage_cap) * static_cast<size_t>(H) * sizeof(int8_t);
        const size_t st_s_bytes = static_cast<size_t>(head.stage_cap) * sizeof(float);
        const size_t st_g_bytes = static_cast<size_t>(head.stage_cap) * sizeof(int32_t);

        cudaError_t e0 = cudaHostAlloc(&head.h_stage_w_i8, st_w_bytes, cudaHostAllocDefault);
        cudaError_t e1 = (e0 == cudaSuccess)
            ? cudaHostAlloc(&head.h_stage_scales, st_s_bytes, cudaHostAllocDefault)
            : e0;
        cudaError_t e2 = (e1 == cudaSuccess)
            ? cudaHostAlloc(&head.h_stage_gids, st_g_bytes, cudaHostAllocDefault)
            : e1;
        if (e0 == cudaSuccess && e1 == cudaSuccess && e2 == cudaSuccess) {
            head.stage_pinned = true;
            HF_CUDA_CHECK(cudaEventCreateWithFlags(&head.ev_stage_done, cudaEventDisableTiming));
        } else {
            if (head.h_stage_w_i8 != nullptr)   { (void)cudaFreeHost(head.h_stage_w_i8);   head.h_stage_w_i8   = nullptr; }
            if (head.h_stage_scales != nullptr) { (void)cudaFreeHost(head.h_stage_scales); head.h_stage_scales = nullptr; }
            if (head.h_stage_gids != nullptr)   { (void)cudaFreeHost(head.h_stage_gids);   head.h_stage_gids   = nullptr; }
            (void)cudaGetLastError();
            head.stage_pinned = false;
            head.h_stage_w_i8 = new int8_t[static_cast<size_t>(head.stage_cap) * static_cast<size_t>(H)];
            head.h_stage_scales = new float[static_cast<size_t>(head.stage_cap)];
            head.h_stage_gids = new int32_t[static_cast<size_t>(head.stage_cap)];
        }

        // 4. Seed static core and upload to GPU.
        const int resolved_core = nemochonk_mtp_nanospec_env_core(head.cap);
        head.seed_static_core(stream, resolved_core);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        head.release();
        throw;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double vram_mib = static_cast<double>(head.gpu_vram_bytes()) / (1024.0 * 1024.0);
    const double host_mib = static_cast<double>(head.h_w_i8.size() + head.h_scales.size() * sizeof(float))
                          / (1024.0 * 1024.0);
    std::fprintf(stderr,
                 "[NemoChonkNanoSpec] Built MTP sub-vocab INT8 head (vocab=%d, cap=%d, core=%d, H=%d): "
                 "%.2f MiB VRAM, %.1f MiB Host shadow in %.2fs\n",
                 head.vocab_size, head.cap, head.static_core_count, head.hidden_size,
                 vram_mib, host_mib, secs);
    return true;
}

void launch_nemochonk_mtp_nanospec_argmax(
    const float* x_f32,
    const NemoChonkMtpNanoSpec& head,
    float* d_scratch_f32,
    int32_t* d_out_tok_i32,
    cudaStream_t stream)
{
    if (!head.valid() || x_f32 == nullptr || d_scratch_f32 == nullptr || d_out_tok_i32 == nullptr) {
        throw std::runtime_error("launch_nemochonk_mtp_nanospec_argmax: invalid argument or uninitialized head");
    }
    const int H = head.hidden_size;
    if ((H & 15) != 0) {
        throw std::runtime_error("launch_nemochonk_mtp_nanospec_argmax: hidden_size must be a multiple of 16");
    }

    const int active = head.active_count;
    const int num_blocks = std::max(1, (active + 15) / 16);

    const size_t x_i8_floats = ((static_cast<size_t>(H) + 15ULL) & ~15ULL) >> 2;
    const size_t blk_floats = static_cast<size_t>((num_blocks + 3) & ~3);

    float*   d_x_scale  = d_scratch_f32;
    int8_t*  d_x_i8     = reinterpret_cast<int8_t*>(d_x_scale + 4);
    float*   d_blk_vals = reinterpret_cast<float*>(d_x_scale + 4 + x_i8_floats);
    int32_t* d_blk_gids = reinterpret_cast<int32_t*>(d_blk_vals + blk_floats);

    nemochonk_nanospec_quant_x_kernel<<<1, 256, 0, stream>>>(x_f32, d_x_i8, d_x_scale, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    nemochonk_nanospec_gemv_tile_argmax_kernel<<<num_blocks, 256, 0, stream>>>(
        d_x_i8, d_x_scale, head.d_w_i8, head.d_scales, head.d_active_to_global,
        d_blk_vals, d_blk_gids, active, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    nemochonk_nanospec_argmax_stage2_kernel<<<1, 256, 0, stream>>>(
        d_blk_vals, d_blk_gids, d_out_tok_i32, num_blocks);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// Portable Online-Softmax Argmax+Prob (MXFP8, BF16), Vocab EMA & Sparse MXFP4 W2
// ============================================================================

namespace {

__device__ __forceinline__ uint32_t nc_warp_ballot32(bool pred) {
#if defined(__HIP_PLATFORM_AMD__)
    const uint64_t m = __ballot(pred);
    return (warpSize == 64 && (threadIdx.x & 32))
        ? static_cast<uint32_t>(m >> 32)
        : static_cast<uint32_t>(m & 0xFFFFFFFFull);
#else
    return __ballot_sync(0xFFFFFFFFu, pred);
#endif
}

__device__ __forceinline__ float nc_shfl32(float v, int src_lane) {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane, 32);
#endif
}

__device__ __forceinline__ float nc_warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ void nc_online_lse_merge(
    float& bv, int32_t& bi, float& bl,
    float v, int32_t idx, float l)
{
    if (l <= 0.0f) return;
    if (bl <= 0.0f) {
        bv = v; bi = idx; bl = l;
        return;
    }
    if (v > bv) {
        bl = bl * __expf(bv - v) + l;
        bv = v;
        bi = idx;
    } else if (v == bv) {
        bl += l;
        if (idx < bi) bi = idx;
    } else {
        bl += l * __expf(v - bv);
    }
}

__global__ __launch_bounds__(128)
void mxfp8_gemv_argmax_prob_stage1_kernel(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_ue8m0,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ d_row_ids,
    float* __restrict__ block_max_val,
    int32_t* __restrict__ block_max_idx,
    float* __restrict__ block_sumexp,
    int num_rows,
    int K,
    const int32_t* __restrict__ d_early_stop = nullptr,
    bool mask_reserved_992_995 = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_r = blockIdx.x * 4 + warp;

    float val = -3.402823466e+38f;
    int32_t row_id = 0x7FFFFFFF;
    if (local_r < num_rows) {
        const int32_t cand_id = (d_row_ids != nullptr) ? d_row_ids[local_r] : local_r;
        if (!(mask_reserved_992_995 && cand_id >= 992 && cand_id <= 995)) {
            row_id = cand_id;
            const int n16 = K >> 4;
            const int ng = K >> 5;
            const uint4* w_row16 = reinterpret_cast<const uint4*>(W_fp8 + size_t(row_id) * size_t(K));
            const uint8_t* s_row = W_ue8m0 + size_t(row_id) * size_t(ng);
            float acc = 0.0f;
            for (int g16 = lane; g16 < n16; g16 += 32) {
                const uint4 w_vec = w_row16[g16];
                const float sc = nemochonk_ue8m0_to_f32(s_row[g16 >> 1]);
                acc = fmaf(mxfp8_16_dot_f32(w_vec, x_f32 + (g16 << 4)), sc, acc);
            }
            val = nc_warp_sum32(acc);
        }
    }

    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0) {
        s_v[warp] = val;
        s_i[warp] = row_id;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = -3.402823466e+38f;
        int32_t bi = 0x7FFFFFFF;
        float bl = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (s_i[j] != 0x7FFFFFFF) {
                nc_online_lse_merge(bv, bi, bl, s_v[j], s_i[j], 1.0f);
            }
        }
        block_max_val[blockIdx.x] = bv;
        block_max_idx[blockIdx.x] = bi;
        block_sumexp[blockIdx.x]  = bl;
    }
}

__global__ __launch_bounds__(128)
void bf16_gemv_argmax_prob_stage1_kernel(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ d_row_ids,
    float* __restrict__ block_max_val,
    int32_t* __restrict__ block_max_idx,
    float* __restrict__ block_sumexp,
    int num_rows,
    int K,
    const int32_t* __restrict__ d_early_stop = nullptr,
    bool mask_reserved_992_995 = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_r = blockIdx.x * 4 + warp;

    float val = -3.402823466e+38f;
    int32_t row_id = 0x7FFFFFFF;
    if (local_r < num_rows) {
        const int32_t cand_id = (d_row_ids != nullptr) ? d_row_ids[local_r] : local_r;
        if (!(mask_reserved_992_995 && cand_id >= 992 && cand_id <= 995)) {
            row_id = cand_id;
            const uint16_t* w_row = W_bf16 + size_t(row_id) * size_t(K);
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
            val = nc_warp_sum32(acc);
        }
    }

    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0) {
        s_v[warp] = val;
        s_i[warp] = row_id;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = -3.402823466e+38f;
        int32_t bi = 0x7FFFFFFF;
        float bl = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (s_i[j] != 0x7FFFFFFF) {
                nc_online_lse_merge(bv, bi, bl, s_v[j], s_i[j], 1.0f);
            }
        }
        block_max_val[blockIdx.x] = bv;
        block_max_idx[blockIdx.x] = bi;
        block_sumexp[blockIdx.x]  = bl;
    }
}

__global__ __launch_bounds__(256)
void argmax_prob_reduce_blocks_kernel(
    const float* __restrict__ vals,
    const int32_t* __restrict__ idxs,
    const float* __restrict__ sumexp,
    int32_t* __restrict__ out_argmax,
    float* __restrict__ out_prob,
    int nblocks,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int tid = threadIdx.x;
    float bv = -3.402823466e+38f;
    int32_t bi = 0x7FFFFFFF;
    float bl = 0.0f;
    for (int i = tid; i < nblocks; i += 256) {
        nc_online_lse_merge(bv, bi, bl, vals[i], idxs[i], sumexp[i]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov   = __shfl_down_sync(0xFFFFFFFFu, bv, off, 32);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off, 32);
        const float ol   = __shfl_down_sync(0xFFFFFFFFu, bl, off, 32);
        nc_online_lse_merge(bv, bi, bl, ov, oi, ol);
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ float sl[8];
    if ((tid & 31) == 0) {
        sv[tid >> 5] = bv;
        si[tid >> 5] = bi;
        sl[tid >> 5] = bl;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = -3.402823466e+38f;
        int32_t fi = 0x7FFFFFFF;
        float fl = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            nc_online_lse_merge(fv, fi, fl, sv[w], si[w], sl[w]);
        }
        *out_argmax = (fi == 0x7FFFFFFF) ? 0 : fi;
        if (out_prob != nullptr) {
            *out_prob = (fl > 0.0f && isfinite(fl)) ? (1.0f / fl) : 0.0f;
        }
    }
}

static constexpr int VOCAB_EMA_MAX_BLOCKS = 256;
static constexpr int VOCAB_EMA_MAX_BATCH  = 8;

__device__ __forceinline__ void vocab_ema_lse_merge(float& m, float& s, float om, float os) {
    if (os <= 0.0f) return;
    if (s <= 0.0f) {
        m = om;
        s = os;
        return;
    }
    if (om > m) {
        s = s * __expf(m - om) + os;
        m = om;
    } else {
        s += os * __expf(om - m);
    }
}

__global__ __launch_bounds__(256)
void vocab_softmax_stats_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ block_max,
    float* __restrict__ block_sum,
    int V,
    int n_blocks)
{
    const int b = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + static_cast<size_t>(r) * static_cast<size_t>(V);

    float m = -3.402823466e+38f;
    float s = 0.0f;
    if ((V & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
        const int V4 = V >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int stride = n_blocks * 256;
        for (int i = b * 256 + tid; i < V4; i += stride) {
            const float4 v = row4[i];
            const float mx = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            const float su = __expf(v.x - mx) + __expf(v.y - mx) + __expf(v.z - mx) + __expf(v.w - mx);
            vocab_ema_lse_merge(m, s, mx, su);
        }
    } else {
        const int stride = n_blocks * 256;
        for (int i = b * 256 + tid; i < V; i += stride) {
            vocab_ema_lse_merge(m, s, row[i], 1.0f);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_down_sync(0xFFFFFFFFu, m, off, 32);
        const float os = __shfl_down_sync(0xFFFFFFFFu, s, off, 32);
        vocab_ema_lse_merge(m, s, om, os);
    }

    __shared__ float sm[8];
    __shared__ float ss[8];
    if (lane == 0) {
        sm[warp] = m;
        ss[warp] = s;
    }
    __syncthreads();

    if (tid == 0) {
        float fm = -3.402823466e+38f;
        float fs = 0.0f;
        for (int w = 0; w < 8; ++w) {
            vocab_ema_lse_merge(fm, fs, sm[w], ss[w]);
        }
        block_max[r * n_blocks + b] = fm;
        block_sum[r * n_blocks + b] = fs;
    }
}

__global__ __launch_bounds__(256)
void vocab_softmax_stats_stage2_kernel(
    const float* __restrict__ block_max,
    const float* __restrict__ block_sum,
    float* __restrict__ row_max,
    float* __restrict__ row_inv_sum,
    int n_blocks)
{
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m = -3.402823466e+38f;
    float s = 0.0f;
    for (int i = tid; i < n_blocks; i += 256) {
        vocab_ema_lse_merge(m, s, block_max[r * n_blocks + i], block_sum[r * n_blocks + i]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_down_sync(0xFFFFFFFFu, m, off, 32);
        const float os = __shfl_down_sync(0xFFFFFFFFu, s, off, 32);
        vocab_ema_lse_merge(m, s, om, os);
    }

    __shared__ float sm[8];
    __shared__ float ss[8];
    if (lane == 0) {
        sm[warp] = m;
        ss[warp] = s;
    }
    __syncthreads();

    if (tid == 0) {
        float fm = -3.402823466e+38f;
        float fs = 0.0f;
        for (int w = 0; w < 8; ++w) {
            vocab_ema_lse_merge(fm, fs, sm[w], ss[w]);
        }
        row_max[r] = fm;
        row_inv_sum[r] = (fs > 0.0f && isfinite(fs)) ? (1.0f / fs) : 0.0f;
    }
}

__global__ __launch_bounds__(256)
void vocab_softmax_ema_apply_kernel(
    const float* __restrict__ logits,
    float* __restrict__ ema,
    const float* __restrict__ row_max,
    const float* __restrict__ row_inv_sum,
    int n_rows,
    int V,
    float decay,
    float decay_pow_m)
{
    __shared__ float s_max[VOCAB_EMA_MAX_BATCH];
    __shared__ float s_inv[VOCAB_EMA_MAX_BATCH];
    if (threadIdx.x < n_rows) {
        s_max[threadIdx.x] = row_max[threadIdx.x];
        s_inv[threadIdx.x] = row_inv_sum[threadIdx.x];
    }
    __syncthreads();

    const int tid = blockIdx.x * 256 + threadIdx.x;
    const int stride = gridDim.x * 256;
    if ((V & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(ema) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u) {
        const int V4 = V >> 2;
        float4* ema4 = reinterpret_cast<float4*>(ema);
        const float4* log4 = reinterpret_cast<const float4*>(logits);
        for (int i = tid; i < V4; i += stride) {
            float4 e = ema4[i];
            e.x *= decay_pow_m;
            e.y *= decay_pow_m;
            e.z *= decay_pow_m;
            e.w *= decay_pow_m;
            float w = 1.0f;
            for (int r = n_rows - 1; r >= 0; --r) {
                const float4 l = log4[static_cast<size_t>(r) * static_cast<size_t>(V4) + i];
                const float rm = s_max[r];
                const float sc = w * s_inv[r];
                e.x = fmaf(sc, __expf(l.x - rm), e.x);
                e.y = fmaf(sc, __expf(l.y - rm), e.y);
                e.z = fmaf(sc, __expf(l.z - rm), e.z);
                e.w = fmaf(sc, __expf(l.w - rm), e.w);
                w *= decay;
            }
            ema4[i] = e;
        }
    } else {
        for (int i = tid; i < V; i += stride) {
            float e = ema[i] * decay_pow_m;
            float w = 1.0f;
            for (int r = n_rows - 1; r >= 0; --r) {
                const float l = logits[static_cast<size_t>(r) * static_cast<size_t>(V) + i];
                e = fmaf(w * s_inv[r], __expf(l - s_max[r]), e);
                w *= decay;
            }
            ema[i] = e;
        }
    }
}

// Transpose MXFP4 W2 nibbles [L, FF/2] -> column-major [FF, L/2] in 32x32 byte-pair tiles (64 rows x 64 cols).
// Each thread block handles 32 row-pairs (64 rows) x 32 col-pairs (64 cols) with coalesced reads and writes!
__global__ __launch_bounds__(256)
void mxfp4_w2_transpose_q_kernel(
    const uint8_t* __restrict__ src_q, // [L, FF/2]
    uint8_t* __restrict__ dst_q,       // [FF, L/2]
    int L,
    int FF)
{
    // Tile covers 32 rows (16 row-pairs) x 32 cols (16 col-pairs) -> 16x16 = 256 threads
    __shared__ uint8_t s_lo[32][33]; // [row_in_tile][col_pair] = lo nibble (even col)
    __shared__ uint8_t s_hi[32][33]; // [row_in_tile][col_pair] = hi nibble (odd col)

    const int r_base = blockIdx.y * 32;
    const int c_base = blockIdx.x * 32; // col index (even)
    const int tid = threadIdx.x;
    const int ty = tid >> 4; // 0..15
    const int tx = tid & 15; // 0..15 (col_pair in 0..15 -> 32 cols)

    const int src_stride = FF >> 1;
    const int dst_stride = L >> 1;
    const int cp = (c_base >> 1) + tx;

    // Load 2 rows per thread (32 rows x 16 col-pairs = 512 bytes)
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r_loc = ty + pass * 16;
        const int r_glb = r_base + r_loc;
        uint8_t b = 0;
        if (r_glb < L && cp < src_stride) {
            b = src_q[size_t(r_glb) * size_t(src_stride) + size_t(cp)];
        }
        s_lo[r_loc][tx] = b & 0x0Fu;
        s_hi[r_loc][tx] = b >> 4;
    }
    __syncthreads();

    // Write 2 columns per thread (even & odd col of col-pair `ty`) across 16 row-pairs `tx`
    const int rb_glb = (r_base >> 1) + tx;
    const int c_even = c_base + ty * 2;
    const int c_odd  = c_even + 1;
    if (rb_glb < dst_stride) {
        if (c_even < FF) {
            const uint8_t n0 = s_lo[tx * 2 + 0][ty];
            const uint8_t n1 = s_lo[tx * 2 + 1][ty];
            dst_q[size_t(c_even) * size_t(dst_stride) + size_t(rb_glb)] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
        if (c_odd < FF) {
            const uint8_t n0 = s_hi[tx * 2 + 0][ty];
            const uint8_t n1 = s_hi[tx * 2 + 1][ty];
            dst_q[size_t(c_odd) * size_t(dst_stride) + size_t(rb_glb)] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
    }
}

__global__ __launch_bounds__(256)
void mxfp4_w2_transpose_s_kernel(
    const uint8_t* __restrict__ src_s, // [L, FF/32]
    uint8_t* __restrict__ dst_s,       // [FF/32, L]
    int L,
    int ng)
{
    const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    const size_t tot = size_t(L) * size_t(ng);
    if (idx >= tot) return;
    const int g = int(idx / size_t(L));
    const int r = int(idx - size_t(g) * size_t(L));
    dst_s[idx] = src_s[size_t(r) * size_t(ng) + size_t(g)];
}

__global__ __launch_bounds__(256)
void mxfp4_w2_col_dequant_bf16_kernel(
    const uint8_t* __restrict__ w2_q_col, // [FF, L/2]
    const uint8_t* __restrict__ w2_s_col, // [FF/32, L]
    uint16_t* __restrict__ dst_bf16,      // [L, FF]
    int L,
    int FF)
{
    const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    const size_t tot = size_t(L) * size_t(FF);
    if (idx >= tot) return;
    const int r = int(idx / size_t(FF));
    const int j = int(idx - size_t(r) * size_t(FF));
    const uint8_t b = w2_q_col[size_t(j) * size_t(L >> 1) + size_t(r >> 1)];
    const uint32_t nib = (r & 1) ? (static_cast<uint32_t>(b) >> 4) : (static_cast<uint32_t>(b) & 0x0Fu);
    const float wv = static_cast<float>(kE2M1x2[nib]) * (nemochonk_ue8m0_to_f32(w2_s_col[size_t(j >> 5) * size_t(L) + size_t(r)]) * 0.5f);
    dst_bf16[idx] = nemochonk_f32_to_bf16_bits(wv);
}

// 86%-Sparse Column-Major MXFP4 W2 Part Kernel (M=1, portable CUDA + AMD Wave32/64).
// Grid: dim3(n_row_chunks * nc, max_k), Block: 256 (8 logical 32-lane warps).
// Reads ONLY columns j where inter_f32[k_idx, j] != 0.0f (~14% of columns!).
template <bool PROBE_SPARSITY>
__global__ __launch_bounds__(256)
void mxfp4_moe_w2_sparse_m1_part_kernel(
    const Mxfp4MoeM1Desc* __restrict__ d_desc,
    const int32_t* __restrict__ d_num_active,
    const float* __restrict__ inter_f32,
    float* __restrict__ d_part, // [max_k * nc, L]
    int max_k,
    int L,
    int FF,
    int nc,
    uint64_t* __restrict__ d_sparsity_counters)
{
    const int k_idx = blockIdx.y;
    const int num_active = min(*d_num_active, max_k);
    if (k_idx >= num_active) return;

    __shared__ float s_lut[16];
    __shared__ float s_part[8][256];
    if (threadIdx.x < 16) {
        s_lut[threadIdx.x] = nemochonk_fp4_e2m1_to_f32(static_cast<uint32_t>(threadIdx.x));
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5; // 0..7
    const int q = blockIdx.x / nc;
    const int c = blockIdx.x - q * nc;

    const int ng = FF >> 5;
    const int g_per_c = (ng + nc - 1) / nc;
    const int g_begin = c * g_per_c;
    const int g_end   = min(ng, g_begin + g_per_c);

    const uint8_t* w2_q_col = d_desc->w2_q[k_idx];
    const uint8_t* w2_s_col = d_desc->w2_s[k_idx];
    const float* h_k = inter_f32 + size_t(k_idx) * size_t(FF);

    const int r0 = q * 256 + lane * 8;
    const bool valid_r = (r0 < L);
    const size_t col_bytes = size_t(L >> 1);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t loc_tot_e = 0u, loc_zero_e = 0u, loc_tot_g = 0u, loc_zero_g = 0u;

    for (int g = g_begin + warp; g < g_end; g += 8) {
        const float hv = h_k[size_t(g) * 32u + size_t(lane)];
        uint32_t mask = nc_warp_ballot32(hv != 0.0f);
        if constexpr (PROBE_SPARSITY) {
            if (q == 0 && lane == 0) {
                loc_tot_e += 32u;
                loc_zero_e += 32u - static_cast<uint32_t>(__popc(mask));
                loc_tot_g += 1u;
                loc_zero_g += (mask == 0u) ? 1u : 0u;
            }
        }
        if (mask == 0u) continue;

        uint64_t e8 = 0ull;
        if (valid_r) {
            e8 = *reinterpret_cast<const uint64_t*>(w2_s_col + size_t(g) * size_t(L) + size_t(r0));
        }

        float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        while (mask) {
            const int j_in_g = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float hj = nc_shfl32(hv, j_in_g);
            if (valid_r) {
                const int col_j = (g << 5) + j_in_g;
                const uint32_t v = *reinterpret_cast<const uint32_t*>(
                    w2_q_col + size_t(col_j) * col_bytes + size_t(r0 >> 1));
                g_acc[0] = fmaf(hj, s_lut[(v      ) & 15u], g_acc[0]);
                g_acc[1] = fmaf(hj, s_lut[(v >>  4) & 15u], g_acc[1]);
                g_acc[2] = fmaf(hj, s_lut[(v >>  8) & 15u], g_acc[2]);
                g_acc[3] = fmaf(hj, s_lut[(v >> 12) & 15u], g_acc[3]);
                g_acc[4] = fmaf(hj, s_lut[(v >> 16) & 15u], g_acc[4]);
                g_acc[5] = fmaf(hj, s_lut[(v >> 20) & 15u], g_acc[5]);
                g_acc[6] = fmaf(hj, s_lut[(v >> 24) & 15u], g_acc[6]);
                g_acc[7] = fmaf(hj, s_lut[(v >> 28) & 15u], g_acc[7]);
            }
        }
        if (valid_r) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float sc = nemochonk_ue8m0_to_f32(static_cast<uint8_t>((e8 >> (8 * i)) & 255u));
                acc[i] = fmaf(g_acc[i], sc, acc[i]);
            }
        }
    }

    if constexpr (PROBE_SPARSITY) {
        if (q == 0 && lane == 0 && d_sparsity_counters != nullptr && loc_tot_g > 0u) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&d_sparsity_counters[0]), static_cast<unsigned long long>(loc_tot_e));
            atomicAdd(reinterpret_cast<unsigned long long*>(&d_sparsity_counters[1]), static_cast<unsigned long long>(loc_zero_e));
            atomicAdd(reinterpret_cast<unsigned long long*>(&d_sparsity_counters[2]), static_cast<unsigned long long>(loc_tot_g));
            atomicAdd(reinterpret_cast<unsigned long long*>(&d_sparsity_counters[3]), static_cast<unsigned long long>(loc_zero_g));
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_part[warp][lane * 8 + i] = acc[i];
    }
    __syncthreads();

    const int r = q * 256 + threadIdx.x;
    if (r < L) {
        float v = 0.0f;
#pragma unroll
        for (int wk = 0; wk < 8; ++wk) {
            v += s_part[wk][threadIdx.x];
        }
        d_part[(size_t(k_idx) * size_t(nc) + size_t(c)) * size_t(L) + size_t(r)] = v;
    }
}

__global__ __launch_bounds__(256)
void mxfp4_moe_w2_sparse_m1_reduce_kernel(
    const Mxfp4MoeM1Desc* __restrict__ d_desc,
    const int32_t* __restrict__ d_num_active,
    const float* __restrict__ d_part,
    float* __restrict__ y_out_f32,
    int max_k,
    int L,
    int nc,
    bool add_to_y)
{
    const int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= L) return;
    const int num_active = min(*d_num_active, max_k);
    float total = 0.0f;
    for (int k_idx = 0; k_idx < num_active; ++k_idx) {
        float k_sum = 0.0f;
        const size_t base = size_t(k_idx) * size_t(nc);
        for (int c = 0; c < nc; ++c) {
            k_sum += d_part[(base + size_t(c)) * size_t(L) + size_t(r)];
        }
        total = fmaf(d_desc->w[k_idx], k_sum, total);
    }
    if (add_to_y) y_out_f32[r] += total;
    else          y_out_f32[r]  = total;
}

// 86%-Sparse Column-Major MXFP4 W2 Grouped Kernel for M > 1 (small tok_count < max_tok_for_direct).
// Grid: dim3(n_row_chunks * nc, num_experts), Block: 256 (8 logical 32-lane warps).
// Loops over tokens `t` assigned to expert `e`, skipping exact 0.0f columns per token, and atomicAdds
// weighted partial sums into y_out_f32[tok_slot, r].
__global__ __launch_bounds__(256)
void mxfp4_moe_w2_sparse_grouped_kernel(
    const Mxfp4MoeExpertDesc* __restrict__ d_experts,
    int num_experts,
    const int32_t* __restrict__ d_sorted_slots,
    const float* __restrict__ d_sorted_weights,
    const float* __restrict__ inter_f32,
    float* __restrict__ y_out_f32,
    int L,
    int FF,
    int nc,
    int max_tok_for_direct)
{
    const int e = blockIdx.y;
    if (e >= num_experts) return;
    const Mxfp4MoeExpertDesc desc = d_experts[e];
    if (desc.tok_count <= 0) return;
    if (max_tok_for_direct > 0 && desc.tok_count >= max_tok_for_direct) return;

    __shared__ float s_lut[16];
    __shared__ float s_part[8][256];
    if (threadIdx.x < 16) {
        s_lut[threadIdx.x] = nemochonk_fp4_e2m1_to_f32(static_cast<uint32_t>(threadIdx.x));
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int q = blockIdx.x / nc;
    const int c = blockIdx.x - q * nc;

    const int ng = FF >> 5;
    const int g_per_c = (ng + nc - 1) / nc;
    const int g_begin = c * g_per_c;
    const int g_end   = min(ng, g_begin + g_per_c);

    const uint8_t* w2_q_col = desc.w2_q;
    const uint8_t* w2_s_col = desc.w2_s;
    const int r0 = q * 256 + lane * 8;
    const bool valid_r = (r0 < L);
    const size_t col_bytes = size_t(L >> 1);
    const int r_out = q * 256 + threadIdx.x;

    for (int t = 0; t < desc.tok_count; ++t) {
        const int pair_idx = desc.tok_start + t;
        const float* h_p = inter_f32 + size_t(pair_idx) * size_t(FF);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int g = g_begin + warp; g < g_end; g += 8) {
            const float hv = h_p[size_t(g) * 32u + size_t(lane)];
            uint32_t mask = nc_warp_ballot32(hv != 0.0f);
            if (mask == 0u) continue;

            uint64_t e8 = 0ull;
            if (valid_r) {
                e8 = *reinterpret_cast<const uint64_t*>(w2_s_col + size_t(g) * size_t(L) + size_t(r0));
            }
            float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            while (mask) {
                const int j_in_g = __ffs(mask) - 1;
                mask &= mask - 1u;
                const float hj = nc_shfl32(hv, j_in_g);
                if (valid_r) {
                    const int col_j = (g << 5) + j_in_g;
                    const uint32_t v = *reinterpret_cast<const uint32_t*>(
                        w2_q_col + size_t(col_j) * col_bytes + size_t(r0 >> 1));
                    g_acc[0] = fmaf(hj, s_lut[(v      ) & 15u], g_acc[0]);
                    g_acc[1] = fmaf(hj, s_lut[(v >>  4) & 15u], g_acc[1]);
                    g_acc[2] = fmaf(hj, s_lut[(v >>  8) & 15u], g_acc[2]);
                    g_acc[3] = fmaf(hj, s_lut[(v >> 12) & 15u], g_acc[3]);
                    g_acc[4] = fmaf(hj, s_lut[(v >> 16) & 15u], g_acc[4]);
                    g_acc[5] = fmaf(hj, s_lut[(v >> 20) & 15u], g_acc[5]);
                    g_acc[6] = fmaf(hj, s_lut[(v >> 24) & 15u], g_acc[6]);
                    g_acc[7] = fmaf(hj, s_lut[(v >> 28) & 15u], g_acc[7]);
                }
            }
            if (valid_r) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float sc = nemochonk_ue8m0_to_f32(static_cast<uint8_t>((e8 >> (8 * i)) & 255u));
                    acc[i] = fmaf(g_acc[i], sc, acc[i]);
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_part[warp][lane * 8 + i] = acc[i];
        }
        __syncthreads();

        if (r_out < L) {
            float v = 0.0f;
#pragma unroll
            for (int wk = 0; wk < 8; ++wk) {
                v += s_part[wk][threadIdx.x];
            }
            const int tok = d_sorted_slots[pair_idx];
            const float w = d_sorted_weights[pair_idx];
            atomicAdd(&y_out_f32[size_t(tok) * size_t(L) + size_t(r_out)], w * v);
        }
        __syncthreads();
    }
}

} // namespace

void launch_mxfp8_gemv_argmax_prob_f32(
    const uint8_t* W_fp8,
    const uint8_t* W_ue8m0,
    const float* x_f32,
    float* d_scratch,
    int32_t* d_argmax_out,
    float* d_prob_out,
    int N,
    int K,
    cudaStream_t stream,
    const int32_t* d_row_ids,
    int num_rows,
    const int32_t* d_early_stop,
    bool mask_reserved_992_995)
{
    const int rows_eff = (d_row_ids != nullptr && num_rows > 0) ? num_rows : N;
    if (rows_eff <= 0 || K <= 0) return;
    if ((K & 31) != 0) {
        throw std::invalid_argument("launch_mxfp8_gemv_argmax_prob_f32: K must be a multiple of 32");
    }
    const int blocks = (rows_eff + 3) / 4;
    float* b_vals = d_scratch;
    int32_t* b_idxs = reinterpret_cast<int32_t*>(d_scratch + blocks);
    float* b_sumexp = d_scratch + 2 * blocks;
    mxfp8_gemv_argmax_prob_stage1_kernel<<<blocks, 128, 0, stream>>>(
        W_fp8, W_ue8m0, x_f32, d_row_ids, b_vals, b_idxs, b_sumexp, rows_eff, K, d_early_stop,
        mask_reserved_992_995 && (N > 995));
    HF_CUDA_CHECK(cudaPeekAtLastError());
    argmax_prob_reduce_blocks_kernel<<<1, 256, 0, stream>>>(
        b_vals, b_idxs, b_sumexp, d_argmax_out, d_prob_out, blocks, d_early_stop);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_bf16_gemv_argmax_prob_f32(
    const uint16_t* W_bf16,
    const float* x_f32,
    float* d_scratch,
    int32_t* d_argmax_out,
    float* d_prob_out,
    int N,
    int K,
    cudaStream_t stream,
    const int32_t* d_row_ids,
    int num_rows,
    const int32_t* d_early_stop,
    bool mask_reserved_992_995)
{
    const int rows_eff = (d_row_ids != nullptr && num_rows > 0) ? num_rows : N;
    if (rows_eff <= 0 || K <= 0) return;
    const int blocks = (rows_eff + 3) / 4;
    float* b_vals = d_scratch;
    int32_t* b_idxs = reinterpret_cast<int32_t*>(d_scratch + blocks);
    float* b_sumexp = d_scratch + 2 * blocks;
    bf16_gemv_argmax_prob_stage1_kernel<<<blocks, 128, 0, stream>>>(
        W_bf16, x_f32, d_row_ids, b_vals, b_idxs, b_sumexp, rows_eff, K, d_early_stop,
        mask_reserved_992_995 && (N > 995));
    HF_CUDA_CHECK(cudaPeekAtLastError());
    argmax_prob_reduce_blocks_kernel<<<1, 256, 0, stream>>>(
        b_vals, b_idxs, b_sumexp, d_argmax_out, d_prob_out, blocks, d_early_stop);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_vocab_softmax_ema_f32(
    const float* d_logits,
    float* d_ema,
    int n_rows,
    int V,
    float decay,
    cudaStream_t stream,
    float* d_scratch)
{
    if (!d_logits || !d_ema || n_rows <= 0 || V <= 0) return;

    float* ws = d_scratch;
    if (ws == nullptr) {
        static float* s_ema_ws = nullptr;
        if (s_ema_ws == nullptr) {
            constexpr size_t ws_floats = size_t(VOCAB_EMA_MAX_BATCH) * size_t(2 * VOCAB_EMA_MAX_BLOCKS + 2);
            HF_CUDA_CHECK(cudaMalloc(&s_ema_ws, ws_floats * sizeof(float)));
        }
        ws = s_ema_ws;
    }

    const int n_blocks = std::max(1, std::min(VOCAB_EMA_MAX_BLOCKS, (V + 1023) / 1024));
    const int apply_blocks = ((V & 3) == 0)
        ? std::max(1, std::min(512, ((V >> 2) + 255) / 256))
        : std::max(1, std::min(512, (V + 255) / 256));

    for (int off = 0; off < n_rows; off += VOCAB_EMA_MAX_BATCH) {
        const int bm = std::min(VOCAB_EMA_MAX_BATCH, n_rows - off);
        const float* log_slice = d_logits + size_t(off) * size_t(V);
        float* b_max   = ws;
        float* b_sum   = b_max + size_t(bm) * size_t(n_blocks);
        float* r_max   = b_sum + size_t(bm) * size_t(n_blocks);
        float* r_inv   = r_max + size_t(bm);

        vocab_softmax_stats_stage1_kernel<<<dim3(n_blocks, bm), 256, 0, stream>>>(
            log_slice, b_max, b_sum, V, n_blocks);
        vocab_softmax_stats_stage2_kernel<<<bm, 256, 0, stream>>>(
            b_max, b_sum, r_max, r_inv, n_blocks);
        float d_pow = 1.0f;
        for (int i = 0; i < bm; ++i) d_pow *= decay;
        vocab_softmax_ema_apply_kernel<<<apply_blocks, 256, 0, stream>>>(
            log_slice, d_ema, r_max, r_inv, bm, V, decay, d_pow);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mxfp4_w2_transpose_gpu(
    const uint8_t* w2_q_row,
    const uint8_t* w2_s_row,
    uint8_t* w2_q_col,
    uint8_t* w2_s_col,
    int L,
    int FF,
    cudaStream_t stream)
{
    if (L <= 0 || FF <= 0) return;
    if ((L & 31) != 0 || (FF & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_w2_transpose_gpu: L and FF must be multiples of 32");
    }
    dim3 q_grid((FF + 31) / 32, (L + 31) / 32);
    mxfp4_w2_transpose_q_kernel<<<q_grid, 256, 0, stream>>>(w2_q_row, w2_q_col, L, FF);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const int ng = FF >> 5;
    const size_t tot_s = size_t(L) * size_t(ng);
    const int s_blocks = static_cast<int>((tot_s + 255ULL) / 256ULL);
    mxfp4_w2_transpose_s_kernel<<<s_blocks, 256, 0, stream>>>(w2_s_row, w2_s_col, L, ng);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mxfp4_w2_col_dequant_bf16(
    const uint8_t* w2_q_col,
    const uint8_t* w2_s_col,
    __nv_bfloat16* dst_bf16,
    int L,
    int FF,
    cudaStream_t stream)
{
    if (L <= 0 || FF <= 0) return;
    if ((L & 31) != 0 || (FF & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_w2_col_dequant_bf16: L and FF must be multiples of 32");
    }
    const size_t tot = size_t(L) * size_t(FF);
    const int blocks = static_cast<int>((tot + 255ULL) / 256ULL);
    mxfp4_w2_col_dequant_bf16_kernel<<<blocks, 256, 0, stream>>>(
        w2_q_col, w2_s_col, reinterpret_cast<uint16_t*>(dst_bf16), L, FF);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mxfp4_moe_w2_sparse_m1(
    const Mxfp4MoeM1Desc* d_desc,
    const int32_t* d_num_active,
    const float* inter_f32,
    float* d_part_f32,
    float* y_out_f32,
    int max_k,
    int L,
    int FF,
    cudaStream_t stream,
    bool add_to_y,
    uint64_t* d_sparsity_counters)
{
    if (max_k <= 0 || L <= 0 || FF <= 0) return;
    if ((L & 31) != 0 || (FF & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_moe_w2_sparse_m1: L and FF must be multiples of 32");
    }
    const int nc = (FF >= 1024) ? (FF / 1024) : 1;
    const int n_chunks = (L + 255) / 256;
    dim3 part_grid(n_chunks * nc, max_k);
    if (d_sparsity_counters != nullptr) {
        mxfp4_moe_w2_sparse_m1_part_kernel<true><<<part_grid, 256, 0, stream>>>(
            d_desc, d_num_active, inter_f32, d_part_f32, max_k, L, FF, nc, d_sparsity_counters);
    } else {
        mxfp4_moe_w2_sparse_m1_part_kernel<false><<<part_grid, 256, 0, stream>>>(
            d_desc, d_num_active, inter_f32, d_part_f32, max_k, L, FF, nc, nullptr);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    mxfp4_moe_w2_sparse_m1_reduce_kernel<<<n_chunks, 256, 0, stream>>>(
        d_desc, d_num_active, d_part_f32, y_out_f32, max_k, L, nc, add_to_y);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mxfp4_moe_w2_sparse_grouped(
    const Mxfp4MoeExpertDesc* d_experts,
    int num_experts,
    const int32_t* d_sorted_slots,
    const float* d_sorted_weights,
    const float* inter_f32,
    float* y_out_f32,
    int L,
    int FF,
    cudaStream_t stream,
    const Mxfp4MoeExpertDesc* h_experts,
    __nv_bfloat16* d_scratch_bf16,
    cublasHandle_t cublas)
{
    if (num_experts <= 0 || L <= 0 || FF <= 0) return;
    if ((L & 31) != 0 || (FF & 31) != 0) {
        throw std::invalid_argument("launch_mxfp4_moe_w2_sparse_grouped: L and FF must be multiples of 32");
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
        const int nc = (FF >= 1024) ? (FF / 1024) : 1;
        const int n_chunks = (L + 255) / 256;
        dim3 grid(n_chunks * nc, num_experts);
        mxfp4_moe_w2_sparse_grouped_kernel<<<grid, 256, 0, stream>>>(
            d_experts, num_experts, d_sorted_slots, d_sorted_weights,
            inter_f32, y_out_f32, L, FF, nc, direct_cap);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }

    if (use_cublas) {
        NEMO_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        __nv_bfloat16* w_bf16 = d_scratch_bf16;
        __nv_bfloat16* x_bf16 = d_scratch_bf16 + size_t(L) * size_t(FF);
        for (int e = 0; e < num_experts; ++e) {
            const auto& ed = h_experts[e];
            if (ed.tok_count < 16) continue;
            launch_mxfp4_w2_col_dequant_bf16(ed.w2_q, ed.w2_s, w_bf16, L, FF, stream);
            const size_t x_elems = size_t(ed.tok_count) * size_t(FF);
            launch_f32_to_bf16(inter_f32 + size_t(ed.tok_start) * size_t(FF), x_bf16, x_elems, stream);
            float* y_tmp = reinterpret_cast<float*>(x_bf16 + ((x_elems + 15ULL) & ~15ULL));
            NEMO_CUBLAS_CHECK(cublasGemmEx(
                cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                L, ed.tok_count, FF,
                &alpha,
                w_bf16, CUDA_R_16BF, FF,
                x_bf16, CUDA_R_16BF, FF,
                &beta,
                y_tmp, CUDA_R_32F, L,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            const size_t y_elems = size_t(ed.tok_count) * size_t(L);
            scatter_add_weighted_f32_kernel<<<int((y_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                y_tmp, d_sorted_slots + ed.tok_start, d_sorted_weights + ed.tok_start,
                y_out_f32, ed.tok_count, L);
            HF_CUDA_CHECK(cudaPeekAtLastError());
        }
    }
}

} // namespace nemochonk
} // namespace hf
