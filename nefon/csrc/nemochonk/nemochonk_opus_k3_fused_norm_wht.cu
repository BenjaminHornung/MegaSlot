// ============================================================================
// Opus 5.6 Top-12 #11 (K3): Fused Wide-Residual + RMSNorm + suh + WHT-128
// Standalone RDNA3 (gfx1100, Wave32) HIP Translation Unit
// ============================================================================
// Sole translation unit defining and launching K3 kernels:
//   - opus_k3_fused_res_rmsnorm_wht128_fast_kernel<...>
//       Specialized zero-loop-bound fast path for dim=3072 (3 blocks/wave)
//       and dim=4096 (4 blocks/wave), R_RES in {1, 3, 4, 0=runtime},
//       FP32 / FP16 / BF16 streams, FP16 / BF16 coalesced uint4 outputs,
//       optional dual FP32 x_norm output, optional xsum row sum for K1.
//   - opus_k3_fused_res_rmsnorm_wht128_generic_kernel<...>
//       General path for any dim >= 128 && (dim % 128 == 0), any num_res >= 1,
//       any pointer alignment, and optional raw_read_weights mode.
//
// Design properties (gfx1100 Wave32, VOPD=0):
//   - 256 threads/CTA (8 x Wave32): 1 WHT-128 block per Wave32 per step.
//   - Exact in-register WHT-128 via ds_swizzle_b32 XOR shuffles (0 B LDS,
//     zero LDS bank conflicts, matches hf::wht128_warp_f32).
//   - Only 32 B LDS (s_red[8]) for cross-wave RMSNorm reduction (+ 32 B when
//     WRITE_XSUM == true). Read weights live in SGPRs.
//   - Coalesced uint4 (16 B = 8 FP16/BF16) global_store_b128 write via single
//     ds_swizzle_b32 (xor 1) lane-pair pack (256 B contiguous per wave).
//   - Target: 0 errors, 0 SGPR/VGPR spills, <= 64 VGPR (16 waves/SIMD!).
//
// Offline compile check (0% GPU):
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" hipcc
//     --offload-arch=gfx1100 -O3 -std=c++20 -mllvm -amdgpu-enable-vopd=0
//     -Inefon/include -S --cuda-device-only
//     nefon/csrc/nemochonk/nemochonk_opus_k3_fused_norm_wht.cu -o /tmp/k3.s
// ============================================================================

#include "nemochonk_opus_k3_fused_norm_wht.cuh"

#if NEFON_OPUS_K3_HAS_HIP

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace hf {
namespace nemochonk {
namespace opus_k3 {

namespace {

// ----------------------------------------------------------------------------
// Device Math & Wave32 Primitives (Zero LDS Bank Conflicts)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float k3_dev_sigmoid_safe(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + __expf(-x)))
                       : (__expf(x) / (1.0f + __expf(x)));
}

__device__ __forceinline__ uint32_t k3_ds_swizzle_xor_u32(uint32_t val, int mask) noexcept {
    switch (mask) {
        case 1:  return __builtin_amdgcn_ds_swizzle(val, 0x041Fu);
        case 2:  return __builtin_amdgcn_ds_swizzle(val, 0x081Fu);
        case 4:  return __builtin_amdgcn_ds_swizzle(val, 0x101Fu);
        case 8:  return __builtin_amdgcn_ds_swizzle(val, 0x201Fu);
        default: return __builtin_amdgcn_ds_swizzle(val, 0x401Fu); // mask == 16
    }
}

__device__ __forceinline__ float k3_ds_swizzle_xor_f32(float val, int mask) noexcept {
    const uint32_t r = k3_ds_swizzle_xor_u32(__builtin_bit_cast(uint32_t, val), mask);
    return __builtin_bit_cast(float, r);
}

__device__ __forceinline__ float k3_wave32_sum(float v) noexcept {
    v += k3_ds_swizzle_xor_f32(v, 1);
    v += k3_ds_swizzle_xor_f32(v, 2);
    v += k3_ds_swizzle_xor_f32(v, 4);
    v += k3_ds_swizzle_xor_f32(v, 8);
    v += k3_ds_swizzle_xor_f32(v, 16);
    return v;
}

__device__ __forceinline__ int32_t k3_ds_swizzle_xor_i32(int32_t val, int mask) noexcept {
    const uint32_t r = k3_ds_swizzle_xor_u32(__builtin_bit_cast(uint32_t, val), mask);
    return __builtin_bit_cast(int32_t, r);
}

// Order-independent Wave32 max / integer-sum butterflies (same xor pattern as k3_wave32_sum).
// fmaxf and integer + are commutative + associative, so these equal the legacy
// __shfl_xor_sync reductions of exl3_mr_wht_quant_row_i8_impl bit-for-bit.
__device__ __forceinline__ float k3_wave32_max(float v) noexcept {
    v = fmaxf(v, k3_ds_swizzle_xor_f32(v, 1));
    v = fmaxf(v, k3_ds_swizzle_xor_f32(v, 2));
    v = fmaxf(v, k3_ds_swizzle_xor_f32(v, 4));
    v = fmaxf(v, k3_ds_swizzle_xor_f32(v, 8));
    v = fmaxf(v, k3_ds_swizzle_xor_f32(v, 16));
    return v;
}

__device__ __forceinline__ int32_t k3_wave32_isum(int32_t v) noexcept {
    v += k3_ds_swizzle_xor_i32(v, 1);
    v += k3_ds_swizzle_xor_i32(v, 2);
    v += k3_ds_swizzle_xor_i32(v, 4);
    v += k3_ds_swizzle_xor_i32(v, 8);
    v += k3_ds_swizzle_xor_i32(v, 16);
    return v;
}

// Exact orthonormal WHT-128 across 1 Wave32 (4 contiguous floats per lane).
// Matches hf::wht128_warp_f32 & Opus 5.6 K3 butterfly order with 0 B LDS.
template <bool APPLY_FINAL_SCALE>
__device__ __forceinline__ void k3_wht128_wave32(
    float& v0, float& v1, float& v2, float& v3, int lane, float scale = 1.0f) noexcept
{
    // Stages 0 & 1 (strides 1, 2) inside thread registers.
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    float h0 = a0 + a2;
    float h1 = a1 + a3;
    float h2 = a0 - a2;
    float h3 = a1 - a3;

    // Stages 2..6 (strides 4, 8, 16, 32, 64) via Wave32 ds_swizzle XOR shuffles.
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool neg = (lane & mask) != 0;
        const float p0 = k3_ds_swizzle_xor_f32(h0, mask);
        const float p1 = k3_ds_swizzle_xor_f32(h1, mask);
        const float p2 = k3_ds_swizzle_xor_f32(h2, mask);
        const float p3 = k3_ds_swizzle_xor_f32(h3, mask);
        h0 = neg ? (p0 - h0) : (h0 + p0);
        h1 = neg ? (p1 - h1) : (h1 + p1);
        h2 = neg ? (p2 - h2) : (h2 + p2);
        h3 = neg ? (p3 - h3) : (h3 + p3);
    }

    if constexpr (APPLY_FINAL_SCALE) {
        v0 = h0 * scale;
        v1 = h1 * scale;
        v2 = h2 * scale;
        v3 = h3 * scale;
    } else {
        v0 = h0;
        v1 = h1;
        v2 = h2;
        v3 = h3;
    }
}

// ----------------------------------------------------------------------------
// Vectorized Load / Convert / Coalesced uint4 Store Helpers
// ----------------------------------------------------------------------------
template <K3Dtype STREAM_DT>
__device__ __forceinline__ float4 k3_load_stream_f4(const void* row_base, size_t elem_off) noexcept {
    if constexpr (STREAM_DT == K3Dtype::FP32) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(row_base) + elem_off);
    } else if constexpr (STREAM_DT == K3Dtype::FP16) {
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(row_base) + elem_off);
        const __half2 h0 = __builtin_bit_cast(__half2, raw.x);
        const __half2 h1 = __builtin_bit_cast(__half2, raw.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(row_base) + elem_off);
        const float f0 = __builtin_bit_cast(float, (raw.x & 0x0000FFFFu) << 16);
        const float f1 = __builtin_bit_cast(float, raw.x & 0xFFFF0000u);
        const float f2 = __builtin_bit_cast(float, (raw.y & 0x0000FFFFu) << 16);
        const float f3 = __builtin_bit_cast(float, raw.y & 0xFFFF0000u);
        return make_float4(f0, f1, f2, f3);
    }
}

__device__ __forceinline__ float k3_load_stream_scalar(
    const void* base, size_t idx, K3Dtype dt) noexcept
{
    if (dt == K3Dtype::FP32) {
        return static_cast<const float*>(base)[idx];
    }
    const uint16_t bits = static_cast<const uint16_t*>(base)[idx];
    if (dt == K3Dtype::FP16) {
        return __half2float(__ushort_as_half(bits));
    }
    return __builtin_bit_cast(float, static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float4 k3_load_suh_f4(const uint16_t* suh_f16, int col) noexcept {
    const uint2 raw = *reinterpret_cast<const uint2*>(suh_f16 + col);
    const float2 f0 = __half22float2(__builtin_bit_cast(__half2, raw.x));
    const float2 f1 = __half22float2(__builtin_bit_cast(__half2, raw.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Split-Plane FP24 (E8M15) device helpers (bit-for-bit match to nemochonk_kernels.cu:2030-2069).
__device__ __forceinline__ void k3_dev_fp32_to_fp24_rne(float v, uint16_t& hi, uint8_t& lo) noexcept {
    const uint32_t bits = __builtin_bit_cast(uint32_t, v);
    const bool is_special = ((bits & 0x7F800000u) == 0x7F800000u);
    const uint32_t lsb = (bits >> 8) & 1u;
    const uint32_t rb = is_special ? bits : (bits + 0x7Fu + lsb);
    const uint32_t safe = (!is_special && ((rb & 0x7F800000u) == 0x7F800000u))
                              ? ((bits & 0x80000000u) | 0x7F7FFF00u)
                              : rb;
    hi = static_cast<uint16_t>(safe >> 16);
    lo = static_cast<uint8_t>((safe >> 8) & 0xFFu);
}

__device__ __forceinline__ float k3_dev_fp24_to_fp32(uint16_t hi, uint8_t lo) noexcept {
    return __builtin_bit_cast(float, (static_cast<uint32_t>(hi) << 16) | (static_cast<uint32_t>(lo) << 8));
}

__device__ __forceinline__ float4 k3_load_fp24_f4(
    const uint16_t* hi_base, const uint8_t* lo_base, size_t elem_off) noexcept
{
    const ushort4 h4 = *reinterpret_cast<const ushort4*>(hi_base + elem_off);
    const uchar4 l4 = *reinterpret_cast<const uchar4*>(lo_base + elem_off);
    return make_float4(
        k3_dev_fp24_to_fp32(static_cast<uint16_t>(h4.x), static_cast<uint8_t>(l4.x)),
        k3_dev_fp24_to_fp32(static_cast<uint16_t>(h4.y), static_cast<uint8_t>(l4.y)),
        k3_dev_fp24_to_fp32(static_cast<uint16_t>(h4.z), static_cast<uint8_t>(l4.z)),
        k3_dev_fp24_to_fp32(static_cast<uint16_t>(h4.w), static_cast<uint8_t>(l4.w)));
}

__device__ __forceinline__ void k3_store_fp24_f4(
    uint16_t* hi_base, uint8_t* lo_base, size_t elem_off, float4 v) noexcept
{
    uint16_t hx, hy, hz, hw;
    uint8_t lx, ly, lz, lw;
    k3_dev_fp32_to_fp24_rne(v.x, hx, lx);
    k3_dev_fp32_to_fp24_rne(v.y, hy, ly);
    k3_dev_fp32_to_fp24_rne(v.z, hz, lz);
    k3_dev_fp32_to_fp24_rne(v.w, hw, lw);
    ushort4 h4;
    h4.x = hx; h4.y = hy; h4.z = hz; h4.w = hw;
    uchar4 l4;
    l4.x = lx; l4.y = ly; l4.z = lz; l4.w = lw;
    *reinterpret_cast<ushort4*>(hi_base + elem_off) = h4;
    *reinterpret_cast<uchar4*>(lo_base + elem_off) = l4;
}

template <K3Dtype OUT_DT>
__device__ __forceinline__ uint2 k3_pack4_out_u2(float v0, float v1, float v2, float v3) noexcept {
    if constexpr (OUT_DT == K3Dtype::FP16) {
        const __half2 h0 = __floats2half2_rn(v0, v1);
        const __half2 h1 = __floats2half2_rn(v2, v3);
        return make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
    } else {
        const __hip_bfloat162 b0 = __float22bfloat162_rn(make_float2(v0, v1));
        const __hip_bfloat162 b1 = __float22bfloat162_rn(make_float2(v2, v3));
        uint32_t u0, u1;
        __builtin_memcpy(&u0, &b0, sizeof(u0));
        __builtin_memcpy(&u1, &b1, sizeof(u1));
        return make_uint2(u0, u1);
    }
}

template <K3Dtype OUT_DT>
__device__ __forceinline__ float k3_sum_packed_u2(uint2 p) noexcept {
    if constexpr (OUT_DT == K3Dtype::FP16) {
        const float2 f0 = __half22float2(__builtin_bit_cast(__half2, p.x));
        const float2 f1 = __half22float2(__builtin_bit_cast(__half2, p.y));
        return (f0.x + f0.y) + (f1.x + f1.y);
    } else {
        const float f0 = __builtin_bit_cast(float, (p.x & 0x0000FFFFu) << 16);
        const float f1 = __builtin_bit_cast(float, p.x & 0xFFFF0000u);
        const float f2 = __builtin_bit_cast(float, (p.y & 0x0000FFFFu) << 16);
        const float f3 = __builtin_bit_cast(float, p.y & 0xFFFF0000u);
        return (f0 + f1) + (f2 + f3);
    }
}

// Coalesced 16-byte (uint4 = 8 FP16/BF16) store across lane pairs (2k, 2k+1).
// Wave writes one contiguous 256-byte WHT-128 block (2 x 128 B cache lines).
__device__ __forceinline__ void k3_store_wht128_uint4(
    uint16_t* __restrict__ dst_row, int col, int lane, uint2 p) noexcept
{
    const uint32_t qx = k3_ds_swizzle_xor_u32(p.x, 1);
    const uint32_t qy = k3_ds_swizzle_xor_u32(p.y, 1);
    if ((lane & 1) == 0) {
        *reinterpret_cast<uint4*>(dst_row + col) = make_uint4(p.x, p.y, qx, qy);
    }
}

} // namespace

// ============================================================================
// Fast Specialized Kernel: dim = BLOCKS_PER_WAVE * 8 * 128 (3072, 4096)
//   Grid:  (M, 1, 1)
//   Block: (256, 1, 1) -> 8 x Wave32, 32 B LDS (64 B when WRITE_XSUM == true)
//   Each Wave32 reads BLOCKS_PER_WAVE contiguous 128-element blocks ONCE,
//   reduces sum-of-squares via ds_swizzle + 32 B LDS, optionally writes FP32
//   x_norm, folds suh, applies in-register WHT-128, and emits coalesced uint4
//   FP16/BF16 output writes directly into HBM for EXL3-WMMA / hipBLASLt.
// ============================================================================
template <
    K3Dtype STREAM_DT,
    K3Dtype OUT_DT,
    int BLOCKS_PER_WAVE,
    int R_RES,
    bool WRITE_NORM,
    bool WRITE_XSUM>
__global__ __launch_bounds__(kBlockThreads, 4)
void opus_k3_fused_res_rmsnorm_wht128_fast_kernel(
    const void* __restrict__ streams,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    const uint16_t* __restrict__ suh_f16,
    uint16_t* __restrict__ x_wht_out,
    float* __restrict__ x_norm_out,
    float* __restrict__ xsum_out,
    int32_t M,
    int32_t num_res,
    float eps,
    int32_t raw_read_weights)
{
    constexpr int D = BLOCKS_PER_WAVE * kWavesPerBlock * kWhtBlockSize;
    constexpr float kInvD = 1.0f / static_cast<float>(D);

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) {
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[kWavesPerBlock];
    __shared__ float s_red_sum[WRITE_XSUM ? kWavesPerBlock : 1];

    const int32_t r_cnt = (R_RES > 0) ? R_RES : num_res;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(r_cnt) * static_cast<size_t>(D);
    const size_t tok_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    const size_t elem_stride = static_cast<size_t>(D);
    const size_t stream_byte_off = row_off * ((STREAM_DT == K3Dtype::FP32) ? 4u : 2u);
    const char* row_bytes = static_cast<const char*>(streams) + stream_byte_off;

    // Step 1: Coalesced wide-residual stream accumulation (read each stream ONCE).
    float4 mix[BLOCKS_PER_WAVE];
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        mix[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    if constexpr (R_RES > 0) {
        if constexpr (BLOCKS_PER_WAVE >= 4 && R_RES >= 4 && STREAM_DT == K3Dtype::FP32) {
            #pragma unroll 1
            for (int s = 0; s < R_RES; ++s) {
                const float rl = read_logit[s];
                const float w_s = raw_read_weights ? rl : k3_dev_sigmoid_safe(rl);
                const size_t s_base = static_cast<size_t>(s) * elem_stride;
                #pragma unroll
                for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
                    const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
                    const float4 sv = k3_load_stream_f4<STREAM_DT>(row_bytes, s_base + static_cast<size_t>(col));
                    mix[b].x = fmaf(w_s, sv.x, mix[b].x);
                    mix[b].y = fmaf(w_s, sv.y, mix[b].y);
                    mix[b].z = fmaf(w_s, sv.z, mix[b].z);
                    mix[b].w = fmaf(w_s, sv.w, mix[b].w);
                }
            }
        } else {
            #pragma unroll
            for (int s = 0; s < R_RES; ++s) {
                const float rl = read_logit[s];
                const float w_s = raw_read_weights ? rl : k3_dev_sigmoid_safe(rl);
                const size_t s_base = static_cast<size_t>(s) * elem_stride;
                #pragma unroll
                for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
                    const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
                    const float4 sv = k3_load_stream_f4<STREAM_DT>(row_bytes, s_base + static_cast<size_t>(col));
                    mix[b].x = fmaf(w_s, sv.x, mix[b].x);
                    mix[b].y = fmaf(w_s, sv.y, mix[b].y);
                    mix[b].z = fmaf(w_s, sv.z, mix[b].z);
                    mix[b].w = fmaf(w_s, sv.w, mix[b].w);
                }
            }
        }
    } else {
        for (int32_t s = 0; s < num_res; ++s) {
            const float rl = read_logit[s];
            const float w_s = raw_read_weights ? rl : k3_dev_sigmoid_safe(rl);
            const size_t s_base = static_cast<size_t>(s) * elem_stride;
            #pragma unroll
            for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
                const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
                const float4 sv = k3_load_stream_f4<STREAM_DT>(row_bytes, s_base + static_cast<size_t>(col));
                mix[b].x = fmaf(w_s, sv.x, mix[b].x);
                mix[b].y = fmaf(w_s, sv.y, mix[b].y);
                mix[b].z = fmaf(w_s, sv.z, mix[b].z);
                mix[b].w = fmaf(w_s, sv.w, mix[b].w);
            }
        }
    }

    // Step 2: Block-wide RMSNorm reduction (Wave32 ds_swizzle + 32 B LDS).
    float sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        sq = fmaf(mix[b].x, mix[b].x, sq);
        sq = fmaf(mix[b].y, mix[b].y, sq);
        sq = fmaf(mix[b].z, mix[b].z, sq);
        sq = fmaf(mix[b].w, mix[b].w, sq);
    }
    sq = k3_wave32_sum(sq);
    if (lane == 0) {
        s_red[wave] = sq;
    }
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWavesPerBlock; ++w) {
        tot += s_red[w];
    }
    const float inv_rms = rsqrtf(tot * kInvD + eps);
    // In single-output mode fold 1/sqrt(128) into inv_rms before linear WHT-128.
    const float scale_pre = WRITE_NORM ? inv_rms : (inv_rms * kWhtInvSqrt128);

    // Step 3 + 4 + 5: Optional x_norm write, suh fold, in-register WHT-128, coalesced uint4 write.
    uint16_t* dst_wht_row = x_wht_out + tok_off;
    float* dst_norm_row   = WRITE_NORM ? (x_norm_out + tok_off) : nullptr;
    float row_sum         = 0.0f;

    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
        const float4 nw = norm_w
                              ? *reinterpret_cast<const float4*>(norm_w + col)
                              : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float v0 = mix[b].x * (scale_pre * nw.x);
        float v1 = mix[b].y * (scale_pre * nw.y);
        float v2 = mix[b].z * (scale_pre * nw.z);
        float v3 = mix[b].w * (scale_pre * nw.w);

        if constexpr (WRITE_NORM) {
            *reinterpret_cast<float4*>(dst_norm_row + col) = make_float4(v0, v1, v2, v3);
        }

        if (suh_f16 != nullptr) {
            const float4 su = k3_load_suh_f4(suh_f16, col);
            v0 *= su.x;
            v1 *= su.y;
            v2 *= su.z;
            v3 *= su.w;
        }

        k3_wht128_wave32<WRITE_NORM>(v0, v1, v2, v3, lane, kWhtInvSqrt128);
        const uint2 packed = k3_pack4_out_u2<OUT_DT>(v0, v1, v2, v3);
        k3_store_wht128_uint4(dst_wht_row, col, lane, packed);

        if constexpr (WRITE_XSUM) {
            row_sum += k3_sum_packed_u2<OUT_DT>(packed);
        }
    }

    if constexpr (WRITE_XSUM) {
        row_sum = k3_wave32_sum(row_sum);
        if (lane == 0) {
            s_red_sum[wave] = row_sum;
        }
        __syncthreads();
        if (tid == 0) {
            float total_sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWavesPerBlock; ++w) {
                total_sum += s_red_sum[w];
            }
            xsum_out[row] = total_sum;
        }
    }
}

// ============================================================================
// Generic Kernel: Arbitrary dim >= 128 && (dim % 128 == 0), any num_res >= 1,
// any alignment (uses coalesced uint4 store when 16B-aligned).
// ============================================================================
template <K3Dtype STREAM_DT, K3Dtype OUT_DT>
__global__ __launch_bounds__(kBlockThreads, 4)
void opus_k3_fused_res_rmsnorm_wht128_generic_kernel(
    const void* __restrict__ streams,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    const uint16_t* __restrict__ suh_f16,
    uint16_t* __restrict__ x_wht_out,
    float* __restrict__ x_norm_out,
    float* __restrict__ xsum_out,
    int32_t M,
    int32_t dim,
    int32_t num_res,
    float eps,
    int32_t raw_read_weights,
    int32_t aligned16)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) {
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int32_t n_blocks = dim >> 7;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(num_res) * static_cast<size_t>(dim);
    const size_t tok_off = static_cast<size_t>(row) * static_cast<size_t>(dim);

    __shared__ float s_red[kWavesPerBlock];
    __shared__ float s_red_sum[kWavesPerBlock];

    float sq = 0.0f;
    for (int32_t kb = wave; kb < n_blocks; kb += kWavesPerBlock) {
        const int32_t col = (kb << 7) + (lane << 2);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int32_t s = 0; s < num_res; ++s) {
            const float rl  = read_logit[s];
            const float w_s = raw_read_weights ? rl : k3_dev_sigmoid_safe(rl);
            const size_t base_idx = row_off + static_cast<size_t>(s) * static_cast<size_t>(dim) + static_cast<size_t>(col);
            acc.x = fmaf(w_s, k3_load_stream_scalar(streams, base_idx + 0u, STREAM_DT), acc.x);
            acc.y = fmaf(w_s, k3_load_stream_scalar(streams, base_idx + 1u, STREAM_DT), acc.y);
            acc.z = fmaf(w_s, k3_load_stream_scalar(streams, base_idx + 2u, STREAM_DT), acc.z);
            acc.w = fmaf(w_s, k3_load_stream_scalar(streams, base_idx + 3u, STREAM_DT), acc.w);
        }
        sq = fmaf(acc.x, acc.x, sq);
        sq = fmaf(acc.y, acc.y, sq);
        sq = fmaf(acc.z, acc.z, sq);
        sq = fmaf(acc.w, acc.w, sq);
    }

    sq = k3_wave32_sum(sq);
    if (lane == 0) {
        s_red[wave] = sq;
    }
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWavesPerBlock; ++w) {
        tot += s_red[w];
    }
    const float inv_rms = rsqrtf(tot / static_cast<float>(dim) + eps);
    uint16_t* dst_wht_row = x_wht_out + tok_off;
    float* dst_norm_row   = x_norm_out ? (x_norm_out + tok_off) : nullptr;
    float row_sum         = 0.0f;

    for (int32_t kb = wave; kb < n_blocks; kb += kWavesPerBlock) {
        const int32_t col = (kb << 7) + (lane << 2);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int32_t s = 0; s < num_res; ++s) {
            const float rl  = read_logit[s];
            const float w_s = raw_read_weights ? rl : k3_dev_sigmoid_safe(rl);
            const size_t base_idx = row_off + static_cast<size_t>(s) * static_cast<size_t>(dim) + static_cast<size_t>(col);
            acc.x = fmaf(w_s, k3_load_stream_scalar(streams, base_idx + 0u, STREAM_DT), acc.x);
            acc.y = fmaf(w_s, k3_load_stream_scalar(streams, base_idx + 1u, STREAM_DT), acc.y);
            acc.z = fmaf(w_s, k3_load_stream_scalar(streams, base_idx + 2u, STREAM_DT), acc.z);
            acc.w = fmaf(w_s, k3_load_stream_scalar(streams, base_idx + 3u, STREAM_DT), acc.w);
        }
        const float n0 = norm_w ? norm_w[col + 0] : 1.0f;
        const float n1 = norm_w ? norm_w[col + 1] : 1.0f;
        const float n2 = norm_w ? norm_w[col + 2] : 1.0f;
        const float n3 = norm_w ? norm_w[col + 3] : 1.0f;
        float v0 = acc.x * (inv_rms * n0);
        float v1 = acc.y * (inv_rms * n1);
        float v2 = acc.z * (inv_rms * n2);
        float v3 = acc.w * (inv_rms * n3);

        if (dst_norm_row != nullptr) {
            dst_norm_row[col + 0] = v0;
            dst_norm_row[col + 1] = v1;
            dst_norm_row[col + 2] = v2;
            dst_norm_row[col + 3] = v3;
        }
        if (suh_f16 != nullptr) {
            v0 *= __half2float(__ushort_as_half(suh_f16[col + 0]));
            v1 *= __half2float(__ushort_as_half(suh_f16[col + 1]));
            v2 *= __half2float(__ushort_as_half(suh_f16[col + 2]));
            v3 *= __half2float(__ushort_as_half(suh_f16[col + 3]));
        }

        k3_wht128_wave32<true>(v0, v1, v2, v3, lane, kWhtInvSqrt128);
        const uint2 packed = k3_pack4_out_u2<OUT_DT>(v0, v1, v2, v3);
        if (aligned16) {
            k3_store_wht128_uint4(dst_wht_row, col, lane, packed);
        } else {
            dst_wht_row[col + 0] = static_cast<uint16_t>(packed.x & 0xFFFFu);
            dst_wht_row[col + 1] = static_cast<uint16_t>(packed.x >> 16);
            dst_wht_row[col + 2] = static_cast<uint16_t>(packed.y & 0xFFFFu);
            dst_wht_row[col + 3] = static_cast<uint16_t>(packed.y >> 16);
        }
        if (xsum_out != nullptr) {
            row_sum += k3_sum_packed_u2<OUT_DT>(packed);
        }
    }

    if (xsum_out != nullptr) {
        row_sum = k3_wave32_sum(row_sum);
        if (lane == 0) {
            s_red_sum[wave] = row_sum;
        }
        __syncthreads();
        if (tid == 0) {
            float total_sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWavesPerBlock; ++w) {
                total_sum += s_red_sum[w];
            }
            xsum_out[row] = total_sum;
        }
    }
}

namespace {

template <K3Dtype STREAM_DT, K3Dtype OUT_DT, int BLOCKS_PER_WAVE, int R_RES>
bool dispatch_fast_flags(const OpusK3Params& p, hipStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned int>(p.M), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(kBlockThreads), 1u, 1u);
    const int32_t raw_w = p.raw_read_weights ? 1 : 0;
    const bool wn = (p.x_norm_out != nullptr);
    const bool xs = (p.xsum_out != nullptr);
    if (!wn && !xs) {
        opus_k3_fused_res_rmsnorm_wht128_fast_kernel<STREAM_DT, OUT_DT, BLOCKS_PER_WAVE, R_RES, false, false>
            <<<grid, block, 0, stream>>>(
                p.streams, p.read_logit, p.norm_w, p.suh_f16,
                p.x_wht_out, p.x_norm_out, p.xsum_out, p.M, p.num_res, p.eps, raw_w);
    } else if (wn && !xs) {
        opus_k3_fused_res_rmsnorm_wht128_fast_kernel<STREAM_DT, OUT_DT, BLOCKS_PER_WAVE, R_RES, true, false>
            <<<grid, block, 0, stream>>>(
                p.streams, p.read_logit, p.norm_w, p.suh_f16,
                p.x_wht_out, p.x_norm_out, p.xsum_out, p.M, p.num_res, p.eps, raw_w);
    } else if (!wn && xs) {
        opus_k3_fused_res_rmsnorm_wht128_fast_kernel<STREAM_DT, OUT_DT, BLOCKS_PER_WAVE, R_RES, false, true>
            <<<grid, block, 0, stream>>>(
                p.streams, p.read_logit, p.norm_w, p.suh_f16,
                p.x_wht_out, p.x_norm_out, p.xsum_out, p.M, p.num_res, p.eps, raw_w);
    } else {
        opus_k3_fused_res_rmsnorm_wht128_fast_kernel<STREAM_DT, OUT_DT, BLOCKS_PER_WAVE, R_RES, true, true>
            <<<grid, block, 0, stream>>>(
                p.streams, p.read_logit, p.norm_w, p.suh_f16,
                p.x_wht_out, p.x_norm_out, p.xsum_out, p.M, p.num_res, p.eps, raw_w);
    }
    return hipGetLastError() == hipSuccess;
}

template <K3Dtype STREAM_DT, K3Dtype OUT_DT, int BLOCKS_PER_WAVE>
bool dispatch_fast_r(const OpusK3Params& p, hipStream_t stream) noexcept {
    switch (p.num_res) {
        case 1:  return dispatch_fast_flags<STREAM_DT, OUT_DT, BLOCKS_PER_WAVE, 1>(p, stream);
        case 3:  return dispatch_fast_flags<STREAM_DT, OUT_DT, BLOCKS_PER_WAVE, 3>(p, stream);
        case 4:  return dispatch_fast_flags<STREAM_DT, OUT_DT, BLOCKS_PER_WAVE, 4>(p, stream);
        default: return dispatch_fast_flags<STREAM_DT, OUT_DT, BLOCKS_PER_WAVE, 0>(p, stream);
    }
}

template <K3Dtype STREAM_DT, K3Dtype OUT_DT>
bool dispatch_typed(const OpusK3Params& p, hipStream_t stream) noexcept {
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(p.streams) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(p.x_wht_out) & 15u) == 0u) &&
        (p.x_norm_out == nullptr || (reinterpret_cast<uintptr_t>(p.x_norm_out) & 15u) == 0u) &&
        (p.norm_w == nullptr || (reinterpret_cast<uintptr_t>(p.norm_w) & 15u) == 0u) &&
        (p.suh_f16 == nullptr || (reinterpret_cast<uintptr_t>(p.suh_f16) & 7u) == 0u);

    if (aligned16 && p.dim == 3072) {
        return dispatch_fast_r<STREAM_DT, OUT_DT, 3>(p, stream);
    }
    if (aligned16 && p.dim == 4096) {
        return dispatch_fast_r<STREAM_DT, OUT_DT, 4>(p, stream);
    }

    const dim3 grid(static_cast<unsigned int>(p.M), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(kBlockThreads), 1u, 1u);
    const int32_t out_aligned16 = ((reinterpret_cast<uintptr_t>(p.x_wht_out) & 15u) == 0u) ? 1 : 0;
    opus_k3_fused_res_rmsnorm_wht128_generic_kernel<STREAM_DT, OUT_DT>
        <<<grid, block, 0, stream>>>(
            p.streams, p.read_logit, p.norm_w, p.suh_f16,
            p.x_wht_out, p.x_norm_out, p.xsum_out,
            p.M, p.dim, p.num_res, p.eps, p.raw_read_weights ? 1 : 0, out_aligned16);
    return hipGetLastError() == hipSuccess;
}

} // namespace

// ============================================================================
// Dual-read kernel: one pass over streams -> attention RMSNorm (FP32) + shortcut RMSNorm
// (optional FP32) + suh + WHT-128 (FP16). Same grid/block/LDS scheme as the fast kernel.
// ============================================================================
template <int BLOCKS_PER_WAVE, int R_RES, bool WRITE_SC_NORM>
__global__ __launch_bounds__(kBlockThreads, 4)
void opus_k3_dual_read_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ read_logit_attn,
    const float* __restrict__ norm_w_attn,
    float* __restrict__ attn_norm_out,
    const float* __restrict__ read_logit_sc,
    const float* __restrict__ norm_w_sc,
    const uint16_t* __restrict__ suh_f16,
    uint16_t* __restrict__ x_wht_out,
    float* __restrict__ sc_norm_out,
    int32_t M,
    int32_t num_res,
    float eps)
{
    constexpr int D = BLOCKS_PER_WAVE * kWavesPerBlock * kWhtBlockSize;
    constexpr float kInvD = 1.0f / static_cast<float>(D);
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) {
        return;
    }
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float2 s_red[kWavesPerBlock];

    const int32_t r_cnt = (R_RES > 0) ? R_RES : num_res;
    const size_t tok_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    const float* row_base = streams + tok_off * static_cast<size_t>(r_cnt);

    float4 mix_a[BLOCKS_PER_WAVE];
    float4 mix_s[BLOCKS_PER_WAVE];
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        mix_a[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        mix_s[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    auto accumulate = [&](int s) {
        const float wa = k3_dev_sigmoid_safe(read_logit_attn[s]);
        const float ws = k3_dev_sigmoid_safe(read_logit_sc[s]);
        const size_t s_base = static_cast<size_t>(s) * static_cast<size_t>(D);
        #pragma unroll
        for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
            const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
            const float4 sv = k3_load_stream_f4<K3Dtype::FP32>(row_base, s_base + static_cast<size_t>(col));
            mix_a[b].x = fmaf(wa, sv.x, mix_a[b].x);
            mix_a[b].y = fmaf(wa, sv.y, mix_a[b].y);
            mix_a[b].z = fmaf(wa, sv.z, mix_a[b].z);
            mix_a[b].w = fmaf(wa, sv.w, mix_a[b].w);
            mix_s[b].x = fmaf(ws, sv.x, mix_s[b].x);
            mix_s[b].y = fmaf(ws, sv.y, mix_s[b].y);
            mix_s[b].z = fmaf(ws, sv.z, mix_s[b].z);
            mix_s[b].w = fmaf(ws, sv.w, mix_s[b].w);
        }
    };
    if constexpr (R_RES > 0) {
        #pragma unroll
        for (int s = 0; s < R_RES; ++s) accumulate(s);
    } else {
        for (int32_t s = 0; s < num_res; ++s) accumulate(s);
    }

    float sq_a = 0.0f;
    float sq_s = 0.0f;
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        sq_a = fmaf(mix_a[b].x, mix_a[b].x, sq_a);
        sq_a = fmaf(mix_a[b].y, mix_a[b].y, sq_a);
        sq_a = fmaf(mix_a[b].z, mix_a[b].z, sq_a);
        sq_a = fmaf(mix_a[b].w, mix_a[b].w, sq_a);
        sq_s = fmaf(mix_s[b].x, mix_s[b].x, sq_s);
        sq_s = fmaf(mix_s[b].y, mix_s[b].y, sq_s);
        sq_s = fmaf(mix_s[b].z, mix_s[b].z, sq_s);
        sq_s = fmaf(mix_s[b].w, mix_s[b].w, sq_s);
    }
    sq_a = k3_wave32_sum(sq_a);
    sq_s = k3_wave32_sum(sq_s);
    if (lane == 0) {
        s_red[wave] = make_float2(sq_a, sq_s);
    }
    __syncthreads();
    float tot_a = 0.0f;
    float tot_s = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWavesPerBlock; ++w) {
        const float2 r = s_red[w];
        tot_a += r.x;
        tot_s += r.y;
    }
    const float inv_a = rsqrtf(tot_a * kInvD + eps);
    const float inv_s = rsqrtf(tot_s * kInvD + eps);
    const float scale_pre = WRITE_SC_NORM ? inv_s : (inv_s * kWhtInvSqrt128);

    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
        const float4 one = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 na = norm_w_attn ? *reinterpret_cast<const float4*>(norm_w_attn + col) : one;
        *reinterpret_cast<float4*>(attn_norm_out + tok_off + col) = make_float4(
            mix_a[b].x * inv_a * na.x, mix_a[b].y * inv_a * na.y,
            mix_a[b].z * inv_a * na.z, mix_a[b].w * inv_a * na.w);

        const float4 ns = norm_w_sc ? *reinterpret_cast<const float4*>(norm_w_sc + col) : one;
        float v0 = mix_s[b].x * (scale_pre * ns.x);
        float v1 = mix_s[b].y * (scale_pre * ns.y);
        float v2 = mix_s[b].z * (scale_pre * ns.z);
        float v3 = mix_s[b].w * (scale_pre * ns.w);
        if constexpr (WRITE_SC_NORM) {
            *reinterpret_cast<float4*>(sc_norm_out + tok_off + col) = make_float4(v0, v1, v2, v3);
        }
        if (suh_f16 != nullptr) {
            const float4 su = k3_load_suh_f4(suh_f16, col);
            v0 *= su.x;
            v1 *= su.y;
            v2 *= su.z;
            v3 *= su.w;
        }
        k3_wht128_wave32<WRITE_SC_NORM>(v0, v1, v2, v3, lane, kWhtInvSqrt128);
        k3_store_wht128_uint4(x_wht_out + tok_off, col, lane, k3_pack4_out_u2<K3Dtype::FP16>(v0, v1, v2, v3));
    }
}

// ============================================================================
// Write + read kernel: wide-residual write, then K3 on the updated values from registers.
// ============================================================================
template <int BLOCKS_PER_WAVE, int R_RES, bool WRITE_NORM>
__global__ __launch_bounds__(kBlockThreads, 4)
void opus_k3_write_read_kernel(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    const uint16_t* __restrict__ suh_f16,
    uint16_t* __restrict__ x_wht_out,
    float* __restrict__ x_norm_out,
    int32_t M,
    int32_t num_res,
    float max_forget,
    float eps)
{
    constexpr int D = BLOCKS_PER_WAVE * kWavesPerBlock * kWhtBlockSize;
    constexpr float kInvD = 1.0f / static_cast<float>(D);
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) {
        return;
    }
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_red[kWavesPerBlock];

    const int32_t r_cnt = (R_RES > 0) ? R_RES : num_res;
    const size_t tok_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    float* row_base = streams + tok_off * static_cast<size_t>(r_cnt);

    float4 upd[BLOCKS_PER_WAVE];
    float4 mix[BLOCKS_PER_WAVE];
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
        upd[b] = *reinterpret_cast<const float4*>(update + tok_off + col);
        mix[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    auto write_and_mix = [&](int s) {
        const float w_s   = 2.0f * k3_dev_sigmoid_safe(write_logit[s]);
        const float rl    = retention_logit[s];
        const float neg   = (rl >= 0.0f) ? (__expf(-rl) / (1.0f + __expf(-rl))) : (1.0f / (1.0f + __expf(rl)));
        const float ret_s = 1.0f - max_forget * neg;
        const float r_s   = k3_dev_sigmoid_safe(read_logit[s]);
        float* s_base = row_base + static_cast<size_t>(s) * static_cast<size_t>(D);
        #pragma unroll
        for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
            const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
            float4* sp = reinterpret_cast<float4*>(s_base + col);
            float4 sv = *sp;
            sv.x = fmaf(sv.x, ret_s, upd[b].x * w_s);
            sv.y = fmaf(sv.y, ret_s, upd[b].y * w_s);
            sv.z = fmaf(sv.z, ret_s, upd[b].z * w_s);
            sv.w = fmaf(sv.w, ret_s, upd[b].w * w_s);
            *sp = sv;
            mix[b].x = fmaf(r_s, sv.x, mix[b].x);
            mix[b].y = fmaf(r_s, sv.y, mix[b].y);
            mix[b].z = fmaf(r_s, sv.z, mix[b].z);
            mix[b].w = fmaf(r_s, sv.w, mix[b].w);
        }
    };
    if constexpr (R_RES > 0) {
        #pragma unroll
        for (int s = 0; s < R_RES; ++s) write_and_mix(s);
    } else {
        for (int32_t s = 0; s < num_res; ++s) write_and_mix(s);
    }

    float sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        sq = fmaf(mix[b].x, mix[b].x, sq);
        sq = fmaf(mix[b].y, mix[b].y, sq);
        sq = fmaf(mix[b].z, mix[b].z, sq);
        sq = fmaf(mix[b].w, mix[b].w, sq);
    }
    sq = k3_wave32_sum(sq);
    if (lane == 0) {
        s_red[wave] = sq;
    }
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWavesPerBlock; ++w) {
        tot += s_red[w];
    }
    const float inv_rms = rsqrtf(tot * kInvD + eps);
    const float scale_pre = WRITE_NORM ? inv_rms : (inv_rms * kWhtInvSqrt128);

    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
        const float4 nw = norm_w ? *reinterpret_cast<const float4*>(norm_w + col)
                                 : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float v0 = mix[b].x * (scale_pre * nw.x);
        float v1 = mix[b].y * (scale_pre * nw.y);
        float v2 = mix[b].z * (scale_pre * nw.z);
        float v3 = mix[b].w * (scale_pre * nw.w);
        if constexpr (WRITE_NORM) {
            *reinterpret_cast<float4*>(x_norm_out + tok_off + col) = make_float4(v0, v1, v2, v3);
        }
        if (suh_f16 != nullptr) {
            const float4 su = k3_load_suh_f4(suh_f16, col);
            v0 *= su.x;
            v1 *= su.y;
            v2 *= su.z;
            v3 *= su.w;
        }
        k3_wht128_wave32<WRITE_NORM>(v0, v1, v2, v3, lane, kWhtInvSqrt128);
        k3_store_wht128_uint4(x_wht_out + tok_off, col, lane, k3_pack4_out_u2<K3Dtype::FP16>(v0, v1, v2, v3));
    }
}

namespace {

inline bool k3_ptr_aligned(const void* p, uintptr_t mask) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & mask) == 0u; // nullptr counts as aligned
}

template <int BLOCKS_PER_WAVE, int R_RES>
void dispatch_dual_read(const OpusK3DualReadParams& p, hipStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned int>(p.M), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(kBlockThreads), 1u, 1u);
    if (p.sc_norm_out != nullptr) {
        opus_k3_dual_read_kernel<BLOCKS_PER_WAVE, R_RES, true><<<grid, block, 0, stream>>>(
            p.streams, p.read_logit_attn, p.norm_w_attn, p.attn_norm_out,
            p.read_logit_sc, p.norm_w_sc, p.suh_f16, p.x_wht_out, p.sc_norm_out, p.M, p.num_res, p.eps);
    } else {
        opus_k3_dual_read_kernel<BLOCKS_PER_WAVE, R_RES, false><<<grid, block, 0, stream>>>(
            p.streams, p.read_logit_attn, p.norm_w_attn, p.attn_norm_out,
            p.read_logit_sc, p.norm_w_sc, p.suh_f16, p.x_wht_out, p.sc_norm_out, p.M, p.num_res, p.eps);
    }
}

template <int BLOCKS_PER_WAVE, int R_RES>
void dispatch_write_read(const OpusK3WriteReadParams& p, hipStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned int>(p.M), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(kBlockThreads), 1u, 1u);
    if (p.x_norm_out != nullptr) {
        opus_k3_write_read_kernel<BLOCKS_PER_WAVE, R_RES, true><<<grid, block, 0, stream>>>(
            p.streams, p.update, p.write_logit, p.retention_logit, p.read_logit, p.norm_w,
            p.suh_f16, p.x_wht_out, p.x_norm_out, p.M, p.num_res, p.max_forget, p.eps);
    } else {
        opus_k3_write_read_kernel<BLOCKS_PER_WAVE, R_RES, false><<<grid, block, 0, stream>>>(
            p.streams, p.update, p.write_logit, p.retention_logit, p.read_logit, p.norm_w,
            p.suh_f16, p.x_wht_out, p.x_norm_out, p.M, p.num_res, p.max_forget, p.eps);
    }
}

} // namespace

// ============================================================================
// Public Launcher API
// ============================================================================
bool launch_opus_k3_fused_res_rmsnorm_wht128(
    const OpusK3Params& params,
    StreamHandle stream,
    bool force_enable)
{
    if (!force_enable && !opus_k3_fused_wht_enabled()) {
        return false;
    }
    if (!validate_opus_k3_params(params)) {
        return false;
    }

    if (params.stream_dtype == K3Dtype::FP32 && params.out_dtype == K3Dtype::FP16) {
        return dispatch_typed<K3Dtype::FP32, K3Dtype::FP16>(params, stream);
    }
    if (params.stream_dtype == K3Dtype::FP32 && params.out_dtype == K3Dtype::BF16) {
        return dispatch_typed<K3Dtype::FP32, K3Dtype::BF16>(params, stream);
    }
    if (params.stream_dtype == K3Dtype::FP16 && params.out_dtype == K3Dtype::FP16) {
        return dispatch_typed<K3Dtype::FP16, K3Dtype::FP16>(params, stream);
    }
    if (params.stream_dtype == K3Dtype::FP16 && params.out_dtype == K3Dtype::BF16) {
        return dispatch_typed<K3Dtype::FP16, K3Dtype::BF16>(params, stream);
    }
    if (params.stream_dtype == K3Dtype::BF16 && params.out_dtype == K3Dtype::FP16) {
        return dispatch_typed<K3Dtype::BF16, K3Dtype::FP16>(params, stream);
    }
    return dispatch_typed<K3Dtype::BF16, K3Dtype::BF16>(params, stream);
}

bool launch_opus_k3_dual_read(const OpusK3DualReadParams& p, StreamHandle stream)
{
    if (!validate_opus_k3_dual_read_params(p) || (p.dim != 3072 && p.dim != 4096) ||
        !k3_ptr_aligned(p.streams, 15u) || !k3_ptr_aligned(p.attn_norm_out, 15u) ||
        !k3_ptr_aligned(p.x_wht_out, 15u) || !k3_ptr_aligned(p.sc_norm_out, 15u) ||
        !k3_ptr_aligned(p.norm_w_attn, 15u) || !k3_ptr_aligned(p.norm_w_sc, 15u) ||
        !k3_ptr_aligned(p.suh_f16, 7u)) {
        return false;
    }
    if (p.dim == 3072) {
        if (p.num_res == 3) dispatch_dual_read<3, 3>(p, stream);
        else                dispatch_dual_read<3, 0>(p, stream);
    } else {
        if (p.num_res == 3) dispatch_dual_read<4, 3>(p, stream);
        else                dispatch_dual_read<4, 0>(p, stream);
    }
    return true;
}

bool launch_opus_k3_write_read(const OpusK3WriteReadParams& p, StreamHandle stream)
{
    if (!validate_opus_k3_write_read_params(p) || (p.dim != 3072 && p.dim != 4096) ||
        !k3_ptr_aligned(p.streams, 15u) || !k3_ptr_aligned(p.update, 15u) ||
        !k3_ptr_aligned(p.x_wht_out, 15u) || !k3_ptr_aligned(p.x_norm_out, 15u) ||
        !k3_ptr_aligned(p.norm_w, 15u) || !k3_ptr_aligned(p.suh_f16, 7u)) {
        return false;
    }
    if (p.dim == 3072) {
        if (p.num_res == 3) dispatch_write_read<3, 3>(p, stream);
        else                dispatch_write_read<3, 0>(p, stream);
    } else {
        if (p.num_res == 3) dispatch_write_read<4, 3>(p, stream);
        else                dispatch_write_read<4, 0>(p, stream);
    }
    return true;
}

// ============================================================================
// Split-Plane FP24 (E8M15) Additive Kernels & Launchers
// ============================================================================
template <
    K3Dtype OUT_DT,
    int BLOCKS_PER_WAVE,
    int R_RES,
    bool WRITE_NORM,
    bool WRITE_XSUM>
__global__ __launch_bounds__(kBlockThreads, 4)
void opus_k3_fused_norm_wht_fp24_fast_kernel(
    const uint16_t* __restrict__ streams_hi,
    const uint8_t* __restrict__ streams_lo,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    const uint16_t* __restrict__ suh_f16,
    uint16_t* __restrict__ x_wht_out,
    float* __restrict__ x_norm_out,
    float* __restrict__ xsum_out,
    int32_t M,
    int32_t num_res,
    float eps,
    int32_t raw_read_weights)
{
    constexpr int D = BLOCKS_PER_WAVE * kWavesPerBlock * kWhtBlockSize;
    constexpr float kInvD = 1.0f / static_cast<float>(D);

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) {
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[kWavesPerBlock];
    __shared__ float s_red_sum[WRITE_XSUM ? kWavesPerBlock : 1];

    const int32_t r_cnt = (R_RES > 0) ? R_RES : num_res;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(r_cnt) * static_cast<size_t>(D);
    const size_t tok_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    const uint16_t* hi_row = streams_hi + row_off;
    const uint8_t*  lo_row = streams_lo + row_off;

    float4 mix[BLOCKS_PER_WAVE];
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        mix[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    auto accumulate = [&](int32_t s) {
        const float rl = read_logit[s];
        const float w_s = raw_read_weights ? rl : k3_dev_sigmoid_safe(rl);
        const size_t s_base = static_cast<size_t>(s) * static_cast<size_t>(D);
        #pragma unroll
        for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
            const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
            const float4 sv = k3_load_fp24_f4(hi_row, lo_row, s_base + static_cast<size_t>(col));
            mix[b].x = fmaf(w_s, sv.x, mix[b].x);
            mix[b].y = fmaf(w_s, sv.y, mix[b].y);
            mix[b].z = fmaf(w_s, sv.z, mix[b].z);
            mix[b].w = fmaf(w_s, sv.w, mix[b].w);
        }
    };

    if constexpr (R_RES > 0) {
        if constexpr (BLOCKS_PER_WAVE >= 4 && R_RES >= 4) {
            #pragma unroll 1
            for (int s = 0; s < R_RES; ++s) accumulate(s);
        } else {
            #pragma unroll
            for (int s = 0; s < R_RES; ++s) accumulate(s);
        }
    } else {
        for (int32_t s = 0; s < num_res; ++s) accumulate(s);
    }

    float sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        sq = fmaf(mix[b].x, mix[b].x, sq);
        sq = fmaf(mix[b].y, mix[b].y, sq);
        sq = fmaf(mix[b].z, mix[b].z, sq);
        sq = fmaf(mix[b].w, mix[b].w, sq);
    }
    sq = k3_wave32_sum(sq);
    if (lane == 0) {
        s_red[wave] = sq;
    }
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWavesPerBlock; ++w) {
        tot += s_red[w];
    }
    const float inv_rms = rsqrtf(tot * kInvD + eps);
    const float scale_pre = WRITE_NORM ? inv_rms : (inv_rms * kWhtInvSqrt128);

    uint16_t* dst_wht_row = x_wht_out + tok_off;
    float* dst_norm_row   = WRITE_NORM ? (x_norm_out + tok_off) : nullptr;
    float row_sum         = 0.0f;

    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
        const float4 nw = norm_w
                              ? *reinterpret_cast<const float4*>(norm_w + col)
                              : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float v0 = mix[b].x * (scale_pre * nw.x);
        float v1 = mix[b].y * (scale_pre * nw.y);
        float v2 = mix[b].z * (scale_pre * nw.z);
        float v3 = mix[b].w * (scale_pre * nw.w);

        if constexpr (WRITE_NORM) {
            *reinterpret_cast<float4*>(dst_norm_row + col) = make_float4(v0, v1, v2, v3);
        }
        if (suh_f16 != nullptr) {
            const float4 su = k3_load_suh_f4(suh_f16, col);
            v0 *= su.x;
            v1 *= su.y;
            v2 *= su.z;
            v3 *= su.w;
        }

        k3_wht128_wave32<WRITE_NORM>(v0, v1, v2, v3, lane, kWhtInvSqrt128);
        const uint2 packed = k3_pack4_out_u2<OUT_DT>(v0, v1, v2, v3);
        k3_store_wht128_uint4(dst_wht_row, col, lane, packed);

        if constexpr (WRITE_XSUM) {
            row_sum += k3_sum_packed_u2<OUT_DT>(packed);
        }
    }

    if constexpr (WRITE_XSUM) {
        row_sum = k3_wave32_sum(row_sum);
        if (lane == 0) {
            s_red_sum[wave] = row_sum;
        }
        __syncthreads();
        if (tid == 0) {
            float total_sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWavesPerBlock; ++w) {
                total_sum += s_red_sum[w];
            }
            xsum_out[row] = total_sum;
        }
    }
}

template <K3Dtype OUT_DT>
__global__ __launch_bounds__(kBlockThreads, 4)
void opus_k3_fused_norm_wht_fp24_generic_kernel(
    const uint16_t* __restrict__ streams_hi,
    const uint8_t* __restrict__ streams_lo,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    const uint16_t* __restrict__ suh_f16,
    uint16_t* __restrict__ x_wht_out,
    float* __restrict__ x_norm_out,
    float* __restrict__ xsum_out,
    int32_t M,
    int32_t dim,
    int32_t num_res,
    float eps,
    int32_t raw_read_weights,
    int32_t aligned16)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) {
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int32_t n_blocks = dim >> 7;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(num_res) * static_cast<size_t>(dim);
    const size_t tok_off = static_cast<size_t>(row) * static_cast<size_t>(dim);

    __shared__ float s_red[kWavesPerBlock];
    __shared__ float s_red_sum[kWavesPerBlock];

    float sq = 0.0f;
    for (int32_t kb = wave; kb < n_blocks; kb += kWavesPerBlock) {
        const int32_t col = (kb << 7) + (lane << 2);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int32_t s = 0; s < num_res; ++s) {
            const float rl  = read_logit[s];
            const float w_s = raw_read_weights ? rl : k3_dev_sigmoid_safe(rl);
            const size_t base_idx = row_off + static_cast<size_t>(s) * static_cast<size_t>(dim) + static_cast<size_t>(col);
            acc.x = fmaf(w_s, k3_dev_fp24_to_fp32(streams_hi[base_idx + 0u], streams_lo[base_idx + 0u]), acc.x);
            acc.y = fmaf(w_s, k3_dev_fp24_to_fp32(streams_hi[base_idx + 1u], streams_lo[base_idx + 1u]), acc.y);
            acc.z = fmaf(w_s, k3_dev_fp24_to_fp32(streams_hi[base_idx + 2u], streams_lo[base_idx + 2u]), acc.z);
            acc.w = fmaf(w_s, k3_dev_fp24_to_fp32(streams_hi[base_idx + 3u], streams_lo[base_idx + 3u]), acc.w);
        }
        sq = fmaf(acc.x, acc.x, sq);
        sq = fmaf(acc.y, acc.y, sq);
        sq = fmaf(acc.z, acc.z, sq);
        sq = fmaf(acc.w, acc.w, sq);
    }

    sq = k3_wave32_sum(sq);
    if (lane == 0) {
        s_red[wave] = sq;
    }
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWavesPerBlock; ++w) {
        tot += s_red[w];
    }
    const float inv_rms = rsqrtf(tot / static_cast<float>(dim) + eps);
    uint16_t* dst_wht_row = x_wht_out + tok_off;
    float* dst_norm_row   = x_norm_out ? (x_norm_out + tok_off) : nullptr;
    float row_sum         = 0.0f;

    for (int32_t kb = wave; kb < n_blocks; kb += kWavesPerBlock) {
        const int32_t col = (kb << 7) + (lane << 2);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int32_t s = 0; s < num_res; ++s) {
            const float rl  = read_logit[s];
            const float w_s = raw_read_weights ? rl : k3_dev_sigmoid_safe(rl);
            const size_t base_idx = row_off + static_cast<size_t>(s) * static_cast<size_t>(dim) + static_cast<size_t>(col);
            acc.x = fmaf(w_s, k3_dev_fp24_to_fp32(streams_hi[base_idx + 0u], streams_lo[base_idx + 0u]), acc.x);
            acc.y = fmaf(w_s, k3_dev_fp24_to_fp32(streams_hi[base_idx + 1u], streams_lo[base_idx + 1u]), acc.y);
            acc.z = fmaf(w_s, k3_dev_fp24_to_fp32(streams_hi[base_idx + 2u], streams_lo[base_idx + 2u]), acc.z);
            acc.w = fmaf(w_s, k3_dev_fp24_to_fp32(streams_hi[base_idx + 3u], streams_lo[base_idx + 3u]), acc.w);
        }
        const float n0 = norm_w ? norm_w[col + 0] : 1.0f;
        const float n1 = norm_w ? norm_w[col + 1] : 1.0f;
        const float n2 = norm_w ? norm_w[col + 2] : 1.0f;
        const float n3 = norm_w ? norm_w[col + 3] : 1.0f;
        float v0 = acc.x * (inv_rms * n0);
        float v1 = acc.y * (inv_rms * n1);
        float v2 = acc.z * (inv_rms * n2);
        float v3 = acc.w * (inv_rms * n3);

        if (dst_norm_row != nullptr) {
            dst_norm_row[col + 0] = v0;
            dst_norm_row[col + 1] = v1;
            dst_norm_row[col + 2] = v2;
            dst_norm_row[col + 3] = v3;
        }
        if (suh_f16 != nullptr) {
            v0 *= __half2float(__ushort_as_half(suh_f16[col + 0]));
            v1 *= __half2float(__ushort_as_half(suh_f16[col + 1]));
            v2 *= __half2float(__ushort_as_half(suh_f16[col + 2]));
            v3 *= __half2float(__ushort_as_half(suh_f16[col + 3]));
        }

        k3_wht128_wave32<true>(v0, v1, v2, v3, lane, kWhtInvSqrt128);
        const uint2 packed = k3_pack4_out_u2<OUT_DT>(v0, v1, v2, v3);
        if (aligned16) {
            k3_store_wht128_uint4(dst_wht_row, col, lane, packed);
        } else {
            dst_wht_row[col + 0] = static_cast<uint16_t>(packed.x & 0xFFFFu);
            dst_wht_row[col + 1] = static_cast<uint16_t>(packed.x >> 16);
            dst_wht_row[col + 2] = static_cast<uint16_t>(packed.y & 0xFFFFu);
            dst_wht_row[col + 3] = static_cast<uint16_t>(packed.y >> 16);
        }
        if (xsum_out != nullptr) {
            row_sum += k3_sum_packed_u2<OUT_DT>(packed);
        }
    }

    if (xsum_out != nullptr) {
        row_sum = k3_wave32_sum(row_sum);
        if (lane == 0) {
            s_red_sum[wave] = row_sum;
        }
        __syncthreads();
        if (tid == 0) {
            float total_sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWavesPerBlock; ++w) {
                total_sum += s_red_sum[w];
            }
            xsum_out[row] = total_sum;
        }
    }
}

// ============================================================================
// Split-Plane FP24 (E8M15) Direct-INT8 Additive Kernels (Sprint-1B Part 3)
//   Grid: (M, 1, 1), Block: (256, 1, 1) -> 8 x Wave32.
//   One pass: wide-res read -> RMSNorm -> [x_norm] -> suh -> WHT-128 -> FP16 RNE round
//   (the exact value the FP16 x_wht_out write stores) -> per-row absmax -> symmetric INT8.
//   (x_q_i8, s_x, row_sum_xq) are bit-for-bit what exl3_mr_wht_quant_i8_only_kernel
//   computes from that x_wht_out: s_x = amax / 127, q = rn(f16 * (amax > 0 ? 127/amax : 0))
//   clamped to [-127, 127], row_sum_xq = sum(q). The upstream math is statement-for-statement
//   the fp24 kernels above, so WRITE_NORM keeps the same two scale orders they use.
// ============================================================================
namespace {

__device__ __forceinline__ float k3_absmax4_f16(uint2 packed_f16, float mx) noexcept {
    const float2 f0 = __half22float2(__builtin_bit_cast(__half2, packed_f16.x));
    const float2 f1 = __half22float2(__builtin_bit_cast(__half2, packed_f16.y));
    mx = fmaxf(mx, fmaxf(fabsf(f0.x), fabsf(f0.y)));
    return fmaxf(mx, fmaxf(fabsf(f1.x), fabsf(f1.y)));
}

// 4 x FP16-rounded values -> 4 x int8 packed into one uint32_t (legacy __float2int_rn + clamp).
__device__ __forceinline__ uint32_t k3_quant4_i8(uint2 packed_f16, float inv_s, int32_t& lsum) noexcept {
    const float2 f0 = __half22float2(__builtin_bit_cast(__half2, packed_f16.x));
    const float2 f1 = __half22float2(__builtin_bit_cast(__half2, packed_f16.y));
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

// Block-wide row absmax -> s_x[row] = amax / 127; returns 127 / amax (0 when amax == 0).
__device__ __forceinline__ float k3_row_i8_scale(
    float local_max, float* s_red, int32_t row, float* __restrict__ s_x,
    int tid, int wave, int lane) noexcept
{
    local_max = k3_wave32_max(local_max);
    if (lane == 0) {
        s_red[wave] = local_max;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWavesPerBlock; ++w) {
            mx = fmaxf(mx, s_red[w]);
        }
        s_x[row] = mx * (1.0f / 127.0f);
        s_red[0] = (mx > 0.0f) ? (127.0f / mx) : 0.0f; // slot 0 is dead once the reduction is read
    }
    __syncthreads();
    return s_red[0];
}

// Block-wide row sum of the quantized INT8 values -> row_sum_xq[row].
__device__ __forceinline__ void k3_row_i8_sum(
    int32_t local_sum, int32_t* s_red_isum, int32_t row, int32_t* __restrict__ row_sum_xq,
    int tid, int wave, int lane) noexcept
{
    local_sum = k3_wave32_isum(local_sum);
    if (lane == 0) {
        s_red_isum[wave] = local_sum;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t sum = 0;
        #pragma unroll
        for (int w = 0; w < kWavesPerBlock; ++w) {
            sum += s_red_isum[w];
        }
        row_sum_xq[row] = sum;
    }
}

// FP16-rounded row cache of the generic kernel: (16 KiB LDS budget - 64 B of reduction slots) / 2 B,
// sized so 4 blocks/CU still fit gfx1100's 64 KiB LDS (launch_bounds min-Blocks = 4).
constexpr int32_t kToI8GenericCacheElems = 7936;

} // namespace

// Fast Specialized Kernel: dim = BLOCKS_PER_WAVE * 8 * 128 (3072, 4096)
//   Each Wave32 reads BLOCKS_PER_WAVE contiguous 128-element blocks ONCE; the FP16-rounded
//   WHT output stays in registers across the absmax reduction. LDS: 96 B (3 x 8-slot reductions).
template <int BLOCKS_PER_WAVE, int R_RES, bool WRITE_NORM>
__global__ __launch_bounds__(kBlockThreads, 4)
void opus_k3_fused_norm_wht_fp24_to_i8_fast_kernel(
    const uint16_t* __restrict__ streams_hi,
    const uint8_t* __restrict__ streams_lo,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    const uint16_t* __restrict__ suh_f16,
    int8_t* __restrict__ x_q_i8,
    float* __restrict__ s_x,
    int32_t* __restrict__ row_sum_xq,
    float* __restrict__ x_norm_out,
    int32_t M,
    int32_t num_res,
    float eps,
    int32_t raw_read_weights)
{
    constexpr int D = BLOCKS_PER_WAVE * kWavesPerBlock * kWhtBlockSize;
    constexpr float kInvD = 1.0f / static_cast<float>(D);

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) {
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[kWavesPerBlock];
    __shared__ float s_red_amax[kWavesPerBlock]; // own slot per wave: never reused while s_red is read
    __shared__ int32_t s_red_isum[kWavesPerBlock];

    const int32_t r_cnt = (R_RES > 0) ? R_RES : num_res;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(r_cnt) * static_cast<size_t>(D);
    const size_t tok_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    const uint16_t* hi_row = streams_hi + row_off;
    const uint8_t*  lo_row = streams_lo + row_off;

    float4 mix[BLOCKS_PER_WAVE];
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        mix[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    auto accumulate = [&](int32_t s) {
        const float rl = read_logit[s];
        const float w_s = raw_read_weights ? rl : k3_dev_sigmoid_safe(rl);
        const size_t s_base = static_cast<size_t>(s) * static_cast<size_t>(D);
        #pragma unroll
        for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
            const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
            const float4 sv = k3_load_fp24_f4(hi_row, lo_row, s_base + static_cast<size_t>(col));
            mix[b].x = fmaf(w_s, sv.x, mix[b].x);
            mix[b].y = fmaf(w_s, sv.y, mix[b].y);
            mix[b].z = fmaf(w_s, sv.z, mix[b].z);
            mix[b].w = fmaf(w_s, sv.w, mix[b].w);
        }
    };

    if constexpr (R_RES > 0) {
        if constexpr (BLOCKS_PER_WAVE >= 4 && R_RES >= 4) {
            #pragma unroll 1
            for (int s = 0; s < R_RES; ++s) accumulate(s);
        } else {
            #pragma unroll
            for (int s = 0; s < R_RES; ++s) accumulate(s);
        }
    } else {
        for (int32_t s = 0; s < num_res; ++s) accumulate(s);
    }

    float sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        sq = fmaf(mix[b].x, mix[b].x, sq);
        sq = fmaf(mix[b].y, mix[b].y, sq);
        sq = fmaf(mix[b].z, mix[b].z, sq);
        sq = fmaf(mix[b].w, mix[b].w, sq);
    }
    sq = k3_wave32_sum(sq);
    if (lane == 0) {
        s_red[wave] = sq;
    }
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWavesPerBlock; ++w) {
        tot += s_red[w];
    }
    const float inv_rms = rsqrtf(tot * kInvD + eps);
    const float scale_pre = WRITE_NORM ? inv_rms : (inv_rms * kWhtInvSqrt128);

    // Coalesced 4 x int8 (uint32_t) stores: one wave writes a contiguous 128 B per WHT block.
    int8_t* dst_q_row   = x_q_i8 + tok_off;
    float* dst_norm_row = WRITE_NORM ? (x_norm_out + tok_off) : nullptr;

    uint2 rounded[BLOCKS_PER_WAVE];
    float local_max = 0.0f;
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
        const float4 nw = norm_w
                              ? *reinterpret_cast<const float4*>(norm_w + col)
                              : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float v0 = mix[b].x * (scale_pre * nw.x);
        float v1 = mix[b].y * (scale_pre * nw.y);
        float v2 = mix[b].z * (scale_pre * nw.z);
        float v3 = mix[b].w * (scale_pre * nw.w);

        if constexpr (WRITE_NORM) {
            *reinterpret_cast<float4*>(dst_norm_row + col) = make_float4(v0, v1, v2, v3);
        }
        if (suh_f16 != nullptr) {
            const float4 su = k3_load_suh_f4(suh_f16, col);
            v0 *= su.x;
            v1 *= su.y;
            v2 *= su.z;
            v3 *= su.w;
        }

        k3_wht128_wave32<WRITE_NORM>(v0, v1, v2, v3, lane, kWhtInvSqrt128);
        rounded[b] = k3_pack4_out_u2<K3Dtype::FP16>(v0, v1, v2, v3);
        local_max = k3_absmax4_f16(rounded[b], local_max);
    }

    const float inv_s = k3_row_i8_scale(local_max, s_red_amax, row, s_x, tid, wave, lane);

    int32_t local_sum = 0;
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
        *reinterpret_cast<uint32_t*>(dst_q_row + col) = k3_quant4_i8(rounded[b], inv_s, local_sum);
    }
    k3_row_i8_sum(local_sum, s_red_isum, row, row_sum_xq, tid, wave, lane);
}

// Generic Kernel: any dim % 128 == 0, any num_res, element-aligned inputs.
//   Pass 1 (sum of squares) and pass 2 (norm -> WHT -> FP16 round -> absmax) re-read the streams
//   exactly like the generic fp24 kernel does; the FP16-rounded row is cached in LDS for the
//   quant pass when dim <= kToI8GenericCacheElems (else pass 3 recomputes it, same bits).
template <bool WRITE_NORM>
__global__ __launch_bounds__(kBlockThreads, 4)
void opus_k3_fused_norm_wht_fp24_to_i8_generic_kernel(
    const uint16_t* __restrict__ streams_hi,
    const uint8_t* __restrict__ streams_lo,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    const uint16_t* __restrict__ suh_f16,
    int8_t* __restrict__ x_q_i8,
    float* __restrict__ s_x,
    int32_t* __restrict__ row_sum_xq,
    float* __restrict__ x_norm_out,
    int32_t M,
    int32_t dim,
    int32_t num_res,
    float eps,
    int32_t raw_read_weights)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) {
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int32_t n_blocks = dim >> 7;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(num_res) * static_cast<size_t>(dim);
    const size_t tok_off = static_cast<size_t>(row) * static_cast<size_t>(dim);

    __shared__ float s_red[kWavesPerBlock];
    __shared__ float s_red_amax[kWavesPerBlock]; // own slot per wave: never reused while s_red is read
    __shared__ int32_t s_red_isum[kWavesPerBlock];
    __shared__ uint16_t s_cache[kToI8GenericCacheElems];
    const bool use_cache = (dim <= kToI8GenericCacheElems);

    float* dst_norm_row = WRITE_NORM ? (x_norm_out + tok_off) : nullptr;

    // Wide-res read of 4 consecutive elements (same fmaf order as the generic fp24 kernel).
    auto mix4 = [&](int32_t col, float4& acc) noexcept {
        acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int32_t s = 0; s < num_res; ++s) {
            const float rl  = read_logit[s];
            const float w_s = raw_read_weights ? rl : k3_dev_sigmoid_safe(rl);
            const size_t base_idx = row_off + static_cast<size_t>(s) * static_cast<size_t>(dim) + static_cast<size_t>(col);
            acc.x = fmaf(w_s, k3_dev_fp24_to_fp32(streams_hi[base_idx + 0u], streams_lo[base_idx + 0u]), acc.x);
            acc.y = fmaf(w_s, k3_dev_fp24_to_fp32(streams_hi[base_idx + 1u], streams_lo[base_idx + 1u]), acc.y);
            acc.z = fmaf(w_s, k3_dev_fp24_to_fp32(streams_hi[base_idx + 2u], streams_lo[base_idx + 2u]), acc.z);
            acc.w = fmaf(w_s, k3_dev_fp24_to_fp32(streams_hi[base_idx + 3u], streams_lo[base_idx + 3u]), acc.w);
        }
    };

    float sq = 0.0f;
    for (int32_t kb = wave; kb < n_blocks; kb += kWavesPerBlock) {
        const int32_t col = (kb << 7) + (lane << 2);
        float4 acc;
        mix4(col, acc);
        sq = fmaf(acc.x, acc.x, sq);
        sq = fmaf(acc.y, acc.y, sq);
        sq = fmaf(acc.z, acc.z, sq);
        sq = fmaf(acc.w, acc.w, sq);
    }

    sq = k3_wave32_sum(sq);
    if (lane == 0) {
        s_red[wave] = sq;
    }
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWavesPerBlock; ++w) {
        tot += s_red[w];
    }
    const float inv_rms = rsqrtf(tot / static_cast<float>(dim) + eps);

    // RMSNorm gain -> [x_norm] -> suh -> WHT-128 -> FP16 RNE bits (== legacy x_wht_out write).
    auto round4 = [&](int32_t col, const float4& acc, uint2& packed) noexcept {
        const float n0 = norm_w ? norm_w[col + 0] : 1.0f;
        const float n1 = norm_w ? norm_w[col + 1] : 1.0f;
        const float n2 = norm_w ? norm_w[col + 2] : 1.0f;
        const float n3 = norm_w ? norm_w[col + 3] : 1.0f;
        float v0 = acc.x * (inv_rms * n0);
        float v1 = acc.y * (inv_rms * n1);
        float v2 = acc.z * (inv_rms * n2);
        float v3 = acc.w * (inv_rms * n3);

        if constexpr (WRITE_NORM) {
            dst_norm_row[col + 0] = v0;
            dst_norm_row[col + 1] = v1;
            dst_norm_row[col + 2] = v2;
            dst_norm_row[col + 3] = v3;
        }
        if (suh_f16 != nullptr) {
            v0 *= __half2float(__ushort_as_half(suh_f16[col + 0]));
            v1 *= __half2float(__ushort_as_half(suh_f16[col + 1]));
            v2 *= __half2float(__ushort_as_half(suh_f16[col + 2]));
            v3 *= __half2float(__ushort_as_half(suh_f16[col + 3]));
        }

        k3_wht128_wave32<true>(v0, v1, v2, v3, lane, kWhtInvSqrt128);
        packed = k3_pack4_out_u2<K3Dtype::FP16>(v0, v1, v2, v3);
    };

    float local_max = 0.0f;
    for (int32_t kb = wave; kb < n_blocks; kb += kWavesPerBlock) {
        const int32_t col = (kb << 7) + (lane << 2);
        float4 acc;
        mix4(col, acc);
        uint2 packed;
        round4(col, acc, packed);
        if (use_cache) {
            s_cache[col + 0] = static_cast<uint16_t>(packed.x & 0xFFFFu);
            s_cache[col + 1] = static_cast<uint16_t>(packed.x >> 16);
            s_cache[col + 2] = static_cast<uint16_t>(packed.y & 0xFFFFu);
            s_cache[col + 3] = static_cast<uint16_t>(packed.y >> 16);
        }
        local_max = k3_absmax4_f16(packed, local_max);
    }

    const float inv_s = k3_row_i8_scale(local_max, s_red_amax, row, s_x, tid, wave, lane);

    int8_t* dst_q_row = x_q_i8 + tok_off;
    int32_t local_sum = 0;
    for (int32_t kb = wave; kb < n_blocks; kb += kWavesPerBlock) {
        const int32_t col = (kb << 7) + (lane << 2);
        uint2 packed;
        if (use_cache) {
            packed = make_uint2(
                static_cast<uint32_t>(s_cache[col + 0]) | (static_cast<uint32_t>(s_cache[col + 1]) << 16),
                static_cast<uint32_t>(s_cache[col + 2]) | (static_cast<uint32_t>(s_cache[col + 3]) << 16));
        } else {
            float4 acc;
            mix4(col, acc);
            round4(col, acc, packed);
        }
        *reinterpret_cast<uint32_t*>(dst_q_row + col) = k3_quant4_i8(packed, inv_s, local_sum);
    }
    k3_row_i8_sum(local_sum, s_red_isum, row, row_sum_xq, tid, wave, lane);
}

template <int BLOCKS_PER_WAVE, int R_RES, bool WRITE_SC_NORM>
__global__ __launch_bounds__(kBlockThreads, 4)
void opus_k3_dual_read_fp24_kernel(
    const uint16_t* __restrict__ streams_hi,
    const uint8_t* __restrict__ streams_lo,
    const float* __restrict__ read_logit_attn,
    const float* __restrict__ norm_w_attn,
    float* __restrict__ attn_norm_out,
    const float* __restrict__ read_logit_sc,
    const float* __restrict__ norm_w_sc,
    const uint16_t* __restrict__ suh_f16,
    uint16_t* __restrict__ x_wht_out,
    float* __restrict__ sc_norm_out,
    int32_t M,
    int32_t num_res,
    float eps)
{
    constexpr int D = BLOCKS_PER_WAVE * kWavesPerBlock * kWhtBlockSize;
    constexpr float kInvD = 1.0f / static_cast<float>(D);
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) {
        return;
    }
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float2 s_red[kWavesPerBlock];

    const int32_t r_cnt = (R_RES > 0) ? R_RES : num_res;
    const size_t tok_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    const size_t row_off = tok_off * static_cast<size_t>(r_cnt);
    const uint16_t* hi_row = streams_hi + row_off;
    const uint8_t*  lo_row = streams_lo + row_off;

    float4 mix_a[BLOCKS_PER_WAVE];
    float4 mix_s[BLOCKS_PER_WAVE];
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        mix_a[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        mix_s[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    auto accumulate = [&](int s) {
        const float wa = k3_dev_sigmoid_safe(read_logit_attn[s]);
        const float ws = k3_dev_sigmoid_safe(read_logit_sc[s]);
        const size_t s_base = static_cast<size_t>(s) * static_cast<size_t>(D);
        #pragma unroll
        for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
            const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
            const float4 sv = k3_load_fp24_f4(hi_row, lo_row, s_base + static_cast<size_t>(col));
            mix_a[b].x = fmaf(wa, sv.x, mix_a[b].x);
            mix_a[b].y = fmaf(wa, sv.y, mix_a[b].y);
            mix_a[b].z = fmaf(wa, sv.z, mix_a[b].z);
            mix_a[b].w = fmaf(wa, sv.w, mix_a[b].w);
            mix_s[b].x = fmaf(ws, sv.x, mix_s[b].x);
            mix_s[b].y = fmaf(ws, sv.y, mix_s[b].y);
            mix_s[b].z = fmaf(ws, sv.z, mix_s[b].z);
            mix_s[b].w = fmaf(ws, sv.w, mix_s[b].w);
        }
    };
    if constexpr (R_RES > 0) {
        #pragma unroll
        for (int s = 0; s < R_RES; ++s) accumulate(s);
    } else {
        for (int32_t s = 0; s < num_res; ++s) accumulate(s);
    }

    float sq_a = 0.0f;
    float sq_s = 0.0f;
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        sq_a = fmaf(mix_a[b].x, mix_a[b].x, sq_a);
        sq_a = fmaf(mix_a[b].y, mix_a[b].y, sq_a);
        sq_a = fmaf(mix_a[b].z, mix_a[b].z, sq_a);
        sq_a = fmaf(mix_a[b].w, mix_a[b].w, sq_a);
        sq_s = fmaf(mix_s[b].x, mix_s[b].x, sq_s);
        sq_s = fmaf(mix_s[b].y, mix_s[b].y, sq_s);
        sq_s = fmaf(mix_s[b].z, mix_s[b].z, sq_s);
        sq_s = fmaf(mix_s[b].w, mix_s[b].w, sq_s);
    }
    sq_a = k3_wave32_sum(sq_a);
    sq_s = k3_wave32_sum(sq_s);
    if (lane == 0) {
        s_red[wave] = make_float2(sq_a, sq_s);
    }
    __syncthreads();
    float tot_a = 0.0f;
    float tot_s = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWavesPerBlock; ++w) {
        const float2 r = s_red[w];
        tot_a += r.x;
        tot_s += r.y;
    }
    const float inv_a = rsqrtf(tot_a * kInvD + eps);
    const float inv_s = rsqrtf(tot_s * kInvD + eps);
    const float scale_pre = WRITE_SC_NORM ? inv_s : (inv_s * kWhtInvSqrt128);

    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
        const float4 one = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 na = norm_w_attn ? *reinterpret_cast<const float4*>(norm_w_attn + col) : one;
        *reinterpret_cast<float4*>(attn_norm_out + tok_off + col) = make_float4(
            mix_a[b].x * inv_a * na.x, mix_a[b].y * inv_a * na.y,
            mix_a[b].z * inv_a * na.z, mix_a[b].w * inv_a * na.w);

        const float4 ns = norm_w_sc ? *reinterpret_cast<const float4*>(norm_w_sc + col) : one;
        float v0 = mix_s[b].x * (scale_pre * ns.x);
        float v1 = mix_s[b].y * (scale_pre * ns.y);
        float v2 = mix_s[b].z * (scale_pre * ns.z);
        float v3 = mix_s[b].w * (scale_pre * ns.w);
        if constexpr (WRITE_SC_NORM) {
            *reinterpret_cast<float4*>(sc_norm_out + tok_off + col) = make_float4(v0, v1, v2, v3);
        }
        if (suh_f16 != nullptr) {
            const float4 su = k3_load_suh_f4(suh_f16, col);
            v0 *= su.x;
            v1 *= su.y;
            v2 *= su.z;
            v3 *= su.w;
        }
        k3_wht128_wave32<WRITE_SC_NORM>(v0, v1, v2, v3, lane, kWhtInvSqrt128);
        k3_store_wht128_uint4(x_wht_out + tok_off, col, lane, k3_pack4_out_u2<K3Dtype::FP16>(v0, v1, v2, v3));
    }
}

template <int BLOCKS_PER_WAVE, int R_RES, bool WRITE_NORM>
__global__ __launch_bounds__(kBlockThreads, 4)
void opus_k3_write_read_fp24_kernel(
    uint16_t* __restrict__ streams_hi,
    uint8_t* __restrict__ streams_lo,
    const float* __restrict__ update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    const uint16_t* __restrict__ suh_f16,
    uint16_t* __restrict__ x_wht_out,
    float* __restrict__ x_norm_out,
    int32_t M,
    int32_t num_res,
    float max_forget,
    float eps)
{
    constexpr int D = BLOCKS_PER_WAVE * kWavesPerBlock * kWhtBlockSize;
    constexpr float kInvD = 1.0f / static_cast<float>(D);
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) {
        return;
    }
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_red[kWavesPerBlock];

    const int32_t r_cnt = (R_RES > 0) ? R_RES : num_res;
    const size_t tok_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    const size_t row_off = tok_off * static_cast<size_t>(r_cnt);
    uint16_t* hi_row = streams_hi + row_off;
    uint8_t*  lo_row = streams_lo + row_off;

    float4 upd[BLOCKS_PER_WAVE];
    float4 mix[BLOCKS_PER_WAVE];
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
        upd[b] = *reinterpret_cast<const float4*>(update + tok_off + col);
        mix[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    auto write_and_mix = [&](int s) {
        const float w_s   = 2.0f * k3_dev_sigmoid_safe(write_logit[s]);
        const float rl    = retention_logit[s];
        const float neg   = (rl >= 0.0f) ? (__expf(-rl) / (1.0f + __expf(-rl))) : (1.0f / (1.0f + __expf(rl)));
        const float ret_s = 1.0f - max_forget * neg;
        const float r_s   = k3_dev_sigmoid_safe(read_logit[s]);
        const size_t s_base = static_cast<size_t>(s) * static_cast<size_t>(D);
        #pragma unroll
        for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
            const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
            const size_t off = s_base + static_cast<size_t>(col);
            float4 sv = k3_load_fp24_f4(hi_row, lo_row, off);
            sv.x = fmaf(sv.x, ret_s, upd[b].x * w_s);
            sv.y = fmaf(sv.y, ret_s, upd[b].y * w_s);
            sv.z = fmaf(sv.z, ret_s, upd[b].z * w_s);
            sv.w = fmaf(sv.w, ret_s, upd[b].w * w_s);
            k3_store_fp24_f4(hi_row, lo_row, off, sv);
            mix[b].x = fmaf(r_s, sv.x, mix[b].x);
            mix[b].y = fmaf(r_s, sv.y, mix[b].y);
            mix[b].z = fmaf(r_s, sv.z, mix[b].z);
            mix[b].w = fmaf(r_s, sv.w, mix[b].w);
        }
    };
    if constexpr (R_RES > 0) {
        #pragma unroll
        for (int s = 0; s < R_RES; ++s) write_and_mix(s);
    } else {
        for (int32_t s = 0; s < num_res; ++s) write_and_mix(s);
    }

    float sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        sq = fmaf(mix[b].x, mix[b].x, sq);
        sq = fmaf(mix[b].y, mix[b].y, sq);
        sq = fmaf(mix[b].z, mix[b].z, sq);
        sq = fmaf(mix[b].w, mix[b].w, sq);
    }
    sq = k3_wave32_sum(sq);
    if (lane == 0) {
        s_red[wave] = sq;
    }
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWavesPerBlock; ++w) {
        tot += s_red[w];
    }
    const float inv_rms = rsqrtf(tot * kInvD + eps);
    const float scale_pre = WRITE_NORM ? inv_rms : (inv_rms * kWhtInvSqrt128);

    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WAVE; ++b) {
        const int col = ((b * kWavesPerBlock + wave) << 7) + (lane << 2);
        const float4 nw = norm_w ? *reinterpret_cast<const float4*>(norm_w + col)
                                 : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float v0 = mix[b].x * (scale_pre * nw.x);
        float v1 = mix[b].y * (scale_pre * nw.y);
        float v2 = mix[b].z * (scale_pre * nw.z);
        float v3 = mix[b].w * (scale_pre * nw.w);
        if constexpr (WRITE_NORM) {
            *reinterpret_cast<float4*>(x_norm_out + tok_off + col) = make_float4(v0, v1, v2, v3);
        }
        if (suh_f16 != nullptr) {
            const float4 su = k3_load_suh_f4(suh_f16, col);
            v0 *= su.x;
            v1 *= su.y;
            v2 *= su.z;
            v3 *= su.w;
        }
        k3_wht128_wave32<WRITE_NORM>(v0, v1, v2, v3, lane, kWhtInvSqrt128);
        k3_store_wht128_uint4(x_wht_out + tok_off, col, lane, k3_pack4_out_u2<K3Dtype::FP16>(v0, v1, v2, v3));
    }
}

namespace {

template <K3Dtype OUT_DT, int BLOCKS_PER_WAVE, int R_RES>
bool dispatch_fp24_fast_flags(const OpusK3Fp24Params& p, hipStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned int>(p.M), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(kBlockThreads), 1u, 1u);
    const int32_t raw_w = p.raw_read_weights ? 1 : 0;
    const bool wn = (p.x_norm_out != nullptr);
    const bool xs = (p.xsum_out != nullptr);
    if (!wn && !xs) {
        opus_k3_fused_norm_wht_fp24_fast_kernel<OUT_DT, BLOCKS_PER_WAVE, R_RES, false, false>
            <<<grid, block, 0, stream>>>(
                p.streams_hi, p.streams_lo, p.read_logit, p.norm_w, p.suh_f16,
                p.x_wht_out, p.x_norm_out, p.xsum_out, p.M, p.num_res, p.eps, raw_w);
    } else if (wn && !xs) {
        opus_k3_fused_norm_wht_fp24_fast_kernel<OUT_DT, BLOCKS_PER_WAVE, R_RES, true, false>
            <<<grid, block, 0, stream>>>(
                p.streams_hi, p.streams_lo, p.read_logit, p.norm_w, p.suh_f16,
                p.x_wht_out, p.x_norm_out, p.xsum_out, p.M, p.num_res, p.eps, raw_w);
    } else if (!wn && xs) {
        opus_k3_fused_norm_wht_fp24_fast_kernel<OUT_DT, BLOCKS_PER_WAVE, R_RES, false, true>
            <<<grid, block, 0, stream>>>(
                p.streams_hi, p.streams_lo, p.read_logit, p.norm_w, p.suh_f16,
                p.x_wht_out, p.x_norm_out, p.xsum_out, p.M, p.num_res, p.eps, raw_w);
    } else {
        opus_k3_fused_norm_wht_fp24_fast_kernel<OUT_DT, BLOCKS_PER_WAVE, R_RES, true, true>
            <<<grid, block, 0, stream>>>(
                p.streams_hi, p.streams_lo, p.read_logit, p.norm_w, p.suh_f16,
                p.x_wht_out, p.x_norm_out, p.xsum_out, p.M, p.num_res, p.eps, raw_w);
    }
    return hipGetLastError() == hipSuccess;
}

template <K3Dtype OUT_DT, int BLOCKS_PER_WAVE>
bool dispatch_fp24_fast_r(const OpusK3Fp24Params& p, hipStream_t stream) noexcept {
    switch (p.num_res) {
        case 1:  return dispatch_fp24_fast_flags<OUT_DT, BLOCKS_PER_WAVE, 1>(p, stream);
        case 3:  return dispatch_fp24_fast_flags<OUT_DT, BLOCKS_PER_WAVE, 3>(p, stream);
        case 4:  return dispatch_fp24_fast_flags<OUT_DT, BLOCKS_PER_WAVE, 4>(p, stream);
        default: return dispatch_fp24_fast_flags<OUT_DT, BLOCKS_PER_WAVE, 0>(p, stream);
    }
}

template <K3Dtype OUT_DT>
bool dispatch_fp24_typed(const OpusK3Fp24Params& p, hipStream_t stream) noexcept {
    const bool aligned =
        k3_ptr_aligned(p.streams_hi, 7u) &&
        k3_ptr_aligned(p.streams_lo, 3u) &&
        k3_ptr_aligned(p.x_wht_out, 15u) &&
        k3_ptr_aligned(p.x_norm_out, 15u) &&
        k3_ptr_aligned(p.norm_w, 15u) &&
        k3_ptr_aligned(p.suh_f16, 7u);

    if (aligned && p.dim == 3072) {
        return dispatch_fp24_fast_r<OUT_DT, 3>(p, stream);
    }
    if (aligned && p.dim == 4096) {
        return dispatch_fp24_fast_r<OUT_DT, 4>(p, stream);
    }

    const dim3 grid(static_cast<unsigned int>(p.M), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(kBlockThreads), 1u, 1u);
    const int32_t out_aligned16 = k3_ptr_aligned(p.x_wht_out, 15u) ? 1 : 0;
    opus_k3_fused_norm_wht_fp24_generic_kernel<OUT_DT>
        <<<grid, block, 0, stream>>>(
            p.streams_hi, p.streams_lo, p.read_logit, p.norm_w, p.suh_f16,
            p.x_wht_out, p.x_norm_out, p.xsum_out,
            p.M, p.dim, p.num_res, p.eps, p.raw_read_weights ? 1 : 0, out_aligned16);
    return hipGetLastError() == hipSuccess;
}

template <int BLOCKS_PER_WAVE, int R_RES>
bool dispatch_fp24_to_i8_fast(const OpusK3Fp24ToI8Params& p, hipStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned int>(p.M), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(kBlockThreads), 1u, 1u);
    const int32_t raw_w = p.raw_read_weights ? 1 : 0;
    if (p.x_norm_out != nullptr) {
        opus_k3_fused_norm_wht_fp24_to_i8_fast_kernel<BLOCKS_PER_WAVE, R_RES, true>
            <<<grid, block, 0, stream>>>(
                p.streams_hi, p.streams_lo, p.read_logit, p.norm_w, p.suh_f16,
                p.x_q_i8, p.s_x, p.row_sum_xq, p.x_norm_out, p.M, p.num_res, p.eps, raw_w);
    } else {
        opus_k3_fused_norm_wht_fp24_to_i8_fast_kernel<BLOCKS_PER_WAVE, R_RES, false>
            <<<grid, block, 0, stream>>>(
                p.streams_hi, p.streams_lo, p.read_logit, p.norm_w, p.suh_f16,
                p.x_q_i8, p.s_x, p.row_sum_xq, p.x_norm_out, p.M, p.num_res, p.eps, raw_w);
    }
    return hipGetLastError() == hipSuccess;
}

template <int BLOCKS_PER_WAVE>
bool dispatch_fp24_to_i8_fast_r(const OpusK3Fp24ToI8Params& p, hipStream_t stream) noexcept {
    switch (p.num_res) {
        case 1:  return dispatch_fp24_to_i8_fast<BLOCKS_PER_WAVE, 1>(p, stream);
        case 3:  return dispatch_fp24_to_i8_fast<BLOCKS_PER_WAVE, 3>(p, stream);
        case 4:  return dispatch_fp24_to_i8_fast<BLOCKS_PER_WAVE, 4>(p, stream);
        default: return dispatch_fp24_to_i8_fast<BLOCKS_PER_WAVE, 0>(p, stream);
    }
}

bool dispatch_fp24_to_i8(const OpusK3Fp24ToI8Params& p, hipStream_t stream) noexcept {
    // x_q_i8 rows are written as uint32_t; the fast kernel additionally keeps the 16 B base
    // alignment the IU8 GEMM entry points require of x_q_i8.
    if (!k3_ptr_aligned(p.x_q_i8, 3u)) {
        return false;
    }

    const bool aligned =
        k3_ptr_aligned(p.streams_hi, 7u) &&
        k3_ptr_aligned(p.streams_lo, 3u) &&
        k3_ptr_aligned(p.x_q_i8, 15u) &&
        k3_ptr_aligned(p.x_norm_out, 15u) &&
        k3_ptr_aligned(p.norm_w, 15u) &&
        k3_ptr_aligned(p.suh_f16, 7u);

    if (aligned && p.dim == 3072) {
        return dispatch_fp24_to_i8_fast_r<3>(p, stream);
    }
    if (aligned && p.dim == 4096) {
        return dispatch_fp24_to_i8_fast_r<4>(p, stream);
    }

    const dim3 grid(static_cast<unsigned int>(p.M), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(kBlockThreads), 1u, 1u);
    const int32_t raw_w = p.raw_read_weights ? 1 : 0;
    if (p.x_norm_out != nullptr) {
        opus_k3_fused_norm_wht_fp24_to_i8_generic_kernel<true>
            <<<grid, block, 0, stream>>>(
                p.streams_hi, p.streams_lo, p.read_logit, p.norm_w, p.suh_f16,
                p.x_q_i8, p.s_x, p.row_sum_xq, p.x_norm_out,
                p.M, p.dim, p.num_res, p.eps, raw_w);
    } else {
        opus_k3_fused_norm_wht_fp24_to_i8_generic_kernel<false>
            <<<grid, block, 0, stream>>>(
                p.streams_hi, p.streams_lo, p.read_logit, p.norm_w, p.suh_f16,
                p.x_q_i8, p.s_x, p.row_sum_xq, p.x_norm_out,
                p.M, p.dim, p.num_res, p.eps, raw_w);
    }
    return hipGetLastError() == hipSuccess;
}

template <int BLOCKS_PER_WAVE, int R_RES>
void dispatch_dual_read_fp24(const OpusK3DualReadFp24Params& p, hipStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned int>(p.M), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(kBlockThreads), 1u, 1u);
    if (p.sc_norm_out != nullptr) {
        opus_k3_dual_read_fp24_kernel<BLOCKS_PER_WAVE, R_RES, true><<<grid, block, 0, stream>>>(
            p.streams_hi, p.streams_lo, p.read_logit_attn, p.norm_w_attn, p.attn_norm_out,
            p.read_logit_sc, p.norm_w_sc, p.suh_f16, p.x_wht_out, p.sc_norm_out, p.M, p.num_res, p.eps);
    } else {
        opus_k3_dual_read_fp24_kernel<BLOCKS_PER_WAVE, R_RES, false><<<grid, block, 0, stream>>>(
            p.streams_hi, p.streams_lo, p.read_logit_attn, p.norm_w_attn, p.attn_norm_out,
            p.read_logit_sc, p.norm_w_sc, p.suh_f16, p.x_wht_out, p.sc_norm_out, p.M, p.num_res, p.eps);
    }
}

template <int BLOCKS_PER_WAVE, int R_RES>
void dispatch_write_read_fp24(const OpusK3WriteReadFp24Params& p, hipStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned int>(p.M), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(kBlockThreads), 1u, 1u);
    if (p.x_norm_out != nullptr) {
        opus_k3_write_read_fp24_kernel<BLOCKS_PER_WAVE, R_RES, true><<<grid, block, 0, stream>>>(
            p.streams_hi, p.streams_lo, p.update, p.write_logit, p.retention_logit, p.read_logit, p.norm_w,
            p.suh_f16, p.x_wht_out, p.x_norm_out, p.M, p.num_res, p.max_forget, p.eps);
    } else {
        opus_k3_write_read_fp24_kernel<BLOCKS_PER_WAVE, R_RES, false><<<grid, block, 0, stream>>>(
            p.streams_hi, p.streams_lo, p.update, p.write_logit, p.retention_logit, p.read_logit, p.norm_w,
            p.suh_f16, p.x_wht_out, p.x_norm_out, p.M, p.num_res, p.max_forget, p.eps);
    }
}

} // namespace

bool launch_opus_k3_fused_norm_wht_fp24(
    const OpusK3Fp24Params& params,
    StreamHandle stream,
    bool force_enable)
{
    if (!force_enable && !opus_k3_fused_wht_enabled()) {
        return false;
    }
    if (!validate_opus_k3_fp24_params(params)) {
        return false;
    }
    if (params.out_dtype == K3Dtype::FP16) {
        return dispatch_fp24_typed<K3Dtype::FP16>(params, stream);
    }
    return dispatch_fp24_typed<K3Dtype::BF16>(params, stream);
}

bool launch_opus_k3_fused_norm_wht_fp24_to_i8(
    const OpusK3Fp24ToI8Params& params,
    StreamHandle stream,
    bool force_enable)
{
    if (!force_enable && !(opus_k3_direct_i8_enabled() && opus_k3_fused_wht_enabled())) {
        return false;
    }
    if (!validate_opus_k3_fp24_to_i8_params(params)) {
        return false;
    }
    return dispatch_fp24_to_i8(params, stream);
}

bool launch_opus_k3_dual_read_fp24(const OpusK3DualReadFp24Params& p, StreamHandle stream)
{
    if (!validate_opus_k3_dual_read_fp24_params(p) || (p.dim != 3072 && p.dim != 4096) ||
        !k3_ptr_aligned(p.streams_hi, 7u) || !k3_ptr_aligned(p.streams_lo, 3u) ||
        !k3_ptr_aligned(p.attn_norm_out, 15u) || !k3_ptr_aligned(p.x_wht_out, 15u) ||
        !k3_ptr_aligned(p.sc_norm_out, 15u) || !k3_ptr_aligned(p.norm_w_attn, 15u) ||
        !k3_ptr_aligned(p.norm_w_sc, 15u) || !k3_ptr_aligned(p.suh_f16, 7u)) {
        return false;
    }
    if (p.dim == 3072) {
        if (p.num_res == 3) dispatch_dual_read_fp24<3, 3>(p, stream);
        else                dispatch_dual_read_fp24<3, 0>(p, stream);
    } else {
        if (p.num_res == 3) dispatch_dual_read_fp24<4, 3>(p, stream);
        else                dispatch_dual_read_fp24<4, 0>(p, stream);
    }
    return true;
}

bool launch_opus_k3_write_read_fp24(const OpusK3WriteReadFp24Params& p, StreamHandle stream)
{
    if (!validate_opus_k3_write_read_fp24_params(p) || (p.dim != 3072 && p.dim != 4096) ||
        !k3_ptr_aligned(p.streams_hi, 7u) || !k3_ptr_aligned(p.streams_lo, 3u) ||
        !k3_ptr_aligned(p.update, 15u) || !k3_ptr_aligned(p.x_wht_out, 15u) ||
        !k3_ptr_aligned(p.x_norm_out, 15u) || !k3_ptr_aligned(p.norm_w, 15u) ||
        !k3_ptr_aligned(p.suh_f16, 7u)) {
        return false;
    }
    if (p.dim == 3072) {
        if (p.num_res == 3) dispatch_write_read_fp24<3, 3>(p, stream);
        else                dispatch_write_read_fp24<3, 0>(p, stream);
    } else {
        if (p.num_res == 3) dispatch_write_read_fp24<4, 3>(p, stream);
        else                dispatch_write_read_fp24<4, 0>(p, stream);
    }
    return true;
}

} // namespace opus_k3
} // namespace nemochonk
} // namespace hf

#else  // !NEFON_OPUS_K3_HAS_HIP

namespace hf {
namespace nemochonk {
namespace opus_k3 {

bool launch_opus_k3_fused_res_rmsnorm_wht128(
    const OpusK3Params& params,
    StreamHandle /*stream*/,
    bool force_enable)
{
    if (!force_enable && !opus_k3_fused_wht_enabled()) {
        return false;
    }
    return opus_k3_fused_res_rmsnorm_wht128_cpu(params);
}

bool launch_opus_k3_dual_read(const OpusK3DualReadParams& params, StreamHandle /*stream*/)
{
    return opus_k3_dual_read_cpu(params);
}

bool launch_opus_k3_write_read(const OpusK3WriteReadParams& params, StreamHandle /*stream*/)
{
    return opus_k3_write_read_cpu(params);
}

bool launch_opus_k3_fused_norm_wht_fp24(
    const OpusK3Fp24Params& params,
    StreamHandle /*stream*/,
    bool force_enable)
{
    if (!force_enable && !opus_k3_fused_wht_enabled()) {
        return false;
    }
    return opus_k3_fused_norm_wht_fp24_cpu(params);
}

bool launch_opus_k3_fused_norm_wht_fp24_to_i8(
    const OpusK3Fp24ToI8Params& params,
    StreamHandle /*stream*/,
    bool force_enable)
{
    if (!force_enable && !(opus_k3_direct_i8_enabled() && opus_k3_fused_wht_enabled())) {
        return false;
    }
    return opus_k3_fused_norm_wht_fp24_to_i8_cpu(params);
}

bool launch_opus_k3_dual_read_fp24(const OpusK3DualReadFp24Params& params, StreamHandle /*stream*/)
{
    return opus_k3_dual_read_fp24_cpu(params);
}

bool launch_opus_k3_write_read_fp24(const OpusK3WriteReadFp24Params& params, StreamHandle /*stream*/)
{
    return opus_k3_write_read_fp24_cpu(params);
}

} // namespace opus_k3
} // namespace nemochonk
} // namespace hf

#endif
