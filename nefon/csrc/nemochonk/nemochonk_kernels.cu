#include "nemochonk_kernels.cuh"
#include "nemochonk_stream_index.hpp"
#include "nemochonk_exact_union.hpp"
#include "env_compat.hpp"
#include "nemochonk_quant.cuh"
#include "nontemporal_load.cuh"
#include "../exl3_sm86/mcg_codebook.cuh"
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
#include "nemochonk_opus_k2_int4_scan.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__HIP_PLATFORM_AMD__) && defined(__linux__)
#include <unistd.h>
#endif

namespace hf {
namespace nemochonk {

namespace {

// ============================================================================
// Portable Host/Device Math & Warp Reduction Helpers
// ============================================================================

__host__ __device__ __forceinline__ float sigmoid_safe(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return (x >= 0.0f) ? (1.0f / (1.0f + __expf(-x)))
                       : (__expf(x) / (1.0f + __expf(x)));
#else
    return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x)))
                       : (std::exp(x) / (1.0f + std::exp(x)));
#endif
}

__host__ __device__ __forceinline__ float sigmoid_neg_safe(float x) noexcept {
    // Computes sigmoid(-x) = 1 / (1 + exp(x)) without overflow for large |x|.
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return (x >= 0.0f) ? (__expf(-x) / (1.0f + __expf(-x)))
                       : (1.0f / (1.0f + __expf(x)));
#else
    return (x >= 0.0f) ? (std::exp(-x) / (1.0f + std::exp(-x)))
                       : (1.0f / (1.0f + std::exp(x)));
#endif
}

__host__ __device__ __forceinline__ float silu_safe(float x) noexcept {
    return x * sigmoid_safe(x);
}

__host__ __device__ __forceinline__ float softplus_safe(float x) noexcept {
    if (x > 20.0f) {
        return x;
    }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return log1pf(__expf(x));
#else
    return std::log1p(std::exp(x));
#endif
}

// Portable host/device memcpy for unaligned-safe byte loads/stores.
__host__ __device__ __forceinline__ void dev_memcpy(void* dst, const void* src, size_t n) noexcept {
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(dst, src, n);
#elif defined(__CUDA_ARCH__)
    memcpy(dst, src, n);
#else
    std::memcpy(dst, src, n);
#endif
}

// Power-of-2 UE8M0 float scale >= amax / 448.0f (returns 1.0f when amax <= 0).
__host__ __device__ __forceinline__ float compute_ue8m0_scale_f32(float amax) noexcept {
    if (amax <= 0.0f) {
        return 1.0f;
    }
    float raw = amax * (1.0f / 448.0f);
    if (raw < 1e-30f) {
        raw = 1e-30f;
    } else if (raw > 1e30f) {
        raw = 1e30f;
    }
    const uint32_t bits = bitcast_f32_u32(raw);
    const uint32_t ceil_pow2 = (bits + 0x007FFFFFu) & 0x7F800000u;
    return bitcast_u32_f32(ceil_pow2);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float half_warp_allreduce_sum(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_min(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// Converts FP32 to monotonically order-preserving uint32_t key (NaNs map to 0).
__device__ __forceinline__ uint32_t f32_to_sortable_u32(float f) {
    uint32_t u = bitcast_f32_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0u;
    }
    if (u == 0x80000000u) {
        u = 0u; // Canonicalize -0.0f to +0.0f
    }
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__host__ __device__ __forceinline__ uint16_t nc_f32_to_fp16_bits(float f) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half_as_ushort(__float2half_rn(f));
#else
    const uint32_t u = bitcast_f32_u32(f);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu) | 1u);
    }
    if (abs_u >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        // Subnormal or zero in FP16 (exp < 113 -> 2^-14)
        if (abs_u <= 0x33000000u) {
            return sign; // <= 2^-25 rounds to 0 (ties-to-even at 2^-25)
        }
        const uint32_t exp = abs_u >> 23;
        const uint32_t m24 = 0x800000u | (abs_u & 0x7FFFFFu);
        const uint32_t shift = 126u - exp; // in [14, 24]
        uint32_t mant = m24 >> shift;
        const uint32_t rem = m24 & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (mant & 1u))) {
            ++mant;
        }
        return static_cast<uint16_t>(sign | mant);
    }
    uint32_t h_exp = (abs_u >> 23) - 112u;
    uint32_t h_mant = (abs_u & 0x7FFFFFu) >> 13;
    const uint32_t rem = abs_u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0u;
            ++h_exp;
        }
    }
    if (h_exp >= 31u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
#endif
}

__host__ __device__ __forceinline__ float nc_fp16_bits_to_f32(uint16_t h) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t f_bits = 0;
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
    return bitcast_u32_f32(f_bits);
#endif
}

__host__ __device__ __forceinline__ int8_t nc_round_clamp_i8(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    float r = rintf(x);
    r = fminf(fmaxf(r, -127.0f), 127.0f);
#else
    float r = std::nearbyintf(x);
    if (r < -127.0f) r = -127.0f;
    if (r > 127.0f) r = 127.0f;
#endif
    return static_cast<int8_t>(static_cast<int>(r));
}

__host__ __device__ __forceinline__ int nc_round_clamp_int(float x, float lo, float hi) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    float r = rintf(x);
    r = fminf(fmaxf(r, lo), hi);
#else
    float r = std::nearbyintf(x);
    if (r < lo) r = lo;
    if (r > hi) r = hi;
#endif
    return static_cast<int>(r);
}

// ============================================================================
// 1. Wide Residual Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void wide_res_init_kernel(
    const float* __restrict__ emb,
    float* __restrict__ streams,
    int M, int H, int num_res)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
    if (idx >= total) {
        return;
    }
    const int m = static_cast<int>(idx / static_cast<size_t>(H));
    const int d = static_cast<int>(idx - static_cast<size_t>(m) * static_cast<size_t>(H));
    const float v = emb[idx];
    float* dst = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H) + d;
    for (int s = 0; s < num_res; ++s) {
        dst[static_cast<size_t>(s) * static_cast<size_t>(H)] = v;
    }
}

// Zero-spill vectorized float4 fast path for H % 128 == 0 && H in [128, 4096].
// Uses 256 threads (8 warps, 3 float4/thread for H=3072 -> up to 4 CTAs/CU, 3x smaller barriers!).
template <int F4_ITERS, bool CHECK_BOUNDS>
__global__ __launch_bounds__(256)
void wide_res_read_rmsnorm_f4_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int M, int H, int num_res, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_r[32];
    __shared__ float s_red[8];
    if (tid < num_res && tid < 32) {
        s_r[tid] = sigmoid_safe(read_logit[tid]);
    }
    __syncthreads();

    const float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
    float4 mix[F4_ITERS];
    float sq = 0.0f;
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        mix[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < num_res; ++s) {
                const float r_s = (s < 32) ? s_r[s] : sigmoid_safe(read_logit[s]);
                const float4 sv = *reinterpret_cast<const float4*>(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d4);
                acc.x = fmaf(r_s, sv.x, acc.x);
                acc.y = fmaf(r_s, sv.y, acc.y);
                acc.z = fmaf(r_s, sv.z, acc.z);
                acc.w = fmaf(r_s, sv.w, acc.w);
            }
            mix[it] = acc;
            sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, sq))));
        }
    }

    sq = warp_reduce_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nwarps) ? s_red[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv = s_red[0];
    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            const float4 nw = norm_w ? *reinterpret_cast<const float4*>(norm_w + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            *reinterpret_cast<float4*>(out + tok_off + d4) = make_float4(
                mix[it].x * inv * nw.x, mix[it].y * inv * nw.y, mix[it].z * inv * nw.z, mix[it].w * inv * nw.w);
        }
    }
}

__device__ __forceinline__ float wr_uniform_f32(float v) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    return bitcast_u32_f32(__builtin_amdgcn_readfirstlane(bitcast_f32_u32(v)));
#else
    return v;
#endif
}

template <int F4_ITERS, bool CHECK_BOUNDS>
__global__ __launch_bounds__(256)
void wide_res_write_f4_s3_kernel(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    int M, int H)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;

    const float w0   = wr_uniform_f32(2.0f * sigmoid_safe(write_logit[0]));
    const float w1   = wr_uniform_f32(2.0f * sigmoid_safe(write_logit[1]));
    const float w2   = wr_uniform_f32(2.0f * sigmoid_safe(write_logit[2]));
    const float ret0 = wr_uniform_f32(1.0f - max_forget * sigmoid_neg_safe(retention_logit[0]));
    const float ret1 = wr_uniform_f32(1.0f - max_forget * sigmoid_neg_safe(retention_logit[1]));
    const float ret2 = wr_uniform_f32(1.0f - max_forget * sigmoid_neg_safe(retention_logit[2]));

    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    const size_t h_sz = static_cast<size_t>(H);
    float* base = streams + static_cast<size_t>(m) * 3ULL * h_sz;
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            float4 u = update ? *reinterpret_cast<const float4*>(update + tok_off + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (extra_update) {
                const float4 eu = *reinterpret_cast<const float4*>(extra_update + tok_off + d4);
                u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
            }
            float4* sp0 = reinterpret_cast<float4*>(base + d4);
            float4* sp1 = reinterpret_cast<float4*>(base + h_sz + d4);
            float4* sp2 = reinterpret_cast<float4*>(base + 2ULL * h_sz + d4);
            const float4 o0 = *sp0;
            const float4 o1 = *sp1;
            const float4 o2 = *sp2;
            *sp0 = make_float4(fmaf(o0.x, ret0, u.x * w0), fmaf(o0.y, ret0, u.y * w0),
                               fmaf(o0.z, ret0, u.z * w0), fmaf(o0.w, ret0, u.w * w0));
            *sp1 = make_float4(fmaf(o1.x, ret1, u.x * w1), fmaf(o1.y, ret1, u.y * w1),
                               fmaf(o1.z, ret1, u.z * w1), fmaf(o1.w, ret1, u.w * w1));
            *sp2 = make_float4(fmaf(o2.x, ret2, u.x * w2), fmaf(o2.y, ret2, u.y * w2),
                               fmaf(o2.z, ret2, u.z * w2), fmaf(o2.w, ret2, u.w * w2));
        }
    }
}

template <int F4_ITERS, bool CHECK_BOUNDS, int S_FIXED = 0>
__global__ __launch_bounds__(256)
void wide_res_write_and_dual_read_rmsnorm_f4_kernel(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int M, int H, int num_res, float eps,
    int read_limit_m)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const bool do_read = (m < read_limit_m);
    const bool has_out2 = do_read && (out2 != nullptr && read_logit2 != nullptr);
    const int eff_res = (S_FIXED > 0) ? S_FIXED : num_res;

    constexpr int S_ARR = (S_FIXED > 0) ? 1 : 32;
    __shared__ float s_w[S_ARR];
    __shared__ float s_ret[S_ARR];
    __shared__ float s_r1[S_ARR];
    __shared__ float s_r2[S_ARR];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];

    float w_reg[S_FIXED > 0 ? S_FIXED : 1];
    float ret_reg[S_FIXED > 0 ? S_FIXED : 1];
    float r1_reg[S_FIXED > 0 ? S_FIXED : 1];
    float r2_reg[S_FIXED > 0 ? S_FIXED : 1];

    if constexpr (S_FIXED == 3) {
        w_reg[0]   = wr_uniform_f32(2.0f * sigmoid_safe(write_logit[0]));
        w_reg[1]   = wr_uniform_f32(2.0f * sigmoid_safe(write_logit[1]));
        w_reg[2]   = wr_uniform_f32(2.0f * sigmoid_safe(write_logit[2]));
        ret_reg[0] = wr_uniform_f32(1.0f - max_forget * sigmoid_neg_safe(retention_logit[0]));
        ret_reg[1] = wr_uniform_f32(1.0f - max_forget * sigmoid_neg_safe(retention_logit[1]));
        ret_reg[2] = wr_uniform_f32(1.0f - max_forget * sigmoid_neg_safe(retention_logit[2]));
        r1_reg[0] = r1_reg[1] = r1_reg[2] = 0.0f;
        r2_reg[0] = r2_reg[1] = r2_reg[2] = 0.0f;
        if (do_read) {
            r1_reg[0] = wr_uniform_f32(sigmoid_safe(read_logit1[0]));
            r1_reg[1] = wr_uniform_f32(sigmoid_safe(read_logit1[1]));
            r1_reg[2] = wr_uniform_f32(sigmoid_safe(read_logit1[2]));
            if (has_out2) {
                r2_reg[0] = wr_uniform_f32(sigmoid_safe(read_logit2[0]));
                r2_reg[1] = wr_uniform_f32(sigmoid_safe(read_logit2[1]));
                r2_reg[2] = wr_uniform_f32(sigmoid_safe(read_logit2[2]));
            }
        }
    } else {
        if (tid < eff_res && tid < 32) {
            s_w[tid]   = 2.0f * sigmoid_safe(write_logit[tid]);
            s_ret[tid] = 1.0f - max_forget * sigmoid_neg_safe(retention_logit[tid]);
            if (do_read) {
                s_r1[tid]  = sigmoid_safe(read_logit1[tid]);
                if (has_out2) {
                    s_r2[tid] = sigmoid_safe(read_logit2[tid]);
                }
            }
        }
        __syncthreads();
    }

    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(eff_res) * static_cast<size_t>(H);
    float4 mix1[F4_ITERS];
    float4 mix2[F4_ITERS];
    float sq1 = 0.0f;
    float sq2 = 0.0f;

#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        mix1[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        mix2[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            float4 u = update ? *reinterpret_cast<const float4*>(update + tok_off + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (extra_update) {
                const float4 eu = *reinterpret_cast<const float4*>(extra_update + tok_off + d4);
                u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
            }
            float4 m1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 m2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (S_FIXED == 3) {
#pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const float w_s   = w_reg[s];
                    const float ret_s = ret_reg[s];
                    float4* sp = reinterpret_cast<float4*>(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d4);
                    const float4 oldv = *sp;
                    const float4 upd = make_float4(
                        fmaf(oldv.x, ret_s, u.x * w_s),
                        fmaf(oldv.y, ret_s, u.y * w_s),
                        fmaf(oldv.z, ret_s, u.z * w_s),
                        fmaf(oldv.w, ret_s, u.w * w_s));
                    *sp = upd;
                    if (do_read) {
                        const float r1_s = r1_reg[s];
                        m1.x = fmaf(r1_s, upd.x, m1.x);
                        m1.y = fmaf(r1_s, upd.y, m1.y);
                        m1.z = fmaf(r1_s, upd.z, m1.z);
                        m1.w = fmaf(r1_s, upd.w, m1.w);
                        if (has_out2) {
                            const float r2_s = r2_reg[s];
                            m2.x = fmaf(r2_s, upd.x, m2.x);
                            m2.y = fmaf(r2_s, upd.y, m2.y);
                            m2.z = fmaf(r2_s, upd.z, m2.z);
                            m2.w = fmaf(r2_s, upd.w, m2.w);
                        }
                    }
                }
            } else {
                for (int s = 0; s < eff_res; ++s) {
                    const float w_s   = (s < 32) ? s_w[s]   : (2.0f * sigmoid_safe(write_logit[s]));
                    const float ret_s = (s < 32) ? s_ret[s] : (1.0f - max_forget * sigmoid_neg_safe(retention_logit[s]));
                    float4* sp = reinterpret_cast<float4*>(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d4);
                    const float4 oldv = *sp;
                    const float4 upd = make_float4(
                        fmaf(oldv.x, ret_s, u.x * w_s),
                        fmaf(oldv.y, ret_s, u.y * w_s),
                        fmaf(oldv.z, ret_s, u.z * w_s),
                        fmaf(oldv.w, ret_s, u.w * w_s));
                    *sp = upd;
                    if (do_read) {
                        const float r1_s = (s < 32) ? s_r1[s] : sigmoid_safe(read_logit1[s]);
                        m1.x = fmaf(r1_s, upd.x, m1.x);
                        m1.y = fmaf(r1_s, upd.y, m1.y);
                        m1.z = fmaf(r1_s, upd.z, m1.z);
                        m1.w = fmaf(r1_s, upd.w, m1.w);
                        if (has_out2) {
                            const float r2_s = (s < 32) ? s_r2[s] : sigmoid_safe(read_logit2[s]);
                            m2.x = fmaf(r2_s, upd.x, m2.x);
                            m2.y = fmaf(r2_s, upd.y, m2.y);
                            m2.z = fmaf(r2_s, upd.z, m2.z);
                            m2.w = fmaf(r2_s, upd.w, m2.w);
                        }
                    }
                }
            }
            if (do_read) {
                mix1[it] = m1;
                sq1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, fmaf(m1.w, m1.w, sq1))));
                if (has_out2) {
                    mix2[it] = m2;
                    sq2 = fmaf(m2.x, m2.x, fmaf(m2.y, m2.y, fmaf(m2.z, m2.z, fmaf(m2.w, m2.w, sq2))));
                }
            }
        }
    }

    if (!do_read) {
        return;
    }

    sq1 = warp_reduce_sum(sq1);
    if (lane == 0) s_red1[warp] = sq1;
    if (has_out2) {
        sq2 = warp_reduce_sum(sq2);
        if (lane == 0) s_red2[warp] = sq2;
    }
    __syncthreads();
    if (warp == 0) {
        float t1 = warp_reduce_sum((lane < nwarps) ? s_red1[lane] : 0.0f);
        if (lane == 0) s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
        if (has_out2) {
            float t2 = warp_reduce_sum((lane < nwarps) ? s_red2[lane] : 0.0f);
            if (lane == 0) s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float inv1 = s_red1[0];
    const float inv2 = has_out2 ? s_red2[0] : 0.0f;
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            const float4 nw1 = norm_w1 ? *reinterpret_cast<const float4*>(norm_w1 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            *reinterpret_cast<float4*>(out1 + tok_off + d4) = make_float4(
                mix1[it].x * inv1 * nw1.x, mix1[it].y * inv1 * nw1.y, mix1[it].z * inv1 * nw1.z, mix1[it].w * inv1 * nw1.w);
            if (has_out2) {
                const float4 nw2 = norm_w2 ? *reinterpret_cast<const float4*>(norm_w2 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                *reinterpret_cast<float4*>(out2 + tok_off + d4) = make_float4(
                    mix2[it].x * inv2 * nw2.x, mix2[it].y * inv2 * nw2.y, mix2[it].z * inv2 * nw2.z, mix2[it].w * inv2 * nw2.w);
            }
        }
    }
}

template <int F4_ITERS, bool CHECK_BOUNDS>
__global__ __launch_bounds__(256)
void rmsnorm_f32_f4_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int M, int H, float eps,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);

    float4 v[F4_ITERS];
    float sq = 0.0f;
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        v[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!CHECK_BOUNDS || idx4 < H4) {
            const float4 vi = *reinterpret_cast<const float4*>(x + tok_off + (idx4 << 2));
            v[it] = vi;
            sq = fmaf(vi.x, vi.x, fmaf(vi.y, vi.y, fmaf(vi.z, vi.z, fmaf(vi.w, vi.w, sq))));
        }
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_reduce_sum((lane < nwarps) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv = s_red[0];
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            const float4 nw = w ? *reinterpret_cast<const float4*>(w + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            *reinterpret_cast<float4*>(out + tok_off + d4) = make_float4(
                v[it].x * inv * nw.x, v[it].y * inv * nw.y, v[it].z * inv * nw.z, v[it].w * inv * nw.w);
        }
    }
}

__global__ __launch_bounds__(256)
void wide_res_read_rmsnorm_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int M, int H, int num_res, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_r[32];
    __shared__ float s_red[8];

    if (tid < num_res && tid < 32) {
        s_r[tid] = sigmoid_safe(ld_weight<false>(read_logit + tid));
    }
    __syncthreads();

    const float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);

    constexpr int MAX_REG = 16; // caches up to H = 4096 in registers
    float reg[MAX_REG];
    float sq = 0.0f;

    int reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        float mix = 0.0f;
        for (int s = 0; s < num_res; ++s) {
            const float r_s = (s < 32) ? s_r[s] : sigmoid_safe(read_logit[s]);
            mix = fmaf(r_s, base[static_cast<size_t>(s) * static_cast<size_t>(H) + d], mix);
        }
        if (reg_idx < MAX_REG) {
            reg[reg_idx] = mix;
        }
        ++reg_idx;
        sq = fmaf(mix, mix, sq);
    }

    sq = warp_reduce_sum(sq);
    if (lane == 0) {
        s_red[warp] = sq;
    }
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) {
            tot += s_red[i];
        }
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv = s_red[0];
    float* dst = out + static_cast<size_t>(m) * static_cast<size_t>(H);

    reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        float mix = 0.0f;
        if (reg_idx < MAX_REG) {
            mix = reg[reg_idx];
        } else {
            for (int s = 0; s < num_res; ++s) {
                const float r_s = (s < 32) ? s_r[s] : sigmoid_safe(read_logit[s]);
                mix = fmaf(r_s, base[static_cast<size_t>(s) * static_cast<size_t>(H) + d], mix);
            }
        }
        ++reg_idx;
        const float w = norm_w ? ld_weight<false>(norm_w + d) : 1.0f;
        dst[d] = mix * inv * w;
    }
}

__global__ __launch_bounds__(256)
void wide_res_write_kernel(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    int M, int H, int num_res)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);

    __shared__ float s_w[32];
    __shared__ float s_ret[32];
    if (threadIdx.x < static_cast<unsigned int>(num_res) && threadIdx.x < 32u) {
        const int s = static_cast<int>(threadIdx.x);
        s_w[s] = 2.0f * sigmoid_safe(ld_weight<false>(write_logit + s));
        s_ret[s] = 1.0f - max_forget * sigmoid_neg_safe(ld_weight<false>(retention_logit + s));
    }
    __syncthreads();

    if (idx >= total) {
        return;
    }
    const int m = static_cast<int>(idx / static_cast<size_t>(H));
    const int d = static_cast<int>(idx - static_cast<size_t>(m) * static_cast<size_t>(H));
    const float u = (update ? update[idx] : 0.0f) + (extra_update ? extra_update[idx] : 0.0f);

    float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H) + d;
    for (int s = 0; s < num_res; ++s) {
        const float w_s = (s < 32) ? s_w[s] : (2.0f * sigmoid_safe(write_logit[s]));
        const float ret_s = (s < 32) ? s_ret[s] : (1.0f - max_forget * sigmoid_neg_safe(retention_logit[s]));
        const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H);
        base[off] = fmaf(base[off], ret_s, u * w_s);
    }
}

__global__ __launch_bounds__(256)
void wide_res_write_and_dual_read_rmsnorm_kernel(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int M, int H, int num_res, float eps,
    int read_limit_m)
{
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool do_read = (m < read_limit_m);
    const bool has_out2 = do_read && (out2 != nullptr && read_logit2 != nullptr);

    __shared__ float s_w[32];
    __shared__ float s_ret[32];
    __shared__ float s_r1[32];
    __shared__ float s_r2[32];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];

    if (tid < num_res && tid < 32) {
        s_w[tid]   = 2.0f * sigmoid_safe(ld_weight<false>(write_logit + tid));
        s_ret[tid] = 1.0f - max_forget * sigmoid_neg_safe(ld_weight<false>(retention_logit + tid));
        if (do_read) {
            s_r1[tid]  = sigmoid_safe(ld_weight<false>(read_logit1 + tid));
            if (has_out2) {
                s_r2[tid] = sigmoid_safe(ld_weight<false>(read_logit2 + tid));
            }
        }
    }
    __syncthreads();

    float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);

    constexpr int MAX_REG = 16;
    float reg1[MAX_REG];
    float reg2[MAX_REG];
    float sq1 = 0.0f;
    float sq2 = 0.0f;

    int reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        const float u = (update ? update[tok_off + d] : 0.0f) +
                        (extra_update ? extra_update[tok_off + d] : 0.0f);
        float mix1 = 0.0f;
        float mix2 = 0.0f;
        for (int s = 0; s < num_res; ++s) {
            const float w_s   = (s < 32) ? s_w[s]   : (2.0f * sigmoid_safe(write_logit[s]));
            const float ret_s = (s < 32) ? s_ret[s] : (1.0f - max_forget * sigmoid_neg_safe(retention_logit[s]));
            const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + d;
            const float updated = fmaf(base[off], ret_s, u * w_s);
            base[off] = updated;
            if (do_read) {
                const float r1_s = (s < 32) ? s_r1[s] : sigmoid_safe(read_logit1[s]);
                mix1 = fmaf(r1_s, updated, mix1);
                if (has_out2) {
                    const float r2_s = (s < 32) ? s_r2[s] : sigmoid_safe(read_logit2[s]);
                    mix2 = fmaf(r2_s, updated, mix2);
                }
            }
        }
        if (do_read) {
            if (reg_idx < MAX_REG) {
                reg1[reg_idx] = mix1;
                if (has_out2) {
                    reg2[reg_idx] = mix2;
                }
            }
            ++reg_idx;
            sq1 = fmaf(mix1, mix1, sq1);
            if (has_out2) {
                sq2 = fmaf(mix2, mix2, sq2);
            }
        }
    }

    if (!do_read) {
        return;
    }

    sq1 = warp_reduce_sum(sq1);
    if (has_out2) {
        sq2 = warp_reduce_sum(sq2);
    }
    if (lane == 0) {
        s_red1[warp] = sq1;
        if (has_out2) {
            s_red2[warp] = sq2;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float t1 = 0.0f;
        float t2 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            t1 += s_red1[i];
            if (has_out2) {
                t2 += s_red2[i];
            }
        }
        s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
        if (has_out2) {
            s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float inv1 = s_red1[0];
    const float inv2 = has_out2 ? s_red2[0] : 0.0f;
    float* dst1 = out1 + tok_off;
    float* dst2 = has_out2 ? (out2 + tok_off) : nullptr;

    reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        float mix1 = 0.0f;
        float mix2 = 0.0f;
        if (reg_idx < MAX_REG) {
            mix1 = reg1[reg_idx];
            if (has_out2) {
                mix2 = reg2[reg_idx];
            }
        } else {
            for (int s = 0; s < num_res; ++s) {
                const float sv = base[static_cast<size_t>(s) * static_cast<size_t>(H) + d];
                const float r1_s = (s < 32) ? s_r1[s] : sigmoid_safe(read_logit1[s]);
                mix1 = fmaf(r1_s, sv, mix1);
                if (has_out2) {
                    const float r2_s = (s < 32) ? s_r2[s] : sigmoid_safe(read_logit2[s]);
                    mix2 = fmaf(r2_s, sv, mix2);
                }
            }
        }
        ++reg_idx;
        dst1[d] = mix1 * inv1 * (norm_w1 ? ld_weight<true>(norm_w1 + d) : 1.0f);
        if (has_out2) {
            dst2[d] = mix2 * inv2 * (norm_w2 ? ld_weight<true>(norm_w2 + d) : 1.0f);
        }
    }
}

// Fused WideWrite + Conditional Decensor (mean_r(streams) projection, rank <= 8) + Dual WideRead+RMSNorm.
// Uses 256 threads (8 warps, 3 float4/thread for H=3072 -> up to 4 CTAs/CU, 3x smaller barriers!).
template <int F4_ITERS, bool CHECK_BOUNDS>
__global__ __launch_bounds__(256)
void wide_res_write_decensor_and_dual_read_rmsnorm_f4_kernel(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ dec_dirs,
    const float* __restrict__ dec_taus,
    const float* __restrict__ dec_layer_weight,
    const float* __restrict__ dec_mode_strength,
    int dec_rank,
    float dec_tau_scale,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int M, int H, int num_res, float eps)
{
    constexpr int MAX_DEC_K = 8;
    constexpr int MAX_RES   = 4;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const bool has_out1 = (out1 != nullptr && read_logit1 != nullptr);
    const bool has_out2 = (out2 != nullptr && read_logit2 != nullptr);

    __shared__ float s_w[MAX_RES];
    __shared__ float s_ret[MAX_RES];
    __shared__ float s_r1[MAX_RES];
    __shared__ float s_r2[MAX_RES];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];
    __shared__ float s_warp_dec[8][MAX_DEC_K];
    __shared__ float s_coeff[MAX_DEC_K];

    if (tid < num_res && tid < MAX_RES) {
        s_w[tid]   = 2.0f * sigmoid_safe(write_logit[tid]);
        s_ret[tid] = 1.0f - max_forget * sigmoid_neg_safe(retention_logit[tid]);
        if (has_out1) s_r1[tid] = sigmoid_safe(read_logit1[tid]);
        if (has_out2) s_r2[tid] = sigmoid_safe(read_logit2[tid]);
    }
    __syncthreads();

    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);

    const float eff_strength = (dec_dirs != nullptr && dec_taus != nullptr &&
                                dec_layer_weight != nullptr && dec_mode_strength != nullptr &&
                                dec_rank > 0)
        ? ((*dec_mode_strength) * (*dec_layer_weight))
        : 0.0f;

    float4 upd[F4_ITERS][MAX_RES];
    float dot_dec[MAX_DEC_K];
#pragma unroll
    for (int j = 0; j < MAX_DEC_K; ++j) dot_dec[j] = 0.0f;

    const float inv_r = 1.0f / static_cast<float>(num_res);
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            float4 u = update ? *reinterpret_cast<const float4*>(update + tok_off + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (extra_update) {
                const float4 eu = *reinterpret_cast<const float4*>(extra_update + tok_off + d4);
                u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
            }
            float4 h4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < num_res; ++s) {
                const float w_s   = s_w[s];
                const float ret_s = s_ret[s];
                const float4 oldv = *reinterpret_cast<const float4*>(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d4);
                upd[it][s] = make_float4(
                    fmaf(oldv.x, ret_s, u.x * w_s),
                    fmaf(oldv.y, ret_s, u.y * w_s),
                    fmaf(oldv.z, ret_s, u.z * w_s),
                    fmaf(oldv.w, ret_s, u.w * w_s));
                h4.x += upd[it][s].x; h4.y += upd[it][s].y; h4.z += upd[it][s].z; h4.w += upd[it][s].w;
            }
            if (eff_strength > 0.0f) {
                h4.x *= inv_r; h4.y *= inv_r; h4.z *= inv_r; h4.w *= inv_r;
                for (int j = 0; j < dec_rank; ++j) {
                    const float4 dj = *reinterpret_cast<const float4*>(
                        dec_dirs + static_cast<size_t>(j) * static_cast<size_t>(H) + d4);
                    dot_dec[j] = fmaf(h4.x, dj.x, fmaf(h4.y, dj.y, fmaf(h4.z, dj.z, fmaf(h4.w, dj.w, dot_dec[j]))));
                }
            }
        }
    }

    if (eff_strength > 0.0f) {
        for (int j = 0; j < dec_rank; ++j) {
            const float v = warp_reduce_sum(dot_dec[j]);
            if (lane == 0) s_warp_dec[warp][j] = v;
        }
        __syncthreads();
        if (tid < dec_rank) {
            float p = 0.0f;
            for (int w = 0; w < nwarps; ++w) p += s_warp_dec[w][tid];
            const float excess = p - dec_taus[tid] * dec_tau_scale;
            s_coeff[tid] = (excess > 0.0f) ? (eff_strength * excess) : 0.0f;
        }
        __syncthreads();

        int any_active = 0;
        for (int j = 0; j < dec_rank; ++j) {
            if (s_coeff[j] > 0.0f) any_active = 1;
        }
        if (any_active) {
#pragma unroll
            for (int it = 0; it < F4_ITERS; ++it) {
                const int idx4 = tid + it * 256;
                if (!CHECK_BOUNDS || idx4 < H4) {
                    const int d4 = idx4 << 2;
                    float4 delta = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int j = 0; j < dec_rank; ++j) {
                        const float c = s_coeff[j];
                        if (c > 0.0f) {
                            const float4 dj = *reinterpret_cast<const float4*>(
                                dec_dirs + static_cast<size_t>(j) * static_cast<size_t>(H) + d4);
                            delta.x = fmaf(c, dj.x, delta.x);
                            delta.y = fmaf(c, dj.y, delta.y);
                            delta.z = fmaf(c, dj.z, delta.z);
                            delta.w = fmaf(c, dj.w, delta.w);
                        }
                    }
                    for (int s = 0; s < num_res; ++s) {
                        upd[it][s].x -= delta.x;
                        upd[it][s].y -= delta.y;
                        upd[it][s].z -= delta.z;
                        upd[it][s].w -= delta.w;
                    }
                }
            }
        }
    }

    float4 mix1[F4_ITERS];
    float4 mix2[F4_ITERS];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        mix1[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        mix2[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            float4 m1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 m2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < num_res; ++s) {
                *reinterpret_cast<float4*>(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d4) = upd[it][s];
                if (has_out1) {
                    const float r1_s = s_r1[s];
                    m1.x = fmaf(r1_s, upd[it][s].x, m1.x);
                    m1.y = fmaf(r1_s, upd[it][s].y, m1.y);
                    m1.z = fmaf(r1_s, upd[it][s].z, m1.z);
                    m1.w = fmaf(r1_s, upd[it][s].w, m1.w);
                }
                if (has_out2) {
                    const float r2_s = s_r2[s];
                    m2.x = fmaf(r2_s, upd[it][s].x, m2.x);
                    m2.y = fmaf(r2_s, upd[it][s].y, m2.y);
                    m2.z = fmaf(r2_s, upd[it][s].z, m2.z);
                    m2.w = fmaf(r2_s, upd[it][s].w, m2.w);
                }
            }
            if (has_out1) {
                mix1[it] = m1;
                sq1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, fmaf(m1.w, m1.w, sq1))));
            }
            if (has_out2) {
                mix2[it] = m2;
                sq2 = fmaf(m2.x, m2.x, fmaf(m2.y, m2.y, fmaf(m2.z, m2.z, fmaf(m2.w, m2.w, sq2))));
            }
        }
    }

    if (!has_out1 && !has_out2) {
        return;
    }

    if (has_out1) {
        sq1 = warp_reduce_sum(sq1);
        if (lane == 0) s_red1[warp] = sq1;
    }
    if (has_out2) {
        sq2 = warp_reduce_sum(sq2);
        if (lane == 0) s_red2[warp] = sq2;
    }
    __syncthreads();
    if (warp == 0) {
        if (has_out1) {
            float t1 = warp_reduce_sum((lane < nwarps) ? s_red1[lane] : 0.0f);
            if (lane == 0) s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
        }
        if (has_out2) {
            float t2 = warp_reduce_sum((lane < nwarps) ? s_red2[lane] : 0.0f);
            if (lane == 0) s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float inv1 = has_out1 ? s_red1[0] : 0.0f;
    const float inv2 = has_out2 ? s_red2[0] : 0.0f;
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            if (has_out1) {
                const float4 nw1 = norm_w1 ? *reinterpret_cast<const float4*>(norm_w1 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                *reinterpret_cast<float4*>(out1 + tok_off + d4) = make_float4(
                    mix1[it].x * inv1 * nw1.x, mix1[it].y * inv1 * nw1.y, mix1[it].z * inv1 * nw1.z, mix1[it].w * inv1 * nw1.w);
            }
            if (has_out2) {
                const float4 nw2 = norm_w2 ? *reinterpret_cast<const float4*>(norm_w2 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                *reinterpret_cast<float4*>(out2 + tok_off + d4) = make_float4(
                    mix2[it].x * inv2 * nw2.x, mix2[it].y * inv2 * nw2.y, mix2[it].z * inv2 * nw2.z, mix2[it].w * inv2 * nw2.w);
            }
        }
    }
}

// Scalar fallback for fused WideWrite + Decensor + Dual WideRead+RMSNorm (arbitrary H, num_res, unaligned).
__global__ __launch_bounds__(256)
void wide_res_write_decensor_and_dual_read_rmsnorm_kernel(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ dec_dirs,
    const float* __restrict__ dec_taus,
    const float* __restrict__ dec_layer_weight,
    const float* __restrict__ dec_mode_strength,
    int dec_rank,
    float dec_tau_scale,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int M, int H, int num_res, float eps,
    int read_limit_m)
{
    constexpr int MAX_DEC_K = 8;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool do_read = (m < read_limit_m);
    const bool has_out1 = do_read && (out1 != nullptr && read_logit1 != nullptr);
    const bool has_out2 = do_read && (out2 != nullptr && read_logit2 != nullptr);

    __shared__ float s_w[32];
    __shared__ float s_ret[32];
    __shared__ float s_r1[32];
    __shared__ float s_r2[32];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];
    __shared__ float s_warp_dec[8][MAX_DEC_K];
    __shared__ float s_coeff[MAX_DEC_K];

    if (tid < num_res && tid < 32) {
        s_w[tid]   = 2.0f * sigmoid_safe(ld_weight<false>(write_logit + tid));
        s_ret[tid] = 1.0f - max_forget * sigmoid_neg_safe(ld_weight<false>(retention_logit + tid));
        if (has_out1) s_r1[tid] = sigmoid_safe(ld_weight<false>(read_logit1 + tid));
        if (has_out2) s_r2[tid] = sigmoid_safe(ld_weight<false>(read_logit2 + tid));
    }
    __syncthreads();

    float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    const float inv_r = 1.0f / static_cast<float>(num_res);
    const float eff_strength = (dec_dirs != nullptr && dec_taus != nullptr &&
                                dec_layer_weight != nullptr && dec_mode_strength != nullptr &&
                                dec_rank > 0)
        ? ((*dec_mode_strength) * (*dec_layer_weight))
        : 0.0f;

    float partial[MAX_DEC_K];
#pragma unroll
    for (int j = 0; j < MAX_DEC_K; ++j) partial[j] = 0.0f;

    for (int d = tid; d < H; d += 256) {
        const float u = (update ? update[tok_off + d] : 0.0f) +
                        (extra_update ? extra_update[tok_off + d] : 0.0f);
        float h = 0.0f;
        for (int s = 0; s < num_res; ++s) {
            const float w_s   = (s < 32) ? s_w[s]   : (2.0f * sigmoid_safe(write_logit[s]));
            const float ret_s = (s < 32) ? s_ret[s] : (1.0f - max_forget * sigmoid_neg_safe(retention_logit[s]));
            const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + d;
            const float updated = fmaf(base[off], ret_s, u * w_s);
            base[off] = updated;
            h += updated;
        }
        if (eff_strength > 0.0f) {
            h *= inv_r;
            for (int j = 0; j < dec_rank; ++j) {
                partial[j] = fmaf(h, dec_dirs[static_cast<size_t>(j) * static_cast<size_t>(H) + d], partial[j]);
            }
        }
    }

    int any_active = 0;
    if (eff_strength > 0.0f) {
        for (int j = 0; j < dec_rank; ++j) {
            const float v = warp_reduce_sum(partial[j]);
            if (lane == 0) s_warp_dec[warp][j] = v;
        }
        __syncthreads();
        if (tid < dec_rank) {
            float p = 0.0f;
            for (int w = 0; w < 8; ++w) p += s_warp_dec[w][tid];
            const float excess = p - dec_taus[tid] * dec_tau_scale;
            s_coeff[tid] = (excess > 0.0f) ? (eff_strength * excess) : 0.0f;
        }
        __syncthreads();
        for (int j = 0; j < dec_rank; ++j) {
            if (s_coeff[j] > 0.0f) any_active = 1;
        }
    }

    constexpr int MAX_REG = 16;
    float reg1[MAX_REG];
    float reg2[MAX_REG];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
    int reg_idx = 0;

    if (any_active || has_out1 || has_out2) {
        for (int d = tid; d < H; d += 256) {
            float delta = 0.0f;
            if (any_active) {
                for (int j = 0; j < dec_rank; ++j) {
                    const float c = s_coeff[j];
                    if (c > 0.0f) {
                        delta = fmaf(c, dec_dirs[static_cast<size_t>(j) * static_cast<size_t>(H) + d], delta);
                    }
                }
            }
            float mix1 = 0.0f;
            float mix2 = 0.0f;
            for (int s = 0; s < num_res; ++s) {
                const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + d;
                float sv = base[off];
                if (delta != 0.0f) {
                    sv -= delta;
                    base[off] = sv;
                }
                if (has_out1) {
                    const float r1_s = (s < 32) ? s_r1[s] : sigmoid_safe(read_logit1[s]);
                    mix1 = fmaf(r1_s, sv, mix1);
                }
                if (has_out2) {
                    const float r2_s = (s < 32) ? s_r2[s] : sigmoid_safe(read_logit2[s]);
                    mix2 = fmaf(r2_s, sv, mix2);
                }
            }
            if (reg_idx < MAX_REG) {
                if (has_out1) reg1[reg_idx] = mix1;
                if (has_out2) reg2[reg_idx] = mix2;
            }
            ++reg_idx;
            if (has_out1) sq1 = fmaf(mix1, mix1, sq1);
            if (has_out2) sq2 = fmaf(mix2, mix2, sq2);
        }
    }

    if (!has_out1 && !has_out2) return;

    if (has_out1) {
        sq1 = warp_reduce_sum(sq1);
        if (lane == 0) s_red1[warp] = sq1;
    }
    if (has_out2) {
        sq2 = warp_reduce_sum(sq2);
        if (lane == 0) s_red2[warp] = sq2;
    }
    __syncthreads();
    if (tid == 0) {
        if (has_out1) {
            float t1 = 0.0f;
            for (int i = 0; i < 8; ++i) t1 += s_red1[i];
            s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
        }
        if (has_out2) {
            float t2 = 0.0f;
            for (int i = 0; i < 8; ++i) t2 += s_red2[i];
            s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float inv1 = has_out1 ? s_red1[0] : 0.0f;
    const float inv2 = has_out2 ? s_red2[0] : 0.0f;
    float* dst1 = has_out1 ? (out1 + tok_off) : nullptr;
    float* dst2 = has_out2 ? (out2 + tok_off) : nullptr;

    reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        float mix1 = 0.0f;
        float mix2 = 0.0f;
        if (reg_idx < MAX_REG) {
            if (has_out1) mix1 = reg1[reg_idx];
            if (has_out2) mix2 = reg2[reg_idx];
        } else {
            for (int s = 0; s < num_res; ++s) {
                const float sv = base[static_cast<size_t>(s) * static_cast<size_t>(H) + d];
                if (has_out1) {
                    const float r1_s = (s < 32) ? s_r1[s] : sigmoid_safe(read_logit1[s]);
                    mix1 = fmaf(r1_s, sv, mix1);
                }
                if (has_out2) {
                    const float r2_s = (s < 32) ? s_r2[s] : sigmoid_safe(read_logit2[s]);
                    mix2 = fmaf(r2_s, sv, mix2);
                }
            }
        }
        ++reg_idx;
        if (has_out1) dst1[d] = mix1 * inv1 * (norm_w1 ? ld_weight<true>(norm_w1 + d) : 1.0f);
        if (has_out2) dst2[d] = mix2 * inv2 * (norm_w2 ? ld_weight<true>(norm_w2 + d) : 1.0f);
    }
}

template <typename T>
struct WideResStreamIO;

template <>
struct WideResStreamIO<float> {
    static constexpr uintptr_t kVecAlign = 16u;
    __device__ __forceinline__ static float4 load4(const float* p) {
        return *reinterpret_cast<const float4*>(p);
    }
    __device__ __forceinline__ static void store4(float* p, float4 v) {
        *reinterpret_cast<float4*>(p) = v;
    }
    __device__ __forceinline__ static float load1(const float* p) {
        return *p;
    }
    __device__ __forceinline__ static void store1(float* p, float v) {
        *p = v;
    }
};

template <>
struct WideResStreamIO<uint16_t> {
    static constexpr uintptr_t kVecAlign = 8u;
    __device__ __forceinline__ static float4 load4(const uint16_t* p) {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        return make_float4(
            nemochonk_bf16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)),
            nemochonk_bf16_bits_to_f32(static_cast<uint16_t>(u.x >> 16)),
            nemochonk_bf16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)),
            nemochonk_bf16_bits_to_f32(static_cast<uint16_t>(u.y >> 16)));
    }
    __device__ __forceinline__ static void store4(uint16_t* p, float4 v) {
        const uint32_t x = static_cast<uint32_t>(nemochonk_f32_to_bf16_bits(v.x)) |
                           (static_cast<uint32_t>(nemochonk_f32_to_bf16_bits(v.y)) << 16);
        const uint32_t y = static_cast<uint32_t>(nemochonk_f32_to_bf16_bits(v.z)) |
                           (static_cast<uint32_t>(nemochonk_f32_to_bf16_bits(v.w)) << 16);
        *reinterpret_cast<uint2*>(p) = make_uint2(x, y);
    }
    __device__ __forceinline__ static float load1(const uint16_t* p) {
        return nemochonk_bf16_bits_to_f32(*p);
    }
    __device__ __forceinline__ static void store1(uint16_t* p, float v) {
        *p = nemochonk_f32_to_bf16_bits(v);
    }
};

template <typename StreamT, int F4_ITERS, bool CHECK_BOUNDS, int NUM_RES_FIXED = 0>
__global__ __launch_bounds__(256)
void wide_res_write_decensor_and_dual_read_rmsnorm_f4_t_kernel(
    StreamT* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ dec_dirs,
    const float* __restrict__ dec_taus,
    const float* __restrict__ dec_layer_weight,
    const float* __restrict__ dec_mode_strength,
    int dec_rank,
    float dec_tau_scale,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int M, int H, int num_res, float eps,
    int read_limit_m)
{
    constexpr int MAX_DEC_K = 8;
    constexpr int MAX_RES   = 4;
    constexpr int R_MAX     = (NUM_RES_FIXED > 0) ? NUM_RES_FIXED : MAX_RES;
    constexpr int S_ARR     = (NUM_RES_FIXED == 3) ? 1 : R_MAX;
    const int eff_res = (NUM_RES_FIXED > 0) ? NUM_RES_FIXED : num_res;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const bool do_read = (m < read_limit_m);
    const bool has_out1 = do_read && (out1 != nullptr && read_logit1 != nullptr);
    const bool has_out2 = do_read && (out2 != nullptr && read_logit2 != nullptr);

    __shared__ float s_w[S_ARR];
    __shared__ float s_ret[S_ARR];
    __shared__ float s_r1[S_ARR];
    __shared__ float s_r2[S_ARR];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];
    __shared__ float s_warp_dec[8][MAX_DEC_K];
    __shared__ float s_coeff[MAX_DEC_K];

    float w_reg[NUM_RES_FIXED == 3 ? 3 : 1];
    float ret_reg[NUM_RES_FIXED == 3 ? 3 : 1];
    float r1_reg[NUM_RES_FIXED == 3 ? 3 : 1];
    float r2_reg[NUM_RES_FIXED == 3 ? 3 : 1];

    if constexpr (NUM_RES_FIXED == 3) {
        w_reg[0]   = wr_uniform_f32(2.0f * sigmoid_safe(write_logit[0]));
        w_reg[1]   = wr_uniform_f32(2.0f * sigmoid_safe(write_logit[1]));
        w_reg[2]   = wr_uniform_f32(2.0f * sigmoid_safe(write_logit[2]));
        ret_reg[0] = wr_uniform_f32(1.0f - max_forget * sigmoid_neg_safe(retention_logit[0]));
        ret_reg[1] = wr_uniform_f32(1.0f - max_forget * sigmoid_neg_safe(retention_logit[1]));
        ret_reg[2] = wr_uniform_f32(1.0f - max_forget * sigmoid_neg_safe(retention_logit[2]));
        r1_reg[0] = r1_reg[1] = r1_reg[2] = 0.0f;
        r2_reg[0] = r2_reg[1] = r2_reg[2] = 0.0f;
        if (has_out1) {
            r1_reg[0] = wr_uniform_f32(sigmoid_safe(read_logit1[0]));
            r1_reg[1] = wr_uniform_f32(sigmoid_safe(read_logit1[1]));
            r1_reg[2] = wr_uniform_f32(sigmoid_safe(read_logit1[2]));
        }
        if (has_out2) {
            r2_reg[0] = wr_uniform_f32(sigmoid_safe(read_logit2[0]));
            r2_reg[1] = wr_uniform_f32(sigmoid_safe(read_logit2[1]));
            r2_reg[2] = wr_uniform_f32(sigmoid_safe(read_logit2[2]));
        }
    } else {
        if (tid < eff_res && tid < R_MAX) {
            s_w[tid]   = 2.0f * sigmoid_safe(write_logit[tid]);
            s_ret[tid] = 1.0f - max_forget * sigmoid_neg_safe(retention_logit[tid]);
            if (has_out1) s_r1[tid] = sigmoid_safe(read_logit1[tid]);
            if (has_out2) s_r2[tid] = sigmoid_safe(read_logit2[tid]);
        }
        __syncthreads();
    }

    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    StreamT* base = streams + static_cast<size_t>(m) * static_cast<size_t>(eff_res) * static_cast<size_t>(H);

    const float eff_strength = (dec_dirs != nullptr && dec_taus != nullptr &&
                                dec_layer_weight != nullptr && dec_mode_strength != nullptr &&
                                dec_rank > 0)
        ? ((*dec_mode_strength) * (*dec_layer_weight))
        : 0.0f;

    // Compile-time unrolled R_MAX eliminates runtime-indexed private scratch_store/load_b128 spills!
    float4 upd[F4_ITERS][R_MAX];
    float dot_dec[MAX_DEC_K];
#pragma unroll
    for (int j = 0; j < MAX_DEC_K; ++j) dot_dec[j] = 0.0f;

    const float inv_r = 1.0f / static_cast<float>(eff_res);
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            float4 u = update ? *reinterpret_cast<const float4*>(update + tok_off + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (extra_update) {
                const float4 eu = *reinterpret_cast<const float4*>(extra_update + tok_off + d4);
                u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
            }
            float4 h4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int s = 0; s < R_MAX; ++s) {
                if (NUM_RES_FIXED > 0 || s < eff_res) {
                    const float w_s   = (NUM_RES_FIXED == 3) ? w_reg[s]   : s_w[s];
                    const float ret_s = (NUM_RES_FIXED == 3) ? ret_reg[s] : s_ret[s];
                    const float4 oldv = WideResStreamIO<StreamT>::load4(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d4);
                    upd[it][s] = make_float4(
                        fmaf(oldv.x, ret_s, u.x * w_s),
                        fmaf(oldv.y, ret_s, u.y * w_s),
                        fmaf(oldv.z, ret_s, u.z * w_s),
                        fmaf(oldv.w, ret_s, u.w * w_s));
                    h4.x += upd[it][s].x; h4.y += upd[it][s].y; h4.z += upd[it][s].z; h4.w += upd[it][s].w;
                }
            }
            if (eff_strength > 0.0f) {
                h4.x *= inv_r; h4.y *= inv_r; h4.z *= inv_r; h4.w *= inv_r;
                for (int j = 0; j < dec_rank; ++j) {
                    const float4 dj = *reinterpret_cast<const float4*>(
                        dec_dirs + static_cast<size_t>(j) * static_cast<size_t>(H) + d4);
                    dot_dec[j] = fmaf(h4.x, dj.x, fmaf(h4.y, dj.y, fmaf(h4.z, dj.z, fmaf(h4.w, dj.w, dot_dec[j]))));
                }
            }
        }
    }

    if (eff_strength > 0.0f) {
        for (int j = 0; j < dec_rank; ++j) {
            const float v = warp_reduce_sum(dot_dec[j]);
            if (lane == 0) s_warp_dec[warp][j] = v;
        }
        __syncthreads();
        if (tid < dec_rank) {
            float p = 0.0f;
            for (int w = 0; w < nwarps; ++w) p += s_warp_dec[w][tid];
            const float excess = p - dec_taus[tid] * dec_tau_scale;
            s_coeff[tid] = (excess > 0.0f) ? (eff_strength * excess) : 0.0f;
        }
        __syncthreads();

        int any_active = 0;
        for (int j = 0; j < dec_rank; ++j) {
            if (s_coeff[j] > 0.0f) any_active = 1;
        }
        if (any_active) {
#pragma unroll
            for (int it = 0; it < F4_ITERS; ++it) {
                const int idx4 = tid + it * 256;
                if (!CHECK_BOUNDS || idx4 < H4) {
                    const int d4 = idx4 << 2;
                    float4 delta = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int j = 0; j < dec_rank; ++j) {
                        const float c = s_coeff[j];
                        if (c > 0.0f) {
                            const float4 dj = *reinterpret_cast<const float4*>(
                                dec_dirs + static_cast<size_t>(j) * static_cast<size_t>(H) + d4);
                            delta.x = fmaf(c, dj.x, delta.x);
                            delta.y = fmaf(c, dj.y, delta.y);
                            delta.z = fmaf(c, dj.z, delta.z);
                            delta.w = fmaf(c, dj.w, delta.w);
                        }
                    }
#pragma unroll
                    for (int s = 0; s < R_MAX; ++s) {
                        if (NUM_RES_FIXED > 0 || s < eff_res) {
                            upd[it][s].x -= delta.x;
                            upd[it][s].y -= delta.y;
                            upd[it][s].z -= delta.z;
                            upd[it][s].w -= delta.w;
                        }
                    }
                }
            }
        }
    }

    float4 mix1[F4_ITERS];
    float4 mix2[F4_ITERS];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        mix1[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        mix2[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            float4 m1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 m2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int s = 0; s < R_MAX; ++s) {
                if (NUM_RES_FIXED > 0 || s < eff_res) {
                    WideResStreamIO<StreamT>::store4(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d4, upd[it][s]);
                    if (has_out1) {
                        const float r1_s = (NUM_RES_FIXED == 3) ? r1_reg[s] : s_r1[s];
                        m1.x = fmaf(r1_s, upd[it][s].x, m1.x);
                        m1.y = fmaf(r1_s, upd[it][s].y, m1.y);
                        m1.z = fmaf(r1_s, upd[it][s].z, m1.z);
                        m1.w = fmaf(r1_s, upd[it][s].w, m1.w);
                    }
                    if (has_out2) {
                        const float r2_s = (NUM_RES_FIXED == 3) ? r2_reg[s] : s_r2[s];
                        m2.x = fmaf(r2_s, upd[it][s].x, m2.x);
                        m2.y = fmaf(r2_s, upd[it][s].y, m2.y);
                        m2.z = fmaf(r2_s, upd[it][s].z, m2.z);
                        m2.w = fmaf(r2_s, upd[it][s].w, m2.w);
                    }
                }
            }
            if (has_out1) {
                mix1[it] = m1;
                sq1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, fmaf(m1.w, m1.w, sq1))));
            }
            if (has_out2) {
                mix2[it] = m2;
                sq2 = fmaf(m2.x, m2.x, fmaf(m2.y, m2.y, fmaf(m2.z, m2.z, fmaf(m2.w, m2.w, sq2))));
            }
        }
    }

    if (!has_out1 && !has_out2) {
        return;
    }

    if (has_out1) {
        sq1 = warp_reduce_sum(sq1);
        if (lane == 0) s_red1[warp] = sq1;
    }
    if (has_out2) {
        sq2 = warp_reduce_sum(sq2);
        if (lane == 0) s_red2[warp] = sq2;
    }
    __syncthreads();
    if (warp == 0) {
        if (has_out1) {
            float t1 = warp_reduce_sum((lane < nwarps) ? s_red1[lane] : 0.0f);
            if (lane == 0) s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
        }
        if (has_out2) {
            float t2 = warp_reduce_sum((lane < nwarps) ? s_red2[lane] : 0.0f);
            if (lane == 0) s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float inv1 = has_out1 ? s_red1[0] : 0.0f;
    const float inv2 = has_out2 ? s_red2[0] : 0.0f;
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            if (has_out1) {
                const float4 nw1 = norm_w1 ? *reinterpret_cast<const float4*>(norm_w1 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                *reinterpret_cast<float4*>(out1 + tok_off + d4) = make_float4(
                    mix1[it].x * inv1 * nw1.x, mix1[it].y * inv1 * nw1.y, mix1[it].z * inv1 * nw1.z, mix1[it].w * inv1 * nw1.w);
            }
            if (has_out2) {
                const float4 nw2 = norm_w2 ? *reinterpret_cast<const float4*>(norm_w2 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                *reinterpret_cast<float4*>(out2 + tok_off + d4) = make_float4(
                    mix2[it].x * inv2 * nw2.x, mix2[it].y * inv2 * nw2.y, mix2[it].z * inv2 * nw2.z, mix2[it].w * inv2 * nw2.w);
            }
        }
    }
}

// BF16 wide-residual kernels (opt-in for NEFON_WIDE_RES_BF16=1; FP32 kernels above remain untouched).
__global__ __launch_bounds__(256)
void wide_res_init_bf16_kernel(
    const float* __restrict__ emb,
    uint16_t* __restrict__ streams_bf16,
    int M, int H, int num_res)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
    if (idx >= total) return;
    const int m = static_cast<int>(idx / static_cast<size_t>(H));
    const int d = static_cast<int>(idx - static_cast<size_t>(m) * static_cast<size_t>(H));
    const uint16_t v = nemochonk_f32_to_bf16_bits(emb[idx]);
    uint16_t* dst = streams_bf16 + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H) + d;
    for (int s = 0; s < num_res; ++s) {
        dst[static_cast<size_t>(s) * static_cast<size_t>(H)] = v;
    }
}

template <int F4_ITERS, bool CHECK_BOUNDS>
__global__ __launch_bounds__(256)
void wide_res_read_rmsnorm_f4_bf16_kernel(
    const uint16_t* __restrict__ streams_bf16,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int M, int H, int num_res, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_r[32];
    __shared__ float s_red[8];
    if (tid < num_res && tid < 32) {
        s_r[tid] = sigmoid_safe(read_logit[tid]);
    }
    __syncthreads();

    const uint16_t* base = streams_bf16 + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
    float4 mix[F4_ITERS];
    float sq = 0.0f;
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        mix[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < num_res; ++s) {
                const float r_s = (s < 32) ? s_r[s] : sigmoid_safe(read_logit[s]);
                const float4 sv = WideResStreamIO<uint16_t>::load4(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d4);
                acc.x = fmaf(r_s, sv.x, acc.x);
                acc.y = fmaf(r_s, sv.y, acc.y);
                acc.z = fmaf(r_s, sv.z, acc.z);
                acc.w = fmaf(r_s, sv.w, acc.w);
            }
            mix[it] = acc;
            sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, sq))));
        }
    }

    sq = warp_reduce_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_reduce_sum((lane < nwarps) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv = s_red[0];
    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            const float4 nw = norm_w ? *reinterpret_cast<const float4*>(norm_w + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            *reinterpret_cast<float4*>(out + tok_off + d4) = make_float4(
                mix[it].x * inv * nw.x, mix[it].y * inv * nw.y, mix[it].z * inv * nw.z, mix[it].w * inv * nw.w);
        }
    }
}

__global__ __launch_bounds__(256)
void wide_res_read_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ streams_bf16,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int M, int H, int num_res, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_r[32];
    __shared__ float s_red[8];
    if (tid < num_res && tid < 32) {
        s_r[tid] = sigmoid_safe(ld_weight<false>(read_logit + tid));
    }
    __syncthreads();

    const uint16_t* base = streams_bf16 + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
    constexpr int MAX_REG = 16;
    float reg[MAX_REG];
    float sq = 0.0f;
    int reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        float mix = 0.0f;
        for (int s = 0; s < num_res; ++s) {
            const float r_s = (s < 32) ? s_r[s] : sigmoid_safe(read_logit[s]);
            mix = fmaf(r_s, WideResStreamIO<uint16_t>::load1(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d), mix);
        }
        if (reg_idx < MAX_REG) reg[reg_idx] = mix;
        ++reg_idx;
        sq = fmaf(mix, mix, sq);
    }

    sq = warp_reduce_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv = s_red[0];
    float* dst = out + static_cast<size_t>(m) * static_cast<size_t>(H);
    reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        float mix = 0.0f;
        if (reg_idx < MAX_REG) {
            mix = reg[reg_idx];
        } else {
            for (int s = 0; s < num_res; ++s) {
                const float r_s = (s < 32) ? s_r[s] : sigmoid_safe(read_logit[s]);
                mix = fmaf(r_s, WideResStreamIO<uint16_t>::load1(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d), mix);
            }
        }
        ++reg_idx;
        dst[d] = mix * inv * (norm_w ? ld_weight<false>(norm_w + d) : 1.0f);
    }
}

__global__ __launch_bounds__(256)
void wide_res_write_bf16_kernel(
    uint16_t* __restrict__ streams_bf16,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    int M, int H, int num_res)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);

    __shared__ float s_w[32];
    __shared__ float s_ret[32];
    if (threadIdx.x < static_cast<unsigned int>(num_res) && threadIdx.x < 32u) {
        const int s = static_cast<int>(threadIdx.x);
        s_w[s] = 2.0f * sigmoid_safe(ld_weight<false>(write_logit + s));
        s_ret[s] = 1.0f - max_forget * sigmoid_neg_safe(ld_weight<false>(retention_logit + s));
    }
    __syncthreads();
    if (idx >= total) return;

    const int m = static_cast<int>(idx / static_cast<size_t>(H));
    const int d = static_cast<int>(idx - static_cast<size_t>(m) * static_cast<size_t>(H));
    const float u = (update ? update[idx] : 0.0f) + (extra_update ? extra_update[idx] : 0.0f);
    uint16_t* base = streams_bf16 + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H) + d;
    for (int s = 0; s < num_res; ++s) {
        const float w_s = (s < 32) ? s_w[s] : (2.0f * sigmoid_safe(write_logit[s]));
        const float ret_s = (s < 32) ? s_ret[s] : (1.0f - max_forget * sigmoid_neg_safe(retention_logit[s]));
        const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H);
        WideResStreamIO<uint16_t>::store1(base + off, fmaf(WideResStreamIO<uint16_t>::load1(base + off), ret_s, u * w_s));
    }
}

template <int F4_ITERS, bool CHECK_BOUNDS>
__global__ __launch_bounds__(256)
void wide_res_write_and_dual_read_rmsnorm_f4_bf16_kernel(
    uint16_t* __restrict__ streams_bf16,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int M, int H, int num_res, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const bool has_out2 = (out2 != nullptr && read_logit2 != nullptr);

    __shared__ float s_w[32];
    __shared__ float s_ret[32];
    __shared__ float s_r1[32];
    __shared__ float s_r2[32];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];

    if (tid < num_res && tid < 32) {
        s_w[tid]   = 2.0f * sigmoid_safe(write_logit[tid]);
        s_ret[tid] = 1.0f - max_forget * sigmoid_neg_safe(retention_logit[tid]);
        s_r1[tid]  = sigmoid_safe(read_logit1[tid]);
        if (has_out2) s_r2[tid] = sigmoid_safe(read_logit2[tid]);
    }
    __syncthreads();

    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    uint16_t* base = streams_bf16 + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
    float4 mix1[F4_ITERS];
    float4 mix2[F4_ITERS];
    float sq1 = 0.0f;
    float sq2 = 0.0f;

#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        mix1[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        mix2[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            float4 u = update ? *reinterpret_cast<const float4*>(update + tok_off + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (extra_update) {
                const float4 eu = *reinterpret_cast<const float4*>(extra_update + tok_off + d4);
                u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
            }
            float4 m1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 m2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < num_res; ++s) {
                const float w_s   = (s < 32) ? s_w[s]   : (2.0f * sigmoid_safe(write_logit[s]));
                const float ret_s = (s < 32) ? s_ret[s] : (1.0f - max_forget * sigmoid_neg_safe(retention_logit[s]));
                const float r1_s  = (s < 32) ? s_r1[s]  : sigmoid_safe(read_logit1[s]);
                uint16_t* sp = base + static_cast<size_t>(s) * static_cast<size_t>(H) + d4;
                const float4 oldv = WideResStreamIO<uint16_t>::load4(sp);
                const float4 upd = make_float4(
                    fmaf(oldv.x, ret_s, u.x * w_s),
                    fmaf(oldv.y, ret_s, u.y * w_s),
                    fmaf(oldv.z, ret_s, u.z * w_s),
                    fmaf(oldv.w, ret_s, u.w * w_s));
                WideResStreamIO<uint16_t>::store4(sp, upd);
                m1.x = fmaf(r1_s, upd.x, m1.x);
                m1.y = fmaf(r1_s, upd.y, m1.y);
                m1.z = fmaf(r1_s, upd.z, m1.z);
                m1.w = fmaf(r1_s, upd.w, m1.w);
                if (has_out2) {
                    const float r2_s = (s < 32) ? s_r2[s] : sigmoid_safe(read_logit2[s]);
                    m2.x = fmaf(r2_s, upd.x, m2.x);
                    m2.y = fmaf(r2_s, upd.y, m2.y);
                    m2.z = fmaf(r2_s, upd.z, m2.z);
                    m2.w = fmaf(r2_s, upd.w, m2.w);
                }
            }
            mix1[it] = m1;
            sq1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, fmaf(m1.w, m1.w, sq1))));
            if (has_out2) {
                mix2[it] = m2;
                sq2 = fmaf(m2.x, m2.x, fmaf(m2.y, m2.y, fmaf(m2.z, m2.z, fmaf(m2.w, m2.w, sq2))));
            }
        }
    }

    sq1 = warp_reduce_sum(sq1);
    if (lane == 0) s_red1[warp] = sq1;
    if (has_out2) {
        sq2 = warp_reduce_sum(sq2);
        if (lane == 0) s_red2[warp] = sq2;
    }
    __syncthreads();
    if (warp == 0) {
        float t1 = warp_reduce_sum((lane < nwarps) ? s_red1[lane] : 0.0f);
        if (lane == 0) s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
        if (has_out2) {
            float t2 = warp_reduce_sum((lane < nwarps) ? s_red2[lane] : 0.0f);
            if (lane == 0) s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float inv1 = s_red1[0];
    const float inv2 = has_out2 ? s_red2[0] : 0.0f;
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            const float4 nw1 = norm_w1 ? *reinterpret_cast<const float4*>(norm_w1 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            *reinterpret_cast<float4*>(out1 + tok_off + d4) = make_float4(
                mix1[it].x * inv1 * nw1.x, mix1[it].y * inv1 * nw1.y, mix1[it].z * inv1 * nw1.z, mix1[it].w * inv1 * nw1.w);
            if (has_out2) {
                const float4 nw2 = norm_w2 ? *reinterpret_cast<const float4*>(norm_w2 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                *reinterpret_cast<float4*>(out2 + tok_off + d4) = make_float4(
                    mix2[it].x * inv2 * nw2.x, mix2[it].y * inv2 * nw2.y, mix2[it].z * inv2 * nw2.z, mix2[it].w * inv2 * nw2.w);
            }
        }
    }
}

template <typename StreamT>
__global__ __launch_bounds__(256)
void wide_res_write_and_dual_read_rmsnorm_t_kernel(
    StreamT* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int M, int H, int num_res, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool has_out2 = (out2 != nullptr && read_logit2 != nullptr);

    __shared__ float s_w[32];
    __shared__ float s_ret[32];
    __shared__ float s_r1[32];
    __shared__ float s_r2[32];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];

    if (tid < num_res && tid < 32) {
        s_w[tid]   = 2.0f * sigmoid_safe(ld_weight<false>(write_logit + tid));
        s_ret[tid] = 1.0f - max_forget * sigmoid_neg_safe(ld_weight<false>(retention_logit + tid));
        s_r1[tid]  = sigmoid_safe(ld_weight<false>(read_logit1 + tid));
        if (has_out2) s_r2[tid] = sigmoid_safe(ld_weight<false>(read_logit2 + tid));
    }
    __syncthreads();

    StreamT* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    constexpr int MAX_REG = 16;
    float reg1[MAX_REG];
    float reg2[MAX_REG];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
    int reg_idx = 0;

    for (int d = tid; d < H; d += 256) {
        const float u = (update ? update[tok_off + d] : 0.0f) +
                        (extra_update ? extra_update[tok_off + d] : 0.0f);
        float mix1 = 0.0f;
        float mix2 = 0.0f;
        for (int s = 0; s < num_res; ++s) {
            const float w_s   = (s < 32) ? s_w[s]   : (2.0f * sigmoid_safe(write_logit[s]));
            const float ret_s = (s < 32) ? s_ret[s] : (1.0f - max_forget * sigmoid_neg_safe(retention_logit[s]));
            const float r1_s  = (s < 32) ? s_r1[s]  : sigmoid_safe(read_logit1[s]);
            const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + d;
            const float updated = fmaf(WideResStreamIO<StreamT>::load1(base + off), ret_s, u * w_s);
            WideResStreamIO<StreamT>::store1(base + off, updated);
            mix1 = fmaf(r1_s, updated, mix1);
            if (has_out2) {
                const float r2_s = (s < 32) ? s_r2[s] : sigmoid_safe(read_logit2[s]);
                mix2 = fmaf(r2_s, updated, mix2);
            }
        }
        if (reg_idx < MAX_REG) {
            reg1[reg_idx] = mix1;
            if (has_out2) reg2[reg_idx] = mix2;
        }
        ++reg_idx;
        sq1 = fmaf(mix1, mix1, sq1);
        if (has_out2) sq2 = fmaf(mix2, mix2, sq2);
    }

    sq1 = warp_reduce_sum(sq1);
    if (has_out2) sq2 = warp_reduce_sum(sq2);
    if (lane == 0) {
        s_red1[warp] = sq1;
        if (has_out2) s_red2[warp] = sq2;
    }
    __syncthreads();
    if (tid == 0) {
        float t1 = 0.0f, t2 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            t1 += s_red1[i];
            if (has_out2) t2 += s_red2[i];
        }
        s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
        if (has_out2) s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv1 = s_red1[0];
    const float inv2 = has_out2 ? s_red2[0] : 0.0f;
    float* dst1 = out1 + tok_off;
    float* dst2 = has_out2 ? (out2 + tok_off) : nullptr;
    reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        float mix1 = 0.0f, mix2 = 0.0f;
        if (reg_idx < MAX_REG) {
            mix1 = reg1[reg_idx];
            if (has_out2) mix2 = reg2[reg_idx];
        } else {
            for (int s = 0; s < num_res; ++s) {
                const float sv = WideResStreamIO<StreamT>::load1(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d);
                mix1 = fmaf((s < 32) ? s_r1[s] : sigmoid_safe(read_logit1[s]), sv, mix1);
                if (has_out2) mix2 = fmaf((s < 32) ? s_r2[s] : sigmoid_safe(read_logit2[s]), sv, mix2);
            }
        }
        ++reg_idx;
        dst1[d] = mix1 * inv1 * (norm_w1 ? ld_weight<true>(norm_w1 + d) : 1.0f);
        if (has_out2) dst2[d] = mix2 * inv2 * (norm_w2 ? ld_weight<true>(norm_w2 + d) : 1.0f);
    }
}

template <typename StreamT>
__global__ __launch_bounds__(256)
void wide_res_write_decensor_and_dual_read_rmsnorm_t_kernel(
    StreamT* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ dec_dirs,
    const float* __restrict__ dec_taus,
    const float* __restrict__ dec_layer_weight,
    const float* __restrict__ dec_mode_strength,
    int dec_rank,
    float dec_tau_scale,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int M, int H, int num_res, float eps)
{
    constexpr int MAX_DEC_K = 8;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool has_out1 = (out1 != nullptr && read_logit1 != nullptr);
    const bool has_out2 = (out2 != nullptr && read_logit2 != nullptr);

    __shared__ float s_w[32];
    __shared__ float s_ret[32];
    __shared__ float s_r1[32];
    __shared__ float s_r2[32];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];
    __shared__ float s_warp_dec[8][MAX_DEC_K];
    __shared__ float s_coeff[MAX_DEC_K];

    if (tid < num_res && tid < 32) {
        s_w[tid]   = 2.0f * sigmoid_safe(ld_weight<false>(write_logit + tid));
        s_ret[tid] = 1.0f - max_forget * sigmoid_neg_safe(ld_weight<false>(retention_logit + tid));
        if (has_out1) s_r1[tid] = sigmoid_safe(ld_weight<false>(read_logit1 + tid));
        if (has_out2) s_r2[tid] = sigmoid_safe(ld_weight<false>(read_logit2 + tid));
    }
    __syncthreads();

    StreamT* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    const float inv_r = 1.0f / static_cast<float>(num_res);
    const float eff_strength = (dec_dirs != nullptr && dec_taus != nullptr &&
                                dec_layer_weight != nullptr && dec_mode_strength != nullptr &&
                                dec_rank > 0)
        ? ((*dec_mode_strength) * (*dec_layer_weight))
        : 0.0f;

    float partial[MAX_DEC_K];
#pragma unroll
    for (int j = 0; j < MAX_DEC_K; ++j) partial[j] = 0.0f;

    for (int d = tid; d < H; d += 256) {
        const float u = (update ? update[tok_off + d] : 0.0f) +
                        (extra_update ? extra_update[tok_off + d] : 0.0f);
        float h = 0.0f;
        for (int s = 0; s < num_res; ++s) {
            const float w_s   = (s < 32) ? s_w[s]   : (2.0f * sigmoid_safe(write_logit[s]));
            const float ret_s = (s < 32) ? s_ret[s] : (1.0f - max_forget * sigmoid_neg_safe(retention_logit[s]));
            const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + d;
            const float updated = fmaf(WideResStreamIO<StreamT>::load1(base + off), ret_s, u * w_s);
            WideResStreamIO<StreamT>::store1(base + off, updated);
            h += updated;
        }
        if (eff_strength > 0.0f) {
            h *= inv_r;
            for (int j = 0; j < dec_rank; ++j) {
                partial[j] = fmaf(h, dec_dirs[static_cast<size_t>(j) * static_cast<size_t>(H) + d], partial[j]);
            }
        }
    }

    int any_active = 0;
    if (eff_strength > 0.0f) {
        for (int j = 0; j < dec_rank; ++j) {
            const float v = warp_reduce_sum(partial[j]);
            if (lane == 0) s_warp_dec[warp][j] = v;
        }
        __syncthreads();
        if (tid < dec_rank) {
            float p = 0.0f;
            for (int w = 0; w < 8; ++w) p += s_warp_dec[w][tid];
            const float excess = p - dec_taus[tid] * dec_tau_scale;
            s_coeff[tid] = (excess > 0.0f) ? (eff_strength * excess) : 0.0f;
        }
        __syncthreads();
        for (int j = 0; j < dec_rank; ++j) {
            if (s_coeff[j] > 0.0f) any_active = 1;
        }
    }

    constexpr int MAX_REG = 16;
    float reg1[MAX_REG];
    float reg2[MAX_REG];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
    int reg_idx = 0;
    if (any_active || has_out1 || has_out2) {
        for (int d = tid; d < H; d += 256) {
            float delta = 0.0f;
            if (any_active) {
                for (int j = 0; j < dec_rank; ++j) {
                    const float c = s_coeff[j];
                    if (c > 0.0f) delta = fmaf(c, dec_dirs[static_cast<size_t>(j) * static_cast<size_t>(H) + d], delta);
                }
            }
            float mix1 = 0.0f, mix2 = 0.0f;
            for (int s = 0; s < num_res; ++s) {
                const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + d;
                float sv = WideResStreamIO<StreamT>::load1(base + off);
                if (delta != 0.0f) {
                    sv -= delta;
                    WideResStreamIO<StreamT>::store1(base + off, sv);
                }
                if (has_out1) mix1 = fmaf((s < 32) ? s_r1[s] : sigmoid_safe(read_logit1[s]), sv, mix1);
                if (has_out2) mix2 = fmaf((s < 32) ? s_r2[s] : sigmoid_safe(read_logit2[s]), sv, mix2);
            }
            if (reg_idx < MAX_REG) {
                if (has_out1) reg1[reg_idx] = mix1;
                if (has_out2) reg2[reg_idx] = mix2;
            }
            ++reg_idx;
            if (has_out1) sq1 = fmaf(mix1, mix1, sq1);
            if (has_out2) sq2 = fmaf(mix2, mix2, sq2);
        }
    }

    if (!has_out1 && !has_out2) return;
    if (has_out1) {
        sq1 = warp_reduce_sum(sq1);
        if (lane == 0) s_red1[warp] = sq1;
    }
    if (has_out2) {
        sq2 = warp_reduce_sum(sq2);
        if (lane == 0) s_red2[warp] = sq2;
    }
    __syncthreads();
    if (tid == 0) {
        if (has_out1) {
            float t1 = 0.0f;
            for (int i = 0; i < 8; ++i) t1 += s_red1[i];
            s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
        }
        if (has_out2) {
            float t2 = 0.0f;
            for (int i = 0; i < 8; ++i) t2 += s_red2[i];
            s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float inv1 = has_out1 ? s_red1[0] : 0.0f;
    const float inv2 = has_out2 ? s_red2[0] : 0.0f;
    float* dst1 = has_out1 ? (out1 + tok_off) : nullptr;
    float* dst2 = has_out2 ? (out2 + tok_off) : nullptr;
    reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        float mix1 = 0.0f, mix2 = 0.0f;
        if (reg_idx < MAX_REG) {
            if (has_out1) mix1 = reg1[reg_idx];
            if (has_out2) mix2 = reg2[reg_idx];
        } else {
            for (int s = 0; s < num_res; ++s) {
                const float sv = WideResStreamIO<StreamT>::load1(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d);
                if (has_out1) mix1 = fmaf((s < 32) ? s_r1[s] : sigmoid_safe(read_logit1[s]), sv, mix1);
                if (has_out2) mix2 = fmaf((s < 32) ? s_r2[s] : sigmoid_safe(read_logit2[s]), sv, mix2);
            }
        }
        ++reg_idx;
        if (has_out1) dst1[d] = mix1 * inv1 * (norm_w1 ? ld_weight<true>(norm_w1 + d) : 1.0f);
        if (has_out2) dst2[d] = mix2 * inv2 * (norm_w2 ? ld_weight<true>(norm_w2 + d) : 1.0f);
    }
}

// ============================================================================
// 2. Clamped Squared-ReLU, RMSNorm, LayerNorm, Vector Add Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void clamped_relu2_inplace_kernel(
    float* __restrict__ x, size_t n, float clamp_scale,
    const int32_t* __restrict__ d_early_stop = nullptr) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        x[i] = nemochonk_clamped_relu2(x[i], clamp_scale);
    }
}

__global__ __launch_bounds__(256)
void rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int M, int H, float eps,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* src = x + static_cast<size_t>(m) * static_cast<size_t>(H);
    float* dst = out + static_cast<size_t>(m) * static_cast<size_t>(H);

    constexpr int MAX_REG = 16;
    float reg[MAX_REG];
    float sq = 0.0f;
    int reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        const float v = src[d];
        if (reg_idx < MAX_REG) {
            reg[reg_idx] = v;
        }
        ++reg_idx;
        sq = fmaf(v, v, sq);
    }

    sq = warp_reduce_sum(sq);
    __shared__ float s_red[8];
    if (lane == 0) {
        s_red[warp] = sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) {
            tot += s_red[i];
        }
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv = s_red[0];
    reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        const float v = (reg_idx < MAX_REG) ? reg[reg_idx] : src[d];
        ++reg_idx;
        dst[d] = v * inv * (w ? ld_weight<true>(w + d) : 1.0f);
    }
}

__global__ __launch_bounds__(256)
void layernorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int M, int H, float eps,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* src = x + static_cast<size_t>(m) * static_cast<size_t>(H);
    float* dst = out + static_cast<size_t>(m) * static_cast<size_t>(H);

    constexpr int MAX_REG = 16;
    float reg[MAX_REG];
    float sum = 0.0f;
    int reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        const float v = src[d];
        if (reg_idx < MAX_REG) {
            reg[reg_idx] = v;
        }
        ++reg_idx;
        sum += v;
    }

    sum = warp_reduce_sum(sum);
    __shared__ float s_red[8];
    if (lane == 0) {
        s_red[warp] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) {
            tot += s_red[i];
        }
        s_red[0] = tot / static_cast<float>(H);
    }
    __syncthreads();

    const float mean = s_red[0];
    float var_sum = 0.0f;
    reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        const float v = (reg_idx < MAX_REG) ? reg[reg_idx] : src[d];
        ++reg_idx;
        const float diff = v - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }

    var_sum = warp_reduce_sum(var_sum);
    if (lane == 0) {
        s_red[warp] = var_sum;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) {
            tot += s_red[i];
        }
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv_std = s_red[0];
    reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        const float v = (reg_idx < MAX_REG) ? reg[reg_idx] : src[d];
        ++reg_idx;
        const float norm = (v - mean) * inv_std;
        dst[d] = norm * (w ? ld_weight<true>(w + d) : 1.0f) + (b ? ld_weight<true>(b + d) : 0.0f);
    }
}

__global__ __launch_bounds__(256)
void vec_add_f32_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    size_t n,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        out[i] = a[i] + b[i];
    }
}

// ============================================================================
// 2b. TurboChip v3 Fused M=1 Step Kernels & Predicated Gate / Counter Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void rmsnorm_concat_pair_f32_kernel(
    const float* __restrict__ e,
    const float* __restrict__ w_e,
    const float* __restrict__ h,
    const float* __restrict__ w_h,
    float* __restrict__ out_2h,
    int M, int H, float eps,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* e_m = e + static_cast<size_t>(m) * static_cast<size_t>(H);
    const float* h_m = h + static_cast<size_t>(m) * static_cast<size_t>(H);
    float* out_e = out_2h + static_cast<size_t>(m) * static_cast<size_t>(2 * H);
    float* out_h = out_e + H;

    const bool aligned16 =
        ((H & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(e) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(h) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_2h) & 15u) == 0u) &&
        (w_e == nullptr || (reinterpret_cast<uintptr_t>(w_e) & 15u) == 0u) &&
        (w_h == nullptr || (reinterpret_cast<uintptr_t>(w_h) & 15u) == 0u);

    __shared__ float s_red[2][8];

    if (aligned16 && H <= 4096) {
        const int H4 = H >> 2;
        float4 ve[4];
        float4 vh[4];
        float sq_e = 0.0f;
        float sq_h = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = tid + it * 256;
            if (idx4 < H4) {
                ve[it] = *reinterpret_cast<const float4*>(e_m + (idx4 << 2));
                vh[it] = *reinterpret_cast<const float4*>(h_m + (idx4 << 2));
                if (w_e != nullptr) {
                    sq_e = fmaf(ve[it].x, ve[it].x, fmaf(ve[it].y, ve[it].y, fmaf(ve[it].z, ve[it].z, fmaf(ve[it].w, ve[it].w, sq_e))));
                }
                if (w_h != nullptr) {
                    sq_h = fmaf(vh[it].x, vh[it].x, fmaf(vh[it].y, vh[it].y, fmaf(vh[it].z, vh[it].z, fmaf(vh[it].w, vh[it].w, sq_h))));
                }
            }
        }
        if (w_e != nullptr) sq_e = warp_reduce_sum(sq_e);
        if (w_h != nullptr) sq_h = warp_reduce_sum(sq_h);
        if (lane == 0) {
            s_red[0][warp] = sq_e;
            s_red[1][warp] = sq_h;
        }
        __syncthreads();
        if (tid == 0) {
            float te = 0.0f, th = 0.0f;
            for (int i = 0; i < 8; ++i) {
                te += s_red[0][i];
                th += s_red[1][i];
            }
            const float inv_h = 1.0f / static_cast<float>(H);
            s_red[0][0] = (w_e != nullptr) ? rsqrtf(te * inv_h + eps) : 1.0f;
            s_red[1][0] = (w_h != nullptr) ? rsqrtf(th * inv_h + eps) : 1.0f;
        }
        __syncthreads();
        const float inv_e = s_red[0][0];
        const float inv_hv = s_red[1][0];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = tid + it * 256;
            if (idx4 < H4) {
                const int d = idx4 << 2;
                if (w_e != nullptr) {
                    const float4 we = *reinterpret_cast<const float4*>(w_e + d);
                    *reinterpret_cast<float4*>(out_e + d) = make_float4(
                        ve[it].x * inv_e * we.x, ve[it].y * inv_e * we.y,
                        ve[it].z * inv_e * we.z, ve[it].w * inv_e * we.w);
                } else {
                    *reinterpret_cast<float4*>(out_e + d) = ve[it];
                }
                if (w_h != nullptr) {
                    const float4 wh = *reinterpret_cast<const float4*>(w_h + d);
                    *reinterpret_cast<float4*>(out_h + d) = make_float4(
                        vh[it].x * inv_hv * wh.x, vh[it].y * inv_hv * wh.y,
                        vh[it].z * inv_hv * wh.z, vh[it].w * inv_hv * wh.w);
                } else {
                    *reinterpret_cast<float4*>(out_h + d) = vh[it];
                }
            }
        }
        return;
    }

    float sq_e = 0.0f;
    float sq_h = 0.0f;
    for (int d = tid; d < H; d += 256) {
        if (w_e != nullptr) {
            const float v = e_m[d];
            sq_e = fmaf(v, v, sq_e);
        }
        if (w_h != nullptr) {
            const float v = h_m[d];
            sq_h = fmaf(v, v, sq_h);
        }
    }
    if (w_e != nullptr) sq_e = warp_reduce_sum(sq_e);
    if (w_h != nullptr) sq_h = warp_reduce_sum(sq_h);
    if (lane == 0) {
        s_red[0][warp] = sq_e;
        s_red[1][warp] = sq_h;
    }
    __syncthreads();
    if (tid == 0) {
        float te = 0.0f, th = 0.0f;
        for (int i = 0; i < 8; ++i) {
            te += s_red[0][i];
            th += s_red[1][i];
        }
        const float inv_h = 1.0f / static_cast<float>(H);
        s_red[0][0] = (w_e != nullptr) ? rsqrtf(te * inv_h + eps) : 1.0f;
        s_red[1][0] = (w_h != nullptr) ? rsqrtf(th * inv_h + eps) : 1.0f;
    }
    __syncthreads();
    const float inv_e = s_red[0][0];
    const float inv_hv = s_red[1][0];
    for (int d = tid; d < H; d += 256) {
        out_e[d] = (w_e != nullptr) ? (e_m[d] * inv_e * ld_weight<true>(w_e + d)) : e_m[d];
        out_h[d] = (w_h != nullptr) ? (h_m[d] * inv_hv * ld_weight<true>(w_h + d)) : h_m[d];
    }
}

__global__ __launch_bounds__(256)
void dual_rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w1,
    float* __restrict__ y1,
    const float* __restrict__ w2,
    float* __restrict__ y2,
    int H, float eps,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool aligned16 =
        ((H & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(y1) & 15u) == 0u) &&
        (y2 == nullptr || (reinterpret_cast<uintptr_t>(y2) & 15u) == 0u) &&
        (w1 == nullptr || (reinterpret_cast<uintptr_t>(w1) & 15u) == 0u) &&
        (w2 == nullptr || (reinterpret_cast<uintptr_t>(w2) & 15u) == 0u);

    __shared__ float s_red[8];

    if (aligned16 && H <= 4096) {
        const int H4 = H >> 2;
        float4 vx[4];
        float sq = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = tid + it * 256;
            if (idx4 < H4) {
                const float4 v = *reinterpret_cast<const float4*>(x + (idx4 << 2));
                vx[it] = v;
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
        }
        __syncthreads();
        const float inv = s_red[0];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = tid + it * 256;
            if (idx4 < H4) {
                const int d = idx4 << 2;
                const float4 nx = make_float4(vx[it].x * inv, vx[it].y * inv, vx[it].z * inv, vx[it].w * inv);
                if (w1 != nullptr) {
                    const float4 gw = *reinterpret_cast<const float4*>(w1 + d);
                    *reinterpret_cast<float4*>(y1 + d) = make_float4(nx.x * gw.x, nx.y * gw.y, nx.z * gw.z, nx.w * gw.w);
                } else {
                    *reinterpret_cast<float4*>(y1 + d) = nx;
                }
                if (y2 != nullptr) {
                    if (w2 != nullptr) {
                        const float4 gw = *reinterpret_cast<const float4*>(w2 + d);
                        *reinterpret_cast<float4*>(y2 + d) = make_float4(nx.x * gw.x, nx.y * gw.y, nx.z * gw.z, nx.w * gw.w);
                    } else {
                        *reinterpret_cast<float4*>(y2 + d) = nx;
                    }
                }
            }
        }
        return;
    }

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = x[d];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int d = tid; d < H; d += 256) {
        const float n = x[d] * inv;
        y1[d] = n * (w1 ? ld_weight<true>(w1 + d) : 1.0f);
        if (y2 != nullptr) {
            y2[d] = n * (w2 ? ld_weight<true>(w2 + d) : 1.0f);
        }
    }
}

__global__ __launch_bounds__(256)
void add_rmsnorm_f32_kernel(
    float* __restrict__ res_inplace,
    const float* __restrict__ addend,
    const float* __restrict__ w,
    float* __restrict__ y_normed,
    int H, float eps,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool aligned16 =
        ((H & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(res_inplace) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(addend) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(y_normed) & 15u) == 0u) &&
        (w == nullptr || (reinterpret_cast<uintptr_t>(w) & 15u) == 0u);

    __shared__ float s_red[8];

    if (aligned16 && H <= 4096) {
        const int H4 = H >> 2;
        float4 vr[4];
        float sq = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = tid + it * 256;
            if (idx4 < H4) {
                const int d = idx4 << 2;
                const float4 r0 = *reinterpret_cast<const float4*>(res_inplace + d);
                const float4 a0 = *reinterpret_cast<const float4*>(addend + d);
                const float4 v = make_float4(r0.x + a0.x, r0.y + a0.y, r0.z + a0.z, r0.w + a0.w);
                *reinterpret_cast<float4*>(res_inplace + d) = v;
                vr[it] = v;
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
        }
        __syncthreads();
        const float inv = s_red[0];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = tid + it * 256;
            if (idx4 < H4) {
                const int d = idx4 << 2;
                if (w != nullptr) {
                    const float4 gw = *reinterpret_cast<const float4*>(w + d);
                    *reinterpret_cast<float4*>(y_normed + d) = make_float4(
                        vr[it].x * inv * gw.x, vr[it].y * inv * gw.y,
                        vr[it].z * inv * gw.z, vr[it].w * inv * gw.w);
                } else {
                    *reinterpret_cast<float4*>(y_normed + d) = make_float4(
                        vr[it].x * inv, vr[it].y * inv, vr[it].z * inv, vr[it].w * inv);
                }
            }
        }
        return;
    }

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = res_inplace[d] + addend[d];
        res_inplace[d] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int d = tid; d < H; d += 256) {
        y_normed[d] = res_inplace[d] * inv * (w ? ld_weight<true>(w + d) : 1.0f);
    }
}

__global__ __launch_bounds__(256)
void add2_rmsnorm_f32_kernel(
    float* __restrict__ res_inplace,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ w,
    float* __restrict__ y_normed,
    int H, float eps,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool aligned16 =
        ((H & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(res_inplace) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(y_normed) & 15u) == 0u) &&
        (w == nullptr || (reinterpret_cast<uintptr_t>(w) & 15u) == 0u);

    __shared__ float s_red[8];

    if (aligned16 && H <= 4096) {
        const int H4 = H >> 2;
        float4 vr[4];
        float sq = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = tid + it * 256;
            if (idx4 < H4) {
                const int d = idx4 << 2;
                const float4 r0 = *reinterpret_cast<const float4*>(res_inplace + d);
                const float4 a0 = *reinterpret_cast<const float4*>(a + d);
                const float4 b0 = *reinterpret_cast<const float4*>(b + d);
                const float4 v = make_float4(
                    r0.x + (a0.x + b0.x), r0.y + (a0.y + b0.y),
                    r0.z + (a0.z + b0.z), r0.w + (a0.w + b0.w));
                *reinterpret_cast<float4*>(res_inplace + d) = v;
                vr[it] = v;
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
        }
        __syncthreads();
        const float inv = s_red[0];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = tid + it * 256;
            if (idx4 < H4) {
                const int d = idx4 << 2;
                if (w != nullptr) {
                    const float4 gw = *reinterpret_cast<const float4*>(w + d);
                    *reinterpret_cast<float4*>(y_normed + d) = make_float4(
                        vr[it].x * inv * gw.x, vr[it].y * inv * gw.y,
                        vr[it].z * inv * gw.z, vr[it].w * inv * gw.w);
                } else {
                    *reinterpret_cast<float4*>(y_normed + d) = make_float4(
                        vr[it].x * inv, vr[it].y * inv, vr[it].z * inv, vr[it].w * inv);
                }
            }
        }
        return;
    }

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = res_inplace[d] + (a[d] + b[d]);
        res_inplace[d] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int d = tid; d < H; d += 256) {
        y_normed[d] = res_inplace[d] * inv * (w ? ld_weight<true>(w + d) : 1.0f);
    }
}

__global__ __launch_bounds__(1)
void nemochonk_inc_i32_pred_kernel(int32_t* d_pos, const int32_t* d_stop) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_stop);
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_pos != nullptr) {
        d_pos[0] += 1;
    }
}

__global__ __launch_bounds__(1)
void nemochonk_turbo_v3_gate_kernel(
    TurboV3DraftCtrl* __restrict__ ctrl,
    int step_d,
    int k_steps,
    bool bellman_mode,
    float spec_min,
    float spec_chain1,
    float spec_chain2,
    float gate_a,
    float gate_b0,
    bool spec_always_d0)
{
    if (blockIdx.x != 0 || threadIdx.x != 0 || ctrl == nullptr) return;
#if defined(__HIP_PLATFORM_AMD__)
    const int already_stopped = __scoped_atomic_load_n(
        &ctrl->stop_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    const int already_stopped = *((const volatile int32_t*)&ctrl->stop_flag);
#endif
    if (already_stopped != 0) return;
    if (step_d < 0 || step_d >= 6) return;

    ctrl->steps_run += 1;
    const float prob = __uint_as_float(ctrl->pairs[2 * step_d + 1]);
    float cum_prob = ctrl->cum_prob;
    int32_t n_emit = ctrl->n_emit;
    const int rc = turbo_v3_gate_step_decision(
        step_d, k_steps, prob, cum_prob, n_emit,
        bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0);
    ctrl->cum_prob = cum_prob;
    ctrl->n_emit = n_emit;
    if (rc <= 0) {
#if defined(__HIP_PLATFORM_AMD__)
        __scoped_atomic_store_n(&ctrl->stop_flag, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
        atomicExch(&ctrl->stop_flag, 1);
#endif
    }
}

// ============================================================================
// 3. GDP (Gated Delta Product) Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void gdp_conv1d_silu_k4_kernel(
    float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    int M, int C,
    float* __restrict__ state_hist,
    size_t hist_stride,
    const int32_t* __restrict__ d_ring_slot = nullptr,
    int ring_slots = 1)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }

    const int cur_slot = (d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
    const bool ring_mode = (ring_slots > 1 && hist_stride > 0);
    const bool ring_save_hist = ring_mode && (state_hist == conv_state);
    float* cur_state = ring_mode ? (conv_state + static_cast<size_t>(cur_slot) * hist_stride) : conv_state;

    const float w0 = conv_w[static_cast<size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<size_t>(c) * 4 + 3];

    float h0 = cur_state[static_cast<size_t>(c) * 3 + 0];
    float h1 = cur_state[static_cast<size_t>(c) * 3 + 1];
    float h2 = cur_state[static_cast<size_t>(c) * 3 + 2];

    for (int m = 0; m < M; ++m) {
        const size_t off = static_cast<size_t>(m) * static_cast<size_t>(C) + c;
        const float x = qkv[off];
        const float dot = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        qkv[off] = silu_safe(dot);
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (ring_save_hist) {
            const int dst_slot = (cur_slot + m) % ring_slots;
            float* sh = conv_state + static_cast<size_t>(dst_slot) * hist_stride + static_cast<size_t>(c) * 3;
            sh[0] = h0;
            sh[1] = h1;
            sh[2] = h2;
        } else if (state_hist && m < M - 1) {
            float* sh = state_hist + static_cast<size_t>(m) * hist_stride + static_cast<size_t>(c) * 3;
            sh[0] = h0;
            sh[1] = h1;
            sh[2] = h2;
        }
    }
    if (!ring_save_hist) {
        cur_state[static_cast<size_t>(c) * 3 + 0] = h0;
        cur_state[static_cast<size_t>(c) * 3 + 1] = h1;
        cur_state[static_cast<size_t>(c) * 3 + 2] = h2;
    }
}

// 2D-parallel float4 GDP conv1d_silu_k4 prefill (M > 8, !save_spec_hist).
// Pass 1 snapshots the 3-row halo before every tile (ty==0 snapshots cur_state -> zero in-place data races!).
// Pass 2 runs grid=(ceil(C/256), ceil(M/64)), block=64 (float4 -> 100% coalesced, bit-exact vs serial k4!).
constexpr int GDP_CONV2D_TILE_M = 64;

__global__ __launch_bounds__(64)
void gdp_conv1d_k4_snapshot_halo_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ conv_state,
    float* __restrict__ halo, // [num_tiles, 3, C]
    int C,
    size_t hist_stride,
    const int32_t* __restrict__ d_ring_slot,
    int ring_slots)
{
    const int c0 = (static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x)) << 2;
    if (c0 >= C) return;
    const int ty = static_cast<int>(blockIdx.y);
    float4* dst = reinterpret_cast<float4*>(halo + static_cast<size_t>(ty) * 3ULL * static_cast<size_t>(C) + c0);
    const size_t C4 = static_cast<size_t>(C) >> 2;
    if (ty == 0) {
        const int cur_slot = (d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
        const bool ring_mode = (ring_slots > 1 && hist_stride > 0);
        const float* cur_state = ring_mode ? (conv_state + static_cast<size_t>(cur_slot) * hist_stride) : conv_state;
        const float4* sp = reinterpret_cast<const float4*>(cur_state + static_cast<size_t>(c0) * 3ULL);
        const float4 s_a = sp[0];
        const float4 s_b = sp[1];
        const float4 s_c = sp[2];
        dst[0 * C4] = make_float4(s_a.x, s_a.w, s_b.z, s_c.y);
        dst[1 * C4] = make_float4(s_a.y, s_b.x, s_b.w, s_c.z);
        dst[2 * C4] = make_float4(s_a.z, s_b.y, s_c.x, s_c.w);
    } else {
        const int m_prev = ty * GDP_CONV2D_TILE_M;
        const float4* qp = reinterpret_cast<const float4*>(qkv + static_cast<size_t>(m_prev - 3) * static_cast<size_t>(C) + c0);
        dst[0 * C4] = qp[0 * C4];
        dst[1 * C4] = qp[1 * C4];
        dst[2 * C4] = qp[2 * C4];
    }
}

__global__ __launch_bounds__(64)
void gdp_conv1d_silu_k4_prefill_2d_kernel(
    float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    const float* __restrict__ halo,
    int M, int C,
    size_t hist_stride,
    const int32_t* __restrict__ d_ring_slot,
    int ring_slots)
{
    const int c0 = (static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x)) << 2;
    if (c0 >= C) return;
    const int ty = static_cast<int>(blockIdx.y);
    const int m0 = ty * GDP_CONV2D_TILE_M;
    const int m_end = min(M, m0 + GDP_CONV2D_TILE_M);
    if (m0 >= m_end) return;

    const float4* wp = reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c0) * 4ULL);
    const float4 wa = wp[0];
    const float4 wb = wp[1];
    const float4 wc = wp[2];
    const float4 wd = wp[3];
    const float4 w0 = make_float4(wa.x, wb.x, wc.x, wd.x);
    const float4 w1 = make_float4(wa.y, wb.y, wc.y, wd.y);
    const float4 w2 = make_float4(wa.z, wb.z, wc.z, wd.z);
    const float4 w3 = make_float4(wa.w, wb.w, wc.w, wd.w);

    const size_t C4 = static_cast<size_t>(C) >> 2;
    const float4* hp = reinterpret_cast<const float4*>(halo + static_cast<size_t>(ty) * 3ULL * static_cast<size_t>(C) + c0);
    float4 h0 = hp[0 * C4];
    float4 h1 = hp[1 * C4];
    float4 h2 = hp[2 * C4];

    float4* qkv4 = reinterpret_cast<float4*>(qkv + c0);
    for (int m = m0; m < m_end; ++m) {
        const size_t row_off = static_cast<size_t>(m) * C4;
        const float4 x = qkv4[row_off];
        const float d0 = fmaf(w0.x, h0.x, fmaf(w1.x, h1.x, fmaf(w2.x, h2.x, w3.x * x.x)));
        const float d1 = fmaf(w0.y, h0.y, fmaf(w1.y, h1.y, fmaf(w2.y, h2.y, w3.y * x.y)));
        const float d2 = fmaf(w0.z, h0.z, fmaf(w1.z, h1.z, fmaf(w2.z, h2.z, w3.z * x.z)));
        const float d3 = fmaf(w0.w, h0.w, fmaf(w1.w, h1.w, fmaf(w2.w, h2.w, w3.w * x.w)));
        qkv4[row_off] = make_float4(silu_safe(d0), silu_safe(d1), silu_safe(d2), silu_safe(d3));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    if (ty == static_cast<int>(gridDim.y) - 1) {
        const int cur_slot = (d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
        const bool ring_mode = (ring_slots > 1 && hist_stride > 0);
        float* cur_state = ring_mode ? (conv_state + static_cast<size_t>(cur_slot) * hist_stride) : conv_state;
        float4* sp = reinterpret_cast<float4*>(cur_state + static_cast<size_t>(c0) * 3ULL);
        sp[0] = make_float4(h0.x, h1.x, h2.x, h0.y);
        sp[1] = make_float4(h1.y, h2.y, h0.z, h1.z);
        sp[2] = make_float4(h2.z, h0.w, h1.w, h2.w);
    }
}

struct GdpConvHaloScratch {
    float* ptr = nullptr;
    size_t elems = 0;
};

inline bool nefon_stream_is_capturing(cudaStream_t stream) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    return (hipStreamIsCapturing(stream, &st) == hipSuccess) && (st != hipStreamCaptureStatusNone);
#else
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(stream, &st) == cudaSuccess) && (st != cudaStreamCaptureStatusNone);
#endif
}

float* get_gdp_conv_halo_scratch(size_t need_elems, cudaStream_t stream) noexcept {
    static std::mutex g_mtx;
    static GdpConvHaloScratch g_dev[16]{};
    int dev = 0;
    if (need_elems == 0 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void)cudaGetLastError();
        return nullptr;
    }
    GdpConvHaloScratch& sc = g_dev[dev];
    if (sc.ptr != nullptr && sc.elems >= need_elems) {
        return sc.ptr;
    }
    if (nefon_stream_is_capturing(stream)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_mtx);
    if (sc.ptr != nullptr && sc.elems >= need_elems) {
        return sc.ptr;
    }
    const size_t alloc_elems = std::max<size_t>(need_elems, sc.elems * size_t(2));
    float* next = nullptr;
    if (cudaMalloc(&next, alloc_elems * sizeof(float)) != cudaSuccess || next == nullptr) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (sc.ptr != nullptr) {
        (void)cudaFree(sc.ptr);
    }
    sc.ptr = next;
    sc.elems = alloc_elems;
    return sc.ptr;
}

__global__ __launch_bounds__(256)
void gdp_conv1d_silu_general_kernel(
    float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    int M, int C, int conv_k,
    float* __restrict__ state_hist,
    size_t hist_stride,
    const int32_t* __restrict__ d_ring_slot = nullptr,
    int ring_slots = 1)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
    const int state_len = conv_k - 1;
    const int cur_slot = (d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
    const bool ring_mode = (ring_slots > 1 && hist_stride > 0);
    const bool ring_save_hist = ring_mode && (state_hist == conv_state);
    const float* w_c = conv_w + static_cast<size_t>(c) * static_cast<size_t>(conv_k);
    float* cur_state = ring_mode ? (conv_state + static_cast<size_t>(cur_slot) * hist_stride) : conv_state;
    float* st_c = cur_state + static_cast<size_t>(c) * static_cast<size_t>(state_len);

    for (int m = 0; m < M; ++m) {
        if (ring_save_hist && m > 0) {
            const int prev_slot = (cur_slot + m - 1) % ring_slots;
            const int dst_slot  = (cur_slot + m) % ring_slots;
            const float* prev_c = conv_state + static_cast<size_t>(prev_slot) * hist_stride + static_cast<size_t>(c) * static_cast<size_t>(state_len);
            st_c = conv_state + static_cast<size_t>(dst_slot) * hist_stride + static_cast<size_t>(c) * static_cast<size_t>(state_len);
            for (int k = 0; k < state_len; ++k) st_c[k] = prev_c[k];
        }
        const size_t off = static_cast<size_t>(m) * static_cast<size_t>(C) + c;
        const float x = qkv[off];
        float dot = w_c[conv_k - 1] * x;
        for (int k = 0; k < state_len; ++k) {
            dot = fmaf(w_c[k], st_c[k], dot);
        }
        qkv[off] = silu_safe(dot);
        for (int k = 0; k + 1 < state_len; ++k) {
            st_c[k] = st_c[k + 1];
        }
        if (state_len > 0) {
            st_c[state_len - 1] = x;
        }
        if (!ring_save_hist && state_hist && m < M - 1) {
            float* sh = state_hist + static_cast<size_t>(m) * hist_stride + static_cast<size_t>(c) * static_cast<size_t>(state_len);
            for (int k = 0; k < state_len; ++k) {
                sh[k] = st_c[k];
            }
        }
    }
}

__global__ __launch_bounds__(256)
void gdp_compute_gates_kernel(
    const float* __restrict__ decay_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float gdp_cder_ratio,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int M, int V_HEADS, int num_householder)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n_g = static_cast<size_t>(M) * static_cast<size_t>(V_HEADS);
    const size_t n_beta = n_g * static_cast<size_t>(num_householder);

    if (idx < n_beta) {
        beta_out[idx] = sigmoid_safe(beta_raw[idx]);
    }
    if (idx < n_g) {
        const int h = static_cast<int>(idx % static_cast<size_t>(V_HEADS));
        const float raw = decay_raw[idx] + (dt_bias ? dt_bias[h] : 0.0f);
        const float sp = softplus_safe(raw);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        float g = -__expf(a_log[h]) * sp;
#else
        float g = -std::exp(a_log[h]) * sp;
#endif
        if (has_lower_bound) {
            g = fmaxf(g, lower_bound);
        }
        if (decay_shift != 0.0f) {
            g = fminf(g + decay_shift, 0.0f);
        }
        g = apply_gdp_cder_f32(g, gdp_cder_ratio);
        g_out[idx] = g;
    }
}

// Fast Split-DV register-resident GDP recurrence for DK=128, DV=64, num_householder <= 8.
// Grid: (H_V * 4) = 96 CTAs (saturates all 96 CUs on RX 7900 XTX & 128+ SMs on RTX 4090/5090!).
// Block: 256 threads (8 warps = 16 half-warps; 16 DV-rows/CTA, 8 state floats = 2 float4/thread!).
// State layout: [H_V, DV, DK] FP32.
__global__ __launch_bounds__(256)
void gdp_recurrence_h3_dk128_dv64_kernel(
    const float* __restrict__ qkv_convolved,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int M, int H_QK, int H_V, int num_householder,
    float* __restrict__ state_hist,
    size_t hist_stride,
    const int32_t* __restrict__ d_ring_slot = nullptr,
    int ring_slots = 1)
{
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int DV_SPLITS = 4;
    constexpr int ROWS_PER_CTA = DV / DV_SPLITS; // 16 DV rows per CTA
    constexpr int MAX_R = 8;

    const int h = blockIdx.x >> 2;
    const int s = blockIdx.x & 3;
    if (h >= H_V) {
        return;
    }
    const int h_qk = (h * H_QK) / H_V;
    const int i_base = s * ROWS_PER_CTA;

    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31
    const int row_local = tid >> 4; // 0..15 (1 half-warp per DV row)
    const int ln = tid & 15;        // 0..15 (lane within half-warp)
    const int c0 = ln << 3;         // 0, 8, ..., 120 (8 DK floats per thread)
    const int dv_row = i_base + row_local;

    const size_t q_dim = static_cast<size_t>(H_QK) * DK;
    const size_t k_dim = static_cast<size_t>(H_QK) * num_householder * DK;
    const size_t v_dim = static_cast<size_t>(H_V) * num_householder * DV;
    const size_t qkv_dim = q_dim + k_dim + v_dim;

    const int cur_slot = (d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
    const bool ring_mode = (ring_slots > 1 && hist_stride > 0);
    const bool ring_save_hist = ring_mode && (state_hist == state_f32);
    const size_t elem_off = (static_cast<size_t>(h) * DV + dv_row) * DK + c0;
    float* s_row = (ring_mode ? (state_f32 + static_cast<size_t>(cur_slot) * hist_stride) : state_f32) + elem_off;
    float4 s0 = *reinterpret_cast<const float4*>(s_row);
    float4 s1 = *reinterpret_cast<const float4*>(s_row + 4);

    __shared__ alignas(16) float s_q[DK];
    __shared__ alignas(16) float s_k[MAX_R][DK];

    constexpr float INV_SQRT_DK = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    for (int m = 0; m < M; ++m) {
        const float* row = qkv_convolved + static_cast<size_t>(m) * qkv_dim;

        // 1. Parallel 1-warp L2-normalization of q (warp 0) and k[0..R-1] (warps 1..R):
        //    Each warp processes all 128 floats (32 lanes x float4) -> ZERO cross-warp shared reduction!
        for (int vec = warp; vec <= num_householder; vec += 8) {
            const float* src = (vec == 0)
                ? (row + static_cast<size_t>(h_qk) * DK + (lane << 2))
                : (row + q_dim + (static_cast<size_t>(h_qk) * num_householder + (vec - 1)) * DK + (lane << 2));
            const float4 v = *reinterpret_cast<const float4*>(src);
            float sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
            sq = warp_allreduce_sum(sq);
            float inv = rsqrtf(sq + 1e-6f);
            if (vec == 0) {
                inv *= INV_SQRT_DK;
            }
            const float4 vn = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            float* dst = (vec == 0) ? (s_q + (lane << 2)) : (s_k[vec - 1] + (lane << 2));
            *reinterpret_cast<float4*>(dst) = vn;
        }
        __syncthreads();

        // 2. Decay state once + Householder reflections (zero __syncthreads inside!)
        const float g_exp = __expf(g_f32[static_cast<size_t>(m) * H_V + h]);
        s0.x *= g_exp; s0.y *= g_exp; s0.z *= g_exp; s0.w *= g_exp;
        s1.x *= g_exp; s1.y *= g_exp; s1.z *= g_exp; s1.w *= g_exp;

        for (int u = 0; u < num_householder; ++u) {
            const float4 k0 = *reinterpret_cast<const float4*>(&s_k[u][c0]);
            const float4 k1 = *reinterpret_cast<const float4*>(&s_k[u][c0 + 4]);
            const float beta_u = beta_f32[(static_cast<size_t>(m) * H_V + h) * num_householder + u];
            const float v_target = row[q_dim + k_dim + (static_cast<size_t>(h) * num_householder + u) * DV + dv_row];

            float v_pred = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)))
                         + fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, s1.w * k1.w)));
            v_pred = half_warp_allreduce_sum(v_pred);
            const float dv = beta_u * (v_target - v_pred);
            s0.x = fmaf(dv, k0.x, s0.x);
            s0.y = fmaf(dv, k0.y, s0.y);
            s0.z = fmaf(dv, k0.z, s0.z);
            s0.w = fmaf(dv, k0.w, s0.w);
            s1.x = fmaf(dv, k1.x, s1.x);
            s1.y = fmaf(dv, k1.y, s1.y);
            s1.z = fmaf(dv, k1.z, s1.z);
            s1.w = fmaf(dv, k1.w, s1.w);
        }

        // 3. Output query projection after final Householder reflection
        const float4 q0 = *reinterpret_cast<const float4*>(&s_q[c0]);
        const float4 q1 = *reinterpret_cast<const float4*>(&s_q[c0 + 4]);
        float op = fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, s0.w * q0.w)))
                 + fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, s1.w * q1.w)));
        op = half_warp_allreduce_sum(op);
        if (ln == 0) {
            out_f32[(static_cast<size_t>(m) * H_V + h) * DV + dv_row] = op;
        }

        // 4. Optional rollback snapshot for speculative verification
        if (ring_save_hist) {
            const int dst_slot = (cur_slot + m) % ring_slots;
            float* shp = state_f32 + static_cast<size_t>(dst_slot) * hist_stride + elem_off;
            *reinterpret_cast<float4*>(shp)     = s0;
            *reinterpret_cast<float4*>(shp + 4) = s1;
        } else if (state_hist && m < M - 1) {
            float* shp = state_hist + static_cast<size_t>(m) * hist_stride + elem_off;
            *reinterpret_cast<float4*>(shp)     = s0;
            *reinterpret_cast<float4*>(shp + 4) = s1;
        }
        if (m + 1 < M) {
            __syncthreads();
        }
    }

    if (!ring_save_hist) {
        *reinterpret_cast<float4*>(s_row)     = s0;
        *reinterpret_cast<float4*>(s_row + 4) = s1;
    }
}

// Fast chunk-pipelined GDP Householder-3 prefill kernel for DK=128, DV=64, R=3 (M >= 32, no state_hist).
// Batches CHUNK=16 tokens per LDS barrier (16x fewer __syncthreads than serial!), normalizes all
// Q/K vectors in parallel across all 8 warps, and prefetches g/beta/v into LDS.
// Stores Q/K and recurrent state S in exact FP32 (0 extra global VRAM, 100% bit-exact parity
// vs serial reference, ~2.0x faster on RX 7900 XTX: 32L x M=512 ~19.3-21.7 ms -> ~10.1 ms).
__global__ __launch_bounds__(256)
void gdp_recurrence_h3_dk128_dv64_prefill_c16_kernel(
    const float* __restrict__ qkv_convolved,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int M, int H_QK, int H_V,
    size_t hist_stride,
    const int32_t* __restrict__ d_ring_slot,
    int ring_slots)
{
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int R = 3;
    constexpr int CHUNK = 16;
    constexpr int DV_SPLITS = 4;
    constexpr int ROWS_PER_CTA = DV / DV_SPLITS; // 16 DV rows per CTA
    constexpr float INV_SQRT_DK = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    const int h = blockIdx.x >> 2;
    const int s = blockIdx.x & 3;
    if (h >= H_V) {
        return;
    }
    const int h_qk = (h * H_QK) / H_V;
    const int i_base = s * ROWS_PER_CTA;

    const int tid = threadIdx.x;    // 0..255
    const int warp = tid >> 5;      // 0..7
    const int lane = tid & 31;      // 0..31
    const int row_local = tid >> 4; // 0..15 (1 half-warp per DV row)
    const int ln = tid & 15;        // 0..15
    const int c0 = ln << 3;         // 0, 8, ..., 120
    const int dv_row = i_base + row_local;

    const size_t q_dim = static_cast<size_t>(H_QK) * DK;
    const size_t k_dim = static_cast<size_t>(H_QK) * R * DK;
    const size_t v_dim = static_cast<size_t>(H_V) * R * DV;
    const size_t qkv_dim = q_dim + k_dim + v_dim;

    const int cur_slot = (d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
    const bool ring_mode = (ring_slots > 1 && hist_stride > 0);
    const size_t elem_off = (static_cast<size_t>(h) * DV + dv_row) * DK + c0;
    float* s_row = (ring_mode ? (state_f32 + static_cast<size_t>(cur_slot) * hist_stride) : state_f32) + elem_off;
    float4 s0 = *reinterpret_cast<const float4*>(s_row);
    float4 s1 = *reinterpret_cast<const float4*>(s_row + 4);

    __shared__ alignas(16) float s_q[CHUNK][DK];              // 8 KB
    __shared__ alignas(16) float s_k[CHUNK][R][DK];           // 24 KB
    __shared__ float             s_g[CHUNK];                  // 64 B
    __shared__ float             s_b[CHUNK][R];               // 192 B
    __shared__ float             s_v[CHUNK][R][ROWS_PER_CTA]; // 3 KB

    for (int m0 = 0; m0 < M; m0 += CHUNK) {
        const int cur_c = min(CHUNK, M - m0);
        const int total_vecs = cur_c * (1 + R);

        // 1. Parallel L2-normalization of all Q & K vectors across all 8 warps.
        for (int idx = warp; idx < total_vecs; idx += 8) {
            const int cm = idx >> 2;
            const int vec = idx & 3;
            const float* row = qkv_convolved + static_cast<size_t>(m0 + cm) * qkv_dim;
            const float* src = (vec == 0)
                ? (row + static_cast<size_t>(h_qk) * DK + (lane << 2))
                : (row + q_dim + (static_cast<size_t>(h_qk) * R + (vec - 1)) * DK + (lane << 2));
            const float4 v = *reinterpret_cast<const float4*>(src);
            float sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
            sq = warp_allreduce_sum(sq);
            float inv = rsqrtf(sq + 1e-6f);
            if (vec == 0) {
                inv *= INV_SQRT_DK;
            }
            float* dst = (vec == 0) ? (&s_q[cm][lane << 2]) : (&s_k[cm][vec - 1][lane << 2]);
            *reinterpret_cast<float4*>(dst) = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }

        // 2. Cooperative prefetch of g, beta, and v_target into LDS.
        if (tid < cur_c) {
            s_g[tid] = __expf(g_f32[static_cast<size_t>(m0 + tid) * H_V + h]);
        }
        if (tid < cur_c * R) {
            const int cm = tid / R;
            const int u = tid - cm * R;
            s_b[cm][u] = beta_f32[(static_cast<size_t>(m0 + cm) * H_V + h) * R + u];
        }
        const int total_v = cur_c * R * ROWS_PER_CTA;
        for (int vi = tid; vi < total_v; vi += 256) {
            const int cm = vi / (R * ROWS_PER_CTA);
            const int rem = vi - cm * (R * ROWS_PER_CTA);
            const int u = rem / ROWS_PER_CTA;
            const int rr = rem - u * ROWS_PER_CTA;
            const float* row = qkv_convolved + static_cast<size_t>(m0 + cm) * qkv_dim;
            s_v[cm][u][rr] = row[q_dim + k_dim + (static_cast<size_t>(h) * R + u) * DV + i_base + rr];
        }
        __syncthreads();

        // 3. Barrier-free inner recurrence over CHUNK tokens with bit-exact FP32 math.
        for (int cm = 0; cm < cur_c; ++cm) {
            const float g_exp = s_g[cm];
            s0.x *= g_exp; s0.y *= g_exp; s0.z *= g_exp; s0.w *= g_exp;
            s1.x *= g_exp; s1.y *= g_exp; s1.z *= g_exp; s1.w *= g_exp;

            const float4 k0a = *reinterpret_cast<const float4*>(&s_k[cm][0][c0]);
            const float4 k0b = *reinterpret_cast<const float4*>(&s_k[cm][0][c0 + 4]);
            const float4 k1a = *reinterpret_cast<const float4*>(&s_k[cm][1][c0]);
            const float4 k1b = *reinterpret_cast<const float4*>(&s_k[cm][1][c0 + 4]);
            const float4 k2a = *reinterpret_cast<const float4*>(&s_k[cm][2][c0]);
            const float4 k2b = *reinterpret_cast<const float4*>(&s_k[cm][2][c0 + 4]);
            const float4 qa  = *reinterpret_cast<const float4*>(&s_q[cm][c0]);
            const float4 qb  = *reinterpret_cast<const float4*>(&s_q[cm][c0 + 4]);

            auto step_u = [&](const float4& k0, const float4& k1, float bu, float vu) {
                float v_pred = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)))
                             + fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, s1.w * k1.w)));
                v_pred = half_warp_allreduce_sum(v_pred);
                const float dv = bu * (vu - v_pred);
                s0.x = fmaf(dv, k0.x, s0.x); s0.y = fmaf(dv, k0.y, s0.y);
                s0.z = fmaf(dv, k0.z, s0.z); s0.w = fmaf(dv, k0.w, s0.w);
                s1.x = fmaf(dv, k1.x, s1.x); s1.y = fmaf(dv, k1.y, s1.y);
                s1.z = fmaf(dv, k1.z, s1.z); s1.w = fmaf(dv, k1.w, s1.w);
            };
            step_u(k0a, k0b, s_b[cm][0], s_v[cm][0][row_local]);
            step_u(k1a, k1b, s_b[cm][1], s_v[cm][1][row_local]);
            step_u(k2a, k2b, s_b[cm][2], s_v[cm][2][row_local]);

            float op = fmaf(s0.x, qa.x, fmaf(s0.y, qa.y, fmaf(s0.z, qa.z, s0.w * qa.w)))
                     + fmaf(s1.x, qb.x, fmaf(s1.y, qb.y, fmaf(s1.z, qb.z, s1.w * qb.w)));
            op = half_warp_allreduce_sum(op);
            if (ln == 0) {
                out_f32[(static_cast<size_t>(m0 + cm) * H_V + h) * DV + dv_row] = op;
            }
        }
        if (m0 + CHUNK < M) {
            __syncthreads();
        }
    }

    *reinterpret_cast<float4*>(s_row)     = s0;
    *reinterpret_cast<float4*>(s_row + 4) = s1;
}

// Tier 4A: CHUNK=8, 2 DV rows/thread GDP-H3 prefill (17.6 KiB LDS -> 2-3 CTAs/CU!).
// Opt-in via NEFON_GDP_PREFILL_C8=1 for A/B benchmarking against c16.
__global__ __launch_bounds__(128)
void gdp_recurrence_h3_dk128_dv64_prefill_c8_2r_kernel(
    const float* __restrict__ qkv_convolved,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int M, int H_QK, int H_V,
    size_t hist_stride,
    const int32_t* __restrict__ d_ring_slot,
    int ring_slots)
{
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int R = 3;
    constexpr int CHUNK = 8;
    constexpr int DV_SPLITS = 4;
    constexpr int ROWS_PER_CTA = DV / DV_SPLITS; // 16 DV rows per CTA (2 rows per half-warp x 8 half-warps)
    constexpr float INV_SQRT_DK = 0.08838834764831845f;

    const int h = blockIdx.x >> 2;
    const int s = blockIdx.x & 3;
    if (h >= H_V) return;
    const int h_qk = (h * H_QK) / H_V;
    const int i_base = s * ROWS_PER_CTA;

    const int tid = threadIdx.x;    // 0..127
    const int warp = tid >> 5;      // 0..3
    const int lane = tid & 31;      // 0..31
    const int hw = tid >> 4;        // 0..7
    const int ln = tid & 15;        // 0..15
    const int c0 = ln << 3;         // 0, 8, ..., 120
    const int r0 = i_base + hw;
    const int r1 = i_base + hw + 8;

    const size_t q_dim = static_cast<size_t>(H_QK) * DK;
    const size_t k_dim = static_cast<size_t>(H_QK) * R * DK;
    const size_t v_dim = static_cast<size_t>(H_V) * R * DV;
    const size_t qkv_dim = q_dim + k_dim + v_dim;

    const int cur_slot = (d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
    const bool ring_mode = (ring_slots > 1 && hist_stride > 0);
    float* s_base = ring_mode ? (state_f32 + static_cast<size_t>(cur_slot) * hist_stride) : state_f32;
    const size_t off0 = (static_cast<size_t>(h) * DV + r0) * DK + c0;
    const size_t off1 = (static_cast<size_t>(h) * DV + r1) * DK + c0;
    float4 sa0 = *reinterpret_cast<const float4*>(s_base + off0);
    float4 sa1 = *reinterpret_cast<const float4*>(s_base + off0 + 4);
    float4 sb0 = *reinterpret_cast<const float4*>(s_base + off1);
    float4 sb1 = *reinterpret_cast<const float4*>(s_base + off1 + 4);

    __shared__ alignas(16) float s_q[CHUNK][DK];              // 4,096 B
    __shared__ alignas(16) float s_k[CHUNK][R][DK];           // 12,288 B
    __shared__ float             s_g[CHUNK];                  // 32 B
    __shared__ float             s_b[CHUNK][R];               // 96 B
    __shared__ float             s_v[CHUNK][R][ROWS_PER_CTA]; // 1,536 B (total = 18,048 B = 17.6 KiB!)

    for (int m0 = 0; m0 < M; m0 += CHUNK) {
        const int cur_c = min(CHUNK, M - m0);
        const int total_vecs = cur_c * (1 + R);

        for (int idx = warp; idx < total_vecs; idx += 4) {
            const int cm = idx >> 2;
            const int vec = idx & 3;
            const float* row = qkv_convolved + static_cast<size_t>(m0 + cm) * qkv_dim;
            const float* src = (vec == 0)
                ? (row + static_cast<size_t>(h_qk) * DK + (lane << 2))
                : (row + q_dim + (static_cast<size_t>(h_qk) * R + (vec - 1)) * DK + (lane << 2));
            const float4 v = *reinterpret_cast<const float4*>(src);
            float sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
            sq = warp_allreduce_sum(sq);
            float inv = rsqrtf(sq + 1e-6f);
            if (vec == 0) inv *= INV_SQRT_DK;
            float* dst = (vec == 0) ? (&s_q[cm][lane << 2]) : (&s_k[cm][vec - 1][lane << 2]);
            *reinterpret_cast<float4*>(dst) = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }

        if (tid < cur_c) {
            s_g[tid] = __expf(g_f32[static_cast<size_t>(m0 + tid) * H_V + h]);
        }
        if (tid < cur_c * R) {
            const int cm = tid / R;
            const int u = tid - cm * R;
            s_b[cm][u] = beta_f32[(static_cast<size_t>(m0 + cm) * H_V + h) * R + u];
        }
        const int total_v = cur_c * R * ROWS_PER_CTA;
        for (int vi = tid; vi < total_v; vi += 128) {
            const int cm = vi / (R * ROWS_PER_CTA);
            const int rem = vi - cm * (R * ROWS_PER_CTA);
            const int u = rem / ROWS_PER_CTA;
            const int rr = rem - u * ROWS_PER_CTA;
            const float* row = qkv_convolved + static_cast<size_t>(m0 + cm) * qkv_dim;
            s_v[cm][u][rr] = row[q_dim + k_dim + (static_cast<size_t>(h) * R + u) * DV + i_base + rr];
        }
        __syncthreads();

        for (int cm = 0; cm < cur_c; ++cm) {
            const float g_exp = s_g[cm];
            sa0.x *= g_exp; sa0.y *= g_exp; sa0.z *= g_exp; sa0.w *= g_exp;
            sa1.x *= g_exp; sa1.y *= g_exp; sa1.z *= g_exp; sa1.w *= g_exp;
            sb0.x *= g_exp; sb0.y *= g_exp; sb0.z *= g_exp; sb0.w *= g_exp;
            sb1.x *= g_exp; sb1.y *= g_exp; sb1.z *= g_exp; sb1.w *= g_exp;

#pragma unroll
            for (int u = 0; u < R; ++u) {
                const float4 k0 = *reinterpret_cast<const float4*>(&s_k[cm][u][c0]);
                const float4 k1 = *reinterpret_cast<const float4*>(&s_k[cm][u][c0 + 4]);
                const float bu = s_b[cm][u];
                const float va = s_v[cm][u][hw];
                const float vb = s_v[cm][u][hw + 8];
                float pa = fmaf(sa0.x, k0.x, fmaf(sa0.y, k0.y, fmaf(sa0.z, k0.z, sa0.w * k0.w)))
                         + fmaf(sa1.x, k1.x, fmaf(sa1.y, k1.y, fmaf(sa1.z, k1.z, sa1.w * k1.w)));
                float pb = fmaf(sb0.x, k0.x, fmaf(sb0.y, k0.y, fmaf(sb0.z, k0.z, sb0.w * k0.w)))
                         + fmaf(sb1.x, k1.x, fmaf(sb1.y, k1.y, fmaf(sb1.z, k1.z, sb1.w * k1.w)));
                pa = half_warp_allreduce_sum(pa);
                pb = half_warp_allreduce_sum(pb);
                const float dva = bu * (va - pa);
                const float dvb = bu * (vb - pb);
                sa0.x = fmaf(dva, k0.x, sa0.x); sa0.y = fmaf(dva, k0.y, sa0.y);
                sa0.z = fmaf(dva, k0.z, sa0.z); sa0.w = fmaf(dva, k0.w, sa0.w);
                sa1.x = fmaf(dva, k1.x, sa1.x); sa1.y = fmaf(dva, k1.y, sa1.y);
                sa1.z = fmaf(dva, k1.z, sa1.z); sa1.w = fmaf(dva, k1.w, sa1.w);
                sb0.x = fmaf(dvb, k0.x, sb0.x); sb0.y = fmaf(dvb, k0.y, sb0.y);
                sb0.z = fmaf(dvb, k0.z, sb0.z); sb0.w = fmaf(dvb, k0.w, sb0.w);
                sb1.x = fmaf(dvb, k1.x, sb1.x); sb1.y = fmaf(dvb, k1.y, sb1.y);
                sb1.z = fmaf(dvb, k1.z, sb1.z); sb1.w = fmaf(dvb, k1.w, sb1.w);
            }

            const float4 qa = *reinterpret_cast<const float4*>(&s_q[cm][c0]);
            const float4 qb = *reinterpret_cast<const float4*>(&s_q[cm][c0 + 4]);
            float opa = fmaf(sa0.x, qa.x, fmaf(sa0.y, qa.y, fmaf(sa0.z, qa.z, sa0.w * qa.w)))
                      + fmaf(sa1.x, qb.x, fmaf(sa1.y, qb.y, fmaf(sa1.z, qb.z, sa1.w * qb.w)));
            float opb = fmaf(sb0.x, qa.x, fmaf(sb0.y, qa.y, fmaf(sb0.z, qa.z, sb0.w * qa.w)))
                      + fmaf(sb1.x, qb.x, fmaf(sb1.y, qb.y, fmaf(sb1.z, qb.z, sb1.w * qb.w)));
            opa = half_warp_allreduce_sum(opa);
            opb = half_warp_allreduce_sum(opb);
            if (ln == 0) {
                const size_t ob = (static_cast<size_t>(m0 + cm) * H_V + h) * DV;
                out_f32[ob + r0] = opa;
                out_f32[ob + r1] = opb;
            }
        }
        if (m0 + CHUNK < M) {
            __syncthreads();
        }
    }

    *reinterpret_cast<float4*>(s_base + off0)     = sa0;
    *reinterpret_cast<float4*>(s_base + off0 + 4) = sa1;
    *reinterpret_cast<float4*>(s_base + off1)     = sb0;
    *reinterpret_cast<float4*>(s_base + off1 + 4) = sb1;
}

// Wave-23 C1: gfx1100 barrier-decoupled GDP-H3 prefill v2 kernel.
// DV_SPLITS=8 -> H_V*8 = 192 CTAs (2.0 CTAs/CU on RX 7900 XTX), ROWS_PER_CTA=8,
// CHUNK=8, 128 threads (4 waves/CTA), 17.125 KiB LDS (4+ CTAs/WGP).
// Stages outputs in s_out[CHUNK][ROWS_PER_CTA] and flushes coalesced float4 stores once per chunk.
// Optionally fuses g_exp and beta directly from raw gate tensors when FUSE_GATES=true.
template <bool FUSE_GATES>
__global__ __launch_bounds__(128)
void gdp_recurrence_h3_dk128_dv64_prefill_v2_kernel(
    const float* __restrict__ qkv_convolved,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int M, int H_QK, int H_V,
    size_t hist_stride,
    const int32_t* __restrict__ d_ring_slot,
    int ring_slots,
    const float* __restrict__ decay_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float gdp_cder_ratio)
{
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int R = 3;
    constexpr int CHUNK = 8;
    constexpr int DV_SPLITS = 8;
    constexpr int ROWS_PER_CTA = DV / DV_SPLITS; // 8 DV rows per CTA
    constexpr float INV_SQRT_DK = 0.08838834764831845f;

    const int h = blockIdx.x >> 3;
    const int s = blockIdx.x & 7;
    if (h >= H_V) return;
    const int h_qk = (h * H_QK) / H_V;
    const int i_base = s * ROWS_PER_CTA;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int hw   = tid >> 4;    // 0..7 (1 half-warp per DV row)
    const int ln   = tid & 15;    // 0..15
    const int c0   = ln << 3;     // 0, 8, ..., 120
    const int dv_row = i_base + hw;

    const size_t q_dim = static_cast<size_t>(H_QK) * DK;
    const size_t k_dim = static_cast<size_t>(H_QK) * R * DK;
    const size_t v_dim = static_cast<size_t>(H_V) * R * DV;
    const size_t qkv_dim = q_dim + k_dim + v_dim;

    const int cur_slot = (d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
    const bool ring_mode = (ring_slots > 1 && hist_stride > 0);
    const size_t elem_off = (static_cast<size_t>(h) * DV + dv_row) * DK + c0;
    float* s_row = (ring_mode ? (state_f32 + static_cast<size_t>(cur_slot) * hist_stride) : state_f32) + elem_off;
    float4 s0 = *reinterpret_cast<const float4*>(s_row);
    float4 s1 = *reinterpret_cast<const float4*>(s_row + 4);

    float neg_exp_a_log = 0.0f;
    float dt_bias_h = 0.0f;
    if constexpr (FUSE_GATES) {
        neg_exp_a_log = wr_uniform_f32(-__expf(a_log[h]));
        dt_bias_h = (dt_bias != nullptr) ? dt_bias[h] : 0.0f;
    }

    __shared__ alignas(16) float s_q[CHUNK][DK];              //  4,096 B
    __shared__ alignas(16) float s_k[CHUNK][R][DK];           // 12,288 B
    __shared__ float             s_g[CHUNK];                  //     32 B
    __shared__ float             s_b[CHUNK][R];               //     96 B
    __shared__ alignas(16) float s_v[CHUNK][R][ROWS_PER_CTA]; //    768 B
    __shared__ alignas(16) float s_out[CHUNK][ROWS_PER_CTA];  //    256 B (total = 17,536 B = 17.125 KiB)

    for (int m0 = 0; m0 < M; m0 += CHUNK) {
        const int cur_c = min(CHUNK, M - m0);
        const int total_vecs = cur_c * (1 + R);

        // 1. Parallel L2-normalization of all Q & K vectors across all 4 warps.
        for (int idx = warp; idx < total_vecs; idx += 4) {
            const int cm = idx >> 2;
            const int vec = idx & 3;
            const float* row = qkv_convolved + static_cast<size_t>(m0 + cm) * qkv_dim;
            const float* src = (vec == 0)
                ? (row + static_cast<size_t>(h_qk) * DK + (lane << 2))
                : (row + q_dim + (static_cast<size_t>(h_qk) * R + (vec - 1)) * DK + (lane << 2));
            const float4 v = *reinterpret_cast<const float4*>(src);
            float sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
            sq = warp_allreduce_sum(sq);
            float inv = rsqrtf(sq + 1e-6f);
            if (vec == 0) inv *= INV_SQRT_DK;
            float* dst = (vec == 0) ? (&s_q[cm][lane << 2]) : (&s_k[cm][vec - 1][lane << 2]);
            *reinterpret_cast<float4*>(dst) = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }

        // 2. Cooperative disjoint-warp prefetch of g, beta, and float4-coalesced v_target into LDS.
        if (tid < cur_c) {
            if constexpr (FUSE_GATES) {
                const float raw = decay_raw[static_cast<size_t>(m0 + tid) * H_V + h] + dt_bias_h;
                float g = neg_exp_a_log * softplus_safe(raw);
                if (has_lower_bound) g = fmaxf(g, lower_bound);
                if (decay_shift != 0.0f) g = fminf(g + decay_shift, 0.0f);
                g = apply_gdp_cder_f32(g, gdp_cder_ratio);
                s_g[tid] = __expf(g);
            } else {
                s_g[tid] = __expf(g_f32[static_cast<size_t>(m0 + tid) * H_V + h]);
            }
        } else if (tid >= 32 && tid < 32 + cur_c * R) {
            const int bi = tid - 32;
            const int cm = bi / R;
            const int u = bi - cm * R;
            if constexpr (FUSE_GATES) {
                s_b[cm][u] = sigmoid_safe(beta_raw[(static_cast<size_t>(m0 + cm) * H_V + h) * R + u]);
            } else {
                s_b[cm][u] = beta_f32[(static_cast<size_t>(m0 + cm) * H_V + h) * R + u];
            }
        } else if (tid >= 64 && tid < 64 + cur_c * (R * (ROWS_PER_CTA / 4))) {
            const int vi = tid - 64;
            const int cm = vi / (R * 2);
            const int rem = vi - cm * (R * 2);
            const int u = rem >> 1;
            const int f4_i = rem & 1;
            const float* v_src = qkv_convolved + static_cast<size_t>(m0 + cm) * qkv_dim
                               + q_dim + k_dim + (static_cast<size_t>(h) * R + u) * DV + i_base + (f4_i << 2);
            *reinterpret_cast<float4*>(&s_v[cm][u][f4_i << 2]) = *reinterpret_cast<const float4*>(v_src);
        }
        // Barrier 1: waits for s_q..s_v writes AND prior chunk's warp-0 s_out flush reads.
        __syncthreads();

        // 3. Barrier-free inner recurrence over CHUNK tokens, staging outputs into s_out.
        for (int cm = 0; cm < cur_c; ++cm) {
            const float g_exp = s_g[cm];
            s0.x *= g_exp; s0.y *= g_exp; s0.z *= g_exp; s0.w *= g_exp;
            s1.x *= g_exp; s1.y *= g_exp; s1.z *= g_exp; s1.w *= g_exp;

            const float4 k0a = *reinterpret_cast<const float4*>(&s_k[cm][0][c0]);
            const float4 k0b = *reinterpret_cast<const float4*>(&s_k[cm][0][c0 + 4]);
            const float4 k1a = *reinterpret_cast<const float4*>(&s_k[cm][1][c0]);
            const float4 k1b = *reinterpret_cast<const float4*>(&s_k[cm][1][c0 + 4]);
            const float4 k2a = *reinterpret_cast<const float4*>(&s_k[cm][2][c0]);
            const float4 k2b = *reinterpret_cast<const float4*>(&s_k[cm][2][c0 + 4]);
            const float4 qa  = *reinterpret_cast<const float4*>(&s_q[cm][c0]);
            const float4 qb  = *reinterpret_cast<const float4*>(&s_q[cm][c0 + 4]);

            auto step_u = [&](const float4& k0, const float4& k1, float bu, float vu) {
                float v_pred = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)))
                             + fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, s1.w * k1.w)));
                v_pred = half_warp_allreduce_sum(v_pred);
                const float dv = bu * (vu - v_pred);
                s0.x = fmaf(dv, k0.x, s0.x); s0.y = fmaf(dv, k0.y, s0.y);
                s0.z = fmaf(dv, k0.z, s0.z); s0.w = fmaf(dv, k0.w, s0.w);
                s1.x = fmaf(dv, k1.x, s1.x); s1.y = fmaf(dv, k1.y, s1.y);
                s1.z = fmaf(dv, k1.z, s1.z); s1.w = fmaf(dv, k1.w, s1.w);
            };
            step_u(k0a, k0b, s_b[cm][0], s_v[cm][0][hw]);
            step_u(k1a, k1b, s_b[cm][1], s_v[cm][1][hw]);
            step_u(k2a, k2b, s_b[cm][2], s_v[cm][2][hw]);

            float op = fmaf(s0.x, qa.x, fmaf(s0.y, qa.y, fmaf(s0.z, qa.z, s0.w * qa.w)))
                     + fmaf(s1.x, qb.x, fmaf(s1.y, qb.y, fmaf(s1.z, qb.z, s1.w * qb.w)));
            op = half_warp_allreduce_sum(op);
            if (ln == 0) {
                s_out[cm][hw] = op;
            }
        }
        // Barrier 2: ensures s_out writes visible to warp 0 AND s_q..s_v reads done before next chunk.
        __syncthreads();

        // 4. Coalesced float4 flush of s_out (warps 1..3 overlap next chunk's global loads!).
        if (tid < cur_c * (ROWS_PER_CTA / 4)) {
            const int cm = tid >> 1;
            const int f4_i = tid & 1;
            *reinterpret_cast<float4*>(
                out_f32 + (static_cast<size_t>(m0 + cm) * H_V + h) * DV + i_base + (f4_i << 2)) =
                *reinterpret_cast<const float4*>(&s_out[cm][f4_i << 2]);
        }
    }

    *reinterpret_cast<float4*>(s_row)     = s0;
    *reinterpret_cast<float4*>(s_row + 4) = s1;
}

// ============================================================================
// Pure-FP32 Chunkwise WY GDP-H3 Prefill (BT=16, R=3, DK=128, DV=64)
// Exact WY representation using caller-supplied d_scratch (0.00 MiB extra VRAM!).
// ============================================================================

constexpr int GDP_WY_BT = 16;

// Stage 1 (parallel over [num_chunks, H_V]):
//   - L2-normalizes Q [BT, DK] and K [BT*R, DK], stores cumulative G [BT*R]
//   - Forms unit lower-triangular I + A where A[i,j] = beta_i * exp(G[i]-G[j]) * (k_i^T k_j)
//   - Inverts T = (I + A)^(-1) in-place in LDS (48x48 = 9 KiB)
//   - Writes W = T diag(beta * exp(G)) K  [NC, H_V, 48, 128]
//            U = T diag(beta) V           [NC, H_V, 48, 64]
//            K_norm                       [NC, H_V, 48, 128]
//            Q_norm                       [NC, H_V, 16, 128]
//            G_cum                        [NC, H_V, 48]
__global__ __launch_bounds__(256)
void gdp_wy_stage1_kernel(
    const float* __restrict__ qkv_convolved,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    float* __restrict__ W_buf,
    float* __restrict__ U_buf,
    float* __restrict__ Kn_buf,
    float* __restrict__ Qn_buf,
    float* __restrict__ G_buf,
    int M, int H_QK, int H_V, int num_chunks)
{
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int R  = 3;
    constexpr int N  = GDP_WY_BT * R; // 48
    constexpr float INV_SQRT_DK = 0.08838834764831845f;

    const int c_idx = blockIdx.x;
    const int h     = blockIdx.y;
    if (c_idx >= num_chunks || h >= H_V) return;

    const int m0 = c_idx * GDP_WY_BT;
    const int L  = min(GDP_WY_BT, M - m0);
    const int N_cur = L * R;
    const int h_qk = (h * H_QK) / H_V;

    const size_t q_dim = static_cast<size_t>(H_QK) * DK;
    const size_t k_dim = static_cast<size_t>(H_QK) * R * DK;
    const size_t v_dim = static_cast<size_t>(H_V) * R * DV;
    const size_t qkv_dim = q_dim + k_dim + v_dim;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) float s_q[GDP_WY_BT][DK]; // 8,192 B
    __shared__ alignas(16) float s_k[N][DK];         // 24,576 B
    __shared__ float             s_AT[N][N];         // 9,216 B (holds A, overwritten in-place by T)
    __shared__ float             s_a_row[N];         // 192 B
    __shared__ float             s_G[N];             // 192 B
    __shared__ float             s_b[N];             // 192 B (total = ~42.6 KiB <= 48 KiB!)

    // 1. Cumulative log-decay G[t*R+u] = sum_{s=0}^t g_s and beta[t*R+u]
    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < L; ++t) {
            acc += g_f32[static_cast<size_t>(m0 + t) * H_V + h];
#pragma unroll
            for (int u = 0; u < R; ++u) {
                s_G[t * R + u] = acc;
            }
        }
        for (int p = N_cur; p < N; ++p) s_G[p] = acc;
    }
    if (tid < N_cur) {
        const int t = tid / R;
        const int u = tid - t * R;
        s_b[tid] = beta_f32[(static_cast<size_t>(m0 + t) * H_V + h) * R + u];
    } else if (tid < N) {
        s_b[tid] = 0.0f;
    }

    // 2. Parallel L2-norm of Q[0..L-1] and K[0..N_cur-1]
    const int tot_vecs = L * (1 + R);
    for (int idx = warp; idx < tot_vecs; idx += 8) {
        const int t = idx >> 2;
        const int vec = idx & 3;
        const float* row = qkv_convolved + static_cast<size_t>(m0 + t) * qkv_dim;
        const float* src = (vec == 0)
            ? (row + static_cast<size_t>(h_qk) * DK + (lane << 2))
            : (row + q_dim + (static_cast<size_t>(h_qk) * R + (vec - 1)) * DK + (lane << 2));
        const float4 v = *reinterpret_cast<const float4*>(src);
        float sq = warp_allreduce_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
        float inv = rsqrtf(sq + 1e-6f);
        if (vec == 0) inv *= INV_SQRT_DK;
        float* dst = (vec == 0) ? (&s_q[t][lane << 2]) : (&s_k[t * R + (vec - 1)][lane << 2]);
        *reinterpret_cast<float4*>(dst) = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
    __syncthreads();

    const size_t slot = static_cast<size_t>(c_idx) * H_V + h;
    float* Qn_dst = Qn_buf + slot * (GDP_WY_BT * DK);
    float* Kn_dst = Kn_buf + slot * (N * DK);
    float* W_dst  = W_buf  + slot * (N * DK);
    float* U_dst  = U_buf  + slot * (N * DV);
    float* G_dst  = G_buf  + slot * N;

    // Store Qn, Kn, G
    for (int i = tid; i < (L * DK) / 4; i += 256) {
        reinterpret_cast<float4*>(Qn_dst)[i] = reinterpret_cast<const float4*>(&s_q[0][0])[i];
    }
    for (int i = tid; i < (N_cur * DK) / 4; i += 256) {
        reinterpret_cast<float4*>(Kn_dst)[i] = reinterpret_cast<const float4*>(&s_k[0][0])[i];
    }
    if (tid < N) G_dst[tid] = s_G[tid];

    // 3. Build strictly lower-triangular A[i, j] = beta_i * exp(G[i] - G[j]) * (k_i^T k_j) for j < i
    const int tot_pairs = N_cur * N_cur;
    for (int idx = tid; idx < tot_pairs; idx += 256) {
        const int i = idx / N_cur;
        const int j = idx - i * N_cur;
        float val = 0.0f;
        if (i == j) {
            val = 1.0f;
        } else if (i > j) {
            float dot = 0.0f;
            const float4* ki = reinterpret_cast<const float4*>(&s_k[i][0]);
            const float4* kj = reinterpret_cast<const float4*>(&s_k[j][0]);
#pragma unroll
            for (int d4 = 0; d4 < DK / 4; ++d4) {
                const float4 a = ki[d4];
                const float4 b = kj[d4];
                dot = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, dot))));
            }
            val = s_b[i] * __expf(s_G[i] - s_G[j]) * dot;
        }
        s_AT[i][j] = val;
    }
    __syncthreads();

    // 4. Exact in-place unit lower-triangular inversion T = (I + A)^(-1)
    for (int i = 1; i < N_cur; ++i) {
        if (tid < i) s_a_row[tid] = s_AT[i][tid];
        __syncthreads();
        if (tid < i) {
            const int j = tid;
            float sum = 0.0f;
            for (int m = j; m < i; ++m) {
                sum = fmaf(s_a_row[m], s_AT[m][j], sum);
            }
            s_AT[i][j] = -sum;
        }
        __syncthreads();
    }

    // 5. W[i, d] = sum_{j<=i} T[i, j] * beta[j] * exp(G[j]) * K[j, d]
    //    U[i, d] = sum_{j<=i} T[i, j] * beta[j] * V[j, d]
    // Scale s_k in-place by beta[j] * exp(G[j]) (Kn was already saved above!)
    for (int j = tid; j < N_cur; j += 256) {
        const float sc = s_b[j] * __expf(s_G[j]);
        float4* kj = reinterpret_cast<float4*>(&s_k[j][0]);
#pragma unroll
        for (int d4 = 0; d4 < DK / 4; ++d4) {
            float4 v = kj[d4];
            kj[d4] = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
        }
    }
    __syncthreads();

    // Compute W [N_cur, DK] (1 thread per (i, d4) across 256 threads)
    for (int idx = tid; idx < N_cur * (DK / 4); idx += 256) {
        const int i = idx / (DK / 4);
        const int d4 = idx - i * (DK / 4);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j <= i; ++j) {
            const float tij = s_AT[i][j];
            const float4 kj = reinterpret_cast<const float4*>(&s_k[j][0])[d4];
            acc.x = fmaf(tij, kj.x, acc.x);
            acc.y = fmaf(tij, kj.y, acc.y);
            acc.z = fmaf(tij, kj.z, acc.z);
            acc.w = fmaf(tij, kj.w, acc.w);
        }
        reinterpret_cast<float4*>(W_dst)[i * (DK / 4) + d4] = acc;
    }

    // Compute U [N_cur, DV] (reuse qkv_convolved V directly with beta[j])
    for (int idx = tid; idx < N_cur * DV; idx += 256) {
        const int i = idx / DV;
        const int d = idx - i * DV;
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            const int t = j / R;
            const int u = j - t * R;
            const float* row = qkv_convolved + static_cast<size_t>(m0 + t) * qkv_dim;
            const float vj = row[q_dim + k_dim + (static_cast<size_t>(h) * R + u) * DV + d];
            acc = fmaf(s_AT[i][j] * s_b[j], vj, acc);
        }
        U_dst[i * DV + d] = acc;
    }
}

// Stage 2 (sequential over chunks 0..num_chunks-1, parallel over [H_V * 4] CTAs):
//   - DV = U - W S_0^T  (written in-place back into U_buf)
//   - O_inter[t] = S_0 * (exp(G[t*R+R-1]) * Qn[t])  (written to out_f32)
//   - S_next = exp(G_end) * S_0 + DV^T * K_dec
__global__ __launch_bounds__(256)
void gdp_wy_stage2_kernel(
    const float* __restrict__ W_buf,
    float* __restrict__ U_dv_buf,
    const float* __restrict__ Kn_buf,
    const float* __restrict__ Qn_buf,
    const float* __restrict__ G_buf,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int M, int H_V, int num_chunks,
    size_t hist_stride,
    const int32_t* __restrict__ d_ring_slot,
    int ring_slots)
{
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int R  = 3;
    constexpr int N  = GDP_WY_BT * R; // 48
    constexpr int ROWS_PER_CTA = 16;  // DV_SPLITS = 4

    const int h = blockIdx.x >> 2;
    const int s = blockIdx.x & 3;
    if (h >= H_V) return;
    const int i_base = s * ROWS_PER_CTA;

    const int tid = threadIdx.x;
    const int row_local = tid >> 4; // 0..15
    const int ln = tid & 15;        // 0..15
    const int c0 = ln << 3;         // 0..120
    const int dv_row = i_base + row_local;

    const int cur_slot = (d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
    const bool ring_mode = (ring_slots > 1 && hist_stride > 0);
    const size_t elem_off = (static_cast<size_t>(h) * DV + dv_row) * DK + c0;
    float* s_row = (ring_mode ? (state_f32 + static_cast<size_t>(cur_slot) * hist_stride) : state_f32) + elem_off;
    float4 s0 = *reinterpret_cast<const float4*>(s_row);
    float4 s1 = *reinterpret_cast<const float4*>(s_row + 4);

    __shared__ alignas(16) float s_wk[N][DK];             // 24,576 B (holds W then Kn_dec)
    __shared__ float             s_dv[N][ROWS_PER_CTA];   //  3,072 B
    __shared__ float             s_G[N];                  //    192 B (total ~27.8 KiB)

    for (int c_idx = 0; c_idx < num_chunks; ++c_idx) {
        const int m0 = c_idx * GDP_WY_BT;
        const int L  = min(GDP_WY_BT, M - m0);
        const int N_cur = L * R;
        const size_t slot = static_cast<size_t>(c_idx) * H_V + h;

        const float* W_ptr  = W_buf    + slot * (N * DK);
        float* U_ptr        = U_dv_buf + slot * (N * DV);
        const float* Kn_ptr = Kn_buf   + slot * (N * DK);
        const float* Qn_ptr = Qn_buf   + slot * (GDP_WY_BT * DK);
        const float* G_ptr  = G_buf    + slot * N;

        for (int i = tid; i < (N_cur * DK) / 4; i += 256) {
            reinterpret_cast<float4*>(&s_wk[0][0])[i] = reinterpret_cast<const float4*>(W_ptr)[i];
        }
        if (tid < N) s_G[tid] = G_ptr[tid];
        __syncthreads();

        // 1. O_inter[t] = exp(G[t*R+R-1]) * (S_0 * Qn[t])
        for (int t = 0; t < L; ++t) {
            const float4 qa = *reinterpret_cast<const float4*>(Qn_ptr + t * DK + c0);
            const float4 qb = *reinterpret_cast<const float4*>(Qn_ptr + t * DK + c0 + 4);
            float op = fmaf(s0.x, qa.x, fmaf(s0.y, qa.y, fmaf(s0.z, qa.z, s0.w * qa.w)))
                     + fmaf(s1.x, qb.x, fmaf(s1.y, qb.y, fmaf(s1.z, qb.z, s1.w * qb.w)));
            op = half_warp_allreduce_sum(op);
            if (ln == 0) {
                out_f32[(static_cast<size_t>(m0 + t) * H_V + h) * DV + dv_row] = op * __expf(s_G[t * R + (R - 1)]);
            }
        }

        // 2. DV[j, dv_row] = U[j, dv_row] - dot(W[j], S_0[dv_row])
        for (int j = 0; j < N_cur; ++j) {
            const float4 wa = *reinterpret_cast<const float4*>(&s_wk[j][c0]);
            const float4 wb = *reinterpret_cast<const float4*>(&s_wk[j][c0 + 4]);
            float ws = fmaf(s0.x, wa.x, fmaf(s0.y, wa.y, fmaf(s0.z, wa.z, s0.w * wa.w)))
                     + fmaf(s1.x, wb.x, fmaf(s1.y, wb.y, fmaf(s1.z, wb.z, s1.w * wb.w)));
            ws = half_warp_allreduce_sum(ws);
            if (ln == 0) {
                const float dv = U_ptr[j * DV + dv_row] - ws;
                s_dv[j][row_local] = dv;
                U_ptr[j * DV + dv_row] = dv;
            }
        }
        __syncthreads();

        // 3. Load Kn into s_wk and update S_next = exp(G_end) * S_0 + sum_j DV[j] * exp(G_end - G[j]) * Kn[j]
        for (int i = tid; i < (N_cur * DK) / 4; i += 256) {
            reinterpret_cast<float4*>(&s_wk[0][0])[i] = reinterpret_cast<const float4*>(Kn_ptr)[i];
        }
        __syncthreads();

        const float g_end = s_G[N_cur - 1];
        const float ge = __expf(g_end);
        s0.x *= ge; s0.y *= ge; s0.z *= ge; s0.w *= ge;
        s1.x *= ge; s1.y *= ge; s1.z *= ge; s1.w *= ge;
        for (int j = 0; j < N_cur; ++j) {
            const float dv_dec = s_dv[j][row_local] * __expf(g_end - s_G[j]);
            const float4 ka = *reinterpret_cast<const float4*>(&s_wk[j][c0]);
            const float4 kb = *reinterpret_cast<const float4*>(&s_wk[j][c0 + 4]);
            s0.x = fmaf(dv_dec, ka.x, s0.x); s0.y = fmaf(dv_dec, ka.y, s0.y);
            s0.z = fmaf(dv_dec, ka.z, s0.z); s0.w = fmaf(dv_dec, ka.w, s0.w);
            s1.x = fmaf(dv_dec, kb.x, s1.x); s1.y = fmaf(dv_dec, kb.y, s1.y);
            s1.z = fmaf(dv_dec, kb.z, s1.z); s1.w = fmaf(dv_dec, kb.w, s1.w);
        }
        if (c_idx + 1 < num_chunks) {
            __syncthreads();
        }
    }

    *reinterpret_cast<float4*>(s_row)     = s0;
    *reinterpret_cast<float4*>(s_row + 4) = s1;
}

// Stage 3 (parallel over [num_chunks, H_V]):
//   O[t, d] = O_inter[t, d] + sum_{j <= t*R+R-1} exp(G[t*R+R-1] - G[j]) * (Qn[t]^T Kn[j]) * DV[j, d]
__global__ __launch_bounds__(256)
void gdp_wy_stage3_kernel(
    const float* __restrict__ DV_buf,
    const float* __restrict__ Kn_buf,
    const float* __restrict__ Qn_buf,
    const float* __restrict__ G_buf,
    float* __restrict__ out_f32,
    int M, int H_V, int num_chunks)
{
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int R  = 3;
    constexpr int N  = GDP_WY_BT * R; // 48

    const int c_idx = blockIdx.x;
    const int h     = blockIdx.y;
    if (c_idx >= num_chunks || h >= H_V) return;

    const int m0 = c_idx * GDP_WY_BT;
    const int L  = min(GDP_WY_BT, M - m0);
    const int N_cur = L * R;
    const size_t slot = static_cast<size_t>(c_idx) * H_V + h;

    const int tid = threadIdx.x;
    __shared__ alignas(16) float s_q[GDP_WY_BT][DK]; // 8,192 B
    __shared__ alignas(16) float s_k[N][DK];         // 24,576 B
    __shared__ alignas(16) float s_dv[N][DV];        // 12,288 B
    __shared__ float             s_G[N];             // 192 B (total ~45.2 KiB <= 48 KiB!)

    const float* Qn_ptr = Qn_buf + slot * (GDP_WY_BT * DK);
    const float* Kn_ptr = Kn_buf + slot * (N * DK);
    const float* DV_ptr = DV_buf + slot * (N * DV);
    const float* G_ptr  = G_buf  + slot * N;

    for (int i = tid; i < (L * DK) / 4; i += 256) {
        reinterpret_cast<float4*>(&s_q[0][0])[i] = reinterpret_cast<const float4*>(Qn_ptr)[i];
    }
    for (int i = tid; i < (N_cur * DK) / 4; i += 256) {
        reinterpret_cast<float4*>(&s_k[0][0])[i] = reinterpret_cast<const float4*>(Kn_ptr)[i];
    }
    for (int i = tid; i < (N_cur * DV) / 4; i += 256) {
        reinterpret_cast<float4*>(&s_dv[0][0])[i] = reinterpret_cast<const float4*>(DV_ptr)[i];
    }
    if (tid < N) s_G[tid] = G_ptr[tid];
    __syncthreads();

    // 256 threads compute O_intra[t0 + tb, d] in 4-row tiles (s_attn_row = 768 B -> total 45.9 KiB < 48 KiB!)
    __shared__ float s_attn_row[4][N]; // 768 B
    const int d_out = tid & 63;
    const int tb_out = tid >> 6; // 0..3

    for (int t0 = 0; t0 < L; t0 += 4) {
        const int t_cnt = min(4, L - t0);
        if (tid < t_cnt * N) {
            const int tb = tid / N;
            const int j  = tid - tb * N;
            const int t  = t0 + tb;
            const int p_t = t * R + (R - 1);
            float a = 0.0f;
            if (j <= p_t) {
                float dot = 0.0f;
                const float4* qt = reinterpret_cast<const float4*>(&s_q[t][0]);
                const float4* kj = reinterpret_cast<const float4*>(&s_k[j][0]);
#pragma unroll
                for (int d4 = 0; d4 < DK / 4; ++d4) {
                    const float4 qv = qt[d4];
                    const float4 kv = kj[d4];
                    dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, fmaf(qv.w, kv.w, dot))));
                }
                a = __expf(s_G[p_t] - s_G[j]) * dot;
            }
            s_attn_row[tb][j] = a;
        }
        __syncthreads();

        if (tb_out < t_cnt) {
            const int t = t0 + tb_out;
            const int p_t = t * R + (R - 1);
            float acc = 0.0f;
            for (int j = 0; j <= p_t; ++j) {
                acc = fmaf(s_attn_row[tb_out][j], s_dv[j][d_out], acc);
            }
            out_f32[(static_cast<size_t>(m0 + t) * H_V + h) * DV + d_out] += acc;
        }
        if (t0 + 4 < L) {
            __syncthreads();
        }
    }
}

// ============================================================================
// Decode Rank #4: Fused GDP Decode Chain Kernel (M <= 8, conv_k == 4, H_QK == H_V, DK == 128, DV == 64, R <= 8)
// 1 CTA per head (512 threads = 16 warps = 32 half-warps, 2 DV rows/half-warp):
//   - Fuses conv1d_silu_k4 + compute_gates + recurrence_h3 [+ optional z_gate*silu + o_norm]
//   - ZERO inter-CTA conv_state ring races even for speculative verify (ring_save_hist == true)!
//   - Collapses 3-4 graph nodes per GDP layer -> 1 node (-64 to -96 nodes/round)!
// ============================================================================

template <bool MULTI_SLOT = false, bool HAS_BATCH_DELTA = false>
__global__ __launch_bounds__(512)
void gdp_decode_fused_h3_dk128_dv64_kernel(
    const float* __restrict__ qkv_raw,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    const float* __restrict__ decay_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* __restrict__ ssm_state,
    float* __restrict__ out_f32,
    int M, int H_V, int num_householder,
    float* __restrict__ conv_state_hist,
    size_t conv_hist_stride,
    float* __restrict__ ssm_state_hist,
    size_t ssm_hist_stride,
    const int32_t* __restrict__ d_ring_slot,
    int ring_slots,
    const float* __restrict__ z_gate,
    const float* __restrict__ o_norm_w,
    float norm_eps,
    float gdp_cder_ratio,
    const int32_t* __restrict__ d_gdp_slot_ids = nullptr,
    BatchGdpDeltaOut batch_delta = {})
{
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int MAX_R = 8;
    constexpr float INV_SQRT_DK = 0.08838834764831845f;

    const int h = blockIdx.x;
    if (h >= H_V) return;

    const int tid  = threadIdx.x; // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31
    const int hw   = tid >> 4;    // 0..31
    const int ln   = tid & 15;    // 0..15
    const int c0   = ln << 3;     // 0..120
    const int r0   = hw;          // 0..31
    const int r1   = hw + 32;     // 32..63

    const size_t q_dim = static_cast<size_t>(H_V) * DK;
    const size_t k_dim = static_cast<size_t>(H_V) * num_householder * DK;
    const size_t v_dim = static_cast<size_t>(H_V) * num_householder * DV;
    const size_t C     = q_dim + k_dim + v_dim;

    const size_t multi_conv_stride = (conv_hist_stride > 0) ? conv_hist_stride : (C * 3ULL);
    const size_t multi_ssm_stride  = (ssm_hist_stride > 0)  ? ssm_hist_stride  : (static_cast<size_t>(H_V) * DV * DK);

    const int cur_slot = (!MULTI_SLOT && d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
    const bool conv_ring_mode = !MULTI_SLOT && (ring_slots > 1 && conv_hist_stride > 0);
    const bool conv_ring_save = conv_ring_mode && (conv_state_hist == conv_state);
    const bool ssm_ring_mode  = !MULTI_SLOT && (ring_slots > 1 && ssm_hist_stride > 0);
    const bool ssm_ring_save  = ssm_ring_mode && (ssm_state_hist == ssm_state);

    float* conv_cur = conv_ring_mode ? (conv_state + static_cast<size_t>(cur_slot) * conv_hist_stride) : conv_state;
    float* ssm_cur  = ssm_ring_mode  ? (ssm_state  + static_cast<size_t>(cur_slot) * ssm_hist_stride)  : ssm_state;

    // 1. Load SSM state (2 DV rows per half-warp) into registers
    const size_t ssm_off0 = (static_cast<size_t>(h) * DV + r0) * DK + c0;
    const size_t ssm_off1 = (static_cast<size_t>(h) * DV + r1) * DK + c0;
    float4 s0a = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s0b = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s1a = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s1b = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (!MULTI_SLOT) {
        s0a = *reinterpret_cast<const float4*>(ssm_cur + ssm_off0);
        s0b = *reinterpret_cast<const float4*>(ssm_cur + ssm_off0 + 4);
        s1a = *reinterpret_cast<const float4*>(ssm_cur + ssm_off1);
        s1b = *reinterpret_cast<const float4*>(ssm_cur + ssm_off1 + 4);
    }

    // 2. Load Q/K conv weights & state into warps 0..R registers (100% resident across all M steps!)
    const bool is_qk_warp = (warp <= num_householder);
    int qk_c_base = 0;
    float4 qk_w0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 qk_w1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 qk_w2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 qk_w3 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 qk_h0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 qk_h1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 qk_h2 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (is_qk_warp) {
        qk_c_base = (warp == 0)
            ? (h * DK + (lane << 2))
            : (static_cast<int>(q_dim) + (h * num_householder + (warp - 1)) * DK + (lane << 2));
        const float4* wp = reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(qk_c_base) * 4ULL);
        const float4 wa = wp[0], wb = wp[1], wc = wp[2], wd = wp[3];
        qk_w0 = make_float4(wa.x, wb.x, wc.x, wd.x);
        qk_w1 = make_float4(wa.y, wb.y, wc.y, wd.y);
        qk_w2 = make_float4(wa.z, wb.z, wc.z, wd.z);
        qk_w3 = make_float4(wa.w, wb.w, wc.w, wd.w);
        if constexpr (!MULTI_SLOT) {
            const float4* sp = reinterpret_cast<const float4*>(conv_cur + static_cast<size_t>(qk_c_base) * 3ULL);
            const float4 sa = sp[0], sb = sp[1], sc = sp[2];
            qk_h0 = make_float4(sa.x, sa.w, sb.z, sc.y);
            qk_h1 = make_float4(sa.y, sb.x, sb.w, sc.z);
            qk_h2 = make_float4(sa.z, sb.y, sc.x, sc.w);
        }
    }

    // 3. Load V conv weights & state into threads 0..R*DV-1 (1 channel per thread!)
    const int n_v_ch = num_householder * DV;
    const bool is_v_thr = (tid < n_v_ch);
    int v_u = 0, v_d = 0, v_c = 0;
    float vw0 = 0.f, vw1 = 0.f, vw2 = 0.f, vw3 = 0.f;
    float vh0 = 0.f, vh1 = 0.f, vh2 = 0.f;
    if (is_v_thr) {
        v_u = tid / DV;
        v_d = tid - v_u * DV;
        v_c = static_cast<int>(q_dim + k_dim) + (h * num_householder + v_u) * DV + v_d;
        const float4 vw = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(v_c) * 4ULL);
        vw0 = vw.x; vw1 = vw.y; vw2 = vw.z; vw3 = vw.w;
        if constexpr (!MULTI_SLOT) {
            const float* vs = conv_cur + static_cast<size_t>(v_c) * 3ULL;
            vh0 = vs[0]; vh1 = vs[1]; vh2 = vs[2];
        }
    }

    auto flush_state_to = [&](float* c_dst, float* s_dst) {
        if (is_qk_warp) {
            float4* sp = reinterpret_cast<float4*>(c_dst + static_cast<size_t>(qk_c_base) * 3ULL);
            sp[0] = make_float4(qk_h0.x, qk_h1.x, qk_h2.x, qk_h0.y);
            sp[1] = make_float4(qk_h1.y, qk_h2.y, qk_h0.z, qk_h1.z);
            sp[2] = make_float4(qk_h2.z, qk_h0.w, qk_h1.w, qk_h2.w);
        }
        if (is_v_thr) {
            float* vs = c_dst + static_cast<size_t>(v_c) * 3ULL;
            vs[0] = vh0; vs[1] = vh1; vs[2] = vh2;
        }
        *reinterpret_cast<float4*>(s_dst + ssm_off0)     = s0a;
        *reinterpret_cast<float4*>(s_dst + ssm_off0 + 4) = s0b;
        *reinterpret_cast<float4*>(s_dst + ssm_off1)     = s1a;
        *reinterpret_cast<float4*>(s_dst + ssm_off1 + 4) = s1b;
    };

    auto load_state_from = [&](const float* c_src, const float* s_src) {
        s0a = *reinterpret_cast<const float4*>(s_src + ssm_off0);
        s0b = *reinterpret_cast<const float4*>(s_src + ssm_off0 + 4);
        s1a = *reinterpret_cast<const float4*>(s_src + ssm_off1);
        s1b = *reinterpret_cast<const float4*>(s_src + ssm_off1 + 4);
        if (is_qk_warp) {
            const float4* sp = reinterpret_cast<const float4*>(c_src + static_cast<size_t>(qk_c_base) * 3ULL);
            const float4 sa = sp[0], sb = sp[1], sc = sp[2];
            qk_h0 = make_float4(sa.x, sa.w, sb.z, sc.y);
            qk_h1 = make_float4(sa.y, sb.x, sb.w, sc.z);
            qk_h2 = make_float4(sa.z, sb.y, sc.x, sc.w);
        }
        if (is_v_thr) {
            const float* vs = c_src + static_cast<size_t>(v_c) * 3ULL;
            vh0 = vs[0]; vh1 = vs[1]; vh2 = vs[2];
        }
    };

    __shared__ alignas(16) float s_q[DK];
    __shared__ alignas(16) float s_k[MAX_R][DK];
    __shared__ float s_v[MAX_R][DV];
    __shared__ float s_b[MAX_R];
    __shared__ float s_g;
    __shared__ float s_out[DV];
    __shared__ float s_red[2];

    const bool has_z_norm = (z_gate != nullptr);
    const float a_log_h = (tid == 0) ? a_log[h] : 0.0f;
    const float dt_bias_h = (tid == 0 && dt_bias != nullptr) ? dt_bias[h] : 0.0f;

    int prev_slot = -1;

    // Ensure cur_slot loads finish before step m=0 potentially overwrites cur_slot in ring_save mode!
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        int slot_m = -1;
        if constexpr (MULTI_SLOT) {
            slot_m = d_gdp_slot_ids[m];
            if (slot_m != prev_slot) {
                if constexpr (!HAS_BATCH_DELTA) {
                    if (prev_slot >= 0) {
                        flush_state_to(
                            conv_state + static_cast<size_t>(prev_slot) * multi_conv_stride,
                            ssm_state  + static_cast<size_t>(prev_slot) * multi_ssm_stride);
                    }
                }
                prev_slot = slot_m;
                if (slot_m >= 0) {
                    load_state_from(
                        conv_state + static_cast<size_t>(slot_m) * multi_conv_stride,
                        ssm_state  + static_cast<size_t>(slot_m) * multi_ssm_stride);
                }
            }
            if (slot_m < 0) {
                if (m + 1 < M) __syncthreads();
                continue;
            }
        }
        int draft_idx = -1;
        if constexpr (HAS_BATCH_DELTA) {
            draft_idx = batch_delta.d_row_draft_idx[m];
        }
        const bool emit_draft = HAS_BATCH_DELTA && (draft_idx >= 0) && (draft_idx < batch_delta.max_draft_rows);
        const float* qkv_m = qkv_raw + static_cast<size_t>(m) * C;
        const int conv_dst_slot = (cur_slot + m) % ring_slots;
        const int ssm_dst_slot  = (cur_slot + m) % ring_slots;

        // A. Q/K conv1d + SiLU + L2-norm + conv_state snapshot
        if (is_qk_warp) {
            const float4 x = *reinterpret_cast<const float4*>(qkv_m + qk_c_base);
            if constexpr (HAS_BATCH_DELTA) {
                if (emit_draft && batch_delta.qkv_raw != nullptr) {
                    *reinterpret_cast<float4*>(
                        batch_delta.qkv_raw + static_cast<size_t>(draft_idx) * C + qk_c_base) = x;
                }
            }
            const float4 y = make_float4(
                silu_safe(fmaf(qk_w0.x, qk_h0.x, fmaf(qk_w1.x, qk_h1.x, fmaf(qk_w2.x, qk_h2.x, qk_w3.x * x.x)))),
                silu_safe(fmaf(qk_w0.y, qk_h0.y, fmaf(qk_w1.y, qk_h1.y, fmaf(qk_w2.y, qk_h2.y, qk_w3.y * x.y)))),
                silu_safe(fmaf(qk_w0.z, qk_h0.z, fmaf(qk_w1.z, qk_h1.z, fmaf(qk_w2.z, qk_h2.z, qk_w3.z * x.z)))),
                silu_safe(fmaf(qk_w0.w, qk_h0.w, fmaf(qk_w1.w, qk_h1.w, fmaf(qk_w2.w, qk_h2.w, qk_w3.w * x.w)))));
            qk_h0 = qk_h1; qk_h1 = qk_h2; qk_h2 = x;

            float* sh_dst = nullptr;
            if (conv_ring_save) {
                sh_dst = conv_state + static_cast<size_t>(conv_dst_slot) * conv_hist_stride + static_cast<size_t>(qk_c_base) * 3ULL;
            } else if (conv_state_hist && m < M - 1) {
                sh_dst = conv_state_hist + static_cast<size_t>(m) * conv_hist_stride + static_cast<size_t>(qk_c_base) * 3ULL;
            }
            if (sh_dst != nullptr) {
                float4* shp = reinterpret_cast<float4*>(sh_dst);
                shp[0] = make_float4(qk_h0.x, qk_h1.x, qk_h2.x, qk_h0.y);
                shp[1] = make_float4(qk_h1.y, qk_h2.y, qk_h0.z, qk_h1.z);
                shp[2] = make_float4(qk_h2.z, qk_h0.w, qk_h1.w, qk_h2.w);
            }

            float sq = warp_allreduce_sum(fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w))));
            float inv = rsqrtf(sq + 1e-6f);
            if (warp == 0) inv *= INV_SQRT_DK;
            const float4 yn = make_float4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
            float* dst = (warp == 0) ? (s_q + (lane << 2)) : (s_k[warp - 1] + (lane << 2));
            *reinterpret_cast<float4*>(dst) = yn;
            if constexpr (HAS_BATCH_DELTA) {
                if (emit_draft && warp >= 1) {
                    const size_t kn_off = ((static_cast<size_t>(draft_idx) * H_V + h) * num_householder + (warp - 1)) * DK + (lane << 2);
                    *reinterpret_cast<float4*>(batch_delta.kn + kn_off) = yn;
                }
            }
        }

        // B. V conv1d + SiLU + conv_state snapshot
        if (is_v_thr) {
            const float x = qkv_m[v_c];
            if constexpr (HAS_BATCH_DELTA) {
                if (emit_draft && batch_delta.qkv_raw != nullptr) {
                    batch_delta.qkv_raw[static_cast<size_t>(draft_idx) * C + v_c] = x;
                }
            }
            s_v[v_u][v_d] = silu_safe(fmaf(vw0, vh0, fmaf(vw1, vh1, fmaf(vw2, vh2, vw3 * x))));
            vh0 = vh1; vh1 = vh2; vh2 = x;
            float* sh_dst = nullptr;
            if (conv_ring_save) {
                sh_dst = conv_state + static_cast<size_t>(conv_dst_slot) * conv_hist_stride + static_cast<size_t>(v_c) * 3ULL;
            } else if (conv_state_hist && m < M - 1) {
                sh_dst = conv_state_hist + static_cast<size_t>(m) * conv_hist_stride + static_cast<size_t>(v_c) * 3ULL;
            }
            if (sh_dst != nullptr) {
                sh_dst[0] = vh0; sh_dst[1] = vh1; sh_dst[2] = vh2;
            }
        }

        // C. Compute decay g_exp & beta[0..R-1]
        if (tid == 0) {
            const float raw = decay_raw[static_cast<size_t>(m) * H_V + h] + dt_bias_h;
            float g = -__expf(a_log_h) * softplus_safe(raw);
            if (has_lower_bound) g = fmaxf(g, lower_bound);
            if (decay_shift != 0.0f) g = fminf(g + decay_shift, 0.0f);
            g = apply_gdp_cder_f32(g, gdp_cder_ratio);
            const float ge_out = __expf(g);
            s_g = ge_out;
            if constexpr (HAS_BATCH_DELTA) {
                if (emit_draft) {
                    batch_delta.g_exp[static_cast<size_t>(draft_idx) * H_V + h] = ge_out;
                }
            }
        }
        if (tid < num_householder) {
            s_b[tid] = sigmoid_safe(beta_raw[(static_cast<size_t>(m) * H_V + h) * num_householder + tid]);
        }
        __syncthreads();

        // D. Decay & Householder-R recurrence (2 DV rows per half-warp)
        const float ge = s_g;
        s0a.x *= ge; s0a.y *= ge; s0a.z *= ge; s0a.w *= ge;
        s0b.x *= ge; s0b.y *= ge; s0b.z *= ge; s0b.w *= ge;
        s1a.x *= ge; s1a.y *= ge; s1a.z *= ge; s1a.w *= ge;
        s1b.x *= ge; s1b.y *= ge; s1b.z *= ge; s1b.w *= ge;

        for (int u = 0; u < num_householder; ++u) {
            const float4 k0 = *reinterpret_cast<const float4*>(&s_k[u][c0]);
            const float4 k1 = *reinterpret_cast<const float4*>(&s_k[u][c0 + 4]);
            const float bu = s_b[u];
            const float v0 = s_v[u][r0];
            const float v1 = s_v[u][r1];

            float p0 = fmaf(s0a.x, k0.x, fmaf(s0a.y, k0.y, fmaf(s0a.z, k0.z, s0a.w * k0.w)))
                     + fmaf(s0b.x, k1.x, fmaf(s0b.y, k1.y, fmaf(s0b.z, k1.z, s0b.w * k1.w)));
            float p1 = fmaf(s1a.x, k0.x, fmaf(s1a.y, k0.y, fmaf(s1a.z, k0.z, s1a.w * k0.w)))
                     + fmaf(s1b.x, k1.x, fmaf(s1b.y, k1.y, fmaf(s1b.z, k1.z, s1b.w * k1.w)));
            p0 = half_warp_allreduce_sum(p0);
            p1 = half_warp_allreduce_sum(p1);
            const float dv0 = bu * (v0 - p0);
            const float dv1 = bu * (v1 - p1);
            if constexpr (HAS_BATCH_DELTA) {
                if (emit_draft && ln == 0) {
                    float* dv_dst = batch_delta.dv + ((static_cast<size_t>(draft_idx) * H_V + h) * num_householder + u) * DV;
                    dv_dst[r0] = dv0;
                    dv_dst[r1] = dv1;
                }
            }
            s0a.x = fmaf(dv0, k0.x, s0a.x); s0a.y = fmaf(dv0, k0.y, s0a.y);
            s0a.z = fmaf(dv0, k0.z, s0a.z); s0a.w = fmaf(dv0, k0.w, s0a.w);
            s0b.x = fmaf(dv0, k1.x, s0b.x); s0b.y = fmaf(dv0, k1.y, s0b.y);
            s0b.z = fmaf(dv0, k1.z, s0b.z); s0b.w = fmaf(dv0, k1.w, s0b.w);
            s1a.x = fmaf(dv1, k0.x, s1a.x); s1a.y = fmaf(dv1, k0.y, s1a.y);
            s1a.z = fmaf(dv1, k0.z, s1a.z); s1a.w = fmaf(dv1, k0.w, s1a.w);
            s1b.x = fmaf(dv1, k1.x, s1b.x); s1b.y = fmaf(dv1, k1.y, s1b.y);
            s1b.z = fmaf(dv1, k1.z, s1b.z); s1b.w = fmaf(dv1, k1.w, s1b.w);
        }

        const float4 qa = *reinterpret_cast<const float4*>(&s_q[c0]);
        const float4 qb = *reinterpret_cast<const float4*>(&s_q[c0 + 4]);
        float op0 = fmaf(s0a.x, qa.x, fmaf(s0a.y, qa.y, fmaf(s0a.z, qa.z, s0a.w * qa.w)))
                  + fmaf(s0b.x, qb.x, fmaf(s0b.y, qb.y, fmaf(s0b.z, qb.z, s0b.w * qb.w)));
        float op1 = fmaf(s1a.x, qa.x, fmaf(s1a.y, qa.y, fmaf(s1a.z, qa.z, s1a.w * qa.w)))
                  + fmaf(s1b.x, qb.x, fmaf(s1b.y, qb.y, fmaf(s1b.z, qb.z, s1b.w * qb.w)));
        op0 = half_warp_allreduce_sum(op0);
        op1 = half_warp_allreduce_sum(op1);

        const size_t out_base = (static_cast<size_t>(m) * H_V + h) * DV;
        if (has_z_norm) {
            if (ln == 0) {
                s_out[r0] = op0;
                s_out[r1] = op1;
            }
        } else if (ln == 0) {
            out_f32[out_base + r0] = op0;
            out_f32[out_base + r1] = op1;
        }

        // E. Save SSM rollback snapshot (or immediate in-place commit for row_k==0 in Batch-MTP)
        if constexpr (MULTI_SLOT && HAS_BATCH_DELTA) {
            if (draft_idx < 0) {
                flush_state_to(
                    conv_state + static_cast<size_t>(slot_m) * multi_conv_stride,
                    ssm_state  + static_cast<size_t>(slot_m) * multi_ssm_stride);
            }
        }
        if (ssm_ring_save) {
            float* dst_s = ssm_state + static_cast<size_t>(ssm_dst_slot) * ssm_hist_stride;
            *reinterpret_cast<float4*>(dst_s + ssm_off0)     = s0a;
            *reinterpret_cast<float4*>(dst_s + ssm_off0 + 4) = s0b;
            *reinterpret_cast<float4*>(dst_s + ssm_off1)     = s1a;
            *reinterpret_cast<float4*>(dst_s + ssm_off1 + 4) = s1b;
        } else if (ssm_state_hist && m < M - 1) {
            float* dst_s = ssm_state_hist + static_cast<size_t>(m) * ssm_hist_stride;
            *reinterpret_cast<float4*>(dst_s + ssm_off0)     = s0a;
            *reinterpret_cast<float4*>(dst_s + ssm_off0 + 4) = s0b;
            *reinterpret_cast<float4*>(dst_s + ssm_off1)     = s1a;
            *reinterpret_cast<float4*>(dst_s + ssm_off1 + 4) = s1b;
        }

        if (has_z_norm) {
            __syncthreads();
            float zv = 0.0f;
            if (tid < DV) {
                zv = s_out[tid] * silu_safe(z_gate[out_base + tid]);
                const float sq = warp_reduce_sum(zv * zv);
                if (lane == 0) s_red[warp] = sq;
            }
            __syncthreads();
            if (tid < DV) {
                const float inv_n = rsqrtf((s_red[0] + s_red[1]) / static_cast<float>(DV) + norm_eps);
                out_f32[out_base + tid] = zv * inv_n * (o_norm_w ? ld_weight<true>(o_norm_w + static_cast<size_t>(h) * DV + tid) : 1.0f);
            }
        }

        if (m + 1 < M) {
            __syncthreads();
        }
    }

    if constexpr (MULTI_SLOT) {
        if constexpr (!HAS_BATCH_DELTA) {
            if (prev_slot >= 0) {
                flush_state_to(
                    conv_state + static_cast<size_t>(prev_slot) * multi_conv_stride,
                    ssm_state  + static_cast<size_t>(prev_slot) * multi_ssm_stride);
            }
        }
    } else {
        if (!conv_ring_save) {
            if (is_qk_warp) {
                float4* sp = reinterpret_cast<float4*>(conv_cur + static_cast<size_t>(qk_c_base) * 3ULL);
                sp[0] = make_float4(qk_h0.x, qk_h1.x, qk_h2.x, qk_h0.y);
                sp[1] = make_float4(qk_h1.y, qk_h2.y, qk_h0.z, qk_h1.z);
                sp[2] = make_float4(qk_h2.z, qk_h0.w, qk_h1.w, qk_h2.w);
            }
            if (is_v_thr) {
                float* vs = conv_cur + static_cast<size_t>(v_c) * 3ULL;
                vs[0] = vh0; vs[1] = vh1; vs[2] = vh2;
            }
        }
        if (!ssm_ring_save) {
            *reinterpret_cast<float4*>(ssm_cur + ssm_off0)     = s0a;
            *reinterpret_cast<float4*>(ssm_cur + ssm_off0 + 4) = s0b;
            *reinterpret_cast<float4*>(ssm_cur + ssm_off1)     = s1a;
            *reinterpret_cast<float4*>(ssm_cur + ssm_off1 + 4) = s1b;
        }
    }
}

// Batch-MTP delta commit kernel: applies exact FP32 sequential decay + rank-3 Householder updates
// for j in [0..acc_b-1] onto ssm_state_pool[slot_b] and shifts conv_state_pool[slot_b] by qkv_raw.
// Early-exits with 0 B state traffic when d_accept_counts[b] <= 0.
template <bool ALIGNED16>
__global__ __launch_bounds__(256)
void gdp_batch_delta_commit_kernel(
    float* __restrict__ ssm_state_pool,
    float* __restrict__ conv_state_pool,
    BatchGdpDeltaOut delta,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_slot_draft_base,
    const int32_t* __restrict__ d_accept_counts,
    int B, int H_V, int C, int conv_k,
    int ssm_slot_stride_elems, int conv_slot_stride_elems,
    int n_ssm_blocks)
{
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int R = 3;
    constexpr int ROWS_PER_CTA = DV / 4; // 16 DV rows/CTA

    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;
    const int acc_b = d_accept_counts[b];
    const int slot_b = d_slot_ids[b];
    if (acc_b <= 0 || slot_b < 0) return;
    const int draft_base = d_slot_draft_base[b];
    if (draft_base < 0) return;

    const int bx = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;

    if (bx < n_ssm_blocks) {
        const int h = bx >> 2;
        const int s = bx & 3;
        if (h >= H_V) return;
        const int row_local = tid >> 4; // 0..15
        const int ln = tid & 15;        // 0..15
        const int c0 = ln << 3;         // 0, 8, ..., 120
        const int dv_row = s * ROWS_PER_CTA + row_local;

        const size_t ssm_off = static_cast<size_t>(slot_b) * static_cast<size_t>(ssm_slot_stride_elems)
                             + (static_cast<size_t>(h) * DV + dv_row) * DK + c0;
        float* s_ptr = ssm_state_pool + ssm_off;

        if constexpr (ALIGNED16) {
            float4 s0 = *reinterpret_cast<const float4*>(s_ptr);
            float4 s1 = *reinterpret_cast<const float4*>(s_ptr + 4);
            for (int j = 0; j < acc_b; ++j) {
                const int d_idx = draft_base + j;
                if (d_idx >= delta.max_draft_rows) break;
                const float ge = delta.g_exp[static_cast<size_t>(d_idx) * H_V + h];
                s0.x *= ge; s0.y *= ge; s0.z *= ge; s0.w *= ge;
                s1.x *= ge; s1.y *= ge; s1.z *= ge; s1.w *= ge;
                const float* kn_base = delta.kn + (static_cast<size_t>(d_idx) * H_V + h) * (R * DK) + c0;
                const float* dv_base = delta.dv + (static_cast<size_t>(d_idx) * H_V + h) * (R * DV) + dv_row;
#pragma unroll
                for (int u = 0; u < R; ++u) {
                    const float4 k0 = *reinterpret_cast<const float4*>(kn_base + u * DK);
                    const float4 k1 = *reinterpret_cast<const float4*>(kn_base + u * DK + 4);
                    const float dvu = dv_base[u * DV];
                    s0.x = fmaf(dvu, k0.x, s0.x); s0.y = fmaf(dvu, k0.y, s0.y);
                    s0.z = fmaf(dvu, k0.z, s0.z); s0.w = fmaf(dvu, k0.w, s0.w);
                    s1.x = fmaf(dvu, k1.x, s1.x); s1.y = fmaf(dvu, k1.y, s1.y);
                    s1.z = fmaf(dvu, k1.z, s1.z); s1.w = fmaf(dvu, k1.w, s1.w);
                }
            }
            *reinterpret_cast<float4*>(s_ptr)     = s0;
            *reinterpret_cast<float4*>(s_ptr + 4) = s1;
        } else {
            float sv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) sv[i] = s_ptr[i];
            for (int j = 0; j < acc_b; ++j) {
                const int d_idx = draft_base + j;
                if (d_idx >= delta.max_draft_rows) break;
                const float ge = delta.g_exp[static_cast<size_t>(d_idx) * H_V + h];
#pragma unroll
                for (int i = 0; i < 8; ++i) sv[i] *= ge;
                const float* kn_base = delta.kn + (static_cast<size_t>(d_idx) * H_V + h) * (R * DK) + c0;
                const float* dv_base = delta.dv + (static_cast<size_t>(d_idx) * H_V + h) * (R * DV) + dv_row;
#pragma unroll
                for (int u = 0; u < R; ++u) {
                    const float dvu = dv_base[u * DV];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sv[i] = fmaf(dvu, kn_base[u * DK + i], sv[i]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) s_ptr[i] = sv[i];
        }
        return;
    }

    if (conv_state_pool == nullptr || delta.qkv_raw == nullptr || conv_k <= 1) return;
    const int c = (bx - n_ssm_blocks) * 256 + tid;
    if (c >= C) return;
    const int state_len = conv_k - 1;
    float* st = conv_state_pool + static_cast<size_t>(slot_b) * static_cast<size_t>(conv_slot_stride_elems)
              + static_cast<size_t>(c) * static_cast<size_t>(state_len);
    if (state_len == 3) {
        float h0 = st[0], h1 = st[1], h2 = st[2];
        for (int j = 0; j < acc_b; ++j) {
            const int d_idx = draft_base + j;
            if (d_idx >= delta.max_draft_rows) break;
            h0 = h1;
            h1 = h2;
            h2 = delta.qkv_raw[static_cast<size_t>(d_idx) * C + c];
        }
        st[0] = h0; st[1] = h1; st[2] = h2;
    } else {
        for (int j = 0; j < acc_b; ++j) {
            const int d_idx = draft_base + j;
            if (d_idx >= delta.max_draft_rows) break;
            const float x = delta.qkv_raw[static_cast<size_t>(d_idx) * C + c];
            for (int k = 0; k + 1 < state_len; ++k) st[k] = st[k + 1];
            st[state_len - 1] = x;
        }
    }
}

// General fallback GDP recurrence supporting arbitrary DK, DV, num_householder.
// Grid: (H_V), Block: 256 threads.
__global__ __launch_bounds__(256)
void gdp_recurrence_h3_general_kernel(
    const float* __restrict__ qkv_convolved,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    float* __restrict__ state_hist,
    size_t hist_stride,
    const int32_t* __restrict__ d_ring_slot = nullptr,
    int ring_slots = 1)
{
    const int h = blockIdx.x;
    if (h >= H_V) {
        return;
    }
    const int h_qk = (h * H_QK) / H_V;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t q_dim = static_cast<size_t>(H_QK) * static_cast<size_t>(DK);
    const size_t k_dim = static_cast<size_t>(H_QK) * static_cast<size_t>(num_householder) * static_cast<size_t>(DK);
    const size_t v_dim = static_cast<size_t>(H_V) * static_cast<size_t>(num_householder) * static_cast<size_t>(DV);
    const size_t qkv_dim = q_dim + k_dim + v_dim;

    const int cur_slot = (d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
    const bool ring_mode = (ring_slots > 1 && hist_stride > 0);
    const bool ring_save_hist = ring_mode && (state_hist == state_f32);
    const size_t head_elems = static_cast<size_t>(DV) * static_cast<size_t>(DK);
    const size_t head_off = static_cast<size_t>(h) * head_elems;
    float* s_head = (ring_mode ? (state_f32 + static_cast<size_t>(cur_slot) * hist_stride) : state_f32) + head_off;
    const float inv_sqrt_dk = rsqrtf(static_cast<float>(DK));

    __shared__ float s_red[8];
    __shared__ float s_scale;

    for (int m = 0; m < M; ++m) {
        if (ring_save_hist && m > 0) {
            const int prev_slot = (cur_slot + m - 1) % ring_slots;
            const int dst_slot  = (cur_slot + m) % ring_slots;
            const float* prev_head = state_f32 + static_cast<size_t>(prev_slot) * hist_stride + head_off;
            s_head = state_f32 + static_cast<size_t>(dst_slot) * hist_stride + head_off;
            for (size_t idx = tid; idx < head_elems; idx += 256) {
                s_head[idx] = prev_head[idx];
            }
            __syncthreads();
        }
        const float* row = qkv_convolved + static_cast<size_t>(m) * qkv_dim;
        const float g_exp = __expf(g_f32[static_cast<size_t>(m) * H_V + h]);

        for (int u = 0; u < num_householder; ++u) {
            const float* k_ptr = row + q_dim + (static_cast<size_t>(h_qk) * num_householder + u) * static_cast<size_t>(DK);
            const float* v_ptr = row + q_dim + k_dim + (static_cast<size_t>(h) * num_householder + u) * static_cast<size_t>(DV);
            const float beta_u = beta_f32[(static_cast<size_t>(m) * H_V + h) * num_householder + u];

            float k_sq = 0.0f;
            for (int j = tid; j < DK; j += 256) {
                const float kv = k_ptr[j];
                k_sq = fmaf(kv, kv, k_sq);
            }
            k_sq = warp_reduce_sum(k_sq);
            if (lane == 0) {
                s_red[warp] = k_sq;
            }
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    tot += s_red[w];
                }
                s_scale = rsqrtf(tot + 1e-6f);
            }
            __syncthreads();
            const float inv_k = s_scale;

            for (int i = 0; i < DV; ++i) {
                float* s_row = s_head + static_cast<size_t>(i) * static_cast<size_t>(DK);
                float vp = 0.0f;
                for (int j = tid; j < DK; j += 256) {
                    float sv = s_row[j];
                    if (u == 0) {
                        sv *= g_exp;
                        s_row[j] = sv;
                    }
                    vp = fmaf(sv, k_ptr[j] * inv_k, vp);
                }
                vp = warp_reduce_sum(vp);
                if (lane == 0) {
                    s_red[warp] = vp;
                }
                __syncthreads();
                if (tid == 0) {
                    float tot = 0.0f;
                    for (int w = 0; w < 8; ++w) {
                        tot += s_red[w];
                    }
                    s_red[0] = beta_u * (v_ptr[i] - tot);
                }
                __syncthreads();
                const float dv = s_red[0];
                for (int j = tid; j < DK; j += 256) {
                    s_row[j] = fmaf(dv, k_ptr[j] * inv_k, s_row[j]);
                }
                __syncthreads();
            }
        }

        // L2-norm q and project output
        const float* q_ptr = row + static_cast<size_t>(h_qk) * static_cast<size_t>(DK);
        float q_sq = 0.0f;
        for (int j = tid; j < DK; j += 256) {
            const float qv = q_ptr[j];
            q_sq = fmaf(qv, qv, q_sq);
        }
        q_sq = warp_reduce_sum(q_sq);
        if (lane == 0) {
            s_red[warp] = q_sq;
        }
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) {
                tot += s_red[w];
            }
            s_scale = rsqrtf(tot + 1e-6f) * inv_sqrt_dk;
        }
        __syncthreads();
        const float inv_q = s_scale;

        for (int i = 0; i < DV; ++i) {
            const float* s_row = s_head + static_cast<size_t>(i) * static_cast<size_t>(DK);
            float op = 0.0f;
            for (int j = tid; j < DK; j += 256) {
                op = fmaf(s_row[j], q_ptr[j] * inv_q, op);
            }
            op = warp_reduce_sum(op);
            if (lane == 0) {
                s_red[warp] = op;
            }
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    tot += s_red[w];
                }
                out_f32[(static_cast<size_t>(m) * H_V + h) * DV + i] = tot;
            }
            __syncthreads();
        }

        if (!ring_save_hist && state_hist && m < M - 1) {
            float* sh = state_hist + static_cast<size_t>(m) * hist_stride + head_off;
            for (size_t idx = tid; idx < head_elems; idx += 256) {
                sh[idx] = s_head[idx];
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(64)
void gdp_mamba2_gate_and_norm_dv64_kernel(
    float* __restrict__ out,
    const float* __restrict__ z_gate,
    const float* __restrict__ o_norm_w,
    int M, int V_HEADS, float eps)
{
    constexpr int DV = 64;
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= V_HEADS) {
        return;
    }
    const int d = threadIdx.x; // 0..63
    const int warp = d >> 5;
    const int lane = d & 31;

    const size_t off = (static_cast<size_t>(m) * V_HEADS + h) * DV + d;
    const float val = out[off] * silu_safe(z_gate[off]);
    float sq = warp_reduce_sum(val * val);

    __shared__ float s_red[2];
    if (lane == 0) {
        s_red[warp] = sq;
    }
    __syncthreads();
    if (d == 0) {
        s_red[0] = rsqrtf((s_red[0] + s_red[1]) / static_cast<float>(DV) + eps);
    }
    __syncthreads();

    out[off] = val * s_red[0] * (o_norm_w ? ld_weight<true>(o_norm_w + static_cast<size_t>(h) * DV + d) : 1.0f);
}

__global__ __launch_bounds__(256)
void gdp_mamba2_gate_and_norm_general_kernel(
    float* __restrict__ out,
    const float* __restrict__ z_gate,
    const float* __restrict__ o_norm_w,
    int M, int V_HEADS, int DV, float eps)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= V_HEADS) {
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t base = (static_cast<size_t>(m) * V_HEADS + h) * static_cast<size_t>(DV);
    const size_t w_base = static_cast<size_t>(h) * static_cast<size_t>(DV);

    float sq = 0.0f;
    for (int d = tid; d < DV; d += 256) {
        const float val = out[base + d] * silu_safe(z_gate[base + d]);
        out[base + d] = val;
        sq = fmaf(val, val, sq);
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_red[8];
    if (lane == 0) {
        s_red[warp] = sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) {
            tot += s_red[w];
        }
        s_red[0] = rsqrtf(tot / static_cast<float>(DV) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int d = tid; d < DV; d += 256) {
        out[base + d] *= inv * (o_norm_w ? ld_weight<true>(o_norm_w + w_base + d) : 1.0f);
    }
}

__global__ __launch_bounds__(128)
void gdp_state_quant_vaxis_i8_kernel(
    const float* __restrict__ state_f32,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_scale_f32,
    int num_heads_total,
    int DK,
    int DV)
{
    const int h = static_cast<int>(blockIdx.x);
    const int dk = static_cast<int>(blockIdx.y) * blockDim.x + static_cast<int>(threadIdx.x);
    if (h >= num_heads_total || dk >= DK) {
        return;
    }
    const size_t head_off = static_cast<size_t>(h) * static_cast<size_t>(DV) * static_cast<size_t>(DK);
    const float* src_head = state_f32 + head_off;
    int8_t* dst_head = out_q + head_off;

    float amax = 0.0f;
    for (int dv = 0; dv < DV; ++dv) {
        const float v = src_head[static_cast<size_t>(dv) * static_cast<size_t>(DK) + static_cast<size_t>(dk)];
        amax = fmaxf(amax, fabsf(v));
    }
    const float sc_f32 = (amax > 0.0f) ? fmaxf(amax / 127.0f, 1e-30f) : 0.0f;
    out_scale_f32[static_cast<size_t>(h) * static_cast<size_t>(DK) + static_cast<size_t>(dk)] = sc_f32;

    for (int dv = 0; dv < DV; ++dv) {
        const size_t off = static_cast<size_t>(dv) * static_cast<size_t>(DK) + static_cast<size_t>(dk);
        const float q_f = (sc_f32 > 0.0f) ? (src_head[off] / sc_f32) : 0.0f;
        dst_head[off] = nc_round_clamp_i8(q_f);
    }
}

__global__ __launch_bounds__(128)
void gdp_state_dequant_vaxis_i8_kernel(
    const int8_t* __restrict__ q_in,
    const float* __restrict__ scale_f32,
    float* __restrict__ out_state_f32,
    int num_heads_total,
    int DK,
    int DV)
{
    const int h = static_cast<int>(blockIdx.x);
    const int dk = static_cast<int>(blockIdx.y) * blockDim.x + static_cast<int>(threadIdx.x);
    if (h >= num_heads_total || dk >= DK) {
        return;
    }
    const size_t head_off = static_cast<size_t>(h) * static_cast<size_t>(DV) * static_cast<size_t>(DK);
    const int8_t* src_head = q_in + head_off;
    float* dst_head = out_state_f32 + head_off;
    const float sc_f32 = scale_f32[static_cast<size_t>(h) * static_cast<size_t>(DK) + static_cast<size_t>(dk)];

    for (int dv = 0; dv < DV; ++dv) {
        const size_t off = static_cast<size_t>(dv) * static_cast<size_t>(DK) + static_cast<size_t>(dk);
        dst_head[off] = static_cast<float>(src_head[off]) * sc_f32;
    }
}

// ============================================================================
// 4. DSA Sparse MQA + FP8 KV/Indexer Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void dsa_kv_quant_store_fp8_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ kv_cache_bytes,
    int past_len, int M, int max_seq, int D,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const int32_t* __restrict__ d_write_pos = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int pos = (d_write_pos != nullptr)
        ? d_write_pos[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m);
    if (pos < 0 || pos >= max_seq) {
        return;
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5; // 0..7
    const int n_groups = (D + DSA_KV_QUANT_GROUP - 1) / DSA_KV_QUANT_GROUP;
    const size_t row_bytes = dsa_kv_row_bytes(D);

    const float* k_src = k_in + static_cast<size_t>(m) * static_cast<size_t>(D);
    const float* v_src = v_in + static_cast<size_t>(m) * static_cast<size_t>(D);
    uint8_t* row_dst = kv_cache_bytes + static_cast<size_t>(pos) * row_bytes;
    uint8_t* k_dst = row_dst;
    uint8_t* v_dst = row_dst + D;
    uint8_t* sc_dst = row_dst + 2 * static_cast<size_t>(D);

    __shared__ float s_red[8];
    __shared__ float s_scale;

    for (int kv_idx = 0; kv_idx < 2; ++kv_idx) {
        const float* src = (kv_idx == 0) ? k_src : v_src;
        uint8_t* dst = (kv_idx == 0) ? k_dst : v_dst;

        for (int g = 0; g < n_groups; ++g) {
            const int g_start = g * DSA_KV_QUANT_GROUP;
            const int g_end = min(D, g_start + DSA_KV_QUANT_GROUP);

            float amax = 0.0f;
            for (int d = g_start + tid; d < g_end; d += 256) {
                amax = fmaxf(amax, fabsf(src[d]));
            }
            amax = warp_reduce_max(amax);
            if (lane == 0) {
                s_red[warp] = amax;
            }
            __syncthreads();
            if (tid == 0) {
                float mx = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    mx = fmaxf(mx, s_red[w]);
                }
                const float sc = compute_ue8m0_scale_f32(mx);
                s_scale = sc;
                const size_t sc_byte_off = static_cast<size_t>(kv_idx * n_groups + g) * sizeof(float);
                dev_memcpy(sc_dst + sc_byte_off, &sc, sizeof(float));
            }
            __syncthreads();

            const float inv_sc = 1.0f / s_scale;
            for (int d = g_start + tid; d < g_end; d += 256) {
                dst[d] = nemochonk_f32_to_fp8_e4m3fn_rtne(src[d] * inv_sc);
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256)
void dsa_idx_q_prepare_kernel(
    const float* __restrict__ iq_in,
    const float* __restrict__ iw_in,
    float* __restrict__ iq_out,
    float* __restrict__ iw_scaled_out,
    int M, int idx_h, int idx_d, float iw_scale,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t n_w = static_cast<size_t>(M) * static_cast<size_t>(idx_h);
    const size_t n_q = n_w * static_cast<size_t>(idx_d);

    for (size_t i = idx; i < n_w; i += stride) {
        iw_scaled_out[i] = iw_in[i] * iw_scale;
    }
    if (iq_out != nullptr && iq_out != iq_in) {
        for (size_t i = idx; i < n_q; i += stride) {
            iq_out[i] = iq_in[i];
        }
    }
}

__global__ __launch_bounds__(256)
void dsa_idx_k_quant_store_fp8_kernel(
    const float* __restrict__ ik_in,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ k_norm_b,
    float norm_eps,
    uint8_t* __restrict__ idx_k_cache_bytes,
    int past_len, int M, int max_seq, int idx_d,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const int32_t* __restrict__ d_write_pos = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int pos = (d_write_pos != nullptr)
        ? d_write_pos[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m);
    if (pos < 0 || pos >= max_seq) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* src = ik_in + static_cast<size_t>(m) * static_cast<size_t>(idx_d);
    uint8_t* row_dst = idx_k_cache_bytes + static_cast<size_t>(pos) * dsa_idx_k_row_bytes(idx_d);

    __shared__ float s_red[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    __shared__ float s_scale;

    // Pass 1: mean
    float sum = 0.0f;
    for (int d = tid; d < idx_d; d += 256) {
        sum += src[d];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        s_red[warp] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) {
            tot += s_red[w];
        }
        s_mean = tot / static_cast<float>(idx_d);
    }
    __syncthreads();

    // Pass 2: variance
    const float mean = s_mean;
    float var_sum = 0.0f;
    for (int d = tid; d < idx_d; d += 256) {
        const float diff = src[d] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    var_sum = warp_reduce_sum(var_sum);
    if (lane == 0) {
        s_red[warp] = var_sum;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) {
            tot += s_red[w];
        }
        s_inv_std = rsqrtf(tot / static_cast<float>(idx_d) + norm_eps);
    }
    __syncthreads();

    // Pass 3: normalized values + amax
    const float inv_std = s_inv_std;
    float amax = 0.0f;
    for (int d = tid; d < idx_d; d += 256) {
        const float kn = (src[d] - mean) * inv_std * (k_norm_w ? k_norm_w[d] : 1.0f) + (k_norm_b ? k_norm_b[d] : 0.0f);
        amax = fmaxf(amax, fabsf(kn));
    }
    amax = warp_reduce_max(amax);
    if (lane == 0) {
        s_red[warp] = amax;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        for (int w = 0; w < 8; ++w) {
            mx = fmaxf(mx, s_red[w]);
        }
        const float sc = compute_ue8m0_scale_f32(mx);
        s_scale = sc;
        dev_memcpy(row_dst + idx_d, &sc, sizeof(float));
    }
    __syncthreads();

    // Pass 4: quantize & store
    const float inv_sc = 1.0f / s_scale;
    for (int d = tid; d < idx_d; d += 256) {
        const float kn = (src[d] - mean) * inv_std * (k_norm_w ? k_norm_w[d] : 1.0f) + (k_norm_b ? k_norm_b[d] : 0.0f);
        row_dst[d] = nemochonk_f32_to_fp8_e4m3fn_rtne(kn * inv_sc);
    }
}

__device__ __forceinline__ void wht128_warp_inplace(
    float& v0, float& v1, float& v2, float& v3, int lane)
{
    // Stage 0 (stride 1) & Stage 1 (stride 2) within lane
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    v0 = a0 + a2;
    v2 = a0 - a2;
    v1 = a1 + a3;
    v3 = a1 - a3;

    // Stages 2..6 (strides 4, 8, 16, 32, 64) across 32 warp lanes
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sign = ((lane & mask) == 0) ? 1.0f : -1.0f;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        v0 = p0 + sign * v0;
        v1 = p1 + sign * v1;
        v2 = p2 + sign * v2;
        v3 = p3 + sign * v3;
    }
    constexpr float kInvSqrt128 = 0.08838834764831844f; // 1 / sqrt(128)
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

template <bool WRITE_PRENORM = false>
__global__ __launch_bounds__(256)
void dsa_idx_q_prepare_wht128_kernel(
    const float* __restrict__ iq_in,
    const float* __restrict__ iw_in,
    float* __restrict__ iq_out,
    float* __restrict__ iw_scaled_out,
    half* __restrict__ iq_q16_out,
    float* __restrict__ iw_prenorm_out,
    int M, int idx_h, float iw_scale,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vec_id = static_cast<int>(blockIdx.x) * 8 + warp;
    const int total_vecs = M * idx_h;
    if (vec_id >= total_vecs) return;

    const float w_sc = iw_in[vec_id] * iw_scale;
    if (lane == 0) {
        iw_scaled_out[vec_id] = w_sc;
    }
    const size_t base = static_cast<size_t>(vec_id) * 128ULL + static_cast<size_t>(lane * 4);
    float v0 = iq_in[base + 0];
    float v1 = iq_in[base + 1];
    float v2 = iq_in[base + 2];
    float v3 = iq_in[base + 3];
    wht128_warp_inplace(v0, v1, v2, v3, lane);
    if (iq_out != nullptr) {
        iq_out[base + 0] = v0;
        iq_out[base + 1] = v1;
        iq_out[base + 2] = v2;
        iq_out[base + 3] = v3;
    }
    if constexpr (WRITE_PRENORM) {
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        }
        const float q_sc = (am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
        const float inv_q = 1.0f / q_sc;
        const half2 h0 = __floats2half2_rn(v0 * inv_q, v1 * inv_q);
        const half2 h1 = __floats2half2_rn(v2 * inv_q, v3 * inv_q);
        uint2 u2;
        u2.x = *reinterpret_cast<const uint32_t*>(&h0);
        u2.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(iq_q16_out + base) = u2;
        if (lane == 0) {
            iw_prenorm_out[vec_id] = w_sc * q_sc;
        }
    }
}

__global__ __launch_bounds__(256)
void dsa_idx_k_quant_store_i4_d128_kernel(
    const float* __restrict__ ik_in,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ k_norm_b,
    float norm_eps,
    uint8_t* __restrict__ idx_k_cache_bytes,
    int past_len, int M, int max_seq,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const int32_t* __restrict__ d_write_pos = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 128;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.x) * 8 + warp;
    if (m >= M) return;

    const int pos = (d_write_pos != nullptr)
        ? d_write_pos[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m);
    if (pos < 0 || pos >= max_seq) return;

    const int d0 = lane * 4;
    const float* src = ik_in + static_cast<size_t>(m) * D + d0;
    float v0 = src[0];
    float v1 = src[1];
    float v2 = src[2];
    float v3 = src[3];

    // LayerNorm mean & variance in-warp (zero shared memory, zero __syncthreads)
    float mean = warp_reduce_sum(v0 + v1 + v2 + v3) * (1.0f / static_cast<float>(D));
    mean = __shfl_sync(0xFFFFFFFFu, mean, 0);

    const float c0 = v0 - mean;
    const float c1 = v1 - mean;
    const float c2 = v2 - mean;
    const float c3 = v3 - mean;
    float var = warp_reduce_sum(fmaf(c0, c0, fmaf(c1, c1, fmaf(c2, c2, c3 * c3)))) * (1.0f / static_cast<float>(D));
    var = __shfl_sync(0xFFFFFFFFu, var, 0);
    const float inv_std = rsqrtf(var + norm_eps);

    v0 = c0 * inv_std * (k_norm_w ? k_norm_w[d0 + 0] : 1.0f) + (k_norm_b ? k_norm_b[d0 + 0] : 0.0f);
    v1 = c1 * inv_std * (k_norm_w ? k_norm_w[d0 + 1] : 1.0f) + (k_norm_b ? k_norm_b[d0 + 1] : 0.0f);
    v2 = c2 * inv_std * (k_norm_w ? k_norm_w[d0 + 2] : 1.0f) + (k_norm_b ? k_norm_b[d0 + 2] : 0.0f);
    v3 = c3 * inv_std * (k_norm_w ? k_norm_w[d0 + 3] : 1.0f) + (k_norm_b ? k_norm_b[d0 + 3] : 0.0f);

    // Orthogonal WHT-128 flattens outliers; group-32 symmetric INT4 [-7, 7] (72 B/row, 8B-aligned)
    // halves quantization MSE vs per-row scaling (+3 dB SQNR) for >99% top-2048 recall!
    wht128_warp_inplace(v0, v1, v2, v3, lane);

    // 4 groups of 32 elements = 4 sub-warps of 8 lanes (XOR masks 4, 2, 1 stay inside each group!)
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    // 16-level symmetric mid-riser INT4 ({-7.5, -6.5, ..., +7.5}, uses ALL 16 nibble codes 0..15):
    // 15% lower MSE than 15-level [-7..7] for zero extra bytes (72 B/row, 8B-aligned)!
    const float raw_sc = (amax > 0.0f) ? (amax * (1.0f / 7.5f)) : 0.0f;
    const uint16_t h_sc = nc_f32_to_fp16_bits(raw_sc);
    const float sc_f = nc_fp16_bits_to_f32(h_sc);
    const float inv_sc = (amax > 0.0f && sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;

    auto q_nibble = [&](float x) -> uint32_t {
        int u = static_cast<int>(floorf(x * inv_sc + 8.0f));
        u = max(0, min(15, u));
        return static_cast<uint32_t>(u);
    };
    const uint16_t packed = static_cast<uint16_t>(
        q_nibble(v0) | (q_nibble(v1) << 4) | (q_nibble(v2) << 8) | (q_nibble(v3) << 12));

    uint8_t* row_dst = idx_k_cache_bytes + static_cast<size_t>(pos) * dsa_idx_k_row_bytes_i4(D);
    dev_memcpy(row_dst + lane * 2, &packed, sizeof(uint16_t));
    if ((lane & 7) == 0) {
        const int g = lane >> 3;
        dev_memcpy(row_dst + 64 + g * 2, &h_sc, sizeof(uint16_t));
    }
}

__global__ __launch_bounds__(256)
void dsa_idx_dense_counts_kernel(
    int32_t* __restrict__ topk_counts,
    int past_len, int M,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M) {
        const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
        topk_counts[m] = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);
    }
}

__global__ __launch_bounds__(256)
void dsa_append_batch_suffix_topk_kernel(
    int32_t* __restrict__ d_topk_idx,
    int32_t* __restrict__ d_topk_counts,
    const int32_t* __restrict__ d_prefix_lens,
    const int32_t* __restrict__ d_suffix_lens,
    int B, int topk_cap, int max_suffix_append)
{
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;

    const int P = max(0, d_prefix_lens[b]);
    const int S = max(0, d_suffix_lens[b]);
    const int prev_cnt = (P == 0) ? 0 : max(0, min(d_topk_counts[b], P));
    const int eff_max_app = max(0, min(max_suffix_append, topk_cap));
    const int app = min(S, eff_max_app);
    const int keep = min(prev_cnt, topk_cap - app);

    int32_t* row = d_topk_idx + static_cast<size_t>(b) * static_cast<size_t>(topk_cap);
    const int base_logical = P + (S - app);
    for (int j = threadIdx.x; j < app; j += blockDim.x) {
        row[keep + j] = base_logical + j;
    }
    if (threadIdx.x == 0) {
        d_topk_counts[b] = keep + app;
    }
}

// ============================================================================
// Portable Per-Device Scratch Pool for DSA Split-KV MQA & Multi-CTA Top-K
// (Allocated lazily outside graph capture; zero overhead on steady-state calls)
// ============================================================================

static constexpr int DSA_FAST_MAX_M       = 64;
static constexpr int DSA_FAST_MAX_SPLITS  = 64;
static constexpr int DSA_FAST_MAX_HEADS   = 32;
static constexpr int DSA_IDX_HIST_BINS    = 2048;  // 11-bit MSB radix pass
static constexpr int DSA_IDX_MAX_CANDS    = 16384; // per-token candidate cap (64*16384*8 B = 8 MiB, total < 12 MiB!)

struct DsaIdxCutMetaDev {
    uint32_t cut_bin;
    int32_t  gt_count;
    int32_t  tie_count;
    int32_t  rem_k;
    int32_t  out_gt_cursor;
    int32_t  cand_cursor;
    int32_t  skip;
    int32_t  pad;
};

struct DsaFastScratch {
    void*            base       = nullptr;
    float*           split_m    = nullptr; // [DSA_FAST_MAX_SPLITS * DSA_FAST_MAX_HEADS] (covers M*S <= 64)
    float*           split_l    = nullptr; // [DSA_FAST_MAX_SPLITS * DSA_FAST_MAX_HEADS]
    float*           split_o    = nullptr; // [DSA_FAST_MAX_SPLITS * DSA_FAST_MAX_HEADS * 256]
    uint32_t*        idx_hist   = nullptr; // [DSA_FAST_MAX_M * DSA_IDX_HIST_BINS]
    DsaIdxCutMetaDev* idx_meta  = nullptr; // [DSA_FAST_MAX_M]
    uint32_t*        cand_keys  = nullptr; // [DSA_FAST_MAX_M * DSA_IDX_MAX_CANDS]
    int32_t*         cand_idx   = nullptr; // [DSA_FAST_MAX_M * DSA_IDX_MAX_CANDS]
    uint32_t*        stream_run_keys[2] = {nullptr, nullptr}; // [DSA_FAST_MAX_M * DSA_STREAM_MAX_K_PUBLIC]
    int32_t*         stream_run_idx[2]  = {nullptr, nullptr}; // [DSA_FAST_MAX_M * DSA_STREAM_MAX_K_PUBLIC]
    int32_t*         stream_run_cnt[2]  = {nullptr, nullptr}; // [DSA_FAST_MAX_M]
};

inline bool dsa_stream_is_capturing(cudaStream_t stream) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    return (hipStreamIsCapturing(stream, &st) == hipSuccess) && (st != hipStreamCaptureStatusNone);
#else
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(stream, &st) == cudaSuccess) && (st != cudaStreamCaptureStatusNone);
#endif
}

struct DsaPrenormQCache {
    int          dev        = -1;
    cudaStream_t stream     = nullptr;
    half*        q16        = nullptr; // [cap_vecs, 128] FP16 pre-normalized queries
    float*       iw_prenorm = nullptr; // [cap_vecs] iw_scaled * q_sc
    size_t       cap_vecs   = 0;
    const float* iq_base    = nullptr;
    const float* iw_base    = nullptr;
    int          total_vecs = 0;
    bool         valid      = false;
};

static std::mutex g_dsa_prenorm_mtx;
static DsaPrenormQCache g_dsa_prenorm_slots[16]{};

inline DsaPrenormQCache* ensure_dsa_prenorm_q_slot(cudaStream_t stream, size_t need_vecs) noexcept {
    int dev = 0;
    if (need_vecs == 0 || cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void)cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_dsa_prenorm_mtx);
    int idx = -1;
    int free_idx = -1;
    int stale_idx = -1;
    for (int i = 0; i < 16; ++i) {
        if (g_dsa_prenorm_slots[i].dev == dev && g_dsa_prenorm_slots[i].stream == stream) {
            idx = i;
            break;
        }
        if (free_idx < 0 && g_dsa_prenorm_slots[i].dev < 0) free_idx = i;
        if (stale_idx < 0 && !g_dsa_prenorm_slots[i].valid) stale_idx = i;
    }
    if (idx < 0) idx = (free_idx >= 0) ? free_idx : stale_idx;
    if (idx < 0) return nullptr;

    DsaPrenormQCache& slot = g_dsa_prenorm_slots[idx];
    if (slot.dev != dev || slot.stream != stream) {
        if (slot.dev == dev && slot.q16 != nullptr && slot.cap_vecs >= need_vecs) {
            slot.stream = stream;
            slot.valid = false;
        } else {
            if (dsa_stream_is_capturing(stream)) return nullptr;
            if (slot.dev >= 0 && slot.dev != dev) {
                return nullptr;
            }
            slot.dev = dev;
            slot.stream = stream;
            slot.valid = false;
        }
    }
    if (slot.q16 != nullptr && slot.iw_prenorm != nullptr && slot.cap_vecs >= need_vecs) {
        return &slot;
    }
    if (dsa_stream_is_capturing(stream)) {
        slot.valid = false;
        return nullptr;
    }
    const size_t alloc_vecs = std::max<size_t>(need_vecs, std::max<size_t>(2048ULL, slot.cap_vecs * 2ULL));
    half* next_q16 = nullptr;
    float* next_iw = nullptr;
    if (cudaMalloc(&next_q16, alloc_vecs * 128ULL * sizeof(half)) != cudaSuccess || next_q16 == nullptr) {
        (void)cudaGetLastError();
        slot.valid = false;
        return nullptr;
    }
    if (cudaMalloc(&next_iw, alloc_vecs * sizeof(float)) != cudaSuccess || next_iw == nullptr) {
        (void)cudaGetLastError();
        (void)cudaFree(next_q16);
        slot.valid = false;
        return nullptr;
    }
    if (slot.q16 != nullptr) (void)cudaFree(slot.q16);
    if (slot.iw_prenorm != nullptr) (void)cudaFree(slot.iw_prenorm);
    slot.q16 = next_q16;
    slot.iw_prenorm = next_iw;
    slot.cap_vecs = alloc_vecs;
    slot.valid = false;
    return &slot;
}

inline void invalidate_dsa_prenorm_q_slot(cudaStream_t stream) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void)cudaGetLastError();
        return;
    }
    std::lock_guard<std::mutex> lk(g_dsa_prenorm_mtx);
    for (int i = 0; i < 16; ++i) {
        if (g_dsa_prenorm_slots[i].dev == dev && g_dsa_prenorm_slots[i].stream == stream) {
            g_dsa_prenorm_slots[i].valid = false;
            return;
        }
    }
}

inline bool lookup_dsa_prenorm_q(
    const float* iq,
    const float* iw_scaled,
    int M,
    int idx_h,
    int idx_d,
    cudaStream_t stream,
    const half** q16_out,
    const float** iw_prenorm_out) noexcept
{
    if (idx_h != 4 || idx_d != 128 || M <= 0 || iq == nullptr || iw_scaled == nullptr) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void)cudaGetLastError();
        return false;
    }
    std::lock_guard<std::mutex> lk(g_dsa_prenorm_mtx);
    for (int i = 0; i < 16; ++i) {
        const DsaPrenormQCache& s = g_dsa_prenorm_slots[i];
        if (!s.valid || s.dev != dev || s.stream != stream || s.q16 == nullptr || s.iw_prenorm == nullptr) {
            continue;
        }
        const uintptr_t q_ptr  = reinterpret_cast<uintptr_t>(iq);
        const uintptr_t q_base = reinterpret_cast<uintptr_t>(s.iq_base);
        const uintptr_t w_ptr  = reinterpret_cast<uintptr_t>(iw_scaled);
        const uintptr_t w_base = reinterpret_cast<uintptr_t>(s.iw_base);
        constexpr size_t kQRowBytes = 4ULL * 128ULL * sizeof(float);
        constexpr size_t kWRowBytes = 4ULL * sizeof(float);
        if (q_ptr >= q_base && w_ptr >= w_base) {
            const size_t q_diff = static_cast<size_t>(q_ptr - q_base);
            const size_t w_diff = static_cast<size_t>(w_ptr - w_base);
            if ((q_diff % kQRowBytes) == 0 && (w_diff % kWRowBytes) == 0) {
                const size_t m_off = q_diff / kQRowBytes;
                if (m_off == (w_diff / kWRowBytes) &&
                    (m_off + static_cast<size_t>(M)) * 4ULL <= static_cast<size_t>(s.total_vecs)) {
                    const size_t vec_off = m_off * 4ULL;
                    *q16_out = s.q16 + vec_off * 128ULL;
                    *iw_prenorm_out = s.iw_prenorm + vec_off;
                    return true;
                }
            }
        }
    }
    return false;
}

DsaFastScratch* get_dsa_fast_scratch(cudaStream_t stream) noexcept {
    static std::mutex g_mtx;
    static DsaFastScratch g_dev[16]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void)cudaGetLastError();
        return nullptr;
    }
    DsaFastScratch& sc = g_dev[dev];
    if (sc.base != nullptr) {
        return &sc;
    }
    if (dsa_stream_is_capturing(stream)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_mtx);
    if (sc.base != nullptr) {
        return &sc;
    }
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t split_slots = size_t(DSA_FAST_MAX_SPLITS) * size_t(DSA_FAST_MAX_HEADS);
    const size_t sz_sm   = align256(split_slots * sizeof(float));
    const size_t sz_sl   = align256(split_slots * sizeof(float));
    const size_t sz_so   = align256(split_slots * 256ULL * sizeof(float));
    const size_t sz_hist = align256(size_t(DSA_FAST_MAX_M) * size_t(DSA_IDX_HIST_BINS) * sizeof(uint32_t));
    const size_t sz_meta = align256(size_t(DSA_FAST_MAX_M) * sizeof(DsaIdxCutMetaDev));
    const size_t sz_ck   = align256(size_t(DSA_FAST_MAX_M) * size_t(DSA_IDX_MAX_CANDS) * sizeof(uint32_t));
    const size_t sz_ci   = align256(size_t(DSA_FAST_MAX_M) * size_t(DSA_IDX_MAX_CANDS) * sizeof(int32_t));
    const size_t sz_srk  = align256(size_t(DSA_FAST_MAX_M) * size_t(DSA_STREAM_MAX_K_PUBLIC) * sizeof(uint32_t));
    const size_t sz_sri  = align256(size_t(DSA_FAST_MAX_M) * size_t(DSA_STREAM_MAX_K_PUBLIC) * sizeof(int32_t));
    const size_t sz_src  = align256(size_t(DSA_FAST_MAX_M) * sizeof(int32_t));
    const size_t total   = sz_sm + sz_sl + sz_so + sz_hist + sz_meta + sz_ck + sz_ci +
                           2ULL * (sz_srk + sz_sri + sz_src);

    void* ptr = nullptr;
    if (cudaMalloc(&ptr, total) != cudaSuccess || ptr == nullptr) {
        (void)cudaGetLastError();
        return nullptr;
    }
    uint8_t* p = static_cast<uint8_t*>(ptr);
    sc.split_m            = reinterpret_cast<float*>(p);            p += sz_sm;
    sc.split_l            = reinterpret_cast<float*>(p);            p += sz_sl;
    sc.split_o            = reinterpret_cast<float*>(p);            p += sz_so;
    sc.idx_hist           = reinterpret_cast<uint32_t*>(p);         p += sz_hist;
    sc.idx_meta           = reinterpret_cast<DsaIdxCutMetaDev*>(p); p += sz_meta;
    sc.cand_keys          = reinterpret_cast<uint32_t*>(p);         p += sz_ck;
    sc.cand_idx           = reinterpret_cast<int32_t*>(p);          p += sz_ci;
    sc.stream_run_keys[0] = reinterpret_cast<uint32_t*>(p);         p += sz_srk;
    sc.stream_run_keys[1] = reinterpret_cast<uint32_t*>(p);         p += sz_srk;
    sc.stream_run_idx[0]  = reinterpret_cast<int32_t*>(p);          p += sz_sri;
    sc.stream_run_idx[1]  = reinterpret_cast<int32_t*>(p);          p += sz_sri;
    sc.stream_run_cnt[0]  = reinterpret_cast<int32_t*>(p);          p += sz_src;
    sc.stream_run_cnt[1]  = reinterpret_cast<int32_t*>(p);
    // Zero idx_hist once at allocation (Kernel 2 re-zeros each used row right after reading it).
    (void)cudaMemset(sc.idx_hist, 0, sz_hist);
    sc.base = ptr;
    return &sc;
}

// Fast specialized indexer scoring for idx_h == 4, idx_d == 128, M <= 4:
// Uses 256-entry LDS FP8 LUT (zero bit-twiddling), register-resident Q for M=1,
// and single-read K-reuse across all M tokens for M=2..4!
template <int FIXED_M>
__global__ __launch_bounds__(256)
void dsa_idx_score_h4_d128_mt_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    float* __restrict__ scores,
    int past_len, int M, int topk, size_t score_stride,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 128;
    constexpr int H = 4;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;

    __shared__ float s_fp8_lut[256];
    __shared__ alignas(16) float s_q[FIXED_M][H][D];
    __shared__ float s_w[FIXED_M][H];

    s_fp8_lut[tid] = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>(tid));
    const int tot_q = FIXED_M * H * D;
    for (int i = tid; i < tot_q; i += 256) {
        const int m = i / (H * D);
        const int rem = i - m * (H * D);
        const int h = rem / D;
        const int d = rem - h * D;
        s_q[m][h][d] = iq[i];
    }
    if (tid < FIXED_M * H) {
        const int m = tid / H;
        const int h = tid - m * H;
        s_w[m][h] = iw_scaled[tid];
    }
    __syncthreads();

    const int max_seq = uniform_prefix_len ? (eff_past + 1) : (eff_past + M);
    const size_t row_bytes = dsa_idx_k_row_bytes(D);
    const int step = gridDim.x * 8;

    if constexpr (FIXED_M == 1) {
        if (eff_past + 1 <= topk) return;
        const float4 q0 = *reinterpret_cast<const float4*>(&s_q[0][0][d0]);
        const float4 q1 = *reinterpret_cast<const float4*>(&s_q[0][1][d0]);
        const float4 q2 = *reinterpret_cast<const float4*>(&s_q[0][2][d0]);
        const float4 q3 = *reinterpret_cast<const float4*>(&s_q[0][3][d0]);
        const float w0 = s_w[0][0], w1 = s_w[0][1], w2 = s_w[0][2], w3 = s_w[0][3];
        float* dst = scores;

        for (int j = blockIdx.x * 8 + warp; j < max_seq; j += step) {
            const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
            uint32_t packed;
            dev_memcpy(&packed, k_row + d0, sizeof(uint32_t));
            const float k0 = s_fp8_lut[packed & 0xFFu];
            const float k1 = s_fp8_lut[(packed >> 8) & 0xFFu];
            const float k2 = s_fp8_lut[(packed >> 16) & 0xFFu];
            const float k3 = s_fp8_lut[(packed >> 24) & 0xFFu];
            float k_scale;
            dev_memcpy(&k_scale, k_row + D, sizeof(float));

            float d_0 = warp_reduce_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
            float d_1 = warp_reduce_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
            float d_2 = warp_reduce_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
            float d_3 = warp_reduce_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
            if (lane == 0) {
                float total = fmaf(w0, fmaxf(0.0f, d_0 * k_scale),
                              fmaf(w1, fmaxf(0.0f, d_1 * k_scale),
                              fmaf(w2, fmaxf(0.0f, d_2 * k_scale),
                                   w3 * fmaxf(0.0f, d_3 * k_scale))));
                dst[static_cast<size_t>(j)] = total;
            }
        }
    } else {
        for (int j = blockIdx.x * 8 + warp; j < max_seq; j += step) {
            const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
            uint32_t packed;
            dev_memcpy(&packed, k_row + d0, sizeof(uint32_t));
            const float k0 = s_fp8_lut[packed & 0xFFu];
            const float k1 = s_fp8_lut[(packed >> 8) & 0xFFu];
            const float k2 = s_fp8_lut[(packed >> 16) & 0xFFu];
            const float k3 = s_fp8_lut[(packed >> 24) & 0xFFu];
            float k_scale;
            dev_memcpy(&k_scale, k_row + D, sizeof(float));

#pragma unroll
            for (int m = 0; m < FIXED_M; ++m) {
                const int seq_len = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);
                if (seq_len > topk && j < seq_len) {
                    const float4 q0 = *reinterpret_cast<const float4*>(&s_q[m][0][d0]);
                    const float4 q1 = *reinterpret_cast<const float4*>(&s_q[m][1][d0]);
                    const float4 q2 = *reinterpret_cast<const float4*>(&s_q[m][2][d0]);
                    const float4 q3 = *reinterpret_cast<const float4*>(&s_q[m][3][d0]);
                    float d_0 = warp_reduce_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
                    float d_1 = warp_reduce_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
                    float d_2 = warp_reduce_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
                    float d_3 = warp_reduce_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
                    if (lane == 0) {
                        float total = fmaf(s_w[m][0], fmaxf(0.0f, d_0 * k_scale),
                                      fmaf(s_w[m][1], fmaxf(0.0f, d_1 * k_scale),
                                      fmaf(s_w[m][2], fmaxf(0.0f, d_2 * k_scale),
                                           s_w[m][3] * fmaxf(0.0f, d_3 * k_scale))));
                        scores[static_cast<size_t>(m) * score_stride + static_cast<size_t>(j)] = total;
                    }
                }
            }
        }
    }
}

// Tiled 16x16 FP32 indexer scorer for idx_h == 4, idx_d == 128, M > 4 (128K prefill speedup!):
// Each CTA processes TILE_M=16 query rows x all keys in tiles of TILE_K=16 keys.
// Reads each FP8 idx_k row ONCE per 16 query tokens (16x less global memory traffic: 70.8 -> 4.4 GiB @ 128K!)
// with ZERO warp shuffles and exact FP32 dot products (<1e-5 vs reference).
__global__ __launch_bounds__(256)
void dsa_idx_score_h4_d128_tiled16_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    float* __restrict__ scores,
    int past_len, int M, int topk, size_t score_stride)
{
    constexpr int D = 128;
    constexpr int H = 4;
    constexpr int TM = 16;
    constexpr int TK = 16;

    const int m_base = static_cast<int>(blockIdx.y) * TM;
    const int m_cnt  = min(TM, M - m_base);
    if (m_cnt <= 0) return;

    const int max_seq_tile = past_len + m_base + m_cnt;
    if (max_seq_tile <= topk) return;

    const int tid   = threadIdx.x; // 0..255
    const int m_loc = tid >> 4;    // 0..15
    const int k_loc = tid & 15;    // 0..15

    __shared__ float s_fp8_lut[256];
    __shared__ alignas(16) float s_q[TM][H][D];
    __shared__ float s_w[TM][H];
    __shared__ alignas(16) float s_k[TK][D + 4]; // +4 pad eliminates 32-bank conflicts across k_loc
    __shared__ float s_ks[TK];

    s_fp8_lut[tid] = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>(tid));
    const int tot_q = m_cnt * H * D;
    const float* iq_base = iq + static_cast<size_t>(m_base) * (H * D);
    for (int i = tid; i < tot_q; i += 256) {
        const int ml  = i / (H * D);
        const int rem = i - ml * (H * D);
        const int h   = rem / D;
        const int d   = rem - h * D;
        s_q[ml][h][d] = iq_base[i];
    }
    if (tid < m_cnt * H) {
        const int ml = tid / H;
        const int h  = tid - ml * H;
        s_w[ml][h] = iw_scaled[static_cast<size_t>(m_base + ml) * H + h];
    }
    __syncthreads();

    const size_t row_bytes = dsa_idx_k_row_bytes(D);
    const int step = static_cast<int>(gridDim.x) * TK;
    const int m_global = m_base + m_loc;
    const int my_seq_len = past_len + m_global + 1;
    const bool m_active = (m_loc < m_cnt) && (my_seq_len > topk);

    // Preload my 4 head weights into registers
    const float w0 = m_active ? s_w[m_loc][0] : 0.0f;
    const float w1 = m_active ? s_w[m_loc][1] : 0.0f;
    const float w2 = m_active ? s_w[m_loc][2] : 0.0f;
    const float w3 = m_active ? s_w[m_loc][3] : 0.0f;

    // 256 threads cooperatively load TK=16 keys x 128 bytes = 2048 bytes (8 bytes = 2 u32 per thread)
    const int load_k  = tid >> 4;        // 0..15 key row
    const int load_d8 = (tid & 15) << 3; // 0, 8, ..., 120

    for (int kb = static_cast<int>(blockIdx.x) * TK; kb < max_seq_tile; kb += step) {
        const int j_load = kb + load_k;
        if (j_load < max_seq_tile) {
            const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j_load) * row_bytes;
            uint2 packed;
            dev_memcpy(&packed, k_row + load_d8, sizeof(uint2));
            s_k[load_k][load_d8 + 0] = s_fp8_lut[ packed.x        & 0xFFu];
            s_k[load_k][load_d8 + 1] = s_fp8_lut[(packed.x >>  8) & 0xFFu];
            s_k[load_k][load_d8 + 2] = s_fp8_lut[(packed.x >> 16) & 0xFFu];
            s_k[load_k][load_d8 + 3] = s_fp8_lut[(packed.x >> 24) & 0xFFu];
            s_k[load_k][load_d8 + 4] = s_fp8_lut[ packed.y        & 0xFFu];
            s_k[load_k][load_d8 + 5] = s_fp8_lut[(packed.y >>  8) & 0xFFu];
            s_k[load_k][load_d8 + 6] = s_fp8_lut[(packed.y >> 16) & 0xFFu];
            s_k[load_k][load_d8 + 7] = s_fp8_lut[(packed.y >> 24) & 0xFFu];
            if ((tid & 15) == 0) {
                float ks;
                dev_memcpy(&ks, k_row + D, sizeof(float));
                s_ks[load_k] = ks;
            }
        }
        __syncthreads();

        const int j_out = kb + k_loc;
        if (m_active && j_out < my_seq_len) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const float* k_ptr = &s_k[k_loc][0];
            const float* q0_ptr = &s_q[m_loc][0][0];
            const float* q1_ptr = &s_q[m_loc][1][0];
            const float* q2_ptr = &s_q[m_loc][2][0];
            const float* q3_ptr = &s_q[m_loc][3][0];
#pragma unroll 4
            for (int d = 0; d < D; d += 4) {
                const float4 kv = *reinterpret_cast<const float4*>(k_ptr + d);
                const float4 q0 = *reinterpret_cast<const float4*>(q0_ptr + d);
                const float4 q1 = *reinterpret_cast<const float4*>(q1_ptr + d);
                const float4 q2 = *reinterpret_cast<const float4*>(q2_ptr + d);
                const float4 q3 = *reinterpret_cast<const float4*>(q3_ptr + d);
                d0 = fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, fmaf(q0.w, kv.w, d0))));
                d1 = fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, fmaf(q1.w, kv.w, d1))));
                d2 = fmaf(q2.x, kv.x, fmaf(q2.y, kv.y, fmaf(q2.z, kv.z, fmaf(q2.w, kv.w, d2))));
                d3 = fmaf(q3.x, kv.x, fmaf(q3.y, kv.y, fmaf(q3.z, kv.z, fmaf(q3.w, kv.w, d3))));
            }
            const float ks = s_ks[k_loc];
            const float total =
                fmaf(w0, fmaxf(0.0f, d0 * ks),
                fmaf(w1, fmaxf(0.0f, d1 * ks),
                fmaf(w2, fmaxf(0.0f, d2 * ks),
                     w3 * fmaxf(0.0f, d3 * ks))));
            scores[static_cast<size_t>(m_global) * score_stride + static_cast<size_t>(j_out)] = total;
        }
        __syncthreads();
    }
}

// Fast indexer scoring for idx_h <= 8, idx_d == 128 (uses 256-entry LDS FP8 LUT):
// Grid: (num_k_tiles, M), Block: 256 (8 warps; 1 warp = 1 key j, 32 lanes x 4 bytes).
__global__ __launch_bounds__(256)
void dsa_idx_score_d128_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    float* __restrict__ scores,
    int past_len, int M, int idx_h, int topk, size_t score_stride,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int k_start = 0,
    int k_end_arg = -1,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 128;
    const int m = blockIdx.y;
    if (m >= M) {
        return;
    }
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);
    const int chunk_hi = (k_end_arg >= 0) ? min(k_end_arg, seq_len) : seq_len;
    if (seq_len <= topk || k_start >= chunk_hi) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;

    __shared__ float s_fp8_lut[256];
    __shared__ alignas(16) float s_q[8][D];
    __shared__ float s_w[8];

    s_fp8_lut[tid] = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>(tid));
    const int q_elems = idx_h * D;
    const float* q_src = iq + static_cast<size_t>(m) * static_cast<size_t>(q_elems);
    for (int i = tid; i < q_elems; i += 256) {
        const int h = i / D;
        const int d = i - h * D;
        s_q[h][d] = q_src[i];
    }
    if (tid < idx_h) {
        s_w[tid] = iw_scaled[static_cast<size_t>(m) * static_cast<size_t>(idx_h) + tid];
    }
    __syncthreads();

    float* dst = scores + static_cast<size_t>(m) * score_stride;
    const size_t row_bytes = dsa_idx_k_row_bytes(D);
    const int step = gridDim.x * 8;

    for (int j = k_start + blockIdx.x * 8 + warp; j < chunk_hi; j += step) {
        const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
        uint32_t packed;
        dev_memcpy(&packed, k_row + d0, sizeof(uint32_t));
        const float k0 = s_fp8_lut[packed & 0xFFu];
        const float k1 = s_fp8_lut[(packed >> 8) & 0xFFu];
        const float k2 = s_fp8_lut[(packed >> 16) & 0xFFu];
        const float k3 = s_fp8_lut[(packed >> 24) & 0xFFu];

        float k_scale;
        dev_memcpy(&k_scale, k_row + D, sizeof(float));

        float total = 0.0f;
        for (int h = 0; h < idx_h; ++h) {
            const float4 qh = *reinterpret_cast<const float4*>(&s_q[h][d0]);
            float dot = fmaf(qh.x, k0, fmaf(qh.y, k1, fmaf(qh.z, k2, qh.w * k3)));
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                total = fmaf(s_w[h], fmaxf(0.0f, dot * k_scale), total);
            }
        }
        if (lane == 0) {
            dst[j - k_start] = total;
        }
    }
}

// WHT-128 symmetric INT4 indexer scoring for idx_h == 4, idx_d == 128, M <= 8 (68 B/tok -> ~2x faster @ 256K!):
// Zero LDS LUT bank conflicts; 1 warp = 1 key (32 lanes x uint16_t = 64 B coalesced load + 4 B scale).
template <int FIXED_M>
__global__ __launch_bounds__(256)
void dsa_idx_score_h4_d128_mt_i4_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    float* __restrict__ scores,
    int past_len, int M, int topk, size_t score_stride,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 128;
    constexpr int H = 4;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;

    __shared__ alignas(16) float s_q[FIXED_M][H][D];
    __shared__ float s_w[FIXED_M][H];

    const int tot_q = FIXED_M * H * D;
    for (int i = tid; i < tot_q; i += 256) {
        const int m = i / (H * D);
        const int rem = i - m * (H * D);
        const int h = rem / D;
        const int d = rem - h * D;
        s_q[m][h][d] = iq[i];
    }
    if (tid < FIXED_M * H) {
        const int m = tid / H;
        const int h = tid - m * H;
        s_w[m][h] = iw_scaled[tid];
    }
    __syncthreads();

    const int max_seq = uniform_prefix_len ? (eff_past + 1) : (eff_past + M);
    const size_t row_bytes = dsa_idx_k_row_bytes_i4(D);
    const int step = gridDim.x * 8;

    if constexpr (FIXED_M == 1) {
        if (eff_past + 1 <= topk) return;
        const float4 q0 = *reinterpret_cast<const float4*>(&s_q[0][0][d0]);
        const float4 q1 = *reinterpret_cast<const float4*>(&s_q[0][1][d0]);
        const float4 q2 = *reinterpret_cast<const float4*>(&s_q[0][2][d0]);
        const float4 q3 = *reinterpret_cast<const float4*>(&s_q[0][3][d0]);
        const float w0 = s_w[0][0], w1 = s_w[0][1], w2 = s_w[0][2], w3 = s_w[0][3];
        const int g_off = 64 + (lane >> 3) * 2;
        float* dst = scores;

        for (int j = blockIdx.x * 8 + warp; j < max_seq; j += step) {
            const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
            uint16_t packed, h_sc;
            dev_memcpy(&packed, k_row + lane * 2, sizeof(uint16_t));
            dev_memcpy(&h_sc, k_row + g_off, sizeof(uint16_t));
            const float g_sc = nc_fp16_bits_to_f32(h_sc);
            const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
            const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
            const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
            const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;

            float d_0 = warp_reduce_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
            float d_1 = warp_reduce_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
            float d_2 = warp_reduce_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
            float d_3 = warp_reduce_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
            if (lane == 0) {
                float total = fmaf(w0, fmaxf(0.0f, d_0),
                              fmaf(w1, fmaxf(0.0f, d_1),
                              fmaf(w2, fmaxf(0.0f, d_2),
                                   w3 * fmaxf(0.0f, d_3))));
                dst[static_cast<size_t>(j)] = total;
            }
        }
    } else {
        const int g_off = 64 + (lane >> 3) * 2;
        for (int j = blockIdx.x * 8 + warp; j < max_seq; j += step) {
            const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
            uint16_t packed, h_sc;
            dev_memcpy(&packed, k_row + lane * 2, sizeof(uint16_t));
            dev_memcpy(&h_sc, k_row + g_off, sizeof(uint16_t));
            const float g_sc = nc_fp16_bits_to_f32(h_sc);
            const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
            const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
            const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
            const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;

#pragma unroll
            for (int m = 0; m < FIXED_M; ++m) {
                const int seq_len = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);
                if (seq_len > topk && j < seq_len) {
                    const float4 q0 = *reinterpret_cast<const float4*>(&s_q[m][0][d0]);
                    const float4 q1 = *reinterpret_cast<const float4*>(&s_q[m][1][d0]);
                    const float4 q2 = *reinterpret_cast<const float4*>(&s_q[m][2][d0]);
                    const float4 q3 = *reinterpret_cast<const float4*>(&s_q[m][3][d0]);
                    float d_0 = warp_reduce_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
                    float d_1 = warp_reduce_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
                    float d_2 = warp_reduce_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
                    float d_3 = warp_reduce_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
                    if (lane == 0) {
                        float total = fmaf(s_w[m][0], fmaxf(0.0f, d_0),
                                      fmaf(s_w[m][1], fmaxf(0.0f, d_1),
                                      fmaf(s_w[m][2], fmaxf(0.0f, d_2),
                                           s_w[m][3] * fmaxf(0.0f, d_3))));
                        scores[static_cast<size_t>(m) * score_stride + static_cast<size_t>(j)] = total;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ uint32_t score_to_sortable_u32(float f) {
    return f32_to_sortable_u32(f);
}

__device__ __forceinline__ uint32_t score_to_sortable_u32(uint16_t b) {
    return f32_to_sortable_u32(bitcast_u32_f32(static_cast<uint32_t>(b) << 16));
}

// Multi-row Tensor-Core WHT-128 INT4 indexer scorer for idx_h == 4, idx_d == 128, M > 8.
//   - MAX_MT = 4 (TM = 64 queries/CTA) on HIP (64 KiB dynamic LDS) shares each idx_k row load
//     across 4 m_tiles (64 rows -> 4x less global idx_k traffic!).
//   - MAX_MT = 2 (TM = 32 queries/CTA) on CUDA (32 KiB static LDS, mma.sync.aligned.m16n8k16).
//   - BF16_OUT: stores uint16_t BF16 scores (halves traffic, doubles idx_score_rows_ in 16 MiB).
//   - FUSE_HIST11: accumulates exact top-11-bit hist11 directly in the epilogue (warp-coalesced
//     zero-score bin=1024 fast path -> eliminates separate Pass-0 global scores read!).
// Note: when FUSE_HIST11 is true, `bin` is computed from the exact stored FP32 or BF16 value
//       so hist11, partition11, and finish_cut are 100% bit-exact self-consistent!
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
#define NEFON_HAS_IDX_WMMA_I4 1
#elif !defined(__HIP_PLATFORM_AMD__) && defined(__CUDACC__)
#define NEFON_HAS_IDX_WMMA_I4 1
#else
#define NEFON_HAS_IDX_WMMA_I4 0
#endif

#if NEFON_HAS_IDX_WMMA_I4
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
template <int MAX_MT, bool BF16_OUT, bool FUSE_HIST11, bool PRENORM_Q = false>
__global__ __launch_bounds__(256)
void dsa_idx_score_h4_d128_wmma_i4_tm_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    void* __restrict__ scores_out,
    uint32_t* __restrict__ g_hist,
    int past_len, int M, int topk, size_t score_stride,
    const half* __restrict__ iq_q16 = nullptr,
    int k_start = 0,
    int k_end_arg = -1)
{
    constexpr int D  = 128;
    constexpr int H  = 4;
    constexpr int TM = MAX_MT * 16;
    // Hot-bin block-local LDS histogram for MAX_MT <= 2 (MAX_MT=4 already fills 64 KiB LDS with s_q).
    // Slot 0 stores bin 1024 (+/-0.0f); slots 1..63 store bins [1500..1562] (~[2^-8 .. 2^7.5]).
    constexpr bool     USE_LDS_HIST = FUSE_HIST11 && (MAX_MT <= 2);
    constexpr int      HOT_BINS     = 64;
    constexpr uint32_t HOT_BASE     = 1500u;
    constexpr uint32_t HOT_RANGE    = static_cast<uint32_t>(HOT_BINS - 1);

    const int m_base = static_cast<int>(blockIdx.y) * TM;
    const int m_cnt_all = min(TM, M - m_base);
    if (m_cnt_all <= 0) return;

    const int max_seq_tile_full = past_len + m_base + m_cnt_all;
    const int max_seq_tile = (k_end_arg >= 0) ? min(k_end_arg, max_seq_tile_full) : max_seq_tile_full;
    if (max_seq_tile_full <= topk || k_start >= max_seq_tile) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    // Dynamic LDS:
    //   half s_q[MAX_MT][H][16][D]  (16/32/64 KiB for MAX_MT=1/2/4)
    //   optional uint32_t s_hist[TM][HOT_BINS] when USE_LDS_HIST (4/8 KiB for MAX_MT=1/2)
    extern __shared__ __align__(16) uint8_t smem_raw[];
    half* s_q_base = reinterpret_cast<half*>(smem_raw);
    uint32_t* s_hist = USE_LDS_HIST
        ? reinterpret_cast<uint32_t*>(smem_raw + static_cast<size_t>(MAX_MT * H * 16 * D) * sizeof(half))
        : nullptr;
    auto s_q_ptr = [&](int mt, int h, int ml, int d) -> half* {
        return s_q_base + (((mt * H + h) * 16 + ml) * D + d);
    };

    if constexpr (USE_LDS_HIST) {
        for (int idx = tid; idx < TM * HOT_BINS; idx += 256) {
            s_hist[idx] = 0u;
        }
    }

    float w_my[PRENORM_Q ? 1 : MAX_MT][8][H];
    if constexpr (PRENORM_Q) {
        // Fast path: cooperatively load pre-normalized FP16 queries once per WG (zero max-reduce / div / f2h!).
        // Weights are loaded on demand via __ldg in the epilogue (saves 32/64/128 VGPRs for MT=1/2/4 -> 0/0 spills!).
        const int row_base_t = tid >> 4;      // 0..15 (16 rows per iteration)
        const int col_h8     = (tid & 15) << 3; // 0, 8, ..., 120
#pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            const int mt_base = m_base + mt * 16;
            const int mt_cnt  = max(0, min(16, M - mt_base));
            const int tot_rows = mt_cnt * H;
            const half* iq_q16_mt = iq_q16 + static_cast<size_t>(mt_base) * (H * D);
#pragma unroll
            for (int row = row_base_t; row < 16 * H; row += 16) {
                const int ml = row >> 2;
                const int h  = row & 3;
                const uint4 q16_v = (row < tot_rows)
                    ? __ldg(reinterpret_cast<const uint4*>(iq_q16_mt + static_cast<size_t>(row) * D + col_h8))
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(s_q_ptr(mt, h, ml, col_h8)) = q16_v;
            }
        }
        __syncthreads();
    } else {
#pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            const int mt_base = m_base + mt * 16;
            const int mt_cnt  = max(0, min(16, M - mt_base));
            const int tot_rows = mt_cnt * H;
            const float* iq_mt = iq + static_cast<size_t>(mt_base) * (H * D);

            for (int row = warp; row < tot_rows; row += 8) {
                const int ml = row >> 2;
                const int h  = row & 3;
                const float4 qv = *reinterpret_cast<const float4*>(iq_mt + static_cast<size_t>(row) * D + (lane << 2));
                float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    am = fmaxf(am, __shfl_xor(am, off, 32));
                }
                const float q_sc  = (am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
                const float inv_q = 1.0f / q_sc;
                const half2 h0 = __floats2half2_rn(qv.x * inv_q, qv.y * inv_q);
                const half2 h1 = __floats2half2_rn(qv.z * inv_q, qv.w * inv_q);
                uint2 u2;
                u2.x = *reinterpret_cast<const uint32_t*>(&h0);
                u2.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(s_q_ptr(mt, h, ml, lane << 2)) = u2;
            }
            for (int row = tot_rows + warp; row < 16 * H; row += 8) {
                const int ml = row >> 2;
                const int h  = row & 3;
                *reinterpret_cast<uint2*>(s_q_ptr(mt, h, ml, lane << 2)) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            const int mt_base = m_base + mt * 16;
            const int mt_cnt  = max(0, min(16, M - mt_base));
            const float* iq_mt = iq + static_cast<size_t>(mt_base) * (H * D);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ml = hf::wmma_acc_row(i, hi);
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    if (ml < mt_cnt) {
                        const int row = ml * H + h;
                        const float4 q0 = *reinterpret_cast<const float4*>(iq_mt + static_cast<size_t>(row) * D + (l16 << 3));
                        const float4 q1 = *reinterpret_cast<const float4*>(iq_mt + static_cast<size_t>(row) * D + (l16 << 3) + 4);
                        float am = fmaxf(
                            fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                            fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
                        am = fmaxf(am, __shfl_xor(am, 8, 32));
                        am = fmaxf(am, __shfl_xor(am, 4, 32));
                        am = fmaxf(am, __shfl_xor(am, 2, 32));
                        am = fmaxf(am, __shfl_xor(am, 1, 32));
                        const float q_sc = (am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
                        w_my[mt][i][h] = __ldg(&iw_scaled[static_cast<size_t>(mt_base + ml) * H + h]) * q_sc;
                    } else {
                        w_my[mt][i][h] = 0.0f;
                    }
                }
            }
        }
    }

    const size_t row_bytes = dsa_idx_k_row_bytes_i4(D);
    const int step = static_cast<int>(gridDim.x) * 128;
    const half2 h2_1032 = __float2half2_rn(1032.0f);
    const half2 h2_half = __float2half2_rn(0.5f);

    auto unpack8_h2 = [&](uint32_t u, half2* out4, half2 sc_h2, half2 half_sc_h2) {
        uint32_t b0 = 0x64006400u | ( u        & 0x000Fu) | ((u & 0x00F0u) << 12);
        uint32_t b1 = 0x64006400u | ((u >>  8) & 0x000Fu) | (((u >>  8) & 0x00F0u) << 12);
        uint32_t b2 = 0x64006400u | ((u >> 16) & 0x000Fu) | (((u >> 16) & 0x00F0u) << 12);
        uint32_t b3 = 0x64006400u | ((u >> 24) & 0x000Fu) | (((u >> 24) & 0x00F0u) << 12);
        out4[0] = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&b0), h2_1032), sc_h2, half_sc_h2);
        out4[1] = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&b1), h2_1032), sc_h2, half_sc_h2);
        out4[2] = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&b2), h2_1032), sc_h2, half_sc_h2);
        out4[3] = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&b3), h2_1032), sc_h2, half_sc_h2);
    };

    // Avoid runtime-indexed acc[] / w_my[] allocas in scratch memory: use constant-index unrolled helper.
    // On gfx1100, unrolling ks=0..7 with MAX_MT==4 causes LLVM to hoist loads across 8 iterations;
    // keep ks unroll-1 for MAX_MT>=4 (0/0 spills, 164 VGPRs, 9 waves/SIMD!).
    constexpr int MT_CHUNK = (!PRENORM_Q && MAX_MT >= 4) ? 2 : MAX_MT;

    auto emit_tile = [&](int mt,
                         const hf::wmma_fv8_t& a0,
                         const hf::wmma_fv8_t& a1,
                         const hf::wmma_fv8_t& a2,
                         const hf::wmma_fv8_t& a3,
                         int j, bool j_valid, int max_seq_tile,
                         uint32_t half_mask) {
        const int mt_base = m_base + mt * 16;
        const int mt_cnt  = max(0, min(16, M - mt_base));
        if (mt_cnt <= 0 || past_len + mt_base + mt_cnt <= topk) return;

        if constexpr (FUSE_HIST11) {
#pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                const int ml = hf::wmma_acc_row(i, hi);
                const int m_global = mt_base + ml;
                const int my_seq_len = past_len + m_global + 1;
                const int chunk_hi = min(max_seq_tile, my_seq_len);
                const int local_len = chunk_hi - k_start;
                const bool active = j_valid && (ml < mt_cnt) && (my_seq_len > topk) && (j >= k_start) && (j < chunk_hi);
                const bool want_hist = active && (local_len > topk);
                uint32_t bin = 0xFFFFFFFFu;
                if (active) {
                    float w0, w1, w2, w3;
                    if constexpr (PRENORM_Q) {
                        const float* wp = iw_scaled + static_cast<size_t>(m_global) * H;
                        w0 = __ldg(wp + 0);
                        w1 = __ldg(wp + 1);
                        w2 = __ldg(wp + 2);
                        w3 = __ldg(wp + 3);
                    } else {
                        w0 = w_my[mt][i][0];
                        w1 = w_my[mt][i][1];
                        w2 = w_my[mt][i][2];
                        w3 = w_my[mt][i][3];
                    }
                    const float total =
                        fmaf(w0, fmaxf(0.0f, a0[i]),
                        fmaf(w1, fmaxf(0.0f, a1[i]),
                        fmaf(w2, fmaxf(0.0f, a2[i]),
                             w3 * fmaxf(0.0f, a3[i]))));
                    const size_t sidx = static_cast<size_t>(m_global) * score_stride + static_cast<size_t>(j - k_start);
                    if constexpr (BF16_OUT) {
                        const uint16_t bf = nemochonk_f32_to_bf16_bits(total);
                        reinterpret_cast<uint16_t*>(scores_out)[sidx] = bf;
                        if (want_hist) bin = score_to_sortable_u32(bf) >> 21;
                    } else {
                        reinterpret_cast<float*>(scores_out)[sidx] = total;
                        if (want_hist) bin = score_to_sortable_u32(total) >> 21;
                    }
                }
                if constexpr (USE_LDS_HIST) {
                    const int ml_tot = mt * 16 + ml;
                    const bool is_zero = want_hist && (bin == 1024u);
                    const uint32_t zmask = __ballot_sync(0xFFFFFFFFu, is_zero) & half_mask;
                    if (zmask != 0u && l16 == 0) {
                        atomicAdd(&s_hist[ml_tot * HOT_BINS], static_cast<uint32_t>(__popc(zmask)));
                    }
                    const bool is_hot = want_hist && (bin >= HOT_BASE) && (bin < HOT_BASE + HOT_RANGE);
                    if (is_hot) {
                        atomicAdd(&s_hist[ml_tot * HOT_BINS + 1 + static_cast<int>(bin - HOT_BASE)], 1u);
                    }
                    const bool want_cold = want_hist && !is_zero && !is_hot;
                    uint32_t rem_all = __ballot_sync(0xFFFFFFFFu, want_cold);
                    while (rem_all != 0u) {
                        const uint32_t rem_lo = rem_all & 0x0000FFFFu;
                        const uint32_t rem_hi = rem_all & 0xFFFF0000u;
                        const int lead_lo = rem_lo ? (__ffs(rem_lo) - 1) : 0;
                        const int lead_hi = rem_hi ? (__ffs(rem_hi) - 1) : 16;
                        const int my_lead = (hi == 0) ? lead_lo : lead_hi;
                        const uint32_t my_rem = (hi == 0) ? rem_lo : rem_hi;
                        const uint32_t b = __shfl_sync(0xFFFFFFFFu, bin, my_lead);
                        const uint32_t eq_all = __ballot_sync(0xFFFFFFFFu, want_cold && (bin == b));
                        if (my_rem != 0u && lane == my_lead) {
                            atomicAdd(&g_hist[static_cast<size_t>(m_global) * DSA_IDX_HIST_BINS + b],
                                      static_cast<uint32_t>(__popc(my_rem & eq_all)));
                        }
                        rem_all &= ~((rem_lo ? (rem_lo & eq_all) : 0u) | (rem_hi ? (rem_hi & eq_all) : 0u));
                    }
                } else {
                    // MAX_MT == 4 (64 KiB s_q fills LDS): half-warp coalesce ALL hot bins (0 B extra LDS, up to 16x fewer global atomics!).
                    uint32_t rem_all = __ballot_sync(0xFFFFFFFFu, want_hist);
                    while (rem_all != 0u) {
                        const uint32_t rem_lo = rem_all & 0x0000FFFFu;
                        const uint32_t rem_hi = rem_all & 0xFFFF0000u;
                        const int lead_lo = rem_lo ? (__ffs(rem_lo) - 1) : 0;
                        const int lead_hi = rem_hi ? (__ffs(rem_hi) - 1) : 16;
                        const int my_lead = (hi == 0) ? lead_lo : lead_hi;
                        const uint32_t my_rem = (hi == 0) ? rem_lo : rem_hi;
                        const uint32_t b = __shfl_sync(0xFFFFFFFFu, bin, my_lead);
                        const uint32_t eq_all = __ballot_sync(0xFFFFFFFFu, want_hist && (bin == b));
                        if (my_rem != 0u && lane == my_lead) {
                            atomicAdd(&g_hist[static_cast<size_t>(m_global) * DSA_IDX_HIST_BINS + b],
                                      static_cast<uint32_t>(__popc(my_rem & eq_all)));
                        }
                        rem_all &= ~((rem_lo ? (rem_lo & eq_all) : 0u) | (rem_hi ? (rem_hi & eq_all) : 0u));
                    }
                }
            }
        } else if (j_valid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ml = hf::wmma_acc_row(i, hi);
                if (ml < mt_cnt) {
                    const int m_global = mt_base + ml;
                    const int my_seq_len = past_len + m_global + 1;
                    const int chunk_hi = min(max_seq_tile, my_seq_len);
                    if (my_seq_len > topk && j >= k_start && j < chunk_hi) {
                        float w0, w1, w2, w3;
                        if constexpr (PRENORM_Q) {
                            const float* wp = iw_scaled + static_cast<size_t>(m_global) * H;
                            w0 = __ldg(wp + 0);
                            w1 = __ldg(wp + 1);
                            w2 = __ldg(wp + 2);
                            w3 = __ldg(wp + 3);
                        } else {
                            w0 = w_my[mt][i][0];
                            w1 = w_my[mt][i][1];
                            w2 = w_my[mt][i][2];
                            w3 = w_my[mt][i][3];
                        }
                        const float total =
                            fmaf(w0, fmaxf(0.0f, a0[i]),
                            fmaf(w1, fmaxf(0.0f, a1[i]),
                            fmaf(w2, fmaxf(0.0f, a2[i]),
                                 w3 * fmaxf(0.0f, a3[i]))));
                        const size_t sidx = static_cast<size_t>(m_global) * score_stride + static_cast<size_t>(j - k_start);
                        if constexpr (BF16_OUT) {
                            reinterpret_cast<uint16_t*>(scores_out)[sidx] =
                                nemochonk_f32_to_bf16_bits(total);
                        } else {
                            reinterpret_cast<float*>(scores_out)[sidx] = total;
                        }
                    }
                }
            }
        }
    };

    for (int kb = k_start + static_cast<int>(blockIdx.x) * 128; kb < max_seq_tile; kb += step) {
        const int j = kb + (warp << 4) + l16;
        const bool j_valid = (j < max_seq_tile);
        const uint8_t* k_row = j_valid ? (idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes) : nullptr;

        // Keep only the packed 8-byte scale word (2 VGPRs instead of 8 VGPRs for g_sc_h2+g_hs_h2).
        const uint2 sc_u2 = j_valid ? __ldg(reinterpret_cast<const uint2*>(k_row + 64)) : make_uint2(0u, 0u);
        const uint32_t half_mask = (hi == 0) ? 0x0000FFFFu : 0xFFFF0000u;

        auto do_ks_step = [&](int ks, int mt0,
                              hf::wmma_fv8_t (&acc0)[MT_CHUNK],
                              hf::wmma_fv8_t (&acc1)[MT_CHUNK],
                              hf::wmma_fv8_t (&acc2)[MT_CHUNK],
                              hf::wmma_fv8_t (&acc3)[MT_CHUNK]) {
            const int g = ks >> 1;
            const uint32_t sc_word = (g < 2) ? sc_u2.x : sc_u2.y;
            const uint32_t s16 = (g & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu);
            const uint32_t p32 = s16 | (s16 << 16);
            const half2 sc_h2 = *reinterpret_cast<const half2*>(&p32);
            const half2 hs_h2 = __hmul2(sc_h2, h2_half);
            hf::wmma_hv_t k_hv;
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
            const uint32_t pk = j_valid ? __ldg(reinterpret_cast<const uint32_t*>(k_row + (ks << 3) + (hi << 2))) : 0u;
            half2 tmp4[4];
            unpack8_h2(pk, tmp4, sc_h2, hs_h2);
            k_hv = *reinterpret_cast<const hf::wmma_hv_t*>(tmp4);
#else
            const uint2 pk = j_valid ? __ldg(reinterpret_cast<const uint2*>(k_row + (ks << 3))) : make_uint2(0u, 0u);
            half2 tmp8[8];
            unpack8_h2(pk.x, tmp8, sc_h2, hs_h2);
            unpack8_h2(pk.y, tmp8 + 4, sc_h2, hs_h2);
            k_hv = *reinterpret_cast<const hf::wmma_hv_t*>(tmp8);
#endif
            const int d_off = ks << 4;
#pragma unroll
            for (int t = 0; t < MT_CHUNK; ++t) {
                const int mt = mt0 + t;
                acc0[t] = hf::wmma_f16_f32_16x16x16(hf::ld_wmma_hv(s_q_ptr(mt, 0, l16, d_off), hi), k_hv, acc0[t]);
                acc1[t] = hf::wmma_f16_f32_16x16x16(hf::ld_wmma_hv(s_q_ptr(mt, 1, l16, d_off), hi), k_hv, acc1[t]);
                acc2[t] = hf::wmma_f16_f32_16x16x16(hf::ld_wmma_hv(s_q_ptr(mt, 2, l16, d_off), hi), k_hv, acc2[t]);
                acc3[t] = hf::wmma_f16_f32_16x16x16(hf::ld_wmma_hv(s_q_ptr(mt, 3, l16, d_off), hi), k_hv, acc3[t]);
            }
        };

#pragma unroll
        for (int mt0 = 0; mt0 < MAX_MT; mt0 += MT_CHUNK) {
            const int mt0_base = m_base + mt0 * 16;
            if (mt0_base >= M) break;

            hf::wmma_fv8_t acc0[MT_CHUNK];
            hf::wmma_fv8_t acc1[MT_CHUNK];
            hf::wmma_fv8_t acc2[MT_CHUNK];
            hf::wmma_fv8_t acc3[MT_CHUNK];
#pragma unroll
            for (int t = 0; t < MT_CHUNK; ++t) {
                acc0[t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                acc1[t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                acc2[t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                acc3[t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            }

            // Hoisted ks-outer, mt-inner loop: unpack each 16-key INT4 tile ONCE and reuse across all MT_CHUNK tiles!
            if constexpr (MAX_MT >= 4) {
#pragma unroll 1
                for (int ks = 0; ks < 8; ++ks) {
                    do_ks_step(ks, mt0, acc0, acc1, acc2, acc3);
                }
#pragma unroll 1
                for (int t = 0; t < MT_CHUNK; ++t) {
                    hf::wmma_fv8_t a0, a1, a2, a3;
                    if (t == 0)      { a0 = acc0[0]; a1 = acc1[0]; a2 = acc2[0]; a3 = acc3[0]; }
                    else if (t == 1) { a0 = acc0[1]; a1 = acc1[1]; a2 = acc2[1]; a3 = acc3[1]; }
                    else if (MT_CHUNK >= 3 && t == 2) { a0 = acc0[2]; a1 = acc1[2]; a2 = acc2[2]; a3 = acc3[2]; }
                    else             { a0 = acc0[MT_CHUNK - 1]; a1 = acc1[MT_CHUNK - 1]; a2 = acc2[MT_CHUNK - 1]; a3 = acc3[MT_CHUNK - 1]; }
                    emit_tile(mt0 + t, a0, a1, a2, a3, j, j_valid, max_seq_tile, half_mask);
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    do_ks_step(ks, mt0, acc0, acc1, acc2, acc3);
                }
                emit_tile(mt0 + 0, acc0[0], acc1[0], acc2[0], acc3[0], j, j_valid, max_seq_tile, half_mask);
                if constexpr (MT_CHUNK >= 2) {
                    emit_tile(mt0 + 1, acc0[1], acc1[1], acc2[1], acc3[1], j, j_valid, max_seq_tile, half_mask);
                }
            }
        }
    }

    if constexpr (USE_LDS_HIST) {
        __syncthreads();
        for (int idx = tid; idx < TM * HOT_BINS; idx += 256) {
            const uint32_t c = s_hist[idx];
            if (c != 0u) {
                const int ml_tot   = idx / HOT_BINS;
                const int slot     = idx - ml_tot * HOT_BINS;
                const int m_global = m_base + ml_tot;
                if (m_global < M) {
                    const uint32_t b = (slot == 0) ? 1024u : (HOT_BASE + static_cast<uint32_t>(slot - 1));
                    atomicAdd(&g_hist[static_cast<size_t>(m_global) * DSA_IDX_HIST_BINS + b], c);
                }
            }
        }
    }
}
#elif !defined(__HIP_PLATFORM_AMD__) && defined(__CUDACC__)
template <int MAX_MT, bool BF16_OUT, bool FUSE_HIST11, bool PRENORM_Q = false>
__global__ __launch_bounds__(256)
void dsa_idx_score_h4_d128_wmma_i4_tm_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    void* __restrict__ scores_out,
    uint32_t* __restrict__ g_hist,
    int past_len, int M, int topk, size_t score_stride,
    const half* __restrict__ iq_q16 = nullptr,
    int k_start = 0,
    int k_end_arg = -1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int D  = 128;
    constexpr int H  = 4;
    constexpr int TM = MAX_MT * 16;

    const int m_base = static_cast<int>(blockIdx.y) * TM;
    const int m_cnt_all = min(TM, M - m_base);
    if (m_cnt_all <= 0) return;
    const int max_seq_tile_full = past_len + m_base + m_cnt_all;
    const int max_seq_tile = (k_end_arg >= 0) ? min(k_end_arg, max_seq_tile_full) : max_seq_tile_full;
    if (max_seq_tile_full <= topk || k_start >= max_seq_tile) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2; // 0..7
    const int tid4 = lane & 3;  // 0..3

    __shared__ alignas(16) half s_q[MAX_MT][H][16][D]; // 32 KiB for MAX_MT=2
    __shared__ float s_w[MAX_MT][16][H];

    if constexpr (PRENORM_Q) {
        const int row_base_t = tid >> 4;
        const int col_h8     = (tid & 15) << 3;
#pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            const int mt_base = m_base + mt * 16;
            const int mt_cnt  = max(0, min(16, M - mt_base));
            const int tot_rows = mt_cnt * H;
            const half* iq_q16_mt = iq_q16 + static_cast<size_t>(mt_base) * (H * D);
#pragma unroll
            for (int row = row_base_t; row < 16 * H; row += 16) {
                const int ml = row >> 2;
                const int h  = row & 3;
                const uint4 q16_v = (row < tot_rows)
                    ? __ldg(reinterpret_cast<const uint4*>(iq_q16_mt + static_cast<size_t>(row) * D + col_h8))
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_q[mt][h][ml][col_h8]) = q16_v;
                if (col_h8 == 0) {
                    s_w[mt][ml][h] = (row < tot_rows)
                        ? __ldg(&iw_scaled[static_cast<size_t>(mt_base + ml) * H + h])
                        : 0.0f;
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            const int mt_base = m_base + mt * 16;
            const int mt_cnt  = max(0, min(16, M - mt_base));
            const int tot_rows = mt_cnt * H;
            const float* iq_mt = iq + static_cast<size_t>(mt_base) * (H * D);
            for (int row = warp; row < tot_rows; row += 8) {
                const int ml = row >> 2;
                const int h  = row & 3;
                const float4 qv = *reinterpret_cast<const float4*>(iq_mt + static_cast<size_t>(row) * D + (lane << 2));
                float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                const float q_sc  = (am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
                const float inv_q = 1.0f / q_sc;
                const half2 h0 = __floats2half2_rn(qv.x * inv_q, qv.y * inv_q);
                const half2 h1 = __floats2half2_rn(qv.z * inv_q, qv.w * inv_q);
                uint2 u2;
                u2.x = *reinterpret_cast<const uint32_t*>(&h0);
                u2.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(&s_q[mt][h][ml][lane << 2]) = u2;
                if (lane == 0) s_w[mt][ml][h] = iw_scaled[static_cast<size_t>(mt_base + ml) * H + h] * q_sc;
            }
            for (int row = tot_rows + warp; row < 16 * H; row += 8) {
                const int ml = row >> 2;
                const int h  = row & 3;
                *reinterpret_cast<uint2*>(&s_q[mt][h][ml][lane << 2]) = make_uint2(0u, 0u);
                if (lane == 0) s_w[mt][ml][h] = 0.0f;
            }
        }
    }
    __syncthreads();

    const size_t row_bytes = dsa_idx_k_row_bytes_i4(D);
    const int step = static_cast<int>(gridDim.x) * 128;
    const half2 h2_1032 = __float2half2_rn(1032.0f);
    const half2 h2_half = __float2half2_rn(0.5f);

    auto unpack_byte_h2 = [&](uint32_t byte_val, half2 sc_h2, half2 hs_h2) -> uint32_t {
        const uint32_t b = 0x64006400u | (byte_val & 0x000Fu) | ((byte_val & 0x00F0u) << 12);
        const half2 r = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&b), h2_1032), sc_h2, hs_h2);
        return *reinterpret_cast<const uint32_t*>(&r);
    };

    for (int kb = k_start + static_cast<int>(blockIdx.x) * 128; kb < max_seq_tile; kb += step) {
#pragma unroll
        for (int n_half = 0; n_half < 2; ++n_half) {
            const int j_key = kb + (warp << 4) + (n_half << 3) + gid;
            const bool k_valid = (j_key < max_seq_tile);
            const uint8_t* k_row = k_valid ? (idx_k_cache_bytes + static_cast<size_t>(j_key) * row_bytes) : nullptr;
            half2 g_sc_h2[4] = {};
            half2 g_hs_h2[4] = {};
            if (k_valid) {
                const uint2 sc_u2 = __ldg(reinterpret_cast<const uint2*>(k_row + 64));
                const uint32_t s0 = sc_u2.x & 0xFFFFu, s1 = sc_u2.x >> 16;
                const uint32_t s2 = sc_u2.y & 0xFFFFu, s3 = sc_u2.y >> 16;
                const uint32_t p0 = s0 | (s0 << 16), p1 = s1 | (s1 << 16);
                const uint32_t p2 = s2 | (s2 << 16), p3 = s3 | (s3 << 16);
                g_sc_h2[0] = *reinterpret_cast<const half2*>(&p0);
                g_sc_h2[1] = *reinterpret_cast<const half2*>(&p1);
                g_sc_h2[2] = *reinterpret_cast<const half2*>(&p2);
                g_sc_h2[3] = *reinterpret_cast<const half2*>(&p3);
#pragma unroll
                for (int g = 0; g < 4; ++g) g_hs_h2[g] = __hmul2(g_sc_h2[g], h2_half);
            }

#pragma unroll
            for (int mt = 0; mt < MAX_MT; ++mt) {
                const int mt_base = m_base + mt * 16;
                const int mt_cnt  = max(0, min(16, M - mt_base));
                if (mt_cnt <= 0) break;
                if (past_len + mt_base + mt_cnt <= topk) continue;

                float d[4][4] = {};
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int g = ks >> 1;
                    const uint32_t b0 = k_valid ? unpack_byte_h2(__ldg(k_row + ks * 8 + tid4), g_sc_h2[g], g_hs_h2[g]) : 0u;
                    const uint32_t b1 = k_valid ? unpack_byte_h2(__ldg(k_row + ks * 8 + 4 + tid4), g_sc_h2[g], g_hs_h2[g]) : 0u;
                    const int d_off = ks << 4;
#pragma unroll
                    for (int h = 0; h < H; ++h) {
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[mt][h][gid][d_off + tid4 * 2]);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[mt][h][gid + 8][d_off + tid4 * 2]);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[mt][h][gid][d_off + tid4 * 2 + 8]);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[mt][h][gid + 8][d_off + tid4 * 2 + 8]);
                        hf::mma_m16n8k16_f32_f16(d[h][0], d[h][1], d[h][2], d[h][3], a0, a1, a2, a3, b0, b1);
                    }
                }

                const int j0 = kb + (warp << 4) + (n_half << 3) + tid4 * 2;
                const int j1 = j0 + 1;
                const int r_lo = gid;
                const int r_hi = gid + 8;
                auto emit_cell = [&](int ml, int jj, float v0, float v1, float v2, float v3) {
                    const int m_global = mt_base + ml;
                    const int my_seq_len = past_len + m_global + 1;
                    const int chunk_hi = min(max_seq_tile, my_seq_len);
                    const int local_len = chunk_hi - k_start;
                    const bool active = (ml < mt_cnt) && (my_seq_len > topk) && (jj >= k_start) && (jj < chunk_hi);
                    if (active) {
                        const float total =
                            fmaf(s_w[mt][ml][0], fmaxf(0.0f, v0),
                            fmaf(s_w[mt][ml][1], fmaxf(0.0f, v1),
                            fmaf(s_w[mt][ml][2], fmaxf(0.0f, v2),
                                 s_w[mt][ml][3] * fmaxf(0.0f, v3))));
                        const size_t sidx = static_cast<size_t>(m_global) * score_stride + static_cast<size_t>(jj - k_start);
                        uint32_t bin = 0u;
                        if constexpr (BF16_OUT) {
                            const uint16_t bf = nemochonk_f32_to_bf16_bits(total);
                            reinterpret_cast<uint16_t*>(scores_out)[sidx] = bf;
                            if constexpr (FUSE_HIST11) bin = score_to_sortable_u32(bf) >> 21;
                        } else {
                            reinterpret_cast<float*>(scores_out)[sidx] = total;
                            if constexpr (FUSE_HIST11) bin = score_to_sortable_u32(total) >> 21;
                        }
                        if constexpr (FUSE_HIST11) {
                            if (local_len > topk) {
                                atomicAdd(&g_hist[static_cast<size_t>(m_global) * DSA_IDX_HIST_BINS + bin], 1u);
                            }
                        }
                    }
                };
                emit_cell(r_lo, j0, d[0][0], d[1][0], d[2][0], d[3][0]);
                emit_cell(r_lo, j1, d[0][1], d[1][1], d[2][1], d[3][1]);
                emit_cell(r_hi, j0, d[0][2], d[1][2], d[2][2], d[3][2]);
                emit_cell(r_hi, j1, d[0][3], d[1][3], d[2][3], d[3][3]);
            }
        }
    }
#else
    (void)iq; (void)iw_scaled; (void)idx_k_cache_bytes; (void)scores_out;
    (void)g_hist; (void)past_len; (void)M; (void)topk; (void)score_stride;
    (void)iq_q16; (void)k_start; (void)k_end_arg;
#endif
}
#endif
#endif

// General BF16 fallback scorer for launch_dsa_idx_score_topk_bf16 (handles M <= 8, idx_h != 4, FP8 or INT4).
__global__ __launch_bounds__(256)
void dsa_idx_score_general_bf16_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    uint16_t* __restrict__ scores_bf16,
    int past_len, int M, int idx_h, int idx_d, int topk, size_t score_stride,
    bool idx_int4,
    int k_start = 0,
    int k_end_arg = -1)
{
    const int m = blockIdx.y;
    if (m >= M) return;
    const int seq_len = past_len + m + 1;
    const int chunk_hi = (k_end_arg >= 0) ? min(k_end_arg, seq_len) : seq_len;
    if (seq_len <= topk || k_start >= chunk_hi) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* q_m = iq + static_cast<size_t>(m) * static_cast<size_t>(idx_h) * static_cast<size_t>(idx_d);
    const float* w_m = iw_scaled + static_cast<size_t>(m) * static_cast<size_t>(idx_h);
    uint16_t* dst = scores_bf16 + static_cast<size_t>(m) * score_stride;
    const size_t row_bytes = idx_int4 ? dsa_idx_k_row_bytes_i4(idx_d) : dsa_idx_k_row_bytes(idx_d);
    const int step = gridDim.x * 8;

    for (int j = k_start + blockIdx.x * 8 + warp; j < chunk_hi; j += step) {
        const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
        float total = 0.0f;
        if (idx_int4 && idx_d == 128) {
            const int d0 = lane * 4;
            const int g_off = 64 + (lane >> 3) * 2;
            uint16_t packed, h_sc;
            dev_memcpy(&packed, k_row + lane * 2, sizeof(uint16_t));
            dev_memcpy(&h_sc, k_row + g_off, sizeof(uint16_t));
            const float g_sc = nc_fp16_bits_to_f32(h_sc);
            const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
            const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
            const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
            const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;
            for (int h = 0; h < idx_h; ++h) {
                const float4 qh = *reinterpret_cast<const float4*>(q_m + static_cast<size_t>(h) * 128 + d0);
                float dot = warp_reduce_sum(fmaf(qh.x, k0, fmaf(qh.y, k1, fmaf(qh.z, k2, qh.w * k3))));
                if (lane == 0) total = fmaf(w_m[h], fmaxf(0.0f, dot), total);
            }
        } else {
            float k_scale;
            dev_memcpy(&k_scale, k_row + idx_d, sizeof(float));
            for (int h = 0; h < idx_h; ++h) {
                const float* q_h = q_m + static_cast<size_t>(h) * static_cast<size_t>(idx_d);
                float dot = 0.0f;
                for (int d = lane; d < idx_d; d += 32) {
                    dot = fmaf(q_h[d], nemochonk_fp8_e4m3fn_to_f32(k_row[d]), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) total = fmaf(w_m[h], fmaxf(0.0f, dot * k_scale), total);
            }
        }
        if (lane == 0) dst[j - k_start] = nemochonk_f32_to_bf16_bits(total);
    }
}

// Single-CTA exact radix top-K fallback for BF16 scores (when M > DSA_FAST_MAX_M or scratch unavailable).
__global__ __launch_bounds__(256)
void dsa_idx_exact_radix_topk_bf16_kernel(
    const uint16_t* __restrict__ scores,
    int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ topk_counts,
    int past_len, int M, int topk, size_t score_stride,
    const int32_t* __restrict__ d_row_lens = nullptr)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int seq_len = (d_row_lens != nullptr) ? d_row_lens[m] : (past_len + m + 1);
    const int tid = threadIdx.x;
    if (topk <= 0 || seq_len <= topk) {
        if (tid == 0) topk_counts[m] = (topk <= 0) ? 0 : seq_len;
        return;
    }

    const uint16_t* sc = scores + static_cast<size_t>(m) * score_stride;
    int32_t* out_idx = topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk);

    __shared__ uint32_t s_hist[DSA_IDX_HIST_BINS];
    __shared__ int s_out_cnt;
    __shared__ int s_cut_bin;
    __shared__ uint32_t s_cut_key;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_rem_k;

    for (int b = tid; b < DSA_IDX_HIST_BINS; b += 256) s_hist[b] = 0u;
    if (tid == 0) s_out_cnt = 0;
    __syncthreads();

    for (int j = tid; j < seq_len; j += 256) {
        atomicAdd(&s_hist[score_to_sortable_u32(sc[j]) >> 21], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int cut = 0;
        for (int b = DSA_IDX_HIST_BINS - 1; b >= 0; --b) {
            if (static_cast<int>(acc + s_hist[b]) >= topk) { cut = b; break; }
            acc += s_hist[b];
        }
        s_cut_bin = cut;
        s_rem_k = topk - static_cast<int>(acc);
    }
    __syncthreads();

    const uint32_t cut_bin = static_cast<uint32_t>(s_cut_bin);
    for (int j = tid; j < seq_len; j += 256) {
        if ((score_to_sortable_u32(sc[j]) >> 21) > cut_bin) {
            const int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < topk) out_idx[pos] = j;
        }
    }
    __syncthreads();

    // Remaining 5 bits of BF16 ([20..16]) -> 1 single 32-bin pass!
    if (tid < 32) s_hist[tid] = 0u;
    __syncthreads();
    for (int j = tid; j < seq_len; j += 256) {
        const uint32_t k = score_to_sortable_u32(sc[j]);
        if ((k >> 21) == cut_bin) atomicAdd(&s_hist[(k >> 16) & 0x1Fu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        int cut5 = 0;
        for (int b = 31; b >= 0; --b) {
            if (static_cast<int>(acc + s_hist[b]) >= s_rem_k) { cut5 = b; break; }
            acc += s_hist[b];
        }
        s_cut_key = (cut_bin << 21) | (static_cast<uint32_t>(cut5) << 16);
    }
    __syncthreads();

    const uint32_t target_key = s_cut_key;
    for (int j = tid; j < seq_len; j += 256) {
        const uint32_t k = score_to_sortable_u32(sc[j]);
        if ((k >> 21) == cut_bin && k > target_key) {
            const int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < topk) out_idx[pos] = j;
        }
    }
    __syncthreads();

    // Exact ascending tie-break
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int base = 0; base < seq_len && s_out_cnt < topk; base += 256) {
        const int j = base + tid;
        const bool match = (j < seq_len) && (score_to_sortable_u32(sc[j]) == target_key);
        const uint32_t bm = __ballot_sync(0xFFFFFFFFu, match);
        if (lane == 0) s_warp_cnt[warp] = __popc(bm);
        __syncthreads();
        int w_off = 0;
        for (int w = 0; w < warp; ++w) w_off += s_warp_cnt[w];
        const int cur_base = s_out_cnt;
        if (match) {
            const int pos = cur_base + w_off + __popc(bm & ((1u << lane) - 1u));
            if (pos < topk) out_idx[pos] = j;
        }
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
            s_out_cnt = min(topk, cur_base + tot);
        }
        __syncthreads();
    }
    if (tid == 0) topk_counts[m] = min(s_out_cnt, topk);
}

// Tiled 16x16 WHT-128 INT4 indexer scorer for idx_h == 4, idx_d == 128, M > 8 (256K prefill!).
// 256 threads cooperatively load TK=16 keys x 64 B = 256 aligned uint32_t words (1 word/thread!).
__global__ __launch_bounds__(256)
void dsa_idx_score_h4_d128_tiled16_i4_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    float* __restrict__ scores,
    int past_len, int M, int topk, size_t score_stride)
{
    constexpr int D = 128;
    constexpr int H = 4;
    constexpr int TM = 16;
    constexpr int TK = 16;

    const int m_base = static_cast<int>(blockIdx.y) * TM;
    const int m_cnt  = min(TM, M - m_base);
    if (m_cnt <= 0) return;

    const int max_seq_tile = past_len + m_base + m_cnt;
    if (max_seq_tile <= topk) return;

    const int tid   = threadIdx.x;
    const int m_loc = tid >> 4;
    const int k_loc = tid & 15;

    __shared__ alignas(16) float s_q[TM][H][D];
    __shared__ float s_w[TM][H];
    __shared__ alignas(16) float s_k[TK][D + 4];

    const int tot_q = m_cnt * H * D;
    const float* iq_base = iq + static_cast<size_t>(m_base) * (H * D);
    for (int i = tid; i < tot_q; i += 256) {
        const int ml  = i / (H * D);
        const int rem = i - ml * (H * D);
        const int h   = rem / D;
        const int d   = rem - h * D;
        s_q[ml][h][d] = iq_base[i];
    }
    if (tid < m_cnt * H) {
        const int ml = tid / H;
        const int h  = tid - ml * H;
        s_w[ml][h] = iw_scaled[static_cast<size_t>(m_base + ml) * H + h];
    }
    __syncthreads();

    const size_t row_bytes = dsa_idx_k_row_bytes_i4(D);
    const int step = static_cast<int>(gridDim.x) * TK;
    const int m_global = m_base + m_loc;
    const int my_seq_len = past_len + m_global + 1;
    const bool m_active = (m_loc < m_cnt) && (my_seq_len > topk);

    const float w0 = m_active ? s_w[m_loc][0] : 0.0f;
    const float w1 = m_active ? s_w[m_loc][1] : 0.0f;
    const float w2 = m_active ? s_w[m_loc][2] : 0.0f;
    const float w3 = m_active ? s_w[m_loc][3] : 0.0f;

    const int load_k  = tid >> 4;        // 0..15 key row
    const int load_w  = tid & 15;        // 0..15 aligned uint32 word (8 nibbles, all in group load_w >> 2)
    const int load_d8 = load_w << 3;     // 0, 8, ..., 120
    const int load_go = 64 + (load_w >> 2) * 2;

    for (int kb = static_cast<int>(blockIdx.x) * TK; kb < max_seq_tile; kb += step) {
        const int j_load = kb + load_k;
        if (j_load < max_seq_tile) {
            const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j_load) * row_bytes;
            uint32_t packed;
            uint16_t h_sc;
            dev_memcpy(&packed, k_row + load_w * 4, sizeof(uint32_t));
            dev_memcpy(&h_sc, k_row + load_go, sizeof(uint16_t));
            const float g_sc = nc_fp16_bits_to_f32(h_sc);
            s_k[load_k][load_d8 + 0] = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
            s_k[load_k][load_d8 + 1] = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
            s_k[load_k][load_d8 + 2] = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
            s_k[load_k][load_d8 + 3] = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;
            s_k[load_k][load_d8 + 4] = (static_cast<float>((packed >> 16) & 0xFu) - 7.5f) * g_sc;
            s_k[load_k][load_d8 + 5] = (static_cast<float>((packed >> 20) & 0xFu) - 7.5f) * g_sc;
            s_k[load_k][load_d8 + 6] = (static_cast<float>((packed >> 24) & 0xFu) - 7.5f) * g_sc;
            s_k[load_k][load_d8 + 7] = (static_cast<float>((packed >> 28) & 0xFu) - 7.5f) * g_sc;
        }
        __syncthreads();

        const int j_out = kb + k_loc;
        if (m_active && j_out < my_seq_len) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const float* k_ptr = &s_k[k_loc][0];
            const float* q0_ptr = &s_q[m_loc][0][0];
            const float* q1_ptr = &s_q[m_loc][1][0];
            const float* q2_ptr = &s_q[m_loc][2][0];
            const float* q3_ptr = &s_q[m_loc][3][0];
#pragma unroll 4
            for (int d = 0; d < D; d += 4) {
                const float4 kv = *reinterpret_cast<const float4*>(k_ptr + d);
                const float4 q0 = *reinterpret_cast<const float4*>(q0_ptr + d);
                const float4 q1 = *reinterpret_cast<const float4*>(q1_ptr + d);
                const float4 q2 = *reinterpret_cast<const float4*>(q2_ptr + d);
                const float4 q3 = *reinterpret_cast<const float4*>(q3_ptr + d);
                d0 = fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, fmaf(q0.w, kv.w, d0))));
                d1 = fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, fmaf(q1.w, kv.w, d1))));
                d2 = fmaf(q2.x, kv.x, fmaf(q2.y, kv.y, fmaf(q2.z, kv.z, fmaf(q2.w, kv.w, d2))));
                d3 = fmaf(q3.x, kv.x, fmaf(q3.y, kv.y, fmaf(q3.z, kv.z, fmaf(q3.w, kv.w, d3))));
            }
            const float total =
                fmaf(w0, fmaxf(0.0f, d0),
                fmaf(w1, fmaxf(0.0f, d1),
                fmaf(w2, fmaxf(0.0f, d2),
                     w3 * fmaxf(0.0f, d3))));
            scores[static_cast<size_t>(m_global) * score_stride + static_cast<size_t>(j_out)] = total;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void dsa_idx_score_d128_i4_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    float* __restrict__ scores,
    int past_len, int M, int idx_h, int topk, size_t score_stride,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int k_start = 0,
    int k_end_arg = -1,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 128;
    const int m = blockIdx.y;
    if (m >= M) return;
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);
    const int chunk_hi = (k_end_arg >= 0) ? min(k_end_arg, seq_len) : seq_len;
    if (seq_len <= topk || k_start >= chunk_hi) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;

    __shared__ alignas(16) float s_q[8][D];
    __shared__ float s_w[8];

    const int q_elems = idx_h * D;
    const float* q_src = iq + static_cast<size_t>(m) * static_cast<size_t>(q_elems);
    for (int i = tid; i < q_elems; i += 256) {
        const int h = i / D;
        const int d = i - h * D;
        s_q[h][d] = q_src[i];
    }
    if (tid < idx_h) {
        s_w[tid] = iw_scaled[static_cast<size_t>(m) * static_cast<size_t>(idx_h) + tid];
    }
    __syncthreads();

    float* dst = scores + static_cast<size_t>(m) * score_stride;
    const size_t row_bytes = dsa_idx_k_row_bytes_i4(D);
    const int step = gridDim.x * 8;

    const int g_off = 64 + (lane >> 3) * 2;
    for (int j = k_start + blockIdx.x * 8 + warp; j < chunk_hi; j += step) {
        const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
        uint16_t packed, h_sc;
        dev_memcpy(&packed, k_row + lane * 2, sizeof(uint16_t));
        dev_memcpy(&h_sc, k_row + g_off, sizeof(uint16_t));
        const float g_sc = nc_fp16_bits_to_f32(h_sc);
        const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
        const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
        const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
        const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;

        float total = 0.0f;
        for (int h = 0; h < idx_h; ++h) {
            const float4 qh = *reinterpret_cast<const float4*>(&s_q[h][d0]);
            float dot = warp_reduce_sum(fmaf(qh.x, k0, fmaf(qh.y, k1, fmaf(qh.z, k2, qh.w * k3))));
            if (lane == 0) {
                total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
            }
        }
        if (lane == 0) {
            dst[j - k_start] = total;
        }
    }
}

// General indexer scoring fallback for arbitrary idx_h, idx_d.
__global__ __launch_bounds__(256)
void dsa_idx_score_general_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    float* __restrict__ scores,
    int past_len, int M, int idx_h, int idx_d, int topk, size_t score_stride,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int k_start = 0,
    int k_end_arg = -1,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.y;
    if (m >= M) {
        return;
    }
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);
    const int chunk_hi = (k_end_arg >= 0) ? min(k_end_arg, seq_len) : seq_len;
    if (seq_len <= topk || k_start >= chunk_hi) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* q_m = iq + static_cast<size_t>(m) * static_cast<size_t>(idx_h) * static_cast<size_t>(idx_d);
    const float* w_m = iw_scaled + static_cast<size_t>(m) * static_cast<size_t>(idx_h);
    float* dst = scores + static_cast<size_t>(m) * score_stride;
    const size_t row_bytes = dsa_idx_k_row_bytes(idx_d);
    const int step = gridDim.x * 8;

    for (int j = k_start + blockIdx.x * 8 + warp; j < chunk_hi; j += step) {
        const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
        float k_scale;
        dev_memcpy(&k_scale, k_row + idx_d, sizeof(float));

        float total = 0.0f;
        for (int h = 0; h < idx_h; ++h) {
            const float* q_h = q_m + static_cast<size_t>(h) * static_cast<size_t>(idx_d);
            float dot = 0.0f;
            for (int d = lane; d < idx_d; d += 32) {
                dot = fmaf(q_h[d], nemochonk_fp8_e4m3fn_to_f32(k_row[d]), dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                total = fmaf(w_m[h], fmaxf(0.0f, dot * k_scale), total);
            }
        }
        if (lane == 0) {
            dst[j - k_start] = total;
        }
    }
}

// Exact 2-pass 11-bit MSB + LDS-resident 3x7-bit Radix Top-K selector (1 CTA per token m, 256 threads).
// Cuts global memory passes over scores[0..seq_len] from 7-8x down to 2x (4x less HBM traffic at 128K/200K!)
// while remaining 100% bit-exact with deterministic ascending-index tie-breaking and ZERO extra VRAM!
__global__ __launch_bounds__(256)
void dsa_idx_exact_radix_topk_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ topk_counts,
    int past_len, int M, int topk, size_t score_stride,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const int32_t* __restrict__ d_row_lens = nullptr,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int tid = threadIdx.x;
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = (d_row_lens != nullptr) ? d_row_lens[m] : (uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1));

    if (topk <= 0) {
        if (tid == 0) topk_counts[m] = 0;
        return;
    }
    if (seq_len <= topk) {
        if (tid == 0) topk_counts[m] = seq_len;
        return;
    }

    constexpr int kBins11  = 2048;
    constexpr int kMaxCand = 1024;

    const float* sc = scores + static_cast<size_t>(m) * score_stride;
    int32_t* out_idx = topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk);

    __shared__ uint32_t s_hist[kBins11];     // 8,192 B (Pass 0: 2048 bins; Passes 1..3: 128 bins)
    __shared__ uint32_t s_cand_k[kMaxCand];  // 6,144 B
    __shared__ int32_t  s_cand_j[kMaxCand];  // 6,144 B
    __shared__ int s_rem_k;
    __shared__ int s_out_cnt;
    __shared__ int s_cand_cnt;
    __shared__ int s_cut_cnt;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_cut_bin;
    __shared__ int s_warp_cnt[8];

    // Pass 0 (global read #1): 11-bit MSB histogram (sign + all 8 exp bits + top 2 mantissa bits)
    for (int b = tid; b < kBins11; b += 256) {
        s_hist[b] = 0u;
    }
    if (tid == 0) {
        s_rem_k = topk;
        s_out_cnt = 0;
        s_cand_cnt = 0;
        s_prefix = 0u;
        s_mask = 0u;
    }
    __syncthreads();

    for (int j = tid; j < seq_len; j += 256) {
        const uint32_t bin = f32_to_sortable_u32(sc[j]) >> 21;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int cut = 0;
        for (int b = kBins11 - 1; b >= 0; --b) {
            if (static_cast<int>(acc + s_hist[b]) >= topk) {
                cut = b;
                break;
            }
            acc += s_hist[b];
        }
        s_cut_bin = cut;
        s_cut_cnt = static_cast<int>(s_hist[cut]);
        s_rem_k   = topk - static_cast<int>(acc);
        s_prefix  = static_cast<uint32_t>(cut) << 21;
        s_mask    = 0xFFE00000u;
    }
    __syncthreads();

    // Emit Pass (global read #2): emit all keys strictly above cut_bin, and gather cut_bin candidates into LDS!
    const uint32_t cut_bin0 = static_cast<uint32_t>(s_cut_bin);
    const bool use_lds_cands = (s_cut_cnt <= kMaxCand);
    for (int j = tid; j < seq_len; j += 256) {
        const uint32_t k = f32_to_sortable_u32(sc[j]);
        const uint32_t b = k >> 21;
        if (b > cut_bin0) {
            const int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < topk) out_idx[pos] = j;
        } else if (use_lds_cands && b == cut_bin0) {
            const int cp = atomicAdd(&s_cand_cnt, 1);
            if (cp < kMaxCand) {
                s_cand_k[cp] = k;
                s_cand_j[cp] = j;
            }
        }
    }
    __syncthreads();

    const int cand_n = s_cand_cnt;

    // Refine remaining 21 bits in 3x 7-bit passes (shifts 14, 7, 0) — purely in LDS when use_lds_cands!
    for (int pass = 0; pass < 3; ++pass) {
        if (s_rem_k <= 0) break;
        const int shift = 14 - pass * 7;
        if (tid < 128) s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t cur_prefix = s_prefix;
        const uint32_t cur_mask   = s_mask;

        if (use_lds_cands) {
            for (int c = tid; c < cand_n; c += 256) {
                const uint32_t k = s_cand_k[c];
                if ((k & cur_mask) == cur_prefix) {
                    atomicAdd(&s_hist[(k >> shift) & 0x7Fu], 1u);
                }
            }
        } else {
            for (int j = tid; j < seq_len; j += 256) {
                const uint32_t k = f32_to_sortable_u32(sc[j]);
                if ((k & cur_mask) == cur_prefix) {
                    atomicAdd(&s_hist[(k >> shift) & 0x7Fu], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            int cut = 0;
            for (int b = 127; b >= 0; --b) {
                if (static_cast<int>(acc + s_hist[b]) >= s_rem_k) {
                    cut = b;
                    break;
                }
                acc += s_hist[b];
            }
            s_cut_bin = cut;
            s_cut_cnt = static_cast<int>(s_hist[cut]);
            s_rem_k  -= static_cast<int>(acc);
        }
        __syncthreads();

        const int cut_bin = s_cut_bin;
        if (cut_bin < 127) {
            if (use_lds_cands) {
                for (int c = tid; c < cand_n; c += 256) {
                    const uint32_t k = s_cand_k[c];
                    if ((k & cur_mask) == cur_prefix && static_cast<int>((k >> shift) & 0x7Fu) > cut_bin) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = s_cand_j[c];
                    }
                }
            } else {
                for (int j = tid; j < seq_len; j += 256) {
                    const uint32_t k = f32_to_sortable_u32(sc[j]);
                    if ((k & cur_mask) == cur_prefix && static_cast<int>((k >> shift) & 0x7Fu) > cut_bin) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = j;
                    }
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            s_prefix = cur_prefix | (static_cast<uint32_t>(cut_bin) << shift);
            s_mask   = cur_mask | (0x7Fu << shift);
        }
        __syncthreads();
    }

    // Emit ties at s_prefix: fast LDS emit when all ties fit; deterministic ascending global scan if excess ties.
    const uint32_t target_key = s_prefix;
    const int cur_out = s_out_cnt;
    __syncthreads();
    if (cur_out < topk) {
        if (use_lds_cands && s_cut_cnt <= (topk - cur_out)) {
            for (int c = tid; c < cand_n; c += 256) {
                if (s_cand_k[c] == target_key) {
                    const int pos = atomicAdd(&s_out_cnt, 1);
                    if (pos < topk) out_idx[pos] = s_cand_j[c];
                }
            }
            __syncthreads();
        } else {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            for (int base = 0; base < seq_len && s_out_cnt < topk; base += 256) {
                const int j = base + tid;
                const bool match = (j < seq_len) && (f32_to_sortable_u32(sc[j]) == target_key);
                const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, match);
                const int w_tot = __popc(bmask);
                const int w_rank = __popc(bmask & ((1u << lane) - 1u));
                if (lane == 0) s_warp_cnt[warp] = w_tot;
                __syncthreads();

                int w_off = 0;
                for (int w = 0; w < warp; ++w) w_off += s_warp_cnt[w];
                const int cur_base = s_out_cnt;
                if (match) {
                    const int pos = cur_base + w_off + w_rank;
                    if (pos < topk) out_idx[pos] = j;
                }
                __syncthreads();
                if (tid == 0) {
                    int tot = 0;
                    for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
                    s_out_cnt = min(topk, cur_base + tot);
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0) {
        topk_counts[m] = min(s_out_cnt, topk);
    }
}

// ============================================================================
// Multi-CTA 11-bit MSB Exact Radix Top-K (M <= DSA_FAST_MAX_M, seq_len > topk)
// 100% bit-exact with deterministic ascending-index tie-breaking!
// ============================================================================

template <typename ScoreT>
__global__ __launch_bounds__(256)
void dsa_idx_topk_hist11_t_kernel(
    const ScoreT* __restrict__ scores,
    uint32_t* __restrict__ g_hist,
    int past_len, int M, int topk, size_t score_stride,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int k_start = 0,
    int k_end_arg = -1,
    const int32_t* __restrict__ d_row_lens = nullptr,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.y;
    if (m >= M) return;
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = (d_row_lens != nullptr) ? d_row_lens[m] : (uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1));
    const int chunk_hi = (k_end_arg >= 0) ? min(k_end_arg, seq_len) : seq_len;
    const int local_len = (chunk_hi > k_start) ? (chunk_hi - k_start) : 0;
    if (topk <= 0 || seq_len <= topk || local_len <= topk) return;

    const int tid = threadIdx.x;
    __shared__ uint32_t s_hist[DSA_IDX_HIST_BINS];
    for (int b = tid; b < DSA_IDX_HIST_BINS; b += 256) {
        s_hist[b] = 0u;
    }
    __syncthreads();

    const int num_b = gridDim.x;
    const int j_begin = static_cast<int>((static_cast<int64_t>(local_len) * blockIdx.x) / num_b);
    const int j_end   = static_cast<int>((static_cast<int64_t>(local_len) * (blockIdx.x + 1)) / num_b);
    const ScoreT* sc = scores + static_cast<size_t>(m) * score_stride;

    for (int j = j_begin + tid; j < j_end; j += 256) {
        const uint32_t bin = score_to_sortable_u32(sc[j]) >> 21;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    uint32_t* dst_h = g_hist + static_cast<size_t>(m) * DSA_IDX_HIST_BINS;
    for (int b = tid; b < DSA_IDX_HIST_BINS; b += 256) {
        const uint32_t c = s_hist[b];
        if (c != 0u) {
            atomicAdd(&dst_h[b], c);
        }
    }
}

__global__ __launch_bounds__(256)
void dsa_idx_topk_find_cut11_kernel(
    uint32_t* __restrict__ g_hist,
    DsaIdxCutMetaDev* __restrict__ meta,
    int32_t* __restrict__ topk_counts,
    int past_len, int M, int topk,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int k_start = 0,
    int k_end_arg = -1,
    const int32_t* __restrict__ d_row_lens = nullptr,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = (d_row_lens != nullptr) ? d_row_lens[m] : (uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1));
    const int chunk_hi = (k_end_arg >= 0) ? min(k_end_arg, seq_len) : seq_len;
    const int local_len = (chunk_hi > k_start) ? (chunk_hi - k_start) : 0;

    if (topk <= 0 || seq_len <= topk || (k_end_arg >= 0 && local_len <= topk)) {
        if (tid == 0) {
            topk_counts[m] = (topk <= 0) ? 0 : ((seq_len <= topk) ? seq_len : local_len);
            meta[m].skip = 1;
        }
        return;
    }

    __shared__ uint32_t s_h[DSA_IDX_HIST_BINS];
    __shared__ uint32_t s_warp_tot[8];
    uint32_t* mh = g_hist + static_cast<size_t>(m) * DSA_IDX_HIST_BINS;

    for (int b = tid; b < DSA_IDX_HIST_BINS; b += 256) {
        s_h[b] = mh[b];
        mh[b] = 0u;
    }
    __syncthreads();

    const int base_bin = (DSA_IDX_HIST_BINS - 1) - tid * 8;
    uint32_t local_sum = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        local_sum += s_h[base_bin - i];
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t v = local_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    if (lane == 31) {
        s_warp_tot[warp] = v;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        for (int w = 0; w < 8; ++w) {
            const uint32_t tmp = s_warp_tot[w];
            s_warp_tot[w] = acc;
            acc += tmp;
        }
    }
    __syncthreads();

    const uint32_t excl_before = s_warp_tot[warp] + (v - local_sum);
    const uint32_t target = static_cast<uint32_t>(topk);
    if (excl_before < target && excl_before + local_sum >= target) {
        uint32_t acc = excl_before;
        int cut = 0;
        for (int i = 0; i < 8; ++i) {
            const int b = base_bin - i;
            const uint32_t c = s_h[b];
            if (acc + c >= target) {
                cut = b;
                break;
            }
            acc += c;
        }
        DsaIdxCutMetaDev dm{};
        dm.cut_bin       = static_cast<uint32_t>(cut);
        dm.gt_count      = static_cast<int32_t>(acc);
        dm.tie_count     = static_cast<int32_t>(s_h[cut]);
        dm.rem_k         = topk - static_cast<int32_t>(acc);
        dm.out_gt_cursor = 0;
        dm.cand_cursor   = 0;
        dm.skip          = 0;
        meta[m] = dm;
    }
}

template <typename ScoreT>
__global__ __launch_bounds__(256)
void dsa_idx_topk_partition11_t_kernel(
    const ScoreT* __restrict__ scores,
    DsaIdxCutMetaDev* __restrict__ meta,
    int32_t* __restrict__ topk_idx,
    uint32_t* __restrict__ g_cand_keys,
    int32_t* __restrict__ g_cand_idx,
    int past_len, int M, int topk, size_t score_stride,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int k_start = 0,
    int k_end_arg = -1,
    const int32_t* __restrict__ d_row_lens = nullptr,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.y;
    if (m >= M) return;
    if (meta[m].skip) return;

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = (d_row_lens != nullptr) ? d_row_lens[m] : (uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1));
    const int chunk_hi = (k_end_arg >= 0) ? min(k_end_arg, seq_len) : seq_len;
    const int local_len = (chunk_hi > k_start) ? (chunk_hi - k_start) : 0;
    const uint32_t cut_bin = meta[m].cut_bin;
    const bool collect_cands = (meta[m].rem_k > 0) && (meta[m].tie_count <= DSA_IDX_MAX_CANDS);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int num_b = gridDim.x;
    const int j_begin = static_cast<int>((static_cast<int64_t>(local_len) * blockIdx.x) / num_b);
    const int j_end   = static_cast<int>((static_cast<int64_t>(local_len) * (blockIdx.x + 1)) / num_b);

    const ScoreT* sc = scores + static_cast<size_t>(m) * score_stride;
    int32_t* out_idx = topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk);
    uint32_t* ck = g_cand_keys + static_cast<size_t>(m) * DSA_IDX_MAX_CANDS;
    int32_t* ci  = g_cand_idx  + static_cast<size_t>(m) * DSA_IDX_MAX_CANDS;

    for (int base = j_begin; base < j_end; base += 256) {
        const int j = base + tid;
        const bool valid = (j < j_end);
        const uint32_t key = valid ? score_to_sortable_u32(sc[j]) : 0u;
        const uint32_t bin = key >> 21;
        const bool is_gt = valid && (bin > cut_bin);
        const bool is_eq = collect_cands && valid && (bin == cut_bin);

        const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
        if (m_gt != 0u) {
            const int w_cnt = __popc(m_gt);
            const int w_rank = __popc(m_gt & ((1u << lane) - 1u));
            int bpos = 0;
            if (lane == 0) bpos = atomicAdd(&meta[m].out_gt_cursor, w_cnt);
            bpos = __shfl_sync(0xFFFFFFFFu, bpos, 0);
            if (is_gt) {
                const int pos = bpos + w_rank;
                if (pos < topk) out_idx[pos] = k_start + j;
            }
        }
        if (collect_cands) {
            const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (m_eq != 0u) {
                const int w_cnt = __popc(m_eq);
                const int w_rank = __popc(m_eq & ((1u << lane) - 1u));
                int bpos = 0;
                if (lane == 0) bpos = atomicAdd(&meta[m].cand_cursor, w_cnt);
                bpos = __shfl_sync(0xFFFFFFFFu, bpos, 0);
                if (is_eq) {
                    const int pos = bpos + w_rank;
                    if (pos < DSA_IDX_MAX_CANDS) {
                        ck[pos] = key;
                        ci[pos] = k_start + j;
                    }
                }
            }
        }
    }
}

template <typename ScoreT>
__global__ __launch_bounds__(256)
void dsa_idx_topk_finish_cut_t_kernel(
    const ScoreT* __restrict__ scores,
    const DsaIdxCutMetaDev* __restrict__ meta,
    const uint32_t* __restrict__ g_cand_keys,
    const int32_t* __restrict__ g_cand_idx,
    int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ topk_counts,
    int past_len, int M, int topk, size_t score_stride,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int k_start = 0,
    int k_end_arg = -1,
    const int32_t* __restrict__ d_row_lens = nullptr,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) return;
    const DsaIdxCutMetaDev dm = meta[m];
    if (dm.skip) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = (d_row_lens != nullptr) ? d_row_lens[m] : (uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1));
    const int chunk_hi = (k_end_arg >= 0) ? min(k_end_arg, seq_len) : seq_len;
    const int local_len = (chunk_hi > k_start) ? (chunk_hi - k_start) : 0;

    if (dm.rem_k <= 0) {
        if (tid == 0) topk_counts[m] = topk;
        return;
    }

    const ScoreT* sc = scores + static_cast<size_t>(m) * score_stride;
    int32_t* out_idx = topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk);

    __shared__ uint32_t s_hist[256];
    __shared__ int s_rem_k;
    __shared__ int s_out_cnt;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_cut_bin;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_exact_ties;
    constexpr int TIE_CAP = 512;
    __shared__ int32_t s_tie[TIE_CAP];

    if (tid == 0) {
        s_rem_k = dm.rem_k;
        s_out_cnt = dm.gt_count;
        s_prefix = dm.cut_bin << 21;
        s_mask = 0xFFE00000u;
        s_exact_ties = 0;
    }
    __syncthreads();

    const bool use_cands = (dm.tie_count <= DSA_IDX_MAX_CANDS);
    const int cand_cnt = min(dm.cand_cursor, DSA_IDX_MAX_CANDS);
    const uint32_t* ck = g_cand_keys + static_cast<size_t>(m) * DSA_IDX_MAX_CANDS;
    const int32_t* ci  = g_cand_idx  + static_cast<size_t>(m) * DSA_IDX_MAX_CANDS;
    const bool sc_vec_ok = ((reinterpret_cast<uintptr_t>(sc) & (sizeof(ScoreT) * 4u - 1u)) == 0u);

    auto load4_keys = [&](int j0, uint32_t out_k[4]) {
        if constexpr (sizeof(ScoreT) == 4) {
            const float4 v = *reinterpret_cast<const float4*>(sc + j0);
            out_k[0] = score_to_sortable_u32(v.x);
            out_k[1] = score_to_sortable_u32(v.y);
            out_k[2] = score_to_sortable_u32(v.z);
            out_k[3] = score_to_sortable_u32(v.w);
        } else {
            const uint2 v = *reinterpret_cast<const uint2*>(sc + j0);
            out_k[0] = score_to_sortable_u32(static_cast<uint16_t>(v.x & 0xFFFFu));
            out_k[1] = score_to_sortable_u32(static_cast<uint16_t>(v.x >> 16));
            out_k[2] = score_to_sortable_u32(static_cast<uint16_t>(v.y & 0xFFFFu));
            out_k[3] = score_to_sortable_u32(static_cast<uint16_t>(v.y >> 16));
        }
    };

    // BF16 only has 5 remaining bits below the top-11-bit bin -> 1 single 32-bin pass!
    // FP32 has 21 remaining bits -> 3 passes: [20..13] (8b), [12..5] (8b), [4..0] (5b).
    constexpr int NUM_PASSES = (sizeof(ScoreT) == 2) ? 1 : 3;
    const int shifts[3]         = {(sizeof(ScoreT) == 2) ? 16 : 13, 5, 0};
    const uint32_t bin_masks[3] = {(sizeof(ScoreT) == 2) ? 0x1Fu : 0xFFu, 0xFFu, 0x1Fu};
    const int max_bins[3]       = {(sizeof(ScoreT) == 2) ? 31 : 255, 255, 31};

    for (int pass = 0; pass < NUM_PASSES; ++pass) {
        if (s_rem_k <= 0) break;
        const int shift = shifts[pass];
        const uint32_t bmask = bin_masks[pass];
        const int max_b = max_bins[pass];

        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t cur_prefix = s_prefix;
        const uint32_t cur_mask = s_mask;

        if (use_cands) {
            for (int i = tid; i < cand_cnt; i += 256) {
                const uint32_t k = ck[i];
                if ((k & cur_mask) == cur_prefix) {
                    atomicAdd(&s_hist[(k >> shift) & bmask], 1u);
                }
            }
        } else if (sc_vec_ok) {
            const int vec_end = local_len & ~3;
            for (int j0 = tid * 4; j0 < vec_end; j0 += 1024) {
                uint32_t kk[4];
                load4_keys(j0, kk);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if ((kk[c] & cur_mask) == cur_prefix) {
                        atomicAdd(&s_hist[(kk[c] >> shift) & bmask], 1u);
                    }
                }
            }
            for (int j = vec_end + tid; j < local_len; j += 256) {
                const uint32_t k = score_to_sortable_u32(sc[j]);
                if ((k & cur_mask) == cur_prefix) atomicAdd(&s_hist[(k >> shift) & bmask], 1u);
            }
        } else {
            for (int j = tid; j < local_len; j += 256) {
                const uint32_t k = score_to_sortable_u32(sc[j]);
                if ((k & cur_mask) == cur_prefix) atomicAdd(&s_hist[(k >> shift) & bmask], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            int cut = 0;
            for (int b = max_b; b >= 0; --b) {
                if (static_cast<int>(acc + s_hist[b]) >= s_rem_k) {
                    cut = b;
                    break;
                }
                acc += s_hist[b];
            }
            s_cut_bin = cut;
            s_rem_k -= static_cast<int>(acc);
            if (pass == NUM_PASSES - 1) s_exact_ties = static_cast<int>(s_hist[cut]);
        }
        __syncthreads();

        const int cut_bin = s_cut_bin;
        if (cut_bin < max_b) {
            if (use_cands) {
                for (int i = tid; i < cand_cnt; i += 256) {
                    const uint32_t k = ck[i];
                    if ((k & cur_mask) == cur_prefix && static_cast<int>((k >> shift) & bmask) > cut_bin) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = ci[i];
                    }
                }
            } else if (sc_vec_ok) {
                const int vec_end = local_len & ~3;
                for (int j0 = tid * 4; j0 < vec_end; j0 += 1024) {
                    uint32_t kk[4];
                    load4_keys(j0, kk);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if ((kk[c] & cur_mask) == cur_prefix && static_cast<int>((kk[c] >> shift) & bmask) > cut_bin) {
                            const int pos = atomicAdd(&s_out_cnt, 1);
                            if (pos < topk) out_idx[pos] = k_start + j0 + c;
                        }
                    }
                }
                for (int j = vec_end + tid; j < local_len; j += 256) {
                    const uint32_t k = score_to_sortable_u32(sc[j]);
                    if ((k & cur_mask) == cur_prefix && static_cast<int>((k >> shift) & bmask) > cut_bin) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = k_start + j;
                    }
                }
            } else {
                for (int j = tid; j < local_len; j += 256) {
                    const uint32_t k = score_to_sortable_u32(sc[j]);
                    if ((k & cur_mask) == cur_prefix && static_cast<int>((k >> shift) & bmask) > cut_bin) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = k_start + j;
                    }
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            s_prefix = cur_prefix | (static_cast<uint32_t>(cut_bin) << shift);
            s_mask = cur_mask | (bmask << shift);
        }
        __syncthreads();
    }

    // Emit remaining exact ties at target_key (vectorized 1024 keys/iter -> 6x fewer barriers!)
    const int out0 = s_out_cnt;
    uint32_t target_key = s_prefix;
    const int ties0 = s_exact_ties;
    __syncthreads();
    if (out0 < topk) {
        if constexpr (sizeof(ScoreT) == 2) {
            // f32_to_sortable_u32 flips negative floats so their low 16 bits are 0xFFFF,
            // while s_prefix keeps zero low 16 bits.
            if (target_key != 0u && !(target_key & 0x80000000u)) target_key |= 0xFFFFu;
        }
        const int need = topk - out0;
        if (use_cands && ties0 <= need) {
            for (int i = tid; i < cand_cnt; i += 256) {
                if (ck[i] == target_key) {
                    const int pos = atomicAdd(&s_out_cnt, 1);
                    if (pos < topk) out_idx[pos] = ci[i];
                }
            }
            __syncthreads();
        } else if (use_cands && ties0 <= TIE_CAP) {
            // Keep the lowest-index ties, taken from the candidate list instead of a full-context rescan.
            // Same set as the scan below: every tied key sits in the cut bin, so partition11 already collected it.
            if (tid == 0) s_rem_k = 0; // reused as the write cursor
            __syncthreads();
            for (int i = tid; i < cand_cnt; i += 256) {
                if (ck[i] == target_key) {
                    const int pos = atomicAdd(&s_rem_k, 1);
                    if (pos < TIE_CAP) s_tie[pos] = ci[i];
                }
            }
            __syncthreads();
            const int n_tie = min(s_rem_k, TIE_CAP);
            for (int t = tid; t < n_tie; t += 256) {
                const int32_t j = s_tie[t];
                int rank = 0;
                for (int u = 0; u < n_tie; ++u) rank += (s_tie[u] < j) ? 1 : 0;
                if (rank < need) out_idx[topk - need + rank] = j;
            }
            __syncthreads();
            if (tid == 0) s_out_cnt = min(topk, topk - need + n_tie);
            __syncthreads();
        } else {
            int cur_base = out0;
            for (int base = 0; base < local_len && cur_base < topk; base += 1024) {
                const int j0 = base + tid * 4;
                bool m0 = false, m1 = false, m2 = false, m3 = false;
                if (sc_vec_ok && j0 + 3 < local_len) {
                    uint32_t kk[4];
                    load4_keys(j0, kk);
                    m0 = (kk[0] == target_key);
                    m1 = (kk[1] == target_key);
                    m2 = (kk[2] == target_key);
                    m3 = (kk[3] == target_key);
                } else {
                    if (j0 + 0 < local_len) m0 = (score_to_sortable_u32(sc[j0 + 0]) == target_key);
                    if (j0 + 1 < local_len) m1 = (score_to_sortable_u32(sc[j0 + 1]) == target_key);
                    if (j0 + 2 < local_len) m2 = (score_to_sortable_u32(sc[j0 + 2]) == target_key);
                    if (j0 + 3 < local_len) m3 = (score_to_sortable_u32(sc[j0 + 3]) == target_key);
                }
                const int my_cnt = int(m0) + int(m1) + int(m2) + int(m3);
                int w_incl = my_cnt;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int n = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
                    if (lane >= off) w_incl += n;
                }
                if (lane == 31) s_warp_cnt[warp] = w_incl;
                __syncthreads();
                int w_off = 0;
                int tot = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < warp) w_off += s_warp_cnt[w];
                    tot += s_warp_cnt[w];
                }
                int pos = cur_base + w_off + (w_incl - my_cnt);
                if (m0 && pos < topk) out_idx[pos++] = k_start + j0 + 0;
                if (m1 && pos < topk) out_idx[pos++] = k_start + j0 + 1;
                if (m2 && pos < topk) out_idx[pos++] = k_start + j0 + 2;
                if (m3 && pos < topk) out_idx[pos++] = k_start + j0 + 3;
                cur_base = min(topk, cur_base + tot);
                __syncthreads();
            }
            if (tid == 0) s_out_cnt = cur_base;
            __syncthreads();
        }
    }

    if (tid == 0) {
        topk_counts[m] = min(s_out_cnt, topk);
    }
}

// ============================================================================
// Block-2: StreamIndex Exact Linear-Time Radix Pair Top-K + Merge + Decode
// Strict total order: (key DESC, idx ASC). 100% Wave32-safe & CUDA/HIP portable.
// ============================================================================

struct StreamSelectSmem {
    uint32_t prefix;
    uint32_t mask;
    int32_t  rem_k;
    int32_t  out_cnt;
    int32_t  cut_bin;
    int32_t  tie_cnt;
    uint32_t min_k;
    int32_t  max_j;
};

// Selects the exact Top-`topk` pairs under (key DESC, idx ASC) using `for_each(body(k, j))`,
// keeping global (addrspace(1)) and shared/LDS (addrspace(3)) loops strictly separate so LLVM
// emits `global_load_b32` + `ds_load_b32` instead of generic `flat_load_b32`.
template <typename ForEachFn, typename EmitFn>
__device__ void block_radix_select_topk_pairs_foreach(
    int n_slots,
    int topk,
    uint32_t* s_hist,         // [DSA_IDX_HIST_BINS = 2048]
    StreamSelectSmem& st,
    ForEachFn&& for_each,
    EmitFn&& emit,
    bool compute_thresh,
    const uint32_t* out_k_for_thresh,
    const int32_t*  out_j_for_thresh,
    int* out_count,
    uint32_t* out_thresh_key,
    int32_t*  out_thresh_idx)
{
    const int tid = threadIdx.x;
    if (tid == 0) {
        st.prefix  = 0u;
        st.mask    = 0u;
        st.rem_k   = topk;
        st.out_cnt = 0;
        st.cut_bin = 0;
        st.tie_cnt = 0;
        st.min_k   = 0xFFFFFFFFu;
        st.max_j   = -1;
    }
    __syncthreads();

    if (topk <= 0 || n_slots <= 0) {
        if (tid == 0 && out_count) *out_count = 0;
        return;
    }

    // Key descending radix passes: 11 + 8 + 8 + 5 = 32 bits (all <= 2048 bins).
    constexpr int kKeyBins[4]  = {2048, 256, 256, 32};
    constexpr int kKeyShift[4] = {21,   13,  5,   0};
    constexpr uint32_t kKeyMask[4] = {0x7FFu, 0xFFu, 0xFFu, 0x1Fu};

    for (int pass = 0; pass < 4; ++pass) {
        if (st.rem_k <= 0) break;
        const int n_bins = kKeyBins[pass];
        const int shift  = kKeyShift[pass];
        const uint32_t bmask = kKeyMask[pass];

        for (int b = tid; b < n_bins; b += 256) s_hist[b] = 0u;
        __syncthreads();

        const uint32_t cur_prefix = st.prefix;
        const uint32_t cur_mask   = st.mask;
        for_each([&](uint32_t k, int32_t /*j*/) {
            if ((k & cur_mask) == cur_prefix) {
                atomicAdd(&s_hist[(k >> shift) & bmask], 1u);
            }
        });
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            const uint32_t target = static_cast<uint32_t>(st.rem_k);
            int cut = -1;
            for (int b = n_bins - 1; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (acc + c >= target) {
                    cut = b;
                    break;
                }
                acc += c;
            }
            if (cut < 0) {
                // All valid elements fit inside topk!
                st.cut_bin = -1;
                st.rem_k   = 0;
                st.tie_cnt = 0;
            } else {
                st.cut_bin = cut;
                st.rem_k  -= static_cast<int32_t>(acc);
                if (pass == 3) st.tie_cnt = static_cast<int32_t>(s_hist[cut]);
            }
        }
        __syncthreads();

        const int cut_bin = st.cut_bin;
        if (cut_bin < n_bins - 1) {
            for_each([&](uint32_t k, int32_t j) {
                if ((k & cur_mask) == cur_prefix &&
                    static_cast<int>((k >> shift) & bmask) > cut_bin) {
                    const int pos = atomicAdd(&st.out_cnt, 1);
                    if (pos < topk) emit(pos, k, j);
                }
            });
            __syncthreads();
        }

        if (cut_bin < 0) break;

        if (tid == 0) {
            st.prefix = cur_prefix | (static_cast<uint32_t>(cut_bin) << shift);
            st.mask   = cur_mask | (bmask << shift);
        }
        __syncthreads();
    }

    // Exact tie-breaking at target_key by ascending token index (3-pass radix: 11 + 10 + 11 = 32 bits).
    const int out0 = st.out_cnt;
    const int rem0 = st.rem_k;
    const int tie0 = st.tie_cnt;
    const uint32_t target_key = st.prefix;
    __syncthreads();
    if (out0 < topk && rem0 > 0) {
        const int need = topk - out0;
        if (tie0 <= need) {
            for_each([&](uint32_t k, int32_t j) {
                if (k == target_key) {
                    const int pos = atomicAdd(&st.out_cnt, 1);
                    if (pos < topk) emit(pos, k, j);
                }
            });
            __syncthreads();
        } else {
            if (tid == 0) {
                st.prefix = 0u;
                st.mask   = 0u;
            }
            __syncthreads();

            constexpr int kIdxBins[3]  = {2048, 1024, 2048};
            constexpr int kIdxShift[3] = {21,   11,   0};
            constexpr uint32_t kIdxMask[3] = {0x7FFu, 0x3FFu, 0x7FFu};

            for (int pass = 0; pass < 3; ++pass) {
                if (st.rem_k <= 0) break;
                const int n_bins = kIdxBins[pass];
                const int shift  = kIdxShift[pass];
                const uint32_t bmask = kIdxMask[pass];

                for (int b = tid; b < n_bins; b += 256) s_hist[b] = 0u;
                __syncthreads();

                const uint32_t cur_prefix = st.prefix;
                const uint32_t cur_mask   = st.mask;
                for_each([&](uint32_t k, int32_t j) {
                    if (k == target_key && ((static_cast<uint32_t>(j) & cur_mask) == cur_prefix)) {
                        atomicAdd(&s_hist[(static_cast<uint32_t>(j) >> shift) & bmask], 1u);
                    }
                });
                __syncthreads();

                if (tid == 0) {
                    uint32_t acc = 0u;
                    const uint32_t target = static_cast<uint32_t>(st.rem_k);
                    int cut = n_bins - 1;
                    for (int b = 0; b < n_bins; ++b) {
                        const uint32_t c = s_hist[b];
                        if (acc + c >= target) {
                            cut = b;
                            break;
                        }
                        acc += c;
                    }
                    st.cut_bin = cut;
                    st.rem_k  -= static_cast<int32_t>(acc);
                }
                __syncthreads();

                const int cut_bin = st.cut_bin;
                if (cut_bin > 0) {
                    for_each([&](uint32_t k, int32_t j) {
                        if (k == target_key &&
                            ((static_cast<uint32_t>(j) & cur_mask) == cur_prefix) &&
                            static_cast<int>((static_cast<uint32_t>(j) >> shift) & bmask) < cut_bin) {
                            const int pos = atomicAdd(&st.out_cnt, 1);
                            if (pos < topk) emit(pos, k, j);
                        }
                    });
                    __syncthreads();
                }

                if (tid == 0) {
                    st.prefix = cur_prefix | (static_cast<uint32_t>(cut_bin) << shift);
                    st.mask   = cur_mask | (bmask << shift);
                }
                __syncthreads();
            }

            const int out1 = st.out_cnt;
            const uint32_t target_idx = st.prefix;
            __syncthreads();
            if (out1 < topk) {
                for_each([&](uint32_t k, int32_t j) {
                    if (k == target_key && static_cast<uint32_t>(j) == target_idx) {
                        const int pos = atomicAdd(&st.out_cnt, 1);
                        if (pos < topk) emit(pos, k, j);
                    }
                });
                __syncthreads();
            }
        }
    }

    const int final_cnt = min(st.out_cnt, topk);
    if (tid == 0 && out_count) *out_count = final_cnt;

    if (compute_thresh && final_cnt == topk && out_k_for_thresh && out_j_for_thresh) {
        if (tid == 0) {
            st.min_k = 0xFFFFFFFFu;
            st.max_j = -1;
        }
        __syncthreads();
        uint32_t lm = 0xFFFFFFFFu;
        for (int i = tid; i < topk; i += 256) {
            const uint32_t kv = out_k_for_thresh[i];
            if (kv < lm) lm = kv;
        }
        if (lm != 0xFFFFFFFFu) atomicMin(&st.min_k, lm);
        __syncthreads();
        const uint32_t tk = st.min_k;
        int32_t lj = -1;
        for (int i = tid; i < topk; i += 256) {
            if (out_k_for_thresh[i] == tk && out_j_for_thresh[i] > lj) {
                lj = out_j_for_thresh[i];
            }
        }
        if (lj >= 0) atomicMax(&st.max_j, lj);
        __syncthreads();
        if (tid == 0) {
            if (out_thresh_key) *out_thresh_key = tk;
            if (out_thresh_idx) *out_thresh_idx = st.max_j;
        }
    }
}

template <typename GetKeyFn, typename GetIdxFn, typename EmitFn>
__device__ void block_radix_select_topk_pairs(
    int n_slots,
    int topk,
    uint32_t* s_hist,         // [DSA_IDX_HIST_BINS = 2048]
    StreamSelectSmem& st,
    GetKeyFn&& get_key,
    GetIdxFn&& get_idx,
    EmitFn&& emit,
    bool compute_thresh,
    const uint32_t* out_k_for_thresh,
    const int32_t*  out_j_for_thresh,
    int* out_count,
    uint32_t* out_thresh_key,
    int32_t*  out_thresh_idx)
{
    const int tid = threadIdx.x;
    auto for_each = [&](auto&& body) {
        for (int i = tid; i < n_slots; i += 256) {
            const int32_t j = get_idx(i);
            if (j < 0) continue;
            body(get_key(i), j);
        }
    };
    block_radix_select_topk_pairs_foreach(
        n_slots, topk, s_hist, st, for_each, emit,
        compute_thresh, out_k_for_thresh, out_j_for_thresh,
        out_count, out_thresh_key, out_thresh_idx);
}

// Prefill chunk-to-running exact Partition-Merge kernel (1 CTA per query row m in [0..sm-1]).
// Reads current chunk's Top-K (or all local_len scores when local_len <= topk) directly from
// d_scores_scratch (hot in Infinity Cache!), merges with running ping-pong slot `in_slot`,
// writes to `out_slot`, and on `is_last` emits final indices into `out_topk_idx` (zero aliasing!).
template <typename ScoreT>
__global__ __launch_bounds__(256)
void dsa_idx_stream_merge_chunk_t_kernel(
    const ScoreT* __restrict__ chunk_scores,
    const uint32_t* __restrict__ run_keys_in,
    const int32_t*  __restrict__ run_idx_in,
    const int32_t*  __restrict__ run_cnt_in,
    uint32_t* __restrict__ run_keys_out,
    int32_t*  __restrict__ run_idx_out,
    int32_t*  __restrict__ run_cnt_out,
    int32_t*  __restrict__ topk_idx,
    int32_t*  __restrict__ topk_counts,
    int past_len, int M, int topk, size_t score_stride,
    int k_start, int k_end,
    bool is_first, bool is_last,
    const int32_t* __restrict__ d_row_lens = nullptr)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int seq_len = (d_row_lens != nullptr) ? d_row_lens[m] : (past_len + m + 1);

    if (topk <= 0 || seq_len <= topk) {
        if (tid == 0) {
            const int cnt = (topk <= 0) ? 0 : seq_len;
            run_cnt_out[m] = cnt;
            if (is_last) topk_counts[m] = cnt;
        }
        return;
    }

    const size_t k_off = static_cast<size_t>(m) * static_cast<size_t>(topk);
    const ScoreT* sc = chunk_scores + static_cast<size_t>(m) * score_stride;
    const uint32_t* rk_in = run_keys_in + k_off;
    const int32_t*  rj_in = run_idx_in + k_off;
    uint32_t* rk_out = run_keys_out + k_off;
    int32_t*  rj_out = run_idx_out + k_off;
    int32_t*  tk_ptr = topk_idx + k_off;

    const int chunk_hi  = min(k_end, seq_len);
    const int local_len = (chunk_hi > k_start) ? (chunk_hi - k_start) : 0;
    const int run_n     = is_first ? 0 : max(0, min(run_cnt_in[m], topk));
    const int chk_n     = (local_len <= 0) ? 0 : min(local_len, topk);

    if (chk_n == 0) {
        for (int i = tid; i < run_n; i += 256) {
            rk_out[i] = rk_in[i];
            rj_out[i] = rj_in[i];
            if (is_last) tk_ptr[i] = rj_in[i];
        }
        if (tid == 0) {
            run_cnt_out[m] = run_n;
            if (is_last) topk_counts[m] = run_n;
        }
        return;
    }

    if (is_first || run_n == 0) {
        const bool direct_local = (local_len <= topk);
        for (int i = tid; i < chk_n; i += 256) {
            const int32_t gj = direct_local ? (k_start + i) : tk_ptr[i];
            const uint32_t kv = score_to_sortable_u32(sc[gj - k_start]);
            rk_out[i] = kv;
            rj_out[i] = gj;
            if (is_last && direct_local) tk_ptr[i] = gj;
        }
        if (tid == 0) {
            run_cnt_out[m] = chk_n;
            if (is_last) topk_counts[m] = chk_n;
        }
        return;
    }

    const int total_n = run_n + chk_n;
    const bool direct_local = (local_len <= topk);

    if (total_n <= topk) {
        for (int i = tid; i < run_n; i += 256) {
            rk_out[i] = rk_in[i];
            rj_out[i] = rj_in[i];
        }
        for (int i = tid; i < chk_n; i += 256) {
            const int32_t gj = direct_local ? (k_start + i) : tk_ptr[i];
            rk_out[run_n + i] = score_to_sortable_u32(sc[gj - k_start]);
            rj_out[run_n + i] = gj;
        }
        __syncthreads();
        if (is_last) {
            for (int i = tid; i < total_n; i += 256) tk_ptr[i] = rj_out[i];
        }
        if (tid == 0) {
            run_cnt_out[m] = total_n;
            if (is_last) topk_counts[m] = total_n;
        }
        return;
    }

    __shared__ uint32_t s_hist[DSA_IDX_HIST_BINS];
    __shared__ StreamSelectSmem s_st;
    __shared__ int s_out_cnt;

    auto get_idx = [&](int i) -> int32_t {
        if (i < run_n) return rj_in[i];
        const int ci = i - run_n;
        return direct_local ? (k_start + ci) : tk_ptr[ci];
    };
    auto get_key = [&](int i) -> uint32_t {
        if (i < run_n) return rk_in[i];
        const int ci = i - run_n;
        const int32_t gj = direct_local ? (k_start + ci) : tk_ptr[ci];
        return score_to_sortable_u32(sc[gj - k_start]);
    };
    auto emit = [&](int pos, uint32_t k, int32_t j) {
        rk_out[pos] = k;
        rj_out[pos] = j;
    };

    block_radix_select_topk_pairs(
        total_n, topk, s_hist, s_st, get_key, get_idx, emit,
        /*compute_thresh=*/false, nullptr, nullptr, &s_out_cnt, nullptr, nullptr);
    __syncthreads();

    const int final_cnt = s_out_cnt;
    if (is_last) {
        for (int i = tid; i < final_cnt; i += 256) tk_ptr[i] = rj_out[i];
    }
    if (tid == 0) {
        run_cnt_out[m] = final_cnt;
        if (is_last) topk_counts[m] = final_cnt;
    }
}

// Decode StreamIndex Kernel 1 (WHT-128 INT4, idx_h == 4, idx_d == 128, M <= 8):
//   - Grid: (P, 1) -> reads each idx_k row ONCE across all M query rows!
//   - ZERO global score buffer writes (eliminates 112 MiB write + 224 MiB read @ 4M!)
//   - Exact (key > thresh_key) || (key == thresh_key && j < thresh_idx) pruning -> lossless & O(1) even on all-zero ties!
//   - Static LDS <= 59,688 B (i4/fp8 @ M<=8) on HIP (< 64 KiB LDS) / <= 46,412 B on CUDA (< 48 KiB).
template <int FIXED_M, int BATCH_CAP>
__global__ __launch_bounds__(256)
void dsa_idx_stream_decode_i4_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    uint32_t* __restrict__ all_k,
    int32_t*  __restrict__ all_j,
    int past_len, int M, int topk,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 128;
    constexpr int H = 4;
    static_assert(BATCH_CAP >= 64, "BATCH_CAP must be >= 64 for kFlushTrig = BATCH_CAP - 32");
    constexpr size_t kEstLdsBytes =
        static_cast<size_t>(FIXED_M) * (static_cast<size_t>(H * D) * sizeof(float) +
                                        static_cast<size_t>(H) * sizeof(float) +
                                        static_cast<size_t>(BATCH_CAP) * (sizeof(uint32_t) + sizeof(int32_t)) +
                                        5ULL * sizeof(uint32_t)) +
        static_cast<size_t>(DSA_IDX_HIST_BINS) * sizeof(uint32_t) +
        sizeof(StreamSelectSmem) + 3ULL * sizeof(int32_t);
#if defined(__HIP_PLATFORM_AMD__)
    static_assert(kEstLdsBytes <= 65536ULL, "dsa_idx_stream_decode_i4_kernel exceeds 64 KiB HIP LDS");
#else
    static_assert(kEstLdsBytes <= 49152ULL, "dsa_idx_stream_decode_i4_kernel exceeds 48 KiB CUDA smem");
#endif
    if (topk <= 0) return;

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int max_seq = uniform_prefix_len ? (eff_past + 1) : (eff_past + M);
    if (max_seq <= topk) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;
    const int p    = blockIdx.x;
    const int P    = gridDim.x;

    const size_t stride_k   = static_cast<size_t>(topk);
    const size_t cta_offset = static_cast<size_t>(p) * static_cast<size_t>(M + 1) * stride_k;
    uint32_t* tmp_k = all_k + cta_offset + static_cast<size_t>(M) * stride_k;
    int32_t*  tmp_j = all_j + cta_offset + static_cast<size_t>(M) * stride_k;

    __shared__ alignas(16) float s_q[FIXED_M][H][D];
    __shared__ float    s_w[FIXED_M][H];
    __shared__ uint32_t s_batch_k[FIXED_M][BATCH_CAP];
    __shared__ int32_t  s_batch_j[FIXED_M][BATCH_CAP];
    __shared__ uint32_t s_hist[DSA_IDX_HIST_BINS];
    __shared__ StreamSelectSmem s_st;
    __shared__ int      s_batch_cnt[FIXED_M];
    __shared__ int      s_kept_cnt[FIXED_M];
    __shared__ uint32_t s_thresh_k[FIXED_M];
    __shared__ int32_t  s_thresh_j[FIXED_M];
    __shared__ int      s_thresh_on[FIXED_M];
    __shared__ int      s_out_cnt;
    __shared__ uint32_t s_new_tk;
    __shared__ int32_t  s_new_ti;

    const int tot_q = M * H * D;
    for (int i = tid; i < tot_q; i += 256) {
        const int m = i / (H * D);
        const int rem = i - m * (H * D);
        const int h = rem / D;
        const int d = rem - h * D;
        s_q[m][h][d] = iq[i];
    }
    if (tid < M * H) {
        const int m = tid / H;
        const int h = tid - m * H;
        s_w[m][h] = iw_scaled[tid];
    }
    if (tid < FIXED_M) {
        s_batch_cnt[tid] = 0;
        s_kept_cnt[tid]  = 0;
        s_thresh_k[tid]  = 0u;
        s_thresh_j[tid]  = -1;
        s_thresh_on[tid] = 0;
    }
    __syncthreads();

    auto flush_row = [&](int m) {
        const int n_b = s_batch_cnt[m];
        if (n_b <= 0) return;
        const int n_a = s_kept_cnt[m];
        uint32_t* kept_k = all_k + cta_offset + static_cast<size_t>(m) * stride_k;
        int32_t*  kept_j = all_j + cta_offset + static_cast<size_t>(m) * stride_k;

        if (n_a + n_b <= topk) {
            for (int i = tid; i < n_b; i += 256) {
                kept_k[n_a + i] = s_batch_k[m][i];
                kept_j[n_a + i] = s_batch_j[m][i];
            }
            __syncthreads();
            const int new_n = n_a + n_b;
            if (new_n == topk) {
                if (tid == 0) {
                    s_st.min_k = 0xFFFFFFFFu;
                    s_st.max_j = -1;
                }
                __syncthreads();
                uint32_t lm = 0xFFFFFFFFu;
                for (int i = tid; i < topk; i += 256) {
                    const uint32_t kv = kept_k[i];
                    if (kv < lm) lm = kv;
                }
                if (lm != 0xFFFFFFFFu) atomicMin(&s_st.min_k, lm);
                __syncthreads();
                const uint32_t tk = s_st.min_k;
                int32_t lj = -1;
                for (int i = tid; i < topk; i += 256) {
                    if (kept_k[i] == tk && kept_j[i] > lj) lj = kept_j[i];
                }
                if (lj >= 0) atomicMax(&s_st.max_j, lj);
                __syncthreads();
                if (tid == 0) {
                    s_thresh_k[m]  = tk;
                    s_thresh_j[m]  = s_st.max_j;
                    s_thresh_on[m] = 1;
                }
            }
            if (tid == 0) {
                s_kept_cnt[m]  = new_n;
                s_batch_cnt[m] = 0;
            }
            __syncthreads();
            return;
        }

        const int total_n = n_a + n_b;
        auto for_each_pair = [&](auto&& body) {
            for (int i = tid; i < n_a; i += 256) {
                const int32_t j = kept_j[i];
                if (j >= 0) body(kept_k[i], j);
            }
            for (int i = tid; i < n_b; i += 256) {
                const int32_t j = s_batch_j[m][i];
                if (j >= 0) body(s_batch_k[m][i], j);
            }
        };
        auto emit = [&](int pos, uint32_t k, int32_t j) {
            tmp_k[pos] = k;
            tmp_j[pos] = j;
        };
        block_radix_select_topk_pairs_foreach(
            total_n, topk, s_hist, s_st, for_each_pair, emit,
            /*compute_thresh=*/true, tmp_k, tmp_j, &s_out_cnt, &s_new_tk, &s_new_ti);
        __syncthreads();

        for (int i = tid; i < topk; i += 256) {
            kept_k[i] = tmp_k[i];
            kept_j[i] = tmp_j[i];
        }
        if (tid == 0) {
            s_kept_cnt[m]  = topk;
            s_batch_cnt[m] = 0;
            s_thresh_k[m]  = s_new_tk;
            s_thresh_j[m]  = s_new_ti;
            s_thresh_on[m] = 1;
        }
        __syncthreads();
    };

    const int p_begin = static_cast<int>((static_cast<int64_t>(max_seq) * p) / P);
    const int p_end   = static_cast<int>((static_cast<int64_t>(max_seq) * (p + 1)) / P);
    const size_t row_bytes = dsa_idx_k_row_bytes_i4(D);
    const int g_off = 64 + (lane >> 3) * 2;
    constexpr int kIterSteps = 4;                  // 4 * 8 warps = 32 keys per sync
    constexpr int kFlushTrig = BATCH_CAP - 32;

    for (int j_base = p_begin; j_base < p_end; j_base += 8 * kIterSteps) {
#pragma unroll
        for (int it = 0; it < kIterSteps; ++it) {
            const int j = j_base + it * 8 + warp;
            if (j < p_end) {
                const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
                uint16_t packed, h_sc;
                dev_memcpy(&packed, k_row + lane * 2, sizeof(uint16_t));
                dev_memcpy(&h_sc, k_row + g_off, sizeof(uint16_t));
                const float g_sc = nc_fp16_bits_to_f32(h_sc);
                const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
                const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
                const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
                const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;

                auto score_m = [&](int m) {
                    const int seq_len_m = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);
                    if (seq_len_m > topk && j < seq_len_m) {
                        const float4 q0 = *reinterpret_cast<const float4*>(&s_q[m][0][d0]);
                        const float4 q1 = *reinterpret_cast<const float4*>(&s_q[m][1][d0]);
                        const float4 q2 = *reinterpret_cast<const float4*>(&s_q[m][2][d0]);
                        const float4 q3 = *reinterpret_cast<const float4*>(&s_q[m][3][d0]);
                        float d_0 = warp_reduce_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
                        float d_1 = warp_reduce_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
                        float d_2 = warp_reduce_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
                        float d_3 = warp_reduce_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
                        if (lane == 0) {
                            const float total =
                                fmaf(s_w[m][0], fmaxf(0.0f, d_0),
                                fmaf(s_w[m][1], fmaxf(0.0f, d_1),
                                fmaf(s_w[m][2], fmaxf(0.0f, d_2),
                                     s_w[m][3] * fmaxf(0.0f, d_3))));
                            const uint32_t key = f32_to_sortable_u32(total);
                            const bool accept = (s_thresh_on[m] == 0) ||
                                                (key > s_thresh_k[m]) ||
                                                (key == s_thresh_k[m] && j < s_thresh_j[m]);
                            if (accept) {
                                const int bp = atomicAdd(&s_batch_cnt[m], 1);
                                s_batch_k[m][bp] = key;
                                s_batch_j[m][bp] = j;
                            }
                        }
                    }
                };
                if constexpr (FIXED_M <= 8) {
#pragma unroll
                    for (int m = 0; m < FIXED_M; ++m) {
                        if (m >= M) break;
                        score_m(m);
                    }
                } else {
#pragma unroll 1
                    for (int m = 0; m < FIXED_M; ++m) {
                        if (m >= M) break;
                        score_m(m);
                    }
                }
            }
        }
        __syncthreads();
        static_assert(FIXED_M <= 32, "need_flush_mask supports FIXED_M <= 32");
        uint32_t need_flush_mask = 0u;
#pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if ((m < M) && (s_batch_cnt[m] > kFlushTrig)) {
                need_flush_mask |= (1u << m);
            }
        }
        __syncthreads(); // all waves decide before any wave mutates s_batch_cnt in flush or next iter!
#pragma unroll 1
        for (int m = 0; m < FIXED_M; ++m) {
            if ((need_flush_mask & (1u << m)) != 0u) {
                flush_row(m);
            }
        }
    }

#pragma unroll 1
    for (int m = 0; m < FIXED_M; ++m) {
        if (m >= M) break;
        const int seq_len_m = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);
        if (seq_len_m <= topk) continue;
        if (s_batch_cnt[m] > 0) flush_row(m);
        const int kc = s_kept_cnt[m];
        uint32_t* kept_k = all_k + cta_offset + static_cast<size_t>(m) * stride_k;
        int32_t*  kept_j = all_j + cta_offset + static_cast<size_t>(m) * stride_k;
        for (int i = kc + tid; i < topk; i += 256) {
            kept_k[i] = 0u;
            kept_j[i] = -1;
        }
    }
}

// Decode StreamIndex Kernel 1 (FP8 E4M3, idx_h == 4, idx_d == 128, M <= 8).
template <int FIXED_M, int BATCH_CAP>
__global__ __launch_bounds__(256)
void dsa_idx_stream_decode_fp8_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    uint32_t* __restrict__ all_k,
    int32_t*  __restrict__ all_j,
    int past_len, int M, int topk,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 128;
    constexpr int H = 4;
    static_assert(BATCH_CAP >= 64, "BATCH_CAP must be >= 64 for kFlushTrig = BATCH_CAP - 32");
    constexpr size_t kEstLdsBytes =
        256ULL * sizeof(float) +
        static_cast<size_t>(FIXED_M) * (static_cast<size_t>(H * D) * sizeof(float) +
                                        static_cast<size_t>(H) * sizeof(float) +
                                        static_cast<size_t>(BATCH_CAP) * (sizeof(uint32_t) + sizeof(int32_t)) +
                                        5ULL * sizeof(uint32_t)) +
        static_cast<size_t>(DSA_IDX_HIST_BINS) * sizeof(uint32_t) +
        sizeof(StreamSelectSmem) + 3ULL * sizeof(int32_t);
#if defined(__HIP_PLATFORM_AMD__)
    static_assert(kEstLdsBytes <= 65536ULL, "dsa_idx_stream_decode_fp8_kernel exceeds 64 KiB HIP LDS");
#else
    static_assert(kEstLdsBytes <= 49152ULL, "dsa_idx_stream_decode_fp8_kernel exceeds 48 KiB CUDA smem");
#endif
    if (topk <= 0) return;

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int max_seq = uniform_prefix_len ? (eff_past + 1) : (eff_past + M);
    if (max_seq <= topk) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;
    const int p    = blockIdx.x;
    const int P    = gridDim.x;

    const size_t stride_k   = static_cast<size_t>(topk);
    const size_t cta_offset = static_cast<size_t>(p) * static_cast<size_t>(M + 1) * stride_k;
    uint32_t* tmp_k = all_k + cta_offset + static_cast<size_t>(M) * stride_k;
    int32_t*  tmp_j = all_j + cta_offset + static_cast<size_t>(M) * stride_k;

    __shared__ float s_fp8_lut[256];
    __shared__ alignas(16) float s_q[FIXED_M][H][D];
    __shared__ float    s_w[FIXED_M][H];
    __shared__ uint32_t s_batch_k[FIXED_M][BATCH_CAP];
    __shared__ int32_t  s_batch_j[FIXED_M][BATCH_CAP];
    __shared__ uint32_t s_hist[DSA_IDX_HIST_BINS];
    __shared__ StreamSelectSmem s_st;
    __shared__ int      s_batch_cnt[FIXED_M];
    __shared__ int      s_kept_cnt[FIXED_M];
    __shared__ uint32_t s_thresh_k[FIXED_M];
    __shared__ int32_t  s_thresh_j[FIXED_M];
    __shared__ int      s_thresh_on[FIXED_M];
    __shared__ int      s_out_cnt;
    __shared__ uint32_t s_new_tk;
    __shared__ int32_t  s_new_ti;

    s_fp8_lut[tid] = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>(tid));
    const int tot_q = M * H * D;
    for (int i = tid; i < tot_q; i += 256) {
        const int m = i / (H * D);
        const int rem = i - m * (H * D);
        const int h = rem / D;
        const int d = rem - h * D;
        s_q[m][h][d] = iq[i];
    }
    if (tid < M * H) {
        const int m = tid / H;
        const int h = tid - m * H;
        s_w[m][h] = iw_scaled[tid];
    }
    if (tid < FIXED_M) {
        s_batch_cnt[tid] = 0;
        s_kept_cnt[tid]  = 0;
        s_thresh_k[tid]  = 0u;
        s_thresh_j[tid]  = -1;
        s_thresh_on[tid] = 0;
    }
    __syncthreads();

    auto flush_row = [&](int m) {
        const int n_b = s_batch_cnt[m];
        if (n_b <= 0) return;
        const int n_a = s_kept_cnt[m];
        uint32_t* kept_k = all_k + cta_offset + static_cast<size_t>(m) * stride_k;
        int32_t*  kept_j = all_j + cta_offset + static_cast<size_t>(m) * stride_k;

        if (n_a + n_b <= topk) {
            for (int i = tid; i < n_b; i += 256) {
                kept_k[n_a + i] = s_batch_k[m][i];
                kept_j[n_a + i] = s_batch_j[m][i];
            }
            __syncthreads();
            const int new_n = n_a + n_b;
            if (new_n == topk) {
                if (tid == 0) {
                    s_st.min_k = 0xFFFFFFFFu;
                    s_st.max_j = -1;
                }
                __syncthreads();
                uint32_t lm = 0xFFFFFFFFu;
                for (int i = tid; i < topk; i += 256) {
                    const uint32_t kv = kept_k[i];
                    if (kv < lm) lm = kv;
                }
                if (lm != 0xFFFFFFFFu) atomicMin(&s_st.min_k, lm);
                __syncthreads();
                const uint32_t tk = s_st.min_k;
                int32_t lj = -1;
                for (int i = tid; i < topk; i += 256) {
                    if (kept_k[i] == tk && kept_j[i] > lj) lj = kept_j[i];
                }
                if (lj >= 0) atomicMax(&s_st.max_j, lj);
                __syncthreads();
                if (tid == 0) {
                    s_thresh_k[m]  = tk;
                    s_thresh_j[m]  = s_st.max_j;
                    s_thresh_on[m] = 1;
                }
            }
            if (tid == 0) {
                s_kept_cnt[m]  = new_n;
                s_batch_cnt[m] = 0;
            }
            __syncthreads();
            return;
        }

        const int total_n = n_a + n_b;
        auto for_each_pair = [&](auto&& body) {
            for (int i = tid; i < n_a; i += 256) {
                const int32_t j = kept_j[i];
                if (j >= 0) body(kept_k[i], j);
            }
            for (int i = tid; i < n_b; i += 256) {
                const int32_t j = s_batch_j[m][i];
                if (j >= 0) body(s_batch_k[m][i], j);
            }
        };
        auto emit = [&](int pos, uint32_t k, int32_t j) {
            tmp_k[pos] = k;
            tmp_j[pos] = j;
        };
        block_radix_select_topk_pairs_foreach(
            total_n, topk, s_hist, s_st, for_each_pair, emit,
            /*compute_thresh=*/true, tmp_k, tmp_j, &s_out_cnt, &s_new_tk, &s_new_ti);
        __syncthreads();

        for (int i = tid; i < topk; i += 256) {
            kept_k[i] = tmp_k[i];
            kept_j[i] = tmp_j[i];
        }
        if (tid == 0) {
            s_kept_cnt[m]  = topk;
            s_batch_cnt[m] = 0;
            s_thresh_k[m]  = s_new_tk;
            s_thresh_j[m]  = s_new_ti;
            s_thresh_on[m] = 1;
        }
        __syncthreads();
    };

    const int p_begin = static_cast<int>((static_cast<int64_t>(max_seq) * p) / P);
    const int p_end   = static_cast<int>((static_cast<int64_t>(max_seq) * (p + 1)) / P);
    const size_t row_bytes = dsa_idx_k_row_bytes(D);
    constexpr int kIterSteps = 4;
    constexpr int kFlushTrig = BATCH_CAP - 32;

    for (int j_base = p_begin; j_base < p_end; j_base += 8 * kIterSteps) {
#pragma unroll
        for (int it = 0; it < kIterSteps; ++it) {
            const int j = j_base + it * 8 + warp;
            if (j < p_end) {
                const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
                uint32_t packed;
                dev_memcpy(&packed, k_row + d0, sizeof(uint32_t));
                const float k0 = s_fp8_lut[packed & 0xFFu];
                const float k1 = s_fp8_lut[(packed >> 8) & 0xFFu];
                const float k2 = s_fp8_lut[(packed >> 16) & 0xFFu];
                const float k3 = s_fp8_lut[(packed >> 24) & 0xFFu];
                float k_scale;
                dev_memcpy(&k_scale, k_row + D, sizeof(float));

#pragma unroll
                for (int m = 0; m < FIXED_M; ++m) {
                    if (m >= M) break;
                    const int seq_len_m = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);
                    if (seq_len_m > topk && j < seq_len_m) {
                        const float4 q0 = *reinterpret_cast<const float4*>(&s_q[m][0][d0]);
                        const float4 q1 = *reinterpret_cast<const float4*>(&s_q[m][1][d0]);
                        const float4 q2 = *reinterpret_cast<const float4*>(&s_q[m][2][d0]);
                        const float4 q3 = *reinterpret_cast<const float4*>(&s_q[m][3][d0]);
                        float d_0 = warp_reduce_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
                        float d_1 = warp_reduce_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
                        float d_2 = warp_reduce_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
                        float d_3 = warp_reduce_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
                        if (lane == 0) {
                            const float total =
                                fmaf(s_w[m][0], fmaxf(0.0f, d_0 * k_scale),
                                fmaf(s_w[m][1], fmaxf(0.0f, d_1 * k_scale),
                                fmaf(s_w[m][2], fmaxf(0.0f, d_2 * k_scale),
                                     s_w[m][3] * fmaxf(0.0f, d_3 * k_scale))));
                            const uint32_t key = f32_to_sortable_u32(total);
                            const bool accept = (s_thresh_on[m] == 0) ||
                                                (key > s_thresh_k[m]) ||
                                                (key == s_thresh_k[m] && j < s_thresh_j[m]);
                            if (accept) {
                                const int bp = atomicAdd(&s_batch_cnt[m], 1);
                                s_batch_k[m][bp] = key;
                                s_batch_j[m][bp] = j;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        bool need_flush[FIXED_M];
#pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            need_flush[m] = (m < M) && (s_batch_cnt[m] > kFlushTrig);
        }
        __syncthreads(); // all waves decide before any wave mutates s_batch_cnt in flush or next iter!
#pragma unroll 1
        for (int m = 0; m < FIXED_M; ++m) {
            if (need_flush[m]) {
                flush_row(m);
            }
        }
    }

#pragma unroll 1
    for (int m = 0; m < FIXED_M; ++m) {
        if (m >= M) break;
        const int seq_len_m = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);
        if (seq_len_m <= topk) continue;
        if (s_batch_cnt[m] > 0) flush_row(m);
        const int kc = s_kept_cnt[m];
        uint32_t* kept_k = all_k + cta_offset + static_cast<size_t>(m) * stride_k;
        int32_t*  kept_j = all_j + cta_offset + static_cast<size_t>(m) * stride_k;
        for (int i = kc + tid; i < topk; i += 256) {
            kept_k[i] = 0u;
            kept_j[i] = -1;
        }
    }
}

// General StreamIndex Decode Kernel 1 (arbitrary idx_h, idx_d, M, FP8 or INT4).
__global__ __launch_bounds__(256)
void dsa_idx_stream_decode_general_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    uint32_t* __restrict__ all_k,
    int32_t*  __restrict__ all_j,
    int past_len, int M, int idx_h, int idx_d, int topk, bool idx_int4,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    if (topk <= 0) return;
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int max_seq = uniform_prefix_len ? (eff_past + 1) : (eff_past + M);
    if (max_seq <= topk) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p    = blockIdx.x;
    const int P    = gridDim.x;
    const size_t stride_k   = static_cast<size_t>(topk);
    const size_t cta_offset = static_cast<size_t>(p) * static_cast<size_t>(M + 1) * stride_k;
    uint32_t* tmp_k = all_k + cta_offset + static_cast<size_t>(M) * stride_k;
    int32_t*  tmp_j = all_j + cta_offset + static_cast<size_t>(M) * stride_k;
    const size_t row_bytes = idx_int4 ? dsa_idx_k_row_bytes_i4(idx_d) : dsa_idx_k_row_bytes(idx_d);

    constexpr int kBatchCap = 1024;
    constexpr int kIterSteps = 4;
    constexpr int kFlushTrig = kBatchCap - 32;

    __shared__ uint32_t s_batch_k[kBatchCap];
    __shared__ int32_t  s_batch_j[kBatchCap];
    __shared__ uint32_t s_hist[DSA_IDX_HIST_BINS];
    __shared__ StreamSelectSmem s_st;
    __shared__ int      s_batch_cnt;
    __shared__ int      s_kept_cnt;
    __shared__ uint32_t s_thresh_k;
    __shared__ int32_t  s_thresh_j;
    __shared__ int      s_thresh_on;
    __shared__ int      s_out_cnt;
    __shared__ uint32_t s_new_tk;
    __shared__ int32_t  s_new_ti;

    for (int m = 0; m < M; ++m) {
        const int seq_len_m = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);
        if (seq_len_m <= topk) continue;

        if (tid == 0) {
            s_batch_cnt = 0;
            s_kept_cnt  = 0;
            s_thresh_k  = 0u;
            s_thresh_j  = -1;
            s_thresh_on = 0;
        }
        __syncthreads();

        uint32_t* kept_k = all_k + cta_offset + static_cast<size_t>(m) * stride_k;
        int32_t*  kept_j = all_j + cta_offset + static_cast<size_t>(m) * stride_k;
        const float* q_m = iq + static_cast<size_t>(m) * static_cast<size_t>(idx_h) * static_cast<size_t>(idx_d);
        const float* w_m = iw_scaled + static_cast<size_t>(m) * static_cast<size_t>(idx_h);

        auto flush = [&]() {
            const int n_b = s_batch_cnt;
            if (n_b <= 0) return;
            const int n_a = s_kept_cnt;
            if (n_a + n_b <= topk) {
                for (int i = tid; i < n_b; i += 256) {
                    kept_k[n_a + i] = s_batch_k[i];
                    kept_j[n_a + i] = s_batch_j[i];
                }
                __syncthreads();
                const int new_n = n_a + n_b;
                if (new_n == topk) {
                    if (tid == 0) {
                        s_st.min_k = 0xFFFFFFFFu;
                        s_st.max_j = -1;
                    }
                    __syncthreads();
                    uint32_t lm = 0xFFFFFFFFu;
                    for (int i = tid; i < topk; i += 256) {
                        const uint32_t kv = kept_k[i];
                        if (kv < lm) lm = kv;
                    }
                    if (lm != 0xFFFFFFFFu) atomicMin(&s_st.min_k, lm);
                    __syncthreads();
                    const uint32_t tk = s_st.min_k;
                    int32_t lj = -1;
                    for (int i = tid; i < topk; i += 256) {
                        if (kept_k[i] == tk && kept_j[i] > lj) lj = kept_j[i];
                    }
                    if (lj >= 0) atomicMax(&s_st.max_j, lj);
                    __syncthreads();
                    if (tid == 0) {
                        s_thresh_k  = tk;
                        s_thresh_j  = s_st.max_j;
                        s_thresh_on = 1;
                    }
                }
                if (tid == 0) {
                    s_kept_cnt  = new_n;
                    s_batch_cnt = 0;
                }
                __syncthreads();
                return;
            }
            const int total_n = n_a + n_b;
            auto for_each_pair = [&](auto&& body) {
                for (int i = tid; i < n_a; i += 256) {
                    const int32_t j = kept_j[i];
                    if (j >= 0) body(kept_k[i], j);
                }
                for (int i = tid; i < n_b; i += 256) {
                    const int32_t j = s_batch_j[i];
                    if (j >= 0) body(s_batch_k[i], j);
                }
            };
            auto emit = [&](int pos, uint32_t k, int32_t j) {
                tmp_k[pos] = k;
                tmp_j[pos] = j;
            };
            block_radix_select_topk_pairs_foreach(
                total_n, topk, s_hist, s_st, for_each_pair, emit,
                /*compute_thresh=*/true, tmp_k, tmp_j, &s_out_cnt, &s_new_tk, &s_new_ti);
            __syncthreads();
            for (int i = tid; i < topk; i += 256) {
                kept_k[i] = tmp_k[i];
                kept_j[i] = tmp_j[i];
            }
            if (tid == 0) {
                s_kept_cnt  = topk;
                s_batch_cnt = 0;
                s_thresh_k  = s_new_tk;
                s_thresh_j  = s_new_ti;
                s_thresh_on = 1;
            }
            __syncthreads();
        };

        const int p_begin = static_cast<int>((static_cast<int64_t>(seq_len_m) * p) / P);
        const int p_end   = static_cast<int>((static_cast<int64_t>(seq_len_m) * (p + 1)) / P);

        for (int j_base = p_begin; j_base < p_end; j_base += 8 * kIterSteps) {
#pragma unroll
            for (int it = 0; it < kIterSteps; ++it) {
                const int j = j_base + it * 8 + warp;
                if (j < p_end) {
                    const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
                    float total = 0.0f;
                    if (idx_int4 && idx_d == 128) {
                        const int d0 = lane * 4;
                        const int g_off = 64 + (lane >> 3) * 2;
                        uint16_t packed, h_sc;
                        dev_memcpy(&packed, k_row + lane * 2, sizeof(uint16_t));
                        dev_memcpy(&h_sc, k_row + g_off, sizeof(uint16_t));
                        const float g_sc = nc_fp16_bits_to_f32(h_sc);
                        const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
                        const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
                        const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
                        const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;
                        for (int h = 0; h < idx_h; ++h) {
                            const float4 qh = *reinterpret_cast<const float4*>(q_m + static_cast<size_t>(h) * 128 + d0);
                            float dot = warp_reduce_sum(fmaf(qh.x, k0, fmaf(qh.y, k1, fmaf(qh.z, k2, qh.w * k3))));
                            if (lane == 0) total = fmaf(w_m[h], fmaxf(0.0f, dot), total);
                        }
                    } else {
                        float k_scale;
                        dev_memcpy(&k_scale, k_row + idx_d, sizeof(float));
                        for (int h = 0; h < idx_h; ++h) {
                            const float* q_h = q_m + static_cast<size_t>(h) * static_cast<size_t>(idx_d);
                            float dot = 0.0f;
                            for (int d = lane; d < idx_d; d += 32) {
                                dot = fmaf(q_h[d], nemochonk_fp8_e4m3fn_to_f32(k_row[d]), dot);
                            }
                            dot = warp_reduce_sum(dot);
                            if (lane == 0) total = fmaf(w_m[h], fmaxf(0.0f, dot * k_scale), total);
                        }
                    }
                    if (lane == 0) {
                        const uint32_t key = f32_to_sortable_u32(total);
                        const bool accept = (s_thresh_on == 0) ||
                                            (key > s_thresh_k) ||
                                            (key == s_thresh_k && j < s_thresh_j);
                        if (accept) {
                            const int bp = atomicAdd(&s_batch_cnt, 1);
                            s_batch_k[bp] = key;
                            s_batch_j[bp] = j;
                        }
                    }
                }
            }
            __syncthreads();
            const bool need_flush = (s_batch_cnt > kFlushTrig);
            __syncthreads(); // all waves decide before any wave mutates s_batch_cnt in flush or next iter!
            if (need_flush) flush();
        }
        if (s_batch_cnt > 0) flush();
        const int kc = s_kept_cnt;
        for (int i = kc + tid; i < topk; i += 256) {
            kept_k[i] = 0u;
            kept_j[i] = -1;
        }
        __syncthreads();
    }
}

// Decode StreamIndex Kernel 2: merges P partition Top-K lists into final exact d_topk_idx / d_topk_counts.
__global__ __launch_bounds__(256)
void dsa_idx_stream_decode_merge_kernel(
    const uint32_t* __restrict__ all_k,
    const int32_t*  __restrict__ all_j,
    int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ topk_counts,
    int past_len, int M, int topk, int P,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    bool uniform_prefix_len = false)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);

    if (topk <= 0 || seq_len <= topk) {
        if (tid == 0) topk_counts[m] = (topk <= 0) ? 0 : seq_len;
        return;
    }

    int32_t* out_idx = topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk);
    const size_t stride_k = static_cast<size_t>(topk);
    const size_t cta_stride = static_cast<size_t>(M + 1) * stride_k;
    const size_t row_off = static_cast<size_t>(m) * stride_k;

    if (P == 1) {
        const int32_t* pj = all_j + row_off;
        int cnt = 0;
        for (int i = 0; i < topk; ++i) {
            if (pj[i] >= 0) ++cnt;
        }
        for (int i = tid; i < topk; i += 256) {
            if (pj[i] >= 0) out_idx[i] = pj[i];
        }
        if (tid == 0) topk_counts[m] = cnt;
        return;
    }

    __shared__ uint32_t s_hist[DSA_IDX_HIST_BINS];
    __shared__ StreamSelectSmem s_st;
    __shared__ int s_out_cnt;

    const int max_seq = uniform_prefix_len ? (eff_past + 1) : (eff_past + M);
    // Bound each partition scan by min(topk, ceil(max_seq / P)) so short live contexts
    // (8K, 64K) under a large HIP-graph max_seq_len never scan 131,072 empty slots.
    const int per_p = min(topk, static_cast<int>((static_cast<int64_t>(max_seq) + P - 1) / P));
    const int n_slots = P * per_p;
    auto get_key = [&](int i) -> uint32_t {
        const int p = i / per_p;
        const int r = i - p * per_p;
        return all_k[static_cast<size_t>(p) * cta_stride + row_off + static_cast<size_t>(r)];
    };
    auto get_idx = [&](int i) -> int32_t {
        const int p = i / per_p;
        const int r = i - p * per_p;
        return all_j[static_cast<size_t>(p) * cta_stride + row_off + static_cast<size_t>(r)];
    };
    auto emit = [&](int pos, uint32_t /*k*/, int32_t j) {
        out_idx[pos] = j;
    };

    block_radix_select_topk_pairs(
        n_slots, topk, s_hist, s_st, get_key, get_idx, emit,
        /*compute_thresh=*/false, nullptr, nullptr, &s_out_cnt, nullptr, nullptr);
    if (tid == 0) {
        topk_counts[m] = min(s_out_cnt, topk);
    }
}

// ============================================================================
// Fast 16-Q-Head KV-Reuse + Split-KV FlashDecoding MQA Kernels (D = 256)
//   - Each 256-thread CTA (8 warps) processes up to 16 Q heads (2 heads/warp),
//     cooperatively loading & dequantizing 8 KV tokens into conflict-free LDS
//     [8][8][32] ONCE per tile -> up to 16x lower KV memory traffic & dequant!
//   - Split-KV across blockIdx.z (S = 1..64) saturates all 96 CUs for M=1..8!
// ============================================================================

template <bool SPLIT_KV>
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_fp8_d256_kvreuse_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_cache_bytes,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    int past_len, int M, int n_heads, int topk_cap, float scale, int num_splits,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const float* __restrict__ d_head_alpha = nullptr,
    const int32_t* __restrict__ d_row_lens = nullptr,
    const int32_t* __restrict__ d_prefix_lens = nullptr,
    const int32_t* __restrict__ d_slot_phys_base = nullptr,
    int kv_row_cap = 0)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 256;
    constexpr size_t ROW_BYTES = 528;

    const int m = blockIdx.x;
    const int q_grp = blockIdx.y;
    const int split_id = blockIdx.z;
    if (m >= M) return;

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int d0 = lane << 3;    // 0, 8, ..., 248
    const int grp = lane >> 4;   // 0 (0..127) or 1 (128..255)

    __shared__ float s_fp8_lut[256];
    __shared__ float s_k[8][8][32];
    __shared__ float s_v[8][8][32];
    __shared__ int s_valid[8];

    s_fp8_lut[tid] = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>(tid));
    __syncthreads();

    const int qh0 = q_grp * 16 + warp * 2;
    const int qh1 = qh0 + 1;
    const bool has_h0 = (qh0 < n_heads);
    const bool has_h1 = (qh1 < n_heads);

    float q0_0 = 0.f, q0_1 = 0.f, q0_2 = 0.f, q0_3 = 0.f, q0_4 = 0.f, q0_5 = 0.f, q0_6 = 0.f, q0_7 = 0.f;
    float q1_0 = 0.f, q1_1 = 0.f, q1_2 = 0.f, q1_3 = 0.f, q1_4 = 0.f, q1_5 = 0.f, q1_6 = 0.f, q1_7 = 0.f;
    if (has_h0) {
        const float s0 = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh0]) : scale;
        const size_t qb0 = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh0)) * D + static_cast<size_t>(d0);
        const float4 qa = *reinterpret_cast<const float4*>(q_in + qb0);
        const float4 qb = *reinterpret_cast<const float4*>(q_in + qb0 + 4);
        q0_0 = qa.x * s0; q0_1 = qa.y * s0; q0_2 = qa.z * s0; q0_3 = qa.w * s0;
        q0_4 = qb.x * s0; q0_5 = qb.y * s0; q0_6 = qb.z * s0; q0_7 = qb.w * s0;
    }
    if (has_h1) {
        const float s1 = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh1]) : scale;
        const size_t qb1 = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh1)) * D + static_cast<size_t>(d0);
        const float4 qa = *reinterpret_cast<const float4*>(q_in + qb1);
        const float4 qb = *reinterpret_cast<const float4*>(q_in + qb1 + 4);
        q1_0 = qa.x * s1; q1_1 = qa.y * s1; q1_2 = qa.z * s1; q1_3 = qa.w * s1;
        q1_4 = qb.x * s1; q1_5 = qb.y * s1; q1_6 = qb.z * s1; q1_7 = qb.w * s1;
    }

    const int seq_len = (d_row_lens != nullptr)
        ? d_row_lens[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m + 1);
    const bool use_remap = (d_slot_phys_base != nullptr && d_prefix_lens != nullptr);
    const int prefix_len_m = use_remap ? d_prefix_lens[m] : 0;
    const int slot_base_m  = use_remap ? d_slot_phys_base[m] : 0;
    const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);
    const int n_sel = use_sparse ? (topk_counts ? min(topk_counts[m], topk_cap) : topk_cap) : seq_len;
    const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap)) : nullptr;

    const int k_begin = SPLIT_KV ? static_cast<int>((static_cast<int64_t>(n_sel) * split_id) / num_splits) : 0;
    const int k_end   = SPLIT_KV ? static_cast<int>((static_cast<int64_t>(n_sel) * (split_id + 1)) / num_splits) : n_sel;

    float m0 = -FLT_MAX, l0 = 0.0f;
    float a0_0 = 0.f, a0_1 = 0.f, a0_2 = 0.f, a0_3 = 0.f, a0_4 = 0.f, a0_5 = 0.f, a0_6 = 0.f, a0_7 = 0.f;
    float m1 = -FLT_MAX, l1 = 0.0f;
    float a1_0 = 0.f, a1_1 = 0.f, a1_2 = 0.f, a1_3 = 0.f, a1_4 = 0.f, a1_5 = 0.f, a1_6 = 0.f, a1_7 = 0.f;

    for (int kb = k_begin; kb < k_end; kb += 8) {
        const int n_tile = min(8, k_end - kb);
        if (warp < n_tile) {
            const int p = use_sparse ? idx_row[kb + warp] : (kb + warp);
            const int phys_p = use_remap ? batch_logical_to_phys(p, prefix_len_m, slot_base_m) : p;
            const bool ok = (p >= 0 && p < seq_len && phys_p >= 0 && (kv_row_cap <= 0 || phys_p < kv_row_cap));
            if (lane == 0) s_valid[warp] = ok ? 1 : 0;
            if (ok) {
                const uint8_t* row = kv_cache_bytes + static_cast<size_t>(phys_p) * ROW_BYTES;
                uint2 k_raw, v_raw;
                dev_memcpy(&k_raw, row + d0, sizeof(uint2));
                dev_memcpy(&v_raw, row + 256 + d0, sizeof(uint2));
                float ks, vs;
                dev_memcpy(&ks, row + 512 + grp * 4, sizeof(float));
                dev_memcpy(&vs, row + 512 + 8 + grp * 4, sizeof(float));
                const uint8_t* kp = reinterpret_cast<const uint8_t*>(&k_raw);
                const uint8_t* vp = reinterpret_cast<const uint8_t*>(&v_raw);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_k[warp][i][lane] = s_fp8_lut[kp[i]] * ks;
                    s_v[warp][i][lane] = s_fp8_lut[vp[i]] * vs;
                }
            }
        }
        __syncthreads();

        if (has_h0 || has_h1) {
            for (int t = 0; t < n_tile; ++t) {
                if (!s_valid[t]) continue;
                const float k0 = s_k[t][0][lane], k1 = s_k[t][1][lane], k2 = s_k[t][2][lane], k3 = s_k[t][3][lane];
                const float k4 = s_k[t][4][lane], k5 = s_k[t][5][lane], k6 = s_k[t][6][lane], k7 = s_k[t][7][lane];
                const float v0 = s_v[t][0][lane], v1 = s_v[t][1][lane], v2 = s_v[t][2][lane], v3 = s_v[t][3][lane];
                const float v4 = s_v[t][4][lane], v5 = s_v[t][5][lane], v6 = s_v[t][6][lane], v7 = s_v[t][7][lane];

                if (has_h0) {
                    float p0 = fmaf(q0_0, k0, fmaf(q0_1, k1, fmaf(q0_2, k2, fmaf(q0_3, k3,
                               fmaf(q0_4, k4, fmaf(q0_5, k5, fmaf(q0_6, k6, q0_7 * k7)))))));
                    p0 = warp_allreduce_sum(p0);
                    const float mn = fmaxf(m0, p0);
                    const float al = (l0 > 0.0f) ? __expf(m0 - mn) : 0.0f;
                    const float pw = __expf(p0 - mn);
                    l0 = l0 * al + pw;
                    a0_0 = fmaf(pw, v0, a0_0 * al); a0_1 = fmaf(pw, v1, a0_1 * al);
                    a0_2 = fmaf(pw, v2, a0_2 * al); a0_3 = fmaf(pw, v3, a0_3 * al);
                    a0_4 = fmaf(pw, v4, a0_4 * al); a0_5 = fmaf(pw, v5, a0_5 * al);
                    a0_6 = fmaf(pw, v6, a0_6 * al); a0_7 = fmaf(pw, v7, a0_7 * al);
                    m0 = mn;
                }
                if (has_h1) {
                    float p1 = fmaf(q1_0, k0, fmaf(q1_1, k1, fmaf(q1_2, k2, fmaf(q1_3, k3,
                               fmaf(q1_4, k4, fmaf(q1_5, k5, fmaf(q1_6, k6, q1_7 * k7)))))));
                    p1 = warp_allreduce_sum(p1);
                    const float mn = fmaxf(m1, p1);
                    const float al = (l1 > 0.0f) ? __expf(m1 - mn) : 0.0f;
                    const float pw = __expf(p1 - mn);
                    l1 = l1 * al + pw;
                    a1_0 = fmaf(pw, v0, a1_0 * al); a1_1 = fmaf(pw, v1, a1_1 * al);
                    a1_2 = fmaf(pw, v2, a1_2 * al); a1_3 = fmaf(pw, v3, a1_3 * al);
                    a1_4 = fmaf(pw, v4, a1_4 * al); a1_5 = fmaf(pw, v5, a1_5 * al);
                    a1_6 = fmaf(pw, v6, a1_6 * al); a1_7 = fmaf(pw, v7, a1_7 * al);
                    m1 = mn;
                }
            }
        }
        __syncthreads();
    }

    if constexpr (!SPLIT_KV) {
        if (has_h0) {
            const float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh0) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a0_0 * inv, a0_1 * inv, a0_2 * inv, a0_3 * inv);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a0_4 * inv, a0_5 * inv, a0_6 * inv, a0_7 * inv);
        }
        if (has_h1) {
            const float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh1) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a1_0 * inv, a1_1 * inv, a1_2 * inv, a1_3 * inv);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a1_4 * inv, a1_5 * inv, a1_6 * inv, a1_7 * inv);
        }
    } else {
        if (has_h0) {
            const size_t slot = (static_cast<size_t>(m) * n_heads + qh0) * static_cast<size_t>(num_splits) + split_id;
            if (lane == 0) { split_m[slot] = m0; split_l[slot] = l0; }
            float* dst = split_o + slot * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a0_0, a0_1, a0_2, a0_3);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a0_4, a0_5, a0_6, a0_7);
        }
        if (has_h1) {
            const size_t slot = (static_cast<size_t>(m) * n_heads + qh1) * static_cast<size_t>(num_splits) + split_id;
            if (lane == 0) { split_m[slot] = m1; split_l[slot] = l1; }
            float* dst = split_o + slot * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a1_0, a1_1, a1_2, a1_3);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a1_4, a1_5, a1_6, a1_7);
        }
    }
}

// FlashAttention-2 16x16x16 WMMA / m16n8k16 MMA replacement for dsa_sparse_mqa_k4v2_d256_kvreuse_kernel.
// - 1 token x 16 Q heads per CTA (zero cross-token assumption -> exact even for disjoint top-2048 indices!).
// - TK = 128 keys/iter (8 warps x 16 keys), 0 s_k LDS, 0 ds_bpermute for QK^T, 128x fewer rescales & exp!
// - 20.75 KiB total LDS (union s_scores / s_vt) -> up to 3 CTAs/CU on RDNA3, 4+ CTAs/SM on CUDA!
// - Exact K4V2 240 B/row unpack: K4 via 0x6400 half2 trick ((nib - 8) * ks), V2 via 4-entry half LUT.
// - Portable HIP (gfx11/gfx12) + CUDA (sm_80+). Gated behind NEFON_DSA_MQA_WMMA (default 1).
#if (defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA) || (!defined(__HIP_PLATFORM_AMD__) && defined(__CUDACC__))
#define NEFON_HAS_DSA_MQA_FA2 1
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_k4v2_d256_wmma_fa2_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_cache_bytes,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    int past_len, int M, int n_heads, int topk_cap, float scale,
    const int32_t* __restrict__ d_past_len = nullptr,
    const float* __restrict__ d_head_alpha = nullptr,
    const int32_t* __restrict__ d_row_lens = nullptr,
    const int32_t* __restrict__ d_prefix_lens = nullptr,
    const int32_t* __restrict__ d_slot_phys_base = nullptr,
    int kv_row_cap = 0)
{
#if (defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
    constexpr int D = 256;
    constexpr int TK = 128;
    constexpr size_t ROW_BYTES = 240;

    const int m = static_cast<int>(blockIdx.x);
    const int q_grp = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int q_base_h = q_grp * 16;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    __shared__ alignas(16) half s_q[16][D];      //  8,192 B
    __shared__ alignas(16) half s_p[16][TK];     //  4,096 B
    __shared__ alignas(16) union {
        float s_scores[16][TK];      //  8,192 B
        half  s_vt[8][32][16];       //  8,192 B
    } u_buf;
    __shared__ int32_t s_pos[TK];                //    512 B
    __shared__ float   s_m[16];                  //     64 B
    __shared__ float   s_l[16];                  //     64 B
    __shared__ float   s_alpha[16];              //     64 B
    __shared__ float   s_qscale[16];             //     64 B (total = 21,248 B = 20.75 KiB!)

    // 1. Scale Q[m, q_base_h..+15, 0..255] to FP16 max ~16.0 (fold q_sc * scale into post-WMMA scores!)
    for (int h_loc = warp; h_loc < 16; h_loc += 8) {
        const int qh = q_base_h + h_loc;
        if (qh < n_heads) {
            const float* qp = q_in + (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh)) * D;
            const float4 q0 = *reinterpret_cast<const float4*>(qp + (lane << 3));
            const float4 q1 = *reinterpret_cast<const float4*>(qp + (lane << 3) + 4);
            float am = fmaxf(
                fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            am = warp_allreduce_max(am);
            const float q_sc = (am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
            const float inv_q = 1.0f / q_sc;
            const half2 h0 = __floats2half2_rn(q0.x * inv_q, q0.y * inv_q);
            const half2 h1 = __floats2half2_rn(q0.z * inv_q, q0.w * inv_q);
            const half2 h2 = __floats2half2_rn(q1.x * inv_q, q1.y * inv_q);
            const half2 h3 = __floats2half2_rn(q1.z * inv_q, q1.w * inv_q);
            uint4 u4;
            u4.x = *reinterpret_cast<const uint32_t*>(&h0);
            u4.y = *reinterpret_cast<const uint32_t*>(&h1);
            u4.z = *reinterpret_cast<const uint32_t*>(&h2);
            u4.w = *reinterpret_cast<const uint32_t*>(&h3);
            *reinterpret_cast<uint4*>(&s_q[h_loc][lane << 3]) = u4;
            if (lane == 0) {
                const float eff_scale = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh]) : scale;
                s_qscale[h_loc] = q_sc * eff_scale;
                s_m[h_loc] = -FLT_MAX;
                s_l[h_loc] = 0.0f;
            }
        } else {
            *reinterpret_cast<uint4*>(&s_q[h_loc][lane << 3]) = make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0) {
                s_qscale[h_loc] = 0.0f;
                s_m[h_loc] = -FLT_MAX;
                s_l[h_loc] = 0.0f;
            }
        }
    }
    __syncthreads();

    const int seq_len = (d_row_lens != nullptr)
        ? d_row_lens[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m + 1);
    const bool use_remap = (d_slot_phys_base != nullptr && d_prefix_lens != nullptr);
    const int prefix_len_m = use_remap ? d_prefix_lens[m] : 0;
    const int slot_base_m  = use_remap ? d_slot_phys_base[m] : 0;
    const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);
    const int n_sel = use_sparse ? (topk_counts ? min(topk_counts[m], topk_cap) : topk_cap) : seq_len;
    const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap)) : nullptr;

    const half2 h2_1032 = __float2half2_rn(1032.0f);

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    hf::wmma_fv8_t o_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hf::wmma_fv8_t o_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto unpack8_k4_h2 = [&](uint32_t u, half2* out4, half2 ks_h2) {
        uint32_t b0 = 0x64006400u | ( u        & 0x000Fu) | ((u & 0x00F0u) << 12);
        uint32_t b1 = 0x64006400u | ((u >>  8) & 0x000Fu) | (((u >>  8) & 0x00F0u) << 12);
        uint32_t b2 = 0x64006400u | ((u >> 16) & 0x000Fu) | (((u >> 16) & 0x00F0u) << 12);
        uint32_t b3 = 0x64006400u | ((u >> 24) & 0x000Fu) | (((u >> 24) & 0x00F0u) << 12);
        out4[0] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&b0), h2_1032), ks_h2);
        out4[1] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&b1), h2_1032), ks_h2);
        out4[2] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&b2), h2_1032), ks_h2);
        out4[3] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&b3), h2_1032), ks_h2);
    };
#else
    float o_acc[2][2][4] = {}; // [dh: 0..1][nh: 0..1][d0..d3]
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;
    auto unpack_k4_byte_h2 = [&](uint32_t byte_val, half2 ks_h2) -> uint32_t {
        const uint32_t b = 0x64006400u | (byte_val & 0x000Fu) | ((byte_val & 0x00F0u) << 12);
        const half2 r = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&b), h2_1032), ks_h2);
        return *reinterpret_cast<const uint32_t*>(&r);
    };
#endif

    for (int kb = 0; kb < n_sel; kb += TK) {
        // Phase A: Resolve key positions & compute QK^T [16, 128] (0 s_k LDS, 0 ds_bpermute!)
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        const int t_loc = (warp << 4) + l16;
        const int k_idx = kb + t_loc;
        int32_t p = -1;
        if (k_idx < n_sel) {
            const int32_t raw_p = use_sparse ? idx_row[k_idx] : k_idx;
            if (raw_p >= 0 && raw_p < seq_len) {
                const int32_t phys_p = use_remap ? batch_logical_to_phys(raw_p, prefix_len_m, slot_base_m) : raw_p;
                if (phys_p >= 0 && (kv_row_cap <= 0 || phys_p < kv_row_cap)) p = phys_p;
            }
        }
        if (hi == 0) s_pos[t_loc] = p;
        const bool k_valid = (p >= 0);
        const size_t k_off = k_valid ? (static_cast<size_t>(p) * ROW_BYTES) : 0ULL;

        half2 ks_h2[8] = {};
        uint4 my_vs_u4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 my_vz_u4 = make_uint4(0u, 0u, 0u, 0u);
        if (k_valid) {
            const uint4 sc_u4 = __ldg(reinterpret_cast<const uint4*>(kv_cache_bytes + k_off + 192));
            my_vs_u4 = __ldg(reinterpret_cast<const uint4*>(kv_cache_bytes + k_off + 208));
            my_vz_u4 = __ldg(reinterpret_cast<const uint4*>(kv_cache_bytes + k_off + 224));
            const uint32_t words[4] = {sc_u4.x, sc_u4.y, sc_u4.z, sc_u4.w};
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const uint32_t sl = words[w4] & 0xFFFFu;
                const uint32_t sh = words[w4] >> 16;
                const uint32_t pl = sl | (sl << 16);
                const uint32_t ph = sh | (sh << 16);
                ks_h2[w4 * 2 + 0] = *reinterpret_cast<const half2*>(&pl);
                ks_h2[w4 * 2 + 1] = *reinterpret_cast<const half2*>(&ph);
            }
        }

        hf::wmma_fv8_t s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const half2 sc = ks_h2[ks >> 1];
            hf::wmma_hv_t k_hv;
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
            uint32_t pk = 0u;
            if (k_valid) pk = __ldg(reinterpret_cast<const uint32_t*>(kv_cache_bytes + k_off + (ks << 3) + (hi << 2)));
            half2 tmp4[4];
            unpack8_k4_h2(pk, tmp4, sc);
            k_hv = *reinterpret_cast<const hf::wmma_hv_t*>(tmp4);
#else
            uint2 pk = make_uint2(0u, 0u);
            if (k_valid) pk = __ldg(reinterpret_cast<const uint2*>(kv_cache_bytes + k_off + (ks << 3)));
            half2 tmp8[8];
            unpack8_k4_h2(pk.x, tmp8, sc);
            unpack8_k4_h2(pk.y, tmp8 + 4, sc);
            k_hv = *reinterpret_cast<const hf::wmma_hv_t*>(tmp8);
#endif
            s_acc = hf::wmma_f16_f32_16x16x16(hf::ld_wmma_hv(&s_q[l16][ks << 4], hi), k_hv, s_acc);
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h_loc = hf::wmma_acc_row(i, hi);
            u_buf.s_scores[h_loc][t_loc] = k_valid ? (s_acc[i] * s_qscale[h_loc]) : -1e30f;
        }
#else
        if (lane < 16) {
            const int t_loc = (warp << 4) + lane;
            const int k_idx = kb + t_loc;
            int32_t p = -1;
            if (k_idx < n_sel) {
                const int32_t raw_p = use_sparse ? idx_row[k_idx] : k_idx;
                if (raw_p >= 0 && raw_p < seq_len) {
                    const int32_t phys_p = use_remap ? batch_logical_to_phys(raw_p, prefix_len_m, slot_base_m) : raw_p;
                    if (phys_p >= 0 && (kv_row_cap <= 0 || phys_p < kv_row_cap)) p = phys_p;
                }
            }
            s_pos[t_loc] = p;
        }
        __syncwarp();
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const int t_key = (warp << 4) + (nh << 3) + gid;
            const int32_t p = s_pos[t_key];
            const bool k_valid = (p >= 0);
            const size_t k_off = k_valid ? (static_cast<size_t>(p) * ROW_BYTES) : 0ULL;
            half2 ks_h2[8] = {};
            if (k_valid) {
                const uint4 sc_u4 = __ldg(reinterpret_cast<const uint4*>(kv_cache_bytes + k_off + 192));
                const uint32_t words[4] = {sc_u4.x, sc_u4.y, sc_u4.z, sc_u4.w};
#pragma unroll
                for (int w4 = 0; w4 < 4; ++w4) {
                    const uint32_t sl = words[w4] & 0xFFFFu, sh = words[w4] >> 16;
                    const uint32_t pl = sl | (sl << 16), ph = sh | (sh << 16);
                    ks_h2[w4 * 2 + 0] = *reinterpret_cast<const half2*>(&pl);
                    ks_h2[w4 * 2 + 1] = *reinterpret_cast<const half2*>(&ph);
                }
            }
            float sd[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const half2 sc = ks_h2[ks >> 1];
                uint32_t b0 = 0u, b1 = 0u;
                if (k_valid) {
                    b0 = unpack_k4_byte_h2(__ldg(kv_cache_bytes + k_off + ks * 8 + tid4), sc);
                    b1 = unpack_k4_byte_h2(__ldg(kv_cache_bytes + k_off + ks * 8 + 4 + tid4), sc);
                }
                const int d_off = ks << 4;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][d_off + tid4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][d_off + tid4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[gid][d_off + tid4 * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][d_off + tid4 * 2 + 8]);
                hf::mma_m16n8k16_f32_f16(sd[0], sd[1], sd[2], sd[3], a0, a1, a2, a3, b0, b1);
            }
            const int t0 = (warp << 4) + (nh << 3) + tid4 * 2;
            const int t1 = t0 + 1;
            const bool v0 = (s_pos[t0] >= 0);
            const bool v1 = (s_pos[t1] >= 0);
            u_buf.s_scores[gid][t0]     = v0 ? (sd[0] * s_qscale[gid])     : -1e30f;
            u_buf.s_scores[gid][t1]     = v1 ? (sd[1] * s_qscale[gid])     : -1e30f;
            u_buf.s_scores[gid + 8][t0] = v0 ? (sd[2] * s_qscale[gid + 8]) : -1e30f;
            u_buf.s_scores[gid + 8][t1] = v1 ? (sd[3] * s_qscale[gid + 8]) : -1e30f;
        }
#endif
        __syncthreads(); // Barrier #1: s_scores & s_pos ready

        // Phase B: Online softmax once per TK=128 tile (8 warps x 2 rows/warp = 16 rows)
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = warp * 2 + ri;
            const float x0 = u_buf.s_scores[r][lane];
            const float x1 = u_buf.s_scores[r][lane + 32];
            const float x2 = u_buf.s_scores[r][lane + 64];
            const float x3 = u_buf.s_scores[r][lane + 96];
            float m_tile = warp_allreduce_max(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)));
            if (m_tile <= -1e29f) {
                s_p[r][lane]      = __float2half_rn(0.0f);
                s_p[r][lane + 32] = __float2half_rn(0.0f);
                s_p[r][lane + 64] = __float2half_rn(0.0f);
                s_p[r][lane + 96] = __float2half_rn(0.0f);
                if (lane == 0) s_alpha[r] = 1.0f;
            } else {
                const float m_prev = s_m[r];
                const float l_prev = s_l[r];
                const float m_new  = fmaxf(m_prev, m_tile);
                const float alpha  = (l_prev > 0.0f) ? __expf(m_prev - m_new) : 0.0f;
                const float p0 = (x0 > -1e29f) ? __expf(x0 - m_new) : 0.0f;
                const float p1 = (x1 > -1e29f) ? __expf(x1 - m_new) : 0.0f;
                const float p2 = (x2 > -1e29f) ? __expf(x2 - m_new) : 0.0f;
                const float p3 = (x3 > -1e29f) ? __expf(x3 - m_new) : 0.0f;
                const float l_tile = warp_allreduce_sum(p0 + p1 + p2 + p3);
                s_p[r][lane]      = __float2half_rn(p0);
                s_p[r][lane + 32] = __float2half_rn(p1);
                s_p[r][lane + 64] = __float2half_rn(p2);
                s_p[r][lane + 96] = __float2half_rn(p3);
                if (lane == 0) {
                    s_m[r] = m_new;
                    s_l[r] = l_prev * alpha + l_tile;
                    s_alpha[r] = alpha;
                }
            }
        }
        __syncthreads(); // Barrier #2: s_p & s_alpha ready; safe to reuse u_buf as s_vt

        // Phase C: Rescale O_acc (once per 128 keys!) + PV [16, 128] @ [128, 256]
        // Warp w owns output group w (32 dims = w*32 .. w*32+31, exact V2 group-32 = 12 B/key!)
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float al = s_alpha[hf::wmma_acc_row(i, hi)];
            o_acc0[i] *= al;
            o_acc1[i] *= al;
        }
#else
        const float al_lo = s_alpha[gid];
        const float al_hi = s_alpha[gid + 8];
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                o_acc[dh][nh][0] *= al_lo; o_acc[dh][nh][1] *= al_lo;
                o_acc[dh][nh][2] *= al_hi; o_acc[dh][nh][3] *= al_hi;
            }
        }
#endif

        // 8 sub-tiles of 16 keys; warp w owns u_buf.s_vt[warp] exclusively (0 CTA barriers inside!).
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        auto extract_u16_u4 = [](const uint4& v, int idx) -> uint16_t {
            const uint32_t word = (idx < 4) ? ((idx < 2) ? v.x : v.y) : ((idx < 6) ? v.z : v.w);
            return static_cast<uint16_t>((idx & 1) ? (word >> 16) : (word & 0xFFFFu));
        };
        const uint16_t my_vs_cached = extract_u16_u4(my_vs_u4, warp);
        const uint16_t my_vz_cached = extract_u16_u4(my_vz_u4, warp);
#endif
        for (int sub = 0; sub < 8; ++sub) {
            const int t0 = sub * 16;
            const int32_t p = (hi == 0) ? s_pos[t0 + l16] : -1;
            const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, p >= 0);
            if (vmask == 0u) continue;

            if (hi == 0) {
                if (p >= 0) {
                    const uint8_t* v_row = kv_cache_bytes + static_cast<size_t>(p) * ROW_BYTES;
                    const uint2 v_raw = __ldg(reinterpret_cast<const uint2*>(v_row + 128 + warp * 8));
                    uint16_t vs_bits, vz_bits;
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
                    if (sub == warp) {
                        vs_bits = my_vs_cached;
                        vz_bits = my_vz_cached;
                    } else {
                        vs_bits = __ldg(reinterpret_cast<const uint16_t*>(v_row + 208 + warp * 2));
                        vz_bits = __ldg(reinterpret_cast<const uint16_t*>(v_row + 224 + warp * 2));
                    }
#else
                    vs_bits = __ldg(reinterpret_cast<const uint16_t*>(v_row + 208 + warp * 2));
                    vz_bits = __ldg(reinterpret_cast<const uint16_t*>(v_row + 224 + warp * 2));
#endif
                    const float vs = nc_fp16_bits_to_f32(vs_bits);
                    const float vz = nc_fp16_bits_to_f32(vz_bits);
                    const half v_lut[4] = {
                        __float2half_rn(vz),
                        __float2half_rn(fmaf(1.0f, vs, vz)),
                        __float2half_rn(fmaf(2.0f, vs, vz)),
                        __float2half_rn(fmaf(3.0f, vs, vz))
                    };
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        u_buf.s_vt[warp][i][l16]      = v_lut[(v_raw.x >> (i * 2)) & 3u];
                        u_buf.s_vt[warp][16 + i][l16] = v_lut[(v_raw.y >> (i * 2)) & 3u];
                    }
                } else {
                    const half hz = __float2half_rn(0.0f);
#pragma unroll
                    for (int i = 0; i < 32; ++i) u_buf.s_vt[warp][i][l16] = hz;
                }
            }
            __syncwarp();

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
            const hf::wmma_hv_t p_hv = hf::ld_wmma_hv(&s_p[l16][t0], hi);
            o_acc0 = hf::wmma_f16_f32_16x16x16(p_hv, hf::ld_wmma_hv(&u_buf.s_vt[warp][l16][0], hi), o_acc0);
            o_acc1 = hf::wmma_f16_f32_16x16x16(p_hv, hf::ld_wmma_hv(&u_buf.s_vt[warp][16 + l16][0], hi), o_acc1);
#else
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][t0 + tid4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][t0 + tid4 * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][t0 + tid4 * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][t0 + tid4 * 2 + 8]);
#pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
                for (int nh = 0; nh < 2; ++nh) {
                    const int d_loc = dh * 16 + nh * 8 + gid;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u_buf.s_vt[warp][d_loc][tid4 * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u_buf.s_vt[warp][d_loc][tid4 * 2 + 8]);
                    hf::mma_m16n8k16_f32_f16(
                        o_acc[dh][nh][0], o_acc[dh][nh][1], o_acc[dh][nh][2], o_acc[dh][nh][3],
                        a0, a1, a2, a3, b0, b1);
                }
            }
#endif
            __syncwarp();
        }

        if (kb + TK < n_sel) {
            __syncthreads(); // Barrier #3: u_buf.s_vt reads complete before next s_scores write
        }
    }

    // Store normalized FP32 output
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h_loc = hf::wmma_acc_row(i, hi);
        const int qh = q_base_h + h_loc;
        if (qh < n_heads) {
            const float inv = (s_l[h_loc] > 0.0f) ? (1.0f / s_l[h_loc]) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh) * D + warp * 32 + l16;
            dst[0]  = o_acc0[i] * inv;
            dst[16] = o_acc1[i] * inv;
        }
    }
#else
    const int qh_lo = q_base_h + gid;
    const int qh_hi = q_base_h + gid + 8;
    const float inv_lo = (s_l[gid] > 0.0f) ? (1.0f / s_l[gid]) : 0.0f;
    const float inv_hi = (s_l[gid + 8] > 0.0f) ? (1.0f / s_l[gid + 8]) : 0.0f;
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const int d_out = warp * 32 + dh * 16 + nh * 8 + tid4 * 2;
            if (qh_lo < n_heads) {
                float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh_lo) * D + d_out;
                dst[0] = o_acc[dh][nh][0] * inv_lo;
                dst[1] = o_acc[dh][nh][1] * inv_lo;
            }
            if (qh_hi < n_heads) {
                float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh_hi) * D + d_out;
                dst[0] = o_acc[dh][nh][2] * inv_hi;
                dst[1] = o_acc[dh][nh][3] * inv_hi;
            }
        }
    }
#endif
#else
    (void)q_in; (void)kv_cache_bytes; (void)topk_idx; (void)topk_counts;
    (void)out_f32; (void)past_len; (void)M; (void)n_heads; (void)topk_cap;
    (void)scale; (void)d_past_len; (void)d_head_alpha;
    (void)d_row_lens; (void)d_prefix_lens; (void)d_slot_phys_base; (void)kv_row_cap;
#endif
}
#else
#define NEFON_HAS_DSA_MQA_FA2 0
#endif

// Runtime capability gate for WMMA / Ampere+ MMA kernels (always true on HIP gfx11/gfx12).
inline bool nefon_gpu_supports_tensor_f16() noexcept {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    return true;
#elif !defined(__HIP_PLATFORM_AMD__) && defined(__CUDACC__)
    static int g_cc[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (g_cc[dev] == 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            g_cc[dev] = (maj >= 8) ? 1 : -1;
        } else {
            g_cc[dev] = -1;
        }
    }
    return g_cc[dev] > 0;
#else
    return false;
#endif
}

template <bool SPLIT_KV>
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_k4v2_d256_kvreuse_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_cache_bytes,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    int past_len, int M, int n_heads, int topk_cap, float scale, int num_splits,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const float* __restrict__ d_head_alpha = nullptr,
    const int32_t* __restrict__ d_row_lens = nullptr,
    const int32_t* __restrict__ d_prefix_lens = nullptr,
    const int32_t* __restrict__ d_slot_phys_base = nullptr,
    int kv_row_cap = 0)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 256;
    constexpr size_t ROW_BYTES = 240;

    const int m = blockIdx.x;
    const int q_grp = blockIdx.y;
    const int split_id = blockIdx.z;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 3;
    const int grp = lane >> 2; // 0..7 (exact group-32)

    __shared__ float s_k[8][8][32];
    __shared__ float s_v[8][8][32];
    __shared__ int s_valid[8];

    const int qh0 = q_grp * 16 + warp * 2;
    const int qh1 = qh0 + 1;
    const bool has_h0 = (qh0 < n_heads);
    const bool has_h1 = (qh1 < n_heads);

    float q0_0 = 0.f, q0_1 = 0.f, q0_2 = 0.f, q0_3 = 0.f, q0_4 = 0.f, q0_5 = 0.f, q0_6 = 0.f, q0_7 = 0.f;
    float q1_0 = 0.f, q1_1 = 0.f, q1_2 = 0.f, q1_3 = 0.f, q1_4 = 0.f, q1_5 = 0.f, q1_6 = 0.f, q1_7 = 0.f;
    if (has_h0) {
        const float s0 = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh0]) : scale;
        const size_t qb0 = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh0)) * D + static_cast<size_t>(d0);
        const float4 qa = *reinterpret_cast<const float4*>(q_in + qb0);
        const float4 qb = *reinterpret_cast<const float4*>(q_in + qb0 + 4);
        q0_0 = qa.x * s0; q0_1 = qa.y * s0; q0_2 = qa.z * s0; q0_3 = qa.w * s0;
        q0_4 = qb.x * s0; q0_5 = qb.y * s0; q0_6 = qb.z * s0; q0_7 = qb.w * s0;
    }
    if (has_h1) {
        const float s1 = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh1]) : scale;
        const size_t qb1 = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh1)) * D + static_cast<size_t>(d0);
        const float4 qa = *reinterpret_cast<const float4*>(q_in + qb1);
        const float4 qb = *reinterpret_cast<const float4*>(q_in + qb1 + 4);
        q1_0 = qa.x * s1; q1_1 = qa.y * s1; q1_2 = qa.z * s1; q1_3 = qa.w * s1;
        q1_4 = qb.x * s1; q1_5 = qb.y * s1; q1_6 = qb.z * s1; q1_7 = qb.w * s1;
    }

    const int seq_len = (d_row_lens != nullptr)
        ? d_row_lens[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m + 1);
    const bool use_remap = (d_slot_phys_base != nullptr && d_prefix_lens != nullptr);
    const int prefix_len_m = use_remap ? d_prefix_lens[m] : 0;
    const int slot_base_m  = use_remap ? d_slot_phys_base[m] : 0;
    const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);
    const int n_sel = use_sparse ? (topk_counts ? min(topk_counts[m], topk_cap) : topk_cap) : seq_len;
    const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap)) : nullptr;

    const int k_begin = SPLIT_KV ? static_cast<int>((static_cast<int64_t>(n_sel) * split_id) / num_splits) : 0;
    const int k_end   = SPLIT_KV ? static_cast<int>((static_cast<int64_t>(n_sel) * (split_id + 1)) / num_splits) : n_sel;

    float m0 = -FLT_MAX, l0 = 0.0f;
    float a0_0 = 0.f, a0_1 = 0.f, a0_2 = 0.f, a0_3 = 0.f, a0_4 = 0.f, a0_5 = 0.f, a0_6 = 0.f, a0_7 = 0.f;
    float m1 = -FLT_MAX, l1 = 0.0f;
    float a1_0 = 0.f, a1_1 = 0.f, a1_2 = 0.f, a1_3 = 0.f, a1_4 = 0.f, a1_5 = 0.f, a1_6 = 0.f, a1_7 = 0.f;

    for (int kb = k_begin; kb < k_end; kb += 8) {
        const int n_tile = min(8, k_end - kb);
        if (warp < n_tile) {
            const int p = use_sparse ? idx_row[kb + warp] : (kb + warp);
            const int phys_p = use_remap ? batch_logical_to_phys(p, prefix_len_m, slot_base_m) : p;
            const bool ok = (p >= 0 && p < seq_len && phys_p >= 0 && (kv_row_cap <= 0 || phys_p < kv_row_cap));
            if (lane == 0) s_valid[warp] = ok ? 1 : 0;
            if (ok) {
                const uint8_t* row = kv_cache_bytes + static_cast<size_t>(phys_p) * ROW_BYTES;
                uint32_t k_raw;
                uint16_t v_raw, ks_bits, vs_bits, vz_bits;
                dev_memcpy(&k_raw, row + (lane << 2), sizeof(uint32_t));
                dev_memcpy(&v_raw, row + 128 + (lane << 1), sizeof(uint16_t));
                dev_memcpy(&ks_bits, row + 192 + grp * sizeof(uint16_t), sizeof(uint16_t));
                dev_memcpy(&vs_bits, row + 208 + grp * sizeof(uint16_t), sizeof(uint16_t));
                dev_memcpy(&vz_bits, row + 224 + grp * sizeof(uint16_t), sizeof(uint16_t));
                const float ks = nc_fp16_bits_to_f32(ks_bits);
                const float vs = nc_fp16_bits_to_f32(vs_bits);
                const float vz = nc_fp16_bits_to_f32(vz_bits);

#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_k[warp][i][lane] = (static_cast<float>((k_raw >> (i * 4)) & 0xFu) - 8.0f) * ks;
                    s_v[warp][i][lane] = fmaf(static_cast<float>((v_raw >> (i * 2)) & 3u), vs, vz);
                }
            }
        }
        __syncthreads();

        if (has_h0 || has_h1) {
            for (int t = 0; t < n_tile; ++t) {
                if (!s_valid[t]) continue;
                const float k0 = s_k[t][0][lane], k1 = s_k[t][1][lane], k2 = s_k[t][2][lane], k3 = s_k[t][3][lane];
                const float k4 = s_k[t][4][lane], k5 = s_k[t][5][lane], k6 = s_k[t][6][lane], k7 = s_k[t][7][lane];
                const float v0 = s_v[t][0][lane], v1 = s_v[t][1][lane], v2 = s_v[t][2][lane], v3 = s_v[t][3][lane];
                const float v4 = s_v[t][4][lane], v5 = s_v[t][5][lane], v6 = s_v[t][6][lane], v7 = s_v[t][7][lane];

                if (has_h0) {
                    float p0 = fmaf(q0_0, k0, fmaf(q0_1, k1, fmaf(q0_2, k2, fmaf(q0_3, k3,
                               fmaf(q0_4, k4, fmaf(q0_5, k5, fmaf(q0_6, k6, q0_7 * k7)))))));
                    p0 = warp_allreduce_sum(p0);
                    const float mn = fmaxf(m0, p0);
                    const float al = (l0 > 0.0f) ? __expf(m0 - mn) : 0.0f;
                    const float pw = __expf(p0 - mn);
                    l0 = l0 * al + pw;
                    a0_0 = fmaf(pw, v0, a0_0 * al); a0_1 = fmaf(pw, v1, a0_1 * al);
                    a0_2 = fmaf(pw, v2, a0_2 * al); a0_3 = fmaf(pw, v3, a0_3 * al);
                    a0_4 = fmaf(pw, v4, a0_4 * al); a0_5 = fmaf(pw, v5, a0_5 * al);
                    a0_6 = fmaf(pw, v6, a0_6 * al); a0_7 = fmaf(pw, v7, a0_7 * al);
                    m0 = mn;
                }
                if (has_h1) {
                    float p1 = fmaf(q1_0, k0, fmaf(q1_1, k1, fmaf(q1_2, k2, fmaf(q1_3, k3,
                               fmaf(q1_4, k4, fmaf(q1_5, k5, fmaf(q1_6, k6, q1_7 * k7)))))));
                    p1 = warp_allreduce_sum(p1);
                    const float mn = fmaxf(m1, p1);
                    const float al = (l1 > 0.0f) ? __expf(m1 - mn) : 0.0f;
                    const float pw = __expf(p1 - mn);
                    l1 = l1 * al + pw;
                    a1_0 = fmaf(pw, v0, a1_0 * al); a1_1 = fmaf(pw, v1, a1_1 * al);
                    a1_2 = fmaf(pw, v2, a1_2 * al); a1_3 = fmaf(pw, v3, a1_3 * al);
                    a1_4 = fmaf(pw, v4, a1_4 * al); a1_5 = fmaf(pw, v5, a1_5 * al);
                    a1_6 = fmaf(pw, v6, a1_6 * al); a1_7 = fmaf(pw, v7, a1_7 * al);
                    m1 = mn;
                }
            }
        }
        __syncthreads();
    }

    if constexpr (!SPLIT_KV) {
        if (has_h0) {
            const float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh0) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a0_0 * inv, a0_1 * inv, a0_2 * inv, a0_3 * inv);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a0_4 * inv, a0_5 * inv, a0_6 * inv, a0_7 * inv);
        }
        if (has_h1) {
            const float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh1) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a1_0 * inv, a1_1 * inv, a1_2 * inv, a1_3 * inv);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a1_4 * inv, a1_5 * inv, a1_6 * inv, a1_7 * inv);
        }
    } else {
        if (has_h0) {
            const size_t slot = (static_cast<size_t>(m) * n_heads + qh0) * static_cast<size_t>(num_splits) + split_id;
            if (lane == 0) { split_m[slot] = m0; split_l[slot] = l0; }
            float* dst = split_o + slot * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a0_0, a0_1, a0_2, a0_3);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a0_4, a0_5, a0_6, a0_7);
        }
        if (has_h1) {
            const size_t slot = (static_cast<size_t>(m) * n_heads + qh1) * static_cast<size_t>(num_splits) + split_id;
            if (lane == 0) { split_m[slot] = m1; split_l[slot] = l1; }
            float* dst = split_o + slot * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a1_0, a1_1, a1_2, a1_3);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a1_4, a1_5, a1_6, a1_7);
        }
    }
}

__global__ __launch_bounds__(256)
void dsa_mqa_split_reduce_d256_kernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    float* __restrict__ out_f32,
    int M, int n_heads, int num_splits,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 256;
    const int m = blockIdx.x;
    const int qh = blockIdx.y;
    if (m >= M || qh >= n_heads) return;
    const int d = threadIdx.x; // 0..255

    const size_t base_slot = (static_cast<size_t>(m) * n_heads + qh) * static_cast<size_t>(num_splits);
    __shared__ float s_m[DSA_FAST_MAX_SPLITS];
    __shared__ float s_l[DSA_FAST_MAX_SPLITS];
    if (d < num_splits) {
        s_m[d] = split_m[base_slot + d];
        s_l[d] = split_l[base_slot + d];
    }
    __syncthreads();

    float m_tot = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        if (s_l[s] > 0.0f) {
            m_tot = fmaxf(m_tot, s_m[s]);
        }
    }
    float l_tot = 0.0f;
    float o_d = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = s_l[s];
        if (ls > 0.0f) {
            const float sc = __expf(s_m[s] - m_tot);
            l_tot += ls * sc;
            o_d = fmaf(sc, split_o[(base_slot + s) * D + d], o_d);
        }
    }
    out_f32[(static_cast<size_t>(m) * n_heads + qh) * D + d] = (l_tot > 0.0f) ? (o_d / l_tot) : 0.0f;
}

// Fast DSA Sparse MQA FP8 kernel for D=256 (8-warp split-KV, 8 dims/lane, 64-bit KV loads).
// Grid: (M, n_heads), Block: 256.
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_fp8_d256_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_cache_bytes,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    int past_len, int M, int n_heads, int topk_cap, float scale)
{
    constexpr int D = 256;
    constexpr size_t ROW_BYTES = 528; // 256 K + 256 V + 4 * float scales

    const int m = blockIdx.x;
    const int qh = blockIdx.y;
    if (m >= M || qh >= n_heads) {
        return;
    }

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int d0 = lane << 3;    // 0, 8, ..., 248
    const int grp = lane >> 4;   // 0 (0..127) or 1 (128..255)

    const size_t q_base = (static_cast<size_t>(m) * n_heads + qh) * D;
    const float4 qa = *reinterpret_cast<const float4*>(q_in + q_base + d0);
    const float4 qb = *reinterpret_cast<const float4*>(q_in + q_base + d0 + 4);
    const float q0 = qa.x * scale, q1 = qa.y * scale, q2 = qa.z * scale, q3 = qa.w * scale;
    const float q4 = qb.x * scale, q5 = qb.y * scale, q6 = qb.z * scale, q7 = qb.w * scale;

    const int seq_len = past_len + m + 1;
    const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    auto attend_pos = [&](int p) {
        const uint8_t* row = kv_cache_bytes + static_cast<size_t>(p) * ROW_BYTES;
        uint2 k_raw, v_raw;
        dev_memcpy(&k_raw, row + d0, sizeof(uint2));
        dev_memcpy(&v_raw, row + 256 + d0, sizeof(uint2));
        float ks, vs;
        dev_memcpy(&ks, row + 512 + grp * 4, sizeof(float));
        dev_memcpy(&vs, row + 512 + 8 + grp * 4, sizeof(float));

        const uint8_t* kp = reinterpret_cast<const uint8_t*>(&k_raw);
        const uint8_t* vp = reinterpret_cast<const uint8_t*>(&v_raw);

        float prod = fmaf(q0, nemochonk_fp8_e4m3fn_to_f32(kp[0]),
                     fmaf(q1, nemochonk_fp8_e4m3fn_to_f32(kp[1]),
                     fmaf(q2, nemochonk_fp8_e4m3fn_to_f32(kp[2]),
                     fmaf(q3, nemochonk_fp8_e4m3fn_to_f32(kp[3]),
                     fmaf(q4, nemochonk_fp8_e4m3fn_to_f32(kp[4]),
                     fmaf(q5, nemochonk_fp8_e4m3fn_to_f32(kp[5]),
                     fmaf(q6, nemochonk_fp8_e4m3fn_to_f32(kp[6]),
                          q7 * nemochonk_fp8_e4m3fn_to_f32(kp[7])))))))) * ks;
        prod = warp_allreduce_sum(prod);

        const float m_new = fmaxf(m_w, prod);
        const float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        const float p_w = __expf(prod - m_new);
        l_w = l_w * alpha + p_w;
        const float wv = p_w * vs;
        a0 = fmaf(wv, nemochonk_fp8_e4m3fn_to_f32(vp[0]), a0 * alpha);
        a1 = fmaf(wv, nemochonk_fp8_e4m3fn_to_f32(vp[1]), a1 * alpha);
        a2 = fmaf(wv, nemochonk_fp8_e4m3fn_to_f32(vp[2]), a2 * alpha);
        a3 = fmaf(wv, nemochonk_fp8_e4m3fn_to_f32(vp[3]), a3 * alpha);
        a4 = fmaf(wv, nemochonk_fp8_e4m3fn_to_f32(vp[4]), a4 * alpha);
        a5 = fmaf(wv, nemochonk_fp8_e4m3fn_to_f32(vp[5]), a5 * alpha);
        a6 = fmaf(wv, nemochonk_fp8_e4m3fn_to_f32(vp[6]), a6 * alpha);
        a7 = fmaf(wv, nemochonk_fp8_e4m3fn_to_f32(vp[7]), a7 * alpha);
        m_w = m_new;
    };

    if (!use_sparse) {
        for (int p = warp; p < seq_len; p += 8) {
            attend_pos(p);
        }
    } else {
        const int n_sel = topk_counts ? min(topk_counts[m], topk_cap) : topk_cap;
        const int32_t* idx_row = topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap);
        for (int k = warp; k < n_sel; k += 8) {
            const int p = idx_row[k];
            if (p >= 0 && p < seq_len) {
                attend_pos(p);
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][D];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    s_acc[warp][d0 + 0] = a0; s_acc[warp][d0 + 1] = a1;
    s_acc[warp][d0 + 2] = a2; s_acc[warp][d0 + 3] = a3;
    s_acc[warp][d0 + 4] = a4; s_acc[warp][d0 + 5] = a5;
    s_acc[warp][d0 + 6] = a6; s_acc[warp][d0 + 7] = a7;
    __syncthreads();

    float m_tot = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            m_tot = fmaxf(m_tot, s_m[w]);
        }
    }
    float l_tot = 0.0f;
    float o_d = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float sc = __expf(s_m[w] - m_tot);
            l_tot += s_l[w] * sc;
            o_d = fmaf(sc, s_acc[w][tid], o_d);
        }
    }
    out_f32[q_base + tid] = (l_tot > 0.0f) ? (o_d / l_tot) : 0.0f;
}

// General fallback DSA Sparse MQA FP8 kernel for arbitrary D (1 CTA per (m, qh), 256 threads).
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_fp8_general_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_cache_bytes,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const float* __restrict__ d_head_alpha = nullptr,
    const int32_t* __restrict__ d_row_lens = nullptr,
    const int32_t* __restrict__ d_prefix_lens = nullptr,
    const int32_t* __restrict__ d_slot_phys_base = nullptr,
    int kv_row_cap = 0)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    const int qh = blockIdx.y;
    if (m >= M || qh >= n_heads) {
        return;
    }
    const float eff_scale = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh]) : scale;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = (D + DSA_KV_QUANT_GROUP - 1) / DSA_KV_QUANT_GROUP;
    const size_t row_bytes = dsa_kv_row_bytes(D);

    const size_t q_base = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(D);
    const float* q_ptr = q_in + q_base;
    float* o_ptr = out_f32 + q_base;

    const int seq_len = (d_row_lens != nullptr)
        ? d_row_lens[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m + 1);
    const bool use_remap = (d_slot_phys_base != nullptr && d_prefix_lens != nullptr);
    const int prefix_len_m = use_remap ? d_prefix_lens[m] : 0;
    const int slot_base_m  = use_remap ? d_slot_phys_base[m] : 0;
    const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);
    const int n_sel = use_sparse ? (topk_counts ? min(topk_counts[m], topk_cap) : topk_cap) : seq_len;
    const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap)) : nullptr;

    // Two-pass over KV entries for arbitrary D without bounded LDS:
    // Pass 1: find max score across attended entries; Pass 2: accumulate softmax denominator & weighted V.
    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_den;

    float local_max = -FLT_MAX;
    for (int k = 0; k < n_sel; ++k) {
        const int p = use_sparse ? idx_row[k] : k;
        const int phys_p = use_remap ? batch_logical_to_phys(p, prefix_len_m, slot_base_m) : p;
        if (p < 0 || p >= seq_len || phys_p < 0 || (kv_row_cap > 0 && phys_p >= kv_row_cap)) {
            continue;
        }
        const uint8_t* row = kv_cache_bytes + static_cast<size_t>(phys_p) * row_bytes;
        const uint8_t* sc_ptr = row + 2 * static_cast<size_t>(D);
        float dot = 0.0f;
        for (int d = tid; d < D; d += 256) {
            const int g = d / DSA_KV_QUANT_GROUP;
            float ks;
            dev_memcpy(&ks, sc_ptr + static_cast<size_t>(g) * sizeof(float), sizeof(float));
            dot = fmaf(q_ptr[d] * eff_scale, nemochonk_fp8_e4m3fn_to_f32(row[d]) * ks, dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            s_red[warp] = dot;
        }
        __syncthreads();
        if (tid == 0) {
            float sc_val = 0.0f;
            for (int w = 0; w < 8; ++w) {
                sc_val += s_red[w];
            }
            local_max = fmaxf(local_max, sc_val);
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_max = local_max;
        s_den = 0.0f;
    }
    __syncthreads();

    const float m_max = s_max;
    for (int d = tid; d < D; d += 256) {
        o_ptr[d] = 0.0f;
    }
    __syncthreads();

    for (int k = 0; k < n_sel; ++k) {
        const int p = use_sparse ? idx_row[k] : k;
        const int phys_p = use_remap ? batch_logical_to_phys(p, prefix_len_m, slot_base_m) : p;
        if (p < 0 || p >= seq_len || phys_p < 0 || (kv_row_cap > 0 && phys_p >= kv_row_cap)) {
            continue;
        }
        const uint8_t* row = kv_cache_bytes + static_cast<size_t>(phys_p) * row_bytes;
        const uint8_t* v_row = row + D;
        const uint8_t* sc_ptr = row + 2 * static_cast<size_t>(D);

        float dot = 0.0f;
        for (int d = tid; d < D; d += 256) {
            const int g = d / DSA_KV_QUANT_GROUP;
            float ks;
            dev_memcpy(&ks, sc_ptr + static_cast<size_t>(g) * sizeof(float), sizeof(float));
            dot = fmaf(q_ptr[d] * eff_scale, nemochonk_fp8_e4m3fn_to_f32(row[d]) * ks, dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            s_red[warp] = dot;
        }
        __syncthreads();
        if (tid == 0) {
            float sc_val = 0.0f;
            for (int w = 0; w < 8; ++w) {
                sc_val += s_red[w];
            }
            const float w_p = __expf(sc_val - m_max);
            s_red[0] = w_p;
            s_den += w_p;
        }
        __syncthreads();

        const float w_p = s_red[0];
        for (int d = tid; d < D; d += 256) {
            const int g = d / DSA_KV_QUANT_GROUP;
            float vs;
            dev_memcpy(&vs, sc_ptr + static_cast<size_t>(n_groups + g) * sizeof(float), sizeof(float));
            o_ptr[d] = fmaf(w_p, nemochonk_fp8_e4m3fn_to_f32(v_row[d]) * vs, o_ptr[d]);
        }
        __syncthreads();
    }

    const float inv_den = (s_den > 0.0f) ? (1.0f / s_den) : 0.0f;
    for (int d = tid; d < D; d += 256) {
        o_ptr[d] *= inv_den;
    }
}

// ============================================================================
// 4b. DSA Group-32 Packed K4V2 (4-bit sym K + 2-bit asym V, 240 B/tok for D=256)
// ============================================================================

// 1 Wave32 per token (0 B LDS, 0 barriers, 0-bit layout change vs 256-thread store).
// 8 group-32s x 4 lanes/group x 8 elements/lane = 256 elements.
// Packs the full 240 B row in registers via warp shuffle and emits 15 contiguous
// 16-byte (uint4) coalesced global_store_b128 writes (replaces 216 1B/2B stores/row).
__global__ __launch_bounds__(32)
void dsa_kv_quant_store_k4v2_d256_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ kv_cache_bytes,
    int past_len, int M, int max_seq,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const int32_t* __restrict__ d_write_pos = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 256;
    constexpr size_t ROW_BYTES = 240;

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) {
        return;
    }
    const int pos = (d_write_pos != nullptr)
        ? d_write_pos[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m);
    if (pos < 0 || pos >= max_seq) {
        return;
    }

    const int lane = threadIdx.x & 31; // 0..31
    const int sub = lane & 3;          // 0..3 within group-32

    const float4* k4 = reinterpret_cast<const float4*>(k_in + static_cast<size_t>(m) * D);
    const float4* v4 = reinterpret_cast<const float4*>(v_in + static_cast<size_t>(m) * D);
    uint8_t* row_dst = kv_cache_bytes + static_cast<size_t>(pos) * ROW_BYTES;

    // 1. K: 4-bit symmetric [-7, +7] offset by +8 -> [1..15]
    const float4 ka = k4[lane * 2 + 0];
    const float4 kb = k4[lane * 2 + 1];
    const float kvals[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};

    float amax = fmaxf(fmaxf(fabsf(ka.x), fabsf(ka.y)), fmaxf(fabsf(ka.z), fabsf(ka.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(kb.x), fabsf(kb.y)), fmaxf(fabsf(kb.z), fabsf(kb.w))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const float raw_ks = fminf(fmaxf(amax * (1.0f / 7.0f), 1e-6f), 65504.0f);
    const uint16_t ks_bits = nc_f32_to_fp16_bits(raw_ks);
    const float ks = nc_fp16_bits_to_f32(ks_bits);
    const float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;

    uint32_t k_packed = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t qk = static_cast<uint32_t>(nc_round_clamp_int(kvals[i] * inv_ks, -7.0f, 7.0f) + 8) & 0xFu;
        k_packed |= (qk << (i << 2));
    }

    // 2. V: 2-bit asymmetric [0..3] with FP16 scale + FP16 zero-point
    const float4 va = v4[lane * 2 + 0];
    const float4 vb = v4[lane * 2 + 1];
    const float vvals[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};

    float vmin = fminf(fminf(va.x, va.y), fminf(va.z, va.w));
    vmin = fminf(vmin, fminf(fminf(vb.x, vb.y), fminf(vb.z, vb.w)));
    vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, 1));
    vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, 2));

    float vmax = fmaxf(fmaxf(va.x, va.y), fmaxf(va.z, va.w));
    vmax = fmaxf(vmax, fmaxf(fmaxf(vb.x, vb.y), fmaxf(vb.z, vb.w)));
    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));

    const uint16_t vz_bits = nc_f32_to_fp16_bits(fminf(fmaxf(vmin, -65504.0f), 65504.0f));
    const float vz = nc_fp16_bits_to_f32(vz_bits);
    const float raw_vs = fminf(fmaxf((vmax - vz) * (1.0f / 3.0f), 1e-6f), 65504.0f);
    const uint16_t vs_bits = nc_f32_to_fp16_bits(raw_vs);
    const float vs = nc_fp16_bits_to_f32(vs_bits);
    const float inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;

    uint32_t v_packed = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t qv = static_cast<uint32_t>(nc_round_clamp_int((vvals[i] - vz) * inv_vs, 0.0f, 3.0f)) & 3u;
        v_packed |= (qv << (i << 1));
    }

    // Unconditional full-warp shuffles pack [128B K4 | 64B V2 | 16B ks | 16B vs | 16B vz]
    // into 15 x uint4 across lanes 0..14 (ROW_BYTES = 240 = 15 * 16).
    const int k_src_base = (lane & 7) << 2;
    const uint32_t k0 = __shfl_sync(0xFFFFFFFFu, k_packed, k_src_base + 0);
    const uint32_t k1 = __shfl_sync(0xFFFFFFFFu, k_packed, k_src_base + 1);
    const uint32_t k2 = __shfl_sync(0xFFFFFFFFu, k_packed, k_src_base + 2);
    const uint32_t k3 = __shfl_sync(0xFFFFFFFFu, k_packed, k_src_base + 3);

    const int v_src_base = (lane & 3) << 3;
    const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 0)
                      | (__shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 1) << 16);
    const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 2)
                      | (__shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 3) << 16);
    const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 4)
                      | (__shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 5) << 16);
    const uint32_t v3 = __shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 6)
                      | (__shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 7) << 16);

    // Every group-32 (lanes 4*g + 0..3) shares identical ks_bits/vs_bits/vz_bits.
    // Stage ks at sub==0, vs at sub==1, vz at sub==2 so lanes 12/13/14 gather all 8 groups in 8 shuffles.
    const uint32_t my_meta = (sub == 0) ? static_cast<uint32_t>(ks_bits)
                           : (sub == 1) ? static_cast<uint32_t>(vs_bits)
                           : (sub == 2) ? static_cast<uint32_t>(vz_bits)
                           : 0u;
    const int m_off = (lane == 12) ? 0 : (lane == 13) ? 1 : 2;
    const uint32_t m0 = __shfl_sync(0xFFFFFFFFu, my_meta,  0 + m_off)
                      | (__shfl_sync(0xFFFFFFFFu, my_meta,  4 + m_off) << 16);
    const uint32_t m1 = __shfl_sync(0xFFFFFFFFu, my_meta,  8 + m_off)
                      | (__shfl_sync(0xFFFFFFFFu, my_meta, 12 + m_off) << 16);
    const uint32_t m2 = __shfl_sync(0xFFFFFFFFu, my_meta, 16 + m_off)
                      | (__shfl_sync(0xFFFFFFFFu, my_meta, 20 + m_off) << 16);
    const uint32_t m3 = __shfl_sync(0xFFFFFFFFu, my_meta, 24 + m_off)
                      | (__shfl_sync(0xFFFFFFFFu, my_meta, 28 + m_off) << 16);

    if (lane < 15) {
        uint4 out_u4;
        if (lane < 8) {
            out_u4 = make_uint4(k0, k1, k2, k3);
        } else if (lane < 12) {
            out_u4 = make_uint4(v0, v1, v2, v3);
        } else {
            out_u4 = make_uint4(m0, m1, m2, m3);
        }
        reinterpret_cast<uint4*>(row_dst)[lane] = out_u4;
    }
}

__global__ __launch_bounds__(256)
void dsa_kv_quant_store_k4v2_general_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ kv_cache_bytes,
    int past_len, int M, int max_seq, int D,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const int32_t* __restrict__ d_write_pos = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int pos = (d_write_pos != nullptr)
        ? d_write_pos[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m);
    if (pos < 0 || pos >= max_seq) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = (D + DSA_KV_K4V2_GROUP - 1) / DSA_KV_K4V2_GROUP;
    const size_t k_packed_bytes = static_cast<size_t>((D + 1) / 2);
    const size_t v_packed_bytes = static_cast<size_t>((D + 3) / 4);
    const size_t row_bytes = dsa_kv_row_bytes_k4v2(D);

    const float* k_src = k_in + static_cast<size_t>(m) * static_cast<size_t>(D);
    const float* v_src = v_in + static_cast<size_t>(m) * static_cast<size_t>(D);
    uint8_t* row_dst = kv_cache_bytes + static_cast<size_t>(pos) * row_bytes;
    uint8_t* k_dst = row_dst;
    uint8_t* v_dst = row_dst + k_packed_bytes;
    uint8_t* ks_dst = v_dst + v_packed_bytes;
    uint8_t* vs_dst = ks_dst + static_cast<size_t>(n_groups) * sizeof(uint16_t);
    uint8_t* vz_dst = vs_dst + static_cast<size_t>(n_groups) * sizeof(uint16_t);

    for (int g = warp; g < n_groups; g += 8) {
        const int d = g * DSA_KV_K4V2_GROUP + lane;
        const bool valid = (d < D);

        const float kv = valid ? k_src[d] : 0.0f;
        const float amax = warp_allreduce_max(fabsf(kv));
        const float raw_ks = fminf(fmaxf(amax * (1.0f / 7.0f), 1e-6f), 65504.0f);
        const uint16_t ks_bits = nc_f32_to_fp16_bits(raw_ks);
        const float ks = nc_fp16_bits_to_f32(ks_bits);
        const float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        const uint32_t qk = valid
            ? static_cast<uint32_t>(nc_round_clamp_int(kv * inv_ks, -7.0f, 7.0f) + 8)
            : 8u;
        const uint32_t qk_hi = __shfl_down_sync(0xFFFFFFFFu, qk, 1);
        if ((lane & 1) == 0 && valid) {
            k_dst[d >> 1] = static_cast<uint8_t>((qk & 0xFu) | ((qk_hi & 0xFu) << 4));
        }
        if (lane == 0) {
            dev_memcpy(ks_dst + static_cast<size_t>(g) * sizeof(uint16_t), &ks_bits, sizeof(uint16_t));
        }

        const float vv = valid ? v_src[d] : 0.0f;
        const float vmin = warp_allreduce_min(valid ? vv : FLT_MAX);
        const float vmax = warp_allreduce_max(valid ? vv : -FLT_MAX);
        const float eff_vmin = (vmin <= vmax) ? vmin : 0.0f;
        const float eff_vmax = (vmin <= vmax) ? vmax : 0.0f;
        const uint16_t vz_bits = nc_f32_to_fp16_bits(fminf(fmaxf(eff_vmin, -65504.0f), 65504.0f));
        const float vz = nc_fp16_bits_to_f32(vz_bits);
        const float raw_vs = fminf(fmaxf((eff_vmax - vz) * (1.0f / 3.0f), 1e-6f), 65504.0f);
        const uint16_t vs_bits = nc_f32_to_fp16_bits(raw_vs);
        const float vs = nc_fp16_bits_to_f32(vs_bits);
        const float inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
        const uint32_t qv0 = valid
            ? static_cast<uint32_t>(nc_round_clamp_int((vv - vz) * inv_vs, 0.0f, 3.0f))
            : 0u;
        const uint32_t qv1 = __shfl_down_sync(0xFFFFFFFFu, qv0, 1);
        const uint32_t qv2 = __shfl_down_sync(0xFFFFFFFFu, qv0, 2);
        const uint32_t qv3 = __shfl_down_sync(0xFFFFFFFFu, qv0, 3);
        if ((lane & 3) == 0 && valid) {
            v_dst[d >> 2] = static_cast<uint8_t>(
                (qv0 & 3u) | ((qv1 & 3u) << 2) | ((qv2 & 3u) << 4) | ((qv3 & 3u) << 6));
        }
        if (lane == 0) {
            dev_memcpy(vs_dst + static_cast<size_t>(g) * sizeof(uint16_t), &vs_bits, sizeof(uint16_t));
            dev_memcpy(vz_dst + static_cast<size_t>(g) * sizeof(uint16_t), &vz_bits, sizeof(uint16_t));
        }
    }
}

// Fast DSA Sparse MQA K4V2 kernel for D=256 (8-warp split-KV, 8 dims/lane, 4 lanes = 1 group-32).
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_k4v2_d256_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_cache_bytes,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    int past_len, int M, int n_heads, int topk_cap, float scale)
{
    constexpr int D = 256;
    constexpr size_t ROW_BYTES = 240;

    const int m = blockIdx.x;
    const int qh = blockIdx.y;
    if (m >= M || qh >= n_heads) {
        return;
    }

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int d0 = lane << 3;    // 0, 8, ..., 248
    const int grp = lane >> 2;   // 0..7 (exact group-32)

    const size_t q_base = (static_cast<size_t>(m) * n_heads + qh) * D;
    const float4 qa = *reinterpret_cast<const float4*>(q_in + q_base + d0);
    const float4 qb = *reinterpret_cast<const float4*>(q_in + q_base + d0 + 4);
    const float q0 = qa.x * scale, q1 = qa.y * scale, q2 = qa.z * scale, q3 = qa.w * scale;
    const float q4 = qb.x * scale, q5 = qb.y * scale, q6 = qb.z * scale, q7 = qb.w * scale;

    const int seq_len = past_len + m + 1;
    const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    auto attend_pos = [&](int p) {
        const uint8_t* row = kv_cache_bytes + static_cast<size_t>(p) * ROW_BYTES;
        uint32_t k_raw;
        uint16_t v_raw;
        uint16_t ks_bits, vs_bits, vz_bits;
        dev_memcpy(&k_raw, row + (lane << 2), sizeof(uint32_t));
        dev_memcpy(&v_raw, row + 128 + (lane << 1), sizeof(uint16_t));
        dev_memcpy(&ks_bits, row + 192 + grp * sizeof(uint16_t), sizeof(uint16_t));
        dev_memcpy(&vs_bits, row + 208 + grp * sizeof(uint16_t), sizeof(uint16_t));
        dev_memcpy(&vz_bits, row + 224 + grp * sizeof(uint16_t), sizeof(uint16_t));

        const float ks = nc_fp16_bits_to_f32(ks_bits);
        const float vs = nc_fp16_bits_to_f32(vs_bits);
        const float vz = nc_fp16_bits_to_f32(vz_bits);

        float prod = fmaf(q0, static_cast<float>(k_raw & 0xFu) - 8.0f,
                     fmaf(q1, static_cast<float>((k_raw >> 4) & 0xFu) - 8.0f,
                     fmaf(q2, static_cast<float>((k_raw >> 8) & 0xFu) - 8.0f,
                     fmaf(q3, static_cast<float>((k_raw >> 12) & 0xFu) - 8.0f,
                     fmaf(q4, static_cast<float>((k_raw >> 16) & 0xFu) - 8.0f,
                     fmaf(q5, static_cast<float>((k_raw >> 20) & 0xFu) - 8.0f,
                     fmaf(q6, static_cast<float>((k_raw >> 24) & 0xFu) - 8.0f,
                          q7 * (static_cast<float>((k_raw >> 28) & 0xFu) - 8.0f)))))))) * ks;
        prod = warp_allreduce_sum(prod);

        const float m_new = fmaxf(m_w, prod);
        const float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        const float p_w = __expf(prod - m_new);
        l_w = l_w * alpha + p_w;

        const float wv = p_w * vs;
        const float wz = p_w * vz;
        a0 = fmaf(wv, static_cast<float>(v_raw & 3u),         fmaf(alpha, a0, wz));
        a1 = fmaf(wv, static_cast<float>((v_raw >> 2) & 3u),  fmaf(alpha, a1, wz));
        a2 = fmaf(wv, static_cast<float>((v_raw >> 4) & 3u),  fmaf(alpha, a2, wz));
        a3 = fmaf(wv, static_cast<float>((v_raw >> 6) & 3u),  fmaf(alpha, a3, wz));
        a4 = fmaf(wv, static_cast<float>((v_raw >> 8) & 3u),  fmaf(alpha, a4, wz));
        a5 = fmaf(wv, static_cast<float>((v_raw >> 10) & 3u), fmaf(alpha, a5, wz));
        a6 = fmaf(wv, static_cast<float>((v_raw >> 12) & 3u), fmaf(alpha, a6, wz));
        a7 = fmaf(wv, static_cast<float>((v_raw >> 14) & 3u), fmaf(alpha, a7, wz));
        m_w = m_new;
    };

    if (!use_sparse) {
        for (int p = warp; p < seq_len; p += 8) {
            attend_pos(p);
        }
    } else {
        const int n_sel = topk_counts ? min(topk_counts[m], topk_cap) : topk_cap;
        const int32_t* idx_row = topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap);
        for (int k = warp; k < n_sel; k += 8) {
            const int p = idx_row[k];
            if (p >= 0 && p < seq_len) {
                attend_pos(p);
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][D];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    s_acc[warp][d0 + 0] = a0; s_acc[warp][d0 + 1] = a1;
    s_acc[warp][d0 + 2] = a2; s_acc[warp][d0 + 3] = a3;
    s_acc[warp][d0 + 4] = a4; s_acc[warp][d0 + 5] = a5;
    s_acc[warp][d0 + 6] = a6; s_acc[warp][d0 + 7] = a7;
    __syncthreads();

    float m_tot = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            m_tot = fmaxf(m_tot, s_m[w]);
        }
    }
    float l_tot = 0.0f;
    float o_d = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float sc = __expf(s_m[w] - m_tot);
            l_tot += s_l[w] * sc;
            o_d = fmaf(sc, s_acc[w][tid], o_d);
        }
    }
    out_f32[q_base + tid] = (l_tot > 0.0f) ? (o_d / l_tot) : 0.0f;
}

__global__ __launch_bounds__(256)
void dsa_sparse_mqa_k4v2_general_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_cache_bytes,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const float* __restrict__ d_head_alpha = nullptr,
    const int32_t* __restrict__ d_row_lens = nullptr,
    const int32_t* __restrict__ d_prefix_lens = nullptr,
    const int32_t* __restrict__ d_slot_phys_base = nullptr,
    int kv_row_cap = 0)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    const int qh = blockIdx.y;
    if (m >= M || qh >= n_heads) {
        return;
    }
    const float eff_scale = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh]) : scale;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = (D + DSA_KV_K4V2_GROUP - 1) / DSA_KV_K4V2_GROUP;
    const size_t k_packed_bytes = static_cast<size_t>((D + 1) / 2);
    const size_t v_packed_bytes = static_cast<size_t>((D + 3) / 4);
    const size_t row_bytes = dsa_kv_row_bytes_k4v2(D);

    const size_t q_base = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(D);
    const float* q_ptr = q_in + q_base;
    float* o_ptr = out_f32 + q_base;

    const int seq_len = (d_row_lens != nullptr)
        ? d_row_lens[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m + 1);
    const bool use_remap = (d_slot_phys_base != nullptr && d_prefix_lens != nullptr);
    const int prefix_len_m = use_remap ? d_prefix_lens[m] : 0;
    const int slot_base_m  = use_remap ? d_slot_phys_base[m] : 0;
    const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);
    const int n_sel = use_sparse ? (topk_counts ? min(topk_counts[m], topk_cap) : topk_cap) : seq_len;
    const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap)) : nullptr;

    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_den;

    float local_max = -FLT_MAX;
    for (int k = 0; k < n_sel; ++k) {
        const int p = use_sparse ? idx_row[k] : k;
        const int phys_p = use_remap ? batch_logical_to_phys(p, prefix_len_m, slot_base_m) : p;
        if (p < 0 || p >= seq_len || phys_p < 0 || (kv_row_cap > 0 && phys_p >= kv_row_cap)) {
            continue;
        }
        const uint8_t* row = kv_cache_bytes + static_cast<size_t>(phys_p) * row_bytes;
        const uint8_t* ks_ptr = row + k_packed_bytes + v_packed_bytes;
        float dot = 0.0f;
        for (int d = tid; d < D; d += 256) {
            const int g = d / DSA_KV_K4V2_GROUP;
            uint16_t ks_bits;
            dev_memcpy(&ks_bits, ks_ptr + static_cast<size_t>(g) * sizeof(uint16_t), sizeof(uint16_t));
            const uint8_t kb = row[d >> 1];
            const uint32_t nib = (d & 1) ? ((kb >> 4) & 0xFu) : (kb & 0xFu);
            const float kv = (static_cast<float>(nib) - 8.0f) * nc_fp16_bits_to_f32(ks_bits);
            dot = fmaf(q_ptr[d] * eff_scale, kv, dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            s_red[warp] = dot;
        }
        __syncthreads();
        if (tid == 0) {
            float sc_val = 0.0f;
            for (int w = 0; w < 8; ++w) {
                sc_val += s_red[w];
            }
            local_max = fmaxf(local_max, sc_val);
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_max = local_max;
        s_den = 0.0f;
    }
    __syncthreads();

    const float m_max = s_max;
    for (int d = tid; d < D; d += 256) {
        o_ptr[d] = 0.0f;
    }
    __syncthreads();

    for (int k = 0; k < n_sel; ++k) {
        const int p = use_sparse ? idx_row[k] : k;
        const int phys_p = use_remap ? batch_logical_to_phys(p, prefix_len_m, slot_base_m) : p;
        if (p < 0 || p >= seq_len || phys_p < 0 || (kv_row_cap > 0 && phys_p >= kv_row_cap)) {
            continue;
        }
        const uint8_t* row = kv_cache_bytes + static_cast<size_t>(phys_p) * row_bytes;
        const uint8_t* v_row = row + k_packed_bytes;
        const uint8_t* ks_ptr = v_row + v_packed_bytes;
        const uint8_t* vs_ptr = ks_ptr + static_cast<size_t>(n_groups) * sizeof(uint16_t);
        const uint8_t* vz_ptr = vs_ptr + static_cast<size_t>(n_groups) * sizeof(uint16_t);

        float dot = 0.0f;
        for (int d = tid; d < D; d += 256) {
            const int g = d / DSA_KV_K4V2_GROUP;
            uint16_t ks_bits;
            dev_memcpy(&ks_bits, ks_ptr + static_cast<size_t>(g) * sizeof(uint16_t), sizeof(uint16_t));
            const uint8_t kb = row[d >> 1];
            const uint32_t nib = (d & 1) ? ((kb >> 4) & 0xFu) : (kb & 0xFu);
            const float kv = (static_cast<float>(nib) - 8.0f) * nc_fp16_bits_to_f32(ks_bits);
            dot = fmaf(q_ptr[d] * eff_scale, kv, dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            s_red[warp] = dot;
        }
        __syncthreads();
        if (tid == 0) {
            float sc_val = 0.0f;
            for (int w = 0; w < 8; ++w) {
                sc_val += s_red[w];
            }
            const float w_p = __expf(sc_val - m_max);
            s_red[0] = w_p;
            s_den += w_p;
        }
        __syncthreads();

        const float w_p = s_red[0];
        for (int d = tid; d < D; d += 256) {
            const int g = d / DSA_KV_K4V2_GROUP;
            uint16_t vs_bits, vz_bits;
            dev_memcpy(&vs_bits, vs_ptr + static_cast<size_t>(g) * sizeof(uint16_t), sizeof(uint16_t));
            dev_memcpy(&vz_bits, vz_ptr + static_cast<size_t>(g) * sizeof(uint16_t), sizeof(uint16_t));
            const uint8_t vb = v_row[d >> 2];
            const uint32_t code = (vb >> ((d & 3) * 2)) & 3u;
            const float vv = fmaf(static_cast<float>(code), nc_fp16_bits_to_f32(vs_bits), nc_fp16_bits_to_f32(vz_bits));
            o_ptr[d] = fmaf(w_p, vv, o_ptr[d]);
        }
        __syncthreads();
    }

    const float inv_den = (s_den > 0.0f) ? (1.0f / s_den) : 0.0f;
    for (int d = tid; d < D; d += 256) {
        o_ptr[d] *= inv_den;
    }
}

// ============================================================================
// 4c. Opt-In EDEN-Unbiased (arXiv:2604.18555) WHT-256 Lloyd-Max K4V2 (D=256)
//     Drop-in 240 B/tok layout (0 extra bytes):
//       [0..127]   : 4-bit Max-1960 Lloyd-Max K (2 nibbles/byte, low=even)
//       [128..191] : 2-bit Max-1960 Lloyd-Max V (4 crumbs/byte, LSB-first)
//       [192..207] : 8x FP16 k_scale_eff = clamp((u.u)/(u.u_hat), 0.5, 2.0) * sigma
//       [208..223] : 8x FP16 v_scale_eff = clamp((u.u)/(u.u_hat), 0.5, 2.0) * sigma
//       [224..239] : 8x FP16 0 (zero-centered symmetric Lloyd-Max V2)
//     Strictly opt-in via eden_unbiased=true; 0-ULP/0-cycle impact when false.
// ============================================================================

namespace {

constexpr uint32_t kEdenRoleKey     = 0x4B455931u; // "KEY1"
constexpr uint32_t kEdenRoleValue   = 0x56414C31u; // "VAL1"
constexpr uint64_t kEdenDefaultSeed = 0x4544454E5F4B5631ULL; // "EDEN_KV1"

__device__ __constant__ float c_eden_lloyd_max_2b[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

__device__ __constant__ float c_eden_lloyd_max_4b[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

__device__ __forceinline__ uint64_t eden_splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Returns the 8 deterministic Rademacher sign bits for dims [lane*8 .. lane*8+7].
__device__ __forceinline__ uint8_t eden_rademacher_byte(
    uint32_t layer_idx, uint32_t role_tag, int lane) noexcept
{
    uint64_t state = kEdenDefaultSeed
                   ^ (static_cast<uint64_t>(layer_idx) * 0xD1B54A32D192ED03ULL)
                   ^ (static_cast<uint64_t>(role_tag) * 0x94D049BB133111EBULL);
    const int target_chunk = lane >> 3; // 0..3
    uint64_t chosen = 0ULL;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint64_t bits = eden_splitmix64(state);
        if (c == target_chunk) {
            chosen = bits;
        }
    }
    return static_cast<uint8_t>((chosen >> ((lane & 7) << 3)) & 0xFFULL);
}

__device__ __forceinline__ void eden_apply_signs_8(float v[8], uint8_t sign_byte) noexcept {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float s = ((sign_byte >> j) & 1u) ? 1.0f : -1.0f;
        v[j] *= s;
    }
}

// Exact self-inverse orthonormal FWHT-256 across one Wave32 (8 dims/lane, 0 B LDS).
__device__ __forceinline__ void wht256_warp_inplace(float v[8], int lane) noexcept {
    // Stage 0 (len = 1)
    {
        const float a0 = v[0], b0 = v[1]; v[0] = a0 + b0; v[1] = a0 - b0;
        const float a1 = v[2], b1 = v[3]; v[2] = a1 + b1; v[3] = a1 - b1;
        const float a2 = v[4], b2 = v[5]; v[4] = a2 + b2; v[5] = a2 - b2;
        const float a3 = v[6], b3 = v[7]; v[6] = a3 + b3; v[7] = a3 - b3;
    }
    // Stage 1 (len = 2)
    {
        const float a0 = v[0], b0 = v[2]; v[0] = a0 + b0; v[2] = a0 - b0;
        const float a1 = v[1], b1 = v[3]; v[1] = a1 + b1; v[3] = a1 - b1;
        const float a2 = v[4], b2 = v[6]; v[4] = a2 + b2; v[6] = a2 - b2;
        const float a3 = v[5], b3 = v[7]; v[5] = a3 + b3; v[7] = a3 - b3;
    }
    // Stage 2 (len = 4)
    {
        const float a0 = v[0], b0 = v[4]; v[0] = a0 + b0; v[4] = a0 - b0;
        const float a1 = v[1], b1 = v[5]; v[1] = a1 + b1; v[5] = a1 - b1;
        const float a2 = v[2], b2 = v[6]; v[2] = a2 + b2; v[6] = a2 - b2;
        const float a3 = v[3], b3 = v[7]; v[3] = a3 + b3; v[7] = a3 - b3;
    }
    // Stages 3..7 (len = 8, 16, 32, 64, 128 across 32 warp lanes)
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sign = ((lane & mask) == 0) ? 1.0f : -1.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[j], mask);
            v[j] = peer + sign * v[j];
        }
    }
    constexpr float kInvSqrt256 = 0.0625f; // 1 / 16 (exact power of 2)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] *= kInvSqrt256;
    }
}

__device__ __forceinline__ uint32_t eden_quantize_2b(float u) noexcept {
    if (u < 0.0f) {
        return (u < -0.9815988f) ? 0u : 1u;
    }
    return (u < 0.9815988f) ? 2u : 3u;
}

__device__ __forceinline__ uint32_t eden_quantize_4b(float u) noexcept {
    if (u < 0.0f) {
        if (u < -1.0992858f) {
            if (u < -1.8435318f) {
                return (u < -2.4008034f) ? 0u : 1u;
            }
            return (u < -1.4371388f) ? 2u : 3u;
        }
        if (u < -0.5224037f) {
            return (u < -0.7995498f) ? 4u : 5u;
        }
        return (u < -0.2582217f) ? 6u : 7u;
    }
    if (u < 1.0992858f) {
        if (u < 0.5224037f) {
            return (u < 0.2582217f) ? 8u : 9u;
        }
        return (u < 0.7995498f) ? 10u : 11u;
    }
    if (u < 1.8435318f) {
        return (u < 1.4371388f) ? 12u : 13u;
    }
    return (u < 2.4008034f) ? 14u : 15u;
}

template <bool IS_KEY>
__device__ __forceinline__ uint16_t eden_pack_vec_d256(
    const float* __restrict__ src,
    uint32_t& out_packed,
    uint32_t layer_idx,
    int lane) noexcept
{
    const int d0 = lane << 3;
    const float4 a = *reinterpret_cast<const float4*>(src + d0);
    const float4 b = *reinterpret_cast<const float4*>(src + d0 + 4);
    float y[8] = {
        isfinite(a.x) ? a.x : 0.0f,
        isfinite(a.y) ? a.y : 0.0f,
        isfinite(a.z) ? a.z : 0.0f,
        isfinite(a.w) ? a.w : 0.0f,
        isfinite(b.x) ? b.x : 0.0f,
        isfinite(b.y) ? b.y : 0.0f,
        isfinite(b.z) ? b.z : 0.0f,
        isfinite(b.w) ? b.w : 0.0f
    };

    const uint8_t sign_byte = eden_rademacher_byte(
        layer_idx, IS_KEY ? kEdenRoleKey : kEdenRoleValue, lane);
    eden_apply_signs_8(y, sign_byte);
    wht256_warp_inplace(y, lane);

    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        ss = fmaf(y[j], y[j], ss);
    }
    ss = warp_allreduce_sum(ss);
    const float sigma = sqrtf(ss) * 0.0625f;

    if (!(sigma > 1.0e-12f) || !isfinite(sigma)) {
        out_packed = 0u;
        return 0u;
    }

    const float inv_sigma = 1.0f / sigma;
    float uu = 0.0f;
    float u_uhat = 0.0f;
    uint32_t packed = 0u;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float u = y[j] * inv_sigma;
        uu = fmaf(u, u, uu);
        if constexpr (IS_KEY) {
            const uint32_t c = eden_quantize_4b(u);
            packed |= (c & 0x0Fu) << (j << 2);
            u_uhat = fmaf(u, c_eden_lloyd_max_4b[c], u_uhat);
        } else {
            const uint32_t c = eden_quantize_2b(u);
            packed |= (c & 0x03u) << (j << 1);
            u_uhat = fmaf(u, c_eden_lloyd_max_2b[c], u_uhat);
        }
    }

    out_packed = IS_KEY ? packed : (packed & 0xFFFFu);

    uu = warp_allreduce_sum(uu);
    u_uhat = warp_allreduce_sum(u_uhat);

    float alpha = 1.0f;
    if (isfinite(uu) && isfinite(u_uhat) && u_uhat > 1.0e-12f) {
        alpha = uu / u_uhat;
    }
    if (!isfinite(alpha)) {
        alpha = 1.0f;
    }
    alpha = fminf(fmaxf(alpha, 0.5f), 2.0f);
    float s_eff = alpha * sigma;
    if (!isfinite(s_eff)) {
        s_eff = 0.0f;
    }
    s_eff = fminf(fmaxf(s_eff, 0.0f), 65504.0f);
    return nc_f32_to_fp16_bits(s_eff);
}

} // namespace

// 1 Wave32 per token (0 B LDS, 0 barriers, 0 extra bytes vs uniform K4V2).
// Packs the full 240 B row in registers via warp shuffle and emits 15 contiguous
// 16-byte (uint4) coalesced stores (0-bit layout change; cuts PCIe TLP overhead on kv_host=1).
__global__ __launch_bounds__(32)
void dsa_kv_quant_store_k4v2_eden_d256_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ kv_cache_bytes,
    int past_len, int M, int max_seq, uint32_t layer_idx,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const int32_t* __restrict__ d_write_pos = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 256;
    constexpr size_t ROW_BYTES = 240;

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) {
        return;
    }
    const int pos = (d_write_pos != nullptr)
        ? d_write_pos[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m);
    if (pos < 0 || pos >= max_seq) {
        return;
    }

    const int lane = threadIdx.x & 31;
    const float* k_src = k_in + static_cast<size_t>(m) * D;
    const float* v_src = v_in + static_cast<size_t>(m) * D;
    uint8_t* row_dst = kv_cache_bytes + static_cast<size_t>(pos) * ROW_BYTES;

    uint32_t k_packed = 0u;
    uint32_t v_packed = 0u;
    const uint16_t ks_bits = eden_pack_vec_d256<true>(k_src, k_packed, layer_idx, lane);
    const uint16_t vs_bits = eden_pack_vec_d256<false>(v_src, v_packed, layer_idx, lane);

    // Unconditional full-warp shuffles pack [128B K4 | 64B V2 | 16B ks | 16B vs | 16B 0]
    // into 15 x uint4 across lanes 0..14 (ROW_BYTES = 240 = 15 * 16).
    const int k_src_base = (lane & 7) << 2;
    const uint32_t k0 = __shfl_sync(0xFFFFFFFFu, k_packed, k_src_base + 0);
    const uint32_t k1 = __shfl_sync(0xFFFFFFFFu, k_packed, k_src_base + 1);
    const uint32_t k2 = __shfl_sync(0xFFFFFFFFu, k_packed, k_src_base + 2);
    const uint32_t k3 = __shfl_sync(0xFFFFFFFFu, k_packed, k_src_base + 3);

    const int v_src_base = (lane & 3) << 3;
    const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 0)
                      | (__shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 1) << 16);
    const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 2)
                      | (__shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 3) << 16);
    const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 4)
                      | (__shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 5) << 16);
    const uint32_t v3 = __shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 6)
                      | (__shfl_sync(0xFFFFFFFFu, v_packed, v_src_base + 7) << 16);

    if (lane < 15) {
        uint4 out_u4;
        if (lane < 8) {
            out_u4 = make_uint4(k0, k1, k2, k3);
        } else if (lane < 12) {
            out_u4 = make_uint4(v0, v1, v2, v3);
        } else if (lane == 12) {
            const uint32_t ks_pair = static_cast<uint32_t>(ks_bits) | (static_cast<uint32_t>(ks_bits) << 16);
            out_u4 = make_uint4(ks_pair, ks_pair, ks_pair, ks_pair);
        } else if (lane == 13) {
            const uint32_t vs_pair = static_cast<uint32_t>(vs_bits) | (static_cast<uint32_t>(vs_bits) << 16);
            out_u4 = make_uint4(vs_pair, vs_pair, vs_pair, vs_pair);
        } else {
            out_u4 = make_uint4(0u, 0u, 0u, 0u);
        }
        reinterpret_cast<uint4*>(row_dst)[lane] = out_u4;
    }
}

// EDEN-unbiased DSA Sparse MQA K4V2 kernel for D=256.
// Exploits FWHT orthogonality:
//   - Q rotated ONCE per (m, qh) -> ZERO inverse FWHT on K during KV scan!
//   - Weighted V accumulated in rotated space -> ONE inverse FWHT on output!
template <bool SPLIT_KV>
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_cache_bytes,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    int past_len, int M, int n_heads, int topk_cap, float scale, int num_splits,
    uint32_t layer_idx,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const float* __restrict__ d_head_alpha = nullptr,
    const int32_t* __restrict__ d_row_lens = nullptr,
    const int32_t* __restrict__ d_prefix_lens = nullptr,
    const int32_t* __restrict__ d_slot_phys_base = nullptr,
    int kv_row_cap = 0)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 256;
    constexpr size_t ROW_BYTES = 240;

    const int m = blockIdx.x;
    const int q_grp = blockIdx.y;
    const int split_id = blockIdx.z;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 3;

    __shared__ float s_k[8][8][32];
    __shared__ float s_v[8][8][32];
    __shared__ int s_valid[8];

    const int qh0 = q_grp * 16 + warp * 2;
    const int qh1 = qh0 + 1;
    const bool has_h0 = (qh0 < n_heads);
    const bool has_h1 = (qh1 < n_heads);

    const uint8_t k_sign_byte = eden_rademacher_byte(layer_idx, kEdenRoleKey, lane);
    const uint8_t v_sign_byte = eden_rademacher_byte(layer_idx, kEdenRoleValue, lane);

    float q0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float q1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (has_h0) {
        const float s0 = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh0]) : scale;
        const size_t qb0 = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh0)) * D + static_cast<size_t>(d0);
        const float4 qa = *reinterpret_cast<const float4*>(q_in + qb0);
        const float4 qb = *reinterpret_cast<const float4*>(q_in + qb0 + 4);
        q0[0] = qa.x * s0; q0[1] = qa.y * s0; q0[2] = qa.z * s0; q0[3] = qa.w * s0;
        q0[4] = qb.x * s0; q0[5] = qb.y * s0; q0[6] = qb.z * s0; q0[7] = qb.w * s0;
        eden_apply_signs_8(q0, k_sign_byte);
        wht256_warp_inplace(q0, lane);
    }
    if (has_h1) {
        const float s1 = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh1]) : scale;
        const size_t qb1 = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh1)) * D + static_cast<size_t>(d0);
        const float4 qa = *reinterpret_cast<const float4*>(q_in + qb1);
        const float4 qb = *reinterpret_cast<const float4*>(q_in + qb1 + 4);
        q1[0] = qa.x * s1; q1[1] = qa.y * s1; q1[2] = qa.z * s1; q1[3] = qa.w * s1;
        q1[4] = qb.x * s1; q1[5] = qb.y * s1; q1[6] = qb.z * s1; q1[7] = qb.w * s1;
        eden_apply_signs_8(q1, k_sign_byte);
        wht256_warp_inplace(q1, lane);
    }

    const int seq_len = (d_row_lens != nullptr)
        ? d_row_lens[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m + 1);
    const bool use_remap = (d_slot_phys_base != nullptr && d_prefix_lens != nullptr);
    const int prefix_len_m = use_remap ? d_prefix_lens[m] : 0;
    const int slot_base_m  = use_remap ? d_slot_phys_base[m] : 0;
    const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);
    const int n_sel = use_sparse ? (topk_counts ? min(topk_counts[m], topk_cap) : topk_cap) : seq_len;
    const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap)) : nullptr;

    const int k_begin = SPLIT_KV ? static_cast<int>((static_cast<int64_t>(n_sel) * split_id) / num_splits) : 0;
    const int k_end   = SPLIT_KV ? static_cast<int>((static_cast<int64_t>(n_sel) * (split_id + 1)) / num_splits) : n_sel;

    float m0 = -FLT_MAX, l0 = 0.0f;
    float a0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m1 = -FLT_MAX, l1 = 0.0f;
    float a1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kb = k_begin; kb < k_end; kb += 8) {
        const int n_tile = min(8, k_end - kb);
        if (warp < n_tile) {
            const int p = use_sparse ? idx_row[kb + warp] : (kb + warp);
            const int phys_p = use_remap ? batch_logical_to_phys(p, prefix_len_m, slot_base_m) : p;
            const bool ok = (p >= 0 && p < seq_len && phys_p >= 0 && (kv_row_cap <= 0 || phys_p < kv_row_cap));
            if (lane == 0) s_valid[warp] = ok ? 1 : 0;
            if (ok) {
                const uint8_t* row = kv_cache_bytes + static_cast<size_t>(phys_p) * ROW_BYTES;
                uint32_t k_raw;
                uint16_t v_raw, ks_bits, vs_bits;
                dev_memcpy(&k_raw, row + (lane << 2), sizeof(uint32_t));
                dev_memcpy(&v_raw, row + 128 + (lane << 1), sizeof(uint16_t));
                dev_memcpy(&ks_bits, row + 192, sizeof(uint16_t));
                dev_memcpy(&vs_bits, row + 208, sizeof(uint16_t));
                float ks = nc_fp16_bits_to_f32(ks_bits);
                float vs = nc_fp16_bits_to_f32(vs_bits);
                if (!isfinite(ks)) ks = 0.0f;
                if (!isfinite(vs)) vs = 0.0f;

#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_k[warp][i][lane] = c_eden_lloyd_max_4b[(k_raw >> (i * 4)) & 0xFu] * ks;
                    s_v[warp][i][lane] = c_eden_lloyd_max_2b[(v_raw >> (i * 2)) & 3u] * vs;
                }
            }
        }
        __syncthreads();

        if (has_h0 || has_h1) {
            for (int t = 0; t < n_tile; ++t) {
                if (!s_valid[t]) continue;
                const float k0 = s_k[t][0][lane], k1 = s_k[t][1][lane], k2 = s_k[t][2][lane], k3 = s_k[t][3][lane];
                const float k4 = s_k[t][4][lane], k5 = s_k[t][5][lane], k6 = s_k[t][6][lane], k7 = s_k[t][7][lane];
                const float v0 = s_v[t][0][lane], v1 = s_v[t][1][lane], v2 = s_v[t][2][lane], v3 = s_v[t][3][lane];
                const float v4 = s_v[t][4][lane], v5 = s_v[t][5][lane], v6 = s_v[t][6][lane], v7 = s_v[t][7][lane];

                if (has_h0) {
                    float p0 = fmaf(q0[0], k0, fmaf(q0[1], k1, fmaf(q0[2], k2, fmaf(q0[3], k3,
                               fmaf(q0[4], k4, fmaf(q0[5], k5, fmaf(q0[6], k6, q0[7] * k7)))))));
                    p0 = warp_allreduce_sum(p0);
                    const float mn = fmaxf(m0, p0);
                    const float al = (l0 > 0.0f) ? __expf(m0 - mn) : 0.0f;
                    const float pw = __expf(p0 - mn);
                    l0 = l0 * al + pw;
                    a0[0] = fmaf(pw, v0, a0[0] * al); a0[1] = fmaf(pw, v1, a0[1] * al);
                    a0[2] = fmaf(pw, v2, a0[2] * al); a0[3] = fmaf(pw, v3, a0[3] * al);
                    a0[4] = fmaf(pw, v4, a0[4] * al); a0[5] = fmaf(pw, v5, a0[5] * al);
                    a0[6] = fmaf(pw, v6, a0[6] * al); a0[7] = fmaf(pw, v7, a0[7] * al);
                    m0 = mn;
                }
                if (has_h1) {
                    float p1 = fmaf(q1[0], k0, fmaf(q1[1], k1, fmaf(q1[2], k2, fmaf(q1[3], k3,
                               fmaf(q1[4], k4, fmaf(q1[5], k5, fmaf(q1[6], k6, q1[7] * k7)))))));
                    p1 = warp_allreduce_sum(p1);
                    const float mn = fmaxf(m1, p1);
                    const float al = (l1 > 0.0f) ? __expf(m1 - mn) : 0.0f;
                    const float pw = __expf(p1 - mn);
                    l1 = l1 * al + pw;
                    a1[0] = fmaf(pw, v0, a1[0] * al); a1[1] = fmaf(pw, v1, a1[1] * al);
                    a1[2] = fmaf(pw, v2, a1[2] * al); a1[3] = fmaf(pw, v3, a1[3] * al);
                    a1[4] = fmaf(pw, v4, a1[4] * al); a1[5] = fmaf(pw, v5, a1[5] * al);
                    a1[6] = fmaf(pw, v6, a1[6] * al); a1[7] = fmaf(pw, v7, a1[7] * al);
                    m1 = mn;
                }
            }
        }
        __syncthreads();
    }

    // By linearity, unrotate once per (m, qh) (or per split when SPLIT_KV=true so split_reduce stays unchanged).
    if (has_h0) {
        wht256_warp_inplace(a0, lane);
        eden_apply_signs_8(a0, v_sign_byte);
    }
    if (has_h1) {
        wht256_warp_inplace(a1, lane);
        eden_apply_signs_8(a1, v_sign_byte);
    }

    if constexpr (!SPLIT_KV) {
        if (has_h0) {
            const float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh0) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a0[0] * inv, a0[1] * inv, a0[2] * inv, a0[3] * inv);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a0[4] * inv, a0[5] * inv, a0[6] * inv, a0[7] * inv);
        }
        if (has_h1) {
            const float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh1) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a1[0] * inv, a1[1] * inv, a1[2] * inv, a1[3] * inv);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a1[4] * inv, a1[5] * inv, a1[6] * inv, a1[7] * inv);
        }
    } else {
        if (has_h0) {
            const size_t slot = (static_cast<size_t>(m) * n_heads + qh0) * static_cast<size_t>(num_splits) + split_id;
            if (lane == 0) { split_m[slot] = m0; split_l[slot] = l0; }
            float* dst = split_o + slot * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a0[0], a0[1], a0[2], a0[3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a0[4], a0[5], a0[6], a0[7]);
        }
        if (has_h1) {
            const size_t slot = (static_cast<size_t>(m) * n_heads + qh1) * static_cast<size_t>(num_splits) + split_id;
            if (lane == 0) { split_m[slot] = m1; split_l[slot] = l1; }
            float* dst = split_o + slot * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a1[0], a1[1], a1[2], a1[3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a1[4], a1[5], a1[6], a1[7]);
        }
    }
}

// FlashAttention-2 16x16x16 WMMA / m16n8k16 MMA kernel for EDEN-Unbiased K4V2 (D=256).
// Restores prefill (M >= 16) speed with exact WHT-256 orthogonality & Lloyd-Max LUTs:
//   - Q rotated ONCE in registers via eden_apply_signs_8 + wht256_warp_inplace before FP16 staging.
//   - K4 unpacked via 256-entry half2 LDS LUT (1 KiB) with scalar ks applied in FP32 post-WMMA (0 overflow).
//   - V2 scalar vs folded into s_p (0 <= p*vs <= vs <= 65504, 0 overflow); V2 unpacked via 4-codeword register LUT.
//   - Output unrotated ONCE via u_buf.s_scores reuse (0 extra LDS) in 2 waves of 8 heads + coalesced float4 stores.
//   - 22.00 KiB total LDS (same occupancy tier as non-EDEN wmma_fa2). Non-EDEN path is 100% untouched.
#if NEFON_HAS_DSA_MQA_FA2
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_k4v2_eden_d256_wmma_fa2_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_cache_bytes,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    int past_len, int M, int n_heads, int topk_cap, float scale,
    uint32_t layer_idx,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const float* __restrict__ d_head_alpha = nullptr,
    const int32_t* __restrict__ d_row_lens = nullptr,
    const int32_t* __restrict__ d_prefix_lens = nullptr,
    const int32_t* __restrict__ d_slot_phys_base = nullptr,
    int kv_row_cap = 0)
{
#if (defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 256;
    constexpr int TK = 128;
    constexpr size_t ROW_BYTES = 240;

    const int m = static_cast<int>(blockIdx.x);
    const int q_grp = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int q_base_h = q_grp * 16;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    __shared__ alignas(16) half  s_q[16][D];      //  8,192 B
    __shared__ alignas(16) half  s_p[16][TK];     //  4,096 B
    __shared__ alignas(16) union {
        float s_scores[16][TK];                   //  8,192 B (also reused in 2x8-head unrotate epilogue)
        half  s_vt[8][32][16];                    //  8,192 B
    } u_buf;
    __shared__ alignas(16) half2 s_k_lut2[256];   //  1,024 B (2 nibbles/byte -> 1 half2 LDS read)
    __shared__ int32_t  s_pos[TK];                //    512 B
    __shared__ uint16_t s_vs[TK];                 //    256 B
    __shared__ float    s_m[16];                  //     64 B
    __shared__ float    s_l[16];                  //     64 B
    __shared__ float    s_alpha[16];              //     64 B
    __shared__ float    s_qscale[16];             //     64 B (total = 22,528 B = 22.00 KiB!)

    // Populate 256-entry K4 Lloyd-Max half2 LUT once (1 coalesced store/thread).
    s_k_lut2[tid] = __floats2half2_rn(
        c_eden_lloyd_max_4b[tid & 0xFu],
        c_eden_lloyd_max_4b[(tid >> 4) & 0xFu]);

    // 1. Rotate Q[m, q_base_h..+15, 0..255] via WHT-256*S_K, then scale to FP16 max ~16.0.
    {
        const uint8_t k_sign_byte = eden_rademacher_byte(layer_idx, kEdenRoleKey, lane);
        for (int h_loc = warp; h_loc < 16; h_loc += 8) {
            const int qh = q_base_h + h_loc;
            if (qh < n_heads) {
                const float* qp = q_in + (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh)) * D;
                const float4 q0 = *reinterpret_cast<const float4*>(qp + (lane << 3));
                const float4 q1 = *reinterpret_cast<const float4*>(qp + (lane << 3) + 4);
                float qr[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                eden_apply_signs_8(qr, k_sign_byte);
                wht256_warp_inplace(qr, lane);
                float am = fmaxf(
                    fmaxf(fmaxf(fabsf(qr[0]), fabsf(qr[1])), fmaxf(fabsf(qr[2]), fabsf(qr[3]))),
                    fmaxf(fmaxf(fabsf(qr[4]), fabsf(qr[5])), fmaxf(fabsf(qr[6]), fabsf(qr[7]))));
                am = warp_allreduce_max(am);
                const float q_sc = (am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
                const float inv_q = 1.0f / q_sc;
                const half2 h0 = __floats2half2_rn(qr[0] * inv_q, qr[1] * inv_q);
                const half2 h1 = __floats2half2_rn(qr[2] * inv_q, qr[3] * inv_q);
                const half2 h2 = __floats2half2_rn(qr[4] * inv_q, qr[5] * inv_q);
                const half2 h3 = __floats2half2_rn(qr[6] * inv_q, qr[7] * inv_q);
                uint4 u4;
                u4.x = *reinterpret_cast<const uint32_t*>(&h0);
                u4.y = *reinterpret_cast<const uint32_t*>(&h1);
                u4.z = *reinterpret_cast<const uint32_t*>(&h2);
                u4.w = *reinterpret_cast<const uint32_t*>(&h3);
                *reinterpret_cast<uint4*>(&s_q[h_loc][lane << 3]) = u4;
                if (lane == 0) {
                    const float eff_scale = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh]) : scale;
                    s_qscale[h_loc] = q_sc * eff_scale;
                    s_m[h_loc] = -FLT_MAX;
                    s_l[h_loc] = 0.0f;
                }
            } else {
                *reinterpret_cast<uint4*>(&s_q[h_loc][lane << 3]) = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) {
                    s_qscale[h_loc] = 0.0f;
                    s_m[h_loc] = -FLT_MAX;
                    s_l[h_loc] = 0.0f;
                }
            }
        }
    }
    __syncthreads();

    const int seq_len = (d_row_lens != nullptr)
        ? d_row_lens[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m + 1);
    const bool use_remap = (d_slot_phys_base != nullptr && d_prefix_lens != nullptr);
    const int prefix_len_m = use_remap ? d_prefix_lens[m] : 0;
    const int slot_base_m  = use_remap ? d_slot_phys_base[m] : 0;
    const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);
    const int n_sel = use_sparse ? (topk_counts ? min(topk_counts[m], topk_cap) : topk_cap) : seq_len;
    const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap)) : nullptr;

    // Exact IEEE-754 FP16 bit patterns for Max-1960 2-bit Lloyd-Max centroids (zero VGPR/scratch):
    //   0: -1.5107422 (0xBE0B), 1: -0.4528809 (0xB73F), 2: +0.4528809 (0x373F), 3: +1.5107422 (0x3E0B)
    auto eden_v2_half = [](uint32_t q) -> half {
        const uint16_t mag  = ((q ^ (q >> 1)) & 1u) ? 0x373Fu : 0x3E0Bu;
        const uint16_t sign = (q & 2u) ? 0x0000u : 0x8000u;
        const uint16_t bits = static_cast<uint16_t>(mag | sign);
        half h;
        dev_memcpy(&h, &bits, sizeof(half));
        return h;
    };

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    hf::wmma_fv8_t o_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hf::wmma_fv8_t o_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto unpack8_k4_eden_h2 = [&](uint32_t u, half2* out4) {
        out4[0] = s_k_lut2[ u        & 0xFFu];
        out4[1] = s_k_lut2[(u >>  8) & 0xFFu];
        out4[2] = s_k_lut2[(u >> 16) & 0xFFu];
        out4[3] = s_k_lut2[(u >> 24) & 0xFFu];
    };
#else
    float o_acc[2][2][4] = {}; // [dh: 0..1][nh: 0..1][d0..d3]
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;
#endif

    for (int kb = 0; kb < n_sel; kb += TK) {
        // Phase A: Resolve key positions, cache sanitized V scale, and compute QK^T [16, 128]
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        const int t_loc = (warp << 4) + l16;
        const int k_idx = kb + t_loc;
        int32_t p = -1;
        if (k_idx < n_sel) {
            const int32_t raw_p = use_sparse ? idx_row[k_idx] : k_idx;
            if (raw_p >= 0 && raw_p < seq_len) {
                const int32_t phys_p = use_remap ? batch_logical_to_phys(raw_p, prefix_len_m, slot_base_m) : raw_p;
                if (phys_p >= 0 && (kv_row_cap <= 0 || phys_p < kv_row_cap)) p = phys_p;
            }
        }
        const bool k_valid = (p >= 0);
        const size_t k_off = k_valid ? (static_cast<size_t>(p) * ROW_BYTES) : 0ULL;

        float ks = 0.0f;
        uint16_t vs_bits = 0u;
        if (k_valid) {
            uint16_t ks_bits = 0u;
            dev_memcpy(&ks_bits, kv_cache_bytes + k_off + 192, sizeof(uint16_t));
            dev_memcpy(&vs_bits, kv_cache_bytes + k_off + 208, sizeof(uint16_t));
            ks = nc_fp16_bits_to_f32(ks_bits);
            if (!isfinite(ks)) ks = 0.0f;
            if ((vs_bits & 0x7C00u) == 0x7C00u) vs_bits = 0u;
        }
        if (hi == 0) {
            s_pos[t_loc] = p;
            s_vs[t_loc]  = vs_bits;
        }

        hf::wmma_fv8_t s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks_i = 0; ks_i < 16; ++ks_i) {
            hf::wmma_hv_t k_hv;
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
            uint32_t pk = 0u;
            if (k_valid) pk = __ldg(reinterpret_cast<const uint32_t*>(kv_cache_bytes + k_off + (ks_i << 3) + (hi << 2)));
            half2 tmp4[4];
            unpack8_k4_eden_h2(pk, tmp4);
            k_hv = *reinterpret_cast<const hf::wmma_hv_t*>(tmp4);
#else
            uint2 pk = make_uint2(0u, 0u);
            if (k_valid) pk = __ldg(reinterpret_cast<const uint2*>(kv_cache_bytes + k_off + (ks_i << 3)));
            half2 tmp8[8];
            unpack8_k4_eden_h2(pk.x, tmp8);
            unpack8_k4_eden_h2(pk.y, tmp8 + 4);
            k_hv = *reinterpret_cast<const hf::wmma_hv_t*>(tmp8);
#endif
            s_acc = hf::wmma_f16_f32_16x16x16(hf::ld_wmma_hv(&s_q[l16][ks_i << 4], hi), k_hv, s_acc);
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h_loc = hf::wmma_acc_row(i, hi);
            u_buf.s_scores[h_loc][t_loc] = k_valid ? (s_acc[i] * ks * s_qscale[h_loc]) : -1e30f;
        }
#else
        if (lane < 16) {
            const int t_loc = (warp << 4) + lane;
            const int k_idx = kb + t_loc;
            int32_t p = -1;
            uint16_t vs_bits = 0u;
            if (k_idx < n_sel) {
                const int32_t raw_p = use_sparse ? idx_row[k_idx] : k_idx;
                if (raw_p >= 0 && raw_p < seq_len) {
                    const int32_t phys_p = use_remap ? batch_logical_to_phys(raw_p, prefix_len_m, slot_base_m) : raw_p;
                    if (phys_p >= 0 && (kv_row_cap <= 0 || phys_p < kv_row_cap)) {
                        p = phys_p;
                        dev_memcpy(&vs_bits, kv_cache_bytes + static_cast<size_t>(p) * ROW_BYTES + 208, sizeof(uint16_t));
                        if ((vs_bits & 0x7C00u) == 0x7C00u) vs_bits = 0u;
                    }
                }
            }
            s_pos[t_loc] = p;
            s_vs[t_loc]  = vs_bits;
        }
        __syncwarp();
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const int t_key = (warp << 4) + (nh << 3) + gid;
            const int32_t p = s_pos[t_key];
            const bool k_valid = (p >= 0);
            const size_t k_off = k_valid ? (static_cast<size_t>(p) * ROW_BYTES) : 0ULL;
            float ks = 0.0f;
            if (k_valid) {
                uint16_t ks_bits = 0u;
                dev_memcpy(&ks_bits, kv_cache_bytes + k_off + 192, sizeof(uint16_t));
                ks = nc_fp16_bits_to_f32(ks_bits);
                if (!isfinite(ks)) ks = 0.0f;
            }
            float sd[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks_i = 0; ks_i < 16; ++ks_i) {
                half2 h0 = __float2half2_rn(0.0f);
                half2 h1 = __float2half2_rn(0.0f);
                if (k_valid) {
                    h0 = s_k_lut2[__ldg(kv_cache_bytes + k_off + ks_i * 8 + tid4)];
                    h1 = s_k_lut2[__ldg(kv_cache_bytes + k_off + ks_i * 8 + 4 + tid4)];
                }
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&h0);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&h1);
                const int d_off = ks_i << 4;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][d_off + tid4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][d_off + tid4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[gid][d_off + tid4 * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][d_off + tid4 * 2 + 8]);
                hf::mma_m16n8k16_f32_f16(sd[0], sd[1], sd[2], sd[3], a0, a1, a2, a3, b0, b1);
            }
            const int t0 = (warp << 4) + (nh << 3) + tid4 * 2;
            const int t1 = t0 + 1;
            const bool v0 = (s_pos[t0] >= 0);
            const bool v1 = (s_pos[t1] >= 0);
            u_buf.s_scores[gid][t0]     = v0 ? (sd[0] * ks * s_qscale[gid])     : -1e30f;
            u_buf.s_scores[gid][t1]     = v1 ? (sd[1] * ks * s_qscale[gid])     : -1e30f;
            u_buf.s_scores[gid + 8][t0] = v0 ? (sd[2] * ks * s_qscale[gid + 8]) : -1e30f;
            u_buf.s_scores[gid + 8][t1] = v1 ? (sd[3] * ks * s_qscale[gid + 8]) : -1e30f;
        }
#endif
        __syncthreads(); // Barrier #1: s_scores, s_pos & s_vs ready

        // Phase B: Online softmax once per TK=128 tile; fold per-key V scale into s_p (l_tile stays unscaled!)
        const float vs0 = nc_fp16_bits_to_f32(s_vs[lane]);
        const float vs1 = nc_fp16_bits_to_f32(s_vs[lane + 32]);
        const float vs2 = nc_fp16_bits_to_f32(s_vs[lane + 64]);
        const float vs3 = nc_fp16_bits_to_f32(s_vs[lane + 96]);
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = warp * 2 + ri;
            const float x0 = u_buf.s_scores[r][lane];
            const float x1 = u_buf.s_scores[r][lane + 32];
            const float x2 = u_buf.s_scores[r][lane + 64];
            const float x3 = u_buf.s_scores[r][lane + 96];
            float m_tile = warp_allreduce_max(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)));
            if (m_tile <= -1e29f) {
                s_p[r][lane]      = __float2half_rn(0.0f);
                s_p[r][lane + 32] = __float2half_rn(0.0f);
                s_p[r][lane + 64] = __float2half_rn(0.0f);
                s_p[r][lane + 96] = __float2half_rn(0.0f);
                if (lane == 0) s_alpha[r] = 1.0f;
            } else {
                const float m_prev = s_m[r];
                const float l_prev = s_l[r];
                const float m_new  = fmaxf(m_prev, m_tile);
                const float alpha  = (l_prev > 0.0f) ? __expf(m_prev - m_new) : 0.0f;
                const float p0 = (x0 > -1e29f) ? __expf(x0 - m_new) : 0.0f;
                const float p1 = (x1 > -1e29f) ? __expf(x1 - m_new) : 0.0f;
                const float p2 = (x2 > -1e29f) ? __expf(x2 - m_new) : 0.0f;
                const float p3 = (x3 > -1e29f) ? __expf(x3 - m_new) : 0.0f;
                const float l_tile = warp_allreduce_sum(p0 + p1 + p2 + p3);
                s_p[r][lane]      = __float2half_rn(p0 * vs0);
                s_p[r][lane + 32] = __float2half_rn(p1 * vs1);
                s_p[r][lane + 64] = __float2half_rn(p2 * vs2);
                s_p[r][lane + 96] = __float2half_rn(p3 * vs3);
                if (lane == 0) {
                    s_m[r] = m_new;
                    s_l[r] = l_prev * alpha + l_tile;
                    s_alpha[r] = alpha;
                }
            }
        }
        __syncthreads(); // Barrier #2: s_p & s_alpha ready; safe to reuse u_buf as s_vt

        // Phase C: Rescale O_acc (once per 128 keys!) + PV [16, 128] @ [128, 256]
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float al = s_alpha[hf::wmma_acc_row(i, hi)];
            o_acc0[i] *= al;
            o_acc1[i] *= al;
        }
#else
        const float al_lo = s_alpha[gid];
        const float al_hi = s_alpha[gid + 8];
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                o_acc[dh][nh][0] *= al_lo; o_acc[dh][nh][1] *= al_lo;
                o_acc[dh][nh][2] *= al_hi; o_acc[dh][nh][3] *= al_hi;
            }
        }
#endif

        // 8 sub-tiles of 16 keys; warp w owns u_buf.s_vt[warp] exclusively (0 CTA barriers inside!).
        for (int sub = 0; sub < 8; ++sub) {
            const int t0 = sub * 16;
            const int32_t p = (hi == 0) ? s_pos[t0 + l16] : -1;
            const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, p >= 0);
            if (vmask == 0u) continue;

            if (hi == 0) {
                if (p >= 0) {
                    const uint8_t* v_row = kv_cache_bytes + static_cast<size_t>(p) * ROW_BYTES;
                    uint2 v_raw;
                    dev_memcpy(&v_raw, v_row + 128 + warp * 8, sizeof(uint2));
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
                    // Two codes per v_perm_b32: the 4 FP16 centroids are an 8-byte table (same bits as eden_v2_half).
                    auto v2_pair = [](uint32_t w, int i) -> uint32_t {
                        const uint32_t n = (w >> (i * 4)) & 0xFu;
                        const uint32_t sel = ((n | (n << 14)) & 0x00030003u) * 0x0202u + 0x01000100u;
                        return __builtin_amdgcn_perm(0x3E0B373Fu, 0xB73FBE0Bu, sel);
                    };
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t px = v2_pair(v_raw.x, i);
                        const uint32_t py = v2_pair(v_raw.y, i);
                        auto put = [&](int r, uint32_t bits) {
                            const uint16_t b16 = static_cast<uint16_t>(bits);
                            dev_memcpy(&u_buf.s_vt[warp][r][l16], &b16, sizeof(half));
                        };
                        put(2 * i,      px);
                        put(2 * i + 1,  px >> 16);
                        put(2 * i + 16, py);
                        put(2 * i + 17, py >> 16);
                    }
#else
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        u_buf.s_vt[warp][i][l16]      = eden_v2_half((v_raw.x >> (i * 2)) & 3u);
                        u_buf.s_vt[warp][16 + i][l16] = eden_v2_half((v_raw.y >> (i * 2)) & 3u);
                    }
#endif
                } else {
                    const half hz = __float2half_rn(0.0f);
#pragma unroll
                    for (int i = 0; i < 32; ++i) u_buf.s_vt[warp][i][l16] = hz;
                }
            }
            __syncwarp();

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
            const hf::wmma_hv_t p_hv = hf::ld_wmma_hv(&s_p[l16][t0], hi);
            o_acc0 = hf::wmma_f16_f32_16x16x16(p_hv, hf::ld_wmma_hv(&u_buf.s_vt[warp][l16][0], hi), o_acc0);
            o_acc1 = hf::wmma_f16_f32_16x16x16(p_hv, hf::ld_wmma_hv(&u_buf.s_vt[warp][16 + l16][0], hi), o_acc1);
#else
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][t0 + tid4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][t0 + tid4 * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][t0 + tid4 * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][t0 + tid4 * 2 + 8]);
#pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
                for (int nh = 0; nh < 2; ++nh) {
                    const int d_loc = dh * 16 + nh * 8 + gid;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u_buf.s_vt[warp][d_loc][tid4 * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u_buf.s_vt[warp][d_loc][tid4 * 2 + 8]);
                    hf::mma_m16n8k16_f32_f16(
                        o_acc[dh][nh][0], o_acc[dh][nh][1], o_acc[dh][nh][2], o_acc[dh][nh][3],
                        a0, a1, a2, a3, b0, b1);
                }
            }
#endif
            __syncwarp();
        }

        if (kb + TK < n_sel) {
            __syncthreads(); // Barrier #3: u_buf.s_vt reads complete before next s_scores write
        }
    }

    // Epilogue: By linearity, unrotate once per head in 2 waves of 8 heads reusing u_buf.s_scores (8 KiB, 0 extra LDS).
    __syncthreads(); // Ensure all u_buf.s_vt reads are complete before reusing as s_out.
    const uint8_t v_sign_byte = eden_rademacher_byte(layer_idx, kEdenRoleValue, lane);
    float* s_out = &u_buf.s_scores[0][0];
#pragma unroll
    for (int hw = 0; hw < 2; ++hw) {
        const int h_base = hw * 8;
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h_loc = hf::wmma_acc_row(i, hi);
            if (h_loc >= h_base && h_loc < h_base + 8) {
                const int d_base = (h_loc - h_base) * D + warp * 32 + l16;
                s_out[d_base]      = o_acc0[i];
                s_out[d_base + 16] = o_acc1[i];
            }
        }
#else
        const int h_loc_w = (hw == 0) ? gid : (gid + 8);
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                const int d_col = warp * 32 + dh * 16 + nh * 8 + tid4 * 2;
                float* sdst = s_out + (h_loc_w - h_base) * D + d_col;
                sdst[0] = (hw == 0) ? o_acc[dh][nh][0] : o_acc[dh][nh][2];
                sdst[1] = (hw == 0) ? o_acc[dh][nh][1] : o_acc[dh][nh][3];
            }
        }
#endif
        __syncthreads();

        const int h_loc = h_base + warp;
        const int qh = q_base_h + h_loc;
        if (qh < n_heads) {
            const int d0 = lane << 3;
            const float4 oa = *reinterpret_cast<const float4*>(s_out + warp * D + d0);
            const float4 ob = *reinterpret_cast<const float4*>(s_out + warp * D + d0 + 4);
            float ov[8] = {oa.x, oa.y, oa.z, oa.w, ob.x, ob.y, ob.z, ob.w};
            wht256_warp_inplace(ov, lane);
            eden_apply_signs_8(ov, v_sign_byte);
            const float inv = (s_l[h_loc] > 0.0f) ? (1.0f / s_l[h_loc]) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(ov[0] * inv, ov[1] * inv, ov[2] * inv, ov[3] * inv);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(ov[4] * inv, ov[5] * inv, ov[6] * inv, ov[7] * inv);
        }
        if (hw == 0) {
            __syncthreads();
        }
    }
#else
    (void)q_in; (void)kv_cache_bytes; (void)topk_idx; (void)topk_counts;
    (void)out_f32; (void)past_len; (void)M; (void)n_heads; (void)topk_cap;
    (void)scale; (void)layer_idx; (void)d_past_len; (void)d_early_stop; (void)d_head_alpha;
    (void)d_row_lens; (void)d_prefix_lens; (void)d_slot_phys_base; (void)kv_row_cap;
#endif
}
#endif // NEFON_HAS_DSA_MQA_FA2

// 32-head EDEN-unbiased DSA Sparse MQA K4V2 WMMA FA2 kernel (D=256, TK=128).
// Shares every random 240 B KV row, idx_row lookup, K4 LUT unpack, and V2 v_perm_b32 unpack
// across ALL 32 Q-heads in 1 CTA (2x fewer random KV reads at 256K/512K vs 16-head grid=(M,2)).
// Reuses u_buf.s_scores[16][128] (8 KiB) across the two 16-head softmax halves -> 35,072 B LDS
// (3 CTAs/WGP = 6 waves/SIMD on gfx1100, vs 42.25 KiB -> 2 CTAs/WGP).
// Preserves 100% of W19-2's d_row_lens / d_prefix_lens / d_slot_phys_base / kv_row_cap support.
#if NEFON_HAS_DSA_MQA_FA2 && defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_k4v2_eden_d256_wmma_fa2_h32_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_cache_bytes,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    int past_len, int M, int n_heads, int topk_cap, float scale,
    uint32_t layer_idx,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const float* __restrict__ d_head_alpha = nullptr,
    const int32_t* __restrict__ d_row_lens = nullptr,
    const int32_t* __restrict__ d_prefix_lens = nullptr,
    const int32_t* __restrict__ d_slot_phys_base = nullptr,
    int kv_row_cap = 0)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 256;
    constexpr int TK = 128;
    constexpr size_t ROW_BYTES = 240;

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    __shared__ alignas(16) half  s_q[32][D];      // 16,384 B
    __shared__ alignas(16) half  s_p[32][TK];     //  8,192 B
    __shared__ alignas(16) union {
        float s_scores[16][TK];                   //  8,192 B (reused across 2x16-head softmax & 4x8-head unrotate)
        half  s_vt[8][32][16];                    //  8,192 B
    } u_buf;
    __shared__ alignas(16) half2 s_k_lut2[256];   //  1,024 B
    __shared__ int32_t  s_pos[TK];                //    512 B
    __shared__ uint16_t s_vs[TK];                 //    256 B
    __shared__ float    s_m[32];                  //    128 B
    __shared__ float    s_l[32];                  //    128 B
    __shared__ float    s_alpha[32];              //    128 B
    __shared__ float    s_qscale[32];             //    128 B (total = 35,072 B -> 3 CTAs/WGP!)

    s_k_lut2[tid] = __floats2half2_rn(
        c_eden_lloyd_max_4b[tid & 0xFu],
        c_eden_lloyd_max_4b[(tid >> 4) & 0xFu]);

    // 1. Rotate all 32 Q heads once into s_q[32][256] (WHT-256 * S_K, FP16 max ~16.0).
    {
        const uint8_t k_sign_byte = eden_rademacher_byte(layer_idx, kEdenRoleKey, lane);
        for (int qh = warp; qh < 32; qh += 8) {
            if (qh < n_heads) {
                const float* qp = q_in + (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh)) * D;
                const float4 q0 = *reinterpret_cast<const float4*>(qp + (lane << 3));
                const float4 q1 = *reinterpret_cast<const float4*>(qp + (lane << 3) + 4);
                float qr[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                eden_apply_signs_8(qr, k_sign_byte);
                wht256_warp_inplace(qr, lane);
                float am = fmaxf(
                    fmaxf(fmaxf(fabsf(qr[0]), fabsf(qr[1])), fmaxf(fabsf(qr[2]), fabsf(qr[3]))),
                    fmaxf(fmaxf(fabsf(qr[4]), fabsf(qr[5])), fmaxf(fabsf(qr[6]), fabsf(qr[7]))));
                am = warp_allreduce_max(am);
                const float q_sc = (am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
                const float inv_q = 1.0f / q_sc;
                const half2 h0 = __floats2half2_rn(qr[0] * inv_q, qr[1] * inv_q);
                const half2 h1 = __floats2half2_rn(qr[2] * inv_q, qr[3] * inv_q);
                const half2 h2 = __floats2half2_rn(qr[4] * inv_q, qr[5] * inv_q);
                const half2 h3 = __floats2half2_rn(qr[6] * inv_q, qr[7] * inv_q);
                uint4 u4;
                u4.x = *reinterpret_cast<const uint32_t*>(&h0);
                u4.y = *reinterpret_cast<const uint32_t*>(&h1);
                u4.z = *reinterpret_cast<const uint32_t*>(&h2);
                u4.w = *reinterpret_cast<const uint32_t*>(&h3);
                *reinterpret_cast<uint4*>(&s_q[qh][lane << 3]) = u4;
                if (lane == 0) {
                    const float eff_scale = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh]) : scale;
                    s_qscale[qh] = q_sc * eff_scale;
                    s_m[qh] = -FLT_MAX;
                    s_l[qh] = 0.0f;
                }
            } else {
                *reinterpret_cast<uint4*>(&s_q[qh][lane << 3]) = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) {
                    s_qscale[qh] = 0.0f;
                    s_m[qh] = -FLT_MAX;
                    s_l[qh] = 0.0f;
                }
            }
        }
    }
    __syncthreads();

    const int seq_len = (d_row_lens != nullptr)
        ? d_row_lens[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m + 1);
    const bool use_remap = (d_slot_phys_base != nullptr && d_prefix_lens != nullptr);
    const int prefix_len_m = use_remap ? d_prefix_lens[m] : 0;
    const int slot_base_m  = use_remap ? d_slot_phys_base[m] : 0;
    const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);
    const int n_sel = use_sparse ? (topk_counts ? min(topk_counts[m], topk_cap) : topk_cap) : seq_len;
    const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap)) : nullptr;

    hf::wmma_fv8_t o_acc0_h0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hf::wmma_fv8_t o_acc1_h0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hf::wmma_fv8_t o_acc0_h1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hf::wmma_fv8_t o_acc1_h1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto unpack8_k4_eden_h2 = [&](uint32_t u, half2* out4) {
        out4[0] = s_k_lut2[ u        & 0xFFu];
        out4[1] = s_k_lut2[(u >>  8) & 0xFFu];
        out4[2] = s_k_lut2[(u >> 16) & 0xFFu];
        out4[3] = s_k_lut2[(u >> 24) & 0xFFu];
    };

    for (int kb = 0; kb < n_sel; kb += TK) {
        // Phase A: Load & unpack each K4 row ONCE and multiply against BOTH 16-head Q groups!
        const int t_loc = (warp << 4) + l16;
        const int k_idx = kb + t_loc;
        int32_t p = -1;
        if (k_idx < n_sel) {
            const int32_t raw_p = use_sparse ? idx_row[k_idx] : k_idx;
            if (raw_p >= 0 && raw_p < seq_len) {
                const int32_t phys_p = use_remap ? batch_logical_to_phys(raw_p, prefix_len_m, slot_base_m) : raw_p;
                if (phys_p >= 0 && (kv_row_cap <= 0 || phys_p < kv_row_cap)) p = phys_p;
            }
        }
        const bool k_valid = (p >= 0);
        const size_t k_off = k_valid ? (static_cast<size_t>(p) * ROW_BYTES) : 0ULL;

        float ks = 0.0f;
        uint16_t vs_bits = 0u;
        if (k_valid) {
            uint16_t ks_bits = 0u;
            dev_memcpy(&ks_bits, kv_cache_bytes + k_off + 192, sizeof(uint16_t));
            dev_memcpy(&vs_bits, kv_cache_bytes + k_off + 208, sizeof(uint16_t));
            ks = nc_fp16_bits_to_f32(ks_bits);
            if (!isfinite(ks)) ks = 0.0f;
            if ((vs_bits & 0x7C00u) == 0x7C00u) vs_bits = 0u;
        }
        if (hi == 0) {
            s_pos[t_loc] = p;
            s_vs[t_loc]  = vs_bits;
        }

        hf::wmma_fv8_t s_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        hf::wmma_fv8_t s_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks_i = 0; ks_i < 16; ++ks_i) {
            hf::wmma_hv_t k_hv;
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
            uint32_t pk = 0u;
            if (k_valid) pk = __ldg(reinterpret_cast<const uint32_t*>(kv_cache_bytes + k_off + (ks_i << 3) + (hi << 2)));
            half2 tmp4[4];
            unpack8_k4_eden_h2(pk, tmp4);
            k_hv = *reinterpret_cast<const hf::wmma_hv_t*>(tmp4);
#else
            uint2 pk = make_uint2(0u, 0u);
            if (k_valid) pk = __ldg(reinterpret_cast<const uint2*>(kv_cache_bytes + k_off + (ks_i << 3)));
            half2 tmp8[8];
            unpack8_k4_eden_h2(pk.x, tmp8);
            unpack8_k4_eden_h2(pk.y, tmp8 + 4);
            k_hv = *reinterpret_cast<const hf::wmma_hv_t*>(tmp8);
#endif
            s_acc0 = hf::wmma_f16_f32_16x16x16(hf::ld_wmma_hv(&s_q[l16][ks_i << 4], hi), k_hv, s_acc0);
            s_acc1 = hf::wmma_f16_f32_16x16x16(hf::ld_wmma_hv(&s_q[16 + l16][ks_i << 4], hi), k_hv, s_acc1);
        }

        // Phase B0 (heads 0..15)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h_loc = hf::wmma_acc_row(i, hi);
            u_buf.s_scores[h_loc][t_loc] = k_valid ? (s_acc0[i] * ks * s_qscale[h_loc]) : -1e30f;
        }
        __syncthreads();

        const float vs0 = nc_fp16_bits_to_f32(s_vs[lane]);
        const float vs1 = nc_fp16_bits_to_f32(s_vs[lane + 32]);
        const float vs2 = nc_fp16_bits_to_f32(s_vs[lane + 64]);
        const float vs3 = nc_fp16_bits_to_f32(s_vs[lane + 96]);
        auto run_softmax_16 = [&](int h_off) {
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r = warp * 2 + ri;
                const int h = h_off + r;
                const float x0 = u_buf.s_scores[r][lane];
                const float x1 = u_buf.s_scores[r][lane + 32];
                const float x2 = u_buf.s_scores[r][lane + 64];
                const float x3 = u_buf.s_scores[r][lane + 96];
                float m_tile = warp_allreduce_max(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)));
                if (m_tile <= -1e29f) {
                    s_p[h][lane]      = __float2half_rn(0.0f);
                    s_p[h][lane + 32] = __float2half_rn(0.0f);
                    s_p[h][lane + 64] = __float2half_rn(0.0f);
                    s_p[h][lane + 96] = __float2half_rn(0.0f);
                    if (lane == 0) s_alpha[h] = 1.0f;
                } else {
                    const float m_prev = s_m[h];
                    const float l_prev = s_l[h];
                    const float m_new  = fmaxf(m_prev, m_tile);
                    const float alpha  = (l_prev > 0.0f) ? __expf(m_prev - m_new) : 0.0f;
                    const float p0 = (x0 > -1e29f) ? __expf(x0 - m_new) : 0.0f;
                    const float p1 = (x1 > -1e29f) ? __expf(x1 - m_new) : 0.0f;
                    const float p2 = (x2 > -1e29f) ? __expf(x2 - m_new) : 0.0f;
                    const float p3 = (x3 > -1e29f) ? __expf(x3 - m_new) : 0.0f;
                    const float l_tile = warp_allreduce_sum(p0 + p1 + p2 + p3);
                    s_p[h][lane]      = __float2half_rn(p0 * vs0);
                    s_p[h][lane + 32] = __float2half_rn(p1 * vs1);
                    s_p[h][lane + 64] = __float2half_rn(p2 * vs2);
                    s_p[h][lane + 96] = __float2half_rn(p3 * vs3);
                    if (lane == 0) {
                        s_m[h] = m_new;
                        s_l[h] = l_prev * alpha + l_tile;
                        s_alpha[h] = alpha;
                    }
                }
            }
        };
        run_softmax_16(0);
        __syncthreads();

        // Phase B1 (heads 16..31) reusing u_buf.s_scores and vs0..vs3
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h_loc = hf::wmma_acc_row(i, hi);
            u_buf.s_scores[h_loc][t_loc] = k_valid ? (s_acc1[i] * ks * s_qscale[16 + h_loc]) : -1e30f;
        }
        __syncthreads();
        run_softmax_16(16);
        __syncthreads();

        // Phase C: Rescale all 32 heads + load/unpack V2 ONCE for both 16-head groups!
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = hf::wmma_acc_row(i, hi);
            const float al0 = s_alpha[r];
            const float al1 = s_alpha[16 + r];
            o_acc0_h0[i] *= al0;
            o_acc1_h0[i] *= al0;
            o_acc0_h1[i] *= al1;
            o_acc1_h1[i] *= al1;
        }

        for (int sub = 0; sub < 8; ++sub) {
            const int t0 = sub * 16;
            const int32_t ps = (hi == 0) ? s_pos[t0 + l16] : -1;
            const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, ps >= 0);
            if (vmask == 0u) continue;

            if (hi == 0) {
                if (ps >= 0) {
                    const uint8_t* v_row = kv_cache_bytes + static_cast<size_t>(ps) * ROW_BYTES;
                    uint2 v_raw;
                    dev_memcpy(&v_raw, v_row + 128 + warp * 8, sizeof(uint2));
                    auto v2_pair = [](uint32_t w, int i) -> uint32_t {
                        const uint32_t n = (w >> (i * 4)) & 0xFu;
                        const uint32_t sel = ((n | (n << 14)) & 0x00030003u) * 0x0202u + 0x01000100u;
                        return __builtin_amdgcn_perm(0x3E0B373Fu, 0xB73FBE0Bu, sel);
                    };
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t px = v2_pair(v_raw.x, i);
                        const uint32_t py = v2_pair(v_raw.y, i);
                        auto put = [&](int r, uint32_t bits) {
                            const uint16_t b16 = static_cast<uint16_t>(bits);
                            dev_memcpy(&u_buf.s_vt[warp][r][l16], &b16, sizeof(half));
                        };
                        put(2 * i,      px);
                        put(2 * i + 1,  px >> 16);
                        put(2 * i + 16, py);
                        put(2 * i + 17, py >> 16);
                    }
                } else {
                    const half hz = __float2half_rn(0.0f);
#pragma unroll
                    for (int i = 0; i < 32; ++i) u_buf.s_vt[warp][i][l16] = hz;
                }
            }
            __syncwarp();

            const hf::wmma_hv_t vt0 = hf::ld_wmma_hv(&u_buf.s_vt[warp][l16][0], hi);
            const hf::wmma_hv_t vt1 = hf::ld_wmma_hv(&u_buf.s_vt[warp][16 + l16][0], hi);
            const hf::wmma_hv_t p_hv0 = hf::ld_wmma_hv(&s_p[l16][t0], hi);
            o_acc0_h0 = hf::wmma_f16_f32_16x16x16(p_hv0, vt0, o_acc0_h0);
            o_acc1_h0 = hf::wmma_f16_f32_16x16x16(p_hv0, vt1, o_acc1_h0);
            const hf::wmma_hv_t p_hv1 = hf::ld_wmma_hv(&s_p[16 + l16][t0], hi);
            o_acc0_h1 = hf::wmma_f16_f32_16x16x16(p_hv1, vt0, o_acc0_h1);
            o_acc1_h1 = hf::wmma_f16_f32_16x16x16(p_hv1, vt1, o_acc1_h1);
            __syncwarp();
        }

        if (kb + TK < n_sel) {
            __syncthreads();
        }
    }

    // Epilogue: unrotate in 4 waves of 8 heads reusing u_buf.s_scores (8 KiB, 0 extra LDS).
    __syncthreads();
    const uint8_t v_sign_byte = eden_rademacher_byte(layer_idx, kEdenRoleValue, lane);
    float* s_out = &u_buf.s_scores[0][0];
#pragma unroll
    for (int hw = 0; hw < 4; ++hw) {
        const int h_base = hw * 8;
        const int local_base = (hw & 1) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h_loc = hf::wmma_acc_row(i, hi);
            if (h_loc >= local_base && h_loc < local_base + 8) {
                const int d_base = (h_loc - local_base) * D + warp * 32 + l16;
                s_out[d_base]      = (hw < 2) ? o_acc0_h0[i] : o_acc0_h1[i];
                s_out[d_base + 16] = (hw < 2) ? o_acc1_h0[i] : o_acc1_h1[i];
            }
        }
        __syncthreads();

        const int qh = h_base + warp;
        if (qh < n_heads) {
            const int d0 = lane << 3;
            const float4 oa = *reinterpret_cast<const float4*>(s_out + warp * D + d0);
            const float4 ob = *reinterpret_cast<const float4*>(s_out + warp * D + d0 + 4);
            float ov[8] = {oa.x, oa.y, oa.z, oa.w, ob.x, ob.y, ob.z, ob.w};
            wht256_warp_inplace(ov, lane);
            eden_apply_signs_8(ov, v_sign_byte);
            const float inv = (s_l[qh] > 0.0f) ? (1.0f / s_l[qh]) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(ov[0] * inv, ov[1] * inv, ov[2] * inv, ov[3] * inv);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(ov[4] * inv, ov[5] * inv, ov[6] * inv, ov[7] * inv);
        }
        if (hw < 3) {
            __syncthreads();
        }
    }
}

// Register-resident Split-K reducer + single-pass WHT-256 unrotation for EDEN-unbiased K4V2 (D=256).
// Pairs with dsa_sparse_mqa_k4v2_eden_d256_wmma_fa2_h32_splitk_kernel (split_o stays in rotated space,
// so WHT-256 + Rademacher sign unrotate runs ONCE per (m, qh) instead of S times).
// 1 Wave32 per (m, qh): 0 B LDS, 0 CTA barriers, handles num_splits <= DSA_FAST_MAX_SPLITS (64).
__global__ __launch_bounds__(32)
void dsa_mqa_split_reduce_eden_d256_kernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    float* __restrict__ out_f32,
    int M, int n_heads, int num_splits,
    uint32_t layer_idx,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 256;
    const int m = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    if (m >= M || qh >= n_heads || num_splits <= 0 || num_splits > DSA_FAST_MAX_SPLITS) return;
    const int lane = threadIdx.x & 31;
    const int d0 = lane << 3;

    const size_t base_slot = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh))
                           * static_cast<size_t>(num_splits);
    const float m_a = (lane < num_splits) ? split_m[base_slot + lane] : -FLT_MAX;
    const float l_a = (lane < num_splits) ? split_l[base_slot + lane] : 0.0f;
    const float m_b = (lane + 32 < num_splits) ? split_m[base_slot + lane + 32] : -FLT_MAX;
    const float l_b = (lane + 32 < num_splits) ? split_l[base_slot + lane + 32] : 0.0f;

    float m_local = -FLT_MAX;
    if (l_a > 0.0f) m_local = fmaxf(m_local, m_a);
    if (l_b > 0.0f) m_local = fmaxf(m_local, m_b);
    const float m_tot = warp_allreduce_max(m_local);

    const float sc_a = (l_a > 0.0f) ? __expf(m_a - m_tot) : 0.0f;
    const float sc_b = (l_b > 0.0f) ? __expf(m_b - m_tot) : 0.0f;
    const float l_tot = warp_allreduce_sum(l_a * sc_a + l_b * sc_b);

    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int n_lo = (num_splits < 32) ? num_splits : 32;
    for (int s = 0; s < n_lo; ++s) {
        const float sc = __shfl_sync(0xFFFFFFFFu, sc_a, s);
        if (sc > 0.0f) {
            const float* src = split_o + (base_slot + static_cast<size_t>(s)) * D + d0;
            const float4 oa = *reinterpret_cast<const float4*>(src);
            const float4 ob = *reinterpret_cast<const float4*>(src + 4);
            o[0] = fmaf(sc, oa.x, o[0]); o[1] = fmaf(sc, oa.y, o[1]);
            o[2] = fmaf(sc, oa.z, o[2]); o[3] = fmaf(sc, oa.w, o[3]);
            o[4] = fmaf(sc, ob.x, o[4]); o[5] = fmaf(sc, ob.y, o[5]);
            o[6] = fmaf(sc, ob.z, o[6]); o[7] = fmaf(sc, ob.w, o[7]);
        }
    }
    if (num_splits > 32) {
        for (int s = 32; s < num_splits; ++s) {
            const float sc = __shfl_sync(0xFFFFFFFFu, sc_b, s - 32);
            if (sc > 0.0f) {
                const float* src = split_o + (base_slot + static_cast<size_t>(s)) * D + d0;
                const float4 oa = *reinterpret_cast<const float4*>(src);
                const float4 ob = *reinterpret_cast<const float4*>(src + 4);
                o[0] = fmaf(sc, oa.x, o[0]); o[1] = fmaf(sc, oa.y, o[1]);
                o[2] = fmaf(sc, oa.z, o[2]); o[3] = fmaf(sc, oa.w, o[3]);
                o[4] = fmaf(sc, ob.x, o[4]); o[5] = fmaf(sc, ob.y, o[5]);
                o[6] = fmaf(sc, ob.z, o[6]); o[7] = fmaf(sc, ob.w, o[7]);
            }
        }
    }

    if (l_tot > 0.0f) {
        wht256_warp_inplace(o, lane);
        const uint8_t v_sign_byte = eden_rademacher_byte(layer_idx, kEdenRoleValue, lane);
        eden_apply_signs_8(o, v_sign_byte);
    }
    const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float* dst = out_f32 + (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh)) * D + d0;
    *reinterpret_cast<float4*>(dst)     = make_float4(o[0] * inv, o[1] * inv, o[2] * inv, o[3] * inv);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(o[4] * inv, o[5] * inv, o[6] * inv, o[7] * inv);
}

// Split-K 32-head EDEN-unbiased DSA Sparse MQA K4V2 WMMA FA2 kernel (D=256, TK=128).
// Unlocks hardware v_wmma QK^T & PV + 32-head KV sharing (2x fewer random 240 B KV reads)
// AND full 48-WGP occupancy for M=4..16 (B=4..8 batch decode & M=4..7 MTP verify):
//   - grid=(M, 1, num_splits) -> 60..64 CTAs on RX 7900 XTX via existing DsaFastScratch (0 B extra VRAM).
//   - Tile-aligned split partitioning over TK=128 tiles; empty splits exit before Q rotation.
//   - Writes rotated accumulators directly into split_o (0 s_out roundtrip, 0 trailing barriers);
//     dsa_mqa_split_reduce_eden_d256_kernel merges splits and unrotates ONCE per (m, qh).
//   - 35,072 B LDS (3 CTAs/WGP = 6 waves/SIMD on gfx1100), full d_row_lens / remap / kv_row_cap / alpha support.
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_k4v2_eden_d256_wmma_fa2_h32_splitk_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_cache_bytes,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    int past_len, int M, int n_heads, int topk_cap, float scale, int num_splits,
    uint32_t layer_idx,
    const int32_t* __restrict__ d_past_len = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr,
    const float* __restrict__ d_head_alpha = nullptr,
    const int32_t* __restrict__ d_row_lens = nullptr,
    const int32_t* __restrict__ d_prefix_lens = nullptr,
    const int32_t* __restrict__ d_slot_phys_base = nullptr,
    int kv_row_cap = 0)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 256;
    constexpr int TK = 128;
    constexpr size_t ROW_BYTES = 240;

    const int m = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.z);
    if (m >= M || num_splits <= 0 || split_id >= num_splits) return;

    const int tid  = threadIdx.x;
    const int seq_len = (d_row_lens != nullptr)
        ? d_row_lens[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m + 1);
    const bool use_remap = (d_slot_phys_base != nullptr && d_prefix_lens != nullptr);
    const int prefix_len_m = use_remap ? d_prefix_lens[m] : 0;
    const int slot_base_m  = use_remap ? d_slot_phys_base[m] : 0;
    const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);
    const int n_sel = use_sparse ? (topk_counts ? min(topk_counts[m], topk_cap) : topk_cap) : seq_len;

    const int n_tiles = (n_sel > 0) ? ((n_sel + TK - 1) / TK) : 0;
    const int base_t  = n_tiles / num_splits;
    const int rem_t   = n_tiles - base_t * num_splits;
    const int t_begin = split_id * base_t + min(split_id, rem_t);
    const int my_t    = base_t + (split_id < rem_t ? 1 : 0);
    const int k_begin = t_begin * TK;
    const int k_end   = min(n_sel, (t_begin + my_t) * TK);
    if (k_begin >= k_end) {
        if (tid < n_heads) {
            const size_t slot = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(tid))
                              * static_cast<size_t>(num_splits) + static_cast<size_t>(split_id);
            split_m[slot] = -FLT_MAX;
            split_l[slot] = 0.0f;
        }
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap)) : nullptr;

    __shared__ alignas(16) half  s_q[32][D];      // 16,384 B
    __shared__ alignas(16) half  s_p[32][TK];     //  8,192 B
    __shared__ alignas(16) union {
        float s_scores[16][TK];                   //  8,192 B (reused across 2x16-head softmax)
        half  s_vt[8][32][16];                    //  8,192 B
    } u_buf;
    __shared__ alignas(16) half2 s_k_lut2[256];   //  1,024 B
    __shared__ int32_t  s_pos[TK];                //    512 B
    __shared__ uint16_t s_vs[TK];                 //    256 B
    __shared__ float    s_m[32];                  //    128 B
    __shared__ float    s_l[32];                  //    128 B
    __shared__ float    s_alpha[32];              //    128 B
    __shared__ float    s_qscale[32];             //    128 B (total = 35,072 B -> 3 CTAs/WGP!)

    s_k_lut2[tid] = __floats2half2_rn(
        c_eden_lloyd_max_4b[tid & 0xFu],
        c_eden_lloyd_max_4b[(tid >> 4) & 0xFu]);

    // 1. Rotate all 32 Q heads once into s_q[32][256] (WHT-256 * S_K, FP16 max ~16.0).
    {
        const uint8_t k_sign_byte = eden_rademacher_byte(layer_idx, kEdenRoleKey, lane);
        for (int qh = warp; qh < 32; qh += 8) {
            if (qh < n_heads) {
                const float* qp = q_in + (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh)) * D;
                const float4 q0 = *reinterpret_cast<const float4*>(qp + (lane << 3));
                const float4 q1 = *reinterpret_cast<const float4*>(qp + (lane << 3) + 4);
                float qr[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                eden_apply_signs_8(qr, k_sign_byte);
                wht256_warp_inplace(qr, lane);
                float am = fmaxf(
                    fmaxf(fmaxf(fabsf(qr[0]), fabsf(qr[1])), fmaxf(fabsf(qr[2]), fabsf(qr[3]))),
                    fmaxf(fmaxf(fabsf(qr[4]), fabsf(qr[5])), fmaxf(fabsf(qr[6]), fabsf(qr[7]))));
                am = warp_allreduce_max(am);
                const float q_sc = (am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
                const float inv_q = 1.0f / q_sc;
                const half2 h0 = __floats2half2_rn(qr[0] * inv_q, qr[1] * inv_q);
                const half2 h1 = __floats2half2_rn(qr[2] * inv_q, qr[3] * inv_q);
                const half2 h2 = __floats2half2_rn(qr[4] * inv_q, qr[5] * inv_q);
                const half2 h3 = __floats2half2_rn(qr[6] * inv_q, qr[7] * inv_q);
                uint4 u4;
                u4.x = *reinterpret_cast<const uint32_t*>(&h0);
                u4.y = *reinterpret_cast<const uint32_t*>(&h1);
                u4.z = *reinterpret_cast<const uint32_t*>(&h2);
                u4.w = *reinterpret_cast<const uint32_t*>(&h3);
                *reinterpret_cast<uint4*>(&s_q[qh][lane << 3]) = u4;
                if (lane == 0) {
                    const float eff_scale = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh]) : scale;
                    s_qscale[qh] = q_sc * eff_scale;
                    s_m[qh] = -FLT_MAX;
                    s_l[qh] = 0.0f;
                }
            } else {
                *reinterpret_cast<uint4*>(&s_q[qh][lane << 3]) = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) {
                    s_qscale[qh] = 0.0f;
                    s_m[qh] = -FLT_MAX;
                    s_l[qh] = 0.0f;
                }
            }
        }
    }
    __syncthreads();

    hf::wmma_fv8_t o_acc0_h0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hf::wmma_fv8_t o_acc1_h0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hf::wmma_fv8_t o_acc0_h1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hf::wmma_fv8_t o_acc1_h1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto unpack8_k4_eden_h2 = [&](uint32_t u, half2* out4) {
        out4[0] = s_k_lut2[ u        & 0xFFu];
        out4[1] = s_k_lut2[(u >>  8) & 0xFFu];
        out4[2] = s_k_lut2[(u >> 16) & 0xFFu];
        out4[3] = s_k_lut2[(u >> 24) & 0xFFu];
    };

    for (int kb = k_begin; kb < k_end; kb += TK) {
        // Phase A: Load & unpack each K4 row ONCE and multiply against BOTH 16-head Q groups!
        const int t_loc = (warp << 4) + l16;
        const int k_idx = kb + t_loc;
        int32_t p = -1;
        if (k_idx < k_end) {
            const int32_t raw_p = use_sparse ? idx_row[k_idx] : k_idx;
            if (raw_p >= 0 && raw_p < seq_len) {
                const int32_t phys_p = use_remap ? batch_logical_to_phys(raw_p, prefix_len_m, slot_base_m) : raw_p;
                if (phys_p >= 0 && (kv_row_cap <= 0 || phys_p < kv_row_cap)) p = phys_p;
            }
        }
        const bool k_valid = (p >= 0);
        const size_t k_off = k_valid ? (static_cast<size_t>(p) * ROW_BYTES) : 0ULL;

        float ks = 0.0f;
        uint16_t vs_bits = 0u;
        if (k_valid) {
            uint16_t ks_bits = 0u;
            dev_memcpy(&ks_bits, kv_cache_bytes + k_off + 192, sizeof(uint16_t));
            if (hi == 0) {
                dev_memcpy(&vs_bits, kv_cache_bytes + k_off + 208, sizeof(uint16_t));
                if ((vs_bits & 0x7C00u) == 0x7C00u) vs_bits = 0u;
            }
            ks = nc_fp16_bits_to_f32(ks_bits);
            if (!isfinite(ks)) ks = 0.0f;
        }
        if (hi == 0) {
            s_pos[t_loc] = p;
            s_vs[t_loc]  = vs_bits;
        }

        hf::wmma_fv8_t s_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        hf::wmma_fv8_t s_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks_i = 0; ks_i < 16; ++ks_i) {
            hf::wmma_hv_t k_hv;
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
            uint32_t pk = 0u;
            if (k_valid) pk = __ldg(reinterpret_cast<const uint32_t*>(kv_cache_bytes + k_off + (ks_i << 3) + (hi << 2)));
            half2 tmp4[4];
            unpack8_k4_eden_h2(pk, tmp4);
            k_hv = *reinterpret_cast<const hf::wmma_hv_t*>(tmp4);
#else
            uint2 pk = make_uint2(0u, 0u);
            if (k_valid) pk = __ldg(reinterpret_cast<const uint2*>(kv_cache_bytes + k_off + (ks_i << 3)));
            half2 tmp8[8];
            unpack8_k4_eden_h2(pk.x, tmp8);
            unpack8_k4_eden_h2(pk.y, tmp8 + 4);
            k_hv = *reinterpret_cast<const hf::wmma_hv_t*>(tmp8);
#endif
            s_acc0 = hf::wmma_f16_f32_16x16x16(hf::ld_wmma_hv(&s_q[l16][ks_i << 4], hi), k_hv, s_acc0);
            s_acc1 = hf::wmma_f16_f32_16x16x16(hf::ld_wmma_hv(&s_q[16 + l16][ks_i << 4], hi), k_hv, s_acc1);
        }

        // Phase B0 (heads 0..15)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h_loc = hf::wmma_acc_row(i, hi);
            u_buf.s_scores[h_loc][t_loc] = k_valid ? (s_acc0[i] * ks * s_qscale[h_loc]) : -1e30f;
        }
        __syncthreads();

        const float vs0 = nc_fp16_bits_to_f32(s_vs[lane]);
        const float vs1 = nc_fp16_bits_to_f32(s_vs[lane + 32]);
        const float vs2 = nc_fp16_bits_to_f32(s_vs[lane + 64]);
        const float vs3 = nc_fp16_bits_to_f32(s_vs[lane + 96]);
        auto run_softmax_16 = [&](int h_off) {
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r = warp * 2 + ri;
                const int h = h_off + r;
                const float x0 = u_buf.s_scores[r][lane];
                const float x1 = u_buf.s_scores[r][lane + 32];
                const float x2 = u_buf.s_scores[r][lane + 64];
                const float x3 = u_buf.s_scores[r][lane + 96];
                float m_tile = warp_allreduce_max(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)));
                if (m_tile <= -1e29f) {
                    s_p[h][lane]      = __float2half_rn(0.0f);
                    s_p[h][lane + 32] = __float2half_rn(0.0f);
                    s_p[h][lane + 64] = __float2half_rn(0.0f);
                    s_p[h][lane + 96] = __float2half_rn(0.0f);
                    if (lane == 0) s_alpha[h] = 1.0f;
                } else {
                    const float m_prev = s_m[h];
                    const float l_prev = s_l[h];
                    const float m_new  = fmaxf(m_prev, m_tile);
                    const float alpha  = (l_prev > 0.0f) ? __expf(m_prev - m_new) : 0.0f;
                    const float p0 = (x0 > -1e29f) ? __expf(x0 - m_new) : 0.0f;
                    const float p1 = (x1 > -1e29f) ? __expf(x1 - m_new) : 0.0f;
                    const float p2 = (x2 > -1e29f) ? __expf(x2 - m_new) : 0.0f;
                    const float p3 = (x3 > -1e29f) ? __expf(x3 - m_new) : 0.0f;
                    const float l_tile = warp_allreduce_sum(p0 + p1 + p2 + p3);
                    s_p[h][lane]      = __float2half_rn(p0 * vs0);
                    s_p[h][lane + 32] = __float2half_rn(p1 * vs1);
                    s_p[h][lane + 64] = __float2half_rn(p2 * vs2);
                    s_p[h][lane + 96] = __float2half_rn(p3 * vs3);
                    if (lane == 0) {
                        s_m[h] = m_new;
                        s_l[h] = l_prev * alpha + l_tile;
                        s_alpha[h] = alpha;
                    }
                }
            }
        };
        run_softmax_16(0);
        __syncthreads();

        // Phase B1 (heads 16..31) reusing u_buf.s_scores and vs0..vs3
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h_loc = hf::wmma_acc_row(i, hi);
            u_buf.s_scores[h_loc][t_loc] = k_valid ? (s_acc1[i] * ks * s_qscale[16 + h_loc]) : -1e30f;
        }
        __syncthreads();
        run_softmax_16(16);
        __syncthreads();

        // Phase C: Rescale all 32 heads + load/unpack V2 ONCE for both 16-head groups!
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = hf::wmma_acc_row(i, hi);
            const float al0 = s_alpha[r];
            const float al1 = s_alpha[16 + r];
            o_acc0_h0[i] *= al0;
            o_acc1_h0[i] *= al0;
            o_acc0_h1[i] *= al1;
            o_acc1_h1[i] *= al1;
        }

        for (int sub = 0; sub < 8; ++sub) {
            const int t0 = sub * 16;
            const int32_t ps = (hi == 0) ? s_pos[t0 + l16] : -1;
            const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, ps >= 0);
            if (vmask == 0u) continue;

            if (hi == 0) {
                if (ps >= 0) {
                    const uint8_t* v_row = kv_cache_bytes + static_cast<size_t>(ps) * ROW_BYTES;
                    uint2 v_raw;
                    dev_memcpy(&v_raw, v_row + 128 + warp * 8, sizeof(uint2));
                    auto v2_pair = [](uint32_t w, int i) -> uint32_t {
                        const uint32_t n = (w >> (i * 4)) & 0xFu;
                        const uint32_t sel = ((n | (n << 14)) & 0x00030003u) * 0x0202u + 0x01000100u;
                        return __builtin_amdgcn_perm(0x3E0B373Fu, 0xB73FBE0Bu, sel);
                    };
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t px = v2_pair(v_raw.x, i);
                        const uint32_t py = v2_pair(v_raw.y, i);
                        auto put = [&](int r, uint32_t bits) {
                            const uint16_t b16 = static_cast<uint16_t>(bits);
                            dev_memcpy(&u_buf.s_vt[warp][r][l16], &b16, sizeof(half));
                        };
                        put(2 * i,      px);
                        put(2 * i + 1,  px >> 16);
                        put(2 * i + 16, py);
                        put(2 * i + 17, py >> 16);
                    }
                } else {
                    const half hz = __float2half_rn(0.0f);
#pragma unroll
                    for (int i = 0; i < 32; ++i) u_buf.s_vt[warp][i][l16] = hz;
                }
            }
            __syncwarp();

            const hf::wmma_hv_t vt0 = hf::ld_wmma_hv(&u_buf.s_vt[warp][l16][0], hi);
            const hf::wmma_hv_t vt1 = hf::ld_wmma_hv(&u_buf.s_vt[warp][16 + l16][0], hi);
            const hf::wmma_hv_t p_hv0 = hf::ld_wmma_hv(&s_p[l16][t0], hi);
            o_acc0_h0 = hf::wmma_f16_f32_16x16x16(p_hv0, vt0, o_acc0_h0);
            o_acc1_h0 = hf::wmma_f16_f32_16x16x16(p_hv0, vt1, o_acc1_h0);
            const hf::wmma_hv_t p_hv1 = hf::ld_wmma_hv(&s_p[16 + l16][t0], hi);
            o_acc0_h1 = hf::wmma_f16_f32_16x16x16(p_hv1, vt0, o_acc0_h1);
            o_acc1_h1 = hf::wmma_f16_f32_16x16x16(p_hv1, vt1, o_acc1_h1);
            __syncwarp();
        }

        if (kb + TK < k_end) {
            __syncthreads();
        }
    }

    // Epilogue: store rotated accumulators directly into split_o (0 s_out roundtrip, 0 extra barriers).
    // s_m and s_l are already visible CTA-wide after Phase B1's __syncthreads().
    if (tid < n_heads) {
        const size_t slot = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(tid))
                          * static_cast<size_t>(num_splits) + static_cast<size_t>(split_id);
        split_m[slot] = s_m[tid];
        split_l[slot] = s_l[tid];
    }
    const int d_col = warp * 32 + l16;
    const size_t m_head_stride = static_cast<size_t>(num_splits) * D;
    const size_t base_m = static_cast<size_t>(m) * static_cast<size_t>(n_heads) * m_head_stride
                        + static_cast<size_t>(split_id) * D + static_cast<size_t>(d_col);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h_lo = hf::wmma_acc_row(i, hi);
        if (h_lo < n_heads && s_l[h_lo] > 0.0f) {
            float* dst = split_o + base_m + static_cast<size_t>(h_lo) * m_head_stride;
            dst[0]  = o_acc0_h0[i];
            dst[16] = o_acc1_h0[i];
        }
        const int h_hi = 16 + h_lo;
        if (h_hi < n_heads && s_l[h_hi] > 0.0f) {
            float* dst = split_o + base_m + static_cast<size_t>(h_hi) * m_head_stride;
            dst[0]  = o_acc0_h1[i];
            dst[16] = o_acc1_h1[i];
        }
    }
}
#endif // NEFON_HAS_DSA_MQA_FA2 && __HIP_PLATFORM_AMD__ && NEFON_HIP_HAS_WMMA

static inline int get_dsa_mqa_wmma_min_m() noexcept {
    static const int val = []() {
        const char* s = hf::env::get("NEFON_DSA_MQA_WMMA_MIN_M");
        if (!s || !s[0]) return 16;
        const int v = std::atoi(s);
        return (v >= 1) ? v : 16;
    }();
    return val;
}

// ============================================================================
// Wave-29 Workstream B: NEFON_DSA_STRIDE_KV (0|2|3) + StrideMTP-ZeroPCIe
// Device Kernels (0 flat_loads, 0 spills, graph-capturable, zero host sync)
// ============================================================================

// (a-fast) Vectorized 15 x uint4 (= 240 B/row) K4V2/EDEN-K4V2 anchor gather.
// 2 rows/warp (lanes 0..14 and 16..30 = 30/32 active lanes), 8 warps/CTA = 16 rows/CTA.
// All pointers are __restrict__ global pointers with 16-byte row alignment -> pure
// global_load_b128 / global_store_b128, zero flat_loads.
__global__ __launch_bounds__(256)
void dsa_stride_gather_k4v2_u4_kernel(
    const uint4* __restrict__ kv_cache_u4,
    const int32_t* __restrict__ d_topk_idx,
    const int32_t* __restrict__ d_topk_counts,
    uint4* __restrict__ d_workset_u4,
    int topk_cap,
    int past_len,
    const int32_t* __restrict__ d_past_len,
    const int32_t* __restrict__ d_need_refresh,
    const int32_t* __restrict__ d_early_stop,
    const int32_t* __restrict__ d_prefix_lens,
    const int32_t* __restrict__ d_slot_phys_base,
    int kv_row_cap,
    int32_t* __restrict__ d_anchor_count_out)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    if (d_need_refresh != nullptr && *d_need_refresh == 0) {
        return;
    }

    constexpr size_t kRowU4 = 15ULL; // 15 * 16 B = 240 B
    const int cur_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = (cur_past >= 0) ? (cur_past + 1) : 0;

    int n_sel = 0;
    if (d_topk_idx != nullptr) {
        const int raw_cnt = (d_topk_counts != nullptr) ? *d_topk_counts : topk_cap;
        n_sel = (raw_cnt < 0) ? 0 : ((raw_cnt > topk_cap) ? topk_cap : raw_cnt);
    } else {
        n_sel = (seq_len > topk_cap) ? topk_cap : seq_len;
    }

    if (blockIdx.x == 0 && threadIdx.x == 0 && d_anchor_count_out != nullptr) {
        *d_anchor_count_out = n_sel;
    }

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub  = lane >> 4; // 0 or 1 (2 rows per warp)
    const int c    = lane & 15; // 0..14 active, 15 masked off
    const int slot = static_cast<int>(blockIdx.x) * 16 + warp * 2 + sub;

    if (slot >= n_sel || c >= 15) {
        return;
    }

    const bool use_remap = (d_slot_phys_base != nullptr && d_prefix_lens != nullptr);
    const int32_t raw_p = (d_topk_idx != nullptr) ? d_topk_idx[slot] : slot;
    int32_t phys_p = raw_p;
    bool ok = (raw_p >= 0 && raw_p < seq_len);
    if (ok && use_remap) {
        phys_p = batch_logical_to_phys(raw_p, *d_prefix_lens, *d_slot_phys_base);
    }
    if (phys_p < 0 || (kv_row_cap > 0 && phys_p >= kv_row_cap)) {
        ok = false;
    }

    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
        val = kv_cache_u4[static_cast<size_t>(phys_p) * kRowU4 + static_cast<size_t>(c)];
    }
    d_workset_u4[static_cast<size_t>(slot) * kRowU4 + static_cast<size_t>(c)] = val;
}

// Scalar byte-copy fallback only when caller pointers are not 16-byte aligned.
__global__ __launch_bounds__(256)
void dsa_stride_gather_k4v2_scalar_kernel(
    const uint8_t* __restrict__ kv_cache_bytes,
    const int32_t* __restrict__ d_topk_idx,
    const int32_t* __restrict__ d_topk_counts,
    uint8_t* __restrict__ d_workset_kv,
    int topk_cap,
    int past_len,
    const int32_t* __restrict__ d_past_len,
    const int32_t* __restrict__ d_need_refresh,
    const int32_t* __restrict__ d_early_stop,
    const int32_t* __restrict__ d_prefix_lens,
    const int32_t* __restrict__ d_slot_phys_base,
    int kv_row_cap,
    int32_t* __restrict__ d_anchor_count_out)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    if (d_need_refresh != nullptr && *d_need_refresh == 0) {
        return;
    }

    constexpr size_t kRowBytes = 240ULL;
    const int cur_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = (cur_past >= 0) ? (cur_past + 1) : 0;

    int n_sel = 0;
    if (d_topk_idx != nullptr) {
        const int raw_cnt = (d_topk_counts != nullptr) ? *d_topk_counts : topk_cap;
        n_sel = (raw_cnt < 0) ? 0 : ((raw_cnt > topk_cap) ? topk_cap : raw_cnt);
    } else {
        n_sel = (seq_len > topk_cap) ? topk_cap : seq_len;
    }

    if (blockIdx.x == 0 && threadIdx.x == 0 && d_anchor_count_out != nullptr) {
        *d_anchor_count_out = n_sel;
    }

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int slot = static_cast<int>(blockIdx.x) * 8 + warp;
    if (slot >= n_sel) {
        return;
    }

    const bool use_remap = (d_slot_phys_base != nullptr && d_prefix_lens != nullptr);
    const int32_t raw_p = (d_topk_idx != nullptr) ? d_topk_idx[slot] : slot;
    int32_t phys_p = raw_p;
    bool ok = (raw_p >= 0 && raw_p < seq_len);
    if (ok && use_remap) {
        phys_p = batch_logical_to_phys(raw_p, *d_prefix_lens, *d_slot_phys_base);
    }
    if (phys_p < 0 || (kv_row_cap > 0 && phys_p >= kv_row_cap)) {
        ok = false;
    }

    uint8_t* dst = d_workset_kv + static_cast<size_t>(slot) * kRowBytes;
    if (ok) {
        const uint8_t* src = kv_cache_bytes + static_cast<size_t>(phys_p) * kRowBytes;
        for (size_t i = static_cast<size_t>(lane); i < kRowBytes; i += 32ULL) {
            dst[i] = src[i];
        }
    } else {
        for (size_t i = static_cast<size_t>(lane); i < kRowBytes; i += 32ULL) {
            dst[i] = 0u;
        }
    }
}

// (b-fast) 1-CTA, 1-Wave32 (0 B LDS, 0 CTA barriers) vectorized cosine-drift & stride gate.
// For dim=128 (Core v7 indexer), executes exactly 1 float4 load per lane!
__global__ __launch_bounds__(32)
void dsa_stride_cosine_gate_vec4_kernel(
    const float* __restrict__ q_t,
    float* __restrict__ q_anchor,
    int dim,
    const int32_t* __restrict__ d_past_len,
    int past_len,
    int32_t* __restrict__ d_anchor_pos,
    int stride,
    float cos_tau,
    int32_t* __restrict__ d_need_refresh,
    bool update_anchor_on_refresh,
    const int32_t* __restrict__ d_early_stop,
    int idx_heads,
    float* __restrict__ d_cos_out)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int cur_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int anchor_p = (d_anchor_pos != nullptr) ? *d_anchor_pos : -1;
    const bool schedule_due = (stride <= 1) || (anchor_p < 0) ||
                              (cur_past < anchor_p) || ((cur_past - anchor_p) >= stride);

    const int n_vec4 = dim >> 2;
    const float inv_h = 1.0f / static_cast<float>(idx_heads);

    float dot = 0.0f;
    float norm_t_sq = 0.0f;
    float norm_a_sq = 0.0f;

    if (q_anchor != nullptr && q_t != nullptr && n_vec4 > 0) {
        const float4* __restrict__ qt_v4 = reinterpret_cast<const float4*>(q_t);
        const float4* __restrict__ qa_v4 = reinterpret_cast<const float4*>(q_anchor);
        for (int v = lane; v < n_vec4; v += 32) {
            float4 qt;
            if (idx_heads == 1) {
                qt = qt_v4[v];
            } else {
                qt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int h = 0; h < idx_heads; ++h) {
                    const float4 qh = qt_v4[static_cast<size_t>(h) * static_cast<size_t>(n_vec4) + static_cast<size_t>(v)];
                    qt.x += qh.x;
                    qt.y += qh.y;
                    qt.z += qh.z;
                    qt.w += qh.w;
                }
                qt.x *= inv_h;
                qt.y *= inv_h;
                qt.z *= inv_h;
                qt.w *= inv_h;
            }
            const float4 qa = qa_v4[v];
            dot = fmaf(qt.x, qa.x, dot);
            dot = fmaf(qt.y, qa.y, dot);
            dot = fmaf(qt.z, qa.z, dot);
            dot = fmaf(qt.w, qa.w, dot);
            norm_t_sq = fmaf(qt.x, qt.x, norm_t_sq);
            norm_t_sq = fmaf(qt.y, qt.y, norm_t_sq);
            norm_t_sq = fmaf(qt.z, qt.z, norm_t_sq);
            norm_t_sq = fmaf(qt.w, qt.w, norm_t_sq);
            norm_a_sq = fmaf(qa.x, qa.x, norm_a_sq);
            norm_a_sq = fmaf(qa.y, qa.y, norm_a_sq);
            norm_a_sq = fmaf(qa.z, qa.z, norm_a_sq);
            norm_a_sq = fmaf(qa.w, qa.w, norm_a_sq);
        }
        dot = warp_allreduce_sum(dot);
        norm_t_sq = warp_allreduce_sum(norm_t_sq);
        norm_a_sq = warp_allreduce_sum(norm_a_sq);
    }

    float cos_val = 0.0f;
    bool cos_valid = false;
    if (q_anchor != nullptr && q_t != nullptr && n_vec4 > 0 &&
        norm_t_sq > 0.0f && norm_a_sq > 0.0f &&
        isfinite(norm_t_sq) && isfinite(norm_a_sq) && isfinite(dot)) {
        const float inv_nt = rsqrtf(norm_t_sq);
        const float inv_na = rsqrtf(norm_a_sq);
        if (isfinite(inv_nt) && isfinite(inv_na)) {
            cos_val = (dot * inv_nt) * inv_na;
            cos_valid = isfinite(cos_val);
        }
    }

    const int32_t need_refresh = (schedule_due || !cos_valid || (cos_val < cos_tau)) ? 1 : 0;

    if (need_refresh != 0 && update_anchor_on_refresh && q_anchor != nullptr && q_t != nullptr && n_vec4 > 0) {
        const float4* __restrict__ qt_v4 = reinterpret_cast<const float4*>(q_t);
        float4* __restrict__ qa_out_v4 = reinterpret_cast<float4*>(q_anchor);
        for (int v = lane; v < n_vec4; v += 32) {
            float4 qt;
            if (idx_heads == 1) {
                qt = qt_v4[v];
            } else {
                qt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int h = 0; h < idx_heads; ++h) {
                    const float4 qh = qt_v4[static_cast<size_t>(h) * static_cast<size_t>(n_vec4) + static_cast<size_t>(v)];
                    qt.x += qh.x;
                    qt.y += qh.y;
                    qt.z += qh.z;
                    qt.w += qh.w;
                }
                qt.x *= inv_h;
                qt.y *= inv_h;
                qt.z *= inv_h;
                qt.w *= inv_h;
            }
            qa_out_v4[v] = qt;
        }
    }

    if (lane == 0) {
        if (d_cos_out != nullptr) {
            *d_cos_out = cos_val;
        }
        if (d_need_refresh != nullptr) {
            *d_need_refresh = need_refresh;
        }
        if (need_refresh != 0 && update_anchor_on_refresh && d_anchor_pos != nullptr) {
            *d_anchor_pos = cur_past;
        }
    }
}

// Scalar fallback for unaligned pointers or dim % 4 != 0 (also handles dim <= 0 cleanly).
__global__ __launch_bounds__(32)
void dsa_stride_cosine_gate_scalar_kernel(
    const float* __restrict__ q_t,
    float* __restrict__ q_anchor,
    int dim,
    const int32_t* __restrict__ d_past_len,
    int past_len,
    int32_t* __restrict__ d_anchor_pos,
    int stride,
    float cos_tau,
    int32_t* __restrict__ d_need_refresh,
    bool update_anchor_on_refresh,
    const int32_t* __restrict__ d_early_stop,
    int idx_heads,
    float* __restrict__ d_cos_out)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int cur_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int anchor_p = (d_anchor_pos != nullptr) ? *d_anchor_pos : -1;
    const bool schedule_due = (stride <= 1) || (anchor_p < 0) ||
                              (cur_past < anchor_p) || ((cur_past - anchor_p) >= stride);

    const bool can_dot = (q_anchor != nullptr && q_t != nullptr && dim > 0 && idx_heads > 0);
    const float inv_h = (idx_heads > 0) ? (1.0f / static_cast<float>(idx_heads)) : 0.0f;

    float dot = 0.0f;
    float norm_t_sq = 0.0f;
    float norm_a_sq = 0.0f;

    if (can_dot) {
        for (int d = lane; d < dim; d += 32) {
            float qt = 0.0f;
            if (idx_heads == 1) {
                qt = q_t[d];
            } else {
                for (int h = 0; h < idx_heads; ++h) {
                    qt += q_t[static_cast<size_t>(h) * static_cast<size_t>(dim) + static_cast<size_t>(d)];
                }
                qt *= inv_h;
            }
            const float qa = q_anchor[d];
            dot = fmaf(qt, qa, dot);
            norm_t_sq = fmaf(qt, qt, norm_t_sq);
            norm_a_sq = fmaf(qa, qa, norm_a_sq);
        }
        dot = warp_allreduce_sum(dot);
        norm_t_sq = warp_allreduce_sum(norm_t_sq);
        norm_a_sq = warp_allreduce_sum(norm_a_sq);
    }

    float cos_val = 0.0f;
    bool cos_valid = false;
    if (can_dot && norm_t_sq > 0.0f && norm_a_sq > 0.0f &&
        isfinite(norm_t_sq) && isfinite(norm_a_sq) && isfinite(dot)) {
        const float inv_nt = rsqrtf(norm_t_sq);
        const float inv_na = rsqrtf(norm_a_sq);
        if (isfinite(inv_nt) && isfinite(inv_na)) {
            cos_val = (dot * inv_nt) * inv_na;
            cos_valid = isfinite(cos_val);
        }
    }

    const int32_t need_refresh = (schedule_due || !cos_valid || (cos_val < cos_tau)) ? 1 : 0;

    if (need_refresh != 0 && update_anchor_on_refresh && can_dot) {
        for (int d = lane; d < dim; d += 32) {
            float qt = 0.0f;
            if (idx_heads == 1) {
                qt = q_t[d];
            } else {
                for (int h = 0; h < idx_heads; ++h) {
                    qt += q_t[static_cast<size_t>(h) * static_cast<size_t>(dim) + static_cast<size_t>(d)];
                }
                qt *= inv_h;
            }
            q_anchor[d] = qt;
        }
    }

    if (lane == 0) {
        if (d_cos_out != nullptr) {
            *d_cos_out = cos_val;
        }
        if (d_need_refresh != nullptr) {
            *d_need_refresh = need_refresh;
        }
        if (need_refresh != 0 && update_anchor_on_refresh && d_anchor_pos != nullptr) {
            *d_anchor_pos = cur_past;
        }
    }
}

// (c-1) Zero-PCIe contiguous [W | R] sparse MQA kernel for uniform K4V2 (D=256, 240 B/row).
// Reuses the exact 8-warp / 2-heads-per-warp LDS KV-reuse layout with zero indirection over W/R.
template <bool SPLIT_KV>
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_k4v2_d256_stride_reuse_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ d_workset_kv,
    const uint8_t* __restrict__ d_recent_kv,
    const int32_t* __restrict__ d_anchor_count,
    const int32_t* __restrict__ d_anchor_pos,
    const int32_t* __restrict__ d_recent_count,
    const int32_t* __restrict__ d_anchor_topk_idx,
    float* __restrict__ out_f32,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    int past_len, int M, int n_heads, int anchor_cap, int max_recent, float scale, int num_splits,
    const int32_t* __restrict__ d_past_len,
    const int32_t* __restrict__ d_early_stop,
    const float* __restrict__ d_head_alpha,
    const int32_t* __restrict__ d_row_lens)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 256;
    constexpr size_t ROW_BYTES = 240ULL;

    const int m = static_cast<int>(blockIdx.x);
    const int q_grp = static_cast<int>(blockIdx.y);
    const int split_id = static_cast<int>(blockIdx.z);
    if (m >= M) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 3;
    const int grp = lane >> 2;

    __shared__ float s_k[8][8][32];
    __shared__ float s_v[8][8][32];
    __shared__ int s_valid[8];

    const int qh0 = q_grp * 16 + warp * 2;
    const int qh1 = qh0 + 1;
    const bool has_h0 = (qh0 < n_heads);
    const bool has_h1 = (qh1 < n_heads);

    float q0_0 = 0.f, q0_1 = 0.f, q0_2 = 0.f, q0_3 = 0.f, q0_4 = 0.f, q0_5 = 0.f, q0_6 = 0.f, q0_7 = 0.f;
    float q1_0 = 0.f, q1_1 = 0.f, q1_2 = 0.f, q1_3 = 0.f, q1_4 = 0.f, q1_5 = 0.f, q1_6 = 0.f, q1_7 = 0.f;
    if (has_h0) {
        const float s0 = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh0]) : scale;
        const size_t qb0 = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh0)) * D + static_cast<size_t>(d0);
        const float4 qa = *reinterpret_cast<const float4*>(q_in + qb0);
        const float4 qb = *reinterpret_cast<const float4*>(q_in + qb0 + 4);
        q0_0 = qa.x * s0; q0_1 = qa.y * s0; q0_2 = qa.z * s0; q0_3 = qa.w * s0;
        q0_4 = qb.x * s0; q0_5 = qb.y * s0; q0_6 = qb.z * s0; q0_7 = qb.w * s0;
    }
    if (has_h1) {
        const float s1 = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh1]) : scale;
        const size_t qb1 = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh1)) * D + static_cast<size_t>(d0);
        const float4 qa = *reinterpret_cast<const float4*>(q_in + qb1);
        const float4 qb = *reinterpret_cast<const float4*>(q_in + qb1 + 4);
        q1_0 = qa.x * s1; q1_1 = qa.y * s1; q1_2 = qa.z * s1; q1_3 = qa.w * s1;
        q1_4 = qb.x * s1; q1_5 = qb.y * s1; q1_6 = qb.z * s1; q1_7 = qb.w * s1;
    }

    const int seq_len = (d_row_lens != nullptr)
        ? d_row_lens[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m + 1);
    const int raw_anchor = (d_anchor_count != nullptr) ? *d_anchor_count : seq_len;
    const int n_anchor = (raw_anchor < 0) ? 0 : ((raw_anchor > anchor_cap) ? anchor_cap : raw_anchor);

    int n_recent = 0;
    if (max_recent > 0) {
        int raw_recent = 0;
        if (d_recent_count != nullptr) {
            raw_recent = *d_recent_count;
        } else if (d_anchor_pos != nullptr) {
            const int ap = *d_anchor_pos;
            if (ap >= 0) {
                raw_recent = seq_len - (ap + 1);
            }
        }
        n_recent = (raw_recent < 0) ? 0 : ((raw_recent > max_recent) ? max_recent : raw_recent);
    }
    const int n_total = n_anchor + n_recent;

    const int k_begin = SPLIT_KV ? static_cast<int>((static_cast<int64_t>(n_total) * split_id) / num_splits) : 0;
    const int k_end   = SPLIT_KV ? static_cast<int>((static_cast<int64_t>(n_total) * (split_id + 1)) / num_splits) : n_total;

    float m0 = -FLT_MAX, l0 = 0.0f;
    float a0_0 = 0.f, a0_1 = 0.f, a0_2 = 0.f, a0_3 = 0.f, a0_4 = 0.f, a0_5 = 0.f, a0_6 = 0.f, a0_7 = 0.f;
    float m1 = -FLT_MAX, l1 = 0.0f;
    float a1_0 = 0.f, a1_1 = 0.f, a1_2 = 0.f, a1_3 = 0.f, a1_4 = 0.f, a1_5 = 0.f, a1_6 = 0.f, a1_7 = 0.f;

    for (int kb = k_begin; kb < k_end; kb += 8) {
        const int n_tile = min(8, k_end - kb);
        if (warp < n_tile) {
            const int p = kb + warp;
            const bool in_anchor = (p < n_anchor);
            bool ok = true;
            if (in_anchor && d_anchor_topk_idx != nullptr) {
                const int32_t orig_p = d_anchor_topk_idx[p];
                ok = (orig_p >= 0 && orig_p < seq_len);
            }
            if (lane == 0) {
                s_valid[warp] = ok ? 1 : 0;
            }
            if (ok) {
                const size_t row_off = in_anchor
                    ? (static_cast<size_t>(p) * ROW_BYTES)
                    : (static_cast<size_t>(p - n_anchor) * ROW_BYTES);
                const uint8_t* __restrict__ row = in_anchor ? (d_workset_kv + row_off) : (d_recent_kv + row_off);
                const uint32_t k_raw   = *reinterpret_cast<const uint32_t*>(row + (lane << 2));
                const uint16_t v_raw   = *reinterpret_cast<const uint16_t*>(row + 128 + (lane << 1));
                const uint16_t ks_bits = *reinterpret_cast<const uint16_t*>(row + 192 + grp * 2);
                const uint16_t vs_bits = *reinterpret_cast<const uint16_t*>(row + 208 + grp * 2);
                const uint16_t vz_bits = *reinterpret_cast<const uint16_t*>(row + 224 + grp * 2);
                const float ks = nc_fp16_bits_to_f32(ks_bits);
                const float vs = nc_fp16_bits_to_f32(vs_bits);
                const float vz = nc_fp16_bits_to_f32(vz_bits);

#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_k[warp][i][lane] = (static_cast<float>((k_raw >> (i * 4)) & 0xFu) - 8.0f) * ks;
                    s_v[warp][i][lane] = fmaf(static_cast<float>((v_raw >> (i * 2)) & 3u), vs, vz);
                }
            }
        }
        __syncthreads();

        if (has_h0 || has_h1) {
            for (int t = 0; t < n_tile; ++t) {
                if (!s_valid[t]) continue;
                const float k0 = s_k[t][0][lane], k1 = s_k[t][1][lane], k2 = s_k[t][2][lane], k3 = s_k[t][3][lane];
                const float k4 = s_k[t][4][lane], k5 = s_k[t][5][lane], k6 = s_k[t][6][lane], k7 = s_k[t][7][lane];
                const float v0 = s_v[t][0][lane], v1 = s_v[t][1][lane], v2 = s_v[t][2][lane], v3 = s_v[t][3][lane];
                const float v4 = s_v[t][4][lane], v5 = s_v[t][5][lane], v6 = s_v[t][6][lane], v7 = s_v[t][7][lane];

                if (has_h0) {
                    float p0 = fmaf(q0_0, k0, fmaf(q0_1, k1, fmaf(q0_2, k2, fmaf(q0_3, k3,
                               fmaf(q0_4, k4, fmaf(q0_5, k5, fmaf(q0_6, k6, q0_7 * k7)))))));
                    p0 = warp_allreduce_sum(p0);
                    const float mn = fmaxf(m0, p0);
                    const float al = (l0 > 0.0f) ? __expf(m0 - mn) : 0.0f;
                    const float pw = __expf(p0 - mn);
                    l0 = l0 * al + pw;
                    a0_0 = fmaf(pw, v0, a0_0 * al); a0_1 = fmaf(pw, v1, a0_1 * al);
                    a0_2 = fmaf(pw, v2, a0_2 * al); a0_3 = fmaf(pw, v3, a0_3 * al);
                    a0_4 = fmaf(pw, v4, a0_4 * al); a0_5 = fmaf(pw, v5, a0_5 * al);
                    a0_6 = fmaf(pw, v6, a0_6 * al); a0_7 = fmaf(pw, v7, a0_7 * al);
                    m0 = mn;
                }
                if (has_h1) {
                    float p1 = fmaf(q1_0, k0, fmaf(q1_1, k1, fmaf(q1_2, k2, fmaf(q1_3, k3,
                               fmaf(q1_4, k4, fmaf(q1_5, k5, fmaf(q1_6, k6, q1_7 * k7)))))));
                    p1 = warp_allreduce_sum(p1);
                    const float mn = fmaxf(m1, p1);
                    const float al = (l1 > 0.0f) ? __expf(m1 - mn) : 0.0f;
                    const float pw = __expf(p1 - mn);
                    l1 = l1 * al + pw;
                    a1_0 = fmaf(pw, v0, a1_0 * al); a1_1 = fmaf(pw, v1, a1_1 * al);
                    a1_2 = fmaf(pw, v2, a1_2 * al); a1_3 = fmaf(pw, v3, a1_3 * al);
                    a1_4 = fmaf(pw, v4, a1_4 * al); a1_5 = fmaf(pw, v5, a1_5 * al);
                    a1_6 = fmaf(pw, v6, a1_6 * al); a1_7 = fmaf(pw, v7, a1_7 * al);
                    m1 = mn;
                }
            }
        }
        __syncthreads();
    }

    if constexpr (!SPLIT_KV) {
        if (has_h0) {
            const float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh0) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a0_0 * inv, a0_1 * inv, a0_2 * inv, a0_3 * inv);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a0_4 * inv, a0_5 * inv, a0_6 * inv, a0_7 * inv);
        }
        if (has_h1) {
            const float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh1) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a1_0 * inv, a1_1 * inv, a1_2 * inv, a1_3 * inv);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a1_4 * inv, a1_5 * inv, a1_6 * inv, a1_7 * inv);
        }
    } else {
        if (has_h0) {
            const size_t slot = (static_cast<size_t>(m) * n_heads + qh0) * static_cast<size_t>(num_splits) + split_id;
            if (lane == 0) { split_m[slot] = m0; split_l[slot] = l0; }
            float* dst = split_o + slot * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a0_0, a0_1, a0_2, a0_3);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a0_4, a0_5, a0_6, a0_7);
        }
        if (has_h1) {
            const size_t slot = (static_cast<size_t>(m) * n_heads + qh1) * static_cast<size_t>(num_splits) + split_id;
            if (lane == 0) { split_m[slot] = m1; split_l[slot] = l1; }
            float* dst = split_o + slot * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a1_0, a1_1, a1_2, a1_3);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a1_4, a1_5, a1_6, a1_7);
        }
    }
}

// (c-2) Zero-PCIe contiguous [W | R] sparse MQA kernel for EDEN-unbiased K4V2 (D=256, 240 B/row).
// Exploits FWHT-256 orthogonality:
//   - Q rotated ONCE per (m, qh).
//   - Lloyd-Max K4/V2 LUTs staged in 80 B LDS (0 constant-cache waterfall).
//   - SPLIT_KV=true leaves split_o in rotated space so dsa_mqa_split_reduce_eden_d256_kernel
//     unrotates ONCE per (m, qh) instead of S times.
template <bool SPLIT_KV>
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_k4v2_eden_d256_stride_reuse_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ d_workset_kv,
    const uint8_t* __restrict__ d_recent_kv,
    const int32_t* __restrict__ d_anchor_count,
    const int32_t* __restrict__ d_anchor_pos,
    const int32_t* __restrict__ d_recent_count,
    const int32_t* __restrict__ d_anchor_topk_idx,
    float* __restrict__ out_f32,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    int past_len, int M, int n_heads, int anchor_cap, int max_recent, float scale, int num_splits,
    uint32_t layer_idx,
    const int32_t* __restrict__ d_past_len,
    const int32_t* __restrict__ d_early_stop,
    const float* __restrict__ d_head_alpha,
    const int32_t* __restrict__ d_row_lens)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 256;
    constexpr size_t ROW_BYTES = 240ULL;

    const int m = static_cast<int>(blockIdx.x);
    const int q_grp = static_cast<int>(blockIdx.y);
    const int split_id = static_cast<int>(blockIdx.z);
    if (m >= M) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 3;

    __shared__ float s_k[8][8][32];
    __shared__ float s_v[8][8][32];
    __shared__ float s_k4_lut[16];
    __shared__ float s_v2_lut[4];
    __shared__ int s_valid[8];

    if (tid < 16) {
        s_k4_lut[tid] = c_eden_lloyd_max_4b[tid];
    }
    if (tid < 4) {
        s_v2_lut[tid] = c_eden_lloyd_max_2b[tid];
    }

    const int qh0 = q_grp * 16 + warp * 2;
    const int qh1 = qh0 + 1;
    const bool has_h0 = (qh0 < n_heads);
    const bool has_h1 = (qh1 < n_heads);

    const uint8_t k_sign_byte = eden_rademacher_byte(layer_idx, kEdenRoleKey, lane);

    float q0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float q1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (has_h0) {
        const float s0 = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh0]) : scale;
        const size_t qb0 = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh0)) * D + static_cast<size_t>(d0);
        const float4 qa = *reinterpret_cast<const float4*>(q_in + qb0);
        const float4 qb = *reinterpret_cast<const float4*>(q_in + qb0 + 4);
        q0[0] = qa.x * s0; q0[1] = qa.y * s0; q0[2] = qa.z * s0; q0[3] = qa.w * s0;
        q0[4] = qb.x * s0; q0[5] = qb.y * s0; q0[6] = qb.z * s0; q0[7] = qb.w * s0;
        eden_apply_signs_8(q0, k_sign_byte);
        wht256_warp_inplace(q0, lane);
    }
    if (has_h1) {
        const float s1 = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh1]) : scale;
        const size_t qb1 = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh1)) * D + static_cast<size_t>(d0);
        const float4 qa = *reinterpret_cast<const float4*>(q_in + qb1);
        const float4 qb = *reinterpret_cast<const float4*>(q_in + qb1 + 4);
        q1[0] = qa.x * s1; q1[1] = qa.y * s1; q1[2] = qa.z * s1; q1[3] = qa.w * s1;
        q1[4] = qb.x * s1; q1[5] = qb.y * s1; q1[6] = qb.z * s1; q1[7] = qb.w * s1;
        eden_apply_signs_8(q1, k_sign_byte);
        wht256_warp_inplace(q1, lane);
    }

    // Ensure s_k4_lut / s_v2_lut are visible CTA-wide before the first tile load.
    __syncthreads();

    const int seq_len = (d_row_lens != nullptr)
        ? d_row_lens[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m + 1);
    const int raw_anchor = (d_anchor_count != nullptr) ? *d_anchor_count : seq_len;
    const int n_anchor = (raw_anchor < 0) ? 0 : ((raw_anchor > anchor_cap) ? anchor_cap : raw_anchor);

    int n_recent = 0;
    if (max_recent > 0) {
        int raw_recent = 0;
        if (d_recent_count != nullptr) {
            raw_recent = *d_recent_count;
        } else if (d_anchor_pos != nullptr) {
            const int ap = *d_anchor_pos;
            if (ap >= 0) {
                raw_recent = seq_len - (ap + 1);
            }
        }
        n_recent = (raw_recent < 0) ? 0 : ((raw_recent > max_recent) ? max_recent : raw_recent);
    }
    const int n_total = n_anchor + n_recent;

    const int k_begin = SPLIT_KV ? static_cast<int>((static_cast<int64_t>(n_total) * split_id) / num_splits) : 0;
    const int k_end   = SPLIT_KV ? static_cast<int>((static_cast<int64_t>(n_total) * (split_id + 1)) / num_splits) : n_total;

    float m0 = -FLT_MAX, l0 = 0.0f;
    float a0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m1 = -FLT_MAX, l1 = 0.0f;
    float a1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kb = k_begin; kb < k_end; kb += 8) {
        const int n_tile = min(8, k_end - kb);
        if (warp < n_tile) {
            const int p = kb + warp;
            const bool in_anchor = (p < n_anchor);
            bool ok = true;
            if (in_anchor && d_anchor_topk_idx != nullptr) {
                const int32_t orig_p = d_anchor_topk_idx[p];
                ok = (orig_p >= 0 && orig_p < seq_len);
            }
            if (lane == 0) {
                s_valid[warp] = ok ? 1 : 0;
            }
            if (ok) {
                const size_t row_off = in_anchor
                    ? (static_cast<size_t>(p) * ROW_BYTES)
                    : (static_cast<size_t>(p - n_anchor) * ROW_BYTES);
                const uint8_t* __restrict__ row = in_anchor ? (d_workset_kv + row_off) : (d_recent_kv + row_off);
                const uint32_t k_raw   = *reinterpret_cast<const uint32_t*>(row + (lane << 2));
                const uint16_t v_raw   = *reinterpret_cast<const uint16_t*>(row + 128 + (lane << 1));
                const uint16_t ks_bits = *reinterpret_cast<const uint16_t*>(row + 192);
                const uint16_t vs_bits = *reinterpret_cast<const uint16_t*>(row + 208);
                float ks = nc_fp16_bits_to_f32(ks_bits);
                float vs = nc_fp16_bits_to_f32(vs_bits);
                if (!isfinite(ks)) ks = 0.0f;
                if (!isfinite(vs)) vs = 0.0f;

#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_k[warp][i][lane] = s_k4_lut[(k_raw >> (i * 4)) & 0xFu] * ks;
                    s_v[warp][i][lane] = s_v2_lut[(v_raw >> (i * 2)) & 3u] * vs;
                }
            }
        }
        __syncthreads();

        if (has_h0 || has_h1) {
            for (int t = 0; t < n_tile; ++t) {
                if (!s_valid[t]) continue;
                const float k0 = s_k[t][0][lane], k1 = s_k[t][1][lane], k2 = s_k[t][2][lane], k3 = s_k[t][3][lane];
                const float k4 = s_k[t][4][lane], k5 = s_k[t][5][lane], k6 = s_k[t][6][lane], k7 = s_k[t][7][lane];
                const float v0 = s_v[t][0][lane], v1 = s_v[t][1][lane], v2 = s_v[t][2][lane], v3 = s_v[t][3][lane];
                const float v4 = s_v[t][4][lane], v5 = s_v[t][5][lane], v6 = s_v[t][6][lane], v7 = s_v[t][7][lane];

                if (has_h0) {
                    float p0 = fmaf(q0[0], k0, fmaf(q0[1], k1, fmaf(q0[2], k2, fmaf(q0[3], k3,
                               fmaf(q0[4], k4, fmaf(q0[5], k5, fmaf(q0[6], k6, q0[7] * k7)))))));
                    p0 = warp_allreduce_sum(p0);
                    const float mn = fmaxf(m0, p0);
                    const float al = (l0 > 0.0f) ? __expf(m0 - mn) : 0.0f;
                    const float pw = __expf(p0 - mn);
                    l0 = l0 * al + pw;
                    a0[0] = fmaf(pw, v0, a0[0] * al); a0[1] = fmaf(pw, v1, a0[1] * al);
                    a0[2] = fmaf(pw, v2, a0[2] * al); a0[3] = fmaf(pw, v3, a0[3] * al);
                    a0[4] = fmaf(pw, v4, a0[4] * al); a0[5] = fmaf(pw, v5, a0[5] * al);
                    a0[6] = fmaf(pw, v6, a0[6] * al); a0[7] = fmaf(pw, v7, a0[7] * al);
                    m0 = mn;
                }
                if (has_h1) {
                    float p1 = fmaf(q1[0], k0, fmaf(q1[1], k1, fmaf(q1[2], k2, fmaf(q1[3], k3,
                               fmaf(q1[4], k4, fmaf(q1[5], k5, fmaf(q1[6], k6, q1[7] * k7)))))));
                    p1 = warp_allreduce_sum(p1);
                    const float mn = fmaxf(m1, p1);
                    const float al = (l1 > 0.0f) ? __expf(m1 - mn) : 0.0f;
                    const float pw = __expf(p1 - mn);
                    l1 = l1 * al + pw;
                    a1[0] = fmaf(pw, v0, a1[0] * al); a1[1] = fmaf(pw, v1, a1[1] * al);
                    a1[2] = fmaf(pw, v2, a1[2] * al); a1[3] = fmaf(pw, v3, a1[3] * al);
                    a1[4] = fmaf(pw, v4, a1[4] * al); a1[5] = fmaf(pw, v5, a1[5] * al);
                    a1[6] = fmaf(pw, v6, a1[6] * al); a1[7] = fmaf(pw, v7, a1[7] * al);
                    m1 = mn;
                }
            }
        }
        __syncthreads();
    }

    if constexpr (!SPLIT_KV) {
        const uint8_t v_sign_byte = eden_rademacher_byte(layer_idx, kEdenRoleValue, lane);
        if (has_h0) {
            wht256_warp_inplace(a0, lane);
            eden_apply_signs_8(a0, v_sign_byte);
            const float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh0) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a0[0] * inv, a0[1] * inv, a0[2] * inv, a0[3] * inv);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a0[4] * inv, a0[5] * inv, a0[6] * inv, a0[7] * inv);
        }
        if (has_h1) {
            wht256_warp_inplace(a1, lane);
            eden_apply_signs_8(a1, v_sign_byte);
            const float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst = out_f32 + (static_cast<size_t>(m) * n_heads + qh1) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a1[0] * inv, a1[1] * inv, a1[2] * inv, a1[3] * inv);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a1[4] * inv, a1[5] * inv, a1[6] * inv, a1[7] * inv);
        }
    } else {
        // Leave split_o in rotated space; dsa_mqa_split_reduce_eden_d256_kernel unrotates ONCE per (m, qh).
        if (has_h0) {
            const size_t slot = (static_cast<size_t>(m) * n_heads + qh0) * static_cast<size_t>(num_splits) + split_id;
            if (lane == 0) { split_m[slot] = m0; split_l[slot] = l0; }
            float* dst = split_o + slot * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a0[0], a0[1], a0[2], a0[3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a0[4], a0[5], a0[6], a0[7]);
        }
        if (has_h1) {
            const size_t slot = (static_cast<size_t>(m) * n_heads + qh1) * static_cast<size_t>(num_splits) + split_id;
            if (lane == 0) { split_m[slot] = m1; split_l[slot] = l1; }
            float* dst = split_o + slot * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(a1[0], a1[1], a1[2], a1[3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a1[4], a1[5], a1[6], a1[7]);
        }
    }
}

// (c-3) General-D / unaligned fallback for [W | R] uniform K4V2 stride reuse.
__global__ __launch_bounds__(256)
void dsa_sparse_mqa_k4v2_stride_reuse_general_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ d_workset_kv,
    const uint8_t* __restrict__ d_recent_kv,
    const int32_t* __restrict__ d_anchor_count,
    const int32_t* __restrict__ d_anchor_pos,
    const int32_t* __restrict__ d_recent_count,
    const int32_t* __restrict__ d_anchor_topk_idx,
    float* __restrict__ out_f32,
    int past_len, int M, int n_heads, int D, int anchor_cap, int max_recent, float scale,
    const int32_t* __restrict__ d_past_len,
    const int32_t* __restrict__ d_early_stop,
    const float* __restrict__ d_head_alpha,
    const int32_t* __restrict__ d_row_lens)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    if (m >= M || qh >= n_heads) {
        return;
    }
    const float eff_scale = (d_head_alpha != nullptr) ? (scale * d_head_alpha[qh]) : scale;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t k_packed_bytes = static_cast<size_t>((D + 1) / 2);
    const size_t v_packed_bytes = static_cast<size_t>((D + 3) / 4);
    const size_t n_groups = static_cast<size_t>((D + DSA_KV_K4V2_GROUP - 1) / DSA_KV_K4V2_GROUP);
    const size_t row_bytes = dsa_kv_row_bytes_k4v2(D);

    const size_t q_base = (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(D);
    const float* q_ptr = q_in + q_base;
    float* o_ptr = out_f32 + q_base;

    const int seq_len = (d_row_lens != nullptr)
        ? d_row_lens[m]
        : (((d_past_len != nullptr) ? *d_past_len : past_len) + m + 1);
    const int raw_anchor = (d_anchor_count != nullptr) ? *d_anchor_count : seq_len;
    const int n_anchor = (raw_anchor < 0) ? 0 : ((raw_anchor > anchor_cap) ? anchor_cap : raw_anchor);

    int n_recent = 0;
    if (max_recent > 0) {
        int raw_recent = 0;
        if (d_recent_count != nullptr) {
            raw_recent = *d_recent_count;
        } else if (d_anchor_pos != nullptr) {
            const int ap = *d_anchor_pos;
            if (ap >= 0) {
                raw_recent = seq_len - (ap + 1);
            }
        }
        n_recent = (raw_recent < 0) ? 0 : ((raw_recent > max_recent) ? max_recent : raw_recent);
    }
    const int n_total = n_anchor + n_recent;

    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_den;

    float local_max = -FLT_MAX;
    for (int p = 0; p < n_total; ++p) {
        const bool in_anchor = (p < n_anchor);
        if (in_anchor && d_anchor_topk_idx != nullptr) {
            const int32_t orig_p = d_anchor_topk_idx[p];
            if (orig_p < 0 || orig_p >= seq_len) continue;
        }
        const size_t row_off = in_anchor
            ? (static_cast<size_t>(p) * row_bytes)
            : (static_cast<size_t>(p - n_anchor) * row_bytes);
        const uint8_t* __restrict__ row = in_anchor ? (d_workset_kv + row_off) : (d_recent_kv + row_off);
        const uint8_t* ks_ptr = row + k_packed_bytes + v_packed_bytes;
        float dot = 0.0f;
        for (int d = tid; d < D; d += 256) {
            const int g = d / DSA_KV_K4V2_GROUP;
            uint16_t ks_bits = 0u;
            dev_memcpy(&ks_bits, ks_ptr + static_cast<size_t>(g) * sizeof(uint16_t), sizeof(uint16_t));
            const uint8_t kb = row[d >> 1];
            const uint32_t nib = (d & 1) ? ((kb >> 4) & 0xFu) : (kb & 0xFu);
            const float kv = (static_cast<float>(nib) - 8.0f) * nc_fp16_bits_to_f32(ks_bits);
            dot = fmaf(q_ptr[d] * eff_scale, kv, dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            s_red[warp] = dot;
        }
        __syncthreads();
        if (tid == 0) {
            float sc_val = 0.0f;
            for (int w = 0; w < 8; ++w) sc_val += s_red[w];
            local_max = fmaxf(local_max, sc_val);
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_max = local_max;
        s_den = 0.0f;
    }
    __syncthreads();

    for (int d = tid; d < D; d += 256) {
        o_ptr[d] = 0.0f;
    }
    __syncthreads();

    for (int p = 0; p < n_total; ++p) {
        const bool in_anchor = (p < n_anchor);
        if (in_anchor && d_anchor_topk_idx != nullptr) {
            const int32_t orig_p = d_anchor_topk_idx[p];
            if (orig_p < 0 || orig_p >= seq_len) continue;
        }
        const size_t row_off = in_anchor
            ? (static_cast<size_t>(p) * row_bytes)
            : (static_cast<size_t>(p - n_anchor) * row_bytes);
        const uint8_t* __restrict__ row = in_anchor ? (d_workset_kv + row_off) : (d_recent_kv + row_off);
        const uint8_t* ks_ptr = row + k_packed_bytes + v_packed_bytes;
        const uint8_t* vs_ptr = ks_ptr + n_groups * sizeof(uint16_t);
        const uint8_t* vz_ptr = vs_ptr + n_groups * sizeof(uint16_t);
        float dot = 0.0f;
        for (int d = tid; d < D; d += 256) {
            const int g = d / DSA_KV_K4V2_GROUP;
            uint16_t ks_bits = 0u;
            dev_memcpy(&ks_bits, ks_ptr + static_cast<size_t>(g) * sizeof(uint16_t), sizeof(uint16_t));
            const uint8_t kb = row[d >> 1];
            const uint32_t nib = (d & 1) ? ((kb >> 4) & 0xFu) : (kb & 0xFu);
            const float kv = (static_cast<float>(nib) - 8.0f) * nc_fp16_bits_to_f32(ks_bits);
            dot = fmaf(q_ptr[d] * eff_scale, kv, dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            s_red[warp] = dot;
        }
        __syncthreads();
        if (tid == 0) {
            float sc_val = 0.0f;
            for (int w = 0; w < 8; ++w) sc_val += s_red[w];
            const float w_exp = __expf(sc_val - s_max);
            s_red[0] = w_exp;
            s_den += w_exp;
        }
        __syncthreads();
        const float w_exp = s_red[0];
        for (int d = tid; d < D; d += 256) {
            const int g = d / DSA_KV_K4V2_GROUP;
            uint16_t vs_bits = 0u, vz_bits = 0u;
            dev_memcpy(&vs_bits, vs_ptr + static_cast<size_t>(g) * sizeof(uint16_t), sizeof(uint16_t));
            dev_memcpy(&vz_bits, vz_ptr + static_cast<size_t>(g) * sizeof(uint16_t), sizeof(uint16_t));
            const uint8_t vb = row[k_packed_bytes + static_cast<size_t>(d >> 2)];
            const uint32_t qv = (vb >> ((d & 3) * 2)) & 3u;
            const float vv = fmaf(static_cast<float>(qv), nc_fp16_bits_to_f32(vs_bits), nc_fp16_bits_to_f32(vz_bits));
            o_ptr[d] = fmaf(w_exp, vv, o_ptr[d]);
        }
        __syncthreads();
    }
    const float inv = (s_den > 0.0f) ? (1.0f / s_den) : 0.0f;
    for (int d = tid; d < D; d += 256) {
        o_ptr[d] *= inv;
    }
}

// ============================================================================
// 5. Latent-MoE Router Kernels (NORMALIZED_SIGMOID + router_biases)
// ============================================================================

// Zero-barrier warp-resident router for num_experts <= 512, top_k <= 16.
// 1 warp per token, sc[16]/sel[16] strictly in registers (0 __syncthreads(), 0 LDS!).
// Handles both <<<M, 32>>> (M <= 8) and <<<(M+7)/8, 256>>> (M > 8).
__global__ __launch_bounds__(256)
void nemochonk_router_topk_w32_e512_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M, int num_experts, int top_k,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int m = static_cast<int>(blockIdx.x) * warps_per_cta + warp;
    if (m >= M) {
        return;
    }
    const float* row = router_logits + static_cast<size_t>(m) * static_cast<size_t>(num_experts);

    float sc[16];
    float sel[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + j * 32;
        if (e < num_experts) {
            const float b = router_biases ? router_biases[e] : 0.0f;
            if (bias_on_logits) {
                const float s = sigmoid_safe(row[e] + b);
                sc[j] = s;
                sel[j] = s;
            } else {
                const float s = sigmoid_safe(row[e]);
                sc[j] = s;
                sel[j] = s + b;
            }
        } else {
            sc[j] = 0.0f;
            sel[j] = -FLT_MAX;
        }
    }

    int32_t* ids_dst = topk_ids + static_cast<size_t>(m) * static_cast<size_t>(top_k);
    float* w_dst = topk_weights + static_cast<size_t>(m) * static_cast<size_t>(top_k);
    float sum_w = 0.0f;
    const int eff_k = min(top_k, num_experts);

    for (int k = 0; k < eff_k; ++k) {
        float bv = -FLT_MAX;
        int be = num_experts;
        float bs = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + j * 32;
            if (e < num_experts && (sel[j] > bv || (sel[j] == bv && e < be))) {
                bv = sel[j];
                be = e;
                bs = sc[j];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov;
                be = oe;
                bs = os;
            }
        }
        if (lane == 0) {
            ids_dst[k] = be;
            w_dst[k] = bs;
            sum_w += bs;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (lane + j * 32 == be) {
                sel[j] = -FLT_MAX;
            }
        }
    }

    if (lane == 0) {
        const float norm = routed_scale / fmaxf(sum_w, 1e-20f);
        for (int k = 0; k < eff_k; ++k) {
            w_dst[k] *= norm;
        }
        for (int k = eff_k; k < top_k; ++k) {
            ids_dst[k] = 0;
            w_dst[k] = 0.0f;
        }
    }
}

// Fast register-only Warp32 router for num_experts <= 128, top_k <= 16.
__global__ __launch_bounds__(32)
void nemochonk_router_topk_w32_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M, int num_experts, int top_k,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int lane = threadIdx.x;
    const float* row = router_logits + static_cast<size_t>(m) * static_cast<size_t>(num_experts);

    float sc[4];
    float sel[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = lane + j * 32;
        if (e < num_experts) {
            const float b = router_biases ? router_biases[e] : 0.0f;
            if (bias_on_logits) {
                const float s = sigmoid_safe(row[e] + b);
                sc[j] = s;
                sel[j] = s;
            } else {
                const float s = sigmoid_safe(row[e]);
                sc[j] = s;
                sel[j] = s + b;
            }
        } else {
            sc[j] = 0.0f;
            sel[j] = -FLT_MAX;
        }
    }

    int32_t out_e[16];
    float out_s[16];
    float sum_w = 0.0f;
    const int eff_k = min(top_k, num_experts);

    for (int k = 0; k < eff_k; ++k) {
        float bv = -FLT_MAX;
        int be = num_experts;
        float bs = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = lane + j * 32;
            if (e < num_experts && (sel[j] > bv || (sel[j] == bv && e < be))) {
                bv = sel[j];
                be = e;
                bs = sc[j];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov;
                be = oe;
                bs = os;
            }
        }
        if (lane == 0) {
            out_e[k] = be;
            out_s[k] = bs;
            sum_w += bs;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (lane + j * 32 == be) {
                sel[j] = -FLT_MAX;
            }
        }
    }

    if (lane == 0) {
        int32_t* ids_dst = topk_ids + static_cast<size_t>(m) * static_cast<size_t>(top_k);
        float* w_dst = topk_weights + static_cast<size_t>(m) * static_cast<size_t>(top_k);
        const float norm = routed_scale / fmaxf(sum_w, 1e-20f);
        for (int k = 0; k < eff_k; ++k) {
            ids_dst[k] = out_e[k];
            w_dst[k] = out_s[k] * norm;
        }
        for (int k = eff_k; k < top_k; ++k) {
            ids_dst[k] = 0;
            w_dst[k] = 0.0f;
        }
    }
}

// Shared-memory parallel router for num_experts <= 1024.
__global__ __launch_bounds__(256)
void nemochonk_router_topk_smem_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M, int num_experts, int top_k,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = router_logits + static_cast<size_t>(m) * static_cast<size_t>(num_experts);

    __shared__ float s_scores[1024];
    __shared__ float s_sel[1024];
    __shared__ float s_best_val[8];
    __shared__ int32_t s_best_id[8];
    __shared__ float s_wsum;

    for (int e = tid; e < num_experts; e += 256) {
        const float b = router_biases ? router_biases[e] : 0.0f;
        if (bias_on_logits) {
            const float s = sigmoid_safe(row[e] + b);
            s_scores[e] = s;
            s_sel[e] = s;
        } else {
            const float s = sigmoid_safe(row[e]);
            s_scores[e] = s;
            s_sel[e] = s + b;
        }
    }
    if (tid == 0) {
        s_wsum = 0.0f;
    }
    __syncthreads();

    int32_t* ids_dst = topk_ids + static_cast<size_t>(m) * static_cast<size_t>(top_k);
    float* w_dst = topk_weights + static_cast<size_t>(m) * static_cast<size_t>(top_k);
    const int eff_k = min(top_k, num_experts);

    for (int k = 0; k < eff_k; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = num_experts;
        for (int e = tid; e < num_experts; e += 256) {
            const float v = s_sel[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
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
        if (lane == 0) {
            s_best_val[warp] = bv;
            s_best_id[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = s_best_val[0];
            int32_t mi = s_best_id[0];
            for (int w = 1; w < 8; ++w) {
                if (s_best_val[w] > mv || (s_best_val[w] == mv && s_best_id[w] < mi)) {
                    mv = s_best_val[w];
                    mi = s_best_id[w];
                }
            }
            const float w_val = s_scores[mi];
            ids_dst[k] = mi;
            w_dst[k] = w_val;
            s_sel[mi] = -FLT_MAX;
            s_wsum += w_val;
        }
        __syncthreads();
    }

    const float norm = routed_scale / fmaxf(s_wsum, 1e-20f);
    for (int k = tid; k < eff_k; k += 256) {
        w_dst[k] *= norm;
    }
    for (int k = eff_k + tid; k < top_k; k += 256) {
        ids_dst[k] = 0;
        w_dst[k] = 0.0f;
    }
}

// General fallback router for num_experts > 1024 (no fixed expert limit).
__global__ __launch_bounds__(256)
void nemochonk_router_topk_general_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M, int num_experts, int top_k,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = router_logits + static_cast<size_t>(m) * static_cast<size_t>(num_experts);
    int32_t* ids_dst = topk_ids + static_cast<size_t>(m) * static_cast<size_t>(top_k);
    float* w_dst = topk_weights + static_cast<size_t>(m) * static_cast<size_t>(top_k);

    __shared__ float s_best_val[8];
    __shared__ int32_t s_best_id[8];
    __shared__ float s_best_sc[8];
    __shared__ float s_wsum;
    if (tid == 0) {
        s_wsum = 0.0f;
    }
    __syncthreads();

    const int eff_k = min(top_k, num_experts);
    for (int k = 0; k < eff_k; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = num_experts;
        float bs = 0.0f;
        for (int e = tid; e < num_experts; e += 256) {
            bool already = false;
            for (int prev = 0; prev < k; ++prev) {
                if (ids_dst[prev] == e) {
                    already = true;
                    break;
                }
            }
            if (already) {
                continue;
            }
            const float b = router_biases ? router_biases[e] : 0.0f;
            float s, v;
            if (bias_on_logits) {
                s = sigmoid_safe(row[e] + b);
                v = s;
            } else {
                s = sigmoid_safe(row[e]);
                v = s + b;
            }
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
                bs = s;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            const float os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bs = os;
            }
        }
        if (lane == 0) {
            s_best_val[warp] = bv;
            s_best_id[warp] = bi;
            s_best_sc[warp] = bs;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = s_best_val[0];
            int32_t mi = s_best_id[0];
            float ms = s_best_sc[0];
            for (int w = 1; w < 8; ++w) {
                if (s_best_val[w] > mv || (s_best_val[w] == mv && s_best_id[w] < mi)) {
                    mv = s_best_val[w];
                    mi = s_best_id[w];
                    ms = s_best_sc[w];
                }
            }
            ids_dst[k] = mi;
            w_dst[k] = ms;
            s_wsum += ms;
        }
        __syncthreads();
    }

    const float norm = routed_scale / fmaxf(s_wsum, 1e-20f);
    for (int k = tid; k < eff_k; k += 256) {
        w_dst[k] *= norm;
    }
    for (int k = eff_k + tid; k < top_k; k += 256) {
        ids_dst[k] = 0;
        w_dst[k] = 0.0f;
    }
}

// PSR Training-Free Cache-Prior Reranking (arXiv:2610.34721) over Tier-0 VRAM residency.
// Portable CUDA + ROCm/HIP (1 CTA per token, 256 threads = 8x32 warps).
__global__ __launch_bounds__(256)
void nemochonk_psr_rerank_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    bool bias_on_logits,
    const int32_t* __restrict__ expert_to_slot,
    float routed_scale,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M, int num_experts, int top_k,
    int psr_cap, int psr_protect,
    uint64_t* __restrict__ d_rerank_count,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* row = router_logits + static_cast<size_t>(m) * static_cast<size_t>(num_experts);
    int32_t* ids_dst = topk_ids + static_cast<size_t>(m) * static_cast<size_t>(top_k);
    float* w_dst = topk_weights + static_cast<size_t>(m) * static_cast<size_t>(top_k);

    const int eff_k = min(top_k, min(num_experts, 32));
    const int prot = max(0, min(psr_protect, eff_k));

    __shared__ int32_t s_ids[32];
    __shared__ int32_t s_excess_pos[32];
    __shared__ int32_t s_cands[32];
    __shared__ float s_best_val[8];
    __shared__ int32_t s_best_id[8];
    __shared__ int s_n_excess;
    __shared__ int s_n_found;
    __shared__ int s_done;

    if (tid == 0) {
        int32_t cold_pos[32];
        float cold_sel[32];
        int32_t cold_eid[32];
        int cold_cnt = 0;

        for (int k = 0; k < eff_k; ++k) {
            const int32_t e = ids_dst[k];
            s_ids[k] = e;
            if (k >= prot && e >= 0 && e < num_experts && expert_to_slot[e] < 0) {
                const float b = router_biases ? router_biases[e] : 0.0f;
                const float sel = bias_on_logits ? sigmoid_safe(row[e] + b) : (sigmoid_safe(row[e]) + b);
                cold_pos[cold_cnt] = k;
                cold_sel[cold_cnt] = sel;
                cold_eid[cold_cnt] = e;
                ++cold_cnt;
            }
        }

        if (cold_cnt <= psr_cap) {
            s_n_excess = 0;
        } else {
            // Insertion sort cold entries by (sel desc, eid asc, pos asc) so [0..psr_cap-1]
            // are the highest-scoring cold experts kept and [psr_cap..cold_cnt-1] are excess.
            for (int i = 1; i < cold_cnt; ++i) {
                const int32_t kp = cold_pos[i];
                const float ks = cold_sel[i];
                const int32_t ke = cold_eid[i];
                int j = i - 1;
                while (j >= 0) {
                    const bool better = (ks > cold_sel[j]) ||
                                        (ks == cold_sel[j] && (ke < cold_eid[j] ||
                                                               (ke == cold_eid[j] && kp < cold_pos[j])));
                    if (!better) break;
                    cold_pos[j + 1] = cold_pos[j];
                    cold_sel[j + 1] = cold_sel[j];
                    cold_eid[j + 1] = cold_eid[j];
                    --j;
                }
                cold_pos[j + 1] = kp;
                cold_sel[j + 1] = ks;
                cold_eid[j + 1] = ke;
            }
            const int n_ex = cold_cnt - psr_cap;
            for (int j = 0; j < n_ex; ++j) {
                s_excess_pos[j] = cold_pos[psr_cap + j];
            }
            s_n_excess = n_ex;
        }
        s_n_found = 0;
        s_done = 0;
    }
    __syncthreads();

    const int n_excess = s_n_excess;
    if (n_excess <= 0) {
        return;
    }

    for (int r = 0; r < n_excess; ++r) {
        float bv = -FLT_MAX;
        int32_t bi = num_experts;
        for (int e = tid; e < num_experts; e += 256) {
            if (expert_to_slot[e] < 0) {
                continue;
            }
            bool already = false;
            for (int k = 0; k < eff_k; ++k) {
                if (s_ids[k] == e) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                for (int prev = 0; prev < r; ++prev) {
                    if (s_cands[prev] == e) {
                        already = true;
                        break;
                    }
                }
            }
            if (already) {
                continue;
            }
            const float b = router_biases ? router_biases[e] : 0.0f;
            const float sel = bias_on_logits ? sigmoid_safe(row[e] + b) : (sigmoid_safe(row[e]) + b);
            if (sel > bv || (sel == bv && e < bi)) {
                bv = sel;
                bi = e;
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
        if (lane == 0) {
            s_best_val[warp] = bv;
            s_best_id[warp] = bi;
        }
        __syncthreads();

        if (tid == 0) {
            float mv = s_best_val[0];
            int32_t mi = s_best_id[0];
            for (int w = 1; w < 8; ++w) {
                if (s_best_val[w] > mv || (s_best_val[w] == mv && s_best_id[w] < mi)) {
                    mv = s_best_val[w];
                    mi = s_best_id[w];
                }
            }
            if (mi < num_experts) {
                s_cands[s_n_found++] = mi;
            } else {
                s_done = 1;
            }
        }
        __syncthreads();
        if (s_done) {
            break;
        }
    }

    if (tid == 0 && s_n_found > 0) {
        const int n_found = s_n_found;
        const int start = n_excess - n_found;
        for (int i = 0; i < n_found; ++i) {
            s_ids[s_excess_pos[start + i]] = s_cands[i];
        }
        float new_scores[32];
        float sum_w = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            const int32_t e = s_ids[k];
            float sc = 0.0f;
            if (e >= 0 && e < num_experts) {
                const float b = router_biases ? router_biases[e] : 0.0f;
                sc = bias_on_logits ? sigmoid_safe(row[e] + b) : sigmoid_safe(row[e]);
            }
            new_scores[k] = sc;
            sum_w += sc;
        }
        const float norm = routed_scale / fmaxf(sum_w, 1e-20f);
        for (int k = 0; k < eff_k; ++k) {
            ids_dst[k] = s_ids[k];
            w_dst[k] = new_scores[k] * norm;
        }
        if (d_rerank_count != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(d_rerank_count),
                      static_cast<unsigned long long>(n_found));
        }
    }
}

} // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void launch_wide_res_init(
    const float* emb,
    float* streams,
    int M, int H, int num_res,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0 || num_res <= 0) {
        return;
    }
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    wide_res_init_kernel<<<blocks, 256, 0, stream>>>(emb, streams, M, H, num_res);
}

void launch_wide_res_read_rmsnorm(
    const float* streams,
    const float* read_logit,
    const float* norm_w,
    float* out,
    int M, int H, int num_res, float eps,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0 || num_res <= 0) {
        return;
    }
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) &&
        (norm_w == nullptr || (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u);
    if (aligned16 && H >= 128 && H <= 4096 && (H & 127) == 0) {
        if (H == 3072) {
            wide_res_read_rmsnorm_f4_kernel<3, false><<<M, 256, 0, stream>>>(
                streams, read_logit, norm_w, out, M, H, num_res, eps);
        } else if (H == 4096) {
            wide_res_read_rmsnorm_f4_kernel<4, false><<<M, 256, 0, stream>>>(
                streams, read_logit, norm_w, out, M, H, num_res, eps);
        } else if (H <= 1024) {
            wide_res_read_rmsnorm_f4_kernel<1, false><<<M, H >> 2, 0, stream>>>(
                streams, read_logit, norm_w, out, M, H, num_res, eps);
        } else {
            wide_res_read_rmsnorm_f4_kernel<4, true><<<M, 256, 0, stream>>>(
                streams, read_logit, norm_w, out, M, H, num_res, eps);
        }
    } else {
        wide_res_read_rmsnorm_kernel<<<M, 256, 0, stream>>>(
            streams, read_logit, norm_w, out, M, H, num_res, eps);
    }
}

void launch_wide_res_write(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    int M, int H, int num_res,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0 || num_res <= 0) {
        return;
    }
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
        (update == nullptr || (reinterpret_cast<uintptr_t>(update) & 15u) == 0u) &&
        (extra_update == nullptr || (reinterpret_cast<uintptr_t>(extra_update) & 15u) == 0u);
    if (num_res == 3 && aligned16 && H >= 128 && H <= 4096 && (H & 127) == 0) {
        if (H == 3072) {
            wide_res_write_f4_s3_kernel<3, false><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget, M, H);
        } else if (H == 4096) {
            wide_res_write_f4_s3_kernel<4, false><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget, M, H);
        } else if (H <= 1024) {
            wide_res_write_f4_s3_kernel<1, false><<<M, H >> 2, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget, M, H);
        } else {
            wide_res_write_f4_s3_kernel<4, true><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget, M, H);
        }
        return;
    }
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    wide_res_write_kernel<<<blocks, 256, 0, stream>>>(
        streams, update, extra_update, write_logit, retention_logit, max_forget, M, H, num_res);
}

void launch_wide_res_write_and_dual_read_rmsnorm(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps,
    cudaStream_t stream,
    int read_limit_m)
{
    if (M <= 0 || H <= 0 || num_res <= 0) {
        return;
    }
    const int eff_read_limit = (read_limit_m < 0) ? M : std::min(read_limit_m, M);
    if (read_logit1 == nullptr || out1 == nullptr || eff_read_limit == 0) {
        launch_wide_res_write(
            streams, update, extra_update, write_logit, retention_logit, max_forget,
            M, H, num_res, stream);
        if (eff_read_limit > 0 && read_logit2 != nullptr && out2 != nullptr) {
            launch_wide_res_read_rmsnorm(
                streams, read_logit2, norm_w2, out2,
                eff_read_limit, H, num_res, eps, stream);
        }
        return;
    }
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out1) & 15u) == 0u) &&
        (update == nullptr || (reinterpret_cast<uintptr_t>(update) & 15u) == 0u) &&
        (extra_update == nullptr || (reinterpret_cast<uintptr_t>(extra_update) & 15u) == 0u) &&
        (norm_w1 == nullptr || (reinterpret_cast<uintptr_t>(norm_w1) & 15u) == 0u) &&
        (out2 == nullptr || (reinterpret_cast<uintptr_t>(out2) & 15u) == 0u) &&
        (norm_w2 == nullptr || (reinterpret_cast<uintptr_t>(norm_w2) & 15u) == 0u);
    if (aligned16 && H >= 128 && H <= 4096 && (H & 127) == 0) {
        if (num_res == 3) {
            if (H == 3072) {
                wide_res_write_and_dual_read_rmsnorm_f4_kernel<3, false, 3><<<M, 256, 0, stream>>>(
                    streams, update, extra_update, write_logit, retention_logit, max_forget,
                    read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                    M, H, num_res, eps, eff_read_limit);
            } else if (H == 4096) {
                wide_res_write_and_dual_read_rmsnorm_f4_kernel<4, false, 3><<<M, 256, 0, stream>>>(
                    streams, update, extra_update, write_logit, retention_logit, max_forget,
                    read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                    M, H, num_res, eps, eff_read_limit);
            } else if (H <= 1024) {
                wide_res_write_and_dual_read_rmsnorm_f4_kernel<1, false, 3><<<M, H >> 2, 0, stream>>>(
                    streams, update, extra_update, write_logit, retention_logit, max_forget,
                    read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                    M, H, num_res, eps, eff_read_limit);
            } else {
                wide_res_write_and_dual_read_rmsnorm_f4_kernel<4, true, 3><<<M, 256, 0, stream>>>(
                    streams, update, extra_update, write_logit, retention_logit, max_forget,
                    read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                    M, H, num_res, eps, eff_read_limit);
            }
        } else if (H == 3072) {
            wide_res_write_and_dual_read_rmsnorm_f4_kernel<3, false, 0><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, eff_read_limit);
        } else if (H == 4096) {
            wide_res_write_and_dual_read_rmsnorm_f4_kernel<4, false, 0><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, eff_read_limit);
        } else if (H <= 1024) {
            wide_res_write_and_dual_read_rmsnorm_f4_kernel<1, false, 0><<<M, H >> 2, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, eff_read_limit);
        } else {
            wide_res_write_and_dual_read_rmsnorm_f4_kernel<4, true, 0><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, eff_read_limit);
        }
    } else {
        wide_res_write_and_dual_read_rmsnorm_kernel<<<M, 256, 0, stream>>>(
            streams, update, extra_update, write_logit, retention_logit, max_forget,
            read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
            M, H, num_res, eps, eff_read_limit);
    }
}

void launch_wide_res_write_decensor_and_dual_read_rmsnorm(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* decensor_dirs_k_dim,
    const float* decensor_taus_k,
    const float* decensor_layer_weight,
    const float* decensor_mode_strength,
    int decensor_rank,
    float decensor_threshold_scale,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps,
    cudaStream_t stream,
    int read_limit_m)
{
    if (M <= 0 || H <= 0 || num_res <= 0) {
        return;
    }
    const int eff_read_limit = (read_limit_m < 0) ? M : std::min(read_limit_m, M);
    if (decensor_dirs_k_dim == nullptr || decensor_taus_k == nullptr ||
        decensor_layer_weight == nullptr || decensor_mode_strength == nullptr ||
        decensor_rank <= 0 || decensor_rank > 8) {
        launch_wide_res_write_and_dual_read_rmsnorm(
            streams, update, extra_update, write_logit, retention_logit, max_forget,
            read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
            M, H, num_res, eps, stream, read_limit_m);
        return;
    }
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(decensor_dirs_k_dim) & 15u) == 0u) &&
        (update == nullptr || (reinterpret_cast<uintptr_t>(update) & 15u) == 0u) &&
        (extra_update == nullptr || (reinterpret_cast<uintptr_t>(extra_update) & 15u) == 0u) &&
        (out1 == nullptr || (reinterpret_cast<uintptr_t>(out1) & 15u) == 0u) &&
        (norm_w1 == nullptr || (reinterpret_cast<uintptr_t>(norm_w1) & 15u) == 0u) &&
        (out2 == nullptr || (reinterpret_cast<uintptr_t>(out2) & 15u) == 0u) &&
        (norm_w2 == nullptr || (reinterpret_cast<uintptr_t>(norm_w2) & 15u) == 0u);
    if (aligned16 && num_res <= 4 && H >= 128 && H <= 4096 && (H & 127) == 0) {
        if (H == 3072 && num_res == 3) {
            wide_res_write_decensor_and_dual_read_rmsnorm_f4_t_kernel<float, 3, false, 3><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget,
                decensor_dirs_k_dim, decensor_taus_k, decensor_layer_weight, decensor_mode_strength,
                decensor_rank, decensor_threshold_scale,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, eff_read_limit);
        } else if (H == 3072) {
            wide_res_write_decensor_and_dual_read_rmsnorm_f4_t_kernel<float, 3, false, 0><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget,
                decensor_dirs_k_dim, decensor_taus_k, decensor_layer_weight, decensor_mode_strength,
                decensor_rank, decensor_threshold_scale,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, eff_read_limit);
        } else if (H == 4096) {
            wide_res_write_decensor_and_dual_read_rmsnorm_f4_t_kernel<float, 4, false, 0><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget,
                decensor_dirs_k_dim, decensor_taus_k, decensor_layer_weight, decensor_mode_strength,
                decensor_rank, decensor_threshold_scale,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, eff_read_limit);
        } else if (H <= 1024) {
            wide_res_write_decensor_and_dual_read_rmsnorm_f4_t_kernel<float, 1, false, 0><<<M, H >> 2, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget,
                decensor_dirs_k_dim, decensor_taus_k, decensor_layer_weight, decensor_mode_strength,
                decensor_rank, decensor_threshold_scale,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, eff_read_limit);
        } else {
            wide_res_write_decensor_and_dual_read_rmsnorm_f4_t_kernel<float, 4, true, 0><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget,
                decensor_dirs_k_dim, decensor_taus_k, decensor_layer_weight, decensor_mode_strength,
                decensor_rank, decensor_threshold_scale,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, eff_read_limit);
        }
    } else {
        wide_res_write_decensor_and_dual_read_rmsnorm_kernel<<<M, 256, 0, stream>>>(
            streams, update, extra_update, write_logit, retention_logit, max_forget,
            decensor_dirs_k_dim, decensor_taus_k, decensor_layer_weight, decensor_mode_strength,
            decensor_rank, decensor_threshold_scale,
            read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
            M, H, num_res, eps, eff_read_limit);
    }
}

void launch_wide_res_init_bf16(
    const float* emb,
    uint16_t* streams_bf16,
    int M, int H, int num_res,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0 || num_res <= 0) return;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    wide_res_init_bf16_kernel<<<blocks, 256, 0, stream>>>(emb, streams_bf16, M, H, num_res);
}

void launch_wide_res_read_rmsnorm_bf16(
    const uint16_t* streams_bf16,
    const float* read_logit,
    const float* norm_w,
    float* out,
    int M, int H, int num_res, float eps,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0 || num_res <= 0) return;
    const bool aligned =
        ((reinterpret_cast<uintptr_t>(streams_bf16) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) &&
        (norm_w == nullptr || (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u);
    if (aligned && H >= 128 && H <= 4096 && (H & 127) == 0) {
        if (H == 3072) {
            wide_res_read_rmsnorm_f4_bf16_kernel<3, false><<<M, 256, 0, stream>>>(
                streams_bf16, read_logit, norm_w, out, M, H, num_res, eps);
        } else if (H == 4096) {
            wide_res_read_rmsnorm_f4_bf16_kernel<4, false><<<M, 256, 0, stream>>>(
                streams_bf16, read_logit, norm_w, out, M, H, num_res, eps);
        } else if (H <= 1024) {
            wide_res_read_rmsnorm_f4_bf16_kernel<1, false><<<M, H >> 2, 0, stream>>>(
                streams_bf16, read_logit, norm_w, out, M, H, num_res, eps);
        } else {
            wide_res_read_rmsnorm_f4_bf16_kernel<4, true><<<M, 256, 0, stream>>>(
                streams_bf16, read_logit, norm_w, out, M, H, num_res, eps);
        }
    } else {
        wide_res_read_rmsnorm_bf16_kernel<<<M, 256, 0, stream>>>(
            streams_bf16, read_logit, norm_w, out, M, H, num_res, eps);
    }
}

void launch_wide_res_write_bf16(
    uint16_t* streams_bf16,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    int M, int H, int num_res,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0 || num_res <= 0) return;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    wide_res_write_bf16_kernel<<<blocks, 256, 0, stream>>>(
        streams_bf16, update, extra_update, write_logit, retention_logit, max_forget, M, H, num_res);
}

void launch_wide_res_write_and_dual_read_rmsnorm_bf16(
    uint16_t* streams_bf16,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0 || num_res <= 0) return;
    if (read_logit1 == nullptr || out1 == nullptr) {
        launch_wide_res_write_bf16(
            streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
            M, H, num_res, stream);
        if (read_logit2 != nullptr && out2 != nullptr) {
            launch_wide_res_read_rmsnorm_bf16(
                streams_bf16, read_logit2, norm_w2, out2,
                M, H, num_res, eps, stream);
        }
        return;
    }
    const bool aligned =
        ((reinterpret_cast<uintptr_t>(streams_bf16) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out1) & 15u) == 0u) &&
        (update == nullptr || (reinterpret_cast<uintptr_t>(update) & 15u) == 0u) &&
        (extra_update == nullptr || (reinterpret_cast<uintptr_t>(extra_update) & 15u) == 0u) &&
        (norm_w1 == nullptr || (reinterpret_cast<uintptr_t>(norm_w1) & 15u) == 0u) &&
        (out2 == nullptr || (reinterpret_cast<uintptr_t>(out2) & 15u) == 0u) &&
        (norm_w2 == nullptr || (reinterpret_cast<uintptr_t>(norm_w2) & 15u) == 0u);
    if (aligned && H >= 128 && H <= 4096 && (H & 127) == 0) {
        if (H == 3072) {
            wide_res_write_and_dual_read_rmsnorm_f4_bf16_kernel<3, false><<<M, 256, 0, stream>>>(
                streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps);
        } else if (H == 4096) {
            wide_res_write_and_dual_read_rmsnorm_f4_bf16_kernel<4, false><<<M, 256, 0, stream>>>(
                streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps);
        } else if (H <= 1024) {
            wide_res_write_and_dual_read_rmsnorm_f4_bf16_kernel<1, false><<<M, H >> 2, 0, stream>>>(
                streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps);
        } else {
            wide_res_write_and_dual_read_rmsnorm_f4_bf16_kernel<4, true><<<M, 256, 0, stream>>>(
                streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps);
        }
    } else {
        wide_res_write_and_dual_read_rmsnorm_t_kernel<uint16_t><<<M, 256, 0, stream>>>(
            streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
            read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
            M, H, num_res, eps);
    }
}

void launch_wide_res_write_decensor_and_dual_read_rmsnorm_bf16(
    uint16_t* streams_bf16,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* decensor_dirs_k_dim,
    const float* decensor_taus_k,
    const float* decensor_layer_weight,
    const float* decensor_mode_strength,
    int decensor_rank,
    float decensor_threshold_scale,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0 || num_res <= 0) return;
    if (decensor_dirs_k_dim == nullptr || decensor_taus_k == nullptr ||
        decensor_layer_weight == nullptr || decensor_mode_strength == nullptr ||
        decensor_rank <= 0 || decensor_rank > 8) {
        launch_wide_res_write_and_dual_read_rmsnorm_bf16(
            streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
            read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
            M, H, num_res, eps, stream);
        return;
    }
    const bool aligned =
        ((reinterpret_cast<uintptr_t>(streams_bf16) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(decensor_dirs_k_dim) & 15u) == 0u) &&
        (update == nullptr || (reinterpret_cast<uintptr_t>(update) & 15u) == 0u) &&
        (extra_update == nullptr || (reinterpret_cast<uintptr_t>(extra_update) & 15u) == 0u) &&
        (out1 == nullptr || (reinterpret_cast<uintptr_t>(out1) & 15u) == 0u) &&
        (norm_w1 == nullptr || (reinterpret_cast<uintptr_t>(norm_w1) & 15u) == 0u) &&
        (out2 == nullptr || (reinterpret_cast<uintptr_t>(out2) & 15u) == 0u) &&
        (norm_w2 == nullptr || (reinterpret_cast<uintptr_t>(norm_w2) & 15u) == 0u);
    if (aligned && num_res <= 4 && H >= 128 && H <= 4096 && (H & 127) == 0) {
        if (H == 3072 && num_res == 3) {
            wide_res_write_decensor_and_dual_read_rmsnorm_f4_t_kernel<uint16_t, 3, false, 3><<<M, 256, 0, stream>>>(
                streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
                decensor_dirs_k_dim, decensor_taus_k, decensor_layer_weight, decensor_mode_strength,
                decensor_rank, decensor_threshold_scale,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, M);
        } else if (H == 3072) {
            wide_res_write_decensor_and_dual_read_rmsnorm_f4_t_kernel<uint16_t, 3, false, 0><<<M, 256, 0, stream>>>(
                streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
                decensor_dirs_k_dim, decensor_taus_k, decensor_layer_weight, decensor_mode_strength,
                decensor_rank, decensor_threshold_scale,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, M);
        } else if (H == 4096) {
            wide_res_write_decensor_and_dual_read_rmsnorm_f4_t_kernel<uint16_t, 4, false, 0><<<M, 256, 0, stream>>>(
                streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
                decensor_dirs_k_dim, decensor_taus_k, decensor_layer_weight, decensor_mode_strength,
                decensor_rank, decensor_threshold_scale,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, M);
        } else if (H <= 1024) {
            wide_res_write_decensor_and_dual_read_rmsnorm_f4_t_kernel<uint16_t, 1, false, 0><<<M, H >> 2, 0, stream>>>(
                streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
                decensor_dirs_k_dim, decensor_taus_k, decensor_layer_weight, decensor_mode_strength,
                decensor_rank, decensor_threshold_scale,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, M);
        } else {
            wide_res_write_decensor_and_dual_read_rmsnorm_f4_t_kernel<uint16_t, 4, true, 0><<<M, 256, 0, stream>>>(
                streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
                decensor_dirs_k_dim, decensor_taus_k, decensor_layer_weight, decensor_mode_strength,
                decensor_rank, decensor_threshold_scale,
                read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
                M, H, num_res, eps, M);
        }
    } else {
        wide_res_write_decensor_and_dual_read_rmsnorm_t_kernel<uint16_t><<<M, 256, 0, stream>>>(
            streams_bf16, update, extra_update, write_logit, retention_logit, max_forget,
            decensor_dirs_k_dim, decensor_taus_k, decensor_layer_weight, decensor_mode_strength,
            decensor_rank, decensor_threshold_scale,
            read_logit1, norm_w1, out1, read_logit2, norm_w2, out2,
            M, H, num_res, eps);
    }
}

void launch_clamped_relu2_inplace(
    float* x,
    size_t n,
    float clamp_scale,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (n == 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>(std::min<size_t>((n + 255) / 256, 65535));
    clamped_relu2_inplace_kernel<<<blocks, 256, 0, stream>>>(x, n, clamp_scale, d_early_stop);
}

void launch_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int M, int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (M <= 0 || H <= 0) {
        return;
    }
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) &&
        (w == nullptr || (reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
    if (aligned16 && H >= 128 && H <= 4096 && (H & 127) == 0) {
        if (H == 3072) {
            rmsnorm_f32_f4_kernel<3, false><<<M, 256, 0, stream>>>(x, w, out, M, H, eps, d_early_stop);
        } else if (H == 4096) {
            rmsnorm_f32_f4_kernel<4, false><<<M, 256, 0, stream>>>(x, w, out, M, H, eps, d_early_stop);
        } else if (H <= 1024) {
            rmsnorm_f32_f4_kernel<1, false><<<M, H >> 2, 0, stream>>>(x, w, out, M, H, eps, d_early_stop);
        } else {
            rmsnorm_f32_f4_kernel<4, true><<<M, 256, 0, stream>>>(x, w, out, M, H, eps, d_early_stop);
        }
    } else {
        rmsnorm_f32_kernel<<<M, 256, 0, stream>>>(x, w, out, M, H, eps, d_early_stop);
    }
}

void launch_layernorm_f32(
    const float* x,
    const float* w,
    const float* b,
    float* out,
    int M, int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (M <= 0 || H <= 0) {
        return;
    }
    layernorm_f32_kernel<<<M, 256, 0, stream>>>(x, w, b, out, M, H, eps, d_early_stop);
}

void launch_vec_add_f32(
    const float* a,
    const float* b,
    float* out,
    size_t n,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (n == 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>(std::min<size_t>((n + 255) / 256, 65535));
    vec_add_f32_kernel<<<blocks, 256, 0, stream>>>(a, b, out, n, d_early_stop);
}

void launch_rmsnorm_concat_pair_f32(
    const float* e,
    const float* w_e,
    const float* h,
    const float* w_h,
    float* out_2h,
    int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (H <= 0 || !e || !h || !out_2h) return;
    rmsnorm_concat_pair_f32_kernel<<<1, 256, 0, stream>>>(
        e, w_e, h, w_h, out_2h, 1, H, eps, d_early_stop);
}

void launch_rmsnorm_concat_pair_batch_f32(
    const float* e,
    const float* w_e,
    const float* h,
    const float* w_h,
    float* out_2h,
    int M, int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (M <= 0 || H <= 0 || !e || !h || !out_2h) return;
    rmsnorm_concat_pair_f32_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        e, w_e, h, w_h, out_2h, M, H, eps, d_early_stop);
}

void launch_dual_rmsnorm_f32(
    const float* x,
    const float* w1,
    float* y1,
    const float* w2,
    float* y2,
    int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (H <= 0 || !x || !y1) return;
    dual_rmsnorm_f32_kernel<<<1, 256, 0, stream>>>(
        x, w1, y1, w2, y2, H, eps, d_early_stop);
}

void launch_add_rmsnorm_f32(
    float* res_inplace,
    const float* addend,
    const float* w,
    float* y_normed,
    int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (H <= 0 || !res_inplace || !addend || !y_normed) return;
    add_rmsnorm_f32_kernel<<<1, 256, 0, stream>>>(
        res_inplace, addend, w, y_normed, H, eps, d_early_stop);
}

void launch_add2_rmsnorm_f32(
    float* res_inplace,
    const float* a,
    const float* b,
    const float* w,
    float* y_normed,
    int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (H <= 0 || !res_inplace || !a || !b || !y_normed) return;
    add2_rmsnorm_f32_kernel<<<1, 256, 0, stream>>>(
        res_inplace, a, b, w, y_normed, H, eps, d_early_stop);
}

void launch_inc_i32_pred(
    int32_t* d_pos,
    const int32_t* d_stop,
    cudaStream_t stream)
{
    if (!d_pos) return;
    nemochonk_inc_i32_pred_kernel<<<1, 1, 0, stream>>>(d_pos, d_stop);
}

void launch_turbo_v3_gate(
    TurboV3DraftCtrl* d_ctrl,
    int step_d,
    int k_steps,
    bool bellman_mode,
    float spec_min,
    float spec_chain1,
    float spec_chain2,
    float gate_a,
    float gate_b0,
    cudaStream_t stream,
    bool spec_always_d0)
{
    if (!d_ctrl) return;
    nemochonk_turbo_v3_gate_kernel<<<1, 1, 0, stream>>>(
        d_ctrl, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2,
        gate_a, gate_b0, spec_always_d0);
}

void launch_gdp_conv1d_silu_2d(
    float* qkv_f32,
    const float* conv_w_f32,
    float* conv_state_f32,
    int M, int C, int conv_k,
    float* d_halo_scratch,
    size_t halo_scratch_elems,
    cudaStream_t stream,
    float* state_hist,
    size_t hist_stride,
    const int32_t* d_ring_slot,
    int ring_slots)
{
    if (M <= 0 || C <= 0 || conv_k <= 0) {
        return;
    }
    static const bool use_conv2d = []() {
        const char* s = hf::env::get("NEFON_GDP_CONV1D_2D");
        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    const bool aligned16 =
        ((C & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(qkv_f32) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(conv_w_f32) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(conv_state_f32) & 15u) == 0u);
    if (use_conv2d && conv_k == 4 && M > 8 && state_hist == nullptr && aligned16) {
        const size_t need_halo = gdp_conv1d_k4_halo_elems(M, C);
        float* halo_ptr = (d_halo_scratch != nullptr && halo_scratch_elems >= need_halo &&
                           ((reinterpret_cast<uintptr_t>(d_halo_scratch) & 15u) == 0u))
            ? d_halo_scratch
            : get_gdp_conv_halo_scratch(need_halo, stream);
        if (halo_ptr != nullptr) {
            const int gx = (C + 255) / 256;
            const int gy = (M + GDP_CONV2D_TILE_M - 1) / GDP_CONV2D_TILE_M;
            const dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
            gdp_conv1d_k4_snapshot_halo_kernel<<<grid, 64, 0, stream>>>(
                qkv_f32, conv_state_f32, halo_ptr, C, hist_stride, d_ring_slot, ring_slots);
            gdp_conv1d_silu_k4_prefill_2d_kernel<<<grid, 64, 0, stream>>>(
                qkv_f32, conv_w_f32, conv_state_f32, halo_ptr, M, C, hist_stride, d_ring_slot, ring_slots);
            return;
        }
    }
    const int blocks = (C + 255) / 256;
    if (conv_k == 4) {
        gdp_conv1d_silu_k4_kernel<<<blocks, 256, 0, stream>>>(
            qkv_f32, conv_w_f32, conv_state_f32, M, C, state_hist, hist_stride, d_ring_slot, ring_slots);
    } else {
        gdp_conv1d_silu_general_kernel<<<blocks, 256, 0, stream>>>(
            qkv_f32, conv_w_f32, conv_state_f32, M, C, conv_k, state_hist, hist_stride, d_ring_slot, ring_slots);
    }
}

void launch_gdp_conv1d_silu(
    float* qkv_f32,
    const float* conv_w_f32,
    float* conv_state_f32,
    int M, int C, int conv_k,
    cudaStream_t stream,
    float* state_hist,
    size_t hist_stride,
    const int32_t* d_ring_slot,
    int ring_slots)
{
    launch_gdp_conv1d_silu_2d(
        qkv_f32, conv_w_f32, conv_state_f32, M, C, conv_k,
        nullptr, 0, stream, state_hist, hist_stride, d_ring_slot, ring_slots);
}

void launch_gdp_compute_gates(
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float* g_out,
    float* beta_out,
    int M, int V_HEADS, int num_householder,
    cudaStream_t stream,
    float decay_shift,
    float gdp_cder_ratio)
{
    if (M <= 0 || V_HEADS <= 0 || num_householder <= 0) {
        return;
    }
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(V_HEADS) * static_cast<size_t>(num_householder);
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    gdp_compute_gates_kernel<<<blocks, 256, 0, stream>>>(
        decay_raw, beta_raw, a_log, dt_bias, has_lower_bound, lower_bound, decay_shift,
        gdp_cder_ratio, g_out, beta_out, M, V_HEADS, num_householder);
}

void launch_gdp_recurrence_h3(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    cudaStream_t stream,
    float* state_hist,
    size_t hist_stride,
    const int32_t* d_ring_slot,
    int ring_slots)
{
    if (M <= 0 || H_QK <= 0 || H_V <= 0 || DK <= 0 || DV <= 0 || num_householder <= 0) {
        return;
    }
    if (DK == 128 && DV == 64 && num_householder <= 8) {
        if (M >= 32 && num_householder == 3 && state_hist == nullptr) {
            static const bool explicit_c8 = []() {
                const char* s = hf::env::get("NEFON_GDP_PREFILL_C8");
                return s && s[0] && (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T');
            }();
            static const bool use_v2 = []() {
                const char* s = hf::env::get("NEFON_GDP_PREFILL_V2");
                if (s && s[0]) {
                    return !(s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F');
                }
                return false;
            }();
            const bool aligned16_v2 =
                ((reinterpret_cast<uintptr_t>(qkv_convolved) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(state_f32) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0u);
            if (M >= 64 && use_v2 && !explicit_c8 && aligned16_v2) {
                gdp_recurrence_h3_dk128_dv64_prefill_v2_kernel<false><<<H_V * 8, 128, 0, stream>>>(
                    qkv_convolved, g_f32, beta_f32, state_f32, out_f32,
                    M, H_QK, H_V, hist_stride, d_ring_slot, ring_slots,
                    nullptr, nullptr, nullptr, nullptr, false, 0.0f, 0.0f, 1.0f);
            } else if (explicit_c8) {
                gdp_recurrence_h3_dk128_dv64_prefill_c8_2r_kernel<<<H_V * 4, 128, 0, stream>>>(
                    qkv_convolved, g_f32, beta_f32, state_f32, out_f32,
                    M, H_QK, H_V, hist_stride, d_ring_slot, ring_slots);
            } else {
                gdp_recurrence_h3_dk128_dv64_prefill_c16_kernel<<<H_V * 4, 256, 0, stream>>>(
                    qkv_convolved, g_f32, beta_f32, state_f32, out_f32,
                    M, H_QK, H_V, hist_stride, d_ring_slot, ring_slots);
            }
        } else {
            gdp_recurrence_h3_dk128_dv64_kernel<<<H_V * 4, 256, 0, stream>>>(
                qkv_convolved, g_f32, beta_f32, state_f32, out_f32,
                M, H_QK, H_V, num_householder, state_hist, hist_stride, d_ring_slot, ring_slots);
        }
    } else {
        gdp_recurrence_h3_general_kernel<<<H_V, 256, 0, stream>>>(
            qkv_convolved, g_f32, beta_f32, state_f32, out_f32,
            M, H_QK, H_V, DK, DV, num_householder, state_hist, hist_stride, d_ring_slot, ring_slots);
    }
}

void launch_gdp_recurrence_h3_prefill_v2(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    cudaStream_t stream,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float gdp_cder_ratio,
    size_t hist_stride,
    const int32_t* d_ring_slot,
    int ring_slots)
{
    if (M <= 0 || H_QK <= 0 || H_V <= 0 || DK <= 0 || DV <= 0 || num_householder <= 0) {
        return;
    }
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(qkv_convolved) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(state_f32) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0u);
    const bool can_fuse = (decay_raw != nullptr && beta_raw != nullptr && a_log != nullptr);
    if (DK == 128 && DV == 64 && num_householder == 3 && aligned16) {
        if (can_fuse) {
            gdp_recurrence_h3_dk128_dv64_prefill_v2_kernel<true><<<H_V * 8, 128, 0, stream>>>(
                qkv_convolved, nullptr, nullptr, state_f32, out_f32,
                M, H_QK, H_V, hist_stride, d_ring_slot, ring_slots,
                decay_raw, beta_raw, a_log, dt_bias,
                has_lower_bound, lower_bound, decay_shift, gdp_cder_ratio);
            return;
        }
        if (g_f32 != nullptr && beta_f32 != nullptr) {
            gdp_recurrence_h3_dk128_dv64_prefill_v2_kernel<false><<<H_V * 8, 128, 0, stream>>>(
                qkv_convolved, g_f32, beta_f32, state_f32, out_f32,
                M, H_QK, H_V, hist_stride, d_ring_slot, ring_slots,
                nullptr, nullptr, nullptr, nullptr, false, 0.0f, 0.0f, 1.0f);
            return;
        }
    }
    if (g_f32 != nullptr && beta_f32 != nullptr) {
        launch_gdp_recurrence_h3(
            qkv_convolved, g_f32, beta_f32, state_f32, out_f32,
            M, H_QK, H_V, DK, DV, num_householder, stream,
            nullptr, hist_stride, d_ring_slot, ring_slots);
    }
}

void launch_gdp_decode_fused_h3(
    const float* qkv_raw_f32,
    const float* conv_w_f32,
    float* conv_state_f32,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* ssm_state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder, int conv_k,
    cudaStream_t stream,
    float* conv_state_hist,
    size_t conv_hist_stride,
    float* ssm_state_hist,
    size_t ssm_hist_stride,
    const int32_t* d_ring_slot,
    int ring_slots,
    const float* z_gate_f32,
    const float* o_norm_w,
    float norm_eps,
    float* qkv_tmp_f32,
    float* g_tmp_f32,
    float* beta_tmp_f32,
    float gdp_cder_ratio,
    const int32_t* d_gdp_slot_ids,
    const BatchGdpDeltaOut* batch_delta)
{
    if (M <= 0 || H_QK <= 0 || H_V <= 0 || DK <= 0 || DV <= 0 || num_householder <= 0 || conv_k <= 0) {
        return;
    }
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(qkv_raw_f32) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(conv_w_f32) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(conv_state_f32) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(ssm_state_f32) & 15u) == 0u);
    const int eff_rings = (ring_slots > 1) ? ring_slots : 1;
    const size_t C_tot = static_cast<size_t>(H_QK) * DK +
                         static_cast<size_t>(H_QK) * num_householder * DK +
                         static_cast<size_t>(H_V) * num_householder * DV;
    const size_t multi_c_stride = (conv_hist_stride > 0) ? conv_hist_stride : (C_tot * 3ULL);
    const size_t multi_s_stride = (ssm_hist_stride > 0) ? ssm_hist_stride : (static_cast<size_t>(H_V) * DV * DK);
    const bool multi_ok = (d_gdp_slot_ids != nullptr) &&
        ((multi_c_stride & 3u) == 0u) && ((multi_s_stride & 3u) == 0u) &&
        (M <= 8 || (conv_state_hist == nullptr && ssm_state_hist == nullptr));
    const bool has_batch_delta = multi_ok && (batch_delta != nullptr) &&
        (batch_delta->d_row_draft_idx != nullptr) &&
        (batch_delta->kn != nullptr) && (batch_delta->dv != nullptr) &&
        (batch_delta->g_exp != nullptr) && (batch_delta->max_draft_rows > 0) &&
        ((reinterpret_cast<uintptr_t>(batch_delta->kn) & 15u) == 0u) &&
        (batch_delta->qkv_raw == nullptr || ((reinterpret_cast<uintptr_t>(batch_delta->qkv_raw) & 15u) == 0u));
    if (conv_k == 4 && H_QK == H_V && DK == 128 && DV == 64 &&
        num_householder <= 8 && aligned16 && (multi_ok || (d_gdp_slot_ids == nullptr && M <= 8))) {
        if (has_batch_delta) {
            gdp_decode_fused_h3_dk128_dv64_kernel<true, true><<<H_V, 512, 0, stream>>>(
                qkv_raw_f32, conv_w_f32, conv_state_f32,
                decay_raw, beta_raw, a_log, dt_bias,
                has_lower_bound, lower_bound, decay_shift,
                ssm_state_f32, out_f32,
                M, H_V, num_householder,
                conv_state_hist, conv_hist_stride,
                ssm_state_hist, ssm_hist_stride,
                d_ring_slot, eff_rings,
                z_gate_f32, o_norm_w, norm_eps, gdp_cder_ratio, d_gdp_slot_ids,
                *batch_delta);
        } else if (multi_ok) {
            gdp_decode_fused_h3_dk128_dv64_kernel<true, false><<<H_V, 512, 0, stream>>>(
                qkv_raw_f32, conv_w_f32, conv_state_f32,
                decay_raw, beta_raw, a_log, dt_bias,
                has_lower_bound, lower_bound, decay_shift,
                ssm_state_f32, out_f32,
                M, H_V, num_householder,
                conv_state_hist, conv_hist_stride,
                ssm_state_hist, ssm_hist_stride,
                d_ring_slot, eff_rings,
                z_gate_f32, o_norm_w, norm_eps, gdp_cder_ratio, d_gdp_slot_ids);
        } else {
            gdp_decode_fused_h3_dk128_dv64_kernel<false, false><<<H_V, 512, 0, stream>>>(
                qkv_raw_f32, conv_w_f32, conv_state_f32,
                decay_raw, beta_raw, a_log, dt_bias,
                has_lower_bound, lower_bound, decay_shift,
                ssm_state_f32, out_f32,
                M, H_V, num_householder,
                conv_state_hist, conv_hist_stride,
                ssm_state_hist, ssm_hist_stride,
                d_ring_slot, eff_rings,
                z_gate_f32, o_norm_w, norm_eps, gdp_cder_ratio, nullptr);
        }
        return;
    }
    // Safe fallback when caller provides temporary buffers
    if (qkv_tmp_f32 != nullptr && g_tmp_f32 != nullptr && beta_tmp_f32 != nullptr) {
        const int C = H_QK * DK + H_QK * num_householder * DK + H_V * num_householder * DV;
        if (qkv_tmp_f32 != qkv_raw_f32) {
            (void)cudaMemcpyAsync(qkv_tmp_f32, qkv_raw_f32,
                                  static_cast<size_t>(M) * static_cast<size_t>(C) * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream);
        }
        launch_gdp_conv1d_silu(
            qkv_tmp_f32, conv_w_f32, conv_state_f32, M, C, conv_k, stream,
            conv_state_hist, conv_hist_stride, d_ring_slot, ring_slots);
        launch_gdp_compute_gates(
            decay_raw, beta_raw, a_log, dt_bias, has_lower_bound, lower_bound,
            g_tmp_f32, beta_tmp_f32, M, H_V, num_householder, stream, decay_shift, gdp_cder_ratio);
        launch_gdp_recurrence_h3(
            qkv_tmp_f32, g_tmp_f32, beta_tmp_f32, ssm_state_f32, out_f32,
            M, H_QK, H_V, DK, DV, num_householder, stream,
            ssm_state_hist, ssm_hist_stride, d_ring_slot, ring_slots);
        if (z_gate_f32 != nullptr) {
            launch_gdp_mamba2_gate_and_norm(out_f32, z_gate_f32, o_norm_w, M, H_V, DV, norm_eps, stream);
        }
    }
}

void launch_gdp_batch_delta_commit(
    float* ssm_state_pool,
    float* conv_state_pool,
    const BatchGdpDeltaOut& delta,
    const int32_t* d_slot_ids,
    const int32_t* d_slot_draft_base,
    const int32_t* d_accept_counts,
    int B, int H_V, int C, int conv_k, int ssm_slot_stride_elems, int conv_slot_stride_elems,
    cudaStream_t stream)
{
    if (B <= 0 || H_V <= 0 || !ssm_state_pool || !d_slot_ids || !d_slot_draft_base || !d_accept_counts ||
        !delta.kn || !delta.dv || !delta.g_exp || delta.max_draft_rows <= 0) {
        return;
    }
    const int n_ssm_blocks = H_V * 4;
    const bool do_conv = (conv_state_pool != nullptr && delta.qkv_raw != nullptr && C > 0 && conv_k > 1);
    const int n_conv_blocks = do_conv ? ((C + 255) / 256) : 0;
    const dim3 grid(static_cast<unsigned int>(n_ssm_blocks + n_conv_blocks), static_cast<unsigned int>(B));
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(ssm_state_pool) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(delta.kn) & 15u) == 0u) &&
        ((ssm_slot_stride_elems & 3) == 0);
    if (aligned16) {
        gdp_batch_delta_commit_kernel<true><<<grid, 256, 0, stream>>>(
            ssm_state_pool, do_conv ? conv_state_pool : nullptr, delta,
            d_slot_ids, d_slot_draft_base, d_accept_counts,
            B, H_V, C, conv_k, ssm_slot_stride_elems, conv_slot_stride_elems, n_ssm_blocks);
    } else {
        gdp_batch_delta_commit_kernel<false><<<grid, 256, 0, stream>>>(
            ssm_state_pool, do_conv ? conv_state_pool : nullptr, delta,
            d_slot_ids, d_slot_draft_base, d_accept_counts,
            B, H_V, C, conv_k, ssm_slot_stride_elems, conv_slot_stride_elems, n_ssm_blocks);
    }
}

size_t gdp_wy_scratch_bytes(int M, int H_V, int DK, int DV, int num_householder) {
    if (M <= 0 || H_V <= 0 || DK != 128 || DV != 64 || num_householder != 3) {
        return 0;
    }
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t nc = static_cast<size_t>((M + GDP_WY_BT - 1) / GDP_WY_BT);
    const size_t slots = nc * static_cast<size_t>(H_V);
    const size_t N = static_cast<size_t>(GDP_WY_BT * 3); // 48
    const size_t sz_W  = align256(slots * N * static_cast<size_t>(DK) * sizeof(float));
    const size_t sz_U  = align256(slots * N * static_cast<size_t>(DV) * sizeof(float));
    const size_t sz_Kn = align256(slots * N * static_cast<size_t>(DK) * sizeof(float));
    const size_t sz_Qn = align256(slots * static_cast<size_t>(GDP_WY_BT) * static_cast<size_t>(DK) * sizeof(float));
    const size_t sz_G  = align256(slots * N * sizeof(float));
    return sz_W + sz_U + sz_Kn + sz_Qn + sz_G;
}

void launch_gdp_recurrence_h3_wy_fp32(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* state_f32,
    float* out_f32,
    void* d_scratch,
    size_t scratch_bytes,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    cudaStream_t stream,
    size_t hist_stride,
    const int32_t* d_ring_slot,
    int ring_slots)
{
    if (M <= 0 || H_QK <= 0 || H_V <= 0 || DK <= 0 || DV <= 0 || num_householder <= 0) {
        return;
    }
    static const bool use_wy = []() {
        const char* s = hf::env::get("NEFON_GDP_WY_PREFILL");
        return s && s[0] && (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T');
    }();
    const size_t one_chunk_bytes = gdp_wy_scratch_bytes(GDP_WY_BT, H_V, DK, DV, num_householder);
    const bool aligned16 =
        (d_scratch != nullptr) &&
        ((reinterpret_cast<uintptr_t>(d_scratch) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(qkv_convolved) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(state_f32) & 15u) == 0u);
    if (!use_wy || M < 32 || one_chunk_bytes == 0 || scratch_bytes < one_chunk_bytes || !aligned16) {
        launch_gdp_recurrence_h3(
            qkv_convolved, g_f32, beta_f32, state_f32, out_f32,
            M, H_QK, H_V, DK, DV, num_householder, stream,
            nullptr, hist_stride, d_ring_slot, ring_slots);
        return;
    }

    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t per_chunk_est = one_chunk_bytes + 1280ULL; // conservative alignment slack
    const int max_chunks = std::max(1, static_cast<int>(scratch_bytes / per_chunk_est));
    int blk_chunks = max_chunks;
    while (blk_chunks > 1 && gdp_wy_scratch_bytes(blk_chunks * GDP_WY_BT, H_V, DK, DV, num_householder) > scratch_bytes) {
        --blk_chunks;
    }
    const int blk_m = blk_chunks * GDP_WY_BT;
    const size_t qkv_dim = static_cast<size_t>(H_QK) * DK
                         + static_cast<size_t>(H_QK) * num_householder * DK
                         + static_cast<size_t>(H_V) * num_householder * DV;
    const size_t N = static_cast<size_t>(GDP_WY_BT * 3);

    for (int m_off = 0; m_off < M; m_off += blk_m) {
        const int cur_m = std::min(blk_m, M - m_off);
        const int nc = (cur_m + GDP_WY_BT - 1) / GDP_WY_BT;
        const size_t slots = static_cast<size_t>(nc) * static_cast<size_t>(H_V);
        const size_t sz_W  = align256(slots * N * static_cast<size_t>(DK) * sizeof(float));
        const size_t sz_U  = align256(slots * N * static_cast<size_t>(DV) * sizeof(float));
        const size_t sz_Kn = align256(slots * N * static_cast<size_t>(DK) * sizeof(float));
        const size_t sz_Qn = align256(slots * static_cast<size_t>(GDP_WY_BT) * static_cast<size_t>(DK) * sizeof(float));

        uint8_t* p = static_cast<uint8_t*>(d_scratch);
        float* W_buf  = reinterpret_cast<float*>(p); p += sz_W;
        float* U_buf  = reinterpret_cast<float*>(p); p += sz_U;
        float* Kn_buf = reinterpret_cast<float*>(p); p += sz_Kn;
        float* Qn_buf = reinterpret_cast<float*>(p); p += sz_Qn;
        float* G_buf  = reinterpret_cast<float*>(p);

        const dim3 grid_ch(static_cast<unsigned int>(nc), static_cast<unsigned int>(H_V));
        gdp_wy_stage1_kernel<<<grid_ch, 256, 0, stream>>>(
            qkv_convolved + static_cast<size_t>(m_off) * qkv_dim,
            g_f32 + static_cast<size_t>(m_off) * H_V,
            beta_f32 + static_cast<size_t>(m_off) * H_V * num_householder,
            W_buf, U_buf, Kn_buf, Qn_buf, G_buf,
            cur_m, H_QK, H_V, nc);
        gdp_wy_stage2_kernel<<<H_V * 4, 256, 0, stream>>>(
            W_buf, U_buf, Kn_buf, Qn_buf, G_buf,
            state_f32, out_f32 + static_cast<size_t>(m_off) * H_V * DV,
            cur_m, H_V, nc, hist_stride, d_ring_slot, ring_slots);
        gdp_wy_stage3_kernel<<<grid_ch, 256, 0, stream>>>(
            U_buf, Kn_buf, Qn_buf, G_buf,
            out_f32 + static_cast<size_t>(m_off) * H_V * DV,
            cur_m, H_V, nc);
    }
}

void launch_gdp_mamba2_gate_and_norm(
    float* out_f32,
    const float* z_gate_f32,
    const float* o_norm_w,
    int M, int V_HEADS, int DV, float eps,
    cudaStream_t stream)
{
    if (M <= 0 || V_HEADS <= 0 || DV <= 0) {
        return;
    }
    const dim3 grid(M, V_HEADS);
    if (DV == 64) {
        gdp_mamba2_gate_and_norm_dv64_kernel<<<grid, 64, 0, stream>>>(
            out_f32, z_gate_f32, o_norm_w, M, V_HEADS, eps);
    } else {
        gdp_mamba2_gate_and_norm_general_kernel<<<grid, 256, 0, stream>>>(
            out_f32, z_gate_f32, o_norm_w, M, V_HEADS, DV, eps);
    }
}

void launch_gdp_state_quant_vaxis_i8(
    const float* state_f32,
    int8_t* out_q,
    float* out_scale_f32,
    int num_heads_total,
    int DK,
    int DV,
    cudaStream_t stream)
{
    if (!state_f32 || !out_q || !out_scale_f32 || num_heads_total <= 0 || DK <= 0 || DV <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned int>(num_heads_total),
                    static_cast<unsigned int>((DK + 127) / 128));
    gdp_state_quant_vaxis_i8_kernel<<<grid, 128, 0, stream>>>(
        state_f32, out_q, out_scale_f32, num_heads_total, DK, DV);
}

void launch_gdp_state_dequant_vaxis_i8(
    const int8_t* q_in,
    const float* scale_f32,
    float* out_state_f32,
    int num_heads_total,
    int DK,
    int DV,
    cudaStream_t stream)
{
    if (!q_in || !scale_f32 || !out_state_f32 || num_heads_total <= 0 || DK <= 0 || DV <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned int>(num_heads_total),
                    static_cast<unsigned int>((DK + 127) / 128));
    gdp_state_dequant_vaxis_i8_kernel<<<grid, 128, 0, stream>>>(
        q_in, scale_f32, out_state_f32, num_heads_total, DK, DV);
}

void launch_dsa_kv_quant_store_fp8(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    int past_len, int M, int max_seq, int D,
    cudaStream_t stream)
{
    if (M <= 0 || D <= 0) {
        return;
    }
    dsa_kv_quant_store_fp8_kernel<<<M, 256, 0, stream>>>(
        k_in, v_in, kv_cache_bytes, past_len, M, max_seq, D);
}

void launch_dsa_idx_q_prepare(
    const float* iq_in,
    const float* iw_in,
    float* iq_out,
    float* iw_scaled_out,
    int M, int idx_h, int idx_d,
    cudaStream_t stream,
    bool idx_int4,
    const int32_t* d_early_stop)
{
    if (M <= 0 || idx_h <= 0 || idx_d <= 0) {
        return;
    }
    const float iw_scale = 1.0f / std::sqrt(static_cast<float>(idx_h * idx_d));
    if (idx_int4 && idx_d == 128) {
        static const bool use_prenorm_q = []() {
            const char* s = hf::env::get("NEFON_DSA_IDX_PRENORM_Q");
            return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
        }();
        const int total_vecs = M * idx_h;
        const unsigned int blocks = static_cast<unsigned int>((total_vecs + 7) / 8);
        DsaPrenormQCache* pq = (use_prenorm_q && idx_h == 4 && M > 8 &&
                                iq_out != nullptr && iw_scaled_out != nullptr)
            ? ensure_dsa_prenorm_q_slot(stream, static_cast<size_t>(total_vecs))
            : nullptr;
        if (pq != nullptr) {
            dsa_idx_q_prepare_wht128_kernel<true><<<blocks, 256, 0, stream>>>(
                iq_in, iw_in, iq_out, iw_scaled_out, pq->q16, pq->iw_prenorm, M, idx_h, iw_scale, d_early_stop);
            pq->iq_base = iq_out;
            pq->iw_base = iw_scaled_out;
            pq->total_vecs = total_vecs;
            pq->valid = true;
        } else {
            invalidate_dsa_prenorm_q_slot(stream);
            dsa_idx_q_prepare_wht128_kernel<false><<<blocks, 256, 0, stream>>>(
                iq_in, iw_in, iq_out, iw_scaled_out, nullptr, nullptr, M, idx_h, iw_scale, d_early_stop);
        }
        return;
    }
    invalidate_dsa_prenorm_q_slot(stream);
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(idx_h) *
                         static_cast<size_t>((iq_out != nullptr && iq_out != iq_in) ? idx_d : 1);
    const unsigned int blocks = static_cast<unsigned int>(std::min<size_t>((total + 255) / 256, 65535));
    dsa_idx_q_prepare_kernel<<<blocks, 256, 0, stream>>>(
        iq_in, iw_in, iq_out, iw_scaled_out, M, idx_h, idx_d, iw_scale, d_early_stop);
}

void launch_dsa_idx_k_quant_store_fp8(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    int past_len, int M, int max_seq, int idx_d,
    cudaStream_t stream)
{
    if (M <= 0 || idx_d <= 0) {
        return;
    }
    dsa_idx_k_quant_store_fp8_kernel<<<M, 256, 0, stream>>>(
        ik_in, k_norm_w, k_norm_b, norm_eps, idx_k_cache_bytes, past_len, M, max_seq, idx_d);
}

void launch_dsa_idx_k_quant_store_i4(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    int past_len, int M, int max_seq, int idx_d,
    cudaStream_t stream)
{
    if (M <= 0 || idx_d != 128) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((M + 7) / 8);
    dsa_idx_k_quant_store_i4_d128_kernel<<<blocks, 256, 0, stream>>>(
        ik_in, k_norm_w, k_norm_b, norm_eps, idx_k_cache_bytes, past_len, M, max_seq);
}

#if defined(__HIP_PLATFORM_AMD__)
inline void maybe_sync_dsa_idx_amd(cudaStream_t stream, int M, const char* caller) {
    // On native Windows WDDM and WSL2 /dev/dxg ROCm (no /dev/kfd), flush pending prefill
    // packets before the sparse indexer scorer to avoid ROCr/DXG recycled AQL queue
    // HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION faults.
    // Zero impact on native Linux KFD, CUDA, M==1 decode, or M<=8 verify on WSL2.
    static const int min_sync_m = []() -> int {
        if (const char* env = hf::env::get("NEFON_DSA_IDX_SYNC"); env && env[0]) {
            const bool on = (env[0] != '0' && env[0] != 'n' && env[0] != 'N' &&
                             env[0] != 'f' && env[0] != 'F');
            return on ? 2 : 0;
        }
#if defined(_WIN32)
        return 2;
#elif defined(__linux__)
        const bool is_wsl2_dxg = (access("/dev/dxg", F_OK) == 0) && (access("/dev/kfd", F_OK) != 0);
        return is_wsl2_dxg ? 9 : 0;
#else
        return 0;
#endif
    }();
    if (min_sync_m > 0 && M >= min_sync_m && !dsa_stream_is_capturing(stream)) {
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (sync_err != cudaSuccess) {
            throw std::runtime_error(
                std::string(caller) + ": cudaStreamSynchronize failed: " +
                cudaGetErrorString(sync_err));
        }
    }
}
#endif

void launch_dsa_prefill_flush(cudaStream_t stream, int M) {
#if defined(__HIP_PLATFORM_AMD__)
    maybe_sync_dsa_idx_amd(stream, M, "launch_dsa_prefill_flush");
#else
    (void)stream;
    (void)M;
#endif
}

// A/B switch: build the top-k histogram in its own LDS pass instead of one global atomic per scored pair.
static bool dsa_idx_split_hist() {
    static const bool on = []() {
        const char* s = hf::env::get("NEFON_DSA_IDX_SPLIT_HIST");
        return s && s[0] && !(s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F');
    }();
    return on;
}

// The 64-row (MAX_MT=4) scorer needs more than 256 VGPRs and spills to scratch, so 33..64 rows run as two 32-row tiles.
// Check a build with -Rpass-analysis=kernel-resource-usage before turning MAX_MT=4 back on.
static bool dsa_idx_use_mt4() {
    static const bool on = []() {
        const char* s = hf::env::get("NEFON_DSA_IDX_MT4");
        return s && s[0] && !(s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F');
    }();
    return on;
}

#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
static int get_opus_k2_qbits() {
    static const int k2_qbits = []() {
        const char* s = hf::env::get("NEFON_DSA_OPUS_K2_QBITS");
        if (s && s[0]) {
            const int v = std::atoi(s);
            if (v == 8 || v == 12) return v;
        }
        return opus_k2::kDefaultQBits;
    }();
    return k2_qbits;
}

static bool get_opus_k2_warm_tau_enabled() {
    static const bool on = []() {
        const char* s = hf::env::get("NEFON_DSA_OPUS_K2_WARM_TAU");
        return s && s[0] && (s[0] == '1' || s[0] == 't' || s[0] == 'T' || s[0] == 'y' || s[0] == 'Y');
    }();
    return on;
}

static bool get_opus_k2_debug() {
    static const bool on = []() {
        const char* s = hf::env::get("NEFON_DSA_OPUS_K2_DEBUG");
        return s && s[0] && (s[0] == '1' || s[0] == 't' || s[0] == 'T' || s[0] == 'y' || s[0] == 'Y');
    }();
    return on;
}

static uint32_t get_opus_k2_cand_cap_env() {
    static const uint32_t cap = []() -> uint32_t {
        const char* s = hf::env::get("NEFON_DSA_OPUS_K2_CAND_CAP");
        if (s && s[0]) {
            const int v = std::atoi(s);
            if (v >= 2048 && v <= 32768) return static_cast<uint32_t>(v);
        }
        return 0u;  // auto: sized from the context length
    }();
    return cap;
}

// Sizes the warm-tau sample, per-row candidate capacity and query group for up to max_seq keys.
// Supports caller-provided buf_bytes > 8 MiB (e.g. 84-116.5 MiB) when allow_large_scratch=true,
// balancing query group size evenly across passes (128K: 8 -> 1-2 passes; 512K: 9 -> 1-2 passes).
static bool pick_opus_k2_warm_shape(
    int rem_m,
    int topk,
    int q_bits,
    int max_seq,
    size_t buf_bytes,
    int& out_m_group,
    uint32_t& out_cand_cap,
    int& out_sample_k,
    bool allow_large_scratch = true)
{
    if (rem_m <= 8 || topk <= 0 || max_seq <= topk) return false;
    const int sample_k = opus_k2::opus_k2_pick_sample_k(static_cast<uint32_t>(max_seq));
    uint32_t want_cap = opus_k2::opus_k2_pick_cand_cap(static_cast<uint32_t>(max_seq), topk, sample_k);
    if (want_cap == 0u) return false;
    if (const uint32_t env_cap = get_opus_k2_cand_cap_env(); env_cap != 0u) {
        want_cap = std::max({env_cap, static_cast<uint32_t>(topk), static_cast<uint32_t>(sample_k / 2)});
    }
    const int cap_m = std::min(rem_m, 2048);
    const int max_aligned = ((cap_m + 15) / 16) * 16;

    for (int m_try = max_aligned; m_try >= 16; m_try -= 16) {
        const auto lay = opus_k2::compute_opus_k2_scratch_layout(
            static_cast<size_t>(m_try), static_cast<size_t>(want_cap), q_bits);
        if (lay.valid && (allow_large_scratch || lay.fits_8mib) && lay.total_bytes <= buf_bytes) {
            const int passes = (cap_m + m_try - 1) / m_try;
            const int m_bal = (((cap_m + passes - 1) / passes) + 15) & ~15;
            out_m_group = std::min(cap_m, m_bal);
            out_cand_cap = want_cap;
            out_sample_k = sample_k;
            return true;
        }
    }
    return false;
}

static bool try_launch_opus_k2_dense_scores(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    size_t score_stride,
    int past_len,
    int M,
    int k_start,
    int k_end,
    int topk,
    cudaStream_t stream)
{
    if (!opus_k2::opus_k2_env_enabled() || M <= 0 || k_end <= k_start) return false;
    const int k2_qbits = get_opus_k2_qbits();
    const auto lay = opus_k2::compute_opus_k2_scratch_layout(
        static_cast<size_t>(M), /*cand_cap=*/0ULL, k2_qbits);
    if (!lay.valid || !lay.fits_8mib) return false;

    static std::mutex k2_mtx;
    static void* k2_scratch = nullptr;
    static size_t k2_scratch_cap = 0;
    void* buf = nullptr;
    size_t buf_cap = 0;
    {
        std::lock_guard<std::mutex> lock(k2_mtx);
        if (k2_scratch_cap < lay.total_bytes) {
            const size_t want = std::max<size_t>(lay.total_bytes, 512ULL << 10);
            void* next_buf = nullptr;
            if (cudaMalloc(&next_buf, want) != cudaSuccess) return false;
            k2_scratch = next_buf;
            k2_scratch_cap = want;
        }
        buf = k2_scratch;
        buf_cap = k2_scratch_cap;
    }

    opus_k2::OpusK2ScanParams p{};
    p.d_iq = iq;
    p.d_iw_scaled = iw_scaled;
    p.d_idx_k_i4 = idx_k_cache_bytes;
    p.topk = topk;
    p.M = M;
    p.past_len = past_len;
    p.key_base = static_cast<uint32_t>(k_start);
    p.n_keys = static_cast<uint32_t>(k_end - k_start);
    p.cand_cap = 0u;
    p.q_bits = k2_qbits;
    p.causal = true;
    p.emit_dense_scores = true;
    p.d_dense_scores = d_scores_scratch;
    p.score_stride = score_stride;
    p.d_scratch = buf;
    p.scratch_bytes = buf_cap;
    return opus_k2::launch_opus_k2_int4_wmma_dsa_scan(p, stream) == 0;
}

static bool try_launch_opus_k2_dense_topk_chunked(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len,
    int M,
    int topk,
    cudaStream_t stream)
{
    if (!opus_k2::opus_k2_env_enabled() || !iq || !iw_scaled || !idx_k_cache_bytes ||
        !d_scores_scratch || !d_topk_idx || !d_topk_counts || M <= 8 || topk <= 0) {
        return false;
    }
    DsaFastScratch* fast_sc = (topk <= DSA_STREAM_MAX_K_PUBLIC) ? get_dsa_fast_scratch(stream) : nullptr;
    if (fast_sc == nullptr || fast_sc->stream_run_keys[0] == nullptr) return false;

    const int sub_m_cap = std::min(M, 64);
    const size_t max_k_raw = (scores_buf_bytes / (static_cast<size_t>(sub_m_cap) * sizeof(float))) & ~static_cast<size_t>(127);
    const int k_chunk_cap = static_cast<int>(std::min<size_t>(max_k_raw, static_cast<size_t>(kStreamIndexKeyBlock)));
    if (k_chunk_cap < 256) return false;

    for (int off = 0; off < M; off += sub_m_cap) {
        const int sm = std::min(sub_m_cap, M - off);
        const int past_q = past_len + off;
        const int max_seq_q = past_q + sm;
        const float* iq_q = iq + static_cast<size_t>(off) * static_cast<size_t>(4 * 128);
        const float* iw_q = iw_scaled + static_cast<size_t>(off) * 4ULL;
        int32_t* out_idx_q = d_topk_idx + static_cast<size_t>(off) * static_cast<size_t>(topk);
        int32_t* out_cnt_q = d_topk_counts + off;

        if (max_seq_q <= topk) {
            const int blocks = (sm + 255) / 256;
            dsa_idx_dense_counts_kernel<<<blocks, 256, 0, stream>>>(out_cnt_q, past_q, sm);
            continue;
        }
        if (max_seq_q <= k_chunk_cap) {
            const size_t stride = static_cast<size_t>(max_seq_q);
            if (!try_launch_opus_k2_dense_scores(
                    iq_q, iw_q, idx_k_cache_bytes, d_scores_scratch, stride,
                    past_q, sm, 0, max_seq_q, topk, stream)) {
                return false;
            }
            const int num_b = std::max(1, std::min(32, (max_seq_q + 511) / 512));
            dsa_idx_topk_hist11_t_kernel<float><<<dim3(num_b, sm), 256, 0, stream>>>(
                d_scores_scratch, fast_sc->idx_hist, past_q, sm, topk, stride,
                nullptr, nullptr, 0, max_seq_q, nullptr);
            dsa_idx_topk_find_cut11_kernel<<<sm, 256, 0, stream>>>(
                fast_sc->idx_hist, fast_sc->idx_meta, out_cnt_q, past_q, sm, topk,
                nullptr, nullptr, 0, max_seq_q, nullptr);
            dsa_idx_topk_partition11_t_kernel<float><<<dim3(num_b, sm), 256, 0, stream>>>(
                d_scores_scratch, fast_sc->idx_meta, out_idx_q,
                fast_sc->cand_keys, fast_sc->cand_idx, past_q, sm, topk, stride,
                nullptr, nullptr, 0, max_seq_q, nullptr);
            dsa_idx_topk_finish_cut_t_kernel<float><<<sm, 256, 0, stream>>>(
                d_scores_scratch, fast_sc->idx_meta, fast_sc->cand_keys, fast_sc->cand_idx,
                out_idx_q, out_cnt_q, past_q, sm, topk, stride,
                nullptr, nullptr, 0, max_seq_q, nullptr);
            continue;
        }

        int cur_slot = 0;
        int chunk_idx = 0;
        for (int k_start = 0; k_start < max_seq_q; k_start += k_chunk_cap, ++chunk_idx) {
            const int k_end = std::min(k_start + k_chunk_cap, max_seq_q);
            const int k_len = k_end - k_start;
            const bool is_first = (chunk_idx == 0);
            const bool is_last  = (k_end >= max_seq_q);
            const size_t stride = static_cast<size_t>(k_len);
            if (!try_launch_opus_k2_dense_scores(
                    iq_q, iw_q, idx_k_cache_bytes, d_scores_scratch, stride,
                    past_q, sm, k_start, k_end, topk, stream)) {
                return false;
            }
            const int num_b = std::max(1, std::min(32, (k_len + 511) / 512));
            dsa_idx_topk_hist11_t_kernel<float><<<dim3(num_b, sm), 256, 0, stream>>>(
                d_scores_scratch, fast_sc->idx_hist, past_q, sm, topk, stride,
                nullptr, nullptr, k_start, k_end, nullptr);
            dsa_idx_topk_find_cut11_kernel<<<sm, 256, 0, stream>>>(
                fast_sc->idx_hist, fast_sc->idx_meta, out_cnt_q, past_q, sm, topk,
                nullptr, nullptr, k_start, k_end, nullptr);
            dsa_idx_topk_partition11_t_kernel<float><<<dim3(num_b, sm), 256, 0, stream>>>(
                d_scores_scratch, fast_sc->idx_meta, out_idx_q,
                fast_sc->cand_keys, fast_sc->cand_idx, past_q, sm, topk, stride,
                nullptr, nullptr, k_start, k_end, nullptr);
            dsa_idx_topk_finish_cut_t_kernel<float><<<sm, 256, 0, stream>>>(
                d_scores_scratch, fast_sc->idx_meta, fast_sc->cand_keys, fast_sc->cand_idx,
                out_idx_q, out_cnt_q, past_q, sm, topk, stride,
                nullptr, nullptr, k_start, k_end, nullptr);
            const int in_slot  = is_first ? 0 : cur_slot;
            const int out_slot = is_first ? 0 : (cur_slot ^ 1);
            dsa_idx_stream_merge_chunk_t_kernel<float><<<sm, 256, 0, stream>>>(
                d_scores_scratch,
                fast_sc->stream_run_keys[in_slot],
                fast_sc->stream_run_idx[in_slot],
                fast_sc->stream_run_cnt[in_slot],
                fast_sc->stream_run_keys[out_slot],
                fast_sc->stream_run_idx[out_slot],
                fast_sc->stream_run_cnt[out_slot],
                out_idx_q, out_cnt_q,
                past_q, sm, topk, stride,
                k_start, k_end, is_first, is_last, nullptr);
            if (!is_first) cur_slot ^= 1;
        }
    }
    return true;
}

static bool try_launch_opus_k2_warm_topk(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    void* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len,
    int M,
    int max_seq,
    int topk,
    uint32_t cand_cap,
    int sample_k,
    cudaStream_t stream)
{
    if (!opus_k2::opus_k2_env_enabled() || !get_opus_k2_warm_tau_enabled()) return false;
    if (!iq || !iw_scaled || !idx_k_cache_bytes || !d_scores_scratch || !d_topk_idx || !d_topk_counts) {
        return false;
    }
    if (M <= 8 || M > 2048 || topk <= 0 || max_seq <= topk * 2) return false;
    if (((reinterpret_cast<uintptr_t>(iq) & 15ULL) != 0ULL) ||
        ((reinterpret_cast<uintptr_t>(d_scores_scratch) & 15ULL) != 0ULL)) {
        return false;
    }

    const int q_bits = get_opus_k2_qbits();
    const auto lay = opus_k2::compute_opus_k2_scratch_layout(
        static_cast<size_t>(M), static_cast<size_t>(cand_cap), q_bits);
    if (!lay.valid || scores_buf_bytes < lay.total_bytes) return false;

    static const bool strict_fallback = opus_k2::opus_k2_strict_fallback_env_enabled();
    const bool debug_on = get_opus_k2_debug();

    opus_k2::OpusK2ScanParams p{};
    p.d_iq = iq;
    p.d_iw_scaled = iw_scaled;
    p.d_idx_k_i4 = idx_k_cache_bytes;
    // Estimated tau: keeps ~topk + slack keys per row. The guaranteed bounds (topk-th of 4096 samples,
    // previous row's top-k minimum) kept ~max_seq/2 keys and overflowed cand_cap on nearly every row.
    // Rows with cand_cnt < topk are recomputed exactly by the overflow rescue below.
    p.strided_sample_k = sample_k;
    p.strided_rank_z = opus_k2::kWarmRankZ;
    p.topk = topk;
    p.M = M;
    p.past_len = past_len;
    p.key_base = 0u;
    p.n_keys = static_cast<uint32_t>(max_seq);
    p.cand_cap = cand_cap;
    p.q_bits = q_bits;
    p.causal = true;
    p.emit_dense_scores = false;
    p.tau_margin = 0.0f;
    p.allow_large_scratch = true;
    p.d_scratch = d_scores_scratch;
    p.scratch_bytes = scores_buf_bytes;

    if (opus_k2::launch_opus_k2_int4_wmma_dsa_scan(p, stream) != 0) return false;

    uint8_t* base = static_cast<uint8_t*>(d_scores_scratch);
    uint8_t* d_qn = base + lay.qn_offset;
    float* d_q_half_sc = reinterpret_cast<float*>(base + lay.q_half_sc_offset);
    int32_t* d_q_bias = reinterpret_cast<int32_t*>(base + lay.q_bias_offset);
    float* d_w_copy = reinterpret_cast<float*>(base + lay.w_offset);
    uint32_t* d_cand_cnt = reinterpret_cast<uint32_t*>(base + lay.cand_cnt_offset);
    uint32_t* d_overflow = reinterpret_cast<uint32_t*>(base + lay.overflow_offset);
    opus_k2::OpusK2Cand* d_cands = reinterpret_cast<opus_k2::OpusK2Cand*>(base + lay.cands_offset);

    auto log_debug = [&](uint32_t h_ov) {
        if (!debug_on) return;
        std::vector<uint32_t> h_cnt(static_cast<size_t>(M), 0u);
        if (cudaMemcpyAsync(h_cnt.data(), d_cand_cnt, static_cast<size_t>(M) * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
            cudaStreamSynchronize(stream) == cudaSuccess) {
            uint32_t mn = 0xFFFFFFFFu, mx = 0u, n_ov_rows = 0u;
            uint64_t sum = 0u;
            for (int i = 0; i < M; ++i) {
                const uint32_t c = h_cnt[i];
                if (c == 0xFFFFFFFFu || c > cand_cap) {
                    ++n_ov_rows;
                } else {
                    mn = std::min(mn, c);
                    mx = std::max(mx, c);
                    sum += c;
                }
            }
            static std::atomic<int> dbg_prints{0};
            if (h_ov != 0u || n_ov_rows != 0u || dbg_prints.fetch_add(1) < 16) {
                const uint32_t ok_rows = static_cast<uint32_t>(M) - n_ov_rows;
                std::fprintf(stderr,
                    "[opus_k2_debug] M=%d max_seq=%d cap=%u sample=%d ov=%u ov_rows=%u cand_min=%u cand_avg=%llu cand_max=%u\n",
                    M, max_seq, cand_cap, sample_k,
                    h_ov, n_ov_rows, (ok_rows ? mn : 0u),
                    static_cast<unsigned long long>(ok_rows ? (sum / ok_rows) : 0ULL), mx);
            }
        }
    };

    if (strict_fallback) {
        if (opus_k2::launch_opus_k2_select_topk_from_cands(
                d_cands, d_cand_cnt, d_overflow, cand_cap, topk, past_len, M,
                d_topk_idx, d_topk_counts, stream, nullptr, /*mark_overflow_rows=*/false) != 0) {
            return false;
        }
        uint32_t h_ov = 0u;
        if (cudaMemcpyAsync(&h_ov, d_overflow, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        if (debug_on) log_debug(h_ov);
        return h_ov == 0u;
    }

    if (opus_k2::launch_opus_k2_select_topk_from_cands(
            d_cands, d_cand_cnt, d_overflow, cand_cap, topk, past_len, M,
            d_topk_idx, d_topk_counts, stream, nullptr, /*mark_overflow_rows=*/true) != 0) {
        return false;
    }
    if (debug_on) {
        uint32_t h_ov = 0u;
        if (cudaMemcpyAsync(&h_ov, d_overflow, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
            cudaStreamSynchronize(stream) == cudaSuccess) {
            log_debug(h_ov);
        }
    }
    if (opus_k2::launch_opus_k2_overflow_row_fallback(
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, idx_k_cache_bytes, nullptr,
            d_cands, d_cand_cnt, d_overflow, cand_cap, M, past_len,
            0u, static_cast<uint32_t>(max_seq), topk, q_bits, true,
            d_topk_idx, d_topk_counts, stream) != 0) {
        return false;
    }
    return true;
}
#endif

static void launch_dsa_idx_score_topk_impl(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4,
    bool already_flushed,
    const int32_t* d_row_lens,
    bool allow_k2_warm)
{
    if (M <= 0) {
        return;
    }
    if (d_row_lens == nullptr && past_len + M <= topk) {
        const int blocks = (M + 255) / 256;
        dsa_idx_dense_counts_kernel<<<blocks, 256, 0, stream>>>(d_topk_counts, past_len, M);
        return;
    }

    const int max_seq = past_len + M;
    const size_t score_stride = static_cast<size_t>(max_seq);

#if defined(__HIP_PLATFORM_AMD__)
    if (!already_flushed) maybe_sync_dsa_idx_amd(stream, M, "launch_dsa_idx_score_topk");
#else
    (void)already_flushed;
#endif

    // Non-streaming launch_dsa_idx_score_topk_impl guarantees populated dense d_scores_scratch
    // (used by parity tests and callers inspecting raw scores); K2 warm-tau (zero-dense-score)
    // runs exclusively in launch_dsa_idx_score_topk_stream_impl where d_scores_scratch is scratch.
    (void)allow_k2_warm;

    // Keep M=1 decode wide across key tiles (up to 256 CTAs), while bounding M>1 prefill
    // grid width to 32 tiles/token (up to 16K CTAs at M=512 instead of 131K CTAs).
    const int tile_cap = (M > 1) ? 32 : 256;
    const int num_k_tiles = std::max(1, std::min((max_seq + 7) / 8, tile_cap));
    const dim3 score_grid(num_k_tiles, M);

    DsaFastScratch* fast_sc = (M <= DSA_FAST_MAX_M && max_seq >= 2048)
        ? get_dsa_fast_scratch(stream) : nullptr;
    static const bool use_idx_fused = []() {
        const char* s = hf::env::get("NEFON_DSA_IDX_BF16_FUSED");
        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    bool hist_already_fused = false;

    if (idx_int4 && idx_d == 128) {
        if (idx_h == 4 && M <= 8) {
            const int mt_tiles = std::max(1, std::min((max_seq + 7) / 8, 256));
            const dim3 mt_grid(mt_tiles, 1);
            switch (M) {
                case 1:
                    dsa_idx_score_h4_d128_mt_i4_kernel<1><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                    break;
                case 2:
                    dsa_idx_score_h4_d128_mt_i4_kernel<2><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                    break;
                case 3:
                    dsa_idx_score_h4_d128_mt_i4_kernel<3><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                    break;
                case 4:
                    dsa_idx_score_h4_d128_mt_i4_kernel<4><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                    break;
                case 5:
                    dsa_idx_score_h4_d128_mt_i4_kernel<5><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                    break;
                case 6:
                    dsa_idx_score_h4_d128_mt_i4_kernel<6><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                    break;
                case 7:
                    dsa_idx_score_h4_d128_mt_i4_kernel<7><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                    break;
                default:
                    dsa_idx_score_h4_d128_mt_i4_kernel<8><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                    break;
            }
        } else if (idx_h == 4 && M > 8) {
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
            const bool k2_done = try_launch_opus_k2_dense_scores(
                iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, score_stride,
                past_len, M, 0, max_seq, topk, stream);
            if (!k2_done) {
#endif
            static const bool use_tiled16_i4 = []() {
                const char* s = hf::env::get("NEFON_DSA_IDX_TILED");
                return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
            }();
#if NEFON_HAS_IDX_WMMA_I4
            static const bool use_wmma_i4 = []() {
                const char* s = hf::env::get("NEFON_DSA_IDX_WMMA");
                return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
            }();
            if (use_wmma_i4 && nefon_gpu_supports_tensor_f16()) {
                static const bool use_prenorm_q = []() {
                    const char* s = hf::env::get("NEFON_DSA_IDX_PRENORM_Q");
                    return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
                }();
                const half* iq_q16 = nullptr;
                const float* iw_prenorm = nullptr;
                const bool prenorm_ok = use_prenorm_q &&
                    lookup_dsa_prenorm_q(iq, iw_scaled, M, idx_h, idx_d, stream, &iq_q16, &iw_prenorm);
                const float* eff_iw = prenorm_ok ? iw_prenorm : iw_scaled;
                const bool fuse_h = use_idx_fused && !dsa_idx_split_hist() && (fast_sc != nullptr);
                uint32_t* g_hist = fuse_h ? fast_sc->idx_hist : nullptr;
                auto launch_wmma = [&]<int MT>(dim3 grid, size_t smem) {
                    if (prenorm_ok) {
                        if (fuse_h) dsa_idx_score_h4_d128_wmma_i4_tm_kernel<MT, false, true, true><<<grid, 256, smem, stream>>>(iq, eff_iw, idx_k_cache_bytes, d_scores_scratch, g_hist, past_len, M, topk, score_stride, iq_q16);
                        else        dsa_idx_score_h4_d128_wmma_i4_tm_kernel<MT, false, false, true><<<grid, 256, smem, stream>>>(iq, eff_iw, idx_k_cache_bytes, d_scores_scratch, g_hist, past_len, M, topk, score_stride, iq_q16);
                    } else {
                        if (fuse_h) dsa_idx_score_h4_d128_wmma_i4_tm_kernel<MT, false, true, false><<<grid, 256, smem, stream>>>(iq, eff_iw, idx_k_cache_bytes, d_scores_scratch, g_hist, past_len, M, topk, score_stride, nullptr);
                        else        dsa_idx_score_h4_d128_wmma_i4_tm_kernel<MT, false, false, false><<<grid, 256, smem, stream>>>(iq, eff_iw, idx_k_cache_bytes, d_scores_scratch, g_hist, past_len, M, topk, score_stride, nullptr);
                    }
                };
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
                if (M > 32 && prenorm_ok && dsa_idx_use_mt4()) {
                    const int m_tiles = (M + 63) / 64;
                    const int k_tiles = std::max(1, std::min((max_seq + 127) / 128, std::max(32, 384 / std::max(1, m_tiles))));
                    launch_wmma.template operator()<4>(dim3(k_tiles, m_tiles), 4ULL * 4ULL * 16ULL * 128ULL * sizeof(half));
                } else if (M > 16) {
                    const int m_tiles = (M + 31) / 32;
                    const int k_tiles = std::max(1, std::min((max_seq + 127) / 128, std::max(32, 384 / std::max(1, m_tiles))));
                    const size_t smem = 2ULL * 4ULL * 16ULL * 128ULL * sizeof(half) + (fuse_h ? (32ULL * 64ULL * sizeof(uint32_t)) : 0ULL);
                    launch_wmma.template operator()<2>(dim3(k_tiles, m_tiles), smem);
                } else {
                    const int m_tiles = (M + 15) / 16;
                    const int k_tiles = std::max(1, std::min((max_seq + 127) / 128, std::max(32, 384 / std::max(1, m_tiles))));
                    const size_t smem = 1ULL * 4ULL * 16ULL * 128ULL * sizeof(half) + (fuse_h ? (16ULL * 64ULL * sizeof(uint32_t)) : 0ULL);
                    launch_wmma.template operator()<1>(dim3(k_tiles, m_tiles), smem);
                }
#else
                const int m_tiles = (M + 31) / 32;
                const int k_tiles = std::max(1, std::min((max_seq + 127) / 128, std::max(32, 384 / std::max(1, m_tiles))));
                launch_wmma.template operator()<2>(dim3(k_tiles, m_tiles), 0);
#endif
                hist_already_fused = fuse_h;
            } else
#endif
            if (use_tiled16_i4) {
                const int m_tiles = (M + 15) / 16;
                const int k_tiles = std::max(1, std::min((max_seq + 15) / 16, 128));
                dsa_idx_score_h4_d128_tiled16_i4_kernel<<<dim3(k_tiles, m_tiles), 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch,
                    past_len, M, topk, score_stride);
            } else {
                dsa_idx_score_d128_i4_kernel<<<score_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch,
                    past_len, M, idx_h, topk, score_stride);
            }
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
            }
#endif
        } else {
            dsa_idx_score_d128_i4_kernel<<<score_grid, 256, 0, stream>>>(
                iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch,
                past_len, M, idx_h, topk, score_stride);
        }
    } else if (idx_d == 128 && idx_h == 4 && M <= 8) {
        const int mt_tiles = std::max(1, std::min((max_seq + 7) / 8, 256));
        const dim3 mt_grid(mt_tiles, 1);
        switch (M) {
            case 1:
                dsa_idx_score_h4_d128_mt_kernel<1><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                break;
            case 2:
                dsa_idx_score_h4_d128_mt_kernel<2><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                break;
            case 3:
                dsa_idx_score_h4_d128_mt_kernel<3><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                break;
            case 4:
                dsa_idx_score_h4_d128_mt_kernel<4><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                break;
            case 5:
                dsa_idx_score_h4_d128_mt_kernel<5><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                break;
            case 6:
                dsa_idx_score_h4_d128_mt_kernel<6><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                break;
            case 7:
                dsa_idx_score_h4_d128_mt_kernel<7><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                break;
            default:
                dsa_idx_score_h4_d128_mt_kernel<8><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, past_len, M, topk, score_stride);
                break;
        }
    } else if (idx_d == 128 && idx_h == 4 && M > 8) {
        static const bool use_tiled16 = []() {
            const char* s = hf::env::get("NEFON_DSA_IDX_TILED");
            return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
        }();
        if (use_tiled16) {
            const int m_tiles = (M + 15) / 16;
            const int k_tiles = std::max(1, std::min((max_seq + 15) / 16, 128));
            dsa_idx_score_h4_d128_tiled16_kernel<<<dim3(k_tiles, m_tiles), 256, 0, stream>>>(
                iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch,
                past_len, M, topk, score_stride);
        } else {
            dsa_idx_score_d128_kernel<<<score_grid, 256, 0, stream>>>(
                iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch,
                past_len, M, idx_h, topk, score_stride);
        }
    } else if (idx_d == 128 && idx_h <= 8) {
        dsa_idx_score_d128_kernel<<<score_grid, 256, 0, stream>>>(
            iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch,
            past_len, M, idx_h, topk, score_stride);
    } else {
        dsa_idx_score_general_kernel<<<score_grid, 256, 0, stream>>>(
            iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch,
            past_len, M, idx_h, idx_d, topk, score_stride);
    }

    if (fast_sc != nullptr) {
        const int num_b = std::max(1, std::min(32, (max_seq + 511) / 512));
        if (!hist_already_fused) {
            dsa_idx_topk_hist11_t_kernel<float><<<dim3(num_b, M), 256, 0, stream>>>(
                d_scores_scratch, fast_sc->idx_hist, past_len, M, topk, score_stride,
                nullptr, nullptr, 0, -1, d_row_lens);
        }
        dsa_idx_topk_find_cut11_kernel<<<M, 256, 0, stream>>>(
            fast_sc->idx_hist, fast_sc->idx_meta, d_topk_counts, past_len, M, topk,
            nullptr, nullptr, 0, -1, d_row_lens);
        dsa_idx_topk_partition11_t_kernel<float><<<dim3(num_b, M), 256, 0, stream>>>(
            d_scores_scratch, fast_sc->idx_meta, d_topk_idx,
            fast_sc->cand_keys, fast_sc->cand_idx, past_len, M, topk, score_stride,
            nullptr, nullptr, 0, -1, d_row_lens);
        dsa_idx_topk_finish_cut_t_kernel<float><<<M, 256, 0, stream>>>(
            d_scores_scratch, fast_sc->idx_meta, fast_sc->cand_keys, fast_sc->cand_idx,
            d_topk_idx, d_topk_counts, past_len, M, topk, score_stride,
            nullptr, nullptr, 0, -1, d_row_lens);
    } else {
        dsa_idx_exact_radix_topk_kernel<<<M, 256, 0, stream>>>(
            d_scores_scratch, d_topk_idx, d_topk_counts, past_len, M, topk, score_stride,
            nullptr, nullptr, d_row_lens);
    }
}

void launch_dsa_idx_score_topk(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4,
    bool already_flushed,
    const int32_t* d_row_lens)
{
    launch_dsa_idx_score_topk_impl(
        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, d_topk_idx, d_topk_counts,
        past_len, M, idx_h, idx_d, topk, stream, idx_int4, already_flushed, d_row_lens,
        /*allow_k2_warm=*/true);
}

void launch_dsa_idx_score_topk_bf16(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    uint16_t* d_scores_bf16_scratch,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4,
    bool already_flushed,
    const int32_t* d_row_lens)
{
    if (M <= 0) return;
    if (d_row_lens == nullptr && past_len + M <= topk) {
        const int blocks = (M + 255) / 256;
        dsa_idx_dense_counts_kernel<<<blocks, 256, 0, stream>>>(d_topk_counts, past_len, M);
        return;
    }

    const int max_seq = past_len + M;
    const size_t score_stride = static_cast<size_t>(max_seq);

#if defined(__HIP_PLATFORM_AMD__)
    if (!already_flushed) maybe_sync_dsa_idx_amd(stream, M, "launch_dsa_idx_score_topk_bf16");
#else
    (void)already_flushed;
#endif

    DsaFastScratch* fast_sc = (M <= DSA_FAST_MAX_M && max_seq >= 2048)
        ? get_dsa_fast_scratch(stream) : nullptr;
    static const bool use_idx_fused = []() {
        const char* s = hf::env::get("NEFON_DSA_IDX_BF16_FUSED");
        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    bool hist_already_fused = false;

#if NEFON_HAS_IDX_WMMA_I4
    if (idx_int4 && idx_d == 128 && idx_h == 4 && M > 8 && nefon_gpu_supports_tensor_f16()) {
        static const bool use_prenorm_q = []() {
            const char* s = hf::env::get("NEFON_DSA_IDX_PRENORM_Q");
            return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
        }();
        const half* iq_q16 = nullptr;
        const float* iw_prenorm = nullptr;
        const bool prenorm_ok = use_prenorm_q &&
            lookup_dsa_prenorm_q(iq, iw_scaled, M, idx_h, idx_d, stream, &iq_q16, &iw_prenorm);
        const float* eff_iw = prenorm_ok ? iw_prenorm : iw_scaled;
        const bool fuse_h = use_idx_fused && !dsa_idx_split_hist() && (fast_sc != nullptr);
        uint32_t* g_hist = fuse_h ? fast_sc->idx_hist : nullptr;
        auto launch_wmma = [&]<int MT>(dim3 grid, size_t smem) {
            if (prenorm_ok) {
                if (fuse_h) dsa_idx_score_h4_d128_wmma_i4_tm_kernel<MT, true, true, true><<<grid, 256, smem, stream>>>(iq, eff_iw, idx_k_cache_bytes, d_scores_bf16_scratch, g_hist, past_len, M, topk, score_stride, iq_q16);
                else        dsa_idx_score_h4_d128_wmma_i4_tm_kernel<MT, true, false, true><<<grid, 256, smem, stream>>>(iq, eff_iw, idx_k_cache_bytes, d_scores_bf16_scratch, g_hist, past_len, M, topk, score_stride, iq_q16);
            } else {
                if (fuse_h) dsa_idx_score_h4_d128_wmma_i4_tm_kernel<MT, true, true, false><<<grid, 256, smem, stream>>>(iq, eff_iw, idx_k_cache_bytes, d_scores_bf16_scratch, g_hist, past_len, M, topk, score_stride, nullptr);
                else        dsa_idx_score_h4_d128_wmma_i4_tm_kernel<MT, true, false, false><<<grid, 256, smem, stream>>>(iq, eff_iw, idx_k_cache_bytes, d_scores_bf16_scratch, g_hist, past_len, M, topk, score_stride, nullptr);
            }
        };
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        if (M > 32 && prenorm_ok && dsa_idx_use_mt4()) {
            const int m_tiles = (M + 63) / 64;
            const int k_tiles = std::max(1, std::min((max_seq + 127) / 128, std::max(32, 384 / std::max(1, m_tiles))));
            launch_wmma.template operator()<4>(dim3(k_tiles, m_tiles), 4ULL * 4ULL * 16ULL * 128ULL * sizeof(half));
        } else if (M > 16) {
            const int m_tiles = (M + 31) / 32;
            const int k_tiles = std::max(1, std::min((max_seq + 127) / 128, std::max(32, 384 / std::max(1, m_tiles))));
            const size_t smem = 2ULL * 4ULL * 16ULL * 128ULL * sizeof(half) + (fuse_h ? (32ULL * 64ULL * sizeof(uint32_t)) : 0ULL);
            launch_wmma.template operator()<2>(dim3(k_tiles, m_tiles), smem);
        } else {
            const int m_tiles = (M + 15) / 16;
            const int k_tiles = std::max(1, std::min((max_seq + 127) / 128, std::max(32, 384 / std::max(1, m_tiles))));
            const size_t smem = 1ULL * 4ULL * 16ULL * 128ULL * sizeof(half) + (fuse_h ? (16ULL * 64ULL * sizeof(uint32_t)) : 0ULL);
            launch_wmma.template operator()<1>(dim3(k_tiles, m_tiles), smem);
        }
#else
        const int m_tiles = (M + 31) / 32;
        const int k_tiles = std::max(1, std::min((max_seq + 127) / 128, std::max(32, 384 / std::max(1, m_tiles))));
        launch_wmma.template operator()<2>(dim3(k_tiles, m_tiles), 0);
#endif
        hist_already_fused = fuse_h;
    } else
#endif
    {
        const int tile_cap = (M > 1) ? 32 : 256;
        const int num_k_tiles = std::max(1, std::min((max_seq + 7) / 8, tile_cap));
        dsa_idx_score_general_bf16_kernel<<<dim3(num_k_tiles, M), 256, 0, stream>>>(
            iq, iw_scaled, idx_k_cache_bytes, d_scores_bf16_scratch,
            past_len, M, idx_h, idx_d, topk, score_stride, idx_int4);
    }

    if (fast_sc != nullptr) {
        const int num_b = std::max(1, std::min(32, (max_seq + 511) / 512));
        if (!hist_already_fused) {
            dsa_idx_topk_hist11_t_kernel<uint16_t><<<dim3(num_b, M), 256, 0, stream>>>(
                d_scores_bf16_scratch, fast_sc->idx_hist, past_len, M, topk, score_stride,
                nullptr, nullptr, 0, -1, d_row_lens);
        }
        dsa_idx_topk_find_cut11_kernel<<<M, 256, 0, stream>>>(
            fast_sc->idx_hist, fast_sc->idx_meta, d_topk_counts, past_len, M, topk,
            nullptr, nullptr, 0, -1, d_row_lens);
        dsa_idx_topk_partition11_t_kernel<uint16_t><<<dim3(num_b, M), 256, 0, stream>>>(
            d_scores_bf16_scratch, fast_sc->idx_meta, d_topk_idx,
            fast_sc->cand_keys, fast_sc->cand_idx, past_len, M, topk, score_stride,
            nullptr, nullptr, 0, -1, d_row_lens);
        dsa_idx_topk_finish_cut_t_kernel<uint16_t><<<M, 256, 0, stream>>>(
            d_scores_bf16_scratch, fast_sc->idx_meta, fast_sc->cand_keys, fast_sc->cand_idx,
            d_topk_idx, d_topk_counts, past_len, M, topk, score_stride,
            nullptr, nullptr, 0, -1, d_row_lens);
    } else {
        dsa_idx_exact_radix_topk_bf16_kernel<<<M, 256, 0, stream>>>(
            d_scores_bf16_scratch, d_topk_idx, d_topk_counts, past_len, M, topk, score_stride, d_row_lens);
    }
}

void launch_dsa_sparse_mqa_fp8(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream,
    const float* d_head_alpha)
{
    if (M <= 0 || n_heads <= 0 || D <= 0) {
        return;
    }
    if (D == 256) {
        const int q_groups = (n_heads + 15) / 16;
        const int est_sel = (d_topk_idx != nullptr && topk_cap > 0)
            ? std::min(past_len + M, topk_cap)
            : (past_len + M);
        const int want_s = compute_dsa_mqa_splits_bucketed(est_sel, M, D, n_heads);
        DsaFastScratch* fast_sc = (want_s > 1) ? get_dsa_fast_scratch(stream) : nullptr;
        if (fast_sc != nullptr && want_s > 1) {
            dsa_sparse_mqa_fp8_d256_kvreuse_kernel<true><<<dim3(M, q_groups, want_s), 256, 0, stream>>>(
                q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                fast_sc->split_m, fast_sc->split_l, fast_sc->split_o,
                past_len, M, n_heads, topk_cap, scale, want_s, nullptr, nullptr, d_head_alpha);
            dsa_mqa_split_reduce_d256_kernel<<<dim3(M, n_heads), 256, 0, stream>>>(
                fast_sc->split_m, fast_sc->split_l, fast_sc->split_o, out_f32,
                M, n_heads, want_s);
        } else {
            dsa_sparse_mqa_fp8_d256_kvreuse_kernel<false><<<dim3(M, q_groups, 1), 256, 0, stream>>>(
                q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                nullptr, nullptr, nullptr,
                past_len, M, n_heads, topk_cap, scale, 1, nullptr, nullptr, d_head_alpha);
        }
    } else {
        const dim3 grid(M, n_heads);
        dsa_sparse_mqa_fp8_general_kernel<<<grid, 256, 0, stream>>>(
            q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
            past_len, M, n_heads, D, topk_cap, scale, nullptr, nullptr, d_head_alpha);
    }
}

void launch_dsa_kv_quant_store_k4v2(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    int past_len, int M, int max_seq, int D,
    cudaStream_t stream,
    bool eden_unbiased,
    uint32_t layer_idx)
{
    if (M <= 0 || D <= 0) {
        return;
    }
    if (D == 256) {
        if (eden_unbiased) {
            dsa_kv_quant_store_k4v2_eden_d256_kernel<<<M, 32, 0, stream>>>(
                k_in, v_in, kv_cache_bytes, past_len, M, max_seq, layer_idx);
        } else {
            dsa_kv_quant_store_k4v2_d256_kernel<<<M, 32, 0, stream>>>(
                k_in, v_in, kv_cache_bytes, past_len, M, max_seq);
        }
    } else {
        dsa_kv_quant_store_k4v2_general_kernel<<<M, 256, 0, stream>>>(
            k_in, v_in, kv_cache_bytes, past_len, M, max_seq, D);
    }
}

void launch_dsa_sparse_mqa_k4v2(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream,
    const float* d_head_alpha,
    bool eden_unbiased,
    uint32_t layer_idx)
{
    if (M <= 0 || n_heads <= 0 || D <= 0) {
        return;
    }
    if (D == 256) {
        const int q_groups = (n_heads + 15) / 16;
        const int est_sel = (d_topk_idx != nullptr && topk_cap > 0)
            ? std::min(past_len + M, topk_cap)
            : (past_len + M);
        const int want_s = compute_dsa_mqa_splits_bucketed(est_sel, M, D, n_heads);
        DsaFastScratch* fast_sc = (want_s > 1) ? get_dsa_fast_scratch(stream) : nullptr;
        if (eden_unbiased) {
            if (fast_sc != nullptr && want_s > 1) {
#if NEFON_HAS_DSA_MQA_FA2 && defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
                static const bool use_mqa_wmma = []() {
                    const char* s = hf::env::get("NEFON_DSA_MQA_WMMA");
                    return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
                }();
                static const bool use_mqa_h32 = []() {
                    const char* s = hf::env::get("NEFON_DSA_MQA_H32");
                    return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
                }();
                const int wmma_min_m = get_dsa_mqa_wmma_min_m();
                if (use_mqa_wmma && use_mqa_h32 && n_heads > 16 && n_heads <= 32 &&
                    M >= wmma_min_m && (M * want_s) <= DSA_FAST_MAX_SPLITS &&
                    nefon_gpu_supports_tensor_f16()) {
                    dsa_sparse_mqa_k4v2_eden_d256_wmma_fa2_h32_splitk_kernel<<<dim3(M, 1, want_s), 256, 0, stream>>>(
                        q_in, kv_cache_bytes, d_topk_idx, d_topk_counts,
                        fast_sc->split_m, fast_sc->split_l, fast_sc->split_o,
                        past_len, M, n_heads, topk_cap, scale, want_s, layer_idx,
                        nullptr, nullptr, d_head_alpha);
                    dsa_mqa_split_reduce_eden_d256_kernel<<<dim3(M, n_heads), 32, 0, stream>>>(
                        fast_sc->split_m, fast_sc->split_l, fast_sc->split_o, out_f32,
                        M, n_heads, want_s, layer_idx);
                    return;
                }
#endif
                dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel<true><<<dim3(M, q_groups, want_s), 256, 0, stream>>>(
                    q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                    fast_sc->split_m, fast_sc->split_l, fast_sc->split_o,
                    past_len, M, n_heads, topk_cap, scale, want_s, layer_idx, nullptr, nullptr, d_head_alpha);
                dsa_mqa_split_reduce_d256_kernel<<<dim3(M, n_heads), 256, 0, stream>>>(
                    fast_sc->split_m, fast_sc->split_l, fast_sc->split_o, out_f32,
                    M, n_heads, want_s);
            } else {
#if NEFON_HAS_DSA_MQA_FA2
                static const bool use_mqa_wmma = []() {
                    const char* s = hf::env::get("NEFON_DSA_MQA_WMMA");
                    return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
                }();
                if (use_mqa_wmma && M >= 16 && nefon_gpu_supports_tensor_f16()) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
                    static const bool use_mqa_h32 = []() {
                        const char* s = hf::env::get("NEFON_DSA_MQA_H32");
                        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
                    }();
                    if (use_mqa_h32 && n_heads > 16 && n_heads <= 32 && M >= 48) {
                        dsa_sparse_mqa_k4v2_eden_d256_wmma_fa2_h32_kernel<<<dim3(M, 1), 256, 0, stream>>>(
                            q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                            past_len, M, n_heads, topk_cap, scale, layer_idx, nullptr, nullptr, d_head_alpha);
                    } else
#endif
                    {
                        dsa_sparse_mqa_k4v2_eden_d256_wmma_fa2_kernel<<<dim3(M, q_groups), 256, 0, stream>>>(
                            q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                            past_len, M, n_heads, topk_cap, scale, layer_idx, nullptr, nullptr, d_head_alpha);
                    }
                } else
#endif
                {
                    dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel<false><<<dim3(M, q_groups, 1), 256, 0, stream>>>(
                        q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                        nullptr, nullptr, nullptr,
                        past_len, M, n_heads, topk_cap, scale, 1, layer_idx, nullptr, nullptr, d_head_alpha);
                }
            }
            return;
        }
        if (fast_sc != nullptr && want_s > 1) {
            dsa_sparse_mqa_k4v2_d256_kvreuse_kernel<true><<<dim3(M, q_groups, want_s), 256, 0, stream>>>(
                q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                fast_sc->split_m, fast_sc->split_l, fast_sc->split_o,
                past_len, M, n_heads, topk_cap, scale, want_s, nullptr, nullptr, d_head_alpha);
            dsa_mqa_split_reduce_d256_kernel<<<dim3(M, n_heads), 256, 0, stream>>>(
                fast_sc->split_m, fast_sc->split_l, fast_sc->split_o, out_f32,
                M, n_heads, want_s);
        } else {
#if NEFON_HAS_DSA_MQA_FA2
            static const bool use_mqa_wmma = []() {
                const char* s = hf::env::get("NEFON_DSA_MQA_WMMA");
                return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
            }();
            if (use_mqa_wmma && M >= 16 && nefon_gpu_supports_tensor_f16()) {
                dsa_sparse_mqa_k4v2_d256_wmma_fa2_kernel<<<dim3(M, q_groups), 256, 0, stream>>>(
                    q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                    past_len, M, n_heads, topk_cap, scale, nullptr, d_head_alpha);
            } else
#endif
            {
                dsa_sparse_mqa_k4v2_d256_kvreuse_kernel<false><<<dim3(M, q_groups, 1), 256, 0, stream>>>(
                    q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                    nullptr, nullptr, nullptr,
                    past_len, M, n_heads, topk_cap, scale, 1, nullptr, nullptr, d_head_alpha);
            }
        }
    } else {
        const dim3 grid(M, n_heads);
        dsa_sparse_mqa_k4v2_general_kernel<<<grid, 256, 0, stream>>>(
            q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
            past_len, M, n_heads, D, topk_cap, scale, nullptr, nullptr, d_head_alpha);
    }
}

__global__ __launch_bounds__(256)
void dsa_stage_mark_topk_kernel(
    const int32_t* __restrict__ d_topk_idx,
    const int32_t* __restrict__ d_topk_counts,
    uint8_t* __restrict__ d_mark,
    int past_len,
    int total_pos,
    int M,
    int topk_cap)
{
    const int m = blockIdx.y;
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || j >= topk_cap) return;
    const int n_sel = d_topk_counts ? min(d_topk_counts[m], topk_cap) : topk_cap;
    if (j >= n_sel) return;
    const int seq_len = min(past_len + m + 1, total_pos);
    const int32_t p = d_topk_idx[static_cast<size_t>(m) * static_cast<size_t>(topk_cap) + static_cast<size_t>(j)];
    if (p >= 0 && p < seq_len) {
        d_mark[p] = 1u;
    }
}

__global__ __launch_bounds__(256)
void dsa_stage_block_count_kernel(
    const uint8_t* __restrict__ d_mark,
    int32_t* __restrict__ d_block_counts,
    int total_pos)
{
    __shared__ int32_t s_cnt[256];
    const int tid = threadIdx.x;
    const int64_t p = static_cast<int64_t>(blockIdx.x) * 256 + tid;
    s_cnt[tid] = (p < static_cast<int64_t>(total_pos) && d_mark[static_cast<size_t>(p)] != 0u) ? 1 : 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        d_block_counts[blockIdx.x] = s_cnt[0];
    }
}

__global__ __launch_bounds__(256)
void dsa_stage_block_prefix_kernel(
    int32_t* __restrict__ d_block_counts,
    int n_blocks)
{
    __shared__ int32_t s[256];
    const int tid = threadIdx.x;
    int32_t carry = 0;
    for (int base = 0; base < n_blocks; base += 256) {
        const int idx = base + tid;
        s[tid] = (idx < n_blocks) ? d_block_counts[idx] : 0;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            const int32_t add = (tid >= off) ? s[tid - off] : 0;
            __syncthreads();
            s[tid] += add;
            __syncthreads();
        }
        if (idx < n_blocks) {
            d_block_counts[idx] = carry + ((tid > 0) ? s[tid - 1] : 0);
        }
        carry += s[255];
        __syncthreads();
    }
    if (tid == 0) {
        d_block_counts[n_blocks] = carry;
    }
}

__global__ __launch_bounds__(256)
void dsa_stage_assign_compact_kernel(
    const uint8_t* __restrict__ d_mark,
    const int32_t* __restrict__ d_block_offsets,
    int32_t* __restrict__ d_pos_to_compact,
    int32_t* __restrict__ d_unique_pos,
    int total_pos,
    size_t max_unique_cap)
{
    __shared__ int32_t s[256];
    const int tid = threadIdx.x;
    const int64_t p = static_cast<int64_t>(blockIdx.x) * 256 + tid;
    const int32_t mk = (p < static_cast<int64_t>(total_pos) && d_mark[static_cast<size_t>(p)] != 0u) ? 1 : 0;
    s[tid] = mk;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const int32_t add = (tid >= off) ? s[tid - off] : 0;
        __syncthreads();
        s[tid] += add;
        __syncthreads();
    }
    if (p < static_cast<int64_t>(total_pos)) {
        if (mk != 0) {
            const int32_t slot = d_block_offsets[blockIdx.x] + ((tid > 0) ? s[tid - 1] : 0);
            if (slot >= 0 && static_cast<size_t>(slot) < max_unique_cap) {
                d_pos_to_compact[static_cast<size_t>(p)] = slot;
                d_unique_pos[static_cast<size_t>(slot)] = static_cast<int32_t>(p);
            } else {
                d_pos_to_compact[static_cast<size_t>(p)] = -1;
            }
        } else {
            d_pos_to_compact[static_cast<size_t>(p)] = -1;
        }
    }
}

__global__ __launch_bounds__(32)
void dsa_stage_gather_rows_kernel(
    const uint8_t* __restrict__ kv_cache_host_dev,
    const int32_t* __restrict__ d_unique_pos,
    uint8_t* __restrict__ d_compact_kv,
    int unique_cnt,
    size_t row_bytes)
{
    const int slot = blockIdx.x;
    if (slot >= unique_cnt) return;
    const int lane = threadIdx.x;
    const int32_t src_p = d_unique_pos[slot];
    const uint8_t* src = kv_cache_host_dev + static_cast<size_t>(src_p) * row_bytes;
    uint8_t* dst = d_compact_kv + static_cast<size_t>(slot) * row_bytes;
    if ((row_bytes & 15ULL) == 0ULL &&
        (reinterpret_cast<uintptr_t>(src) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        const int n_u4 = static_cast<int>(row_bytes >> 4);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int i = lane; i < n_u4; i += 32) {
            d4[i] = s4[i];
        }
    } else {
        for (size_t i = static_cast<size_t>(lane); i < row_bytes; i += 32ULL) {
            dst[i] = src[i];
        }
    }
}

// Fixed-grid, device-count grid-stride indirect gather (0 D2H readback, 0 stream sync).
// Mirrors dsa_eu_gather_rows_dcount_kernel with optional current-chunk VRAM bypass.
__global__ __launch_bounds__(32)
void dsa_stage_unique_gather_dcount_kernel(
    const uint8_t* __restrict__ kv_cache_host_dev,
    const uint8_t* __restrict__ d_cur_kv,
    int cur_kv_past,
    int cur_kv_m,
    const int32_t* __restrict__ d_unique_pos,
    const int32_t* __restrict__ d_unique_cnt,
    size_t max_unique_cap,
    uint8_t* __restrict__ d_compact_kv,
    size_t row_bytes)
{
    const int ucnt = *d_unique_cnt;
    if (ucnt <= 0 || static_cast<size_t>(ucnt) > max_unique_cap) return;
    const int lane = static_cast<int>(threadIdx.x);
    const bool u4_row = ((row_bytes & 15ULL) == 0ULL) &&
                        ((reinterpret_cast<uintptr_t>(kv_cache_host_dev) & 15u) == 0u) &&
                        ((d_cur_kv == nullptr) || ((reinterpret_cast<uintptr_t>(d_cur_kv) & 15u) == 0u)) &&
                        ((reinterpret_cast<uintptr_t>(d_compact_kv) & 15u) == 0u);
    const int n_u4 = static_cast<int>(row_bytes >> 4);
    for (int slot = static_cast<int>(blockIdx.x); slot < ucnt; slot += static_cast<int>(gridDim.x)) {
        const int32_t src_p = d_unique_pos[slot];
        const bool in_cur = (d_cur_kv != nullptr) &&
                            (src_p >= cur_kv_past) &&
                            ((src_p - cur_kv_past) < cur_kv_m);
        const uint8_t* src = in_cur
            ? (d_cur_kv + static_cast<size_t>(src_p - cur_kv_past) * row_bytes)
            : (kv_cache_host_dev + static_cast<size_t>(src_p) * row_bytes);
        uint8_t* dst = d_compact_kv + static_cast<size_t>(slot) * row_bytes;
        if (u4_row) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src);
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            for (int i = lane; i < n_u4; i += 32) {
                d4[i] = s4[i];
            }
        } else {
            for (size_t i = static_cast<size_t>(lane); i < row_bytes; i += 32ULL) {
                dst[i] = src[i];
            }
        }
    }
}

__global__ __launch_bounds__(256)
void dsa_stage_remap_topk_kernel(
    const int32_t* __restrict__ d_topk_idx,
    const int32_t* __restrict__ d_topk_counts,
    const int32_t* __restrict__ d_pos_to_compact,
    int32_t* __restrict__ d_remapped_topk,
    int past_len,
    int total_pos,
    int M,
    int topk_cap)
{
    const int m = blockIdx.y;
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || j >= topk_cap) return;
    const int n_sel = d_topk_counts ? min(d_topk_counts[m], topk_cap) : topk_cap;
    const int seq_len = min(past_len + m + 1, total_pos);
    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(topk_cap) + static_cast<size_t>(j);
    if (j < n_sel) {
        const int32_t p = d_topk_idx[idx];
        d_remapped_topk[idx] = (p >= 0 && p < seq_len) ? d_pos_to_compact[p] : -1;
    } else {
        d_remapped_topk[idx] = -1;
    }
}

int dsa_stage_unique_max_sub_m(
    int total_pos, int topk_cap, size_t row_bytes, size_t staging_bytes)
{
    if (total_pos <= 0 || topk_cap <= 0 || row_bytes == 0 || staging_bytes <= 512ULL) {
        return 0;
    }
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    const int n_blocks = (total_pos + 255) / 256;
    const size_t fixed_meta =
        align256(static_cast<size_t>(total_pos)) +
        align256(static_cast<size_t>(total_pos) * sizeof(int32_t)) +
        align256(static_cast<size_t>(n_blocks + 1) * sizeof(int32_t));
    if (fixed_meta + row_bytes + 512ULL >= staging_bytes) {
        return 0;
    }
    const size_t avail = staging_bytes - fixed_meta;
    if (avail <= 768ULL) {
        return 0;
    }
    const size_t per_sel = row_bytes + 2ULL * sizeof(int32_t);
    const size_t k = static_cast<size_t>(topk_cap);
    if (k > (static_cast<size_t>(-1) / per_sel)) {
        return 0;
    }
    const size_t per_m = k * per_sel;
    size_t m_max = (avail - 768ULL) / per_m;
    if (m_max > 0x7FFFFFFFULL) {
        m_max = 0x7FFFFFFFULL;
    }
    // Verify exact aligned inequality to guarantee M_sub * topk_cap <= max_unique_cap.
    while (m_max > 0) {
        const size_t remap_bytes = align256(m_max * k * sizeof(int32_t));
        const size_t meta_bytes = fixed_meta + remap_bytes;
        if (meta_bytes + row_bytes + 512ULL < staging_bytes) {
            const size_t rem_bytes = staging_bytes - meta_bytes - 256ULL;
            const size_t max_unique_cap = rem_bytes / (row_bytes + sizeof(int32_t));
            if (m_max <= max_unique_cap / k) {
                break;
            }
        }
        --m_max;
    }
    return static_cast<int>(m_max);
}

static bool launch_dsa_stage_unique_host_kv_impl(
    const uint8_t* kv_cache_host_dev,
    const uint8_t* d_cur_kv,
    int cur_kv_past,
    int cur_kv_m,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    int past_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    void* staging_buf,
    size_t staging_bytes,
    bool allow_sync_fallback,
    const uint8_t*& out_staged_kv,
    const int32_t*& out_remapped_topk,
    cudaStream_t stream)
{
    out_staged_kv = kv_cache_host_dev;
    out_remapped_topk = d_topk_idx;
    if (!kv_cache_host_dev || !d_topk_idx || !staging_buf || M <= 0 || topk_cap <= 0 || row_bytes == 0) {
        return false;
    }
    // Every row m in [0..M-1] must be strictly sparse (past_len + m + 1 > topk_cap) so all accesses go through remapped_topk.
    if (past_len < topk_cap) {
        return false;
    }
    const int total_pos = past_len + M;
    const int n_blocks = (total_pos + 255) / 256;
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };

    const size_t mark_bytes    = align256(static_cast<size_t>(total_pos));
    const size_t map_bytes     = align256(static_cast<size_t>(total_pos) * sizeof(int32_t));
    const size_t bcnt_bytes    = align256(static_cast<size_t>(n_blocks + 1) * sizeof(int32_t));
    const size_t remap_bytes   = align256(static_cast<size_t>(M) * static_cast<size_t>(topk_cap) * sizeof(int32_t));
    const size_t meta_bytes    = mark_bytes + map_bytes + bcnt_bytes + remap_bytes;
    if (meta_bytes + row_bytes + 512ULL >= staging_bytes) {
        return false;
    }
    const size_t rem_bytes = staging_bytes - meta_bytes - 256ULL;
    const size_t max_unique_cap = rem_bytes / (row_bytes + sizeof(int32_t));
    if (max_unique_cap == 0) {
        return false;
    }

    // Pigeonhole overflow-free guarantee: unique_cnt <= M * topk_cap <= max_unique_cap.
    const bool pigeonhole_safe =
        (static_cast<size_t>(M) <= max_unique_cap / static_cast<size_t>(topk_cap));
    if (!allow_sync_fallback && !pigeonhole_safe) {
        return false;
    }

    static const bool force_sync = []() {
        const char* s = hf::env::get("NEFON_DSA_STAGE_UNIQUE_SYNC");
        return (s && s[0] && (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T'));
    }();
    const bool use_nosync = pigeonhole_safe && (!force_sync || !allow_sync_fallback);

    uint8_t* base = static_cast<uint8_t*>(staging_buf);
    size_t off = 0;
    uint8_t* d_mark          = base + off; off += mark_bytes;
    int32_t* d_pos_to_compact = reinterpret_cast<int32_t*>(base + off); off += map_bytes;
    int32_t* d_block_counts  = reinterpret_cast<int32_t*>(base + off); off += bcnt_bytes;
    int32_t* d_remapped_topk = reinterpret_cast<int32_t*>(base + off); off += remap_bytes;
    int32_t* d_unique_pos    = reinterpret_cast<int32_t*>(base + off);
    off += align256(max_unique_cap * sizeof(int32_t));
    uint8_t* d_compact_kv    = base + off;

    HF_CUDA_CHECK(cudaMemsetAsync(d_mark, 0, static_cast<size_t>(total_pos), stream));
    const dim3 topk_grid((topk_cap + 255) / 256, M);
    dsa_stage_mark_topk_kernel<<<topk_grid, 256, 0, stream>>>(
        d_topk_idx, d_topk_counts, d_mark, past_len, total_pos, M, topk_cap);
    dsa_stage_block_count_kernel<<<n_blocks, 256, 0, stream>>>(d_mark, d_block_counts, total_pos);
    dsa_stage_block_prefix_kernel<<<1, 256, 0, stream>>>(d_block_counts, n_blocks);

    if (use_nosync) {
        dsa_stage_assign_compact_kernel<<<n_blocks, 256, 0, stream>>>(
            d_mark, d_block_counts, d_pos_to_compact, d_unique_pos, total_pos, max_unique_cap);
        const int gather_blocks = exact_union_gather_grid_blocks(
            static_cast<int>(std::min<size_t>(static_cast<size_t>(M) * static_cast<size_t>(topk_cap), 2048ULL)));
        dsa_stage_unique_gather_dcount_kernel<<<gather_blocks, 32, 0, stream>>>(
            kv_cache_host_dev, d_cur_kv, cur_kv_past, cur_kv_m,
            d_unique_pos, d_block_counts + n_blocks, max_unique_cap, d_compact_kv, row_bytes);
        dsa_stage_remap_topk_kernel<<<topk_grid, 256, 0, stream>>>(
            d_topk_idx, d_topk_counts, d_pos_to_compact, d_remapped_topk, past_len, total_pos, M, topk_cap);
        HF_CUDA_CHECK(cudaPeekAtLastError());

        out_staged_kv = d_compact_kv;
        out_remapped_topk = d_remapped_topk;
        return true;
    }

    int32_t unique_cnt = 0;
    HF_CUDA_CHECK(cudaMemcpyAsync(
        &unique_cnt, d_block_counts + n_blocks, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (unique_cnt <= 0 || static_cast<size_t>(unique_cnt) > max_unique_cap) {
        return false;
    }

    dsa_stage_assign_compact_kernel<<<n_blocks, 256, 0, stream>>>(
        d_mark, d_block_counts, d_pos_to_compact, d_unique_pos, total_pos, max_unique_cap);
    dsa_stage_gather_rows_kernel<<<unique_cnt, 32, 0, stream>>>(
        kv_cache_host_dev, d_unique_pos, d_compact_kv, unique_cnt, row_bytes);
    dsa_stage_remap_topk_kernel<<<topk_grid, 256, 0, stream>>>(
        d_topk_idx, d_topk_counts, d_pos_to_compact, d_remapped_topk, past_len, total_pos, M, topk_cap);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    out_staged_kv = d_compact_kv;
    out_remapped_topk = d_remapped_topk;
    return true;
}

bool launch_dsa_stage_unique_host_kv(
    const uint8_t* kv_cache_host_dev,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    int past_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    void* staging_buf,
    size_t staging_bytes,
    const uint8_t*& out_staged_kv,
    const int32_t*& out_remapped_topk,
    cudaStream_t stream)
{
    return launch_dsa_stage_unique_host_kv_impl(
        kv_cache_host_dev, nullptr, 0, 0,
        d_topk_idx, d_topk_counts, past_len, M, topk_cap, row_bytes,
        staging_buf, staging_bytes, /*allow_sync_fallback=*/true,
        out_staged_kv, out_remapped_topk, stream);
}

bool launch_dsa_stage_unique_host_kv_nosync(
    const uint8_t* kv_cache_host_dev,
    const uint8_t* d_cur_kv,
    int cur_kv_past,
    int cur_kv_m,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    int past_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    void* staging_buf,
    size_t staging_bytes,
    const uint8_t*& out_staged_kv,
    const int32_t*& out_remapped_topk,
    cudaStream_t stream)
{
    return launch_dsa_stage_unique_host_kv_impl(
        kv_cache_host_dev, d_cur_kv, cur_kv_past, cur_kv_m,
        d_topk_idx, d_topk_counts, past_len, M, topk_cap, row_bytes,
        staging_buf, staging_bytes, /*allow_sync_fallback=*/false,
        out_staged_kv, out_remapped_topk, stream);
}

// ============================================================================
// Block-3A: Graph-Capture-Safe, Zero-Sync, Zero-Atomic Exact Union Verify
// Supports M in [2..11] (and M=1 for MTP seed dedup), K in [1..4096],
// 3 radix passes for max_seq_len <= 16,777,215, 4 passes up to 2^31 - 1.
// Zero external libs (no hipCUB), zero atomics, zero host readbacks.
// ============================================================================

namespace {

__global__ __launch_bounds__(256)
void dsa_eu_pack_pairs_kernel(
    const int32_t* __restrict__ d_topk_idx,
    const int32_t* __restrict__ d_topk_counts,
    int past_len,
    const int32_t* __restrict__ d_past_len,
    int M,
    int K,
    uint32_t* __restrict__ keys_out,
    uint32_t* __restrict__ vals_out,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int N = M * K;
    if (idx >= N) return;

    const int eff_past = d_past_len ? *d_past_len : past_len;
    const int m = idx / K;
    const int j = idx - m * K;
    const int seq_len = eff_past + m + 1;
    const int n_sel = d_topk_counts ? min(d_topk_counts[m], K) : K;
    const int32_t p = d_topk_idx[static_cast<size_t>(idx)];
    const bool ok = (j < n_sel && p >= 0 && p < seq_len);
    keys_out[idx] = ok ? static_cast<uint32_t>(p) : kExactUnionSentinel;
    vals_out[idx] = static_cast<uint32_t>(idx);
}

// Zero-atomic 256-bin histogram using 512 B LDS digit cache.
__global__ __launch_bounds__(256)
void dsa_eu_radix_hist_kernel(
    const uint32_t* __restrict__ keys_in,
    int N,
    int P,
    int shift,
    uint32_t* __restrict__ block_hist,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    __shared__ uint16_t s_dig[256];
    const int tid = static_cast<int>(threadIdx.x);
    const int p = static_cast<int>(blockIdx.x);
    const int idx = p * 256 + tid;
    s_dig[tid] = (idx < N)
        ? static_cast<uint16_t>((keys_in[idx] >> shift) & 0xFFu)
        : static_cast<uint16_t>(0xFFFFu);
    __syncthreads();

    uint32_t cnt = 0u;
    const uint16_t my_bin = static_cast<uint16_t>(tid);
#pragma unroll 8
    for (int t = 0; t < 256; ++t) {
        cnt += (s_dig[t] == my_bin) ? 1u : 0u;
    }
    block_hist[static_cast<size_t>(tid) * static_cast<size_t>(P) + static_cast<size_t>(p)] = cnt;
}

// Single-CTA in-place exclusive prefix scan across blocks per bucket, then across 256 buckets.
// Wave32-safe Hillis-Steele scan snapshots shared values into registers between two __syncthreads().
__global__ __launch_bounds__(256)
void dsa_eu_radix_scan_kernel(
    uint32_t* __restrict__ block_hist_offsets,
    int P,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    __shared__ uint32_t s_tot[256];
    const int b = static_cast<int>(threadIdx.x);
    const size_t row_off = static_cast<size_t>(b) * static_cast<size_t>(P);

    uint32_t run = 0u;
    for (int p = 0; p < P; ++p) {
        const uint32_t c = block_hist_offsets[row_off + static_cast<size_t>(p)];
        block_hist_offsets[row_off + static_cast<size_t>(p)] = run;
        run += c;
    }
    s_tot[b] = run;
    __syncthreads();

    for (int off = 1; off < 256; off <<= 1) {
        const uint32_t add = (b >= off) ? s_tot[b - off] : 0u;
        __syncthreads();
        s_tot[b] += add;
        __syncthreads();
    }

    const uint32_t bucket_base = (b > 0) ? s_tot[b - 1] : 0u;
    for (int p = 0; p < P; ++p) {
        block_hist_offsets[row_off + static_cast<size_t>(p)] += bucket_base;
    }
}

// Zero-atomic, 100% stable, deterministic scatter using 512 B LDS digit cache.
__global__ __launch_bounds__(256)
void dsa_eu_radix_scatter_kernel(
    const uint32_t* __restrict__ keys_in,
    const uint32_t* __restrict__ vals_in,
    const uint32_t* __restrict__ block_offsets,
    int N,
    int P,
    int shift,
    uint32_t* __restrict__ keys_out,
    uint32_t* __restrict__ vals_out,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    __shared__ uint16_t s_dig[256];
    const int tid = static_cast<int>(threadIdx.x);
    const int p = static_cast<int>(blockIdx.x);
    const int idx = p * 256 + tid;
    const bool active = (idx < N);

    uint32_t my_key = 0u;
    uint32_t my_val = 0u;
    uint16_t my_dig = 0xFFFFu;
    if (active) {
        my_key = keys_in[idx];
        my_val = vals_in[idx];
        my_dig = static_cast<uint16_t>((my_key >> shift) & 0xFFu);
    }
    s_dig[tid] = my_dig;
    __syncthreads();

    if (!active) return;

    uint32_t local_rank = 0u;
    for (int t = 0; t < tid; ++t) {
        local_rank += (s_dig[t] == my_dig) ? 1u : 0u;
    }
    const uint32_t dst =
        block_offsets[static_cast<size_t>(my_dig) * static_cast<size_t>(P) + static_cast<size_t>(p)] +
        local_rank;
    keys_out[dst] = my_key;
    vals_out[dst] = my_val;
}

// Computes unique head flags and block-inclusive prefix sums (1 KiB LDS, zero atomics, Wave32-safe).
__global__ __launch_bounds__(256)
void dsa_eu_flags_and_block_sum_kernel(
    const uint32_t* __restrict__ keys_sorted,
    uint32_t* __restrict__ flags,
    uint32_t* __restrict__ scan_incl,
    uint32_t* __restrict__ block_sums,
    int N,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    __shared__ uint32_t s_f[256];
    const int tid = static_cast<int>(threadIdx.x);
    const int p = static_cast<int>(blockIdx.x);
    const int idx = p * 256 + tid;

    uint32_t f = 0u;
    if (idx < N) {
        const uint32_t k = keys_sorted[idx];
        const bool sent = (k == kExactUnionSentinel);
        f = (!sent && (idx == 0 || k != keys_sorted[idx - 1])) ? 1u : 0u;
        flags[idx] = f;
    }
    s_f[tid] = f;
    __syncthreads();

    for (int off = 1; off < 256; off <<= 1) {
        const uint32_t add = (tid >= off) ? s_f[tid - off] : 0u;
        __syncthreads();
        s_f[tid] += add;
        __syncthreads();
    }

    if (idx < N) {
        scan_incl[idx] = s_f[tid];
    }
    if (tid == 255) {
        block_sums[p] = s_f[255];
    }
}

// In-place exclusive prefix sum over P <= 176 block sums + writes *d_union_count on device.
__global__ __launch_bounds__(256)
void dsa_eu_block_prefix_kernel(
    uint32_t* __restrict__ block_sums_offsets,
    int32_t* __restrict__ d_union_count,
    int P,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    __shared__ uint32_t s_b[256];
    const int tid = static_cast<int>(threadIdx.x);
    s_b[tid] = (tid < P) ? block_sums_offsets[tid] : 0u;
    __syncthreads();

    for (int off = 1; off < 256; off <<= 1) {
        const uint32_t add = (tid >= off) ? s_b[tid - off] : 0u;
        __syncthreads();
        s_b[tid] += add;
        __syncthreads();
    }

    if (tid < P) {
        block_sums_offsets[tid] = (tid > 0) ? s_b[tid - 1] : 0u;
    }
    if (tid == 0) {
        *d_union_count = (P > 0) ? static_cast<int32_t>(s_b[P - 1]) : 0;
    }
}

// Conflict-free write of U[uid] (flags==1 only) and permutation write of remap[val] = sent ? -1 : uid.
// Uses uid = block_offsets[p] + scan_incl[idx] - 1 so duplicate runs map to their run's first slot!
__global__ __launch_bounds__(256)
void dsa_eu_finalize_kernel(
    const uint32_t* __restrict__ keys_sorted,
    const uint32_t* __restrict__ vals_sorted,
    const uint32_t* __restrict__ flags,
    const uint32_t* __restrict__ scan_incl,
    const uint32_t* __restrict__ block_offsets,
    int32_t* __restrict__ unique_pos,
    int32_t* __restrict__ remapped_topk,
    int N,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int p = static_cast<int>(blockIdx.x);
    const int idx = p * 256 + static_cast<int>(threadIdx.x);
    if (idx >= N) return;

    const uint32_t k = keys_sorted[idx];
    const uint32_t v = vals_sorted[idx];
    if (k == kExactUnionSentinel) {
        remapped_topk[v] = -1;
    } else {
        const uint32_t uid = block_offsets[p] + scan_incl[idx] - 1u;
        if (flags[idx] != 0u) {
            unique_pos[uid] = static_cast<int32_t>(k);
        }
        remapped_topk[v] = static_cast<int32_t>(uid);
    }
}

// Fixed-grid, device-count grid-stride gather (uint4 vectorized for 240 B K4V2 & 528 B FP8).
__global__ __launch_bounds__(32)
void dsa_eu_gather_rows_dcount_kernel(
    const uint8_t* __restrict__ kv_cache_host_dev,
    const int32_t* __restrict__ d_unique_pos,
    const int32_t* __restrict__ d_union_count,
    uint8_t* __restrict__ d_compact_kv,
    size_t row_bytes,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int ucnt = *d_union_count;
    if (ucnt <= 0) return;

    const int lane = static_cast<int>(threadIdx.x);
    const bool u4_row = ((row_bytes & 15ULL) == 0ULL) &&
                        ((reinterpret_cast<uintptr_t>(kv_cache_host_dev) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(d_compact_kv) & 15u) == 0u);
    const int n_u4 = static_cast<int>(row_bytes >> 4);

    for (int slot = static_cast<int>(blockIdx.x); slot < ucnt; slot += static_cast<int>(gridDim.x)) {
        const int32_t src_p = d_unique_pos[slot];
        const uint8_t* src = kv_cache_host_dev + static_cast<size_t>(src_p) * row_bytes;
        uint8_t* dst = d_compact_kv + static_cast<size_t>(slot) * row_bytes;
        if (u4_row) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src);
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            for (int i = lane; i < n_u4; i += 32) {
                d4[i] = s4[i];
            }
        } else {
            for (size_t i = static_cast<size_t>(lane); i < row_bytes; i += 32ULL) {
                dst[i] = src[i];
            }
        }
    }
}

bool launch_dsa_exact_union_sort_dedup_impl(
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    int host_past_len,
    const int32_t* d_past_len,
    int max_seq_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    void* staging_buf,
    size_t staging_bytes,
    bool require_compact_kv,
    ExactUnionLayout& out_lay,
    int32_t*& out_unique_pos,
    int32_t*& out_remapped_topk,
    int32_t*& out_d_union_count,
    uint8_t*& out_compact_kv,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    out_lay = exact_union_layout(M, topk_cap, max_seq_len, row_bytes, staging_bytes, require_compact_kv);
    if (!out_lay.valid || !d_topk_idx || !staging_buf) {
        return false;
    }

    uint8_t* base = static_cast<uint8_t*>(staging_buf);
    uint32_t* keys_a        = reinterpret_cast<uint32_t*>(base + out_lay.keys_a_off);
    uint32_t* keys_b        = reinterpret_cast<uint32_t*>(base + out_lay.keys_b_off);
    uint32_t* vals_a        = reinterpret_cast<uint32_t*>(base + out_lay.vals_a_off);
    uint32_t* vals_b        = reinterpret_cast<uint32_t*>(base + out_lay.vals_b_off);
    uint32_t* block_hist    = reinterpret_cast<uint32_t*>(base + out_lay.block_hist_off);
    uint32_t* flags         = reinterpret_cast<uint32_t*>(base + out_lay.flags_off);
    uint32_t* scan_incl     = reinterpret_cast<uint32_t*>(base + out_lay.scan_incl_off);
    uint32_t* block_sums    = reinterpret_cast<uint32_t*>(base + out_lay.block_sums_off);
    int32_t*  unique_pos    = reinterpret_cast<int32_t*>(base + out_lay.unique_pos_off);
    int32_t*  remapped_topk = reinterpret_cast<int32_t*>(base + out_lay.remapped_topk_off);
    int32_t*  d_union_count = reinterpret_cast<int32_t*>(base + out_lay.union_count_off);
    uint8_t*  compact_kv    = base + out_lay.compact_kv_off;

    const int N = out_lay.N;
    const int P = out_lay.P;

    dsa_eu_pack_pairs_kernel<<<P, 256, 0, stream>>>(
        d_topk_idx, d_topk_counts, host_past_len, d_past_len, M, topk_cap,
        keys_a, vals_a, d_early_stop);

    uint32_t* k_in = keys_a;
    uint32_t* v_in = vals_a;
    uint32_t* k_out = keys_b;
    uint32_t* v_out = vals_b;
    for (int pass = 0; pass < out_lay.radix_passes; ++pass) {
        const int shift = pass * kExactUnionRadixBits;
        dsa_eu_radix_hist_kernel<<<P, 256, 0, stream>>>(
            k_in, N, P, shift, block_hist, d_early_stop);
        dsa_eu_radix_scan_kernel<<<1, 256, 0, stream>>>(
            block_hist, P, d_early_stop);
        dsa_eu_radix_scatter_kernel<<<P, 256, 0, stream>>>(
            k_in, v_in, block_hist, N, P, shift, k_out, v_out, d_early_stop);
        std::swap(k_in, k_out);
        std::swap(v_in, v_out);
    }

    dsa_eu_flags_and_block_sum_kernel<<<P, 256, 0, stream>>>(
        k_in, flags, scan_incl, block_sums, N, d_early_stop);
    dsa_eu_block_prefix_kernel<<<1, 256, 0, stream>>>(
        block_sums, d_union_count, P, d_early_stop);
    dsa_eu_finalize_kernel<<<P, 256, 0, stream>>>(
        k_in, v_in, flags, scan_incl, block_sums, unique_pos, remapped_topk, N, d_early_stop);

    out_unique_pos = unique_pos;
    out_remapped_topk = remapped_topk;
    out_d_union_count = d_union_count;
    out_compact_kv = compact_kv;
    return true;
}

// ============================================================================
// Block-3B: Opt-in Trunk-Seeded MTP Candidate Union Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void dsa_mtp_seed_build_from_union_kernel(
    const int32_t* __restrict__ d_unique_pos,
    const int32_t* __restrict__ d_union_count,
    int host_past_len,
    const int32_t* __restrict__ d_past_len,
    int M,
    int max_seed_cap,
    int32_t* __restrict__ d_seed_idx,
    int32_t* __restrict__ d_seed_cnt,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    __shared__ int s_split;
    __shared__ int s_win_lo;
    __shared__ int s_copy_win;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const int eff_past = d_past_len ? *d_past_len : host_past_len;
        const int raw_ucnt = d_union_count ? *d_union_count : 0;
        const int ucnt = min(max(raw_ucnt, 0), kExactUnionMaxN);
        const int win_base_hi = max(0, eff_past + M);
        const int win_hi = max(0, eff_past + M + kMtpSeedFutureSlack);
        const int win_lo = max(0, win_base_hi - kMtpSeedWindowTokens);
        const int win_len = win_hi - win_lo;

        int lo = 0, hi = ucnt;
        while (lo < hi) {
            const int mid = lo + ((hi - lo) >> 1);
            if (d_unique_pos[mid] < win_lo) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const int split = min(lo, max_seed_cap);
        const int copy_win = min(win_len, max_seed_cap - split);
        s_split = split;
        s_win_lo = win_lo;
        s_copy_win = copy_win;
        *d_seed_cnt = split + copy_win;
    }
    __syncthreads();

    const int split = s_split;
    const int win_lo = s_win_lo;
    const int copy_win = s_copy_win;
    for (int i = tid; i < split; i += 256) {
        d_seed_idx[i] = d_unique_pos[i];
    }
    for (int w = tid; w < copy_win; w += 256) {
        d_seed_idx[split + w] = win_lo + w;
    }
}

template <bool IDX_INT4>
__global__ __launch_bounds__(256)
void dsa_mtp_cand_score_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    const int32_t* __restrict__ d_cand_idx,
    const int32_t* __restrict__ d_cand_cnt,
    int max_cand_cap,
    float* __restrict__ scores,
    int host_past_len,
    const int32_t* __restrict__ d_past_len,
    int idx_h,
    int idx_d,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_fp8_lut[IDX_INT4 ? 1 : 256];
    if constexpr (!IDX_INT4) {
        s_fp8_lut[tid] = nemochonk_fp8_e4m3fn_to_f32(static_cast<uint8_t>(tid));
        __syncthreads();
    }

    const int eff_past = d_past_len ? *d_past_len : host_past_len;
    const int seq_len = eff_past + 1;
    const int n_cand = min(max(*d_cand_cnt, 0), max_cand_cap);
    if (n_cand <= 0) return;

    const size_t row_bytes = IDX_INT4 ? dsa_idx_k_row_bytes_i4(idx_d) : dsa_idx_k_row_bytes(idx_d);
    const int step = static_cast<int>(gridDim.x) * 8;
    const float neg_inf = bitcast_u32_f32(0xFF800000u);

    if constexpr (IDX_INT4) {
        if (idx_d == 128 && idx_h == 4) {
            const int d0 = lane * 4;
            const int g_off = 64 + (lane >> 3) * 2;
            const float4 q0 = *reinterpret_cast<const float4*>(iq + 0 * 128 + d0);
            const float4 q1 = *reinterpret_cast<const float4*>(iq + 1 * 128 + d0);
            const float4 q2 = *reinterpret_cast<const float4*>(iq + 2 * 128 + d0);
            const float4 q3 = *reinterpret_cast<const float4*>(iq + 3 * 128 + d0);
            const float w0 = iw_scaled[0], w1 = iw_scaled[1], w2 = iw_scaled[2], w3 = iw_scaled[3];

            for (int c = static_cast<int>(blockIdx.x) * 8 + warp; c < n_cand; c += step) {
                const int32_t j = d_cand_idx[c];
                if (j < 0 || j >= seq_len) {
                    if (lane == 0) scores[c] = neg_inf;
                    continue;
                }
                const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
                uint16_t packed = 0u, h_sc = 0u;
                dev_memcpy(&packed, k_row + lane * 2, sizeof(uint16_t));
                dev_memcpy(&h_sc, k_row + g_off, sizeof(uint16_t));
                const float g_sc = nc_fp16_bits_to_f32(h_sc);
                // EXACT i4 zero-point offset: -7.5f (NOT -8.0f)!
                const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
                const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
                const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
                const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;

                float d_0 = warp_reduce_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
                float d_1 = warp_reduce_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
                float d_2 = warp_reduce_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
                float d_3 = warp_reduce_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
                if (lane == 0) {
                    scores[c] = fmaf(w0, fmaxf(0.0f, d_0),
                                fmaf(w1, fmaxf(0.0f, d_1),
                                fmaf(w2, fmaxf(0.0f, d_2),
                                     w3 * fmaxf(0.0f, d_3))));
                }
            }
            return;
        }
    } else {
        if (idx_d == 128 && idx_h == 4) {
            const int d0 = lane * 4;
            const float4 q0 = *reinterpret_cast<const float4*>(iq + 0 * 128 + d0);
            const float4 q1 = *reinterpret_cast<const float4*>(iq + 1 * 128 + d0);
            const float4 q2 = *reinterpret_cast<const float4*>(iq + 2 * 128 + d0);
            const float4 q3 = *reinterpret_cast<const float4*>(iq + 3 * 128 + d0);
            const float w0 = iw_scaled[0], w1 = iw_scaled[1], w2 = iw_scaled[2], w3 = iw_scaled[3];

            for (int c = static_cast<int>(blockIdx.x) * 8 + warp; c < n_cand; c += step) {
                const int32_t j = d_cand_idx[c];
                if (j < 0 || j >= seq_len) {
                    if (lane == 0) scores[c] = neg_inf;
                    continue;
                }
                const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
                uint32_t packed = 0u;
                float k_scale = 0.0f;
                dev_memcpy(&packed, k_row + d0, sizeof(uint32_t));
                dev_memcpy(&k_scale, k_row + 128, sizeof(float));
                const float k0 = s_fp8_lut[ packed        & 0xFFu];
                const float k1 = s_fp8_lut[(packed >>  8) & 0xFFu];
                const float k2 = s_fp8_lut[(packed >> 16) & 0xFFu];
                const float k3 = s_fp8_lut[(packed >> 24) & 0xFFu];

                float d_0 = warp_reduce_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
                float d_1 = warp_reduce_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
                float d_2 = warp_reduce_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
                float d_3 = warp_reduce_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
                if (lane == 0) {
                    scores[c] = fmaf(w0, fmaxf(0.0f, d_0 * k_scale),
                                fmaf(w1, fmaxf(0.0f, d_1 * k_scale),
                                fmaf(w2, fmaxf(0.0f, d_2 * k_scale),
                                     w3 * fmaxf(0.0f, d_3 * k_scale))));
                }
            }
            return;
        }
    }

    // General (idx_h, idx_d) fallback
    for (int c = static_cast<int>(blockIdx.x) * 8 + warp; c < n_cand; c += step) {
        const int32_t j = d_cand_idx[c];
        if (j < 0 || j >= seq_len) {
            if (lane == 0) scores[c] = neg_inf;
            continue;
        }
        const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
        float total = 0.0f;
        if constexpr (IDX_INT4) {
            const int d0 = lane * 4;
            const int g_off = 64 + (lane >> 3) * 2;
            uint16_t packed = 0u, h_sc = 0u;
            dev_memcpy(&packed, k_row + lane * 2, sizeof(uint16_t));
            dev_memcpy(&h_sc, k_row + g_off, sizeof(uint16_t));
            const float g_sc = nc_fp16_bits_to_f32(h_sc);
            const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
            const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
            const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
            const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;
            for (int h = 0; h < idx_h; ++h) {
                const float4 qh = *reinterpret_cast<const float4*>(iq + static_cast<size_t>(h) * 128 + d0);
                float dot = warp_reduce_sum(fmaf(qh.x, k0, fmaf(qh.y, k1, fmaf(qh.z, k2, qh.w * k3))));
                if (lane == 0) total = fmaf(iw_scaled[h], fmaxf(0.0f, dot), total);
            }
        } else {
            float k_scale = 0.0f;
            dev_memcpy(&k_scale, k_row + idx_d, sizeof(float));
            for (int h = 0; h < idx_h; ++h) {
                const float* q_h = iq + static_cast<size_t>(h) * static_cast<size_t>(idx_d);
                float dot = 0.0f;
                for (int d = lane; d < idx_d; d += 32) {
                    dot = fmaf(q_h[d], s_fp8_lut[k_row[d]], dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) total = fmaf(iw_scaled[h], fmaxf(0.0f, dot * k_scale), total);
            }
        }
        if (lane == 0) scores[c] = total;
    }
}

// Exact Top-K selection over candidate scores (11+7+7+7 MSB radix narrowing + zero-atomic tile-scan emit).
// Assumes d_cand_idx is strictly ascending (guaranteed by dsa_mtp_seed_build_from_union_kernel).
__global__ __launch_bounds__(256)
void dsa_mtp_cand_exact_topk_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ d_cand_idx,
    const int32_t* __restrict__ d_cand_cnt,
    int max_cand_cap,
    int32_t* __restrict__ d_topk_idx,
    int32_t* __restrict__ d_topk_counts,
    int host_past_len,
    const int32_t* __restrict__ d_past_len,
    int topk,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int tid = static_cast<int>(threadIdx.x);
    const int eff_past = d_past_len ? *d_past_len : host_past_len;
    const int seq_len = eff_past + 1;
    const int n_cand = min(max(*d_cand_cnt, 0), max_cand_cap);

    if (topk <= 0 || seq_len <= 0) {
        if (tid == 0) d_topk_counts[0] = 0;
        return;
    }
    // Defensive fallback if seed is empty (e.g. cold before first trunk seed write): emit recent window.
    if (n_cand == 0) {
        const int cnt = min(seq_len, topk);
        for (int i = tid; i < cnt; i += 256) {
            d_topk_idx[i] = seq_len - cnt + i;
        }
        if (tid == 0) d_topk_counts[0] = cnt;
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_scan[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_acc;
    __shared__ int s_valid_cnt;

    // Count valid candidates (causal bound j >= 0 && j < seq_len)
    int local_valid = 0;
    for (int c = tid; c < n_cand; c += 256) {
        const int32_t j = d_cand_idx[c];
        if (j >= 0 && j < seq_len) ++local_valid;
    }
    s_scan[tid] = static_cast<uint32_t>(local_valid);
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
        __syncthreads();
        s_scan[tid] += add;
        __syncthreads();
    }
    if (tid == 255) {
        s_valid_cnt = static_cast<int>(s_scan[255]);
    }
    __syncthreads();

    const int valid_cnt = s_valid_cnt;
    if (valid_cnt <= topk) {
        int out_cnt = 0;
        for (int base = 0; base < n_cand; base += 256) {
            const int c = base + tid;
            const bool keep = (c < n_cand && d_cand_idx[c] >= 0 && d_cand_idx[c] < seq_len);
            s_scan[tid] = keep ? 1u : 0u;
            __syncthreads();
            for (int off = 1; off < 256; off <<= 1) {
                const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
                __syncthreads();
                s_scan[tid] += add;
                __syncthreads();
            }
            const uint32_t rank = (tid > 0) ? s_scan[tid - 1] : 0u;
            const int tile_tot = static_cast<int>(s_scan[255]);
            if (keep) {
                d_topk_idx[out_cnt + static_cast<int>(rank)] = d_cand_idx[c];
            }
            out_cnt += tile_tot;
            __syncthreads();
        }
        if (tid == 0) d_topk_counts[0] = valid_cnt;
        return;
    }

    // Pass 0: 11-bit MSB histogram (2048 bins)
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();
    for (int c = tid; c < n_cand; c += 256) {
        const int32_t j = d_cand_idx[c];
        if (j >= 0 && j < seq_len) {
            const uint32_t bin = f32_to_sortable_u32(scores[c]) >> 21;
            atomicAdd(&s_hist[bin], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int cut = 0;
        for (int b = 2047; b >= 0; --b) {
            if (acc + static_cast<int>(s_hist[b]) >= topk) {
                cut = b;
                break;
            }
            acc += static_cast<int>(s_hist[b]);
        }
        s_prefix = static_cast<uint32_t>(cut) << 21;
        s_mask = 0xFFE00000u;
        s_acc = acc;
    }
    __syncthreads();

    // Passes 1..3: 7-bit narrowing down to exact 32-bit sortable cut_key
#pragma unroll
    for (int shift = 14; shift >= 0; shift -= 7) {
        if (tid < 128) s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t mask = s_mask;
        for (int c = tid; c < n_cand; c += 256) {
            const int32_t j = d_cand_idx[c];
            if (j >= 0 && j < seq_len) {
                const uint32_t key = f32_to_sortable_u32(scores[c]);
                if ((key & mask) == pref) {
                    const uint32_t b = (key >> shift) & 0x7Fu;
                    atomicAdd(&s_hist[b], 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = s_acc;
            int cut = 0;
            for (int b = 127; b >= 0; --b) {
                if (acc + static_cast<int>(s_hist[b]) >= topk) {
                    cut = b;
                    break;
                }
                acc += static_cast<int>(s_hist[b]);
            }
            s_prefix = pref | (static_cast<uint32_t>(cut) << shift);
            s_mask = mask | (0x7Fu << shift);
            s_acc = acc;
        }
        __syncthreads();
    }

    const uint32_t cut_key = s_prefix;

    // Emit Pass 1: strictly greater than cut_key (guaranteed count == s_acc < topk)
    int out_cnt = 0;
    for (int base = 0; base < n_cand; base += 256) {
        const int c = base + tid;
        bool keep = false;
        if (c < n_cand) {
            const int32_t j = d_cand_idx[c];
            if (j >= 0 && j < seq_len) {
                keep = (f32_to_sortable_u32(scores[c]) > cut_key);
            }
        }
        s_scan[tid] = keep ? 1u : 0u;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        const uint32_t rank = (tid > 0) ? s_scan[tid - 1] : 0u;
        const int tile_tot = static_cast<int>(s_scan[255]);
        if (keep && out_cnt + static_cast<int>(rank) < topk) {
            d_topk_idx[out_cnt + static_cast<int>(rank)] = d_cand_idx[c];
        }
        out_cnt += tile_tot;
        __syncthreads();
    }

    // Emit Pass 2: equal to cut_key in ascending c order (exact ascending token-ID tie-break!)
    for (int base = 0; base < n_cand && out_cnt < topk; base += 256) {
        const int c = base + tid;
        bool keep = false;
        if (c < n_cand) {
            const int32_t j = d_cand_idx[c];
            if (j >= 0 && j < seq_len) {
                keep = (f32_to_sortable_u32(scores[c]) == cut_key);
            }
        }
        s_scan[tid] = keep ? 1u : 0u;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        const uint32_t rank = (tid > 0) ? s_scan[tid - 1] : 0u;
        const int tile_tot = static_cast<int>(s_scan[255]);
        if (keep && out_cnt + static_cast<int>(rank) < topk) {
            d_topk_idx[out_cnt + static_cast<int>(rank)] = d_cand_idx[c];
        }
        out_cnt += tile_tot;
        __syncthreads();
    }

    if (tid == 0) d_topk_counts[0] = topk;
}

} // namespace

bool launch_dsa_exact_union_host_kv_dpos(
    const uint8_t* kv_cache_host_dev,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int max_seq_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    void* staging_buf,
    size_t staging_bytes,
    const uint8_t*& out_staged_kv,
    const int32_t*& out_remapped_topk,
    cudaStream_t stream,
    const int32_t** out_unique_pos,
    const int32_t** out_d_union_count,
    const int32_t* d_early_stop)
{
    out_staged_kv = kv_cache_host_dev;
    out_remapped_topk = d_topk_idx;
    if (out_unique_pos) *out_unique_pos = nullptr;
    if (out_d_union_count) *out_d_union_count = nullptr;
    if (!kv_cache_host_dev || !d_past_len || M < kExactUnionMinM || M > kExactUnionMaxM) {
        return false;
    }

    ExactUnionLayout lay{};
    int32_t* unique_pos = nullptr;
    int32_t* remapped_topk = nullptr;
    int32_t* d_union_count = nullptr;
    uint8_t* compact_kv = nullptr;
    if (!launch_dsa_exact_union_sort_dedup_impl(
            d_topk_idx, d_topk_counts, 0, d_past_len, max_seq_len, M, topk_cap, row_bytes,
            staging_buf, staging_bytes, /*require_compact_kv=*/true,
            lay, unique_pos, remapped_topk, d_union_count, compact_kv,
            stream, d_early_stop)) {
        return false;
    }

    const int gather_blocks = exact_union_gather_grid_blocks(lay.N);
    dsa_eu_gather_rows_dcount_kernel<<<gather_blocks, 32, 0, stream>>>(
        kv_cache_host_dev, unique_pos, d_union_count, compact_kv, row_bytes, d_early_stop);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    out_staged_kv = compact_kv;
    out_remapped_topk = remapped_topk;
    if (out_unique_pos) *out_unique_pos = unique_pos;
    if (out_d_union_count) *out_d_union_count = d_union_count;
    return true;
}

bool launch_dsa_exact_union_host_kv(
    const uint8_t* kv_cache_host_dev,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    int past_len,
    int max_seq_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    void* staging_buf,
    size_t staging_bytes,
    const uint8_t*& out_staged_kv,
    const int32_t*& out_remapped_topk,
    cudaStream_t stream,
    const int32_t** out_unique_pos,
    const int32_t** out_d_union_count)
{
    out_staged_kv = kv_cache_host_dev;
    out_remapped_topk = d_topk_idx;
    if (out_unique_pos) *out_unique_pos = nullptr;
    if (out_d_union_count) *out_d_union_count = nullptr;
    if (!kv_cache_host_dev || past_len < topk_cap || M < kExactUnionMinM || M > kExactUnionMaxM) {
        return false;
    }

    ExactUnionLayout lay{};
    int32_t* unique_pos = nullptr;
    int32_t* remapped_topk = nullptr;
    int32_t* d_union_count = nullptr;
    uint8_t* compact_kv = nullptr;
    if (!launch_dsa_exact_union_sort_dedup_impl(
            d_topk_idx, d_topk_counts, past_len, nullptr, max_seq_len, M, topk_cap, row_bytes,
            staging_buf, staging_bytes, /*require_compact_kv=*/true,
            lay, unique_pos, remapped_topk, d_union_count, compact_kv,
            stream, nullptr)) {
        return false;
    }

    const int gather_blocks = exact_union_gather_grid_blocks(lay.N);
    dsa_eu_gather_rows_dcount_kernel<<<gather_blocks, 32, 0, stream>>>(
        kv_cache_host_dev, unique_pos, d_union_count, compact_kv, row_bytes, nullptr);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    out_staged_kv = compact_kv;
    out_remapped_topk = remapped_topk;
    if (out_unique_pos) *out_unique_pos = unique_pos;
    if (out_d_union_count) *out_d_union_count = d_union_count;
    return true;
}

void launch_dsa_mtp_seed_build_from_union_dpos(
    const int32_t* d_unique_pos,
    const int32_t* d_union_count,
    const int32_t* d_past_len,
    int M,
    int max_seed_cap,
    int32_t* d_seed_idx,
    int32_t* d_seed_cnt,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (!d_unique_pos || !d_union_count || !d_past_len || !d_seed_idx || !d_seed_cnt || max_seed_cap <= 0) {
        return;
    }
    dsa_mtp_seed_build_from_union_kernel<<<1, 256, 0, stream>>>(
        d_unique_pos, d_union_count, 0, d_past_len, M, max_seed_cap, d_seed_idx, d_seed_cnt, d_early_stop);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_dsa_mtp_seed_build_from_union(
    const int32_t* d_unique_pos,
    const int32_t* d_union_count,
    int past_len,
    int M,
    int max_seed_cap,
    int32_t* d_seed_idx,
    int32_t* d_seed_cnt,
    cudaStream_t stream)
{
    if (!d_unique_pos || !d_union_count || !d_seed_idx || !d_seed_cnt || max_seed_cap <= 0) {
        return;
    }
    dsa_mtp_seed_build_from_union_kernel<<<1, 256, 0, stream>>>(
        d_unique_pos, d_union_count, past_len, nullptr, M, max_seed_cap, d_seed_idx, d_seed_cnt, nullptr);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

bool launch_dsa_mtp_seed_build_from_topk_dpos(
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int max_seq_len,
    int M,
    int topk_cap,
    void* staging_buf,
    size_t staging_bytes,
    int max_seed_cap,
    int32_t* d_seed_idx,
    int32_t* d_seed_cnt,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (!d_past_len || !d_seed_idx || !d_seed_cnt || max_seed_cap <= 0) {
        return false;
    }
    ExactUnionLayout lay{};
    int32_t* unique_pos = nullptr;
    int32_t* remapped_topk = nullptr;
    int32_t* d_union_count = nullptr;
    uint8_t* compact_kv = nullptr;
    if (!launch_dsa_exact_union_sort_dedup_impl(
            d_topk_idx, d_topk_counts, 0, d_past_len, max_seq_len, M, topk_cap, 0,
            staging_buf, staging_bytes, /*require_compact_kv=*/false,
            lay, unique_pos, remapped_topk, d_union_count, compact_kv,
            stream, d_early_stop)) {
        return false;
    }
    dsa_mtp_seed_build_from_union_kernel<<<1, 256, 0, stream>>>(
        unique_pos, d_union_count, 0, d_past_len, M, max_seed_cap, d_seed_idx, d_seed_cnt, d_early_stop);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_dsa_mtp_seed_build_from_topk(
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    int past_len,
    int max_seq_len,
    int M,
    int topk_cap,
    void* staging_buf,
    size_t staging_bytes,
    int max_seed_cap,
    int32_t* d_seed_idx,
    int32_t* d_seed_cnt,
    cudaStream_t stream)
{
    if (!d_seed_idx || !d_seed_cnt || max_seed_cap <= 0) {
        return false;
    }
    ExactUnionLayout lay{};
    int32_t* unique_pos = nullptr;
    int32_t* remapped_topk = nullptr;
    int32_t* d_union_count = nullptr;
    uint8_t* compact_kv = nullptr;
    if (!launch_dsa_exact_union_sort_dedup_impl(
            d_topk_idx, d_topk_counts, past_len, nullptr, max_seq_len, M, topk_cap, 0,
            staging_buf, staging_bytes, /*require_compact_kv=*/false,
            lay, unique_pos, remapped_topk, d_union_count, compact_kv,
            stream, nullptr)) {
        return false;
    }
    dsa_mtp_seed_build_from_union_kernel<<<1, 256, 0, stream>>>(
        unique_pos, d_union_count, past_len, nullptr, M, max_seed_cap, d_seed_idx, d_seed_cnt, nullptr);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

void launch_dsa_idx_score_topk_candidates_dpos(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    const int32_t* d_cand_idx,
    const int32_t* d_cand_cnt,
    int max_cand_cap,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4,
    const int32_t* d_early_stop)
{
    if (!iq || !iw_scaled || !idx_k_cache_bytes || !d_cand_idx || !d_cand_cnt ||
        !d_scores_scratch || !d_topk_idx || !d_topk_counts || !d_past_len ||
        max_cand_cap <= 0 || idx_h <= 0 || idx_d <= 0) {
        return;
    }
    const size_t max_score_floats = scores_buf_bytes / sizeof(float);
    const int eff_cap = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_cand_cap), max_score_floats));
    if (eff_cap <= 0) return;

    const int grid_blocks = std::min(256, std::max(1, (eff_cap + 7) / 8));
    if (idx_int4) {
        dsa_mtp_cand_score_kernel<true><<<grid_blocks, 256, 0, stream>>>(
            iq, iw_scaled, idx_k_cache_bytes, d_cand_idx, d_cand_cnt, eff_cap,
            d_scores_scratch, 0, d_past_len, idx_h, idx_d, d_early_stop);
    } else {
        dsa_mtp_cand_score_kernel<false><<<grid_blocks, 256, 0, stream>>>(
            iq, iw_scaled, idx_k_cache_bytes, d_cand_idx, d_cand_cnt, eff_cap,
            d_scores_scratch, 0, d_past_len, idx_h, idx_d, d_early_stop);
    }
    dsa_mtp_cand_exact_topk_kernel<<<1, 256, 0, stream>>>(
        d_scores_scratch, d_cand_idx, d_cand_cnt, eff_cap,
        d_topk_idx, d_topk_counts, 0, d_past_len, topk, d_early_stop);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_dsa_idx_score_topk_candidates(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    const int32_t* d_cand_idx,
    const int32_t* d_cand_cnt,
    int max_cand_cap,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len,
    int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4)
{
    if (!iq || !iw_scaled || !idx_k_cache_bytes || !d_cand_idx || !d_cand_cnt ||
        !d_scores_scratch || !d_topk_idx || !d_topk_counts ||
        max_cand_cap <= 0 || idx_h <= 0 || idx_d <= 0) {
        return;
    }
    const size_t max_score_floats = scores_buf_bytes / sizeof(float);
    const int eff_cap = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_cand_cap), max_score_floats));
    if (eff_cap <= 0) return;

    const int grid_blocks = std::min(256, std::max(1, (eff_cap + 7) / 8));
    if (idx_int4) {
        dsa_mtp_cand_score_kernel<true><<<grid_blocks, 256, 0, stream>>>(
            iq, iw_scaled, idx_k_cache_bytes, d_cand_idx, d_cand_cnt, eff_cap,
            d_scores_scratch, past_len, nullptr, idx_h, idx_d, nullptr);
    } else {
        dsa_mtp_cand_score_kernel<false><<<grid_blocks, 256, 0, stream>>>(
            iq, iw_scaled, idx_k_cache_bytes, d_cand_idx, d_cand_cnt, eff_cap,
            d_scores_scratch, past_len, nullptr, idx_h, idx_d, nullptr);
    }
    dsa_mtp_cand_exact_topk_kernel<<<1, 256, 0, stream>>>(
        d_scores_scratch, d_cand_idx, d_cand_cnt, eff_cap,
        d_topk_idx, d_topk_counts, past_len, nullptr, topk, nullptr);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void warmup_dsa_fast_scratch(cudaStream_t stream) {
    (void)get_dsa_fast_scratch(stream);
}

void launch_dsa_kv_quant_store_fp8_dpos(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    const int32_t* d_past_len, int max_seq, int D,
    cudaStream_t stream,
    int M,
    const int32_t* d_early_stop,
    const int32_t* d_write_pos)
{
    if (M <= 0 || D <= 0) return;
    dsa_kv_quant_store_fp8_kernel<<<M, 256, 0, stream>>>(
        k_in, v_in, kv_cache_bytes, 0, M, max_seq, D, d_past_len, d_early_stop, d_write_pos);
}

void launch_dsa_kv_quant_store_k4v2_dpos(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    const int32_t* d_past_len, int max_seq, int D,
    cudaStream_t stream,
    int M,
    const int32_t* d_early_stop,
    bool eden_unbiased,
    uint32_t layer_idx,
    const int32_t* d_write_pos)
{
    if (M <= 0 || D <= 0) return;
    if (D == 256) {
        if (eden_unbiased) {
            dsa_kv_quant_store_k4v2_eden_d256_kernel<<<M, 32, 0, stream>>>(
                k_in, v_in, kv_cache_bytes, 0, M, max_seq, layer_idx, d_past_len, d_early_stop, d_write_pos);
        } else {
            dsa_kv_quant_store_k4v2_d256_kernel<<<M, 32, 0, stream>>>(
                k_in, v_in, kv_cache_bytes, 0, M, max_seq, d_past_len, d_early_stop, d_write_pos);
        }
    } else {
        dsa_kv_quant_store_k4v2_general_kernel<<<M, 256, 0, stream>>>(
            k_in, v_in, kv_cache_bytes, 0, M, max_seq, D, d_past_len, d_early_stop, d_write_pos);
    }
}

void launch_dsa_idx_k_quant_store_fp8_dpos(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    const int32_t* d_past_len, int max_seq, int idx_d,
    cudaStream_t stream,
    int M,
    const int32_t* d_early_stop,
    const int32_t* d_write_pos)
{
    if (M <= 0 || idx_d <= 0) return;
    dsa_idx_k_quant_store_fp8_kernel<<<M, 256, 0, stream>>>(
        ik_in, k_norm_w, k_norm_b, norm_eps, idx_k_cache_bytes, 0, M, max_seq, idx_d, d_past_len, d_early_stop, d_write_pos);
}

void launch_dsa_idx_k_quant_store_i4_dpos(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    const int32_t* d_past_len, int max_seq, int idx_d,
    cudaStream_t stream,
    int M,
    const int32_t* d_early_stop,
    const int32_t* d_write_pos)
{
    if (M <= 0 || idx_d != 128) return;
    const unsigned int blocks = static_cast<unsigned int>((M + 7) / 8);
    dsa_idx_k_quant_store_i4_d128_kernel<<<blocks, 256, 0, stream>>>(
        ik_in, k_norm_w, k_norm_b, norm_eps, idx_k_cache_bytes, 0, M, max_seq, d_past_len, d_early_stop, d_write_pos);
}

void launch_dsa_append_batch_suffix_topk(
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_prefix_lens,
    const int32_t* d_suffix_lens,
    int B, int topk_cap, int max_suffix_append,
    cudaStream_t stream)
{
    if (!d_topk_idx || !d_topk_counts || !d_prefix_lens || !d_suffix_lens || B <= 0 || topk_cap <= 0) {
        return;
    }
    dsa_append_batch_suffix_topk_kernel<<<B, 256, 0, stream>>>(
        d_topk_idx, d_topk_counts, d_prefix_lens, d_suffix_lens, B, topk_cap, max_suffix_append);
}

void launch_dsa_idx_score_topk_dpos(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    bool sparse_mode, bool use_hist11, int max_seq_cap,
    int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    int M,
    bool idx_int4,
    const int32_t* d_early_stop,
    const int32_t* d_row_lens,
    bool uniform_prefix_len)
{
    if (M <= 0) return;
    if (!sparse_mode && d_row_lens == nullptr) {
        const int blocks = (M + 255) / 256;
        dsa_idx_dense_counts_kernel<<<blocks, 256, 0, stream>>>(
            d_topk_counts, 0, M, d_past_len, d_early_stop, uniform_prefix_len);
        return;
    }

    const size_t score_stride = static_cast<size_t>(std::max(1, max_seq_cap));
    const int mt_tiles = std::max(1, std::min((max_seq_cap + 7) / 8, 256));
    const dim3 mt_grid(mt_tiles, 1);

    if (idx_int4 && idx_d == 128) {
        if (idx_h == 4 && (M <= 8 || M == 12)) {
            switch (M) {
                case 1:
                    dsa_idx_score_h4_d128_mt_i4_kernel<1><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                    break;
                case 2:
                    dsa_idx_score_h4_d128_mt_i4_kernel<2><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                    break;
                case 3:
                    dsa_idx_score_h4_d128_mt_i4_kernel<3><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                    break;
                case 4:
                    dsa_idx_score_h4_d128_mt_i4_kernel<4><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                    break;
                case 5:
                    dsa_idx_score_h4_d128_mt_i4_kernel<5><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                    break;
                case 6:
                    dsa_idx_score_h4_d128_mt_i4_kernel<6><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                    break;
                case 7:
                    dsa_idx_score_h4_d128_mt_i4_kernel<7><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                    break;
                case 12:
                    dsa_idx_score_h4_d128_mt_i4_kernel<12><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                    break;
                default:
                    dsa_idx_score_h4_d128_mt_i4_kernel<8><<<mt_grid, 256, 0, stream>>>(
                        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                    break;
            }
        } else {
            const dim3 score_grid(std::min(256, (M > 1) ? 32 : 256), M);
            dsa_idx_score_d128_i4_kernel<<<score_grid, 256, 0, stream>>>(
                iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch,
                0, M, idx_h, topk, score_stride, d_past_len, d_early_stop, 0, -1, uniform_prefix_len);
        }
    } else if (idx_d == 128 && idx_h == 4 && M <= 8) {
        switch (M) {
            case 1:
                dsa_idx_score_h4_d128_mt_kernel<1><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                break;
            case 2:
                dsa_idx_score_h4_d128_mt_kernel<2><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                break;
            case 3:
                dsa_idx_score_h4_d128_mt_kernel<3><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                break;
            case 4:
                dsa_idx_score_h4_d128_mt_kernel<4><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                break;
            case 5:
                dsa_idx_score_h4_d128_mt_kernel<5><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                break;
            case 6:
                dsa_idx_score_h4_d128_mt_kernel<6><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                break;
            case 7:
                dsa_idx_score_h4_d128_mt_kernel<7><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                break;
            default:
                dsa_idx_score_h4_d128_mt_kernel<8><<<mt_grid, 256, 0, stream>>>(
                    iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, 0, M, topk, score_stride, d_past_len, d_early_stop, uniform_prefix_len);
                break;
        }
    } else if (idx_d == 128 && idx_h <= 8) {
        const dim3 score_grid(std::min(256, (M > 1) ? 32 : 256), M);
        dsa_idx_score_d128_kernel<<<score_grid, 256, 0, stream>>>(
            iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch,
            0, M, idx_h, topk, score_stride, d_past_len, d_early_stop, 0, -1, uniform_prefix_len);
    } else {
        const dim3 score_grid(std::min(256, (M > 1) ? 32 : 256), M);
        dsa_idx_score_general_kernel<<<score_grid, 256, 0, stream>>>(
            iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch,
            0, M, idx_h, idx_d, topk, score_stride, d_past_len, d_early_stop, 0, -1, uniform_prefix_len);
    }

    DsaFastScratch* fast_sc = (use_hist11 && M <= DSA_FAST_MAX_M) ? get_dsa_fast_scratch(stream) : nullptr;
    if (fast_sc != nullptr) {
        constexpr int num_b = 32;
        dsa_idx_topk_hist11_t_kernel<float><<<dim3(num_b, M), 256, 0, stream>>>(
            d_scores_scratch, fast_sc->idx_hist, 0, M, topk, score_stride, d_past_len, d_early_stop, 0, -1, d_row_lens, uniform_prefix_len);
        dsa_idx_topk_find_cut11_kernel<<<M, 256, 0, stream>>>(
            fast_sc->idx_hist, fast_sc->idx_meta, d_topk_counts, 0, M, topk, d_past_len, d_early_stop, 0, -1, d_row_lens, uniform_prefix_len);
        dsa_idx_topk_partition11_t_kernel<float><<<dim3(num_b, M), 256, 0, stream>>>(
            d_scores_scratch, fast_sc->idx_meta, d_topk_idx,
            fast_sc->cand_keys, fast_sc->cand_idx, 0, M, topk, score_stride, d_past_len, d_early_stop, 0, -1, d_row_lens, uniform_prefix_len);
        dsa_idx_topk_finish_cut_t_kernel<float><<<M, 256, 0, stream>>>(
            d_scores_scratch, fast_sc->idx_meta, fast_sc->cand_keys, fast_sc->cand_idx,
            d_topk_idx, d_topk_counts, 0, M, topk, score_stride, d_past_len, d_early_stop, 0, -1, d_row_lens, uniform_prefix_len);
    } else {
        dsa_idx_exact_radix_topk_kernel<<<M, 256, 0, stream>>>(
            d_scores_scratch, d_topk_idx, d_topk_counts, 0, M, topk, score_stride, d_past_len, d_early_stop, d_row_lens, uniform_prefix_len);
    }
}

namespace {

void launch_dsa_idx_stream_decode_impl(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int host_past_len,
    const int32_t* d_past_len,
    int M, int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4,
    const int32_t* d_early_stop,
    int max_seq_cap,
    bool uniform_prefix_len = false)
{
    const int P = compute_stream_decode_partitions(
        scores_buf_bytes, M, topk, kStreamIndexMaxDecodeP,
        static_cast<size_t>(std::max(0, max_seq_cap)));
    if (P < 1) {
        throw std::runtime_error(
            "launch_dsa_idx_stream_decode_impl: scores_buf_bytes too small for StreamIndex decode partitions");
    }
    const size_t cta_pairs = (static_cast<size_t>(M) + 1ULL) * static_cast<size_t>(topk);
    uint32_t* all_k = reinterpret_cast<uint32_t*>(d_scores_scratch);
    int32_t*  all_j = reinterpret_cast<int32_t*>(all_k + static_cast<size_t>(P) * cta_pairs);
    const dim3 grid_p(static_cast<unsigned int>(P), 1u);

#if defined(__HIP_PLATFORM_AMD__)
    const bool stream_fast_m = (M <= 8) || (idx_int4 && M == 12);
#else
    const bool stream_fast_m = (M <= 8);
#endif
    if (idx_d == 128 && idx_h == 4 && stream_fast_m) {
#if defined(__HIP_PLATFORM_AMD__)
        // RDNA3 (64 KiB LDS/CU): P <= 64 on 96 CUs runs <= 1 CTA/CU, so raising BATCH_CAP
        // avoids occupancy loss and cuts >131K flush_row radix storms up to 6.33x (M=7: 96->608).
        if (idx_int4) {
            switch (M) {
                case 1: dsa_idx_stream_decode_i4_kernel<1, 4096><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 2: dsa_idx_stream_decode_i4_kernel<2, 2048><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 3: dsa_idx_stream_decode_i4_kernel<3, 1536><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 4: dsa_idx_stream_decode_i4_kernel<4, 1024><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 5: dsa_idx_stream_decode_i4_kernel<5, 1024><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 6: dsa_idx_stream_decode_i4_kernel<6,  768><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 7: dsa_idx_stream_decode_i4_kernel<7,  640><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 12: dsa_idx_stream_decode_i4_kernel<12, 320><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                default: dsa_idx_stream_decode_i4_kernel<8, 512><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
            }
        } else {
            switch (M) {
                case 1: dsa_idx_stream_decode_fp8_kernel<1, 4096><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 2: dsa_idx_stream_decode_fp8_kernel<2, 2048><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 3: dsa_idx_stream_decode_fp8_kernel<3, 1536><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 4: dsa_idx_stream_decode_fp8_kernel<4, 1024><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 5: dsa_idx_stream_decode_fp8_kernel<5, 1024><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 6: dsa_idx_stream_decode_fp8_kernel<6,  768><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 7: dsa_idx_stream_decode_fp8_kernel<7,  640><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                default: dsa_idx_stream_decode_fp8_kernel<8, 512><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
            }
        }
#else
        if (idx_int4) {
            switch (M) {
                case 1: dsa_idx_stream_decode_i4_kernel<1, 4096><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 2: dsa_idx_stream_decode_i4_kernel<2, 2048><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 3: dsa_idx_stream_decode_i4_kernel<3, 1024><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 4: dsa_idx_stream_decode_i4_kernel<4,  768><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 5: dsa_idx_stream_decode_i4_kernel<5,  512><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 6: dsa_idx_stream_decode_i4_kernel<6,  512><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 7: dsa_idx_stream_decode_i4_kernel<7,  384><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                default: dsa_idx_stream_decode_i4_kernel<8, 320><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
            }
        } else {
            switch (M) {
                case 1: dsa_idx_stream_decode_fp8_kernel<1, 4096><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 2: dsa_idx_stream_decode_fp8_kernel<2, 2048><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 3: dsa_idx_stream_decode_fp8_kernel<3, 1024><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 4: dsa_idx_stream_decode_fp8_kernel<4,  768><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 5: dsa_idx_stream_decode_fp8_kernel<5,  512><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 6: dsa_idx_stream_decode_fp8_kernel<6,  512><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                case 7: dsa_idx_stream_decode_fp8_kernel<7,  384><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
                default: dsa_idx_stream_decode_fp8_kernel<8, 320><<<grid_p, 256, 0, stream>>>(iq, iw_scaled, idx_k_cache_bytes, all_k, all_j, host_past_len, M, topk, d_past_len, d_early_stop, uniform_prefix_len); break;
            }
        }
#endif
    } else {
        dsa_idx_stream_decode_general_kernel<<<grid_p, 256, 0, stream>>>(
            iq, iw_scaled, idx_k_cache_bytes, all_k, all_j,
            host_past_len, M, idx_h, idx_d, topk, idx_int4, d_past_len, d_early_stop, uniform_prefix_len);
    }

    dsa_idx_stream_decode_merge_kernel<<<M, 256, 0, stream>>>(
        all_k, all_j, d_topk_idx, d_topk_counts,
        host_past_len, M, topk, P, d_past_len, d_early_stop, uniform_prefix_len);
}

// Helper: copies active running (key, idx, cnt) pairs from stream_run_*[0] back to key-outer group state.
__global__ __launch_bounds__(256)
void dsa_idx_stream_copy_run_kernel(
    const uint32_t* __restrict__ src_keys,
    const int32_t*  __restrict__ src_idx,
    const int32_t*  __restrict__ src_cnt,
    uint32_t* __restrict__ dst_keys,
    int32_t*  __restrict__ dst_idx,
    int32_t*  __restrict__ dst_cnt,
    int sm, int topk)
{
    const int m = blockIdx.x;
    if (m >= sm) return;
    const int tid = threadIdx.x;
    const int cnt = max(0, min(src_cnt[m], topk));
    const size_t off = static_cast<size_t>(m) * static_cast<size_t>(topk);
    for (int i = tid; i < cnt; i += 256) {
        dst_keys[off + i] = src_keys[off + i];
        dst_idx[off + i]  = src_idx[off + i];
    }
    if (tid == 0) dst_cnt[m] = cnt;
}

// Host-side pointer residency check (0% GPU: queries driver pointer map only).
inline bool is_ptr_host_memory(const void* ptr) noexcept {
    if (!ptr) return false;
#if defined(__HIP_PLATFORM_AMD__)
    hipPointerAttribute_t attr{};
    const hipError_t err = hipPointerGetAttributes(&attr, ptr);
    if (err != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    return attr.type == hipMemoryTypeHost;
#else
    cudaPointerAttributes attr{};
    const cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost;
#endif
}

template <typename ScoreT>
void launch_dsa_idx_score_topk_stream_impl(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    ScoreT* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4,
    bool already_flushed,
    const int32_t* d_row_lens = nullptr)
{
    constexpr bool kBf16Out = (sizeof(ScoreT) == 2);
    if (M <= 0) return;
    if (d_row_lens == nullptr && past_len + M <= topk) {
        const int blocks = (M + 255) / 256;
        dsa_idx_dense_counts_kernel<<<blocks, 256, 0, stream>>>(d_topk_counts, past_len, M);
        return;
    }

#if defined(__HIP_PLATFORM_AMD__)
    if (!already_flushed) {
        maybe_sync_dsa_idx_amd(stream, M, kBf16Out ? "launch_dsa_idx_score_topk_stream_bf16" : "launch_dsa_idx_score_topk_stream");
    }
#else
    (void)already_flushed;
#endif

    // Decode / small batch (M <= 8): 0 score writes via partition-merge StreamIndex decode!
    if (M <= 8 && d_row_lens == nullptr) {
        const int max_seq_live = past_len + M;
        if (compute_stream_decode_partitions(scores_buf_bytes, M, topk, kStreamIndexMaxDecodeP,
                                             static_cast<size_t>(std::max(0, max_seq_live))) >= 1) {
            launch_dsa_idx_stream_decode_impl(
                iq, iw_scaled, idx_k_cache_bytes,
                reinterpret_cast<float*>(d_scores_scratch), scores_buf_bytes,
                d_topk_idx, d_topk_counts,
                past_len, nullptr, M, idx_h, idx_d, topk, stream, idx_int4, nullptr, max_seq_live);
            return;
        }
        const size_t full_bytes = static_cast<size_t>(M) * static_cast<size_t>(past_len + M) * sizeof(ScoreT);
        if (full_bytes <= scores_buf_bytes) {
            if constexpr (kBf16Out) {
                launch_dsa_idx_score_topk_bf16(
                    iq, iw_scaled, idx_k_cache_bytes, reinterpret_cast<uint16_t*>(d_scores_scratch),
                    d_topk_idx, d_topk_counts, past_len, M, idx_h, idx_d, topk, stream, idx_int4, true, d_row_lens);
            } else {
                launch_dsa_idx_score_topk(
                    iq, iw_scaled, idx_k_cache_bytes, reinterpret_cast<float*>(d_scores_scratch),
                    d_topk_idx, d_topk_counts, past_len, M, idx_h, idx_d, topk, stream, idx_int4, true, d_row_lens);
            }
            return;
        }
        throw std::runtime_error("launch_dsa_idx_score_topk_stream_impl: insufficient scores_buf_bytes for M<=8");
    }

    static const bool use_idx_fused = []() {
        const char* s = hf::env::get("NEFON_DSA_IDX_BF16_FUSED");
        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    static const bool use_wmma_i4 = []() {
        const char* s = hf::env::get("NEFON_DSA_IDX_WMMA");
        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    static const bool use_prenorm_q = []() {
        const char* s = hf::env::get("NEFON_DSA_IDX_PRENORM_Q");
        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    // R13-1 / R14-3: Opt-in wide Key-Outer StreamIndex prefill loop.
    //   0/unset: OFF
    //   1:       ON only when idx_k is in host memory OR total_pos >= 262144 (never slows VRAM <= 131K!)
    //   2:       Force ON for testing (even on VRAM <= 131K)
    static const int key_outer_mode = []() {
        const char* s = hf::env::get("NEFON_DSA_KEY_OUTER");
        if (!s || !s[0] || s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F') {
            return 0;
        }
        return (s[0] == '2') ? 2 : 1;
    }();
    static const bool sync_each_chunk = []() {
        const char* s = hf::env::get("NEFON_DSA_IDX_SYNC_EACH_CHUNK");
        return s && s[0] && !(s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F');
    }();

    constexpr int M_Q = kStreamIndexQueryTile;
    constexpr int B_K = kStreamIndexKeyBlock;
    constexpr int kKeyOuterSsb = 4096;
    constexpr int kKeyOuterBK  = 16384;
    constexpr int kKeyOuterFloorBK = 4096;
    static_assert(kKeyOuterBK % kKeyOuterSsb == 0, "kKeyOuterBK must be a multiple of kKeyOuterSsb");
    static_assert(kKeyOuterFloorBK % kKeyOuterSsb == 0, "kKeyOuterFloorBK must be a multiple of kKeyOuterSsb");

    auto score_and_select_chunk = [&](const float* iq_q, const float* iw_q,
                                      int32_t* out_idx_q, int32_t* out_cnt_q,
                                      int past_q, int sm, int k_start, int k_end,
                                      DsaFastScratch* fast_sc,
                                      const int32_t* d_row_lens_q) {
        const int k_len = k_end - k_start;
        const size_t score_stride = static_cast<size_t>(k_len);
        bool hist_already_fused = false;
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
        bool k2_done = false;
        if constexpr (!kBf16Out) {
            if (idx_int4 && idx_d == 128 && idx_h == 4 && sm > 8 &&
                try_launch_opus_k2_dense_scores(
                    iq_q, iw_q, idx_k_cache_bytes,
                    reinterpret_cast<float*>(d_scores_scratch), score_stride,
                    past_q, sm, k_start, k_end, topk, stream)) {
                k2_done = true;
            }
        }
        if (k2_done) {
            hist_already_fused = false;
        } else
#endif
#if NEFON_HAS_IDX_WMMA_I4
        if (idx_int4 && idx_d == 128 && idx_h == 4 && sm > 8 && use_wmma_i4 && nefon_gpu_supports_tensor_f16()) {
            const half* iq_q16 = nullptr;
            const float* iw_prenorm = nullptr;
            const bool prenorm_ok = use_prenorm_q &&
                lookup_dsa_prenorm_q(iq_q, iw_q, sm, idx_h, idx_d, stream, &iq_q16, &iw_prenorm);
            const float* eff_iw = prenorm_ok ? iw_prenorm : iw_q;
            const bool fuse_h = use_idx_fused && !dsa_idx_split_hist();
            uint32_t* g_hist = fuse_h ? fast_sc->idx_hist : nullptr;
            auto launch_wmma = [&]<int MT>(dim3 grid, size_t smem) {
                if (prenorm_ok) {
                    if (fuse_h) dsa_idx_score_h4_d128_wmma_i4_tm_kernel<MT, kBf16Out, true, true><<<grid, 256, smem, stream>>>(iq_q, eff_iw, idx_k_cache_bytes, d_scores_scratch, g_hist, past_q, sm, topk, score_stride, iq_q16, k_start, k_end);
                    else        dsa_idx_score_h4_d128_wmma_i4_tm_kernel<MT, kBf16Out, false, true><<<grid, 256, smem, stream>>>(iq_q, eff_iw, idx_k_cache_bytes, d_scores_scratch, g_hist, past_q, sm, topk, score_stride, iq_q16, k_start, k_end);
                } else {
                    if (fuse_h) dsa_idx_score_h4_d128_wmma_i4_tm_kernel<MT, kBf16Out, true, false><<<grid, 256, smem, stream>>>(iq_q, eff_iw, idx_k_cache_bytes, d_scores_scratch, g_hist, past_q, sm, topk, score_stride, nullptr, k_start, k_end);
                    else        dsa_idx_score_h4_d128_wmma_i4_tm_kernel<MT, kBf16Out, false, false><<<grid, 256, smem, stream>>>(iq_q, eff_iw, idx_k_cache_bytes, d_scores_scratch, g_hist, past_q, sm, topk, score_stride, nullptr, k_start, k_end);
                }
            };
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
            if (sm > 32 && prenorm_ok && dsa_idx_use_mt4()) {
                const int m_tiles = (sm + 63) / 64;
                const int k_tiles = std::max(1, std::min((k_len + 127) / 128, std::max(32, 384 / std::max(1, m_tiles))));
                launch_wmma.template operator()<4>(dim3(k_tiles, m_tiles), 4ULL * 4ULL * 16ULL * 128ULL * sizeof(half));
            } else if (sm > 16) {
                const int m_tiles = (sm + 31) / 32;
                const int k_tiles = std::max(1, std::min((k_len + 127) / 128, std::max(32, 384 / std::max(1, m_tiles))));
                const size_t smem = 2ULL * 4ULL * 16ULL * 128ULL * sizeof(half) + (fuse_h ? (32ULL * 64ULL * sizeof(uint32_t)) : 0ULL);
                launch_wmma.template operator()<2>(dim3(k_tiles, m_tiles), smem);
            } else {
                const int m_tiles = (sm + 15) / 16;
                const int k_tiles = std::max(1, std::min((k_len + 127) / 128, std::max(32, 384 / std::max(1, m_tiles))));
                const size_t smem = 1ULL * 4ULL * 16ULL * 128ULL * sizeof(half) + (fuse_h ? (16ULL * 64ULL * sizeof(uint32_t)) : 0ULL);
                launch_wmma.template operator()<1>(dim3(k_tiles, m_tiles), smem);
            }
#else
            const int m_tiles = (sm + 31) / 32;
            const int k_tiles = std::max(1, std::min((k_len + 127) / 128, std::max(32, 384 / std::max(1, m_tiles))));
            launch_wmma.template operator()<2>(dim3(k_tiles, m_tiles), 0);
#endif
            hist_already_fused = fuse_h;
        } else
#endif
        {
            const int num_k_tiles = std::max(1, std::min((k_len + 7) / 8, 32));
            const dim3 s_grid(num_k_tiles, sm);
            if constexpr (kBf16Out) {
                dsa_idx_score_general_bf16_kernel<<<s_grid, 256, 0, stream>>>(
                    iq_q, iw_q, idx_k_cache_bytes, reinterpret_cast<uint16_t*>(d_scores_scratch),
                    past_q, sm, idx_h, idx_d, topk, score_stride, idx_int4, k_start, k_end);
            } else if (idx_int4 && idx_d == 128) {
                dsa_idx_score_d128_i4_kernel<<<s_grid, 256, 0, stream>>>(
                    iq_q, iw_q, idx_k_cache_bytes, reinterpret_cast<float*>(d_scores_scratch),
                    past_q, sm, idx_h, topk, score_stride, nullptr, nullptr, k_start, k_end);
            } else if (idx_d == 128 && idx_h <= 8) {
                dsa_idx_score_d128_kernel<<<s_grid, 256, 0, stream>>>(
                    iq_q, iw_q, idx_k_cache_bytes, reinterpret_cast<float*>(d_scores_scratch),
                    past_q, sm, idx_h, topk, score_stride, nullptr, nullptr, k_start, k_end);
            } else {
                dsa_idx_score_general_kernel<<<s_grid, 256, 0, stream>>>(
                    iq_q, iw_q, idx_k_cache_bytes, reinterpret_cast<float*>(d_scores_scratch),
                    past_q, sm, idx_h, idx_d, topk, score_stride, nullptr, nullptr, k_start, k_end);
            }
        }

        const int num_b = std::max(1, std::min(32, (k_len + 511) / 512));
        if (!hist_already_fused) {
            dsa_idx_topk_hist11_t_kernel<ScoreT><<<dim3(num_b, sm), 256, 0, stream>>>(
                d_scores_scratch, fast_sc->idx_hist, past_q, sm, topk, score_stride,
                nullptr, nullptr, k_start, k_end, d_row_lens_q);
        }
        dsa_idx_topk_find_cut11_kernel<<<sm, 256, 0, stream>>>(
            fast_sc->idx_hist, fast_sc->idx_meta, out_cnt_q, past_q, sm, topk,
            nullptr, nullptr, k_start, k_end, d_row_lens_q);
        dsa_idx_topk_partition11_t_kernel<ScoreT><<<dim3(num_b, sm), 256, 0, stream>>>(
            d_scores_scratch, fast_sc->idx_meta, out_idx_q,
            fast_sc->cand_keys, fast_sc->cand_idx, past_q, sm, topk, score_stride,
            nullptr, nullptr, k_start, k_end, d_row_lens_q);
        dsa_idx_topk_finish_cut_t_kernel<ScoreT><<<sm, 256, 0, stream>>>(
            d_scores_scratch, fast_sc->idx_meta, fast_sc->cand_keys, fast_sc->cand_idx,
            out_idx_q, out_cnt_q, past_q, sm, topk, score_stride,
            nullptr, nullptr, k_start, k_end, d_row_lens_q);
    };

    // R13-1 / R14-3: Opt-in Key-Outer prefill loop (0 extra VRAM).
    // Uses idle DsaFastScratch slices (stream_run_*[1] = 1 MiB, split_o = 2 MiB, split_m = 8 KiB)
    // plus the tail of d_scores_scratch and sizes B_K dynamically so M <= 512 completes in a
    // single idx_k sweep (eliminates the old M_group=320 -> 320+192 double sweep!).
    const int total_pos_ko = past_len + M;
    bool skip_ko_for_k2 = false;
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
    skip_ko_for_k2 = opus_k2::opus_k2_env_enabled() && (key_outer_mode != 2) &&
                     idx_int4 && idx_d == 128 && idx_h == 4 && d_row_lens == nullptr &&
                     (total_pos_ko > topk * 2) && (scores_buf_bytes >= opus_k2::kMaxScratchBytes);
#endif
    const bool ko_eligible = !skip_ko_for_k2 &&
        ((key_outer_mode == 2) ||
         (key_outer_mode == 1 && (total_pos_ko >= 262144 || is_ptr_host_memory(idx_k_cache_bytes))));
    if (ko_eligible && M >= 128 && total_pos_ko > kKeyOuterBK &&
        topk > 0 && topk <= DSA_STREAM_MAX_K_PUBLIC && d_row_lens == nullptr) {
        auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
        DsaFastScratch* fast_sc_ko = get_dsa_fast_scratch(stream);
        if (fast_sc_ko != nullptr && fast_sc_ko->stream_run_keys[0] != nullptr) {
            const size_t tile_k_bytes  = align256(static_cast<size_t>(M_Q) * static_cast<size_t>(topk) * sizeof(uint32_t));
            const size_t tile_i_bytes  = align256(static_cast<size_t>(M_Q) * static_cast<size_t>(topk) * sizeof(int32_t));
            const size_t tile_kj_bytes = tile_k_bytes + tile_i_bytes;
            const size_t kSplitOBytes  = static_cast<size_t>(DSA_FAST_MAX_SPLITS) * static_cast<size_t>(DSA_FAST_MAX_HEADS) * 256ULL * sizeof(float);
            const size_t kSplitMBytes  = static_cast<size_t>(DSA_FAST_MAX_SPLITS) * static_cast<size_t>(DSA_FAST_MAX_HEADS) * sizeof(float);
            const int t_run1 = (fast_sc_ko->stream_run_keys[1] != nullptr && fast_sc_ko->stream_run_idx[1] != nullptr) ? 1 : 0;
            const int t_split_o = (fast_sc_ko->split_o != nullptr && tile_kj_bytes > 0)
                ? static_cast<int>(kSplitOBytes / tile_kj_bytes) : 0;
            const int extra_tiles = t_run1 + t_split_o;
            const int need_tiles = (M + M_Q - 1) / M_Q;

            auto compute_bk_for_tiles = [&](int gt, bool& use_split_m_rc, size_t& out_tail_bytes) -> int {
                const int mg = gt * M_Q;
                const int tail_tiles = std::max(0, gt - extra_tiles);
                use_split_m_rc = (fast_sc_ko->split_m != nullptr) &&
                                 (static_cast<size_t>(mg) * sizeof(int32_t) <= kSplitMBytes);
                const size_t rc_bytes = use_split_m_rc ? 0ULL : align256(static_cast<size_t>(mg) * sizeof(int32_t));
                out_tail_bytes = static_cast<size_t>(tail_tiles) * tile_kj_bytes + rc_bytes;
                if (out_tail_bytes >= scores_buf_bytes) return 0;
                const size_t score_avail = (scores_buf_bytes - out_tail_bytes) & ~255ULL;
                const size_t raw_bk = score_avail / (static_cast<size_t>(M_Q) * sizeof(ScoreT));
                size_t bk = (raw_bk >= static_cast<size_t>(kKeyOuterSsb))
                    ? (raw_bk & ~static_cast<size_t>(kKeyOuterSsb - 1))
                    : (raw_bk & ~static_cast<size_t>(127));
                bk = std::min<size_t>(bk, static_cast<size_t>(B_K));
                return static_cast<int>(bk);
            };

            int g_tiles = 0;
            int ko_bk = 0;
            bool use_split_m_rc = false;
            size_t tail_bytes = 0;

            // Priority 1: for M <= 512, keep single sweep (M_group >= M) down to kKeyOuterFloorBK.
            if (need_tiles >= 2 && need_tiles <= 8) {
                const int bk = compute_bk_for_tiles(need_tiles, use_split_m_rc, tail_bytes);
                if (bk >= kKeyOuterFloorBK) {
                    g_tiles = need_tiles;
                    ko_bk = bk;
                }
            }
            // Priority 2: largest group keeping B_K >= kKeyOuterBK (16384), then floor 4096.
            if (g_tiles < 2) {
                for (int min_bk : {kKeyOuterBK, kKeyOuterFloorBK}) {
                    for (int gt = need_tiles; gt >= 2; --gt) {
                        bool sm_rc = false;
                        size_t tb = 0;
                        const int bk = compute_bk_for_tiles(gt, sm_rc, tb);
                        if (bk >= min_bk) {
                            g_tiles = gt;
                            ko_bk = bk;
                            use_split_m_rc = sm_rc;
                            tail_bytes = tb;
                            break;
                        }
                    }
                    if (g_tiles >= 2) break;
                }
            }

            if (g_tiles >= 2 && ko_bk >= kKeyOuterFloorBK) {
                const int M_group = g_tiles * M_Q;
                const size_t tail_off = (scores_buf_bytes - tail_bytes) & ~255ULL;
                const int tail_tiles = std::max(0, g_tiles - extra_tiles);
                uint8_t* tail_base = reinterpret_cast<uint8_t*>(d_scores_scratch) + tail_off;
                uint8_t* split_o_base = reinterpret_cast<uint8_t*>(fast_sc_ko->split_o);
                int32_t* grp_rc = use_split_m_rc
                    ? reinterpret_cast<int32_t*>(fast_sc_ko->split_m)
                    : reinterpret_cast<int32_t*>(tail_base + static_cast<size_t>(tail_tiles) * tile_kj_bytes);

                auto tile_k_ptr = [&](int tile_idx) -> uint32_t* {
                    if (tile_idx < t_run1) return fast_sc_ko->stream_run_keys[1];
                    const int s_idx = tile_idx - t_run1;
                    if (s_idx < t_split_o) {
                        return reinterpret_cast<uint32_t*>(split_o_base + static_cast<size_t>(s_idx) * tile_kj_bytes);
                    }
                    const int d_idx = s_idx - t_split_o;
                    return reinterpret_cast<uint32_t*>(tail_base + static_cast<size_t>(d_idx) * tile_kj_bytes);
                };
                auto tile_i_ptr = [&](int tile_idx) -> int32_t* {
                    if (tile_idx < t_run1) return fast_sc_ko->stream_run_idx[1];
                    const int s_idx = tile_idx - t_run1;
                    if (s_idx < t_split_o) {
                        return reinterpret_cast<int32_t*>(split_o_base + static_cast<size_t>(s_idx) * tile_kj_bytes + tile_k_bytes);
                    }
                    const int d_idx = s_idx - t_split_o;
                    return reinterpret_cast<int32_t*>(tail_base + static_cast<size_t>(d_idx) * tile_kj_bytes + tile_k_bytes);
                };

                for (int g_off = 0; g_off < M; g_off += M_group) {
                    const int g_end = std::min(g_off + M_group, M);
                    const int max_seq_g = past_len + g_end;
                    int chunk_idx = 0;
                    for (int k_start = 0; k_start < max_seq_g; k_start += ko_bk, ++chunk_idx) {
#if defined(__HIP_PLATFORM_AMD__)
                        if (sync_each_chunk && chunk_idx > 0) {
                            maybe_sync_dsa_idx_amd(stream, M_Q, kBf16Out ? "launch_dsa_idx_score_topk_stream_bf16_ko" : "launch_dsa_idx_score_topk_stream_ko");
                        }
#endif
                        const int k_end_g = std::min(k_start + ko_bk, max_seq_g);
                        for (int off = g_off; off < g_end; off += M_Q) {
                            const int sm = std::min(M_Q, g_end - off);
                            const int past_q = past_len + off;
                            const int max_seq_q = past_q + sm;
                            const float* iq_q = iq + static_cast<size_t>(off) * static_cast<size_t>(idx_h * idx_d);
                            const float* iw_q = iw_scaled + static_cast<size_t>(off) * static_cast<size_t>(idx_h);
                            int32_t* out_idx_q = d_topk_idx + static_cast<size_t>(off) * static_cast<size_t>(topk);
                            int32_t* out_cnt_q = d_topk_counts + off;

                            if (max_seq_q <= topk) {
                                if (k_start == 0) {
                                    const int blocks = (sm + 255) / 256;
                                    dsa_idx_dense_counts_kernel<<<blocks, 256, 0, stream>>>(out_cnt_q, past_q, sm);
                                }
                                continue;
                            }
                            if (k_start >= max_seq_q) continue;

                            const int k_end = std::min(k_end_g, max_seq_q);
                            const int k_len = k_end - k_start;
                            const bool is_first = (k_start == 0);
                            const bool is_last  = (k_end >= max_seq_q);
                            const size_t score_stride = static_cast<size_t>(k_len);

                            score_and_select_chunk(iq_q, iw_q, out_idx_q, out_cnt_q,
                                                   past_q, sm, k_start, k_end, fast_sc_ko, nullptr);

                            const int local_row = off - g_off;
                            const int tile_idx  = local_row / M_Q;
                            uint32_t* gr_k = tile_k_ptr(tile_idx);
                            int32_t*  gr_i = tile_i_ptr(tile_idx);
                            int32_t*  gr_c = grp_rc + local_row;

                            if (is_first) {
                                dsa_idx_stream_merge_chunk_t_kernel<ScoreT><<<sm, 256, 0, stream>>>(
                                    d_scores_scratch,
                                    gr_k, gr_i, gr_c,
                                    gr_k, gr_i, gr_c,
                                    out_idx_q, out_cnt_q,
                                    past_q, sm, topk, score_stride,
                                    k_start, k_end, true, is_last, nullptr);
                            } else {
                                dsa_idx_stream_merge_chunk_t_kernel<ScoreT><<<sm, 256, 0, stream>>>(
                                    d_scores_scratch,
                                    gr_k, gr_i, gr_c,
                                    fast_sc_ko->stream_run_keys[0],
                                    fast_sc_ko->stream_run_idx[0],
                                    fast_sc_ko->stream_run_cnt[0],
                                    out_idx_q, out_cnt_q,
                                    past_q, sm, topk, score_stride,
                                    k_start, k_end, false, is_last, nullptr);
                                if (!is_last) {
                                    dsa_idx_stream_copy_run_kernel<<<sm, 256, 0, stream>>>(
                                        fast_sc_ko->stream_run_keys[0],
                                        fast_sc_ko->stream_run_idx[0],
                                        fast_sc_ko->stream_run_cnt[0],
                                        gr_k, gr_i, gr_c, sm, topk);
                                }
                            }
                        }
                    }
                }
                return;
            }
        }
    }

    int stream_start_off = 0;
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
    // Zero-dense-score K2 warm-tau candidate Top-K: groups are independent (tau comes from a key sample,
    // not from the previous group), with graceful streaming fallback if the buffer is too tight.
    if (opus_k2::opus_k2_env_enabled() && get_opus_k2_warm_tau_enabled() &&
        idx_int4 && idx_d == 128 && idx_h == 4 && M > 8 &&
        d_row_lens == nullptr && (past_len + M) > topk * 2) {
        int k2_m_grp = 0;
        uint32_t k2_cap = 0u;
        int k2_sample = 0;
        if (pick_opus_k2_warm_shape(M, topk, get_opus_k2_qbits(), past_len + M, scores_buf_bytes,
                                    k2_m_grp, k2_cap, k2_sample)) {
            bool k2_completed = true;
            int step_m = 0;
            for (int off = 0; off < M; off += step_m) {
                step_m = std::min(k2_m_grp, M - off);
                const int sm = step_m;
                const int past_q = past_len + off;
                const int max_seq_q = past_q + sm;
                const float* iq_q = iq + static_cast<size_t>(off) * static_cast<size_t>(idx_h * idx_d);
                const float* iw_q = iw_scaled + static_cast<size_t>(off) * static_cast<size_t>(idx_h);
                int32_t* out_idx_q = d_topk_idx + static_cast<size_t>(off) * static_cast<size_t>(topk);
                int32_t* out_cnt_q = d_topk_counts + off;
                if (max_seq_q <= topk) {
                    const int blocks = (sm + 255) / 256;
                    dsa_idx_dense_counts_kernel<<<blocks, 256, 0, stream>>>(out_cnt_q, past_q, sm);
                    continue;
                }
                if (!try_launch_opus_k2_warm_topk(
                        iq_q, iw_q, idx_k_cache_bytes,
                        d_scores_scratch, scores_buf_bytes,
                        out_idx_q, out_cnt_q,
                        past_q, sm, max_seq_q, topk,
                        k2_cap, k2_sample, stream)) {
                    if (!try_launch_opus_k2_dense_topk_chunked(
                            iq_q, iw_q, idx_k_cache_bytes,
                            reinterpret_cast<float*>(d_scores_scratch), scores_buf_bytes,
                            out_idx_q, out_cnt_q,
                            past_q, sm, topk, stream)) {
                        const size_t need_bytes = static_cast<size_t>(sm) * static_cast<size_t>(max_seq_q) * sizeof(ScoreT);
                        if (max_seq_q <= B_K && need_bytes <= scores_buf_bytes) {
                            if constexpr (kBf16Out) {
                                launch_dsa_idx_score_topk_bf16(
                                    iq_q, iw_q, idx_k_cache_bytes, reinterpret_cast<uint16_t*>(d_scores_scratch),
                                    out_idx_q, out_cnt_q, past_q, sm, idx_h, idx_d, topk, stream, idx_int4, true, nullptr);
                            } else {
                                launch_dsa_idx_score_topk_impl(
                                    iq_q, iw_q, idx_k_cache_bytes, reinterpret_cast<float*>(d_scores_scratch),
                                    out_idx_q, out_cnt_q, past_q, sm, idx_h, idx_d, topk, stream, idx_int4, true, nullptr,
                                    /*allow_k2_warm=*/false);
                            }
                        } else {
                            stream_start_off = off;
                            k2_completed = false;
                            break;
                        }
                    }
                }
            }
            if (k2_completed) return;
        }
    }
#endif

    bool prev_tile_valid = false;
    for (int off = stream_start_off; off < M; off += M_Q) {
        const int sm = std::min(M_Q, M - off);
        const int past_q = past_len + off;
        const int max_seq_q = past_q + sm;
        const float* iq_q = iq + static_cast<size_t>(off) * static_cast<size_t>(idx_h * idx_d);
        const float* iw_q = iw_scaled + static_cast<size_t>(off) * static_cast<size_t>(idx_h);
        int32_t* out_idx_q = d_topk_idx + static_cast<size_t>(off) * static_cast<size_t>(topk);
        int32_t* out_cnt_q = d_topk_counts + off;
        const int32_t* d_row_lens_q = (d_row_lens != nullptr) ? (d_row_lens + off) : nullptr;

        if (d_row_lens_q == nullptr && max_seq_q <= topk) {
            const int blocks = (sm + 255) / 256;
            dsa_idx_dense_counts_kernel<<<blocks, 256, 0, stream>>>(out_cnt_q, past_q, sm);
            continue;
        }

        // Fast single-chunk path when context fits within B_K = 65536 (zero merge overhead!).
        if (max_seq_q <= B_K) {
            const size_t need_bytes = static_cast<size_t>(sm) * static_cast<size_t>(max_seq_q) * sizeof(ScoreT);
            if (need_bytes > scores_buf_bytes) {
                throw std::runtime_error("launch_dsa_idx_score_topk_stream_impl: single-chunk buffer overflow prevented");
            }
            if constexpr (kBf16Out) {
                launch_dsa_idx_score_topk_bf16(
                    iq_q, iw_q, idx_k_cache_bytes, reinterpret_cast<uint16_t*>(d_scores_scratch),
                    out_idx_q, out_cnt_q, past_q, sm, idx_h, idx_d, topk, stream, idx_int4, true, d_row_lens_q);
            } else {
                launch_dsa_idx_score_topk_impl(
                    iq_q, iw_q, idx_k_cache_bytes, reinterpret_cast<float*>(d_scores_scratch),
                    out_idx_q, out_cnt_q, past_q, sm, idx_h, idx_d, topk, stream, idx_int4, true, d_row_lens_q,
                    /*allow_k2_warm=*/false);
            }
            prev_tile_valid = (d_row_lens_q == nullptr);
            continue;
        }

        DsaFastScratch* fast_sc = (sm <= DSA_FAST_MAX_M && topk <= DSA_STREAM_MAX_K_PUBLIC)
            ? get_dsa_fast_scratch(stream) : nullptr;
        if (fast_sc == nullptr || fast_sc->stream_run_keys[0] == nullptr) {
            const size_t full_bytes = static_cast<size_t>(sm) * static_cast<size_t>(max_seq_q) * sizeof(ScoreT);
            if (full_bytes <= scores_buf_bytes) {
                if constexpr (kBf16Out) {
                    launch_dsa_idx_score_topk_bf16(
                        iq_q, iw_q, idx_k_cache_bytes, reinterpret_cast<uint16_t*>(d_scores_scratch),
                        out_idx_q, out_cnt_q, past_q, sm, idx_h, idx_d, topk, stream, idx_int4, true, d_row_lens_q);
                } else {
                    launch_dsa_idx_score_topk_impl(
                        iq_q, iw_q, idx_k_cache_bytes, reinterpret_cast<float*>(d_scores_scratch),
                        out_idx_q, out_cnt_q, past_q, sm, idx_h, idx_d, topk, stream, idx_int4, true, d_row_lens_q,
                        /*allow_k2_warm=*/false);
                }
                prev_tile_valid = (d_row_lens_q == nullptr);
                continue;
            }
            throw std::runtime_error("launch_dsa_idx_score_topk_stream_impl: DsaFastScratch unavailable for StreamIndex merge");
        }

        int cur_slot = 0;
        int chunk_idx = 0;
        for (int k_start = 0; k_start < max_seq_q; k_start += B_K, ++chunk_idx) {
#if defined(__HIP_PLATFORM_AMD__)
            if (sync_each_chunk && chunk_idx > 0) {
                maybe_sync_dsa_idx_amd(stream, sm, kBf16Out ? "launch_dsa_idx_score_topk_stream_bf16" : "launch_dsa_idx_score_topk_stream");
            }
#endif
            const int k_end = std::min(k_start + B_K, max_seq_q);
            const int k_len = k_end - k_start;
            const bool is_first = (chunk_idx == 0);
            const bool is_last  = (k_end >= max_seq_q);
            const size_t score_stride = static_cast<size_t>(k_len);
            const size_t need_bytes = static_cast<size_t>(sm) * score_stride * sizeof(ScoreT);
            if (need_bytes > scores_buf_bytes) {
                throw std::runtime_error("launch_dsa_idx_score_topk_stream_impl: key-chunk buffer overflow prevented");
            }

            score_and_select_chunk(iq_q, iw_q, out_idx_q, out_cnt_q,
                                   past_q, sm, k_start, k_end, fast_sc, d_row_lens_q);

            const int in_slot  = is_first ? 0 : cur_slot;
            const int out_slot = is_first ? 0 : (cur_slot ^ 1);
            dsa_idx_stream_merge_chunk_t_kernel<ScoreT><<<sm, 256, 0, stream>>>(
                d_scores_scratch,
                fast_sc->stream_run_keys[in_slot],
                fast_sc->stream_run_idx[in_slot],
                fast_sc->stream_run_cnt[in_slot],
                fast_sc->stream_run_keys[out_slot],
                fast_sc->stream_run_idx[out_slot],
                fast_sc->stream_run_cnt[out_slot],
                out_idx_q, out_cnt_q,
                past_q, sm, topk, score_stride,
                k_start, k_end, is_first, is_last, d_row_lens_q);
            if (!is_first) cur_slot ^= 1;
        }
        prev_tile_valid = (d_row_lens_q == nullptr);
    }
}

} // namespace

void launch_dsa_idx_score_topk_stream(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4,
    bool already_flushed,
    const int32_t* d_row_lens)
{
    launch_dsa_idx_score_topk_stream_impl<float>(
        iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, scores_buf_bytes,
        d_topk_idx, d_topk_counts, past_len, M, idx_h, idx_d, topk,
        stream, idx_int4, already_flushed, d_row_lens);
}

void launch_dsa_idx_score_topk_stream_bf16(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    uint16_t* d_scores_bf16_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4,
    bool already_flushed,
    const int32_t* d_row_lens)
{
    launch_dsa_idx_score_topk_stream_impl<uint16_t>(
        iq, iw_scaled, idx_k_cache_bytes, d_scores_bf16_scratch, scores_buf_bytes,
        d_topk_idx, d_topk_counts, past_len, M, idx_h, idx_d, topk,
        stream, idx_int4, already_flushed, d_row_lens);
}

void launch_dsa_idx_score_topk_stream_dpos(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    bool sparse_mode, bool use_hist11, int max_seq_cap,
    int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    int M,
    bool idx_int4,
    const int32_t* d_early_stop,
    bool uniform_prefix_len)
{
    if (M <= 0) return;
    if (!sparse_mode) {
        const int blocks = (M + 255) / 256;
        dsa_idx_dense_counts_kernel<<<blocks, 256, 0, stream>>>(
            d_topk_counts, 0, M, d_past_len, d_early_stop, uniform_prefix_len);
        return;
    }
    if (compute_stream_decode_partitions(scores_buf_bytes, M, topk, kStreamIndexMaxDecodeP,
                                         static_cast<size_t>(std::max(0, max_seq_cap))) >= 1) {
        launch_dsa_idx_stream_decode_impl(
            iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, scores_buf_bytes,
            d_topk_idx, d_topk_counts,
            0, d_past_len, M, idx_h, idx_d, topk, stream, idx_int4, d_early_stop, max_seq_cap,
            uniform_prefix_len);
        return;
    }
    const size_t full_bytes = static_cast<size_t>(M) * static_cast<size_t>(std::max(1, max_seq_cap)) * sizeof(float);
    if (full_bytes <= scores_buf_bytes) {
        launch_dsa_idx_score_topk_dpos(
            iq, iw_scaled, idx_k_cache_bytes, d_scores_scratch, d_topk_idx, d_topk_counts,
            d_past_len, sparse_mode, use_hist11, max_seq_cap, idx_h, idx_d, topk,
            stream, M, idx_int4, d_early_stop, nullptr, uniform_prefix_len);
        return;
    }
    throw std::runtime_error("launch_dsa_idx_score_topk_stream_dpos: insufficient scores_buf_bytes");
}

// ============================================================================
// R12-2: Live GPU SID-Cache Two-Stage 0-FN Block-Skip Indexer (WHT-128 INT4)
// ============================================================================

__device__ __forceinline__ float sid_hist_bin_lower_bound_f32(int bin) {
    // Bins 0..4 correspond to NaN / -inf / negative overflow in f32_to_sortable_u32.
    if (bin <= 4) return -FLT_MAX;
    const uint32_t s = static_cast<uint32_t>(bin) << 21;
    const uint32_t u = (s & 0x80000000u) ? (s ^ 0x80000000u) : (~s);
    const float v = bitcast_u32_f32(u);
    return isfinite(v) ? v : -FLT_MAX;
}

__global__ __launch_bounds__(256)
void dsa_sid_build_block_summaries_i4_kernel(
    const uint8_t* __restrict__ idx_k_cache_bytes,
    SidBlockSummary288* __restrict__ summaries,
    int first_block,
    int num_blocks,
    int B_blk,
    int total_tokens,
    const uint8_t* __restrict__ block_vaulted_flags,
    const int32_t* __restrict__ d_total_tokens)
{
    if (static_cast<int>(blockIdx.x) >= num_blocks) return;
    constexpr int D = 128;
    const int blk_idx = first_block + static_cast<int>(blockIdx.x);
    const int eff_total = (d_total_tokens != nullptr) ? *d_total_tokens : total_tokens;
    const int tok_lo = blk_idx * B_blk;
    const int tok_hi = min(tok_lo + B_blk, eff_total);
    const int valid_cnt = (tok_hi > tok_lo) ? (tok_hi - tok_lo) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;
    const int g_off = 64 + (lane >> 3) * 2;
    const size_t row_bytes = dsa_idx_k_row_bytes_i4(D);

    uint32_t base_flags = kSidFlagNone;
    if (block_vaulted_flags != nullptr && block_vaulted_flags[blk_idx] != 0u) {
        base_flags |= kSidFlagVaultedInf;
    }
    if (valid_cnt < B_blk) {
        base_flags |= kSidFlagMutableTail;
    }

    SidBlockSummary288* dst = summaries + blk_idx;
    if (valid_cnt <= 0) {
        if (tid < D) dst->centroid[tid] = __float2half_rn(0.0f);
        if (tid == 0) {
            dst->radius_l2   = 0.0f;
            dst->max_norm_l2 = 0.0f;
            dst->eps_i4_max  = 0.0f;
            dst->valid_count = 0u;
            dst->flags       = base_flags | kSidFlagMutableTail;
            dst->pad[0] = dst->pad[1] = dst->pad[2] = 0u;
        }
        return;
    }

    __shared__ float s_sum[8][D];
    __shared__ float s_c[D];
    __shared__ float s_red[8];
    __shared__ uint32_t s_bad;

    if (tid == 0) s_bad = 0u;
    __syncthreads();

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    float max_n2 = 0.0f;
    float max_eps2 = 0.0f;
    uint32_t local_bad = 0u;

    for (int j = tok_lo + warp; j < tok_hi; j += 8) {
        const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
        uint16_t packed, h_sc;
        dev_memcpy(&packed, k_row + lane * 2, sizeof(uint16_t));
        dev_memcpy(&h_sc, k_row + g_off, sizeof(uint16_t));
        const float g_sc = nc_fp16_bits_to_f32(h_sc);
        const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
        const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
        const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
        const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;

        if (!isfinite(g_sc) || !isfinite(k0) || !isfinite(k1) || !isfinite(k2) || !isfinite(k3)) {
            local_bad = 1u;
        }
        sum0 += k0;
        sum1 += k1;
        sum2 += k2;
        sum3 += k3;

        const float n2 = warp_reduce_sum(fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3))));
        // Each group of 32 elements spans 8 lanes sharing identical g_sc:
        // sum_{lane=0..31} g_sc^2 == 8 * sum_{g=0..3} s_g^2 (exact INT4 mid-riser L2 error^2).
        const float eps2 = warp_reduce_sum(g_sc * g_sc);
        if (lane == 0) {
            if (isfinite(n2))   max_n2   = fmaxf(max_n2, n2);
            else                local_bad = 1u;
            if (isfinite(eps2)) max_eps2 = fmaxf(max_eps2, eps2);
            else                local_bad = 1u;
        }
    }

    s_sum[warp][d0 + 0] = sum0;
    s_sum[warp][d0 + 1] = sum1;
    s_sum[warp][d0 + 2] = sum2;
    s_sum[warp][d0 + 3] = sum3;
    if (local_bad != 0u) atomicOr(&s_bad, 1u);
    __syncthreads();

    const float inv_cnt = 1.0f / static_cast<float>(valid_cnt);
    if (tid < D) {
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_sum[w][tid];
        const float cf = acc * inv_cnt;
        if (!isfinite(cf)) {
            atomicOr(&s_bad, 1u);
            dst->centroid[tid] = __float2half_rn(0.0f);
            s_c[tid] = 0.0f;
        } else {
            const half ch = __float2half_rn(cf);
            dst->centroid[tid] = ch;
            s_c[tid] = __half2float(ch);
        }
    }
    if (lane == 0) s_red[warp] = max_n2;
    __syncthreads();

    float blk_max_n2 = 0.0f;
    if (tid == 0) {
#pragma unroll
        for (int w = 0; w < 8; ++w) blk_max_n2 = fmaxf(blk_max_n2, s_red[w]);
    }
    if (lane == 0) s_red[warp] = max_eps2;
    __syncthreads();

    float blk_max_eps2 = 0.0f;
    if (tid == 0) {
#pragma unroll
        for (int w = 0; w < 8; ++w) blk_max_eps2 = fmaxf(blk_max_eps2, s_red[w]);
    }

    // Pass 2: exact L2 radius measured against the stored FP16 centroid s_c[0..127].
    const float c0 = s_c[d0 + 0];
    const float c1 = s_c[d0 + 1];
    const float c2 = s_c[d0 + 2];
    const float c3 = s_c[d0 + 3];
    float max_d2 = 0.0f;

    if (s_bad == 0u && (base_flags & kSidFlagVaultedInf) == 0u) {
        for (int j = tok_lo + warp; j < tok_hi; j += 8) {
            const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
            uint16_t packed, h_sc;
            dev_memcpy(&packed, k_row + lane * 2, sizeof(uint16_t));
            dev_memcpy(&h_sc, k_row + g_off, sizeof(uint16_t));
            const float g_sc = nc_fp16_bits_to_f32(h_sc);
            const float df0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc - c0;
            const float df1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc - c1;
            const float df2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc - c2;
            const float df3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc - c3;
            const float d2 = warp_reduce_sum(fmaf(df0, df0, fmaf(df1, df1, fmaf(df2, df2, df3 * df3))));
            if (lane == 0) {
                if (isfinite(d2)) max_d2 = fmaxf(max_d2, d2);
                else              atomicOr(&s_bad, 1u);
            }
        }
    }
    if (lane == 0) s_red[warp] = max_d2;
    __syncthreads();

    if (tid == 0) {
        float blk_max_d2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) blk_max_d2 = fmaxf(blk_max_d2, s_red[w]);
        const uint32_t out_flags = base_flags | ((s_bad != 0u) ? kSidFlagVaultedInf : 0u);
        const bool bad = (out_flags & kSidFlagVaultedInf) != 0u;
        dst->radius_l2   = bad ? 0.0f : (sqrtf(blk_max_d2) * (1.0f + 1e-6f) + 1e-7f);
        dst->max_norm_l2 = bad ? 0.0f : (sqrtf(blk_max_n2) * (1.0f + 1e-6f) + 1e-7f);
        dst->eps_i4_max  = bad ? 0.0f : sqrtf(blk_max_eps2);
        dst->valid_count = static_cast<uint32_t>(valid_cnt);
        dst->flags       = out_flags;
        dst->pad[0] = dst->pad[1] = dst->pad[2] = 0u;
    }
}

void launch_dsa_sid_build_block_summaries_i4(
    const uint8_t* idx_k_cache_bytes,
    SidBlockSummary288* summaries,
    int first_block,
    int num_blocks,
    int B_blk,
    int total_tokens,
    cudaStream_t stream,
    const uint8_t* block_vaulted_flags,
    const int32_t* d_total_tokens)
{
    if (!idx_k_cache_bytes || !summaries || first_block < 0 || num_blocks <= 0 || B_blk <= 0) {
        return;
    }
    dsa_sid_build_block_summaries_i4_kernel<<<num_blocks, 256, 0, stream>>>(
        idx_k_cache_bytes, summaries, first_block, num_blocks, B_blk, total_tokens,
        block_vaulted_flags, d_total_tokens);
}

// Stage-1 SID-Cache 0-FN Block-Skip Indexer (1 CTA, 256 threads = 8 warps, ~26.6 KiB LDS).
// Evaluates Cauchy-Schwarz [LB, UB] bounds over SidBlockSummary288 with signed iw_scaled[M, 4],
// computes exact token-weighted 0-FN threshold tau_m from clean full causal blocks (or uses
// d_tau_override[m]), fails closed on VAULTED_INF / MUTABLE_TAIL / NaN / partial blocks,
// and compacts active block indices in strictly ascending order into d_active_blocks.
__global__ __launch_bounds__(256)
void dsa_idx_score_sid_skip_stage1_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const SidBlockSummary288* __restrict__ summaries,
    int32_t* __restrict__ d_active_blocks,
    int32_t* __restrict__ d_active_count,
    int max_active_blocks,
    int num_blocks,
    int B_blk,
    int past_len,
    int M,
    int topk,
    const int32_t* __restrict__ d_past_len,
    const int32_t* __restrict__ d_early_stop,
    const int32_t* __restrict__ d_row_lens,
    const float* __restrict__ d_tau_override,
    bool include_eps_i4,
    float* __restrict__ d_block_ubs)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int D = 128;
    constexpr int H = 4;
    constexpr int kCacheQ = 8;
    constexpr int kMaxM   = 64;
    constexpr int kBins11 = 2048;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;

    if (num_blocks <= 0 || M <= 0 || B_blk <= 0) {
        if (tid == 0) *d_active_count = 0;
        return;
    }

    // Fail closed for M > kMaxM: keep all causal blocks.
    if (M > kMaxM) {
        if (tid == 0) {
            int max_seq = 0;
            for (int m = 0; m < M; ++m) {
                const int sl = (d_row_lens != nullptr) ? d_row_lens[m] : (eff_past + m + 1);
                if (sl > max_seq) max_seq = sl;
            }
            const int n_causal = min(num_blocks, (max_seq + B_blk - 1) / B_blk);
            for (int b = 0; b < n_causal; ++b) {
                if (b < max_active_blocks) d_active_blocks[b] = b;
            }
            *d_active_count = n_causal;
        }
        return;
    }

    __shared__ alignas(16) float s_q_cache[kCacheQ][H][D];
    __shared__ float s_qnorm[kMaxM][H];
    __shared__ float s_w[kMaxM][H];
    __shared__ float s_tau[kMaxM];
    __shared__ uint8_t s_q_bad[kMaxM];
    __shared__ uint32_t s_lb_hist[kBins11];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint8_t s_keep[8];
    __shared__ int s_cursor;
    __shared__ uint32_t s_sum_clean;

    const int cache_m = min(M, kCacheQ);
    const int tot_cache_q = cache_m * H * D;
    for (int i = tid; i < tot_cache_q; i += 256) {
        const int m = i / (H * D);
        const int rem = i - m * (H * D);
        const int h = rem / D;
        const int d = rem - h * D;
        s_q_cache[m][h][d] = iq[i];
    }
    if (tid == 0) s_cursor = 0;
    __syncthreads();

    // Precompute ||q_{m,h}||_2, signed weights, and non-finite guards for all M rows.
    for (int m = warp; m < M; m += 8) {
        bool row_bad = false;
        const float* q_m = iq + static_cast<size_t>(m) * (H * D);
        const float* w_m = iw_scaled + static_cast<size_t>(m) * H;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float q0, q1, q2, q3;
            if (m < kCacheQ) {
                q0 = s_q_cache[m][h][d0 + 0];
                q1 = s_q_cache[m][h][d0 + 1];
                q2 = s_q_cache[m][h][d0 + 2];
                q3 = s_q_cache[m][h][d0 + 3];
            } else {
                const float* qp = q_m + h * D + d0;
                q0 = qp[0]; q1 = qp[1]; q2 = qp[2]; q3 = qp[3];
            }
            const bool e_bad = (!isfinite(q0) || !isfinite(q1) || !isfinite(q2) || !isfinite(q3));
            if (__ballot_sync(0xFFFFFFFFu, e_bad) != 0u) row_bad = true;
            const float n2 = warp_reduce_sum(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3))));
            const float qn = isfinite(n2) ? sqrtf(n2) : INFINITY;
            if (lane == 0) {
                const float wh = w_m[h];
                s_qnorm[m][h] = qn;
                s_w[m][h] = wh;
                if (!isfinite(wh) || !isfinite(qn)) row_bad = true;
            }
        }
        if (lane == 0) s_q_bad[m] = row_bad ? 1u : 0u;
    }
    __syncthreads();

    // Helper: warp-collaborative Cauchy-Schwarz bound evaluation for (row m, block b).
    auto eval_bounds_warp = [&](int m, const SidBlockSummary288* sp,
                                float f0, float f1, float f2, float f3,
                                bool blk_bad, float& out_lb, float& out_ub) {
        if (blk_bad || s_q_bad[m] != 0u) {
            out_lb = -INFINITY;
            out_ub = INFINITY;
            return;
        }
        const float* q_m = iq + static_cast<size_t>(m) * (H * D);
        float dh[H];
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float q0, q1, q2, q3;
            if (m < kCacheQ) {
                q0 = s_q_cache[m][h][d0 + 0];
                q1 = s_q_cache[m][h][d0 + 1];
                q2 = s_q_cache[m][h][d0 + 2];
                q3 = s_q_cache[m][h][d0 + 3];
            } else {
                const float* qp = q_m + h * D + d0;
                q0 = qp[0]; q1 = qp[1]; q2 = qp[2]; q3 = qp[3];
            }
            dh[h] = warp_reduce_sum(fmaf(q0, f0, fmaf(q1, f1, fmaf(q2, f2, q3 * f3))));
        }
        float lb_tot = 0.0f;
        float ub_tot = 0.0f;
        if (lane == 0) {
            const float rad = sp->radius_l2;
            const float mn  = sp->max_norm_l2;
            const float eps = sp->eps_i4_max;
            float sum_awqn = 0.0f;
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const float qn = s_qnorm[m][h];
                const float wh = s_w[m][h];
                const float delta = qn * rad;
                const float lo_r = fmaxf(0.0f, dh[h] - delta);
                const float hi_r = fmaxf(0.0f, fminf(dh[h] + delta, qn * mn));
                if (wh >= 0.0f) {
                    lb_tot = fmaf(wh, lo_r, lb_tot);
                    ub_tot = fmaf(wh, hi_r, ub_tot);
                } else {
                    lb_tot = fmaf(wh, hi_r, lb_tot);
                    ub_tot = fmaf(wh, lo_r, ub_tot);
                }
                sum_awqn = fmaf(fabsf(wh), qn, sum_awqn);
            }
            float slack = fmaf(1e-5f * sum_awqn, mn, 1e-6f);
            if (include_eps_i4) {
                slack = fmaf(sum_awqn, eps, slack);
            }
            if (!isfinite(lb_tot) || !isfinite(ub_tot) || !isfinite(slack)) {
                lb_tot = -INFINITY;
                ub_tot = INFINITY;
            } else {
                lb_tot -= slack;
                ub_tot += slack;
            }
        }
        out_lb = lb_tot;
        out_ub = ub_tot;
    };

    // Pass 1: Determine exact 0-FN skip threshold tau_m per row m.
    if (d_tau_override != nullptr) {
        if (tid < M) {
            const float tv = d_tau_override[tid];
            s_tau[tid] = isfinite(tv) ? tv : -FLT_MAX;
        }
        __syncthreads();
    } else {
        for (int m = 0; m < M; ++m) {
            const int seq_len_m = (d_row_lens != nullptr) ? d_row_lens[m] : (eff_past + m + 1);
            if (topk <= 0 || seq_len_m <= topk || s_q_bad[m] != 0u) {
                if (tid == 0) s_tau[m] = -FLT_MAX;
                __syncthreads();
                continue;
            }
            for (int b = tid; b < kBins11; b += 256) s_lb_hist[b] = 0u;
            if (tid == 0) s_sum_clean = 0u;
            __syncthreads();

            const int full_causal_blks = min(num_blocks, seq_len_m / B_blk);
            for (int b = warp; b < full_causal_blks; b += 8) {
                const SidBlockSummary288* sp = summaries + b;
                const uint32_t fl = sp->flags;
                const uint32_t vc = sp->valid_count;
                const bool meta_ok = ((fl & (kSidFlagVaultedInf | kSidFlagMutableTail)) == 0u) &&
                                     (vc == static_cast<uint32_t>(B_blk)) &&
                                     isfinite(sp->radius_l2) && (sp->radius_l2 >= 0.0f) &&
                                     isfinite(sp->max_norm_l2) && (sp->max_norm_l2 >= 0.0f) &&
                                     isfinite(sp->eps_i4_max) && (sp->eps_i4_max >= 0.0f);
                if (!meta_ok) continue;

                const uint2 raw_c = *reinterpret_cast<const uint2*>(&sp->centroid[d0]);
                const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw_c.x));
                const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw_c.y));
                const bool c_bad = (!isfinite(f01.x) || !isfinite(f01.y) || !isfinite(f23.x) || !isfinite(f23.y));
                if (__ballot_sync(0xFFFFFFFFu, c_bad) != 0u) continue;

                float lb_v = -INFINITY, ub_v = INFINITY;
                eval_bounds_warp(m, sp, f01.x, f01.y, f23.x, f23.y, false, lb_v, ub_v);
                (void)ub_v;
                if (lane == 0 && isfinite(lb_v)) {
                    const uint32_t bin = f32_to_sortable_u32(lb_v) >> 21;
                    atomicAdd(&s_lb_hist[bin], static_cast<uint32_t>(B_blk));
                    atomicAdd(&s_sum_clean, static_cast<uint32_t>(B_blk));
                }
            }
            __syncthreads();

            if (s_sum_clean < static_cast<uint32_t>(topk)) {
                if (tid == 0) s_tau[m] = -FLT_MAX;
                __syncthreads();
                continue;
            }

            const int base_bin = (kBins11 - 1) - tid * 8;
            uint32_t local_sum = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) local_sum += s_lb_hist[base_bin - i];
            uint32_t v = local_sum;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
                if (lane >= off) v += n;
            }
            if (lane == 31) s_warp_tot[warp] = v;
            __syncthreads();

            if (tid == 0) {
                uint32_t acc = 0u;
                for (int w = 0; w < 8; ++w) {
                    const uint32_t tmp = s_warp_tot[w];
                    s_warp_tot[w] = acc;
                    acc += tmp;
                }
            }
            __syncthreads();

            const uint32_t excl_before = s_warp_tot[warp] + (v - local_sum);
            const uint32_t target = static_cast<uint32_t>(topk);
            if (excl_before < target && excl_before + local_sum >= target) {
                uint32_t acc = excl_before;
                int cut = 0;
                for (int i = 0; i < 8; ++i) {
                    const int b = base_bin - i;
                    const uint32_t c = s_lb_hist[b];
                    if (acc + c >= target) {
                        cut = b;
                        break;
                    }
                    acc += c;
                }
                s_tau[m] = sid_hist_bin_lower_bound_f32(cut);
            }
            __syncthreads();
        }
    }

    // Pass 2: Evaluate UB_m(b) and compact active block indices in strictly ascending order.
    for (int base = 0; base < num_blocks; base += 8) {
        const int b = base + warp;
        bool keep = false;
        if (b < num_blocks) {
            const SidBlockSummary288* sp = summaries + b;
            const uint32_t fl = sp->flags;
            const uint32_t vc = sp->valid_count;
            const bool meta_bad = ((fl & (kSidFlagVaultedInf | kSidFlagMutableTail)) != 0u) ||
                                  (vc == 0u) || (vc > static_cast<uint32_t>(B_blk)) ||
                                  !isfinite(sp->radius_l2) || (sp->radius_l2 < 0.0f) ||
                                  !isfinite(sp->max_norm_l2) || (sp->max_norm_l2 < 0.0f) ||
                                  !isfinite(sp->eps_i4_max) || (sp->eps_i4_max < 0.0f);
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            bool blk_bad = meta_bad;
            if (!meta_bad) {
                const uint2 raw_c = *reinterpret_cast<const uint2*>(&sp->centroid[d0]);
                const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw_c.x));
                const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw_c.y));
                f0 = f01.x; f1 = f01.y; f2 = f23.x; f3 = f23.y;
                const bool c_bad = (!isfinite(f0) || !isfinite(f1) || !isfinite(f2) || !isfinite(f3));
                if (__ballot_sync(0xFFFFFFFFu, c_bad) != 0u) blk_bad = true;
            }

            const int blk_start_tok = b * B_blk;
            for (int m = 0; m < M; ++m) {
                const int seq_len_m = (d_row_lens != nullptr) ? d_row_lens[m] : (eff_past + m + 1);
                if (blk_start_tok >= seq_len_m) {
                    if (d_block_ubs != nullptr && lane == 0) {
                        d_block_ubs[static_cast<size_t>(m) * static_cast<size_t>(num_blocks) + b] = -INFINITY;
                    }
                    continue;
                }
                const bool partial_tail = (blk_start_tok + B_blk > seq_len_m) ||
                                          (vc < static_cast<uint32_t>(B_blk));
                float lb_v = -INFINITY, ub_v = INFINITY;
                if (blk_bad || partial_tail || s_q_bad[m] != 0u) {
                    ub_v = INFINITY;
                    if (lane == 0) keep = true;
                } else {
                    eval_bounds_warp(m, sp, f0, f1, f2, f3, false, lb_v, ub_v);
                    (void)lb_v;
                    if (lane == 0 && (!isfinite(ub_v) || ub_v >= s_tau[m])) {
                        keep = true;
                    }
                }
                if (d_block_ubs != nullptr && lane == 0) {
                    d_block_ubs[static_cast<size_t>(m) * static_cast<size_t>(num_blocks) + b] = ub_v;
                }
                if (d_block_ubs == nullptr && __shfl_sync(0xFFFFFFFFu, keep ? 1 : 0, 0) != 0) {
                    break;
                }
            }
        }
        if (lane == 0) s_keep[warp] = keep ? 1u : 0u;
        __syncthreads();

        if (tid == 0) {
            int cur = s_cursor;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (base + w < num_blocks && s_keep[w] != 0u) {
                    if (cur < max_active_blocks) d_active_blocks[cur] = base + w;
                    ++cur;
                }
            }
            s_cursor = cur;
        }
        __syncthreads();
    }

    if (tid == 0) *d_active_count = s_cursor;
}

void launch_dsa_idx_score_sid_skip_stage1(
    const float* iq,
    const float* iw_scaled,
    const SidBlockSummary288* summaries,
    int32_t* d_active_blocks,
    int32_t* d_active_count,
    int max_active_blocks,
    int num_blocks,
    int B_blk,
    int past_len,
    int M,
    int topk,
    cudaStream_t stream,
    const int32_t* d_past_len,
    const int32_t* d_early_stop,
    const int32_t* d_row_lens,
    const float* d_tau_override,
    bool include_eps_i4,
    float* d_block_ubs)
{
    if (!iq || !iw_scaled || !summaries || !d_active_blocks || !d_active_count || max_active_blocks <= 0) {
        return;
    }
    dsa_idx_score_sid_skip_stage1_kernel<<<1, 256, 0, stream>>>(
        iq, iw_scaled, summaries, d_active_blocks, d_active_count,
        max_active_blocks, num_blocks, B_blk, past_len, M, topk,
        d_past_len, d_early_stop, d_row_lens, d_tau_override, include_eps_i4, d_block_ubs);
}

// Helper: fills d_scores_out[m, 0..seq_len_m) with -FLT_MAX when Stage-1 pruned blocks (skips on full-scan fallback).
__global__ __launch_bounds__(256)
void dsa_idx_sid_fill_neg_inf_kernel(
    float* __restrict__ scores,
    size_t score_stride,
    const int32_t* __restrict__ d_active_count,
    int max_active_blocks,
    int num_blocks,
    int past_len,
    int M,
    const int32_t* __restrict__ d_past_len,
    const int32_t* __restrict__ d_early_stop,
    const int32_t* __restrict__ d_row_lens)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int ac = (d_active_count != nullptr) ? *d_active_count : 0;
    if (ac <= 0 || ac > max_active_blocks || ac >= num_blocks) return;

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = (d_row_lens != nullptr) ? d_row_lens[m] : (eff_past + m + 1);
    float* dst = scores + static_cast<size_t>(m) * score_stride;
    const int step = static_cast<int>(gridDim.x) * 256;
    for (int j = static_cast<int>(blockIdx.x) * 256 + threadIdx.x; j < seq_len; j += step) {
        dst[j] = -FLT_MAX;
    }
}

// Stage-2 SID-Cache WHT-128 INT4 Active-Block Scorer.
// Scores ONLY blocks in d_active_blocks[0..*d_active_count) into existing d_scores_out.
// Fails closed to full causal block scan if *d_active_count <= 0 or > max_active_blocks.
__global__ __launch_bounds__(256)
void dsa_idx_score_sid_skip_i4_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    const int32_t* __restrict__ d_active_blocks,
    const int32_t* __restrict__ d_active_count,
    int max_active_blocks,
    int num_blocks,
    int B_blk,
    float* __restrict__ d_scores_out,
    size_t score_stride,
    int past_len,
    int M,
    int idx_h,
    int topk,
    const int32_t* __restrict__ d_past_len,
    const int32_t* __restrict__ d_early_stop,
    const int32_t* __restrict__ d_row_lens)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    (void)topk;
    constexpr int D = 128;
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || idx_h <= 0 || idx_h > 8 || B_blk <= 0 || num_blocks <= 0) return;

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = (d_row_lens != nullptr) ? d_row_lens[m] : (eff_past + m + 1);
    if (seq_len <= 0) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;
    const int g_off = 64 + (lane >> 3) * 2;

    __shared__ alignas(16) float s_q[8][D];
    __shared__ float s_w[8];

    const int q_elems = idx_h * D;
    const float* q_src = iq + static_cast<size_t>(m) * static_cast<size_t>(q_elems);
    for (int i = tid; i < q_elems; i += 256) {
        const int h = i / D;
        const int d = i - h * D;
        s_q[h][d] = q_src[i];
    }
    if (tid < idx_h) {
        s_w[tid] = iw_scaled[static_cast<size_t>(m) * static_cast<size_t>(idx_h) + tid];
    }
    __syncthreads();

    const int ac = (d_active_blocks != nullptr && d_active_count != nullptr) ? *d_active_count : 0;
    const bool full_scan = (ac <= 0 || ac > max_active_blocks);
    const int n_work = full_scan ? num_blocks : ac;
    const size_t row_bytes = dsa_idx_k_row_bytes_i4(D);
    float* dst = d_scores_out + static_cast<size_t>(m) * score_stride;

    for (int bi = static_cast<int>(blockIdx.x); bi < n_work; bi += static_cast<int>(gridDim.x)) {
        const int blk = full_scan ? bi : d_active_blocks[bi];
        if (blk < 0 || blk >= num_blocks) continue;
        const int j_lo = blk * B_blk;
        if (j_lo >= seq_len) continue;
        const int j_hi = min(j_lo + B_blk, seq_len);

        for (int j = j_lo + warp; j < j_hi; j += 8) {
            const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
            uint16_t packed, h_sc;
            dev_memcpy(&packed, k_row + lane * 2, sizeof(uint16_t));
            dev_memcpy(&h_sc, k_row + g_off, sizeof(uint16_t));
            const float g_sc = nc_fp16_bits_to_f32(h_sc);
            const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
            const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
            const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
            const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;

            float total = 0.0f;
            for (int h = 0; h < idx_h; ++h) {
                const float4 qh = *reinterpret_cast<const float4*>(&s_q[h][d0]);
                const float dot = warp_reduce_sum(fmaf(qh.x, k0, fmaf(qh.y, k1, fmaf(qh.z, k2, qh.w * k3))));
                if (lane == 0) {
                    total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
                }
            }
            if (lane == 0) {
                dst[static_cast<size_t>(j)] = total;
            }
        }
    }
}

void launch_dsa_idx_score_sid_skip_i4(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    const int32_t* d_active_blocks,
    const int32_t* d_active_count,
    int max_active_blocks,
    int num_blocks,
    int B_blk,
    float* d_scores_out,
    size_t score_stride,
    int past_len,
    int M,
    int idx_h,
    int topk,
    cudaStream_t stream,
    const int32_t* d_past_len,
    const int32_t* d_early_stop,
    const int32_t* d_row_lens,
    bool clear_skipped_to_neg_inf)
{
    if (!iq || !iw_scaled || !idx_k_cache_bytes || !d_scores_out ||
        M <= 0 || num_blocks <= 0 || B_blk <= 0 || idx_h <= 0 || idx_h > 8) {
        return;
    }
    if (clear_skipped_to_neg_inf) {
        const int fill_x = std::max(1, std::min(512, (static_cast<int>(score_stride) + 255) / 256));
        dsa_idx_sid_fill_neg_inf_kernel<<<dim3(fill_x, M), 256, 0, stream>>>(
            d_scores_out, score_stride, d_active_count, max_active_blocks, num_blocks,
            past_len, M, d_past_len, d_early_stop, d_row_lens);
    }
    const int grid_x = std::max(1, std::min(512, num_blocks));
    dsa_idx_score_sid_skip_i4_kernel<<<dim3(grid_x, M), 256, 0, stream>>>(
        iq, iw_scaled, idx_k_cache_bytes, d_active_blocks, d_active_count,
        max_active_blocks, num_blocks, B_blk, d_scores_out, score_stride,
        past_len, M, idx_h, topk, d_past_len, d_early_stop, d_row_lens);
}

// Wave-6: DSA 0-Plateau Dynamic Positive-Support Top-K Truncation kernel.
// Graph-safe, zero-sync, 1 CTA per query row m.
// Shared memory layout: int32_t s_pos[topk] + uint8_t s_keep[topk].
// s_keep codes: 0 = invalid (discard), 1 = valid with score <= 0 (pad-only for k_floor),
//               2 = must-keep (sink pos<4, recent pos>=seq_len-128, or indexer score>0.0f).
__global__ void dsa_dynamic_pos_topk_truncate_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_k_cache_bytes,
    int32_t* __restrict__ d_topk_idx,
    int32_t* __restrict__ d_topk_counts,
    const int32_t* __restrict__ d_past_len,
    int past_len, int M, int idx_h, int idx_d, int topk,
    int k_min, bool idx_int4,
    const int32_t* __restrict__ d_early_stop)
{
    if (d_early_stop != nullptr && *d_early_stop != 0) return;
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M || topk <= 0) return;

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len = eff_past + m + 1;
    // Dense mode does not use d_topk_idx; leave d_topk_counts untouched.
    if (seq_len <= topk) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t* row_idx = d_topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk);
    const int raw_cnt = (d_topk_counts != nullptr) ? d_topk_counts[m] : topk;
    const int cnt = (raw_cnt < 0) ? 0 : ((raw_cnt > topk) ? topk : raw_cnt);
    if (cnt <= 0) {
        for (int j = tid; j < topk; j += 256) row_idx[j] = -1;
        if (tid == 0 && d_topk_counts != nullptr) d_topk_counts[m] = 0;
        return;
    }

    extern __shared__ uint8_t smem_raw[];
    int32_t* s_pos = reinterpret_cast<int32_t*>(smem_raw);
    uint8_t* s_keep = smem_raw + static_cast<size_t>(topk) * sizeof(int32_t);

    for (int j = tid; j < cnt; j += 256) {
        s_pos[j] = row_idx[j];
    }
    __syncthreads();

    const int sink_end = 4;
    const int recent_start = (seq_len > 128) ? (seq_len - 128) : 0;
    const float* q_m = iq + static_cast<size_t>(m) * static_cast<size_t>(idx_h) * static_cast<size_t>(idx_d);
    const float* w_m = iw_scaled + static_cast<size_t>(m) * static_cast<size_t>(idx_h);
    const size_t row_bytes = idx_int4 ? dsa_idx_k_row_bytes_i4(idx_d) : dsa_idx_k_row_bytes(idx_d);

    for (int j = warp; j < cnt; j += 8) {
        const int p = s_pos[j];
        if (p < 0 || p >= seq_len) {
            if (lane == 0) s_keep[j] = 0;
            continue;
        }
        if (p < sink_end || p >= recent_start) {
            if (lane == 0) s_keep[j] = 2;
            continue;
        }
        const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(p) * row_bytes;
        float total = 0.0f;
        if (idx_int4 && idx_d == 128) {
            const int d0 = lane * 4;
            const int g_off = 64 + (lane >> 3) * 2;
            uint16_t packed, h_sc;
            dev_memcpy(&packed, k_row + lane * 2, sizeof(uint16_t));
            dev_memcpy(&h_sc, k_row + g_off, sizeof(uint16_t));
            const float g_sc = nc_fp16_bits_to_f32(h_sc);
            const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
            const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
            const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
            const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;
            for (int h = 0; h < idx_h; ++h) {
                const float4 qh = *reinterpret_cast<const float4*>(q_m + static_cast<size_t>(h) * 128 + d0);
                float dot = warp_reduce_sum(fmaf(qh.x, k0, fmaf(qh.y, k1, fmaf(qh.z, k2, qh.w * k3))));
                if (lane == 0) total = fmaf(w_m[h], fmaxf(0.0f, dot), total);
            }
        } else {
            float k_scale;
            dev_memcpy(&k_scale, k_row + idx_d, sizeof(float));
            for (int h = 0; h < idx_h; ++h) {
                const float* q_h = q_m + static_cast<size_t>(h) * static_cast<size_t>(idx_d);
                float dot = 0.0f;
                for (int d = lane; d < idx_d; d += 32) {
                    dot = fmaf(q_h[d], nemochonk_fp8_e4m3fn_to_f32(k_row[d]), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) total = fmaf(w_m[h], fmaxf(0.0f, dot * k_scale), total);
            }
        }
        if (lane == 0) s_keep[j] = (total > 0.0f) ? 2 : 1;
    }
    __syncthreads();

    __shared__ int s_final_w;
    if (tid == 0) {
        const int cap = (topk < seq_len) ? topk : seq_len;
        const int k_floor = (k_min < cap) ? k_min : cap;
        int w = 0;
        for (int j = 0; j < cnt; ++j) {
            if (s_keep[j] == 2) {
                row_idx[w++] = s_pos[j];
            }
        }
        if (w < k_floor) {
            for (int j = 0; j < cnt && w < k_floor; ++j) {
                if (s_keep[j] == 1) {
                    row_idx[w++] = s_pos[j];
                }
            }
        }
        s_final_w = w;
        if (d_topk_counts != nullptr) {
            d_topk_counts[m] = w;
        }
    }
    __syncthreads();

    for (int j = s_final_w + tid; j < topk; j += 256) {
        row_idx[j] = -1;
    }
}

void launch_dsa_dynamic_pos_topk_truncate(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int past_len, int M, int idx_h, int idx_d, int topk,
    int k_min, bool idx_int4,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (M <= 0 || topk <= 0 || topk > 8192 || idx_h <= 0 || idx_d <= 0) return;
    if (iq == nullptr || iw_scaled == nullptr || idx_k_cache_bytes == nullptr || d_topk_idx == nullptr) return;
    const int clamped_k_min = std::clamp(k_min, 64, 2048);
    const size_t smem_bytes = static_cast<size_t>(topk) * (sizeof(int32_t) + sizeof(uint8_t));
    dsa_dynamic_pos_topk_truncate_kernel<<<M, 256, smem_bytes, stream>>>(
        iq, iw_scaled, idx_k_cache_bytes,
        d_topk_idx, d_topk_counts,
        d_past_len, past_len, M, idx_h, idx_d, topk,
        clamped_k_min, idx_int4, d_early_stop);
}

void launch_dsa_sparse_mqa_fp8_dpos(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    const int32_t* d_past_len, int mqa_splits,
    int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream,
    int M,
    const int32_t* d_early_stop,
    const float* d_head_alpha,
    const int32_t* d_row_lens,
    const int32_t* d_prefix_lens,
    const int32_t* d_slot_phys_base,
    int kv_row_cap)
{
    if (M <= 0 || n_heads <= 0 || D <= 0) return;
    if (D == 256) {
        const int q_groups = (n_heads + 15) / 16;
        const int max_s_for_m = (M <= DSA_FAST_MAX_M) ? std::max(1, DSA_FAST_MAX_SPLITS / M) : 1;
        const int want_s = (n_heads <= DSA_FAST_MAX_HEADS && M <= DSA_FAST_MAX_M)
            ? std::clamp(mqa_splits, 1, max_s_for_m)
            : 1;
        DsaFastScratch* fast_sc = (want_s > 1) ? get_dsa_fast_scratch(stream) : nullptr;
        if (fast_sc != nullptr && want_s > 1) {
            dsa_sparse_mqa_fp8_d256_kvreuse_kernel<true><<<dim3(M, q_groups, want_s), 256, 0, stream>>>(
                q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                fast_sc->split_m, fast_sc->split_l, fast_sc->split_o,
                0, M, n_heads, topk_cap, scale, want_s, d_past_len, d_early_stop, d_head_alpha,
                d_row_lens, d_prefix_lens, d_slot_phys_base, kv_row_cap);
            dsa_mqa_split_reduce_d256_kernel<<<dim3(M, n_heads), 256, 0, stream>>>(
                fast_sc->split_m, fast_sc->split_l, fast_sc->split_o, out_f32,
                M, n_heads, want_s, d_early_stop);
        } else {
            dsa_sparse_mqa_fp8_d256_kvreuse_kernel<false><<<dim3(M, q_groups, 1), 256, 0, stream>>>(
                q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                nullptr, nullptr, nullptr,
                0, M, n_heads, topk_cap, scale, 1, d_past_len, d_early_stop, d_head_alpha,
                d_row_lens, d_prefix_lens, d_slot_phys_base, kv_row_cap);
        }
    } else {
        const dim3 grid(M, n_heads);
        dsa_sparse_mqa_fp8_general_kernel<<<grid, 256, 0, stream>>>(
            q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
            0, M, n_heads, D, topk_cap, scale, d_past_len, d_early_stop, d_head_alpha,
            d_row_lens, d_prefix_lens, d_slot_phys_base, kv_row_cap);
    }
}

void launch_dsa_sparse_mqa_k4v2_dpos(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    const int32_t* d_past_len, int mqa_splits,
    int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream,
    int M,
    const int32_t* d_early_stop,
    const float* d_head_alpha,
    bool eden_unbiased,
    uint32_t layer_idx,
    const int32_t* d_row_lens,
    const int32_t* d_prefix_lens,
    const int32_t* d_slot_phys_base,
    int kv_row_cap)
{
    if (M <= 0 || n_heads <= 0 || D <= 0) return;
    if (D == 256) {
        const int q_groups = (n_heads + 15) / 16;
        const int max_s_for_m = (M <= DSA_FAST_MAX_M) ? std::max(1, DSA_FAST_MAX_SPLITS / M) : 1;
        const int want_s = (n_heads <= DSA_FAST_MAX_HEADS && M <= DSA_FAST_MAX_M)
            ? std::clamp(mqa_splits, 1, max_s_for_m)
            : 1;
        DsaFastScratch* fast_sc = (want_s > 1) ? get_dsa_fast_scratch(stream) : nullptr;
        if (eden_unbiased) {
            if (fast_sc != nullptr && want_s > 1) {
#if NEFON_HAS_DSA_MQA_FA2 && defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
                static const bool use_mqa_wmma = []() {
                    const char* s = hf::env::get("NEFON_DSA_MQA_WMMA");
                    return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
                }();
                static const bool use_mqa_h32 = []() {
                    const char* s = hf::env::get("NEFON_DSA_MQA_H32");
                    return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
                }();
                const int wmma_min_m = get_dsa_mqa_wmma_min_m();
                if (use_mqa_wmma && use_mqa_h32 && n_heads > 16 && n_heads <= 32 &&
                    M >= wmma_min_m && (M * want_s) <= DSA_FAST_MAX_SPLITS &&
                    nefon_gpu_supports_tensor_f16()) {
                    dsa_sparse_mqa_k4v2_eden_d256_wmma_fa2_h32_splitk_kernel<<<dim3(M, 1, want_s), 256, 0, stream>>>(
                        q_in, kv_cache_bytes, d_topk_idx, d_topk_counts,
                        fast_sc->split_m, fast_sc->split_l, fast_sc->split_o,
                        0, M, n_heads, topk_cap, scale, want_s, layer_idx, d_past_len, d_early_stop, d_head_alpha,
                        d_row_lens, d_prefix_lens, d_slot_phys_base, kv_row_cap);
                    dsa_mqa_split_reduce_eden_d256_kernel<<<dim3(M, n_heads), 32, 0, stream>>>(
                        fast_sc->split_m, fast_sc->split_l, fast_sc->split_o, out_f32,
                        M, n_heads, want_s, layer_idx, d_early_stop);
                    return;
                }
#endif
                dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel<true><<<dim3(M, q_groups, want_s), 256, 0, stream>>>(
                    q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                    fast_sc->split_m, fast_sc->split_l, fast_sc->split_o,
                    0, M, n_heads, topk_cap, scale, want_s, layer_idx, d_past_len, d_early_stop, d_head_alpha,
                    d_row_lens, d_prefix_lens, d_slot_phys_base, kv_row_cap);
                dsa_mqa_split_reduce_d256_kernel<<<dim3(M, n_heads), 256, 0, stream>>>(
                    fast_sc->split_m, fast_sc->split_l, fast_sc->split_o, out_f32,
                    M, n_heads, want_s, d_early_stop);
            } else {
#if NEFON_HAS_DSA_MQA_FA2
                static const bool use_mqa_wmma = []() {
                    const char* s = hf::env::get("NEFON_DSA_MQA_WMMA");
                    return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
                }();
                if (use_mqa_wmma && M >= 16 && nefon_gpu_supports_tensor_f16()) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
                    static const bool use_mqa_h32 = []() {
                        const char* s = hf::env::get("NEFON_DSA_MQA_H32");
                        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
                    }();
                    if (use_mqa_h32 && n_heads > 16 && n_heads <= 32 && M >= 48) {
                        dsa_sparse_mqa_k4v2_eden_d256_wmma_fa2_h32_kernel<<<dim3(M, 1), 256, 0, stream>>>(
                            q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                            0, M, n_heads, topk_cap, scale, layer_idx, d_past_len, d_early_stop, d_head_alpha,
                            d_row_lens, d_prefix_lens, d_slot_phys_base, kv_row_cap);
                    } else
#endif
                    {
                        dsa_sparse_mqa_k4v2_eden_d256_wmma_fa2_kernel<<<dim3(M, q_groups), 256, 0, stream>>>(
                            q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                            0, M, n_heads, topk_cap, scale, layer_idx, d_past_len, d_early_stop, d_head_alpha,
                            d_row_lens, d_prefix_lens, d_slot_phys_base, kv_row_cap);
                    }
                } else
#endif
                {
                    dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel<false><<<dim3(M, q_groups, 1), 256, 0, stream>>>(
                        q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                        nullptr, nullptr, nullptr,
                        0, M, n_heads, topk_cap, scale, 1, layer_idx, d_past_len, d_early_stop, d_head_alpha,
                        d_row_lens, d_prefix_lens, d_slot_phys_base, kv_row_cap);
                }
            }
            return;
        }
        if (fast_sc != nullptr && want_s > 1) {
            dsa_sparse_mqa_k4v2_d256_kvreuse_kernel<true><<<dim3(M, q_groups, want_s), 256, 0, stream>>>(
                q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                fast_sc->split_m, fast_sc->split_l, fast_sc->split_o,
                0, M, n_heads, topk_cap, scale, want_s, d_past_len, d_early_stop, d_head_alpha,
                d_row_lens, d_prefix_lens, d_slot_phys_base, kv_row_cap);
            dsa_mqa_split_reduce_d256_kernel<<<dim3(M, n_heads), 256, 0, stream>>>(
                fast_sc->split_m, fast_sc->split_l, fast_sc->split_o, out_f32,
                M, n_heads, want_s, d_early_stop);
        } else {
#if NEFON_HAS_DSA_MQA_FA2
            static const bool use_mqa_wmma = []() {
                const char* s = hf::env::get("NEFON_DSA_MQA_WMMA");
                return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
            }();
            if (use_mqa_wmma && M >= 16 && nefon_gpu_supports_tensor_f16()) {
                dsa_sparse_mqa_k4v2_d256_wmma_fa2_kernel<<<dim3(M, q_groups), 256, 0, stream>>>(
                    q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                    0, M, n_heads, topk_cap, scale, d_past_len, d_head_alpha,
                    d_row_lens, d_prefix_lens, d_slot_phys_base, kv_row_cap);
            } else
#endif
            {
                dsa_sparse_mqa_k4v2_d256_kvreuse_kernel<false><<<dim3(M, q_groups, 1), 256, 0, stream>>>(
                    q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
                    nullptr, nullptr, nullptr,
                    0, M, n_heads, topk_cap, scale, 1, d_past_len, d_early_stop, d_head_alpha,
                    d_row_lens, d_prefix_lens, d_slot_phys_base, kv_row_cap);
            }
        }
    } else {
        const dim3 grid(M, n_heads);
        dsa_sparse_mqa_k4v2_general_kernel<<<grid, 256, 0, stream>>>(
            q_in, kv_cache_bytes, d_topk_idx, d_topk_counts, out_f32,
            0, M, n_heads, D, topk_cap, scale, d_past_len, d_early_stop, d_head_alpha,
            d_row_lens, d_prefix_lens, d_slot_phys_base, kv_row_cap);
    }
}

// ============================================================================
// Wave-29 Workstream B: NEFON_DSA_STRIDE_KV (0|2|3) + StrideMTP-ZeroPCIe Launchers
// ============================================================================

void launch_dsa_stride_gather_k4v2(
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    uint8_t* d_workset_kv,
    int topk_cap,
    int past_len,
    cudaStream_t stream,
    const int32_t* d_past_len,
    const int32_t* d_need_refresh,
    const int32_t* d_early_stop,
    const int32_t* d_prefix_lens,
    const int32_t* d_slot_phys_base,
    int kv_row_cap,
    int32_t* d_anchor_count_out)
{
    if (topk_cap <= 0 || kv_cache_bytes == nullptr || d_workset_kv == nullptr) {
        return;
    }
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(kv_cache_bytes) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(d_workset_kv) & 15u) == 0u);
    if (aligned16) {
        const int blocks = std::max(1, (topk_cap + 15) / 16);
        dsa_stride_gather_k4v2_u4_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(kv_cache_bytes),
            d_topk_idx, d_topk_counts,
            reinterpret_cast<uint4*>(d_workset_kv),
            topk_cap, past_len, d_past_len, d_need_refresh, d_early_stop,
            d_prefix_lens, d_slot_phys_base, kv_row_cap, d_anchor_count_out);
    } else {
        const int blocks = std::max(1, (topk_cap + 7) / 8);
        dsa_stride_gather_k4v2_scalar_kernel<<<blocks, 256, 0, stream>>>(
            kv_cache_bytes, d_topk_idx, d_topk_counts, d_workset_kv,
            topk_cap, past_len, d_past_len, d_need_refresh, d_early_stop,
            d_prefix_lens, d_slot_phys_base, kv_row_cap, d_anchor_count_out);
    }
}

void launch_dsa_stride_cosine_gate(
    const float* q_t,
    float* q_anchor,
    int dim,
    const int32_t* d_past_len,
    int past_len,
    int32_t* d_anchor_pos,
    int stride,
    float cos_tau,
    int32_t* d_need_refresh,
    cudaStream_t stream,
    bool update_anchor_on_refresh,
    const int32_t* d_early_stop,
    int idx_heads,
    float* d_cos_out)
{
    if (d_need_refresh == nullptr && d_cos_out == nullptr &&
        !(update_anchor_on_refresh && (q_anchor != nullptr || d_anchor_pos != nullptr))) {
        return;
    }
    const bool vec4_ok = (dim > 0) && (idx_heads > 0) && ((dim & 3) == 0) &&
                         (q_t != nullptr) && (q_anchor != nullptr) &&
                         ((reinterpret_cast<uintptr_t>(q_t) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(q_anchor) & 15u) == 0u);
    if (vec4_ok) {
        dsa_stride_cosine_gate_vec4_kernel<<<1, 32, 0, stream>>>(
            q_t, q_anchor, dim, d_past_len, past_len, d_anchor_pos,
            stride, cos_tau, d_need_refresh, update_anchor_on_refresh,
            d_early_stop, idx_heads, d_cos_out);
    } else {
        dsa_stride_cosine_gate_scalar_kernel<<<1, 32, 0, stream>>>(
            q_t, q_anchor, dim, d_past_len, past_len, d_anchor_pos,
            stride, cos_tau, d_need_refresh, update_anchor_on_refresh,
            d_early_stop, idx_heads, d_cos_out);
    }
}

void launch_dsa_sparse_mqa_k4v2_stride_reuse(
    const float* q_in,
    const uint8_t* d_workset_kv,
    const uint8_t* d_recent_kv,
    const int32_t* d_anchor_count,
    const int32_t* d_anchor_pos,
    float* out_f32,
    const int32_t* d_past_len,
    int past_len,
    int mqa_splits,
    int M,
    int n_heads,
    int D,
    int anchor_cap,
    int max_recent,
    float scale,
    cudaStream_t stream,
    const int32_t* d_early_stop,
    const float* d_head_alpha,
    bool eden_unbiased,
    uint32_t layer_idx,
    const int32_t* d_row_lens,
    const int32_t* d_recent_count,
    const int32_t* d_anchor_topk_idx)
{
    if (M <= 0 || n_heads <= 0 || D <= 0 || q_in == nullptr || out_f32 == nullptr || d_workset_kv == nullptr) {
        return;
    }
    const int safe_anchor_cap = (anchor_cap > 0) ? anchor_cap : 0;
    const int safe_max_recent = (max_recent > 0) ? max_recent : 0;
    const size_t row_bytes = (D == 256) ? static_cast<size_t>(kDsaStrideK4V2RowBytes) : dsa_kv_row_bytes_k4v2(D);
    const uint8_t* eff_recent = (d_recent_kv != nullptr)
        ? d_recent_kv
        : ((safe_max_recent > 0)
            ? (d_workset_kv + static_cast<size_t>(safe_anchor_cap) * row_bytes)
            : d_workset_kv);

    if (D == 256 &&
        ((reinterpret_cast<uintptr_t>(d_workset_kv) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(eff_recent) & 3u) == 0u)) {
        const int q_groups = (n_heads + 15) / 16;
        const int max_s_for_m = (M <= DSA_FAST_MAX_M) ? std::max(1, DSA_FAST_MAX_SPLITS / M) : 1;
        const int want_s = (n_heads <= DSA_FAST_MAX_HEADS && M <= DSA_FAST_MAX_M)
            ? std::clamp(mqa_splits, 1, max_s_for_m)
            : 1;
        DsaFastScratch* fast_sc = (want_s > 1) ? get_dsa_fast_scratch(stream) : nullptr;
        if (eden_unbiased) {
            if (fast_sc != nullptr && want_s > 1) {
                dsa_sparse_mqa_k4v2_eden_d256_stride_reuse_kernel<true><<<dim3(M, q_groups, want_s), 256, 0, stream>>>(
                    q_in, d_workset_kv, eff_recent, d_anchor_count, d_anchor_pos,
                    d_recent_count, d_anchor_topk_idx, out_f32,
                    fast_sc->split_m, fast_sc->split_l, fast_sc->split_o,
                    past_len, M, n_heads, safe_anchor_cap, safe_max_recent, scale, want_s,
                    layer_idx, d_past_len, d_early_stop, d_head_alpha, d_row_lens);
                dsa_mqa_split_reduce_eden_d256_kernel<<<dim3(M, n_heads), 32, 0, stream>>>(
                    fast_sc->split_m, fast_sc->split_l, fast_sc->split_o, out_f32,
                    M, n_heads, want_s, layer_idx, d_early_stop);
            } else {
                dsa_sparse_mqa_k4v2_eden_d256_stride_reuse_kernel<false><<<dim3(M, q_groups, 1), 256, 0, stream>>>(
                    q_in, d_workset_kv, eff_recent, d_anchor_count, d_anchor_pos,
                    d_recent_count, d_anchor_topk_idx, out_f32,
                    nullptr, nullptr, nullptr,
                    past_len, M, n_heads, safe_anchor_cap, safe_max_recent, scale, 1,
                    layer_idx, d_past_len, d_early_stop, d_head_alpha, d_row_lens);
            }
            return;
        }
        if (fast_sc != nullptr && want_s > 1) {
            dsa_sparse_mqa_k4v2_d256_stride_reuse_kernel<true><<<dim3(M, q_groups, want_s), 256, 0, stream>>>(
                q_in, d_workset_kv, eff_recent, d_anchor_count, d_anchor_pos,
                d_recent_count, d_anchor_topk_idx, out_f32,
                fast_sc->split_m, fast_sc->split_l, fast_sc->split_o,
                past_len, M, n_heads, safe_anchor_cap, safe_max_recent, scale, want_s,
                d_past_len, d_early_stop, d_head_alpha, d_row_lens);
            dsa_mqa_split_reduce_d256_kernel<<<dim3(M, n_heads), 256, 0, stream>>>(
                fast_sc->split_m, fast_sc->split_l, fast_sc->split_o, out_f32,
                M, n_heads, want_s, d_early_stop);
        } else {
            dsa_sparse_mqa_k4v2_d256_stride_reuse_kernel<false><<<dim3(M, q_groups, 1), 256, 0, stream>>>(
                q_in, d_workset_kv, eff_recent, d_anchor_count, d_anchor_pos,
                d_recent_count, d_anchor_topk_idx, out_f32,
                nullptr, nullptr, nullptr,
                past_len, M, n_heads, safe_anchor_cap, safe_max_recent, scale, 1,
                d_past_len, d_early_stop, d_head_alpha, d_row_lens);
        }
    } else {
        const dim3 grid(M, n_heads);
        dsa_sparse_mqa_k4v2_stride_reuse_general_kernel<<<grid, 256, 0, stream>>>(
            q_in, d_workset_kv, eff_recent, d_anchor_count, d_anchor_pos,
            d_recent_count, d_anchor_topk_idx, out_f32,
            past_len, M, n_heads, D, safe_anchor_cap, safe_max_recent, scale,
            d_past_len, d_early_stop, d_head_alpha, d_row_lens);
    }
}

// ============================================================================
// 4b. Portable GPU Sampler & Lossless Speculative Verification (CUDA + HIP)
// ============================================================================

namespace {

static constexpr int SAMPLER_MAX_M    = 17;
static constexpr int SAMPLER_NUM_BLKS = 64;
static constexpr int SAMPLER_MAX_BINS = 2048;

struct SamplerRowMeta {
    float    row_max;
    float    row_z_full;
    int32_t  row_argmax;
    float    draft_exp;

    uint32_t minp_key;
    uint32_t cut_prefix;
    uint32_t cut_mask;

    int32_t  rem_k;
    float    z_topk;
    uint32_t cut_key_k;
    int32_t  tie_allow_k;
    uint32_t eq_cnt_k;

    float    rem_sum;
    uint32_t gt_cnt_p;
    uint32_t cut_key_p;
    int32_t  tie_allow_p;
    uint32_t eq_cnt_p;

    uint32_t final_cut_key;
    int32_t  final_tie_max_v;
};

struct SamplerGpuScratch {
    int       device_id = -1;
    void*     base      = nullptr;
    float*    blk_max   = nullptr; // [MAX_M * NUM_BLKS]
    float*    blk_sum   = nullptr; // [MAX_M * NUM_BLKS]
    int32_t*  blk_idx   = nullptr; // [MAX_M * NUM_BLKS]
    float*    blk_g_all = nullptr; // [MAX_M * NUM_BLKS]
    int32_t*  blk_t_all = nullptr; // [MAX_M * NUM_BLKS]
    float*    blk_g_ex  = nullptr; // [MAX_M * NUM_BLKS]
    int32_t*  blk_t_ex  = nullptr; // [MAX_M * NUM_BLKS]
    uint32_t* hist_cnt  = nullptr; // [MAX_M * MAX_BINS]
    float*    hist_sum  = nullptr; // [MAX_M * MAX_BINS]
    SamplerRowMeta* meta = nullptr; // [MAX_M]
};

SamplerGpuScratch* get_sampler_gpu_scratch() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    static std::mutex mtx;
    static std::vector<SamplerGpuScratch> per_dev;
    std::lock_guard<std::mutex> lk(mtx);
    for (auto& sc : per_dev) {
        if (sc.device_id == dev) return sc.base ? &sc : nullptr;
    }
    per_dev.push_back(SamplerGpuScratch{});
    SamplerGpuScratch& sc = per_dev.back();
    sc.device_id = dev;

    auto align256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
    const size_t blk_n   = size_t(SAMPLER_MAX_M) * size_t(SAMPLER_NUM_BLKS);
    const size_t bin_n   = size_t(SAMPLER_MAX_M) * size_t(SAMPLER_MAX_BINS);
    const size_t sz_f    = align256(blk_n * sizeof(float));
    const size_t sz_i    = align256(blk_n * sizeof(int32_t));
    const size_t sz_hc   = align256(bin_n * sizeof(uint32_t));
    const size_t sz_hs   = align256(bin_n * sizeof(float));
    const size_t sz_meta = align256(size_t(SAMPLER_MAX_M) * sizeof(SamplerRowMeta));
    const size_t total   = sz_f * 4 + sz_i * 3 + sz_hc + sz_hs + sz_meta;

    void* ptr = nullptr;
    if (cudaMalloc(&ptr, total) != cudaSuccess || ptr == nullptr) {
        (void)cudaGetLastError();
        return nullptr;
    }
    uint8_t* p = static_cast<uint8_t*>(ptr);
    sc.blk_max   = reinterpret_cast<float*>(p);          p += sz_f;
    sc.blk_sum   = reinterpret_cast<float*>(p);          p += sz_f;
    sc.blk_g_all = reinterpret_cast<float*>(p);          p += sz_f;
    sc.blk_g_ex  = reinterpret_cast<float*>(p);          p += sz_f;
    sc.blk_idx   = reinterpret_cast<int32_t*>(p);        p += sz_i;
    sc.blk_t_all = reinterpret_cast<int32_t*>(p);        p += sz_i;
    sc.blk_t_ex  = reinterpret_cast<int32_t*>(p);        p += sz_i;
    sc.hist_cnt  = reinterpret_cast<uint32_t*>(p);       p += sz_hc;
    sc.hist_sum  = reinterpret_cast<float*>(p);          p += sz_hs;
    sc.meta      = reinterpret_cast<SamplerRowMeta*>(p);
    (void)cudaMemset(sc.hist_cnt, 0, sz_hc);
    (void)cudaMemset(sc.hist_sum, 0, sz_hs);
    sc.base = ptr;
    return &sc;
}

__device__ __forceinline__ float sortable_u32_to_f32(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    return bitcast_u32_f32(u);
}

__device__ __forceinline__ uint64_t sampler_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float sampler_hash_u01(uint64_t seed, int m, uint32_t tag) {
    const uint64_t h = sampler_splitmix64(
        seed ^ (static_cast<uint64_t>(m + 1) * kSamplerRowMix) ^
        (static_cast<uint64_t>(tag) * 0x94d049bb133111ebULL));
    // Strict open interval (0, 1) with full 32-bit tail precision
    return (static_cast<float>(static_cast<uint32_t>(h)) + 0.5f) * 2.3283064365386963e-10f;
}

__device__ __forceinline__ float sampler_hash_gumbel(uint64_t seed, int m, uint32_t v) {
    const float vu = sampler_hash_u01(seed, m, v);
    // E = -log(1 - vu) ~ Exp(1), exact in upper tail (small vu -> small E -> large Gumbel!)
    const float e = (vu < 1e-4f)
        ? (vu + 0.5f * vu * vu)
        : ((vu < 0.5f) ? (-log1pf(-vu)) : (-__logf(1.0f - vu)));
    return -__logf(e);
}

__global__ __launch_bounds__(256)
void sampler_apply_bias_kernel(
    float* __restrict__ logits,
    int M, int V,
    const int32_t* __restrict__ bias_ids,
    const float* __restrict__ bias_vals,
    int n_bias)
{
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= n_bias) return;
    const int32_t tok = bias_ids[i];
    if (tok >= 0 && tok < V) {
        const float b = bias_vals[i];
        float& dst = logits[static_cast<size_t>(m) * static_cast<size_t>(V) + tok];
        // Hard-ban sentinel (<= -1e29f, e.g. [TOOL_CALLS] when forbid_tool_calls or [THINK] at effort=none):
        // assign directly so large positive logits or prior penalties can never lift a banned token.
        dst = (b <= -1e29f) ? -1e30f : (dst + b);
    }
}

__global__ __launch_bounds__(256)
void sampler_apply_penalties_kernel(
    float* __restrict__ logits,
    int M, int V,
    const int32_t* __restrict__ pen_ids,
    const int32_t* __restrict__ pen_counts,
    int n_pen,
    const int32_t* __restrict__ draft_ids,
    int n_drafts,
    float rep_penalty,
    float pres_penalty,
    float freq_penalty)
{
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int extra_lim = (draft_ids != nullptr && n_drafts > 0) ? min(m, n_drafts) : 0;
    const int total = n_pen + extra_lim;
    if (m >= M || i >= total) return;

    int32_t tok = -1;
    int32_t cnt = 0;
    if (i < n_pen) {
        tok = pen_ids[i];
        cnt = pen_counts[i];
        for (int j = 0; j < extra_lim; ++j) {
            if (draft_ids[j] == tok) ++cnt;
        }
    } else {
        const int j_self = i - n_pen;
        tok = draft_ids[j_self];
        // Skip if already seen in earlier draft position or present in pen_ids
        for (int j = 0; j < j_self; ++j) {
            if (draft_ids[j] == tok) return;
        }
        for (int p = 0; p < n_pen; ++p) {
            if (pen_ids[p] == tok) return;
        }
        for (int j = j_self; j < extra_lim; ++j) {
            if (draft_ids[j] == tok) ++cnt;
        }
    }

    if (tok < 0 || tok >= V || cnt <= 0) return;
    float* ptr = logits + static_cast<size_t>(m) * static_cast<size_t>(V) + tok;
    float v = *ptr;
    if (fabsf(rep_penalty - 1.0f) > 1e-5f) {
        v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
    }
    v -= pres_penalty;
    v -= freq_penalty * static_cast<float>(cnt);
    *ptr = v;
}

__global__ __launch_bounds__(256)
void sampler_stats_stage1_kernel(
    const float* __restrict__ logits,
    int M, int V,
    float inv_t,
    bool greedy,
    float* __restrict__ blk_max,
    float* __restrict__ blk_sum,
    int32_t* __restrict__ blk_idx,
    bool mask_reserved_992_995)
{
    const int m = blockIdx.y;
    const int b = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
    const int stride = gridDim.x * 256;

    float lm = -FLT_MAX;
    int32_t li = 0;
    float lz = 0.0f;

    for (int v = b * 256 + tid; v < V; v += stride) {
        if (is_reserved_token_992_995(v, V, mask_reserved_992_995)) continue;
        const float lv = row[v];
        if (!greedy) {
            if (lv > lm) {
                lz = (lz > 0.0f) ? (lz * __expf((lm - lv) * inv_t) + 1.0f) : 1.0f;
                lm = lv;
                li = v;
            } else {
                lz += __expf((lv - lm) * inv_t);
            }
        } else {
            if (lv > lm || (lv == lm && v < li)) {
                lm = lv;
                li = v;
            }
        }
    }

    // Warp reduction
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om   = __shfl_down_sync(0xFFFFFFFFu, lm, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, li, off);
        const float oz   = __shfl_down_sync(0xFFFFFFFFu, lz, off);
        if (!greedy) {
            const float nm = fmaxf(lm, om);
            if (nm > -FLT_MAX) {
                const float z1 = (lz > 0.0f) ? (lz * __expf((lm - nm) * inv_t)) : 0.0f;
                const float z2 = (oz > 0.0f) ? (oz * __expf((om - nm) * inv_t)) : 0.0f;
                lz = z1 + z2;
            }
            if (om > lm || (om == lm && oi < li)) {
                lm = om;
                li = oi;
            }
        } else {
            if (om > lm || (om == lm && oi < li)) {
                lm = om;
                li = oi;
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_z[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_m[warp] = lm;
        s_z[warp] = lz;
        s_i[warp] = li;
    }
    __syncthreads();

    if (tid == 0) {
        float fm = s_m[0];
        float fz = s_z[0];
        int32_t fi = s_i[0];
        for (int w = 1; w < 8; ++w) {
            const float om = s_m[w];
            const float oz = s_z[w];
            const int32_t oi = s_i[w];
            if (!greedy) {
                const float nm = fmaxf(fm, om);
                if (nm > -FLT_MAX) {
                    const float z1 = (fz > 0.0f) ? (fz * __expf((fm - nm) * inv_t)) : 0.0f;
                    const float z2 = (oz > 0.0f) ? (oz * __expf((om - nm) * inv_t)) : 0.0f;
                    fz = z1 + z2;
                }
            }
            if (om > fm || (om == fm && oi < fi)) {
                fm = om;
                fi = oi;
            }
        }
        const int slot = m * gridDim.x + b;
        blk_max[slot] = fm;
        blk_sum[slot] = fz;
        blk_idx[slot] = fi;
    }
}

__global__ __launch_bounds__(256)
void sampler_stats_reduce_kernel(
    const float* __restrict__ blk_max,
    const float* __restrict__ blk_sum,
    const int32_t* __restrict__ blk_idx,
    SamplerRowMeta* __restrict__ meta,
    GpuSampleRowOut* __restrict__ greedy_out,
    const int32_t* __restrict__ draft_ids,
    int n_drafts,
    int M, int V, int num_blks,
    float temperature, float inv_t,
    int top_k, float top_p, float min_p,
    bool greedy)
{
    const int m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;

    const int base = m * num_blks;
    float fm = blk_max[base];
    float fz = blk_sum[base];
    int32_t fi = blk_idx[base];
    for (int b = 1; b < num_blks; ++b) {
        const float om = blk_max[base + b];
        const float oz = blk_sum[base + b];
        const int32_t oi = blk_idx[base + b];
        if (!greedy) {
            const float nm = fmaxf(fm, om);
            if (nm > -FLT_MAX) {
                const float z1 = (fz > 0.0f) ? (fz * __expf((fm - nm) * inv_t)) : 0.0f;
                const float z2 = (oz > 0.0f) ? (oz * __expf((om - nm) * inv_t)) : 0.0f;
                fz = z1 + z2;
            }
        }
        if (om > fm || (om == fm && oi < fi)) {
            fm = om;
            fi = oi;
        }
    }

    if (greedy) {
        const int32_t dtok = (draft_ids != nullptr && m < n_drafts) ? draft_ids[m] : -1;
        greedy_out[m].token = fi;
        greedy_out[m].accepted = (dtok >= 0 && fi == dtok) ? 1 : 0;
        return;
    }

    SamplerRowMeta rm{};
    rm.row_max = fm;
    rm.row_z_full = fz;
    rm.row_argmax = fi;
    rm.draft_exp = 0.0f;
    rm.minp_key = (min_p > 0.0f && min_p < 1.0f)
        ? f32_to_sortable_u32(fm + temperature * logf(min_p))
        : 0u;
    rm.cut_prefix = 0u;
    rm.cut_mask = 0u;
    rm.rem_k = top_k;
    rm.z_topk = 0.0f;
    rm.cut_key_k = 0u;
    rm.tie_allow_k = V;
    rm.eq_cnt_k = 0u;
    rm.rem_sum = top_p * fz;
    rm.gt_cnt_p = 0u;
    rm.cut_key_p = 0u;
    rm.tie_allow_p = V;
    rm.eq_cnt_p = 0u;
    rm.final_cut_key = rm.minp_key;
    rm.final_tie_max_v = V;
    meta[m] = rm;
}

template <int MODE> // 0 = top_k, 1 = top_p
__global__ __launch_bounds__(256)
void sampler_radix_hist_kernel(
    const float* __restrict__ logits,
    const SamplerRowMeta* __restrict__ meta,
    uint32_t* __restrict__ g_cnt,
    float* __restrict__ g_sum,
    int M, int V,
    float inv_t,
    int shift,
    int bins,
    bool has_topk,
    bool has_minp,
    bool mask_reserved_992_995)
{
    const int m = blockIdx.y;
    const int b = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_cnt[SAMPLER_MAX_BINS];
    __shared__ float    s_sum[SAMPLER_MAX_BINS];
    for (int i = tid; i < bins; i += 256) {
        s_cnt[i] = 0u;
        s_sum[i] = 0.0f;
    }
    __syncthreads();

    const SamplerRowMeta rm = meta[m];
    const uint32_t c_pref = rm.cut_prefix;
    const uint32_t c_mask = rm.cut_mask;
    const uint32_t floor_key = (MODE == 1)
        ? max(has_topk ? rm.cut_key_k : 0u, has_minp ? rm.minp_key : 0u)
        : 0u;
    const float row_max = rm.row_max;
    const uint32_t bin_mask = static_cast<uint32_t>(bins - 1);

    const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
    const int stride = gridDim.x * 256;
    for (int v = b * 256 + tid; v < V; v += stride) {
        if (is_reserved_token_992_995(v, V, mask_reserved_992_995)) continue;
        const float lv = row[v];
        const uint32_t key = f32_to_sortable_u32(lv);
        if (MODE == 1 && key < floor_key) continue;
        if ((key & c_mask) == c_pref) {
            const uint32_t bin = (key >> shift) & bin_mask;
            atomicAdd(&s_cnt[bin], 1u);
            atomicAdd(&s_sum[bin], __expf((lv - row_max) * inv_t));
        }
    }
    __syncthreads();

    uint32_t* dst_c = g_cnt + static_cast<size_t>(m) * SAMPLER_MAX_BINS;
    float*    dst_s = g_sum + static_cast<size_t>(m) * SAMPLER_MAX_BINS;
    for (int i = tid; i < bins; i += 256) {
        const uint32_t c = s_cnt[i];
        if (c != 0u) {
            atomicAdd(&dst_c[i], c);
            atomicAdd(&dst_s[i], s_sum[i]);
        }
    }
}

template <int MODE> // 0 = top_k, 1 = top_p
__global__ __launch_bounds__(256)
void sampler_radix_step_kernel(
    uint32_t* __restrict__ g_cnt,
    float* __restrict__ g_sum,
    SamplerRowMeta* __restrict__ meta,
    int M, float inv_t, float top_p,
    int shift, int bins, int pass,
    bool has_topk)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_cnt[SAMPLER_MAX_BINS];
    __shared__ float    s_sum[SAMPLER_MAX_BINS];
    uint32_t* mc = g_cnt + static_cast<size_t>(m) * SAMPLER_MAX_BINS;
    float*    ms = g_sum + static_cast<size_t>(m) * SAMPLER_MAX_BINS;
    for (int i = tid; i < bins; i += 256) {
        s_cnt[i] = mc[i];
        s_sum[i] = ms[i];
        mc[i] = 0u;
        ms[i] = 0.0f;
    }
    __syncthreads();

    if (tid != 0) return;

    SamplerRowMeta rm = meta[m];
    const uint32_t bin_mask = static_cast<uint32_t>(bins - 1);

    if constexpr (MODE == 0) {
        uint32_t acc_cnt = 0u;
        float acc_sum = 0.0f;
        int cut = 0;
        int last_nz = 0;
        bool found = false;
        const uint32_t target = static_cast<uint32_t>(max(1, rm.rem_k));
        for (int bi = bins - 1; bi >= 0; --bi) {
            const uint32_t c = s_cnt[bi];
            if (c > 0u) last_nz = bi;
            if (acc_cnt + c >= target) {
                cut = bi;
                found = true;
                break;
            }
            acc_cnt += c;
            acc_sum += s_sum[bi];
        }
        if (!found) {
            cut = last_nz;
            acc_cnt -= s_cnt[cut];
            acc_sum -= s_sum[cut];
        }
        rm.z_topk += acc_sum;
        rm.rem_k = max(1, rm.rem_k - static_cast<int32_t>(acc_cnt));
        rm.cut_prefix |= (static_cast<uint32_t>(cut) << shift);
        rm.cut_mask   |= (bin_mask << shift);
        if (pass == 2) {
            rm.cut_key_k   = rm.cut_prefix;
            rm.tie_allow_k = min(rm.rem_k, static_cast<int32_t>(s_cnt[cut]));
            rm.eq_cnt_k    = s_cnt[cut];
            const float cut_l = sortable_u32_to_f32(rm.cut_key_k);
            rm.z_topk += static_cast<float>(rm.tie_allow_k) * __expf((cut_l - rm.row_max) * inv_t);
            // Reset prefix/mask for optional subsequent top_p pass
            rm.cut_prefix = 0u;
            rm.cut_mask   = 0u;
            rm.rem_sum    = top_p * rm.z_topk;
            rm.gt_cnt_p   = 0u;
        }
    } else {
        uint32_t acc_cnt = 0u;
        float acc_sum = 0.0f;
        int cut = 0;
        int last_nz = 0;
        bool found = false;
        const float target = rm.rem_sum;
        for (int bi = bins - 1; bi >= 0; --bi) {
            const uint32_t c = s_cnt[bi];
            const float s = s_sum[bi];
            if (c > 0u) last_nz = bi;
            if (c > 0u && (acc_sum + s >= target) && (rm.gt_cnt_p + acc_cnt + c >= 1u)) {
                cut = bi;
                found = true;
                break;
            }
            acc_cnt += c;
            acc_sum += s;
        }
        if (!found) {
            cut = last_nz;
            if (s_cnt[cut] > 0u) {
                acc_cnt -= s_cnt[cut];
                acc_sum -= s_sum[cut];
            }
        }
        rm.gt_cnt_p  += acc_cnt;
        rm.rem_sum    = fmaxf(0.0f, rm.rem_sum - acc_sum);
        rm.cut_prefix |= (static_cast<uint32_t>(cut) << shift);
        rm.cut_mask   |= (bin_mask << shift);
        if (pass == 2) {
            rm.cut_key_p = rm.cut_prefix;
            rm.eq_cnt_p  = s_cnt[cut];
            const float cut_l = sortable_u32_to_f32(rm.cut_key_p);
            const float e_cut = __expf((cut_l - rm.row_max) * inv_t);
            int need = (e_cut > 0.0f) ? static_cast<int>(ceilf(rm.rem_sum / e_cut)) : 1;
            if (rm.gt_cnt_p == 0u && need < 1) need = 1;
            if (need < 0) need = 0;
            if (need > static_cast<int>(s_cnt[cut])) need = static_cast<int>(s_cnt[cut]);
            rm.tie_allow_p = need;
            (void)has_topk;
        }
    }
    meta[m] = rm;
}

__global__ __launch_bounds__(256)
void sampler_resolve_cut_kernel(
    const float* __restrict__ logits,
    SamplerRowMeta* __restrict__ meta,
    int M, int V,
    bool has_topk, bool has_topp, bool has_minp,
    bool mask_reserved_992_995)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t s_cut_key;
    __shared__ int32_t  s_tie_allow;
    __shared__ int32_t  s_need_scan;
    __shared__ int32_t  s_warp_cnt[8];
    __shared__ int32_t  s_found_v;
    __shared__ int32_t  s_seen;

    if (tid == 0) {
        SamplerRowMeta rm = meta[m];
        uint32_t cut = 0u;
        int32_t  tie = V;
        uint32_t eqc = 0u;

        if (has_topk) {
            cut = rm.cut_key_k;
            tie = rm.tie_allow_k;
            eqc = rm.eq_cnt_k;
        }
        if (has_minp && rm.minp_key > cut) {
            cut = rm.minp_key;
            tie = V;
            eqc = 0u;
        }
        if (has_topp) {
            if (rm.cut_key_p > cut) {
                cut = rm.cut_key_p;
                tie = rm.tie_allow_p;
                eqc = rm.eq_cnt_p;
            } else if (rm.cut_key_p == cut) {
                if (rm.tie_allow_p < tie) {
                    tie = rm.tie_allow_p;
                    eqc = max(eqc, rm.eq_cnt_p);
                }
            }
        }

        const uint32_t max_key = f32_to_sortable_u32(rm.row_max);
        if (cut > max_key) {
            cut = max_key;
            tie = V;
            eqc = 0u;
        }

        s_cut_key = cut;
        s_tie_allow = tie;
        if (tie <= 0) {
            rm.final_cut_key = cut;
            rm.final_tie_max_v = -1;
            s_need_scan = 0;
        } else if (eqc == 0u || static_cast<uint32_t>(tie) >= eqc) {
            rm.final_cut_key = cut;
            rm.final_tie_max_v = V;
            s_need_scan = 0;
        } else {
            s_need_scan = 1;
            s_found_v = -1;
            s_seen = 0;
        }
        meta[m] = rm;
    }
    __syncthreads();

    if (!s_need_scan) return;

    const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
    const uint32_t target_key = s_cut_key;
    const int32_t  target_cnt = s_tie_allow;

    for (int base = 0; base < V && s_found_v < 0; base += 256) {
        const int v = base + tid;
        const bool match = (v < V) &&
                           !is_reserved_token_992_995(v, V, mask_reserved_992_995) &&
                           (f32_to_sortable_u32(row[v]) == target_key);
        const uint32_t bm = __ballot_sync(0xFFFFFFFFu, match);
        const int w_tot  = __popc(bm);
        const int w_rank = __popc(bm & ((1u << lane) - 1u));
        if (lane == 0) s_warp_cnt[warp] = w_tot;
        __syncthreads();

        int w_off = 0;
        for (int w = 0; w < warp; ++w) w_off += s_warp_cnt[w];
        const int cur_seen = s_seen;
        if (match && (cur_seen + w_off + w_rank + 1 == target_cnt)) {
            s_found_v = v;
        }
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
            s_seen = cur_seen + tot;
        }
        __syncthreads();
    }

    if (tid == 0) {
        meta[m].final_cut_key = target_key;
        meta[m].final_tie_max_v = (s_found_v >= 0) ? s_found_v : V;
    }
}

__global__ __launch_bounds__(256)
void sampler_gumbel_stage1_kernel(
    const float* __restrict__ logits,
    SamplerRowMeta* __restrict__ meta,
    const int32_t* __restrict__ draft_ids,
    int n_drafts,
    int M, int V,
    float inv_t,
    uint64_t rng_seed,
    float* __restrict__ blk_z_surv,
    float* __restrict__ blk_g_all,
    int32_t* __restrict__ blk_t_all,
    float* __restrict__ blk_g_ex,
    int32_t* __restrict__ blk_t_ex,
    bool mask_reserved_992_995,
    const uint64_t* __restrict__ d_row_seeds = nullptr)
{
    const int m = blockIdx.y;
    const int b = blockIdx.x;
    if (m >= M) return;
    const uint64_t row_seed = (d_row_seeds != nullptr) ? d_row_seeds[m] : rng_seed;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const SamplerRowMeta rm = meta[m];
    const float row_max = rm.row_max;
    const uint32_t cut_key = rm.final_cut_key;
    const int32_t  tie_max = rm.final_tie_max_v;
    const int32_t  draft_m = (draft_ids != nullptr && m < n_drafts) ? draft_ids[m] : -1;

    const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
    const int stride = gridDim.x * 256;

    float lz = 0.0f;
    float ga = -FLT_MAX;
    int32_t ta = -1;
    float ge = -FLT_MAX;
    int32_t te = -1;

    for (int v = b * 256 + tid; v < V; v += stride) {
        if (is_reserved_token_992_995(v, V, mask_reserved_992_995)) continue;
        const float lv = row[v];
        const uint32_t key = f32_to_sortable_u32(lv);
        if (key > cut_key || (key == cut_key && v <= tie_max)) {
            const float scaled = (lv - row_max) * inv_t;
            const float e = __expf(scaled);
            lz += e;
            if (v == draft_m) {
                meta[m].draft_exp = e;
            }
            const float g = scaled + sampler_hash_gumbel(row_seed, m, static_cast<uint32_t>(v));
            if (g > ga || (g == ga && (ta < 0 || v < ta))) {
                ga = g;
                ta = v;
            }
            if (v != draft_m) {
                if (g > ge || (g == ge && (te < 0 || v < te))) {
                    ge = g;
                    te = v;
                }
            }
        }
    }

    lz = warp_reduce_sum(lz);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float oga = __shfl_down_sync(0xFFFFFFFFu, ga, off);
        const int32_t ota = __shfl_down_sync(0xFFFFFFFFu, ta, off);
        if (ota >= 0 && (ta < 0 || oga > ga || (oga == ga && ota < ta))) {
            ga = oga; ta = ota;
        }
        const float oge = __shfl_down_sync(0xFFFFFFFFu, ge, off);
        const int32_t ote = __shfl_down_sync(0xFFFFFFFFu, te, off);
        if (ote >= 0 && (te < 0 || oge > ge || (oge == ge && ote < te))) {
            ge = oge; te = ote;
        }
    }

    __shared__ float s_z[8], s_ga[8], s_ge[8];
    __shared__ int32_t s_ta[8], s_te[8];
    if (lane == 0) {
        s_z[warp]  = lz;
        s_ga[warp] = ga; s_ta[warp] = ta;
        s_ge[warp] = ge; s_te[warp] = te;
    }
    __syncthreads();

    if (tid == 0) {
        float fz = s_z[0];
        float fga = s_ga[0], fge = s_ge[0];
        int32_t fta = s_ta[0], fte = s_te[0];
        for (int w = 1; w < 8; ++w) {
            fz += s_z[w];
            if (s_ta[w] >= 0 && (fta < 0 || s_ga[w] > fga || (s_ga[w] == fga && s_ta[w] < fta))) {
                fga = s_ga[w]; fta = s_ta[w];
            }
            if (s_te[w] >= 0 && (fte < 0 || s_ge[w] > fge || (s_ge[w] == fge && s_te[w] < fte))) {
                fge = s_ge[w]; fte = s_te[w];
            }
        }
        const int slot = m * gridDim.x + b;
        blk_z_surv[slot] = fz;
        blk_g_all[slot]  = fga;
        blk_t_all[slot]  = fta;
        blk_g_ex[slot]   = fge;
        blk_t_ex[slot]   = fte;
    }
}

__global__ __launch_bounds__(256)
void sampler_gumbel_finalize_kernel(
    const SamplerRowMeta* __restrict__ meta,
    const float* __restrict__ blk_z_surv,
    const float* __restrict__ blk_g_all,
    const int32_t* __restrict__ blk_t_all,
    const float* __restrict__ blk_g_ex,
    const int32_t* __restrict__ blk_t_ex,
    const int32_t* __restrict__ draft_ids,
    int n_drafts,
    int M, int num_blks,
    uint64_t rng_seed,
    GpuSampleRowOut* __restrict__ out,
    const uint64_t* __restrict__ d_row_seeds = nullptr)
{
    const int m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;
    const uint64_t row_seed = (d_row_seeds != nullptr) ? d_row_seeds[m] : rng_seed;

    const int base = m * num_blks;
    float z_surv = 0.0f;
    float fga = -FLT_MAX, fge = -FLT_MAX;
    int32_t fta = -1, fte = -1;
    for (int b = 0; b < num_blks; ++b) {
        z_surv += blk_z_surv[base + b];
        const int32_t ta = blk_t_all[base + b];
        const float ga = blk_g_all[base + b];
        if (ta >= 0 && (fta < 0 || ga > fga || (ga == fga && ta < fta))) {
            fga = ga; fta = ta;
        }
        const int32_t te = blk_t_ex[base + b];
        const float ge = blk_g_ex[base + b];
        if (te >= 0 && (fte < 0 || ge > fge || (ge == fge && te < fte))) {
            fge = ge; fte = te;
        }
    }

    const SamplerRowMeta rm = meta[m];
    const int32_t draft_m = (draft_ids != nullptr && m < n_drafts) ? draft_ids[m] : -1;
    if (draft_m >= 0) {
        const float p_draft = (z_surv > 0.0f) ? (rm.draft_exp / z_surv) : 0.0f;
        const float u_acc = sampler_hash_u01(row_seed, m, 0xFFFFFFFEu);
        if (u_acc < p_draft || fte < 0) {
            out[m].token = draft_m;
            out[m].accepted = 1;
        } else {
            out[m].token = fte;
            out[m].accepted = 0;
        }
    } else {
        out[m].token = (fta >= 0) ? fta : rm.row_argmax;
        out[m].accepted = 0;
    }
}

__global__ void mask_reserved_logits_992_995_kernel(
    float* __restrict__ logits, int M, int V)
{
    const int m = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    constexpr int kCount = kReservedMaskHi - kReservedMaskLo + 1;
    if (m >= M || lane >= kCount || V <= kReservedMaskHi) return;
    logits[static_cast<size_t>(m) * static_cast<size_t>(V) + static_cast<size_t>(kReservedMaskLo + lane)] =
        -INFINITY;
}

constexpr int kReservedMaskCount = kReservedMaskHi - kReservedMaskLo + 1;

__global__ void mask_banned_and_reserved_logits_kernel(
    float* __restrict__ logits, int M, int V, int banned_tok, int banned_tok2, bool mask_reserved,
    float* __restrict__ saved)
{
    const int m = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M || lane >= 2 + kReservedMaskCount) return;
    float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
    if (lane < 2) {
        const int t = (lane == 0) ? banned_tok : banned_tok2;
        if (t < 0 || t >= V) return;
        if (saved != nullptr) saved[static_cast<size_t>(m) * 2ULL + static_cast<size_t>(lane)] = row[t];
        row[t] = -INFINITY;
    } else if (mask_reserved && V > kReservedMaskHi) {
        row[kReservedMaskLo + lane - 2] = -INFINITY;
    }
}

__global__ void restore_banned_logits_kernel(
    float* __restrict__ logits, int M, int V, int banned_tok, int banned_tok2,
    const float* __restrict__ saved)
{
    const int m = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M || lane >= 2) return;
    const int t = (lane == 0) ? banned_tok : banned_tok2;
    if (t < 0 || t >= V) return;
    logits[static_cast<size_t>(m) * static_cast<size_t>(V) + static_cast<size_t>(t)] =
        saved[static_cast<size_t>(m) * 2ULL + static_cast<size_t>(lane)];
}

__global__ __launch_bounds__(256)
void argmax_prob_batch_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_toks,
    float* __restrict__ out_probs,
    int M, int V,
    bool mask_reserved,
    int banned_tok, int banned_tok2,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
    constexpr int32_t kNone = 0x7FFFFFFF;

    float bv = -FLT_MAX;
    int32_t bi = kNone;
    for (int i = tid; i < V; i += 256) {
        if (is_argmax_masked_token(i, V, banned_tok, banned_tok2, mask_reserved)) continue;
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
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
    __shared__ int32_t s_idx[8];
    if (lane == 0) {
        s_val[warp] = bv;
        s_idx[warp] = bi;
    }
    __syncthreads();
    float mx = s_val[0];
    int32_t arg = s_idx[0];
    for (int w = 1; w < 8; ++w) {
        if (s_val[w] > mx || (s_val[w] == mx && s_idx[w] < arg)) {
            mx = s_val[w];
            arg = s_idx[w];
        }
    }
    __syncthreads();

    float sumexp = 0.0f;
    for (int i = tid; i < V; i += 256) {
        if (is_argmax_masked_token(i, V, banned_tok, banned_tok2, mask_reserved)) continue;
        sumexp += __expf(row[i] - mx);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumexp += __shfl_down_sync(0xFFFFFFFFu, sumexp, off);
    }
    if (lane == 0) s_val[warp] = sumexp;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_val[w];
        const bool valid = (arg != kNone);
        out_toks[m] = valid ? arg : -1;
        out_probs[m] = (valid && tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
}

__global__ __launch_bounds__(32)
void batch_mtp_draft_step_advance_and_gate_kernel(
    BatchMtpDraftCtrl* __restrict__ ctrl,
    const int32_t* __restrict__ toks,
    const float* __restrict__ probs,
    int B, int step,
    float spec_min, float spec_chain1, float spec_chain2,
    bool spec_always_d0)
{
    const int b = static_cast<int>(threadIdx.x);
    __shared__ int32_t s_stop[kBatchMtpMaxSlots];
    if (b < B) {
        int32_t stop = ctrl->stop_flag[b];
        if (stop == 0) {
            const int32_t tok = toks[b];
            const float prob = probs[b];
            const int32_t want = ctrl->want_k[b];
            const int32_t prev = ctrl->n_emit[b];
            int32_t n_emit = prev;
            float cum = ctrl->cum_prob[b];
            int rc = 0;
            if (tok >= 0) {
                rc = turbo_v3_gate_step_decision(
                    step, want, prob, cum, n_emit, /*bellman_mode=*/false,
                    spec_min, spec_chain1, spec_chain2, 0.0f, 0.0f, spec_always_d0);
            }
            ctrl->cum_prob[b] = cum;
            ctrl->n_emit[b] = n_emit;
            if (n_emit > prev && prev < 4) {
                ctrl->out_draft_ids[b][prev] = tok;
                ctrl->out_draft_probs[b][prev] = prob;
            }
            stop = (rc <= 0 || step + 1 >= want) ? 1 : 0;
            if (stop != 0) {
                ctrl->stop_flag[b] = 1;
            } else {
                ctrl->token_ids[b] = tok;
                ctrl->write_pos[b] += 1;
                ctrl->row_lens[b] += 1;
                ctrl->suffix_lens[b] += 1;
            }
        }
        s_stop[b] = stop;
    }
    __syncthreads();
    if (b == 0) {
        int32_t all = 1;
        for (int i = 0; i < B; ++i) all &= s_stop[i];
        ctrl->all_stopped = all;
    }
}

__global__ __launch_bounds__(32)
void batch_compute_accept_counts_kernel(
    const int32_t* __restrict__ argmax,
    const GpuSampleRowOut* __restrict__ sample_out,
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ row_off,
    const int32_t* __restrict__ slot_dk,
    int32_t* __restrict__ accept_counts,
    int B)
{
    const int b = static_cast<int>(threadIdx.x);
    if (b >= B) return;
    const int ro = row_off[b];
    const int dk = slot_dk[b];
    int acc = 0;
    while (acc < dk) {
        const int r = ro + acc;
        const bool ok = (argmax != nullptr) ? (argmax[r] == token_ids[r + 1])
                                            : (sample_out[r].accepted != 0);
        if (!ok) break;
        ++acc;
    }
    accept_counts[b] = acc;
}

} // namespace

void launch_mask_banned_and_reserved_logits(
    float* d_logits, int M, int V,
    int32_t banned_tok, int32_t banned_tok2, bool mask_reserved_992_995,
    cudaStream_t stream, float* d_saved)
{
    if (!d_logits || M <= 0 || V <= 0) return;
    if (banned_tok < 0 && banned_tok2 < 0 && !mask_reserved_992_995) return;
    if (banned_tok2 == banned_tok) banned_tok2 = -1; // else lane 1 could save the -inf written by lane 0
    mask_banned_and_reserved_logits_kernel<<<M, 2 + kReservedMaskCount, 0, stream>>>(
        d_logits, M, V, banned_tok, banned_tok2, mask_reserved_992_995, d_saved);
}

void launch_restore_banned_logits(
    float* d_logits, int M, int V,
    int32_t banned_tok, int32_t banned_tok2,
    const float* d_saved, cudaStream_t stream)
{
    if (!d_logits || !d_saved || M <= 0 || V <= 0 || (banned_tok < 0 && banned_tok2 < 0)) return;
    if (banned_tok2 == banned_tok) banned_tok2 = -1;
    restore_banned_logits_kernel<<<M, 2, 0, stream>>>(d_logits, M, V, banned_tok, banned_tok2, d_saved);
}

void launch_argmax_prob_batch_f32(
    const float* d_logits, int32_t* d_toks, float* d_probs,
    int M, int V, cudaStream_t stream,
    bool mask_reserved_992_995, int32_t banned_tok, int32_t banned_tok2,
    const int32_t* d_early_stop)
{
    if (!d_logits || !d_toks || !d_probs || M <= 0 || V <= 0) return;
    argmax_prob_batch_f32_kernel<<<M, 256, 0, stream>>>(
        d_logits, d_toks, d_probs, M, V, mask_reserved_992_995, banned_tok, banned_tok2, d_early_stop);
}

void launch_batch_mtp_draft_step_advance_and_gate(
    BatchMtpDraftCtrl* d_ctrl, const int32_t* d_toks, const float* d_probs,
    int B, int step,
    float spec_min, float spec_chain1, float spec_chain2, bool spec_always_d0,
    cudaStream_t stream)
{
    if (!d_ctrl || !d_toks || !d_probs || B <= 0 || B > kBatchMtpMaxSlots) return;
    batch_mtp_draft_step_advance_and_gate_kernel<<<1, 32, 0, stream>>>(
        d_ctrl, d_toks, d_probs, B, step, spec_min, spec_chain1, spec_chain2, spec_always_d0);
}

void launch_batch_compute_accept_counts(
    const int32_t* d_argmax, const GpuSampleRowOut* d_sample_out,
    const int32_t* d_token_ids, const int32_t* d_row_off, const int32_t* d_slot_dk,
    int32_t* d_accept_counts, int B, cudaStream_t stream)
{
    if ((d_argmax == nullptr) == (d_sample_out == nullptr) || !d_token_ids || !d_row_off || !d_slot_dk ||
        !d_accept_counts || B <= 0 || B > kBatchMtpMaxSlots) {
        throw std::invalid_argument("launch_batch_compute_accept_counts: invalid arguments");
    }
    batch_compute_accept_counts_kernel<<<1, 32, 0, stream>>>(
        d_argmax, d_sample_out, d_token_ids, d_row_off, d_slot_dk, d_accept_counts, B);
}

void launch_mask_reserved_logits_992_995(
    float* d_logits,
    int M,
    int V,
    cudaStream_t stream)
{
    if (!d_logits || M <= 0 || V <= kReservedMaskHi) return;
    constexpr int kCount = kReservedMaskHi - kReservedMaskLo + 1;
    mask_reserved_logits_992_995_kernel<<<M, kCount, 0, stream>>>(d_logits, M, V);
}

void launch_sampler_apply_penalties_bias(
    float* d_logits,
    int M, int V,
    const int32_t* d_pen_ids,
    const int32_t* d_pen_counts,
    int n_pen,
    const int32_t* d_draft_ids,
    int n_drafts,
    const int32_t* d_bias_ids,
    const float* d_bias_vals,
    int n_bias,
    float rep_penalty,
    float pres_penalty,
    float freq_penalty,
    cudaStream_t stream)
{
    if (M <= 0 || V <= 0 || d_logits == nullptr) return;
    // Apply repetition/presence/frequency penalties FIRST, then logit_bias / hard-bans (-1e30f)
    // SECOND so multiplicative penalties (e.g. rep_penalty) can never weaken or flip a hard ban.
    const bool has_pen =
        (std::fabs(rep_penalty - 1.0f) > 1e-5f) ||
        (std::fabs(pres_penalty) > 1e-5f) ||
        (std::fabs(freq_penalty) > 1e-5f);
    const int max_tot = n_pen + ((d_draft_ids != nullptr && n_drafts > 0) ? std::min(M - 1, n_drafts) : 0);
    if (has_pen && max_tot > 0) {
        const dim3 grid((max_tot + 255) / 256, M);
        sampler_apply_penalties_kernel<<<grid, 256, 0, stream>>>(
            d_logits, M, V, d_pen_ids, d_pen_counts, n_pen,
            d_draft_ids, n_drafts, rep_penalty, pres_penalty, freq_penalty);
    }
    if (n_bias > 0 && d_bias_ids != nullptr && d_bias_vals != nullptr) {
        const dim3 grid((n_bias + 255) / 256, M);
        sampler_apply_bias_kernel<<<grid, 256, 0, stream>>>(
            d_logits, M, V, d_bias_ids, d_bias_vals, n_bias);
    }
}

void launch_nemochonk_gpu_sample_verify(
    const float* d_logits,
    int M, int V,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    uint64_t rng_seed,
    const int32_t* d_draft_ids,
    int n_drafts,
    GpuSampleRowOut* d_out,
    cudaStream_t stream,
    bool mask_reserved_992_995,
    const uint64_t* d_row_seeds)
{
    if (M <= 0 || V <= 0 || d_logits == nullptr || d_out == nullptr) return;
    if (M > SAMPLER_MAX_M) {
        throw std::invalid_argument("launch_nemochonk_gpu_sample_verify: M exceeds SAMPLER_MAX_M=17");
    }
    SamplerGpuScratch* sc = get_sampler_gpu_scratch();
    if (sc == nullptr) {
        throw std::runtime_error("launch_nemochonk_gpu_sample_verify: failed to allocate sampler scratch");
    }

    const int num_b = std::max(1, std::min(SAMPLER_NUM_BLKS, (V + 255) / 256));
    const bool greedy = (temperature <= 1e-6f);
    const float inv_t = greedy ? 1.0f : (1.0f / temperature);

    sampler_stats_stage1_kernel<<<dim3(num_b, M), 256, 0, stream>>>(
        d_logits, M, V, inv_t, greedy, sc->blk_max, sc->blk_sum, sc->blk_idx, mask_reserved_992_995);
    sampler_stats_reduce_kernel<<<M, 1, 0, stream>>>(
        sc->blk_max, sc->blk_sum, sc->blk_idx, sc->meta, d_out,
        d_draft_ids, n_drafts, M, V, num_b, temperature, inv_t,
        top_k, top_p, min_p, greedy);
    if (greedy) {
        return;
    }

    const bool has_topk = (top_k > 0 && top_k < V);
    const bool has_topp = (top_p > 0.0f && top_p < 1.0f);
    const bool has_minp = (min_p > 0.0f && min_p < 1.0f);

    if (has_topk) {
        constexpr int kShifts[3] = {21, 10, 0};
        constexpr int kBins[3]   = {2048, 2048, 1024};
        for (int p = 0; p < 3; ++p) {
            sampler_radix_hist_kernel<0><<<dim3(num_b, M), 256, 0, stream>>>(
                d_logits, sc->meta, sc->hist_cnt, sc->hist_sum,
                M, V, inv_t, kShifts[p], kBins[p], false, false, mask_reserved_992_995);
            sampler_radix_step_kernel<0><<<M, 256, 0, stream>>>(
                sc->hist_cnt, sc->hist_sum, sc->meta,
                M, inv_t, top_p, kShifts[p], kBins[p], p, true);
        }
    }
    if (has_topp) {
        constexpr int kShifts[3] = {21, 10, 0};
        constexpr int kBins[3]   = {2048, 2048, 1024};
        for (int p = 0; p < 3; ++p) {
            sampler_radix_hist_kernel<1><<<dim3(num_b, M), 256, 0, stream>>>(
                d_logits, sc->meta, sc->hist_cnt, sc->hist_sum,
                M, V, inv_t, kShifts[p], kBins[p], has_topk, has_minp, mask_reserved_992_995);
            sampler_radix_step_kernel<1><<<M, 256, 0, stream>>>(
                sc->hist_cnt, sc->hist_sum, sc->meta,
                M, inv_t, top_p, kShifts[p], kBins[p], p, has_topk);
        }
    }
    if (has_topk || has_topp || has_minp) {
        sampler_resolve_cut_kernel<<<M, 256, 0, stream>>>(
            d_logits, sc->meta, M, V, has_topk, has_topp, has_minp, mask_reserved_992_995);
    }

    sampler_gumbel_stage1_kernel<<<dim3(num_b, M), 256, 0, stream>>>(
        d_logits, sc->meta, d_draft_ids, n_drafts, M, V, inv_t, rng_seed,
        sc->blk_sum, sc->blk_g_all, sc->blk_t_all, sc->blk_g_ex, sc->blk_t_ex, mask_reserved_992_995,
        d_row_seeds);
    sampler_gumbel_finalize_kernel<<<M, 1, 0, stream>>>(
        sc->meta, sc->blk_sum, sc->blk_g_all, sc->blk_t_all, sc->blk_g_ex, sc->blk_t_ex,
        d_draft_ids, n_drafts, M, num_b, rng_seed, d_out, d_row_seeds);
}

namespace {

__global__ __launch_bounds__(256)
void extract_topk_logprobs_kernel(
    const float* __restrict__ d_logits,
    int M, int V, int k,
    const int32_t* __restrict__ d_target_ids,
    TopKLogprobRowOut* __restrict__ d_out_rows)
{
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = d_logits + static_cast<size_t>(m) * static_cast<size_t>(V);

    constexpr int kMaxTopK = 20;
    constexpr int32_t kIdSentinel = 0x7FFFFFFF;

    __shared__ float   s_wval[8][kMaxTopK];
    __shared__ int32_t s_wid[8][kMaxTopK];
    __shared__ float   s_m[8];
    __shared__ float   s_s[8];
    __shared__ int     s_cur[8];

    if (k > 0 && lane == 0) {
        for (int i = 0; i < k; ++i) {
            s_wval[warp][i] = -INFINITY;
            s_wid[warp][i]  = kIdSentinel;
        }
    }
    if (tid < 8) {
        s_cur[tid] = 0;
    }

    float m_run = -INFINITY;
    float s_run = 0.0f;
    float w_th_val = -INFINITY;
    int32_t w_th_id = kIdSentinel;

    // Coalesced single pass over V: exact FP32 online (max, sumexp) + per-warp sorted top-k.
    for (int base = warp * 32; base < V; base += 256) {
        const int v = base + lane;
        const bool in_bounds = (v < V);
        const float raw_lv = in_bounds ? row[v] : -INFINITY;
        const bool valid_lv = in_bounds && !isnan(raw_lv);

        if (valid_lv && raw_lv > -INFINITY) {
            if (isfinite(raw_lv)) {
                if (raw_lv > m_run) {
                    s_run = (m_run > -INFINITY) ? (s_run * expf(m_run - raw_lv) + 1.0f) : 1.0f;
                    m_run = raw_lv;
                } else if (isfinite(m_run)) {
                    s_run += expf(raw_lv - m_run);
                }
            } else {
                m_run = INFINITY;
                s_run = INFINITY;
            }
        }

        if (k > 0) {
            const bool cand = valid_lv &&
                (raw_lv > w_th_val || (raw_lv == w_th_val && v < w_th_id));
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, cand);
            if (mask != 0u) {
                while (mask != 0u) {
                    const int src_lane = 31 - __clz(mask);
                    mask &= ~(1u << src_lane);
                    const float cv = __shfl_sync(0xFFFFFFFFu, raw_lv, src_lane);
                    const int32_t ci = __shfl_sync(0xFFFFFFFFu, v, src_lane);
                    if (lane == 0) {
                        if (cv > s_wval[warp][k - 1] ||
                            (cv == s_wval[warp][k - 1] && ci < s_wid[warp][k - 1])) {
                            int pos = k - 1;
                            while (pos > 0 &&
                                   (cv > s_wval[warp][pos - 1] ||
                                    (cv == s_wval[warp][pos - 1] && ci < s_wid[warp][pos - 1]))) {
                                s_wval[warp][pos] = s_wval[warp][pos - 1];
                                s_wid[warp][pos]  = s_wid[warp][pos - 1];
                                --pos;
                            }
                            s_wval[warp][pos] = cv;
                            s_wid[warp][pos]  = ci;
                        }
                    }
                }
                w_th_val = __shfl_sync(0xFFFFFFFFu, s_wval[warp][k - 1], 0);
                w_th_id  = __shfl_sync(0xFFFFFFFFu, s_wid[warp][k - 1], 0);
            }
        }
    }

    // Exact FP32 online (m, s) warp reduction
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, m_run, off);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, s_run, off);
        const float nm = fmaxf(m_run, om);
        if (nm > -INFINITY) {
            if (isfinite(nm)) {
                const float a = (m_run > -INFINITY) ? (s_run * expf(m_run - nm)) : 0.0f;
                const float c = (om > -INFINITY) ? (os * expf(om - nm)) : 0.0f;
                s_run = a + c;
            } else {
                s_run = ((m_run == nm) ? s_run : 0.0f) + ((om == nm) ? os : 0.0f);
            }
            m_run = nm;
        }
    }
    if (lane == 0) {
        s_m[warp] = m_run;
        s_s[warp] = s_run;
    }
    __syncthreads();

    if (tid == 0) {
        float fm = s_m[0];
        float fs = s_s[0];
        for (int w = 1; w < 8; ++w) {
            const float om = s_m[w];
            const float os = s_s[w];
            const float nm = fmaxf(fm, om);
            if (nm > -INFINITY) {
                if (isfinite(nm)) {
                    const float a = (fm > -INFINITY) ? (fs * expf(fm - nm)) : 0.0f;
                    const float c = (om > -INFINITY) ? (os * expf(om - nm)) : 0.0f;
                    fs = a + c;
                } else {
                    fs = ((fm == nm) ? fs : 0.0f) + ((om == nm) ? os : 0.0f);
                }
                fm = nm;
            }
        }
        const float lse = (isfinite(fm) && fs > 0.0f) ? (fm + logf(fs)) : fm;

        TopKLogprobRowOut& out = d_out_rows[m];
        if (d_target_ids != nullptr) {
            const int32_t tgt = d_target_ids[m];
            out.target_id = tgt;
            if (tgt >= 0 && tgt < V) {
                const float tv = row[tgt];
                out.target_logprob = (tv == -INFINITY) ? -INFINITY : (tv - lse);
            } else {
                out.target_logprob = -INFINITY;
            }
        } else {
            out.target_id = -1;
            out.target_logprob = -INFINITY;
        }

        for (int i = 0; i < kMaxTopK; ++i) {
            if (i < k) {
                int best_w = -1;
                float best_v = -INFINITY;
                int32_t best_id = kIdSentinel;
                for (int w = 0; w < 8; ++w) {
                    const int c = s_cur[w];
                    if (c < k) {
                        const float cv = s_wval[w][c];
                        const int32_t ci = s_wid[w][c];
                        if (ci != kIdSentinel &&
                            (best_w < 0 || cv > best_v || (cv == best_v && ci < best_id))) {
                            best_w = w;
                            best_v = cv;
                            best_id = ci;
                        }
                    }
                }
                if (best_w >= 0) {
                    out.top_ids[i] = best_id;
                    out.top_logprobs[i] = (best_v == -INFINITY) ? -INFINITY : (best_v - lse);
                    ++s_cur[best_w];
                } else {
                    out.top_ids[i] = -1;
                    out.top_logprobs[i] = -INFINITY;
                }
            } else {
                out.top_ids[i] = -1;
                out.top_logprobs[i] = -INFINITY;
            }
        }
    }
}

} // namespace

void launch_extract_topk_logprobs(
    const float* d_logits,
    int M, int V, int top_k,
    const int32_t* d_target_ids,
    TopKLogprobRowOut* d_out_rows,
    cudaStream_t stream)
{
    if (!d_logits || !d_out_rows || M <= 0 || V <= 0) {
        return;
    }
    const int k = std::max(0, std::min(20, std::min(top_k, V)));
    extract_topk_logprobs_kernel<<<M, 256, 0, stream>>>(
        d_logits, M, V, k, d_target_ids, d_out_rows);
}

namespace {

__global__ __launch_bounds__(256)
void logits_row_top1_prob_stage1_kernel(
    const float* __restrict__ row,
    int V,
    float* __restrict__ blk_max,
    float* __restrict__ blk_sum)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float m = -FLT_MAX;
    float s = 0.0f;
    for (int i = b * blockDim.x + tid; i < V; i += stride) {
        const float v = row[i];
        if (!isnan(v)) {
            if (v > m) {
                s = (m > -FLT_MAX) ? (s * __expf(m - v) + 1.0f) : 1.0f;
                m = v;
            } else {
                s += __expf(v - m);
            }
        }
    }
    __shared__ float s_m[8];
    __shared__ float s_s[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, m, off);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
        const float nm = fmaxf(m, om);
        if (nm > -FLT_MAX) {
            const float a = (m > -FLT_MAX) ? (s * __expf(m - nm)) : 0.0f;
            const float c = (om > -FLT_MAX) ? (os * __expf(om - nm)) : 0.0f;
            s = a + c;
            m = nm;
        }
    }
    if (lane == 0) {
        s_m[warp] = m;
        s_s[warp] = s;
    }
    __syncthreads();
    if (warp == 0) {
        float wm = (lane < 8) ? s_m[lane] : -FLT_MAX;
        float ws = (lane < 8) ? s_s[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
            const float nm = fmaxf(wm, om);
            if (nm > -FLT_MAX) {
                const float a = (wm > -FLT_MAX) ? (ws * __expf(wm - nm)) : 0.0f;
                const float c = (om > -FLT_MAX) ? (os * __expf(om - nm)) : 0.0f;
                ws = a + c;
                wm = nm;
            }
        }
        if (lane == 0) {
            blk_max[b] = wm;
            blk_sum[b] = ws;
        }
    }
}

__global__ __launch_bounds__(64)
void logits_row_top1_prob_stage2_kernel(
    const float* __restrict__ blk_max,
    const float* __restrict__ blk_sum,
    int n_blks,
    float* __restrict__ out_prob)
{
    const int tid = threadIdx.x;
    float m = (tid < n_blks) ? blk_max[tid] : -FLT_MAX;
    float s = (tid < n_blks) ? blk_sum[tid] : 0.0f;
    __shared__ float s_m[2];
    __shared__ float s_s[2];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, m, off);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
        const float nm = fmaxf(m, om);
        if (nm > -FLT_MAX) {
            const float a = (m > -FLT_MAX) ? (s * __expf(m - nm)) : 0.0f;
            const float c = (om > -FLT_MAX) ? (os * __expf(om - nm)) : 0.0f;
            s = a + c;
            m = nm;
        }
    }
    if (lane == 0) {
        s_m[warp] = m;
        s_s[warp] = s;
    }
    __syncthreads();
    if (tid == 0) {
        const float nm = fmaxf(s_m[0], s_m[1]);
        float prob = 0.0f;
        if (nm > -FLT_MAX) {
            const float a = (s_m[0] > -FLT_MAX) ? (s_s[0] * __expf(s_m[0] - nm)) : 0.0f;
            const float c = (s_m[1] > -FLT_MAX) ? (s_s[1] * __expf(s_m[1] - nm)) : 0.0f;
            const float tot = a + c;
            prob = (tot > 0.0f && isfinite(tot)) ? fminf(1.0f, fmaxf(0.0f, 1.0f / tot)) : 0.0f;
        }
        *out_prob = prob;
    }
}

} // namespace

void launch_logits_row_top1_prob_f32(
    const float* d_logits_row,
    int V,
    float* d_scratch,
    float* d_out_prob,
    cudaStream_t stream)
{
    if (!d_logits_row || !d_scratch || !d_out_prob || V <= 0) return;
    constexpr int kBlocks = 64;
    const int n_blks = std::max(1, std::min(kBlocks, (V + 255) / 256));
    float* blk_max = d_scratch;
    float* blk_sum = d_scratch + kBlocks;
    logits_row_top1_prob_stage1_kernel<<<n_blks, 256, 0, stream>>>(
        d_logits_row, V, blk_max, blk_sum);
    logits_row_top1_prob_stage2_kernel<<<1, 64, 0, stream>>>(
        blk_max, blk_sum, n_blks, d_out_prob);
}

void launch_nemochonk_router_topk(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int num_experts, int top_k,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (M <= 0 || num_experts <= 0 || top_k <= 0) {
        return;
    }
    static const bool use_router_w32 = []() {
        const char* s = hf::env::get("NEFON_ROUTER_TOPK_W32"); // default ON, opt out with 0
        return !(s && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    if (num_experts <= 128 && top_k <= 16) {
        nemochonk_router_topk_w32_kernel<<<M, 32, 0, stream>>>(
            router_logits, router_biases, bias_on_logits, routed_scale,
            topk_ids, topk_weights, M, num_experts, top_k, d_early_stop);
    } else if (use_router_w32 && num_experts <= 512 && top_k <= 16) {
        if (M <= 8) {
            nemochonk_router_topk_w32_e512_kernel<<<M, 32, 0, stream>>>(
                router_logits, router_biases, bias_on_logits, routed_scale,
                topk_ids, topk_weights, M, num_experts, top_k, d_early_stop);
        } else {
            nemochonk_router_topk_w32_e512_kernel<<<(M + 7) / 8, 256, 0, stream>>>(
                router_logits, router_biases, bias_on_logits, routed_scale,
                topk_ids, topk_weights, M, num_experts, top_k, d_early_stop);
        }
    } else if (num_experts <= 1024) {
        nemochonk_router_topk_smem_kernel<<<M, 256, 0, stream>>>(
            router_logits, router_biases, bias_on_logits, routed_scale,
            topk_ids, topk_weights, M, num_experts, top_k, d_early_stop);
    } else {
        nemochonk_router_topk_general_kernel<<<M, 256, 0, stream>>>(
            router_logits, router_biases, bias_on_logits, routed_scale,
            topk_ids, topk_weights, M, num_experts, top_k, d_early_stop);
    }
}

void launch_nemochonk_psr_rerank(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    const int32_t* expert_to_slot,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int num_experts, int top_k,
    int psr_cap, int psr_protect,
    uint64_t* d_rerank_count,
    cudaStream_t stream,
    bool allow_zero_cap,
    const int32_t* d_early_stop)
{
    const bool active = (psr_cap > 0) || (allow_zero_cap && psr_cap == 0);
    if (M <= 0 || num_experts <= 0 || top_k <= 0 || !active ||
        router_logits == nullptr || expert_to_slot == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr) {
        return;
    }
    const int eff_protect = (allow_zero_cap && psr_cap == 0) ? 0 : psr_protect;
    nemochonk_psr_rerank_kernel<<<M, 256, 0, stream>>>(
        router_logits, router_biases, bias_on_logits, expert_to_slot,
        routed_scale, topk_ids, topk_weights,
        M, num_experts, top_k, psr_cap, eff_protect, d_rerank_count, d_early_stop);
}

uint64_t nemochonk_psr_rerank_cpu(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    const int32_t* expert_to_slot,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int num_experts, int top_k,
    int psr_cap, int psr_protect,
    bool allow_zero_cap)
{
    const bool active = (psr_cap > 0) || (allow_zero_cap && psr_cap == 0);
    if (M <= 0 || num_experts <= 0 || top_k <= 0 || !active ||
        router_logits == nullptr || expert_to_slot == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr) {
        return 0;
    }

    const int eff_k = std::min(top_k, num_experts);
    const int eff_protect = (allow_zero_cap && psr_cap == 0) ? 0 : psr_protect;
    const int prot = std::clamp(eff_protect, 0, eff_k);
    uint64_t total_replaced = 0;

    std::vector<float> scores(static_cast<size_t>(num_experts));
    std::vector<float> sel(static_cast<size_t>(num_experts));
    std::vector<uint8_t> in_topk(static_cast<size_t>(num_experts), 0);
    std::vector<int32_t> cold_pos;
    cold_pos.reserve(static_cast<size_t>(eff_k));
    std::vector<int32_t> cands;
    cands.reserve(static_cast<size_t>(eff_k));

    for (int m = 0; m < M; ++m) {
        const float* row = router_logits + static_cast<size_t>(m) * static_cast<size_t>(num_experts);
        int32_t* ids_dst = topk_ids + static_cast<size_t>(m) * static_cast<size_t>(top_k);
        float* w_dst = topk_weights + static_cast<size_t>(m) * static_cast<size_t>(top_k);

        for (int e = 0; e < num_experts; ++e) {
            const float b = router_biases ? router_biases[e] : 0.0f;
            if (bias_on_logits) {
                const float s = sigmoid_safe(row[e] + b);
                scores[static_cast<size_t>(e)] = s;
                sel[static_cast<size_t>(e)] = s;
            } else {
                const float s = sigmoid_safe(row[e]);
                scores[static_cast<size_t>(e)] = s;
                sel[static_cast<size_t>(e)] = s + b;
            }
        }

        cold_pos.clear();
        std::fill(in_topk.begin(), in_topk.end(), static_cast<uint8_t>(0));
        for (int k = 0; k < eff_k; ++k) {
            const int32_t e = ids_dst[k];
            if (e >= 0 && e < num_experts) {
                in_topk[static_cast<size_t>(e)] = 1;
                if (k >= prot && expert_to_slot[e] < 0) {
                    cold_pos.push_back(k);
                }
            }
        }

        if (static_cast<int>(cold_pos.size()) <= psr_cap) {
            continue;
        }

        // Sort cold positions by (sel desc, expert_id asc, pos asc)
        std::sort(cold_pos.begin(), cold_pos.end(), [&](int32_t pa, int32_t pb) {
            const int32_t ea = ids_dst[pa];
            const int32_t eb = ids_dst[pb];
            const float sa = sel[static_cast<size_t>(ea)];
            const float sb = sel[static_cast<size_t>(eb)];
            if (sa != sb) return sa > sb;
            if (ea != eb) return ea < eb;
            return pa < pb;
        });

        const int n_excess = static_cast<int>(cold_pos.size()) - psr_cap;
        cands.clear();
        for (int r = 0; r < n_excess; ++r) {
            float bv = -FLT_MAX;
            int32_t bi = num_experts;
            for (int e = 0; e < num_experts; ++e) {
                if (expert_to_slot[e] < 0 || in_topk[static_cast<size_t>(e)]) {
                    continue;
                }
                const float v = sel[static_cast<size_t>(e)];
                if (v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            if (bi >= num_experts) {
                break;
            }
            in_topk[static_cast<size_t>(bi)] = 1;
            cands.push_back(bi);
        }

        const int n_found = static_cast<int>(cands.size());
        if (n_found <= 0) {
            continue;
        }
        const int start = n_excess - n_found;
        for (int i = 0; i < n_found; ++i) {
            ids_dst[cold_pos[static_cast<size_t>(psr_cap + start + i)]] = cands[static_cast<size_t>(i)];
        }

        float sum_w = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            const int32_t e = ids_dst[k];
            const float sc = (e >= 0 && e < num_experts) ? scores[static_cast<size_t>(e)] : 0.0f;
            w_dst[k] = sc;
            sum_w += sc;
        }
        const float norm = routed_scale / std::max(sum_w, 1e-20f);
        for (int k = 0; k < eff_k; ++k) {
            w_dst[k] *= norm;
        }
        total_replaced += static_cast<uint64_t>(n_found);
    }

    return total_replaced;
}

// ============================================================================
// 6. Deterministic CPU FP32 Reference Implementations
// ============================================================================
namespace cpu_ref {

void wide_res_init_cpu(
    const float* emb,
    float* streams,
    int M, int H, int num_res)
{
    for (int m = 0; m < M; ++m) {
        const float* src = emb + static_cast<size_t>(m) * static_cast<size_t>(H);
        for (int s = 0; s < num_res; ++s) {
            float* dst = streams + (static_cast<size_t>(m) * num_res + s) * static_cast<size_t>(H);
            std::memcpy(dst, src, static_cast<size_t>(H) * sizeof(float));
        }
    }
}

void wide_res_read_rmsnorm_cpu(
    const float* streams,
    const float* read_logit,
    const float* norm_w,
    float* out,
    int M, int H, int num_res, float eps)
{
    if (M <= 0 || H <= 0 || num_res <= 0) {
        return;
    }
    std::vector<float> r(static_cast<size_t>(num_res));
    for (int s = 0; s < num_res; ++s) {
        r[static_cast<size_t>(s)] = sigmoid_safe(read_logit[s]);
    }

    std::vector<float> mix(static_cast<size_t>(H));
    for (int m = 0; m < M; ++m) {
        const float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
        double sq = 0.0;
        for (int d = 0; d < H; ++d) {
            float acc = 0.0f;
            for (int s = 0; s < num_res; ++s) {
                acc += r[static_cast<size_t>(s)] * base[static_cast<size_t>(s) * static_cast<size_t>(H) + d];
            }
            mix[static_cast<size_t>(d)] = acc;
            sq += static_cast<double>(acc) * static_cast<double>(acc);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(H)) + eps);
        float* dst = out + static_cast<size_t>(m) * static_cast<size_t>(H);
        for (int d = 0; d < H; ++d) {
            dst[d] = mix[static_cast<size_t>(d)] * inv * (norm_w ? norm_w[d] : 1.0f);
        }
    }
}

void wide_res_read_rmsnorm(
    const float* residuals,
    const float* read_logits,
    const float* norm_w,
    float* out_normed,
    int M, int num_residuals, int dim, float eps)
{
    wide_res_read_rmsnorm_cpu(residuals, read_logits, norm_w, out_normed, M, dim, num_residuals, eps);
}

void wide_res_write_cpu(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    int M, int H, int num_res)
{
    if (M <= 0 || H <= 0 || num_res <= 0) {
        return;
    }
    std::vector<float> w(static_cast<size_t>(num_res));
    std::vector<float> ret(static_cast<size_t>(num_res));
    for (int s = 0; s < num_res; ++s) {
        w[static_cast<size_t>(s)] = 2.0f * sigmoid_safe(write_logit[s]);
        ret[static_cast<size_t>(s)] = 1.0f - max_forget * sigmoid_neg_safe(retention_logit[s]);
    }
    for (int m = 0; m < M; ++m) {
        const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
        float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
        for (int d = 0; d < H; ++d) {
            const float u = (update ? update[tok_off + d] : 0.0f) +
                            (extra_update ? extra_update[tok_off + d] : 0.0f);
            for (int s = 0; s < num_res; ++s) {
                const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + d;
                base[off] = base[off] * ret[static_cast<size_t>(s)] + u * w[static_cast<size_t>(s)];
            }
        }
    }
}

void wide_res_write_and_dual_read_rmsnorm_cpu(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps)
{
    wide_res_write_cpu(streams, update, extra_update, write_logit, retention_logit, max_forget, M, H, num_res);
    if (out1 != nullptr && read_logit1 != nullptr) {
        wide_res_read_rmsnorm_cpu(streams, read_logit1, norm_w1, out1, M, H, num_res, eps);
    }
    if (out2 != nullptr && read_logit2 != nullptr) {
        wide_res_read_rmsnorm_cpu(streams, read_logit2, norm_w2, out2, M, H, num_res, eps);
    }
}

void clamped_relu2_cpu(float* x, size_t n, float clamp_scale) {
    for (size_t i = 0; i < n; ++i) {
        x[i] = nemochonk_clamped_relu2(x[i], clamp_scale);
    }
}

void rmsnorm_f32_cpu(const float* x, const float* w, float* out, int M, int H, float eps) {
    if (M <= 0 || H <= 0) {
        return;
    }
    for (int m = 0; m < M; ++m) {
        const float* src = x + static_cast<size_t>(m) * static_cast<size_t>(H);
        float* dst = out + static_cast<size_t>(m) * static_cast<size_t>(H);
        double sq = 0.0;
        for (int d = 0; d < H; ++d) {
            sq += static_cast<double>(src[d]) * static_cast<double>(src[d]);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(H)) + eps);
        for (int d = 0; d < H; ++d) {
            dst[d] = src[d] * inv * (w ? w[d] : 1.0f);
        }
    }
}

void layernorm_f32_cpu(const float* x, const float* w, const float* b, float* out, int M, int H, float eps) {
    if (M <= 0 || H <= 0) {
        return;
    }
    for (int m = 0; m < M; ++m) {
        const float* src = x + static_cast<size_t>(m) * static_cast<size_t>(H);
        float* dst = out + static_cast<size_t>(m) * static_cast<size_t>(H);
        double sum = 0.0;
        for (int d = 0; d < H; ++d) {
            sum += static_cast<double>(src[d]);
        }
        const float mean = static_cast<float>(sum / static_cast<double>(H));
        double var_sum = 0.0;
        for (int d = 0; d < H; ++d) {
            const float diff = src[d] - mean;
            var_sum += static_cast<double>(diff) * static_cast<double>(diff);
        }
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum / static_cast<double>(H)) + eps);
        for (int d = 0; d < H; ++d) {
            dst[d] = (src[d] - mean) * inv_std * (w ? w[d] : 1.0f) + (b ? b[d] : 0.0f);
        }
    }
}

void vec_add_f32_cpu(const float* a, const float* b, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

void gdp_conv1d_silu_cpu(
    float* qkv_f32,
    const float* conv_w_f32,
    float* conv_state_f32,
    int M, int C, int conv_k,
    float* state_hist,
    size_t hist_stride)
{
    if (M <= 0 || C <= 0 || conv_k <= 0) {
        return;
    }
    const int state_len = conv_k - 1;
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < C; ++c) {
            const float* w_c = conv_w_f32 + static_cast<size_t>(c) * static_cast<size_t>(conv_k);
            float* st_c = conv_state_f32 + static_cast<size_t>(c) * static_cast<size_t>(state_len);
            const size_t off = static_cast<size_t>(m) * static_cast<size_t>(C) + c;
            const float x = qkv_f32[off];
            float dot = w_c[conv_k - 1] * x;
            for (int k = 0; k < state_len; ++k) {
                dot += w_c[k] * st_c[k];
            }
            qkv_f32[off] = silu_safe(dot);
            for (int k = 0; k + 1 < state_len; ++k) {
                st_c[k] = st_c[k + 1];
            }
            if (state_len > 0) {
                st_c[state_len - 1] = x;
            }
            if (state_hist && m < M - 1) {
                float* sh = state_hist + static_cast<size_t>(m) * hist_stride +
                            static_cast<size_t>(c) * static_cast<size_t>(state_len);
                for (int k = 0; k < state_len; ++k) {
                    sh[k] = st_c[k];
                }
            }
        }
    }
}

void gdp_compute_gates_cpu(
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float* g_out,
    float* beta_out,
    int M, int V_HEADS, int num_householder,
    float decay_shift,
    float gdp_cder_ratio)
{
    if (M <= 0 || V_HEADS <= 0 || num_householder <= 0) {
        return;
    }
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < V_HEADS; ++h) {
            const int gh_idx = m * V_HEADS + h;
            const float raw = decay_raw[gh_idx] + (dt_bias ? dt_bias[h] : 0.0f);
            float g = -std::exp(a_log[h]) * softplus_safe(raw);
            if (has_lower_bound) {
                g = std::max(g, lower_bound);
            }
            if (decay_shift != 0.0f) {
                g = std::min(g + decay_shift, 0.0f);
            }
            g = apply_gdp_cder_f32(g, gdp_cder_ratio);
            g_out[gh_idx] = g;
            for (int u = 0; u < num_householder; ++u) {
                const int b_idx = gh_idx * num_householder + u;
                beta_out[b_idx] = sigmoid_safe(beta_raw[b_idx]);
            }
        }
    }
}

void gdp_recurrence_h3_cpu(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    float* state_hist,
    size_t hist_stride)
{
    if (M <= 0 || H_QK <= 0 || H_V <= 0 || DK <= 0 || DV <= 0 || num_householder <= 0) {
        return;
    }
    const size_t q_dim = static_cast<size_t>(H_QK) * static_cast<size_t>(DK);
    const size_t k_dim = static_cast<size_t>(H_QK) * static_cast<size_t>(num_householder) * static_cast<size_t>(DK);
    const size_t v_dim = static_cast<size_t>(H_V) * static_cast<size_t>(num_householder) * static_cast<size_t>(DV);
    const size_t qkv_dim = q_dim + k_dim + v_dim;
    const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(DK));

    std::vector<float> q_norm(static_cast<size_t>(DK));
    std::vector<float> k_norm(static_cast<size_t>(DK));
    std::vector<float> v_pred(static_cast<size_t>(DV));

    for (int m = 0; m < M; ++m) {
        const float* row = qkv_convolved + static_cast<size_t>(m) * qkv_dim;
        for (int h = 0; h < H_V; ++h) {
            const int h_qk = (h * H_QK) / H_V;
            float* S = state_f32 + static_cast<size_t>(h) * static_cast<size_t>(DV) * static_cast<size_t>(DK);

            // 1. L2-norm q scaled by 1/sqrt(DK)
            const float* q_ptr = row + static_cast<size_t>(h_qk) * static_cast<size_t>(DK);
            double q_sq = 0.0;
            for (int j = 0; j < DK; ++j) {
                q_sq += static_cast<double>(q_ptr[j]) * static_cast<double>(q_ptr[j]);
            }
            const float q_inv = (1.0f / std::sqrt(static_cast<float>(q_sq) + 1e-6f)) * inv_sqrt_dk;
            for (int j = 0; j < DK; ++j) {
                q_norm[static_cast<size_t>(j)] = q_ptr[j] * q_inv;
            }

            const float g_exp = std::exp(g_f32[static_cast<size_t>(m) * H_V + h]);

            // 2. Householder steps u = 0..R-1
            for (int u = 0; u < num_householder; ++u) {
                const float* k_ptr = row + q_dim + (static_cast<size_t>(h_qk) * num_householder + u) * static_cast<size_t>(DK);
                const float* v_ptr = row + q_dim + k_dim + (static_cast<size_t>(h) * num_householder + u) * static_cast<size_t>(DV);
                const float beta_u = beta_f32[(static_cast<size_t>(m) * H_V + h) * num_householder + u];

                double k_sq = 0.0;
                for (int j = 0; j < DK; ++j) {
                    k_sq += static_cast<double>(k_ptr[j]) * static_cast<double>(k_ptr[j]);
                }
                const float k_inv = 1.0f / std::sqrt(static_cast<float>(k_sq) + 1e-6f);
                for (int j = 0; j < DK; ++j) {
                    k_norm[static_cast<size_t>(j)] = k_ptr[j] * k_inv;
                }

                if (u == 0) {
                    const size_t elems = static_cast<size_t>(DV) * static_cast<size_t>(DK);
                    for (size_t idx = 0; idx < elems; ++idx) {
                        S[idx] *= g_exp;
                    }
                }

                for (int i = 0; i < DV; ++i) {
                    float* s_row = S + static_cast<size_t>(i) * static_cast<size_t>(DK);
                    float vp = 0.0f;
                    for (int j = 0; j < DK; ++j) {
                        vp += s_row[j] * k_norm[static_cast<size_t>(j)];
                    }
                    v_pred[static_cast<size_t>(i)] = vp;
                }

                for (int i = 0; i < DV; ++i) {
                    float* s_row = S + static_cast<size_t>(i) * static_cast<size_t>(DK);
                    const float dv = beta_u * (v_ptr[i] - v_pred[static_cast<size_t>(i)]);
                    for (int j = 0; j < DK; ++j) {
                        s_row[j] += dv * k_norm[static_cast<size_t>(j)];
                    }
                }
            }

            // 3. Output query projection after u = R - 1
            float* o_ptr = out_f32 + (static_cast<size_t>(m) * H_V + h) * static_cast<size_t>(DV);
            for (int i = 0; i < DV; ++i) {
                const float* s_row = S + static_cast<size_t>(i) * static_cast<size_t>(DK);
                float op = 0.0f;
                for (int j = 0; j < DK; ++j) {
                    op += s_row[j] * q_norm[static_cast<size_t>(j)];
                }
                o_ptr[i] = op;
            }

            if (state_hist && m < M - 1) {
                const size_t elems = static_cast<size_t>(DV) * static_cast<size_t>(DK);
                float* sh = state_hist + static_cast<size_t>(m) * hist_stride + static_cast<size_t>(h) * elems;
                std::memcpy(sh, S, elems * sizeof(float));
            }
        }
    }
}

void gdp_mamba2_gate_and_norm_cpu(
    float* out_f32,
    const float* z_gate_f32,
    const float* o_norm_w,
    int M, int V_HEADS, int DV, float eps)
{
    if (M <= 0 || V_HEADS <= 0 || DV <= 0) {
        return;
    }
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < V_HEADS; ++h) {
            float* o_ptr = out_f32 + (static_cast<size_t>(m) * V_HEADS + h) * static_cast<size_t>(DV);
            const float* z_ptr = z_gate_f32 + (static_cast<size_t>(m) * V_HEADS + h) * static_cast<size_t>(DV);
            const float* w_ptr = o_norm_w ? (o_norm_w + static_cast<size_t>(h) * static_cast<size_t>(DV)) : nullptr;

            double sq = 0.0;
            for (int d = 0; d < DV; ++d) {
                const float val = o_ptr[d] * silu_safe(z_ptr[d]);
                o_ptr[d] = val;
                sq += static_cast<double>(val) * static_cast<double>(val);
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(DV)) + eps);
            for (int d = 0; d < DV; ++d) {
                o_ptr[d] *= inv * (w_ptr ? w_ptr[d] : 1.0f);
            }
        }
    }
}

void gdp_state_quant_vaxis_i8_cpu(
    const float* state_f32,
    int8_t* out_q,
    float* out_scale_f32,
    int num_heads_total,
    int DK,
    int DV)
{
    if (!state_f32 || !out_q || !out_scale_f32 || num_heads_total <= 0 || DK <= 0 || DV <= 0) {
        return;
    }
    for (int h = 0; h < num_heads_total; ++h) {
        const size_t head_off = static_cast<size_t>(h) * static_cast<size_t>(DV) * static_cast<size_t>(DK);
        const float* src_head = state_f32 + head_off;
        int8_t* dst_head = out_q + head_off;
        for (int dk = 0; dk < DK; ++dk) {
            float amax = 0.0f;
            for (int dv = 0; dv < DV; ++dv) {
                const float v = src_head[static_cast<size_t>(dv) * static_cast<size_t>(DK) + static_cast<size_t>(dk)];
                amax = std::max(amax, std::fabs(v));
            }
            const float sc_f32 = (amax > 0.0f) ? std::max(amax / 127.0f, 1e-30f) : 0.0f;
            out_scale_f32[static_cast<size_t>(h) * static_cast<size_t>(DK) + static_cast<size_t>(dk)] = sc_f32;

            for (int dv = 0; dv < DV; ++dv) {
                const size_t off = static_cast<size_t>(dv) * static_cast<size_t>(DK) + static_cast<size_t>(dk);
                const float q_f = (sc_f32 > 0.0f) ? (src_head[off] / sc_f32) : 0.0f;
                dst_head[off] = nc_round_clamp_i8(q_f);
            }
        }
    }
}

void gdp_state_dequant_vaxis_i8_cpu(
    const int8_t* q_in,
    const float* scale_f32,
    float* out_state_f32,
    int num_heads_total,
    int DK,
    int DV)
{
    if (!q_in || !scale_f32 || !out_state_f32 || num_heads_total <= 0 || DK <= 0 || DV <= 0) {
        return;
    }
    for (int h = 0; h < num_heads_total; ++h) {
        const size_t head_off = static_cast<size_t>(h) * static_cast<size_t>(DV) * static_cast<size_t>(DK);
        const int8_t* src_head = q_in + head_off;
        float* dst_head = out_state_f32 + head_off;
        for (int dk = 0; dk < DK; ++dk) {
            const float sc_f32 = scale_f32[static_cast<size_t>(h) * static_cast<size_t>(DK) + static_cast<size_t>(dk)];
            for (int dv = 0; dv < DV; ++dv) {
                const size_t off = static_cast<size_t>(dv) * static_cast<size_t>(DK) + static_cast<size_t>(dk);
                dst_head[off] = static_cast<float>(src_head[off]) * sc_f32;
            }
        }
    }
}

void dsa_kv_quant_store_fp8_cpu(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    int past_len, int M, int max_seq, int D)
{
    if (M <= 0 || D <= 0) {
        return;
    }
    const int n_groups = (D + DSA_KV_QUANT_GROUP - 1) / DSA_KV_QUANT_GROUP;
    const size_t row_bytes = dsa_kv_row_bytes(D);

    for (int m = 0; m < M; ++m) {
        const int pos = past_len + m;
        if (pos < 0 || pos >= max_seq) {
            continue;
        }
        const float* k_src = k_in + static_cast<size_t>(m) * static_cast<size_t>(D);
        const float* v_src = v_in + static_cast<size_t>(m) * static_cast<size_t>(D);
        uint8_t* row_dst = kv_cache_bytes + static_cast<size_t>(pos) * row_bytes;
        uint8_t* k_dst = row_dst;
        uint8_t* v_dst = row_dst + D;
        uint8_t* sc_dst = row_dst + 2 * static_cast<size_t>(D);

        for (int kv_idx = 0; kv_idx < 2; ++kv_idx) {
            const float* src = (kv_idx == 0) ? k_src : v_src;
            uint8_t* dst = (kv_idx == 0) ? k_dst : v_dst;
            for (int g = 0; g < n_groups; ++g) {
                const int g_start = g * DSA_KV_QUANT_GROUP;
                const int g_end = std::min(D, g_start + DSA_KV_QUANT_GROUP);
                float amax = 0.0f;
                for (int d = g_start; d < g_end; ++d) {
                    amax = std::max(amax, std::fabs(src[d]));
                }
                const float sc = compute_ue8m0_scale_f32(amax);
                const float inv_sc = 1.0f / sc;
                for (int d = g_start; d < g_end; ++d) {
                    dst[d] = nemochonk_f32_to_fp8_e4m3fn_rtne(src[d] * inv_sc);
                }
                std::memcpy(sc_dst + static_cast<size_t>(kv_idx * n_groups + g) * sizeof(float), &sc, sizeof(float));
            }
        }
    }
}

void dsa_idx_q_prepare_cpu(
    const float* iq_in,
    const float* iw_in,
    float* iq_out,
    float* iw_scaled_out,
    int M, int idx_h, int idx_d)
{
    if (M <= 0 || idx_h <= 0 || idx_d <= 0) {
        return;
    }
    const float iw_scale = 1.0f / std::sqrt(static_cast<float>(idx_h * idx_d));
    const size_t n_w = static_cast<size_t>(M) * static_cast<size_t>(idx_h);
    for (size_t i = 0; i < n_w; ++i) {
        iw_scaled_out[i] = iw_in[i] * iw_scale;
    }
    if (iq_out != nullptr && iq_out != iq_in) {
        std::memcpy(iq_out, iq_in, n_w * static_cast<size_t>(idx_d) * sizeof(float));
    }
}

void dsa_idx_k_quant_store_fp8_cpu(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    int past_len, int M, int max_seq, int idx_d)
{
    if (M <= 0 || idx_d <= 0) {
        return;
    }
    const size_t row_bytes = dsa_idx_k_row_bytes(idx_d);
    std::vector<float> kn(static_cast<size_t>(idx_d));

    for (int m = 0; m < M; ++m) {
        const int pos = past_len + m;
        if (pos < 0 || pos >= max_seq) {
            continue;
        }
        const float* src = ik_in + static_cast<size_t>(m) * static_cast<size_t>(idx_d);
        double sum = 0.0;
        for (int d = 0; d < idx_d; ++d) {
            sum += static_cast<double>(src[d]);
        }
        const float mean = static_cast<float>(sum / static_cast<double>(idx_d));
        double var_sum = 0.0;
        for (int d = 0; d < idx_d; ++d) {
            const float diff = src[d] - mean;
            var_sum += static_cast<double>(diff) * static_cast<double>(diff);
        }
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum / static_cast<double>(idx_d)) + norm_eps);

        float amax = 0.0f;
        for (int d = 0; d < idx_d; ++d) {
            const float v = (src[d] - mean) * inv_std * (k_norm_w ? k_norm_w[d] : 1.0f) +
                            (k_norm_b ? k_norm_b[d] : 0.0f);
            kn[static_cast<size_t>(d)] = v;
            amax = std::max(amax, std::fabs(v));
        }

        const float sc = compute_ue8m0_scale_f32(amax);
        const float inv_sc = 1.0f / sc;
        uint8_t* row_dst = idx_k_cache_bytes + static_cast<size_t>(pos) * row_bytes;
        for (int d = 0; d < idx_d; ++d) {
            row_dst[d] = nemochonk_f32_to_fp8_e4m3fn_rtne(kn[static_cast<size_t>(d)] * inv_sc);
        }
        std::memcpy(row_dst + idx_d, &sc, sizeof(float));
    }
}

void dsa_idx_score_topk_cpu(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* scores_scratch,
    int32_t* topk_idx,
    int32_t* topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk)
{
    if (M <= 0) {
        return;
    }
    if (past_len + M <= topk) {
        for (int m = 0; m < M; ++m) {
            topk_counts[m] = past_len + m + 1;
        }
        return;
    }

    const size_t row_bytes = dsa_idx_k_row_bytes(idx_d);
    const size_t score_stride = static_cast<size_t>(past_len + M);
    std::vector<float> tmp_scores;
    if (scores_scratch == nullptr) {
        tmp_scores.resize(score_stride);
    }
    std::vector<float> k_deq(static_cast<size_t>(idx_d));
    std::vector<int32_t> order;

    for (int m = 0; m < M; ++m) {
        const int seq_len = past_len + m + 1;
        if (topk <= 0) {
            topk_counts[m] = 0;
            continue;
        }
        if (seq_len <= topk) {
            topk_counts[m] = seq_len;
            continue;
        }

        float* sc = scores_scratch ? (scores_scratch + static_cast<size_t>(m) * score_stride) : tmp_scores.data();
        const float* q_m = iq + static_cast<size_t>(m) * static_cast<size_t>(idx_h) * static_cast<size_t>(idx_d);
        const float* w_m = iw_scaled + static_cast<size_t>(m) * static_cast<size_t>(idx_h);

        for (int j = 0; j < seq_len; ++j) {
            const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
            float k_scale;
            std::memcpy(&k_scale, k_row + idx_d, sizeof(float));
            for (int d = 0; d < idx_d; ++d) {
                k_deq[static_cast<size_t>(d)] = nemochonk_fp8_e4m3fn_to_f32(k_row[d]) * k_scale;
            }
            float s_total = 0.0f;
            for (int h = 0; h < idx_h; ++h) {
                const float* q_h = q_m + static_cast<size_t>(h) * static_cast<size_t>(idx_d);
                float dot = 0.0f;
                for (int d = 0; d < idx_d; ++d) {
                    dot += q_h[d] * k_deq[static_cast<size_t>(d)];
                }
                s_total += w_m[h] * std::max(0.0f, dot);
            }
            sc[j] = s_total;
        }

        order.resize(static_cast<size_t>(seq_len));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(
            order.begin(),
            order.begin() + topk,
            order.end(),
            [sc](int32_t a, int32_t b) {
                if (sc[a] != sc[b]) {
                    return sc[a] > sc[b];
                }
                return a < b;
            });

        int32_t* dst = topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk);
        std::memcpy(dst, order.data(), static_cast<size_t>(topk) * sizeof(int32_t));
        topk_counts[m] = topk;
    }
}

void dsa_sparse_mqa_cpu(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* topk_idx,
    const int32_t* topk_counts,
    float* out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale)
{
    if (M <= 0 || n_heads <= 0 || D <= 0) {
        return;
    }
    const int n_groups = (D + DSA_KV_QUANT_GROUP - 1) / DSA_KV_QUANT_GROUP;
    const size_t row_bytes = dsa_kv_row_bytes(D);

    std::vector<float> logits;
    std::vector<int> pos_list;
    std::vector<float> k_scales(static_cast<size_t>(n_groups));
    std::vector<float> v_scales(static_cast<size_t>(n_groups));

    for (int m = 0; m < M; ++m) {
        const int seq_len = past_len + m + 1;
        const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);

        pos_list.clear();
        if (!use_sparse) {
            pos_list.resize(static_cast<size_t>(seq_len));
            std::iota(pos_list.begin(), pos_list.end(), 0);
        } else {
            const int n_sel = topk_counts ? std::min(topk_counts[m], topk_cap) : topk_cap;
            const int32_t* idx_row = topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap);
            for (int k = 0; k < n_sel; ++k) {
                if (idx_row[k] >= 0 && idx_row[k] < seq_len) {
                    pos_list.push_back(idx_row[k]);
                }
            }
        }

        const size_t n_att = pos_list.size();
        logits.resize(n_att);

        for (int qh = 0; qh < n_heads; ++qh) {
            const size_t q_base = (static_cast<size_t>(m) * n_heads + qh) * static_cast<size_t>(D);
            const float* q_ptr = q_in + q_base;
            float* o_ptr = out_f32 + q_base;
            std::fill(o_ptr, o_ptr + D, 0.0f);

            if (n_att == 0) {
                continue;
            }

            float max_l = -FLT_MAX;
            for (size_t idx = 0; idx < n_att; ++idx) {
                const uint8_t* row = kv_cache_bytes + static_cast<size_t>(pos_list[idx]) * row_bytes;
                const uint8_t* sc_ptr = row + 2 * static_cast<size_t>(D);
                std::memcpy(k_scales.data(), sc_ptr, static_cast<size_t>(n_groups) * sizeof(float));

                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    const int g = d / DSA_KV_QUANT_GROUP;
                    dot += (q_ptr[d] * scale) * (nemochonk_fp8_e4m3fn_to_f32(row[d]) * k_scales[static_cast<size_t>(g)]);
                }
                logits[idx] = dot;
                max_l = std::max(max_l, dot);
            }

            double sum_exp = 0.0;
            for (size_t idx = 0; idx < n_att; ++idx) {
                const float w = std::exp(logits[idx] - max_l);
                logits[idx] = w;
                sum_exp += static_cast<double>(w);
            }
            const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;

            for (size_t idx = 0; idx < n_att; ++idx) {
                const float p_w = logits[idx] * inv_sum;
                const uint8_t* row = kv_cache_bytes + static_cast<size_t>(pos_list[idx]) * row_bytes;
                const uint8_t* v_row = row + D;
                const uint8_t* sc_ptr = row + 2 * static_cast<size_t>(D);
                std::memcpy(v_scales.data(), sc_ptr + static_cast<size_t>(n_groups) * sizeof(float),
                            static_cast<size_t>(n_groups) * sizeof(float));
                for (int d = 0; d < D; ++d) {
                    const int g = d / DSA_KV_QUANT_GROUP;
                    o_ptr[d] += p_w * (nemochonk_fp8_e4m3fn_to_f32(v_row[d]) * v_scales[static_cast<size_t>(g)]);
                }
            }
        }
    }
}

void dsa_kv_quant_store_k4v2_cpu(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    int past_len, int M, int max_seq, int D)
{
    if (M <= 0 || D <= 0) {
        return;
    }
    const int n_groups = (D + DSA_KV_K4V2_GROUP - 1) / DSA_KV_K4V2_GROUP;
    const size_t k_packed_bytes = static_cast<size_t>((D + 1) / 2);
    const size_t v_packed_bytes = static_cast<size_t>((D + 3) / 4);
    const size_t row_bytes = dsa_kv_row_bytes_k4v2(D);

    for (int m = 0; m < M; ++m) {
        const int pos = past_len + m;
        if (pos < 0 || pos >= max_seq) {
            continue;
        }
        const float* k_src = k_in + static_cast<size_t>(m) * static_cast<size_t>(D);
        const float* v_src = v_in + static_cast<size_t>(m) * static_cast<size_t>(D);
        uint8_t* row_dst = kv_cache_bytes + static_cast<size_t>(pos) * row_bytes;
        uint8_t* k_dst = row_dst;
        uint8_t* v_dst = row_dst + k_packed_bytes;
        uint8_t* ks_dst = v_dst + v_packed_bytes;
        uint8_t* vs_dst = ks_dst + static_cast<size_t>(n_groups) * sizeof(uint16_t);
        uint8_t* vz_dst = vs_dst + static_cast<size_t>(n_groups) * sizeof(uint16_t);

        std::memset(k_dst, 0, k_packed_bytes);
        std::memset(v_dst, 0, v_packed_bytes);

        for (int g = 0; g < n_groups; ++g) {
            const int g_start = g * DSA_KV_K4V2_GROUP;
            const int g_end = std::min(D, g_start + DSA_KV_K4V2_GROUP);

            float amax = 0.0f;
            float vmin = FLT_MAX;
            float vmax = -FLT_MAX;
            for (int d = g_start; d < g_end; ++d) {
                amax = std::max(amax, std::fabs(k_src[d]));
                vmin = std::min(vmin, v_src[d]);
                vmax = std::max(vmax, v_src[d]);
            }

            const float raw_ks = std::min(std::max(amax * (1.0f / 7.0f), 1e-6f), 65504.0f);
            const uint16_t ks_bits = nc_f32_to_fp16_bits(raw_ks);
            const float ks = nc_fp16_bits_to_f32(ks_bits);
            const float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
            std::memcpy(ks_dst + static_cast<size_t>(g) * sizeof(uint16_t), &ks_bits, sizeof(uint16_t));

            const float eff_vmin = (vmin <= vmax) ? vmin : 0.0f;
            const float eff_vmax = (vmin <= vmax) ? vmax : 0.0f;
            const uint16_t vz_bits = nc_f32_to_fp16_bits(std::min(std::max(eff_vmin, -65504.0f), 65504.0f));
            const float vz = nc_fp16_bits_to_f32(vz_bits);
            const float raw_vs = std::min(std::max((eff_vmax - vz) * (1.0f / 3.0f), 1e-6f), 65504.0f);
            const uint16_t vs_bits = nc_f32_to_fp16_bits(raw_vs);
            const float vs = nc_fp16_bits_to_f32(vs_bits);
            const float inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
            std::memcpy(vs_dst + static_cast<size_t>(g) * sizeof(uint16_t), &vs_bits, sizeof(uint16_t));
            std::memcpy(vz_dst + static_cast<size_t>(g) * sizeof(uint16_t), &vz_bits, sizeof(uint16_t));

            for (int d = g_start; d < g_end; d += 2) {
                const uint32_t lo = static_cast<uint32_t>(nc_round_clamp_int(k_src[d] * inv_ks, -7.0f, 7.0f) + 8);
                const uint32_t hi = (d + 1 < g_end)
                    ? static_cast<uint32_t>(nc_round_clamp_int(k_src[d + 1] * inv_ks, -7.0f, 7.0f) + 8)
                    : 8u;
                k_dst[d >> 1] = static_cast<uint8_t>((lo & 0xFu) | ((hi & 0xFu) << 4));
            }
            for (int d = g_start; d < g_end; d += 4) {
                const uint32_t q0 = static_cast<uint32_t>(nc_round_clamp_int((v_src[d] - vz) * inv_vs, 0.0f, 3.0f));
                const uint32_t q1 = (d + 1 < g_end)
                    ? static_cast<uint32_t>(nc_round_clamp_int((v_src[d + 1] - vz) * inv_vs, 0.0f, 3.0f))
                    : 0u;
                const uint32_t q2 = (d + 2 < g_end)
                    ? static_cast<uint32_t>(nc_round_clamp_int((v_src[d + 2] - vz) * inv_vs, 0.0f, 3.0f))
                    : 0u;
                const uint32_t q3 = (d + 3 < g_end)
                    ? static_cast<uint32_t>(nc_round_clamp_int((v_src[d + 3] - vz) * inv_vs, 0.0f, 3.0f))
                    : 0u;
                v_dst[d >> 2] = static_cast<uint8_t>(
                    (q0 & 3u) | ((q1 & 3u) << 2) | ((q2 & 3u) << 4) | ((q3 & 3u) << 6));
            }
        }
    }
}

void dsa_sparse_mqa_k4v2_cpu(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* topk_idx,
    const int32_t* topk_counts,
    float* out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale)
{
    if (M <= 0 || n_heads <= 0 || D <= 0) {
        return;
    }
    const int n_groups = (D + DSA_KV_K4V2_GROUP - 1) / DSA_KV_K4V2_GROUP;
    const size_t k_packed_bytes = static_cast<size_t>((D + 1) / 2);
    const size_t v_packed_bytes = static_cast<size_t>((D + 3) / 4);
    const size_t row_bytes = dsa_kv_row_bytes_k4v2(D);

    std::vector<float> logits;
    std::vector<int> pos_list;
    std::vector<uint16_t> ks_bits(static_cast<size_t>(n_groups));
    std::vector<uint16_t> vs_bits(static_cast<size_t>(n_groups));
    std::vector<uint16_t> vz_bits(static_cast<size_t>(n_groups));

    for (int m = 0; m < M; ++m) {
        const int seq_len = past_len + m + 1;
        const bool use_sparse = (seq_len > topk_cap) && (topk_idx != nullptr);

        pos_list.clear();
        if (!use_sparse) {
            pos_list.resize(static_cast<size_t>(seq_len));
            std::iota(pos_list.begin(), pos_list.end(), 0);
        } else {
            const int n_sel = topk_counts ? std::min(topk_counts[m], topk_cap) : topk_cap;
            const int32_t* idx_row = topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap);
            for (int k = 0; k < n_sel; ++k) {
                if (idx_row[k] >= 0 && idx_row[k] < seq_len) {
                    pos_list.push_back(idx_row[k]);
                }
            }
        }

        const size_t n_att = pos_list.size();
        logits.resize(n_att);

        for (int qh = 0; qh < n_heads; ++qh) {
            const size_t q_base = (static_cast<size_t>(m) * n_heads + qh) * static_cast<size_t>(D);
            const float* q_ptr = q_in + q_base;
            float* o_ptr = out_f32 + q_base;
            std::fill(o_ptr, o_ptr + D, 0.0f);

            if (n_att == 0) {
                continue;
            }

            float max_l = -FLT_MAX;
            for (size_t idx = 0; idx < n_att; ++idx) {
                const uint8_t* row = kv_cache_bytes + static_cast<size_t>(pos_list[idx]) * row_bytes;
                const uint8_t* ks_ptr = row + k_packed_bytes + v_packed_bytes;
                std::memcpy(ks_bits.data(), ks_ptr, static_cast<size_t>(n_groups) * sizeof(uint16_t));

                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    const int g = d / DSA_KV_K4V2_GROUP;
                    const uint8_t kb = row[d >> 1];
                    const uint32_t nib = (d & 1) ? ((kb >> 4) & 0xFu) : (kb & 0xFu);
                    const float kv = (static_cast<float>(nib) - 8.0f) * nc_fp16_bits_to_f32(ks_bits[static_cast<size_t>(g)]);
                    dot += (q_ptr[d] * scale) * kv;
                }
                logits[idx] = dot;
                max_l = std::max(max_l, dot);
            }

            double sum_exp = 0.0;
            for (size_t idx = 0; idx < n_att; ++idx) {
                const float w = std::exp(logits[idx] - max_l);
                logits[idx] = w;
                sum_exp += static_cast<double>(w);
            }
            const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;

            for (size_t idx = 0; idx < n_att; ++idx) {
                const float p_w = logits[idx] * inv_sum;
                const uint8_t* row = kv_cache_bytes + static_cast<size_t>(pos_list[idx]) * row_bytes;
                const uint8_t* v_row = row + k_packed_bytes;
                const uint8_t* ks_ptr = v_row + v_packed_bytes;
                const uint8_t* vs_ptr = ks_ptr + static_cast<size_t>(n_groups) * sizeof(uint16_t);
                const uint8_t* vz_ptr = vs_ptr + static_cast<size_t>(n_groups) * sizeof(uint16_t);
                std::memcpy(vs_bits.data(), vs_ptr, static_cast<size_t>(n_groups) * sizeof(uint16_t));
                std::memcpy(vz_bits.data(), vz_ptr, static_cast<size_t>(n_groups) * sizeof(uint16_t));
                for (int d = 0; d < D; ++d) {
                    const int g = d / DSA_KV_K4V2_GROUP;
                    const uint8_t vb = v_row[d >> 2];
                    const uint32_t code = (vb >> ((d & 3) * 2)) & 3u;
                    const float vv = static_cast<float>(code) * nc_fp16_bits_to_f32(vs_bits[static_cast<size_t>(g)]) +
                                     nc_fp16_bits_to_f32(vz_bits[static_cast<size_t>(g)]);
                    o_ptr[d] += p_w * vv;
                }
            }
        }
    }
}

void router_topk_cpu(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int num_experts, int top_k)
{
    if (M <= 0 || num_experts <= 0 || top_k <= 0) {
        return;
    }
    std::vector<float> scores(static_cast<size_t>(num_experts));
    std::vector<float> sel(static_cast<size_t>(num_experts));
    std::vector<int32_t> order(static_cast<size_t>(num_experts));
    const int eff_k = std::min(top_k, num_experts);

    for (int m = 0; m < M; ++m) {
        const float* row = router_logits + static_cast<size_t>(m) * static_cast<size_t>(num_experts);
        for (int e = 0; e < num_experts; ++e) {
            const float b = router_biases ? router_biases[e] : 0.0f;
            if (bias_on_logits) {
                const float s = sigmoid_safe(row[e] + b);
                scores[static_cast<size_t>(e)] = s;
                sel[static_cast<size_t>(e)] = s;
            } else {
                const float s = sigmoid_safe(row[e]);
                scores[static_cast<size_t>(e)] = s;
                sel[static_cast<size_t>(e)] = s + b;
            }
        }

        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(
            order.begin(),
            order.begin() + eff_k,
            order.end(),
            [&sel](int32_t a, int32_t b) {
                const float va = sel[static_cast<size_t>(a)];
                const float vb = sel[static_cast<size_t>(b)];
                if (va != vb) {
                    return va > vb;
                }
                return a < b;
            });

        int32_t* ids_dst = topk_ids + static_cast<size_t>(m) * static_cast<size_t>(top_k);
        float* w_dst = topk_weights + static_cast<size_t>(m) * static_cast<size_t>(top_k);

        float sum_w = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            const int32_t eid = order[static_cast<size_t>(k)];
            ids_dst[k] = eid;
            const float w = scores[static_cast<size_t>(eid)];
            w_dst[k] = w;
            sum_w += w;
        }
        const float norm = routed_scale / std::max(sum_w, 1e-20f);
        for (int k = 0; k < eff_k; ++k) {
            w_dst[k] *= norm;
        }
        for (int k = eff_k; k < top_k; ++k) {
            ids_dst[k] = 0;
            w_dst[k] = 0.0f;
        }
    }
}

} // namespace cpu_ref
} // namespace nemochonk
} // namespace hf
