#include "nemochonk_q4_trunk.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#define Q4_TRUNK_CUDA_CHECK(call)                                                   \
    do {                                                                            \
        cudaError_t _err = (call);                                                  \
        if (_err != cudaSuccess) {                                                  \
            throw std::runtime_error(                                               \
                std::string("nemochonk_q4_trunk CUDA/HIP error at ") + __FILE__ +   \
                ":" + std::to_string(__LINE__) + ": " + cudaGetErrorString(_err));  \
        }                                                                           \
    } while (0)

namespace hf {
namespace nemochonk {

namespace {

// Portable streaming (non-temporal) weight load:
//   - AMD ROCm/HIP (__HIP_DEVICE_COMPILE__): __builtin_nontemporal_load on
//     scalar integer widths (avoids Clang vector-type overload issues).
//   - NVIDIA CUDA (__CUDA_ARCH__): __ldcs for 4/8/16-byte loads, __ldg for 2-byte.
template <typename T>
__device__ __forceinline__ T q4_ld_streaming(const T* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(T) == 2) {
        const uint16_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(ptr));
        T out;
        __builtin_memcpy(&out, &raw, sizeof(T));
        return out;
    } else if constexpr (sizeof(T) == 4) {
        const uint32_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr));
        T out;
        __builtin_memcpy(&out, &raw, sizeof(T));
        return out;
    } else if constexpr (sizeof(T) == 8) {
        const uint64_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr));
        T out;
        __builtin_memcpy(&out, &raw, sizeof(T));
        return out;
    } else if constexpr (sizeof(T) == 16) {
        const uint64_t lo = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr));
        const uint64_t hi = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr) + 1);
        const uint64_t pair[2] = {lo, hi};
        T out;
        __builtin_memcpy(&out, pair, sizeof(T));
        return out;
    } else {
        return *ptr;
    }
#elif defined(__CUDA_ARCH__)
    if constexpr (sizeof(T) == 2) {
        return __ldg(ptr);
    } else if constexpr (sizeof(T) == 4) {
        const uint32_t raw = __ldcs(reinterpret_cast<const uint32_t*>(ptr));
        T out;
        std::memcpy(&out, &raw, sizeof(T));
        return out;
    } else if constexpr (sizeof(T) == 8) {
        const unsigned long long raw = __ldcs(reinterpret_cast<const unsigned long long*>(ptr));
        T out;
        std::memcpy(&out, &raw, sizeof(T));
        return out;
    } else if constexpr (sizeof(T) == 16) {
        const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(ptr));
        T out;
        std::memcpy(&out, &raw, sizeof(T));
        return out;
    } else {
        return *ptr;
    }
#else
    return *ptr;
#endif
}

// Logical 32-lane sub-warp sum reduction.
// Portable across NVIDIA CUDA (warpSize=32) and AMD ROCm/HIP (both wave32
// on gfx1100 and wave64 on CDNA/wave64 targets via width=32 shuffle).
__device__ __forceinline__ float q4_warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ bool q4_argmax_better(float v, int32_t idx, float best_v, int32_t best_idx) {
    return (v > best_v) || (v == best_v && idx < best_idx);
}

// Unpack 8 offset-8 symmetric 4-bit nibbles from a uint32_t word into 8 floats ONCE
// so M=2..8 GEMM kernels never repeat bit-unpacking/int-to-float across M tokens.
__device__ __forceinline__ void q4_unpack8_f32(uint32_t w, float f[8]) {
    f[0] = static_cast<float>(static_cast<int>((w      ) & 0xFu) - 8);
    f[1] = static_cast<float>(static_cast<int>((w >>  4) & 0xFu) - 8);
    f[2] = static_cast<float>(static_cast<int>((w >>  8) & 0xFu) - 8);
    f[3] = static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8);
    f[4] = static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8);
    f[5] = static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8);
    f[6] = static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8);
    f[7] = static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8);
}

__device__ __forceinline__ float q4_dot8_f32(const float f[8], const float4& x0, const float4& x1) {
    float s = f[0] * x0.x;
    s = fmaf(f[1], x0.y, s);
    s = fmaf(f[2], x0.z, s);
    s = fmaf(f[3], x0.w, s);
    s = fmaf(f[4], x1.x, s);
    s = fmaf(f[5], x1.y, s);
    s = fmaf(f[6], x1.z, s);
    s = fmaf(f[7], x1.w, s);
    return s;
}

// Unpack 8 offset-8 symmetric 4-bit nibbles from a uint32_t word and FMA-dot with 8 FP32 activations
// using minimal live VGPRs (1 nibble decoded at a time — critical for M=1 occupancy).
__device__ __forceinline__ float q4_octo_dot_f32(uint32_t w, const float4& x0, const float4& x1) {
    float s = static_cast<float>(static_cast<int>(w & 0xFu) - 8) * x0.x;
    s = fmaf(static_cast<float>(static_cast<int>((w >>  4) & 0xFu) - 8), x0.y, s);
    s = fmaf(static_cast<float>(static_cast<int>((w >>  8) & 0xFu) - 8), x0.z, s);
    s = fmaf(static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8), x0.w, s);
    s = fmaf(static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8), x1.x, s);
    s = fmaf(static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8), x1.y, s);
    s = fmaf(static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8), x1.z, s);
    s = fmaf(static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8), x1.w, s);
    return s;
}

__device__ __forceinline__ float q4_group32_dot_f32(const uint4& w_vec, const float* x32) {
    const float4* x4 = reinterpret_cast<const float4*>(x32);
    float s = q4_octo_dot_f32(w_vec.x, x4[0], x4[1]);
    s += q4_octo_dot_f32(w_vec.y, x4[2], x4[3]);
    s += q4_octo_dot_f32(w_vec.z, x4[4], x4[5]);
    s += q4_octo_dot_f32(w_vec.w, x4[6], x4[7]);
    return s;
}

// ============================================================================
// M = 1 GEMV Kernels (128 threads = 4 logical 32-lane warps = 2 wave64s)
// ============================================================================

__global__ __launch_bounds__(128)
void q4_trunk_gemv_m1_kernel(
    const uint8_t* __restrict__ d_q4,
    const uint16_t* __restrict__ d_scales,
    const float* __restrict__ d_x,
    float* __restrict__ d_y,
    int rows,
    int cols,
    bool add_to_y)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int ng = cols >> 5;
    const uint4* w_row    = reinterpret_cast<const uint4*>(d_q4 + static_cast<size_t>(row) * static_cast<size_t>(cols >> 1));
    const uint16_t* s_row = d_scales + static_cast<size_t>(row) * static_cast<size_t>(ng);

    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const uint4 w_vec     = q4_ld_streaming(w_row + g);
        const uint16_t s_bits = q4_ld_streaming(s_row + g);
        const float sc        = q4_fp16_bits_to_f32(s_bits);
        acc = fmaf(q4_group32_dot_f32(w_vec, d_x + (g << 5)), sc, acc);
    }

    acc = q4_warp_sum32(acc);
    if (lane == 0) {
        if (add_to_y) d_y[row] += acc;
        else          d_y[row]  = acc;
    }
}

// Split-K M=1 GEMV for narrow row counts (rows <= 256, cols >= 1024):
// all 4 warps (128 threads) cooperate on a single output row.
__global__ __launch_bounds__(128)
void q4_trunk_gemv_m1_splitk_kernel(
    const uint8_t* __restrict__ d_q4,
    const uint16_t* __restrict__ d_scales,
    const float* __restrict__ d_x,
    float* __restrict__ d_y,
    int rows,
    int cols,
    bool add_to_y)
{
    const int row = blockIdx.x;
    if (row >= rows) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ng   = cols >> 5;

    const uint4* w_row    = reinterpret_cast<const uint4*>(d_q4 + static_cast<size_t>(row) * static_cast<size_t>(cols >> 1));
    const uint16_t* s_row = d_scales + static_cast<size_t>(row) * static_cast<size_t>(ng);

    float acc = 0.0f;
    for (int g = tid; g < ng; g += 128) {
        const uint4 w_vec     = q4_ld_streaming(w_row + g);
        const uint16_t s_bits = q4_ld_streaming(s_row + g);
        const float sc        = q4_fp16_bits_to_f32(s_bits);
        acc = fmaf(q4_group32_dot_f32(w_vec, d_x + (g << 5)), sc, acc);
    }

    acc = q4_warp_sum32(acc);
    __shared__ float s_part[4];
    if (lane == 0) {
        s_part[warp] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        if (add_to_y) d_y[row] += tot;
        else          d_y[row]  = tot;
    }
}

// ============================================================================
// Small-M GEMM Kernels (M = 2..8):
//   1) q4_trunk_gemm_small_m_lds_kernel<M_BATCH, R_ROWS>:
//      256 threads (8 warps) cooperatively stage a 1024-column activation tile
//      for all M tokens into bank-conflict-free LDS layout s_x[M][8][32] (float4),
//      then each warp computes R_ROWS output rows unpacking each Q4 weight nibble
//      ONCE and reusing it across all M tokens. Cuts L1 activation traffic 16x
//      and weight unpack ALU ops Mx while staying <= 40 VGPRs (full occupancy).
//   2) q4_trunk_gemm_small_m_splitk_kernel<M_BATCH>:
//      4-warp Split-K per row for small row counts (rows <= 1024, cols >= 1024).
// ============================================================================

template <int M_BATCH, int R_ROWS>
__global__ __launch_bounds__(256)
void q4_trunk_gemm_small_m_lds_kernel(
    const uint8_t* __restrict__ d_q4,
    const uint16_t* __restrict__ d_scales,
    const float* __restrict__ d_x,
    float* __restrict__ d_y,
    int rows,
    int cols,
    bool add_to_y)
{
    // Bank-conflict-free transposed float4 layout: [M_BATCH][8 float4s per grp32][32 groups]
    // For M_BATCH=4: 4 * 8 * 32 * 16 = 16 KiB LDS; for M_BATCH=8: 32 KiB LDS.
    __shared__ float4 s_x[M_BATCH][8][32];

    const int tid  = threadIdx.x;       // 0..255
    const int warp = tid >> 5;          // 0..7
    const int lane = tid & 31;          // 0..31
    const int row0 = (blockIdx.x * 8 + warp) * R_ROWS;

    const int ng = cols >> 5;
    const size_t w_stride = static_cast<size_t>(cols >> 1);
    const size_t s_stride = static_cast<size_t>(ng);

    const uint4* w_rows[R_ROWS];
    const uint16_t* s_rows[R_ROWS];
    float acc[R_ROWS][M_BATCH];
#pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
        const int rr = (row0 + r < rows) ? (row0 + r) : (rows - 1);
        w_rows[r] = reinterpret_cast<const uint4*>(d_q4 + static_cast<size_t>(rr) * w_stride);
        s_rows[r] = d_scales + static_cast<size_t>(rr) * s_stride;
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    const int ld_g = tid >> 3;   // 0..31 (group within 1024-col tile)
    const int ld_f = tid & 7;    // 0..7  (float4 within group32)

    for (int g0 = 0; g0 < ng; g0 += 32) {
        const int g_cnt = (ng - g0 < 32) ? (ng - g0) : 32;
        if (ld_g < g_cnt) {
            const size_t k_off = static_cast<size_t>((g0 + ld_g) << 5) + static_cast<size_t>(ld_f << 2);
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                s_x[m][ld_f][ld_g] = *reinterpret_cast<const float4*>(
                    d_x + static_cast<size_t>(m) * static_cast<size_t>(cols) + k_off);
            }
        }
        __syncthreads();

        if (row0 < rows && lane < g_cnt) {
            const int g = g0 + lane;
#pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                const uint4 w_vec = q4_ld_streaming(w_rows[r] + g);
                const float sc    = q4_fp16_bits_to_f32(q4_ld_streaming(s_rows[r] + g));
                const uint32_t words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
                float g_dot[M_BATCH];
#pragma unroll
                for (int m = 0; m < M_BATCH; ++m) g_dot[m] = 0.0f;

#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    float fw[8];
                    q4_unpack8_f32(words[s], fw);
#pragma unroll
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float4 xa = s_x[m][s * 2 + 0][lane];
                        const float4 xb = s_x[m][s * 2 + 1][lane];
                        g_dot[m] += q4_dot8_f32(fw, xa, xb);
                    }
                }
#pragma unroll
                for (int m = 0; m < M_BATCH; ++m) {
                    acc[r][m] = fmaf(g_dot[m], sc, acc[r][m]);
                }
            }
        }
        __syncthreads();
    }

    if (row0 < rows) {
#pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            const int row = row0 + r;
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const float v = q4_warp_sum32(acc[r][m]);
                if (lane == 0 && row < rows) {
                    const size_t y_idx = static_cast<size_t>(m) * static_cast<size_t>(rows) + static_cast<size_t>(row);
                    if (add_to_y) d_y[y_idx] += v;
                    else          d_y[y_idx]  = v;
                }
            }
        }
    }
}

template <int M_BATCH>
__global__ __launch_bounds__(128)
void q4_trunk_gemm_small_m_splitk_kernel(
    const uint8_t* __restrict__ d_q4,
    const uint16_t* __restrict__ d_scales,
    const float* __restrict__ d_x,
    float* __restrict__ d_y,
    int rows,
    int cols,
    bool add_to_y)
{
    const int row = blockIdx.x;
    if (row >= rows) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ng   = cols >> 5;

    const uint4* w_row    = reinterpret_cast<const uint4*>(d_q4 + static_cast<size_t>(row) * static_cast<size_t>(cols >> 1));
    const uint16_t* s_row = d_scales + static_cast<size_t>(row) * static_cast<size_t>(ng);

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = 0.0f;
    }

    for (int g = tid; g < ng; g += 128) {
        const uint4 w_vec  = q4_ld_streaming(w_row + g);
        const float sc     = q4_fp16_bits_to_f32(q4_ld_streaming(s_row + g));
        const uint32_t words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
        float g_dot[M_BATCH];
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) g_dot[m] = 0.0f;

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float fw[8];
            q4_unpack8_f32(words[s], fw);
            const size_t k_off = static_cast<size_t>((g << 5) + (s << 3));
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const float4* x4 = reinterpret_cast<const float4*>(
                    d_x + static_cast<size_t>(m) * static_cast<size_t>(cols) + k_off);
                g_dot[m] += q4_dot8_f32(fw, x4[0], x4[1]);
            }
        }
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc[m] = fmaf(g_dot[m], sc, acc[m]);
        }
    }

    __shared__ float s_part[4][M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        const float v = q4_warp_sum32(acc[m]);
        if (lane == 0) {
            s_part[warp][m] = v;
        }
    }
    __syncthreads();

    if (tid < M_BATCH) {
        const int m = tid;
        const float tot = s_part[0][m] + s_part[1][m] + s_part[2][m] + s_part[3][m];
        const size_t y_idx = static_cast<size_t>(m) * static_cast<size_t>(rows) + static_cast<size_t>(row);
        if (add_to_y) d_y[y_idx] += tot;
        else          d_y[y_idx]  = tot;
    }
}

// ============================================================================
// Dequantize Q4Sym32 -> Row-Major BF16 (for M > 8 cuBLAS/hipBLAS Prefill)
// ============================================================================

__global__ __launch_bounds__(256)
void q4_trunk_dequant_bf16_kernel(
    const uint8_t* __restrict__ d_q4,
    const uint16_t* __restrict__ d_scales,
    uint16_t* __restrict__ d_bf16,
    size_t total_groups)
{
    const size_t g = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (g >= total_groups) return;

    const uint4 wv     = q4_ld_streaming(reinterpret_cast<const uint4*>(d_q4) + g);
    const float sc     = q4_fp16_bits_to_f32(q4_ld_streaming(d_scales + g));
    uint4* out_ptr     = reinterpret_cast<uint4*>(d_bf16 + g * 32u);

    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t p = words[j];
        uint32_t out_w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q0 = static_cast<int>((p >> (k * 8 + 0)) & 0xFu) - 8;
            const int q1 = static_cast<int>((p >> (k * 8 + 4)) & 0xFu) - 8;
            const uint32_t b0 = static_cast<uint32_t>(q4_f32_to_bf16_bits(static_cast<float>(q0) * sc));
            const uint32_t b1 = static_cast<uint32_t>(q4_f32_to_bf16_bits(static_cast<float>(q1) * sc));
            out_w[k] = b0 | (b1 << 16);
        }
        out_ptr[j] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
}

// ============================================================================
// Fused M=1 GEMV + Argmax (2-Stage, Portable Wave32 / Wave64)
// ============================================================================

__global__ __launch_bounds__(128)
void q4_trunk_gemv_argmax_stage1_kernel(
    const uint8_t* __restrict__ d_q4,
    const uint16_t* __restrict__ d_scales,
    const float* __restrict__ d_x,
    float* __restrict__ d_block_vals,
    int32_t* __restrict__ d_block_idx,
    int rows,
    int cols,
    bool mask_reserved_992_995)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;

    float val = -INFINITY;
    if (row < rows && !(mask_reserved_992_995 && rows > 995 && row >= 992 && row <= 995)) {
        const int ng = cols >> 5;
        const uint4* w_row    = reinterpret_cast<const uint4*>(d_q4 + static_cast<size_t>(row) * static_cast<size_t>(cols >> 1));
        const uint16_t* s_row = d_scales + static_cast<size_t>(row) * static_cast<size_t>(ng);

        float acc = 0.0f;
        for (int g = lane; g < ng; g += 32) {
            const uint4 w_vec     = q4_ld_streaming(w_row + g);
            const uint16_t s_bits = q4_ld_streaming(s_row + g);
            const float sc        = q4_fp16_bits_to_f32(s_bits);
            acc = fmaf(q4_group32_dot_f32(w_vec, d_x + (g << 5)), sc, acc);
        }
        val = q4_warp_sum32(acc);
    }

    __shared__ float   s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0) {
        s_v[warp] = val;
        s_i[warp] = (row < rows) ? row : 0x7FFFFFFF;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float   bv = s_v[0];
        int32_t bi = s_i[0];
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (q4_argmax_better(s_v[j], s_i[j], bv, bi)) {
                bv = s_v[j];
                bi = s_i[j];
            }
        }
        d_block_vals[blockIdx.x] = bv;
        d_block_idx[blockIdx.x]  = bi;
    }
}

__global__ __launch_bounds__(256)
void q4_trunk_argmax_reduce_kernel(
    const float* __restrict__ d_vals,
    const int32_t* __restrict__ d_idxs,
    int32_t* __restrict__ d_out_idx,
    float* __restrict__ d_out_val,
    int nblocks)
{
    const int tid = threadIdx.x;
    float   bv = -INFINITY;
    int32_t bi = 0x7FFFFFFF;

    for (int i = tid; i < nblocks; i += 256) {
        const float   v   = d_vals[i];
        const int32_t idx = d_idxs[i];
        if (q4_argmax_better(v, idx, bv, bi)) {
            bv = v;
            bi = idx;
        }
    }

    // Logical 32-lane sub-warp argmax reduction (safe on both wave32 and wave64)
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off, 32);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off, 32);
        if (q4_argmax_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    if ((tid & 31) == 0) {
        s_v[tid >> 5] = bv;
        s_i[tid >> 5] = bi;
    }
    __syncthreads();

    if (tid == 0) {
        float   fv = s_v[0];
        int32_t fi = s_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (q4_argmax_better(s_v[w], s_i[w], fv, fi)) {
                fv = s_v[w];
                fi = s_i[w];
            }
        }
        *d_out_idx = (fi == 0x7FFFFFFF) ? 0 : fi;
        if (d_out_val != nullptr) {
            *d_out_val = fv;
        }
    }
}

void dispatch_q4_trunk_small_m(
    const Q4TrunkWeight& w,
    const float* d_x,
    float* d_y,
    int chunk_m,
    cudaStream_t stream,
    bool add_to_y)
{
    if (chunk_m == 1) {
        if (w.rows <= 256 && w.cols >= 1024) {
            q4_trunk_gemv_m1_splitk_kernel<<<w.rows, 128, 0, stream>>>(
                w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
        } else {
            const int blocks = (w.rows + 3) / 4;
            q4_trunk_gemv_m1_kernel<<<blocks, 128, 0, stream>>>(
                w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
        }
        Q4_TRUNK_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    const bool use_splitk = (w.rows <= 1024 && w.cols >= 1024);
    const bool use_r2     = (!use_splitk && w.rows >= 8192);
    auto launch_m = [&](auto m_tag) {
        constexpr int MB = decltype(m_tag)::value;
        if (use_splitk) {
            q4_trunk_gemm_small_m_splitk_kernel<MB><<<w.rows, 128, 0, stream>>>(
                w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
        } else if (use_r2) {
            const int blocks = (w.rows + 15) / 16;
            q4_trunk_gemm_small_m_lds_kernel<MB, 2><<<blocks, 256, 0, stream>>>(
                w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
        } else {
            const int blocks = (w.rows + 7) / 8;
            q4_trunk_gemm_small_m_lds_kernel<MB, 1><<<blocks, 256, 0, stream>>>(
                w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
        }
    };
    switch (chunk_m) {
        case 2: launch_m(std::integral_constant<int, 2>{}); break;
        case 3: launch_m(std::integral_constant<int, 3>{}); break;
        case 4: launch_m(std::integral_constant<int, 4>{}); break;
        case 5: launch_m(std::integral_constant<int, 5>{}); break;
        case 6: launch_m(std::integral_constant<int, 6>{}); break;
        case 7: launch_m(std::integral_constant<int, 7>{}); break;
        case 8: launch_m(std::integral_constant<int, 8>{}); break;
        default: break;
    }
    Q4_TRUNK_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace

// ============================================================================
// Public GPU Launcher Entry Points
// ============================================================================

void launch_q4_trunk_linear(
    const Q4TrunkWeight& w,
    const float* d_x,
    float* d_y,
    int M,
    cudaStream_t stream,
    bool add_to_y)
{
    if (M <= 0 || w.rows == 0 || w.cols == 0) {
        return;
    }
    if (!w.valid() || (w.cols & 31) != 0) {
        throw std::invalid_argument("launch_q4_trunk_linear: invalid Q4TrunkWeight (cols must be multiple of 32)");
    }
    if (d_x == nullptr || d_y == nullptr) {
        throw std::invalid_argument("launch_q4_trunk_linear: null activation/output buffer");
    }

    for (int m0 = 0; m0 < M; m0 += 8) {
        const int chunk = (M - m0 < 8) ? (M - m0) : 8;
        dispatch_q4_trunk_small_m(
            w,
            d_x + static_cast<size_t>(m0) * static_cast<size_t>(w.cols),
            d_y + static_cast<size_t>(m0) * static_cast<size_t>(w.rows),
            chunk,
            stream,
            add_to_y);
    }
}

void launch_q4_trunk_dequant_bf16(
    const Q4TrunkWeight& w,
    uint16_t* d_bf16,
    cudaStream_t stream)
{
    if (w.rows == 0 || w.cols == 0) {
        return;
    }
    if (!w.valid() || (w.cols & 31) != 0) {
        throw std::invalid_argument("launch_q4_trunk_dequant_bf16: invalid Q4TrunkWeight (cols must be multiple of 32)");
    }
    if (d_bf16 == nullptr) {
        throw std::invalid_argument("launch_q4_trunk_dequant_bf16: null destination buffer");
    }

    const size_t total_groups = static_cast<size_t>(w.rows) * static_cast<size_t>(w.cols >> 5);
    const int blocks          = static_cast<int>((total_groups + 255u) / 256u);
    q4_trunk_dequant_bf16_kernel<<<blocks, 256, 0, stream>>>(
        w.d_q4, w.d_scales, d_bf16, total_groups);
    Q4_TRUNK_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_q4_trunk_gemv_argmax_f32(
    const Q4TrunkWeight& w,
    const float* d_x,
    int32_t* d_out_idx,
    float* d_out_val,
    float* d_scratch_vals,
    int32_t* d_scratch_idx,
    cudaStream_t stream,
    bool mask_reserved_992_995)
{
    if (!w.valid() || (w.cols & 31) != 0) {
        throw std::invalid_argument("launch_q4_trunk_gemv_argmax_f32: invalid Q4TrunkWeight (cols must be multiple of 32)");
    }
    if (!d_x || !d_out_idx || !d_scratch_vals || !d_scratch_idx) {
        throw std::invalid_argument("launch_q4_trunk_gemv_argmax_f32: null pointer argument");
    }

    const int nblocks = q4_trunk_argmax_scratch_elems(w.rows);
    q4_trunk_gemv_argmax_stage1_kernel<<<nblocks, 128, 0, stream>>>(
        w.d_q4, w.d_scales, d_x, d_scratch_vals, d_scratch_idx, w.rows, w.cols,
        mask_reserved_992_995);
    Q4_TRUNK_CUDA_CHECK(cudaPeekAtLastError());

    q4_trunk_argmax_reduce_kernel<<<1, 256, 0, stream>>>(
        d_scratch_vals, d_scratch_idx, d_out_idx, d_out_val, nblocks);
    Q4_TRUNK_CUDA_CHECK(cudaPeekAtLastError());
}

namespace {

__global__ __launch_bounds__(256)
void q4_trunk_gather_rows_kernel(
    const uint8_t* __restrict__ src_q4,
    const uint16_t* __restrict__ src_scales,
    const int32_t* __restrict__ d_row_ids,
    uint8_t* __restrict__ dst_q4,
    uint16_t* __restrict__ dst_scales,
    int num_rows,
    int cols)
{
    const int dst_r = blockIdx.x;
    if (dst_r >= num_rows) return;
    const int src_r = d_row_ids[dst_r];
    const int q4_u4 = cols >> 5; // (cols / 2) / 16 == cols / 32
    const uint4* sq = reinterpret_cast<const uint4*>(src_q4 + static_cast<size_t>(src_r) * static_cast<size_t>(cols >> 1));
    uint4* dq = reinterpret_cast<uint4*>(dst_q4 + static_cast<size_t>(dst_r) * static_cast<size_t>(cols >> 1));
    for (int i = threadIdx.x; i < q4_u4; i += blockDim.x) {
        dq[i] = sq[i];
    }
    const int ng = cols >> 5;
    const uint16_t* ss = src_scales + static_cast<size_t>(src_r) * static_cast<size_t>(ng);
    uint16_t* ds = dst_scales + static_cast<size_t>(dst_r) * static_cast<size_t>(ng);
    for (int i = threadIdx.x; i < ng; i += blockDim.x) {
        ds[i] = ss[i];
    }
}

__device__ __forceinline__ void q4_online_lse_merge(
    float& bv, int32_t& bi, float& bl,
    float v, int32_t idx, float l)
{
    if (l <= 0.0f) return;
    if (bl <= 0.0f) {
        bv = v;
        bi = idx;
        bl = l;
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

template <bool INDIRECT>
__global__ __launch_bounds__(128)
void q4_trunk_gemv_argmax_prob_stage1_kernel(
    const uint8_t* __restrict__ d_q4,
    const uint16_t* __restrict__ d_scales,
    const float* __restrict__ d_x,
    const int32_t* __restrict__ d_row_ids,
    float* __restrict__ d_block_vals,
    int32_t* __restrict__ d_block_idx,
    float* __restrict__ d_block_sumexp,
    int num_rows,
    int cols,
    bool mask_reserved_992_995)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_r = blockIdx.x * 4 + warp;

    float val = -INFINITY;
    int32_t out_id = 0x7FFFFFFF;
    if (local_r < num_rows) {
        const int32_t cand_id = (d_row_ids != nullptr) ? d_row_ids[local_r] : local_r;
        if (!(mask_reserved_992_995 && cand_id >= 992 && cand_id <= 995)) {
            const int src_row = INDIRECT ? d_row_ids[local_r] : local_r;
            out_id = cand_id;
            const int ng = cols >> 5;
            const uint4* w_row = reinterpret_cast<const uint4*>(
                d_q4 + static_cast<size_t>(src_row) * static_cast<size_t>(cols >> 1));
            const uint16_t* s_row = d_scales + static_cast<size_t>(src_row) * static_cast<size_t>(ng);

            float acc = 0.0f;
            for (int g = lane; g < ng; g += 32) {
                const uint4 w_vec     = q4_ld_streaming(w_row + g);
                const uint16_t s_bits = q4_ld_streaming(s_row + g);
                const float sc        = q4_fp16_bits_to_f32(s_bits);
                acc = fmaf(q4_group32_dot_f32(w_vec, d_x + (g << 5)), sc, acc);
            }
            val = q4_warp_sum32(acc);
        }
    }

    __shared__ float   s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0) {
        s_v[warp] = val;
        s_i[warp] = out_id;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float   bv = -INFINITY;
        int32_t bi = 0x7FFFFFFF;
        float   bl = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (s_i[j] != 0x7FFFFFFF) {
                q4_online_lse_merge(bv, bi, bl, s_v[j], s_i[j], 1.0f);
            }
        }
        d_block_vals[blockIdx.x]   = bv;
        d_block_idx[blockIdx.x]    = bi;
        d_block_sumexp[blockIdx.x] = bl;
    }
}

__global__ __launch_bounds__(256)
void q4_trunk_argmax_prob_reduce_kernel(
    const float* __restrict__ d_vals,
    const int32_t* __restrict__ d_idxs,
    const float* __restrict__ d_sumexp,
    int32_t* __restrict__ d_out_idx,
    float* __restrict__ d_out_prob,
    int nblocks)
{
    const int tid = threadIdx.x;
    float   bv = -INFINITY;
    int32_t bi = 0x7FFFFFFF;
    float   bl = 0.0f;

    for (int i = tid; i < nblocks; i += 256) {
        q4_online_lse_merge(bv, bi, bl, d_vals[i], d_idxs[i], d_sumexp[i]);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off, 32);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off, 32);
        const float   ol = __shfl_down_sync(0xFFFFFFFFu, bl, off, 32);
        q4_online_lse_merge(bv, bi, bl, ov, oi, ol);
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float   s_l[8];
    if ((tid & 31) == 0) {
        s_v[tid >> 5] = bv;
        s_i[tid >> 5] = bi;
        s_l[tid >> 5] = bl;
    }
    __syncthreads();

    if (tid == 0) {
        float   fv = -INFINITY;
        int32_t fi = 0x7FFFFFFF;
        float   fl = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            q4_online_lse_merge(fv, fi, fl, s_v[w], s_i[w], s_l[w]);
        }
        *d_out_idx = (fi == 0x7FFFFFFF) ? 0 : fi;
        if (d_out_prob != nullptr) {
            *d_out_prob = (fl > 0.0f && isfinite(fl)) ? (1.0f / fl) : 0.0f;
        }
    }
}

} // namespace

void launch_q4_trunk_gather_rows(
    const Q4TrunkWeight& src,
    const int32_t* d_row_ids,
    int num_rows,
    Q4TrunkWeight& dst,
    cudaStream_t stream)
{
    if (num_rows <= 0) return;
    if (!src.valid() || !dst.valid() || !d_row_ids || src.cols != dst.cols || num_rows > dst.rows || (src.cols & 31) != 0) {
        throw std::invalid_argument("launch_q4_trunk_gather_rows: invalid arguments");
    }
    q4_trunk_gather_rows_kernel<<<num_rows, 256, 0, stream>>>(
        src.d_q4, src.d_scales, d_row_ids, dst.d_q4, dst.d_scales, num_rows, src.cols);
    Q4_TRUNK_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_q4_trunk_gemv_argmax_prob_f32(
    const Q4TrunkWeight& w,
    const float* d_x,
    int32_t* d_out_idx,
    float* d_out_prob,
    float* d_scratch_vals,
    int32_t* d_scratch_idx,
    float* d_scratch_sumexp,
    cudaStream_t stream,
    const int32_t* d_row_ids,
    int num_rows,
    bool indirect_rows,
    bool mask_reserved_992_995)
{
    if (!w.valid() || (w.cols & 31) != 0) {
        throw std::invalid_argument("launch_q4_trunk_gemv_argmax_prob_f32: invalid Q4TrunkWeight");
    }
    if (!d_x || !d_out_idx || !d_scratch_vals || !d_scratch_idx || !d_scratch_sumexp) {
        throw std::invalid_argument("launch_q4_trunk_gemv_argmax_prob_f32: null pointer argument");
    }
    const int rows_eff = (num_rows > 0) ? num_rows : w.rows;
    if (indirect_rows && !d_row_ids) {
        throw std::invalid_argument("launch_q4_trunk_gemv_argmax_prob_f32: indirect_rows requires d_row_ids");
    }
    const bool eff_mask = mask_reserved_992_995 && (w.rows > 995 || num_rows > 995);
    const int nblocks = q4_trunk_argmax_scratch_elems(rows_eff);
    if (indirect_rows) {
        q4_trunk_gemv_argmax_prob_stage1_kernel<true><<<nblocks, 128, 0, stream>>>(
            w.d_q4, w.d_scales, d_x, d_row_ids,
            d_scratch_vals, d_scratch_idx, d_scratch_sumexp, rows_eff, w.cols, eff_mask);
    } else {
        q4_trunk_gemv_argmax_prob_stage1_kernel<false><<<nblocks, 128, 0, stream>>>(
            w.d_q4, w.d_scales, d_x, d_row_ids,
            d_scratch_vals, d_scratch_idx, d_scratch_sumexp, rows_eff, w.cols, eff_mask);
    }
    Q4_TRUNK_CUDA_CHECK(cudaPeekAtLastError());

    q4_trunk_argmax_prob_reduce_kernel<<<1, 256, 0, stream>>>(
        d_scratch_vals, d_scratch_idx, d_scratch_sumexp, d_out_idx, d_out_prob, nblocks);
    Q4_TRUNK_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace nemochonk
} // namespace hf
