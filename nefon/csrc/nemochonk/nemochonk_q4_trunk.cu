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

// Unpack 8 offset-8 symmetric 4-bit nibbles from a uint32_t word and FMA-dot with 8 FP32 activations.
// Exact zero (nibble 8) evaluates to 0.0f.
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

// M = 1 GEMV Kernel with R=4 output-row tiling per warp (reuses activation x across 4 rows,
// cutting global/L1 activation traffic 4x). Used for rows >= 256.
__global__ __launch_bounds__(128)
void q4_trunk_gemv_m1_r4_kernel(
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
    const int row0 = (blockIdx.x * 4 + warp) * 4;
    if (row0 >= rows) return;

    const int ng = cols >> 5;
    const size_t w_stride = static_cast<size_t>(cols >> 1);
    const size_t s_stride = static_cast<size_t>(ng);

    const uint4* w_rows[4];
    const uint16_t* s_rows[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = (row0 + r < rows) ? (row0 + r) : (rows - 1);
        w_rows[r] = reinterpret_cast<const uint4*>(d_q4 + static_cast<size_t>(rr) * w_stride);
        s_rows[r] = d_scales + static_cast<size_t>(rr) * s_stride;
    }

    for (int g = lane; g < ng; g += 32) {
        uint4 wv[4];
        float sc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            wv[r] = q4_ld_streaming(w_rows[r] + g);
            sc[r] = q4_fp16_bits_to_f32(q4_ld_streaming(s_rows[r] + g));
        }

        const float4* x4 = reinterpret_cast<const float4*>(d_x + (g << 5));
        const float4 xa0 = x4[0], xb0 = x4[1];
        const float4 xa1 = x4[2], xb1 = x4[3];
        const float4 xa2 = x4[4], xb2 = x4[5];
        const float4 xa3 = x4[6], xb3 = x4[7];

#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float g_dot = q4_octo_dot_f32(wv[r].x, xa0, xb0);
            g_dot += q4_octo_dot_f32(wv[r].y, xa1, xb1);
            g_dot += q4_octo_dot_f32(wv[r].z, xa2, xb2);
            g_dot += q4_octo_dot_f32(wv[r].w, xa3, xb3);
            acc[r] = fmaf(g_dot, sc[r], acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float v = q4_warp_sum32(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < rows) {
            if (add_to_y) d_y[row] += v;
            else          d_y[row]  = v;
        }
    }
}

// ============================================================================
// Small-M GEMM Kernel (M = 2..8):
//   R_ROWS = 4 tiles 4 output rows per warp, loading activation x[m, k_off..k_off+7]
//   ONCE and reusing it across all 4 output rows (4x activation bandwidth reduction).
//   R_ROWS = 1 fallback preserves CTA occupancy on tiny row counts (rows < 256).
// ============================================================================

template <int M_BATCH, int R_ROWS>
__global__ __launch_bounds__(128)
void q4_trunk_gemm_small_m_kernel(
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
    const int row0 = (blockIdx.x * 4 + warp) * R_ROWS;
    if (row0 >= rows) return;

    const int ng = cols >> 5;
    const size_t w_stride = static_cast<size_t>(cols >> 1);
    const size_t s_stride = static_cast<size_t>(ng);

    const uint4* w_rows[R_ROWS];
    const uint16_t* s_rows[R_ROWS];
#pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
        const int rr = (row0 + r < rows) ? (row0 + r) : (rows - 1);
        w_rows[r] = reinterpret_cast<const uint4*>(d_q4 + static_cast<size_t>(rr) * w_stride);
        s_rows[r] = d_scales + static_cast<size_t>(rr) * s_stride;
    }

    float acc[R_ROWS][M_BATCH];
#pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    for (int g = lane; g < ng; g += 32) {
        uint4 wv[R_ROWS];
        float sc[R_ROWS];
#pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            wv[r] = q4_ld_streaming(w_rows[r] + g);
            sc[r] = q4_fp16_bits_to_f32(q4_ld_streaming(s_rows[r] + g));
        }

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t wr[R_ROWS];
#pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                wr[r] = (s == 0) ? wv[r].x : ((s == 1) ? wv[r].y : ((s == 2) ? wv[r].z : wv[r].w));
            }
            const int k_off = (g << 5) + (s << 3);
#pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const float4* x4 = reinterpret_cast<const float4*>(
                    d_x + static_cast<size_t>(m) * static_cast<size_t>(cols) + static_cast<size_t>(k_off));
                const float4 xa = x4[0];
                const float4 xb = x4[1];
#pragma unroll
                for (int r = 0; r < R_ROWS; ++r) {
                    acc[r][m] = fmaf(q4_octo_dot_f32(wr[r], xa, xb), sc[r], acc[r][m]);
                }
            }
        }
    }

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
    int cols)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;

    float val = -INFINITY;
    if (row < rows) {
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
        const float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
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
        } else if (w.rows >= 256) {
            const int blocks = (w.rows + 15) / 16;
            q4_trunk_gemv_m1_r4_kernel<<<blocks, 128, 0, stream>>>(
                w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
        } else {
            const int blocks = (w.rows + 3) / 4;
            q4_trunk_gemv_m1_kernel<<<blocks, 128, 0, stream>>>(
                w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
        }
        Q4_TRUNK_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    auto launch_r = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        const int rows_per_blk = 4 * R;
        const int blocks = (w.rows + rows_per_blk - 1) / rows_per_blk;
        switch (chunk_m) {
            case 2:
                q4_trunk_gemm_small_m_kernel<2, R><<<blocks, 128, 0, stream>>>(
                    w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
                break;
            case 3:
                q4_trunk_gemm_small_m_kernel<3, R><<<blocks, 128, 0, stream>>>(
                    w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
                break;
            case 4:
                q4_trunk_gemm_small_m_kernel<4, R><<<blocks, 128, 0, stream>>>(
                    w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
                break;
            case 5:
                q4_trunk_gemm_small_m_kernel<5, R><<<blocks, 128, 0, stream>>>(
                    w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
                break;
            case 6:
                q4_trunk_gemm_small_m_kernel<6, R><<<blocks, 128, 0, stream>>>(
                    w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
                break;
            case 7:
                q4_trunk_gemm_small_m_kernel<7, R><<<blocks, 128, 0, stream>>>(
                    w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
                break;
            case 8:
                q4_trunk_gemm_small_m_kernel<8, R><<<blocks, 128, 0, stream>>>(
                    w.d_q4, w.d_scales, d_x, d_y, w.rows, w.cols, add_to_y);
                break;
            default:
                break;
        }
    };
    if (w.rows >= 256) {
        launch_r(std::integral_constant<int, 4>{});
    } else {
        launch_r(std::integral_constant<int, 1>{});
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
    cudaStream_t stream)
{
    if (!w.valid() || (w.cols & 31) != 0) {
        throw std::invalid_argument("launch_q4_trunk_gemv_argmax_f32: invalid Q4TrunkWeight (cols must be multiple of 32)");
    }
    if (!d_x || !d_out_idx || !d_scratch_vals || !d_scratch_idx) {
        throw std::invalid_argument("launch_q4_trunk_gemv_argmax_f32: null pointer argument");
    }

    const int nblocks = q4_trunk_argmax_scratch_elems(w.rows);
    q4_trunk_gemv_argmax_stage1_kernel<<<nblocks, 128, 0, stream>>>(
        w.d_q4, w.d_scales, d_x, d_scratch_vals, d_scratch_idx, w.rows, w.cols);
    Q4_TRUNK_CUDA_CHECK(cudaPeekAtLastError());

    q4_trunk_argmax_reduce_kernel<<<1, 256, 0, stream>>>(
        d_scratch_vals, d_scratch_idx, d_out_idx, d_out_val, nblocks);
    Q4_TRUNK_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace nemochonk
} // namespace hf
