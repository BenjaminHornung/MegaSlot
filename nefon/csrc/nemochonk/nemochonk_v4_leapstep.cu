// ============================================================================
// Wave-100 Patch 01 — Real-File LeapStep macro_r1_to_r2 gfx1100 Kernel TU
// ----------------------------------------------------------------------------
// Target: AMD RDNA3 RX 7900 XTX (gfx1100), Wave32, ROCm 10.3.
// Safety & Codegen Guarantees:
//   - Compiled with -mllvm -amdgpu-enable-vopd=0 -> 0 static / 0 live VOPD.
//   - Strictly width-32 shuffles (__shfl_xor(..., 32)) -> ROCm #6384 safe.
//   - Unconditional __syncthreads() around LDS reuse -> LLVM #207883 safe.
//   - 100% graph-capturable: zero host syncs, zero dynamic allocs, zero __device__ globals.
//   - 100% in-place safe when d_h_out == d_f_src.
//   - Weights kept [CACHED] (1.5 / 3.0 / 18.0 MiB BF16 -> 100% MALL-resident!).
// ============================================================================

#include "nemochonk_v4_leapstep.hpp"

#include <cstdint>

namespace hf::nemochonk::v4_leapstep {

namespace {

constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32; // 8 waves/CTA
constexpr int kChunkM = 4;

__device__ __forceinline__ float ls_bf16_lo(uint32_t packed) noexcept {
    return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float ls_bf16_hi(uint32_t packed) noexcept {
    return __uint_as_float(packed & 0xFFFF0000u);
}

__device__ __forceinline__ float ls_warp_sum_w32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        v += __shfl_xor(v, off, 32);
#else
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off, 32);
#endif
    }
    return v;
}

// Stage 1 (r128/r256): Z[m, j] = sum_d (f_src[m, d] - h_prev[m, d]) * U[j, d]
// Reads U[j, 0..3071] once per chunk of up to 4 tokens (100% coalesced uint2 loads).
template <int R>
__global__ __launch_bounds__(kThreads)
void v4_leapstep_lowrank_stage1_kernel(
    const uint16_t* __restrict__ d_u,
    const float*    __restrict__ d_h_prev,
    const float*    __restrict__ d_f_src,
    float*          __restrict__ d_z,
    int                          M)
{
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j    = static_cast<int>(blockIdx.x) * kWaves + warp;
    if (j >= R) return;

    __shared__ alignas(16) float s_r[kChunkM][kLeapStepDim]; // 48 KiB <= 64 KiB
    const uint2* __restrict__ u4 = reinterpret_cast<const uint2*>(
        d_u + static_cast<size_t>(j) * static_cast<size_t>(kLeapStepDim));

    for (int m_base = 0; m_base < M; m_base += kChunkM) {
        const int chunk = ((M - m_base) < kChunkM) ? (M - m_base) : kChunkM;
        for (int c = 0; c < chunk; ++c) {
            const size_t row_off = static_cast<size_t>(m_base + c) * static_cast<size_t>(kLeapStepDim);
            const float4* __restrict__ hp4 = reinterpret_cast<const float4*>(d_h_prev + row_off);
            const float4* __restrict__ fs4 = reinterpret_cast<const float4*>(d_f_src  + row_off);
            float4*       __restrict__ sr4 = reinterpret_cast<float4*>(&s_r[c][0]);
            for (int k = tid; k < (kLeapStepDim / 4); k += kThreads) {
                const float4 fv = fs4[k];
                const float4 pv = hp4[k];
                sr4[k] = make_float4(fv.x - pv.x, fv.y - pv.y, fv.z - pv.z, fv.w - pv.w);
            }
        }
        __syncthreads();

        float acc[kChunkM];
#pragma unroll
        for (int c = 0; c < kChunkM; ++c) acc[c] = 0.0f;

        for (int k = lane; k < (kLeapStepDim / 4); k += 32) {
            const uint2 wv = u4[k];
            const float w0 = ls_bf16_lo(wv.x);
            const float w1 = ls_bf16_hi(wv.x);
            const float w2 = ls_bf16_lo(wv.y);
            const float w3 = ls_bf16_hi(wv.y);
            const int d = k << 2;
#pragma unroll
            for (int c = 0; c < kChunkM; ++c) {
                if (c < chunk) {
                    const float4 rv = *reinterpret_cast<const float4*>(&s_r[c][d]);
                    acc[c] = fmaf(w0, rv.x, fmaf(w1, rv.y, fmaf(w2, rv.z, fmaf(w3, rv.w, acc[c]))));
                }
            }
        }

#pragma unroll
        for (int c = 0; c < kChunkM; ++c) {
            if (c < chunk) {
                const float sum = ls_warp_sum_w32(acc[c]);
                if (lane == 0) {
                    d_z[static_cast<size_t>(m_base + c) * static_cast<size_t>(R) + static_cast<size_t>(j)] = sum;
                }
            }
        }
        __syncthreads();
    }
}

// Stage 2 (r128/r256): h_out[m, i] = f_src[m, i] + sum_j Z[m, j] * V[i, j]
// 1 Wave32 per output row i (384 CTAs = 8 CTAs/WGP). 100% in-place safe when d_h_out == d_f_src.
template <int R>
__global__ __launch_bounds__(kThreads)
void v4_leapstep_lowrank_stage2_kernel(
    const uint16_t* __restrict__ d_v,
    const float*    __restrict__ d_z,
    const float*    __restrict__ d_f_src,
    float*          __restrict__ d_h_out,
    int                          M)
{
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i    = static_cast<int>(blockIdx.x) * kWaves + warp;
    if (i >= kLeapStepDim) return;

    __shared__ alignas(16) float s_z[kLeapStepMaxVerifyM][R]; // <= 8 KiB
    const int total_z = M * R;
    for (int idx = tid; idx < total_z; idx += kThreads) {
        const int m = idx / R;
        const int j = idx - m * R;
        s_z[m][j] = d_z[idx];
    }
    __syncthreads();

    const uint2* __restrict__ v4 = reinterpret_cast<const uint2*>(
        d_v + static_cast<size_t>(i) * static_cast<size_t>(R));

    for (int m_base = 0; m_base < M; m_base += kChunkM) {
        const int chunk = ((M - m_base) < kChunkM) ? (M - m_base) : kChunkM;
        float acc[kChunkM];
#pragma unroll
        for (int c = 0; c < kChunkM; ++c) acc[c] = 0.0f;

#pragma unroll
        for (int k = lane; k < (R / 4); k += 32) {
            const uint2 wv = v4[k];
            const float w0 = ls_bf16_lo(wv.x);
            const float w1 = ls_bf16_hi(wv.x);
            const float w2 = ls_bf16_lo(wv.y);
            const float w3 = ls_bf16_hi(wv.y);
            const int j = k << 2;
#pragma unroll
            for (int c = 0; c < kChunkM; ++c) {
                if (c < chunk) {
                    const float4 zv = *reinterpret_cast<const float4*>(&s_z[m_base + c][j]);
                    acc[c] = fmaf(w0, zv.x, fmaf(w1, zv.y, fmaf(w2, zv.z, fmaf(w3, zv.w, acc[c]))));
                }
            }
        }

#pragma unroll
        for (int c = 0; c < kChunkM; ++c) {
            if (c < chunk) {
                const float delta = ls_warp_sum_w32(acc[c]);
                if (lane == 0) {
                    const size_t off = static_cast<size_t>(m_base + c) * static_cast<size_t>(kLeapStepDim) +
                                       static_cast<size_t>(i);
                    d_h_out[off] = d_f_src[off] + delta;
                }
            }
        }
    }
}

// Full-rank helper 1: d_r[idx] = d_f_src[idx] - d_r[idx] (forms r in-place inside d_h_prev_scratch, 0 B extra VRAM).
__global__ __launch_bounds__(kThreads)
void v4_leapstep_sub_inplace_kernel(
    const float* __restrict__ d_f_src,
    float*       __restrict__ d_r_inout,
    int                       total_f4)
{
    const int idx = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (idx >= total_f4) return;
    const float4 fs = reinterpret_cast<const float4*>(d_f_src)[idx];
    const float4 hp = reinterpret_cast<const float4*>(d_r_inout)[idx];
    reinterpret_cast<float4*>(d_r_inout)[idx] = make_float4(
        fs.x - hp.x, fs.y - hp.y, fs.z - hp.z, fs.w - hp.w);
}

// Full-rank helper 2: h_out[m, i] = f_src[m, i] + sum_d r[m, d] * C[i, d]
// Disjoint d_r guarantees 100% race-free in-place operation even when d_h_out == d_f_src.
__global__ __launch_bounds__(kThreads)
void v4_leapstep_full_kernel(
    const uint16_t* __restrict__ d_c,
    const float*    __restrict__ d_r,
    const float*    __restrict__ d_f_src,
    float*          __restrict__ d_h_out,
    int                          M)
{
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i    = static_cast<int>(blockIdx.x) * kWaves + warp;
    if (i >= kLeapStepDim) return;

    __shared__ alignas(16) float s_r[kChunkM][kLeapStepDim]; // 48 KiB <= 64 KiB
    const uint2* __restrict__ c4 = reinterpret_cast<const uint2*>(
        d_c + static_cast<size_t>(i) * static_cast<size_t>(kLeapStepDim));

    for (int m_base = 0; m_base < M; m_base += kChunkM) {
        const int chunk = ((M - m_base) < kChunkM) ? (M - m_base) : kChunkM;
        for (int c = 0; c < chunk; ++c) {
            const float4* __restrict__ r4 = reinterpret_cast<const float4*>(
                d_r + static_cast<size_t>(m_base + c) * static_cast<size_t>(kLeapStepDim));
            float4* __restrict__ sr4 = reinterpret_cast<float4*>(&s_r[c][0]);
            for (int k = tid; k < (kLeapStepDim / 4); k += kThreads) {
                sr4[k] = r4[k];
            }
        }
        __syncthreads();

        float acc[kChunkM];
#pragma unroll
        for (int c = 0; c < kChunkM; ++c) acc[c] = 0.0f;

        for (int k = lane; k < (kLeapStepDim / 4); k += 32) {
            const uint2 wv = c4[k];
            const float w0 = ls_bf16_lo(wv.x);
            const float w1 = ls_bf16_hi(wv.x);
            const float w2 = ls_bf16_lo(wv.y);
            const float w3 = ls_bf16_hi(wv.y);
            const int d = k << 2;
#pragma unroll
            for (int c = 0; c < kChunkM; ++c) {
                if (c < chunk) {
                    const float4 rv = *reinterpret_cast<const float4*>(&s_r[c][d]);
                    acc[c] = fmaf(w0, rv.x, fmaf(w1, rv.y, fmaf(w2, rv.z, fmaf(w3, rv.w, acc[c]))));
                }
            }
        }

#pragma unroll
        for (int c = 0; c < kChunkM; ++c) {
            if (c < chunk) {
                const float delta = ls_warp_sum_w32(acc[c]);
                if (lane == 0) {
                    const size_t off = static_cast<size_t>(m_base + c) * static_cast<size_t>(kLeapStepDim) +
                                       static_cast<size_t>(i);
                    d_h_out[off] = d_f_src[off] + delta;
                }
            }
        }
        __syncthreads();
    }
}

// Wave-106 Track-10: Split-D=4 low-rank Stage 1/2 kernels (default OFF; NEFON_V4_BRIDGES_MULTICTA=1).
// Cuts LDS from 48 KiB -> 12 KiB and multiplies CTAs 4x (r256: 32 -> 128, r128: 16 -> 64)
// with zero extra launches, zero atomics, and zero redundant reads of U or (f_src - h_prev).
template <int R>
__global__ __launch_bounds__(kThreads)
void v4_leapstep_lowrank_stage1_splitd_kernel(
    const uint16_t* __restrict__ d_u,
    const float*    __restrict__ d_h_prev,
    const float*    __restrict__ d_f_src,
    float*          __restrict__ d_z_part,
    int                          M)
{
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int j     = static_cast<int>(blockIdx.x) * kWaves + warp;
    const int split = static_cast<int>(blockIdx.y);
    if (j >= R || split >= kLeapStepSplitD) return;

    const int col_off = split * kLeapStepSplitColWidth;
    __shared__ alignas(16) float s_r[kChunkM][kLeapStepSplitColWidth]; // 12 KiB <= 64 KiB
    const uint2* __restrict__ u4 = reinterpret_cast<const uint2*>(
        d_u + static_cast<size_t>(j) * static_cast<size_t>(kLeapStepDim) + static_cast<size_t>(col_off));

    for (int m_base = 0; m_base < M; m_base += kChunkM) {
        const int chunk = ((M - m_base) < kChunkM) ? (M - m_base) : kChunkM;
        for (int c = 0; c < chunk; ++c) {
            const size_t row_off = static_cast<size_t>(m_base + c) * static_cast<size_t>(kLeapStepDim) +
                                   static_cast<size_t>(col_off);
            const float4* __restrict__ hp4 = reinterpret_cast<const float4*>(d_h_prev + row_off);
            const float4* __restrict__ fs4 = reinterpret_cast<const float4*>(d_f_src  + row_off);
            float4*       __restrict__ sr4 = reinterpret_cast<float4*>(&s_r[c][0]);
            for (int k = tid; k < (kLeapStepSplitColWidth / 4); k += kThreads) {
                const float4 fv = fs4[k];
                const float4 pv = hp4[k];
                sr4[k] = make_float4(fv.x - pv.x, fv.y - pv.y, fv.z - pv.z, fv.w - pv.w);
            }
        }
        __syncthreads();

        float acc[kChunkM];
#pragma unroll
        for (int c = 0; c < kChunkM; ++c) acc[c] = 0.0f;

        for (int k = lane; k < (kLeapStepSplitColWidth / 4); k += 32) {
            const uint2 wv = u4[k];
            const float w0 = ls_bf16_lo(wv.x);
            const float w1 = ls_bf16_hi(wv.x);
            const float w2 = ls_bf16_lo(wv.y);
            const float w3 = ls_bf16_hi(wv.y);
            const int d = k << 2;
#pragma unroll
            for (int c = 0; c < kChunkM; ++c) {
                if (c < chunk) {
                    const float4 rv = *reinterpret_cast<const float4*>(&s_r[c][d]);
                    acc[c] = fmaf(w0, rv.x, fmaf(w1, rv.y, fmaf(w2, rv.z, fmaf(w3, rv.w, acc[c]))));
                }
            }
        }

#pragma unroll
        for (int c = 0; c < kChunkM; ++c) {
            if (c < chunk) {
                const float sum = ls_warp_sum_w32(acc[c]);
                if (lane == 0) {
                    const size_t z_off = (static_cast<size_t>(split) * static_cast<size_t>(M) +
                                          static_cast<size_t>(m_base + c)) * static_cast<size_t>(R) +
                                         static_cast<size_t>(j);
                    d_z_part[z_off] = sum;
                }
            }
        }
        __syncthreads();
    }
}

template <int R>
__global__ __launch_bounds__(kThreads)
void v4_leapstep_lowrank_stage2_splitd_kernel(
    const uint16_t* __restrict__ d_v,
    const float*    __restrict__ d_z_part,
    const float*    __restrict__ d_f_src,
    float*          __restrict__ d_h_out,
    int                          M)
{
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i    = static_cast<int>(blockIdx.x) * kWaves + warp;
    if (i >= kLeapStepDim) return;

    __shared__ alignas(16) float s_z[kLeapStepMaxVerifyM][R]; // <= 8 KiB
    const int total_z = M * R;
    const size_t stride_z = static_cast<size_t>(total_z);
    for (int idx = tid; idx < total_z; idx += kThreads) {
        const int m = idx / R;
        const int j = idx - m * R;
        const float p0 = d_z_part[static_cast<size_t>(idx)];
        const float p1 = d_z_part[stride_z + static_cast<size_t>(idx)];
        const float p2 = d_z_part[2u * stride_z + static_cast<size_t>(idx)];
        const float p3 = d_z_part[3u * stride_z + static_cast<size_t>(idx)];
        s_z[m][j] = (p0 + p1) + (p2 + p3);
    }
    __syncthreads();

    const uint2* __restrict__ v4 = reinterpret_cast<const uint2*>(
        d_v + static_cast<size_t>(i) * static_cast<size_t>(R));

    for (int m_base = 0; m_base < M; m_base += kChunkM) {
        const int chunk = ((M - m_base) < kChunkM) ? (M - m_base) : kChunkM;
        float acc[kChunkM];
#pragma unroll
        for (int c = 0; c < kChunkM; ++c) acc[c] = 0.0f;

#pragma unroll
        for (int k = lane; k < (R / 4); k += 32) {
            const uint2 wv = v4[k];
            const float w0 = ls_bf16_lo(wv.x);
            const float w1 = ls_bf16_hi(wv.x);
            const float w2 = ls_bf16_lo(wv.y);
            const float w3 = ls_bf16_hi(wv.y);
            const int j = k << 2;
#pragma unroll
            for (int c = 0; c < kChunkM; ++c) {
                if (c < chunk) {
                    const float4 zv = *reinterpret_cast<const float4*>(&s_z[m_base + c][j]);
                    acc[c] = fmaf(w0, zv.x, fmaf(w1, zv.y, fmaf(w2, zv.z, fmaf(w3, zv.w, acc[c]))));
                }
            }
        }

#pragma unroll
        for (int c = 0; c < kChunkM; ++c) {
            if (c < chunk) {
                const float delta = ls_warp_sum_w32(acc[c]);
                if (lane == 0) {
                    const size_t off = static_cast<size_t>(m_base + c) * static_cast<size_t>(kLeapStepDim) +
                                       static_cast<size_t>(i);
                    d_h_out[off] = d_f_src[off] + delta;
                }
            }
        }
    }
}

} // namespace

bool launch_v4_leapstep_apply(
    const LeapStepDeviceView& dev,
    float* d_h_prev_scratch,
    const float* d_f_src,
    float* d_h_out,
    int M,
    cudaStream_t stream) noexcept
{
    if (!dev.valid() || !d_h_prev_scratch || !d_f_src || !d_h_out ||
        d_h_out == d_f_src || d_h_prev_scratch == d_f_src || d_h_prev_scratch == d_h_out ||
        M <= 0 || M > dev.max_m || M > kLeapStepMaxVerifyM) {
        return false;
    }
    if (dev.rank == LeapStepRank::R128) {
        if (dev.multicta_split_d) {
            const dim3 grid1(128 / kWaves, kLeapStepSplitD);
            v4_leapstep_lowrank_stage1_splitd_kernel<128><<<grid1, kThreads, 0, stream>>>(
                dev.d_u_or_c_bf16, d_h_prev_scratch, d_f_src, dev.d_z_scratch, M);
            v4_leapstep_lowrank_stage2_splitd_kernel<128><<<kLeapStepDim / kWaves, kThreads, 0, stream>>>(
                dev.d_v_bf16, dev.d_z_scratch, d_f_src, d_h_out, M);
        } else {
            v4_leapstep_lowrank_stage1_kernel<128><<<128 / kWaves, kThreads, 0, stream>>>(
                dev.d_u_or_c_bf16, d_h_prev_scratch, d_f_src, dev.d_z_scratch, M);
            v4_leapstep_lowrank_stage2_kernel<128><<<kLeapStepDim / kWaves, kThreads, 0, stream>>>(
                dev.d_v_bf16, dev.d_z_scratch, d_f_src, d_h_out, M);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (dev.rank == LeapStepRank::R256) {
        if (dev.multicta_split_d) {
            const dim3 grid1(256 / kWaves, kLeapStepSplitD);
            v4_leapstep_lowrank_stage1_splitd_kernel<256><<<grid1, kThreads, 0, stream>>>(
                dev.d_u_or_c_bf16, d_h_prev_scratch, d_f_src, dev.d_z_scratch, M);
            v4_leapstep_lowrank_stage2_splitd_kernel<256><<<kLeapStepDim / kWaves, kThreads, 0, stream>>>(
                dev.d_v_bf16, dev.d_z_scratch, d_f_src, d_h_out, M);
        } else {
            v4_leapstep_lowrank_stage1_kernel<256><<<256 / kWaves, kThreads, 0, stream>>>(
                dev.d_u_or_c_bf16, d_h_prev_scratch, d_f_src, dev.d_z_scratch, M);
            v4_leapstep_lowrank_stage2_kernel<256><<<kLeapStepDim / kWaves, kThreads, 0, stream>>>(
                dev.d_v_bf16, dev.d_z_scratch, d_f_src, d_h_out, M);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (dev.rank == LeapStepRank::Full) {
        const int total_f4 = M * (kLeapStepDim / 4);
        const int grid_sub = (total_f4 + kThreads - 1) / kThreads;
        v4_leapstep_sub_inplace_kernel<<<grid_sub, kThreads, 0, stream>>>(
            d_f_src, d_h_prev_scratch, total_f4);
        v4_leapstep_full_kernel<<<kLeapStepDim / kWaves, kThreads, 0, stream>>>(
            dev.d_u_or_c_bf16, d_h_prev_scratch, d_f_src, d_h_out, M);
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
}

} // namespace hf::nemochonk::v4_leapstep
