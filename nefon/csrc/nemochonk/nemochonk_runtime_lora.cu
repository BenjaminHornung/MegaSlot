#include "nemochonk_runtime_lora.cuh"

#include <algorithm>
#include <cstdint>

namespace hf {
namespace nemochonk {

namespace {

constexpr int kStage1Threads = 256;
constexpr int kStage1RTile   = 8;
constexpr int kStage2Threads = 256;
constexpr int kStage2MTile   = 8;
constexpr int kMaxSharedRank = 512;

// Stage 1: h[m, r] = desc.scale * sum_{i=0}^{in_dim-1} A[r, i] * x[m, i]
// Each block handles one row m = blockIdx.x and up to kStage1RTile rank rows
// starting at r0 = blockIdx.y * kStage1RTile, reusing x[m, i] across all R_TILE ranks.
// Early-exits immediately when desc.rank <= 0 || desc.scale == 0.0f.
__global__ void runtime_lora_stage1_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slots,
    int slot,
    const float* __restrict__ x,
    float* __restrict__ tmp,
    int M,
    int in_dim_hint,
    int tmp_stride)
{
    const RuntimeLoRASlotDesc desc = d_slots[slot];
    if (desc.rank <= 0 || desc.scale == 0.0f || desc.a == nullptr || desc.b == nullptr) {
        return;
    }

    const int m = static_cast<int>(blockIdx.x);
    const int r0 = static_cast<int>(blockIdx.y) * kStage1RTile;
    if (m >= M || r0 >= desc.rank) {
        return;
    }

    const int in_dim = (desc.in_dim > 0) ? desc.in_dim : in_dim_hint;
    const int r_cnt = min(kStage1RTile, desc.rank - r0);
    const int tid = static_cast<int>(threadIdx.x);

    const float* x_row = x + static_cast<size_t>(m) * static_cast<size_t>(in_dim);
    const __nv_bfloat16* a_base = desc.a + static_cast<size_t>(r0) * static_cast<size_t>(in_dim);

    float acc[kStage1RTile];
    #pragma unroll
    for (int k = 0; k < kStage1RTile; ++k) {
        acc[k] = 0.0f;
    }

    for (int i = tid; i < in_dim; i += kStage1Threads) {
        const float xv = x_row[i];
        #pragma unroll
        for (int k = 0; k < kStage1RTile; ++k) {
            if (k < r_cnt) {
                acc[k] += __bfloat162float(a_base[static_cast<size_t>(k) * static_cast<size_t>(in_dim) + i]) * xv;
            }
        }
    }

    __shared__ float sh_red[kStage1RTile][kStage1Threads];
    #pragma unroll
    for (int k = 0; k < kStage1RTile; ++k) {
        if (k < r_cnt) {
            sh_red[k][tid] = acc[k];
        }
    }
    __syncthreads();

    for (int stride = kStage1Threads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            #pragma unroll
            for (int k = 0; k < kStage1RTile; ++k) {
                if (k < r_cnt) {
                    sh_red[k][tid] += sh_red[k][tid + stride];
                }
            }
        }
        __syncthreads();
    }

    if (tid < r_cnt) {
        tmp[static_cast<size_t>(m) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r0 + tid)] =
            desc.scale * sh_red[tid][0];
    }
}

// Stage 2 (M <= 8 decode/verify): one row per blockIdx.y, one output o per thread.
// Stages h[m, 0..rank-1] into shared memory once per block.
// Early-exits immediately when desc.rank <= 0 || desc.scale == 0.0f (leaves y untouched!).
__global__ void runtime_lora_stage2_decode_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slots,
    int slot,
    const float* __restrict__ tmp,
    float* __restrict__ y,
    int M,
    int out_dim_hint,
    int tmp_stride,
    int y_stride)
{
    const RuntimeLoRASlotDesc desc = d_slots[slot];
    if (desc.rank <= 0 || desc.scale == 0.0f || desc.a == nullptr || desc.b == nullptr) {
        return;
    }

    const int m = static_cast<int>(blockIdx.y);
    const int o = static_cast<int>(blockIdx.x) * kStage2Threads + static_cast<int>(threadIdx.x);
    const int out_dim = (desc.out_dim > 0) ? desc.out_dim : out_dim_hint;
    if (m >= M) {
        return;
    }

    const int rank = min(desc.rank, kMaxSharedRank);
    __shared__ float sh_h[kMaxSharedRank];
    const float* h_row = tmp + static_cast<size_t>(m) * static_cast<size_t>(tmp_stride);
    for (int r = static_cast<int>(threadIdx.x); r < rank; r += kStage2Threads) {
        sh_h[r] = h_row[r];
    }
    __syncthreads();

    if (o >= out_dim) {
        return;
    }

    const __nv_bfloat16* b_row = desc.b + static_cast<size_t>(o) * static_cast<size_t>(desc.rank);
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc += __bfloat162float(b_row[r]) * sh_h[r];
    }
    // Fallback loop if rank ever exceeds kMaxSharedRank (guarded cleanly).
    for (int r = rank; r < desc.rank; ++r) {
        acc += __bfloat162float(b_row[r]) * h_row[r];
    }

    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    y[static_cast<size_t>(m) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] += acc;
}

// Stage 2 (M > 8 prefill): tiles up to kStage2MTile rows per blockIdx.y so B[o, r]
// is loaded ONCE and reused across up to 8 output rows.
__global__ void runtime_lora_stage2_prefill_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slots,
    int slot,
    const float* __restrict__ tmp,
    float* __restrict__ y,
    int M,
    int out_dim_hint,
    int tmp_stride,
    int y_stride)
{
    const RuntimeLoRASlotDesc desc = d_slots[slot];
    if (desc.rank <= 0 || desc.scale == 0.0f || desc.a == nullptr || desc.b == nullptr) {
        return;
    }

    const int m0 = static_cast<int>(blockIdx.y) * kStage2MTile;
    const int o = static_cast<int>(blockIdx.x) * kStage2Threads + static_cast<int>(threadIdx.x);
    const int out_dim = (desc.out_dim > 0) ? desc.out_dim : out_dim_hint;
    if (m0 >= M) {
        return;
    }

    const int m_cnt = min(kStage2MTile, M - m0);
    const int rank = min(desc.rank, kMaxSharedRank);
    __shared__ float sh_h[kStage2MTile][kMaxSharedRank];

    const int tid = static_cast<int>(threadIdx.x);
    const int total_h = m_cnt * rank;
    for (int idx = tid; idx < total_h; idx += kStage2Threads) {
        const int ml = idx / rank;
        const int r  = idx - ml * rank;
        sh_h[ml][r] = tmp[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r)];
    }
    __syncthreads();

    if (o >= out_dim) {
        return;
    }

    const __nv_bfloat16* b_row = desc.b + static_cast<size_t>(o) * static_cast<size_t>(desc.rank);
    float acc[kStage2MTile];
    #pragma unroll
    for (int ml = 0; ml < kStage2MTile; ++ml) {
        acc[ml] = 0.0f;
    }

    for (int r = 0; r < rank; ++r) {
        const float bv = __bfloat162float(b_row[r]);
        #pragma unroll
        for (int ml = 0; ml < kStage2MTile; ++ml) {
            if (ml < m_cnt) {
                acc[ml] += bv * sh_h[ml][r];
            }
        }
    }
    for (int r = rank; r < desc.rank; ++r) {
        const float bv = __bfloat162float(b_row[r]);
        #pragma unroll
        for (int ml = 0; ml < kStage2MTile; ++ml) {
            if (ml < m_cnt) {
                acc[ml] += bv * tmp[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r)];
            }
        }
    }

    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    #pragma unroll
    for (int ml = 0; ml < kStage2MTile; ++ml) {
        if (ml < m_cnt) {
            y[static_cast<size_t>(m0 + ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] += acc[ml];
        }
    }
}

} // namespace

void launch_nemochonk_runtime_lora_add(
    const RuntimeLoRASlotDesc* d_slots,
    int slot,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float* tmp,
    int tmp_stride,
    cudaStream_t stream,
    int y_stride)
{
    if (!d_slots || slot < 0 || !x || !y || !tmp || M <= 0 || in_dim <= 0 || out_dim <= 0 || tmp_stride <= 0) {
        return;
    }

    const int r_blocks = (tmp_stride + kStage1RTile - 1) / kStage1RTile;
    const dim3 grid1(static_cast<unsigned int>(M), static_cast<unsigned int>(r_blocks));
    runtime_lora_stage1_kernel<<<grid1, kStage1Threads, 0, stream>>>(
        d_slots, slot, x, tmp, M, in_dim, tmp_stride);

    const int o_blocks = (out_dim + kStage2Threads - 1) / kStage2Threads;
    if (M <= 8) {
        const dim3 grid2(static_cast<unsigned int>(o_blocks), static_cast<unsigned int>(M));
        runtime_lora_stage2_decode_kernel<<<grid2, kStage2Threads, 0, stream>>>(
            d_slots, slot, tmp, y, M, out_dim, tmp_stride, y_stride);
    } else {
        const int m_blocks = (M + kStage2MTile - 1) / kStage2MTile;
        const dim3 grid2(static_cast<unsigned int>(o_blocks), static_cast<unsigned int>(m_blocks));
        runtime_lora_stage2_prefill_kernel<<<grid2, kStage2Threads, 0, stream>>>(
            d_slots, slot, tmp, y, M, out_dim, tmp_stride, y_stride);
    }
}

} // namespace nemochonk
} // namespace hf
