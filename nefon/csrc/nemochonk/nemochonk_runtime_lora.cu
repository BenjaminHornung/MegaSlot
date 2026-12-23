#include "nemochonk_runtime_lora.cuh"
#include "nemochonk_lora.hpp"

#include <algorithm>
#include <cstdint>

#ifndef MEGA_EARLY_EXIT_IF_STOPPED
#if defined(__HIP_PLATFORM_AMD__)
#define MEGA_EARLY_EXIT_IF_STOPPED(d_stop_ptr) \
  do { \
    if ((d_stop_ptr) != nullptr) { \
      const int _ms_st = __builtin_amdgcn_readfirstlane( \
          __scoped_atomic_load_n(const_cast<int32_t*>(d_stop_ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)); \
      if (_ms_st != 0) return; \
    } \
  } while (0)
#else
#define MEGA_EARLY_EXIT_IF_STOPPED(d_stop_ptr) \
  do { \
    if ((d_stop_ptr) != nullptr && *((const volatile int32_t*)(d_stop_ptr)) != 0) return; \
  } while (0)
#endif
#endif

namespace hf {
namespace nemochonk {

namespace {

constexpr int kStage1Threads     = 256;
constexpr int kStage1RTile       = 8;
constexpr int kStage2Threads     = 256;
constexpr int kStage2MTile       = 8;
constexpr int kMaxSharedRank     = 512;

// Block-1 coalesced M-tiled transposed-B fast path constants (NEFON_LORA_COALESCED_MTILED!=0).
constexpr int kLoraWarpWidth         = 32; // STRICTLY 32 on HIP/RDNA3 (avoid ROCm #6384 width-64 bug)
constexpr int kStage1ShflThreads     = 128;
constexpr int kStage1ShflNumWarps    = kStage1ShflThreads / kLoraWarpWidth; // 4
constexpr int kStage1ShflRTile       = 2;
constexpr int kStage1ShflMTile       = 8;
constexpr int kStage2BtDecodeThreads = 64;  // 2 Wave32s = 1 full 128 B cache line per r row
constexpr int kStage2BtPrefillThreads = 128;
constexpr int kStage2BtFastSharedRank = 64;
constexpr int kNumLoraSlots = 3; // Slot 0 (direct) + Slot 1 (direct) + Slot 2 (indirect)

__device__ __forceinline__ float lora_wave32_shfl_down(float v, int offset) {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_down(v, offset, kLoraWarpWidth);
#else
    return __shfl_down_sync(0xFFFFFFFFu, v, offset, kLoraWarpWidth);
#endif
}

// d_row_phase_flags[m] encoding:
//   0 = Prompt / Neutral (neither ThinkOnly nor AnswerOnly activates)
//   1 = Think (Zone 1, inside [THINK] ... ; ThinkOnly activates)
//   2 = Answer (Zone 2, post-[/THINK] or post-[/INST] without think; AnswerOnly activates)
__device__ __forceinline__ bool lora_phase_row_active(
    uint32_t phase_gate,
    const uint8_t* __restrict__ d_row_phase_flags,
    int m)
{
    if (phase_gate == 0u || d_row_phase_flags == nullptr) {
        return true;
    }
    const uint8_t ph = d_row_phase_flags[m];
    if (phase_gate == 1u) {
        return (ph == 1u);
    }
    return (ph == 2u);
}

// Stage 1: h[m, r] = desc.scale * sum_{i=0}^{in_dim-1} A[r, i] * x[m, i]
// Each block handles one row m = blockIdx.x and up to kStage1RTile rank rows
// starting at r0 = blockIdx.y * kStage1RTile, reusing x[m, i] across all R_TILE ranks.
// Early-exits immediately when desc.rank <= 0 || desc.scale == 0.0f or phase-gated off.
__global__ void runtime_lora_stage1_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slots,
    const RuntimeLoRASlotDesc* const* __restrict__ d_table_ptr,
    int slot,
    const float* __restrict__ x,
    float* __restrict__ tmp,
    int M,
    int in_dim_hint,
    int tmp_stride,
    const uint8_t* __restrict__ d_row_think_flags,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const RuntimeLoRASlotDesc* tbl = (d_table_ptr != nullptr) ? *d_table_ptr : d_slots;
    if (tbl == nullptr) {
        return;
    }
    const RuntimeLoRASlotDesc desc = tbl[slot];
    if (desc.rank <= 0 || desc.scale == 0.0f || desc.a == nullptr || desc.b == nullptr) {
        return;
    }

    const int m = static_cast<int>(blockIdx.x);
    const int r0 = static_cast<int>(blockIdx.y) * kStage1RTile;
    if (m >= M || r0 >= desc.rank) {
        return;
    }
    if (!lora_phase_row_active(desc.phase_gate, d_row_think_flags, m)) {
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
// Early-exits immediately when desc.rank <= 0 || desc.scale == 0.0f or phase-gated off (leaves y untouched!).
__global__ void runtime_lora_stage2_decode_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slots,
    const RuntimeLoRASlotDesc* const* __restrict__ d_table_ptr,
    int slot,
    const float* __restrict__ tmp,
    float* __restrict__ y,
    int M,
    int out_dim_hint,
    int tmp_stride,
    int y_stride,
    const uint8_t* __restrict__ d_row_think_flags,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const RuntimeLoRASlotDesc* tbl = (d_table_ptr != nullptr) ? *d_table_ptr : d_slots;
    if (tbl == nullptr) {
        return;
    }
    const RuntimeLoRASlotDesc desc = tbl[slot];
    if (desc.rank <= 0 || desc.scale == 0.0f || desc.a == nullptr || desc.b == nullptr) {
        return;
    }

    const int m = static_cast<int>(blockIdx.y);
    const int o = static_cast<int>(blockIdx.x) * kStage2Threads + static_cast<int>(threadIdx.x);
    const int out_dim = (desc.out_dim > 0) ? desc.out_dim : out_dim_hint;
    if (m >= M) {
        return;
    }
    if (!lora_phase_row_active(desc.phase_gate, d_row_think_flags, m)) {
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
// Skips entire tile with 0 B-matrix loads when all rows in the tile are phase-gated off.
__global__ void runtime_lora_stage2_prefill_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slots,
    const RuntimeLoRASlotDesc* const* __restrict__ d_table_ptr,
    int slot,
    const float* __restrict__ tmp,
    float* __restrict__ y,
    int M,
    int out_dim_hint,
    int tmp_stride,
    int y_stride,
    const uint8_t* __restrict__ d_row_think_flags,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const RuntimeLoRASlotDesc* tbl = (d_table_ptr != nullptr) ? *d_table_ptr : d_slots;
    if (tbl == nullptr) {
        return;
    }
    const RuntimeLoRASlotDesc desc = tbl[slot];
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
    uint32_t active_mask = 0u;
    #pragma unroll
    for (int ml = 0; ml < kStage2MTile; ++ml) {
        if (ml < m_cnt && lora_phase_row_active(desc.phase_gate, d_row_think_flags, m0 + ml)) {
            active_mask |= (1u << ml);
        }
    }
    if (active_mask == 0u) {
        return;
    }

    const int rank = min(desc.rank, kMaxSharedRank);
    __shared__ float sh_h[kStage2MTile][kMaxSharedRank];

    const int tid = static_cast<int>(threadIdx.x);
    const int total_h = m_cnt * rank;
    for (int idx = tid; idx < total_h; idx += kStage2Threads) {
        const int ml = idx / rank;
        const int r  = idx - ml * rank;
        sh_h[ml][r] = ((active_mask & (1u << ml)) != 0u)
            ? tmp[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r)]
            : 0.0f;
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
            if ((active_mask & (1u << ml)) != 0u) {
                acc[ml] += bv * sh_h[ml][r];
            }
        }
    }
    for (int r = rank; r < desc.rank; ++r) {
        const float bv = __bfloat162float(b_row[r]);
        #pragma unroll
        for (int ml = 0; ml < kStage2MTile; ++ml) {
            if ((active_mask & (1u << ml)) != 0u) {
                acc[ml] += bv * tmp[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r)];
            }
        }
    }

    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    #pragma unroll
    for (int ml = 0; ml < kStage2MTile; ++ml) {
        if ((active_mask & (1u << ml)) != 0u) {
            y[static_cast<size_t>(m0 + ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] += acc[ml];
        }
    }
}

// ============================================================================
// Block-1 Coalesced M-Tiled Transposed-B Fast Path (NEFON_LORA_COALESCED_MTILED!=0)
// ============================================================================

// Stage 1 (M-tiled + Wave32-safe __shfl_down reduction):
//   - Tiles up to kStage1ShflMTile (8) rows per blockIdx.x so A[r, i] is read ONCE across M rows
//     (7x reduction during FastMTP M=7 verify!).
//   - Processes kStage1ShflRTile (2) rank rows per blockIdx.y for 4x more active blocks on 96 CUs
//     while reusing x[m, i] across both rank rows.
//   - Uses strictly width-32 __shfl_down (safe on CUDA, RDNA3 Wave32, and CDNA Wave64; avoids
//     ROCm #6384), reducing LDS from 8,192 B -> 256 B (32x) and barriers from 9 -> 1 (9x).
__global__ void runtime_lora_stage1_mtiled_shfl_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slots,
    const RuntimeLoRASlotDesc* const* __restrict__ d_table_ptr,
    int slot,
    const float* __restrict__ x,
    float* __restrict__ tmp,
    int M,
    int in_dim_hint,
    int tmp_stride,
    const uint8_t* __restrict__ d_row_think_flags,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const RuntimeLoRASlotDesc* tbl = (d_table_ptr != nullptr) ? *d_table_ptr : d_slots;
    if (tbl == nullptr) {
        return;
    }
    const RuntimeLoRASlotDesc desc = tbl[slot];
    if (desc.rank <= 0 || desc.scale == 0.0f || desc.a == nullptr || desc.b == nullptr) {
        return;
    }

    const int m0 = static_cast<int>(blockIdx.x) * kStage1ShflMTile;
    const int r0 = static_cast<int>(blockIdx.y) * kStage1ShflRTile;
    if (m0 >= M || r0 >= desc.rank) {
        return;
    }

    const int m_cnt = min(kStage1ShflMTile, M - m0);
    uint32_t active_mask = 0u;
    #pragma unroll
    for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
        if (ml < m_cnt && lora_phase_row_active(desc.phase_gate, d_row_think_flags, m0 + ml)) {
            active_mask |= (1u << ml);
        }
    }
    if (active_mask == 0u) {
        return;
    }

    const int in_dim = (desc.in_dim > 0) ? desc.in_dim : in_dim_hint;
    const size_t in_dim_sz = static_cast<size_t>(in_dim);
    const int r_cnt = min(kStage1ShflRTile, desc.rank - r0);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane_id = tid & (kLoraWarpWidth - 1);
    const int warp_id = tid >> 5;

    const float* x_base = x + static_cast<size_t>(m0) * in_dim_sz;
    const __nv_bfloat16* a0 = desc.a + static_cast<size_t>(r0) * in_dim_sz;
    const __nv_bfloat16* a1 = a0 + in_dim_sz;

    float acc0[kStage1ShflMTile];
    float acc1[kStage1ShflMTile];
    #pragma unroll
    for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
        acc0[ml] = 0.0f;
        acc1[ml] = 0.0f;
    }

    if (r_cnt == 2) {
        for (int i = tid; i < in_dim; i += kStage1ShflThreads) {
            const float av0 = __bfloat162float(a0[i]);
            const float av1 = __bfloat162float(a1[i]);
            #pragma unroll
            for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
                if ((active_mask & (1u << ml)) != 0u) {
                    const float xv = x_base[static_cast<size_t>(ml) * in_dim_sz + static_cast<size_t>(i)];
                    acc0[ml] += av0 * xv;
                    acc1[ml] += av1 * xv;
                }
            }
        }
    } else {
        for (int i = tid; i < in_dim; i += kStage1ShflThreads) {
            const float av0 = __bfloat162float(a0[i]);
            #pragma unroll
            for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
                if ((active_mask & (1u << ml)) != 0u) {
                    const float xv = x_base[static_cast<size_t>(ml) * in_dim_sz + static_cast<size_t>(i)];
                    acc0[ml] += av0 * xv;
                }
            }
        }
    }

    __shared__ float sh_red[kStage1ShflMTile][kStage1ShflRTile][kStage1ShflNumWarps];
    #pragma unroll
    for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
        if ((active_mask & (1u << ml)) != 0u) {
            float v0 = acc0[ml];
            #pragma unroll
            for (int off = kLoraWarpWidth >> 1; off > 0; off >>= 1) {
                v0 += lora_wave32_shfl_down(v0, off);
            }
            if (lane_id == 0) {
                sh_red[ml][0][warp_id] = v0;
            }
            if (r_cnt == 2) {
                float v1 = acc1[ml];
                #pragma unroll
                for (int off = kLoraWarpWidth >> 1; off > 0; off >>= 1) {
                    v1 += lora_wave32_shfl_down(v1, off);
                }
                if (lane_id == 0) {
                    sh_red[ml][1][warp_id] = v1;
                }
            }
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane_id == 0) {
        const float sc = desc.scale;
        #pragma unroll
        for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
            if ((active_mask & (1u << ml)) != 0u) {
                float sum0 = 0.0f;
                #pragma unroll
                for (int w = 0; w < kStage1ShflNumWarps; ++w) {
                    sum0 += sh_red[ml][0][w];
                }
                const size_t row_off = static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r0);
                tmp[row_off] = sc * sum0;
                if (r_cnt == 2) {
                    float sum1 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < kStage1ShflNumWarps; ++w) {
                        sum1 += sh_red[ml][1][w];
                    }
                    tmp[row_off + 1] = sc * sum1;
                }
            }
        }
    }
}

// Stage 2 (M-tiled coalesced transposed-B kernel, handles both M<=8 decode/verify and M>8 prefill):
//   - desc.b is stored as BF16 B_T[rank, out_dim].
//   - Adjacent Wave32 lanes o, o+1 read B_T[r * out_dim + o] at stride 2 B (64 B per Wave32 =
//     100% sector coalescing; BlockThreads=64 reads 128 B = 1 full RDNA3 cache line per r row).
//   - Tiles up to kStage2MTile (8) rows per blockIdx.y so B_T is loaded ONCE across all M rows
//     and accumulated in FP32 registers acc[8].
//   - Unroll-by-4 over r exposes 4x memory-level parallelism per thread.
//   - Guards o < out_dim strictly after __syncthreads(); leaves gated-off rows & y_stride padding untouched.
template <int BlockThreads, int MaxShRank>
__global__ void runtime_lora_stage2_mtiled_bt_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slots,
    const RuntimeLoRASlotDesc* const* __restrict__ d_table_ptr,
    int slot,
    const float* __restrict__ tmp,
    float* __restrict__ y,
    int M,
    int out_dim_hint,
    int tmp_stride,
    int y_stride,
    const uint8_t* __restrict__ d_row_think_flags,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const RuntimeLoRASlotDesc* tbl = (d_table_ptr != nullptr) ? *d_table_ptr : d_slots;
    if (tbl == nullptr) {
        return;
    }
    const RuntimeLoRASlotDesc desc = tbl[slot];
    if (desc.rank <= 0 || desc.scale == 0.0f || desc.a == nullptr || desc.b == nullptr) {
        return;
    }

    const int m0 = static_cast<int>(blockIdx.y) * kStage2MTile;
    const int o = static_cast<int>(blockIdx.x) * BlockThreads + static_cast<int>(threadIdx.x);
    const int out_dim = (desc.out_dim > 0) ? desc.out_dim : out_dim_hint;
    if (m0 >= M) {
        return;
    }

    const int m_cnt = min(kStage2MTile, M - m0);
    uint32_t active_mask = 0u;
    #pragma unroll
    for (int ml = 0; ml < kStage2MTile; ++ml) {
        if (ml < m_cnt && lora_phase_row_active(desc.phase_gate, d_row_think_flags, m0 + ml)) {
            active_mask |= (1u << ml);
        }
    }
    if (active_mask == 0u) {
        return;
    }

    const int rank = min(desc.rank, MaxShRank);
    __shared__ float sh_h[kStage2MTile][MaxShRank];
    const int tid = static_cast<int>(threadIdx.x);
    #pragma unroll
    for (int ml = 0; ml < kStage2MTile; ++ml) {
        if ((active_mask & (1u << ml)) != 0u) {
            const float* h_row = tmp + static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride);
            for (int r = tid; r < rank; r += BlockThreads) {
                sh_h[ml][r] = h_row[r];
            }
        }
    }
    __syncthreads();

    if (o >= out_dim) {
        return;
    }

    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const __nv_bfloat16* b_col = desc.b + static_cast<size_t>(o);
    float acc[kStage2MTile];
    #pragma unroll
    for (int ml = 0; ml < kStage2MTile; ++ml) {
        acc[ml] = 0.0f;
    }

    int r = 0;
    for (; r + 3 < rank; r += 4) {
        const size_t base_off = static_cast<size_t>(r) * out_dim_sz;
        const float b0 = __bfloat162float(b_col[base_off]);
        const float b1 = __bfloat162float(b_col[base_off + out_dim_sz]);
        const float b2 = __bfloat162float(b_col[base_off + 2 * out_dim_sz]);
        const float b3 = __bfloat162float(b_col[base_off + 3 * out_dim_sz]);
        #pragma unroll
        for (int ml = 0; ml < kStage2MTile; ++ml) {
            if ((active_mask & (1u << ml)) != 0u) {
                acc[ml] += b0 * sh_h[ml][r];
                acc[ml] += b1 * sh_h[ml][r + 1];
                acc[ml] += b2 * sh_h[ml][r + 2];
                acc[ml] += b3 * sh_h[ml][r + 3];
            }
        }
    }
    for (; r < rank; ++r) {
        const float bv = __bfloat162float(b_col[static_cast<size_t>(r) * out_dim_sz]);
        #pragma unroll
        for (int ml = 0; ml < kStage2MTile; ++ml) {
            if ((active_mask & (1u << ml)) != 0u) {
                acc[ml] += bv * sh_h[ml][r];
            }
        }
    }
    // Fallback loop if desc.rank ever exceeds MaxShRank (guarded cleanly).
    for (int r_fb = rank; r_fb < desc.rank; ++r_fb) {
        const float bv = __bfloat162float(b_col[static_cast<size_t>(r_fb) * out_dim_sz]);
        #pragma unroll
        for (int ml = 0; ml < kStage2MTile; ++ml) {
            if ((active_mask & (1u << ml)) != 0u) {
                acc[ml] += bv * tmp[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r_fb)];
            }
        }
    }

    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    #pragma unroll
    for (int ml = 0; ml < kStage2MTile; ++ml) {
        if ((active_mask & (1u << ml)) != 0u) {
            y[static_cast<size_t>(m0 + ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] += acc[ml];
        }
    }
}

// ============================================================================
// P2-B Fused Vertical 3-Slot Runtime LoRA (NEFON_LORA_FUSED_MULTISLOT!=0)
// ============================================================================

// Stage 1 (M_tile=8, R_tile=1 per slot x 3 slots = 24 FP32 accumulators):
//   - Chosen over M_tile=8, R_tile=2 (68 VGPRs, 32 blocks @ r=64) and gridDim.z=3
//     (3x x-load instructions) after gfx1100 resource probing:
//     45 VGPRs, 68 SGPRs, 384 B LDS, 0 B scratch, 0 spills, 16 waves/SIMD,
//     64 active blocks @ r=64 (2x CU saturation over R_tile=2), TRUE 1x `x` register
//     load shared across Slot 0 (direct), Slot 1 (direct), and Slot 2 (indirect).
//   - Strictly width-32 __shfl_down (ROCm #6384 safe); 1 __syncthreads() total.
//   - Writes slot-major d_tmp planes: [3, M, tmp_stride_per_slot].
__global__ void runtime_lora_3slot_stage1_mtiled_shfl_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int slot_idx,
    const float* __restrict__ x,
    float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int tmp_stride_per_slot,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);

    const int m0 = static_cast<int>(blockIdx.x) * kStage1ShflMTile;
    const int r0 = static_cast<int>(blockIdx.y);
    if (m0 >= M || r0 >= tmp_stride_per_slot) {
        return;
    }

    const RuntimeLoRASlotDesc* tbl[kNumLoraSlots] = {
        d_slot0_table,
        d_slot1_table,
        (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr
    };

    const size_t in_dim_sz = static_cast<size_t>(in_dim);
    const int m_cnt = min(kStage1ShflMTile, M - m0);
    const __nv_bfloat16* a_row[kNumLoraSlots] = {nullptr, nullptr, nullptr};
    float sc[kNumLoraSlots] = {0.0f, 0.0f, 0.0f};
    uint32_t active_mask[kNumLoraSlots] = {0u, 0u, 0u};
    uint32_t union_mask = 0u;

    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        if (tbl[s] != nullptr) {
            const RuntimeLoRASlotDesc desc = tbl[s][slot_idx];
            if (desc.rank > r0 && desc.scale != 0.0f && desc.a != nullptr && desc.b != nullptr &&
                (desc.in_dim <= 0 || desc.in_dim == in_dim)) {
                uint32_t mk = 0u;
                #pragma unroll
                for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
                    if (ml < m_cnt && lora_phase_row_active(desc.phase_gate, d_row_phase_flags, m0 + ml)) {
                        mk |= (1u << ml);
                    }
                }
                if (mk != 0u) {
                    a_row[s] = desc.a + static_cast<size_t>(r0) * in_dim_sz;
                    sc[s] = desc.scale;
                    active_mask[s] = mk;
                    union_mask |= mk;
                }
            }
        }
    }
    if (union_mask == 0u) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane_id = tid & (kLoraWarpWidth - 1);
    const int warp_id = tid >> 5;
    const float* x_base = x + static_cast<size_t>(m0) * in_dim_sz;

    float acc[kNumLoraSlots][kStage1ShflMTile];
    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        #pragma unroll
        for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
            acc[s][ml] = 0.0f;
        }
    }

    for (int i = tid; i < in_dim; i += kStage1ShflThreads) {
        float av[kNumLoraSlots];
        #pragma unroll
        for (int s = 0; s < kNumLoraSlots; ++s) {
            av[s] = (a_row[s] != nullptr) ? __bfloat162float(a_row[s][i]) : 0.0f;
        }
        #pragma unroll
        for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
            if ((union_mask & (1u << ml)) != 0u) {
                const float xv = x_base[static_cast<size_t>(ml) * in_dim_sz + static_cast<size_t>(i)];
                #pragma unroll
                for (int s = 0; s < kNumLoraSlots; ++s) {
                    if ((active_mask[s] & (1u << ml)) != 0u) {
                        acc[s][ml] += av[s] * xv;
                    }
                }
            }
        }
    }

    __shared__ float sh_red[kNumLoraSlots][kStage1ShflMTile][kStage1ShflNumWarps];
    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        if (active_mask[s] == 0u) {
            continue;
        }
        #pragma unroll
        for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
            if ((active_mask[s] & (1u << ml)) != 0u) {
                float v = acc[s][ml];
                #pragma unroll
                for (int off = kLoraWarpWidth >> 1; off > 0; off >>= 1) {
                    v += lora_wave32_shfl_down(v, off);
                }
                if (lane_id == 0) {
                    sh_red[s][ml][warp_id] = v;
                }
            }
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane_id == 0) {
        const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);
        #pragma unroll
        for (int s = 0; s < kNumLoraSlots; ++s) {
            if (active_mask[s] == 0u) {
                continue;
            }
            float* t_s = d_tmp + static_cast<size_t>(s) * plane;
            #pragma unroll
            for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
                if ((active_mask[s] & (1u << ml)) != 0u) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < kStage1ShflNumWarps; ++w) {
                        sum += sh_red[s][ml][w];
                    }
                    t_s[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride_per_slot) + static_cast<size_t>(r0)] =
                        sc[s] * sum;
                }
            }
        }
    }
}

// Stage 2 (M-tiled coalesced transposed-B, 3 slots fused into ONE `acc[8]` + ONE `y` RMW):
//   - Reuses a single `sh_h[8][MaxShRank]` tile across active slots s in {0, 1, 2}
//     (2,048 B LDS for MaxShRank=64; 16,384 B LDS for MaxShRank=512).
//   - All active slots accumulate directly into the same FP32 `acc[0..7]` registers ->
//     0 extra accumulator VGPRs and exactly 1x `y` RMW per active (m, o).
//   - Guards o < out_dim strictly between/after uniform barriers; leaves gated-off rows
//     and y_stride padding bytes bit-exact untouched.
template <int BlockThreads, int MaxShRank>
__global__ void runtime_lora_3slot_stage2_mtiled_bt_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int slot_idx,
    const float* __restrict__ d_tmp,
    float* __restrict__ y,
    int M,
    int out_dim,
    int tmp_stride_per_slot,
    int y_stride,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);

    const int m0 = static_cast<int>(blockIdx.y) * kStage2MTile;
    const int o = static_cast<int>(blockIdx.x) * BlockThreads + static_cast<int>(threadIdx.x);
    if (m0 >= M) {
        return;
    }

    const RuntimeLoRASlotDesc* tbl[kNumLoraSlots] = {
        d_slot0_table,
        d_slot1_table,
        (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr
    };

    const int m_cnt = min(kStage2MTile, M - m0);
    RuntimeLoRASlotDesc desc[kNumLoraSlots];
    uint32_t active_mask[kNumLoraSlots] = {0u, 0u, 0u};
    uint32_t union_mask = 0u;

    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        desc[s].a = nullptr;
        desc[s].b = nullptr;
        desc[s].scale = 0.0f;
        desc[s].rank = 0;
        if (tbl[s] != nullptr) {
            const RuntimeLoRASlotDesc d = tbl[s][slot_idx];
            if (d.rank > 0 && d.scale != 0.0f && d.a != nullptr && d.b != nullptr &&
                (d.out_dim <= 0 || d.out_dim == out_dim)) {
                uint32_t mk = 0u;
                #pragma unroll
                for (int ml = 0; ml < kStage2MTile; ++ml) {
                    if (ml < m_cnt && lora_phase_row_active(d.phase_gate, d_row_phase_flags, m0 + ml)) {
                        mk |= (1u << ml);
                    }
                }
                if (mk != 0u) {
                    desc[s] = d;
                    active_mask[s] = mk;
                    union_mask |= mk;
                }
            }
        }
    }
    if (union_mask == 0u) {
        return;
    }

    __shared__ float sh_h[kStage2MTile][MaxShRank];
    const int tid = static_cast<int>(threadIdx.x);
    const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);
    const size_t out_dim_sz = static_cast<size_t>(out_dim);

    float acc[kStage2MTile];
    #pragma unroll
    for (int ml = 0; ml < kStage2MTile; ++ml) {
        acc[ml] = 0.0f;
    }

    const int last_s = (active_mask[2] != 0u) ? 2 : ((active_mask[1] != 0u) ? 1 : 0);
    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        if (active_mask[s] == 0u) {
            continue;
        }
        const int rank = min(desc[s].rank, MaxShRank);
        const float* t_s = d_tmp + static_cast<size_t>(s) * plane;
        #pragma unroll
        for (int ml = 0; ml < kStage2MTile; ++ml) {
            if ((active_mask[s] & (1u << ml)) != 0u) {
                const float* h_row = t_s + static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride_per_slot);
                for (int r = tid; r < rank; r += BlockThreads) {
                    sh_h[ml][r] = h_row[r];
                }
            }
        }
        __syncthreads();

        if (o < out_dim) {
            const __nv_bfloat16* b_col = desc[s].b + static_cast<size_t>(o);
            int r = 0;
            for (; r + 3 < rank; r += 4) {
                const size_t base_off = static_cast<size_t>(r) * out_dim_sz;
                const float b0 = __bfloat162float(b_col[base_off]);
                const float b1 = __bfloat162float(b_col[base_off + out_dim_sz]);
                const float b2 = __bfloat162float(b_col[base_off + 2 * out_dim_sz]);
                const float b3 = __bfloat162float(b_col[base_off + 3 * out_dim_sz]);
                #pragma unroll
                for (int ml = 0; ml < kStage2MTile; ++ml) {
                    if ((active_mask[s] & (1u << ml)) != 0u) {
                        acc[ml] += b0 * sh_h[ml][r] + b1 * sh_h[ml][r + 1] +
                                   b2 * sh_h[ml][r + 2] + b3 * sh_h[ml][r + 3];
                    }
                }
            }
            for (; r < rank; ++r) {
                const float bv = __bfloat162float(b_col[static_cast<size_t>(r) * out_dim_sz]);
                #pragma unroll
                for (int ml = 0; ml < kStage2MTile; ++ml) {
                    if ((active_mask[s] & (1u << ml)) != 0u) {
                        acc[ml] += bv * sh_h[ml][r];
                    }
                }
            }
            // Fallback loop if desc[s].rank ever exceeds MaxShRank (guarded cleanly).
            for (int r_fb = rank; r_fb < desc[s].rank; ++r_fb) {
                const float bv = __bfloat162float(b_col[static_cast<size_t>(r_fb) * out_dim_sz]);
                #pragma unroll
                for (int ml = 0; ml < kStage2MTile; ++ml) {
                    if ((active_mask[s] & (1u << ml)) != 0u) {
                        acc[ml] += bv * t_s[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride_per_slot) + static_cast<size_t>(r_fb)];
                    }
                }
            }
        }
        // Uniform barrier before a later active slot overwrites sh_h.
        if (s < last_s) {
            __syncthreads();
        }
    }

    if (o < out_dim) {
        const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
        #pragma unroll
        for (int ml = 0; ml < kStage2MTile; ++ml) {
            if ((union_mask & (1u << ml)) != 0u) {
                y[static_cast<size_t>(m0 + ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] += acc[ml];
            }
        }
    }
}

inline void dispatch_runtime_lora(
    const RuntimeLoRASlotDesc* d_slots,
    const RuntimeLoRASlotDesc* const* d_table_ptr,
    int slot,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float* tmp,
    int tmp_stride,
    cudaStream_t stream,
    int y_stride,
    const uint8_t* d_row_think_flags,
    const int32_t* d_early_stop = nullptr)
{
    if (lora_coalesced_mtiled_enabled()) {
        const int m_blocks1 = (M + kStage1ShflMTile - 1) / kStage1ShflMTile;
        const int r_blocks1 = (tmp_stride + kStage1ShflRTile - 1) / kStage1ShflRTile;
        const dim3 grid1(static_cast<unsigned int>(m_blocks1), static_cast<unsigned int>(r_blocks1));
        runtime_lora_stage1_mtiled_shfl_kernel<<<grid1, kStage1ShflThreads, 0, stream>>>(
            d_slots, d_table_ptr, slot, x, tmp, M, in_dim, tmp_stride, d_row_think_flags, d_early_stop);

        const int m_blocks2 = (M + kStage2MTile - 1) / kStage2MTile;
        if (M <= kStage2MTile) {
            const int o_blocks2 = (out_dim + kStage2BtDecodeThreads - 1) / kStage2BtDecodeThreads;
            const dim3 grid2(static_cast<unsigned int>(o_blocks2), static_cast<unsigned int>(m_blocks2));
            if (tmp_stride <= kStage2BtFastSharedRank) {
                runtime_lora_stage2_mtiled_bt_kernel<kStage2BtDecodeThreads, kStage2BtFastSharedRank>
                    <<<grid2, kStage2BtDecodeThreads, 0, stream>>>(
                        d_slots, d_table_ptr, slot, tmp, y, M, out_dim, tmp_stride, y_stride, d_row_think_flags, d_early_stop);
            } else {
                runtime_lora_stage2_mtiled_bt_kernel<kStage2BtDecodeThreads, kMaxSharedRank>
                    <<<grid2, kStage2BtDecodeThreads, 0, stream>>>(
                        d_slots, d_table_ptr, slot, tmp, y, M, out_dim, tmp_stride, y_stride, d_row_think_flags, d_early_stop);
            }
        } else {
            const int o_blocks2 = (out_dim + kStage2BtPrefillThreads - 1) / kStage2BtPrefillThreads;
            const dim3 grid2(static_cast<unsigned int>(o_blocks2), static_cast<unsigned int>(m_blocks2));
            runtime_lora_stage2_mtiled_bt_kernel<kStage2BtPrefillThreads, kMaxSharedRank>
                <<<grid2, kStage2BtPrefillThreads, 0, stream>>>(
                    d_slots, d_table_ptr, slot, tmp, y, M, out_dim, tmp_stride, y_stride, d_row_think_flags, d_early_stop);
        }
        return;
    }

    // Legacy path (NEFON_LORA_COALESCED_MTILED=0): byte-identical dispatch.
    const int r_blocks = (tmp_stride + kStage1RTile - 1) / kStage1RTile;
    const dim3 grid1(static_cast<unsigned int>(M), static_cast<unsigned int>(r_blocks));
    runtime_lora_stage1_kernel<<<grid1, kStage1Threads, 0, stream>>>(
        d_slots, d_table_ptr, slot, x, tmp, M, in_dim, tmp_stride, d_row_think_flags, d_early_stop);

    const int o_blocks = (out_dim + kStage2Threads - 1) / kStage2Threads;
    if (M <= 8) {
        const dim3 grid2(static_cast<unsigned int>(o_blocks), static_cast<unsigned int>(M));
        runtime_lora_stage2_decode_kernel<<<grid2, kStage2Threads, 0, stream>>>(
            d_slots, d_table_ptr, slot, tmp, y, M, out_dim, tmp_stride, y_stride, d_row_think_flags, d_early_stop);
    } else {
        const int m_blocks = (M + kStage2MTile - 1) / kStage2MTile;
        const dim3 grid2(static_cast<unsigned int>(o_blocks), static_cast<unsigned int>(m_blocks));
        runtime_lora_stage2_prefill_kernel<<<grid2, kStage2Threads, 0, stream>>>(
            d_slots, d_table_ptr, slot, tmp, y, M, out_dim, tmp_stride, y_stride, d_row_think_flags, d_early_stop);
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
    int y_stride,
    const uint8_t* d_row_think_flags)
{
    if (!d_slots || slot < 0 || !x || !y || !tmp || M <= 0 || in_dim <= 0 || out_dim <= 0 || tmp_stride <= 0) {
        return;
    }
    dispatch_runtime_lora(
        d_slots, nullptr, slot, x, y, M, in_dim, out_dim, tmp, tmp_stride, stream, y_stride, d_row_think_flags);
}

void launch_nemochonk_runtime_lora_add_indirect(
    const RuntimeLoRASlotDesc* const* d_table_ptr,
    int slot,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float* tmp,
    int tmp_stride,
    cudaStream_t stream,
    int y_stride,
    const uint8_t* d_row_think_flags)
{
    if (!d_table_ptr || slot < 0 || !x || !y || !tmp || M <= 0 || in_dim <= 0 || out_dim <= 0 || tmp_stride <= 0) {
        return;
    }
    dispatch_runtime_lora(
        nullptr, d_table_ptr, slot, x, y, M, in_dim, out_dim, tmp, tmp_stride, stream, y_stride, d_row_think_flags);
}

void launch_nemochonk_runtime_lora_add_3slot(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float* d_tmp,
    int tmp_stride_per_slot,
    cudaStream_t stream,
    int y_stride,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop)
{
    if (slot_idx < 0 || !x || !y || !d_tmp || M <= 0 || in_dim <= 0 || out_dim <= 0 || tmp_stride_per_slot <= 0) {
        return;
    }
    if (!d_slot0_table && !d_slot1_table && !d_slot2_ptr) {
        return;
    }

    if (!lora_fused_multislot_enabled() || !lora_coalesced_mtiled_enabled()) {
        const size_t slot_plane = static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);
        if (d_slot0_table != nullptr) {
            dispatch_runtime_lora(
                d_slot0_table, nullptr, slot_idx, x, y, M, in_dim, out_dim,
                d_tmp, tmp_stride_per_slot, stream, y_stride, d_row_phase_flags, d_early_stop);
        }
        if (d_slot1_table != nullptr) {
            dispatch_runtime_lora(
                d_slot1_table, nullptr, slot_idx, x, y, M, in_dim, out_dim,
                d_tmp + slot_plane, tmp_stride_per_slot, stream, y_stride, d_row_phase_flags, d_early_stop);
        }
        if (d_slot2_ptr != nullptr) {
            dispatch_runtime_lora(
                nullptr, d_slot2_ptr, slot_idx, x, y, M, in_dim, out_dim,
                d_tmp + 2 * slot_plane, tmp_stride_per_slot, stream, y_stride, d_row_phase_flags, d_early_stop);
        }
        return;
    }

    const int m_blocks1 = (M + kStage1ShflMTile - 1) / kStage1ShflMTile;
    const dim3 grid1(static_cast<unsigned int>(m_blocks1), static_cast<unsigned int>(tmp_stride_per_slot));
    runtime_lora_3slot_stage1_mtiled_shfl_kernel<<<grid1, kStage1ShflThreads, 0, stream>>>(
        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
        M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);

    const int m_blocks2 = (M + kStage2MTile - 1) / kStage2MTile;
    if (M <= kStage2MTile) {
        const int o_blocks2 = (out_dim + kStage2BtDecodeThreads - 1) / kStage2BtDecodeThreads;
        const dim3 grid2(static_cast<unsigned int>(o_blocks2), static_cast<unsigned int>(m_blocks2));
        if (tmp_stride_per_slot <= kStage2BtFastSharedRank) {
            runtime_lora_3slot_stage2_mtiled_bt_kernel<kStage2BtDecodeThreads, kStage2BtFastSharedRank>
                <<<grid2, kStage2BtDecodeThreads, 0, stream>>>(
                    d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y,
                    M, out_dim, tmp_stride_per_slot, y_stride, d_row_phase_flags, d_early_stop);
        } else {
            runtime_lora_3slot_stage2_mtiled_bt_kernel<kStage2BtDecodeThreads, kMaxSharedRank>
                <<<grid2, kStage2BtDecodeThreads, 0, stream>>>(
                    d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y,
                    M, out_dim, tmp_stride_per_slot, y_stride, d_row_phase_flags, d_early_stop);
        }
    } else {
        const int o_blocks2 = (out_dim + kStage2BtPrefillThreads - 1) / kStage2BtPrefillThreads;
        const dim3 grid2(static_cast<unsigned int>(o_blocks2), static_cast<unsigned int>(m_blocks2));
        if (tmp_stride_per_slot <= kStage2BtFastSharedRank) {
            runtime_lora_3slot_stage2_mtiled_bt_kernel<kStage2BtPrefillThreads, kStage2BtFastSharedRank>
                <<<grid2, kStage2BtPrefillThreads, 0, stream>>>(
                    d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y,
                    M, out_dim, tmp_stride_per_slot, y_stride, d_row_phase_flags, d_early_stop);
        } else {
            runtime_lora_3slot_stage2_mtiled_bt_kernel<kStage2BtPrefillThreads, kMaxSharedRank>
                <<<grid2, kStage2BtPrefillThreads, 0, stream>>>(
                    d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y,
                    M, out_dim, tmp_stride_per_slot, y_stride, d_row_phase_flags, d_early_stop);
        }
    }
}

} // namespace nemochonk
} // namespace hf
