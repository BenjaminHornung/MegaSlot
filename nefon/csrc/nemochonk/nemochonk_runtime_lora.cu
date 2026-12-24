#include "nemochonk_runtime_lora.cuh"
#include "nemochonk_lora.hpp"

#if defined(NEFON_HAS_V7_RDNA3_KERNELS) && \
    (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(NEFON_USE_HIP))
#include "nemochonk_v7_rdna3_kernels.cuh"
#define NEFON_RUNTIME_LORA_CAN_CALL_V7_RDNA3 1
#else
#define NEFON_RUNTIME_LORA_CAN_CALL_V7_RDNA3 0
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>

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
constexpr int kStage1ShflThreads      = 128;
constexpr int kStage1ShflLargeThreads = 256;
constexpr int kStage1ShflNumWarps     = kStage1ShflThreads / kLoraWarpWidth; // 4
constexpr int kStage1ShflRTile        = 2;
constexpr int kStage1ShflMTile        = 8;
constexpr int kStage2BtSmallOutDim    = 1024;
constexpr int kStage2BtSmallThreads   = 32;  // 1 Wave32: 2x CTAs on small out_dim (e.g. 28x routed_down=768)
constexpr int kStage2BtDecodeThreads  = 64;  // 2 Wave32s = 1 full 128 B cache line per r row
constexpr int kStage2BtPrefillThreads = 128;
constexpr int kStage2BtFastSharedRank = 64;
constexpr int kNumLoraSlots = 3; // Slot 0 (direct) + Slot 1 (direct) + Slot 2 (indirect)

// Unpack 4 little-endian BF16 values stored in an 8-byte aligned uint2 into float4.
// Exact bit-shift conversion matching __bfloat162float (preserves signed 0, Inf, NaN).
__device__ __forceinline__ float4 bf16x4_uint2_to_float4(uint2 u) {
    float4 out;
    out.x = __uint_as_float((u.x & 0xFFFFu) << 16);
    out.y = __uint_as_float(u.x & 0xFFFF0000u);
    out.z = __uint_as_float((u.y & 0xFFFFu) << 16);
    out.w = __uint_as_float(u.y & 0xFFFF0000u);
    return out;
}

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
template <bool EnableVec4>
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

    bool used_vec4 = false;
    if constexpr (EnableVec4) {
        if (lora_vec4_eligible(in_dim, x_base, a0, (r_cnt == 2) ? a1 : nullptr)) {
            used_vec4 = true;
            const int in_dim4 = in_dim >> 2;
            const size_t in_dim4_sz = static_cast<size_t>(in_dim4);
            const float4* x4_base = reinterpret_cast<const float4*>(x_base);
            const uint2* a0_4 = reinterpret_cast<const uint2*>(a0);
            const uint2* a1_4 = reinterpret_cast<const uint2*>(a1);
            if (r_cnt == 2) {
                for (int i4 = tid; i4 < in_dim4; i4 += kStage1ShflThreads) {
                    const float4 av0 = bf16x4_uint2_to_float4(a0_4[i4]);
                    const float4 av1 = bf16x4_uint2_to_float4(a1_4[i4]);
                    #pragma unroll
                    for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
                        if ((active_mask & (1u << ml)) != 0u) {
                            const float4 xv = x4_base[static_cast<size_t>(ml) * in_dim4_sz + static_cast<size_t>(i4)];
                            acc0[ml] += av0.x * xv.x + av0.y * xv.y + av0.z * xv.z + av0.w * xv.w;
                            acc1[ml] += av1.x * xv.x + av1.y * xv.y + av1.z * xv.z + av1.w * xv.w;
                        }
                    }
                }
            } else {
                for (int i4 = tid; i4 < in_dim4; i4 += kStage1ShflThreads) {
                    const float4 av0 = bf16x4_uint2_to_float4(a0_4[i4]);
                    #pragma unroll
                    for (int ml = 0; ml < kStage1ShflMTile; ++ml) {
                        if ((active_mask & (1u << ml)) != 0u) {
                            const float4 xv = x4_base[static_cast<size_t>(ml) * in_dim4_sz + static_cast<size_t>(i4)];
                            acc0[ml] += av0.x * xv.x + av0.y * xv.y + av0.z * xv.z + av0.w * xv.w;
                        }
                    }
                }
            }
        }
    }

    if (!used_vec4) {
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

// Stage 1 (M_tile in {1, 8}, R_tile=1 per slot x 3 slots):
//   - Vectorized float4 (x) + uint2 (4x BF16 A) fast path when EnableVec4 && aligned & in_dim%4==0;
//     exact scalar fallback for unaligned pointers or in_dim%4 != 0.
//   - MTile=1 drops accumulator VGPRs from 24 -> 3 and LDS from 384 B -> 48/96 B for decode,
//     allowing BlockThreads=256 (2 waves/SIMD on 64 active CUs) when in_dim >= 2048.
//   - Strictly width-32 __shfl_down (ROCm #6384 safe); 1 __syncthreads() total.
//   - Writes slot-major d_tmp planes: [3, M, tmp_stride_per_slot].
template <int BlockThreads, int MTile, bool EnableVec4>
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

    const int m0 = static_cast<int>(blockIdx.x) * MTile;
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
    const int m_cnt = (MTile == 1) ? 1 : min(MTile, M - m0);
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
                for (int ml = 0; ml < MTile; ++ml) {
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

    constexpr int kNumWarps = BlockThreads / kLoraWarpWidth;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane_id = tid & (kLoraWarpWidth - 1);
    const int warp_id = tid >> 5;
    const float* x_base = x + static_cast<size_t>(m0) * in_dim_sz;

    float acc[kNumLoraSlots][MTile];
    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        #pragma unroll
        for (int ml = 0; ml < MTile; ++ml) {
            acc[s][ml] = 0.0f;
        }
    }

    bool used_vec4 = false;
    if constexpr (EnableVec4) {
        if (lora_vec4_eligible(in_dim, x_base, a_row[0], a_row[1], a_row[2])) {
            used_vec4 = true;
            const int in_dim4 = in_dim >> 2;
            const size_t in_dim4_sz = static_cast<size_t>(in_dim4);
            const float4* x4_base = reinterpret_cast<const float4*>(x_base);
            const uint2* a4_row[kNumLoraSlots];
            #pragma unroll
            for (int s = 0; s < kNumLoraSlots; ++s) {
                a4_row[s] = reinterpret_cast<const uint2*>(a_row[s]);
            }
            for (int i4 = tid; i4 < in_dim4; i4 += BlockThreads) {
                float4 av[kNumLoraSlots];
                #pragma unroll
                for (int s = 0; s < kNumLoraSlots; ++s) {
                    if (a4_row[s] != nullptr) {
                        av[s] = bf16x4_uint2_to_float4(a4_row[s][i4]);
                    } else {
                        av[s].x = 0.0f;
                        av[s].y = 0.0f;
                        av[s].z = 0.0f;
                        av[s].w = 0.0f;
                    }
                }
                #pragma unroll
                for (int ml = 0; ml < MTile; ++ml) {
                    if (MTile == 1 || (union_mask & (1u << ml)) != 0u) {
                        const float4 xv = x4_base[static_cast<size_t>(ml) * in_dim4_sz + static_cast<size_t>(i4)];
                        #pragma unroll
                        for (int s = 0; s < kNumLoraSlots; ++s) {
                            if ((active_mask[s] & (1u << ml)) != 0u) {
                                acc[s][ml] += av[s].x * xv.x + av[s].y * xv.y + av[s].z * xv.z + av[s].w * xv.w;
                            }
                        }
                    }
                }
            }
        }
    }

    if (!used_vec4) {
        for (int i = tid; i < in_dim; i += BlockThreads) {
            float av[kNumLoraSlots];
            #pragma unroll
            for (int s = 0; s < kNumLoraSlots; ++s) {
                av[s] = (a_row[s] != nullptr) ? __bfloat162float(a_row[s][i]) : 0.0f;
            }
            #pragma unroll
            for (int ml = 0; ml < MTile; ++ml) {
                if (MTile == 1 || (union_mask & (1u << ml)) != 0u) {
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
    }

    __shared__ float sh_red[kNumLoraSlots][MTile][kNumWarps];
    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        if (active_mask[s] == 0u) {
            continue;
        }
        #pragma unroll
        for (int ml = 0; ml < MTile; ++ml) {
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
            for (int ml = 0; ml < MTile; ++ml) {
                if ((active_mask[s] & (1u << ml)) != 0u) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < kNumWarps; ++w) {
                        sum += sh_red[s][ml][w];
                    }
                    t_s[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride_per_slot) + static_cast<size_t>(r0)] =
                        sc[s] * sum;
                }
            }
        }
    }
}

// Stage 2 (M-tiled coalesced transposed-B, 3 slots fused into ONE `acc[8]` + ONE `y` RMW,
// optionally fusing ClampedReLU2 in-register on writeback):
//   - Reuses a single `sh_h[8][MaxShRank]` tile across active slots s in {0, 1, 2}
//     (2,048 B LDS for MaxShRank=64; 16,384 B LDS for MaxShRank=512).
//   - All active slots accumulate directly into the same FP32 `acc[0..7]` registers ->
//     0 extra accumulator VGPRs and exactly 1x `y` RMW per active (m, o).
//   - CRITICAL when FuseClampedRelu2 == true: NEVER early-returns on union_mask == 0;
//     every row m0 + ml < M and column o < out_dim receives lora_clamped_relu2_scalar().
//   - Guards o < out_dim strictly between/after uniform barriers; leaves y_stride padding untouched.
template <int BlockThreads, int MaxShRank, bool FuseClampedRelu2>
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
    float clamp_scale,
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

    if constexpr (!FuseClampedRelu2) {
        if (union_mask == 0u) {
            return;
        }
    }

    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;

    if (union_mask != 0u) {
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
            #pragma unroll
            for (int ml = 0; ml < kStage2MTile; ++ml) {
                if constexpr (FuseClampedRelu2) {
                    if (ml < m_cnt) {
                        float& dst = y[static_cast<size_t>(m0 + ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)];
                        const float v = ((union_mask & (1u << ml)) != 0u) ? (dst + acc[ml]) : dst;
                        dst = lora_clamped_relu2_scalar(v, clamp_scale);
                    }
                } else {
                    if ((union_mask & (1u << ml)) != 0u) {
                        y[static_cast<size_t>(m0 + ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] += acc[ml];
                    }
                }
            }
        }
    } else if constexpr (FuseClampedRelu2) {
        // union_mask == 0: zero LDS/B-matrix work, still apply ClampedReLU2 to every row in tile.
        if (o < out_dim) {
            #pragma unroll
            for (int ml = 0; ml < kStage2MTile; ++ml) {
                if (ml < m_cnt) {
                    float& dst = y[static_cast<size_t>(m0 + ml) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)];
                    dst = lora_clamped_relu2_scalar(dst, clamp_scale);
                }
            }
        }
    }
}

// Stride-safe ClampedReLU2 fallback kernel for null-table / disabled-env-flag paths.
// Leaves any y_stride padding (o >= out_dim) untouched.
__global__ __launch_bounds__(256)
void runtime_lora_clamped_relu2_strided_kernel(
    float* __restrict__ y,
    int M,
    int out_dim,
    int y_stride,
    float clamp_scale,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(out_dim);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if (eff_stride == out_dim) {
        for (size_t i = idx; i < total; i += stride) {
            y[i] = lora_clamped_relu2_scalar(y[i], clamp_scale);
        }
    } else {
        const size_t out_dim_sz = static_cast<size_t>(out_dim);
        const size_t eff_stride_sz = static_cast<size_t>(eff_stride);
        for (size_t i = idx; i < total; i += stride) {
            const size_t m = i / out_dim_sz;
            const size_t o = i - m * out_dim_sz;
            float& dst = y[m * eff_stride_sz + o];
            dst = lora_clamped_relu2_scalar(dst, clamp_scale);
        }
    }
}

inline void launch_clamped_relu2_strided(
    float* y,
    int M,
    int out_dim,
    int y_stride,
    float clamp_scale,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (!y || M <= 0 || out_dim <= 0) {
        return;
    }
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(out_dim);
    const unsigned int blocks = static_cast<unsigned int>(std::min<size_t>((total + 255) / 256, 65535));
    runtime_lora_clamped_relu2_strided_kernel<<<blocks, 256, 0, stream>>>(
        y, M, out_dim, y_stride, clamp_scale, d_early_stop);
}

template <int MTile, bool EnableVec4>
inline void launch_3slot_stage1_for_tile(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int slot_idx,
    const float* x,
    float* d_tmp,
    int M,
    int in_dim,
    int tmp_stride_per_slot,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop)
{
    const int m_blocks1 = (M + MTile - 1) / MTile;
    const dim3 grid1(static_cast<unsigned int>(m_blocks1), static_cast<unsigned int>(tmp_stride_per_slot));
    if constexpr (MTile == 1) {
        if (in_dim >= 2048) {
            runtime_lora_3slot_stage1_mtiled_shfl_kernel<kStage1ShflLargeThreads, 1, EnableVec4>
                <<<grid1, kStage1ShflLargeThreads, 0, stream>>>(
                    d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                    M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
            return;
        }
    }
    runtime_lora_3slot_stage1_mtiled_shfl_kernel<kStage1ShflThreads, MTile, EnableVec4>
        <<<grid1, kStage1ShflThreads, 0, stream>>>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
            M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
}

template <int BlockThreads, bool FuseClampedRelu2>
inline void launch_3slot_stage2_for_threads(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int slot_idx,
    const float* d_tmp,
    float* y,
    int M,
    int out_dim,
    int tmp_stride_per_slot,
    int y_stride,
    float clamp_scale,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop)
{
    const int m_blocks2 = (M + kStage2MTile - 1) / kStage2MTile;
    const int o_blocks2 = (out_dim + BlockThreads - 1) / BlockThreads;
    const dim3 grid2(static_cast<unsigned int>(o_blocks2), static_cast<unsigned int>(m_blocks2));
    if (tmp_stride_per_slot <= kStage2BtFastSharedRank) {
        runtime_lora_3slot_stage2_mtiled_bt_kernel<BlockThreads, kStage2BtFastSharedRank, FuseClampedRelu2>
            <<<grid2, BlockThreads, 0, stream>>>(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y,
                M, out_dim, tmp_stride_per_slot, y_stride, clamp_scale, d_row_phase_flags, d_early_stop);
    } else {
        runtime_lora_3slot_stage2_mtiled_bt_kernel<BlockThreads, kMaxSharedRank, FuseClampedRelu2>
            <<<grid2, BlockThreads, 0, stream>>>(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y,
                M, out_dim, tmp_stride_per_slot, y_stride, clamp_scale, d_row_phase_flags, d_early_stop);
    }
}

template <bool FuseClampedRelu2>
inline void dispatch_3slot_fused_lora(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float clamp_scale,
    float* d_tmp,
    int tmp_stride_per_slot,
    cudaStream_t stream,
    int y_stride,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop)
{
    if (lora_vec4_enabled()) {
        if (M == 1) {
            launch_3slot_stage1_for_tile<1, true>(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                M, in_dim, tmp_stride_per_slot, stream, d_row_phase_flags, d_early_stop);
        } else {
            launch_3slot_stage1_for_tile<kStage1ShflMTile, true>(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                M, in_dim, tmp_stride_per_slot, stream, d_row_phase_flags, d_early_stop);
        }
    } else {
        if (M == 1) {
            launch_3slot_stage1_for_tile<1, false>(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                M, in_dim, tmp_stride_per_slot, stream, d_row_phase_flags, d_early_stop);
        } else {
            launch_3slot_stage1_for_tile<kStage1ShflMTile, false>(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                M, in_dim, tmp_stride_per_slot, stream, d_row_phase_flags, d_early_stop);
        }
    }

    if (M <= kStage2MTile) {
        if (out_dim <= kStage2BtSmallOutDim) {
            launch_3slot_stage2_for_threads<kStage2BtSmallThreads, FuseClampedRelu2>(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y,
                M, out_dim, tmp_stride_per_slot, y_stride, clamp_scale, stream, d_row_phase_flags, d_early_stop);
        } else {
            launch_3slot_stage2_for_threads<kStage2BtDecodeThreads, FuseClampedRelu2>(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y,
                M, out_dim, tmp_stride_per_slot, y_stride, clamp_scale, stream, d_row_phase_flags, d_early_stop);
        }
    } else {
        launch_3slot_stage2_for_threads<kStage2BtPrefillThreads, FuseClampedRelu2>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y,
            M, out_dim, tmp_stride_per_slot, y_stride, clamp_scale, stream, d_row_phase_flags, d_early_stop);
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
        if (lora_vec4_enabled()) {
            runtime_lora_stage1_mtiled_shfl_kernel<true><<<grid1, kStage1ShflThreads, 0, stream>>>(
                d_slots, d_table_ptr, slot, x, tmp, M, in_dim, tmp_stride, d_row_think_flags, d_early_stop);
        } else {
            runtime_lora_stage1_mtiled_shfl_kernel<false><<<grid1, kStage1ShflThreads, 0, stream>>>(
                d_slots, d_table_ptr, slot, x, tmp, M, in_dim, tmp_stride, d_row_think_flags, d_early_stop);
        }

        const int m_blocks2 = (M + kStage2MTile - 1) / kStage2MTile;
        if (M <= kStage2MTile) {
            const int threads2 = (out_dim <= kStage2BtSmallOutDim) ? kStage2BtSmallThreads : kStage2BtDecodeThreads;
            const int o_blocks2 = (out_dim + threads2 - 1) / threads2;
            const dim3 grid2(static_cast<unsigned int>(o_blocks2), static_cast<unsigned int>(m_blocks2));
            if (out_dim <= kStage2BtSmallOutDim) {
                if (tmp_stride <= kStage2BtFastSharedRank) {
                    runtime_lora_stage2_mtiled_bt_kernel<kStage2BtSmallThreads, kStage2BtFastSharedRank>
                        <<<grid2, kStage2BtSmallThreads, 0, stream>>>(
                            d_slots, d_table_ptr, slot, tmp, y, M, out_dim, tmp_stride, y_stride, d_row_think_flags, d_early_stop);
                } else {
                    runtime_lora_stage2_mtiled_bt_kernel<kStage2BtSmallThreads, kMaxSharedRank>
                        <<<grid2, kStage2BtSmallThreads, 0, stream>>>(
                            d_slots, d_table_ptr, slot, tmp, y, M, out_dim, tmp_stride, y_stride, d_row_think_flags, d_early_stop);
                }
            } else if (tmp_stride <= kStage2BtFastSharedRank) {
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

    dispatch_3slot_fused_lora<false>(
        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, y,
        M, in_dim, out_dim, 0.0f, d_tmp, tmp_stride_per_slot,
        stream, y_stride, d_row_phase_flags, d_early_stop);
}

void launch_nemochonk_runtime_lora_add_3slot_clamped_relu2(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float clamp_scale,
    float* d_tmp,
    int tmp_stride_per_slot,
    cudaStream_t stream,
    int y_stride,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop)
{
    if (!y || M <= 0 || out_dim <= 0) {
        return;
    }

    const bool can_run_lora =
        (d_slot0_table || d_slot1_table || d_slot2_ptr) &&
        (slot_idx >= 0) && (x != nullptr) && (d_tmp != nullptr) &&
        (in_dim > 0) && (tmp_stride_per_slot > 0);

    // Always satisfy the ClampedReLU2 postcondition even when all slots are null / invalid scratch.
    if (!can_run_lora) {
        launch_clamped_relu2_strided(y, M, out_dim, y_stride, clamp_scale, stream, d_early_stop);
        return;
    }

    if (!lora_fused_clamped_relu2_enabled() ||
        !lora_fused_multislot_enabled() ||
        !lora_coalesced_mtiled_enabled()) {
        launch_nemochonk_runtime_lora_add_3slot(
            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, y,
            M, in_dim, out_dim, d_tmp, tmp_stride_per_slot,
            stream, y_stride, d_row_phase_flags, d_early_stop);
        launch_clamped_relu2_strided(y, M, out_dim, y_stride, clamp_scale, stream, d_early_stop);
        return;
    }

    dispatch_3slot_fused_lora<true>(
        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, y,
        M, in_dim, out_dim, clamp_scale, d_tmp, tmp_stride_per_slot,
        stream, y_stride, d_row_phase_flags, d_early_stop);
}

// ============================================================================
// W7-17: Opt-In K1s_int8 Device Staging & Stage-2 Dispatch
// Strictly inactive (0 allocations, 0 GPU calls, 0 behavior change) unless
// NEFON_LORA_INT8_DEVICE=1.
// ============================================================================
namespace {

void free_device_k1s_target(DeviceK1sInt8Target& t) noexcept {
    if (t.d_b_q8) {
        (void)cudaFree(t.d_b_q8);
        t.d_b_q8 = nullptr;
    }
    if (t.d_scale_b_f16) {
        (void)cudaFree(t.d_scale_b_f16);
        t.d_scale_b_f16 = nullptr;
    }
    if (t.d_b_lo_q8) {
        (void)cudaFree(t.d_b_lo_q8);
        t.d_b_lo_q8 = nullptr;
    }
    if (t.d_scale_b_lo_f16) {
        (void)cudaFree(t.d_scale_b_lo_f16);
        t.d_scale_b_lo_f16 = nullptr;
    }
    t.n_out = 0;
    t.has_dual_hi = false;
    t.b_int8_bytes = 0;
    t.vram_total_bytes = 0;
    t.bf16_baseline_bytes = 0;
}

} // namespace

RuntimeLoRAManager::RuntimeLoRAManager(RuntimeLoRAManager&& other) noexcept
    : k1s_targets_(std::move(other.k1s_targets_)),
      total_k1s_int8_bytes_(other.total_k1s_int8_bytes_),
      total_k1s_vram_bytes_(other.total_k1s_vram_bytes_),
      total_k1s_bf16_baseline_bytes_(other.total_k1s_bf16_baseline_bytes_)
{
    other.total_k1s_int8_bytes_ = 0;
    other.total_k1s_vram_bytes_ = 0;
    other.total_k1s_bf16_baseline_bytes_ = 0;
}

RuntimeLoRAManager& RuntimeLoRAManager::operator=(RuntimeLoRAManager&& other) noexcept {
    if (this != &other) {
        clear();
        k1s_targets_ = std::move(other.k1s_targets_);
        total_k1s_int8_bytes_ = other.total_k1s_int8_bytes_;
        total_k1s_vram_bytes_ = other.total_k1s_vram_bytes_;
        total_k1s_bf16_baseline_bytes_ = other.total_k1s_bf16_baseline_bytes_;
        other.total_k1s_int8_bytes_ = 0;
        other.total_k1s_vram_bytes_ = 0;
        other.total_k1s_bf16_baseline_bytes_ = 0;
    }
    return *this;
}

RuntimeLoRAManager::~RuntimeLoRAManager() {
    clear();
}

void RuntimeLoRAManager::clear() noexcept {
    for (DeviceK1sInt8Target& t : k1s_targets_) {
        free_device_k1s_target(t);
    }
    k1s_targets_.clear();
    total_k1s_int8_bytes_ = 0;
    total_k1s_vram_bytes_ = 0;
    total_k1s_bf16_baseline_bytes_ = 0;
}

bool RuntimeLoRAManager::prepare_k1s_int8_3slot_target(
    int slot_idx,
    const k1s_pack::K1sInt8Packed3SlotTarget& packed,
    int64_t override_bf16_baseline_rank,
    std::string* err)
{
    if (!lora_int8_device_enabled()) {
        return false;
    }
    if (slot_idx < 0) {
        if (err) *err = "prepare_k1s_int8_3slot_target: negative slot_idx";
        return false;
    }
    if (packed.empty()) {
        if (err) *err = "prepare_k1s_int8_3slot_target: packed target is empty";
        return false;
    }
    const size_t b_bytes = packed.b_q8.size();
    const size_t sc_bytes = packed.scale_b_f16.size() * sizeof(uint16_t);
    const size_t expected_b = static_cast<size_t>(packed.n_out) * static_cast<size_t>(k1s_pack::kTotalRank);
    const size_t expected_sc = static_cast<size_t>(packed.n_out) * static_cast<size_t>(k1s_pack::kNumGroups) * sizeof(uint16_t);
    if (b_bytes != expected_b || sc_bytes != expected_sc) {
        if (err) *err = "prepare_k1s_int8_3slot_target: invalid packed B/scale buffer size";
        return false;
    }
    const bool want_dual = packed.has_dual_hi;
    const size_t lo_bytes = want_dual ? packed.b_lo_q8.size() : 0u;
    const size_t lo_sc_bytes = want_dual ? (packed.scale_b_lo_f16.size() * sizeof(uint16_t)) : 0u;
    if (want_dual) {
        const size_t expected_lo = static_cast<size_t>(packed.n_out) * static_cast<size_t>(k1s_pack::kGroupSize);
        const size_t expected_lo_sc = static_cast<size_t>(packed.n_out) * sizeof(uint16_t);
        if (lo_bytes != expected_lo || lo_sc_bytes != expected_lo_sc) {
            if (err) *err = "prepare_k1s_int8_3slot_target: invalid packed Dual-INT8 buffer size";
            return false;
        }
    }

    DeviceK1sInt8Target dev;
    dev.n_out = packed.n_out;
    dev.has_dual_hi = want_dual;
    dev.b_int8_bytes = b_bytes + sc_bytes + lo_bytes + lo_sc_bytes;
    dev.vram_total_bytes = static_cast<size_t>(packed.vram_bytes());
    dev.bf16_baseline_bytes = static_cast<size_t>(packed.bf16_3slot_baseline_bytes(override_bf16_baseline_rank));

    auto fail_cuda = [&](const char* stage, cudaError_t st) -> bool {
        free_device_k1s_target(dev);
        if (err) {
            *err = std::string("prepare_k1s_int8_3slot_target: ") + stage +
                   " failed: " + cudaGetErrorString(st);
        }
        return false;
    };

    cudaError_t st = cudaMalloc(reinterpret_cast<void**>(&dev.d_b_q8), b_bytes);
    if (st != cudaSuccess) return fail_cuda("alloc d_b_q8", st);
    st = cudaMalloc(reinterpret_cast<void**>(&dev.d_scale_b_f16), sc_bytes);
    if (st != cudaSuccess) return fail_cuda("alloc d_scale_b_f16", st);

    st = cudaMemcpy(dev.d_b_q8, packed.b_q8.data(), b_bytes, cudaMemcpyHostToDevice);
    if (st != cudaSuccess) return fail_cuda("copy d_b_q8", st);
    st = cudaMemcpy(dev.d_scale_b_f16, packed.scale_b_f16.data(), sc_bytes, cudaMemcpyHostToDevice);
    if (st != cudaSuccess) return fail_cuda("copy d_scale_b_f16", st);

    if (want_dual) {
        st = cudaMalloc(reinterpret_cast<void**>(&dev.d_b_lo_q8), lo_bytes);
        if (st != cudaSuccess) return fail_cuda("alloc d_b_lo_q8", st);
        st = cudaMalloc(reinterpret_cast<void**>(&dev.d_scale_b_lo_f16), lo_sc_bytes);
        if (st != cudaSuccess) return fail_cuda("alloc d_scale_b_lo_f16", st);
        st = cudaMemcpy(dev.d_b_lo_q8, packed.b_lo_q8.data(), lo_bytes, cudaMemcpyHostToDevice);
        if (st != cudaSuccess) return fail_cuda("copy d_b_lo_q8", st);
        st = cudaMemcpy(dev.d_scale_b_lo_f16, packed.scale_b_lo_f16.data(), lo_sc_bytes, cudaMemcpyHostToDevice);
        if (st != cudaSuccess) return fail_cuda("copy d_scale_b_lo_f16", st);
    }

    const size_t idx = static_cast<size_t>(slot_idx);
    if (idx >= k1s_targets_.size()) {
        k1s_targets_.resize(idx + 1u);
    } else {
        DeviceK1sInt8Target& old = k1s_targets_[idx];
        total_k1s_int8_bytes_ -= old.b_int8_bytes;
        total_k1s_vram_bytes_ -= old.vram_total_bytes;
        total_k1s_bf16_baseline_bytes_ -= old.bf16_baseline_bytes;
        free_device_k1s_target(old);
    }

    total_k1s_int8_bytes_ += dev.b_int8_bytes;
    total_k1s_vram_bytes_ += dev.vram_total_bytes;
    total_k1s_bf16_baseline_bytes_ += dev.bf16_baseline_bytes;
    k1s_targets_[idx] = dev;
    return true;
}

bool RuntimeLoRAManager::prepare_k1s_int8_3slot_target_from_inputs(
    int slot_idx,
    int64_t n_out,
    const std::array<k1s_pack::K1sPackSlotInput, 3>& slots,
    int64_t override_bf16_baseline_rank,
    std::string* err)
{
    if (!lora_int8_device_enabled()) {
        return false;
    }
    k1s_pack::K1sInt8Packed3SlotTarget packed;
    if (!k1s_pack::K1sInt8Packed3SlotTarget::build(n_out, slots, packed, err)) {
        return false;
    }
    return prepare_k1s_int8_3slot_target(slot_idx, packed, override_bf16_baseline_rank, err);
}

void RuntimeLoRAManager::log_k1s_int8_staging_summary() const {
    if (!lora_int8_device_enabled() || total_k1s_int8_bytes_ == 0u) {
        return;
    }
    const double mib = static_cast<double>(k1s_pack::kMiB);
    const double packed_mib = static_cast<double>(total_k1s_vram_bytes_) / mib;
    const double bf16_mib = static_cast<double>(total_k1s_bf16_baseline_bytes_) / mib;
    const double saved_mib = (bf16_mib >= packed_mib) ? (bf16_mib - packed_mib) : 0.0;
    const double saved_pct = (bf16_mib > 0.0) ? (100.0 * saved_mib / bf16_mib) : 0.0;
    std::fprintf(
        stderr,
        "[runtime_lora] K1s_int8 device staging active: %.2f MiB vs BF16 %.2f MiB "
        "(saved %.2f MiB, %.1f%%, B-buffers=%.2f MiB)\n",
        packed_mib,
        bf16_mib,
        saved_mib,
        saved_pct,
        static_cast<double>(total_k1s_int8_bytes_) / mib);
}

namespace {

// W8-4 (FIX 2): Homogeneous Stage-2 slice plan for arbitrary M >= 1.
// Kernel WHT contract (MUST NEVER be mixed on the same d_acc_base_in buffer):
//   - M in [1, 7]  : pure k1s_int8_sudot4 slices (m_count in [1, 4]).
//                    d_acc_base_in MUST be pre-WHT (kernel applies WHT-128).
//                    Requires d_svh_f16 != nullptr and N_out % 128 == 0.
//                    Supports Dual-INT8 residual (use_dual_hi == 1).
//   - M >= 8       : pure k1s_int8_wmma_iu8 slices (m_count in [8, 16]).
//                    d_acc_base_in MUST be post-WHT (or pre-svh if d_svh_f16 != nullptr).
//                    Requires N_out % 16 == 0.
//                    Does NOT support Dual-INT8 (fail-closed if use_dual_hi == true).
struct K1sStage2Slice {
    bool use_wmma = false;
    uint32_t m_offset = 0u;
    uint32_t m_count = 0u;
};

bool plan_k1s_int8_stage2_slices(
    uint32_t M,
    bool use_dual_hi,
    uint32_t sudot4_max_m,
    uint32_t wmma_min_m,
    uint32_t wmma_max_m,
    std::vector<K1sStage2Slice>& out_slices)
{
    out_slices.clear();
    if (M == 0u || sudot4_max_m == 0u || wmma_min_m == 0u || wmma_max_m < wmma_min_m) {
        return false;
    }
    // Fail-closed: k1s_int8_wmma_iu8 has no Dual-INT8 residual inputs; never drop silently.
    if (use_dual_hi && M >= wmma_min_m) {
        return false;
    }
    if (M < wmma_min_m) {
        uint32_t m0 = 0u;
        while (m0 < M) {
            const uint32_t chunk = std::min(sudot4_max_m, M - m0);
            out_slices.push_back(K1sStage2Slice{false, m0, chunk});
            m0 += chunk;
        }
        return true;
    }
    // M >= wmma_min_m and !use_dual_hi: decompose into pure WMMA slices in [wmma_min_m, wmma_max_m]
    // so every row shares the exact same post-WHT d_acc_base_in convention.
    uint32_t q = M / wmma_max_m;
    const uint32_t r = M % wmma_max_m;
    uint32_t m0 = 0u;
    if (r == 0u) {
        for (uint32_t i = 0u; i < q; ++i) {
            out_slices.push_back(K1sStage2Slice{true, m0, wmma_max_m});
            m0 += wmma_max_m;
        }
        return true;
    }
    if (r >= wmma_min_m) {
        for (uint32_t i = 0u; i < q; ++i) {
            out_slices.push_back(K1sStage2Slice{true, m0, wmma_max_m});
            m0 += wmma_max_m;
        }
        out_slices.push_back(K1sStage2Slice{true, m0, r});
        return true;
    }
    // 1 <= r < wmma_min_m: borrow one wmma_max_m tile (guaranteed q >= 1 if M >= wmma_max_m,
    // else M in [wmma_min_m, wmma_max_m) was already covered by r >= wmma_min_m with q == 0).
    if (q == 0u || (wmma_max_m + r) < (2u * wmma_min_m)) {
        return false;
    }
    for (uint32_t i = 0u; i + 1u < q; ++i) {
        out_slices.push_back(K1sStage2Slice{true, m0, wmma_max_m});
        m0 += wmma_max_m;
    }
    const uint32_t first_tail = wmma_min_m;
    const uint32_t second_tail = (wmma_max_m + r) - first_tail;
    if (second_tail < wmma_min_m || second_tail > wmma_max_m) {
        return false;
    }
    out_slices.push_back(K1sStage2Slice{true, m0, first_tail});
    m0 += first_tail;
    out_slices.push_back(K1sStage2Slice{true, m0, second_tail});
    return true;
}

} // namespace

// W8-4 (FIX 2): Stage-2 dispatch with pre-validated homogeneous chunk decomposition.
// d_acc_base_in convention:
//   - M in [1, 7] : pre-WHT base accumulator (k1s_int8_sudot4 applies WHT-128; Dual-INT8 supported).
//   - M >= 8      : post-WHT base accumulator (or pre-svh when d_svh_f16 != nullptr;
//                   k1s_int8_wmma_iu8 does NOT apply WHT-128 and does NOT support Dual-INT8).
// Fail-closed (returns false without launching any kernel) if target.has_dual_hi && M >= 8,
// or if any slice fails parameter validation.
bool dispatch_k1s_int8_stage2(
    const DeviceK1sInt8Target& target,
    const float* d_acc_base_in,
    const uint16_t* d_svh_f16,
    const int32_t* d_s_q8,
    const float* d_s_scales,
    float* d_y_out,
    uint32_t M,
    float alpha_0,
    cudaStream_t stream)
{
    if (!target.valid() || !d_acc_base_in || !d_s_q8 || !d_s_scales || !d_y_out || M == 0u) {
        return false;
    }
    if (!is_valid_slot0_alpha(alpha_0)) {
        return false;
    }
#if NEFON_RUNTIME_LORA_CAN_CALL_V7_RDNA3
    if (target.n_out <= 0 || target.n_out > static_cast<int64_t>(UINT32_MAX)) {
        return false;
    }
    if (target.has_dual_hi && M >= v7_rdna3::kK1sWmmaMinM) {
        return false;
    }
    std::vector<K1sStage2Slice> slices;
    if (!plan_k1s_int8_stage2_slices(
            M, target.has_dual_hi,
            v7_rdna3::kK1sSudot4MaxM, v7_rdna3::kK1sWmmaMinM, v7_rdna3::kK1sWmmaMaxM,
            slices)) {
        return false;
    }
    const uint32_t n_out = static_cast<uint32_t>(target.n_out);

    // Pre-validate every slice BEFORE launching any kernel so mid-chunk errors leave zero partial output.
    std::vector<v7_rdna3::K1sSudot4Params> sudot4_jobs;
    std::vector<v7_rdna3::K1sWmmaIu8Params> wmma_jobs;
    if (!slices.empty() && slices[0].use_wmma) {
        wmma_jobs.reserve(slices.size());
        for (const auto& sl : slices) {
            v7_rdna3::K1sWmmaIu8Params p;
            p.acc_base_mat = d_acc_base_in + static_cast<size_t>(sl.m_offset) * n_out;
            p.svh_f16 = d_svh_f16;
            p.s_q8 = d_s_q8 + static_cast<size_t>(sl.m_offset) * v7_rdna3::kK1sPackedI32PerRow;
            p.s_scales = d_s_scales + static_cast<size_t>(sl.m_offset) * v7_rdna3::kK1sNumGroups;
            p.B_q8 = target.b_q8_as_i32();
            p.B_scales_f16 = target.d_scale_b_f16;
            p.y_out = d_y_out + static_cast<size_t>(sl.m_offset) * n_out;
            p.N_out = n_out;
            p.M = sl.m_count;
            p.alpha_0 = alpha_0;
            if (!v7_rdna3::validate_k1s_wmma_iu8_params(p)) {
                return false;
            }
            wmma_jobs.push_back(p);
        }
        for (const auto& p : wmma_jobs) {
            if (!v7_rdna3::launch_k1s_int8_wmma_iu8(p, stream)) {
                return false;
            }
        }
        return true;
    }

    sudot4_jobs.reserve(slices.size());
    for (const auto& sl : slices) {
        v7_rdna3::K1sSudot4Params p;
        p.acc_base_in = d_acc_base_in + static_cast<size_t>(sl.m_offset) * n_out;
        p.svh_f16 = d_svh_f16;
        p.s_q8 = d_s_q8 + static_cast<size_t>(sl.m_offset) * v7_rdna3::kK1sPackedI32PerRow;
        p.s_scales = d_s_scales + static_cast<size_t>(sl.m_offset) * v7_rdna3::kK1sNumGroups;
        p.B_q8 = target.b_q8_as_i32();
        p.B_scales_f16 = target.d_scale_b_f16;
        p.B_lo_q8 = target.has_dual_hi ? target.b_lo_q8_as_i32() : nullptr;
        p.B_lo_sc_f16 = target.has_dual_hi ? target.d_scale_b_lo_f16 : nullptr;
        p.y_out = d_y_out + static_cast<size_t>(sl.m_offset) * n_out;
        p.N_out = n_out;
        p.M = sl.m_count;
        p.alpha_0 = alpha_0;
        p.use_dual_hi = target.has_dual_hi ? 1u : 0u;
        if (!v7_rdna3::validate_k1s_sudot4_params(p)) {
            return false;
        }
        sudot4_jobs.push_back(p);
    }
    for (const auto& p : sudot4_jobs) {
        if (!v7_rdna3::launch_k1s_int8_sudot4(p, stream)) {
            return false;
        }
    }
    return true;
#else
    (void)stream;
    return false;
#endif
}

} // namespace nemochonk
} // namespace hf
