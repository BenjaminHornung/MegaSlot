#include "nemochonk_lora_qkv_2stage.cuh"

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

__device__ __forceinline__ float qkv2s_wave32_shfl_down(float v, int offset) {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_down(v, offset, kLoraQkv2StageWarpWidth);
#else
    return __shfl_down_sync(0xFFFFFFFFu, v, offset, kLoraQkv2StageWarpWidth);
#endif
}

__device__ __forceinline__ float qkv2s_bf16_bits_to_f32(uint16_t b) {
    union {
        uint32_t u;
        float f;
    } conv;
    conv.u = static_cast<uint32_t>(b) << 16;
    return conv.f;
}

__device__ __forceinline__ bool qkv2s_phase_row_active(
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

// ============================================================================
// Stage 1: Horizontal {wq, wk, wv} x Rank CTAs, Vertical 1/3-Slot Sequential
//
// Invariants (verified for gfx1100):
//   - grid.x = r_q + r_k + r_v (192 CTAs @ r=64 across 96 CUs = 2 CTAs/CU!).
//   - Each CTA computes ONE (target t in {0,1,2}, rank row r in [0, max_rank))
//     across all NumSlots slots sequentially (1 descriptor + acc[MaxM] live ->
//     0 VGPR/SGPR spills, 0 B scratch, 100% HIP-graph-safe Slot-2 indirection).
//   - vec4 (float4/uint2) coalesced loads when in_dim % 4 == 0 and aligned, with
//     exact scalar fallback otherwise.
//   - Strictly width-32 __shfl_down (ROCm #6384 safe).
//   - EXACTLY ONE CTA-uniform __syncthreads() (LLVM #207883 safe).
//   - Writes d_tmp[((t * NumSlots + s) * M + m) * max_rank + r] for ALL
//     s in [0, NumSlots) and m in [0, M) (0.0f when slot/row/rank inactive so
//     Stage 2 can never observe stale data from prior steps).
// ============================================================================
template <int NumSlots, int MaxM>
__device__ __forceinline__ void lora_qkv_2stage_stage1_cta_body(
    const RuntimeLoRASlotDesc* const (&tbl)[NumSlots],
    int t,
    int r,
    int slot_idx,
    int out_dim,
    const float* __restrict__ x,
    float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int max_rank,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    if (slot_idx < 0 || r < 0 || r >= max_rank || M <= 0 || in_dim <= 0 || out_dim <= 0) {
        return;
    }

    const int m_cnt = min(MaxM, M);
    const size_t in_dim_sz = static_cast<size_t>(in_dim);
    const size_t M_sz = static_cast<size_t>(M);
    const size_t max_rank_sz = static_cast<size_t>(max_rank);
    const size_t r_sz = static_cast<size_t>(r);
    const size_t t_base = static_cast<size_t>(t) * static_cast<size_t>(NumSlots);

    uint32_t active_mask[NumSlots];
    uint32_t union_mask = 0u;
    #pragma unroll
    for (int s = 0; s < NumSlots; ++s) {
        active_mask[s] = 0u;
        if (tbl[s] != nullptr) {
            const RuntimeLoRASlotDesc d = tbl[s][slot_idx];
            if (d.rank > r && d.rank <= max_rank &&
                d.scale != 0.0f && d.a != nullptr && d.b != nullptr &&
                (d.in_dim <= 0 || d.in_dim == in_dim) &&
                (d.out_dim <= 0 || d.out_dim == out_dim)) {
                uint32_t mk = 0u;
                #pragma unroll
                for (int ml = 0; ml < MaxM; ++ml) {
                    if (ml < m_cnt && qkv2s_phase_row_active(d.phase_gate, d_row_phase_flags, ml)) {
                        mk |= (1u << ml);
                    }
                }
                active_mask[s] = mk;
                union_mask |= mk;
            }
        }
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane_id = tid & (kLoraQkv2StageWarpWidth - 1);
    const int warp_id = tid >> 5;

    // CTA-uniform early exit when no slot/row is active at (t, r).
    // Zero out all [0..NumSlots)[0..m_cnt) entries so d_tmp never holds stale garbage.
    if (union_mask == 0u) {
        if (tid < m_cnt) {
            const size_t ml_sz = static_cast<size_t>(tid);
            #pragma unroll
            for (int s = 0; s < NumSlots; ++s) {
                const size_t dst = ((t_base + static_cast<size_t>(s)) * M_sz + ml_sz) * max_rank_sz + r_sz;
                d_tmp[dst] = 0.0f;
            }
        }
        return;
    }

    // 1 slot:  MaxM=1 ->  32 B, MaxM=8 -> 256 B, MaxM=11 ->   352 B
    // 3 slots: MaxM=1 ->  96 B, MaxM=8 -> 768 B, MaxM=11 -> 1,056 B
    __shared__ float sh_red[NumSlots][MaxM][kLoraQkv2Stage1NumWarps];

    const bool x_vec4_ok = ((in_dim & 3) == 0) &&
                           ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);

    #pragma unroll
    for (int s = 0; s < NumSlots; ++s) {
        const uint32_t mk = active_mask[s];
        if (mk == 0u) {
            continue;
        }
        const RuntimeLoRASlotDesc d = tbl[s][slot_idx];
        const bool vec4_ok = x_vec4_ok && ((reinterpret_cast<uintptr_t>(d.a) & 7u) == 0u);

        float acc[MaxM];
        #pragma unroll
        for (int ml = 0; ml < MaxM; ++ml) {
            acc[ml] = 0.0f;
        }

        if (vec4_ok) {
            const int n4 = in_dim >> 2;
            const size_t n4_sz = static_cast<size_t>(n4);
            const float4* x4 = reinterpret_cast<const float4*>(x);
            const uint2* ar = reinterpret_cast<const uint2*>(d.a + r_sz * in_dim_sz);
            for (int i4 = tid; i4 < n4; i4 += kLoraQkv2Stage1Threads) {
                const uint2 packed = ar[i4];
                const float a0 = qkv2s_bf16_bits_to_f32(static_cast<uint16_t>(packed.x & 0xFFFFu));
                const float a1 = qkv2s_bf16_bits_to_f32(static_cast<uint16_t>(packed.x >> 16));
                const float a2 = qkv2s_bf16_bits_to_f32(static_cast<uint16_t>(packed.y & 0xFFFFu));
                const float a3 = qkv2s_bf16_bits_to_f32(static_cast<uint16_t>(packed.y >> 16));
                #pragma unroll
                for (int ml = 0; ml < MaxM; ++ml) {
                    if ((mk & (1u << ml)) != 0u) {
                        const float4 xv = x4[static_cast<size_t>(ml) * n4_sz + static_cast<size_t>(i4)];
                        acc[ml] += a0 * xv.x;
                        acc[ml] += a1 * xv.y;
                        acc[ml] += a2 * xv.z;
                        acc[ml] += a3 * xv.w;
                    }
                }
            }
        } else {
            const __nv_bfloat16* ar = d.a + r_sz * in_dim_sz;
            for (int i = tid; i < in_dim; i += kLoraQkv2Stage1Threads) {
                const float av = __bfloat162float(ar[i]);
                #pragma unroll
                for (int ml = 0; ml < MaxM; ++ml) {
                    if ((mk & (1u << ml)) != 0u) {
                        acc[ml] += av * x[static_cast<size_t>(ml) * in_dim_sz + static_cast<size_t>(i)];
                    }
                }
            }
        }

        // Pure Wave32 warp-uniform reduction (width=32 strictly; ROCm #6384 safe).
        #pragma unroll
        for (int ml = 0; ml < MaxM; ++ml) {
            if ((mk & (1u << ml)) != 0u) {
                float v = acc[ml];
                #pragma unroll
                for (int off = kLoraQkv2StageWarpWidth >> 1; off > 0; off >>= 1) {
                    v += qkv2s_wave32_shfl_down(v, off);
                }
                if (lane_id == 0) {
                    sh_red[s][ml][warp_id] = v;
                }
            }
        }
    }

    // EXACTLY ONE CTA-uniform barrier in the entire kernel (LLVM #207883 safe).
    __syncthreads();

    // Warp 0 lanes 0..m_cnt-1 sum all 8 warp partials (compile-time constant `s`
    // avoids dynamic local-array indexing -> 0 scratch / 0 spills).
    if (warp_id == 0 && lane_id < m_cnt) {
        const int ml = lane_id;
        const size_t ml_sz = static_cast<size_t>(ml);
        const uint32_t bit = (1u << ml);
        #pragma unroll
        for (int s = 0; s < NumSlots; ++s) {
            const size_t dst = ((t_base + static_cast<size_t>(s)) * M_sz + ml_sz) * max_rank_sz + r_sz;
            if ((active_mask[s] & bit) != 0u) {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < kLoraQkv2Stage1NumWarps; ++w) {
                    sum += sh_red[s][ml][w];
                }
                d_tmp[dst] = tbl[s][slot_idx].scale * sum;
            } else {
                d_tmp[dst] = 0.0f;
            }
        }
    }
}

// ============================================================================
// Stage 2: Horizontal {wq, wk, wv} x Output Tiles (BT=64), Vertical 1/3-Slot
//
// Invariants (verified for gfx1100):
//   - grid.x = blocks_q + blocks_k + blocks_v with BT=64 (2 Wave32 warps = 1 exact
//     128 B cache line per r row of BF16 B_T[r, o]; 72 CTAs @ {4096,256,256},
//     128 CTAs @ {4096,2048,2048}).
//   - Reads wave-uniform L2/K$-resident d_tmp directly -> 0 B LDS, 0 barriers,
//     no hard rank ceiling (works for any rank fitting tmp_capacity_floats).
//   - Accumulates all active slots into the same FP32 acc[MaxM] registers and
//     performs EXACTLY ONE y[m * eff_stride + o] += acc[m] RMW per active (m, o).
//   - Leaves skipped targets, gated-off rows, and y_stride padding bit-exact untouched.
// ============================================================================
template <int NumSlots, int MaxM>
__device__ __forceinline__ void lora_qkv_2stage_stage2_cta_body(
    const RuntimeLoRASlotDesc* const (&tbl)[NumSlots],
    int t,
    int local_b,
    int slot_idx,
    float* __restrict__ y,
    int out_dim,
    int y_stride,
    const float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int max_rank,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    const int o = local_b * kLoraQkv2Stage2Threads + static_cast<int>(threadIdx.x);
    if (slot_idx < 0 || y == nullptr || out_dim <= 0 || in_dim <= 0 || M <= 0 ||
        max_rank <= 0 || o >= out_dim) {
        return;
    }

    const int m_cnt = min(MaxM, M);
    uint32_t active_mask[NumSlots];
    uint32_t union_mask = 0u;
    #pragma unroll
    for (int s = 0; s < NumSlots; ++s) {
        active_mask[s] = 0u;
        if (tbl[s] != nullptr) {
            const RuntimeLoRASlotDesc d = tbl[s][slot_idx];
            if (d.rank > 0 && d.rank <= max_rank &&
                d.scale != 0.0f && d.a != nullptr && d.b != nullptr &&
                (d.in_dim <= 0 || d.in_dim == in_dim) &&
                (d.out_dim <= 0 || d.out_dim == out_dim)) {
                uint32_t mk = 0u;
                #pragma unroll
                for (int ml = 0; ml < MaxM; ++ml) {
                    if (ml < m_cnt && qkv2s_phase_row_active(d.phase_gate, d_row_phase_flags, ml)) {
                        mk |= (1u << ml);
                    }
                }
                active_mask[s] = mk;
                union_mask |= mk;
            }
        }
    }
    if (union_mask == 0u) {
        return;
    }

    const size_t M_sz = static_cast<size_t>(M);
    const size_t max_rank_sz = static_cast<size_t>(max_rank);
    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const size_t t_base = static_cast<size_t>(t) * static_cast<size_t>(NumSlots);
    const size_t o_sz = static_cast<size_t>(o);

    float acc[MaxM];
    #pragma unroll
    for (int ml = 0; ml < MaxM; ++ml) {
        acc[ml] = 0.0f;
    }

    #pragma unroll
    for (int s = 0; s < NumSlots; ++s) {
        const uint32_t mk = active_mask[s];
        if (mk == 0u) {
            continue;
        }
        const RuntimeLoRASlotDesc d = tbl[s][slot_idx];
        const int rank = d.rank;
        const float* h_base = d_tmp + (t_base + static_cast<size_t>(s)) * M_sz * max_rank_sz;
        const __nv_bfloat16* b_col = d.b + o_sz;

        int r = 0;
        for (; r + 3 < rank; r += 4) {
            const size_t base_r = static_cast<size_t>(r) * out_dim_sz;
            const float b0 = __bfloat162float(b_col[base_r]);
            const float b1 = __bfloat162float(b_col[base_r + out_dim_sz]);
            const float b2 = __bfloat162float(b_col[base_r + 2u * out_dim_sz]);
            const float b3 = __bfloat162float(b_col[base_r + 3u * out_dim_sz]);
            const size_t r_sz = static_cast<size_t>(r);
            #pragma unroll
            for (int ml = 0; ml < MaxM; ++ml) {
                if ((mk & (1u << ml)) != 0u) {
                    const float* h_row = h_base + static_cast<size_t>(ml) * max_rank_sz + r_sz;
                    acc[ml] += b0 * h_row[0] +
                               b1 * h_row[1] +
                               b2 * h_row[2] +
                               b3 * h_row[3];
                }
            }
        }
        for (; r < rank; ++r) {
            const float bv = __bfloat162float(b_col[static_cast<size_t>(r) * out_dim_sz]);
            const size_t r_sz = static_cast<size_t>(r);
            #pragma unroll
            for (int ml = 0; ml < MaxM; ++ml) {
                if ((mk & (1u << ml)) != 0u) {
                    acc[ml] += bv * h_base[static_cast<size_t>(ml) * max_rank_sz + r_sz];
                }
            }
        }
    }

    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    const size_t eff_stride_sz = static_cast<size_t>(eff_stride);
    #pragma unroll
    for (int ml = 0; ml < MaxM; ++ml) {
        if ((union_mask & (1u << ml)) != 0u) {
            y[static_cast<size_t>(ml) * eff_stride_sz + o_sz] += acc[ml];
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel Entry Points (Stage 1: 1-slot / 3-slot; Stage 2: 1-slot / 3-slot)
// ----------------------------------------------------------------------------

template <int MaxM>
__global__ __launch_bounds__(kLoraQkv2Stage1Threads)
void runtime_lora_qkv_stage1_1slot_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slots,
    const RuntimeLoRASlotDesc* const* __restrict__ d_table_ptr,
    int slot_q, int out_q, int r_q,
    int slot_k, int out_k, int r_k,
    int slot_v, int out_v,
    const float* __restrict__ x,
    float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int max_rank,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int bx = static_cast<int>(blockIdx.x);
    int t = 2;
    int r = bx - (r_q + r_k);
    int slot_idx = slot_v;
    int out_dim = out_v;
    if (bx < r_q) {
        t = 0;
        r = bx;
        slot_idx = slot_q;
        out_dim = out_q;
    } else if (bx < r_q + r_k) {
        t = 1;
        r = bx - r_q;
        slot_idx = slot_k;
        out_dim = out_k;
    }

    const RuntimeLoRASlotDesc* tbl[1] = {
        (d_table_ptr != nullptr) ? *d_table_ptr : d_slots
    };
    lora_qkv_2stage_stage1_cta_body<1, MaxM>(
        tbl, t, r, slot_idx, out_dim, x, d_tmp, M, in_dim, max_rank, d_row_phase_flags);
}

template <int MaxM>
__global__ __launch_bounds__(kLoraQkv2Stage1Threads)
void runtime_lora_qkv_stage1_3slot_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int slot_q, int out_q, int r_q,
    int slot_k, int out_k, int r_k,
    int slot_v, int out_v,
    const float* __restrict__ x,
    float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int max_rank,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int bx = static_cast<int>(blockIdx.x);
    int t = 2;
    int r = bx - (r_q + r_k);
    int slot_idx = slot_v;
    int out_dim = out_v;
    if (bx < r_q) {
        t = 0;
        r = bx;
        slot_idx = slot_q;
        out_dim = out_q;
    } else if (bx < r_q + r_k) {
        t = 1;
        r = bx - r_q;
        slot_idx = slot_k;
        out_dim = out_k;
    }

    const RuntimeLoRASlotDesc* tbl[kLoraQkv2StageNumSlots] = {
        d_slot0_table,
        d_slot1_table,
        (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr
    };
    lora_qkv_2stage_stage1_cta_body<kLoraQkv2StageNumSlots, MaxM>(
        tbl, t, r, slot_idx, out_dim, x, d_tmp, M, in_dim, max_rank, d_row_phase_flags);
}

template <int MaxM>
__global__ __launch_bounds__(kLoraQkv2Stage2Threads)
void runtime_lora_qkv_stage2_1slot_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slots,
    const RuntimeLoRASlotDesc* const* __restrict__ d_table_ptr,
    int slot_q, float* __restrict__ y_q, int out_q, int stride_q, int blocks_q,
    int slot_k, float* __restrict__ y_k, int out_k, int stride_k, int blocks_k,
    int slot_v, float* __restrict__ y_v, int out_v, int stride_v,
    const float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int max_rank,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int bx = static_cast<int>(blockIdx.x);
    int t = 2;
    int local_b = bx - (blocks_q + blocks_k);
    int slot_idx = slot_v;
    float* y = y_v;
    int out_dim = out_v;
    int y_stride = stride_v;
    if (bx < blocks_q) {
        t = 0;
        local_b = bx;
        slot_idx = slot_q;
        y = y_q;
        out_dim = out_q;
        y_stride = stride_q;
    } else if (bx < blocks_q + blocks_k) {
        t = 1;
        local_b = bx - blocks_q;
        slot_idx = slot_k;
        y = y_k;
        out_dim = out_k;
        y_stride = stride_k;
    }

    const RuntimeLoRASlotDesc* tbl[1] = {
        (d_table_ptr != nullptr) ? *d_table_ptr : d_slots
    };
    lora_qkv_2stage_stage2_cta_body<1, MaxM>(
        tbl, t, local_b, slot_idx, y, out_dim, y_stride, d_tmp, M, in_dim, max_rank, d_row_phase_flags);
}

template <int MaxM>
__global__ __launch_bounds__(kLoraQkv2Stage2Threads)
void runtime_lora_qkv_stage2_3slot_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int slot_q, float* __restrict__ y_q, int out_q, int stride_q, int blocks_q,
    int slot_k, float* __restrict__ y_k, int out_k, int stride_k, int blocks_k,
    int slot_v, float* __restrict__ y_v, int out_v, int stride_v,
    const float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int max_rank,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int bx = static_cast<int>(blockIdx.x);
    int t = 2;
    int local_b = bx - (blocks_q + blocks_k);
    int slot_idx = slot_v;
    float* y = y_v;
    int out_dim = out_v;
    int y_stride = stride_v;
    if (bx < blocks_q) {
        t = 0;
        local_b = bx;
        slot_idx = slot_q;
        y = y_q;
        out_dim = out_q;
        y_stride = stride_q;
    } else if (bx < blocks_q + blocks_k) {
        t = 1;
        local_b = bx - blocks_q;
        slot_idx = slot_k;
        y = y_k;
        out_dim = out_k;
        y_stride = stride_k;
    }

    const RuntimeLoRASlotDesc* tbl[kLoraQkv2StageNumSlots] = {
        d_slot0_table,
        d_slot1_table,
        (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr
    };
    lora_qkv_2stage_stage2_cta_body<kLoraQkv2StageNumSlots, MaxM>(
        tbl, t, local_b, slot_idx, y, out_dim, y_stride, d_tmp, M, in_dim, max_rank, d_row_phase_flags);
}

template <int MaxM>
inline void launch_qkv_2stage_typed(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int num_ptrs,
    int slot_q, float* y_q, int out_q, int stride_q, int r_q, int blocks_q,
    int slot_k, float* y_k, int out_k, int stride_k, int r_k, int blocks_k,
    int slot_v, float* y_v, int out_v, int stride_v, int r_v, int blocks_v,
    const float* x,
    float* d_tmp,
    int M,
    int in_dim,
    int max_rank,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop)
{
    const int s1_blocks = r_q + r_k + r_v;
    const int s2_blocks = blocks_q + blocks_k + blocks_v;
    if (s1_blocks <= 0 || s2_blocks <= 0) {
        return;
    }
    const dim3 grid1(static_cast<unsigned int>(s1_blocks), 1u, 1u);
    const dim3 grid2(static_cast<unsigned int>(s2_blocks), 1u, 1u);

    if (num_ptrs == 1) {
        const RuntimeLoRASlotDesc* d_single_tbl =
            (d_slot0_table != nullptr) ? d_slot0_table : d_slot1_table;
        const RuntimeLoRASlotDesc* const* d_single_ptr =
            (d_single_tbl == nullptr) ? d_slot2_ptr : nullptr;

        runtime_lora_qkv_stage1_1slot_kernel<MaxM><<<grid1, kLoraQkv2Stage1Threads, 0, stream>>>(
            d_single_tbl, d_single_ptr,
            slot_q, out_q, r_q,
            slot_k, out_k, r_k,
            slot_v, out_v,
            x, d_tmp, M, in_dim, max_rank, d_row_phase_flags, d_early_stop);
        runtime_lora_qkv_stage2_1slot_kernel<MaxM><<<grid2, kLoraQkv2Stage2Threads, 0, stream>>>(
            d_single_tbl, d_single_ptr,
            slot_q, y_q, out_q, stride_q, blocks_q,
            slot_k, y_k, out_k, stride_k, blocks_k,
            slot_v, y_v, out_v, stride_v,
            d_tmp, M, in_dim, max_rank, d_row_phase_flags, d_early_stop);
        return;
    }

    runtime_lora_qkv_stage1_3slot_kernel<MaxM><<<grid1, kLoraQkv2Stage1Threads, 0, stream>>>(
        d_slot0_table, d_slot1_table, d_slot2_ptr,
        slot_q, out_q, r_q,
        slot_k, out_k, r_k,
        slot_v, out_v,
        x, d_tmp, M, in_dim, max_rank, d_row_phase_flags, d_early_stop);
    runtime_lora_qkv_stage2_3slot_kernel<MaxM><<<grid2, kLoraQkv2Stage2Threads, 0, stream>>>(
        d_slot0_table, d_slot1_table, d_slot2_ptr,
        slot_q, y_q, out_q, stride_q, blocks_q,
        slot_k, y_k, out_k, stride_k, blocks_k,
        slot_v, y_v, out_v, stride_v,
        d_tmp, M, in_dim, max_rank, d_row_phase_flags, d_early_stop);
}

} // namespace

void launch_nemochonk_lora_qkv_2stage_3slot(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int slot_q, float* y_q, int out_q, int stride_q,
    int slot_k, float* y_k, int out_k, int stride_k,
    int slot_v, float* y_v, int out_v, int stride_v,
    const float* x,
    int M,
    int in_dim,
    float* d_tmp,
    int tmp_stride_per_slot,
    size_t tmp_capacity_floats,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop)
{
    if (!x || !d_tmp || M <= 0 || in_dim <= 0 || tmp_stride_per_slot <= 0) {
        return;
    }
    const int num_ptrs =
        (d_slot0_table != nullptr ? 1 : 0) +
        (d_slot1_table != nullptr ? 1 : 0) +
        (d_slot2_ptr != nullptr ? 1 : 0);
    if (num_ptrs == 0) {
        return;
    }

    const bool q_active = (slot_q >= 0 && y_q != nullptr && out_q > 0);
    const bool k_active = (slot_k >= 0 && y_k != nullptr && out_k > 0);
    const bool v_active = (slot_v >= 0 && y_v != nullptr && out_v > 0);
    if (!q_active && !k_active && !v_active) {
        return;
    }

    const int num_slots = (num_ptrs == 1) ? 1 : kLoraQkv2StageNumSlots;
    if (!lora_qkv_2stage_can_use(
            M, tmp_stride_per_slot, num_slots, tmp_capacity_floats,
            lora_coalesced_mtiled_enabled(), lora_qkv_2stage_enabled())) {
        if (q_active) {
            launch_nemochonk_runtime_lora_add_3slot(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_q,
                x, y_q, M, in_dim, out_q, d_tmp, tmp_stride_per_slot,
                stream, stride_q, d_row_phase_flags, d_early_stop);
        }
        if (k_active) {
            launch_nemochonk_runtime_lora_add_3slot(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_k,
                x, y_k, M, in_dim, out_k, d_tmp, tmp_stride_per_slot,
                stream, stride_k, d_row_phase_flags, d_early_stop);
        }
        if (v_active) {
            launch_nemochonk_runtime_lora_add_3slot(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_v,
                x, y_v, M, in_dim, out_v, d_tmp, tmp_stride_per_slot,
                stream, stride_v, d_row_phase_flags, d_early_stop);
        }
        return;
    }

    const int r_q = q_active ? tmp_stride_per_slot : 0;
    const int r_k = k_active ? tmp_stride_per_slot : 0;
    const int r_v = v_active ? tmp_stride_per_slot : 0;
    const int blocks_q = q_active ? lora_qkv_2stage_stage2_blocks(out_q) : 0;
    const int blocks_k = k_active ? lora_qkv_2stage_stage2_blocks(out_k) : 0;
    const int blocks_v = v_active ? lora_qkv_2stage_stage2_blocks(out_v) : 0;

    if (M == 1) {
        launch_qkv_2stage_typed<1>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, num_ptrs,
            slot_q, y_q, out_q, stride_q, r_q, blocks_q,
            slot_k, y_k, out_k, stride_k, r_k, blocks_k,
            slot_v, y_v, out_v, stride_v, r_v, blocks_v,
            x, d_tmp, M, in_dim, tmp_stride_per_slot, stream, d_row_phase_flags, d_early_stop);
    } else if (M <= 8) {
        launch_qkv_2stage_typed<8>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, num_ptrs,
            slot_q, y_q, out_q, stride_q, r_q, blocks_q,
            slot_k, y_k, out_k, stride_k, r_k, blocks_k,
            slot_v, y_v, out_v, stride_v, r_v, blocks_v,
            x, d_tmp, M, in_dim, tmp_stride_per_slot, stream, d_row_phase_flags, d_early_stop);
    } else {
        launch_qkv_2stage_typed<kLoraQkv2StageMaxM>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, num_ptrs,
            slot_q, y_q, out_q, stride_q, r_q, blocks_q,
            slot_k, y_k, out_k, stride_k, r_k, blocks_k,
            slot_v, y_v, out_v, stride_v, r_v, blocks_v,
            x, d_tmp, M, in_dim, tmp_stride_per_slot, stream, d_row_phase_flags, d_early_stop);
    }
}

} // namespace nemochonk
} // namespace hf
