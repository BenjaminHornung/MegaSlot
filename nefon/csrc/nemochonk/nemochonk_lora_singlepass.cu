#include "nemochonk_lora_singlepass.cuh"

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

constexpr int kSpWarpWidth = 32; // STRICTLY 32 on HIP/RDNA3 (avoid ROCm #6384 width-64 bug)

__device__ __forceinline__ float sp_wave32_shfl_down(float v, int offset) {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_down(v, offset, kSpWarpWidth);
#else
    return __shfl_down_sync(0xFFFFFFFFu, v, offset, kSpWarpWidth);
#endif
}

__device__ __forceinline__ float sp_bf16_bits_to_f32(uint16_t b) {
    union {
        uint32_t u;
        float f;
    } conv;
    conv.u = static_cast<uint32_t>(b) << 16;
    return conv.f;
}

__device__ __forceinline__ bool sp_phase_row_active(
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

// Shared CTA body for both single-target and horizontal {wq, wk, wv} single-pass kernels.
//
// Invariants (all verified for gfx1100):
//   - No cooperative launch (ROCm #18829 safe), no inter-block sync, no spin barrier.
//   - Strictly width-32 __shfl_down inside warp-uniform rank loop (ROCm #6384 safe).
//   - Exactly ONE __syncthreads() in the entire kernel, reachable uniformly by all 256
//     threads (LLVM #207883 safe); all early returns before it are CTA-uniform.
//   - Stage 1: processes one slot descriptor at a time (0 SGPR spills, 1x acc_s1[MaxM]
//     reused across slots -> 16 waves/SIMD even at 3 slots x M=11!), 1 Wave32 warp per
//     rank row r = warp_id + 8*k writing directly to sh_h[s][ml][r] (zero sh_red LDS).
//   - Stage 2: Loops c = 0..cols_per_thread-1 outer to cap FP32 accumulators at MaxM
//     VGPRs (<= 11 instead of 44), loops s = 0..NumSlots-1 re-reading constant-cached
//     tbl[s][target_slot_idx] (zero descriptor SGPR lifetime across __syncthreads()),
//     unroll-4 r loop over B_T[r, o] coalesced across Wave32 (2 B stride = 64 B/wave),
//     and performs EXACTLY ONE y[m * eff_stride + o] += acc[ml] RMW per active (m, o).
template <int NumSlots, int MaxM>
__device__ __forceinline__ void lora_singlepass_cta_body(
    const RuntimeLoRASlotDesc* const (&tbl)[NumSlots],
    int target_slot_idx,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int in_dim,
    int out_dim,
    int y_stride,
    int base_o,
    int cols_per_thread,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    if (target_slot_idx < 0 || y == nullptr || out_dim <= 0 || in_dim <= 0 || M <= 0) {
        return;
    }

    const int m_cnt = min(MaxM, M);
    const size_t in_dim_sz = static_cast<size_t>(in_dim);
    const size_t out_dim_sz = static_cast<size_t>(out_dim);

    uint32_t active_mask[NumSlots];
    uint32_t union_mask = 0u;
    #pragma unroll
    for (int s = 0; s < NumSlots; ++s) {
        active_mask[s] = 0u;
        if (tbl[s] != nullptr) {
            const RuntimeLoRASlotDesc d = tbl[s][target_slot_idx];
            if (d.rank > 0 && d.rank <= kLoraSinglePassMaxRank &&
                d.scale != 0.0f && d.a != nullptr && d.b != nullptr &&
                (d.in_dim <= 0 || d.in_dim == in_dim) &&
                (d.out_dim <= 0 || d.out_dim == out_dim)) {
                uint32_t mk = 0u;
                #pragma unroll
                for (int ml = 0; ml < MaxM; ++ml) {
                    if (ml < m_cnt && sp_phase_row_active(d.phase_gate, d_row_phase_flags, ml)) {
                        mk |= (1u << ml);
                    }
                }
                active_mask[s] = mk;
                union_mask |= mk;
            }
        }
    }

    // CTA-uniform early exit before __syncthreads() when no slot/row is active.
    if (union_mask == 0u) {
        return;
    }

    // 1 slot:  MaxM=1 -> 256 B, MaxM=8 -> 2,048 B, MaxM=11 -> 2,816 B
    // 3 slots: MaxM=1 -> 768 B, MaxM=8 -> 6,144 B, MaxM=11 -> 8,448 B (<< 64 KiB LDS)
    __shared__ float sh_h[NumSlots][MaxM][kLoraSinglePassMaxRank];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane_id = tid & (kSpWarpWidth - 1);
    const int warp_id = tid >> 5;
    const bool x_vec4_ok = ((in_dim & 3) == 0) &&
                           ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);

    // ------------------------------------------------------------------------
    // Stage 1: Redundant per-CTA A*x in FP32 -> sh_h[s][ml][r] (L2/IC hit).
    // Slot-outer keeps only 1 descriptor + acc_s1[MaxM] live (0 SGPR spills!).
    // ------------------------------------------------------------------------
    #pragma unroll
    for (int s = 0; s < NumSlots; ++s) {
        const uint32_t mk = active_mask[s];
        if (mk == 0u) {
            continue;
        }
        const RuntimeLoRASlotDesc d = tbl[s][target_slot_idx];
        const bool vec4_ok = x_vec4_ok && ((reinterpret_cast<uintptr_t>(d.a) & 7u) == 0u);

        for (int r = warp_id; r < d.rank; r += kLoraSinglePassNumWarps) {
            float acc_s1[MaxM];
            #pragma unroll
            for (int ml = 0; ml < MaxM; ++ml) {
                acc_s1[ml] = 0.0f;
            }

            if (vec4_ok) {
                const int n4 = in_dim >> 2;
                const size_t n4_sz = static_cast<size_t>(n4);
                const float4* x4 = reinterpret_cast<const float4*>(x);
                const uint2* ar = reinterpret_cast<const uint2*>(
                    d.a + static_cast<size_t>(r) * in_dim_sz);
                for (int i4 = lane_id; i4 < n4; i4 += kSpWarpWidth) {
                    const uint2 packed = ar[i4];
                    const float a0 = sp_bf16_bits_to_f32(static_cast<uint16_t>(packed.x & 0xFFFFu));
                    const float a1 = sp_bf16_bits_to_f32(static_cast<uint16_t>(packed.x >> 16));
                    const float a2 = sp_bf16_bits_to_f32(static_cast<uint16_t>(packed.y & 0xFFFFu));
                    const float a3 = sp_bf16_bits_to_f32(static_cast<uint16_t>(packed.y >> 16));
                    #pragma unroll
                    for (int ml = 0; ml < MaxM; ++ml) {
                        if ((mk & (1u << ml)) != 0u) {
                            const float4 xv = x4[static_cast<size_t>(ml) * n4_sz + static_cast<size_t>(i4)];
                            acc_s1[ml] += a0 * xv.x;
                            acc_s1[ml] += a1 * xv.y;
                            acc_s1[ml] += a2 * xv.z;
                            acc_s1[ml] += a3 * xv.w;
                        }
                    }
                }
            } else {
                const __nv_bfloat16* ar = d.a + static_cast<size_t>(r) * in_dim_sz;
                for (int i = lane_id; i < in_dim; i += kSpWarpWidth) {
                    const float av = __bfloat162float(ar[i]);
                    #pragma unroll
                    for (int ml = 0; ml < MaxM; ++ml) {
                        if ((mk & (1u << ml)) != 0u) {
                            acc_s1[ml] += av * x[static_cast<size_t>(ml) * in_dim_sz + static_cast<size_t>(i)];
                        }
                    }
                }
            }

            // Pure Wave32 warp-uniform reduction (width=32 strictly; ROCm #6384 safe).
            const float sc = d.scale;
            #pragma unroll
            for (int ml = 0; ml < MaxM; ++ml) {
                if ((mk & (1u << ml)) != 0u) {
                    float v = acc_s1[ml];
                    #pragma unroll
                    for (int off = kSpWarpWidth >> 1; off > 0; off >>= 1) {
                        v += sp_wave32_shfl_down(v, off);
                    }
                    if (lane_id == 0) {
                        sh_h[s][ml][r] = sc * v;
                    }
                }
            }
        }
    }

    // EXACTLY ONE CTA-uniform barrier in the entire kernel (LLVM #207883 safe).
    __syncthreads();

    // ------------------------------------------------------------------------
    // Stage 2: Coalesced B_T[r, o] epilogue, 1x y[m, o] RMW across all slots
    // ------------------------------------------------------------------------
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    const size_t eff_stride_sz = static_cast<size_t>(eff_stride);

    for (int c = 0; c < cols_per_thread; ++c) {
        const int o = base_o + c * kLoraSinglePassThreads + tid;
        if (o >= out_dim) {
            break;
        }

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
            const RuntimeLoRASlotDesc d = tbl[s][target_slot_idx];
            const int rank = d.rank;
            const __nv_bfloat16* b_col = d.b + static_cast<size_t>(o);

            int r = 0;
            for (; r + 3 < rank; r += 4) {
                const size_t base_r = static_cast<size_t>(r) * out_dim_sz;
                const float b0 = __bfloat162float(b_col[base_r]);
                const float b1 = __bfloat162float(b_col[base_r + out_dim_sz]);
                const float b2 = __bfloat162float(b_col[base_r + 2u * out_dim_sz]);
                const float b3 = __bfloat162float(b_col[base_r + 3u * out_dim_sz]);
                #pragma unroll
                for (int ml = 0; ml < MaxM; ++ml) {
                    if ((mk & (1u << ml)) != 0u) {
                        acc[ml] += b0 * sh_h[s][ml][r] +
                                   b1 * sh_h[s][ml][r + 1] +
                                   b2 * sh_h[s][ml][r + 2] +
                                   b3 * sh_h[s][ml][r + 3];
                    }
                }
            }
            for (; r < rank; ++r) {
                const float bv = __bfloat162float(b_col[static_cast<size_t>(r) * out_dim_sz]);
                #pragma unroll
                for (int ml = 0; ml < MaxM; ++ml) {
                    if ((mk & (1u << ml)) != 0u) {
                        acc[ml] += bv * sh_h[s][ml][r];
                    }
                }
            }
        }

        #pragma unroll
        for (int ml = 0; ml < MaxM; ++ml) {
            if ((union_mask & (1u << ml)) != 0u) {
                y[static_cast<size_t>(ml) * eff_stride_sz + static_cast<size_t>(o)] += acc[ml];
            }
        }
    }
}

// Single-target single-slot fast path (direct table or indirect Slot-2 hot-pool pointer).
template <int MaxM, int ColsPerThread>
__global__ __launch_bounds__(kLoraSinglePassThreads)
void runtime_lora_singlepass_1slot_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slots,
    const RuntimeLoRASlotDesc* const* __restrict__ d_table_ptr,
    int slot_idx,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int in_dim,
    int out_dim,
    int y_stride,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const RuntimeLoRASlotDesc* tbl[1] = {
        (d_table_ptr != nullptr) ? *d_table_ptr : d_slots
    };
    const int base_o = static_cast<int>(blockIdx.x) * (ColsPerThread * kLoraSinglePassThreads);
    lora_singlepass_cta_body<1, MaxM>(
        tbl, slot_idx, x, y, M, in_dim, out_dim, y_stride, base_o, ColsPerThread, d_row_phase_flags);
}

// Single-target 3-slot fast path (Slot 0 direct + Slot 1 direct + Slot 2 indirect).
template <int MaxM, int ColsPerThread>
__global__ __launch_bounds__(kLoraSinglePassThreads)
void runtime_lora_singlepass_3slot_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int slot_idx,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int in_dim,
    int out_dim,
    int y_stride,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const RuntimeLoRASlotDesc* tbl[3] = {
        d_slot0_table,
        d_slot1_table,
        (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr
    };
    const int base_o = static_cast<int>(blockIdx.x) * (ColsPerThread * kLoraSinglePassThreads);
    lora_singlepass_cta_body<3, MaxM>(
        tbl, slot_idx, x, y, M, in_dim, out_dim, y_stride, base_o, ColsPerThread, d_row_phase_flags);
}

// Horizontal shared-x 3-target ({wq, wk, wv}) single-slot fast path.
// gridDim.x = blocks_q + blocks_k + blocks_v; each CTA handles one target t in {0,1,2}.
template <int MaxM>
__global__ __launch_bounds__(kLoraSinglePassThreads)
void runtime_lora_singlepass_qkv_1slot_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slots,
    const RuntimeLoRASlotDesc* const* __restrict__ d_table_ptr,
    int slot_q, float* __restrict__ y_q, int out_q, int stride_q, int blocks_q,
    int slot_k, float* __restrict__ y_k, int out_k, int stride_k, int blocks_k,
    int slot_v, float* __restrict__ y_v, int out_v, int stride_v,
    const float* __restrict__ x,
    int M,
    int in_dim,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int bx = static_cast<int>(blockIdx.x);
    int slot_idx = slot_v;
    float* y = y_v;
    int out_dim = out_v;
    int y_stride = stride_v;
    int local_b = bx - (blocks_q + blocks_k);
    if (bx < blocks_q) {
        slot_idx = slot_q;
        y = y_q;
        out_dim = out_q;
        y_stride = stride_q;
        local_b = bx;
    } else if (bx < blocks_q + blocks_k) {
        slot_idx = slot_k;
        y = y_k;
        out_dim = out_k;
        y_stride = stride_k;
        local_b = bx - blocks_q;
    }
    const int bt = (out_dim >= kLoraSinglePassBtLarge) ? kLoraSinglePassBtLarge : kLoraSinglePassBtSmall;
    const int cols = bt / kLoraSinglePassThreads;
    const int base_o = local_b * bt;

    const RuntimeLoRASlotDesc* tbl[1] = {
        (d_table_ptr != nullptr) ? *d_table_ptr : d_slots
    };
    lora_singlepass_cta_body<1, MaxM>(
        tbl, slot_idx, x, y, M, in_dim, out_dim, y_stride, base_o, cols, d_row_phase_flags);
}

// Horizontal shared-x 3-target ({wq, wk, wv}) 3-slot fast path.
// Replaces 6 nodes (1 slot) or 18 nodes (3 slots) with ONE HIP-graph-safe kernel node.
template <int MaxM>
__global__ __launch_bounds__(kLoraSinglePassThreads)
void runtime_lora_singlepass_qkv_3slot_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int slot_q, float* __restrict__ y_q, int out_q, int stride_q, int blocks_q,
    int slot_k, float* __restrict__ y_k, int out_k, int stride_k, int blocks_k,
    int slot_v, float* __restrict__ y_v, int out_v, int stride_v,
    const float* __restrict__ x,
    int M,
    int in_dim,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int bx = static_cast<int>(blockIdx.x);
    int slot_idx = slot_v;
    float* y = y_v;
    int out_dim = out_v;
    int y_stride = stride_v;
    int local_b = bx - (blocks_q + blocks_k);
    if (bx < blocks_q) {
        slot_idx = slot_q;
        y = y_q;
        out_dim = out_q;
        y_stride = stride_q;
        local_b = bx;
    } else if (bx < blocks_q + blocks_k) {
        slot_idx = slot_k;
        y = y_k;
        out_dim = out_k;
        y_stride = stride_k;
        local_b = bx - blocks_q;
    }
    const int bt = (out_dim >= kLoraSinglePassBtLarge) ? kLoraSinglePassBtLarge : kLoraSinglePassBtSmall;
    const int cols = bt / kLoraSinglePassThreads;
    const int base_o = local_b * bt;

    const RuntimeLoRASlotDesc* tbl[3] = {
        d_slot0_table,
        d_slot1_table,
        (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr
    };
    lora_singlepass_cta_body<3, MaxM>(
        tbl, slot_idx, x, y, M, in_dim, out_dim, y_stride, base_o, cols, d_row_phase_flags);
}

template <int MaxM>
inline void launch_single_target_typed(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int num_ptrs,
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    int y_stride,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop)
{
    const int blocks = lora_single_pass_grid_blocks(out_dim);
    if (blocks <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned int>(blocks), 1u, 1u);
    const bool large_bt = (out_dim >= kLoraSinglePassBtLarge);

    if (num_ptrs == 1) {
        const RuntimeLoRASlotDesc* d_single_tbl = (d_slot0_table != nullptr) ? d_slot0_table : d_slot1_table;
        const RuntimeLoRASlotDesc* const* d_single_ptr = (d_single_tbl == nullptr) ? d_slot2_ptr : nullptr;
        if (large_bt) {
            runtime_lora_singlepass_1slot_kernel<MaxM, 4><<<grid, kLoraSinglePassThreads, 0, stream>>>(
                d_single_tbl, d_single_ptr, slot_idx, x, y, M, in_dim, out_dim, y_stride, d_row_phase_flags, d_early_stop);
        } else {
            runtime_lora_singlepass_1slot_kernel<MaxM, 1><<<grid, kLoraSinglePassThreads, 0, stream>>>(
                d_single_tbl, d_single_ptr, slot_idx, x, y, M, in_dim, out_dim, y_stride, d_row_phase_flags, d_early_stop);
        }
        return;
    }

    if (large_bt) {
        runtime_lora_singlepass_3slot_kernel<MaxM, 4><<<grid, kLoraSinglePassThreads, 0, stream>>>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, y, M, in_dim, out_dim, y_stride, d_row_phase_flags, d_early_stop);
    } else {
        runtime_lora_singlepass_3slot_kernel<MaxM, 1><<<grid, kLoraSinglePassThreads, 0, stream>>>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, y, M, in_dim, out_dim, y_stride, d_row_phase_flags, d_early_stop);
    }
}

template <int MaxM>
inline void launch_qkv_typed(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int num_ptrs,
    int slot_q, float* y_q, int out_q, int stride_q, int blocks_q,
    int slot_k, float* y_k, int out_k, int stride_k, int blocks_k,
    int slot_v, float* y_v, int out_v, int stride_v, int blocks_v,
    const float* x,
    int M,
    int in_dim,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop)
{
    const int total_blocks = blocks_q + blocks_k + blocks_v;
    if (total_blocks <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned int>(total_blocks), 1u, 1u);

    if (num_ptrs == 1) {
        const RuntimeLoRASlotDesc* d_single_tbl = (d_slot0_table != nullptr) ? d_slot0_table : d_slot1_table;
        const RuntimeLoRASlotDesc* const* d_single_ptr = (d_single_tbl == nullptr) ? d_slot2_ptr : nullptr;
        runtime_lora_singlepass_qkv_1slot_kernel<MaxM><<<grid, kLoraSinglePassThreads, 0, stream>>>(
            d_single_tbl, d_single_ptr,
            slot_q, y_q, out_q, stride_q, blocks_q,
            slot_k, y_k, out_k, stride_k, blocks_k,
            slot_v, y_v, out_v, stride_v,
            x, M, in_dim, d_row_phase_flags, d_early_stop);
        return;
    }

    runtime_lora_singlepass_qkv_3slot_kernel<MaxM><<<grid, kLoraSinglePassThreads, 0, stream>>>(
        d_slot0_table, d_slot1_table, d_slot2_ptr,
        slot_q, y_q, out_q, stride_q, blocks_q,
        slot_k, y_k, out_k, stride_k, blocks_k,
        slot_v, y_v, out_v, stride_v,
        x, M, in_dim, d_row_phase_flags, d_early_stop);
}

} // namespace

void launch_nemochonk_lora_singlepass_add_3slot(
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
    if (slot_idx < 0 || !x || !y || M <= 0 || in_dim <= 0 || out_dim <= 0 || tmp_stride_per_slot <= 0) {
        return;
    }
    const int num_ptrs =
        (d_slot0_table != nullptr ? 1 : 0) +
        (d_slot1_table != nullptr ? 1 : 0) +
        (d_slot2_ptr != nullptr ? 1 : 0);
    if (num_ptrs == 0) {
        return;
    }

    if (!lora_single_pass_can_use(
            M, tmp_stride_per_slot, lora_coalesced_mtiled_enabled(), lora_single_pass_enabled())) {
        launch_nemochonk_runtime_lora_add_3slot(
            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx,
            x, y, M, in_dim, out_dim, d_tmp, tmp_stride_per_slot,
            stream, y_stride, d_row_phase_flags, d_early_stop);
        return;
    }

    if (M == 1) {
        launch_single_target_typed<1>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, num_ptrs, slot_idx,
            x, y, M, in_dim, out_dim, y_stride, stream, d_row_phase_flags, d_early_stop);
    } else if (M <= 8) {
        launch_single_target_typed<8>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, num_ptrs, slot_idx,
            x, y, M, in_dim, out_dim, y_stride, stream, d_row_phase_flags, d_early_stop);
    } else {
        launch_single_target_typed<kLoraSinglePassMaxM>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, num_ptrs, slot_idx,
            x, y, M, in_dim, out_dim, y_stride, stream, d_row_phase_flags, d_early_stop);
    }
}

void launch_nemochonk_lora_singlepass_qkv_3slot(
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
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop)
{
    if (!x || M <= 0 || in_dim <= 0 || tmp_stride_per_slot <= 0) {
        return;
    }
    const int num_ptrs =
        (d_slot0_table != nullptr ? 1 : 0) +
        (d_slot1_table != nullptr ? 1 : 0) +
        (d_slot2_ptr != nullptr ? 1 : 0);
    if (num_ptrs == 0) {
        return;
    }

    const int blocks_q = (slot_q >= 0 && y_q != nullptr && out_q > 0) ? lora_single_pass_grid_blocks(out_q) : 0;
    const int blocks_k = (slot_k >= 0 && y_k != nullptr && out_k > 0) ? lora_single_pass_grid_blocks(out_k) : 0;
    const int blocks_v = (slot_v >= 0 && y_v != nullptr && out_v > 0) ? lora_single_pass_grid_blocks(out_v) : 0;
    if (blocks_q + blocks_k + blocks_v == 0) {
        return;
    }

    if (!lora_single_pass_can_use(
            M, tmp_stride_per_slot, lora_coalesced_mtiled_enabled(), lora_single_pass_enabled())) {
        if (blocks_q > 0) {
            launch_nemochonk_runtime_lora_add_3slot(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_q,
                x, y_q, M, in_dim, out_q, d_tmp, tmp_stride_per_slot,
                stream, stride_q, d_row_phase_flags, d_early_stop);
        }
        if (blocks_k > 0) {
            launch_nemochonk_runtime_lora_add_3slot(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_k,
                x, y_k, M, in_dim, out_k, d_tmp, tmp_stride_per_slot,
                stream, stride_k, d_row_phase_flags, d_early_stop);
        }
        if (blocks_v > 0) {
            launch_nemochonk_runtime_lora_add_3slot(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_v,
                x, y_v, M, in_dim, out_v, d_tmp, tmp_stride_per_slot,
                stream, stride_v, d_row_phase_flags, d_early_stop);
        }
        return;
    }

    if (M == 1) {
        launch_qkv_typed<1>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, num_ptrs,
            slot_q, y_q, out_q, stride_q, blocks_q,
            slot_k, y_k, out_k, stride_k, blocks_k,
            slot_v, y_v, out_v, stride_v, blocks_v,
            x, M, in_dim, stream, d_row_phase_flags, d_early_stop);
    } else if (M <= 8) {
        launch_qkv_typed<8>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, num_ptrs,
            slot_q, y_q, out_q, stride_q, blocks_q,
            slot_k, y_k, out_k, stride_k, blocks_k,
            slot_v, y_v, out_v, stride_v, blocks_v,
            x, M, in_dim, stream, d_row_phase_flags, d_early_stop);
    } else {
        launch_qkv_typed<kLoraSinglePassMaxM>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, num_ptrs,
            slot_q, y_q, out_q, stride_q, blocks_q,
            slot_k, y_k, out_k, stride_k, blocks_k,
            slot_v, y_v, out_v, stride_v, blocks_v,
            x, M, in_dim, stream, d_row_phase_flags, d_early_stop);
    }
}

} // namespace nemochonk
} // namespace hf
