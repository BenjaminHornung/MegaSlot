#include "nemochonk_runtime_lora.cuh"
#include "lora_tail.hpp"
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

// Native-Linux pack / L: include/lora_rows.cuh reads the slot tables through its own copies of the two structs.
template <typename A, typename B>
constexpr bool same_slot_layout = sizeof(A) == sizeof(B) && offsetof(A, scale) == offsetof(B, scale) && offsetof(A, rank) == offsetof(B, rank) &&
                                  offsetof(A, in_dim) == offsetof(B, in_dim) && offsetof(A, out_dim) == offsetof(B, out_dim) && offsetof(A, phase_gate) == offsetof(B, phase_gate);
static_assert(same_slot_layout<RuntimeLoRASlotDesc, LoraSlotBf16> && offsetof(RuntimeLoRASlotDesc, b) == offsetof(LoraSlotBf16, b) &&
              offsetof(RuntimeLoRASlotDesc, user_scale) == offsetof(LoraSlotBf16, user_scale) &&
              sizeof(RuntimeLoRASlotDesc) == 40 && sizeof(LoraSlotBf16) == 40);
static_assert(sizeof(RuntimeLoRAInt8SlotDesc) == sizeof(LoraSlotInt8) && offsetof(RuntimeLoRAInt8SlotDesc, b_i8) == offsetof(LoraSlotInt8, b) &&
              offsetof(RuntimeLoRAInt8SlotDesc, a_sc) == offsetof(LoraSlotInt8, a_scale) && offsetof(RuntimeLoRAInt8SlotDesc, b_sc_eff) == offsetof(LoraSlotInt8, b_scale) &&
              offsetof(RuntimeLoRAInt8SlotDesc, rank) == offsetof(LoraSlotInt8, rank) && offsetof(RuntimeLoRAInt8SlotDesc, phase_gate) == offsetof(LoraSlotInt8, phase_gate) &&
              offsetof(RuntimeLoRAInt8SlotDesc, a_gsc) == offsetof(LoraSlotInt8, a_groups) && offsetof(RuntimeLoRAInt8SlotDesc, b_gsc) == offsetof(LoraSlotInt8, b_groups) &&
              offsetof(RuntimeLoRAInt8SlotDesc, a_group) == offsetof(LoraSlotInt8, a_group) && offsetof(RuntimeLoRAInt8SlotDesc, b_group) == offsetof(LoraSlotInt8, b_group));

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

// W15-6: Hardware FP16 WMMA prefill fast path for gfx11 (RDNA3/RDNA3.5 Wave32).
#if defined(__HIP_PLATFORM_AMD__) && \
    (defined(NEFON_HIP_WMMA_GFX11) || defined(__gfx1100__) || defined(__gfx1101__) || \
     defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
     defined(__gfx1151__) || defined(__gfx1152__))
#define NEFON_LORA_HAS_GFX11_WMMA 1
#else
#define NEFON_LORA_HAS_GFX11_WMMA 0
#endif

constexpr int kLoraWmmaMinM       = 16;
constexpr int kLoraWmmaS1Threads  = 128; // 4 Wave32 warps split BK=64 into 4x16 K-slices
constexpr int kLoraWmmaS1BM       = 16;
constexpr int kLoraWmmaS1BM32     = 32;
constexpr int kLoraWmmaS1BR       = 16;
constexpr int kLoraWmmaS1BK       = 64;
constexpr int kLoraWmmaS1StrideK  = 72;  // 144 B (16B-aligned, 0 bank conflicts on ds_read_b128)
constexpr int kLoraWmmaS1B32Thr   = 256; // 8 Wave32 warps = 2(M) x 4(K)
constexpr int kLoraWmmaS2Threads  = 256; // 8 Wave32 warps = 4(M) x 2(N)
constexpr int kLoraWmmaS2BM       = 64;
constexpr int kLoraWmmaS2BN       = 64;
constexpr int kLoraWmmaS2BK       = 32;  // W16-3: 2x fewer K-loop barriers + 1x uint4 B_T load/thread!
constexpr int kLoraWmmaS2StrideK  = 40;  // 80 B (16B-aligned, 0 bank conflicts on ds_read_b128)
constexpr int kLoraWmmaMaxTargets = 4;   // Q, K, V, wo_gate/idx_wk horizontal fusion

inline bool lora_prefill_wmma_enabled() noexcept {
#if NEFON_LORA_HAS_GFX11_WMMA
    static const bool cached = parse_lora_env_flag("NEFON_LORA_PREFILL_WMMA", true);
    return cached;
#else
    return false;
#endif
}

// Wave-76B: Opt-in Born-Rule L2 amplitude gating for multi-slot Runtime LoRA (default 0).
// When >= 2 slots are simultaneously active on a row, preserves L2 norm sum(scale_eff_i^2) = max_abs^2
// via p_i = |s_i| / sum(|s_j|), scale_eff_i = copysign(sqrt(p_i) * max_abs, s_i).
// Single active slot is 100% unchanged.
inline bool lora_born_rule_enabled() noexcept {
    static const bool cached = parse_lora_env_flag("NEFON_LORA_BORN_RULE", false);
    return cached;
}

// Wave-87 T2 (D3): Opt-in user_scale-normalized Born-Rule mass computation (default 0).
// Only active when NEFON_LORA_BORN_RULE=1. Eliminates rsLoRA base-scale starvation on mixed r=32/r=40 stacks.
inline bool lora_born_rule_user_scale_norm_enabled() noexcept {
    static const bool cached = parse_lora_env_flag("NEFON_LORA_BORN_USER_SCALE_NORM", false);
    return cached;
}

__host__ __device__ __forceinline__ float lora_born_rule_scale_3(
    int target_s,
    float s0,
    float s1,
    float s2) noexcept
{
    return lora_born_rule_scale_3_fn(target_s, s0, s1, s2);
}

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
template <int BlockThreads, int MTile, bool EnableVec4, bool BornRule = false, bool BornUserNorm = false, bool PerRow = false>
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
        d_slot2_ptr ? d_slot2_ptr[PerRow ? m0 : 0] : nullptr
    };

    const size_t in_dim_sz = static_cast<size_t>(in_dim);
    const int m_cnt = (MTile == 1) ? 1 : min(MTile, M - m0);
    const __nv_bfloat16* a_row[kNumLoraSlots] = {nullptr, nullptr, nullptr};
    float sc[kNumLoraSlots] = {0.0f, 0.0f, 0.0f};
    uint32_t active_mask[kNumLoraSlots] = {0u, 0u, 0u};
    float born_raw_sc[kNumLoraSlots] = {0.0f, 0.0f, 0.0f};
    float born_raw_u[kNumLoraSlots] = {0.0f, 0.0f, 0.0f};
    uint32_t born_target_mask[kNumLoraSlots] = {0u, 0u, 0u};
    uint32_t union_mask = 0u;

    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        if (tbl[s] != nullptr) {
            const RuntimeLoRASlotDesc desc = tbl[s][slot_idx];
            if (desc.rank > 0 && desc.scale != 0.0f && desc.a != nullptr && desc.b != nullptr &&
                (desc.in_dim <= 0 || desc.in_dim == in_dim)) {
                uint32_t mk = 0u;
                #pragma unroll
                for (int ml = 0; ml < MTile; ++ml) {
                    if (ml < m_cnt && lora_phase_row_active(desc.phase_gate, d_row_phase_flags, m0 + ml)) {
                        mk |= (1u << ml);
                    }
                }
                if constexpr (BornRule) {
                    if (mk != 0u) {
                        born_raw_sc[s] = desc.scale;
                        if constexpr (BornUserNorm) {
                            born_raw_u[s] = desc.user_scale;
                        }
                        born_target_mask[s] = mk;
                    }
                }
                if (desc.rank > r0 && mk != 0u) {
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
                    float sv = sc[s];
                    if constexpr (BornRule) {
                        const float b0 = ((born_target_mask[0] & (1u << ml)) != 0u) ? born_raw_sc[0] : 0.0f;
                        const float b1 = ((born_target_mask[1] & (1u << ml)) != 0u) ? born_raw_sc[1] : 0.0f;
                        const float b2 = ((born_target_mask[2] & (1u << ml)) != 0u) ? born_raw_sc[2] : 0.0f;
                        if constexpr (BornUserNorm) {
                            const float u0 = ((born_target_mask[0] & (1u << ml)) != 0u) ? born_raw_u[0] : 0.0f;
                            const float u1 = ((born_target_mask[1] & (1u << ml)) != 0u) ? born_raw_u[1] : 0.0f;
                            const float u2 = ((born_target_mask[2] & (1u << ml)) != 0u) ? born_raw_u[2] : 0.0f;
                            sv = lora_born_rule_scale_3_user_norm(s, b0, b1, b2, u0, u1, u2);
                        } else {
                            sv = lora_born_rule_scale_3(s, b0, b1, b2);
                        }
                    }
                    t_s[static_cast<size_t>(m0 + ml) * static_cast<size_t>(tmp_stride_per_slot) + static_cast<size_t>(r0)] =
                        sv * sum;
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
template <int BlockThreads, int MaxShRank, bool FuseClampedRelu2, bool PerRow = false>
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

    constexpr int Rows = PerRow ? 1 : kStage2MTile;
    const int m0 = static_cast<int>(blockIdx.y) * Rows;
    const int o = static_cast<int>(blockIdx.x) * BlockThreads + static_cast<int>(threadIdx.x);
    if (m0 >= M) {
        return;
    }

    const RuntimeLoRASlotDesc* tbl[kNumLoraSlots] = {
        d_slot0_table,
        d_slot1_table,
        d_slot2_ptr ? d_slot2_ptr[PerRow ? m0 : 0] : nullptr
    };

    const int m_cnt = min(Rows, M - m0);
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
                for (int ml = 0; ml < Rows; ++ml) {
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
        __shared__ float sh_h[Rows][MaxShRank];
        const int tid = static_cast<int>(threadIdx.x);
        const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);
        const size_t out_dim_sz = static_cast<size_t>(out_dim);

        float acc[Rows];
        #pragma unroll
        for (int ml = 0; ml < Rows; ++ml) {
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
            for (int ml = 0; ml < Rows; ++ml) {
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
                    for (int ml = 0; ml < Rows; ++ml) {
                        if ((active_mask[s] & (1u << ml)) != 0u) {
                            acc[ml] += b0 * sh_h[ml][r] + b1 * sh_h[ml][r + 1] +
                                       b2 * sh_h[ml][r + 2] + b3 * sh_h[ml][r + 3];
                        }
                    }
                }
                for (; r < rank; ++r) {
                    const float bv = __bfloat162float(b_col[static_cast<size_t>(r) * out_dim_sz]);
                    #pragma unroll
                    for (int ml = 0; ml < Rows; ++ml) {
                        if ((active_mask[s] & (1u << ml)) != 0u) {
                            acc[ml] += bv * sh_h[ml][r];
                        }
                    }
                }
                // Fallback loop if desc[s].rank ever exceeds MaxShRank (guarded cleanly).
                for (int r_fb = rank; r_fb < desc[s].rank; ++r_fb) {
                    const float bv = __bfloat162float(b_col[static_cast<size_t>(r_fb) * out_dim_sz]);
                    #pragma unroll
                    for (int ml = 0; ml < Rows; ++ml) {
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
            for (int ml = 0; ml < Rows; ++ml) {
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
            for (int ml = 0; ml < Rows; ++ml) {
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

#if NEFON_LORA_HAS_GFX11_WMMA
// ============================================================================
// W15-6: Hardware FP16 WMMA Prefill Path (gfx1100 Wave32, M >= 16)
//   - Stage 1: H[s, m, r] = scale_s * sum_k X[m, k] * A[s, r, k]
//              BM=16, R_TILE=16, BK=64, 4 warps (each warp owns a 16-col K-slice).
//              Loads X[16, 64] ONCE into double-buffered s_X[2][16][72] (4.5 KiB LDS)
//              and reuses it across all active slots (16x less X traffic vs R_TILE=1).
//              Direct __ldg + BF16->FP16 conversion of A into WMMA registers (0 s_A LDS).
//   - Stage 2: Y[m, o] += sum_s sum_r H[s, m, r] * B_T[s, r, o] (+ optional ClampedReLU2)
//              BM=64, BN=64, BK=16, 8 warps (4xM x 2xN), 12.5 KiB LDS -> 8 waves/SIMD.
//              Per-row exact power-of-2 scaling of H prevents FP16 overflow/underflow
//              across the full FP32 range while keeping 0 extra barrier cost.
//              Handles arbitrary rank, odd M/in_dim/out_dim, y_stride, mixed phase_gate,
//              3-slot fusion, and d_early_stop.
// ============================================================================
using lora_wmma_hv_t    = _Float16 __attribute__((ext_vector_type(16)));
using lora_wmma_fv8_t   = float    __attribute__((ext_vector_type(8)));
using lora_wmma_u32x8_t = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ lora_wmma_hv_t lora_ld_wmma_hv(const void* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
    const lora_wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(lora_wmma_hv_t, v);
}

__device__ __forceinline__ lora_wmma_fv8_t lora_wmma_f16_f32_16x16x16(
    lora_wmma_hv_t a, lora_wmma_hv_t b, lora_wmma_fv8_t c)
{
#if defined(__HIP_DEVICE_COMPILE__)
    lora_wmma_fv8_t res = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    asm volatile("" : "+v"(res));
    return res;
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ uint32_t lora_f32x2_to_f16x2_bits(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ uint32_t lora_bf16x2_to_f16x2_bits(uint32_t u) {
    const float f0 = __uint_as_float((u & 0xFFFFu) << 16);
    const float f1 = __uint_as_float(u & 0xFFFF0000u);
    return lora_f32x2_to_f16x2_bits(f0, f1);
}

__device__ __forceinline__ lora_wmma_hv_t lora_bf16x16_to_wmma_hv(uint4 u0, uint4 u1) {
    const lora_wmma_u32x8_t v = {
        lora_bf16x2_to_f16x2_bits(u0.x), lora_bf16x2_to_f16x2_bits(u0.y),
        lora_bf16x2_to_f16x2_bits(u0.z), lora_bf16x2_to_f16x2_bits(u0.w),
        lora_bf16x2_to_f16x2_bits(u1.x), lora_bf16x2_to_f16x2_bits(u1.y),
        lora_bf16x2_to_f16x2_bits(u1.z), lora_bf16x2_to_f16x2_bits(u1.w)
    };
    return __builtin_bit_cast(lora_wmma_hv_t, v);
}

__device__ __forceinline__ void lora_pow2_scale_pair(float row_max, float& inv_s, float& fwd_s) {
    if (!(row_max > 16384.0f || (row_max > 0.0f && row_max < 0.0625f)) || !isfinite(row_max)) {
        inv_s = 1.0f;
        fwd_s = 1.0f;
        return;
    }
    const int exp_unbiased = static_cast<int>((__float_as_uint(row_max) >> 23) & 0xFFu) - 127;
    const int sh = max(-120, min(120, exp_unbiased));
    inv_s = __uint_as_float(static_cast<uint32_t>(127 - sh) << 23);
    fwd_s = __uint_as_float(static_cast<uint32_t>(127 + sh) << 23);
}

struct LoraWmmaMultiTargetDesc {
    int slot_idx = -1;
    float* y = nullptr;
    int out_dim = 0;
    int y_stride = 0;
    int tile_n_end = 0;
};

struct LoraWmmaMultiTargetPack {
    LoraWmmaMultiTargetDesc t[kLoraWmmaMaxTargets];
    int count = 0;
    int total_n_tiles = 0;
};

__device__ __forceinline__ int lora_find_first_active_3(
    uint32_t m0, uint32_t m1, uint32_t m2)
{
    return (m0 != 0u) ? 0 : ((m1 != 0u) ? 1 : 2);
}

__device__ __forceinline__ int lora_find_last_active_3(
    uint32_t m0, uint32_t m1, uint32_t m2)
{
    return (m2 != 0u) ? 2 : ((m1 != 0u) ? 1 : 0);
}

__device__ __forceinline__ uint32_t lora_load_a_row_bf16x16_u4(
    const __nv_bfloat16* ap, int k_cur, int in_dim, bool a_u4_ok, uint4& u0, uint4& u1)
{
    if (ap == nullptr || k_cur >= in_dim) {
        u0 = make_uint4(0u, 0u, 0u, 0u);
        u1 = make_uint4(0u, 0u, 0u, 0u);
        return 0u;
    }
    if (a_u4_ok && (k_cur + 15 < in_dim)) {
        u0 = __ldg(reinterpret_cast<const uint4*>(ap + k_cur));
        u1 = __ldg(reinterpret_cast<const uint4*>(ap + k_cur) + 1);
        return 1u;
    }
    uint16_t raw[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        raw[j] = (k_cur + j < in_dim)
            ? __ldg(reinterpret_cast<const uint16_t*>(ap + k_cur) + j)
            : 0u;
    }
    u0 = make_uint4(
        static_cast<uint32_t>(raw[0])  | (static_cast<uint32_t>(raw[1])  << 16),
        static_cast<uint32_t>(raw[2])  | (static_cast<uint32_t>(raw[3])  << 16),
        static_cast<uint32_t>(raw[4])  | (static_cast<uint32_t>(raw[5])  << 16),
        static_cast<uint32_t>(raw[6])  | (static_cast<uint32_t>(raw[7])  << 16));
    u1 = make_uint4(
        static_cast<uint32_t>(raw[8])  | (static_cast<uint32_t>(raw[9])  << 16),
        static_cast<uint32_t>(raw[10]) | (static_cast<uint32_t>(raw[11]) << 16),
        static_cast<uint32_t>(raw[12]) | (static_cast<uint32_t>(raw[13]) << 16),
        static_cast<uint32_t>(raw[14]) | (static_cast<uint32_t>(raw[15]) << 16));
    return 1u;
}

template <bool SingleSlot, bool BornRule = false, bool BornUserNorm = false>
__global__ __launch_bounds__(kLoraWmmaS1Threads, 6)
void runtime_lora_wmma_stage1_kernel(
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

    const int bm = static_cast<int>(blockIdx.x) * kLoraWmmaS1BM;
    const int r0 = static_cast<int>(blockIdx.y) * kLoraWmmaS1BR;
    if (bm >= M || r0 >= tmp_stride_per_slot) {
        return;
    }

    constexpr int kSlots = SingleSlot ? 1 : kNumLoraSlots;
    const RuntimeLoRASlotDesc* tbl[kSlots];
    if constexpr (SingleSlot) {
        tbl[0] = (d_slot2_ptr != nullptr) ? *d_slot2_ptr : d_slot0_table;
    } else {
        tbl[0] = d_slot0_table;
        tbl[1] = d_slot1_table;
        tbl[2] = (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr;
    }

    const int tid     = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;                      // 0..3 (owns K-slice warp_id*16)
    const int lane_id = tid & 31;                      // 0..31
    const int l16     = lane_id & 15;
    const int hi      = lane_id >> 4;
    const int gr_lane = r0 + l16;
    const int m_cnt   = min(kLoraWmmaS1BM, M - bm);
    const size_t in_dim_sz = static_cast<size_t>(in_dim);
    const bool in_dim_a8 = ((in_dim & 7) == 0);

    const __nv_bfloat16* a_row[kSlots];
    float sc[kSlots];
    float born_raw_sc[kSlots];
    float born_raw_u[kSlots];
    int rank_s[kSlots];
    uint32_t active_mask[kSlots];
    uint32_t born_target_mask[kSlots];
    bool a_u4_ok[kSlots];
    uint32_t union_mask = 0u;

    #pragma unroll
    for (int s = 0; s < kSlots; ++s) {
        a_row[s] = nullptr;
        sc[s] = 0.0f;
        born_raw_sc[s] = 0.0f;
        born_raw_u[s] = 0.0f;
        rank_s[s] = 0;
        active_mask[s] = 0u;
        born_target_mask[s] = 0u;
        a_u4_ok[s] = false;
        if (tbl[s] != nullptr) {
            const RuntimeLoRASlotDesc d = tbl[s][slot_idx];
            if (d.rank > 0 && d.scale != 0.0f && d.a != nullptr && d.b != nullptr &&
                (d.in_dim <= 0 || d.in_dim == in_dim)) {
                uint32_t mk = 0u;
                if (d.phase_gate == 0u || d_row_phase_flags == nullptr) {
                    mk = (m_cnt == kLoraWmmaS1BM) ? 0xFFFFu : ((1u << m_cnt) - 1u);
                } else {
                    #pragma unroll
                    for (int ml = 0; ml < kLoraWmmaS1BM; ++ml) {
                        if (ml < m_cnt && lora_phase_row_active(d.phase_gate, d_row_phase_flags, bm + ml)) {
                            mk |= (1u << ml);
                        }
                    }
                }
                if constexpr (BornRule && !SingleSlot) {
                    if (mk != 0u) {
                        born_raw_sc[s] = d.scale;
                        if constexpr (BornUserNorm) {
                            born_raw_u[s] = d.user_scale;
                        }
                        born_target_mask[s] = mk;
                    }
                }
                if (d.rank > r0 && mk != 0u) {
                    if (gr_lane < d.rank) {
                        a_row[s] = d.a + static_cast<size_t>(gr_lane) * in_dim_sz;
                        a_u4_ok[s] = in_dim_a8 && ((reinterpret_cast<uintptr_t>(d.a) & 15u) == 0u);
                    }
                    sc[s] = d.scale;
                    rank_s[s] = d.rank;
                    active_mask[s] = mk;
                    union_mask |= mk;
                }
            }
        }
    }
    if (union_mask == 0u) {
        return;
    }

    const int r_ld0   = tid >> 4;                      // 0..7
    const int r_ld1   = r_ld0 + 8;                     // 8..15
    const int c_ld    = (tid & 15) << 2;               // 0, 4, ..., 60
    const bool rx0_ok = ((union_mask & (1u << r_ld0)) != 0u);
    const bool rx1_ok = ((union_mask & (1u << r_ld1)) != 0u);
    const bool x_vec4_ok = ((in_dim & 3) == 0) &&
                           ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const float* x_ptr0 = rx0_ok ? (x + static_cast<size_t>(bm + r_ld0) * in_dim_sz) : x;
    const float* x_ptr1 = rx1_ok ? (x + static_cast<size_t>(bm + r_ld1) * in_dim_sz) : x;

    union alignas(16) SharedMem {
        half s_X[2][kLoraWmmaS1BM][kLoraWmmaS1StrideK];    // 4,608 B
        float s_red[4][kLoraWmmaS1BM][kLoraWmmaS1BR];     // 4,096 B
    };
    __shared__ SharedMem smem;

    lora_wmma_fv8_t wacc[kSlots];
    #pragma unroll
    for (int s = 0; s < kSlots; ++s) {
        wacc[s] = lora_wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    auto load_x_to_regs = [&](int kb, uint2& out0, uint2& out1) {
        const int col = kb + c_ld;
        if (x_vec4_ok && (col + 3 < in_dim)) {
            if (rx0_ok) {
                const float4 f0 = __ldg(reinterpret_cast<const float4*>(x_ptr0 + col));
                out0 = make_uint2(lora_f32x2_to_f16x2_bits(f0.x, f0.y),
                                  lora_f32x2_to_f16x2_bits(f0.z, f0.w));
            } else {
                out0 = make_uint2(0u, 0u);
            }
            if (rx1_ok) {
                const float4 f1 = __ldg(reinterpret_cast<const float4*>(x_ptr1 + col));
                out1 = make_uint2(lora_f32x2_to_f16x2_bits(f1.x, f1.y),
                                  lora_f32x2_to_f16x2_bits(f1.z, f1.w));
            } else {
                out1 = make_uint2(0u, 0u);
            }
        } else {
            float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int cc = col + j;
                if (cc < in_dim) {
                    if (rx0_ok) v0[j] = __ldg(x_ptr0 + cc);
                    if (rx1_ok) v1[j] = __ldg(x_ptr1 + cc);
                }
            }
            out0 = make_uint2(lora_f32x2_to_f16x2_bits(v0[0], v0[1]),
                              lora_f32x2_to_f16x2_bits(v0[2], v0[3]));
            out1 = make_uint2(lora_f32x2_to_f16x2_bits(v1[0], v1[1]),
                              lora_f32x2_to_f16x2_bits(v1[2], v1[3]));
        }
    };

    const int x_k_off = warp_id << 4;
    const int first_s = SingleSlot ? 0 : lora_find_first_active_3(active_mask[0], active_mask[1], active_mask[2]);
    const int last_s  = SingleSlot ? 0 : lora_find_last_active_3(active_mask[0], active_mask[1], active_mask[2]);

    // Prologue: load kb = 0 into s_X[0] and prefetch first active slot A into a single ping-pong pair.
    uint2 x_reg0, x_reg1;
    load_x_to_regs(0, x_reg0, x_reg1);
    *reinterpret_cast<uint2*>(&smem.s_X[0][r_ld0][c_ld]) = x_reg0;
    *reinterpret_cast<uint2*>(&smem.s_X[0][r_ld1][c_ld]) = x_reg1;

    // W16-3: Single ping-pong pair (16 VGPR instead of 24 VGPR a_u0[3]+a_u1[3]) cuts
    // Stage-1<3-slot> from 141 -> <= 120 VGPR (+50% occupancy: 10 -> 12 waves/SIMD!).
    uint4 a_cur0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a_cur1 = make_uint4(0u, 0u, 0u, 0u);
    (void)lora_load_a_row_bf16x16_u4(a_row[first_s], x_k_off, in_dim, a_u4_ok[first_s], a_cur0, a_cur1);
    __syncthreads();

    int buf = 0;
    for (int kb = 0; kb < in_dim; kb += kLoraWmmaS1BK) {
        const int cur = buf;
        const int nxt = buf ^ 1;
        buf = nxt;
        const int kb_n = kb + kLoraWmmaS1BK;
        const bool has_next = (kb_n < in_dim);

        if (has_next) {
            load_x_to_regs(kb_n, x_reg0, x_reg1);
        }
        const lora_wmma_hv_t fx = lora_ld_wmma_hv(&smem.s_X[cur][l16][x_k_off]);

        if constexpr (SingleSlot) {
            const lora_wmma_hv_t fa = lora_bf16x16_to_wmma_hv(a_cur0, a_cur1);
            if (has_next) {
                (void)lora_load_a_row_bf16x16_u4(a_row[0], kb_n + x_k_off, in_dim, a_u4_ok[0], a_cur0, a_cur1);
            }
            wacc[0] = lora_wmma_f16_f32_16x16x16(fx, fa, wacc[0]);
        } else {
            uint4 a_nxt0, a_nxt1;
            #pragma unroll
            for (int s = 0; s < kSlots; ++s) {
                if (active_mask[s] != 0u) {
                    const lora_wmma_hv_t fa = lora_bf16x16_to_wmma_hv(a_cur0, a_cur1);
                    if (s < last_s) {
                        const int ns = (s == 0 && active_mask[1] != 0u) ? 1 : 2;
                        (void)lora_load_a_row_bf16x16_u4(a_row[ns], kb + x_k_off, in_dim, a_u4_ok[ns], a_nxt0, a_nxt1);
                    } else if (has_next) {
                        (void)lora_load_a_row_bf16x16_u4(a_row[first_s], kb_n + x_k_off, in_dim, a_u4_ok[first_s], a_nxt0, a_nxt1);
                    }
                    wacc[s] = lora_wmma_f16_f32_16x16x16(fx, fa, wacc[s]);
                    a_cur0 = a_nxt0;
                    a_cur1 = a_nxt1;
                }
            }
        }

        if (has_next) {
            *reinterpret_cast<uint2*>(&smem.s_X[nxt][r_ld0][c_ld]) = x_reg0;
            *reinterpret_cast<uint2*>(&smem.s_X[nxt][r_ld1][c_ld]) = x_reg1;
        }
        __syncthreads();
    }

    // Epilogue: reduce 4 K-slice warps via smem.s_red[4][16][16], write scaled H[s, m, r].
    const size_t plane = SingleSlot ? 0u : (static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot));
    const int e_ml0 = tid >> 4;        // 0..7
    const int e_rl  = tid & 15;        // 0..15
    const int e_ml1 = e_ml0 + 8;       // 8..15

    #pragma unroll
    for (int s = 0; s < kSlots; ++s) {
        if (active_mask[s] == 0u) {
            continue;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem.s_red[warp_id][2 * i + hi][l16] = wacc[s][i];
        }
        __syncthreads();

        const int g_r = r0 + e_rl;
        if (g_r < rank_s[s]) {
            float* t_s = d_tmp + static_cast<size_t>(s) * plane;
            const float sv_base = sc[s];
            if ((active_mask[s] & (1u << e_ml0)) != 0u) {
                float sv0 = sv_base;
                if constexpr (BornRule && !SingleSlot) {
                    const float b0 = ((born_target_mask[0] & (1u << e_ml0)) != 0u) ? born_raw_sc[0] : 0.0f;
                    const float b1 = ((born_target_mask[1] & (1u << e_ml0)) != 0u) ? born_raw_sc[1] : 0.0f;
                    const float b2 = ((born_target_mask[2] & (1u << e_ml0)) != 0u) ? born_raw_sc[2] : 0.0f;
                    if constexpr (BornUserNorm) {
                        const float u0 = ((born_target_mask[0] & (1u << e_ml0)) != 0u) ? born_raw_u[0] : 0.0f;
                        const float u1 = ((born_target_mask[1] & (1u << e_ml0)) != 0u) ? born_raw_u[1] : 0.0f;
                        const float u2 = ((born_target_mask[2] & (1u << e_ml0)) != 0u) ? born_raw_u[2] : 0.0f;
                        sv0 = lora_born_rule_scale_3_user_norm(s, b0, b1, b2, u0, u1, u2);
                    } else {
                        sv0 = lora_born_rule_scale_3(s, b0, b1, b2);
                    }
                }
                const float sum0 = smem.s_red[0][e_ml0][e_rl] + smem.s_red[1][e_ml0][e_rl] +
                                   smem.s_red[2][e_ml0][e_rl] + smem.s_red[3][e_ml0][e_rl];
                t_s[static_cast<size_t>(bm + e_ml0) * static_cast<size_t>(tmp_stride_per_slot) + static_cast<size_t>(g_r)] =
                    sv0 * sum0;
            }
            if ((active_mask[s] & (1u << e_ml1)) != 0u) {
                float sv1 = sv_base;
                if constexpr (BornRule && !SingleSlot) {
                    const float b0 = ((born_target_mask[0] & (1u << e_ml1)) != 0u) ? born_raw_sc[0] : 0.0f;
                    const float b1 = ((born_target_mask[1] & (1u << e_ml1)) != 0u) ? born_raw_sc[1] : 0.0f;
                    const float b2 = ((born_target_mask[2] & (1u << e_ml1)) != 0u) ? born_raw_sc[2] : 0.0f;
                    if constexpr (BornUserNorm) {
                        const float u0 = ((born_target_mask[0] & (1u << e_ml1)) != 0u) ? born_raw_u[0] : 0.0f;
                        const float u1 = ((born_target_mask[1] & (1u << e_ml1)) != 0u) ? born_raw_u[1] : 0.0f;
                        const float u2 = ((born_target_mask[2] & (1u << e_ml1)) != 0u) ? born_raw_u[2] : 0.0f;
                        sv1 = lora_born_rule_scale_3_user_norm(s, b0, b1, b2, u0, u1, u2);
                    } else {
                        sv1 = lora_born_rule_scale_3(s, b0, b1, b2);
                    }
                }
                const float sum1 = smem.s_red[0][e_ml1][e_rl] + smem.s_red[1][e_ml1][e_rl] +
                                   smem.s_red[2][e_ml1][e_rl] + smem.s_red[3][e_ml1][e_rl];
                t_s[static_cast<size_t>(bm + e_ml1) * static_cast<size_t>(tmp_stride_per_slot) + static_cast<size_t>(g_r)] =
                    sv1 * sum1;
            }
        }
        if constexpr (!SingleSlot) {
            if (s < last_s) {
                __syncthreads();
            }
        }
    }
}

// W16-3: BM=32, BR=16, BK=64 Stage-1 kernel (256 threads = 2(M) x 4(K) Wave32 warps).
// - Each thread loads 1x float4 of X per BK=64 step (2x less X load/convert work per thread vs BM=16).
// - Both M-half warps (wm=0, wm=1) share the exact same A[s, r0..r0+15, k..k+15] cache lines
//   in CU L0/L1 (2x fewer L2/HBM reads of A).
// - Supports MultiTarget=true (grid.z = target index 0..3) for horizontal {Q, K, V, wo_gate/idx_wk}
//   fusion in ONE launch (4x fewer Stage-1 launches!).
template <bool SingleSlot, bool MultiTarget, bool BornRule = false, bool BornUserNorm = false>
__global__ __launch_bounds__(kLoraWmmaS1B32Thr, 3)
void runtime_lora_wmma_stage1_bm32_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int single_slot_idx,
    LoraWmmaMultiTargetPack multi_targets,
    const float* __restrict__ x,
    float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int tmp_stride_per_slot,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);

    const int bm = static_cast<int>(blockIdx.x) * kLoraWmmaS1BM32;
    const int r0 = static_cast<int>(blockIdx.y) * kLoraWmmaS1BR;
    if (bm >= M || r0 >= tmp_stride_per_slot) {
        return;
    }

    int slot_idx = single_slot_idx;
    size_t tgt_plane_off = 0u;
    if constexpr (MultiTarget) {
        const int ti = static_cast<int>(blockIdx.z);
        if (ti >= multi_targets.count) {
            return;
        }
        slot_idx = multi_targets.t[ti].slot_idx;
        if (slot_idx < 0) {
            return;
        }
        tgt_plane_off = static_cast<size_t>(ti) * static_cast<size_t>(kNumLoraSlots) *
                        static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);
    }

    constexpr int kSlots = SingleSlot ? 1 : kNumLoraSlots;
    const RuntimeLoRASlotDesc* tbl[kSlots];
    if constexpr (SingleSlot) {
        tbl[0] = (d_slot2_ptr != nullptr) ? *d_slot2_ptr : d_slot0_table;
    } else {
        tbl[0] = d_slot0_table;
        tbl[1] = d_slot1_table;
        tbl[2] = (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr;
    }

    const int tid     = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                      // 0..7
    const int lane_id = tid & 31;                      // 0..31
    const int wm      = warp_id >> 2;                  // 0..1 (owns 16 M rows)
    const int wk      = warp_id & 3;                   // 0..3 (owns 16 K cols)
    const int l16     = lane_id & 15;
    const int hi      = lane_id >> 4;
    const int gr_lane = r0 + l16;
    const int m_cnt   = min(kLoraWmmaS1BM32, M - bm);
    const size_t in_dim_sz = static_cast<size_t>(in_dim);
    const bool in_dim_a8 = ((in_dim & 7) == 0);

    const __nv_bfloat16* a_row[kSlots];
    float sc[kSlots];
    float born_raw_sc[kSlots];
    float born_raw_u[kSlots];
    int rank_s[kSlots];
    uint32_t active_mask[kSlots];
    uint32_t born_target_mask[kSlots];
    bool a_u4_ok[kSlots];
    uint32_t union_mask = 0u;

    #pragma unroll
    for (int s = 0; s < kSlots; ++s) {
        a_row[s] = nullptr;
        sc[s] = 0.0f;
        born_raw_sc[s] = 0.0f;
        born_raw_u[s] = 0.0f;
        rank_s[s] = 0;
        active_mask[s] = 0u;
        born_target_mask[s] = 0u;
        a_u4_ok[s] = false;
        if (tbl[s] != nullptr) {
            const RuntimeLoRASlotDesc d = tbl[s][slot_idx];
            if (d.rank > 0 && d.scale != 0.0f && d.a != nullptr && d.b != nullptr &&
                (d.in_dim <= 0 || d.in_dim == in_dim)) {
                uint32_t mk = 0u;
                if (d.phase_gate == 0u || d_row_phase_flags == nullptr) {
                    mk = (m_cnt == kLoraWmmaS1BM32) ? 0xFFFFFFFFu : ((1u << m_cnt) - 1u);
                } else {
                    for (int ml = 0; ml < m_cnt; ++ml) {
                        if (lora_phase_row_active(d.phase_gate, d_row_phase_flags, bm + ml)) {
                            mk |= (1u << ml);
                        }
                    }
                }
                if constexpr (BornRule && !SingleSlot) {
                    if (mk != 0u) {
                        born_raw_sc[s] = d.scale;
                        if constexpr (BornUserNorm) {
                            born_raw_u[s] = d.user_scale;
                        }
                        born_target_mask[s] = mk;
                    }
                }
                if (d.rank > r0 && mk != 0u) {
                    if (gr_lane < d.rank) {
                        a_row[s] = d.a + static_cast<size_t>(gr_lane) * in_dim_sz;
                        a_u4_ok[s] = in_dim_a8 && ((reinterpret_cast<uintptr_t>(d.a) & 15u) == 0u);
                    }
                    sc[s] = d.scale;
                    rank_s[s] = d.rank;
                    active_mask[s] = mk;
                    union_mask |= mk;
                }
            }
        }
    }
    if (union_mask == 0u) {
        return;
    }

    // 256 threads load 32x64 FP32 -> 1 float4/thread! (tid>>4 = 0..15, +16? No, 32*16=512;
    // wait: 32 rows * 64 cols = 2048 floats = 512 float4 -> 2 float4/thread across 256 threads!
    // Exactly same X loads per thread? Half the threads' work was 128t * 4 float4? No, 128t * 2 float4 = 256 float4 for 16x64.
    // 256t * 2 float4 = 512 float4 for 32x64 — identical X/thread, 2x less A/output!)
    const int r_ld0   = tid >> 4;                      // 0..15
    const int r_ld1   = r_ld0 + 16;                    // 16..31
    const int c_ld    = (tid & 15) << 2;               // 0, 4, ..., 60
    const bool rx0_ok = ((union_mask & (1u << r_ld0)) != 0u);
    const bool rx1_ok = ((union_mask & (1u << r_ld1)) != 0u);
    const bool x_vec4_ok = ((in_dim & 3) == 0) &&
                           ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const float* x_ptr0 = rx0_ok ? (x + static_cast<size_t>(bm + r_ld0) * in_dim_sz) : x;
    const float* x_ptr1 = rx1_ok ? (x + static_cast<size_t>(bm + r_ld1) * in_dim_sz) : x;

    union alignas(16) SharedMem {
        half s_X[2][kLoraWmmaS1BM32][kLoraWmmaS1StrideK];  // 9,216 B
        float s_red[4][kLoraWmmaS1BM32][kLoraWmmaS1BR];   // 8,192 B
    };
    __shared__ SharedMem smem;

    lora_wmma_fv8_t wacc[kSlots];
    #pragma unroll
    for (int s = 0; s < kSlots; ++s) {
        wacc[s] = lora_wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    auto load_x_to_regs = [&](int kb, uint2& out0, uint2& out1) {
        const int col = kb + c_ld;
        if (x_vec4_ok && (col + 3 < in_dim)) {
            if (rx0_ok) {
                const float4 f0 = __ldg(reinterpret_cast<const float4*>(x_ptr0 + col));
                out0 = make_uint2(lora_f32x2_to_f16x2_bits(f0.x, f0.y),
                                  lora_f32x2_to_f16x2_bits(f0.z, f0.w));
            } else {
                out0 = make_uint2(0u, 0u);
            }
            if (rx1_ok) {
                const float4 f1 = __ldg(reinterpret_cast<const float4*>(x_ptr1 + col));
                out1 = make_uint2(lora_f32x2_to_f16x2_bits(f1.x, f1.y),
                                  lora_f32x2_to_f16x2_bits(f1.z, f1.w));
            } else {
                out1 = make_uint2(0u, 0u);
            }
        } else {
            float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int cc = col + j;
                if (cc < in_dim) {
                    if (rx0_ok) v0[j] = __ldg(x_ptr0 + cc);
                    if (rx1_ok) v1[j] = __ldg(x_ptr1 + cc);
                }
            }
            out0 = make_uint2(lora_f32x2_to_f16x2_bits(v0[0], v0[1]),
                              lora_f32x2_to_f16x2_bits(v0[2], v0[3]));
            out1 = make_uint2(lora_f32x2_to_f16x2_bits(v1[0], v1[1]),
                              lora_f32x2_to_f16x2_bits(v1[2], v1[3]));
        }
    };

    const int x_m_row = (wm << 4) + l16;
    const int x_k_off = wk << 4;
    const int first_s = SingleSlot ? 0 : lora_find_first_active_3(active_mask[0], active_mask[1], active_mask[2]);
    const int last_s  = SingleSlot ? 0 : lora_find_last_active_3(active_mask[0], active_mask[1], active_mask[2]);

    uint2 x_reg0, x_reg1;
    load_x_to_regs(0, x_reg0, x_reg1);
    *reinterpret_cast<uint2*>(&smem.s_X[0][r_ld0][c_ld]) = x_reg0;
    *reinterpret_cast<uint2*>(&smem.s_X[0][r_ld1][c_ld]) = x_reg1;

    uint4 a_cur0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a_cur1 = make_uint4(0u, 0u, 0u, 0u);
    (void)lora_load_a_row_bf16x16_u4(a_row[first_s], x_k_off, in_dim, a_u4_ok[first_s], a_cur0, a_cur1);
    __syncthreads();

    int buf = 0;
    for (int kb = 0; kb < in_dim; kb += kLoraWmmaS1BK) {
        const int cur = buf;
        const int nxt = buf ^ 1;
        buf = nxt;
        const int kb_n = kb + kLoraWmmaS1BK;
        const bool has_next = (kb_n < in_dim);

        if (has_next) {
            load_x_to_regs(kb_n, x_reg0, x_reg1);
        }
        const lora_wmma_hv_t fx = lora_ld_wmma_hv(&smem.s_X[cur][x_m_row][x_k_off]);

        if constexpr (SingleSlot) {
            const lora_wmma_hv_t fa = lora_bf16x16_to_wmma_hv(a_cur0, a_cur1);
            if (has_next) {
                (void)lora_load_a_row_bf16x16_u4(a_row[0], kb_n + x_k_off, in_dim, a_u4_ok[0], a_cur0, a_cur1);
            }
            wacc[0] = lora_wmma_f16_f32_16x16x16(fx, fa, wacc[0]);
        } else {
            uint4 a_nxt0, a_nxt1;
            #pragma unroll
            for (int s = 0; s < kSlots; ++s) {
                if (active_mask[s] != 0u) {
                    const lora_wmma_hv_t fa = lora_bf16x16_to_wmma_hv(a_cur0, a_cur1);
                    if (s < last_s) {
                        const int ns = (s == 0 && active_mask[1] != 0u) ? 1 : 2;
                        (void)lora_load_a_row_bf16x16_u4(a_row[ns], kb + x_k_off, in_dim, a_u4_ok[ns], a_nxt0, a_nxt1);
                    } else if (has_next) {
                        (void)lora_load_a_row_bf16x16_u4(a_row[first_s], kb_n + x_k_off, in_dim, a_u4_ok[first_s], a_nxt0, a_nxt1);
                    }
                    wacc[s] = lora_wmma_f16_f32_16x16x16(fx, fa, wacc[s]);
                    a_cur0 = a_nxt0;
                    a_cur1 = a_nxt1;
                }
            }
        }

        if (has_next) {
            *reinterpret_cast<uint2*>(&smem.s_X[nxt][r_ld0][c_ld]) = x_reg0;
            *reinterpret_cast<uint2*>(&smem.s_X[nxt][r_ld1][c_ld]) = x_reg1;
        }
        __syncthreads();
    }

    const size_t plane = SingleSlot ? 0u : (static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot));
    const int e_ml0 = tid >> 4;        // 0..15
    const int e_rl  = tid & 15;        // 0..15
    const int e_ml1 = e_ml0 + 16;      // 16..31

    #pragma unroll
    for (int s = 0; s < kSlots; ++s) {
        if (active_mask[s] == 0u) {
            continue;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem.s_red[wk][(wm << 4) + 2 * i + hi][l16] = wacc[s][i];
        }
        __syncthreads();

        const int g_r = r0 + e_rl;
        if (g_r < rank_s[s]) {
            float* t_s = d_tmp + tgt_plane_off + static_cast<size_t>(s) * plane;
            const float sv_base = sc[s];
            if ((active_mask[s] & (1u << e_ml0)) != 0u) {
                float sv0 = sv_base;
                if constexpr (BornRule && !SingleSlot) {
                    const float b0 = ((born_target_mask[0] & (1u << e_ml0)) != 0u) ? born_raw_sc[0] : 0.0f;
                    const float b1 = ((born_target_mask[1] & (1u << e_ml0)) != 0u) ? born_raw_sc[1] : 0.0f;
                    const float b2 = ((born_target_mask[2] & (1u << e_ml0)) != 0u) ? born_raw_sc[2] : 0.0f;
                    if constexpr (BornUserNorm) {
                        const float u0 = ((born_target_mask[0] & (1u << e_ml0)) != 0u) ? born_raw_u[0] : 0.0f;
                        const float u1 = ((born_target_mask[1] & (1u << e_ml0)) != 0u) ? born_raw_u[1] : 0.0f;
                        const float u2 = ((born_target_mask[2] & (1u << e_ml0)) != 0u) ? born_raw_u[2] : 0.0f;
                        sv0 = lora_born_rule_scale_3_user_norm(s, b0, b1, b2, u0, u1, u2);
                    } else {
                        sv0 = lora_born_rule_scale_3(s, b0, b1, b2);
                    }
                }
                const float sum0 = smem.s_red[0][e_ml0][e_rl] + smem.s_red[1][e_ml0][e_rl] +
                                   smem.s_red[2][e_ml0][e_rl] + smem.s_red[3][e_ml0][e_rl];
                t_s[static_cast<size_t>(bm + e_ml0) * static_cast<size_t>(tmp_stride_per_slot) + static_cast<size_t>(g_r)] =
                    sv0 * sum0;
            }
            if ((active_mask[s] & (1u << e_ml1)) != 0u) {
                float sv1 = sv_base;
                if constexpr (BornRule && !SingleSlot) {
                    const float b0 = ((born_target_mask[0] & (1u << e_ml1)) != 0u) ? born_raw_sc[0] : 0.0f;
                    const float b1 = ((born_target_mask[1] & (1u << e_ml1)) != 0u) ? born_raw_sc[1] : 0.0f;
                    const float b2 = ((born_target_mask[2] & (1u << e_ml1)) != 0u) ? born_raw_sc[2] : 0.0f;
                    if constexpr (BornUserNorm) {
                        const float u0 = ((born_target_mask[0] & (1u << e_ml1)) != 0u) ? born_raw_u[0] : 0.0f;
                        const float u1 = ((born_target_mask[1] & (1u << e_ml1)) != 0u) ? born_raw_u[1] : 0.0f;
                        const float u2 = ((born_target_mask[2] & (1u << e_ml1)) != 0u) ? born_raw_u[2] : 0.0f;
                        sv1 = lora_born_rule_scale_3_user_norm(s, b0, b1, b2, u0, u1, u2);
                    } else {
                        sv1 = lora_born_rule_scale_3(s, b0, b1, b2);
                    }
                }
                const float sum1 = smem.s_red[0][e_ml1][e_rl] + smem.s_red[1][e_ml1][e_rl] +
                                   smem.s_red[2][e_ml1][e_rl] + smem.s_red[3][e_ml1][e_rl];
                t_s[static_cast<size_t>(bm + e_ml1) * static_cast<size_t>(tmp_stride_per_slot) + static_cast<size_t>(g_r)] =
                    sv1 * sum1;
            }
        }
        if constexpr (!SingleSlot) {
            if (s < last_s) {
                __syncthreads();
            }
        }
    }
}

// W16-3: Optimized Stage-2 WMMA kernel (BM=64, BN=64, BK=32, 256 threads):
//   - 2x fewer K-loop barriers vs BK=16 (1 sync per 32 rank cols instead of 16).
//   - Coalesced uint4 (16 B = 8x BF16) B_T loads: 8 lanes = 1 exact 128 B cache line/row,
//     4x fewer global load instructions than W15-6's uint32_t loads!
//   - Race-free per-row scaled flag (s_row_scaled[2][64], 128 B LDS, 0 init, 0 extra barriers):
//     99.99% of tiles take the direct WMMA accumulate path (0 zero_v/sub0/sub1 VGPRs,
//     0 s_hscale loads, 0 fmaf epilogue!) while keeping full FP32 power-of-2 overflow safety.
//   - Optional MultiTarget=true fuses {Q, K, V, wo_gate/idx_wk} into ONE Stage-2 launch.
template <bool SingleSlot, bool FuseClampedRelu2, bool MultiTarget = false>
__global__ __launch_bounds__(kLoraWmmaS2Threads, 3)
void runtime_lora_wmma_stage2_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int single_slot_idx,
    LoraWmmaMultiTargetPack multi_targets,
    const float* __restrict__ d_tmp,
    float* __restrict__ single_y,
    int M,
    int single_out_dim,
    int tmp_stride_per_slot,
    int single_y_stride,
    float clamp_scale,
    const uint8_t* __restrict__ d_row_phase_flags,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);

    int slot_idx = single_slot_idx;
    float* y = single_y;
    int out_dim = single_out_dim;
    int y_stride = single_y_stride;
    int bn = static_cast<int>(blockIdx.x) * kLoraWmmaS2BN;
    size_t tgt_plane_off = 0u;

    if constexpr (MultiTarget) {
        const int bx = static_cast<int>(blockIdx.x);
        int ti = 0;
        int prev_end = 0;
        if (bx < multi_targets.t[0].tile_n_end) {
            ti = 0;
        } else if (multi_targets.count > 1 && bx < multi_targets.t[1].tile_n_end) {
            ti = 1;
            prev_end = multi_targets.t[0].tile_n_end;
        } else if (multi_targets.count > 2 && bx < multi_targets.t[2].tile_n_end) {
            ti = 2;
            prev_end = multi_targets.t[1].tile_n_end;
        } else if (multi_targets.count > 3 && bx < multi_targets.t[3].tile_n_end) {
            ti = 3;
            prev_end = multi_targets.t[2].tile_n_end;
        } else {
            return;
        }
        const LoraWmmaMultiTargetDesc td = multi_targets.t[ti];
        if (td.slot_idx < 0 || td.y == nullptr || td.out_dim <= 0) {
            return;
        }
        slot_idx = td.slot_idx;
        y = td.y;
        out_dim = td.out_dim;
        y_stride = td.y_stride;
        bn = (bx - prev_end) * kLoraWmmaS2BN;
        tgt_plane_off = static_cast<size_t>(ti) * static_cast<size_t>(kNumLoraSlots) *
                        static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);
    }

    const int bm = static_cast<int>(blockIdx.y) * kLoraWmmaS2BM;
    if (bm >= M || bn >= out_dim) {
        return;
    }

    constexpr int kSlots = SingleSlot ? 1 : kNumLoraSlots;
    const RuntimeLoRASlotDesc* tbl[kSlots];
    if constexpr (SingleSlot) {
        tbl[0] = (d_slot2_ptr != nullptr) ? *d_slot2_ptr : d_slot0_table;
    } else {
        tbl[0] = d_slot0_table;
        tbl[1] = d_slot1_table;
        tbl[2] = (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr;
    }

    const int m_cnt = min(kLoraWmmaS2BM, M - bm);
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const int tid     = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                      // 0..7
    const int lane_id = tid & 31;                      // 0..31
    const int warp_m  = warp_id >> 1;                  // 0..3
    const int warp_n  = warp_id & 1;                   // 0..1
    const int l16     = lane_id & 15;
    const int hi      = lane_id >> 4;

    const __nv_bfloat16* b_base[kSlots];
    int rank_s[kSlots];
    uint64_t active_mask[kSlots];
    uint64_t union_mask = 0ull;

    #pragma unroll
    for (int s = 0; s < kSlots; ++s) {
        b_base[s] = nullptr;
        rank_s[s] = 0;
        active_mask[s] = 0ull;
        if (tbl[s] != nullptr) {
            const RuntimeLoRASlotDesc d = tbl[s][slot_idx];
            if (d.rank > 0 && d.scale != 0.0f && d.a != nullptr && d.b != nullptr &&
                (d.out_dim <= 0 || d.out_dim == out_dim)) {
                uint64_t mk = 0ull;
                if (d.phase_gate == 0u || d_row_phase_flags == nullptr) {
                    mk = (m_cnt == kLoraWmmaS2BM) ? ~0ull : ((1ull << m_cnt) - 1ull);
                } else {
                    for (int ml = 0; ml < m_cnt; ++ml) {
                        if (lora_phase_row_active(d.phase_gate, d_row_phase_flags, bm + ml)) {
                            mk |= (1ull << ml);
                        }
                    }
                }
                if (mk != 0ull) {
                    b_base[s] = d.b;
                    rank_s[s] = d.rank;
                    active_mask[s] = mk;
                    union_mask |= mk;
                }
            }
        }
    }

    if constexpr (!FuseClampedRelu2) {
        if (union_mask == 0ull) {
            return;
        }
    }

    if (union_mask != 0ull) {
        __shared__ alignas(16) half s_H[2][kLoraWmmaS2BM][kLoraWmmaS2StrideK]; // 10,240 B
        __shared__ alignas(16) half s_B[2][kLoraWmmaS2BN][kLoraWmmaS2StrideK]; // 10,240 B
        __shared__ float s_hscale[2][kLoraWmmaS2BM];                          //    512 B
        __shared__ alignas(16) uint8_t s_row_scaled[2][kLoraWmmaS2BM];       //    128 B

        lora_wmma_fv8_t wacc_tot[2];
        wacc_tot[0] = lora_wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        wacc_tot[1] = lora_wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        // H load mapping: 256 threads cover 64x32 FP32 via 2x float4 loads/thread
        // (8 consecutive lanes = 32 floats = 128 B coalesced cache line per row!).
        const int h_row0     = tid >> 3;         // 0..31
        const int h_row1     = h_row0 + 32;      // 32..63
        const int h_lane8    = tid & 7;          // 0..7
        const int h_col_base = h_lane8 << 2;     // 0, 4, 8, ..., 28

        // B_T load mapping: 256 threads cover 32x64 BF16 via 1x uint4 load/thread
        // (8 consecutive lanes = 64 BF16 = 128 B exact cache line per row of B_T!).
        const int b_r_loc    = tid >> 3;         // 0..31
        const int b_o8       = (tid & 7) << 3;   // 0, 8, ..., 56
        const int b_go8      = bn + b_o8;
        const bool b_is_odd  = ((b_r_loc & 1) != 0);
        const int b_r_even   = b_r_loc & ~1;
        const int b_o_store  = b_o8 + (b_is_odd ? 4 : 0);

        const bool h_vec4_ok = ((tmp_stride_per_slot & 3) == 0) &&
                               ((reinterpret_cast<uintptr_t>(d_tmp) & 15u) == 0u);
        const size_t plane = SingleSlot ? 0u : (static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot));

        int last_s = 0;
        if constexpr (!SingleSlot) {
            last_s = (active_mask[2] != 0ull) ? 2 : ((active_mask[1] != 0ull) ? 1 : 0);
        }

        auto load_h_row_regs = [&](int s, int rb, int row_loc, bool h_row_ok, float4& out_h) {
            if (!h_row_ok) {
                out_h = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                return;
            }
            const float* t_row = d_tmp + tgt_plane_off + static_cast<size_t>(s) * plane +
                                 static_cast<size_t>(bm + row_loc) * static_cast<size_t>(tmp_stride_per_slot);
            const int rc = rb + h_col_base;
            if (h_vec4_ok && (rc + 3 < rank_s[s])) {
                out_h = __ldg(reinterpret_cast<const float4*>(t_row + rc));
            } else {
                out_h.x = (rc + 0 < rank_s[s]) ? __ldg(t_row + rc + 0) : 0.0f;
                out_h.y = (rc + 1 < rank_s[s]) ? __ldg(t_row + rc + 1) : 0.0f;
                out_h.z = (rc + 2 < rank_s[s]) ? __ldg(t_row + rc + 2) : 0.0f;
                out_h.w = (rc + 3 < rank_s[s]) ? __ldg(t_row + rc + 3) : 0.0f;
            }
        };

        auto store_h_row_smem = [&](int buf, int row_loc, bool h_row_ok, float4 hv) {
            if (!h_row_ok) {
                if (h_lane8 == 0) {
                    s_hscale[buf][row_loc] = 0.0f;
                    s_row_scaled[buf][row_loc] = 0u;
                }
                *reinterpret_cast<uint2*>(&s_H[buf][row_loc][h_col_base]) = make_uint2(0u, 0u);
                return;
            }
            float mx = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
            mx = fmaxf(mx, __shfl_xor(mx, 1, kLoraWarpWidth));
            mx = fmaxf(mx, __shfl_xor(mx, 2, kLoraWarpWidth));
            mx = fmaxf(mx, __shfl_xor(mx, 4, kLoraWarpWidth));
            float inv_s = 1.0f, fwd_s = 1.0f;
            lora_pow2_scale_pair(mx, inv_s, fwd_s);
            if (h_lane8 == 0) {
                s_hscale[buf][row_loc] = fwd_s;
                s_row_scaled[buf][row_loc] = (inv_s != 1.0f) ? 1u : 0u;
            }
            const uint2 packed = make_uint2(
                lora_f32x2_to_f16x2_bits(hv.x * inv_s, hv.y * inv_s),
                lora_f32x2_to_f16x2_bits(hv.z * inv_s, hv.w * inv_s));
            *reinterpret_cast<uint2*>(&s_H[buf][row_loc][h_col_base]) = packed;
        };

        auto load_b_u4 = [&](int s, int rb, bool b_u4_ok, uint4& bu) {
            const int r_i = rb + b_r_loc;
            if (r_i >= rank_s[s] || b_go8 >= out_dim) {
                bu = make_uint4(0u, 0u, 0u, 0u);
                return;
            }
            if (b_u4_ok && (b_go8 + 7 < out_dim)) {
                bu = __ldg(reinterpret_cast<const uint4*>(
                    b_base[s] + static_cast<size_t>(r_i) * out_dim_sz + static_cast<size_t>(b_go8)));
                return;
            }
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(b_base[s]) +
                                 static_cast<size_t>(r_i) * out_dim_sz + static_cast<size_t>(b_go8);
            uint16_t raw[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                raw[j] = (b_go8 + j < out_dim) ? __ldg(bp + j) : 0u;
            }
            bu = make_uint4(
                static_cast<uint32_t>(raw[0]) | (static_cast<uint32_t>(raw[1]) << 16),
                static_cast<uint32_t>(raw[2]) | (static_cast<uint32_t>(raw[3]) << 16),
                static_cast<uint32_t>(raw[4]) | (static_cast<uint32_t>(raw[5]) << 16),
                static_cast<uint32_t>(raw[6]) | (static_cast<uint32_t>(raw[7]) << 16));
        };

        // 2x Wave32 __shfl_xor(..., 8) pairs rows (2k, 2k+1) and writes 4x uint32_t to s_B.
        auto store_b_u4_smem = [&](int buf, uint4 bu) {
            const uint32_t send0 = b_is_odd ? bu.x : bu.z;
            const uint32_t send1 = b_is_odd ? bu.y : bu.w;
            const uint32_t recv0 = __shfl_xor(send0, 8, kLoraWarpWidth);
            const uint32_t recv1 = __shfl_xor(send1, 8, kLoraWarpWidth);
            const uint32_t e01   = b_is_odd ? recv0 : bu.x;
            const uint32_t e23   = b_is_odd ? recv1 : bu.y;
            const uint32_t o01   = b_is_odd ? bu.z : recv0;
            const uint32_t o23   = b_is_odd ? bu.w : recv1;
            const uint32_t c0 = (e01 & 0xFFFFu) | ((o01 & 0xFFFFu) << 16);
            const uint32_t c1 = (e01 >> 16)     | (o01 & 0xFFFF0000u);
            const uint32_t c2 = (e23 & 0xFFFFu) | ((o23 & 0xFFFFu) << 16);
            const uint32_t c3 = (e23 >> 16)     | (o23 & 0xFFFF0000u);
            *reinterpret_cast<uint32_t*>(&s_B[buf][b_o_store + 0][b_r_even]) = lora_bf16x2_to_f16x2_bits(c0);
            *reinterpret_cast<uint32_t*>(&s_B[buf][b_o_store + 1][b_r_even]) = lora_bf16x2_to_f16x2_bits(c1);
            *reinterpret_cast<uint32_t*>(&s_B[buf][b_o_store + 2][b_r_even]) = lora_bf16x2_to_f16x2_bits(c2);
            *reinterpret_cast<uint32_t*>(&s_B[buf][b_o_store + 3][b_r_even]) = lora_bf16x2_to_f16x2_bits(c3);
        };

        int buf = 0;
        const int a_row_wm = (warp_m << 4) + l16;
        const int b_row_w0 = (warp_n << 5) + l16;
        const int b_row_w1 = b_row_w0 + 16;

        #pragma unroll
        for (int s = 0; s < kSlots; ++s) {
            if (active_mask[s] == 0ull) {
                continue;
            }
            const bool h_r0_ok = ((active_mask[s] & (1ull << h_row0)) != 0ull);
            const bool h_r1_ok = ((active_mask[s] & (1ull << h_row1)) != 0ull);
            const bool b_u4_ok = ((out_dim & 7) == 0) &&
                                 ((reinterpret_cast<uintptr_t>(b_base[s]) & 15u) == 0u);
            const int rk = rank_s[s];

            float4 h_reg0, h_reg1;
            uint4 b_reg;
            load_h_row_regs(s, 0, h_row0, h_r0_ok, h_reg0);
            load_h_row_regs(s, 0, h_row1, h_r1_ok, h_reg1);
            load_b_u4(s, 0, b_u4_ok, b_reg);
            store_h_row_smem(buf, h_row0, h_r0_ok, h_reg0);
            store_h_row_smem(buf, h_row1, h_r1_ok, h_reg1);
            store_b_u4_smem(buf, b_reg);
            __syncthreads();

            for (int rb = 0; rb < rk; rb += kLoraWmmaS2BK) {
                const int cur = buf;
                const int nxt = buf ^ 1;
                buf = nxt;
                const int rb_n = rb + kLoraWmmaS2BK;
                const bool has_next = (rb_n < rk);

                if (has_next) {
                    load_h_row_regs(s, rb_n, h_row0, h_r0_ok, h_reg0);
                    load_h_row_regs(s, rb_n, h_row1, h_r1_ok, h_reg1);
                    load_b_u4(s, rb_n, b_u4_ok, b_reg);
                }

                // Warp-uniform 16-byte check: 99.99% of tiles accumulate directly in wacc_tot!
                const uint4 sf = *reinterpret_cast<const uint4*>(&s_row_scaled[cur][warp_m << 4]);
                const bool any_sc = ((sf.x | sf.y | sf.z | sf.w) != 0u);

                if (__builtin_expect(!any_sc, 1)) {
                    #pragma unroll 1
                    for (int kk = 0; kk < kLoraWmmaS2BK; kk += 16) {
                        const lora_wmma_hv_t fa  = lora_ld_wmma_hv(&s_H[cur][a_row_wm][kk]);
                        const lora_wmma_hv_t fb0 = lora_ld_wmma_hv(&s_B[cur][b_row_w0][kk]);
                        const lora_wmma_hv_t fb1 = lora_ld_wmma_hv(&s_B[cur][b_row_w1][kk]);
                        wacc_tot[0] = lora_wmma_f16_f32_16x16x16(fa, fb0, wacc_tot[0]);
                        wacc_tot[1] = lora_wmma_f16_f32_16x16x16(fa, fb1, wacc_tot[1]);
                    }
                } else {
                    lora_wmma_fv8_t sub0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    lora_wmma_fv8_t sub1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll 1
                    for (int kk = 0; kk < kLoraWmmaS2BK; kk += 16) {
                        const lora_wmma_hv_t fa  = lora_ld_wmma_hv(&s_H[cur][a_row_wm][kk]);
                        const lora_wmma_hv_t fb0 = lora_ld_wmma_hv(&s_B[cur][b_row_w0][kk]);
                        const lora_wmma_hv_t fb1 = lora_ld_wmma_hv(&s_B[cur][b_row_w1][kk]);
                        sub0 = lora_wmma_f16_f32_16x16x16(fa, fb0, sub0);
                        sub1 = lora_wmma_f16_f32_16x16x16(fa, fb1, sub1);
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float hs = s_hscale[cur][(warp_m << 4) + 2 * i + hi];
                        wacc_tot[0][i] = fmaf(sub0[i], hs, wacc_tot[0][i]);
                        wacc_tot[1][i] = fmaf(sub1[i], hs, wacc_tot[1][i]);
                    }
                }

                if (has_next) {
                    store_h_row_smem(nxt, h_row0, h_r0_ok, h_reg0);
                    store_h_row_smem(nxt, h_row1, h_r1_ok, h_reg1);
                    store_b_u4_smem(nxt, b_reg);
                    __syncthreads();
                } else if constexpr (!SingleSlot) {
                    if (s < last_s) {
                        __syncthreads();
                    }
                }
            }
        }

        // Epilogue: coalesced 16-lane row writes into y (+ optional fused ClampedReLU2).
        const int col0 = bn + b_row_w0;
        const int col1 = bn + b_row_w1;
        const bool c0_ok = (col0 < out_dim);
        const bool c1_ok = (col1 < out_dim);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ml = (warp_m << 4) + 2 * i + hi;
            if (ml < m_cnt) {
                const bool act = ((union_mask & (1ull << ml)) != 0ull);
                float* yr = y + static_cast<size_t>(bm + ml) * static_cast<size_t>(eff_stride);
                if constexpr (FuseClampedRelu2) {
                    if (c0_ok) {
                        const float v = act ? (yr[col0] + wacc_tot[0][i]) : yr[col0];
                        yr[col0] = lora_clamped_relu2_scalar(v, clamp_scale);
                    }
                    if (c1_ok) {
                        const float v = act ? (yr[col1] + wacc_tot[1][i]) : yr[col1];
                        yr[col1] = lora_clamped_relu2_scalar(v, clamp_scale);
                    }
                } else if (act) {
                    if (c0_ok) yr[col0] += wacc_tot[0][i];
                    if (c1_ok) yr[col1] += wacc_tot[1][i];
                }
            }
        }
    } else if constexpr (FuseClampedRelu2) {
        // union_mask == 0: zero LDS/B-matrix traffic, still apply ClampedReLU2 to every in-bounds element.
        const int col0 = bn + (warp_n << 5) + l16;
        const int col1 = col0 + 16;
        const bool c0_ok = (col0 < out_dim);
        const bool c1_ok = (col1 < out_dim);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ml = (warp_m << 4) + 2 * i + hi;
            if (ml < m_cnt) {
                float* yr = y + static_cast<size_t>(bm + ml) * static_cast<size_t>(eff_stride);
                if (c0_ok) yr[col0] = lora_clamped_relu2_scalar(yr[col0], clamp_scale);
                if (c1_ok) yr[col1] = lora_clamped_relu2_scalar(yr[col1], clamp_scale);
            }
        }
    }
}

// Stage 2 + activation + w2 input rotation in one pass (128-column WHT blocks):
//   act      = clamped_relu2(y_base + sum_s H_s * B_s)      (written to y_io when WRITE_ACT)
//   a1_rot   = FP16(WHT128(act * w2_suh))
// BM=64, BN=128, BK=32, 8 warps (4(M) x 2(N)). Each warp owns 16 rows x 64 columns (4 WMMA accumulators,
// 32 VGPRs — half of the 4-warp layout), keeps zero `sub` hoisting in the scaled path, and stages
// 32x128 FP32 tiles (stride 144, 0 bank conflicts) through LDS for coalesced float4 y_io + uint2 a1_rot
// WHT-128 epilogue. Stays <= 128 VGPRs, 0/0 spills, >= 12 waves/SIMD on gfx1100 (6 CTAs/WGP).
constexpr int kLoraWhtThreads  = 256; // 8 Wave32 warps = 4(M) x 2(N)
constexpr int kLoraWhtBN       = 128;
constexpr int kLoraWhtEpStride = 144; // 128 + 16 floats: 64B-aligned & 0 bank conflicts on ds_store_b32/ds_load_b128

__device__ __forceinline__ float lora_clamped_relu2_inv(
    float v, float clamp_scale, float inv_clamp) noexcept
{
    if (v <= 0.0f) {
        return 0.0f;
    }
    if (clamp_scale > 0.0f) {
        const float t = clamp_scale * tanhf(v * inv_clamp);
        return t * t;
    }
    return v * v;
}

__device__ __forceinline__ void lora_wht128_warp_f32_unscaled(
    float& v0, float& v1, float& v2, float& v3, int lane_id) noexcept
{
    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const uint32_t i0 = __float_as_uint(h0);
        const uint32_t i1 = __float_as_uint(h1);
        const uint32_t i2 = __float_as_uint(h2);
        const uint32_t i3 = __float_as_uint(h3);
        const uint32_t q0 = __shfl_xor(i0, stride, kLoraWarpWidth);
        const uint32_t q1 = __shfl_xor(i1, stride, kLoraWarpWidth);
        const uint32_t q2 = __shfl_xor(i2, stride, kLoraWarpWidth);
        const uint32_t q3 = __shfl_xor(i3, stride, kLoraWarpWidth);
        const uint32_t sm = (lane_id & stride) ? 0x80000000u : 0u;
        h0 = __uint_as_float(i0 ^ sm) + __uint_as_float(q0);
        h1 = __uint_as_float(i1 ^ sm) + __uint_as_float(q1);
        h2 = __uint_as_float(i2 ^ sm) + __uint_as_float(q2);
        h3 = __uint_as_float(i3 ^ sm) + __uint_as_float(q3);
    }
    v0 = h0;
    v1 = h1;
    v2 = h2;
    v3 = h3;
}

template <bool WRITE_ACT>
__global__ __launch_bounds__(kLoraWhtThreads, 6)
void runtime_lora_wmma_stage2_relu2_wht128_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int slot_idx,
    const float* __restrict__ d_tmp,
    float* __restrict__ y_io,
    const half* __restrict__ w2_suh,
    half* __restrict__ a1_rot,
    int M,
    int out_dim,
    int tmp_stride_per_slot,
    float clamp_scale,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    const int bn = static_cast<int>(blockIdx.x) * kLoraWhtBN;
    const int bm = static_cast<int>(blockIdx.y) * kLoraWmmaS2BM;
    if (bm >= M || bn >= out_dim) {
        return;
    }

    const RuntimeLoRASlotDesc* const tbl[kNumLoraSlots] = {
        d_slot0_table, d_slot1_table, (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr};

    const int m_cnt   = min(kLoraWmmaS2BM, M - bm);
    const int tid     = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                      // 0..7
    const int lane_id = tid & 31;                      // 0..31
    const int warp_m  = warp_id >> 1;                  // 0..3
    const int warp_n  = warp_id & 1;                   // 0..1
    const int l16     = lane_id & 15;
    const int hi      = lane_id >> 4;
    const int col4    = lane_id << 2;                  // 0, 4, ..., 124
    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;

    const __nv_bfloat16* b_base[kNumLoraSlots];
    int rank_s[kNumLoraSlots];
    uint64_t active_mask[kNumLoraSlots];
    uint64_t union_mask = 0ull;

    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        b_base[s] = nullptr;
        rank_s[s] = 0;
        active_mask[s] = 0ull;
        if (tbl[s] != nullptr) {
            const RuntimeLoRASlotDesc d = tbl[s][slot_idx];
            if (d.rank > 0 && d.scale != 0.0f && d.a != nullptr && d.b != nullptr &&
                (d.out_dim <= 0 || d.out_dim == out_dim)) {
                uint64_t mk = 0ull;
                if (d.phase_gate == 0u || d_row_phase_flags == nullptr) {
                    mk = (m_cnt == kLoraWmmaS2BM) ? ~0ull : ((1ull << m_cnt) - 1ull);
                } else {
                    for (int ml = 0; ml < m_cnt; ++ml) {
                        if (lora_phase_row_active(d.phase_gate, d_row_phase_flags, bm + ml)) {
                            mk |= (1ull << ml);
                        }
                    }
                }
                if (mk != 0ull) {
                    b_base[s] = d.b;
                    rank_s[s] = d.rank;
                    active_mask[s] = mk;
                    union_mask |= mk;
                }
            }
        }
    }

    constexpr float kWht128RScale = 0.08838834764831845f; // 1 / sqrt(128)
    auto load_suh_scaled = [&]() -> float4 {
        const uint2 uv = __ldg(reinterpret_cast<const uint2*>(w2_suh + bn + col4));
        const float2 u01 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
        const float2 u23 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
        return make_float4(u01.x * kWht128RScale, u01.y * kWht128RScale,
                           u23.x * kWht128RScale, u23.y * kWht128RScale);
    };

    if (union_mask == 0ull) {
        const float4 suh_sc = load_suh_scaled();
        #pragma unroll 1
        for (int rr = 0; rr < 8; ++rr) {
            const int ep_r = (warp_id << 3) + rr;
            const int g_r  = bm + ep_r;
            if (g_r < M) {
                const size_t off = static_cast<size_t>(g_r) * out_dim_sz + static_cast<size_t>(bn + col4);
                const float4 yf = *reinterpret_cast<const float4*>(y_io + off);
                const float a0 = lora_clamped_relu2_inv(yf.x, clamp_scale, inv_clamp);
                const float a1 = lora_clamped_relu2_inv(yf.y, clamp_scale, inv_clamp);
                const float a2 = lora_clamped_relu2_inv(yf.z, clamp_scale, inv_clamp);
                const float a3 = lora_clamped_relu2_inv(yf.w, clamp_scale, inv_clamp);
                if constexpr (WRITE_ACT) {
                    *reinterpret_cast<float4*>(y_io + off) = make_float4(a0, a1, a2, a3);
                }
                float v0 = a0 * suh_sc.x;
                float v1 = a1 * suh_sc.y;
                float v2 = a2 * suh_sc.z;
                float v3 = a3 * suh_sc.w;
                lora_wht128_warp_f32_unscaled(v0, v1, v2, v3, lane_id);
                *reinterpret_cast<uint2*>(a1_rot + off) = make_uint2(
                    lora_f32x2_to_f16x2_bits(v0, v1),
                    lora_f32x2_to_f16x2_bits(v2, v3));
            }
        }
        return;
    }

    union alignas(16) SharedMem {
        struct {
            half s_H[kLoraWmmaS2BM][kLoraWmmaS2StrideK];    //  5,120 B
            half s_B[kLoraWhtBN][kLoraWmmaS2StrideK];       // 10,240 B
            float s_hscale[kLoraWmmaS2BM];                  //    256 B
            alignas(16) uint8_t s_row_scaled[kLoraWmmaS2BM];//     64 B -> 15,680 B
        } k;
        float ep[32][kLoraWhtEpStride];                     // 18,432 B (fits 6 CTAs/WGP = 12 waves/SIMD!)
    };
    __shared__ SharedMem smem;

    lora_wmma_fv8_t acc[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        acc[c] = lora_wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    // H load mapping: 256 threads cover 64x32 FP32 via 2x float4 loads/thread.
    const int h_row0     = tid >> 3;       // 0..31
    const int h_row1     = h_row0 + 32;    // 32..63
    const int h_lane8    = tid & 7;        // 0..7
    const int h_col_base = h_lane8 << 2;   // 0, 4, ..., 28

    // B_T load mapping: 256 threads cover 32x128 BF16 via 2x uint4 loads/thread
    // (8 consecutive lanes = 64 BF16 = 128 B exact cache line per row half).
    const int b_r_loc    = tid >> 3;       // 0..31
    const int b_o8       = (tid & 7) << 3; // 0, 8, ..., 56
    const int b_go8      = bn + b_o8;
    const bool b_is_odd  = ((b_r_loc & 1) != 0);
    const int b_r_even   = b_r_loc & ~1;
    const int b_o_store  = b_o8 + (b_is_odd ? 4 : 0);

    const bool h_vec4_ok = ((tmp_stride_per_slot & 3) == 0) &&
                           ((reinterpret_cast<uintptr_t>(d_tmp) & 15u) == 0u);
    const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);
    const int last_s = (active_mask[2] != 0ull) ? 2 : ((active_mask[1] != 0ull) ? 1 : 0);

    auto load_h_row_regs = [&](int s, int rb, int row_loc, bool h_row_ok, float4& out_h) {
        if (!h_row_ok) {
            out_h = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        const float* t_row = d_tmp + static_cast<size_t>(s) * plane +
                             static_cast<size_t>(bm + row_loc) * static_cast<size_t>(tmp_stride_per_slot);
        const int rc = rb + h_col_base;
        if (h_vec4_ok && (rc + 3 < rank_s[s])) {
            out_h = __ldg(reinterpret_cast<const float4*>(t_row + rc));
        } else {
            out_h.x = (rc + 0 < rank_s[s]) ? __ldg(t_row + rc + 0) : 0.0f;
            out_h.y = (rc + 1 < rank_s[s]) ? __ldg(t_row + rc + 1) : 0.0f;
            out_h.z = (rc + 2 < rank_s[s]) ? __ldg(t_row + rc + 2) : 0.0f;
            out_h.w = (rc + 3 < rank_s[s]) ? __ldg(t_row + rc + 3) : 0.0f;
        }
    };

    auto store_h_row_smem = [&](int row_loc, bool h_row_ok, float4 hv) {
        if (!h_row_ok) {
            if (h_lane8 == 0) {
                smem.k.s_hscale[row_loc] = 0.0f;
                smem.k.s_row_scaled[row_loc] = 0u;
            }
            *reinterpret_cast<uint2*>(&smem.k.s_H[row_loc][h_col_base]) = make_uint2(0u, 0u);
            return;
        }
        float mx = fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w)));
        mx = fmaxf(mx, __shfl_xor(mx, 1, kLoraWarpWidth));
        mx = fmaxf(mx, __shfl_xor(mx, 2, kLoraWarpWidth));
        mx = fmaxf(mx, __shfl_xor(mx, 4, kLoraWarpWidth));
        float inv_s = 1.0f, fwd_s = 1.0f;
        lora_pow2_scale_pair(mx, inv_s, fwd_s);
        if (h_lane8 == 0) {
            smem.k.s_hscale[row_loc] = fwd_s;
            smem.k.s_row_scaled[row_loc] = (inv_s != 1.0f) ? 1u : 0u;
        }
        *reinterpret_cast<uint2*>(&smem.k.s_H[row_loc][h_col_base]) = make_uint2(
            lora_f32x2_to_f16x2_bits(hv.x * inv_s, hv.y * inv_s),
            lora_f32x2_to_f16x2_bits(hv.z * inv_s, hv.w * inv_s));
    };

    auto load_b_u4 = [&](int s, int rb, int col_off, bool b_u4_ok, uint4& bu) {
        const int r_i = rb + b_r_loc;
        if (r_i >= rank_s[s]) {
            bu = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const int go = b_go8 + col_off;
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(b_base[s]) +
                             static_cast<size_t>(r_i) * out_dim_sz + static_cast<size_t>(go);
        if (b_u4_ok) {
            bu = __ldg(reinterpret_cast<const uint4*>(bp));
            return;
        }
        uint16_t raw[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            raw[j] = __ldg(bp + j);
        }
        bu = make_uint4(
            static_cast<uint32_t>(raw[0]) | (static_cast<uint32_t>(raw[1]) << 16),
            static_cast<uint32_t>(raw[2]) | (static_cast<uint32_t>(raw[3]) << 16),
            static_cast<uint32_t>(raw[4]) | (static_cast<uint32_t>(raw[5]) << 16),
            static_cast<uint32_t>(raw[6]) | (static_cast<uint32_t>(raw[7]) << 16));
    };

    auto store_b_u4_smem = [&](int store_row, uint4 bu) {
        const uint32_t send0 = b_is_odd ? bu.x : bu.z;
        const uint32_t send1 = b_is_odd ? bu.y : bu.w;
        const uint32_t recv0 = __shfl_xor(send0, 8, kLoraWarpWidth);
        const uint32_t recv1 = __shfl_xor(send1, 8, kLoraWarpWidth);
        const uint32_t e01   = b_is_odd ? recv0 : bu.x;
        const uint32_t e23   = b_is_odd ? recv1 : bu.y;
        const uint32_t o01   = b_is_odd ? bu.z : recv0;
        const uint32_t o23   = b_is_odd ? bu.w : recv1;
        const uint32_t c0 = (e01 & 0xFFFFu) | ((o01 & 0xFFFFu) << 16);
        const uint32_t c1 = (e01 >> 16)     | (o01 & 0xFFFF0000u);
        const uint32_t c2 = (e23 & 0xFFFFu) | ((o23 & 0xFFFFu) << 16);
        const uint32_t c3 = (e23 >> 16)     | (o23 & 0xFFFF0000u);
        *reinterpret_cast<uint32_t*>(&smem.k.s_B[store_row + 0][b_r_even]) = lora_bf16x2_to_f16x2_bits(c0);
        *reinterpret_cast<uint32_t*>(&smem.k.s_B[store_row + 1][b_r_even]) = lora_bf16x2_to_f16x2_bits(c1);
        *reinterpret_cast<uint32_t*>(&smem.k.s_B[store_row + 2][b_r_even]) = lora_bf16x2_to_f16x2_bits(c2);
        *reinterpret_cast<uint32_t*>(&smem.k.s_B[store_row + 3][b_r_even]) = lora_bf16x2_to_f16x2_bits(c3);
    };

    const int a_row_wm = (warp_m << 4) + l16;
    const int b_row_base = (warp_n << 6) + l16;

    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        if (active_mask[s] == 0ull) {
            continue;
        }
        const bool h_r0_ok = ((active_mask[s] & (1ull << h_row0)) != 0ull);
        const bool h_r1_ok = ((active_mask[s] & (1ull << h_row1)) != 0ull);
        const bool b_u4_ok = ((reinterpret_cast<uintptr_t>(b_base[s]) & 15u) == 0u);
        const int rk = rank_s[s];

        for (int rb = 0; rb < rk; rb += kLoraWmmaS2BK) {
            float4 h_reg0, h_reg1;
            uint4 b_reg0, b_reg1;
            load_h_row_regs(s, rb, h_row0, h_r0_ok, h_reg0);
            load_h_row_regs(s, rb, h_row1, h_r1_ok, h_reg1);
            load_b_u4(s, rb, 0,  b_u4_ok, b_reg0);
            load_b_u4(s, rb, 64, b_u4_ok, b_reg1);
            store_h_row_smem(h_row0, h_r0_ok, h_reg0);
            store_h_row_smem(h_row1, h_r1_ok, h_reg1);
            store_b_u4_smem(b_o_store,      b_reg0);
            store_b_u4_smem(b_o_store + 64, b_reg1);
            __syncthreads();

            const uint4 sf = *reinterpret_cast<const uint4*>(&smem.k.s_row_scaled[warp_m << 4]);
            if (__builtin_expect((sf.x | sf.y | sf.z | sf.w) == 0u, 1)) {
                #pragma unroll 1
                for (int kk = 0; kk < kLoraWmmaS2BK; kk += 16) {
                    const lora_wmma_hv_t fa = lora_ld_wmma_hv(&smem.k.s_H[a_row_wm][kk]);
                    lora_wmma_hv_t fb[2];
                    fb[0] = lora_ld_wmma_hv(&smem.k.s_B[b_row_base + 0][kk]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c + 1 < 4) {
                            fb[(c + 1) & 1] = lora_ld_wmma_hv(&smem.k.s_B[b_row_base + ((c + 1) << 4)][kk]);
                        }
                        acc[c] = lora_wmma_f16_f32_16x16x16(fa, fb[c & 1], acc[c]);
                    }
                }
            } else {
                #pragma unroll 1
                for (int c = 0; c < 4; ++c) {
                    const int b_row = b_row_base + (c << 4);
                    lora_wmma_fv8_t sub = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll 1
                    for (int kk = 0; kk < kLoraWmmaS2BK; kk += 16) {
                        const lora_wmma_hv_t fa = lora_ld_wmma_hv(&smem.k.s_H[a_row_wm][kk]);
                        const lora_wmma_hv_t fb = lora_ld_wmma_hv(&smem.k.s_B[b_row][kk]);
                        sub = lora_wmma_f16_f32_16x16x16(fa, fb, sub);
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[c][i] = fmaf(sub[i], smem.k.s_hscale[(warp_m << 4) + 2 * i + hi], acc[c][i]);
                    }
                }
            }

            if ((rb + kLoraWmmaS2BK < rk) || (s < last_s)) {
                __syncthreads();
            }
        }
    }

    // Ensure all smem.k reads across warps finish before reusing smem.ep.
    __syncthreads();
    const float4 suh_sc = load_suh_scaled();
    const int wm_half = warp_m >> 1; // 0 or 1
    const int wm_loc  = warp_m & 1;  // 0 or 1

    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        const int row_half = bm + (mh << 5);
        if (row_half >= M) {
            break;
        }
        if (wm_half == mh) {
            const int r_base = wm_loc << 4;
            const int c_base = warp_n << 6;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = c_base + (c << 4) + l16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    smem.ep[r_base + 2 * i + hi][col] = acc[c][i];
                }
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int rr = 0; rr < 4; ++rr) {
            const int ep_r = (warp_id << 2) + rr;
            const int g_r  = row_half + ep_r;
            if (g_r < M) {
                const float4 af = *reinterpret_cast<const float4*>(&smem.ep[ep_r][col4]);
                const size_t off = static_cast<size_t>(g_r) * out_dim_sz + static_cast<size_t>(bn + col4);
                const float4 yf = *reinterpret_cast<const float4*>(y_io + off);
                const float a0 = lora_clamped_relu2_inv(yf.x + af.x, clamp_scale, inv_clamp);
                const float a1 = lora_clamped_relu2_inv(yf.y + af.y, clamp_scale, inv_clamp);
                const float a2 = lora_clamped_relu2_inv(yf.z + af.z, clamp_scale, inv_clamp);
                const float a3 = lora_clamped_relu2_inv(yf.w + af.w, clamp_scale, inv_clamp);
                if constexpr (WRITE_ACT) {
                    *reinterpret_cast<float4*>(y_io + off) = make_float4(a0, a1, a2, a3);
                }
                float v0 = a0 * suh_sc.x;
                float v1 = a1 * suh_sc.y;
                float v2 = a2 * suh_sc.z;
                float v3 = a3 * suh_sc.w;
                lora_wht128_warp_f32_unscaled(v0, v1, v2, v3, lane_id);
                *reinterpret_cast<uint2*>(a1_rot + off) = make_uint2(
                    lora_f32x2_to_f16x2_bits(v0, v1),
                    lora_f32x2_to_f16x2_bits(v2, v3));
            }
        }
        if (mh == 0 && (bm + 32 < M)) {
            __syncthreads();
        }
    }
}

template <bool SingleSlot>
inline void launch_wmma_stage1_single_target(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int slot_idx,
    const float* x,
    int M,
    int in_dim,
    float* d_tmp,
    int tmp_stride_per_slot,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop)
{
    const LoraWmmaMultiTargetPack empty_pack{};
    const int r_blks1 = (tmp_stride_per_slot + kLoraWmmaS1BR - 1) / kLoraWmmaS1BR;
    const int m_blks_bm32 = (M + kLoraWmmaS1BM32 - 1) / kLoraWmmaS1BM32;
    const bool use_born = !SingleSlot && lora_born_rule_enabled();
    const bool use_born_u = use_born && lora_born_rule_user_scale_norm_enabled();
    if (m_blks_bm32 * r_blks1 >= 96) {
        const dim3 grid1(static_cast<unsigned int>(m_blks_bm32), static_cast<unsigned int>(r_blks1));
        if constexpr (!SingleSlot) {
            if (use_born) {
                if (use_born_u) {
                    runtime_lora_wmma_stage1_bm32_kernel<false, false, true, true><<<grid1, kLoraWmmaS1B32Thr, 0, stream>>>(
                        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, empty_pack, x, d_tmp,
                        M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
                } else {
                    runtime_lora_wmma_stage1_bm32_kernel<false, false, true, false><<<grid1, kLoraWmmaS1B32Thr, 0, stream>>>(
                        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, empty_pack, x, d_tmp,
                        M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
                }
                return;
            }
        }
        runtime_lora_wmma_stage1_bm32_kernel<SingleSlot, false, false, false><<<grid1, kLoraWmmaS1B32Thr, 0, stream>>>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, empty_pack, x, d_tmp,
            M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
    } else {
        const int m_blks1 = (M + kLoraWmmaS1BM - 1) / kLoraWmmaS1BM;
        const dim3 grid1(static_cast<unsigned int>(m_blks1), static_cast<unsigned int>(r_blks1));
        if constexpr (!SingleSlot) {
            if (use_born) {
                if (use_born_u) {
                    runtime_lora_wmma_stage1_kernel<false, true, true><<<grid1, kLoraWmmaS1Threads, 0, stream>>>(
                        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                        M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
                } else {
                    runtime_lora_wmma_stage1_kernel<false, true, false><<<grid1, kLoraWmmaS1Threads, 0, stream>>>(
                        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                        M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
                }
                return;
            }
        }
        runtime_lora_wmma_stage1_kernel<SingleSlot, false, false><<<grid1, kLoraWmmaS1Threads, 0, stream>>>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
            M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
    }
}

template <bool SingleSlot, bool FuseClampedRelu2>
inline void launch_wmma_single_target(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    int y_stride,
    float clamp_scale,
    float* d_tmp,
    int tmp_stride_per_slot,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop)
{
    launch_wmma_stage1_single_target<SingleSlot>(
        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, M, in_dim,
        d_tmp, tmp_stride_per_slot, stream, d_row_phase_flags, d_early_stop);

    const LoraWmmaMultiTargetPack empty_pack{};
    const int o_blks2 = (out_dim + kLoraWmmaS2BN - 1) / kLoraWmmaS2BN;
    const int m_blks2 = (M + kLoraWmmaS2BM - 1) / kLoraWmmaS2BM;
    const dim3 grid2(static_cast<unsigned int>(o_blks2), static_cast<unsigned int>(m_blks2));
    runtime_lora_wmma_stage2_kernel<SingleSlot, FuseClampedRelu2, false><<<grid2, kLoraWmmaS2Threads, 0, stream>>>(
        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, empty_pack, d_tmp, y,
        M, out_dim, tmp_stride_per_slot, y_stride, clamp_scale, d_row_phase_flags, d_early_stop);
}
#endif // NEFON_LORA_HAS_GFX11_WMMA

template <int MTile, bool EnableVec4, bool PerRow = false>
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
    const bool use_born = lora_born_rule_enabled();
    const bool use_born_u = use_born && lora_born_rule_user_scale_norm_enabled();
    // Match the M>1 reduction width for mixed rows even though each tile holds one row.
    if constexpr (MTile == 1 && !PerRow) {
        if (in_dim >= 2048) {
            if (use_born) {
                if (use_born_u) {
                    runtime_lora_3slot_stage1_mtiled_shfl_kernel<kStage1ShflLargeThreads, 1, EnableVec4, true, true, PerRow>
                        <<<grid1, kStage1ShflLargeThreads, 0, stream>>>(
                            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                            M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
                } else {
                    runtime_lora_3slot_stage1_mtiled_shfl_kernel<kStage1ShflLargeThreads, 1, EnableVec4, true, false, PerRow>
                        <<<grid1, kStage1ShflLargeThreads, 0, stream>>>(
                            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                            M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
                }
            } else {
                runtime_lora_3slot_stage1_mtiled_shfl_kernel<kStage1ShflLargeThreads, 1, EnableVec4, false, false, PerRow>
                    <<<grid1, kStage1ShflLargeThreads, 0, stream>>>(
                        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                        M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
            }
            return;
        }
    }
    if (use_born) {
        if (use_born_u) {
            runtime_lora_3slot_stage1_mtiled_shfl_kernel<kStage1ShflThreads, MTile, EnableVec4, true, true, PerRow>
                <<<grid1, kStage1ShflThreads, 0, stream>>>(
                    d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                    M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
        } else {
            runtime_lora_3slot_stage1_mtiled_shfl_kernel<kStage1ShflThreads, MTile, EnableVec4, true, false, PerRow>
                <<<grid1, kStage1ShflThreads, 0, stream>>>(
                    d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                    M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
        }
    } else {
        runtime_lora_3slot_stage1_mtiled_shfl_kernel<kStage1ShflThreads, MTile, EnableVec4, false, false, PerRow>
            <<<grid1, kStage1ShflThreads, 0, stream>>>(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
    }
}

template <int BlockThreads, bool FuseClampedRelu2, bool PerRow = false>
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
    const int m_blocks2 = PerRow ? M : (M + kStage2MTile - 1) / kStage2MTile;
    const int o_blocks2 = (out_dim + BlockThreads - 1) / BlockThreads;
    const dim3 grid2(static_cast<unsigned int>(o_blocks2), static_cast<unsigned int>(m_blocks2));
    if (tmp_stride_per_slot <= kStage2BtFastSharedRank) {
        runtime_lora_3slot_stage2_mtiled_bt_kernel<BlockThreads, kStage2BtFastSharedRank, FuseClampedRelu2, PerRow>
            <<<grid2, BlockThreads, 0, stream>>>(
                d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y,
                M, out_dim, tmp_stride_per_slot, y_stride, clamp_scale, d_row_phase_flags, d_early_stop);
    } else {
        runtime_lora_3slot_stage2_mtiled_bt_kernel<BlockThreads, kMaxSharedRank, FuseClampedRelu2, PerRow>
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
#if NEFON_LORA_HAS_GFX11_WMMA
    if (lora_prefill_wmma_enabled() && M >= kLoraWmmaMinM) {
        launch_wmma_single_target<false, FuseClampedRelu2>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, y,
            M, in_dim, out_dim, y_stride, clamp_scale, d_tmp, tmp_stride_per_slot,
            stream, d_row_phase_flags, d_early_stop);
        return;
    }
#endif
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
#if NEFON_LORA_HAS_GFX11_WMMA
        if (lora_prefill_wmma_enabled() && M >= kLoraWmmaMinM) {
            launch_wmma_single_target<true, false>(
                d_slots, nullptr, d_table_ptr, slot, x, y,
                M, in_dim, out_dim, y_stride, 0.0f, tmp, tmp_stride,
                stream, d_row_think_flags, d_early_stop);
            return;
        }
#endif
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

void launch_nemochonk_row_lora(
    const RuntimeLoRASlotDesc* fixed0, const RuntimeLoRASlotDesc* fixed1,
    const RuntimeLoRASlotDesc* const* rows, int slot, const float* x, float* y,
    int M, int in_dim, int out_dim, float* tmp, int stride, cudaStream_t stream,
    int y_stride, const uint8_t* phases)
{
    // One row per tile keeps both factors and Born normalization local to the row.
    if (lora_vec4_enabled()) {
        launch_3slot_stage1_for_tile<1, true, true>(
            fixed0, fixed1, rows, slot, x, tmp, M, in_dim, stride, stream, phases, nullptr);
    } else {
        launch_3slot_stage1_for_tile<1, false, true>(
            fixed0, fixed1, rows, slot, x, tmp, M, in_dim, stride, stream, phases, nullptr);
    }
    launch_3slot_stage2_for_threads<kStage2BtDecodeThreads, false, true>(
        fixed0, fixed1, rows, slot, tmp, y, M, out_dim, stride, y_stride, 0.f, stream, phases, nullptr);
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

// 3-slot LoRA for w1 fused with the w2 input rotation (forward-declared in nemochonk_engine.cu).
//   a1_rot = FP16(WHT128(clamped_relu2(y + LoRA(x)) * w2_suh))
// With keep_act, y also receives the FP32 activation (needed when w2 has its own LoRA); otherwise y is
// only read. d_tmp, y and a1_rot must not overlap. Returns false, with nothing launched, when the WMMA
// path does not apply.
// Wave-58 Patch 5: Decode (1 <= M < 16) fused 3-slot LoRA + ClampedReLU2 + WHT-128 -> FP16.
// 1 Wave32 per (WHT-128 block, row): 0 CTA barriers, 0 spills, coalesced uint2 BF16 loads.
template <bool WRITE_ACT, int MaxShRank>
__global__ __launch_bounds__(32)
void runtime_lora_3slot_stage2_decode_relu2_wht128_kernel(
    const RuntimeLoRASlotDesc* __restrict__ d_slot0_table,
    const RuntimeLoRASlotDesc* __restrict__ d_slot1_table,
    const RuntimeLoRASlotDesc* const* __restrict__ d_slot2_ptr,
    int slot_idx,
    const float* __restrict__ d_tmp,
    float* __restrict__ y_io,
    const half* __restrict__ w2_suh,
    half* __restrict__ a1_rot,
    int M,
    int out_dim,
    int tmp_stride_per_slot,
    float clamp_scale,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    const int bn = static_cast<int>(blockIdx.x) * kLoraWhtBN;
    const int m  = static_cast<int>(blockIdx.y);
    if (m >= M || bn >= out_dim) return;

    const int lane_id = static_cast<int>(threadIdx.x);
    const int col4    = lane_id << 2;
    const int o       = bn + col4;
    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const size_t off = static_cast<size_t>(m) * out_dim_sz + static_cast<size_t>(o);
    const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);

    const RuntimeLoRASlotDesc* const tbl[kNumLoraSlots] = {
        d_slot0_table, d_slot1_table, (d_slot2_ptr != nullptr) ? *d_slot2_ptr : nullptr};

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    __shared__ float sh_h[MaxShRank];

    #pragma unroll
    for (int s = 0; s < kNumLoraSlots; ++s) {
        if (tbl[s] == nullptr) continue;
        const RuntimeLoRASlotDesc d = tbl[s][slot_idx];
        if (d.rank <= 0 || d.scale == 0.0f || d.a == nullptr || d.b == nullptr ||
            (d.out_dim > 0 && d.out_dim != out_dim)) {
            continue;
        }
        if (!lora_phase_row_active(d.phase_gate, d_row_phase_flags, m)) continue;

        const float* h_row = d_tmp + static_cast<size_t>(s) * plane +
                             static_cast<size_t>(m) * static_cast<size_t>(tmp_stride_per_slot);
        const int r_lim = min(d.rank, MaxShRank);
        for (int r = lane_id; r < r_lim; r += 32) {
            sh_h[r] = h_row[r];
        }
        __syncwarp();

        const bool b_algn8 = ((reinterpret_cast<uintptr_t>(d.b) & 7u) == 0u);
        for (int r = 0; r < r_lim; ++r) {
            const float h = sh_h[r];
            const __nv_bfloat16* br = d.b + static_cast<size_t>(r) * out_dim_sz + static_cast<size_t>(o);
            if (b_algn8) {
                const uint2 bv = *reinterpret_cast<const uint2*>(br);
                const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
                const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
                acc0 = fmaf(b01.x, h, acc0);
                acc1 = fmaf(b01.y, h, acc1);
                acc2 = fmaf(b23.x, h, acc2);
                acc3 = fmaf(b23.y, h, acc3);
            } else {
                acc0 = fmaf(__bfloat162float(br[0]), h, acc0);
                acc1 = fmaf(__bfloat162float(br[1]), h, acc1);
                acc2 = fmaf(__bfloat162float(br[2]), h, acc2);
                acc3 = fmaf(__bfloat162float(br[3]), h, acc3);
            }
        }
        for (int r = r_lim; r < d.rank; ++r) {
            const float h = h_row[r];
            const __nv_bfloat16* br = d.b + static_cast<size_t>(r) * out_dim_sz + static_cast<size_t>(o);
            acc0 = fmaf(__bfloat162float(br[0]), h, acc0);
            acc1 = fmaf(__bfloat162float(br[1]), h, acc1);
            acc2 = fmaf(__bfloat162float(br[2]), h, acc2);
            acc3 = fmaf(__bfloat162float(br[3]), h, acc3);
        }
        __syncwarp();
    }

    const float4 yf = *reinterpret_cast<const float4*>(y_io + off);
    const float a0 = lora_clamped_relu2_scalar(yf.x + acc0, clamp_scale);
    const float a1 = lora_clamped_relu2_scalar(yf.y + acc1, clamp_scale);
    const float a2 = lora_clamped_relu2_scalar(yf.z + acc2, clamp_scale);
    const float a3 = lora_clamped_relu2_scalar(yf.w + acc3, clamp_scale);
    if constexpr (WRITE_ACT) {
        *reinterpret_cast<float4*>(y_io + off) = make_float4(a0, a1, a2, a3);
    }

    constexpr float kWht128RScale = 0.08838834764831845f;
    const uint2 uv = __ldg(reinterpret_cast<const uint2*>(w2_suh + o));
    const float2 u01 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
    const float2 u23 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
    float v0 = a0 * (u01.x * kWht128RScale);
    float v1 = a1 * (u01.y * kWht128RScale);
    float v2 = a2 * (u23.x * kWht128RScale);
    float v3 = a3 * (u23.y * kWht128RScale);
    lora_wht128_warp_f32_unscaled(v0, v1, v2, v3, lane_id);
    *reinterpret_cast<uint2*>(a1_rot + off) = make_uint2(
        lora_f32x2_to_f16x2_bits(v0, v1),
        lora_f32x2_to_f16x2_bits(v2, v3));
}

// Additive NEFON_LORA_AUTO_INT8 single-slot Stage 1 (char4 loads) + Stage 2 (b_sc_eff folded into sh_h).
// W60A: both stages honour the nullable group scales of RuntimeLoRAInt8SlotDesc (a_gsc along in_dim, b_gsc along
// out_dim). With both null/0 every statement below is the per-rank path (the 1.0f factors are exact).

// Group-scale indexing helpers. Power-of-two widths (128) use a shift, anything else a division.
__device__ __forceinline__ int i8_group_shift(int group) noexcept {
    return ((group > 0) && ((group & (group - 1)) == 0))
        ? (31 - __clz(static_cast<unsigned int>(group))) : -1;
}
__device__ __forceinline__ int i8_group_index(int i, int group, int shift) noexcept {
    return (shift >= 0) ? (i >> shift) : (i / group);
}
__device__ __forceinline__ int i8_group_count(int dim, int group) noexcept {
    return (dim + group - 1) / group;
}

__global__ __launch_bounds__(256)
void runtime_lora_i8_stage1_kernel(
    const RuntimeLoRAInt8SlotDesc* __restrict__ d_slots,
    int slot_idx,
    const float* __restrict__ x,
    float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int tmp_stride,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    const int m = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (m >= M || d_slots == nullptr) return;
    const RuntimeLoRAInt8SlotDesc d = d_slots[slot_idx];
    if (r >= d.rank || d.rank <= 0 || d.a_i8 == nullptr || d.a_sc == nullptr ||
        (d.in_dim > 0 && d.in_dim != in_dim)) {
        return;
    }
    if (!lora_phase_row_active(d.phase_gate, d_row_phase_flags, m)) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(in_dim);
    const int8_t* ar = d.a_i8 + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
    const bool v4 = ((in_dim & 3) == 0) &&
                    ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(ar) & 3u) == 0u);
    const bool a_grp = (d.a_gsc != nullptr) && (d.a_group > 0);
    const float* a_gsc = a_grp
        ? (d.a_gsc + static_cast<size_t>(r) * static_cast<size_t>(i8_group_count(in_dim, d.a_group))) : nullptr;
    const int a_shift = i8_group_shift(d.a_group);
    float acc = 0.0f;
    if (v4) {
        const int n4 = in_dim >> 2;
        const char4* a4 = reinterpret_cast<const char4*>(ar);
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = tid; i < n4; i += 256) {
            const char4 av = a4[i];
            const float4 xv = x4[i];
            if (a_grp) {
                const float gs = a_gsc[i8_group_index(i << 2, d.a_group, a_shift)];
                acc = fmaf(static_cast<float>(av.x), xv.x * gs, acc);
                acc = fmaf(static_cast<float>(av.y), xv.y * gs, acc);
                acc = fmaf(static_cast<float>(av.z), xv.z * gs, acc);
                acc = fmaf(static_cast<float>(av.w), xv.w * gs, acc);
            } else {
                acc = fmaf(static_cast<float>(av.x), xv.x, acc);
                acc = fmaf(static_cast<float>(av.y), xv.y, acc);
                acc = fmaf(static_cast<float>(av.z), xv.z, acc);
                acc = fmaf(static_cast<float>(av.w), xv.w, acc);
            }
        }
    } else {
        for (int i = tid; i < in_dim; i += 256) {
            const float xv = a_grp ? xr[i] * a_gsc[i8_group_index(i, d.a_group, a_shift)] : xr[i];
            acc = fmaf(static_cast<float>(ar[i]), xv, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        d_tmp[static_cast<size_t>(m) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r)] =
            a_grp ? tot : tot * d.a_sc[r];   // group mode: the scales are already inside the sum
    }
}

template <int MaxShRank>
__global__ __launch_bounds__(256)
void runtime_lora_i8_stage2_kernel(
    const RuntimeLoRAInt8SlotDesc* __restrict__ d_slots,
    int slot_idx,
    const float* __restrict__ d_tmp,
    float* __restrict__ y,
    int M,
    int out_dim,
    int tmp_stride,
    int y_stride,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    const int m = static_cast<int>(blockIdx.y);
    const int o = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (m >= M || d_slots == nullptr) return;
    const RuntimeLoRAInt8SlotDesc d = d_slots[slot_idx];
    if (d.rank <= 0 || d.b_i8 == nullptr || d.b_sc_eff == nullptr ||
        (d.out_dim > 0 && d.out_dim != out_dim)) {
        return;
    }
    if (!lora_phase_row_active(d.phase_gate, d_row_phase_flags, m)) return;

    __shared__ float sh_h[MaxShRank];
    const float* h_row = d_tmp + static_cast<size_t>(m) * static_cast<size_t>(tmp_stride);
    const int r_lim = min(d.rank, MaxShRank);
    // Fold b_sc_eff[r] once per rank in LDS -> 0 extra inner-loop FLOPs.
    for (int r = static_cast<int>(threadIdx.x); r < r_lim; r += 256) {
        sh_h[r] = h_row[r] * d.b_sc_eff[r];
    }
    __syncthreads();
    if (o >= out_dim) return;

    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const int8_t* b_col = d.b_i8 + static_cast<size_t>(o);
    // W60A: b_gsc[r * n_groups + o / b_group] is the B quantization scale of this (rank, output group).
    const bool b_grp = (d.b_gsc != nullptr) && (d.b_group > 0);
    const int b_ng = b_grp ? i8_group_count(out_dim, d.b_group) : 0;
    const float* b_g = b_grp
        ? (d.b_gsc + static_cast<size_t>(i8_group_index(o, d.b_group, i8_group_shift(d.b_group)))) : nullptr;
    float acc = 0.0f;
    for (int r = 0; r < r_lim; ++r) {
        const float g = b_grp ? b_g[static_cast<size_t>(r) * static_cast<size_t>(b_ng)] : 1.0f;
        acc = fmaf(static_cast<float>(b_col[static_cast<size_t>(r) * out_dim_sz]) * g, sh_h[r], acc);
    }
    for (int r = r_lim; r < d.rank; ++r) {
        const float g = b_grp ? b_g[static_cast<size_t>(r) * static_cast<size_t>(b_ng)] : 1.0f;
        acc = fmaf(static_cast<float>(b_col[static_cast<size_t>(r) * out_dim_sz]) * g,
                   h_row[r] * d.b_sc_eff[r], acc);
    }
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    y[static_cast<size_t>(m) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] += acc;
}

bool launch_nemochonk_runtime_lora_3slot_clamped_relu2_wht128_f16(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int slot_idx,
    const float* x,
    float* y,
    const half* w2_suh,
    half* a1_rot,
    int M,
    int in_dim,
    int out_dim,
    float clamp_scale,
    bool keep_act,
    float* d_tmp,
    int tmp_stride_per_slot,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags)
{
#if NEFON_LORA_HAS_GFX11_WMMA
    if (!lora_fused_multislot_enabled() ||
        !lora_coalesced_mtiled_enabled() || !lora_fused_clamped_relu2_enabled()) {
        return false;
    }
    if ((!d_slot0_table && !d_slot1_table && !d_slot2_ptr) || slot_idx < 0 ||
        !x || !y || !w2_suh || !a1_rot || !d_tmp || M <= 0 || in_dim <= 0 ||
        out_dim <= 0 || (out_dim % kLoraWhtBN) != 0 || tmp_stride_per_slot <= 0 ||
        (reinterpret_cast<uintptr_t>(y) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w2_suh) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(a1_rot) & 7u) != 0u) {
        return false;
    }
    // Wave-58 Patch 5: decode (1 <= M < 16) fused LoRA + ClampedReLU2 + WHT-128 -> FP16.
    if (M < kLoraWmmaMinM) {
        if (lora_vec4_enabled()) {
            if (M == 1) {
                launch_3slot_stage1_for_tile<1, true>(
                    d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                    M, in_dim, tmp_stride_per_slot, stream, d_row_phase_flags, nullptr);
            } else {
                launch_3slot_stage1_for_tile<kStage1ShflMTile, true>(
                    d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                    M, in_dim, tmp_stride_per_slot, stream, d_row_phase_flags, nullptr);
            }
        } else {
            if (M == 1) {
                launch_3slot_stage1_for_tile<1, false>(
                    d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                    M, in_dim, tmp_stride_per_slot, stream, d_row_phase_flags, nullptr);
            } else {
                launch_3slot_stage1_for_tile<kStage1ShflMTile, false>(
                    d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, d_tmp,
                    M, in_dim, tmp_stride_per_slot, stream, d_row_phase_flags, nullptr);
            }
        }
        const dim3 grid_dec(static_cast<unsigned int>(out_dim / kLoraWhtBN), static_cast<unsigned int>(M));
        if (tmp_stride_per_slot <= kStage2BtFastSharedRank) {
            if (keep_act) {
                runtime_lora_3slot_stage2_decode_relu2_wht128_kernel<true, kStage2BtFastSharedRank>
                    <<<grid_dec, 32, 0, stream>>>(
                        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y, w2_suh, a1_rot,
                        M, out_dim, tmp_stride_per_slot, clamp_scale, d_row_phase_flags);
            } else {
                runtime_lora_3slot_stage2_decode_relu2_wht128_kernel<false, kStage2BtFastSharedRank>
                    <<<grid_dec, 32, 0, stream>>>(
                        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y, w2_suh, a1_rot,
                        M, out_dim, tmp_stride_per_slot, clamp_scale, d_row_phase_flags);
            }
        } else {
            if (keep_act) {
                runtime_lora_3slot_stage2_decode_relu2_wht128_kernel<true, kMaxSharedRank>
                    <<<grid_dec, 32, 0, stream>>>(
                        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y, w2_suh, a1_rot,
                        M, out_dim, tmp_stride_per_slot, clamp_scale, d_row_phase_flags);
            } else {
                runtime_lora_3slot_stage2_decode_relu2_wht128_kernel<false, kMaxSharedRank>
                    <<<grid_dec, 32, 0, stream>>>(
                        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y, w2_suh, a1_rot,
                        M, out_dim, tmp_stride_per_slot, clamp_scale, d_row_phase_flags);
            }
        }
        return true;
    }
    if (!lora_prefill_wmma_enabled()) {
        return false;
    }
    launch_wmma_stage1_single_target<false>(
        d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, x, M, in_dim,
        d_tmp, tmp_stride_per_slot, stream, d_row_phase_flags, nullptr);
    const dim3 grid(static_cast<unsigned int>(out_dim / kLoraWhtBN),
                    static_cast<unsigned int>((M + kLoraWmmaS2BM - 1) / kLoraWmmaS2BM));
    if (keep_act) {
        runtime_lora_wmma_stage2_relu2_wht128_kernel<true><<<grid, kLoraWhtThreads, 0, stream>>>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y, w2_suh, a1_rot,
            M, out_dim, tmp_stride_per_slot, clamp_scale, d_row_phase_flags);
    } else {
        runtime_lora_wmma_stage2_relu2_wht128_kernel<false><<<grid, kLoraWhtThreads, 0, stream>>>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, slot_idx, d_tmp, y, w2_suh, a1_rot,
            M, out_dim, tmp_stride_per_slot, clamp_scale, d_row_phase_flags);
    }
    return true;
#else
    (void)d_slot0_table; (void)d_slot1_table; (void)d_slot2_ptr; (void)slot_idx; (void)x; (void)y;
    (void)w2_suh; (void)a1_rot; (void)M; (void)in_dim; (void)out_dim; (void)clamp_scale; (void)keep_act;
    (void)d_tmp; (void)tmp_stride_per_slot; (void)stream; (void)d_row_phase_flags;
    return false;
#endif
}

// W59B: M-tiled prefill path for the single-slot INT8 LoRA (M >= kI8TiledMinM, tmp_stride <= kI8TileRank). The
// scalar kernels above launch one block per (token, rank) dot product, which at M = 2048 is tens of thousands of
// tiny blocks per target. Here one block owns a 32-token tile and reduces every rank of the target against it:
// x is read once per target (LDS-staged in 256-wide chunks, stored token-major so warp lanes read conflict-free),
// and stage 2 stages the scaled h tile once and reuses it for 256 output columns. Identical math to the scalar
// kernels; only the traversal order differs.
constexpr int kI8TiledMinM    = 16;
constexpr int kI8TileM        = 32;   // tokens per block
constexpr int kI8TileK        = 128;  // in_dim chunk staged in LDS (matches Group-128!)
constexpr int kI8TileStride   = kI8TileM + 1;  // +1 pad -> 0 LDS bank conflicts on both R and W (16.5 KiB)
constexpr int kI8TileRank     = 64;   // ranks reduced per block; warp w owns ranks w, w+8, ..., w+56
constexpr int kI8RanksPerWarp = kI8TileRank / 8;

__global__ __launch_bounds__(256)
void runtime_lora_i8_stage1_tiled_kernel(
    const RuntimeLoRAInt8SlotDesc* __restrict__ d_slots,
    int slot_idx,
    const float* __restrict__ x,
    float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int tmp_stride,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    extern __shared__ float sh_x[];                     // [kI8TileK][kI8TileStride]
    if (d_slots == nullptr) return;
    const RuntimeLoRAInt8SlotDesc d = d_slots[slot_idx];
    if (d.rank <= 0 || d.rank > kI8TileRank || d.a_i8 == nullptr || d.a_sc == nullptr ||
        (d.in_dim > 0 && d.in_dim != in_dim)) {
        return;
    }
    const int m0 = static_cast<int>(blockIdx.x) * kI8TileM;
    if (m0 >= M) return;
    const int rows = min(kI8TileM, M - m0);
    const int tid = static_cast<int>(threadIdx.x);
    const int row = tid & (kI8TileM - 1);               // lane -> token row (read) / k offset (stage)
    const int warp = tid >> 5;                          // warp -> rank group (read) / row group (stage)
    const int n_own = min(kI8RanksPerWarp, (d.rank - warp + 7) >> 3);   // ranks warp, warp+8, ... below d.rank
    // W60A: per-rank group scales along in_dim (nullable).
    const bool a_grp = (d.a_gsc != nullptr) && (d.a_group > 0);
    const int a_ng = a_grp ? i8_group_count(in_dim, d.a_group) : 0;
    const int a_shift = i8_group_shift(d.a_group);
    const bool a_v4 = ((in_dim & 3) == 0) && ((reinterpret_cast<uintptr_t>(d.a_i8) & 3u) == 0u);
    float acc[kI8RanksPerWarp];
    #pragma unroll
    for (int j = 0; j < kI8RanksPerWarp; ++j) acc[j] = 0.0f;
    const int n_chunks = (in_dim + kI8TileK - 1) / kI8TileK;
    for (int kc = 0; kc < n_chunks; ++kc) {
        const int k0 = kc * kI8TileK;
        const int klim = min(kI8TileK, in_dim - k0);
        // W62: coalesced contiguous reads across lanes (k-contiguous), +1 LDS pad -> 0 bank conflicts on R & W.
        for (int rr = warp; rr < kI8TileM; rr += 8) {
            const bool row_ok = (rr < rows);
            const float* x_row = row_ok
                ? (x + static_cast<size_t>(m0 + rr) * static_cast<size_t>(in_dim) + static_cast<size_t>(k0))
                : nullptr;
            #pragma unroll
            for (int kk_base = 0; kk_base < kI8TileK; kk_base += 32) {
                const int kk = kk_base + row;
                sh_x[kk * kI8TileStride + rr] = (row_ok && kk < klim) ? x_row[kk] : 0.0f;
            }
        }
        __syncthreads();
        for (int j = 0; j < n_own; ++j) {
            const int r = warp + 8 * j;
            const int8_t* a_row = d.a_i8 + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
            float acc_j = acc[j];
            if (a_grp) {
                // W62: hoist group scale load out of the inner kk loop (1 load per group, char4 packed A loads).
                const float* g_row = d.a_gsc + static_cast<size_t>(r) * static_cast<size_t>(a_ng);
                int kk = 0;
                while (kk < klim) {
                    const int g_idx = i8_group_index(k0 + kk, d.a_group, a_shift);
                    const int kk_end = min(klim, (g_idx + 1) * d.a_group - k0);
                    const float gs = g_row[g_idx];
                    float acc_g = 0.0f;
                    if (a_v4 && ((kk & 3) == 0)) {
                        const int kk_v4_end = kk + ((kk_end - kk) & ~3);
                        for (; kk < kk_v4_end; kk += 4) {
                            const uint32_t pk = static_cast<uint32_t>(
                                *reinterpret_cast<const int32_t*>(a_row + k0 + kk));
                            acc_g = fmaf(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)),
                                         sh_x[(kk + 0) * kI8TileStride + row], acc_g);
                            acc_g = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)),
                                         sh_x[(kk + 1) * kI8TileStride + row], acc_g);
                            acc_g = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)),
                                         sh_x[(kk + 2) * kI8TileStride + row], acc_g);
                            acc_g = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)),
                                         sh_x[(kk + 3) * kI8TileStride + row], acc_g);
                        }
                    }
                    for (; kk < kk_end; ++kk) {
                        acc_g = fmaf(static_cast<float>(a_row[k0 + kk]),
                                     sh_x[kk * kI8TileStride + row], acc_g);
                    }
                    acc_j = fmaf(acc_g, gs, acc_j);
                }
            } else {
                int kk = 0;
                if (a_v4) {
                    const int kk_v4_end = klim & ~3;
                    for (; kk < kk_v4_end; kk += 4) {
                        const uint32_t pk = static_cast<uint32_t>(
                            *reinterpret_cast<const int32_t*>(a_row + k0 + kk));
                        acc_j = fmaf(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)),
                                     sh_x[(kk + 0) * kI8TileStride + row], acc_j);
                        acc_j = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)),
                                     sh_x[(kk + 1) * kI8TileStride + row], acc_j);
                        acc_j = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)),
                                     sh_x[(kk + 2) * kI8TileStride + row], acc_j);
                        acc_j = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)),
                                     sh_x[(kk + 3) * kI8TileStride + row], acc_j);
                    }
                }
                for (; kk < klim; ++kk) {
                    acc_j = fmaf(static_cast<float>(a_row[k0 + kk]),
                                 sh_x[kk * kI8TileStride + row], acc_j);
                }
            }
            acc[j] = acc_j;
        }
        __syncthreads();
    }
    if (row >= rows) return;
    const int m = m0 + row;
    if (!lora_phase_row_active(d.phase_gate, d_row_phase_flags, m)) return;
    float* h_row = d_tmp + static_cast<size_t>(m) * static_cast<size_t>(tmp_stride);
    for (int j = 0; j < n_own; ++j) {
        const int r = warp + 8 * j;
        h_row[r] = a_grp ? acc[j] : acc[j] * d.a_sc[r];   // group mode: scales are already inside the sum
    }
}

// W62: Vectorized INT8 Stage 2 (32 rows x 128 cols/block, 4 cols/lane int32_t B loads + float4 y RMW,
// k-outer/rr-inner 4x4 register tile -> 16 VGPRs vs 32 and 4x fewer B/b_gsc loads per output).
__global__ __launch_bounds__(256)
void runtime_lora_i8_stage2_tiled_vec4_kernel(
    const RuntimeLoRAInt8SlotDesc* __restrict__ d_slots,
    int slot_idx,
    const float* __restrict__ d_tmp,
    float* __restrict__ y,
    int M,
    int out_dim,
    int tmp_stride,
    int y_stride,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    __shared__ float sh_h[kI8TileM][kI8TileRank];
    __shared__ uint8_t sh_active[kI8TileM];
    if (d_slots == nullptr) return;
    const RuntimeLoRAInt8SlotDesc d = d_slots[slot_idx];
    if (d.rank <= 0 || d.rank > kI8TileRank || d.b_i8 == nullptr || d.b_sc_eff == nullptr ||
        (d.out_dim > 0 && d.out_dim != out_dim)) {
        return;
    }
    const int m0 = static_cast<int>(blockIdx.y) * kI8TileM;
    if (m0 >= M) return;
    const int rows = min(kI8TileM, M - m0);
    const int tid = static_cast<int>(threadIdx.x);
    for (int r = tid; r < kI8TileM; r += 256) {
        sh_active[r] = (r < rows && lora_phase_row_active(d.phase_gate, d_row_phase_flags, m0 + r)) ? 1u : 0u;
    }
    __syncthreads();
    for (int i = tid; i < kI8TileM * d.rank; i += 256) {
        const int r = i / d.rank;
        const int k = i - r * d.rank;
        sh_h[r][k] = sh_active[r]
            ? d_tmp[static_cast<size_t>(m0 + r) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(k)] * d.b_sc_eff[k]
            : 0.0f;
    }
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int o0 = static_cast<int>(blockIdx.x) * kLoraWhtBN + (lane << 2);
    if (o0 >= out_dim) return;
    const int r0 = warp << 2;
    if (r0 >= rows) return;
    const int r_lim = min(4, rows - r0);
    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const size_t eff_stride_sz = static_cast<size_t>((y_stride > 0) ? y_stride : out_dim);
    const bool b_grp = (d.b_gsc != nullptr) && (d.b_group > 0);
    const int b_ng = b_grp ? i8_group_count(out_dim, d.b_group) : 0;
    const int b_shift = i8_group_shift(d.b_group);
    const bool b_v4_ok = ((reinterpret_cast<uintptr_t>(d.b_i8) & 3u) == 0u) &&
                         (!b_grp || ((d.b_group & 3) == 0));
    float a[4][4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        a[rr][0] = 0.0f; a[rr][1] = 0.0f; a[rr][2] = 0.0f; a[rr][3] = 0.0f;
    }
    if (b_v4_ok) {
        const float* b_g = b_grp
            ? (d.b_gsc + static_cast<size_t>(i8_group_index(o0, d.b_group, b_shift)))
            : nullptr;
        for (int k = 0; k < d.rank; ++k) {
            const uint32_t pk = static_cast<uint32_t>(*reinterpret_cast<const int32_t*>(
                d.b_i8 + static_cast<size_t>(k) * out_dim_sz + static_cast<size_t>(o0)));
            const float g = b_grp ? b_g[static_cast<size_t>(k) * static_cast<size_t>(b_ng)] : 1.0f;
            const float b0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * g;
            const float b1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * g;
            const float b2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * g;
            const float b3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)) * g;
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float hv = sh_h[r0 + rr][k];
                a[rr][0] = fmaf(b0, hv, a[rr][0]);
                a[rr][1] = fmaf(b1, hv, a[rr][1]);
                a[rr][2] = fmaf(b2, hv, a[rr][2]);
                a[rr][3] = fmaf(b3, hv, a[rr][3]);
            }
        }
    } else {
        const int g0 = b_grp ? i8_group_index(o0 + 0, d.b_group, b_shift) : 0;
        const int g1 = b_grp ? i8_group_index(o0 + 1, d.b_group, b_shift) : 0;
        const int g2 = b_grp ? i8_group_index(o0 + 2, d.b_group, b_shift) : 0;
        const int g3 = b_grp ? i8_group_index(o0 + 3, d.b_group, b_shift) : 0;
        for (int k = 0; k < d.rank; ++k) {
            const int8_t* brow = d.b_i8 + static_cast<size_t>(k) * out_dim_sz + static_cast<size_t>(o0);
            const float* grow = b_grp ? (d.b_gsc + static_cast<size_t>(k) * static_cast<size_t>(b_ng)) : nullptr;
            const float b0 = static_cast<float>(brow[0]) * (b_grp ? grow[g0] : 1.0f);
            const float b1 = static_cast<float>(brow[1]) * (b_grp ? grow[g1] : 1.0f);
            const float b2 = static_cast<float>(brow[2]) * (b_grp ? grow[g2] : 1.0f);
            const float b3 = static_cast<float>(brow[3]) * (b_grp ? grow[g3] : 1.0f);
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float hv = sh_h[r0 + rr][k];
                a[rr][0] = fmaf(b0, hv, a[rr][0]);
                a[rr][1] = fmaf(b1, hv, a[rr][1]);
                a[rr][2] = fmaf(b2, hv, a[rr][2]);
                a[rr][3] = fmaf(b3, hv, a[rr][3]);
            }
        }
    }
    for (int rr = 0; rr < r_lim; ++rr) {
        if (!sh_active[r0 + rr]) continue;
        float* yp = y + static_cast<size_t>(m0 + r0 + rr) * eff_stride_sz + static_cast<size_t>(o0);
        const float4 yv = *reinterpret_cast<const float4*>(yp);
        *reinterpret_cast<float4*>(yp) = make_float4(
            yv.x + a[rr][0], yv.y + a[rr][1], yv.z + a[rr][2], yv.w + a[rr][3]);
    }
}

__global__ __launch_bounds__(256)
void runtime_lora_i8_stage2_tiled_kernel(
    const RuntimeLoRAInt8SlotDesc* __restrict__ d_slots,
    int slot_idx,
    const float* __restrict__ d_tmp,
    float* __restrict__ y,
    int M,
    int out_dim,
    int tmp_stride,
    int y_stride,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    __shared__ float sh_h[kI8TileM][kI8TileRank];
    __shared__ uint8_t sh_active[kI8TileM];
    if (d_slots == nullptr) return;
    const RuntimeLoRAInt8SlotDesc d = d_slots[slot_idx];
    if (d.rank <= 0 || d.rank > kI8TileRank || d.b_i8 == nullptr || d.b_sc_eff == nullptr ||
        (d.out_dim > 0 && d.out_dim != out_dim)) {
        return;
    }
    const int m0 = static_cast<int>(blockIdx.y) * kI8TileM;
    if (m0 >= M) return;
    const int rows = min(kI8TileM, M - m0);
    const int tid = static_cast<int>(threadIdx.x);
    for (int r = tid; r < kI8TileM; r += 256) {
        sh_active[r] = (r < rows && lora_phase_row_active(d.phase_gate, d_row_phase_flags, m0 + r)) ? 1u : 0u;
    }
    __syncthreads();
    for (int i = tid; i < kI8TileM * d.rank; i += 256) {
        const int r = i / d.rank;
        const int k = i - r * d.rank;
        sh_h[r][k] = sh_active[r]
            ? d_tmp[static_cast<size_t>(m0 + r) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(k)] * d.b_sc_eff[k]
            : 0.0f;
    }
    __syncthreads();
    const int o = static_cast<int>(blockIdx.x) * 256 + tid;
    if (o >= out_dim) return;
    const int8_t* b_col = d.b_i8 + static_cast<size_t>(o);
    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    // W60A: one B group scale per (rank, output group); 1.0f, i.e. exact, while per-rank.
    const bool b_grp = (d.b_gsc != nullptr) && (d.b_group > 0);
    const int b_ng = b_grp ? i8_group_count(out_dim, d.b_group) : 0;
    const float* b_g = b_grp
        ? (d.b_gsc + static_cast<size_t>(i8_group_index(o, d.b_group, i8_group_shift(d.b_group)))) : nullptr;
    // rank-outer / row-inner: (b_q * group scale) is formed once per rank, not once per (row, rank); the
    // per-output accumulation order over k is unchanged.
    float acc[kI8TileM];
    #pragma unroll
    for (int r = 0; r < kI8TileM; ++r) acc[r] = 0.0f;
    for (int k = 0; k < d.rank; ++k) {
        const float bk = static_cast<float>(b_col[static_cast<size_t>(k) * out_dim_sz]) *
                         (b_grp ? b_g[static_cast<size_t>(k) * static_cast<size_t>(b_ng)] : 1.0f);
        for (int r = 0; r < rows; ++r) {
            acc[r] = fmaf(bk, sh_h[r][k], acc[r]);
        }
    }
    for (int r = 0; r < rows; ++r) {
        if (!sh_active[r]) continue;                    // inactive rows stay bit-exact untouched
        y[static_cast<size_t>(m0 + r) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] += acc[r];
    }
}

bool launch_nemochonk_runtime_lora_i8_add(
    const RuntimeLoRAInt8SlotDesc* d_slots,
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float* d_tmp,
    int tmp_stride,
    cudaStream_t stream,
    int y_stride,
    const uint8_t* d_row_phase_flags)
{
    if (!d_slots || slot_idx < 0 || !x || !y || !d_tmp ||
        M <= 0 || in_dim <= 0 || out_dim <= 0 || tmp_stride <= 0) {
        return false;
    }
    const unsigned int m_tiles = static_cast<unsigned int>((M + kI8TileM - 1) / kI8TileM);
    if (M >= kI8TiledMinM && tmp_stride <= kI8TileRank) {
        runtime_lora_i8_stage1_tiled_kernel<<<
            dim3(m_tiles), 256, kI8TileK * kI8TileStride * sizeof(float), stream>>>(
            d_slots, slot_idx, x, d_tmp, M, in_dim, tmp_stride, d_row_phase_flags);
        const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
        const bool s2_vec4 =
            ((out_dim & 3) == 0) && ((eff_stride & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u);
        if (s2_vec4) {
            runtime_lora_i8_stage2_tiled_vec4_kernel<<<
                dim3(static_cast<unsigned int>((out_dim + kLoraWhtBN - 1) / kLoraWhtBN), m_tiles),
                256, 0, stream>>>(
                d_slots, slot_idx, d_tmp, y, M, out_dim, tmp_stride, y_stride, d_row_phase_flags);
        } else {
            runtime_lora_i8_stage2_tiled_kernel<<<
                dim3(static_cast<unsigned int>((out_dim + 255) / 256), m_tiles),
                256, 0, stream>>>(
                d_slots, slot_idx, d_tmp, y, M, out_dim, tmp_stride, y_stride, d_row_phase_flags);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    const dim3 g1(static_cast<unsigned int>(M), static_cast<unsigned int>(tmp_stride));
    runtime_lora_i8_stage1_kernel<<<g1, 256, 0, stream>>>(
        d_slots, slot_idx, x, d_tmp, M, in_dim, tmp_stride, d_row_phase_flags);
    const dim3 g2(static_cast<unsigned int>((out_dim + 255) / 256), static_cast<unsigned int>(M));
    if (tmp_stride <= kStage2BtFastSharedRank) {
        runtime_lora_i8_stage2_kernel<kStage2BtFastSharedRank><<<g2, 256, 0, stream>>>(
            d_slots, slot_idx, d_tmp, y, M, out_dim, tmp_stride, y_stride, d_row_phase_flags);
    } else {
        runtime_lora_i8_stage2_kernel<kMaxSharedRank><<<g2, 256, 0, stream>>>(
            d_slots, slot_idx, d_tmp, y, M, out_dim, tmp_stride, y_stride, d_row_phase_flags);
    }
    return cudaGetLastError() == cudaSuccess;
}

// W60A: fused INT8 twin of runtime_lora_wmma_stage2_relu2_wht128_kernel for ONE INT8 slot.
//   act[m, o] = clamped_relu2(y_io[m, o] + sum_r B_q[r, o] * (h[m, r] * b_sc_eff[r]) [* b_gsc[r, o / b_group]])
//   y_io[m, o] <- act[m, o];      a1_rot[m, o] = FP16(WHT128 over 128-column blocks of act * w2_suh)
// One block owns a 32-row x 128-column tile: the scaled h tile is staged once in LDS, each warp owns 4 rows and
// each lane 4 consecutive columns (one int32 B_q load per rank, hoisted across all 4 rows in W62), then the
// same warp-wide WHT-128 epilogue as the BF16 kernel. Rows the phase gate disables contribute exactly zero,
// so y_io only passes through clamped_relu2.
__global__ __launch_bounds__(256)
void runtime_lora_i8_stage2_relu2_wht128_kernel(
    const RuntimeLoRAInt8SlotDesc* __restrict__ d_slots,
    int slot_idx,
    const float* __restrict__ d_tmp,
    float* __restrict__ y_io,
    const half* __restrict__ w2_suh,
    half* __restrict__ a1_rot,
    int M,
    int out_dim,
    int tmp_stride,
    float clamp_scale,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    __shared__ float sh_h[kI8TileM][kI8TileRank];
    if (d_slots == nullptr) return;
    const RuntimeLoRAInt8SlotDesc d = d_slots[slot_idx];
    if (d.rank <= 0 || d.rank > kI8TileRank || d.b_i8 == nullptr || d.b_sc_eff == nullptr ||
        (d.out_dim > 0 && d.out_dim != out_dim) || (out_dim & (kLoraWhtBN - 1)) != 0) {
        return;
    }
    const int m0 = static_cast<int>(blockIdx.y) * kI8TileM;
    if (m0 >= M) return;
    const int bn = static_cast<int>(blockIdx.x) * kLoraWhtBN;
    const int rows = min(kI8TileM, M - m0);
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < kI8TileM * d.rank; i += 256) {
        const int r = i / d.rank;
        const int k = i - r * d.rank;
        const bool on = (r < rows) && lora_phase_row_active(d.phase_gate, d_row_phase_flags, m0 + r);
        sh_h[r][k] = on
            ? d_tmp[static_cast<size_t>(m0 + r) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(k)] *
                  d.b_sc_eff[k]
            : 0.0f;
    }
    __syncthreads();
    const bool b_grp = (d.b_gsc != nullptr) && (d.b_group > 0);
    const int b_ng = b_grp ? i8_group_count(out_dim, d.b_group) : 0;
    const int b_shift = i8_group_shift(d.b_group);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int o0 = bn + (lane << 2);                 // 4 consecutive columns per lane
    const int r0 = warp << 2;                        // 4 rows per warp
    if (r0 >= rows) return;                          // warp-uniform
    const int r_lim = min(4, rows - r0);
    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    constexpr float kWht128RScale = 0.08838834764831845f; // 1 / sqrt(128)
    const uint2 uv = __ldg(reinterpret_cast<const uint2*>(w2_suh + o0));
    const float2 u01 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
    const float2 u23 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
    const float suh_sc[4] = {u01.x * kWht128RScale, u01.y * kWht128RScale,
                             u23.x * kWht128RScale, u23.y * kWht128RScale};
    // W62: k-outer / rr-inner hoists B_q int32_t load + b_gsc load + int8->float unpack across all 4 rows (4x less traffic).
    float a[4][4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        a[rr][0] = 0.0f; a[rr][1] = 0.0f; a[rr][2] = 0.0f; a[rr][3] = 0.0f;
    }
    const bool b_grp_uniform4 = !b_grp || ((d.b_group & 3) == 0);
    if (b_grp_uniform4) {
        const float* b_g = b_grp
            ? (d.b_gsc + static_cast<size_t>(i8_group_index(o0, d.b_group, b_shift)))
            : nullptr;
        for (int k = 0; k < d.rank; ++k) {
            const uint32_t pk = static_cast<uint32_t>(*reinterpret_cast<const int32_t*>(
                d.b_i8 + static_cast<size_t>(k) * out_dim_sz + static_cast<size_t>(o0)));
            const float g = b_grp ? b_g[static_cast<size_t>(k) * static_cast<size_t>(b_ng)] : 1.0f;
            const float b0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * g;
            const float b1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * g;
            const float b2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * g;
            const float b3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)) * g;
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float hv = sh_h[r0 + rr][k];
                a[rr][0] = fmaf(b0, hv, a[rr][0]);
                a[rr][1] = fmaf(b1, hv, a[rr][1]);
                a[rr][2] = fmaf(b2, hv, a[rr][2]);
                a[rr][3] = fmaf(b3, hv, a[rr][3]);
            }
        }
    } else {
        const int g0 = i8_group_index(o0 + 0, d.b_group, b_shift);
        const int g1 = i8_group_index(o0 + 1, d.b_group, b_shift);
        const int g2 = i8_group_index(o0 + 2, d.b_group, b_shift);
        const int g3 = i8_group_index(o0 + 3, d.b_group, b_shift);
        for (int k = 0; k < d.rank; ++k) {
            const uint32_t pk = static_cast<uint32_t>(*reinterpret_cast<const int32_t*>(
                d.b_i8 + static_cast<size_t>(k) * out_dim_sz + static_cast<size_t>(o0)));
            const float* grow = d.b_gsc + static_cast<size_t>(k) * static_cast<size_t>(b_ng);
            const float b0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * grow[g0];
            const float b1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * grow[g1];
            const float b2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * grow[g2];
            const float b3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)) * grow[g3];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float hv = sh_h[r0 + rr][k];
                a[rr][0] = fmaf(b0, hv, a[rr][0]);
                a[rr][1] = fmaf(b1, hv, a[rr][1]);
                a[rr][2] = fmaf(b2, hv, a[rr][2]);
                a[rr][3] = fmaf(b3, hv, a[rr][3]);
            }
        }
    }
    for (int rr = 0; rr < r_lim; ++rr) {
        const size_t off = static_cast<size_t>(m0 + r0 + rr) * out_dim_sz + static_cast<size_t>(o0);
        const float4 yf = *reinterpret_cast<const float4*>(y_io + off);
        const float a0 = lora_clamped_relu2_inv(yf.x + a[rr][0], clamp_scale, inv_clamp);
        const float a1 = lora_clamped_relu2_inv(yf.y + a[rr][1], clamp_scale, inv_clamp);
        const float a2 = lora_clamped_relu2_inv(yf.z + a[rr][2], clamp_scale, inv_clamp);
        const float a3 = lora_clamped_relu2_inv(yf.w + a[rr][3], clamp_scale, inv_clamp);
        *reinterpret_cast<float4*>(y_io + off) = make_float4(a0, a1, a2, a3);
        float v0 = a0 * suh_sc[0];
        float v1 = a1 * suh_sc[1];
        float v2 = a2 * suh_sc[2];
        float v3 = a3 * suh_sc[3];
        lora_wht128_warp_f32_unscaled(v0, v1, v2, v3, lane);
        *reinterpret_cast<uint2*>(a1_rot + off) = make_uint2(
            lora_f32x2_to_f16x2_bits(v0, v1),
            lora_f32x2_to_f16x2_bits(v2, v3));
    }
}

bool launch_nemochonk_runtime_lora_i8_relu2_wht128(
    const RuntimeLoRAInt8SlotDesc* d_slots,
    int slot_idx,
    const float* x,
    float* y_io,
    const half* w2_suh,
    half* a1_rot,
    float* d_tmp,
    int M,
    int in_dim,
    int out_dim,
    float clamp_scale,
    int tmp_stride,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags)
{
    if (!d_slots || slot_idx < 0 || !x || !y_io || !w2_suh || !a1_rot || !d_tmp ||
        M <= 0 || in_dim <= 0 || out_dim <= 0 || tmp_stride <= 0 || tmp_stride > kI8TileRank ||
        (out_dim & (kLoraWhtBN - 1)) != 0 ||
        ((reinterpret_cast<uintptr_t>(y_io) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(a1_rot) | reinterpret_cast<uintptr_t>(w2_suh)) & 7u) != 0u) {
        return false;
    }
    const unsigned int m_tiles = static_cast<unsigned int>((M + kI8TileM - 1) / kI8TileM);
    if (M >= kI8TiledMinM) {
        runtime_lora_i8_stage1_tiled_kernel<<<
            dim3(m_tiles), 256, kI8TileK * kI8TileStride * sizeof(float), stream>>>(
            d_slots, slot_idx, x, d_tmp, M, in_dim, tmp_stride, d_row_phase_flags);
    } else {
        runtime_lora_i8_stage1_kernel<<<
            dim3(static_cast<unsigned int>(M), static_cast<unsigned int>(tmp_stride)), 256, 0, stream>>>(
            d_slots, slot_idx, x, d_tmp, M, in_dim, tmp_stride, d_row_phase_flags);
    }
    runtime_lora_i8_stage2_relu2_wht128_kernel<<<
        dim3(static_cast<unsigned int>(out_dim / kLoraWhtBN), m_tiles), 256, 0, stream>>>(
        d_slots, slot_idx, d_tmp, y_io, w2_suh, a1_rot, M, out_dim, tmp_stride, clamp_scale,
        d_row_phase_flags);
    return cudaGetLastError() == cudaSuccess;
}

// ============================================================================
// Wave-146-C (N96-H37B): 64-B Per-Row Mixed-Adapter INT8_PER_RANK +
// Disassembly-verified gfx1100 slc=1, glc=0, dlc=0 (CPOL=0b100) L2-only loads.
// ============================================================================
// Note on gfx1100 ISA (verified via ROCm clang 24.0.0git -S + llvm-objdump -d):
//   - __builtin_nontemporal_load emits `global_load_b32 ... slc dlc` (CPOL=0b101).
//   - Plain load emits                   `global_load_b32 ...`         (CPOL=0b000).
//   - glc load emits                     `global_load_b32 ... glc`     (CPOL=0b010).
//   - Explicit `off slc` emits           `global_load_b32 ... off slc` (CPOL=0b100: slc=1, glc=0, dlc=0).
// Word0 encoding for `global_load_b32 ... off slc`: 0xDC528000 (bit15=1, bit14=0, bit13=0).
// Word0 encoding for `global_load_i8  ... off slc`: 0xDC468000 (bit15=1, bit14=0, bit13=0).
template <typename T>
__device__ __forceinline__ T ld_weight_l2_only(const T* ptr) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if constexpr (sizeof(T) == 1) {
        int32_t raw = 0;
        __asm__ __volatile__(
            "global_load_i8 %0, %1, off slc"
            : "=v"(raw)
            : "v"(addr));
        const int8_t b = static_cast<int8_t>(raw);
        T out;
        __builtin_memcpy(&out, &b, sizeof(T));
        return out;
    } else if constexpr (sizeof(T) == 2) {
        uint32_t raw = 0;
        __asm__ __volatile__(
            "global_load_u16 %0, %1, off slc"
            : "=v"(raw)
            : "v"(addr));
        const uint16_t h = static_cast<uint16_t>(raw);
        T out;
        __builtin_memcpy(&out, &h, sizeof(T));
        return out;
    } else if constexpr (sizeof(T) == 4) {
        uint32_t raw = 0;
        __asm__ __volatile__(
            "global_load_b32 %0, %1, off slc"
            : "=v"(raw)
            : "v"(addr));
        T out;
        __builtin_memcpy(&out, &raw, sizeof(T));
        return out;
    } else if constexpr (sizeof(T) == 8) {
        uint64_t raw = 0;
        __asm__ __volatile__(
            "global_load_b64 %0, %1, off slc"
            : "=v"(raw)
            : "v"(addr));
        T out;
        __builtin_memcpy(&out, &raw, sizeof(T));
        return out;
    } else {
        return *ptr;
    }
#else
    return *ptr;
#endif
}

__global__ __launch_bounds__(256)
void runtime_lora_i8_per_row_l2_stage1_kernel(
    const B4PerRowLoRAInt8Table* __restrict__ d_row_table,
    int slot_idx,
    const float* __restrict__ x,
    float* __restrict__ d_tmp,
    int M,
    int in_dim,
    int tmp_stride,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    const int m = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (m >= M || m >= 8 || d_row_table == nullptr || slot_idx < 0) return;
    const RuntimeLoRAInt8SlotDesc* row_tbl = d_row_table->row_table[m];
    if (row_tbl == nullptr) return;  // parked / base-only row
    const RuntimeLoRAInt8SlotDesc d = row_tbl[slot_idx];
    if (r >= d.rank || d.rank <= 0 || d.a_i8 == nullptr || d.a_sc == nullptr ||
        (d.in_dim > 0 && d.in_dim != in_dim)) {
        return;
    }
    if (!lora_phase_row_active(d.phase_gate, d_row_phase_flags, m)) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(in_dim);
    const int8_t* ar = d.a_i8 + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
    const bool v4 = ((in_dim & 3) == 0) &&
                    ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(ar) & 3u) == 0u);
    const bool a_grp = (d.a_gsc != nullptr) && (d.a_group > 0);
    const float* a_gsc = a_grp
        ? (d.a_gsc + static_cast<size_t>(r) * static_cast<size_t>(i8_group_count(in_dim, d.a_group)))
        : nullptr;
    const int a_shift = i8_group_shift(d.a_group);
    float acc = 0.0f;
    if (v4) {
        const int n4 = in_dim >> 2;
        const uint32_t* a4 = reinterpret_cast<const uint32_t*>(ar);
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = tid; i < n4; i += 256) {
            const uint32_t pk = ld_weight_l2_only(a4 + i);
            const float4 xv = x4[i];
            const float a0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu));
            const float a1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu));
            const float a2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu));
            const float a3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu));
            if (a_grp) {
                const float gs = a_gsc[i8_group_index(i << 2, d.a_group, a_shift)];
                acc = fmaf(a0, xv.x * gs, acc);
                acc = fmaf(a1, xv.y * gs, acc);
                acc = fmaf(a2, xv.z * gs, acc);
                acc = fmaf(a3, xv.w * gs, acc);
            } else {
                acc = fmaf(a0, xv.x, acc);
                acc = fmaf(a1, xv.y, acc);
                acc = fmaf(a2, xv.z, acc);
                acc = fmaf(a3, xv.w, acc);
            }
        }
    } else {
        for (int i = tid; i < in_dim; i += 256) {
            const int8_t av = ld_weight_l2_only(ar + i);
            const float xv = a_grp ? xr[i] * a_gsc[i8_group_index(i, d.a_group, a_shift)] : xr[i];
            acc = fmaf(static_cast<float>(av), xv, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        d_tmp[static_cast<size_t>(m) * static_cast<size_t>(tmp_stride) + static_cast<size_t>(r)] =
            a_grp ? tot : tot * d.a_sc[r];
    }
}

template <int MaxShRank>
__global__ __launch_bounds__(256)
void runtime_lora_i8_per_row_l2_stage2_kernel(
    const B4PerRowLoRAInt8Table* __restrict__ d_row_table,
    int slot_idx,
    const float* __restrict__ d_tmp,
    float* __restrict__ y,
    int M,
    int out_dim,
    int tmp_stride,
    int y_stride,
    const uint8_t* __restrict__ d_row_phase_flags)
{
    const int m = static_cast<int>(blockIdx.y);
    const int o = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (m >= M || m >= 8 || d_row_table == nullptr || slot_idx < 0) return;
    const RuntimeLoRAInt8SlotDesc* row_tbl = d_row_table->row_table[m];
    if (row_tbl == nullptr) return;  // parked / base-only row
    const RuntimeLoRAInt8SlotDesc d = row_tbl[slot_idx];
    if (d.rank <= 0 || d.b_i8 == nullptr || d.b_sc_eff == nullptr ||
        (d.out_dim > 0 && d.out_dim != out_dim)) {
        return;
    }
    if (!lora_phase_row_active(d.phase_gate, d_row_phase_flags, m)) return;

    __shared__ float sh_h[MaxShRank];
    const float* h_row = d_tmp + static_cast<size_t>(m) * static_cast<size_t>(tmp_stride);
    const int r_lim = min(d.rank, MaxShRank);
    for (int r = static_cast<int>(threadIdx.x); r < r_lim; r += 256) {
        sh_h[r] = h_row[r] * d.b_sc_eff[r];
    }
    __syncthreads();
    if (o >= out_dim) return;

    const size_t out_dim_sz = static_cast<size_t>(out_dim);
    const int8_t* b_col = d.b_i8 + static_cast<size_t>(o);
    const bool b_grp = (d.b_gsc != nullptr) && (d.b_group > 0);
    const int b_ng = b_grp ? i8_group_count(out_dim, d.b_group) : 0;
    const float* b_g = b_grp
        ? (d.b_gsc + static_cast<size_t>(i8_group_index(o, d.b_group, i8_group_shift(d.b_group))))
        : nullptr;
    float acc = 0.0f;
    for (int r = 0; r < r_lim; ++r) {
        const float g = b_grp ? b_g[static_cast<size_t>(r) * static_cast<size_t>(b_ng)] : 1.0f;
        const int8_t bv = ld_weight_l2_only(b_col + static_cast<size_t>(r) * out_dim_sz);
        acc = fmaf(static_cast<float>(bv) * g, sh_h[r], acc);
    }
    for (int r = r_lim; r < d.rank; ++r) {
        const float g = b_grp ? b_g[static_cast<size_t>(r) * static_cast<size_t>(b_ng)] : 1.0f;
        const int8_t bv = ld_weight_l2_only(b_col + static_cast<size_t>(r) * out_dim_sz);
        acc = fmaf(static_cast<float>(bv) * g, h_row[r] * d.b_sc_eff[r], acc);
    }
    const int eff_stride = (y_stride > 0) ? y_stride : out_dim;
    y[static_cast<size_t>(m) * static_cast<size_t>(eff_stride) + static_cast<size_t>(o)] += acc;
}

bool launch_nemochonk_runtime_lora_i8_per_row_l2_add(
    const B4PerRowLoRAInt8Table* d_row_table,
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float* d_tmp,
    int tmp_stride,
    cudaStream_t stream,
    int y_stride,
    const uint8_t* d_row_phase_flags)
{
    if (!b4_lora_int8_l2_mall_bypass_enabled()) {
        return false;
    }
    if (!d_row_table || slot_idx < 0 || !x || !y || !d_tmp ||
        M <= 0 || M > 8 || in_dim <= 0 || out_dim <= 0 || tmp_stride <= 0) {
        return false;
    }
    const dim3 g1(static_cast<unsigned int>(M), static_cast<unsigned int>(tmp_stride));
    runtime_lora_i8_per_row_l2_stage1_kernel<<<g1, 256, 0, stream>>>(
        d_row_table, slot_idx, x, d_tmp, M, in_dim, tmp_stride, d_row_phase_flags);
    const dim3 g2(static_cast<unsigned int>((out_dim + 255) / 256), static_cast<unsigned int>(M));
    if (tmp_stride <= kStage2BtFastSharedRank) {
        runtime_lora_i8_per_row_l2_stage2_kernel<kStage2BtFastSharedRank><<<g2, 256, 0, stream>>>(
            d_row_table, slot_idx, d_tmp, y, M, out_dim, tmp_stride, y_stride, d_row_phase_flags);
    } else {
        runtime_lora_i8_per_row_l2_stage2_kernel<kMaxSharedRank><<<g2, 256, 0, stream>>>(
            d_row_table, slot_idx, d_tmp, y, M, out_dim, tmp_stride, y_stride, d_row_phase_flags);
    }
    return cudaGetLastError() == cudaSuccess;
}

// W16-3: Horizontal multi-target (up to 4 targets sharing x: {Q, K, V, wo_gate/idx_wk})
// + vertical 3-slot WMMA prefill LoRA. Collapses 8 launches -> 2 launches across 40 layers
// (-240 launches/chunk on NemoChonk!) using caller-provided transient d_tmp scratch
// (4 * 3 * M * tmp_stride_per_slot floats, e.g. dead d_scratch_bf16_ right after QKV GEMMs).
// Returns false if WMMA is unavailable/disabled or inputs don't fit (caller falls back cleanly).
bool launch_nemochonk_runtime_lora_qkvz_wmma_3slot(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    const int* slot_idxs,
    float* const* ys,
    const int* out_dims,
    const int* y_strides,
    int num_targets,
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
#if NEFON_LORA_HAS_GFX11_WMMA
    if (!lora_prefill_wmma_enabled() || !lora_fused_multislot_enabled() || !lora_coalesced_mtiled_enabled()) {
        return false;
    }
    if (!x || !d_tmp || !slot_idxs || !ys || !out_dims || !y_strides) {
        return false;
    }
    if (!d_slot0_table && !d_slot1_table && !d_slot2_ptr) {
        return false;
    }
    if (M < kLoraWmmaMinM || in_dim <= 0 || tmp_stride_per_slot <= 0 ||
        num_targets < 2 || num_targets > kLoraWmmaMaxTargets) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(d_tmp) & 15u) != 0u) {
        return false;
    }

    LoraWmmaMultiTargetPack pack{};
    int total_tiles = 0;
    for (int i = 0; i < num_targets; ++i) {
        if (slot_idxs[i] < 0 || ys[i] == nullptr || out_dims[i] <= 0) {
            continue;
        }
        const int nt = (out_dims[i] + kLoraWmmaS2BN - 1) / kLoraWmmaS2BN;
        if (nt <= 0) continue;
        total_tiles += nt;
        auto& td = pack.t[pack.count++];
        td.slot_idx = slot_idxs[i];
        td.y = ys[i];
        td.out_dim = out_dims[i];
        td.y_stride = y_strides[i];
        td.tile_n_end = total_tiles;
    }
    if (pack.count < 2 || total_tiles <= 0) {
        return false;
    }
    pack.total_n_tiles = total_tiles;

    const size_t needed = static_cast<size_t>(pack.count) * static_cast<size_t>(kNumLoraSlots) *
                          static_cast<size_t>(M) * static_cast<size_t>(tmp_stride_per_slot);
    if (needed == 0u || tmp_capacity_floats < needed) {
        return false;
    }

    const int r_blks1 = (tmp_stride_per_slot + kLoraWmmaS1BR - 1) / kLoraWmmaS1BR;
    const int m_blks_bm32 = (M + kLoraWmmaS1BM32 - 1) / kLoraWmmaS1BM32;
    const dim3 grid1(static_cast<unsigned int>(m_blks_bm32),
                     static_cast<unsigned int>(r_blks1),
                     static_cast<unsigned int>(pack.count));
    if (lora_born_rule_enabled()) {
        if (lora_born_rule_user_scale_norm_enabled()) {
            runtime_lora_wmma_stage1_bm32_kernel<false, true, true, true><<<grid1, kLoraWmmaS1B32Thr, 0, stream>>>(
                d_slot0_table, d_slot1_table, d_slot2_ptr, -1, pack, x, d_tmp,
                M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
        } else {
            runtime_lora_wmma_stage1_bm32_kernel<false, true, true, false><<<grid1, kLoraWmmaS1B32Thr, 0, stream>>>(
                d_slot0_table, d_slot1_table, d_slot2_ptr, -1, pack, x, d_tmp,
                M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
        }
    } else {
        runtime_lora_wmma_stage1_bm32_kernel<false, true, false, false><<<grid1, kLoraWmmaS1B32Thr, 0, stream>>>(
            d_slot0_table, d_slot1_table, d_slot2_ptr, -1, pack, x, d_tmp,
            M, in_dim, tmp_stride_per_slot, d_row_phase_flags, d_early_stop);
    }

    const int m_blks2 = (M + kLoraWmmaS2BM - 1) / kLoraWmmaS2BM;
    const dim3 grid2(static_cast<unsigned int>(pack.total_n_tiles), static_cast<unsigned int>(m_blks2));
    runtime_lora_wmma_stage2_kernel<false, false, true><<<grid2, kLoraWmmaS2Threads, 0, stream>>>(
        d_slot0_table, d_slot1_table, d_slot2_ptr, -1, pack, d_tmp, nullptr,
        M, 0, tmp_stride_per_slot, 0, 0.0f, d_row_phase_flags, d_early_stop);
    return true;
#else
    (void)d_slot0_table; (void)d_slot1_table; (void)d_slot2_ptr;
    (void)slot_idxs; (void)ys; (void)out_dims; (void)y_strides; (void)num_targets;
    (void)x; (void)M; (void)in_dim; (void)d_tmp; (void)tmp_stride_per_slot;
    (void)tmp_capacity_floats; (void)stream; (void)d_row_phase_flags; (void)d_early_stop;
    return false;
#endif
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
