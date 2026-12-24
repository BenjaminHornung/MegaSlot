// ============================================================================
// Wave-7D #1: Core-v7 (-214 MiB VRAM Unlock) — Standalone HIP gfx1100 TU
// ============================================================================
// Sole translation unit defining and launching:
//   1. k1s_int8_sudot4_kernel              (v_dot4_i32_iu8, M=1..4)
//   2. k1s_int8_wmma_iu8_kernel            (v_wmma_i32_16x16x16_iu8, M=8..16)
//   3. lm_head_tiered_654_1dispatch_kernel (1-dispatch 6/5/4 bpw, 1,152 WGs)
//
// Compile target (offline ROCm 10.3, gfx1100, Wave32, VOPD=0):
//   hipcc --offload-arch=gfx1100 -O3 -mllvm -amdgpu-enable-vopd=0 \
//     -I nefon/include -S nefon/csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu \
//     -o /tmp/v7_rdna3.s
//
// Invariants:
//   - Zero VOPD (0 v_dual_ instructions with -amdgpu-enable-vopd=0)
//   - Zero grid.sync() / cooperative launch
//   - <= 96 VGPR, 0/0 SGPR/VGPR spills across all three kernels
//   - __builtin_nontemporal_load (DLC=1 MALL bypass) on streaming weights
//   - Independent 2-accumulator OP-Diag/svh design (acc_lora never sees svh)
//   - Live alpha_0 in [0, 1.15] costs 0 us (group scale multiply on g=0..1)
// ============================================================================

#include "nemochonk_v7_rdna3_kernels.cuh"

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace v7_rdna3 {

namespace {

using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));

// ----------------------------------------------------------------------------
// DLC=1 Non-Temporal Streaming Load Helpers (MALL Bypass on gfx1100)
// Uses integer scalar __builtin_nontemporal_load to avoid Clang vector/half
// overload issues while guaranteeing `dlc` on global_load_* instructions.
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t nt_load_u32(const uint32_t* ptr) noexcept {
    return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ int32_t nt_load_i32(const int32_t* ptr) noexcept {
    return static_cast<int32_t>(
        __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr)));
}

__device__ __forceinline__ uint16_t nt_load_u16(const uint16_t* ptr) noexcept {
    return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ float nt_load_f32(const float* ptr) noexcept {
    const uint32_t bits =
        __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr));
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ float f16_bits_to_f32_dev(uint16_t bits) noexcept {
    return __half2float(__ushort_as_half(bits));
}

// ----------------------------------------------------------------------------
// Exact Wave32 In-Register WHT-128 (32 lanes x 4 floats = 128 elements)
// Bit-matches K1s_int8.cl::wht128_wave32 and nemochonk_lora_int8.hpp.
// ----------------------------------------------------------------------------
__device__ __forceinline__ void wht128_wave32(float v[4]) noexcept {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[2] = a0 - a2;
    v[1] = a1 + a3;
    v[3] = a1 - a3;

    const uint32_t lane = __builtin_amdgcn_workitem_id_x() & 31u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float x = v[k];
        float p;
        p = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x041Fu));
        x = (lane & 1u) ? (p - x) : (x + p);
        p = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x081Fu));
        x = (lane & 2u) ? (p - x) : (x + p);
        p = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x101Fu));
        x = (lane & 4u) ? (p - x) : (x + p);
        p = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x201Fu));
        x = (lane & 8u) ? (p - x) : (x + p);
        p = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x401Fu));
        x = (lane & 16u) ? (p - x) : (x + p);
        v[k] = x * kWht128InvSqrt;
    }
}

// ----------------------------------------------------------------------------
// Bit-Exact EXL3 mul1 Codebook Decode (matches mcg_codebook.cuh & K1s_int8.cl)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float decode_mul1_f32(uint32_t state16) noexcept {
    const uint32_t x = (state16 & 0xFFFFu) * kExl3Mul1Const;
    const uint32_t sum = __builtin_amdgcn_sad_u8(x, 0u, kExl3Mul1Acc);
    const __half hval = __ushort_as_half(static_cast<uint16_t>(sum));
    const __half out = __hfma(hval,
                              __ushort_as_half(kExl3Mul1KInvF16Bits),
                              __ushort_as_half(kExl3Mul1KBiasF16Bits));
    return __half2float(out);
}

// ----------------------------------------------------------------------------
// Wave32 Butterfly Sum Reduction via ds_swizzle (0 LDS, 0 lane divergence)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float wave32_sum_reduce(float acc) noexcept {
    acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, acc), 0x041Fu));
    acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, acc), 0x081Fu));
    acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, acc), 0x101Fu));
    acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, acc), 0x201Fu));
    acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, acc), 0x401Fu));
    return acc;
}

}  // namespace

// ============================================================================
// Kernel 1: k1s_int8_sudot4_kernel (v_dot4_i32_iu8, M = 1..4)
//   Grid:  (N_out / 128, M, 1)
//   Block: (32, 1, 1) — 1 Wave32 = 128 output channels (4 cols/lane)
//   R = 160 = 5 x 32-element groups (Slot 0: g=0..1, Slot 1: g=2, Slot 2: g=3..4)
//   y[m, n] = fma(WHT128(acc_base)[m, n], svh[n], acc_lora[m, n])
// ============================================================================
__global__ void __launch_bounds__(32)
k1s_int8_sudot4_kernel(
    const float* __restrict__ acc_base_in,     // [M, N_out] pre-WHT base accumulator
    const uint16_t* __restrict__ svh_f16,      // [N_out] OP-Diag / output scale (FP16 bits)
    const int32_t* __restrict__ s_q8,          // [M, 40] packed int8x4 of s[160]
    const float* __restrict__ s_scales,        // [M, 5] per-(tok, group) scales
    const int32_t* __restrict__ B_q8,          // [N_out, 40] packed int8x4 of B_cat
    const uint16_t* __restrict__ B_scales_f16, // [N_out, 5] FP16 per-32-group scales
    const int32_t* __restrict__ B_lo_q8,       // [N_out, 8] optional Dual-INT8 residual (g=0)
    const uint16_t* __restrict__ B_lo_sc_f16,  // [N_out] optional FP16 scale (g=0 low)
    float* __restrict__ y_out,                 // [M, N_out] final FP32 output
    uint32_t N_out,
    float alpha_0,
    uint32_t use_dual_hi)
{
    const uint32_t wg_n = blockIdx.x;
    const uint32_t m_idx = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_base = wg_n * kK1sSudot4ColsPerWg;

    // Broadcast s_q8[m_idx, 0..39] and scaled s_scales[m_idx, 0..4] through LDS
    __shared__ int32_t s_lds[kK1sPackedI32PerRow];
    __shared__ float sg_lds[kK1sNumGroups];

    const int32_t* s_row = s_q8 + static_cast<size_t>(m_idx) * kK1sPackedI32PerRow;
    const float* sc_row = s_scales + static_cast<size_t>(m_idx) * kK1sNumGroups;

    s_lds[lane] = s_row[lane];
    if (lane < 8u) {
        s_lds[32u + lane] = s_row[32u + lane];
    }
    if (lane < kK1sNumGroups) {
        // Live alpha_0 in [0, 1.15] multiplies Slot 0 (groups 0..1, r=64) in 0 us.
        const float slot_gain = (lane < kK1sSlot0Groups) ? alpha_0 : 1.0f;
        sg_lds[lane] = sc_row[lane] * slot_gain;
    }
    __builtin_amdgcn_wave_barrier();

    // Accumulator 1 (Base): 4 pre-WHT outputs/lane -> exact Wave32 WHT-128
    const size_t m_row_off = static_cast<size_t>(m_idx) * N_out;
    float base4[4];
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        base4[k] = acc_base_in[m_row_off + n_base + lane * 4u + k];
    }
    wht128_wave32(base4);

    // Accumulator 2 (3-Slot LoRA INT8 via v_dot4_i32_iu8, independent of svh!)
    float lora4[4];
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t row = n_base + lane * 4u + k;
        const int32_t* brow = B_q8 + static_cast<size_t>(row) * kK1sPackedI32PerRow;
        const uint16_t* bsc = B_scales_f16 + static_cast<size_t>(row) * kK1sNumGroups;
        float acc = 0.0f;

        #pragma clang loop unroll(disable)
        for (uint32_t g = 0u; g < kK1sNumGroups; ++g) {
            int32_t idot = 0;
            #pragma unroll
            for (uint32_t w = 0u; w < kK1sPackedI32PerGroup; ++w) {
                const int32_t bw = nt_load_i32(brow + g * kK1sPackedI32PerGroup + w);
                const int32_t sw = s_lds[g * kK1sPackedI32PerGroup + w];
                idot = __builtin_amdgcn_sudot4(true, bw, true, sw, idot, false);
            }
            const float b_scale = f16_bits_to_f32_dev(nt_load_u16(bsc + g));
            acc = __fmaf_rn(static_cast<float>(idot), b_scale * sg_lds[g], acc);
        }

        if (use_dual_hi != 0u) {
            int32_t idot_lo = 0;
            const int32_t* blr = B_lo_q8 + static_cast<size_t>(row) * kK1sPackedI32PerGroup;
            #pragma unroll
            for (uint32_t w = 0u; w < kK1sPackedI32PerGroup; ++w) {
                const int32_t bw = nt_load_i32(blr + w);
                idot_lo = __builtin_amdgcn_sudot4(true, bw, true, s_lds[w], idot_lo, false);
            }
            const float lo_scale = f16_bits_to_f32_dev(nt_load_u16(B_lo_sc_f16 + row));
            acc = __fmaf_rn(static_cast<float>(idot_lo), lo_scale * sg_lds[0], acc);
        }
        lora4[k] = acc;
    }

    // Combine: y = fma(WHT128(acc_base), svh, acc_lora) (OP-Diag / svh invariant!)
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t col = n_base + lane * 4u + k;
        const float svh_val = f16_bits_to_f32_dev(nt_load_u16(svh_f16 + col));
        y_out[m_row_off + col] = __fmaf_rn(base4[k], svh_val, lora4[k]);
    }
}

// ============================================================================
// Kernel 2: k1s_int8_wmma_iu8_kernel (v_wmma_i32_16x16x16_iu8, M = 8..16)
//   Grid:  (N_out / 16, 1, 1)
//   Block: (32, 1, 1) — 1 Wave32 computes a 16x16 tile across R = 160 (5 x 32)
//
//   RDNA3 Wave32 WMMA 16x16x16 operand layout (lane L: row16 = L&15, half_w = L>>4):
//     - Operand A (fa): s_q8[m = row16, k = 0..15]          (row-major M x K)
//     - Operand B (fb): B_q8[n = n_base + row16, k = 0..15] (col-major K x N)
//     - Accumulator C:  element i owns (m = 2*i + half_w, n = row16), so
//                       C[m, n] = dot(s_q8[m, :], B_q8[n_base + n, :])!
// ============================================================================
__global__ void __launch_bounds__(32)
k1s_int8_wmma_iu8_kernel(
    const float* __restrict__ acc_base_mat,    // [M, N_out] post-WHT base (or pre-svh if svh_f16 != null)
    const uint16_t* __restrict__ svh_f16,      // Optional [N_out] OP-Diag / output scale (FP16 bits)
    const int32_t* __restrict__ s_q8,          // [M, 40] packed int8x4
    const float* __restrict__ s_scales,        // [M, 5] per-(tok, group) scales
    const int32_t* __restrict__ B_q8,          // [N_out, 40] packed int8x4
    const uint16_t* __restrict__ B_scales_f16, // [N_out, 5] FP16 per-(row, group) scales
    float* __restrict__ y_out,                 // [M, N_out]
    uint32_t N_out,
    uint32_t M,
    float alpha_0)
{
    const uint32_t wg_id = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_base = wg_id * kK1sWmmaTileN;
    const uint32_t row16 = lane & 15u;
    const uint32_t half_w = lane >> 4;
    const uint32_t col = n_base + row16;

    float acc_f[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool s_row_valid = (row16 < M);

    #pragma clang loop unroll(disable)
    for (uint32_t g = 0u; g < kK1sNumGroups; ++g) {
        const float slot_gain = (g < kK1sSlot0Groups) ? alpha_0 : 1.0f;
        v8i iacc = {0, 0, 0, 0, 0, 0, 0, 0};

        // 2 WMMA K=16 tiles accumulate the full 32-element group in exact INT32.
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t w_off = g * kK1sPackedI32PerGroup + sub * 4u;

            v4i fa = {0, 0, 0, 0};
            if (s_row_valid) {
                const int32_t* sp = s_q8 + static_cast<size_t>(row16) * kK1sPackedI32PerRow + w_off;
                fa[0] = sp[0];
                fa[1] = sp[1];
                fa[2] = sp[2];
                fa[3] = sp[3];
            }

            const int32_t* bp = B_q8 + static_cast<size_t>(col) * kK1sPackedI32PerRow + w_off;
            v4i fb = {
                nt_load_i32(bp + 0),
                nt_load_i32(bp + 1),
                nt_load_i32(bp + 2),
                nt_load_i32(bp + 3),
            };

            iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, true, fb, iacc, false);
        }

        const float b_sc = f16_bits_to_f32_dev(
            nt_load_u16(B_scales_f16 + static_cast<size_t>(col) * kK1sNumGroups + g));

        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t m = i * 2u + half_w;
            if (m < M) {
                const float s_sc = s_scales[static_cast<size_t>(m) * kK1sNumGroups + g] * slot_gain;
                acc_f[i] = __fmaf_rn(static_cast<float>(iacc[i]), b_sc * s_sc, acc_f[i]);
            }
        }
    }

    // Independent 2-accumulator epilogue: acc_lora never depends on svh / OP-Diag.
    const bool has_svh = (svh_f16 != nullptr);
    const float svh_val = has_svh ? f16_bits_to_f32_dev(nt_load_u16(svh_f16 + col)) : 1.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t m = i * 2u + half_w;
        if (m < M) {
            const size_t idx = static_cast<size_t>(m) * N_out + col;
            const float base_val = acc_base_mat[idx];
            y_out[idx] = has_svh ? __fmaf_rn(base_val, svh_val, acc_f[i]) : (base_val + acc_f[i]);
        }
    }
}

// ============================================================================
// Kernel 3: lm_head_tiered_654_1dispatch_kernel
//   Grid:  (1152, 1, 1)  -> 1,152 WGs x 128 rows = 147,456 vocab (1 dispatch!)
//   Block: (128, 1, 1)   -> 4 Wave32s/WG, 32 rows/wave
//
//   Workgroup-uniform tier selection (0 lane divergence, 0 extra launches):
//     wg_id < g6_end_wg              -> 6 bpw (48 u32/ring, 12 rings/row)
//     g6_end_wg <= wg_id < g5_end_wg -> 5 bpw (40 u32/ring, 12 rings/row)
//     wg_id >= g5_end_wg             -> 4 bpw (32 u32/ring, 12 rings/row)
//
//   Streaming weights, row_sc, and inv_perm use DLC=1 nontemporal loads.
//   Writes logits directly to original vocab order via inv_perm[srow].
// ============================================================================
__global__ void __launch_bounds__(128)
lm_head_tiered_654_1dispatch_kernel(
    const uint16_t* __restrict__ h_in_f16, // [3072] hidden state (FP16 bits)
    const uint32_t* __restrict__ w6_buf,   // Tier-6 slab: [g6_end_wg * 128, 12 * 48] u32
    const uint32_t* __restrict__ w5_buf,   // Tier-5 slab: [(g5_end_wg - g6_end_wg) * 128, 12 * 40] u32
    const uint32_t* __restrict__ w4_buf,   // Tier-4 slab: [(1152 - g5_end_wg) * 128, 12 * 32] u32
    const float* __restrict__ row_sc,      // [147456] per-vocab-row scale (sorted order)
    const uint32_t* __restrict__ inv_perm, // [147456] sorted_row -> original_vocab_id
    float* __restrict__ logits,            // [147456] output logits (original vocab order)
    uint32_t g6_end_wg,
    uint32_t g5_end_wg)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = blockIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint16_t h_lds[kLmHeadHiddenDim];
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier6WordsPerRing + 1u)];

    for (uint32_t i = tid; i < kLmHeadHiddenDim; i += kLmHeadRowsPerWg) {
        h_lds[i] = h_in_f16[i];
    }
    __syncthreads();

    uint32_t* my_ring = ring_lds + wave * (kTier6WordsPerRing + 1u);
    const uint32_t row_base = wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave;

    if (wg_id < g6_end_wg) {
        // ---- TIER 6: 6 bpw (48 u32 per 256-wt ring, 12 rings/row) ----
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                const uint32_t* rp = w6_buf + (static_cast<size_t>(srow) * kLmHeadRingsPerRow + r) *
                                                  kTier6WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane < 16u) {
                    my_ring[32u + lane] = nt_load_u32(rp + 32u + lane);
                }
                if (lane == 0u) {
                    my_ring[48u] = w0;
                }
                __builtin_amdgcn_wave_barrier();

                const uint32_t bit0 = lane * 48u;
                const uint32_t idx0 = bit0 >> 5;
                const uint32_t sh = bit0 & 31u;
                const uint32_t u0 = my_ring[idx0];
                const uint32_t u1 = my_ring[idx0 + 1u];
                const uint32_t u2 = my_ring[idx0 + 2u];
                const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, sh);
                const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, sh);
                const uint32_t m18 = __builtin_amdgcn_alignbit(hi, lo, 18u);
                // Note: bits [36..51] of (hi:lo) are hi >> 4 (fixes K1s_int8.cl alignbit bug).
                const uint32_t m36 = hi >> 4u;

                uint32_t s[8];
                s[0] = lo & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(lo, 6u, 16u);
                s[2] = __builtin_amdgcn_ubfe(lo, 12u, 16u);
                s[3] = m18 & 0xFFFFu;
                s[4] = __builtin_amdgcn_ubfe(m18, 6u, 16u);
                s[5] = __builtin_amdgcn_ubfe(m18, 12u, 16u);
                s[6] = m36 & 0xFFFFu;
                s[7] = __builtin_amdgcn_ubfe(hi, 10u, 16u);

                const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + lane * 8u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                }
            }
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
                const uint32_t orig_id = nt_load_u32(inv_perm + srow);
                logits[orig_id] = acc * nt_load_f32(row_sc + srow);
            }
        }
    } else if (wg_id < g5_end_wg) {
        // ---- TIER 5: 5 bpw (40 u32 per 256-wt ring, 12 rings/row) ----
        const uint32_t tier_base = g6_end_wg * kLmHeadRowsPerWg;
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            const uint32_t lrow = srow - tier_base;
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                const uint32_t* rp = w5_buf + (static_cast<size_t>(lrow) * kLmHeadRingsPerRow + r) *
                                                  kTier5WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane < 8u) {
                    my_ring[32u + lane] = nt_load_u32(rp + 32u + lane);
                }
                if (lane == 0u) {
                    my_ring[40u] = w0;
                }
                __builtin_amdgcn_wave_barrier();

                const uint32_t bit0 = lane * 40u;
                const uint32_t idx0 = bit0 >> 5;
                const uint32_t sh = bit0 & 31u;
                const uint32_t u0 = my_ring[idx0];
                const uint32_t u1 = my_ring[idx0 + 1u];
                const uint32_t u2 = my_ring[idx0 + 2u];
                const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, sh);
                const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, sh);
                const uint32_t m20 = __builtin_amdgcn_alignbit(hi, lo, 20u);

                uint32_t s[8];
                s[0] = lo & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(lo, 5u, 16u);
                s[2] = __builtin_amdgcn_ubfe(lo, 10u, 16u);
                s[3] = __builtin_amdgcn_ubfe(lo, 15u, 16u);
                s[4] = m20 & 0xFFFFu;
                s[5] = __builtin_amdgcn_ubfe(m20, 5u, 16u);
                s[6] = __builtin_amdgcn_ubfe(m20, 10u, 16u);
                s[7] = __builtin_amdgcn_ubfe(m20, 15u, 16u);

                const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + lane * 8u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                }
            }
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
                const uint32_t orig_id = nt_load_u32(inv_perm + srow);
                logits[orig_id] = acc * nt_load_f32(row_sc + srow);
            }
        }
    } else {
        // ---- TIER 4: 4 bpw (32 u32 = 128 B per 256-wt ring, 12 rings/row) ----
        const uint32_t tier_base = g5_end_wg * kLmHeadRowsPerWg;
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            const uint32_t lrow = srow - tier_base;
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                const uint32_t* rp = w4_buf + (static_cast<size_t>(lrow) * kLmHeadRingsPerRow + r) *
                                                  kTier4WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane == 0u) {
                    my_ring[32u] = w0;
                }
                __builtin_amdgcn_wave_barrier();

                const uint32_t u0 = my_ring[lane];
                const uint32_t u1 = my_ring[lane + 1u];
                const uint32_t m16 = __builtin_amdgcn_alignbit(u1, u0, 16u);

                uint32_t s[8];
                s[0] = u0 & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(u0, 4u, 16u);
                s[2] = __builtin_amdgcn_ubfe(u0, 8u, 16u);
                s[3] = __builtin_amdgcn_ubfe(u0, 12u, 16u);
                s[4] = m16 & 0xFFFFu;
                s[5] = __builtin_amdgcn_ubfe(m16, 4u, 16u);
                s[6] = __builtin_amdgcn_ubfe(m16, 8u, 16u);
                s[7] = __builtin_amdgcn_ubfe(m16, 12u, 16u);

                const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + lane * 8u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                }
            }
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
                const uint32_t orig_id = nt_load_u32(inv_perm + srow);
                logits[orig_id] = acc * nt_load_f32(row_sc + srow);
            }
        }
    }
}

// ============================================================================
// Graph-Safe Host Launchers (sole TU permitted to launch __global__ kernels)
// ============================================================================
bool launch_k1s_int8_sudot4(const K1sSudot4Params& p, StreamHandle stream) {
    if (!validate_k1s_sudot4_params(p)) {
        return false;
    }
    const dim3 grid(p.N_out / kK1sSudot4ColsPerWg, p.M, 1u);
    const dim3 block(kWaveSize, 1u, 1u);
    hipLaunchKernelGGL(
        k1s_int8_sudot4_kernel, grid, block, 0, stream,
        p.acc_base_in, p.svh_f16, p.s_q8, p.s_scales,
        p.B_q8, p.B_scales_f16, p.B_lo_q8, p.B_lo_sc_f16,
        p.y_out, p.N_out, p.alpha_0, p.use_dual_hi);
    return hipGetLastError() == hipSuccess;
}

bool launch_k1s_int8_wmma_iu8(const K1sWmmaIu8Params& p, StreamHandle stream) {
    if (!validate_k1s_wmma_iu8_params(p)) {
        return false;
    }
    const dim3 grid(p.N_out / kK1sWmmaTileN, 1u, 1u);
    const dim3 block(kWaveSize, 1u, 1u);
    hipLaunchKernelGGL(
        k1s_int8_wmma_iu8_kernel, grid, block, 0, stream,
        p.acc_base_mat, p.svh_f16, p.s_q8, p.s_scales,
        p.B_q8, p.B_scales_f16, p.y_out, p.N_out, p.M, p.alpha_0);
    return hipGetLastError() == hipSuccess;
}

bool launch_lm_head_tiered_654_1dispatch(const LmHeadTiered654Params& p, StreamHandle stream) {
    if (!validate_lm_head_tiered_654_params(p)) {
        return false;
    }
    const dim3 grid(kLmHeadTotalWgs, 1u, 1u);
    const dim3 block(kLmHeadRowsPerWg, 1u, 1u);
    hipLaunchKernelGGL(
        lm_head_tiered_654_1dispatch_kernel, grid, block, 0, stream,
        p.h_in_f16, p.w6_buf, p.w5_buf, p.w4_buf,
        p.row_sc, p.inv_perm, p.logits, p.g6_end_wg, p.g5_end_wg);
    return hipGetLastError() == hipSuccess;
}

}  // namespace v7_rdna3
}  // namespace nemochonk
}  // namespace hf

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
