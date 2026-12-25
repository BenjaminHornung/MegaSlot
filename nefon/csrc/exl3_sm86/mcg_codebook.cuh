#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

#include "nontemporal_load.cuh"
#include "exl3_format.hpp"

namespace hf {

// Bit-exact EXL3 mul1 (cb == 2) codebook constants from ExLlamaV3 codebook.cuh
static constexpr uint32_t EXL3_MUL1_CONST  = 0x83DCD12Du;
static constexpr uint32_t EXL3_MUL1_ACC    = 0x6400u;     // fp16 1024.0 .. 2047.0
static constexpr uint32_t EXL3_MUL1_ACC_PACKED = (EXL3_MUL1_ACC << 16) | EXL3_MUL1_ACC; // 0x64006400u
static constexpr uint32_t EXL3_MUL1_KINV2  = 0x1eee1eeeu; // fp16 0.00677 = 1/147.7
static constexpr uint32_t EXL3_MUL1_KBIAS2 = 0xc931c931u; // fp16 -10.39
static constexpr float    EXL3_MUL1_KINV_F32  = 0.0067672729492187500f; // exact FP16 0x1eee
static constexpr float    EXL3_MUL1_KBIAS_F32 = -10.3828125f;           // exact FP16 0xc931
static constexpr float    WHT128_RSCALE       = 0.08838834764831845f;   // 2^(-7/2) = 1/sqrt(128)
// Opus 5.6 Section 4.4 / Lean Packet8.P1_bias_only_in_column_zero:
// Unnormalized WHT-128 of constant c over 128 cols is 128*c*e_0.
//   Pre-K_INV domain (raw = 1024 + s, K_INV folded into svh): add xsum * (128 * K_BIAS / K_INV) to col 0.
//   Post-K_INV domain (before WHT128_RSCALE):                  add xsum * (128 * K_BIAS) = xsum * -1329.0f to col 0.
static constexpr float    EXL3_MUL1_WHT128_BIAS_UNSCALED =
    128.0f * EXL3_MUL1_KBIAS_F32 / EXL3_MUL1_KINV_F32;
static constexpr float    EXL3_MUL1_WHT128_BIAS_SCALED =
    128.0f * EXL3_MUL1_KBIAS_F32; // -1329.0f exact

#if defined(__HIP_PLATFORM_AMD__)
#define HF_FSHF_IMM(dst, lo, hi, imm) \
    do { (dst) = __builtin_amdgcn_alignbit((hi), (lo), (imm)); } while (0)

#define HF_BFE16_IMM(dst, src, imm) \
    do { (dst) = __builtin_amdgcn_ubfe((src), (imm), 16u); } while (0)
#else
#define HF_FSHF_IMM(dst, lo, hi, imm) \
    asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))

#define HF_BFE16_IMM(dst, src, imm) \
    asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))
#endif

#ifndef NEFON_HIP_SAD_U8
#define NEFON_HIP_SAD_U8 1
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && \
    !defined(NEFON_EXL3_DISABLE_OPUS_BIASFREE) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(NEFON_HIP_WMMA_GFX11))
#define NEFON_EXL3_OPUS_BIASFREE_GFX11 1
#else
#define NEFON_EXL3_OPUS_BIASFREE_GFX11 0
#endif

// Opus 5.6 Section 4.4 full-rate 16-bit hash: (w * 0x83DCD12D) mod 2^32.
// On gfx11 (RDNA3/3.5), replaces 1 quarter-rate v_mul_lo_u32 with 2 full-rate ops:
//   v_pk_mul_lo_u16 + v_mad_u32_u16 (strictly 0-ULP bit-exact over all 65,536 16-bit states).
// When HI=false reads bits [15:0]; when HI=true reads bits [31:16] with zero shift/mask.
template <bool HI = false>
__device__ __forceinline__ uint32_t exl3_mul1_hash_u16(uint32_t s) {
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    uint32_t r, p;
    if constexpr (HI) {
        asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(r) : "v"(s), "s"(0x83DC0000u));
        asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(p) : "v"(s), "s"(0xD12Du), "v"(r));
    } else {
        asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(s), "s"(0x83DC0000u));
        asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(p) : "v"(s), "s"(0xD12Du), "v"(r));
    }
    return p;
#else
    const uint32_t w = HI ? (s >> 16) : (s & 0xFFFFu);
    return w * EXL3_MUL1_CONST;
#endif
}

// Pack byte-sums of two EXL3 mul1 hashes into exact FP16x2 bit pattern [1024+s0 | 1024+s1]
// = [0x6400+s0 | 0x6400+s1]. Zero FP ops.
__device__ __forceinline__ uint32_t pack_mul1_hash_pair_u32(uint32_t x0, uint32_t x1) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_SAD_U8 && !defined(NEFON_EXL3_DISABLE_VSAD_HI) && \
    defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(NEFON_HIP_WMMA_GFX11))
#if defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_sad_u8) && __has_builtin(__builtin_amdgcn_sad_hi_u8)
    // R10-1 P4 Win A: pack both u16 byte-sums directly into one uint32_t without v_perm_b32 0x05040100.
    // Proof: bsum(x) <= 4*255 = 1020 (0x3FC) for all uint32_t x, and <= 1005 (0x3ED) over all 65,536
    // 16-bit trellis states w*EXL3_MUL1_CONST, so 0x6400 + bsum <= 0x67ED < 0x10000 (zero carry across bit 16).
    uint32_t t0 = __builtin_amdgcn_sad_u8(x0, 0u, EXL3_MUL1_ACC_PACKED);
    return __builtin_amdgcn_sad_hi_u8(x1, 0u, t0);
#else
    uint32_t sum0 = __dp4a(x0, 0x01010101u, EXL3_MUL1_ACC);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, EXL3_MUL1_ACC);
    return __byte_perm(sum0, sum1, 0x5410u);
#endif
#else
    uint32_t sum0 = __dp4a(x0, 0x01010101u, EXL3_MUL1_ACC);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, EXL3_MUL1_ACC);
    return __byte_perm(sum0, sum1, 0x5410u);
#endif
#else
    uint32_t sum0, sum1;
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_SAD_U8 && defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_sad_u8)
    sum0 = __builtin_amdgcn_sad_u8(x0, 0u, EXL3_MUL1_ACC);
    sum1 = __builtin_amdgcn_sad_u8(x1, 0u, EXL3_MUL1_ACC);
#else
    sum0 = __dp4a(x0, 0x01010101u, EXL3_MUL1_ACC);
    sum1 = __dp4a(x1, 0x01010101u, EXL3_MUL1_ACC);
#endif
#else
    sum0 = __dp4a(x0, 0x01010101u, EXL3_MUL1_ACC);
    sum1 = __dp4a(x1, 0x01010101u, EXL3_MUL1_ACC);
#endif
#else
    sum0 = __dp4a(x0, 0x01010101u, EXL3_MUL1_ACC);
    sum1 = __dp4a(x1, 0x01010101u, EXL3_MUL1_ACC);
#endif
    return __byte_perm(sum0, sum1, 0x5410u);
#endif
}

// Opus 5.6 Section 4.4 Zero-FP-Op Bias-Free EXL3 mul1 pair decode -> packed FP16x2 raw bits.
// Outputs [1024 + s0 | 1024 + s1] exactly (0x6400 + s in FP16, 0 FP instructions, 0 int->float conv).
// Fold K_INV (0x1eee) into svh and compensate K_BIAS (0xc931) once per row per 128-col WHT block
// at column 0 via col0_wht_bias_compensation(acc_col0, xsum).
template <bool H0 = false, bool H1 = false>
__device__ __forceinline__ uint32_t decode_mul1_biasfree_pair_u32(uint32_t w0, uint32_t w1) {
    const uint32_t x0 = exl3_mul1_hash_u16<H0>(w0);
    const uint32_t x1 = exl3_mul1_hash_u16<H1>(w1);
    return pack_mul1_hash_pair_u32(x0, x1);
}

__device__ __forceinline__ half2 decode_mul1_biasfree_u16(uint32_t w0, uint32_t w1) {
    const uint32_t h01 = decode_mul1_biasfree_pair_u32<false, false>(w0, w1);
    return *reinterpret_cast<const half2*>(&h01);
}

// Exact column-0 WHT-128 bias compensation (Opus 5.6 K1 / Lean Packet8.P1_bias_only_in_column_zero):
// Pre-K_INV domain: caller computed y = WHT128_unnorm(Xhat * (1024 + s)) and multiplies all
// 128 cols by svh[col] * (EXL3_MUL1_KINV_F32 * WHT128_RSCALE). Pass xsum = sum_k xhat[row][k].
__host__ __device__ __forceinline__ float col0_wht_bias_compensation(float acc_col0, float xsum) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return fmaf(xsum, EXL3_MUL1_WHT128_BIAS_UNSCALED, acc_col0);
#else
    return std::fmaf(xsum, EXL3_MUL1_WHT128_BIAS_UNSCALED, acc_col0);
#endif
}

// Post-K_INV domain: caller already multiplied y by EXL3_MUL1_KINV_F32 (unnormalized WHT-128).
// Uses exact integer constant 128 * (-10.3828125) = -1329.0f.
__host__ __device__ __forceinline__ float col0_wht_bias_compensation_scaled(float acc_col0, float xsum) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return fmaf(xsum, EXL3_MUL1_WHT128_BIAS_SCALED, acc_col0);
#else
    return std::fmaf(xsum, EXL3_MUL1_WHT128_BIAS_SCALED, acc_col0);
#endif
}

// Internal helper: full K_INV*(1024+s) + K_BIAS decode selecting low or high 16-bit half directly.
template <bool H0, bool H1>
__device__ __forceinline__ half2 decode_mul1_2_u16_hi(uint32_t w0, uint32_t w1) {
    const uint32_t h01 = decode_mul1_biasfree_pair_u32<H0, H1>(w0, w1);
    const uint32_t ki  = EXL3_MUL1_KINV2;
    const uint32_t kb  = EXL3_MUL1_KBIAS2;
    return __hfma2(*reinterpret_cast<const half2*>(&h01),
                   *reinterpret_cast<const half2*>(&ki),
                   *reinterpret_cast<const half2*>(&kb));
}

// Decode two 16-bit trellis states using EXL3 mul1 codebook -> half2 (bit-exact with ExLlamaV3).
// Fast variant when caller guarantees w0, w1 are already zero-extended 16-bit values (<= 0xFFFFu).
// Unsigned byte range proof: x0, x1 are arbitrary uint32_t; unsigned __dp4a(x, 0x01010101u, 0x6400u)
// computes sum_{i=0..3} byte_i(x) + 0x6400u in [0x6400u..0x67FCu], which is bit-exact with AMDGPU
// 1-cycle v_sad_u8(x, 0u, 0x6400u) = sum_{i=0..3} |byte_i(x) - 0| + 0x6400u.
__device__ __forceinline__ half2 decode_mul1_2_u16(uint32_t w0, uint32_t w1) {
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    return decode_mul1_2_u16_hi<false, false>(w0, w1);
#else
    uint32_t x0 = w0 * EXL3_MUL1_CONST;
    uint32_t x1 = w1 * EXL3_MUL1_CONST;
    uint32_t h01 = pack_mul1_hash_pair_u32(x0, x1);
    uint32_t ki  = EXL3_MUL1_KINV2;
    uint32_t kb  = EXL3_MUL1_KBIAS2;
    return __hfma2(*reinterpret_cast<const half2*>(&h01),
                   *reinterpret_cast<const half2*>(&ki),
                   *reinterpret_cast<const half2*>(&kb));
#endif
}

__device__ __forceinline__ half2 decode_mul1_2(uint32_t w0, uint32_t w1) {
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    return decode_mul1_2_u16_hi<false, false>(w0, w1);
#else
    return decode_mul1_2_u16(w0 & 0xFFFFu, w1 & 0xFFFFu);
#endif
}

// Single-value EXL3 mul1 decode (used by PLE tail-biting ring dequant).
__device__ __forceinline__ half decode_mul1_1(uint32_t w) {
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    uint32_t x = exl3_mul1_hash_u16<false>(w);
#else
    uint32_t x = (w & 0xFFFFu) * EXL3_MUL1_CONST;
#endif
    uint32_t sum;
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_SAD_U8 && defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_sad_u8)
    sum = __builtin_amdgcn_sad_u8(x, 0u, EXL3_MUL1_ACC);
#else
    sum = __dp4a(x, 0x01010101u, EXL3_MUL1_ACC);
#endif
#else
    sum = __dp4a(x, 0x01010101u, EXL3_MUL1_ACC);
#endif
#else
    sum = __dp4a(x, 0x01010101u, EXL3_MUL1_ACC);
#endif
    uint16_t h16 = static_cast<uint16_t>(sum);
    return __hfma(__ushort_as_half(h16), __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
}

// Precomputed lane metadata for K=3 bit extraction (hoisted outside K-loop).
struct Dq3LaneMeta {
    uint32_t idx0, idx1, idx2, sh;
    __device__ __forceinline__ explicit Dq3LaneMeta(int lane_id) {
        const int b_end = 24 * lane_id + 792;
        const int w2 = (b_end - 1) >> 5;
        idx2 = static_cast<uint32_t>(w2 % 24);
        idx1 = idx2 ? (idx2 - 1u) : 23u;
        idx0 = idx1 ? (idx1 - 1u) : 23u;
        sh   = static_cast<uint32_t>((w2 + 1) * 32 - b_end);
    }
};

// Precomputed lane metadata for K=5 bit extraction (hoisted outside K-loop).
struct Dq5LaneMeta {
    uint32_t idx0[2], idx2[2], sh[2];
    __device__ __forceinline__ explicit Dq5LaneMeta(int lane_id) {
        constexpr int WORDS = 40;
        const int t_offset = lane_id << 3;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int b0 = (t_offset + 4 * h + 257) * 5 - 16;
            const int b2 = b0 + 3 * 5 + 16;
            const int i0 = b0 >> 5;
            const int i2 = (b2 - 1) >> 5;
            idx0[h] = static_cast<uint32_t>(i0 % WORDS);
            idx2[h] = static_cast<uint32_t>(i2 % WORDS);
            sh[h] = static_cast<uint32_t>((i2 + 1) * 32 - b2);
        }
    }
};

// Precomputed lane metadata for K=6 bit extraction (hoisted outside K-loop).
struct Dq6LaneMeta {
    uint32_t idx0, idx1, idx2, sh;
    __device__ __forceinline__ explicit Dq6LaneMeta(int lane_id) {
        idx2 = static_cast<uint32_t>(((48 * lane_id + 1583) >> 5) - 48);
        idx1 = idx2 - 1u;
        idx0 = idx1 ? (idx1 - 1u) : 47u;
        sh   = (lane_id & 1) ? 0u : 16u;
    }
};

// Decode 8 weights of a 16x16 EXL3 mul1 trellis tile for `lane_id` directly into
// mma.sync.aligned.m16n8k16.row.col Operand-A registers of W^T (16 N-rows x 16 K-cols):
//   a0 = frag0[0] (n=lane>>2,   k=(lane&3)*2..+1)
//   a1 = frag1[0] (n=lane>>2+8, k=(lane&3)*2..+1)
//   a2 = frag0[1] (n=lane>>2,   k=(lane&3)*2+8..+9)
//   a3 = frag1[1] (n=lane>>2+8, k=(lane&3)*2+8..+9)
// Zero shuffle / zero transpose required!
// Zero-Smem register-shuffle K=4 decode: 1 coalesced 128-byte LDG across the warp + 1 warp shuffle!
__device__ __forceinline__ void dq8_mul1_4bit_reg_mma_a(
    uint32_t b, // tile_u32[lane_id] loaded via coalesced LDG
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    uint32_t a = __shfl_sync(0xFFFFFFFFu, b, (lane_id + 31) & 31);
    uint32_t s;
    HF_FSHF_IMM(s, b, a, 20);
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    half2 f00 = decode_mul1_2_u16_hi<false, false>(s >> 8, s >> 4);
    half2 f01 = decode_mul1_2_u16_hi<false, true>(s, b);
    half2 f10 = decode_mul1_2_u16_hi<false, false>(b >> 12, b >> 8);
    half2 f11 = decode_mul1_2_u16_hi<false, false>(b >> 4, b);
#else
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    // Reuse b_sh4 = b >> 4 so w4 uses single-instruction PRMT instead of SHF+SGXT!
    uint32_t b_sh4 = b >> 4;
    w7 = b & 0xFFFFu;
    w6 = b_sh4 & 0xFFFFu;
    w5 = __byte_perm(b, 0u, 0x7721u);
    w4 = __byte_perm(b_sh4, 0u, 0x7721u);
    w3 = b >> 16;
    w2 = s & 0xFFFFu;
    HF_BFE16_IMM(w1, s, 4);
    w0 = __byte_perm(s, 0u, 0x7721u);

    half2 f00 = decode_mul1_2_u16(w0, w1);
    half2 f01 = decode_mul1_2_u16(w2, w3);
    half2 f10 = decode_mul1_2_u16(w4, w5);
    half2 f11 = decode_mul1_2_u16(w6, w7);
#endif

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Decode 8 weights of a 6-bit EXL3 tile from already-loaded (u0, u1, u2) registers.
__device__ __forceinline__ void dq8_mul1_6bit_from_regs(
    uint32_t u0, uint32_t u1, uint32_t u2,
    const Dq6LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    uint32_t lo  = __funnelshift_r(u2, u1, m.sh);
    uint32_t mid = __funnelshift_r(u1, u0, m.sh);
    uint32_t m0;
    HF_FSHF_IMM(m0, lo, mid, 18);
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    half2 f00 = decode_mul1_2_u16_hi<false, false>(mid >> 10, mid >> 4);
    half2 f01 = decode_mul1_2_u16_hi<false, false>(m0 >> 12, m0 >> 6);
    half2 f10 = decode_mul1_2_u16_hi<false, false>(m0, lo >> 12);
    half2 f11 = decode_mul1_2_u16_hi<false, false>(lo >> 6, lo);
#else
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = lo & 0xFFFFu;
    HF_BFE16_IMM(w6, lo, 6);
    HF_BFE16_IMM(w5, lo, 12);
    w4 = m0 & 0xFFFFu;
    HF_BFE16_IMM(w3, m0, 6);
    HF_BFE16_IMM(w2, m0, 12);
    HF_BFE16_IMM(w1, mid, 4);
    HF_BFE16_IMM(w0, mid, 10);

    half2 f00 = decode_mul1_2_u16(w0, w1);
    half2 f01 = decode_mul1_2_u16(w2, w3);
    half2 f10 = decode_mul1_2_u16(w4, w5);
    half2 f11 = decode_mul1_2_u16(w6, w7);
#endif

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// VarA Zero-Shuffle K=6 decode via direct weight load (0 __shfl_sync, 40 regs -> 48 warps/SM, 870 GB/s!)
template <bool NT = false>
__device__ __forceinline__ void dq8_mul1_6bit_vara_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    const Dq6LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    uint32_t u0 = ld_weight<NT>(tile_ptr + m.idx0);
    uint32_t u1 = ld_weight<NT>(tile_ptr + m.idx1);
    uint32_t u2 = ld_weight<NT>(tile_ptr + m.idx2);
    dq8_mul1_6bit_from_regs(u0, u1, u2, m, a0, a1, a2, a3);
}

// Zero-Smem register-shuffle K=6 decode: 48 u32s = 128B (lanes 0..31) + 64B (lanes 0..15)!
__device__ __forceinline__ void dq8_mul1_6bit_reg_mma_a(
    uint32_t w_lo, // tile_u32[lane_id]
    uint32_t w_hi, // (lane_id < 16) ? tile_u32[32 + lane_id] : 0
    const Dq6LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    auto fetch48 = [&](uint32_t idx) -> uint32_t {
        uint32_t lo_val = __shfl_sync(0xFFFFFFFFu, w_lo, idx & 31u);
        uint32_t hi_val = __shfl_sync(0xFFFFFFFFu, w_hi, idx & 15u);
        return (idx < 32u) ? lo_val : hi_val;
    };
    uint32_t u0 = fetch48(m.idx0);
    uint32_t u1 = fetch48(m.idx1);
    uint32_t u2 = fetch48(m.idx2);
    uint32_t lo  = __funnelshift_r(u2, u1, m.sh);
    uint32_t mid = __funnelshift_r(u1, u0, m.sh);
    uint32_t m0;
    HF_FSHF_IMM(m0, lo, mid, 18);
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    half2 f00 = decode_mul1_2_u16_hi<false, false>(mid >> 10, mid >> 4);
    half2 f01 = decode_mul1_2_u16_hi<false, false>(m0 >> 12, m0 >> 6);
    half2 f10 = decode_mul1_2_u16_hi<false, false>(m0, lo >> 12);
    half2 f11 = decode_mul1_2_u16_hi<false, false>(lo >> 6, lo);
#else
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = lo & 0xFFFFu;
    HF_BFE16_IMM(w6, lo, 6);
    HF_BFE16_IMM(w5, lo, 12);
    w4 = m0 & 0xFFFFu;
    HF_BFE16_IMM(w3, m0, 6);
    HF_BFE16_IMM(w2, m0, 12);
    HF_BFE16_IMM(w1, mid, 4);
    HF_BFE16_IMM(w0, mid, 10);

    half2 f00 = decode_mul1_2_u16(w0, w1);
    half2 f01 = decode_mul1_2_u16(w2, w3);
    half2 f10 = decode_mul1_2_u16(w4, w5);
    half2 f11 = decode_mul1_2_u16(w6, w7);
#endif

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// ---- K=1 (8 u32 / 32 B per tile): zero-LDS register-shuffle decode ----
__device__ __forceinline__ void dq8_mul1_1bit_decode(
    uint32_t val,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    half2 f00 = decode_mul1_2_u16_hi<false, false>(val >> 7, val >> 6);
    half2 f01 = decode_mul1_2_u16_hi<false, false>(val >> 5, val >> 4);
    half2 f10 = decode_mul1_2_u16_hi<false, false>(val >> 3, val >> 2);
    half2 f11 = decode_mul1_2_u16_hi<false, false>(val >> 1, val);
#else
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = val & 0xFFFFu;
    HF_BFE16_IMM(w6, val, 1);
    HF_BFE16_IMM(w5, val, 2);
    HF_BFE16_IMM(w4, val, 3);
    HF_BFE16_IMM(w3, val, 4);
    HF_BFE16_IMM(w2, val, 5);
    HF_BFE16_IMM(w1, val, 6);
    HF_BFE16_IMM(w0, val, 7);
    half2 f00 = decode_mul1_2_u16(w0, w1);
    half2 f01 = decode_mul1_2_u16(w2, w3);
    half2 f10 = decode_mul1_2_u16(w4, w5);
    half2 f11 = decode_mul1_2_u16(w6, w7);
#endif
    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

__device__ __forceinline__ void dq8_mul1_1bit_reg_mma_a(
    uint32_t reg_b, // tile_u32[lane_id] loaded for lanes 0..7 (0 otherwise)
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 2);
    const uint32_t i_hi = (i_lo + 7u) & 7u;
    const uint32_t u_lo = __shfl_sync(0xFFFFFFFFu, reg_b, i_lo);
    const uint32_t u_hi = __shfl_sync(0xFFFFFFFFu, reg_b, i_hi);
    const uint32_t sh   = static_cast<uint32_t>((3 - (lane_id & 3)) << 3); // 24, 16, 8, 0
    dq8_mul1_1bit_decode(__funnelshift_r(u_lo, u_hi, sh), a0, a1, a2, a3);
}

// Smem-compatible K=1 overload: no warp shuffle, each lane reads its two words directly.
__device__ __forceinline__ void dq8_mul1_1bit_mma_a(
    const uint32_t* __restrict__ tile_u32,
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 2);
    const uint32_t i_hi = (i_lo + 7u) & 7u;
    const uint32_t sh   = static_cast<uint32_t>((3 - (lane_id & 3)) << 3);
    dq8_mul1_1bit_decode(__funnelshift_r(tile_u32[i_lo], tile_u32[i_hi], sh), a0, a1, a2, a3);
}

// ---- K=2 (16 u32 / 64 B per tile): zero-LDS register-shuffle decode ----
__device__ __forceinline__ void dq8_mul1_2bit_decode(
    uint32_t val,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    half2 f00 = decode_mul1_2_u16_hi<false, false>(val >> 14, val >> 12);
    half2 f01 = decode_mul1_2_u16_hi<false, false>(val >> 10, val >> 8);
    half2 f10 = decode_mul1_2_u16_hi<false, false>(val >> 6, val >> 4);
    half2 f11 = decode_mul1_2_u16_hi<false, false>(val >> 2, val);
#else
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = val & 0xFFFFu;
    HF_BFE16_IMM(w6, val, 2);
    HF_BFE16_IMM(w5, val, 4);
    HF_BFE16_IMM(w4, val, 6);
    HF_BFE16_IMM(w3, val, 8);
    HF_BFE16_IMM(w2, val, 10);
    HF_BFE16_IMM(w1, val, 12);
    HF_BFE16_IMM(w0, val, 14);
    half2 f00 = decode_mul1_2_u16(w0, w1);
    half2 f01 = decode_mul1_2_u16(w2, w3);
    half2 f10 = decode_mul1_2_u16(w4, w5);
    half2 f11 = decode_mul1_2_u16(w6, w7);
#endif
    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

__device__ __forceinline__ void dq8_mul1_2bit_reg_mma_a(
    uint32_t reg_b, // tile_u32[lane_id] loaded for lanes 0..15 (0 otherwise)
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 1);
    const uint32_t i_hi = (i_lo + 15u) & 15u;
    const uint32_t u_lo = __shfl_sync(0xFFFFFFFFu, reg_b, i_lo);
    const uint32_t u_hi = __shfl_sync(0xFFFFFFFFu, reg_b, i_hi);
    const uint32_t sh   = (lane_id & 1) ? 0u : 16u;
    dq8_mul1_2bit_decode(__funnelshift_r(u_lo, u_hi, sh), a0, a1, a2, a3);
}

// Smem-compatible K=2 overload: no warp shuffle, each lane reads its two words directly.
__device__ __forceinline__ void dq8_mul1_2bit_mma_a(
    const uint32_t* __restrict__ tile_u32,
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 1);
    const uint32_t i_hi = (i_lo + 15u) & 15u;
    const uint32_t sh   = (lane_id & 1) ? 0u : 16u;
    dq8_mul1_2bit_decode(__funnelshift_r(tile_u32[i_lo], tile_u32[i_hi], sh), a0, a1, a2, a3);
}

// ---- K=3 (24 u32 / 96 B per tile): Dq3LaneMeta + 3 direct loads ----
template <bool NT = false>
__device__ __forceinline__ void dq8_mul1_3bit_reg_mma_a(
    const uint32_t* __restrict__ tile_u32,
    const Dq3LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t u0 = ld_weight<NT>(tile_u32 + m.idx0);
    const uint32_t u1 = ld_weight<NT>(tile_u32 + m.idx1);
    const uint32_t u2 = ld_weight<NT>(tile_u32 + m.idx2);
    const uint32_t lo  = __funnelshift_r(u2, u1, m.sh);
    const uint32_t mid = __funnelshift_r(u1, u0, m.sh);
    uint32_t s;
    HF_FSHF_IMM(s, lo, mid, 18);
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    half2 f00 = decode_mul1_2_u16_hi<false, false>(s >> 3, s);
    half2 f01 = decode_mul1_2_u16_hi<false, false>(lo >> 15, lo >> 12);
    half2 f10 = decode_mul1_2_u16_hi<false, false>(lo >> 9, lo >> 6);
    half2 f11 = decode_mul1_2_u16_hi<false, false>(lo >> 3, lo);
#else
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = lo & 0xFFFFu;
    HF_BFE16_IMM(w6, lo, 3);
    HF_BFE16_IMM(w5, lo, 6);
    HF_BFE16_IMM(w4, lo, 9);
    HF_BFE16_IMM(w3, lo, 12);
    HF_BFE16_IMM(w2, lo, 15);
    w1 = s & 0xFFFFu;
    HF_BFE16_IMM(w0, s, 3);
    half2 f00 = decode_mul1_2_u16(w0, w1);
    half2 f01 = decode_mul1_2_u16(w2, w3);
    half2 f10 = decode_mul1_2_u16(w4, w5);
    half2 f11 = decode_mul1_2_u16(w6, w7);
#endif
    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

__device__ __forceinline__ void dq8_mul1_3bit_mma_a(
    const uint32_t* __restrict__ tile_u32,
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const Dq3LaneMeta m(lane_id);
    dq8_mul1_3bit_reg_mma_a<false>(tile_u32, m, a0, a1, a2, a3);
}

__device__ __forceinline__ void dq8_mul1_4bit_mma_a(
    const uint32_t* __restrict__ tile_u32,
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    // t_offset = lane_id << 3 -> i1 = lane_id
    uint32_t i1 = static_cast<uint32_t>(lane_id);
    uint32_t i0 = (i1 + 31u) & 31u;
    uint32_t a = tile_u32[i0];
    uint32_t b = tile_u32[i1];
    uint32_t s;
    HF_FSHF_IMM(s, b, a, 20);
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    half2 f00 = decode_mul1_2_u16_hi<false, false>(s >> 8, s >> 4);
    half2 f01 = decode_mul1_2_u16_hi<false, true>(s, b);
    half2 f10 = decode_mul1_2_u16_hi<false, false>(b >> 12, b >> 8);
    half2 f11 = decode_mul1_2_u16_hi<false, false>(b >> 4, b);
#else
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = b & 0xFFFFu;
    HF_BFE16_IMM(w6, b, 4);
    HF_BFE16_IMM(w5, b, 8);
    HF_BFE16_IMM(w4, b, 12);
    HF_BFE16_IMM(w3, b, 16);
    w2 = s & 0xFFFFu;
    HF_BFE16_IMM(w1, s, 4);
    HF_BFE16_IMM(w0, s, 8);

    half2 f00 = decode_mul1_2(w0, w1);
    half2 f01 = decode_mul1_2(w2, w3);
    half2 f10 = decode_mul1_2(w4, w5);
    half2 f11 = decode_mul1_2(w6, w7);
#endif

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

__device__ __forceinline__ void dq8_mul1_6bit_mma_a(
    const uint32_t* __restrict__ tile_u32,
    const Dq6LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    uint32_t u0 = tile_u32[m.idx0];
    uint32_t u1 = tile_u32[m.idx1];
    uint32_t u2 = tile_u32[m.idx2];
    uint32_t lo  = __funnelshift_r(u2, u1, m.sh);
    uint32_t mid = __funnelshift_r(u1, u0, m.sh);
    uint32_t m0;
    HF_FSHF_IMM(m0, lo, mid, 18);
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    half2 f00 = decode_mul1_2_u16_hi<false, false>(mid >> 10, mid >> 4);
    half2 f01 = decode_mul1_2_u16_hi<false, false>(m0 >> 12, m0 >> 6);
    half2 f10 = decode_mul1_2_u16_hi<false, false>(m0, lo >> 12);
    half2 f11 = decode_mul1_2_u16_hi<false, false>(lo >> 6, lo);
#else
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = lo & 0xFFFFu;
    HF_BFE16_IMM(w6, lo, 6);
    HF_BFE16_IMM(w5, lo, 12);
    w4 = m0 & 0xFFFFu;
    HF_BFE16_IMM(w3, m0, 6);
    HF_BFE16_IMM(w2, m0, 12);
    HF_BFE16_IMM(w1, mid, 4);
    HF_BFE16_IMM(w0, mid, 10);

    half2 f00 = decode_mul1_2(w0, w1);
    half2 f01 = decode_mul1_2(w2, w3);
    half2 f10 = decode_mul1_2(w4, w5);
    half2 f11 = decode_mul1_2(w6, w7);
#endif

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

template <bool NT = false>
__device__ __forceinline__ void dq8_mul1_5bit_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    const Dq5LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3);

template <bool NT = false>
__device__ __forceinline__ void dq8_exl3_8bit_vara_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3);

template <int K_BITS, bool NT = false>
__device__ __forceinline__ void dq8_mul1_bits_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Dq6LaneMeta& m6,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3);

// Also unpack directly to FragB layout (f00, f01, f10, f11) for Smem-staged prefill
template <int K_BITS>
__device__ __forceinline__ void dq8_mul1_fragb(
    const uint32_t* __restrict__ tile_u32,
    int lane_id,
    const Dq6LaneMeta& m6,
    half2& f00, half2& f01, half2& f10, half2& f11
) {
    uint32_t a0, a1, a2, a3;
    if constexpr (K_BITS == 4) {
        dq8_mul1_4bit_mma_a(tile_u32, lane_id, a0, a1, a2, a3);
    } else if constexpr (K_BITS == 6) {
        dq8_mul1_6bit_mma_a(tile_u32, m6, a0, a1, a2, a3);
    } else if constexpr (K_BITS == 1) {
        dq8_mul1_1bit_mma_a(tile_u32, lane_id, a0, a1, a2, a3);
    } else if constexpr (K_BITS == 2) {
        dq8_mul1_2bit_mma_a(tile_u32, lane_id, a0, a1, a2, a3);
    } else if constexpr (K_BITS == 3) {
        dq8_mul1_3bit_mma_a(tile_u32, lane_id, a0, a1, a2, a3);
    } else if constexpr (K_BITS == 5) {
        const Dq5LaneMeta m5(lane_id);
        dq8_mul1_5bit_mma_a(tile_u32, m5, a0, a1, a2, a3);
    } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 35) {
        const Dq5LaneMeta m5(lane_id);
        dq8_mul1_bits_mma_a<K_BITS, false>(tile_u32, lane_id, m5, m6, a0, a1, a2, a3);
    } else {
        dq8_exl3_8bit_vara_mma_a(tile_u32, lane_id, a0, a1, a2, a3);
    }
    f00 = *reinterpret_cast<const half2*>(&a0);
    f10 = *reinterpret_cast<const half2*>(&a1);
    f01 = *reinterpret_cast<const half2*>(&a2);
    f11 = *reinterpret_cast<const half2*>(&a3);
}

// Exact warp-level WHT-128 butterfly (32 threads x 4 floats = 128 elements),
// matching ExLlamaV3 hadamard_inner.cuh bit-for-bit.
__device__ __forceinline__ void wht128_warp_f32(float& v0, float& v1, float& v2, float& v3, int lane_id) {
    // 4-element in-thread WHT
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    // 32-element across-warp WHT
    // Note: Keep __shfl_xor_sync (NOT explicit __builtin_amdgcn_ds_swizzle) on gfx1100:
    // ROCm 10.3/Clang 24 lowers it to DPP (quad_perm/row_xmask) + v_permlanex16_b32 with
    // 0 ds_bpermute, 0 ds_swizzle, and 0 lgkmcnt waits (W33-3 verified -232 waits on db_bm256).
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        uint32_t i0 = __float_as_uint(h0);
        uint32_t i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2);
        uint32_t i3 = __float_as_uint(h3);
        uint64_t p01 = static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32);
        uint64_t p23 = static_cast<uint64_t>(i2) | (static_cast<uint64_t>(i3) << 32);
        uint64_t q01 = __shfl_xor_sync(0xFFFFFFFFu, p01, stride);
        uint64_t q23 = __shfl_xor_sync(0xFFFFFFFFu, p23, stride);
        float q0 = __uint_as_float(static_cast<uint32_t>(q01 & 0xFFFFFFFFu));
        float q1 = __uint_as_float(static_cast<uint32_t>(q01 >> 32));
        float q2 = __uint_as_float(static_cast<uint32_t>(q23 & 0xFFFFFFFFu));
        float q3 = __uint_as_float(static_cast<uint32_t>(q23 >> 32));
        uint32_t sign_mask = (lane_id & stride) ? 0x80000000u : 0u;
        h0 = __uint_as_float(i0 ^ sign_mask) + q0;
        h1 = __uint_as_float(i1 ^ sign_mask) + q1;
        h2 = __uint_as_float(i2 ^ sign_mask) + q2;
        h3 = __uint_as_float(i3 ^ sign_mask) + q3;
    }

    v0 = h0 * WHT128_RSCALE;
    v1 = h1 * WHT128_RSCALE;
    v2 = h2 * WHT128_RSCALE;
    v3 = h3 * WHT128_RSCALE;
}

#if defined(__HIP_PLATFORM_AMD__)
// Hardware v_dot2_f32_f16 (single-instruction FP16 dot2 -> FP32 accumulate on RDNA2/3/3.5/4).
using hf_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2_f16_acc(uint32_t u, uint32_t v, float acc) {
#if (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(hf_f16x2_t, u),
                                  __builtin_bit_cast(hf_f16x2_t, v),
                                  acc, false);
#else
    const float2 fu = __half22float2(*reinterpret_cast<const half2*>(&u));
    const float2 fv = __half22float2(*reinterpret_cast<const half2*>(&v));
    return fmaf(fu.x, fv.x, fmaf(fu.y, fv.y, acc));
#endif
}

// Native RDNA3 / RDNA3.5 (gfx11) and RDNA4 (gfx12) Wave32 16x16x16 FP16->FP32 WMMA helpers.
// Note: clang's host pass does not define __gfx11xx__/__gfx12xx__, so CMake defines
// NEFON_HIP_WMMA_GFX11 / NEFON_HIP_WMMA_GFX12 and the builtin call is guarded by __HIP_DEVICE_COMPILE__.
#if defined(NEFON_HIP_WMMA_GFX11) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define NEFON_HIP_HAS_WMMA 1
using wmma_hv_t = _Float16 __attribute__((ext_vector_type(16)));
using wmma_fv8_t = float __attribute__((ext_vector_type(8)));
using wmma_u32x8_t = uint32_t __attribute__((ext_vector_type(8)));

template <bool NT = false>
__device__ __forceinline__ wmma_hv_t ld_wmma_hv(const void* p, int /*hi*/) {
    const uint4 a = ld_weight<NT>(reinterpret_cast<const uint4*>(p));
    const uint4 b = ld_weight<NT>(reinterpret_cast<const uint4*>(p) + 1);
    wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_hv_t, v);
}

__device__ __forceinline__ wmma_fv8_t wmma_f16_f32_16x16x16(wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Prevent LLVM -O3 from sinking v_wmma into divergent lane-predicated blocks (e.g. if (l16 < 8)).
    wmma_fv8_t res = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    asm volatile("" : "+v"(res));
    return res;
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ int wmma_acc_row(int i, int hi) { return 2 * i + hi; }

#elif defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
#define NEFON_HIP_HAS_WMMA 1
using wmma_hv_t = _Float16 __attribute__((ext_vector_type(8)));
using wmma_fv8_t = float __attribute__((ext_vector_type(8)));

template <bool NT = false>
__device__ __forceinline__ wmma_hv_t ld_wmma_hv(const void* p, int hi) {
    const uint4 a = ld_weight<NT>(reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(p) + hi * 8));
    return __builtin_bit_cast(wmma_hv_t, a);
}

__device__ __forceinline__ wmma_fv8_t wmma_f16_f32_16x16x16(wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    wmma_fv8_t res = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    asm volatile("" : "+v"(res));
    return res;
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ int wmma_acc_row(int i, int hi) { return 8 * hi + i; }
#else
#define NEFON_HIP_HAS_WMMA 0
#endif

// R10-1 P4 Win B opt-in lane bijection for zero-LDS 6-ds_bpermute m16n8k16 -> wmma_hv_t transpose.
// Inverse: ((d & 3) << 3) | (d >> 2). When dq8 decodes at dl = exl3_perm_lane_r10(lane),
// lane l holds (a0=(g,c), a1=(g+8,c), a2=(g,c+4), a3=(g+8,c+4)) with g = l&7, c = l>>3.
__host__ __device__ __forceinline__ int exl3_perm_lane_r10(int l) {
    return ((l & 7) << 2) | (l >> 3);
}

#if NEFON_HIP_HAS_WMMA
// Optimal zero-LDS transpose for m16n8k16 Operand-A registers pre-loaded under exl3_perm_lane_r10(lane)
// into native RDNA3/3.5/4 Wave32 16x16x16 WMMA operand layout:
//   - gfx11 (8 u32/lane): 6 ds_bpermute + 14 v_cndmask (info-theoretic lower bound (256-64)/32 = 6 vs 16).
//   - gfx12 (4 u32/lane): 4 ds_bpermute (2x xor(8) + 2x xor(16)).
// Caller MUST pass hardware lane id (threadIdx.x & 31) as `lane`, and MUST decode (a0,a1,a2,a3)
// using permuted lane index exl3_perm_lane_r10(lane).
__device__ __forceinline__ wmma_hv_t exl3_m16n8k16_to_wmma_6bpermute(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int lane
) {
    const bool c0 = ((lane & 8) != 0);
    const bool c1 = ((lane & 16) != 0);
    // Step 1: 2x shfl_xor(8) + 6x v_cndmask (send polarity: c0==0 ? a1 : a0, c0==0 ? a3 : a2).
    const uint32_t send_lo = c0 ? a0 : a1;
    const uint32_t send_hi = c0 ? a2 : a3;
    const uint32_t recv_lo = __shfl_xor(send_lo, 8, 32);
    const uint32_t recv_hi = __shfl_xor(send_hi, 8, 32);
    const uint32_t s0 = c0 ? recv_lo : a0;
    const uint32_t s1 = c0 ? a1      : recv_lo;
    const uint32_t s2 = c0 ? recv_hi : a2;
    const uint32_t s3 = c0 ? a3      : recv_hi;
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t p0 = __shfl_xor(c1 ? s0 : s2, 16, 32);
    const uint32_t p1 = __shfl_xor(c1 ? s1 : s3, 16, 32);
    uint4 u = make_uint4(
        c1 ? p0 : s0,
        c1 ? p1 : s1,
        c1 ? s2 : p0,
        c1 ? s3 : p1
    );
    return __builtin_bit_cast(wmma_hv_t, u);
#else
    // Step 2: 4x shfl_xor(16) + 8x v_cndmask -> exact cols 0..7 of row (lane & 15).
    const uint32_t p0 = __shfl_xor(s0, 16, 32);
    const uint32_t p1 = __shfl_xor(s1, 16, 32);
    const uint32_t p2 = __shfl_xor(s2, 16, 32);
    const uint32_t p3 = __shfl_xor(s3, 16, 32);
    wmma_u32x8_t v = {
        c1 ? p0 : s0,
        c1 ? p1 : s1,
        c1 ? s0 : p0,
        c1 ? s1 : p1,
        c1 ? p2 : s2,
        c1 ? p3 : s3,
        c1 ? s2 : p2,
        c1 ? s3 : p3
    };
    return __builtin_bit_cast(wmma_hv_t, v);
#endif
}

// Convert Ampere m16n8k16 Operand-A registers (a0,a1,a2,a3 holding W[16][16] across the warp)
// into native RDNA3/3.5/4 Wave32 16x16x16 WMMA operand layout (zero shared memory).
// Note: use an opaque mask barrier so LLVM -O3 cannot sink __shfl (ds_bpermute) into a
// divergent branch where source lanes would be masked off in EXEC.
__device__ __forceinline__ wmma_hv_t mma_a_to_wmma_hv(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int lane
) {
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const int l16 = lane & 15;
    const int g_src = l16 & 7;
    const int base = g_src << 2;
    uint32_t m = (l16 >= 8) ? 0xFFFFFFFFu : 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(m));
#endif
    auto sel = [m](uint32_t lo, uint32_t hi_v) -> uint32_t {
        return (lo & ~m) | (hi_v & m);
    };
    const int hi = lane >> 4;
    const uint32_t s0_lo = hi ? a2 : a0;
    const uint32_t s0_hi = hi ? a3 : a1;
    uint32_t r0 = __shfl(s0_lo, base | 0, 32), r1 = __shfl(s0_lo, base | 1, 32);
    uint32_t r2 = __shfl(s0_lo, base | 2, 32), r3 = __shfl(s0_lo, base | 3, 32);
    uint32_t h0 = __shfl(s0_hi, base | 0, 32), h1 = __shfl(s0_hi, base | 1, 32);
    uint32_t h2 = __shfl(s0_hi, base | 2, 32), h3 = __shfl(s0_hi, base | 3, 32);
    uint4 u = make_uint4(sel(r0, h0), sel(r1, h1), sel(r2, h2), sel(r3, h3));
    return __builtin_bit_cast(wmma_hv_t, u);
#elif !defined(NEFON_EXL3_DISABLE_6BPERMUTE)
    // R10-1 P4: Gather into exl3_perm_lane_r10 order (4 ds_bpermute) then run optimal 6-ds_bpermute
    // transpose -> 10 ds_bpermute total vs 16 (-37.5%), bit-exact drop-in for unpermuted callers.
    const int src = exl3_perm_lane_r10(lane);
    return exl3_m16n8k16_to_wmma_6bpermute(
        __shfl(a0, src, 32),
        __shfl(a1, src, 32),
        __shfl(a2, src, 32),
        __shfl(a3, src, 32),
        lane
    );
#else
    const int l16 = lane & 15;
    const int g_src = l16 & 7;
    const int base = g_src << 2;
    uint32_t m = (l16 >= 8) ? 0xFFFFFFFFu : 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(m));
#endif
    auto sel = [m](uint32_t lo, uint32_t hi_v) -> uint32_t {
        return (lo & ~m) | (hi_v & m);
    };
    uint32_t r0 = __shfl(a0, base | 0, 32), r1 = __shfl(a0, base | 1, 32);
    uint32_t r2 = __shfl(a0, base | 2, 32), r3 = __shfl(a0, base | 3, 32);
    uint32_t h0 = __shfl(a1, base | 0, 32), h1 = __shfl(a1, base | 1, 32);
    uint32_t h2 = __shfl(a1, base | 2, 32), h3 = __shfl(a1, base | 3, 32);
    uint32_t r4 = __shfl(a2, base | 0, 32), r5 = __shfl(a2, base | 1, 32);
    uint32_t r6 = __shfl(a2, base | 2, 32), r7 = __shfl(a2, base | 3, 32);
    uint32_t h4 = __shfl(a3, base | 0, 32), h5 = __shfl(a3, base | 1, 32);
    uint32_t h6 = __shfl(a3, base | 2, 32), h7 = __shfl(a3, base | 3, 32);
    wmma_u32x8_t v = {
        sel(r0, h0), sel(r1, h1), sel(r2, h2), sel(r3, h3),
        sel(r4, h4), sel(r5, h5), sel(r6, h6), sel(r7, h7)
    };
    return __builtin_bit_cast(wmma_hv_t, v);
#endif
}

// Fast per-warp LDS transpose for Ampere m16n8k16 Operand-A -> gfx11/gfx12 16x16x16 WMMA operand.
// Replaces 16 ds_bpermute instructions with 4 ds_write_b32 + 2 ds_read_b128 (0 bank conflicts with stride 12).
__device__ __forceinline__ wmma_hv_t mma_a_to_wmma_hv_lds(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int lane, uint32_t (*s_w)[12]
) {
    const int wr  = lane >> 2;
    const int wc  = lane & 3;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    s_w[wr][wc]         = a0;
    s_w[wr + 8][wc]     = a1;
    s_w[wr][wc + 4]     = a2;
    s_w[wr + 8][wc + 4] = a3;
#if defined(NEFON_HIP_WMMA_GFX11)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
    __syncthreads();
#endif
    const wmma_hv_t res = ld_wmma_hv(&s_w[l16][0], hi);
#if defined(NEFON_HIP_WMMA_GFX11)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
    __syncthreads();
#endif
    return res;
}

// Ping-pong variant of mma_a_to_wmma_hv_lds: caller alternates between two disjoint s_w[2][16][12]
// slots per iteration so the trailing waitcnt/barrier is eliminated (1 stall instead of 2).
__device__ __forceinline__ wmma_hv_t mma_a_to_wmma_hv_lds_pp(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int lane, uint32_t (*s_w)[12]
) {
    const int wr  = lane >> 2;
    const int wc  = lane & 3;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    s_w[wr][wc]         = a0;
    s_w[wr + 8][wc]     = a1;
    s_w[wr][wc + 4]     = a2;
    s_w[wr + 8][wc + 4] = a3;
#if defined(NEFON_HIP_WMMA_GFX11)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
    __syncthreads();
#endif
    return ld_wmma_hv(&s_w[l16][0], hi);
}

__device__ __forceinline__ void mma_a_to_wmma_hv_lds_store(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int lane, uint32_t (*s_w)[12]
) {
    const int wr = lane >> 2;
    const int wc = lane & 3;
    s_w[wr][wc]         = a0;
    s_w[wr + 8][wc]     = a1;
    s_w[wr][wc + 4]     = a2;
    s_w[wr + 8][wc + 4] = a3;
}

// Convert Ampere m16n8k16 Operand-B registers (b0,b1 holding 8 rows x 16 cols across the warp)
// into native 16x16x16 WMMA operand layout (rows 0..7 valid, rows 8..15 zero-padded).
__device__ __forceinline__ wmma_hv_t mma_b8_to_wmma_hv(uint32_t b0, uint32_t b1, int lane) {
    const int l16 = lane & 15;
    const int base = (l16 & 7) << 2;
    uint32_t m = (l16 < 8) ? 0xFFFFFFFFu : 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(m));
#endif
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const int hi = lane >> 4;
    const uint32_t s = hi ? b1 : b0;
    uint32_t r0 = __shfl(s, base | 0, 32), r1 = __shfl(s, base | 1, 32);
    uint32_t r2 = __shfl(s, base | 2, 32), r3 = __shfl(s, base | 3, 32);
    uint4 u = make_uint4(r0 & m, r1 & m, r2 & m, r3 & m);
    return __builtin_bit_cast(wmma_hv_t, u);
#else
    uint32_t r0 = __shfl(b0, base | 0, 32), r1 = __shfl(b0, base | 1, 32);
    uint32_t r2 = __shfl(b0, base | 2, 32), r3 = __shfl(b0, base | 3, 32);
    uint32_t r4 = __shfl(b1, base | 0, 32), r5 = __shfl(b1, base | 1, 32);
    uint32_t r6 = __shfl(b1, base | 2, 32), r7 = __shfl(b1, base | 3, 32);
    wmma_u32x8_t v = {
        r0 & m, r1 & m, r2 & m, r3 & m,
        r4 & m, r5 & m, r6 & m, r7 & m
    };
    return __builtin_bit_cast(wmma_hv_t, v);
#endif
}
#endif

// Wave32 HIP implementations matching exact PTX mma.sync.aligned.m16n8k* fragment layouts.
__device__ __forceinline__ uint32_t f32_to_tf32_rna(float x) {
    return __float_as_uint(x);
}

__device__ __forceinline__ void mma_m16n8k8_f32_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const float fa0 = __uint_as_float(a0);
    const float fa1 = __uint_as_float(a1);
    const float fa2 = __uint_as_float(a2);
    const float fa3 = __uint_as_float(a3);
    const float fb0 = __uint_as_float(b0);
    const float fb1 = __uint_as_float(b1);

    #pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
        const int src_a  = (g << 2) | kg;
        const int src_b0 = (t << 3) | kg;
        const int src_b1 = src_b0 | 4;

        const float ra0 = __shfl(fa0, src_a, 32);
        const float ra1 = __shfl(fa1, src_a, 32);
        const float ra2 = __shfl(fa2, src_a, 32);
        const float ra3 = __shfl(fa3, src_a, 32);

        const float rb0_0 = __shfl(fb0, src_b0, 32);
        const float rb1_0 = __shfl(fb1, src_b0, 32);
        const float rb0_1 = __shfl(fb0, src_b1, 32);
        const float rb1_1 = __shfl(fb1, src_b1, 32);

        d0 = fmaf(ra0, rb0_0, fmaf(ra2, rb1_0, d0));
        d1 = fmaf(ra0, rb0_1, fmaf(ra2, rb1_1, d1));
        d2 = fmaf(ra1, rb0_0, fmaf(ra3, rb1_0, d2));
        d3 = fmaf(ra1, rb0_1, fmaf(ra3, rb1_1, d3));
    }
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int g = lane >> 2;
    const int t = lane & 3;

    #pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
        const int src_a  = (g << 2) | kg;
        const int src_b0 = (t << 3) | kg;
        const int src_b1 = src_b0 | 4;

        const uint32_t ra0 = __shfl(a0, src_a, 32);
        const uint32_t ra1 = __shfl(a1, src_a, 32);
        const uint32_t ra2 = __shfl(a2, src_a, 32);
        const uint32_t ra3 = __shfl(a3, src_a, 32);

        const uint32_t rb0_0 = __shfl(b0, src_b0, 32);
        const uint32_t rb1_0 = __shfl(b1, src_b0, 32);
        const uint32_t rb0_1 = __shfl(b0, src_b1, 32);
        const uint32_t rb1_1 = __shfl(b1, src_b1, 32);

        d0 = dot2_f16_acc(ra0, rb0_0, dot2_f16_acc(ra2, rb1_0, d0));
        d1 = dot2_f16_acc(ra0, rb0_1, dot2_f16_acc(ra2, rb1_1, d1));
        d2 = dot2_f16_acc(ra1, rb0_0, dot2_f16_acc(ra3, rb1_0, d2));
        d3 = dot2_f16_acc(ra1, rb0_1, dot2_f16_acc(ra3, rb1_1, d3));
    }
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d01));
    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d23));
    mma_m16n8k16_f32_f16(f01.x, f01.y, f23.x, f23.y, a0, a1, a2, a3, b0, b1);
    half2 h01 = __float22half2_rn(f01);
    half2 h23 = __float22half2_rn(f23);
    d01 = *reinterpret_cast<const uint32_t*>(&h01);
    d23 = *reinterpret_cast<const uint32_t*>(&h23);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(glob_ptr);
}

__device__ __forceinline__ void cp_async_commit() {}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {}
#else
// Inline PTX mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 (sm_80/sm_86 71-TFLOPS TF32!)
__device__ __forceinline__ uint32_t f32_to_tf32_rna(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_m16n8k8_f32_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Inline PTX mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Portable CUDA fallback matching HIP RDNA3/4 Wave32 16x16x16 WMMA API/semantics:
//   a: lane (l16 = lane & 15) holds A[l16, 0..15] (16 halfs, replicated across hi=0,1).
//   b: lane (l16 = lane & 15) holds B[l16, 0..15] (16 halfs, computes C = A * B^T).
//   c: lane ((hi << 4) | l16) holds C[row = 8*hi + i, col = l16] for i in 0..7.
struct wmma_hv_t {
    uint32_t w[8];
    __device__ __forceinline__ half& operator[](int i) { return reinterpret_cast<half*>(w)[i]; }
    __device__ __forceinline__ const half& operator[](int i) const { return reinterpret_cast<const half*>(w)[i]; }
};

struct wmma_fv8_t {
    float v[8];
    __device__ __forceinline__ float& operator[](int i) { return v[i]; }
    __device__ __forceinline__ const float& operator[](int i) const { return v[i]; }
};

template <bool NT = false>
__device__ __forceinline__ wmma_hv_t ld_wmma_hv(const void* p, int /*hi*/) {
    const uint4 a = ld_weight<NT>(reinterpret_cast<const uint4*>(p));
    const uint4 b = ld_weight<NT>(reinterpret_cast<const uint4*>(p) + 1);
    wmma_hv_t res;
    res.w[0] = a.x; res.w[1] = a.y; res.w[2] = a.z; res.w[3] = a.w;
    res.w[4] = b.x; res.w[5] = b.y; res.w[6] = b.z; res.w[7] = b.w;
    return res;
}

__device__ __forceinline__ int wmma_acc_row(int i, int hi) { return 8 * hi + i; }

__device__ __forceinline__ wmma_fv8_t wmma_f16_f32_16x16x16(wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c) {
    auto shfl_w4 = [](const uint32_t* w, int src, int sel) -> uint32_t {
        const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, w[0], src);
        const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, w[1], src);
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, w[2], src);
        const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, w[3], src);
        return (sel & 2) ? ((sel & 1) ? s3 : s2) : ((sel & 1) ? s1 : s0);
    };
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint32_t a0 = shfl_w4(a.w,     g,     t);
    const uint32_t a1 = shfl_w4(a.w,     g + 8, t);
    const uint32_t a2 = shfl_w4(a.w + 4, g,     t);
    const uint32_t a3 = shfl_w4(a.w + 4, g + 8, t);
    const uint32_t b0_lo = shfl_w4(b.w,     g,     t);
    const uint32_t b1_lo = shfl_w4(b.w + 4, g,     t);
    const uint32_t b0_hi = shfl_w4(b.w,     g + 8, t);
    const uint32_t b1_hi = shfl_w4(b.w + 4, g + 8, t);

    float d0_lo = 0.0f, d1_lo = 0.0f, d2_lo = 0.0f, d3_lo = 0.0f;
    float d0_hi = 0.0f, d1_hi = 0.0f, d2_hi = 0.0f, d3_hi = 0.0f;
    mma_m16n8k16_f32_f16(d0_lo, d1_lo, d2_lo, d3_lo, a0, a1, a2, a3, b0_lo, b1_lo);
    mma_m16n8k16_f32_f16(d0_hi, d1_hi, d2_hi, d3_hi, a0, a1, a2, a3, b0_hi, b1_hi);

    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const bool n_hi  = (l16 >= 8);
    const bool c_odd = ((l16 & 1) != 0);
    const int t_src  = (l16 & 7) >> 1;
    wmma_fv8_t out = c;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int src = (i << 2) | t_src;
        const float v0l = __shfl_sync(0xFFFFFFFFu, d0_lo, src);
        const float v1l = __shfl_sync(0xFFFFFFFFu, d1_lo, src);
        const float v2l = __shfl_sync(0xFFFFFFFFu, d2_lo, src);
        const float v3l = __shfl_sync(0xFFFFFFFFu, d3_lo, src);
        const float v0h = __shfl_sync(0xFFFFFFFFu, d0_hi, src);
        const float v1h = __shfl_sync(0xFFFFFFFFu, d1_hi, src);
        const float v2h = __shfl_sync(0xFFFFFFFFu, d2_hi, src);
        const float v3h = __shfl_sync(0xFFFFFFFFu, d3_hi, src);
        const float vlo = hi ? (c_odd ? v3l : v2l) : (c_odd ? v1l : v0l);
        const float vhi = hi ? (c_odd ? v3h : v2h) : (c_odd ? v1h : v0h);
        out.v[i] += n_hi ? vhi : vlo;
    }
    return out;
}

// GA102 full-rate 142-TFLOPS mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%0, %1};\n"
        : "+r"(d01), "+r"(d23)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// cp.async.cg.shared.global (16-byte global -> shared bypass L1)
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(glob_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}
#endif

__device__ __forceinline__ void dq8_mul1_5bit_from_regs(
    uint32_t lo0, uint32_t hi0, uint32_t lo1, uint32_t hi1,
    const Dq5LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    // m.sh[h] is always in [0..31], and the four 16-bit windows at +0, +5, +10, +15
    // span only 31 bits ([sh .. sh+30]), so one 32-bit funnel shift suffices per half.
    const uint32_t v0 = __funnelshift_r(hi0, lo0, m.sh[0]);
    const uint32_t v1 = __funnelshift_r(hi1, lo1, m.sh[1]);
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    const half2 f00 = decode_mul1_2_u16_hi<false, false>(v0 >> 15, v0 >> 10);
    const half2 f01 = decode_mul1_2_u16_hi<false, false>(v0 >> 5, v0);
    const half2 f10 = decode_mul1_2_u16_hi<false, false>(v1 >> 15, v1 >> 10);
    const half2 f11 = decode_mul1_2_u16_hi<false, false>(v1 >> 5, v1);
#else
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    HF_BFE16_IMM(w0, v0, 15);
    HF_BFE16_IMM(w1, v0, 10);
    HF_BFE16_IMM(w2, v0,  5);
    w3 = v0 & 0xFFFFu;
    HF_BFE16_IMM(w4, v1, 15);
    HF_BFE16_IMM(w5, v1, 10);
    HF_BFE16_IMM(w6, v1,  5);
    w7 = v1 & 0xFFFFu;
    const half2 f00 = decode_mul1_2_u16(w0, w1);
    const half2 f01 = decode_mul1_2_u16(w2, w3);
    const half2 f10 = decode_mul1_2_u16(w4, w5);
    const half2 f11 = decode_mul1_2_u16(w6, w7);
#endif
    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

template <bool NT>
__device__ __forceinline__ void dq8_mul1_5bit_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    const Dq5LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t lo0 = ld_weight<NT>(tile_ptr + m.idx0[0]);
    const uint32_t hi0 = ld_weight<NT>(tile_ptr + m.idx2[0]);
    const uint32_t lo1 = ld_weight<NT>(tile_ptr + m.idx0[1]);
    const uint32_t hi1 = ld_weight<NT>(tile_ptr + m.idx2[1]);
    dq8_mul1_5bit_from_regs(lo0, hi0, lo1, hi1, m, a0, a1, a2, a3);
}

// Vectorized K=8 decode: 1x coalesced 64-bit uint2 load + 1x warp shuffle
template <bool NT>
__device__ __forceinline__ void dq8_exl3_8bit_vara_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint2 v = ld_weight<NT>(reinterpret_cast<const uint2*>(tile_ptr) + lane_id);
    const uint32_t u1 = v.x;
    const uint32_t u2 = v.y;
    const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, u2, (lane_id + 31) & 31);
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    half2 f00 = decode_mul1_2_u16_hi<false, true>(__funnelshift_r(u1, u0, 24u), u1);
    half2 f01 = decode_mul1_2_u16_hi<false, false>(u1 >> 8, u1);
    half2 f10 = decode_mul1_2_u16_hi<false, true>(__funnelshift_r(u2, u1, 24u), u2);
    half2 f11 = decode_mul1_2_u16_hi<false, false>(u2 >> 8, u2);
#else
    uint32_t w0 = __funnelshift_r(u1, u0, 24u) & 0xFFFFu;
    uint32_t w1 = u1 >> 16;
    uint32_t w2 = (u1 >> 8) & 0xFFFFu;
    uint32_t w3 = u1 & 0xFFFFu;
    uint32_t w4 = __funnelshift_r(u2, u1, 24u) & 0xFFFFu;
    uint32_t w5 = u2 >> 16;
    uint32_t w6 = (u2 >> 8) & 0xFFFFu;
    uint32_t w7 = u2 & 0xFFFFu;

    half2 f00 = decode_mul1_2_u16(w0, w1);
    half2 f01 = decode_mul1_2_u16(w2, w3);
    half2 f10 = decode_mul1_2_u16(w4, w5);
    half2 f11 = decode_mul1_2_u16(w6, w7);
#endif

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Compile-time 16-bit unsigned bitfield extract (safe for template expression POS on both HIP & CUDA).
template <int POS>
__device__ __forceinline__ uint32_t exl3_bfe16_const(uint32_t src) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_ubfe(src, static_cast<uint32_t>(POS), 16u);
#else
    if constexpr (POS == 0) return src & 0xFFFFu;
    else if constexpr (POS == 16) return src >> 16;
    else if constexpr (POS == 8) return __byte_perm(src, 0u, 0x7721u);
    else {
        uint32_t dst;
        asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(POS));
        return dst;
    }
#endif
}

// Compact 1-register lane extraction metadata for half-bit EXL3 (KA in {1,2,3} -> 1.5, 2.5, 3.5 bpw).
// Packs six 5-bit fields (lo7, hi7, s7, lo3, hi3, s3) into 30 bits; matches upstream DqLaneMeta<KA, true>.
template <int KA>
struct DqHalfLaneMeta {
    uint32_t p0;
    __device__ __forceinline__ explicit DqHalfLaneMeta(int lane_id) {
        constexpr int bits2 = 2 * KA + 1;   // 3, 5, 7 bits per two consecutive weights
        constexpr int words = 4 * bits2;    // 12, 20, 28 uint32 per 256-weight tile
        constexpr int gspan = 18 + 3 * KA;  // 21, 24, 27 bits spanned by four 16-bit windows
        const int e7 = ((lane_id << 2) + 4) * bits2 + 128 * bits2;
        const int e3 = e7 - 2 * bits2;
        const uint32_t lo7 = static_cast<uint32_t>(((e7 - gspan) >> 5) % words);
        const uint32_t hi7 = static_cast<uint32_t>(((e7 - 1) >> 5) % words);
        const uint32_t s7  = static_cast<uint32_t>((-e7) & 31);
        const uint32_t lo3 = static_cast<uint32_t>(((e3 - gspan) >> 5) % words);
        const uint32_t hi3 = static_cast<uint32_t>(((e3 - 1) >> 5) % words);
        const uint32_t s3  = static_cast<uint32_t>((-e3) & 31);
        p0 = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
    }
};

// Half-integer bitrate KA + 0.5 (mul1 codebook ONLY), bit-exact with upstream ExLlamaV3 exl3_dq.cuh dq8_half<KA, cb>.
// Even positions carry KA bits, odd positions carry KA + 1 bits (MSB-first, uint16-swapped, tail-biting ring).
//   KA=1 (1.5 bpw, K_BITS=15): 12 u32 = 24 u16 = 48 B/tile
//   KA=2 (2.5 bpw, K_BITS=25): 20 u32 = 40 u16 = 80 B/tile
//   KA=3 (3.5 bpw, K_BITS=35): 28 u32 = 56 u16 = 112 B/tile
template <int KA, bool NT = false>
__device__ __forceinline__ void dq8_half_mul1_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    const DqHalfLaneMeta<KA>& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t lo7 = m.p0 & 31u;
    const uint32_t hi7 = (m.p0 >> 5) & 31u;
    const uint32_t s7  = (m.p0 >> 10) & 31u;
    const uint32_t lo3 = (m.p0 >> 15) & 31u;
    const uint32_t hi3 = (m.p0 >> 20) & 31u;
    const uint32_t s3  = (m.p0 >> 25) & 31u;

    const uint32_t a7 = ld_weight<NT>(tile_ptr + lo7);
    const uint32_t b7 = ld_weight<NT>(tile_ptr + hi7);
    const uint32_t t7 = __funnelshift_r(b7, a7, s7);
    const uint32_t a3w = ld_weight<NT>(tile_ptr + lo3);
    const uint32_t b3w = ld_weight<NT>(tile_ptr + hi3);
    const uint32_t t3  = __funnelshift_r(b3w, a3w, s3);

#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    const half2 f00 = decode_mul1_2_u16_hi<false, false>(t3 >> (3 * KA + 2), t3 >> (2 * KA + 1));
    const half2 f01 = decode_mul1_2_u16_hi<false, false>(t3 >> (KA + 1), t3);
    const half2 f10 = decode_mul1_2_u16_hi<false, false>(t7 >> (3 * KA + 2), t7 >> (2 * KA + 1));
    const half2 f11 = decode_mul1_2_u16_hi<false, false>(t7 >> (KA + 1), t7);
#else
    const uint32_t w7 = t7 & 0xFFFFu;
    const uint32_t w6 = exl3_bfe16_const<KA + 1>(t7);
    const uint32_t w5 = exl3_bfe16_const<2 * KA + 1>(t7);
    const uint32_t w4 = exl3_bfe16_const<3 * KA + 2>(t7);

    const uint32_t w3 = t3 & 0xFFFFu;
    const uint32_t w2 = exl3_bfe16_const<KA + 1>(t3);
    const uint32_t w1 = exl3_bfe16_const<2 * KA + 1>(t3);
    const uint32_t w0 = exl3_bfe16_const<3 * KA + 2>(t3);

    const half2 f00 = decode_mul1_2_u16(w0, w1);
    const half2 f01 = decode_mul1_2_u16(w2, w3);
    const half2 f10 = decode_mul1_2_u16(w4, w5);
    const half2 f11 = decode_mul1_2_u16(w6, w7);
#endif

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// ============================================================================
// Opus 5.6 Section 4.4: Zero-FP-Op Bias-Free EXL3 Tile Decoder
// ============================================================================
// 3-DWORD window plan (eliminates 64-bit shifts, v_bfe_u32 masks, and all FP ops
// in the inner tile loop). Decodes 8 raw FP16 weights [1024 + s] (0x6400 + s)
// directly into Ampere m16n8k16 Operand-A register layout:
//   a0 = (w0, w1)  row n = lane>>2,     k = (lane&3)*2 + 0..1
//   a1 = (w4, w5)  row n = lane>>2 + 8, k = (lane&3)*2 + 0..1
//   a2 = (w2, w3)  row n = lane>>2,     k = (lane&3)*2 + 8..9
//   a3 = (w6, w7)  row n = lane>>2 + 8, k = (lane&3)*2 + 8..9
// Supported BITS: 1, 15 (1.5), 2, 25 (2.5), 3, 35 (3.5), 4, 5, 6, 8.
// Fold EXL3_MUL1_KINV_F32 into svh and call col0_wht_bias_compensation(...) once
// per row per 128-column WHT block at column 0.

template <int BITS>
struct BiasFreeTileWidth {
    static_assert(BITS == 1 || BITS == 15 || BITS == 2 || BITS == 25 ||
                  BITS == 3 || BITS == 35 || BITS == 4 || BITS == 5 ||
                  BITS == 6 || BITS == 8,
                  "EXL3 bit width must be 1, 15, 2, 25, 3, 35, 4, 5, 6, or 8");
    static constexpr int half_bits =
        (BITS == 15) ? 3 :
        (BITS == 25) ? 5 :
        (BITS == 35) ? 7 : (2 * BITS);
    static constexpr int dwords = 4 * half_bits;
};

template <int BITS>
struct BiasFreeLanePlan {
    static constexpr int R =
        (BITS == 5) ? 4 :
        (BITS == 25 || BITS == 3 || BITS == 35 || BITS == 6 || BITS == 8) ? 3 : 2;
    uint32_t off[R]; // uint32 word indices in the tile ring
    uint32_t sh[2];  // funnel-shift counts (sh[1] reused by 35/5/6 bpw)
};

template <int BITS>
__host__ __device__ __forceinline__ BiasFreeLanePlan<BITS> make_biasfree_lane_plan(int lane_id) {
    BiasFreeLanePlan<BITS> p{};
    constexpr int W  = BiasFreeTileWidth<BITS>::dwords;
    constexpr int HB = BiasFreeTileWidth<BITS>::half_bits;
    if constexpr (BITS == 8) {
        p.off[0] = static_cast<uint32_t>((2 * lane_id + W - 1) % W);
        p.off[1] = static_cast<uint32_t>(2 * lane_id);
        p.off[2] = static_cast<uint32_t>(2 * lane_id + 1);
        p.sh[0] = 0u;
        p.sh[1] = 0u;
        return p;
    } else if constexpr (BITS == 5) {
        const int t_offset = lane_id << 3;
        const int b0_lo = (t_offset + 257) * 5 - 16;
        const int b2_lo = b0_lo + 3 * 5 + 16;
        const int i0_lo = b0_lo >> 5;
        const int i2_lo = (b2_lo - 1) >> 5;
        const int b0_hi = (t_offset + 4 + 257) * 5 - 16;
        const int b2_hi = b0_hi + 3 * 5 + 16;
        const int i0_hi = b0_hi >> 5;
        const int i2_hi = (b2_hi - 1) >> 5;
        p.off[0] = static_cast<uint32_t>(i0_lo % W);
        p.off[1] = static_cast<uint32_t>(i2_lo % W);
        p.off[2] = static_cast<uint32_t>(i0_hi % W);
        p.off[3] = static_cast<uint32_t>(i2_hi % W);
        p.sh[0]  = static_cast<uint32_t>((i2_lo + 1) * 32 - b2_lo);
        p.sh[1]  = static_cast<uint32_t>((i2_hi + 1) * 32 - b2_hi);
        return p;
    } else if constexpr (BITS == 6) {
        const uint32_t idx2 = static_cast<uint32_t>(((48 * lane_id + 1583) >> 5) - 48);
        const uint32_t idx1 = idx2 - 1u;
        const uint32_t idx0 = idx1 ? (idx1 - 1u) : 47u;
        p.off[0] = idx0;
        p.off[1] = idx1;
        p.off[2] = idx2;
        p.sh[0]  = (lane_id & 1) ? 0u : 16u;
        p.sh[1]  = 0u;
        return p;
    } else if constexpr (BITS == 35) {
        const int e  = 4 * (lane_id + 1) * HB;
        const int hi = (e - 1) >> 5;
        const int s  = (-e) & 31;
        p.off[0] = static_cast<uint32_t>((hi + W - 2) % W);
        p.off[1] = static_cast<uint32_t>((hi + W - 1) % W);
        p.off[2] = static_cast<uint32_t>(hi % W);
        p.sh[0]  = static_cast<uint32_t>(s);
        // s in {0,4,8,12,16,20,24,28}: s1 = (s + 14) & 31 is in [14..30] when s<=16
        // (window [e-41..e-14) fits in raw[1],raw[2]), and in [2..10] when s>=20 (fits in raw[0],raw[1]).
        p.sh[1]  = static_cast<uint32_t>((s + 14) & 31);
        return p;
    } else {
        const int e  = 4 * (lane_id + 1) * HB;
        const int hi = (e - 1) >> 5;
        const int s  = (-e) & 31;
        p.off[0] = static_cast<uint32_t>((hi + W - 1) % W);
        p.off[1] = static_cast<uint32_t>(hi % W);
        p.sh[0]  = static_cast<uint32_t>(s);
        p.sh[1]  = 0u;
        if constexpr (BiasFreeLanePlan<BITS>::R == 3) {
            const int s1 = s + 18;
            p.sh[1]  = static_cast<uint32_t>(s1 & 31);
            p.off[2] = (s1 >= 32) ? p.off[0] : p.off[1];
        }
        return p;
    }
}

template <int BITS>
__device__ __forceinline__ void dq8_biasfree_from_regs(
    const uint32_t* raw,
    const BiasFreeLanePlan<BITS>& pl,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    if constexpr (BITS == 8) {
        a0 = decode_mul1_biasfree_pair_u32<false, true>(__funnelshift_r(raw[1], raw[0], 24u), raw[1]);
        a2 = decode_mul1_biasfree_pair_u32<false, false>(raw[1] >> 8, raw[1]);
        a1 = decode_mul1_biasfree_pair_u32<false, true>(__funnelshift_r(raw[2], raw[1], 24u), raw[2]);
        a3 = decode_mul1_biasfree_pair_u32<false, false>(raw[2] >> 8, raw[2]);
    } else if constexpr (BITS == 1) {
        const uint32_t u = __funnelshift_r(raw[1], raw[0], pl.sh[0]);
        a0 = decode_mul1_biasfree_pair_u32<false, false>(u >> 7, u >> 6);
        a2 = decode_mul1_biasfree_pair_u32<false, false>(u >> 5, u >> 4);
        a1 = decode_mul1_biasfree_pair_u32<false, false>(u >> 3, u >> 2);
        a3 = decode_mul1_biasfree_pair_u32<false, false>(u >> 1, u);
    } else if constexpr (BITS == 15) {
        const uint32_t u = __funnelshift_r(raw[1], raw[0], pl.sh[0]);
        a0 = decode_mul1_biasfree_pair_u32<false, false>(u >> 11, u >> 9);
        a2 = decode_mul1_biasfree_pair_u32<false, false>(u >> 8, u >> 6);
        a1 = decode_mul1_biasfree_pair_u32<false, false>(u >> 5, u >> 3);
        a3 = decode_mul1_biasfree_pair_u32<false, false>(u >> 2, u);
    } else if constexpr (BITS == 2) {
        const uint32_t u = __funnelshift_r(raw[1], raw[0], pl.sh[0]);
        a0 = decode_mul1_biasfree_pair_u32<false, false>(u >> 14, u >> 12);
        a2 = decode_mul1_biasfree_pair_u32<false, false>(u >> 10, u >> 8);
        a1 = decode_mul1_biasfree_pair_u32<false, false>(u >> 6, u >> 4);
        a3 = decode_mul1_biasfree_pair_u32<false, false>(u >> 2, u);
    } else if constexpr (BITS == 4) {
        const uint32_t u = raw[1];
        const uint32_t v = __funnelshift_r(u, raw[0], 20u);
        a0 = decode_mul1_biasfree_pair_u32<false, false>(v >> 8, v >> 4);
        a2 = decode_mul1_biasfree_pair_u32<false, true>(v, u);
        a1 = decode_mul1_biasfree_pair_u32<false, false>(u >> 12, u >> 8);
        a3 = decode_mul1_biasfree_pair_u32<false, false>(u >> 4, u);
    } else if constexpr (BITS == 25) {
        const uint32_t u = __funnelshift_r(raw[1], raw[0], pl.sh[0]);
        const uint32_t v = __funnelshift_r(raw[2], raw[0], pl.sh[1]);
        a0 = decode_mul1_biasfree_pair_u32<false, false>(v, u >> 15);
        a2 = decode_mul1_biasfree_pair_u32<false, false>(u >> 13, u >> 10);
        a1 = decode_mul1_biasfree_pair_u32<false, false>(u >> 8, u >> 5);
        a3 = decode_mul1_biasfree_pair_u32<false, false>(u >> 3, u);
    } else if constexpr (BITS == 3) {
        const uint32_t u = __funnelshift_r(raw[1], raw[0], pl.sh[0]);
        const uint32_t v = __funnelshift_r(raw[2], raw[0], pl.sh[1]);
        a0 = decode_mul1_biasfree_pair_u32<false, false>(v >> 3, v);
        a2 = decode_mul1_biasfree_pair_u32<false, false>(u >> 15, u >> 12);
        a1 = decode_mul1_biasfree_pair_u32<false, false>(u >> 9, u >> 6);
        a3 = decode_mul1_biasfree_pair_u32<false, false>(u >> 3, u);
    } else if constexpr (BITS == 35) {
        const uint32_t u = __funnelshift_r(raw[2], raw[1], pl.sh[0]);
        const bool hi_pair = (pl.sh[1] >= 14u);
        const uint32_t v = __funnelshift_r(hi_pair ? raw[2] : raw[1],
                                           hi_pair ? raw[1] : raw[0],
                                           pl.sh[1]);
        a0 = decode_mul1_biasfree_pair_u32<false, false>(v >> 11, v >> 7);
        a2 = decode_mul1_biasfree_pair_u32<false, false>(v >> 4, v);
        a1 = decode_mul1_biasfree_pair_u32<false, false>(u >> 11, u >> 7);
        a3 = decode_mul1_biasfree_pair_u32<false, false>(u >> 4, u);
    } else if constexpr (BITS == 5) {
        const uint32_t v0 = __funnelshift_r(raw[1], raw[0], pl.sh[0]);
        const uint32_t v1 = __funnelshift_r(raw[3], raw[2], pl.sh[1]);
        a0 = decode_mul1_biasfree_pair_u32<false, false>(v0 >> 15, v0 >> 10);
        a2 = decode_mul1_biasfree_pair_u32<false, false>(v0 >> 5, v0);
        a1 = decode_mul1_biasfree_pair_u32<false, false>(v1 >> 15, v1 >> 10);
        a3 = decode_mul1_biasfree_pair_u32<false, false>(v1 >> 5, v1);
    } else { // BITS == 6
        const uint32_t lo  = __funnelshift_r(raw[2], raw[1], pl.sh[0]);
        const uint32_t mid = __funnelshift_r(raw[1], raw[0], pl.sh[0]);
        uint32_t m0;
        HF_FSHF_IMM(m0, lo, mid, 18);
        a0 = decode_mul1_biasfree_pair_u32<false, false>(mid >> 10, mid >> 4);
        a2 = decode_mul1_biasfree_pair_u32<false, false>(m0 >> 12, m0 >> 6);
        a1 = decode_mul1_biasfree_pair_u32<false, false>(m0, lo >> 12);
        a3 = decode_mul1_biasfree_pair_u32<false, false>(lo >> 6, lo);
    }
}

template <int BITS, bool NT = false>
__device__ __forceinline__ void dq8_biasfree_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    const BiasFreeLanePlan<BITS>& pl,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    uint32_t raw[BiasFreeLanePlan<BITS>::R];
    #pragma unroll
    for (int i = 0; i < BiasFreeLanePlan<BITS>::R; ++i) {
        raw[i] = ld_weight<NT>(tile_ptr + pl.off[i]);
    }
    dq8_biasfree_from_regs<BITS>(raw, pl, a0, a1, a2, a3);
}

template <int BITS, bool NT = false>
__device__ __forceinline__ void dq8_biasfree_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    if constexpr (BITS == 8) {
        const uint2 v = ld_weight<NT>(reinterpret_cast<const uint2*>(tile_ptr) + lane_id);
        const uint32_t u1 = v.x;
        const uint32_t u2 = v.y;
        const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, u2, (lane_id + 31) & 31);
        const uint32_t raw[3] = {u0, u1, u2};
        const BiasFreeLanePlan<8> pl{};
        dq8_biasfree_from_regs<8>(raw, pl, a0, a1, a2, a3);
    } else if constexpr (BITS == 4) {
        const uint32_t u1 = ld_weight<NT>(tile_ptr + lane_id);
        const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, u1, (lane_id + 31) & 31);
        const uint32_t raw[2] = {u0, u1};
        const BiasFreeLanePlan<4> pl{};
        dq8_biasfree_from_regs<4>(raw, pl, a0, a1, a2, a3);
    } else {
        const BiasFreeLanePlan<BITS> pl = make_biasfree_lane_plan<BITS>(lane_id);
        dq8_biasfree_mma_a<BITS, NT>(tile_ptr, pl, a0, a1, a2, a3);
    }
}

template <int BITS, bool NT>
__device__ __forceinline__ void dq8_mul1_bits_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Dq6LaneMeta& m6,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    static_assert(BITS == 1 || BITS == 2 || BITS == 3 || BITS == 4 ||
                  BITS == 5 || BITS == 6 || BITS == 8 ||
                  BITS == 15 || BITS == 25 || BITS == 35,
                  "EXL3 bit width must be 1, 2, 3, 4, 5, 6, 8 or half-bit 15/25/35");
    if constexpr (BITS == 1) {
        const uint32_t reg_b = (lane_id < 8) ? ld_weight<NT>(tile_ptr + lane_id) : 0u;
        dq8_mul1_1bit_reg_mma_a(reg_b, lane_id, a0, a1, a2, a3);
    } else if constexpr (BITS == 2) {
        const uint32_t reg_b = (lane_id < 16) ? ld_weight<NT>(tile_ptr + lane_id) : 0u;
        dq8_mul1_2bit_reg_mma_a(reg_b, lane_id, a0, a1, a2, a3);
    } else if constexpr (BITS == 3) {
        dq8_mul1_3bit_reg_mma_a<NT>(tile_ptr, Dq3LaneMeta(lane_id), a0, a1, a2, a3);
    } else if constexpr (BITS == 4) {
        dq8_mul1_4bit_reg_mma_a(ld_weight<NT>(tile_ptr + lane_id), lane_id, a0, a1, a2, a3);
    } else if constexpr (BITS == 5) {
        dq8_mul1_5bit_mma_a<NT>(tile_ptr, m5, a0, a1, a2, a3);
    } else if constexpr (BITS == 6) {
        dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
    } else if constexpr (BITS == 15) {
        dq8_half_mul1_mma_a<1, NT>(tile_ptr, DqHalfLaneMeta<1>(lane_id), a0, a1, a2, a3);
    } else if constexpr (BITS == 25) {
        dq8_half_mul1_mma_a<2, NT>(tile_ptr, DqHalfLaneMeta<2>(lane_id), a0, a1, a2, a3);
    } else if constexpr (BITS == 35) {
        dq8_half_mul1_mma_a<3, NT>(tile_ptr, DqHalfLaneMeta<3>(lane_id), a0, a1, a2, a3);
    } else if constexpr (BITS == 8) {
        dq8_exl3_8bit_vara_mma_a<NT>(tile_ptr, lane_id, a0, a1, a2, a3);
    }
}

} // namespace hf
