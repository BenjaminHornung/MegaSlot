// ============================================================================
// W20-3: gfx1100 Wave32 WMMA GDP-H3 Block-WY prefill (C* = 16, N = 48),
// Core v6 (H_QK = H_V = 24, d_k = 128, d_v = 64, R = 3).
// See nemochonk_gdp_wy_wmma.cuh.
//
// Key W20-3 upgrades over W18-4:
//   1. Kernel 1 (gdp_wy_stage1_T_c16_kernel):
//        * gfx1100 Split-FP16-3 WMMA for K K^T (6 lower tiles) + Q K^T (3 tiles),
//          zero integer '/' or '%' in block Schur merges, 5 s_barrier syncs (down from 18),
//          ~700-1000 insns (down from 4,016).
//        * Block 16x16 inverse via exact FP32 forward substitution (1 lane per column,
//          0 hazards, |T_ij| <= 1, zero blow-up even at beta -> 1, g = 0) followed by
//          exact 3x3 block-matrix Schur formula using Split-FP16-3 WMMA.
//        * Writes FP16 T|GP (4.5 KiB/slot vs 9 KiB -> halves T_scratch HBM traffic
//          864 -> 432 MiB/1K) while keeping W12-0 exact causal cocycle
//          exp(min(G_i - G_j, 0.0f)) in (0, 1] (0 NaN/Inf on fast-decay heads).
//   2. Kernel 2 (gdp_wy_stage23_fused_wmma_c16_kernel):
//        * LDS 64,896 -> 40,640 B (<= 43,690 B -> 3 CTAs/WGP = 6 waves/SIMD) by storing
//          FP16 s_t (4.5 KiB) and aliasing s_red/s_kc onto dead s_k and s_e/s_d onto dead s_q.
//        * Eliminates the 144 scalar s_k FP16->FP32 + split2() ops in (F2) by packing
//          c_j * k_n directly from register in.k during (A) and staging transposed s_kc
//          into dead s_k during (E).
//        * Keeps T|GP as FP16 in (E)/(F1) (2 WMMAs instead of 3 per tile).
//        * VGPR target <= 192 with 0/0 spills.
//   3. 2-pass parallel chunked scan (NEFON_GDP_WY_PAR_SCAN, default 1 when M >= 512):
//        * Splits M=2048 (128 chunks) into G=8 groups x 16 chunks (fits inside scratch_bytes
//          with zero extra VRAM allocation; falls back dynamically to smaller G or 1-pass).
//        * Exact affine recurrence S_{g+1} = S_g R_g + B_g (contraction ||R_g||_2 <= 1,
//          unconditionally stable on fast-decay heads). Pass 1 computes B_g (plus final O_0
//          for g==0) and R_g^T; prefix scans G-1 tiny 64x128x128 GEMMs; Pass 2 runs
//          groups 1..G-1 in parallel starting from exact S_g.
//   4. Optional additive fused entrypoint launch_gdp_wy_fused_conv_gates_c16:
//        * Fuses causal conv1d_silu_k4 + compute_gates directly into Stage 1 and Stage 2+3
//          via <FUSED=true> template specialization (0 overhead on non-fused kernels).
//        * Optional Mamba-2 z-gate + RMSNorm tail when z_gate_f32 != nullptr.
//
// Offline compile (0% GPU):
//   clang++ -x hip --offload-arch=gfx1100 -O3 -std=gnu++20 -mllvm -amdgpu-enable-vopd=0
//           -I nefon/include --cuda-device-only -S nefon/csrc/nemochonk/nemochonk_gdp_wy_wmma.cu
// ============================================================================

#include "nemochonk_gdp_wy_wmma.cuh"
#include "env_compat.hpp"

#if !HF_GDP_WY_WMMA_HAS_HIP
#error "nemochonk_gdp_wy_wmma.cu must be compiled with hipcc (HIP device code)"
#endif

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace hf {
namespace nemochonk {
namespace gdp_wy_wmma {
namespace {

constexpr int kC      = kChunkC;        // 16
constexpr int kN      = kStepsN;        // 48
constexpr int kDK     = kDk;            // 128
constexpr int kDV     = kDv;            // 64
constexpr int kRV     = kR;             // 3
constexpr int kDVRows = kDvRowsPerCta;  // 16
constexpr float kLog2E = 1.44269504088896340736f;  // log2(e): prescale local g/g_cum for exp2f

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }

// Native single-cycle 2^x (v_exp_f32): same fast builtin __expf uses internally,
// without exp2f's subnormal/range guards and without the per-call log2(e) multiply.
__device__ __forceinline__ float gdp_exp2f(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

// ----------------------------------------------------------------------------
// Portable device math helpers (exact mirror of nemochonk_kernels.cu)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float sigmoid_safe_dev(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + __expf(-x)))
                       : (__expf(x) / (1.0f + __expf(x)));
}

__device__ __forceinline__ float silu_safe_dev(float x) {
    return x * sigmoid_safe_dev(x);
}

__device__ __forceinline__ float softplus_safe_dev(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float apply_cder_dev(float g, float ratio) {
    if (ratio > 0.0f && ratio < 1.0f && g < 0.0f) {
        constexpr float kGdpCderGRef = 0.01005033585f;
        const float rg = (-g) / kGdpCderGRef;
        g *= (1.0f - (1.0f - ratio) / (1.0f + rg * rg));
    }
    return g;
}

// ----------------------------------------------------------------------------
// gfx11 Wave32 WMMA helpers (same register layout as mcg_codebook.cuh)
// ----------------------------------------------------------------------------

using wmma_hv_t    = _Float16 __attribute__((ext_vector_type(16)));   // 8 VGPR
using wmma_fv8_t   = float __attribute__((ext_vector_type(8)));        // 8 VGPR
using wmma_u32x8_t = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_fv8_t wmma_f16(wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    wmma_fv8_t res = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    asm volatile("" : "+v"(res));
    return res;
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// Split-FP16-3 tile product: C += A_hi B_hi^T + A_hi B_lo^T + A_lo B_hi^T (3 WMMAs, FP32 acc).
__device__ __forceinline__ wmma_fv8_t wmma_split3(
    wmma_hv_t ah, wmma_hv_t al, wmma_hv_t bh, wmma_hv_t bl, wmma_fv8_t c)
{
    c = wmma_f16(ah, bh, c);
    c = wmma_f16(ah, bl, c);
    c = wmma_f16(al, bh, c);
    return c;
}

// FP16 x Split-FP16-2 tile product: C += A B_hi^T + A B_lo^T (2 WMMAs, FP32 acc).
__device__ __forceinline__ wmma_fv8_t wmma_f16_split2(
    wmma_hv_t a, wmma_hv_t bh, wmma_hv_t bl, wmma_fv8_t c)
{
    c = wmma_f16(a, bh, c);
    c = wmma_f16(a, bl, c);
    return c;
}

// W31-6: ROCm/hrx-system#3582 4-bank-colored WMMA with 4 independent C/D slots.
// W30 validated palette preserved: C/D starts are 8-aligned (mod 8 == 0),
// B starts are mod 8 == 3, A starts are mod 8 == 2.  Packing order is chosen so
// the Stage1 palette (C0, B0/B1, A0/A1) stays low (<= v73) while the full
// Stage23 palette (4 C + 2 B + 8 A slots) fits in v0..v121:
//   C/D slots 0..3: v[0:7], v[8:15], v[16:23], v[24:31]   (mod 8 == 0)
//   B slots 0..1  : v[35:42], v[43:50]                    (mod 8 == 3)
//   A slots 0..7  : v[58:65], v[66:73], v[74:81], v[82:89],
//                   v[90:97], v[98:105], v[106:113], v[114:121] (mod 8 == 2)
// Bit-exact: same instruction and same A-before-B operand order as wmma_f16.
#define GDP_BF_AB_CASE(CR, AI, BI, AR, BR) \
    if constexpr (A_SLOT == (AI) && B_SLOT == (BI)) { \
        asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" \
            : "+{" CR "}"(c) : "{" AR "}"(a), "{" BR "}"(b)); \
        return c; \
    }

#if defined(__HIP_DEVICE_COMPILE__) && !defined(NEFON_DISABLE_WMMA_BANK_COLOR) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
#define GDP_BF_DEFINE_C(NAME, CR) \
template <int A_SLOT, int B_SLOT> \
__device__ __forceinline__ wmma_fv8_t NAME(wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c) { \
    GDP_BF_AB_CASE(CR, 0, 0, "v[58:65]",   "v[35:42]") \
    else GDP_BF_AB_CASE(CR, 0, 1, "v[58:65]",   "v[43:50]") \
    else GDP_BF_AB_CASE(CR, 1, 0, "v[66:73]",   "v[35:42]") \
    else GDP_BF_AB_CASE(CR, 1, 1, "v[66:73]",   "v[43:50]") \
    else GDP_BF_AB_CASE(CR, 2, 0, "v[74:81]",   "v[35:42]") \
    else GDP_BF_AB_CASE(CR, 2, 1, "v[74:81]",   "v[43:50]") \
    else GDP_BF_AB_CASE(CR, 3, 0, "v[82:89]",   "v[35:42]") \
    else GDP_BF_AB_CASE(CR, 3, 1, "v[82:89]",   "v[43:50]") \
    else GDP_BF_AB_CASE(CR, 4, 0, "v[90:97]",   "v[35:42]") \
    else GDP_BF_AB_CASE(CR, 4, 1, "v[90:97]",   "v[43:50]") \
    else GDP_BF_AB_CASE(CR, 5, 0, "v[98:105]",  "v[35:42]") \
    else GDP_BF_AB_CASE(CR, 5, 1, "v[98:105]",  "v[43:50]") \
    else GDP_BF_AB_CASE(CR, 6, 0, "v[106:113]", "v[35:42]") \
    else GDP_BF_AB_CASE(CR, 6, 1, "v[106:113]", "v[43:50]") \
    else GDP_BF_AB_CASE(CR, 7, 0, "v[114:121]", "v[35:42]") \
    else GDP_BF_AB_CASE(CR, 7, 1, "v[114:121]", "v[43:50]") \
    else { return wmma_f16(a, b, c); } \
}
GDP_BF_DEFINE_C(wmma_f16_bf_c0, "v[0:7]")
GDP_BF_DEFINE_C(wmma_f16_bf_c1, "v[8:15]")
GDP_BF_DEFINE_C(wmma_f16_bf_c2, "v[16:23]")
GDP_BF_DEFINE_C(wmma_f16_bf_c3, "v[24:31]")
#undef GDP_BF_DEFINE_C
#else
#define GDP_BF_DEFINE_FALLBACK(NAME) \
template <int A_SLOT, int B_SLOT> \
__device__ __forceinline__ wmma_fv8_t NAME(wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c) { \
    return wmma_f16(a, b, c); \
}
GDP_BF_DEFINE_FALLBACK(wmma_f16_bf_c0)
GDP_BF_DEFINE_FALLBACK(wmma_f16_bf_c1)
GDP_BF_DEFINE_FALLBACK(wmma_f16_bf_c2)
GDP_BF_DEFINE_FALLBACK(wmma_f16_bf_c3)
#undef GDP_BF_DEFINE_FALLBACK
#endif
#undef GDP_BF_AB_CASE

template <int C_SLOT, int A_SLOT, int B_SLOT>
__device__ __forceinline__ wmma_fv8_t wmma_f16_bf(
    wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c)
{
    if constexpr (C_SLOT == 0) return wmma_f16_bf_c0<A_SLOT, B_SLOT>(a, b, c);
    else if constexpr (C_SLOT == 1) return wmma_f16_bf_c1<A_SLOT, B_SLOT>(a, b, c);
    else if constexpr (C_SLOT == 2) return wmma_f16_bf_c2<A_SLOT, B_SLOT>(a, b, c);
    else if constexpr (C_SLOT == 3) return wmma_f16_bf_c3<A_SLOT, B_SLOT>(a, b, c);
    else return wmma_f16(a, b, c);
}

template <int CS, int AH, int AL, int BH, int BL>
__device__ __forceinline__ wmma_fv8_t wmma_split3_bf(
    wmma_hv_t ah, wmma_hv_t al, wmma_hv_t bh, wmma_hv_t bl, wmma_fv8_t c)
{
    c = wmma_f16_bf<CS, AH, BH>(ah, bh, c);
    c = wmma_f16_bf<CS, AH, BL>(ah, bl, c);
    c = wmma_f16_bf<CS, AL, BH>(al, bh, c);
    return c;
}

template <int CS, int A, int BH, int BL>
__device__ __forceinline__ wmma_fv8_t wmma_f16_split2_bf(
    wmma_hv_t a, wmma_hv_t bh, wmma_hv_t bl, wmma_fv8_t c)
{
    c = wmma_f16_bf<CS, A, BH>(a, bh, c);
    c = wmma_f16_bf<CS, A, BL>(a, bl, c);
    return c;
}

__device__ __forceinline__ wmma_hv_t ld_hv(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_hv_t, v);
}

__device__ __forceinline__ wmma_hv_t ld_hv_g(const _Float16* __restrict__ p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_hv_t, v);
}

// W31-6: conflict-free K^T staging layout in dead s_red (no Kt_p scratch).
// Per warp, 6 tiles (jt 0..2 x part hi/lo), each tile = 8 dk-pair rows of 18 u32
// words (16 j words + 2 pad): stride 18 words (72 B) keeps rows 8-B aligned for
// uint2 loads and gives row bank starts {0,18,4,22,8,26,12,30} covering 16 distinct
// bank pairs (0 conflicts).  Full 8-warp K^T = 27,648 B, leaving 3,072 B at
// s_red + 27,648 B for s_d_dec (total s_red use 30,720 B of 32,768 B); this lets
// Stage23 drop s_v/s_gm LDS and fit 3 CTAs/WGP = 6 waves/SIMD.
inline constexpr int kKtPadWords  = 18;
inline constexpr int kKtTileWords = 8 * kKtPadWords;   // 144 words (576 B)
inline constexpr int kKtWarpWords = 6 * kKtTileWords;  // 864 words (3,456 B)
inline constexpr int kKtTotalWords = 8 * kKtWarpWords; // 6,912 words (27,648 B)
inline constexpr int kKtTotalBytes = kKtTotalWords * 4;

__device__ __forceinline__ uint32_t kt_pack_halves(uint32_t w0, uint32_t w1, int hi_half) {
#if defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    return __byte_perm(w0, w1, hi_half ? 0x7632u : 0x5410u);
#else
    return hi_half ? ((w0 >> 16) | (w1 & 0xFFFF0000u))
                   : ((w0 & 0xFFFFu) | (w1 << 16));
#endif
}

__device__ __forceinline__ wmma_hv_t ld_hv_kt(const uint32_t* __restrict__ warp_base,
                                              int tile, int l16) {
    const int pd = l16 >> 1;
    const int hi_half = l16 & 1;
    const uint2* q = reinterpret_cast<const uint2*>(
        warp_base + size_t(tile) * kKtTileWords + pd * kKtPadWords);
    wmma_u32x8_t out;
#pragma unroll
    for (int qq = 0; qq < 8; ++qq) {
        const uint2 v = q[qq];
        out[qq] = kt_pack_halves(v.x, v.y, hi_half);
    }
    return __builtin_bit_cast(wmma_hv_t, out);
}

__device__ __forceinline__ float4 ld_f4_nt(const float* __restrict__ p) {
#if defined(__HIP_DEVICE_COMPILE__)
    using f32x4_t = float __attribute__((ext_vector_type(4)));
    const f32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const f32x4_t*>(p));
    return make_float4(v.x, v.y, v.z, v.w);
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ float4 qkv_ld4_reg(const float* __restrict__ p) {
    return *reinterpret_cast<const float4*>(p);
}

__device__ __forceinline__ float4 qkv_ld4_reg(const uint16_t* __restrict__ p) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    return make_float4(bf16_bits_to_f32(uint16_t(v.x)), bf16_bits_to_f32(uint16_t(v.x >> 16)),
                       bf16_bits_to_f32(uint16_t(v.y)), bf16_bits_to_f32(uint16_t(v.y >> 16)));
}

__device__ __forceinline__ float4 qkv_ld4_nt(const float* __restrict__ p) {
    return ld_f4_nt(p);
}

__device__ __forceinline__ float4 qkv_ld4_nt(const uint16_t* __restrict__ p) {
#if defined(__HIP_DEVICE_COMPILE__)
    using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
    const u32x2_t v2 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(p));
    const uint32_t x = v2.x, y = v2.y;
#else
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    const uint32_t x = v.x, y = v.y;
#endif
    return make_float4(bf16_bits_to_f32(uint16_t(x)), bf16_bits_to_f32(uint16_t(x >> 16)),
                       bf16_bits_to_f32(uint16_t(y)), bf16_bits_to_f32(uint16_t(y >> 16)));
}

__device__ __forceinline__ int kc_swz_blk(int b, int dk) {
    int bs = b + ((dk >> 2) & 7);
    if (bs >= 6) bs -= 6;
    if (bs >= 6) bs -= 6;
    return bs;
}

__device__ __forceinline__ wmma_hv_t ld_hv_kc_swz(const _Float16* base, int dk, int jt) {
    const _Float16* row = base + dk * kN;
    const int b0 = kc_swz_blk(jt * 2 + 0, dk) * 8;
    const int b1 = kc_swz_blk(jt * 2 + 1, dk) * 8;
    const uint4 a = *reinterpret_cast<const uint4*>(row + b0);
    const uint4 b = *reinterpret_cast<const uint4*>(row + b1);
    const wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_hv_t, v);
}

__device__ __forceinline__ uint16_t f16_bits(float x) {
    return __builtin_bit_cast(uint16_t, _Float16(x));
}
__device__ __forceinline__ float f16_val(uint16_t h) {
    return float(__builtin_bit_cast(_Float16, h));
}

// Finite-saturating Split-FP16 (+-65504): prevents (+inf) + (-inf) = NaN on outliers.
__device__ __forceinline__ void split1(float x, uint16_t& h, uint16_t& l) {
    const float xc = fminf(fmaxf(x, -kF16MaxFinite), kF16MaxFinite);
    h = f16_bits(xc);
    const float rc = fminf(fmaxf(x - f16_val(h), -kF16MaxFinite), kF16MaxFinite);
    l = f16_bits(rc);
}

__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    uint16_t h0, l0, h1, l1;
    split1(x0, h0, l0);
    split1(x1, h1, l1);
    hi = uint32_t(h0) | (uint32_t(h1) << 16);
    lo = uint32_t(l0) | (uint32_t(l1) << 16);
}

// Fast Split-FP16 for mathematically bounded values (|x| <= 2, e.g. L2-normalized q, k, k_c,
// Householder T, causal GP): skips +-65504 saturation (saves 2x v_med3_f32 per scalar).
// Unbounded operands (S0, V, E, Delta, R, B) MUST keep split1() with +-65504 saturation.
__device__ __forceinline__ void split1_unit(float x, uint16_t& h, uint16_t& l) {
    h = f16_bits(x);
    l = f16_bits(x - f16_val(h));
}

__device__ __forceinline__ void split2_unit(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    uint16_t h0, l0, h1, l1;
    split1_unit(x0, h0, l0);
    split1_unit(x1, h1, l1);
    hi = uint32_t(h0) | (uint32_t(h1) << 16);
    lo = uint32_t(l0) | (uint32_t(l1) << 16);
}

__device__ __forceinline__ void st_split4_unit(_Float16* hi, _Float16* lo, float4 v, float sc) {
    uint32_t h0, l0, h1, l1;
    split2_unit(v.x * sc, v.y * sc, h0, l0);
    split2_unit(v.z * sc, v.w * sc, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}

__device__ __forceinline__ void pack_split4_unit(float4 v, float sc, uint2& hi, uint2& lo) {
    split2_unit(v.x * sc, v.y * sc, hi.x, lo.x);
    split2_unit(v.z * sc, v.w * sc, hi.y, lo.y);
}

template <bool Split = true>
__device__ __forceinline__ void st_tile_row(_Float16* dst, const wmma_fv8_t& x, int l16, int hi) {
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        const int e = (2 * k + hi) * kC + l16;
        if constexpr (Split) {
            uint16_t xh, xl;
            split1(x[k], xh, xl);
            dst[e] = __builtin_bit_cast(_Float16, xh);
            dst[kC * kC + e] = __builtin_bit_cast(_Float16, xl);
        } else {
            dst[e] = _Float16(fminf(fmaxf(x[k], -kF16MaxFinite), kF16MaxFinite));
        }
    }
}

template <bool Split = true>
__device__ __forceinline__ void st_tile_t(_Float16* dst, const wmma_fv8_t& x, int l16, int hi) {
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        const int e = l16 * kC + 2 * k + hi;
        if constexpr (Split) {
            uint16_t xh, xl;
            split1(x[k], xh, xl);
            dst[e] = __builtin_bit_cast(_Float16, xh);
            dst[kC * kC + e] = __builtin_bit_cast(_Float16, xl);
        } else {
            dst[e] = _Float16(fminf(fmaxf(x[k], -kF16MaxFinite), kF16MaxFinite));
        }
    }
}

// Store a D-layout 16x16 tile directly to FP16 48x48 T|GP slot tile (rb, cb).
__device__ __forceinline__ void st_tile_f16_global(
    _Float16* slot, int rb, int cb, const wmma_fv8_t& x, int l16, int hi, bool neg = false)
{
    _Float16* base = slot + (rb * kC + hi) * kN + cb * kC + l16;
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        const float v = neg ? -x[k] : x[k];
        base[(2 * k) * kN] = _Float16(v);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

// XOR swizzle for [48][128] / [16][128] FP16 K/Q planes.
__device__ __forceinline__ int k_block(int dk0, int j) { return ((dk0 >> 4) ^ (j & 7)) * 16; }

__device__ __forceinline__ void comp_fence() { asm volatile("" ::: "memory"); }

__device__ __forceinline__ void wg_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float wave_read(float v, int src) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(uint32_t, v), uint32_t(src)));
#else
    return __shfl(v, src, 32);
#endif
}

// Prefix sum of chunk log-decays held in lanes 0..15; returns G_end and G[ta], G[tb].
__device__ __forceinline__ float scan_g(float gv, int ta, int tb, float& Ga, float& Gb) {
    float acc = 0.0f;
    Ga = 0.0f;
    Gb = 0.0f;
#pragma unroll 1
    for (int t = 0; t < kC; ++t) {
        acc += __shfl(gv, t, 32);
        if (t == ta) Ga = acc;
        if (t == tb) Gb = acc;
    }
    return acc;
}

// Same as scan_g, returning G for 4 token indices in one pass (avoids duplicate scan).
__device__ __forceinline__ float scan_g4(
    float gv, int ta, int tb, int tc, int td, float& Ga, float& Gb, float& Gc, float& Gd)
{
    float acc = 0.0f;
    Ga = 0.0f;
    Gb = 0.0f;
    Gc = 0.0f;
    Gd = 0.0f;
#pragma unroll 1
    for (int t = 0; t < kC; ++t) {
        acc += __shfl(gv, t, 32);
        if (t == ta) Ga = acc;
        if (t == tb) Gb = acc;
        if (t == tc) Gc = acc;
        if (t == td) Gd = acc;
    }
    return acc;
}

// Pack resident S0^T D-layout register tile into (hi, lo) B-operand fragments via lane^16 shuffle.
template <bool Split = true>
__device__ __forceinline__ void pack_s0t_to_b(
    const wmma_fv8_t& S0T, int hi, wmma_hv_t& b_hi, wmma_hv_t& b_lo)
{
    wmma_u32x8_t bh, bl;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        uint32_t own;
        if constexpr (Split) {
            uint32_t ph, pl;
            split2(S0T[m], 0.0f, ph, pl);
            own = (ph << 16) | (pl & 0xFFFFu);
        } else {
            own = uint32_t(f16_bits(fminf(fmaxf(S0T[m], -kF16MaxFinite), kF16MaxFinite))) << 16;
        }
        const uint32_t other  = __shfl_xor(own, 16, 32);
        const uint32_t even_v = hi ? other : own;
        const uint32_t odd_v  = hi ? own   : other;
        bh[m] = (even_v >> 16) | (odd_v & 0xFFFF0000u);
        if constexpr (Split) bl[m] = (even_v & 0x0000FFFFu) | (odd_v << 16);
    }
    b_hi = __builtin_bit_cast(wmma_hv_t, bh);
    if constexpr (Split) b_lo = __builtin_bit_cast(wmma_hv_t, bl);
}

__device__ __forceinline__ void red_put(float* slot, const wmma_fv8_t& x, int base) {
#pragma unroll
    for (int k = 0; k < 8; ++k) slot[base + 2 * k] = x[k];
}
__device__ __forceinline__ void red_add(const float* slot, wmma_fv8_t& x, int base) {
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] += slot[base + 2 * k];
}
__device__ __forceinline__ wmma_fv8_t fv8_sel(bool c, const wmma_fv8_t& a, const wmma_fv8_t& b) {
    wmma_fv8_t r;
#pragma unroll
    for (int k = 0; k < 8; ++k) r[k] = c ? a[k] : b[k];
    return r;
}
__device__ __forceinline__ wmma_fv8_t fv8_zero() {
    wmma_fv8_t r;
#pragma unroll
    for (int k = 0; k < 8; ++k) r[k] = 0.0f;
    return r;
}

// ----------------------------------------------------------------------------
// Optional fused conv1d_silu_k4 + compute_gates parameter bundle
// ----------------------------------------------------------------------------

struct FusedConvParams {
    const float* conv_w     = nullptr;
    const float* conv_state = nullptr;
    const float* decay_raw  = nullptr;
    const float* beta_raw   = nullptr;
    const float* a_log      = nullptr;
    const float* dt_bias    = nullptr;
    float decay_lower_bound = 0.0f;
    float decay_shift       = 0.0f;
    float gdp_cder_ratio    = 1.0f;
    bool  has_lower_bound   = false;
};

struct EmptyConvParams {};

template <bool FUSED>
struct ConvParamsSel {
    using type = EmptyConvParams;
};
template <>
struct ConvParamsSel<true> {
    using type = FusedConvParams;
};

__device__ __forceinline__ float4 ld_conv_silu_f4(
    const float*, const EmptyConvParams&, int, size_t, size_t) {
    return make_float4(0, 0, 0, 0);
}
__device__ __forceinline__ float compute_g_fused(const EmptyConvParams&, int, int, int) {
    return 0.0f;
}
__device__ __forceinline__ float compute_beta_fused(const EmptyConvParams&, int, int, int, int) {
    return 0.0f;
}

__device__ __forceinline__ float4 ld_conv_silu_f4(
    const float* qkv_raw, const FusedConvParams& fp, int m, size_t C, size_t ch_off)
{
    const float4* wp = reinterpret_cast<const float4*>(fp.conv_w + ch_off * 4ULL);
    const float4 wa = wp[0];
    const float4 wb = wp[1];
    const float4 wc = wp[2];
    const float4 wd = wp[3];
    const float4 x = *reinterpret_cast<const float4*>(qkv_raw + size_t(m) * C + ch_off);
    float4 h0, h1, h2;
    if (m >= 3) {
        h0 = *reinterpret_cast<const float4*>(qkv_raw + size_t(m - 3) * C + ch_off);
        h1 = *reinterpret_cast<const float4*>(qkv_raw + size_t(m - 2) * C + ch_off);
        h2 = *reinterpret_cast<const float4*>(qkv_raw + size_t(m - 1) * C + ch_off);
    } else {
        const float* cs = fp.conv_state + ch_off * 3ULL;
        const float4 c0 = (m >= 1) ? *reinterpret_cast<const float4*>(qkv_raw + size_t(m - 1) * C + ch_off) : make_float4(0, 0, 0, 0);
        const float4 c1 = (m >= 2) ? *reinterpret_cast<const float4*>(qkv_raw + size_t(m - 2) * C + ch_off) : make_float4(0, 0, 0, 0);
        h0 = make_float4(cs[0 * 3 + m], cs[1 * 3 + m], cs[2 * 3 + m], cs[3 * 3 + m]);
        h1 = (m >= 2) ? c1 : make_float4(cs[0 * 3 + m + 1], cs[1 * 3 + m + 1], cs[2 * 3 + m + 1], cs[3 * 3 + m + 1]);
        h2 = (m >= 1) ? c0 : make_float4(cs[0 * 3 + m + 2], cs[1 * 3 + m + 2], cs[2 * 3 + m + 2], cs[3 * 3 + m + 2]);
    }
    const float d0 = fmaf(wa.x, h0.x, fmaf(wa.y, h1.x, fmaf(wa.z, h2.x, wa.w * x.x)));
    const float d1 = fmaf(wb.x, h0.y, fmaf(wb.y, h1.y, fmaf(wb.z, h2.y, wb.w * x.y)));
    const float d2 = fmaf(wc.x, h0.z, fmaf(wc.y, h1.z, fmaf(wc.z, h2.z, wc.w * x.z)));
    const float d3 = fmaf(wd.x, h0.w, fmaf(wd.y, h1.w, fmaf(wd.z, h2.w, wd.w * x.w)));
    return make_float4(silu_safe_dev(d0), silu_safe_dev(d1), silu_safe_dev(d2), silu_safe_dev(d3));
}

// BF16 direct convolution for the affine path. All groups read the same
// three history rows, and only the trailing update kernel commits new rows.
__device__ __forceinline__ float4 ld_conv_silu_f4(
    const uint16_t* qkv_raw, const FusedConvParams& fp, int m, size_t C, size_t ch_off)
{
    float4 a{};
#pragma unroll
    for (int j = 3; j >= 0; --j) {
        const int t = m - 3 + j;
        float4 x;
        if (t >= 0) {
            x = qkv_ld4_reg(qkv_raw + size_t(t) * C + ch_off);
        } else {
            const float* p = fp.conv_state + ch_off * 3 + (t + 3);
            x = make_float4(p[0], p[3], p[6], p[9]);
        }
        const float* w = fp.conv_w + ch_off * 4 + j;
        a.x = fmaf(w[0], x.x, a.x);
        a.y = fmaf(w[4], x.y, a.y);
        a.z = fmaf(w[8], x.z, a.z);
        a.w = fmaf(w[12], x.w, a.w);
    }
    return make_float4(silu_safe_dev(a.x), silu_safe_dev(a.y), silu_safe_dev(a.z), silu_safe_dev(a.w));
}

__device__ __forceinline__ float compute_g_fused(const FusedConvParams& fp, int m, int h, int H_V) {
    const float raw = fp.decay_raw[size_t(m) * size_t(H_V) + size_t(h)] + (fp.dt_bias ? fp.dt_bias[h] : 0.0f);
    float g = -__expf(fp.a_log[h]) * softplus_safe_dev(raw);
    if (fp.has_lower_bound) g = fmaxf(g, fp.decay_lower_bound);
    if (fp.decay_shift != 0.0f) g = fminf(g + fp.decay_shift, 0.0f);
    return apply_cder_dev(g, fp.gdp_cder_ratio);
}

__device__ __forceinline__ float compute_beta_fused(const FusedConvParams& fp, int m, int h, int u, int H_V) {
    return sigmoid_safe_dev(fp.beta_raw[(size_t(m) * size_t(H_V) + size_t(h)) * kRV + size_t(u)]);
}

// ============================================================================
// Kernel 1: WMMA Stage-1 T|GP (FP16 4.5 KiB/slot), one CTA per (chunk, head)
//   LDS: 24,576 (s_k) + 8,192 (s_q) + 3,072 (s_L) + 3,072 (s_A) + 3,072 (s_qk2)
//        + 192 (s_G) + 192 (s_b) = 42,368 B (<= 43,690 B -> 3 CTAs/WGP = 6 waves/SIMD)
//   Barriers: 5 s_barrier total (down from 18).
// ============================================================================

template <bool FUSED, typename QkvT, bool Wide = false>
__global__ __launch_bounds__(kBlockThreads, 3)
void gdp_wy_stage1_T_c16_kernel(
    const QkvT* __restrict__ qkv,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    _Float16* __restrict__ T_scratch_f16,
    int M, int H_QK, int H_V, int num_chunks,
    typename ConvParamsSel<FUSED>::type fp)
{
    const int h     = static_cast<int>(blockIdx.x);
    const int c_idx = static_cast<int>(blockIdx.y + (Wide ? gridDim.y * blockIdx.z : 0));
    if (c_idx >= num_chunks || h >= H_V) return;

    const int m0    = c_idx * kC;
    const int L     = imin(kC, M - m0);
    const int n_cur = L * kRV;
    const int h_qk  = (h * H_QK) / H_V;
    const size_t q_dim   = size_t(H_QK) * kDK;
    const size_t k_dim   = size_t(H_QK) * kRV * kDK;
    const size_t qkv_dim = q_dim + k_dim + size_t(H_V) * kRV * kDV;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    __shared__ alignas(16) _Float16 s_k[2][kN * kDK];       // 24,576 B (reused in Phase 3..5)
    __shared__ alignas(16) _Float16 s_q[2][kC * kDK];       //  8,192 B
    __shared__ alignas(16) float    s_L[3][kC * kC];        //  3,072 B: diagonal 16x16 blocks L0, L1, L2
    __shared__ alignas(16) _Float16 s_A[3][2 * kC * kC];    //  3,072 B: off-diag A10, A20, A21 (hi|lo)
    __shared__ alignas(16) float    s_qk2[8][6 * kC];       //  3,072 B: QK^T(0,2) rows 10..15 partials
    __shared__ float s_G[kN];                               //    192 B
    __shared__ float s_b[kN];                               //    192 B  (total 42,368 B)

    // Phase 1a: issue all global loads up front (g, beta, K rows 6*warp+0..5, Q rows 2*warp+0..1).
    const int tok_g = m0 + imin(l16, L - 1);
    const float g_raw = (FUSED
        ? compute_g_fused(fp, tok_g, h, H_V)
        : g_f32[size_t(tok_g) * size_t(H_V) + size_t(h)]) * kLog2E;
    // Warp 0..1 cover tid < 48 for beta (1 warp*32 + 16), avoiding div/mod via shift/lookup.
    float b_raw = 0.0f;
    if (tid < kN) {
        const int tb = tid / kRV;
        const int ub = tid - tb * kRV;
        const int jb = imin(tid, n_cur - 1);
        const int mt = (jb < n_cur) ? (m0 + imin(tb, L - 1)) : m0;
        const int ut = (tid < n_cur) ? ub : 0;
        b_raw = FUSED
            ? compute_beta_fused(fp, mt, h, ut, H_V)
            : beta_f32[(size_t(mt) * size_t(H_V) + size_t(h)) * kRV + size_t(ut)];
    }

    // Notice 6 * warp is always a multiple of 3 -> r=0..2 belong to token 2*warp, r=3..5 to 2*warp+1.
    const int tk0 = 2 * warp;
    const int tk1 = tk0 + 1;
    const size_t k_base_ch = q_dim + size_t(h_qk) * kRV * kDK + size_t(4 * lane);
    const size_t q_base_ch = size_t(h_qk) * kDK + size_t(4 * lane);

    float4 kv[6];
    if constexpr (FUSED) {
#pragma unroll 1
        for (int r = 0; r < 6; ++r) {
            const int u  = (r < 3) ? r : (r - 3);
            const int tk = imin((r < 3) ? tk0 : tk1, L - 1);
            const size_t ch = k_base_ch + size_t(u) * kDK;
            kv[r] = ld_conv_silu_f4(qkv, fp, m0 + tk, qkv_dim, ch);
        }
    } else {
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            const int u  = (r < 3) ? r : (r - 3);
            const int tk = imin((r < 3) ? tk0 : tk1, L - 1);
            const size_t ch = k_base_ch + size_t(u) * kDK;
            kv[r] = *reinterpret_cast<const float4*>(qkv + size_t(m0 + tk) * qkv_dim + ch);
        }
    }
    float4 qv[2];
    if constexpr (FUSED) {
#pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            const int tq = imin(tk0 + r, L - 1);
            qv[r] = ld_conv_silu_f4(qkv, fp, m0 + tq, qkv_dim, q_base_ch);
        }
    } else {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int tq = imin(tk0 + r, L - 1);
            qv[r] = *reinterpret_cast<const float4*>(qkv + size_t(m0 + tq) * qkv_dim + q_base_ch);
        }
    }
    comp_fence();

    // Phase 1b: scan G, write s_G / s_b, normalize K/Q -> Split-FP16 XOR-swizzled LDS.
    {
        // Note: tid < 48 only in warps 0 and 1 (tid/3 for tid=0..31 in warp 0, 32..47 in warp 1).
        const int tb = (tid < kN) ? (tid / kRV) : 0;
        float Gj, unused;
        const float gend = scan_g(l16 < L ? g_raw : 0.0f, tb, 0, Gj, unused);
        if (tid < kN) {
            s_G[tid] = (tid < n_cur) ? Gj : gend;
            s_b[tid] = (tid < n_cur) ? b_raw : 0.0f;
        }
    }
    if constexpr (FUSED) {
#pragma unroll 1
        for (int r = 0; r < 6; ++r) {
            const int j = warp * 6 + r;
            const float4 v = kv[r];
            const float sq  = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
            const float inv = (j < n_cur) ? rsqrtf(sq + kNormEps) : 0.0f;
            const int off = j * kDK + k_block(4 * lane, j) + 4 * (lane & 3);
            st_split4_unit(&s_k[0][off], &s_k[1][off], v, inv);
        }
    } else {
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            const int j = warp * 6 + r;
            const float4 v = kv[r];
            const float sq  = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
            const float inv = (j < n_cur) ? rsqrtf(sq + kNormEps) : 0.0f;
            const int off = j * kDK + k_block(4 * lane, j) + 4 * (lane & 3);
            st_split4_unit(&s_k[0][off], &s_k[1][off], v, inv);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int t = tk0 + r;
        const float4 v = qv[r];
        const float sq  = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
        const float inv = (t < L) ? rsqrtf(sq + kNormEps) * kInvSqrtDk : 0.0f;
        const int off = t * kDK + k_block(4 * lane, t) + 4 * (lane & 3);
        st_split4_unit(&s_q[0][off], &s_q[1][off], v, inv);
    }
    wg_lds_barrier();   // 1: s_k, s_q, s_G, s_b ready

    _Float16* dst = T_scratch_f16 + (size_t(c_idx) * size_t(H_V) + size_t(h)) * size_t(kN * kN);

    // Phase 2: WMMA K K^T (warps 0..5 = 6 lower tiles) + Q K^T (warps 6..7 = tiles 0,1)
    //          + Q K^T tile (0,2) split across all 8 warps (kk = warp, rows 10..15 only).
    {
        const bool is_qk = (warp >= 6);
        const int row_blk = (warp == 0 || is_qk) ? 0 : ((warp <= 2) ? 1 : 2);
        const int col_blk = (warp == 0 || warp == 1 || warp == 3 || warp == 6) ? 0
                          : ((warp == 2 || warp == 4 || warp == 7) ? 1 : 2);
        const int a_row_base = is_qk ? 0 : (row_blk << 4);
        const int b_row_base = col_blk << 4;
        const _Float16* a0 = is_qk ? &s_q[0][l16 * kDK] : &s_k[0][(a_row_base + l16) * kDK];
        const _Float16* a1 = is_qk ? &s_q[1][l16 * kDK] : &s_k[1][(a_row_base + l16) * kDK];
        const _Float16* b0 = &s_k[0][(b_row_base + l16) * kDK];
        const _Float16* b1 = &s_k[1][(b_row_base + l16) * kDK];

        wmma_fv8_t acc = fv8_zero();
#pragma unroll 1
        for (int kk = 0; kk < 8; ++kk) {
            const int koff = k_block(kk << 4, l16);
            acc = wmma_split3(ld_hv(a0 + koff), ld_hv(a1 + koff),
                              ld_hv(b0 + koff), ld_hv(b1 + koff), acc);
        }

        // Q K^T tile (0,2) partial for kk = warp (only rows t=10..15 can have j=32..47 <= 3t+2).
        {
            const int koff = k_block(warp << 4, l16);
            const wmma_fv8_t p2 = wmma_split3(
                ld_hv(&s_q[0][l16 * kDK + koff]), ld_hv(&s_q[1][l16 * kDK + koff]),
                ld_hv(&s_k[0][(32 + l16) * kDK + koff]), ld_hv(&s_k[1][(32 + l16) * kDK + koff]),
                fv8_zero());
#pragma unroll 1
            for (int k = 5; k < 8; ++k) {
                s_qk2[warp][(2 * k + hi - 10) * kC + l16] = p2[k];
            }
        }

        if (!is_qk) {
            const bool is_diag = (row_blk == col_blk);
            if (is_diag) {
                float* Lptr = s_L[row_blk];
#pragma unroll 1
                for (int k = 0; k < 8; ++k) {
                    const int rl = (k << 1) + hi;
                    const int cl = l16;
                    float v = 0.0f;
                    if (rl == cl) {
                        v = 1.0f;
                    } else if (rl > cl) {
                        const int gi = a_row_base + rl;
                        const int gj = b_row_base + cl;
                        // W12-0: clamp exponent <= 0 so cocycle is strictly in (0, 1].
                        // W32C: s_G is pre-scaled by kLog2E -> native exp2f (no per-element mul).
                        v = acc[k] * s_b[gi] * gdp_exp2f(fminf(s_G[gi] - s_G[gj], 0.0f));
                    }
                    Lptr[(rl << 4) + cl] = v;
                }
            } else {
                const int a_idx = (warp == 1) ? 0 : ((warp == 3) ? 1 : 2);
                _Float16* Aptr = s_A[a_idx];
#pragma unroll 1
                for (int k = 0; k < 8; ++k) {
                    const int rl = (k << 1) + hi;
                    const int gi = a_row_base + rl;
                    const int gj = b_row_base + l16;
                    const float v = acc[k] * s_b[gi] * gdp_exp2f(fminf(s_G[gi] - s_G[gj], 0.0f));
                    uint16_t vh, vl;
                    split1_unit(v, vh, vl);
                    const int e = (rl << 4) + l16;
                    Aptr[e]           = __builtin_bit_cast(_Float16, vh);
                    Aptr[kC * kC + e] = __builtin_bit_cast(_Float16, vl);
                }
            }
        } else {
            // GP0 -> tile (0,1), GP1 -> tile (0,2).
            const int cb = (warp == 6) ? 1 : 2;
            _Float16* gdst = dst + hi * kN + (cb << 4) + l16;
#pragma unroll 1
            for (int k = 0; k < 8; ++k) {
                const int t = (k << 1) + hi;
                const int g_end_t = 3 * t + 2;
                const int j = b_row_base + l16;
                const float v = (j <= g_end_t)
                    ? (acc[k] * gdp_exp2f(fminf(s_G[g_end_t] - s_G[j], 0.0f)))
                    : 0.0f;
                gdst[(k << 1) * kN] = _Float16(v);
            }
        }
    }
    wg_lds_barrier();   // 2: s_L, s_A, s_qk2 ready; s_k & s_q are now dead

    // Alias workspace inside dead s_k[2] (24,576 B; used = 14,336 B).
    float*    s_tb     = reinterpret_cast<float*>(s_k);                    // [3][256]     3,072 B
    _Float16* s_tf_row = reinterpret_cast<_Float16*>(s_tb + 3 * 256);      // [3][2][256]  3,072 B
    _Float16* s_tf_col = s_tf_row + 3 * 512;                               // [3][2][256]  3,072 B
    _Float16* s_x      = s_tf_col + 3 * 512;                               // [3][2][256]  3,072 B
    _Float16* s_t21    = s_x + 3 * 512;                                    // [2][256]     1,024 B
    float*    s_m20    = reinterpret_cast<float*>(s_t21 + 512);            // [256]        1,024 B

    // Phase 3: warps 0..2 invert 16x16 unit lower-triangular L_b via exact FP32 forward
    // substitution (lane c owns column c exclusively -> zero hazards, |T_b| <= 1 always);
    // warp 6 reduces GP2 -> global tile (1,2) in parallel!
    if (warp < 3) {
        const float* Lb = s_L[warp];
        float* Tb = s_tb + warp * 256;
        _Float16* trow = s_tf_row + warp * 512;
        _Float16* tcol = s_tf_col + warp * 512;
        _Float16* gdst = dst + ((warp << 4) * kN) + (warp << 4);
        if (lane < kC) {
            const int c = lane;
            for (int r = 0; r < kC; ++r) {
                float val = 0.0f;
                if (r == c) {
                    val = 1.0f;
                } else if (r > c) {
                    float acc = Lb[(r << 4) + c];
#pragma unroll 1
                    for (int k = c + 1; k < r; ++k) {
                        acc = fmaf(Lb[(r << 4) + k], Tb[(k << 4) + c], acc);
                    }
                    val = -acc;
                }
                Tb[(r << 4) + c] = val;
                gdst[r * kN + c] = _Float16(val);
                uint16_t vh, vl;
                split1_unit(val, vh, vl);
                trow[(r << 4) + c]       = __builtin_bit_cast(_Float16, vh);
                trow[256 + (r << 4) + c] = __builtin_bit_cast(_Float16, vl);
                tcol[(c << 4) + r]       = __builtin_bit_cast(_Float16, vh);
                tcol[256 + (c << 4) + r] = __builtin_bit_cast(_Float16, vl);
            }
        }
    } else if (warp == 6) {
        // Zero rows t = 0..9 of tile (1,2), reduce rows t = 10..15.
        _Float16* gdst = dst + 16 * kN + 32;
        if (lane < kC) {
            for (int t = 0; t < 10; ++t) gdst[t * kN + lane] = _Float16(0.0f);
            const int j = 32 + lane;
            for (int t = 10; t < kC; ++t) {
                const int g_end_t = 3 * t + 2;
                float v = 0.0f;
                if (j <= g_end_t) {
                    float sum = 0.0f;
                    const int off = (t - 10) * kC + lane;
#pragma unroll 1
                    for (int w = 0; w < 8; ++w) sum += s_qk2[w][off];
                    v = sum * gdp_exp2f(fminf(s_G[g_end_t] - s_G[j], 0.0f));
                }
                gdst[t * kN + lane] = _Float16(v);
            }
        }
    }
    wg_lds_barrier();   // 3: T0, T1, T2 ready in s_tf_row / s_tf_col

    // Phase 4: block Schur step 1 (WMMA): X10 = A10*T0 (w0), X21 = A21*T1 (w1), X20 = A20*T0 (w2).
    if (warp < 3) {
        const int a_idx = (warp == 0) ? 0 : ((warp == 1) ? 2 : 1);
        const int t_idx = (warp == 1) ? 1 : 0;
        const _Float16* ap = s_A[a_idx] + (l16 << 4);
        const _Float16* tp = s_tf_col + t_idx * 512 + (l16 << 4);
        const wmma_fv8_t x = wmma_split3(ld_hv(ap), ld_hv(ap + 256), ld_hv(tp), ld_hv(tp + 256), fv8_zero());
        st_tile_t(s_x + warp * 512, x, l16, hi);
    }
    wg_lds_barrier();   // 4: X10, X21, X20 ready (transposed in s_x)

    // Phase 5: block Schur step 2 (WMMA):
    //   w0: T10 = -T1*X10 -> global (1,0)
    //   w1: T21 = -T2*X21 -> global (2,1) + s_t21
    //   w2: M20 = -T2*X20 -> s_m20
    if (warp < 3) {
        const int t_idx = (warp == 0) ? 1 : 2;
        const _Float16* tp = s_tf_row + t_idx * 512 + (l16 << 4);
        const _Float16* xp = s_x + warp * 512 + (l16 << 4);
        const wmma_fv8_t p = wmma_split3(ld_hv(tp), ld_hv(tp + 256), ld_hv(xp), ld_hv(xp + 256), fv8_zero());
        if (warp == 0) {
            st_tile_f16_global(dst, 1, 0, p, l16, hi, /*neg=*/true);
        } else if (warp == 1) {
            wmma_fv8_t np;
#pragma unroll
            for (int k = 0; k < 8; ++k) np[k] = -p[k];
            st_tile_f16_global(dst, 2, 1, np, l16, hi, /*neg=*/false);
            st_tile_row(s_t21, np, l16, hi);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) s_m20[((k << 1) + hi) * kC + l16] = -p[k];
        }
    }
    wg_lds_barrier();   // 5: T21 and M20 ready

    // Phase 6: T20 = M20 - T21*X10 -> global (2,0).
    if (warp == 0) {
        const _Float16* x0 = s_x + (l16 << 4);
        const _Float16* t21p = s_t21 + (l16 << 4);
        const wmma_fv8_t prod = wmma_split3(ld_hv(t21p), ld_hv(t21p + 256), ld_hv(x0), ld_hv(x0 + 256), fv8_zero());
        wmma_fv8_t t20;
#pragma unroll
        for (int k = 0; k < 8; ++k) t20[k] = s_m20[((k << 1) + hi) * kC + l16] - prod[k];
        st_tile_f16_global(dst, 2, 0, t20, l16, hi, /*neg=*/false);
    }
}

// ============================================================================
// Chunk input loader (FP16 T|GP slot = 4,608 B -> 1 uint4 + tail uint4 for tid < 32)
// ============================================================================

struct ChunkIn {
    float4 k[6];
    float4 q[2];
    uint4  t0;     // T|GP FP16 uint4 #tid (0..255)
    uint4  t1;     // T|GP FP16 uint4 #(256+tid) (only tid < 32 used)
    float4 v;
    float  g;
    float  b;
};

template <bool FUSED>
struct ChunkSrc {
    const float*    qkv;
    const float*    g;
    const float*    beta;
    const _Float16* T;
    typename ConvParamsSel<FUSED>::type fp;
    size_t qkv_dim, q_off, k_off, v_off;
    int M, H_V, h;
};

template <bool FUSED>
__device__ __forceinline__ void load_chunk_meta(
    const ChunkSrc<FUSED>& a, int c, int tid, ChunkIn& in, bool load_q = true) {
    const int warp = tid >> 5, lane = tid & 31;
    const int l16  = lane & 15;
    const int m0   = c * kC;
    const int last = imin(kC, a.M - m0) - 1;
    const int tk0  = 2 * warp;
    if (load_q) {
        if constexpr (FUSED) {
#pragma unroll 1
            for (int r = 0; r < 2; ++r) {
                const int tq = imin(tk0 + r, last);
                const size_t ch = a.q_off + size_t(4 * lane);
                in.q[r] = ld_conv_silu_f4(a.qkv, a.fp, m0 + tq, a.qkv_dim, ch);
            }
        } else {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int tq = imin(tk0 + r, last);
                const size_t ch = a.q_off + size_t(4 * lane);
                in.q[r] = *reinterpret_cast<const float4*>(a.qkv + size_t(m0 + tq) * a.qkv_dim + ch);
            }
        }
    }
    const uint4* slot = reinterpret_cast<const uint4*>(
        a.T + (size_t(c) * size_t(a.H_V) + size_t(a.h)) * size_t(kN * kN));
    in.t0 = slot[tid];
    in.t1 = (tid < 32) ? slot[256 + tid] : make_uint4(0u, 0u, 0u, 0u);
    if (tid < kN * 4) {
        const int j  = tid >> 2;
        const int tb = j / kRV;
        const int uj = j - tb * kRV;
        const int tj = imin(tb, last);
        const size_t v_ch = a.v_off + size_t(uj) * kDV + size_t(4 * (tid & 3));
        in.v = FUSED
            ? ld_conv_silu_f4(a.qkv, a.fp, m0 + tj, a.qkv_dim, v_ch)
            : *reinterpret_cast<const float4*>(a.qkv + size_t(m0 + tj) * a.qkv_dim + v_ch);
        in.b = FUSED
            ? compute_beta_fused(a.fp, m0 + tj, a.h, uj, a.H_V)
            : a.beta[(size_t(m0 + tj) * size_t(a.H_V) + size_t(a.h)) * kRV + size_t(uj)];
    } else {
        in.v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        in.b = 0.0f;
    }
    const int tg = m0 + imin(l16, last);
    in.g = FUSED
        ? compute_g_fused(a.fp, tg, a.h, a.H_V)
        : a.g[size_t(tg) * size_t(a.H_V) + size_t(a.h)];
}

template <bool FUSED>
__device__ __forceinline__ void load_chunk_k(const ChunkSrc<FUSED>& a, int c, int tid, float4 k_out[6]) {
    const int warp = tid >> 5, lane = tid & 31;
    const int m0   = c * kC;
    const int last = imin(kC, a.M - m0) - 1;
    const int tk0  = 2 * warp;
    if constexpr (FUSED) {
#pragma unroll 1
        for (int r = 0; r < 6; ++r) {
            const int u  = (r < 3) ? r : (r - 3);
            const int tj = imin((r < 3) ? tk0 : (tk0 + 1), last);
            const size_t ch = a.k_off + size_t(u) * kDK + size_t(4 * lane);
            k_out[r] = ld_conv_silu_f4(a.qkv, a.fp, m0 + tj, a.qkv_dim, ch);
        }
    } else {
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            const int u  = (r < 3) ? r : (r - 3);
            const int tj = imin((r < 3) ? tk0 : (tk0 + 1), last);
            const size_t ch = a.k_off + size_t(u) * kDK + size_t(4 * lane);
            k_out[r] = *reinterpret_cast<const float4*>(a.qkv + size_t(m0 + tj) * a.qkv_dim + ch);
        }
    }
}

template <bool FUSED>
__device__ __forceinline__ void load_chunk(const ChunkSrc<FUSED>& a, int c, int tid, ChunkIn& in, bool load_q = true) {
    load_chunk_k<FUSED>(a, c, tid, in.k);
    load_chunk_meta<FUSED>(a, c, tid, in, load_q);
}

// Store packed 4x4 transposed Split-FP16 K_dec (kc_h, kc_l) from thread's 6 K rows into s_kc[2][128][48].
// Pairs (r=0,1), (r=2,3), (r=4,5) into 24 ds_store_b32 (halves 48 ds_store_b16) with 6-block swizzle
// (reduces 32-way bank conflict -> <= 6-way, 0 extra LDS bytes). Every pair stays within one 8-half block.
__device__ __forceinline__ void store_kc_transposed(
    _Float16* s_kc, int warp, int lane, const uint2 kc_h[6], const uint2 kc_l[6])
{
    const int dk_base = lane << 2;
    constexpr int kPlane = kDK * kN;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int r0 = p * 2;
        const int r1 = r0 + 1;
        const int j0 = warp * 6 + r0;
        const int b  = j0 >> 3;
        const int ji = j0 & 7;
        const uint16_t ha0 = uint16_t(kc_h[r0].x & 0xFFFFu), ha1 = uint16_t(kc_h[r0].x >> 16);
        const uint16_t ha2 = uint16_t(kc_h[r0].y & 0xFFFFu), ha3 = uint16_t(kc_h[r0].y >> 16);
        const uint16_t hb0 = uint16_t(kc_h[r1].x & 0xFFFFu), hb1 = uint16_t(kc_h[r1].x >> 16);
        const uint16_t hb2 = uint16_t(kc_h[r1].y & 0xFFFFu), hb3 = uint16_t(kc_h[r1].y >> 16);
        const uint16_t la0 = uint16_t(kc_l[r0].x & 0xFFFFu), la1 = uint16_t(kc_l[r0].x >> 16);
        const uint16_t la2 = uint16_t(kc_l[r0].y & 0xFFFFu), la3 = uint16_t(kc_l[r0].y >> 16);
        const uint16_t lb0 = uint16_t(kc_l[r1].x & 0xFFFFu), lb1 = uint16_t(kc_l[r1].x >> 16);
        const uint16_t lb2 = uint16_t(kc_l[r1].y & 0xFFFFu), lb3 = uint16_t(kc_l[r1].y >> 16);
        const uint32_t hp0 = uint32_t(ha0) | (uint32_t(hb0) << 16);
        const uint32_t hp1 = uint32_t(ha1) | (uint32_t(hb1) << 16);
        const uint32_t hp2 = uint32_t(ha2) | (uint32_t(hb2) << 16);
        const uint32_t hp3 = uint32_t(ha3) | (uint32_t(hb3) << 16);
        const uint32_t lp0 = uint32_t(la0) | (uint32_t(lb0) << 16);
        const uint32_t lp1 = uint32_t(la1) | (uint32_t(lb1) << 16);
        const uint32_t lp2 = uint32_t(la2) | (uint32_t(lb2) << 16);
        const uint32_t lp3 = uint32_t(la3) | (uint32_t(lb3) << 16);
        const int col0 = kc_swz_blk(b, dk_base + 0) * 8 + ji;
        const int col1 = kc_swz_blk(b, dk_base + 1) * 8 + ji;
        const int col2 = kc_swz_blk(b, dk_base + 2) * 8 + ji;
        const int col3 = kc_swz_blk(b, dk_base + 3) * 8 + ji;
        *reinterpret_cast<uint32_t*>(s_kc + (dk_base + 0) * kN + col0) = hp0;
        *reinterpret_cast<uint32_t*>(s_kc + (dk_base + 1) * kN + col1) = hp1;
        *reinterpret_cast<uint32_t*>(s_kc + (dk_base + 2) * kN + col2) = hp2;
        *reinterpret_cast<uint32_t*>(s_kc + (dk_base + 3) * kN + col3) = hp3;
        *reinterpret_cast<uint32_t*>(s_kc + kPlane + (dk_base + 0) * kN + col0) = lp0;
        *reinterpret_cast<uint32_t*>(s_kc + kPlane + (dk_base + 1) * kN + col1) = lp1;
        *reinterpret_cast<uint32_t*>(s_kc + kPlane + (dk_base + 2) * kN + col2) = lp2;
        *reinterpret_cast<uint32_t*>(s_kc + kPlane + (dk_base + 3) * kN + col3) = lp3;
    }
}

// ============================================================================
// Kernel 2: fused Stage 2+3 (single-pass OR Pass 1B / Pass 2 of parallel scan)
//   LDS: 24,576 (s_k / s_red / s_kc) + 8,192 (s_q / s_e / s_d)
//        + 4,608 (s_t FP16) + 3,072 (s_v) + 192 (s_bg) = 40,640 B (<= 43,690 B -> 3 CTAs/WGP)
//   Modes:
//     PAR_MODE == 0: single-pass [0, num_chunks), read/write state_f32, write out_f32.
//     PAR_MODE == 1: parallel scan Pass 1B, grid=(H_V*4, G):
//                      g == 0: read state_f32, write final O_0 to out_f32 AND B_0 (=S_1) to B_buf[0].
//                      g >= 1: start S=0, skip O, write B_g to B_buf[g].
//     PAR_MODE == 2: parallel scan Pass 2, grid=(H_V*4, G-1):
//                      group g = blockIdx.y + 1: read S_g from B_buf[g - 1], write out_f32 (no state write).
// ============================================================================

template <bool FUSED, int PAR_MODE>
__global__ __launch_bounds__(kBlockThreads, 4)
void gdp_wy_stage23_fused_wmma_c16_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    const _Float16* __restrict__ T_scratch_f16,
    float* __restrict__ state_f32,
    float* __restrict__ B_buf,
    float* __restrict__ out_f32,
    int M, int H_QK, int H_V, int num_chunks, int num_groups,
    typename ConvParamsSel<FUSED>::type fp)
{
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int s = static_cast<int>(blockIdx.x) & 3;
    if (h >= H_V) return;

    const int g_id = (PAR_MODE == 0) ? 0
                   : ((PAR_MODE == 1) ? static_cast<int>(blockIdx.y)
                                      : (static_cast<int>(blockIdx.y) + 1));
    int c_begin = 0;
    int c_end   = num_chunks;
    if constexpr (PAR_MODE != 0) {
        const int base_c = num_chunks / num_groups;
        const int rem_c  = num_chunks - base_c * num_groups;
        c_begin = g_id * base_c + imin(g_id, rem_c);
        c_end   = c_begin + base_c + ((g_id < rem_c) ? 1 : 0);
        if (c_begin >= c_end) return;
    }

    const bool read_init_s0 = (PAR_MODE == 0) || (PAR_MODE == 1 && g_id == 0) || (PAR_MODE == 2);
    const bool zero_init_s0 = (PAR_MODE == 1 && g_id > 0);
    const bool write_out    = (PAR_MODE == 0) || (PAR_MODE == 1 && g_id == 0) || (PAR_MODE == 2);

    const int dv0  = s * kDVRows;
    const int h_qk = (h * H_QK) / H_V;
    const size_t q_dim = size_t(H_QK) * kDK;
    const size_t k_dim = size_t(H_QK) * kRV * kDK;
    ChunkSrc<FUSED> src;
    src.qkv = qkv; src.g = g_f32; src.beta = beta_f32; src.T = T_scratch_f16; src.fp = fp;
    src.qkv_dim = q_dim + k_dim + size_t(H_V) * kRV * kDV;
    src.q_off   = size_t(h_qk) * kDK;
    src.k_off   = q_dim + size_t(h_qk) * kRV * kDK;
    src.v_off   = q_dim + k_dim + size_t(h) * kRV * kDV + size_t(dv0);
    src.M = M; src.H_V = H_V; src.h = h;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int base = l16 * kC + hi;

    // 40,640 B total LDS (<= 43,690 B -> 3 CTAs/WGP = 6 waves/SIMD).
    __shared__ alignas(16) _Float16 s_k_raw[2 * kN * kDK];   // 24,576 B: s_k | s_red | s_kc
    __shared__ alignas(16) _Float16 s_q_raw[2 * kC * kDK];   //  8,192 B: s_q | s_e | s_d
    __shared__ alignas(16) _Float16 s_t[kN * kN];            //  4,608 B: T|GP FP16
    __shared__ alignas(16) float    s_v[kN][kC];             //  3,072 B: beta_j V[j][dv]
    __shared__ float s_bg[kN];                               //    192 B

    _Float16* s_k0  = s_k_raw;
    _Float16* s_k1  = s_k_raw + kN * kDK;
    _Float16* s_q0  = s_q_raw;
    _Float16* s_q1  = s_q_raw + kC * kDK;
    float*    s_red = reinterpret_cast<float*>(s_k_raw);     // [8][2][256] = 16,384 B
    _Float16* s_kc  = s_k_raw;                               // [2][128][48] = 24,576 B
    _Float16* s_e   = s_q_raw;                               // [3][2][256] =  3,072 B
    _Float16* s_d   = s_q_raw + 3 * 2 * kC * kC;             // [3][2][256] =  3,072 B

    const size_t st_off = (size_t(h) * kDV + size_t(dv0) + size_t(l16)) * kDK + size_t(16 * warp + hi);
    const float* st_in = (PAR_MODE == 2)
        ? (B_buf + (size_t(g_id - 1) * size_t(H_V) * kDV * kDK) + st_off)
        : (state_f32 + st_off);

    ChunkIn in;
    load_chunk<FUSED>(src, c_begin, tid, in, write_out);

    wmma_fv8_t S0T = fv8_zero();
    if (read_init_s0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) S0T[k] = st_in[2 * k];
    }
    (void)zero_init_s0;
    comp_fence();

#pragma unroll 1
    for (int c_idx = c_begin; c_idx < c_end; ++c_idx) {
        const int m0    = c_idx * kC;
        const int L     = imin(kC, M - m0);
        const int n_cur = L * kRV;

        // (A) Prefetched registers -> LDS operands + register-packed c_j * k_n (zero s_k re-read in (F2)!).
        const int jv = tid >> 2;
        float Gj, Gt0, Gt1, Gt_out;
        const int tk0 = 2 * warp;
        const float gend = scan_g4(l16 < L ? in.g * kLog2E : 0.0f, jv / kRV, tk0, tk0 + 1, l16, Gj, Gt0, Gt1, Gt_out);
        const float ge   = gdp_exp2f(fminf(gend, 0.0f));
        const float c_t0 = gdp_exp2f(fminf(gend - Gt0, 0.0f));
        const float c_t1 = gdp_exp2f(fminf(gend - Gt1, 0.0f));
        const float egp  = gdp_exp2f(fminf(Gt_out, 0.0f));

        if (jv < kN) {
            const float bj = (jv < n_cur) ? in.b : 0.0f;
            *reinterpret_cast<float4*>(&s_v[jv][4 * (tid & 3)]) =
                make_float4(in.v.x * bj, in.v.y * bj, in.v.z * bj, in.v.w * bj);
            if ((tid & 3) == 0) {
                s_bg[jv] = bj * gdp_exp2f(fminf(Gj, 0.0f));
            }
        }

        uint2 kc_h[6], kc_l[6];
        if constexpr (FUSED) {
#pragma unroll 1
            for (int r = 0; r < 6; ++r) {
                const int j = warp * 6 + r;
                const float4 v = in.k[r];
                const float sq  = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
                const float inv = (j < n_cur) ? rsqrtf(sq + kNormEps) : 0.0f;
                const int off = j * kDK + k_block(4 * lane, j) + 4 * (lane & 3);
                st_split4_unit(s_k0 + off, s_k1 + off, v, inv);
                const float c_j = (r < 3) ? c_t0 : c_t1;
                pack_split4_unit(v, inv * c_j, kc_h[r], kc_l[r]);
            }
        } else {
#pragma unroll
            for (int r = 0; r < 6; ++r) {
                const int j = warp * 6 + r;
                const float4 v = in.k[r];
                const float sq  = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
                const float inv = (j < n_cur) ? rsqrtf(sq + kNormEps) : 0.0f;
                const int off = j * kDK + k_block(4 * lane, j) + 4 * (lane & 3);
                st_split4_unit(s_k0 + off, s_k1 + off, v, inv);
                const float c_j = (r < 3) ? c_t0 : c_t1;
                pack_split4_unit(v, inv * c_j, kc_h[r], kc_l[r]);
            }
        }
        if (write_out) {
            if constexpr (FUSED) {
#pragma unroll 1
                for (int r = 0; r < 2; ++r) {
                    const int t = tk0 + r;
                    const float4 v = in.q[r];
                    const float sq  = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
                    const float inv = (t < L) ? rsqrtf(sq + kNormEps) * kInvSqrtDk : 0.0f;
                    const int off = t * kDK + k_block(4 * lane, t) + 4 * (lane & 3);
                    st_split4_unit(s_q0 + off, s_q1 + off, v, inv);
                }
            } else {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int t = tk0 + r;
                    const float4 v = in.q[r];
                    const float sq  = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
                    const float inv = (t < L) ? rsqrtf(sq + kNormEps) * kInvSqrtDk : 0.0f;
                    const int off = t * kDK + k_block(4 * lane, t) + 4 * (lane & 3);
                    st_split4_unit(s_q0 + off, s_q1 + off, v, inv);
                }
            }
        }
        reinterpret_cast<uint4*>(s_t)[tid] = in.t0;
        if (tid < 32) reinterpret_cast<uint4*>(s_t)[256 + tid] = in.t1;

        comp_fence();
        // Split prefetch: issue Q/T/V/beta/g now (22 VGPRs) while K (24 VGPRs) waits until (F1)/(E)
        // after kc_h/kc_l are consumed — keeps peak live VGPRs <= 192 with 0 spills.
        load_chunk_meta<FUSED>(src, imin(c_idx + 1, c_end - 1), tid, in, write_out);
        comp_fence();
        wg_lds_barrier();   // 1: operands ready

        // (B) X0..X2 = diag(bg) K S0^T, X3 = Q S0^T (only when write_out).
        wmma_fv8_t X0 = fv8_zero(), X1 = fv8_zero(), X2 = fv8_zero(), X3 = fv8_zero();
        {
            wmma_hv_t s_hi, s_lo;
            pack_s0t_to_b(S0T, hi, s_hi, s_lo);
#pragma unroll 1
            for (int jt = 0; jt < 3; ++jt) {
                const int j   = 16 * jt + l16;
                const int off = j * kDK + k_block(16 * warp, j);
                wmma_fv8_t tmp = wmma_split3(ld_hv(s_k0 + off), ld_hv(s_k1 + off), s_hi, s_lo, fv8_zero());
#pragma unroll
                for (int k = 0; k < 8; ++k) tmp[k] *= s_bg[16 * jt + 2 * k + hi];
                if (jt == 0) X0 = tmp;
                else if (jt == 1) X1 = tmp;
                else X2 = tmp;
                comp_fence();
            }
            if (write_out) {
                const int off = l16 * kDK + k_block(16 * warp, l16);
                X3 = wmma_split3(ld_hv(s_q0 + off), ld_hv(s_q1 + off), s_hi, s_lo, fv8_zero());
            }
        }
        wg_lds_barrier();   // 2: s_k & s_q dead, safe to reuse s_k_raw for s_red

        // (C) Recursive-halving reduce-scatter inside s_red (aliased s_k_raw).
        const bool up4 = (warp & 4) != 0;
        wmma_fv8_t a0 = fv8_sel(up4, X2, X0);
        wmma_fv8_t a1 = fv8_sel(up4, X3, X1);
        red_put(s_red + ((warp * 2 + 0) << 8), fv8_sel(up4, X0, X2), base);
        red_put(s_red + ((warp * 2 + 1) << 8), fv8_sel(up4, X1, X3), base);
        wg_lds_barrier();   // 3
        red_add(s_red + (((warp ^ 4) * 2 + 0) << 8), a0, base);
        red_add(s_red + (((warp ^ 4) * 2 + 1) << 8), a1, base);
        const bool up2 = (warp & 2) != 0;
        wmma_fv8_t own = fv8_sel(up2, a1, a0);
        red_put(s_red + (((warp ^ 4) * 2 + 0) << 8), fv8_sel(up2, a0, a1), base);
        wg_lds_barrier();   // 4
        red_add(s_red + (((warp ^ 6) * 2 + 0) << 8), own, base);
        if (warp & 1) red_put(s_red + (((warp ^ 6) * 2 + 0) << 8), own, base);
        wg_lds_barrier();   // 5
        if ((warp & 1) == 0) red_add(s_red + (((warp ^ 7) * 2 + 0) << 8), own, base);

        // (D) E = beta V - Y (FP32 cancellation before FP16 split), stored in s_e (aliased s_q_raw[0..3071]).
        if ((warp & 1) == 0 && warp < 6) {
            const int jt = warp >> 1;
            wmma_fv8_t e;
#pragma unroll
            for (int k = 0; k < 8; ++k) e[k] = s_v[16 * jt + 2 * k + hi][l16] - own[k];
            st_tile_t(s_e + jt * 512, e, l16, hi);
        }
        // Wait for all warps to finish reading s_red before overwriting s_k_raw with s_kc.
        wg_lds_barrier();   // 6: E ready, s_red dead

        // (E) Delta = T_f16 * E (2 WMMAs/tile!) AND stage transposed s_kc into dead s_k_raw!
        if (warp < 3) {
            wmma_fv8_t delta = fv8_zero();
#pragma unroll 1
            for (int jt = 0; jt <= warp; ++jt) {
                const int off = (16 * warp + l16) * kN + 16 * jt;
                const _Float16* ep = s_e + jt * 512 + (l16 << 4);
                delta = wmma_f16_split2(ld_hv(s_t + off), ld_hv(ep), ld_hv(ep + 256), delta);
            }
            st_tile_t(s_d + warp * 512, delta, l16, hi);
        }
        store_kc_transposed(s_kc, warp, lane, kc_h, kc_l);
        comp_fence();
        // kc_h/kc_l (24 VGPRs) are dead now; issue next chunk's K[6] load to overlap (F1)+(F2)!
        load_chunk_k<FUSED>(src, imin(c_idx + 1, c_end - 1), tid, in.k);
        comp_fence();
        wg_lds_barrier();   // 7: Delta and s_kc ready

        // (F1) Warp 6: O = e^{G_{3t+2}} (Q S0^T) + GP_f16 Delta (2 WMMAs/tile!).
        if (write_out && warp == 6) {
            wmma_fv8_t o = fv8_zero();
#pragma unroll 1
            for (int jt = 0; jt < 3; ++jt) {
                const int off = (((jt == 2) ? 16 : 0) + l16) * kN + ((jt == 0) ? 16 : 32);
                const _Float16* dp = s_d + jt * 512 + (l16 << 4);
                o = wmma_f16_split2(ld_hv(s_t + off), ld_hv(dp), ld_hv(dp + 256), o);
            }
            float* out = out_f32 + (size_t(m0) * size_t(H_V) + size_t(h)) * kDV + size_t(dv0 + l16);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int t = 2 * k + hi;
                const float egp_t = wave_read(egp, 2 * k) * float(1 - hi) + wave_read(egp, 2 * k + 1) * float(hi);
                if (t < L) out[size_t(t) * size_t(H_V) * kDV] = egp_t * own[k] + o[k];
            }
        }

        // (F2) S0^T <- e^{G_end} S0^T + s_kc * Delta (ZERO scalar s_k FP16->FP32 or split2()!).
#pragma unroll
        for (int k = 0; k < 8; ++k) S0T[k] *= ge;
#pragma unroll 1
        for (int jt = 0; jt < 3; ++jt) {
            const int dk_r = 16 * warp + l16;
            const _Float16* dp = s_d + jt * 512 + (l16 << 4);
            S0T = wmma_split3(ld_hv_kc_swz(s_kc, dk_r, jt), ld_hv_kc_swz(s_kc + kDK * kN, dk_r, jt),
                              ld_hv(dp), ld_hv(dp + 256), S0T);
        }
        wg_lds_barrier();   // 8: LDS overwritten by next chunk
    }

    if constexpr (PAR_MODE == 0) {
        float* st_out = state_f32 + st_off;
#pragma unroll
        for (int k = 0; k < 8; ++k) st_out[2 * k] = S0T[k];
    } else if constexpr (PAR_MODE == 1) {
        float* b_out = B_buf + (size_t(g_id) * size_t(H_V) * kDV * kDK) + st_off;
#pragma unroll
        for (int k = 0; k < 8; ++k) b_out[2 * k] = S0T[k];
    }
}

// ============================================================================
// Parallel Scan Pass 1R: compute exact affine transition R_g^T [128][128] FP32
//   grid = (H_V * 8, G - 1), group g = blockIdx.y + 1 (g == 0 needs no R_0).
//   Starts from R^T = I_128, applies R^T <- ge*R^T - K_dec^T T (K_sc R^T) per chunk.
//   Stores R_g^T[dk_out][dk_in] = R_g[dk_in][dk_out] directly (coalesced for prefix!).
//   LDS: 24,576 (s_k/s_red/s_kc) + 6,144 (s_e/s_d) + 4,608 (s_t) + 192 (s_bg) = 35,520 B
//        (<= 43,690 B -> 3 CTAs/WGP = 6 waves/SIMD).
// ============================================================================

template <bool FUSED>
__global__ __launch_bounds__(kBlockThreads, 4)
void gdp_wy_par_pass1_R_c16_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    const _Float16* __restrict__ T_scratch_f16,
    float* __restrict__ R_buf,
    int M, int H_QK, int H_V, int num_chunks, int num_groups,
    typename ConvParamsSel<FUSED>::type fp)
{
    const int h  = static_cast<int>(blockIdx.x) >> 3;
    const int rs = static_cast<int>(blockIdx.x) & 7;
    if (h >= H_V) return;
    const int g_id = static_cast<int>(blockIdx.y) + 1;
    const int base_c = num_chunks / num_groups;
    const int rem_c  = num_chunks - base_c * num_groups;
    const int c_begin = g_id * base_c + imin(g_id, rem_c);
    const int c_end   = c_begin + base_c + ((g_id < rem_c) ? 1 : 0);
    if (c_begin >= c_end) return;

    const int h_qk = (h * H_QK) / H_V;
    const size_t q_dim   = size_t(H_QK) * kDK;
    const size_t k_dim   = size_t(H_QK) * kRV * kDK;
    const size_t qkv_dim = q_dim + k_dim + size_t(H_V) * kRV * kDV;
    const size_t k_off   = q_dim + size_t(h_qk) * kRV * kDK;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int base = l16 * kC + hi;

    __shared__ alignas(16) _Float16 s_k_raw[2 * kN * kDK];  // 24,576 B: s_k | s_red | s_kc
    __shared__ alignas(16) _Float16 s_ed[6 * 2 * kC * kC];  //  6,144 B: s_e[3] | s_d[3]
    __shared__ alignas(16) _Float16 s_t[kN * kN];           //  4,608 B: T FP16
    __shared__ float s_bg[kN];                              //    192 B (total 35,520 B)

    _Float16* s_k0  = s_k_raw;
    _Float16* s_k1  = s_k_raw + kN * kDK;
    float*    s_red = reinterpret_cast<float*>(s_k_raw);
    _Float16* s_kc  = s_k_raw;
    _Float16* s_e   = s_ed;
    _Float16* s_d   = s_ed + 3 * 512;

    // R0T initialized to I_128: row dk_out = 16*warp + 2k + hi, col dk_in = 16*rs + l16.
    wmma_fv8_t R0T;
    {
        const int col = (rs << 4) + l16;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int row = (warp << 4) + (k << 1) + hi;
            R0T[k] = (row == col) ? 1.0f : 0.0f;
        }
    }

    const int tk0 = 2 * warp;
#pragma unroll 1
    for (int c_idx = c_begin; c_idx < c_end; ++c_idx) {
        const int m0    = c_idx * kC;
        const int L     = imin(kC, M - m0);
        const int n_cur = L * kRV;
        const int last  = L - 1;

        const int tg = m0 + imin(l16, last);
        const float g_in = FUSED
            ? compute_g_fused(fp, tg, h, H_V)
            : g_f32[size_t(tg) * size_t(H_V) + size_t(h)];
        const int jv = tid >> 2;
        float Gj, Gt0, Gt1, unused_g;
        const float gend = scan_g4(l16 < L ? g_in * kLog2E : 0.0f, jv / kRV, tk0, tk0 + 1, 0, Gj, Gt0, Gt1, unused_g);
        const float ge   = gdp_exp2f(fminf(gend, 0.0f));
        const float c_t0 = gdp_exp2f(fminf(gend - Gt0, 0.0f));
        const float c_t1 = gdp_exp2f(fminf(gend - Gt1, 0.0f));
        if (jv < kN && (tid & 3) == 0) {
            const int tb = jv / kRV;
            const int uj = jv - tb * kRV;
            const float bj = (jv < n_cur)
                ? (FUSED ? compute_beta_fused(fp, m0 + imin(tb, last), h, uj, H_V)
                         : beta_f32[(size_t(m0 + imin(tb, last)) * size_t(H_V) + size_t(h)) * kRV + size_t(uj)])
                : 0.0f;
            s_bg[jv] = bj * gdp_exp2f(fminf(Gj, 0.0f));
        }

        const uint4* slot = reinterpret_cast<const uint4*>(
            T_scratch_f16 + (size_t(c_idx) * size_t(H_V) + size_t(h)) * size_t(kN * kN));
        reinterpret_cast<uint4*>(s_t)[tid] = slot[tid];
        if (tid < 32) reinterpret_cast<uint4*>(s_t)[256 + tid] = slot[256 + tid];

        uint2 kc_h[6], kc_l[6];
#pragma unroll 1
        for (int r = 0; r < 6; ++r) {
            const int j  = warp * 6 + r;
            const int u  = (r < 3) ? r : (r - 3);
            const int tj = imin((r < 3) ? tk0 : (tk0 + 1), last);
            const size_t ch = k_off + size_t(u) * kDK + size_t(4 * lane);
            const float4 v = FUSED
                ? ld_conv_silu_f4(qkv, fp, m0 + tj, qkv_dim, ch)
                : *reinterpret_cast<const float4*>(qkv + size_t(m0 + tj) * qkv_dim + ch);
            const float sq  = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
            const float inv = (j < n_cur) ? rsqrtf(sq + kNormEps) : 0.0f;
            const int off = j * kDK + k_block(4 * lane, j) + 4 * (lane & 3);
            st_split4_unit(s_k0 + off, s_k1 + off, v, inv);
            const float c_j = (r < 3) ? c_t0 : c_t1;
            pack_split4_unit(v, inv * c_j, kc_h[r], kc_l[r]);
        }
        wg_lds_barrier();   // 1

        wmma_fv8_t X[3];
        {
            wmma_hv_t r_hi, r_lo;
            pack_s0t_to_b(R0T, hi, r_hi, r_lo);
#pragma unroll
            for (int jt = 0; jt < 3; ++jt) {
                const int j   = 16 * jt + l16;
                const int off = j * kDK + k_block(16 * warp, j);
                X[jt] = wmma_split3(ld_hv(s_k0 + off), ld_hv(s_k1 + off), r_hi, r_lo, fv8_zero());
#pragma unroll
                for (int k = 0; k < 8; ++k) X[jt][k] *= s_bg[16 * jt + 2 * k + hi];
            }
        }
        wg_lds_barrier();   // 2: s_k dead

        const bool up4 = (warp & 4) != 0;
        wmma_fv8_t a0 = fv8_sel(up4, X[2], X[0]);
        wmma_fv8_t a1 = fv8_sel(up4, fv8_zero(), X[1]);
        red_put(s_red + ((warp * 2 + 0) << 8), fv8_sel(up4, X[0], X[2]), base);
        red_put(s_red + ((warp * 2 + 1) << 8), fv8_sel(up4, X[1], fv8_zero()), base);
        wg_lds_barrier();   // 3
        red_add(s_red + (((warp ^ 4) * 2 + 0) << 8), a0, base);
        red_add(s_red + (((warp ^ 4) * 2 + 1) << 8), a1, base);
        const bool up2 = (warp & 2) != 0;
        wmma_fv8_t own = fv8_sel(up2, a1, a0);
        red_put(s_red + (((warp ^ 4) * 2 + 0) << 8), fv8_sel(up2, a0, a1), base);
        wg_lds_barrier();   // 4
        red_add(s_red + (((warp ^ 6) * 2 + 0) << 8), own, base);
        if (warp & 1) red_put(s_red + (((warp ^ 6) * 2 + 0) << 8), own, base);
        wg_lds_barrier();   // 5
        if ((warp & 1) == 0) red_add(s_red + (((warp ^ 7) * 2 + 0) << 8), own, base);

        if ((warp & 1) == 0 && warp < 6) {
            const int jt = warp >> 1;
            wmma_fv8_t e;
#pragma unroll
            for (int k = 0; k < 8; ++k) e[k] = -own[k];
            st_tile_t(s_e + jt * 512, e, l16, hi);
        }
        wg_lds_barrier();   // 6: E ready, s_red dead

        if (warp < 3) {
            wmma_fv8_t delta = fv8_zero();
#pragma unroll 1
            for (int jt = 0; jt <= warp; ++jt) {
                const int off = (16 * warp + l16) * kN + 16 * jt;
                const _Float16* ep = s_e + jt * 512 + (l16 << 4);
                delta = wmma_f16_split2(ld_hv(s_t + off), ld_hv(ep), ld_hv(ep + 256), delta);
            }
            st_tile_t(s_d + warp * 512, delta, l16, hi);
        }
        store_kc_transposed(s_kc, warp, lane, kc_h, kc_l);
        wg_lds_barrier();   // 7

#pragma unroll
        for (int k = 0; k < 8; ++k) R0T[k] *= ge;
#pragma unroll 1
        for (int jt = 0; jt < 3; ++jt) {
            const int dk_r = 16 * warp + l16;
            const _Float16* dp = s_d + jt * 512 + (l16 << 4);
            R0T = wmma_split3(ld_hv_kc_swz(s_kc, dk_r, jt), ld_hv_kc_swz(s_kc + kDK * kN, dk_r, jt),
                              ld_hv(dp), ld_hv(dp + 256), R0T);
        }
        wg_lds_barrier();   // 8
    }

    float* r_dst = R_buf + (size_t(g_id - 1) * size_t(H_V) + size_t(h)) * size_t(kDK * kDK)
                 + size_t((warp << 4) + hi) * kDK + size_t((rs << 4) + l16);
#pragma unroll
    for (int k = 0; k < 8; ++k) r_dst[size_t(2 * k) * kDK] = R0T[k];
}

// ============================================================================
// Parallel Scan Prefix: S_{g+1} = S_g R_g + B_g over g = 1..G-1 (only 96 CTAs!)
//   R_buf[g-1] stores R_g^T[dk_out][dk_in] (coalesced for WMMA A * B^T!).
//   B_buf[0] initially holds S_1; loop writes S_{g+1} into B_buf[g] (g < G-1)
//   and final S_G into state_f32.
//   LDS: 8,192 B (s_s[2][16][128]).
// ============================================================================

__global__ __launch_bounds__(kBlockThreads, 4)
void gdp_wy_par_prefix_c16_kernel(
    const float* __restrict__ R_buf,
    float* __restrict__ B_buf,
    float* __restrict__ state_f32,
    int H_V, int num_groups)
{
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int s = static_cast<int>(blockIdx.x) & 3;
    if (h >= H_V) return;

    const int dv0  = s * kDVRows;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    __shared__ alignas(16) _Float16 s_s[2][kC * kDK];   // 8,192 B

    const size_t st_off = (size_t(h) * kDV + size_t(dv0) + size_t(hi)) * kDK + size_t((warp << 4) + l16);
    wmma_fv8_t S_cur;
    {
        const float* p = B_buf + st_off;
#pragma unroll
        for (int k = 0; k < 8; ++k) S_cur[k] = p[size_t(2 * k) * kDK];
    }

#pragma unroll 1
    for (int g = 1; g < num_groups; ++g) {
        // Stage S_cur [16][128] into Split-FP16 s_s.
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int e = ((k << 1) + hi) * kDK + (warp << 4) + l16;
            uint16_t vh, vl;
            split1(S_cur[k], vh, vl);
            s_s[0][e] = __builtin_bit_cast(_Float16, vh);
            s_s[1][e] = __builtin_bit_cast(_Float16, vl);
        }
        wg_lds_barrier();

        // Load B_g[dv][dk] for warp's 16-col tile.
        const float* bp = B_buf + (size_t(g) * size_t(H_V) * kDV * kDK) + st_off;
        wmma_fv8_t acc;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = bp[size_t(2 * k) * kDK];

        const float* Rg = R_buf + (size_t(g - 1) * size_t(H_V) + size_t(h)) * size_t(kDK * kDK)
                        + size_t((warp << 4) + l16) * kDK;
#pragma unroll 1
        for (int kk = 0; kk < 8; ++kk) {
            const int koff = kk << 4;
            const _Float16* ap0 = &s_s[0][l16 * kDK + koff];
            const _Float16* ap1 = &s_s[1][l16 * kDK + koff];
            // Load 16 floats of R_g^T[16*warp + l16][16*kk + 0..15] -> Split-FP16 fragment B.
            const float4* rp = reinterpret_cast<const float4*>(Rg + koff);
            wmma_u32x8_t bh, bl;
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const float4 rv = rp[f];
                uint32_t h0, l0, h1, l1;
                split2(rv.x, rv.y, h0, l0);
                split2(rv.z, rv.w, h1, l1);
                bh[2 * f + 0] = h0;
                bl[2 * f + 0] = l0;
                bh[2 * f + 1] = h1;
                bl[2 * f + 1] = l1;
            }
            acc = wmma_split3(ld_hv(ap0), ld_hv(ap1),
                              __builtin_bit_cast(wmma_hv_t, bh),
                              __builtin_bit_cast(wmma_hv_t, bl), acc);
        }
        S_cur = acc;
        if (g < num_groups - 1) {
            float* bout = B_buf + (size_t(g) * size_t(H_V) * kDV * kDK) + st_off;
#pragma unroll
            for (int k = 0; k < 8; ++k) bout[size_t(2 * k) * kDK] = S_cur[k];
        }
        wg_lds_barrier();
    }

    float* st_out = state_f32 + st_off;
#pragma unroll
    for (int k = 0; k < 8; ++k) st_out[size_t(2 * k) * kDK] = S_cur[k];
}

// ============================================================================
// Tail helpers for optional fused conv1d_silu_k4 + compute_gates + norm
// ============================================================================

__global__ __launch_bounds__(256)
void gdp_wy_update_conv_state_k4_kernel(
    const float* __restrict__ qkv_raw,
    float* __restrict__ conv_state,
    int M, int C)
{
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= C) return;
    float h0, h1, h2;
    if (M >= 3) {
        h0 = qkv_raw[size_t(M - 3) * size_t(C) + size_t(c)];
        h1 = qkv_raw[size_t(M - 2) * size_t(C) + size_t(c)];
        h2 = qkv_raw[size_t(M - 1) * size_t(C) + size_t(c)];
    } else {
        float* cs = conv_state + size_t(c) * 3ULL;
        const float o1 = cs[1], o2 = cs[2];
        if (M == 2) {
            h0 = o2;
            h1 = qkv_raw[size_t(c)];
            h2 = qkv_raw[size_t(C) + size_t(c)];
        } else if (M == 1) {
            h0 = o1;
            h1 = o2;
            h2 = qkv_raw[size_t(c)];
        } else {
            return;
        }
    }
    float* cs = conv_state + size_t(c) * 3ULL;
    cs[0] = h0;
    cs[1] = h1;
    cs[2] = h2;
}

// Only used by the affine BF16 path (M > 4096).
__global__ void gdp_wy_update_conv_state_k4_kernel(
    const uint16_t* __restrict__ qkv_raw, float* __restrict__ conv_state, int M, int C)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int j = 0; j < 3; ++j)
        conv_state[size_t(c)*3+j] = bf16_bits_to_f32(qkv_raw[size_t(M-3+j)*C+c]);
}

__global__ __launch_bounds__(64)
void gdp_wy_mamba2_gate_and_norm_dv64_kernel(
    float* __restrict__ out,
    const float* __restrict__ z_gate,
    const float* __restrict__ o_norm_w,
    int M, int V_HEADS, float eps)
{
    constexpr int DV = kDV;
    const int m = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (m >= M || h >= V_HEADS) return;
    const int d = static_cast<int>(threadIdx.x);
    const int warp = d >> 5;
    const int lane = d & 31;

    const size_t off = (size_t(m) * size_t(V_HEADS) + size_t(h)) * DV + size_t(d);
    const float val = out[off] * silu_safe_dev(z_gate[off]);
    const float sq  = warp_sum(val * val);
    __shared__ float s_red[2];
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1]) / float(DV) + eps);
    __syncthreads();
    out[off] = val * s_red[0] * (o_norm_w ? o_norm_w[size_t(h) * DV + size_t(d)] : 1.0f);
}

// ============================================================================
// W25-6 Fast L2-Resident Fused Pipeline (for H_QK == H_V):
//   Fixes Slot 25's 129.0 ms/1K (4.18x slowdown vs 30.9 ms/1K legacy):
//     1. Prep runs conv1d_silu_k4 + gates + L2-norm + FP16 packing once per
//        token using a VGPR 4-tap shift register + nontemporal qkv_raw loads
//        (eliminates 17x redundant conv1d + 4x unshared tap amplification = 88 GiB/1K!),
//        writes head-major chunk-contiguous Q_p, K_p, V_p, G_meta into the
//        L2-resident slice of T_scratch, and fuses the rolling conv_state update.
//     2. Stage 1 reads Q_p, K_p, G_meta directly from L2 (4 barriers, no global
//        scratch besides prep, grid=(H_V, nc_s)).
//     3. Stage 2+3 runs single-pass (G=1, 96 CTAs = 100% of RX 7900 XTX 96 CUs,
//        eliminates 3.625x par_scan R/B/Pass-2 amplification), reads Q_p/K_p/V_p/T_p
//        directly from L2 (0 B scratch, 1-barrier flat s_red, 4 barriers/chunk,
//        0 s_k/s_q/s_kc, 0 exp/rcp/rsq, 0 bank conflicts, c_dec applied to Delta;
//        K^T tiles are staged from K_p into the dead s_red tail — no Kt_p scratch).
//     4. GateNorm v2 uses 1 Wave32 per (m, h) with float2 (0 LDS, 0 barriers,
//        16x fewer CTAs than the old 64-thread kernel).
// ============================================================================

inline constexpr size_t kGMetaFloats = 256;          // 1,024 B per (h, c)
inline constexpr int    kPrepThreads = 192;          // 6 warps: w0=Q, w1..3=K0..2, w4=V01, w5=V2+G

template <bool Split>
using PrepValue = std::conditional_t<Split, float, _Float16>;

template <bool Split>
inline constexpr int kPrepPlanes = Split ? 2 : 1;

template <bool Split>
struct PrepLayout {
    _Float16* q_p;      // [H_QK][nc_s][planes][8][16][16]
    _Float16* k_p;      // [H_QK][nc_s][planes][8][48][16]
    PrepValue<Split>* v_p; // [H_V][nc_s][48][64]
    _Float16* t_p;      // [H_V][nc_s][48][48]            4,608 B / slot
    float*    g_meta;   // [H_V][nc_s][256]               1,024 B / slot
    int       nc_s;
};

// W30-LaneD: Kt_p (24,576 B/slot = 32.7% of prep scratch) is gone — Stage 2+3
// now transposes K_p tiles into the dead s_red tail before (F2). 512 tokens =
// 37.125 MiB (was 55.125 MiB); 1024 tokens = 74.25 MiB <= 116.5 MiB scratch.
template <bool Split>
inline constexpr size_t prep_slice_bytes(int sm, int H_QK, int H_V) noexcept {
    if (sm <= 0 || H_QK <= 0 || H_V <= 0) return 0;
    const size_t nc_s = gdp_wy_wmma_num_chunks(sm);
    return size_t(H_QK) * nc_s * kPrepPlanes<Split> * (4096ULL + 12288ULL) +
           size_t(H_V)  * nc_s * (3072ULL * sizeof(PrepValue<Split>) + 4608ULL + 1024ULL);
}

template <bool Split>
inline PrepLayout<Split> make_prep_layout(void* base, int sm, int H_QK, int H_V) noexcept {
    PrepLayout<Split> L{};
    const size_t nc_s = gdp_wy_wmma_num_chunks(sm);
    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    L.q_p    = reinterpret_cast<_Float16*>(p); p += size_t(H_QK) * nc_s * 4096ULL * kPrepPlanes<Split>;
    L.k_p    = reinterpret_cast<_Float16*>(p); p += size_t(H_QK) * nc_s * 12288ULL * kPrepPlanes<Split>;
    L.v_p    = reinterpret_cast<PrepValue<Split>*>(p); p += size_t(H_V) * nc_s * 3072ULL * sizeof(PrepValue<Split>);
    L.t_p    = reinterpret_cast<_Float16*>(p); p += size_t(H_V)  * nc_s * 4608ULL;
    L.g_meta = reinterpret_cast<float*>(p);
    L.nc_s   = static_cast<int>(nc_s);
    return L;
}

template <bool Split>
inline int pick_prep_slice_tokens(int M, int H_QK, int H_V, size_t scratch_bytes) noexcept {
    if (H_QK != H_V || M <= 0) return 0;
    constexpr int kCandidates[7] = {1024, 512, 256, 128, 64, 32, 16};
    for (int cand : kCandidates) {
        if (cand > M && cand > 16) continue;
        const int eff = (cand > M) ? M : cand;
        if (prep_slice_bytes<Split>(eff, H_QK, H_V) <= scratch_bytes) {
            return eff;
        }
    }
    return 0;
}

__device__ __forceinline__ void prep_chunk_gates(
    const FusedConvParams& fp, int m0, int M, int h, int H_V, int lane,
    float* __restrict__ g_meta_slot, float s_beta_row[kRV][kC])
{
    const int L = imin(kC, M - m0);
    float g_t = 0.0f;
    if (lane < L) {
        g_t = compute_g_fused(fp, m0 + lane, h, H_V) * kLog2E;
    }
    float G_t = g_t;
#pragma unroll
    for (int off = 1; off < kC; off <<= 1) {
        const float prev = __shfl_up(G_t, off, 32);
        if (lane >= off && lane < kC) G_t += prev;
    }
    const float G_end = __shfl(G_t, kC - 1, 32);
    if (lane < kC) {
        const bool valid = (lane < L);
        const float g_cl = fminf(G_t, 0.0f);
        const float e_gt = gdp_exp2f(g_cl);
        const float c_d  = gdp_exp2f(fminf(G_end - G_t, 0.0f));
        g_meta_slot[192 + lane] = e_gt;
        if (lane == kC - 1) g_meta_slot[208] = gdp_exp2f(fminf(G_end, 0.0f));
#pragma unroll
        for (int u = 0; u < kRV; ++u) {
            const float bu = valid ? compute_beta_fused(fp, m0 + lane, h, u, H_V) : 0.0f;
            const int j = lane * kRV + u;
            g_meta_slot[j]       = G_t;   // log2-scaled G (internal prep scratch only)
            g_meta_slot[48 + j]  = bu;
            g_meta_slot[96 + j]  = bu * e_gt;
            g_meta_slot[144 + j] = c_d;
            s_beta_row[u][lane]  = bu;
        }
    }
}

template <bool Split>
__global__ __launch_bounds__(kPrepThreads, 4)
void gdp_wy_prep_conv_gates_c16_kernel(
    const float* __restrict__ qkv_raw,
    float* __restrict__ conv_state_io,
    FusedConvParams fp,
    _Float16* __restrict__ q_p,
    _Float16* __restrict__ k_p,
    PrepValue<Split>* __restrict__ v_p,
    float* __restrict__ g_meta,
    int slice_off, int sm, int M, int H_V, int nc_s, int c_per_blk, bool update_conv_state)
{
    const int h       = static_cast<int>(blockIdx.x);
    const int c_start = static_cast<int>(blockIdx.y) * c_per_blk;
    if (h >= H_V || c_start >= nc_s) return;
    const int n_c = imin(c_per_blk, nc_s - c_start);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t q_dim   = size_t(H_V) * kDK;
    const size_t k_dim   = size_t(H_V) * kRV * kDK;
    const size_t qkv_dim = q_dim + k_dim + size_t(H_V) * kRV * kDV;

    // Channel assignment: w0=Q, w1..3=K(u=0..2), w4=V(u=0 on l<16, u=1 on l>=16), w5=V(u=2 on l<16).
    const bool is_qk     = (warp < 4);
    const bool is_k      = (warp >= 1 && warp <= 3);
    const bool active_ch = (warp < 5) || (lane < 16);
    const int  u_k       = warp - 1;
    const int  v_u       = (warp == 4) ? (lane >> 4) : 2;
    const int  v_l16     = lane & 15;
    const size_t ch_off  = is_qk
        ? ((warp == 0) ? (size_t(h) * kDK + size_t(lane << 2))
                       : (q_dim + (size_t(h) * kRV + size_t(u_k)) * kDK + size_t(lane << 2)))
        : (q_dim + k_dim + (size_t(h) * kRV + size_t(v_u)) * kDV + size_t(v_l16 << 2));

    __shared__ float s_beta[2][kRV][kC];                    //    384 B (0 s_ktr transpose staging!)

    float4 wa = make_float4(0, 0, 0, 0), wb = wa, wc = wa, wd = wa;
    float4 h0 = wa, h1 = wa, h2 = wa;
    const int m0_blk = slice_off + c_start * kC;

    if (active_ch) {
        const float4* wp = reinterpret_cast<const float4*>(fp.conv_w + ch_off * 4ULL);
        wa = wp[0]; wb = wp[1]; wc = wp[2]; wd = wp[3];
        if (m0_blk >= 3) {
            h0 = *reinterpret_cast<const float4*>(qkv_raw + size_t(m0_blk - 3) * qkv_dim + ch_off);
            h1 = *reinterpret_cast<const float4*>(qkv_raw + size_t(m0_blk - 2) * qkv_dim + ch_off);
            h2 = *reinterpret_cast<const float4*>(qkv_raw + size_t(m0_blk - 1) * qkv_dim + ch_off);
        } else {
            const float* cs = conv_state_io + ch_off * 3ULL;
            h0 = make_float4(cs[0 * 3 + m0_blk], cs[1 * 3 + m0_blk], cs[2 * 3 + m0_blk], cs[3 * 3 + m0_blk]);
            h1 = (m0_blk >= 2)
                ? *reinterpret_cast<const float4*>(qkv_raw + size_t(m0_blk - 2) * qkv_dim + ch_off)
                : make_float4(cs[0 * 3 + m0_blk + 1], cs[1 * 3 + m0_blk + 1], cs[2 * 3 + m0_blk + 1], cs[3 * 3 + m0_blk + 1]);
            h2 = (m0_blk >= 1)
                ? *reinterpret_cast<const float4*>(qkv_raw + size_t(m0_blk - 1) * qkv_dim + ch_off)
                : make_float4(cs[0 * 3 + m0_blk + 2], cs[1 * 3 + m0_blk + 2], cs[2 * 3 + m0_blk + 2], cs[3 * 3 + m0_blk + 2]);
        }
    }

    // Precompute gates for the first chunk of this CTA.
    if (warp == 5) {
        const size_t slot0 = size_t(h) * size_t(nc_s) + size_t(c_start);
        prep_chunk_gates(fp, m0_blk, M, h, H_V, lane, g_meta + (slot0 << 8), s_beta[0]);
    }
    __syncthreads();

    const int dk_tile = lane >> 2;
    const int dk_in   = (lane & 3) << 2;

#pragma unroll 1
    for (int lc = 0; lc < n_c; ++lc) {
        const int    c    = c_start + lc;
        const int    m0   = slice_off + c * kC;
        const int    L    = imin(kC, M - m0);
        const size_t slot = size_t(h) * size_t(nc_s) + size_t(c);

        _Float16* qp0 = q_p + (slot * kPrepPlanes<Split>) * 2048 + dk_tile * 256 + dk_in;
        _Float16* qp1 = qp0 + 2048;
        _Float16* kp0 = k_p + (slot * kPrepPlanes<Split>) * 6144 + dk_tile * 768 + dk_in;
        _Float16* kp1 = kp0 + 6144;
        PrepValue<Split>* vp = v_p + slot * 3072 + size_t(v_l16 << 2);

#pragma unroll 1
        for (int t = 0; t < kC; ++t) {
            float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active_ch && t < L) {
                const float4 x = ld_f4_nt(qkv_raw + size_t(m0 + t) * qkv_dim + ch_off);
                const float d0 = fmaf(wa.x, h0.x, fmaf(wa.y, h1.x, fmaf(wa.z, h2.x, wa.w * x.x)));
                const float d1 = fmaf(wb.x, h0.y, fmaf(wb.y, h1.y, fmaf(wb.z, h2.y, wb.w * x.y)));
                const float d2 = fmaf(wc.x, h0.z, fmaf(wc.y, h1.z, fmaf(wc.z, h2.z, wc.w * x.z)));
                const float d3 = fmaf(wd.x, h0.w, fmaf(wd.y, h1.w, fmaf(wd.z, h2.w, wd.w * x.w)));
                h0 = h1; h1 = h2; h2 = x;
                y = make_float4(silu_safe_dev(d0), silu_safe_dev(d1), silu_safe_dev(d2), silu_safe_dev(d3));
            }
            if (is_qk) {
                const float sq  = warp_sum(fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w))));
                const float inv = (t < L) ? (rsqrtf(sq + kNormEps) * (warp == 0 ? kInvSqrtDk : 1.0f)) : 0.0f;
                uint2 hi2, lo2;
                if constexpr (Split) {
                    pack_split4_unit(y, inv, hi2, lo2);
                } else {
                    hi2 = make_uint2(uint32_t(f16_bits(y.x * inv)) | (uint32_t(f16_bits(y.y * inv)) << 16),
                                     uint32_t(f16_bits(y.z * inv)) | (uint32_t(f16_bits(y.w * inv)) << 16));
                }
                if (warp == 0) {
                    *reinterpret_cast<uint2*>(qp0 + t * 16) = hi2;
                    if constexpr (Split) *reinterpret_cast<uint2*>(qp1 + t * 16) = lo2;
                } else {
                    const int j = t * kRV + u_k;
                    *reinterpret_cast<uint2*>(kp0 + j * 16) = hi2;
                    if constexpr (Split) *reinterpret_cast<uint2*>(kp1 + j * 16) = lo2;
                }
            } else if (active_ch) {
                const float bj = (t < L) ? s_beta[lc & 1][v_u][t] : 0.0f;
                const int j = t * kRV + v_u;
                const float4 v = make_float4(y.x * bj, y.y * bj, y.z * bj, y.w * bj);
                if constexpr (Split) {
                    *reinterpret_cast<float4*>(vp + j * kDV) = v;
                } else {
                    const auto half_bits = [](float x) {
                        return uint32_t(f16_bits(fminf(fmaxf(x, -kF16MaxFinite), kF16MaxFinite)));
                    };
                    *reinterpret_cast<uint2*>(vp + j * kDV) =
                        make_uint2(half_bits(v.x) | (half_bits(v.y) << 16),
                                   half_bits(v.z) | (half_bits(v.w) << 16));
                }
            }
        }
        (void)is_k;

        // Overlap next chunk's gate/beta compute on warp 5 before barrier.
        if (warp == 5 && lc + 1 < n_c) {
            const size_t slot_n = size_t(h) * size_t(nc_s) + size_t(c + 1);
            prep_chunk_gates(fp, m0 + kC, M, h, H_V, lane, g_meta + (slot_n << 8), s_beta[(lc + 1) & 1]);
        }
        __syncthreads();
    }

    // Fuse rolling conv_state update (single writer path: tblock 0 only; no cross-block race).
    // For M >= 3 the final 3 raw qkv rows are the exact post-conv state (matches the deferred
    // update kernel bit-for-bit); for M < 3 there is exactly one tblock and h0/h1/h2 already
    // hold the shifted state.  Only blockIdx.y == 0 ever reads conv_state (m0_blk < 3), and
    // it is the same thread's program-order read -> write, so no independent kernel is needed.
    if (update_conv_state && active_ch && blockIdx.y == 0) {
        float4 c0, c1, c2;
        if (M >= 3) {
            c0 = *reinterpret_cast<const float4*>(qkv_raw + size_t(M - 3) * qkv_dim + ch_off);
            c1 = *reinterpret_cast<const float4*>(qkv_raw + size_t(M - 2) * qkv_dim + ch_off);
            c2 = *reinterpret_cast<const float4*>(qkv_raw + size_t(M - 1) * qkv_dim + ch_off);
        } else {
            c0 = h0;
            c1 = h1;
            c2 = h2;
        }
        float* cs = conv_state_io + ch_off * 3ULL;
        cs[0 * 3 + 0] = c0.x; cs[0 * 3 + 1] = c1.x; cs[0 * 3 + 2] = c2.x;
        cs[1 * 3 + 0] = c0.y; cs[1 * 3 + 1] = c1.y; cs[1 * 3 + 2] = c2.y;
        cs[2 * 3 + 0] = c0.z; cs[2 * 3 + 1] = c1.z; cs[2 * 3 + 2] = c2.z;
        cs[3 * 3 + 0] = c0.w; cs[3 * 3 + 1] = c1.w; cs[3 * 3 + 2] = c2.w;
    }
}

template <bool Split>
__device__ __forceinline__ void gdp_wy_prep_conv_gates_c16_bf16_body(
    const uint16_t* __restrict__ qkv_raw,
    float* __restrict__ conv_state_io,
    FusedConvParams fp,
    _Float16* __restrict__ q_p,
    _Float16* __restrict__ k_p,
    PrepValue<Split>* __restrict__ v_p,
    float* __restrict__ g_meta,
    int slice_off, int sm, int M, int H_V, int nc_s, int c_per_blk, bool update_conv_state)
{
    const int h       = static_cast<int>(blockIdx.x);
    const int c_start = static_cast<int>(blockIdx.y) * c_per_blk;
    if (h >= H_V || c_start >= nc_s) return;
    const int n_c = imin(c_per_blk, nc_s - c_start);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t q_dim   = size_t(H_V) * kDK;
    const size_t k_dim   = size_t(H_V) * kRV * kDK;
    const size_t qkv_dim = q_dim + k_dim + size_t(H_V) * kRV * kDV;

    // Channel assignment: w0=Q, w1..3=K(u=0..2), w4=V(u=0 on l<16, u=1 on l>=16), w5=V(u=2 on l<16).
    const bool is_qk     = (warp < 4);
    const bool is_k      = (warp >= 1 && warp <= 3);
    const bool active_ch = (warp < 5) || (lane < 16);
    const int  u_k       = warp - 1;
    const int  v_u       = (warp == 4) ? (lane >> 4) : 2;
    const int  v_l16     = lane & 15;
    const size_t ch_off  = is_qk
        ? ((warp == 0) ? (size_t(h) * kDK + size_t(lane << 2))
                       : (q_dim + (size_t(h) * kRV + size_t(u_k)) * kDK + size_t(lane << 2)))
        : (q_dim + k_dim + (size_t(h) * kRV + size_t(v_u)) * kDV + size_t(v_l16 << 2));

    __shared__ float s_beta[2][kRV][kC];                    //    384 B (0 s_ktr transpose staging!)

    float4 wa = make_float4(0, 0, 0, 0), wb = wa, wc = wa, wd = wa;
    float4 h0 = wa, h1 = wa, h2 = wa;
    const int m0_blk = slice_off + c_start * kC;

    if (active_ch) {
        const float4* wp = reinterpret_cast<const float4*>(fp.conv_w + ch_off * 4ULL);
        wa = wp[0]; wb = wp[1]; wc = wp[2]; wd = wp[3];
        if (m0_blk >= 3) {
            h0 = qkv_ld4_reg(qkv_raw + size_t(m0_blk - 3) * qkv_dim + ch_off);
            h1 = qkv_ld4_reg(qkv_raw + size_t(m0_blk - 2) * qkv_dim + ch_off);
            h2 = qkv_ld4_reg(qkv_raw + size_t(m0_blk - 1) * qkv_dim + ch_off);
        } else {
            const float* cs = conv_state_io + ch_off * 3ULL;
            h0 = make_float4(cs[0 * 3 + m0_blk], cs[1 * 3 + m0_blk], cs[2 * 3 + m0_blk], cs[3 * 3 + m0_blk]);
            h1 = (m0_blk >= 2)
                ? qkv_ld4_reg(qkv_raw + size_t(m0_blk - 2) * qkv_dim + ch_off)
                : make_float4(cs[0 * 3 + m0_blk + 1], cs[1 * 3 + m0_blk + 1], cs[2 * 3 + m0_blk + 1], cs[3 * 3 + m0_blk + 1]);
            h2 = (m0_blk >= 1)
                ? qkv_ld4_reg(qkv_raw + size_t(m0_blk - 1) * qkv_dim + ch_off)
                : make_float4(cs[0 * 3 + m0_blk + 2], cs[1 * 3 + m0_blk + 2], cs[2 * 3 + m0_blk + 2], cs[3 * 3 + m0_blk + 2]);
        }
    }

    // Precompute gates for the first chunk of this CTA.
    if (warp == 5) {
        const size_t slot0 = size_t(h) * size_t(nc_s) + size_t(c_start);
        prep_chunk_gates(fp, m0_blk, M, h, H_V, lane, g_meta + (slot0 << 8), s_beta[0]);
    }
    __syncthreads();

    const int dk_tile = lane >> 2;
    const int dk_in   = (lane & 3) << 2;

#pragma unroll 1
    for (int lc = 0; lc < n_c; ++lc) {
        const int    c    = c_start + lc;
        const int    m0   = slice_off + c * kC;
        const int    L    = imin(kC, M - m0);
        const size_t slot = size_t(h) * size_t(nc_s) + size_t(c);

        _Float16* qp0 = q_p + (slot * kPrepPlanes<Split>) * 2048 + dk_tile * 256 + dk_in;
        _Float16* qp1 = qp0 + 2048;
        _Float16* kp0 = k_p + (slot * kPrepPlanes<Split>) * 6144 + dk_tile * 768 + dk_in;
        _Float16* kp1 = kp0 + 6144;
        PrepValue<Split>* vp = v_p + slot * 3072 + size_t(v_l16 << 2);

#pragma unroll 1
        for (int t = 0; t < kC; ++t) {
            float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active_ch && t < L) {
                const float4 x = qkv_ld4_nt(qkv_raw + size_t(m0 + t) * qkv_dim + ch_off);
                const float d0 = fmaf(wa.x, h0.x, fmaf(wa.y, h1.x, fmaf(wa.z, h2.x, wa.w * x.x)));
                const float d1 = fmaf(wb.x, h0.y, fmaf(wb.y, h1.y, fmaf(wb.z, h2.y, wb.w * x.y)));
                const float d2 = fmaf(wc.x, h0.z, fmaf(wc.y, h1.z, fmaf(wc.z, h2.z, wc.w * x.z)));
                const float d3 = fmaf(wd.x, h0.w, fmaf(wd.y, h1.w, fmaf(wd.z, h2.w, wd.w * x.w)));
                h0 = h1; h1 = h2; h2 = x;
                y = make_float4(silu_safe_dev(d0), silu_safe_dev(d1), silu_safe_dev(d2), silu_safe_dev(d3));
            }
            if (is_qk) {
                const float sq  = warp_sum(fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w))));
                const float inv = (t < L) ? (rsqrtf(sq + kNormEps) * (warp == 0 ? kInvSqrtDk : 1.0f)) : 0.0f;
                uint2 hi2, lo2;
                if constexpr (Split) {
                    pack_split4_unit(y, inv, hi2, lo2);
                } else {
                    hi2 = make_uint2(uint32_t(f16_bits(y.x * inv)) | (uint32_t(f16_bits(y.y * inv)) << 16),
                                     uint32_t(f16_bits(y.z * inv)) | (uint32_t(f16_bits(y.w * inv)) << 16));
                }
                if (warp == 0) {
                    *reinterpret_cast<uint2*>(qp0 + t * 16) = hi2;
                    if constexpr (Split) *reinterpret_cast<uint2*>(qp1 + t * 16) = lo2;
                } else {
                    const int j = t * kRV + u_k;
                    *reinterpret_cast<uint2*>(kp0 + j * 16) = hi2;
                    if constexpr (Split) *reinterpret_cast<uint2*>(kp1 + j * 16) = lo2;
                }
            } else if (active_ch) {
                const float bj = (t < L) ? s_beta[lc & 1][v_u][t] : 0.0f;
                const int j = t * kRV + v_u;
                const float4 v = make_float4(y.x * bj, y.y * bj, y.z * bj, y.w * bj);
                if constexpr (Split) {
                    *reinterpret_cast<float4*>(vp + j * kDV) = v;
                } else {
                    const auto half_bits = [](float x) {
                        return uint32_t(f16_bits(fminf(fmaxf(x, -kF16MaxFinite), kF16MaxFinite)));
                    };
                    *reinterpret_cast<uint2*>(vp + j * kDV) =
                        make_uint2(half_bits(v.x) | (half_bits(v.y) << 16),
                                   half_bits(v.z) | (half_bits(v.w) << 16));
                }
            }
        }
        (void)is_k;

        // Overlap next chunk's gate/beta compute on warp 5 before barrier.
        if (warp == 5 && lc + 1 < n_c) {
            const size_t slot_n = size_t(h) * size_t(nc_s) + size_t(c + 1);
            prep_chunk_gates(fp, m0 + kC, M, h, H_V, lane, g_meta + (slot_n << 8), s_beta[(lc + 1) & 1]);
        }
        __syncthreads();
    }

    // Fuse rolling conv_state update (single writer path: tblock 0 only; no cross-block race).
    // For M >= 3 the final 3 raw qkv rows are the exact post-conv state (matches the deferred
    // update kernel bit-for-bit); for M < 3 there is exactly one tblock and h0/h1/h2 already
    // hold the shifted state.  Only blockIdx.y == 0 ever reads conv_state (m0_blk < 3), and
    // it is the same thread's program-order read -> write, so no independent kernel is needed.
    if (update_conv_state && active_ch && blockIdx.y == 0) {
        float4 c0, c1, c2;
        if (M >= 3) {
            c0 = qkv_ld4_reg(qkv_raw + size_t(M - 3) * qkv_dim + ch_off);
            c1 = qkv_ld4_reg(qkv_raw + size_t(M - 2) * qkv_dim + ch_off);
            c2 = qkv_ld4_reg(qkv_raw + size_t(M - 1) * qkv_dim + ch_off);
        } else {
            c0 = h0;
            c1 = h1;
            c2 = h2;
        }
        float* cs = conv_state_io + ch_off * 3ULL;
        cs[0 * 3 + 0] = c0.x; cs[0 * 3 + 1] = c1.x; cs[0 * 3 + 2] = c2.x;
        cs[1 * 3 + 0] = c0.y; cs[1 * 3 + 1] = c1.y; cs[1 * 3 + 2] = c2.y;
        cs[2 * 3 + 0] = c0.z; cs[2 * 3 + 1] = c1.z; cs[2 * 3 + 2] = c2.z;
        cs[3 * 3 + 0] = c0.w; cs[3 * 3 + 1] = c1.w; cs[3 * 3 + 2] = c2.w;
    }
}

template <bool Split>
__global__ __launch_bounds__(kPrepThreads, 4)
void gdp_wy_prep_conv_gates_c16_bf16_kernel(
    const uint16_t* __restrict__ qkv_raw,
    float* __restrict__ conv_state_io,
    FusedConvParams fp,
    _Float16* __restrict__ q_p,
    _Float16* __restrict__ k_p,
    PrepValue<Split>* __restrict__ v_p,
    float* __restrict__ g_meta,
    int slice_off, int sm, int M, int H_V, int nc_s, int c_per_blk, bool update_conv_state)
{
    gdp_wy_prep_conv_gates_c16_bf16_body<Split>(
        qkv_raw, conv_state_io, fp, q_p, k_p, v_p, g_meta,
        slice_off, sm, M, H_V, nc_s, c_per_blk, update_conv_state);
}

template <bool Split>
__global__ __launch_bounds__(kBlockThreads, 4)
void gdp_wy_stage1_T_from_prep_c16_kernel(
    const _Float16* __restrict__ q_p,
    const _Float16* __restrict__ k_p,
    const float* __restrict__ g_meta,
    _Float16* __restrict__ t_p,
    int H_V, int nc_s)
{
    const int h     = static_cast<int>(blockIdx.x);
    const int c_idx = static_cast<int>(blockIdx.y);
    if (h >= H_V || c_idx >= nc_s) return;

    const size_t slot = size_t(h) * size_t(nc_s) + size_t(c_idx);
    const _Float16* qp0 = q_p + (slot * kPrepPlanes<Split>) * 2048;
    const _Float16* qp1 = qp0 + 2048;
    const _Float16* kp0 = k_p + (slot * kPrepPlanes<Split>) * 6144;
    const _Float16* kp1 = kp0 + 6144;
    const float*    gm  = g_meta + (slot << 8);
    _Float16*       dst = t_p + slot * size_t(kN * kN);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    // The A and triangular-factor tiles use the selected number of FP16 planes.
    __shared__ alignas(16) float    s_L[3][kC * kC];       // 3,072 B (aliased by s_t21, s_m20)
    __shared__ alignas(16) float    s_qk2[8][6 * kC];      // 3,072 B
    __shared__ alignas(16) float    s_tb[3][kC * kC];      // 3,072 B (aliased by s_x)
    __shared__ alignas(16) _Float16 s_A[3][kPrepPlanes<Split> * kC * kC];
    __shared__ alignas(16) _Float16 s_tf_row[3][kPrepPlanes<Split> * 256];
    __shared__ alignas(16) _Float16 s_tf_col[3][kPrepPlanes<Split> * 256];
    __shared__ alignas(16) float    s_gb[96];              //   384 B: G_log2[0..47], B[48..95]

    const float gb_pre = (tid < 96) ? gm[tid] : 0.0f;

    // Phase 1: WMMA K K^T (w0..5) + Q K^T (w6..7) + Q K^T (0,2) rows 10..15 (all 8 warps).
    {
        const bool is_qk = (warp >= 6);
        const int row_blk = (warp == 0 || is_qk) ? 0 : ((warp <= 2) ? 1 : 2);
        const int col_blk = (warp == 0 || warp == 1 || warp == 3 || warp == 6) ? 0
                          : ((warp == 2 || warp == 4 || warp == 7) ? 1 : 2);
        const int a_row_base = is_qk ? 0 : (row_blk << 4);
        const int b_row_base = col_blk << 4;
        const _Float16* a0 = is_qk ? (qp0 + (l16 << 4)) : (kp0 + ((a_row_base + l16) << 4));
        const _Float16* a1 = is_qk ? (qp1 + (l16 << 4)) : (kp1 + ((a_row_base + l16) << 4));
        const _Float16* b0 = kp0 + ((b_row_base + l16) << 4);
        const _Float16* b1 = kp1 + ((b_row_base + l16) << 4);
        const int a_step = is_qk ? 256 : 768;
        const bool same_ab = !is_qk && (row_blk == col_blk);

        wmma_fv8_t acc = fv8_zero();
#pragma unroll 1
        for (int kk = 0; kk < 8; ++kk) {
            // W31-6: diagonal K K^T blocks have A == B (same row bases, same 768 stride):
            // load the fragment pair once and reuse it for both A and B operands (bit-exact).
            const wmma_hv_t ah = ld_hv_g(a0 + kk * a_step);
            const wmma_hv_t al = Split ? ld_hv_g(a1 + kk * a_step) : wmma_hv_t{};
            wmma_hv_t bh = ah, bl = al;
            if (!same_ab) {
                bh = ld_hv_g(b0 + kk * 768);
                if constexpr (Split) bl = ld_hv_g(b1 + kk * 768);
            }
            if constexpr (Split) acc = wmma_split3_bf<0, 0, 1, 0, 1>(ah, al, bh, bl, acc);
            else acc = wmma_f16_bf<0, 0, 0>(ah, bh, acc);
        }

        {
            const wmma_hv_t q = ld_hv_g(qp0 + warp * 256 + (l16 << 4));
            const wmma_hv_t k = ld_hv_g(kp0 + warp * 768 + ((32 + l16) << 4));
            const wmma_fv8_t p2 = Split ? wmma_split3_bf<0, 0, 1, 0, 1>(
                q,
                ld_hv_g(qp1 + warp * 256 + (l16 << 4)),
                k,
                ld_hv_g(kp1 + warp * 768 + ((32 + l16) << 4)),
                fv8_zero()) : wmma_f16_bf<0, 0, 0>(q, k, fv8_zero());
#pragma unroll
            for (int k = 5; k < 8; ++k) {
                s_qk2[warp][(2 * k + hi - 10) * kC + l16] = p2[k];
            }
        }
        // Stage G/B into LDS after WMMA loop finishes (gb_pre load latency completely hidden!).
        if (tid < 96) s_gb[tid] = gb_pre;
        wg_lds_barrier();   // 1: s_gb ready (and s_qk2 ready!)
        const float* s_G = s_gb;
        const float* s_B = s_gb + 48;

        if (!is_qk) {
            if (row_blk == col_blk) {
                float* Lptr = s_L[row_blk];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int rl = (k << 1) + hi;
                    float v = 0.0f;
                    if (rl == l16) {
                        v = 1.0f;
                    } else if (rl > l16) {
                        const int gi = a_row_base + rl;
                        const int gj = b_row_base + l16;
                        v = acc[k] * s_B[gi] * gdp_exp2f(fminf(s_G[gi] - s_G[gj], 0.0f));
                    }
                    Lptr[(rl << 4) + l16] = v;
                }
            } else {
                const int a_idx = (warp == 1) ? 0 : ((warp == 3) ? 1 : 2);
                _Float16* Aptr = s_A[a_idx];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int rl = (k << 1) + hi;
                    const int gi = a_row_base + rl;
                    const int gj = b_row_base + l16;
                    const float v = acc[k] * s_B[gi] * gdp_exp2f(fminf(s_G[gi] - s_G[gj], 0.0f));
                    const int e = (rl << 4) + l16;
                    Aptr[e] = _Float16(v);
                    if constexpr (Split) Aptr[kC * kC + e] = _Float16(v - float(Aptr[e]));
                }
            }
        } else {
            const int cb = (warp == 6) ? 1 : 2;
            _Float16* gdst = dst + hi * kN + (cb << 4) + l16;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int t = (k << 1) + hi;
                const int g_end_t = 3 * t + 2;
                const int j = b_row_base + l16;
                const float v = (j <= g_end_t)
                    ? (acc[k] * gdp_exp2f(fminf(s_G[g_end_t] - s_G[j], 0.0f)))
                    : 0.0f;
                gdst[(k << 1) * kN] = _Float16(v);
            }
        }
    }
    wg_lds_barrier();   // 2: s_L, s_A, s_qk2 ready

    // Phase 2: exact FP32 forward sub for diagonal 16x16 blocks + GP2 reduction.
    if (warp < 3) {
        const float* Lb = s_L[warp];
        float* Tb = s_tb[warp];
        _Float16* trow = s_tf_row[warp];
        _Float16* tcol = s_tf_col[warp];
        _Float16* gdst = dst + ((warp << 4) * kN) + (warp << 4);
        if (lane < kC) {
            const int c = lane;
            for (int r = 0; r < kC; ++r) {
                float val = 0.0f;
                if (r == c) {
                    val = 1.0f;
                } else if (r > c) {
                    float acc = Lb[(r << 4) + c];
#pragma unroll 1
                    for (int k = c + 1; k < r; ++k) {
                        acc = fmaf(Lb[(r << 4) + k], Tb[(k << 4) + c], acc);
                    }
                    val = -acc;
                }
                Tb[(r << 4) + c] = val;
                gdst[r * kN + c] = _Float16(val);
                const _Float16 vh = _Float16(val);
                trow[(r << 4) + c] = vh;
                tcol[(c << 4) + r] = vh;
                if constexpr (Split) {
                    const _Float16 vl = _Float16(val - float(vh));
                    trow[256 + (r << 4) + c] = vl;
                    tcol[256 + (c << 4) + r] = vl;
                }
            }
        }
    } else if (warp == 6) {
        _Float16* gdst = dst + 16 * kN + 32;
        if (lane < kC) {
            for (int t = 0; t < 10; ++t) gdst[t * kN + lane] = _Float16(0.0f);
            const int j = 32 + lane;
            for (int t = 10; t < kC; ++t) {
                const int g_end_t = 3 * t + 2;
                float v = 0.0f;
                if (j <= g_end_t) {
                    float sum = 0.0f;
                    const int off = (t - 10) * kC + lane;
#pragma unroll
                    for (int w = 0; w < 8; ++w) sum += s_qk2[w][off];
                    v = sum * gdp_exp2f(fminf(s_gb[g_end_t] - s_gb[j], 0.0f));
                }
                gdst[t * kN + lane] = _Float16(v);
            }
        }
    }
    wg_lds_barrier();   // 3: T0, T1, T2 ready; s_L, s_qk2, s_tb dead

    _Float16* s_x   = reinterpret_cast<_Float16*>(s_tb);   // Three packed tiles.
    _Float16* s_t21 = reinterpret_cast<_Float16*>(s_L);    // One packed tile.
    float*    s_m20 = s_L[0] + 256;                        // [256]    1,024 B

    // Phase 3: X10 = A10*T0 (w0), X21 = A21*T1 (w1), X20 = A20*T0 (w2).
    if (warp < 3) {
        const int a_idx = (warp == 0) ? 0 : ((warp == 1) ? 2 : 1);
        const int t_idx = (warp == 1) ? 1 : 0;
        const _Float16* ap = s_A[a_idx] + (l16 << 4);
        const _Float16* tp = s_tf_col[t_idx] + (l16 << 4);
        const wmma_fv8_t x = Split
            ? wmma_split3_bf<0, 0, 1, 0, 1>(ld_hv(ap), ld_hv(ap + 256), ld_hv(tp), ld_hv(tp + 256), fv8_zero())
            : wmma_f16_bf<0, 0, 0>(ld_hv(ap), ld_hv(tp), fv8_zero());
        st_tile_t<Split>(s_x + warp * (256 * kPrepPlanes<Split>), x, l16, hi);
    }
    wg_lds_barrier();   // 3

    // Phase 4: T10, T21, M20.
    if (warp < 3) {
        const int t_idx = (warp == 0) ? 1 : 2;
        const _Float16* tp = s_tf_row[t_idx] + (l16 << 4);
        const _Float16* xp = s_x + warp * (256 * kPrepPlanes<Split>) + (l16 << 4);
        const wmma_fv8_t p = Split
            ? wmma_split3_bf<0, 0, 1, 0, 1>(ld_hv(tp), ld_hv(tp + 256), ld_hv(xp), ld_hv(xp + 256), fv8_zero())
            : wmma_f16_bf<0, 0, 0>(ld_hv(tp), ld_hv(xp), fv8_zero());
        if (warp == 0) {
            st_tile_f16_global(dst, 1, 0, p, l16, hi, /*neg=*/true);
        } else if (warp == 1) {
            wmma_fv8_t np;
#pragma unroll
            for (int k = 0; k < 8; ++k) np[k] = -p[k];
            st_tile_f16_global(dst, 2, 1, np, l16, hi, /*neg=*/false);
            st_tile_row<Split>(s_t21, np, l16, hi);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) s_m20[((k << 1) + hi) * kC + l16] = -p[k];
        }
    }
    wg_lds_barrier();   // 4

    // Phase 5: T20 = M20 - T21*X10.
    if (warp == 0) {
        const _Float16* x0 = s_x + (l16 << 4);
        const _Float16* t21p = s_t21 + (l16 << 4);
        const wmma_fv8_t prod = Split
            ? wmma_split3_bf<0, 0, 1, 0, 1>(ld_hv(t21p), ld_hv(t21p + 256), ld_hv(x0), ld_hv(x0 + 256), fv8_zero())
            : wmma_f16_bf<0, 0, 0>(ld_hv(t21p), ld_hv(x0), fv8_zero());
        wmma_fv8_t t20;
#pragma unroll
        for (int k = 0; k < 8; ++k) t20[k] = s_m20[((k << 1) + hi) * kC + l16] - prod[k];
        st_tile_f16_global(dst, 2, 0, t20, l16, hi, /*neg=*/false);
    }
}

template <bool Split>
__global__ __launch_bounds__(kBlockThreads, 2)
void gdp_wy_stage23_from_prep_c16_kernel(
    const _Float16* __restrict__ q_p,
    const _Float16* __restrict__ k_p,
    const PrepValue<Split>* __restrict__ v_p,
    const _Float16* __restrict__ t_p,
    const float* __restrict__ g_meta,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int slice_off, int sm, int H_V, int nc_s)
{
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int s = static_cast<int>(blockIdx.x) & 3;
    if (h >= H_V) return;
    const int dv0 = s * kDVRows;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    constexpr int kTile = 256 * kPrepPlanes<Split>;
    constexpr int kKtStride = 3 * kPrepPlanes<Split> * kKtTileWords;
    using VPack = std::conditional_t<Split, float4, uint2>;
    __shared__ alignas(16) float    s_red[4 * 8 * 256];   // 32,768 B (1-barrier flat sum; then s_kt)
    __shared__ alignas(16) _Float16 s_e[3 * kTile];
    __shared__ alignas(16) _Float16 s_d[3 * kTile];
    __shared__ alignas(16) _Float16 s_t[kN * kN];         //  4,608 B
    __shared__ alignas(16) PrepValue<Split> s_v[kN][kDVRows];     // reused for decayed Delta
    __shared__ alignas(16) float    s_gm[kGMetaFloats];   //  1,024 B: bg[96..143], c_dec[144..191], egp[192..207], ge[208]
    static_assert(3 * kTile * int(sizeof(_Float16)) == int(sizeof(s_v)));
    _Float16* s_d_dec = reinterpret_cast<_Float16*>(s_v);   // s_v is dead after barrier 3.
    static_assert(8 * kKtStride * int(sizeof(uint32_t)) <= int(sizeof(s_red)), "s_kt must fit in dead s_red");
    // W31-6: dead s_red holds conflict-free K^T (pad18/uint2 layout).
    uint32_t* s_kt_w = reinterpret_cast<uint32_t*>(s_red);

    const size_t st_off = (size_t(h) * kDV + size_t(dv0) + size_t(l16)) * kDK + size_t(16 * warp + hi);
    wmma_fv8_t S0T;  // FP32 across all chunks; only the WMMA input fragment is rounded.
    {
        const float* st_in = state_f32 + st_off;
#pragma unroll
        for (int k = 0; k < 8; ++k) S0T[k] = st_in[2 * k];
    }

#pragma unroll 1
    for (int c_idx = 0; c_idx < nc_s; ++c_idx) {
        const size_t slot = size_t(h) * size_t(nc_s) + size_t(c_idx);
        const int    L    = imin(kC, sm - c_idx * kC);
        const _Float16* qp0  = q_p  + (slot * kPrepPlanes<Split>) * 2048 + warp * 256 + (l16 << 4);
        const _Float16* qp1  = qp0  + 2048;
        const _Float16* kp0  = k_p  + (slot * kPrepPlanes<Split>) * 6144 + warp * 768 + (l16 << 4);
        const _Float16* kp1  = kp0  + 6144;
        const float*    gm   = g_meta + (slot << 8);
        const uint4*    tp_g = reinterpret_cast<const uint4*>(t_p + slot * size_t(kN * kN));

        // Issue ALL L2 global loads into registers in parallel BEFORE any LDS store or vmcnt wait!
        const uint4  t0_r = tp_g[tid];
        const uint4  t1_r = (tid < 32) ? tp_g[256 + tid] : make_uint4(0u, 0u, 0u, 0u);
        const VPack v_r  = (tid < kN * 4)
            ? *reinterpret_cast<const VPack*>(v_p + slot * 3072 + size_t(tid >> 2) * kDV + size_t(dv0) + size_t((tid & 3) << 2))
            : VPack{};
        const float  gm_r = (tid >= 96 && tid < 209) ? gm[tid] : 0.0f;

        const wmma_hv_t kh0 = ld_hv_g(kp0),       kl0 = Split ? ld_hv_g(kp1) : wmma_hv_t{};
        const wmma_hv_t kh1 = ld_hv_g(kp0 + 256), kl1 = Split ? ld_hv_g(kp1 + 256) : wmma_hv_t{};
        const wmma_hv_t kh2 = ld_hv_g(kp0 + 512), kl2 = Split ? ld_hv_g(kp1 + 512) : wmma_hv_t{};
        const wmma_hv_t qh  = ld_hv_g(qp0),       ql  = Split ? ld_hv_g(qp1) : wmma_hv_t{};

        // Hide all L2 load latency behind S0T fragment packing + LDS stores!
        wmma_hv_t s_hi, s_lo;
        pack_s0t_to_b<Split>(S0T, hi, s_hi, s_lo);
        comp_fence();

        // Store T_p, V_p, G_meta to LDS (all issued up front, zero serialized waits).
        reinterpret_cast<uint4*>(s_t)[tid] = t0_r;
        if (tid < 32) reinterpret_cast<uint4*>(s_t)[256 + tid] = t1_r;
        if (tid < kN * 4) *reinterpret_cast<VPack*>(&s_v[tid >> 2][(tid & 3) << 2]) = v_r;
        if (tid >= 96 && tid < 209) s_gm[tid] = gm_r;
        comp_fence();

        // (B) X0..X2 = diag(bg) K S0^T, X3 = Q S0^T -> flat 0-conflict s_red.
        // W31-6: interleaved across 4 independent C/D slots (no false accumulator
        // dependency chain; split3 order hi*hi + hi*lo + lo*hi preserved bit-exactly).
        wmma_fv8_t x0 = fv8_zero(), x1 = fv8_zero(), x2 = fv8_zero(), x3 = fv8_zero();
        x0 = wmma_f16_bf<0, 0, 0>(kh0, s_hi, x0);
        x1 = wmma_f16_bf<1, 2, 0>(kh1, s_hi, x1);
        x2 = wmma_f16_bf<2, 4, 0>(kh2, s_hi, x2);
        x3 = wmma_f16_bf<3, 6, 0>(qh,  s_hi, x3);
        if constexpr (Split) {
            x0 = wmma_f16_bf<0, 0, 1>(kh0, s_lo, x0);
            x1 = wmma_f16_bf<1, 2, 1>(kh1, s_lo, x1);
            x2 = wmma_f16_bf<2, 4, 1>(kh2, s_lo, x2);
            x3 = wmma_f16_bf<3, 6, 1>(qh,  s_lo, x3);
            x0 = wmma_f16_bf<0, 1, 0>(kl0, s_hi, x0);
            x1 = wmma_f16_bf<1, 3, 0>(kl1, s_hi, x1);
            x2 = wmma_f16_bf<2, 5, 0>(kl2, s_hi, x2);
            x3 = wmma_f16_bf<3, 7, 0>(ql,  s_hi, x3);
        }
        wg_lds_barrier();   // 1: s_t ready (and prior s_red consumers finished on c_idx>0)
        {
            const float* bg = s_gm + 96;
            const int red_w = (warp << 8);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = (k << 1) + hi;
                const int idx = (r << 4) + l16;
                s_red[0 * 2048 + red_w + idx] = x0[k] * bg[0  + r];
                s_red[1 * 2048 + red_w + idx] = x1[k] * bg[16 + r];
                s_red[2 * 2048 + red_w + idx] = x2[k] * bg[32 + r];
                s_red[3 * 2048 + red_w + idx] = x3[k];
            }
        }
        wg_lds_barrier();   // 2: s_red ready

        // (C)+(D) 1-barrier flat sum across 8 warps (0 bank conflicts) + E = V_p - Y -> s_e.
        wmma_fv8_t q_s0t = fv8_zero();
        if (warp < 4) {
            const float* rp = s_red + (warp * 2048);
            wmma_fv8_t sum = fv8_zero();
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float* rw = rp + (w << 8);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sum[k] += rw[(((k << 1) + hi) << 4) + l16];
                }
            }
            if (warp < 3) {
                wmma_fv8_t e;
#pragma unroll
                for (int k = 0; k < 8; ++k) e[k] = s_v[16 * warp + (k << 1) + hi][l16] - sum[k];
                st_tile_t<Split>(s_e + warp * kTile, e, l16, hi);
            } else {
                q_s0t = sum;
            }
        }
        wg_lds_barrier();   // 3: s_e ready, s_red dead (safe to alias K^T)

        // W31-6: conflict-free K^T staging into dead s_red (no Kt_p scratch).
        // Source row lane j=l16 stores its 8 packed dk-pair words directly:
        //   s_kt_w[warp][tile=jt*planes+part][dk_pair=0..7][j=l16] (pad stride 18 words)
        // F2 then reads 8 aligned uint2 rows per tile and packs halves via v_perm.
        // s_d_dec aliases s_v. K^T uses the dead reduction buffer.
        // W53A: kh0/kh1/kh2 (and kl0..kl2 under Split) were already loaded from the very
        // same addresses at the top of this iteration for step (B). k_p is read-only for
        // the whole kernel, so re-issuing ld_hv_g(kp0 + jt * 256) here fetched bytes that
        // are guaranteed identical: keeping the three fragments live across barriers 1-3
        // (24 VGPRs) is 0-ULP bit-exact and removes 3 redundant global/L2 vector loads per
        // (d_v CTA, head, chunk, layer) = 4 x 24 x 8,640 x 32 x 12,288 B = 326.1 GB of
        // wasted L2/MALL traffic plus its vmcnt stalls on the critical recurrence loop.
        if (hi == 0) {
            uint32_t* sw = s_kt_w + size_t(warp) * kKtStride + l16;
            const auto store_kt = [&](int jt, const wmma_hv_t& kh, const wmma_hv_t& kl) {
                const wmma_u32x8_t wh = __builtin_bit_cast(wmma_u32x8_t, kh);
                uint32_t* dh = sw + (jt * kPrepPlanes<Split>) * kKtTileWords;
#pragma unroll
                for (int pd = 0; pd < 8; ++pd) {
                    dh[pd * kKtPadWords] = wh[pd];
                }
                if constexpr (Split) {
                    const auto wl = __builtin_bit_cast(wmma_u32x8_t, kl);
#pragma unroll
                    for (int pd = 0; pd < 8; ++pd) dh[kKtTileWords + pd * kKtPadWords] = wl[pd];
                } else {
                    (void)kl;
                }
            };
            store_kt(0, kh0, kl0);
            store_kt(1, kh1, kl1);
            store_kt(2, kh2, kl2);
        }

        // (E) Delta = T_f16 * E -> s_d; Delta_dec = diag(c_dec) * Delta -> s_d_dec (exact FP32 scale).
        if (warp < 3) {
            wmma_fv8_t delta = fv8_zero();
#pragma unroll 1
            for (int jt = 0; jt <= warp; ++jt) {
                const int off = (16 * warp + l16) * kN + 16 * jt;
                const _Float16* ep = s_e + jt * kTile + (l16 << 4);
                if constexpr (Split) {
                    delta = wmma_f16_split2_bf<1, 0, 0, 1>(ld_hv(s_t + off), ld_hv(ep), ld_hv(ep + 256), delta);
                } else {
                    delta = wmma_f16_bf<1, 0, 0>(ld_hv(s_t + off), ld_hv(ep), delta);
                }
            }
            st_tile_t<Split>(s_d + warp * kTile, delta, l16, hi);
            const float* cdec = s_gm + 144 + (warp << 4);
            wmma_fv8_t delta_dec;
#pragma unroll
            for (int k = 0; k < 8; ++k) delta_dec[k] = delta[k] * cdec[(k << 1) + hi];
            st_tile_t<Split>(s_d_dec + warp * kTile, delta_dec, l16, hi);
        }
        wg_lds_barrier();   // 4: s_d and s_d_dec ready

        // (F1) Warp 3: O = egp * (Q S0^T) + GP_f16 * Delta.
        if (warp == 3) {
            wmma_fv8_t o = fv8_zero();
#pragma unroll 1
            for (int jt = 0; jt < 3; ++jt) {
                const int off = (((jt == 2) ? 16 : 0) + l16) * kN + ((jt == 0) ? 16 : 32);
                const _Float16* dp = s_d + jt * kTile + (l16 << 4);
                if constexpr (Split) {
                    o = wmma_f16_split2_bf<1, 0, 0, 1>(ld_hv(s_t + off), ld_hv(dp), ld_hv(dp + 256), o);
                } else {
                    o = wmma_f16_bf<1, 0, 0>(ld_hv(s_t + off), ld_hv(dp), o);
                }
            }
            const float* egp_p = s_gm + 192;
            float* out = out_f32 + (size_t(slice_off + c_idx * kC) * size_t(H_V) + size_t(h)) * kDV + size_t(dv0 + l16);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int t = (k << 1) + hi;
                if (t < L) out[size_t(t) * size_t(H_V) * kDV] = egp_p[t] * q_s0t[k] + o[k];
            }
        }

        // (F2) All 8 warps: S0^T <- ge * S0^T + K_p^T * Delta_dec (0 bank conflicts, 0 scalar split!).
        {
            const float ge = s_gm[208];
#pragma unroll
            for (int k = 0; k < 8; ++k) S0T[k] *= ge;
            const _Float16* d0 = s_d_dec + (l16 << 4);
            const _Float16* d1 = s_d_dec + kTile + (l16 << 4);
            const _Float16* d2 = s_d_dec + 2 * kTile + (l16 << 4);
            const uint32_t* kt_base = s_kt_w + size_t(warp) * kKtStride;
            if constexpr (Split) {
                S0T = wmma_split3_bf<0, 0, 1, 0, 1>(ld_hv_kt(kt_base, 0, l16), ld_hv_kt(kt_base, 1, l16),
                                                    ld_hv(d0), ld_hv(d0 + 256), S0T);
                S0T = wmma_split3_bf<0, 0, 1, 0, 1>(ld_hv_kt(kt_base, 2, l16), ld_hv_kt(kt_base, 3, l16),
                                                    ld_hv(d1), ld_hv(d1 + 256), S0T);
                S0T = wmma_split3_bf<0, 0, 1, 0, 1>(ld_hv_kt(kt_base, 4, l16), ld_hv_kt(kt_base, 5, l16),
                                                    ld_hv(d2), ld_hv(d2 + 256), S0T);
            } else {
                S0T = wmma_f16_bf<0, 0, 0>(ld_hv_kt(kt_base, 0, l16), ld_hv(d0), S0T);
                S0T = wmma_f16_bf<0, 0, 0>(ld_hv_kt(kt_base, 1, l16), ld_hv(d1), S0T);
                S0T = wmma_f16_bf<0, 0, 0>(ld_hv_kt(kt_base, 2, l16), ld_hv(d2), S0T);
            }
        }
        if (c_idx + 1 < nc_s) wg_lds_barrier();   // 5 (wait for s_d_dec/s_t readers before next chunk)
    }

    float* st_out = state_f32 + st_off;
#pragma unroll
    for (int k = 0; k < 8; ++k) st_out[2 * k] = S0T[k];
}

// Fast 1-Wave32-per-(m, h) float2 Mamba-2 z-gate + RMSNorm (0 LDS, 0 barriers, 8 warps/CTA).
__global__ __launch_bounds__(256)
void gdp_wy_mamba2_gate_and_norm_dv64_v2_kernel(
    float* __restrict__ out,
    const float* __restrict__ z_gate,
    const float* __restrict__ o_norm_w,
    int total_pairs, int V_HEADS, float eps)
{
    const int warp_gid = (static_cast<int>(blockIdx.x) << 3) + (static_cast<int>(threadIdx.x) >> 5);
    if (warp_gid >= total_pairs) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int h    = warp_gid % V_HEADS;
    const size_t base = size_t(warp_gid) * kDV + size_t(lane << 1);
    const float2 ov = *reinterpret_cast<const float2*>(out + base);
    const float2 zv = *reinterpret_cast<const float2*>(z_gate + base);
    const float v0 = ov.x * silu_safe_dev(zv.x);
    const float v1 = ov.y * silu_safe_dev(zv.y);
    const float sq = warp_sum(fmaf(v0, v0, v1 * v1));
    const float inv = rsqrtf(sq * (1.0f / float(kDV)) + eps);
    float2 wv = make_float2(1.0f, 1.0f);
    if (o_norm_w != nullptr) {
        wv = *reinterpret_cast<const float2*>(o_norm_w + size_t(h) * kDV + size_t(lane << 1));
    }
    *reinterpret_cast<float2*>(out + base) = make_float2(v0 * inv * wv.x, v1 * inv * wv.y);
}

// ============================================================================
// W54B L7b: fused Mamba-2 z-gate + per-head RMSNorm + gdp_wo WHT-128 -> INT8
// ============================================================================
// Replaces the (gdp_wy_mamba2_gate_and_norm_dv64_v2 -> FP32 out -> gdp_wo FP16
// x_rot write -> gdp_wo IU8 re-read) chain with a single pass.  With DV = 64 two
// adjacent V heads are exactly one 128-column WHT block, so the WHT stays
// in-register on one Wave32 and the FP16 x_rot staging buffer disappears.
//
// Bit-exactness vs gdp_wy_mamba2_gate_and_norm_dv64_v2_kernel:
//   * v2 gives Wave32 lane i the float2 at dv = {2i, 2i+1} and reduces with
//     warp_sum(), i.e. an XOR butterfly with DESCENDING strides 16,8,4,2,1.
//   * here lane L of a 16-lane half-warp owns dv = {4L .. 4L+3}, i.e. exactly
//     v2's lanes 2L and 2L+1.  v2's strides 16..2 only flip index bits 4..1,
//     which map to L's bits 3..0 and never mix an even v2 lane with an odd one,
//     so the two sub-chains A (v2 lane 2L) and B (v2 lane 2L+1) can be reduced
//     independently over L-strides 8,4,2,1 and summed last -- which is precisely
//     v2's final stride-1 step.  Same tree, same FP32 rounding, 0 ULP.
//   * the gated/normalized FP32 row is still written back to `out`, so the
//     LoRA / audit / FP32-GEMM fallback consumers stay bit-identical too.
// The INT8 triple follows the MR-WHT-I8 contract of
// nemochonk_opus_k3_fused_norm_wht.cuh (FP16-rounded absmax -> s_x = amax/127,
// q = clamp(rint(v * 127/amax), -127, 127), row_sum_xq = sum q).

constexpr float kWoWht128Rscale = 0.08838834764831845f;  // 2^(-7/2) = 1/sqrt(128)
constexpr int   kWoMaxRowCols   = 2048;                   // LDS cap (4 KiB of FP16)
constexpr int   kWoCtaWarps     = 8;

// Exact warp-level WHT-128 butterfly (32 lanes x 4 floats), element index
// (lane << 2) | slot -- identical to exl3_sm86/mcg_codebook.cuh wht128_warp_f32
// and to the engine's gdp_4out_wht128_rotate_4_f32_to_f16_kernel.
__device__ __forceinline__ void wo_wht128_warp_f32(
    float& v0, float& v1, float& v2, float& v3, int lane)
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
        const uint64_t p01 = static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32);
        const uint64_t p23 = static_cast<uint64_t>(i2) | (static_cast<uint64_t>(i3) << 32);
        const uint64_t q01 = __shfl_xor(p01, stride, 32);
        const uint64_t q23 = __shfl_xor(p23, stride, 32);
        const float q0 = __uint_as_float(static_cast<uint32_t>(q01 & 0xFFFFFFFFull));
        const float q1 = __uint_as_float(static_cast<uint32_t>(q01 >> 32));
        const float q2 = __uint_as_float(static_cast<uint32_t>(q23 & 0xFFFFFFFFull));
        const float q3 = __uint_as_float(static_cast<uint32_t>(q23 >> 32));
        const uint32_t sgn = (lane & stride) ? 0x80000000u : 0u;
        h0 = __uint_as_float(i0 ^ sgn) + q0;
        h1 = __uint_as_float(i1 ^ sgn) + q1;
        h2 = __uint_as_float(i2 ^ sgn) + q2;
        h3 = __uint_as_float(i3 ^ sgn) + q3;
    }
    v0 = h0 * kWoWht128Rscale;
    v1 = h1 * kWoWht128Rscale;
    v2 = h2 * kWoWht128Rscale;
    v3 = h3 * kWoWht128Rscale;
}

__device__ __forceinline__ float wo_f16_round(float v) {
    return static_cast<float>(static_cast<_Float16>(v));
}

// One CTA (8 Wave32) per token row; each warp strides over the row's 128-column
// WHT blocks.  LDS holds only the FP16-rounded rotated row (<= 4 KiB).
__global__ __launch_bounds__(256)
void gdp_wy_gate_norm_wht128_wo_i8_kernel(
    float* __restrict__ out,
    const float* __restrict__ z_gate,
    const float* __restrict__ o_norm_w,
    const _Float16* __restrict__ suh,
    int8_t* __restrict__ x_q_i8,
    float* __restrict__ s_x,
    int32_t* __restrict__ row_sum_xq,
    int V_HEADS,
    float eps)
{
    static_assert(kDV == 64, "W54B L7b pairs two DV=64 heads into one WHT-128 block");
    __shared__ uint16_t s_rot[kWoMaxRowCols];
    __shared__ float    s_amax[kWoCtaWarps];
    __shared__ int32_t  s_sum[kWoCtaWarps];

    const int tid       = static_cast<int>(threadIdx.x);
    const int lane      = tid & 31;
    const int warp      = tid >> 5;
    const int m         = static_cast<int>(blockIdx.x);
    const int row_cols  = V_HEADS * kDV;
    const int n_blocks  = row_cols >> 7;
    const size_t row_base = static_cast<size_t>(m) * static_cast<size_t>(row_cols);

    float amax_l = 0.0f;
    for (int b = warp; b < n_blocks; b += kWoCtaWarps) {
        const int col = (b << 7) + (lane << 2);
        const int h   = col >> 6;          // DV = 64 -> two heads per block
        const int dv  = col & 63;
        const size_t base = row_base + static_cast<size_t>(col);

        const float4 ov = *reinterpret_cast<const float4*>(out + base);
        const float4 zv = *reinterpret_cast<const float4*>(z_gate + base);
        const float a0 = ov.x * silu_safe_dev(zv.x);
        const float a1 = ov.y * silu_safe_dev(zv.y);
        const float a2 = ov.z * silu_safe_dev(zv.z);
        const float a3 = ov.w * silu_safe_dev(zv.w);

        // v2's warp_sum tree, split into its even/odd v2-lane sub-chains.
        float A = fmaf(a0, a0, a1 * a1);
        float B = fmaf(a2, a2, a3 * a3);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            A += __shfl_xor(A, off, 32);
            B += __shfl_xor(B, off, 32);
        }
        const float inv = rsqrtf((A + B) * (1.0f / float(kDV)) + eps);

        float4 wv = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if (o_norm_w != nullptr) {
            wv = *reinterpret_cast<const float4*>(o_norm_w + static_cast<size_t>(h) * kDV + dv);
        }
        const float n0 = a0 * inv * wv.x;
        const float n1 = a1 * inv * wv.y;
        const float n2 = a2 * inv * wv.z;
        const float n3 = a3 * inv * wv.w;
        *reinterpret_cast<float4*>(out + base) = make_float4(n0, n1, n2, n3);

        float r0 = n0 * static_cast<float>(suh[col]);
        float r1 = n1 * static_cast<float>(suh[col + 1]);
        float r2 = n2 * static_cast<float>(suh[col + 2]);
        float r3 = n3 * static_cast<float>(suh[col + 3]);
        wo_wht128_warp_f32(r0, r1, r2, r3, lane);

        const _Float16 q0 = static_cast<_Float16>(r0);
        const _Float16 q1 = static_cast<_Float16>(r1);
        const _Float16 q2 = static_cast<_Float16>(r2);
        const _Float16 q3 = static_cast<_Float16>(r3);
        s_rot[col]     = __builtin_bit_cast(uint16_t, q0);
        s_rot[col + 1] = __builtin_bit_cast(uint16_t, q1);
        s_rot[col + 2] = __builtin_bit_cast(uint16_t, q2);
        s_rot[col + 3] = __builtin_bit_cast(uint16_t, q3);
        amax_l = fmaxf(amax_l, fabsf(static_cast<float>(q0)));
        amax_l = fmaxf(amax_l, fabsf(static_cast<float>(q1)));
        amax_l = fmaxf(amax_l, fabsf(static_cast<float>(q2)));
        amax_l = fmaxf(amax_l, fabsf(static_cast<float>(q3)));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax_l = fmaxf(amax_l, __shfl_xor(amax_l, off, 32));
    if (lane == 0) s_amax[warp] = amax_l;
    __syncthreads();
    float row_amax = s_amax[0];
#pragma unroll
    for (int w = 1; w < kWoCtaWarps; ++w) row_amax = fmaxf(row_amax, s_amax[w]);

    const float inv_s = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    int32_t part = 0;
    for (int c = tid; c < row_cols; c += kWoCtaWarps * 32) {
        const float v = static_cast<float>(__builtin_bit_cast(_Float16, s_rot[c]));
        int q = static_cast<int>(rintf(v * inv_s));
        q = (q > 127) ? 127 : ((q < -127) ? -127 : q);
        x_q_i8[row_base + static_cast<size_t>(c)] = static_cast<int8_t>(q);
        part += q;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) part += __shfl_xor(part, off, 32);
    if (lane == 0) s_sum[warp] = part;
    __syncthreads();
    if (tid == 0) {
        int32_t total = 0;
#pragma unroll
        for (int w = 0; w < kWoCtaWarps; ++w) total += s_sum[w];
        s_x[m] = row_amax * (1.0f / 127.0f);
        row_sum_xq[m] = total;
    }
}

// ============================================================================
// Runtime config & scratch partitioning
// ============================================================================

// Super-group response. Rows 0..127 propagate the identity with V=0 (R, Phi);
// rows 128..191 propagate zero with real V (B, O_local). For group 0 we fold
// the incoming state directly into B, and its R is never needed. In particular
// Phi = R_before * (exp(G_t) Q_t - W^T GP_t), including R_before on BOTH terms.
// Reuse the packed Stage-1 T|GP, but do all state/map products in FP32.
template <bool Fused, typename QkvT>
__global__ __launch_bounds__(256)
void gdp_wy_affine_group_kernel(
    const QkvT* qkv, const float* g, const float* beta, const _Float16* packed,
    const float* state, float* out, float* maps, float* phi,
    int M, int H_QK, int H_V, int first_head, int first_chunk, int chunks,
    typename ConvParamsSel<Fused>::type fp)
{
    const int p = blockIdx.z, h = first_head + blockIdx.y;
    const int tile = blockIdx.x * kC;
    const bool basis = tile < kDK;
    if (p == 0 && basis) return;
    const int tid = threadIdx.x, row = tid >> 4, col = tid & 15;
    const int lane = tid & 31, wave = tid >> 5;
    const int hq = (h * H_QK) / H_V;
    const size_t kbase = size_t(H_QK) * kDK;
    const size_t vbase = kbase * (1 + kRV);
    const size_t width = vbase + size_t(H_V) * kRV * kDV;
    const size_t slot = size_t(p) * gridDim.y + blockIdx.y;
    const int begin = p * kAffineChunks;
    const int end = imin(begin + kAffineChunks, chunks);

    __shared__ float x[kN + kC][kDK + 1];  // normalized K followed by Q
    __shared__ float s[kDK][kC];           // transposed row tile
    __shared__ float e[kN][kC], delta[kN][kC];
    __shared__ float decay[kC], bg[kN], kd[kN];
    __shared__ _Float16 tg[kN * kN];

    for (int d = row; d < kDK; d += kC) {
        s[d][col] = basis ? float(tile + col == d) : p == 0
            ? state[(size_t(h) * kDV + tile - kDK + col) * kDK + d] : 0.0f;
    }
    for (int c = begin; c < end; ++c) {
        const int chunk = first_chunk + c, m0 = chunk * kC;
        const int L = imin(kC, M - m0);
        const auto* t = packed + (size_t(chunk) * H_V + h) * kTSlotFloats;
        for (int i = tid; i < kN * kN; i += 256) tg[i] = t[i];
        const int mt = m0 + imin(col, L - 1);
        const float gv = Fused ? compute_g_fused(fp, mt, h, H_V) : g[size_t(mt) * H_V + h];
        const int jv = tid >> 2;
        float gj, gt;
        const float ge = scan_g(col < L ? gv * kLog2E : 0.0f, jv / kRV, col, gj, gt);
        if (tid < kC) decay[col] = gdp_exp2f(fminf(gt, 0.0f));
        if (jv < kN) {
            const int m = m0 + imin(jv / kRV, L - 1), u = jv % kRV;
            const float b = jv >= L * kRV ? 0.0f : Fused ? compute_beta_fused(fp, m, h, u, H_V)
                : beta[(size_t(m) * H_V + h) * kRV + u];
            const int v = (tid & 3) * 4;
            if (v == 0) {
                bg[jv] = b * gdp_exp2f(fminf(gj, 0.0f));
                kd[jv] = gdp_exp2f(fminf(ge - gj, 0.0f));
            }
            float4 a{};
            if (!basis) {
                const size_t off = vbase + (size_t(h) * kRV + u) * kDV + (tile - kDK) + v;
                if constexpr (Fused) a = ld_conv_silu_f4(qkv, fp, m, width, off);
                else a = qkv_ld4_reg(qkv + size_t(m) * width + off);
            }
            e[jv][v] = b * a.x; e[jv][v+1] = b * a.y;
            e[jv][v+2] = b * a.z; e[jv][v+3] = b * a.w;
        }
#pragma unroll 1
        for (int j = wave; j < kN + kC; j += 8) {
            const bool key = j < kN;
            const int token = key ? j / kRV : j - kN;
            const size_t off = (key ? kbase + (size_t(hq) * kRV + j % kRV) * kDK
                                    : size_t(hq) * kDK) + 4 * lane;
            float4 a{};
            if (token < L) {
                if constexpr (Fused) a = ld_conv_silu_f4(qkv, fp, m0 + token, width, off);
                else a = qkv_ld4_reg(qkv + size_t(m0 + token) * width + off);
            }
            const float sq = warp_sum(fmaf(a.x,a.x,fmaf(a.y,a.y,fmaf(a.z,a.z,a.w*a.w))));
            const float scale = rsqrtf(sq + kNormEps) * (key ? 1.0f : kInvSqrtDk);
            x[j][4*lane] = a.x * scale; x[j][4*lane+1] = a.y * scale;
            x[j][4*lane+2] = a.z * scale; x[j][4*lane+3] = a.w * scale;
        }
        __syncthreads();
        float dot[4] = {};
#pragma unroll 8
        for (int d = 0; d < kDK; ++d) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                dot[i] = fmaf(x[row + i*kC][d], s[d][col], dot[i]);
        }
        for (int i = 0; i < kRV; ++i) {
            const int j = row + i*kC;
            e[j][col] = fmaf(-bg[j], dot[i], e[j][col]);
        }
        __syncthreads();
        // Delta = T (beta V - diag(beta exp(G)) K S^T).
        for (int i = row; i < kN; i += kC) {
            float a = 0;
            for (int j = 0; j <= i; ++j) a = fmaf(float(tg[i*kN+j]), e[j][col], a);
            delta[i][col] = a;
        }
        __syncthreads();
        if (row < L) {
            float y = decay[row] * dot[3];
            for (int j = 0; j < (row+1)*kRV; ++j) {
                const int gp = (row + (j >= 32 ? 16 : 0))*kN + (j < 32 ? j+16 : j);
                y = fmaf(float(tg[gp]), delta[j][col], y);
            }
            if (basis)
                phi[(size_t(c - kAffineChunks) * kC + row) * gridDim.y * kDK +
                    size_t(blockIdx.y) * kDK + tile + col] = y;
            else
                out[(size_t(m0 + row) * H_V + h) * kDV + (tile - kDK) + col] = y;
        }
        // S' = ge S + Delta^T Kdec. Each thread owns eight DK coordinates.
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = decay[kC-1] * s[row+i*kC][col];
#pragma unroll 4
        for (int j = 0; j < kN; ++j) {
            const float a = kd[j] * delta[j][col];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(x[j][row+i*kC], a, acc[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) s[row+i*kC][col] = acc[i];
        __syncthreads();
    }
    for (int i = tid; i < kC*kDK; i += 256)
        maps[slot*kAffineMapFloats + tile*kDK + i] = s[i % kDK][i / kDK];
}

// Inclusive doubling scan over group maps [R; B]. Separate input/output per
// level prevents cross-CTA hazards. Prefixes containing group 0 only need B.
__global__ void gdp_wy_affine_scan_kernel(
    const float* src, float* dst, int step)
{
    const int p = blockIdx.z, head = blockIdx.y;
    const int r0 = (blockIdx.x / 8) * 16, d0 = (blockIdx.x % 8) * 16;
    const int r = threadIdx.x / 16, d = threadIdx.x % 16;
    const size_t slot = size_t(p) * gridDim.y + head;
    const size_t off = slot*kAffineMapFloats + (r0+r)*kDK + d0+d;
    if (r0 < kDK && p < 2*step) return;
    if (p < step) {
        dst[off] = src[off];
        return;
    }
    const float* left = src + (slot - size_t(step)*gridDim.y)*kAffineMapFloats;
    const float* right = src + slot*kAffineMapFloats;
    __shared__ float a[16][16], b[16][16];
    float sum = r0 < kDK ? 0.0f : src[off];
#pragma unroll 1
    for (int k = 0; k < kDK; k += 16) {
        a[r][d] = left[(r0+r)*kDK + k+d];
        b[r][d] = right[(k+r)*kDK + d0+d];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 16; ++j) sum = fmaf(a[r][j], b[j][d], sum);
        __syncthreads();
    }
    dst[off] = sum;
}

// Each CTA adds a 16x16 tile of Phi * S_entry^T. No second recurrence.
// The last inclusive B is the committed state, including for a short tail.
__global__ void gdp_wy_affine_correct_kernel(
    const float* maps, const float* phi, float* out, float* state,
    int M, int H_V, int first_head, int first_chunk, int groups)
{
    const int tid = threadIdx.x, head = blockIdx.y, h = first_head + head;
    const int chunk = blockIdx.x / kDvTiles, v0 = (blockIdx.x % kDvTiles)*16;
    const float* b0 = maps + size_t(head)*kAffineMapFloats + kDK*kDK;
    const size_t stride = size_t(gridDim.y)*kAffineMapFloats;
    if (chunk == 0) {
        const float* final_b = b0 + (groups-1)*stride;
        for (int i = tid; i < 16*kDK; i += 256)
            state[(size_t(h)*kDV + v0)*kDK + i] = final_b[v0*kDK + i];
        return;
    }
    const int t = (chunk-1)*kC + tid/16;
    const int m = (first_chunk + kAffineChunks)*kC + t;
    const int v = v0 + tid%16;
    const float* entry = b0 + (t/kAffineTokens)*stride;
    __shared__ float a[16][16], b[16][17];
    const int r = tid/16, d = tid%16;
    float sum = 0;
#pragma unroll 1
    for (int k = 0; k < kDK; k += 16) {
        a[r][d] = m < M ? phi[(size_t(t)*gridDim.y + head)*kDK + k+d] : 0.0f;
        b[r][d] = entry[(v0+r)*kDK + k+d];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 16; ++j) sum = fmaf(a[r][j], b[d][j], sum);
        __syncthreads();
    }
    if (m < M) out[(size_t(m)*H_V + h)*kDV + v] += sum;
}

bool affine_enabled() noexcept {
    const char* value = hf::env::get("NEFON_GDP_WY_AFFINE_SCAN");
    return value && value[0] == '1' && value[1] == '\0';
}

template <bool Fused, typename QkvT>
bool launch_affine_T(const QkvT* qkv, const float* g, const float* beta, float* scratch,
                     int M, int H_QK, int H_V, typename ConvParamsSel<Fused>::type fp,
                     GdpWyWmmaStream_t stream)
{
    const int nc = int(gdp_wy_wmma_num_chunks(M));
    const int y = std::min(nc, 32768);
    gdp_wy_stage1_T_c16_kernel<Fused, QkvT, true><<<dim3(H_V, y, (nc+y-1)/y), kBlockThreads, 0, stream>>>(
        qkv, g, beta, reinterpret_cast<_Float16*>(scratch), M, H_QK, H_V, nc, fp);
    return hipGetLastError() == hipSuccess;
}

template <bool Fused, typename QkvT>
bool dispatch_affine(const QkvT* qkv, const float* g, const float* beta,
                     float* scratch, float* state, float* out, int M, int H_QK, int H_V,
                     typename ConvParamsSel<Fused>::type fp, AffinePlan plan, GdpWyWmmaStream_t stream)
{
    const int nc = int(gdp_wy_wmma_num_chunks(M));
    auto* packed = reinterpret_cast<_Float16*>(scratch);
    float* work = reinterpret_cast<float*>(packed + size_t(nc)*H_V*kTSlotFloats);
    for (int c = 0; c < nc; c += plan.chunks) {
        const int n = std::min(nc-c, plan.chunks);
        const int groups = affine_groups(n);
        for (int h = 0; h < H_V; h += plan.heads) {
            const int heads = std::min(H_V-h, plan.heads);
            const size_t count = size_t(groups)*heads*kAffineMapFloats;
            float* src = work;
            float* dst = work + count;
            float* phi = work + 2*count;
            gdp_wy_affine_group_kernel<Fused><<<dim3((kDK+kDV)/16, heads, groups), 256, 0, stream>>>(
                qkv, g, beta, packed, state, out, src, phi, M, H_QK, H_V, h, c, n, fp);
            if (hipGetLastError() != hipSuccess) return false;
            for (int step = 1; step < groups; step *= 2) {
                gdp_wy_affine_scan_kernel<<<dim3(kAffineMapFloats/256, heads, groups), 256, 0, stream>>>(
                    src, dst, step);
                if (hipGetLastError() != hipSuccess) return false;
                std::swap(src, dst);
            }
            const int tiles = (1 + std::max(0, n-kAffineChunks))*kDvTiles;
            gdp_wy_affine_correct_kernel<<<dim3(tiles, heads), 256, 0, stream>>>(
                src, phi, out, state, M, H_V, h, c, groups);
            if (hipGetLastError() != hipSuccess) return false;
        }
    }
    return true;
}


bool par_scan_enabled() noexcept {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_GDP_WY_PAR_SCAN");
        // Default OFF: on RX 7900 XTX (96 CUs), grid = H_V*4 = 96 CTAs already saturates 100%
        // of CUs with 1.00x work, whereas G=8 parallel scan amplifies FLOPs & traffic by 3.625x.
        if (!s || !s[0]) return false;
        return (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T');
    }();
    return enabled;
}

int pick_par_scan_groups(int M, int nc, int H_V, size_t scratch_bytes,
                         size_t& r_off, size_t& b_off) noexcept
{
    r_off = 0;
    b_off = 0;
    if (!par_scan_enabled() || M < 512 || nc < 32) return 1;
    const size_t t_bytes = (size_t(nc) * size_t(H_V) * kTSlotBytesF16 + 15ULL) & ~size_t(15ULL);
    if (scratch_bytes <= t_bytes) return 1;
    const size_t free_bytes = scratch_bytes - t_bytes;
    const size_t r_per_g = size_t(H_V) * kDK * kDK * sizeof(float);
    const size_t b_per_g = size_t(H_V) * kDV * kDK * sizeof(float);
    int G = (nc >= 64) ? 8 : 4;
    if (G > nc / 4) G = nc / 4;
    while (G >= 2 && (size_t(G - 1) * r_per_g + size_t(G) * b_per_g) > free_bytes) --G;
    if (G < 2) return 1;
    r_off = t_bytes;
    b_off = r_off + size_t(G - 1) * r_per_g;
    return G;
}

bool validate_args(const GdpWyWmmaArgs& a, size_t& need_scratch) noexcept {
    need_scratch = 0;
    if (a.qkv_convolved == nullptr || a.g_f32 == nullptr || a.beta_f32 == nullptr ||
        a.T_scratch == nullptr || a.state_f32 == nullptr || a.out_f32 == nullptr) return false;
    if (a.M <= 0 || a.H_QK <= 0 || a.H_V <= 0 || a.H_QK % a.H_V != 0) return false;
    if (a.DK != kDk || a.DV != kDv) return false;
    const size_t nc = gdp_wy_wmma_num_chunks(a.M);
    if (nc == 0 || nc > size_t(kGpuMaxChunks)) return false;
    need_scratch = gdp_wy_wmma_scratch_bytes(a.M, a.H_V);
    if (a.scratch_bytes < need_scratch) return false;
    const uintptr_t qkv = reinterpret_cast<uintptr_t>(a.qkv_convolved);
    const uintptr_t ts  = reinterpret_cast<uintptr_t>(a.T_scratch);
    const uintptr_t stt = reinterpret_cast<uintptr_t>(a.state_f32);
    if ((qkv & 15u) != 0u || (ts & 15u) != 0u || (stt & 15u) != 0u) return false;
    return true;
}

bool validate_fused_args(const GdpWyWmmaFusedArgs& a, size_t& need_scratch) noexcept {
    need_scratch = 0;
    if (a.qkv_raw == nullptr || a.conv_w_f32 == nullptr || a.conv_state_f32 == nullptr ||
        a.decay_raw == nullptr || a.beta_raw == nullptr || a.a_log == nullptr ||
        a.T_scratch == nullptr || a.state_f32 == nullptr || a.out_f32 == nullptr) return false;
    if (a.M <= 0 || a.H_QK <= 0 || a.H_V <= 0 || a.H_QK % a.H_V != 0) return false;
    if (a.DK != kDk || a.DV != kDv) return false;
    const size_t nc = gdp_wy_wmma_num_chunks(a.M);
    if (nc == 0 || nc > size_t(kGpuMaxChunks)) return false;
    need_scratch = gdp_wy_wmma_scratch_bytes(a.M, a.H_V);
    if (a.scratch_bytes < need_scratch) return false;
    const uintptr_t qkv = reinterpret_cast<uintptr_t>(a.qkv_raw);
    const uintptr_t cw  = reinterpret_cast<uintptr_t>(a.conv_w_f32);
    const uintptr_t ts  = reinterpret_cast<uintptr_t>(a.T_scratch);
    const uintptr_t stt = reinterpret_cast<uintptr_t>(a.state_f32);
    if ((qkv & 15u) != 0u || (cw & 15u) != 0u || (ts & 15u) != 0u || (stt & 15u) != 0u) return false;
    return true;
}

template <bool FUSED>
bool dispatch_stage23(
    const float* qkv, const float* g_f32, const float* beta_f32,
    float* T_scratch, size_t scratch_bytes, float* state_f32, float* out_f32,
    int M, int H_QK, int H_V, const typename ConvParamsSel<FUSED>::type& fp, GdpWyWmmaStream_t stream) noexcept
{
    const int nc = static_cast<int>(gdp_wy_wmma_num_chunks(M));
    if (nc > kAffineChunks && affine_enabled()) {
        const auto plan = affine_plan(nc, H_V, scratch_bytes);
        if (plan.heads)
            return dispatch_affine<FUSED>(qkv, g_f32, beta_f32, T_scratch, state_f32, out_f32,
                                          M, H_QK, H_V, fp, plan, stream);
    }
    _Float16* T_f16 = reinterpret_cast<_Float16*>(T_scratch);
    size_t r_off = 0, b_off = 0;
    const int G = pick_par_scan_groups(M, nc, H_V, scratch_bytes, r_off, b_off);
    if (G >= 2) {
        uint8_t* raw = reinterpret_cast<uint8_t*>(T_scratch);
        float* R_buf = reinterpret_cast<float*>(raw + r_off);
        float* B_buf = reinterpret_cast<float*>(raw + b_off);
        const dim3 grid_b(static_cast<unsigned>(H_V) * static_cast<unsigned>(kDvTiles),
                          static_cast<unsigned>(G), 1u);
        const dim3 grid_r(static_cast<unsigned>(H_V) * 8u,
                          static_cast<unsigned>(G - 1), 1u);
        const dim3 grid_p(static_cast<unsigned>(H_V) * static_cast<unsigned>(kDvTiles), 1u, 1u);
        const dim3 grid_2(static_cast<unsigned>(H_V) * static_cast<unsigned>(kDvTiles),
                          static_cast<unsigned>(G - 1), 1u);
        gdp_wy_stage23_fused_wmma_c16_kernel<FUSED, 1><<<grid_b, kBlockThreads, 0, stream>>>(
            qkv, g_f32, beta_f32, T_f16, state_f32, B_buf, out_f32, M, H_QK, H_V, nc, G, fp);
        gdp_wy_par_pass1_R_c16_kernel<FUSED><<<grid_r, kBlockThreads, 0, stream>>>(
            qkv, g_f32, beta_f32, T_f16, R_buf, M, H_QK, H_V, nc, G, fp);
        gdp_wy_par_prefix_c16_kernel<<<grid_p, kBlockThreads, 0, stream>>>(
            R_buf, B_buf, state_f32, H_V, G);
        gdp_wy_stage23_fused_wmma_c16_kernel<FUSED, 2><<<grid_2, kBlockThreads, 0, stream>>>(
            qkv, g_f32, beta_f32, T_f16, state_f32, B_buf, out_f32, M, H_QK, H_V, nc, G, fp);
    } else {
        const dim3 grid(static_cast<unsigned>(H_V) * static_cast<unsigned>(kDvTiles), 1u, 1u);
        gdp_wy_stage23_fused_wmma_c16_kernel<FUSED, 0><<<grid, kBlockThreads, 0, stream>>>(
            qkv, g_f32, beta_f32, T_f16, state_f32, nullptr, out_f32, M, H_QK, H_V, nc, 1, fp);
    }
    return hipGetLastError() == hipSuccess;
}

bool split3_legacy_enabled() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("NEFON_GDP_WY_SPLIT3_LEGACY");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

template <bool Split, typename QkvT>
bool launch_fused_conv_gates_c16_impl(
    const GdpWyWmmaFusedArgs& args, const QkvT* qkv_raw, GdpWyWmmaStream_t stream) noexcept
{
    FusedConvParams fp{};
    fp.conv_w            = args.conv_w_f32;
    fp.conv_state        = args.conv_state_f32;
    fp.decay_raw         = args.decay_raw;
    fp.beta_raw          = args.beta_raw;
    fp.a_log             = args.a_log;
    fp.dt_bias           = args.dt_bias;
    fp.decay_lower_bound = args.decay_lower_bound;
    fp.decay_shift       = args.decay_shift;
    fp.gdp_cder_ratio    = args.gdp_cder_ratio;
    fp.has_lower_bound   = args.has_decay_lower_bound;

    // Choose before the 1024-token prep slicing loop. All groups must read
    // the same pre-convolution history until the correction pass is complete.
    const auto plan = args.M > kAffineTokens && affine_enabled()
        ? affine_plan(int(gdp_wy_wmma_num_chunks(args.M)), args.H_V, args.scratch_bytes)
        : AffinePlan{};
    const int slice_M = plan.heads ? 0 :
        pick_prep_slice_tokens<Split>(args.M, args.H_QK, args.H_V, args.scratch_bytes);
    if (slice_M > 0) {
        const bool norm_aligned =
            (args.z_gate_f32 != nullptr) &&
            (((reinterpret_cast<uintptr_t>(args.out_f32) | reinterpret_cast<uintptr_t>(args.z_gate_f32) |
               (args.o_norm_w ? reinterpret_cast<uintptr_t>(args.o_norm_w) : 0u)) & 7u) == 0u);
        for (int slice_off = 0; slice_off < args.M; slice_off += slice_M) {
            const int sm   = (slice_M < args.M - slice_off) ? slice_M : (args.M - slice_off);
            const int nc_s = static_cast<int>(gdp_wy_wmma_num_chunks(sm));
            const int c_per_blk = (nc_s >= 32) ? 4 : ((nc_s >= 16) ? 2 : 1);
            const int n_tblocks = (nc_s + c_per_blk - 1) / c_per_blk;
            const auto pl = make_prep_layout<Split>(args.T_scratch, sm, args.H_QK, args.H_V);
            // W30-LaneD: conv_state is read AND written only by tblock 0 of the last slice
            // (same thread program order), so there is no cross-block race and no deferred
            // gdp_wy_update_conv_state_k4_kernel launch is needed on the fused path.
            const bool is_last_slice = (slice_off + sm >= args.M);
            const bool update_conv = args.update_conv_state && is_last_slice;

            const dim3 grid_prep(static_cast<unsigned>(args.H_V), static_cast<unsigned>(n_tblocks), 1u);
            if constexpr (sizeof(QkvT) == 2) {
                gdp_wy_prep_conv_gates_c16_bf16_kernel<Split><<<grid_prep, kPrepThreads, 0, stream>>>(
                    qkv_raw, args.conv_state_f32, fp,
                    pl.q_p, pl.k_p, pl.v_p, pl.g_meta,
                    slice_off, sm, args.M, args.H_V, nc_s, c_per_blk, update_conv);
            } else {
                gdp_wy_prep_conv_gates_c16_kernel<Split><<<grid_prep, kPrepThreads, 0, stream>>>(
                    reinterpret_cast<const float*>(qkv_raw), args.conv_state_f32, fp,
                    pl.q_p, pl.k_p, pl.v_p, pl.g_meta,
                    slice_off, sm, args.M, args.H_V, nc_s, c_per_blk, update_conv);
            }
            if (hipGetLastError() != hipSuccess) return false;

            const dim3 grid_s1(static_cast<unsigned>(args.H_V), static_cast<unsigned>(nc_s), 1u);
            gdp_wy_stage1_T_from_prep_c16_kernel<Split><<<grid_s1, kBlockThreads, 0, stream>>>(
                pl.q_p, pl.k_p, pl.g_meta, pl.t_p, args.H_V, nc_s);
            if (hipGetLastError() != hipSuccess) return false;

            const dim3 grid_s23(static_cast<unsigned>(args.H_V) * static_cast<unsigned>(kDvTiles), 1u, 1u);
            gdp_wy_stage23_from_prep_c16_kernel<Split><<<grid_s23, kBlockThreads, 0, stream>>>(
                pl.q_p, pl.k_p, pl.v_p, pl.t_p, pl.g_meta,
                args.state_f32, args.out_f32, slice_off, sm, args.H_V, nc_s);
            if (hipGetLastError() != hipSuccess) return false;

            if (args.z_gate_f32 != nullptr) {
                if (norm_aligned) {
                    const int total_pairs = sm * args.H_V;
                    const unsigned blocks = static_cast<unsigned>((total_pairs + 7) >> 3);
                    const size_t tok_off = size_t(slice_off) * size_t(args.H_V) * kDV;
                    gdp_wy_mamba2_gate_and_norm_dv64_v2_kernel<<<blocks, 256, 0, stream>>>(
                        args.out_f32 + tok_off, args.z_gate_f32 + tok_off, args.o_norm_w,
                        total_pairs, args.H_V, args.norm_eps);
                } else {
                    const dim3 gridn(static_cast<unsigned>(sm), static_cast<unsigned>(args.H_V), 1u);
                    const size_t tok_off = size_t(slice_off) * size_t(args.H_V) * kDV;
                    gdp_wy_mamba2_gate_and_norm_dv64_kernel<<<gridn, 64, 0, stream>>>(
                        args.out_f32 + tok_off, args.z_gate_f32 + tok_off, args.o_norm_w,
                        sm, args.H_V, args.norm_eps);
                }
                if (hipGetLastError() != hipSuccess) return false;
            }
        }
        return true;
    }

    if (plan.heads) {
        if (!launch_affine_T<true>(qkv_raw, nullptr, nullptr, args.T_scratch,
                                   args.M, args.H_QK, args.H_V, fp, stream)) return false;
        if (!dispatch_affine<true>(qkv_raw, nullptr, nullptr, args.T_scratch,
                                   args.state_f32, args.out_f32, args.M, args.H_QK, args.H_V,
                                   fp, plan, stream)) return false;
    } else if constexpr (sizeof(QkvT) == sizeof(float)) {
        // Fallback (H_QK != H_V or scratch_bytes < 1.72 MiB): direct fused kernels.
        const float* qkv_f32 = reinterpret_cast<const float*>(qkv_raw);
        const unsigned nc = static_cast<unsigned>(gdp_wy_wmma_num_chunks(args.M));
        const dim3 grid1(static_cast<unsigned>(args.H_V), nc, 1u);
        gdp_wy_stage1_T_c16_kernel<true><<<grid1, kBlockThreads, 0, stream>>>(
            qkv_f32, nullptr, nullptr,
            reinterpret_cast<_Float16*>(args.T_scratch),
            args.M, args.H_QK, args.H_V, static_cast<int>(nc), fp);
        if (hipGetLastError() != hipSuccess) return false;

        if (!dispatch_stage23<true>(
                qkv_f32, nullptr, nullptr,
                args.T_scratch, args.scratch_bytes, args.state_f32, args.out_f32,
                args.M, args.H_QK, args.H_V, fp, stream)) {
            return false;
        }
    } else {
        return false; // BF16 needs either prep slices or the affine path.
    }

    if (args.update_conv_state) {
        const int C = args.H_QK * kDK + args.H_QK * kRV * kDK + args.H_V * kRV * kDV;
        const unsigned blocks = static_cast<unsigned>((C + 255) / 256);
        gdp_wy_update_conv_state_k4_kernel<<<blocks, 256, 0, stream>>>(
            qkv_raw, args.conv_state_f32, args.M, C);
        if (hipGetLastError() != hipSuccess) return false;
    }

    if (args.z_gate_f32 != nullptr) {
        const bool norm_aligned =
            (((reinterpret_cast<uintptr_t>(args.out_f32) | reinterpret_cast<uintptr_t>(args.z_gate_f32) |
               (args.o_norm_w ? reinterpret_cast<uintptr_t>(args.o_norm_w) : 0u)) & 7u) == 0u);
        if (norm_aligned) {
            const int total_pairs = args.M * args.H_V;
            const unsigned blocks = static_cast<unsigned>((total_pairs + 7) >> 3);
            gdp_wy_mamba2_gate_and_norm_dv64_v2_kernel<<<blocks, 256, 0, stream>>>(
                args.out_f32, args.z_gate_f32, args.o_norm_w, total_pairs, args.H_V, args.norm_eps);
        } else {
            const dim3 gridn(static_cast<unsigned>(args.M), static_cast<unsigned>(args.H_V), 1u);
            gdp_wy_mamba2_gate_and_norm_dv64_kernel<<<gridn, 64, 0, stream>>>(
                args.out_f32, args.z_gate_f32, args.o_norm_w, args.M, args.H_V, args.norm_eps);
        }
        if (hipGetLastError() != hipSuccess) return false;
    }
    return true;
}

}  // namespace

// ============================================================================
// Public Launchers
// ============================================================================

bool launch_gdp_wy_stage1_T(const GdpWyWmmaArgs& args, GdpWyWmmaStream_t stream) noexcept {
    size_t need = 0;
    if (!validate_args(args, need)) return false;
    const unsigned nc = static_cast<unsigned>(gdp_wy_wmma_num_chunks(args.M));
    if (nc > 65535 && affine_enabled())
        return launch_affine_T<false>(args.qkv_convolved, args.g_f32, args.beta_f32, args.T_scratch,
                                      args.M, args.H_QK, args.H_V, EmptyConvParams{}, stream);
    // Schedule heads on grid.x so all heads sharing the same 16-token qkv rows hit L2 together.
    const dim3 grid(static_cast<unsigned>(args.H_V), nc, 1u);
    const EmptyConvParams fp{};
    gdp_wy_stage1_T_c16_kernel<false><<<grid, kBlockThreads, 0, stream>>>(
        args.qkv_convolved, args.g_f32, args.beta_f32,
        reinterpret_cast<_Float16*>(args.T_scratch),
        args.M, args.H_QK, args.H_V, static_cast<int>(nc), fp);
    return hipGetLastError() == hipSuccess;
}

bool launch_gdp_wy_stage23_fused_wmma(const GdpWyWmmaArgs& args, GdpWyWmmaStream_t stream) noexcept {
    size_t need = 0;
    if (!validate_args(args, need)) return false;
    const EmptyConvParams fp{};
    return dispatch_stage23<false>(
        args.qkv_convolved, args.g_f32, args.beta_f32,
        args.T_scratch, args.scratch_bytes, args.state_f32, args.out_f32,
        args.M, args.H_QK, args.H_V, fp, stream);
}

bool launch_gdp_wy_fused_conv_gates_c16(const GdpWyWmmaFusedArgs& args, GdpWyWmmaStream_t stream) noexcept {
    size_t need = 0;
    if (!validate_fused_args(args, need)) return false;
    return split3_legacy_enabled()
        ? launch_fused_conv_gates_c16_impl<true>(args, args.qkv_raw, stream)
        : launch_fused_conv_gates_c16_impl<false>(args, args.qkv_raw, stream);
}

bool launch_gdp_wy_fused_conv_gates_c16_bf16(
    const GdpWyWmmaFusedArgs& args, const void* qkv_bf16, GdpWyWmmaStream_t stream) noexcept
{
    if (qkv_bf16 == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(qkv_bf16) & 15u) != 0u) return false;
    GdpWyWmmaFusedArgs tmp = args;
    tmp.qkv_raw = static_cast<const float*>(qkv_bf16);
    size_t need = 0;
    if (!validate_fused_args(tmp, need)) return false;
    return split3_legacy_enabled()
        ? launch_fused_conv_gates_c16_impl<true>(args, static_cast<const uint16_t*>(qkv_bf16), stream)
        : launch_fused_conv_gates_c16_impl<false>(args, static_cast<const uint16_t*>(qkv_bf16), stream);
}


// W54B L7b: fused z-gate + per-head RMSNorm + gdp_wo WHT-128 -> INT8 (opt-in via
// NEFON_GDP_WO_FUSED_I8).  Standalone on purpose: GdpWyWmmaArgs lives in a header
// owned elsewhere, so the caller suppresses the in-pipeline gate+norm (z_gate_f32
// = nullptr) and issues this once for the whole M after the WY pipeline.
// `out_f32` is read AND written in place and stays bit-identical to
// gdp_wy_mamba2_gate_and_norm_dv64_v2_kernel.
bool launch_gdp_wo_fused_gate_norm_wht128_i8(
    float* out_f32,
    const float* z_gate_f32,
    const float* o_norm_w,
    const void* suh_f16,
    int8_t* x_q_i8,
    float* s_x,
    int32_t* row_sum_xq,
    int M,
    int V_HEADS,
    float norm_eps,
    GdpWyWmmaStream_t stream) noexcept
{
#if HF_GDP_WY_WMMA_HAS_HIP
    if (out_f32 == nullptr || z_gate_f32 == nullptr || suh_f16 == nullptr ||
        x_q_i8 == nullptr || s_x == nullptr || row_sum_xq == nullptr) {
        return false;
    }
    if (M <= 0 || V_HEADS <= 0) return false;
    const long long row_cols = static_cast<long long>(V_HEADS) * kDV;
    if ((row_cols & 127) != 0 || row_cols > kWoMaxRowCols) return false;
    const uintptr_t algn =
        reinterpret_cast<uintptr_t>(out_f32) | reinterpret_cast<uintptr_t>(z_gate_f32) |
        reinterpret_cast<uintptr_t>(x_q_i8) |
        (o_norm_w ? reinterpret_cast<uintptr_t>(o_norm_w) : 0u);
    if ((algn & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(suh_f16) & 7u) != 0u) return false;

    gdp_wy_gate_norm_wht128_wo_i8_kernel<<<static_cast<unsigned>(M), kWoCtaWarps * 32, 0, stream>>>(
        out_f32, z_gate_f32, o_norm_w, static_cast<const _Float16*>(suh_f16),
        x_q_i8, s_x, row_sum_xq, V_HEADS, norm_eps);
    return hipGetLastError() == hipSuccess;
#else
    (void)out_f32; (void)z_gate_f32; (void)o_norm_w; (void)suh_f16;
    (void)x_q_i8; (void)s_x; (void)row_sum_xq;
    (void)M; (void)V_HEADS; (void)norm_eps; (void)stream;
    return false;
#endif
}

// ============================================================================
// Wave-59 F1 Track B: BT=16 (N=48) FP16->FP32 WMMA Chunkwise WY GDP-H3 Prefill
// ============================================================================
// Follows Opus #17 §1e/§4.2 numerical rules:
//   - State S_0 [16_DV x 128_DK] stays resident in 8 FP32 VGPRs/lane across ALL chunks.
//   - G*S + R*K^T / Delta / O accumulate in FP32.
//   - ALWAYS multiplies by decay-to-chunk-end exp(min(G_end - G_i, 0)) <= 1.0,
//     decay-from-start exp(min(G_i, 0)) <= 1.0, and causal cocycle exp(min(G_i - G_j, 0)) <= 1.0.
//   - NEVER divides by running decay (immune to hard forget gate alpha = 1e-6).
//   - Diagonal 16x16 blocks inverted in FP32 registers; off-diagonals via FP16->FP32 WMMA.
//   - Power-of-2 ldexpf overflow guard whenever max(|S_0|) or max(|Delta|) > 4096.
//   - Static LDS = 25,392 B (24.80 KiB, strictly inside 23-27 KiB).
//   - Zero changes to any existing kernel in this TU.
namespace {

typedef _Float16 bt16_h16 __attribute__((ext_vector_type(16)));
typedef float    bt16_f8  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int bt16_no_hoist(int x) {
    asm volatile("" : "+v"(x));
    return x;
}

__device__ __forceinline__ int bt16_swz(int row, int elem) {
    return row * kDK + (((elem >> 3) ^ (row & 7)) << 3) + (elem & 7);
}

__device__ __forceinline__ float bt16_bits_f(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

__device__ __forceinline__ uint32_t bt16_f_bits(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    return u;
}

__device__ __forceinline__ float bt16_readlane(float x, int l) {
    return bt16_bits_f(__builtin_amdgcn_readlane(bt16_f_bits(x), l));
}

__device__ __forceinline__ bt16_f8 bt16_wmma_f16(const bt16_h16& a, const bt16_h16& b, bt16_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ bt16_h16 bt16_ld_swz_h16(const _Float16* base, int row, int k16) {
    bt16_h16 r;
    const int e0 = k16 * 16;
    const uint4 v0 = *reinterpret_cast<const uint4*>(base + bt16_swz(row, e0));
    const uint4 v1 = *reinterpret_cast<const uint4*>(base + bt16_swz(row, e0 + 8));
    const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    __builtin_memcpy(&r, w, sizeof(r));
    return r;
}

__device__ __forceinline__ bt16_h16 bt16_ld_row_h16(const _Float16* base, int stride, int row, int col0) {
    bt16_h16 r;
    const _Float16* p = base + row * stride + col0;
    const uint4 v0 = *reinterpret_cast<const uint4*>(p);
    const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    __builtin_memcpy(&r, w, sizeof(r));
    return r;
}

__device__ __forceinline__ bt16_h16 bt16_ld_col_h16(const _Float16* base, int stride, int row0, int col) {
    bt16_h16 r;
    for (int k = 0; k < 16; ++k) {
        r[k] = base[(row0 + k) * stride + col];
    }
    return r;
}

__device__ __forceinline__ void bt16_st_f16_tile(
    _Float16* base, int stride, int row0, int col0, const bt16_f8& c, int hi16, int lrow)
{
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        base[(row0 + 2 * v + hi16) * stride + (col0 + lrow)] = static_cast<_Float16>(c[v]);
    }
}

__device__ __forceinline__ void bt16_st_f32_tile(
    float* base, int stride, int row0, int col0, const bt16_f8& c, int hi16, int lrow)
{
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        base[(row0 + 2 * v + hi16) * stride + (col0 + lrow)] = c[v];
    }
}

__device__ __forceinline__ int bt16_pow2_scale_exp(float mx) {
    // Use negated strict comparison so NaN safely returns 0 instead of UB in ceilf(log2f(NaN)).
    if (!(mx > 4096.0f)) return 0;
    int e = static_cast<int>(ceilf(log2f(mx * (1.0f / 2048.0f))));
    if (e < 0) e = 0;
    if (e > 100) e = 100;
    return e;
}

__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8)))
void gdp_wy_wmma_bt16_fp16_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int M,
    int H_V)
{
    // 25,392 B (24.80 KiB) static LDS.
    struct alignas(16) Bt16Smem {
        _Float16 k[kN * kDK];       // 12,288 B (swizzled K)
        _Float16 q[kC * kDK];       //  4,096 B (swizzled Q)
        _Float16 t[kN * kN];        //  4,608 B (lower: A->T; upper: M10/M20/M21; later df16 + qkc)
        union {
            _Float16 st[kDVRows * kDK]; // 4,096 B (swizzled ldexpf-scaled S0)
            struct {
                float y[kN * kDVRows];  // 3,072 B (P -> Delta FP32)
                float o[kC * kDVRows];  // 1,024 B (Q S0^T -> O FP32)
            } yo;
        } u;
        float gcum[kC];             //     64 B
        float beta[kN];             //    192 B
        float max_red[8];           //     32 B
        float scale_info[4];        //     16 B: s_inv, s_fwd, d_inv, d_fwd
    };
    static_assert(sizeof(Bt16Smem) == 25392u, "BT=16 LDS must be 24.80 KiB");
    __shared__ Bt16Smem smem;

    const int bid  = static_cast<int>(blockIdx.x);
    const int h    = bid / kDvTiles;
    const int dvt  = bid % kDvTiles;
    const int dv0  = dvt * kDVRows;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lrow = lane & 15;
    const int hi16 = lane >> 4;

    const int C_tot = H_V * kDK + H_V * kRV * kDK + H_V * kRV * kDV;
    const int kbase = H_V * kDK;
    const int vbase = kbase + H_V * kRV * kDK;
    const int nc    = (M + kC - 1) / kC;

    // Resident S_0 [16_DV, 128_DK]: warp w owns dv = 0..15, dk = w*16..w*16+15 (8 FP32 VGPRs/lane).
    float* state_h = state_f32 + (static_cast<size_t>(h) * kDV + dv0) * kDK;
    float s_acc[8];
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        s_acc[v] = state_h[(2 * v + hi16) * kDK + wave * 16 + lrow];
    }

    for (int c = 0; c < nc; ++c) {
        const int m0 = c * kC;
        const int L  = imin(kC, M - m0);

        // 1. Load K, Q, g, beta and compute S_0 overflow-guard scale.
        if (tid < kC) {
            smem.gcum[tid] = (tid < L) ? fminf(g_f32[static_cast<size_t>(m0 + tid) * H_V + h], 0.0f) : 0.0f;
        }
        if (tid < kN) {
            const int t_idx = tid / kRV;
            const int u_idx = tid % kRV;
            smem.beta[tid] = (t_idx < L) ? beta_f32[(static_cast<size_t>(m0 + t_idx) * H_V + h) * kRV + u_idx] : 0.0f;
        }
        float smax_l = 0.0f;
        #pragma unroll
        for (int v = 0; v < 8; ++v) smax_l = fmaxf(smax_l, fabsf(s_acc[v]));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) smax_l = fmaxf(smax_l, __shfl_xor(smax_l, off, 32));
        if (lane == 0) smem.max_red[wave] = smax_l;

        // K [48][128]: 16 lanes cooperatively load & L2-normalize one row (rsqrt(||k||^2 + eps)).
        // Matches gdp_wy_stage1_T_c16_kernel / stage23 (omitting L2-norm blows up K K^T & T to NaN).
        const int rsub = tid >> 4;
        const int rl   = tid & 15;
        const int rl4  = rl * 4;
        #pragma unroll 1
        for (int rb = 0; rb < kN; rb += 16) {
            const int r = rb + rsub;
            const int t_idx = r / kRV;
            const int u_idx = r % kRV;
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t_idx < L) {
                const float* p = qkv + static_cast<size_t>(m0 + t_idx) * C_tot + kbase + (h * kRV + u_idx) * kDK;
                a = *reinterpret_cast<const float4*>(p + rl4);
                b = *reinterpret_cast<const float4*>(p + 64 + rl4);
            }
            float sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, a.w * a.w)));
            sq = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, sq))));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
            const float inv = (t_idx < L) ? rsqrtf(sq + kNormEps) : 0.0f;
            smem.k[bt16_swz(r, rl4 + 0)]      = static_cast<_Float16>(a.x * inv);
            smem.k[bt16_swz(r, rl4 + 1)]      = static_cast<_Float16>(a.y * inv);
            smem.k[bt16_swz(r, rl4 + 2)]      = static_cast<_Float16>(a.z * inv);
            smem.k[bt16_swz(r, rl4 + 3)]      = static_cast<_Float16>(a.w * inv);
            smem.k[bt16_swz(r, 64 + rl4 + 0)] = static_cast<_Float16>(b.x * inv);
            smem.k[bt16_swz(r, 64 + rl4 + 1)] = static_cast<_Float16>(b.y * inv);
            smem.k[bt16_swz(r, 64 + rl4 + 2)] = static_cast<_Float16>(b.z * inv);
            smem.k[bt16_swz(r, 64 + rl4 + 3)] = static_cast<_Float16>(b.w * inv);
        }
        // Q [16][128]: L2-normalize and scale by kInvSqrtDk (1 / sqrt(128)).
        {
            const int r = rsub;
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < L) {
                const float* p = qkv + static_cast<size_t>(m0 + r) * C_tot + h * kDK;
                a = *reinterpret_cast<const float4*>(p + rl4);
                b = *reinterpret_cast<const float4*>(p + 64 + rl4);
            }
            float sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, a.w * a.w)));
            sq = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, sq))));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
            const float inv = (r < L) ? (rsqrtf(sq + kNormEps) * kInvSqrtDk) : 0.0f;
            smem.q[bt16_swz(r, rl4 + 0)]      = static_cast<_Float16>(a.x * inv);
            smem.q[bt16_swz(r, rl4 + 1)]      = static_cast<_Float16>(a.y * inv);
            smem.q[bt16_swz(r, rl4 + 2)]      = static_cast<_Float16>(a.z * inv);
            smem.q[bt16_swz(r, rl4 + 3)]      = static_cast<_Float16>(a.w * inv);
            smem.q[bt16_swz(r, 64 + rl4 + 0)] = static_cast<_Float16>(b.x * inv);
            smem.q[bt16_swz(r, 64 + rl4 + 1)] = static_cast<_Float16>(b.y * inv);
            smem.q[bt16_swz(r, 64 + rl4 + 2)] = static_cast<_Float16>(b.z * inv);
            smem.q[bt16_swz(r, 64 + rl4 + 3)] = static_cast<_Float16>(b.w * inv);
        }
        __syncthreads();

        if (tid == 0) {
            float acc_g = 0.0f;
            #pragma unroll
            for (int t = 0; t < kC; ++t) {
                acc_g += smem.gcum[t];
                smem.gcum[t] = acc_g;
            }
            float smax = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) smax = fmaxf(smax, smem.max_red[w]);
            const int se = bt16_pow2_scale_exp(smax);
            smem.scale_info[0] = ldexpf(1.0f, -se);
            smem.scale_info[1] = ldexpf(1.0f, se);
        }
        __syncthreads();

        const float s_inv = smem.scale_info[0];
        const float s_fwd = smem.scale_info[1];
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            smem.u.st[bt16_swz(2 * v + hi16, wave * 16 + lrow)] = static_cast<_Float16>(s_acc[v] * s_inv);
        }
        __syncthreads();

        // 2. Compute A = strict_lower(K K^T) * beta_i * cocycle(i, j) (warps 0..5)
        //    and P = K S_0^T (warps 0..2) + QS = Q S_0^T (warp 3) into registers.
        if (wave < 6) {
            const int br = (wave >= 3) ? 2 : ((wave >= 1) ? 1 : 0);
            const int bc = wave - ((br == 2) ? 3 : br);
            bt16_f8 cc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll 1
            for (int k16 = 0; k16 < 8; ++k16) {
                cc = bt16_wmma_f16(bt16_ld_swz_h16(smem.k, br * 16 + lrow, k16),
                                   bt16_ld_swz_h16(smem.k, bc * 16 + lrow, k16), cc);
            }
            const int j = bc * 16 + lrow;
            const float gj = smem.gcum[j / kRV];
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int i = br * 16 + 2 * v + hi16;
                float val = 0.0f;
                if (j < i) {
                    const float c_ij = gdp_exp2f(fminf(smem.gcum[i / kRV] - gj, 0.0f) * kLog2E);
                    val = cc[v] * smem.beta[i] * c_ij;
                }
                smem.t[i * kN + j] = static_cast<_Float16>(val);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        bt16_f8 pq = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (wave < 4) {
            const _Float16* src = (wave < 3) ? smem.k : smem.q;
            const int r0 = (wave < 3) ? (wave * 16) : 0;
            #pragma unroll 1
            for (int k16 = 0; k16 < 8; ++k16) {
                pq = bt16_wmma_f16(bt16_ld_swz_h16(src, r0 + lrow, k16),
                                   bt16_ld_swz_h16(smem.u.st, lrow, k16), pq);
            }
            #pragma unroll
            for (int v = 0; v < 8; ++v) pq[v] *= s_fwd;
        }
        __syncthreads();

        // Store P -> smem.u.yo.y, QS -> smem.u.yo.o (st is now dead).
        if (wave < 3) {
            bt16_st_f32_tile(smem.u.yo.y, kDVRows, wave * 16, 0, pq, bt16_no_hoist(hi16), bt16_no_hoist(lrow));
        } else if (wave == 3) {
            bt16_st_f32_tile(smem.u.yo.o, kDVRows, 0, 0, pq, bt16_no_hoist(hi16), bt16_no_hoist(lrow));
        }
        __builtin_amdgcn_sched_barrier(0);

        // 3. Invert the 3 diagonal 16x16 blocks D_b = (I + A_{bb})^-1 (warps 0..2).
        //    Stage D_b in the empty upper blocks (0,1), (0,2), (1,2) of smem.t (0 B extra LDS,
        //    eliminates dynamic-indexed float d[16] VGPR burst / v_movrel!).
        if (wave < 3 && hi16 == 0) {
            constexpr int ur[3] = {0, 0, 1};
            constexpr int uc[3] = {1, 2, 2};
            const int b = wave;
            const int col = lrow;
            const int ar0 = b * 16;
            const int dr0 = ur[b] * 16;
            const int dc0 = uc[b] * 16;
            #pragma unroll 1
            for (int i = 0; i < 16; ++i) {
                float rhs = (i == col) ? 1.0f : 0.0f;
                if (i > col) {
                    const int a_row = (ar0 + i) * kN + ar0;
                    #pragma unroll 1
                    for (int j = col; j < i; ++j) {
                        const float a_ij = static_cast<float>(smem.t[a_row + j]);
                        const float d_jc = static_cast<float>(smem.t[(dr0 + j) * kN + dc0 + col]);
                        rhs = fmaf(-a_ij, d_jc, rhs);
                    }
                }
                smem.t[(dr0 + i) * kN + dc0 + col] = static_cast<_Float16>(rhs);
            }
            #pragma unroll 1
            for (int i = 0; i < 16; ++i) {
                smem.t[(ar0 + i) * kN + ar0 + col] = smem.t[(dr0 + i) * kN + dc0 + col];
            }
        }
        __syncthreads();

        // 4. Block Schur merge for off-diagonals using FP16->FP32 WMMA:
        //    upper slots (0,1)=M10=D1*A10, (0,2)=M20=D2*A20, (1,2)=M21=D2*A21.
        if (wave < 3) {
            constexpr int dr[3] = {1, 2, 2};
            constexpr int dc[3] = {0, 0, 1};
            constexpr int ur[3] = {0, 0, 1};
            constexpr int uc[3] = {1, 2, 2};
            const int r_blk = dr[wave] * 16;
            const int c_blk = dc[wave] * 16;
            bt16_f8 cc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            cc = bt16_wmma_f16(bt16_ld_row_h16(smem.t, kN, r_blk + lrow, r_blk),
                               bt16_ld_col_h16(smem.t, kN, r_blk, c_blk + lrow), cc);
            bt16_st_f16_tile(smem.t, kN, ur[wave] * 16, uc[wave] * 16, cc, hi16, lrow);
        }
        __syncthreads();

        // T10 = -M10*D0 -> (1,0); T21 = -M21*D1 -> (2,1); tmp = M21*M10 - M20 -> (2,0)
        if (wave < 3) {
            if (wave == 0) {
                bt16_f8 cc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                cc = bt16_wmma_f16(bt16_ld_row_h16(smem.t, kN, 0 + lrow, 16),
                                   bt16_ld_col_h16(smem.t, kN, 0, 0 + lrow), cc);
                #pragma unroll
                for (int v = 0; v < 8; ++v) cc[v] = -cc[v];
                bt16_st_f16_tile(smem.t, kN, 16, 0, cc, hi16, lrow);
            } else if (wave == 1) {
                bt16_f8 cc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                cc = bt16_wmma_f16(bt16_ld_row_h16(smem.t, kN, 16 + lrow, 32),
                                   bt16_ld_col_h16(smem.t, kN, 16, 16 + lrow), cc);
                #pragma unroll
                for (int v = 0; v < 8; ++v) cc[v] = -cc[v];
                bt16_st_f16_tile(smem.t, kN, 32, 16, cc, hi16, lrow);
            } else {
                bt16_f8 cc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                cc = bt16_wmma_f16(bt16_ld_row_h16(smem.t, kN, 16 + lrow, 32),
                                   bt16_ld_col_h16(smem.t, kN, 0, 16 + lrow), cc);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    cc[v] -= static_cast<float>(smem.t[(0 + 2 * v + hi16) * kN + (32 + lrow)]);
                }
                bt16_st_f16_tile(smem.t, kN, 32, 0, cc, hi16, lrow);
            }
        }
        __syncthreads();
        // Finish T20 = (M21*M10 - M20) * D0 into (2,0) (read (2,0) into regs first, then overwrite).
        if (wave == 2) {
            bt16_f8 cc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            cc = bt16_wmma_f16(bt16_ld_row_h16(smem.t, kN, 32 + lrow, 0),
                               bt16_ld_col_h16(smem.t, kN, 0, 0 + lrow), cc);
            bt16_st_f16_tile(smem.t, kN, 32, 0, cc, hi16, lrow);
        }
        // Clear upper triangle of T so T * RHS reads exact 0 above diagonal blocks.
        if (wave >= 5) {
            constexpr int ur[3] = {0, 0, 1};
            constexpr int uc[3] = {1, 2, 2};
            const int r0 = ur[wave - 5] * 16;
            const int c0 = uc[wave - 5] * 16;
            if (hi16 == 0) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) smem.t[(r0 + i) * kN + (c0 + lrow)] = static_cast<_Float16>(0.0f);
            }
        }
        __syncthreads();

        // 5. Build RHS[i][d] = beta[i] * (V[i][d] - a_i * P[i][d]) in FP32 inside smem.u.yo.y,
        //    compute power-of-2 overflow-guard scale for RHS, then Delta = T * RHS.
        float rmax_l = 0.0f;
        for (int e = tid; e < kN * kDVRows; e += 256) {
            const int i = e / kDVRows;
            const int d = e % kDVRows;
            const int t_idx = i / kRV;
            const int u_idx = i % kRV;
            float vval = 0.0f;
            if (t_idx < L) {
                vval = qkv[static_cast<size_t>(m0 + t_idx) * C_tot + vbase + (h * kRV + u_idx) * kDV + dv0 + d];
            }
            const float ai = gdp_exp2f(fminf(smem.gcum[t_idx], 0.0f) * kLog2E);
            const float rhs = smem.beta[i] * fmaf(-ai, smem.u.yo.y[e], vval);
            smem.u.yo.y[e] = rhs;
            rmax_l = fmaxf(rmax_l, fabsf(rhs));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax_l = fmaxf(rmax_l, __shfl_xor(rmax_l, off, 32));
        if (lane == 0) smem.max_red[wave] = rmax_l;
        __syncthreads();
        if (tid == 0) {
            float rmax = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) rmax = fmaxf(rmax, smem.max_red[w]);
            const int re = bt16_pow2_scale_exp(rmax);
            smem.scale_info[2] = ldexpf(1.0f, -re);
            smem.scale_info[3] = ldexpf(1.0f, re);
        }
        __syncthreads();

        const float r_inv = smem.scale_info[2];
        const float r_fwd = smem.scale_info[3];
        {
            bt16_f8 del_reg = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (wave < 3) {
                const int br = wave * 16;
                // Read RHS from FP32 smem.u.yo.y as FP16 B-fragments (col = d, k = j).
                #pragma unroll 1
                for (int kt = 0; kt <= wave; ++kt) {
                    bt16_h16 tb;
                    #pragma unroll 1
                    for (int k = 0; k < 16; ++k) {
                        tb[k] = static_cast<_Float16>(smem.u.yo.y[(kt * 16 + k) * kDVRows + lrow] * r_inv);
                    }
                    del_reg = bt16_wmma_f16(bt16_ld_row_h16(smem.t, kN, br + lrow, kt * 16), tb, del_reg);
                }
            }
            // All warps 0..2 must finish reading RHS from smem.u.yo.y and smem.t before overwrite.
            __syncthreads();
            if (wave < 3) {
                const int br = wave * 16;
                float dmax_l = 0.0f;
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const float dv_val = del_reg[v] * r_fwd;
                    smem.u.yo.y[(br + 2 * v + hi16) * kDVRows + lrow] = dv_val;
                    dmax_l = fmaxf(dmax_l, fabsf(dv_val));
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dmax_l = fmaxf(dmax_l, __shfl_xor(dmax_l, off, 32));
                if (lane == 0) smem.max_red[wave] = dmax_l;
            }
        }
        // del_reg is now dead; repurpose dead smem.t for qkc/df16 and run Q K^T cleanly.
        __builtin_amdgcn_sched_barrier(0);
        _Float16* df16 = smem.t;
        _Float16* qkc  = smem.t + kN * kDVRows;
        // 6a. Compute Q K^T (3 tiles) and write (Q K^T * Gamma) into dead smem.t -> qkc.
        if (wave >= 3 && wave < 6) {
            bt16_f8 qk_reg = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int kt = wave - 3;
            #pragma unroll 1
            for (int k16 = 0; k16 < 8; ++k16) {
                qk_reg = bt16_wmma_f16(bt16_ld_swz_h16(smem.q, lrow, k16),
                                       bt16_ld_swz_h16(smem.k, kt * 16 + lrow, k16), qk_reg);
            }
            const int j = kt * 16 + lrow;
            const float gj = smem.gcum[j / kRV];
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t_idx = 2 * v + hi16;
                float val = 0.0f;
                if (j <= t_idx * kRV + (kRV - 1)) {
                    const float c_tj = gdp_exp2f(fminf(smem.gcum[t_idx] - gj, 0.0f) * kLog2E);
                    val = qk_reg[v] * c_tj;
                }
                qkc[t_idx * kN + j] = static_cast<_Float16>(val);
            }
        }
        __syncthreads();
        if (tid == 0) {
            float dmax = 0.0f;
            #pragma unroll
            for (int w = 0; w < 3; ++w) dmax = fmaxf(dmax, smem.max_red[w]);
            const int de = bt16_pow2_scale_exp(dmax);
            smem.scale_info[2] = ldexpf(1.0f, -de);
            smem.scale_info[3] = ldexpf(1.0f, de);
        }
        __syncthreads();

        const float d_inv = smem.scale_info[2];
        const float d_fwd = smem.scale_info[3];
        for (int e = tid; e < kN * kDVRows; e += 256) {
            df16[e] = static_cast<_Float16>(smem.u.yo.y[e] * d_inv);
        }
        __syncthreads();

        // 6b. Output O[t][d] = a_t * (Q S0^T)[t][d] + d_fwd * ((Q K^T * Gamma) @ df16)[t][d]
        if (wave == 0) {
            bt16_f8 oc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll 1
            for (int kt = 0; kt < 3; ++kt) {
                oc = bt16_wmma_f16(bt16_ld_row_h16(qkc, kN, lrow, kt * 16),
                                   bt16_ld_col_h16(df16, kDVRows, kt * 16, lrow), oc);
            }
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t_idx = 2 * v + hi16;
                if (t_idx < L) {
                    const float at = gdp_exp2f(fminf(smem.gcum[t_idx], 0.0f) * kLog2E);
                    const float base_o = smem.u.yo.o[t_idx * kDVRows + lrow];
                    out_f32[(static_cast<size_t>(m0 + t_idx) * H_V + h) * kDV + dv0 + lrow] =
                        fmaf(at, base_o, oc[v] * d_fwd);
                }
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        // 7. State update in FP32 s_acc[8]:
        //    S_new = exp(G_end) * S_0 + d_fwd * (df16^T @ (diag(c_end) * K))
        //    Multiply K by c_end[j] = exp(min(G_end - G_j, 0)) <= 1.0 (NEVER divide!).
        const float g_end = smem.gcum[kC - 1];
        const float ge = gdp_exp2f(fminf(g_end, 0.0f) * kLog2E);
        #pragma unroll
        for (int v = 0; v < 8; ++v) s_acc[v] *= ge;

        bt16_f8 ds = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int dk_col = wave * 16 + lrow;
        #pragma unroll 1
        for (int kt = 0; kt < 3; ++kt) {
            bt16_h16 kb;
            #pragma unroll 1
            for (int k = 0; k < 16; ++k) {
                const int j = kt * 16 + k;
                const float c_end_j = gdp_exp2f(fminf(g_end - smem.gcum[j / kRV], 0.0f) * kLog2E);
                const float kv = static_cast<float>(smem.k[bt16_swz(j, dk_col)]);
                kb[k] = static_cast<_Float16>(kv * c_end_j);
            }
            ds = bt16_wmma_f16(bt16_ld_col_h16(df16, kDVRows, kt * 16, lrow), kb, ds);
        }
        #pragma unroll
        for (int v = 0; v < 8; ++v) s_acc[v] = fmaf(ds[v], d_fwd, s_acc[v]);
        __syncthreads();
    }

    // Write final FP32 state back to HBM.
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        state_h[(2 * v + hi16) * kDK + wave * 16 + lrow] = s_acc[v];
    }
}

}  // namespace

bool launch_gdp_wy_wmma_bt16_fp16(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    GdpWyWmmaStream_t stream) noexcept
{
#if HF_GDP_WY_WMMA_HAS_HIP
    if (!qkv_convolved || !g_f32 || !beta_f32 || !state_f32 || !out_f32) return false;
    if (M <= 0 || H_QK <= 0 || H_V <= 0 || H_QK != H_V ||
        DK != kDK || DV != kDV || num_householder != kRV) {
        return false;
    }
    const uintptr_t algn =
        reinterpret_cast<uintptr_t>(qkv_convolved) |
        reinterpret_cast<uintptr_t>(state_f32) |
        reinterpret_cast<uintptr_t>(out_f32);
    if ((algn & 15u) != 0u) return false;

    const unsigned grid = static_cast<unsigned>(H_V) * static_cast<unsigned>(kDvTiles);
    gdp_wy_wmma_bt16_fp16_kernel<<<grid, 256, 0, stream>>>(
        qkv_convolved, g_f32, beta_f32, state_f32, out_f32, M, H_V);
    return hipGetLastError() == hipSuccess;
#else
    (void)qkv_convolved; (void)g_f32; (void)beta_f32; (void)state_f32; (void)out_f32;
    (void)M; (void)H_QK; (void)H_V; (void)DK; (void)DV; (void)num_householder; (void)stream;
    return false;
#endif
}

}  // namespace gdp_wy_wmma
}  // namespace nemochonk
}  // namespace hf
