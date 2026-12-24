// ============================================================================
// W8-10 / PF-2 "GO": standalone HIP gfx1100 TU for the C* = 16 (N = 48) T-only
// 2-kernel GDP-H3 Block-WY prefill (Split-FP16-3 WMMA), Core v6
// (H_QK = H_V = 24, d_k = 128, d_v = 64, R = 3). See nemochonk_gdp_wy_wmma.cuh.
//
//   Kernel 1  gdp_wy_stage1_T_c16_kernel        grid (ceil(M/16), H_V) = 768 @ M=512, 256 thr
//             FP32 K rows (L2-norm) -> Gram A = beta_i e^{G_i-G_j} k_i.k_j (registers) ->
//             dense I+A -> closed-form 3x3 per-token D_t -> M = D A_off ->
//             3 levels of 2x2 block Schur merges (4->8->16 tokens; pairs folded into M) -> T = U D.
//             14 __syncthreads (legacy stage 1: 94). Writes ONLY FP32 T (48x48 = 9 KiB/slot).
//             LDS: 48x132 FP32 K/T union (25,344 B) + D (576 B) + G/b (384 B) = 26,304 B.
//             gfx1100 (ROCm 7.2 hipcc, -O3, VOPD off): 40 VGPR, 50 SGPR, 0/0 spills.
//
//   Kernel 2  gdp_wy_stage23_fused_wmma_c16_kernel grid (H_V * 4) = 96, 256 thr (8 warps)
//             CTA (h, s) owns d_v rows [16s, 16s+16). Warp w owns S0^T[dk 16w..16w+16][dv rows]
//             resident as one wmma_fv8_t (8 VGPR, D layout: lane l holds S0^T[16w+2k+(l>>4)][16s+(l&15)]).
//             Per chunk: (1) K -> hi/lo, Q norms, gates; (3) S0^T hi/lo B-operand
//             via 8x __shfl_xor(.,16); (5) Y = K S0^T -> (6+7) 3-step binary-tree reduction
//             into s_y_hilo; (8) U = T diag(beta) V, T Y (warps 0..2, T rows streamed from
//             the Infinity Cache) -> Delta_dec = e^{G_end-G} (U - T Y) -> s_y_hilo;
//             (12) O_inter = Q S0^T -> 3-step binary-tree reduction -> warp 0 writes e^{G_p} O_inter
//             to out_f32; (9) P = Q K^T -> (10) 3-step binary-tree reduction into warp 0;
//             (11+13) warp 0 ONLY: Gamma'.P -> s_p_hilo (private) -> O += (Gamma' P) Delta_dec
//             (9 WMMAs instead of 72 -> 285 total WMMAs, -18.1%); (14) S0^T <- e^{G_end} S0^T + K^T Delta_dec.
//             Every GEMM is Split-FP16-3 (A_hi B_hi + A_hi B_lo + A_lo B_hi, 3x v_wmma_f32_16x16x16_f16_w32).
//             Zero U/W HBM round-trip (W never materialized: W S0^T = T (K_sc S0^T);
//             Gamma'.Delta_dec = Gamma.Delta exactly).
//             LDS: K hi/lo [48][128] (24,576 B, XOR-swizzled 32 B blocks) + Y/Delta_dec hi/lo [3][2][16][16]
//                  (3,072 B) + reduction / Gamma'P hi/lo union [4][256] (4,096 B) + gates (904 B)
//                  = 32,648 B (31.9 KiB <= 32 KiB). Q and T are streamed from the Infinity Cache.
//             gfx1100 (ROCm 7.2 hipcc, -O3, VOPD off): 193 VGPR, 72 SGPR, 0/0 spills, 0 v_dual.
//             (True per-phase liveness peaks at ~90 VGPR; LLVM's allocator fragments the 8-VGPR WMMA
//              tuples across the 27 barrier/predication regions. Occupancy hints via __launch_bounds__ /
//              amdgpu_waves_per_eu do not change this in ROCm 7.2. For the 96-CTA grid (1 CTA/CU = 4
//              waves/SIMD) VGPR count does not limit occupancy.)
//
// WMMA layout (identical to hf::wmma_f16_f32_16x16x16 in exl3_sm86/mcg_codebook.cuh):
//   D = A . B^T ; A/B: lane l holds row l&15 (8 x b32 = 16 halves along K) ;
//   D: lane l holds D[2i + (l>>4)][l & 15], i = 0..7.
//
// Offline compile (0% GPU):
//   hipcc --offload-arch=gfx1100 -O3 -std=c++20 -mllvm -amdgpu-enable-vopd=0 -I nefon/include
//         -S --cuda-device-only nefon/csrc/nemochonk/nemochonk_gdp_wy_wmma.cu -o /tmp/gdp_wy_wmma.s
// ============================================================================

#include "nemochonk_gdp_wy_wmma.cuh"

#if !HF_GDP_WY_WMMA_HAS_HIP
#error "nemochonk_gdp_wy_wmma.cu must be compiled with hipcc (HIP device code)"
#endif

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hf {
namespace nemochonk {
namespace gdp_wy_wmma {
namespace {

constexpr int kC  = kChunkC;      // 16
constexpr int kN  = kStepsN;      // 48
constexpr int kDK = kDk;          // 128
constexpr int kDV = kDv;          // 64
constexpr int kRV = kR;           // 3
constexpr int kKS = kDK + 4;      // Stage-1 K row stride (floats): spreads float4 Gram reads over 8 bank groups
constexpr int kDVRows = kDvRowsPerCta;  // 16

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }

// ----------------------------------------------------------------------------
// gfx11 Wave32 WMMA helpers (same register layout as mcg_codebook.cuh)
// ----------------------------------------------------------------------------

using wmma_hv_t    = _Float16 __attribute__((ext_vector_type(16)));   // 8 VGPR
using wmma_fv8_t   = float __attribute__((ext_vector_type(8)));        // 8 VGPR
using wmma_u32x8_t = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_fv8_t wmma_f16(wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Opaque asm keeps LLVM -O3 from sinking v_wmma into divergent lane-predicated blocks.
    wmma_fv8_t res = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    asm volatile("" : "+v"(res));
    return res;
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// Split-FP16-3 tile product: C += A_hi B_hi^T + A_hi B_lo^T + A_lo B_hi^T (3 WMMAs, FP32 accumulate).
__device__ __forceinline__ wmma_fv8_t wmma_split3(wmma_hv_t ah, wmma_hv_t al, wmma_hv_t bh, wmma_hv_t bl, wmma_fv8_t c) {
    c = wmma_f16(ah, bh, c);
    c = wmma_f16(ah, bl, c);
    c = wmma_f16(al, bh, c);
    return c;
}

// Load one operand fragment: 16 halves (32 B, 16 B aligned).
__device__ __forceinline__ wmma_hv_t ld_hv(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_hv_t, v);
}

__device__ __forceinline__ uint16_t f16_bits(float x) {
    return __builtin_bit_cast(uint16_t, _Float16(x));   // RNE (v_cvt_f16_f32)
}
__device__ __forceinline__ float f16_val(uint16_t h) {
    return float(__builtin_bit_cast(_Float16, h));
}

// Scalar Split-FP16 with finite saturation at +-65504 so outlier operands (> 65504)
// never form (+inf) + (-inf) = NaN in Split-FP16-3 WMMA. Bit-identical for |x| <= 65504.
__device__ __forceinline__ void split1(float x, uint16_t& h, uint16_t& l) {
    const float xc = fminf(fmaxf(x, -kF16MaxFinite), kF16MaxFinite);
    h = f16_bits(xc);
    const float rc = fminf(fmaxf(x - f16_val(h), -kF16MaxFinite), kF16MaxFinite);
    l = f16_bits(rc);
}

// (x0, x1) -> hi = f16(x0) | f16(x1) << 16 ; lo = f16(x0 - hi0) | f16(x1 - hi1) << 16
__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    uint16_t h0, l0, h1, l1;
    split1(x0, h0, l0);
    split1(x1, h1, l1);
    hi = uint32_t(h0) | (uint32_t(h1) << 16);
    lo = uint32_t(l0) | (uint32_t(l1) << 16);
}

// 16 consecutive floats (row along K) -> (hi, lo) operand fragments.
__device__ __forceinline__ void split_hv16(const float* x, wmma_hv_t& hi, wmma_hv_t& lo) {
    wmma_u32x8_t h, l;
    for (int m = 0; m < 8; ++m) {
        uint32_t hm, lm;
        split2(x[2 * m], x[2 * m + 1], hm, lm);
        h[m] = hm;
        l[m] = lm;
    }
    hi = __builtin_bit_cast(wmma_hv_t, h);
    lo = __builtin_bit_cast(wmma_hv_t, l);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

// XOR swizzle for the [48][128] fp16 K planes: 32 B blocks (16 halves along d_k),
// physical block = (d_k / 16) ^ (j & 7) -> 2-way (instead of 16-way) bank spread on fragment loads.
__device__ __forceinline__ int k_block(int dk0, int j) { return ((dk0 >> 4) ^ (j & 7)) * 16; }

// Scheduler fence (no instruction): keeps global/LDS loads of a later phase from being hoisted above a barrier chain.
__device__ __forceinline__ void comp_fence() { asm volatile("" ::: "memory"); }

// Wait for pending LDS stores from this wave before cross-lane LDS reads within the same wave.
__device__ __forceinline__ void wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

// 3-step binary-tree reduction of a D-layout 16x16 tile (8 floats/lane) across 8 warps into warp 0.
// Uses s_red[4][256] (4,096 B). When `final_dst != nullptr`, warp 1 writes the last partial into
// `final_dst` instead of `s_red[1]` so `s_red` can be reused immediately on the next tile without
// an extra barrier. When `final_dst == nullptr && sync_after`, adds a trailing barrier before reuse.
__device__ __forceinline__ wmma_fv8_t reduce_tile_tree(
    wmma_fv8_t acc, float s_red[4][kC * kC], float* final_dst,
    bool sync_after, int warp, int l16, int hi)
{
    const int base = l16 * kC + hi;   // bijection (l16, hi, k) -> 0..255
    // Step 1 (8 -> 4): warps 4..7 store into slots 0..3.
    if (warp >= 4) {
        float* dst = s_red[warp - 4] + base;
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[2 * k] = acc[k];
    }
    __syncthreads();
    // Step 2 (4 -> 2): warps 0..3 add their own slot; warps 2..3 write back to slots 2..3.
    if (warp < 4) {
        const float* src = s_red[warp] + base;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += src[2 * k];
        if (warp >= 2) {
            float* dst = s_red[warp] + base;
#pragma unroll
            for (int k = 0; k < 8; ++k) dst[2 * k] = acc[k];
        }
    }
    __syncthreads();
    // Step 3 (2 -> 1): warps 0..1 add slot warp+2; warp 1 writes final slot.
    float* last_slot = (final_dst != nullptr) ? final_dst : s_red[1];
    if (warp < 2) {
        const float* src = s_red[warp + 2] + base;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += src[2 * k];
        if (warp == 1) {
            float* dst = last_slot + base;
#pragma unroll
            for (int k = 0; k < 8; ++k) dst[2 * k] = acc[k];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float* src = last_slot + base;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += src[2 * k];
    }
    if (final_dst == nullptr && sync_after) {
        __syncthreads();
    }
    return acc;
}

// Pack resident S0^T D-layout register tile into (hi, lo) B-operand fragments via lane^16 shuffle.
__device__ __forceinline__ void pack_s0t_to_b(
    const wmma_fv8_t& S0T, int hi, wmma_hv_t& b_hi, wmma_hv_t& b_lo)
{
    wmma_u32x8_t bh, bl;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        uint32_t ph, pl;
        split2(S0T[m], 0.0f, ph, pl);
        const uint32_t own    = (ph << 16) | (pl & 0xFFFFu);   // (hi_own << 16) | lo_own
        const uint32_t other  = __shfl_xor(own, 16, 32);
        const uint32_t even_v = hi ? other : own;
        const uint32_t odd_v  = hi ? own   : other;
        bh[m] = (even_v >> 16) | (odd_v & 0xFFFF0000u);        // hi_even | (hi_odd << 16)
        bl[m] = (even_v & 0x0000FFFFu) | (odd_v << 16);        // lo_even | (lo_odd << 16)
    }
    b_hi = __builtin_bit_cast(wmma_hv_t, bh);
    b_lo = __builtin_bit_cast(wmma_hv_t, bl);
}

// ============================================================================
// Kernel 1: Stage-1 T (FP32, exact), one CTA per (chunk, head)
// ============================================================================

__global__ __launch_bounds__(kBlockThreads, 2)
void gdp_wy_stage1_T_c16_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    float* __restrict__ T_scratch,
    int M, int H_QK, int H_V, int num_chunks)
{
    const int c_idx = static_cast<int>(blockIdx.x);
    const int h     = static_cast<int>(blockIdx.y);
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

    __shared__ alignas(16) float s_mem[kN * kKS];   // 25,344 B: K rows [48][132] (phase 1), then dense T [48][48] (phase 2)
    __shared__ float s_D[kC][9];                    //    576 B: closed-form 3x3 per-token diagonal inverses (row-major 3x3)
    __shared__ float s_G[kN];                       //    192 B
    __shared__ float s_b[kN];                       //    192 B  (total 26,304 B = 25.7 KiB)
    float* s_T = s_mem;                             // dense 48x48 after the Gram phase

    // Phase 1a: cumulative log-decay G[j] (thread 0, 16 tokens) and beta[j].
    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < L; ++t) {
            acc += g_f32[size_t(m0 + t) * size_t(H_V) + size_t(h)];
            s_G[t * kRV + 0] = acc;
            s_G[t * kRV + 1] = acc;
            s_G[t * kRV + 2] = acc;
        }
        for (int j = n_cur; j < kN; ++j) s_G[j] = acc;
    }
    if (tid < kN) {
        const int j = tid;
        s_b[tid] = (j < n_cur) ? beta_f32[(size_t(m0 + j / kRV) * size_t(H_V) + size_t(h)) * kRV + size_t(j % kRV)] : 0.0f;
    }

    // Phase 1b: L2-normalized K rows [48][128] (warp per row, 6 rows per warp; float4 x 32 lanes = 512 B per row).
    {
        const float* base = qkv + size_t(m0) * qkv_dim + q_dim + size_t(h_qk) * kRV * kDK;
        for (int r = 0; r < 6; ++r) {
            const int j = warp * 6 + r;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (j < n_cur) {
                const float* src = base + size_t(j / kRV) * qkv_dim + size_t(j % kRV) * kDK + 4 * lane;
                v = *reinterpret_cast<const float4*>(src);
            }
            const float sq = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
            const float inv = rsqrtf(sq + kNormEps);
            *reinterpret_cast<float4*>(&s_mem[j * kKS + 4 * lane]) =
                make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    }
    __syncthreads();

    // Phase 2: Gram / A entries held in registers (<= 5 per thread), K region is dead afterwards.
    //   pair idx = i(i-1)/2 + j (j < i):  i = floor((1 + sqrt(1 + 8 idx)) / 2),  j = idx - i(i-1)/2
    constexpr int kPairs = kN * (kN - 1) / 2;        // 1,128
    constexpr int kPerThread = (kPairs + kBlockThreads - 1) / kBlockThreads;   // 5
    float a_val[kPerThread];
    int   a_idx[kPerThread];
    for (int r = 0; r < kPerThread; ++r) {
        const int idx = tid + r * kBlockThreads;
        a_idx[r] = idx;
        a_val[r] = 0.0f;
        if (idx < kPairs) {
            int i, j;
            tri_strict_lower_idx(idx, i, j);
            const float4* ki = reinterpret_cast<const float4*>(&s_mem[i * kKS]);
            const float4* kj = reinterpret_cast<const float4*>(&s_mem[j * kKS]);
            float dot = 0.0f;
            for (int d4 = 0; d4 < kDK / 4; ++d4) {
                const float4 a = ki[d4];
                const float4 b = kj[d4];
                dot = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, dot))));
            }
            a_val[r] = s_b[i] * __expf(s_G[i] - s_G[j]) * dot;   // padding rows have beta = 0
        }
    }
    __syncthreads();

    // Phase 3: dense I + A into s_T.
    for (int e = tid; e < kN * kN; e += kBlockThreads) {
        const int i = e / kN;
        const int j = e - i * kN;
        s_T[e] = (i == j) ? 1.0f : 0.0f;
    }
    for (int r = 0; r < kPerThread; ++r) {
        const int idx = a_idx[r];
        if (idx < kPairs) {
            int i, j;
            tri_strict_lower_idx(idx, i, j);
            s_T[i * kN + j] = a_val[r];
        }
    }
    __syncthreads();

    // Phase 4: closed-form 3x3 per-token diagonal block inverses
    //   [[1,0,0],[-a10,1,0],[a21 a10 - a20, -a21, 1]]
    if (tid < kC) {
        const int b = tid * kRV;
        const float a10 = s_T[(b + 1) * kN + b];
        const float a20 = s_T[(b + 2) * kN + b];
        const float a21 = s_T[(b + 2) * kN + b + 1];
        float* d = s_D[tid];
        d[0] = 1.0f; d[1] = 0.0f; d[2] = 0.0f;
        d[3] = -a10; d[4] = 1.0f; d[5] = 0.0f;
        d[6] = fmaf(a21, a10, -a20); d[7] = -a21; d[8] = 1.0f;
    }
    __syncthreads();

    // Phase 5: M = D A_off over 3x3 token blocks (t > s); level-1 pairs (t odd, s = t-1) are written as -M (= width-2 merge).
    //   Even-t adjacent blocks (e.g. (2,1), (4,3), (8,7)) belong to width-4/8/16 merges and MUST stay +M!
    //   block b = t(t-1)/2 + s, entry e = 9 b + 3 r + c ;  120 blocks x 9 = 1,080 entries.
    {
        constexpr int kBlocks = kC * (kC - 1) / 2;                       // 120
        constexpr int kEntries = kBlocks * 9;                            // 1,080
        constexpr int kPerThr = (kEntries + kBlockThreads - 1) / kBlockThreads;   // 5
        float m_val[kPerThr];
        for (int r = 0; r < kPerThr; ++r) {
            const int e = tid + r * kBlockThreads;
            m_val[r] = 0.0f;
            if (e < kEntries) {
                const int b  = e / 9;
                int t, s;
                tri_strict_lower_idx(b, t, s);
                const int rr = (e % 9) / 3;
                const int cc = e % 3;
                const float* d = s_D[t];
                const float* arow = s_T + size_t(t * kRV) * kN + size_t(s * kRV + cc);
                float acc = 0.0f;
                for (int m = 0; m < kRV; ++m) acc = fmaf(d[rr * 3 + m], arow[m * kN], acc);
                m_val[r] = (s == t - 1 && (t & 1) != 0) ? -acc : acc;
            }
        }
        __syncthreads();
        for (int r = 0; r < kPerThr; ++r) {
            const int e = tid + r * kBlockThreads;
            if (e < kEntries) {
                const int b  = e / 9;
                int t, s;
                tri_strict_lower_idx(b, t, s);
                const int rr = (e % 9) / 3;
                const int cc = e % 3;
                s_T[size_t(t * kRV + rr) * kN + size_t(s * kRV + cc)] = m_val[r];
            }
        }
        if (tid < kC) {
            const int b = tid * kRV;
            s_T[(b + 1) * kN + b]     = 0.0f;
            s_T[(b + 2) * kN + b]     = 0.0f;
            s_T[(b + 2) * kN + b + 1] = 0.0f;
        }
        __syncthreads();
    }

    // Phase 6: 2x2 block Schur merges over token ranges [p, q), q - p = 4, 8, 16.
    //   P[i][j] = sum_{m in [3p,3mid)} M[i][m] U[m][j]   (scratch: s_T[3p + r][3mid + c], disjoint strictly-upper blocks per merge)
    //   U[i][j] = -sum_{m in [3mid,3q)} U[i][m] P[m][j] (overwrites M_RL)
    for (int width = 4; width <= kC; width <<= 1) {
        const int n_merge = kC / width;
        const int rows = 3 * width / 2;                       // rows of P per merge
        const int cols = 3 * width / 2;                       // cols of P per merge
        const int total = n_merge * rows * cols;
        for (int e = tid; e < total; e += kBlockThreads) {
            const int mg  = e / (rows * cols);
            const int rc  = e - mg * rows * cols;
            const int r   = rc / cols;
            const int c   = rc - r * cols;
            const int p   = mg * width;
            const int mid  = p + width / 2;
            const int i    = 3 * mid + r;
            const int j    = 3 * p + c;
            float acc = 0.0f;
            for (int m = 3 * p; m < 3 * mid; ++m) acc = fmaf(s_T[size_t(i) * kN + size_t(m)], s_T[size_t(m) * kN + size_t(j)], acc);
            s_T[size_t(3 * p + r) * kN + size_t(3 * mid + c)] = acc;
        }
        __syncthreads();
        for (int e = tid; e < total; e += kBlockThreads) {
            const int mg  = e / (rows * cols);
            const int rc  = e - mg * rows * cols;
            const int r   = rc / cols;
            const int c   = rc - r * cols;
            const int p   = mg * width;
            const int mid  = p + width / 2;
            const int i    = 3 * mid + r;
            const int j    = 3 * p + c;
            float acc = 0.0f;
            for (int m = 3 * mid; m < 3 * (p + width); ++m) {
                acc = fmaf(s_T[size_t(i) * kN + size_t(m)], s_T[size_t(3 * p + (m - 3 * mid)) * kN + size_t(3 * mid + c)], acc);
            }
            s_T[size_t(i) * kN + size_t(j)] = -acc;
        }
        __syncthreads();
        if (width < kC) {
            // Clear strictly-upper scratch before the next Schur level reads U_L / U_R.
            for (int e = tid; e < total; e += kBlockThreads) {
                const int mg  = e / (rows * cols);
                const int rc  = e - mg * rows * cols;
                const int r   = rc / cols;
                const int c   = rc - r * cols;
                const int p   = mg * width;
                const int mid = p + width / 2;
                s_T[size_t(3 * p + r) * kN + size_t(3 * mid + c)] = 0.0f;
            }
            __syncthreads();
        }
    }

    // Phase 7: T = U D (block-diagonal D on the right); diagonal blocks become D_t.
    {
        constexpr int kBlocksT = kC * (kC + 1) / 2;                      // 136
        constexpr int kEntries = kBlocksT * 9;                           // 1,224
        constexpr int kPerThr = (kEntries + kBlockThreads - 1) / kBlockThreads;   // 5
        float t_val[kPerThr];
        for (int r = 0; r < kPerThr; ++r) {
            const int e = tid + r * kBlockThreads;
            t_val[r] = 0.0f;
            if (e < kEntries) {
                const int b  = e / 9;
                int t, s;
                tri_lower_idx(b, t, s);   // b = t(t+1)/2 + s  (0 <= s <= t)
                const int rr = (e % 9) / 3;
                const int cc = e % 3;
                const float* urow = s_T + size_t(t * kRV + rr) * kN + size_t(s * kRV);
                const float* d = s_D[s];
                float acc = 0.0f;
                for (int m = 0; m < kRV; ++m) acc = fmaf(urow[m], d[m * 3 + cc], acc);
                t_val[r] = acc;
            }
        }
        __syncthreads();
        for (int r = 0; r < kPerThr; ++r) {
            const int e = tid + r * kBlockThreads;
            if (e < kEntries) {
                const int b  = e / 9;
                int t, s;
                tri_lower_idx(b, t, s);
                const int rr = (e % 9) / 3;
                const int cc = e % 3;
                s_T[size_t(t * kRV + rr) * kN + size_t(s * kRV + cc)] = t_val[r];
            }
        }
        __syncthreads();
    }

    // Phase 8: write the dense FP32 48x48 T (masking strictly-upper Phase-6 scratch to 0) to slot (chunk, head).
    {
        float* dst = T_scratch + (size_t(c_idx) * size_t(H_V) + size_t(h)) * (size_t(kN) * kN);
        for (int i = tid; i < (kN * kN) / 4; i += kBlockThreads) {
            float4 v = reinterpret_cast<const float4*>(s_T)[i];
            const int row = (4 * i) / kN;
            const int col = (4 * i) - row * kN;
            if (col + 0 > row) v.x = 0.0f;
            if (col + 1 > row) v.y = 0.0f;
            if (col + 2 > row) v.z = 0.0f;
            if (col + 3 > row) v.w = 0.0f;
            reinterpret_cast<float4*>(dst)[i] = v;
        }
    }
}

// ============================================================================
// Kernel 2: fused Stage 2+3, one CTA per (head, 16-row d_v tile)
// ============================================================================

// Lanes 0..15 of the warp load rows Q[l16][16w .. 16w+16] of the chunk (lanes 16..31 duplicate).
// 16 B global load -> 4 floats scaled by `sc`, split into hi/lo pair words [2i], [2i+1] of an operand fragment.
__device__ __forceinline__ void load4_split(const float* src, float sc, int i, wmma_u32x8_t& hi, wmma_u32x8_t& lo) {
    const float4 v = *reinterpret_cast<const float4*>(src);
    uint32_t h0, l0, h1, l1;
    split2(v.x * sc, v.y * sc, h0, l0);
    split2(v.z * sc, v.w * sc, h1, l1);
    hi[2 * i] = h0; lo[2 * i] = l0;
    hi[2 * i + 1] = h1; lo[2 * i + 1] = l1;
}
// Lanes 0..15 of the warp load Q[l16][16w .. 16w+16] (normalized, x 1/sqrt(d_k)); lanes 16..31 duplicate. Rows >= L are zero.
__device__ __forceinline__ void load_q_row16(const float* qkv, size_t qkv_dim, size_t q_off, int m0, int L, int dk0,
                                              int l16, float qinv, wmma_hv_t& q_hi, wmma_hv_t& q_lo) {
    wmma_u32x8_t h, l;
    if (l16 < L) {
        const float* src = qkv + size_t(m0 + l16) * qkv_dim + q_off + size_t(dk0);
        for (int i = 0; i < 4; ++i) load4_split(src + 4 * i, qinv, i, h, l);
    } else {
        for (int i = 0; i < 8; ++i) { h[i] = 0u; l[i] = 0u; }
    }
    q_hi = __builtin_bit_cast(wmma_hv_t, h);
    q_lo = __builtin_bit_cast(wmma_hv_t, l);
}


__global__ __launch_bounds__(kBlockThreads, 2)
void gdp_wy_stage23_fused_wmma_c16_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    const float* __restrict__ T_scratch,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int M, int H_QK, int H_V, int num_chunks)
{
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int s = static_cast<int>(blockIdx.x) & 3;
    if (h >= H_V) return;
    const int dv0  = s * kDVRows;
    const int h_qk = (h * H_QK) / H_V;
    const size_t q_dim   = size_t(H_QK) * kDK;
    const size_t k_dim   = size_t(H_QK) * kRV * kDK;
    const size_t qkv_dim = q_dim + k_dim + size_t(H_V) * kRV * kDV;
    const size_t q_off   = size_t(h_qk) * kDK;
    const size_t k_off   = q_dim + size_t(h_qk) * kRV * kDK;
    const size_t v_off   = q_dim + k_dim + size_t(h) * kRV * kDV + size_t(dv0);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;        // D-layout row parity; lanes 16..31 mirror lanes 0..15 for operands

    __shared__ alignas(16) _Float16 s_k_hi[kN][kDK];          // 12,288 B  K = hi + lo, XOR-swizzled 32 B blocks
    __shared__ alignas(16) _Float16 s_k_lo[kN][kDK];          // 12,288 B
    __shared__ alignas(16) _Float16 s_y_hilo[3][2][kC][kC];   //  3,072 B  Y / Delta_dec^T: [jt][0=hi,1=lo][dv][j]
    __shared__ alignas(16) float    s_red[4][kC * kC];        //  4,096 B  binary-tree scratch (s_red[0..2] aliases s_p_hilo)
    __shared__ float s_G[kN], s_b[kN], s_bg[kN], s_c[kN];     //    768 B
    __shared__ float s_egp[kC];                               //     64 B
    __shared__ float s_qinv[kC];                              //     64 B
    __shared__ float s_gend, s_ge;                            //      8 B  (total 32,648 B = 31.88 KiB <= 32 KiB)

    const _Float16* k_hi = reinterpret_cast<const _Float16*>(&s_k_hi[0][0]);
    const _Float16* k_lo = reinterpret_cast<const _Float16*>(&s_k_lo[0][0]);
    _Float16* p_hilo = reinterpret_cast<_Float16*>(&s_red[0][0]);   // [3][2][16][16] = 3,072 B inside s_red[0..2]

    // Resident S0^T tile: lane l holds S0^T[dk = 16w + 2k + hi][dv = dv0 + l16] (D layout, col = d_v).
    // state_f32 layout is [H_V][DV][DK], so dk advances by +2*k (NOT +2*k*kDK!).
    float* st = state_f32 + (size_t(h) * kDV + size_t(dv0) + size_t(l16)) * kDK + size_t(16 * warp + hi);
    wmma_fv8_t S0T;
    for (int k = 0; k < 8; ++k) S0T[k] = st[2 * k];

    for (int c_idx = 0; c_idx < num_chunks; ++c_idx) {
        const int m0    = c_idx * kC;
        const int L     = imin(kC, M - m0);
        const int n_cur = L * kRV;

        // (1) gates (G by thread 0, beta by 48 threads), L2-normalized K rows -> hi/lo (warp per row, 6 per warp), Q norms.
        if (tid == 0) {
            float acc = 0.0f;
            for (int t = 0; t < L; ++t) {
                acc += g_f32[size_t(m0 + t) * size_t(H_V) + size_t(h)];
                s_G[t * kRV + 0] = acc;
                s_G[t * kRV + 1] = acc;
                s_G[t * kRV + 2] = acc;
            }
            for (int j = n_cur; j < kN; ++j) s_G[j] = acc;
            s_gend = acc;
        }
        if (tid < kN) {
            const int j = tid;
            s_b[tid] = (j < n_cur) ? beta_f32[(size_t(m0 + j / kRV) * size_t(H_V) + size_t(h)) * kRV + size_t(j % kRV)] : 0.0f;
        }
#pragma unroll 1
        for (int r = 0; r < 6; ++r) {
            const int j = warp * 6 + r;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (j < n_cur) {
                v = *reinterpret_cast<const float4*>(qkv + size_t(m0 + j / kRV) * qkv_dim + k_off + size_t(j % kRV) * kDK + 4 * lane);
            }
            const float inv = rsqrtf(warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)))) + kNormEps);
            const int off = j * kDK + k_block(4 * lane, j) + 4 * (lane & 3);
            uint32_t vh, vl;
            split2(v.x * inv, v.y * inv, vh, vl);
            *reinterpret_cast<uint32_t*>(&s_k_hi[0][0] + off)     = vh;
            *reinterpret_cast<uint32_t*>(&s_k_lo[0][0] + off)     = vl;
            split2(v.z * inv, v.w * inv, vh, vl);
            *reinterpret_cast<uint32_t*>(&s_k_hi[0][0] + off + 2) = vh;
            *reinterpret_cast<uint32_t*>(&s_k_lo[0][0] + off + 2) = vl;
        }
#pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            const int t = warp * 2 + r;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < L) v = *reinterpret_cast<const float4*>(qkv + size_t(m0 + t) * qkv_dim + q_off + 4 * lane);
            const float inv = rsqrtf(warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)))) + kNormEps);
            if (lane == 0) s_qinv[t] = (t < L) ? inv * kInvSqrtDk : 0.0f;
        }
        __syncthreads();

        // (2) per-token scalars: bg = beta e^G, c = e^{G_end - G}, e^{G_{3t+2}}, e^{G_end}.
        if (tid < kN) {
            s_bg[tid] = s_b[tid] * __expf(fminf(s_G[tid], 0.0f));
            s_c[tid]  = __expf(fminf(s_gend - s_G[tid], 0.0f));
        }
        if (tid < kC) s_egp[tid] = __expf(fminf(s_G[tid * kRV + kRV - 1], 0.0f));
        if (tid == 0) s_ge = __expf(fminf(s_gend, 0.0f));

        // (3) S0^T hi/lo B-operand for d_k contractions.
        wmma_hv_t s0_hi, s0_lo;
        pack_s0t_to_b(S0T, hi, s0_hi, s0_lo);
        __syncthreads();   // s_bg, s_c, s_egp, s_ge ready

        // (5) Y = K S0^T (rows scaled by beta e^G afterwards), contracted over this warp's d_k tile.
        wmma_fv8_t acc_y[3];
#pragma unroll
        for (int jt = 0; jt < 3; ++jt) {
            for (int k = 0; k < 8; ++k) acc_y[jt][k] = 0.0f;
            comp_fence();
            const int j = 16 * jt + l16;
            const int off = j * kDK + k_block(16 * warp, j);
            const wmma_hv_t ah = ld_hv(k_hi + off);
            const wmma_hv_t al = ld_hv(k_lo + off);
            acc_y[jt] = wmma_split3(ah, al, s0_hi, s0_lo, acc_y[jt]);
        }
        for (int jt = 0; jt < 3; ++jt) {
            for (int k = 0; k < 8; ++k) acc_y[jt][k] *= s_bg[16 * jt + 2 * k + hi];
        }

        // (6+7) 3-step binary-tree reduction per jt tile using s_red[4][256] + s_y_hilo[jt] as final slot
        //       (zero pre-zero barrier, zero WAR race, zero alias). Warp 0 writes Y^T hi/lo directly.
#pragma unroll 1
        for (int jt = 0; jt < 3; ++jt) {
            float* y_tmp = reinterpret_cast<float*>(&s_y_hilo[jt][0][0][0]);
            const wmma_fv8_t ysum = reduce_tile_tree(acc_y[jt], s_red, y_tmp, false, warp, l16, hi);
            if (warp == 0) {
                wave_lds_fence();   // ensure warp 0 finished reading y_tmp before overwriting with hi/lo
                _Float16* yh_dst = &s_y_hilo[jt][0][0][0];
                _Float16* yl_dst = &s_y_hilo[jt][1][0][0];
                for (int k = 0; k < 8; ++k) {
                    uint16_t yh, yl;
                    split1(ysum[k], yh, yl);
                    const int e = l16 * kC + 2 * k + hi;
                    yh_dst[e] = __builtin_bit_cast(_Float16, yh);
                    yl_dst[e] = __builtin_bit_cast(_Float16, yl);
                }
            }
        }
        __syncthreads();   // s_y_hilo[0..2] ready as Y^T hi/lo

        // (8) U = T diag(beta) V and T Y (warps 0..2 = T row tile i; T rows streamed from the Infinity Cache);
        //     Delta[i][dv] = (U - T Y)[i][dv] (un-decayed so Gamma[t][j] = e^{G_{3t+2} - G_j} stays in (0, 1]!).
        wmma_fv8_t delta_tile;
        if (warp < 3) {
            const int w = warp;
            const float* Trow = T_scratch + (size_t(c_idx) * size_t(H_V) + size_t(h)) * size_t(kN * kN) + size_t(16 * w + l16) * kN;
            const float* Vcol = qkv + size_t(m0) * qkv_dim + v_off + size_t(l16);
            wmma_fv8_t acc_u, acc_ty;
            for (int k = 0; k < 8; ++k) { acc_u[k] = 0.0f; acc_ty[k] = 0.0f; }
#pragma unroll 1
            for (int jt = 0; jt <= w; ++jt) {          // U = T diag(beta) V
                comp_fence();
                wmma_u32x8_t th, tl, vh, vl;
                for (int i = 0; i < 4; ++i) load4_split(Trow + 16 * jt + 4 * i, 1.0f, i, th, tl);
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int j0 = 16 * jt + 2 * m, j1 = j0 + 1;
                    float x0 = 0.0f, x1 = 0.0f;
                    if (j1 < n_cur) {
                        x0 = Vcol[size_t(j0 / kRV) * qkv_dim + size_t(j0 % kRV) * kDV] * s_b[j0];
                        x1 = Vcol[size_t(j1 / kRV) * qkv_dim + size_t(j1 % kRV) * kDV] * s_b[j1];
                    } else if (j0 < n_cur) {
                        x0 = Vcol[size_t(j0 / kRV) * qkv_dim + size_t(j0 % kRV) * kDV] * s_b[j0];
                    }
                    uint32_t hm, lm;
                    split2(x0, x1, hm, lm);
                    vh[m] = hm;
                    vl[m] = lm;
                }
                acc_u = wmma_split3(__builtin_bit_cast(wmma_hv_t, th), __builtin_bit_cast(wmma_hv_t, tl),
                                    __builtin_bit_cast(wmma_hv_t, vh), __builtin_bit_cast(wmma_hv_t, vl), acc_u);
            }
#pragma unroll 1
            for (int jt = 0; jt <= w; ++jt) {          // T Y
                comp_fence();
                wmma_u32x8_t th, tl;
                for (int i = 0; i < 4; ++i) load4_split(Trow + 16 * jt + 4 * i, 1.0f, i, th, tl);
                const wmma_hv_t yh = ld_hv(&s_y_hilo[jt][0][l16][0]);
                const wmma_hv_t yl = ld_hv(&s_y_hilo[jt][1][l16][0]);
                acc_ty = wmma_split3(__builtin_bit_cast(wmma_hv_t, th), __builtin_bit_cast(wmma_hv_t, tl), yh, yl, acc_ty);
            }
            for (int k = 0; k < 8; ++k) delta_tile[k] = acc_u[k] - acc_ty[k];
        }
        __syncthreads();   // every warp is done reading s_y_hilo as Y
        if (warp < 3) {
            const int w = warp;
            _Float16* yh_dst = &s_y_hilo[w][0][0][0];
            _Float16* yl_dst = &s_y_hilo[w][1][0][0];
            for (int k = 0; k < 8; ++k) {
                uint16_t yh, yl;
                split1(delta_tile[k], yh, yl);
                const int e = l16 * kC + 2 * k + hi;
                yh_dst[e] = __builtin_bit_cast(_Float16, yh);
                yl_dst[e] = __builtin_bit_cast(_Float16, yl);
            }
        }
        __syncthreads();   // s_y_hilo[0..2] ready as Delta^T hi/lo

        // (12) O_inter = Q S0^T (moved before Step 9 so all 4,096 B of s_red are free for a 3-barrier binary tree!).
        //      Q is loaded once per chunk here and reused directly in Step 9.
        comp_fence();
        wmma_hv_t q_hi, q_lo;
        load_q_row16(qkv, qkv_dim, q_off, m0, L, 16 * warp, l16, s_qinv[l16], q_hi, q_lo);
        wmma_hv_t s0h, s0l;
        pack_s0t_to_b(S0T, hi, s0h, s0l);
        wmma_fv8_t acc_oi;
        for (int k = 0; k < 8; ++k) acc_oi[k] = 0.0f;
        acc_oi = wmma_split3(q_hi, q_lo, s0h, s0l, acc_oi);
        acc_oi = reduce_tile_tree(acc_oi, s_red, nullptr, false, warp, l16, hi);
        if (warp == 0) {
            float* out = out_f32 + (size_t(m0) * size_t(H_V) + size_t(h)) * kDV + size_t(dv0 + l16);
            for (int k = 0; k < 8; ++k) {
                const int t = 2 * k + hi;
                if (t < L) out[size_t(t) * size_t(H_V) * kDV] = s_egp[t] * acc_oi[k];
            }
        }

        // (9) P = Q K^T (overlapped with warp 0's out_f32 write; does not touch s_red).
        comp_fence();
        wmma_fv8_t acc_p[3];
#pragma unroll
        for (int jt = 0; jt < 3; ++jt) {
            for (int k = 0; k < 8; ++k) acc_p[jt][k] = 0.0f;
            comp_fence();
            const int j = 16 * jt + l16;
            const int off = j * kDK + k_block(16 * warp, j);
            const wmma_hv_t kh = ld_hv(k_hi + off);
            const wmma_hv_t kl = ld_hv(k_lo + off);
            acc_p[jt] = wmma_split3(q_hi, q_lo, kh, kl, acc_p[jt]);
        }
        __syncthreads();   // ensure warp 0 finished reading s_red[1] from Step (12) before Step (10)

        // (10) 3-step binary-tree reduction of P[t][j] per jt tile into warp 0 registers (zero alias!).
#pragma unroll 1
        for (int jt = 0; jt < 3; ++jt) {
            acc_p[jt] = reduce_tile_tree(acc_p[jt], s_red, nullptr, jt < 2, warp, l16, hi);
        }

        // (11+13) R12-4: WARP 0 ONLY computes Gamma . P -> s_p_hilo (private, no barrier needed)
        //         using exact causal cocycle Gamma[t][j] = exp(G_{3t+2} - G_j) in (0, 1] (NEVER
        //         exp(G_{3t+2} - G_end), which overflows FP16/FP32 -> NaN on fast-decay heads!),
        //         and O_intra = (Gamma P) Delta (9 WMMAs instead of 72 -> 285 total, -18.1%).
        //         Warps 1..7 do not touch s_red / p_hilo until Step (12) of the next chunk.
        if (warp == 0) {
            wave_lds_fence();   // ensure warp 0 finished reading s_red[1] from Step (10) jt=2 before overwriting p_hilo
            for (int jt = 0; jt < 3; ++jt) {
                _Float16* ph_dst = p_hilo + jt * (2 * kC * kC);
                _Float16* pl_dst = ph_dst + (kC * kC);
                const int j = 16 * jt + l16;
                const float g_j = s_G[j];
                for (int k = 0; k < 8; ++k) {
                    const int t = 2 * k + hi;
                    const float p = (j <= t * kRV + kRV - 1)
                        ? acc_p[jt][k] * __expf(fminf(s_G[t * kRV + kRV - 1] - g_j, 0.0f))
                        : 0.0f;
                    uint16_t ph, pl;
                    split1(p, ph, pl);
                    ph_dst[t * kC + l16] = __builtin_bit_cast(_Float16, ph);
                    pl_dst[t * kC + l16] = __builtin_bit_cast(_Float16, pl);
                }
            }
            wave_lds_fence();   // cross-lane visibility inside warp 0 before ld_hv reads transposed rows
            wmma_fv8_t acc_o;
            for (int k = 0; k < 8; ++k) acc_o[k] = 0.0f;
#pragma unroll 1
            for (int jt = 0; jt < 3; ++jt) {
                const _Float16* ph_src = p_hilo + jt * (2 * kC * kC);
                const _Float16* pl_src = ph_src + (kC * kC);
                const wmma_hv_t ph = ld_hv(ph_src + l16 * kC);
                const wmma_hv_t pl = ld_hv(pl_src + l16 * kC);
                const wmma_hv_t dh = ld_hv(&s_y_hilo[jt][0][l16][0]);
                const wmma_hv_t dl = ld_hv(&s_y_hilo[jt][1][l16][0]);
                acc_o = wmma_split3(ph, pl, dh, dl, acc_o);
            }
            float* out = out_f32 + (size_t(m0) * size_t(H_V) + size_t(h)) * kDV + size_t(dv0 + l16);
            for (int k = 0; k < 8; ++k) {
                const int t = 2 * k + hi;
                if (t < L) out[size_t(t) * size_t(H_V) * kDV] += acc_o[k];
            }
        }

        // (14) S0^T <- e^{G_end} S0^T + (K^T diag(c_dec)) Delta: A = (diag(c_dec) K)^T, B = Delta^T.
        //      Applying c_dec[j] = e^{G_end - G_j} in (0, 1] here keeps BOTH Step (11) and Step (14)
        //      unconditionally overflow-free and subnormal-free with zero extra LDS or barriers.
        comp_fence();
        for (int k = 0; k < 8; ++k) S0T[k] *= s_ge;
#pragma unroll 1
        for (int jt = 0; jt < 3; ++jt) {
            wmma_u32x8_t kh, kl;
            const int jb = 16 * jt;
            const wmma_hv_t bh = ld_hv(&s_y_hilo[jt][0][l16][0]);
            const wmma_hv_t bl = ld_hv(&s_y_hilo[jt][1][l16][0]);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int j0 = jb + 2 * m, j1 = j0 + 1;
                const unsigned short* kh0 = reinterpret_cast<const unsigned short*>(k_hi + j0 * kDK + k_block(16 * warp, j0) + l16);
                const unsigned short* kh1 = reinterpret_cast<const unsigned short*>(k_hi + j1 * kDK + k_block(16 * warp, j1) + l16);
                const unsigned short* kl0 = reinterpret_cast<const unsigned short*>(k_lo + j0 * kDK + k_block(16 * warp, j0) + l16);
                const unsigned short* kl1 = reinterpret_cast<const unsigned short*>(k_lo + j1 * kDK + k_block(16 * warp, j1) + l16);
                const float k0 = (f16_val(*kh0) + f16_val(*kl0)) * s_c[j0];
                const float k1 = (f16_val(*kh1) + f16_val(*kl1)) * s_c[j1];
                uint32_t hm, lm;
                split2(k0, k1, hm, lm);
                kh[m] = hm;
                kl[m] = lm;
            }
            S0T = wmma_split3(__builtin_bit_cast(wmma_hv_t, kh), __builtin_bit_cast(wmma_hv_t, kl), bh, bl, S0T);
        }
        __syncthreads();   // s_k / s_y_hilo / s_red / gates are overwritten by the next chunk
    }

    for (int k = 0; k < 8; ++k) st[2 * k] = S0T[k];
}

}  // namespace

// ============================================================================
// Launchers
// ============================================================================

namespace {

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

}  // namespace

bool launch_gdp_wy_stage1_T(const GdpWyWmmaArgs& args, GdpWyWmmaStream_t stream) noexcept {
    size_t need = 0;
    if (!validate_args(args, need)) return false;
    const unsigned nc = static_cast<unsigned>(gdp_wy_wmma_num_chunks(args.M));
    const dim3 grid(nc, static_cast<unsigned>(args.H_V), 1u);
    gdp_wy_stage1_T_c16_kernel<<<grid, kBlockThreads, 0, stream>>>(
        args.qkv_convolved, args.g_f32, args.beta_f32, args.T_scratch, args.M, args.H_QK, args.H_V, static_cast<int>(nc));
    return hipGetLastError() == hipSuccess;
}

bool launch_gdp_wy_stage23_fused_wmma(const GdpWyWmmaArgs& args, GdpWyWmmaStream_t stream) noexcept {
    size_t need = 0;
    if (!validate_args(args, need)) return false;
    const unsigned nc = static_cast<unsigned>(gdp_wy_wmma_num_chunks(args.M));
    const dim3 grid(static_cast<unsigned>(args.H_V) * static_cast<unsigned>(kDvTiles), 1u, 1u);
    gdp_wy_stage23_fused_wmma_c16_kernel<<<grid, kBlockThreads, 0, stream>>>(
        args.qkv_convolved, args.g_f32, args.beta_f32, args.T_scratch, args.state_f32, args.out_f32,
        args.M, args.H_QK, args.H_V, static_cast<int>(nc));
    return hipGetLastError() == hipSuccess;
}

}  // namespace gdp_wy_wmma
}  // namespace nemochonk
}  // namespace hf
