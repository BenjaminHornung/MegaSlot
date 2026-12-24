// ============================================================================
// W8-10 / PF-2 "GO": standalone HIP gfx1100 TU for the C* = 16 (N = 48) T-only
// 2-kernel GDP-H3 Block-WY prefill (Split-FP16-3 WMMA), Core v6
// (H_QK = H_V = 24, d_k = 128, d_v = 64, R = 3). See nemochonk_gdp_wy_wmma.cuh.
//
//   Kernel 1  gdp_wy_stage1_T_c16_kernel        grid (ceil(M/16), H_V), 256 thr
//             FP32 K rows (L2-norm) -> Gram A = beta_i e^{G_i-G_j} k_i.k_j (registers) ->
//             dense I+A -> closed-form 3x3 per-token D_t -> M = D A_off ->
//             3 levels of 2x2 block Schur merges (4->8->16 tokens; pairs folded into M) -> T = U D.
//             W18-4: also computes the S-independent GP = Gamma . (Q K^T) [16][48] once per
//             (chunk, head) in FP32 and packs it into the three strictly-upper 16x16 tiles of the
//             48x48 T slot (GP[:, 0..15] -> tile (0,1), [16..31] -> (0,2), [32..47] -> (1,2)), so the
//             slot stays 9 KiB. The 4 d_v CTAs of kernel 2 used to recompute it redundantly.
//
//   Kernel 2  gdp_wy_stage23_fused_wmma_c16_kernel grid (H_V * 4) = 96, 256 thr (8 warps)
//             CTA (h, s) owns d_v rows [16s, 16s+16). Warp w owns S0^T[dk 16w..16w+16][dv rows]
//             resident as one wmma_fv8_t (8 VGPR, D layout: lane l holds S0^T[16w+2k+(l>>4)][16s+(l&15)]).
//             The chunk loop is strictly sequential (S), so its cost is LATENCY, not throughput. W18-4:
//               * all global loads of chunk c+1 are issued into registers at the start of chunk c
//                 (one overlapped round trip per chunk instead of ~17 dependent ones + 16 serial g loads);
//               * every barrier is LDS-only (wg_lds_barrier): no vmcnt/vscnt drain, no buffer_gl0_inv;
//               * 7 barriers per chunk instead of 31: Y (3 tiles) and Q S0^T (1 tile) are reduced
//                 together by a 3-step recursive-halving reduce-scatter;
//               * Delta = T (beta V - Y): residual formed in FP32 and one GEMM instead of T beta V - T Y;
//               * out_f32 is written exactly once (no global read-modify-write).
//             Every GEMM is Split-FP16-3 (A_hi B_hi + A_hi B_lo + A_lo B_hi, 3x v_wmma_f32_16x16x16_f16_w32).
//             LDS: K hi/lo 24,576 + Q hi/lo 8,192 + T|GP hi/lo 9,216 + beta V 3,072 + E hi/lo 3,072
//                  + reduction / Delta hi/lo union 16,384 + gates 384 = 64,896 B (<= 64 KiB per CTA;
//                  2 CTAs fill the 128 KiB LDS of a WGP, i.e. all 96 CTAs stay resident on 48 WGPs).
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

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

// XOR swizzle for the [48][128] fp16 K planes: 32 B blocks (16 halves along d_k),
// physical block = (d_k / 16) ^ (j & 7) -> 2-way (instead of 16-way) bank spread on fragment loads.
__device__ __forceinline__ int k_block(int dk0, int j) { return ((dk0 >> 4) ^ (j & 7)) * 16; }

// Scheduler fence (no instruction): keeps global/LDS loads of a later phase from being hoisted above a barrier chain.
__device__ __forceinline__ void comp_fence() { asm volatile("" ::: "memory"); }

// Work-group barrier that orders LDS only. In WGP mode __syncthreads() also waits for every
// outstanding global load/store of the wave and invalidates L0 (buffer_gl0_inv); neither is needed here:
// global inputs are read-only and each global output word is owned by exactly one thread.
__device__ __forceinline__ void wg_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Broadcast lane `src` (uniform) of the wave.
__device__ __forceinline__ float wave_read(float v, int src) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(uint32_t, v), uint32_t(src)));
#else
    return __shfl(v, src, 32);
#endif
}

// Sequential (bit-identical to the scalar loop) prefix sum of the chunk's log-decays held in lanes 0..15:
// returns G_end, and G at tokens ta / tb of this lane.
__device__ __forceinline__ float scan_g(float gv, int ta, int tb, float& Ga, float& Gb) {
    float acc = 0.0f;
    Ga = 0.0f;
    Gb = 0.0f;
#pragma unroll
    for (int t = 0; t < kC; ++t) {
        acc += wave_read(gv, t);
        if (t == ta) Ga = acc;
        if (t == tb) Gb = acc;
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

    // Phase 1a: issue ALL global loads up front (one overlapped round trip): g (lanes 0..15), beta, K rows, Q rows.
    const float* tok0 = qkv + size_t(m0) * qkv_dim;
    const float g_raw = g_f32[size_t(m0 + imin(lane & 15, L - 1)) * size_t(H_V) + size_t(h)];
    const int   jb    = imin(tid, n_cur - 1);
    const float b_raw = beta_f32[(size_t(m0 + jb / kRV) * size_t(H_V) + size_t(h)) * kRV + size_t(jb % kRV)];
    float4 kv[6];
#pragma unroll
    for (int r = 0; r < 6; ++r) {
        const int j = imin(warp * 6 + r, n_cur - 1);
        kv[r] = *reinterpret_cast<const float4*>(tok0 + size_t(j / kRV) * qkv_dim + q_dim + size_t(h_qk * kRV + j % kRV) * kDK + 4 * lane);
    }
    // Q rows warp and 15 - warp: 3 (w + 1) + 3 (16 - w) = 51 valid GP entries for every warp.
    const int tq[2] = {warp, kC - 1 - warp};
    float4 qv[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        qv[r] = *reinterpret_cast<const float4*>(tok0 + size_t(imin(tq[r], L - 1)) * qkv_dim + size_t(h_qk) * kDK + 4 * lane);
    }
    comp_fence();

    // Phase 1b: G[j], beta[j], L2-normalized K rows [48][128] (warp per row; float4 x 32 lanes = 512 B per row).
    {
        float Gj, unused;
        const float gend = scan_g((lane & 15) < L ? g_raw : 0.0f, tid / kRV, 0, Gj, unused);
        if (tid < kN) {
            s_G[tid] = (tid / kRV < kC) ? Gj : gend;
            s_b[tid] = (tid < n_cur) ? b_raw : 0.0f;
        }
    }
#pragma unroll
    for (int r = 0; r < 6; ++r) {
        const int j = warp * 6 + r;
        const float4 v = kv[r];
        const float sq = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
        const float inv = (j < n_cur) ? rsqrtf(sq + kNormEps) : 0.0f;
        *reinterpret_cast<float4*>(&s_mem[j * kKS + 4 * lane]) =
            make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float4 v = qv[r];
        const float sq = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
        const float inv = (tq[r] < L) ? rsqrtf(sq + kNormEps) * kInvSqrtDk : 0.0f;
        qv[r] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
    wg_lds_barrier();

    // Phase 1c: GP[t][j] = e^{G_{3t+2} - G_j} (q_t . k_j) for j <= 3t+2, i.e. the exact causal cocycle in
    //   (0, 1] (NEVER exp(G_{3t+2} - G_end), which overflows on fast-decay heads). Entry e of this warp
    //   (e < 3w+3: row w, else row 15-w) is kept in register gp[e >> 5] of lane e & 31 until Phase 8.
    float gp[2] = {0.0f, 0.0f};
    {
        const int n0 = 3 * tq[0] + 3;
#pragma unroll 1
        for (int e = 0; e < 51; ++e) {
            const bool first = (e < n0);
            const int  t = first ? tq[0] : tq[1];
            const int  j = first ? e : e - n0;
            const float4 q = first ? qv[0] : qv[1];
            const float4 k = *reinterpret_cast<const float4*>(&s_mem[j * kKS + 4 * lane]);
            const float p = warp_sum(fmaf(q.x, k.x, fmaf(q.y, k.y, fmaf(q.z, k.z, q.w * k.w))));
            if (lane == (e & 31)) {
                const float v = p * __expf(fminf(s_G[t * kRV + kRV - 1] - s_G[j], 0.0f));
                if (e < 32) gp[0] = v; else gp[1] = v;
            }
        }
    }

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
    wg_lds_barrier();

    // Phase 3: dense I + A into s_T.
    for (int e = tid; e < kN * kN; e += kBlockThreads) {
        const int i = e / kN;
        const int j = e - i * kN;
        // Strictly-lower entries are written ONLY by their Gram owner below: zeroing them here too would race
        // with owners in other waves (no barrier in between) and could wipe finished A entries.
        if (i <= j) s_T[e] = (i == j) ? 1.0f : 0.0f;
    }
    for (int r = 0; r < kPerThread; ++r) {
        const int idx = a_idx[r];
        if (idx < kPairs) {
            int i, j;
            tri_strict_lower_idx(idx, i, j);
            s_T[i * kN + j] = a_val[r];
        }
    }
    wg_lds_barrier();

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
    wg_lds_barrier();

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
        wg_lds_barrier();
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
        wg_lds_barrier();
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
        wg_lds_barrier();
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
        wg_lds_barrier();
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
            wg_lds_barrier();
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
        wg_lds_barrier();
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
        wg_lds_barrier();
    }

    // Phase 8a: clear the strictly-upper Phase-6 scratch, then pack GP into the three strictly-upper 16x16 tiles.
    for (int i = tid; i < (kN * kN) / 4; i += kBlockThreads) {
        float4 v = reinterpret_cast<const float4*>(s_T)[i];
        const int row = (4 * i) / kN;
        const int col = (4 * i) - row * kN;
        if (col + 0 > row) v.x = 0.0f;
        if (col + 1 > row) v.y = 0.0f;
        if (col + 2 > row) v.z = 0.0f;
        if (col + 3 > row) v.w = 0.0f;
        reinterpret_cast<float4*>(s_T)[i] = v;
    }
    wg_lds_barrier();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int e = lane + 32 * r;
        if (e < 51) {
            const int n0 = 3 * tq[0] + 3;
            const int t  = (e < n0) ? tq[0] : tq[1];
            const int j  = (e < n0) ? e : e - n0;
            const int jt = j >> 4;
            const int row = ((jt == 2) ? 16 : 0) + t;
            const int col = ((jt == 0) ? 16 : 32) + (j & 15);
            s_T[row * kN + col] = gp[r];
        }
    }
    wg_lds_barrier();

    // Phase 8b: write the 48x48 slot (T lower | GP in the upper tiles) for (chunk, head).
    {
        float* dst = T_scratch + (size_t(c_idx) * size_t(H_V) + size_t(h)) * (size_t(kN) * kN);
        for (int i = tid; i < (kN * kN) / 4; i += kBlockThreads) {
            reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(s_T)[i];
        }
    }
}

// ============================================================================
// Kernel 2: fused Stage 2+3, one CTA per (head, 16-row d_v tile)
// ============================================================================

// Global inputs of one chunk held by one thread (50 VGPR). Loads are clamped to valid tokens / chunks
// (never out of bounds); rows >= L are zeroed when the registers are consumed.
struct ChunkIn {
    float4 k[6];    // K rows 6 warp + r, d_k [4 lane, 4 lane + 4)
    float4 q[2];    // Q rows 2 warp + r
    float4 t[3];    // float4 #(tid + 256 r) of the 48x48 T|GP slot (576 used)
    float4 v;       // V[j = tid / 4][dv0 + 4 (tid & 3)], tid < 192
    float  g;       // g[token lane & 15]
    float  b;       // beta[j = tid / 4]
};

struct ChunkSrc {
    const float* qkv; const float* g; const float* beta; const float* T;
    size_t qkv_dim, q_off, k_off, v_off;
    int M, H_V, h;
};

__device__ __forceinline__ void load_chunk(const ChunkSrc& a, int c, int tid, ChunkIn& in) {
    const int warp = tid >> 5, lane = tid & 31;
    const int m0 = c * kC;
    const int last = imin(kC, a.M - m0) - 1;
    const float* tok = a.qkv + size_t(m0) * a.qkv_dim;
#pragma unroll
    for (int r = 0; r < 6; ++r) {
        const int j = warp * 6 + r;
        in.k[r] = *reinterpret_cast<const float4*>(tok + size_t(imin(j / kRV, last)) * a.qkv_dim + a.k_off + size_t(j % kRV) * kDK + 4 * lane);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        in.q[r] = *reinterpret_cast<const float4*>(tok + size_t(imin(warp * 2 + r, last)) * a.qkv_dim + a.q_off + 4 * lane);
    }
    const float4* slot = reinterpret_cast<const float4*>(a.T + (size_t(c) * size_t(a.H_V) + size_t(a.h)) * size_t(kN * kN));
#pragma unroll
    for (int r = 0; r < 3; ++r) in.t[r] = slot[imin(tid + r * kBlockThreads, kN * kN / 4 - 1)];
    const int j  = imin(tid >> 2, kN - 1);
    const int tj = imin(j / kRV, last);
    in.v = *reinterpret_cast<const float4*>(tok + size_t(tj) * a.qkv_dim + a.v_off + size_t(j % kRV) * kDV + 4 * (tid & 3));
    in.b = a.beta[(size_t(m0 + tj) * size_t(a.H_V) + size_t(a.h)) * kRV + size_t(j % kRV)];
    in.g = a.g[size_t(m0 + imin(lane & 15, last)) * size_t(a.H_V) + size_t(a.h)];
}

__device__ __forceinline__ void st_split4(_Float16* hi, _Float16* lo, float4 v, float sc) {
    uint32_t h0, l0, h1, l1;
    split2(v.x * sc, v.y * sc, h0, l0);
    split2(v.z * sc, v.w * sc, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}

// Store a D-layout tile X[row = 2k + hi][col = l16] as split X^T fragments: dst[hi|lo][l16][row].
__device__ __forceinline__ void st_tile_t(_Float16* dst, const wmma_fv8_t& x, int l16, int hi) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint16_t xh, xl;
        split1(x[k], xh, xl);
        const int e = l16 * kC + 2 * k + hi;
        dst[e]           = __builtin_bit_cast(_Float16, xh);
        dst[kC * kC + e] = __builtin_bit_cast(_Float16, xl);
    }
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
    const size_t q_dim = size_t(H_QK) * kDK;
    const size_t k_dim = size_t(H_QK) * kRV * kDK;
    ChunkSrc src;
    src.qkv = qkv; src.g = g_f32; src.beta = beta_f32; src.T = T_scratch;
    src.qkv_dim = q_dim + k_dim + size_t(H_V) * kRV * kDV;
    src.q_off   = size_t(h_qk) * kDK;
    src.k_off   = q_dim + size_t(h_qk) * kRV * kDK;
    src.v_off   = q_dim + k_dim + size_t(h) * kRV * kDV + size_t(dv0);
    src.M = M; src.H_V = H_V; src.h = h;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;        // D-layout row parity; lanes 16..31 mirror lanes 0..15 for operands
    const int base = l16 * kC + hi;    // (l16, hi, k) -> base + 2k is a bijection onto 0..255

    __shared__ alignas(16) _Float16 s_k[2][kN * kDK];          // 24,576 B  K hi | lo, XOR-swizzled 32 B blocks
    __shared__ alignas(16) _Float16 s_q[2][kC * kDK];          //  8,192 B  Q hi | lo, same swizzle
    __shared__ alignas(16) _Float16 s_t[2][kN * kN];           //  9,216 B  T (lower tiles) | GP (upper tiles) hi | lo
    __shared__ alignas(16) float    s_v[kN][kC];               //  3,072 B  beta_j V[j][dv]
    __shared__ alignas(16) _Float16 s_e[3][2 * kC * kC];       //  3,072 B  E^T = (beta V - Y)^T hi | lo per j tile
    __shared__ alignas(16) float    s_red[8][2][kC * kC];      // 16,384 B  reduce-scatter; later Delta^T hi | lo
    __shared__ float s_bg[kN], s_c[kN];                        //    384 B  (total 64,896 B)
    _Float16* s_d = reinterpret_cast<_Float16*>(&s_red[0][0][0]);   // [3][2][16][16] = 3,072 B, aliases s_red[0..1]

    // Resident S0^T tile: lane l holds S0^T[dk = 16w + 2k + hi][dv = dv0 + l16] (D layout, col = d_v).
    // state_f32 layout is [H_V][DV][DK], so dk advances by +2*k (NOT +2*k*kDK!).
    float* st = state_f32 + (size_t(h) * kDV + size_t(dv0) + size_t(l16)) * kDK + size_t(16 * warp + hi);
    ChunkIn in;
    load_chunk(src, 0, tid, in);
    wmma_fv8_t S0T;
#pragma unroll
    for (int k = 0; k < 8; ++k) S0T[k] = st[2 * k];
    comp_fence();

#pragma unroll 1
    for (int c_idx = 0; c_idx < num_chunks; ++c_idx) {
        const int m0    = c_idx * kC;
        const int L     = imin(kC, M - m0);
        const int n_cur = L * kRV;

        // (A) Prefetched registers -> LDS operands; per-token scalars bg = beta e^G, c = e^{G_end - G}, e^{G_{3t+2}}, e^{G_end}.
        const int jv = tid >> 2;
        float Gj, Gt;
        const float gend = scan_g(l16 < L ? in.g : 0.0f, jv / kRV, l16, Gj, Gt);
        const float ge   = __expf(fminf(gend, 0.0f));
        const float egp  = __expf(fminf(Gt, 0.0f));            // e^{G_{3t+2}} for token t = l16
        if (jv < kN) {
            const float bj = (jv < n_cur) ? in.b : 0.0f;
            *reinterpret_cast<float4*>(&s_v[jv][4 * (tid & 3)]) =
                make_float4(in.v.x * bj, in.v.y * bj, in.v.z * bj, in.v.w * bj);
            if ((tid & 3) == 0) {
                s_bg[jv] = bj * __expf(fminf(Gj, 0.0f));
                s_c[jv]  = __expf(fminf(gend - Gj, 0.0f));
            }
        }
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            const int j = warp * 6 + r;
            const float4 v = in.k[r];
            const float sq  = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
            const float inv = (j < n_cur) ? rsqrtf(sq + kNormEps) : 0.0f;
            const int off = j * kDK + k_block(4 * lane, j) + 4 * (lane & 3);
            st_split4(&s_k[0][off], &s_k[1][off], v, inv);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int t = warp * 2 + r;
            const float4 v = in.q[r];
            const float sq  = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
            const float inv = (t < L) ? rsqrtf(sq + kNormEps) * kInvSqrtDk : 0.0f;
            const int off = t * kDK + k_block(4 * lane, t) + 4 * (lane & 3);
            st_split4(&s_q[0][off], &s_q[1][off], v, inv);
        }
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int e = tid + r * kBlockThreads;
            if (e < kN * kN / 4) st_split4(&s_t[0][4 * e], &s_t[1][4 * e], in.t[r], 1.0f);
        }

        // Issue the next chunk's global loads now; they complete underneath phases (B)..(F).
        comp_fence();
        load_chunk(src, imin(c_idx + 1, num_chunks - 1), tid, in);
        comp_fence();
        wg_lds_barrier();   // 1: operands ready

        // (B) X[0..2] = Y = diag(bg) K S0^T, X[3] = Q S0^T, contracted over this warp's d_k tile.
        wmma_fv8_t X[4];
        {
            wmma_hv_t s_hi, s_lo;
            pack_s0t_to_b(S0T, hi, s_hi, s_lo);
#pragma unroll
            for (int jt = 0; jt < 3; ++jt) {
                const int j   = 16 * jt + l16;
                const int off = j * kDK + k_block(16 * warp, j);
                X[jt] = wmma_split3(ld_hv(&s_k[0][off]), ld_hv(&s_k[1][off]), s_hi, s_lo, fv8_zero());
#pragma unroll
                for (int k = 0; k < 8; ++k) X[jt][k] *= s_bg[16 * jt + 2 * k + hi];
            }
            const int off = l16 * kDK + k_block(16 * warp, l16);
            X[3] = wmma_split3(ld_hv(&s_q[0][off]), ld_hv(&s_q[1][off]), s_hi, s_lo, fv8_zero());
        }

        // (C) Recursive-halving reduce-scatter over the 8 warps: warps 0/2/4/6 end up owning X[0]/X[1]/X[2]/X[3].
        //     Every step writes only slots whose previous content this same lane has already consumed (no WAR race).
        const bool up4 = (warp & 4) != 0;
        wmma_fv8_t a0 = fv8_sel(up4, X[2], X[0]);
        wmma_fv8_t a1 = fv8_sel(up4, X[3], X[1]);
        red_put(s_red[warp][0], fv8_sel(up4, X[0], X[2]), base);
        red_put(s_red[warp][1], fv8_sel(up4, X[1], X[3]), base);
        wg_lds_barrier();   // 2
        red_add(s_red[warp ^ 4][0], a0, base);
        red_add(s_red[warp ^ 4][1], a1, base);
        const bool up2 = (warp & 2) != 0;
        wmma_fv8_t own = fv8_sel(up2, a1, a0);
        red_put(s_red[warp ^ 4][0], fv8_sel(up2, a0, a1), base);
        wg_lds_barrier();   // 3
        red_add(s_red[warp ^ 6][0], own, base);
        if (warp & 1) red_put(s_red[warp ^ 6][0], own, base);
        wg_lds_barrier();   // 4
        if ((warp & 1) == 0) red_add(s_red[warp ^ 7][0], own, base);

        // (D) E = beta V - Y in FP32 (the cancellation happens before the FP16 split).
        if ((warp & 1) == 0 && warp < 6) {
            const int jt = warp >> 1;
            wmma_fv8_t e;
#pragma unroll
            for (int k = 0; k < 8; ++k) e[k] = s_v[16 * jt + 2 * k + hi][l16] - own[k];
            st_tile_t(s_e[jt], e, l16, hi);
        }
        wg_lds_barrier();   // 5: E ready, s_red dead

        // (E) Delta = T E (warps 0..2 = T row tile), stored un-decayed.
        if (warp < 3) {
            wmma_fv8_t delta = fv8_zero();
#pragma unroll 1
            for (int jt = 0; jt <= warp; ++jt) {
                const int off = (16 * warp + l16) * kN + 16 * jt;
                delta = wmma_split3(ld_hv(&s_t[0][off]), ld_hv(&s_t[1][off]),
                                    ld_hv(&s_e[jt][l16 * kC]), ld_hv(&s_e[jt][kC * kC + l16 * kC]), delta);
            }
            st_tile_t(s_d + warp * (2 * kC * kC), delta, l16, hi);
        }
        wg_lds_barrier();   // 6: Delta ready

        // (F1) Warp 6: O = e^{G_{3t+2}} (Q S0^T) + GP Delta, written to out_f32 exactly once.
        if (warp == 6) {
            wmma_fv8_t o = fv8_zero();
#pragma unroll
            for (int jt = 0; jt < 3; ++jt) {
                const int off = (((jt == 2) ? 16 : 0) + l16) * kN + ((jt == 0) ? 16 : 32);
                const _Float16* d = s_d + jt * (2 * kC * kC) + l16 * kC;
                o = wmma_split3(ld_hv(&s_t[0][off]), ld_hv(&s_t[1][off]), ld_hv(d), ld_hv(d + kC * kC), o);
            }
            float* out = out_f32 + (size_t(m0) * size_t(H_V) + size_t(h)) * kDV + size_t(dv0 + l16);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int t = 2 * k + hi;
                const float egp_t = wave_read(egp, 2 * k) * float(1 - hi) + wave_read(egp, 2 * k + 1) * float(hi);
                if (t < L) out[size_t(t) * size_t(H_V) * kDV] = egp_t * own[k] + o[k];
            }
        }

        // (F2) S0^T <- e^{G_end} S0^T + (K^T diag(c)) Delta. c[j] = e^{G_end - G_j} in (0, 1] keeps this
        //      unconditionally overflow-free.
#pragma unroll
        for (int k = 0; k < 8; ++k) S0T[k] *= ge;
#pragma unroll 1
        for (int jt = 0; jt < 3; ++jt) {
            wmma_u32x8_t kh, kl;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int j0 = 16 * jt + 2 * m, j1 = j0 + 1;
                const int o0 = j0 * kDK + k_block(16 * warp, j0) + l16;
                const int o1 = j1 * kDK + k_block(16 * warp, j1) + l16;
                const float k0 = (float(s_k[0][o0]) + float(s_k[1][o0])) * s_c[j0];
                const float k1 = (float(s_k[0][o1]) + float(s_k[1][o1])) * s_c[j1];
                uint32_t hm, lm;
                split2(k0, k1, hm, lm);
                kh[m] = hm;
                kl[m] = lm;
            }
            const _Float16* d = s_d + jt * (2 * kC * kC) + l16 * kC;
            S0T = wmma_split3(__builtin_bit_cast(wmma_hv_t, kh), __builtin_bit_cast(wmma_hv_t, kl), ld_hv(d), ld_hv(d + kC * kC), S0T);
        }
        wg_lds_barrier();   // 7: LDS is overwritten by the next chunk
    }

#pragma unroll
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
