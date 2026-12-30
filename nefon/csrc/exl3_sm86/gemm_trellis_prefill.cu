#include "kernel_contract.cuh"
#include "env_compat.hpp"
#include "nemochonk_w89_prefill_nonmoe.hpp"
#include "nemochonk_w91_prefill_w2_iu8.hpp"
#include "exl3_sm86/mcg_codebook.cuh"
#include "nemochonk_quant.cuh"   // W55A L3: hf::nemochonk::nemochonk_clamped_relu2
#include "arena_allocator.cuh"
#include "hipblaslt_compat.hpp"

#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace hf {

cublasHandle_t g_exl3_prefill_cublas = nullptr;

__device__ __forceinline__ void cp_async_cg_16_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__HIP_PLATFORM_AMD__)
    *reinterpret_cast<uint4*>(smem_ptr) = pred
        ? *reinterpret_cast<const uint4*>(gmem_ptr)
        : make_uint4(0u, 0u, 0u, 0u);
#else
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size) : "memory"
    );
#endif
}

// ============================================================================
// 1. Regime B (M >= 32): cp.async-Overlapped 142-TFLOPS EXL3 mul1 Prefill GEMM
//    - BM = 64, BN = 128 (matches WHT-128 block 1:1!), BK = 64 (32 barriers for K=2048!)
//    - Overlaps cp.async global->Smem of A[64][64] with 4-tile software-pipelined
//      trellis __ldg + dequant into bank-conflict-free B[128][72] (27 KiB Smem -> 2+ CTAs/SM!)
//    - Uses GA102 full-rate FP16-accum mma.sync.aligned.m16n8k16.f16.f16.f16.f16
//      with per-BK=64 FP32 master promotion (RMSE < 4e-5) + fused WHT-128 + svh epilogue!
// ============================================================================
// Raw v_rcp_f32 / v_exp_f32 (1 ULP) on AMD: no IEEE v_div_scale/v_div_fmas sequence, no denormal fixup.
__device__ __forceinline__ float exl3_rcp_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_rcpf)
    return __builtin_amdgcn_rcpf(x);
#else
    return 1.0f / x;
#endif
}

__device__ __forceinline__ float exl3_exp2_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

// 1 / clamp_scale, computed once per kernel (one Newton step, so power-of-two scales are exact).
// Returns 0 when clamping is disabled (clamp_scale <= 0).
__device__ __forceinline__ float exl3_inv_clamp_scale(float clamp_scale) noexcept {
    const float r = exl3_rcp_f32(clamp_scale);
    const float inv = fmaf(r, fmaf(-clamp_scale, r, 1.0f), r);
    return (clamp_scale > 0.0f) ? inv : 0.0f;
}

// Pre-multiplied (-2 * log2(e)) / clamp_scale, computed once per kernel so the epilogue
// needs one v_mul_f32 per element (bit-identical for power-of-two clamp_scale).
__device__ __forceinline__ float exl3_tanh_exp_scale(float clamp_scale) noexcept {
    return exl3_inv_clamp_scale(clamp_scale) * -2.8853900817779268f;
}

// relu(v)^2 with optional tanh soft clamp, branchless. For u = v / clamp_scale > 0:
//   tanh(u) = 1 - 2 / (exp2(2*log2(e)*u) + 1) = (1 - e) / (1 + e),  e = exp2(-2*log2(e)*u) in [0, 1].
// The e form cannot overflow: e underflows to 0 for large u, giving exactly 1.0f. NaN still propagates.
__device__ __forceinline__ float exl3_clamped_relu2_f32(float v, float clamp_scale, float tanh_exp_scale) noexcept {
    const float e  = exl3_exp2_f32(v * tanh_exp_scale);
    const float th = (1.0f - e) * exl3_rcp_f32(1.0f + e);
    const float t  = (clamp_scale > 0.0f) ? (clamp_scale * th) : v;
    return (v <= 0.0f) ? 0.0f : (t * t);
}

template <int K_BITS, int BM, bool OUT_FP32, bool FUSE_RELU2_WHT = false>
__global__ __launch_bounds__(256)
void exl3_prefill_gemm_142t_kernel(
    const half* __restrict__ x_rot,       // [M, K] row-major FP16 (post suh * x -> WHT128)
    const uint16_t* __restrict__ trellis, // [K/16, N/16, 16 * K_BITS] uint16
    const half* __restrict__ svh,         // [N] FP16
    float* __restrict__ y_f32,            // [M, y_row_stride] if OUT_FP32
    half* __restrict__ y_f16,             // [M, y_row_stride] if !OUT_FP32
    int M, int K, int N,
    int y_row_stride = 0,
    const half* __restrict__ w2_suh = nullptr,
    float clamp_scale = 0.0f
) {
    static_assert(BM == 64, "BM must be 64");
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8; // 72 halfs = 144 B (16B-aligned + ZERO Smem bank conflicts!)
    constexpr int WN_TILES = 8;      // 2 warps along N -> WN = 64 (8 x n8 tiles)
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS); // 32 (4-bit) or 48 (6-bit)

#if defined(__HIP_PLATFORM_AMD__)
    // 2D L2 cache swizzle: group 4 M-tiles across N-tiles so both x_rot (1 MiB)
    // and trellis tiles (0.5 MiB) stay resident in small L2 caches (e.g. gfx1150 2 MiB).
    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    const int bn = tile_n * BN;
    const int bm = tile_m * BM;
#else
    const int bn = blockIdx.x * BN;
    const int bm = blockIdx.y * BM;
#endif
    if (bn >= N || bm >= M) return;

    const int tid = threadIdx.x;       // 0..255
    const int warp_id = tid >> 5;      // 0..7
    const int lane_id = tid & 31;      // 0..31
    const int warp_m = warp_id >> 1;   // 0..3
    const int warp_n = warp_id & 1;    // 0..1
    const int group_id = lane_id >> 2; // 0..7
    const int tid_in_g = lane_id & 3;  // 0..3

    union SharedMem {
        struct {
            half A[BM][STRIDE_K]; // 9 KiB
            half B[BN][STRIDE_K]; // 18 KiB -> 27 KiB total!
        } gemm;
        float ep[64][BN];         // 32 KiB (reused in epilogue!)
    };
    __shared__ SharedMem smem;

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    wmma_fv8_t wacc[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        wacc[ni] = wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
#else
    float acc[WN_TILES][4];
    #pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }
#endif

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int n_tiles_total = N >> 4;
    const int nt_base = bn >> 4;
    const Dq5LaneMeta m5(lane_id);
    const Dq6LaneMeta m6(lane_id);

    const int n_loc0 = group_id;
    const int n_loc1 = group_id + 8;
    const int k_loc0 = tid_in_g * 2;
    const int k_loc1 = k_loc0 + 8;

    // 64 x 64 / 8 = 512 uint4 -> 2 cp.async per thread!
    const int r0_a = tid >> 3;           // 0..31
    const int r1_a = r0_a + 32;          // 32..63
    const int c_a  = (tid & 7) << 3;     // 0, 8, ..., 56
    const bool v0_a = (bm + r0_a < M);
    const bool v1_a = (bm + r1_a < M);
    const half* a_ptr0 = v0_a ? (x_rot + static_cast<size_t>(bm + r0_a) * K + c_a) : x_rot;
    const half* a_ptr1 = v1_a ? (x_rot + static_cast<size_t>(bm + r1_a) * K + c_a) : x_rot;

    // Each warp owns 4 tiles per BK=64: nt_loc = warp_id (0..7), kt_loc = 0..3!
    const int nt_loc = warp_id;
    const int bn0 = nt_loc * 16 + n_loc0;
    const int bn1 = nt_loc * 16 + n_loc1;
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = trellis_u32 + static_cast<size_t>(nt_base + nt_loc) * TILE_U32;

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    // Register-pipelined KB loop (gfx11/gfx12): prefetch next A tile + trellis words into
    // registers while current BK=64 WMMA runs (same K order/inputs -> bit-exact).
    const int l16 = lane_id & 15;
    const int hi  = lane_id >> 4;
    const int ar  = warp_m * 16 + l16;
    uint4 pf_a0 = v0_a ? __ldg(reinterpret_cast<const uint4*>(a_ptr0)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pf_a1 = v1_a ? __ldg(reinterpret_cast<const uint4*>(a_ptr1)) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t pf_bw[4] = {0u, 0u, 0u, 0u};
    (void)pf_bw;
    if constexpr (K_BITS == 4) {
        pf_bw[0] = __ldg(tp_col + 0 * kt_stride_u32 + lane_id);
        pf_bw[1] = __ldg(tp_col + 1 * kt_stride_u32 + lane_id);
        pf_bw[2] = __ldg(tp_col + 2 * kt_stride_u32 + lane_id);
        pf_bw[3] = __ldg(tp_col + 3 * kt_stride_u32 + lane_id);
    }

    for (int kb = 0; kb < K; kb += BK) {
        // 1. Stage prefetched A[64][64] and dequant current B[128][64].
        *reinterpret_cast<uint4*>(&smem.gemm.A[r0_a][c_a]) = pf_a0;
        *reinterpret_cast<uint4*>(&smem.gemm.A[r1_a][c_a]) = pf_a1;
        const uint32_t* tp = tp_col + static_cast<size_t>(kb >> 4) * kt_stride_u32;
        (void)tp;
        if constexpr (K_BITS == 4) {
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(pf_bw[kt_loc], lane_id, a0, a1, a2, a3);
                const int bk0 = kt_loc * 16 + k_loc0;
                const int bk1 = kt_loc * 16 + k_loc1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk0]) = a0;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk0]) = a1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk1]) = a2;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk1]) = a3;
            }
        } else if constexpr (K_BITS != 6) {
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<K_BITS>(tp + static_cast<size_t>(kt_loc) * kt_stride_u32, lane_id, m5, m6, a0, a1, a2, a3);
                const int bk0 = kt_loc * 16 + k_loc0;
                const int bk1 = kt_loc * 16 + k_loc1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk0]) = a0;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk0]) = a1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk1]) = a2;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk1]) = a3;
            }
        } else {
            uint32_t c0 = __ldg(tp + m6.idx0);
            uint32_t c1 = __ldg(tp + m6.idx1);
            uint32_t c2 = __ldg(tp + m6.idx2);
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
                if (kt_loc < 3) {
                    const uint32_t* tpn = tp + static_cast<size_t>(kt_loc + 1) * kt_stride_u32;
                    n0 = __ldg(tpn + m6.idx0);
                    n1 = __ldg(tpn + m6.idx1);
                    n2 = __ldg(tpn + m6.idx2);
                }
                uint32_t lo  = __funnelshift_r(c2, c1, m6.sh);
                uint32_t mid = __funnelshift_r(c1, c0, m6.sh);
                uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
                HF_FSHF_IMM(m0, lo, mid, 18);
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
                const int bk0 = kt_loc * 16 + k_loc0;
                const int bk1 = kt_loc * 16 + k_loc1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk0]) = *reinterpret_cast<const uint32_t*>(&f00);
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk0]) = *reinterpret_cast<const uint32_t*>(&f10);
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk1]) = *reinterpret_cast<const uint32_t*>(&f01);
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk1]) = *reinterpret_cast<const uint32_t*>(&f11);
                c0 = n0; c1 = n1; c2 = n2;
            }
        }
        __syncthreads();

        // 2. Prefetch next BK iteration into registers while WMMA executes.
        const int kb_next = kb + BK;
        if (kb_next < K) {
            pf_a0 = v0_a ? __ldg(reinterpret_cast<const uint4*>(a_ptr0 + kb_next)) : make_uint4(0u, 0u, 0u, 0u);
            pf_a1 = v1_a ? __ldg(reinterpret_cast<const uint4*>(a_ptr1 + kb_next)) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (K_BITS == 4) {
                const uint32_t* tpn = tp_col + static_cast<size_t>(kb_next >> 4) * kt_stride_u32;
                pf_bw[0] = __ldg(tpn + 0 * kt_stride_u32 + lane_id);
                pf_bw[1] = __ldg(tpn + 1 * kt_stride_u32 + lane_id);
                pf_bw[2] = __ldg(tpn + 2 * kt_stride_u32 + lane_id);
                pf_bw[3] = __ldg(tpn + 3 * kt_stride_u32 + lane_id);
            }
        }

        // 3. Native RDNA3 / RDNA3.5 / RDNA4 Wave32 16x16x16 FP16->FP32 WMMA over BK=64!
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_base = ks * 16;
            const wmma_hv_t fa = ld_wmma_hv(&smem.gemm.A[ar][k_base], hi);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = warp_n * 64 + ni * 16 + l16;
                const wmma_hv_t fb = ld_wmma_hv(&smem.gemm.B[br][k_base], hi);
                wacc[ni] = wmma_f16_f32_16x16x16(fa, fb, wacc[ni]);
            }
        }
        __syncthreads();
    }
#else
    for (int kb = 0; kb < K; kb += BK) {
        // 1. Kick off async DMA of A[64][64] so it overlaps 100% with 4-tile trellis dequant!
        cp_async_cg_16_z(&smem.gemm.A[r0_a][c_a], a_ptr0 + (v0_a ? kb : 0), v0_a);
        cp_async_cg_16_z(&smem.gemm.A[r1_a][c_a], a_ptr1 + (v1_a ? kb : 0), v1_a);
        cp_async_commit();

        // 2. Software-pipelined 4-tile EXL3 dequant -> B[128][64] (prefetches tile t+1 while decoding tile t!)
        const uint32_t* tp = tp_col + static_cast<size_t>(kb >> 4) * kt_stride_u32;
        if constexpr (K_BITS == 4) {
            uint32_t bw0 = __ldg(tp + 0 * kt_stride_u32 + lane_id);
            uint32_t bw1 = __ldg(tp + 1 * kt_stride_u32 + lane_id);
            uint32_t bw2 = __ldg(tp + 2 * kt_stride_u32 + lane_id);
            uint32_t bw3 = __ldg(tp + 3 * kt_stride_u32 + lane_id);
            uint32_t bws[4] = { bw0, bw1, bw2, bw3 };
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(bws[kt_loc], lane_id, a0, a1, a2, a3);
                const int bk0 = kt_loc * 16 + k_loc0;
                const int bk1 = kt_loc * 16 + k_loc1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk0]) = a0;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk0]) = a1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk1]) = a2;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk1]) = a3;
            }
        } else if constexpr (K_BITS != 6) {
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<K_BITS>(tp + static_cast<size_t>(kt_loc) * kt_stride_u32, lane_id, m5, m6, a0, a1, a2, a3);
                const int bk0 = kt_loc * 16 + k_loc0;
                const int bk1 = kt_loc * 16 + k_loc1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk0]) = a0;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk0]) = a1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk1]) = a2;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk1]) = a3;
            }
        } else {
            uint32_t c0 = __ldg(tp + m6.idx0);
            uint32_t c1 = __ldg(tp + m6.idx1);
            uint32_t c2 = __ldg(tp + m6.idx2);
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
                if (kt_loc < 3) {
                    const uint32_t* tpn = tp + static_cast<size_t>(kt_loc + 1) * kt_stride_u32;
                    n0 = __ldg(tpn + m6.idx0);
                    n1 = __ldg(tpn + m6.idx1);
                    n2 = __ldg(tpn + m6.idx2);
                }
                uint32_t lo  = __funnelshift_r(c2, c1, m6.sh);
                uint32_t mid = __funnelshift_r(c1, c0, m6.sh);
                uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
                HF_FSHF_IMM(m0, lo, mid, 18);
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
                const int bk0 = kt_loc * 16 + k_loc0;
                const int bk1 = kt_loc * 16 + k_loc1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk0]) = *reinterpret_cast<const uint32_t*>(&f00);
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk0]) = *reinterpret_cast<const uint32_t*>(&f10);
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk1]) = *reinterpret_cast<const uint32_t*>(&f01);
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk1]) = *reinterpret_cast<const uint32_t*>(&f11);
                c0 = n0; c1 = n1; c2 = n2;
            }
        }
        cp_async_wait<0>();
        __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        // 3. Native RDNA3 / RDNA3.5 / RDNA4 Wave32 16x16x16 FP16->FP32 WMMA over BK=64!
        const int l16 = lane_id & 15;
        const int hi  = lane_id >> 4;
        const int ar  = warp_m * 16 + l16;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_base = ks * 16;
            const wmma_hv_t fa = ld_wmma_hv(&smem.gemm.A[ar][k_base], hi);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = warp_n * 64 + ni * 16 + l16;
                const wmma_hv_t fb = ld_wmma_hv(&smem.gemm.B[br][k_base], hi);
                wacc[ni] = wmma_f16_f32_16x16x16(fa, fb, wacc[ni]);
            }
        }
#else
        // 3. Full-rate GA102 142-TFLOPS FP16-accum MMA over BK=64 (4 k16 steps), then FP32 promote!
        uint32_t h01[WN_TILES], h23[WN_TILES];
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) { h01[ni] = 0u; h23[ni] = 0u; }

        const int ar0 = warp_m * 16 + group_id;
        const int ar1 = ar0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + k_loc0;
            const int k1 = ks * 16 + k_loc1;
            const uint32_t fa0 = *reinterpret_cast<const uint32_t*>(&smem.gemm.A[ar0][k0]);
            const uint32_t fa1 = *reinterpret_cast<const uint32_t*>(&smem.gemm.A[ar1][k0]);
            const uint32_t fa2 = *reinterpret_cast<const uint32_t*>(&smem.gemm.A[ar0][k1]);
            const uint32_t fa3 = *reinterpret_cast<const uint32_t*>(&smem.gemm.A[ar1][k1]);

            #pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int br = warp_n * 64 + ni * 8 + group_id;
                const uint32_t fb0 = *reinterpret_cast<const uint32_t*>(&smem.gemm.B[br][k0]);
                const uint32_t fb1 = *reinterpret_cast<const uint32_t*>(&smem.gemm.B[br][k1]);
                mma_m16n8k16_f16_f16(h01[ni], h23[ni], fa0, fa1, fa2, fa3, fb0, fb1);
            }
        }

        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&h01[ni]));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&h23[ni]));
            acc[ni][0] += f01.x; acc[ni][1] += f01.y;
            acc[ni][2] += f23.x; acc[ni][3] += f23.y;
        }
#endif
        __syncthreads();
    }
#endif

    // 4. Fused Epilogue: WHT-128 + svh reusing smem.ep[64][128]!
    const int col4 = lane_id << 2;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0 = __low2float(s0), sv1 = __high2float(s0);
    const float sv2 = __low2float(s1), sv3 = __high2float(s1);
    float u0 = 1.0f, u1 = 1.0f, u2 = 1.0f, u3 = 1.0f;
    float tanh_exp_scale = 0.0f;
    if constexpr (FUSE_RELU2_WHT) {
        tanh_exp_scale = exl3_tanh_exp_scale(clamp_scale);
        const uint2 uv = __ldg(reinterpret_cast<const uint2*>(w2_suh + bn + col4));
        const half2 uh0 = *reinterpret_cast<const half2*>(&uv.x);
        const half2 uh1 = *reinterpret_cast<const half2*>(&uv.y);
        u0 = __low2float(uh0); u1 = __high2float(uh0);
        u2 = __low2float(uh1); u3 = __high2float(uh1);
    }

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int ep_l16 = lane_id & 15;
    const int ep_hi  = lane_id >> 4;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c = warp_n * 64 + ni * 16 + ep_l16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = warp_m * 16 + wmma_acc_row(i, ep_hi);
            smem.ep[r][c] = wacc[ni][i];
        }
    }
#else
    const int r0 = warp_m * 16 + group_id;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int c0 = warp_n * 64 + ni * 8 + tid_in_g * 2;
        smem.ep[r0][c0]     = acc[ni][0];
        smem.ep[r0][c0 + 1] = acc[ni][1];
        smem.ep[r1][c0]     = acc[ni][2];
        smem.ep[r1][c0 + 1] = acc[ni][3];
    }
#endif
    __syncthreads();

    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const int ep_r = warp_id * 8 + rr;
        const int g_r  = bm + ep_r;
        if (g_r < M) {
            float4 f = *reinterpret_cast<const float4*>(&smem.ep[ep_r][col4]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
            if constexpr (FUSE_RELU2_WHT) {
                v0 = exl3_clamped_relu2_f32(v0, clamp_scale, tanh_exp_scale) * u0;
                v1 = exl3_clamped_relu2_f32(v1, clamp_scale, tanh_exp_scale) * u1;
                v2 = exl3_clamped_relu2_f32(v2, clamp_scale, tanh_exp_scale) * u2;
                v3 = exl3_clamped_relu2_f32(v3, clamp_scale, tanh_exp_scale) * u3;
                wht128_warp_f32(v0, v1, v2, v3, lane_id);
            }
            const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N);
            const size_t dst_off = static_cast<size_t>(g_r) * y_stride + bn + col4;
            if constexpr (OUT_FP32) {
                *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
            } else {
                uint2 o;
                half2 h0 = __floats2half2_rn(v0, v1);
                half2 h1 = __floats2half2_rn(v2, v3);
                o.x = *reinterpret_cast<const uint32_t*>(&h0);
                o.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(y_f16 + dst_off) = o;
            }
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
// LDS-only CTA barrier for read-only-global K-loops: emits local-scope fences + s_barrier
// without buffer_gl0_inv on ROCm/gfx11+/gfx12+, keeping x_rot and trellis resident in L0!
__device__ __forceinline__ void cta_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(NEFON_HIP_WMMA_GFX11) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
    defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void exl3_sched_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// W20-1: scheduling fence between "dequant + next prefetch issue" and the ks=1 WMMA block.
// Relaxed by default: VALU, SALU and LDS reads may cross, global loads may not (so the prefetch stays issued
// ahead of the ks=1 WMMAs). Build with -DNEFON_EXL3_STRICT_SCHED_BARRIER=1 for the old full fence.
#ifndef NEFON_EXL3_STRICT_SCHED_BARRIER
#define NEFON_EXL3_STRICT_SCHED_BARRIER 0
#endif
__device__ __forceinline__ void exl3_sched_barrier_relaxed() {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
#if NEFON_EXL3_STRICT_SCHED_BARRIER
    __builtin_amdgcn_sched_barrier(0);
#else
    __builtin_amdgcn_sched_barrier(0x2 | 0x4 | 0x100); // VALU | SALU | DS read may cross
#endif
#endif
}

// Runtime escape hatch for Opus 5.6 Section 4.4 bias-free inner loop (default ON on gfx1100+).
// Opt-out via NEFON_EXL3_DISABLE_BIAS_FREE=1 or NEFON_EXL3_BIAS_FREE=0.
static inline bool exl3_bias_free_enabled() {
    static const bool en = []() {
        if (const char* dis = hf::env::get("NEFON_EXL3_DISABLE_BIAS_FREE");
            dis && dis[0] && (dis[0] == '1' || dis[0] == 'y' || dis[0] == 'Y' || dis[0] == 't' || dis[0] == 'T')) {
            return false;
        }
        if (const char* s = hf::env::get("NEFON_EXL3_BIAS_FREE"); s && s[0]) {
            return !(s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F');
        }
        return true;
    }();
    return en;
}

// Full-rate FP16x2 -> FP32 dot2 sum of 8 halfs in uint4 (4 v_dot2_f32_f16 ops per 8 activations).
__device__ __forceinline__ float exl3_sum_u4_f16(uint4 v, float acc) {
    constexpr uint32_t kOnesH2 = 0x3C003C00u; // half2{1.0f, 1.0f}
    acc = dot2_f16_acc(v.x, kOnesH2, acc);
    acc = dot2_f16_acc(v.y, kOnesH2, acc);
    acc = dot2_f16_acc(v.z, kOnesH2, acc);
    acc = dot2_f16_acc(v.w, kOnesH2, acc);
    return acc;
}

// Zero-FP bias-free K=2 decode from coalesced 1-load/lane register (matches dq8_mul1_2bit_reg_mma_a).
__device__ __forceinline__ void dq8_biasfree_2bit_from_reg(
    uint32_t reg_b, int lane_id, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 1);
    const uint32_t i_hi = (i_lo + 15u) & 15u;
    const uint32_t u_lo = __shfl_sync(0xFFFFFFFFu, reg_b, i_lo);
    const uint32_t u_hi = __shfl_sync(0xFFFFFFFFu, reg_b, i_hi);
    const uint32_t sh   = (lane_id & 1) ? 0u : 16u;
    const uint32_t val  = __funnelshift_r(u_lo, u_hi, sh);
    a0 = decode_mul1_biasfree_pair_u32<false, false>(val >> 14, val >> 12);
    a2 = decode_mul1_biasfree_pair_u32<false, false>(val >> 10, val >> 8);
    a1 = decode_mul1_biasfree_pair_u32<false, false>(val >> 6,  val >> 4);
    a3 = decode_mul1_biasfree_pair_u32<false, false>(val >> 2,  val);
}

// Number of global uint32 loads per 16x16 tile in bias-free mode (2.5b: 4->2, 3b: 3->2, 3.5b: 4->3!).
// Warp-uniform global pointer helper: keeps base pointer in SGPR pair so LLVM emits
// `global_load_b32 v, v_off, s[base:base+1]` (0 flat_loads, preserves s_clause, eliminates
// per-lane v_add_co_u32/ci 64-bit pointer adds in trellis prefetch loops).
#if defined(__HIP_DEVICE_COMPILE__)
using exl3_sgpr_gptr_u32 = const uint32_t __attribute__((address_space(1)))*;
using exl3_sgpr_gptr_u64 = const uint64_t __attribute__((address_space(1)))*;
using exl3_sgpr_gptr_u4  = const uint4    __attribute__((address_space(1)))*;
#else
using exl3_sgpr_gptr_u32 = const uint32_t*;
using exl3_sgpr_gptr_u64 = const uint64_t*;
using exl3_sgpr_gptr_u4  = const uint4*;
#endif

__device__ __forceinline__ exl3_sgpr_gptr_u4 exl3_to_sgpr_gptr_u4(const uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
    return reinterpret_cast<exl3_sgpr_gptr_u4>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
#else
    return p;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b128) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__) || \
     defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
#define EXL3_HAS_RAW_BUF_B128 1
using exl3_buf_rsrc_t = __amdgpu_buffer_rsrc_t;
__device__ __forceinline__ exl3_buf_rsrc_t exl3_make_buf_rsrc_u4(const uint4* p) {
    const exl3_sgpr_gptr_u4 gp = exl3_to_sgpr_gptr_u4(p);
    return __builtin_amdgcn_make_buffer_rsrc(
        const_cast<uint4 __attribute__((address_space(1)))*>(gp), 0, 0xFFFFFFFFu, 0x31004000u);
}
__device__ __forceinline__ uint4 exl3_buf_load_u4(exl3_buf_rsrc_t rsrc, uint32_t voff_b, uint32_t soff_b) {
    typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
    const u32x4_t v = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff_b, soff_b, 0);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
#else
#define EXL3_HAS_RAW_BUF_B128 0
#endif

__device__ __forceinline__ exl3_sgpr_gptr_u32 exl3_to_sgpr_gptr(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
    return reinterpret_cast<exl3_sgpr_gptr_u32>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
#else
    return p;
#endif
}

// Raw buffer resource load helper for gfx11/gfx12: keeps trellis base in SGPRs,
// uses 32-bit unsigned byte voffset (0 v_add_co / 0 64-bit VGPR address pairs!),
// preserves s_clause, and is fully tracked by SIInsertWaitcnts.
// 0x31004000 matches AMD CK CK_BUFFER_RESOURCE_3RD_DWORD for gfx11 & gfx12.
__device__ __forceinline__ uint32_t exl3_bf_load_u32_gptr(exl3_sgpr_gptr_u32 tpg, uint32_t dword_off) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b32) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__) || \
     defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    const __amdgpu_buffer_rsrc_t rsrc = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<uint32_t __attribute__((address_space(1)))*>(tpg), 0, 0xFFFFFFFFu, 0x31004000u);
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc, dword_off << 2, 0, 0);
#else
    return tpg[dword_off];
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b32) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b64) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__) || \
     defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
#define EXL3_HAS_RAW_BUF_B32_B64 1
using exl3_buf_rsrc_u32_t = __amdgpu_buffer_rsrc_t;
__device__ __forceinline__ exl3_buf_rsrc_u32_t exl3_make_buf_rsrc_u32(const uint32_t* p) {
    const exl3_sgpr_gptr_u32 gp = exl3_to_sgpr_gptr(p);
    return __builtin_amdgcn_make_buffer_rsrc(
        const_cast<uint32_t __attribute__((address_space(1)))*>(gp), 0, 0xFFFFFFFFu, 0x31004000u);
}
__device__ __forceinline__ uint32_t exl3_bf_load_u32_rsrc(
    exl3_buf_rsrc_u32_t rsrc, uint32_t dword_off, uint32_t soff_b) {
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc, dword_off << 2, soff_b, 0);
}
__device__ __forceinline__ void exl3_bf_load_u64_rsrc(
    exl3_buf_rsrc_u32_t rsrc, uint32_t dword_off, uint32_t soff_b, uint32_t& d0, uint32_t& d1) {
    typedef uint32_t u32x2_t __attribute__((ext_vector_type(2)));
    const u32x2_t v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, dword_off << 2, soff_b, 0);
    d0 = v[0];
    d1 = v[1];
}
#else
#define EXL3_HAS_RAW_BUF_B32_B64 0
#endif

__device__ __forceinline__ void exl3_bf_load_u64_gptr(
    exl3_sgpr_gptr_u32 tpg, uint32_t dword_off, uint32_t& d0, uint32_t& d1) {
#if EXL3_HAS_RAW_BUF_B32_B64
    const __amdgpu_buffer_rsrc_t rsrc = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<uint32_t __attribute__((address_space(1)))*>(tpg), 0, 0xFFFFFFFFu, 0x31004000u);
    exl3_bf_load_u64_rsrc(rsrc, dword_off, 0u, d0, d1);
#else
    typedef uint64_t __attribute__((aligned(4))) u64_a4_t;
    const uint64_t v = *reinterpret_cast<const u64_a4_t*>(tpg + dword_off);
    d0 = static_cast<uint32_t>(v);
    d1 = static_cast<uint32_t>(v >> 32);
#endif
}

// 5 bpw coalesced fetch. The 40-word tile splits into 8 groups of 4 lanes; lane L = 4j + r loads the word
// pair {5j + r, 5j + r + 1} with one 8-byte load. Its two 31-bit windows then need at most one extra word,
// 5j - 1 (r = 0) or 5j (r = 1), and lane L - 1 already holds it: one ds_bpermute replaces 4 gather loads.
#if defined(__HIP_DEVICE_COMPILE__)
typedef uint64_t __attribute__((aligned(4))) exl3_u64_a4;
using exl3_sgpr_gptr_u64_a4 = const exl3_u64_a4 __attribute__((address_space(1)))*;
#else
typedef uint64_t __attribute__((aligned(4))) exl3_u64_a4;
using exl3_sgpr_gptr_u64_a4 = const exl3_u64_a4*;
#endif

__device__ __forceinline__ uint32_t exl3_bf5_word_off(int lane_id) {
    return static_cast<uint32_t>(lane_id) + (static_cast<uint32_t>(lane_id) >> 2);
}

__device__ __forceinline__ void exl3_bf5_load(exl3_sgpr_gptr_u32 tpg, int lane_id, uint32_t& d0, uint32_t& d1) {
    const uint64_t v = *reinterpret_cast<exl3_sgpr_gptr_u64_a4>(tpg + exl3_bf5_word_off(lane_id));
    d0 = static_cast<uint32_t>(v);
    d1 = static_cast<uint32_t>(v >> 32);
}

// Word that lane (L + 1) & 31 needs from lane L.
__device__ __forceinline__ uint32_t exl3_bf5_send_word(uint32_t d0, uint32_t d1, int lane_id) {
    return ((lane_id & 3) == 3) ? d1 : d0;
}

// Rebuilds the {off[0..3]} words of BiasFreeLanePlan<5>. raw[2] differs from tile[off[2]] only for r = 3,
// where sh[1] == 0 makes the funnel shift ignore it.
__device__ __forceinline__ void exl3_bf5_raw_with_u0(uint32_t d0, uint32_t d1, uint32_t u0, int lane_id, uint32_t* raw) {
    const bool lo_half = (lane_id & 2) == 0;
    raw[0] = lo_half ? u0 : d0;
    raw[1] = lo_half ? d0 : d1;
    raw[2] = d0;
    raw[3] = d1;
}

__device__ __forceinline__ void exl3_bf_decode_5bit_with_u0(
    uint32_t d0, uint32_t d1, uint32_t u0, int lane_id, const BiasFreeLanePlan<5>& pl,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    uint32_t raw[4];
    exl3_bf5_raw_with_u0(d0, d1, u0, lane_id, raw);
    dq8_biasfree_from_regs<5>(raw, pl, a0, a1, a2, a3);
}

template <int K_BITS>
__device__ __forceinline__ void exl3_bf_prefetch_1tile_gptr(
    exl3_sgpr_gptr_u32 tpg, int lane_id, const BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3
) {
    if constexpr (K_BITS == 1) {
        d0 = exl3_bf_load_u32_gptr(tpg, pl.off[0]);
        d1 = exl3_bf_load_u32_gptr(tpg, pl.off[1]);
    } else if constexpr (K_BITS == 15) {
        d0 = exl3_bf_load_u32_gptr(tpg, pl.off[0]);
        d1 = exl3_bf_load_u32_gptr(tpg, pl.off[1]);
    } else if constexpr (K_BITS == 2) {
        d0 = (lane_id < 16) ? exl3_bf_load_u32_gptr(tpg, static_cast<uint32_t>(lane_id)) : 0u;
    } else if constexpr (K_BITS == 25 || K_BITS == 3) {
        // pl.off[2] is always either pl.off[0] (sh[0] >= 14) or pl.off[1] (sh[0] < 14): 2 loads only!
        d0 = exl3_bf_load_u32_gptr(tpg, pl.off[0]);
        d1 = exl3_bf_load_u32_gptr(tpg, pl.off[1]);
    } else if constexpr (K_BITS == 35 || K_BITS == 6) {
        d0 = exl3_bf_load_u32_gptr(tpg, pl.off[0]);
        d1 = exl3_bf_load_u32_gptr(tpg, pl.off[1]);
        d2 = exl3_bf_load_u32_gptr(tpg, pl.off[2]);
    } else if constexpr (K_BITS == 4) {
        d0 = exl3_bf_load_u32_gptr(tpg, static_cast<uint32_t>(lane_id));
    } else if constexpr (K_BITS == 5) {
        (void)d2; (void)d3;
        exl3_bf_load_u64_gptr(tpg, exl3_bf5_word_off(lane_id), d0, d1);
    } else if constexpr (K_BITS == 8) {
        exl3_bf_load_u64_gptr(tpg, static_cast<uint32_t>(lane_id) << 1, d0, d1);
    }
}

#if EXL3_HAS_RAW_BUF_B32_B64
template <int K_BITS>
__device__ __forceinline__ void exl3_bf_prefetch_1tile_rsrc(
    exl3_buf_rsrc_u32_t rsrc, uint32_t soff_b, int lane_id, const BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3
) {
    if constexpr (K_BITS == 1 || K_BITS == 15) {
        d0 = exl3_bf_load_u32_rsrc(rsrc, pl.off[0], soff_b);
        d1 = exl3_bf_load_u32_rsrc(rsrc, pl.off[1], soff_b);
    } else if constexpr (K_BITS == 2) {
        d0 = (lane_id < 16) ? exl3_bf_load_u32_rsrc(rsrc, static_cast<uint32_t>(lane_id), soff_b) : 0u;
    } else if constexpr (K_BITS == 25 || K_BITS == 3) {
        d0 = exl3_bf_load_u32_rsrc(rsrc, pl.off[0], soff_b);
        d1 = exl3_bf_load_u32_rsrc(rsrc, pl.off[1], soff_b);
    } else if constexpr (K_BITS == 35 || K_BITS == 6) {
        d0 = exl3_bf_load_u32_rsrc(rsrc, pl.off[0], soff_b);
        d1 = exl3_bf_load_u32_rsrc(rsrc, pl.off[1], soff_b);
        d2 = exl3_bf_load_u32_rsrc(rsrc, pl.off[2], soff_b);
    } else if constexpr (K_BITS == 4) {
        d0 = exl3_bf_load_u32_rsrc(rsrc, static_cast<uint32_t>(lane_id), soff_b);
    } else if constexpr (K_BITS == 5) {
        (void)d2; (void)d3;
        exl3_bf_load_u64_rsrc(rsrc, exl3_bf5_word_off(lane_id), soff_b, d0, d1);
    } else if constexpr (K_BITS == 8) {
        exl3_bf_load_u64_rsrc(rsrc, static_cast<uint32_t>(lane_id) << 1, soff_b, d0, d1);
    }
}
#endif

template <int K_BITS>
__device__ __forceinline__ void exl3_bf_prefetch_1tile(
    const uint32_t* tp, int lane_id, const BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3
) {
    exl3_bf_prefetch_1tile_gptr<K_BITS>(exl3_to_sgpr_gptr(tp), lane_id, pl, d0, d1, d2, d3);
}

__device__ __forceinline__ void exl3_bf_decode_2bit_with_u(
    uint32_t u_lo, uint32_t u_hi, int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t sh  = (lane_id & 1) ? 0u : 16u;
    const uint32_t val = __funnelshift_r(u_lo, u_hi, sh);
    a0 = decode_mul1_biasfree_pair_u32<false, false>(val >> 14, val >> 12);
    a2 = decode_mul1_biasfree_pair_u32<false, false>(val >> 10, val >> 8);
    a1 = decode_mul1_biasfree_pair_u32<false, false>(val >> 6,  val >> 4);
    a3 = decode_mul1_biasfree_pair_u32<false, false>(val >> 2,  val);
}

__device__ __forceinline__ void exl3_bf_decode_4bit_with_u0(
    uint32_t d0, uint32_t u0, const BiasFreeLanePlan<4>& pl,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t raw[2] = {u0, d0};
    dq8_biasfree_from_regs<4>(raw, pl, a0, a1, a2, a3);
}

__device__ __forceinline__ void exl3_bf_decode_8bit_with_u0(
    uint32_t d0, uint32_t d1, uint32_t u0, const BiasFreeLanePlan<8>& pl,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t raw[3] = {u0, d0, d1};
    dq8_biasfree_from_regs<8>(raw, pl, a0, a1, a2, a3);
}

template <int K_BITS>
__device__ __forceinline__ void exl3_bf_decode_1tile(
    uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
    int lane_id, const BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    if constexpr (K_BITS == 1 || K_BITS == 15) {
        (void)d2; (void)d3; (void)lane_id;
        const uint32_t raw[2] = {d0, d1};
        dq8_biasfree_from_regs<K_BITS>(raw, pl, a0, a1, a2, a3);
    } else if constexpr (K_BITS == 2) {
        (void)d1; (void)d2; (void)d3; (void)pl;
        dq8_biasfree_2bit_from_reg(d0, lane_id, a0, a1, a2, a3);
    } else if constexpr (K_BITS == 25 || K_BITS == 3) {
        (void)d2; (void)d3; (void)lane_id;
        const uint32_t raw[3] = {d0, d1, (pl.sh[0] >= 14u) ? d0 : d1};
        dq8_biasfree_from_regs<K_BITS>(raw, pl, a0, a1, a2, a3);
    } else if constexpr (K_BITS == 35 || K_BITS == 6) {
        (void)d3; (void)lane_id;
        const uint32_t raw[3] = {d0, d1, d2};
        dq8_biasfree_from_regs<K_BITS>(raw, pl, a0, a1, a2, a3);
    } else if constexpr (K_BITS == 4) {
        (void)d1; (void)d2; (void)d3;
        const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, d0, (lane_id + 31) & 31);
        const uint32_t raw[2] = {u0, d0};
        dq8_biasfree_from_regs<4>(raw, pl, a0, a1, a2, a3);
    } else if constexpr (K_BITS == 5) {
        (void)d2; (void)d3;
        const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, exl3_bf5_send_word(d0, d1, lane_id), (lane_id + 31) & 31);
        exl3_bf_decode_5bit_with_u0(d0, d1, u0, lane_id, pl, a0, a1, a2, a3);
    } else if constexpr (K_BITS == 8) {
        (void)d2; (void)d3;
        const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, d1, (lane_id + 31) & 31);
        const uint32_t raw[3] = {u0, d0, d1};
        dq8_biasfree_from_regs<8>(raw, pl, a0, a1, a2, a3);
    }
}

template <int K_BITS>
__device__ __forceinline__ void exl3_bf_prefetch_2tile_gptr(
    exl3_sgpr_gptr_u32 tpg0, exl3_sgpr_gptr_u32 tpg1, int lane_id, const BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& bw0, uint32_t& bw1,
    uint32_t& c00, uint32_t& c01, uint32_t& c02,
    uint32_t& c10, uint32_t& c11, uint32_t& c12
) {
    if constexpr (K_BITS == 1 || K_BITS == 15) {
        bw0 = exl3_bf_load_u32_gptr(tpg0, pl.off[0]); bw1 = exl3_bf_load_u32_gptr(tpg0, pl.off[1]);
        c00 = exl3_bf_load_u32_gptr(tpg1, pl.off[0]); c01 = exl3_bf_load_u32_gptr(tpg1, pl.off[1]);
    } else if constexpr (K_BITS == 2) {
        bw0 = (lane_id < 16) ? tpg0[static_cast<uint32_t>(lane_id)] : 0u;
        bw1 = (lane_id < 16) ? tpg1[static_cast<uint32_t>(lane_id)] : 0u;
    } else if constexpr (K_BITS == 25 || K_BITS == 3) {
        bw0 = exl3_bf_load_u32_gptr(tpg0, pl.off[0]); bw1 = exl3_bf_load_u32_gptr(tpg0, pl.off[1]);
        c00 = exl3_bf_load_u32_gptr(tpg1, pl.off[0]); c01 = exl3_bf_load_u32_gptr(tpg1, pl.off[1]);
    } else if constexpr (K_BITS == 35 || K_BITS == 6) {
        c00 = exl3_bf_load_u32_gptr(tpg0, pl.off[0]); c01 = exl3_bf_load_u32_gptr(tpg0, pl.off[1]); c02 = exl3_bf_load_u32_gptr(tpg0, pl.off[2]);
        c10 = exl3_bf_load_u32_gptr(tpg1, pl.off[0]); c11 = exl3_bf_load_u32_gptr(tpg1, pl.off[1]); c12 = exl3_bf_load_u32_gptr(tpg1, pl.off[2]);
    } else if constexpr (K_BITS == 4) {
        bw0 = tpg0[static_cast<uint32_t>(lane_id)];
        bw1 = tpg1[static_cast<uint32_t>(lane_id)];
    } else if constexpr (K_BITS == 5) {
        exl3_bf5_load(tpg0, lane_id, bw0, bw1); // decoded from {bw0, bw1}
        exl3_bf5_load(tpg1, lane_id, c02, c10); // decoded from {c02, c10}
    } else if constexpr (K_BITS == 8) {
        const uint64_t v8_0 = reinterpret_cast<exl3_sgpr_gptr_u64>(tpg0)[static_cast<uint32_t>(lane_id)];
        const uint64_t v8_1 = reinterpret_cast<exl3_sgpr_gptr_u64>(tpg1)[static_cast<uint32_t>(lane_id)];
        c00 = static_cast<uint32_t>(v8_0); c01 = static_cast<uint32_t>(v8_0 >> 32);
        c10 = static_cast<uint32_t>(v8_1); c11 = static_cast<uint32_t>(v8_1 >> 32);
    }
}

template <int K_BITS>
__device__ __forceinline__ void exl3_bf_prefetch_2tile(
    const uint32_t* tp, size_t kt_stride_u32, int lane_id, const BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& bw0, uint32_t& bw1,
    uint32_t& c00, uint32_t& c01, uint32_t& c02,
    uint32_t& c10, uint32_t& c11, uint32_t& c12
) {
    exl3_bf_prefetch_2tile_gptr<K_BITS>(
        exl3_to_sgpr_gptr(tp), exl3_to_sgpr_gptr(tp + kt_stride_u32),
        lane_id, pl, bw0, bw1, c00, c01, c02, c10, c11, c12);
}

__device__ __forceinline__ wmma_fv8_t wmma_f16_f32_fast(wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(NEFON_HIP_WMMA_GFX11) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return wmma_f16_f32_16x16x16(a, b, c);
#endif
}

// ROCm/hrx-system#3582 bank-conflict-free v_wmma_f32_16x16x16_f16 for DB prefill (2x4 tile).
// Matches proven nemochonk_moe_pool.cu:3645-3669 bank coloring:
//   C/D: wacc[0..1][0..3] in v[0:63]   (8-VGPR aligned -> bank 0; C+1 -> bank 1)
//   A  : fa[0..1]         in v[66:81]  (v[66:73], v[74:81] -> bank 2)
//   B  : fb[0..3]         in v[83:114] (v[83:90]..v[107:114] -> bank 3; eliminates v_dual_mov copies!)
// Keeps v64, v65, v82 free as scalar gaps.
#define EXL3_DB_WMMA_BF_CASE(MVAL, NVAL, AVAL, BVAL, CR, AR, BR) \
    if constexpr (MI == (MVAL) && NI == (NVAL) && A_SLOT == (AVAL) && B_SLOT == (BVAL)) { \
        asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+{" CR "}"(c) : "{" AR "}"(a), "{" BR "}"(b)); \
    }

template <int MI, int NI, int A_SLOT = MI, int B_SLOT = NI>
__device__ __forceinline__ wmma_fv8_t exl3_wmma_f16_f32_db_bank_free(
    wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(NEFON_DISABLE_WMMA_BANK_COLOR) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    static_assert(MI >= 0 && MI < 2 && NI >= 0 && NI < 4 && A_SLOT >= 0 && A_SLOT < 2 && B_SLOT >= 0 && B_SLOT < 4,
                  "Invalid DB WMMA bank-colored register slot");
    EXL3_DB_WMMA_BF_CASE(0, 0, 0, 0, "v[0:7]",   "v[66:73]", "v[83:90]")
    else EXL3_DB_WMMA_BF_CASE(0, 1, 0, 1, "v[8:15]",  "v[66:73]", "v[91:98]")
    else EXL3_DB_WMMA_BF_CASE(0, 2, 0, 0, "v[16:23]", "v[66:73]", "v[83:90]")
    else EXL3_DB_WMMA_BF_CASE(0, 3, 0, 1, "v[24:31]", "v[66:73]", "v[91:98]")
    else EXL3_DB_WMMA_BF_CASE(0, 2, 0, 2, "v[16:23]", "v[66:73]", "v[99:106]")
    else EXL3_DB_WMMA_BF_CASE(0, 3, 0, 3, "v[24:31]", "v[66:73]", "v[107:114]")
    else EXL3_DB_WMMA_BF_CASE(1, 0, 1, 0, "v[32:39]", "v[74:81]", "v[83:90]")
    else EXL3_DB_WMMA_BF_CASE(1, 1, 1, 1, "v[40:47]", "v[74:81]", "v[91:98]")
    else EXL3_DB_WMMA_BF_CASE(1, 2, 1, 0, "v[48:55]", "v[74:81]", "v[83:90]")
    else EXL3_DB_WMMA_BF_CASE(1, 3, 1, 1, "v[56:63]", "v[74:81]", "v[91:98]")
    else EXL3_DB_WMMA_BF_CASE(1, 2, 1, 2, "v[48:55]", "v[74:81]", "v[99:106]")
    else EXL3_DB_WMMA_BF_CASE(1, 3, 1, 3, "v[56:63]", "v[74:81]", "v[107:114]")
    else { c = wmma_f16_f32_fast(a, b, c); }
    return c;
#else
    return wmma_f16_f32_fast(a, b, c);
#endif
}
#undef EXL3_DB_WMMA_BF_CASE

// Clean wrapper: keeps proven bit-exact v_mul_lo_u32 + v_dot4_i32_iu8 decode path.
// (u24 split was proven bit-exact but A/B tested slower on gfx1100.)
__device__ __forceinline__ void dq8_mul1_4bit_reg_fast(
    uint32_t b, int lane_id, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    dq8_mul1_4bit_reg_mma_a(b, lane_id, a0, a1, a2, a3);
}

__device__ __forceinline__ void dq8_mul1_5bit_from_regs_fast(
    uint32_t lo0, uint32_t hi0, uint32_t lo1, uint32_t hi1,
    const Dq5LaneMeta& m, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    dq8_mul1_5bit_from_regs(lo0, hi0, lo1, hi1, m, a0, a1, a2, a3);
}

__device__ __forceinline__ void dq8_mul1_6bit_from_regs_fast(
    uint32_t u0, uint32_t u1, uint32_t u2,
    const Dq6LaneMeta& m, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    dq8_mul1_6bit_from_regs(u0, u1, u2, m, a0, a1, a2, a3);
}

// Vectorized K=8 decode from prefetched uint2 (matches dq8_exl3_8bit_vara_mma_a bit-for-bit).
__device__ __forceinline__ void dq8_exl3_8bit_from_u2_fast(
    uint2 v, int lane_id, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t u1 = v.x;
    const uint32_t u2 = v.y;
    const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, u2, (lane_id + 31) & 31);
    const uint32_t w0 = __funnelshift_r(u1, u0, 24u) & 0xFFFFu;
    const uint32_t w1 = u1 >> 16;
    const uint32_t w2 = (u1 >> 8) & 0xFFFFu;
    const uint32_t w3 = u1 & 0xFFFFu;
    const uint32_t w4 = __funnelshift_r(u2, u1, 24u) & 0xFFFFu;
    const uint32_t w5 = u2 >> 16;
    const uint32_t w6 = (u2 >> 8) & 0xFFFFu;
    const uint32_t w7 = u2 & 0xFFFFu;
    const half2 f00 = decode_mul1_2_u16(w0, w1);
    const half2 f01 = decode_mul1_2_u16(w2, w3);
    const half2 f10 = decode_mul1_2_u16(w4, w5);
    const half2 f11 = decode_mul1_2_u16(w6, w7);
    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// W15-6: Bank-conflict-free STRIDE_K=32 XOR swizzle for double-buffered WMMA A/B tiles.
// Maps row-pair ((row >> 1) & 3) into 16B chunk index c8 in [0..3], keeping 16B alignment
// and guaranteeing 1-way (0 bank conflicts) across ds_write_b128 (A), ds_write_b32 (B), and
// ds_read_b128 (ld_wmma_hv_swz), while shrinking BM=128 LDS from 40 KiB -> 32 KiB EXACT
// (3 -> 4 CTAs/WGP = 6 -> 8 waves/SIMD on gfx1100!) and BM=256 LDS from 60 KiB -> 48 KiB.
__device__ __forceinline__ int exl3_db_col_swz(int row, int c8) {
    return (c8 ^ ((row >> 1) & 3)) << 3;
}

__device__ __forceinline__ wmma_hv_t ld_wmma_hv_swz(const half* row_ptr, int row, int ks) {
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const int hi = (static_cast<int>(threadIdx.x) & 31) >> 4;
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + exl3_db_col_swz(row, ks * 2 + hi));
    return __builtin_bit_cast(wmma_hv_t, a);
#else
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + exl3_db_col_swz(row, ks * 2));
    const uint4 b = *reinterpret_cast<const uint4*>(row_ptr + exl3_db_col_swz(row, ks * 2 + 1));
    const wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_hv_t, v);
#endif
}

// Execute 2x4 BM=256 K-step with preloaded fa[0..1] + fb[0] and 4 bank-3 B slots (v[83:114], 0 copies).
// Matches proven nemochonk_moe_pool.cu:3652-3659 layout (all 4 ds_load_b128 issue into final B slots).
// BANK_COLOR=false keeps unpinned fb[2] ping-pong (used only for !BIAS_FREE 1b/2b to avoid 40B spills).
template <bool BANK_COLOR = true>
__device__ __forceinline__ void exl3_db_bm256_wmma_from_preloaded(
    const half (&sB)[128][32], int br0, int l16, int ks,
    const wmma_hv_t (&fa)[2], wmma_hv_t (&fb)[2], wmma_fv8_t (&wacc)[2][4]
) {
    if constexpr (BANK_COLOR) {
        const wmma_hv_t fb1 = ld_wmma_hv_swz(&sB[br0 + 16][0], l16, ks);
        const wmma_hv_t fb2 = ld_wmma_hv_swz(&sB[br0 + 32][0], l16, ks);
        const wmma_hv_t fb3 = ld_wmma_hv_swz(&sB[br0 + 48][0], l16, ks);
        wacc[0][0] = exl3_wmma_f16_f32_db_bank_free<0, 0, 0, 0>(fa[0], fb[0], wacc[0][0]);
        wacc[1][0] = exl3_wmma_f16_f32_db_bank_free<1, 0, 1, 0>(fa[1], fb[0], wacc[1][0]);
        wacc[0][1] = exl3_wmma_f16_f32_db_bank_free<0, 1, 0, 1>(fa[0], fb1,   wacc[0][1]);
        wacc[1][1] = exl3_wmma_f16_f32_db_bank_free<1, 1, 1, 1>(fa[1], fb1,   wacc[1][1]);
        wacc[0][2] = exl3_wmma_f16_f32_db_bank_free<0, 2, 0, 2>(fa[0], fb2,   wacc[0][2]);
        wacc[1][2] = exl3_wmma_f16_f32_db_bank_free<1, 2, 1, 2>(fa[1], fb2,   wacc[1][2]);
        wacc[0][3] = exl3_wmma_f16_f32_db_bank_free<0, 3, 0, 3>(fa[0], fb3,   wacc[0][3]);
        wacc[1][3] = exl3_wmma_f16_f32_db_bank_free<1, 3, 1, 3>(fa[1], fb3,   wacc[1][3]);
    } else {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            if (ni + 1 < 4) fb[(ni + 1) & 1] = ld_wmma_hv_swz(&sB[br0 + (ni + 1) * 16][0], l16, ks);
            const wmma_hv_t fbc = fb[ni & 1];
            wacc[0][ni] = wmma_f16_f32_fast(fa[0], fbc, wacc[0][ni]);
            wacc[1][ni] = wmma_f16_f32_fast(fa[1], fbc, wacc[1][ni]);
        }
    }
}

__device__ __forceinline__ void dq8_mul1_2bit_from_reg_fast(
    uint32_t reg_b, int lane_id, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    dq8_mul1_2bit_reg_mma_a(reg_b, lane_id, a0, a1, a2, a3);
}

__device__ __forceinline__ void dq8_mul1_3bit_from_regs_fast(
    uint32_t u0, uint32_t u1, uint32_t u2,
    const Dq3LaneMeta& m, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t lo  = __funnelshift_r(u2, u1, m.sh);
    const uint32_t mid = __funnelshift_r(u1, u0, m.sh);
    uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    HF_FSHF_IMM(s, lo, mid, 18);
    w7 = lo & 0xFFFFu;
    HF_BFE16_IMM(w6, lo, 3);
    HF_BFE16_IMM(w5, lo, 6);
    HF_BFE16_IMM(w4, lo, 9);
    HF_BFE16_IMM(w3, lo, 12);
    HF_BFE16_IMM(w2, lo, 15);
    w1 = s & 0xFFFFu;
    HF_BFE16_IMM(w0, s, 3);
    const half2 f00 = decode_mul1_2_u16(w0, w1);
    const half2 f01 = decode_mul1_2_u16(w2, w3);
    const half2 f10 = decode_mul1_2_u16(w4, w5);
    const half2 f11 = decode_mul1_2_u16(w6, w7);
    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

template <int KA>
__device__ __forceinline__ void dq8_half_mul1_from_regs_fast(
    uint32_t a7, uint32_t b7, uint32_t a3w, uint32_t b3w,
    const DqHalfLaneMeta<KA>& m, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t s7 = (m.p0 >> 10) & 31u;
    const uint32_t s3 = (m.p0 >> 25) & 31u;
    const uint32_t t7 = __funnelshift_r(b7, a7, s7);
    const uint32_t w7 = t7 & 0xFFFFu;
    const uint32_t w6 = exl3_bfe16_const<KA + 1>(t7);
    const uint32_t w5 = exl3_bfe16_const<2 * KA + 1>(t7);
    const uint32_t w4 = exl3_bfe16_const<3 * KA + 2>(t7);
    const uint32_t t3 = __funnelshift_r(b3w, a3w, s3);
    const uint32_t w3 = t3 & 0xFFFFu;
    const uint32_t w2 = exl3_bfe16_const<KA + 1>(t3);
    const uint32_t w1 = exl3_bfe16_const<2 * KA + 1>(t3);
    const uint32_t w0 = exl3_bfe16_const<3 * KA + 2>(t3);
    const half2 f00 = decode_mul1_2_u16(w0, w1);
    const half2 f01 = decode_mul1_2_u16(w2, w3);
    const half2 f10 = decode_mul1_2_u16(w4, w5);
    const half2 f11 = decode_mul1_2_u16(w6, w7);
    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// ============================================================================
// 1a-HIP. Double-Buffered Overlapped WMMA EXL3 Prefill GEMM (BM={64,128}, BN=128, BK=32)
//         - Ping-pong swizzled A[2][BM][32] + B[2][128][32] -> ONLY 1 __syncthreads() per BK=32!
//           BM=128 uses 32,768 B LDS exact (4 CTAs/WGP = 32 waves/WGP = 8 waves/SIMD on gfx1100!).
//         - Issues global loads for kb+32 BEFORE ks=0 WMMAs, dequantizes into nxt buffer
//           between ks=0 and ks=1 WMMAs -> hides both global memory AND dequant/LDS latency
//           across ALL K_BITS in {2, 3, 4, 5, 6, 8, 15, 25, 35}!
//         - At BM=128, each dequantized B tile is reused across 128 M-rows (2x less dequant ALU/FLOP!).
// ============================================================================
template <int K_BITS, int BM, bool OUT_FP32, bool FUSE_RELU2_WHT = false, bool BIAS_FREE = true>
__global__ __launch_bounds__(256)
void exl3_prefill_gemm_hip_db_kernel(
    const half* __restrict__ x_rot,       // [M, K] row-major FP16
    const uint16_t* __restrict__ trellis, // [K/16, N/16, 16 * K_BITS]
    const half* __restrict__ svh,         // [N] FP16
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int M, int K, int N,
    int y_row_stride = 0,
    const half* __restrict__ w2_suh = nullptr,
    float clamp_scale = 0.0f
) {
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STRIDE_K = BK;      // 32 halfs = 64 B (16B aligned, XOR-swizzled 1-way LDS!)
    constexpr int BM_TILES = BM / 64; // 1 or 2
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);

    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    const int bn = tile_n * BN;
    const int bm = tile_m * BM;
    if (bn >= N || bm >= M) return;

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;   // 0..7
    const int lane_id  = tid & 31;   // 0..31
    const int warp_m   = warp_id >> 1; // 0..3
    const int warp_n   = warp_id & 1;  // 0..1
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2; // 0..7
    const int tid_in_g = lane_id & 3;  // 0..3

    union alignas(16) SharedMem {
        struct {
            half A[2][BM][STRIDE_K]; // 8 KiB (BM=64) or 16 KiB (BM=128)
            half B[2][BN][STRIDE_K]; // 16 KiB -> 24 or 32 KiB exact!
        } gemm;
        float ep[64][BN];            // 32 KiB
    };
    __shared__ SharedMem smem;

    wmma_fv8_t wacc[BM_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wacc[mi][ni] = wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int n_tiles_total = N >> 4;
    const int nt_base = bn >> 4;
    const Dq3LaneMeta m3(lane_id);
    const Dq5LaneMeta m5(lane_id);
    const Dq6LaneMeta m6(lane_id);
    constexpr int HALF_KA = (K_BITS == 15) ? 1 : ((K_BITS == 35) ? 3 : 2);
    const DqHalfLaneMeta<HALF_KA> mh(lane_id);
    const BiasFreeLanePlan<K_BITS> bf_pl = make_biasfree_lane_plan<K_BITS>(lane_id);
    (void)m3; (void)mh; (void)bf_pl;

    float a_sum[BM_TILES];
    #pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) a_sum[mi] = 0.0f;

    const int bn0    = warp_id * 16 + group_id;
    const int bn1    = bn0 + 8;
    const int k_in8  = tid_in_g * 2;
    const int b_col0 = exl3_db_col_swz(bn0, 0) + k_in8;
    const int b_col1 = exl3_db_col_swz(bn0, 1) + k_in8;
    const int b_col2 = exl3_db_col_swz(bn0, 2) + k_in8;
    const int b_col3 = exl3_db_col_swz(bn0, 3) + k_in8;

    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = trellis_u32 + static_cast<size_t>(nt_base + warp_id) * TILE_U32;

    // 256 threads load 64x32 halfs (256 uint4s) in 1 load/thread (BM=64) or 2 loads/thread (BM=128)!
    const int r0_a   = tid >> 2;       // 0..63
    const int c_a8   = tid & 3;        // 0..3
    const int c_a    = c_a8 << 3;      // 0, 8, 16, 24
    const int a_swz  = exl3_db_col_swz(r0_a, c_a8);
    bool v_a[BM_TILES];
    const half* a_ptr[BM_TILES];
    #pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        const int gr = bm + mi * 64 + r0_a;
        v_a[mi] = (gr < M);
        a_ptr[mi] = v_a[mi] ? (x_rot + static_cast<size_t>(gr) * K + c_a) : x_rot;
    }

    auto prefetch_trellis_2tile = [&](const uint32_t* tp,
                                      uint32_t& bw0, uint32_t& bw1,
                                      uint32_t& c00, uint32_t& c01, uint32_t& c02,
                                      uint32_t& c10, uint32_t& c11, uint32_t& c12) {
        if constexpr (BIAS_FREE) {
            exl3_bf_prefetch_2tile<K_BITS>(tp, kt_stride_u32, lane_id, bf_pl,
                                           bw0, bw1, c00, c01, c02, c10, c11, c12);
        } else if constexpr (K_BITS == 2) {
            bw0 = (lane_id < 16) ? __ldg(tp + 0 * kt_stride_u32 + lane_id) : 0u;
            bw1 = (lane_id < 16) ? __ldg(tp + 1 * kt_stride_u32 + lane_id) : 0u;
        } else if constexpr (K_BITS == 3) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            c00 = __ldg(tp  + m3.idx0); c01 = __ldg(tp  + m3.idx1); c02 = __ldg(tp  + m3.idx2);
            c10 = __ldg(tp1 + m3.idx0); c11 = __ldg(tp1 + m3.idx1); c12 = __ldg(tp1 + m3.idx2);
        } else if constexpr (K_BITS == 4) {
            bw0 = __ldg(tp + 0 * kt_stride_u32 + lane_id);
            bw1 = __ldg(tp + 1 * kt_stride_u32 + lane_id);
        } else if constexpr (K_BITS == 5) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            bw0 = __ldg(tp  + m5.idx0[0]); bw1 = __ldg(tp  + m5.idx2[0]);
            c00 = __ldg(tp  + m5.idx0[1]); c01 = __ldg(tp  + m5.idx2[1]);
            c02 = __ldg(tp1 + m5.idx0[0]); c10 = __ldg(tp1 + m5.idx2[0]);
            c11 = __ldg(tp1 + m5.idx0[1]); c12 = __ldg(tp1 + m5.idx2[1]);
        } else if constexpr (K_BITS == 6) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            c00 = __ldg(tp  + m6.idx0); c01 = __ldg(tp  + m6.idx1); c02 = __ldg(tp  + m6.idx2);
            c10 = __ldg(tp1 + m6.idx0); c11 = __ldg(tp1 + m6.idx1); c12 = __ldg(tp1 + m6.idx2);
        } else if constexpr (K_BITS == 8) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            const uint2 v8_0 = __ldg(reinterpret_cast<const uint2*>(tp)  + lane_id);
            const uint2 v8_1 = __ldg(reinterpret_cast<const uint2*>(tp1) + lane_id);
            c00 = v8_0.x; c01 = v8_0.y;
            c10 = v8_1.x; c11 = v8_1.y;
        } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 35) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            const uint32_t lo7 = mh.p0 & 31u;
            const uint32_t hi7 = (mh.p0 >> 5) & 31u;
            const uint32_t lo3 = (mh.p0 >> 15) & 31u;
            const uint32_t hi3 = (mh.p0 >> 20) & 31u;
            bw0 = __ldg(tp  + lo7); bw1 = __ldg(tp  + hi7);
            c00 = __ldg(tp  + lo3); c01 = __ldg(tp  + hi3);
            c02 = __ldg(tp1 + lo7); c10 = __ldg(tp1 + hi7);
            c11 = __ldg(tp1 + lo3); c12 = __ldg(tp1 + hi3);
        }
    };

    auto dequant_store_b = [&](int buf, const uint32_t* tp_base, uint32_t bw0, uint32_t bw1,
                               uint32_t c00, uint32_t c01, uint32_t c02,
                               uint32_t c10, uint32_t c11, uint32_t c12,
                               uint32_t c13 = 0u, uint32_t c14 = 0u) {
        (void)c13; (void)c14;
        uint32_t a0, a1, a2, a3;
        if constexpr (BIAS_FREE) {
            (void)tp_base;
            if constexpr (K_BITS == 1 || K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
                exl3_bf_decode_1tile<K_BITS>(bw0, bw1, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 2 || K_BITS == 4) {
                exl3_bf_decode_1tile<K_BITS>(bw0, 0u, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 35 || K_BITS == 6) {
                exl3_bf_decode_1tile<K_BITS>(c00, c01, c02, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 5) {
                exl3_bf_decode_1tile<K_BITS>(bw0, bw1, c00, c01, lane_id, bf_pl, a0, a1, a2, a3);
            } else { // K_BITS == 8
                exl3_bf_decode_1tile<K_BITS>(c00, c01, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            }
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            if constexpr (K_BITS == 1 || K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
                exl3_bf_decode_1tile<K_BITS>(c00, c01, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 2 || K_BITS == 4) {
                exl3_bf_decode_1tile<K_BITS>(bw1, 0u, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 35 || K_BITS == 6) {
                exl3_bf_decode_1tile<K_BITS>(c10, c11, c12, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 5) {
                exl3_bf_decode_1tile<K_BITS>(c02, c10, c11, c12, lane_id, bf_pl, a0, a1, a2, a3);
            } else { // K_BITS == 8
                exl3_bf_decode_1tile<K_BITS>(c10, c11, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            }
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 2) {
            (void)tp_base; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            dq8_mul1_2bit_from_reg_fast(bw0, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_2bit_from_reg_fast(bw1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 3) {
            (void)tp_base; (void)bw0; (void)bw1;
            dq8_mul1_3bit_from_regs_fast(c00, c01, c02, m3, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_3bit_from_regs_fast(c10, c11, c12, m3, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 4) {
            (void)tp_base; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            dq8_mul1_4bit_reg_fast(bw0, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_4bit_reg_fast(bw1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 5) {
            (void)tp_base;
            dq8_mul1_5bit_from_regs_fast(bw0, bw1, c00, c01, m5, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_5bit_from_regs_fast(c02, c10, c11, c12, m5, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 6) {
            (void)tp_base; (void)bw0; (void)bw1;
            dq8_mul1_6bit_from_regs_fast(c00, c01, c02, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_6bit_from_regs_fast(c10, c11, c12, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 8) {
            (void)tp_base; (void)bw0; (void)bw1; (void)c02; (void)c12;
            dq8_exl3_8bit_from_u2_fast(make_uint2(c00, c01), lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_exl3_8bit_from_u2_fast(make_uint2(c10, c11), lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 35) {
            (void)tp_base;
            dq8_half_mul1_from_regs_fast<HALF_KA>(bw0, bw1, c00, c01, mh, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_half_mul1_from_regs_fast<HALF_KA>(c02, c10, c11, c12, mh, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else {
            (void)bw0; (void)bw1; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            dq8_mul1_bits_mma_a<K_BITS>(tp_base, lane_id, m5, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_bits_mma_a<K_BITS>(tp_base + kt_stride_u32, lane_id, m5, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        }
    };

    // Prologue: load & dequant kb = 0 into buf = 0
    {
        #pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            const uint4 av = v_a[mi] ? __ldg(reinterpret_cast<const uint4*>(a_ptr[mi])) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.gemm.A[0][mi * 64 + r0_a][a_swz]) = av;
            if constexpr (BIAS_FREE) a_sum[mi] = exl3_sum_u4_f16(av, a_sum[mi]);
        }
        uint32_t bw0 = 0u, bw1 = 0u, c00 = 0u, c01 = 0u, c02 = 0u, c10 = 0u, c11 = 0u, c12 = 0u;
        prefetch_trellis_2tile(tp_col, bw0, bw1, c00, c01, c02, c10, c11, c12);
        dequant_store_b(0, tp_col, bw0, bw1, c00, c01, c02, c10, c11, c12);
    }
    cta_lds_barrier();

    // Peeled branchless double-buffered loop with compile-time buffer parity (CUR/NXT -> constant LDS offsets!)
    // + uniform FULL_M fast-path (eliminates all v_mov 0 clears, exec-mask splits, and 64-bit pointer multiplies!).
    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;
    const size_t kt_stride_2 = kt_stride_u32 << 1;

    // W17-2: Single-step runtime buf^=1 loop + FULL_M fast-path + sched_barrier(0)
    // (eliminates LLVM 2x-unroll live-range blowup: drops BM=128 B=5 27 VGPR spills -> 0
    // and keeps VGPRs <= 192 for max WGP occupancy on gfx1100!).
    const half* ap0 = a_ptr[0] + BK;
    const half* ap1 = (BM_TILES > 1 ? a_ptr[BM_TILES - 1] : a_ptr[0]) + BK;
    const uint32_t* tp_n = tp_col + kt_stride_2;
    uint32_t tp_s_lo = 0u, tp_s_hi = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (BIAS_FREE) {
        const uint64_t tp_a = reinterpret_cast<uint64_t>(tp_n);
        tp_s_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tp_a));
        tp_s_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tp_a >> 32));
    }
#else
    if constexpr (BIAS_FREE) {
        const uint64_t tp_a = reinterpret_cast<uint64_t>(tp_n);
        tp_s_lo = static_cast<uint32_t>(tp_a);
        tp_s_hi = static_cast<uint32_t>(tp_a >> 32);
    }
#endif
    const uint64_t kt_stride_b   = static_cast<uint64_t>(kt_stride_u32) * sizeof(uint32_t);
    const uint64_t kt_stride_2_b = static_cast<uint64_t>(kt_stride_2) * sizeof(uint32_t);
    int buf = 0;

    // W20-1: in-place refilled prefetch registers (see exl3_prefill_gemm_hip_db_bm256_kernel).
    uint4 a_reg[BM_TILES];
    #pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) a_reg[mi] = make_uint4(0u, 0u, 0u, 0u);
    uint32_t bw0 = 0u, bw1 = 0u, c00 = 0u, c01 = 0u, c02 = 0u, c10 = 0u, c11 = 0u, c12 = 0u;
    auto issue_prefetch = [&]() {
        // Rows past M alias row 0 (a_ptr = x_rot), so the load is always valid; step() zeroes them.
        if constexpr (BIAS_FREE) {
            const uint64_t base0 = static_cast<uint64_t>(tp_s_lo) | (static_cast<uint64_t>(tp_s_hi) << 32);
            const exl3_sgpr_gptr_u32 tpg0 = reinterpret_cast<exl3_sgpr_gptr_u32>(base0);
            const exl3_sgpr_gptr_u32 tpg1 = reinterpret_cast<exl3_sgpr_gptr_u32>(base0 + kt_stride_b);
            exl3_bf_prefetch_2tile_gptr<K_BITS>(tpg0, tpg1, lane_id, bf_pl,
                                                bw0, bw1, c00, c01, c02, c10, c11, c12);
            a_reg[0] = __ldg(reinterpret_cast<const uint4*>(ap0));
            if constexpr (BM_TILES > 1) a_reg[1] = __ldg(reinterpret_cast<const uint4*>(ap1));
        } else {
            a_reg[0] = __ldg(reinterpret_cast<const uint4*>(ap0));
            if constexpr (BM_TILES > 1) a_reg[1] = __ldg(reinterpret_cast<const uint4*>(ap1));
            prefetch_trellis_2tile(tp_n, bw0, bw1, c00, c01, c02, c10, c11, c12);
        }
    };
    // HAS_NEXT=false is the last buffered step: consume only. Keeping the refill unconditional inside the
    // loop lets the prefetch registers coalesce across the back-edge.
    auto step = [&]<bool FULL_M, bool HAS_NEXT>() {
        const int cur = buf;
        const int nxt = buf ^ 1;
        buf = nxt;

        // Stage B: ks = 0 WMMA on cur buffer with ping-pong fb prefetch
        {
            wmma_hv_t fa[BM_TILES];
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                fa[mi] = ld_wmma_hv_swz(&smem.gemm.A[cur][mi * 64 + ar0][0], l16, 0);
            }
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + 0 * 16][0], l16, 0);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni + 1 < 4) {
                    fb[(ni + 1) & 1] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + (ni + 1) * 16][0], l16, 0);
                }
                const wmma_hv_t fbc = fb[ni & 1];
                #pragma unroll
                for (int mi = 0; mi < BM_TILES; ++mi) {
                    wacc[mi][ni] = wmma_f16_f32_fast(fa[mi], fbc, wacc[mi][ni]);
                }
            }
        }
        exl3_sched_barrier();

        uint32_t bp0 = 0u, bp1 = 0u, bp2 = 0u, bp3 = 0u;
        if constexpr (BIAS_FREE && K_BITS == 4) {
            bp0 = __shfl_sync(0xFFFFFFFFu, bw0, (lane_id + 31) & 31);
            bp1 = __shfl_sync(0xFFFFFFFFu, bw1, (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 8) {
            bp0 = __shfl_sync(0xFFFFFFFFu, c01, (lane_id + 31) & 31);
            bp1 = __shfl_sync(0xFFFFFFFFu, c11, (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 2) {
            const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 1);
            const uint32_t i_hi = (i_lo + 15u) & 15u;
            bp0 = __shfl_sync(0xFFFFFFFFu, bw0, i_lo);
            bp1 = __shfl_sync(0xFFFFFFFFu, bw0, i_hi);
            bp2 = __shfl_sync(0xFFFFFFFFu, bw1, i_lo);
            bp3 = __shfl_sync(0xFFFFFFFFu, bw1, i_hi);
            exl3_sched_barrier();
        }

        // Stage C: Store A[nxt] (+ accumulate row sum for bias-free col-0 compensation) + dequant B[nxt]
        if constexpr (!FULL_M) {
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                if (!v_a[mi]) a_reg[mi] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            *reinterpret_cast<uint4*>(&smem.gemm.A[nxt][mi * 64 + r0_a][a_swz]) = a_reg[mi];
            if constexpr (BIAS_FREE) a_sum[mi] = exl3_sum_u4_f16(a_reg[mi], a_sum[mi]);
        }
        // Issue the ks=1 LDS reads now so their latency hides behind the dequant VALU.
        wmma_hv_t fa1[BM_TILES];
        #pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            fa1[mi] = ld_wmma_hv_swz(&smem.gemm.A[cur][mi * 64 + ar0][0], l16, 1);
        }
        wmma_hv_t fb1[2];
        fb1[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0][0], l16, 1);
        exl3_sched_barrier();
        if constexpr (BIAS_FREE && (K_BITS == 2 || K_BITS == 4 || K_BITS == 8)) {
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 4) exl3_bf_decode_4bit_with_u0(bw0, bp0, bf_pl, a0, a1, a2, a3);
            else if constexpr (K_BITS == 8) exl3_bf_decode_8bit_with_u0(c00, c01, bp0, bf_pl, a0, a1, a2, a3);
            else exl3_bf_decode_2bit_with_u(bp0, bp1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col1]) = a3;
            if constexpr (K_BITS == 4) exl3_bf_decode_4bit_with_u0(bw1, bp1, bf_pl, a0, a1, a2, a3);
            else if constexpr (K_BITS == 8) exl3_bf_decode_8bit_with_u0(c10, c11, bp1, bf_pl, a0, a1, a2, a3);
            else exl3_bf_decode_2bit_with_u(bp2, bp3, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col3]) = a3;
        } else {
            dequant_store_b(nxt, tp_n, bw0, bw1, c00, c01, c02, c10, c11, c12);
        }
        exl3_sched_barrier();
        if constexpr (HAS_NEXT) {
            ap0 += BK; ap1 += BK;
            if constexpr (BIAS_FREE) {
                const uint64_t nxt_tp = (static_cast<uint64_t>(tp_s_lo) | (static_cast<uint64_t>(tp_s_hi) << 32)) + kt_stride_2_b;
                tp_s_lo = static_cast<uint32_t>(nxt_tp);
                tp_s_hi = static_cast<uint32_t>(nxt_tp >> 32);
            } else {
                tp_n += kt_stride_2;
            }
            issue_prefetch();
        }
        exl3_sched_barrier_relaxed();

        // Stage D: ks = 1 WMMA on cur buffer with ping-pong fb prefetch
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            if (ni + 1 < 4) {
                fb1[(ni + 1) & 1] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + (ni + 1) * 16][0], l16, 1);
            }
            const wmma_hv_t fbc = fb1[ni & 1];
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                wacc[mi][ni] = wmma_f16_f32_fast(fa1[mi], fbc, wacc[mi][ni]);
            }
        }
        cta_lds_barrier();
    };
    if (K > BK) {
        issue_prefetch();
        if (bm + BM <= M) {
            for (int kb = 0; kb + 2 * BK < K; kb += BK) step.template operator()<true, true>();
        } else {
            for (int kb = 0; kb + 2 * BK < K; kb += BK) step.template operator()<false, true>();
        }
        step.template operator()<false, false>(); // shared tail (masks rows past M at run time)
    }

    // Peeled final BK=32 iteration (no global prefetch, no dequant, no branch!)
    if (K > 0) {
        const int cur = ((K - BK) >> 5) & 1;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma_hv_t fa[BM_TILES];
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                fa[mi] = ld_wmma_hv_swz(&smem.gemm.A[cur][mi * 64 + ar0][0], l16, ks);
            }
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + 0 * 16][0], l16, ks);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni + 1 < 4) {
                    fb[(ni + 1) & 1] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + (ni + 1) * 16][0], l16, ks);
                }
                const wmma_hv_t fbc = fb[ni & 1];
                #pragma unroll
                for (int mi = 0; mi < BM_TILES; ++mi) {
                    wacc[mi][ni] = wmma_f16_f32_fast(fa[mi], fbc, wacc[mi][ni]);
                }
            }
        }
        cta_lds_barrier();
    }

    // Epilogue: WHT-128 + svh in BM_TILES x 64-row halves reusing smem.ep[64][128]!
    // ZERO extra LDS for bias-free x_sum: each warp already holds a_sum for its exact 8 epilogue rows!
    if constexpr (BIAS_FREE) {
        #pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 1);
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 2);
        }
    }
    const int col4 = lane_id << 2;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0_raw = __low2float(s0);
    const float sv0 = BIAS_FREE ? (sv0_raw * EXL3_MUL1_KINV_F32) : sv0_raw;
    const float sv1 = BIAS_FREE ? (__high2float(s0) * EXL3_MUL1_KINV_F32) : __high2float(s0);
    const float sv2 = BIAS_FREE ? (__low2float(s1)  * EXL3_MUL1_KINV_F32) : __low2float(s1);
    const float sv3 = BIAS_FREE ? (__high2float(s1) * EXL3_MUL1_KINV_F32) : __high2float(s1);
    const float col0_bias_sv = (BIAS_FREE && lane_id == 0)
        ? (EXL3_MUL1_WHT128_BIAS_SCALED * WHT128_RSCALE * sv0_raw)
        : 0.0f;
    float u0 = 1.0f, u1 = 1.0f, u2 = 1.0f, u3 = 1.0f;
    float tanh_exp_scale = 0.0f;
    if constexpr (FUSE_RELU2_WHT) {
        tanh_exp_scale = exl3_tanh_exp_scale(clamp_scale);
        const uint2 uv = __ldg(reinterpret_cast<const uint2*>(w2_suh + bn + col4));
        const half2 uh0 = *reinterpret_cast<const half2*>(&uv.x);
        const half2 uh1 = *reinterpret_cast<const half2*>(&uv.y);
        u0 = __low2float(uh0); u1 = __high2float(uh0);
        u2 = __low2float(uh1); u3 = __high2float(uh1);
    }

    #pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        if (bm + mi * 64 >= M) break;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c = warp_n * 64 + ni * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = warp_m * 16 + wmma_acc_row(i, hi);
                smem.ep[r][c] = wacc[mi][ni][i];
            }
        }
        cta_lds_barrier();

        #pragma unroll FUSE_RELU2_WHT ? 1 : 8
        for (int rr = 0; rr < 8; ++rr) {
            const int ep_r = warp_id * 8 + rr;
            const int g_r  = bm + mi * 64 + ep_r;
            if (g_r < M) {
                float4 f = *reinterpret_cast<const float4*>(&smem.ep[ep_r][col4]);
                float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                wht128_warp_f32(v0, v1, v2, v3, lane_id);
                if constexpr (BIAS_FREE) {
                    const float row_xsum = __shfl_sync(0xFFFFFFFFu, a_sum[mi], rr << 2);
                    v0 = fmaf(row_xsum, col0_bias_sv, v0 * sv0);
                    v1 *= sv1; v2 *= sv2; v3 *= sv3;
                } else {
                    v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
                }
                if constexpr (FUSE_RELU2_WHT) {
                    v0 = exl3_clamped_relu2_f32(v0, clamp_scale, tanh_exp_scale) * u0;
                    v1 = exl3_clamped_relu2_f32(v1, clamp_scale, tanh_exp_scale) * u1;
                    v2 = exl3_clamped_relu2_f32(v2, clamp_scale, tanh_exp_scale) * u2;
                    v3 = exl3_clamped_relu2_f32(v3, clamp_scale, tanh_exp_scale) * u3;
                    wht128_warp_f32(v0, v1, v2, v3, lane_id);
                }
                const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N);
                const size_t dst_off = static_cast<size_t>(g_r) * y_stride + bn + col4;
                if constexpr (OUT_FP32) {
                    *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
                } else {
                    uint2 o;
                    half2 h0 = __floats2half2_rn(v0, v1);
                    half2 h1 = __floats2half2_rn(v2, v3);
                    o.x = *reinterpret_cast<const uint32_t*>(&h0);
                    o.y = *reinterpret_cast<const uint32_t*>(&h1);
                    *reinterpret_cast<uint2*>(y_f16 + dst_off) = o;
                }
            }
        }
        if (mi + 1 < BM_TILES && bm + (mi + 1) * 64 < M) cta_lds_barrier();
    }
}

// ============================================================================
// 1a-HIP-256. 512-thread Double-Buffered WMMA EXL3 Prefill GEMM (BM=256, BN=128, BK=32)
//             - 16 warps (8 warp_m x 2 warp_n) -> 1 tile (8 weights/thread) dequant per warp!
//             - 2x LESS dequant VALU/FLOP + 2x LESS trellis prefetch regs vs BM=128!
//             - Swizzled 48 KiB LDS (down from 60 KiB, fits 2 CTAs/WGP = 32 waves/WGP = 8 waves/SIMD!).
//             - Software-prefetched trellis loads across ALL K_BITS in {2, 3, 4, 5, 6, 8, 15, 25, 35}!
// ============================================================================
template <int K_BITS, bool OUT_FP32, bool FUSE_RELU2_WHT = false, bool BIAS_FREE = true>
__global__ __launch_bounds__(512)
void exl3_prefill_gemm_hip_db_bm256_kernel(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int M, int K, int N,
    int y_row_stride = 0,
    const half* __restrict__ w2_suh = nullptr,
    float clamp_scale = 0.0f
) {
    constexpr int BM = 256;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STRIDE_K = BK; // 32 halfs = 64 B (16B aligned, XOR-swizzled 1-way LDS!)
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);

    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    const int bn = tile_n * BN;
    const int bm = tile_m * BM;
    if (bn >= N || bm >= M) return;

    const int tid      = threadIdx.x;  // 0..511
    const int warp_id  = tid >> 5;     // 0..15
    const int lane_id  = tid & 31;     // 0..31
    const int warp_m   = warp_id >> 1; // 0..7
    const int warp_n   = warp_id & 1;  // 0..1
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    union alignas(16) SharedMem {
        struct {
            half A[2][BM][STRIDE_K]; // 32 KiB
            half B[2][BN][STRIDE_K]; // 16 KiB -> 48 KiB total (down from 60 KiB)!
        } gemm;
        struct {
            float ep[64][BN];        // 32 KiB
            float x_sum[BM];         // 1 KiB -> 33 KiB <= 48 KiB (ZERO extra LDS!)
        } ep_s;
    };
    __shared__ SharedMem smem;

    wmma_fv8_t wacc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wacc[mi][ni] = wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int n_tiles_total = N >> 4;
    const int nt_base = bn >> 4;
    const Dq3LaneMeta m3(lane_id);
    const Dq5LaneMeta m5(lane_id);
    const Dq6LaneMeta m6(lane_id);
    constexpr int HALF_KA = (K_BITS == 15) ? 1 : ((K_BITS == 35) ? 3 : 2);
    const DqHalfLaneMeta<HALF_KA> mh(lane_id);
    const BiasFreeLanePlan<K_BITS> bf_pl = make_biasfree_lane_plan<K_BITS>(lane_id);
    (void)m3; (void)mh; (void)bf_pl;

    float a_sum[2] = {0.0f, 0.0f};

    // 16 warps map 1:1 to 8 N-tiles x 2 K-tiles!
    const int nt_loc = warp_id >> 1; // 0..7
    const int kt_loc = warp_id & 1;  // 0..1
    const int bn0    = nt_loc * 16 + group_id;
    const int bn1    = bn0 + 8;
    const int k_in8  = tid_in_g * 2;
    const int b_col0 = exl3_db_col_swz(bn0, kt_loc * 2) + k_in8;
    const int b_col1 = exl3_db_col_swz(bn0, kt_loc * 2 + 1) + k_in8;

    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = trellis_u32 + static_cast<size_t>(kt_loc) * kt_stride_u32
                                         + static_cast<size_t>(nt_base + nt_loc) * TILE_U32;

    // 512 threads load 256x32 halfs (1024 uint4s) -> 2 loads/thread!
    const int r0_a  = tid >> 2;       // 0..127
    const int c_a8  = tid & 3;        // 0..3
    const int c_a   = c_a8 << 3;      // 0, 8, 16, 24
    const int a_swz = exl3_db_col_swz(r0_a, c_a8);
    bool v_a[2];
    const half* a_ptr[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gr = bm + mi * 128 + r0_a;
        v_a[mi] = (gr < M);
        a_ptr[mi] = v_a[mi] ? (x_rot + static_cast<size_t>(gr) * K + c_a) : x_rot;
    }

    auto prefetch_trellis_1tile = [&](const uint32_t* tp,
                                      uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        if constexpr (BIAS_FREE) {
            exl3_bf_prefetch_1tile<K_BITS>(tp, lane_id, bf_pl, d0, d1, d2, d3);
        } else if constexpr (K_BITS == 2) {
            d0 = (lane_id < 16) ? __ldg(tp + lane_id) : 0u;
        } else if constexpr (K_BITS == 3) {
            d0 = __ldg(tp + m3.idx0); d1 = __ldg(tp + m3.idx1); d2 = __ldg(tp + m3.idx2);
        } else if constexpr (K_BITS == 4) {
            d0 = __ldg(tp + lane_id);
        } else if constexpr (K_BITS == 5) {
            d0 = __ldg(tp + m5.idx0[0]); d1 = __ldg(tp + m5.idx2[0]);
            d2 = __ldg(tp + m5.idx0[1]); d3 = __ldg(tp + m5.idx2[1]);
        } else if constexpr (K_BITS == 6) {
            d0 = __ldg(tp + m6.idx0); d1 = __ldg(tp + m6.idx1); d2 = __ldg(tp + m6.idx2);
        } else if constexpr (K_BITS == 8) {
            const uint2 v8 = __ldg(reinterpret_cast<const uint2*>(tp) + lane_id);
            d0 = v8.x; d1 = v8.y;
        } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 35) {
            d0 = __ldg(tp + (mh.p0 & 31u));
            d1 = __ldg(tp + ((mh.p0 >> 5) & 31u));
            d2 = __ldg(tp + ((mh.p0 >> 15) & 31u));
            d3 = __ldg(tp + ((mh.p0 >> 20) & 31u));
        }
    };

    auto dequant_store_1tile = [&](int buf, const uint32_t* tp_base,
                                   uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
        uint32_t a0, a1, a2, a3;
        if constexpr (BIAS_FREE) {
            (void)tp_base;
            exl3_bf_decode_1tile<K_BITS>(d0, d1, d2, d3, lane_id, bf_pl, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 2) {
            (void)tp_base; (void)d1; (void)d2; (void)d3;
            dq8_mul1_2bit_from_reg_fast(d0, lane_id, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 3) {
            (void)tp_base; (void)d3;
            dq8_mul1_3bit_from_regs_fast(d0, d1, d2, m3, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 4) {
            (void)tp_base; (void)d1; (void)d2; (void)d3;
            dq8_mul1_4bit_reg_fast(d0, lane_id, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 5) {
            (void)tp_base;
            dq8_mul1_5bit_from_regs_fast(d0, d1, d2, d3, m5, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 6) {
            (void)tp_base; (void)d3;
            dq8_mul1_6bit_from_regs_fast(d0, d1, d2, m6, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 8) {
            (void)tp_base; (void)d2; (void)d3;
            dq8_exl3_8bit_from_u2_fast(make_uint2(d0, d1), lane_id, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 35) {
            (void)tp_base;
            dq8_half_mul1_from_regs_fast<HALF_KA>(d0, d1, d2, d3, mh, a0, a1, a2, a3);
        } else {
            (void)d0; (void)d1; (void)d2; (void)d3;
            dq8_mul1_bits_mma_a<K_BITS>(tp_base, lane_id, m5, m6, a0, a1, a2, a3);
        }
        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
    };

    // Prologue
    {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const uint4 av = v_a[mi] ? __ldg(reinterpret_cast<const uint4*>(a_ptr[mi])) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.gemm.A[0][mi * 128 + r0_a][a_swz]) = av;
            if constexpr (BIAS_FREE) a_sum[mi] = exl3_sum_u4_f16(av, a_sum[mi]);
        }
        uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        prefetch_trellis_1tile(tp_col, d0, d1, d2, d3);
        dequant_store_1tile(0, tp_col, d0, d1, d2, d3);
    }
    cta_lds_barrier();

    // Peeled branchless main loop with compile-time buffer parity (CUR/NXT -> constant LDS offsets!)
    // + uniform FULL_M fast-path (eliminates 8 v_mov 0 clears, 2 exec-mask splits, and 64-bit pointer mul!).
    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;
    const size_t kt_stride_2 = kt_stride_u32 << 1;

    // W17-2: Single-step runtime buf^=1 loop + FULL_M fast-path + sched_barrier(0)
    // (matches bm256_splitk_kernel's ~173 VGPR profile -> 2 CTAs/WGP = 8 waves/SIMD on gfx1100!).
    const half* ap0 = a_ptr[0] + BK;
    const half* ap1 = a_ptr[1] + BK;
    const uint32_t* tp_n = tp_col + kt_stride_2;
#if EXL3_HAS_RAW_BUF_B32_B64
    const exl3_buf_rsrc_u32_t tp_rsrc = exl3_make_buf_rsrc_u32(tp_n);
    const uint32_t tp_step_b = static_cast<uint32_t>(kt_stride_2 * sizeof(uint32_t));
    uint32_t tp_soff_b = 0u;
#else
    exl3_sgpr_gptr_u32 tpg_n = BIAS_FREE ? exl3_to_sgpr_gptr(tp_n) : nullptr;
#endif
    int buf = 0;

    // W20-1: one set of prefetch registers, refilled in place. The tile for step kb+64 is issued right
    // after kb+32 is consumed (mid-iteration), so each load has 16 WMMAs + an LDS barrier to land
    // instead of 8, without a second register set or a back-edge copy that would force a vmcnt wait.
    // W22-4 / W23-D: issue trellis FIRST in vmcnt FIFO (SGPR base + raw_buffer_load_b32 for
    // 1/15/25/3/35/5/6, saddr global_load for 2/4/8) and hoist ds_bpermute_b32 for 2/4/8 ahead of
    // A[nxt] stores + fa1/fb1[0] ds_load_b128 so dequant never stalls on lgkmcnt(0).
    // W27-4: On FULL_M=true path, use warp-uniform SGPR base pointers (ap0_u4/ap1_u4) with one shared
    // 32-bit v_off (kills 4x v_add_co/v_add_co_ci + 3 VGPRs/step) and compile-time 2-step CUR/NXT unroll
    // (kills 12x v_lshl_or/v_add_nc LDS offset VALUs/step via constant hardware ds_* offset immediates).
    // W30-LA: All BIAS_FREE trellis loads (incl. 2/4/5/8) use SGPR raw_buffer_load_b32/b64 + scalar soff_b,
    // and all 2x4 BM=256 WMMAs use #3582 bank-colored v[0:63]/v[66:81]/v[83:98] with ping-ponged fb[2].
    uint4 a_reg[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
    auto issue_prefetch_tail = [&]() {
        // Rows past M alias row 0 (a_ptr = x_rot), so the load is always valid; step() zeroes them.
        if constexpr (BIAS_FREE) {
#if EXL3_HAS_RAW_BUF_B32_B64
            exl3_bf_prefetch_1tile_rsrc<K_BITS>(tp_rsrc, tp_soff_b, lane_id, bf_pl, d0, d1, d2, d3);
#else
            exl3_bf_prefetch_1tile_gptr<K_BITS>(tpg_n, lane_id, bf_pl, d0, d1, d2, d3);
#endif
            exl3_sched_barrier_relaxed(); // keep LLVM from clustering the A loads ahead of the trellis
            a_reg[0] = __ldg(reinterpret_cast<const uint4*>(ap0));
            a_reg[1] = __ldg(reinterpret_cast<const uint4*>(ap1));
        } else {
            a_reg[0] = __ldg(reinterpret_cast<const uint4*>(ap0));
            a_reg[1] = __ldg(reinterpret_cast<const uint4*>(ap1));
            prefetch_trellis_1tile(tp_n, d0, d1, d2, d3);
        }
    };
    auto step_body = [&]<bool FULL_M, int CUR, bool HAS_NEXT, typename PrefetchFn>(PrefetchFn&& pf_fn) {
        constexpr int cur = (CUR >= 0) ? CUR : 0;
        const int rt_cur = (CUR >= 0) ? cur : buf;
        const int rt_nxt = (CUR >= 0) ? (cur ^ 1) : (buf ^ 1);
        if constexpr (CUR < 0) buf = rt_nxt;

        // ks = 0 WMMA with ping-pong fb (bank-colored #3582)
        {
            wmma_hv_t fa[2];
            fa[0] = ld_wmma_hv_swz(&smem.gemm.A[rt_cur][ar0][0], l16, 0);
            fa[1] = ld_wmma_hv_swz(&smem.gemm.A[rt_cur][128 + ar0][0], l16, 0);
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[rt_cur][br0][0], l16, 0);
            exl3_db_bm256_wmma_from_preloaded<BIAS_FREE || (K_BITS != 1 && K_BITS != 2)>(smem.gemm.B[rt_cur], br0, l16, 0, fa, fb, wacc);
        }
        exl3_sched_barrier();

        uint32_t d_u0 = 0u, d_u1 = 0u;
        if constexpr (BIAS_FREE && K_BITS == 4) {
            d_u0 = __shfl_sync(0xFFFFFFFFu, d0, (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 8) {
            d_u0 = __shfl_sync(0xFFFFFFFFu, d1, (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 5) {
            d_u0 = __shfl_sync(0xFFFFFFFFu, exl3_bf5_send_word(d0, d1, lane_id), (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 2) {
            const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 1);
            const uint32_t i_hi = (i_lo + 15u) & 15u;
            d_u0 = __shfl_sync(0xFFFFFFFFu, d0, i_lo);
            d_u1 = __shfl_sync(0xFFFFFFFFu, d0, i_hi);
            exl3_sched_barrier();
        }
        // Stage C: Store A[nxt] (+ accumulate row sum) + dequant 1 B tile into nxt buffer!
        if constexpr (!FULL_M) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (!v_a[mi]) a_reg[mi] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        *reinterpret_cast<uint4*>(&smem.gemm.A[rt_nxt][r0_a][a_swz])       = a_reg[0];
        *reinterpret_cast<uint4*>(&smem.gemm.A[rt_nxt][128 + r0_a][a_swz]) = a_reg[1];
        if constexpr (BIAS_FREE) {
            a_sum[0] = exl3_sum_u4_f16(a_reg[0], a_sum[0]);
            a_sum[1] = exl3_sum_u4_f16(a_reg[1], a_sum[1]);
        }
        // Issue the ks=1 LDS reads now so their latency hides behind the dequant VALU.
        wmma_hv_t fa1[2];
        fa1[0] = ld_wmma_hv_swz(&smem.gemm.A[rt_cur][ar0][0], l16, 1);
        fa1[1] = ld_wmma_hv_swz(&smem.gemm.A[rt_cur][128 + ar0][0], l16, 1);
        wmma_hv_t fb1[2];
        fb1[0] = ld_wmma_hv_swz(&smem.gemm.B[rt_cur][br0][0], l16, 1);
        exl3_sched_barrier();
        if constexpr (BIAS_FREE && (K_BITS == 2 || K_BITS == 4 || K_BITS == 5 || K_BITS == 8)) {
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 4) exl3_bf_decode_4bit_with_u0(d0, d_u0, bf_pl, a0, a1, a2, a3);
            else if constexpr (K_BITS == 8) exl3_bf_decode_8bit_with_u0(d0, d1, d_u0, bf_pl, a0, a1, a2, a3);
            else if constexpr (K_BITS == 5) exl3_bf_decode_5bit_with_u0(d0, d1, d_u0, lane_id, bf_pl, a0, a1, a2, a3);
            else exl3_bf_decode_2bit_with_u(d_u0, d_u1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[rt_nxt][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[rt_nxt][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[rt_nxt][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[rt_nxt][bn1][b_col1]) = a3;
        } else {
            dequant_store_1tile(rt_nxt, tp_n, d0, d1, d2, d3);
        }
        exl3_sched_barrier();
        if constexpr (HAS_NEXT) {
            if constexpr (BIAS_FREE) {
#if EXL3_HAS_RAW_BUF_B32_B64
                tp_soff_b += tp_step_b;
#else
                tpg_n += kt_stride_2;
#endif
            } else {
                tp_n += kt_stride_2;
            }
            pf_fn();
        }
        exl3_sched_barrier_relaxed();

        // ks = 1 WMMA with ping-pong fb (bank-colored #3582)
        exl3_db_bm256_wmma_from_preloaded<BIAS_FREE || (K_BITS != 1 && K_BITS != 2)>(smem.gemm.B[rt_cur], br0, l16, 1, fa1, fb1, wacc);
        cta_lds_barrier();
    };
    if (K > BK) {
        if (bm + 256 <= M) {
#if EXL3_HAS_RAW_BUF_B128
            const exl3_buf_rsrc_t ap0_rsrc = exl3_make_buf_rsrc_u4(
                reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(bm) * K + BK));
            const exl3_buf_rsrc_t ap1_rsrc = exl3_make_buf_rsrc_u4(
                reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(bm + 128) * K + BK));
            const uint32_t a_byte_off = static_cast<uint32_t>((static_cast<size_t>(r0_a) * K + c_a) * sizeof(half));
            uint32_t a_kb_off = 0u;
            auto issue_prefetch_full = [&]() {
                if constexpr (BIAS_FREE) {
#if EXL3_HAS_RAW_BUF_B32_B64
                    exl3_bf_prefetch_1tile_rsrc<K_BITS>(tp_rsrc, tp_soff_b, lane_id, bf_pl, d0, d1, d2, d3);
#else
                    exl3_bf_prefetch_1tile_gptr<K_BITS>(tpg_n, lane_id, bf_pl, d0, d1, d2, d3);
#endif
                    exl3_sched_barrier_relaxed();
                    a_reg[0] = exl3_buf_load_u4(ap0_rsrc, a_byte_off, a_kb_off);
                    a_reg[1] = exl3_buf_load_u4(ap1_rsrc, a_byte_off, a_kb_off);
                } else {
                    a_reg[0] = exl3_buf_load_u4(ap0_rsrc, a_byte_off, a_kb_off);
                    a_reg[1] = exl3_buf_load_u4(ap1_rsrc, a_byte_off, a_kb_off);
                    prefetch_trellis_1tile(tp_n, d0, d1, d2, d3);
                }
            };
            auto step_full_adv = [&]() {
                a_kb_off += static_cast<uint32_t>(BK * sizeof(half));
                issue_prefetch_full();
            };
#else
            exl3_sgpr_gptr_u4 ap0_u4 = exl3_to_sgpr_gptr_u4(
                reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(bm) * K + BK));
            exl3_sgpr_gptr_u4 ap1_u4 = exl3_to_sgpr_gptr_u4(
                reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(bm + 128) * K + BK));
            const uint32_t a_u4_off = static_cast<uint32_t>((static_cast<size_t>(r0_a) * K + c_a) >> 3);
            auto issue_prefetch_full = [&]() {
                if constexpr (BIAS_FREE) {
#if EXL3_HAS_RAW_BUF_B32_B64
                    exl3_bf_prefetch_1tile_rsrc<K_BITS>(tp_rsrc, tp_soff_b, lane_id, bf_pl, d0, d1, d2, d3);
#else
                    exl3_bf_prefetch_1tile_gptr<K_BITS>(tpg_n, lane_id, bf_pl, d0, d1, d2, d3);
#endif
                    exl3_sched_barrier_relaxed();
                    a_reg[0] = ap0_u4[a_u4_off];
                    a_reg[1] = ap1_u4[a_u4_off];
                } else {
                    a_reg[0] = ap0_u4[a_u4_off];
                    a_reg[1] = ap1_u4[a_u4_off];
                    prefetch_trellis_1tile(tp_n, d0, d1, d2, d3);
                }
            };
            auto step_full_adv = [&]() {
                ap0_u4 += (BK >> 3);
                ap1_u4 += (BK >> 3);
                issue_prefetch_full();
            };
#endif
            issue_prefetch_full();
            int kb = 0;
            for (; kb + 3 * BK < K; kb += 2 * BK) {
                step_body.template operator()<true, 0, true>(step_full_adv);
                step_body.template operator()<true, 1, true>(step_full_adv);
            }
            if (kb + 2 * BK < K) {
                step_body.template operator()<true, 0, true>(step_full_adv);
                step_body.template operator()<true, 1, false>(step_full_adv);
            } else {
                step_body.template operator()<true, 0, false>(step_full_adv);
            }
        } else {
            auto step_tail_adv = [&]() {
                ap0 += BK;
                ap1 += BK;
                issue_prefetch_tail();
            };
            issue_prefetch_tail();
            for (int kb = 0; kb + 2 * BK < K; kb += BK) {
                step_body.template operator()<false, -1, true>(step_tail_adv);
            }
            step_body.template operator()<false, -1, false>(step_tail_adv);
        }
    }

    // Peeled final BK=32 iteration
    if (K > 0) {
        const int cur = ((K - BK) >> 5) & 1;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma_hv_t fa[2];
            fa[0] = ld_wmma_hv_swz(&smem.gemm.A[cur][ar0][0], l16, ks);
            fa[1] = ld_wmma_hv_swz(&smem.gemm.A[cur][128 + ar0][0], l16, ks);
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0][0], l16, ks);
            exl3_db_bm256_wmma_from_preloaded<BIAS_FREE || (K_BITS != 1 && K_BITS != 2)>(smem.gemm.B[cur], br0, l16, ks, fa, fb, wacc);
        }
        cta_lds_barrier();
    }

    // Epilogue: 4 passes of 64 rows reusing smem.ep_s.ep[64][128] + ep_s.x_sum[256] (0 extra LDS, 0 extra barriers!)
    if constexpr (BIAS_FREE) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 1);
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 2);
            if (tid_in_g == 0) smem.ep_s.x_sum[mi * 128 + r0_a] = a_sum[mi];
        }
    }
    const int col4 = lane_id << 2;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0_raw = __low2float(s0);
    const float sv0 = BIAS_FREE ? (sv0_raw * EXL3_MUL1_KINV_F32) : sv0_raw;
    const float sv1 = BIAS_FREE ? (__high2float(s0) * EXL3_MUL1_KINV_F32) : __high2float(s0);
    const float sv2 = BIAS_FREE ? (__low2float(s1)  * EXL3_MUL1_KINV_F32) : __low2float(s1);
    const float sv3 = BIAS_FREE ? (__high2float(s1) * EXL3_MUL1_KINV_F32) : __high2float(s1);
    const float col0_bias_sv = (BIAS_FREE && lane_id == 0)
        ? (EXL3_MUL1_WHT128_BIAS_SCALED * WHT128_RSCALE * sv0_raw)
        : 0.0f;
    float u0 = 1.0f, u1 = 1.0f, u2 = 1.0f, u3 = 1.0f;
    float tanh_exp_scale = 0.0f;
    if constexpr (FUSE_RELU2_WHT) {
        tanh_exp_scale = exl3_tanh_exp_scale(clamp_scale);
        const uint2 uv = __ldg(reinterpret_cast<const uint2*>(w2_suh + bn + col4));
        const half2 uh0 = *reinterpret_cast<const half2*>(&uv.x);
        const half2 uh1 = *reinterpret_cast<const half2*>(&uv.y);
        u0 = __low2float(uh0); u1 = __high2float(uh0);
        u2 = __low2float(uh1); u3 = __high2float(uh1);
    }
    const int wm_half = warp_m >> 2; // 0 or 1
    const int wm_loc  = warp_m & 3;  // 0..3

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_base = bm + mi * 128 + mh * 64;
            if (row_base >= M) break;
            if (wm_half == mh) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c = warp_n * 64 + ni * 16 + l16;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = wm_loc * 16 + wmma_acc_row(i, hi);
                        smem.ep_s.ep[r][c] = wacc[mi][ni][i];
                    }
                }
            }
            cta_lds_barrier();

            #pragma unroll FUSE_RELU2_WHT ? 1 : 4
            for (int rr = 0; rr < 4; ++rr) {
                const int ep_r = warp_id * 4 + rr;
                const int g_r  = row_base + ep_r;
                if (g_r < M) {
                    float4 f = *reinterpret_cast<const float4*>(&smem.ep_s.ep[ep_r][col4]);
                    float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                    wht128_warp_f32(v0, v1, v2, v3, lane_id);
                    if constexpr (BIAS_FREE) {
                        const float row_xsum = (lane_id == 0) ? smem.ep_s.x_sum[mi * 128 + mh * 64 + ep_r] : 0.0f;
                        v0 = fmaf(row_xsum, col0_bias_sv, v0 * sv0);
                        v1 *= sv1; v2 *= sv2; v3 *= sv3;
                    } else {
                        v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
                    }
                    if constexpr (FUSE_RELU2_WHT) {
                        v0 = exl3_clamped_relu2_f32(v0, clamp_scale, tanh_exp_scale) * u0;
                        v1 = exl3_clamped_relu2_f32(v1, clamp_scale, tanh_exp_scale) * u1;
                        v2 = exl3_clamped_relu2_f32(v2, clamp_scale, tanh_exp_scale) * u2;
                        v3 = exl3_clamped_relu2_f32(v3, clamp_scale, tanh_exp_scale) * u3;
                        wht128_warp_f32(v0, v1, v2, v3, lane_id);
                    }
                    const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N);
                    const size_t dst_off = static_cast<size_t>(g_r) * y_stride + bn + col4;
                    if constexpr (OUT_FP32) {
                        *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
                    } else {
                        uint2 o;
                        half2 h0 = __floats2half2_rn(v0, v1);
                        half2 h1 = __floats2half2_rn(v2, v3);
                        o.x = *reinterpret_cast<const uint32_t*>(&h0);
                        o.y = *reinterpret_cast<const uint32_t*>(&h1);
                        *reinterpret_cast<uint2*>(y_f16 + dst_off) = o;
                    }
                }
            }
            if (!(mi == 1 && mh == 1) && (row_base + 64 < M)) cta_lds_barrier();
        }
    }
}

// ============================================================================
// 1a-HIP-256-MULTI. Pointer-table 512-thread Double-Buffered BM=256, BN=128 Super-GEMM
//                   Fuses 2..4 projections (e.g. GDP_4out N=18432 -> 288 CTAs = exact
//                   6.00 waves on 48 WGPs, zero BM128 fallback, -96 launches/chunk!).
// ============================================================================
struct Exl3PrefillMultiArgs {
    const half*     x_rot[4];        // [M, K] FP16 prerotated input per projection
    const uint16_t* trellis[4];      // [K/16, N_p/16, 16 * K_BITS]
    const half*     svh[4];          // [N_p] FP16
    float*          y_f32[4];        // [M, stride_p] (or nullptr)
    half*           y_f16[4];        // [M, stride_p] (or nullptr)
    int             out_n[4];        // multiple of 128
    int             y_row_stride[4]; // 0 => out_n[p], else custom stride
    int             bits[4];         // per-projection EXL3 bit width
    int             blk128_off[5];   // cumulative (out_n[p] >> 7)
    int             count;           // 2..4
    // WS-A-3 (Wave-29): descending tile-M scheduling. APPENDED at the end so every existing
    // field offset stays stable (the struct is passed by value into the kernels).
    // 0 = ascending (legacy, all call sites), 1 = descending (GDP_4out opt-in only).
    // Pure CTA->tile permutation: each CTA owns a disjoint [BM x 128] output tile and this
    // path has NO cross-tile accumulation (split-K lives in a different kernel), so the
    // result is bit-exact. Leaves the LOW M-tiles (rows 0..511) hot in L2/MALL for the
    // consumer gdp_wy_prep_conv_gates_c16_kernel, which starts reading at slice_off = 0.
    int             reverse_m;
};

#if !(defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__))
// ============================================================================
// 1a-HIP-256-MULTI-WAVE. RDNA3 (gfx1100) Wave-Owned 16x128 Output-Row Kernel
//                        - Each of 16 waves owns an entire 16x128 output strip (8 WMMA frags, 64 acc/lane).
//                        - Loads A directly into wave regs via __ldg (half-wave replicated automatically -> 0 A-LDS!).
//                        - Double-buffered B in 20 KiB LDS ONLY (down from 60 KiB -> 3x LDS occupancy ceiling!).
//                        - Intra-wave register-butterfly WHT-128 (H_8 in-thread x H_16 via 4 shfl_xor):
//                          0 epilogue LDS bytes, 0 epilogue barriers!
// ============================================================================
__device__ __forceinline__ wmma_hv_t ld_wmma_hv_ldg(const half* p) {
    const uint4 a = __ldg(reinterpret_cast<const uint4*>(p));
    const uint4 b = __ldg(reinterpret_cast<const uint4*>(p) + 1);
    wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_hv_t, v);
}

template <int K_BITS>
__device__ __forceinline__ void exl3_wave_bm256_multi_body(
    const Exl3PrefillMultiArgs& args,
    int p,
    int tile_m,
    int tile_n,
    int M,
    int K,
    half (&s_B)[2][128][40]
) {
    constexpr int BM = 256;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);

    const int N_p = args.out_n[p];
    const int bn = (tile_n - args.blk128_off[p]) * BN;
    const int bm = tile_m * BM;
    if (bn >= N_p || bm >= M) return;

    const half* __restrict__ x_rot = args.x_rot[p];
    const uint16_t* __restrict__ trellis = args.trellis[p];
    const half* __restrict__ svh = args.svh[p];
    float* __restrict__ y_f32 = args.y_f32[p];
    half* __restrict__ y_f16 = args.y_f16[p];
    const int y_row_stride = args.y_row_stride[p];

    const int tid      = threadIdx.x;  // 0..511
    const int warp_id  = tid >> 5;     // 0..15
    const int lane_id  = tid & 31;     // 0..31
    const int l16      = lane_id & 15; // 0..15
    const int hi       = lane_id >> 4; // 0..1
    const int group_id = lane_id >> 2; // 0..7
    const int tid_in_g = lane_id & 3;  // 0..3

    wmma_fv8_t wacc[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        wacc[ni] = wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int n_tiles_total = N_p >> 4;
    const int nt_base = bn >> 4;
    const Dq5LaneMeta m5(lane_id);
    const Dq6LaneMeta m6(lane_id);

    const int nt_loc = warp_id >> 1;
    const int kt_loc = warp_id & 1;
    const int bn0    = nt_loc * 16 + group_id;
    const int bn1    = bn0 + 8;
    const int k_loc0 = kt_loc * 16 + tid_in_g * 2;
    const int k_loc1 = k_loc0 + 8;

    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = trellis_u32 + static_cast<size_t>(kt_loc) * kt_stride_u32
                                         + static_cast<size_t>(nt_base + nt_loc) * TILE_U32;

    const int bm_wave = bm + (warp_id << 4);
    const int g_a_row = bm_wave + l16;
    const bool v_a    = (g_a_row < M);
    const half* a_row_ptr = v_a ? (x_rot + static_cast<size_t>(g_a_row) * K) : x_rot;
    const wmma_hv_t zero_hv = wmma_hv_t{};

    auto dequant_store_1tile = [&](int buf, const uint32_t* tp_base,
                                   uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
        uint32_t a0, a1, a2, a3;
        if constexpr (K_BITS == 4) {
            (void)tp_base; (void)d1; (void)d2; (void)d3;
            dq8_mul1_4bit_reg_fast(d0, lane_id, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 5) {
            (void)tp_base;
            dq8_mul1_5bit_from_regs_fast(d0, d1, d2, d3, m5, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 6) {
            (void)tp_base; (void)d3;
            dq8_mul1_6bit_from_regs_fast(d0, d1, d2, m6, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 8) {
            (void)tp_base; (void)d2; (void)d3;
            dq8_exl3_8bit_from_u2_fast(make_uint2(d0, d1), lane_id, a0, a1, a2, a3);
        } else {
            (void)d0; (void)d1; (void)d2; (void)d3;
            dq8_mul1_bits_mma_a<K_BITS>(tp_base, lane_id, m5, m6, a0, a1, a2, a3);
        }
        *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][k_loc0]) = a0;
        *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][k_loc0]) = a1;
        *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][k_loc1]) = a2;
        *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][k_loc1]) = a3;
    };

    // Prologue: load first B tile into s_B[0].
    {
        uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        if constexpr (K_BITS == 4) {
            d0 = __ldg(tp_col + lane_id);
        } else if constexpr (K_BITS == 5) {
            d0 = __ldg(tp_col + m5.idx0[0]); d1 = __ldg(tp_col + m5.idx2[0]);
            d2 = __ldg(tp_col + m5.idx0[1]); d3 = __ldg(tp_col + m5.idx2[1]);
        } else if constexpr (K_BITS == 6) {
            d0 = __ldg(tp_col + m6.idx0); d1 = __ldg(tp_col + m6.idx1); d2 = __ldg(tp_col + m6.idx2);
        } else if constexpr (K_BITS == 8) {
            const uint2 v8 = __ldg(reinterpret_cast<const uint2*>(tp_col) + lane_id);
            d0 = v8.x; d1 = v8.y;
        }
        dequant_store_1tile(0, tp_col, d0, d1, d2, d3);
    }
    cta_lds_barrier();

    for (int kb = 0; kb < K; kb += BK) {
        const int cur = (kb >> 5) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kb + BK < K);

        uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        const uint32_t* tp_n = nullptr;
        if (has_next) {
            tp_n = tp_col + static_cast<size_t>((kb + BK) >> 4) * kt_stride_u32;
            if constexpr (K_BITS == 4) {
                d0 = __ldg(tp_n + lane_id);
            } else if constexpr (K_BITS == 5) {
                d0 = __ldg(tp_n + m5.idx0[0]); d1 = __ldg(tp_n + m5.idx2[0]);
                d2 = __ldg(tp_n + m5.idx0[1]); d3 = __ldg(tp_n + m5.idx2[1]);
            } else if constexpr (K_BITS == 6) {
                d0 = __ldg(tp_n + m6.idx0); d1 = __ldg(tp_n + m6.idx1); d2 = __ldg(tp_n + m6.idx2);
            } else if constexpr (K_BITS == 8) {
                const uint2 v8 = __ldg(reinterpret_cast<const uint2*>(tp_n) + lane_id);
                d0 = v8.x; d1 = v8.y;
            }
        }

        // ks = 0: direct-to-register A load (half-wave replicated via l16) x 8 B fragments from LDS.
        wmma_hv_t fa = v_a ? ld_wmma_hv_ldg(a_row_ptr + kb) : zero_hv;
        {
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv(&s_B[cur][l16][0], hi);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                if (ni + 1 < 8) fb[(ni + 1) & 1] = ld_wmma_hv(&s_B[cur][((ni + 1) << 4) + l16][0], hi);
                wacc[ni] = wmma_f16_f32_fast(fa, fb[ni & 1], wacc[ni]);
            }
        }

        // Issue ks = 1 A load BEFORE dequant so L1/L2 latency hides behind dequant ALU + LDS stores.
        fa = v_a ? ld_wmma_hv_ldg(a_row_ptr + kb + 16) : zero_hv;

        if (has_next) {
            dequant_store_1tile(nxt, tp_n, d0, d1, d2, d3);
        }

        {
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv(&s_B[cur][l16][16], hi);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                if (ni + 1 < 8) fb[(ni + 1) & 1] = ld_wmma_hv(&s_B[cur][((ni + 1) << 4) + l16][16], hi);
                wacc[ni] = wmma_f16_f32_fast(fa, fb[ni & 1], wacc[ni]);
            }
        }
        cta_lds_barrier();
    }

    // Zero-LDS, zero-barrier epilogue:
    // Column index for wacc[ni][i] is c = (ni << 4) | l16; row is bm_wave + (2*i + hi).
    // WHT-128 = H_8 (in-thread over ni=0..7) x H_16 (4 shfl_xor over l16=0..15, never crossing hi!).
    float sv[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        sv[ni] = __half2float(__ldg(svh + bn + (ni << 4) + l16)) * WHT128_RSCALE;
    }
    const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N_p);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x0 = wacc[0][i], x1 = wacc[1][i], x2 = wacc[2][i], x3 = wacc[3][i];
        float x4 = wacc[4][i], x5 = wacc[5][i], x6 = wacc[6][i], x7 = wacc[7][i];

        // Stages 4, 5, 6 (strides 16, 32, 64 across ni=0..7) in-thread.
        const float t0 = x0 + x1, t1 = x0 - x1;
        const float t2 = x2 + x3, t3 = x2 - x3;
        const float t4 = x4 + x5, t5 = x4 - x5;
        const float t6 = x6 + x7, t7 = x6 - x7;
        const float u0 = t0 + t2, u2 = t0 - t2;
        const float u1 = t1 + t3, u3 = t1 - t3;
        const float u4 = t4 + t6, u6 = t4 - t6;
        const float u5 = t5 + t7, u7 = t5 - t7;
        x0 = u0 + u4; x4 = u0 - u4;
        x1 = u1 + u5; x5 = u1 - u5;
        x2 = u2 + u6; x6 = u2 - u6;
        x3 = u3 + u7; x7 = u3 - u7;

        // Stages 0, 1, 2, 3 (strides 1, 2, 4, 8 across l16=0..15) intra-half-wave (all 32 lanes active!).
        #pragma unroll
        for (int mask = 1; mask <= 8; mask <<= 1) {
            const uint32_t sm = (l16 & mask) ? 0x80000000u : 0u;
            x0 = __uint_as_float(__float_as_uint(x0) ^ sm) + __shfl_xor_sync(0xFFFFFFFFu, x0, mask);
            x1 = __uint_as_float(__float_as_uint(x1) ^ sm) + __shfl_xor_sync(0xFFFFFFFFu, x1, mask);
            x2 = __uint_as_float(__float_as_uint(x2) ^ sm) + __shfl_xor_sync(0xFFFFFFFFu, x2, mask);
            x3 = __uint_as_float(__float_as_uint(x3) ^ sm) + __shfl_xor_sync(0xFFFFFFFFu, x3, mask);
            x4 = __uint_as_float(__float_as_uint(x4) ^ sm) + __shfl_xor_sync(0xFFFFFFFFu, x4, mask);
            x5 = __uint_as_float(__float_as_uint(x5) ^ sm) + __shfl_xor_sync(0xFFFFFFFFu, x5, mask);
            x6 = __uint_as_float(__float_as_uint(x6) ^ sm) + __shfl_xor_sync(0xFFFFFFFFu, x6, mask);
            x7 = __uint_as_float(__float_as_uint(x7) ^ sm) + __shfl_xor_sync(0xFFFFFFFFu, x7, mask);
        }

        const int g_r = bm_wave + wmma_acc_row(i, hi);
        if (g_r < M) {
            x0 *= sv[0]; x1 *= sv[1]; x2 *= sv[2]; x3 *= sv[3];
            x4 *= sv[4]; x5 *= sv[5]; x6 *= sv[6]; x7 *= sv[7];
            const size_t row_off = static_cast<size_t>(g_r) * y_stride + bn + l16;
            if (y_f32 != nullptr) {
                y_f32[row_off +   0] = x0; y_f32[row_off +  16] = x1;
                y_f32[row_off +  32] = x2; y_f32[row_off +  48] = x3;
                y_f32[row_off +  64] = x4; y_f32[row_off +  80] = x5;
                y_f32[row_off +  96] = x6; y_f32[row_off + 112] = x7;
            }
            if (y_f16 != nullptr) {
                y_f16[row_off +   0] = __float2half_rn(x0); y_f16[row_off +  16] = __float2half_rn(x1);
                y_f16[row_off +  32] = __float2half_rn(x2); y_f16[row_off +  48] = __float2half_rn(x3);
                y_f16[row_off +  64] = __float2half_rn(x4); y_f16[row_off +  80] = __float2half_rn(x5);
                y_f16[row_off +  96] = __float2half_rn(x6); y_f16[row_off + 112] = __float2half_rn(x7);
            }
        }
    }
}

template <int K_BITS>
__global__ __launch_bounds__(512)
void exl3_prefill_gemm_hip_wave_bm256_multi_kernel(
    Exl3PrefillMultiArgs args,
    int M, int K
) {
    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    if (tile_n >= args.blk128_off[args.count]) return;

    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && tile_n >= args.blk128_off[i]) p = i;
    }

    __shared__ __align__(16) half s_B[2][128][40]; // 20 KiB total!
    exl3_wave_bm256_multi_body<K_BITS>(args, p, tile_m, tile_n, M, K, s_B);
}

__global__ __launch_bounds__(512)
void exl3_prefill_gemm_hip_wave_bm256_multi_mixed_kernel(
    Exl3PrefillMultiArgs args,
    int M, int K
) {
    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    if (tile_n >= args.blk128_off[args.count]) return;

    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && tile_n >= args.blk128_off[i]) p = i;
    }

    __shared__ __align__(16) half s_B[2][128][40]; // 20 KiB total!
    switch (args.bits[p]) {
        case 1: exl3_wave_bm256_multi_body<1>(args, p, tile_m, tile_n, M, K, s_B); break;
        case 2: exl3_wave_bm256_multi_body<2>(args, p, tile_m, tile_n, M, K, s_B); break;
        case 3: exl3_wave_bm256_multi_body<3>(args, p, tile_m, tile_n, M, K, s_B); break;
        case 4: exl3_wave_bm256_multi_body<4>(args, p, tile_m, tile_n, M, K, s_B); break;
        case 5: exl3_wave_bm256_multi_body<5>(args, p, tile_m, tile_n, M, K, s_B); break;
        case 8: exl3_wave_bm256_multi_body<8>(args, p, tile_m, tile_n, M, K, s_B); break;
        case 15: exl3_wave_bm256_multi_body<15>(args, p, tile_m, tile_n, M, K, s_B); break;
        case 25: exl3_wave_bm256_multi_body<25>(args, p, tile_m, tile_n, M, K, s_B); break;
        case 35: exl3_wave_bm256_multi_body<35>(args, p, tile_m, tile_n, M, K, s_B); break;
        default: exl3_wave_bm256_multi_body<6>(args, p, tile_m, tile_n, M, K, s_B); break;
    }
}
#endif

template <int BM>
struct alignas(16) Exl3DbMultiSmem;

template <>
struct alignas(16) Exl3DbMultiSmem<128> {
    union {
        struct {
            half A[2][128][32]; // 16 KiB
            half B[2][128][32]; // 16 KiB -> 32,768 B EXACT (4 CTAs/WGP = 8 waves/SIMD!)
        } gemm;
        float ep[64][128];      // 32 KiB (bias-free x_sum uses zero-LDS warp shuffles!)
    };
};

template <>
struct alignas(16) Exl3DbMultiSmem<256> {
    union {
        struct {
            half A[2][256][32]; // 32 KiB
            half B[2][128][32]; // 16 KiB -> 48 KiB
        } gemm;
        struct {
            float ep[64][128];  // 32 KiB
            float x_sum[256];   // 1 KiB -> 33 KiB <= 48 KiB (0 extra LDS!)
        } ep_s;
    };
};

// Exact IEEE round-to-nearest-even FP32 -> BF16 (uint16_t bit pattern; preserves quiet NaN and -0.0).
// Matches nemochonk_gdp_wy_wmma.cu bf16_bits_to_f32() packed [M][C] layout (no extra headers).
__device__ __forceinline__ uint16_t exl3_f32_to_bf16_bits_rne(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t round_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

// 512-thread BM=256, BN=128, BK=32 double-buffered multi-output body (reuses caller smem).
// When OUT_BF16 == true, args.y_f16[p] carries uint16_t* packed BF16 destination (nullable)
// while args.y_f32[p] remains an optional per-projection FP32 destination (nullable, e.g. z_gate).
template <int K_BITS, bool BIAS_FREE = true, bool OUT_BF16 = false>
__device__ __forceinline__ void exl3_db_bm256_multi_body(
    const Exl3PrefillMultiArgs& args,
    int p, int tile_m, int tile_n, int M, int K,
    Exl3DbMultiSmem<256>& smem
) {
    constexpr int BM = 256;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);

    const int N_p = args.out_n[p];
    const int bn = (tile_n - args.blk128_off[p]) * BN;
    const int bm = tile_m * BM;
    if (bn >= N_p || bm >= M) return;

    const half* __restrict__ x_rot = args.x_rot[p];
    const uint16_t* __restrict__ trellis = args.trellis[p];
    const half* __restrict__ svh = args.svh[p];
    float* __restrict__ y_f32 = args.y_f32[p];
    half* __restrict__ y_f16 = args.y_f16[p];
    const int y_row_stride = args.y_row_stride[p];

    const int tid      = threadIdx.x;  // 0..511
    const int warp_id  = tid >> 5;     // 0..15
    const int lane_id  = tid & 31;     // 0..31
    const int warp_m   = warp_id >> 1; // 0..7
    const int warp_n   = warp_id & 1;  // 0..1
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    wmma_fv8_t wacc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wacc[mi][ni] = wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int n_tiles_total = N_p >> 4;
    const int nt_base = bn >> 4;
    const Dq3LaneMeta m3(lane_id);
    const Dq5LaneMeta m5(lane_id);
    const Dq6LaneMeta m6(lane_id);
    constexpr int HALF_KA = (K_BITS == 15) ? 1 : ((K_BITS == 35) ? 3 : 2);
    const DqHalfLaneMeta<HALF_KA> mh(lane_id);
    const BiasFreeLanePlan<K_BITS> bf_pl = make_biasfree_lane_plan<K_BITS>(lane_id);
    (void)m3; (void)mh; (void)bf_pl;

    float a_sum[2] = {0.0f, 0.0f};

    const int nt_loc = warp_id >> 1;
    const int kt_loc = warp_id & 1;
    const int bn0    = nt_loc * 16 + group_id;
    const int bn1    = bn0 + 8;
    const int k_in8  = tid_in_g * 2;
    const int b_col0 = exl3_db_col_swz(bn0, kt_loc * 2) + k_in8;
    const int b_col1 = exl3_db_col_swz(bn0, kt_loc * 2 + 1) + k_in8;

    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = trellis_u32 + static_cast<size_t>(kt_loc) * kt_stride_u32
                                         + static_cast<size_t>(nt_base + nt_loc) * TILE_U32;

    const int r0_a  = tid >> 2;
    const int c_a8  = tid & 3;
    const int c_a   = c_a8 << 3;
    const int a_swz = exl3_db_col_swz(r0_a, c_a8);
    bool v_a[2];
    const half* a_ptr[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gr = bm + mi * 128 + r0_a;
        v_a[mi] = (gr < M);
        a_ptr[mi] = v_a[mi] ? (x_rot + static_cast<size_t>(gr) * K + c_a) : x_rot;
    }

    auto prefetch_trellis_1tile = [&](const uint32_t* tp,
                                      uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        if constexpr (BIAS_FREE) {
            exl3_bf_prefetch_1tile<K_BITS>(tp, lane_id, bf_pl, d0, d1, d2, d3);
        } else if constexpr (K_BITS == 2) {
            d0 = (lane_id < 16) ? __ldg(tp + lane_id) : 0u;
        } else if constexpr (K_BITS == 3) {
            d0 = __ldg(tp + m3.idx0); d1 = __ldg(tp + m3.idx1); d2 = __ldg(tp + m3.idx2);
        } else if constexpr (K_BITS == 4) {
            d0 = __ldg(tp + lane_id);
        } else if constexpr (K_BITS == 5) {
            d0 = __ldg(tp + m5.idx0[0]); d1 = __ldg(tp + m5.idx2[0]);
            d2 = __ldg(tp + m5.idx0[1]); d3 = __ldg(tp + m5.idx2[1]);
        } else if constexpr (K_BITS == 6) {
            d0 = __ldg(tp + m6.idx0); d1 = __ldg(tp + m6.idx1); d2 = __ldg(tp + m6.idx2);
        } else if constexpr (K_BITS == 8) {
            const uint2 v8 = __ldg(reinterpret_cast<const uint2*>(tp) + lane_id);
            d0 = v8.x; d1 = v8.y;
        } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 35) {
            d0 = __ldg(tp + (mh.p0 & 31u));
            d1 = __ldg(tp + ((mh.p0 >> 5) & 31u));
            d2 = __ldg(tp + ((mh.p0 >> 15) & 31u));
            d3 = __ldg(tp + ((mh.p0 >> 20) & 31u));
        }
    };

    auto dequant_store_1tile = [&](int buf, const uint32_t* tp_base,
                                   uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
        uint32_t a0, a1, a2, a3;
        if constexpr (BIAS_FREE) {
            (void)tp_base;
            exl3_bf_decode_1tile<K_BITS>(d0, d1, d2, d3, lane_id, bf_pl, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 2) {
            (void)tp_base; (void)d1; (void)d2; (void)d3;
            dq8_mul1_2bit_from_reg_fast(d0, lane_id, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 3) {
            (void)tp_base; (void)d3;
            dq8_mul1_3bit_from_regs_fast(d0, d1, d2, m3, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 4) {
            (void)tp_base; (void)d1; (void)d2; (void)d3;
            dq8_mul1_4bit_reg_fast(d0, lane_id, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 5) {
            (void)tp_base;
            dq8_mul1_5bit_from_regs_fast(d0, d1, d2, d3, m5, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 6) {
            (void)tp_base; (void)d3;
            dq8_mul1_6bit_from_regs_fast(d0, d1, d2, m6, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 8) {
            (void)tp_base; (void)d2; (void)d3;
            dq8_exl3_8bit_from_u2_fast(make_uint2(d0, d1), lane_id, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 35) {
            (void)tp_base;
            dq8_half_mul1_from_regs_fast<HALF_KA>(d0, d1, d2, d3, mh, a0, a1, a2, a3);
        } else {
            (void)d0; (void)d1; (void)d2; (void)d3;
            dq8_mul1_bits_mma_a<K_BITS>(tp_base, lane_id, m5, m6, a0, a1, a2, a3);
        }
        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
    };

    // Prologue
    {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const uint4 av = v_a[mi] ? __ldg(reinterpret_cast<const uint4*>(a_ptr[mi])) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.gemm.A[0][mi * 128 + r0_a][a_swz]) = av;
            if constexpr (BIAS_FREE) a_sum[mi] = exl3_sum_u4_f16(av, a_sum[mi]);
        }
        uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        prefetch_trellis_1tile(tp_col, d0, d1, d2, d3);
        dequant_store_1tile(0, tp_col, d0, d1, d2, d3);
    }
    cta_lds_barrier();

    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;
    const size_t kt_stride_2 = kt_stride_u32 << 1;

    // W17-2: Single-step runtime buf^=1 loop + FULL_M fast-path + sched_barrier(0)
    // (keeps VGPRs <= 192 with 0 spills for 2 CTAs/WGP = 8 waves/SIMD on GDP_4out & DSA_4out!).
    const half* ap0 = a_ptr[0] + BK;
    const half* ap1 = a_ptr[1] + BK;
    const uint32_t* tp_n = tp_col + kt_stride_2;
#if EXL3_HAS_RAW_BUF_B32_B64
    const exl3_buf_rsrc_u32_t tp_rsrc = exl3_make_buf_rsrc_u32(tp_n);
    const uint32_t tp_step_b = static_cast<uint32_t>(kt_stride_2 * sizeof(uint32_t));
    uint32_t tp_soff_b = 0u;
#else
    exl3_sgpr_gptr_u32 tpg_n = BIAS_FREE ? exl3_to_sgpr_gptr(tp_n) : nullptr;
#endif
    int buf = 0;

    // W20-1: one set of prefetch registers, refilled in place. The tile for step kb+64 is issued right
    // after kb+32 is consumed (mid-iteration), so each load has 16 WMMAs + an LDS barrier to land
    // instead of 8, without a second register set or a back-edge copy that would force a vmcnt wait.
    // W23-D: trellis-first prefetch (SGPR base + raw_buffer_load_b32 for 1/15/25/3/35/5/6,
    // saddr global_load for 2/4/8) + ds_bpermute hoist for 2/4/8 ahead of A[nxt] stores + fa1/fb1[0].
    // W27-4: On FULL_M=true path, use warp-uniform SGPR base pointers (ap0_u4/ap1_u4) with one shared
    // 32-bit v_off (kills 4x v_add_co/v_add_co_ci + 3 VGPRs/step) and compile-time 2-step CUR/NXT unroll
    // (kills 12x v_lshl_or/v_add_nc LDS offset VALUs/step via constant hardware ds_* offset immediates).
    // W30-LA: All BIAS_FREE trellis loads (incl. 2/4/5/8) use SGPR raw_buffer_load_b32/b64 + scalar soff_b,
    // and all 2x4 BM=256 WMMAs use #3582 bank-colored v[0:63]/v[66:81]/v[83:98] with ping-ponged fb[2].
    uint4 a_reg[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
    auto issue_prefetch_tail = [&]() {
        // Rows past M alias row 0 (a_ptr = x_rot), so the load is always valid; step() zeroes them.
        if constexpr (BIAS_FREE) {
#if EXL3_HAS_RAW_BUF_B32_B64
            exl3_bf_prefetch_1tile_rsrc<K_BITS>(tp_rsrc, tp_soff_b, lane_id, bf_pl, d0, d1, d2, d3);
#else
            exl3_bf_prefetch_1tile_gptr<K_BITS>(tpg_n, lane_id, bf_pl, d0, d1, d2, d3);
#endif
            exl3_sched_barrier_relaxed(); // keep LLVM from clustering the A loads ahead of the trellis
            a_reg[0] = __ldg(reinterpret_cast<const uint4*>(ap0));
            a_reg[1] = __ldg(reinterpret_cast<const uint4*>(ap1));
        } else {
            a_reg[0] = __ldg(reinterpret_cast<const uint4*>(ap0));
            a_reg[1] = __ldg(reinterpret_cast<const uint4*>(ap1));
            prefetch_trellis_1tile(tp_n, d0, d1, d2, d3);
        }
    };
    auto step_body = [&]<bool FULL_M, int CUR, bool HAS_NEXT, typename PrefetchFn>(PrefetchFn&& pf_fn) {
        constexpr int cur = (CUR >= 0) ? CUR : 0;
        const int rt_cur = (CUR >= 0) ? cur : buf;
        const int rt_nxt = (CUR >= 0) ? (cur ^ 1) : (buf ^ 1);
        if constexpr (CUR < 0) buf = rt_nxt;

        {
            wmma_hv_t fa[2];
            fa[0] = ld_wmma_hv_swz(&smem.gemm.A[rt_cur][ar0][0], l16, 0);
            fa[1] = ld_wmma_hv_swz(&smem.gemm.A[rt_cur][128 + ar0][0], l16, 0);
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[rt_cur][br0][0], l16, 0);
            exl3_db_bm256_wmma_from_preloaded<BIAS_FREE || (K_BITS != 1 && K_BITS != 2)>(smem.gemm.B[rt_cur], br0, l16, 0, fa, fb, wacc);
        }
        exl3_sched_barrier();

        uint32_t d_u0 = 0u, d_u1 = 0u;
        if constexpr (BIAS_FREE && K_BITS == 4) {
            d_u0 = __shfl_sync(0xFFFFFFFFu, d0, (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 8) {
            d_u0 = __shfl_sync(0xFFFFFFFFu, d1, (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 5) {
            d_u0 = __shfl_sync(0xFFFFFFFFu, exl3_bf5_send_word(d0, d1, lane_id), (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 2) {
            const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 1);
            const uint32_t i_hi = (i_lo + 15u) & 15u;
            d_u0 = __shfl_sync(0xFFFFFFFFu, d0, i_lo);
            d_u1 = __shfl_sync(0xFFFFFFFFu, d0, i_hi);
            exl3_sched_barrier();
        }
        if constexpr (!FULL_M) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (!v_a[mi]) a_reg[mi] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        *reinterpret_cast<uint4*>(&smem.gemm.A[rt_nxt][r0_a][a_swz])       = a_reg[0];
        *reinterpret_cast<uint4*>(&smem.gemm.A[rt_nxt][128 + r0_a][a_swz]) = a_reg[1];
        if constexpr (BIAS_FREE) {
            a_sum[0] = exl3_sum_u4_f16(a_reg[0], a_sum[0]);
            a_sum[1] = exl3_sum_u4_f16(a_reg[1], a_sum[1]);
        }
        // Issue the ks=1 LDS reads now so their latency hides behind the dequant VALU.
        wmma_hv_t fa1[2];
        fa1[0] = ld_wmma_hv_swz(&smem.gemm.A[rt_cur][ar0][0], l16, 1);
        fa1[1] = ld_wmma_hv_swz(&smem.gemm.A[rt_cur][128 + ar0][0], l16, 1);
        wmma_hv_t fb1[2];
        fb1[0] = ld_wmma_hv_swz(&smem.gemm.B[rt_cur][br0][0], l16, 1);
        exl3_sched_barrier();
        if constexpr (BIAS_FREE && (K_BITS == 2 || K_BITS == 4 || K_BITS == 5 || K_BITS == 8)) {
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 4) exl3_bf_decode_4bit_with_u0(d0, d_u0, bf_pl, a0, a1, a2, a3);
            else if constexpr (K_BITS == 8) exl3_bf_decode_8bit_with_u0(d0, d1, d_u0, bf_pl, a0, a1, a2, a3);
            else if constexpr (K_BITS == 5) exl3_bf_decode_5bit_with_u0(d0, d1, d_u0, lane_id, bf_pl, a0, a1, a2, a3);
            else exl3_bf_decode_2bit_with_u(d_u0, d_u1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[rt_nxt][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[rt_nxt][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[rt_nxt][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[rt_nxt][bn1][b_col1]) = a3;
        } else {
            dequant_store_1tile(rt_nxt, tp_n, d0, d1, d2, d3);
        }
        exl3_sched_barrier();
        if constexpr (HAS_NEXT) {
            if constexpr (BIAS_FREE) {
#if EXL3_HAS_RAW_BUF_B32_B64
                tp_soff_b += tp_step_b;
#else
                tpg_n += kt_stride_2;
#endif
            } else {
                tp_n += kt_stride_2;
            }
            pf_fn();
        }
        exl3_sched_barrier_relaxed();

        exl3_db_bm256_wmma_from_preloaded<BIAS_FREE || (K_BITS != 1 && K_BITS != 2)>(smem.gemm.B[rt_cur], br0, l16, 1, fa1, fb1, wacc);
        cta_lds_barrier();
    };
    if (K > BK) {
        if (bm + 256 <= M) {
#if EXL3_HAS_RAW_BUF_B128
            const exl3_buf_rsrc_t ap0_rsrc = exl3_make_buf_rsrc_u4(
                reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(bm) * K + BK));
            const exl3_buf_rsrc_t ap1_rsrc = exl3_make_buf_rsrc_u4(
                reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(bm + 128) * K + BK));
            const uint32_t a_byte_off = static_cast<uint32_t>((static_cast<size_t>(r0_a) * K + c_a) * sizeof(half));
            uint32_t a_kb_off = 0u;
            auto issue_prefetch_full = [&]() {
                if constexpr (BIAS_FREE) {
#if EXL3_HAS_RAW_BUF_B32_B64
                    exl3_bf_prefetch_1tile_rsrc<K_BITS>(tp_rsrc, tp_soff_b, lane_id, bf_pl, d0, d1, d2, d3);
#else
                    exl3_bf_prefetch_1tile_gptr<K_BITS>(tpg_n, lane_id, bf_pl, d0, d1, d2, d3);
#endif
                    exl3_sched_barrier_relaxed();
                    a_reg[0] = exl3_buf_load_u4(ap0_rsrc, a_byte_off, a_kb_off);
                    a_reg[1] = exl3_buf_load_u4(ap1_rsrc, a_byte_off, a_kb_off);
                } else {
                    a_reg[0] = exl3_buf_load_u4(ap0_rsrc, a_byte_off, a_kb_off);
                    a_reg[1] = exl3_buf_load_u4(ap1_rsrc, a_byte_off, a_kb_off);
                    prefetch_trellis_1tile(tp_n, d0, d1, d2, d3);
                }
            };
            auto step_full_adv = [&]() {
                a_kb_off += static_cast<uint32_t>(BK * sizeof(half));
                issue_prefetch_full();
            };
#else
            exl3_sgpr_gptr_u4 ap0_u4 = exl3_to_sgpr_gptr_u4(
                reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(bm) * K + BK));
            exl3_sgpr_gptr_u4 ap1_u4 = exl3_to_sgpr_gptr_u4(
                reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(bm + 128) * K + BK));
            const uint32_t a_u4_off = static_cast<uint32_t>((static_cast<size_t>(r0_a) * K + c_a) >> 3);
            auto issue_prefetch_full = [&]() {
                if constexpr (BIAS_FREE) {
#if EXL3_HAS_RAW_BUF_B32_B64
                    exl3_bf_prefetch_1tile_rsrc<K_BITS>(tp_rsrc, tp_soff_b, lane_id, bf_pl, d0, d1, d2, d3);
#else
                    exl3_bf_prefetch_1tile_gptr<K_BITS>(tpg_n, lane_id, bf_pl, d0, d1, d2, d3);
#endif
                    exl3_sched_barrier_relaxed();
                    a_reg[0] = ap0_u4[a_u4_off];
                    a_reg[1] = ap1_u4[a_u4_off];
                } else {
                    a_reg[0] = ap0_u4[a_u4_off];
                    a_reg[1] = ap1_u4[a_u4_off];
                    prefetch_trellis_1tile(tp_n, d0, d1, d2, d3);
                }
            };
            auto step_full_adv = [&]() {
                ap0_u4 += (BK >> 3);
                ap1_u4 += (BK >> 3);
                issue_prefetch_full();
            };
#endif
            issue_prefetch_full();
            int kb = 0;
            for (; kb + 3 * BK < K; kb += 2 * BK) {
                step_body.template operator()<true, 0, true>(step_full_adv);
                step_body.template operator()<true, 1, true>(step_full_adv);
            }
            if (kb + 2 * BK < K) {
                step_body.template operator()<true, 0, true>(step_full_adv);
                step_body.template operator()<true, 1, false>(step_full_adv);
            } else {
                step_body.template operator()<true, 0, false>(step_full_adv);
            }
        } else {
            auto step_tail_adv = [&]() {
                ap0 += BK;
                ap1 += BK;
                issue_prefetch_tail();
            };
            issue_prefetch_tail();
            for (int kb = 0; kb + 2 * BK < K; kb += BK) {
                step_body.template operator()<false, -1, true>(step_tail_adv);
            }
            step_body.template operator()<false, -1, false>(step_tail_adv);
        }
    }

    if (K > 0) {
        const int cur = ((K - BK) >> 5) & 1;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma_hv_t fa[2];
            fa[0] = ld_wmma_hv_swz(&smem.gemm.A[cur][ar0][0], l16, ks);
            fa[1] = ld_wmma_hv_swz(&smem.gemm.A[cur][128 + ar0][0], l16, ks);
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0][0], l16, ks);
            exl3_db_bm256_wmma_from_preloaded<BIAS_FREE || (K_BITS != 1 && K_BITS != 2)>(smem.gemm.B[cur], br0, l16, ks, fa, fb, wacc);
        }
        cta_lds_barrier();
    }

    if constexpr (BIAS_FREE) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 1);
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 2);
            if (tid_in_g == 0) smem.ep_s.x_sum[mi * 128 + r0_a] = a_sum[mi];
        }
    }
    const int col4 = lane_id << 2;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0_raw = __low2float(s0);
    const float sv0 = BIAS_FREE ? (sv0_raw * EXL3_MUL1_KINV_F32) : sv0_raw;
    const float sv1 = BIAS_FREE ? (__high2float(s0) * EXL3_MUL1_KINV_F32) : __high2float(s0);
    const float sv2 = BIAS_FREE ? (__low2float(s1)  * EXL3_MUL1_KINV_F32) : __low2float(s1);
    const float sv3 = BIAS_FREE ? (__high2float(s1) * EXL3_MUL1_KINV_F32) : __high2float(s1);
    const float col0_bias_sv = (BIAS_FREE && lane_id == 0)
        ? (EXL3_MUL1_WHT128_BIAS_SCALED * WHT128_RSCALE * sv0_raw)
        : 0.0f;
    const int wm_half = warp_m >> 2;
    const int wm_loc  = warp_m & 3;
    const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N_p);

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_base = bm + mi * 128 + mh * 64;
            if (row_base >= M) break;
            if (wm_half == mh) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c = warp_n * 64 + ni * 16 + l16;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = wm_loc * 16 + wmma_acc_row(i, hi);
                        smem.ep_s.ep[r][c] = wacc[mi][ni][i];
                    }
                }
            }
            cta_lds_barrier();

            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int ep_r = warp_id * 4 + rr;
                const int g_r  = row_base + ep_r;
                if (g_r < M) {
                    float4 f = *reinterpret_cast<const float4*>(&smem.ep_s.ep[ep_r][col4]);
                    float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                    wht128_warp_f32(v0, v1, v2, v3, lane_id);
                    if constexpr (BIAS_FREE) {
                        const float row_xsum = (lane_id == 0) ? smem.ep_s.x_sum[mi * 128 + mh * 64 + ep_r] : 0.0f;
                        v0 = fmaf(row_xsum, col0_bias_sv, v0 * sv0);
                        v1 *= sv1; v2 *= sv2; v3 *= sv3;
                    } else {
                        v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
                    }
                    const size_t dst_off = static_cast<size_t>(g_r) * y_stride + bn + col4;
                    if constexpr (OUT_BF16) {
                        if (y_f16 != nullptr) {
                            const uint2 o = make_uint2(
                                static_cast<uint32_t>(exl3_f32_to_bf16_bits_rne(v0)) |
                                    (static_cast<uint32_t>(exl3_f32_to_bf16_bits_rne(v1)) << 16),
                                static_cast<uint32_t>(exl3_f32_to_bf16_bits_rne(v2)) |
                                    (static_cast<uint32_t>(exl3_f32_to_bf16_bits_rne(v3)) << 16));
                            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_f16) + dst_off) = o;
                        }
                        if (y_f32 != nullptr) {
                            *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
                        }
                    } else {
                        if (y_f32 != nullptr) {
                            *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
                        }
                        if (y_f16 != nullptr) {
                            uint2 o;
                            half2 h0 = __floats2half2_rn(v0, v1);
                            half2 h1 = __floats2half2_rn(v2, v3);
                            o.x = *reinterpret_cast<const uint32_t*>(&h0);
                            o.y = *reinterpret_cast<const uint32_t*>(&h1);
                            *reinterpret_cast<uint2*>(y_f16 + dst_off) = o;
                        }
                    }
                }
            }
            if (!(mi == 1 && mh == 1) && (row_base + 64 < M)) cta_lds_barrier();
        }
    }
}

// 256-thread BM=128, BN=128, BK=32 double-buffered multi-output body (32 KiB exact -> 4 CTAs/WGP = 8 waves/SIMD!).
// Gives 144 CTAs = 3.00 exact waves (100.0% eff) on Core-v6 DSA_3out (36 N-blocks) at M=512.
template <int K_BITS, bool BIAS_FREE = true>
__device__ __forceinline__ void exl3_db_bm128_multi_body(
    const Exl3PrefillMultiArgs& args,
    int p, int tile_m, int tile_n, int M, int K,
    Exl3DbMultiSmem<128>& smem
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int BM_TILES = 2;
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);

    const int N_p = args.out_n[p];
    const int bn = (tile_n - args.blk128_off[p]) * BN;
    const int bm = tile_m * BM;
    if (bn >= N_p || bm >= M) return;

    const half* __restrict__ x_rot = args.x_rot[p];
    const uint16_t* __restrict__ trellis = args.trellis[p];
    const half* __restrict__ svh = args.svh[p];
    float* __restrict__ y_f32 = args.y_f32[p];
    half* __restrict__ y_f16 = args.y_f16[p];
    const int y_row_stride = args.y_row_stride[p];

    const int tid      = threadIdx.x;  // 0..255
    const int warp_id  = tid >> 5;     // 0..7
    const int lane_id  = tid & 31;     // 0..31
    const int warp_m   = warp_id >> 1; // 0..3
    const int warp_n   = warp_id & 1;  // 0..1
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    wmma_fv8_t wacc[BM_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wacc[mi][ni] = wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int n_tiles_total = N_p >> 4;
    const int nt_base = bn >> 4;
    const Dq3LaneMeta m3(lane_id);
    const Dq5LaneMeta m5(lane_id);
    const Dq6LaneMeta m6(lane_id);
    constexpr int HALF_KA = (K_BITS == 15) ? 1 : ((K_BITS == 35) ? 3 : 2);
    const DqHalfLaneMeta<HALF_KA> mh(lane_id);
    const BiasFreeLanePlan<K_BITS> bf_pl = make_biasfree_lane_plan<K_BITS>(lane_id);
    (void)m3; (void)mh; (void)bf_pl;

    float a_sum[BM_TILES];
    #pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) a_sum[mi] = 0.0f;

    const int bn0    = warp_id * 16 + group_id;
    const int bn1    = bn0 + 8;
    const int k_in8  = tid_in_g * 2;
    const int b_col0 = exl3_db_col_swz(bn0, 0) + k_in8;
    const int b_col1 = exl3_db_col_swz(bn0, 1) + k_in8;
    const int b_col2 = exl3_db_col_swz(bn0, 2) + k_in8;
    const int b_col3 = exl3_db_col_swz(bn0, 3) + k_in8;

    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = trellis_u32 + static_cast<size_t>(nt_base + warp_id) * TILE_U32;

    const int r0_a  = tid >> 2;       // 0..63
    const int c_a8  = tid & 3;        // 0..3
    const int c_a   = c_a8 << 3;      // 0, 8, 16, 24
    const int a_swz = exl3_db_col_swz(r0_a, c_a8);
    bool v_a[BM_TILES];
    const half* a_ptr[BM_TILES];
    #pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        const int gr = bm + mi * 64 + r0_a;
        v_a[mi] = (gr < M);
        a_ptr[mi] = v_a[mi] ? (x_rot + static_cast<size_t>(gr) * K + c_a) : x_rot;
    }

    auto prefetch_trellis_2tile = [&](const uint32_t* tp,
                                      uint32_t& bw0, uint32_t& bw1,
                                      uint32_t& c00, uint32_t& c01, uint32_t& c02,
                                      uint32_t& c10, uint32_t& c11, uint32_t& c12) {
        if constexpr (BIAS_FREE) {
            exl3_bf_prefetch_2tile<K_BITS>(tp, kt_stride_u32, lane_id, bf_pl,
                                           bw0, bw1, c00, c01, c02, c10, c11, c12);
        } else if constexpr (K_BITS == 2) {
            bw0 = (lane_id < 16) ? __ldg(tp + 0 * kt_stride_u32 + lane_id) : 0u;
            bw1 = (lane_id < 16) ? __ldg(tp + 1 * kt_stride_u32 + lane_id) : 0u;
        } else if constexpr (K_BITS == 3) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            c00 = __ldg(tp  + m3.idx0); c01 = __ldg(tp  + m3.idx1); c02 = __ldg(tp  + m3.idx2);
            c10 = __ldg(tp1 + m3.idx0); c11 = __ldg(tp1 + m3.idx1); c12 = __ldg(tp1 + m3.idx2);
        } else if constexpr (K_BITS == 4) {
            bw0 = __ldg(tp + 0 * kt_stride_u32 + lane_id);
            bw1 = __ldg(tp + 1 * kt_stride_u32 + lane_id);
        } else if constexpr (K_BITS == 5) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            bw0 = __ldg(tp  + m5.idx0[0]); bw1 = __ldg(tp  + m5.idx2[0]);
            c00 = __ldg(tp  + m5.idx0[1]); c01 = __ldg(tp  + m5.idx2[1]);
            c02 = __ldg(tp1 + m5.idx0[0]); c10 = __ldg(tp1 + m5.idx2[0]);
            c11 = __ldg(tp1 + m5.idx0[1]); c12 = __ldg(tp1 + m5.idx2[1]);
        } else if constexpr (K_BITS == 6) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            c00 = __ldg(tp  + m6.idx0); c01 = __ldg(tp  + m6.idx1); c02 = __ldg(tp  + m6.idx2);
            c10 = __ldg(tp1 + m6.idx0); c11 = __ldg(tp1 + m6.idx1); c12 = __ldg(tp1 + m6.idx2);
        } else if constexpr (K_BITS == 8) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            const uint2 v8_0 = __ldg(reinterpret_cast<const uint2*>(tp)  + lane_id);
            const uint2 v8_1 = __ldg(reinterpret_cast<const uint2*>(tp1) + lane_id);
            c00 = v8_0.x; c01 = v8_0.y;
            c10 = v8_1.x; c11 = v8_1.y;
        } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 35) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            const uint32_t lo7 = mh.p0 & 31u;
            const uint32_t hi7 = (mh.p0 >> 5) & 31u;
            const uint32_t lo3 = (mh.p0 >> 15) & 31u;
            const uint32_t hi3 = (mh.p0 >> 20) & 31u;
            bw0 = __ldg(tp  + lo7); bw1 = __ldg(tp  + hi7);
            c00 = __ldg(tp  + lo3); c01 = __ldg(tp  + hi3);
            c02 = __ldg(tp1 + lo7); c10 = __ldg(tp1 + hi7);
            c11 = __ldg(tp1 + lo3); c12 = __ldg(tp1 + hi3);
        }
    };

    auto dequant_store_b = [&](int buf, const uint32_t* tp_base,
                               uint32_t bw0, uint32_t bw1,
                               uint32_t c00, uint32_t c01, uint32_t c02,
                               uint32_t c10, uint32_t c11, uint32_t c12) {
        uint32_t a0, a1, a2, a3;
        if constexpr (BIAS_FREE) {
            (void)tp_base;
            if constexpr (K_BITS == 1 || K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
                exl3_bf_decode_1tile<K_BITS>(bw0, bw1, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 2 || K_BITS == 4) {
                exl3_bf_decode_1tile<K_BITS>(bw0, 0u, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 35 || K_BITS == 6) {
                exl3_bf_decode_1tile<K_BITS>(c00, c01, c02, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 5) {
                exl3_bf_decode_1tile<K_BITS>(bw0, bw1, c00, c01, lane_id, bf_pl, a0, a1, a2, a3);
            } else {
                exl3_bf_decode_1tile<K_BITS>(c00, c01, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            }
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            if constexpr (K_BITS == 1 || K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
                exl3_bf_decode_1tile<K_BITS>(c00, c01, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 2 || K_BITS == 4) {
                exl3_bf_decode_1tile<K_BITS>(bw1, 0u, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 35 || K_BITS == 6) {
                exl3_bf_decode_1tile<K_BITS>(c10, c11, c12, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 5) {
                exl3_bf_decode_1tile<K_BITS>(c02, c10, c11, c12, lane_id, bf_pl, a0, a1, a2, a3);
            } else {
                exl3_bf_decode_1tile<K_BITS>(c10, c11, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            }
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 2) {
            (void)tp_base; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            dq8_mul1_2bit_from_reg_fast(bw0, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_2bit_from_reg_fast(bw1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 3) {
            (void)tp_base; (void)bw0; (void)bw1;
            dq8_mul1_3bit_from_regs_fast(c00, c01, c02, m3, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_3bit_from_regs_fast(c10, c11, c12, m3, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 4) {
            (void)tp_base; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            dq8_mul1_4bit_reg_fast(bw0, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_4bit_reg_fast(bw1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 5) {
            (void)tp_base;
            dq8_mul1_5bit_from_regs_fast(bw0, bw1, c00, c01, m5, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_5bit_from_regs_fast(c02, c10, c11, c12, m5, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 6) {
            (void)tp_base; (void)bw0; (void)bw1;
            dq8_mul1_6bit_from_regs_fast(c00, c01, c02, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_6bit_from_regs_fast(c10, c11, c12, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 8) {
            (void)tp_base; (void)bw0; (void)bw1; (void)c02; (void)c12;
            dq8_exl3_8bit_from_u2_fast(make_uint2(c00, c01), lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_exl3_8bit_from_u2_fast(make_uint2(c10, c11), lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 35) {
            (void)tp_base;
            dq8_half_mul1_from_regs_fast<HALF_KA>(bw0, bw1, c00, c01, mh, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_half_mul1_from_regs_fast<HALF_KA>(c02, c10, c11, c12, mh, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else {
            (void)bw0; (void)bw1; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            dq8_mul1_bits_mma_a<K_BITS>(tp_base, lane_id, m5, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_bits_mma_a<K_BITS>(tp_base + kt_stride_u32, lane_id, m5, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        }
    };

    // Prologue
    {
        #pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            const uint4 av = v_a[mi] ? __ldg(reinterpret_cast<const uint4*>(a_ptr[mi])) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.gemm.A[0][mi * 64 + r0_a][a_swz]) = av;
            if constexpr (BIAS_FREE) a_sum[mi] = exl3_sum_u4_f16(av, a_sum[mi]);
        }
        uint32_t bw0 = 0u, bw1 = 0u, c00 = 0u, c01 = 0u, c02 = 0u, c10 = 0u, c11 = 0u, c12 = 0u;
        prefetch_trellis_2tile(tp_col, bw0, bw1, c00, c01, c02, c10, c11, c12);
        dequant_store_b(0, tp_col, bw0, bw1, c00, c01, c02, c10, c11, c12);
    }
    cta_lds_barrier();

    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;
    const size_t kt_stride_2 = kt_stride_u32 << 1;
    const uint64_t kt_stride_b   = static_cast<uint64_t>(kt_stride_u32) * sizeof(uint32_t);
    const uint64_t kt_stride_2_b = static_cast<uint64_t>(kt_stride_2) * sizeof(uint32_t);
    uint32_t tp_s_lo = 0u, tp_s_hi = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (BIAS_FREE) {
        const uint64_t tp_a = reinterpret_cast<uint64_t>(tp_col + kt_stride_2);
        tp_s_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tp_a));
        tp_s_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tp_a >> 32));
    }
#else
    if constexpr (BIAS_FREE) {
        const uint64_t tp_a = reinterpret_cast<uint64_t>(tp_col + kt_stride_2);
        tp_s_lo = static_cast<uint32_t>(tp_a);
        tp_s_hi = static_cast<uint32_t>(tp_a >> 32);
    }
#endif

    for (int kb = 0; kb + BK < K; kb += BK) {
        const int cur = (kb >> 5) & 1;
        const int nxt = cur ^ 1;
        const int kb_n = kb + BK;

        uint4 a_reg[BM_TILES];
        uint32_t bw0 = 0u, bw1 = 0u, c00 = 0u, c01 = 0u, c02 = 0u, c10 = 0u, c11 = 0u, c12 = 0u;
        const uint32_t* tp_n = tp_col + static_cast<size_t>(kb_n >> 4) * kt_stride_u32;
        if constexpr (BIAS_FREE) {
            const uint64_t base0 = static_cast<uint64_t>(tp_s_lo) | (static_cast<uint64_t>(tp_s_hi) << 32);
            const exl3_sgpr_gptr_u32 tpg0 = reinterpret_cast<exl3_sgpr_gptr_u32>(base0);
            const exl3_sgpr_gptr_u32 tpg1 = reinterpret_cast<exl3_sgpr_gptr_u32>(base0 + kt_stride_b);
            exl3_bf_prefetch_2tile_gptr<K_BITS>(tpg0, tpg1, lane_id, bf_pl,
                                                bw0, bw1, c00, c01, c02, c10, c11, c12);
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                a_reg[mi] = v_a[mi] ? __ldg(reinterpret_cast<const uint4*>(a_ptr[mi] + kb_n)) : make_uint4(0u, 0u, 0u, 0u);
            }
            const uint64_t nxt_tp = base0 + kt_stride_2_b;
            tp_s_lo = static_cast<uint32_t>(nxt_tp);
            tp_s_hi = static_cast<uint32_t>(nxt_tp >> 32);
        } else {
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                a_reg[mi] = v_a[mi] ? __ldg(reinterpret_cast<const uint4*>(a_ptr[mi] + kb_n)) : make_uint4(0u, 0u, 0u, 0u);
            }
            prefetch_trellis_2tile(tp_n, bw0, bw1, c00, c01, c02, c10, c11, c12);
        }

        {
            wmma_hv_t fa[BM_TILES];
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                fa[mi] = ld_wmma_hv_swz(&smem.gemm.A[cur][mi * 64 + ar0][0], l16, 0);
            }
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + 0 * 16][0], l16, 0);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni + 1 < 4) fb[(ni + 1) & 1] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + (ni + 1) * 16][0], l16, 0);
                const wmma_hv_t fbc = fb[ni & 1];
                #pragma unroll
                for (int mi = 0; mi < BM_TILES; ++mi) {
                    wacc[mi][ni] = wmma_f16_f32_fast(fa[mi], fbc, wacc[mi][ni]);
                }
            }
        }
        exl3_sched_barrier();

        uint32_t bp0 = 0u, bp1 = 0u, bp2 = 0u, bp3 = 0u;
        if constexpr (BIAS_FREE && K_BITS == 4) {
            bp0 = __shfl_sync(0xFFFFFFFFu, bw0, (lane_id + 31) & 31);
            bp1 = __shfl_sync(0xFFFFFFFFu, bw1, (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 8) {
            bp0 = __shfl_sync(0xFFFFFFFFu, c01, (lane_id + 31) & 31);
            bp1 = __shfl_sync(0xFFFFFFFFu, c11, (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 2) {
            const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 1);
            const uint32_t i_hi = (i_lo + 15u) & 15u;
            bp0 = __shfl_sync(0xFFFFFFFFu, bw0, i_lo);
            bp1 = __shfl_sync(0xFFFFFFFFu, bw0, i_hi);
            bp2 = __shfl_sync(0xFFFFFFFFu, bw1, i_lo);
            bp3 = __shfl_sync(0xFFFFFFFFu, bw1, i_hi);
            exl3_sched_barrier();
        }

        #pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            *reinterpret_cast<uint4*>(&smem.gemm.A[nxt][mi * 64 + r0_a][a_swz]) = a_reg[mi];
            if constexpr (BIAS_FREE) a_sum[mi] = exl3_sum_u4_f16(a_reg[mi], a_sum[mi]);
        }
        if constexpr (BIAS_FREE && (K_BITS == 2 || K_BITS == 4 || K_BITS == 8)) {
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 4) exl3_bf_decode_4bit_with_u0(bw0, bp0, bf_pl, a0, a1, a2, a3);
            else if constexpr (K_BITS == 8) exl3_bf_decode_8bit_with_u0(c00, c01, bp0, bf_pl, a0, a1, a2, a3);
            else exl3_bf_decode_2bit_with_u(bp0, bp1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col1]) = a3;
            if constexpr (K_BITS == 4) exl3_bf_decode_4bit_with_u0(bw1, bp1, bf_pl, a0, a1, a2, a3);
            else if constexpr (K_BITS == 8) exl3_bf_decode_8bit_with_u0(c10, c11, bp1, bf_pl, a0, a1, a2, a3);
            else exl3_bf_decode_2bit_with_u(bp2, bp3, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col3]) = a3;
        } else {
            dequant_store_b(nxt, tp_n, bw0, bw1, c00, c01, c02, c10, c11, c12);
        }
        exl3_sched_barrier();

        {
            wmma_hv_t fa[BM_TILES];
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                fa[mi] = ld_wmma_hv_swz(&smem.gemm.A[cur][mi * 64 + ar0][0], l16, 1);
            }
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + 0 * 16][0], l16, 1);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni + 1 < 4) fb[(ni + 1) & 1] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + (ni + 1) * 16][0], l16, 1);
                const wmma_hv_t fbc = fb[ni & 1];
                #pragma unroll
                for (int mi = 0; mi < BM_TILES; ++mi) {
                    wacc[mi][ni] = wmma_f16_f32_fast(fa[mi], fbc, wacc[mi][ni]);
                }
            }
        }
        cta_lds_barrier();
    }

    if (K > 0) {
        const int cur = ((K - BK) >> 5) & 1;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma_hv_t fa[BM_TILES];
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                fa[mi] = ld_wmma_hv_swz(&smem.gemm.A[cur][mi * 64 + ar0][0], l16, ks);
            }
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + 0 * 16][0], l16, ks);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni + 1 < 4) fb[(ni + 1) & 1] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + (ni + 1) * 16][0], l16, ks);
                const wmma_hv_t fbc = fb[ni & 1];
                #pragma unroll
                for (int mi = 0; mi < BM_TILES; ++mi) {
                    wacc[mi][ni] = wmma_f16_f32_fast(fa[mi], fbc, wacc[mi][ni]);
                }
            }
        }
        cta_lds_barrier();
    }

    if constexpr (BIAS_FREE) {
        #pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 1);
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 2);
        }
    }
    const int col4 = lane_id << 2;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0_raw = __low2float(s0);
    const float sv0 = BIAS_FREE ? (sv0_raw * EXL3_MUL1_KINV_F32) : sv0_raw;
    const float sv1 = BIAS_FREE ? (__high2float(s0) * EXL3_MUL1_KINV_F32) : __high2float(s0);
    const float sv2 = BIAS_FREE ? (__low2float(s1)  * EXL3_MUL1_KINV_F32) : __low2float(s1);
    const float sv3 = BIAS_FREE ? (__high2float(s1) * EXL3_MUL1_KINV_F32) : __high2float(s1);
    const float col0_bias_sv = (BIAS_FREE && lane_id == 0)
        ? (EXL3_MUL1_WHT128_BIAS_SCALED * WHT128_RSCALE * sv0_raw)
        : 0.0f;
    const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N_p);

    #pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        if (bm + mi * 64 >= M) break;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c = warp_n * 64 + ni * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = warp_m * 16 + wmma_acc_row(i, hi);
                smem.ep[r][c] = wacc[mi][ni][i];
            }
        }
        cta_lds_barrier();

        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int ep_r = warp_id * 8 + rr;
            const int g_r  = bm + mi * 64 + ep_r;
            if (g_r < M) {
                float4 f = *reinterpret_cast<const float4*>(&smem.ep[ep_r][col4]);
                float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                wht128_warp_f32(v0, v1, v2, v3, lane_id);
                if constexpr (BIAS_FREE) {
                    const float row_xsum = __shfl_sync(0xFFFFFFFFu, a_sum[mi], rr << 2);
                    v0 = fmaf(row_xsum, col0_bias_sv, v0 * sv0);
                    v1 *= sv1; v2 *= sv2; v3 *= sv3;
                } else {
                    v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
                }
                const size_t dst_off = static_cast<size_t>(g_r) * y_stride + bn + col4;
                if (y_f32 != nullptr) {
                    *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
                }
                if (y_f16 != nullptr) {
                    uint2 o;
                    half2 h0 = __floats2half2_rn(v0, v1);
                    half2 h1 = __floats2half2_rn(v2, v3);
                    o.x = *reinterpret_cast<const uint32_t*>(&h0);
                    o.y = *reinterpret_cast<const uint32_t*>(&h1);
                    *reinterpret_cast<uint2*>(y_f16 + dst_off) = o;
                }
            }
        }
        if (mi + 1 < BM_TILES && bm + (mi + 1) * 64 < M) cta_lds_barrier();
    }
}

template <int K_BITS, bool BIAS_FREE = true, bool OUT_BF16 = false>
__global__ __launch_bounds__(512)
void exl3_prefill_gemm_hip_db_bm256_multi_kernel(
    Exl3PrefillMultiArgs args,
    int M, int K
) {
    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    if (tile_n >= args.blk128_off[args.count]) return;
    // WS-A-3: bit-exact descending tile-M permutation (GDP_4out opt-in, see Exl3PrefillMultiArgs::reverse_m).
    const int tile_m_eff = args.reverse_m ? (num_m - 1 - tile_m) : tile_m;

    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && tile_n >= args.blk128_off[i]) p = i;
    }

    __shared__ Exl3DbMultiSmem<256> smem;
    exl3_db_bm256_multi_body<K_BITS, BIAS_FREE, OUT_BF16>(args, p, tile_m_eff, tile_n, M, K, smem);
}

// Mixed-BPW shared-memory double-buffered multi-output kernel (BM=128 or BM=256).
// Dispatches args.bits[p] ONCE at CTA prologue (zero warp divergence inside K-loop).
template <int BM, bool ONLY_5_8 = false, bool BIAS_FREE = true>
__global__ __launch_bounds__(BM == 256 ? 512 : 256, BM == 256 ? 2 : 4)
void exl3_prefill_gemm_hip_db_multi_mixed_kernel(
    Exl3PrefillMultiArgs args,
    int M, int K
) {
    static_assert(BM == 128 || BM == 256, "BM must be 128 or 256");
    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    if (tile_n >= args.blk128_off[args.count]) return;
    // WS-A-3: bit-exact descending tile-M permutation (GDP_4out opt-in, see Exl3PrefillMultiArgs::reverse_m).
    const int tile_m_eff = args.reverse_m ? (num_m - 1 - tile_m) : tile_m;

    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && tile_n >= args.blk128_off[i]) p = i;
    }

    __shared__ Exl3DbMultiSmem<BM> smem;
    auto run = [&]<int B>() {
        if constexpr (BM == 256) {
            exl3_db_bm256_multi_body<B, BIAS_FREE>(args, p, tile_m_eff, tile_n, M, K, smem);
        } else {
            exl3_db_bm128_multi_body<B, BIAS_FREE>(args, p, tile_m_eff, tile_n, M, K, smem);
        }
    };
    if constexpr (ONLY_5_8) {
        if (args.bits[p] == 5) run.template operator()<5>();
        else                   run.template operator()<8>();
    } else {
        switch (args.bits[p]) {
            case 5:  run.template operator()<5>();  break;
            case 8:  run.template operator()<8>();  break;
            case 4:  run.template operator()<4>();  break;
            case 6:  run.template operator()<6>();  break;
            case 1:  run.template operator()<1>();  break;
            case 2:  run.template operator()<2>();  break;
            case 3:  run.template operator()<3>();  break;
            case 15: run.template operator()<15>(); break;
            case 25: run.template operator()<25>(); break;
            case 35: run.template operator()<35>(); break;
            default: break;
        }
    }
}

// ============================================================================
// 1a-HIP-256-SK. 512-thread Split-K BM=256, BN=128 (for deep-K / 48-64 CTA shapes!)
//                FP16_PARTIALS=true: coalesced uint4 FP16 stores via smem.ep[128][128]
//                (halves traffic + shrinks shexp_w1 partials 25.2 -> 12.6 MB, zero extra LDS!).
//                FP16_PARTIALS=false: exact FP32 partials fallback.
// ============================================================================
template <int K_BITS, bool FP16_PARTIALS = false, bool BIAS_FREE = true>
__global__ __launch_bounds__(512)
void exl3_prefill_gemm_hip_db_bm256_splitk_kernel(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    void* __restrict__ partials,
    int M, int K, int N,
    int split_k
) {
    constexpr int BM = 256;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STRIDE_K = BK; // XOR-swizzled 1-way LDS -> 48 KiB (down from 60 KiB!)
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);

    const int tile_n = blockIdx.x;
    const int tile_m = blockIdx.y;
    const int sk     = blockIdx.z;
    const int bn = tile_n * BN;
    const int bm = tile_m * BM;
    if (bn >= N || bm >= M) return;

    const int k_tiles_32 = K >> 5;
    const int kb_begin = ((sk * k_tiles_32) / split_k) << 5;
    const int kb_end   = (((sk + 1) * k_tiles_32) / split_k) << 5;
    if (kb_begin >= kb_end) return;

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane_id  = tid & 31;
    const int warp_m   = warp_id >> 1;
    const int warp_n   = warp_id & 1;
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    union alignas(16) SharedMem {
        struct {
            half A[2][BM][STRIDE_K]; // 32 KiB
            half B[2][BN][STRIDE_K]; // 16 KiB -> 48 KiB total!
        } gemm;
        struct {
            half ep[128][BN];        // 32 KiB
            float x_sum[BM];         // 1 KiB -> 33 KiB <= 48 KiB!
        } ep_s;
    };
    __shared__ SharedMem smem;

    wmma_fv8_t wacc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wacc[mi][ni] = wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int n_tiles_total = N >> 4;
    const int nt_base = bn >> 4;
    const Dq3LaneMeta m3(lane_id);
    const Dq5LaneMeta m5(lane_id);
    const Dq6LaneMeta m6(lane_id);
    constexpr int HALF_KA = (K_BITS == 15) ? 1 : ((K_BITS == 35) ? 3 : 2);
    const DqHalfLaneMeta<HALF_KA> mh(lane_id);
    const BiasFreeLanePlan<K_BITS> bf_pl = make_biasfree_lane_plan<K_BITS>(lane_id);
    (void)m3; (void)mh; (void)bf_pl;

    float a_sum[2] = {0.0f, 0.0f};

    const int nt_loc = warp_id >> 1;
    const int kt_loc = warp_id & 1;
    const int bn0    = nt_loc * 16 + group_id;
    const int bn1    = bn0 + 8;
    const int k_in8  = tid_in_g * 2;
    const int b_col0 = exl3_db_col_swz(bn0, kt_loc * 2) + k_in8;
    const int b_col1 = exl3_db_col_swz(bn0, kt_loc * 2 + 1) + k_in8;

    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = trellis_u32 + static_cast<size_t>(kt_loc) * kt_stride_u32
                                         + static_cast<size_t>(nt_base + nt_loc) * TILE_U32;

    const int r0_a  = tid >> 2;
    const int c_a8  = tid & 3;
    const int c_a   = c_a8 << 3;
    const int a_swz = exl3_db_col_swz(r0_a, c_a8);
    bool v_a[2];
    const half* a_ptr[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gr = bm + mi * 128 + r0_a;
        v_a[mi] = (gr < M);
        a_ptr[mi] = v_a[mi] ? (x_rot + static_cast<size_t>(gr) * K + c_a) : x_rot;
    }

    auto prefetch_trellis_1tile = [&](const uint32_t* tp,
                                      uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        if constexpr (BIAS_FREE) {
            exl3_bf_prefetch_1tile<K_BITS>(tp, lane_id, bf_pl, d0, d1, d2, d3);
        } else if constexpr (K_BITS == 4) {
            d0 = __ldg(tp + lane_id);
        } else if constexpr (K_BITS == 5) {
            d0 = __ldg(tp + m5.idx0[0]); d1 = __ldg(tp + m5.idx2[0]);
            d2 = __ldg(tp + m5.idx0[1]); d3 = __ldg(tp + m5.idx2[1]);
        } else if constexpr (K_BITS == 6) {
            d0 = __ldg(tp + m6.idx0); d1 = __ldg(tp + m6.idx1); d2 = __ldg(tp + m6.idx2);
        } else if constexpr (K_BITS == 8) {
            const uint2 v8 = __ldg(reinterpret_cast<const uint2*>(tp) + lane_id);
            d0 = v8.x; d1 = v8.y;
        }
    };

    auto dequant_store_1tile = [&](int buf, const uint32_t* tp_base,
                                   uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
        uint32_t a0, a1, a2, a3;
        if constexpr (BIAS_FREE) {
            (void)tp_base;
            exl3_bf_decode_1tile<K_BITS>(d0, d1, d2, d3, lane_id, bf_pl, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 4) {
            (void)tp_base; (void)d1; (void)d2; (void)d3;
            dq8_mul1_4bit_reg_fast(d0, lane_id, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 5) {
            (void)tp_base;
            dq8_mul1_5bit_from_regs_fast(d0, d1, d2, d3, m5, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 6) {
            (void)tp_base; (void)d3;
            dq8_mul1_6bit_from_regs_fast(d0, d1, d2, m6, a0, a1, a2, a3);
        } else if constexpr (K_BITS == 8) {
            (void)tp_base; (void)d2; (void)d3;
            dq8_exl3_8bit_from_u2_fast(make_uint2(d0, d1), lane_id, a0, a1, a2, a3);
        } else {
            (void)d0; (void)d1; (void)d2; (void)d3;
            dq8_mul1_bits_mma_a<K_BITS>(tp_base, lane_id, m5, m6, a0, a1, a2, a3);
        }
        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
    };

    // Prologue at kb_begin
    {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const uint4 av = v_a[mi] ? __ldg(reinterpret_cast<const uint4*>(a_ptr[mi] + kb_begin)) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.gemm.A[0][mi * 128 + r0_a][a_swz]) = av;
            if constexpr (BIAS_FREE) a_sum[mi] = exl3_sum_u4_f16(av, a_sum[mi]);
        }
        const uint32_t* tp0 = tp_col + static_cast<size_t>(kb_begin >> 4) * kt_stride_u32;
        uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        prefetch_trellis_1tile(tp0, d0, d1, d2, d3);
        dequant_store_1tile(0, tp0, d0, d1, d2, d3);
    }
    cta_lds_barrier();

    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;
    int buf = 0;

    // W20-1: in-place refilled prefetch registers (see exl3_prefill_gemm_hip_db_bm256_kernel).
    const size_t kt_stride_2 = kt_stride_u32 << 1;
    const half* ap0 = a_ptr[0] + kb_begin + BK;
    const half* ap1 = a_ptr[1] + kb_begin + BK;
    const uint32_t* tp_n = tp_col + static_cast<size_t>((kb_begin + BK) >> 4) * kt_stride_u32;
#if EXL3_HAS_RAW_BUF_B32_B64
    const exl3_buf_rsrc_u32_t tp_rsrc = exl3_make_buf_rsrc_u32(tp_n);
    const uint32_t tp_step_b = static_cast<uint32_t>(kt_stride_2 * sizeof(uint32_t));
    uint32_t tp_soff_b = 0u;
#else
    uint32_t tp_s_lo = 0u, tp_s_hi = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (BIAS_FREE) {
        const uint64_t tp_a = reinterpret_cast<uint64_t>(tp_n);
        tp_s_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tp_a));
        tp_s_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tp_a >> 32));
    }
#else
    if constexpr (BIAS_FREE) {
        const uint64_t tp_a = reinterpret_cast<uint64_t>(tp_n);
        tp_s_lo = static_cast<uint32_t>(tp_a);
        tp_s_hi = static_cast<uint32_t>(tp_a >> 32);
    }
#endif
    const uint64_t kt_stride_2_b = static_cast<uint64_t>(kt_stride_2) * sizeof(uint32_t);
#endif
    uint4 a_reg[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
    auto issue_prefetch = [&]() {
        // Rows past M alias row 0 (a_ptr = x_rot), so the load is always valid; step() zeroes them.
        if constexpr (BIAS_FREE) {
#if EXL3_HAS_RAW_BUF_B32_B64
            exl3_bf_prefetch_1tile_rsrc<K_BITS>(tp_rsrc, tp_soff_b, lane_id, bf_pl, d0, d1, d2, d3);
#else
            const exl3_sgpr_gptr_u32 tpg = reinterpret_cast<exl3_sgpr_gptr_u32>(
                static_cast<uint64_t>(tp_s_lo) | (static_cast<uint64_t>(tp_s_hi) << 32));
            exl3_bf_prefetch_1tile_gptr<K_BITS>(tpg, lane_id, bf_pl, d0, d1, d2, d3);
#endif
            exl3_sched_barrier_relaxed(); // keep LLVM from clustering the A loads ahead of the trellis
            a_reg[0] = __ldg(reinterpret_cast<const uint4*>(ap0));
            a_reg[1] = __ldg(reinterpret_cast<const uint4*>(ap1));
        } else {
            a_reg[0] = __ldg(reinterpret_cast<const uint4*>(ap0));
            a_reg[1] = __ldg(reinterpret_cast<const uint4*>(ap1));
            prefetch_trellis_1tile(tp_n, d0, d1, d2, d3);
        }
    };
    auto step = [&]<bool HAS_NEXT>() {
        const int cur = buf;
        const int nxt = buf ^ 1;
        buf = nxt;

        {
            wmma_hv_t fa[2];
            fa[0] = ld_wmma_hv_swz(&smem.gemm.A[cur][ar0][0], l16, 0);
            fa[1] = ld_wmma_hv_swz(&smem.gemm.A[cur][128 + ar0][0], l16, 0);
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0][0], l16, 0);
            exl3_db_bm256_wmma_from_preloaded<BIAS_FREE || (K_BITS != 1 && K_BITS != 2)>(smem.gemm.B[cur], br0, l16, 0, fa, fb, wacc);
        }
        exl3_sched_barrier();

        uint32_t d_u0 = 0u, d_u1 = 0u;
        if constexpr (BIAS_FREE && K_BITS == 4) {
            d_u0 = __shfl_sync(0xFFFFFFFFu, d0, (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 8) {
            d_u0 = __shfl_sync(0xFFFFFFFFu, d1, (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 5) {
            d_u0 = __shfl_sync(0xFFFFFFFFu, exl3_bf5_send_word(d0, d1, lane_id), (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 2) {
            const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 1);
            const uint32_t i_hi = (i_lo + 15u) & 15u;
            d_u0 = __shfl_sync(0xFFFFFFFFu, d0, i_lo);
            d_u1 = __shfl_sync(0xFFFFFFFFu, d0, i_hi);
            exl3_sched_barrier();
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            if (!v_a[mi]) a_reg[mi] = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(&smem.gemm.A[nxt][r0_a][a_swz])       = a_reg[0];
        *reinterpret_cast<uint4*>(&smem.gemm.A[nxt][128 + r0_a][a_swz]) = a_reg[1];
        if constexpr (BIAS_FREE) {
            a_sum[0] = exl3_sum_u4_f16(a_reg[0], a_sum[0]);
            a_sum[1] = exl3_sum_u4_f16(a_reg[1], a_sum[1]);
        }
        // Issue the ks=1 LDS reads now so their latency hides behind the dequant VALU.
        wmma_hv_t fa1[2];
        fa1[0] = ld_wmma_hv_swz(&smem.gemm.A[cur][ar0][0], l16, 1);
        fa1[1] = ld_wmma_hv_swz(&smem.gemm.A[cur][128 + ar0][0], l16, 1);
        wmma_hv_t fb1[2];
        fb1[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0][0], l16, 1);
        exl3_sched_barrier();
        if constexpr (BIAS_FREE && (K_BITS == 2 || K_BITS == 4 || K_BITS == 5 || K_BITS == 8)) {
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 4) exl3_bf_decode_4bit_with_u0(d0, d_u0, bf_pl, a0, a1, a2, a3);
            else if constexpr (K_BITS == 8) exl3_bf_decode_8bit_with_u0(d0, d1, d_u0, bf_pl, a0, a1, a2, a3);
            else if constexpr (K_BITS == 5) exl3_bf_decode_5bit_with_u0(d0, d1, d_u0, lane_id, bf_pl, a0, a1, a2, a3);
            else exl3_bf_decode_2bit_with_u(d_u0, d_u1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col1]) = a3;
        } else {
            dequant_store_1tile(nxt, tp_n, d0, d1, d2, d3);
        }
        exl3_sched_barrier();
        if constexpr (HAS_NEXT) {
            ap0 += BK; ap1 += BK;
            if constexpr (BIAS_FREE) {
#if EXL3_HAS_RAW_BUF_B32_B64
                tp_soff_b += tp_step_b;
#else
                const uint64_t nxt_tp = (static_cast<uint64_t>(tp_s_lo) | (static_cast<uint64_t>(tp_s_hi) << 32)) + kt_stride_2_b;
                tp_s_lo = static_cast<uint32_t>(nxt_tp);
                tp_s_hi = static_cast<uint32_t>(nxt_tp >> 32);
#endif
            } else {
                tp_n += kt_stride_2;
            }
            issue_prefetch();
        }
        exl3_sched_barrier_relaxed();

        exl3_db_bm256_wmma_from_preloaded<BIAS_FREE || (K_BITS != 1 && K_BITS != 2)>(smem.gemm.B[cur], br0, l16, 1, fa1, fb1, wacc);
        cta_lds_barrier();
    };
    if (kb_begin + BK < kb_end) {
        issue_prefetch();
        for (int kb = kb_begin; kb + 2 * BK < kb_end; kb += BK) step.template operator()<true>();
        step.template operator()<false>();
    }

    // Peeled final BK=32 tile
    {
        const int cur = buf;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma_hv_t fa[2];
            fa[0] = ld_wmma_hv_swz(&smem.gemm.A[cur][ar0][0], l16, ks);
            fa[1] = ld_wmma_hv_swz(&smem.gemm.A[cur][128 + ar0][0], l16, ks);
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0][0], l16, ks);
            exl3_db_bm256_wmma_from_preloaded<BIAS_FREE || (K_BITS != 1 && K_BITS != 2)>(smem.gemm.B[cur], br0, l16, ks, fa, fb, wacc);
        }
        cta_lds_barrier();
    }

    // Convert raw bias-free sums back to exact true partials BEFORE FP16 rounding (zero overflow!).
    if constexpr (BIAS_FREE) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 1);
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 2);
            if (tid_in_g == 0) smem.ep_s.x_sum[mi * 128 + r0_a] = a_sum[mi];
        }
        cta_lds_barrier();
    }

    if constexpr (FP16_PARTIALS) {
        half* p16_dst = static_cast<half*>(partials) + static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N);
        const int ep_r_lane = (warp_id << 1) + (lane_id >> 4); // 0..31
        const int ep_c8     = (lane_id & 15) << 3;             // 0, 8, ..., 120
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            if (bm + mi * 128 >= M) break;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = warp_n * 64 + ni * 16 + l16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = warp_m * 16 + wmma_acc_row(i, hi);
                    float val = wacc[mi][ni][i];
                    if constexpr (BIAS_FREE) {
                        val = fmaf(smem.ep_s.x_sum[mi * 128 + r], EXL3_MUL1_KBIAS_F32, val * EXL3_MUL1_KINV_F32);
                    }
                    smem.ep_s.ep[r][c] = __float2half_rn(val);
                }
            }
            cta_lds_barrier();
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int ep_r = rr * 32 + ep_r_lane;
                const int g_r  = bm + mi * 128 + ep_r;
                if (g_r < M) {
                    *reinterpret_cast<uint4*>(p16_dst + static_cast<size_t>(g_r) * N + bn + ep_c8) =
                        *reinterpret_cast<const uint4*>(&smem.ep_s.ep[ep_r][ep_c8]);
                }
            }
            if (mi == 0 && bm + 128 < M) cta_lds_barrier();
        }
    } else {
        float* p_dst = static_cast<float*>(partials) + static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = bn + warp_n * 64 + ni * 16 + l16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r_loc = warp_m * 16 + wmma_acc_row(i, hi);
                    const int r = bm + mi * 128 + r_loc;
                    if (r < M) {
                        float val = wacc[mi][ni][i];
                        if constexpr (BIAS_FREE) {
                            val = fmaf(smem.ep_s.x_sum[mi * 128 + r_loc], EXL3_MUL1_KBIAS_F32, val * EXL3_MUL1_KINV_F32);
                        }
                        p_dst[static_cast<size_t>(r) * N + c] = val;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 1a-HIP-SK. Split-K Double-Buffered WMMA EXL3 Prefill GEMM (BM=64, BN=128, BK=32)
//            - Targets small-N shapes (e.g. N=128/256/768) that otherwise underfill 48 WGPs.
//            - XOR-swizzled 24 KiB LDS (down from 30 KiB -> 5 CTAs/WGP ceiling on gfx1100!).
//            - FP16_PARTIALS=true: coalesced uint4 FP16 stores via smem.ep_s.ep[64][128] (16.25 KiB <= 24 KiB).
// ============================================================================
template <int K_BITS, bool FP16_PARTIALS = false, bool BIAS_FREE = true>
__global__ __launch_bounds__(256)
void exl3_prefill_gemm_hip_db_splitk_kernel(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    void* __restrict__ partials, // [split_k, M, N]
    int M, int K, int N,
    int split_k
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STRIDE_K = BK; // XOR-swizzled 1-way LDS -> 24 KiB (5 CTAs/WGP!)
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);

    const int tile_n = blockIdx.x;
    const int tile_m = blockIdx.y;
    const int sk     = blockIdx.z;
    const int bn = tile_n * BN;
    const int bm = tile_m * BM;
    if (bn >= N || bm >= M) return;

    const int k_tiles_32 = K >> 5;
    const int kb_begin = ((sk * k_tiles_32) / split_k) << 5;
    const int kb_end   = (((sk + 1) * k_tiles_32) / split_k) << 5;
    if (kb_begin >= kb_end) return;

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane_id  = tid & 31;
    const int warp_m   = warp_id >> 1;
    const int warp_n   = warp_id & 1;
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    union alignas(16) SharedMem {
        struct {
            half A[2][BM][STRIDE_K]; // 8 KiB
            half B[2][BN][STRIDE_K]; // 16 KiB -> 24 KiB total!
        } gemm;
        struct {
            half ep[64][BN];         // 16 KiB
            float x_sum[BM];         // 256 B -> 16.25 KiB <= 24 KiB!
        } ep_s;
    };
    __shared__ SharedMem smem;

    wmma_fv8_t wacc[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        wacc[ni] = wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int n_tiles_total = N >> 4;
    const int nt_base = bn >> 4;
    const Dq3LaneMeta m3(lane_id);
    const Dq5LaneMeta m5(lane_id);
    const Dq6LaneMeta m6(lane_id);
    const BiasFreeLanePlan<K_BITS> bf_pl = make_biasfree_lane_plan<K_BITS>(lane_id);
    (void)m3; (void)bf_pl;

    float a_sum = 0.0f;

    const int bn0    = warp_id * 16 + group_id;
    const int bn1    = bn0 + 8;
    const int k_in8  = tid_in_g * 2;
    const int b_col0 = exl3_db_col_swz(bn0, 0) + k_in8;
    const int b_col1 = exl3_db_col_swz(bn0, 1) + k_in8;
    const int b_col2 = exl3_db_col_swz(bn0, 2) + k_in8;
    const int b_col3 = exl3_db_col_swz(bn0, 3) + k_in8;

    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = trellis_u32 + static_cast<size_t>(nt_base + warp_id) * TILE_U32;

    const int r0_a   = tid >> 2;
    const int c_a8   = tid & 3;
    const int c_a    = c_a8 << 3;
    const int a_swz  = exl3_db_col_swz(r0_a, c_a8);
    const int gr     = bm + r0_a;
    const bool v_a   = (gr < M);
    const half* a_ptr = v_a ? (x_rot + static_cast<size_t>(gr) * K + c_a) : x_rot;

    auto prefetch_trellis_2tile = [&](const uint32_t* tp,
                                      uint32_t& bw0, uint32_t& bw1,
                                      uint32_t& c00, uint32_t& c01, uint32_t& c02,
                                      uint32_t& c10, uint32_t& c11, uint32_t& c12) {
        if constexpr (BIAS_FREE) {
            exl3_bf_prefetch_2tile<K_BITS>(tp, kt_stride_u32, lane_id, bf_pl,
                                           bw0, bw1, c00, c01, c02, c10, c11, c12);
        } else if constexpr (K_BITS == 4) {
            bw0 = __ldg(tp + 0 * kt_stride_u32 + lane_id);
            bw1 = __ldg(tp + 1 * kt_stride_u32 + lane_id);
        } else if constexpr (K_BITS == 5) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            bw0 = __ldg(tp  + m5.idx0[0]); bw1 = __ldg(tp  + m5.idx2[0]);
            c00 = __ldg(tp  + m5.idx0[1]); c01 = __ldg(tp  + m5.idx2[1]);
            c02 = __ldg(tp1 + m5.idx0[0]); c10 = __ldg(tp1 + m5.idx2[0]);
            c11 = __ldg(tp1 + m5.idx0[1]); c12 = __ldg(tp1 + m5.idx2[1]);
        } else if constexpr (K_BITS == 6) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            c00 = __ldg(tp  + m6.idx0); c01 = __ldg(tp  + m6.idx1); c02 = __ldg(tp  + m6.idx2);
            c10 = __ldg(tp1 + m6.idx0); c11 = __ldg(tp1 + m6.idx1); c12 = __ldg(tp1 + m6.idx2);
        } else if constexpr (K_BITS == 8) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            const uint2 v8_0 = __ldg(reinterpret_cast<const uint2*>(tp)  + lane_id);
            const uint2 v8_1 = __ldg(reinterpret_cast<const uint2*>(tp1) + lane_id);
            c00 = v8_0.x; c01 = v8_0.y;
            c10 = v8_1.x; c11 = v8_1.y;
        }
    };

    auto dequant_store_b = [&](int buf, const uint32_t* tp_base,
                               uint32_t bw0, uint32_t bw1,
                               uint32_t c00, uint32_t c01, uint32_t c02,
                               uint32_t c10, uint32_t c11, uint32_t c12) {
        uint32_t a0, a1, a2, a3;
        if constexpr (BIAS_FREE) {
            (void)tp_base;
            if constexpr (K_BITS == 1 || K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
                exl3_bf_decode_1tile<K_BITS>(bw0, bw1, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 2 || K_BITS == 4) {
                exl3_bf_decode_1tile<K_BITS>(bw0, 0u, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 35 || K_BITS == 6) {
                exl3_bf_decode_1tile<K_BITS>(c00, c01, c02, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 5) {
                exl3_bf_decode_1tile<K_BITS>(bw0, bw1, c00, c01, lane_id, bf_pl, a0, a1, a2, a3);
            } else {
                exl3_bf_decode_1tile<K_BITS>(c00, c01, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            }
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            if constexpr (K_BITS == 1 || K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
                exl3_bf_decode_1tile<K_BITS>(c00, c01, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 2 || K_BITS == 4) {
                exl3_bf_decode_1tile<K_BITS>(bw1, 0u, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 35 || K_BITS == 6) {
                exl3_bf_decode_1tile<K_BITS>(c10, c11, c12, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            } else if constexpr (K_BITS == 5) {
                exl3_bf_decode_1tile<K_BITS>(c02, c10, c11, c12, lane_id, bf_pl, a0, a1, a2, a3);
            } else {
                exl3_bf_decode_1tile<K_BITS>(c10, c11, 0u, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            }
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 4) {
            (void)tp_base; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            dq8_mul1_4bit_reg_fast(bw0, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_4bit_reg_fast(bw1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 5) {
            (void)tp_base;
            dq8_mul1_5bit_from_regs_fast(bw0, bw1, c00, c01, m5, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_5bit_from_regs_fast(c02, c10, c11, c12, m5, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 6) {
            (void)tp_base; (void)bw0; (void)bw1;
            dq8_mul1_6bit_from_regs_fast(c00, c01, c02, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_6bit_from_regs_fast(c10, c11, c12, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 8) {
            (void)tp_base; (void)bw0; (void)bw1; (void)c02; (void)c12;
            dq8_exl3_8bit_from_u2_fast(make_uint2(c00, c01), lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_exl3_8bit_from_u2_fast(make_uint2(c10, c11), lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        } else {
            (void)bw0; (void)bw1; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            dq8_mul1_bits_mma_a<K_BITS>(tp_base, lane_id, m5, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col1]) = a3;
            dq8_mul1_bits_mma_a<K_BITS>(tp_base + kt_stride_u32, lane_id, m5, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_col3]) = a3;
        }
    };

    // Prologue at kb_begin
    {
        const uint4 av = v_a ? __ldg(reinterpret_cast<const uint4*>(a_ptr + kb_begin)) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smem.gemm.A[0][r0_a][a_swz]) = av;
        if constexpr (BIAS_FREE) a_sum = exl3_sum_u4_f16(av, a_sum);
        const uint32_t* tp0 = tp_col + static_cast<size_t>(kb_begin >> 4) * kt_stride_u32;
        uint32_t bw0 = 0u, bw1 = 0u, c00 = 0u, c01 = 0u, c02 = 0u, c10 = 0u, c11 = 0u, c12 = 0u;
        prefetch_trellis_2tile(tp0, bw0, bw1, c00, c01, c02, c10, c11, c12);
        dequant_store_b(0, tp0, bw0, bw1, c00, c01, c02, c10, c11, c12);
    }
    cta_lds_barrier();

    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;
    int buf = 0;
    const uint64_t kt_stride_b   = static_cast<uint64_t>(kt_stride_u32) * sizeof(uint32_t);
    const uint64_t kt_stride_2_b = kt_stride_b << 1;
    uint32_t tp_s_lo = 0u, tp_s_hi = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (BIAS_FREE) {
        const uint64_t tp_a = reinterpret_cast<uint64_t>(tp_col + static_cast<size_t>((kb_begin + BK) >> 4) * kt_stride_u32);
        tp_s_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tp_a));
        tp_s_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tp_a >> 32));
    }
#else
    if constexpr (BIAS_FREE) {
        const uint64_t tp_a = reinterpret_cast<uint64_t>(tp_col + static_cast<size_t>((kb_begin + BK) >> 4) * kt_stride_u32);
        tp_s_lo = static_cast<uint32_t>(tp_a);
        tp_s_hi = static_cast<uint32_t>(tp_a >> 32);
    }
#endif

    for (int kb = kb_begin; kb + BK < kb_end; kb += BK) {
        const int cur = buf;
        const int nxt = buf ^ 1;
        buf = nxt;
        const int kb_n = kb + BK;

        uint4 a_reg;
        uint32_t bw0 = 0u, bw1 = 0u, c00 = 0u, c01 = 0u, c02 = 0u, c10 = 0u, c11 = 0u, c12 = 0u;
        const uint32_t* tp_n = tp_col + static_cast<size_t>(kb_n >> 4) * kt_stride_u32;
        if constexpr (BIAS_FREE) {
            const uint64_t base0 = static_cast<uint64_t>(tp_s_lo) | (static_cast<uint64_t>(tp_s_hi) << 32);
            const exl3_sgpr_gptr_u32 tpg0 = reinterpret_cast<exl3_sgpr_gptr_u32>(base0);
            const exl3_sgpr_gptr_u32 tpg1 = reinterpret_cast<exl3_sgpr_gptr_u32>(base0 + kt_stride_b);
            exl3_bf_prefetch_2tile_gptr<K_BITS>(tpg0, tpg1, lane_id, bf_pl,
                                                bw0, bw1, c00, c01, c02, c10, c11, c12);
            a_reg = v_a ? __ldg(reinterpret_cast<const uint4*>(a_ptr + kb_n)) : make_uint4(0u, 0u, 0u, 0u);
            const uint64_t nxt_tp = base0 + kt_stride_2_b;
            tp_s_lo = static_cast<uint32_t>(nxt_tp);
            tp_s_hi = static_cast<uint32_t>(nxt_tp >> 32);
        } else {
            a_reg = v_a ? __ldg(reinterpret_cast<const uint4*>(a_ptr + kb_n)) : make_uint4(0u, 0u, 0u, 0u);
            prefetch_trellis_2tile(tp_n, bw0, bw1, c00, c01, c02, c10, c11, c12);
        }

        {
            const wmma_hv_t fa = ld_wmma_hv_swz(&smem.gemm.A[cur][ar0][0], l16, 0);
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0][0], l16, 0);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni + 1 < 4) fb[(ni + 1) & 1] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + (ni + 1) * 16][0], l16, 0);
                wacc[ni] = wmma_f16_f32_fast(fa, fb[ni & 1], wacc[ni]);
            }
        }
        exl3_sched_barrier();

        uint32_t bp0 = 0u, bp1 = 0u, bp2 = 0u, bp3 = 0u;
        if constexpr (BIAS_FREE && K_BITS == 4) {
            bp0 = __shfl_sync(0xFFFFFFFFu, bw0, (lane_id + 31) & 31);
            bp1 = __shfl_sync(0xFFFFFFFFu, bw1, (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 8) {
            bp0 = __shfl_sync(0xFFFFFFFFu, c01, (lane_id + 31) & 31);
            bp1 = __shfl_sync(0xFFFFFFFFu, c11, (lane_id + 31) & 31);
            exl3_sched_barrier();
        } else if constexpr (BIAS_FREE && K_BITS == 2) {
            const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 1);
            const uint32_t i_hi = (i_lo + 15u) & 15u;
            bp0 = __shfl_sync(0xFFFFFFFFu, bw0, i_lo);
            bp1 = __shfl_sync(0xFFFFFFFFu, bw0, i_hi);
            bp2 = __shfl_sync(0xFFFFFFFFu, bw1, i_lo);
            bp3 = __shfl_sync(0xFFFFFFFFu, bw1, i_hi);
            exl3_sched_barrier();
        }

        *reinterpret_cast<uint4*>(&smem.gemm.A[nxt][r0_a][a_swz]) = a_reg;
        if constexpr (BIAS_FREE) a_sum = exl3_sum_u4_f16(a_reg, a_sum);
        if constexpr (BIAS_FREE && (K_BITS == 2 || K_BITS == 4 || K_BITS == 8)) {
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 4) exl3_bf_decode_4bit_with_u0(bw0, bp0, bf_pl, a0, a1, a2, a3);
            else if constexpr (K_BITS == 8) exl3_bf_decode_8bit_with_u0(c00, c01, bp0, bf_pl, a0, a1, a2, a3);
            else exl3_bf_decode_2bit_with_u(bp0, bp1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col1]) = a3;
            if constexpr (K_BITS == 4) exl3_bf_decode_4bit_with_u0(bw1, bp1, bf_pl, a0, a1, a2, a3);
            else if constexpr (K_BITS == 8) exl3_bf_decode_8bit_with_u0(c10, c11, bp1, bf_pl, a0, a1, a2, a3);
            else exl3_bf_decode_2bit_with_u(bp2, bp3, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[nxt][bn1][b_col3]) = a3;
        } else {
            dequant_store_b(nxt, tp_n, bw0, bw1, c00, c01, c02, c10, c11, c12);
        }
        exl3_sched_barrier();

        {
            const wmma_hv_t fa = ld_wmma_hv_swz(&smem.gemm.A[cur][ar0][0], l16, 1);
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0][0], l16, 1);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni + 1 < 4) fb[(ni + 1) & 1] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + (ni + 1) * 16][0], l16, 1);
                wacc[ni] = wmma_f16_f32_fast(fa, fb[ni & 1], wacc[ni]);
            }
        }
        cta_lds_barrier();
    }

    // Peeled final BK=32 tile
    {
        const int cur = buf;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const wmma_hv_t fa = ld_wmma_hv_swz(&smem.gemm.A[cur][ar0][0], l16, ks);
            wmma_hv_t fb[2];
            fb[0] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0][0], l16, ks);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni + 1 < 4) fb[(ni + 1) & 1] = ld_wmma_hv_swz(&smem.gemm.B[cur][br0 + (ni + 1) * 16][0], l16, ks);
                wacc[ni] = wmma_f16_f32_fast(fa, fb[ni & 1], wacc[ni]);
            }
        }
        cta_lds_barrier();
    }

    if constexpr (BIAS_FREE) {
        a_sum += __shfl_xor_sync(0xFFFFFFFFu, a_sum, 1);
        a_sum += __shfl_xor_sync(0xFFFFFFFFu, a_sum, 2);
        if (tid_in_g == 0) smem.ep_s.x_sum[r0_a] = a_sum;
        cta_lds_barrier();
    }

    if constexpr (FP16_PARTIALS) {
        half* p16_dst = static_cast<half*>(partials) + static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c = warp_n * 64 + ni * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = warp_m * 16 + wmma_acc_row(i, hi);
                float val = wacc[ni][i];
                if constexpr (BIAS_FREE) {
                    val = fmaf(smem.ep_s.x_sum[r], EXL3_MUL1_KBIAS_F32, val * EXL3_MUL1_KINV_F32);
                }
                smem.ep_s.ep[r][c] = __float2half_rn(val);
            }
        }
        cta_lds_barrier();
        const int ep_r_lane = (warp_id << 1) + (lane_id >> 4); // 0..15
        const int ep_c8     = (lane_id & 15) << 3;             // 0, 8, ..., 120
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int ep_r = rr * 16 + ep_r_lane;
            const int g_r  = bm + ep_r;
            if (g_r < M) {
                *reinterpret_cast<uint4*>(p16_dst + static_cast<size_t>(g_r) * N + bn + ep_c8) =
                    *reinterpret_cast<const uint4*>(&smem.ep_s.ep[ep_r][ep_c8]);
            }
        }
    } else {
        float* p_dst = static_cast<float*>(partials) + static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c = bn + warp_n * 64 + ni * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r_loc = warp_m * 16 + wmma_acc_row(i, hi);
                const int r = bm + r_loc;
                if (r < M) {
                    float val = wacc[ni][i];
                    if constexpr (BIAS_FREE) {
                        val = fmaf(smem.ep_s.x_sum[r_loc], EXL3_MUL1_KBIAS_F32, val * EXL3_MUL1_KINV_F32);
                    }
                    p_dst[static_cast<size_t>(r) * N + c] = val;
                }
            }
        }
    }
}

template <bool OUT_FP32, bool FP16_PARTIALS = false, bool FUSE_RELU2_WHT = false>
__global__ __launch_bounds__(256)
void exl3_splitk_reduce_wht128_svh_kernel(
    const void* __restrict__ partials, // [split_k, M, N] FP16 or FP32
    const half* __restrict__ svh,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int M, int N, int split_k, int y_row_stride = 0,
    const half* __restrict__ w2_suh = nullptr,
    float clamp_scale = 0.0f
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 8 + warp;
    if (row >= M) return;
    const int n0   = (blockIdx.x << 7) + (lane << 2);
    const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t base  = static_cast<size_t>(row) * static_cast<size_t>(N) + n0;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if constexpr (FP16_PARTIALS) {
        const half* p16 = static_cast<const half*>(partials) + base;
        for (int sk = 0; sk < split_k; ++sk) {
            const uint2 u = *reinterpret_cast<const uint2*>(p16 + static_cast<size_t>(sk) * plane);
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
            v0 += f0.x; v1 += f0.y; v2 += f1.x; v3 += f1.y;
        }
    } else {
        const float* p32 = static_cast<const float*>(partials) + base;
        for (int sk = 0; sk < split_k; ++sk) {
            const float4 f = *reinterpret_cast<const float4*>(p32 + static_cast<size_t>(sk) * plane);
            v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
        }
    }
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + n0));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v0 *= __low2float(s0);
    v1 *= __high2float(s0);
    v2 *= __low2float(s1);
    v3 *= __high2float(s1);
    if constexpr (FUSE_RELU2_WHT) {
        const uint2 uv = __ldg(reinterpret_cast<const uint2*>(w2_suh + n0));
        const half2 uh0 = *reinterpret_cast<const half2*>(&uv.x);
        const half2 uh1 = *reinterpret_cast<const half2*>(&uv.y);
        const float tanh_exp_scale = exl3_tanh_exp_scale(clamp_scale);
        v0 = exl3_clamped_relu2_f32(v0, clamp_scale, tanh_exp_scale) * __low2float(uh0);
        v1 = exl3_clamped_relu2_f32(v1, clamp_scale, tanh_exp_scale) * __high2float(uh0);
        v2 = exl3_clamped_relu2_f32(v2, clamp_scale, tanh_exp_scale) * __low2float(uh1);
        v3 = exl3_clamped_relu2_f32(v3, clamp_scale, tanh_exp_scale) * __high2float(uh1);
        wht128_warp_f32(v0, v1, v2, v3, lane);
    }

    const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N);
    const size_t dst_off = static_cast<size_t>(row) * y_stride + n0;
    if constexpr (OUT_FP32) {
        *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
    } else {
        uint2 out_h;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        out_h.x = *reinterpret_cast<const uint32_t*>(&h0);
        out_h.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(y_f16 + dst_off) = out_h;
    }
}
#endif

// 1b. Dequant-Once EXL3 -> row-major [N, K] FP16 buffer.
//     APPLY_WHT_SVH=true,  APPLY_SVH=true : folds WHT-128_out + svh into FP16 w_eff (modes 1/2).
//     APPLY_WHT_SVH=true,  APPLY_SVH=false: mode=1-H128 — folds ONLY orthogonal H_128 into FP16 w_eff;
//                                           svh is applied post-GEMM (zero WHT epilogue, zero FP16 svh overflow!).
//     APPLY_WHT_SVH=false, APPLY_SVH=false: exact raw FP16 trellis weights (mode 3; FP32 WHT-128_out + svh post-GEMM).
//
// Bank-conflict-free packed half2 LDS swizzle for s_B_H2[32][128] (16 KiB exact):
//   - Logical element s_B_H2[k2][r] stores half2{W[r, 2*k2], W[r, 2*k2+1]} as uint32_t.
//   - Swizzled row index swaps r bits 2 and 4 (mapping group_id[2] to bank[4] while keeping
//     bits [1:0] untouched for 16B-aligned uint4 WHT reads/writes) and XORs bits [4:2] with
//     (k2 & 3) ^ (k2 >> 2).
//   - Verified bijective over 32x128 with exact 1-way (0 bank conflicts) across ALL 3 phases:
//       P1 dequant uint32 stores : 1-way (was 1-way)
//       P2/3 WHT-128 uint4 r/w   : 1-way, 16B-aligned (was 16-way scalar u16!)
//       P4 coalesced store loads : 1-way (was 4-way)
//   - LDS footprint: 32 * 128 * 4 = 16,384 B (down from 18,432 B -> 4 CTAs/CU on gfx1100!).
__device__ __forceinline__ int exl3_dq_wht_swz(int k2, int r) {
    const int r_p = r ^ (((r ^ (r >> 2)) & 4) * 5); // swap bit 2 (4) and bit 4 (16)
    return r_p ^ (((k2 & 3) ^ (k2 >> 2)) << 2);
}

static inline bool exl3_dequant_bias_free_enabled() {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    static const bool en = []() {
        if (const char* s = hf::env::get("NEFON_EXL3_DEQUANT_BIAS_FREE"); s && s[0]) {
            return !(s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F');
        }
        return exl3_bias_free_enabled();
    }();
    return en;
#else
    return false;
#endif
}

// W16-1: H_16-WMMA + H_8-FP32 WHT-128 for bias-free EXL3 dequant (replaces ~600 VALU/ds_bpermute
// butterfly ops with 4 v_wmma_f32_16x16x16_f16 + in-thread H_8, rel_l2 < 1e-7 vs FP64 exact!).
// Keeps USE_BF=false at 16 KiB LDS and USE_BF=true at 32 KiB exact (4 CTAs/WGP on gfx1100!).
template <bool USE_BF>
struct alignas(16) Exl3DeqWhtSmem;

template <>
struct alignas(16) Exl3DeqWhtSmem<false> {
    uint32_t s_B_H2[32][128]; // 16 KiB exact
};

template <>
struct alignas(16) Exl3DeqWhtSmem<true> {
    union {
        half  s_W_T[64][128]; // 16 KiB (swizzled transposed [K, N] bias-free 0x6400+s)
        float s_Y1[128][64];  // 32 KiB (exact FP32 H_16 @ W intermediate for H_8)
    };
};

template <int K_BITS, bool APPLY_WHT_SVH, bool APPLY_SVH = APPLY_WHT_SVH, bool BIAS_FREE = true>
__global__ __launch_bounds__(256)
void exl3_dequant_wht_svh_f16_kernel(
    const uint16_t* __restrict__ trellis, // [K/16, total_N/16, 16 * K_BITS]
    const half* __restrict__ svh,         // [total_N]
    half* __restrict__ w_eff,             // [N, K] row-major FP16 (chunk starting at n_offset)
    int K, int N,
    int n_offset = 0, int total_N = 0
) {
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int BK2 = BK >> 1; // 32 half2 pairs along K
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    constexpr bool USE_BF = APPLY_WHT_SVH && BIAS_FREE;
#else
    constexpr bool USE_BF = false;
#endif

    const int bn_loc = blockIdx.x * BN;
    const int bk = blockIdx.y * BK;
    if (bn_loc >= N || bk >= K) return;
    const int bn = n_offset + bn_loc;
    const int full_N = (total_N > 0) ? total_N : N;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    __shared__ Exl3DeqWhtSmem<USE_BF> smem;

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int n_tiles_total = full_N >> 4;
    const int nt_base = bn >> 4;
    const Dq5LaneMeta m5(lane_id);
    const Dq6LaneMeta m6(lane_id);

    const int n_loc0 = group_id;
    const int n_loc1 = group_id + 8;
    const int nt_loc = warp_id;
    const int bn0 = nt_loc * 16 + n_loc0;
    const int bn1 = nt_loc * 16 + n_loc1;
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp = trellis_u32 + static_cast<size_t>(bk >> 4) * kt_stride_u32
                                     + static_cast<size_t>(nt_base + nt_loc) * TILE_U32;

    if constexpr (USE_BF) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        (void)m5; (void)m6; (void)bn0; (void)bn1;
        const BiasFreeLanePlan<K_BITS> bf_pl = make_biasfree_lane_plan<K_BITS>(lane_id);
        uint32_t d0[4] = {0u, 0u, 0u, 0u};
        uint32_t d1[4] = {0u, 0u, 0u, 0u};
        uint32_t d2[4] = {0u, 0u, 0u, 0u};
        uint32_t d3[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
            const uint32_t* tpk = tp + static_cast<size_t>(kt_loc) * kt_stride_u32;
            exl3_bf_prefetch_1tile<K_BITS>(tpk, lane_id, bf_pl, d0[kt_loc], d1[kt_loc], d2[kt_loc], d3[kt_loc]);
        }
        #pragma unroll
        for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            exl3_bf_decode_1tile<K_BITS>(d0[kt_loc], d1[kt_loc], d2[kt_loc], d3[kt_loc], lane_id, bf_pl, a0, a1, a2, a3);
            const int k0 = kt_loc * 16 + tid_in_g * 2;
            const int k1 = k0 + 8;
            const int c0 = (nt_loc << 4) ^ (((k0 >> 1) & 7) << 4);
            const int c1 = (nt_loc << 4) ^ (((k1 >> 1) & 7) << 4);
            const half2 h0 = *reinterpret_cast<const half2*>(&a0);
            const half2 h1 = *reinterpret_cast<const half2*>(&a1);
            const half2 h2 = *reinterpret_cast<const half2*>(&a2);
            const half2 h3 = *reinterpret_cast<const half2*>(&a3);
            smem.s_W_T[k0 + 0][c0 + n_loc0] = __low2half(h0);
            smem.s_W_T[k0 + 1][c0 + n_loc0] = __high2half(h0);
            smem.s_W_T[k0 + 0][c0 + n_loc1] = __low2half(h1);
            smem.s_W_T[k0 + 1][c0 + n_loc1] = __high2half(h1);
            smem.s_W_T[k1 + 0][c1 + n_loc0] = __low2half(h2);
            smem.s_W_T[k1 + 1][c1 + n_loc0] = __high2half(h2);
            smem.s_W_T[k1 + 0][c1 + n_loc1] = __low2half(h3);
            smem.s_W_T[k1 + 1][c1 + n_loc1] = __high2half(h3);
        }
        cta_lds_barrier();

        // Phase 2: H_16 @ W[b, k_blk] via 4 Wave32 16x16x16 WMMA ops per warp (exact FP32 accum!).
        const int l16 = lane_id & 15;
        const int hi  = lane_id >> 4;
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
        uint32_t ha[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t e0 = (__popc(l16 & (hi * 8 + 2 * j)) & 1) ? 0xBC00u : 0x3C00u;
            const uint16_t e1 = (__popc(l16 & (hi * 8 + 2 * j + 1)) & 1) ? 0xBC00u : 0x3C00u;
            ha[j] = static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
        }
        const wmma_hv_t fa = __builtin_bit_cast(wmma_hv_t, make_uint4(ha[0], ha[1], ha[2], ha[3]));
#else
        wmma_u32x8_t ha;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t e0 = (__popc(l16 & (2 * j)) & 1) ? 0xBC00u : 0x3C00u;
            const uint16_t e1 = (__popc(l16 & (2 * j + 1)) & 1) ? 0xBC00u : 0x3C00u;
            ha[j] = static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
        }
        const wmma_hv_t fa = __builtin_bit_cast(wmma_hv_t, ha);
#endif
        wmma_fv8_t wacc[4];
        #pragma unroll
        for (int kb16 = 0; kb16 < 4; ++kb16) {
            const int k_row = kb16 * 16 + l16;
            const int c_swz = (warp_id << 4) ^ (((k_row >> 1) & 7) << 4);
            const wmma_hv_t fb = ld_wmma_hv(&smem.s_W_T[k_row][c_swz], hi);
            wacc[kb16] = wmma_f16_f32_fast(fa, fb, wmma_fv8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
        }
        cta_lds_barrier();

        #pragma unroll
        for (int kb16 = 0; kb16 < 4; ++kb16) {
            const int c = kb16 * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = warp_id * 16 + wmma_acc_row(i, hi);
                smem.s_Y1[r][c] = wacc[kb16][i];
            }
        }
        cta_lds_barrier();

        // Phase 3: Exact in-thread H_8 FP32 butterfly + col-0 bias + optional svh + coalesced uint2 store!
        const int r_sub = tid >> 4;        // 0..15
        const int c4    = (tid & 15) << 2; // 0, 4, ..., 60 (16 threads = 128 B cache line!)
        float4 y[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            y[b] = *reinterpret_cast<const float4*>(&smem.s_Y1[b * 16 + r_sub][c4]);
        }
        auto f4_add = [](float4 a, float4 b) -> float4 {
            return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        };
        auto f4_sub = [](float4 a, float4 b) -> float4 {
            return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
        };
        const float4 a0 = f4_add(y[0], y[1]), b0 = f4_sub(y[0], y[1]);
        const float4 a1 = f4_add(y[2], y[3]), b1 = f4_sub(y[2], y[3]);
        const float4 a2 = f4_add(y[4], y[5]), b2 = f4_sub(y[4], y[5]);
        const float4 a3 = f4_add(y[6], y[7]), b3 = f4_sub(y[6], y[7]);
        const float4 c0 = f4_add(a0, a1), c2 = f4_sub(a0, a1);
        const float4 c1 = f4_add(b0, b1), c3 = f4_sub(b0, b1);
        const float4 c4_v = f4_add(a2, a3), c6 = f4_sub(a2, a3);
        const float4 c5 = f4_add(b2, b3), c7 = f4_sub(b2, b3);
        y[0] = f4_add(c0, c4_v); y[4] = f4_sub(c0, c4_v);
        y[1] = f4_add(c1, c5);   y[5] = f4_sub(c1, c5);
        y[2] = f4_add(c2, c6);   y[6] = f4_sub(c2, c6);
        y[3] = f4_add(c3, c7);   y[7] = f4_sub(c3, c7);

        constexpr float kScale = EXL3_MUL1_KINV_F32 * WHT128_RSCALE;
        constexpr float kRow0Bias = EXL3_MUL1_WHT128_BIAS_SCALED * WHT128_RSCALE;
        const float bias0 = (r_sub == 0) ? kRow0Bias : 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            float v0, v1, v2, v3;
            if (b == 0) {
                v0 = fmaf(y[0].x, kScale, bias0);
                v1 = fmaf(y[0].y, kScale, bias0);
                v2 = fmaf(y[0].z, kScale, bias0);
                v3 = fmaf(y[0].w, kScale, bias0);
            } else {
                v0 = y[b].x * kScale;
                v1 = y[b].y * kScale;
                v2 = y[b].z * kScale;
                v3 = y[b].w * kScale;
            }
            const int r_loc = b * 16 + r_sub;
            if constexpr (APPLY_SVH) {
                const float svf = __half2float(__ldg(svh + bn + r_loc));
                v0 *= svf; v1 *= svf; v2 *= svf; v3 *= svf;
            }
            const half2 p0 = __floats2half2_rn(v0, v1);
            const half2 p1 = __floats2half2_rn(v2, v3);
            uint2 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&p0);
            ov.y = *reinterpret_cast<const uint32_t*>(&p1);
            *reinterpret_cast<uint2*>(w_eff + static_cast<size_t>(bn_loc + r_loc) * K + bk + c4) = ov;
        }
        return;
#endif
    } else {
        auto& s_B_H2 = smem.s_B_H2;
        if constexpr (K_BITS == 4) {
            uint32_t bws[4] = {
                __ldg(tp + 0 * kt_stride_u32 + lane_id),
                __ldg(tp + 1 * kt_stride_u32 + lane_id),
                __ldg(tp + 2 * kt_stride_u32 + lane_id),
                __ldg(tp + 3 * kt_stride_u32 + lane_id)
            };
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(bws[kt_loc], lane_id, a0, a1, a2, a3);
                const int k2_0 = kt_loc * 8 + tid_in_g;
                const int k2_1 = k2_0 + 4;
                s_B_H2[k2_0][exl3_dq_wht_swz(k2_0, bn0)] = a0;
                s_B_H2[k2_0][exl3_dq_wht_swz(k2_0, bn1)] = a1;
                s_B_H2[k2_1][exl3_dq_wht_swz(k2_1, bn0)] = a2;
                s_B_H2[k2_1][exl3_dq_wht_swz(k2_1, bn1)] = a3;
            }
        } else if constexpr (K_BITS == 5) {
            uint32_t lo0[4], hi0[4], lo1[4], hi1[4];
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                const uint32_t* tpk = tp + static_cast<size_t>(kt_loc) * kt_stride_u32;
                lo0[kt_loc] = __ldg(tpk + m5.idx0[0]);
                hi0[kt_loc] = __ldg(tpk + m5.idx2[0]);
                lo1[kt_loc] = __ldg(tpk + m5.idx0[1]);
                hi1[kt_loc] = __ldg(tpk + m5.idx2[1]);
            }
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_5bit_from_regs(lo0[kt_loc], hi0[kt_loc], lo1[kt_loc], hi1[kt_loc], m5, a0, a1, a2, a3);
                const int k2_0 = kt_loc * 8 + tid_in_g;
                const int k2_1 = k2_0 + 4;
                s_B_H2[k2_0][exl3_dq_wht_swz(k2_0, bn0)] = a0;
                s_B_H2[k2_0][exl3_dq_wht_swz(k2_0, bn1)] = a1;
                s_B_H2[k2_1][exl3_dq_wht_swz(k2_1, bn0)] = a2;
                s_B_H2[k2_1][exl3_dq_wht_swz(k2_1, bn1)] = a3;
            }
        } else if constexpr (K_BITS == 6) {
            uint32_t c0[4], c1[4], c2[4];
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                const uint32_t* tpk = tp + static_cast<size_t>(kt_loc) * kt_stride_u32;
                c0[kt_loc] = __ldg(tpk + m6.idx0);
                c1[kt_loc] = __ldg(tpk + m6.idx1);
                c2[kt_loc] = __ldg(tpk + m6.idx2);
            }
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_6bit_from_regs(c0[kt_loc], c1[kt_loc], c2[kt_loc], m6, a0, a1, a2, a3);
                const int k2_0 = kt_loc * 8 + tid_in_g;
                const int k2_1 = k2_0 + 4;
                s_B_H2[k2_0][exl3_dq_wht_swz(k2_0, bn0)] = a0;
                s_B_H2[k2_0][exl3_dq_wht_swz(k2_0, bn1)] = a1;
                s_B_H2[k2_1][exl3_dq_wht_swz(k2_1, bn0)] = a2;
                s_B_H2[k2_1][exl3_dq_wht_swz(k2_1, bn1)] = a3;
            }
        } else if constexpr (K_BITS == 8) {
            uint2 v8[4];
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                const uint32_t* tpk = tp + static_cast<size_t>(kt_loc) * kt_stride_u32;
                v8[kt_loc] = __ldg(reinterpret_cast<const uint2*>(tpk) + lane_id);
            }
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                const uint32_t u1 = v8[kt_loc].x;
                const uint32_t u2 = v8[kt_loc].y;
                const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, u2, (lane_id + 31) & 31);
                const uint32_t w0 = __funnelshift_r(u1, u0, 24u) & 0xFFFFu;
                const uint32_t w1 = u1 >> 16;
                const uint32_t w2 = (u1 >> 8) & 0xFFFFu;
                const uint32_t w3 = u1 & 0xFFFFu;
                const uint32_t w4 = __funnelshift_r(u2, u1, 24u) & 0xFFFFu;
                const uint32_t w5 = u2 >> 16;
                const uint32_t w6 = (u2 >> 8) & 0xFFFFu;
                const uint32_t w7 = u2 & 0xFFFFu;
                const half2 f00 = decode_mul1_2_u16(w0, w1);
                const half2 f01 = decode_mul1_2_u16(w2, w3);
                const half2 f10 = decode_mul1_2_u16(w4, w5);
                const half2 f11 = decode_mul1_2_u16(w6, w7);
                const int k2_0 = kt_loc * 8 + tid_in_g;
                const int k2_1 = k2_0 + 4;
                s_B_H2[k2_0][exl3_dq_wht_swz(k2_0, bn0)] = *reinterpret_cast<const uint32_t*>(&f00);
                s_B_H2[k2_0][exl3_dq_wht_swz(k2_0, bn1)] = *reinterpret_cast<const uint32_t*>(&f10);
                s_B_H2[k2_1][exl3_dq_wht_swz(k2_1, bn0)] = *reinterpret_cast<const uint32_t*>(&f01);
                s_B_H2[k2_1][exl3_dq_wht_swz(k2_1, bn1)] = *reinterpret_cast<const uint32_t*>(&f11);
            }
        } else {
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<K_BITS>(tp + static_cast<size_t>(kt_loc) * kt_stride_u32, lane_id, m5, m6, a0, a1, a2, a3);
                const int k2_0 = kt_loc * 8 + tid_in_g;
                const int k2_1 = k2_0 + 4;
                s_B_H2[k2_0][exl3_dq_wht_swz(k2_0, bn0)] = a0;
                s_B_H2[k2_0][exl3_dq_wht_swz(k2_0, bn1)] = a1;
                s_B_H2[k2_1][exl3_dq_wht_swz(k2_1, bn0)] = a2;
                s_B_H2[k2_1][exl3_dq_wht_swz(k2_1, bn1)] = a3;
            }
        }
        if constexpr (APPLY_WHT_SVH) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
            cta_lds_barrier();
#else
            __syncthreads();
#endif
            const int row4 = lane_id << 2;
            float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
            if constexpr (APPLY_SVH) {
                const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + row4));
                const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                sv0 = __low2float(s0); sv1 = __high2float(s0);
                sv2 = __low2float(s1); sv3 = __high2float(s1);
            }
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k2 = warp_id * 4 + kk;
                const int s_row = exl3_dq_wht_swz(k2, row4);
                const uint4 v = *reinterpret_cast<const uint4*>(&s_B_H2[k2][s_row]);
                const half2 h0 = *reinterpret_cast<const half2*>(&v.x);
                const half2 h1 = *reinterpret_cast<const half2*>(&v.y);
                const half2 h2 = *reinterpret_cast<const half2*>(&v.z);
                const half2 h3 = *reinterpret_cast<const half2*>(&v.w);
                float e0 = __low2float(h0),  e1 = __low2float(h1),  e2 = __low2float(h2),  e3 = __low2float(h3);
                float o0 = __high2float(h0), o1 = __high2float(h1), o2 = __high2float(h2), o3 = __high2float(h3);
                wht128_warp_f32(e0, e1, e2, e3, lane_id);
                wht128_warp_f32(o0, o1, o2, o3, lane_id);
                if constexpr (APPLY_SVH) {
                    e0 *= sv0; e1 *= sv1; e2 *= sv2; e3 *= sv3;
                    o0 *= sv0; o1 *= sv1; o2 *= sv2; o3 *= sv3;
                }
                const half2 p0 = __floats2half2_rn(e0, o0);
                const half2 p1 = __floats2half2_rn(e1, o1);
                const half2 p2 = __floats2half2_rn(e2, o2);
                const half2 p3 = __floats2half2_rn(e3, o3);
                uint4 out_v;
                out_v.x = *reinterpret_cast<const uint32_t*>(&p0);
                out_v.y = *reinterpret_cast<const uint32_t*>(&p1);
                out_v.z = *reinterpret_cast<const uint32_t*>(&p2);
                out_v.w = *reinterpret_cast<const uint32_t*>(&p3);
                *reinterpret_cast<uint4*>(&s_B_H2[k2][s_row]) = out_v;
            }
        }
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        cta_lds_barrier();
#else
        __syncthreads();
#endif

        // Coalesced uint4 store to w_eff[bn_loc..bn_loc+127, bk..bk+63] with 1-way LDS gather.
        const int k2_w = (tid & 7) << 2;
        const int c_w = k2_w << 1;
        const int r_base = tid >> 3;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = r_base + rr * 32;
            uint4 out;
            out.x = s_B_H2[k2_w + 0][exl3_dq_wht_swz(k2_w + 0, r)];
            out.y = s_B_H2[k2_w + 1][exl3_dq_wht_swz(k2_w + 1, r)];
            out.z = s_B_H2[k2_w + 2][exl3_dq_wht_swz(k2_w + 2, r)];
            out.w = s_B_H2[k2_w + 3][exl3_dq_wht_swz(k2_w + 3, r)];
            *reinterpret_cast<uint4*>(w_eff + static_cast<size_t>(bn_loc + r) * K + bk + c_w) = out;
        }
    }
}

template <typename F>
inline void exl3_dispatch_bits(int bits, F&& fn) {
    switch (bits) {
        case 1: fn.template operator()<1>(); break;
        case 2: fn.template operator()<2>(); break;
        case 3: fn.template operator()<3>(); break;
        case 4: fn.template operator()<4>(); break;
        case 5: fn.template operator()<5>(); break;
        case 6: fn.template operator()<6>(); break;
        case 8: fn.template operator()<8>(); break;
        case 15: fn.template operator()<15>(); break;
        case 25: fn.template operator()<25>(); break;
        case 35: fn.template operator()<35>(); break;
        default:
            throw std::runtime_error("exl3_dispatch_bits: unsupported EXL3 bit-width code " + std::to_string(bits));
    }
}

void launch_exl3_dequant_wht_svh_chunk_f16(
    const Exl3Linear& w,
    int n_offset,
    int chunk_n,
    half* d_w_eff,
    cudaStream_t stream
) {
    if (chunk_n <= 0) return;
    if (w.trellis == nullptr || w.svh == nullptr || d_w_eff == nullptr) {
        throw std::runtime_error("launch_exl3_dequant_wht_svh_chunk_f16: null pointer");
    }
    if ((w.in_features & 127) != 0 || (w.out_features & 127) != 0 ||
        (n_offset & 127) != 0 || (chunk_n & 127) != 0 ||
        n_offset < 0 || n_offset + chunk_n > w.out_features) {
        throw std::runtime_error("launch_exl3_dequant_wht_svh_chunk_f16: invalid chunk dimensions");
    }
    dim3 dq_grid(chunk_n >> 7, w.in_features >> 6);
    const bool bf_en = exl3_dequant_bias_free_enabled();
    auto launch_chunk = [&]<int B>() {
        if (bf_en) exl3_dequant_wht_svh_f16_kernel<B, true, true, true><<<dq_grid, 256, 0, stream>>>(
            w.trellis, w.svh, d_w_eff, w.in_features, chunk_n, n_offset, w.out_features);
        else       exl3_dequant_wht_svh_f16_kernel<B, true, true, false><<<dq_grid, 256, 0, stream>>>(
            w.trellis, w.svh, d_w_eff, w.in_features, chunk_n, n_offset, w.out_features);
    };
    if (!exl3_is_valid_k_code(w.bits)) {
        throw std::runtime_error("launch_exl3_dequant_wht_svh_chunk_f16: unsupported EXL3 bit-width");
    }
    exl3_dispatch_bits(w.bits, launch_chunk);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Bit-exact FP32 WHT-128 + svh epilogue over cuBLAS FP32 output Y_rot[M, N].
// 1 warp handles one 128-element N-block for 1 row (4 floats/lane, coalesced float4!).
// Grid: (N / 128, (M + 7) / 8), Block: 256 (8 warps = 8 rows per CTA).
template <bool OUT_FP32>
__global__ __launch_bounds__(256)
void exl3_wht128_svh_f32_epilogue_kernel(
    const float* __restrict__ y_rot_f32,
    const half* __restrict__ svh,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int M,
    int N,
    int y_row_stride = 0,
    int n_offset = 0
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 8 + warp;
    if (row >= M) return;
    const int n0   = (blockIdx.x << 7) + (lane << 2);
    const int n_glob = n_offset + n0;

    const float4 v = *reinterpret_cast<const float4*>(y_rot_f32 + static_cast<size_t>(row) * N + n0);
    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + n_glob));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v0 *= __low2float(s0);
    v1 *= __high2float(s0);
    v2 *= __low2float(s1);
    v3 *= __high2float(s1);

    const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N);
    const size_t dst_off = static_cast<size_t>(row) * y_stride + n_glob;
    if constexpr (OUT_FP32) {
        *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
    } else {
        uint2 out_h;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        out_h.x = *reinterpret_cast<const uint32_t*>(&h0);
        out_h.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(y_f16 + dst_off) = out_h;
    }
}

// Lightweight post-GEMM svh scaling for HF_EXL3_CUBLAS=4 (mode=1-H128).
// Eliminates the FP32 WHT-128 butterfly epilogue completely while preventing FP16 svh outlier overflow.
__global__ __launch_bounds__(256)
void exl3_svh_scale_f32_inplace_kernel(
    float* __restrict__ y_f32,
    const half* __restrict__ svh,
    int M,
    int N,
    int n_offset,
    int y_row_stride
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 8 + warp;
    if (row >= M) return;
    const int n_loc = (blockIdx.x << 7) + (lane << 2);
    if (n_loc >= N) return;
    const int n_glob = n_offset + n_loc;
    const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N);
    const size_t off = static_cast<size_t>(row) * y_stride + static_cast<size_t>(n_glob);
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + n_glob));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    if (((y_stride & 3ULL) == 0ULL) && ((n_glob & 3) == 0)) {
        float4 v = *reinterpret_cast<const float4*>(y_f32 + off);
        v.x *= __low2float(s0);
        v.y *= __high2float(s0);
        v.z *= __low2float(s1);
        v.w *= __high2float(s1);
        *reinterpret_cast<float4*>(y_f32 + off) = v;
    } else {
        y_f32[off + 0] *= __low2float(s0);
        y_f32[off + 1] *= __high2float(s0);
        y_f32[off + 2] *= __low2float(s1);
        y_f32[off + 3] *= __high2float(s1);
    }
}

__global__ __launch_bounds__(256)
void exl3_svh_f32_to_f16_kernel(
    const float* __restrict__ y_tmp_f32,
    const half* __restrict__ svh,
    half* __restrict__ y_f16,
    int M,
    int N,
    int n_offset,
    int y_row_stride
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 8 + warp;
    if (row >= M) return;
    const int n_loc = (blockIdx.x << 7) + (lane << 2);
    if (n_loc >= N) return;
    const int n_glob = n_offset + n_loc;
    const float4 v = *reinterpret_cast<const float4*>(
        y_tmp_f32 + static_cast<size_t>(row) * static_cast<size_t>(N) + n_loc);
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + n_glob));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    uint2 out_h;
    const half2 h0 = __floats2half2_rn(v.x * __low2float(s0), v.y * __high2float(s0));
    const half2 h1 = __floats2half2_rn(v.z * __low2float(s1), v.w * __high2float(s1));
    out_h.x = *reinterpret_cast<const uint32_t*>(&h0);
    out_h.y = *reinterpret_cast<const uint32_t*>(&h1);
    const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N);
    *reinterpret_cast<uint2*>(y_f16 + static_cast<size_t>(row) * y_stride + n_glob) = out_h;
}

// W15-6: Opus 5.6 Top-12 #2 W2 FP16 overflow safety helpers for HF_EXL3_CUBLAS=5.
//   - Power-of-2 pre-shift (2^-shift) before HH_HH GEMM prevents FP16 intermediate overflow
//     (e.g. MoE W2 clamped_relu2 <= 256 -> worst-case 3.62M -> 56.6K <= 65504 with shift=6).
//   - Exact power-of-2 post-shift (2^+shift) folds into the existing FP32 svh epilogue (0 extra launches).
//   - Optional finite FP16 clamp prevents +/-Inf -> NaN propagation across downstream WHT-128.
__device__ __forceinline__ uint32_t exl3_f32x2_to_f16x2_safe(float v0, float v1) {
    v0 = fminf(fmaxf(v0, -65504.0f), 65504.0f);
    v1 = fminf(fmaxf(v1, -65504.0f), 65504.0f);
    const half2 h = __floats2half2_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ __launch_bounds__(256)
void exl3_pow2_scale_f16_kernel(
    const half* __restrict__ src,
    half* __restrict__ dst,
    size_t n,
    float scale
) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const uint2 h = *reinterpret_cast<const uint2*>(src + i);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h.y));
        uint2 out_h;
        out_h.x = exl3_f32x2_to_f16x2_safe(f0.x * scale, f0.y * scale);
        out_h.y = exl3_f32x2_to_f16x2_safe(f1.x * scale, f1.y * scale);
        *reinterpret_cast<uint2*>(dst + i) = out_h;
    } else {
        for (size_t j = i; j < n && j < i + 4; ++j) {
            const float v = fminf(fmaxf(__half2float(src[j]) * scale, -65504.0f), 65504.0f);
            dst[j] = __float2half_rn(v);
        }
    }
}

__global__ __launch_bounds__(256)
void exl3_svh_f16_to_f32_2d_kernel(
    const half* __restrict__ src,
    const half* __restrict__ svh,
    float* __restrict__ dst,
    int M,
    int N,
    int n_offset,
    int dst_row_stride,
    float post_scale = 1.0f
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 8 + warp;
    if (row >= M) return;
    const int n_loc = (blockIdx.x << 7) + (lane << 2);
    if (n_loc >= N) return;
    const int n_glob = n_offset + n_loc;
    const uint2 h = *reinterpret_cast<const uint2*>(src + static_cast<size_t>(row) * N + n_loc);
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + n_glob));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h.y));
    const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
    const size_t y_stride = (dst_row_stride > 0) ? static_cast<size_t>(dst_row_stride) : static_cast<size_t>(N);
    *reinterpret_cast<float4*>(dst + static_cast<size_t>(row) * y_stride + n_glob) =
        make_float4(f0.x * (s0.x * post_scale), f0.y * (s0.y * post_scale),
                    f1.x * (s1.x * post_scale), f1.y * (s1.y * post_scale));
}

template <bool CLAMP_F16 = false>
__global__ __launch_bounds__(256)
void exl3_svh_scale_f16_inplace_kernel(
    half* __restrict__ y_f16,
    const half* __restrict__ svh,
    int M,
    int N,
    int n_offset,
    int y_row_stride,
    float post_scale = 1.0f
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 8 + warp;
    if (row >= M) return;
    const int n_loc = (blockIdx.x << 7) + (lane << 2);
    if (n_loc >= N) return;
    const int n_glob = n_offset + n_loc;
    const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N);
    uint2* p = reinterpret_cast<uint2*>(y_f16 + static_cast<size_t>(row) * y_stride + n_glob);
    const uint2 h = *p;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + n_glob));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h.y));
    const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
    const float v0 = f0.x * (s0.x * post_scale);
    const float v1 = f0.y * (s0.y * post_scale);
    const float v2 = f1.x * (s1.x * post_scale);
    const float v3 = f1.y * (s1.y * post_scale);
    uint2 out_h;
    if constexpr (CLAMP_F16) {
        out_h.x = exl3_f32x2_to_f16x2_safe(v0, v1);
        out_h.y = exl3_f32x2_to_f16x2_safe(v2, v3);
    } else {
        const half2 h0 = __floats2half2_rn(v0, v1);
        const half2 h1 = __floats2half2_rn(v2, v3);
        out_h.x = *reinterpret_cast<const uint32_t*>(&h0);
        out_h.y = *reinterpret_cast<const uint32_t*>(&h1);
    }
    *p = out_h;
}

__global__ __launch_bounds__(256)
void exl3_f16_to_f32_2d_kernel(
    const half* __restrict__ src,
    float* __restrict__ dst,
    int M,
    int N,
    int n_offset,
    int dst_row_stride
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 8 + warp;
    if (row >= M) return;
    const int n_loc = (blockIdx.x << 7) + (lane << 2);
    if (n_loc >= N) return;
    const uint2 h = *reinterpret_cast<const uint2*>(src + static_cast<size_t>(row) * N + n_loc);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h.y));
    const size_t y_stride = (dst_row_stride > 0) ? static_cast<size_t>(dst_row_stride) : static_cast<size_t>(N);
    *reinterpret_cast<float4*>(dst + static_cast<size_t>(row) * y_stride + n_offset + n_loc) =
        make_float4(f0.x, f0.y, f1.x, f1.y);
}

__global__ __launch_bounds__(256)
void exl3_f16_to_f32_vec_kernel(const half* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const uint2 h = *reinterpret_cast<const uint2*>(src + i);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h.y));
        *reinterpret_cast<float4*>(dst + i) = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        for (size_t j = i; j < n && j < i + 4; ++j) dst[j] = __half2float(src[j]);
    }
}

// Explicit-budget rocBLAS/cuBLAS/hipBLASLt prefill path for prerotated inputs (shared by
// launch_exl3_linear_prefill, multi_4out routing, and FFN clamped-ReLU2).
// Modes:
//   1 = folded WHT-128 + svh, FP32-accum
//   2 = folded WHT-128 + svh, FP16-accum
//   3 = raw FP16 W_raw + FP32-accum + FP32 WHT-128 + svh epilogue
//   4 = mode=1-H128: folded orthogonal H_128 only + FP32-accum + lightweight svh scale
//   5 = hipBLASLt HH_HH + ScaleAlphaVec (SAV): folded H_128 + fused FP32 svh -> FP16
//       (single coalesced f16->f32 if out_fp32; falls back cleanly to mode 4 if unavailable)
//   6 = W17-2 Smart Hybrid Auto-Router: routes M >= 1024 && N >= 512 && (bpw >= 5 || K >= 9216)
//       single-chunk shapes with >= 4 MiB hipBLASLt workspace to Mode 5; routes 4b (K < 9216),
//       small-N, and non-single-chunk shapes to 1-pass Bias-Free BM=256 / multi_4out / Split-K.
static inline bool exl3_mode6_eligible(const Exl3Linear& w, int M) noexcept {
    return M >= 1024 && w.out_features >= 512 &&
           (exl3_bpw_from_code(w.bits) >= 5.0f || w.in_features >= 9216);
}

static bool launch_exl3_linear_prefill_cublas_budget_impl(
    const half* x_rot,
    void* scratch,
    size_t scratch_bytes,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int y_row_stride,
    int min_m,
    int effective_mode,
    bool require_single_chunk_ws = false
) {
    static const int cublas_max_n = []() {
        const char* s = std::getenv("HF_EXL3_CUBLAS_MAX_N");
        return s ? std::atoi(s) : 12288;
    }();
    const bool use_hipblaslt = (effective_mode == 5);
    if (effective_mode <= 0 || (!use_hipblaslt && g_exl3_prefill_cublas == nullptr) ||
        (use_hipblaslt && !hf::hipblaslt::available()) ||
        x_rot == nullptr || scratch == nullptr ||
        M < min_m || w.out_features <= 0 || w.in_features <= 0 || w.out_features > cublas_max_n ||
        (w.in_features & 127) != 0 || (w.out_features & 127) != 0 ||
        w.trellis == nullptr || w.svh == nullptr || !exl3_is_valid_k_code(w.bits)) {
        return false;
    }
    const bool out_fp32 = (y_f32 != nullptr && y_f16 == nullptr);
    const bool custom_stride = (y_row_stride > 0 && y_row_stride != w.out_features);
    const bool cublas_ok_stride = (!custom_stride) || (effective_mode == 3) || (effective_mode == 4) ||
                                  (effective_mode == 5) || (effective_mode == 1) ||
                                  (effective_mode == 2 && out_fp32);
    if (!cublas_ok_stride) return false;

    const int eff_y_stride = (y_row_stride > 0) ? y_row_stride : w.out_features;
    // W17-2: Raise mode-5 FP16 weight chunk cap from 56 MiB -> 76 MiB (fits RX 7900 XTX 96 MiB MALL!)
    // so Core-v6 dense_w1 (3072x12288 = 72 MiB) & dense_w2 (12288x3072 = 72 MiB) run in 1 single chunk
    // instead of splitting into 2 chunks (clamped [16, 80] via NEFON_EXL3_M5_MAX_W_MB).
    static const size_t kMaxM5WeightChunkBytes = []() -> size_t {
        const char* s = hf::env::get("NEFON_EXL3_M5_MAX_W_MB");
        const int mb = (s && s[0]) ? std::max(16, std::min(80, std::atoi(s))) : 76;
        return static_cast<size_t>(mb) << 20;
    }();
    const size_t kMaxMallWeightChunkBytes = (effective_mode == 5)
        ? kMaxM5WeightChunkBytes
        : (36ULL << 20); // <= 36 MiB FP16 weight slice for legacy modes 1..4
    const size_t row_w_bytes = static_cast<size_t>(w.in_features) * sizeof(half);
    const bool need_ytmp_f32 =
        ((effective_mode == 3) && (!out_fp32 || custom_stride)) ||
        ((effective_mode == 4) && !out_fp32);
    const bool need_ytmp_f16 = ((effective_mode == 2 || effective_mode == 5) && out_fp32);
    const size_t row_y_bytes = need_ytmp_f32
        ? (static_cast<size_t>(M) * sizeof(float))
        : (need_ytmp_f16 ? (static_cast<size_t>(M) * sizeof(half)) : 0ULL);

    const size_t svh_reserve = 0ULL;
    // W15-6: Optional Opus 5.6 Top-12 #2 W2 FP16 overflow safety power-of-2 pre/post shift.
    // Set NEFON_EXL3_M5_W2_SHIFT=6 (clamped [0, 10]) to scale x_rot by 2^-6 before HH_HH GEMM
    // and restore * 2^+6 in FP32 inside the existing svh epilogue (0 extra launches on output).
    static const int m5_w2_shift = []() {
        const char* s = hf::env::get("NEFON_EXL3_M5_W2_SHIFT");
        if (!s || !s[0]) return 0;
        const int v = std::atoi(s);
        return std::max(0, std::min(10, v));
    }();
    static const bool m5_clamp_f16 = []() {
        const char* s = hf::env::get("NEFON_EXL3_M5_CLAMP_F16");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    // W17-2: Restrict NEFON_EXL3_M5_W2_SHIFT strictly to wide-K W2 down-projections
    // (in_features >= 9216 && out_features <= 4096) so we never waste exl3_pow2_scale_f16_kernel
    // or 12-36 MiB scratch on gdp_wq/wk/wv, dsa_wq/wo, shexp_w1, or dense_w1.
    const bool is_w2_down = (w.in_features >= 9216 && w.out_features <= 4096);
    const int eff_m5_shift = (effective_mode == 5 && is_w2_down) ? m5_w2_shift : 0;
    const size_t x_shift_elems = (eff_m5_shift > 0)
        ? (static_cast<size_t>(M) * static_cast<size_t>(w.in_features))
        : 0ULL;
    const size_t x_shift_reserve = (eff_m5_shift > 0)
        ? align_up(x_shift_elems * sizeof(half), 256)
        : 0ULL;
    if (scratch_bytes <= 4096ULL + svh_reserve + x_shift_reserve) return false;
    const size_t avail = scratch_bytes - 4096ULL - svh_reserve - x_shift_reserve;
    const size_t max_n_mall = (kMaxMallWeightChunkBytes / row_w_bytes) & ~127ULL;
    const size_t max_n_mem  = (avail / (row_w_bytes + row_y_bytes)) & ~127ULL;
    // Also require y_rot_f32 when mode==3 chunked with out_fp32 (single-chunk can write y_f32 directly).
    const size_t max_chunk_sz = std::min({static_cast<size_t>(w.out_features), max_n_mall, max_n_mem});
    if (max_chunk_sz < 128ULL) return false;
    const int max_chunk_n = static_cast<int>(max_chunk_sz);
    const int num_chunks = (w.out_features + max_chunk_n - 1) / max_chunk_n;
    const int balanced_chunk_n = (((w.out_features + num_chunks - 1) / num_chunks) + 127) & ~127;
    const int step_n = std::min(balanced_chunk_n, max_chunk_n);
    const bool chunked = (step_n < w.out_features);
    // For mode==3, when chunked and out_fp32, write directly to y_f32 + n0 ONLY if contiguous (ldc = eff_y_stride).
    // Wait: exl3_wht128_svh_f32_epilogue_kernel reads y_rot_f32 with row stride tn; if writing directly into
    // y_f32 + n0 with ldc = eff_y_stride, we need y_rot_f32 separate unless single-chunk contiguous!
    const bool mode3_direct_y = (effective_mode == 3 && out_fp32 && !custom_stride && !chunked);
    const bool alloc_y_f32 = (effective_mode == 3) ? !mode3_direct_y : (effective_mode == 4 && !out_fp32);
    const bool alloc_y_f16 = ((effective_mode == 2 || effective_mode == 5) && out_fp32);
    const size_t final_row_y_bytes = alloc_y_f32
        ? (static_cast<size_t>(M) * sizeof(float))
        : (alloc_y_f16 ? (static_cast<size_t>(M) * sizeof(half)) : 0ULL);

    int eff_step_n = step_n;
    if (final_row_y_bytes > row_y_bytes) {
        const size_t recalc_mem = (avail / (row_w_bytes + final_row_y_bytes)) & ~127ULL;
        const size_t recalc_sz = std::min({static_cast<size_t>(w.out_features), max_n_mall, recalc_mem});
        if (recalc_sz < 128ULL) return false;
        const int rmax = static_cast<int>(recalc_sz);
        const int rnum = (w.out_features + rmax - 1) / rmax;
        const int rbal = (((w.out_features + rnum - 1) / rnum) + 127) & ~127;
        eff_step_n = std::min(rbal, rmax);
    }

    // W17-2: Check Mode-6 single-chunk + >=4 MiB hipBLASLt workspace BEFORE launching any kernel.
    if (require_single_chunk_ws) {
        if (eff_step_n < w.out_features) return false;
        size_t dry_used = 0;
        auto dry_add = [&dry_used](size_t bytes) {
            dry_used = align_up(dry_used, 256) + bytes;
        };
        if (eff_m5_shift > 0) dry_add(x_shift_elems * sizeof(half));
        dry_add(static_cast<size_t>(eff_step_n) * static_cast<size_t>(w.in_features) * sizeof(half));
        if (alloc_y_f32) dry_add(static_cast<size_t>(M) * static_cast<size_t>(eff_step_n) * sizeof(float));
        if (alloc_y_f16) dry_add(static_cast<size_t>(M) * static_cast<size_t>(eff_step_n) * sizeof(half));
        const size_t dry_aligned = align_up(dry_used, 256);
        const size_t dry_hlt_rem = (scratch_bytes > dry_aligned) ? ((scratch_bytes - dry_aligned) & ~255ULL) : 0ULL;
        const size_t dry_hlt_ws = std::min(dry_hlt_rem, hf::hipblaslt::MAX_DEFAULT_WORKSPACE_BYTES);
        if (dry_hlt_ws < (4ULL << 20)) return false;
    }

    ScratchBumpAllocator sb(scratch, scratch_bytes);
    const half* gemm_x_rot = x_rot;
    float m5_post_scale = 1.0f;
    if (eff_m5_shift > 0) {
        half* x_shifted = sb.alloc_typed<half>(x_shift_elems);
        const float pre_scale = std::ldexp(1.0f, -eff_m5_shift);
        m5_post_scale = std::ldexp(1.0f, eff_m5_shift);
        const size_t blk = ((x_shift_elems + 3) / 4 + 255) / 256;
        exl3_pow2_scale_f16_kernel<<<static_cast<unsigned int>(blk), 256, 0, stream>>>(
            x_rot, x_shifted, x_shift_elems, pre_scale);
        gemm_x_rot = x_shifted;
    }
    auto* w_eff = sb.alloc_typed<half>(static_cast<size_t>(eff_step_n) * static_cast<size_t>(w.in_features));
    float* y_tmp_f32 = alloc_y_f32
        ? sb.alloc_typed<float>(static_cast<size_t>(M) * static_cast<size_t>(eff_step_n))
        : nullptr;
    half* y_tmp_f16 = alloc_y_f16
        ? sb.alloc_typed<half>(static_cast<size_t>(M) * static_cast<size_t>(eff_step_n))
        : nullptr;

    void* hlt_ws = nullptr;
    size_t hlt_ws_bytes = 0;
    if (use_hipblaslt) {
        const size_t used_aligned = align_up(sb.used(), 256);
        if (scratch_bytes > used_aligned) {
            const size_t rem = (scratch_bytes - used_aligned) & ~255ULL;
            hlt_ws_bytes = std::min(rem, hf::hipblaslt::MAX_DEFAULT_WORKSPACE_BYTES);
            if (hlt_ws_bytes > 0) {
                hlt_ws = sb.alloc(hlt_ws_bytes, 256);
            }
        }
    } else {
        cublasSetStream(g_exl3_prefill_cublas, stream);
    }

    const float alpha = 1.0f, beta = 0.0f;
    const half alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);

    for (int n0 = 0; n0 < w.out_features; n0 += eff_step_n) {
        const int tn = std::min(eff_step_n, w.out_features - n0);
        dim3 dq_grid(tn >> 7, w.in_features >> 6);
        dim3 epi_grid(tn >> 7, (M + 7) / 8);

        const bool bf_en = exl3_dequant_bias_free_enabled();
        if (effective_mode == 5) {
            // Mode 5 (hipBLASLt HH_HH pure 111 TFLOPS + coalesced svh epilogue):
            // Measured on RX 7900 XTX ROCm 10.3: hipBLASLt HH_HH without SAV runs at
            // 111.0 TFLOPS (0.310 ms) vs 60.4 TFLOPS (0.569 ms) with SAV (+84% faster!).
            // Fusing svh into the existing f16->f32 epilogue (or tiny inplace f16 scale)
            // adds ~0.015 ms while keeping full 111 TFLOPS GEMM throughput.
            exl3_dispatch_bits(w.bits, [&]<int B>() {
                if (bf_en) exl3_dequant_wht_svh_f16_kernel<B, true, false, true><<<dq_grid, 256, 0, stream>>>(
                    w.trellis, w.svh, w_eff, w.in_features, tn, n0, w.out_features);
                else       exl3_dequant_wht_svh_f16_kernel<B, true, false, false><<<dq_grid, 256, 0, stream>>>(
                    w.trellis, w.svh, w_eff, w.in_features, tn, n0, w.out_features);
            });
            half* dst_h = out_fp32 ? y_tmp_f16 : (y_f16 + n0);
            const int ldc_h = out_fp32 ? tn : eff_y_stride;
            if (!hf::hipblaslt::gemm_hh_sav(
                    hf::hipblaslt::OP_T, hf::hipblaslt::OP_N,
                    tn, M, w.in_features,
                    w_eff, w.in_features,
                    gemm_x_rot, w.in_features,
                    dst_h, ldc_h,
                    /*svh_f32=*/nullptr,
                    hlt_ws, hlt_ws_bytes,
                    stream)) {
                return false;
            }
            if (out_fp32) {
                exl3_svh_f16_to_f32_2d_kernel<<<epi_grid, 256, 0, stream>>>(
                    y_tmp_f16, w.svh, y_f32, M, tn, n0, eff_y_stride, m5_post_scale);
            } else if (m5_clamp_f16) {
                exl3_svh_scale_f16_inplace_kernel<true><<<epi_grid, 256, 0, stream>>>(
                    y_f16, w.svh, M, tn, n0, eff_y_stride, m5_post_scale);
            } else {
                exl3_svh_scale_f16_inplace_kernel<false><<<epi_grid, 256, 0, stream>>>(
                    y_f16, w.svh, M, tn, n0, eff_y_stride, m5_post_scale);
            }
        } else if (effective_mode == 4) {
            // Mode 4 (mode=1-H128): fold ONLY orthogonal H_128 into FP16 w_eff, apply svh post-GEMM!
            exl3_dispatch_bits(w.bits, [&]<int B>() {
                if (bf_en) exl3_dequant_wht_svh_f16_kernel<B, true, false, true><<<dq_grid, 256, 0, stream>>>(
                    w.trellis, w.svh, w_eff, w.in_features, tn, n0, w.out_features);
                else       exl3_dequant_wht_svh_f16_kernel<B, true, false, false><<<dq_grid, 256, 0, stream>>>(
                    w.trellis, w.svh, w_eff, w.in_features, tn, n0, w.out_features);
            });
            if (out_fp32) {
                cublasGemmEx(
                    g_exl3_prefill_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    tn, M, w.in_features,
                    &alpha,
                    w_eff, CUDA_R_16F, w.in_features,
                    x_rot, CUDA_R_16F, w.in_features,
                    &beta,
                    y_f32 + n0, CUDA_R_32F, eff_y_stride,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                exl3_svh_scale_f32_inplace_kernel<<<epi_grid, 256, 0, stream>>>(
                    y_f32, w.svh, M, tn, n0, eff_y_stride);
            } else {
                cublasGemmEx(
                    g_exl3_prefill_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    tn, M, w.in_features,
                    &alpha,
                    w_eff, CUDA_R_16F, w.in_features,
                    x_rot, CUDA_R_16F, w.in_features,
                    &beta,
                    y_tmp_f32, CUDA_R_32F, tn,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                exl3_svh_f32_to_f16_kernel<<<epi_grid, 256, 0, stream>>>(
                    y_tmp_f32, w.svh, y_f16, M, tn, n0, eff_y_stride);
            }
        } else if (effective_mode == 3) {
            // Mode 3 (Bit-Exact Lossless): raw FP16 W_raw -> FP32-accum cuBLAS -> FP32 WHT128 + svh!
            float* y_rot_f32 = mode3_direct_y ? y_f32 : y_tmp_f32;
            exl3_dispatch_bits(w.bits, [&]<int B>() {
                exl3_dequant_wht_svh_f16_kernel<B, false><<<dq_grid, 256, 0, stream>>>(
                    w.trellis, w.svh, w_eff, w.in_features, tn, n0, w.out_features);
            });
            cublasGemmEx(
                g_exl3_prefill_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                tn, M, w.in_features,
                &alpha,
                w_eff, CUDA_R_16F, w.in_features,
                x_rot, CUDA_R_16F, w.in_features,
                &beta,
                y_rot_f32, CUDA_R_32F, tn,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (out_fp32) {
                exl3_wht128_svh_f32_epilogue_kernel<true><<<epi_grid, 256, 0, stream>>>(
                    y_rot_f32, w.svh, y_f32, nullptr, M, tn, eff_y_stride, n0);
            } else {
                exl3_wht128_svh_f32_epilogue_kernel<false><<<epi_grid, 256, 0, stream>>>(
                    y_rot_f32, w.svh, nullptr, y_f16, M, tn, eff_y_stride, n0);
            }
        } else {
            exl3_dispatch_bits(w.bits, [&]<int B>() {
                if (bf_en) exl3_dequant_wht_svh_f16_kernel<B, true, true, true><<<dq_grid, 256, 0, stream>>>(
                    w.trellis, w.svh, w_eff, w.in_features, tn, n0, w.out_features);
                else       exl3_dequant_wht_svh_f16_kernel<B, true, true, false><<<dq_grid, 256, 0, stream>>>(
                    w.trellis, w.svh, w_eff, w.in_features, tn, n0, w.out_features);
            });
            if (effective_mode == 2) {
                half* dst_h = out_fp32 ? y_tmp_f16 : (y_f16 + n0);
                const int ldc_h = out_fp32 ? tn : eff_y_stride;
                cublasGemmEx(
                    g_exl3_prefill_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    tn, M, w.in_features,
                    &alpha_h,
                    w_eff, CUDA_R_16F, w.in_features,
                    x_rot, CUDA_R_16F, w.in_features,
                    &beta_h,
                    dst_h, CUDA_R_16F, ldc_h,
                    CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (out_fp32) {
                    if (tn == w.out_features && !custom_stride) {
                        const size_t n_tot = static_cast<size_t>(M) * w.out_features;
                        exl3_f16_to_f32_vec_kernel<<<((n_tot + 3) / 4 + 255) / 256, 256, 0, stream>>>(
                            y_tmp_f16, y_f32, n_tot);
                    } else {
                        exl3_f16_to_f32_2d_kernel<<<epi_grid, 256, 0, stream>>>(
                            y_tmp_f16, y_f32, M, tn, n0, eff_y_stride);
                    }
                }
            } else {
                cublasGemmEx(
                    g_exl3_prefill_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    tn, M, w.in_features,
                    &alpha,
                    w_eff, CUDA_R_16F, w.in_features,
                    x_rot, CUDA_R_16F, w.in_features,
                    &beta,
                    out_fp32 ? static_cast<void*>(y_f32 + n0) : static_cast<void*>(y_f16 + n0),
                    out_fp32 ? CUDA_R_32F : CUDA_R_16F, eff_y_stride,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_exl3_linear_prefill_cublas_budget(
    const half* x_rot,
    void* scratch,
    size_t scratch_bytes,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int y_row_stride,
    int min_m
) {
    static const int cublas_mode = []() {
        const char* s = std::getenv("HF_EXL3_CUBLAS");
        return s ? std::atoi(s) : 0;
    }();
    if (cublas_mode <= 0) return false;
    if (cublas_mode == 6) {
        if (!exl3_mode6_eligible(w, M) || !hf::hipblaslt::available()) return false;
        return launch_exl3_linear_prefill_cublas_budget_impl(
            x_rot, scratch, scratch_bytes, w, y_f32, y_f16,
            M, stream, y_row_stride, std::max(min_m, 1024), 5, /*require_single_chunk_ws=*/true);
    }
    if (cublas_mode == 5) {
        if (hf::hipblaslt::available() &&
            launch_exl3_linear_prefill_cublas_budget_impl(
                x_rot, scratch, scratch_bytes, w, y_f32, y_f16,
                M, stream, y_row_stride, min_m, 5)) {
            return true;
        }
        // Clean fallback to mode 4 (rocBLAS mode=1-H128) if hipBLASLt is unavailable or returns 0 algos.
        if (g_exl3_prefill_cublas != nullptr) {
            return launch_exl3_linear_prefill_cublas_budget_impl(
                x_rot, scratch, scratch_bytes, w, y_f32, y_f16,
                M, stream, y_row_stride, min_m, 4);
        }
        return false;
    }
    return launch_exl3_linear_prefill_cublas_budget_impl(
        x_rot, scratch, scratch_bytes, w, y_f32, y_f16,
        M, stream, y_row_stride, min_m, cublas_mode);
}

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
// N<=768 shapes whose BM=256 grid is exactly 1 CTA/WGP (e.g. routed_down 3072->768 @ M=2048: 48 CTAs on
// 48 WGPs) use BM=256 Split-K=2 to run 2 CTAs/WGP. NEFON_EXL3_HIP_SK_1WAVE=0 restores plain BM=256.
static bool exl3_hip_sk_1wave_enabled() {
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_HIP_SK_1WAVE");
        return s ? (std::atoi(s) != 0) : true;
    }();
    return en;
}

// Opt-in A/B (default 0): run shexp_w1-shaped layers (K=3072 -> N=4096, 5b) at BM=128 instead of BM=256
// when the BM=256 grid does not fill the WGPs evenly.
static bool exl3_hip_shexp_bm128(const Exl3Linear& w, int ctas256, int wgp_count) {
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_SHEXP_BM128");
        return s ? (std::atoi(s) != 0) : false;
    }();
    return en && w.bits == 5 && w.in_features == 3072 && w.out_features == 4096 && (ctas256 % wgp_count) != 0;
}
#endif

// ============================================================================
// W35-1: MR-WHT-I8 v2 x EXL3 mul1 Direct Zero-LUT v_wmma_i32_16x16x16_iu8
// (245.76 TOPS gfx1100!) Prefill GEMM — single-GEMM AND multi-3out/4out!
// Enabled via NEFON_EXL3_MR_WHT_I8=1 (default 0 = 100% bit-identical FP16 path).
//
// Upgrades over W32C-1:
//   1. Eliminates col_mean + center_quant + mean_y_mu completely!
//      Exact affine identity holds for ANY signed symmetric int8_t X_q:
//        X_rot @ W^T ~= s_x[m] * s_w * WHT_128(X_q @ Q_u8^T - z_w * row_sum_xq[m]) * svh
//      where q_u8 = (sad_u8(w16 * 0x83DCD12D, 0, 0) + 2) >> 2 in [0, 251],
//      s_w = 4 * EXL3_MUL1_KINV_F32, z_w = 127.69219f (42.43 dB SQNR over 65,536 states).
//      Single-pass exl3_mr_wht_quant_i8_only_kernel cuts 3 launches/GEMM -> 1 (or 1 for 4 in multi_4out!).
//   2. BM=256, BN=128, BK=64, 512 threads (16 warps = 8 warp_m x 2 warp_n, 48 KiB LDS ->
//      2 CTAs/WGP = 8 waves/SIMD!): 2x less trellis B reads, 2x less sad_u8 unpack, 2 tiles/warp
//      (vs 4 in BM=128), GROUP_M=4 L2 swizzle, packed uint32_t ds_store_b32, and TheRock #10885
//      split-barrier 32x v_wmma_i32_16x16x16_iu8 cluster with 0/64 #3582 bank collisions!
//   3. Wired into launch_exl3_prefill_multi_4out[_bf16] (covering gdp_4out + dsa_3out -> ~96% of dense!).
// INT32 overflow safety: |x_q| <= 127, q_u8 <= 255 -> K <= floor(INT32_MAX / 32385) = 66,311.
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
static constexpr float EXL3_MUL1_SW_U8_F32 = 4.0f * EXL3_MUL1_KINV_F32; // 0.027069091796875f
static constexpr float EXL3_MUL1_ZW_U8_F32 = 127.69219f; // exact zero-mean over 65,536 states (42.43 dB)

static inline bool exl3_mr_wht_i8_enabled() {
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_MR_WHT_I8");
        return (s && s[0] != '\0' && s[0] != '0');
    }();
    return en;
}

static inline bool exl3_mr_wht_i8_bk32_enabled() {
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_MR_WHT_I8_BK32");
        return (s && s[0] != '\0' && s[0] != '0');
    }();
    return en;
}

// W45-1: Opt-in BK=64 interleave (default 0 = 100% bit-identical legacy Phase 1->2->3 schedule).
static inline bool exl3_mr_wht_i8_interleave_enabled() {
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_MR_WHT_I8_INTERLEAVE");
        return (s && s[0] != '\0' && s[0] != '0');
    }();
    return en;
}

// Sprint-1B Part 3 (Opus-K3-Direct-INT8): opt-in pre-quantized INT8 input for the fused W1 GEMM
// (launch_exl3_linear_clamped_relu2_wht128_prequant_i8). Default 0 = every caller keeps the
// FP16-input path (100% bit-identical). Same truthiness as opus_k3::parse_env_truthy so the
// producer (K3 Direct-INT8 kernel) and this consumer gate always agree.
static inline bool exl3_k3_direct_i8_enabled() {
    static const bool en = []() {
        auto eq_ci = [](const char* a, const char* b) -> bool {
            while (*a && *b) {
                unsigned char ca = static_cast<unsigned char>(*a++);
                unsigned char cb = static_cast<unsigned char>(*b++);
                if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + 32);
                if (ca != cb) return false;
            }
            return *a == '\0' && *b == '\0';
        };
        const char* s = hf::env::get("NEFON_OPUS_K3_DIRECT_I8");
        return s && (eq_ci(s, "1") || eq_ci(s, "true") || eq_ci(s, "yes") || eq_ci(s, "on"));
    }();
    return en;
}

// W46-EPI2: 2-pass full-width 16-warp epilogue for BM=256 IU8 BK=64 (default ON).
// Uses Exl3MrWhtIu8Bm256Epi2Smem (ep[128][128] = 65,536 B = exact 2 CTAs/WGP on gfx1100
// 128 KiB/WGP LDS; 0-ULP bit-identical, epilogue barriers 7 -> 3, total 10 -> 6).
// 0/false/off/no selects legacy 4-pass 49,152 B epilogue for exact 1-knob A/B.
static inline bool exl3_mr_wht_i8_epi2_enabled() {
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_MR_WHT_I8_EPI2");
        if (!s || s[0] == '\0') return true;
        auto eq_ci = [](const char* a, const char* b) -> bool {
            while (*a && *b) {
                unsigned char ca = static_cast<unsigned char>(*a++);
                unsigned char cb = static_cast<unsigned char>(*b++);
                if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + 32);
                if (ca != cb) return false;
            }
            return *a == '\0' && *b == '\0';
        };
        if (eq_ci(s, "0") || eq_ci(s, "false") || eq_ci(s, "off") || eq_ci(s, "no")) return false;
        if (eq_ci(s, "1") || eq_ci(s, "true") || eq_ci(s, "on") || eq_ci(s, "yes")) return true;
        return true;
    }();
    return en;
}

// Wave-89 Track 2: opt-in dense MR-WHT-I8 BM=256 BK=64 zero-copy bank-colored A/B ring
// + compact EPI2 epilogue (unroll 2 instead of 8 for L0-I$ fit). Default 0 = bit-identical legacy.
static inline bool exl3_prefill_w89_nonmoe_opt_enabled() noexcept {
    static const bool en = []() noexcept {
        const char* s = hf::env::get("NEFON_PREFILL_W89_NONMOE_OPT");
        return (s && s[0] && s[0] != '0' && s[0] != 'n' && s[0] != 'N' &&
                s[0] != 'f' && s[0] != 'F');
    }();
    return en;
}

// Wave-91 Track 3 (W91-P1): opt-in zero-copy bank-colored A[3]/B[2][4] ring for routed-MoE
// W2 IU8 (BM=256/128, 512T, PER_KB=false, FOLD=false, BM=128 32 KiB LDS; pure K15/K2/2-pass 215)
// and W1 BM=128 (I8_OUT=false). Default 0 = 100% bit-identical legacy.
static inline bool exl3_prefill_w91_w2_iu8_enabled() noexcept {
    static const bool en = []() noexcept {
        const char* s = hf::env::get("NEFON_PREFILL_W91_W2_IU8");
        return (s && s[0] && s[0] != '0' && s[0] != 'n' && s[0] != 'N' &&
                s[0] != 'f' && s[0] != 'F');
    }();
    return en;
}

template <bool HI>
__device__ __forceinline__ uint32_t exl3_mul1_direct_u8_val(uint32_t s) {
    const uint32_t x = exl3_mul1_hash_u16<HI>(s);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__has_builtin) && __has_builtin(__builtin_amdgcn_sad_u8)
    // W38-2 (1b-1): fold +2 into v_sad_u8's free accumulator (bit-exact, -1 VALU/weight).
    return __builtin_amdgcn_sad_u8(x, 0u, 2u) >> 2;
#else
    const uint32_t sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    return (sum + 2u) >> 2;
#endif
}

template <bool H0, bool H1>
__device__ __forceinline__ uint16_t exl3_mul1_direct_u8_pair(uint32_t w0, uint32_t w1) {
    return static_cast<uint16_t>(exl3_mul1_direct_u8_val<H0>(w0) | (exl3_mul1_direct_u8_val<H1>(w1) << 8));
}

static inline bool exl3_parse_bool_env_ci(const char* name, bool def_val = false) {
    const char* s = hf::env::get(name);
    if (!s || s[0] == '\0') return def_val;
    auto eq_ci = [](const char* a, const char* b) -> bool {
        while (*a && *b) {
            unsigned char ca = static_cast<unsigned char>(*a++);
            unsigned char cb = static_cast<unsigned char>(*b++);
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + 32);
            if (ca != cb) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(s, "0") || eq_ci(s, "false") || eq_ci(s, "off") || eq_ci(s, "no")) return false;
    if (eq_ci(s, "1") || eq_ci(s, "true") || eq_ci(s, "on") || eq_ci(s, "yes")) return true;
    return s[0] != '0';
}

// Wave-73: Opt-in expanded routed-MoE W2 BK=64 IU8 coverage (hot BM=256 + non-hot BM=128).
// Default 0 = legacy behavior (off unless NEFON_EXL3_MOE_PF_W2_IU8=1 selects hot BM=256 only).
static inline bool exl3_moe_pf_w2_iu8_all_enabled() {
    static const bool en = exl3_parse_bool_env_ci("NEFON_EXL3_MOE_PF_W2_IU8_ALL", false);
    return en;
}

// Wave-76B: Opt-in extension of routed-MoE W2 BK=64 IU8 to Core v7++ w2_mode == 215 and 2.
// Default 0 = legacy behavior (only w2_mode == 15 runs W2 IU8).
static inline bool exl3_moe_pf_w2_iu8_215_enabled() {
    static const bool en = exl3_parse_bool_env_ci("NEFON_EXL3_MOE_PF_W2_IU8_215", false);
    return en;
}

// Wave-80 Pillar 1-B: Opt-in single-pass unified K_BITS=215 W2 IU8 WMMA
// (BM=256/128/64, 5 CTAs/WGP on BM=64, zero inner-loop FOLD drains, W1 FP16 epilogue).
// Default 0 = legacy behavior (safe A/B rollback).
static inline bool exl3_moe_pf_w2_iu8_215_unified_enabled() {
    static const bool en = exl3_parse_bool_env_ci("NEFON_EXL3_MOE_PF_W2_IU8_215_UNIFIED", false);
    return en;
}

// Sprint-2B: Opt-in routed-MoE W2 BK=64 IU8 prefill (K_BITS=15, default 0 = legacy FP16 W2).
static inline bool exl3_moe_pf_w2_iu8_enabled() {
    static const bool en = exl3_parse_bool_env_ci("NEFON_EXL3_MOE_PF_W2_IU8", false) ||
                           exl3_moe_pf_w2_iu8_all_enabled();
    return en;
}

template <int K_BITS>
__device__ __forceinline__ void exl3_mul1_decode_u8_1tile(
    uint32_t d0, uint32_t d1, uint32_t u0, int lane_id, const BiasFreeLanePlan<K_BITS>& pl,
    uint16_t& p0, uint16_t& p1, uint16_t& p2, uint16_t& p3
) {
    static_assert(K_BITS == 4 || K_BITS == 5 || K_BITS == 8 || K_BITS == 15,
                  "MR-WHT-I8 supports K_BITS 4, 5, 8, 15");
    if constexpr (K_BITS == 15) {
        (void)u0; (void)lane_id;
        // Exact operand match to mcg_codebook.cuh:1592 / nemochonk_moe_pool.cu nc_dq8_15bit_from_2u32.
        const uint32_t u = __funnelshift_r(d1, d0, pl.sh[0]);
        p0 = exl3_mul1_direct_u8_pair<true, true>(u << 5,  u << 7);
        p2 = exl3_mul1_direct_u8_pair<true, true>(u << 8,  u << 10);
        p1 = exl3_mul1_direct_u8_pair<true, true>(u << 11, u << 13);
        p3 = exl3_mul1_direct_u8_pair<true, false>(u << 14, u);
    } else if constexpr (K_BITS == 8) {
        (void)lane_id; (void)pl;
        p0 = exl3_mul1_direct_u8_pair<false, true>(__funnelshift_r(d0, u0, 24u), d0);
        p2 = exl3_mul1_direct_u8_pair<false, false>(d0 >> 8, d0);
        p1 = exl3_mul1_direct_u8_pair<false, true>(__funnelshift_r(d1, d0, 24u), d1);
        p3 = exl3_mul1_direct_u8_pair<false, false>(d1 >> 8, d1);
    } else if constexpr (K_BITS == 4) {
        (void)d1; (void)lane_id; (void)pl;
        const uint32_t v = __funnelshift_r(d0, u0, 20u);
        p0 = exl3_mul1_direct_u8_pair<false, false>(v >> 8, v >> 4);
        p2 = exl3_mul1_direct_u8_pair<false, true>(v, d0);
        p1 = exl3_mul1_direct_u8_pair<false, false>(d0 >> 12, d0 >> 8);
        p3 = exl3_mul1_direct_u8_pair<false, false>(d0 >> 4, d0);
    } else { // K_BITS == 5
        uint32_t raw[4];
        exl3_bf5_raw_with_u0(d0, d1, u0, lane_id, raw);
        const uint32_t v0 = __funnelshift_r(raw[1], raw[0], pl.sh[0]);
        const uint32_t v1 = __funnelshift_r(raw[3], raw[2], pl.sh[1]);
        p0 = exl3_mul1_direct_u8_pair<false, false>(v0 >> 15, v0 >> 10);
        p2 = exl3_mul1_direct_u8_pair<false, false>(v0 >> 5, v0);
        p1 = exl3_mul1_direct_u8_pair<false, false>(v1 >> 15, v1 >> 10);
        p3 = exl3_mul1_direct_u8_pair<false, false>(v1 >> 5, v1);
    }
}

__device__ __forceinline__ int exl3_mr_wht_swz_c16(int row, int c16) {
    return (c16 ^ (row & 3)) << 4;
}

__device__ __forceinline__ int exl3_mr_wht_swz_c16_bk32(int row, int c16) {
    return (c16 ^ (row & 1)) << 4;
}

// ROCm/hrx-system#3582 4-bank-conflict-free v_wmma_i32_16x16x16_iu8 for MR-WHT-I8 (2x4 tile):
//   C/D: wacc[0..1][0..3] in v[0:63]  (8-VGPR aligned -> banks 0, 1)
//   A  : A0 v[66:69]/v[70:73], A1 v[74:77]/v[78:81] (bank 2, 2-step ping-pong)
//   B  : fb[0..3] in v[83:86], v[87:90], v[91:94], v[95:98] (bank 3, 4 direct slots -> 0 dmov!)
// Matches neg_lo:[1,0,0] (a_sign=true signed int8, b_sign=false unsigned uint8, clamp=false).
// W54A: this IU8 pinning has its own knob (NEFON_DISABLE_IU8_WMMA_BANK_COLOR). The global build-time
// NEFON_DISABLE_WMMA_BANK_COLOR=1 only disables the FP16 pinning (exl3_wmma_f16_f32_db_bank_free, PR #105
// -24.8%); on the 44 hot trunk IU8 kernels the pinned form is the LOW-register one (131 VGPR / 2 CTAs/WGP
// vs 202 VGPR / 1 CTA/WGP with the builtin), so IU8 stays pinned unless the IU8-specific knob is set.
#define EXL3_IU8_WMMA_BF_CASE(MVAL, NVAL, AVAL, BVAL, CR, AR, BR) \
    if constexpr (MI == (MVAL) && NI == (NVAL) && A_SLOT == (AVAL) && B_SLOT == (BVAL)) { \
        asm("v_wmma_i32_16x16x16_iu8 %0, %1, %2, %0 neg_lo:[1,0,0]" \
            : "+{" CR "}"(c) : "{" AR "}"(a), "{" BR "}"(b)); \
    }

using exl3_i8x16_t = int32_t __attribute__((ext_vector_type(4)));
using exl3_i32x8_t = int32_t __attribute__((ext_vector_type(8)));

template <int MI, int NI, int A_SLOT, int B_SLOT>
__device__ __forceinline__ exl3_i32x8_t exl3_wmma_iu8_db_bank_free(
    exl3_i8x16_t a, exl3_i8x16_t b, exl3_i32x8_t c
) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(NEFON_DISABLE_IU8_WMMA_BANK_COLOR) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    EXL3_IU8_WMMA_BF_CASE(0, 0, 0, 0, "v[0:7]",   "v[66:69]", "v[83:86]")
    else EXL3_IU8_WMMA_BF_CASE(0, 1, 0, 1, "v[8:15]",  "v[66:69]", "v[87:90]")
    else EXL3_IU8_WMMA_BF_CASE(0, 2, 0, 2, "v[16:23]", "v[66:69]", "v[91:94]")
    else EXL3_IU8_WMMA_BF_CASE(0, 3, 0, 3, "v[24:31]", "v[66:69]", "v[95:98]")
    else EXL3_IU8_WMMA_BF_CASE(1, 0, 0, 0, "v[32:39]", "v[70:73]", "v[83:86]")
    else EXL3_IU8_WMMA_BF_CASE(1, 1, 0, 1, "v[40:47]", "v[70:73]", "v[87:90]")
    else EXL3_IU8_WMMA_BF_CASE(1, 2, 0, 2, "v[48:55]", "v[70:73]", "v[91:94]")
    else EXL3_IU8_WMMA_BF_CASE(1, 3, 0, 3, "v[56:63]", "v[70:73]", "v[95:98]")
    else EXL3_IU8_WMMA_BF_CASE(0, 0, 1, 0, "v[0:7]",   "v[74:77]", "v[83:86]")
    else EXL3_IU8_WMMA_BF_CASE(0, 1, 1, 1, "v[8:15]",  "v[74:77]", "v[87:90]")
    else EXL3_IU8_WMMA_BF_CASE(0, 2, 1, 2, "v[16:23]", "v[74:77]", "v[91:94]")
    else EXL3_IU8_WMMA_BF_CASE(0, 3, 1, 3, "v[24:31]", "v[74:77]", "v[95:98]")
    else EXL3_IU8_WMMA_BF_CASE(1, 0, 1, 0, "v[32:39]", "v[78:81]", "v[83:86]")
    else EXL3_IU8_WMMA_BF_CASE(1, 1, 1, 1, "v[40:47]", "v[78:81]", "v[87:90]")
    else EXL3_IU8_WMMA_BF_CASE(1, 2, 1, 2, "v[48:55]", "v[78:81]", "v[91:94]")
    else EXL3_IU8_WMMA_BF_CASE(1, 3, 1, 3, "v[56:63]", "v[78:81]", "v[95:98]")
    // W89-T2 bank-colored double-buffered B slots (v[99:114], all %4 == 3 -> bank 3)
    // and A_SLOT=2 (v[118:125], all %4 == 2 -> bank 2): lets LLVM issue ks+1 ds_load_b128
    // directly into the next pinned window with 0 staging regs and 0 v_dual_mov_b32 copies.
    else EXL3_IU8_WMMA_BF_CASE(0, 0, 0, 4, "v[0:7]",   "v[66:69]",   "v[99:102]")
    else EXL3_IU8_WMMA_BF_CASE(0, 1, 0, 5, "v[8:15]",  "v[66:69]",   "v[103:106]")
    else EXL3_IU8_WMMA_BF_CASE(0, 2, 0, 6, "v[16:23]", "v[66:69]",   "v[107:110]")
    else EXL3_IU8_WMMA_BF_CASE(0, 3, 0, 7, "v[24:31]", "v[66:69]",   "v[111:114]")
    else EXL3_IU8_WMMA_BF_CASE(1, 0, 0, 4, "v[32:39]", "v[70:73]",   "v[99:102]")
    else EXL3_IU8_WMMA_BF_CASE(1, 1, 0, 5, "v[40:47]", "v[70:73]",   "v[103:106]")
    else EXL3_IU8_WMMA_BF_CASE(1, 2, 0, 6, "v[48:55]", "v[70:73]",   "v[107:110]")
    else EXL3_IU8_WMMA_BF_CASE(1, 3, 0, 7, "v[56:63]", "v[70:73]",   "v[111:114]")
    else EXL3_IU8_WMMA_BF_CASE(0, 0, 1, 4, "v[0:7]",   "v[74:77]",   "v[99:102]")
    else EXL3_IU8_WMMA_BF_CASE(0, 1, 1, 5, "v[8:15]",  "v[74:77]",   "v[103:106]")
    else EXL3_IU8_WMMA_BF_CASE(0, 2, 1, 6, "v[16:23]", "v[74:77]",   "v[107:110]")
    else EXL3_IU8_WMMA_BF_CASE(0, 3, 1, 7, "v[24:31]", "v[74:77]",   "v[111:114]")
    else EXL3_IU8_WMMA_BF_CASE(1, 0, 1, 4, "v[32:39]", "v[78:81]",   "v[99:102]")
    else EXL3_IU8_WMMA_BF_CASE(1, 1, 1, 5, "v[40:47]", "v[78:81]",   "v[103:106]")
    else EXL3_IU8_WMMA_BF_CASE(1, 2, 1, 6, "v[48:55]", "v[78:81]",   "v[107:110]")
    else EXL3_IU8_WMMA_BF_CASE(1, 3, 1, 7, "v[56:63]", "v[78:81]",   "v[111:114]")
    else EXL3_IU8_WMMA_BF_CASE(0, 0, 2, 0, "v[0:7]",   "v[118:121]", "v[83:86]")
    else EXL3_IU8_WMMA_BF_CASE(0, 1, 2, 1, "v[8:15]",  "v[118:121]", "v[87:90]")
    else EXL3_IU8_WMMA_BF_CASE(0, 2, 2, 2, "v[16:23]", "v[118:121]", "v[91:94]")
    else EXL3_IU8_WMMA_BF_CASE(0, 3, 2, 3, "v[24:31]", "v[118:121]", "v[95:98]")
    else EXL3_IU8_WMMA_BF_CASE(1, 0, 2, 0, "v[32:39]", "v[122:125]", "v[83:86]")
    else EXL3_IU8_WMMA_BF_CASE(1, 1, 2, 1, "v[40:47]", "v[122:125]", "v[87:90]")
    else EXL3_IU8_WMMA_BF_CASE(1, 2, 2, 2, "v[48:55]", "v[122:125]", "v[91:94]")
    else EXL3_IU8_WMMA_BF_CASE(1, 3, 2, 3, "v[56:63]", "v[122:125]", "v[95:98]")
    else { c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, c, false); }
    return c;
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, c, false);
#endif
}
#undef EXL3_IU8_WMMA_BF_CASE

// Wave-91 Track 3 (W91-P1): Compact STRIPS==1 zero-copy bank-colored A[3]/B[2][4] ring palette.
// Uses v[0:78] (-47 regs ceiling vs W89 STRIPS==2 v[0:125]), leaving 113 VGPRs free under 192V:
//   C/D: wacc[0][0..3] in v[0:31]  (all base % 4 == 0 -> banks 0, 1)
//   A  : A_SLOT 0..2   in v[34:45] (all base % 4 == 2 -> bank 2)
//   B  : B_SLOT 0..7   in v[47:78] (all base % 4 == 3 -> bank 3)
// Matches neg_lo:[1,0,0] (signed int8 activation x unsigned uint8 EXL3 mul1 trellis weight).
#define EXL3_W91_S1_IU8_WMMA_CASE(NVAL, AVAL, BVAL, CR, AR, BR) \
    if constexpr (NI == (NVAL) && A_SLOT == (AVAL) && B_SLOT == (BVAL)) { \
        asm("v_wmma_i32_16x16x16_iu8 %0, %1, %2, %0 neg_lo:[1,0,0]" \
            : "+{" CR "}"(c) : "{" AR "}"(a), "{" BR "}"(b)); \
    }

template <int NI, int A_SLOT, int B_SLOT>
__device__ __forceinline__ exl3_i32x8_t exl3_w91_wmma_iu8_s1_ring_bf(
    exl3_i8x16_t a, exl3_i8x16_t b, exl3_i32x8_t c
) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(NEFON_DISABLE_IU8_WMMA_BANK_COLOR) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    // A_SLOT 0 (v[34:37]), B_SLOT 0..3 (v[47:62])
    EXL3_W91_S1_IU8_WMMA_CASE(0, 0, 0, "v[0:7]",   "v[34:37]", "v[47:50]")
    else EXL3_W91_S1_IU8_WMMA_CASE(1, 0, 1, "v[8:15]",  "v[34:37]", "v[51:54]")
    else EXL3_W91_S1_IU8_WMMA_CASE(2, 0, 2, "v[16:23]", "v[34:37]", "v[55:58]")
    else EXL3_W91_S1_IU8_WMMA_CASE(3, 0, 3, "v[24:31]", "v[34:37]", "v[59:62]")
    // A_SLOT 1 (v[38:41]), B_SLOT 0..3 (v[47:62])
    else EXL3_W91_S1_IU8_WMMA_CASE(0, 1, 0, "v[0:7]",   "v[38:41]", "v[47:50]")
    else EXL3_W91_S1_IU8_WMMA_CASE(1, 1, 1, "v[8:15]",  "v[38:41]", "v[51:54]")
    else EXL3_W91_S1_IU8_WMMA_CASE(2, 1, 2, "v[16:23]", "v[38:41]", "v[55:58]")
    else EXL3_W91_S1_IU8_WMMA_CASE(3, 1, 3, "v[24:31]", "v[38:41]", "v[59:62]")
    // A_SLOT 2 (v[42:45]), B_SLOT 0..3 (v[47:62])
    else EXL3_W91_S1_IU8_WMMA_CASE(0, 2, 0, "v[0:7]",   "v[42:45]", "v[47:50]")
    else EXL3_W91_S1_IU8_WMMA_CASE(1, 2, 1, "v[8:15]",  "v[42:45]", "v[51:54]")
    else EXL3_W91_S1_IU8_WMMA_CASE(2, 2, 2, "v[16:23]", "v[42:45]", "v[55:58]")
    else EXL3_W91_S1_IU8_WMMA_CASE(3, 2, 3, "v[24:31]", "v[42:45]", "v[59:62]")
    // A_SLOT 0 (v[34:37]), B_SLOT 4..7 (v[63:78])
    else EXL3_W91_S1_IU8_WMMA_CASE(0, 0, 4, "v[0:7]",   "v[34:37]", "v[63:66]")
    else EXL3_W91_S1_IU8_WMMA_CASE(1, 0, 5, "v[8:15]",  "v[34:37]", "v[67:70]")
    else EXL3_W91_S1_IU8_WMMA_CASE(2, 0, 6, "v[16:23]", "v[34:37]", "v[71:74]")
    else EXL3_W91_S1_IU8_WMMA_CASE(3, 0, 7, "v[24:31]", "v[34:37]", "v[75:78]")
    // A_SLOT 1 (v[38:41]), B_SLOT 4..7 (v[63:78])
    else EXL3_W91_S1_IU8_WMMA_CASE(0, 1, 4, "v[0:7]",   "v[38:41]", "v[63:66]")
    else EXL3_W91_S1_IU8_WMMA_CASE(1, 1, 5, "v[8:15]",  "v[38:41]", "v[67:70]")
    else EXL3_W91_S1_IU8_WMMA_CASE(2, 1, 6, "v[16:23]", "v[38:41]", "v[71:74]")
    else EXL3_W91_S1_IU8_WMMA_CASE(3, 1, 7, "v[24:31]", "v[38:41]", "v[75:78]")
    // A_SLOT 2 (v[42:45]), B_SLOT 4..7 (v[63:78])
    else EXL3_W91_S1_IU8_WMMA_CASE(0, 2, 4, "v[0:7]",   "v[42:45]", "v[63:66]")
    else EXL3_W91_S1_IU8_WMMA_CASE(1, 2, 5, "v[8:15]",  "v[42:45]", "v[67:70]")
    else EXL3_W91_S1_IU8_WMMA_CASE(2, 2, 6, "v[16:23]", "v[42:45]", "v[71:74]")
    else EXL3_W91_S1_IU8_WMMA_CASE(3, 2, 7, "v[24:31]", "v[42:45]", "v[75:78]")
    else { c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, c, false); }
    return c;
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, c, false);
#endif
}
#undef EXL3_W91_S1_IU8_WMMA_CASE

// Shared per-row symmetric INT8 quantize helper (0 col_mean, 0 mean_y_mu!).
// K % 128 == 0; x_rot row is 16 B-aligned, x_q row is 8 B-aligned.
__device__ __forceinline__ void exl3_mr_wht_quant_row_i8_impl(
    const half* __restrict__ x_row,
    int8_t* __restrict__ q_row,
    float* __restrict__ s_x_out,
    int32_t* __restrict__ row_sum_out,
    int m, int K,
    float* s_red, int32_t* s_ired, float& s_inv_scale
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    auto max_h2 = [](float mx, uint32_t h2u) -> float {
        const half2 h = *reinterpret_cast<const half2*>(&h2u);
        const float2 f = __half22float2(h);
        return fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
    };
    auto quant_pack4 = [](uint32_t h2_0, uint32_t h2_1, float inv_s, int32_t& lsum) -> uint32_t {
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h2_0));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h2_1));
        const int32_t q0 = max(-127, min(127, __float2int_rn(f0.x * inv_s)));
        const int32_t q1 = max(-127, min(127, __float2int_rn(f0.y * inv_s)));
        const int32_t q2 = max(-127, min(127, __float2int_rn(f1.x * inv_s)));
        const int32_t q3 = max(-127, min(127, __float2int_rn(f1.y * inv_s)));
        lsum += (q0 + q1 + q2 + q3);
        return (static_cast<uint32_t>(q0) & 0xFFu) |
               ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
               ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
               ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    };

    if (K <= 4096) {
        // Register-cached single-read path (covers 91%+ of Core v7 dense shapes: K=768/1536/3072/4096!).
        // 256 threads x 8 halfs/iter -> at most 2 uint4s (16 halfs/thread) -> zero second HBM/L1 load!
        uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
        const int k0 = tid * 8;
        const int k1 = k0 + 256 * 8;
        float local_max = 0.0f;
        if (k0 < K) {
            v0 = *reinterpret_cast<const uint4*>(x_row + k0);
            local_max = max_h2(local_max, v0.x);
            local_max = max_h2(local_max, v0.y);
            local_max = max_h2(local_max, v0.z);
            local_max = max_h2(local_max, v0.w);
        }
        if (k1 < K) {
            v1 = *reinterpret_cast<const uint4*>(x_row + k1);
            local_max = max_h2(local_max, v1.x);
            local_max = max_h2(local_max, v1.y);
            local_max = max_h2(local_max, v1.z);
            local_max = max_h2(local_max, v1.w);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
        }
        if (lane == 0) s_red[warp] = local_max;
        __syncthreads();
        if (tid == 0) {
            float mx = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
            s_x_out[m] = mx * (1.0f / 127.0f);
            s_inv_scale = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        }
        __syncthreads();
        const float inv_s = s_inv_scale;
        int32_t local_sum = 0;
        if (k0 < K) {
            const uint32_t p0 = quant_pack4(v0.x, v0.y, inv_s, local_sum);
            const uint32_t p1 = quant_pack4(v0.z, v0.w, inv_s, local_sum);
            *reinterpret_cast<uint2*>(q_row + k0) = make_uint2(p0, p1);
        }
        if (k1 < K) {
            const uint32_t p0 = quant_pack4(v1.x, v1.y, inv_s, local_sum);
            const uint32_t p1 = quant_pack4(v1.z, v1.w, inv_s, local_sum);
            *reinterpret_cast<uint2*>(q_row + k1) = make_uint2(p0, p1);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
        }
        if (lane == 0) s_ired[warp] = local_sum;
        __syncthreads();
        if (tid == 0) {
            int32_t sum = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_ired[w];
            row_sum_out[m] = sum;
        }
        return;
    }

    // Generic L1-cached 2-pass path for K > 4096 (e.g. dense_w2 K=12288 = 24 KiB row <= 32 KiB L1).
    float local_max = 0.0f;
    for (int k = tid * 8; k < K; k += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(x_row + k);
        local_max = max_h2(local_max, v.x);
        local_max = max_h2(local_max, v.y);
        local_max = max_h2(local_max, v.z);
        local_max = max_h2(local_max, v.w);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    if (lane == 0) s_red[warp] = local_max;
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
        s_x_out[m] = mx * (1.0f / 127.0f);
        s_inv_scale = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    }
    __syncthreads();
    const float inv_s = s_inv_scale;
    int32_t local_sum = 0;
    for (int k = tid * 8; k < K; k += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(x_row + k);
        const uint32_t p0 = quant_pack4(v.x, v.y, inv_s, local_sum);
        const uint32_t p1 = quant_pack4(v.z, v.w, inv_s, local_sum);
        *reinterpret_cast<uint2*>(q_row + k) = make_uint2(p0, p1);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }
    if (lane == 0) s_ired[warp] = local_sum;
    __syncthreads();
    if (tid == 0) {
        int32_t sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_ired[w];
        row_sum_out[m] = sum;
    }
}

// Single-launch per-row symmetric INT8 quantizer for single-GEMM MR-WHT-I8 v2.
// Grid = M, block = 256. Replaces col_mean + center_quant + mean_y_mu (3 launches -> 1!).
__global__ __launch_bounds__(256)
void exl3_mr_wht_quant_i8_only_kernel(
    const half* __restrict__ x_rot,   // [M, K]
    int8_t* __restrict__ x_q_i8,      // [M, K]
    float* __restrict__ s_x_out,      // [M]
    int32_t* __restrict__ row_sum_xq, // [M]
    int M, int K
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[8];
    __shared__ int32_t s_ired[8];
    __shared__ float s_inv_scale;
    exl3_mr_wht_quant_row_i8_impl(
        x_rot + static_cast<size_t>(m) * K,
        x_q_i8 + static_cast<size_t>(m) * K,
        s_x_out, row_sum_xq, m, K, s_red, s_ired, s_inv_scale);
}

struct Exl3MrWhtQuantMultiArgs {
    const half* x_rot[4];
    int8_t* x_q[4];
    float* s_x[4];
    int32_t* row_sum[4];
    int count;
};

// Single-launch batched INT8 quantizer for multi-3out/4out (1 launch for all unique x_rot inputs!).
// Grid = (M, u_count), block = 256.
__global__ __launch_bounds__(256)
void exl3_mr_wht_quant_i8_multi_kernel(
    Exl3MrWhtQuantMultiArgs args, int M, int K
) {
    const int m = blockIdx.x;
    const int u = blockIdx.y;
    if (m >= M || u >= args.count) return;
    __shared__ float s_red[8];
    __shared__ int32_t s_ired[8];
    __shared__ float s_inv_scale;
    exl3_mr_wht_quant_row_i8_impl(
        args.x_rot[u] + static_cast<size_t>(m) * K,
        args.x_q[u] + static_cast<size_t>(m) * K,
        args.s_x[u], args.row_sum[u], m, K, s_red, s_ired, s_inv_scale);
}

struct Exl3MrWhtMultiArgs {
    const int8_t* x_q[4];
    const float* s_x[4];
    const int32_t* row_sum[4];
    const uint16_t* trellis[4];
    const half* svh[4];
    float* y_f32[4];
    half* y_f16[4]; // uint16_t* packed BF16 when OUT_BF16 == true
    int out_n[4];
    int y_row_stride[4];
    int bits[4];
    int blk128_off[5];
    int count;
    int reverse_m;
};

// W43-1: BK=32 MR-WHT-I8 smem (gemm=24 KiB, union-floored by ep[64][128]=32 KiB -> 3 CTAs/WGP!).
struct alignas(16) Exl3MrWhtIu8Bm256Bk32Smem {
    union {
        struct {
            int8_t  A[2][256][32]; // 16 KiB
            uint8_t B[2][128][32]; //  8 KiB -> 24 KiB total
        } gemm;
        int32_t ep[64][128];       // 32 KiB (exact 32,768 B -> 3 CTAs/WGP <= 43,690 B!)
    };
};
static_assert(sizeof(Exl3MrWhtIu8Bm256Bk32Smem) == 32768,
              "BK=32 IU8 smem must stay at 32,768 B for 3 CTAs/WGP");

// W43-1: 512-thread BM=256, BN=128, BK=32 MR-WHT-I8 v2 body targeting __launch_bounds__(512, 3)
// (VG <= 128, LDS == 32,768 B, 0 spills -> 12 w/S = 3 CTAs/WGP = +50% occupancy vs BK=64!).
// Barrier density: 16 WMMA/barrier (identical to proven FP16 db_bm256).
template <int K_BITS, bool MULTI_OUT, bool OUT_FP32, bool OUT_BF16 = false,
          bool CLAMP_F16 = false>
__device__ __forceinline__ void exl3_mr_wht_iu8_bm256_bk32_body(
    const int8_t* __restrict__ x_q_i8,
    const float* __restrict__ s_x,
    const int32_t* __restrict__ row_sum_xq,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int bm, int bn, int M, int K, int N,
    int y_row_stride,
    Exl3MrWhtIu8Bm256Bk32Smem& smem
) {
    static_assert(K_BITS == 4 || K_BITS == 5 || K_BITS == 8, "MR-WHT-I8 supports K_BITS 4, 5, 8");
    constexpr int BK = 32;
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);
    using i8x16_t = exl3_i8x16_t;
    using i32x8_t = exl3_i32x8_t;

    if (bm >= M || bn >= N) return;

    const int tid      = threadIdx.x;  // 0..511
    const int warp_id  = tid >> 5;     // 0..15
    const int lane_id  = tid & 31;     // 0..31
    const int warp_m   = warp_id >> 1; // 0..7
    const int warp_n   = warp_id & 1;  // 0..1
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2; // 0..7
    const int tid_in_g = lane_id & 3;  // 0..3
    const int k_in8    = tid_in_g * 2; // 0, 2, 4, 6

    i32x8_t wacc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wacc[mi][ni] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    // 16 warps map 1:1 to 8 N-tiles x 2 K-tiles (exact 128 x 32 B tile per step, no sub-loop!).
    const int nt_loc = warp_id >> 1; // 0..7
    const int kt_loc = warp_id & 1;  // 0..1
    const int n_tiles_total = N >> 4;
    const int nt_base = bn >> 4;
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = reinterpret_cast<const uint32_t*>(trellis) +
                             static_cast<size_t>(kt_loc) * kt_stride_u32 +
                             static_cast<size_t>(nt_base + nt_loc) * TILE_U32;
    const BiasFreeLanePlan<K_BITS> bf_pl = make_biasfree_lane_plan<K_BITS>(lane_id);
#if EXL3_HAS_RAW_BUF_B32_B64
    const exl3_buf_rsrc_u32_t tp_rsrc = exl3_make_buf_rsrc_u32(tp_col);
    const uint32_t kt_step_b  = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
    const uint32_t kt_step2_b = kt_step_b << 1;
#endif

    // A loader: 512 threads x 16 B = 256 rows x 32 B per BK=32 step (1 uint4 load/thread!).
    const int r_a   = tid >> 1; // 0..255
    const int c16   = tid & 1;  // 0..1
    const int c_a   = c16 << 4; // 0 or 16 bytes
    const int a_swz = exl3_mr_wht_swz_c16_bk32(r_a, c16);
    const int gr_a  = bm + r_a;
    const bool v_a  = (gr_a < M);
    const int8_t* a_ptr = v_a ? (x_q_i8 + static_cast<size_t>(gr_a) * K + c_a) : x_q_i8;

    // B LDS store layout (even lane packs {lane, lane^1} into 1 uint32_t ds_store_b32).
    const int bn0 = nt_loc * 16 + group_id;
    const int bn1 = bn0 + 8;
    const int b_off = exl3_mr_wht_swz_c16_bk32(bn0, kt_loc) + k_in8;
    const bool even_lane = (lane_id & 1) == 0;

    auto issue_a_load = [&](int kb_idx, uint4& a_pf) {
        const size_t k_off = static_cast<size_t>(kb_idx) * BK;
        a_pf = v_a ? __ldg(reinterpret_cast<const uint4*>(a_ptr + k_off))
                   : make_uint4(0u, 0u, 0u, 0u);
    };

    auto store_a_tile = [&](int buf, const uint4& a_pf) {
        *reinterpret_cast<uint4*>(&smem.gemm.A[buf][r_a][a_swz]) = a_pf;
    };

    auto issue_b_load = [&](int kb_idx, uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        d0 = 0u; d1 = 0u; d2 = 0u; d3 = 0u;
#if EXL3_HAS_RAW_BUF_B32_B64
        const uint32_t soff_b = static_cast<uint32_t>(kb_idx) * kt_step2_b;
        exl3_bf_prefetch_1tile_rsrc<K_BITS>(tp_rsrc, soff_b, lane_id, bf_pl, d0, d1, d2, d3);
#else
        const uint32_t* tp = tp_col + static_cast<size_t>(kb_idx * 2) * kt_stride_u32;
        exl3_bf_prefetch_1tile<K_BITS>(tp, lane_id, bf_pl, d0, d1, d2, d3);
#endif
    };

    auto unpack_store_b_tile = [&](int buf, uint32_t d0, uint32_t d1) {
        const uint32_t src_w = (K_BITS == 4) ? d0
                             : ((K_BITS == 8) ? d1 : exl3_bf5_send_word(d0, d1, lane_id));
        const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, src_w, (lane_id + 31) & 31);
        uint16_t p0, p1, p2, p3;
        exl3_mul1_decode_u8_1tile<K_BITS>(d0, d1, u0, lane_id, bf_pl, p0, p1, p2, p3);
        const uint32_t u_p0 = static_cast<uint32_t>(p0);
        const uint32_t u_p1 = static_cast<uint32_t>(p1);
        const uint32_t u_p2 = static_cast<uint32_t>(p2);
        const uint32_t u_p3 = static_cast<uint32_t>(p3);
        const uint32_t q_p0 = __shfl_xor_sync(0xFFFFFFFFu, u_p0, 1);
        const uint32_t q_p1 = __shfl_xor_sync(0xFFFFFFFFu, u_p1, 1);
        const uint32_t q_p2 = __shfl_xor_sync(0xFFFFFFFFu, u_p2, 1);
        const uint32_t q_p3 = __shfl_xor_sync(0xFFFFFFFFu, u_p3, 1);
        if (even_lane) {
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_off])     = u_p0 | (q_p0 << 16);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_off])     = u_p1 | (q_p1 << 16);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_off + 8]) = u_p2 | (q_p2 << 16);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_off + 8]) = u_p3 | (q_p3 << 16);
        }
    };

    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;
    const int a_ks_off0 = exl3_mr_wht_swz_c16_bk32(l16, 0);
    const int a_ks_off1 = exl3_mr_wht_swz_c16_bk32(l16, 1);

    auto compute_k32_tile = [&](int cur) {
        i8x16_t fa0_0, fa1_0, fa0_1, fa1_1;
        i8x16_t fb[4];
        fa0_0 = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][ar0][a_ks_off0]);
        fa1_0 = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][128 + ar0][a_ks_off0]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            fb[ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][a_ks_off0]);
        }
        fa0_1 = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][ar0][a_ks_off1]);
        fa1_1 = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][128 + ar0][a_ks_off1]);
        wacc[0][0] = exl3_wmma_iu8_db_bank_free<0, 0, 0, 0>(fa0_0, fb[0], wacc[0][0]);
        wacc[1][0] = exl3_wmma_iu8_db_bank_free<1, 0, 0, 0>(fa1_0, fb[0], wacc[1][0]);
        wacc[0][1] = exl3_wmma_iu8_db_bank_free<0, 1, 0, 1>(fa0_0, fb[1], wacc[0][1]);
        wacc[1][1] = exl3_wmma_iu8_db_bank_free<1, 1, 0, 1>(fa1_0, fb[1], wacc[1][1]);
        wacc[0][2] = exl3_wmma_iu8_db_bank_free<0, 2, 0, 2>(fa0_0, fb[2], wacc[0][2]);
        wacc[1][2] = exl3_wmma_iu8_db_bank_free<1, 2, 0, 2>(fa1_0, fb[2], wacc[1][2]);
        wacc[0][3] = exl3_wmma_iu8_db_bank_free<0, 3, 0, 3>(fa0_0, fb[3], wacc[0][3]);
        wacc[1][3] = exl3_wmma_iu8_db_bank_free<1, 3, 0, 3>(fa1_0, fb[3], wacc[1][3]);

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            fb[ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][a_ks_off1]);
        }
        wacc[0][0] = exl3_wmma_iu8_db_bank_free<0, 0, 1, 0>(fa0_1, fb[0], wacc[0][0]);
        wacc[1][0] = exl3_wmma_iu8_db_bank_free<1, 0, 1, 0>(fa1_1, fb[0], wacc[1][0]);
        wacc[0][1] = exl3_wmma_iu8_db_bank_free<0, 1, 1, 1>(fa0_1, fb[1], wacc[0][1]);
        wacc[1][1] = exl3_wmma_iu8_db_bank_free<1, 1, 1, 1>(fa1_1, fb[1], wacc[1][1]);
        wacc[0][2] = exl3_wmma_iu8_db_bank_free<0, 2, 1, 2>(fa0_1, fb[2], wacc[0][2]);
        wacc[1][2] = exl3_wmma_iu8_db_bank_free<1, 2, 1, 2>(fa1_1, fb[2], wacc[1][2]);
        wacc[0][3] = exl3_wmma_iu8_db_bank_free<0, 3, 1, 3>(fa0_1, fb[3], wacc[0][3]);
        wacc[1][3] = exl3_wmma_iu8_db_bank_free<1, 3, 1, 3>(fa1_1, fb[3], wacc[1][3]);
    };

    const int n_k32 = K / BK;
    uint4 a_pf;
    uint32_t d0, d1, d2, d3;
    if (n_k32 > 0) {
        issue_b_load(0, d0, d1, d2, d3);
        issue_a_load(0, a_pf);
        asm volatile("" ::: "memory");
        store_a_tile(0, a_pf);
        unpack_store_b_tile(0, d0, d1);
        cta_lds_barrier();

        for (int kb_idx = 0; kb_idx + 1 < n_k32; ++kb_idx) {
            const int cur = kb_idx & 1;
            const int nxt = cur ^ 1;
            // Phase 1: Issue global loads for nxt (trellis-first, before WMMA).
            issue_b_load(kb_idx + 1, d0, d1, d2, d3);
            issue_a_load(kb_idx + 1, a_pf);
            // TheRock #10885 barrier: prevent MachineSink from dragging loads/unpacks into WMMA block.
            asm volatile("" ::: "memory");
            // Phase 2: Pure cur IU8 WMMA compute phase (16 WMMAs/barrier, matches FP16 db_bm256!).
            compute_k32_tile(cur);
            asm volatile("" ::: "memory");
            // Phase 3: Unpack (shfl + sad_u8 + b32 pack) + LDS store for nxt.
            store_a_tile(nxt, a_pf);
            unpack_store_b_tile(nxt, d0, d1);
            cta_lds_barrier();
        }
        compute_k32_tile((n_k32 - 1) & 1);
        cta_lds_barrier();
    }

    // Epilogue: 4 passes of 64 rows each reusing smem.ep[64][128] (exact 32,768 B).
    const int col4 = lane_id << 2;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sw_sv0 = EXL3_MUL1_SW_U8_F32 * __low2float(s0);
    const float sw_sv1 = EXL3_MUL1_SW_U8_F32 * __high2float(s0);
    const float sw_sv2 = EXL3_MUL1_SW_U8_F32 * __low2float(s1);
    const float sw_sv3 = EXL3_MUL1_SW_U8_F32 * __high2float(s1);
    const int wm_half = warp_m >> 2;
    const int wm_loc  = warp_m & 3;
    const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N);

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_base = bm + mi * 128 + mh * 64;
            if (row_base >= M) break;
            if (wm_half == mh) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c = warp_n * 64 + ni * 16 + l16;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = wm_loc * 16 + wmma_acc_row(i, hi);
                        smem.ep[r][c] = wacc[mi][ni][i];
                    }
                }
            }
            cta_lds_barrier();

            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int ep_r = warp_id * 4 + rr;
                const int g_r  = row_base + ep_r;
                if (g_r < M) {
                    const int4 q = *reinterpret_cast<const int4*>(&smem.ep[ep_r][col4]);
                    const float rs_zw = static_cast<float>(__ldg(row_sum_xq + g_r)) * EXL3_MUL1_ZW_U8_F32;
                    float v0 = static_cast<float>(q.x) - rs_zw;
                    float v1 = static_cast<float>(q.y) - rs_zw;
                    float v2 = static_cast<float>(q.z) - rs_zw;
                    float v3 = static_cast<float>(q.w) - rs_zw;
                    wht128_warp_f32(v0, v1, v2, v3, lane_id);
                    const float sx = __ldg(s_x + g_r);
                    v0 *= sx * sw_sv0;
                    v1 *= sx * sw_sv1;
                    v2 *= sx * sw_sv2;
                    v3 *= sx * sw_sv3;
                    const size_t dst_off = static_cast<size_t>(g_r) * y_stride + bn + col4;
                    if constexpr (MULTI_OUT) {
                        if constexpr (OUT_BF16) {
                            if (y_f16 != nullptr) {
                                const uint2 o = make_uint2(
                                    static_cast<uint32_t>(exl3_f32_to_bf16_bits_rne(v0)) |
                                        (static_cast<uint32_t>(exl3_f32_to_bf16_bits_rne(v1)) << 16),
                                    static_cast<uint32_t>(exl3_f32_to_bf16_bits_rne(v2)) |
                                        (static_cast<uint32_t>(exl3_f32_to_bf16_bits_rne(v3)) << 16));
                                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_f16) + dst_off) = o;
                            }
                            if (y_f32 != nullptr) {
                                *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
                            }
                        } else {
                            if (y_f32 != nullptr) {
                                *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
                            }
                            if (y_f16 != nullptr) {
                                float c0 = v0, c1 = v1, c2 = v2, c3 = v3;
                                if constexpr (CLAMP_F16) {
                                    c0 = (c0 == c0) ? fminf(fmaxf(c0, -65504.0f), 65504.0f) : 0.0f;
                                    c1 = (c1 == c1) ? fminf(fmaxf(c1, -65504.0f), 65504.0f) : 0.0f;
                                    c2 = (c2 == c2) ? fminf(fmaxf(c2, -65504.0f), 65504.0f) : 0.0f;
                                    c3 = (c3 == c3) ? fminf(fmaxf(c3, -65504.0f), 65504.0f) : 0.0f;
                                }
                                const half2 h0 = __floats2half2_rn(c0, c1);
                                const half2 h1 = __floats2half2_rn(c2, c3);
                                *reinterpret_cast<uint2*>(y_f16 + dst_off) = make_uint2(
                                    *reinterpret_cast<const uint32_t*>(&h0),
                                    *reinterpret_cast<const uint32_t*>(&h1));
                            }
                        }
                    } else if constexpr (OUT_FP32) {
                        *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
                    } else {
                        const half2 h0 = __floats2half2_rn(v0, v1);
                        const half2 h1 = __floats2half2_rn(v2, v3);
                        *reinterpret_cast<uint2*>(y_f16 + dst_off) = make_uint2(
                            *reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1));
                    }
                }
            }
            if (!(mi == 1 && mh == 1) && (row_base + 64 < M)) cta_lds_barrier();
        }
    }
}

template <int K_BITS, bool OUT_FP32>
__global__ __launch_bounds__(512, 3)
void exl3_prefill_gemm_hip_mr_wht_iu8_bk32_kernel(
    const int8_t* __restrict__ x_q_i8,
    const float* __restrict__ s_x,
    const int32_t* __restrict__ row_sum_xq,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int M, int K, int N,
    int y_row_stride = 0
) {
    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    __shared__ Exl3MrWhtIu8Bm256Bk32Smem smem;
    exl3_mr_wht_iu8_bm256_bk32_body<K_BITS, false, OUT_FP32, false>(
        x_q_i8, s_x, row_sum_xq, trellis, svh, y_f32, y_f16,
        tile_m * 256, tile_n * 128, M, K, N, y_row_stride, smem);
}

template <int K_BITS, bool OUT_BF16, bool CLAMP_F16 = false>
__global__ __launch_bounds__(512, 3)
void exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_bk32_kernel(
    Exl3MrWhtMultiArgs args, int M, int K
) {
    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    if (tile_n >= args.blk128_off[args.count]) return;
    const int tile_m_eff = args.reverse_m ? (num_m - 1 - tile_m) : tile_m;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && tile_n >= args.blk128_off[i]) p = i;
    }
    __shared__ Exl3MrWhtIu8Bm256Bk32Smem smem;
    const int bn = (tile_n - args.blk128_off[p]) * 128;
    exl3_mr_wht_iu8_bm256_bk32_body<K_BITS, true, false, OUT_BF16, CLAMP_F16>(
        args.x_q[p], args.s_x[p], args.row_sum[p], args.trellis[p], args.svh[p],
        args.y_f32[p], args.y_f16[p], tile_m_eff * 256, bn, M, K, args.out_n[p],
        args.y_row_stride[p], smem);
}

template <bool OUT_BF16, bool CLAMP_F16 = false>
__global__ __launch_bounds__(512, 3)
void exl3_prefill_gemm_hip_mr_wht_iu8_multi_mixed_bm256_bk32_kernel(
    Exl3MrWhtMultiArgs args, int M, int K
) {
    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    if (tile_n >= args.blk128_off[args.count]) return;
    const int tile_m_eff = args.reverse_m ? (num_m - 1 - tile_m) : tile_m;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && tile_n >= args.blk128_off[i]) p = i;
    }
    __shared__ Exl3MrWhtIu8Bm256Bk32Smem smem;
    const int bn = (tile_n - args.blk128_off[p]) * 128;
    auto run = [&]<int B>() {
        exl3_mr_wht_iu8_bm256_bk32_body<B, true, false, OUT_BF16, CLAMP_F16>(
            args.x_q[p], args.s_x[p], args.row_sum[p], args.trellis[p], args.svh[p],
            args.y_f32[p], args.y_f16[p], tile_m_eff * 256, bn, M, K, args.out_n[p],
            args.y_row_stride[p], smem);
    };
    if (args.bits[p] == 4)      run.template operator()<4>();
    else if (args.bits[p] == 5) run.template operator()<5>();
    else if (args.bits[p] == 8) run.template operator()<8>();
}

struct alignas(16) Exl3MrWhtIu8Bm256Smem {
    union {
        struct {
            int8_t  A[2][256][64]; // 32 KiB
            uint8_t B[2][128][64]; // 16 KiB -> 48 KiB total (matches db_bm256, 2 CTAs/WGP = 8 w/S!)
        } gemm;
        int32_t ep[64][128];       // 32 KiB <= 48 KiB (0 extra LDS!)
    };
};
static_assert(sizeof(Exl3MrWhtIu8Bm256Smem) <= 49152,
              "Legacy BM=256 IU8 smem must stay <= 49,152 B");

// W46-EPI2: 64 KiB LDS (exact 2 CTAs/WGP on gfx1100 128 KiB/WGP LDS) so all 16 warps
// write and read a full 128x128 int32_t tile losslessly in 2 passes (mi = 0, 1) instead
// of 4 half-idle 64-row passes (epilogue barriers 7 -> 3, total 10 -> 6).
struct alignas(16) Exl3MrWhtIu8Bm256Epi2Smem {
    union {
        struct {
            int8_t  A[2][256][64]; // 32 KiB
            uint8_t B[2][128][64]; // 16 KiB -> 48 KiB total
        } gemm;
        int32_t ep[128][128];      // 64 KiB = exact 65,536 B (2 x 64 KiB == 128 KiB/WGP!)
    };
};
static_assert(sizeof(Exl3MrWhtIu8Bm256Epi2Smem) == 65536,
              "EPI2 BM=256 IU8 smem must stay == 65,536 B");

// Wave-84 Track E: Compact LDS layouts for non-hot W1 Direct-IU8 tiles (BM=128 & BM=64).
// BM=128 cuts LDS in half (64 KiB -> 32 KiB) via a 2-phase ep[64][128] epilogue (0 extra VRAM).
struct alignas(16) Exl3MrWhtIu8Bm128Smem {
    union {
        struct {
            int8_t  A[2][128][64]; // 16 KiB
            uint8_t B[2][128][64]; // 16 KiB -> 32 KiB total
        } gemm;
        int32_t ep[64][128];       // 32 KiB exact (2 phases for 128 rows)
    };
};
static_assert(sizeof(Exl3MrWhtIu8Bm128Smem) == 32768,
              "W84 BM=128 IU8 smem must stay == 32,768 B (4 CTAs/WGP LDS budget)");

// BM=64 uses 256 threads (8 warps) and 24 KiB LDS exact (5 CTAs/WGP LDS budget on 128 KiB/WGP!).
struct alignas(16) Exl3MrWhtIu8Bm64Smem {
    union {
        struct {
            int8_t  A[2][64][64];  // 8 KiB
            uint8_t B[2][128][64]; // 16 KiB -> 24 KiB total
        } gemm;
        int32_t ep[32][128];       // 16 KiB (2 phases for 64 rows, fits inside 24 KiB)
    };
};
static_assert(sizeof(Exl3MrWhtIu8Bm64Smem) == 24576,
              "W84 BM=64 IU8 smem must stay == 24,576 B (5 CTAs/WGP LDS budget)");

// Shared 512-thread BM=256, BN=128, BK=64 MR-WHT-I8 v2 body (single-GEMM & multi-3out/4out!).
//   - 16 warps = 8 nt_loc x 2 kt_loc -> only 2 trellis tiles/warp per BK=64 step (2x less B work vs BM=128!)
//   - Packed uint32_t ds_store_b32 (halves LDS store count vs v1 ds_store_b16!)
//   - TheRock #10885 split-barrier: Phase 1 loads -> Phase 2 pure 32x v_wmma_i32_16x16x16_iu8 -> Phase 3 unpack+store
//   - 0/64 #3582 4-bank collisions (v[0:63] / v[66:81] / v[83:98]) and 0 spills!
//   - No centering / no col_mean / no mean_y_mu: exact z_w cancellation via row_sum_xq[m].
// W56B P2 (L9b) adds I8_OUT: instead of FP16, the epilogue emits the proven 256 B MR-WHT-I8
// slot -- (q[128 int8] | f32 s | i32 row_sum) x 2 BK=64 groups -- straight into y_f16's own bytes.
// N * sizeof(half) == (N / 128) * 256 exactly, so it is in-place with zero extra VRAM, and it
// deletes the standalone exl3_mr_wht_quant_i8_only_kernel pass over the intermediate. I8_OUT
// defaults to false and every existing instantiation keeps it false, so all of them stay
// bit-identical (the arm is discarded by if constexpr before register allocation).
template <int K_BITS, bool MULTI_OUT, bool OUT_FP32, bool OUT_BF16 = false,
          bool INTERLEAVE = false, bool EPI2 = false,
          bool FUSE_RELU2_WHT = false,
          typename SmemT = Exl3MrWhtIu8Bm256Smem,
          bool I8_OUT = false,
          bool W89_OPT = false,
          bool CLAMP_F16 = false>
__device__ __forceinline__ void exl3_mr_wht_iu8_bm256_body(
    const int8_t* __restrict__ x_q_i8,
    const float* __restrict__ s_x,
    const int32_t* __restrict__ row_sum_xq,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int bm, int bn, int M, int K, int N,
    int y_row_stride,
    SmemT& smem,
    const half* __restrict__ w2_suh = nullptr,
    float clamp_scale = 0.0f
) {
    static_assert(K_BITS == 4 || K_BITS == 5 || K_BITS == 8, "MR-WHT-I8 supports K_BITS 4, 5, 8");
    // I8_OUT owns y_f16's bytes outright, so it is incompatible with every other output mode and
    // needs the EPI2 geometry (one warp == one full 128-col row, which is what makes the per-64-col
    // absmax a pure 16-lane shuffle reduction with no second pass and no cross-CTA communication).
    static_assert(!I8_OUT || (EPI2 && !MULTI_OUT && !OUT_FP32 && !OUT_BF16),
                  "I8_OUT requires the EPI2 single-output geometry");
    constexpr int BM = 256;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);
    using i8x16_t = exl3_i8x16_t;
    using i32x8_t = exl3_i32x8_t;

    if (bm >= M || bn >= N) return;

    const int tid      = threadIdx.x;  // 0..511
    const int warp_id  = tid >> 5;     // 0..15
    const int lane_id  = tid & 31;     // 0..31
    const int warp_m   = warp_id >> 1; // 0..7
    const int warp_n   = warp_id & 1;  // 0..1
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2; // 0..7
    const int tid_in_g = lane_id & 3;  // 0..3
    const int k_in8    = tid_in_g * 2; // 0, 2, 4, 6

    i32x8_t wacc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wacc[mi][ni] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    // 16 warps map 1:1 to 8 N-tiles x 2 K-tile parities (kt_loc=0 owns {0,2}, kt_loc=1 owns {1,3}).
    const int nt_loc = warp_id >> 1; // 0..7
    const int kt_loc = warp_id & 1;  // 0..1
    const int n_tiles_total = N >> 4;
    const int nt_base = bn >> 4;
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = reinterpret_cast<const uint32_t*>(trellis) +
                             static_cast<size_t>(kt_loc) * kt_stride_u32 +
                             static_cast<size_t>(nt_base + nt_loc) * TILE_U32;
    const BiasFreeLanePlan<K_BITS> bf_pl = make_biasfree_lane_plan<K_BITS>(lane_id);
#if EXL3_HAS_RAW_BUF_B32_B64
    const exl3_buf_rsrc_u32_t tp_rsrc = exl3_make_buf_rsrc_u32(tp_col);
    const uint32_t kt_step_b = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
    const uint32_t kt_step2_b = kt_step_b << 1;
    const uint32_t kt_step4_b = kt_step_b << 2;
#endif

    // A loader: 512 threads x 2 rows = 256 rows x 64 B per BK=64 step (4 threads x 16 B per row).
    const int r_a  = tid >> 2;  // 0..127
    const int c16  = tid & 3;   // 0..3
    const int c_a  = c16 << 4;  // 0, 16, 32, 48 bytes
    const int a_swz = exl3_mr_wht_swz_c16(r_a, c16);
    bool v_a[2];
    const int8_t* a_ptr[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gr = bm + mi * 128 + r_a;
        v_a[mi] = (gr < M);
        a_ptr[mi] = v_a[mi] ? (x_q_i8 + static_cast<size_t>(gr) * K + c_a) : x_q_i8;
    }

    // B LDS store layout (even lane packs {lane, lane^1} into 1 uint32_t ds_store_b32!):
    const int bn0 = nt_loc * 16 + group_id;
    const int bn1 = bn0 + 8;
    const int b_off[2] = {
        exl3_mr_wht_swz_c16(bn0, kt_loc) + k_in8,
        exl3_mr_wht_swz_c16(bn0, kt_loc + 2) + k_in8,
    };
    const bool even_lane = (lane_id & 1) == 0;

    auto issue_a_loads = [&](int kb_idx, uint4 a_pf[2]) {
        const size_t k_off = static_cast<size_t>(kb_idx) * BK;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            a_pf[mi] = v_a[mi]
                ? __ldg(reinterpret_cast<const uint4*>(a_ptr[mi] + k_off))
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_a_tile = [&](int buf, const uint4 a_pf[2]) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            *reinterpret_cast<uint4*>(&smem.gemm.A[buf][mi * 128 + r_a][a_swz]) = a_pf[mi];
        }
    };

    auto issue_b_loads = [&](int kb_idx, uint32_t d0[2], uint32_t d1[2], uint32_t d2[2], uint32_t d3[2]) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            d0[sub] = 0u; d1[sub] = 0u; d2[sub] = 0u; d3[sub] = 0u;
#if EXL3_HAS_RAW_BUF_B32_B64
            const uint32_t soff_b = static_cast<uint32_t>(kb_idx) * kt_step4_b + (sub ? kt_step2_b : 0u);
            exl3_bf_prefetch_1tile_rsrc<K_BITS>(tp_rsrc, soff_b, lane_id, bf_pl,
                                                d0[sub], d1[sub], d2[sub], d3[sub]);
#else
            const uint32_t* tp = tp_col + static_cast<size_t>(kb_idx * 4 + sub * 2) * kt_stride_u32;
            exl3_bf_prefetch_1tile<K_BITS>(tp, lane_id, bf_pl,
                                           d0[sub], d1[sub], d2[sub], d3[sub]);
#endif
        }
    };

    auto unpack_store_b_tile = [&](int buf, const uint32_t d0[2], const uint32_t d1[2]) {
        uint32_t u0[2];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t src_w = (K_BITS == 4) ? d0[sub]
                                 : ((K_BITS == 8) ? d1[sub] : exl3_bf5_send_word(d0[sub], d1[sub], lane_id));
            u0[sub] = __shfl_sync(0xFFFFFFFFu, src_w, (lane_id + 31) & 31);
        }
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint16_t p0, p1, p2, p3;
            exl3_mul1_decode_u8_1tile<K_BITS>(d0[sub], d1[sub], u0[sub], lane_id, bf_pl, p0, p1, p2, p3);
            const uint32_t u_p0 = static_cast<uint32_t>(p0);
            const uint32_t u_p1 = static_cast<uint32_t>(p1);
            const uint32_t u_p2 = static_cast<uint32_t>(p2);
            const uint32_t u_p3 = static_cast<uint32_t>(p3);
            const uint32_t q_p0 = __shfl_xor_sync(0xFFFFFFFFu, u_p0, 1);
            const uint32_t q_p1 = __shfl_xor_sync(0xFFFFFFFFu, u_p1, 1);
            const uint32_t q_p2 = __shfl_xor_sync(0xFFFFFFFFu, u_p2, 1);
            const uint32_t q_p3 = __shfl_xor_sync(0xFFFFFFFFu, u_p3, 1);
            if (even_lane) {
                const int bo = b_off[sub];
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][bo])     = u_p0 | (q_p0 << 16);
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][bo])     = u_p1 | (q_p1 << 16);
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][bo + 8]) = u_p2 | (q_p2 << 16);
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][bo + 8]) = u_p3 | (q_p3 << 16);
            }
        }
    };

    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;
    const int a_ks_off[4] = {
        exl3_mr_wht_swz_c16(l16, 0),
        exl3_mr_wht_swz_c16(l16, 1),
        exl3_mr_wht_swz_c16(l16, 2),
        exl3_mr_wht_swz_c16(l16, 3),
    };

    const int n_k64 = K / BK;
    uint4 a_pf[2];
    uint32_t d0[2], d1[2], d2[2], d3[2];

    auto compute_k64_tile_stage = [&]<bool STAGE>(int cur, int nxt) {
        i8x16_t fa0[2], fa1[2];
#if defined(NEFON_DISABLE_IU8_WMMA_BANK_COLOR)
        // W53A (PR #105 `pr105off` schedule, +4.7% measured with the UNPINNED builtin WMMA): 2-slot B
        // ping-pong holds 8 VGPRs instead of the 16 a live fb[0..3] needs, and issues each ds_load_b128
        // one WMMA pair ahead of its consumer, so the first v_wmma no longer waits on
        // lgkmcnt(0) for all four B fragments. Operand values, accumulator targets and
        // WMMA issue order are all unchanged -> 0-ULP bit-exact.
        i8x16_t fb0, fb1;
#else
        // Pinned IU8 WMMA (default): PR #105 bank-colored schedule needs four distinct pinned B
        // windows (0 v_mov). W54A census (gfx1100, exact nefon_core flags): the shared-body kernels
        // compile to 129-134 VGPR with fb[4] vs 133-138 with the 2-slot ping-pong under pinning
        // (both 0 spills, 2 CTAs/WGP), so the ping-pong is used only with the unpinned builtin.
        i8x16_t fb[4];
#endif
        if constexpr (W89_OPT) {
            // Wave-89 Track 2: TRUE 0-copy bank-colored alternating A/B ring:
            //   A_SLOT 0: v[66:73], A_SLOT 1: v[74:81], A_SLOT 2: v[118:125] (all %4 == 2 -> bank 2)
            //   B_SLOT 0..3: v[83:98] (ks=0,2), B_SLOT 4..7: v[99:114] (ks=1,3) (all %4 == 3 -> bank 3)
            // LLVM allocates ds_load_b128 directly into the next disjoint bank-colored slot ->
            // kills staging v_dual_mov_b32 copies while keeping native SIInsertWaitcnts tracking!
            // Operand values, accumulator targets, and WMMA issue order are 100% unchanged -> 0-ULP.
#if !defined(NEFON_DISABLE_IU8_WMMA_BANK_COLOR)
            i8x16_t fa0_r[3], fa1_r[3];
            i8x16_t fb_r[2][4];
            fa0_r[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][ar0][a_ks_off[0]]);
            fa1_r[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][128 + ar0][a_ks_off[0]]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                fb_r[0][ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][a_ks_off[0]]);
            }
            auto run_ks_w89 = [&]<int KS>() {
                constexpr int A_CUR = KS % 3;
                constexpr int B_CUR = KS & 1;
                constexpr int B_OFF = B_CUR ? 4 : 0;
                if constexpr (KS + 1 < 4) {
                    constexpr int A_NXT = (KS + 1) % 3;
                    constexpr int B_NXT = (KS + 1) & 1;
                    const int nswz = a_ks_off[KS + 1];
                    fa0_r[A_NXT] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][ar0][nswz]);
                    fa1_r[A_NXT] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][128 + ar0][nswz]);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        fb_r[B_NXT][ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][nswz]);
                    }
                }
                wacc[0][0] = exl3_wmma_iu8_db_bank_free<0, 0, A_CUR, B_OFF + 0>(fa0_r[A_CUR], fb_r[B_CUR][0], wacc[0][0]);
                wacc[1][0] = exl3_wmma_iu8_db_bank_free<1, 0, A_CUR, B_OFF + 0>(fa1_r[A_CUR], fb_r[B_CUR][0], wacc[1][0]);
                wacc[0][1] = exl3_wmma_iu8_db_bank_free<0, 1, A_CUR, B_OFF + 1>(fa0_r[A_CUR], fb_r[B_CUR][1], wacc[0][1]);
                wacc[1][1] = exl3_wmma_iu8_db_bank_free<1, 1, A_CUR, B_OFF + 1>(fa1_r[A_CUR], fb_r[B_CUR][1], wacc[1][1]);
                wacc[0][2] = exl3_wmma_iu8_db_bank_free<0, 2, A_CUR, B_OFF + 2>(fa0_r[A_CUR], fb_r[B_CUR][2], wacc[0][2]);
                wacc[1][2] = exl3_wmma_iu8_db_bank_free<1, 2, A_CUR, B_OFF + 2>(fa1_r[A_CUR], fb_r[B_CUR][2], wacc[1][2]);
                wacc[0][3] = exl3_wmma_iu8_db_bank_free<0, 3, A_CUR, B_OFF + 3>(fa0_r[A_CUR], fb_r[B_CUR][3], wacc[0][3]);
                wacc[1][3] = exl3_wmma_iu8_db_bank_free<1, 3, A_CUR, B_OFF + 3>(fa1_r[A_CUR], fb_r[B_CUR][3], wacc[1][3]);
                if constexpr (STAGE && KS == 2) {
                    asm volatile("" ::: "memory");
                    store_a_tile(nxt, a_pf);
                    unpack_store_b_tile(nxt, d0, d1);
                }
            };
            run_ks_w89.template operator()<0>();
            run_ks_w89.template operator()<1>();
            run_ks_w89.template operator()<2>();
            run_ks_w89.template operator()<3>();
#else
            fa0[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][ar0][a_ks_off[0]]);
            fa1[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][128 + ar0][a_ks_off[0]]);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int swz = a_ks_off[ks];
                if (ks + 1 < 4) {
                    const int nxt_a = (ks + 1) & 1;
                    const int nswz = a_ks_off[ks + 1];
                    fa0[nxt_a] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][ar0][nswz]);
                    fa1[nxt_a] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][128 + ar0][nswz]);
                }
                const auto ld_b = [&](int ni) {
                    return *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][swz]);
                };
                const int a_slot = ks & 1;
                fb0 = ld_b(0);
                fb1 = ld_b(1);
                wacc[0][0] = exl3_wmma_iu8_db_bank_free<0, 0, 0, 0>(fa0[a_slot], fb0, wacc[0][0]);
                wacc[1][0] = exl3_wmma_iu8_db_bank_free<1, 0, 0, 0>(fa1[a_slot], fb0, wacc[1][0]);
                fb0 = ld_b(2);
                wacc[0][1] = exl3_wmma_iu8_db_bank_free<0, 1, 0, 1>(fa0[a_slot], fb1, wacc[0][1]);
                wacc[1][1] = exl3_wmma_iu8_db_bank_free<1, 1, 0, 1>(fa1[a_slot], fb1, wacc[1][1]);
                fb1 = ld_b(3);
                wacc[0][2] = exl3_wmma_iu8_db_bank_free<0, 2, 0, 0>(fa0[a_slot], fb0, wacc[0][2]);
                wacc[1][2] = exl3_wmma_iu8_db_bank_free<1, 2, 0, 0>(fa1[a_slot], fb0, wacc[1][2]);
                wacc[0][3] = exl3_wmma_iu8_db_bank_free<0, 3, 0, 1>(fa0[a_slot], fb1, wacc[0][3]);
                wacc[1][3] = exl3_wmma_iu8_db_bank_free<1, 3, 0, 1>(fa1[a_slot], fb1, wacc[1][3]);
                if constexpr (STAGE) {
                    if (ks == 2) {
                        asm volatile("" ::: "memory");
                        store_a_tile(nxt, a_pf);
                        unpack_store_b_tile(nxt, d0, d1);
                    }
                }
            }
#endif
        } else {
        fa0[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][ar0][a_ks_off[0]]);
        fa1[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][128 + ar0][a_ks_off[0]]);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int swz = a_ks_off[ks];
#if !defined(NEFON_DISABLE_IU8_WMMA_BANK_COLOR)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                fb[ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][swz]);
            }
#endif
            if (ks + 1 < 4) {
                const int nxt_a = (ks + 1) & 1;
                const int nswz = a_ks_off[ks + 1];
                fa0[nxt_a] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][ar0][nswz]);
                fa1[nxt_a] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][128 + ar0][nswz]);
            }
            auto run_ks = [&]<int KS>() {
                constexpr int A_SLOT = KS & 1;
#if defined(NEFON_DISABLE_IU8_WMMA_BANK_COLOR)
                const auto ld_b = [&](int ni) {
                    return *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][swz]);
                };
                fb0 = ld_b(0);
                fb1 = ld_b(1);
                wacc[0][0] = exl3_wmma_iu8_db_bank_free<0, 0, A_SLOT, 0>(fa0[A_SLOT], fb0, wacc[0][0]);
                wacc[1][0] = exl3_wmma_iu8_db_bank_free<1, 0, A_SLOT, 0>(fa1[A_SLOT], fb0, wacc[1][0]);
                fb0 = ld_b(2);
                wacc[0][1] = exl3_wmma_iu8_db_bank_free<0, 1, A_SLOT, 1>(fa0[A_SLOT], fb1, wacc[0][1]);
                wacc[1][1] = exl3_wmma_iu8_db_bank_free<1, 1, A_SLOT, 1>(fa1[A_SLOT], fb1, wacc[1][1]);
                fb1 = ld_b(3);
                wacc[0][2] = exl3_wmma_iu8_db_bank_free<0, 2, A_SLOT, 0>(fa0[A_SLOT], fb0, wacc[0][2]);
                wacc[1][2] = exl3_wmma_iu8_db_bank_free<1, 2, A_SLOT, 0>(fa1[A_SLOT], fb0, wacc[1][2]);
                wacc[0][3] = exl3_wmma_iu8_db_bank_free<0, 3, A_SLOT, 1>(fa0[A_SLOT], fb1, wacc[0][3]);
                wacc[1][3] = exl3_wmma_iu8_db_bank_free<1, 3, A_SLOT, 1>(fa1[A_SLOT], fb1, wacc[1][3]);
#else
                wacc[0][0] = exl3_wmma_iu8_db_bank_free<0, 0, A_SLOT, 0>(fa0[A_SLOT], fb[0], wacc[0][0]);
                wacc[1][0] = exl3_wmma_iu8_db_bank_free<1, 0, A_SLOT, 0>(fa1[A_SLOT], fb[0], wacc[1][0]);
                wacc[0][1] = exl3_wmma_iu8_db_bank_free<0, 1, A_SLOT, 1>(fa0[A_SLOT], fb[1], wacc[0][1]);
                wacc[1][1] = exl3_wmma_iu8_db_bank_free<1, 1, A_SLOT, 1>(fa1[A_SLOT], fb[1], wacc[1][1]);
                wacc[0][2] = exl3_wmma_iu8_db_bank_free<0, 2, A_SLOT, 2>(fa0[A_SLOT], fb[2], wacc[0][2]);
                wacc[1][2] = exl3_wmma_iu8_db_bank_free<1, 2, A_SLOT, 2>(fa1[A_SLOT], fb[2], wacc[1][2]);
                wacc[0][3] = exl3_wmma_iu8_db_bank_free<0, 3, A_SLOT, 3>(fa0[A_SLOT], fb[3], wacc[0][3]);
                wacc[1][3] = exl3_wmma_iu8_db_bank_free<1, 3, A_SLOT, 3>(fa1[A_SLOT], fb[3], wacc[1][3]);
#endif
            };
            if (ks == 0) run_ks.template operator()<0>();
            else if (ks == 1) run_ks.template operator()<1>();
            else if (ks == 2) run_ks.template operator()<2>();
            else run_ks.template operator()<3>();
            if constexpr (STAGE) {
                if (ks == 2) {
                    // W45-1 (Astra #8 §1): B[cur] for ks==2 is dead and B[cur] for ks==3
                    // is loaded after staging so fb[0..3] regs are freed before unpack.
                    // Writes land strictly in nxt = cur^1; cta_lds_barrier() stays after ks==3.
                    asm volatile("" ::: "memory");
                    store_a_tile(nxt, a_pf);
                    unpack_store_b_tile(nxt, d0, d1);
                }
            }
        }
        }
    };

    if (n_k64 > 0) {
        issue_b_loads(0, d0, d1, d2, d3);
        issue_a_loads(0, a_pf);
        asm volatile("" ::: "memory");
        store_a_tile(0, a_pf);
        unpack_store_b_tile(0, d0, d1);
        cta_lds_barrier();

        for (int kb_idx = 0; kb_idx + 1 < n_k64; ++kb_idx) {
            const int cur = kb_idx & 1;
            const int nxt = cur ^ 1;
            // Phase 1: Issue ALL global loads for nxt (trellis-first, before WMMA).
            issue_b_loads(kb_idx + 1, d0, d1, d2, d3);
            issue_a_loads(kb_idx + 1, a_pf);
            // TheRock #10885 barrier: prevent MachineSink from dragging loads/unpacks into WMMA block.
            asm volatile("" ::: "memory");
            if constexpr (INTERLEAVE) {
                // Phase 2+3 interleaved: ks=0..2 -> store_a(nxt)+unpack_store_b(nxt) -> ks=3 -> barrier.
                compute_k64_tile_stage.template operator()<true>(cur, nxt);
            } else {
                // Legacy Phase 2: Pure cur IU8 WMMA compute phase (global loads fly behind 32 WMMAs!).
                compute_k64_tile_stage.template operator()<false>(cur, nxt);
                asm volatile("" ::: "memory");
                // Legacy Phase 3: Unpack (shfl + sad_u8 + b32 pack) + LDS store for nxt.
                store_a_tile(nxt, a_pf);
                unpack_store_b_tile(nxt, d0, d1);
            }
            cta_lds_barrier();
        }
        compute_k64_tile_stage.template operator()<false>((n_k64 - 1) & 1, 0);
        cta_lds_barrier();
    }

    // Epilogue: 4 passes of 64 rows each reusing smem.ep[64][128] (32 KiB <= 48 KiB).
    // ar0 = warp_m*16 + l16 -> mi=0 owns rows [0..127], mi=1 owns rows [128..255] (matches db_bm256!).
    const int col4 = lane_id << 2;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sw_sv0 = EXL3_MUL1_SW_U8_F32 * __low2float(s0);
    const float sw_sv1 = EXL3_MUL1_SW_U8_F32 * __high2float(s0);
    const float sw_sv2 = EXL3_MUL1_SW_U8_F32 * __low2float(s1);
    const float sw_sv3 = EXL3_MUL1_SW_U8_F32 * __high2float(s1);
    float u0 = 1.0f, u1 = 1.0f, u2 = 1.0f, u3 = 1.0f;
    float tanh_exp_scale = 0.0f;
    if constexpr (FUSE_RELU2_WHT) {
        tanh_exp_scale = exl3_tanh_exp_scale(clamp_scale);
        const uint2 uv = __ldg(reinterpret_cast<const uint2*>(w2_suh + bn + col4));
        const half2 uh0 = *reinterpret_cast<const half2*>(&uv.x);
        const half2 uh1 = *reinterpret_cast<const half2*>(&uv.y);
        u0 = __low2float(uh0); u1 = __high2float(uh0);
        u2 = __low2float(uh1); u3 = __high2float(uh1);
    }
    const int wm_half = warp_m >> 2; // 0 or 1
    const int wm_loc  = warp_m & 3;  // 0..3
    const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N);

    auto emit_ep_row = [&](int row_base, int ep_r) {
        const int g_r = row_base + ep_r;
        if (g_r < M) {
            const int4 q = *reinterpret_cast<const int4*>(&smem.ep[ep_r][col4]);
            const float rs_zw = static_cast<float>(__ldg(row_sum_xq + g_r)) * EXL3_MUL1_ZW_U8_F32;
            float v0 = static_cast<float>(q.x) - rs_zw;
            float v1 = static_cast<float>(q.y) - rs_zw;
            float v2 = static_cast<float>(q.z) - rs_zw;
            float v3 = static_cast<float>(q.w) - rs_zw;
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            const float sx = __ldg(s_x + g_r);
            v0 *= sx * sw_sv0;
            v1 *= sx * sw_sv1;
            v2 *= sx * sw_sv2;
            v3 *= sx * sw_sv3;
            if constexpr (FUSE_RELU2_WHT) {
                v0 = exl3_clamped_relu2_f32(v0, clamp_scale, tanh_exp_scale) * u0;
                v1 = exl3_clamped_relu2_f32(v1, clamp_scale, tanh_exp_scale) * u1;
                v2 = exl3_clamped_relu2_f32(v2, clamp_scale, tanh_exp_scale) * u2;
                v3 = exl3_clamped_relu2_f32(v3, clamp_scale, tanh_exp_scale) * u3;
                wht128_warp_f32(v0, v1, v2, v3, lane_id);
            }
            const size_t dst_off = static_cast<size_t>(g_r) * y_stride + bn + col4;
            if constexpr (MULTI_OUT) {
                if constexpr (OUT_BF16) {
                    if (y_f16 != nullptr) {
                        const uint2 o = make_uint2(
                            static_cast<uint32_t>(exl3_f32_to_bf16_bits_rne(v0)) |
                                (static_cast<uint32_t>(exl3_f32_to_bf16_bits_rne(v1)) << 16),
                            static_cast<uint32_t>(exl3_f32_to_bf16_bits_rne(v2)) |
                                (static_cast<uint32_t>(exl3_f32_to_bf16_bits_rne(v3)) << 16));
                        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_f16) + dst_off) = o;
                    }
                    if (y_f32 != nullptr) {
                        *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
                    }
                } else {
                    if (y_f32 != nullptr) {
                        *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
                    }
                    if (y_f16 != nullptr) {
                        float c0 = v0, c1 = v1, c2 = v2, c3 = v3;
                        if constexpr (CLAMP_F16) {
                            c0 = (c0 == c0) ? fminf(fmaxf(c0, -65504.0f), 65504.0f) : 0.0f;
                            c1 = (c1 == c1) ? fminf(fmaxf(c1, -65504.0f), 65504.0f) : 0.0f;
                            c2 = (c2 == c2) ? fminf(fmaxf(c2, -65504.0f), 65504.0f) : 0.0f;
                            c3 = (c3 == c3) ? fminf(fmaxf(c3, -65504.0f), 65504.0f) : 0.0f;
                        }
                        const half2 h0 = __floats2half2_rn(c0, c1);
                        const half2 h1 = __floats2half2_rn(c2, c3);
                        *reinterpret_cast<uint2*>(y_f16 + dst_off) = make_uint2(
                            *reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1));
                    }
                }
            } else if constexpr (OUT_FP32) {
                *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
            } else if constexpr (I8_OUT) {
                // Per-64-col INT8, byte-identical to launch_exl3_moe_w1_iu8_bm256()'s epilogue so
                // the same PER_KB consumer logic reads it. Lanes 0..15 cover cols bn+0..63 and
                // lanes 16..31 cols bn+64..127, i.e. each 16-lane group is exactly one BK=64 block,
                // so absmax and row_sum are 4-step butterfly shuffles over that group alone.
                float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                }
                const float inv_s = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
                const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
                const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
                const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
                int32_t rsum = q0 + q1 + q2 + q3;
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
                }
                // y_stride halves == y_stride / 128 slots of 256 B; bn is a multiple of BN = 128.
                uint8_t* slot = reinterpret_cast<uint8_t*>(y_f16) +
                                static_cast<size_t>(g_r) * y_stride * 2ULL +
                                (static_cast<size_t>(bn) >> 7) * 256ULL;
                *reinterpret_cast<uint32_t*>(slot + col4) =
                    (static_cast<uint32_t>(q0) & 0xFFu) |
                    ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                    ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                    ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
                if ((lane_id & 15) == 0) {
                    uint8_t* meta = slot + 128 + (static_cast<size_t>(lane_id >> 4) << 3);
                    *reinterpret_cast<float*>(meta)       = mx * (1.0f / 127.0f);
                    *reinterpret_cast<int32_t*>(meta + 4) = rsum;
                }
            } else {
                const half2 h0 = __floats2half2_rn(v0, v1);
                const half2 h1 = __floats2half2_rn(v2, v3);
                *reinterpret_cast<uint2*>(y_f16 + dst_off) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1));
            }
        }
    };

    if constexpr (EPI2) {
        // W46-EPI2: 2 full-width 128-row passes (all 16 warps active on store + read; 0-ULP).
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int row_base = bm + mi * 128;
            if (row_base >= M) break;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = warp_n * 64 + ni * 16 + l16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = warp_m * 16 + wmma_acc_row(i, hi);
                    smem.ep[r][c] = wacc[mi][ni][i];
                }
            }
            cta_lds_barrier();

            #pragma unroll (FUSE_RELU2_WHT ? 1 : (W89_OPT ? 2 : 8))
            for (int rr = 0; rr < 8; ++rr) {
                emit_ep_row(row_base, warp_id * 8 + rr);
            }
            if (mi == 0 && (row_base + 128 < M)) cta_lds_barrier();
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int row_base = bm + mi * 128 + mh * 64;
                if (row_base >= M) break;
                if (wm_half == mh) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int c = warp_n * 64 + ni * 16 + l16;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int r = wm_loc * 16 + wmma_acc_row(i, hi);
                            smem.ep[r][c] = wacc[mi][ni][i];
                        }
                    }
                }
                cta_lds_barrier();

                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    emit_ep_row(row_base, warp_id * 4 + rr);
                }
                if (!(mi == 1 && mh == 1) && (row_base + 64 < M)) cta_lds_barrier();
            }
        }
    }
}

__device__ __forceinline__ void exl3_mr_wht_grouped_tile(int& tile_m, int& tile_n) {
    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    tile_m = first_m + (in_group % cur_gm);
    tile_n = in_group / cur_gm;
}

template <int K_BITS, bool OUT_FP32, bool INTERLEAVE = false, bool EPI2 = false, bool W89_OPT = false>
__global__ __launch_bounds__(512, 2)
void exl3_prefill_gemm_hip_mr_wht_iu8_kernel(
    const int8_t* __restrict__ x_q_i8,
    const float* __restrict__ s_x,
    const int32_t* __restrict__ row_sum_xq,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int M, int K, int N,
    int y_row_stride = 0
) {
    int tile_m, tile_n;
    exl3_mr_wht_grouped_tile(tile_m, tile_n);
    using SmemT = std::conditional_t<EPI2, Exl3MrWhtIu8Bm256Epi2Smem, Exl3MrWhtIu8Bm256Smem>;
    __shared__ SmemT smem;
    exl3_mr_wht_iu8_bm256_body<K_BITS, false, OUT_FP32, false, INTERLEAVE, EPI2,
                               false, SmemT, false, W89_OPT>(
        x_q_i8, s_x, row_sum_xq, trellis, svh, y_f32, y_f16,
        tile_m * 256, tile_n * 128, M, K, N, y_row_stride, smem);
}

// Wave-80 P1-E1: Zero-repack PER_KB consumer for NEFON_SHEXP_FUSED_I8_EPI=1.
// Consumes the 256 B per-128-col MR-WHT-I8 slot grid emitted in-place by
// exl3_mr_wht_iu8_bm256_clamped_relu2_wht128<B, IL, I8_OUT=true> with 0 scratch and 0 extra quant pass:
//   slot(r, kb128) = a1_slot_grid + r * (K * 2) + kb128 * 256
//   slot[0..63] = q0, slot[64..127] = q1, slot[128..135] = (s0, rsum0), slot[136..143] = (s1, rsum1).
// Uses 1024 threads (32 waves = 16 warp_m x 2 warp_n, STRIPS=1, SUB=1 B tile/wave) over the 64 KiB
// Exl3MrWhtIu8Bm256Epi2Smem (1 CTA/WGP = 8 waves/SIMD = 100% WGP occupancy, 0 spills).
template <int K_BITS, bool OUT_FP32, bool INTERLEAVE = false>
__device__ __forceinline__ void exl3_mr_wht_iu8_bm256_per_kb_body(
    const uint8_t* __restrict__ a1_slot_grid,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int bm, int bn, int M, int K, int N,
    int y_row_stride,
    Exl3MrWhtIu8Bm256Epi2Smem& smem
) {
    static_assert(K_BITS == 4 || K_BITS == 5 || K_BITS == 8, "PER_KB MR-WHT-I8 supports K_BITS 4, 5, 8");
    constexpr int BK = 64;
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);
    using i8x16_t = exl3_i8x16_t;
    using i32x8_t = exl3_i32x8_t;

    if (bm >= M || bn >= N) return;

    const int tid      = static_cast<int>(threadIdx.x); // 0..1023
    const int warp_id  = tid >> 5;                      // 0..31
    const int lane_id  = tid & 31;                      // 0..31
    const int warp_m   = warp_id >> 1;                  // 0..15
    const int warp_n   = warp_id & 1;                   // 0..1
    const int mi_c     = warp_m >> 3;                   // 0 (rows 0..127) | 1 (rows 128..255)
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2;                  // 0..7
    const int tid_in_g = lane_id & 3;                   // 0..3
    const int k_in8    = tid_in_g * 2;

    i32x8_t wacc[4];
    float facc[4][8];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        wacc[ni] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[ni][i] = 0.0f;
    }

    // 32 waves map 1:1 to 8 N-tiles x 4 K-tiles (SUB = 1 trellis tile/wave per BK=64 step).
    const int nt_loc = warp_id >> 2;                    // 0..7
    const int kt_loc = warp_id & 3;                     // 0..3
    const int n_tiles_total = N >> 4;
    const int nt_base = bn >> 4;
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = reinterpret_cast<const uint32_t*>(trellis) +
                             static_cast<size_t>(kt_loc) * kt_stride_u32 +
                             static_cast<size_t>(nt_base + nt_loc) * TILE_U32;
    const BiasFreeLanePlan<K_BITS> bf_pl = make_biasfree_lane_plan<K_BITS>(lane_id);
#if EXL3_HAS_RAW_BUF_B32_B64
    const exl3_buf_rsrc_u32_t tp_rsrc = exl3_make_buf_rsrc_u32(tp_col);
    const uint32_t kt_step_b  = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
    const uint32_t kt_step4_b = kt_step_b << 2;
#endif

    // A loader: 1024 threads x 16 B = 256 rows x 64 B in 1 coalesced pass.
    const size_t row_stride_b = static_cast<size_t>(K) * 2ULL;
    const int r_a   = tid >> 2;                         // 0..255
    const int c16   = tid & 3;                          // 0..3
    const int c_a   = c16 << 4;                         // 0, 16, 32, 48
    const int a_swz = exl3_mr_wht_swz_c16(r_a, c16);
    const int gr_a  = bm + r_a;
    const bool v_a  = (gr_a < M);
    const uint8_t* a_row_ptr = v_a ? (a1_slot_grid + static_cast<size_t>(gr_a) * row_stride_b + c_a)
                                   : a1_slot_grid;

    const int bn0 = nt_loc * 16 + group_id;
    const int bn1 = bn0 + 8;
    const int b_off = exl3_mr_wht_swz_c16(bn0, kt_loc) + k_in8;
    const bool even_lane = (lane_id & 1) == 0;

    auto issue_a_load = [&](int kb_idx, uint4& a_pf) {
        const size_t k_off = (static_cast<size_t>(kb_idx >> 1) << 8) +
                             (static_cast<size_t>(kb_idx & 1) << 6);
        a_pf = v_a ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr + k_off))
                   : make_uint4(0u, 0u, 0u, 0u);
    };

    auto store_a_tile = [&](int buf, const uint4& a_pf) {
        *reinterpret_cast<uint4*>(&smem.gemm.A[buf][r_a][a_swz]) = a_pf;
    };

    auto issue_b_load = [&](int kb_idx, uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        d0 = 0u; d1 = 0u; d2 = 0u; d3 = 0u;
#if EXL3_HAS_RAW_BUF_B32_B64
        const uint32_t soff_b = static_cast<uint32_t>(kb_idx) * kt_step4_b;
        exl3_bf_prefetch_1tile_rsrc<K_BITS>(tp_rsrc, soff_b, lane_id, bf_pl, d0, d1, d2, d3);
#else
        const uint32_t* tp = tp_col + static_cast<size_t>(kb_idx * 4) * kt_stride_u32;
        exl3_bf_prefetch_1tile<K_BITS>(tp, lane_id, bf_pl, d0, d1, d2, d3);
#endif
    };

    auto unpack_store_b_tile = [&](int buf, uint32_t d0, uint32_t d1) {
        const uint32_t src_w = (K_BITS == 4) ? d0
                             : ((K_BITS == 8) ? d1 : exl3_bf5_send_word(d0, d1, lane_id));
        const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, src_w, (lane_id + 31) & 31);
        uint16_t p0, p1, p2, p3;
        exl3_mul1_decode_u8_1tile<K_BITS>(d0, d1, u0, lane_id, bf_pl, p0, p1, p2, p3);
        const uint32_t u_p0 = static_cast<uint32_t>(p0);
        const uint32_t u_p1 = static_cast<uint32_t>(p1);
        const uint32_t u_p2 = static_cast<uint32_t>(p2);
        const uint32_t u_p3 = static_cast<uint32_t>(p3);
        const uint32_t q_p0 = __shfl_xor_sync(0xFFFFFFFFu, u_p0, 1);
        const uint32_t q_p1 = __shfl_xor_sync(0xFFFFFFFFu, u_p1, 1);
        const uint32_t q_p2 = __shfl_xor_sync(0xFFFFFFFFu, u_p2, 1);
        const uint32_t q_p3 = __shfl_xor_sync(0xFFFFFFFFu, u_p3, 1);
        if (even_lane) {
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_off])     = u_p0 | (q_p0 << 16);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_off])     = u_p1 | (q_p1 << 16);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][b_off + 8]) = u_p2 | (q_p2 << 16);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][b_off + 8]) = u_p3 | (q_p3 << 16);
        }
    };

    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;
    const int a_ks_off[4] = {
        exl3_mr_wht_swz_c16(l16, 0),
        exl3_mr_wht_swz_c16(l16, 1),
        exl3_mr_wht_swz_c16(l16, 2),
        exl3_mr_wht_swz_c16(l16, 3),
    };

    auto flush_k64 = [&](int kb_idx) {
        const size_t meta_off = (static_cast<size_t>(kb_idx >> 1) << 8) + 128ULL +
                                (static_cast<size_t>(kb_idx & 1) << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gr_i = bm + warp_m * 16 + 2 * i + hi;
            const uint8_t* mp = a1_slot_grid +
                                static_cast<size_t>((gr_i < M) ? gr_i : (M - 1)) * row_stride_b +
                                meta_off;
            const float   sxi = __ldg(reinterpret_cast<const float*>(mp));
            const int32_t rsi = __ldg(reinterpret_cast<const int32_t*>(mp + 4));
            const float   corr = sxi * (EXL3_MUL1_ZW_U8_F32 * static_cast<float>(rsi));
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                facc[ni][i] = fmaf(sxi, static_cast<float>(wacc[ni][i]), facc[ni][i] - corr);
                wacc[ni][i] = 0;
            }
        }
    };

    const int n_k64 = K / BK;
    uint4 a_pf;
    uint32_t d0, d1, d2, d3;

    auto compute_k64_tile_stage = [&]<bool STAGE>(int cur, int nxt) {
        i8x16_t fa[2];
#if defined(NEFON_DISABLE_IU8_WMMA_BANK_COLOR)
        i8x16_t fb0, fb1;
#else
        i8x16_t fb[4];
#endif
        fa[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][ar0][a_ks_off[0]]);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int swz = a_ks_off[ks];
#if !defined(NEFON_DISABLE_IU8_WMMA_BANK_COLOR)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                fb[ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][swz]);
            }
#endif
            if (ks + 1 < 4) {
                fa[(ks + 1) & 1] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][ar0][a_ks_off[ks + 1]]);
            }
            auto run_ks = [&]<int KS>() {
                constexpr int A_SLOT = KS & 1;
#if defined(NEFON_DISABLE_IU8_WMMA_BANK_COLOR)
                const auto ld_b = [&](int ni) {
                    return *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][swz]);
                };
                fb0 = ld_b(0);
                fb1 = ld_b(1);
                wacc[0] = exl3_wmma_iu8_db_bank_free<0, 0, A_SLOT, 0>(fa[A_SLOT], fb0, wacc[0]);
                fb0 = ld_b(2);
                wacc[1] = exl3_wmma_iu8_db_bank_free<0, 1, A_SLOT, 1>(fa[A_SLOT], fb1, wacc[1]);
                fb1 = ld_b(3);
                wacc[2] = exl3_wmma_iu8_db_bank_free<0, 2, A_SLOT, 0>(fa[A_SLOT], fb0, wacc[2]);
                wacc[3] = exl3_wmma_iu8_db_bank_free<0, 3, A_SLOT, 1>(fa[A_SLOT], fb1, wacc[3]);
#else
                wacc[0] = exl3_wmma_iu8_db_bank_free<0, 0, A_SLOT, 0>(fa[A_SLOT], fb[0], wacc[0]);
                wacc[1] = exl3_wmma_iu8_db_bank_free<0, 1, A_SLOT, 1>(fa[A_SLOT], fb[1], wacc[1]);
                wacc[2] = exl3_wmma_iu8_db_bank_free<0, 2, A_SLOT, 2>(fa[A_SLOT], fb[2], wacc[2]);
                wacc[3] = exl3_wmma_iu8_db_bank_free<0, 3, A_SLOT, 3>(fa[A_SLOT], fb[3], wacc[3]);
#endif
            };
            if (ks == 0) run_ks.template operator()<0>();
            else if (ks == 1) run_ks.template operator()<1>();
            else if (ks == 2) run_ks.template operator()<2>();
            else run_ks.template operator()<3>();
            if constexpr (STAGE) {
                if (ks == 2) {
                    asm volatile("" ::: "memory");
                    store_a_tile(nxt, a_pf);
                    unpack_store_b_tile(nxt, d0, d1);
                }
            }
        }
    };

    if (n_k64 > 0) {
        issue_b_load(0, d0, d1, d2, d3);
        issue_a_load(0, a_pf);
        asm volatile("" ::: "memory");
        store_a_tile(0, a_pf);
        unpack_store_b_tile(0, d0, d1);
        cta_lds_barrier();

        for (int kb_idx = 0; kb_idx + 1 < n_k64; ++kb_idx) {
            const int cur = kb_idx & 1;
            const int nxt = cur ^ 1;
            issue_b_load(kb_idx + 1, d0, d1, d2, d3);
            issue_a_load(kb_idx + 1, a_pf);
            asm volatile("" ::: "memory");
            if constexpr (INTERLEAVE) {
                compute_k64_tile_stage.template operator()<true>(cur, nxt);
            } else {
                compute_k64_tile_stage.template operator()<false>(cur, nxt);
                asm volatile("" ::: "memory");
                store_a_tile(nxt, a_pf);
                unpack_store_b_tile(nxt, d0, d1);
            }
            cta_lds_barrier();
            flush_k64(kb_idx);
        }
        compute_k64_tile_stage.template operator()<false>((n_k64 - 1) & 1, 0);
        cta_lds_barrier();
        flush_k64(n_k64 - 1);
    }

    const int col4 = lane_id << 2;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sw_sv0 = EXL3_MUL1_SW_U8_F32 * __low2float(s0);
    const float sw_sv1 = EXL3_MUL1_SW_U8_F32 * __high2float(s0);
    const float sw_sv2 = EXL3_MUL1_SW_U8_F32 * __low2float(s1);
    const float sw_sv3 = EXL3_MUL1_SW_U8_F32 * __high2float(s1);
    const size_t y_stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int row_base = bm + p * 128;
        if (row_base >= M) break;
        if (mi_c == p) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = warp_n * 64 + ni * 16 + l16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = (warp_m & 7) * 16 + wmma_acc_row(i, hi);
                    smem.ep[r][c] = __builtin_bit_cast(int32_t, facc[ni][i]);
                }
            }
        }
        cta_lds_barrier();

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int ep_r = warp_id * 4 + rr;
            const int g_r  = row_base + ep_r;
            if (g_r < M) {
                const float4 q = *reinterpret_cast<const float4*>(&smem.ep[ep_r][col4]);
                float v0 = q.x, v1 = q.y, v2 = q.z, v3 = q.w;
                wht128_warp_f32(v0, v1, v2, v3, lane_id);
                v0 *= sw_sv0;
                v1 *= sw_sv1;
                v2 *= sw_sv2;
                v3 *= sw_sv3;
                const size_t dst_off = static_cast<size_t>(g_r) * y_stride + bn + col4;
                if constexpr (OUT_FP32) {
                    *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
                } else {
                    const half2 h0 = __floats2half2_rn(v0, v1);
                    const half2 h1 = __floats2half2_rn(v2, v3);
                    *reinterpret_cast<uint2*>(y_f16 + dst_off) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1));
                }
            }
        }
        if (p == 0 && (row_base + 128 < M)) cta_lds_barrier();
    }
}

template <int K_BITS, bool OUT_FP32, bool INTERLEAVE = false>
__global__ __launch_bounds__(1024, 1)
void exl3_prefill_gemm_hip_mr_wht_iu8_per_kb_kernel(
    const uint8_t* __restrict__ a1_slot_grid,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int M, int K, int N,
    int y_row_stride = 0
) {
    int tile_m, tile_n;
    exl3_mr_wht_grouped_tile(tile_m, tile_n);
    __shared__ Exl3MrWhtIu8Bm256Epi2Smem smem;
    exl3_mr_wht_iu8_bm256_per_kb_body<K_BITS, OUT_FP32, INTERLEAVE>(
        a1_slot_grid, trellis, svh, y_f32, y_f16,
        tile_m * 256, tile_n * 128, M, K, N, y_row_stride, smem);
}

// W53A: INTERLEAVE used to be hardcoded false here, so all 28 shared-expert w1 plus the
// 4 dense-FFN w1 projections (139.16 TFLOP = 15.2% of trunk dense FLOPs) silently ignored
// NEFON_EXL3_MR_WHT_I8_INTERLEAVE and missed the W45-1 interleaved trellis-unpack schedule.
// Now templated and dispatched exactly like exl3_prefill_gemm_hip_mr_wht_iu8_bm256_kernel.
template <int K_BITS, bool INTERLEAVE = false, bool I8_OUT = false, bool W89_OPT = false>
__global__ __launch_bounds__(512, 2)
void exl3_mr_wht_iu8_bm256_clamped_relu2_wht128(
    const int8_t* __restrict__ x_q_i8,
    const float* __restrict__ s_x,
    const int32_t* __restrict__ row_sum_xq,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    const half* __restrict__ w2_suh,
    float clamp_scale,
    half* __restrict__ a1_rot_out,
    int M, int K, int N
) {
    int tile_m, tile_n;
    exl3_mr_wht_grouped_tile(tile_m, tile_n);
    __shared__ Exl3MrWhtIu8Bm256Epi2Smem smem;
    exl3_mr_wht_iu8_bm256_body<K_BITS, false, false, false, INTERLEAVE, true, true,
                               Exl3MrWhtIu8Bm256Epi2Smem, I8_OUT, W89_OPT>(
        x_q_i8, s_x, row_sum_xq, trellis, svh, nullptr, a1_rot_out,
        tile_m * 256, tile_n * 128, M, K, N, 0, smem, w2_suh, clamp_scale);
}

template <int K_BITS, bool OUT_BF16, bool INTERLEAVE = false, bool EPI2 = false, bool W89_OPT = false, bool CLAMP_F16 = false>
__global__ __launch_bounds__(512, 2)
void exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel(
    Exl3MrWhtMultiArgs args, int M, int K
) {
    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    if (tile_n >= args.blk128_off[args.count]) return;
    const int tile_m_eff = args.reverse_m ? (num_m - 1 - tile_m) : tile_m;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && tile_n >= args.blk128_off[i]) p = i;
    }
    using SmemT = std::conditional_t<EPI2, Exl3MrWhtIu8Bm256Epi2Smem, Exl3MrWhtIu8Bm256Smem>;
    __shared__ SmemT smem;
    const int bn = (tile_n - args.blk128_off[p]) * 128;
    exl3_mr_wht_iu8_bm256_body<K_BITS, true, false, OUT_BF16, INTERLEAVE, EPI2,
                               false, SmemT, false, W89_OPT, CLAMP_F16>(
        args.x_q[p], args.s_x[p], args.row_sum[p], args.trellis[p], args.svh[p],
        args.y_f32[p], args.y_f16[p], tile_m_eff * 256, bn, M, K, args.out_n[p],
        args.y_row_stride[p], smem);
}

template <bool OUT_BF16, bool INTERLEAVE = false, bool EPI2 = false, bool W89_OPT = false, bool CLAMP_F16 = false>
__global__ __launch_bounds__(512, 2)
void exl3_prefill_gemm_hip_mr_wht_iu8_multi_mixed_bm256_kernel(
    Exl3MrWhtMultiArgs args, int M, int K
) {
    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    if (tile_n >= args.blk128_off[args.count]) return;
    const int tile_m_eff = args.reverse_m ? (num_m - 1 - tile_m) : tile_m;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && tile_n >= args.blk128_off[i]) p = i;
    }
    using SmemT = std::conditional_t<EPI2, Exl3MrWhtIu8Bm256Epi2Smem, Exl3MrWhtIu8Bm256Smem>;
    __shared__ SmemT smem;
    const int bn = (tile_n - args.blk128_off[p]) * 128;
    auto run = [&]<int B>() {
        exl3_mr_wht_iu8_bm256_body<B, true, false, OUT_BF16, INTERLEAVE, EPI2,
                                   false, SmemT, false, W89_OPT, CLAMP_F16>(
            args.x_q[p], args.s_x[p], args.row_sum[p], args.trellis[p], args.svh[p],
            args.y_f32[p], args.y_f16[p], tile_m_eff * 256, bn, M, K, args.out_n[p],
            args.y_row_stride[p], smem);
    };
    if (args.bits[p] == 4)      run.template operator()<4>();
    else if (args.bits[p] == 5) run.template operator()<5>();
    else if (args.bits[p] == 8) run.template operator()<8>();
}

// Persistent lazy workspace for multi_4out MR-WHT-I8 v2 (allocated ONLY when MR_WHT_I8=1
// AND stream is NOT capturing; 0 B when disabled!).
static uint8_t* exl3_mr_wht_multi_ws(size_t need_bytes, cudaStream_t stream) {
    static uint8_t* s_buf = nullptr;
    static size_t s_cap = 0;
    if (need_bytes <= s_cap && s_buf != nullptr) return s_buf;
#if defined(__HIP_PLATFORM_AMD__)
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) {
        return nullptr;
    }
#else
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
#endif
    const size_t new_cap = std::max(need_bytes, size_t(26ULL << 20)); // covers 4x2048x3072 i8 + scales
    if (s_buf != nullptr) {
        (void)cudaFree(s_buf);
        s_buf = nullptr;
        s_cap = 0;
    }
    if (cudaMalloc(&s_buf, new_cap) != cudaSuccess) {
        s_buf = nullptr;
        s_cap = 0;
        return nullptr;
    }
    s_cap = new_cap;
    return s_buf;
}

static inline int exl3_prefill_hip_db_mode() noexcept {
    static const int hip_db_mode = []() {
        const char* s = std::getenv("HF_EXL3_HIP_DB");
        return s ? std::atoi(s) : 200;
    }();
    return hip_db_mode;
}

static inline int exl3_prefill_cublas_mode() noexcept {
    static const int cublas_mode = []() {
        const char* s = std::getenv("HF_EXL3_CUBLAS");
        return s ? std::atoi(s) : 0;
    }();
    return cublas_mode;
}

static inline bool exl3_prefill_dev_is_gfx12() noexcept {
    static const bool dev_is_gfx12 = []() {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
                return std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
            }
        }
        return false;
    }();
    return dev_is_gfx12;
}

static inline int exl3_prefill_hip_wgp_count() noexcept {
    static const int hip_wgp_count = []() {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
            return prop.multiProcessorCount;
        }
        return 48;
    }();
    return hip_wgp_count;
}
// Sprint-2B: In-place tile-blocked FP16 -> INT8 quantizer for routed-MoE W2 (FF=4096, 0 B extra VRAM).
// Each (kb in 0..31, r in 0..cnt-1) slot is 256 B (128 halfs):
//   - Reads 2x uint4 (16 halfs) per thread once into registers -> __syncthreads() ->
//   - Writes 1x uint4 (16 signed int8_t) into bytes [0..127] of that same 256 B slot.
//   - Writes float s_x at byte +128 and int32_t row_sum at byte +132 of (kb=0, r).
// PAIRS = 2 for hot BM=256 pairs (entry u plus its u+1 partner), 1 for non-hot BM=128 single tiles
// so bucket(0)/bucket(1) never read uniq_cnt[u+1] / uniq_base[u+1].
template <int PAIRS = 2>
__global__ __launch_bounds__(256)
void exl3_moe_w2_iu8_bm256_quant_kernel(
    half* __restrict__ a1_blk_inplace,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    int E
) {
    static_assert(PAIRS == 1 || PAIRS == 2, "only single non-hot (1) and hot pair (2) layouts exist");
    const int n_uniq = *num_uniq;
    for (int u_raw = int(blockIdx.y); u_raw < n_uniq; u_raw += int(gridDim.y)) {
        const int u = uniq_idx ? uniq_idx[u_raw] : u_raw;
        const int e = uniq_e[u];
        const int cnt0 = uniq_cnt[u];
        if (e < 0 || e >= E || cnt0 <= 0) continue;
        const int cnt1 = (PAIRS == 2) ? uniq_cnt[u + 1] : 0;
        const int base0 = uniq_base[u];
        const int base1 = (PAIRS == 2) ? uniq_base[u + 1] : base0;

        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int kb = tid >> 3;         // 0..31 (32 * 128 = 4096)
        const int col = (tid & 7) << 4;  // 0, 16, ..., 112 (16 int8 = 16 B; 16 half = 32 B)

        auto max_h2 = [](float mx, uint32_t h2u) -> float {
            const half2 h = *reinterpret_cast<const half2*>(&h2u);
            const float2 f = __half22float2(h);
            return fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        };
        auto quant_pack4 = [](uint32_t h2_0, uint32_t h2_1, float inv_s, int32_t& lsum) -> uint32_t {
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h2_0));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h2_1));
            const int32_t q0 = max(-127, min(127, __float2int_rn(f0.x * inv_s)));
            const int32_t q1 = max(-127, min(127, __float2int_rn(f0.y * inv_s)));
            const int32_t q2 = max(-127, min(127, __float2int_rn(f1.x * inv_s)));
            const int32_t q3 = max(-127, min(127, __float2int_rn(f1.y * inv_s)));
            lsum += (q0 + q1 + q2 + q3);
            return (static_cast<uint32_t>(q0) & 0xFFu) |
                   ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                   ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                   ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        };

        __shared__ float s_red[8];
        __shared__ int32_t s_ired[8];
        __shared__ float s_inv_scale;

        const int total_r = cnt0 + ((PAIRS == 2 && cnt1 > 0) ? cnt1 : 0);
        for (int rr = static_cast<int>(blockIdx.x); rr < total_r; rr += static_cast<int>(gridDim.x)) {
            const bool is_t1 = (PAIRS == 2) && (rr >= cnt0);
            const int cnt = is_t1 ? cnt1 : cnt0;
            const int r = is_t1 ? (rr - cnt0) : rr;
            const int base = is_t1 ? base1 : base0;
            uint8_t* blk_b = reinterpret_cast<uint8_t*>(a1_blk_inplace + static_cast<size_t>(base) * 4096ULL);
            uint8_t* slot = blk_b + (static_cast<size_t>(kb) * static_cast<size_t>(cnt) + static_cast<size_t>(r)) * 256ULL;

            const uint4 v0 = *reinterpret_cast<const uint4*>(slot + (col << 1));
            const uint4 v1 = *reinterpret_cast<const uint4*>(slot + (col << 1) + 16);
            float local_max = 0.0f;
            local_max = max_h2(local_max, v0.x);
            local_max = max_h2(local_max, v0.y);
            local_max = max_h2(local_max, v0.z);
            local_max = max_h2(local_max, v0.w);
            local_max = max_h2(local_max, v1.x);
            local_max = max_h2(local_max, v1.y);
            local_max = max_h2(local_max, v1.z);
            local_max = max_h2(local_max, v1.w);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
            }
            if (lane == 0) s_red[warp] = local_max;
            __syncthreads();
            if (tid == 0) {
                float mx = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
                uint8_t* row0 = blk_b + static_cast<size_t>(r) * 256ULL;
                *reinterpret_cast<float*>(row0 + 128) = mx * (1.0f / 127.0f);
                s_inv_scale = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            }
            __syncthreads();

            const float inv_s = s_inv_scale;
            int32_t local_sum = 0;
            const uint32_t p0 = quant_pack4(v0.x, v0.y, inv_s, local_sum);
            const uint32_t p1 = quant_pack4(v0.z, v0.w, inv_s, local_sum);
            const uint32_t p2 = quant_pack4(v1.x, v1.y, inv_s, local_sum);
            const uint32_t p3 = quant_pack4(v1.z, v1.w, inv_s, local_sum);
            *reinterpret_cast<uint4*>(slot + col) = make_uint4(p0, p1, p2, p3);

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
            }
            if (lane == 0) s_ired[warp] = local_sum;
            __syncthreads();
            if (tid == 0) {
                int32_t sum = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum += s_ired[w];
                uint8_t* row0 = blk_b + static_cast<size_t>(r) * 256ULL;
                *reinterpret_cast<int32_t*>(row0 + 132) = sum;
            }
            if (rr + static_cast<int>(gridDim.x) < total_r) __syncthreads();
        }
        // Every warp must finish the final reduction before reusing shared storage.
        __syncthreads();
    }
}

// Sprint-2B: Routed-MoE W2 BM=256, BN=128, BK=64 IU8 kernel (K_BITS=15, FF=4096, L=768).
// Reuses Exl3MrWhtIu8Bm256Epi2Smem (65,536 B; gfx1100 has 128 KiB LDS per WGP) + 0/64 #3582 bank-free WMMA.
//
// PER_KB = true consumes a1 already quantised by the fused W1 BM=256 epilogue, which emits one
// (s_x, row_sum) pair per 64-column half-slot instead of one pair per 4096-wide row. A scale that
// varies along K cannot be hoisted out of the dot product, so the INT32 WMMA accumulator has to be
// drained into an FP32 accumulator once per BK=64 step:
//
//   out[n] = SW * sum_over_kbidx( s_x[kbidx] * ( q[kbidx][n] - ZW * row_sum[kbidx] ) )
//
// which collapses to the legacy single-scale form exactly when every s_x[kbidx] is equal.
// PER_KB=false is byte-identical to Sprint-2B.
//
// W53A NOTE (measured, gfx1100/ROCm 10.3): the second __launch_bounds__ argument is HIP's
// MIN_WARPS_PER_EXECUTION_UNIT, NOT CUDA's min-blocks-per-multiprocessor, so this `2` requests
// only 2 waves/SIMD and constrains nothing for a 512-thread (16-wave) CTA; 2 CTAs/WGP would need
// `8`. Raising it to 8 under NEFON_DISABLE_WMMA_BANK_COLOR=1 was tried and REJECTED: it does
// restore 2 CTAs/WGP at 192 VGPRs, but only by spilling (41 VGPR spills for PER_KB=false,
// INTERLEAVE=false), which is worse than 239 VGPRs at 1 CTA/WGP with zero spills. Keep `2`.
//
// W54A (L4): the PER_KB=true instantiation now runs as a 1024-thread (32-wave) CTA: 16 warp_m x 2
// warp_n compute waves, each owning ONE 16-row strip (STRIPS=1), so the second accumulator costs
// 32 INT + 32 FP VGPRs instead of 64 and the CTA fills a whole WGP (32 waves = 8 waves/SIMD) at
// 1 CTA/WGP with zero spills instead of 16 waves at ~255 VGPRs. The 128x128 int32 epilogue tile is
// reused in two phases (rows 0..127 from warp_m 0..7, rows 128..255 from warp_m 8..15); every wave
// hits every barrier. The A loader covers 256 rows in one pass (1 row per 4-thread group) and the B
// loader spreads the 32 KxN tiles of a BK=64 step over 32 waves (1 tile each). PER_KB=false keeps
// the 512-thread (16-wave, 2 strips/wave, 2 B tiles/wave) Sprint-2B shape and WMMA issue order.
// W58: plain fold for unchanged W1 producers (no odd-chunk sign inversion).
// One wave owns 16 rows x 128 columns. Transposed WMMA makes each lane's
// activation row, scale and zero-point correction common to all eight tiles.
// Wave-73: BM = 256 -> hot bucket(2) pair geometry (2 plan entries, 2 strips per wave @ 512t or
// 1 strip @ 1024t PER_KB); BM = 128 -> bounds-safe non-hot single-tile geometry (1 plan entry,
// 1 strip, 1 A load pass @ 512t, never reads uniq_cnt[u+1] / uniq_base[u+1]).
// K_BITS = 2 has no make_biasfree_lane_plan / exl3_mul1_decode_u8_1tile specialisation (that
// static_assert covers 4/5/8/15 only), so the 16-word tile is windowed directly: lane l reads
// words l>>1 and ((l>>1) + 15) & 15, then takes bits [15:0] (odd l) or the 16-bit funnel across
// the pair (even l). Mirrors nc_dq8_2bit_decode_vopd<true> in nemochonk_moe_pool.cu one-for-one,
// including the p0/p2/p1/p3 store order the B unpacker below depends on.
__device__ __forceinline__ void exl3_w54_k2_decode(
    uint32_t lo, uint32_t prev, int lane_id,
    uint16_t& p0, uint16_t& p1, uint16_t& p2, uint16_t& p3
) {
    const uint32_t v = __funnelshift_r(lo, prev, (lane_id & 1) ? 0u : 16u);
    p0 = exl3_mul1_direct_u8_pair<true, true>(v << 2,  v << 4);
    p2 = exl3_mul1_direct_u8_pair<true, true>(v << 6,  v << 8);
    p1 = exl3_mul1_direct_u8_pair<true, true>(v << 10, v << 12);
    p3 = exl3_mul1_direct_u8_pair<true, false>(v << 14, v);
}

// W94-T3: Hardware global_atomic_add_f32 for plain coarse-grained VRAM (mirrors
// nemochonk_moe_pool_internal.cuh::nc_exl3_atomic_add_vram). Eliminates the 64 software
// global_atomic_cmpswap_b32 retry loops + 64 global_load_b32 pre-reads + 128 vmcnt(0) stalls
// per MoE W2 epilogue. Denormals are flushed to zero (FTZ); normal FP32 uses RNE.
template <bool FAST_F32_ATOMIC>
__device__ __forceinline__ void exl3_w94_atomic_add_y(float* p, float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (FAST_F32_ATOMIC) {
        (void)unsafeAtomicAdd(p, v);
        return;
    }
#endif
    (void)atomicAdd(p, v);
}

// Wave-73 / Wave-76B: Shared body for K_BITS=15 and K_BITS=2 routed-MoE W2 IU8 (BM=256 / BM=128).
// filter_bits == 0 accepts every expert in the plan; filter_bits in {2, 15} processes only experts
// whose w2_bits matches so mixed w2_mode == 215 layers run two disjoint zero-overhead passes.
template <int K_BITS, bool INTERLEAVE, bool PER_KB = false, bool FOLD = false, int BM = 256, bool W91_RING = false, bool FAST_F32_ATOMIC = false>
__device__ __forceinline__ void exl3_moe_w2_iu8_bm256_body(
    const uint8_t* __restrict__ a1_q_blk,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    const int32_t* __restrict__ uniq_pairs,
    int tile_m,
    const uint8_t* __restrict__ experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    float* __restrict__ partials,
    int E,
    int out_mode,
    const float* __restrict__ topk_w,
    int K,
    size_t off_w2_bits,
    int filter_bits
) {
    static_assert(K_BITS == 15 || K_BITS == 2, "W2 IU8 supports K_BITS 15 and 2");
    constexpr int FF = 4096;
    constexpr int L = 768;
    constexpr int BK = 64;
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS); // 12 (1.5b) | 16 (2b)
    using i8x16_t = exl3_i8x16_t;
    using i32x8_t = exl3_i32x8_t;

    // W54A / Wave-73 thread -> work geometry (BM=256 and BM=128 share one body).
    static_assert(BM == 256 || BM == 128, "only hot pair (256) and non-hot (128) shapes exist");
    static_assert(!FOLD || (PER_KB && BM == 256), "FOLD requires BM=256 and PER_KB=true");
    static_assert(!W91_RING || (!PER_KB && !FOLD), "W91_RING targets PER_KB=false FOLD=false 512T pure INT32 W2");
    constexpr bool W2_BM128_32K = (BM == 128 && W91_RING);
    constexpr int T      = (BM == 256 && PER_KB && !FOLD) ? 1024 : 512;
    constexpr int WAVES  = T / 32;                       // 32 (BM=256 PER_KB !FOLD) | 16
    constexpr int WPN    = WAVES / 8;                    // B-loader waves per 16-wide N tile: 4 | 2
    constexpr int SUB    = 32 / WAVES;                   // B tiles per wave per BK=64 step: 1 | 2
    constexpr int PAIRS  = BM / 128;                     // plan entries spanned: 2 | 1
    constexpr int STRIPS = BM / (16 * (WAVES / 2));      // 128-row slots per compute wave: 2 | 1
    constexpr int A_ROWS = T / 4;                        // A rows per load pass: 256 | 128
    constexpr int A_PASS = BM / A_ROWS;                  // A load passes per thread: 1 | 2
    constexpr int EP_ROWS   = W2_BM128_32K ? 64 : 128;
    constexpr int EP_PASSES = W2_BM128_32K ? 2 : PAIRS;
    constexpr int EP_RW     = EP_ROWS / WAVES;           // 4 (32 KiB 2-pass | 1024t) | 8
    static_assert(16 * (WAVES / 2) * STRIPS == BM, "row coverage");
    static_assert(8 * WPN * SUB == 32, "32 B tiles per BK=64 step");
    static_assert(A_ROWS * A_PASS == BM && EP_RW * WAVES == EP_ROWS, "A loader / epilogue coverage");

    const int n_uniq = *num_uniq;
    if (n_uniq <= 0) return;

    using W2SmemT = std::conditional_t<W2_BM128_32K, Exl3MrWhtIu8Bm128Smem, Exl3MrWhtIu8Bm256Epi2Smem>;
    __shared__ W2SmemT smem;
    const int tid      = static_cast<int>(threadIdx.x); // 0..T-1
    const int warp_id  = tid >> 5;                      // 0..WAVES-1
    const int lane_id  = tid & 31;                      // 0..31
    const int warp_m   = warp_id >> 1;                  // 0..WAVES/2-1
    const int warp_n   = warp_id & 1;                   // 0..1
    const int mi_c     = warp_m >> 3;                   // 128-row slot this compute wave's strips live in (0 at 512t)
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2;                  // 0..7
    const int tid_in_g = lane_id & 3;                   // 0..3
    const int k_in8    = tid_in_g * 2;
    const int nb       = static_cast<int>(blockIdx.x);  // 0..5
    const int bn       = nb << 7;
    if (bn >= L) return;

    // B loader role: wave (nt_loc, kt_loc) prefetches SUB of the 32 KxN tiles of every BK=64 step.
    const int nt_loc = warp_id / WPN;                   // 0..7
    const int kt_loc = warp_id % WPN;                   // 0..WPN-1
    const int n_tiles_total = L >> 4;                   // 48
    const int nt_base = bn >> 4;
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    [[maybe_unused]] BiasFreeLanePlan<15> bf_pl{};
    if constexpr (K_BITS == 15) {
        bf_pl = make_biasfree_lane_plan<15>(lane_id);
    }

    // A loader role: each 4-thread group covers one row (16 B) per pass; row -> slot = row >> 7.
    const int r_a   = tid >> 2;                         // 0..A_ROWS-1 (row index across both slots)
    const int c16   = tid & 3;                          // 0..3
    const int c_a   = c16 << 4;                         // 0, 16, 32, 48 bytes
    const int a_swz = exl3_mr_wht_swz_c16(r_a, c16);    // depends on row & 3 only

    const int bn0 = nt_loc * 16 + group_id;
    const int bn1 = bn0 + 8;
    const int b_off[2] = {
        exl3_mr_wht_swz_c16(bn0, kt_loc) + k_in8,
        exl3_mr_wht_swz_c16(bn0, kt_loc + WPN) + k_in8,
    };
    const bool even_lane = (lane_id & 1) == 0;

    const int ar0 = (warp_m & 7) * 16 + l16;            // row inside this wave's slot
    const int br0 = warp_n * 64 + l16;
    const int a_ks_off[4] = {
        exl3_mr_wht_swz_c16(l16, 0),
        exl3_mr_wht_swz_c16(l16, 1),
        exl3_mr_wht_swz_c16(l16, 2),
        exl3_mr_wht_swz_c16(l16, 3),
    };
    const int col4 = lane_id << 2;

    for (int u_raw = static_cast<int>(blockIdx.y); u_raw < n_uniq; u_raw += static_cast<int>(gridDim.y)) {
        const int u = uniq_idx ? uniq_idx[u_raw] : u_raw;
        const int e = uniq_e[u];
        const int cnt0 = uniq_cnt[u];
        const int base0 = uniq_base[u];
        // Only the hot pair geometry (PAIRS == 2) owns entry u+1; at PAIRS == 1 it is a different tile.
        const int cnt1  = (PAIRS == 2) ? uniq_cnt[u + 1]  : 0;
        const int base1 = (PAIRS == 2) ? uniq_base[u + 1] : base0;
        bool valid_tile = (e >= 0 && e < E && cnt0 > 0);
        const uint16_t* trellis = nullptr;
        const half* svh = nullptr;
        if (valid_tile) {
            const uint8_t* ex_ptr = experts_dev + static_cast<size_t>(e) * expert_stride;
            if (filter_bits != 0) {
                const int32_t ex_bits = *reinterpret_cast<const int32_t*>(ex_ptr + off_w2_bits);
                if (ex_bits != filter_bits) valid_tile = false;
            }
            if (valid_tile) {
                trellis = *reinterpret_cast<const uint16_t* const*>(ex_ptr + off_w2_trellis);
                svh = *reinterpret_cast<const half* const*>(ex_ptr + off_w2_svh);
                if (!trellis || (out_mode != 0 && !svh)) valid_tile = false;
            }
        }
        if (valid_tile) {
            i32x8_t wacc[STRIPS][4];
            // Unused (and fully dead-code-eliminated) when PER_KB is false.
            float facc[PER_KB ? STRIPS : 1][PER_KB ? 4 : 1][PER_KB ? 8 : 1];
            #pragma unroll
            for (int mi = 0; mi < STRIPS; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    wacc[mi][ni] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
            if constexpr (PER_KB) {
                #pragma unroll
                for (int mi = 0; mi < STRIPS; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) facc[mi][ni][i] = 0.0f;
                    }
                }
            }

            const uint32_t* tp_col = reinterpret_cast<const uint32_t*>(trellis) +
                                     static_cast<size_t>(kt_loc) * kt_stride_u32 +
                                     static_cast<size_t>(nt_base + nt_loc) * TILE_U32;
#if EXL3_HAS_RAW_BUF_B32_B64
            const exl3_buf_rsrc_u32_t tp_rsrc = exl3_make_buf_rsrc_u32(tp_col);
            const uint32_t kt_step_b = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
            const uint32_t kt_step_wpn_b = kt_step_b * static_cast<uint32_t>(WPN); // 2 tiles at 512t, 4 at 1024t
            const uint32_t kt_step4_b = kt_step_b << 2;
#endif
            const uint8_t* q_base[PAIRS];
            int cnt_arr[PAIRS];
            size_t a_kb_stride[PAIRS];
            bool v_a[PAIRS];
            const uint8_t* a_row0[PAIRS];
            const int rrow = r_a & 127;                  // row inside the slot
            #pragma unroll
            for (int s = 0; s < PAIRS; ++s) {
                const int b_s = (s == 0) ? base0 : base1;
                cnt_arr[s]     = (s == 0) ? cnt0 : ((cnt1 > 0) ? cnt1 : 0);
                q_base[s]      = a1_q_blk + static_cast<size_t>(b_s) * (FF * 2ULL);
                a_kb_stride[s] = static_cast<size_t>(cnt_arr[s]) * 256ULL;
                v_a[s]         = (rrow < cnt_arr[s]);
                a_row0[s]      = v_a[s] ? (q_base[s] + static_cast<size_t>(rrow) * 256ULL + c_a) : q_base[s];
            }

            auto issue_a_loads = [&](int kb_idx, uint4 a_pf[A_PASS]) {
                const size_t kb = static_cast<size_t>(kb_idx >> 1);
                const size_t k_half = static_cast<size_t>(kb_idx & 1) << 6;
                #pragma unroll
                for (int p = 0; p < A_PASS; ++p) {
                    const int s = (PAIRS == 1) ? 0 : ((r_a + p * A_ROWS) >> 7);   // slot of this pass (compile-time)
                    a_pf[p] = v_a[s]
                        ? __ldg(reinterpret_cast<const uint4*>(a_row0[s] + kb * a_kb_stride[s] + k_half))
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            };
            auto store_a_tile = [&](int buf, const uint4 a_pf[A_PASS]) {
                #pragma unroll
                for (int p = 0; p < A_PASS; ++p) {
                    *reinterpret_cast<uint4*>(&smem.gemm.A[buf][r_a + p * A_ROWS][a_swz]) = a_pf[p];
                }
            };
            auto issue_b_loads = [&](int kb_idx, uint32_t d0[2], uint32_t d1[2], uint32_t d2[2], uint32_t d3[2]) {
                #pragma unroll
                for (int sub = 0; sub < SUB; ++sub) {
                    d0[sub] = 0u; d1[sub] = 0u; d2[sub] = 0u; d3[sub] = 0u;
                    if constexpr (K_BITS == 15) {
#if EXL3_HAS_RAW_BUF_B32_B64
                        const uint32_t soff_b = static_cast<uint32_t>(kb_idx) * kt_step4_b +
                                                static_cast<uint32_t>(sub) * kt_step_wpn_b;
                        exl3_bf_prefetch_1tile_rsrc<15>(tp_rsrc, soff_b, lane_id, bf_pl,
                                                        d0[sub], d1[sub], d2[sub], d3[sub]);
#else
                        const uint32_t* tp = tp_col + static_cast<size_t>(kb_idx * 4 + sub * WPN) * kt_stride_u32;
                        exl3_bf_prefetch_1tile<15>(tp, lane_id, bf_pl,
                                                   d0[sub], d1[sub], d2[sub], d3[sub]);
#endif
                    } else {
                        const uint32_t w = static_cast<uint32_t>(lane_id >> 1);
                        const uint32_t w_prev = (w + 15u) & 15u;
#if EXL3_HAS_RAW_BUF_B32_B64
                        const uint32_t soff_b = static_cast<uint32_t>(kb_idx) * kt_step4_b +
                                                static_cast<uint32_t>(sub) * kt_step_wpn_b;
                        d0[sub] = exl3_bf_load_u32_rsrc(tp_rsrc, w, soff_b);
                        d1[sub] = exl3_bf_load_u32_rsrc(tp_rsrc, w_prev, soff_b);
#else
                        const uint32_t* tp = tp_col + static_cast<size_t>(kb_idx * 4 + sub * WPN) * kt_stride_u32;
                        d0[sub] = __ldg(tp + w);
                        d1[sub] = __ldg(tp + w_prev);
#endif
                    }
                }
            };
            auto unpack_store_b_tile = [&](int buf, const uint32_t d0[2], const uint32_t d1[2]) {
                #pragma unroll
                for (int sub = 0; sub < SUB; ++sub) {
                    uint16_t p0, p1, p2, p3;
                    if constexpr (K_BITS == 15) {
                        exl3_mul1_decode_u8_1tile<15>(d0[sub], d1[sub], 0u, lane_id, bf_pl, p0, p1, p2, p3);
                    } else {
                        exl3_w54_k2_decode(d0[sub], d1[sub], lane_id, p0, p1, p2, p3);
                    }
                    const uint32_t u_p0 = static_cast<uint32_t>(p0);
                    const uint32_t u_p1 = static_cast<uint32_t>(p1);
                    const uint32_t u_p2 = static_cast<uint32_t>(p2);
                    const uint32_t u_p3 = static_cast<uint32_t>(p3);
                    const uint32_t q_p0 = __shfl_xor_sync(0xFFFFFFFFu, u_p0, 1);
                    const uint32_t q_p1 = __shfl_xor_sync(0xFFFFFFFFu, u_p1, 1);
                    const uint32_t q_p2 = __shfl_xor_sync(0xFFFFFFFFu, u_p2, 1);
                    const uint32_t q_p3 = __shfl_xor_sync(0xFFFFFFFFu, u_p3, 1);
                    if (even_lane) {
                        const int bo = b_off[sub];
                        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][bo])     = u_p0 | (q_p0 << 16);
                        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][bo])     = u_p1 | (q_p1 << 16);
                        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][bo + 8]) = u_p2 | (q_p2 << 16);
                        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][bo + 8]) = u_p3 | (q_p3 << 16);
                    }
                }
            };

            // Byte offset, inside the slot's q_base, of the metadata of the eight accumulator rows this
            // lane owns (wmma_acc_row(i, hi) = 2 * i + hi on gfx11) at kb = 0. Rows past the slot's
            // pair count are clamped to row 0 so no load ever leaves the pair block; their
            // accumulators are discarded by the `ep_r < m_cnt` test in the epilogue anyway.
            int m_off[PER_KB ? STRIPS : 1][PER_KB ? 8 : 1];
            if constexpr (PER_KB) {
                const int r0 = (warp_m & 7) * 16 + hi;
                #pragma unroll
                for (int mi = 0; mi < STRIPS; ++mi) {
                    const int slot_idx = (PAIRS == 1) ? 0 : (mi_c + mi);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int ri = r0 + 2 * i;
                        m_off[mi][i] = ((ri < cnt_arr[slot_idx]) ? ri : 0) * 256 + 128;
                    }
                }
            }
            // Drain the INT32 accumulator of one BK=64 step into the FP32 accumulator, applying
            // that half-slot's own scale and zero-point correction.
            auto flush_k64 = [&](int kb_idx) {
                if constexpr (PER_KB) {
                    const size_t kb_b  = static_cast<size_t>(kb_idx >> 1);
                    const size_t halfb = static_cast<size_t>((kb_idx & 1) << 3);
                    #pragma unroll
                    for (int mi = 0; mi < STRIPS; ++mi) {
                        const int slot_idx = (PAIRS == 1) ? 0 : (mi_c + mi);
                        const uint8_t* mb = q_base[slot_idx] + kb_b * a_kb_stride[slot_idx] + halfb;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint8_t* mp = mb + static_cast<size_t>(m_off[mi][i]);
                            const float   sxi = __ldg(reinterpret_cast<const float*>(mp));
                            const int32_t rsi = __ldg(reinterpret_cast<const int32_t*>(mp + 4));
                            const float   corr = sxi * (EXL3_MUL1_ZW_U8_F32 * static_cast<float>(rsi));
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                facc[mi][ni][i] = fmaf(sxi, static_cast<float>(wacc[mi][ni][i]),
                                                       facc[mi][ni][i] - corr);
                                wacc[mi][ni][i] = 0;
                            }
                        }
                    }
                } else {
                    (void)kb_idx;
                }
            };

            constexpr int n_k64 = FF / BK; // 64
            uint4 a_pf[A_PASS];
            uint32_t d0[2], d1[2], d2[2], d3[2];

            bool skip_wmma = false;
            if constexpr (W2_BM128_32K) {
                skip_wmma = ((warp_m & 7) * 16 >= cnt0);
#if defined(__HIP_DEVICE_COMPILE__)
                skip_wmma = (__builtin_amdgcn_readfirstlane(skip_wmma ? 1 : 0) != 0);
#endif
            }

            auto compute_k64_tile_stage = [&]<bool STAGE>(int cur, int nxt) {
                if constexpr (W2_BM128_32K) {
                    if (skip_wmma) {
                        if constexpr (STAGE) {
                            asm volatile("" ::: "memory");
                            store_a_tile(nxt, a_pf);
                            unpack_store_b_tile(nxt, d0, d1);
                        }
                        return;
                    }
                }
                if constexpr (W91_RING) {
#if !defined(NEFON_DISABLE_IU8_WMMA_BANK_COLOR)
                    i8x16_t fa0_r[3];
                    [[maybe_unused]] i8x16_t fa1_r[3];
                    i8x16_t fb_r[2][4];
                    fa0_r[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][mi_c * 128 + ar0][a_ks_off[0]]);
                    if constexpr (STRIPS == 2) {
                        fa1_r[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][(mi_c + 1) * 128 + ar0][a_ks_off[0]]);
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        fb_r[0][ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][a_ks_off[0]]);
                    }
                    auto run_ks_w91 = [&]<int KS>() {
                        constexpr int A_CUR = KS % 3;
                        constexpr int B_CUR = KS & 1;
                        constexpr int B_OFF = B_CUR ? 4 : 0;
                        if constexpr (KS + 1 < 4) {
                            constexpr int A_NXT = (KS + 1) % 3;
                            constexpr int B_NXT = (KS + 1) & 1;
                            const int nswz = a_ks_off[KS + 1];
                            fa0_r[A_NXT] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][mi_c * 128 + ar0][nswz]);
                            if constexpr (STRIPS == 2) {
                                fa1_r[A_NXT] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][(mi_c + 1) * 128 + ar0][nswz]);
                            }
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                fb_r[B_NXT][ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][nswz]);
                            }
                        }
                        if constexpr (STRIPS == 1) {
                            wacc[0][0] = exl3_w91_wmma_iu8_s1_ring_bf<0, A_CUR, B_OFF + 0>(fa0_r[A_CUR], fb_r[B_CUR][0], wacc[0][0]);
                            wacc[0][1] = exl3_w91_wmma_iu8_s1_ring_bf<1, A_CUR, B_OFF + 1>(fa0_r[A_CUR], fb_r[B_CUR][1], wacc[0][1]);
                            wacc[0][2] = exl3_w91_wmma_iu8_s1_ring_bf<2, A_CUR, B_OFF + 2>(fa0_r[A_CUR], fb_r[B_CUR][2], wacc[0][2]);
                            wacc[0][3] = exl3_w91_wmma_iu8_s1_ring_bf<3, A_CUR, B_OFF + 3>(fa0_r[A_CUR], fb_r[B_CUR][3], wacc[0][3]);
                        } else {
                            wacc[0][0] = exl3_wmma_iu8_db_bank_free<0, 0, A_CUR, B_OFF + 0>(fa0_r[A_CUR], fb_r[B_CUR][0], wacc[0][0]);
                            wacc[1][0] = exl3_wmma_iu8_db_bank_free<1, 0, A_CUR, B_OFF + 0>(fa1_r[A_CUR], fb_r[B_CUR][0], wacc[1][0]);
                            wacc[0][1] = exl3_wmma_iu8_db_bank_free<0, 1, A_CUR, B_OFF + 1>(fa0_r[A_CUR], fb_r[B_CUR][1], wacc[0][1]);
                            wacc[1][1] = exl3_wmma_iu8_db_bank_free<1, 1, A_CUR, B_OFF + 1>(fa1_r[A_CUR], fb_r[B_CUR][1], wacc[1][1]);
                            wacc[0][2] = exl3_wmma_iu8_db_bank_free<0, 2, A_CUR, B_OFF + 2>(fa0_r[A_CUR], fb_r[B_CUR][2], wacc[0][2]);
                            wacc[1][2] = exl3_wmma_iu8_db_bank_free<1, 2, A_CUR, B_OFF + 2>(fa1_r[A_CUR], fb_r[B_CUR][2], wacc[1][2]);
                            wacc[0][3] = exl3_wmma_iu8_db_bank_free<0, 3, A_CUR, B_OFF + 3>(fa0_r[A_CUR], fb_r[B_CUR][3], wacc[0][3]);
                            wacc[1][3] = exl3_wmma_iu8_db_bank_free<1, 3, A_CUR, B_OFF + 3>(fa1_r[A_CUR], fb_r[B_CUR][3], wacc[1][3]);
                        }
                        if constexpr (STAGE && KS == 2) {
                            asm volatile("" ::: "memory");
                            store_a_tile(nxt, a_pf);
                            unpack_store_b_tile(nxt, d0, d1);
                        }
                    };
                    run_ks_w91.template operator()<0>();
                    run_ks_w91.template operator()<1>();
                    run_ks_w91.template operator()<2>();
                    run_ks_w91.template operator()<3>();
                    return;
#endif
                }
                i8x16_t fa0[2], fa1[2];
                i8x16_t fb[4];
                fa0[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][mi_c * 128 + ar0][a_ks_off[0]]);
                if constexpr (STRIPS == 2) {
                    fa1[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][(mi_c + 1) * 128 + ar0][a_ks_off[0]]);
                }
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int swz = a_ks_off[ks];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        fb[ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][swz]);
                    }
                    if (ks + 1 < 4) {
                        const int nxt_a = (ks + 1) & 1;
                        const int nswz = a_ks_off[ks + 1];
                        fa0[nxt_a] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][mi_c * 128 + ar0][nswz]);
                        if constexpr (STRIPS == 2) {
                            fa1[nxt_a] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][(mi_c + 1) * 128 + ar0][nswz]);
                        }
                    }
                    auto run_ks = [&]<int KS>() {
                        constexpr int A_SLOT = KS & 1;
                        wacc[0][0] = exl3_wmma_iu8_db_bank_free<0, 0, A_SLOT, 0>(fa0[A_SLOT], fb[0], wacc[0][0]);
                        if constexpr (STRIPS == 2) {
                            wacc[1][0] = exl3_wmma_iu8_db_bank_free<1, 0, A_SLOT, 0>(fa1[A_SLOT], fb[0], wacc[1][0]);
                        }
                        wacc[0][1] = exl3_wmma_iu8_db_bank_free<0, 1, A_SLOT, 1>(fa0[A_SLOT], fb[1], wacc[0][1]);
                        if constexpr (STRIPS == 2) {
                            wacc[1][1] = exl3_wmma_iu8_db_bank_free<1, 1, A_SLOT, 1>(fa1[A_SLOT], fb[1], wacc[1][1]);
                        }
                        wacc[0][2] = exl3_wmma_iu8_db_bank_free<0, 2, A_SLOT, 2>(fa0[A_SLOT], fb[2], wacc[0][2]);
                        if constexpr (STRIPS == 2) {
                            wacc[1][2] = exl3_wmma_iu8_db_bank_free<1, 2, A_SLOT, 2>(fa1[A_SLOT], fb[2], wacc[1][2]);
                        }
                        wacc[0][3] = exl3_wmma_iu8_db_bank_free<0, 3, A_SLOT, 3>(fa0[A_SLOT], fb[3], wacc[0][3]);
                        if constexpr (STRIPS == 2) {
                            wacc[1][3] = exl3_wmma_iu8_db_bank_free<1, 3, A_SLOT, 3>(fa1[A_SLOT], fb[3], wacc[1][3]);
                        }
                    };
                    if (ks == 0) run_ks.template operator()<0>();
                    else if (ks == 1) run_ks.template operator()<1>();
                    else if (ks == 2) run_ks.template operator()<2>();
                    else run_ks.template operator()<3>();
                    if constexpr (STAGE) {
                        if (ks == 2) {
                            asm volatile("" ::: "memory");
                            store_a_tile(nxt, a_pf);
                            unpack_store_b_tile(nxt, d0, d1);
                        }
                    }
                }
            };

            if constexpr (FOLD) {
                using f32x8_t = float __attribute__((ext_vector_type(8)));
                f32x8_t acc[8]{};
                // |dot| <= 64*128*255 < 2^22. The seeded i32 result is exactly
                // bits(magic + dot). Subtract before scaling to retain W54 rounding.
                constexpr float magic = 12582912.0f;
                i32x8_t seed = __builtin_bit_cast(int32_t, magic);
                asm volatile("" : "+v"(seed));
                const int slot = warp_id >> 3;
                const int row = (warp_id & 7) * 16 + l16;
                // Inactive rows (including an empty second slot) borrow a valid row.
                const int src = row < cnt_arr[slot] ? slot : 0;
                const size_t stride = a_kb_stride[src];
                const auto* a = q_base[src] + (row < cnt_arr[slot] ? row * 256 : 0);
                issue_b_loads(0, d0, d1, d2, d3);
                unpack_store_b_tile(0, d0, d1);
                cta_lds_barrier();
                #pragma unroll 1
                for (int k = 0; k < n_k64; ++k) {
                    const auto* block = a + size_t(k >> 1) * stride;
                    const auto* meta = block + 128 + (k & 1) * 8;
                    const float sx = __ldg(reinterpret_cast<const float*>(meta));
                    const int rs = __ldg(reinterpret_cast<const int*>(meta + 4));
                    const float corr = sx * (EXL3_MUL1_ZW_U8_F32 * static_cast<float>(rs));
                    i8x16_t fa[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        fa[j] = reinterpret_cast<const i8x16_t*>(block + (k & 1) * 64)[j];
                    if (k + 1 < n_k64) issue_b_loads(k + 1, d0, d1, d2, d3);
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        i32x8_t dot = seed;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const auto* b = &smem.gemm.B[k & 1][n * 16 + l16][a_ks_off[j]];
                            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                                false, *reinterpret_cast<const i8x16_t*>(b), true, fa[j], dot, false);
                        }
                        #pragma unroll
                        for (int i = 0; i < 8; ++i)
                            acc[n][i] = fmaf(sx, __builtin_bit_cast(float, dot[i]) - magic, acc[n][i] - corr);
                        asm volatile("" : "+v"(acc[n])); // pin before MachineSink can extend all eight dots
                    }
                    if (k + 1 < n_k64) unpack_store_b_tile((k & 1) ^ 1, d0, d1);
                    cta_lds_barrier();
                }
                #pragma unroll
                for (int n = 0; n < 8; ++n)
                    for (int i = 0; i < 8; ++i) facc[n / 4][n % 4][i] = acc[n][i];
            } else {
                issue_b_loads(0, d0, d1, d2, d3);
                issue_a_loads(0, a_pf);
                asm volatile("" ::: "memory");
                store_a_tile(0, a_pf);
                unpack_store_b_tile(0, d0, d1);
                cta_lds_barrier();

                for (int kb_idx = 0; kb_idx + 1 < n_k64; ++kb_idx) {
                    const int cur = kb_idx & 1;
                    const int nxt = cur ^ 1;
                    issue_b_loads(kb_idx + 1, d0, d1, d2, d3);
                    issue_a_loads(kb_idx + 1, a_pf);
                    asm volatile("" ::: "memory");
                    if constexpr (INTERLEAVE) {
                        compute_k64_tile_stage.template operator()<true>(cur, nxt);
                    } else {
                        compute_k64_tile_stage.template operator()<false>(cur, nxt);
                        asm volatile("" ::: "memory");
                        store_a_tile(nxt, a_pf);
                        unpack_store_b_tile(nxt, d0, d1);
                    }
                    cta_lds_barrier();
                    flush_k64(kb_idx);
                }
                compute_k64_tile_stage.template operator()<false>((n_k64 - 1) & 1, 0);
                cta_lds_barrier();
                flush_k64(n_k64 - 1);
            }

            float sw_sv0 = EXL3_MUL1_SW_U8_F32;
            float sw_sv1 = EXL3_MUL1_SW_U8_F32;
            float sw_sv2 = EXL3_MUL1_SW_U8_F32;
            float sw_sv3 = EXL3_MUL1_SW_U8_F32;
            if (out_mode != 0) {
                const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
                const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                sw_sv0 = EXL3_MUL1_SW_U8_F32 * __low2float(s0);
                sw_sv1 = EXL3_MUL1_SW_U8_F32 * __high2float(s0);
                sw_sv2 = EXL3_MUL1_SW_U8_F32 * __low2float(s1);
                sw_sv3 = EXL3_MUL1_SW_U8_F32 * __high2float(s1);
            }

            // Two passes over the 128x128 int32 tile, one per 128-row slot (BM=256). At 512t every
            // wave writes both of its strips (pass p == strip); at 1024t only the waves whose slot
            // mi_c == p write (STRIPS == 1). Readers and writers of both passes share every barrier.
            if constexpr (W2_BM128_32K) {
                // W91-P1 BM=128 32 KiB LDS: 2 passes of 64x128 int32 (exact twin of W1 BM=128).
                #if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" ::: "memory");
                #endif
                #pragma unroll
                for (int ep_p = 0; ep_p < EP_PASSES; ++ep_p) {
                    const int row_base = ep_p * EP_ROWS;
                    const int m_cnt = cnt_arr[0];
                    if (row_base >= m_cnt) break;
                    const bool writer =
                        (warp_m >= ep_p * (EP_ROWS / 16)) && (warp_m < (ep_p + 1) * (EP_ROWS / 16));
                    if (writer) {
                        const int wm_loc = (warp_m & 7) - ep_p * (EP_ROWS / 16);
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int c = warp_n * 64 + ni * 16 + l16;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const int r = wm_loc * 16 + wmma_acc_row(i, hi);
                                smem.ep[r][c] = wacc[0][ni][i];
                            }
                        }
                    }
                    cta_lds_barrier();

                    #pragma unroll
                    for (int rr = 0; rr < EP_RW; ++rr) {
                        const int ep_r_loc = warp_id * EP_RW + rr;
                        const int ep_r = row_base + ep_r_loc;
                        if (ep_r < m_cnt) {
                            const int pair_w = uniq_pairs[u * tile_m + ep_r];
                            const uint8_t* row0 = q_base[0] + static_cast<size_t>(ep_r) * 256ULL;
                            const float sx = __ldg(reinterpret_cast<const float*>(row0 + 128));
                            const int32_t rs = __ldg(reinterpret_cast<const int32_t*>(row0 + 132));
                            const int4 q = *reinterpret_cast<const int4*>(&smem.ep[ep_r_loc][col4]);
                            const float rs_zw = static_cast<float>(rs) * EXL3_MUL1_ZW_U8_F32;
                            float v0 = static_cast<float>(q.x) - rs_zw;
                            float v1 = static_cast<float>(q.y) - rs_zw;
                            float v2 = static_cast<float>(q.z) - rs_zw;
                            float v3 = static_cast<float>(q.w) - rs_zw;
                            if (out_mode == 0) {
                                const size_t dst_off = static_cast<size_t>(pair_w) * L + bn + col4;
                                *reinterpret_cast<float4*>(partials + dst_off) = make_float4(
                                    v0 * (sx * EXL3_MUL1_SW_U8_F32),
                                    v1 * (sx * EXL3_MUL1_SW_U8_F32),
                                    v2 * (sx * EXL3_MUL1_SW_U8_F32),
                                    v3 * (sx * EXL3_MUL1_SW_U8_F32));
                            } else {
                                wht128_warp_f32(v0, v1, v2, v3, lane_id);
                                v0 *= sx * sw_sv0;
                                v1 *= sx * sw_sv1;
                                v2 *= sx * sw_sv2;
                                v3 *= sx * sw_sv3;
                                if (out_mode == 3) {
                                    const float wt = __ldg(topk_w + pair_w);
                                    float* y = partials + static_cast<size_t>(pair_w / K) * L + bn + col4;
                                    exl3_w94_atomic_add_y<FAST_F32_ATOMIC>(y + 0, v0 * wt);
                                    exl3_w94_atomic_add_y<FAST_F32_ATOMIC>(y + 1, v1 * wt);
                                    exl3_w94_atomic_add_y<FAST_F32_ATOMIC>(y + 2, v2 * wt);
                                    exl3_w94_atomic_add_y<FAST_F32_ATOMIC>(y + 3, v3 * wt);
                                } else {
                                    const size_t dst_off = static_cast<size_t>(pair_w) * L + bn + col4;
                                    const half2 o[2] = {__floats2half2_rn(v0, v1), __floats2half2_rn(v2, v3)};
                                    const uint64_t ov = __builtin_bit_cast(uint64_t, o);
                                    uint64_t* dst = reinterpret_cast<uint64_t*>(reinterpret_cast<half*>(partials) + dst_off);
                                    if (out_mode == 2) {
                                        __asm__ volatile("" ::: "memory");
                                        __builtin_nontemporal_store(ov, dst);
                                        __asm__ volatile("" ::: "memory");
                                    } else {
                                        *dst = ov;
                                    }
                                }
                            }
                        }
                    }
                    if (ep_p + 1 < EP_PASSES && (ep_p + 1) * EP_ROWS < m_cnt) cta_lds_barrier();
                }
            } else {
            #pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                const int m_cnt = cnt_arr[p];
                if (m_cnt <= 0) break;
                constexpr int kAcc = (STRIPS == 2) ? 1 : 0;       // accumulator strip index is p (512t) or 0 (1024t / BM=128)
                const bool writer = (STRIPS == 2) || (mi_c == p);
                if constexpr (FOLD) {
                    if ((warp_id >> 3) == p) {
                        const int r = (warp_id & 7) * 16 + l16;
                        #pragma unroll
                        for (int n = 0; n < 8; ++n) {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i)
                                smem.ep[r][n * 16 + wmma_acc_row(i, hi)] =
                                    __builtin_bit_cast(int32_t, facc[n / 4][n % 4][i]);
                        }
                    }
                } else if (writer) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int c = warp_n * 64 + ni * 16 + l16;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int r = (warp_m & 7) * 16 + wmma_acc_row(i, hi);
                            if constexpr (PER_KB) {
                                smem.ep[r][c] = __builtin_bit_cast(int32_t, facc[kAcc * p][ni][i]);
                            } else {
                                smem.ep[r][c] = wacc[kAcc * p][ni][i];
                            }
                        }
                    }
                }
                cta_lds_barrier();

                #pragma unroll
                for (int rr = 0; rr < EP_RW; ++rr) {
                    const int ep_r = warp_id * EP_RW + rr;
                    if (ep_r < m_cnt) {
                        const int pair_w = uniq_pairs[(u + p) * tile_m + ep_r];
                        // PER_KB already folded every half-slot's own s_x and zero-point
                        // correction into facc, so the epilogue applies only SW (and svh).
                        float sx = 1.0f;
                        float v0, v1, v2, v3;
                        if constexpr (PER_KB) {
                            const float4 q = *reinterpret_cast<const float4*>(&smem.ep[ep_r][col4]);
                            v0 = q.x; v1 = q.y; v2 = q.z; v3 = q.w;
                        } else {
                            const uint8_t* row0 = q_base[p] + static_cast<size_t>(ep_r) * 256ULL;
                            sx = __ldg(reinterpret_cast<const float*>(row0 + 128));
                            const int32_t rs = __ldg(reinterpret_cast<const int32_t*>(row0 + 132));
                            const int4 q = *reinterpret_cast<const int4*>(&smem.ep[ep_r][col4]);
                            const float rs_zw = static_cast<float>(rs) * EXL3_MUL1_ZW_U8_F32;
                            v0 = static_cast<float>(q.x) - rs_zw;
                            v1 = static_cast<float>(q.y) - rs_zw;
                            v2 = static_cast<float>(q.z) - rs_zw;
                            v3 = static_cast<float>(q.w) - rs_zw;
                        }
                        if (out_mode == 0) {
                            const size_t dst_off = static_cast<size_t>(pair_w) * L + bn + col4;
                            *reinterpret_cast<float4*>(partials + dst_off) = make_float4(
                                v0 * (sx * EXL3_MUL1_SW_U8_F32),
                                v1 * (sx * EXL3_MUL1_SW_U8_F32),
                                v2 * (sx * EXL3_MUL1_SW_U8_F32),
                                v3 * (sx * EXL3_MUL1_SW_U8_F32));
                        } else {
                            wht128_warp_f32(v0, v1, v2, v3, lane_id);
                            v0 *= sx * sw_sv0;
                            v1 *= sx * sw_sv1;
                            v2 *= sx * sw_sv2;
                            v3 *= sx * sw_sv3;
                            if (out_mode == 3) {
                                const float wt = __ldg(topk_w + pair_w);
                                float* y = partials + static_cast<size_t>(pair_w / K) * L + bn + col4;
                                exl3_w94_atomic_add_y<FAST_F32_ATOMIC>(y + 0, v0 * wt);
                                exl3_w94_atomic_add_y<FAST_F32_ATOMIC>(y + 1, v1 * wt);
                                exl3_w94_atomic_add_y<FAST_F32_ATOMIC>(y + 2, v2 * wt);
                                exl3_w94_atomic_add_y<FAST_F32_ATOMIC>(y + 3, v3 * wt);
                            } else {
                                const size_t dst_off = static_cast<size_t>(pair_w) * L + bn + col4;
                                const half2 o[2] = {__floats2half2_rn(v0, v1), __floats2half2_rn(v2, v3)};
                                const uint64_t ov = __builtin_bit_cast(uint64_t, o);
                                uint64_t* dst = reinterpret_cast<uint64_t*>(reinterpret_cast<half*>(partials) + dst_off);
                                if (out_mode == 2) {
                                    __asm__ volatile("" ::: "memory");
                                    __builtin_nontemporal_store(ov, dst);
                                    __asm__ volatile("" ::: "memory");
                                } else {
                                    *dst = ov;
                                }
                            }
                        }
                    }
                }
                if constexpr (PAIRS == 2) {
                    if (p == 0 && cnt_arr[1] > 0) cta_lds_barrier();
                }
            }
            }
        }
        if (u_raw + static_cast<int>(gridDim.y) < n_uniq) cta_lds_barrier();
    }
}

template <bool INTERLEAVE, bool PER_KB = false, bool FOLD = false, int BM = 256, bool FAST_F32_ATOMIC = false>
__global__ __launch_bounds__((BM == 256 && PER_KB && !FOLD) ? 1024 : 512, (BM == 256 && PER_KB) ? 1 : 2)
void exl3_moe_w2_iu8_bm256_k15_kernel(
    const uint8_t* __restrict__ a1_q_blk,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    const int32_t* __restrict__ uniq_pairs,
    int tile_m,
    const uint8_t* __restrict__ experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    float* __restrict__ partials,
    int E,
    int out_mode,
    const float* __restrict__ topk_w,
    int K,
    size_t off_w2_bits = 0,
    int filter_bits = 0
) {
    exl3_moe_w2_iu8_bm256_body<15, INTERLEAVE, PER_KB, FOLD, BM, false, FAST_F32_ATOMIC>(
        a1_q_blk, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs,
        tile_m, experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
}

template <bool INTERLEAVE, bool PER_KB = false, bool FOLD = false, int BM = 256, bool FAST_F32_ATOMIC = false>
__global__ __launch_bounds__((BM == 256 && PER_KB && !FOLD) ? 1024 : 512, (BM == 256 && PER_KB) ? 1 : 2)
void exl3_moe_w2_iu8_bm256_k2_kernel(
    const uint8_t* __restrict__ a1_q_blk,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    const int32_t* __restrict__ uniq_pairs,
    int tile_m,
    const uint8_t* __restrict__ experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    float* __restrict__ partials,
    int E,
    int out_mode,
    const float* __restrict__ topk_w,
    int K,
    size_t off_w2_bits = 0,
    int filter_bits = 0
) {
    exl3_moe_w2_iu8_bm256_body<2, INTERLEAVE, PER_KB, FOLD, BM, false, FAST_F32_ATOMIC>(
        a1_q_blk, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs,
        tile_m, experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
}

// Wave-91 Track 3 (W91-P1): Dedicated pure-rate W2 IU8 kernels with W89-style Zero-Copy
// bank-colored A[3]/B[2][4] ring, 512T, min_warps_per_eu=8 (2 CTAs/WGP, <=192V),
// PER_KB=false / FOLD=false (pure INT32 K-loop), BM=128 LDS=32,768 B.
template <bool INTERLEAVE, int BM, bool FAST_F32_ATOMIC = false>
__global__ __launch_bounds__(512, 8)
void exl3_moe_w91_w2_iu8_k15_kernel(
    const uint8_t* __restrict__ a1_q_blk,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    const int32_t* __restrict__ uniq_pairs,
    int tile_m,
    const uint8_t* __restrict__ experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    float* __restrict__ partials,
    int E,
    int out_mode,
    const float* __restrict__ topk_w,
    int K,
    size_t off_w2_bits = 0,
    int filter_bits = 0
) {
    static_assert(BM == 256 || BM == 128, "W91 W2 IU8 supports BM=256 and BM=128");
    exl3_moe_w2_iu8_bm256_body<15, INTERLEAVE, false, false, BM, true, FAST_F32_ATOMIC>(
        a1_q_blk, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs,
        tile_m, experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
}

template <bool INTERLEAVE, int BM, bool FAST_F32_ATOMIC = false>
__global__ __launch_bounds__(512, 8)
void exl3_moe_w91_w2_iu8_k2_kernel(
    const uint8_t* __restrict__ a1_q_blk,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    const int32_t* __restrict__ uniq_pairs,
    int tile_m,
    const uint8_t* __restrict__ experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    float* __restrict__ partials,
    int E,
    int out_mode,
    const float* __restrict__ topk_w,
    int K,
    size_t off_w2_bits = 0,
    int filter_bits = 0
) {
    static_assert(BM == 256 || BM == 128, "W91 W2 IU8 supports BM=256 and BM=128");
    exl3_moe_w2_iu8_bm256_body<2, INTERLEAVE, false, false, BM, true, FAST_F32_ATOMIC>(
        a1_q_blk, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs,
        tile_m, experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
}

// ============================================================================
// Wave-80 Pillar 1-B: Single-Pass Unified K_BITS=215 Routed MoE W2 IU8 WMMA
//   - Single-pass SGPR-branched {15, 2} decode (0 2nd launch, 0% tile discard)
//   - BM=256 (512T, 65,536 B LDS, 2 CTAs/WGP), BM=128 (512T, 32,768 B LDS, 2 CTAs/WGP),
//     BM=64 (256T, 24,576 B LDS, 5 CTAs/WGP)
//   - Compact STRIPS==1 4-bank-free WMMA palette (v[0:58] vs v[0:98])
//   - Pure INT32 K-loop (zero inner-loop FP32 FOLD drains) + single-pass in-place quant
//   - Strictly flat pointer/scalar kernel parameters -> 0 Arg::Opaque!
// ============================================================================
#define EXL3_W80_IU8_WMMA_CASE(MVAL, NVAL, AVAL, BVAL, CR, AR, BR) \
    if constexpr (MI == (MVAL) && NI == (NVAL) && A_SLOT == (AVAL) && B_SLOT == (BVAL)) { \
        asm("v_wmma_i32_16x16x16_iu8 %0, %1, %2, %0 neg_lo:[1,0,0]" \
            : "+{" CR "}"(c) : "{" AR "}"(a), "{" BR "}"(b)); \
    }

template <int STRIPS, int MI, int NI, int A_SLOT, int B_SLOT>
__device__ __forceinline__ exl3_i32x8_t exl3_w80_wmma_iu8_bank_free(
    exl3_i8x16_t a, exl3_i8x16_t b, exl3_i32x8_t c
) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(NEFON_DISABLE_IU8_WMMA_BANK_COLOR) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    if constexpr (STRIPS == 2) {
        EXL3_W80_IU8_WMMA_CASE(0, 0, 0, 0, "v[0:7]",   "v[66:69]", "v[83:86]")
        else EXL3_W80_IU8_WMMA_CASE(0, 1, 0, 1, "v[8:15]",  "v[66:69]", "v[87:90]")
        else EXL3_W80_IU8_WMMA_CASE(0, 2, 0, 2, "v[16:23]", "v[66:69]", "v[91:94]")
        else EXL3_W80_IU8_WMMA_CASE(0, 3, 0, 3, "v[24:31]", "v[66:69]", "v[95:98]")
        else EXL3_W80_IU8_WMMA_CASE(1, 0, 0, 0, "v[32:39]", "v[70:73]", "v[83:86]")
        else EXL3_W80_IU8_WMMA_CASE(1, 1, 0, 1, "v[40:47]", "v[70:73]", "v[87:90]")
        else EXL3_W80_IU8_WMMA_CASE(1, 2, 0, 2, "v[48:55]", "v[70:73]", "v[91:94]")
        else EXL3_W80_IU8_WMMA_CASE(1, 3, 0, 3, "v[56:63]", "v[70:73]", "v[95:98]")
        else EXL3_W80_IU8_WMMA_CASE(0, 0, 1, 0, "v[0:7]",   "v[74:77]", "v[83:86]")
        else EXL3_W80_IU8_WMMA_CASE(0, 1, 1, 1, "v[8:15]",  "v[74:77]", "v[87:90]")
        else EXL3_W80_IU8_WMMA_CASE(0, 2, 1, 2, "v[16:23]", "v[74:77]", "v[91:94]")
        else EXL3_W80_IU8_WMMA_CASE(0, 3, 1, 3, "v[24:31]", "v[74:77]", "v[95:98]")
        else EXL3_W80_IU8_WMMA_CASE(1, 0, 1, 0, "v[32:39]", "v[78:81]", "v[83:86]")
        else EXL3_W80_IU8_WMMA_CASE(1, 1, 1, 1, "v[40:47]", "v[78:81]", "v[87:90]")
        else EXL3_W80_IU8_WMMA_CASE(1, 2, 1, 2, "v[48:55]", "v[78:81]", "v[91:94]")
        else EXL3_W80_IU8_WMMA_CASE(1, 3, 1, 3, "v[56:63]", "v[78:81]", "v[95:98]")
        else { c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, c, false); }
    } else {
        // Compact STRIPS==1 bank-free palette: C mod4==0, A mod4==2, B mod4==3 (0/64 conflicts!)
        EXL3_W80_IU8_WMMA_CASE(0, 0, 0, 0, "v[0:7]",   "v[34:37]", "v[43:46]")
        else EXL3_W80_IU8_WMMA_CASE(0, 1, 0, 1, "v[8:15]",  "v[34:37]", "v[47:50]")
        else EXL3_W80_IU8_WMMA_CASE(0, 2, 0, 2, "v[16:23]", "v[34:37]", "v[51:54]")
        else EXL3_W80_IU8_WMMA_CASE(0, 3, 0, 3, "v[24:31]", "v[34:37]", "v[55:58]")
        else EXL3_W80_IU8_WMMA_CASE(0, 0, 1, 0, "v[0:7]",   "v[38:41]", "v[43:46]")
        else EXL3_W80_IU8_WMMA_CASE(0, 1, 1, 1, "v[8:15]",  "v[38:41]", "v[47:50]")
        else EXL3_W80_IU8_WMMA_CASE(0, 2, 1, 2, "v[16:23]", "v[38:41]", "v[51:54]")
        else EXL3_W80_IU8_WMMA_CASE(0, 3, 1, 3, "v[24:31]", "v[38:41]", "v[55:58]")
        else { c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, c, false); }
    }
    return c;
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, c, false);
#endif
}
#undef EXL3_W80_IU8_WMMA_CASE

template <int BM>
struct Exl3MoeW2Unified215Smem;

template <>
struct alignas(16) Exl3MoeW2Unified215Smem<256> {
    static constexpr int kEpRows = 128;
    union {
        struct {
            int8_t  A[2][256][64]; // 32,768 B
            uint8_t B[2][128][64]; // 16,384 B -> 49,152 B
        } gemm;
        int32_t ep[128][128];      // 65,536 B (2 CTAs/WGP)
    };
};
static_assert(sizeof(Exl3MoeW2Unified215Smem<256>) == 65536u, "BM=256 LDS must be 65,536 B");

template <>
struct alignas(16) Exl3MoeW2Unified215Smem<128> {
    static constexpr int kEpRows = 64;
    union {
        struct {
            int8_t  A[2][128][64]; // 16,384 B
            uint8_t B[2][128][64]; // 16,384 B -> 32,768 B
        } gemm;
        int32_t ep[64][128];       // 32,768 B (up to 4 CTAs/WGP on LDS)
    };
};
static_assert(sizeof(Exl3MoeW2Unified215Smem<128>) == 32768u, "BM=128 LDS must be 32,768 B");

template <>
struct alignas(16) Exl3MoeW2Unified215Smem<64> {
    static constexpr int kEpRows = 32;
    union {
        struct {
            int8_t  A[2][64][64];  //  8,192 B
            uint8_t B[2][128][64]; // 16,384 B -> 24,576 B (5 CTAs/WGP on LDS!)
        } gemm;
        int32_t ep[32][128];       // 16,384 B <= 24,576 B
    };
};
static_assert(sizeof(Exl3MoeW2Unified215Smem<64>) == 24576u, "BM=64 LDS must be 24,576 B");

__device__ __forceinline__ void exl3_w80_decode_215_u8_1tile(
    uint32_t d0, uint32_t d1, uint32_t fsh, bool is_k15,
    uint16_t& p0, uint16_t& p1, uint16_t& p2, uint16_t& p3
) {
    const uint32_t u = __funnelshift_r(d1, d0, fsh);
    uint32_t a0, a1, a2, a3, a4, a5;
    if (is_k15) {
        a0 = u << 5;  a1 = u << 7;
        a2 = u << 8;  a3 = u << 10;
        a4 = u << 11; a5 = u << 13;
    } else {
        a0 = u << 2;  a1 = u << 4;
        a2 = u << 6;  a3 = u << 8;
        a4 = u << 10; a5 = u << 12;
    }
    p0 = exl3_mul1_direct_u8_pair<true, true>(a0, a1);
    p2 = exl3_mul1_direct_u8_pair<true, true>(a2, a3);
    p1 = exl3_mul1_direct_u8_pair<true, true>(a4, a5);
    p3 = exl3_mul1_direct_u8_pair<true, false>(u << 14, u);
}

template <int PAIRS>
__global__ __launch_bounds__(256, 8)
void exl3_moe_w2_iu8_215_quant_inplace_kernel(
    half* __restrict__ a1_blk_inplace,
    const float* __restrict__ d_a1_row_absmax,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    int E
) {
    static_assert(PAIRS == 1 || PAIRS == 2, "PAIRS must be 1 or 2");
    const int n_uniq = *num_uniq;
    if (n_uniq <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kb   = tid >> 3;         // 0..31 (32 * 128 = 4096)
    const int col  = (tid & 7) << 4;   // 0, 16, ..., 112

    auto max_h2 = [](float mx, uint32_t h2u) -> float {
        const float2 f = __half22float2(*reinterpret_cast<const half2*>(&h2u));
        return fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
    };
    auto quant_pack4 = [](uint32_t h2_0, uint32_t h2_1, float inv_s, int32_t& lsum) -> uint32_t {
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h2_0));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h2_1));
        const int32_t q0 = max(-127, min(127, __float2int_rn(f0.x * inv_s)));
        const int32_t q1 = max(-127, min(127, __float2int_rn(f0.y * inv_s)));
        const int32_t q2 = max(-127, min(127, __float2int_rn(f1.x * inv_s)));
        const int32_t q3 = max(-127, min(127, __float2int_rn(f1.y * inv_s)));
        lsum += (q0 + q1 + q2 + q3);
        return (static_cast<uint32_t>(q0) & 0xFFu) |
               ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
               ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
               ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    };

    __shared__ float   s_red[8];
    __shared__ int32_t s_ired[8];
    __shared__ float   s_inv_scale;

    for (int u_raw = static_cast<int>(blockIdx.y); u_raw < n_uniq; u_raw += static_cast<int>(gridDim.y)) {
        const int u = uniq_idx ? uniq_idx[u_raw] : u_raw;
        const int e = uniq_e[u];
        const int cnt0 = uniq_cnt[u];
        if (e < 0 || e >= E || cnt0 <= 0) continue;
        const int cnt1  = (PAIRS == 2) ? uniq_cnt[u + 1]  : 0;
        const int base0 = uniq_base[u];
        const int base1 = (PAIRS == 2) ? uniq_base[u + 1] : base0;
        const int total_r = cnt0 + ((PAIRS == 2 && cnt1 > 0) ? cnt1 : 0);

        for (int rr = static_cast<int>(blockIdx.x); rr < total_r; rr += static_cast<int>(gridDim.x)) {
            const bool is_t1 = (PAIRS == 2) && (rr >= cnt0);
            const int cnt    = is_t1 ? cnt1 : cnt0;
            const int r      = is_t1 ? (rr - cnt0) : rr;
            const int base   = is_t1 ? base1 : base0;
            uint8_t* blk_b = reinterpret_cast<uint8_t*>(a1_blk_inplace + static_cast<size_t>(base) * 4096ULL);
            uint8_t* slot  = blk_b + (static_cast<size_t>(kb) * static_cast<size_t>(cnt) + static_cast<size_t>(r)) * 256ULL;

            const uint4 v0 = *reinterpret_cast<const uint4*>(slot + (col << 1));
            const uint4 v1 = *reinterpret_cast<const uint4*>(slot + (col << 1) + 16);

            float inv_s = 0.0f;
            if (d_a1_row_absmax != nullptr) {
                const float mx = __ldg(d_a1_row_absmax + static_cast<size_t>(base + r));
                inv_s = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                if (tid == 0) {
                    uint8_t* row0 = blk_b + static_cast<size_t>(r) * 256ULL;
                    *reinterpret_cast<float*>(row0 + 128) = mx * (1.0f / 127.0f);
                }
            } else {
                float local_max = 0.0f;
                local_max = max_h2(local_max, v0.x);
                local_max = max_h2(local_max, v0.y);
                local_max = max_h2(local_max, v0.z);
                local_max = max_h2(local_max, v0.w);
                local_max = max_h2(local_max, v1.x);
                local_max = max_h2(local_max, v1.y);
                local_max = max_h2(local_max, v1.z);
                local_max = max_h2(local_max, v1.w);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
                }
                if (lane == 0) s_red[warp] = local_max;
                __syncthreads();
                if (tid == 0) {
                    float mx = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
                    uint8_t* row0 = blk_b + static_cast<size_t>(r) * 256ULL;
                    *reinterpret_cast<float*>(row0 + 128) = mx * (1.0f / 127.0f);
                    s_inv_scale = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                }
                __syncthreads();
                inv_s = s_inv_scale;
            }

            int32_t local_sum = 0;
            const uint32_t p0 = quant_pack4(v0.x, v0.y, inv_s, local_sum);
            const uint32_t p1 = quant_pack4(v0.z, v0.w, inv_s, local_sum);
            const uint32_t p2 = quant_pack4(v1.x, v1.y, inv_s, local_sum);
            const uint32_t p3 = quant_pack4(v1.z, v1.w, inv_s, local_sum);
            *reinterpret_cast<uint4*>(slot + col) = make_uint4(p0, p1, p2, p3);

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
            }
            if (lane == 0) s_ired[warp] = local_sum;
            __syncthreads();
            if (tid == 0) {
                int32_t sum = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum += s_ired[w];
                uint8_t* row0 = blk_b + static_cast<size_t>(r) * 256ULL;
                *reinterpret_cast<int32_t*>(row0 + 132) = sum;
            }
            if (rr + static_cast<int>(gridDim.x) < total_r) __syncthreads();
        }
        __syncthreads();
    }
}

template <int BM, bool INTERLEAVE, bool FAST_F32_ATOMIC = false>
__global__ __launch_bounds__((BM == 64) ? 256 : 512, (BM == 64) ? 10 : 8)
void exl3_moe_w2_iu8_215_unified_kernel(
    const uint8_t* __restrict__ a1_q_blk,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    const int32_t* __restrict__ uniq_pairs,
    int tile_m,
    const uint8_t* __restrict__ experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    size_t off_w2_bits,
    int default_bits,
    float* __restrict__ partials,
    int E,
    int out_mode,
    const float* __restrict__ topk_w,
    int K
) {
    static_assert(BM == 256 || BM == 128 || BM == 64, "BM must be 256, 128, or 64");
    constexpr int FF        = 4096;
    constexpr int L         = 768;
    constexpr int BK        = 64;
    constexpr int T         = (BM == 64) ? 256 : 512;
    constexpr int WAVES     = T / 32;
    constexpr int WPN       = WAVES / 8;
    constexpr int SUB       = 32 / WAVES;
    constexpr int PAIRS     = (BM == 256) ? 2 : 1;
    constexpr int STRIPS    = (BM == 256) ? 2 : 1;
    constexpr int A_ROWS    = T / 4;
    constexpr int A_PASS    = BM / A_ROWS;
    constexpr int EP_ROWS   = Exl3MoeW2Unified215Smem<BM>::kEpRows;
    constexpr int EP_PASSES = (BM == 256) ? 2 : (BM / EP_ROWS);
    constexpr int EP_RW     = EP_ROWS / WAVES;
    static_assert(16 * (WAVES / 2) * STRIPS == BM, "row coverage");
    static_assert(8 * WPN * SUB == 32, "32 B tiles per BK=64 step");
    static_assert(A_ROWS * A_PASS == BM, "A loader coverage");
    static_assert(EP_RW * WAVES == EP_ROWS, "epilogue row coverage");

    const int n_uniq = *num_uniq;
    if (n_uniq <= 0) return;

    __shared__ Exl3MoeW2Unified215Smem<BM> smem;
    const int tid = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    const int warp_id = __builtin_amdgcn_readfirstlane(tid >> 5);
#else
    const int warp_id = tid >> 5;
#endif
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int nb     = static_cast<int>(blockIdx.x);
    const int bn     = nb << 7;
    if (bn >= L) return;

    const int nt_loc = warp_id / WPN;
    const int kt_loc = warp_id % WPN;
    const int n_tiles_total = L >> 4; // 48
    const int nt_base = bn >> 4;

    for (int u_raw = static_cast<int>(blockIdx.y); u_raw < n_uniq; u_raw += static_cast<int>(gridDim.y)) {
#if defined(__HIP_DEVICE_COMPILE__)
        const int u     = __builtin_amdgcn_readfirstlane(uniq_idx ? uniq_idx[u_raw] : u_raw);
        const int e     = __builtin_amdgcn_readfirstlane(uniq_e[u]);
        const int cnt0  = __builtin_amdgcn_readfirstlane(uniq_cnt[u]);
        const int base0 = __builtin_amdgcn_readfirstlane(uniq_base[u]);
        const int cnt1  = (PAIRS == 2) ? __builtin_amdgcn_readfirstlane(uniq_cnt[u + 1])  : 0;
        const int base1 = (PAIRS == 2) ? __builtin_amdgcn_readfirstlane(uniq_base[u + 1]) : base0;
#else
        const int u     = uniq_idx ? uniq_idx[u_raw] : u_raw;
        const int e     = uniq_e[u];
        const int cnt0  = uniq_cnt[u];
        const int base0 = uniq_base[u];
        const int cnt1  = (PAIRS == 2) ? uniq_cnt[u + 1]  : 0;
        const int base1 = (PAIRS == 2) ? uniq_base[u + 1] : base0;
#endif
        bool valid_tile = (e >= 0 && e < E && cnt0 > 0);
        const uint16_t* trellis = nullptr;
        const half* svh = nullptr;
        int32_t ex_bits = default_bits;

        if (valid_tile) {
            const uint8_t* ex_ptr = experts_dev + static_cast<size_t>(e) * expert_stride;
            if (off_w2_bits != 0) {
                ex_bits = *reinterpret_cast<const int32_t*>(ex_ptr + off_w2_bits);
            }
            if (ex_bits != 15 && ex_bits != 2) {
                valid_tile = false;
            } else {
                trellis = *reinterpret_cast<const uint16_t* const*>(ex_ptr + off_w2_trellis);
                svh     = *reinterpret_cast<const half* const*>(ex_ptr + off_w2_svh);
                if (!trellis || (out_mode != 0 && !svh)) valid_tile = false;
            }
        }

        if (valid_tile) {
#if defined(__HIP_DEVICE_COMPILE__)
            const int32_t bits_sgpr = __builtin_amdgcn_readfirstlane(ex_bits);
            const bool is_k15 = (bits_sgpr == 15);
#else
            const bool is_k15 = (ex_bits == 15);
#endif
            const uint32_t tile_u32      = is_k15 ? 12u : 16u;
            const size_t   kt_stride_u32 = static_cast<size_t>(n_tiles_total) * static_cast<size_t>(tile_u32);

            const uint32_t* tp_col = reinterpret_cast<const uint32_t*>(trellis) +
                                     static_cast<size_t>(kt_loc) * kt_stride_u32 +
                                     static_cast<size_t>(nt_base + nt_loc) * static_cast<size_t>(tile_u32);
#if EXL3_HAS_RAW_BUF_B32_B64
            const exl3_buf_rsrc_u32_t tp_rsrc = exl3_make_buf_rsrc_u32(tp_col);
            const uint32_t kt_step_b     = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
            const uint32_t kt_step_wpn_b = kt_step_b * static_cast<uint32_t>(WPN);
            const uint32_t kt_step4_b    = kt_step_b << 2;
#endif

            auto run_tile_slice = [&](int m_off) {
                int tid_nh = tid;
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(tid_nh));
#endif
                const int lane_id  = tid_nh & 31;
                const int l16      = lane_id & 15;
                const int hi       = lane_id >> 4;
                const int group_id = lane_id >> 2;
                const int tid_in_g = lane_id & 3;
                const int k_in8    = tid_in_g * 2;
                const int r_a      = tid_nh >> 2;
                const int c16      = tid_nh & 3;
                const int c_a      = c16 << 4;
                const int a_swz    = exl3_mr_wht_swz_c16(r_a, c16);
                const int bn0      = nt_loc * 16 + group_id;
                const int bn1      = bn0 + 8;
                const bool even_lane = (lane_id & 1) == 0;
                const int ar0      = warp_m * 16 + l16;
                const int br0      = warp_n * 64 + l16;

                const BiasFreeLanePlan<15> bf_pl15 = make_biasfree_lane_plan<15>(lane_id);
                const uint32_t w2_lo   = static_cast<uint32_t>(lane_id >> 1);
                const uint32_t w2_prev = (w2_lo + 15u) & 15u;
                const uint32_t w0_off  = is_k15 ? bf_pl15.off[0] : w2_prev;
                const uint32_t w1_off  = is_k15 ? bf_pl15.off[1] : w2_lo;
                const uint32_t fsh     = is_k15 ? bf_pl15.sh[0]  : ((lane_id & 1) ? 0u : 16u);

                exl3_i32x8_t wacc[STRIPS][4];
                #pragma unroll
                for (int mi = 0; mi < STRIPS; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        wacc[mi][ni] = exl3_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    }
                }

                const uint8_t* q_base[PAIRS];
                int cnt_arr[PAIRS];
                size_t a_kb_stride[PAIRS];
                bool v_a[PAIRS];
                const uint8_t* a_row0[PAIRS];
                const int rrow = (BM == 64) ? (m_off + r_a) : (r_a & 127);
                #pragma unroll
                for (int s = 0; s < PAIRS; ++s) {
                    const int b_s  = (s == 0) ? base0 : base1;
                    cnt_arr[s]     = (s == 0) ? cnt0 : ((cnt1 > 0) ? cnt1 : 0);
                    q_base[s]      = a1_q_blk + static_cast<size_t>(b_s) * (FF * 2ULL);
                    a_kb_stride[s] = static_cast<size_t>(cnt_arr[s]) * 256ULL;
                    v_a[s]         = (rrow < cnt_arr[s]);
                    a_row0[s]      = v_a[s] ? (q_base[s] + static_cast<size_t>(rrow) * 256ULL + c_a) : q_base[s];
                }

                auto issue_a_loads = [&](int kb_idx, uint4 a_pf[A_PASS]) {
                    const size_t kb     = static_cast<size_t>(kb_idx >> 1);
                    const size_t k_half = static_cast<size_t>(kb_idx & 1) << 6;
                    #pragma unroll
                    for (int p = 0; p < A_PASS; ++p) {
                        const int s = (PAIRS == 1) ? 0 : ((r_a + p * A_ROWS) >> 7);
                        a_pf[p] = v_a[s]
                            ? __ldg(reinterpret_cast<const uint4*>(a_row0[s] + kb * a_kb_stride[s] + k_half))
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                };
                auto store_a_tile = [&](int buf, const uint4 a_pf[A_PASS]) {
                    #pragma unroll
                    for (int p = 0; p < A_PASS; ++p) {
                        *reinterpret_cast<uint4*>(&smem.gemm.A[buf][r_a + p * A_ROWS][a_swz]) = a_pf[p];
                    }
                };
                auto issue_b_loads = [&](int kb_idx, uint32_t d0[SUB], uint32_t d1[SUB]) {
                    #pragma unroll
                    for (int sub = 0; sub < SUB; ++sub) {
#if EXL3_HAS_RAW_BUF_B32_B64
                        const uint32_t soff_b = static_cast<uint32_t>(kb_idx) * kt_step4_b +
                                                static_cast<uint32_t>(sub) * kt_step_wpn_b;
                        d0[sub] = exl3_bf_load_u32_rsrc(tp_rsrc, w0_off, soff_b);
                        d1[sub] = exl3_bf_load_u32_rsrc(tp_rsrc, w1_off, soff_b);
#else
                        const uint32_t* tp = tp_col + static_cast<size_t>(kb_idx * 4 + sub * WPN) * kt_stride_u32;
                        d0[sub] = __ldg(tp + w0_off);
                        d1[sub] = __ldg(tp + w1_off);
#endif
                    }
                };
                auto unpack_store_b_tile = [&](int buf, const uint32_t d0[SUB], const uint32_t d1[SUB]) {
                    #pragma unroll
                    for (int sub = 0; sub < SUB; ++sub) {
                        uint16_t p0, p1, p2, p3;
                        exl3_w80_decode_215_u8_1tile(d0[sub], d1[sub], fsh, is_k15, p0, p1, p2, p3);
                        const uint32_t u_p0 = static_cast<uint32_t>(p0);
                        const uint32_t u_p1 = static_cast<uint32_t>(p1);
                        const uint32_t u_p2 = static_cast<uint32_t>(p2);
                        const uint32_t u_p3 = static_cast<uint32_t>(p3);
                        const uint32_t q_p0 = __shfl_xor_sync(0xFFFFFFFFu, u_p0, 1);
                        const uint32_t q_p1 = __shfl_xor_sync(0xFFFFFFFFu, u_p1, 1);
                        const uint32_t q_p2 = __shfl_xor_sync(0xFFFFFFFFu, u_p2, 1);
                        const uint32_t q_p3 = __shfl_xor_sync(0xFFFFFFFFu, u_p3, 1);
                        if (even_lane) {
                            const int bo = exl3_mr_wht_swz_c16(bn0, kt_loc + sub * WPN) + k_in8;
                            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][bo])     = u_p0 | (q_p0 << 16);
                            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][bo])     = u_p1 | (q_p1 << 16);
                            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][bo + 8]) = u_p2 | (q_p2 << 16);
                            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][bo + 8]) = u_p3 | (q_p3 << 16);
                        }
                    }
                };

                constexpr int n_k64 = FF / BK; // 64
                uint4 a_pf[A_PASS];
                uint32_t d0[SUB], d1[SUB];

                auto compute_k64_tile_stage = [&]<bool STAGE>(int cur, int nxt) {
                    exl3_i8x16_t fa0[2], fa1[2];
                    exl3_i8x16_t fb[4];
                    fa0[0] = *reinterpret_cast<const exl3_i8x16_t*>(&smem.gemm.A[cur][ar0][exl3_mr_wht_swz_c16(l16, 0)]);
                    if constexpr (STRIPS == 2) {
                        fa1[0] = *reinterpret_cast<const exl3_i8x16_t*>(&smem.gemm.A[cur][128 + ar0][exl3_mr_wht_swz_c16(l16, 0)]);
                    }
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int swz = exl3_mr_wht_swz_c16(l16, ks);
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            fb[ni] = *reinterpret_cast<const exl3_i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][swz]);
                        }
                        if (ks + 1 < 4) {
                            const int nxt_a = (ks + 1) & 1;
                            const int nswz  = exl3_mr_wht_swz_c16(l16, ks + 1);
                            fa0[nxt_a] = *reinterpret_cast<const exl3_i8x16_t*>(&smem.gemm.A[cur][ar0][nswz]);
                            if constexpr (STRIPS == 2) {
                                fa1[nxt_a] = *reinterpret_cast<const exl3_i8x16_t*>(&smem.gemm.A[cur][128 + ar0][nswz]);
                            }
                        }
                        auto run_ks = [&]<int KS>() {
                            constexpr int A_SLOT = KS & 1;
                            wacc[0][0] = exl3_w80_wmma_iu8_bank_free<STRIPS, 0, 0, A_SLOT, 0>(fa0[A_SLOT], fb[0], wacc[0][0]);
                            if constexpr (STRIPS == 2) {
                                wacc[1][0] = exl3_w80_wmma_iu8_bank_free<STRIPS, 1, 0, A_SLOT, 0>(fa1[A_SLOT], fb[0], wacc[1][0]);
                            }
                            wacc[0][1] = exl3_w80_wmma_iu8_bank_free<STRIPS, 0, 1, A_SLOT, 1>(fa0[A_SLOT], fb[1], wacc[0][1]);
                            if constexpr (STRIPS == 2) {
                                wacc[1][1] = exl3_w80_wmma_iu8_bank_free<STRIPS, 1, 1, A_SLOT, 1>(fa1[A_SLOT], fb[1], wacc[1][1]);
                            }
                            wacc[0][2] = exl3_w80_wmma_iu8_bank_free<STRIPS, 0, 2, A_SLOT, 2>(fa0[A_SLOT], fb[2], wacc[0][2]);
                            if constexpr (STRIPS == 2) {
                                wacc[1][2] = exl3_w80_wmma_iu8_bank_free<STRIPS, 1, 2, A_SLOT, 2>(fa1[A_SLOT], fb[2], wacc[1][2]);
                            }
                            wacc[0][3] = exl3_w80_wmma_iu8_bank_free<STRIPS, 0, 3, A_SLOT, 3>(fa0[A_SLOT], fb[3], wacc[0][3]);
                            if constexpr (STRIPS == 2) {
                                wacc[1][3] = exl3_w80_wmma_iu8_bank_free<STRIPS, 1, 3, A_SLOT, 3>(fa1[A_SLOT], fb[3], wacc[1][3]);
                            }
                        };
                        if (ks == 0) run_ks.template operator()<0>();
                        else if (ks == 1) run_ks.template operator()<1>();
                        else if (ks == 2) run_ks.template operator()<2>();
                        else run_ks.template operator()<3>();
                        if constexpr (STAGE) {
                            if (ks == 2) {
                                asm volatile("" ::: "memory");
                                store_a_tile(nxt, a_pf);
                                unpack_store_b_tile(nxt, d0, d1);
                            }
                        }
                    }
                };

                issue_b_loads(0, d0, d1);
                issue_a_loads(0, a_pf);
                asm volatile("" ::: "memory");
                store_a_tile(0, a_pf);
                unpack_store_b_tile(0, d0, d1);
                cta_lds_barrier();

                for (int kb_idx = 0; kb_idx + 1 < n_k64; ++kb_idx) {
                    const int cur = kb_idx & 1;
                    const int nxt = cur ^ 1;
                    issue_b_loads(kb_idx + 1, d0, d1);
                    issue_a_loads(kb_idx + 1, a_pf);
                    asm volatile("" ::: "memory");
                    if constexpr (INTERLEAVE) {
                        compute_k64_tile_stage.template operator()<true>(cur, nxt);
                    } else {
                        compute_k64_tile_stage.template operator()<false>(cur, nxt);
                        asm volatile("" ::: "memory");
                        store_a_tile(nxt, a_pf);
                        unpack_store_b_tile(nxt, d0, d1);
                    }
                    cta_lds_barrier();
                }
                compute_k64_tile_stage.template operator()<false>((n_k64 - 1) & 1, 0);
                cta_lds_barrier();

                const int col4 = lane_id << 2;
                float sw_sv0 = EXL3_MUL1_SW_U8_F32;
                float sw_sv1 = EXL3_MUL1_SW_U8_F32;
                float sw_sv2 = EXL3_MUL1_SW_U8_F32;
                float sw_sv3 = EXL3_MUL1_SW_U8_F32;
                if (out_mode != 0) {
                    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
                    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                    sw_sv0 = EXL3_MUL1_SW_U8_F32 * __low2float(s0);
                    sw_sv1 = EXL3_MUL1_SW_U8_F32 * __high2float(s0);
                    sw_sv2 = EXL3_MUL1_SW_U8_F32 * __low2float(s1);
                    sw_sv3 = EXL3_MUL1_SW_U8_F32 * __high2float(s1);
                }

                #pragma unroll
                for (int ep_p = 0; ep_p < EP_PASSES; ++ep_p) {
                    const int slot_idx = (PAIRS == 2) ? ep_p : 0;
                    const int m_cnt    = cnt_arr[slot_idx];
                    const int row_base = (PAIRS == 2) ? 0 : (m_off + ep_p * EP_ROWS);
                    if (row_base >= m_cnt) break;

                    const bool writer = (PAIRS == 2)
                        ? true
                        : ((warp_m >= ep_p * (EP_ROWS / 16)) && (warp_m < (ep_p + 1) * (EP_ROWS / 16)));
                    if (writer) {
                        const int strip_idx = (STRIPS == 2) ? ep_p : 0;
                        const int wm_loc    = (PAIRS == 2) ? warp_m : (warp_m - ep_p * (EP_ROWS / 16));
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int c = warp_n * 64 + ni * 16 + l16;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const int r = wm_loc * 16 + wmma_acc_row(i, hi);
                                smem.ep[r][c] = wacc[strip_idx][ni][i];
                            }
                        }
                    }
                    cta_lds_barrier();

                    #pragma unroll
                    for (int rr = 0; rr < EP_RW; ++rr) {
                        const int ep_r_loc = warp_id * EP_RW + rr;
                        const int ep_r     = row_base + ep_r_loc;
                        if (ep_r < m_cnt) {
                            const int pair_w = uniq_pairs[static_cast<size_t>(u + slot_idx) * static_cast<size_t>(tile_m) + static_cast<size_t>(ep_r)];
                            const uint8_t* row0 = q_base[slot_idx] + static_cast<size_t>(ep_r) * 256ULL;
                            const float   sx    = __ldg(reinterpret_cast<const float*>(row0 + 128));
                            const int32_t rs    = __ldg(reinterpret_cast<const int32_t*>(row0 + 132));
                            const int4    q     = *reinterpret_cast<const int4*>(&smem.ep[ep_r_loc][col4]);
                            const float   rs_zw = static_cast<float>(rs) * EXL3_MUL1_ZW_U8_F32;
                            float v0 = static_cast<float>(q.x) - rs_zw;
                            float v1 = static_cast<float>(q.y) - rs_zw;
                            float v2 = static_cast<float>(q.z) - rs_zw;
                            float v3 = static_cast<float>(q.w) - rs_zw;
                            if (out_mode == 0) {
                                const size_t dst_off = static_cast<size_t>(pair_w) * L + bn + col4;
                                *reinterpret_cast<float4*>(partials + dst_off) = make_float4(
                                    v0 * (sx * EXL3_MUL1_SW_U8_F32),
                                    v1 * (sx * EXL3_MUL1_SW_U8_F32),
                                    v2 * (sx * EXL3_MUL1_SW_U8_F32),
                                    v3 * (sx * EXL3_MUL1_SW_U8_F32));
                            } else {
                                wht128_warp_f32(v0, v1, v2, v3, lane_id);
                                v0 *= sx * sw_sv0;
                                v1 *= sx * sw_sv1;
                                v2 *= sx * sw_sv2;
                                v3 *= sx * sw_sv3;
                                if (out_mode == 3) {
                                    const float wt = __ldg(topk_w + pair_w);
                                    float* y = partials + static_cast<size_t>(pair_w / K) * L + bn + col4;
                                    exl3_w94_atomic_add_y<FAST_F32_ATOMIC>(y + 0, v0 * wt);
                                    exl3_w94_atomic_add_y<FAST_F32_ATOMIC>(y + 1, v1 * wt);
                                    exl3_w94_atomic_add_y<FAST_F32_ATOMIC>(y + 2, v2 * wt);
                                    exl3_w94_atomic_add_y<FAST_F32_ATOMIC>(y + 3, v3 * wt);
                                } else {
                                    const size_t dst_off = static_cast<size_t>(pair_w) * L + bn + col4;
                                    const half2 o[2] = {__floats2half2_rn(v0, v1), __floats2half2_rn(v2, v3)};
                                    const uint64_t ov = __builtin_bit_cast(uint64_t, o);
                                    uint64_t* dst = reinterpret_cast<uint64_t*>(reinterpret_cast<half*>(partials) + dst_off);
                                    if (out_mode == 2) {
                                        __asm__ volatile("" ::: "memory");
                                        __builtin_nontemporal_store(ov, dst);
                                        __asm__ volatile("" ::: "memory");
                                    } else {
                                        *dst = ov;
                                    }
                                }
                            }
                        }
                    }
                    if (ep_p + 1 < EP_PASSES) {
                        const int next_slot = (PAIRS == 2) ? (ep_p + 1) : 0;
                        const int next_base = (PAIRS == 2) ? 0 : (m_off + (ep_p + 1) * EP_ROWS);
                        if (next_base < cnt_arr[next_slot]) cta_lds_barrier();
                    }
                }
            };

            if constexpr (BM == 64) {
                const int n_m_slices = (cnt0 > 64) ? ((cnt0 + 63) >> 6) : 1;
                for (int ms = 0; ms < n_m_slices; ++ms) {
                    run_tile_slice(ms << 6);
                    if (ms + 1 < n_m_slices) cta_lds_barrier();
                }
            } else {
                run_tile_slice(0);
            }
        }
        if (u_raw + static_cast<int>(gridDim.y) < n_uniq) cta_lds_barrier();
    }
}

// ============================================================================
// W55A L3: routed-MoE W1 BM=256 x BN=128 x BK=64 Direct-IU8 (K_BITS=2, L=768, FF=4096)
// ============================================================================
// Twin of the W2 IU8 kernel above, with the K and N roles swapped (K = L = 768 -> 12 BK=64
// steps, N = FF = 4096 -> 32 CTAs in x) and the 2-bit trellis decoded straight to U8.
//
// Activation ABI: x_q_blk reuses the EXISTING FP16 x_rot_grp allocation byte-for-byte --
// L * sizeof(half) == 1536 == 6 * 256, i.e. the same [pair_base][kb][row][256 B] slot grid the
// fused W1 INT8 a1 epilogue already uses, so there is ZERO workspace resize and ZERO carve
// change. Bytes [0, 128) of a slot hold that 128-column block's INT8; the A loader only ever
// touches those, exactly as issue_a_loads() does for a1.
//
// Quantisation granularity: ONE (s_x, row_sum) per 768-wide row, parked in the otherwise unread
// bytes [128, 136) of the row's kb = 0 slot. W1 therefore needs no per-step flush and no FP32
// accumulator at all: 12 steps x 4 k-frags of 768 columns peak at |768 * 127 * 255| = 24,871,680,
// well inside int32, so the whole GEMM stays in wacc and one dequant runs in the epilogue.
// Verified on CPU (3,145,728 decode states, 0 mismatches; 39.44 dB vs FP32; half-step bound).
//
// Bias handling: (acc - EXL3_MUL1_ZW_U8_F32 * row_sum) applied PRE-WHT is exactly the bias-free
// centering, because ZW * SW == 3.4564 == the constant offset the U8 codebook drops. No a_sum,
// no col-0 compensation, no second KINV -- see the W2 epilogue, which does the same thing.

// K_BITS = 2 windowing helper moved above exl3_moe_w2_iu8_bm256_body for shared K_BITS=2 W2 IU8.

// Per-pair compact INT8 pre-rotation: x_f32[tok] * w1_suh -> WHT-128 -> per-row INT8.
// One warp owns one pair row across ALL L/128 column blocks at once (v[6] in registers), which is
// what makes the single per-row absmax a plain warp reduction. Covers both tiles of a BM=256 hot
// pair (s = 0, 1); bucket 0 keeps using the FP16 prerot kernel over its own disjoint pair range.
// PAIRS = how many consecutive plan entries one tile spans: 2 for the hot BM=256 bucket (entry u
// plus its pair_first partner u+1), 1 for the non-hot BM=128 bucket. PAIRS=1 is what stops
// bucket(0)/bucket(1) from ever reading uniq_cnt[u+1] / uniq_base[u+1], which for a non-hot tile
// belongs to an unrelated tile and past the final plan entry would be out of bounds.
template <int PAIRS = 2>
__global__ __launch_bounds__(256)
void exl3_moe_w1_prerot_x_i8_kernel(
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    const int32_t* __restrict__ uniq_pairs,
    int tile_m,
    const uint8_t* __restrict__ experts_dev,
    size_t expert_stride,
    size_t off_w1_suh,
    uint8_t* __restrict__ x_q_blk,
    int L, int K, int E
) {
    constexpr int KB_MAX = 8;                  // L <= 1024 (Core v7: L = 768 -> 6)
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int loc  = lane << 2;
    const int k_blks = L >> 7;
    const int n_uniq = *num_uniq;
    for (int u_raw = static_cast<int>(blockIdx.x); u_raw < n_uniq; u_raw += static_cast<int>(gridDim.x)) {
        const int u = uniq_idx ? uniq_idx[u_raw] : u_raw;
        const int e = uniq_e[u];
        if (e < 0 || e >= E) continue;
        const half* suh = *reinterpret_cast<const half* const*>(
            experts_dev + static_cast<size_t>(e) * expert_stride + off_w1_suh);
        if (!suh) continue;

        float f[KB_MAX][4];
        #pragma unroll 1
        for (int kb = 0; kb < k_blks; ++kb) {
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + (kb << 7) + loc));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
            f[kb][0] = __low2float(s0);  f[kb][1] = __high2float(s0);
            f[kb][2] = __low2float(s1);  f[kb][3] = __high2float(s1);
        }

        #pragma unroll 1
        for (int s = 0; s < PAIRS; ++s) {
            const int cnt  = uniq_cnt[u + s];
            const int base = uniq_base[u + s];
            if (cnt <= 0) continue;
            uint8_t* tile = x_q_blk + static_cast<size_t>(base) * static_cast<size_t>(L) * 2ULL;
            const size_t kb_stride = static_cast<size_t>(cnt) * 256ULL;
            for (int m = warp; m < cnt; m += 8) {
                const int tok = uniq_pairs[static_cast<size_t>(u + s) * tile_m + m] / K;
                const float* xrow = x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L);
                float4 v[KB_MAX];
                float mx = 0.0f;
                #pragma unroll 1
                for (int kb = 0; kb < k_blks; ++kb) {
                    float4 a = __ldg(reinterpret_cast<const float4*>(xrow + (kb << 7) + loc));
                    a.x *= f[kb][0]; a.y *= f[kb][1]; a.z *= f[kb][2]; a.w *= f[kb][3];
                    wht128_warp_f32(a.x, a.y, a.z, a.w, lane);
                    v[kb] = a;
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
                }
                #pragma unroll
                for (int d = 1; d < 32; d <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d));
                const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                int32_t rsum = 0;
                #pragma unroll 1
                for (int kb = 0; kb < k_blks; ++kb) {
                    const int q0 = max(-127, min(127, __float2int_rn(v[kb].x * inv)));
                    const int q1 = max(-127, min(127, __float2int_rn(v[kb].y * inv)));
                    const int q2 = max(-127, min(127, __float2int_rn(v[kb].z * inv)));
                    const int q3 = max(-127, min(127, __float2int_rn(v[kb].w * inv)));
                    rsum += q0 + q1 + q2 + q3;
                    *reinterpret_cast<uint32_t*>(tile + static_cast<size_t>(kb) * kb_stride +
                                                 static_cast<size_t>(m) * 256ULL + loc) =
                        (static_cast<uint32_t>(q0) & 0xFFu) |
                        ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                        ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                        ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
                }
                #pragma unroll
                for (int d = 1; d < 32; d <<= 1) rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, d);
                if (lane == 0) {
                    uint8_t* meta = tile + static_cast<size_t>(m) * 256ULL + 128;
                    *reinterpret_cast<float*>(meta)       = mx * (1.0f / 127.0f);
                    *reinterpret_cast<int32_t*>(meta + 4) = rsum;
                }
            }
        }
    }
}

// 512-thread (16-wave) BM=256 x BN=128 x BK=64 IU8 W1. Reuses the proven Epi2 LDS union
// (A int8[2][256][64] + B uint8[2][128][64] = 48 KiB, or ep int32[128][128] = 64 KiB).
// I8_OUT=true emits the per-64-column INT8 a1 the W2 IU8 PER_KB consumer expects; I8_OUT=false
// emits FP16 a1 for the legacy FP16 w2_db. Both keep the existing 256 B / 128-half slot grid.
//
// W55A NOTE (measured, gfx1100/ROCm 10.3): the second __launch_bounds__ argument is HIP's
// MIN_WARPS_PER_EXECUTION_UNIT, so `8` requests 8 waves/SIMD = 2 CTAs/WGP for this 512-thread
// (16-wave) CTA. Unlike the W2 IU8 sibling above -- where the W53A note records that forcing
// `8` cost 41 VGPR spills and was rejected -- this W1 body fits the 192-VGPR budget cleanly:
// 230 VGPR / 1 CTA per WGP at `2` vs 180 VGPR / 2 CTAs per WGP at `8`, with ZERO spills either
// way. Two CTAs per WGP is what lets the second CTA's trellis decode hide the first's WMMA
// dependency stalls, so keep `8`.
// BM = 256 -> the hot bucket(2) pair geometry (2 plan entries, 2 strips per compute wave, 2 A
// load passes). BM = 128 -> one plan entry, 1 strip, 1 A pass: the non-hot bucket(0)/bucket(1)
// shape. Every extent below is expressed in BM, so the BM=256 instantiation is unchanged and the
// fatbin census must report identical VGPR/SGPR/LDS for it.
template <bool INTERLEAVE, bool I8_OUT, int BM = 256, bool W91_RING = false>
__global__ __launch_bounds__(512, 8)
void exl3_moe_w1_iu8_bm256_k2_kernel(
    const uint8_t* __restrict__ x_q_blk,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    const int32_t* __restrict__ uniq_pairs,
    int tile_m,
    const uint8_t* __restrict__ experts_dev,
    size_t expert_stride,
    size_t off_w1_trellis,
    size_t off_w1_svh,
    size_t off_w2_suh,
    half* __restrict__ a1_blk,
    int E,
    float clamp_scale
) {
    constexpr int K_BITS   = 2;
    constexpr int FF       = 4096;   // N
    constexpr int L        = 768;    // K
    constexpr int BK       = 64;
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);  // 16
    using i8x16_t = exl3_i8x16_t;
    using i32x8_t = exl3_i32x8_t;

    constexpr int T      = 512;
    constexpr int WAVES  = T / 32;        // 16
    constexpr int WPN    = WAVES / 8;     // 2
    constexpr int SUB    = 32 / WAVES;    // 2 B tiles per wave per BK=64 step
    static_assert(BM == 256 || BM == 128, "only the hot pair (256) and non-hot (128) shapes exist");
    static_assert(!W91_RING || (BM == 128 && !I8_OUT), "W91_RING applies only to W1 BM=128 FP16-out (never BM=256)");
    constexpr int PAIRS  = BM / 128;                 // plan entries this tile spans: 2 or 1
    constexpr int A_ROWS = T / 4;                    // 128 A rows per load pass
    // STRIPS indexes the 128-row halves of the tile (one per plan entry), NOT 16-row strips:
    // wacc[0] accumulates rows 0..127 from fa0, wacc[1] rows 128..255 from fa1. So STRIPS == PAIRS.
    constexpr int STRIPS = BM / (16 * (WAVES / 2));  // 2 or 1, == PAIRS
    constexpr int A_PASS = BM / A_ROWS;              // 2 or 1
    constexpr int EP_ROWS   = (BM == 256) ? 128 : 64;
    constexpr int EP_PASSES = (BM == 256) ? PAIRS : 2;
    constexpr int EP_RW     = EP_ROWS / WAVES;       // 8 (BM=256) or 4 (BM=128)
    static_assert(16 * (WAVES / 2) * STRIPS == BM, "row coverage");
    static_assert(8 * WPN * SUB == 32, "32 B tiles per BK=64 step");
    static_assert(A_ROWS * A_PASS == BM && EP_RW * WAVES == EP_ROWS, "A / epilogue coverage");

    const int n_uniq = *num_uniq;
    if (n_uniq <= 0) return;

    using W1SmemT = std::conditional_t<BM == 256, Exl3MrWhtIu8Bm256Epi2Smem, Exl3MrWhtIu8Bm128Smem>;
    __shared__ W1SmemT smem;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane_id  = tid & 31;
    const int warp_m   = warp_id >> 1;
    const int warp_n   = warp_id & 1;
    const int mi_c     = warp_m >> 3;      // 0 for both STRIPS == 2 and STRIPS == 1
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_in8    = tid_in_g * 2;
    const int nb       = static_cast<int>(blockIdx.x);   // 0..31
    const int bn       = nb << 7;
    if (bn >= FF) return;

    const int nt_loc = warp_id / WPN;      // 0..7
    const int kt_loc = warp_id % WPN;      // 0..1
    const int n_tiles_total = FF >> 4;     // 256
    const int nt_base = bn >> 4;
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;

    const int r_a   = tid >> 2;            // 0..127
    const int c16   = tid & 3;
    const int c_a   = c16 << 4;            // 0, 16, 32, 48 bytes
    const int a_swz = exl3_mr_wht_swz_c16(r_a, c16);

    const int bn0 = nt_loc * 16 + group_id;
    const int bn1 = bn0 + 8;
    const int b_off[2] = {
        exl3_mr_wht_swz_c16(bn0, kt_loc) + k_in8,
        exl3_mr_wht_swz_c16(bn0, kt_loc + WPN) + k_in8,
    };
    const bool even_lane = (lane_id & 1) == 0;

    const int ar0 = (warp_m & 7) * 16 + l16;
    const int br0 = warp_n * 64 + l16;
    const int a_ks_off[4] = {
        exl3_mr_wht_swz_c16(l16, 0), exl3_mr_wht_swz_c16(l16, 1),
        exl3_mr_wht_swz_c16(l16, 2), exl3_mr_wht_swz_c16(l16, 3),
    };
    const int col4 = lane_id << 2;
    const int col  = bn + col4;

    for (int u_raw = static_cast<int>(blockIdx.y); u_raw < n_uniq; u_raw += static_cast<int>(gridDim.y)) {
        const int u = uniq_idx ? uniq_idx[u_raw] : u_raw;
        const int e = uniq_e[u];
        const int cnt0 = uniq_cnt[u];
        const int base0 = uniq_base[u];
        // Only the hot pair geometry owns entry u+1; at PAIRS == 1 that entry is a different tile.
        const int cnt1  = (PAIRS == 2) ? uniq_cnt[u + 1]  : 0;
        const int base1 = (PAIRS == 2) ? uniq_base[u + 1] : base0;
        bool valid_tile = (e >= 0 && e < E && cnt0 > 0);
        const uint16_t* trellis = nullptr;
        const half* svh = nullptr;
        const half* w2_suh = nullptr;
        if (valid_tile) {
            const uint8_t* ex_ptr = experts_dev + static_cast<size_t>(e) * expert_stride;
            trellis = *reinterpret_cast<const uint16_t* const*>(ex_ptr + off_w1_trellis);
            svh     = *reinterpret_cast<const half* const*>(ex_ptr + off_w1_svh);
            w2_suh  = *reinterpret_cast<const half* const*>(ex_ptr + off_w2_suh);
            if (!trellis || !svh || !w2_suh) valid_tile = false;
        }
        if (valid_tile) {
            i32x8_t wacc[STRIPS][4];
            #pragma unroll
            for (int mi = 0; mi < STRIPS; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) wacc[mi][ni] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }

            const uint32_t* tp_col = reinterpret_cast<const uint32_t*>(trellis) +
                                     static_cast<size_t>(kt_loc) * kt_stride_u32 +
                                     static_cast<size_t>(nt_base + nt_loc) * TILE_U32;
            // At PAIRS == 1 the trailing initialisers are dropped entirely, so nothing derived
            // from base1/cnt1 is ever materialised for a non-hot tile.
            int base_arr[PAIRS];
            const uint8_t* q_base[PAIRS];
            int cnt_arr[PAIRS];
            size_t a_kb_stride[PAIRS];
            bool v_a[PAIRS];
            const uint8_t* a_row0[PAIRS];
            const int rrow = r_a & 127;
            #pragma unroll
            for (int s = 0; s < PAIRS; ++s) {
                base_arr[s] = (s == 0) ? base0 : base1;
                cnt_arr[s]  = (s == 0) ? cnt0 : ((cnt1 > 0) ? cnt1 : 0);
                q_base[s]   = x_q_blk + static_cast<size_t>(base_arr[s]) * (L * 2ULL);
                a_kb_stride[s] = static_cast<size_t>(cnt_arr[s]) * 256ULL;
                v_a[s]      = (rrow < cnt_arr[s]);
                a_row0[s]   = v_a[s] ? (q_base[s] + static_cast<size_t>(rrow) * 256ULL + c_a)
                                     : q_base[s];
            }

            auto issue_a_loads = [&](int kb_idx, uint4 a_pf[A_PASS]) {
                const size_t kb = static_cast<size_t>(kb_idx >> 1);
                const size_t k_half = static_cast<size_t>(kb_idx & 1) << 6;
                #pragma unroll
                for (int p = 0; p < A_PASS; ++p) {
                    const int s = (r_a + p * A_ROWS) >> 7;
                    a_pf[p] = v_a[s]
                        ? __ldg(reinterpret_cast<const uint4*>(a_row0[s] + kb * a_kb_stride[s] + k_half))
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            };
            auto store_a_tile = [&](int buf, const uint4 a_pf[A_PASS]) {
                #pragma unroll
                for (int p = 0; p < A_PASS; ++p) {
                    *reinterpret_cast<uint4*>(&smem.gemm.A[buf][r_a + p * A_ROWS][a_swz]) = a_pf[p];
                }
            };
            auto issue_b_loads = [&](int kb_idx, uint32_t d0[2], uint32_t d1[2]) {
                #pragma unroll
                for (int sub = 0; sub < SUB; ++sub) {
                    const uint32_t* tp = tp_col +
                        static_cast<size_t>(kb_idx * 4 + sub * WPN) * kt_stride_u32;
                    const int w = lane_id >> 1;
                    d0[sub] = __ldg(tp + w);
                    d1[sub] = __ldg(tp + ((w + 15) & 15));
                }
            };
            auto unpack_store_b_tile = [&](int buf, const uint32_t d0[2], const uint32_t d1[2]) {
                #pragma unroll
                for (int sub = 0; sub < SUB; ++sub) {
                    uint16_t p0, p1, p2, p3;
                    exl3_w54_k2_decode(d0[sub], d1[sub], lane_id, p0, p1, p2, p3);
                    const uint32_t u_p0 = p0, u_p1 = p1, u_p2 = p2, u_p3 = p3;
                    const uint32_t q_p0 = __shfl_xor_sync(0xFFFFFFFFu, u_p0, 1);
                    const uint32_t q_p1 = __shfl_xor_sync(0xFFFFFFFFu, u_p1, 1);
                    const uint32_t q_p2 = __shfl_xor_sync(0xFFFFFFFFu, u_p2, 1);
                    const uint32_t q_p3 = __shfl_xor_sync(0xFFFFFFFFu, u_p3, 1);
                    if (even_lane) {
                        const int bo = b_off[sub];
                        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][bo])     = u_p0 | (q_p0 << 16);
                        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][bo])     = u_p1 | (q_p1 << 16);
                        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][bo + 8]) = u_p2 | (q_p2 << 16);
                        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][bo + 8]) = u_p3 | (q_p3 << 16);
                    }
                }
            };

            constexpr int n_k64 = L / BK;   // 12
            uint4 a_pf[A_PASS];
            uint32_t d0[2], d1[2];

            // Wave-84 Track E: On BM=128 tiles with cnt0 <= 64, warps 8..15 (warp_m >= 4) own
            // padding rows 64..127 that are never read back; skip their LDS A/B reads + WMMAs
            // while still issuing global A/B loads and staging nxt buffer for active warps.
            bool skip_wmma = false;
            if constexpr (BM == 128) {
                skip_wmma = ((warp_m & 7) * 16 >= cnt0);
#if defined(__HIP_DEVICE_COMPILE__)
                skip_wmma = (__builtin_amdgcn_readfirstlane(skip_wmma ? 1 : 0) != 0);
#endif
            }
            auto compute_k64_tile_stage = [&]<bool STAGE>(int cur, int nxt) {
                if constexpr (BM == 128) {
                    if (skip_wmma) {
                        if constexpr (STAGE) {
                            asm volatile("" ::: "memory");
                            store_a_tile(nxt, a_pf);
                            unpack_store_b_tile(nxt, d0, d1);
                        }
                        return;
                    }
                }
                if constexpr (W91_RING) {
#if !defined(NEFON_DISABLE_IU8_WMMA_BANK_COLOR)
                    i8x16_t fa0_r[3];
                    i8x16_t fb_r[2][4];
                    fa0_r[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][mi_c * 128 + ar0][a_ks_off[0]]);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        fb_r[0][ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][a_ks_off[0]]);
                    }
                    auto run_ks_w91 = [&]<int KS>() {
                        constexpr int A_CUR = KS % 3;
                        constexpr int B_CUR = KS & 1;
                        constexpr int B_OFF = B_CUR ? 4 : 0;
                        if constexpr (KS + 1 < 4) {
                            constexpr int A_NXT = (KS + 1) % 3;
                            constexpr int B_NXT = (KS + 1) & 1;
                            const int nswz = a_ks_off[KS + 1];
                            fa0_r[A_NXT] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][mi_c * 128 + ar0][nswz]);
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                fb_r[B_NXT][ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][nswz]);
                            }
                        }
                        wacc[0][0] = exl3_w91_wmma_iu8_s1_ring_bf<0, A_CUR, B_OFF + 0>(fa0_r[A_CUR], fb_r[B_CUR][0], wacc[0][0]);
                        wacc[0][1] = exl3_w91_wmma_iu8_s1_ring_bf<1, A_CUR, B_OFF + 1>(fa0_r[A_CUR], fb_r[B_CUR][1], wacc[0][1]);
                        wacc[0][2] = exl3_w91_wmma_iu8_s1_ring_bf<2, A_CUR, B_OFF + 2>(fa0_r[A_CUR], fb_r[B_CUR][2], wacc[0][2]);
                        wacc[0][3] = exl3_w91_wmma_iu8_s1_ring_bf<3, A_CUR, B_OFF + 3>(fa0_r[A_CUR], fb_r[B_CUR][3], wacc[0][3]);
                        if constexpr (STAGE && KS == 2) {
                            asm volatile("" ::: "memory");
                            store_a_tile(nxt, a_pf);
                            unpack_store_b_tile(nxt, d0, d1);
                        }
                    };
                    run_ks_w91.template operator()<0>();
                    run_ks_w91.template operator()<1>();
                    run_ks_w91.template operator()<2>();
                    run_ks_w91.template operator()<3>();
                    return;
#endif
                }
                i8x16_t fa0[2], fa1[2];
                i8x16_t fb[4];
                fa0[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][mi_c * 128 + ar0][a_ks_off[0]]);
                if constexpr (STRIPS == 2) {
                    fa1[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][(mi_c + 1) * 128 + ar0][a_ks_off[0]]);
                }
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int swz = a_ks_off[ks];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        fb[ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][swz]);
                    }
                    if (ks + 1 < 4) {
                        const int nxt_a = (ks + 1) & 1;
                        const int nswz = a_ks_off[ks + 1];
                        fa0[nxt_a] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][mi_c * 128 + ar0][nswz]);
                        if constexpr (STRIPS == 2) {
                            fa1[nxt_a] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][(mi_c + 1) * 128 + ar0][nswz]);
                        }
                    }
                    auto run_ks = [&]<int KS>() {
                        constexpr int A_SLOT = KS & 1;
                        wacc[0][0] = exl3_wmma_iu8_db_bank_free<0, 0, A_SLOT, 0>(fa0[A_SLOT], fb[0], wacc[0][0]);
                        wacc[0][1] = exl3_wmma_iu8_db_bank_free<0, 1, A_SLOT, 1>(fa0[A_SLOT], fb[1], wacc[0][1]);
                        wacc[0][2] = exl3_wmma_iu8_db_bank_free<0, 2, A_SLOT, 2>(fa0[A_SLOT], fb[2], wacc[0][2]);
                        wacc[0][3] = exl3_wmma_iu8_db_bank_free<0, 3, A_SLOT, 3>(fa0[A_SLOT], fb[3], wacc[0][3]);
                        if constexpr (STRIPS == 2) {
                            wacc[1][0] = exl3_wmma_iu8_db_bank_free<1, 0, A_SLOT, 0>(fa1[A_SLOT], fb[0], wacc[1][0]);
                            wacc[1][1] = exl3_wmma_iu8_db_bank_free<1, 1, A_SLOT, 1>(fa1[A_SLOT], fb[1], wacc[1][1]);
                            wacc[1][2] = exl3_wmma_iu8_db_bank_free<1, 2, A_SLOT, 2>(fa1[A_SLOT], fb[2], wacc[1][2]);
                            wacc[1][3] = exl3_wmma_iu8_db_bank_free<1, 3, A_SLOT, 3>(fa1[A_SLOT], fb[3], wacc[1][3]);
                        }
                    };
                    if (ks == 0) run_ks.template operator()<0>();
                    else if (ks == 1) run_ks.template operator()<1>();
                    else if (ks == 2) run_ks.template operator()<2>();
                    else run_ks.template operator()<3>();
                    if constexpr (STAGE) {
                        if (ks == 2) {
                            asm volatile("" ::: "memory");
                            store_a_tile(nxt, a_pf);
                            unpack_store_b_tile(nxt, d0, d1);
                        }
                    }
                }
            };

            issue_b_loads(0, d0, d1);
            issue_a_loads(0, a_pf);
            asm volatile("" ::: "memory");
            store_a_tile(0, a_pf);
            unpack_store_b_tile(0, d0, d1);
            cta_lds_barrier();

            for (int kb_idx = 0; kb_idx + 1 < n_k64; ++kb_idx) {
                const int cur = kb_idx & 1;
                const int nxt = cur ^ 1;
                issue_b_loads(kb_idx + 1, d0, d1);
                issue_a_loads(kb_idx + 1, a_pf);
                asm volatile("" ::: "memory");
                if constexpr (INTERLEAVE) {
                    compute_k64_tile_stage.template operator()<true>(cur, nxt);
                } else {
                    compute_k64_tile_stage.template operator()<false>(cur, nxt);
                    asm volatile("" ::: "memory");
                    store_a_tile(nxt, a_pf);
                    unpack_store_b_tile(nxt, d0, d1);
                }
                cta_lds_barrier();
            }
            compute_k64_tile_stage.template operator()<false>((n_k64 - 1) & 1, 0);
            cta_lds_barrier();

            // Post-WHT output scales: w1_svh (with the U8 SW factor) and the w2-side suh rotation.
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
            const uint2 du = __ldg(reinterpret_cast<const uint2*>(w2_suh + col));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
            const half2 u0 = *reinterpret_cast<const half2*>(&du.x);
            const half2 u1 = *reinterpret_cast<const half2*>(&du.y);
            const float sf0 = EXL3_MUL1_SW_U8_F32 * __low2float(s0);
            const float sf1 = EXL3_MUL1_SW_U8_F32 * __high2float(s0);
            const float sf2 = EXL3_MUL1_SW_U8_F32 * __low2float(s1);
            const float sf3 = EXL3_MUL1_SW_U8_F32 * __high2float(s1);
            const float uf0 = __low2float(u0), uf1 = __high2float(u0);
            const float uf2 = __low2float(u1), uf3 = __high2float(u1);

            if constexpr (BM == 256) {
                #pragma unroll
                for (int ep_p = 0; ep_p < EP_PASSES; ++ep_p) {
                    const int p = ep_p;
                    const int m_cnt = cnt_arr[p];
                    if (m_cnt <= 0) break;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int c = warp_n * 64 + ni * 16 + l16;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int r = (warp_m & 7) * 16 + wmma_acc_row(i, hi);
                            smem.ep[r][c] = wacc[p][ni][i];
                        }
                    }
                    cta_lds_barrier();

                    #pragma unroll
                    for (int rr = 0; rr < EP_RW; ++rr) {
                        const int ep_r = warp_id * EP_RW + rr;
                        if (ep_r < m_cnt) {
                            const uint8_t* mp = q_base[p] + static_cast<size_t>(ep_r) * 256ULL + 128;
                            const float   sx  = __ldg(reinterpret_cast<const float*>(mp));
                            const int32_t rs  = __ldg(reinterpret_cast<const int32_t*>(mp + 4));
                            const float rs_zw = static_cast<float>(rs) * EXL3_MUL1_ZW_U8_F32;
                            const int4 q = *reinterpret_cast<const int4*>(&smem.ep[ep_r][col4]);
                            float v0 = static_cast<float>(q.x) - rs_zw;
                            float v1 = static_cast<float>(q.y) - rs_zw;
                            float v2 = static_cast<float>(q.z) - rs_zw;
                            float v3 = static_cast<float>(q.w) - rs_zw;
                            wht128_warp_f32(v0, v1, v2, v3, lane_id);
                            float d_0 = hf::nemochonk::nemochonk_clamped_relu2(v0 * (sx * sf0), clamp_scale) * uf0;
                            float d_1 = hf::nemochonk::nemochonk_clamped_relu2(v1 * (sx * sf1), clamp_scale) * uf1;
                            float d_2 = hf::nemochonk::nemochonk_clamped_relu2(v2 * (sx * sf2), clamp_scale) * uf2;
                            float d_3 = hf::nemochonk::nemochonk_clamped_relu2(v3 * (sx * sf3), clamp_scale) * uf3;
                            wht128_warp_f32(d_0, d_1, d_2, d_3, lane_id);

                            const size_t slot_base =
                                static_cast<size_t>(base_arr[p]) * static_cast<size_t>(FF) +
                                static_cast<size_t>(nb) * static_cast<size_t>(m_cnt) * 128ULL;
                            if constexpr (I8_OUT) {
                                float mx = fmaxf(fmaxf(fabsf(d_0), fabsf(d_1)), fmaxf(fabsf(d_2), fabsf(d_3)));
                                #pragma unroll
                                for (int off = 1; off < 16; off <<= 1) {
                                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                                }
                                const float inv_s = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                                const int q0 = max(-127, min(127, __float2int_rn(d_0 * inv_s)));
                                const int q1 = max(-127, min(127, __float2int_rn(d_1 * inv_s)));
                                const int q2 = max(-127, min(127, __float2int_rn(d_2 * inv_s)));
                                const int q3 = max(-127, min(127, __float2int_rn(d_3 * inv_s)));
                                int32_t rsum = q0 + q1 + q2 + q3;
                                #pragma unroll
                                for (int off = 1; off < 16; off <<= 1) {
                                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
                                }
                                uint8_t* slot = reinterpret_cast<uint8_t*>(a1_blk) + slot_base * 2ULL +
                                                static_cast<size_t>(ep_r) * 256ULL;
                                *reinterpret_cast<uint32_t*>(slot + col4) =
                                    (static_cast<uint32_t>(q0) & 0xFFu) |
                                    ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                                    ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                                    ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
                                if ((lane_id & 15) == 0) {
                                    uint8_t* meta = slot + 128 + (static_cast<size_t>(lane_id >> 4) << 3);
                                    *reinterpret_cast<float*>(meta)       = mx * (1.0f / 127.0f);
                                    *reinterpret_cast<int32_t*>(meta + 4) = rsum;
                                }
                            } else {
                                const half2 o0 = __floats2half2_rn(d_0, d_1);
                                const half2 o1 = __floats2half2_rn(d_2, d_3);
                                uint2 ov;
                                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                                *reinterpret_cast<uint2*>(a1_blk + slot_base +
                                                          static_cast<size_t>(ep_r) * 128ULL + col4) = ov;
                            }
                        }
                    }
                    if (ep_p == 0 && cnt_arr[1] > 0) cta_lds_barrier();
                }
            } else {
                #if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" ::: "memory");
                #endif
                for (int ep_p = 0; ep_p < EP_PASSES; ++ep_p) {
                    const int row_base = ep_p * EP_ROWS;
                    const int m_cnt = cnt_arr[0];
                    if (row_base >= m_cnt) break;
                    const bool writer =
                        (warp_m >= ep_p * (EP_ROWS / 16)) && (warp_m < (ep_p + 1) * (EP_ROWS / 16));
                    if (writer) {
                        const int wm_loc = (warp_m & 7) - ep_p * (EP_ROWS / 16);
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int c = warp_n * 64 + ni * 16 + l16;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const int r = wm_loc * 16 + wmma_acc_row(i, hi);
                                smem.ep[r][c] = wacc[0][ni][i];
                            }
                        }
                    }
                    cta_lds_barrier();

                    #pragma unroll
                    for (int rr = 0; rr < EP_RW; ++rr) {
                        const int ep_r_loc = warp_id * EP_RW + rr;
                        const int ep_r = row_base + ep_r_loc;
                        if (ep_r < m_cnt) {
                            const uint8_t* mp = q_base[0] + static_cast<size_t>(ep_r) * 256ULL + 128;
                            const float   sx  = __ldg(reinterpret_cast<const float*>(mp));
                            const int32_t rs  = __ldg(reinterpret_cast<const int32_t*>(mp + 4));
                            const float rs_zw = static_cast<float>(rs) * EXL3_MUL1_ZW_U8_F32;
                            const int4 q = *reinterpret_cast<const int4*>(&smem.ep[ep_r_loc][col4]);
                            float v0 = static_cast<float>(q.x) - rs_zw;
                            float v1 = static_cast<float>(q.y) - rs_zw;
                            float v2 = static_cast<float>(q.z) - rs_zw;
                            float v3 = static_cast<float>(q.w) - rs_zw;
                            wht128_warp_f32(v0, v1, v2, v3, lane_id);
                            float d_0 = hf::nemochonk::nemochonk_clamped_relu2(v0 * (sx * sf0), clamp_scale) * uf0;
                            float d_1 = hf::nemochonk::nemochonk_clamped_relu2(v1 * (sx * sf1), clamp_scale) * uf1;
                            float d_2 = hf::nemochonk::nemochonk_clamped_relu2(v2 * (sx * sf2), clamp_scale) * uf2;
                            float d_3 = hf::nemochonk::nemochonk_clamped_relu2(v3 * (sx * sf3), clamp_scale) * uf3;
                            wht128_warp_f32(d_0, d_1, d_2, d_3, lane_id);

                            const size_t slot_base =
                                static_cast<size_t>(base_arr[0]) * static_cast<size_t>(FF) +
                                static_cast<size_t>(nb) * static_cast<size_t>(m_cnt) * 128ULL;
                            if constexpr (I8_OUT) {
                                float mx = fmaxf(fmaxf(fabsf(d_0), fabsf(d_1)), fmaxf(fabsf(d_2), fabsf(d_3)));
                                #pragma unroll
                                for (int off = 1; off < 16; off <<= 1) {
                                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                                }
                                const float inv_s = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                                const int q0 = max(-127, min(127, __float2int_rn(d_0 * inv_s)));
                                const int q1 = max(-127, min(127, __float2int_rn(d_1 * inv_s)));
                                const int q2 = max(-127, min(127, __float2int_rn(d_2 * inv_s)));
                                const int q3 = max(-127, min(127, __float2int_rn(d_3 * inv_s)));
                                int32_t rsum = q0 + q1 + q2 + q3;
                                #pragma unroll
                                for (int off = 1; off < 16; off <<= 1) {
                                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
                                }
                                uint8_t* slot = reinterpret_cast<uint8_t*>(a1_blk) + slot_base * 2ULL +
                                                static_cast<size_t>(ep_r) * 256ULL;
                                *reinterpret_cast<uint32_t*>(slot + col4) =
                                    (static_cast<uint32_t>(q0) & 0xFFu) |
                                    ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                                    ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                                    ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
                                if ((lane_id & 15) == 0) {
                                    uint8_t* meta = slot + 128 + (static_cast<size_t>(lane_id >> 4) << 3);
                                    *reinterpret_cast<float*>(meta)       = mx * (1.0f / 127.0f);
                                    *reinterpret_cast<int32_t*>(meta + 4) = rsum;
                                }
                            } else {
                                const half2 o0 = __floats2half2_rn(d_0, d_1);
                                const half2 o1 = __floats2half2_rn(d_2, d_3);
                                uint2 ov;
                                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                                *reinterpret_cast<uint2*>(a1_blk + slot_base +
                                                          static_cast<size_t>(ep_r) * 128ULL + col4) = ov;
                            }
                        }
                    }
                    if (ep_p + 1 < EP_PASSES && (ep_p + 1) * EP_ROWS < m_cnt) cta_lds_barrier();
                }
            }
        }
        if (u_raw + static_cast<int>(gridDim.y) < n_uniq) cta_lds_barrier();
    }
}

// Wave-84 Track E: 256-thread (8-wave) BM=64 x BN=128 x BK=64 Direct-IU8 W1 (K_BITS=2,
// L=768, FF=4096) for non-hot bucket(0) tiles (cnt <= 64). Uses Exl3MrWhtIu8Bm64Smem (24 KiB LDS
// exact -> 5 CTAs/WGP LDS budget on gfx1100 128 KiB/WGP!). Bounds-safe for any cnt0 in [1, 128]
// via the outer m_off slice loop (1 iteration for every bucket(0) tile in 3-bucket mode).
template <bool INTERLEAVE>
__global__ __launch_bounds__(256, INTERLEAVE ? 8 : 10)
void exl3_moe_w1_iu8_bm64_k2_kernel(
    const uint8_t* __restrict__ x_q_blk,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    const int32_t* __restrict__ uniq_pairs,
    int tile_m,
    const uint8_t* __restrict__ experts_dev,
    size_t expert_stride,
    size_t off_w1_trellis,
    size_t off_w1_svh,
    size_t off_w2_suh,
    half* __restrict__ a1_blk,
    int E,
    float clamp_scale
) {
    (void)uniq_pairs; (void)tile_m;
    constexpr int K_BITS    = 2;
    constexpr int FF        = 4096;
    constexpr int L         = 768;
    constexpr int BK        = 64;
    constexpr int TILE_U32  = exl3_tile_u32(K_BITS); // 16
    constexpr int WAVES     = 8;
    constexpr int SUB       = 4;                     // 8 warps x 4 K-tiles = 32 B tiles / BK=64
    constexpr int EP_ROWS   = 32;
    constexpr int EP_PASSES = 2;
    constexpr int EP_RW     = EP_ROWS / WAVES;       // 4
    using i8x16_t = exl3_i8x16_t;
    using i32x8_t = exl3_i32x8_t;

    const int n_uniq = *num_uniq;
    if (n_uniq <= 0) return;

    __shared__ Exl3MrWhtIu8Bm64Smem smem;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;           // 0..7
    const int lane_id  = tid & 31;
    const int warp_m   = warp_id >> 1;       // 0..3
    const int warp_n   = warp_id & 1;        // 0..1
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_in8    = tid_in_g * 2;
    const int nb       = static_cast<int>(blockIdx.x);
    const int bn       = nb << 7;
    if (bn >= FF) return;

    const int n_tiles_total = FF >> 4;       // 256
    const int nt_base       = bn >> 4;
    const int nt_loc        = warp_id;       // 0..7 (kt_loc == 0, sub == 0..3)
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;

    const int r_a   = tid >> 2;              // 0..63
    const int c16   = tid & 3;               // 0..3
    const int c_a   = c16 << 4;              // 0, 16, 32, 48
    const int a_swz = exl3_mr_wht_swz_c16(r_a, c16);

    const int bn0 = nt_loc * 16 + group_id;
    const int bn1 = bn0 + 8;
    const int b_off[SUB] = {
        exl3_mr_wht_swz_c16(bn0, 0) + k_in8,
        exl3_mr_wht_swz_c16(bn0, 1) + k_in8,
        exl3_mr_wht_swz_c16(bn0, 2) + k_in8,
        exl3_mr_wht_swz_c16(bn0, 3) + k_in8,
    };
    const bool even_lane = (lane_id & 1) == 0;
    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;
    const int a_ks_off[4] = {
        exl3_mr_wht_swz_c16(l16, 0), exl3_mr_wht_swz_c16(l16, 1),
        exl3_mr_wht_swz_c16(l16, 2), exl3_mr_wht_swz_c16(l16, 3),
    };
    const int col4 = lane_id << 2;
    const int col  = bn + col4;

    for (int u_raw = static_cast<int>(blockIdx.y); u_raw < n_uniq; u_raw += static_cast<int>(gridDim.y)) {
        const int u     = uniq_idx ? uniq_idx[u_raw] : u_raw;
        const int e     = uniq_e[u];
        const int cnt0  = uniq_cnt[u];
        const int base0 = uniq_base[u];
        bool valid_tile = (e >= 0 && e < E && cnt0 > 0);
        const uint16_t* trellis = nullptr;
        const half* svh = nullptr;
        const half* w2_suh = nullptr;
        if (valid_tile) {
            const uint8_t* ex_ptr = experts_dev + static_cast<size_t>(e) * expert_stride;
            trellis = *reinterpret_cast<const uint16_t* const*>(ex_ptr + off_w1_trellis);
            svh     = *reinterpret_cast<const half* const*>(ex_ptr + off_w1_svh);
            w2_suh  = *reinterpret_cast<const half* const*>(ex_ptr + off_w2_suh);
            if (!trellis || !svh || !w2_suh) valid_tile = false;
        }
        if (valid_tile) {
            const uint32_t* tp_col = reinterpret_cast<const uint32_t*>(trellis) +
                                     static_cast<size_t>(nt_base + nt_loc) * TILE_U32;
            const uint8_t* q_base = x_q_blk + static_cast<size_t>(base0) * (L * 2ULL);
            const size_t a_kb_stride = static_cast<size_t>(cnt0) * 256ULL;

            const int n_m_slices = (cnt0 > 64) ? ((cnt0 + 63) >> 6) : 1;
            for (int ms = 0; ms < n_m_slices; ++ms) {
                const int m_off = ms << 6;
                const int g_row = m_off + r_a;
                const bool v_a  = (g_row < cnt0);
                const uint8_t* a_row0 = v_a ? (q_base + static_cast<size_t>(g_row) * 256ULL + c_a) : q_base;

                i32x8_t wacc[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) wacc[ni] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

                auto issue_a_load = [&](int kb_idx, uint4& a_pf) {
                    const size_t kb = static_cast<size_t>(kb_idx >> 1);
                    const size_t k_half = static_cast<size_t>(kb_idx & 1) << 6;
                    a_pf = v_a ? __ldg(reinterpret_cast<const uint4*>(a_row0 + kb * a_kb_stride + k_half))
                               : make_uint4(0u, 0u, 0u, 0u);
                };
                auto store_a_tile = [&](int buf, const uint4& a_pf) {
                    *reinterpret_cast<uint4*>(&smem.gemm.A[buf][r_a][a_swz]) = a_pf;
                };
                auto issue_b_loads = [&](int kb_idx, uint32_t d0[SUB], uint32_t d1[SUB]) {
                    const int w = lane_id >> 1;
                    const int wp = (w + 15) & 15;
                    #pragma unroll
                    for (int sub = 0; sub < SUB; ++sub) {
                        const uint32_t* tp = tp_col +
                            static_cast<size_t>(kb_idx * 4 + sub) * kt_stride_u32;
                        d0[sub] = __ldg(tp + w);
                        d1[sub] = __ldg(tp + wp);
                    }
                };
                auto unpack_store_b_tile = [&](int buf, const uint32_t d0[SUB], const uint32_t d1[SUB]) {
                    #pragma unroll
                    for (int sub = 0; sub < SUB; ++sub) {
                        uint16_t p0, p1, p2, p3;
                        exl3_w54_k2_decode(d0[sub], d1[sub], lane_id, p0, p1, p2, p3);
                        const uint32_t u_p0 = p0, u_p1 = p1, u_p2 = p2, u_p3 = p3;
                        const uint32_t q_p0 = __shfl_xor_sync(0xFFFFFFFFu, u_p0, 1);
                        const uint32_t q_p1 = __shfl_xor_sync(0xFFFFFFFFu, u_p1, 1);
                        const uint32_t q_p2 = __shfl_xor_sync(0xFFFFFFFFu, u_p2, 1);
                        const uint32_t q_p3 = __shfl_xor_sync(0xFFFFFFFFu, u_p3, 1);
                        if (even_lane) {
                            const int bo = b_off[sub];
                            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][bo])     = u_p0 | (q_p0 << 16);
                            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][bo])     = u_p1 | (q_p1 << 16);
                            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][bo + 8]) = u_p2 | (q_p2 << 16);
                            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][bo + 8]) = u_p3 | (q_p3 << 16);
                        }
                    }
                };

                constexpr int n_k64 = L / BK; // 12
                uint4 a_pf;
                uint32_t d0[SUB], d1[SUB];
                auto compute_k64_tile_stage = [&]<bool STAGE>(int cur, int nxt) {
                    i8x16_t fa[2], fb[4];
                    fa[0] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][ar0][a_ks_off[0]]);
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int swz = a_ks_off[ks];
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            fb[ni] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.B[cur][br0 + ni * 16][swz]);
                        }
                        if (ks + 1 < 4) {
                            fa[(ks + 1) & 1] = *reinterpret_cast<const i8x16_t*>(&smem.gemm.A[cur][ar0][a_ks_off[ks + 1]]);
                        }
                        auto run_ks = [&]<int KS>() {
                            constexpr int A_SLOT = KS & 1;
                            wacc[0] = exl3_wmma_iu8_db_bank_free<0, 0, A_SLOT, 0>(fa[A_SLOT], fb[0], wacc[0]);
                            wacc[1] = exl3_wmma_iu8_db_bank_free<0, 1, A_SLOT, 1>(fa[A_SLOT], fb[1], wacc[1]);
                            wacc[2] = exl3_wmma_iu8_db_bank_free<0, 2, A_SLOT, 2>(fa[A_SLOT], fb[2], wacc[2]);
                            wacc[3] = exl3_wmma_iu8_db_bank_free<0, 3, A_SLOT, 3>(fa[A_SLOT], fb[3], wacc[3]);
                        };
                        if (ks == 0) run_ks.template operator()<0>();
                        else if (ks == 1) run_ks.template operator()<1>();
                        else if (ks == 2) run_ks.template operator()<2>();
                        else run_ks.template operator()<3>();
                        if constexpr (STAGE) {
                            if (ks == 2) {
                                asm volatile("" ::: "memory");
                                store_a_tile(nxt, a_pf);
                                unpack_store_b_tile(nxt, d0, d1);
                            }
                        }
                    }
                };

                issue_b_loads(0, d0, d1);
                issue_a_load(0, a_pf);
                asm volatile("" ::: "memory");
                store_a_tile(0, a_pf);
                unpack_store_b_tile(0, d0, d1);
                cta_lds_barrier();

                for (int kb_idx = 0; kb_idx + 1 < n_k64; ++kb_idx) {
                    const int cur = kb_idx & 1;
                    const int nxt = cur ^ 1;
                    issue_b_loads(kb_idx + 1, d0, d1);
                    issue_a_load(kb_idx + 1, a_pf);
                    asm volatile("" ::: "memory");
                    if constexpr (INTERLEAVE) {
                        compute_k64_tile_stage.template operator()<true>(cur, nxt);
                    } else {
                        compute_k64_tile_stage.template operator()<false>(cur, nxt);
                        asm volatile("" ::: "memory");
                        store_a_tile(nxt, a_pf);
                        unpack_store_b_tile(nxt, d0, d1);
                    }
                    cta_lds_barrier();
                }
                compute_k64_tile_stage.template operator()<false>((n_k64 - 1) & 1, 0);
                cta_lds_barrier();

                // Load post-WHT scales only after the K-loop finishes so they consume 0 VGPRs during WMMA.
                const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
                const uint2 du = __ldg(reinterpret_cast<const uint2*>(w2_suh + col));
                const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                const half2 u0 = *reinterpret_cast<const half2*>(&du.x);
                const half2 u1 = *reinterpret_cast<const half2*>(&du.y);
                const float sf0 = EXL3_MUL1_SW_U8_F32 * __low2float(s0);
                const float sf1 = EXL3_MUL1_SW_U8_F32 * __high2float(s0);
                const float sf2 = EXL3_MUL1_SW_U8_F32 * __low2float(s1);
                const float sf3 = EXL3_MUL1_SW_U8_F32 * __high2float(s1);
                const float uf0 = __low2float(u0), uf1 = __high2float(u0);
                const float uf2 = __low2float(u1), uf3 = __high2float(u1);
                const size_t slot_base = static_cast<size_t>(base0) * static_cast<size_t>(FF) +
                                         static_cast<size_t>(nb) * static_cast<size_t>(cnt0) * 128ULL;

                #pragma unroll 1
                for (int ep_p = 0; ep_p < EP_PASSES; ++ep_p) {
                    const int row_base = m_off + ep_p * EP_ROWS;
                    if (row_base >= cnt0) break;
                    const bool writer = (warp_m >= ep_p * 2) && (warp_m < (ep_p + 1) * 2);
                    if (writer) {
                        const int wm_loc = warp_m - ep_p * 2;
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int c = warp_n * 64 + ni * 16 + l16;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const int r = wm_loc * 16 + wmma_acc_row(i, hi);
                                smem.ep[r][c] = wacc[ni][i];
                            }
                        }
                    }
                    cta_lds_barrier();

                    #pragma unroll
                    for (int rr = 0; rr < EP_RW; ++rr) {
                        const int ep_r_loc = warp_id * EP_RW + rr;
                        const int ep_r = row_base + ep_r_loc;
                        if (ep_r < cnt0) {
                            const uint8_t* mp = q_base + static_cast<size_t>(ep_r) * 256ULL + 128;
                            const float   sx  = __ldg(reinterpret_cast<const float*>(mp));
                            const int32_t rs  = __ldg(reinterpret_cast<const int32_t*>(mp + 4));
                            const float rs_zw = static_cast<float>(rs) * EXL3_MUL1_ZW_U8_F32;
                            const int4 q = *reinterpret_cast<const int4*>(&smem.ep[ep_r_loc][col4]);
                            float v0 = static_cast<float>(q.x) - rs_zw;
                            float v1 = static_cast<float>(q.y) - rs_zw;
                            float v2 = static_cast<float>(q.z) - rs_zw;
                            float v3 = static_cast<float>(q.w) - rs_zw;
                            wht128_warp_f32(v0, v1, v2, v3, lane_id);
                            float d_0 = hf::nemochonk::nemochonk_clamped_relu2(v0 * (sx * sf0), clamp_scale) * uf0;
                            float d_1 = hf::nemochonk::nemochonk_clamped_relu2(v1 * (sx * sf1), clamp_scale) * uf1;
                            float d_2 = hf::nemochonk::nemochonk_clamped_relu2(v2 * (sx * sf2), clamp_scale) * uf2;
                            float d_3 = hf::nemochonk::nemochonk_clamped_relu2(v3 * (sx * sf3), clamp_scale) * uf3;
                            wht128_warp_f32(d_0, d_1, d_2, d_3, lane_id);
                            const half2 o0 = __floats2half2_rn(d_0, d_1);
                            const half2 o1 = __floats2half2_rn(d_2, d_3);
                            uint2 ov;
                            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                            *reinterpret_cast<uint2*>(a1_blk + slot_base +
                                                      static_cast<size_t>(ep_r) * 128ULL + col4) = ov;
                        }
                    }
                    if (ep_p + 1 < EP_PASSES && m_off + (ep_p + 1) * EP_ROWS < cnt0) {
                        cta_lds_barrier();
                    }
                }
                if (ms + 1 < n_m_slices) cta_lds_barrier();
            }
        }
        if (u_raw + static_cast<int>(gridDim.y) < n_uniq) cta_lds_barrier();
    }
}

#endif // __HIP_PLATFORM_AMD__ && NEFON_HIP_HAS_WMMA && !NEFON_HIP_WMMA_GFX12

// Sprint-2B fused producer: the shape/env half of launch_exl3_moe_w2_iu8_bm256()'s eligibility
// test, factored out so nemochonk_moe_pool.cu can decide BEFORE it launches W1 whether the fused
// INT8 W1 epilogue is safe. The launcher below calls this very function, so the producer and the
// consumer can never disagree about whether a1_rot holds INT8 or FP16.
static inline bool exl3_prefill_w94_opt_enabled() {
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_PREFILL_W94_OPT");
        return (s && s[0] != '\0' && s[0] != '0');
    }();
    return en;
}

bool exl3_moe_w2_iu8_bm256_eligible(
    int FF, int L, int E, int grid_u, int out_mode, bool has_topk_w, int K
) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_moe_pf_w2_iu8_enabled() || exl3_prefill_dev_is_gfx12() || !exl3_mr_wht_i8_epi2_enabled()) {
        return false;
    }
    if (FF != 4096 || L != 768 || E <= 0 || grid_u <= 0) return false;
    if (out_mode < 0 || out_mode > 3) return false;
    if (out_mode == 3 && (!has_topk_w || K <= 0)) return false;
    return true;
#else
    (void)FF; (void)L; (void)E; (void)grid_u; (void)out_mode; (void)has_topk_w; (void)K;
    return false;
#endif
}

// Sprint-2B: Public routed-MoE W2 BM=256 BK=64 IU8 launcher (K_BITS=15, FF=4096, L=768).
// Returns false if disabled/ineligible so caller falls back cleanly to FP16 W2 prefill.
//
// a1_prequantized_per_kb: a1_blk_inplace already holds INT8 written by the fused W1 BM=256
// epilogue, with one (s_x, row_sum) pair per 64-column half-slot. The standalone in-place quant
// kernel is then skipped entirely (that is the whole point: it saves a full FP16 read + INT8
// write of a1_rot) and the GEMM runs its PER_KB instantiation.
bool launch_exl3_moe_w2_iu8_bm256(
    half* a1_blk_inplace,
    const int32_t* num_uniq,
    const int32_t* uniq_idx,
    const int32_t* uniq_e,
    const int32_t* uniq_cnt,
    const int32_t* uniq_base,
    const int32_t* uniq_pairs,
    int tile_m,
    const uint8_t* experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    float* partials,
    int FF, int L, int E,
    int grid_u,
    int out_mode,
    const float* topk_w,
    int K,
    bool a1_prequantized_per_kb,
    cudaStream_t stream
) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_moe_w2_iu8_bm256_eligible(FF, L, E, grid_u, out_mode, topk_w != nullptr, K)) {
        return false;
    }
    if (!a1_blk_inplace || !num_uniq || !uniq_e || !uniq_cnt || !uniq_base || !uniq_pairs ||
        !experts_dev || !partials) {
        return false;
    }

    if (!a1_prequantized_per_kb) {
        const dim3 q_grid(32, static_cast<unsigned>(grid_u));
        exl3_moe_w2_iu8_bm256_quant_kernel<2><<<q_grid, 256, 0, stream>>>(
            a1_blk_inplace, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, E);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }

    const dim3 g_grid(L >> 7, static_cast<unsigned>(grid_u));
    const bool w94_fast_atomic = (out_mode == 3) && exl3_prefill_w94_opt_enabled();
    const auto launch_gemm = [&]<bool INTERLEAVE, bool PER_KB, bool FOLD = false>() {
        constexpr int threads = PER_KB && !FOLD ? 1024 : 512;
        if constexpr (!FOLD) {
            if (w94_fast_atomic) {
                exl3_moe_w2_iu8_bm256_k15_kernel<INTERLEAVE, PER_KB, false, 256, true><<<g_grid, threads, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(a1_blk_inplace),
                    num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                    experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                    partials, E, out_mode, topk_w, K);
                return;
            }
        }
        exl3_moe_w2_iu8_bm256_k15_kernel<INTERLEAVE, PER_KB, FOLD, 256, false><<<g_grid, threads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(a1_blk_inplace),
            num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
            experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
            partials, E, out_mode, topk_w, K);
    };
    static const bool fold = [] {
        const char* s = hf::env::get("NEFON_EXL3_MOE_PF_W2_IU8_FOLD");
        return s && s[0] == '1' && !s[1];
    }();
    if (a1_prequantized_per_kb && fold) {
        launch_gemm.template operator()<false, true, true>();
        static const int trace = std::fprintf(stderr,
            "[W58] W2 IU8 PER_KB plain fold dispatched (512 threads, unchanged W1)\n");
        (void)trace;
    } else if (exl3_mr_wht_i8_interleave_enabled()) {
        if (a1_prequantized_per_kb) launch_gemm.template operator()<true, true>();
        else                        launch_gemm.template operator()<true, false>();
    } else {
        if (a1_prequantized_per_kb) launch_gemm.template operator()<false, true>();
        else                        launch_gemm.template operator()<false, false>();
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)a1_blk_inplace; (void)num_uniq; (void)uniq_idx; (void)uniq_e;
    (void)uniq_cnt; (void)uniq_base; (void)uniq_pairs; (void)tile_m;
    (void)experts_dev; (void)expert_stride; (void)off_w2_trellis; (void)off_w2_svh;
    (void)partials; (void)FF; (void)L; (void)E; (void)grid_u;
    (void)out_mode; (void)topk_w; (void)K; (void)a1_prequantized_per_kb; (void)stream;
    return false;
#endif
}

// Wave-73: Bounds-safe non-hot bucket(0)/bucket(1) W2 BM=128 BK=64 IU8 twin (K_BITS=15).
// Gated behind opt-in NEFON_EXL3_MOE_PF_W2_IU8_ALL=1 (default 0).
// PAIRS=1 ensures single-tile non-hot entries never read uniq_cnt[u+1] / uniq_base[u+1].
bool exl3_moe_w2_iu8_bm128_eligible(
    int FF, int L, int E, int grid_u, int out_mode, bool has_topk_w, int K
) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    return exl3_moe_pf_w2_iu8_all_enabled() &&
           exl3_moe_w2_iu8_bm256_eligible(FF, L, E, grid_u, out_mode, has_topk_w, K);
#else
    (void)FF; (void)L; (void)E; (void)grid_u; (void)out_mode; (void)has_topk_w; (void)K;
    return false;
#endif
}

bool launch_exl3_moe_w2_iu8_bm128(
    half* a1_blk_inplace,
    const int32_t* num_uniq,
    const int32_t* uniq_idx,
    const int32_t* uniq_e,
    const int32_t* uniq_cnt,
    const int32_t* uniq_base,
    const int32_t* uniq_pairs,
    int tile_m,
    const uint8_t* experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    float* partials,
    int FF, int L, int E,
    int grid_u,
    int out_mode,
    const float* topk_w,
    int K,
    bool a1_prequantized_per_kb,
    cudaStream_t stream
) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_moe_w2_iu8_bm128_eligible(FF, L, E, grid_u, out_mode, topk_w != nullptr, K)) {
        return false;
    }
    if (!a1_blk_inplace || !num_uniq || !uniq_e || !uniq_cnt || !uniq_base || !uniq_pairs ||
        !experts_dev || !partials || tile_m <= 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(a1_blk_inplace) & 15u) != 0u) {
        return false;
    }

    if (!a1_prequantized_per_kb) {
        const dim3 q_grid(32, static_cast<unsigned>(grid_u));
        exl3_moe_w2_iu8_bm256_quant_kernel<1><<<q_grid, 256, 0, stream>>>(
            a1_blk_inplace, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, E);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }

    const dim3 g_grid(L >> 7, static_cast<unsigned>(grid_u));
    const bool w94_fast_atomic = (out_mode == 3) && exl3_prefill_w94_opt_enabled();
    const auto launch_gemm = [&]<bool INTERLEAVE, bool PER_KB>() {
        if (w94_fast_atomic) {
            exl3_moe_w2_iu8_bm256_k15_kernel<INTERLEAVE, PER_KB, false, 128, true><<<g_grid, 512, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(a1_blk_inplace),
                num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                partials, E, out_mode, topk_w, K);
        } else {
            exl3_moe_w2_iu8_bm256_k15_kernel<INTERLEAVE, PER_KB, false, 128, false><<<g_grid, 512, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(a1_blk_inplace),
                num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                partials, E, out_mode, topk_w, K);
        }
    };
    if (exl3_mr_wht_i8_interleave_enabled()) {
        if (a1_prequantized_per_kb) launch_gemm.template operator()<true, true>();
        else                        launch_gemm.template operator()<true, false>();
    } else {
        if (a1_prequantized_per_kb) launch_gemm.template operator()<false, true>();
        else                        launch_gemm.template operator()<false, false>();
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)a1_blk_inplace; (void)num_uniq; (void)uniq_idx; (void)uniq_e;
    (void)uniq_cnt; (void)uniq_base; (void)uniq_pairs; (void)tile_m;
    (void)experts_dev; (void)expert_stride; (void)off_w2_trellis; (void)off_w2_svh;
    (void)partials; (void)FF; (void)L; (void)E; (void)grid_u;
    (void)out_mode; (void)topk_w; (void)K; (void)a1_prequantized_per_kb; (void)stream;
    return false;
#endif
}

// Wave-76B: Mode-aware routed-MoE W2 IU8 launchers for w2_mode in {15, 2, 215}.
// Keeps the original launch_exl3_moe_w2_iu8_bm{256,128} ABI untouched.
// w2_mode == 2 and 215 require opt-in NEFON_EXL3_MOE_PF_W2_IU8_215=1 (default 0).
template <int BM>
static bool launch_exl3_moe_w2_iu8_mode_impl(
    half* a1_blk_inplace,
    const int32_t* num_uniq,
    const int32_t* uniq_idx,
    const int32_t* uniq_e,
    const int32_t* uniq_cnt,
    const int32_t* uniq_base,
    const int32_t* uniq_pairs,
    int tile_m,
    const uint8_t* experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    size_t off_w2_bits,
    int w2_mode,
    float* partials,
    int FF, int L, int E,
    int grid_u,
    int out_mode,
    const float* topk_w,
    int K,
    bool a1_prequantized_per_kb,
    cudaStream_t stream
) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    static_assert(BM == 256 || BM == 128);
    if constexpr (BM == 128) {
        if (!exl3_moe_w2_iu8_bm128_eligible(FF, L, E, grid_u, out_mode, topk_w != nullptr, K)) {
            return false;
        }
    } else {
        if (!exl3_moe_w2_iu8_bm256_eligible(FF, L, E, grid_u, out_mode, topk_w != nullptr, K)) {
            return false;
        }
    }
    if (w2_mode != 15 && !exl3_moe_pf_w2_iu8_215_enabled()) return false;
    if (w2_mode != 15 && w2_mode != 2 && w2_mode != 215) return false;
    if (w2_mode == 215 && off_w2_bits == 0) return false;
    if (!a1_blk_inplace || !num_uniq || !uniq_e || !uniq_cnt || !uniq_base || !uniq_pairs ||
        !experts_dev || !partials || tile_m <= 0) {
        return false;
    }
    if constexpr (BM == 128) {
        if ((reinterpret_cast<uintptr_t>(a1_blk_inplace) & 15u) != 0u) return false;
    }

    if (!a1_prequantized_per_kb) {
        const dim3 q_grid(32, static_cast<unsigned>(grid_u));
        exl3_moe_w2_iu8_bm256_quant_kernel<(BM == 256) ? 2 : 1><<<q_grid, 256, 0, stream>>>(
            a1_blk_inplace, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, E);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }

    const dim3 g_grid(L >> 7, static_cast<unsigned>(grid_u));
    const bool w94_fast_atomic = (out_mode == 3) && exl3_prefill_w94_opt_enabled();
    const auto launch_k = [&]<int K_BITS, bool INTERLEAVE, bool PER_KB, bool FOLD = false>(int filter_bits) {
        constexpr int threads = (BM == 256 && PER_KB && !FOLD) ? 1024 : 512;
        if constexpr (K_BITS == 15) {
            if constexpr (!FOLD) {
                if (w94_fast_atomic) {
                    exl3_moe_w2_iu8_bm256_k15_kernel<INTERLEAVE, PER_KB, false, BM, true><<<g_grid, threads, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(a1_blk_inplace),
                        num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                        experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
                    return;
                }
            }
            exl3_moe_w2_iu8_bm256_k15_kernel<INTERLEAVE, PER_KB, FOLD, BM, false><<<g_grid, threads, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(a1_blk_inplace),
                num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
        } else {
            if constexpr (!FOLD) {
                if (w94_fast_atomic) {
                    exl3_moe_w2_iu8_bm256_k2_kernel<INTERLEAVE, PER_KB, false, BM, true><<<g_grid, threads, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(a1_blk_inplace),
                        num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                        experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
                    return;
                }
            }
            exl3_moe_w2_iu8_bm256_k2_kernel<INTERLEAVE, PER_KB, FOLD, BM, false><<<g_grid, threads, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(a1_blk_inplace),
                num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
        }
    };
    const auto dispatch_kb = [&]<int K_BITS>(int filter_bits) {
        static const bool fold = [] {
            const char* s = hf::env::get("NEFON_EXL3_MOE_PF_W2_IU8_FOLD");
            return s && s[0] == '1' && !s[1];
        }();
        if constexpr (BM == 256) {
            if (a1_prequantized_per_kb && fold) {
                launch_k.template operator()<K_BITS, false, true, true>(filter_bits);
                return;
            }
        }
        if (exl3_mr_wht_i8_interleave_enabled()) {
            if (a1_prequantized_per_kb) launch_k.template operator()<K_BITS, true, true>(filter_bits);
            else                        launch_k.template operator()<K_BITS, true, false>(filter_bits);
        } else {
            if (a1_prequantized_per_kb) launch_k.template operator()<K_BITS, false, true>(filter_bits);
            else                        launch_k.template operator()<K_BITS, false, false>(filter_bits);
        }
    };
    if (w2_mode == 15) {
        dispatch_kb.template operator()<15>(0);
    } else if (w2_mode == 2) {
        dispatch_kb.template operator()<2>(0);
    } else {
        dispatch_kb.template operator()<15>(15);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        dispatch_kb.template operator()<2>(2);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)a1_blk_inplace; (void)num_uniq; (void)uniq_idx; (void)uniq_e;
    (void)uniq_cnt; (void)uniq_base; (void)uniq_pairs; (void)tile_m;
    (void)experts_dev; (void)expert_stride; (void)off_w2_trellis; (void)off_w2_svh;
    (void)off_w2_bits; (void)w2_mode;
    (void)partials; (void)FF; (void)L; (void)E; (void)grid_u;
    (void)out_mode; (void)topk_w; (void)K; (void)a1_prequantized_per_kb; (void)stream;
    return false;
#endif
}

bool launch_exl3_moe_w2_iu8_bm256_mode(
    half* a1_blk_inplace,
    const int32_t* num_uniq,
    const int32_t* uniq_idx,
    const int32_t* uniq_e,
    const int32_t* uniq_cnt,
    const int32_t* uniq_base,
    const int32_t* uniq_pairs,
    int tile_m,
    const uint8_t* experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    size_t off_w2_bits,
    int w2_mode,
    float* partials,
    int FF, int L, int E,
    int grid_u,
    int out_mode,
    const float* topk_w,
    int K,
    bool a1_prequantized_per_kb,
    cudaStream_t stream
) {
    return launch_exl3_moe_w2_iu8_mode_impl<256>(
        a1_blk_inplace, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs,
        tile_m, experts_dev, expert_stride, off_w2_trellis, off_w2_svh, off_w2_bits,
        w2_mode, partials, FF, L, E, grid_u, out_mode, topk_w, K, a1_prequantized_per_kb, stream);
}

bool launch_exl3_moe_w2_iu8_bm128_mode(
    half* a1_blk_inplace,
    const int32_t* num_uniq,
    const int32_t* uniq_idx,
    const int32_t* uniq_e,
    const int32_t* uniq_cnt,
    const int32_t* uniq_base,
    const int32_t* uniq_pairs,
    int tile_m,
    const uint8_t* experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    size_t off_w2_bits,
    int w2_mode,
    float* partials,
    int FF, int L, int E,
    int grid_u,
    int out_mode,
    const float* topk_w,
    int K,
    bool a1_prequantized_per_kb,
    cudaStream_t stream
) {
    return launch_exl3_moe_w2_iu8_mode_impl<128>(
        a1_blk_inplace, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs,
        tile_m, experts_dev, expert_stride, off_w2_trellis, off_w2_svh, off_w2_bits,
        w2_mode, partials, FF, L, E, grid_u, out_mode, topk_w, K, a1_prequantized_per_kb, stream);
}

// Wave-91 Track 3 (W91-P1): Public routed-MoE W2 IU8 eligibility & launcher (default OFF).
// Runs pure non-branching K15 / K2 kernels (2 disjoint filter_bits passes on w2_mode == 215),
// single per-row signed INT8 quant (zero inner-loop FP32 FOLD drains), 512T, 2 CTAs/WGP target,
// BM=128 LDS=32 KiB, W89-style Zero-Copy bank-colored A[3]/B[2][4] ring.
bool exl3_moe_w91_w2_iu8_eligible(
    int FF, int L, int E, int grid_u, int w2_mode, int out_mode, bool has_topk_w, int K,
    size_t off_w2_bits
) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (exl3_prefill_dev_is_gfx12() || !exl3_mr_wht_i8_epi2_enabled()) return false;
    return hf::nemochonk::w91_w2_iu8_shape_eligible(
        exl3_prefill_w91_w2_iu8_enabled(), FF, L, E, grid_u, w2_mode, out_mode,
        has_topk_w, K, off_w2_bits != 0, /*k_grid2_eq_1=*/true, /*nblock_outer=*/false);
#else
    (void)FF; (void)L; (void)E; (void)grid_u; (void)w2_mode;
    (void)out_mode; (void)has_topk_w; (void)K; (void)off_w2_bits;
    return false;
#endif
}

bool launch_exl3_moe_w91_w2_iu8(
    half* a1_blk_inplace,
    const int32_t* num_uniq,
    const int32_t* uniq_idx,
    const int32_t* uniq_e,
    const int32_t* uniq_cnt,
    const int32_t* uniq_base,
    const int32_t* uniq_pairs,
    int tile_m,
    const uint8_t* experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    size_t off_w2_bits,
    int w2_mode,
    float* partials,
    int FF, int L, int E,
    int grid_u,
    int BM,
    int out_mode,
    const float* topk_w,
    int K,
    cudaStream_t stream
) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (BM != 256 && BM != 128) return false;
    if (!exl3_moe_w91_w2_iu8_eligible(
            FF, L, E, grid_u, w2_mode, out_mode, topk_w != nullptr, K, off_w2_bits)) {
        return false;
    }
    if (!a1_blk_inplace || !num_uniq || !uniq_e || !uniq_cnt || !uniq_base || !uniq_pairs ||
        !experts_dev || !partials || tile_m <= 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(a1_blk_inplace) & 15u) != 0u) return false;

    const dim3 q_grid(32, static_cast<unsigned>(grid_u));
    if (BM == 256) {
        exl3_moe_w2_iu8_bm256_quant_kernel<2><<<q_grid, 256, 0, stream>>>(
            a1_blk_inplace, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, E);
    } else {
        exl3_moe_w2_iu8_bm256_quant_kernel<1><<<q_grid, 256, 0, stream>>>(
            a1_blk_inplace, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, E);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const dim3 g_grid(static_cast<unsigned>(L >> 7), static_cast<unsigned>(grid_u));
    const uint8_t* a1_q = reinterpret_cast<const uint8_t*>(a1_blk_inplace);
    const bool interleave = exl3_mr_wht_i8_interleave_enabled();
    const bool w94_fast_atomic = (out_mode == 3) && exl3_prefill_w94_opt_enabled();

    auto launch_k = [&]<int K_BITS, int BM_V>(int filter_bits) {
        if constexpr (K_BITS == 15) {
            if (interleave) {
                if (w94_fast_atomic)
                    exl3_moe_w91_w2_iu8_k15_kernel<true, BM_V, true><<<g_grid, 512, 0, stream>>>(
                        a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                        experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
                else
                    exl3_moe_w91_w2_iu8_k15_kernel<true, BM_V, false><<<g_grid, 512, 0, stream>>>(
                        a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                        experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
            } else {
                if (w94_fast_atomic)
                    exl3_moe_w91_w2_iu8_k15_kernel<false, BM_V, true><<<g_grid, 512, 0, stream>>>(
                        a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                        experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
                else
                    exl3_moe_w91_w2_iu8_k15_kernel<false, BM_V, false><<<g_grid, 512, 0, stream>>>(
                        a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                        experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
            }
        } else {
            if (interleave) {
                if (w94_fast_atomic)
                    exl3_moe_w91_w2_iu8_k2_kernel<true, BM_V, true><<<g_grid, 512, 0, stream>>>(
                        a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                        experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
                else
                    exl3_moe_w91_w2_iu8_k2_kernel<true, BM_V, false><<<g_grid, 512, 0, stream>>>(
                        a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                        experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
            } else {
                if (w94_fast_atomic)
                    exl3_moe_w91_w2_iu8_k2_kernel<false, BM_V, true><<<g_grid, 512, 0, stream>>>(
                        a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                        experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
                else
                    exl3_moe_w91_w2_iu8_k2_kernel<false, BM_V, false><<<g_grid, 512, 0, stream>>>(
                        a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                        experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
            }
        }
    };
    auto dispatch_mode = [&]<int BM_V>() {
        if (w2_mode == 15) {
            launch_k.template operator()<15, BM_V>(0);
        } else if (w2_mode == 2) {
            launch_k.template operator()<2, BM_V>(0);
        } else {
            launch_k.template operator()<15, BM_V>(15);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            launch_k.template operator()<2, BM_V>(2);
        }
    };

    if (BM == 256) dispatch_mode.template operator()<256>();
    else           dispatch_mode.template operator()<128>();
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)a1_blk_inplace; (void)num_uniq; (void)uniq_idx; (void)uniq_e;
    (void)uniq_cnt; (void)uniq_base; (void)uniq_pairs; (void)tile_m;
    (void)experts_dev; (void)expert_stride; (void)off_w2_trellis; (void)off_w2_svh;
    (void)off_w2_bits; (void)w2_mode; (void)partials; (void)FF; (void)L; (void)E;
    (void)grid_u; (void)BM; (void)out_mode; (void)topk_w; (void)K; (void)stream;
    return false;
#endif
}

// Wave-80 Pillar 1-B: Single-pass unified K_BITS=215 W2 IU8 WMMA eligibility & launcher
// supporting BM in {64, 128, 256} and w2_mode in {15, 2, 215} (default OFF; opt-in via
// NEFON_EXL3_MOE_PF_W2_IU8_215_UNIFIED=1).
bool exl3_moe_w2_iu8_215_unified_eligible(
    int FF, int L, int E, int grid_u, int BM, int w2_mode, int out_mode, bool has_topk_w, int K
) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_moe_pf_w2_iu8_215_unified_enabled() || exl3_prefill_dev_is_gfx12() ||
        !exl3_mr_wht_i8_epi2_enabled()) {
        return false;
    }
    if (FF != 4096 || L != 768 || E <= 0 || grid_u <= 0) return false;
    if (BM != 64 && BM != 128 && BM != 256) return false;
    if (w2_mode != 15 && w2_mode != 2 && w2_mode != 215) return false;
    if (out_mode < 0 || out_mode > 3) return false;
    if (out_mode == 3 && (!has_topk_w || K <= 0)) return false;
    return true;
#else
    (void)FF; (void)L; (void)E; (void)grid_u; (void)BM;
    (void)w2_mode; (void)out_mode; (void)has_topk_w; (void)K;
    return false;
#endif
}

bool launch_exl3_moe_w2_iu8_215_unified(
    half* a1_blk_inplace,
    const float* d_a1_row_absmax,
    const int32_t* num_uniq,
    const int32_t* uniq_idx,
    const int32_t* uniq_e,
    const int32_t* uniq_cnt,
    const int32_t* uniq_base,
    const int32_t* uniq_pairs,
    int tile_m,
    const uint8_t* experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    size_t off_w2_bits,
    int w2_mode,
    float* partials,
    int FF, int L, int E,
    int grid_u,
    int BM,
    int out_mode,
    const float* topk_w,
    int K,
    bool a1_already_i8_single_scale,
    cudaStream_t stream
) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_moe_w2_iu8_215_unified_eligible(
            FF, L, E, grid_u, BM, w2_mode, out_mode, topk_w != nullptr, K)) {
        return false;
    }
    if (w2_mode == 215 && off_w2_bits == 0) return false;
    if (!a1_blk_inplace || !num_uniq || !uniq_e || !uniq_cnt || !uniq_base || !uniq_pairs ||
        !experts_dev || !partials || tile_m <= 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(a1_blk_inplace) & 15u) != 0u) return false;

    if (!a1_already_i8_single_scale) {
        const dim3 q_grid(32, static_cast<unsigned>(grid_u));
        if (BM == 256) {
            exl3_moe_w2_iu8_215_quant_inplace_kernel<2><<<q_grid, 256, 0, stream>>>(
                a1_blk_inplace, d_a1_row_absmax, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, E);
        } else {
            exl3_moe_w2_iu8_215_quant_inplace_kernel<1><<<q_grid, 256, 0, stream>>>(
                a1_blk_inplace, d_a1_row_absmax, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, E);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }

    const int default_bits = (w2_mode == 2) ? 2 : 15;
    const size_t bits_off  = (w2_mode == 215) ? off_w2_bits : 0ULL;
    const dim3 g_grid(static_cast<unsigned>(L >> 7), static_cast<unsigned>(grid_u));
    const uint8_t* a1_q = reinterpret_cast<const uint8_t*>(a1_blk_inplace);
    const bool interleave = exl3_mr_wht_i8_interleave_enabled();
    const bool w94_fast_atomic = (out_mode == 3) && exl3_prefill_w94_opt_enabled();

    auto dispatch_bm = [&]<int BM_V>() {
        constexpr int kThreads = (BM_V == 64) ? 256 : 512;
        if (interleave) {
            if (w94_fast_atomic)
                exl3_moe_w2_iu8_215_unified_kernel<BM_V, true, true><<<g_grid, kThreads, 0, stream>>>(
                    a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                    experts_dev, expert_stride, off_w2_trellis, off_w2_svh, bits_off, default_bits,
                    partials, E, out_mode, topk_w, K);
            else
                exl3_moe_w2_iu8_215_unified_kernel<BM_V, true, false><<<g_grid, kThreads, 0, stream>>>(
                    a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                    experts_dev, expert_stride, off_w2_trellis, off_w2_svh, bits_off, default_bits,
                    partials, E, out_mode, topk_w, K);
        } else {
            if (w94_fast_atomic)
                exl3_moe_w2_iu8_215_unified_kernel<BM_V, false, true><<<g_grid, kThreads, 0, stream>>>(
                    a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                    experts_dev, expert_stride, off_w2_trellis, off_w2_svh, bits_off, default_bits,
                    partials, E, out_mode, topk_w, K);
            else
                exl3_moe_w2_iu8_215_unified_kernel<BM_V, false, false><<<g_grid, kThreads, 0, stream>>>(
                    a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                    experts_dev, expert_stride, off_w2_trellis, off_w2_svh, bits_off, default_bits,
                    partials, E, out_mode, topk_w, K);
        }
    };

    if (BM == 256)      dispatch_bm.template operator()<256>();
    else if (BM == 128) dispatch_bm.template operator()<128>();
    else                dispatch_bm.template operator()<64>();

    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)a1_blk_inplace; (void)d_a1_row_absmax; (void)num_uniq; (void)uniq_idx;
    (void)uniq_e; (void)uniq_cnt; (void)uniq_base; (void)uniq_pairs; (void)tile_m;
    (void)experts_dev; (void)expert_stride; (void)off_w2_trellis; (void)off_w2_svh;
    (void)off_w2_bits; (void)w2_mode; (void)partials; (void)FF; (void)L; (void)E;
    (void)grid_u; (void)BM; (void)out_mode; (void)topk_w; (void)K;
    (void)a1_already_i8_single_scale; (void)stream;
    return false;
#endif
}

// W55A L3: Opt-in routed-MoE W1 BK=64 Direct-IU8 (K_BITS=2, default 0 = legacy FP16 W1).
static inline bool exl3_moe_pf_w1_iu8_enabled() {
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_MOE_PF_W1_IU8");
        return (s && s[0] != '\0' && s[0] != '0');
    }();
    return en;
}

// Shape/env half of launch_exl3_moe_w1_iu8_bm256()'s eligibility, factored out so
// nemochonk_moe_pool.cu can decide BEFORE it launches anything whether bucket(2) gets the compact
// INT8 x_rot or the legacy FP16 one. The launcher calls this very function, so producer and
// consumer can never disagree about the byte format of x_rot_grp.
bool exl3_moe_w1_iu8_bm256_eligible(int FF, int L, int E, int grid_u) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_moe_pf_w1_iu8_enabled() || exl3_prefill_dev_is_gfx12() ||
        !exl3_mr_wht_i8_epi2_enabled()) {
        return false;
    }
    // L * sizeof(half) must be exactly (L / 128) * 256 for the in-place slot grid to line up, and
    // the kernel is specialised on FF = 4096 / L = 768 (Core v7 routed experts).
    if (FF != 4096 || L != 768 || E <= 0 || grid_u <= 0) return false;
    return true;
#else
    (void)FF; (void)L; (void)E; (void)grid_u;
    return false;
#endif
}

// Public routed-MoE W1 BM=256 BK=64 IU8 launcher: compact INT8 pre-rotation + the K_BITS=2 GEMM.
// x_rot_blk_inplace is the EXISTING FP16 x_rot_grp buffer, reinterpreted (no resize, no extra VRAM).
// a1_int8_out selects the per-64-column INT8 a1 the W2 IU8 PER_KB consumer wants; false emits FP16.
// Returns false (having launched nothing) when disabled/ineligible so the caller falls back cleanly.
bool launch_exl3_moe_w1_iu8_bm256(
    const float* x_f32,
    half* x_rot_blk_inplace,
    const int32_t* num_uniq,
    const int32_t* uniq_idx,
    const int32_t* uniq_e,
    const int32_t* uniq_cnt,
    const int32_t* uniq_base,
    const int32_t* uniq_pairs,
    int tile_m,
    const uint8_t* experts_dev,
    size_t expert_stride,
    size_t off_w1_trellis,
    size_t off_w1_svh,
    size_t off_w1_suh,
    size_t off_w2_suh,
    half* a1_blk,
    int FF, int L, int K, int E,
    int grid_u,
    bool a1_int8_out,
    float clamp_scale,
    cudaStream_t stream
) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_moe_w1_iu8_bm256_eligible(FF, L, E, grid_u)) return false;
    if (!x_f32 || !x_rot_blk_inplace || !num_uniq || !uniq_e || !uniq_cnt || !uniq_base ||
        !uniq_pairs || !experts_dev || !a1_blk || K <= 0 || tile_m <= 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x_rot_blk_inplace) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a1_blk) & 15u) != 0u) {
        return false;
    }

    uint8_t* x_q = reinterpret_cast<uint8_t*>(x_rot_blk_inplace);
    exl3_moe_w1_prerot_x_i8_kernel<2><<<static_cast<unsigned>(grid_u), 256, 0, stream>>>(
        x_f32, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
        experts_dev, expert_stride, off_w1_suh, x_q, L, K, E);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const dim3 g_grid(static_cast<unsigned>(FF >> 7), static_cast<unsigned>(grid_u));
    const auto launch_gemm = [&]<bool INTERLEAVE, bool I8_OUT>() {
        exl3_moe_w1_iu8_bm256_k2_kernel<INTERLEAVE, I8_OUT><<<g_grid, 512, 0, stream>>>(
            x_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
            experts_dev, expert_stride, off_w1_trellis, off_w1_svh, off_w2_suh,
            a1_blk, E, clamp_scale);
    };
    if (exl3_mr_wht_i8_interleave_enabled()) {
        if (a1_int8_out) launch_gemm.template operator()<true, true>();
        else             launch_gemm.template operator()<true, false>();
    } else {
        if (a1_int8_out) launch_gemm.template operator()<false, true>();
        else             launch_gemm.template operator()<false, false>();
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)x_f32; (void)x_rot_blk_inplace; (void)num_uniq; (void)uniq_idx; (void)uniq_e;
    (void)uniq_cnt; (void)uniq_base; (void)uniq_pairs; (void)tile_m; (void)experts_dev;
    (void)expert_stride; (void)off_w1_trellis; (void)off_w1_svh; (void)off_w1_suh;
    (void)off_w2_suh; (void)a1_blk; (void)FF; (void)L; (void)K; (void)E; (void)grid_u;
    (void)a1_int8_out; (void)clamp_scale; (void)stream;
    return false;
#endif
}

// ---- W56B P3: the non-hot bucket(0)/bucket(1) twin --------------------------------------------
// Same env gate and same shape contract as the BM=256 path, but PAIRS = 1: one plan entry, 128
// rows, 1 strip per compute wave, 1 A load pass. That is what makes it bounds-safe on the non-hot
// buckets, whose entries are single tiles -- reading uniq_cnt[u+1] there would pick up an
// unrelated tile (possibly a different expert), or run past the last plan entry.
// NEFON_EXL3_MOE_PF_W1_IU8_B0 gates it on top of NEFON_EXL3_MOE_PF_W1_IU8, so bucket(0) can be
// A/B'd independently of bucket(2).
static inline bool exl3_moe_pf_w1_iu8_b0_enabled() {
    static const int on = []() -> int {
        const char* s = hf::env::get("NEFON_EXL3_MOE_PF_W1_IU8_B0");
        return (s && s[0] && s[0] != '0') ? 1 : 0;
    }();
    return on != 0;
}

static inline bool exl3_moe_pf_w1_iu8_bm128_enabled() {
    static const int on = []() -> int {
        const char* s = hf::env::get("NEFON_EXL3_MOE_PF_W1_IU8_BM128");
        return (s && s[0] && s[0] != '0') ? 1 : 0;
    }();
    return on != 0;
}

bool exl3_moe_w1_iu8_bm128_eligible(int FF, int L, int E, int grid_u) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    return (exl3_moe_pf_w1_iu8_b0_enabled() || exl3_moe_pf_w1_iu8_bm128_enabled()) &&
           exl3_moe_w1_iu8_bm256_eligible(FF, L, E, grid_u);
#else
    (void)FF; (void)L; (void)E; (void)grid_u;
    return false;
#endif
}

bool exl3_moe_w1_iu8_bm64_eligible(int FF, int L, int E, int grid_u) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    return exl3_moe_pf_w1_iu8_bm128_enabled() &&
           exl3_moe_w1_iu8_bm256_eligible(FF, L, E, grid_u);
#else
    (void)FF; (void)L; (void)E; (void)grid_u;
    return false;
#endif
}

bool launch_exl3_moe_w1_iu8_bm64(
    const float* x_f32,
    half* x_rot_blk_inplace,
    const int32_t* num_uniq,
    const int32_t* uniq_idx,
    const int32_t* uniq_e,
    const int32_t* uniq_cnt,
    const int32_t* uniq_base,
    const int32_t* uniq_pairs,
    int tile_m,
    const uint8_t* experts_dev,
    size_t expert_stride,
    size_t off_w1_trellis,
    size_t off_w1_svh,
    size_t off_w1_suh,
    size_t off_w2_suh,
    half* a1_blk,
    int FF, int L, int K, int E,
    int grid_u,
    float clamp_scale,
    cudaStream_t stream
) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_moe_w1_iu8_bm64_eligible(FF, L, E, grid_u)) return false;
    if (!x_f32 || !x_rot_blk_inplace || !num_uniq || !uniq_e || !uniq_cnt || !uniq_base ||
        !uniq_pairs || !experts_dev || !a1_blk || K <= 0 || tile_m <= 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x_rot_blk_inplace) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a1_blk) & 15u) != 0u) {
        return false;
    }

    uint8_t* x_q = reinterpret_cast<uint8_t*>(x_rot_blk_inplace);
    exl3_moe_w1_prerot_x_i8_kernel<1><<<static_cast<unsigned>(grid_u), 256, 0, stream>>>(
        x_f32, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
        experts_dev, expert_stride, off_w1_suh, x_q, L, K, E);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const dim3 g_grid(static_cast<unsigned>(FF >> 7), static_cast<unsigned>(grid_u));
    // BM=64 non-interleaved stage hits 130 VGPR / 24 KiB LDS / 0 spills (5 CTAs/WGP = 40 waves/WGP);
    // global loads for kb_idx + 1 are still prefetched ahead of compute_k64_tile_stage.
    exl3_moe_w1_iu8_bm64_k2_kernel<false><<<g_grid, 256, 0, stream>>>(
        x_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
        experts_dev, expert_stride, off_w1_trellis, off_w1_svh, off_w2_suh,
        a1_blk, E, clamp_scale);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)x_f32; (void)x_rot_blk_inplace; (void)num_uniq; (void)uniq_idx; (void)uniq_e;
    (void)uniq_cnt; (void)uniq_base; (void)uniq_pairs; (void)tile_m; (void)experts_dev;
    (void)expert_stride; (void)off_w1_trellis; (void)off_w1_svh; (void)off_w1_suh;
    (void)off_w2_suh; (void)a1_blk; (void)FF; (void)L; (void)K; (void)E; (void)grid_u;
    (void)clamp_scale; (void)stream;
    return false;
#endif
}

bool launch_exl3_moe_w1_iu8_bm128(
    const float* x_f32,
    half* x_rot_blk_inplace,
    const int32_t* num_uniq,
    const int32_t* uniq_idx,
    const int32_t* uniq_e,
    const int32_t* uniq_cnt,
    const int32_t* uniq_base,
    const int32_t* uniq_pairs,
    int tile_m,
    const uint8_t* experts_dev,
    size_t expert_stride,
    size_t off_w1_trellis,
    size_t off_w1_svh,
    size_t off_w1_suh,
    size_t off_w2_suh,
    half* a1_blk,
    int FF, int L, int K, int E,
    int grid_u,
    bool a1_int8_out,
    float clamp_scale,
    cudaStream_t stream
) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_moe_w1_iu8_bm128_eligible(FF, L, E, grid_u)) return false;
    if (!x_f32 || !x_rot_blk_inplace || !num_uniq || !uniq_e || !uniq_cnt || !uniq_base ||
        !uniq_pairs || !experts_dev || !a1_blk || K <= 0 || tile_m <= 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x_rot_blk_inplace) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a1_blk) & 15u) != 0u) {
        return false;
    }

    uint8_t* x_q = reinterpret_cast<uint8_t*>(x_rot_blk_inplace);
    exl3_moe_w1_prerot_x_i8_kernel<1><<<static_cast<unsigned>(grid_u), 256, 0, stream>>>(
        x_f32, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
        experts_dev, expert_stride, off_w1_suh, x_q, L, K, E);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const dim3 g_grid(static_cast<unsigned>(FF >> 7), static_cast<unsigned>(grid_u));
    const auto launch_gemm = [&]<bool INTERLEAVE, bool I8_OUT, bool W91_RING = false>() {
        exl3_moe_w1_iu8_bm256_k2_kernel<INTERLEAVE, I8_OUT, 128, W91_RING><<<g_grid, 512, 0, stream>>>(
            x_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
            experts_dev, expert_stride, off_w1_trellis, off_w1_svh, off_w2_suh,
            a1_blk, E, clamp_scale);
    };
    const bool w91_ring = !a1_int8_out && exl3_prefill_w91_w2_iu8_enabled();
    if (exl3_mr_wht_i8_interleave_enabled()) {
        if (a1_int8_out)   launch_gemm.template operator()<true, true, false>();
        else if (w91_ring) launch_gemm.template operator()<true, false, true>();
        else               launch_gemm.template operator()<true, false, false>();
    } else {
        if (a1_int8_out)   launch_gemm.template operator()<false, true, false>();
        else if (w91_ring) launch_gemm.template operator()<false, false, true>();
        else               launch_gemm.template operator()<false, false, false>();
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)x_f32; (void)x_rot_blk_inplace; (void)num_uniq; (void)uniq_idx; (void)uniq_e;
    (void)uniq_cnt; (void)uniq_base; (void)uniq_pairs; (void)tile_m; (void)experts_dev;
    (void)expert_stride; (void)off_w1_trellis; (void)off_w1_svh; (void)off_w1_suh;
    (void)off_w2_suh; (void)a1_blk; (void)FF; (void)L; (void)K; (void)E; (void)grid_u;
    (void)a1_int8_out; (void)clamp_scale; (void)stream;
    return false;
#endif
}

// W37-1 (Fusion B): Public MR-WHT-I8 v2 pre-quantized entry points for fused WHT-128 -> INT8 producers.
bool exl3_mr_wht_i8_prefill_eligible(
    const Exl3Linear& w,
    int M,
    size_t scratch_bytes
) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_mr_wht_i8_enabled() || exl3_prefill_hip_db_mode() <= 0 || exl3_prefill_dev_is_gfx12()) {
        return false;
    }
    const int cublas_mode = exl3_prefill_cublas_mode();
    if (cublas_mode > 0) {
        if (cublas_mode != 6) return false;
        if (M >= 1024 && hf::hipblaslt::available() && exl3_mode6_eligible(w, M)) return false;
    }
    if (M < 256 || (w.bits != 4 && w.bits != 5 && w.bits != 8) ||
        w.in_features <= 0 || w.in_features > 65536 || (w.in_features & 127) != 0 ||
        w.out_features <= 0 || (w.out_features & 127) != 0 ||
        w.trellis == nullptr || w.suh == nullptr || w.svh == nullptr) {
        return false;
    }
    // W38-2 (1b-3): avoid BM=256 occupancy cliff on small-M/small-N shapes (fall through to FP16 split-K).
    const int n_blocks = w.out_features >> 7;
    const int m_blks256 = (M + 255) / 256;
    if ((n_blocks * m_blks256) < exl3_prefill_hip_wgp_count() * 2) {
        return false;
    }
    const auto al256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t need_bytes =
        al256(static_cast<size_t>(M) * static_cast<size_t>(w.in_features) * sizeof(int8_t)) +
        al256(static_cast<size_t>(M) * sizeof(float)) +
        al256(static_cast<size_t>(M) * sizeof(int32_t)) + 4096ULL;
    const size_t lim = (scratch_bytes > 0) ? scratch_bytes : (64ULL << 20);
    return need_bytes <= lim;
#else
    (void)w; (void)M; (void)scratch_bytes;
    return false;
#endif
}

bool launch_exl3_linear_prefill_budget_prequant_i8(
    const int8_t* x_q_i8,
    const float* s_x,
    const int32_t* row_sum_xq,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int y_row_stride
) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_mr_wht_i8_enabled() || exl3_prefill_hip_db_mode() <= 0 || exl3_prefill_dev_is_gfx12()) {
        return false;
    }
    if (M < 256 || x_q_i8 == nullptr || s_x == nullptr || row_sum_xq == nullptr ||
        (y_f32 == nullptr && y_f16 == nullptr) ||
        (w.bits != 4 && w.bits != 5 && w.bits != 8) ||
        w.in_features <= 0 || w.in_features > 65536 || (w.in_features & 127) != 0 ||
        w.out_features <= 0 || (w.out_features & 127) != 0 ||
        w.trellis == nullptr || w.svh == nullptr ||
        (reinterpret_cast<uintptr_t>(x_q_i8) & 15u) != 0u ||
        (y_row_stride != 0 && (y_row_stride < w.out_features || (y_row_stride & 3) != 0))) {
        return false;
    }
    const bool out_fp32 = (y_f32 != nullptr && y_f16 == nullptr);
    if (out_fp32 && (reinterpret_cast<uintptr_t>(y_f32) & 15u) != 0u) return false;
    if (!out_fp32 && (reinterpret_cast<uintptr_t>(y_f16) & 7u) != 0u) return false;
    const int n_blocks = w.out_features >> 7;
    dim3 g_iu8(static_cast<unsigned int>(n_blocks), static_cast<unsigned int>((M + 255) / 256));
    auto run_iu8 = [&]<int B>() {
        if (exl3_mr_wht_i8_bk32_enabled()) {
            if (out_fp32) {
                exl3_prefill_gemm_hip_mr_wht_iu8_bk32_kernel<B, true><<<g_iu8, 512, 0, stream>>>(
                    x_q_i8, s_x, row_sum_xq, w.trellis, w.svh,
                    y_f32, nullptr, M, w.in_features, w.out_features, y_row_stride);
            } else {
                exl3_prefill_gemm_hip_mr_wht_iu8_bk32_kernel<B, false><<<g_iu8, 512, 0, stream>>>(
                    x_q_i8, s_x, row_sum_xq, w.trellis, w.svh,
                    nullptr, y_f16, M, w.in_features, w.out_features, y_row_stride);
            }
            return;
        }
        auto launch_bk64 = [&]<bool IL, bool E2>() {
            if constexpr (IL && E2) {
                if (exl3_prefill_w89_nonmoe_opt_enabled()) {
                    if (out_fp32) {
                        exl3_prefill_gemm_hip_mr_wht_iu8_kernel<B, true, true, true, true><<<g_iu8, 512, 0, stream>>>(
                            x_q_i8, s_x, row_sum_xq, w.trellis, w.svh,
                            y_f32, nullptr, M, w.in_features, w.out_features, y_row_stride);
                    } else {
                        exl3_prefill_gemm_hip_mr_wht_iu8_kernel<B, false, true, true, true><<<g_iu8, 512, 0, stream>>>(
                            x_q_i8, s_x, row_sum_xq, w.trellis, w.svh,
                            nullptr, y_f16, M, w.in_features, w.out_features, y_row_stride);
                    }
                    return;
                }
            }
            if (out_fp32) {
                exl3_prefill_gemm_hip_mr_wht_iu8_kernel<B, true, IL, E2><<<g_iu8, 512, 0, stream>>>(
                    x_q_i8, s_x, row_sum_xq, w.trellis, w.svh,
                    y_f32, nullptr, M, w.in_features, w.out_features, y_row_stride);
            } else {
                exl3_prefill_gemm_hip_mr_wht_iu8_kernel<B, false, IL, E2><<<g_iu8, 512, 0, stream>>>(
                    x_q_i8, s_x, row_sum_xq, w.trellis, w.svh,
                    nullptr, y_f16, M, w.in_features, w.out_features, y_row_stride);
            }
        };
        const bool il = exl3_mr_wht_i8_interleave_enabled();
        const bool e2 = exl3_mr_wht_i8_epi2_enabled();
        if (il && e2)      launch_bk64.template operator()<true, true>();
        else if (il)       launch_bk64.template operator()<true, false>();
        else if (e2)       launch_bk64.template operator()<false, true>();
        else               launch_bk64.template operator()<false, false>();
    };
    if (w.bits == 4)      run_iu8.template operator()<4>();
    else if (w.bits == 5) run_iu8.template operator()<5>();
    else                  run_iu8.template operator()<8>();
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)x_q_i8; (void)s_x; (void)row_sum_xq; (void)w; (void)y_f32; (void)y_f16;
    (void)M; (void)stream; (void)y_row_stride;
    return false;
#endif
}

void launch_exl3_linear_prefill_budget(
    const half* x,
    void* scratch,
    size_t explicit_scratch_bytes,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    bool input_prerotated,
    int y_row_stride
) {
    static const int cublas_mode = []() {
        const char* s = std::getenv("HF_EXL3_CUBLAS");
        return s ? std::atoi(s) : 0; // 1..4=rocBLAS/cuBLAS, 5=hipBLASLt HH_HH, 6=Smart Hybrid M5/M0 Auto-Router
    }();
    const bool out_fp32 = (y_f32 != nullptr && y_f16 == nullptr);
    const size_t x_bytes = input_prerotated ? 0ULL : (static_cast<size_t>(M) * w.in_features * sizeof(half));
    const bool mode_hlt = (cublas_mode == 5 || cublas_mode == 6);
    const size_t default_scratch_lim = (!out_fp32 && w.out_features > 4096) ? (128ULL << 20)
                                     : ((mode_hlt && (w.in_features > 4096 || w.out_features > 4096) && w.out_features > 512)
                                            ? ((explicit_scratch_bytes > 0) ? (128ULL << 20) : (96ULL << 20))
                                     : ((M > 1024 && w.out_features > 512) ? (96ULL << 20)
                                     : ((w.out_features <= 512 && w.in_features <= 2048) ? (32ULL << 20) : (64ULL << 20))));
    const size_t scratch_lim = (explicit_scratch_bytes > 0)
        ? std::min(explicit_scratch_bytes, default_scratch_lim)
        : default_scratch_lim;
    const int cublas_min_m = (cublas_mode == 6) ? 1024
                           : ((cublas_mode == 4 || cublas_mode == 5) ? 128 : 256);
    const bool cublas_handle_ok = (cublas_mode == 6)
        ? (hf::hipblaslt::available() && exl3_mode6_eligible(w, M))
        : ((g_exl3_prefill_cublas != nullptr) || ((cublas_mode == 5) && hf::hipblaslt::available()));
    const half* prerot_done = nullptr;
    if (cublas_mode > 0 && cublas_handle_ok && M >= cublas_min_m &&
        scratch_lim > x_bytes + 4096ULL) {
        const auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
        const size_t x_off = align256(x_bytes);
        const half* x_rot = x;
        void* cublas_scratch = scratch;
        size_t cublas_scratch_bytes = scratch_lim;
        if (!input_prerotated) {
            if (x_off + 4096ULL < scratch_lim) {
                half* x_rot_buf = static_cast<half*>(scratch);
                cublas_scratch = static_cast<void*>(static_cast<uint8_t*>(scratch) + x_off);
                cublas_scratch_bytes = scratch_lim - x_off;
                // Only rotate x after confirming eligibility (or check max_n/dims via budget helper).
                if (w.out_features > 0 && w.in_features > 0 &&
                    (w.in_features & 127) == 0 && (w.out_features & 127) == 0) {
                    launch_wht128_in_f16(x, w.suh, x_rot_buf, M, w.in_features, stream);
                    x_rot = x_rot_buf;
                    prerot_done = x_rot_buf;
                }
            }
        }
        if (launch_exl3_linear_prefill_cublas_budget(
                x_rot, cublas_scratch, cublas_scratch_bytes, w, y_f32, y_f16,
                M, stream, y_row_stride, cublas_min_m)) {
            return;
        }
    }

    // R11-6 P1-2: clamp fallback ScratchBumpAllocator to explicit budget when provided.
    const size_t fallback_scratch_lim = (explicit_scratch_bytes > 0)
        ? std::min<size_t>(explicit_scratch_bytes, 64ULL << 20)
        : (64ULL << 20);
    ScratchBumpAllocator sb(scratch, fallback_scratch_lim);
    const half* x_rot = x;
    if (!input_prerotated) {
        auto* x_rot_buf = sb.alloc_typed<half>(static_cast<size_t>(M) * w.in_features);
        if (x_rot_buf != prerot_done) {
            launch_wht128_in_f16(x, w.suh, x_rot_buf, M, w.in_features, stream);
        }
        x_rot = x_rot_buf;
    }

    const int n_blocks = w.out_features >> 7; // N / 128

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    static const int hip_db_mode = []() {
        const char* s = std::getenv("HF_EXL3_HIP_DB");
        return s ? std::atoi(s) : 200; // 0=legacy, 64=BM64, 128=BM128, 256=BM256, 200=auto heuristic!
    }();
    static const int hip_splitk_en = []() {
        const char* s = std::getenv("HF_EXL3_HIP_SPLITK");
        return s ? std::atoi(s) : 2; // 0=off, 1=small-N, 2=small-N + N=3072..4096 K>=3072 bits>=5 BM256 Split-K
    }();
    static const int hip_splitk_mult = []() {
        const char* s = std::getenv("HF_EXL3_HIP_SK_MULT");
        return s ? std::atoi(s) : 2; // target CTAs = wgp * mult
    }();
    static const int hip_sk_fp16 = []() {
        const char* s = hf::env::get("NEFON_EXL3_HIP_SK_FP16");
        return s ? std::atoi(s) : 1; // 1=coalesced FP16 partials (halves traffic), 0=FP32 fallback
    }();
    static const int hip_bm256_relax = []() {
        const char* s = hf::env::get("NEFON_EXL3_HIP_BM256_RELAX");
        return s ? std::atoi(s) : 1; // 1=allow BM256 when c256 >= 1.5*WGP (e.g. gdp_wv c256=72), 2=>1.0*WGP, 0=exact multiple
    }();
    static const int hip_wgp_count = []() {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
            return prop.multiProcessorCount;
        }
        return 48;
    }();
    if (hip_db_mode > 0) {
        const bool bf_en = exl3_bias_free_enabled();
        const size_t x_rot_bytes = input_prerotated ? 0ULL : (static_cast<size_t>(M) * static_cast<size_t>(w.in_features) * sizeof(half));
        const bool use_sk_fp16 = (hip_sk_fp16 != 0);

#if !defined(NEFON_HIP_WMMA_GFX12)
        // W35-1: Opt-in MR-WHT-I8 v2 (0 col_mean/mean_y_mu, single-pass quant, BM=256 IU8 WMMA).
        // W38-2 (1b-3): fall through to FP16 split-K when base BM=256 grid < 2 * WGP.
        const int iu8_m_blks256 = (M + 255) / 256;
        if (exl3_mr_wht_i8_enabled() && M >= 256 &&
            (n_blocks * iu8_m_blks256) >= hip_wgp_count * 2 &&
            (w.bits == 4 || w.bits == 5 || w.bits == 8) &&
            w.in_features > 0 && w.in_features <= 65536 && (w.in_features & 127) == 0 &&
            w.out_features > 0 && (w.out_features & 127) == 0 &&
            w.trellis != nullptr && w.svh != nullptr &&
            (reinterpret_cast<uintptr_t>(x_rot) & 15u) == 0u &&
            (y_row_stride == 0 || (y_row_stride >= w.out_features && (y_row_stride & 3) == 0))) {
            const auto al256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
            const size_t need_bytes =
                al256(static_cast<size_t>(M) * static_cast<size_t>(w.in_features) * sizeof(int8_t)) +
                al256(static_cast<size_t>(M) * sizeof(float)) +
                al256(static_cast<size_t>(M) * sizeof(int32_t)) + 4096ULL;
            const size_t x_used = input_prerotated ? 0ULL : al256(x_rot_bytes);
            if (x_used + need_bytes <= fallback_scratch_lim) {
                auto* x_q_i8     = sb.alloc_typed<int8_t>(static_cast<size_t>(M) * static_cast<size_t>(w.in_features));
                auto* s_x        = sb.alloc_typed<float>(static_cast<size_t>(M));
                auto* row_sum_xq = sb.alloc_typed<int32_t>(static_cast<size_t>(M));
                exl3_mr_wht_quant_i8_only_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
                    x_rot, x_q_i8, s_x, row_sum_xq, M, w.in_features);
                if (launch_exl3_linear_prefill_budget_prequant_i8(
                        x_q_i8, s_x, row_sum_xq, w, y_f32, y_f16, M, stream, y_row_stride)) {
                    return;
                }
            }
        }
#endif
        const size_t sk_elem_bytes = use_sk_fp16 ? sizeof(half) : sizeof(float);

        // BM=256 Split-K for 5b/6b N=3072..4096, K>=3072 shapes (shexp_w1/w2, dense_w2, DSA_wq/wo)
        // when base grid does not already saturate >= hip_splitk_mult * WGPs evenly.
        if (hip_splitk_en >= 2 && hip_splitk_mult >= 2 && M >= 256 && exl3_bpw_from_code(w.bits) >= 5.0f &&
            w.out_features >= 3072 && w.out_features <= 4096 &&
            w.in_features >= 3072 && (w.in_features & 31) == 0 && (w.out_features & 127) == 0) {
            const int m_blks256 = (M + 255) / 256;
            const int base_ctas = n_blocks * m_blks256;
            int split_k = 1;
            if (base_ctas < hip_wgp_count * hip_splitk_mult) {
                if (base_ctas <= hip_wgp_count) {
                    split_k = 2;
                } else if ((base_ctas % hip_wgp_count) != 0) {
                    if (((base_ctas * 2) % hip_wgp_count) == 0) split_k = 2;
                    else if (((base_ctas * 3) % hip_wgp_count) == 0) split_k = 3;
                }
            }
            const int max_sk_k = (w.in_features >> 5) / 4; // >= 128 K per split
            split_k = std::min(split_k, std::max(1, max_sk_k));
            const size_t plane_bytes = static_cast<size_t>(M) * static_cast<size_t>(w.out_features) * sk_elem_bytes;
            if (split_k >= 2 && (static_cast<size_t>(split_k) * plane_bytes + x_rot_bytes + 4096ULL) <= fallback_scratch_lim) {
                const size_t part_elems = static_cast<size_t>(split_k) * static_cast<size_t>(M) * static_cast<size_t>(w.out_features);
                void* partials = use_sk_fp16
                    ? static_cast<void*>(sb.alloc_typed<half>(part_elems))
                    : static_cast<void*>(sb.alloc_typed<float>(part_elems));
                dim3 grid(n_blocks, m_blks256, split_k);
                dim3 rgrid(n_blocks, (M + 7) / 8);
                if (use_sk_fp16) {
                    exl3_dispatch_bits(w.bits, [&]<int B>() {
                        if (bf_en) exl3_prefill_gemm_hip_db_bm256_splitk_kernel<B, true, true><<<grid, 512, 0, stream>>>(
                            x_rot, w.trellis, partials, M, w.in_features, w.out_features, split_k);
                        else       exl3_prefill_gemm_hip_db_bm256_splitk_kernel<B, true, false><<<grid, 512, 0, stream>>>(
                            x_rot, w.trellis, partials, M, w.in_features, w.out_features, split_k);
                    });
                    if (out_fp32) exl3_splitk_reduce_wht128_svh_kernel<true, true><<<rgrid, 256, 0, stream>>>(
                        partials, w.svh, y_f32, nullptr, M, w.out_features, split_k, y_row_stride);
                    else          exl3_splitk_reduce_wht128_svh_kernel<false, true><<<rgrid, 256, 0, stream>>>(
                        partials, w.svh, nullptr, y_f16, M, w.out_features, split_k, y_row_stride);
                } else {
                    exl3_dispatch_bits(w.bits, [&]<int B>() {
                        if (bf_en) exl3_prefill_gemm_hip_db_bm256_splitk_kernel<B, false, true><<<grid, 512, 0, stream>>>(
                            x_rot, w.trellis, partials, M, w.in_features, w.out_features, split_k);
                        else       exl3_prefill_gemm_hip_db_bm256_splitk_kernel<B, false, false><<<grid, 512, 0, stream>>>(
                            x_rot, w.trellis, partials, M, w.in_features, w.out_features, split_k);
                    });
                    if (out_fp32) exl3_splitk_reduce_wht128_svh_kernel<true, false><<<rgrid, 256, 0, stream>>>(
                        partials, w.svh, y_f32, nullptr, M, w.out_features, split_k, y_row_stride);
                    else          exl3_splitk_reduce_wht128_svh_kernel<false, false><<<rgrid, 256, 0, stream>>>(
                        partials, w.svh, nullptr, y_f16, M, w.out_features, split_k, y_row_stride);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
        }

        // BM=256 Split-K=2 when the plain BM=256 grid is exactly 1 CTA/WGP (routed_down @ M=2048).
        // BM=128 would not help here: 96 CTAs x 256 threads is the same wave count as 48 x 512, with 2x dequant.
        if (hip_db_mode == 200 && hip_splitk_en > 0 && hip_splitk_mult >= 2 && exl3_hip_sk_1wave_enabled() &&
            scratch != nullptr && M >= 256 && w.out_features <= 768 && (w.out_features & 127) == 0 &&
            w.in_features >= 1024 && (w.in_features & 31) == 0 &&
            n_blocks * ((M + 255) / 256) == hip_wgp_count) {
            constexpr int split_k = 2;
            const size_t part_elems = static_cast<size_t>(split_k) * static_cast<size_t>(M) * static_cast<size_t>(w.out_features);
            if (part_elems * sk_elem_bytes + x_rot_bytes + 4096ULL <= fallback_scratch_lim) {
                void* partials = use_sk_fp16
                    ? static_cast<void*>(sb.alloc_typed<half>(part_elems))
                    : static_cast<void*>(sb.alloc_typed<float>(part_elems));
                dim3 grid(n_blocks, (M + 255) / 256, split_k);
                dim3 rgrid(n_blocks, (M + 7) / 8);
                auto launch_sk = [&]<bool FP16>() {
                    exl3_dispatch_bits(w.bits, [&]<int B>() {
                        if (bf_en) exl3_prefill_gemm_hip_db_bm256_splitk_kernel<B, FP16, true><<<grid, 512, 0, stream>>>(
                            x_rot, w.trellis, partials, M, w.in_features, w.out_features, split_k);
                        else       exl3_prefill_gemm_hip_db_bm256_splitk_kernel<B, FP16, false><<<grid, 512, 0, stream>>>(
                            x_rot, w.trellis, partials, M, w.in_features, w.out_features, split_k);
                    });
                    if (out_fp32) exl3_splitk_reduce_wht128_svh_kernel<true, FP16><<<rgrid, 256, 0, stream>>>(
                        partials, w.svh, y_f32, nullptr, M, w.out_features, split_k, y_row_stride);
                    else          exl3_splitk_reduce_wht128_svh_kernel<false, FP16><<<rgrid, 256, 0, stream>>>(
                        partials, w.svh, nullptr, y_f16, M, w.out_features, split_k, y_row_stride);
                };
                if (use_sk_fp16) launch_sk.template operator()<true>();
                else             launch_sk.template operator()<false>();
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
        }

        // Small-N Split-K (BM=64, BN=128) to saturate all WGPs when base grid underfills the GPU!
        if (hip_splitk_en > 0 && M >= 64 && w.out_features <= 768 && w.in_features >= 512 &&
            (w.in_features & 31) == 0 && (w.out_features & 127) == 0) {
            const int m_blks64 = (M + 63) / 64;
            const int base_ctas = n_blocks * m_blks64;
            const int target_ctas = hip_wgp_count * std::max(2, hip_splitk_mult);
            if (base_ctas < target_ctas) {
                int split_k = (target_ctas + base_ctas - 1) / base_ctas;
                if (w.out_features == 768 && base_ctas == hip_wgp_count && hip_splitk_mult <= 3) split_k = 3;
                const int max_sk_k = (w.in_features >> 5) / 4; // >= 128 K per split
                split_k = std::min(split_k, std::max(1, max_sk_k));
                const size_t plane_bytes = static_cast<size_t>(M) * static_cast<size_t>(w.out_features) * sk_elem_bytes;
                const size_t max_sk_mem = (plane_bytes > 0) ? ((32ULL << 20) / plane_bytes) : 1ULL;
                split_k = std::min(split_k, static_cast<int>(std::max<size_t>(1, max_sk_mem)));
                if (split_k >= 2 && (static_cast<size_t>(split_k) * plane_bytes + x_rot_bytes + 4096ULL) <= fallback_scratch_lim) {
                    const size_t part_elems = static_cast<size_t>(split_k) * static_cast<size_t>(M) * static_cast<size_t>(w.out_features);
                    void* partials = use_sk_fp16
                        ? static_cast<void*>(sb.alloc_typed<half>(part_elems))
                        : static_cast<void*>(sb.alloc_typed<float>(part_elems));
                    dim3 grid(n_blocks, m_blks64, split_k);
                    dim3 rgrid(n_blocks, (M + 7) / 8);
                    if (use_sk_fp16) {
                        exl3_dispatch_bits(w.bits, [&]<int B>() {
                            if (bf_en) exl3_prefill_gemm_hip_db_splitk_kernel<B, true, true><<<grid, 256, 0, stream>>>(
                                x_rot, w.trellis, partials, M, w.in_features, w.out_features, split_k);
                            else       exl3_prefill_gemm_hip_db_splitk_kernel<B, true, false><<<grid, 256, 0, stream>>>(
                                x_rot, w.trellis, partials, M, w.in_features, w.out_features, split_k);
                        });
                        if (out_fp32) exl3_splitk_reduce_wht128_svh_kernel<true, true><<<rgrid, 256, 0, stream>>>(
                            partials, w.svh, y_f32, nullptr, M, w.out_features, split_k, y_row_stride);
                        else          exl3_splitk_reduce_wht128_svh_kernel<false, true><<<rgrid, 256, 0, stream>>>(
                            partials, w.svh, nullptr, y_f16, M, w.out_features, split_k, y_row_stride);
                    } else {
                        exl3_dispatch_bits(w.bits, [&]<int B>() {
                            if (bf_en) exl3_prefill_gemm_hip_db_splitk_kernel<B, false, true><<<grid, 256, 0, stream>>>(
                                x_rot, w.trellis, partials, M, w.in_features, w.out_features, split_k);
                            else       exl3_prefill_gemm_hip_db_splitk_kernel<B, false, false><<<grid, 256, 0, stream>>>(
                                x_rot, w.trellis, partials, M, w.in_features, w.out_features, split_k);
                        });
                        if (out_fp32) exl3_splitk_reduce_wht128_svh_kernel<true, false><<<rgrid, 256, 0, stream>>>(
                            partials, w.svh, y_f32, nullptr, M, w.out_features, split_k, y_row_stride);
                        else          exl3_splitk_reduce_wht128_svh_kernel<false, false><<<rgrid, 256, 0, stream>>>(
                            partials, w.svh, nullptr, y_f16, M, w.out_features, split_k, y_row_stride);
                    }
                    HF_CUDA_CHECK(cudaPeekAtLastError());
                    return;
                }
            }
        }

        // Auto heuristic (200): BM=256 when M>=256 and CTA count fills WGPs evenly or >= 1.5x WGPs (NEFON_EXL3_HIP_BM256_RELAX=1).
        bool use_bm256 = false;
        if (hip_db_mode >= 256 && M >= 256) {
            use_bm256 = true;
        } else if (hip_db_mode == 200 && M >= 256) {
            const int ctas256 = n_blocks * ((M + 255) / 256);
            // Good when exact multiple of WGP count (48, 96, 144, 192, 288...) or relaxed >= 1.5x WGPs (e.g. gdp_wv c256=72 on 48 WGPs!)
            const bool balanced = (ctas256 >= hip_wgp_count) && ((ctas256 % hip_wgp_count) == 0);
            const bool relaxed_ok = (hip_bm256_relax >= 2 && ctas256 > hip_wgp_count) ||
                                    (hip_bm256_relax == 1 && ctas256 * 2 >= hip_wgp_count * 3);
            const bool deep_k_1wave = (ctas256 <= hip_wgp_count && w.in_features >= 8192);
            use_bm256 = (balanced || relaxed_ok) && !deep_k_1wave &&
                        !exl3_hip_shexp_bm128(w, ctas256, hip_wgp_count);
        }
        const bool use_bm128 = (!use_bm256 && hip_db_mode >= 128 && M >= 128);
        if (use_bm256) {
            dim3 grid(n_blocks, (M + 255) / 256);
            auto launch_db256 = [&]<int B>() {
                if (out_fp32) {
                    if (bf_en) exl3_prefill_gemm_hip_db_bm256_kernel<B, true, false, true><<<grid, 512, 0, stream>>>(
                        x_rot, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features, y_row_stride);
                    else       exl3_prefill_gemm_hip_db_bm256_kernel<B, true, false, false><<<grid, 512, 0, stream>>>(
                        x_rot, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features, y_row_stride);
                } else {
                    if (bf_en) exl3_prefill_gemm_hip_db_bm256_kernel<B, false, false, true><<<grid, 512, 0, stream>>>(
                        x_rot, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features, y_row_stride);
                    else       exl3_prefill_gemm_hip_db_bm256_kernel<B, false, false, false><<<grid, 512, 0, stream>>>(
                        x_rot, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features, y_row_stride);
                }
            };
            exl3_dispatch_bits(w.bits, launch_db256);
        } else if (use_bm128) {
            dim3 grid(n_blocks, (M + 127) / 128);
            auto launch_db128 = [&]<int B>() {
                if (out_fp32) {
                    if (bf_en) exl3_prefill_gemm_hip_db_kernel<B, 128, true, false, true><<<grid, 256, 0, stream>>>(
                        x_rot, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features, y_row_stride);
                    else       exl3_prefill_gemm_hip_db_kernel<B, 128, true, false, false><<<grid, 256, 0, stream>>>(
                        x_rot, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features, y_row_stride);
                } else {
                    if (bf_en) exl3_prefill_gemm_hip_db_kernel<B, 128, false, false, true><<<grid, 256, 0, stream>>>(
                        x_rot, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features, y_row_stride);
                    else       exl3_prefill_gemm_hip_db_kernel<B, 128, false, false, false><<<grid, 256, 0, stream>>>(
                        x_rot, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features, y_row_stride);
                }
            };
            exl3_dispatch_bits(w.bits, launch_db128);
        } else {
            dim3 grid(n_blocks, (M + 63) / 64);
            auto launch_db64 = [&]<int B>() {
                if (out_fp32) {
                    if (bf_en) exl3_prefill_gemm_hip_db_kernel<B, 64, true, false, true><<<grid, 256, 0, stream>>>(
                        x_rot, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features, y_row_stride);
                    else       exl3_prefill_gemm_hip_db_kernel<B, 64, true, false, false><<<grid, 256, 0, stream>>>(
                        x_rot, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features, y_row_stride);
                } else {
                    if (bf_en) exl3_prefill_gemm_hip_db_kernel<B, 64, false, false, true><<<grid, 256, 0, stream>>>(
                        x_rot, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features, y_row_stride);
                    else       exl3_prefill_gemm_hip_db_kernel<B, 64, false, false, false><<<grid, 256, 0, stream>>>(
                        x_rot, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features, y_row_stride);
                }
            };
            exl3_dispatch_bits(w.bits, launch_db64);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
#endif

    // BM=64 uses 96 regs (2 CTAs/SM -> 2x occupancy over BM=128's 166 regs!) with 1-phase epilogue!
    dim3 grid(n_blocks, (M + 63) / 64);
    auto launch_142t = [&]<int B>() {
        if (out_fp32) exl3_prefill_gemm_142t_kernel<B, 64, true><<<grid, 256, 0, stream>>>(
            x_rot, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features, y_row_stride);
        else          exl3_prefill_gemm_142t_kernel<B, 64, false><<<grid, 256, 0, stream>>>(
            x_rot, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features, y_row_stride);
    };
    exl3_dispatch_bits(w.bits, launch_142t);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_exl3_linear_prefill(
    const half* x,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    bool input_prerotated,
    int y_row_stride
) {
    launch_exl3_linear_prefill_budget(
        x, scratch, 0ULL, w, y_f32, y_f16, M, stream, input_prerotated, y_row_stride);
}

// Fused W1 prefill GEMM -> WHT128 -> w1.svh -> clampedReLU2 -> w2.suh -> WHT128 -> FP16(a1_rot).
// Eliminates the full FP32 intermediate write+read round-trip (55.71 GB at 42.5K ctx) + 1 kernel launch!
bool launch_exl3_linear_clamped_relu2_wht128_f16(
    const half* x_rot,
    void* scratch,
    size_t scratch_bytes,
    const Exl3Linear& w1,
    const half* w2_suh,
    float clamp_scale,
    half* a1_rot_out,
    int M,
    cudaStream_t stream
) {
    static const int cublas_mode = []() {
        const char* s = std::getenv("HF_EXL3_CUBLAS");
        return s ? std::atoi(s) : 0;
    }();
    if ((cublas_mode > 0 && cublas_mode != 6) || M <= 0 || x_rot == nullptr || a1_rot_out == nullptr ||
        w1.trellis == nullptr || w1.svh == nullptr || w2_suh == nullptr ||
        w1.in_features <= 0 || w1.out_features <= 0 ||
        (w1.in_features & 127) != 0 || (w1.out_features & 127) != 0) {
        return false;
    }

    const int n_blocks = w1.out_features >> 7;
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
#if !defined(NEFON_HIP_WMMA_GFX12)
    if (scratch != nullptr && scratch_bytes != 0 &&
        (reinterpret_cast<uintptr_t>(scratch) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(x_rot) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(a1_rot_out) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(w2_suh) & 7u) == 0u &&
        exl3_mr_wht_i8_prefill_eligible(w1, M, scratch_bytes)) {
        const size_t x_elems = static_cast<size_t>(M) * w1.in_features;
        const size_t y_elems = static_cast<size_t>(M) * w1.out_features;
        ScratchBumpAllocator sb(scratch, scratch_bytes);
        auto* x_q_i8 = sb.alloc_typed<int8_t>(x_elems);
        auto* s_x = sb.alloc_typed<float>(M);
        auto* row_sum_xq = sb.alloc_typed<int32_t>(M);
        const auto overlaps_scratch = [&](const half* ptr, size_t elems) {
            const auto begin = reinterpret_cast<uintptr_t>(ptr);
            const auto base = reinterpret_cast<uintptr_t>(scratch);
            return begin <= base ? base - begin < elems * sizeof(half) : begin - base < sb.used();
        };
        if (!overlaps_scratch(x_rot, x_elems) && !overlaps_scratch(a1_rot_out, y_elems)) {
            exl3_mr_wht_quant_i8_only_kernel<<<M, 256, 0, stream>>>(
                x_rot, x_q_i8, s_x, row_sum_xq, M, w1.in_features);
            const dim3 grid(n_blocks, (M + 255) / 256);
            auto launch = [&]<int B, bool IL>() {
                if constexpr (IL) {
                    if (exl3_prefill_w89_nonmoe_opt_enabled()) {
                        exl3_mr_wht_iu8_bm256_clamped_relu2_wht128<B, true, false, true><<<grid, 512, 0, stream>>>(
                            x_q_i8, s_x, row_sum_xq, w1.trellis, w1.svh, w2_suh, clamp_scale,
                            a1_rot_out, M, w1.in_features, w1.out_features);
                        return;
                    }
                }
                exl3_mr_wht_iu8_bm256_clamped_relu2_wht128<B, IL><<<grid, 512, 0, stream>>>(
                    x_q_i8, s_x, row_sum_xq, w1.trellis, w1.svh, w2_suh, clamp_scale,
                    a1_rot_out, M, w1.in_features, w1.out_features);
            };
            auto launch_bits = [&]<bool IL>() {
                if (w1.bits == 4)      launch.template operator()<4, IL>();
                else if (w1.bits == 5) launch.template operator()<5, IL>();
                else                   launch.template operator()<8, IL>();
            };
            if (exl3_mr_wht_i8_interleave_enabled()) launch_bits.template operator()<true>();
            else                                     launch_bits.template operator()<false>();
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return true;
        }
    }
#endif
    static const int hip_db_mode = []() {
        const char* s = std::getenv("HF_EXL3_HIP_DB");
        return s ? std::atoi(s) : 200;
    }();
    static const int hip_splitk_en = []() {
        const char* s = std::getenv("HF_EXL3_HIP_SPLITK");
        return s ? std::atoi(s) : 2;
    }();
    static const int hip_splitk_mult = []() {
        const char* s = std::getenv("HF_EXL3_HIP_SK_MULT");
        return s ? std::atoi(s) : 2;
    }();
    static const int hip_sk_fp16 = []() {
        const char* s = hf::env::get("NEFON_EXL3_HIP_SK_FP16");
        return s ? std::atoi(s) : 1;
    }();
    static const int hip_bm256_relax = []() {
        const char* s = hf::env::get("NEFON_EXL3_HIP_BM256_RELAX");
        return s ? std::atoi(s) : 1;
    }();
    static const int hip_wgp_count = []() {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
            return prop.multiProcessorCount;
        }
        return 48;
    }();

    if (hip_db_mode > 0) {
        const bool bf_en = exl3_bias_free_enabled();
        const bool use_sk_fp16 = (hip_sk_fp16 != 0);
        const size_t sk_elem_bytes = use_sk_fp16 ? sizeof(half) : sizeof(float);

        // BM=256 Split-K (e.g. shexp_w1 N=4096, K=3072, bits>=5).
        if (scratch != nullptr && hip_splitk_en >= 2 && hip_splitk_mult >= 2 && M >= 256 && exl3_bpw_from_code(w1.bits) >= 5.0f &&
            w1.out_features >= 3072 && w1.out_features <= 4096 &&
            w1.in_features >= 3072 && (w1.in_features & 31) == 0 && (w1.out_features & 127) == 0) {
            const int m_blks256 = (M + 255) / 256;
            const int base_ctas = n_blocks * m_blks256;
            int split_k = 1;
            if (base_ctas < hip_wgp_count * hip_splitk_mult) {
                if (base_ctas <= hip_wgp_count) {
                    split_k = 2;
                } else if ((base_ctas % hip_wgp_count) != 0) {
                    if (((base_ctas * 2) % hip_wgp_count) == 0) split_k = 2;
                    else if (((base_ctas * 3) % hip_wgp_count) == 0) split_k = 3;
                }
            }
            const int max_sk_k = (w1.in_features >> 5) / 4;
            split_k = std::min(split_k, std::max(1, max_sk_k));
            const size_t plane_bytes = static_cast<size_t>(M) * static_cast<size_t>(w1.out_features) * sk_elem_bytes;
            if (split_k >= 2 && (static_cast<size_t>(split_k) * plane_bytes + 4096ULL) <= scratch_bytes) {
                dim3 grid(n_blocks, m_blks256, split_k);
                dim3 rgrid(n_blocks, (M + 7) / 8);
                if (use_sk_fp16) {
                    exl3_dispatch_bits(w1.bits, [&]<int B>() {
                        if (bf_en) exl3_prefill_gemm_hip_db_bm256_splitk_kernel<B, true, true><<<grid, 512, 0, stream>>>(
                            x_rot, w1.trellis, scratch, M, w1.in_features, w1.out_features, split_k);
                        else       exl3_prefill_gemm_hip_db_bm256_splitk_kernel<B, true, false><<<grid, 512, 0, stream>>>(
                            x_rot, w1.trellis, scratch, M, w1.in_features, w1.out_features, split_k);
                    });
                    exl3_splitk_reduce_wht128_svh_kernel<false, true, true><<<rgrid, 256, 0, stream>>>(
                        scratch, w1.svh, nullptr, a1_rot_out, M, w1.out_features, split_k, 0, w2_suh, clamp_scale);
                } else {
                    exl3_dispatch_bits(w1.bits, [&]<int B>() {
                        if (bf_en) exl3_prefill_gemm_hip_db_bm256_splitk_kernel<B, false, true><<<grid, 512, 0, stream>>>(
                            x_rot, w1.trellis, scratch, M, w1.in_features, w1.out_features, split_k);
                        else       exl3_prefill_gemm_hip_db_bm256_splitk_kernel<B, false, false><<<grid, 512, 0, stream>>>(
                            x_rot, w1.trellis, scratch, M, w1.in_features, w1.out_features, split_k);
                    });
                    exl3_splitk_reduce_wht128_svh_kernel<false, false, true><<<rgrid, 256, 0, stream>>>(
                        scratch, w1.svh, nullptr, a1_rot_out, M, w1.out_features, split_k, 0, w2_suh, clamp_scale);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return true;
            }
        }

        // Small-N Split-K (BM=64, BN=128).
        if (scratch != nullptr && hip_splitk_en > 0 && M >= 64 && w1.out_features <= 768 && w1.in_features >= 512 &&
            (w1.in_features & 31) == 0 && (w1.out_features & 127) == 0) {
            const int m_blks64 = (M + 63) / 64;
            const int base_ctas = n_blocks * m_blks64;
            const int target_ctas = hip_wgp_count * std::max(2, hip_splitk_mult);
            if (base_ctas < target_ctas) {
                int split_k = (target_ctas + base_ctas - 1) / base_ctas;
                if (w1.out_features == 768 && base_ctas == hip_wgp_count && hip_splitk_mult <= 3) split_k = 3;
                const int max_sk_k = (w1.in_features >> 5) / 4;
                split_k = std::min(split_k, std::max(1, max_sk_k));
                const size_t plane_bytes = static_cast<size_t>(M) * static_cast<size_t>(w1.out_features) * sk_elem_bytes;
                const size_t max_sk_mem = (plane_bytes > 0) ? ((scratch_bytes > 4096ULL ? (scratch_bytes - 4096ULL) : 0ULL) / plane_bytes) : 0ULL;
                split_k = std::min(split_k, static_cast<int>(max_sk_mem));
                if (split_k >= 2 && (static_cast<size_t>(split_k) * plane_bytes + 4096ULL) <= scratch_bytes) {
                    dim3 grid(n_blocks, m_blks64, split_k);
                    dim3 rgrid(n_blocks, (M + 7) / 8);
                    if (use_sk_fp16) {
                        exl3_dispatch_bits(w1.bits, [&]<int B>() {
                            if (bf_en) exl3_prefill_gemm_hip_db_splitk_kernel<B, true, true><<<grid, 256, 0, stream>>>(
                                x_rot, w1.trellis, scratch, M, w1.in_features, w1.out_features, split_k);
                            else       exl3_prefill_gemm_hip_db_splitk_kernel<B, true, false><<<grid, 256, 0, stream>>>(
                                x_rot, w1.trellis, scratch, M, w1.in_features, w1.out_features, split_k);
                        });
                        exl3_splitk_reduce_wht128_svh_kernel<false, true, true><<<rgrid, 256, 0, stream>>>(
                            scratch, w1.svh, nullptr, a1_rot_out, M, w1.out_features, split_k, 0, w2_suh, clamp_scale);
                    } else {
                        exl3_dispatch_bits(w1.bits, [&]<int B>() {
                            if (bf_en) exl3_prefill_gemm_hip_db_splitk_kernel<B, false, true><<<grid, 256, 0, stream>>>(
                                x_rot, w1.trellis, scratch, M, w1.in_features, w1.out_features, split_k);
                            else       exl3_prefill_gemm_hip_db_splitk_kernel<B, false, false><<<grid, 256, 0, stream>>>(
                                x_rot, w1.trellis, scratch, M, w1.in_features, w1.out_features, split_k);
                        });
                        exl3_splitk_reduce_wht128_svh_kernel<false, false, true><<<rgrid, 256, 0, stream>>>(
                            scratch, w1.svh, nullptr, a1_rot_out, M, w1.out_features, split_k, 0, w2_suh, clamp_scale);
                    }
                    HF_CUDA_CHECK(cudaPeekAtLastError());
                    return true;
                }
            }
        }

        bool use_bm256 = false;
        if (hip_db_mode >= 256 && M >= 256) {
            use_bm256 = true;
        } else if (hip_db_mode == 200 && M >= 256) {
            const int ctas256 = n_blocks * ((M + 255) / 256);
            const bool balanced = (ctas256 >= hip_wgp_count) && ((ctas256 % hip_wgp_count) == 0);
            const bool relaxed_ok = (hip_bm256_relax >= 2 && ctas256 > hip_wgp_count) ||
                                    (hip_bm256_relax == 1 && ctas256 * 2 >= hip_wgp_count * 3);
            const bool deep_k_1wave = (ctas256 <= hip_wgp_count && w1.in_features >= 8192);
            use_bm256 = (balanced || relaxed_ok) && !deep_k_1wave &&
                        !exl3_hip_shexp_bm128(w1, ctas256, hip_wgp_count);
        }
        const bool use_bm128 = (!use_bm256 && hip_db_mode >= 128 && M >= 128);
        if (use_bm256) {
            dim3 grid(n_blocks, (M + 255) / 256);
            exl3_dispatch_bits(w1.bits, [&]<int B>() {
                if (bf_en) exl3_prefill_gemm_hip_db_bm256_kernel<B, false, true, true><<<grid, 512, 0, stream>>>(
                    x_rot, w1.trellis, w1.svh, nullptr, a1_rot_out, M, w1.in_features, w1.out_features, 0, w2_suh, clamp_scale);
                else       exl3_prefill_gemm_hip_db_bm256_kernel<B, false, true, false><<<grid, 512, 0, stream>>>(
                    x_rot, w1.trellis, w1.svh, nullptr, a1_rot_out, M, w1.in_features, w1.out_features, 0, w2_suh, clamp_scale);
            });
        } else if (use_bm128) {
            dim3 grid(n_blocks, (M + 127) / 128);
            exl3_dispatch_bits(w1.bits, [&]<int B>() {
                if (bf_en) exl3_prefill_gemm_hip_db_kernel<B, 128, false, true, true><<<grid, 256, 0, stream>>>(
                    x_rot, w1.trellis, w1.svh, nullptr, a1_rot_out, M, w1.in_features, w1.out_features, 0, w2_suh, clamp_scale);
                else       exl3_prefill_gemm_hip_db_kernel<B, 128, false, true, false><<<grid, 256, 0, stream>>>(
                    x_rot, w1.trellis, w1.svh, nullptr, a1_rot_out, M, w1.in_features, w1.out_features, 0, w2_suh, clamp_scale);
            });
        } else {
            dim3 grid(n_blocks, (M + 63) / 64);
            exl3_dispatch_bits(w1.bits, [&]<int B>() {
                if (bf_en) exl3_prefill_gemm_hip_db_kernel<B, 64, false, true, true><<<grid, 256, 0, stream>>>(
                    x_rot, w1.trellis, w1.svh, nullptr, a1_rot_out, M, w1.in_features, w1.out_features, 0, w2_suh, clamp_scale);
                else       exl3_prefill_gemm_hip_db_kernel<B, 64, false, true, false><<<grid, 256, 0, stream>>>(
                    x_rot, w1.trellis, w1.svh, nullptr, a1_rot_out, M, w1.in_features, w1.out_features, 0, w2_suh, clamp_scale);
            });
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
#else
    (void)scratch; (void)scratch_bytes;
#endif
    dim3 grid(n_blocks, (M + 63) / 64);
    exl3_dispatch_bits(w1.bits, [&]<int B>() {
        exl3_prefill_gemm_142t_kernel<B, 64, false, true><<<grid, 256, 0, stream>>>(
            x_rot, w1.trellis, w1.svh, nullptr, a1_rot_out, M, w1.in_features, w1.out_features, 0, w2_suh, clamp_scale);
    });
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

// ============================================================================
// Sprint-1B Part 3 (Opus-K3-Direct-INT8): pre-quantized INT8 input entry point for the fused
// W1 GEMM above. Consumes the (x_q_i8 [M, K], s_x [M], row_sum_xq [M]) triple emitted by
// hf::nemochonk::opus_k3::launch_opus_k3_fused_norm_wht_fp24_to_i8 (RMSNorm -> suh -> WHT-128 ->
// FP16-rounded absmax -> symmetric INT8 in one pass), so the standalone
// exl3_mr_wht_quant_i8_only_kernel launch and its FP16 x_rot read are skipped.
// Same IU8 kernel with the same inputs as the i8 branch of
// launch_exl3_linear_clamped_relu2_wht128_f16 => identical a1_rot_out. No scratch needed.
// Opt-in via NEFON_OPUS_K3_DIRECT_I8 (default 0 -> returns false and launches nothing; the
// caller then runs launch_opus_k3_fused_norm_wht_fp24 + launch_exl3_linear_clamped_relu2_wht128_f16).
// ============================================================================
// Probe for callers that must decide BEFORE producing the INT8 triple (i.e. before launching
// the K3 Direct-INT8 kernel): true iff the launcher below would dispatch.
bool exl3_mr_wht_i8_clamped_relu2_prequant_eligible(
    const Exl3Linear& w1,
    int M,
    const int8_t* x_q_i8,
    const float* s_x,
    const int32_t* row_sum_xq,
    const half* w2_suh,
    half* a1_rot_out
) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_k3_direct_i8_enabled() || M <= 0 ||
        x_q_i8 == nullptr || s_x == nullptr || row_sum_xq == nullptr || a1_rot_out == nullptr ||
        w1.trellis == nullptr || w1.svh == nullptr || w2_suh == nullptr ||
        w1.in_features <= 0 || w1.out_features <= 0 ||
        (w1.in_features & 127) != 0 || (w1.out_features & 127) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q_i8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a1_rot_out) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(w2_suh) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(s_x) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(row_sum_xq) & 3u) != 0u) {
        return false;
    }
    // Same dispatch preconditions as the i8 branch of the FP16-input launcher (MR-WHT-I8 gate,
    // DB mode, gfx11-only, cuBLAS routing, M >= 256, shapes, BM=256 occupancy floor). The INT8
    // triple is already materialized, so only its scratch-bytes check is bypassed.
    constexpr size_t kPrequantNoScratchLimit = static_cast<size_t>(-1);
    return exl3_mr_wht_i8_prefill_eligible(w1, M, kPrequantNoScratchLimit);
#else
    (void)w1; (void)M; (void)x_q_i8; (void)s_x; (void)row_sum_xq; (void)w2_suh; (void)a1_rot_out;
    return false;
#endif
}

// W56B P2 (L9b): opt-in for the fused per-64-col INT8 a1 epilogue. Only the PREQUANT entry can
// offer it -- launch_exl3_linear_clamped_relu2_wht128_f16 is also extern-declared in
// nemochonk_quant.cu, which is not ours to touch, so its mangled name must not change.
bool exl3_shexp_fused_i8_epi_enabled() {
    static const int on = []() -> int {
        const char* s = hf::env::get("NEFON_SHEXP_FUSED_I8_EPI");
        return (s && s[0] && s[0] != '0') ? 1 : 0;
    }();
    return on != 0;
}

// Returns true iff launched; false means the caller must fall back to the FP16-input path
// (gate off, ineligible shape, misaligned pointers). Check errors with cudaPeekAtLastError.
// a1_int8_out: write the 256 B MR-WHT-I8 slot grid into a1_rot_out's own bytes instead of FP16.
// The CALLER owns the contract -- it must only pass true when the w2 consumer it will run next
// reads that format, and the shape must satisfy (out_features % 128) == 0 (checked below).
bool launch_exl3_linear_clamped_relu2_wht128_prequant_i8(
    const int8_t* x_q_i8,
    const float* s_x,
    const int32_t* row_sum_xq,
    const Exl3Linear& w1,
    const half* w2_suh,
    float clamp_scale,
    half* a1_rot_out,
    int M,
    cudaStream_t stream,
    bool a1_int8_out
) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_mr_wht_i8_clamped_relu2_prequant_eligible(w1, M, x_q_i8, s_x, row_sum_xq, w2_suh, a1_rot_out)) {
        return false;
    }
    // The INT8 slot grid is only in-place when out_features * 2 B == (out_features / 128) * 256 B,
    // i.e. exactly when out_features is a multiple of 128 -- which the BN = 128 grid already needs.
    // Refuse rather than silently fall back to FP16: the caller decided the byte format up front.
    const bool i8_out = a1_int8_out && exl3_shexp_fused_i8_epi_enabled();
    if (a1_int8_out && !i8_out) return false;
    if (i8_out && (w1.out_features & 127) != 0) return false;
    const int n_blocks = w1.out_features >> 7;
    const dim3 grid(n_blocks, (M + 255) / 256);
    auto launch = [&]<int B, bool IL, bool I8O>() {
        if constexpr (IL && !I8O) {
            if (exl3_prefill_w89_nonmoe_opt_enabled()) {
                exl3_mr_wht_iu8_bm256_clamped_relu2_wht128<B, true, false, true><<<grid, 512, 0, stream>>>(
                    x_q_i8, s_x, row_sum_xq, w1.trellis, w1.svh, w2_suh, clamp_scale,
                    a1_rot_out, M, w1.in_features, w1.out_features);
                return;
            }
        }
        exl3_mr_wht_iu8_bm256_clamped_relu2_wht128<B, IL, I8O><<<grid, 512, 0, stream>>>(
            x_q_i8, s_x, row_sum_xq, w1.trellis, w1.svh, w2_suh, clamp_scale,
            a1_rot_out, M, w1.in_features, w1.out_features);
    };
    auto launch_bits = [&]<bool IL, bool I8O>() {
        if (w1.bits == 4)      launch.template operator()<4, IL, I8O>();
        else if (w1.bits == 5) launch.template operator()<5, IL, I8O>();
        else                   launch.template operator()<8, IL, I8O>();
    };
    if (exl3_mr_wht_i8_interleave_enabled()) {
        if (i8_out) launch_bits.template operator()<true, true>();
        else        launch_bits.template operator()<true, false>();
    } else {
        if (i8_out) launch_bits.template operator()<false, true>();
        else        launch_bits.template operator()<false, false>();
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)x_q_i8; (void)s_x; (void)row_sum_xq; (void)w1; (void)w2_suh; (void)clamp_scale;
    (void)a1_rot_out; (void)M; (void)stream; (void)a1_int8_out;
    return false;
#endif
}

// Wave-80 P1-E1: Eligibility and zero-repack launcher for the PER_KB 256 B slot-grid W2 consumer
// paired with NEFON_SHEXP_FUSED_I8_EPI=1 (launch_exl3_linear_clamped_relu2_wht128_prequant_i8(..., true)).
bool exl3_mr_wht_i8_per_kb_slot_eligible(
    const Exl3Linear& w,
    int M,
    const void* a1_slot_grid,
    const float* y_f32,
    const half* y_f16,
    int y_row_stride = 0
) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_shexp_fused_i8_epi_enabled() || exl3_mr_wht_i8_bk32_enabled()) return false;
    if (a1_slot_grid == nullptr || (y_f32 == nullptr && y_f16 == nullptr)) return false;
    if ((reinterpret_cast<uintptr_t>(a1_slot_grid) & 15u) != 0u) return false;
    if (y_row_stride != 0 && (y_row_stride < w.out_features || (y_row_stride & 3) != 0)) return false;
    const bool out_fp32 = (y_f32 != nullptr && y_f16 == nullptr);
    if (out_fp32 && (reinterpret_cast<uintptr_t>(y_f32) & 15u) != 0u) return false;
    if (!out_fp32 && (reinterpret_cast<uintptr_t>(y_f16) & 7u) != 0u) return false;
    return exl3_mr_wht_i8_prefill_eligible(w, M, static_cast<size_t>(-1));
#else
    (void)w; (void)M; (void)a1_slot_grid; (void)y_f32; (void)y_f16; (void)y_row_stride;
    return false;
#endif
}

bool launch_exl3_linear_prefill_budget_per_kb_slot_i8(
    const uint8_t* a1_slot_grid,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int y_row_stride = 0
) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    if (!exl3_mr_wht_i8_per_kb_slot_eligible(w, M, a1_slot_grid, y_f32, y_f16, y_row_stride)) {
        return false;
    }
    const bool out_fp32 = (y_f32 != nullptr && y_f16 == nullptr);
    const int n_blocks = w.out_features >> 7;
    const dim3 grid(static_cast<unsigned int>(n_blocks), static_cast<unsigned int>((M + 255) / 256));
    auto run_bits = [&]<int B>() {
        auto launch = [&]<bool IL>() {
            if (out_fp32) {
                exl3_prefill_gemm_hip_mr_wht_iu8_per_kb_kernel<B, true, IL><<<grid, 1024, 0, stream>>>(
                    a1_slot_grid, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features, y_row_stride);
            } else {
                exl3_prefill_gemm_hip_mr_wht_iu8_per_kb_kernel<B, false, IL><<<grid, 1024, 0, stream>>>(
                    a1_slot_grid, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features, y_row_stride);
            }
        };
        if (exl3_mr_wht_i8_interleave_enabled()) launch.template operator()<true>();
        else                                    launch.template operator()<false>();
    };
    if (w.bits == 4)      run_bits.template operator()<4>();
    else if (w.bits == 5) run_bits.template operator()<5>();
    else                  run_bits.template operator()<8>();
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)a1_slot_grid; (void)w; (void)y_f32; (void)y_f16; (void)M; (void)stream; (void)y_row_stride;
    return false;
#endif
}

// ---------------------------------------------------------------------------
// WS-A-3 (Wave-29): descending tile-M opt-in for the multi-output prefill super-GEMM.
//
// Why a request flag and not a parameter: launch_exl3_prefill_multi_4out() is reached
// from nemochonk_engine.cu only indirectly, through launch_exl3_matrix_linear_multi()
// in moe_trellis_verify.cu, whose Exl3MultiSpec carries no producer identity. Adding a
// parameter would require editing include/kernel_contract.cuh and moe_trellis_verify.cu,
// which are owned by other Wave-29 builders. The engine therefore brackets exactly the
// GDP_4out call with request_reverse_m(true)/(false) (see nemochonk_engine.cu
// run_mixer(), GDP can_fuse_4 prefill branch). DSA_4out / DSA_3out / MTP / every other
// multi call site never sets it and so always keeps ascending order.
//
// Safety: the flag is thread_local (one engine thread issues prefill launches), it is
// consumed-and-cleared on the first entry to launch_exl3_prefill_multi_4out(), and the
// engine clears it again after the call. A fallback path that never reaches the launcher
// therefore cannot leak the request into the next projection.
// Kill switch: NEFON_EXL3_MULTI_REVERSE_M=0 (default 1 = honour requests).
// ---------------------------------------------------------------------------
static thread_local bool t_exl3_prefill_multi_reverse_m_req = false;

static inline bool exl3_multi_reverse_m_enabled() {
    static const bool en = []() {
        if (const char* s = hf::env::get("NEFON_EXL3_MULTI_REVERSE_M"); s && s[0]) {
            return !(s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F');
        }
        return true;
    }();
    return en;
}

void nefon_exl3_prefill_multi_request_reverse_m(bool on) noexcept {
    t_exl3_prefill_multi_reverse_m_req = on;
}

// Pointer-table BM=256 multi-output prefill super-GEMM (count in 2..4, uniform K; supports mixed BPW when wave-owned).
// When OUT_BF16 == true, y_f16_ptrs carries uint16_t* packed BF16 outputs (cast to half* in args.y_f16),
// while y_f32_ptrs remains an optional per-projection FP32 destination (e.g. d_buf_zgate_ on gdp_4out[3]).
// Returns true if launched, false if caller should fall back to per-projection / FP32 launches.
template <bool OUT_BF16>
static bool launch_exl3_prefill_multi_4out_impl(
    const half* const* x_rot_ptrs,
    const Exl3Linear* const* weights,
    float* const* y_f32_ptrs,
    half* const* y_f16_ptrs,
    const int* y_row_strides,
    int count,
    int M,
    cudaStream_t stream
) {
    // WS-A-3: consume-and-clear the descending tile-M request before ANY early return,
    // so a fallback can never leak it into the next projection's launch.
    const bool reverse_m_req = t_exl3_prefill_multi_reverse_m_req;
    t_exl3_prefill_multi_reverse_m_req = false;
    (void)reverse_m_req;
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    static const int hip_db_mode = []() {
        const char* s = std::getenv("HF_EXL3_HIP_DB");
        return s ? std::atoi(s) : 200;
    }();
    static const int hip_multi_bm256 = []() {
        const char* s = hf::env::get("NEFON_EXL3_HIP_MULTI_BM256");
        return s ? std::atoi(s) : 1; // 0=off, 1=ctas256 >= 1.5*WGP (GDP_4out/DSA_4out), 2=ctas256 >= 1.0*WGP
    }();
    static const bool use_wave_owned = []() {
        // Silicon-verified opt-in: standard BM256 beat wave-owned by ~25 ms at 56K prefill on RX 7900 XTX.
        const char* s = hf::env::get("NEFON_EXL3_GDP_WAVE_OWNED");
        return (s && s[0] && (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T'));
    }();
    static const bool allow_mixed_bpw = []() {
        const char* s = hf::env::get("NEFON_EXL3_HIP_MULTI_MIXED");
        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    static const bool mixed_multi_legacy = []() {
        const char* s = hf::env::get("NEFON_EXL3_MIXED_MULTI_LEGACY");
        return (s && s[0] && (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T'));
    }();
    static const int hip_wgp_count = []() {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
            return prop.multiProcessorCount;
        }
        return 48;
    }();
    if (hip_db_mode <= 0 || hip_multi_bm256 <= 0 || M < 256 || count < 2 || count > 4 ||
        x_rot_ptrs == nullptr || weights == nullptr || (y_f32_ptrs == nullptr && y_f16_ptrs == nullptr) ||
        weights[0] == nullptr) {
        return false;
    }
    const int base_bits = weights[0]->bits;
    const int K = weights[0]->in_features;
    if (K <= 0 || (K & 31) != 0) return false;

    static const bool dev_is_gfx12 = []() {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
                return std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
            }
        }
        return false;
    }();
    const bool wave_supported =
#ifndef NEFON_HIP_WMMA_GFX12
        (use_wave_owned && !dev_is_gfx12);
#else
        false;
#endif

    Exl3PrefillMultiArgs args{};
    args.count = count;
    // WS-A-3: only the shared-memory double-buffered multi kernels read reverse_m. The
    // wave-owned variant below is silicon-verified slower and is left strictly untouched.
    args.reverse_m = (reverse_m_req && exl3_multi_reverse_m_enabled()) ? 1 : 0;
    int cum_blk128 = 0;
    bool has_mixed_bits = false;
    bool all_5_or_8 = true;
    for (int i = 0; i < count; ++i) {
        const Exl3Linear* w = weights[i];
        if (w == nullptr || x_rot_ptrs[i] == nullptr ||
            w->trellis == nullptr || w->suh == nullptr || w->svh == nullptr ||
            w->in_features != K ||
            w->out_features <= 0 || (w->out_features & 127) != 0) {
            return false;
        }
        if (w->bits != 5 && w->bits != 8) all_5_or_8 = false;
        if (w->bits != base_bits) {
            if (!allow_mixed_bpw || (!wave_supported && mixed_multi_legacy)) return false;
            has_mixed_bits = true;
        }
        const int ys = y_row_strides ? y_row_strides[i] : 0;
        if (ys < 0 || (ys != 0 && (ys < w->out_features || (ys & 3) != 0))) return false;
        float* const yf = y_f32_ptrs ? y_f32_ptrs[i] : nullptr;
        half*  const yh = y_f16_ptrs ? y_f16_ptrs[i] : nullptr;
        if constexpr (OUT_BF16) {
            if (yf == nullptr && yh == nullptr) return false;
            if (yh != nullptr && (reinterpret_cast<uintptr_t>(yh) & 7u) != 0u) return false;
            if (yf != nullptr && (reinterpret_cast<uintptr_t>(yf) & 15u) != 0u) return false;
        }
        args.x_rot[i]        = x_rot_ptrs[i];
        args.trellis[i]      = w->trellis;
        args.svh[i]          = w->svh;
        args.y_f32[i]        = yf;
        args.y_f16[i]        = yh;
        args.out_n[i]        = w->out_features;
        args.y_row_stride[i] = ys;
        args.bits[i]         = w->bits;
        args.blk128_off[i]   = cum_blk128;
        cum_blk128 += (w->out_features >> 7);
    }
    args.blk128_off[count] = cum_blk128;

    const int m_blks256 = (M + 255) / 256;
    const int ctas256 = cum_blk128 * m_blks256;
    const int m_blks128 = (M + 127) / 128;
    const int ctas128 = cum_blk128 * m_blks128;
    const bool enough_ctas = (hip_multi_bm256 >= 2)
        ? (ctas256 >= hip_wgp_count)
        : (ctas256 * 2 >= hip_wgp_count * 3);
    if (!enough_ctas) return false;

    dim3 grid(cum_blk128, m_blks256);
#if !defined(NEFON_HIP_WMMA_GFX12)
    // W35-1: Opt-in MR-WHT-I8 v2 for multi-3out/4out (covers gdp_4out + dsa_3out -> ~96% of dense!).
    // Quantizes each unique x_rot_ptrs[i] ONCE in a single batched launch (0 col_mean, 0 mean_y_mu).
    // Safe with HIP graph capture (never cudaMallocs inside capture; falls back to FP16 db_bm256).
    if (exl3_mr_wht_i8_enabled() && !wave_supported && !dev_is_gfx12 &&
        K <= 65536 && (K & 127) == 0 && (!has_mixed_bits || !OUT_BF16)) {
        bool all_iu8_bits = true;
        bool all_x_aligned = true;
        for (int i = 0; i < count; ++i) {
            const int b = args.bits[i];
            if (b != 4 && b != 5 && b != 8) all_iu8_bits = false;
            if ((reinterpret_cast<uintptr_t>(args.x_rot[i]) & 15u) != 0u) all_x_aligned = false;
        }
        if (all_iu8_bits && all_x_aligned) {
            int uniq_map[4] = {};
            const half* uniq_x[4] = {};
            int u_count = 0;
            for (int i = 0; i < count; ++i) {
                int found = -1;
                for (int j = 0; j < u_count; ++j) {
                    if (uniq_x[j] == args.x_rot[i]) { found = j; break; }
                }
                if (found < 0) { found = u_count; uniq_x[u_count++] = args.x_rot[i]; }
                uniq_map[i] = found;
            }
            const auto al256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
            const size_t xq_bytes = al256(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(int8_t));
            const size_t sx_bytes = al256(static_cast<size_t>(M) * sizeof(float));
            const size_t rs_bytes = al256(static_cast<size_t>(M) * sizeof(int32_t));
            const size_t per_u = xq_bytes + sx_bytes + rs_bytes;
            if (uint8_t* ws_base = exl3_mr_wht_multi_ws(per_u * static_cast<size_t>(u_count), stream)) {
                Exl3MrWhtQuantMultiArgs qargs{};
                qargs.count = u_count;
                for (int u = 0; u < u_count; ++u) {
                    uint8_t* ub = ws_base + static_cast<size_t>(u) * per_u;
                    qargs.x_rot[u]   = uniq_x[u];
                    qargs.x_q[u]     = reinterpret_cast<int8_t*>(ub);
                    qargs.s_x[u]     = reinterpret_cast<float*>(ub + xq_bytes);
                    qargs.row_sum[u] = reinterpret_cast<int32_t*>(ub + xq_bytes + sx_bytes);
                }
                dim3 g_q(static_cast<unsigned int>(M), static_cast<unsigned int>(u_count));
                exl3_mr_wht_quant_i8_multi_kernel<<<g_q, 256, 0, stream>>>(qargs, M, K);

                Exl3MrWhtMultiArgs margs{};
                margs.count = count;
                margs.reverse_m = args.reverse_m;
                for (int i = 0; i < count; ++i) {
                    const int u = uniq_map[i];
                    margs.x_q[i]          = qargs.x_q[u];
                    margs.s_x[i]          = qargs.s_x[u];
                    margs.row_sum[i]      = qargs.row_sum[u];
                    margs.trellis[i]      = args.trellis[i];
                    margs.svh[i]          = args.svh[i];
                    margs.y_f32[i]        = args.y_f32[i];
                    margs.y_f16[i]        = args.y_f16[i];
                    margs.out_n[i]        = args.out_n[i];
                    margs.y_row_stride[i] = args.y_row_stride[i];
                    margs.bits[i]         = args.bits[i];
                    margs.blk128_off[i]   = args.blk128_off[i];
                }
                margs.blk128_off[count] = args.blk128_off[count];
                if (exl3_mr_wht_i8_bk32_enabled()) {
                    if (has_mixed_bits) {
                        exl3_prefill_gemm_hip_mr_wht_iu8_multi_mixed_bm256_bk32_kernel<OUT_BF16><<<grid, 512, 0, stream>>>(margs, M, K);
                    } else if (base_bits == 4) {
                        exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_bk32_kernel<4, OUT_BF16><<<grid, 512, 0, stream>>>(margs, M, K);
                    } else if (base_bits == 5) {
                        exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_bk32_kernel<5, OUT_BF16><<<grid, 512, 0, stream>>>(margs, M, K);
                    } else {
                        exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_bk32_kernel<8, OUT_BF16><<<grid, 512, 0, stream>>>(margs, M, K);
                    }
                } else {
                    auto launch_bk64_m = [&]<bool IL, bool E2>() {
                        if constexpr (IL && E2) {
                            if (exl3_prefill_w89_nonmoe_opt_enabled()) {
                                if (has_mixed_bits) {
                                    exl3_prefill_gemm_hip_mr_wht_iu8_multi_mixed_bm256_kernel<OUT_BF16, true, true, true><<<grid, 512, 0, stream>>>(margs, M, K);
                                } else if (base_bits == 4) {
                                    exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel<4, OUT_BF16, true, true, true><<<grid, 512, 0, stream>>>(margs, M, K);
                                } else if (base_bits == 5) {
                                    exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel<5, OUT_BF16, true, true, true><<<grid, 512, 0, stream>>>(margs, M, K);
                                } else {
                                    exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel<8, OUT_BF16, true, true, true><<<grid, 512, 0, stream>>>(margs, M, K);
                                }
                                return;
                            }
                        }
                        if (has_mixed_bits) {
                            exl3_prefill_gemm_hip_mr_wht_iu8_multi_mixed_bm256_kernel<OUT_BF16, IL, E2><<<grid, 512, 0, stream>>>(margs, M, K);
                        } else if (base_bits == 4) {
                            exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel<4, OUT_BF16, IL, E2><<<grid, 512, 0, stream>>>(margs, M, K);
                        } else if (base_bits == 5) {
                            exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel<5, OUT_BF16, IL, E2><<<grid, 512, 0, stream>>>(margs, M, K);
                        } else {
                            exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel<8, OUT_BF16, IL, E2><<<grid, 512, 0, stream>>>(margs, M, K);
                        }
                    };
                    const bool il = exl3_mr_wht_i8_interleave_enabled();
                    const bool e2 = exl3_mr_wht_i8_epi2_enabled();
                    if (il && e2)      launch_bk64_m.template operator()<true, true>();
                    else if (il)       launch_bk64_m.template operator()<true, false>();
                    else if (e2)       launch_bk64_m.template operator()<false, true>();
                    else               launch_bk64_m.template operator()<false, false>();
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return true;
            }
        }
    }
#endif
    if constexpr (!OUT_BF16) {
#if !(defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__))
        if (wave_supported) {
            if (!has_mixed_bits) {
                exl3_dispatch_bits(base_bits, [&]<int B>() {
                    exl3_prefill_gemm_hip_wave_bm256_multi_kernel<B><<<grid, 512, 0, stream>>>(args, M, K);
                });
            } else {
                exl3_prefill_gemm_hip_wave_bm256_multi_mixed_kernel<<<grid, 512, 0, stream>>>(args, M, K);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return true;
        }
#endif
    } else if (wave_supported || has_mixed_bits) {
        return false;
    }
    const bool bf_en = exl3_bias_free_enabled();
    if constexpr (!OUT_BF16) {
        if (has_mixed_bits) {
            // PF-5 Patch B: Mixed-BPW shared-memory double-buffered dispatch (e.g. DSA_3out 5b/8b/8b).
            // BM=128 @ M=512 -> 36x4 = 144 CTAs = 3.00 exact waves on 48 WGPs (100.0% wave eff).
            // BM=256 @ M=1024/2048 -> 144/288 CTAs = 3.00/6.00 exact waves on 48 WGPs (100.0% wave eff).
            const bool use_bm128 = (M < 1024) && (((ctas128 % hip_wgp_count) == 0) || (ctas256 < hip_wgp_count));
            if (use_bm128) {
                dim3 grid128(cum_blk128, m_blks128);
                if (all_5_or_8) {
                    if (bf_en) exl3_prefill_gemm_hip_db_multi_mixed_kernel<128, true, true><<<grid128, 256, 0, stream>>>(args, M, K);
                    else       exl3_prefill_gemm_hip_db_multi_mixed_kernel<128, true, false><<<grid128, 256, 0, stream>>>(args, M, K);
                } else {
                    if (bf_en) exl3_prefill_gemm_hip_db_multi_mixed_kernel<128, false, true><<<grid128, 256, 0, stream>>>(args, M, K);
                    else       exl3_prefill_gemm_hip_db_multi_mixed_kernel<128, false, false><<<grid128, 256, 0, stream>>>(args, M, K);
                }
            } else {
                if (all_5_or_8) {
                    if (bf_en) exl3_prefill_gemm_hip_db_multi_mixed_kernel<256, true, true><<<grid, 512, 0, stream>>>(args, M, K);
                    else       exl3_prefill_gemm_hip_db_multi_mixed_kernel<256, true, false><<<grid, 512, 0, stream>>>(args, M, K);
                } else {
                    if (bf_en) exl3_prefill_gemm_hip_db_multi_mixed_kernel<256, false, true><<<grid, 512, 0, stream>>>(args, M, K);
                    else       exl3_prefill_gemm_hip_db_multi_mixed_kernel<256, false, false><<<grid, 512, 0, stream>>>(args, M, K);
                }
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return true;
        }
        exl3_dispatch_bits(base_bits, [&]<int B>() {
            if (bf_en) exl3_prefill_gemm_hip_db_bm256_multi_kernel<B, true, false><<<grid, 512, 0, stream>>>(args, M, K);
            else       exl3_prefill_gemm_hip_db_bm256_multi_kernel<B, false, false><<<grid, 512, 0, stream>>>(args, M, K);
        });
    } else {
        auto launch_bf16 = [&]<int B>() {
            if (bf_en) exl3_prefill_gemm_hip_db_bm256_multi_kernel<B, true, true><<<grid, 512, 0, stream>>>(args, M, K);
            else       exl3_prefill_gemm_hip_db_bm256_multi_kernel<B, false, true><<<grid, 512, 0, stream>>>(args, M, K);
        };
        switch (base_bits) {
            case 4: launch_bf16.template operator()<4>(); break;
            case 5: launch_bf16.template operator()<5>(); break;
            case 6: launch_bf16.template operator()<6>(); break;
            case 8: launch_bf16.template operator()<8>(); break;
            default: return false;
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)x_rot_ptrs; (void)weights; (void)y_f32_ptrs; (void)y_f16_ptrs;
    (void)y_row_strides; (void)count; (void)M; (void)stream;
    return false;
#endif
}

bool launch_exl3_prefill_multi_4out(
    const half* const* x_rot_ptrs,
    const Exl3Linear* const* weights,
    float* const* y_f32_ptrs,
    half* const* y_f16_ptrs,
    const int* y_row_strides,
    int count,
    int M,
    cudaStream_t stream
) {
    return launch_exl3_prefill_multi_4out_impl<false>(
        x_rot_ptrs, weights, y_f32_ptrs, y_f16_ptrs, y_row_strides, count, M, stream);
}

// Additive BF16 Y overload for uniform-bit (4/5/6/8b) BM=256 multi-output super-GEMM (e.g. gdp_4out).
// Writes packed RNE BF16 (uint16_t bit pattern, 8 B/lane coalesced uint2 stores) to y_bf16_ptrs[p]
// using y_row_strides[p] (0 => out_n[p]), matching launch_gdp_wy_fused_conv_gates_c16_bf16's [M][C]
// 16 B-aligned layout. y_f32_ptrs[p] remains independently optional (e.g. keep z_gate in FP32 while
// packing K/V/Q into BF16 qkv_bf16). Each projection must have y_bf16_ptrs[p] or y_f32_ptrs[p] non-null.
// Returns false if unsupported (M < 256, mixed BPW, wave-owned, unsupported bit-width, or bad alignment).
bool launch_exl3_prefill_multi_4out_bf16(
    const half* const* x_rot_ptrs,
    const Exl3Linear* const* weights,
    float* const* y_f32_ptrs,
    uint16_t* const* y_bf16_ptrs,
    const int* y_row_strides,
    int count,
    int M,
    cudaStream_t stream
) {
    return launch_exl3_prefill_multi_4out_impl<true>(
        x_rot_ptrs, weights, y_f32_ptrs,
        reinterpret_cast<half* const*>(y_bf16_ptrs),
        y_row_strides, count, M, stream);
}

// W37-1 (Fusion B): Pre-quantized INT8 multi-output prefill super-GEMM (count in 2..4, uniform K).
// Skips exl3_mr_wht_quant_i8_multi_kernel & exl3_mr_wht_multi_ws so fused WHT-128 -> INT8
// producers (e.g. W37-3's wht128_in_multi_f32_shared_x_i8_kernel) feed BM=256 IU8 WMMA directly.
template <bool OUT_BF16, bool CLAMP_F16 = false>
static bool launch_exl3_prefill_multi_4out_prequant_i8_impl(
    const int8_t* const* x_q_ptrs,
    const float* const* s_x_ptrs,
    const int32_t* const* row_sum_ptrs,
    const Exl3Linear* const* weights,
    float* const* y_f32_ptrs,
    half* const* y_f16_ptrs,
    const int* y_row_strides,
    int count,
    int M,
    cudaStream_t stream
) {
    const bool reverse_m_req = t_exl3_prefill_multi_reverse_m_req;
    t_exl3_prefill_multi_reverse_m_req = false;
    (void)reverse_m_req;
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA && !defined(NEFON_HIP_WMMA_GFX12)
    static const int hip_multi_bm256 = []() {
        const char* s = hf::env::get("NEFON_EXL3_HIP_MULTI_BM256");
        return s ? std::atoi(s) : 1;
    }();
    static const bool allow_mixed_bpw = []() {
        const char* s = hf::env::get("NEFON_EXL3_HIP_MULTI_MIXED");
        return !(s && s[0] && (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F'));
    }();
    static const int hip_wgp_count = []() {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
            return prop.multiProcessorCount;
        }
        return 48;
    }();
    if (!exl3_mr_wht_i8_enabled() || exl3_prefill_dev_is_gfx12() ||
        exl3_prefill_hip_db_mode() <= 0 || hip_multi_bm256 <= 0 ||
        M < 256 || count < 2 || count > 4 ||
        x_q_ptrs == nullptr || s_x_ptrs == nullptr || row_sum_ptrs == nullptr ||
        weights == nullptr || (y_f32_ptrs == nullptr && y_f16_ptrs == nullptr) ||
        weights[0] == nullptr) {
        return false;
    }
    const int base_bits = weights[0]->bits;
    const int K = weights[0]->in_features;
    if (K <= 0 || K > 65536 || (K & 127) != 0) return false;

    Exl3MrWhtMultiArgs margs{};
    margs.count = count;
    margs.reverse_m = (reverse_m_req && exl3_multi_reverse_m_enabled()) ? 1 : 0;
    int cum_blk128 = 0;
    bool has_mixed_bits = false;
    for (int i = 0; i < count; ++i) {
        const Exl3Linear* w = weights[i];
        if (w == nullptr || x_q_ptrs[i] == nullptr || s_x_ptrs[i] == nullptr || row_sum_ptrs[i] == nullptr ||
            w->trellis == nullptr || w->svh == nullptr ||
            w->in_features != K ||
            w->out_features <= 0 || (w->out_features & 127) != 0 ||
            (w->bits != 4 && w->bits != 5 && w->bits != 8) ||
            (reinterpret_cast<uintptr_t>(x_q_ptrs[i]) & 15u) != 0u) {
            return false;
        }
        if (w->bits != base_bits) {
            if (!allow_mixed_bpw || OUT_BF16) return false;
            has_mixed_bits = true;
        }
        const int ys = y_row_strides ? y_row_strides[i] : 0;
        if (ys < 0 || (ys != 0 && (ys < w->out_features || (ys & 3) != 0))) return false;
        float* const yf = y_f32_ptrs ? y_f32_ptrs[i] : nullptr;
        half*  const yh = y_f16_ptrs ? y_f16_ptrs[i] : nullptr;
        if constexpr (OUT_BF16) {
            if (yf == nullptr && yh == nullptr) return false;
            if (yh != nullptr && (reinterpret_cast<uintptr_t>(yh) & 7u) != 0u) return false;
            if (yf != nullptr && (reinterpret_cast<uintptr_t>(yf) & 15u) != 0u) return false;
        } else {
            if (yf != nullptr && (reinterpret_cast<uintptr_t>(yf) & 15u) != 0u) return false;
            if (yh != nullptr && (reinterpret_cast<uintptr_t>(yh) & 7u) != 0u) return false;
        }
        margs.x_q[i]          = x_q_ptrs[i];
        margs.s_x[i]          = s_x_ptrs[i];
        margs.row_sum[i]      = row_sum_ptrs[i];
        margs.trellis[i]      = w->trellis;
        margs.svh[i]          = w->svh;
        margs.y_f32[i]        = yf;
        margs.y_f16[i]        = yh;
        margs.out_n[i]        = w->out_features;
        margs.y_row_stride[i] = ys;
        margs.bits[i]         = w->bits;
        margs.blk128_off[i]   = cum_blk128;
        cum_blk128 += (w->out_features >> 7);
    }
    margs.blk128_off[count] = cum_blk128;

    const int m_blks256 = (M + 255) / 256;
    const int ctas256 = cum_blk128 * m_blks256;
    const bool enough_ctas = (hip_multi_bm256 >= 2)
        ? (ctas256 >= hip_wgp_count)
        : (ctas256 * 2 >= hip_wgp_count * 3);
    if (!enough_ctas) return false;

    static_assert(!CLAMP_F16 || !OUT_BF16, "CLAMP_F16 applies only to FP16 output (!OUT_BF16)");
    dim3 grid(cum_blk128, m_blks256);
    if (exl3_mr_wht_i8_bk32_enabled()) {
        if (has_mixed_bits) {
            exl3_prefill_gemm_hip_mr_wht_iu8_multi_mixed_bm256_bk32_kernel<OUT_BF16, CLAMP_F16><<<grid, 512, 0, stream>>>(margs, M, K);
        } else if (base_bits == 4) {
            exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_bk32_kernel<4, OUT_BF16, CLAMP_F16><<<grid, 512, 0, stream>>>(margs, M, K);
        } else if (base_bits == 5) {
            exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_bk32_kernel<5, OUT_BF16, CLAMP_F16><<<grid, 512, 0, stream>>>(margs, M, K);
        } else {
            exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_bk32_kernel<8, OUT_BF16, CLAMP_F16><<<grid, 512, 0, stream>>>(margs, M, K);
        }
    } else {
        auto launch_bk64_pq = [&]<bool IL, bool E2>() {
            if constexpr (IL && E2) {
                if (exl3_prefill_w89_nonmoe_opt_enabled()) {
                    if (has_mixed_bits) {
                        exl3_prefill_gemm_hip_mr_wht_iu8_multi_mixed_bm256_kernel<OUT_BF16, true, true, true, CLAMP_F16><<<grid, 512, 0, stream>>>(margs, M, K);
                    } else if (base_bits == 4) {
                        exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel<4, OUT_BF16, true, true, true, CLAMP_F16><<<grid, 512, 0, stream>>>(margs, M, K);
                    } else if (base_bits == 5) {
                        exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel<5, OUT_BF16, true, true, true, CLAMP_F16><<<grid, 512, 0, stream>>>(margs, M, K);
                    } else {
                        exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel<8, OUT_BF16, true, true, true, CLAMP_F16><<<grid, 512, 0, stream>>>(margs, M, K);
                    }
                    return;
                }
            }
            if (has_mixed_bits) {
                exl3_prefill_gemm_hip_mr_wht_iu8_multi_mixed_bm256_kernel<OUT_BF16, IL, E2, false, CLAMP_F16><<<grid, 512, 0, stream>>>(margs, M, K);
            } else if (base_bits == 4) {
                exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel<4, OUT_BF16, IL, E2, false, CLAMP_F16><<<grid, 512, 0, stream>>>(margs, M, K);
            } else if (base_bits == 5) {
                exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel<5, OUT_BF16, IL, E2, false, CLAMP_F16><<<grid, 512, 0, stream>>>(margs, M, K);
            } else {
                exl3_prefill_gemm_hip_mr_wht_iu8_multi_bm256_kernel<8, OUT_BF16, IL, E2, false, CLAMP_F16><<<grid, 512, 0, stream>>>(margs, M, K);
            }
        };
        const bool il = exl3_mr_wht_i8_interleave_enabled();
        const bool e2 = exl3_mr_wht_i8_epi2_enabled();
        if (il && e2)      launch_bk64_pq.template operator()<true, true>();
        else if (il)       launch_bk64_pq.template operator()<true, false>();
        else if (e2)       launch_bk64_pq.template operator()<false, true>();
        else               launch_bk64_pq.template operator()<false, false>();
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)x_q_ptrs; (void)s_x_ptrs; (void)row_sum_ptrs; (void)weights;
    (void)y_f32_ptrs; (void)y_f16_ptrs; (void)y_row_strides; (void)count; (void)M; (void)stream;
    return false;
#endif
}

bool launch_exl3_prefill_multi_4out_prequant_i8(
    const int8_t* const* x_q_ptrs,
    const float* const* s_x_ptrs,
    const int32_t* const* row_sum_ptrs,
    const Exl3Linear* const* weights,
    float* const* y_f32_ptrs,
    half* const* y_f16_ptrs,
    const int* y_row_strides,
    int count,
    int M,
    cudaStream_t stream
) {
    return launch_exl3_prefill_multi_4out_prequant_i8_impl<false>(
        x_q_ptrs, s_x_ptrs, row_sum_ptrs, weights,
        y_f32_ptrs, y_f16_ptrs, y_row_strides, count, M, stream);
}

bool launch_exl3_prefill_multi_4out_f16_clamped_prequant_i8(
    const int8_t* const* x_q_ptrs,
    const float* const* s_x_ptrs,
    const int32_t* const* row_sum_ptrs,
    const Exl3Linear* const* weights,
    float* const* y_f32_ptrs,
    half* const* y_f16_ptrs,
    const int* y_row_strides,
    int count,
    int M,
    cudaStream_t stream
) {
    return launch_exl3_prefill_multi_4out_prequant_i8_impl<false, true>(
        x_q_ptrs, s_x_ptrs, row_sum_ptrs, weights,
        y_f32_ptrs, y_f16_ptrs, y_row_strides, count, M, stream);
}

bool launch_exl3_prefill_multi_4out_bf16_prequant_i8(
    const int8_t* const* x_q_ptrs,
    const float* const* s_x_ptrs,
    const int32_t* const* row_sum_ptrs,
    const Exl3Linear* const* weights,
    float* const* y_f32_ptrs,
    uint16_t* const* y_bf16_ptrs,
    const int* y_row_strides,
    int count,
    int M,
    cudaStream_t stream
) {
    return launch_exl3_prefill_multi_4out_prequant_i8_impl<true>(
        x_q_ptrs, s_x_ptrs, row_sum_ptrs, weights,
        y_f32_ptrs, reinterpret_cast<half* const*>(y_bf16_ptrs), y_row_strides, count, M, stream);
}

// ============================================================================
// 2. Batched Grouped MoE Prefill (M > 8):
//    Zero host-device syncs! Reads each active 4-bpw expert ONCE for up to 16
//    grouped tokens per CTA, fuses gate+up+SiLU+mul+down_suh+WHT128 in 1 kernel,
//    and dispatches 6-bpw Shared Expert through the 142-TFLOPS Regime B GEMM!
// ============================================================================
struct MoEPrefillTask {
    int16_t expert_id;
    int16_t count;  // 1..16
    int32_t offset; // start index into sorted_tok / sorted_w / x_rot arrays
};

// Fast Tensor-Core Router + Shared-Gate GEMM for M > 8:
//   router_logits[M, 256] = x[M, 2048] @ router_gate[256, 2048]^T
//   shared_scale[M]       = sigmoid(x[M, 2048] @ shared_expert_gate[1, 2048]^T)
// Grid: (256/32 = 8 + 1 shared CTA, (M+15)/16) or tiled FP16 GEMM (BM=32, BN=32, BK=64)
__global__ __launch_bounds__(256)
void moe_prefill_router_gemm_kernel(
    const half* __restrict__ x,                  // [M, 2048]
    const half* __restrict__ router_gate,        // [256, 2048]
    const half* __restrict__ shared_expert_gate, // [1, 2048]
    float* __restrict__ router_logits,           // [M, 256]
    float* __restrict__ shared_scale,            // [M]
    int M
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE; // 2048
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (blockIdx.x == 8) {
        // Shared expert gate scalar dot for tokens in this blockIdx.y tile (up to 32 tokens)
        const int m = blockIdx.y * 32 + warp;
        for (int tm = m; tm < min(M, (blockIdx.y + 1) * 32); tm += 8) {
            float acc = 0.0f;
            for (int c = lane * 8; c < K; c += 256) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(tm) * K + c));
                uint4 wv = __ldg(reinterpret_cast<const uint4*>(shared_expert_gate + c));
                float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
                float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
                float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
                float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
                float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
                float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
                acc = fmaf(x0.x, w0.x, acc); acc = fmaf(x0.y, w0.y, acc);
                acc = fmaf(x1.x, w1.x, acc); acc = fmaf(x1.y, w1.y, acc);
                acc = fmaf(x2.x, w2.x, acc); acc = fmaf(x2.y, w2.y, acc);
                acc = fmaf(x3.x, w3.x, acc); acc = fmaf(x3.y, w3.y, acc);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) shared_scale[tm] = 1.0f / (1.0f + expf(-acc));
        }
        return;
    }

    // Tensor-Core FP32-accum GEMM: BM=32, BN=32, BK=64 (8 warps = 2 along M x 4 along N -> 16x8/warp!)
    const int bn = blockIdx.x * 32;
    const int bm = blockIdx.y * 32;
    const int wm = warp >> 2;   // 0..1
    const int wn = warp & 3;    // 0..3
    const int g = lane >> 2;    // 0..7
    const int t = lane & 3;     // 0..3

    __shared__ half sA[32][72];
    __shared__ half sB[32][72];

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    // Native 16x16x16 WMMA: 8 warps = 2x2 output tiles (16x16 each) x 2 K-split halves (0 shuffles!)
    const int tile = warp >> 1; // 0..3
    const int wk   = warp & 1;  // 0..1 (K half)
    const int wm_w = tile >> 1; // 0..1
    const int wn_w = tile & 1;  // 0..1
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kb = 0; kb < K; kb += 64) {
        const int r = tid >> 3;       // 0..31
        const int c = (tid & 7) << 3; // 0..56
        uint4 va = (bm + r < M)
            ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(bm + r) * K + kb + c))
            : make_uint4(0u, 0u, 0u, 0u);
        uint4 vb = __ldg(reinterpret_cast<const uint4*>(router_gate + static_cast<size_t>(bn + r) * K + kb + c));
        *reinterpret_cast<uint4*>(&sA[r][c]) = va;
        *reinterpret_cast<uint4*>(&sB[r][c]) = vb;
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_base = (wk * 2 + ks) * 16;
            const wmma_hv_t fa = ld_wmma_hv(&sA[wm_w * 16 + l16][k_base], hi);
            const wmma_hv_t fb = ld_wmma_hv(&sB[wn_w * 16 + l16][k_base], hi);
            wacc = wmma_f16_f32_16x16x16(fa, fb, wacc);
        }
        __syncthreads();
    }

    __shared__ float sC[4][16][16];
    if (wk == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sC[tile][wmma_acc_row(i, hi)][l16] = wacc[i];
        }
    }
    __syncthreads();
    if (wk == 0) {
        const int col = bn + wn_w * 16 + l16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r_loc = wmma_acc_row(i, hi);
            const int row = bm + wm_w * 16 + r_loc;
            if (row < M) {
                router_logits[static_cast<size_t>(row) * 256 + col] = wacc[i] + sC[tile][r_loc][l16];
            }
        }
    }
#else
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int kb = 0; kb < K; kb += 64) {
        // 32x64 = 256 uint4 -> 1 uint4/thread for A and 1 uint4/thread for B!
        const int r = tid >> 3;       // 0..31
        const int c = (tid & 7) << 3; // 0..56
        uint4 va = (bm + r < M)
            ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(bm + r) * K + kb + c))
            : make_uint4(0u, 0u, 0u, 0u);
        uint4 vb = __ldg(reinterpret_cast<const uint4*>(router_gate + static_cast<size_t>(bn + r) * K + kb + c));
        *reinterpret_cast<uint4*>(&sA[r][c]) = va;
        *reinterpret_cast<uint4*>(&sB[r][c]) = vb;
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + t * 2;
            const int k1 = k0 + 8;
            const int ar0 = wm * 16 + g;
            const int ar1 = ar0 + 8;
            const int br  = wn * 8 + g;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[ar0][k0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[ar1][k0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[ar0][k1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[ar1][k1]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[br][k0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[br][k1]);
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    const int r0 = bm + wm * 16 + g;
    const int r1 = r0 + 8;
    const int c0 = bn + wn * 8 + t * 2;
    if (r0 < M) {
        router_logits[static_cast<size_t>(r0) * 256 + c0]     = d0;
        router_logits[static_cast<size_t>(r0) * 256 + c0 + 1] = d1;
    }
    if (r1 < M) {
        router_logits[static_cast<size_t>(r1) * 256 + c0]     = d2;
        router_logits[static_cast<size_t>(r1) * 256 + c0 + 1] = d3;
    }
#endif
}

// Per-token parallel warp-reduced Top-8-before-expf softmax + expert histogram (20x faster than serial!)
__global__ __launch_bounds__(256)
void moe_prefill_topk_hist_kernel(
    const float* __restrict__ router_logits, // [M, 256]
    int32_t* __restrict__ topk_ids,          // [M, 8]
    float* __restrict__ topk_weights,        // [M, 8]
    int32_t* __restrict__ expert_counts,     // [256]
    float* __restrict__ /*out_f32*/,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255 (1 thread per expert!)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float my_v = router_logits[static_cast<size_t>(m) * 256 + tid];
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_ids[8];
    __shared__ float s_vals[8];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = my_v;
        int   bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wv[0]; int gi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi)) { gv = s_wv[w]; gi = s_wi[w]; }
            }
            s_ids[k] = gi;
            s_vals[k] = gv;
        }
        __syncthreads();
        if (tid == s_ids[k]) my_v = -1e30f;
    }

    if (tid == 0) {
        const float max_v = s_vals[0];
        float sum_e = 0.0f;
        float w[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = expf(s_vals[k] - max_v);
            sum_e += w[k];
        }
        const float inv_s = 1.0f / sum_e;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            topk_ids[m * 8 + k] = s_ids[k];
            topk_weights[m * 8 + k] = w[k] * inv_s;
            atomicAdd(&expert_counts[s_ids[k]], 1);
        }
    }
}

// Single-CTA exclusive scan + task list builder (splits each active expert into <=tile_m tiles!)
__global__ __launch_bounds__(256)
void moe_prefill_build_tasks_kernel(
    const int32_t* __restrict__ expert_counts, // [256]
    int32_t* __restrict__ expert_offsets,      // [257]
    int32_t* __restrict__ expert_cursors,      // [256] zeroed here
    MoEPrefillTask* __restrict__ tasks,        // [max_tasks]
    int32_t* __restrict__ num_tasks_out,
    int tile_m = 32
) {
    const int tid = threadIdx.x; // 0..255
    expert_cursors[tid] = 0;
    if (tid == 0) {
        int off = 0;
        int ntasks = 0;
        for (int e = 0; e < 256; ++e) {
            int cnt = expert_counts[e];
            expert_offsets[e] = off;
            int rem = cnt;
            int cur = off;
            while (rem > 0) {
                int take = (rem > tile_m) ? tile_m : rem;
                tasks[ntasks++] = MoEPrefillTask{
                    static_cast<int16_t>(e),
                    static_cast<int16_t>(take),
                    cur
                };
                cur += take;
                rem -= take;
            }
            off += cnt;
        }
        expert_offsets[256] = off;
        *num_tasks_out = ntasks;
    }
}

__global__ __launch_bounds__(256)
void moe_prefill_scatter_pairs_kernel(
    const int32_t* __restrict__ topk_ids,     // [M * 8]
    const float* __restrict__ topk_weights,   // [M * 8]
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ sorted_tok,         // [M * 8]
    int32_t* __restrict__ sorted_pair_idx,    // [M * 8] original m*8 + k_slot for deterministic reduce!
    float* __restrict__ sorted_w,             // [M * 8]
    int total_pairs
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_pairs) return;
    const int e = topk_ids[i];
    const int pos = expert_offsets[e] + atomicAdd(&expert_cursors[e], 1);
    sorted_tok[pos]      = i >> 3; // m = i / 8
    sorted_pair_idx[pos] = i;      // m * 8 + k_slot
    sorted_w[pos]        = topk_weights[i];
}

// Fused Gather x[sorted_tok] and apply BOTH gate_suh[e] + up_suh[e] WHT-128 in ONE pass (2x less x DRAM reads!)
// Grid: (max_tasks)
__global__ __launch_bounds__(256)
void moe_prefill_gather_rotate_fused_kernel(
    const half* __restrict__ x,                // [M, 2048]
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const int32_t* __restrict__ sorted_tok,
    const half* __restrict__ gate_suh,         // [256, 2048]
    const half* __restrict__ up_suh,           // [256, 2048]
    half* __restrict__ x_gate_rot,             // [M * 8, 2048]
    half* __restrict__ x_up_rot                // [M * 8, 2048]
) {
    const int t_idx = blockIdx.x;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const half* gsuh_e = gate_suh + static_cast<size_t>(tk.expert_id) * ModelConfig::HIDDEN_SIZE;
    const half* usuh_e = up_suh   + static_cast<size_t>(tk.expert_id) * ModelConfig::HIDDEN_SIZE;

    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31

    #pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
        const int kb = warp + bi * 8; // 0..15
        const int col = (kb << 7) + (lane << 2);
        const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gsuh_e + col));
        const uint2 usv = __ldg(reinterpret_cast<const uint2*>(usuh_e + col));
        const half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
        const half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);

        for (int ti = 0; ti < tk.count; ++ti) {
            const int pair_pos = tk.offset + ti;
            const int m = sorted_tok[pair_pos];
            const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + col));
            const half2 x0 = *reinterpret_cast<const half2*>(&xv.x);
            const half2 x1 = *reinterpret_cast<const half2*>(&xv.y);
            {
                half2 p0 = __hmul2(x0, gs0), p1 = __hmul2(x1, gs1);
                float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
                wht128_warp_f32(v0, v1, v2, v3, lane);
                uint2 ov;
                half2 o0 = __floats2half2_rn(v0, v1), o1 = __floats2half2_rn(v2, v3);
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                *reinterpret_cast<uint2*>(x_gate_rot + static_cast<size_t>(pair_pos) * ModelConfig::HIDDEN_SIZE + col) = ov;
            }
            {
                half2 p0 = __hmul2(x0, us0), p1 = __hmul2(x1, us1);
                float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
                wht128_warp_f32(v0, v1, v2, v3, lane);
                uint2 ov;
                half2 o0 = __floats2half2_rn(v0, v1), o1 = __floats2half2_rn(v2, v3);
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                *reinterpret_cast<uint2*>(x_up_rot + static_cast<size_t>(pair_pos) * ModelConfig::HIDDEN_SIZE + col) = ov;
            }
        }
    }
}

// Grouped 4-bpw Gate + Up + WHT128 + svh + SiLU*Up + down_suh + WHT128 in ONE SINGLE KERNEL!
// Templated TILE_M (32 or 64): TILE_M=64 cuts 4-bpw trellis DRAM + dequant by ~2x on 2048-token prefill!
// Grid: (max_tasks, 4) where blockIdx.y = 0..3 selects the 128-col block of N=512!
template <int TILE_M, int BITS = 4>
__global__ __launch_bounds__(256)
void moe_prefill_grouped_gate_up_swiglu_t_kernel(
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const half* __restrict__ x_gate_rot,       // [M*8, 2048]
    const half* __restrict__ x_up_rot,         // [M*8, 2048]
    const uint16_t* __restrict__ gate_trellis, // [256, 128, 32, 16*BITS]
    const uint16_t* __restrict__ up_trellis,   // [256, 128, 32, 16*BITS]
    const half* __restrict__ gate_svh,         // [256, 512]
    const half* __restrict__ up_svh,           // [256, 512]
    const half* __restrict__ down_suh,         // [256, 512]
    half* __restrict__ h_down_rot,             // [M*8, 512] pre-rotated for down_proj!
    size_t gate_trellis_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    size_t up_trellis_stride   = MoEWeights::EXPERT_TRELLIS_U16_STRIDE
) {
    static_assert(TILE_M == 32 || TILE_M == 64, "TILE_M must be 32 or 64");
    constexpr int MAX_C = TILE_M / 8;      // 4 or 8
    constexpr int LD_PASSES = TILE_M / 32; // 1 or 2
    const int t_idx = blockIdx.y;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const int e = tk.expert_id;
    const int cnt = tk.count;      // 1..TILE_M
    const int off = tk.offset;
    const int nb128 = blockIdx.x;  // 0..3

    const int tid = threadIdx.x;       // 0..255
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_g = lane & 3;     // 0..3
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;

    const int n_tile = nb128 * 8 + warp; // 0..31
    constexpr int N_TILES = ModelConfig::MOE_INTERMEDIATE >> 4; // 32
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8; // 72 halfs = 144 B
    constexpr int NUM_STEPS = ModelConfig::HIDDEN_SIZE / BK; // 32
    constexpr int TILE_U32 = exl3_tile_u32(BITS);
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);

    union SharedMem {
        struct {
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
            half xg[1][TILE_M][STRIDE_K]; // single-buffered on HIP (cp_async is sync) -> fits ping-pong s_w inside 32 KiB!
            half xu[1][TILE_M][STRIDE_K];
            uint32_t s_w[8][2][16][12];   // 12 KiB ping-pong per-warp LDS transpose (wg -> [0], wu -> [1])
#else
            half xg[2][TILE_M][STRIDE_K]; // 9.2 KiB (32) or 18.4 KiB (64)
            half xu[2][TILE_M][STRIDE_K]; // 9.2 KiB (32) or 18.4 KiB (64) -> 36.8 KiB total for 64!
#endif
        } st;
        struct {
            float g[32][128]; // 16 KiB
            float u[32][128]; // 16 KiB -> 32 KiB total (reused in 1 or 2 epilogue passes!)
        } ep;
    };
    __shared__ SharedMem smem;

    const uint32_t* g_tr = reinterpret_cast<const uint32_t*>(
        gate_trellis + static_cast<size_t>(e) * gate_trellis_stride) + n_tile * TILE_U32;
    const uint32_t* u_tr = reinterpret_cast<const uint32_t*>(
        up_trellis + static_cast<size_t>(e) * up_trellis_stride) + n_tile * TILE_U32;
    constexpr size_t KT_STRIDE_U32 = static_cast<size_t>(N_TILES) * TILE_U32;

    const half* xg_base = x_gate_rot + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE;
    const half* xu_base = x_up_rot   + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE;
    const int n_chunks8 = (cnt + 7) >> 3; // 1..MAX_C

    const int ld_r = tid >> 3;        // 0..31
    const int ld_c = (tid & 7) << 3;  // 0, 8, ..., 56

    auto issue_stage = [&](int stage, int kb) {
        #pragma unroll
        for (int lp = 0; lp < LD_PASSES; ++lp) {
            const int rr = lp * 32 + ld_r;
            const bool v = (rr < cnt);
            const half* gptr = v ? (xg_base + static_cast<size_t>(rr) * ModelConfig::HIDDEN_SIZE + kb + ld_c) : xg_base;
            const half* uptr = v ? (xu_base + static_cast<size_t>(rr) * ModelConfig::HIDDEN_SIZE + kb + ld_c) : xu_base;
            cp_async_cg_16_z(&smem.st.xg[stage][rr][ld_c], gptr, v);
            cp_async_cg_16_z(&smem.st.xu[stage][rr][ld_c], uptr, v);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    cp_async_wait<0>();
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    constexpr int W_CHUNKS = TILE_M / 16; // 2 (32) or 4 (64)
    const int n_chunks16 = (cnt + 15) >> 4;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_fv8_t wgd[W_CHUNKS];
    wmma_fv8_t wud[W_CHUNKS];
    #pragma unroll
    for (int c = 0; c < W_CHUNKS; ++c) {
        wgd[c] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wud[c] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    for (int step = 0; step < NUM_STEPS; ++step) {
        if (step > 0) {
            issue_stage(0, step * BK);
            cp_async_wait<0>();
            __syncthreads();
        }

        if constexpr (BITS == 4) {
            (void)m5; (void)m6;
            uint32_t gw_buf[4] = {
                __ldg(g_tr + 0 * KT_STRIDE_U32 + lane),
                __ldg(g_tr + 1 * KT_STRIDE_U32 + lane),
                __ldg(g_tr + 2 * KT_STRIDE_U32 + lane),
                __ldg(g_tr + 3 * KT_STRIDE_U32 + lane)
            };
            uint32_t uw_buf[4] = {
                __ldg(u_tr + 0 * KT_STRIDE_U32 + lane),
                __ldg(u_tr + 1 * KT_STRIDE_U32 + lane),
                __ldg(u_tr + 2 * KT_STRIDE_U32 + lane),
                __ldg(u_tr + 3 * KT_STRIDE_U32 + lane)
            };
            g_tr += 4 * KT_STRIDE_U32;
            u_tr += 4 * KT_STRIDE_U32;

            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;

                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(gw_buf[ks], lane, a0, a1, a2, a3);
                const wmma_hv_t wg = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][0]);
                #pragma unroll
                for (int c = 0; c < W_CHUNKS; ++c) {
                    if (c < n_chunks16) {
                        wgd[c] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[0][c * 16 + l16][k_base], hi), wg, wgd[c]);
                    }
                }

                dq8_mul1_4bit_reg_mma_a(uw_buf[ks], lane, a0, a1, a2, a3);
                const wmma_hv_t wu = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][1]);
                #pragma unroll
                for (int c = 0; c < W_CHUNKS; ++c) {
                    if (c < n_chunks16) {
                        wud[c] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[0][c * 16 + l16][k_base], hi), wu, wud[c]);
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;

                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<BITS>(g_tr, lane, m5, m6, a0, a1, a2, a3);
                g_tr += KT_STRIDE_U32;
                const wmma_hv_t wg = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][0]);
                #pragma unroll
                for (int c = 0; c < W_CHUNKS; ++c) {
                    if (c < n_chunks16) {
                        wgd[c] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[0][c * 16 + l16][k_base], hi), wg, wgd[c]);
                    }
                }

                dq8_mul1_bits_mma_a<BITS>(u_tr, lane, m5, m6, a0, a1, a2, a3);
                u_tr += KT_STRIDE_U32;
                const wmma_hv_t wu = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][1]);
                #pragma unroll
                for (int c = 0; c < W_CHUNKS; ++c) {
                    if (c < n_chunks16) {
                        wud[c] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[0][c * 16 + l16][k_base], hi), wu, wud[c]);
                    }
                }
            }
        }

        if (step + 1 < NUM_STEPS) {
            __syncthreads();
        }
    }
    __syncthreads();

    const int col4 = lane << 2;
    const int g_col = nb128 * 128 + col4;
    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gate_svh + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(up_svh   + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(down_suh + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    const half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    const half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    #pragma unroll
    for (int ep_p = 0; ep_p < LD_PASSES; ++ep_p) {
        const int r_base = ep_p * 32;
        if (r_base >= cnt) break;
        const int r_cnt = min(32, cnt - r_base);
        const int n_col = warp * 16 + l16;
        #pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int c = ep_p * 2 + lc;
            if (c < n_chunks16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r_loc = lc * 16 + wmma_acc_row(i, hi);
                    if (r_loc < r_cnt) {
                        smem.ep.g[r_loc][n_col] = wgd[c][i];
                        smem.ep.u[r_loc][n_col] = wud[c][i];
                    }
                }
            }
        }
        __syncthreads();

        for (int r = warp; r < r_cnt; r += 8) {
            float4 fg = *reinterpret_cast<const float4*>(&smem.ep.g[r][col4]);
            float4 fu = *reinterpret_cast<const float4*>(&smem.ep.u[r][col4]);
            wht128_warp_f32(fg.x, fg.y, fg.z, fg.w, lane);
            wht128_warp_f32(fu.x, fu.y, fu.z, fu.w, lane);

            auto swiglu_f16 = [](float gv, float gsv_f, float uv, float usv_f) -> half {
                float g = gv * gsv_f;
                float u = uv * usv_f;
                return __float2half((g / (1.0f + __expf(-g))) * u);
            };
            half h0 = swiglu_f16(fg.x, __low2float(gs0),  fu.x, __low2float(us0));
            half h1 = swiglu_f16(fg.y, __high2float(gs0), fu.y, __high2float(us0));
            half h2 = swiglu_f16(fg.z, __low2float(gs1),  fu.z, __low2float(us1));
            half h3 = swiglu_f16(fg.w, __high2float(gs1), fu.w, __high2float(us1));

            float d0 = __half2float(__hmul(h0, __low2half(ds0)));
            float d1 = __half2float(__hmul(h1, __high2half(ds0)));
            float d2 = __half2float(__hmul(h2, __low2half(ds1)));
            float d3 = __half2float(__hmul(h3, __high2half(ds1)));
            wht128_warp_f32(d0, d1, d2, d3, lane);

            uint2 ov;
            half2 o0 = __floats2half2_rn(d0, d1);
            half2 o1 = __floats2half2_rn(d2, d3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(h_down_rot + static_cast<size_t>(off + r_base + r) * ModelConfig::MOE_INTERMEDIATE + g_col) = ov;
        }
        if (ep_p + 1 < LD_PASSES) __syncthreads();
    }
#else
    float gd[MAX_C][4], ud[MAX_C][4];
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        gd[c][0] = 0.0f; gd[c][1] = 0.0f; gd[c][2] = 0.0f; gd[c][3] = 0.0f;
        ud[c][0] = 0.0f; ud[c][1] = 0.0f; ud[c][2] = 0.0f; ud[c][3] = 0.0f;
    }

    for (int step = 0; step < NUM_STEPS; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < NUM_STEPS) {
            issue_stage(nxt, (step + 1) * BK);
        }

        uint32_t gh01[MAX_C], gh23[MAX_C], uh01[MAX_C], uh23[MAX_C];
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            gh01[c] = 0u; gh23[c] = 0u; uh01[c] = 0u; uh23[c] = 0u;
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + k_off0;
            const int k1 = ks * 16 + k_off1;

            uint32_t a0, a1, a2, a3;
            dq8_mul1_bits_mma_a<BITS>(g_tr, lane, m5, m6, a0, a1, a2, a3);
            g_tr += KT_STRIDE_U32;
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.st.xg[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.st.xg[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(gh01[c], gh23[c], a0, a1, a2, a3, b0, b1);
                }
            }

            dq8_mul1_bits_mma_a<BITS>(u_tr, lane, m5, m6, a0, a1, a2, a3);
            u_tr += KT_STRIDE_U32;
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.st.xu[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.st.xu[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(uh01[c], uh23[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < n_chunks8) {
                float2 gf01 = __half22float2(*reinterpret_cast<const half2*>(&gh01[c]));
                float2 gf23 = __half22float2(*reinterpret_cast<const half2*>(&gh23[c]));
                gd[c][0] += gf01.x; gd[c][1] += gf01.y; gd[c][2] += gf23.x; gd[c][3] += gf23.y;
                float2 uf01 = __half22float2(*reinterpret_cast<const half2*>(&uh01[c]));
                float2 uf23 = __half22float2(*reinterpret_cast<const half2*>(&uh23[c]));
                ud[c][0] += uf01.x; ud[c][1] += uf01.y; ud[c][2] += uf23.x; ud[c][3] += uf23.y;
            }
        }

        if (step + 1 < NUM_STEPS) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
    __syncthreads();

    const int n_lo = warp * 16 + group_id;
    const int n_hi = n_lo + 8;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    const int col4 = lane << 2;
    const int g_col = nb128 * 128 + col4;
    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gate_svh + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(up_svh   + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(down_suh + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    const half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    const half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    #pragma unroll
    for (int ep_p = 0; ep_p < LD_PASSES; ++ep_p) {
        const int r_base = ep_p * 32;
        if (r_base >= cnt) break;
        const int r_cnt = min(32, cnt - r_base);
        #pragma unroll
        for (int lc = 0; lc < 4; ++lc) {
            const int c = ep_p * 4 + lc;
            if (c < n_chunks8) {
                if (lc * 8 + m0 < r_cnt) {
                    smem.ep.g[lc * 8 + m0][n_lo] = gd[c][0]; smem.ep.g[lc * 8 + m0][n_hi] = gd[c][2];
                    smem.ep.u[lc * 8 + m0][n_lo] = ud[c][0]; smem.ep.u[lc * 8 + m0][n_hi] = ud[c][2];
                }
                if (lc * 8 + m1 < r_cnt) {
                    smem.ep.g[lc * 8 + m1][n_lo] = gd[c][1]; smem.ep.g[lc * 8 + m1][n_hi] = gd[c][3];
                    smem.ep.u[lc * 8 + m1][n_lo] = ud[c][1]; smem.ep.u[lc * 8 + m1][n_hi] = ud[c][3];
                }
            }
        }
        __syncthreads();

        for (int r = warp; r < r_cnt; r += 8) {
            float4 fg = *reinterpret_cast<const float4*>(&smem.ep.g[r][col4]);
            float4 fu = *reinterpret_cast<const float4*>(&smem.ep.u[r][col4]);
            wht128_warp_f32(fg.x, fg.y, fg.z, fg.w, lane);
            wht128_warp_f32(fu.x, fu.y, fu.z, fu.w, lane);

            auto swiglu_f16 = [](float gv, float gsv_f, float uv, float usv_f) -> half {
                float g = gv * gsv_f;
                float u = uv * usv_f;
                return __float2half((g / (1.0f + __expf(-g))) * u);
            };
            half h0 = swiglu_f16(fg.x, __low2float(gs0),  fu.x, __low2float(us0));
            half h1 = swiglu_f16(fg.y, __high2float(gs0), fu.y, __high2float(us0));
            half h2 = swiglu_f16(fg.z, __low2float(gs1),  fu.z, __low2float(us1));
            half h3 = swiglu_f16(fg.w, __high2float(gs1), fu.w, __high2float(us1));

            float d0 = __half2float(__hmul(h0, __low2half(ds0)));
            float d1 = __half2float(__hmul(h1, __high2half(ds0)));
            float d2 = __half2float(__hmul(h2, __low2half(ds1)));
            float d3 = __half2float(__hmul(h3, __high2half(ds1)));
            wht128_warp_f32(d0, d1, d2, d3, lane);

            uint2 ov;
            half2 o0 = __floats2half2_rn(d0, d1);
            half2 o1 = __floats2half2_rn(d2, d3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(h_down_rot + static_cast<size_t>(off + r_base + r) * ModelConfig::MOE_INTERMEDIATE + g_col) = ov;
        }
        if (ep_p + 1 < LD_PASSES) __syncthreads();
    }
#endif
}

template <int TILE_M, int BITS = 4>
__global__ __launch_bounds__(256)
void moe_prefill_grouped_down_store_t_kernel(
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const int32_t* __restrict__ sorted_pair_idx,
    const float* __restrict__ sorted_w,
    const half* __restrict__ h_down_rot,       // [M*8, 512]
    const uint16_t* __restrict__ down_trellis, // [256, 32, 128, 16*BITS]
    const half* __restrict__ down_svh,         // [256, 2048]
    half* __restrict__ pair_out_f16,           // [M, 8, 2048] FP16
    size_t down_trellis_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE
) {
    static_assert(TILE_M == 32 || TILE_M == 64, "TILE_M must be 32 or 64");
    constexpr int MAX_C = TILE_M / 8;
    constexpr int LD_PASSES = TILE_M / 32;
    const int t_idx = blockIdx.y;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const int e = tk.expert_id;
    const int cnt = tk.count;
    const int off = tk.offset;
    const int nb128 = blockIdx.x; // 0..15

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;

    const int n_tile = nb128 * 8 + warp; // 0..127
    constexpr int N_TILES = ModelConfig::HIDDEN_SIZE >> 4; // 128
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8; // 72 halfs = 144 B
    constexpr int NUM_STEPS = ModelConfig::MOE_INTERMEDIATE / BK; // 8
    constexpr int TILE_U32 = exl3_tile_u32(BITS);
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);

    union SharedMem {
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        struct {
            half h[1][TILE_M][STRIDE_K]; // single-buffered on HIP -> 21.5 KiB max (3 CTAs/WGP on 64 KiB LDS)
            uint32_t s_w[8][2][16][12];
        } st;
#else
        half h[2][TILE_M][STRIDE_K]; // 9.2 KiB (32) or 18.4 KiB (64)
#endif
        float d[32][128];            // 16 KiB (reused in 1 or 2 epilogue passes!)
    };
    __shared__ SharedMem smem;

    const uint32_t* d_tr = reinterpret_cast<const uint32_t*>(
        down_trellis + static_cast<size_t>(e) * down_trellis_stride) + n_tile * TILE_U32;
    constexpr size_t KT_STRIDE_U32 = static_cast<size_t>(N_TILES) * TILE_U32;

    const half* h_base = h_down_rot + static_cast<size_t>(off) * ModelConfig::MOE_INTERMEDIATE;
    const int n_chunks8 = (cnt + 7) >> 3;

    const int ld_r = tid >> 3;
    const int ld_c = (tid & 7) << 3;

    auto issue_stage = [&](int stage, int kb) {
        #pragma unroll
        for (int lp = 0; lp < LD_PASSES; ++lp) {
            const int rr = lp * 32 + ld_r;
            const bool v = (rr < cnt);
            const half* hptr = v ? (h_base + static_cast<size_t>(rr) * ModelConfig::MOE_INTERMEDIATE + kb + ld_c) : h_base;
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
            cp_async_cg_16_z(&smem.st.h[stage][rr][ld_c], hptr, v);
#else
            cp_async_cg_16_z(&smem.h[stage][rr][ld_c], hptr, v);
#endif
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    cp_async_wait<0>();
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    constexpr int W_CHUNKS = TILE_M / 16; // 2 (32) or 4 (64)
    const int n_chunks16 = (cnt + 15) >> 4;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_fv8_t wd[W_CHUNKS];
    #pragma unroll
    for (int c = 0; c < W_CHUNKS; ++c) {
        wd[c] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    for (int step = 0; step < NUM_STEPS; ++step) {
        if (step > 0) {
            issue_stage(0, step * BK);
            cp_async_wait<0>();
            __syncthreads();
        }

        if constexpr (BITS == 4) {
            (void)m5; (void)m6;
            uint32_t dw_buf[4] = {
                __ldg(d_tr + 0 * KT_STRIDE_U32 + lane),
                __ldg(d_tr + 1 * KT_STRIDE_U32 + lane),
                __ldg(d_tr + 2 * KT_STRIDE_U32 + lane),
                __ldg(d_tr + 3 * KT_STRIDE_U32 + lane)
            };
            d_tr += 4 * KT_STRIDE_U32;

            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(dw_buf[ks], lane, a0, a1, a2, a3);
                const wmma_hv_t wmat = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][ks & 1]);

                #pragma unroll
                for (int c = 0; c < W_CHUNKS; ++c) {
                    if (c < n_chunks16) {
                        wd[c] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.h[0][c * 16 + l16][k_base], hi), wmat, wd[c]);
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<BITS>(d_tr, lane, m5, m6, a0, a1, a2, a3);
                d_tr += KT_STRIDE_U32;
                const wmma_hv_t wmat = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][ks & 1]);

                #pragma unroll
                for (int c = 0; c < W_CHUNKS; ++c) {
                    if (c < n_chunks16) {
                        wd[c] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.h[0][c * 16 + l16][k_base], hi), wmat, wd[c]);
                    }
                }
            }
        }

        if (step + 1 < NUM_STEPS) {
            __syncthreads();
        }
    }
    __syncthreads();

    const int col4 = lane << 2;
    const int g_col = nb128 * 128 + col4;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(down_svh + static_cast<size_t>(e) * ModelConfig::HIDDEN_SIZE + g_col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0 = __low2float(s0), sv1 = __high2float(s0);
    const float sv2 = __low2float(s1), sv3 = __high2float(s1);

    #pragma unroll
    for (int ep_p = 0; ep_p < LD_PASSES; ++ep_p) {
        const int r_base = ep_p * 32;
        if (r_base >= cnt) break;
        const int r_cnt = min(32, cnt - r_base);
        const int n_col = warp * 16 + l16;
        #pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int c = ep_p * 2 + lc;
            if (c < n_chunks16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r_loc = lc * 16 + wmma_acc_row(i, hi);
                    if (r_loc < r_cnt) smem.d[r_loc][n_col] = wd[c][i];
                }
            }
        }
        __syncthreads();

        for (int r = warp; r < r_cnt; r += 8) {
            float4 f = *reinterpret_cast<const float4*>(&smem.d[r][col4]);
            wht128_warp_f32(f.x, f.y, f.z, f.w, lane);
            const float w = sorted_w[off + r_base + r];
            const int pair_idx = sorted_pair_idx[off + r_base + r];
            uint2 ov;
            half2 o0 = __floats2half2_rn(f.x * sv0 * w, f.y * sv1 * w);
            half2 o1 = __floats2half2_rn(f.z * sv2 * w, f.w * sv3 * w);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(pair_out_f16 + static_cast<size_t>(pair_idx) * ModelConfig::HIDDEN_SIZE + g_col) = ov;
        }
        if (ep_p + 1 < LD_PASSES) __syncthreads();
    }
#else
    float d[MAX_C][4];
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        d[c][0] = 0.0f; d[c][1] = 0.0f; d[c][2] = 0.0f; d[c][3] = 0.0f;
    }

    for (int step = 0; step < NUM_STEPS; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < NUM_STEPS) {
            issue_stage(nxt, (step + 1) * BK);
        }

        uint32_t dh01[MAX_C], dh23[MAX_C];
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) { dh01[c] = 0u; dh23[c] = 0u; }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + k_off0;
            const int k1 = ks * 16 + k_off1;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_bits_mma_a<BITS>(d_tr, lane, m5, m6, a0, a1, a2, a3);
            d_tr += KT_STRIDE_U32;

            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.h[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.h[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(dh01[c], dh23[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < n_chunks8) {
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&dh01[c]));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&dh23[c]));
                d[c][0] += f01.x; d[c][1] += f01.y; d[c][2] += f23.x; d[c][3] += f23.y;
            }
        }

        if (step + 1 < NUM_STEPS) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
    __syncthreads();

    const int n_lo = warp * 16 + group_id;
    const int n_hi = n_lo + 8;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    const int col4 = lane << 2;
    const int g_col = nb128 * 128 + col4;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(down_svh + static_cast<size_t>(e) * ModelConfig::HIDDEN_SIZE + g_col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0 = __low2float(s0), sv1 = __high2float(s0);
    const float sv2 = __low2float(s1), sv3 = __high2float(s1);

    #pragma unroll
    for (int ep_p = 0; ep_p < LD_PASSES; ++ep_p) {
        const int r_base = ep_p * 32;
        if (r_base >= cnt) break;
        const int r_cnt = min(32, cnt - r_base);
        #pragma unroll
        for (int lc = 0; lc < 4; ++lc) {
            const int c = ep_p * 4 + lc;
            if (c < n_chunks8) {
                if (lc * 8 + m0 < r_cnt) { smem.d[lc * 8 + m0][n_lo] = d[c][0]; smem.d[lc * 8 + m0][n_hi] = d[c][2]; }
                if (lc * 8 + m1 < r_cnt) { smem.d[lc * 8 + m1][n_lo] = d[c][1]; smem.d[lc * 8 + m1][n_hi] = d[c][3]; }
            }
        }
        __syncthreads();

        for (int r = warp; r < r_cnt; r += 8) {
            float4 f = *reinterpret_cast<const float4*>(&smem.d[r][col4]);
            wht128_warp_f32(f.x, f.y, f.z, f.w, lane);
            const float w = sorted_w[off + r_base + r];
            const int pair_idx = sorted_pair_idx[off + r_base + r];
            uint2 ov;
            half2 o0 = __floats2half2_rn(f.x * sv0 * w, f.y * sv1 * w);
            half2 o1 = __floats2half2_rn(f.z * sv2 * w, f.w * sv3 * w);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(pair_out_f16 + static_cast<size_t>(pair_idx) * ModelConfig::HIDDEN_SIZE + g_col) = ov;
        }
        if (ep_p + 1 < LD_PASSES) __syncthreads();
    }
#endif
}

// Gather x[sorted_tok] and apply gate_suh[e] + up_suh[e] WHT-128 for all <=16 tokens in a task!
// Grid: (max_tasks, 2) where blockIdx.y==0 -> gate_rot, blockIdx.y==1 -> up_rot
__global__ __launch_bounds__(256)
void moe_prefill_gather_rotate_kernel(
    const half* __restrict__ x,                // [M, 2048]
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const int32_t* __restrict__ sorted_tok,
    const half* __restrict__ gate_suh,         // [256, 2048]
    const half* __restrict__ up_suh,           // [256, 2048]
    half* __restrict__ x_gate_rot,             // [M * 8, 2048]
    half* __restrict__ x_up_rot                // [M * 8, 2048]
) {
    const int t_idx = blockIdx.x;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const bool is_up = (blockIdx.y == 1);
    const half* suh_e = (is_up ? up_suh : gate_suh) + static_cast<size_t>(tk.expert_id) * ModelConfig::HIDDEN_SIZE;
    half* dst_base    = is_up ? x_up_rot : x_gate_rot;

    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31

    // 16 WHT-128 blocks cover K=2048 -> 2 blocks per warp, cached in registers across all tk.count tokens!
    #pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
        const int kb = warp + bi * 8; // 0..15
        const int col = (kb << 7) + (lane << 2);
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh_e + col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);

        for (int ti = 0; ti < tk.count; ++ti) {
            const int pair_pos = tk.offset + ti;
            const int m = sorted_tok[pair_pos];
            const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + col));
            half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), s0);
            half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), s1);
            float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
            wht128_warp_f32(v0, v1, v2, v3, lane);
            uint2 ov;
            half2 o0 = __floats2half2_rn(v0, v1);
            half2 o1 = __floats2half2_rn(v2, v3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(dst_base + static_cast<size_t>(pair_pos) * ModelConfig::HIDDEN_SIZE + col) = ov;
        }
    }
}

// Grouped 4-bpw Gate + Up + WHT128 + svh + SiLU*Up + down_suh + WHT128 in ONE SINGLE KERNEL!
// Upgraded with 2-stage cp.async Smem staging (18.4 KiB overlaid on 32 KiB epilogue -> ZERO extra Smem,
// 64x less activation cache-line traffic!) + GA102 FULL-RATE 142-TFLOPS FP16-accum MMA!
// Grid: (max_tasks, 4) where blockIdx.y = 0..3 selects the 128-col block of N=512!
template <int BITS = 4>
__global__ __launch_bounds__(256)
void moe_prefill_grouped_gate_up_swiglu_kernel(
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const half* __restrict__ x_gate_rot,       // [M*8, 2048]
    const half* __restrict__ x_up_rot,         // [M*8, 2048]
    const uint16_t* __restrict__ gate_trellis, // [256, 128, 32, 16*BITS]
    const uint16_t* __restrict__ up_trellis,   // [256, 128, 32, 16*BITS]
    const half* __restrict__ gate_svh,         // [256, 512]
    const half* __restrict__ up_svh,           // [256, 512]
    const half* __restrict__ down_suh,         // [256, 512]
    half* __restrict__ h_down_rot,             // [M*8, 512] pre-rotated for down_proj!
    size_t gate_trellis_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    size_t up_trellis_stride   = MoEWeights::EXPERT_TRELLIS_U16_STRIDE
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const int e = tk.expert_id;
    const int cnt = tk.count;      // 1..32
    const int off = tk.offset;
    const int nb128 = blockIdx.x;  // 0..3

    const int tid = threadIdx.x;       // 0..255
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_g = lane & 3;     // 0..3
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;

    const int n_tile = nb128 * 8 + warp; // 0..31
    constexpr int N_TILES = ModelConfig::MOE_INTERMEDIATE >> 4; // 32
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8; // 72 halfs = 144 B (16B-aligned + ZERO Smem bank conflicts!)
    constexpr int NUM_STEPS = ModelConfig::HIDDEN_SIZE / BK; // 32
    constexpr int TILE_U32 = exl3_tile_u32(BITS);
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);

    union SharedMem {
        struct {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
            half xg[1][32][STRIDE_K];    // 4,608 B
            half xu[1][32][STRIDE_K];    // 4,608 B
            uint32_t s_w[8][2][16][12];  // 12,288 B -> 21.5 KiB (fits inside 32 KiB epilogue union!)
#else
            half xg[2][32][STRIDE_K]; // 9,216 B
            half xu[2][32][STRIDE_K]; // 9,216 B -> 18.4 KiB total!
#endif
        } st;
        struct {
            float g[32][128]; // 16 KiB
            float u[32][128]; // 16 KiB -> 32 KiB total (3 CTAs/SM!)
        } ep;
    };
    __shared__ SharedMem smem;

    const uint32_t* g_tr = reinterpret_cast<const uint32_t*>(
        gate_trellis + static_cast<size_t>(e) * gate_trellis_stride) + n_tile * TILE_U32;
    const uint32_t* u_tr = reinterpret_cast<const uint32_t*>(
        up_trellis + static_cast<size_t>(e) * up_trellis_stride) + n_tile * TILE_U32;
    constexpr size_t KT_STRIDE_U32 = static_cast<size_t>(N_TILES) * TILE_U32;

    const half* xg_base = x_gate_rot + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE;
    const half* xu_base = x_up_rot   + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE;
    const int n_chunks8 = (cnt + 7) >> 3; // 1..4

    // 32 x 64 / 8 = 256 uint4 -> EXACTLY 1 cp.async per thread for xg and 1 for xu!
    const int ld_r = tid >> 3;        // 0..31
    const int ld_c = (tid & 7) << 3;  // 0, 8, ..., 56
    const bool ld_valid = (ld_r < cnt);
    const half* xg_ld = ld_valid ? (xg_base + static_cast<size_t>(ld_r) * ModelConfig::HIDDEN_SIZE + ld_c) : xg_base;
    const half* xu_ld = ld_valid ? (xu_base + static_cast<size_t>(ld_r) * ModelConfig::HIDDEN_SIZE + ld_c) : xu_base;

    // Prologue: async-load step 0 into stage 0
    cp_async_cg_16_z(&smem.st.xg[0][ld_r][ld_c], xg_ld, ld_valid);
    cp_async_cg_16_z(&smem.st.xu[0][ld_r][ld_c], xu_ld, ld_valid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_fv8_t wgd[2], wud[2];
    wgd[0] = wmma_fv8_t{0,0,0,0,0,0,0,0}; wgd[1] = wmma_fv8_t{0,0,0,0,0,0,0,0};
    wud[0] = wmma_fv8_t{0,0,0,0,0,0,0,0}; wud[1] = wmma_fv8_t{0,0,0,0,0,0,0,0};
#else
    float gd[4][4] = {{0}}, ud[4][4] = {{0}};
#endif

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    for (int step = 0; step < NUM_STEPS; ++step) {
        if (step > 0) {
            const int kb_cur = step * BK;
            cp_async_cg_16_z(&smem.st.xg[0][ld_r][ld_c], xg_ld + (ld_valid ? kb_cur : 0), ld_valid);
            cp_async_cg_16_z(&smem.st.xu[0][ld_r][ld_c], xu_ld + (ld_valid ? kb_cur : 0), ld_valid);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
        }
        if constexpr (BITS == 4) {
            (void)m5; (void)m6;
            uint32_t gw_buf[4] = {
                __ldg(g_tr + 0 * KT_STRIDE_U32 + lane),
                __ldg(g_tr + 1 * KT_STRIDE_U32 + lane),
                __ldg(g_tr + 2 * KT_STRIDE_U32 + lane),
                __ldg(g_tr + 3 * KT_STRIDE_U32 + lane)
            };
            uint32_t uw_buf[4] = {
                __ldg(u_tr + 0 * KT_STRIDE_U32 + lane),
                __ldg(u_tr + 1 * KT_STRIDE_U32 + lane),
                __ldg(u_tr + 2 * KT_STRIDE_U32 + lane),
                __ldg(u_tr + 3 * KT_STRIDE_U32 + lane)
            };
            g_tr += 4 * KT_STRIDE_U32;
            u_tr += 4 * KT_STRIDE_U32;
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;

                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(gw_buf[ks], lane, a0, a1, a2, a3);
                const wmma_hv_t wg = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][0]);
                wgd[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[0][l16][k_base], hi), wg, wgd[0]);
                if (cnt > 16) {
                    wgd[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[0][16 + l16][k_base], hi), wg, wgd[1]);
                }

                dq8_mul1_4bit_reg_mma_a(uw_buf[ks], lane, a0, a1, a2, a3);
                const wmma_hv_t wu = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][1]);
                wud[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[0][l16][k_base], hi), wu, wud[0]);
                if (cnt > 16) {
                    wud[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[0][16 + l16][k_base], hi), wu, wud[1]);
                }
            }
        } else {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;

                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<BITS>(g_tr, lane, m5, m6, a0, a1, a2, a3);
                g_tr += KT_STRIDE_U32;
                const wmma_hv_t wg = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][0]);
                wgd[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[0][l16][k_base], hi), wg, wgd[0]);
                if (cnt > 16) {
                    wgd[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[0][16 + l16][k_base], hi), wg, wgd[1]);
                }

                dq8_mul1_bits_mma_a<BITS>(u_tr, lane, m5, m6, a0, a1, a2, a3);
                u_tr += KT_STRIDE_U32;
                const wmma_hv_t wu = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][1]);
                wud[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[0][l16][k_base], hi), wu, wud[0]);
                if (cnt > 16) {
                    wud[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[0][16 + l16][k_base], hi), wu, wud[1]);
                }
            }
        }
        if (step + 1 < NUM_STEPS) {
            __syncthreads();
        }
    }
#else
    for (int step = 0; step < NUM_STEPS; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < NUM_STEPS) {
            const int kb_nxt = (step + 1) * BK;
            cp_async_cg_16_z(&smem.st.xg[nxt][ld_r][ld_c], xg_ld + (ld_valid ? kb_nxt : 0), ld_valid);
            cp_async_cg_16_z(&smem.st.xu[nxt][ld_r][ld_c], xu_ld + (ld_valid ? kb_nxt : 0), ld_valid);
            cp_async_commit();
        }
        // Full-rate GA102 142-TFLOPS FP16-accum MMA over BK=64 (4 ks steps), then FP32 promote!
        uint32_t gh01[4] = {0u, 0u, 0u, 0u}, gh23[4] = {0u, 0u, 0u, 0u};
        uint32_t uh01[4] = {0u, 0u, 0u, 0u}, uh23[4] = {0u, 0u, 0u, 0u};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + k_off0;
            const int k1 = ks * 16 + k_off1;

            uint32_t a0, a1, a2, a3;
            dq8_mul1_bits_mma_a<BITS>(g_tr, lane, m5, m6, a0, a1, a2, a3);
            g_tr += KT_STRIDE_U32;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.st.xg[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.st.xg[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(gh01[c], gh23[c], a0, a1, a2, a3, b0, b1);
                }
            }

            dq8_mul1_bits_mma_a<BITS>(u_tr, lane, m5, m6, a0, a1, a2, a3);
            u_tr += KT_STRIDE_U32;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.st.xu[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.st.xu[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(uh01[c], uh23[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < n_chunks8) {
                float2 gf01 = __half22float2(*reinterpret_cast<const half2*>(&gh01[c]));
                float2 gf23 = __half22float2(*reinterpret_cast<const half2*>(&gh23[c]));
                gd[c][0] += gf01.x; gd[c][1] += gf01.y; gd[c][2] += gf23.x; gd[c][3] += gf23.y;
                float2 uf01 = __half22float2(*reinterpret_cast<const half2*>(&uh01[c]));
                float2 uf23 = __half22float2(*reinterpret_cast<const half2*>(&uh23[c]));
                ud[c][0] += uf01.x; ud[c][1] += uf01.y; ud[c][2] += uf23.x; ud[c][3] += uf23.y;
            }
        }
        if (step + 1 < NUM_STEPS) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
#endif
    __syncthreads(); // ensure stage reads finished before reusing smem.ep!

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int n_col = warp * 16 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r0 = wmma_acc_row(i, hi);
        if (r0 < cnt) {
            smem.ep.g[r0][n_col] = wgd[0][i];
            smem.ep.u[r0][n_col] = wud[0][i];
        }
        if (cnt > 16) {
            const int r1 = 16 + r0;
            if (r1 < cnt) {
                smem.ep.g[r1][n_col] = wgd[1][i];
                smem.ep.u[r1][n_col] = wud[1][i];
            }
        }
    }
#else
    const int n_lo = warp * 16 + group_id;
    const int n_hi = n_lo + 8;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < n_chunks8) {
            if (c * 8 + m0 < cnt) {
                smem.ep.g[c * 8 + m0][n_lo] = gd[c][0]; smem.ep.g[c * 8 + m0][n_hi] = gd[c][2];
                smem.ep.u[c * 8 + m0][n_lo] = ud[c][0]; smem.ep.u[c * 8 + m0][n_hi] = ud[c][2];
            }
            if (c * 8 + m1 < cnt) {
                smem.ep.g[c * 8 + m1][n_lo] = gd[c][1]; smem.ep.g[c * 8 + m1][n_hi] = gd[c][3];
                smem.ep.u[c * 8 + m1][n_lo] = ud[c][1]; smem.ep.u[c * 8 + m1][n_hi] = ud[c][3];
            }
        }
    }
#endif
    __syncthreads();

    // Load svh & down_suh once per lane
    const int col4 = lane << 2;
    const int g_col = nb128 * 128 + col4;
    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gate_svh + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(up_svh   + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(down_suh + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));

    const half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    const half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    const half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    for (int r = warp; r < cnt; r += 8) {
        float4 fg = *reinterpret_cast<const float4*>(&smem.ep.g[r][col4]);
        float4 fu = *reinterpret_cast<const float4*>(&smem.ep.u[r][col4]);
        wht128_warp_f32(fg.x, fg.y, fg.z, fg.w, lane);
        wht128_warp_f32(fu.x, fu.y, fu.z, fu.w, lane);

        auto swiglu_f16 = [](float gv, float gsv_f, float uv, float usv_f) -> half {
            float g = gv * gsv_f;
            float u = uv * usv_f;
            return __float2half((g / (1.0f + __expf(-g))) * u);
        };
        half h0 = swiglu_f16(fg.x, __low2float(gs0),  fu.x, __low2float(us0));
        half h1 = swiglu_f16(fg.y, __high2float(gs0), fu.y, __high2float(us0));
        half h2 = swiglu_f16(fg.z, __low2float(gs1),  fu.z, __low2float(us1));
        half h3 = swiglu_f16(fg.w, __high2float(gs1), fu.w, __high2float(us1));

        float d0 = __half2float(__hmul(h0, __low2half(ds0)));
        float d1 = __half2float(__hmul(h1, __high2half(ds0)));
        float d2 = __half2float(__hmul(h2, __low2half(ds1)));
        float d3 = __half2float(__hmul(h3, __high2half(ds1)));
        wht128_warp_f32(d0, d1, d2, d3, lane);

        uint2 ov;
        half2 o0 = __floats2half2_rn(d0, d1);
        half2 o1 = __floats2half2_rn(d2, d3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(h_down_rot + static_cast<size_t>(off + r) * ModelConfig::MOE_INTERMEDIATE + g_col) = ov;
    }
}

// Grouped 4-bpw Down + WHT128 + down_svh -> FP16 deterministic per-(tok, slot) buffer (2x less DRAM traffic!)
// Upgraded with 2-stage cp.async Smem staging (9.2 KiB overlaid on 16 KiB epilogue!) + 142-TFLOPS FP16-accum MMA!
// Grid: (max_tasks, 16) where blockIdx.y = 0..15 selects the 128-col block of N=2048!
template <int BITS = 4>
__global__ __launch_bounds__(256)
void moe_prefill_grouped_down_store_kernel(
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const int32_t* __restrict__ sorted_pair_idx,
    const float* __restrict__ sorted_w,
    const half* __restrict__ h_down_rot,       // [M*8, 512]
    const uint16_t* __restrict__ down_trellis, // [256, 32, 128, 16*BITS]
    const half* __restrict__ down_svh,         // [256, 2048]
    half* __restrict__ pair_out_f16,           // [M, 8, 2048] FP16 (halves DRAM traffic!)
    size_t down_trellis_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const int e = tk.expert_id;
    const int cnt = tk.count;
    const int off = tk.offset;
    const int nb128 = blockIdx.x; // 0..15

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;

    const int n_tile = nb128 * 8 + warp; // 0..127
    constexpr int N_TILES = ModelConfig::HIDDEN_SIZE >> 4; // 128
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8; // 72 halfs = 144 B
    constexpr int NUM_STEPS = ModelConfig::MOE_INTERMEDIATE / BK; // 8
    constexpr int TILE_U32 = exl3_tile_u32(BITS);
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);

    union SharedMem {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        struct {
            half h[1][32][STRIDE_K];    // 4,608 B
            uint32_t s_w[8][2][16][12]; // 12,288 B -> 16.9 KiB (3 CTAs/WGP on 64 KiB LDS)
        } st;
#else
        half h[2][32][STRIDE_K]; // 9,216 B
#endif
        float d[32][128];        // 16,384 B (reused in epilogue!)
    };
    __shared__ SharedMem smem;

    const uint32_t* d_tr = reinterpret_cast<const uint32_t*>(
        down_trellis + static_cast<size_t>(e) * down_trellis_stride) + n_tile * TILE_U32;
    constexpr size_t KT_STRIDE_U32 = static_cast<size_t>(N_TILES) * TILE_U32;

    const half* h_base = h_down_rot + static_cast<size_t>(off) * ModelConfig::MOE_INTERMEDIATE;
    const int n_chunks8 = (cnt + 7) >> 3;

    const int ld_r = tid >> 3;
    const int ld_c = (tid & 7) << 3;
    const bool ld_valid = (ld_r < cnt);
    const half* h_ld = ld_valid ? (h_base + static_cast<size_t>(ld_r) * ModelConfig::MOE_INTERMEDIATE + ld_c) : h_base;

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    cp_async_cg_16_z(&smem.st.h[0][ld_r][ld_c], h_ld, ld_valid);
#else
    cp_async_cg_16_z(&smem.h[0][ld_r][ld_c], h_ld, ld_valid);
#endif
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_fv8_t wd[2];
    wd[0] = wmma_fv8_t{0,0,0,0,0,0,0,0};
    wd[1] = wmma_fv8_t{0,0,0,0,0,0,0,0};
    for (int step = 0; step < NUM_STEPS; ++step) {
        if (step > 0) {
            const int kb_cur = step * BK;
            cp_async_cg_16_z(&smem.st.h[0][ld_r][ld_c], h_ld + (ld_valid ? kb_cur : 0), ld_valid);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
        }
        if constexpr (BITS == 4) {
            (void)m5; (void)m6;
            uint32_t dw_buf[4] = {
                __ldg(d_tr + 0 * KT_STRIDE_U32 + lane),
                __ldg(d_tr + 1 * KT_STRIDE_U32 + lane),
                __ldg(d_tr + 2 * KT_STRIDE_U32 + lane),
                __ldg(d_tr + 3 * KT_STRIDE_U32 + lane)
            };
            d_tr += 4 * KT_STRIDE_U32;
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(dw_buf[ks], lane, a0, a1, a2, a3);
                const wmma_hv_t wmat = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][ks & 1]);
                wd[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.h[0][l16][k_base], hi), wmat, wd[0]);
                if (cnt > 16) {
                    wd[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.h[0][16 + l16][k_base], hi), wmat, wd[1]);
                }
            }
        } else {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<BITS>(d_tr, lane, m5, m6, a0, a1, a2, a3);
                d_tr += KT_STRIDE_U32;
                const wmma_hv_t wmat = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][ks & 1]);
                wd[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.h[0][l16][k_base], hi), wmat, wd[0]);
                if (cnt > 16) {
                    wd[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.h[0][16 + l16][k_base], hi), wmat, wd[1]);
                }
            }
        }
        if (step + 1 < NUM_STEPS) {
            __syncthreads();
        }
    }
#else
    float d[4][4] = {{0}};

    for (int step = 0; step < NUM_STEPS; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < NUM_STEPS) {
            const int kb_nxt = (step + 1) * BK;
            cp_async_cg_16_z(&smem.h[nxt][ld_r][ld_c], h_ld + (ld_valid ? kb_nxt : 0), ld_valid);
            cp_async_commit();
        }
        uint32_t dh01[4] = {0u, 0u, 0u, 0u}, dh23[4] = {0u, 0u, 0u, 0u};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + k_off0;
            const int k1 = ks * 16 + k_off1;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_bits_mma_a<BITS>(d_tr, lane, m5, m6, a0, a1, a2, a3);
            d_tr += KT_STRIDE_U32;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.h[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.h[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(dh01[c], dh23[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < n_chunks8) {
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&dh01[c]));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&dh23[c]));
                d[c][0] += f01.x; d[c][1] += f01.y; d[c][2] += f23.x; d[c][3] += f23.y;
            }
        }
        if (step + 1 < NUM_STEPS) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
#endif
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int n_col = warp * 16 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r0 = wmma_acc_row(i, hi);
        if (r0 < cnt) {
            smem.d[r0][n_col] = wd[0][i];
        }
        if (cnt > 16) {
            const int r1 = 16 + r0;
            if (r1 < cnt) {
                smem.d[r1][n_col] = wd[1][i];
            }
        }
    }
#else
    const int n_lo = warp * 16 + group_id;
    const int n_hi = n_lo + 8;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < n_chunks8) {
            if (c * 8 + m0 < cnt) { smem.d[c * 8 + m0][n_lo] = d[c][0]; smem.d[c * 8 + m0][n_hi] = d[c][2]; }
            if (c * 8 + m1 < cnt) { smem.d[c * 8 + m1][n_lo] = d[c][1]; smem.d[c * 8 + m1][n_hi] = d[c][3]; }
        }
    }
#endif
    __syncthreads();

    const int col4 = lane << 2;
    const int g_col = nb128 * 128 + col4;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(down_svh + static_cast<size_t>(e) * ModelConfig::HIDDEN_SIZE + g_col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0 = __low2float(s0), sv1 = __high2float(s0);
    const float sv2 = __low2float(s1), sv3 = __high2float(s1);

    for (int r = warp; r < cnt; r += 8) {
        float4 f = *reinterpret_cast<const float4*>(&smem.d[r][col4]);
        wht128_warp_f32(f.x, f.y, f.z, f.w, lane);
        const float w = sorted_w[off + r];
        const int pair_idx = sorted_pair_idx[off + r]; // m * 8 + k_slot
        uint2 ov;
        half2 o0 = __floats2half2_rn(f.x * sv0 * w, f.y * sv1 * w);
        half2 o1 = __floats2half2_rn(f.z * sv2 * w, f.w * sv3 * w);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(pair_out_f16 + static_cast<size_t>(pair_idx) * ModelConfig::HIDDEN_SIZE + g_col) = ov;
    }
}

__global__ __launch_bounds__(256)
void moe_prefill_shared_swiglu_kernel(
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    half* __restrict__ out_f16,
    int total
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float g = gate_f32[i];
    out_f16[i] = __float2half((g / (1.0f + __expf(-g))) * up_f32[i]);
}

// Fused Shared-Expert SwiGLU + shared_down.suh + WHT-128 -> pre-rotated FP16 for exl3_prefill_gemm_142t_kernel!
// Grid: ((M + 1) / 2), Block: 256 (8 warps = 2 tokens x 4 WHT-128 blocks of SHARED_INTERMEDIATE=512)
__global__ __launch_bounds__(256)
void moe_prefill_shared_swiglu_wht128_kernel(
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    const half* __restrict__ down_suh,
    half* __restrict__ out_rot_f16,
    int M
) {
    constexpr int K = ModelConfig::SHARED_INTERMEDIATE; // 512
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31
    const int m    = blockIdx.x * 2 + (warp >> 2);
    if (m >= M) return;
    const int col4 = ((warp & 3) << 7) + (lane << 2);
    const size_t off = static_cast<size_t>(m) * K + col4;

    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate_f32 + off));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(up_f32 + off));
    const uint2  sv = __ldg(reinterpret_cast<const uint2*>(down_suh + col4));
    const half2  s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2  s1 = *reinterpret_cast<const half2*>(&sv.y);

    float v0 = (gv.x / (1.0f + __expf(-gv.x))) * uv.x * __low2float(s0);
    float v1 = (gv.y / (1.0f + __expf(-gv.y))) * uv.y * __high2float(s0);
    float v2 = (gv.z / (1.0f + __expf(-gv.z))) * uv.z * __low2float(s1);
    float v3 = (gv.w / (1.0f + __expf(-gv.w))) * uv.w * __high2float(s1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 o0 = __floats2half2_rn(v0, v1);
    half2 o1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out_rot_f16 + off) = ov;
}

// Dual-output variant for Shared-Expert LoRA prefill: writes BOTH raw h_act FP16 (for down_A)
// and WHT-128 rotated (h_act * down_suh) FP16 (for EXL3 shared_down GEMM) in one pass!
__global__ __launch_bounds__(256)
void moe_prefill_shared_swiglu_wht128_dual_kernel(
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    const half* __restrict__ down_suh,
    half* __restrict__ out_raw_f16,
    half* __restrict__ out_rot_f16,
    int M
) {
    constexpr int K = ModelConfig::SHARED_INTERMEDIATE; // 512
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31
    const int m    = blockIdx.x * 2 + (warp >> 2);
    if (m >= M) return;
    const int col4 = ((warp & 3) << 7) + (lane << 2);
    const size_t off = static_cast<size_t>(m) * K + col4;

    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate_f32 + off));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(up_f32 + off));
    const float a0 = (gv.x / (1.0f + __expf(-gv.x))) * uv.x;
    const float a1 = (gv.y / (1.0f + __expf(-gv.y))) * uv.y;
    const float a2 = (gv.z / (1.0f + __expf(-gv.z))) * uv.z;
    const float a3 = (gv.w / (1.0f + __expf(-gv.w))) * uv.w;

    {
        uint2 av;
        const half2 ao0 = __floats2half2_rn(a0, a1);
        const half2 ao1 = __floats2half2_rn(a2, a3);
        av.x = *reinterpret_cast<const uint32_t*>(&ao0);
        av.y = *reinterpret_cast<const uint32_t*>(&ao1);
        *reinterpret_cast<uint2*>(out_raw_f16 + off) = av;
    }

    const uint2  sv = __ldg(reinterpret_cast<const uint2*>(down_suh + col4));
    const half2  s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2  s1 = *reinterpret_cast<const half2*>(&sv.y);
    float v0 = a0 * __low2float(s0);
    float v1 = a1 * __high2float(s0);
    float v2 = a2 * __low2float(s1);
    float v3 = a3 * __high2float(s1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out_rot_f16 + off) = ov;
}

// 100% Deterministic FP32 reduction over the 8 routed FP16 slots + shared expert (ZERO atomicAdd!)
__global__ __launch_bounds__(256)
void moe_prefill_reduce8_plus_shared_kernel(
    const half* __restrict__ pair_out_f16,  // [M, 8, 2048] FP16
    const float* __restrict__ shared_out,   // [M, 2048]
    const float* __restrict__ shared_scale, // [M]
    float* __restrict__ out_f32,            // [M, 2048]
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_vec = M * (D / 4);
    if (vec_idx >= total_vec) return;
    const int m  = vec_idx / (D / 4);
    const int d4 = (vec_idx - m * (D / 4)) * 4;

    const float sc = shared_scale[m];
    float4 acc = *reinterpret_cast<const float4*>(shared_out + static_cast<size_t>(m) * D + d4);
    acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;

    const half* base = pair_out_f16 + static_cast<size_t>(m) * 8 * D + d4;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint2 hv = __ldg(reinterpret_cast<const uint2*>(base + static_cast<size_t>(k) * D));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&hv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&hv.y));
        acc.x += f0.x; acc.y += f0.y; acc.z += f1.x; acc.w += f1.y;
    }
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * D + d4) = acc;
}

// Diagnostic override for prefix-only MoE acceleration experiments (0 = normal top-8, 1..7 = top-k, -1 = shared-only, -8 = C=8 coarse routed + 1x shared, -4 = C=4 coarse routed + 1x shared)
int g_hf_diag_moe_override = 0;

__global__ __launch_bounds__(256)
void moe_prefill_topk_hist_k_kernel(
    const float* __restrict__ router_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ expert_counts,
    int M, int K, float topp = 0.0f
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float my_v = router_logits[static_cast<size_t>(m) * 256 + tid];
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_ids[8];
    __shared__ float s_vals[8];

    for (int k = 0; k < K; ++k) {
        float bv = my_v;
        int   bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wv[0]; int gi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi)) { gv = s_wv[w]; gi = s_wi[w]; }
            }
            s_ids[k] = gi;
            s_vals[k] = gv;
        }
        __syncthreads();
        if (tid == s_ids[k]) my_v = -1e30f;
    }

    if (tid == 0) {
        const float max_v = s_vals[0];
        float sum_e = 0.0f;
        float w[8];
        for (int k = 0; k < K; ++k) {
            w[k] = expf(s_vals[k] - max_v);
            sum_e += w[k];
        }
        const float inv_s = 1.0f / sum_e;
        if (topp > 0.0f && K == 8) {
            float cum = 0.0f;
            int keep_n = 0;
            for (int k = 0; k < 8; ++k) {
                float pk = w[k] * inv_s;
                cum += pk;
                keep_n = k + 1;
                if (keep_n >= 3 && cum >= topp) break;
            }
            const float renorm = 1.0f / fmaxf(cum, 1e-6f);
            for (int k = 0; k < 8; ++k) {
                if (k < keep_n) {
                    topk_ids[m * 8 + k] = s_ids[k];
                    topk_weights[m * 8 + k] = (w[k] * inv_s) * renorm;
                    atomicAdd(&expert_counts[s_ids[k]], 1);
                } else {
                    topk_ids[m * 8 + k] = -1;
                    topk_weights[m * 8 + k] = 0.0f;
                }
            }
        } else {
            for (int k = 0; k < K; ++k) {
                topk_ids[m * K + k] = s_ids[k];
                topk_weights[m * K + k] = w[k] * inv_s;
                atomicAdd(&expert_counts[s_ids[k]], 1);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void moe_prefill_scatter_pairs_k_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_pair_idx,
    float* __restrict__ sorted_w,
    int total_pairs, int K
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_pairs) return;
    const int e = topk_ids[i];
    if (e < 0) return;
    const int pos = expert_offsets[e] + atomicAdd(&expert_cursors[e], 1);
    sorted_tok[pos]      = i / K;
    sorted_pair_idx[pos] = i;
    sorted_w[pos]        = topk_weights[i];
}

__global__ __launch_bounds__(256)
void moe_prefill_reducek_plus_shared_kernel(
    const half* __restrict__ pair_out_f16,  // [M_r, K, 2048] FP16 (or nullptr if K==0)
    const int32_t* __restrict__ topk_ids,   // [M_r, K] or nullptr (skip slot if < 0!)
    const float* __restrict__ shared_out,   // [M, 2048]
    const float* __restrict__ shared_scale, // [M]
    float* __restrict__ out_f32,            // [M, 2048]
    int M, int K, int coarse_c
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_vec = M * (D / 4);
    if (vec_idx >= total_vec) return;
    const int m  = vec_idx / (D / 4);
    const int d4 = (vec_idx - m * (D / 4)) * 4;

    const float sc = shared_scale[m];
    float4 acc = *reinterpret_cast<const float4*>(shared_out + static_cast<size_t>(m) * D + d4);
    acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;

    if (K > 0 && pair_out_f16 != nullptr) {
        const int mr = m / coarse_c;
        const half* base = pair_out_f16 + static_cast<size_t>(mr) * K * D + d4;
        for (int k = 0; k < K; ++k) {
            if (topk_ids != nullptr && topk_ids[mr * K + k] < 0) continue;
            const uint2 hv = __ldg(reinterpret_cast<const uint2*>(base + static_cast<size_t>(k) * D));
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&hv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&hv.y));
            acc.x += f0.x; acc.y += f0.y; acc.z += f1.x; acc.w += f1.y;
        }
    }
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * D + d4) = acc;
}

__global__ __launch_bounds__(256)
void moe_pool_x_coarse_kernel(
    const half* __restrict__ x_in, // [M, 2048]
    half* __restrict__ x_out,      // [M_c, 2048]
    int M, int M_c, int C
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int mc = blockIdx.x;
    if (mc >= M_c) return;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    const int t0 = mc * C;
    const int cnt = min(C, M - t0);
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int r = 0; r < cnt; ++r) {
        const half* p = x_in + static_cast<size_t>(t0 + r) * D + d0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += __half2float(p[i]);
    }
    const float inv = 1.0f / float(cnt);
    half* dst = x_out + static_cast<size_t>(mc) * D + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = __float2half(acc[i] * inv);
}

void launch_moe_prefill(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cublasHandle_t cublas
) {
    const bool has_shared_lora = moe.shared_lora.active();
    cublasHandle_t lora_cublas = (cublas != nullptr) ? cublas : g_exl3_prefill_cublas;

    const int mode = g_hf_diag_moe_override;
    if (mode != 0 && M >= 16) {
        const bool shared_only = (mode == -1);
        const int coarse_c = (mode <= -2) ? (-mode) : 1;
        const float topp = (mode >= 100 && mode <= 200) ? ((mode - 100) * 0.01f) : 0.0f;
        const int K_eff = shared_only ? 0 : ((mode > 0 && mode < 8) ? mode : 8);
        const int M_r = (coarse_c > 1) ? ((M + coarse_c - 1) / coarse_c) : M;
        const int total_pairs_k = M_r * K_eff;
        const int max_tasks_k   = ModelConfig::NUM_EXPERTS + (total_pairs_k + 31) / 32;

        ScratchBumpAllocator sb(scratch, (M > 1024) ? (640ULL << 20) : (340ULL << 20));
        auto* router_logits  = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::NUM_EXPERTS);
        auto* shared_scale   = sb.alloc_typed<float>(M);
        auto* sh_gate_f32    = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
        auto* sh_up_f32      = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
        auto* sh_interm_f16  = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
        auto* sh_out_f32     = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE);

        half* pair_out_f16 = nullptr;
        int32_t* topk_ids_keep = nullptr;
        // 1. Router + shared_scale on full M (needed for shared_scale!)
        dim3 grid_r(9, (M + 31) / 32);
        moe_prefill_router_gemm_kernel<<<grid_r, 256, 0, stream>>>(
            x, moe.router_gate, moe.shared_expert_gate, router_logits, shared_scale, M);

        if (!shared_only && K_eff > 0) {
            const half* x_r = x;
            float* r_logits = router_logits;
            if (coarse_c > 1) {
                auto* x_c = sb.alloc_typed<half>(static_cast<size_t>(M_r) * ModelConfig::HIDDEN_SIZE);
                auto* rl_c = sb.alloc_typed<float>(static_cast<size_t>(M_r) * ModelConfig::NUM_EXPERTS);
                auto* ss_c = sb.alloc_typed<float>(M_r);
                moe_pool_x_coarse_kernel<<<M_r, 256, 0, stream>>>(x, x_c, M, M_r, coarse_c);
                dim3 grid_rc(9, (M_r + 31) / 32);
                moe_prefill_router_gemm_kernel<<<grid_rc, 256, 0, stream>>>(
                    x_c, moe.router_gate, moe.shared_expert_gate, rl_c, ss_c, M_r);
                x_r = x_c;
                r_logits = rl_c;
            }
            auto* topk_ids       = sb.alloc_typed<int32_t>(total_pairs_k);
            topk_ids_keep = (topp > 0.0f) ? topk_ids : nullptr;
            auto* topk_weights   = sb.alloc_typed<float>(total_pairs_k);
            auto* expert_counts  = sb.alloc_typed<int32_t>(ModelConfig::NUM_EXPERTS);
            auto* expert_offsets = sb.alloc_typed<int32_t>(ModelConfig::NUM_EXPERTS + 1);
            auto* expert_cursors = sb.alloc_typed<int32_t>(ModelConfig::NUM_EXPERTS);
            auto* sorted_tok     = sb.alloc_typed<int32_t>(total_pairs_k);
            auto* sorted_pair    = sb.alloc_typed<int32_t>(total_pairs_k);
            auto* sorted_w       = sb.alloc_typed<float>(total_pairs_k);
            auto* tasks          = sb.alloc_typed<MoEPrefillTask>(max_tasks_k);
            auto* num_tasks      = sb.alloc_typed<int32_t>(1);
            auto* x_gate_rot     = sb.alloc_typed<half>(static_cast<size_t>(total_pairs_k) * ModelConfig::HIDDEN_SIZE);
            auto* x_up_rot       = sb.alloc_typed<half>(static_cast<size_t>(total_pairs_k) * ModelConfig::HIDDEN_SIZE);
            auto* h_down_rot     = sb.alloc_typed<half>(static_cast<size_t>(total_pairs_k) * ModelConfig::MOE_INTERMEDIATE);
            pair_out_f16         = sb.alloc_typed<half>(static_cast<size_t>(total_pairs_k) * ModelConfig::HIDDEN_SIZE);

            HF_CUDA_CHECK(cudaMemsetAsync(expert_counts, 0, ModelConfig::NUM_EXPERTS * sizeof(int32_t), stream));
            moe_prefill_topk_hist_k_kernel<<<M_r, 256, 0, stream>>>(
                r_logits, topk_ids, topk_weights, expert_counts, M_r, K_eff, topp);
            moe_prefill_build_tasks_kernel<<<1, 256, 0, stream>>>(
                expert_counts, expert_offsets, expert_cursors, tasks, num_tasks);
            moe_prefill_scatter_pairs_k_kernel<<<(total_pairs_k + 255) / 256, 256, 0, stream>>>(
                topk_ids, topk_weights, expert_offsets, expert_cursors, sorted_tok, sorted_pair, sorted_w, total_pairs_k, K_eff);
            moe_prefill_gather_rotate_kernel<<<dim3(max_tasks_k, 2), 256, 0, stream>>>(
                x_r, tasks, num_tasks, sorted_tok, moe.gate_suh, moe.up_suh, x_gate_rot, x_up_rot);
            exl3_dispatch_bits(moe.gate_bits, [&]<int B>() {
                moe_prefill_grouped_gate_up_swiglu_kernel<B><<<dim3(ModelConfig::MOE_INTERMEDIATE / 128, max_tasks_k), 256, 0, stream>>>(
                    tasks, num_tasks, x_gate_rot, x_up_rot,
                    moe.gate_trellis, moe.up_trellis, moe.gate_svh, moe.up_svh, moe.down_suh, h_down_rot,
                    moe.gate_trellis_stride, moe.up_trellis_stride);
            });
            exl3_dispatch_bits(moe.down_bits, [&]<int B>() {
                moe_prefill_grouped_down_store_kernel<B><<<dim3(ModelConfig::HIDDEN_SIZE / 128, max_tasks_k), 256, 0, stream>>>(
                    tasks, num_tasks, sorted_pair, sorted_w, h_down_rot, moe.down_trellis, moe.down_svh, pair_out_f16,
                    moe.down_trellis_stride);
            });
        }

        void* lin_scratch = sb.alloc(32ULL << 20);
        launch_exl3_linear(x, lin_scratch, moe.shared_gate, sh_gate_f32, nullptr, M, stream);
        launch_exl3_linear(x, lin_scratch, moe.shared_up,   sh_up_f32,   nullptr, M, stream);
        if (has_shared_lora) {
            launch_shared_lora_gate_up_add(
                x, moe.shared_lora, sh_gate_f32, sh_up_f32, lin_scratch, M, lora_cublas, stream);
        }
        const int sh_interm_n = M * ModelConfig::SHARED_INTERMEDIATE;
        moe_prefill_shared_swiglu_kernel<<<(sh_interm_n + 255) / 256, 256, 0, stream>>>(
            sh_gate_f32, sh_up_f32, sh_interm_f16, sh_interm_n);
        launch_exl3_linear(sh_interm_f16, lin_scratch, moe.shared_down, sh_out_f32, nullptr, M, stream);
        if (has_shared_lora) {
            launch_shared_lora_down_add(
                sh_interm_f16, moe.shared_lora, sh_out_f32, lin_scratch, M, lora_cublas, stream);
        }

        const int total_vec = M * (ModelConfig::HIDDEN_SIZE / 4);
        moe_prefill_reducek_plus_shared_kernel<<<(total_vec + 255) / 256, 256, 0, stream>>>(
            pair_out_f16, topk_ids_keep, sh_out_f32, shared_scale, out_f32, M, K_eff, coarse_c);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    static const int moe_tile_m = []() {
        if (const char* s = std::getenv("HF_MOE_TILE_M")) {
            return (std::atoi(s) == 64) ? 64 : 32;
        }
#if defined(__HIP_PLATFORM_AMD__)
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.integrated == 0 && prop.multiProcessorCount >= 32) {
            return 64;
        }
#endif
        return 32;
    }();
    static const bool moe_fused_gather = []() {
        if (const char* s = std::getenv("HF_MOE_FUSED_GATHER")) {
            return std::atoi(s) != 0;
        }
#if defined(__HIP_PLATFORM_AMD__)
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.integrated == 0 && prop.multiProcessorCount >= 32) {
            return true;
        }
#endif
        return false;
    }();
    static const bool moe_multi_wht = []() {
        if (const char* s = hf::env::get("NEFON_HIP_PREFILL_MULTI_WHT")) {
            return std::atoi(s) != 0;
        }
#if defined(__HIP_PLATFORM_AMD__)
        return true;
#else
        return false;
#endif
    }();

    const int total_pairs = M * ModelConfig::TOP_K; // M * 8
    const int max_tasks   = ModelConfig::NUM_EXPERTS + (total_pairs + moe_tile_m - 1) / moe_tile_m;

    ScratchBumpAllocator sb(scratch, (M > 1024) ? (640ULL << 20) : (340ULL << 20));
    auto* router_logits  = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::NUM_EXPERTS);
    auto* shared_scale   = sb.alloc_typed<float>(M);
    auto* topk_ids       = sb.alloc_typed<int32_t>(total_pairs);
    auto* topk_weights   = sb.alloc_typed<float>(total_pairs);
    auto* expert_counts  = sb.alloc_typed<int32_t>(ModelConfig::NUM_EXPERTS);
    auto* expert_offsets = sb.alloc_typed<int32_t>(ModelConfig::NUM_EXPERTS + 1);
    auto* expert_cursors = sb.alloc_typed<int32_t>(ModelConfig::NUM_EXPERTS);
    auto* sorted_tok     = sb.alloc_typed<int32_t>(total_pairs);
    auto* sorted_pair    = sb.alloc_typed<int32_t>(total_pairs);
    auto* sorted_w       = sb.alloc_typed<float>(total_pairs);
    auto* tasks          = sb.alloc_typed<MoEPrefillTask>(max_tasks);
    auto* num_tasks      = sb.alloc_typed<int32_t>(1);

    auto* x_gate_rot     = sb.alloc_typed<half>(static_cast<size_t>(total_pairs) * ModelConfig::HIDDEN_SIZE);
    auto* x_up_rot       = sb.alloc_typed<half>(static_cast<size_t>(total_pairs) * ModelConfig::HIDDEN_SIZE);
    auto* h_down_rot     = sb.alloc_typed<half>(static_cast<size_t>(total_pairs) * ModelConfig::MOE_INTERMEDIATE);
    auto* pair_out_f16   = sb.alloc_typed<half>(static_cast<size_t>(total_pairs) * ModelConfig::HIDDEN_SIZE);

    auto* sh_gate_f32    = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
    auto* sh_up_f32      = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
    auto* sh_interm_f16  = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
    half* sh_h_act_f16   = has_shared_lora
        ? sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE)
        : nullptr;
    auto* sh_out_f32     = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE);
    half* sh_xrot = moe_multi_wht
        ? sb.alloc_typed<half>(2ULL * static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE)
        : nullptr;
    void* lin_scratch    = sb.alloc(32ULL << 20);

    HF_CUDA_CHECK(cudaMemsetAsync(expert_counts, 0, ModelConfig::NUM_EXPERTS * sizeof(int32_t), stream));

    // 1. Tensor-Core Router + Shared Gate GEMM
    dim3 grid_r(9, (M + 31) / 32);
    moe_prefill_router_gemm_kernel<<<grid_r, 256, 0, stream>>>(
        x, moe.router_gate, moe.shared_expert_gate, router_logits, shared_scale, M);

    // 2. Top-8 softmax + histogram -> task list -> scatter token pairs
    moe_prefill_topk_hist_kernel<<<M, 256, 0, stream>>>(
        router_logits, topk_ids, topk_weights, expert_counts, out_f32, M);
    moe_prefill_build_tasks_kernel<<<1, 256, 0, stream>>>(
        expert_counts, expert_offsets, expert_cursors, tasks, num_tasks, moe_tile_m);
    moe_prefill_scatter_pairs_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
        topk_ids, topk_weights, expert_offsets, expert_cursors, sorted_tok, sorted_pair, sorted_w, total_pairs);

    // 3. Gather & WHT-128 rotate routed inputs -> Grouped 4-bpw Gate+Up+SiLU+DownRot -> Deterministic Down Store
    if (moe_fused_gather) {
        moe_prefill_gather_rotate_fused_kernel<<<max_tasks, 256, 0, stream>>>(
            x, tasks, num_tasks, sorted_tok, moe.gate_suh, moe.up_suh, x_gate_rot, x_up_rot);
    } else {
        moe_prefill_gather_rotate_kernel<<<dim3(max_tasks, 2), 256, 0, stream>>>(
            x, tasks, num_tasks, sorted_tok, moe.gate_suh, moe.up_suh, x_gate_rot, x_up_rot);
    }
    if (moe_tile_m == 64) {
        exl3_dispatch_bits(moe.gate_bits, [&]<int B>() {
            moe_prefill_grouped_gate_up_swiglu_t_kernel<64, B><<<dim3(ModelConfig::MOE_INTERMEDIATE / 128, max_tasks), 256, 0, stream>>>(
                tasks, num_tasks, x_gate_rot, x_up_rot,
                moe.gate_trellis, moe.up_trellis, moe.gate_svh, moe.up_svh, moe.down_suh, h_down_rot,
                moe.gate_trellis_stride, moe.up_trellis_stride);
        });
        exl3_dispatch_bits(moe.down_bits, [&]<int B>() {
            moe_prefill_grouped_down_store_t_kernel<64, B><<<dim3(ModelConfig::HIDDEN_SIZE / 128, max_tasks), 256, 0, stream>>>(
                tasks, num_tasks, sorted_pair, sorted_w, h_down_rot, moe.down_trellis, moe.down_svh, pair_out_f16,
                moe.down_trellis_stride);
        });
    } else {
        exl3_dispatch_bits(moe.gate_bits, [&]<int B>() {
            moe_prefill_grouped_gate_up_swiglu_kernel<B><<<dim3(ModelConfig::MOE_INTERMEDIATE / 128, max_tasks), 256, 0, stream>>>(
                tasks, num_tasks, x_gate_rot, x_up_rot,
                moe.gate_trellis, moe.up_trellis, moe.gate_svh, moe.up_svh, moe.down_suh, h_down_rot,
                moe.gate_trellis_stride, moe.up_trellis_stride);
        });
        exl3_dispatch_bits(moe.down_bits, [&]<int B>() {
            moe_prefill_grouped_down_store_kernel<B><<<dim3(ModelConfig::HIDDEN_SIZE / 128, max_tasks), 256, 0, stream>>>(
                tasks, num_tasks, sorted_pair, sorted_w, h_down_rot, moe.down_trellis, moe.down_svh, pair_out_f16,
                moe.down_trellis_stride);
        });
    }

    // 4. Shared Expert (6-bpw) via 142-TFLOPS Regime B GEMM (for M >= 32) or fast decode (for 9..31)
    if (moe_multi_wht) {
        launch_wht128_in_multi_f16_pair(x, moe.shared_gate.suh, moe.shared_up.suh, sh_xrot,
                                        M, ModelConfig::HIDDEN_SIZE, stream);
        launch_exl3_linear_prerotated(sh_xrot, lin_scratch, moe.shared_gate, sh_gate_f32, nullptr, M, stream);
        launch_exl3_linear_prerotated(sh_xrot + static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE,
                                      lin_scratch, moe.shared_up, sh_up_f32, nullptr, M, stream);
    } else {
        launch_exl3_linear(x, lin_scratch, moe.shared_gate, sh_gate_f32, nullptr, M, stream);
        launch_exl3_linear(x, lin_scratch, moe.shared_up,   sh_up_f32,   nullptr, M, stream);
    }
    if (has_shared_lora) {
        launch_shared_lora_gate_up_add(
            x, moe.shared_lora, sh_gate_f32, sh_up_f32, lin_scratch, M, lora_cublas, stream);
    }
    static const bool exl3_cublas_off = []() {
        const char* s = std::getenv("HF_EXL3_CUBLAS");
        const int m = s ? std::atoi(s) : 0;
        return m == 0 || m == 6;
    }();
    const bool fused_sh_down = (M >= 32) && exl3_cublas_off;
    if (fused_sh_down) {
        if (has_shared_lora) {
            moe_prefill_shared_swiglu_wht128_dual_kernel<<<(M + 1) / 2, 256, 0, stream>>>(
                sh_gate_f32, sh_up_f32, moe.shared_down.suh, sh_h_act_f16, sh_interm_f16, M);
        } else {
            moe_prefill_shared_swiglu_wht128_kernel<<<(M + 1) / 2, 256, 0, stream>>>(
                sh_gate_f32, sh_up_f32, moe.shared_down.suh, sh_interm_f16, M);
        }
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        static const int hip_wgp_sh = []() {
            int dev = 0;
            cudaDeviceProp prop{};
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                prop.multiProcessorCount > 0) {
                return prop.multiProcessorCount;
            }
            return 48;
        }();
        const bool bf_en = exl3_bias_free_enabled();
        const int sh_ctas256 = (moe.shared_down.out_features >> 7) * ((M + 255) / 256);
        if (M >= 256 && (M & 255) == 0 && (moe.shared_down.out_features & 127) == 0 &&
            sh_ctas256 >= hip_wgp_sh && (sh_ctas256 % hip_wgp_sh) == 0) {
            dim3 grid_sh(moe.shared_down.out_features >> 7, (M + 255) / 256);
            exl3_dispatch_bits(moe.shared_down.bits, [&]<int B>() {
                if (bf_en) exl3_prefill_gemm_hip_db_bm256_kernel<B, true, false, true><<<grid_sh, 512, 0, stream>>>(
                    sh_interm_f16, moe.shared_down.trellis, moe.shared_down.svh,
                    sh_out_f32, nullptr, M, moe.shared_down.in_features, moe.shared_down.out_features);
                else       exl3_prefill_gemm_hip_db_bm256_kernel<B, true, false, false><<<grid_sh, 512, 0, stream>>>(
                    sh_interm_f16, moe.shared_down.trellis, moe.shared_down.svh,
                    sh_out_f32, nullptr, M, moe.shared_down.in_features, moe.shared_down.out_features);
            });
        } else if (M >= 128) {
            dim3 grid_sh(moe.shared_down.out_features >> 7, (M + 127) / 128);
            exl3_dispatch_bits(moe.shared_down.bits, [&]<int B>() {
                if (bf_en) exl3_prefill_gemm_hip_db_kernel<B, 128, true, false, true><<<grid_sh, 256, 0, stream>>>(
                    sh_interm_f16, moe.shared_down.trellis, moe.shared_down.svh,
                    sh_out_f32, nullptr, M, moe.shared_down.in_features, moe.shared_down.out_features);
                else       exl3_prefill_gemm_hip_db_kernel<B, 128, true, false, false><<<grid_sh, 256, 0, stream>>>(
                    sh_interm_f16, moe.shared_down.trellis, moe.shared_down.svh,
                    sh_out_f32, nullptr, M, moe.shared_down.in_features, moe.shared_down.out_features);
            });
        } else {
            dim3 grid_sh(moe.shared_down.out_features >> 7, (M + 63) / 64);
            exl3_dispatch_bits(moe.shared_down.bits, [&]<int B>() {
                if (bf_en) exl3_prefill_gemm_hip_db_kernel<B, 64, true, false, true><<<grid_sh, 256, 0, stream>>>(
                    sh_interm_f16, moe.shared_down.trellis, moe.shared_down.svh,
                    sh_out_f32, nullptr, M, moe.shared_down.in_features, moe.shared_down.out_features);
                else       exl3_prefill_gemm_hip_db_kernel<B, 64, true, false, false><<<grid_sh, 256, 0, stream>>>(
                    sh_interm_f16, moe.shared_down.trellis, moe.shared_down.svh,
                    sh_out_f32, nullptr, M, moe.shared_down.in_features, moe.shared_down.out_features);
            });
        }
#else
        dim3 grid_sh(moe.shared_down.out_features >> 7, (M + 63) / 64);
        exl3_dispatch_bits(moe.shared_down.bits, [&]<int B>() {
            exl3_prefill_gemm_142t_kernel<B, 64, true><<<grid_sh, 256, 0, stream>>>(
                sh_interm_f16, moe.shared_down.trellis, moe.shared_down.svh,
                sh_out_f32, nullptr, M, moe.shared_down.in_features, moe.shared_down.out_features);
        });
#endif
        if (has_shared_lora) {
            launch_shared_lora_down_add(
                sh_h_act_f16, moe.shared_lora, sh_out_f32, lin_scratch, M, lora_cublas, stream);
        }
    } else {
        const int sh_interm_n = M * ModelConfig::SHARED_INTERMEDIATE;
        moe_prefill_shared_swiglu_kernel<<<(sh_interm_n + 255) / 256, 256, 0, stream>>>(
            sh_gate_f32, sh_up_f32, sh_interm_f16, sh_interm_n);
        launch_exl3_linear(sh_interm_f16, lin_scratch, moe.shared_down, sh_out_f32, nullptr, M, stream);
        if (has_shared_lora) {
            launch_shared_lora_down_add(
                sh_interm_f16, moe.shared_lora, sh_out_f32, lin_scratch, M, lora_cublas, stream);
        }
    }

    // 5. 100% Deterministic reduction of 8 routed slots + shared expert (ZERO atomicAdd!)
    const int total_vec = M * (ModelConfig::HIDDEN_SIZE / 4);
    moe_prefill_reduce8_plus_shared_kernel<<<(total_vec + 255) / 256, 256, 0, stream>>>(
        pair_out_f16, sh_out_f32, shared_scale, out_f32, M);

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
