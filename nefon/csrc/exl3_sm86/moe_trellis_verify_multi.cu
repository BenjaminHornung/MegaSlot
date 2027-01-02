#include "moe_trellis_verify_internal.cuh"
#include "graph_any_order.hpp"
#include "nemochonk_w142_e_exl3_mixed_and_noplan.hpp"

#include <cstddef>

namespace hf {

// ============================================================================
// 2b. Fused Multi-Output 6-bpw EXL3 Linear (M <= 8, count in 2..4 sharing x!)
//     Collapses GDN (qkv+z: 6 -> 3 launches) & QSA (q+k+v+idx: 12 -> 3 launches)!
// ============================================================================
// Pin struct-embedded Exl3MultiKernelArgs pointers to AMDGPU addrspace(1)
// (global_load_*) so they never widen to flat_load_* (lgkmcnt stalls).
template <typename T>
__device__ __forceinline__ const T* exl3_as_global(const T* p) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return (const T*)as_global_ptr(p);
#else
    return p;
#endif
}

struct Exl3MultiKernelArgs {
    const uint16_t* trellis[4];
    const half*     suh[4];
    const half*     svh[4];
    float*          y_f32[4];
    half*           y_f16[4];
    int             out_n[4];
    int             y_row_stride[4]; // 0 => out_n[p], else custom stride (e.g. direct QKV pack!)
    int             n_off[4];      // cumulative output col offset into partials
    int             cta_off[5];    // cumulative 64-col CTA offset
    int             blk128_off[5]; // cumulative 128-col WHT block offset
    int             count;
    int             K;
    int             total_N;
    // Optional fused M=1 GDN causal conv1d + SiLU on projection 0:
    const half*     gdn_conv_w;
    const half*     gdn_conv_in;
    half*           gdn_conv_out;
    float*          gdn_qkv_silu;
    half*           fuse_silu_mul_out;
};
// graph_any_order.hpp reads the buffer pointers of this struct by offset.
static_assert(offsetof(Exl3MultiKernelArgs, trellis) == 0 &&
              offsetof(Exl3MultiKernelArgs, y_f32) == any_order::kExl3MultiWritesOff &&
              offsetof(Exl3MultiKernelArgs, y_f16) == any_order::kExl3MultiWritesOff + 32 &&
              offsetof(Exl3MultiKernelArgs, count) == any_order::kExl3MultiCountOff &&
              offsetof(Exl3MultiKernelArgs, K) == any_order::kExl3MultiKOff &&
              offsetof(Exl3MultiKernelArgs, total_N) == any_order::kExl3MultiTotalNOff &&
              offsetof(Exl3MultiKernelArgs, gdn_conv_w) == any_order::kExl3MultiGdnOff &&
              offsetof(Exl3MultiKernelArgs, gdn_conv_out) == any_order::kExl3MultiGdnOff + 16 &&
              sizeof(Exl3MultiKernelArgs) == any_order::kExl3MultiGdnOff + 40);

__global__ __launch_bounds__(256)
void wht128_in_multi_f16_kernel(
    const half* __restrict__ x,
    Exl3MultiKernelArgs args,
    half* __restrict__ x_rot_all, // [count, M, K]
    int M,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int p = blockIdx.y;
    if (p >= args.count) return;
    const int K = args.K;
    const int k_blocks = K >> 7;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_g >= M * k_blocks) return;

    const int m = warp_g / k_blocks;
    const int kb = warp_g - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * K + col));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(exl3_as_global(args.suh[p]) + col));
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));

    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    half2 o0 = __floats2half2_rn(v0, v1);
    half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot_all + (static_cast<size_t>(p) * M + m) * K + col) = out_v;
}

void launch_wht128_in_multi_f16_pair(
    const half* x,
    const half* suh0,
    const half* suh1,
    half* x_rot_all,
    int M, int K, cudaStream_t stream,
    const int32_t* d_early_stop
) {
    Exl3MultiKernelArgs args{};
    args.count = 2;
    args.K = K;
    args.suh[0] = suh0;
    args.suh[1] = suh1;
    const int in_warps = M * (K >> 7);
    if (in_warps * 2 <= 96) {
        wht128_in_multi_f16_kernel<<<dim3(in_warps, 2), 32, 0, stream>>>(x, args, x_rot_all, M, d_early_stop);
    } else {
        wht128_in_multi_f16_kernel<<<dim3((in_warps + 7) / 8, 2), 256, 0, stream>>>(x, args, x_rot_all, M, d_early_stop);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <bool M_EQ_1, int BITS = 6, bool NT = false>
__global__ __launch_bounds__(128)
void exl3_multi_splitk_6bit_kernel(
    const half* __restrict__ x_rot_all, // [count, M, K]
    Exl3MultiKernelArgs args,
    float* __restrict__ partials,       // [k_grid, M, total_N]
    int M, int k_grid,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int TILE_U32 = exl3_tile_u32(BITS); // 8 u32 per bit
    const int g_cta = blockIdx.x;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && g_cta >= args.cta_off[i]) p = i;
    }
    const int local_cta = g_cta - args.cta_off[p];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tile = local_cta * 4 + warp_id;
    const int n_tiles_p = args.out_n[p] >> 4;
    if (n_tile >= n_tiles_p) return;

    const int K = args.K;
    const int total_kt = K >> 4;
    const int ks = blockIdx.y;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int k_start = ks * kt_per;
    const int k_end   = min(total_kt, k_start + kt_per);

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0 = tid_in_g * 2;
    const bool valid_b = M_EQ_1 ? (group_id == 0) : (group_id < M);
    const half* x_p = x_rot_all + static_cast<size_t>(p) * (M_EQ_1 ? 1 : M) * K;
    const half* x_tok = M_EQ_1 ? x_p : (valid_b ? (x_p + static_cast<size_t>(group_id) * K) : x_p);
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + (k_start << 4) + k_off0);

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(exl3_as_global(args.trellis[p]));
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_p) * TILE_U32;
    const uint32_t* tile_ptr = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_p + n_tile) * TILE_U32;

    Dq5LaneMeta m5(lane_id);
    Dq6LaneMeta m6(lane_id);
    (void)m5;
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    if constexpr (!M_EQ_1) {
#if defined(NEFON_HIP_WMMA_GFX11)
        __shared__ uint32_t s_w[4][(BITS == 4) ? 4 : 2][16][12];
#endif
        if (M > 1) {
            const int wcol = lane_id & 15;
            const int whi  = lane_id >> 4;
            const bool valid_w = (wcol < M);
            const half* x_wptr = valid_w ? (x_p + static_cast<size_t>(wcol) * K + (k_start << 4)) : nullptr;
            wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            Exl3HipLoops::exl3_hip_wmma_m2p_loop<BITS, NT>(
                tile_ptr, kt_stride_u32, x_wptr, valid_w, whi, k_end - k_start, lane_id, m5, m6,
#if defined(NEFON_HIP_WMMA_GFX11)
                s_w[warp_id],
#endif
                wacc);
            if (valid_w) {
                float* dst_ks = partials + (static_cast<size_t>(ks) * M + wcol) * args.total_N
                                + args.n_off[p] + n_tile * 16;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst_ks[wmma_acc_row(j, whi)] = wacc[j];
            }
            return;
        }
    }
#endif
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    // VarA: ZERO __shfl_sync + direct L1 __ldg + hoisted x_ptr0!
#if defined(__HIP_PLATFORM_AMD__)
    if constexpr (M_EQ_1) {
        Exl3HipLoops::exl3_hip_dot2_m1_loop<BITS, NT, false>(
            tile_ptr, kt_stride_u32, x_ptr0, k_start, k_end, lane_id, m5, m6, d0, d2);
    } else
#endif
    for (int kt = k_start; kt < k_end; ++kt) {
        uint32_t a0, a1, a2, a3;
        if constexpr (BITS == 6) {
            dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
        } else {
            dq8_mul1_bits_mma_a<BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
        }

        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = __ldg(x_ptr0);
            b1 = __ldg(x_ptr0 + 4);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        tile_ptr += kt_stride_u32;
        x_ptr0   += 8;
    }

    const int n_lo = args.n_off[p] + n_tile * 16 + group_id;
    const int n_hi = n_lo + 8;
    if constexpr (M_EQ_1) {
        if (tid_in_g == 0) {
            float* dst_ks = partials + static_cast<size_t>(ks) * args.total_N;
            dst_ks[n_lo] = d0;
            dst_ks[n_hi] = d2;
        }
    } else {
        const int m0 = tid_in_g * 2;
        const int m1 = m0 + 1;
        float* dst_ks = partials + static_cast<size_t>(ks) * M * args.total_N;
        if (m0 < M) {
            dst_ks[static_cast<size_t>(m0) * args.total_N + n_lo] = d0;
            dst_ks[static_cast<size_t>(m0) * args.total_N + n_hi] = d2;
        }
        if (m1 < M) {
            dst_ks[static_cast<size_t>(m1) * args.total_N + n_lo] = d1;
            dst_ks[static_cast<size_t>(m1) * args.total_N + n_hi] = d3;
        }
    }
}

__global__ __launch_bounds__(256)
void wht128_reduce_multi_svh_kernel(
    const float* __restrict__ partials, // [k_grid, M, total_N]
    Exl3MultiKernelArgs args,
    int M, int k_grid,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (args.fuse_silu_mul_out != nullptr && args.count == 2 && args.out_n[0] == args.out_n[1]) {
        const int n_blks = args.blk128_off[1];
        if (warp_g >= M * n_blks) return;
        const int m = warp_g / n_blks;
        const int local_nb = warp_g - m * n_blks;
        const int local_col = (local_nb << 7) + (lane << 2);
        const size_t ks_stride = static_cast<size_t>(M) * args.total_N;
        const size_t base0 = static_cast<size_t>(m) * args.total_N + args.n_off[0] + local_col;
        const size_t base1 = static_cast<size_t>(m) * args.total_N + args.n_off[1] + local_col;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        for (int ks = 0; ks < k_grid; ++ks) {
            const float4 fg = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base0);
            const float4 fu = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base1);
            g0 += fg.x; g1 += fg.y; g2 += fg.z; g3 += fg.w;
            u0 += fu.x; u1 += fu.y; u2 += fu.z; u3 += fu.w;
        }
        wht128_warp_f32(g0, g1, g2, g3, lane);
        wht128_warp_f32(u0, u1, u2, u3, lane);
        const uint2 sg = __ldg(reinterpret_cast<const uint2*>(exl3_as_global(args.svh[0]) + local_col));
        const uint2 su = __ldg(reinterpret_cast<const uint2*>(exl3_as_global(args.svh[1]) + local_col));
        const half2 sg0 = *reinterpret_cast<const half2*>(&sg.x);
        const half2 sg1 = *reinterpret_cast<const half2*>(&sg.y);
        const half2 su0 = *reinterpret_cast<const half2*>(&su.x);
        const half2 su1 = *reinterpret_cast<const half2*>(&su.y);
        g0 *= __low2float(sg0); g1 *= __high2float(sg0);
        g2 *= __low2float(sg1); g3 *= __high2float(sg1);
        u0 *= __low2float(su0); u1 *= __high2float(su0);
        u2 *= __low2float(su1); u3 *= __high2float(su1);
        auto silu = [](float x) -> float { return x / (1.0f + __expf(-x)); };
        const half2 h0 = __floats2half2_rn(silu(g0) * u0, silu(g1) * u1);
        const half2 h1 = __floats2half2_rn(silu(g2) * u2, silu(g3) * u3);
        uint2 out_u2;
        out_u2.x = *reinterpret_cast<const uint32_t*>(&h0);
        out_u2.y = *reinterpret_cast<const uint32_t*>(&h1);
        const size_t out_base = static_cast<size_t>(m) * args.out_n[0] + local_col;
        *reinterpret_cast<uint2*>(args.fuse_silu_mul_out + out_base) = out_u2;
        return;
    }

    const int total_blks = args.blk128_off[args.count];
    if (warp_g >= M * total_blks) return;

    const int m = warp_g / total_blks;
    const int g_nb = warp_g - m * total_blks;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && g_nb >= args.blk128_off[i]) p = i;
    }
    const int local_nb = g_nb - args.blk128_off[p];
    const int local_col = (local_nb << 7) + (lane << 2);
    const int part_col  = args.n_off[p] + local_col;

    const size_t ks_stride = static_cast<size_t>(M) * args.total_N;
    const size_t part_base = static_cast<size_t>(m) * args.total_N + part_col;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int ks = 0; ks < k_grid; ++ks) {
        float4 f = *reinterpret_cast<const float4*>(partials + ks * ks_stride + part_base);
        v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
    }
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(exl3_as_global(args.svh[p]) + local_col));
    half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v0 *= __low2float(s0);
    v1 *= __high2float(s0);
    v2 *= __low2float(s1);
    v3 *= __high2float(s1);

    const int row_stride = (args.y_row_stride[p] > 0) ? args.y_row_stride[p] : args.out_n[p];
    const size_t out_base = static_cast<size_t>(m) * row_stride + local_col;
    if (p == 0 && M == 1 && args.gdn_conv_w != nullptr) {
        // Fused M=1 GDN causal conv1d (k=4, state=3) + SiLU right in registers (vectorized loads/stores!)
        // Match exact FP16 round-trip of qkv_raw_f16 before conv1d!
        const half xh[4] = { __float2half(v0), __float2half(v1), __float2half(v2), __float2half(v3) };
        // cw[local_col*4 .. +15] = 16 contiguous halfs = 2 x uint4!
        const uint4 cw0 = __ldg(reinterpret_cast<const uint4*>(exl3_as_global(args.gdn_conv_w) + local_col * 4));
        const uint4 cw1 = __ldg(reinterpret_cast<const uint4*>(exl3_as_global(args.gdn_conv_w) + local_col * 4 + 8));
        const half2 cw_h2[8] = {
            *reinterpret_cast<const half2*>(&cw0.x), *reinterpret_cast<const half2*>(&cw0.y),
            *reinterpret_cast<const half2*>(&cw0.z), *reinterpret_cast<const half2*>(&cw0.w),
            *reinterpret_cast<const half2*>(&cw1.x), *reinterpret_cast<const half2*>(&cw1.y),
            *reinterpret_cast<const half2*>(&cw1.z), *reinterpret_cast<const half2*>(&cw1.w)
        };
        // si[local_col*3 .. +11] = 12 contiguous halfs = 6 x uint32_t (4-byte aligned since local_col is multiple of 4!)
        const uint32_t* si32 = reinterpret_cast<const uint32_t*>(exl3_as_global(args.gdn_conv_in) + local_col * 3);
        uint32_t*       so32 = reinterpret_cast<uint32_t*>(args.gdn_conv_out + local_col * 3);
        half si_h[12];
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            uint32_t u = si32[k];
            half2 h2 = *reinterpret_cast<const half2*>(&u);
            si_h[2 * k + 0] = __low2half(h2);
            si_h[2 * k + 1] = __high2half(h2);
        }
        float out4[4];
        half so_h[12];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float h0 = __half2float(si_h[j * 3 + 0]);
            const float h1 = __half2float(si_h[j * 3 + 1]);
            const float h2 = __half2float(si_h[j * 3 + 2]);
            const float xq = __half2float(xh[j]);
            const float y  = __low2float(cw_h2[j * 2 + 0])  * h0
                           + __high2float(cw_h2[j * 2 + 0]) * h1
                           + __low2float(cw_h2[j * 2 + 1])  * h2
                           + __high2float(cw_h2[j * 2 + 1]) * xq;
            out4[j] = y / (1.0f + __expf(-y));
            so_h[j * 3 + 0] = si_h[j * 3 + 1];
            so_h[j * 3 + 1] = si_h[j * 3 + 2];
            so_h[j * 3 + 2] = xh[j];
        }
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            half2 h2 = __halves2half2(so_h[2 * k + 0], so_h[2 * k + 1]);
            so32[k] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        *reinterpret_cast<float4*>(args.gdn_qkv_silu + local_col) = make_float4(out4[0], out4[1], out4[2], out4[3]);
    } else if (args.y_f32[p] != nullptr) {
        *reinterpret_cast<float4*>(args.y_f32[p] + out_base) = make_float4(v0, v1, v2, v3);
    } else {
        uint2 o;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        o.x = *reinterpret_cast<const uint32_t*>(&h0);
        o.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(args.y_f16[p] + out_base) = o;
    }
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
// Fused K_GRID=1 Multi-Output 6-bpw EXL3 WMMA + WHT-128 + svh (M in 2..8):
// Eliminates partials DRAM round-trip and separate reduce kernel (40 launches/step across GDN+QSA!).
template <int BITS = 6, bool NT = false>
__global__ __launch_bounds__(256)
void exl3_multi_fused_k1_6bit_wmma_kernel(
    const half* __restrict__ x_rot_all, // [count, M, K]
    Exl3MultiKernelArgs args,
    int M,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int TILE_U32 = exl3_tile_u32(BITS); // 8 u32 per bit
    const int g_blk = blockIdx.x;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && g_blk >= args.blk128_off[i]) p = i;
    }
    const int local_blk = g_blk - args.blk128_off[p];
    const int warp_id   = threadIdx.x >> 5; // 0..7
    const int lane_id   = threadIdx.x & 31;
    const int n_tile    = local_blk * 8 + warp_id;
    const int n_tiles_p = args.out_n[p] >> 4;
    if (n_tile >= n_tiles_p) return;

    const int K        = args.K;
    const int total_kt = K >> 4;
    const int wcol     = lane_id & 15;
    const int whi      = lane_id >> 4;
    const bool valid_w = (wcol < M);

    const half* x_p = x_rot_all + static_cast<size_t>(p) * M * K;
    const half* x_wptr = valid_w ? (x_p + static_cast<size_t>(wcol) * K) : nullptr;

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(exl3_as_global(args.trellis[p]));
    const size_t kt_stride_u32  = static_cast<size_t>(n_tiles_p) * TILE_U32;
    const uint32_t* tile_ptr    = trellis_u32 + static_cast<size_t>(n_tile) * TILE_U32;

    Dq5LaneMeta m5(lane_id);
    Dq6LaneMeta m6(lane_id);
    (void)m5;
    wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(NEFON_HIP_WMMA_GFX11)
    union MultiFusedSmem {
        uint32_t s_w[8][(BITS == 4) ? 4 : 2][16][12];
        float s_out[8][128];
    };
    __shared__ MultiFusedSmem mfsmem;
#endif
    Exl3HipLoops::exl3_hip_wmma_m2p_loop<BITS, NT>(
        tile_ptr, kt_stride_u32, x_wptr, valid_w, whi, total_kt, lane_id, m5, m6,
#if defined(NEFON_HIP_WMMA_GFX11)
        mfsmem.s_w[warp_id],
#endif
        wacc);

#if defined(NEFON_HIP_WMMA_GFX11)
    __syncthreads();
    float (&s_out)[8][128] = mfsmem.s_out;
#else
    __shared__ float s_out[8][128];
#endif
    if (valid_w) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_out[wcol][warp_id * 16 + wmma_acc_row(j, whi)] = wacc[j];
    }
    __syncthreads();

    if (warp_id < M) {
        const int m = warp_id;
        const int col4 = lane_id << 2;
        const int out_col = local_blk * 128 + col4;
        float4 f = *reinterpret_cast<const float4*>(&s_out[m][col4]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        wht128_warp_f32(v0, v1, v2, v3, lane_id);

        const uint2 sv = *reinterpret_cast<const uint2*>(exl3_as_global(args.svh[p]) + out_col);
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        v0 *= __low2float(s0);
        v1 *= __high2float(s0);
        v2 *= __low2float(s1);
        v3 *= __high2float(s1);

        const int N = args.out_n[p];
        if (args.y_f32[p] != nullptr) {
            *reinterpret_cast<float4*>(args.y_f32[p] + static_cast<size_t>(m) * N + out_col) =
                make_float4(v0, v1, v2, v3);
        }
        if (args.y_f16[p] != nullptr) {
            uint2 o;
            half2 h0 = __floats2half2_rn(v0, v1);
            half2 h1 = __floats2half2_rn(v2, v3);
            o.x = *reinterpret_cast<const uint32_t*>(&h0);
            o.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(args.y_f16[p] + static_cast<size_t>(m) * N + out_col) = o;
        }
    }
}
#endif

void launch_exl3_multi_linear_6bit(
    const half* x,
    void* scratch,
    const Exl3MultiProj6& spec,
    int M,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop
) {
    if (spec.count <= 0) return;
    if (M > EXL3_MAX_DECODE_M) {
        for (int i = 0; i < spec.count; ++i) {
            launch_exl3_linear(x, scratch, *spec.w[i], spec.y_f32[i], spec.y_f16[i], M, stream, nt_override);
        }
        return;
    }
    const int base_bits = spec.w[0]->bits;
    bool uniform_bits = true;
    for (int i = 1; i < spec.count; ++i) {
        if (spec.w[i]->bits != base_bits) {
            uniform_bits = false;
            break;
        }
    }
    if (!uniform_bits) {
        if (spec.gdn_conv_w != nullptr) {
            throw std::runtime_error("launch_exl3_multi_linear_6bit: mixed bitwidths incompatible with fused GDN conv1d");
        }
        // W32-2: partition mixed-bit bundles into maximal uniform-(bits, K) fused runs
        // (e.g. {wq:5b, wk:8b, wv:8b} -> singleton {wq:5b} + fused {wk:8b, wv:8b}).
        bool used[4] = {false, false, false, false};
        for (int i = 0; i < spec.count; ++i) {
            if (used[i]) continue;
            const int g_bits = spec.w[i]->bits;
            const int g_k    = spec.w[i]->in_features;
            Exl3MultiProj6 sub{};
            for (int j = i; j < spec.count; ++j) {
                if (!used[j] && spec.w[j]->bits == g_bits && spec.w[j]->in_features == g_k) {
                    used[j] = true;
                    const int c = sub.count++;
                    sub.w[c]            = spec.w[j];
                    sub.y_f32[c]        = spec.y_f32[j];
                    sub.y_f16[c]        = spec.y_f16[j];
                    sub.y_row_stride[c] = spec.y_row_stride[j];
                }
            }
            if (sub.count >= 2) {
                launch_exl3_multi_linear_6bit(x, scratch, sub, M, stream, nt_override, d_early_stop);
            } else {
                launch_exl3_linear(x, scratch, *sub.w[0], sub.y_f32[0], sub.y_f16[0], M, stream, nt_override, d_early_stop);
            }
        }
        return;
    }
    const bool nt = nefon_nontemporal_weight_loads(M, nt_override);
    Exl3MultiKernelArgs args{};
    args.count = spec.count;
    args.K = spec.w[0]->in_features;
    int cum_n = 0, cum_cta = 0, cum_blk128 = 0;
    for (int i = 0; i < spec.count; ++i) {
        args.trellis[i]    = spec.w[i]->trellis;
        args.suh[i]        = spec.w[i]->suh;
        args.svh[i]        = spec.w[i]->svh;
        args.y_f32[i]      = spec.y_f32[i];
        args.y_f16[i]      = spec.y_f16[i];
        args.out_n[i]      = spec.w[i]->out_features;
        args.n_off[i]      = cum_n;
        args.cta_off[i]    = cum_cta;
        args.blk128_off[i] = cum_blk128;
        cum_n      += args.out_n[i];
        cum_cta    += (args.out_n[i] >> 6); // 64 cols/CTA (4 warps)
        cum_blk128 += (args.out_n[i] >> 7); // 128 cols/WHT block
    }
    args.cta_off[spec.count]    = cum_cta;
    args.blk128_off[spec.count] = cum_blk128;
    args.total_N = cum_n;
    args.gdn_conv_w   = spec.gdn_conv_w;
    args.gdn_conv_in  = spec.gdn_conv_in;
    args.gdn_conv_out = spec.gdn_conv_out;
    args.gdn_qkv_silu = spec.gdn_qkv_silu;
    args.fuse_silu_mul_out = (spec.count == 2 && args.out_n[0] == args.out_n[1]) ? spec.fuse_silu_mul_out : nullptr;

    const int total_kt = args.K >> 4;
    const int target_multi_ctas = get_hip_splitk_target_ctas(576, 8);
    // W32-1: clamp k_grid safely against remaining 32 MiB ScratchBumpAllocator budget after x_rot_all.
    const size_t x_rot_bytes_6 = (static_cast<size_t>(spec.count) * M * args.K * sizeof(half) + 255ULL) & ~255ULL;
    const size_t part_budget_6 = (x_rot_bytes_6 < (32ULL << 20))
        ? std::min<size_t>(16ULL << 20, (32ULL << 20) - x_rot_bytes_6)
        : 0ULL;
    const size_t part_one_bytes_6 = std::max<size_t>(1, static_cast<size_t>(M) * args.total_N * sizeof(float));
    const int max_kg_mem_6 = std::max(1, static_cast<int>(part_budget_6 / part_one_bytes_6));
    int k_grid = 1;
    while (cum_cta * k_grid < target_multi_ctas && k_grid < 8 && (k_grid * 2) <= max_kg_mem_6 &&
           (total_kt / (k_grid * 2)) >= 16) {
        k_grid *= 2;
    }

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* x_rot_all = sb.alloc_typed<half>(static_cast<size_t>(spec.count) * M * args.K);
    auto* partials  = sb.alloc_typed<float>(static_cast<size_t>(k_grid) * M * args.total_N);

    const int in_warps = M * (args.K >> 7);
    if (in_warps * spec.count <= 96) {
        // Spread across 32..64 SMs (1 warp/CTA) instead of only 4..8 SMs!
        dim3 grid_in(in_warps, spec.count);
        wht128_in_multi_f16_kernel<<<grid_in, 32, 0, stream>>>(x, args, x_rot_all, M, d_early_stop);
    } else {
        dim3 grid_in((in_warps + 7) / 8, spec.count);
        wht128_in_multi_f16_kernel<<<grid_in, 256, 0, stream>>>(x, args, x_rot_all, M, d_early_stop);
    }

    bool did_fused_k1 = false;
    auto launch_multi_uniform = [&]<bool NT>() {
        if (M == 1) {
            dim3 grid_mm(cum_cta, k_grid);
            exl3_dispatch_bits_verify(base_bits, [&]<int B>() {
                exl3_multi_splitk_6bit_kernel<true, B, NT><<<grid_mm, 128, 0, stream>>>(x_rot_all, args, partials, 1, k_grid, d_early_stop);
            });
        } else {
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
            if (k_grid == 1 && args.gdn_conv_w == nullptr && args.fuse_silu_mul_out == nullptr) {
                exl3_dispatch_bits_verify(base_bits, [&]<int B>() {
                    exl3_multi_fused_k1_6bit_wmma_kernel<B, NT><<<cum_blk128, 256, 0, stream>>>(x_rot_all, args, M, d_early_stop);
                });
                did_fused_k1 = true;
                return;
            }
#endif
            dim3 grid_mm(cum_cta, k_grid);
            exl3_dispatch_bits_verify(base_bits, [&]<int B>() {
                exl3_multi_splitk_6bit_kernel<false, B, NT><<<grid_mm, 128, 0, stream>>>(x_rot_all, args, partials, M, k_grid, d_early_stop);
            });
        }
    };
    if (nt) launch_multi_uniform.template operator()<true>();
    else    launch_multi_uniform.template operator()<false>();
    if (did_fused_k1) {
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    const int tot_red = (args.fuse_silu_mul_out != nullptr) ? (M * args.blk128_off[1]) : (M * cum_blk128);
    const int thr_red = (tot_red <= 128) ? 32 : 256;
    const int w_cta   = thr_red >> 5;
    const int red_blks = (tot_red + w_cta - 1) / w_cta;
    wht128_reduce_multi_svh_kernel<<<red_blks, thr_red, 0, stream>>>(partials, args, M, k_grid, d_early_stop);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 2c. Portable CUDA+HIP Fused FP32-Input Multi-Output EXL3 Linear & LM-Head Argmax
//     - Eliminates separate f32->f16 conversion launch on every EXL3 backbone matrix
//     - Fuses M=1 large-N multi-output (e.g. GDP wq+wk+wv+wo_gate = 18432 cols) into 2 launches
//     - Zero-materialization fused argmax for 262K EXL3-6b LM head (greedy + draft_mtp)
// ============================================================================

__global__ __launch_bounds__(256)
void wht128_in_multi_f32_kernel(
    const float* __restrict__ x_f32,
    Exl3MultiKernelArgs args,
    half* __restrict__ x_rot_all, // [count, M, K]
    int M,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int p = blockIdx.y;
    if (p >= args.count) return;
    const int K = args.K;
    const int k_blocks = K >> 7;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_g >= M * k_blocks) return;

    const int m = warp_g / k_blocks;
    const int kb = warp_g - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K + col);
    const uint2 sv  = __ldg(reinterpret_cast<const uint2*>(exl3_as_global(args.suh[p]) + col));
    const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);

    float v0 = xf.x * __low2float(s0);
    float v1 = xf.y * __high2float(s0);
    float v2 = xf.z * __low2float(s1);
    float v3 = xf.w * __high2float(s1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot_all + (static_cast<size_t>(p) * M + m) * K + col) = out_v;
}

template <int K_BITS, bool NT>
__global__ __launch_bounds__(256)
void exl3_multi_fused_k1_m1_kernel(
    const half* __restrict__ x_rot_all, // [count, K]
    Exl3MultiKernelArgs args,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);
    const int g_blk = blockIdx.x;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && g_blk >= args.blk128_off[i]) p = i;
    }
    const int local_blk = g_blk - args.blk128_off[p];
    const int warp_id   = threadIdx.x >> 5; // 0..7
    const int lane_id   = threadIdx.x & 31;
    const int n_tile    = local_blk * 8 + warp_id;
    const int n_tiles_p = args.out_n[p] >> 4;
    if (n_tile >= n_tiles_p) return;

    const int K        = args.K;
    const int total_kt = K >> 4;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const half* x_p    = x_rot_all + static_cast<size_t>(p) * K;
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_p + tid_in_g * 2);

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(exl3_as_global(args.trellis[p]));
    const size_t kt_stride_u32  = static_cast<size_t>(n_tiles_p) * TILE_U32;
    const uint32_t* tile_ptr    = trellis_u32 + static_cast<size_t>(n_tile) * TILE_U32;

    Dq5LaneMeta m5(lane_id);
    Dq6LaneMeta m6(lane_id);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#if defined(__HIP_PLATFORM_AMD__)
    Exl3HipLoops::exl3_hip_dot2_m1_loop<K_BITS, NT, false>(
        tile_ptr, kt_stride_u32, x_ptr0, 0, total_kt, lane_id, m5, m6, d0, d2);
#else
    if constexpr (K_BITS == 4) {
        const uint32_t* tp_lane = tile_ptr + lane_id;
        const bool valid_b = (group_id == 0);
        for (int kt = 0; kt < total_kt; ++kt) {
            const uint32_t p_lo = ld_weight<NT>(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane_id, a0, a1, a2, a3);
            const uint32_t b0 = valid_b ? __ldg(x_ptr0) : 0u;
            const uint32_t b1 = valid_b ? __ldg(x_ptr0 + 4) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tp_lane += kt_stride_u32;
            x_ptr0  += 8;
        }
    } else if constexpr (K_BITS == 6) {
        const bool valid_b = (group_id == 0);
        for (int kt = 0; kt < total_kt; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
            const uint32_t b0 = valid_b ? __ldg(x_ptr0) : 0u;
            const uint32_t b1 = valid_b ? __ldg(x_ptr0 + 4) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
    } else {
        const bool valid_b = (group_id == 0);
        for (int kt = 0; kt < total_kt; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_bits_mma_a<K_BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
            const uint32_t b0 = valid_b ? __ldg(x_ptr0) : 0u;
            const uint32_t b1 = valid_b ? __ldg(x_ptr0 + 4) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
    }
#endif

    __shared__ float s_out[128];
    const int n_lo = warp_id * 16 + group_id;
    const int n_hi = n_lo + 8;
    if (tid_in_g == 0) {
        s_out[n_lo] = d0;
        s_out[n_hi] = d2;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int col4 = lane_id << 2;
        const int out_col = local_blk * 128 + col4;
        const float4 f = *reinterpret_cast<const float4*>(&s_out[col4]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        wht128_warp_f32(v0, v1, v2, v3, lane_id);

        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(exl3_as_global(args.svh[p]) + out_col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        v0 *= __low2float(s0);
        v1 *= __high2float(s0);
        v2 *= __low2float(s1);
        v3 *= __high2float(s1);

        if (args.y_f32[p] != nullptr) {
            *reinterpret_cast<float4*>(args.y_f32[p] + out_col) = make_float4(v0, v1, v2, v3);
        }
        if (args.y_f16[p] != nullptr) {
            uint2 o;
            const half2 h0 = __floats2half2_rn(v0, v1);
            const half2 h1 = __floats2half2_rn(v2, v3);
            o.x = *reinterpret_cast<const uint32_t*>(&h0);
            o.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(args.y_f16[p] + out_col) = o;
        }
    }
}

// W74 Track B: Zero-FP-op bias-free 4-bit EXL3 decode (exact match to dq8_mul1_4bit_reg_mma_a
// bit extraction, omitting K_INV/K_BIAS; compensated once per row per 128-col WHT block).
__device__ __forceinline__ void dq8_mul1_4bit_bf_reg_mma_a(
    uint32_t b, int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t a = __shfl_sync(0xFFFFFFFFu, b, (lane_id + 31) & 31);
    uint32_t s;
    HF_FSHF_IMM(s, b, a, 20);
    a0 = decode_mul1_biasfree_pair_u32<false, false>(s >> 8, s >> 4);
    a2 = decode_mul1_biasfree_pair_u32<false, true>(s, b);
    a1 = decode_mul1_biasfree_pair_u32<false, false>(b >> 12, b >> 8);
    a3 = decode_mul1_biasfree_pair_u32<false, false>(b >> 4, b);
}

#if defined(__HIP_PLATFORM_AMD__)
template <bool NT, int BATCH_TILES, typename ConsumeFn>
static __device__ __forceinline__ void exl3_multi_k4_bf_pp(
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride_u32,
    int k_start,
    int k_end,
    int lane_id,
    const Exl3HipPrefetch0<4>& p0,
    ConsumeFn&& consume_step
) {
#if EXL3_DEC_HAS_RAW_BUF
    const exl3_dec_buf_rsrc_t rsrc = exl3_dec_make_rsrc(tile_ptr);
    const uint32_t voff_b = static_cast<uint32_t>(lane_id) << 2;
    const uint32_t step_b = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
    uint32_t soff = 0u;
    auto load_next4 = [&]() -> uint32_t {
        soff += step_b;
        return exl3_dec_buf_load_u32<NT>(rsrc, voff_b, soff);
    };
#else
    exl3_dec_sgpr_u32 tpg = exl3_dec_to_sgpr_u32(tile_ptr);
    const uint32_t lane_off = static_cast<uint32_t>(lane_id);
    auto load_next4 = [&]() -> uint32_t {
        tpg += kt_stride_u32;
        return ld_weight<NT>(tpg + lane_off);
    };
#endif
    auto dec_and_step = [&](uint32_t w) {
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_bf_reg_mma_a(w, lane_id, a0, a1, a2, a3);
        consume_step(a0, a1, a2, a3);
    };
    const int n_kt = k_end - k_start;
    if constexpr (BATCH_TILES == 2) {
        if (n_kt >= 4) {
            uint32_t w0 = p0.w0;
            uint32_t w1 = load_next4();
            int kt = k_start;
            for (; kt + 5 < k_end; kt += 4) {
                const uint32_t v0 = load_next4();
                const uint32_t v1 = load_next4();
                dec_and_step(w0); dec_and_step(w1);
                w0 = load_next4();
                w1 = load_next4();
                dec_and_step(v0); dec_and_step(v1);
            }
            const int rem = k_end - kt; // {2, 3, 4, 5}
            if (rem >= 4) {
                const uint32_t v0 = load_next4();
                const uint32_t v1 = load_next4();
                dec_and_step(w0); dec_and_step(w1);
                if (rem == 5) {
                    const uint32_t t = load_next4();
                    dec_and_step(v0); dec_and_step(v1); dec_and_step(t);
                } else {
                    dec_and_step(v0); dec_and_step(v1);
                }
            } else if (rem == 3) {
                const uint32_t v0 = load_next4();
                dec_and_step(w0); dec_and_step(w1); dec_and_step(v0);
            } else {
                dec_and_step(w0); dec_and_step(w1);
            }
        } else if (n_kt == 3) {
            const uint32_t w0 = p0.w0, w1 = load_next4(), w2 = load_next4();
            dec_and_step(w0); dec_and_step(w1); dec_and_step(w2);
        } else if (n_kt == 2) {
            const uint32_t w0 = p0.w0, w1 = load_next4();
            dec_and_step(w0); dec_and_step(w1);
        } else {
            dec_and_step(p0.w0);
        }
        return;
    }
    if (n_kt >= 8) {
        uint32_t w0 = p0.w0;
        uint32_t w1 = load_next4();
        uint32_t w2 = load_next4();
        uint32_t w3 = load_next4();
        int kt = k_start;
        for (; kt + 11 < k_end; kt += 8) {
            const uint32_t v0 = load_next4();
            const uint32_t v1 = load_next4();
            const uint32_t v2 = load_next4();
            const uint32_t v3 = load_next4();
            dec_and_step(w0); dec_and_step(w1); dec_and_step(w2); dec_and_step(w3);
            w0 = load_next4();
            w1 = load_next4();
            w2 = load_next4();
            w3 = load_next4();
            dec_and_step(v0); dec_and_step(v1); dec_and_step(v2); dec_and_step(v3);
        }
        if (kt + 7 < k_end) {
            const uint32_t v0 = load_next4();
            const uint32_t v1 = load_next4();
            const uint32_t v2 = load_next4();
            const uint32_t v3 = load_next4();
            dec_and_step(w0); dec_and_step(w1); dec_and_step(w2); dec_and_step(w3);
            dec_and_step(v0); dec_and_step(v1); dec_and_step(v2); dec_and_step(v3);
            kt += 8;
            for (; kt < k_end; ++kt) dec_and_step(load_next4());
        } else {
            dec_and_step(w0); dec_and_step(w1); dec_and_step(w2); dec_and_step(w3);
            for (int r = kt + 4; r < k_end; ++r) dec_and_step(load_next4());
        }
    } else {
        uint32_t w0 = p0.w0;
        if (n_kt >= 4) {
            const uint32_t w1 = load_next4(), w2 = load_next4(), w3 = load_next4();
            dec_and_step(w0); dec_and_step(w1); dec_and_step(w2); dec_and_step(w3);
            for (int r = k_start + 4; r < k_end; ++r) dec_and_step(load_next4());
        } else if (n_kt == 3) {
            const uint32_t w1 = load_next4(), w2 = load_next4();
            dec_and_step(w0); dec_and_step(w1); dec_and_step(w2);
        } else if (n_kt == 2) {
            const uint32_t w1 = load_next4();
            dec_and_step(w0); dec_and_step(w1);
        } else {
            dec_and_step(w0);
        }
    }
}
#endif

// ============================================================================
// Wave-86 Track 1: Bit-exact gfx1100 exl3_multi_splitk_f32_lds<8,*,4> optimizer
//   1. 16B-aligned padded swizzled s_x ([kt][tid_in_g][SWIZ_M][2], +4 u32 pad -> 0 mod 16):
//      fixes BF4B's 0x84/0x64/0x44 ds_load_b128 misalignment AND 8-way store conflict (8->2 way),
//      halving K-loop LDS ops (16 ds_load_2addr_b32 -> 8 ds_load_b128 @ M=4) with 1 v_add_nc_u32/iter.
//   2. Zero-sched_barrier 4-tile raw_buffer_load_b32 ping-pong (s_clause 0x3, vmcnt(7..4), 2x MLP)
//      for M=2..4 (auto-falls back to 2-tile if needed for M=5..6 to stay <= 96 VGPR = 16 w/SIMD).
//   3. Division-free pipelined WHT-in (0 v_rcp_f32/v_mul_hi_u32) + 4-tile prologue prefetch BEFORE
//      last WHT-in butterfly/ds_store/s_barrier (hides cold DRAM latency behind WHT-in + barrier).
//   4. Bit-exact SGPR-constant mul1 4b decode (v_sad_u8 / v_pk_fma_f16: 12B -> 8B encoding on gfx11).
//   5. Release-only split-K arrive (skips GL1/GL0 invalidations on 75%/87.5% non-last CTAs!) +
//      raw_buffer_load_b128 epilogue with hoisted svh load (no extra epilogue s_barrier).
//   6. Mode 2 additionally routes GDP 4-out (cum_blk128==144, k_blocks==24, 4b) to k_grid=8
//      (1,152 CTAs = 3.00 exact waves on 48 WGPs / 96 CUs, 0% tail, s_x=3.5 KiB @ M=4).
// ============================================================================
static inline int exl3_multi_w86_opt_mode() noexcept {
    static const int mode = []() {
        const char* s = hf::env::get("NEFON_EXL3_MULTI_W86_OPT");
        if (!s || !s[0]) return 0;
        const int v = std::atoi(s);
        return (v < 0) ? 0 : ((v > 2) ? 2 : v);
    }();
    return mode;
}

static inline constexpr int exl3_w86_swiz_m(int M) noexcept {
    return (M == 3) ? 4 : ((M == 5) ? 6 : M);
}

static inline constexpr int exl3_w86_swiz_stride_u32(int M) noexcept {
    // +4 u32 (+16 B) padding keeps every kt_loc 16-byte aligned and cuts WHT-in store bank conflicts 8 -> 2.
    return 4 * exl3_w86_swiz_m(M) * 2 + 4;
}

static inline constexpr size_t exl3_w86_smem_bytes(int M, int slice_K) noexcept {
    return static_cast<size_t>(slice_K >> 4) *
           static_cast<size_t>(exl3_w86_swiz_stride_u32(M)) * sizeof(uint32_t);
}

#if defined(__HIP_PLATFORM_AMD__)
// Bit-exact (0-ULP) gfx1100 4-bit EXL3 mul1 decode keeping ACC (0x64006400) and
// K_BIAS2 (0xc931c931) in SGPRs so v_sad_u8 and v_pk_fma_f16 encode in 8 B instead of 12 B.
template <bool H0, bool H1>
static __device__ __forceinline__ uint32_t dq_w86_pair_u32(
    uint32_t w0, uint32_t w1,
    uint32_t s_c_hi, uint32_t s_c_lo, uint32_t s_acc, uint32_t s_ki, uint32_t s_kb
) {
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    uint32_t r0, r1, x0, x1, h01, out;
    if constexpr (H0) {
        asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(r0) : "v"(w0), "s"(s_c_hi));
        asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(x0) : "v"(w0), "s"(s_c_lo), "v"(r0));
    } else {
        asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r0) : "v"(w0), "s"(s_c_hi));
        asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(x0) : "v"(w0), "s"(s_c_lo), "v"(r0));
    }
    if constexpr (H1) {
        asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(r1) : "v"(w1), "s"(s_c_hi));
        asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(x1) : "v"(w1), "s"(s_c_lo), "v"(r1));
    } else {
        asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r1) : "v"(w1), "s"(s_c_hi));
        asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(x1) : "v"(w1), "s"(s_c_lo), "v"(r1));
    }
    asm("v_sad_u8 %0, %1, 0, %2" : "=v"(h01) : "v"(x0), "s"(s_acc));
    asm("v_sad_hi_u8 %0, %1, 0, %2" : "=v"(h01) : "v"(x1), "v"(h01));
    asm("v_pk_fma_f16 %0, %1, %2, %3" : "=v"(out) : "v"(h01), "s"(s_ki), "s"(s_kb));
    return out;
#else
    (void)s_c_hi; (void)s_c_lo; (void)s_acc; (void)s_ki; (void)s_kb;
    const half2 h = decode_mul1_2_u16_hi<H0, H1>(w0, w1);
    return *reinterpret_cast<const uint32_t*>(&h);
#endif
}

static __device__ __forceinline__ uint32_t dq8_w86_bp(uint32_t b, uint32_t bperm_idx) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_ds_bpermute(static_cast<int>(bperm_idx), static_cast<int>(b));
#else
    (void)bperm_idx;
    return b;
#endif
}

static __device__ __forceinline__ void dq8_w86_hi_a13(
    uint32_t b,
    uint32_t s_c_hi, uint32_t s_c_lo, uint32_t s_acc, uint32_t s_ki, uint32_t s_kb,
    uint32_t& a1, uint32_t& a3
) {
    a1 = dq_w86_pair_u32<false, false>(b >> 12, b >> 8, s_c_hi, s_c_lo, s_acc, s_ki, s_kb);
    a3 = dq_w86_pair_u32<false, false>(b >> 4, b, s_c_hi, s_c_lo, s_acc, s_ki, s_kb);
}

static __device__ __forceinline__ void dq8_w86_lo_a02(
    uint32_t bp, uint32_t b,
    uint32_t s_c_hi, uint32_t s_c_lo, uint32_t s_acc, uint32_t s_ki, uint32_t s_kb,
    uint32_t& a0, uint32_t& a2
) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t s = __builtin_amdgcn_alignbit(bp, b, 20u);
#else
    (void)bp;
    const uint32_t s = b;
#endif
    a0 = dq_w86_pair_u32<false, false>(s >> 8, s >> 4, s_c_hi, s_c_lo, s_acc, s_ki, s_kb);
    a2 = dq_w86_pair_u32<false, true>(s, b, s_c_hi, s_c_lo, s_acc, s_ki, s_kb);
}

static __device__ __forceinline__ void dq8_mul1_4bit_reg_mma_a_w86(
    uint32_t b, uint32_t bperm_idx,
    uint32_t s_c_hi, uint32_t s_c_lo, uint32_t s_acc, uint32_t s_ki, uint32_t s_kb,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t bp = dq8_w86_bp(b, bperm_idx);
    dq8_w86_hi_a13(b, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a1, a3);
    dq8_w86_lo_a02(bp, b, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a0, a2);
}

// Zero-sched_barrier 4-tile / 2-tile raw_buffer_load_b32 ping-pong accepting preloaded tile(s).
// Uses parallel SGPR offset base (b0..b3 = base + {0, s1, s2, s3}; base += s4) to eliminate
// serial s_add_i32 chains and preserve s_clause 0x3, plus explicit SoA batch4 ds_bpermute +
// ds_load_b128 overlap so M=3/4 stay <= 96 VGPR (16 w/SIMD) without collapsing to serial stalls.
template <bool NT, int BATCH_TILES, typename LoadXFn, typename AccXFn, typename AdvanceXFn>
static __device__ __forceinline__ void exl3_multi_k4_w86_pp(
#if EXL3_DEC_HAS_RAW_BUF
    exl3_dec_buf_rsrc_t rsrc,
    uint32_t voff_b,
    uint32_t step_b,
#else
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride_u32,
#endif
    int n_kt,
    int lane_id,
    uint32_t pre0, uint32_t pre1, uint32_t pre2, uint32_t pre3, int n_pre,
    LoadXFn&& load_x_at,
    AccXFn&& acc_x,
    AdvanceXFn&& adv_x
) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int s_n_kt  = __builtin_amdgcn_readfirstlane(n_kt);
    const int s_n_pre = __builtin_amdgcn_readfirstlane(n_pre);
#else
    const int s_n_kt  = n_kt;
    const int s_n_pre = n_pre;
#endif
#if EXL3_DEC_HAS_RAW_BUF
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t s_step_b = __builtin_amdgcn_readfirstlane(step_b);
#else
    const uint32_t s_step_b = step_b;
#endif
    const uint32_t s_step_b2 = s_step_b + s_step_b;
    const uint32_t s_step_b3 = s_step_b2 + s_step_b;
    const uint32_t s_step_b4 = s_step_b2 + s_step_b2;
    uint32_t s_soff_base = static_cast<uint32_t>(s_n_pre) * s_step_b;
    auto load_one = [&]() __attribute__((always_inline)) -> uint32_t {
        const uint32_t off = s_soff_base;
        s_soff_base += s_step_b;
        return exl3_dec_buf_load_u32<NT>(rsrc, voff_b, off);
    };
    auto load_pair = [&](uint32_t& out0, uint32_t& out1) __attribute__((always_inline)) {
        const uint32_t b0 = s_soff_base;
        const uint32_t b1 = b0 + s_step_b;
        s_soff_base = b0 + s_step_b2;
        out0 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, b0);
        out1 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, b1);
    };
    auto load_quad = [&](uint32_t& out0, uint32_t& out1, uint32_t& out2, uint32_t& out3) __attribute__((always_inline)) {
        const uint32_t b0 = s_soff_base;
        const uint32_t b1 = b0 + s_step_b;
        const uint32_t b2 = b0 + s_step_b2;
        const uint32_t b3 = b0 + s_step_b3;
        s_soff_base = b0 + s_step_b4;
        out0 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, b0);
        out1 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, b1);
        out2 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, b2);
        out3 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, b3);
    };
#else
    exl3_dec_sgpr_u32 tpg = exl3_dec_to_sgpr_u32(tile_ptr) + static_cast<size_t>(s_n_pre) * kt_stride_u32;
    const uint32_t lane_off = static_cast<uint32_t>(lane_id);
    auto load_one = [&]() __attribute__((always_inline)) -> uint32_t {
        const uint32_t v = ld_weight<NT>(tpg + lane_off);
        tpg += kt_stride_u32;
        return v;
    };
    auto load_pair = [&](uint32_t& out0, uint32_t& out1) __attribute__((always_inline)) {
        out0 = load_one(); out1 = load_one();
    };
    auto load_quad = [&](uint32_t& out0, uint32_t& out1, uint32_t& out2, uint32_t& out3) __attribute__((always_inline)) {
        out0 = load_one(); out1 = load_one(); out2 = load_one(); out3 = load_one();
    };
#endif
    const uint32_t bperm_idx = static_cast<uint32_t>((lane_id + 31) & 31) << 2;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t s_c_hi = __builtin_amdgcn_readfirstlane(0x83DC0000u);
    const uint32_t s_c_lo = __builtin_amdgcn_readfirstlane(0xD12Du);
    const uint32_t s_acc  = __builtin_amdgcn_readfirstlane(EXL3_MUL1_ACC_PACKED);
    const uint32_t s_ki   = __builtin_amdgcn_readfirstlane(EXL3_MUL1_KINV2);
    const uint32_t s_kb   = __builtin_amdgcn_readfirstlane(EXL3_MUL1_KBIAS2);
#else
    const uint32_t s_c_hi = 0x83DC0000u, s_c_lo = 0xD12Du, s_acc = EXL3_MUL1_ACC_PACKED;
    const uint32_t s_ki = EXL3_MUL1_KINV2, s_kb = EXL3_MUL1_KBIAS2;
#endif
    auto dec_and_step_one = [&](uint32_t w) __attribute__((always_inline)) {
        uint32_t a0, a1, a2, a3;
        const auto xv = load_x_at(0);
        dq8_mul1_4bit_reg_mma_a_w86(w, bperm_idx, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a0, a1, a2, a3);
        acc_x(xv, a0, a1, a2, a3);
        adv_x(1);
    };
    auto dec_and_step_quad = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) __attribute__((always_inline)) {
        const uint32_t bp0 = dq8_w86_bp(w0, bperm_idx);
        const uint32_t bp1 = dq8_w86_bp(w1, bperm_idx);
        const uint32_t bp2 = dq8_w86_bp(w2, bperm_idx);
        const uint32_t bp3 = dq8_w86_bp(w3, bperm_idx);
        const auto x0 = load_x_at(0);
        const auto x1 = load_x_at(1);
        uint32_t a1_0, a3_0, a1_1, a3_1, a0_0, a2_0, a0_1, a2_1;
        dq8_w86_hi_a13(w0, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a1_0, a3_0);
        dq8_w86_hi_a13(w1, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a1_1, a3_1);
        dq8_w86_lo_a02(bp0, w0, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a0_0, a2_0);
        dq8_w86_lo_a02(bp1, w1, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a0_1, a2_1);
        acc_x(x0, a0_0, a1_0, a2_0, a3_0);
        const auto x2 = load_x_at(2);
        const auto x3 = load_x_at(3);
        uint32_t a1_2, a3_2, a1_3, a3_3, a0_2, a2_2, a0_3, a2_3;
        dq8_w86_hi_a13(w2, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a1_2, a3_2);
        dq8_w86_hi_a13(w3, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a1_3, a3_3);
        acc_x(x1, a0_1, a1_1, a2_1, a3_1);
        dq8_w86_lo_a02(bp2, w2, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a0_2, a2_2);
        dq8_w86_lo_a02(bp3, w3, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a0_3, a2_3);
        acc_x(x2, a0_2, a1_2, a2_2, a3_2);
        acc_x(x3, a0_3, a1_3, a2_3, a3_3);
        adv_x(4);
    };
    auto dec_and_step_pair = [&](uint32_t w0, uint32_t w1) __attribute__((always_inline)) {
        const uint32_t bp0 = dq8_w86_bp(w0, bperm_idx);
        const uint32_t bp1 = dq8_w86_bp(w1, bperm_idx);
        const auto x0 = load_x_at(0);
        const auto x1 = load_x_at(1);
        uint32_t a1_0, a3_0, a1_1, a3_1, a0_0, a2_0, a0_1, a2_1;
        dq8_w86_hi_a13(w0, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a1_0, a3_0);
        dq8_w86_hi_a13(w1, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a1_1, a3_1);
        dq8_w86_lo_a02(bp0, w0, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a0_0, a2_0);
        dq8_w86_lo_a02(bp1, w1, s_c_hi, s_c_lo, s_acc, s_ki, s_kb, a0_1, a2_1);
        acc_x(x0, a0_0, a1_0, a2_0, a3_0);
        acc_x(x1, a0_1, a1_1, a2_1, a3_1);
        adv_x(2);
    };
    if constexpr (BATCH_TILES == 4) {
        if (s_n_kt >= 8) {
            uint32_t w0 = pre0;
            uint32_t w1 = (s_n_pre >= 4) ? pre1 : load_one();
            uint32_t w2 = (s_n_pre >= 4) ? pre2 : load_one();
            uint32_t w3 = (s_n_pre >= 4) ? pre3 : load_one();
            int kt = 0;
            for (; kt + 11 < s_n_kt; kt += 8) {
                uint32_t v0, v1, v2, v3;
                load_quad(v0, v1, v2, v3);
                dec_and_step_quad(w0, w1, w2, w3);
                load_quad(w0, w1, w2, w3);
                dec_and_step_quad(v0, v1, v2, v3);
            }
            if (kt + 7 < s_n_kt) {
                uint32_t v0, v1, v2, v3;
                load_quad(v0, v1, v2, v3);
                dec_and_step_quad(w0, w1, w2, w3);
                dec_and_step_quad(v0, v1, v2, v3);
                kt += 8;
            } else {
                dec_and_step_quad(w0, w1, w2, w3);
                kt += 4;
            }
            #pragma unroll 1
            for (; kt < s_n_kt; ++kt) dec_and_step_one(load_one());
            return;
        }
    } else if constexpr (BATCH_TILES == 2) {
        if (s_n_kt >= 4) {
            uint32_t w0 = pre0;
            uint32_t w1 = (s_n_pre >= 2) ? pre1 : load_one();
            int kt = 0;
            for (; kt + 5 < s_n_kt; kt += 4) {
                uint32_t v0, v1;
                load_pair(v0, v1);
                dec_and_step_pair(w0, w1);
                load_pair(w0, w1);
                dec_and_step_pair(v0, v1);
            }
            if (kt + 3 < s_n_kt) {
                uint32_t v0, v1;
                load_pair(v0, v1);
                dec_and_step_pair(w0, w1);
                dec_and_step_pair(v0, v1);
                kt += 4;
            } else {
                dec_and_step_pair(w0, w1);
                kt += 2;
            }
            #pragma unroll 1
            for (; kt < s_n_kt; ++kt) dec_and_step_one(load_one());
            return;
        }
    }
    #pragma unroll 1
    for (int kt = 0; kt < s_n_kt; ++kt) {
        uint32_t w;
        if (kt == 0) w = pre0;
        else if (kt == 1 && s_n_pre >= 2) w = pre1;
        else if (kt == 2 && s_n_pre >= 4) w = pre2;
        else if (kt == 3 && s_n_pre >= 4) w = pre3;
        else w = load_one();
        dec_and_step_one(w);
    }
}
#endif

// Multi-Output Split-K with Per-Split LDS-WHT-in (or PREROT_IN shared-x pre-rotated input)
// (+ optional Deterministic Last-CTA Epilogue, y_row_stride, W74 bias-free 4b swizzled s_x, W85 split-K pipe, and W86 opt!)
template <int NW_CTA, bool M_EQ_1, int BITS, bool NT, bool FUSED_REDUCE, int HIP_M_CAP = 0, bool PREROT_IN = false, bool BIASFREE_4B = false, bool OPT1 = false, bool W85_PIPE = false, bool W86_OPT = false>
__global__ __launch_bounds__(NW_CTA * 32)
void exl3_multi_splitk_f32_lds_kernel(
    const float* __restrict__ x_f32, // [M, K] (when !PREROT_IN) or half [count, M, K] (when PREROT_IN)
    Exl3MultiKernelArgs args,
    float* __restrict__ partials,    // [k_grid, M, total_N] (+ [gridDim.x, k_grid, M] xsum tail when BIASFREE_4B)
    int M, int k_grid,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int done_bank = 0
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    static_assert(!BIASFREE_4B || (NW_CTA == 8 && !M_EQ_1 && !PREROT_IN && BITS == 4 && FUSED_REDUCE &&
                                   HIP_M_CAP >= 2 && HIP_M_CAP <= 6),
                  "BIASFREE_4B requires NW_CTA=8, M in 2..6, !PREROT_IN, BITS=4, FUSED_REDUCE");
    static_assert(!OPT1 || (!BIASFREE_4B && NW_CTA == 8 && !M_EQ_1 && (BITS == 4 || BITS == 5 || BITS == 8) &&
                            FUSED_REDUCE && HIP_M_CAP >= 2 && HIP_M_CAP <= 6),
                  "OPT1 requires !BIASFREE_4B (W79B regression guard), NW_CTA=8, BITS in {4,5,8}, FUSED_REDUCE, HIP_M_CAP in 2..6");
    static_assert(!(W85_PIPE && W86_OPT),
                  "W85_PIPE and W86_OPT are mutually exclusive");
    static_assert(!W85_PIPE || (!OPT1 && !BIASFREE_4B && NW_CTA == 8 && !M_EQ_1 && (BITS == 4 || BITS == 5 || BITS == 8) &&
                                FUSED_REDUCE && HIP_M_CAP >= 2 && HIP_M_CAP <= 6),
                  "W85_PIPE requires !OPT1, !BIASFREE_4B, NW_CTA=8, BITS in {4,5,8}, FUSED_REDUCE, HIP_M_CAP in 2..6");
    static_assert(!W86_OPT || (!W85_PIPE && !BIASFREE_4B && !OPT1 && NW_CTA == 8 && !M_EQ_1 && !PREROT_IN && BITS == 4 &&
                               FUSED_REDUCE && HIP_M_CAP >= 2 &&
                               (HIP_M_CAP <= 6 || HIP_M_CAP == 8 || HIP_M_CAP == 12 || HIP_M_CAP == 16)),
                  "Invalid W86_OPT specialization");
    constexpr int BF_M = BIASFREE_4B ? HIP_M_CAP : 1;
    constexpr int SWIZ_M = (HIP_M_CAP == 3) ? 4 : ((HIP_M_CAP == 5) ? 6 : HIP_M_CAP);
    constexpr int W86_STRIDE_U32 = 4 * SWIZ_M * 2 + 4;
    extern __shared__ __align__(16) half s_x[]; // 16B-aligned for W86_OPT ds_load_b128!
    __shared__ float s_xsum_w[BF_M][NW_CTA];
    constexpr int TILE_U32 = exl3_tile_u32(BITS);
    const int g_cta = blockIdx.x;
    const int ks    = blockIdx.y;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int off_i = (NW_CTA == 8) ? args.blk128_off[i] : args.cta_off[i];
        if (i < args.count && g_cta >= off_i) p = i;
    }
    const int local_cta = g_cta - ((NW_CTA == 8) ? args.blk128_off[p] : args.cta_off[p]);
    const int warp_id   = threadIdx.x >> 5;
    const int lane_id   = threadIdx.x & 31;
    const int n_tile    = local_cta * NW_CTA + warp_id;
    const int n_tiles_p = args.out_n[p] >> 4;
    if (n_tile >= n_tiles_p) return;

    const int K              = args.K;
    const int k_blocks_total = K >> 7;
    const int kb_per         = k_blocks_total / k_grid;
    const int kb_start       = ks * kb_per;
    const int slice_K        = kb_per << 7;
    const int k_start        = kb_start << 3;
    const int n_kt_slice     = kb_per << 3;

    const int total_in_blks = (M_EQ_1 ? 1 : M) * kb_per;
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(exl3_as_global(args.trellis[p]));
    const size_t kt_stride_u32  = static_cast<size_t>(n_tiles_p) * TILE_U32;
    const uint32_t* tile_ptr    = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_p + n_tile) * TILE_U32;

#if defined(__HIP_PLATFORM_AMD__)
    Exl3HipPrefetch0<BITS> pre0{};
    uint32_t w86_p0 = 0u, w86_p1 = 0u, w86_p2 = 0u, w86_p3 = 0u;
    int w86_npre = 0;
#if EXL3_DEC_HAS_RAW_BUF
    uint32_t w86_voff_b = 0u, w86_step_b = 0u;
#endif
#endif

    if constexpr (W86_OPT) {
        // Division-free incremental (m, lkb) stepper + 1-deep pipelined (x, suh) loads +
        // W86_BT-tile raw_buffer_load_b32 prologue prefetch overlapped with final WHT-in butterfly & barrier.
        // Force warp-uniform SGPR scalars so LLVM emits s_cbranch_scc* (zero exec_lo save/restore).
        // Avoid [&]-capturing lambdas across branches so all values stay in SSA registers (0 B scratch).
        constexpr int W86_BT = (HIP_M_CAP <= 4) ? 4 : 2;
        uint32_t* s_swiz = reinterpret_cast<uint32_t*>(s_x);
        const half* suh_p = exl3_as_global(args.suh[p]);
        const int j  = lane_id & 3;
        const int t0 = (j & 1) << 1;
        const int h  = j >> 1;
        const int kt_in_kb = lane_id >> 2;
        const int col_off  = lane_id << 2;
#if defined(__HIP_DEVICE_COMPILE__)
        const int w86_wid    = __builtin_amdgcn_readfirstlane(warp_id);
        const int w86_kb_per = __builtin_amdgcn_readfirstlane(kb_per);
        const int w86_n_kt   = __builtin_amdgcn_readfirstlane(n_kt_slice);
#else
        const int w86_wid = warp_id, w86_kb_per = kb_per, w86_n_kt = n_kt_slice;
#endif
        int m = 0, lkb = w86_wid;
        while (m < M && lkb >= w86_kb_per) { lkb -= w86_kb_per; ++m; }

#if defined(__HIP_PLATFORM_AMD__) && EXL3_DEC_HAS_RAW_BUF
        const exl3_dec_buf_rsrc_t w86_rsrc = exl3_dec_make_rsrc(tile_ptr);
        w86_voff_b = static_cast<uint32_t>(lane_id) << 2;
        w86_step_b = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t)));
        w86_npre = (w86_n_kt >= W86_BT) ? W86_BT : ((w86_n_kt > 0) ? 1 : 0);
#endif
        if constexpr (HIP_M_CAP >= 8) {
            // Vector reads span entire row pairs, including the inactive tail.
            for (int row = M; row < HIP_M_CAP; ++row) {
                for (int i = threadIdx.x; i < n_kt_slice * 4; i += 256) {
                    const int off = (i / 4) * W86_STRIDE_U32 + hf::exl3_dot2_m16::wide_w86_offset(i & 3, row);
                    *reinterpret_cast<uint2*>(s_swiz + off) = make_uint2(0, 0);
                }
            }
        }
        if (m < M) {
            int g_col = ((kb_start + lkb) << 7) + col_off;
            float4 cur_xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K + g_col);
            uint2  cur_sv = __ldg(reinterpret_cast<const uint2*>(suh_p + g_col));
            for (;;) {
                int nlkb = lkb + NW_CTA, nm = m;
                while (nm < M && nlkb >= w86_kb_per) { nlkb -= w86_kb_per; ++nm; }
                const bool has_next = (nm < M);
                float4 nxt_xf{};
                uint2  nxt_sv{};
                if (has_next) {
                    const int ng_col = ((kb_start + nlkb) << 7) + col_off;
                    nxt_xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(nm) * K + ng_col);
                    nxt_sv = __ldg(reinterpret_cast<const uint2*>(suh_p + ng_col));
                } else {
#if defined(__HIP_PLATFORM_AMD__) && EXL3_DEC_HAS_RAW_BUF
                    // Issue cold DRAM weight tile burst AFTER final (x, suh) loads (FIFO vmcnt safety)
                    // and BEFORE final WHT-in butterfly + ds_store + s_barrier!
                    if constexpr (W86_BT == 4) {
                        if (w86_n_kt >= 4) {
                            const uint32_t s1 = w86_step_b;
                            const uint32_t s2 = s1 + w86_step_b;
                            const uint32_t s3 = s2 + w86_step_b;
                            w86_p0 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, 0u);
                            w86_p1 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, s1);
                            w86_p2 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, s2);
                            w86_p3 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, s3);
                        } else if (w86_n_kt > 0) {
                            w86_p0 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, 0u);
                        }
                    } else {
                        if (w86_n_kt >= 2) {
                            w86_p0 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, 0u);
                            w86_p1 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, w86_step_b);
                        } else if (w86_n_kt > 0) {
                            w86_p0 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, 0u);
                        }
                    }
#endif
                }
                const half2 s0 = *reinterpret_cast<const half2*>(&cur_sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&cur_sv.y);
                float v0 = cur_xf.x * __low2float(s0);
                float v1 = cur_xf.y * __high2float(s0);
                float v2 = cur_xf.z * __low2float(s1);
                float v3 = cur_xf.w * __high2float(s1);
                wht128_warp_f32(v0, v1, v2, v3, lane_id);
                const half2 o0 = __floats2half2_rn(v0, v1);
                const half2 o1 = __floats2half2_rn(v2, v3);
                const int kt_loc = (lkb << 3) + kt_in_kb;
                const size_t base0 = static_cast<size_t>(kt_loc) * W86_STRIDE_U32 +
                    static_cast<size_t>(HIP_M_CAP >= 8 ? hf::exl3_dot2_m16::wide_w86_offset(t0, m) : (t0 * SWIZ_M + m) * 2) + h;
                s_swiz[base0] = *reinterpret_cast<const uint32_t*>(&o0);
                s_swiz[base0 + (HIP_M_CAP >= 8 ? 4 : SWIZ_M * 2)] = *reinterpret_cast<const uint32_t*>(&o1);
                if (!has_next) break;
                m = nm; lkb = nlkb; cur_xf = nxt_xf; cur_sv = nxt_sv;
            }
        } else {
#if defined(__HIP_PLATFORM_AMD__) && EXL3_DEC_HAS_RAW_BUF
            if constexpr (W86_BT == 4) {
                if (w86_n_kt >= 4) {
                    const uint32_t s1 = w86_step_b;
                    const uint32_t s2 = s1 + w86_step_b;
                    const uint32_t s3 = s2 + w86_step_b;
                    w86_p0 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, 0u);
                    w86_p1 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, s1);
                    w86_p2 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, s2);
                    w86_p3 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, s3);
                } else if (w86_n_kt > 0) {
                    w86_p0 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, 0u);
                }
            } else {
                if (w86_n_kt >= 2) {
                    w86_p0 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, 0u);
                    w86_p1 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, w86_step_b);
                } else if (w86_n_kt > 0) {
                    w86_p0 = exl3_dec_buf_load_u32<NT>(w86_rsrc, w86_voff_b, 0u);
                }
            }
#endif
        }
#if defined(__HIP_PLATFORM_AMD__) && !EXL3_DEC_HAS_RAW_BUF
        if (w86_n_kt > 0) {
            w86_p0 = ld_weight<NT>(exl3_dec_to_sgpr_u32(tile_ptr) + static_cast<uint32_t>(lane_id));
            w86_npre = 1;
        }
#endif
    } else if constexpr (BIASFREE_4B) {
        float xsum_acc[BF_M];
        #pragma unroll
        for (int mm = 0; mm < BF_M; ++mm) xsum_acc[mm] = 0.0f;
        uint32_t* s_swiz = reinterpret_cast<uint32_t*>(s_x);
        for (int idx = warp_id; idx < total_in_blks; idx += NW_CTA) {
            const int m     = idx / kb_per;
            const int lkb   = idx - m * kb_per;
            const int g_col = ((kb_start + lkb) << 7) + (lane_id << 2);
            const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K + g_col);
            const uint2 sv  = __ldg(reinterpret_cast<const uint2*>(exl3_as_global(args.suh[p]) + g_col));
            const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
            float v0 = xf.x * __low2float(s0);
            float v1 = xf.y * __high2float(s0);
            float v2 = xf.z * __low2float(s1);
            float v3 = xf.w * __high2float(s1);
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            const half2 o0 = __floats2half2_rn(v0, v1);
            const half2 o1 = __floats2half2_rn(v2, v3);
            const uint32_t ox = *reinterpret_cast<const uint32_t*>(&o0);
            const uint32_t oy = *reinterpret_cast<const uint32_t*>(&o1);
            // Store swizzled [kt][tid_in_g][m][2] so dot2 loop reads 1-2x bank-conflict-free ds_load_b128.
            const int kt_loc = (lkb << 3) + (lane_id >> 2);
            const int j      = lane_id & 3;
            const int t0     = (j & 1) << 1;
            const int h      = j >> 1;
            const size_t base0 =
                ((static_cast<size_t>(kt_loc) * 4u + static_cast<size_t>(t0)) * SWIZ_M + static_cast<size_t>(m)) * 2u +
                static_cast<size_t>(h);
            s_swiz[base0] = ox;
            s_swiz[base0 + static_cast<size_t>(SWIZ_M) * 2u] = oy;
            // Sum the exact FP16 values stored in s_x for exact K_BIAS cancellation.
            float wsum = (__low2float(o0) + __high2float(o0)) + (__low2float(o1) + __high2float(o1));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
            if (lane_id == 0) {
                #pragma unroll
                for (int mm = 0; mm < BF_M; ++mm) {
                    if (m == mm) xsum_acc[mm] += wsum;
                }
            }
        }
        if (lane_id == 0) {
            #pragma unroll
            for (int mm = 0; mm < BF_M; ++mm) s_xsum_w[mm][warp_id] = xsum_acc[mm];
        }
    } else if constexpr (!PREROT_IN) {
        for (int idx = warp_id; idx < total_in_blks; idx += NW_CTA) {
            const int m     = M_EQ_1 ? 0 : (idx / kb_per);
            const int lkb   = M_EQ_1 ? idx : (idx - m * kb_per);
            const int g_col = ((kb_start + lkb) << 7) + (lane_id << 2);
            const int l_col = (lkb << 7) + (lane_id << 2);
            const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K + g_col);
            const uint2 sv  = __ldg(reinterpret_cast<const uint2*>(exl3_as_global(args.suh[p]) + g_col));
            const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
            float v0 = xf.x * __low2float(s0);
            float v1 = xf.y * __high2float(s0);
            float v2 = xf.z * __low2float(s1);
            float v3 = xf.w * __high2float(s1);
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            uint2 ov;
            const half2 o0 = __floats2half2_rn(v0, v1);
            const half2 o1 = __floats2half2_rn(v2, v3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(s_x + static_cast<size_t>(m) * slice_K + l_col) = ov;
        }
    } else {
        const half* x_rot_p = reinterpret_cast<const half*>(x_f32) + static_cast<size_t>(p) * (M_EQ_1 ? 1 : M) * K;
        for (int idx = warp_id; idx < total_in_blks; idx += NW_CTA) {
            const int m     = M_EQ_1 ? 0 : (idx / kb_per);
            const int lkb   = M_EQ_1 ? idx : (idx - m * kb_per);
            const int g_col = ((kb_start + lkb) << 7) + (lane_id << 2);
            const int l_col = (lkb << 7) + (lane_id << 2);
            *reinterpret_cast<uint2*>(s_x + static_cast<size_t>(m) * slice_K + l_col) =
                __ldg(reinterpret_cast<const uint2*>(x_rot_p + static_cast<size_t>(m) * K + g_col));
        }
    }

    Dq5LaneMeta m5(lane_id);
    Dq6LaneMeta m6(lane_id);
#if defined(__HIP_PLATFORM_AMD__)
    if constexpr (!W86_OPT && (M_EQ_1 || HIP_M_CAP > 0)) {
        if (n_kt_slice > 0) pre0 = exl3_hip_prefetch_tile0<BITS, NT>(tile_ptr, lane_id, m5, m6);
    }
#endif
    exl3_lds_sync();

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0   = tid_in_g * 2;
    const int part_col_tile = args.n_off[p] + (n_tile << 4);

    if constexpr (M_EQ_1) {
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(s_x + k_off0);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
        Exl3HipLoops::exl3_hip_dot2_m1_loop_pre<BITS, NT, true>(
            tile_ptr, kt_stride_u32, x_ptr0, 0, n_kt_slice, lane_id, m5, m6, pre0, d0, d2);
        (void)d1; (void)d3;
#else
        const bool valid_b = (group_id == 0);
        for (int kt = 0; kt < n_kt_slice; ++kt) {
            uint32_t a0, a1, a2, a3;
            if constexpr (BITS == 6) dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
            else if constexpr (BITS == 4) dq8_mul1_4bit_reg_mma_a(ld_weight<NT>(tile_ptr + lane_id), lane_id, a0, a1, a2, a3);
            else dq8_mul1_bits_mma_a<BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
            const uint32_t b0 = valid_b ? x_ptr0[0] : 0u;
            const uint32_t b1 = valid_b ? x_ptr0[4] : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
#endif
        if (tid_in_g == 0) {
            float* dst_ks = partials + static_cast<size_t>(ks) * args.total_N + part_col_tile;
            dst_ks[group_id]     = d0;
            dst_ks[group_id + 8] = d2;
        }
    } else {
#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (HIP_M_CAP > 0) {
            const uint32_t* x_base_u32 = reinterpret_cast<const uint32_t*>(s_x + k_off0);
            float rd0[HIP_M_CAP], rd2[HIP_M_CAP];
            #pragma unroll
            for (int r = 0; r < HIP_M_CAP; ++r) { rd0[r] = 0.0f; rd2[r] = 0.0f; }
            if constexpr (W86_OPT) {
                if (n_kt_slice > 0) {
                    if constexpr (HIP_M_CAP >= 8) {
                        const uint32_t* cur = reinterpret_cast<const uint32_t*>(s_x) + tid_in_g * 4;
                        auto load = [&](int dt) { return cur + dt * W86_STRIDE_U32; };
                        auto advance = [&](int dt) { cur += dt * W86_STRIDE_U32; };
                        auto accumulate = [&](const uint32_t* x, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
                            #pragma unroll
                            for (int r = 0; r < HIP_M_CAP; r += 4) {
                                // Baseline W64-CliffB chunk-4 order: load two row-pair
                                // uint4s, then accumulate rows r..r+3 in ascending order.
                                const uint4 v01 = *reinterpret_cast<const uint4*>(x + (r / 2) * 16);
                                const uint4 v23 = *reinterpret_cast<const uint4*>(x + (r / 2 + 1) * 16);
                                const uint32_t b0[4] = {v01.x, v01.z, v23.x, v23.z};
                                const uint32_t b1[4] = {v01.y, v01.w, v23.y, v23.w};
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    rd0[r + i] = dot2_f16_acc(a0, b0[i], dot2_f16_acc(a2, b1[i], rd0[r + i]));
                                    rd2[r + i] = dot2_f16_acc(a1, b0[i], dot2_f16_acc(a3, b1[i], rd2[r + i]));
                                }
                            }
                        };
                        exl3_multi_k4_w86_pp<NT, 2>(
#if EXL3_DEC_HAS_RAW_BUF
                            exl3_dec_make_rsrc(tile_ptr), w86_voff_b, w86_step_b,
#else
                            tile_ptr, kt_stride_u32,
#endif
                            n_kt_slice, lane_id, w86_p0, w86_p1, w86_p2, w86_p3, w86_npre,
                            load, accumulate, advance);
                    } else {
                    const uint32_t* x_swiz_cur =
                        reinterpret_cast<const uint32_t*>(s_x) + static_cast<size_t>(tid_in_g) * (SWIZ_M * 2);
                    struct W86XTile { uint4 a; uint4 b; uint4 c; };
                    auto load_x_w86 = [&](int dt) __attribute__((always_inline)) -> W86XTile {
                        const uint32_t* p = x_swiz_cur + static_cast<size_t>(dt) * W86_STRIDE_U32;
                        W86XTile x{};
                        x.a = *reinterpret_cast<const uint4*>(p);
                        if constexpr (HIP_M_CAP == 3) {
                            const uint2 v2 = *reinterpret_cast<const uint2*>(p + 4);
                            x.b = make_uint4(v2.x, v2.y, 0u, 0u);
                        } else if constexpr (HIP_M_CAP == 4) {
                            x.b = *reinterpret_cast<const uint4*>(p + 4);
                        } else if constexpr (HIP_M_CAP == 5) {
                            x.b = *reinterpret_cast<const uint4*>(p + 4);
                            const uint2 v4 = *reinterpret_cast<const uint2*>(p + 8);
                            x.c = make_uint4(v4.x, v4.y, 0u, 0u);
                        } else if constexpr (HIP_M_CAP == 6) {
                            x.b = *reinterpret_cast<const uint4*>(p + 4);
                            x.c = *reinterpret_cast<const uint4*>(p + 8);
                        }
                        return x;
                    };
                    auto acc_x_w86 = [&](const W86XTile& xv, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) __attribute__((always_inline)) {
                        rd0[0] = dot2_f16_acc(a0, xv.a.x, dot2_f16_acc(a2, xv.a.y, rd0[0]));
                        rd2[0] = dot2_f16_acc(a1, xv.a.x, dot2_f16_acc(a3, xv.a.y, rd2[0]));
                        rd0[1] = dot2_f16_acc(a0, xv.a.z, dot2_f16_acc(a2, xv.a.w, rd0[1]));
                        rd2[1] = dot2_f16_acc(a1, xv.a.z, dot2_f16_acc(a3, xv.a.w, rd2[1]));
                        if constexpr (HIP_M_CAP >= 3) {
                            rd0[2] = dot2_f16_acc(a0, xv.b.x, dot2_f16_acc(a2, xv.b.y, rd0[2]));
                            rd2[2] = dot2_f16_acc(a1, xv.b.x, dot2_f16_acc(a3, xv.b.y, rd2[2]));
                        }
                        if constexpr (HIP_M_CAP >= 4) {
                            rd0[3] = dot2_f16_acc(a0, xv.b.z, dot2_f16_acc(a2, xv.b.w, rd0[3]));
                            rd2[3] = dot2_f16_acc(a1, xv.b.z, dot2_f16_acc(a3, xv.b.w, rd2[3]));
                        }
                        if constexpr (HIP_M_CAP >= 5) {
                            rd0[4] = dot2_f16_acc(a0, xv.c.x, dot2_f16_acc(a2, xv.c.y, rd0[4]));
                            rd2[4] = dot2_f16_acc(a1, xv.c.x, dot2_f16_acc(a3, xv.c.y, rd2[4]));
                        }
                        if constexpr (HIP_M_CAP >= 6) {
                            rd0[5] = dot2_f16_acc(a0, xv.c.z, dot2_f16_acc(a2, xv.c.w, rd0[5]));
                            rd2[5] = dot2_f16_acc(a1, xv.c.z, dot2_f16_acc(a3, xv.c.w, rd2[5]));
                        }
                    };
                    auto adv_x_w86 = [&](int dt) __attribute__((always_inline)) {
                        x_swiz_cur += static_cast<size_t>(dt) * W86_STRIDE_U32;
                    };
                    // 4-tile zero-sched_barrier ping-pong for M=2..4; 2-tile for M=5..6 (holds <= 96 VGPR = 16 w/SIMD).
#if EXL3_DEC_HAS_RAW_BUF
                    const exl3_dec_buf_rsrc_t w86_rsrc_k = exl3_dec_make_rsrc(tile_ptr);
#endif
                    exl3_multi_k4_w86_pp<NT, (HIP_M_CAP <= 4) ? 4 : 2>(
#if EXL3_DEC_HAS_RAW_BUF
                        w86_rsrc_k, w86_voff_b, w86_step_b,
#else
                        tile_ptr, kt_stride_u32,
#endif
                        n_kt_slice, lane_id, w86_p0, w86_p1, w86_p2, w86_p3, w86_npre,
                        load_x_w86, acc_x_w86, adv_x_w86);
                    }
                    #pragma unroll
                    for (int r = 0; r < HIP_M_CAP; ++r) {
                        if (r < M) {
                            rd0[r] += __shfl_xor(rd0[r], 1, 32); rd0[r] += __shfl_xor(rd0[r], 2, 32);
                            rd2[r] += __shfl_xor(rd2[r], 1, 32); rd2[r] += __shfl_xor(rd2[r], 2, 32);
                        }
                    }
                }
            } else if constexpr (BIASFREE_4B) {
                if (n_kt_slice > 0) {
                    const uint32_t* x_swiz_cur =
                        reinterpret_cast<const uint32_t*>(s_x) + static_cast<size_t>(tid_in_g) * (SWIZ_M * 2);
                    constexpr size_t kSwizStep = static_cast<size_t>(4 * SWIZ_M * 2);
                    auto acc_tile_bf = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
                        const uint4 v01 = *reinterpret_cast<const uint4*>(x_swiz_cur);
                        if constexpr (HIP_M_CAP == 2) {
                            x_swiz_cur += kSwizStep;
                            rd0[0] = dot2_f16_acc(a0, v01.x, dot2_f16_acc(a2, v01.y, rd0[0]));
                            rd2[0] = dot2_f16_acc(a1, v01.x, dot2_f16_acc(a3, v01.y, rd2[0]));
                            rd0[1] = dot2_f16_acc(a0, v01.z, dot2_f16_acc(a2, v01.w, rd0[1]));
                            rd2[1] = dot2_f16_acc(a1, v01.z, dot2_f16_acc(a3, v01.w, rd2[1]));
                        } else if constexpr (HIP_M_CAP == 3) {
                            const uint2 v2 = *reinterpret_cast<const uint2*>(x_swiz_cur + 4);
                            x_swiz_cur += kSwizStep;
                            rd0[0] = dot2_f16_acc(a0, v01.x, dot2_f16_acc(a2, v01.y, rd0[0]));
                            rd2[0] = dot2_f16_acc(a1, v01.x, dot2_f16_acc(a3, v01.y, rd2[0]));
                            rd0[1] = dot2_f16_acc(a0, v01.z, dot2_f16_acc(a2, v01.w, rd0[1]));
                            rd2[1] = dot2_f16_acc(a1, v01.z, dot2_f16_acc(a3, v01.w, rd2[1]));
                            rd0[2] = dot2_f16_acc(a0, v2.x, dot2_f16_acc(a2, v2.y, rd0[2]));
                            rd2[2] = dot2_f16_acc(a1, v2.x, dot2_f16_acc(a3, v2.y, rd2[2]));
                        } else if constexpr (HIP_M_CAP == 4) {
                            const uint4 v23 = *reinterpret_cast<const uint4*>(x_swiz_cur + 4);
                            x_swiz_cur += kSwizStep;
                            rd0[0] = dot2_f16_acc(a0, v01.x, dot2_f16_acc(a2, v01.y, rd0[0]));
                            rd2[0] = dot2_f16_acc(a1, v01.x, dot2_f16_acc(a3, v01.y, rd2[0]));
                            rd0[1] = dot2_f16_acc(a0, v01.z, dot2_f16_acc(a2, v01.w, rd0[1]));
                            rd2[1] = dot2_f16_acc(a1, v01.z, dot2_f16_acc(a3, v01.w, rd2[1]));
                            rd0[2] = dot2_f16_acc(a0, v23.x, dot2_f16_acc(a2, v23.y, rd0[2]));
                            rd2[2] = dot2_f16_acc(a1, v23.x, dot2_f16_acc(a3, v23.y, rd2[2]));
                            rd0[3] = dot2_f16_acc(a0, v23.z, dot2_f16_acc(a2, v23.w, rd0[3]));
                            rd2[3] = dot2_f16_acc(a1, v23.z, dot2_f16_acc(a3, v23.w, rd2[3]));
                        } else if constexpr (HIP_M_CAP == 5) {
                            const uint4 v23 = *reinterpret_cast<const uint4*>(x_swiz_cur + 4);
                            const uint2 v4  = *reinterpret_cast<const uint2*>(x_swiz_cur + 8);
                            x_swiz_cur += kSwizStep;
                            rd0[0] = dot2_f16_acc(a0, v01.x, dot2_f16_acc(a2, v01.y, rd0[0]));
                            rd2[0] = dot2_f16_acc(a1, v01.x, dot2_f16_acc(a3, v01.y, rd2[0]));
                            rd0[1] = dot2_f16_acc(a0, v01.z, dot2_f16_acc(a2, v01.w, rd0[1]));
                            rd2[1] = dot2_f16_acc(a1, v01.z, dot2_f16_acc(a3, v01.w, rd2[1]));
                            rd0[2] = dot2_f16_acc(a0, v23.x, dot2_f16_acc(a2, v23.y, rd0[2]));
                            rd2[2] = dot2_f16_acc(a1, v23.x, dot2_f16_acc(a3, v23.y, rd2[2]));
                            rd0[3] = dot2_f16_acc(a0, v23.z, dot2_f16_acc(a2, v23.w, rd0[3]));
                            rd2[3] = dot2_f16_acc(a1, v23.z, dot2_f16_acc(a3, v23.w, rd2[3]));
                            rd0[4] = dot2_f16_acc(a0, v4.x,  dot2_f16_acc(a2, v4.y,  rd0[4]));
                            rd2[4] = dot2_f16_acc(a1, v4.x,  dot2_f16_acc(a3, v4.y,  rd2[4]));
                        } else {
                            const uint4 v23 = *reinterpret_cast<const uint4*>(x_swiz_cur + 4);
                            const uint4 v45 = *reinterpret_cast<const uint4*>(x_swiz_cur + 8);
                            x_swiz_cur += kSwizStep;
                            rd0[0] = dot2_f16_acc(a0, v01.x, dot2_f16_acc(a2, v01.y, rd0[0]));
                            rd2[0] = dot2_f16_acc(a1, v01.x, dot2_f16_acc(a3, v01.y, rd2[0]));
                            rd0[1] = dot2_f16_acc(a0, v01.z, dot2_f16_acc(a2, v01.w, rd0[1]));
                            rd2[1] = dot2_f16_acc(a1, v01.z, dot2_f16_acc(a3, v01.w, rd2[1]));
                            rd0[2] = dot2_f16_acc(a0, v23.x, dot2_f16_acc(a2, v23.y, rd0[2]));
                            rd2[2] = dot2_f16_acc(a1, v23.x, dot2_f16_acc(a3, v23.y, rd2[2]));
                            rd0[3] = dot2_f16_acc(a0, v23.z, dot2_f16_acc(a2, v23.w, rd0[3]));
                            rd2[3] = dot2_f16_acc(a1, v23.z, dot2_f16_acc(a3, v23.w, rd2[3]));
                            rd0[4] = dot2_f16_acc(a0, v45.x, dot2_f16_acc(a2, v45.y, rd0[4]));
                            rd2[4] = dot2_f16_acc(a1, v45.x, dot2_f16_acc(a3, v45.y, rd2[4]));
                            rd0[5] = dot2_f16_acc(a0, v45.z, dot2_f16_acc(a2, v45.w, rd0[5]));
                            rd2[5] = dot2_f16_acc(a1, v45.z, dot2_f16_acc(a3, v45.w, rd2[5]));
                        }
                    };
                    // BATCH_TILES=2 across M=2..4 eliminates M=3 s_waitcnt=113 cliff and holds vgpr <= 96.
                    exl3_multi_k4_bf_pp<NT, 2>(
                        tile_ptr, kt_stride_u32, 0, n_kt_slice, lane_id, pre0, acc_tile_bf);
                    #pragma unroll
                    for (int r = 0; r < HIP_M_CAP; ++r) {
                        if (r < M) {
                            rd0[r] += __shfl_xor(rd0[r], 1, 32); rd0[r] += __shfl_xor(rd0[r], 2, 32);
                            rd2[r] += __shfl_xor(rd2[r], 1, 32); rd2[r] += __shfl_xor(rd2[r], 2, 32);
                        }
                    }
                }
            } else if constexpr (!OPT1 && !W85_PIPE && BITS == 4 && HIP_M_CAP == 3) {
                // W71-2B + W74: 2-tile K4 ping-pong keeps M=3 <= 96 VGPRs and fixes the 4-tile
                // s_waitcnt=113 cliff (49.1 -> ~42 us) on both PREROT_IN and standard paths.
                if (n_kt_slice > 0) {
                    const uint32_t* x_cur = x_base_u32;
                    const uint32_t row_stride_u32 = static_cast<uint32_t>(slice_K >> 1);
                    uint32_t row_off[3];
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        row_off[r] = (r < M) ? (static_cast<uint32_t>(r) * row_stride_u32) : 0u;
                    }
                    auto acc_tile = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
                        uint32_t b0[3], b1[3];
                        #pragma unroll
                        for (int r = 0; r < 3; ++r) {
                            const uint32_t* xr = x_cur + row_off[r];
                            b0[r] = xr[0];
                            b1[r] = xr[4];
                        }
                        x_cur += 8;
                        #pragma unroll
                        for (int r = 0; r < 3; ++r) {
                            rd0[r] = dot2_f16_acc(a0, b0[r], dot2_f16_acc(a2, b1[r], rd0[r]));
                            rd2[r] = dot2_f16_acc(a1, b0[r], dot2_f16_acc(a3, b1[r], rd2[r]));
                        }
                    };
                    Exl3HipLoops::exl3_hip_run_k4_pp<NT, 2>(
                        tile_ptr, kt_stride_u32, 0, n_kt_slice, lane_id, pre0, acc_tile);
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        if (r < M) {
                            rd0[r] += __shfl_xor(rd0[r], 1, 32); rd0[r] += __shfl_xor(rd0[r], 2, 32);
                            rd2[r] += __shfl_xor(rd2[r], 1, 32); rd2[r] += __shfl_xor(rd2[r], 2, 32);
                        }
                    }
                }
            } else {
                if constexpr (OPT1) {
                    Exl3HipLoopsOpt1::exl3_hip_dot2_mcap_loop_pre<BITS, NT, true, HIP_M_CAP>(
                        tile_ptr, kt_stride_u32, x_base_u32, static_cast<size_t>(slice_K >> 1),
                        M, 0, n_kt_slice, lane_id, m5, pre0, rd0, rd2);
                } else if constexpr (W85_PIPE) {
                    Exl3HipLoopsW85::exl3_hip_dot2_mcap_loop_pre<BITS, NT, true, HIP_M_CAP>(
                        tile_ptr, kt_stride_u32, x_base_u32, static_cast<size_t>(slice_K >> 1),
                        M, 0, n_kt_slice, lane_id, m5, pre0, rd0, rd2);
                } else {
                    Exl3HipLoops::exl3_hip_dot2_mcap_loop_pre<BITS, NT, true, HIP_M_CAP>(
                        tile_ptr, kt_stride_u32, x_base_u32, static_cast<size_t>(slice_K >> 1),
                        M, 0, n_kt_slice, lane_id, m5, m6, pre0, rd0, rd2);
                }
            }
            if (tid_in_g == 0) {
                float* dst_ks = partials + static_cast<size_t>(ks) * M * args.total_N + part_col_tile;
                #pragma unroll
                for (int r = 0; r < HIP_M_CAP; ++r) {
                    if (r < M) {
                        dst_ks[static_cast<size_t>(r) * args.total_N + group_id]     = rd0[r];
                        dst_ks[static_cast<size_t>(r) * args.total_N + group_id + 8] = rd2[r];
                    }
                }
            }
        } else
#endif
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        {
#if defined(NEFON_HIP_WMMA_GFX11)
            __shared__ uint32_t s_w[NW_CTA][(BITS == 4) ? 4 : 2][16][12];
#endif
            const int wcol = lane_id & 15;
            const int whi  = lane_id >> 4;
            const bool valid_w = (wcol < M);
            const half* x_wptr = valid_w ? (s_x + static_cast<size_t>(wcol) * slice_K) : nullptr;
            wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            Exl3HipLoops::exl3_hip_wmma_m2p_loop<BITS, NT>(
                tile_ptr, kt_stride_u32, x_wptr, valid_w, whi, n_kt_slice, lane_id, m5, m6,
#if defined(NEFON_HIP_WMMA_GFX11)
                s_w[warp_id],
#endif
                wacc);
            if (valid_w) {
                float* dst_ks = partials + (static_cast<size_t>(ks) * M + wcol) * args.total_N + part_col_tile;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst_ks[wmma_acc_row(j, whi)] = wacc[j];
            }
        }
#else
        {
            const bool valid_b = (group_id < M);
            const half* x_tok = valid_b ? (s_x + static_cast<size_t>(group_id) * slice_K) : s_x;
            const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + k_off0);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int kt = 0; kt < n_kt_slice; ++kt) {
                uint32_t a0, a1, a2, a3;
                if constexpr (BITS == 6) dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
                else if constexpr (BITS == 4) dq8_mul1_4bit_reg_mma_a(ld_weight<NT>(tile_ptr + lane_id), lane_id, a0, a1, a2, a3);
                else dq8_mul1_bits_mma_a<BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
                const uint32_t b0 = valid_b ? x_ptr0[0] : 0u;
                const uint32_t b1 = valid_b ? x_ptr0[4] : 0u;
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                tile_ptr += kt_stride_u32;
                x_ptr0   += 8;
            }
            const int m0 = tid_in_g * 2;
            const int m1 = m0 + 1;
            float* dst_ks = partials + static_cast<size_t>(ks) * M * args.total_N + part_col_tile;
            if (m0 < M) { dst_ks[static_cast<size_t>(m0) * args.total_N + group_id] = d0; dst_ks[static_cast<size_t>(m0) * args.total_N + group_id + 8] = d2; }
            if (m1 < M) { dst_ks[static_cast<size_t>(m1) * args.total_N + group_id] = d1; dst_ks[static_cast<size_t>(m1) * args.total_N + group_id + 8] = d3; }
        }
#endif
    }

    if constexpr (!FUSED_REDUCE) {
        return;
    } else {
        if constexpr (W86_OPT) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
            // Drain all waves' global partial stores to GL2 (vscnt==0) and synchronize LDS
            // without emitting buffer_gl0_inv on non-winning CTAs (75% @ k_grid=4, 87.5% @ k_grid=8).
            // Winning CTA executes exl3_epilogue_acquire_fence() (GL1+GL0 inv) after `if (!s_is_last) return;`.
            asm volatile("s_waitcnt_vscnt null, 0x0\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
            __syncthreads();
#endif
        } else {
            __syncthreads();
        }
        __shared__ int s_is_last;
        if (k_grid == 1) {
            if (threadIdx.x == 0) s_is_last = 1;
        } else if (threadIdx.x == 0) {
            if constexpr (BIASFREE_4B) {
                float* xsum_dst = partials + static_cast<size_t>(k_grid) * M * args.total_N +
                                  (static_cast<size_t>(g_cta) * k_grid + ks) * M;
                #pragma unroll
                for (int mm = 0; mm < BF_M; ++mm) {
                    if (mm < M) {
                        float xs = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < NW_CTA; ++w) xs += s_xsum_w[mm][w];
                        xsum_dst[mm] = xs;
                    }
                }
            }
            if constexpr (W86_OPT) {
                s_is_last = exl3_splitk_arrive_last_rel(g_cta, k_grid, done_bank);
            } else {
                s_is_last = exl3_splitk_arrive_last(g_cta, k_grid, done_bank);
            }
        }
        exl3_lds_sync();
        if (!s_is_last) return;
        exl3_epilogue_acquire_fence();

        const int local_col = (local_cta << 7) + (lane_id << 2);
        const int part_col  = args.n_off[p] + local_col;
        const size_t ks_stride = static_cast<size_t>(M) * args.total_N;
        const int row_stride = (args.y_row_stride[p] > 0) ? args.y_row_stride[p] : args.out_n[p];
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(exl3_as_global(args.svh[p]) + local_col));

#if defined(__HIP_PLATFORM_AMD__)
        // W86 uses the baseline grouped quartets and scalar tail below.
        if constexpr (W86_OPT) {
#if defined(__HIP_DEVICE_COMPILE__)
            const int w86_epi_wid = __builtin_amdgcn_readfirstlane(warp_id);
#else
            const int w86_epi_wid = warp_id;
#endif
            for (int m = w86_epi_wid; m < M; m += NW_CTA) {
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                const float* pp_row = partials + static_cast<size_t>(m) * args.total_N + (args.n_off[p] + (local_cta << 7));
                // in_order=true keeps exact sequential 0..k_grid-1 accumulation (0-ULP vs baseline).
                exl3_accum_partials_range<true>(pp_row, static_cast<uint32_t>(lane_id) << 4, ks_stride, 0, k_grid, true, v0, v1, v2, v3);
                wht128_warp_f32(v0, v1, v2, v3, lane_id);
                const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                v0 *= __low2float(s0); v1 *= __high2float(s0); v2 *= __low2float(s1); v3 *= __high2float(s1);
                const size_t out_base = static_cast<size_t>(m) * row_stride + local_col;
                if (args.y_f32[p] != nullptr) {
                    *reinterpret_cast<float4*>(args.y_f32[p] + out_base) = make_float4(v0, v1, v2, v3);
                }
                if (args.y_f16[p] != nullptr) {
                    uint2 o;
                    const half2 h0 = __floats2half2_rn(v0, v1);
                    const half2 h1 = __floats2half2_rn(v2, v3);
                    o.x = *reinterpret_cast<const uint32_t*>(&h0);
                    o.y = *reinterpret_cast<const uint32_t*>(&h1);
                    *reinterpret_cast<uint2*>(args.y_f16[p] + out_base) = o;
                }
            }
            return;
        }
#endif
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float sf0 = __low2float(s0), sf1 = __high2float(s0), sf2 = __low2float(s1), sf3 = __high2float(s1);

#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (OPT1) {
            static_assert(NW_CTA == 8 && HIP_M_CAP >= 2 && HIP_M_CAP <= 6 && !BIASFREE_4B);
            const bool use_8warp = (k_grid >= 4) && ((args.out_n[p] & 127) == 0);
            const int k_half = static_cast<int>(lora_rows::same(static_cast<uint32_t>(warp_id >> 2)));
            const int k_mid = (k_grid == 4) ? 2 : (((k_grid >> 1) + 2) & ~3);
            constexpr int M_PASSES = (HIP_M_CAP <= 4) ? 1 : 2;
            #pragma unroll
            for (int mp = 0; mp < M_PASSES; ++mp) {
                const int m_base = mp * 4;
                if constexpr (M_PASSES > 1) {
                    if (m_base >= M) break;
                }
                const int m_loc = static_cast<int>(lora_rows::same(static_cast<uint32_t>(warp_id & 3)));
                const int m = m_base + m_loc;
                const bool active_sum = (m < M) && (use_8warp || (k_half == 0));

                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                if (active_sum) {
                    const float* pp_row = partials + static_cast<size_t>(m) * args.total_N + (args.n_off[p] + (local_cta << 7));
                    const int ks_lo = (use_8warp && k_half != 0) ? k_mid : 0;
                    const int ks_hi = (use_8warp && k_half == 0) ? k_mid : k_grid;
                    exl3_accum_partials_range<false>(pp_row, static_cast<uint32_t>(lane_id) << 4, ks_stride, ks_lo, ks_hi, false, v0, v1, v2, v3);
                }
                if (use_8warp) {
                    float* s_epi = reinterpret_cast<float*>(s_x);
                    if (k_half != 0 && m < M) {
                        *reinterpret_cast<float4*>(s_epi + static_cast<size_t>(m_loc) * 128 + (lane_id << 2)) =
                            make_float4(v0, v1, v2, v3);
                    }
                    exl3_lds_sync();
                    if (k_half == 0 && m < M) {
                        const float4 hi = *reinterpret_cast<const float4*>(s_epi + static_cast<size_t>(m_loc) * 128 + (lane_id << 2));
                        v0 += hi.x; v1 += hi.y; v2 += hi.z; v3 += hi.w;
                    }
                }
                if (k_half == 0 && m < M) {
                    wht128_warp_f32(v0, v1, v2, v3, lane_id);
                    v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
                    const size_t out_base = static_cast<size_t>(m) * row_stride + local_col;
                    if (args.y_f32[p] != nullptr) {
                        *reinterpret_cast<float4*>(args.y_f32[p] + out_base) = make_float4(v0, v1, v2, v3);
                    }
                    if (args.y_f16[p] != nullptr) {
                        uint2 o;
                        const half2 h0 = __floats2half2_rn(v0, v1);
                        const half2 h1 = __floats2half2_rn(v2, v3);
                        o.x = *reinterpret_cast<const uint32_t*>(&h0);
                        o.y = *reinterpret_cast<const uint32_t*>(&h1);
                        *reinterpret_cast<uint2*>(args.y_f16[p] + out_base) = o;
                    }
                }
                if constexpr (M_PASSES > 1) {
                    if (use_8warp && mp + 1 < M_PASSES && m_base + 4 < M) exl3_lds_sync();
                }
            }
        } else
#endif
        for (int m = warp_id; m < M; m += NW_CTA) {
            const size_t part_base = static_cast<size_t>(m) * args.total_N + part_col;
            const float* pp = partials + part_base;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
            if constexpr (W85_PIPE) {
                const float* pp_row = partials + static_cast<size_t>(m) * args.total_N + (args.n_off[p] + (local_cta << 7));
                exl3_accum_partials_pipe_f4<false>(pp_row, static_cast<uint32_t>(lane_id) << 4, ks_stride, k_grid, false, v0, v1, v2, v3);
                (void)pp;
            } else
#endif
            {
            int k = 0;
            for (; k + 3 < k_grid; k += 4) {
                const float4 p0v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 0) * ks_stride);
                const float4 p1v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 1) * ks_stride);
                const float4 p2v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 2) * ks_stride);
                const float4 p3v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 3) * ks_stride);
                v0 += (p0v.x + p1v.x) + (p2v.x + p3v.x);
                v1 += (p0v.y + p1v.y) + (p2v.y + p3v.y);
                v2 += (p0v.z + p1v.z) + (p2v.z + p3v.z);
                v3 += (p0v.w + p1v.w) + (p2v.w + p3v.w);
            }
            for (; k < k_grid; ++k) {
                const float4 pv = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k) * ks_stride);
                v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
            }
            }
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            if constexpr (BIASFREE_4B) {
                v0 *= EXL3_MUL1_KINV_F32;
                v1 *= EXL3_MUL1_KINV_F32;
                v2 *= EXL3_MUL1_KINV_F32;
                v3 *= EXL3_MUL1_KINV_F32;
                if (lane_id == 0) {
                    float xsum_tot = 0.0f;
                    if (k_grid == 1) {
                        #pragma unroll
                        for (int w = 0; w < NW_CTA; ++w) xsum_tot += s_xsum_w[m][w];
                    } else {
                        const float* xsum_base = partials + static_cast<size_t>(k_grid) * M * args.total_N +
                                                 static_cast<size_t>(g_cta) * k_grid * M + m;
                        for (int k = 0; k < k_grid; ++k) {
                            xsum_tot += exl3_ld_coh_f32(xsum_base + static_cast<size_t>(k) * M);
                        }
                    }
                    v0 = col0_wht_bias_compensation_scaled(v0, xsum_tot * WHT128_RSCALE);
                }
            }
            v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
            const size_t out_base = static_cast<size_t>(m) * row_stride + local_col;
            if (args.y_f32[p] != nullptr) {
                *reinterpret_cast<float4*>(args.y_f32[p] + out_base) = make_float4(v0, v1, v2, v3);
            }
            if (args.y_f16[p] != nullptr) {
                uint2 o;
                const half2 h0 = __floats2half2_rn(v0, v1);
                const half2 h1 = __floats2half2_rn(v2, v3);
                o.x = *reinterpret_cast<const uint32_t*>(&h0);
                o.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(args.y_f16[p] + out_base) = o;
            }
        }
    }
}

// Shared-x fused multi-projection WHT-128 for prefill (M > 8):
// Reads x_f32 [M, K] ONCE from HBM into registers and produces up to 4 rotated FP16 views
// (each with its own suh[p]) in a single kernel launch (eliminates 4x f32_to_f16 + 4x wht128_in!).
__global__ __launch_bounds__(256)
void wht128_in_multi_f32_shared_x_kernel(
    const float* __restrict__ x_f32,
    Exl3MultiKernelArgs args,
    half* __restrict__ x_rot_all,
    int M,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int k_blocks = args.K >> 7;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= M * k_blocks) return;

    const int m = warp_global / k_blocks;
    const int kb = warp_global - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const float4 xv = __ldg(reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * args.K + col));
    const size_t proj_stride = static_cast<size_t>(M) * static_cast<size_t>(args.K);
    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(args.K) + static_cast<size_t>(col);

    for (int p = 0; p < args.count; ++p) {
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(exl3_as_global(args.suh[p]) + col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        float v0 = xv.x * __low2float(s0);
        float v1 = xv.y * __high2float(s0);
        float v2 = xv.z * __low2float(s1);
        float v3 = xv.w * __high2float(s1);
        wht128_warp_f32(v0, v1, v2, v3, lane);

        // Coalesced 16-byte store per lane pair (2k, 2k+1): the even lane writes both halves.
        // row_off is a multiple of 8 halfs on even lanes, so the uint4 store is 16-byte aligned.
        const half2 o0 = __floats2half2_rn(v0, v1);
        const half2 o1 = __floats2half2_rn(v2, v3);
        const uint32_t px = *reinterpret_cast<const uint32_t*>(&o0);
        const uint32_t py = *reinterpret_cast<const uint32_t*>(&o1);
        const uint32_t qx = __shfl_xor_sync(0xFFFFFFFFu, px, 1);
        const uint32_t qy = __shfl_xor_sync(0xFFFFFFFFu, py, 1);
        if ((lane & 1) == 0) {
            *reinterpret_cast<uint4*>(x_rot_all + static_cast<size_t>(p) * proj_stride + row_off) =
                make_uint4(px, py, qx, qy);
        }
    }
}

// ============================================================================
// W37-3 (Prefill Fusion B): Shared-x Multi-Output WHT-128 -> Symmetric INT8
// Reads x_f32 [M, K] ONCE from HBM (register-cached for K <= 4096) and emits up to 4
// pre-quantized INT8 arrays (x_q[p], s_x[p], row_sum[p]) matching exl3_mr_wht_quant_row_i8_impl
// bit-for-bit (rounds rotated values to FP16 before amax/quantize; ZERO x_rot HBM traffic!).
// ============================================================================
struct Exl3MultiWhtI8Args {
    const half* suh[4];
    int8_t* x_q[4];
    float* s_x[4];
    int32_t* row_sum[4];
    int count;
    int K;
};

__global__ __launch_bounds__(256)
void wht128_in_multi_f32_shared_x_i8_kernel(
    const float* __restrict__ x_f32,
    Exl3MultiWhtI8Args args,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K = args.K;
    const int k_blocks = K >> 7;
    const float* x_row = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(K);

    __shared__ float   s_red[8];
    __shared__ int32_t s_ired[8];
    __shared__ float   s_inv_scale;

    auto max_h2 = [](float mx, half2 h) -> float {
        const float2 f = __half22float2(h);
        return fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
    };
    auto quant_pack4 = [](half2 h0, half2 h1, float inv_s, int32_t& lsum) -> uint32_t {
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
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
        // 8 warps * 128 elems/iter = 1024 elems/iter -> at most 4 float4s/thread for K <= 4096.
        float4 xreg[4];
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int kb = warp + (it << 3);
            if (kb < k_blocks) {
                const int col = (kb << 7) + (lane << 2);
                xreg[it] = __ldg(reinterpret_cast<const float4*>(x_row + col));
            } else {
                xreg[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        for (int p = 0; p < args.count; ++p) {
            const half* suh_p = exl3_as_global(args.suh[p]);
            int8_t* q_row = args.x_q[p] + static_cast<size_t>(m) * static_cast<size_t>(K);
            half2 h0[4], h1[4];
            float local_max = 0.0f;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int kb = warp + (it << 3);
                if (kb < k_blocks) {
                    const int col = (kb << 7) + (lane << 2);
                    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh_p + col));
                    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                    float v0 = xreg[it].x * __low2float(s0);
                    float v1 = xreg[it].y * __high2float(s0);
                    float v2 = xreg[it].z * __low2float(s1);
                    float v3 = xreg[it].w * __high2float(s1);
                    wht128_warp_f32(v0, v1, v2, v3, lane);
                    h0[it] = __floats2half2_rn(v0, v1);
                    h1[it] = __floats2half2_rn(v2, v3);
                    local_max = max_h2(local_max, h0[it]);
                    local_max = max_h2(local_max, h1[it]);
                }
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
                args.s_x[p][m] = mx * (1.0f / 127.0f);
                s_inv_scale = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            }
            __syncthreads();
            const float inv_s = s_inv_scale;
            int32_t local_sum = 0;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int kb = warp + (it << 3);
                if (kb < k_blocks) {
                    const int col = (kb << 7) + (lane << 2);
                    *reinterpret_cast<uint32_t*>(q_row + col) = quant_pack4(h0[it], h1[it], inv_s, local_sum);
                }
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
                args.row_sum[p][m] = sum;
            }
            if (p + 1 < args.count) __syncthreads();
        }
        return;
    }

    // Generic L1/L2-cached 2-pass path for K > 4096 (zero x_rot HBM write).
    for (int p = 0; p < args.count; ++p) {
        const half* suh_p = exl3_as_global(args.suh[p]);
        int8_t* q_row = args.x_q[p] + static_cast<size_t>(m) * static_cast<size_t>(K);
        float local_max = 0.0f;
        for (int kb = warp; kb < k_blocks; kb += 8) {
            const int col = (kb << 7) + (lane << 2);
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x_row + col));
            const uint2  sv = __ldg(reinterpret_cast<const uint2*>(suh_p + col));
            const half2  s0 = *reinterpret_cast<const half2*>(&sv.x);
            const half2  s1 = *reinterpret_cast<const half2*>(&sv.y);
            float v0 = xv.x * __low2float(s0);
            float v1 = xv.y * __high2float(s0);
            float v2 = xv.z * __low2float(s1);
            float v3 = xv.w * __high2float(s1);
            wht128_warp_f32(v0, v1, v2, v3, lane);
            local_max = max_h2(local_max, __floats2half2_rn(v0, v1));
            local_max = max_h2(local_max, __floats2half2_rn(v2, v3));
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
            args.s_x[p][m] = mx * (1.0f / 127.0f);
            s_inv_scale = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        }
        __syncthreads();
        const float inv_s = s_inv_scale;
        int32_t local_sum = 0;
        for (int kb = warp; kb < k_blocks; kb += 8) {
            const int col = (kb << 7) + (lane << 2);
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x_row + col));
            const uint2  sv = __ldg(reinterpret_cast<const uint2*>(suh_p + col));
            const half2  s0 = *reinterpret_cast<const half2*>(&sv.x);
            const half2  s1 = *reinterpret_cast<const half2*>(&sv.y);
            float v0 = xv.x * __low2float(s0);
            float v1 = xv.y * __high2float(s0);
            float v2 = xv.z * __low2float(s1);
            float v3 = xv.w * __high2float(s1);
            wht128_warp_f32(v0, v1, v2, v3, lane);
            *reinterpret_cast<uint32_t*>(q_row + col) = quant_pack4(
                __floats2half2_rn(v0, v1), __floats2half2_rn(v2, v3), inv_s, local_sum);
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
            args.row_sum[p][m] = sum;
        }
        if (p + 1 < args.count) __syncthreads();
    }
}

bool launch_wht128_in_multi_f32_shared_x_i8(
    const float* x_f32,
    const half* const* suh_ptrs,
    int8_t* const* x_q_ptrs,
    float* const* s_x_ptrs,
    int32_t* const* row_sum_ptrs,
    int count,
    int M,
    int K,
    cudaStream_t stream
) {
    if (!x_f32 || !suh_ptrs || !x_q_ptrs || !s_x_ptrs || !row_sum_ptrs) return false;
    if (count <= 0 || count > 4 || M <= 0 || K <= 0 || (K & 127) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x_f32) & 15u) != 0u) return false;
    Exl3MultiWhtI8Args args{};
    args.count = count;
    args.K = K;
    for (int p = 0; p < count; ++p) {
        if (!suh_ptrs[p] || !x_q_ptrs[p] || !s_x_ptrs[p] || !row_sum_ptrs[p]) return false;
        if ((reinterpret_cast<uintptr_t>(suh_ptrs[p]) & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(x_q_ptrs[p]) & 3u) != 0u) return false;
        args.suh[p]     = suh_ptrs[p];
        args.x_q[p]     = x_q_ptrs[p];
        args.s_x[p]     = s_x_ptrs[p];
        args.row_sum[p] = row_sum_ptrs[p];
    }
    wht128_in_multi_f32_shared_x_i8_kernel<<<M, 256, 0, stream>>>(x_f32, args, M);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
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
);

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
);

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
);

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
);

void launch_exl3_multi_linear_f32(
    const float* x_f32,
    void* scratch,
    const Exl3MultiProj6& spec,
    int M,
    cudaStream_t stream,
    int nt_override,
    const int32_t* d_early_stop
) {
    if (spec.count <= 0 || M <= 0) return;
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    if (M > exl3_b4_splitk_max_m()) {
        const int K = spec.w[0]->in_features;
        bool same_k = (spec.count <= 4);
        for (int i = 1; i < spec.count; ++i) {
            if (spec.w[i]->in_features != K) { same_k = false; break; }
        }
        const size_t one_x_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
        const size_t all_x_bytes = align256(static_cast<size_t>(spec.count) * one_x_elems * sizeof(half));
        const size_t xq_bytes_pre = align256(one_x_elems * sizeof(int8_t));
        const size_t sx_bytes_pre = align256(static_cast<size_t>(M) * sizeof(float));
        const size_t rs_bytes_pre = align256(static_cast<size_t>(M) * sizeof(int32_t));
        const size_t per_u_pre = xq_bytes_pre + sx_bytes_pre + rs_bytes_pre;
        const size_t i8_total_pre = per_u_pre * static_cast<size_t>(spec.count);
        const bool fp16_fits_multi = (all_x_bytes <= (48ULL << 20));
#if defined(__HIP_PLATFORM_AMD__) && !defined(NEFON_HIP_WMMA_GFX12)
        // W59A-2: rm_g=8192, count=2, K=3072 has all_x_bytes=96 MiB (FP16) but only
        // i8_total_pre=48.125 MiB (INT8). Allow multi-IU8 up to 64 MiB (with all_x_bytes<=96 MiB,
        // matching rd_hoist_ok's d_scratch_bf16_ guarantee of >=112 MiB; 116.5 MiB live) while
        // keeping the FP16 shared-x path strictly capped at <=48 MiB.
        static const bool env_mr_wht_i8 = []() {
            const char* s = hf::env::get("NEFON_EXL3_MR_WHT_I8");
            return (s && s[0] != '\0' && s[0] != '0');
        }();
        const bool i8_fits_multi =
            env_mr_wht_i8 && M >= 256 && K > 0 && K <= 65536 && scratch != nullptr &&
            (i8_total_pre <= (64ULL << 20)) && (all_x_bytes <= (96ULL << 20));
#else
        const bool i8_fits_multi = false;
#endif
        const int in_warps = M * (K >> 7);
        // Core-v6 scratch (d_scratch_bf16_, nemochonk_engine.cu:4391) allocates
        // >= 64 MiB + MS * max_k_lin * 2 + lm_head_tmp. Lifting cap from 16 -> 48 MiB
        // keeps DSA_3out (18/36 MiB) and GDP_4out/DSA_4out (24/48 MiB) @ M=1024/2048
        // on wht128_in_multi_f32_shared_x_kernel (reading d_mixed_ ONCE instead of 3x/4x).
        if (same_k && spec.count >= 2 && (fp16_fits_multi || i8_fits_multi)) {
            static const int cublas_mode = []() {
                const char* s = std::getenv("HF_EXL3_CUBLAS");
                return s ? std::atoi(s) : 0;
            }();
            auto m6_wants_cublas = [M](const Exl3Linear& w) noexcept -> bool {
                return M >= 1024 && w.out_features >= 512 &&
                       (exl3_bpw_from_code(w.bits) >= 5.0f || w.in_features >= 9216);
            };
            bool use_cublas_loop = (cublas_mode > 0 && M >= 128);
            if (cublas_mode == 6) {
                // W27-4: Keep mixed multi-linear bundles (e.g. Core-v7 dsa_3out: 5b N=4096 + 8b N=256 + 8b N=256)
                // fused on db_multi_mixed<256> instead of splitting out tiny 16-CTA N<512 projections.
                use_cublas_loop = true;
                for (int i = 0; i < spec.count; ++i) {
                    if (!m6_wants_cublas(*spec.w[i])) {
                        use_cublas_loop = false;
                        break;
                    }
                }
            }
            // W17-2: For cublas/hipBLASLt modes, lay out x_rot_all sorted DESCENDING by out_features
            // (largest N such as gdp_wk N=9216 or dsa_wq N=4096 at slot 0, smallest N at count-1),
            // then run projections in REVERSE order (s = count-1 .. 0) so each finished x_rot slot is
            // reclaimed into `rest` for the next larger projection with ZERO extra VRAM.
            int order[4] = {0, 1, 2, 3};
            if (use_cublas_loop && fp16_fits_multi) {
                for (int a = 0; a < spec.count; ++a) {
                    for (int b = a + 1; b < spec.count; ++b) {
                        if (spec.w[order[b]]->out_features > spec.w[order[a]]->out_features) {
                            std::swap(order[a], order[b]);
                        }
                    }
                }
            }
#if defined(__HIP_PLATFORM_AMD__) && !defined(NEFON_HIP_WMMA_GFX12)
            // W37-3 (Prefill Fusion B): when NEFON_EXL3_MR_WHT_I8=1 and not using cublas loop,
            // read x_f32 ONCE and emit pre-quantized INT8 arrays directly into W37-1's
            // launch_exl3_prefill_multi_4out_prequant_i8 (eliminates x_rot FP16 HBM round-trip!).
            if (!use_cublas_loop && i8_fits_multi &&
                (reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(scratch) & 15u) == 0u) {
                bool i8_ok = true;
                int cum_blk128_i8 = 0;
                for (int i = 0; i < spec.count; ++i) {
                    const Exl3Linear* wi = spec.w[i];
                    if (!wi || !wi->trellis || !wi->suh || !wi->svh ||
                        (wi->out_features & 127) != 0 ||
                        (wi->bits != 4 && wi->bits != 5 && wi->bits != 8) ||
                        (reinterpret_cast<uintptr_t>(wi->suh) & 7u) != 0u) {
                        i8_ok = false;
                        break;
                    }
                    cum_blk128_i8 += (wi->out_features >> 7);
                }
                const int ctas256_i8 = cum_blk128_i8 * ((M + 255) / 256);
                if (i8_ok && ctas256_i8 >= 48 && i8_total_pre <= (64ULL << 20)) {
                    const half*    suh_ptrs[4]     = {};
                    int8_t*        x_q_ptrs[4]     = {};
                    float*         s_x_ptrs[4]     = {};
                    int32_t*       row_sum_ptrs[4] = {};
                    uint8_t* ws_base = static_cast<uint8_t*>(scratch);
                    for (int i = 0; i < spec.count; ++i) {
                        uint8_t* ub     = ws_base + static_cast<size_t>(i) * per_u_pre;
                        suh_ptrs[i]     = spec.w[i]->suh;
                        x_q_ptrs[i]     = reinterpret_cast<int8_t*>(ub);
                        s_x_ptrs[i]     = reinterpret_cast<float*>(ub + xq_bytes_pre);
                        row_sum_ptrs[i] = reinterpret_cast<int32_t*>(ub + xq_bytes_pre + sx_bytes_pre);
                    }
                    if (launch_wht128_in_multi_f32_shared_x_i8(
                            x_f32, suh_ptrs, x_q_ptrs, s_x_ptrs, row_sum_ptrs,
                            spec.count, M, K, stream) &&
                        launch_exl3_prefill_multi_4out_prequant_i8(
                            x_q_ptrs, s_x_ptrs, row_sum_ptrs, spec.w,
                            spec.y_f32, spec.y_f16, spec.y_row_stride,
                            spec.count, M, stream)) {
                        return;
                    }
                }
            }
#endif
            // Never execute the FP16 shared-x path when all_x_bytes > 48 MiB; fall out to the single-output loop.
            if (fp16_fits_multi) {
                Exl3MultiKernelArgs in_args{};
                in_args.count = spec.count;
                in_args.K = K;
                for (int s = 0; s < spec.count; ++s) in_args.suh[s] = spec.w[order[s]]->suh;
                half* x_rot_all = static_cast<half*>(scratch);
                void* rest = static_cast<void*>(static_cast<uint8_t*>(scratch) + all_x_bytes);
                wht128_in_multi_f32_shared_x_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
                    x_f32, in_args, x_rot_all, M);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                const half* x_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                for (int s = 0; s < spec.count; ++s) {
                    x_ptrs[s] = x_rot_all + static_cast<size_t>(s) * one_x_elems;
                }
                if (use_cublas_loop) {
                    // d_scratch_bf16_ (nemochonk_engine.cu:6131) guarantees:
                    //   >= 64 MiB + MS * max_k_lin * sizeof(half) + lm_head_tmp + 4096,
                    // where max_k_lin = max({H, hidden_dim, gdp_vo_dim, dsa_q_dim, 2 * H}).
                    // Core-v6 GDP_4out (K=3072, max_out_n=9216 >= 3*K, hidden_dim=12288=4*K) guarantees
                    // 64 MiB + M * 4*K * 2 (112 MiB @ M=2048, 88 MiB @ M=1024; logged 116.50 MiB w/ lm_head_tmp).
                    // Other shapes stay strictly within 64 MiB + M * 2*K * 2 (88 MiB @ M=2048, 76 MiB @ M=1024).
                    const int max_out_n = spec.w[order[0]]->out_features;
                    const size_t k_ws_mult = (max_out_n >= 3 * K && K >= 3072) ? 8ULL : 4ULL;
                    const size_t min_ws = (64ULL << 20) +
                        ((M >= 1024) ? (static_cast<size_t>(M) * static_cast<size_t>(K) * k_ws_mult) : 0ULL);
                    const int min_m = (cublas_mode == 6) ? 1024 : 128;
                    for (int s = spec.count - 1; s >= 0; --s) {
                        const int i = order[s];
                        const size_t live_bytes = align256(static_cast<size_t>(s + 1) * one_x_elems * sizeof(half));
                        void* s_rest = static_cast<void*>(static_cast<uint8_t*>(scratch) + live_bytes);
                        const size_t s_rest_bytes = (min_ws > live_bytes) ? (min_ws - live_bytes) : 0ULL;
                        if (!launch_exl3_linear_prefill_cublas_budget(
                                x_ptrs[s], s_rest, s_rest_bytes, *spec.w[i],
                                spec.y_f32[i], spec.y_f16[i], M, stream,
                                spec.y_row_stride[i], min_m)) {
                            exl3_verify_prerotated_budget(
                                x_ptrs[s], s_rest, s_rest_bytes,
                                *spec.w[i], spec.y_f32[i], spec.y_f16[i], M, stream, nt_override,
                                spec.y_row_stride[i]);
                        }
                    }
                    return;
                }
                if (launch_exl3_prefill_multi_4out(
                        x_ptrs, spec.w, spec.y_f32, spec.y_f16, spec.y_row_stride,
                        spec.count, M, stream)) {
                    return;
                }
                for (int i = 0; i < spec.count; ++i) {
                    launch_exl3_linear_prerotated(
                        x_ptrs[i], rest,
                        *spec.w[i], spec.y_f32[i], spec.y_f16[i], M, stream, nt_override,
                        spec.y_row_stride[i]);
                }
                return;
            }
        }
        Exl3MultiKernelArgs single_args{};
        single_args.count = 1;
        for (int i = 0; i < spec.count; ++i) {
            single_args.K = spec.w[i]->in_features;
            single_args.suh[0] = spec.w[i]->suh;
            const size_t x_off = align256(static_cast<size_t>(M) * static_cast<size_t>(single_args.K) * sizeof(half));
            half* x_rot = static_cast<half*>(scratch);
            void* rest = static_cast<void*>(static_cast<uint8_t*>(scratch) + x_off);
            const int iw = M * (single_args.K >> 7);
            wht128_in_multi_f32_kernel<<<dim3((iw + 7) / 8, 1), 256, 0, stream>>>(x_f32, single_args, x_rot, M);
            launch_exl3_linear_prerotated(
                x_rot, rest, *spec.w[i], spec.y_f32[i], spec.y_f16[i], M, stream, nt_override,
                spec.y_row_stride[i]);
        }
        return;
    }

    const int base_bits = spec.w[0]->bits;
    const int base_k = spec.w[0]->in_features;
    bool uniform = true;
    for (int i = 1; i < spec.count; ++i) {
        if (spec.w[i]->bits != base_bits || spec.w[i]->in_features != base_k) {
            uniform = false;
            break;
        }
    }
    if (!uniform) {
        // Wave-142-E (measurement only, fail-closed): an M in [9,12] mixed-bitrate bundle
        // such as Core v7.5-S dsa_3out {wq 5b N=4096 + wk 8b N=256 + wv 8b N=256} cannot
        // collapse to ONE 0-ULP launch: `k_grid` is a single kernel argument while each
        // uniform group's legacy split count differs (wq 8 vs wk/wv 24), so any pooled
        // grid re-tiles K and changes every output's partial-sum tree.  Per-output split
        // counts would be 0-ULP but then each CTA still streams its own window, so
        // "read x once / LDS-WHT-in once" is unreachable whenever the counts differ.
        // The partition below is therefore left untouched; only telemetry is published.
        if (hf::nemochonk::w142e::enabled()) {
            int w142e_bits[4] = {0, 0, 0, 0}, w142e_kin[4] = {0, 0, 0, 0};
            for (int i = 0; i < spec.count; ++i) {
                w142e_bits[i] = spec.w[i]->bits;
                w142e_kin[i]  = spec.w[i]->in_features;
            }
            static const bool w142e_multi_lds_wht = [] {
                const char* s = hf::env::get("NEFON_EXL3_MULTI_LDS_WHT");
                return s && s[0] != '\0' && s[0] != '0';
            }();
            const int w142e_legacy = hf::nemochonk::w142e::partition_launches(
                w142e_bits, w142e_kin, spec.count, w142e_multi_lds_wht);
            hf::nemochonk::w142e::note_mixed_bundle(w142e_legacy, /*fused_launches=*/1,
                                                   /*split_mismatch=*/true);
        }
        // W32-2: partition mixed-bit bundles into maximal uniform-(bits, K) fused runs
        // (e.g. DSA {wq:5b, wk:8b, wv:8b} -> singleton {wq:5b} + fused {wk:8b, wv:8b},
        //  or {5b, 8b, 8b, 8b} -> singleton {5b} + 3-way fused {8b, 8b, 8b}).
        bool used[4] = {false, false, false, false};
        for (int i = 0; i < spec.count; ++i) {
            if (used[i]) continue;
            const int g_bits = spec.w[i]->bits;
            const int g_k    = spec.w[i]->in_features;
            Exl3MultiProj6 sub{};
            for (int j = i; j < spec.count; ++j) {
                if (!used[j] && spec.w[j]->bits == g_bits && spec.w[j]->in_features == g_k) {
                    used[j] = true;
                    const int c = sub.count++;
                    sub.w[c]            = spec.w[j];
                    sub.y_f32[c]        = spec.y_f32[j];
                    sub.y_f16[c]        = spec.y_f16[j];
                    sub.y_row_stride[c] = spec.y_row_stride[j];
                }
            }
            if (sub.count >= 2) {
                launch_exl3_multi_linear_f32(x_f32, scratch, sub, M, stream, nt_override, d_early_stop);
            } else {
                // W37-3 (F5): opt-in NEFON_EXL3_MULTI_LDS_WHT=1 routes singleton groups (e.g. DSA wq 5b)
                // directly through launch_exl3_linear_f32 (fused suh + LDS-WHT-128), eliminating the
                // standalone wht128_in_multi_f32_kernel launch (-8 DSA nodes on Core v7 decode/verify).
                static const bool env_multi_lds_wht = []() {
                    const char* s = hf::env::get("NEFON_EXL3_MULTI_LDS_WHT");
                    return s && s[0] != '\0' && s[0] != '0';
                }();
                if (env_multi_lds_wht && M <= EXL3_MAX_DECODE_M &&
                    (sub.y_row_stride[0] == 0 || sub.y_row_stride[0] == sub.w[0]->out_features)) {
                    launch_exl3_linear_f32(
                        x_f32, scratch, *sub.w[0], sub.y_f32[0], sub.y_f16[0],
                        M, stream, nt_override, d_early_stop);
                } else {
                    Exl3MultiKernelArgs single_args{};
                    single_args.count = 1;
                    single_args.K = g_k;
                    single_args.suh[0] = sub.w[0]->suh;
                    const size_t x_off = align256(static_cast<size_t>(M) * static_cast<size_t>(g_k) * sizeof(half));
                    half* x_rot = static_cast<half*>(scratch);
                    void* rest = static_cast<void*>(static_cast<uint8_t*>(scratch) + x_off);
                    const int in_warps = M * (g_k >> 7);
                    if (in_warps <= 64) {
                        wht128_in_multi_f32_kernel<<<dim3(in_warps, 1), 32, 0, stream>>>(x_f32, single_args, x_rot, M, d_early_stop);
                    } else {
                        wht128_in_multi_f32_kernel<<<dim3((in_warps + 7) / 8, 1), 256, 0, stream>>>(x_f32, single_args, x_rot, M, d_early_stop);
                    }
                    launch_exl3_linear_prerotated(x_rot, rest, *sub.w[0], sub.y_f32[0], sub.y_f16[0], M, stream, nt_override, sub.y_row_stride[0], d_early_stop);
                }
            }
        }
        return;
    }

    const bool nt = nefon_nontemporal_weight_loads(M, nt_override);
    Exl3MultiKernelArgs args{};
    args.count = spec.count;
    args.K = base_k;
    int cum_n = 0, cum_cta = 0, cum_blk128 = 0;
    for (int i = 0; i < spec.count; ++i) {
        args.trellis[i]      = spec.w[i]->trellis;
        args.suh[i]          = spec.w[i]->suh;
        args.svh[i]          = spec.w[i]->svh;
        args.y_f32[i]        = spec.y_f32[i];
        args.y_f16[i]        = spec.y_f16[i];
        args.out_n[i]        = spec.w[i]->out_features;
        args.y_row_stride[i] = spec.y_row_stride[i];
        args.n_off[i]        = cum_n;
        args.cta_off[i]      = cum_cta;
        args.blk128_off[i]   = cum_blk128;
        cum_n      += args.out_n[i];
        cum_cta    += (args.out_n[i] >> 6);
        cum_blk128 += (args.out_n[i] >> 7);
    }
    args.cta_off[spec.count]    = cum_cta;
    args.blk128_off[spec.count] = cum_blk128;
    args.total_N = cum_n;

    const int sk_mode  = exl3_fused_sk_mode();
    const int k_blocks = args.K >> 7;
    if (sk_mode > 0 && cum_blk128 < 256) {
        const bool fused_reduce = (sk_mode == 2) && (cum_blk128 <= EXL3_SPLITK_MAX_BLK128);
        const int base_ctas     = fused_reduce ? cum_blk128 : cum_cta;
        static const int env_multi_target = []() {
            if (const char* s = hf::env::get("NEFON_EXL3_MULTI_TARGET_CTAS"); s && s[0] != '\0') return std::atoi(s);
            return 0;
        }();
        const int target_ctas   = (env_multi_target > 0)
            ? env_multi_target
            : ((cum_blk128 < 64) ? get_hip_splitk_target_ctas(384, 4)
                                 : get_hip_splitk_target_ctas(576, 6));
        const int max_kg_mem    = std::max(1, static_cast<int>(
            (16ULL << 20) / (static_cast<size_t>(M) * static_cast<size_t>(args.total_N) * sizeof(float))));
        // Wave-aware cap + no 1.5x overshoot: avoid slice_K=128 over-splitting and fix DSA_4out
        // (base_ctas=37, k_blocks=24, want=11 -> 8 = 296 CTAs instead of 12 = 444 CTAs!).
        const int wave_kg_cap   = (k_blocks >= 4 && base_ctas * (k_blocks / 2) >= 288)
            ? (k_blocks / 2) : 32;
        const bool no_overshoot = (env_multi_target <= 0 && fused_reduce && base_ctas >= 24 && k_blocks >= 12);
        const bool use_hip_dot2 = hf::exl3_dot2_m16::use_hip_dot2_for_m(
            exl3_hip_mmode(), M, exl3_trellis_verify_dot2_m16_enabled());
        const size_t smem_cap   = exl3_splitk_lds_smem_cap(M, use_hip_dot2);
        // W74 Track B: Opt-in NEFON_EXL3_MULTI_KG2 for GDP 4-out (cum_blk128==144, 4-bit):
        //   0 = legacy (k_grid=4, 576 CTAs = 1.50 waves)
        //   1 = k_grid=2 (288 CTAs = 1.00 exact wave) + bias-free 4b decode + swizzled s_x ds_load_b128
        //   2 = k_grid=1 (144 CTAs, zero cross-CTA atomics/partials) + bias-free 4b decode + swizzled s_x
        static const int env_multi_kg2 = []() {
            if (const char* s = hf::env::get("NEFON_EXL3_MULTI_KG2"); s && s[0] != '\0') return std::atoi(s);
            return 0;
        }();
        // W79B Rank #2: Decouple BIASFREE_4B from NEFON_EXL3_MULTI_KG2 so BIASFREE_4B can be
        // A/B tested independently at legacy k_grid=4 (576 CTAs):
        //   unset (-1) = follow legacy NEFON_EXL3_MULTI_KG2 coupling (off when KG2=0)
        //   0          = force off (safe rollback, also lets KG2=1/2 isolate k_grid alone)
        //   1          = enable BIASFREE_4B for GDP 4-out (cum_blk128==144, all_n_128, 4-bit, M=2..4)
        //   2          = enable BIASFREE_4B for any all_n_128 multi-output bundle (cum_blk128<256)
        static const int env_multi_bf4b = []() {
            if (const char* s = hf::env::get("NEFON_EXL3_MULTI_BF4B"); s && s[0] != '\0') return std::atoi(s);
            return -1;
        }();
        bool all_n_128 = true;
        for (int i = 0; i < spec.count; ++i) {
            if ((args.out_n[i] & 127) != 0) { all_n_128 = false; break; }
        }
        const bool gdp_kg_eligible =
            fused_reduce && env_multi_target <= 0 && env_multi_kg2 > 0 &&
            (M <= hf::exl3_dot2_m16::kLegacyMaxM ||
             (use_hip_dot2 && size_t(M) * args.K <= smem_cap)) &&
            cum_blk128 == 144 && all_n_128 && (k_blocks % 2) == 0;
        const int w86_mode = exl3_multi_w86_opt_mode();
        const bool gdp_w86_kg8_eligible =
            fused_reduce && env_multi_target <= 0 && env_multi_kg2 <= 0 &&
            w86_mode >= 2 && base_bits == 4 && cum_blk128 == 144 && all_n_128 &&
            k_blocks == 24 && use_hip_dot2 && M >= 2 && M <= 6 && (8 <= max_kg_mem);
        int k_grid              = pick_exl3_kblk_divisor(
            base_ctas, k_blocks, target_ctas, std::min({32, max_kg_mem, wave_kg_cap}), no_overshoot);
        k_grid                  = exl3_bump_kgrid_for_smem(
            k_grid, k_blocks, M, std::min(32, max_kg_mem), smem_cap);
        if (gdp_w86_kg8_eligible) {
            k_grid = 8; // 144 * 8 = 1,152 CTAs = 24 CTAs/WGP = 3.00 exact waves on gfx1100 (0% tail)!
        }
        const bool m56_fast = hf::m56::m56_fast_path_enabled();
        bool force_gdp_kg1 = false;
        size_t eff_smem_cap = smem_cap;
        if (gdp_kg_eligible) {
            if (env_multi_kg2 >= 2 && hf::m56::exl3_multi_kg2_ge2_m_eligible(M, m56_fast)) {
                const size_t sx1 = static_cast<size_t>(hf::m56::exl3_multi_bf4b_swiz_m(M)) * static_cast<size_t>(k_blocks << 7) * sizeof(half);
                if (sx1 <= 24576ULL) {
                    k_grid = 1;
                    force_gdp_kg1 = true;
                    eff_smem_cap = 24576ULL;
                } else if (2 <= max_kg_mem) {
                    k_grid = 2;
                }
            } else if (2 <= max_kg_mem) {
                k_grid = 2;
            }
        }
        const int slice_K       = (k_blocks / k_grid) << 7;
        const size_t smem_x     = exl3_opt1_smem_x(M, slice_K, fused_reduce ? 8 : 4, fused_reduce, k_grid);
        if ((k_grid > 1 || force_gdp_kg1) && smem_x <= eff_smem_cap) {
            // W71-2B (Astra #2B): Pre-rotate shared-x WHT-128 once across multi-output bundles
            // (eliminates 36x redundant per-CTA WHT-128s on GDP 4-out: 13,824 -> 384 at M=4).
            // NEFON_EXL3_GDP_PREROT: 0 = off (per-CTA WHT), 1 = default auto threshold, 2 = force ON.
            static const int env_gdp_prerot = []() {
                const char* s = hf::env::get("NEFON_EXL3_GDP_PREROT");
                if (s && s[0] != '\0') return std::atoi(s);
                return 0; // W71A silicon [M]: opt-in until graph barrier removal (Patch H)
            }();
            bool suh_aligned = true;
            for (int i = 0; i < spec.count; ++i) {
                if (!args.suh[i] || (reinterpret_cast<uintptr_t>(args.suh[i]) & 7u) != 0u) {
                    suh_aligned = false;
                    break;
                }
            }
            const size_t x_rot_bytes_pre = align256(
                static_cast<size_t>(spec.count) * static_cast<size_t>(M) * static_cast<size_t>(args.K) * sizeof(half));
            const size_t part_bytes =
                static_cast<size_t>(k_grid) * static_cast<size_t>(M) * static_cast<size_t>(args.total_N) * sizeof(float);
            const bool launch_prerot =
                fused_reduce &&
                spec.count >= 2 &&
                (args.K & 127) == 0 &&
                (reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u &&
                suh_aligned &&
                scratch != nullptr &&
                x_rot_bytes_pre <= (4ULL << 20) &&
                (x_rot_bytes_pre + part_bytes <= (32ULL << 20)) &&
                ((env_gdp_prerot >= 2) ||
                 (env_gdp_prerot == 1 &&
                  (cum_blk128 >= spec.count * 16 || (M >= 2 && cum_blk128 >= spec.count * 8))));

            const bool bf4b_eligible =
                fused_reduce && all_n_128 &&
                ((env_multi_bf4b >= 2) ||
                 (env_multi_bf4b == 1 && cum_blk128 == 144) ||
                 (env_multi_bf4b < 0 && gdp_kg_eligible));
            const size_t smem_x_bf =
                static_cast<size_t>(hf::m56::exl3_multi_bf4b_swiz_m(M)) * static_cast<size_t>(slice_K) * sizeof(half);
            const bool use_biasfree_4b =
                bf4b_eligible && !launch_prerot && base_bits == 4 &&
                use_hip_dot2 && hf::m56::exl3_multi_bf4b_m_eligible(M, m56_fast) &&
                (k_blocks % k_grid) == 0 &&
                smem_x_bf <= eff_smem_cap;
#if defined(__HIP_PLATFORM_AMD__)
            static const bool wide_w86 = [] {
                const char* s = hf::env::get("NEFON_EXL3_MULTI_W86_OPT_M12");
                return s && std::atoi(s) == 1;
            }();
            const int wide_cap = hf::exl3_dot2_m16::wide_w86_mcap(M, w86_mode, wide_w86);
            const size_t smem_x_w86 = exl3_w86_smem_bytes(wide_cap ? wide_cap : M, slice_K);
            const bool use_w86_opt =
                (w86_mode > 0) && !use_biasfree_4b && !exl3_splitk_opt1_enabled() &&
                fused_reduce && !launch_prerot && base_bits == 4 &&
                use_hip_dot2 && M >= 2 && (M <= 6 || wide_cap) &&
                (!wide_cap || smem_x_w86 <= hf::exl3_dot2_m16::kWideSplitKDynamicBytes) &&
                (k_blocks % k_grid) == 0 &&
                smem_x_w86 <= eff_smem_cap;
#else
            const size_t smem_x_w86 = 0ULL;
            const bool use_w86_opt = false;
#endif
            const size_t smem_x_launch = use_biasfree_4b ? smem_x_bf : (use_w86_opt ? smem_x_w86 : smem_x);
            const size_t xsum_tail_floats = use_biasfree_4b
                ? (static_cast<size_t>(base_ctas) * static_cast<size_t>(k_grid) * static_cast<size_t>(M))
                : 0ULL;

            ScratchBumpAllocator sb(scratch, 32ULL << 20);
            half* x_rot_all = nullptr;
            if (launch_prerot) {
                x_rot_all = sb.alloc_typed<half>(
                    static_cast<size_t>(spec.count) * static_cast<size_t>(M) * static_cast<size_t>(args.K));
                const int in_warps = M * k_blocks;
                if (in_warps <= 96) {
                    wht128_in_multi_f32_shared_x_kernel<<<in_warps, 32, 0, stream>>>(
                        x_f32, args, x_rot_all, M, d_early_stop);
                } else {
                    wht128_in_multi_f32_shared_x_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
                        x_f32, args, x_rot_all, M, d_early_stop);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
            }
            auto* partials = sb.alloc_typed<float>(
                static_cast<size_t>(k_grid) * M * args.total_N + xsum_tail_floats);
            dim3 grid_m(base_ctas, k_grid);
            const int done_bank = exl3_splitk_bank_for_stream(stream);
            if (use_biasfree_4b) {
                auto launch_bf = [&]<bool NT>() {
                    if (M == 2) {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 2, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, 2, k_grid, d_early_stop, done_bank);
                    } else if (M == 3) {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 3, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, 3, k_grid, d_early_stop, done_bank);
                    } else if (M == 4) {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 4, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, 4, k_grid, d_early_stop, done_bank);
                    } else if (M == 5) {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 5, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, 5, k_grid, d_early_stop, done_bank);
                    } else {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 6, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, 6, k_grid, d_early_stop, done_bank);
                    }
                };
                if (nt) launch_bf.template operator()<true>();
                else    launch_bf.template operator()<false>();
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
#if defined(__HIP_PLATFORM_AMD__)
            if (use_w86_opt) {
                auto launch_w86 = [&]<bool NT>() {
                    if (M == 2) {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 2, false, false, false, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, 2, k_grid, d_early_stop, done_bank);
                    } else if (M == 3) {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 3, false, false, false, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, 3, k_grid, d_early_stop, done_bank);
                    } else if (M == 4) {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 4, false, false, false, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, 4, k_grid, d_early_stop, done_bank);
                    } else if (M == 5) {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 5, false, false, false, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, 5, k_grid, d_early_stop, done_bank);
                    } else if (M == 6) {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 6, false, false, false, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, 6, k_grid, d_early_stop, done_bank);
                    } else if (wide_cap == 8) {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 8, false, false, false, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, M, k_grid, d_early_stop, done_bank);
                    } else if (wide_cap == 12) {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 12, false, false, false, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, M, k_grid, d_early_stop, done_bank);
                    } else {
                        exl3_multi_splitk_f32_lds_kernel<8, false, 4, NT, true, 16, false, false, false, false, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, M, k_grid, d_early_stop, done_bank);
                    }
                };
                if (nt) launch_w86.template operator()<true>();
                else    launch_w86.template operator()<false>();
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
#endif
            auto launch_m = [&]<bool NT>() {
                exl3_dispatch_bits_verify(base_bits, [&]<int B>() {
                    if (fused_reduce) {
                        if (launch_prerot) {
                            const float* x_rot_arg = reinterpret_cast<const float*>(x_rot_all);
                            if (M == 1) {
                                exl3_multi_splitk_f32_lds_kernel<8, true, B, NT, true, 0, true><<<grid_m, 256, smem_x_launch, stream>>>(
                                    x_rot_arg, args, partials, 1, k_grid, d_early_stop, done_bank);
                            } else {
                                exl3_dispatch_hip_mcap(M, use_hip_dot2, [&]<int MCAP>() {
#if defined(__HIP_PLATFORM_AMD__)
                                    if constexpr ((B == 4 || B == 5 || B == 8) && MCAP >= 2 && MCAP <= 6) {
                                        if (exl3_splitk_opt1_enabled() &&
                                            hf::m56::exl3_opt1_m_eligible(MCAP, m56_fast) && all_n_128) {
                                            exl3_multi_splitk_f32_lds_kernel<8, false, B, NT, true, MCAP, true, false, true><<<grid_m, 256, smem_x_launch, stream>>>(
                                                x_rot_arg, args, partials, M, k_grid, d_early_stop, done_bank);
                                            return;
                                        }
                                        const hf::exl3_pipe_w92::SplitkPipeQuery pq{
                                            /*opt1=*/false,
                                            /*pipe_w85=*/exl3_splitk_pipe_enabled(),
                                            /*pipe_w92=*/exl3_splitk_pipe_w92_enabled(),
                                            /*nt=*/NT,
                                            /*need_tail=*/false,
                                            /*need_lora=*/false,
                                            /*exact_n128=*/all_n_128,
                                            /*bits=*/B,
                                            /*m_cap=*/MCAP,
                                            /*m_eq_1=*/false
                                        };
                                        if (hf::exl3_pipe_w92::use_w85_pipe_kernel(pq)) {
                                            exl3_multi_splitk_f32_lds_kernel<8, false, B, NT, true, MCAP, true, false, false, true><<<grid_m, 256, smem_x_launch, stream>>>(
                                                x_rot_arg, args, partials, M, k_grid, d_early_stop, done_bank);
                                            return;
                                        }
                                    }
#endif
                                    exl3_multi_splitk_f32_lds_kernel<8, false, B, NT, true, MCAP, true><<<grid_m, 256, smem_x_launch, stream>>>(
                                        x_rot_arg, args, partials, M, k_grid, d_early_stop, done_bank);
                                });
                            }
                        } else if (M == 1) {
                            exl3_multi_splitk_f32_lds_kernel<8, true, B, NT, true><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, 1, k_grid, d_early_stop, done_bank);
                        } else {
                            exl3_dispatch_hip_mcap(M, use_hip_dot2, [&]<int MCAP>() {
#if defined(__HIP_PLATFORM_AMD__)
                                if constexpr ((B == 4 || B == 5 || B == 8) && MCAP >= 2 && MCAP <= 6) {
                                    if (exl3_splitk_opt1_enabled() &&
                                        hf::m56::exl3_opt1_m_eligible(MCAP, m56_fast) && all_n_128) {
                                        exl3_multi_splitk_f32_lds_kernel<8, false, B, NT, true, MCAP, false, false, true><<<grid_m, 256, smem_x_launch, stream>>>(
                                            x_f32, args, partials, M, k_grid, d_early_stop, done_bank);
                                        return;
                                    }
                                    const hf::exl3_pipe_w92::SplitkPipeQuery pq{
                                        /*opt1=*/false,
                                        /*pipe_w85=*/exl3_splitk_pipe_enabled(),
                                        /*pipe_w92=*/exl3_splitk_pipe_w92_enabled(),
                                        /*nt=*/NT,
                                        /*need_tail=*/false,
                                        /*need_lora=*/false,
                                        /*exact_n128=*/all_n_128,
                                        /*bits=*/B,
                                        /*m_cap=*/MCAP,
                                        /*m_eq_1=*/false
                                    };
                                    if (hf::exl3_pipe_w92::use_w85_pipe_kernel(pq)) {
                                        exl3_multi_splitk_f32_lds_kernel<8, false, B, NT, true, MCAP, false, false, false, true><<<grid_m, 256, smem_x_launch, stream>>>(
                                            x_f32, args, partials, M, k_grid, d_early_stop, done_bank);
                                        return;
                                    }
                                }
#endif
                                exl3_multi_splitk_f32_lds_kernel<8, false, B, NT, true, MCAP><<<grid_m, 256, smem_x_launch, stream>>>(x_f32, args, partials, M, k_grid, d_early_stop, done_bank);
                            });
                        }
                    } else {
                        if (M == 1) {
                            exl3_multi_splitk_f32_lds_kernel<4, true, B, NT, false><<<grid_m, 128, smem_x_launch, stream>>>(x_f32, args, partials, 1, k_grid, d_early_stop);
                        } else {
                            exl3_dispatch_hip_mcap(M, use_hip_dot2, [&]<int MCAP>() {
                                exl3_multi_splitk_f32_lds_kernel<4, false, B, NT, false, MCAP><<<grid_m, 128, smem_x_launch, stream>>>(x_f32, args, partials, M, k_grid, d_early_stop);
                            });
                        }
                    }
                });
            };
            if (nt) launch_m.template operator()<true>();
            else    launch_m.template operator()<false>();
            if (!fused_reduce) {
                const int tot_red = M * cum_blk128;
                const int thr_red = (tot_red <= 128) ? 32 : 256;
                const int w_cta   = thr_red >> 5;
                const int red_blks = (tot_red + w_cta - 1) / w_cta;
                wht128_reduce_multi_svh_kernel<<<red_blks, thr_red, 0, stream>>>(partials, args, M, k_grid, d_early_stop);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
    }

    // Legacy 3-kernel path (mode=0 or cum_blk128 >= 256)
    const bool use_fused_k1 = (cum_blk128 >= 256);
    const int total_kt = args.K >> 4;
    const int target_multi_ctas = get_hip_splitk_target_ctas(576, 8);
    // W32-1: clamp k_grid safely against remaining 32 MiB ScratchBumpAllocator budget after x_rot_all.
    const size_t x_rot_bytes_leg = align256(static_cast<size_t>(spec.count) * M * args.K * sizeof(half));
    const size_t part_budget_leg = (x_rot_bytes_leg < (32ULL << 20))
        ? std::min<size_t>(16ULL << 20, (32ULL << 20) - x_rot_bytes_leg)
        : 0ULL;
    const size_t part_one_bytes_leg = std::max<size_t>(1, static_cast<size_t>(M) * args.total_N * sizeof(float));
    const int max_kg_mem_leg = std::max(1, static_cast<int>(part_budget_leg / part_one_bytes_leg));
    int k_grid = 1;
    if (!use_fused_k1) {
        while (cum_cta * k_grid < target_multi_ctas && k_grid < 8 && (k_grid * 2) <= max_kg_mem_leg &&
               (total_kt / (k_grid * 2)) >= 16) {
            k_grid *= 2;
        }
    }

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* x_rot_all = sb.alloc_typed<half>(static_cast<size_t>(spec.count) * M * args.K);
    float* partials = use_fused_k1
        ? nullptr
        : sb.alloc_typed<float>(static_cast<size_t>(k_grid) * M * args.total_N);

    const int in_warps = M * (args.K >> 7);
    if (in_warps * spec.count <= 96) {
        wht128_in_multi_f32_kernel<<<dim3(in_warps, spec.count), 32, 0, stream>>>(x_f32, args, x_rot_all, M, d_early_stop);
    } else {
        wht128_in_multi_f32_kernel<<<dim3((in_warps + 7) / 8, spec.count), 256, 0, stream>>>(x_f32, args, x_rot_all, M, d_early_stop);
    }

    bool did_fused_k1 = false;
    auto launch_body = [&]<bool NT>() {
        if (M == 1) {
            if (use_fused_k1) {
                exl3_dispatch_bits_verify(base_bits, [&]<int B>() {
                    exl3_multi_fused_k1_m1_kernel<B, NT><<<cum_blk128, 256, 0, stream>>>(x_rot_all, args, d_early_stop);
                });
                did_fused_k1 = true;
                return;
            }
            dim3 grid_mm(cum_cta, k_grid);
            exl3_dispatch_bits_verify(base_bits, [&]<int B>() {
                exl3_multi_splitk_6bit_kernel<true, B, NT><<<grid_mm, 128, 0, stream>>>(x_rot_all, args, partials, 1, k_grid, d_early_stop);
            });
        } else {
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
            if (use_fused_k1) {
                exl3_dispatch_bits_verify(base_bits, [&]<int B>() {
                    exl3_multi_fused_k1_6bit_wmma_kernel<B, NT><<<cum_blk128, 256, 0, stream>>>(x_rot_all, args, M, d_early_stop);
                });
                did_fused_k1 = true;
                return;
            }
#endif
            dim3 grid_mm(cum_cta, k_grid);
            exl3_dispatch_bits_verify(base_bits, [&]<int B>() {
                exl3_multi_splitk_6bit_kernel<false, B, NT><<<grid_mm, 128, 0, stream>>>(x_rot_all, args, partials, M, k_grid, d_early_stop);
            });
        }
    };
    if (nt) launch_body.template operator()<true>();
    else    launch_body.template operator()<false>();
    if (did_fused_k1) {
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    const int tot_red = M * cum_blk128;
    const int thr_red = (tot_red <= 128) ? 32 : 256;
    const int w_cta   = thr_red >> 5;
    const int red_blks = (tot_red + w_cta - 1) / w_cta;
    wht128_reduce_multi_svh_kernel<<<red_blks, thr_red, 0, stream>>>(partials, args, M, k_grid, d_early_stop);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Zero-materialization fused M=1 EXL3 GEMV + WHT128 + svh + per-CTA argmax (+ optional top-1 prob & block shortlist)
template <int K_BITS, bool NT, bool WITH_PROB = false>
__global__ __launch_bounds__(256)
void exl3_lm_head_argmax_stage1_kernel(
    const half* __restrict__ x_rot,       // [K]
    const uint16_t* __restrict__ trellis, // [K/16, N/16, 16*K_BITS]
    const half* __restrict__ svh,         // [N]
    float* __restrict__ block_vals,       // [num_blocks]
    int32_t* __restrict__ block_idx,      // [num_blocks]
    float* __restrict__ block_sumexp,     // [num_blocks] (used when WITH_PROB)
    const int32_t* __restrict__ d_block_ids, // optional [num_blocks] WHT-128 block indices
    int K, int N,
    int banned_tok = -1,
    const int32_t* __restrict__ d_early_stop = nullptr,
    bool mask_reserved_992_995 = false,
    int banned_tok2 = -1
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane_id = threadIdx.x & 31;
    const int blk128  = (d_block_ids != nullptr) ? d_block_ids[blockIdx.x] : static_cast<int>(blockIdx.x);
    const int n_tile  = blk128 * 8 + warp_id;
    const int n_tiles_total = N >> 4;
    if (n_tile >= n_tiles_total) return;

    const int total_kt = K >> 4;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_rot + tid_in_g * 2);

    Dq5LaneMeta m5(lane_id);
    Dq6LaneMeta m6(lane_id);
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tile_ptr = trellis_u32 + static_cast<size_t>(n_tile) * TILE_U32;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    Exl3HipLoops::exl3_hip_dot2_m1_loop<K_BITS, NT, false>(
        tile_ptr, kt_stride_u32, x_ptr0, 0, total_kt, lane_id, m5, m6, d0, d2);
#else
    if constexpr (K_BITS == 6) {
        const bool valid_b = (group_id == 0);
        for (int kt = 0; kt < total_kt; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
            const uint32_t b0 = valid_b ? __ldg(x_ptr0) : 0u;
            const uint32_t b1 = valid_b ? __ldg(x_ptr0 + 4) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
    } else if constexpr (K_BITS == 4) {
        const uint32_t* tp_lane = tile_ptr + lane_id;
        const bool valid_b = (group_id == 0);
        for (int kt = 0; kt < total_kt; ++kt) {
            uint32_t p_lo = ld_weight<NT>(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane_id, a0, a1, a2, a3);
            const uint32_t b0 = valid_b ? __ldg(x_ptr0) : 0u;
            const uint32_t b1 = valid_b ? __ldg(x_ptr0 + 4) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tp_lane += kt_stride_u32;
            x_ptr0  += 8;
        }
    } else {
        const bool valid_b = (group_id == 0);
        for (int kt = 0; kt < total_kt; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_bits_mma_a<K_BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
            const uint32_t b0 = valid_b ? __ldg(x_ptr0) : 0u;
            const uint32_t b1 = valid_b ? __ldg(x_ptr0 + 4) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
    }
#endif

    __shared__ float s_out[128];
    const int n_lo = warp_id * 16 + group_id;
    const int n_hi = n_lo + 8;
    if (tid_in_g == 0) {
        s_out[n_lo] = d0;
        s_out[n_hi] = d2;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int col4 = lane_id << 2;
        const int out_col = blk128 * 128 + col4;
        const float4 f = *reinterpret_cast<const float4*>(&s_out[col4]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        wht128_warp_f32(v0, v1, v2, v3, lane_id);

        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + out_col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        v0 *= __low2float(s0);
        v1 *= __high2float(s0);
        v2 *= __low2float(s1);
        v3 *= __high2float(s1);

        if (banned_tok >= 0 && (banned_tok >> 2) == (out_col >> 2)) {
            const int rem = banned_tok & 3;
            if (rem == 0) v0 = -3.402823466e+38f;
            else if (rem == 1) v1 = -3.402823466e+38f;
            else if (rem == 2) v2 = -3.402823466e+38f;
            else v3 = -3.402823466e+38f;
        }
        if (banned_tok2 >= 0 && (banned_tok2 >> 2) == (out_col >> 2)) {
            const int rem = banned_tok2 & 3;
            if (rem == 0) v0 = -3.402823466e+38f;
            else if (rem == 1) v1 = -3.402823466e+38f;
            else if (rem == 2) v2 = -3.402823466e+38f;
            else v3 = -3.402823466e+38f;
        }
        // Core v6 reserved Self-SoftCoT token IDs [992..995] (aligned 4-column group).
        if (mask_reserved_992_995 && N > 995 && out_col == 992) {
            v0 = -3.402823466e+38f;
            v1 = -3.402823466e+38f;
            v2 = -3.402823466e+38f;
            v3 = -3.402823466e+38f;
        }

        float bv = v0;
        int32_t bi = out_col;
        if (v1 > bv) { bv = v1; bi = out_col + 1; }
        if (v2 > bv) { bv = v2; bi = out_col + 2; }
        if (v3 > bv) { bv = v3; bi = out_col + 3; }

        if constexpr (WITH_PROB) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off, 32);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            float se = __expf(v0 - bv) + __expf(v1 - bv) + __expf(v2 - bv) + __expf(v3 - bv);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                se += __shfl_down_sync(0xFFFFFFFFu, se, off, 32);
            }
            if (lane_id == 0) {
                block_vals[blockIdx.x]   = bv;
                block_idx[blockIdx.x]    = bi;
                block_sumexp[blockIdx.x] = se;
            }
        } else {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov   = __shfl_down_sync(0xFFFFFFFFu, bv, off, 32);
                const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane_id == 0) {
                block_vals[blockIdx.x] = bv;
                block_idx[blockIdx.x]  = bi;
            }
        }
    }
}

__device__ __forceinline__ void exl3_online_lse_merge(
    float& bv, int32_t& bi, float& bl,
    float v, int32_t idx, float l)
{
    if (l <= 0.0f) return;
    if (bl <= 0.0f) {
        bv = v; bi = idx; bl = l;
        return;
    }
    if (v > bv) {
        bl = bl * __expf(bv - v) + l;
        bv = v;
        bi = idx;
    } else if (v == bv) {
        bl += l;
        if (idx < bi) bi = idx;
    } else {
        bl += l * __expf(v - bv);
    }
}

__global__ __launch_bounds__(256)
void exl3_lm_head_argmax_prob_stage2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idx,
    const float* __restrict__ block_sumexp,
    int32_t* __restrict__ out_argmax,
    float* __restrict__ out_prob,
    int num_blocks,
    const int32_t* __restrict__ d_early_stop = nullptr
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float bv = -3.402823466e+38f;
    int32_t bi = 0x7FFFFFFF;
    float bl = 0.0f;
    for (int i = tid; i < num_blocks; i += 256) {
        exl3_online_lse_merge(bv, bi, bl, block_vals[i], block_idx[i], block_sumexp[i]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov   = __shfl_down_sync(0xFFFFFFFFu, bv, off, 32);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off, 32);
        const float ol   = __shfl_down_sync(0xFFFFFFFFu, bl, off, 32);
        exl3_online_lse_merge(bv, bi, bl, ov, oi, ol);
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ float sl[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; sl[warp] = bl; }
    __syncthreads();
    if (tid == 0) {
        float fv = -3.402823466e+38f;
        int32_t fi = 0x7FFFFFFF;
        float fl = 0.0f;
        for (int w = 0; w < 8; ++w) {
            exl3_online_lse_merge(fv, fi, fl, sv[w], si[w], sl[w]);
        }
        out_argmax[0] = (fi == 0x7FFFFFFF) ? 0 : fi;
        if (out_prob != nullptr) {
            out_prob[0] = (fl > 0.0f && isfinite(fl)) ? (1.0f / fl) : 0.0f;
        }
    }
}

__global__ __launch_bounds__(256)
void exl3_lm_head_argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idx,
    int32_t* __restrict__ out_argmax,
    int num_blocks
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    for (int i = tid; i < num_blocks; i += 256) {
        const float v = block_vals[i];
        const int32_t idx = block_idx[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov   = __shfl_down_sync(0xFFFFFFFFu, bv, off, 32);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) { fv = sv[w]; fi = si[w]; }
        }
        out_argmax[0] = fi;
    }
}

void launch_exl3_linear_argmax_f32(
    const float* x_f32,
    void* scratch,
    const Exl3Linear& w,
    float* d_argmax_scratch,
    int32_t* d_out_argmax,
    cudaStream_t stream,
    int nt_override,
    int banned_tok,
    bool mask_reserved_992_995,
    int banned_tok2
) {
    const int n_blocks128 = w.out_features >> 7;
    if (n_blocks128 <= 0 || w.in_features <= 0) return;

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* x_rot = sb.alloc_typed<half>(static_cast<size_t>(w.in_features));
    Exl3MultiKernelArgs in_args{};
    in_args.count = 1;
    in_args.K = w.in_features;
    in_args.suh[0] = w.suh;
    const int in_warps = w.in_features >> 7;
    if (in_warps <= 64) {
        wht128_in_multi_f32_kernel<<<dim3(in_warps, 1), 32, 0, stream>>>(x_f32, in_args, x_rot, 1);
    } else {
        wht128_in_multi_f32_kernel<<<dim3((in_warps + 7) / 8, 1), 256, 0, stream>>>(x_f32, in_args, x_rot, 1);
    }

    float* block_vals = d_argmax_scratch;
    int32_t* block_idx = reinterpret_cast<int32_t*>(d_argmax_scratch + n_blocks128);
    const bool nt = (nt_override >= 0)
        ? nefon_nontemporal_weight_loads(1, nt_override)
        : (nefon_nontemporal_weight_loads(1, -1) || (n_blocks128 >= 1024));
    auto dispatch_s1 = [&]<bool NT>() {
        exl3_dispatch_bits_verify(w.bits, [&]<int B>() {
            exl3_lm_head_argmax_stage1_kernel<B, NT, false><<<n_blocks128, 256, 0, stream>>>(
                x_rot, w.trellis, w.svh, block_vals, block_idx, nullptr, nullptr, w.in_features, w.out_features, banned_tok, nullptr, mask_reserved_992_995, banned_tok2);
        });
    };
    if (nt) dispatch_s1.template operator()<true>();
    else    dispatch_s1.template operator()<false>();
    exl3_lm_head_argmax_stage2_kernel<<<1, 256, 0, stream>>>(block_vals, block_idx, d_out_argmax, n_blocks128);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_exl3_linear_argmax_prob_f32(
    const float* x_f32,
    void* scratch,
    const Exl3Linear& w,
    float* d_argmax_scratch,
    int32_t* d_out_argmax,
    float* d_out_prob,
    cudaStream_t stream,
    const int32_t* d_block_ids,
    int num_blocks,
    int nt_override,
    const int32_t* d_early_stop,
    bool mask_reserved_992_995
) {
    const int total_blocks128 = w.out_features >> 7;
    const int n_blocks = (d_block_ids != nullptr && num_blocks > 0)
        ? std::min(num_blocks, total_blocks128)
        : total_blocks128;
    if (n_blocks <= 0 || w.in_features <= 0) return;

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* x_rot = sb.alloc_typed<half>(static_cast<size_t>(w.in_features));
    Exl3MultiKernelArgs in_args{};
    in_args.count = 1;
    in_args.K = w.in_features;
    in_args.suh[0] = w.suh;
    const int in_warps = w.in_features >> 7;
    if (in_warps <= 64) {
        wht128_in_multi_f32_kernel<<<dim3(in_warps, 1), 32, 0, stream>>>(x_f32, in_args, x_rot, 1, d_early_stop);
    } else {
        wht128_in_multi_f32_kernel<<<dim3((in_warps + 7) / 8, 1), 256, 0, stream>>>(x_f32, in_args, x_rot, 1, d_early_stop);
    }

    float* block_vals = d_argmax_scratch;
    int32_t* block_idx = reinterpret_cast<int32_t*>(d_argmax_scratch + n_blocks);
    float* block_sumexp = d_argmax_scratch + 2 * n_blocks;
    const bool nt = (nt_override >= 0)
        ? nefon_nontemporal_weight_loads(1, nt_override)
        : (nefon_nontemporal_weight_loads(1, -1) || (n_blocks >= 1024));
    auto dispatch_s1 = [&]<bool NT>() {
        exl3_dispatch_bits_verify(w.bits, [&]<int B>() {
            exl3_lm_head_argmax_stage1_kernel<B, NT, true><<<n_blocks, 256, 0, stream>>>(
                x_rot, w.trellis, w.svh, block_vals, block_idx, block_sumexp,
                (d_block_ids != nullptr && num_blocks > 0) ? d_block_ids : nullptr,
                w.in_features, w.out_features, -1, d_early_stop, mask_reserved_992_995, -1);
        });
    };
    if (nt) dispatch_s1.template operator()<true>();
    else    dispatch_s1.template operator()<false>();
    exl3_lm_head_argmax_prob_stage2_kernel<<<1, 256, 0, stream>>>(
        block_vals, block_idx, block_sumexp, d_out_argmax, d_out_prob, n_blocks, d_early_stop);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 3. High-Bandwidth Fused MoE Decode/Verify (M in [1, 8], 256 experts, top-8, K=4)
//    Target: ~25 us/layer (~650-800 GB/s across all 82 SMs of RTX 3090!)
// ============================================================================

struct MoEExpertWorkItem {
    int32_t expert_id;
    int32_t count;        // 1..16 tokens routed to this expert
    int32_t tok_idx[16];
    int32_t slot_idx[16]; // 0 .. M*8 - 1
    float   weight[16];
};

// Step 3a-1: Parallel Router GEMV (256 experts + 1 shared gate = 257 CTAs across all 82 SMs -> ~2 us!)
// Each CTA computes 1 expert's FP32 dot product across K=2048 (256 threads x 8 halfs = 2048 coalesced!).
__global__ __launch_bounds__(256)
void moe_router_gemv_parallel_kernel(
    const half* __restrict__ x,                  // [M, 2048]
    const half* __restrict__ router_gate,        // [256, 2048]
    const half* __restrict__ shared_expert_gate, // [1, 2048]
    float* __restrict__ router_logits,           // [M, 256]
    float* __restrict__ shared_scale,            // [M]
    int M
) {
    const int row = blockIdx.x; // 0..255 = router_gate[row], 256 = shared_expert_gate
    const int tid = threadIdx.x; // 0..255
    const int col = tid * 8;

    const half* w_row = (row < 256)
        ? (router_gate + static_cast<size_t>(row) * ModelConfig::HIDDEN_SIZE)
        : shared_expert_gate;

    const uint4 wv = *reinterpret_cast<const uint4*>(w_row + col);
    half2 w0 = *reinterpret_cast<const half2*>(&wv.x), w1 = *reinterpret_cast<const half2*>(&wv.y);
    half2 w2 = *reinterpret_cast<const half2*>(&wv.z), w3 = *reinterpret_cast<const half2*>(&wv.w);
    float wf0 = __low2float(w0), wf1 = __high2float(w0), wf2 = __low2float(w1), wf3 = __high2float(w1);
    float wf4 = __low2float(w2), wf5 = __high2float(w2), wf6 = __low2float(w3), wf7 = __high2float(w3);

    __shared__ float s_red[8][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int m = 0; m < M; ++m) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + col);
        half2 x0 = *reinterpret_cast<const half2*>(&xv.x), x1 = *reinterpret_cast<const half2*>(&xv.y);
        half2 x2 = *reinterpret_cast<const half2*>(&xv.z), x3 = *reinterpret_cast<const half2*>(&xv.w);
        float acc = __low2float(x0)*wf0 + __high2float(x0)*wf1
                  + __low2float(x1)*wf2 + __high2float(x1)*wf3
                  + __low2float(x2)*wf4 + __high2float(x2)*wf5
                  + __low2float(x3)*wf6 + __high2float(x3)*wf7;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) s_red[warp][m] = acc;
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w][lane];
        if (row < 256) {
            router_logits[lane * 256 + row] = tot;
        } else {
            shared_scale[lane] = 1.0f / (1.0f + expf(-tot));
        }
    }
}

// Step 3a-2: Parallel Softmax + Parallel Warp-Shuffle Top-8 + Renormalize (ZERO serial O(2048) scan!)
__global__ __launch_bounds__(256)
void moe_softmax_top8_and_zero_kernel(
    const float* __restrict__ router_logits, // [M, 256]
    int32_t* __restrict__ topk_ids,          // [M, 8]
    float* __restrict__ topk_weights,        // [M, 8]
    MoEExpertWorkItem* __restrict__ items,
    int32_t* __restrict__ num_items,
    float* __restrict__ out_f32,             // [M, 2048] zeroed in-kernel only when M > 1!
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int e = threadIdx.x; // 0..255
    const int warp = e >> 5;   // 0..7
    const int lane = e & 31;

    if (M > 1) {
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * 2048 + e * 8 + 0) = z;
        *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * 2048 + e * 8 + 4) = z;
    }

    float v = router_logits[m * 256 + e];

    // Parallel block-max for softmax
    float mx = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    __shared__ float s_w[8];
    __shared__ int   s_wi[8];
    if (lane == 0) s_w[warp] = mx;
    __syncthreads();
    if (e < 8) {
        float val = s_w[e];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(0xFFu, val, off));
        if (e == 0) s_w[0] = val;
    }
    __syncthreads();

    float ex = expf(v - s_w[0]);
    float sm = ex;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_down_sync(0xFFFFFFFFu, sm, off);
    if (lane == 0) s_w[warp] = sm;
    __syncthreads();
    if (e < 8) {
        float val = s_w[e];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFu, val, off);
        if (e == 0) s_w[0] = 1.0f / val;
    }
    __syncthreads();

    float prob = ex * s_w[0];

    // Parallel 8-pass argmax across all 256 threads (~12x faster than serial 1-thread 2048 loop!)
    __shared__ int   s_best_id[8];
    __shared__ float s_best_val[8];
    __shared__ float s_wsum;
    if (e == 0) s_wsum = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = prob;
        int   bi = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_w[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (e == 0) {
            float gbv = s_w[0];
            int   gbi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_w[w] > gbv || (s_w[w] == gbv && s_wi[w] < gbi)) { gbv = s_w[w]; gbi = s_wi[w]; }
            }
            s_best_id[k] = gbi;
            s_best_val[k] = gbv;
            s_wsum += gbv;
        }
        __syncthreads();
        if (e == s_best_id[k]) prob = -2.0f;
    }

    if (e < 8) {
        const float inv_w = (s_wsum > 0.0f) ? (1.0f / s_wsum) : 1.0f;
        const float rw = s_best_val[e] * inv_w;
        const int bid = s_best_id[e];
        topk_ids[m * 8 + e] = bid;
        topk_weights[m * 8 + e] = rw;
        if (M == 1) {
            items[e].expert_id = bid;
            items[e].count = 1;
            items[e].tok_idx[0] = 0;
            items[e].slot_idx[0] = e;
            items[e].weight[0] = rw;
            if (e == 0) *num_items = 8;
        }
    }
}

__global__ __launch_bounds__(64)
void moe_build_worklist_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    MoEExpertWorkItem* __restrict__ items,
    int32_t* __restrict__ num_items,
    int M
) {
    if (threadIdx.x != 0) return;
    int count_items = 0;
    const int total_slots = M * 8;
    for (int s = 0; s < total_slots; ++s) {
        const int eid = topk_ids[s];
        const float w = topk_weights[s];
        const int tok = s >> 3;
        int found = -1;
        for (int j = 0; j < count_items; ++j) {
            if (items[j].expert_id == eid) { found = j; break; }
        }
        if (found < 0) {
            found = count_items++;
            items[found].expert_id = eid;
            items[found].count = 0;
        }
        int c = items[found].count++;
        items[found].tok_idx[c] = tok;
        items[found].slot_idx[c] = s;
        items[found].weight[c] = w;
    }
    *num_items = count_items;
}

// Step 3b: Rotate input x with suh + WHT-128 for ALL active experts (gate & up) + shared expert (gate & up)!
// Grid: (max_items + 1) x 2 (gate/up): item_idx == max_items is the shared expert!
// 16 warps (512 threads) = all 16 WHT-128 blocks of K=2048 in 1 CTA -> takes ~2 us total!
__global__ __launch_bounds__(512)
void moe_rotate_all_inputs_kernel(
    const half* __restrict__ x,              // [M, 2048]
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const half* __restrict__ gate_suh,       // [256, 2048]
    const half* __restrict__ up_suh,         // [256, 2048]
    const half* __restrict__ sh_gate_suh,    // [2048]
    const half* __restrict__ sh_up_suh,      // [2048]
    half* __restrict__ xrot_routed,          // [2, max_items, 8, 2048] (0=gate, 1=up)
    half* __restrict__ xrot_shared,          // [2, M, 2048]
    int max_items, int M
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    const int idx = blockIdx.x;    // 0 .. max_items-1 = routed, max_items = shared
    const int is_up = blockIdx.y;  // 0 = gate, 1 = up
    const int warp = threadIdx.x >> 5; // 0..15 (16 * 128 = 2048!)
    const int lane = threadIdx.x & 31;
    const int col = (warp << 7) + (lane << 2);

    if (idx == max_items) {
        const half* su = is_up ? sh_up_suh : sh_gate_suh;
        const uint2 sv = *reinterpret_cast<const uint2*>(su + col);
        half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        for (int m = 0; m < M; ++m) {
            const uint2 xv = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * K + col);
            half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), s0);
            half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), s1);
            float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
            wht128_warp_f32(v0, v1, v2, v3, lane);
            uint2 ov;
            half2 h0 = __floats2half2_rn(v0, v1);
            half2 h1 = __floats2half2_rn(v2, v3);
            ov.x = *reinterpret_cast<const uint32_t*>(&h0);
            ov.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(xrot_shared + (static_cast<size_t>(is_up) * M + m) * K + col) = ov;
        }
        return;
    }

    if (idx >= *num_items) return;
    const MoEExpertWorkItem& item = items[idx];
    const half* su = (is_up ? up_suh : gate_suh) + static_cast<size_t>(item.expert_id) * K;
    const uint2 sv = *reinterpret_cast<const uint2*>(su + col);
    half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    half2 s1 = *reinterpret_cast<const half2*>(&sv.y);

    const int c_stride = (M == 1) ? 1 : 8;
    half* dst_base = xrot_routed + (static_cast<size_t>(is_up) * max_items + idx) * (static_cast<size_t>(c_stride) * K);
    const int cnt = item.count;
    for (int c = 0; c < cnt; ++c) {
        const int tok = item.tok_idx[c];
        const uint2 xv = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(tok) * K + col);
        half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), s0);
        half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), s1);
        float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&h0);
        ov.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(dst_base + static_cast<size_t>(c) * K + col) = ov;
    }
}

// Step 3c: ULTRA-FAST ZERO-SMEM SPLIT-K MoE Gate + Up GEMM (ALL routed experts + shared expert in 1 LAUNCH!)
//   Grid: x = (max_items + 1) * 2  [routed gate/up + shared gate/up!]
//         y = 8  (8 blocks of 64 cols = 512 intermediate, 4 warps/CTA = 128 threads!)
//         z = 4  (K_GRID = 4 splits of K=2048 -> 32 kt/split -> 9*2*8*4 = 576 CTAs across 82 SMs!!)
//   ZERO Shared Memory! ZERO syncthreads! ZERO cudaMemset! ZERO atomicAdd!
//   Hits ~750-820 GB/s across all 82 SMs of RTX 3090!!
__global__ __launch_bounds__(128)
void moe_gate_up_zero_smem_splitk_kernel(
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const half* __restrict__ xrot_routed,     // [2, max_items, 8, 2048]
    const half* __restrict__ xrot_shared,     // [2, M, 2048]
    const uint16_t* __restrict__ gate_trellis,// [256, 128, 32, 64] (4 bpw)
    const uint16_t* __restrict__ up_trellis,  // [256, 128, 32, 64] (4 bpw)
    const uint16_t* __restrict__ sh_gate_tr,  // [128, 32, 96] (6 bpw)
    const uint16_t* __restrict__ sh_up_tr,    // [128, 32, 96] (6 bpw)
    float* __restrict__ partials_routed,      // [2, max_items, 4(k_grid), 8(C), 512]
    float* __restrict__ partials_shared,      // [2, 4(k_grid), M, 512]
    int max_items, int M
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int TOTAL_KT = K >> 4;                 // 128
    constexpr int N_TILES = N >> 4;                  // 32
    constexpr int K_GRID = 4;
    constexpr int KT_PER = TOTAL_KT / K_GRID;        // 32

    const int job   = blockIdx.x;
    const int is_up = job & 1;
    const int idx   = job >> 1; // 0 .. max_items-1 = routed, max_items = shared
    const int n_blk = blockIdx.y; // 0..7 (4 warps x 16 = 64 cols/CTA)
    const int ks    = blockIdx.z; // 0..3

    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;
    const int k_start = ks * KT_PER;
    const int k_end   = k_start + KT_PER;

    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    const int n_lo = n_tile * 16 + group_id;
    const int n_hi = n_lo + 8;

    if (idx == max_items) {
        // Shared expert (6 bpw!)
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(is_up ? sh_up_tr : sh_gate_tr);
        constexpr int TILE_U32 = 48;
        const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;

        const bool valid_b = (group_id < M);
        const half* x_base = xrot_shared + static_cast<size_t>(is_up) * M * K;
        const half* x_tok = valid_b ? (x_base + static_cast<size_t>(group_id) * K) : x_base;

        Dq6LaneMeta m6(lane);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t p_lo = __ldg(tile_ptr + lane);
        uint32_t p_hi = (lane < 16) ? __ldg(tile_ptr + 32 + lane) : 0u;

        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t* nxt_ptr = tile_ptr + kt_stride;
            uint32_t n_lo_w = 0u, n_hi_w = 0u;
            if (kt + 1 < k_end) {
                n_lo_w = __ldg(nxt_ptr + lane);
                if (lane < 16) n_hi_w = __ldg(nxt_ptr + 32 + lane);
            }
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
            const int kb = kt << 4;
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off0);
                b1 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off1);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            p_lo = n_lo_w; p_hi = n_hi_w; tile_ptr = nxt_ptr;
        }

        float* dst = partials_shared + (static_cast<size_t>(is_up) * K_GRID + ks) * M * N;
        if (m0 < M) { dst[static_cast<size_t>(m0) * N + n_lo] = d0; dst[static_cast<size_t>(m0) * N + n_hi] = d2; }
        if (m1 < M) { dst[static_cast<size_t>(m1) * N + n_lo] = d1; dst[static_cast<size_t>(m1) * N + n_hi] = d3; }
        return;
    }

    if (idx >= *num_items) return;
    const MoEExpertWorkItem& item = items[idx];
    const int C = item.count;
    const int eid = item.expert_id;
    const int c_stride = (M == 1) ? 1 : 8;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);

    constexpr int TILE_U32 = 32;
    const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
    const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;

    const bool valid_b = (group_id < C);
    const half* x_base = xrot_routed + (static_cast<size_t>(is_up) * max_items + idx) * (static_cast<size_t>(c_stride) * K);
    const half* x_tok = valid_b ? (x_base + static_cast<size_t>(group_id) * K) : x_base;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint32_t p_lo = __ldg(tile_ptr + lane);

    for (int kt = k_start; kt < k_end; ++kt) {
        const uint32_t* nxt_ptr = tile_ptr + kt_stride;
        uint32_t n_lo_w = (kt + 1 < k_end) ? __ldg(nxt_ptr + lane) : 0u;

        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);

        const int kb = kt << 4;
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off0);
            b1 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off1);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

        p_lo = n_lo_w;
        tile_ptr = nxt_ptr;
    }

    float* dst = partials_routed + ((static_cast<size_t>(is_up) * max_items + idx) * K_GRID + ks) * (static_cast<size_t>(c_stride) * N);
    if (m0 < C) { dst[static_cast<size_t>(m0) * N + n_lo] = d0; dst[static_cast<size_t>(m0) * N + n_hi] = d2; }
    if (m1 < C) { dst[static_cast<size_t>(m1) * N + n_lo] = d1; dst[static_cast<size_t>(m1) * N + n_hi] = d3; }
}

// Step 3d: Reduce K_GRID=4 + WHT-128(gate)*gate_svh + WHT-128(up)*up_svh -> SwiGLU * down_suh -> WHT-128!
// Handles BOTH all routed experts AND shared expert in ONE tiny ~2 us launch!
__global__ __launch_bounds__(128)
void moe_reduce_swiglu_down_rot_kernel(
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const float* __restrict__ partials_routed, // [2, max_items, 4, 8, 512]
    const float* __restrict__ partials_shared, // [2, 4, M, 512]
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    const half* __restrict__ sh_gate_svh,
    const half* __restrict__ sh_up_svh,
    const half* __restrict__ sh_down_suh,
    half* __restrict__ interm_routed,          // [M * 8, 512]
    half* __restrict__ interm_shared,          // [M, 512]
    int max_items, int M
) {
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int K_GRID = 4;

    const int idx = blockIdx.x;    // 0..max_items-1 = routed, max_items = shared
    const int warp = threadIdx.x >> 5; // 0..3 (4 * 128 = 512!)
    const int lane = threadIdx.x & 31;
    const int col = (warp << 7) + (lane << 2);

    auto silu = [](float v) { return v / (1.0f + expf(-v)); };

    if (idx == max_items) {
        const uint2 gsv = *reinterpret_cast<const uint2*>(sh_gate_svh + col);
        const uint2 usv = *reinterpret_cast<const uint2*>(sh_up_svh + col);
        const uint2 dsu = *reinterpret_cast<const uint2*>(sh_down_suh + col);
        half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
        half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
        half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

        for (int m = 0; m < M; ++m) {
            float g0 = 0, g1 = 0, g2 = 0, g3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
            #pragma unroll
            for (int ks = 0; ks < K_GRID; ++ks) {
                float4 gf = *reinterpret_cast<const float4*>(partials_shared + (0 * K_GRID + ks) * M * N + m * N + col);
                float4 uf = *reinterpret_cast<const float4*>(partials_shared + (1 * K_GRID + ks) * M * N + m * N + col);
                g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
                u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
            }
            wht128_warp_f32(g0, g1, g2, g3, lane);
            wht128_warp_f32(u0, u1, u2, u3, lane);

            float v0 = silu(g0 * __low2float(gs0))  * (u0 * __low2float(us0))  * __low2float(ds0);
            float v1 = silu(g1 * __high2float(gs0)) * (u1 * __high2float(us0)) * __high2float(ds0);
            float v2 = silu(g2 * __low2float(gs1))  * (u2 * __low2float(us1))  * __low2float(ds1);
            float v3 = silu(g3 * __high2float(gs1)) * (u3 * __high2float(us1)) * __high2float(ds1);
            wht128_warp_f32(v0, v1, v2, v3, lane);

            uint2 ov;
            half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
            ov.x = *reinterpret_cast<const uint32_t*>(&h0);
            ov.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(interm_shared + static_cast<size_t>(m) * N + col) = ov;
        }
        return;
    }

    if (idx >= *num_items) return;
    const MoEExpertWorkItem& item = items[idx];
    const int eid = item.expert_id;
    const int cnt = item.count;
    const int c_stride = (M == 1) ? 1 : 8;

    const uint2 gsv = *reinterpret_cast<const uint2*>(gate_svh + static_cast<size_t>(eid) * N + col);
    const uint2 usv = *reinterpret_cast<const uint2*>(up_svh   + static_cast<size_t>(eid) * N + col);
    const uint2 dsu = *reinterpret_cast<const uint2*>(down_suh + static_cast<size_t>(eid) * N + col);
    half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    for (int c = 0; c < cnt; ++c) {
        float g0 = 0, g1 = 0, g2 = 0, g3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        #pragma unroll
        for (int ks = 0; ks < K_GRID; ++ks) {
            float4 gf = *reinterpret_cast<const float4*>(
                partials_routed + ((0ULL * max_items + idx) * K_GRID + ks) * (static_cast<size_t>(c_stride) * N) + c * N + col);
            float4 uf = *reinterpret_cast<const float4*>(
                partials_routed + ((1ULL * max_items + idx) * K_GRID + ks) * (static_cast<size_t>(c_stride) * N) + c * N + col);
            g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
            u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
        }
        wht128_warp_f32(g0, g1, g2, g3, lane);
        wht128_warp_f32(u0, u1, u2, u3, lane);

        float v0 = silu(g0 * __low2float(gs0))  * (u0 * __low2float(us0))  * __low2float(ds0);
        float v1 = silu(g1 * __high2float(gs0)) * (u1 * __high2float(us0)) * __high2float(ds0);
        float v2 = silu(g2 * __low2float(gs1))  * (u2 * __low2float(us1))  * __low2float(ds1);
        float v3 = silu(g3 * __high2float(gs1)) * (u3 * __high2float(us1)) * __high2float(ds1);
        wht128_warp_f32(v0, v1, v2, v3, lane);

        uint2 ov;
        half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&h0);
        ov.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(interm_routed + static_cast<size_t>(item.slot_idx[c]) * N + col) = ov;
    }
}

// ============================================================================
// M=1 Ultra-Fast Zero-Barrier MoE Kernel Suite!
//   1. moe_router_gemv_m1_splitk_kernel: 514 CTAs (2 splits x 257 rows) -> ~2.0 us!
//   2. moe_softmax_top8_m1_warp_kernel:  1 warp (32 threads, 8 elems/lane, ZERO Smem, ZERO syncthreads!) -> ~1.6 us!
//   3. moe_rotate_all_m1_kernel:         72 CTAs (4 chunks x 18 projs) reading topk_ids directly!
//   4. moe_gate_up_m1_shared_first_kernel: 6-bpw shared scheduled FIRST (job 0..1), n_blk in blockIdx.x!
//   5. moe_reduce_swiglu_m1_36cta_kernel: 36 CTAs (4 WHT blocks x 9 experts, 1 warp/CTA) -> ~1.8 us!
//   6. moe_down_m1_zero_smem_splitk_kernel: 6-bpw shared scheduled FIRST (e_slot==0), n_blk in blockIdx.x!
// ============================================================================
__global__ __launch_bounds__(128)
void moe_router_gemv_m1_splitk_kernel(
    const half* __restrict__ x,                  // [2048]
    const half* __restrict__ router_gate,        // [256, 2048]
    const half* __restrict__ shared_expert_gate, // [1, 2048]
    float* __restrict__ router_partials          // [2, 257]
) {
    const int ks  = blockIdx.x; // 0..1 (1024 cols each = 128 threads x 8 halfs!)
    const int row = blockIdx.y; // 0..256
    const int tid = threadIdx.x;
    const int col = ks * 1024 + tid * 8;

    const half* w_row = (row < 256)
        ? (router_gate + static_cast<size_t>(row) * ModelConfig::HIDDEN_SIZE)
        : shared_expert_gate;

    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + col));
#if defined(__HIP_PLATFORM_AMD__)
    float acc = dot2_f16_acc(wv.x, xv.x,
                dot2_f16_acc(wv.y, xv.y,
                dot2_f16_acc(wv.z, xv.z,
                dot2_f16_acc(wv.w, xv.w, 0.0f))));
#else
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
    const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
    const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
    float acc = x0.x*w0.x + x0.y*w0.y + x1.x*w1.x + x1.y*w1.y
              + x2.x*w2.x + x2.y*w2.y + x3.x*w3.x + x3.y*w3.y;
#endif
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s_red[4];
    if ((tid & 31) == 0) s_red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        router_partials[ks * 257 + row] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    }
}

__global__ __launch_bounds__(32)
void moe_softmax_top8_m1_warp_kernel(
    const float* __restrict__ router_partials, // [2, 257]
    int32_t* __restrict__ topk_ids,            // [8]
    float* __restrict__ topk_weights,          // [8]
    float* __restrict__ shared_scale           // [1]
) {
    // Exact mathematical identity: renorm(softmax(v)[top8]) == softmax(v[top8])!
    // Skips 256 expf + global max + global sum completely -> ONLY 8 expf at the end!
    const int lane = threadIdx.x; // 0..31 -> owns 8 experts: lane + j*32 (j=0..7)
    float vals[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = j * 32 + lane;
        vals[j] = router_partials[e] + router_partials[257 + e];
    }
    if (lane == 0) {
        float sg = router_partials[256] + router_partials[257 + 256];
        shared_scale[0] = 1.0f / (1.0f + expf(-sg));
    }

    int   best_ids[8];
    float best_logits[8];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = -1e30f;
        int   bi = 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int e = j * 32 + lane;
            if (vals[j] > bv || (vals[j] == bv && e < bi)) { bv = vals[j]; bi = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        best_ids[k]    = bi;
        best_logits[k] = bv;
        if ((bi & 31) == lane) vals[bi >> 5] = -1e30f;
    }

    if (lane < 8) {
        // Softmax over just the 8 winning logits (best_logits[0] is the max!)
        const float mx = best_logits[0];
        const float my_e = expf(best_logits[lane] - mx);
        float w_sum = my_e;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w_sum += __shfl_xor_sync(0xFFu, w_sum, off, 8);
        topk_ids[lane]     = best_ids[lane];
        topk_weights[lane] = my_e / w_sum;
    }
}

__global__ __launch_bounds__(32)
void moe_shared_swiglu_rot_m1_kernel(
    const float* __restrict__ sh_gate_f32, // [512]
    const float* __restrict__ sh_up_f32,   // [512]
    const half* __restrict__ sh_down_suh,  // [512]
    half* __restrict__ sh_interm_rot       // [512]
) {
    const int nb = blockIdx.x; // 0..3 (128 cols each)
    const int lane = threadIdx.x; // 0..31
    const int col = (nb << 7) + (lane << 2);

    float4 gf = *reinterpret_cast<const float4*>(sh_gate_f32 + col);
    float4 uf = *reinterpret_cast<const float4*>(sh_up_f32 + col);
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(sh_down_suh + col));
    half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x);
    half2 ds1 = *reinterpret_cast<const half2*>(&dsu.y);
    auto silu = [](float v) { return v / (1.0f + expf(-v)); };

    float v0 = silu(gf.x) * uf.x * __low2float(ds0);
    float v1 = silu(gf.y) * uf.y * __high2float(ds0);
    float v2 = silu(gf.z) * uf.z * __low2float(ds1);
    float v3 = silu(gf.w) * uf.w * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(sh_interm_rot + col) = ov;
}

// Fused Shared Expert Split-K Reduce + WHT-128(gate/up) * svh + SwiGLU * down_suh + WHT-128 -> sh_interm_rot!
// Replaces BOTH wht128_reduce_multi_svh_kernel AND moe_shared_swiglu_rot_m1/batch_kernel (-40 launches!)
__global__ __launch_bounds__(32)
void moe_shared_reduce_swiglu_rot_kernel(
    const float* __restrict__ partials,    // [k_grid, M, 1024] (0..511=gate, 512..1023=up)
    const half* __restrict__ sh_gate_svh,  // [512]
    const half* __restrict__ sh_up_svh,    // [512]
    const half* __restrict__ sh_down_suh,  // [512]
    half* __restrict__ sh_interm_rot,      // [M, 512]
    int M, int k_grid
) {
    constexpr int N = ModelConfig::SHARED_INTERMEDIATE; // 512
    constexpr int TOTAL_N = 2 * N;                      // 1024
    const int nb   = blockIdx.x; // 0..3
    const int m    = blockIdx.y; // 0..M-1
    const int lane = threadIdx.x;
    const int col  = (nb << 7) + (lane << 2);

    const size_t ks_stride = static_cast<size_t>(M) * TOTAL_N;
    const size_t base_g = static_cast<size_t>(m) * TOTAL_N + col;
    const size_t base_u = base_g + N;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (int ks = 0; ks < k_grid; ++ks) {
        float4 gf = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base_g);
        float4 uf = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base_u);
        g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
        u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
    }
    wht128_warp_f32(g0, g1, g2, g3, lane);
    wht128_warp_f32(u0, u1, u2, u3, lane);

    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(sh_gate_svh + col));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(sh_up_svh   + col));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(sh_down_suh + col));
    const half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    const half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    const half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    float v0 = silu(g0 * __low2float(gs0))  * (u0 * __low2float(us0))  * __low2float(ds0);
    float v1 = silu(g1 * __high2float(gs0)) * (u1 * __high2float(us0)) * __high2float(ds0);
    float v2 = silu(g2 * __low2float(gs1))  * (u2 * __low2float(us1))  * __low2float(ds1);
    float v3 = silu(g3 * __high2float(gs1)) * (u3 * __high2float(us1)) * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(sh_interm_rot + static_cast<size_t>(m) * N + col) = ov;
}

// Fused Top-8 (ZERO stack spill, 0 local memory!) + Routed Input WHT128 Rotation in ONE 64-CTA Launch!
__global__ __launch_bounds__(128)
void moe_top8_and_rotate_routed_m1_kernel(
    const float* __restrict__ router_partials, // [2, 257] (2 KiB L2-resident!)
    const half* __restrict__ x,                // [2048]
    const half* __restrict__ gate_suh,         // [256, 2048]
    const half* __restrict__ up_suh,           // [256, 2048]
    int32_t* __restrict__ topk_ids,            // [8]
    float* __restrict__ topk_weights,          // [8]
    float* __restrict__ shared_scale,          // [1]
    half* __restrict__ xrot_routed             // [16, 2048]
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    const int chunk = blockIdx.x; // 0..3 (512 cols)
    const int job   = blockIdx.y; // 0..15
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;

    __shared__ int32_t s_topk_ids[8];
    __shared__ float   s_topk_logits[8];

    // Warp 0 finds exact Top-8 in pure registers (ZERO dynamic array indexing -> 0 bytes local stack!)
    if (warp == 0) {
        float v0 = __ldg(router_partials + 0*32 + lane) + __ldg(router_partials + 257 + 0*32 + lane);
        float v1 = __ldg(router_partials + 1*32 + lane) + __ldg(router_partials + 257 + 1*32 + lane);
        float v2 = __ldg(router_partials + 2*32 + lane) + __ldg(router_partials + 257 + 2*32 + lane);
        float v3 = __ldg(router_partials + 3*32 + lane) + __ldg(router_partials + 257 + 3*32 + lane);
        float v4 = __ldg(router_partials + 4*32 + lane) + __ldg(router_partials + 257 + 4*32 + lane);
        float v5 = __ldg(router_partials + 5*32 + lane) + __ldg(router_partials + 257 + 5*32 + lane);
        float v6 = __ldg(router_partials + 6*32 + lane) + __ldg(router_partials + 257 + 6*32 + lane);
        float v7 = __ldg(router_partials + 7*32 + lane) + __ldg(router_partials + 257 + 7*32 + lane);

        if (blockIdx.x == 0 && blockIdx.y == 0 && lane == 0) {
            float sg = __ldg(router_partials + 256) + __ldg(router_partials + 257 + 256);
            shared_scale[0] = 1.0f / (1.0f + __expf(-sg));
        }

        auto lane_best = [&](float& mv, int& mi) {
            mv = v0; mi = lane;
            if (v1 > mv) { mv = v1; mi = 32 + lane; }
            if (v2 > mv) { mv = v2; mi = 64 + lane; }
            if (v3 > mv) { mv = v3; mi = 96 + lane; }
            if (v4 > mv) { mv = v4; mi = 128 + lane; }
            if (v5 > mv) { mv = v5; mi = 160 + lane; }
            if (v6 > mv) { mv = v6; mi = 192 + lane; }
            if (v7 > mv) { mv = v7; mi = 224 + lane; }
        };

        float my_v; int my_i;
        lane_best(my_v, my_i);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = my_v;
            int   bi = my_i;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_topk_ids[k]    = bi;
                s_topk_logits[k] = bv;
            }
            if ((bi & 31) == lane) {
                const int blk = bi >> 5;
                if (blk == 0) v0 = -1e30f;
                else if (blk == 1) v1 = -1e30f;
                else if (blk == 2) v2 = -1e30f;
                else if (blk == 3) v3 = -1e30f;
                else if (blk == 4) v4 = -1e30f;
                else if (blk == 5) v5 = -1e30f;
                else if (blk == 6) v6 = -1e30f;
                else               v7 = -1e30f;
                lane_best(my_v, my_i);
            }
        }
        __syncwarp();
        if (blockIdx.x == 0 && blockIdx.y == 0 && lane < 8) {
            const float mx = s_topk_logits[0];
            const float my_e = __expf(s_topk_logits[lane] - mx);
            float w_sum = my_e;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) w_sum += __shfl_xor_sync(0xFFu, w_sum, off, 8);
            topk_ids[lane]     = s_topk_ids[lane];
            topk_weights[lane] = my_e / w_sum;
        }
    }
    __syncthreads();

    const int e = job >> 1;
    const int is_up = job & 1;
    const int eid = s_topk_ids[e];
    const int col = ((chunk * 4 + warp) << 7) + (lane << 2);
    const half* su = (is_up ? up_suh : gate_suh) + static_cast<size_t>(eid) * K;

    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + col));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(su + col));
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));
    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(xrot_routed + static_cast<size_t>(job) * K + col) = ov;
}

// 100% PURE 4-BPW Routed MoE Gate+Up (hoisted tile_ptr+lane and x_ptr0 -> 0 address overhead!)
// Grid: x = 8 (n_blk), y = 4 (K_GRID=4), z = 16 (job) -> 512 CTAs!
template <bool NT>
__global__ __launch_bounds__(128)
void moe_gate_up_m1_routed_4bit_kernel(
    const int32_t* __restrict__ topk_ids,     // [8]
    const half* __restrict__ xrot_routed,     // [16, 2048]
    const uint16_t* __restrict__ gate_trellis,// [256, 128, 32, 64]
    const uint16_t* __restrict__ up_trellis,  // [256, 128, 32, 64]
    float* __restrict__ partials_routed       // [16, 4, 512]
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int TOTAL_KT = K >> 4;                 // 128
    constexpr int N_TILES = N >> 4;                  // 32
    constexpr int K_GRID = 4;
    constexpr int KT_PER = TOTAL_KT / K_GRID;        // 32

    const int n_blk = blockIdx.x; // 0..7
    const int ks    = blockIdx.y; // 0..3
    const int job   = blockIdx.z; // 0..15
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;
    const bool valid_b = (group_id == 0);

    const int e = job >> 1;
    const int is_up = job & 1;
    const int eid = topk_ids[e];
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
        xrot_routed + static_cast<size_t>(job) * K + (k_start << 4) + k_off0);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);

    constexpr int TILE_U32 = 32;
    const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
    const uint32_t* tp_lane = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32 + lane;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    (void)valid_b;
    for (int i = 0; i < KT_PER; ++i) {
        uint32_t p_lo = ld_weight<NT>(tp_lane);
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
        const uint32_t b0 = __ldg(x_ptr0);
        const uint32_t b1 = __ldg(x_ptr0 + 4);
        d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
        d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
        tp_lane += kt_stride;
        x_ptr0  += 8;
    }
    d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
    d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
#else
    for (int i = 0; i < KT_PER; ++i) {
        uint32_t p_lo = ld_weight<NT>(tp_lane);
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = __ldg(x_ptr0);
            b1 = __ldg(x_ptr0 + 4);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        tp_lane += kt_stride;
        x_ptr0  += 8;
    }
#endif

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = partials_routed + (static_cast<size_t>(job) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}

__global__ __launch_bounds__(32)
void moe_reduce_swiglu_routed_m1_kernel(
    const int32_t* __restrict__ topk_ids,     // [8]
    const float* __restrict__ partials_routed,// [16, 4, 512]
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    half* __restrict__ interm_routed          // [8, 512]
) {
    constexpr int N = ModelConfig::MOE_INTERMEDIATE;
    constexpr int K_GRID = 4;
    const int nb   = blockIdx.x; // 0..3
    const int e    = blockIdx.y; // 0..7
    const int lane = threadIdx.x;
    const int col  = (nb << 7) + (lane << 2);

    const int job_g = e * 2 + 0;
    const int job_u = e * 2 + 1;
    float g0 = 0, g1 = 0, g2 = 0, g3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
    #pragma unroll
    for (int ks = 0; ks < K_GRID; ++ks) {
        float4 gf = *reinterpret_cast<const float4*>(partials_routed + (static_cast<size_t>(job_g) * K_GRID + ks) * N + col);
        float4 uf = *reinterpret_cast<const float4*>(partials_routed + (static_cast<size_t>(job_u) * K_GRID + ks) * N + col);
        g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
        u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
    }
    wht128_warp_f32(g0, g1, g2, g3, lane);
    wht128_warp_f32(u0, u1, u2, u3, lane);

    const int eid = topk_ids[e];
    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gate_svh + static_cast<size_t>(eid) * N + col));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(up_svh   + static_cast<size_t>(eid) * N + col));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(down_suh + static_cast<size_t>(eid) * N + col));
    half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    auto silu = [](float v) { return v / (1.0f + expf(-v)); };
    float v0 = silu(g0 * __low2float(gs0))  * (u0 * __low2float(us0))  * __low2float(ds0);
    float v1 = silu(g1 * __high2float(gs0)) * (u1 * __high2float(us0)) * __high2float(ds0);
    float v2 = silu(g2 * __low2float(gs1))  * (u2 * __low2float(us1))  * __low2float(ds1);
    float v3 = silu(g3 * __high2float(gs1)) * (u3 * __high2float(us1)) * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(interm_routed + static_cast<size_t>(e) * N + col) = ov;
}

// 100% PURE 4-BPW Routed MoE Down (hoisted tile_ptr+lane & x_ptr0, blockIdx.x=n_blk for DRAM locality!)
// Grid: x = 32 (n_blk), y = 2 (K_GRID=2), z = 8 (e) -> 512 CTAs!
template <bool NT>
__global__ __launch_bounds__(128)
void moe_down_m1_routed_4bit_kernel(
    const half* __restrict__ interm_routed,   // [8, 512]
    const int32_t* __restrict__ topk_ids,     // [8]
    const uint16_t* __restrict__ down_trellis,// [256, 32, 128, 64]
    float* __restrict__ down_partials         // [8, 2, 2048]
) {
    constexpr int K = ModelConfig::MOE_INTERMEDIATE;
    constexpr int N = ModelConfig::HIDDEN_SIZE;
    constexpr int TOTAL_KT = K >> 4;       // 32
    constexpr int N_TILES_TOTAL = N >> 4;  // 128
    constexpr int K_GRID = 2;
    constexpr int KT_PER = TOTAL_KT / K_GRID; // 16

    const int n_blk = blockIdx.x; // 0..31
    const int ks    = blockIdx.y; // 0..1
    const int e     = blockIdx.z; // 0..7
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;
    const bool valid_b = (group_id == 0);

    const int eid = topk_ids[e];
    constexpr int TILE_U32 = 32;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        down_trellis + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
    const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
    const uint32_t* tp_lane = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * TILE_U32 + lane;
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
        interm_routed + static_cast<size_t>(e) * K + (k_start << 4) + k_off0);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    (void)valid_b;
    for (int i = 0; i < KT_PER; ++i) {
        uint32_t cur_w = ld_weight<NT>(tp_lane);
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
        const uint32_t b0 = __ldg(x_ptr0);
        const uint32_t b1 = __ldg(x_ptr0 + 4);
        d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
        d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
        tp_lane += kt_stride;
        x_ptr0  += 8;
    }
    d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
    d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
#else
    for (int i = 0; i < KT_PER; ++i) {
        uint32_t cur_w = ld_weight<NT>(tp_lane);
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = __ldg(x_ptr0);
            b1 = __ldg(x_ptr0 + 4);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        tp_lane += kt_stride;
        x_ptr0  += 8;
    }
#endif

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = down_partials + (static_cast<size_t>(e) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}

__global__ __launch_bounds__(256)
void moe_down_m1_routed_plus_shared_sum_kernel(
    const float* __restrict__ down_partials, // [8, 2, 2048]
    const float* __restrict__ shared_out_f32,// [2048] (pre-computed in parallel on stream_aux!)
    const int32_t* __restrict__ topk_ids,    // [8]
    const float* __restrict__ topk_weights,  // [8]
    const float* __restrict__ shared_scale,  // [1]
    const half* __restrict__ down_svh,       // [256, 2048]
    float* __restrict__ out_f32              // [2048]
) {
    constexpr int N = ModelConfig::HIDDEN_SIZE;
    const int n_block = blockIdx.x; // 0..15
    const int e      = threadIdx.x >> 5; // 0..7
    const int lane   = threadIdx.x & 31;
    const int col4   = lane << 2;
    const int out_col = n_block * 128 + col4;

    float4 f0 = *reinterpret_cast<const float4*>(down_partials + (static_cast<size_t>(e) * 2 + 0) * N + out_col);
    float4 f1 = *reinterpret_cast<const float4*>(down_partials + (static_cast<size_t>(e) * 2 + 1) * N + out_col);
    float v0 = f0.x + f1.x, v1 = f0.y + f1.y, v2 = f0.z + f1.z, v3 = f0.w + f1.w;
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(down_svh + static_cast<size_t>(topk_ids[e]) * N + out_col));
    half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float w = topk_weights[e];
    v0 *= __low2float(s0)  * w;
    v1 *= __high2float(s0) * w;
    v2 *= __low2float(s1)  * w;
    v3 *= __high2float(s1) * w;

    __shared__ float s_exp[8][128];
    *reinterpret_cast<float4*>(&s_exp[e][col4]) = make_float4(v0, v1, v2, v3);
    __syncthreads();

    if (e == 0) {
        const float sc = shared_scale[0];
        float4 sh = *reinterpret_cast<const float4*>(shared_out_f32 + out_col);
        float t0 = sh.x * sc, t1 = sh.y * sc, t2 = sh.z * sc, t3 = sh.w * sc;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 ef = *reinterpret_cast<const float4*>(&s_exp[i][col4]);
            t0 += ef.x; t1 += ef.y; t2 += ef.z; t3 += ef.w;
        }
        *reinterpret_cast<float4*>(out_f32 + out_col) = make_float4(t0, t1, t2, t3);
    }
}

// Fused Top-8 + All-18 Input WHT128 Rotation (job 0=sh_gate, 1=sh_up, 2..17=routed gate/up)
// Eliminates separate 1-warp moe_softmax_top8_m1_warp_kernel launch on single-stream M=1 (-40 launches/tok!).
__global__ __launch_bounds__(128)
void moe_top8_and_rotate_all_m1_kernel(
    const float* __restrict__ router_partials, // [2, 257]
    const half* __restrict__ x,                // [2048]
    const half* __restrict__ gate_suh,         // [256, 2048]
    const half* __restrict__ up_suh,           // [256, 2048]
    const half* __restrict__ sh_gate_suh,      // [2048]
    const half* __restrict__ sh_up_suh,        // [2048]
    int32_t* __restrict__ topk_ids,            // [8]
    float* __restrict__ topk_weights,          // [8]
    float* __restrict__ shared_scale,          // [1]
    half* __restrict__ xrot_all                // [18, 2048]
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    const int chunk = blockIdx.x; // 0..3 (512 cols)
    const int job   = blockIdx.y; // 0..17
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;

    __shared__ int32_t s_topk_ids[8];
    __shared__ float   s_topk_logits[8];

    const bool need_topk = (job >= 2) || (blockIdx.x == 0 && job == 0);
    if (need_topk && warp == 0) {
        float v0 = __ldg(router_partials + 0*32 + lane) + __ldg(router_partials + 257 + 0*32 + lane);
        float v1 = __ldg(router_partials + 1*32 + lane) + __ldg(router_partials + 257 + 1*32 + lane);
        float v2 = __ldg(router_partials + 2*32 + lane) + __ldg(router_partials + 257 + 2*32 + lane);
        float v3 = __ldg(router_partials + 3*32 + lane) + __ldg(router_partials + 257 + 3*32 + lane);
        float v4 = __ldg(router_partials + 4*32 + lane) + __ldg(router_partials + 257 + 4*32 + lane);
        float v5 = __ldg(router_partials + 5*32 + lane) + __ldg(router_partials + 257 + 5*32 + lane);
        float v6 = __ldg(router_partials + 6*32 + lane) + __ldg(router_partials + 257 + 6*32 + lane);
        float v7 = __ldg(router_partials + 7*32 + lane) + __ldg(router_partials + 257 + 7*32 + lane);

        if (blockIdx.x == 0 && job == 0 && lane == 0) {
            float sg = __ldg(router_partials + 256) + __ldg(router_partials + 257 + 256);
            shared_scale[0] = 1.0f / (1.0f + __expf(-sg));
        }

        auto lane_best = [&](float& mv, int& mi) {
            mv = v0; mi = lane;
            if (v1 > mv) { mv = v1; mi = 32 + lane; }
            if (v2 > mv) { mv = v2; mi = 64 + lane; }
            if (v3 > mv) { mv = v3; mi = 96 + lane; }
            if (v4 > mv) { mv = v4; mi = 128 + lane; }
            if (v5 > mv) { mv = v5; mi = 160 + lane; }
            if (v6 > mv) { mv = v6; mi = 192 + lane; }
            if (v7 > mv) { mv = v7; mi = 224 + lane; }
        };

        float my_v; int my_i;
        lane_best(my_v, my_i);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = my_v;
            int   bi = my_i;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_topk_ids[k]    = bi;
                s_topk_logits[k] = bv;
            }
            if ((bi & 31) == lane) {
                const int blk = bi >> 5;
                if (blk == 0) v0 = -1e30f;
                else if (blk == 1) v1 = -1e30f;
                else if (blk == 2) v2 = -1e30f;
                else if (blk == 3) v3 = -1e30f;
                else if (blk == 4) v4 = -1e30f;
                else if (blk == 5) v5 = -1e30f;
                else if (blk == 6) v6 = -1e30f;
                else               v7 = -1e30f;
                lane_best(my_v, my_i);
            }
        }
        __syncwarp();
        if (blockIdx.x == 0 && job == 0 && lane < 8) {
            const float mx = s_topk_logits[0];
            const float my_e = __expf(s_topk_logits[lane] - mx);
            float w_sum = my_e;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) w_sum += __shfl_xor_sync(0xFFu, w_sum, off, 8);
            topk_ids[lane]     = s_topk_ids[lane];
            topk_weights[lane] = my_e / w_sum;
        }
    }
    __syncthreads();

    const int col = ((chunk * 4 + warp) << 7) + (lane << 2);
    const half* su = nullptr;
    if (job == 0) su = sh_gate_suh;
    else if (job == 1) su = sh_up_suh;
    else {
        const int e = (job - 2) >> 1;
        const int is_up = job & 1;
        const int eid = s_topk_ids[e];
        su = (is_up ? up_suh : gate_suh) + static_cast<size_t>(eid) * K;
    }

    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + col));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(su + col));
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));
    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(xrot_all + static_cast<size_t>(job) * K + col) = ov;
}

#if defined(__HIP_PLATFORM_AMD__)
// Fused M=1 Router GEMV + Top-8 epilogue (replaces moe_router_gemv_m1_splitk_kernel +
// the Top-8/Softmax part of moe_top8_and_rotate_all_m1_kernel in ONE launch).
// Grid: 257 CTAs x 256 threads (one CTA per router row incl. shared gate; the two 128-thread
// halves compute the two split-K partials in parallel, preserving the baseline FP32
// accumulation order). The last CTA detects completion via a self-resetting device counter
// and runs the exact Top-8 + softmax + shared-gate sigmoid epilogue.
__device__ unsigned int g_moe_router_m1_done = 0u;

__device__ __forceinline__ float moe_router_ld_acq_f32(const float* p) {
    return __hip_atomic_load(const_cast<float*>(p), __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__global__ __launch_bounds__(256)
void moe_router_top8_m1_hip_fused_kernel(
    const half* __restrict__ x,                  // [2048]
    const half* __restrict__ router_gate,        // [256, 2048]
    const half* __restrict__ shared_expert_gate, // [1, 2048]
    float* __restrict__ router_logits,           // [257] scratch
    int32_t* __restrict__ topk_ids,              // [8]
    float* __restrict__ topk_weights,            // [8]
    float* __restrict__ shared_scale             // [1]
) {
    const int row  = blockIdx.x; // 0..256
    const int tid  = threadIdx.x; // 0..255 = 2 split-K halves x 128 threads
    const int ks   = tid >> 7;    // 0..1
    const int t    = tid & 127;
    const int col  = ks * 1024 + t * 8;
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;

    const half* w_row = (row < 256)
        ? (router_gate + static_cast<size_t>(row) * ModelConfig::HIDDEN_SIZE)
        : shared_expert_gate;

    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + col));
    float acc = dot2_f16_acc(wv.x, xv.x,
                dot2_f16_acc(wv.y, xv.y,
                dot2_f16_acc(wv.z, xv.z,
                dot2_f16_acc(wv.w, xv.w, 0.0f))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);

    __shared__ float   s_red[8];
    __shared__ int32_t s_topk_ids[8];
    __shared__ float   s_topk_logits[8];
    __shared__ int     s_is_last;

    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float p0 = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        const float p1 = s_red[4] + s_red[5] + s_red[6] + s_red[7];
        router_logits[row] = p0 + p1;
        __threadfence();
        const unsigned old = atomicAdd(&g_moe_router_m1_done, 1u);
        s_is_last = (old == gridDim.x - 1u) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (tid == 0) __hip_atomic_store(&g_moe_router_m1_done, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    if (warp != 0) return;

    const float v0 = moe_router_ld_acq_f32(router_logits + 0 * 32 + lane);
    const float v1 = moe_router_ld_acq_f32(router_logits + 1 * 32 + lane);
    const float v2 = moe_router_ld_acq_f32(router_logits + 2 * 32 + lane);
    const float v3 = moe_router_ld_acq_f32(router_logits + 3 * 32 + lane);
    const float v4 = moe_router_ld_acq_f32(router_logits + 4 * 32 + lane);
    const float v5 = moe_router_ld_acq_f32(router_logits + 5 * 32 + lane);
    const float v6 = moe_router_ld_acq_f32(router_logits + 6 * 32 + lane);
    const float v7 = moe_router_ld_acq_f32(router_logits + 7 * 32 + lane);

    if (lane == 0) {
        const float sg = moe_router_ld_acq_f32(router_logits + 256);
        shared_scale[0] = 1.0f / (1.0f + __expf(-sg));
    }

    float w0 = v0, w1 = v1, w2 = v2, w3 = v3, w4 = v4, w5 = v5, w6 = v6, w7 = v7;
    auto lane_best = [&](float& mv, int& mi) {
        mv = w0; mi = lane;
        if (w1 > mv) { mv = w1; mi = 32 + lane; }
        if (w2 > mv) { mv = w2; mi = 64 + lane; }
        if (w3 > mv) { mv = w3; mi = 96 + lane; }
        if (w4 > mv) { mv = w4; mi = 128 + lane; }
        if (w5 > mv) { mv = w5; mi = 160 + lane; }
        if (w6 > mv) { mv = w6; mi = 192 + lane; }
        if (w7 > mv) { mv = w7; mi = 224 + lane; }
    };

    float my_v; int my_i;
    lane_best(my_v, my_i);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = my_v;
        int   bi = my_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_topk_ids[k]    = bi;
            s_topk_logits[k] = bv;
        }
        if ((bi & 31) == lane) {
            const int blk = bi >> 5;
            if (blk == 0) w0 = -1e30f;
            else if (blk == 1) w1 = -1e30f;
            else if (blk == 2) w2 = -1e30f;
            else if (blk == 3) w3 = -1e30f;
            else if (blk == 4) w4 = -1e30f;
            else if (blk == 5) w5 = -1e30f;
            else if (blk == 6) w6 = -1e30f;
            else              w7 = -1e30f;
            lane_best(my_v, my_i);
        }
    }
    __syncwarp();
    if (lane < 8) {
        const float mx = s_topk_logits[0];
        const float my_e = __expf(s_topk_logits[lane] - mx);
        float w_sum = my_e;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w_sum += __shfl_xor_sync(0xFFu, w_sum, off, 8);
        topk_ids[lane]     = s_topk_ids[lane];
        topk_weights[lane] = my_e / w_sum;
    }
}
#endif

// 72-CTA M=1 input rotation (4 chunks x 18 projs: job 0=sh_gate, 1=sh_up, 2..17=routed gate/up)
__global__ __launch_bounds__(128)
void moe_rotate_all_m1_kernel(
    const half* __restrict__ x,           // [2048]
    const int32_t* __restrict__ topk_ids, // [8]
    const half* __restrict__ gate_suh,    // [256, 2048]
    const half* __restrict__ up_suh,      // [256, 2048]
    const half* __restrict__ sh_gate_suh, // [2048]
    const half* __restrict__ sh_up_suh,   // [2048]
    half* __restrict__ xrot_all           // [18, 2048] (0=sh_g, 1=sh_u, 2+2*e=r_g, 3+2*e=r_u)
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    const int chunk = blockIdx.x; // 0..3 (each chunk = 4 warps = 512 cols)
    const int job   = blockIdx.y; // 0..17
    const int warp  = threadIdx.x >> 5; // 0..3
    const int lane  = threadIdx.x & 31;
    const int col   = ((chunk * 4 + warp) << 7) + (lane << 2);

    const half* su = nullptr;
    if (job == 0) su = sh_gate_suh;
    else if (job == 1) su = sh_up_suh;
    else {
        const int e = (job - 2) >> 1;
        const int is_up = job & 1;
        const int eid = topk_ids[e];
        su = (is_up ? up_suh : gate_suh) + static_cast<size_t>(eid) * K;
    }

    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + col));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(su + col));
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));
    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(xrot_all + static_cast<size_t>(job) * K + col) = ov;
}

// M=1 Shared-First Zero-Smem Split-K MoE Gate+Up (job 0..1 = 6-bpw shared FIRST, job 2..17 = 4-bpw routed!)
// Grid: x = 8 (n_blk), y = 4 (K_GRID=4), z = 18 (job) -> 576 CTAs, zero straggler tail, direct topk_ids!
template <bool NT>
__global__ __launch_bounds__(128)
void moe_gate_up_m1_shared_first_kernel(
    const int32_t* __restrict__ topk_ids,     // [8]
    const half* __restrict__ xrot_all,        // [18, 2048]
    const uint16_t* __restrict__ gate_trellis,// [256, 128, 32, 64]
    const uint16_t* __restrict__ up_trellis,  // [256, 128, 32, 64]
    const uint16_t* __restrict__ sh_gate_tr,  // [128, 32, 96]
    const uint16_t* __restrict__ sh_up_tr,    // [128, 32, 96]
    float* __restrict__ partials_all          // [18, 4, 512] (144 KiB L2-resident!)
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int TOTAL_KT = K >> 4;                 // 128
    constexpr int N_TILES = N >> 4;                  // 32
    constexpr int K_GRID = 4;
    constexpr int KT_PER = TOTAL_KT / K_GRID;        // 32

    const int n_blk = blockIdx.x; // 0..7
    const int ks    = blockIdx.y; // 0..3
    const int job   = blockIdx.z; // 0..1 shared (6bpw FIRST!), 2..17 routed (4bpw)
    const int warp  = threadIdx.x >> 5; // 0..3
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;
    const int k_start = ks * KT_PER;
    const int k_end   = k_start + KT_PER;
    const bool valid_b = (group_id == 0);
    const half* x_tok = xrot_all + static_cast<size_t>(job) * K;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (job < 2) {
        const uint32_t* tr = reinterpret_cast<const uint32_t*>((job == 1) ? sh_up_tr : sh_gate_tr);
        constexpr int TILE_U32 = 48;
        const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;
        Dq6LaneMeta m6(lane);
#if defined(__HIP_PLATFORM_AMD__)
        (void)valid_b;
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + (k_start << 4) + k_off0);
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tile_ptr += kt_stride;
            x_ptr0   += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
#else
        uint32_t p_lo = ld_weight<NT>(tile_ptr + lane);
        uint32_t p_hi = (lane < 16) ? ld_weight<NT>(tile_ptr + 32 + lane) : 0u;
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t* nxt_ptr = tile_ptr + kt_stride;
            uint32_t n_lo_w = 0u, n_hi_w = 0u;
            if (kt + 1 < k_end) {
                n_lo_w = ld_weight<NT>(nxt_ptr + lane);
                if (lane < 16) n_hi_w = ld_weight<NT>(nxt_ptr + 32 + lane);
            }
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
            const int kb = kt << 4;
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off0);
                b1 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off1);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            p_lo = n_lo_w; p_hi = n_hi_w; tile_ptr = nxt_ptr;
        }
#endif
    } else {
        const int e = (job - 2) >> 1;
        const int is_up = job & 1;
        const int eid = topk_ids[e];
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(
            (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
        constexpr int TILE_U32 = 32;
        const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;
#if defined(__HIP_PLATFORM_AMD__)
        (void)valid_b;
        const uint32_t* tp_lane = tile_ptr + lane;
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + (k_start << 4) + k_off0);
        uint32_t p_lo = ld_weight<NT>(tp_lane);
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t n_lo = (kt + 1 < k_end) ? ld_weight<NT>(tp_lane + kt_stride) : 0u;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            p_lo     = n_lo;
            tp_lane += kt_stride;
            x_ptr0  += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
#else
        uint32_t p_lo = ld_weight<NT>(tile_ptr + lane);
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t* nxt_ptr = tile_ptr + kt_stride;
            uint32_t n_lo_w = (kt + 1 < k_end) ? ld_weight<NT>(nxt_ptr + lane) : 0u;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            const int kb = kt << 4;
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off0);
                b1 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off1);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            p_lo = n_lo_w; tile_ptr = nxt_ptr;
        }
#endif
    }

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = partials_all + (static_cast<size_t>(job) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// M=1 fused Gate+Up Split-K with inline WHT-128 input rotation.
// Replaces moe_top8_and_rotate_all_m1_kernel's rotation with a per-CTA rotation of its
// 512-element K-slice into 1 KiB of static shared memory; the MMA loop reads the rotated
// x slice from shared memory. Same grid (8,4,18) and split-K work partition as
// moe_gate_up_m1_shared_first_kernel so every floating-point accumulation is identical.
template <bool NT>
__global__ __launch_bounds__(128)
void moe_gate_up_m1_hip_fused_rot_kernel(
    const int32_t* __restrict__ topk_ids,     // [8]
    const half* __restrict__ x,               // [2048]
    const half* __restrict__ gate_suh,        // [256, 2048]
    const half* __restrict__ up_suh,          // [256, 2048]
    const half* __restrict__ sh_gate_suh,     // [2048]
    const half* __restrict__ sh_up_suh,       // [2048]
    const uint16_t* __restrict__ gate_trellis,// [256, 128, 32, 64]
    const uint16_t* __restrict__ up_trellis,  // [256, 128, 32, 64]
    const uint16_t* __restrict__ sh_gate_tr,  // [128, 32, 96]
    const uint16_t* __restrict__ sh_up_tr,    // [128, 32, 96]
    float* __restrict__ partials_all          // [18, 4, 512]
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int TOTAL_KT = K >> 4;                 // 128
    constexpr int N_TILES = N >> 4;                  // 32
    constexpr int K_GRID = 4;
    constexpr int KT_PER = TOTAL_KT / K_GRID;        // 32

    const int n_blk = blockIdx.x; // 0..7
    const int ks    = blockIdx.y; // 0..3
    const int job   = blockIdx.z; // 0..1 shared (6bpw FIRST!), 2..17 routed (4bpw)
    const int warp  = threadIdx.x >> 5; // 0..3
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_start = ks * KT_PER;
    const int k_end   = k_start + KT_PER;

    int eid = -1;
    const half* su = nullptr;
    if (job == 0) {
        su = sh_gate_suh;
    } else if (job == 1) {
        su = sh_up_suh;
    } else {
        const int e = (job - 2) >> 1;
        const int is_up = job & 1;
        eid = topk_ids[e];
        su = (is_up ? up_suh : gate_suh) + static_cast<size_t>(eid) * K;
    }

    // 1 KiB shared staging for the 4 x 128-element WHT slice (ks*512 .. ks*512+512).
    __shared__ uint32_t s_x_u32[256];
    {
        const int chunk = ks * 4 + warp; // 0..15 (matches moe_top8_and_rotate_all_m1_kernel)
        const int col = (chunk << 7) + (lane << 2);
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + col));
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(su + col));
        half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
        half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));
        float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        const int dst = (warp << 6) + (lane << 1);
        s_x_u32[dst]     = *reinterpret_cast<const uint32_t*>(&h0);
        s_x_u32[dst + 1] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    __syncthreads();

    float d0 = 0.0f, d2 = 0.0f;
    if (job < 2) {
        const uint32_t* tr = reinterpret_cast<const uint32_t*>((job == 1) ? sh_up_tr : sh_gate_tr);
        constexpr int TILE_U32 = 48;
        const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;
        Dq6LaneMeta m6(lane);
        const uint32_t* x_ptr0 = s_x_u32 + tid_in_g;
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
            const uint32_t b0 = x_ptr0[0];
            const uint32_t b1 = x_ptr0[4];
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tile_ptr += kt_stride;
            x_ptr0   += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
    } else {
        const int is_up = job & 1;
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(
            (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
        constexpr int TILE_U32 = 32;
        const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;
        const uint32_t* tp_lane = tile_ptr + lane;
        const uint32_t* x_ptr0 = s_x_u32 + tid_in_g;
        uint32_t p_lo = ld_weight<NT>(tp_lane);
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t n_lo = (kt + 1 < k_end) ? ld_weight<NT>(tp_lane + kt_stride) : 0u;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            const uint32_t b0 = x_ptr0[0];
            const uint32_t b1 = x_ptr0[4];
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            p_lo = n_lo;
            tp_lane += kt_stride;
            x_ptr0  += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
    }

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = partials_all + (static_cast<size_t>(job) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}
#endif

// 36-CTA M=1 SwiGLU + WHT128(down_suh): 1 warp/CTA = 128 cols across 36 SMs (cuts 3.81 us -> ~1.8 us!)
__global__ __launch_bounds__(32)
void moe_reduce_swiglu_m1_36cta_kernel(
    const int32_t* __restrict__ topk_ids,  // [8]
    const float* __restrict__ partials_all,// [18, 4, 512]
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    const half* __restrict__ sh_gate_svh,
    const half* __restrict__ sh_up_svh,
    const half* __restrict__ sh_down_suh,
    half* __restrict__ interm_all          // [9, 512] (0=shared, 1..8=routed!)
) {
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int K_GRID = 4;
    const int nb     = blockIdx.x; // 0..3 (128 cols each)
    const int e_slot = blockIdx.y; // 0 = shared, 1..8 = routed
    const int lane   = threadIdx.x; // 0..31
    const int col    = (nb << 7) + (lane << 2);

    const int job_g = e_slot * 2 + 0;
    const int job_u = e_slot * 2 + 1;
    float g0 = 0, g1 = 0, g2 = 0, g3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
    #pragma unroll
    for (int ks = 0; ks < K_GRID; ++ks) {
        float4 gf = *reinterpret_cast<const float4*>(partials_all + (static_cast<size_t>(job_g) * K_GRID + ks) * N + col);
        float4 uf = *reinterpret_cast<const float4*>(partials_all + (static_cast<size_t>(job_u) * K_GRID + ks) * N + col);
        g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
        u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
    }
    wht128_warp_f32(g0, g1, g2, g3, lane);
    wht128_warp_f32(u0, u1, u2, u3, lane);

    const half* gsv_p = (e_slot == 0) ? (sh_gate_svh + col) : (gate_svh + static_cast<size_t>(topk_ids[e_slot - 1]) * N + col);
    const half* usv_p = (e_slot == 0) ? (sh_up_svh   + col) : (up_svh   + static_cast<size_t>(topk_ids[e_slot - 1]) * N + col);
    const half* dsu_p = (e_slot == 0) ? (sh_down_suh + col) : (down_suh + static_cast<size_t>(topk_ids[e_slot - 1]) * N + col);

    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gsv_p));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(usv_p));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(dsu_p));
    half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    auto silu = [](float v) { return v / (1.0f + expf(-v)); };
    float v0 = silu(g0 * __low2float(gs0))  * (u0 * __low2float(us0))  * __low2float(ds0);
    float v1 = silu(g1 * __high2float(gs0)) * (u1 * __high2float(us0)) * __high2float(ds0);
    float v2 = silu(g2 * __low2float(gs1))  * (u2 * __low2float(us1))  * __low2float(ds1);
    float v3 = silu(g3 * __high2float(gs1)) * (u3 * __high2float(us1)) * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(interm_all + static_cast<size_t>(e_slot) * N + col) = ov;
}

// Step 3e-M1: Shared-First ZERO-SMEM ZERO-ATOMIC Split-K MoE Down for M=1!
// Grid: x = 32 (n_blk), y = 2 (K_GRID=2), z = 9 (e_slot 0 = 6-bpw shared FIRST, 1..8 = routed!) -> 576 CTAs!
template <bool NT>
__global__ __launch_bounds__(128)
void moe_down_m1_zero_smem_splitk_kernel(
    const half* __restrict__ interm_all,      // [9, 512] (0=shared, 1..8=routed)
    const int32_t* __restrict__ topk_ids,     // [8]
    const uint16_t* __restrict__ down_trellis,// [256, 32, 128, 64] (4 bpw)
    const uint16_t* __restrict__ sh_down_tr,  // [32, 128, 96] (6 bpw)
    float* __restrict__ down_partials         // [9, 2, 2048]
) {
    constexpr int K = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int N = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int TOTAL_KT = K >> 4;                 // 32
    constexpr int N_TILES_TOTAL = N >> 4;            // 128
    constexpr int K_GRID = 2;
    constexpr int KT_PER = TOTAL_KT / K_GRID;        // 16

    const int n_blk  = blockIdx.x; // 0..31
    const int ks     = blockIdx.y; // 0..1
    const int e_slot = blockIdx.z; // 0 = shared (6bpw FIRST!), 1..8 = routed
    const int warp   = threadIdx.x >> 5; // 0..3
    const int lane   = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;
    const int k_start = ks * KT_PER;
    const int k_end   = k_start + KT_PER;
    const bool valid_b = (group_id == 0);
    const half* x_ptr = interm_all + static_cast<size_t>(e_slot) * K;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (e_slot == 0) {
        constexpr int TILE_U32 = 48;
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(sh_down_tr);
        const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * TILE_U32;
        Dq6LaneMeta m6(lane);
#if defined(__HIP_PLATFORM_AMD__)
        (void)valid_b;
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_ptr + (k_start << 4) + k_off0);
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tile_ptr += kt_stride;
            x_ptr0   += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
#else
        uint32_t p_lo = ld_weight<NT>(tile_ptr + lane);
        uint32_t p_hi = (lane < 16) ? ld_weight<NT>(tile_ptr + 32 + lane) : 0u;
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t* next_ptr = tile_ptr + kt_stride;
            uint32_t n_lo_w = 0u, n_hi_w = 0u;
            if (kt + 1 < k_end) {
                n_lo_w = ld_weight<NT>(next_ptr + lane);
                if (lane < 16) n_hi_w = ld_weight<NT>(next_ptr + 32 + lane);
            }
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
            const int kb = kt << 4;
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = *reinterpret_cast<const uint32_t*>(x_ptr + kb + k_off0);
                b1 = *reinterpret_cast<const uint32_t*>(x_ptr + kb + k_off1);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            p_lo = n_lo_w; p_hi = n_hi_w; tile_ptr = next_ptr;
        }
#endif
    } else {
        const int eid = topk_ids[e_slot - 1];
        constexpr int TILE_U32 = 32;
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(
            down_trellis + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
        const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * TILE_U32;
#if defined(__HIP_PLATFORM_AMD__)
        (void)valid_b;
        const uint32_t* tp_lane = tile_ptr + lane;
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_ptr + (k_start << 4) + k_off0);
        uint32_t cur_w = ld_weight<NT>(tp_lane);
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t nxt_w = (kt + 1 < k_end) ? ld_weight<NT>(tp_lane + kt_stride) : 0u;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            cur_w    = nxt_w;
            tp_lane += kt_stride;
            x_ptr0  += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
#else
        uint32_t cur_w = ld_weight<NT>(tile_ptr + lane);
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t* next_ptr = tile_ptr + kt_stride;
            uint32_t nxt_w = (kt + 1 < k_end) ? ld_weight<NT>(next_ptr + lane) : 0u;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
            const int kb = kt << 4;
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = *reinterpret_cast<const uint32_t*>(x_ptr + kb + k_off0);
                b1 = *reinterpret_cast<const uint32_t*>(x_ptr + kb + k_off1);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            cur_w = nxt_w; tile_ptr = next_ptr;
        }
#endif
    }

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = down_partials + (static_cast<size_t>(e_slot) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}

template <int K_BITS, bool NT, bool X_SMEM>
__device__ __forceinline__ void mbpw_m1_mma_loop(
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride,
    const uint32_t* __restrict__ x_ptr0,
    int kt_count,
    int lane,
    bool valid_b,
    const Dq5LaneMeta& m5,
    const Dq6LaneMeta& m6,
    float& d0,
    float& d1,
    float& d2,
    float& d3
) {
    const uint32_t* tp = tile_ptr;
    const uint32_t* xp = x_ptr0;
    if constexpr (K_BITS == 4) {
        const uint32_t* tp_lane = tp + lane;
        uint32_t p_lo = ld_weight<NT>(tp_lane);
        for (int i = 0; i < kt_count; ++i) {
            const uint32_t p_next = (i + 1 < kt_count) ? ld_weight<NT>(tp_lane + kt_stride) : 0u;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            uint32_t b0, b1;
#if defined(__HIP_PLATFORM_AMD__)
            if constexpr (X_SMEM) {
                b0 = xp[0];
                b1 = xp[4];
            } else {
                b0 = __ldg(xp);
                b1 = __ldg(xp + 4);
            }
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
#else
            (void)X_SMEM;
            b0 = 0u;
            b1 = 0u;
            if (valid_b) {
                b0 = xp[0];
                b1 = xp[4];
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#endif
            p_lo = p_next;
            tp_lane += kt_stride;
            xp += 8;
        }
    } else {
        for (int i = 0; i < kt_count; ++i) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_bits_mma_a<K_BITS, NT>(tp, lane, m5, m6, a0, a1, a2, a3);
            uint32_t b0, b1;
#if defined(__HIP_PLATFORM_AMD__)
            if constexpr (X_SMEM) {
                b0 = xp[0];
                b1 = xp[4];
            } else {
                b0 = __ldg(xp);
                b1 = __ldg(xp + 4);
            }
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
#else
            (void)X_SMEM;
            b0 = 0u;
            b1 = 0u;
            if (valid_b) {
                b0 = xp[0];
                b1 = xp[4];
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#endif
            tp += kt_stride;
            xp += 8;
        }
    }
#if defined(__HIP_PLATFORM_AMD__)
    (void)valid_b;
    (void)d1;
    (void)d3;
    d0 += __shfl_xor(d0, 1, 32);
    d0 += __shfl_xor(d0, 2, 32);
    d2 += __shfl_xor(d2, 1, 32);
    d2 += __shfl_xor(d2, 2, 32);
#endif
}

template <bool NT, bool X_SMEM>
__device__ __forceinline__ void mbpw_m1_mma_dispatch(
    int bits,
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride,
    const uint32_t* __restrict__ x_ptr0,
    int kt_count,
    int lane,
    bool valid_b,
    float& d0,
    float& d1,
    float& d2,
    float& d3
) {
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);
    switch (bits) {
        case 1: mbpw_m1_mma_loop<1, NT, X_SMEM>(tile_ptr, kt_stride, x_ptr0, kt_count, lane, valid_b, m5, m6, d0, d1, d2, d3); break;
        case 2: mbpw_m1_mma_loop<2, NT, X_SMEM>(tile_ptr, kt_stride, x_ptr0, kt_count, lane, valid_b, m5, m6, d0, d1, d2, d3); break;
        case 3: mbpw_m1_mma_loop<3, NT, X_SMEM>(tile_ptr, kt_stride, x_ptr0, kt_count, lane, valid_b, m5, m6, d0, d1, d2, d3); break;
        case 4: mbpw_m1_mma_loop<4, NT, X_SMEM>(tile_ptr, kt_stride, x_ptr0, kt_count, lane, valid_b, m5, m6, d0, d1, d2, d3); break;
        case 5: mbpw_m1_mma_loop<5, NT, X_SMEM>(tile_ptr, kt_stride, x_ptr0, kt_count, lane, valid_b, m5, m6, d0, d1, d2, d3); break;
        case 6: mbpw_m1_mma_loop<6, NT, X_SMEM>(tile_ptr, kt_stride, x_ptr0, kt_count, lane, valid_b, m5, m6, d0, d1, d2, d3); break;
        case 8: mbpw_m1_mma_loop<8, NT, X_SMEM>(tile_ptr, kt_stride, x_ptr0, kt_count, lane, valid_b, m5, m6, d0, d1, d2, d3); break;
        case 15: mbpw_m1_mma_loop<15, NT, X_SMEM>(tile_ptr, kt_stride, x_ptr0, kt_count, lane, valid_b, m5, m6, d0, d1, d2, d3); break;
        case 25: mbpw_m1_mma_loop<25, NT, X_SMEM>(tile_ptr, kt_stride, x_ptr0, kt_count, lane, valid_b, m5, m6, d0, d1, d2, d3); break;
        case 35: mbpw_m1_mma_loop<35, NT, X_SMEM>(tile_ptr, kt_stride, x_ptr0, kt_count, lane, valid_b, m5, m6, d0, d1, d2, d3); break;
        default: mbpw_m1_mma_loop<6, NT, X_SMEM>(tile_ptr, kt_stride, x_ptr0, kt_count, lane, valid_b, m5, m6, d0, d1, d2, d3); break;
    }
}

template <bool NT>
__global__ __launch_bounds__(128)
void moe_gate_up_m1_shared_first_mbpw_kernel(
    const int32_t* __restrict__ topk_ids,
    const half* __restrict__ xrot_all,
    const uint16_t* __restrict__ gate_trellis,
    const uint16_t* __restrict__ up_trellis,
    const uint16_t* __restrict__ sh_gate_tr,
    const uint16_t* __restrict__ sh_up_tr,
    float* __restrict__ partials_all,
    int gate_bits,
    int up_bits,
    int sh_gate_bits,
    int sh_up_bits,
    size_t gate_trellis_stride,
    size_t up_trellis_stride
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    constexpr int N = ModelConfig::MOE_INTERMEDIATE;
    constexpr int TOTAL_KT = K >> 4;
    constexpr int N_TILES = N >> 4;
    constexpr int K_GRID = 4;
    constexpr int KT_PER = TOTAL_KT / K_GRID;

    const int n_blk = blockIdx.x;
    const int ks    = blockIdx.y;
    const int job   = blockIdx.z;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;
    const bool valid_b = (group_id == 0);

    int bits;
    const uint16_t* tr_u16;
    if (job < 2) {
        bits = (job == 0) ? sh_gate_bits : sh_up_bits;
        tr_u16 = (job == 0) ? sh_gate_tr : sh_up_tr;
    } else {
        const int e = (job - 2) >> 1;
        const int is_up = job & 1;
        const int eid = topk_ids[e];
        bits = is_up ? up_bits : gate_bits;
        const size_t stride = is_up ? up_trellis_stride : gate_trellis_stride;
        tr_u16 = (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * stride;
    }

    const size_t tile_u32 = static_cast<size_t>(bits) * 8u;
    const size_t kt_stride = static_cast<size_t>(N_TILES) * tile_u32;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(tr_u16);
    const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * tile_u32;

    const half* x_tok = xrot_all + static_cast<size_t>(job) * K;
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + (k_start << 4) + k_off0);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mbpw_m1_mma_dispatch<NT, false>(
        bits, tile_ptr, kt_stride, x_ptr0, KT_PER, lane, valid_b, d0, d1, d2, d3);

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = partials_all + (static_cast<size_t>(job) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}

#if defined(__HIP_PLATFORM_AMD__)
template <bool NT>
__global__ __launch_bounds__(128)
void moe_gate_up_m1_hip_fused_rot_mbpw_kernel(
    const int32_t* __restrict__ topk_ids,
    const half* __restrict__ x,
    const half* __restrict__ gate_suh,
    const half* __restrict__ up_suh,
    const half* __restrict__ sh_gate_suh,
    const half* __restrict__ sh_up_suh,
    const uint16_t* __restrict__ gate_trellis,
    const uint16_t* __restrict__ up_trellis,
    const uint16_t* __restrict__ sh_gate_tr,
    const uint16_t* __restrict__ sh_up_tr,
    float* __restrict__ partials_all,
    int gate_bits,
    int up_bits,
    int sh_gate_bits,
    int sh_up_bits,
    size_t gate_trellis_stride,
    size_t up_trellis_stride
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    constexpr int N = ModelConfig::MOE_INTERMEDIATE;
    constexpr int TOTAL_KT = K >> 4;
    constexpr int N_TILES = N >> 4;
    constexpr int K_GRID = 4;
    constexpr int KT_PER = TOTAL_KT / K_GRID;

    const int n_blk = blockIdx.x;
    const int ks    = blockIdx.y;
    const int job   = blockIdx.z;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_start = ks * KT_PER;
    const bool valid_b = (group_id == 0);

    const half* su = nullptr;
    int bits = 6;
    const uint16_t* tr_u16 = nullptr;
    if (job == 0) {
        su = sh_gate_suh;
        bits = sh_gate_bits;
        tr_u16 = sh_gate_tr;
    } else if (job == 1) {
        su = sh_up_suh;
        bits = sh_up_bits;
        tr_u16 = sh_up_tr;
    } else {
        const int e = (job - 2) >> 1;
        const int is_up = job & 1;
        const int eid = topk_ids[e];
        bits = is_up ? up_bits : gate_bits;
        su = (is_up ? up_suh : gate_suh) + static_cast<size_t>(eid) * K;
        const size_t stride = is_up ? up_trellis_stride : gate_trellis_stride;
        tr_u16 = (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * stride;
    }

    __shared__ uint32_t s_x_u32[256];
    {
        const int chunk = ks * 4 + warp;
        const int col = (chunk << 7) + (lane << 2);
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + col));
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(su + col));
        half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
        half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));
        float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        const int dst = (warp << 6) + (lane << 1);
        s_x_u32[dst]     = *reinterpret_cast<const uint32_t*>(&h0);
        s_x_u32[dst + 1] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    __syncthreads();

    const size_t tile_u32 = static_cast<size_t>(bits) * 8u;
    const size_t kt_stride = static_cast<size_t>(N_TILES) * tile_u32;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(tr_u16);
    const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * tile_u32;
    const uint32_t* x_ptr0 = s_x_u32 + tid_in_g;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mbpw_m1_mma_dispatch<NT, true>(
        bits, tile_ptr, kt_stride, x_ptr0, KT_PER, lane, valid_b, d0, d1, d2, d3);

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = partials_all + (static_cast<size_t>(job) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}
#endif

template <bool NT>
__global__ __launch_bounds__(128)
void moe_down_m1_zero_smem_splitk_mbpw_kernel(
    const half* __restrict__ interm_all,
    const int32_t* __restrict__ topk_ids,
    const uint16_t* __restrict__ down_trellis,
    const uint16_t* __restrict__ sh_down_tr,
    float* __restrict__ down_partials,
    int down_bits,
    int sh_down_bits,
    size_t down_trellis_stride
) {
    constexpr int K = ModelConfig::MOE_INTERMEDIATE;
    constexpr int N = ModelConfig::HIDDEN_SIZE;
    constexpr int TOTAL_KT = K >> 4;
    constexpr int N_TILES_TOTAL = N >> 4;
    constexpr int K_GRID = 2;
    constexpr int KT_PER = TOTAL_KT / K_GRID;

    const int n_blk  = blockIdx.x;
    const int ks     = blockIdx.y;
    const int e_slot = blockIdx.z;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;
    const bool valid_b = (group_id == 0);

    int bits;
    const uint16_t* tr_u16;
    if (e_slot == 0) {
        bits = sh_down_bits;
        tr_u16 = sh_down_tr;
    } else {
        const int eid = topk_ids[e_slot - 1];
        bits = down_bits;
        tr_u16 = down_trellis + static_cast<size_t>(eid) * down_trellis_stride;
    }

    const size_t tile_u32 = static_cast<size_t>(bits) * 8u;
    const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * tile_u32;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(tr_u16);
    const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * tile_u32;

    const half* x_ptr = interm_all + static_cast<size_t>(e_slot) * K;
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_ptr + (k_start << 4) + k_off0);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mbpw_m1_mma_dispatch<NT, false>(
        bits, tile_ptr, kt_stride, x_ptr0, KT_PER, lane, valid_b, d0, d1, d2, d3);

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = down_partials + (static_cast<size_t>(e_slot) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}

template <bool NT>
__global__ __launch_bounds__(128)
void moe_gate_up_m1_routed_mbpw_kernel(
    const int32_t* __restrict__ topk_ids,
    const half* __restrict__ xrot_routed,
    const uint16_t* __restrict__ gate_trellis,
    const uint16_t* __restrict__ up_trellis,
    float* __restrict__ partials_routed,
    int gate_bits,
    int up_bits,
    size_t gate_trellis_stride,
    size_t up_trellis_stride
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    constexpr int N = ModelConfig::MOE_INTERMEDIATE;
    constexpr int TOTAL_KT = K >> 4;
    constexpr int N_TILES = N >> 4;
    constexpr int K_GRID = 4;
    constexpr int KT_PER = TOTAL_KT / K_GRID;

    const int n_blk = blockIdx.x;
    const int ks    = blockIdx.y;
    const int job   = blockIdx.z;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;
    const bool valid_b = (group_id == 0);

    const int e = job >> 1;
    const int is_up = job & 1;
    const int eid = topk_ids[e];
    const int bits = is_up ? up_bits : gate_bits;
    const size_t stride = is_up ? up_trellis_stride : gate_trellis_stride;
    const uint16_t* tr_u16 = (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * stride;

    const size_t tile_u32 = static_cast<size_t>(bits) * 8u;
    const size_t kt_stride = static_cast<size_t>(N_TILES) * tile_u32;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(tr_u16);
    const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * tile_u32;

    const half* x_tok = xrot_routed + static_cast<size_t>(job) * K;
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + (k_start << 4) + k_off0);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mbpw_m1_mma_dispatch<NT, false>(
        bits, tile_ptr, kt_stride, x_ptr0, KT_PER, lane, valid_b, d0, d1, d2, d3);

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = partials_routed + (static_cast<size_t>(job) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}

template <bool NT>
__global__ __launch_bounds__(128)
void moe_down_m1_routed_mbpw_kernel(
    const half* __restrict__ interm_routed,
    const int32_t* __restrict__ topk_ids,
    const uint16_t* __restrict__ down_trellis,
    float* __restrict__ down_partials,
    int down_bits,
    size_t down_trellis_stride
) {
    constexpr int K = ModelConfig::MOE_INTERMEDIATE;
    constexpr int N = ModelConfig::HIDDEN_SIZE;
    constexpr int TOTAL_KT = K >> 4;
    constexpr int N_TILES_TOTAL = N >> 4;
    constexpr int K_GRID = 2;
    constexpr int KT_PER = TOTAL_KT / K_GRID;

    const int n_blk = blockIdx.x;
    const int ks    = blockIdx.y;
    const int e     = blockIdx.z;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;
    const bool valid_b = (group_id == 0);

    const int eid = topk_ids[e];
    const uint16_t* tr_u16 = down_trellis + static_cast<size_t>(eid) * down_trellis_stride;
    const int bits = down_bits;
    const size_t tile_u32 = static_cast<size_t>(bits) * 8u;
    const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * tile_u32;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(tr_u16);
    const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * tile_u32;

    const half* x_ptr = interm_routed + static_cast<size_t>(e) * K;
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_ptr + (k_start << 4) + k_off0);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mbpw_m1_mma_dispatch<NT, false>(
        bits, tile_ptr, kt_stride, x_ptr0, KT_PER, lane, valid_b, d0, d1, d2, d3);

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = down_partials + (static_cast<size_t>(e) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}

// Step 3f-M1: 16-CTA Fused K_GRID=2 Reduce + WHT-128 + svh * weight + 9-Expert Sum (0=shared, 1..8=routed!)
__global__ __launch_bounds__(288)
void moe_down_m1_reduce_wht_sum_kernel(
    const float* __restrict__ down_partials, // [9, 2, 2048]
    const int32_t* __restrict__ topk_ids,    // [8]
    const float* __restrict__ topk_weights,  // [8]
    const float* __restrict__ shared_scale,  // [1]
    const half* __restrict__ down_svh,       // [256, 2048]
    const half* __restrict__ sh_down_svh,    // [2048]
    float* __restrict__ out_f32              // [2048]
) {
    constexpr int N = ModelConfig::HIDDEN_SIZE;
    const int n_block = blockIdx.x; // 0..15
    const int e_slot = threadIdx.x >> 5; // 0 = shared, 1..8 = routed
    const int lane   = threadIdx.x & 31;
    const int col4   = lane << 2;
    const int out_col = n_block * 128 + col4;

    const float* p0 = down_partials + (static_cast<size_t>(e_slot) * 2 + 0) * N + out_col;
    const float* p1 = down_partials + (static_cast<size_t>(e_slot) * 2 + 1) * N + out_col;
    float4 f0 = *reinterpret_cast<const float4*>(p0);
    float4 f1 = *reinterpret_cast<const float4*>(p1);
    float v0 = f0.x + f1.x;
    float v1 = f0.y + f1.y;
    float v2 = f0.z + f1.z;
    float v3 = f0.w + f1.w;

    wht128_warp_f32(v0, v1, v2, v3, lane);

    const half* sv_ptr = (e_slot == 0)
        ? (sh_down_svh + out_col)
        : (down_svh + static_cast<size_t>(topk_ids[e_slot - 1]) * N + out_col);
    const float w = (e_slot == 0) ? shared_scale[0] : topk_weights[e_slot - 1];

    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(sv_ptr));
    half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v0 *= __low2float(s0)  * w;
    v1 *= __high2float(s0) * w;
    v2 *= __low2float(s1)  * w;
    v3 *= __high2float(s1) * w;

    __shared__ float s_exp[9][128];
    *reinterpret_cast<float4*>(&s_exp[e_slot][col4]) = make_float4(v0, v1, v2, v3);
    __syncthreads();

    if (e_slot == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int e = 0; e < 9; ++e) {
            float4 ef = *reinterpret_cast<const float4*>(&s_exp[e][col4]);
            t0 += ef.x; t1 += ef.y; t2 += ef.z; t3 += ef.w;
        }
        *reinterpret_cast<float4*>(out_f32 + out_col) = make_float4(t0, t1, t2, t3);
    }
}

// Step 3e: ZERO-SMEM Coalesced Fused MoE Down Projection (ALL routed experts + shared expert in 1 LAUNCH!)
// Grid: x = max_items + 1 (last is shared expert!), y = 16 (16 * 128 = 2048) -> 144 CTAs across 82 SMs!
__global__ __launch_bounds__(256)
void moe_down_all_weighted_add_kernel(
    const half* __restrict__ interm_routed,   // [M * 8, 512]
    const half* __restrict__ interm_shared,   // [M, 512]
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const uint16_t* __restrict__ down_trellis,// [256, 32, 128, 64] (4 bpw)
    const half* __restrict__ down_svh,        // [256, 2048]
    const uint16_t* __restrict__ sh_down_tr,  // [32, 128, 96] (6 bpw)
    const half* __restrict__ sh_down_svh,     // [2048]
    const float* __restrict__ shared_scale,   // [M]
    float* __restrict__ slot_out_f32,         // [M, 9, 2048] deterministic per-slot output (0..7 routed, 8 shared!)
    int max_items, int M
) {
    const int item_idx = blockIdx.x;
    const int n_block = blockIdx.y; // 0..15

    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane_id = threadIdx.x & 31;

    constexpr int K = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int N = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int TOTAL_KT = K >> 4;                 // 32
    constexpr int N_TILES_TOTAL = N >> 4;            // 128

    __shared__ float s_out[8][128];

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;
    const int n_tile = n_block * 8 + warp_id;
    const int n_lo = warp_id * 16 + group_id;
    const int n_hi = n_lo + 8;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;

    if (item_idx == max_items) {
        // Shared expert down_proj (6 bpw!)
        constexpr int TILE_U32 = 48;
        const uint32_t* e_tr = reinterpret_cast<const uint32_t*>(sh_down_tr);
        const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
        const uint32_t* tile_ptr = e_tr + static_cast<size_t>(n_tile) * TILE_U32;

        const bool valid_m = (group_id < M);
        const half* xm_ptr = valid_m ? (interm_shared + static_cast<size_t>(group_id) * K) : interm_shared;
        Dq5LaneMeta m5(lane_id);
    Dq6LaneMeta m6(lane_id);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t p_lo = __ldg(tile_ptr + lane_id);
        uint32_t p_hi = (lane_id < 16) ? __ldg(tile_ptr + 32 + lane_id) : 0u;

        for (int kt = 0; kt < TOTAL_KT; ++kt) {
            const uint32_t* next_ptr = tile_ptr + kt_stride;
            uint32_t n_lo_w = 0u, n_hi_w = 0u;
            if (kt + 1 < TOTAL_KT) {
                n_lo_w = __ldg(next_ptr + lane_id);
                if (lane_id < 16) n_hi_w = __ldg(next_ptr + 32 + lane_id);
            }
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
            const int kb = kt << 4;
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_m) {
                b0 = *reinterpret_cast<const uint32_t*>(xm_ptr + kb + k_off0);
                b1 = *reinterpret_cast<const uint32_t*>(xm_ptr + kb + k_off1);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            p_lo = n_lo_w; p_hi = n_hi_w; tile_ptr = next_ptr;
        }
        if (m0 < M) { s_out[m0][n_lo] = d0; s_out[m0][n_hi] = d2; }
        if (m1 < M) { s_out[m1][n_lo] = d1; s_out[m1][n_hi] = d3; }
        __syncthreads();

        if (warp_id < M) {
            const int m = warp_id;
            const int col4 = lane_id << 2;
            const int out_col = n_block * 128 + col4;
            float4 f = *reinterpret_cast<const float4*>(&s_out[m][col4]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            const uint2 sv = *reinterpret_cast<const uint2*>(sh_down_svh + out_col);
            half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
            const float sc = shared_scale[m];
            float* dst = slot_out_f32 + static_cast<size_t>(m * 9 + 8) * N + out_col;
            *reinterpret_cast<float4*>(dst) = make_float4(
                v0 * __low2float(s0) * sc, v1 * __high2float(s0) * sc,
                v2 * __low2float(s1) * sc, v3 * __high2float(s1) * sc);
        }
        return;
    }

    if (item_idx >= *num_items) return;
    const MoEExpertWorkItem& item = items[item_idx];
    const int eid = item.expert_id;
    const int C = item.count;

    constexpr int TILE_U32 = 32;
    const uint32_t* e_tr = reinterpret_cast<const uint32_t*>(
        down_trellis + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
    const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
    const uint32_t* tile_ptr = e_tr + static_cast<size_t>(n_tile) * TILE_U32;

    const bool valid_c = (group_id < C);
    const half* xc_ptr = valid_c ? (interm_routed + static_cast<size_t>(item.slot_idx[group_id]) * K) : interm_routed;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint32_t cur_w = __ldg(tile_ptr + lane_id);

    for (int kt = 0; kt < TOTAL_KT; ++kt) {
        const uint32_t* next_ptr = tile_ptr + kt_stride;
        uint32_t nxt_w = (kt + 1 < TOTAL_KT) ? __ldg(next_ptr + lane_id) : 0u;
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(cur_w, lane_id, a0, a1, a2, a3);
        const int kb = kt << 4;
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_c) {
            b0 = *reinterpret_cast<const uint32_t*>(xc_ptr + kb + k_off0);
            b1 = *reinterpret_cast<const uint32_t*>(xc_ptr + kb + k_off1);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        cur_w = nxt_w;
        tile_ptr = next_ptr;
    }

    if (m0 < C) { s_out[m0][n_lo] = d0; s_out[m0][n_hi] = d2; }
    if (m1 < C) { s_out[m1][n_lo] = d1; s_out[m1][n_hi] = d3; }
    __syncthreads();

    if (warp_id < C) {
        const int c = warp_id;
        const int col4 = lane_id << 2;
        const int out_col = n_block * 128 + col4;
        float4 f = *reinterpret_cast<const float4*>(&s_out[c][col4]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        wht128_warp_f32(v0, v1, v2, v3, lane_id);
        const uint2 sv = *reinterpret_cast<const uint2*>(down_svh + static_cast<size_t>(eid) * N + out_col);
        half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float w = item.weight[c];
        const int tok = item.tok_idx[c];
        const int k_slot = item.slot_idx[c] & 7;
        float* dst = slot_out_f32 + static_cast<size_t>(tok * 9 + k_slot) * N + out_col;
        *reinterpret_cast<float4*>(dst) = make_float4(
            v0 * __low2float(s0) * w, v1 * __high2float(s0) * w,
            v2 * __low2float(s1) * w, v3 * __high2float(s1) * w);
    }
}

__global__ __launch_bounds__(256)
void moe_verify_sum9_deterministic_kernel(
    const float* __restrict__ slot_out_f32, // [M, 9, 2048]
    float* __restrict__ out_f32,            // [M, 2048]
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec >= M * (D / 4)) return;
    const int m = vec / (D / 4);
    const int d4 = (vec - m * (D / 4)) * 4;
    const float* base = slot_out_f32 + static_cast<size_t>(m) * 9 * D + d4;
    float4 acc = *reinterpret_cast<const float4*>(base + 8 * D); // shared first
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float4 v = *reinterpret_cast<const float4*>(base + k * D);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * D + d4) = acc;
}

// ============================================================================
// M=2..8 Ultra-Fast Dual-Stream Pure-4bpw MoE Verify Suite (BIT-EXACT with M=1!)
//   - 6-bpw Shared Expert forks onto stream_aux at t=0 (100% hidden!)
//   - Split-K=2 Router GEMV -> 1-CTA Parallel Top-8 + Smem-Ballot Worklist (~2.5 us vs 43 us!)
//   - Pure 4-bpw zero-prefetch Gate+Up (48 warps/SM) -> 1-warp/CTA SwiGLU -> Pure 4-bpw Split-K=2 Down
//   - Direct slot-indexed L2-resident down_partials -> deterministic fused sum9 (eliminates slot_out_f32!)
// ============================================================================
template <int M_CAP>
__global__ __launch_bounds__(128)
void moe_router_gemv_batch_splitk_kernel(
    const half* __restrict__ x,                  // [M, 2048]
    const half* __restrict__ router_gate,        // [256, 2048]
    const half* __restrict__ shared_expert_gate, // [1, 2048]
    float* __restrict__ router_partials,         // [2, M, 257]
    int M_act = M_CAP
) {
    const int ks  = blockIdx.x; // 0..1
    const int row = blockIdx.y; // 0..256
    const int tid = threadIdx.x; // 0..127
    const int col = ks * 1024 + tid * 8;

    const half* w_row = (row < 256)
        ? (router_gate + static_cast<size_t>(row) * ModelConfig::HIDDEN_SIZE)
        : shared_expert_gate;

    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));

    __shared__ float s_red[4][M_CAP];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int m = 0; m < M_act; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + col));
        const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
        const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
        const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
        const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
        float acc = x0.x*w0.x + x0.y*w0.y + x1.x*w1.x + x1.y*w1.y
                  + x2.x*w2.x + x2.y*w2.y + x3.x*w3.x + x3.y*w3.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) s_red[warp][m] = acc;
    }
    __syncthreads();

    if (tid < M_act) {
        router_partials[(ks * M_act + tid) * 257 + row] =
            s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    }
}

template <int M_CAP>
__global__ __launch_bounds__(256)
void moe_top8_build_worklist_fused_kernel(
    const float* __restrict__ router_partials, // [2, M, 257]
    int32_t* __restrict__ topk_ids,            // [M, 8]
    float* __restrict__ topk_weights,          // [M, 8]
    float* __restrict__ shared_scale,          // [M]
    MoEExpertWorkItem* __restrict__ items,     // [M * 8]
    int32_t* __restrict__ num_items,           // [1]
    int M_act = M_CAP,
    int coprune_en = 0,       // CoPrune+ Safe: 0 = baseline dense Top-8 (bit-identical)
    int cp_kmin = 3,          // draft slot 1 core floor (anchor slot 0 always keeps k = 8)
    int cp_ktail = 2,         // draft slots t >= 2 core floor
    int cp_qsa_boost = 0,     // +1 core floor on draft slots for QSA-adjacent layers
    float cp_wmin_eff = 0.18f,// window-normalized utility threshold
    float cp_lambda = 0.75f,  // survival discount lambda^t
    int s2_en = 0,            // S2-MoE Safe Verify Expert Redirect: 0 = disabled
    float s2_thresh = 0.08f,  // relative to token top-0 weight (clamped [0, 0.25])
    const uint8_t* super_expert_mask = nullptr // optional [256], 1 = protected super-expert
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int total_slots = M_act * 8;

    __shared__ int32_t  s_topk_id[128];
    __shared__ float    s_topk_logits[128];
    __shared__ float    s_topk_w[128];
    __shared__ uint64_t s_mask_lo[256];
    __shared__ uint64_t s_mask_hi[256];
    __shared__ uint32_t s_warp_cnt[8];
    // CoPrune+ Safe Phase 1.5 state (only touched when coprune_en != 0):
    //   s_core[e] = expert e belongs to some token's core set, s_util[e] = lambda-discounted utility,
    //   s_lam[t]  = lambda^t survival discount.
    __shared__ uint8_t s_core[256];
    __shared__ float   s_util[256];
    __shared__ float   s_lam[16];
    // S2-MoE Safe Verify Expert Redirect state (only touched when s2_en != 0):
    //   s_freq[e] = active-slot batch frequency, s_is_super[e] = protected super-expert flag.
    __shared__ int     s_freq[256];
    __shared__ uint8_t s_is_super[256];

    s_mask_lo[tid] = 0ULL;
    s_mask_hi[tid] = 0ULL;

    // Phase 1: Parallel warp-per-token exact Top-8 in pure registers (handles M <= 16!)
    for (int m = warp; m < M_act; m += 8) {
        const float* p0 = router_partials + static_cast<size_t>(m) * 257;
        const float* p1 = router_partials + static_cast<size_t>(M_act + m) * 257;

        float v0 = __ldg(p0 + 0*32 + lane) + __ldg(p1 + 0*32 + lane);
        float v1 = __ldg(p0 + 1*32 + lane) + __ldg(p1 + 1*32 + lane);
        float v2 = __ldg(p0 + 2*32 + lane) + __ldg(p1 + 2*32 + lane);
        float v3 = __ldg(p0 + 3*32 + lane) + __ldg(p1 + 3*32 + lane);
        float v4 = __ldg(p0 + 4*32 + lane) + __ldg(p1 + 4*32 + lane);
        float v5 = __ldg(p0 + 5*32 + lane) + __ldg(p1 + 5*32 + lane);
        float v6 = __ldg(p0 + 6*32 + lane) + __ldg(p1 + 6*32 + lane);
        float v7 = __ldg(p0 + 7*32 + lane) + __ldg(p1 + 7*32 + lane);

        if (lane == 0) {
            float sg = __ldg(p0 + 256) + __ldg(p1 + 256);
            shared_scale[m] = 1.0f / (1.0f + __expf(-sg));
        }

        auto lane_best = [&](float& mv, int& mi) {
            mv = v0; mi = lane;
            if (v1 > mv) { mv = v1; mi = 32 + lane; }
            if (v2 > mv) { mv = v2; mi = 64 + lane; }
            if (v3 > mv) { mv = v3; mi = 96 + lane; }
            if (v4 > mv) { mv = v4; mi = 128 + lane; }
            if (v5 > mv) { mv = v5; mi = 160 + lane; }
            if (v6 > mv) { mv = v6; mi = 192 + lane; }
            if (v7 > mv) { mv = v7; mi = 224 + lane; }
        };

        float my_v; int my_i;
        lane_best(my_v, my_i);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = my_v;
            int   bi = my_i;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_topk_id[m * 8 + k]     = bi;
                s_topk_logits[m * 8 + k] = bv;
            }
            if ((bi & 31) == lane) {
                const int blk = bi >> 5;
                if (blk == 0) v0 = -1e30f;
                else if (blk == 1) v1 = -1e30f;
                else if (blk == 2) v2 = -1e30f;
                else if (blk == 3) v3 = -1e30f;
                else if (blk == 4) v4 = -1e30f;
                else if (blk == 5) v5 = -1e30f;
                else if (blk == 6) v6 = -1e30f;
                else               v7 = -1e30f;
                lane_best(my_v, my_i);
            }
        }
        __syncwarp();
        if (lane < 8) {
            const int slot = m * 8 + lane;
            const float mx = s_topk_logits[m * 8 + 0];
            const float my_e = __expf(s_topk_logits[slot] - mx);
            float w_sum = my_e;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) w_sum += __shfl_xor_sync(0xFFu, w_sum, off, 8);
            const float rw = my_e / w_sum;
            topk_ids[slot]     = s_topk_id[slot];
            topk_weights[slot] = rw;
            s_topk_w[slot]     = rw;
        }
    }
    __syncthreads();

    // Phase 1.5: CoPrune+ Safe single-CTA survivor selection (LuckySpec Module A, §3.1/§3.2).
    //   Anchor t=0 keeps all 8 slots; draft t>=1 keeps its core top-k, every expert that is core
    //   for some token, and slots whose lambda-discounted normalized utility clears the threshold.
    //   Fully skipped when coprune_en == 0 -> 100% bit-identical to the dense baseline.
    if (coprune_en != 0 && M_act >= 2) {
        s_core[tid] = 0;
        s_util[tid] = 0.0f;
        if (tid < 16) {
            float lam_t = 1.0f;
            for (int t = 0; t < tid; ++t) lam_t *= cp_lambda;
            s_lam[tid] = lam_t;
        }
        __syncthreads();

        const int m = tid >> 3;
        const int r = tid & 7;
        // Anchor (m=0) is exact k=8; draft slot 1 uses k_min; deeper drafts use k_tail (+QSA boost).
        const int k_floor = (m == 0) ? 8 : min(8, ((m == 1) ? cp_kmin : cp_ktail) + cp_qsa_boost);

        // Pass 1: core-slot flags + lambda-discounted utility per expert. s_topk_w is already
        // normalized (sum_r w = 1) from Phase 1, so s_util is a normalized survival mass.
        if (tid < total_slots) {
            const int eid = s_topk_id[tid];
            if (r < k_floor) s_core[eid] = 1;
            atomicAdd(&s_util[eid], s_lam[m] * s_topk_w[tid]);
        }
        __syncthreads();

        // Pass 2: drop non-core slots below the window-normalized utility threshold.
        if (tid < total_slots) {
            const int eid = s_topk_id[tid];
            const bool keep = (r < k_floor) || (s_core[eid] != 0) || (s_util[eid] >= cp_wmin_eff);
            if (!keep) {
                s_topk_id[tid] = -1;
                s_topk_w[tid]  = 0.0f;
            }
        }
        __syncthreads();

        // Pass 3: weight-sum-preserving renormalization per token (8-lane butterfly).
        for (int mt = warp; mt < M_act; mt += 8) {
            if (lane < 8) {
                const int slot = mt * 8 + lane;
                float w_sum = s_topk_w[slot];
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) w_sum += __shfl_xor_sync(0xFFu, w_sum, off, 8);
                const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
                const float rw = (s_topk_id[slot] >= 0) ? (s_topk_w[slot] * inv_w) : 0.0f;
                topk_ids[slot]     = s_topk_id[slot];
                topk_weights[slot] = rw;
                s_topk_w[slot]     = rw;
            }
        }
        __syncthreads();
    }

    // Phase 1.75: S2-MoE Safe Verify Expert Redirect (opt-in, speculative verify 2 <= M <= 8).
    //   Weak singleton tail slots (rank >= 2, batch freq == 1, w < thresh * w0) are redirected
    //   to an already batch-shared expert (freq >= 2) maximizing this token's router logit.
    //   Top-1/Top-2 slots and known super-experts are never redirected. Active weights are
    //   renormalized to the pre-redirect row sum and candidates are marked present per token
    //   so no duplicate expert ids are emitted. Skipped when s2_en == 0 (bit-identical baseline).
    if (s2_en != 0 && M_act >= 2 && M_act <= 8) {
        s_freq[tid] = 0;
        s_is_super[tid] = (super_expert_mask != nullptr) ? super_expert_mask[tid] : 0;
        __syncthreads();

        if (tid < total_slots) {
            const int eid = s_topk_id[tid];
            if (eid >= 0) atomicAdd(&s_freq[eid], 1);
        }
        __syncthreads();

        for (int m = warp; m < M_act; m += 8) {
            const int base = m * 8;
            const float* p0 = router_partials + static_cast<size_t>(m) * 257;
            const float* p1 = router_partials + static_cast<size_t>(M_act + m) * 257;
            const float top0 = s_topk_logits[base + 0];
            const float w0 = s_topk_w[base + 0];

            // Top-8 softmax denominator from Phase 1 (lane 0 uses it for candidate router prob).
            float denom_top8 = 1.0f;
            if (lane < 8) {
                float ex = __expf(s_topk_logits[base + lane] - top0);
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    ex += __shfl_xor_sync(0xFFu, ex, off, 8);
                }
                denom_top8 = ex;
            }

            float sum_before = 0.0f;
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) sum_before += s_topk_w[base + k];
            }

            bool did_redirect = false;
            for (int r = 2; r < 8; ++r) { // rank < 2 (Top-1/Top-2) is hard-protected
                const int slot = base + r;
                const int eid = s_topk_id[slot];
                const float wr = s_topk_w[slot];
                const bool eligible = (eid >= 0) && (s_is_super[eid] == 0) &&
                                      (s_freq[eid] == 1) && (w0 > 0.0f) &&
                                      (wr < s2_thresh * w0);
                if (!eligible) continue;

                int cur_id[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) cur_id[k] = s_topk_id[base + k];

                float best_logit = -3.402823466e+38f;
                int best_id = 256;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int c = lane + (j << 5);
                    if (s_freq[c] < 2) continue; // must already be batch-shared (loaded)
                    bool present = false;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (cur_id[k] == c) { present = true; break; }
                    }
                    if (present) continue;
                    const float logit = p0[c] + p1[c];
                    if (!(logit == logit) || logit > 3.402823466e+38f || logit < -3.402823466e+38f) continue;
                    if (!(__expf(logit - top0) > 0.0f)) continue;
                    if (logit > best_logit || (logit == best_logit && c < best_id)) {
                        best_logit = logit;
                        best_id = c;
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ol = __shfl_xor_sync(0xFFFFFFFFu, best_logit, off);
                    const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
                    if (ol > best_logit || (ol == best_logit && oi < best_id)) {
                        best_logit = ol;
                        best_id = oi;
                    }
                }
                int did = 0;
                if (lane == 0 && best_id < 256) {
                    const float p_new = (denom_top8 > 0.0f)
                        ? (__expf(best_logit - top0) / denom_top8) : 0.0f;
                    if (p_new > 0.0f) {
                        s_topk_id[slot] = best_id;
                        s_topk_w[slot] = p_new;
                        did = 1;
                    }
                }
                did = __shfl_sync(0xFFFFFFFFu, did, 0);
                did_redirect = did_redirect || (did != 0);
                __syncwarp();
            }

            if (did_redirect && lane == 0) {
                float sum_after = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) sum_after += s_topk_w[base + k];
                const float scale = (sum_after > 0.0f) ? (sum_before / sum_after) : 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int slot = base + k;
                    const int id = s_topk_id[slot];
                    const float w = (id >= 0) ? (s_topk_w[slot] * scale) : 0.0f;
                    topk_ids[slot] = id;
                    topk_weights[slot] = w;
                    s_topk_w[slot] = w;
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Phase 2: 100% Parallel 256-thread Smem-Ballot Worklist (handles up to 128 slots = M=16!)
    if (tid < total_slots) {
        const int eid = s_topk_id[tid];
        if (eid >= 0) { // CoPrune+ pruned slots (-1) never enter the worklist!
            if (tid < 64) {
                atomicOr(reinterpret_cast<unsigned long long*>(&s_mask_lo[eid]), 1ULL << tid);
            } else {
                atomicOr(reinterpret_cast<unsigned long long*>(&s_mask_hi[eid]), 1ULL << (tid - 64));
            }
        }
    }
    __syncthreads();

    uint64_t mask_lo = s_mask_lo[tid];
    uint64_t mask_hi = s_mask_hi[tid];
    const bool active = ((mask_lo | mask_hi) != 0ULL);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, active);
    const uint32_t w_off  = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 0) s_warp_cnt[warp] = __popc(ballot);
    __syncthreads();

    if (active) {
        uint32_t idx = w_off;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) idx += s_warp_cnt[w];
        }
        MoEExpertWorkItem& it = items[idx];
        it.expert_id = tid;
        int cnt = 0;
        while (mask_lo != 0ULL) {
            const int s = __ffsll(static_cast<long long>(mask_lo)) - 1;
            mask_lo &= (mask_lo - 1ULL);
            it.tok_idx[cnt]  = s >> 3;
            it.slot_idx[cnt] = s;
            it.weight[cnt]   = s_topk_w[s];
            ++cnt;
        }
        while (mask_hi != 0ULL) {
            const int s = 64 + (__ffsll(static_cast<long long>(mask_hi)) - 1);
            mask_hi &= (mask_hi - 1ULL);
            it.tok_idx[cnt]  = s >> 3;
            it.slot_idx[cnt] = s;
            it.weight[cnt]   = s_topk_w[s];
            ++cnt;
        }
        it.count = cnt;
    }
    if (tid == 0) {
        *num_items = static_cast<int32_t>(
            s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3] +
            s_warp_cnt[4] + s_warp_cnt[5] + s_warp_cnt[6] + s_warp_cnt[7]);
    }
}

__global__ __launch_bounds__(32)
void moe_shared_swiglu_rot_batch_kernel(
    const float* __restrict__ sh_gate_f32, // [M, 512]
    const float* __restrict__ sh_up_f32,   // [M, 512]
    const half* __restrict__ sh_down_suh,  // [512]
    half* __restrict__ sh_interm_rot       // [M, 512]
) {
    constexpr int N = ModelConfig::SHARED_INTERMEDIATE;
    const int nb   = blockIdx.x; // 0..3
    const int m    = blockIdx.y; // 0..M-1
    const int lane = threadIdx.x;
    const int col  = (nb << 7) + (lane << 2);
    const size_t off = static_cast<size_t>(m) * N + col;

    float4 gf = *reinterpret_cast<const float4*>(sh_gate_f32 + off);
    float4 uf = *reinterpret_cast<const float4*>(sh_up_f32 + off);
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(sh_down_suh + col));
    half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x);
    half2 ds1 = *reinterpret_cast<const half2*>(&dsu.y);
    auto silu = [](float v) { return v / (1.0f + expf(-v)); };

    float v0 = silu(gf.x) * uf.x * __low2float(ds0);
    float v1 = silu(gf.y) * uf.y * __high2float(ds0);
    float v2 = silu(gf.z) * uf.z * __low2float(ds1);
    float v3 = silu(gf.w) * uf.w * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(sh_interm_rot + off) = ov;
}

// Slot-indexed uniform Routed (+ optional Shared) Input WHT-128 Rotation
// Grid: x = 4 (512-col chunks), y = (max_slots + (sh_gate_suh ? M : 0)) * 2
__global__ __launch_bounds__(128)
void moe_rotate_routed_verify_kernel(
    const half* __restrict__ x,              // [M, 2048]
    const int32_t* __restrict__ topk_ids,    // [M * 8]
    const half* __restrict__ gate_suh,       // [256, 2048]
    const half* __restrict__ up_suh,         // [256, 2048]
    half* __restrict__ xrot_routed,          // [2, M * 8, 2048] (393 KiB @ M=6!)
    int max_slots,
    const half* __restrict__ sh_gate_suh = nullptr,
    const half* __restrict__ sh_up_suh   = nullptr,
    half* __restrict__ xrot_shared       = nullptr
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    const int chunk = blockIdx.x; // 0..3 (512 cols)
    const int job   = blockIdx.y; // 0 .. (max_slots + M_sh) * 2 - 1
    const int slot  = job >> 1;
    const int is_up = job & 1;

    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int col   = ((chunk * 4 + warp) << 7) + (lane << 2);

    const bool is_shared = (slot >= max_slots);
    const int tok = is_shared ? (slot - max_slots) : (slot >> 3);
    if (!is_shared && topk_ids[slot] < 0) return; // CoPrune+ pruned slot: never touch gate_suh/up_suh
    const half* su = is_shared
        ? (is_up ? sh_up_suh : sh_gate_suh)
        : ((is_up ? up_suh : gate_suh) + static_cast<size_t>(topk_ids[slot]) * K);

    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(tok) * K + col));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(su + col));
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));
    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    if (is_shared) {
        const int M_sh = (gridDim.y >> 1) - max_slots;
        *reinterpret_cast<uint2*>(xrot_shared + (static_cast<size_t>(is_up) * M_sh + tok) * K + col) = ov;
    } else {
        *reinterpret_cast<uint2*>(xrot_routed + (static_cast<size_t>(is_up) * max_slots + slot) * K + col) = ov;
    }
}

// 4-BPW Slot-Indexed Routed Gate+Up (+ optional 6-BPW Shared-First at blockIdx.z < 2) for M=2..8
// Grid: x = 8 (n_blk), y = K_GRID, z = max_items * 2 (+ 2 when sh_gate_trellis != nullptr)
template <int K_GRID, int BITS = 4, bool X_PREFETCH = false, bool NT = false>
__global__ __launch_bounds__(128)
void moe_gate_up_verify_routed_4bit_kernel(
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const half* __restrict__ xrot_routed,     // [2, max_slots, 2048]
    const uint16_t* __restrict__ gate_trellis,// [256, 128, 32, 16*BITS]
    const uint16_t* __restrict__ up_trellis,  // [256, 128, 32, 16*BITS]
    float* __restrict__ partials_routed,      // [2, max_slots, K_GRID, 512]
    int max_slots,
    const uint16_t* __restrict__ sh_gate_trellis = nullptr,
    const uint16_t* __restrict__ sh_up_trellis   = nullptr,
    const half* __restrict__ xrot_shared         = nullptr,
    float* __restrict__ partials_shared          = nullptr,
    int M_sh                                     = 0,
    size_t gate_trellis_stride                   = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    size_t up_trellis_stride                     = MoEWeights::EXPERT_TRELLIS_U16_STRIDE
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int TOTAL_KT = K >> 4;                 // 128
    constexpr int N_TILES = N >> 4;                  // 32
    constexpr int KT_PER = TOTAL_KT / K_GRID;

    const int n_blk = blockIdx.x; // 0..7
    const int ks    = blockIdx.y; // 0..K_GRID-1
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;

    const bool has_shared = (sh_gate_trellis != nullptr);
    if (has_shared && blockIdx.z < 2) {
        // 6-bpw Shared Expert Gate (z=0) / Up (z=1) launched FIRST for 100% GPU overlap with Routed!
        const int is_up = blockIdx.z;
        constexpr int TILE_U32 = 48;
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(is_up ? sh_up_trellis : sh_gate_trellis);
        const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;
        Dq6LaneMeta m6(lane);
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        {
#if defined(NEFON_HIP_WMMA_GFX11)
            __shared__ uint32_t s_w[4][2][16][12];
#endif
            const int wcol = lane & 15;
            const int whi  = lane >> 4;
            const bool valid_w = (wcol < M_sh);
            const half* x_wptr = valid_w
                ? (xrot_shared + (static_cast<size_t>(is_up) * M_sh + wcol) * K + (k_start << 4))
                : nullptr;
            wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const wmma_hv_t zero_hv = {};
            uint32_t p_lo = ld_weight<NT>(tile_ptr + lane);
            uint32_t p_hi = (lane < 16) ? ld_weight<NT>(tile_ptr + 32 + lane) : 0u;
            for (int i = 0; i < KT_PER; ++i) {
                const uint32_t* nxt_ptr = tile_ptr + kt_stride;
                uint32_t n_lo = 0u, n_hi = 0u;
                if (i + 1 < KT_PER) {
                    n_lo = ld_weight<NT>(nxt_ptr + lane);
                    if (lane < 16) n_hi = ld_weight<NT>(nxt_ptr + 32 + lane);
                }
                uint32_t a0, a1, a2, a3;
                dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, s_w[warp][i & 1]);
#else
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
                const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                tile_ptr = nxt_ptr;
                x_wptr  += 16;
                p_lo = n_lo; p_hi = n_hi;
            }
            if (valid_w) {
                float* dst = partials_shared + ((static_cast<size_t>(is_up) * M_sh + wcol) * K_GRID + ks) * N + n_tile * 16;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[wmma_acc_row(j, whi)] = wacc[j];
            }
            return;
        }
#else
        const bool valid_b = (group_id < M_sh);
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
            xrot_shared + (static_cast<size_t>(is_up) * M_sh + (valid_b ? group_id : 0)) * K + (k_start << 4) + k_off0);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t p_lo = ld_weight<NT>(tile_ptr + lane);
        uint32_t p_hi = (lane < 16) ? ld_weight<NT>(tile_ptr + 32 + lane) : 0u;
        for (int i = 0; i < KT_PER; ++i) {
            const uint32_t* nxt_ptr = tile_ptr + kt_stride;
            uint32_t n_lo = 0u, n_hi = 0u;
            if (i + 1 < KT_PER) {
                n_lo = ld_weight<NT>(nxt_ptr + lane);
                if (lane < 16) n_hi = ld_weight<NT>(nxt_ptr + 32 + lane);
            }
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
            uint32_t b0 = valid_b ? __ldg(x_ptr0) : 0u;
            uint32_t b1 = valid_b ? __ldg(x_ptr0 + 4) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr = nxt_ptr;
            x_ptr0  += 8;
            p_lo = n_lo; p_hi = n_hi;
        }
        const int m0 = tid_in_g * 2, m1 = m0 + 1;
        const int n_lo = n_tile * 16 + group_id;
        if (m0 < M_sh) {
            float* dst = partials_shared + ((static_cast<size_t>(is_up) * M_sh + m0) * K_GRID + ks) * N;
            dst[n_lo] = d0; dst[n_lo + 8] = d2;
        }
        if (m1 < M_sh) {
            float* dst = partials_shared + ((static_cast<size_t>(is_up) * M_sh + m1) * K_GRID + ks) * N;
            dst[n_lo] = d1; dst[n_lo + 8] = d3;
        }
        return;
#endif
    }

    const int job = has_shared ? (blockIdx.z - 2) : blockIdx.z;
    const int idx = job >> 1;
    if (idx >= *num_items) return;
    const int is_up = job & 1;

    const MoEExpertWorkItem& item = items[idx];
    const int C = item.count;
    const int eid = item.expert_id;
    const bool valid_b = (group_id < C);
    const int x_slot = valid_b ? item.slot_idx[group_id] : item.slot_idx[0];
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
        xrot_routed + (static_cast<size_t>(is_up) * max_slots + x_slot) * K + (k_start << 4) + k_off0);

    constexpr int TILE_U32 = exl3_tile_u32(BITS);
    const size_t trellis_stride = is_up ? up_trellis_stride : gate_trellis_stride;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * trellis_stride);
    const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
    const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;
    const uint32_t* tp_lane = tile_ptr + lane;
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);
    (void)m5; (void)m6; (void)tile_ptr; (void)tp_lane;

#if defined(__HIP_PLATFORM_AMD__)
    const size_t up_off_hip = static_cast<size_t>(is_up) * max_slots;
    if (C == 1) {
        float d0 = 0.0f, d2 = 0.0f;
        uint32_t xb0 = 0u, xb1 = 0u;
        if constexpr (X_PREFETCH) {
            xb0 = __ldg(x_ptr0);
            xb1 = __ldg(x_ptr0 + 4);
        }
        if constexpr (BITS == 4) {
            uint32_t p_lo = ld_weight<NT>(tp_lane);
            for (int i = 0; i < KT_PER; ++i) {
                const uint32_t p_next = (i + 1 < KT_PER) ? ld_weight<NT>(tp_lane + kt_stride) : 0u;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
                uint32_t b0, b1;
                if constexpr (X_PREFETCH) {
                    b0 = xb0; b1 = xb1;
                    if (i + 1 < KT_PER) {
                        xb0 = __ldg(x_ptr0 + 8);
                        xb1 = __ldg(x_ptr0 + 12);
                    }
                } else {
                    b0 = __ldg(x_ptr0);
                    b1 = __ldg(x_ptr0 + 4);
                }
                d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
                d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
                tp_lane += kt_stride;
                x_ptr0  += 8;
                p_lo     = p_next;
            }
        } else {
            for (int i = 0; i < KT_PER; ++i) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<BITS, NT>(tile_ptr, lane, m5, m6, a0, a1, a2, a3);
                uint32_t b0, b1;
                if constexpr (X_PREFETCH) {
                    b0 = xb0; b1 = xb1;
                    if (i + 1 < KT_PER) {
                        xb0 = __ldg(x_ptr0 + 8);
                        xb1 = __ldg(x_ptr0 + 12);
                    }
                } else {
                    b0 = __ldg(x_ptr0);
                    b1 = __ldg(x_ptr0 + 4);
                }
                d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
                d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
                tile_ptr += kt_stride;
                x_ptr0   += 8;
            }
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
        if (tid_in_g == 0) {
            const int n_lo = n_tile * 16 + group_id;
            float* dst = partials_routed + ((up_off_hip + item.slot_idx[0]) * K_GRID + ks) * N;
            dst[n_lo]     = d0;
            dst[n_lo + 8] = d2;
        }
        return;
    }
    if (C == 2) {
        const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(
            xrot_routed + (up_off_hip + item.slot_idx[0]) * K + (k_start << 4) + k_off0);
        const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(
            xrot_routed + (up_off_hip + item.slot_idx[1]) * K + (k_start << 4) + k_off0);
        float d0_0 = 0.0f, d2_0 = 0.0f, d0_1 = 0.0f, d2_1 = 0.0f;
        uint32_t xb00 = 0u, xb01 = 0u, xb10 = 0u, xb11 = 0u;
        if constexpr (X_PREFETCH) {
            xb00 = __ldg(xp0); xb01 = __ldg(xp0 + 4);
            xb10 = __ldg(xp1); xb11 = __ldg(xp1 + 4);
        }
        if constexpr (BITS == 4) {
            uint32_t p_lo = ld_weight<NT>(tp_lane);
            for (int i = 0; i < KT_PER; ++i) {
                const uint32_t p_next = (i + 1 < KT_PER) ? ld_weight<NT>(tp_lane + kt_stride) : 0u;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
                uint32_t b00, b01, b10, b11;
                if constexpr (X_PREFETCH) {
                    b00 = xb00; b01 = xb01;
                    b10 = xb10; b11 = xb11;
                    if (i + 1 < KT_PER) {
                        xb00 = __ldg(xp0 + 8); xb01 = __ldg(xp0 + 12);
                        xb10 = __ldg(xp1 + 8); xb11 = __ldg(xp1 + 12);
                    }
                } else {
                    b00 = __ldg(xp0); b01 = __ldg(xp0 + 4);
                    b10 = __ldg(xp1); b11 = __ldg(xp1 + 4);
                }
                d0_0 = dot2_f16_acc(a0, b00, dot2_f16_acc(a2, b01, d0_0));
                d2_0 = dot2_f16_acc(a1, b00, dot2_f16_acc(a3, b01, d2_0));
                d0_1 = dot2_f16_acc(a0, b10, dot2_f16_acc(a2, b11, d0_1));
                d2_1 = dot2_f16_acc(a1, b10, dot2_f16_acc(a3, b11, d2_1));
                tp_lane += kt_stride;
                xp0 += 8; xp1 += 8;
                p_lo = p_next;
            }
        } else {
            for (int i = 0; i < KT_PER; ++i) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<BITS, NT>(tile_ptr, lane, m5, m6, a0, a1, a2, a3);
                uint32_t b00, b01, b10, b11;
                if constexpr (X_PREFETCH) {
                    b00 = xb00; b01 = xb01;
                    b10 = xb10; b11 = xb11;
                    if (i + 1 < KT_PER) {
                        xb00 = __ldg(xp0 + 8); xb01 = __ldg(xp0 + 12);
                        xb10 = __ldg(xp1 + 8); xb11 = __ldg(xp1 + 12);
                    }
                } else {
                    b00 = __ldg(xp0); b01 = __ldg(xp0 + 4);
                    b10 = __ldg(xp1); b11 = __ldg(xp1 + 4);
                }
                d0_0 = dot2_f16_acc(a0, b00, dot2_f16_acc(a2, b01, d0_0));
                d2_0 = dot2_f16_acc(a1, b00, dot2_f16_acc(a3, b01, d2_0));
                d0_1 = dot2_f16_acc(a0, b10, dot2_f16_acc(a2, b11, d0_1));
                d2_1 = dot2_f16_acc(a1, b10, dot2_f16_acc(a3, b11, d2_1));
                tile_ptr += kt_stride;
                xp0 += 8; xp1 += 8;
            }
        }
        d0_0 += __shfl_xor(d0_0, 1, 32); d0_0 += __shfl_xor(d0_0, 2, 32);
        d2_0 += __shfl_xor(d2_0, 1, 32); d2_0 += __shfl_xor(d2_0, 2, 32);
        d0_1 += __shfl_xor(d0_1, 1, 32); d0_1 += __shfl_xor(d0_1, 2, 32);
        d2_1 += __shfl_xor(d2_1, 1, 32); d2_1 += __shfl_xor(d2_1, 2, 32);
        if (tid_in_g == 0) {
            const int n_lo = n_tile * 16 + group_id;
            float* dst0 = partials_routed + ((up_off_hip + item.slot_idx[0]) * K_GRID + ks) * N;
            float* dst1 = partials_routed + ((up_off_hip + item.slot_idx[1]) * K_GRID + ks) * N;
            dst0[n_lo] = d0_0; dst0[n_lo + 8] = d2_0;
            dst1[n_lo] = d0_1; dst1[n_lo + 8] = d2_1;
        }
        return;
    }
#if defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12)
    {
#if defined(NEFON_HIP_WMMA_GFX11)
        __shared__ uint32_t s_w[4][2][16][12];
#endif
        const int wcol = lane & 15;
        const int whi  = lane >> 4;
        const bool valid_w = (wcol < C);
        const int w_slot = valid_w ? item.slot_idx[wcol] : item.slot_idx[0];
        const half* x_wptr = valid_w
            ? (xrot_routed + (up_off_hip + w_slot) * K + (k_start << 4))
            : nullptr;
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        if constexpr (BITS == 4) {
            uint32_t p_lo = ld_weight<NT>(tp_lane);
            for (int i = 0; i < KT_PER; ++i) {
                const uint32_t p_next = (i + 1 < KT_PER) ? ld_weight<NT>(tp_lane + kt_stride) : 0u;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, s_w[warp][i & 1]);
#else
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
                const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                tp_lane += kt_stride;
                x_wptr  += 16;
                p_lo     = p_next;
            }
        } else {
            for (int i = 0; i < KT_PER; ++i) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<BITS, NT>(tile_ptr, lane, m5, m6, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, s_w[warp][i & 1]);
#else
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
                const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                tile_ptr += kt_stride;
                x_wptr   += 16;
            }
        }
        if (valid_w) {
            float* dst = partials_routed + ((up_off_hip + w_slot) * K_GRID + ks) * N + n_tile * 16;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[wmma_acc_row(j, whi)] = wacc[j];
        }
        return;
    }
#endif
#endif

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int i = 0; i < KT_PER; ++i) {
        uint32_t a0, a1, a2, a3;
        if constexpr (BITS == 4) {
            uint32_t p_lo = ld_weight<NT>(tp_lane);
            dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            tp_lane += kt_stride;
        } else {
            dq8_mul1_bits_mma_a<BITS, NT>(tile_ptr, lane, m5, m6, a0, a1, a2, a3);
            tile_ptr += kt_stride;
        }
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = __ldg(x_ptr0);
            b1 = __ldg(x_ptr0 + 4);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        x_ptr0  += 8;
    }

    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    const int n_lo = n_tile * 16 + group_id;
    const size_t up_off = static_cast<size_t>(is_up) * max_slots;
    if (m0 < C) {
        float* dst = partials_routed + ((up_off + item.slot_idx[m0]) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
    if (m1 < C) {
        float* dst = partials_routed + ((up_off + item.slot_idx[m1]) * K_GRID + ks) * N;
        dst[n_lo]     = d1;
        dst[n_lo + 8] = d3;
    }
}

// High-occupancy uniform 1-warp/CTA SwiGLU + WHT128(down_suh) for M=2..8 routed (+ optional shared) experts!
// Grid: x = 4 (128-col WHT blocks), y = max_slots (+ M_sh when partials_shared != nullptr)
template <int K_GRID>
__global__ __launch_bounds__(32)
void moe_reduce_swiglu_verify_routed_kernel(
    const int32_t* __restrict__ topk_ids,      // [max_slots]
    const float* __restrict__ partials_routed, // [2, max_slots, K_GRID, 512]
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    half* __restrict__ interm_routed,          // [max_slots, 512]
    int max_slots,
    const float* __restrict__ partials_shared = nullptr, // [2, M_sh, K_GRID, 512]
    const half* __restrict__ sh_gate_svh      = nullptr,
    const half* __restrict__ sh_up_svh        = nullptr,
    const half* __restrict__ sh_down_suh      = nullptr,
    half* __restrict__ sh_interm_rot          = nullptr  // [M_sh, 512]
) {
    constexpr int N = ModelConfig::MOE_INTERMEDIATE;
    const int nb   = blockIdx.x; // 0..3
    const int slot = blockIdx.y; // 0..max_slots+M_sh-1
    const int lane = threadIdx.x;
    const int col  = (nb << 7) + (lane << 2);

    const bool is_shared = (slot >= max_slots);
    if (!is_shared && topk_ids[slot] < 0) return; // CoPrune+ pruned slot: never index gate_svh/up_svh/down_suh
    const float* pg;
    const float* pu;
    if (is_shared) {
        const int m = slot - max_slots;
        const int M_sh = gridDim.y - max_slots;
        pg = partials_shared + static_cast<size_t>(m) * K_GRID * N + col;
        pu = partials_shared + static_cast<size_t>(M_sh + m) * K_GRID * N + col;
    } else {
        pg = partials_routed + static_cast<size_t>(slot) * K_GRID * N + col;
        pu = partials_routed + static_cast<size_t>(max_slots + slot) * K_GRID * N + col;
    }

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < K_GRID; ++ks) {
        float4 gf = *reinterpret_cast<const float4*>(pg + ks * N);
        float4 uf = *reinterpret_cast<const float4*>(pu + ks * N);
        g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
        u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
    }
    wht128_warp_f32(g0, g1, g2, g3, lane);
    wht128_warp_f32(u0, u1, u2, u3, lane);

    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(
        is_shared ? (sh_gate_svh + col) : (gate_svh + static_cast<size_t>(topk_ids[slot]) * N + col)));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(
        is_shared ? (sh_up_svh   + col) : (up_svh   + static_cast<size_t>(topk_ids[slot]) * N + col)));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(
        is_shared ? (sh_down_suh + col) : (down_suh + static_cast<size_t>(topk_ids[slot]) * N + col)));
    const half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    const half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    const half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);
    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };

    float v0 = silu(g0 * __low2float(gs0))  * (u0 * __low2float(us0))  * __low2float(ds0);
    float v1 = silu(g1 * __high2float(gs0)) * (u1 * __high2float(us0)) * __high2float(ds0);
    float v2 = silu(g2 * __low2float(gs1))  * (u2 * __low2float(us1))  * __low2float(ds1);
    float v3 = silu(g3 * __high2float(gs1)) * (u3 * __high2float(us1)) * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    if (is_shared) {
        *reinterpret_cast<uint2*>(sh_interm_rot + static_cast<size_t>(slot - max_slots) * N + col) = ov;
    } else {
        *reinterpret_cast<uint2*>(interm_routed + static_cast<size_t>(slot) * N + col) = ov;
    }
}

// 4-BPW Routed Down (+ optional 6-BPW Shared-First at blockIdx.z == 0) for M=2..8
// Grid: x = 32 (n_blk), y = K_GRID, z = max_items (+ 1 when sh_down_trellis != nullptr)
template <int K_GRID, int BITS = 4, bool X_PREFETCH = false, bool NT = false>
__global__ __launch_bounds__(128)
void moe_down_verify_routed_4bit_splitk_kernel(
    const half* __restrict__ interm_routed,   // [M * 8, 512]
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const uint16_t* __restrict__ down_trellis,// [256, 32, 128, 16*BITS]
    float* __restrict__ down_partials,        // [M * 8, K_GRID, 2048]
    const half* __restrict__ sh_interm_rot      = nullptr, // [M_sh, 512]
    const uint16_t* __restrict__ sh_down_trellis = nullptr,
    float* __restrict__ sh_down_partials        = nullptr, // [M_sh, K_GRID, 2048]
    int M_sh                                    = 0,
    size_t down_trellis_stride                  = MoEWeights::EXPERT_TRELLIS_U16_STRIDE
) {
    constexpr int K = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int N = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int TOTAL_KT = K >> 4;                 // 32
    constexpr int N_TILES_TOTAL = N >> 4;            // 128
    constexpr int KT_PER = TOTAL_KT / K_GRID;

    const int n_blk = blockIdx.x; // 0..31
    const int ks    = blockIdx.y; // 0..K_GRID-1
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;

    const bool has_shared = (sh_down_trellis != nullptr);
    if (has_shared && blockIdx.z == 0) {
        constexpr int TILE_U32 = 48;
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(sh_down_trellis);
        const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * TILE_U32;
        Dq6LaneMeta m6(lane);
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        {
#if defined(NEFON_HIP_WMMA_GFX11)
            __shared__ uint32_t s_w[4][2][16][12];
#endif
            const int wcol = lane & 15;
            const int whi  = lane >> 4;
            const bool valid_w = (wcol < M_sh);
            const half* x_wptr = valid_w
                ? (sh_interm_rot + static_cast<size_t>(wcol) * K + (k_start << 4))
                : nullptr;
            wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const wmma_hv_t zero_hv = {};
            uint32_t p_lo = ld_weight<NT>(tile_ptr + lane);
            uint32_t p_hi = (lane < 16) ? ld_weight<NT>(tile_ptr + 32 + lane) : 0u;
            for (int i = 0; i < KT_PER; ++i) {
                const uint32_t* nxt_ptr = tile_ptr + kt_stride;
                uint32_t n_lo = 0u, n_hi = 0u;
                if (i + 1 < KT_PER) {
                    n_lo = ld_weight<NT>(nxt_ptr + lane);
                    if (lane < 16) n_hi = ld_weight<NT>(nxt_ptr + 32 + lane);
                }
                uint32_t a0, a1, a2, a3;
                dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, s_w[warp][i & 1]);
#else
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
                const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                tile_ptr = nxt_ptr;
                x_wptr  += 16;
                p_lo = n_lo; p_hi = n_hi;
            }
            if (valid_w) {
                float* dst = sh_down_partials + (static_cast<size_t>(wcol) * K_GRID + ks) * N + n_tile * 16;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[wmma_acc_row(j, whi)] = wacc[j];
            }
            return;
        }
#else
        const bool valid_b = (group_id < M_sh);
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
            sh_interm_rot + static_cast<size_t>(valid_b ? group_id : 0) * K + (k_start << 4) + k_off0);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t p_lo = ld_weight<NT>(tile_ptr + lane);
        uint32_t p_hi = (lane < 16) ? ld_weight<NT>(tile_ptr + 32 + lane) : 0u;
        for (int i = 0; i < KT_PER; ++i) {
            const uint32_t* nxt_ptr = tile_ptr + kt_stride;
            uint32_t n_lo = 0u, n_hi = 0u;
            if (i + 1 < KT_PER) {
                n_lo = ld_weight<NT>(nxt_ptr + lane);
                if (lane < 16) n_hi = ld_weight<NT>(nxt_ptr + 32 + lane);
            }
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
            uint32_t b0 = valid_b ? __ldg(x_ptr0) : 0u;
            uint32_t b1 = valid_b ? __ldg(x_ptr0 + 4) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr = nxt_ptr;
            x_ptr0  += 8;
            p_lo = n_lo; p_hi = n_hi;
        }
        const int m0 = tid_in_g * 2, m1 = m0 + 1;
        const int n_lo = n_tile * 16 + group_id;
        if (m0 < M_sh) {
            float* dst = sh_down_partials + (static_cast<size_t>(m0) * K_GRID + ks) * N;
            dst[n_lo] = d0; dst[n_lo + 8] = d2;
        }
        if (m1 < M_sh) {
            float* dst = sh_down_partials + (static_cast<size_t>(m1) * K_GRID + ks) * N;
            dst[n_lo] = d1; dst[n_lo + 8] = d3;
        }
        return;
#endif
    }

    const int idx = has_shared ? (blockIdx.z - 1) : blockIdx.z;
    if (idx >= *num_items) return;

    const MoEExpertWorkItem& item = items[idx];
    const int C   = item.count;
    const int eid = item.expert_id;
    const bool valid_b = (group_id < C);
    const int x_slot = valid_b ? item.slot_idx[group_id] : item.slot_idx[0];
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
        interm_routed + static_cast<size_t>(x_slot) * K + (k_start << 4) + k_off0);

    constexpr int TILE_U32 = exl3_tile_u32(BITS);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        down_trellis + static_cast<size_t>(eid) * down_trellis_stride);
    const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
    const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * TILE_U32;
    const uint32_t* tp_lane = tile_ptr + lane;
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);
    (void)m5; (void)m6; (void)tile_ptr; (void)tp_lane;

#if defined(__HIP_PLATFORM_AMD__)
    if (C == 1) {
        float d0 = 0.0f, d2 = 0.0f;
        uint32_t xb0 = 0u, xb1 = 0u;
        if constexpr (X_PREFETCH) {
            xb0 = __ldg(x_ptr0);
            xb1 = __ldg(x_ptr0 + 4);
        }
        if constexpr (BITS == 4) {
            uint32_t cur_w = ld_weight<NT>(tp_lane);
            for (int i = 0; i < KT_PER; ++i) {
                const uint32_t next_w = (i + 1 < KT_PER) ? ld_weight<NT>(tp_lane + kt_stride) : 0u;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
                uint32_t b0, b1;
                if constexpr (X_PREFETCH) {
                    b0 = xb0; b1 = xb1;
                    if (i + 1 < KT_PER) {
                        xb0 = __ldg(x_ptr0 + 8);
                        xb1 = __ldg(x_ptr0 + 12);
                    }
                } else {
                    b0 = __ldg(x_ptr0);
                    b1 = __ldg(x_ptr0 + 4);
                }
                d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
                d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
                tp_lane += kt_stride;
                x_ptr0  += 8;
                cur_w    = next_w;
            }
        } else {
            for (int i = 0; i < KT_PER; ++i) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<BITS, NT>(tile_ptr, lane, m5, m6, a0, a1, a2, a3);
                uint32_t b0, b1;
                if constexpr (X_PREFETCH) {
                    b0 = xb0; b1 = xb1;
                    if (i + 1 < KT_PER) {
                        xb0 = __ldg(x_ptr0 + 8);
                        xb1 = __ldg(x_ptr0 + 12);
                    }
                } else {
                    b0 = __ldg(x_ptr0);
                    b1 = __ldg(x_ptr0 + 4);
                }
                d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
                d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
                tile_ptr += kt_stride;
                x_ptr0   += 8;
            }
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
        if (tid_in_g == 0) {
            const int n_lo = n_tile * 16 + group_id;
            float* dst = down_partials + (static_cast<size_t>(item.slot_idx[0]) * K_GRID + ks) * N;
            dst[n_lo]     = d0;
            dst[n_lo + 8] = d2;
        }
        return;
    }
    if (C == 2) {
        const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(
            interm_routed + static_cast<size_t>(item.slot_idx[0]) * K + (k_start << 4) + k_off0);
        const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(
            interm_routed + static_cast<size_t>(item.slot_idx[1]) * K + (k_start << 4) + k_off0);
        float d0_0 = 0.0f, d2_0 = 0.0f, d0_1 = 0.0f, d2_1 = 0.0f;
        uint32_t xb00 = 0u, xb01 = 0u, xb10 = 0u, xb11 = 0u;
        if constexpr (X_PREFETCH) {
            xb00 = __ldg(xp0); xb01 = __ldg(xp0 + 4);
            xb10 = __ldg(xp1); xb11 = __ldg(xp1 + 4);
        }
        if constexpr (BITS == 4) {
            uint32_t cur_w = ld_weight<NT>(tp_lane);
            for (int i = 0; i < KT_PER; ++i) {
                const uint32_t next_w = (i + 1 < KT_PER) ? ld_weight<NT>(tp_lane + kt_stride) : 0u;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
                uint32_t b00, b01, b10, b11;
                if constexpr (X_PREFETCH) {
                    b00 = xb00; b01 = xb01;
                    b10 = xb10; b11 = xb11;
                    if (i + 1 < KT_PER) {
                        xb00 = __ldg(xp0 + 8); xb01 = __ldg(xp0 + 12);
                        xb10 = __ldg(xp1 + 8); xb11 = __ldg(xp1 + 12);
                    }
                } else {
                    b00 = __ldg(xp0); b01 = __ldg(xp0 + 4);
                    b10 = __ldg(xp1); b11 = __ldg(xp1 + 4);
                }
                d0_0 = dot2_f16_acc(a0, b00, dot2_f16_acc(a2, b01, d0_0));
                d2_0 = dot2_f16_acc(a1, b00, dot2_f16_acc(a3, b01, d2_0));
                d0_1 = dot2_f16_acc(a0, b10, dot2_f16_acc(a2, b11, d0_1));
                d2_1 = dot2_f16_acc(a1, b10, dot2_f16_acc(a3, b11, d2_1));
                tp_lane += kt_stride;
                xp0 += 8; xp1 += 8;
                cur_w = next_w;
            }
        } else {
            for (int i = 0; i < KT_PER; ++i) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<BITS, NT>(tile_ptr, lane, m5, m6, a0, a1, a2, a3);
                uint32_t b00, b01, b10, b11;
                if constexpr (X_PREFETCH) {
                    b00 = xb00; b01 = xb01;
                    b10 = xb10; b11 = xb11;
                    if (i + 1 < KT_PER) {
                        xb00 = __ldg(xp0 + 8); xb01 = __ldg(xp0 + 12);
                        xb10 = __ldg(xp1 + 8); xb11 = __ldg(xp1 + 12);
                    }
                } else {
                    b00 = __ldg(xp0); b01 = __ldg(xp0 + 4);
                    b10 = __ldg(xp1); b11 = __ldg(xp1 + 4);
                }
                d0_0 = dot2_f16_acc(a0, b00, dot2_f16_acc(a2, b01, d0_0));
                d2_0 = dot2_f16_acc(a1, b00, dot2_f16_acc(a3, b01, d2_0));
                d0_1 = dot2_f16_acc(a0, b10, dot2_f16_acc(a2, b11, d0_1));
                d2_1 = dot2_f16_acc(a1, b10, dot2_f16_acc(a3, b11, d2_1));
                tile_ptr += kt_stride;
                xp0 += 8; xp1 += 8;
            }
        }
        d0_0 += __shfl_xor(d0_0, 1, 32); d0_0 += __shfl_xor(d0_0, 2, 32);
        d2_0 += __shfl_xor(d2_0, 1, 32); d2_0 += __shfl_xor(d2_0, 2, 32);
        d0_1 += __shfl_xor(d0_1, 1, 32); d0_1 += __shfl_xor(d0_1, 2, 32);
        d2_1 += __shfl_xor(d2_1, 1, 32); d2_1 += __shfl_xor(d2_1, 2, 32);
        if (tid_in_g == 0) {
            const int n_lo = n_tile * 16 + group_id;
            float* dst0 = down_partials + (static_cast<size_t>(item.slot_idx[0]) * K_GRID + ks) * N;
            float* dst1 = down_partials + (static_cast<size_t>(item.slot_idx[1]) * K_GRID + ks) * N;
            dst0[n_lo] = d0_0; dst0[n_lo + 8] = d2_0;
            dst1[n_lo] = d0_1; dst1[n_lo + 8] = d2_1;
        }
        return;
    }
#if defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12)
    {
#if defined(NEFON_HIP_WMMA_GFX11)
        __shared__ uint32_t s_w[4][2][16][12];
#endif
        const int wcol = lane & 15;
        const int whi  = lane >> 4;
        const bool valid_w = (wcol < C);
        const int w_slot = valid_w ? item.slot_idx[wcol] : item.slot_idx[0];
        const half* x_wptr = valid_w
            ? (interm_routed + static_cast<size_t>(w_slot) * K + (k_start << 4))
            : nullptr;
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        if constexpr (BITS == 4) {
            uint32_t cur_w = ld_weight<NT>(tp_lane);
            for (int i = 0; i < KT_PER; ++i) {
                const uint32_t next_w = (i + 1 < KT_PER) ? ld_weight<NT>(tp_lane + kt_stride) : 0u;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, s_w[warp][i & 1]);
#else
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
                const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                tp_lane += kt_stride;
                x_wptr  += 16;
                cur_w    = next_w;
            }
        } else {
            for (int i = 0; i < KT_PER; ++i) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_bits_mma_a<BITS, NT>(tile_ptr, lane, m5, m6, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, s_w[warp][i & 1]);
#else
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
                const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                tile_ptr += kt_stride;
                x_wptr   += 16;
            }
        }
        if (valid_w) {
            float* dst = down_partials + (static_cast<size_t>(w_slot) * K_GRID + ks) * N + n_tile * 16;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[wmma_acc_row(j, whi)] = wacc[j];
        }
        return;
    }
#endif
#endif

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int i = 0; i < KT_PER; ++i) {
        uint32_t a0, a1, a2, a3;
        if constexpr (BITS == 4) {
            uint32_t cur_w = ld_weight<NT>(tp_lane);
            dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
            tp_lane += kt_stride;
        } else {
            dq8_mul1_bits_mma_a<BITS, NT>(tile_ptr, lane, m5, m6, a0, a1, a2, a3);
            tile_ptr += kt_stride;
        }
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = __ldg(x_ptr0);
            b1 = __ldg(x_ptr0 + 4);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        x_ptr0  += 8;
    }

    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    const int n_lo = n_tile * 16 + group_id;
    if (m0 < C) {
        float* dst = down_partials + (static_cast<size_t>(item.slot_idx[m0]) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
    if (m1 < C) {
        float* dst = down_partials + (static_cast<size_t>(item.slot_idx[m1]) * K_GRID + ks) * N;
        dst[n_lo]     = d1;
        dst[n_lo + 8] = d3;
    }
}

// Deterministic Fused Reduce + WHT-128 + svh*w + Shared+Routed Sum (BIT-EXACT with M=1!)
// Grid: x = 16 (128-col blocks of 2048), y = M
// Block: 256 threads (8 warps routed + pre-reduced shared_out_f32) OR 288 threads (9 warps when sh_down_partials != nullptr)
template <int K_GRID>
__global__ __launch_bounds__(288)
void moe_down_verify_routed_plus_shared_sum_kernel(
    const float* __restrict__ down_partials, // [M * 8, K_GRID, 2048]
    const float* __restrict__ shared_out_f32,// [M, 2048] or nullptr when sh_down_partials != nullptr
    const int32_t* __restrict__ topk_ids,    // [M, 8]
    const float* __restrict__ topk_weights,  // [M, 8]
    const float* __restrict__ shared_scale,  // [M]
    const half* __restrict__ down_svh,       // [256, 2048]
    float* __restrict__ out_f32,             // [M, 2048]
    const float* __restrict__ sh_down_partials = nullptr, // [M, K_GRID, 2048]
    const half* __restrict__ sh_down_svh       = nullptr  // [2048]
) {
    constexpr int N = ModelConfig::HIDDEN_SIZE;
    const int n_block = blockIdx.x; // 0..15
    const int m       = blockIdx.y; // 0..M-1
    const int e       = threadIdx.x >> 5; // 0..7 (or 8 for unified shared)
    const int lane    = threadIdx.x & 31;
    const int col4    = lane << 2;
    const int out_col = n_block * 128 + col4;

    __shared__ float s_exp[9][128];

    const int slot = m * 8 + e; // routed slot index (only used when e < 8)
    if (e < 8 && (topk_ids[slot] < 0 || topk_weights[slot] == 0.0f)) {
        // CoPrune+ pruned slot: contribute an exact zero, never index down_svh or down_partials!
        *reinterpret_cast<float4*>(&s_exp[e][col4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else if (e < 8) {
        float4 f0 = *reinterpret_cast<const float4*>(down_partials + (static_cast<size_t>(slot) * K_GRID + 0) * N + out_col);
        float v0 = f0.x, v1 = f0.y, v2 = f0.z, v3 = f0.w;
        if constexpr (K_GRID == 2) {
            float4 f1 = *reinterpret_cast<const float4*>(down_partials + (static_cast<size_t>(slot) * K_GRID + 1) * N + out_col);
            v0 += f1.x; v1 += f1.y; v2 += f1.z; v3 += f1.w;
        }
        wht128_warp_f32(v0, v1, v2, v3, lane);

        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(
            down_svh + static_cast<size_t>(topk_ids[slot]) * N + out_col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float w = topk_weights[slot];
        v0 *= __low2float(s0)  * w;
        v1 *= __high2float(s0) * w;
        v2 *= __low2float(s1)  * w;
        v3 *= __high2float(s1) * w;
        *reinterpret_cast<float4*>(&s_exp[e][col4]) = make_float4(v0, v1, v2, v3);
    } else if (sh_down_partials != nullptr) {
        float4 f0 = *reinterpret_cast<const float4*>(sh_down_partials + (static_cast<size_t>(m) * K_GRID + 0) * N + out_col);
        float v0 = f0.x, v1 = f0.y, v2 = f0.z, v3 = f0.w;
        if constexpr (K_GRID == 2) {
            float4 f1 = *reinterpret_cast<const float4*>(sh_down_partials + (static_cast<size_t>(m) * K_GRID + 1) * N + out_col);
            v0 += f1.x; v1 += f1.y; v2 += f1.z; v3 += f1.w;
        }
        wht128_warp_f32(v0, v1, v2, v3, lane);

        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(sh_down_svh + out_col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float sc = shared_scale[m];
        v0 *= __low2float(s0)  * sc;
        v1 *= __high2float(s0) * sc;
        v2 *= __low2float(s1)  * sc;
        v3 *= __high2float(s1) * sc;
        *reinterpret_cast<float4*>(&s_exp[8][col4]) = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    if (e == 0) {
        float t0, t1, t2, t3;
        if (sh_down_partials != nullptr) {
            float4 sh = *reinterpret_cast<const float4*>(&s_exp[8][col4]);
            t0 = sh.x; t1 = sh.y; t2 = sh.z; t3 = sh.w;
        } else {
            const float sc = shared_scale[m];
            float4 sh = *reinterpret_cast<const float4*>(shared_out_f32 + static_cast<size_t>(m) * N + out_col);
            t0 = sh.x * sc; t1 = sh.y * sc; t2 = sh.z * sc; t3 = sh.w * sc;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 ef = *reinterpret_cast<const float4*>(&s_exp[i][col4]);
            t0 += ef.x; t1 += ef.y; t2 += ef.z; t3 += ef.w;
        }
        *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * N + out_col) = make_float4(t0, t1, t2, t3);
    }
}

static void launch_moe_shared_gate_up_swiglu_6bit(
    const half* x,
    const MoEWeights& moe,
    half* sh_interm_rot,
    void* sh_lin_scratch,
    int M,
    cudaStream_t stream,
    bool nt = false
) {
    if (moe.shared_gate.bits != moe.shared_up.bits) {
        ScratchBumpAllocator sb(sh_lin_scratch, 32ULL << 20);
        auto* sh_gate_f32  = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
        auto* sh_up_f32    = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
        void* rest_scratch = sb.alloc(31ULL << 20);
        launch_exl3_linear(x, rest_scratch, moe.shared_gate, sh_gate_f32, nullptr, M, stream, nt ? 1 : 0);
        launch_exl3_linear(x, rest_scratch, moe.shared_up,   sh_up_f32,   nullptr, M, stream, nt ? 1 : 0);
        moe_shared_swiglu_rot_batch_kernel<<<dim3(4, M), 32, 0, stream>>>(
            sh_gate_f32, sh_up_f32, moe.shared_down.suh, sh_interm_rot);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    Exl3MultiKernelArgs args{};
    args.count = 2;
    args.K = moe.shared_gate.in_features;
    const Exl3Linear* ws[2] = { &moe.shared_gate, &moe.shared_up };
    int cum_n = 0, cum_cta = 0, cum_blk128 = 0;
    for (int i = 0; i < 2; ++i) {
        args.trellis[i]    = ws[i]->trellis;
        args.suh[i]        = ws[i]->suh;
        args.svh[i]        = ws[i]->svh;
        args.out_n[i]      = ws[i]->out_features;
        args.n_off[i]      = cum_n;
        args.cta_off[i]    = cum_cta;
        args.blk128_off[i] = cum_blk128;
        cum_n      += args.out_n[i];
        cum_cta    += (args.out_n[i] >> 6);
        cum_blk128 += (args.out_n[i] >> 7);
    }
    args.cta_off[2]    = cum_cta;
    args.blk128_off[2] = cum_blk128;
    args.total_N       = cum_n;

    constexpr int k_grid = 8; // 16 CTAs * 8 = 128 CTAs (16 kt/CTA)
    ScratchBumpAllocator sb(sh_lin_scratch, 32ULL << 20);
    auto* x_rot_all = sb.alloc_typed<half>(2ULL * M * args.K);
    auto* partials  = sb.alloc_typed<float>(static_cast<size_t>(k_grid) * M * args.total_N);

    const int in_warps = M * (args.K >> 7);
    if (in_warps * 2 <= 96) {
        wht128_in_multi_f16_kernel<<<dim3(in_warps, 2), 32, 0, stream>>>(x, args, x_rot_all, M);
    } else {
        wht128_in_multi_f16_kernel<<<dim3((in_warps + 7) / 8, 2), 256, 0, stream>>>(x, args, x_rot_all, M);
    }
    auto launch_gu = [&]<bool NT>() {
        exl3_dispatch_bits_verify(moe.shared_gate.bits, [&]<int B>() {
            if (M == 1) {
                exl3_multi_splitk_6bit_kernel<true, B, NT><<<dim3(cum_cta, k_grid), 128, 0, stream>>>(x_rot_all, args, partials, 1, k_grid);
            } else {
                exl3_multi_splitk_6bit_kernel<false, B, NT><<<dim3(cum_cta, k_grid), 128, 0, stream>>>(x_rot_all, args, partials, M, k_grid);
            }
        });
    };
    if (nt) launch_gu.template operator()<true>();
    else    launch_gu.template operator()<false>();
    // Single fused reduce + WHT-128 + svh + SwiGLU + down_suh + WHT-128! (-40 launches!)
    moe_shared_reduce_swiglu_rot_kernel<<<dim3(4, M), 32, 0, stream>>>(
        partials, moe.shared_gate.svh, moe.shared_up.svh, moe.shared_down.suh, sh_interm_rot, M, k_grid);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

static void launch_moe_shared_gate_up_swiglu_mbpw(
    const half* x,
    const MoEWeights& moe,
    half* sh_interm_rot,
    void* sh_lin_scratch,
    int M,
    cudaStream_t stream,
    bool nt = false
) {
    if (moe.shared_gate.bits == 6 && moe.shared_up.bits == 6) {
        launch_moe_shared_gate_up_swiglu_6bit(x, moe, sh_interm_rot, sh_lin_scratch, M, stream, nt);
        return;
    }
    ScratchBumpAllocator sb(sh_lin_scratch, 32ULL << 20);
    auto* sh_gate_f32 = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
    auto* sh_up_f32   = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
    void* rest_scratch = sb.alloc(31ULL << 20);
    launch_exl3_linear(x, rest_scratch, moe.shared_gate, sh_gate_f32, nullptr, M, stream, nt ? 1 : 0);
    launch_exl3_linear(x, rest_scratch, moe.shared_up,   sh_up_f32,   nullptr, M, stream, nt ? 1 : 0);
    moe_shared_swiglu_rot_batch_kernel<<<dim3(4, M), 32, 0, stream>>>(
        sh_gate_f32, sh_up_f32, moe.shared_down.suh, sh_interm_rot);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

static inline bool moe_verify_xpf_enabled() {
    if (const char* s = hf::env::get("NEFON_HIP_MOE_VERIFY_XPF")) {
        return std::atoi(s) != 0;
    }
#if defined(__HIP_PLATFORM_AMD__)
    return true;
#else
    return false;
#endif
}

template <int K_GRID>
static inline void launch_moe_gate_up_verify_4bit(
    dim3 grid,
    cudaStream_t stream,
    const MoEExpertWorkItem* items,
    const int32_t* num_items,
    const half* xrot_routed,
    const uint16_t* gate_trellis,
    const uint16_t* up_trellis,
    float* partials_routed,
    int max_slots,
    const uint16_t* sh_gate_trellis,
    const uint16_t* sh_up_trellis,
    const half* xrot_shared,
    float* partials_shared,
    int M_sh,
    bool nt,
    int bits,
    size_t gate_trellis_stride,
    size_t up_trellis_stride
) {
    const bool xpf = moe_verify_xpf_enabled();
    auto launch = [&]<bool NT>() {
        exl3_dispatch_bits_verify(bits, [&]<int B>() {
            if constexpr (B == 4) {
                if (xpf) {
                    moe_gate_up_verify_routed_4bit_kernel<K_GRID, 4, true, NT><<<grid, 128, 0, stream>>>(
                        items, num_items, xrot_routed, gate_trellis, up_trellis, partials_routed, max_slots,
                        sh_gate_trellis, sh_up_trellis, xrot_shared, partials_shared, M_sh,
                        gate_trellis_stride, up_trellis_stride);
                } else {
                    moe_gate_up_verify_routed_4bit_kernel<K_GRID, 4, false, NT><<<grid, 128, 0, stream>>>(
                        items, num_items, xrot_routed, gate_trellis, up_trellis, partials_routed, max_slots,
                        sh_gate_trellis, sh_up_trellis, xrot_shared, partials_shared, M_sh,
                        gate_trellis_stride, up_trellis_stride);
                }
            } else {
                moe_gate_up_verify_routed_4bit_kernel<K_GRID, B, false, NT><<<grid, 128, 0, stream>>>(
                    items, num_items, xrot_routed, gate_trellis, up_trellis, partials_routed, max_slots,
                    sh_gate_trellis, sh_up_trellis, xrot_shared, partials_shared, M_sh,
                    gate_trellis_stride, up_trellis_stride);
            }
        });
    };
    if (nt) launch.template operator()<true>();
    else    launch.template operator()<false>();
}

template <int K_GRID>
static inline void launch_moe_down_verify_4bit(
    dim3 grid,
    cudaStream_t stream,
    const half* interm_routed,
    const MoEExpertWorkItem* items,
    const int32_t* num_items,
    const uint16_t* down_trellis,
    float* down_partials,
    const half* sh_interm_rot,
    const uint16_t* sh_down_trellis,
    float* sh_down_partials,
    int M_sh,
    bool nt,
    int bits,
    size_t down_trellis_stride
) {
    const bool xpf = moe_verify_xpf_enabled();
    auto launch = [&]<bool NT>() {
        exl3_dispatch_bits_verify(bits, [&]<int B>() {
            if constexpr (B == 4) {
                if (xpf) {
                    moe_down_verify_routed_4bit_splitk_kernel<K_GRID, 4, true, NT><<<grid, 128, 0, stream>>>(
                        interm_routed, items, num_items, down_trellis, down_partials,
                        sh_interm_rot, sh_down_trellis, sh_down_partials, M_sh,
                        down_trellis_stride);
                } else {
                    moe_down_verify_routed_4bit_splitk_kernel<K_GRID, 4, false, NT><<<grid, 128, 0, stream>>>(
                        interm_routed, items, num_items, down_trellis, down_partials,
                        sh_interm_rot, sh_down_trellis, sh_down_partials, M_sh,
                        down_trellis_stride);
                }
            } else {
                moe_down_verify_routed_4bit_splitk_kernel<K_GRID, B, false, NT><<<grid, 128, 0, stream>>>(
                    interm_routed, items, num_items, down_trellis, down_partials,
                    sh_interm_rot, sh_down_trellis, sh_down_partials, M_sh,
                    down_trellis_stride);
            }
        });
    };
    if (nt) launch.template operator()<true>();
    else    launch.template operator()<false>();
}

static inline bool prefer_single_stream_moe_hip() {
#if defined(__HIP_PLATFORM_AMD__)
    // Single-stream MoE inside HIP graphs avoids ROCm's alternating 2-stream fork/join
    // HW queue serialization (+10 ms on every odd hipGraphInstantiate!) AND eliminates
    // 80 cross-stream MES event syncs per token across all AMD RDNA/CDNA GPUs.
    if (const char* s = std::getenv("HF_HIP_DUAL_STREAM_MOE")) {
        return std::atoi(s) == 0;
    }
    return true;
#else
    return false;
#endif
}

// ============================================================================
// CoPrune+ Safe (LuckySpec Module A, arXiv:2612.19204 §3.1/§3.2): sparse verify-slot
// pruning. Default OFF (NEFON_COPRUNE=0) so M=1, prefill and independent multi-request
// batch decode stay 100% bit-identical. No DriftGuard.
// ============================================================================
struct CopruneCfg {
    int   en        = 0;     // 0 = dense baseline Top-8
    int   kmin      = 3;     // draft slot 1 core floor
    int   ktail     = 2;     // draft slots t >= 2 core floor
    int   qsa_boost = 0;     // +1 core floor on draft slots for QSA-adjacent layers
    float wmin_eff  = 0.18f; // window-normalized utility threshold
    float lambda    = 0.75f; // survival discount
};

static inline int coprune_env_int(const char* name, int def) {
    if (const char* s = hf::env::get(name)) return std::atoi(s);
    return def;
}

static inline float coprune_env_float(const char* name, float def) {
    if (const char* s = hf::env::get(name)) return static_cast<float>(std::atof(s));
    return def;
}

// Resolve the CoPrune+ config for one verify step (M tokens of one speculative chain, layer idx).
// force_enable bypasses NEFON_COPRUNE for unit tests; head/tail protection always applies.
static CopruneCfg coprune_make_cfg(
    int M, int layer_idx, bool enable,
    int k_min, float w_min, float lambda, int protect_head, int protect_tail
) {
    CopruneCfg cfg;
    if (!enable || layer_idx < 0 || M < 2) return cfg; // disabled -> dense, bit-identical
    protect_head = std::max(0, std::min(ModelConfig::NUM_LAYERS, protect_head));
    protect_tail = std::max(0, std::min(ModelConfig::NUM_LAYERS, protect_tail));
    if (layer_idx < protect_head || layer_idx >= ModelConfig::NUM_LAYERS - protect_tail) return cfg;

    cfg.kmin      = std::max(1, std::min(8, k_min));
    cfg.ktail     = std::max(1, cfg.kmin - 1);
    cfg.lambda    = std::min(1.0f, std::max(1e-3f, lambda)); // clamped to (0, 1]
    cfg.qsa_boost = ModelConfig::is_qsa_layer(layer_idx) ? 1 : 0;

    // Corollary 1: normalize the threshold from T_ref = 4 to the actual verify window M.
    float sum_lam_T = 0.0f, lam_t = 1.0f;
    for (int t = 0; t < M; ++t) { sum_lam_T += lam_t; lam_t *= cfg.lambda; }
    const float l = cfg.lambda;
    const float sum_lam_ref = 1.0f + l + l * l + l * l * l;
    cfg.wmin_eff = std::min(4.0f, std::max(0.0f, w_min)) * (sum_lam_T / sum_lam_ref);
    cfg.en = 1;
    return cfg;
}

// Production path: reads the NEFON_COPRUNE* env once per verify step (a single getenv while OFF).
static CopruneCfg coprune_resolve_env(int M, int layer_idx) {
    if (layer_idx < 0 || M < 2) return CopruneCfg{};
    if (coprune_env_int("NEFON_COPRUNE", 0) == 0) return CopruneCfg{}; // default OFF
    return coprune_make_cfg(
        M, layer_idx, true,
        coprune_env_int("NEFON_COPRUNE_KMIN", 3),
        coprune_env_float("NEFON_COPRUNE_WMIN", 0.18f),
        coprune_env_float("NEFON_COPRUNE_LAMBDA", 0.75f),
        coprune_env_int("NEFON_COPRUNE_PROTECT_HEAD", 2),
        coprune_env_int("NEFON_COPRUNE_PROTECT_TAIL", 2));
}

static inline bool hip_fuse_epilogue_enabled(int fuse_override = -1) {
    if (fuse_override >= 0) return fuse_override != 0;
#if defined(__HIP_PLATFORM_AMD__)
    static const bool enabled = []() {
        if (const char* s = hf::env::get("NEFON_HIP_FUSE_EPILOGUE")) {
            return std::atoi(s) != 0;
        }
        return true;
    }();
    return enabled;
#else
    return false;
#endif
}

static inline bool moe_m1_mixed_bpw_fast_enabled() {
    static const bool enabled = []() {
        const char* s = hf::env::get("NEFON_M1_MIXED_BPW_FAST");
        if (s == nullptr || *s == '\0') return true;
        return std::atoi(s) != 0;
    }();
    return enabled;
}

// ============================================================================
// S2-MoE Safe Verify Expert Redirect (opt-in, speculative verify 2 <= M <= 8):
//   Weak singleton tail slots (rank >= 2, batch freq == 1, w < thresh * top0) are
//   redirected to an already batch-shared expert (freq >= 2) maximizing the token's
//   router logit. Top-1/Top-2 slots and known super-experts are never redirected.
//   M = 1 decode and M > 8 prefill paths stay 100% untouched.
// ============================================================================
struct S2MoeRedirectCfg {
    int   en                = 0;      // 0 = disabled (bit-identical baseline)
    float thresh            = 0.08f;  // relative to token top-0 weight, clamped [0, 0.25]
    const uint8_t* super_expert_mask = nullptr; // optional [256], 1 = protected layer mask
};

static inline int s2_env_redirect() {
    static const int v = []() {
        const char* s = hf::env::get("NEFON_S2_MOE_REDIRECT");
        return (s != nullptr && std::atoi(s) != 0) ? 1 : 0; // cached, default OFF
    }();
    return v;
}

static inline float s2_env_thresh() {
    static const float v = []() {
        const char* s = hf::env::get("NEFON_S2_MOE_THRESH");
        const float raw = (s != nullptr) ? static_cast<float>(std::atof(s)) : 0.08f;
        return std::max(0.0f, std::min(0.25f, raw));
    }();
    return v;
}

// s2_override: -1 = cached env, 0 = off, 1 = on.
// thresh_override < 0 uses cached NEFON_S2_MOE_THRESH; explicit values clamp to [0, 0.25].
static S2MoeRedirectCfg s2_make_cfg(
    int M, int s2_override, float thresh_override, const uint8_t* super_expert_mask
) {
    S2MoeRedirectCfg cfg;
    if (M < 2 || M > 8) return cfg; // leave M=1 and M>8 100% untouched
    bool enable = false;
    if (s2_override == 0) enable = false;
    else if (s2_override > 0) enable = true;
    else enable = (s2_env_redirect() != 0);
    if (!enable) return cfg;
    const float raw = (thresh_override >= 0.0f) ? thresh_override : s2_env_thresh();
    const float safe = (raw == raw) ? raw : 0.08f;
    cfg.en = 1;
    cfg.thresh = std::max(0.0f, std::min(0.25f, safe));
    cfg.super_expert_mask = super_expert_mask;
    return cfg;
}

// ============================================================================
// 4. PEFT Shared-Expert LoRA Kernels (CUDA + HIP Wave32 clean, <= 8 KiB Smem)
//    - Portable GPU kernels for decode/verify/captured graphs (M <= MAX_VERIFY_TOK)
//      and whenever cublas == nullptr; optional cublasGemmEx for large prefill.
// ============================================================================
static inline void check_shared_lora_cublas(cublasStatus_t st, const char* where) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(where) + " failed (status=" +
                                 std::to_string(static_cast<int>(st)) + ")");
    }
}

__global__ __launch_bounds__(256)
void shared_lora_a_small_kernel(
    const half* __restrict__ x,      // [M, K] (K divisible by 2)
    const half* __restrict__ A,      // [R_total, K]
    half* __restrict__ h_out,        // [M, R_total]
    int M, int K, int R_total
) {
    const int r = blockIdx.x;
    const int m = blockIdx.y;
    if (r >= R_total || m >= M) return;
    const int tid = threadIdx.x;
    const half2* x2 = reinterpret_cast<const half2*>(x + static_cast<size_t>(m) * K);
    const half2* a2 = reinterpret_cast<const half2*>(A + static_cast<size_t>(r) * K);
    const int K2 = K >> 1;
    float acc = 0.0f;
    for (int i = tid; i < K2; i += 256) {
        const float2 xf = __half22float2(x2[i]);
        const float2 af = __half22float2(a2[i]);
        acc += xf.x * af.x + xf.y * af.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        h_out[static_cast<size_t>(m) * R_total + r] = __float2half(tot);
    }
}

__global__ __launch_bounds__(256)
void shared_lora_a_batch_kernel(
    const half* __restrict__ x,      // [M, K] (K divisible by 2, M <= 8)
    const half* __restrict__ A,      // [R_total, K]
    half* __restrict__ h_out,        // [M, R_total]
    int M, int K, int R_total
) {
    const int r = blockIdx.x;
    if (r >= R_total) return;
    const int tid = threadIdx.x;
    const int M_eff = (M < 8) ? M : 8;
    const half2* a2 = reinterpret_cast<const half2*>(A + static_cast<size_t>(r) * K);
    const int K2 = K >> 1;
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
    for (int i = tid; i < K2; i += 256) {
        const float2 af = __half22float2(a2[i]);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M_eff) {
                const float2 xf = __half22float2(
                    reinterpret_cast<const half2*>(x + static_cast<size_t>(m) * K)[i]);
                acc[m] += af.x * xf.x + af.y * xf.y;
            }
        }
    }
    __shared__ float s_w[8][8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M_eff) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            }
            if ((tid & 31) == 0) s_w[tid >> 5][m] = v;
        }
    }
    __syncthreads();
    if (tid < M_eff) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w][tid];
        h_out[static_cast<size_t>(tid) * R_total + r] = __float2half(tot);
    }
}

__global__ __launch_bounds__(256)
void shared_lora_gu_b_add_small_kernel(
    const half* __restrict__ h_gu,   // [M, 2 * R]
    const half* __restrict__ gate_B, // [512, R] (pre-scaled)
    const half* __restrict__ up_B,   // [512, R] (pre-scaled)
    float* __restrict__ gate_f32,    // [M, 512]
    float* __restrict__ up_f32,      // [M, 512]
    int M, int R
) {
    constexpr int I_DIM = ModelConfig::SHARED_INTERMEDIATE; // 512
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int g_idx = blockIdx.x * 256 + tid; // 0..1023 (0..511=gate, 512..1023=up)
    const int R2 = 2 * R;

    __shared__ float s_h[256]; // supports R <= 128 (2 * 128 = 256)
    const half* hm = h_gu + static_cast<size_t>(m) * R2;
    for (int i = tid; i < R2; i += 256) s_h[i] = __half2float(hm[i]);
    __syncthreads();

    if (g_idx < I_DIM) {
        const half* row = gate_B + static_cast<size_t>(g_idx) * R;
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += s_h[r] * __half2float(row[r]);
        gate_f32[static_cast<size_t>(m) * I_DIM + g_idx] += acc;
    } else if (g_idx < 2 * I_DIM) {
        const int col = g_idx - I_DIM;
        const half* row = up_B + static_cast<size_t>(col) * R;
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += s_h[R + r] * __half2float(row[r]);
        up_f32[static_cast<size_t>(m) * I_DIM + col] += acc;
    }
}

__global__ __launch_bounds__(256)
void shared_lora_gu_b_add_batch_kernel(
    const half* __restrict__ h_gu,   // [M, 2 * R] (M <= 8)
    const half* __restrict__ gate_B, // [512, R] (pre-scaled)
    const half* __restrict__ up_B,   // [512, R] (pre-scaled)
    float* __restrict__ gate_f32,    // [M, 512]
    float* __restrict__ up_f32,      // [M, 512]
    int M, int R
) {
    constexpr int I_DIM = ModelConfig::SHARED_INTERMEDIATE; // 512
    const int tid = threadIdx.x;
    const int g_idx = blockIdx.x * 256 + tid; // 0..1023
    const int R2 = 2 * R;
    const int M_eff = (M < 8) ? M : 8;

    __shared__ float s_h[8 * 256]; // 8 KiB, supports R <= 128
    const int total_h = M_eff * R2;
    for (int i = tid; i < total_h; i += 256) s_h[i] = __half2float(h_gu[i]);
    __syncthreads();

    if (g_idx >= 2 * I_DIM) return;
    const bool is_gate = (g_idx < I_DIM);
    const int col = is_gate ? g_idx : (g_idx - I_DIM);
    const half* row = (is_gate ? gate_B : up_B) + static_cast<size_t>(col) * R;
    const int h_off = is_gate ? 0 : R;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    const bool vec8 = ((R & 7) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    if (vec8) {
        const int chunks = R >> 3;
        const uint4* row4 = reinterpret_cast<const uint4*>(row);
        for (int c = 0; c < chunks; ++c) {
            const uint4 w = row4[c];
            const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
            const int r0 = c * 8;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M_eff) {
                    const float* hm = &s_h[m * R2 + h_off + r0];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&ws[j]));
                        acc[m] += hm[j * 2] * wf.x + hm[j * 2 + 1] * wf.y;
                    }
                }
            }
        }
    } else {
        for (int r = 0; r < R; ++r) {
            const float wv = __half2float(row[r]);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M_eff) acc[m] += s_h[m * R2 + h_off + r] * wv;
            }
        }
    }

    float* dst_base = is_gate ? gate_f32 : up_f32;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M_eff) dst_base[static_cast<size_t>(m) * I_DIM + col] += acc[m];
    }
}

__global__ __launch_bounds__(256)
void shared_lora_down_b_add_small_kernel(
    const half* __restrict__ h_down, // [M, R]
    const half* __restrict__ down_B, // [2048, R] (pre-scaled)
    float* __restrict__ out_f32,     // [M, 2048]
    int M, int R
) {
    constexpr int H_DIM = ModelConfig::HIDDEN_SIZE; // 2048
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int col = blockIdx.x * 256 + tid;
    __shared__ float s_h[128]; // 512 B, supports R <= 128
    const half* hm = h_down + static_cast<size_t>(m) * R;
    if (tid < R) s_h[tid] = __half2float(hm[tid]);
    __syncthreads();
    if (col < H_DIM) {
        const half* row = down_B + static_cast<size_t>(col) * R;
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += s_h[r] * __half2float(row[r]);
        out_f32[static_cast<size_t>(m) * H_DIM + col] += acc;
    }
}

__global__ __launch_bounds__(256)
void shared_lora_down_b_add_batch_kernel(
    const half* __restrict__ h_down, // [M, R] (M <= 8)
    const half* __restrict__ down_B, // [2048, R] (pre-scaled)
    float* __restrict__ out_f32,     // [M, 2048]
    int M, int R
) {
    constexpr int H_DIM = ModelConfig::HIDDEN_SIZE; // 2048
    const int tid = threadIdx.x;
    const int col = blockIdx.x * 256 + tid;
    const int M_eff = (M < 8) ? M : 8;
    __shared__ float s_h[8 * 128]; // 4 KiB, supports R <= 128
    const int total_h = M_eff * R;
    for (int i = tid; i < total_h; i += 256) s_h[i] = __half2float(h_down[i]);
    __syncthreads();
    if (col >= H_DIM) return;
    const half* row = down_B + static_cast<size_t>(col) * R;
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    const bool vec8 = ((R & 7) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    if (vec8) {
        const int chunks = R >> 3;
        const uint4* row4 = reinterpret_cast<const uint4*>(row);
        for (int c = 0; c < chunks; ++c) {
            const uint4 w = row4[c];
            const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
            const int r0 = c * 8;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M_eff) {
                    const float* hm = &s_h[m * R + r0];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&ws[j]));
                        acc[m] += hm[j * 2] * wf.x + hm[j * 2 + 1] * wf.y;
                    }
                }
            }
        }
    } else {
        for (int r = 0; r < R; ++r) {
            const float wv = __half2float(row[r]);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M_eff) acc[m] += s_h[m * R + r] * wv;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M_eff) out_f32[static_cast<size_t>(m) * H_DIM + col] += acc[m];
    }
}

// Fused SwiGLU producing BOTH raw h_act (FP16 for down_proj LoRA-A) AND WHT-128 rotated
// (h_act * shared_down.suh) (FP16 for EXL3 shared_down). Grid: dim3(4, M), Block: 32.
__global__ __launch_bounds__(32)
void moe_shared_swiglu_dual_rot_kernel(
    const float* __restrict__ sh_gate_f32, // [M, 512]
    const float* __restrict__ sh_up_f32,   // [M, 512]
    const half* __restrict__ sh_down_suh,  // [512]
    half* __restrict__ sh_h_act_f16,       // [M, 512] raw FP16
    half* __restrict__ sh_interm_rot       // [M, 512] WHT128-rotated FP16
) {
    constexpr int I_DIM = ModelConfig::SHARED_INTERMEDIATE; // 512
    const int nb   = blockIdx.x; // 0..3
    const int m    = blockIdx.y; // 0..M-1
    const int lane = threadIdx.x; // 0..31
    const int col  = (nb << 7) + (lane << 2);
    const size_t off = static_cast<size_t>(m) * I_DIM + col;

    const float4 gf = *reinterpret_cast<const float4*>(sh_gate_f32 + off);
    const float4 uf = *reinterpret_cast<const float4*>(sh_up_f32 + off);
    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };

    const float a0 = silu(gf.x) * uf.x;
    const float a1 = silu(gf.y) * uf.y;
    const float a2 = silu(gf.z) * uf.z;
    const float a3 = silu(gf.w) * uf.w;

    {
        uint2 av;
        const half2 ah0 = __floats2half2_rn(a0, a1);
        const half2 ah1 = __floats2half2_rn(a2, a3);
        av.x = *reinterpret_cast<const uint32_t*>(&ah0);
        av.y = *reinterpret_cast<const uint32_t*>(&ah1);
        *reinterpret_cast<uint2*>(sh_h_act_f16 + off) = av;
    }

    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(sh_down_suh + col));
    const half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x);
    const half2 ds1 = *reinterpret_cast<const half2*>(&dsu.y);
    float v0 = a0 * __low2float(ds0);
    float v1 = a1 * __high2float(ds0);
    float v2 = a2 * __low2float(ds1);
    float v3 = a3 * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    const half2 h0 = __floats2half2_rn(v0, v1);
    const half2 h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(sh_interm_rot + off) = ov;
}

void launch_shared_lora_gate_up_add(
    const half* x_f16,
    const SharedExpLoraWeights& lora,
    float* gate_f32,
    float* up_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas,
    cudaStream_t stream
) {
    if (!lora.active() || M <= 0) return;
    const int R = lora.rank;
    if (R <= 0 || R > 128) {
        throw std::runtime_error("SharedExpLora: unsupported rank " + std::to_string(R) + " (expected 1..128)");
    }
    const int R2 = 2 * R;
    auto* h_f16 = reinterpret_cast<half*>(scratch_buf);
    if (M <= DualSlotRecurrentState::MAX_VERIFY_TOK || cublas == nullptr) {
        if (M <= 8) {
            shared_lora_a_batch_kernel<<<dim3(R2), 256, 0, stream>>>(
                x_f16, lora.gu_A, h_f16, M, ModelConfig::HIDDEN_SIZE, R2);
            shared_lora_gu_b_add_batch_kernel<<<dim3(4), 256, 0, stream>>>(
                h_f16, lora.gate_B, lora.up_B, gate_f32, up_f32, M, R);
        } else {
            shared_lora_a_small_kernel<<<dim3(R2, M), 256, 0, stream>>>(
                x_f16, lora.gu_A, h_f16, M, ModelConfig::HIDDEN_SIZE, R2);
            shared_lora_gu_b_add_small_kernel<<<dim3(4, M), 256, 0, stream>>>(
                h_f16, lora.gate_B, lora.up_B, gate_f32, up_f32, M, R);
        }
    } else {
        check_shared_lora_cublas(cublasSetStream(cublas, stream), "shared_lora_gu cublasSetStream");
        const float one = 1.0f, zero = 0.0f;
        check_shared_lora_cublas(
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         R2, M, ModelConfig::HIDDEN_SIZE,
                         &one, lora.gu_A, CUDA_R_16F, ModelConfig::HIDDEN_SIZE,
                         x_f16, CUDA_R_16F, ModelConfig::HIDDEN_SIZE,
                         &zero, h_f16, CUDA_R_16F, R2,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "shared_lora_gu A GemmEx");
        check_shared_lora_cublas(
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         ModelConfig::SHARED_INTERMEDIATE, M, R,
                         &one, lora.gate_B, CUDA_R_16F, R,
                         h_f16, CUDA_R_16F, R2,
                         &one, gate_f32, CUDA_R_32F, ModelConfig::SHARED_INTERMEDIATE,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "shared_lora_gu gate_B GemmEx");
        check_shared_lora_cublas(
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         ModelConfig::SHARED_INTERMEDIATE, M, R,
                         &one, lora.up_B, CUDA_R_16F, R,
                         h_f16 + R, CUDA_R_16F, R2,
                         &one, up_f32, CUDA_R_32F, ModelConfig::SHARED_INTERMEDIATE,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "shared_lora_gu up_B GemmEx");
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_shared_lora_down_add(
    const half* h_act_f16,
    const SharedExpLoraWeights& lora,
    float* out_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas,
    cudaStream_t stream
) {
    if (!lora.active() || M <= 0) return;
    const int R = lora.rank;
    if (R <= 0 || R > 128) {
        throw std::runtime_error("SharedExpLora: unsupported rank " + std::to_string(R) + " (expected 1..128)");
    }
    auto* h_f16 = reinterpret_cast<half*>(scratch_buf);
    if (M <= DualSlotRecurrentState::MAX_VERIFY_TOK || cublas == nullptr) {
        if (M <= 8) {
            shared_lora_a_batch_kernel<<<dim3(R), 256, 0, stream>>>(
                h_act_f16, lora.down_A, h_f16, M, ModelConfig::SHARED_INTERMEDIATE, R);
            shared_lora_down_b_add_batch_kernel<<<dim3(8), 256, 0, stream>>>(
                h_f16, lora.down_B, out_f32, M, R);
        } else {
            shared_lora_a_small_kernel<<<dim3(R, M), 256, 0, stream>>>(
                h_act_f16, lora.down_A, h_f16, M, ModelConfig::SHARED_INTERMEDIATE, R);
            shared_lora_down_b_add_small_kernel<<<dim3(8, M), 256, 0, stream>>>(
                h_f16, lora.down_B, out_f32, M, R);
        }
    } else {
        check_shared_lora_cublas(cublasSetStream(cublas, stream), "shared_lora_down cublasSetStream");
        const float one = 1.0f, zero = 0.0f;
        check_shared_lora_cublas(
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         R, M, ModelConfig::SHARED_INTERMEDIATE,
                         &one, lora.down_A, CUDA_R_16F, ModelConfig::SHARED_INTERMEDIATE,
                         h_act_f16, CUDA_R_16F, ModelConfig::SHARED_INTERMEDIATE,
                         &zero, h_f16, CUDA_R_16F, R,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "shared_lora_down A GemmEx");
        check_shared_lora_cublas(
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         ModelConfig::HIDDEN_SIZE, M, R,
                         &one, lora.down_B, CUDA_R_16F, R,
                         h_f16, CUDA_R_16F, R,
                         &one, out_f32, CUDA_R_32F, ModelConfig::HIDDEN_SIZE,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "shared_lora_down B GemmEx");
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Compute complete Shared Expert with LoRA for decode/verify M <= EXL3_MAX_DECODE_M:
//   gate_total = shared_gate(x) + d_gate(x)
//   up_total   = shared_up(x)   + d_up(x)
//   h_act      = SiLU(gate_total) * up_total
//   shared_out = shared_down(h_act) + d_down(h_act)   (pre-sigmoid shared_expert_gate scaling)
static void launch_moe_shared_expert_with_lora(
    const half* x,
    const MoEWeights& moe,
    float* shared_out_f32,
    void* sh_scratch,
    int M,
    cudaStream_t stream,
    cublasHandle_t cublas,
    bool nt = false
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;         // 2048
    constexpr int I = ModelConfig::SHARED_INTERMEDIATE; // 512

    ScratchBumpAllocator sb(sh_scratch, 4ULL << 20);
    auto* sh_gate_f32   = sb.alloc_typed<float>(static_cast<size_t>(M) * I);
    auto* sh_up_f32     = sb.alloc_typed<float>(static_cast<size_t>(M) * I);
    auto* sh_h_act_f16  = sb.alloc_typed<half>(static_cast<size_t>(M) * I);
    auto* sh_interm_rot = sb.alloc_typed<half>(static_cast<size_t>(M) * I);
    auto* x_rot_all     = sb.alloc_typed<half>(2ULL * static_cast<size_t>(M) * K);
    auto* gu_partials   = sb.alloc_typed<float>(8ULL * static_cast<size_t>(M) * (2 * I));
    auto* down_partials = sb.alloc_typed<float>(16ULL * static_cast<size_t>(M) * K);
    auto* lora_h_f16    = sb.alloc_typed<half>(static_cast<size_t>(M) * static_cast<size_t>(2 * moe.shared_lora.rank));

    // 1. Base shared_gate(x) and shared_up(x) -> FP32 [M, 512]
    if (moe.shared_gate.bits == moe.shared_up.bits) {
        Exl3MultiKernelArgs args{};
        args.count = 2;
        args.K = K;
        const Exl3Linear* ws[2] = { &moe.shared_gate, &moe.shared_up };
        float* ys[2] = { sh_gate_f32, sh_up_f32 };
        int cum_n = 0, cum_cta = 0, cum_blk128 = 0;
        for (int i = 0; i < 2; ++i) {
            args.trellis[i]    = ws[i]->trellis;
            args.suh[i]        = ws[i]->suh;
            args.svh[i]        = ws[i]->svh;
            args.y_f32[i]      = ys[i];
            args.y_f16[i]      = nullptr;
            args.out_n[i]      = ws[i]->out_features;
            args.n_off[i]      = cum_n;
            args.cta_off[i]    = cum_cta;
            args.blk128_off[i] = cum_blk128;
            cum_n      += args.out_n[i];
            cum_cta    += (args.out_n[i] >> 6);
            cum_blk128 += (args.out_n[i] >> 7);
        }
        args.cta_off[2]    = cum_cta;
        args.blk128_off[2] = cum_blk128;
        args.total_N       = cum_n;

        constexpr int k_grid = 8;
        const int in_warps = M * (K >> 7);
        if (in_warps * 2 <= 96) {
            wht128_in_multi_f16_kernel<<<dim3(in_warps, 2), 32, 0, stream>>>(x, args, x_rot_all, M);
        } else {
            wht128_in_multi_f16_kernel<<<dim3((in_warps + 7) / 8, 2), 256, 0, stream>>>(x, args, x_rot_all, M);
        }
        auto launch_lora_gu = [&]<bool NT>() {
            exl3_dispatch_bits_verify(moe.shared_gate.bits, [&]<int B>() {
                if (M == 1) {
                    exl3_multi_splitk_6bit_kernel<true, B, NT><<<dim3(cum_cta, k_grid), 128, 0, stream>>>(
                        x_rot_all, args, gu_partials, 1, k_grid);
                } else {
                    exl3_multi_splitk_6bit_kernel<false, B, NT><<<dim3(cum_cta, k_grid), 128, 0, stream>>>(
                        x_rot_all, args, gu_partials, M, k_grid);
                }
            });
        };
        if (nt) launch_lora_gu.template operator()<true>();
        else    launch_lora_gu.template operator()<false>();
        const int tot_red = M * cum_blk128;
        const int thr_red = (tot_red <= 128) ? 32 : 256;
        const int w_cta   = thr_red >> 5;
        const int red_blks = (tot_red + w_cta - 1) / w_cta;
        wht128_reduce_multi_svh_kernel<<<red_blks, thr_red, 0, stream>>>(gu_partials, args, M, k_grid);
    } else {
        launch_wht128_in_f16(x, moe.shared_gate.suh, x_rot_all, M, K, stream);
        launch_exl3_linear_decode_with_partials(x_rot_all, moe.shared_gate, gu_partials, sh_gate_f32, nullptr, M, stream, nt);
        launch_wht128_in_f16(x, moe.shared_up.suh, x_rot_all, M, K, stream);
        launch_exl3_linear_decode_with_partials(x_rot_all, moe.shared_up, gu_partials, sh_up_f32, nullptr, M, stream, nt);
    }

    // 2. Add Shared-Expert Gate+Up LoRA deltas
    launch_shared_lora_gate_up_add(x, moe.shared_lora, sh_gate_f32, sh_up_f32, lora_h_f16, M, cublas, stream);

    // 3. Fused SwiGLU -> raw h_act (FP16) AND WHT128-rotated sh_interm_rot (FP16)
    moe_shared_swiglu_dual_rot_kernel<<<dim3(4, M), 32, 0, stream>>>(
        sh_gate_f32, sh_up_f32, moe.shared_down.suh, sh_h_act_f16, sh_interm_rot);

    // 4. Base shared_down(sh_interm_rot) -> shared_out_f32 [M, 2048]
    launch_exl3_linear_decode_with_partials(
        sh_interm_rot, moe.shared_down, down_partials, shared_out_f32, nullptr, M, stream, nt);

    // 5. Add Shared-Expert Down LoRA delta
    launch_shared_lora_down_add(sh_h_act_f16, moe.shared_lora, shared_out_f32, lora_h_f16, M, cublas, stream);

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_moe_decode_verify(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join,
    int coprune_layer_idx,
    int nt_override,
    int fuse_override,
    int s2_override,
    const uint8_t* super_expert_mask,
    cublasHandle_t cublas
) {
    const bool nt = nefon_nontemporal_weight_loads(M, nt_override);
    const bool has_shared_lora = moe.shared_lora.active();
    const bool routed_gu4 = (moe.gate_bits == 4 && moe.up_bits == 4);
    const bool m1_routed4 = routed_gu4 && (moe.down_bits == 4);
    const bool shared6    = (moe.shared_gate.bits == 6 && moe.shared_up.bits == 6 && moe.shared_down.bits == 6);
    if (M == 1 && m1_routed4 && shared6 && stream_aux != nullptr && ev_fork != nullptr && ev_join != nullptr && !prefer_single_stream_moe_hip()) {
        // DUAL-STREAM M=1 MoE: 6-bpw Shared Expert overlaps 100% on stream_aux while stream_compute runs PURE 4-bpw Routed!
        ScratchBumpAllocator sb(scratch, 64ULL << 20);
        auto* router_partials = sb.alloc_typed<float>(2 * 257);
        auto* topk_ids        = sb.alloc_typed<int32_t>(8);
        auto* topk_weights    = sb.alloc_typed<float>(8);
        auto* shared_scale    = sb.alloc_typed<float>(1);
        auto* xrot_routed     = sb.alloc_typed<half>(16ULL * ModelConfig::HIDDEN_SIZE);
        auto* partials_routed = sb.alloc_typed<float>(16ULL * 4ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* interm_routed   = sb.alloc_typed<half>(8ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* down_partials   = sb.alloc_typed<float>(8ULL * 2ULL * ModelConfig::HIDDEN_SIZE);

        // Non-overlapping slice for fast fused Split-K shared expert on stream_aux!
        auto* sh_interm_rot   = sb.alloc_typed<half>(ModelConfig::SHARED_INTERMEDIATE);
        auto* shared_out_f32  = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
        void* sh_lin_scratch  = sb.alloc(has_shared_lora ? (4ULL << 20) : (32ULL << 20));

        // Fork fast fused 6-bpw Shared Expert onto stream_aux at t=0 (completely independent of router!)
        HF_CUDA_CHECK(cudaEventRecord(ev_fork, stream));
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
        if (has_shared_lora) {
            launch_moe_shared_expert_with_lora(x, moe, shared_out_f32, sh_lin_scratch, 1, stream_aux, cublas, nt);
        } else {
            launch_moe_shared_gate_up_swiglu_6bit(x, moe, sh_interm_rot, sh_lin_scratch, 1, stream_aux, nt);
            launch_exl3_linear_prerotated(
                sh_interm_rot, sh_lin_scratch, moe.shared_down, shared_out_f32, nullptr, 1, stream_aux,
                nt ? 1 : 0);
        }
        HF_CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));

        // Meanwhile on stream_compute: Router -> Fused Zero-Spill Top-8 + Rotate -> 100% Pure 4-bpw Routed MoE!
        moe_router_gemv_m1_splitk_kernel<<<dim3(2, 257), 128, 0, stream>>>(
            x, moe.router_gate, moe.shared_expert_gate, router_partials);
        moe_top8_and_rotate_routed_m1_kernel<<<dim3(4, 16), 128, 0, stream>>>(
            router_partials, x, moe.gate_suh, moe.up_suh,
            topk_ids, topk_weights, shared_scale, xrot_routed);
        if (nt) moe_gate_up_m1_routed_4bit_kernel<true><<<dim3(8, 4, 16), 128, 0, stream>>>(
            topk_ids, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed);
        else    moe_gate_up_m1_routed_4bit_kernel<false><<<dim3(8, 4, 16), 128, 0, stream>>>(
            topk_ids, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed);
        moe_reduce_swiglu_routed_m1_kernel<<<dim3(4, 8), 32, 0, stream>>>(
            topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed);
        if (nt) moe_down_m1_routed_4bit_kernel<true><<<dim3(32, 2, 8), 128, 0, stream>>>(
            interm_routed, topk_ids, moe.down_trellis, down_partials);
        else    moe_down_m1_routed_4bit_kernel<false><<<dim3(32, 2, 8), 128, 0, stream>>>(
            interm_routed, topk_ids, moe.down_trellis, down_partials);

        // Join shared expert & sum all 8 routed + shared into out_f32 (zero atomicAdd!)
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        moe_down_m1_routed_plus_shared_sum_kernel<<<ModelConfig::HIDDEN_SIZE / 128, 256, 0, stream>>>(
            down_partials, shared_out_f32, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    if (M == 1 && m1_routed4 && shared6) {
        if (has_shared_lora) {
            // Single-stream M=1 with Shared-Expert LoRA: run isolated shared-expert+LoRA alongside
            // pure 4-bpw routed kernels so the shared expert is NEVER double-counted!
            (void)fuse_override;
            ScratchBumpAllocator sb(scratch, 32ULL << 20);
            auto* router_partials = sb.alloc_typed<float>(2 * 257);
            auto* topk_ids        = sb.alloc_typed<int32_t>(8);
            auto* topk_weights    = sb.alloc_typed<float>(8);
            auto* shared_scale    = sb.alloc_typed<float>(1);
            auto* xrot_routed     = sb.alloc_typed<half>(16ULL * ModelConfig::HIDDEN_SIZE);
            auto* partials_routed = sb.alloc_typed<float>(16ULL * 4ULL * ModelConfig::MOE_INTERMEDIATE);
            auto* interm_routed   = sb.alloc_typed<half>(8ULL * ModelConfig::MOE_INTERMEDIATE);
            auto* down_partials   = sb.alloc_typed<float>(8ULL * 2ULL * ModelConfig::HIDDEN_SIZE);
            auto* shared_out_f32  = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
            void* sh_lin_scratch  = sb.alloc(4ULL << 20);

            launch_moe_shared_expert_with_lora(x, moe, shared_out_f32, sh_lin_scratch, 1, stream, cublas, nt);

            moe_router_gemv_m1_splitk_kernel<<<dim3(2, 257), 128, 0, stream>>>(
                x, moe.router_gate, moe.shared_expert_gate, router_partials);
            moe_top8_and_rotate_routed_m1_kernel<<<dim3(4, 16), 128, 0, stream>>>(
                router_partials, x, moe.gate_suh, moe.up_suh,
                topk_ids, topk_weights, shared_scale, xrot_routed);
            if (nt) moe_gate_up_m1_routed_4bit_kernel<true><<<dim3(8, 4, 16), 128, 0, stream>>>(
                topk_ids, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed);
            else    moe_gate_up_m1_routed_4bit_kernel<false><<<dim3(8, 4, 16), 128, 0, stream>>>(
                topk_ids, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed);
            moe_reduce_swiglu_routed_m1_kernel<<<dim3(4, 8), 32, 0, stream>>>(
                topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed);
            if (nt) moe_down_m1_routed_4bit_kernel<true><<<dim3(32, 2, 8), 128, 0, stream>>>(
                interm_routed, topk_ids, moe.down_trellis, down_partials);
            else    moe_down_m1_routed_4bit_kernel<false><<<dim3(32, 2, 8), 128, 0, stream>>>(
                interm_routed, topk_ids, moe.down_trellis, down_partials);

            moe_down_m1_routed_plus_shared_sum_kernel<<<ModelConfig::HIDDEN_SIZE / 128, 256, 0, stream>>>(
                down_partials, shared_out_f32, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }

        // Single-stream M=1 fallback (optionally fused via NEFON_HIP_FUSE_EPILOGUE) — 100% untouched baseline!
        ScratchBumpAllocator sb(scratch, 32ULL << 20);
        auto* topk_ids        = sb.alloc_typed<int32_t>(8);
        auto* topk_weights    = sb.alloc_typed<float>(8);
        auto* shared_scale    = sb.alloc_typed<float>(1);
        auto* partials_all    = sb.alloc_typed<float>(18ULL * 4ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* interm_all      = sb.alloc_typed<half>(9ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* down_partials   = sb.alloc_typed<float>(9ULL * 2ULL * ModelConfig::HIDDEN_SIZE);

#if defined(__HIP_PLATFORM_AMD__)
        if (hip_fuse_epilogue_enabled(fuse_override)) {
            auto* router_logits = sb.alloc_typed<float>(257);
            moe_router_top8_m1_hip_fused_kernel<<<257, 256, 0, stream>>>(
                x, moe.router_gate, moe.shared_expert_gate, router_logits,
                topk_ids, topk_weights, shared_scale);
            if (nt) moe_gate_up_m1_hip_fused_rot_kernel<true><<<dim3(8, 4, 18), 128, 0, stream>>>(
                topk_ids, x, moe.gate_suh, moe.up_suh, moe.shared_gate.suh, moe.shared_up.suh,
                moe.gate_trellis, moe.up_trellis, moe.shared_gate.trellis, moe.shared_up.trellis,
                partials_all);
            else    moe_gate_up_m1_hip_fused_rot_kernel<false><<<dim3(8, 4, 18), 128, 0, stream>>>(
                topk_ids, x, moe.gate_suh, moe.up_suh, moe.shared_gate.suh, moe.shared_up.suh,
                moe.gate_trellis, moe.up_trellis, moe.shared_gate.trellis, moe.shared_up.trellis,
                partials_all);
        } else
#else
        (void)fuse_override;
#endif
        {
            auto* router_partials = sb.alloc_typed<float>(2 * 257);
            auto* xrot_all        = sb.alloc_typed<half>(18ULL * ModelConfig::HIDDEN_SIZE);
            moe_router_gemv_m1_splitk_kernel<<<dim3(2, 257), 128, 0, stream>>>(
                x, moe.router_gate, moe.shared_expert_gate, router_partials);
            moe_top8_and_rotate_all_m1_kernel<<<dim3(4, 18), 128, 0, stream>>>(
                router_partials, x, moe.gate_suh, moe.up_suh, moe.shared_gate.suh, moe.shared_up.suh,
                topk_ids, topk_weights, shared_scale, xrot_all);
            if (nt) moe_gate_up_m1_shared_first_kernel<true><<<dim3(8, 4, 18), 128, 0, stream>>>(
                topk_ids, xrot_all,
                moe.gate_trellis, moe.up_trellis, moe.shared_gate.trellis, moe.shared_up.trellis,
                partials_all);
            else    moe_gate_up_m1_shared_first_kernel<false><<<dim3(8, 4, 18), 128, 0, stream>>>(
                topk_ids, xrot_all,
                moe.gate_trellis, moe.up_trellis, moe.shared_gate.trellis, moe.shared_up.trellis,
                partials_all);
        }
        moe_reduce_swiglu_m1_36cta_kernel<<<dim3(4, 9), 32, 0, stream>>>(
            topk_ids, partials_all,
            moe.gate_svh, moe.up_svh, moe.down_suh,
            moe.shared_gate.svh, moe.shared_up.svh, moe.shared_down.suh,
            interm_all);
        if (nt) moe_down_m1_zero_smem_splitk_kernel<true><<<dim3(32, 2, 9), 128, 0, stream>>>(
            interm_all, topk_ids, moe.down_trellis, moe.shared_down.trellis, down_partials);
        else    moe_down_m1_zero_smem_splitk_kernel<false><<<dim3(32, 2, 9), 128, 0, stream>>>(
            interm_all, topk_ids, moe.down_trellis, moe.shared_down.trellis, down_partials);
        moe_down_m1_reduce_wht_sum_kernel<<<ModelConfig::HIDDEN_SIZE / 128, 288, 0, stream>>>(
            down_partials, topk_ids, topk_weights, shared_scale,
            moe.down_svh, moe.shared_down.svh, out_f32);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    if (M == 1 && moe_m1_mixed_bpw_fast_enabled()) {
        const bool mixed_dual_stream =
            (stream_aux != nullptr && ev_fork != nullptr && ev_join != nullptr && !prefer_single_stream_moe_hip());
        if (mixed_dual_stream || has_shared_lora) {
            ScratchBumpAllocator sb(scratch, 64ULL << 20);
            auto* router_partials = sb.alloc_typed<float>(2 * 257);
            auto* topk_ids        = sb.alloc_typed<int32_t>(8);
            auto* topk_weights    = sb.alloc_typed<float>(8);
            auto* shared_scale    = sb.alloc_typed<float>(1);
            auto* xrot_routed     = sb.alloc_typed<half>(16ULL * ModelConfig::HIDDEN_SIZE);
            auto* partials_routed = sb.alloc_typed<float>(16ULL * 4ULL * ModelConfig::MOE_INTERMEDIATE);
            auto* interm_routed   = sb.alloc_typed<half>(8ULL * ModelConfig::MOE_INTERMEDIATE);
            auto* down_partials   = sb.alloc_typed<float>(8ULL * 2ULL * ModelConfig::HIDDEN_SIZE);
            auto* sh_interm_rot   = sb.alloc_typed<half>(ModelConfig::SHARED_INTERMEDIATE);
            auto* shared_out_f32  = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
            void* sh_lin_scratch  = sb.alloc(has_shared_lora ? (4ULL << 20) : (32ULL << 20));

            if (mixed_dual_stream) {
                HF_CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                HF_CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                if (has_shared_lora) {
                    launch_moe_shared_expert_with_lora(x, moe, shared_out_f32, sh_lin_scratch, 1, stream_aux, cublas, nt);
                } else {
                    launch_moe_shared_gate_up_swiglu_mbpw(x, moe, sh_interm_rot, sh_lin_scratch, 1, stream_aux, nt);
                    launch_exl3_linear_prerotated(
                        sh_interm_rot, sh_lin_scratch, moe.shared_down, shared_out_f32, nullptr, 1, stream_aux,
                        nt ? 1 : 0);
                }
                HF_CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
            } else {
                launch_moe_shared_expert_with_lora(x, moe, shared_out_f32, sh_lin_scratch, 1, stream, cublas, nt);
            }

            moe_router_gemv_m1_splitk_kernel<<<dim3(2, 257), 128, 0, stream>>>(
                x, moe.router_gate, moe.shared_expert_gate, router_partials);
            moe_top8_and_rotate_routed_m1_kernel<<<dim3(4, 16), 128, 0, stream>>>(
                router_partials, x, moe.gate_suh, moe.up_suh,
                topk_ids, topk_weights, shared_scale, xrot_routed);
            if (nt) moe_gate_up_m1_routed_mbpw_kernel<true><<<dim3(8, 4, 16), 128, 0, stream>>>(
                topk_ids, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed,
                moe.gate_bits, moe.up_bits, moe.gate_trellis_stride, moe.up_trellis_stride);
            else    moe_gate_up_m1_routed_mbpw_kernel<false><<<dim3(8, 4, 16), 128, 0, stream>>>(
                topk_ids, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed,
                moe.gate_bits, moe.up_bits, moe.gate_trellis_stride, moe.up_trellis_stride);
            moe_reduce_swiglu_routed_m1_kernel<<<dim3(4, 8), 32, 0, stream>>>(
                topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed);
            if (nt) moe_down_m1_routed_mbpw_kernel<true><<<dim3(32, 2, 8), 128, 0, stream>>>(
                interm_routed, topk_ids, moe.down_trellis, down_partials,
                moe.down_bits, moe.down_trellis_stride);
            else    moe_down_m1_routed_mbpw_kernel<false><<<dim3(32, 2, 8), 128, 0, stream>>>(
                interm_routed, topk_ids, moe.down_trellis, down_partials,
                moe.down_bits, moe.down_trellis_stride);

            if (mixed_dual_stream) {
                HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
            }
            moe_down_m1_routed_plus_shared_sum_kernel<<<ModelConfig::HIDDEN_SIZE / 128, 256, 0, stream>>>(
                down_partials, shared_out_f32, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }

        ScratchBumpAllocator sb(scratch, 32ULL << 20);
        auto* topk_ids        = sb.alloc_typed<int32_t>(8);
        auto* topk_weights    = sb.alloc_typed<float>(8);
        auto* shared_scale    = sb.alloc_typed<float>(1);
        auto* partials_all    = sb.alloc_typed<float>(18ULL * 4ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* interm_all      = sb.alloc_typed<half>(9ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* down_partials   = sb.alloc_typed<float>(9ULL * 2ULL * ModelConfig::HIDDEN_SIZE);

#if defined(__HIP_PLATFORM_AMD__)
        if (hip_fuse_epilogue_enabled(fuse_override)) {
            auto* router_logits = sb.alloc_typed<float>(257);
            moe_router_top8_m1_hip_fused_kernel<<<257, 256, 0, stream>>>(
                x, moe.router_gate, moe.shared_expert_gate, router_logits,
                topk_ids, topk_weights, shared_scale);
            if (nt) moe_gate_up_m1_hip_fused_rot_mbpw_kernel<true><<<dim3(8, 4, 18), 128, 0, stream>>>(
                topk_ids, x, moe.gate_suh, moe.up_suh, moe.shared_gate.suh, moe.shared_up.suh,
                moe.gate_trellis, moe.up_trellis, moe.shared_gate.trellis, moe.shared_up.trellis,
                partials_all, moe.gate_bits, moe.up_bits, moe.shared_gate.bits, moe.shared_up.bits,
                moe.gate_trellis_stride, moe.up_trellis_stride);
            else    moe_gate_up_m1_hip_fused_rot_mbpw_kernel<false><<<dim3(8, 4, 18), 128, 0, stream>>>(
                topk_ids, x, moe.gate_suh, moe.up_suh, moe.shared_gate.suh, moe.shared_up.suh,
                moe.gate_trellis, moe.up_trellis, moe.shared_gate.trellis, moe.shared_up.trellis,
                partials_all, moe.gate_bits, moe.up_bits, moe.shared_gate.bits, moe.shared_up.bits,
                moe.gate_trellis_stride, moe.up_trellis_stride);
        } else
#else
        (void)fuse_override;
#endif
        {
            auto* router_partials = sb.alloc_typed<float>(2 * 257);
            auto* xrot_all        = sb.alloc_typed<half>(18ULL * ModelConfig::HIDDEN_SIZE);
            moe_router_gemv_m1_splitk_kernel<<<dim3(2, 257), 128, 0, stream>>>(
                x, moe.router_gate, moe.shared_expert_gate, router_partials);
            moe_top8_and_rotate_all_m1_kernel<<<dim3(4, 18), 128, 0, stream>>>(
                router_partials, x, moe.gate_suh, moe.up_suh, moe.shared_gate.suh, moe.shared_up.suh,
                topk_ids, topk_weights, shared_scale, xrot_all);
            if (nt) moe_gate_up_m1_shared_first_mbpw_kernel<true><<<dim3(8, 4, 18), 128, 0, stream>>>(
                topk_ids, xrot_all, moe.gate_trellis, moe.up_trellis,
                moe.shared_gate.trellis, moe.shared_up.trellis, partials_all,
                moe.gate_bits, moe.up_bits, moe.shared_gate.bits, moe.shared_up.bits,
                moe.gate_trellis_stride, moe.up_trellis_stride);
            else    moe_gate_up_m1_shared_first_mbpw_kernel<false><<<dim3(8, 4, 18), 128, 0, stream>>>(
                topk_ids, xrot_all, moe.gate_trellis, moe.up_trellis,
                moe.shared_gate.trellis, moe.shared_up.trellis, partials_all,
                moe.gate_bits, moe.up_bits, moe.shared_gate.bits, moe.shared_up.bits,
                moe.gate_trellis_stride, moe.up_trellis_stride);
        }
        moe_reduce_swiglu_m1_36cta_kernel<<<dim3(4, 9), 32, 0, stream>>>(
            topk_ids, partials_all,
            moe.gate_svh, moe.up_svh, moe.down_suh,
            moe.shared_gate.svh, moe.shared_up.svh, moe.shared_down.suh,
            interm_all);
        if (nt) moe_down_m1_zero_smem_splitk_mbpw_kernel<true><<<dim3(32, 2, 9), 128, 0, stream>>>(
            interm_all, topk_ids, moe.down_trellis, moe.shared_down.trellis, down_partials,
            moe.down_bits, moe.shared_down.bits, moe.down_trellis_stride);
        else    moe_down_m1_zero_smem_splitk_mbpw_kernel<false><<<dim3(32, 2, 9), 128, 0, stream>>>(
            interm_all, topk_ids, moe.down_trellis, moe.shared_down.trellis, down_partials,
            moe.down_bits, moe.shared_down.bits, moe.down_trellis_stride);
        moe_down_m1_reduce_wht_sum_kernel<<<ModelConfig::HIDDEN_SIZE / 128, 288, 0, stream>>>(
            down_partials, topk_ids, topk_weights, shared_scale,
            moe.down_svh, moe.shared_down.svh, out_f32);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    // CoPrune+ Safe: sparse verify-slot pruning, default OFF (100% bit-identical baseline).
    const CopruneCfg coprune = coprune_resolve_env(M, coprune_layer_idx);
    const S2MoeRedirectCfg s2 = s2_make_cfg(M, s2_override, -1.0f, super_expert_mask);
    const int max_slots = M * 8;
    const bool has_aux  = (stream_aux != nullptr && ev_fork != nullptr && ev_join != nullptr) && !prefer_single_stream_moe_hip();
    cudaStream_t sh_stream = has_aux ? stream_aux : stream;

    ScratchBumpAllocator sb(scratch, 64ULL << 20);
    auto* router_partials = sb.alloc_typed<float>(2ULL * M * 257);
    auto* topk_ids        = sb.alloc_typed<int32_t>(max_slots);
    auto* topk_weights    = sb.alloc_typed<float>(max_slots);
    auto* shared_scale    = sb.alloc_typed<float>(M);
    auto* items           = sb.alloc_typed<MoEExpertWorkItem>(max_slots);
    auto* num_items       = sb.alloc_typed<int32_t>(1);
    // Compact slot-indexed L2-resident buffers (6x-12x smaller than M-padded buffers!)
    auto* xrot_routed     = sb.alloc_typed<half>(2ULL * max_slots * ModelConfig::HIDDEN_SIZE);
    auto* partials_routed = sb.alloc_typed<float>(2ULL * max_slots * 4ULL * ModelConfig::MOE_INTERMEDIATE);
    auto* interm_routed   = sb.alloc_typed<half>(static_cast<size_t>(max_slots) * ModelConfig::MOE_INTERMEDIATE);
    auto* down_partials   = sb.alloc_typed<float>(static_cast<size_t>(max_slots) * 2ULL * ModelConfig::HIDDEN_SIZE);

    // Unified single-stream Shared+Routed MoE on AMD HIP (!has_aux):
    // merges 5 sequential Shared Expert launches into the Routed verify grid (12 -> 7 launches/layer,
    // -200 launches/step, 100% GPU overlap of 6-bpw Shared with 4-bpw Routed!).
    // Disabled when Shared-Expert LoRA is active so SwiGLU(gate+d_gate)*(up+d_up) and down+d_down are exact!
    const bool fuse_shared = (!has_aux) && (!has_shared_lora) && shared6;
    auto* xrot_shared      = fuse_shared ? sb.alloc_typed<half>(2ULL * M * ModelConfig::HIDDEN_SIZE) : nullptr;
    auto* partials_shared  = fuse_shared ? sb.alloc_typed<float>(2ULL * M * 4ULL * ModelConfig::MOE_INTERMEDIATE) : nullptr;
    auto* sh_interm_rot    = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
    auto* sh_down_partials = fuse_shared ? sb.alloc_typed<float>(static_cast<size_t>(M) * 2ULL * ModelConfig::HIDDEN_SIZE) : nullptr;
    auto* shared_out_f32   = fuse_shared ? nullptr : sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE);
    void* sh_lin_scratch   = fuse_shared ? nullptr : sb.alloc(has_shared_lora ? (4ULL << 20) : (32ULL << 20));

    if (!fuse_shared) {
        if (has_aux) {
            HF_CUDA_CHECK(cudaEventRecord(ev_fork, stream));
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
        }
        if (has_shared_lora) {
            launch_moe_shared_expert_with_lora(x, moe, shared_out_f32, sh_lin_scratch, M, sh_stream, cublas, nt);
        } else {
            launch_moe_shared_gate_up_swiglu_6bit(x, moe, sh_interm_rot, sh_lin_scratch, M, sh_stream, nt);
            launch_exl3_linear_prerotated(
                sh_interm_rot, sh_lin_scratch, moe.shared_down, shared_out_f32, nullptr, M, sh_stream,
                nt ? 1 : 0);
        }
        if (has_aux) {
            HF_CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
        }
    }

    auto dispatch_router_worklist = [&]<int MCAP>() {
        moe_router_gemv_batch_splitk_kernel<MCAP><<<dim3(2, 257), 128, 0, stream>>>(
            x, moe.router_gate, moe.shared_expert_gate, router_partials, M);
        moe_top8_build_worklist_fused_kernel<MCAP><<<1, 256, 0, stream>>>(
            router_partials, topk_ids, topk_weights, shared_scale, items, num_items, M,
            coprune.en, coprune.kmin, coprune.ktail, coprune.qsa_boost, coprune.wmin_eff, coprune.lambda,
            s2.en, s2.thresh, s2.super_expert_mask);
    };
    switch (M) {
        case 1: dispatch_router_worklist.template operator()<1>(); break;
        case 2: dispatch_router_worklist.template operator()<2>(); break;
        case 3: dispatch_router_worklist.template operator()<3>(); break;
        case 4: dispatch_router_worklist.template operator()<4>(); break;
        case 5: dispatch_router_worklist.template operator()<5>(); break;
        case 6: dispatch_router_worklist.template operator()<6>(); break;
        case 7: dispatch_router_worklist.template operator()<7>(); break;
        case 8: dispatch_router_worklist.template operator()<8>(); break;
        default:
            if (M <= 12) dispatch_router_worklist.template operator()<12>();
            else         dispatch_router_worklist.template operator()<16>();
            break;
    }

    if (fuse_shared) {
        moe_rotate_routed_verify_kernel<<<dim3(4, (max_slots + M) * 2), 128, 0, stream>>>(
            x, topk_ids, moe.gate_suh, moe.up_suh, xrot_routed, max_slots,
            moe.shared_gate.suh, moe.shared_up.suh, xrot_shared);
        if (M >= 3) {
            launch_moe_gate_up_verify_4bit<2>(dim3(8, 2, max_slots * 2 + 2), stream,
                items, num_items, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed, max_slots,
                moe.shared_gate.trellis, moe.shared_up.trellis, xrot_shared, partials_shared, M, nt,
                moe.gate_bits, moe.gate_trellis_stride, moe.up_trellis_stride);
            moe_reduce_swiglu_verify_routed_kernel<2><<<dim3(4, max_slots + M), 32, 0, stream>>>(
                topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed, max_slots,
                partials_shared, moe.shared_gate.svh, moe.shared_up.svh, moe.shared_down.suh, sh_interm_rot);
            launch_moe_down_verify_4bit<1>(dim3(32, 1, max_slots + 1), stream,
                interm_routed, items, num_items, moe.down_trellis, down_partials,
                sh_interm_rot, moe.shared_down.trellis, sh_down_partials, M, nt,
                moe.down_bits, moe.down_trellis_stride);
            moe_down_verify_routed_plus_shared_sum_kernel<1><<<dim3(ModelConfig::HIDDEN_SIZE / 128, M), 288, 0, stream>>>(
                down_partials, nullptr, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32,
                sh_down_partials, moe.shared_down.svh);
        } else {
            launch_moe_gate_up_verify_4bit<4>(dim3(8, 4, max_slots * 2 + 2), stream,
                items, num_items, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed, max_slots,
                moe.shared_gate.trellis, moe.shared_up.trellis, xrot_shared, partials_shared, M, nt,
                moe.gate_bits, moe.gate_trellis_stride, moe.up_trellis_stride);
            moe_reduce_swiglu_verify_routed_kernel<4><<<dim3(4, max_slots + M), 32, 0, stream>>>(
                topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed, max_slots,
                partials_shared, moe.shared_gate.svh, moe.shared_up.svh, moe.shared_down.suh, sh_interm_rot);
            launch_moe_down_verify_4bit<2>(dim3(32, 2, max_slots + 1), stream,
                interm_routed, items, num_items, moe.down_trellis, down_partials,
                sh_interm_rot, moe.shared_down.trellis, sh_down_partials, M, nt,
                moe.down_bits, moe.down_trellis_stride);
            moe_down_verify_routed_plus_shared_sum_kernel<2><<<dim3(ModelConfig::HIDDEN_SIZE / 128, M), 288, 0, stream>>>(
                down_partials, nullptr, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32,
                sh_down_partials, moe.shared_down.svh);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    moe_rotate_routed_verify_kernel<<<dim3(4, max_slots * 2), 128, 0, stream>>>(
        x, topk_ids, moe.gate_suh, moe.up_suh, xrot_routed, max_slots);

    if (M >= 3) {
        // M>=3 has ~18..40 active experts -> K_GRID_GU=2 (100% SM saturation, 2x smaller partials) & K_GRID_DN=1!
        launch_moe_gate_up_verify_4bit<2>(dim3(8, 2, max_slots * 2), stream,
            items, num_items, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed, max_slots,
            nullptr, nullptr, nullptr, nullptr, 0, nt,
            moe.gate_bits, moe.gate_trellis_stride, moe.up_trellis_stride);
        moe_reduce_swiglu_verify_routed_kernel<2><<<dim3(4, max_slots), 32, 0, stream>>>(
            topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed, max_slots);
        launch_moe_down_verify_4bit<1>(dim3(32, 1, max_slots), stream,
            interm_routed, items, num_items, moe.down_trellis, down_partials,
            nullptr, nullptr, nullptr, 0, nt,
            moe.down_bits, moe.down_trellis_stride);
        if (has_aux) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        }
        moe_down_verify_routed_plus_shared_sum_kernel<1><<<dim3(ModelConfig::HIDDEN_SIZE / 128, M), 256, 0, stream>>>(
            down_partials, shared_out_f32, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32);
    } else {
        // M==2 has ~12..16 active experts -> keep K_GRID_GU=4 & K_GRID_DN=2 for high SM occupancy!
        launch_moe_gate_up_verify_4bit<4>(dim3(8, 4, max_slots * 2), stream,
            items, num_items, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed, max_slots,
            nullptr, nullptr, nullptr, nullptr, 0, nt,
            moe.gate_bits, moe.gate_trellis_stride, moe.up_trellis_stride);
        moe_reduce_swiglu_verify_routed_kernel<4><<<dim3(4, max_slots), 32, 0, stream>>>(
            topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed, max_slots);
        launch_moe_down_verify_4bit<2>(dim3(32, 2, max_slots), stream,
            interm_routed, items, num_items, moe.down_trellis, down_partials,
            nullptr, nullptr, nullptr, 0, nt,
            moe.down_bits, moe.down_trellis_stride);
        if (has_aux) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        }
        moe_down_verify_routed_plus_shared_sum_kernel<2><<<dim3(ModelConfig::HIDDEN_SIZE / 128, M), 256, 0, stream>>>(
            down_partials, shared_out_f32, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32);
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_moe_forward(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join,
    int coprune_layer_idx,
    int nt_override,
    int fuse_override,
    int s2_override,
    const uint8_t* super_expert_mask,
    cublasHandle_t cublas
) {
    if (M > EXL3_MAX_DECODE_M) {
        launch_moe_prefill(x, moe, out_f32, scratch, M, stream, cublas);
        return;
    }
    launch_moe_decode_verify(
        x, moe, out_f32, scratch, M, stream, stream_aux, ev_fork, ev_join,
        coprune_layer_idx, nt_override, fuse_override, s2_override, super_expert_mask, cublas);
}

// ----------------------------------------------------------------------------
// CoPrune+ Safe unit-test hook (tests/test_coprune_verify.cu): one single-CTA worklist build
// at M_CAP=8 with an explicit config (no env reads). Head/tail protection still applies.
// ----------------------------------------------------------------------------
__global__ void coprune_test_dump_items_kernel(
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    int32_t* __restrict__ out_expert_ids,
    int32_t* __restrict__ out_counts
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *num_items) return;
    out_expert_ids[i] = items[i].expert_id;
    out_counts[i]     = items[i].count;
}

void test_launch_coprune_worklist(
    const float* d_router_partials,
    int32_t* d_topk_ids,
    float* d_topk_weights,
    float* d_shared_scale,
    int32_t* d_item_expert_ids,
    int32_t* d_item_counts,
    int32_t* d_num_items,
    int M,
    int coprune_layer_idx,
    int force_enable,
    int k_min,
    float w_min,
    float lambda,
    int protect_head,
    int protect_tail,
    cudaStream_t stream
) {
    const CopruneCfg cfg = coprune_make_cfg(
        M, coprune_layer_idx, force_enable != 0, k_min, w_min, lambda, protect_head, protect_tail);

    // Test-only worklist scratch (the engine passes its arena buffer instead).
    MoEExpertWorkItem* d_items = nullptr;
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_items), sizeof(MoEExpertWorkItem) * 8 * 8));
    moe_top8_build_worklist_fused_kernel<8><<<1, 256, 0, stream>>>(
        d_router_partials, d_topk_ids, d_topk_weights, d_shared_scale, d_items, d_num_items, M,
        cfg.en, cfg.kmin, cfg.ktail, cfg.qsa_boost, cfg.wmin_eff, cfg.lambda,
        0, 0.08f, nullptr);
    coprune_test_dump_items_kernel<<<1, 128, 0, stream>>>(
        d_items, d_num_items, d_item_expert_ids, d_item_counts);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    HF_CUDA_CHECK(cudaFree(d_items)); // implicit sync: this hook is not on a hot path
}

void test_launch_s2_moe_redirect_worklist(
    const float* d_router_partials,
    int32_t* d_topk_ids,
    float* d_topk_weights,
    float* d_shared_scale,
    int32_t* d_item_expert_ids,
    int32_t* d_item_counts,
    int32_t* d_num_items,
    int M,
    int coprune_layer_idx,
    int force_enable,
    int k_min,
    float w_min,
    float lambda,
    int protect_head,
    int protect_tail,
    int s2_override,
    float s2_thresh,
    const uint8_t* d_super_expert_mask,
    cudaStream_t stream
) {
    const CopruneCfg cfg = coprune_make_cfg(
        M, coprune_layer_idx, force_enable != 0, k_min, w_min, lambda, protect_head, protect_tail);
    const S2MoeRedirectCfg s2 = s2_make_cfg(M, s2_override, s2_thresh, d_super_expert_mask);

    MoEExpertWorkItem* d_items = nullptr;
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_items), sizeof(MoEExpertWorkItem) * 8 * 8));
    moe_top8_build_worklist_fused_kernel<8><<<1, 256, 0, stream>>>(
        d_router_partials, d_topk_ids, d_topk_weights, d_shared_scale, d_items, d_num_items, M,
        cfg.en, cfg.kmin, cfg.ktail, cfg.qsa_boost, cfg.wmin_eff, cfg.lambda,
        s2.en, s2.thresh, s2.super_expert_mask);
    coprune_test_dump_items_kernel<<<1, 128, 0, stream>>>(
        d_items, d_num_items, d_item_expert_ids, d_item_counts);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    HF_CUDA_CHECK(cudaFree(d_items)); // implicit sync: this hook is not on a hot path
}

void test_launch_moe_router_top8_m1(
    const half* x,
    const MoEWeights& moe,
    int32_t* topk_ids,
    float* topk_weights,
    float* shared_scale,
    void* scratch,
    int fuse_override,
    cudaStream_t stream
) {
#if defined(__HIP_PLATFORM_AMD__)
    if (hip_fuse_epilogue_enabled(fuse_override)) {
        ScratchBumpAllocator sb(scratch, 32ULL << 20);
        auto* router_logits = sb.alloc_typed<float>(257);
        moe_router_top8_m1_hip_fused_kernel<<<257, 256, 0, stream>>>(
            x, moe.router_gate, moe.shared_expert_gate, router_logits,
            topk_ids, topk_weights, shared_scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
#endif
    (void)fuse_override;
    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* router_partials = sb.alloc_typed<float>(2 * 257);
    auto* xrot_all        = sb.alloc_typed<half>(18ULL * ModelConfig::HIDDEN_SIZE);
    moe_router_gemv_m1_splitk_kernel<<<dim3(2, 257), 128, 0, stream>>>(
        x, moe.router_gate, moe.shared_expert_gate, router_partials);
    moe_top8_and_rotate_all_m1_kernel<<<dim3(4, 18), 128, 0, stream>>>(
        router_partials, x, moe.gate_suh, moe.up_suh, moe.shared_gate.suh, moe.shared_up.suh,
        topk_ids, topk_weights, shared_scale, xrot_all);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}


} // namespace hf
