#define NC_POOL_PREFILL 1
#include "nemochonk_moe_pool_internal.cuh"
#undef NC_POOL_PREFILL

namespace hf::nemochonk {
namespace {

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
// W17-1 Shared-LDS DB W1 Prefill Kernel (BM in {64, 128}, BN = 128, BK = 32, 32 KiB LDS exact!)
// BM = 0 picks BM=64 or BM=128 per tile from its token count, so one launch covers every tile size.
// Processes one plan entry; the kernel below grid-strides over all entries.
template <int BITS_MODE, int BM, bool NT, bool BIAS_FREE, int TILE_M_PARAM, int BMX, bool STRIP_BAL,
          bool NB_OUTER = false, bool I8_OUT = false>
__device__ __forceinline__ void nc_exl3_moe_w1_wmma_db_tile(
    Exl3MoeDbSmem<BMX>& smem,
    int u_raw,
    const half* __restrict__ x_rot_blk,
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    half* __restrict__ a1_rot_blk,
    int L, int FF, int E,
    float clamp_scale)
{
    constexpr int BM_TILES = Exl3MoeDbGeom<BMX>::BLOCKS;
    // I8_OUT is the fused INT8 producer for the BM=256 hot bucket only: mi in {0, 1} must map to
    // the two adjacent plan tiles (base / base1), which is exactly the BMX == 256 geometry.
    static_assert(!I8_OUT || BMX == 256, "I8_OUT is wired for the BM=256 hot-tier W1 kernel only");
    const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : (plan.uniq_start ? (*plan.uniq_start + u_raw) : u_raw);

    const int e    = plan.uniq_e[u];
    const int cnt  = plan.uniq_cnt[u];
    const int base = plan.uniq_base[u];
    if (e < 0 || e >= E || cnt <= 0) return;
    // BM=256 entries are the first of two adjacent plan tiles of one expert.
    const int cnt1  = (BMX == 256) ? plan.uniq_cnt[u + 1] : 0;
    const int base1 = (BMX == 256) ? plan.uniq_base[u + 1] : base;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_svh || !ex.w2_suh) return;

    // Opaque per entry: otherwise LICM hoists the lane decode tables of every bit width out of the
    // caller's grid-stride loop and keeps them all live across the K-loops (+30..60 VGPRs).
    int tid_opaque = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : "+v"(tid_opaque));
#endif
    const int tid     = tid_opaque & (Exl3MoeDbGeom<BMX>::WARPS * 32 - 1);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    int nb      = blockIdx.x;
    int n_tiles = FF >> 4;
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : "+s"(nb), "+s"(n_tiles)); // same reason as tid_opaque: per-width strides
#endif
    const int bn = nb << 7;
    const int total_kb = L >> 7;
    const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));
    const Exl3MoeDbRows<BMX> rows = nc_exl3_db_rows<BMX>(
        x_rot_blk + static_cast<size_t>(base) * static_cast<size_t>(L), cnt,
        x_rot_blk + static_cast<size_t>(base1) * static_cast<size_t>(L), cnt1);

    hf::wmma_fv8_t wacc[BM_TILES][4];
    float a_sum[BM_TILES];
#pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        a_sum[mi] = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wacc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }
    bool bf_used = false;
    auto run_b = [&]<int B>() {
        constexpr bool USE_BF = BIAS_FREE && (B == 2 || B == 15 || B == 25 || B == 3 || B == 4);
        if constexpr (BM == 0) {
            if (cnt <= 64) {
                const Exl3MoeDbRows<64> rows64{{rows.src[0]}, {rows.n[0]}, {rows.kb_stride[0]}};
                nc_exl3_moe_db_gemm_core<B, 64, NT, USE_BF, STRIP_BAL, NB_OUTER>(
                    rows64, trellis_u32, n_tiles, nb << 3, 0, total_kb,
                    tid, warp_id, lane_id, smem.gemm64.A, smem.gemm64.B, wacc, a_sum, total_kb << 3);
                if constexpr (USE_BF) bf_used = true;
                return;
            }
        }
        nc_exl3_moe_db_gemm_core<B, BMX, NT, USE_BF, STRIP_BAL, NB_OUTER>(
            rows, trellis_u32, n_tiles, nb << 3, 0, total_kb,
            tid, warp_id, lane_id, smem.gemm.A, smem.gemm.B, wacc, a_sum, total_kb << 3);
        if constexpr (USE_BF) bf_used = true;
    };

    if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
    else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
    else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
    else if constexpr (BITS_MODE == 23) {
        if (ex.w1_bits == 2)      run_b.template operator()<2>();
        else if (ex.w1_bits == 3) run_b.template operator()<3>();
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w1_bits == 2)       run_b.template operator()<2>();
        else if (ex.w1_bits == 15) run_b.template operator()<15>();
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25)     run_b.template operator()<25>();
        else if (ex.w1_bits == 3) run_b.template operator()<3>();
    } else {
        switch (ex.w1_bits) {
            case 1: run_b.template operator()<1>(); break;
            case 2: run_b.template operator()<2>(); break;
            case 3: run_b.template operator()<3>(); break;
            case 4: run_b.template operator()<4>(); break;
            case 5: run_b.template operator()<5>(); break;
            case 6: run_b.template operator()<6>(); break;
            case 8: run_b.template operator()<8>(); break;
            case 15: run_b.template operator()<15>(); break;
            case 25: run_b.template operator()<25>(); break;
            case 35: run_b.template operator()<35>(); break;
            default: break;
        }
    }

    if (bf_used) {
#pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 1);
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 2);
        }
    }

    const int col4 = lane_id << 2;
    const int col  = bn + col4;
    const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
    const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);
    const float sf0_raw = __low2float(s0);
    const float sf0 = bf_used ? (sf0_raw * hf::EXL3_MUL1_KINV_F32) : sf0_raw;
    const float sf1 = bf_used ? (__high2float(s0) * hf::EXL3_MUL1_KINV_F32) : __high2float(s0);
    const float sf2 = bf_used ? (__low2float(s1)  * hf::EXL3_MUL1_KINV_F32) : __low2float(s1);
    const float sf3 = bf_used ? (__high2float(s1) * hf::EXL3_MUL1_KINV_F32) : __high2float(s1);
    const float col0_bias_sv = (bf_used && lane_id == 0)
        ? (NC_EXL3_CENTERED_BIAS_POST_WHT_COL0 * sf0_raw) : 0.0f;
    const float uf0 = __low2float(u0), uf1 = __high2float(u0), uf2 = __low2float(u1), uf3 = __high2float(u1);
    half* nb_dst[BM_TILES];
#pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        const bool t1 = (BMX == 256 && mi == 1);
        nb_dst[mi] = a1_rot_blk + static_cast<size_t>(t1 ? base1 : base) * static_cast<size_t>(FF)
                   + static_cast<size_t>(nb) * static_cast<size_t>(t1 ? cnt1 : cnt) * 128ULL
                   + (BMX == 256 ? 0ULL : static_cast<size_t>(mi) * 64ULL * 128ULL) + col4;
    }
    // Byte base of this CTA's (kb = nb, r = 0) 256 B slot, i.e. the same address nb_dst[mi] points
    // into minus the +col4 half offset. The FP16 layout [pair_base][kb][r][128 halfs] and the INT8
    // layout [pair_base][kb][r][128 int8 | float s_x | int32 row_sum | ...] share the identical
    // 256 B slot grid, so the fused quantisation is strictly in place (0 B extra VRAM).
    uint8_t* i8_dst[BM_TILES];
    if constexpr (I8_OUT) {
#pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            const bool t1 = (mi == 1);
            i8_dst[mi] = reinterpret_cast<uint8_t*>(a1_rot_blk)
                       + (static_cast<size_t>(t1 ? base1 : base) * static_cast<size_t>(FF)
                          + static_cast<size_t>(nb) * static_cast<size_t>(t1 ? cnt1 : cnt) * 128ULL) * 2ULL;
        }
    } else {
#pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) i8_dst[mi] = nullptr;
    }

    nc_exl3_db_epilogue<BMX, STRIP_BAL>(smem.ep, wacc, rows, warp_id, lane_id,
        [&](int mi, int row, int rr, const float4& f) {
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hf::wht128_warp_f32(v0, v1, v2, v3, lane_id);
            v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
            if (bf_used) v0 = fmaf(nc_exl3_readlane(a_sum[mi], rr << 2), col0_bias_sv, v0);
            float d0 = nemochonk_clamped_relu2(v0, clamp_scale) * uf0;
            float d1 = nemochonk_clamped_relu2(v1, clamp_scale) * uf1;
            float d2 = nemochonk_clamped_relu2(v2, clamp_scale) * uf2;
            float d3 = nemochonk_clamped_relu2(v3, clamp_scale) * uf3;
            hf::wht128_warp_f32(d0, d1, d2, d3, lane_id);

            if constexpr (I8_OUT) {
                // Fused per-64-column INT8 quantisation, taken right here where the 128-column
                // strip already lives in this warp's registers. Lane l owns columns 4l..4l+3, so
                // __shfl_xor over offsets {1, 2, 4, 8} confines each butterfly to one half-warp:
                // lanes 0..15 reduce columns 0..63 and lanes 16..31 reduce columns 64..127. The
                // W2 IU8 K-loop consumes exactly 64 columns per BK=64 step, so one scale per
                // half-warp is the finest granularity the consumer can apply for free -- and it is
                // strictly finer than the standalone quantiser's single scale per 4096-wide row.
                float mx = fmaxf(fmaxf(fabsf(d0), fabsf(d1)), fmaxf(fabsf(d2), fabsf(d3)));
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                }
                const float inv_s = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                const int q0 = max(-127, min(127, __float2int_rn(d0 * inv_s)));
                const int q1 = max(-127, min(127, __float2int_rn(d1 * inv_s)));
                const int q2 = max(-127, min(127, __float2int_rn(d2 * inv_s)));
                const int q3 = max(-127, min(127, __float2int_rn(d3 * inv_s)));
                int32_t rsum = q0 + q1 + q2 + q3;
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
                }
                uint8_t* slot = i8_dst[mi] + static_cast<size_t>(row) * 256ULL;
                *reinterpret_cast<uint32_t*>(slot + col4) =
                    (static_cast<uint32_t>(q0) & 0xFFu) |
                    ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                    ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                    ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
                // Bytes [128, 256) of the slot are never read as A data by the consumer
                // (issue_a_loads covers byte offsets 0..127 only), so the two (scale, row_sum)
                // pairs ride along for free. Lane 0 writes the low half, lane 16 the high half.
                if ((lane_id & 15) == 0) {
                    uint8_t* meta = slot + 128 + (static_cast<size_t>(lane_id >> 4) << 3);
                    *reinterpret_cast<float*>(meta)       = mx * (1.0f / 127.0f);
                    *reinterpret_cast<int32_t*>(meta + 4) = rsum;
                }
                return;
            }
            uint2 ov;
            const half2 o0 = __floats2half2_rn(d0, d1);
            const half2 o1 = __floats2half2_rn(d2, d3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(nb_dst[mi] + static_cast<size_t>(row) * 128ULL) = ov;
        });
    (void)TILE_M_PARAM;
}

template <int BITS_MODE, int BM, bool NT = true, bool BIAS_FREE = true, int TILE_M_PARAM = EXL3_PF_TILE_M_128,
          bool STRIP_BAL = false, bool NB_OUTER = false, bool I8_OUT = false>
__global__ __launch_bounds__((BM == 256) ? 512 : 256)
void nemochonk_exl3_moe_w1_wmma_db_kernel(
    const half* __restrict__ x_rot_blk,
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    half* __restrict__ a1_rot_blk,
    int L, int FF, int E,
    float clamp_scale)
{
    static_assert(BM == 0 || BM == 64 || BM == 128 || BM == 256, "BM must be 0 (per-tile 64/128), 64, 128 or 256");
    static_assert(!STRIP_BAL || BM == 0 || BM == 256, "strip balancing is wired for BM=0 and BM=256 kernels");
    constexpr int BMX = (BM == 0) ? 128 : BM;
    __shared__ Exl3MoeDbSmem<BMX> smem;
    const int n_uniq = *plan.num_uniq;
    for (int u_raw = blockIdx.y; u_raw < n_uniq; u_raw += gridDim.y) {
        nc_exl3_moe_w1_wmma_db_tile<BITS_MODE, BM, NT, BIAS_FREE, TILE_M_PARAM, BMX, STRIP_BAL, NB_OUTER, I8_OUT>(
            smem, u_raw, x_rot_blk, plan, experts, a1_rot_blk, L, FF, E, clamp_scale);
        // The next entry reuses smem.gemm, which aliases the epilogue rows just read.
        if (u_raw + static_cast<int>(gridDim.y) < n_uniq) nc_cta_lds_barrier();
    }
}
#endif

} // namespace

namespace pool_detail {

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
template<bool NT, bool BF, int Block, bool I8>
void launch_db_w1(const DbW1& args)
{
    const auto pv = unpack(args.plan);
    constexpr auto bm_tag = std::integral_constant<int, Block>{};
    auto launch = [&]<bool NB = false>(auto bits_tag, auto bm) {
        constexpr int BITS = decltype(bits_tag)::value;
        constexpr int BM   = decltype(bm)::value;
        // Fused INT8 output exists only for the BM=256 hot bucket, and
        // NBLOCK_OUTER already excludes the IU8 W2 path entirely.
        constexpr bool I8O = I8 && (BM == 256) && !NB;
        if constexpr ((BM == 0 || BM == 256) && BF) {
            if (args.use_strip_bal) {
                nemochonk_exl3_moe_w1_wmma_db_kernel<BITS, BM, NT, BF, EXL3_PF_TILE_M_128, true, NB, I8O><<<dim3(args.FF >> 7, args.grid_u), (BM == 256) ? 512 : 256, 0, args.compute_stream>>>(
                    args.d_x_rot_grp, pv, args.d_experts, args.d_a1_rot_grp, args.L, args.FF, args.E, args.clamp_scale_pf);
                return;
            }
        }
        nemochonk_exl3_moe_w1_wmma_db_kernel<BITS, BM, NT, BF, EXL3_PF_TILE_M_128, false, NB, I8O><<<dim3(args.FF >> 7, args.grid_u), (BM == 256) ? 512 : 256, 0, args.compute_stream>>>(
            args.d_x_rot_grp, pv, args.d_experts, args.d_a1_rot_grp, args.L, args.FF, args.E, args.clamp_scale_pf);
    };
    if (args.use_nblock_outer) launch.template operator()<true>(std::integral_constant<int, 215>{}, bm_tag);
    else with_bits(args.w1_mode, bm_tag, launch);
}

template void launch_db_w1<false, false, 64, false>(const DbW1&);
template void launch_db_w1<false, false, 128, false>(const DbW1&);
template void launch_db_w1<false, true, 64, false>(const DbW1&);
template void launch_db_w1<false, true, 128, false>(const DbW1&);
template void launch_db_w1<true, false, 64, false>(const DbW1&);
template void launch_db_w1<true, false, 128, false>(const DbW1&);
template void launch_db_w1<true, true, 64, false>(const DbW1&);
template void launch_db_w1<true, true, 128, false>(const DbW1&);
template void launch_db_w1<false, false, 0, false>(const DbW1&);
template void launch_db_w1<false, true, 0, false>(const DbW1&);
template void launch_db_w1<true, false, 0, false>(const DbW1&);
template void launch_db_w1<true, true, 0, false>(const DbW1&);
template void launch_db_w1<false, true, 256, false>(const DbW1&);
template void launch_db_w1<true, true, 256, false>(const DbW1&);
template void launch_db_w1<false, true, 256, true>(const DbW1&);
template void launch_db_w1<true, true, 256, true>(const DbW1&);
#endif

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
template<bool NT, bool BF, int Block>
void launch_bucket_w1(const BucketW1& args)
{
    const auto pv = unpack(args.plan);
    constexpr auto bm_tag = std::integral_constant<int, Block>{};
    constexpr int BM = decltype(bm_tag)::value;
    const dim3 g1(args.FF >> 7, args.grid_u);
    if (args.use_nblock_outer) {
        nemochonk_exl3_moe_w1_wmma_db_kernel<215, BM, NT, BF, EXL3_PF_TILE_M_128, false, true><<<g1, 256, 0, args.compute_stream>>>(
            args.d_x_rot_pf, pv, args.d_experts, args.d_a1_rot, args.L, args.FF, args.E, args.clamp_scale_pf);
    } else switch (args.w1_mode) {
        case 2:
            nemochonk_exl3_moe_w1_wmma_db_kernel<2, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, args.compute_stream>>>(
                args.d_x_rot_pf, pv, args.d_experts, args.d_a1_rot, args.L, args.FF, args.E, args.clamp_scale_pf);
            break;
        case 3:
            nemochonk_exl3_moe_w1_wmma_db_kernel<3, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, args.compute_stream>>>(
                args.d_x_rot_pf, pv, args.d_experts, args.d_a1_rot, args.L, args.FF, args.E, args.clamp_scale_pf);
            break;
        case 15:
            nemochonk_exl3_moe_w1_wmma_db_kernel<15, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, args.compute_stream>>>(
                args.d_x_rot_pf, pv, args.d_experts, args.d_a1_rot, args.L, args.FF, args.E, args.clamp_scale_pf);
            break;
        case 23:
            nemochonk_exl3_moe_w1_wmma_db_kernel<23, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, args.compute_stream>>>(
                args.d_x_rot_pf, pv, args.d_experts, args.d_a1_rot, args.L, args.FF, args.E, args.clamp_scale_pf);
            break;
        case 215:
            nemochonk_exl3_moe_w1_wmma_db_kernel<215, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, args.compute_stream>>>(
                args.d_x_rot_pf, pv, args.d_experts, args.d_a1_rot, args.L, args.FF, args.E, args.clamp_scale_pf);
            break;
        case 253:
            nemochonk_exl3_moe_w1_wmma_db_kernel<253, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, args.compute_stream>>>(
                args.d_x_rot_pf, pv, args.d_experts, args.d_a1_rot, args.L, args.FF, args.E, args.clamp_scale_pf);
            break;
        default:
            nemochonk_exl3_moe_w1_wmma_db_kernel<0, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, args.compute_stream>>>(
                args.d_x_rot_pf, pv, args.d_experts, args.d_a1_rot, args.L, args.FF, args.E, args.clamp_scale_pf);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template void launch_bucket_w1<false, false, 64>(const BucketW1&);
template void launch_bucket_w1<false, false, 128>(const BucketW1&);
template void launch_bucket_w1<false, true, 64>(const BucketW1&);
template void launch_bucket_w1<false, true, 128>(const BucketW1&);
template void launch_bucket_w1<true, false, 64>(const BucketW1&);
template void launch_bucket_w1<true, false, 128>(const BucketW1&);
template void launch_bucket_w1<true, true, 64>(const BucketW1&);
template void launch_bucket_w1<true, true, 128>(const BucketW1&);
#endif

} // namespace pool_detail
} // namespace hf::nemochonk
