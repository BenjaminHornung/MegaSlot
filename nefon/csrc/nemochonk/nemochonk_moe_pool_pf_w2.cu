#define NC_POOL_PREFILL 1
#include "nemochonk_moe_pool_internal.cuh"
#undef NC_POOL_PREFILL

namespace hf::nemochonk {
namespace {

// WMMA / Tensor-Core Grouped Split-K W2 Prefill Kernel (TILE_M = 64/128, MAX_NM in {1,2,4,8}, 8 warps x 1 N-tile = 128 cols)
template <int BITS_MODE, int MAX_NM = 4, bool NT = true, bool VARA2 = true, bool BIAS_FREE = false, int TILE_M_PARAM = EXL3_PF_TILE_M, bool NB_OUTER = false>
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_w2_wmma_prefill_kernel(
    const half* __restrict__ a1_rot_blk,             // [tp * FF] compact tile-blocked [u][kb][m][128]
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    float* __restrict__ partials,                    // [k_grid, tp, L]
    int FF, int L, int total_pairs, int E, int k_grid)
{
    static_assert(MAX_NM == 1 || MAX_NM == 2 || MAX_NM == 4 || MAX_NM == 8, "MAX_NM must be 1, 2, 4, or 8");
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int nt   = (blockIdx.x << 3) + warp;
    const int kp   = blockIdx.y;
    const int n_tiles = L >> 4;
    if (nt >= n_tiles) return;

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    __shared__ uint32_t s_w[8][2][16][12]; // 12,288 B/CTA (SW_SLOTS=2: 8 CTAs/WGP on 128 KiB WGP LDS)
#endif
    const int total_kb = FF >> 7;
    const int kb_per   = (total_kb + k_grid - 1) / k_grid;
    const int kb_start = kp * kb_per;
    const int kb_end   = min(total_kb, kb_start + kb_per);
    const int k_start  = kb_start << 3;
    const int k_end    = kb_end << 3;
    const int n_uniq   = *plan.num_uniq;

    auto run_tile = [&](int u_raw) {
    const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : (plan.uniq_start ? (*plan.uniq_start + u_raw) : u_raw);

    const int e    = plan.uniq_e[u];
    const int cnt  = plan.uniq_cnt[u];
    const int base = plan.uniq_base[u];
    if (e < 0 || e >= E || cnt <= 0) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w2_trellis) return;

    const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
    const half* tile_a1 = a1_rot_blk + static_cast<size_t>(base) * static_cast<size_t>(FF)
                        + static_cast<size_t>(kb_start) * static_cast<size_t>(cnt) * 128ULL;

    const int n_m16 = min(MAX_NM, (cnt + 15) >> 4); // 1..MAX_NM

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    const int wcol = lane & 15;
    const int whi  = lane >> 4;
    hf::wmma_fv8_t wacc[MAX_NM];
    float xsum_acc[MAX_NM];
#pragma unroll
    for (int mb = 0; mb < MAX_NM; ++mb) {
        wacc[mb] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        xsum_acc[mb] = 0.f;
    }
    bool bf_used = false;

    const half* x_base = tile_a1 + static_cast<size_t>(wcol) * 128ULL;
    const int last_row = ((n_m16 - 1) << 4) + wcol;
    const half* x_last = tile_a1 + static_cast<size_t>((last_row < cnt) ? last_row : 0) * 128ULL;

    auto run_b_nm = [&]<int B, int NM>() {
        constexpr bool USE_BF = BIAS_FREE && (B == 15 || B == 25 || B == 3);
        hf::wmma_fv8_t acc_tmp[NM];
        float xs_tmp[NM];
#pragma unroll
        for (int mb = 0; mb < NM; ++mb) { acc_tmp[mb] = wacc[mb]; xs_tmp[mb] = 0.f; }
        nc_exl3_hip_wmma16_tile_loop_1n<B, NM, NT, VARA2, 2, USE_BF, NB_OUTER>(
            trellis_u32, x_base, x_last, cnt, whi, n_tiles, nt, k_start, k_end, lane,
#if defined(NEFON_HIP_WMMA_GFX11)
            s_w[warp],
#endif
            acc_tmp, 0ULL, USE_BF ? xs_tmp : nullptr, FF >> 4);
#pragma unroll
        for (int mb = 0; mb < NM; ++mb) {
            wacc[mb] = acc_tmp[mb];
            if constexpr (USE_BF) xsum_acc[mb] = xs_tmp[mb];
        }
        if constexpr (USE_BF) bf_used = true;
    };
    auto run_b = [&]<int B>() {
        if constexpr (MAX_NM == 1) {
            run_b_nm.template operator()<B, 1>();
        } else if constexpr (MAX_NM == 2) {
            if (n_m16 == 1) run_b_nm.template operator()<B, 1>();
            else            run_b_nm.template operator()<B, 2>();
        } else if constexpr (MAX_NM == 4) {
            if (n_m16 == 1)      run_b_nm.template operator()<B, 1>();
            else if (n_m16 == 2) run_b_nm.template operator()<B, 2>();
            else if (n_m16 == 3) run_b_nm.template operator()<B, 3>();
            else                 run_b_nm.template operator()<B, 4>();
        } else {
            switch (n_m16) {
                case 1: run_b_nm.template operator()<B, 1>(); break;
                case 2: run_b_nm.template operator()<B, 2>(); break;
                case 3: run_b_nm.template operator()<B, 3>(); break;
                case 4: run_b_nm.template operator()<B, 4>(); break;
                case 5: run_b_nm.template operator()<B, 5>(); break;
                case 6: run_b_nm.template operator()<B, 6>(); break;
                case 7: run_b_nm.template operator()<B, 7>(); break;
                default: run_b_nm.template operator()<B, 8>(); break;
            }
        }
    };

    if (k_start < k_end) {
        if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
        else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
        else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
        else if constexpr (BITS_MODE == 23) {
            if (ex.w2_bits == 2)      run_b.template operator()<2>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w2_bits == 2)       run_b.template operator()<2>();
            else if (ex.w2_bits == 15) run_b.template operator()<15>();
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w2_bits == 25)     run_b.template operator()<25>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else {
            switch (ex.w2_bits) {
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
    }
    for (int mb = 0; mb < n_m16; ++mb) {
        const int m = (mb << 4) + wcol;
        if (m < cnt) {
            const int pair_w = plan.uniq_pairs[u * TILE_M_PARAM + m];
            float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair_w)) * static_cast<size_t>(L) + (nt << 4);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float val = bf_used
                    ? fmaf(xsum_acc[mb], NC_EXL3_CENTERED_BIAS_PRE_WHT, wacc[mb][j] * hf::EXL3_MUL1_KINV_F32)
                    : wacc[mb][j];
                dst[hf::wmma_acc_row(j, whi)] = val;
            }
        }
    }
#else
    constexpr int MAX_NM8 = MAX_NM * 2;
    const int n_m8 = min(MAX_NM8, (cnt + 7) >> 3);
    float d0[MAX_NM8] = {}, d1[MAX_NM8] = {}, d2[MAX_NM8] = {}, d3[MAX_NM8] = {};
    auto run_b_nm = [&]<int B, int NM8>() {
        float t0[NM8] = {}, t1[NM8] = {}, t2[NM8] = {}, t3[NM8] = {};
        nc_exl3_cuda_mma16_tile_loop_1n<B, NM8, NT, VARA2>(
            trellis_u32, tile_a1, cnt, n_tiles, nt, k_start, k_end, lane, t0, t1, t2, t3);
#pragma unroll
        for (int mb = 0; mb < NM8; ++mb) { d0[mb] = t0[mb]; d1[mb] = t1[mb]; d2[mb] = t2[mb]; d3[mb] = t3[mb]; }
    };
    auto run_b = [&]<int B>() {
        if constexpr (MAX_NM == 1) {
            if (n_m8 == 1) run_b_nm.template operator()<B, 1>();
            else           run_b_nm.template operator()<B, 2>();
        } else if constexpr (MAX_NM == 2) {
            switch (n_m8) {
                case 1: run_b_nm.template operator()<B, 1>(); break;
                case 2: run_b_nm.template operator()<B, 2>(); break;
                case 3: run_b_nm.template operator()<B, 3>(); break;
                default: run_b_nm.template operator()<B, 4>(); break;
            }
        } else {
            switch (n_m8) {
                case 1: run_b_nm.template operator()<B, 1>(); break;
                case 2: run_b_nm.template operator()<B, 2>(); break;
                case 3: run_b_nm.template operator()<B, 3>(); break;
                case 4: run_b_nm.template operator()<B, 4>(); break;
                case 5: run_b_nm.template operator()<B, 5>(); break;
                case 6: run_b_nm.template operator()<B, 6>(); break;
                case 7: run_b_nm.template operator()<B, 7>(); break;
                default: run_b_nm.template operator()<B, 8>(); break;
            }
        }
    };
    if (k_start < k_end) {
        if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
        else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
        else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
        else if constexpr (BITS_MODE == 23) {
            if (ex.w2_bits == 2)      run_b.template operator()<2>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w2_bits == 2)       run_b.template operator()<2>();
            else if (ex.w2_bits == 15) run_b.template operator()<15>();
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w2_bits == 25)     run_b.template operator()<25>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else {
            switch (ex.w2_bits) {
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
    }
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    for (int mb = 0; mb < n_m8; ++mb) {
        const int r0 = mb * 8 + m0;
        const int r1 = mb * 8 + m1;
        if (r0 < cnt) {
            const int pm = plan.uniq_pairs[u * TILE_M_PARAM + r0];
            float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pm)) * static_cast<size_t>(L) + (nt << 4);
            dst[group_id] = d0[mb]; dst[group_id + 8] = d2[mb];
        }
        if (r1 < cnt) {
            const int pm = plan.uniq_pairs[u * TILE_M_PARAM + r1];
            float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pm)) * static_cast<size_t>(L) + (nt << 4);
            dst[group_id] = d1[mb]; dst[group_id + 8] = d3[mb];
        }
    }
#endif
    };

    // Grid-stride over plan entries (matches prerot_x and w1/w2_wmma_db_kernel).
    for (int u_raw = blockIdx.z; u_raw < n_uniq; u_raw += gridDim.z) {
        run_tile(u_raw);
    }
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))

template <int BITS_MODE, int BM, bool NT, bool BIAS_FREE, int TILE_M_PARAM, int BMX, bool STRIP_BAL, bool NB_OUTER = false>
__device__ __forceinline__ void nc_exl3_moe_w2_wmma_db_tile(
    Exl3MoeDbSmem<BMX>& smem,
    int u_raw,
    const half* __restrict__ a1_rot_blk,
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int FF, int L, int total_pairs, int E, int k_grid,
    int out_mode, const float* __restrict__ topk_w, int K)
{
    constexpr int BM_TILES = Exl3MoeDbGeom<BMX>::BLOCKS;
    const bool post_svh = (out_mode != EXL3_W2_OUT_F32);
    const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : (plan.uniq_start ? (*plan.uniq_start + u_raw) : u_raw);

    const int e    = plan.uniq_e[u];
    const int cnt  = plan.uniq_cnt[u];
    const int base = plan.uniq_base[u];
    if (e < 0 || e >= E || cnt <= 0) return;
    // BM=256 entries are the first of two adjacent plan tiles of one expert.
    const int cnt1  = (BMX == 256) ? plan.uniq_cnt[u + 1] : 0;
    const int base1 = (BMX == 256) ? plan.uniq_base[u + 1] : base;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w2_trellis || (post_svh && !ex.w2_svh)) return;

    int nb      = blockIdx.x;
    int n_tiles = L >> 4;
    const int kp = blockIdx.y;
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : "+s"(nb), "+s"(n_tiles)); // same reason as tid_opaque: per-width strides
#endif
    const int bn = nb << 7;
    if ((nb << 3) >= n_tiles) return;

    const int total_kb = FF >> 7;
    const int kb_per   = (total_kb + k_grid - 1) / k_grid;
    const int kb_start = kp * kb_per;
    const int kb_end   = min(total_kb, kb_start + kb_per);
    if (kb_start >= kb_end) return;

    // Opaque per entry: otherwise LICM hoists the lane decode tables of every bit width out of the
    // caller's grid-stride loop and keeps them all live across the K-loops (+30..60 VGPRs).
    int tid_opaque = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : "+v"(tid_opaque));
#endif
    const int tid     = tid_opaque & (Exl3MoeDbGeom<BMX>::WARPS * 32 - 1);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
    auto tile_a1 = [&](int b0, int c) -> const half* {
        return a1_rot_blk + static_cast<size_t>(b0) * static_cast<size_t>(FF)
             + static_cast<size_t>(kb_start) * static_cast<size_t>(c) * 128ULL;
    };
    const Exl3MoeDbRows<BMX> rows = nc_exl3_db_rows<BMX>(tile_a1(base, cnt), cnt, tile_a1(base1, cnt1), cnt1);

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
                    rows64, trellis_u32, n_tiles, nb << 3, kb_start, kb_end,
                    tid, warp_id, lane_id, smem.gemm64.A, smem.gemm64.B, wacc, a_sum, total_kb << 3);
                if constexpr (USE_BF) bf_used = true;
                return;
            }
        }
        nc_exl3_moe_db_gemm_core<B, BMX, NT, USE_BF, STRIP_BAL, NB_OUTER>(
            rows, trellis_u32, n_tiles, nb << 3, kb_start, kb_end,
            tid, warp_id, lane_id, smem.gemm.A, smem.gemm.B, wacc, a_sum, total_kb << 3);
        if constexpr (USE_BF) bf_used = true;
    };

    if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
    else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
    else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
    else if constexpr (BITS_MODE == 23) {
        if (ex.w2_bits == 2)      run_b.template operator()<2>();
        else if (ex.w2_bits == 3) run_b.template operator()<3>();
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w2_bits == 2)       run_b.template operator()<2>();
        else if (ex.w2_bits == 15) run_b.template operator()<15>();
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w2_bits == 25)     run_b.template operator()<25>();
        else if (ex.w2_bits == 3) run_b.template operator()<3>();
    } else {
        switch (ex.w2_bits) {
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
    // post_svh: finish WHT-128 + w2_svh here so the output is the final per-pair value (as the
    // dense prefill kernel does). FP16 rounding before the WHT would quantize against the bias term.
    float sf0 = 0.0f, sf1 = 0.0f, sf2 = 0.0f, sf3 = 0.0f, col0_bias_sv = 0.0f;
    if (post_svh) {
        const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_svh + bn + col4));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float kinv = bf_used ? hf::EXL3_MUL1_KINV_F32 : 1.0f;
        sf0 = __low2float(s0) * kinv; sf1 = __high2float(s0) * kinv;
        sf2 = __low2float(s1) * kinv; sf3 = __high2float(s1) * kinv;
        if (bf_used && lane_id == 0) col0_bias_sv = NC_EXL3_CENTERED_BIAS_POST_WHT_COL0 * __low2float(s0);
    }
    const size_t kp_base_off = static_cast<size_t>(kp) * static_cast<size_t>(total_pairs);
    // Lane rr holds the pair index (and its routing weight) of this warp's row warp_id * 8 + rr.
    int   pair_l[BM_TILES];
    float wt_l[BM_TILES];
#pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        const int row = warp_id * 8 + (lane_id & 7);
        const int slot = (BMX == 256) ? ((u + mi) * TILE_M_PARAM + row) : (u * TILE_M_PARAM + mi * 64 + row);
        const bool ok = (row < rows.n[mi]);
        pair_l[mi] = ok ? plan.uniq_pairs[slot] : 0;
        wt_l[mi]   = (ok && out_mode == EXL3_W2_OUT_ATOMIC_Y) ? topk_w[pair_l[mi]] : 0.0f;
    }

    nc_exl3_db_epilogue<BMX, STRIP_BAL>(smem.ep, wacc, rows, warp_id, lane_id,
        [&](int mi, int /*row*/, int rr, float4 f) {
            const int pair_w = nc_exl3_readlane(pair_l[mi], rr);
            const float row_xsum = bf_used ? nc_exl3_readlane(a_sum[mi], rr << 2) : 0.0f;
            const size_t dst_off = (kp_base_off + static_cast<size_t>(pair_w)) * static_cast<size_t>(L) + bn + col4;
            if (!post_svh) {
                if (bf_used) {
                    f.x = fmaf(row_xsum, NC_EXL3_CENTERED_BIAS_PRE_WHT, f.x * hf::EXL3_MUL1_KINV_F32);
                    f.y = fmaf(row_xsum, NC_EXL3_CENTERED_BIAS_PRE_WHT, f.y * hf::EXL3_MUL1_KINV_F32);
                    f.z = fmaf(row_xsum, NC_EXL3_CENTERED_BIAS_PRE_WHT, f.z * hf::EXL3_MUL1_KINV_F32);
                    f.w = fmaf(row_xsum, NC_EXL3_CENTERED_BIAS_PRE_WHT, f.w * hf::EXL3_MUL1_KINV_F32);
                }
                *reinterpret_cast<float4*>(partials + dst_off) = f;
                return;
            }
            hf::wht128_warp_f32(f.x, f.y, f.z, f.w, lane_id);
            f.x *= sf0; f.y *= sf1; f.z *= sf2; f.w *= sf3;
            if (bf_used) f.x = fmaf(row_xsum, col0_bias_sv, f.x);
            if (out_mode == EXL3_W2_OUT_ATOMIC_Y) {
                const float wt = nc_exl3_readlane(wt_l[mi], rr);
                float* y = partials + static_cast<size_t>(pair_w / K) * static_cast<size_t>(L) + bn + col4;
                nc_exl3_atomic_add_vram(y + 0, f.x * wt);
                nc_exl3_atomic_add_vram(y + 1, f.y * wt);
                nc_exl3_atomic_add_vram(y + 2, f.z * wt);
                nc_exl3_atomic_add_vram(y + 3, f.w * wt);
                return;
            }
            const half2 o[2] = {__floats2half2_rn(f.x, f.y), __floats2half2_rn(f.z, f.w)};
            const uint64_t ov = __builtin_bit_cast(uint64_t, o);
            uint64_t* dst = reinterpret_cast<uint64_t*>(reinterpret_cast<half*>(partials) + dst_off);
#if defined(__HIP_DEVICE_COMPILE__)
            if (out_mode == EXL3_W2_OUT_F16_NT) {
                // The empty asm keeps LLVM from merging this with the plain store below, which
                // silently drops the non-temporal hint.
                __asm__ volatile("" ::: "memory");
                __builtin_nontemporal_store(ov, dst);
                __asm__ volatile("" ::: "memory");
                return;
            }
#endif
            *dst = ov;
        });
}

template <int BITS_MODE, int BM, bool NT = true, bool BIAS_FREE = true, int TILE_M_PARAM = EXL3_PF_TILE_M_128,
          bool STRIP_BAL = false, bool NB_OUTER = false>
__global__ __launch_bounds__((BM == 256) ? 512 : 256)
void nemochonk_exl3_moe_w2_wmma_db_kernel(
    const half* __restrict__ a1_rot_blk,
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials, // y_out [M, L] when out_mode == EXL3_W2_OUT_ATOMIC_Y
    int FF, int L, int total_pairs, int E, int k_grid,
    int out_mode = EXL3_W2_OUT_F32,
    const float* __restrict__ topk_w = nullptr, int K = 1)
{
    static_assert(BM == 0 || BM == 64 || BM == 128 || BM == 256, "BM must be 0 (per-tile 64/128), 64, 128 or 256");
    static_assert(!STRIP_BAL || BM == 0 || BM == 256, "strip balancing is wired for BM=0 and BM=256 kernels");
    constexpr int BMX = (BM == 0) ? 128 : BM;
    __shared__ Exl3MoeDbSmem<BMX> smem;
    const int n_uniq = *plan.num_uniq;
    for (int u_raw = blockIdx.z; u_raw < n_uniq; u_raw += gridDim.z) {
        nc_exl3_moe_w2_wmma_db_tile<BITS_MODE, BM, NT, BIAS_FREE, TILE_M_PARAM, BMX, STRIP_BAL, NB_OUTER>(
            smem, u_raw, a1_rot_blk, plan, experts, partials, FF, L, total_pairs, E, k_grid,
            out_mode, topk_w, K);
        // The next entry reuses smem.gemm, which aliases the epilogue rows just read.
        if (u_raw + static_cast<int>(gridDim.z) < n_uniq) nc_cta_lds_barrier();
    }
}
#endif

} // namespace

namespace pool_detail {

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
template<bool NT, bool BF, int Block>
void launch_db_w2(const DbW2& args)
{
    const auto pv = unpack(args.plan);
    constexpr auto bm_tag = std::integral_constant<int, Block>{};
    auto launch = [&]<bool NB = false>(auto bits_tag, auto bm) {
        constexpr int BITS = decltype(bits_tag)::value;
        constexpr int BM   = decltype(bm)::value;
        if constexpr ((BM == 0 || BM == 256) && BF) {
            if (args.use_strip_bal) {
                nemochonk_exl3_moe_w2_wmma_db_kernel<BITS, BM, NT, BF, EXL3_PF_TILE_M_128, true, NB><<<dim3(args.L >> 7, args.k_grid2, args.grid_u), (BM == 256) ? 512 : 256, 0, args.compute_stream>>>(
                    args.d_a1_rot_grp, pv, args.d_experts, args.d_w2_dst, args.FF, args.L, args.tp, args.E, args.k_grid2, args.w2_out, args.w_slice, args.K);
                return;
            }
        }
        nemochonk_exl3_moe_w2_wmma_db_kernel<BITS, BM, NT, BF, EXL3_PF_TILE_M_128, false, NB><<<dim3(args.L >> 7, args.k_grid2, args.grid_u), (BM == 256) ? 512 : 256, 0, args.compute_stream>>>(
            args.d_a1_rot_grp, pv, args.d_experts, args.d_w2_dst, args.FF, args.L, args.tp, args.E, args.k_grid2, args.w2_out, args.w_slice, args.K);
    };
    if (args.use_nblock_outer) launch.template operator()<true>(std::integral_constant<int, 215>{}, bm_tag);
    else with_bits(args.w2_mode, bm_tag, launch);
}

template void launch_db_w2<false, false, 64>(const DbW2&);
template void launch_db_w2<false, false, 128>(const DbW2&);
template void launch_db_w2<false, true, 64>(const DbW2&);
template void launch_db_w2<false, true, 128>(const DbW2&);
template void launch_db_w2<true, false, 64>(const DbW2&);
template void launch_db_w2<true, false, 128>(const DbW2&);
template void launch_db_w2<true, true, 64>(const DbW2&);
template void launch_db_w2<true, true, 128>(const DbW2&);
template void launch_db_w2<false, false, 0>(const DbW2&);
template void launch_db_w2<false, true, 0>(const DbW2&);
template void launch_db_w2<true, false, 0>(const DbW2&);
template void launch_db_w2<true, true, 0>(const DbW2&);
template void launch_db_w2<false, true, 256>(const DbW2&);
template void launch_db_w2<true, true, 256>(const DbW2&);
#endif

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
template<bool NT, bool BF, int Block>
void launch_bucket_w2(const BucketW2& args)
{
    const auto pv = unpack(args.plan);
    constexpr auto bm_tag = std::integral_constant<int, Block>{};
    constexpr int BM = decltype(bm_tag)::value;
    const dim3 g2(args.L >> 7, args.k_grid2, args.grid_u);
    if (args.use_nblock_outer) {
        nemochonk_exl3_moe_w2_wmma_db_kernel<215, BM, NT, BF, EXL3_PF_TILE_M_128, false, true><<<g2, 256, 0, args.compute_stream>>>(
            args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
    } else switch (args.w2_mode) {
        case 2:
            nemochonk_exl3_moe_w2_wmma_db_kernel<2, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 3:
            nemochonk_exl3_moe_w2_wmma_db_kernel<3, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 15:
            nemochonk_exl3_moe_w2_wmma_db_kernel<15, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 23:
            nemochonk_exl3_moe_w2_wmma_db_kernel<23, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 215:
            nemochonk_exl3_moe_w2_wmma_db_kernel<215, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 253:
            nemochonk_exl3_moe_w2_wmma_db_kernel<253, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        default:
            nemochonk_exl3_moe_w2_wmma_db_kernel<0, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template void launch_bucket_w2<false, false, 64>(const BucketW2&);
template void launch_bucket_w2<false, false, 128>(const BucketW2&);
template void launch_bucket_w2<false, true, 64>(const BucketW2&);
template void launch_bucket_w2<false, true, 128>(const BucketW2&);
template void launch_bucket_w2<true, false, 64>(const BucketW2&);
template void launch_bucket_w2<true, false, 128>(const BucketW2&);
template void launch_bucket_w2<true, true, 64>(const BucketW2&);
template void launch_bucket_w2<true, true, 128>(const BucketW2&);
#endif

template<bool NT, bool VARA2, bool BF, int MNM, int TM>
void launch_prefill_w2(const PrefillW2& args)
{
    const auto pv = unpack(args.plan);
    const dim3 g2(args.L >> 7, args.k_grid2, args.grid_u);
    if (args.use_nblock_outer) {
        nemochonk_exl3_moe_w2_wmma_prefill_kernel<215, MNM, NT, VARA2, BF, TM, true><<<g2, 256, 0, args.compute_stream>>>(
            args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
    } else switch (args.w2_mode) {
        case 2:
            nemochonk_exl3_moe_w2_wmma_prefill_kernel<2, MNM, NT, VARA2, BF, TM><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 3:
            nemochonk_exl3_moe_w2_wmma_prefill_kernel<3, MNM, NT, true, BF, TM><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 15:
            nemochonk_exl3_moe_w2_wmma_prefill_kernel<15, MNM, NT, true, BF, TM><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 23:
            nemochonk_exl3_moe_w2_wmma_prefill_kernel<23, MNM, NT, VARA2, BF, TM><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 215:
            nemochonk_exl3_moe_w2_wmma_prefill_kernel<215, MNM, NT, VARA2, BF, TM><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 253:
            nemochonk_exl3_moe_w2_wmma_prefill_kernel<253, MNM, NT, true, BF, TM><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        default:
            nemochonk_exl3_moe_w2_wmma_prefill_kernel<0, MNM, NT, true, BF, TM><<<g2, 256, 0, args.compute_stream>>>(
                args.d_a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template void launch_prefill_w2<false, false, false, 1, 64>(const PrefillW2&);
template void launch_prefill_w2<false, false, false, 2, 64>(const PrefillW2&);
template void launch_prefill_w2<false, false, false, 4, 64>(const PrefillW2&);
template void launch_prefill_w2<false, false, false, 1, 128>(const PrefillW2&);
template void launch_prefill_w2<false, false, false, 2, 128>(const PrefillW2&);
template void launch_prefill_w2<false, false, true, 1, 64>(const PrefillW2&);
template void launch_prefill_w2<false, false, true, 2, 64>(const PrefillW2&);
template void launch_prefill_w2<false, false, true, 4, 64>(const PrefillW2&);
template void launch_prefill_w2<false, false, true, 1, 128>(const PrefillW2&);
template void launch_prefill_w2<false, false, true, 2, 128>(const PrefillW2&);
template void launch_prefill_w2<false, true, false, 1, 64>(const PrefillW2&);
template void launch_prefill_w2<false, true, false, 2, 64>(const PrefillW2&);
template void launch_prefill_w2<false, true, false, 4, 64>(const PrefillW2&);
template void launch_prefill_w2<false, true, false, 1, 128>(const PrefillW2&);
template void launch_prefill_w2<false, true, false, 2, 128>(const PrefillW2&);
template void launch_prefill_w2<false, true, true, 1, 64>(const PrefillW2&);
template void launch_prefill_w2<false, true, true, 2, 64>(const PrefillW2&);
template void launch_prefill_w2<false, true, true, 4, 64>(const PrefillW2&);
template void launch_prefill_w2<false, true, true, 1, 128>(const PrefillW2&);
template void launch_prefill_w2<false, true, true, 2, 128>(const PrefillW2&);
template void launch_prefill_w2<true, false, false, 1, 64>(const PrefillW2&);
template void launch_prefill_w2<true, false, false, 2, 64>(const PrefillW2&);
template void launch_prefill_w2<true, false, false, 4, 64>(const PrefillW2&);
template void launch_prefill_w2<true, false, false, 1, 128>(const PrefillW2&);
template void launch_prefill_w2<true, false, false, 2, 128>(const PrefillW2&);
template void launch_prefill_w2<true, false, true, 1, 64>(const PrefillW2&);
template void launch_prefill_w2<true, false, true, 2, 64>(const PrefillW2&);
template void launch_prefill_w2<true, false, true, 4, 64>(const PrefillW2&);
template void launch_prefill_w2<true, false, true, 1, 128>(const PrefillW2&);
template void launch_prefill_w2<true, false, true, 2, 128>(const PrefillW2&);
template void launch_prefill_w2<true, true, false, 1, 64>(const PrefillW2&);
template void launch_prefill_w2<true, true, false, 2, 64>(const PrefillW2&);
template void launch_prefill_w2<true, true, false, 4, 64>(const PrefillW2&);
template void launch_prefill_w2<true, true, false, 1, 128>(const PrefillW2&);
template void launch_prefill_w2<true, true, false, 2, 128>(const PrefillW2&);
template void launch_prefill_w2<true, true, true, 1, 64>(const PrefillW2&);
template void launch_prefill_w2<true, true, true, 2, 64>(const PrefillW2&);
template void launch_prefill_w2<true, true, true, 4, 64>(const PrefillW2&);
template void launch_prefill_w2<true, true, true, 1, 128>(const PrefillW2&);
template void launch_prefill_w2<true, true, true, 2, 128>(const PrefillW2&);

} // namespace pool_detail
} // namespace hf::nemochonk
