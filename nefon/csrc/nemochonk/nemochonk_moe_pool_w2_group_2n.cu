#include "nemochonk_moe_pool_internal.cuh"

namespace hf::nemochonk {
namespace {

template <int BITS_MODE, int MAX_M, bool NT = false, bool FUSED_REDUCE = false, bool VARA2 = true,
          bool BIAS_FREE = false, bool NB_OUTER = false, bool TUNED = false, bool ALL_LDS = false>
__global__ __launch_bounds__(128, (TUNED && MAX_M <= 4) ? 16 : 1)
void nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel(
    const half* __restrict__ a1_rot,                 // [total_pairs, FF]
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    float* __restrict__ partials,                    // [k_grid, total_pairs, L]
    int FF, int L, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    bool use_a1_lds = false,
    bool x_prefetch = false,
    const int32_t* __restrict__ other_num_uniq = nullptr,
    int other_arr_mult = 0,
    bool persistent = false)
{
    static_assert(!BIAS_FREE || BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215,
                  "BIAS_FREE requires uniform mul1 bits mode {2, 15, 215}");
    extern __shared__ uint4 s_w2_smem_u4[];

    const int num_u = *plan.num_uniq;
    int total_arr_fused = 0;
    if constexpr (FUSED_REDUCE && BITS_MODE == 0) {
        const int n_other = other_num_uniq ? *other_num_uniq : 0;
        if (num_u <= 0) {
            // Preserve !add_to_y zero-output contract when every slot is sentinel -1 (e.g. CG-ASS all-dead step).
            if (!add_to_y && n_other <= 0 && blockIdx.y == 0 && blockIdx.z == 0) {
                const int col = (blockIdx.x << 7) + threadIdx.x;
                if (col < L) {
                    for (int m = 0; m < M_out; ++m) {
                        y_out_f32[static_cast<size_t>(m) * static_cast<size_t>(L) + col] = 0.0f;
                    }
                }
            }
            return;
        }
        // Hoist total_arr_fused above the main loop for generic BITS_MODE=0 so other_num_uniq (2 SGPRs)
        // and other_arr_mult (1 SGPR) die before the 10-way switch, eliminating SGPR spills.
        total_arr_fused = (num_u + n_other * other_arr_mult) * k_grid;
    } else if (num_u <= 0) {
        if constexpr (FUSED_REDUCE) {
            const int n_other = other_num_uniq ? *other_num_uniq : 0;
            // Preserve !add_to_y zero-output contract when every slot is sentinel -1 (e.g. CG-ASS all-dead step).
            if (!add_to_y && n_other <= 0 && blockIdx.y == 0 && blockIdx.z == 0) {
                const int col = (blockIdx.x << 7) + threadIdx.x;
                if (col < L) {
                    for (int m = 0; m < M_out; ++m) {
                        y_out_f32[static_cast<size_t>(m) * static_cast<size_t>(L) + col] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb   = blockIdx.x;
    const int nt0  = (nb << 3) + (warp << 1);
    int n_tiles = L >> 4;
    const int total_kt = FF >> 4;
    const int kt_per   = NB_OUTER ? ((((total_kt >> 3) + k_grid - 1) / k_grid) << 3)
                                  : ((total_kt + k_grid - 1) / k_grid);

    const int total_uk = persistent ? (num_u * k_grid) : 1;
    const int start_uk = persistent ? static_cast<int>(blockIdx.y) : 0;
    const int step_uk  = persistent ? static_cast<int>(gridDim.y) : 1;
    int my_arr = 0;
    for (int uk = start_uk; uk < total_uk; uk += step_uk) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1100__)
        // Keep per-bit trellis strides local to this tile instead of live across the 10-way dispatch.
        if constexpr (BITS_MODE == 0 && FUSED_REDUCE)
            asm volatile("" : "+s"(n_tiles));
#endif
        int uk_eff = uk;
        if constexpr (ALL_LDS || (TUNED && (BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215))) {
            if (persistent && plan.uniq_idx != nullptr) {
                // Snake pairing on odd wraparound passes pairs heavy cnt==4 front CTAs with lightest cnt==1 tails.
                const int pass_idx = uk / step_uk;
                if (pass_idx & 1) {
                    const int base_pass = pass_idx * step_uk;
                    const int pass_end  = min(base_pass + step_uk, total_uk);
                    uk_eff = (pass_end - 1) - (uk - base_pass);
                }
            }
        }
        const int kp    = persistent ? (uk_eff % k_grid) : static_cast<int>(blockIdx.y);
        const int u_raw = persistent ? (uk_eff / k_grid) : static_cast<int>(blockIdx.z);
        if (!persistent && u_raw >= num_u) return;
        ++my_arr;
        const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : u_raw;

        const int e   = plan.uniq_e[u];
        const int cnt = plan.uniq_cnt[u];
        const bool valid_exp = (e >= 0 && e < E && cnt > 0 && experts[e].w2_trellis != nullptr);
        const int k_start  = kp * kt_per;
        const int k_end    = min(total_kt, k_start + kt_per);
        bool did_a1_lds = false;

        if (valid_exp && k_start < k_end) {
            const Exl3MoeExpertDev& ex = experts[e];
            int32_t pair_ids_buf[(!TUNED && MAX_M <= 4) ? MAX_M : 1];
            const int32_t* u_pairs = plan.uniq_pairs + u * EXL3_GRP_MAX_M;
            if constexpr (!TUNED && MAX_M <= 4) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    pair_ids_buf[m] = (m < cnt) ? u_pairs[m] : 0;
                }
            }
            const int32_t* pids = (!TUNED && MAX_M <= 4) ? pair_ids_buf : u_pairs;

            const uint32_t* a1_u32 = reinterpret_cast<const uint32_t*>(a1_rot);
            uint32_t* s_a1_u32 = reinterpret_cast<uint32_t*>(s_w2_smem_u4);
            const int slice_u32 = (k_end - k_start) << 3;
            const bool do_a1_lds = ALL_LDS ? true : (use_a1_lds && (cnt > 1));
            did_a1_lds = do_a1_lds;

            const uint32_t* trellis_u32 = (nt0 + 1 < n_tiles)
                ? nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis))
                : nullptr;
            uint32_t pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u;
            if constexpr (ALL_LDS) {
                // Stage hot-L2 a1_rot BEFORE trellis prefetch so ds_store_b128 never waits on GDDR6 vmcnt!
                nc_exl3_stage_a1_lds_tuned(s_a1_u32, a1_u32, pids, cnt, FF >> 1, k_start << 3, slice_u32);
            }
            if constexpr (TUNED && !NB_OUTER && (BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215)) {
                if (trellis_u32 != nullptr) {
                    const int n_kt_p = k_end - k_start;
                    if (BITS_MODE == 2 || ex.w2_bits == 2) {
                        constexpr size_t T2 = static_cast<size_t>(hf::exl3_tile_u32(2));
                        const uint32_t* wp0 = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) * T2;
                        if constexpr (ALL_LDS) {
                            nc_exl3_prefetch4_pair_2n_v2<2, NT>(wp0, static_cast<size_t>(n_tiles) * T2, n_kt_p, lane,
                                                                pre0, pre1, pre2, pre3);
                        } else {
                            nc_exl3_prefetch2_pair_2n<2, NT>(wp0, static_cast<size_t>(n_tiles) * T2, n_kt_p, lane,
                                                             pre0, pre1);
                        }
                    } else if (BITS_MODE == 15 || ex.w2_bits == 15) {
                        constexpr size_t T15 = static_cast<size_t>(hf::exl3_tile_u32(15));
                        const uint32_t* wp0 = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) * T15;
                        if constexpr (ALL_LDS) {
                            nc_exl3_prefetch4_pair_2n_v2<15, NT>(wp0, static_cast<size_t>(n_tiles) * T15, n_kt_p, lane,
                                                                 pre0, pre1, pre2, pre3);
                        } else {
                            nc_exl3_prefetch2_pair_2n<15, NT>(wp0, static_cast<size_t>(n_tiles) * T15, n_kt_p, lane,
                                                              pre0, pre1);
                        }
                    }
                }
            }
            if constexpr (ALL_LDS) {
                __syncthreads();
            } else if (do_a1_lds) {
                nc_exl3_stage_a1_lds(s_a1_u32, a1_u32, pids, cnt, FF >> 1, k_start << 3, slice_u32);
                __syncthreads();
            }

        if (nt0 + 1 < n_tiles) {
            float acc0_0[MAX_M], acc1_0[MAX_M], acc0_1[MAX_M], acc1_1[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                acc0_0[m] = 0.0f; acc1_0[m] = 0.0f;
                acc0_1[m] = 0.0f; acc1_1[m] = 0.0f;
            }

            if constexpr (TUNED && !NB_OUTER && (BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215)) {
                auto run_tuned_b = [&]<int B, bool LDS>() {
                    constexpr bool BF = BIAS_FREE && (B == 2 || B == 15);
                    const uint32_t* src_u32 = LDS ? s_a1_u32 : a1_u32;
                    if constexpr (ALL_LDS) {
                        if (cnt == 1) {
                            // Preserve Wave-64 / T-A13 containment: cnt==1 W2 stays BIAS_FREE=false;
                            // reads a1_rot from LDS (s_a1_u32) to eliminate vmcnt(0) pipeline drains!
                            nc_exl3_splitk_tile_loop_2n_v2<B, 1, NT, true, false, true, 4, false, true, false>(
                                trellis_u32, s_a1_u32, pids, 1, FF, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1, pre2, pre3);
                        } else if (cnt == 2) {
                            nc_exl3_splitk_tile_loop_2n_v2<B, 2, NT, true, BF, true, 4, false, true, false>(
                                trellis_u32, s_a1_u32, pids, 2, FF, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1, pre2, pre3);
                        } else if constexpr (MAX_M >= 3) {
                            if (cnt == 3) {
                                nc_exl3_splitk_tile_loop_2n_v2<B, 3, NT, true, BF, true, 4, false, false, false>(
                                    trellis_u32, s_a1_u32, pids, 3, FF, n_tiles, nt0, k_start, k_end, lane,
                                    acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1, pre2, pre3);
                            } else if constexpr (MAX_M >= 4) {
                                if (cnt == 4) {
                                    nc_exl3_splitk_tile_loop_2n_v2<B, 4, NT, true, BF, true, 4, false, false, false>(
                                        trellis_u32, s_a1_u32, pids, 4, FF, n_tiles, nt0, k_start, k_end, lane,
                                        acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1, pre2, pre3);
                                } else if constexpr (MAX_M > 4) {
                                    nc_exl3_splitk_tile_loop_2n_v2<B, MAX_M, NT, true, BF, true, 4, false, false, false>(
                                        trellis_u32, s_a1_u32, pids, cnt, FF, n_tiles, nt0, k_start, k_end, lane,
                                        acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1, pre2, pre3);
                                }
                            }
                        }
                    } else {
                        if (cnt == 1) {
                            // Preserve Wave-64 / T-A13 containment: cnt==1 W2 stays BIAS_FREE=false.
                            nc_exl3_splitk_tile_loop_2n_tuned<B, 1, NT, false, false, true, 2>(
                                trellis_u32, a1_u32, pids, 1, FF, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                        } else if (cnt == 2) {
                            nc_exl3_splitk_tile_loop_2n_tuned<B, 2, NT, LDS, BF, true, 2>(
                                trellis_u32, src_u32, pids, 2, FF, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                        } else if constexpr (MAX_M >= 3) {
                            if (cnt == 3) {
                                nc_exl3_splitk_tile_loop_2n_tuned<B, 3, NT, LDS, BF, true, 2>(
                                    trellis_u32, src_u32, pids, 3, FF, n_tiles, nt0, k_start, k_end, lane,
                                    acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                            } else if constexpr (MAX_M >= 4) {
                                if (cnt == 4) {
                                    nc_exl3_splitk_tile_loop_2n_tuned<B, 4, NT, LDS, BF, true, 2>(
                                        trellis_u32, src_u32, pids, 4, FF, n_tiles, nt0, k_start, k_end, lane,
                                        acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                                } else if constexpr (MAX_M > 4) {
                                    nc_exl3_splitk_tile_loop_2n_tuned<B, MAX_M, NT, LDS, BF, true, 2>(
                                        trellis_u32, src_u32, pids, cnt, FF, n_tiles, nt0, k_start, k_end, lane,
                                        acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                                }
                            }
                        }
                    }
                };
                auto dispatch_tuned_lds = [&]<bool LDS>() {
                    if constexpr (BITS_MODE == 2)       run_tuned_b.template operator()<2, LDS>();
                    else if constexpr (BITS_MODE == 15) run_tuned_b.template operator()<15, LDS>();
                    else {
                        if (ex.w2_bits == 2)       run_tuned_b.template operator()<2, LDS>();
                        else if (ex.w2_bits == 15) run_tuned_b.template operator()<15, LDS>();
                    }
                };
                if constexpr (ALL_LDS) dispatch_tuned_lds.template operator()<true>();
                else if (do_a1_lds)    dispatch_tuned_lds.template operator()<true>();
                else                   dispatch_tuned_lds.template operator()<false>();
            } else {

            auto run_loop = [&]<bool XP, bool LDS>() {
                const uint32_t* src_u32 = LDS ? s_a1_u32 : a1_u32;
                if (cnt == 1) {
                    const uint32_t* x0_u32 = a1_u32 + static_cast<size_t>(pids[0]) * static_cast<size_t>(FF >> 1);
                    auto run_1 = [&]<int B>() {
                        constexpr bool BF = BIAS_FREE && (B == 2 || B == 15);
                        if constexpr (NB_OUTER) {
                            nc_exl3_splitk_tile_loop_2n_exact<B, 1, NT, XP, false, VARA2, BF, true>(
                                trellis_u32, a1_u32, pids, 1, FF, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1);
                        } else {
                            // Wave-64 / T-A13 containment: keep cnt==1 W2 on the proven BIAS_FREE=false
                            // 2n path (identical to w2_splitk_2n_uniq1_kernel<..., false>). Avoids the
                            // unproved cnt==1 global-xsum BIAS_FREE path that caused acc collapse under
                            // both BF_W2_UNIQ1=1 (0.552) and COMPACT_WORKLIST=1 (0.601) AND eliminates
                            // the extra global a1_rot re-read in nc_exl3_sum_x_u32_f16<false>.
                            // For MAX_M > 6, disable DEEP15 on cnt==1 to avoid inflating VGPR/SGPR of
                            // the grouped kernel (M <= 4 unchanged; M in {5,6} opt-in via NEFON_M56_FAST_PATH=1).
                            nc_exl3_splitk_tile_loop_2n<B, NT, VARA2, (MAX_M <= 6), false>(
                                trellis_u32, x0_u32, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0[0], acc1_0[0], acc0_1[0], acc1_1[0]);
                        }
                    };
                    if constexpr (BITS_MODE == 2)      run_1.template operator()<2>();
                    else if constexpr (BITS_MODE == 3) run_1.template operator()<3>();
                    else if constexpr (BITS_MODE == 15) run_1.template operator()<15>();
                    else if constexpr (BITS_MODE == 23) {
                        if (ex.w2_bits == 2)      run_1.template operator()<2>();
                        else if (ex.w2_bits == 3) run_1.template operator()<3>();
                    } else if constexpr (BITS_MODE == 215) {
                        if (ex.w2_bits == 2)       run_1.template operator()<2>();
                        else if (ex.w2_bits == 15) run_1.template operator()<15>();
                    } else if constexpr (BITS_MODE == 253) {
                        if (ex.w2_bits == 25)     run_1.template operator()<25>();
                        else if (ex.w2_bits == 3) run_1.template operator()<3>();
                    } else {
                        switch (ex.w2_bits) {
                            case 1: run_1.template operator()<1>(); break;
                            case 2: run_1.template operator()<2>(); break;
                            case 3: run_1.template operator()<3>(); break;
                            case 4: run_1.template operator()<4>(); break;
                            case 5: run_1.template operator()<5>(); break;
                            case 6: run_1.template operator()<6>(); break;
                            case 8: run_1.template operator()<8>(); break;
                            case 15: run_1.template operator()<15>(); break;
                            case 25: run_1.template operator()<25>(); break;
                            case 35: run_1.template operator()<35>(); break;
                            default: break;
                        }
                    }
                } else {
                    auto run_g = [&]<int B>() {
                        constexpr bool BF = BIAS_FREE && (B == 2 || B == 15);
                        nc_exl3_splitk_tile_loop_2n_grouped<B, MAX_M, NT, XP, LDS, VARA2, BF, NB_OUTER>(
                            trellis_u32, src_u32, pids, cnt, FF, n_tiles, nt0, k_start, k_end, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, slice_u32);
                    };
                    if constexpr (BITS_MODE == 2)      run_g.template operator()<2>();
                    else if constexpr (BITS_MODE == 3) run_g.template operator()<3>();
                    else if constexpr (BITS_MODE == 15) run_g.template operator()<15>();
                    else if constexpr (BITS_MODE == 23) {
                        if (ex.w2_bits == 2)      run_g.template operator()<2>();
                        else if (ex.w2_bits == 3) run_g.template operator()<3>();
                    } else if constexpr (BITS_MODE == 215) {
                        if (ex.w2_bits == 2)       run_g.template operator()<2>();
                        else if (ex.w2_bits == 15) run_g.template operator()<15>();
                    } else if constexpr (BITS_MODE == 253) {
                        if (ex.w2_bits == 25)     run_g.template operator()<25>();
                        else if (ex.w2_bits == 3) run_g.template operator()<3>();
                    } else {
                        switch (ex.w2_bits) {
                            case 1: run_g.template operator()<1>(); break;
                            case 2: run_g.template operator()<2>(); break;
                            case 3: run_g.template operator()<3>(); break;
                            case 4: run_g.template operator()<4>(); break;
                            case 5: run_g.template operator()<5>(); break;
                            case 6: run_g.template operator()<6>(); break;
                            case 8: run_g.template operator()<8>(); break;
                            case 15: run_g.template operator()<15>(); break;
                            case 25: run_g.template operator()<25>(); break;
                            case 35: run_g.template operator()<35>(); break;
                            default: break;
                        }
                    }
                }
            };
            if constexpr (MAX_M > 4) {
                if (do_a1_lds) run_loop.template operator()<false, true>();
                else           run_loop.template operator()<false, false>();
            } else {
                if (do_a1_lds) {
                    if (x_prefetch) run_loop.template operator()<true, true>();
                    else            run_loop.template operator()<false, true>();
                } else {
                    if (x_prefetch) run_loop.template operator()<true, false>();
                    else            run_loop.template operator()<false, false>();
                }
            }
            }

            const bool do_bf_xsum = (cnt > 1 || NB_OUTER);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < cnt) {
                    acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 1);
                    acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 2);
                    acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 1);
                    acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 2);
                    acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 1);
                    acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 2);
                    acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 1);
                    acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 2);
                    const int32_t pid_m = pids[m];
                    if constexpr (BIAS_FREE) {
                        if (do_bf_xsum) {
                            float xsum_m;
                            if constexpr (MAX_M > 4) {
                                const uint32_t* xptr = do_a1_lds
                                    ? (s_a1_u32 + m * slice_u32)
                                    : (a1_u32 + static_cast<size_t>(pid_m) * static_cast<size_t>(FF >> 1) + (k_start << 3));
                                xsum_m = nc_exl3_sum_x_u32_f16<true>(xptr, slice_u32, lane);
                            } else {
                                xsum_m = do_a1_lds
                                    ? nc_exl3_sum_x_u32_f16<true>(s_a1_u32 + m * slice_u32, slice_u32, lane)
                                    : nc_exl3_sum_x_u32_f16<false>(
                                          a1_u32 + static_cast<size_t>(pid_m) * static_cast<size_t>(FF >> 1) + (k_start << 3),
                                          slice_u32, lane);
                            }
                            acc0_0[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc0_0[m] * hf::EXL3_MUL1_KINV_F32);
                            acc1_0[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc1_0[m] * hf::EXL3_MUL1_KINV_F32);
                            acc0_1[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc0_1[m] * hf::EXL3_MUL1_KINV_F32);
                            acc1_1[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc1_1[m] * hf::EXL3_MUL1_KINV_F32);
                        }
                    }
                    if ((lane & 3) == 0) {
                        const int r = lane >> 2;
                        float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid_m)) * static_cast<size_t>(L) + (nt0 << 4);
                        dst[r]      = acc0_0[m];
                        dst[r + 8]  = acc1_0[m];
                        dst[r + 16] = acc0_1[m];
                        dst[r + 24] = acc1_1[m];
                    }
                }
            }
        }
        }
        if (persistent && did_a1_lds && uk + step_uk < total_uk) {
            __syncthreads();
        }
    }

    if constexpr (FUSED_REDUCE) {
        if (my_arr > 0) {
            int total_arr = total_arr_fused;
            if constexpr (BITS_MODE != 0) {
                const int n_other = other_num_uniq ? *other_num_uniq : 0;
                total_arr = (num_u + n_other * other_arr_mult) * k_grid;
            }
            auto* s_acc = reinterpret_cast<float (*)[128]>(s_w2_smem_u4);
            nc_exl3_w2_fused_epilogue_sacc_n(
                s_acc, partials, topk_ids_out, topk_w_out, experts, y_out_f32,
                done_counters, nb, total_arr, my_arr, L, M_out, K_out, E, k_grid, add_to_y);
        }
    }
}

// ============================================================================
// Wave-81: W2 2n Unified-215 L0-I$ Shrink (< 32 KB) +
//          Isolated cnt==1 DEPTH=4 Global-Pipelined (NO ALL_LDS)
// Gated behind NEFON_EXL3_MOE_W2_2N_UNIFIED=1 (default 0).
// ============================================================================
struct W81LaneMeta215 {
    uint32_t lane_dw;
    uint32_t bperm_a0;
    uint32_t bperm_b0;
    uint32_t bperm_a1;
    uint32_t bperm_b1;
    uint32_t fsh;
    uint32_t sh0;
    uint32_t step;
    uint32_t tile_u32;
};

static __device__ __forceinline__ void w81_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

static __device__ __forceinline__ uint32_t w81_bpermute_u32(uint32_t bperm_addr, uint32_t val) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_ds_bpermute)
    return static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(
        static_cast<int>(bperm_addr), static_cast<int>(val)));
#else
    return __shfl_sync(0xFFFFFFFFu, val, static_cast<int>(bperm_addr >> 2));
#endif
}

template <int BITS_MODE>
static __device__ __forceinline__ W81LaneMeta215 w81_make_lane_meta(int lane, bool is_2b_runtime) {
    static_assert(BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215,
                  "W81 unified 2n loop supports BITS_MODE in {2, 15, 215}");
    W81LaneMeta215 m{};
    const bool is_2b = (BITS_MODE == 2) ? true
                     : (BITS_MODE == 15) ? false
                     : is_2b_runtime;

    if (is_2b) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        m.lane_dw  = static_cast<uint32_t>(lane);
        m.bperm_a0 = i_lo << 2;
        m.bperm_b0 = i_hi << 2;
        m.bperm_a1 = (16u + i_lo) << 2;
        m.bperm_b1 = (16u + i_hi) << 2;
        m.fsh      = (lane & 1) ? 0u : 16u;
        m.sh0      = 2u;
        m.step     = 4u;
        m.tile_u32 = 16u;
    } else {
        const uint32_t p15  = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        m.lane_dw  = static_cast<uint32_t>(lane < 24 ? lane : 23);
        m.bperm_a0 = off1 << 2;
        m.bperm_b0 = off0 << 2;
        m.bperm_a1 = (12u + off1) << 2;
        m.bperm_b1 = (12u + off0) << 2;
        m.fsh      = (p15 >> 10) & 31u;
        m.sh0      = 5u;
        m.step     = 3u;
        m.tile_u32 = 12u;
    }

#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (BITS_MODE == 215) {
        m.sh0      = __builtin_amdgcn_readfirstlane(m.sh0);
        m.step     = __builtin_amdgcn_readfirstlane(m.step);
        m.tile_u32 = __builtin_amdgcn_readfirstlane(m.tile_u32);
    }
#endif
    return m;
}

template <bool BIAS_FREE>
static __device__ __forceinline__ void w81_dq8_215_from_words(
    uint32_t u_a, uint32_t u_b,
    const W81LaneMeta215& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    const uint32_t u  = __funnelshift_r(u_a, u_b, m.fsh);
    const uint32_t u0 = u  << m.sh0;
    const uint32_t u1 = u0 << 2u;
    const uint32_t u2 = u0 << m.step;
    const uint32_t u3 = u2 << 2u;
    const uint32_t u4 = u2 << m.step;
    const uint32_t u5 = u4 << 2u;
    const uint32_t u6 = u  << 14u;
    if constexpr (BIAS_FREE) {
        a0 = hf::decode_mul1_biasfree_pair_u32<true, true>(u0, u1);
        a2 = hf::decode_mul1_biasfree_pair_u32<true, true>(u2, u3);
        a1 = hf::decode_mul1_biasfree_pair_u32<true, true>(u4, u5);
        a3 = hf::decode_mul1_biasfree_pair_u32<true, false>(u6, u);
    } else {
        const half2 f00 = hf::decode_mul1_2_u16_hi<true, true>(u0, u1);
        const half2 f01 = hf::decode_mul1_2_u16_hi<true, true>(u2, u3);
        const half2 f10 = hf::decode_mul1_2_u16_hi<true, true>(u4, u5);
        const half2 f11 = hf::decode_mul1_2_u16_hi<true, false>(u6, u);
        a0 = *reinterpret_cast<const uint32_t*>(&f00);
        a1 = *reinterpret_cast<const uint32_t*>(&f10);
        a2 = *reinterpret_cast<const uint32_t*>(&f01);
        a3 = *reinterpret_cast<const uint32_t*>(&f11);
    }
}

template <bool NT>
static __device__ __forceinline__ void w81_splitk_tile_loop_2n_cnt1_d4(
#if NC_EXL3_HAS_RAW_BUF_LOAD
    nc_exl3_buf_rsrc_t wp_rsrc,
#else
    const uint32_t* __restrict__ wp0,
#endif
    const uint32_t* __restrict__ x0_start_u32,
    uint32_t kt_stride_bytes,
    int n_kt,
    int lane,
    const W81LaneMeta215& m,
    float& acc0_0, float& acc1_0,
    float& acc0_1, float& acc1_1)
{
    if (n_kt <= 0) return;

#if NC_EXL3_HAS_RAW_BUF_LOAD
    const nc_exl3_buf_rsrc_t x_rsrc = nc_exl3_make_buf_rsrc(x0_start_u32);
    const uint32_t w_voff  = m.lane_dw << 2;
    const uint32_t x_voff0 = static_cast<uint32_t>(lane & 3) << 2;
    const uint32_t x_voff1 = static_cast<uint32_t>((lane & 3) + 4) << 2;
    constexpr int W_AUX = NT ? 6 : 0;
    uint32_t w_soff = 0u;
    uint32_t x_soff = 0u;

    auto ld_w = [&]() -> uint32_t {
        const uint32_t v = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, w_voff, w_soff, W_AUX);
        w_soff += kt_stride_bytes;
        return v;
    };
    auto ld_x = [&](uint32_t& b0, uint32_t& b1) {
        b0 = __builtin_amdgcn_raw_buffer_load_b32(x_rsrc, x_voff0, x_soff, 0);
        b1 = __builtin_amdgcn_raw_buffer_load_b32(x_rsrc, x_voff1, x_soff, 0);
        x_soff += 32u;
    };
#else
    const size_t kt_stride = static_cast<size_t>(kt_stride_bytes >> 2);
    const uint32_t* wp = wp0 + m.lane_dw;
    const uint32_t* xp = x0_start_u32 + (lane & 3);
    auto ld_w = [&]() -> uint32_t {
        const uint32_t v = nc_exl3_ld_weight_global<NT>(wp);
        wp += kt_stride;
        return v;
    };
    auto ld_x = [&](uint32_t& b0, uint32_t& b1) {
        b0 = __ldg(xp);
        b1 = __ldg(xp + 4);
        xp += 8;
    };
#endif

    float r0_0 = acc0_0, r1_0 = acc1_0, r0_1 = acc0_1, r1_1 = acc1_1;

    auto consume_slot = [&](uint32_t& w_reg, uint32_t& xa_reg, uint32_t& xb_reg, bool do_refill) {
        const uint32_t u0_a = w81_bpermute_u32(m.bperm_a0, w_reg);
        const uint32_t u0_b = w81_bpermute_u32(m.bperm_b0, w_reg);
        const uint32_t u1_a = w81_bpermute_u32(m.bperm_a1, w_reg);
        const uint32_t u1_b = w81_bpermute_u32(m.bperm_b1, w_reg);
        if (do_refill) {
            w_reg = ld_w();
        }
        const uint32_t b0 = xa_reg;
        const uint32_t b1 = xb_reg;
        uint32_t a0, a1, a2, a3;
        w81_dq8_215_from_words<false>(u0_a, u0_b, m, a0, a1, a2, a3);
        r0_0 = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, r0_0));
        r1_0 = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, r1_0));
        NC_EXL3_SCHED_BARRIER();
        w81_dq8_215_from_words<false>(u1_a, u1_b, m, a0, a1, a2, a3);
        r0_1 = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, r0_1));
        r1_1 = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, r1_1));
        if (do_refill) {
            ld_x(xa_reg, xb_reg);
        }
        NC_EXL3_SCHED_BARRIER();
    };

    if (n_kt >= 4) {
        uint32_t w0, w1, w2, w3;
        uint32_t xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3;
        w0 = ld_w(); ld_x(xa0, xb0);
        w1 = ld_w(); ld_x(xa1, xb1);
        w2 = ld_w(); ld_x(xa2, xb2);
        w3 = ld_w(); ld_x(xa3, xb3);
        NC_EXL3_SCHED_BARRIER();

        int kt = 0;
#pragma unroll 1
        for (; kt + 8 <= n_kt; kt += 4) {
            consume_slot(w0, xa0, xb0, true);
            consume_slot(w1, xa1, xb1, true);
            consume_slot(w2, xa2, xb2, true);
            consume_slot(w3, xa3, xb3, true);
        }
        const int rem = n_kt - kt;
#pragma unroll 1
        for (int t = 0; t < rem; ++t) {
            uint32_t nw = 0u, nxa = 0u, nxb = 0u;
            if (t + 4 < rem) {
                nw = ld_w();
                ld_x(nxa, nxb);
            }
            consume_slot(w0, xa0, xb0, false);
            w0 = w1; xa0 = xa1; xb0 = xb1;
            w1 = w2; xa1 = xa2; xb1 = xb2;
            w2 = w3; xa2 = xa3; xb2 = xb3;
            w3 = nw; xa3 = nxa; xb3 = nxb;
        }
    } else {
#pragma unroll 1
        for (int t = 0; t < n_kt; ++t) {
            uint32_t w = ld_w();
            uint32_t xa, xb;
            ld_x(xa, xb);
            consume_slot(w, xa, xb, false);
        }
    }

    acc0_0 = r0_0; acc1_0 = r1_0;
    acc0_1 = r0_1; acc1_1 = r1_1;
}

template <int CNT, bool NT, bool BIAS_FREE>
static __device__ __forceinline__ void w81_splitk_tile_loop_2n_lds_d4(
#if NC_EXL3_HAS_RAW_BUF_LOAD
    nc_exl3_buf_rsrc_t wp_rsrc,
#else
    const uint32_t* __restrict__ wp0,
#endif
    const uint32_t* __restrict__ s_a1_u32,
    uint32_t kt_stride_bytes,
    int n_kt,
    int lane,
    int slice_u32,
    const W81LaneMeta215& m,
    float* acc0_0, float* acc1_0,
    float* acc0_1, float* acc1_1,
    uint32_t pre0, uint32_t pre1, uint32_t pre2, uint32_t pre3)
{
    static_assert(CNT >= 2 && CNT <= 6, "w81 LDS loop supports CNT in {2, 3, 4, 5, 6}");
    if (n_kt <= 0) return;

#if NC_EXL3_HAS_RAW_BUF_LOAD
    const uint32_t w_voff = m.lane_dw << 2;
    constexpr int W_AUX = NT ? 6 : 0;
    uint32_t w_soff = kt_stride_bytes * 4u;
    auto ld_w = [&]() -> uint32_t {
        const uint32_t v = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, w_voff, w_soff, W_AUX);
        w_soff += kt_stride_bytes;
        return v;
    };
#else
    const size_t kt_stride = static_cast<size_t>(kt_stride_bytes >> 2);
    const uint32_t* wp = wp0 + 4 * kt_stride + m.lane_dw;
    auto ld_w = [&]() -> uint32_t {
        const uint32_t v = nc_exl3_ld_weight_global<NT>(wp);
        wp += kt_stride;
        return v;
    };
#endif

    const uint32_t* x_base = s_a1_u32 + (lane & 3);
    const uint32_t row_u32 = static_cast<uint32_t>(slice_u32);
    uint32_t x_off = 0u;

    float r0_0[CNT], r1_0[CNT], r0_1[CNT], r1_1[CNT];
#pragma unroll
    for (int k = 0; k < CNT; ++k) {
        r0_0[k] = acc0_0[k]; r1_0[k] = acc1_0[k];
        r0_1[k] = acc0_1[k]; r1_1[k] = acc1_1[k];
    }

    uint32_t reg0 = pre0, reg1 = pre1, reg2 = pre2, reg3 = pre3;
    NC_EXL3_SCHED_BARRIER();

    auto consume_slot = [&](uint32_t& slot_reg, bool do_refill) {
        const uint32_t u0_a = w81_bpermute_u32(m.bperm_a0, slot_reg);
        const uint32_t u0_b = w81_bpermute_u32(m.bperm_b0, slot_reg);
        const uint32_t u1_a = w81_bpermute_u32(m.bperm_a1, slot_reg);
        const uint32_t u1_b = w81_bpermute_u32(m.bperm_b1, slot_reg);
        if (do_refill) {
            slot_reg = ld_w();
        }
        uint32_t b0[CNT], b1[CNT];
#pragma unroll
        for (int k = 0; k < CNT; ++k) {
            const uint32_t* xp = x_base + static_cast<uint32_t>(k) * row_u32 + x_off;
            b0[k] = xp[0];
            b1[k] = xp[4];
        }
        NC_EXL3_SCHED_BARRIER();
        uint32_t a0, a1, a2, a3;
        w81_dq8_215_from_words<BIAS_FREE>(u0_a, u0_b, m, a0, a1, a2, a3);
#pragma unroll
        for (int k = 0; k < CNT; ++k) {
            r0_0[k] = nc_exl3_dot2_f16_acc(a0, b0[k], nc_exl3_dot2_f16_acc(a2, b1[k], r0_0[k]));
            r1_0[k] = nc_exl3_dot2_f16_acc(a1, b0[k], nc_exl3_dot2_f16_acc(a3, b1[k], r1_0[k]));
        }
        NC_EXL3_SCHED_BARRIER();
        w81_dq8_215_from_words<BIAS_FREE>(u1_a, u1_b, m, a0, a1, a2, a3);
#pragma unroll
        for (int k = 0; k < CNT; ++k) {
            r0_1[k] = nc_exl3_dot2_f16_acc(a0, b0[k], nc_exl3_dot2_f16_acc(a2, b1[k], r0_1[k]));
            r1_1[k] = nc_exl3_dot2_f16_acc(a1, b0[k], nc_exl3_dot2_f16_acc(a3, b1[k], r1_1[k]));
        }
        x_off += 8u;
        NC_EXL3_SCHED_BARRIER();
    };

    int kt = 0;
#pragma unroll 1
    for (; kt + 8 <= n_kt; kt += 4) {
        consume_slot(reg0, true);
        consume_slot(reg1, true);
        consume_slot(reg2, true);
        consume_slot(reg3, true);
    }
    const int tail_ld = n_kt - kt - 4;
#pragma unroll 1
    for (int t = 0; t < tail_ld; ++t) {
        const uint32_t nxt = ld_w();
        consume_slot(reg0, false);
        reg0 = reg1;
        reg1 = reg2;
        reg2 = reg3;
        reg3 = nxt;
    }
#pragma unroll 1
    for (int t = 0; t < 4; ++t) {
        consume_slot(reg0, false);
        reg0 = reg1;
        reg1 = reg2;
        reg2 = reg3;
        reg3 = 0u;
    }

#pragma unroll
    for (int k = 0; k < CNT; ++k) {
        acc0_0[k] = r0_0[k]; acc1_0[k] = r1_0[k];
        acc0_1[k] = r0_1[k]; acc1_1[k] = r1_1[k];
    }
}

template <int BITS_MODE, int MAX_M, bool NT = true, bool FUSED_REDUCE = true, bool BIAS_FREE = true>
__global__ __launch_bounds__(128, (MAX_M <= 4) ? 16 : 1)
void w81_exl3_moe_w2_splitk_2n_unified_kernel(
    const half* __restrict__ a1_rot,
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int FF, int L, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    const int32_t* __restrict__ other_num_uniq = nullptr,
    int other_arr_mult = 0,
    bool persistent = true)
{
    static_assert(BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215,
                  "w81_exl3_moe_w2_splitk_2n_unified_kernel supports BITS_MODE in {2, 15, 215}");
    static_assert(MAX_M >= 2 && MAX_M <= 6,
                  "w81_exl3_moe_w2_splitk_2n_unified_kernel targets decode M <= 6");
    extern __shared__ uint4 s_w2_smem_u4[];

    const int num_u = *plan.num_uniq;
    if (num_u <= 0) {
        if constexpr (FUSED_REDUCE) {
            const int n_other = other_num_uniq ? *other_num_uniq : 0;
            if (!add_to_y && n_other <= 0 && blockIdx.y == 0 && blockIdx.z == 0) {
                const int col = (blockIdx.x << 7) + threadIdx.x;
                if (col < L) {
                    for (int m = 0; m < M_out; ++m) {
                        y_out_f32[static_cast<size_t>(m) * static_cast<size_t>(L) + col] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int nb       = blockIdx.x;
    const int nt0      = (nb << 3) + (warp << 1);
    const int n_tiles  = L >> 4;
    const int total_kt = FF >> 4;
    const int kt_per   = (total_kt + k_grid - 1) / k_grid;

    const int total_uk = persistent ? (num_u * k_grid) : 1;
    const int start_uk = persistent ? static_cast<int>(blockIdx.y) : 0;
    const int step_uk  = persistent ? static_cast<int>(gridDim.y) : 1;
    int my_arr = 0;

    for (int uk = start_uk; uk < total_uk; uk += step_uk) {
        int uk_eff = uk;
        if (persistent && plan.uniq_idx != nullptr) {
            const int pass_idx = uk / step_uk;
            if (pass_idx & 1) {
                const int base_pass = pass_idx * step_uk;
                const int pass_end  = min(base_pass + step_uk, total_uk);
                uk_eff = (pass_end - 1) - (uk - base_pass);
            }
        }
        const int kp    = persistent ? (uk_eff % k_grid) : static_cast<int>(blockIdx.y);
        const int u_raw = persistent ? (uk_eff / k_grid) : static_cast<int>(blockIdx.z);
        if (!persistent && u_raw >= num_u) return;
        ++my_arr;
        const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : u_raw;

        const int e   = plan.uniq_e[u];
        const int cnt = plan.uniq_cnt[u];
        const bool valid_exp = (e >= 0 && e < E && cnt > 0 && experts[e].w2_trellis != nullptr);
        const int k_start    = kp * kt_per;
        const int k_end      = min(total_kt, k_start + kt_per);
        bool did_a1_lds      = false;

        if (valid_exp && k_start < k_end) {
            const Exl3MoeExpertDev& ex = experts[e];
            const int bits = ex.w2_bits;
            const bool bits_ok = (BITS_MODE == 2)  ? true
                               : (BITS_MODE == 15) ? true
                               : (bits == 2 || bits == 15);
            if (bits_ok && nt0 + 1 < n_tiles) {
                const int32_t* u_pairs = plan.uniq_pairs + u * EXL3_GRP_MAX_M;
                const uint32_t* a1_u32 = reinterpret_cast<const uint32_t*>(a1_rot);
                uint32_t* s_a1_u32     = reinterpret_cast<uint32_t*>(s_w2_smem_u4);
                const int n_kt         = k_end - k_start;
                const int slice_u32    = n_kt << 3;
                const W81LaneMeta215 meta = w81_make_lane_meta<BITS_MODE>(lane, bits == 2);

                const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
                const uint32_t* wp0 = trellis_u32 +
                    (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) *
                    static_cast<size_t>(meta.tile_u32);
                const uint32_t kt_stride_bytes = static_cast<uint32_t>(n_tiles) * (meta.tile_u32 << 2);
#if NC_EXL3_HAS_RAW_BUF_LOAD
                const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp0);
#endif

                float acc0_0[MAX_M], acc1_0[MAX_M], acc0_1[MAX_M], acc1_1[MAX_M];
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    acc0_0[m] = 0.0f; acc1_0[m] = 0.0f;
                    acc0_1[m] = 0.0f; acc1_1[m] = 0.0f;
                }

                if (cnt == 1) {
                    int32_t pid0 = u_pairs[0];
#if defined(__HIP_DEVICE_COMPILE__)
                    pid0 = __builtin_amdgcn_readfirstlane(pid0);
#endif
                    const uint32_t* x0_start_u32 =
                        a1_u32 + static_cast<size_t>(pid0) * static_cast<size_t>(FF >> 1) + (k_start << 3);
                    w81_splitk_tile_loop_2n_cnt1_d4<NT>(
#if NC_EXL3_HAS_RAW_BUF_LOAD
                        wp_rsrc,
#else
                        wp0,
#endif
                        x0_start_u32, kt_stride_bytes, n_kt, lane, meta,
                        acc0_0[0], acc1_0[0], acc0_1[0], acc1_1[0]);
                } else {
                    did_a1_lds = true;
                    nc_exl3_stage_a1_lds_tuned(s_a1_u32, a1_u32, u_pairs, cnt, FF >> 1, k_start << 3, slice_u32);
                    if (n_kt >= 4) {
                        uint32_t pre0, pre1, pre2, pre3;
#if NC_EXL3_HAS_RAW_BUF_LOAD
                        const uint32_t w_voff = meta.lane_dw << 2;
                        constexpr int W_AUX = NT ? 6 : 0;
                        pre0 = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, w_voff, 0u, W_AUX);
                        pre1 = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, w_voff, kt_stride_bytes, W_AUX);
                        pre2 = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, w_voff, kt_stride_bytes * 2u, W_AUX);
                        pre3 = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, w_voff, kt_stride_bytes * 3u, W_AUX);
#else
                        const size_t kt_stride = static_cast<size_t>(kt_stride_bytes >> 2);
                        pre0 = nc_exl3_ld_weight_global<NT>(wp0 + meta.lane_dw);
                        pre1 = nc_exl3_ld_weight_global<NT>(wp0 + kt_stride + meta.lane_dw);
                        pre2 = nc_exl3_ld_weight_global<NT>(wp0 + 2 * kt_stride + meta.lane_dw);
                        pre3 = nc_exl3_ld_weight_global<NT>(wp0 + 3 * kt_stride + meta.lane_dw);
#endif
                        w81_lds_barrier();

                        if (cnt == 2) {
                            w81_splitk_tile_loop_2n_lds_d4<2, NT, BIAS_FREE>(
#if NC_EXL3_HAS_RAW_BUF_LOAD
                                wp_rsrc,
#else
                                wp0,
#endif
                                s_a1_u32, kt_stride_bytes, n_kt, lane, slice_u32, meta,
                                acc0_0, acc1_0, acc0_1, acc1_1, pre0, pre1, pre2, pre3);
                        } else if constexpr (MAX_M >= 3) {
                            if (cnt == 3) {
                                w81_splitk_tile_loop_2n_lds_d4<3, NT, BIAS_FREE>(
#if NC_EXL3_HAS_RAW_BUF_LOAD
                                    wp_rsrc,
#else
                                    wp0,
#endif
                                    s_a1_u32, kt_stride_bytes, n_kt, lane, slice_u32, meta,
                                    acc0_0, acc1_0, acc0_1, acc1_1, pre0, pre1, pre2, pre3);
                            } else if constexpr (MAX_M >= 4) {
                                if (cnt == 4) {
                                    w81_splitk_tile_loop_2n_lds_d4<4, NT, BIAS_FREE>(
#if NC_EXL3_HAS_RAW_BUF_LOAD
                                        wp_rsrc,
#else
                                        wp0,
#endif
                                        s_a1_u32, kt_stride_bytes, n_kt, lane, slice_u32, meta,
                                        acc0_0, acc1_0, acc0_1, acc1_1, pre0, pre1, pre2, pre3);
                                } else if constexpr (MAX_M >= 5) {
                                    if (cnt == 5) {
                                        w81_splitk_tile_loop_2n_lds_d4<5, NT, BIAS_FREE>(
#if NC_EXL3_HAS_RAW_BUF_LOAD
                                            wp_rsrc,
#else
                                            wp0,
#endif
                                            s_a1_u32, kt_stride_bytes, n_kt, lane, slice_u32, meta,
                                            acc0_0, acc1_0, acc0_1, acc1_1, pre0, pre1, pre2, pre3);
                                    } else if constexpr (MAX_M >= 6) {
                                        if (cnt == 6) {
                                            w81_splitk_tile_loop_2n_lds_d4<6, NT, BIAS_FREE>(
#if NC_EXL3_HAS_RAW_BUF_LOAD
                                                wp_rsrc,
#else
                                                wp0,
#endif
                                                s_a1_u32, kt_stride_bytes, n_kt, lane, slice_u32, meta,
                                                acc0_0, acc1_0, acc0_1, acc1_1, pre0, pre1, pre2, pre3);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        w81_lds_barrier();
                        const uint32_t* x_base = s_a1_u32 + (lane & 3);
                        const uint32_t row_u32 = static_cast<uint32_t>(slice_u32);
#pragma unroll 1
                        for (int t = 0; t < n_kt; ++t) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                            const uint32_t w_reg = __builtin_amdgcn_raw_buffer_load_b32(
                                wp_rsrc, meta.lane_dw << 2, static_cast<uint32_t>(t) * kt_stride_bytes, NT ? 6 : 0);
#else
                            const uint32_t w_reg = nc_exl3_ld_weight_global<NT>(
                                wp0 + static_cast<size_t>(t) * static_cast<size_t>(kt_stride_bytes >> 2) + meta.lane_dw);
#endif
                            const uint32_t u0_a = w81_bpermute_u32(meta.bperm_a0, w_reg);
                            const uint32_t u0_b = w81_bpermute_u32(meta.bperm_b0, w_reg);
                            const uint32_t u1_a = w81_bpermute_u32(meta.bperm_a1, w_reg);
                            const uint32_t u1_b = w81_bpermute_u32(meta.bperm_b1, w_reg);
                            uint32_t a0, a1, a2, a3;
                            w81_dq8_215_from_words<BIAS_FREE>(u0_a, u0_b, meta, a0, a1, a2, a3);
                            for (int k = 0; k < cnt; ++k) {
                                const uint32_t* xp = x_base + static_cast<uint32_t>(k) * row_u32 + static_cast<uint32_t>(t << 3);
                                const uint32_t b0 = xp[0], b1 = xp[4];
                                acc0_0[k] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, acc0_0[k]));
                                acc1_0[k] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, acc1_0[k]));
                            }
                            w81_dq8_215_from_words<BIAS_FREE>(u1_a, u1_b, meta, a0, a1, a2, a3);
                            for (int k = 0; k < cnt; ++k) {
                                const uint32_t* xp = x_base + static_cast<uint32_t>(k) * row_u32 + static_cast<uint32_t>(t << 3);
                                const uint32_t b0 = xp[0], b1 = xp[4];
                                acc0_1[k] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, acc0_1[k]));
                                acc1_1[k] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, acc1_1[k]));
                            }
                        }
                    }
                }

#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < cnt) {
                        acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 1);
                        acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 2);
                        acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 1);
                        acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 2);
                        acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 1);
                        acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 2);
                        acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 1);
                        acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 2);
                        const int32_t pid_m = u_pairs[m];
                        if constexpr (BIAS_FREE) {
                            if (cnt > 1) {
                                const float xsum_m = nc_exl3_sum_x_u32_f16<true>(s_a1_u32 + m * slice_u32, slice_u32, lane);
                                acc0_0[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc0_0[m] * hf::EXL3_MUL1_KINV_F32);
                                acc1_0[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc1_0[m] * hf::EXL3_MUL1_KINV_F32);
                                acc0_1[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc0_1[m] * hf::EXL3_MUL1_KINV_F32);
                                acc1_1[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc1_1[m] * hf::EXL3_MUL1_KINV_F32);
                            }
                        }
                        if ((lane & 3) == 0) {
                            const int r = lane >> 2;
                            float* dst = partials +
                                (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid_m)) *
                                static_cast<size_t>(L) + (nt0 << 4);
                            dst[r]      = acc0_0[m];
                            dst[r + 8]  = acc1_0[m];
                            dst[r + 16] = acc0_1[m];
                            dst[r + 24] = acc1_1[m];
                        }
                    }
                }
            }
        }
        if (persistent && did_a1_lds && uk + step_uk < total_uk) {
            w81_lds_barrier();
        }
    }

    if constexpr (FUSED_REDUCE) {
        if (my_arr > 0) {
            const int n_other = other_num_uniq ? *other_num_uniq : 0;
            const int total_arr = (num_u + n_other * other_arr_mult) * k_grid;
            auto* s_acc = reinterpret_cast<float (*)[128]>(s_w2_smem_u4);
            nc_exl3_w2_fused_epilogue_sacc_n(
                s_acc, partials, topk_ids_out, topk_w_out, experts, y_out_f32,
                done_counters, nb, total_arr, my_arr, L, M_out, K_out, E, k_grid, add_to_y);
        }
    }
}

// ============================================================================
// Wave-83 Track 4B: Software-Pipelined Unified-215 MoE-W2 2N
//   (NEFON_EXL3_MOE_W2_2N_PIPE=1, default 0)
// Eliminates inner-loop & drain-loop s_waitcnt vmcnt(0) stalls via:
//   1. Clamped-soffset 4-deep raw_buffer_load_b32 ring (for (kt+4 < n_kt; kt+=4)
//      + branchless straight-line unrolled 4-slot tail -> s_waitcnt vmcnt(3/2/1),
//      zero dynamic shift-loop drains!)
//   2. Overlapped uint4 a1_rot LDS staging + immediate trellis prefetch before
//      ds_store_b128 (4 trellis loads stay in flight across LDS stores & barrier)
//   3. Single unified 2b/1.5b W81LaneMeta215 decode (< 32 KiB L0-I$, <= 84 VGPR,
//      0/0 spills, 16 waves/SIMD = 100% gfx1100 occupancy, 0-ULP bit-exact!)
// ============================================================================
static __device__ __forceinline__ uint32_t w83_min_u32(uint32_t a, uint32_t b) {
    return (a < b) ? a : b;
}

static __device__ __forceinline__ void w83_stage_a1_lds_pipe(
    uint32_t* __restrict__ s_a1_u32,
    const uint32_t* __restrict__ a1_u32,
    const int32_t* pair_ids,
    int cnt,
    int row_u32,
    int k_start_u32,
    int slice_u32)
{
    const int slice_u4 = slice_u32 >> 2;
    const int tid = threadIdx.x;
    if (slice_u4 == 128 && cnt >= 2 && cnt <= 4) {
        uint4* dst = reinterpret_cast<uint4*>(s_a1_u32);
        const uint4* g0 = reinterpret_cast<const uint4*>(
            a1_u32 + static_cast<size_t>(pair_ids[0]) * static_cast<size_t>(row_u32) + k_start_u32);
        const uint4* g1 = reinterpret_cast<const uint4*>(
            a1_u32 + static_cast<size_t>(pair_ids[1]) * static_cast<size_t>(row_u32) + k_start_u32);
        const uint4 v0 = __ldg(g0 + tid);
        const uint4 v1 = __ldg(g1 + tid);
        if (cnt == 2) {
            dst[tid] = v0;
            dst[128 + tid] = v1;
        } else if (cnt == 3) {
            const uint4* g2 = reinterpret_cast<const uint4*>(
                a1_u32 + static_cast<size_t>(pair_ids[2]) * static_cast<size_t>(row_u32) + k_start_u32);
            const uint4 v2 = __ldg(g2 + tid);
            dst[tid] = v0;
            dst[128 + tid] = v1;
            dst[256 + tid] = v2;
        } else {
            const uint4* g2 = reinterpret_cast<const uint4*>(
                a1_u32 + static_cast<size_t>(pair_ids[2]) * static_cast<size_t>(row_u32) + k_start_u32);
            const uint4* g3 = reinterpret_cast<const uint4*>(
                a1_u32 + static_cast<size_t>(pair_ids[3]) * static_cast<size_t>(row_u32) + k_start_u32);
            const uint4 v2 = __ldg(g2 + tid);
            const uint4 v3 = __ldg(g3 + tid);
            dst[tid] = v0;
            dst[128 + tid] = v1;
            dst[256 + tid] = v2;
            dst[384 + tid] = v3;
        }
        return;
    }
    // 2-wide pipelined generic staging fallback (halves staging waits for non-128 slice_u4).
    for (int m = 0; m < cnt; ++m) {
        const uint4* g_u4 = reinterpret_cast<const uint4*>(
            a1_u32 + static_cast<size_t>(pair_ids[m]) * static_cast<size_t>(row_u32) + k_start_u32);
        uint4* dst_u4 = reinterpret_cast<uint4*>(s_a1_u32 + m * slice_u32);
        int c = tid;
        for (; c + 128 < slice_u4; c += 256) {
            const uint4 a = __ldg(g_u4 + c);
            const uint4 b = __ldg(g_u4 + c + 128);
            dst_u4[c] = a;
            dst_u4[c + 128] = b;
        }
        if (c < slice_u4) {
            dst_u4[c] = __ldg(g_u4 + c);
        }
    }
}

template <bool NT>
static __device__ __forceinline__ void w83_splitk_tile_loop_2n_cnt1_d4(
#if NC_EXL3_HAS_RAW_BUF_LOAD
    nc_exl3_buf_rsrc_t wp_rsrc,
#else
    const uint32_t* __restrict__ wp0,
#endif
    const uint32_t* __restrict__ x0_start_u32,
    uint32_t kt_stride_bytes,
    int n_kt,
    int lane,
    const W81LaneMeta215& m,
    float& acc0_0, float& acc1_0,
    float& acc0_1, float& acc1_1)
{
    if (n_kt <= 0) return;

#if NC_EXL3_HAS_RAW_BUF_LOAD
    const nc_exl3_buf_rsrc_t x_rsrc = nc_exl3_make_buf_rsrc(x0_start_u32);
    const uint32_t w_voff  = m.lane_dw << 2;
    const uint32_t x_voff0 = static_cast<uint32_t>(lane & 3) << 2;
    const uint32_t x_voff1 = static_cast<uint32_t>((lane & 3) + 4) << 2;
    constexpr int W_AUX = NT ? 6 : 0;
    const uint32_t w_soff_last = static_cast<uint32_t>(n_kt - 1) * kt_stride_bytes;
    const uint32_t x_soff_last = static_cast<uint32_t>(n_kt - 1) * 32u;
    uint32_t w_soff = 0u;
    uint32_t x_soff = 0u;

    auto ld_w = [&]() -> uint32_t {
        const uint32_t v = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, w_voff, w_soff, W_AUX);
        w_soff = w83_min_u32(w_soff + kt_stride_bytes, w_soff_last);
        return v;
    };
    auto ld_x = [&](uint32_t& b0, uint32_t& b1) {
        b0 = __builtin_amdgcn_raw_buffer_load_b32(x_rsrc, x_voff0, x_soff, 0);
        b1 = __builtin_amdgcn_raw_buffer_load_b32(x_rsrc, x_voff1, x_soff, 0);
        x_soff = w83_min_u32(x_soff + 32u, x_soff_last);
    };
#else
    const size_t kt_stride = static_cast<size_t>(kt_stride_bytes >> 2);
    const uint32_t* wp_last = wp0 + static_cast<size_t>(n_kt - 1) * kt_stride + m.lane_dw;
    const uint32_t* xp_last = x0_start_u32 + static_cast<size_t>(n_kt - 1) * 8u + (lane & 3);
    const uint32_t* wp = wp0 + m.lane_dw;
    const uint32_t* xp = x0_start_u32 + (lane & 3);
    auto ld_w = [&]() -> uint32_t {
        const uint32_t v = nc_exl3_ld_weight_global<NT>(wp);
        wp = (wp < wp_last) ? (wp + kt_stride) : wp_last;
        return v;
    };
    auto ld_x = [&](uint32_t& b0, uint32_t& b1) {
        b0 = __ldg(xp);
        b1 = __ldg(xp + 4);
        xp = (xp < xp_last) ? (xp + 8) : xp_last;
    };
#endif

    float r0_0 = acc0_0, r1_0 = acc1_0, r0_1 = acc0_1, r1_1 = acc1_1;

    auto consume_slot = [&](uint32_t& w_reg, uint32_t& xa_reg, uint32_t& xb_reg, bool do_refill) {
        const uint32_t u0_a = w81_bpermute_u32(m.bperm_a0, w_reg);
        const uint32_t u0_b = w81_bpermute_u32(m.bperm_b0, w_reg);
        const uint32_t u1_a = w81_bpermute_u32(m.bperm_a1, w_reg);
        const uint32_t u1_b = w81_bpermute_u32(m.bperm_b1, w_reg);
        if (do_refill) {
            w_reg = ld_w();
        }
        const uint32_t b0 = xa_reg;
        const uint32_t b1 = xb_reg;
        if (do_refill) {
            ld_x(xa_reg, xb_reg);
        }
        uint32_t a0, a1, a2, a3;
        w81_dq8_215_from_words<false>(u0_a, u0_b, m, a0, a1, a2, a3);
        r0_0 = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, r0_0));
        r1_0 = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, r1_0));
        NC_EXL3_SCHED_BARRIER();
        w81_dq8_215_from_words<false>(u1_a, u1_b, m, a0, a1, a2, a3);
        r0_1 = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, r0_1));
        r1_1 = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, r1_1));
        NC_EXL3_SCHED_BARRIER();
    };

    if (n_kt >= 4) {
        uint32_t w0 = ld_w(); uint32_t xa0, xb0; ld_x(xa0, xb0);
        uint32_t w1 = ld_w(); uint32_t xa1, xb1; ld_x(xa1, xb1);
        uint32_t w2 = ld_w(); uint32_t xa2, xb2; ld_x(xa2, xb2);
        uint32_t w3 = ld_w(); uint32_t xa3, xb3; ld_x(xa3, xb3);
        NC_EXL3_SCHED_BARRIER();

        // Clamped-soff 4-deep ring: ZERO extra loads when (n_kt & 3) == 0, ZERO dynamic drain loops!
        int kt = 0;
#pragma unroll 1
        for (; kt + 4 < n_kt; kt += 4) {
            consume_slot(w0, xa0, xb0, true);
            consume_slot(w1, xa1, xb1, true);
            consume_slot(w2, xa2, xb2, true);
            consume_slot(w3, xa3, xb3, true);
        }
        const int rem = n_kt - kt; // guaranteed in [1, 4]
#pragma unroll 1
        for (int t = 0; t < rem; ++t) {
            consume_slot(w0, xa0, xb0, false);
            w0 = w1; xa0 = xa1; xb0 = xb1;
            w1 = w2; xa1 = xa2; xb1 = xb2;
            w2 = w3; xa2 = xa3; xb2 = xb3;
        }
    } else {
#pragma unroll 1
        for (int t = 0; t < n_kt; ++t) {
            uint32_t w = ld_w();
            uint32_t xa, xb;
            ld_x(xa, xb);
            consume_slot(w, xa, xb, false);
        }
    }

    acc0_0 = r0_0; acc1_0 = r1_0;
    acc0_1 = r0_1; acc1_1 = r1_1;
}

template <int CNT, bool NT, bool BIAS_FREE>
static __device__ __forceinline__ void w83_splitk_tile_loop_2n_lds_d4(
#if NC_EXL3_HAS_RAW_BUF_LOAD
    nc_exl3_buf_rsrc_t wp_rsrc,
#else
    const uint32_t* __restrict__ wp0,
#endif
    const uint32_t* __restrict__ s_a1_u32,
    uint32_t kt_stride_bytes,
    int n_kt,
    int lane,
    int slice_u32,
    const W81LaneMeta215& m,
    float* acc0_0, float* acc1_0,
    float* acc0_1, float* acc1_1,
    uint32_t pre0, uint32_t pre1, uint32_t pre2, uint32_t pre3)
{
    static_assert(CNT >= 2 && CNT <= 6, "w83 LDS loop supports CNT in {2, 3, 4, 5, 6}");
    if (n_kt <= 0) return;

#if NC_EXL3_HAS_RAW_BUF_LOAD
    const uint32_t w_voff = m.lane_dw << 2;
    constexpr int W_AUX = NT ? 6 : 0;
    const uint32_t w_soff_last = static_cast<uint32_t>(n_kt - 1) * kt_stride_bytes;
    uint32_t w_soff = w83_min_u32(kt_stride_bytes * 4u, w_soff_last);
    auto ld_w = [&]() -> uint32_t {
        const uint32_t v = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, w_voff, w_soff, W_AUX);
        w_soff = w83_min_u32(w_soff + kt_stride_bytes, w_soff_last);
        return v;
    };
#else
    const size_t kt_stride = static_cast<size_t>(kt_stride_bytes >> 2);
    const uint32_t* wp_last = wp0 + static_cast<size_t>(n_kt - 1) * kt_stride + m.lane_dw;
    const uint32_t* wp = wp0 + static_cast<size_t>(min(4, n_kt - 1)) * kt_stride + m.lane_dw;
    auto ld_w = [&]() -> uint32_t {
        const uint32_t v = nc_exl3_ld_weight_global<NT>(wp);
        wp = (wp < wp_last) ? (wp + kt_stride) : wp_last;
        return v;
    };
#endif

    const uint32_t* x_base = s_a1_u32 + (lane & 3);
    const uint32_t row_u32 = static_cast<uint32_t>(slice_u32);
    uint32_t x_off = 0u;

    float r0_0[CNT], r1_0[CNT], r0_1[CNT], r1_1[CNT];
#pragma unroll
    for (int k = 0; k < CNT; ++k) {
        r0_0[k] = acc0_0[k]; r1_0[k] = acc1_0[k];
        r0_1[k] = acc0_1[k]; r1_1[k] = acc1_1[k];
    }

    uint32_t reg0 = pre0, reg1 = pre1, reg2 = pre2, reg3 = pre3;
    NC_EXL3_SCHED_BARRIER();

    auto consume_slot = [&](uint32_t& slot_reg, bool do_refill) {
        const uint32_t u0_a = w81_bpermute_u32(m.bperm_a0, slot_reg);
        const uint32_t u0_b = w81_bpermute_u32(m.bperm_b0, slot_reg);
        const uint32_t u1_a = w81_bpermute_u32(m.bperm_a1, slot_reg);
        const uint32_t u1_b = w81_bpermute_u32(m.bperm_b1, slot_reg);
        if (do_refill) {
            slot_reg = ld_w();
        }
        uint32_t b0[CNT], b1[CNT];
#pragma unroll
        for (int k = 0; k < CNT; ++k) {
            const uint32_t* xp = x_base + static_cast<uint32_t>(k) * row_u32 + x_off;
            b0[k] = xp[0];
            b1[k] = xp[4];
        }
        NC_EXL3_SCHED_BARRIER();
        uint32_t a0, a1, a2, a3;
        w81_dq8_215_from_words<BIAS_FREE>(u0_a, u0_b, m, a0, a1, a2, a3);
#pragma unroll
        for (int k = 0; k < CNT; ++k) {
            r0_0[k] = nc_exl3_dot2_f16_acc(a0, b0[k], nc_exl3_dot2_f16_acc(a2, b1[k], r0_0[k]));
            r1_0[k] = nc_exl3_dot2_f16_acc(a1, b0[k], nc_exl3_dot2_f16_acc(a3, b1[k], r1_0[k]));
        }
        NC_EXL3_SCHED_BARRIER();
        w81_dq8_215_from_words<BIAS_FREE>(u1_a, u1_b, m, a0, a1, a2, a3);
#pragma unroll
        for (int k = 0; k < CNT; ++k) {
            r0_1[k] = nc_exl3_dot2_f16_acc(a0, b0[k], nc_exl3_dot2_f16_acc(a2, b1[k], r0_1[k]));
            r1_1[k] = nc_exl3_dot2_f16_acc(a1, b0[k], nc_exl3_dot2_f16_acc(a3, b1[k], r1_1[k]));
        }
        x_off += 8u;
        NC_EXL3_SCHED_BARRIER();
    };

    // Clamped-soff 4-deep ring: s_waitcnt vmcnt(3) in steady-state, straight-line unrolled drain (no shift-loop vmcnt(0)!).
    int kt = 0;
#pragma unroll 1
    for (; kt + 4 < n_kt; kt += 4) {
        consume_slot(reg0, true);
        consume_slot(reg1, true);
        consume_slot(reg2, true);
        consume_slot(reg3, true);
    }
    const int rem = n_kt - kt; // guaranteed in [1, 4]
#pragma unroll 1
    for (int t = 0; t < rem; ++t) {
        consume_slot(reg0, false);
        reg0 = reg1;
        reg1 = reg2;
        reg2 = reg3;
    }

#pragma unroll
    for (int k = 0; k < CNT; ++k) {
        acc0_0[k] = r0_0[k]; acc1_0[k] = r1_0[k];
        acc0_1[k] = r0_1[k]; acc1_1[k] = r1_1[k];
    }
}

template <int BITS_MODE, int MAX_M, bool NT = true, bool FUSED_REDUCE = true, bool BIAS_FREE = true>
__global__ __launch_bounds__(128, (MAX_M <= 4) ? 16 : 1)
void w83_exl3_moe_w2_splitk_2n_pipe_kernel(
    const half* __restrict__ a1_rot,
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int FF, int L, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    const int32_t* __restrict__ other_num_uniq = nullptr,
    int other_arr_mult = 0,
    bool persistent = true)
{
    static_assert(BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215,
                  "w83_exl3_moe_w2_splitk_2n_pipe_kernel supports BITS_MODE in {2, 15, 215}");
    static_assert(MAX_M >= 2 && MAX_M <= 6,
                  "w83_exl3_moe_w2_splitk_2n_pipe_kernel targets decode M <= 6");
    extern __shared__ uint4 s_w2_smem_u4[];

    const int num_u = *plan.num_uniq;
    if (num_u <= 0) {
        if constexpr (FUSED_REDUCE) {
            const int n_other = other_num_uniq ? *other_num_uniq : 0;
            if (!add_to_y && n_other <= 0 && blockIdx.y == 0 && blockIdx.z == 0) {
                const int col = (blockIdx.x << 7) + threadIdx.x;
                if (col < L) {
                    for (int m = 0; m < M_out; ++m) {
                        y_out_f32[static_cast<size_t>(m) * static_cast<size_t>(L) + col] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int nb       = blockIdx.x;
    const int nt0      = (nb << 3) + (warp << 1);
    const int n_tiles  = L >> 4;
    const int total_kt = FF >> 4;
    const int kt_per   = (total_kt + k_grid - 1) / k_grid;

    const int total_uk = persistent ? (num_u * k_grid) : 1;
    const int start_uk = persistent ? static_cast<int>(blockIdx.y) : 0;
    const int step_uk  = persistent ? static_cast<int>(gridDim.y) : 1;
    int my_arr = 0;

    for (int uk = start_uk; uk < total_uk; uk += step_uk) {
        int uk_eff = uk;
        if (persistent && plan.uniq_idx != nullptr) {
            const int pass_idx = uk / step_uk;
            if (pass_idx & 1) {
                const int base_pass = pass_idx * step_uk;
                const int pass_end  = min(base_pass + step_uk, total_uk);
                uk_eff = (pass_end - 1) - (uk - base_pass);
            }
        }
        const int kp    = persistent ? (uk_eff % k_grid) : static_cast<int>(blockIdx.y);
        const int u_raw = persistent ? (uk_eff / k_grid) : static_cast<int>(blockIdx.z);
        if (!persistent && u_raw >= num_u) return;
        ++my_arr;
        const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : u_raw;

        const int e   = plan.uniq_e[u];
        const int cnt = plan.uniq_cnt[u];
        const bool valid_exp = (e >= 0 && e < E && cnt > 0 && experts[e].w2_trellis != nullptr);
        const int k_start    = kp * kt_per;
        const int k_end      = min(total_kt, k_start + kt_per);
        bool did_a1_lds      = false;

        if (valid_exp && k_start < k_end) {
            const Exl3MoeExpertDev& ex = experts[e];
            const int bits = ex.w2_bits;
            const bool bits_ok = (BITS_MODE == 2)  ? true
                               : (BITS_MODE == 15) ? true
                               : (bits == 2 || bits == 15);
            if (bits_ok && nt0 + 1 < n_tiles) {
                const int32_t* u_pairs = plan.uniq_pairs + u * EXL3_GRP_MAX_M;
                const uint32_t* a1_u32 = reinterpret_cast<const uint32_t*>(a1_rot);
                uint32_t* s_a1_u32     = reinterpret_cast<uint32_t*>(s_w2_smem_u4);
                const int n_kt         = k_end - k_start;
                const int slice_u32    = n_kt << 3;
                const W81LaneMeta215 meta = w81_make_lane_meta<BITS_MODE>(lane, bits == 2);

                const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
                const uint32_t* wp0 = trellis_u32 +
                    (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) *
                    static_cast<size_t>(meta.tile_u32);
                const uint32_t kt_stride_bytes = static_cast<uint32_t>(n_tiles) * (meta.tile_u32 << 2);
#if NC_EXL3_HAS_RAW_BUF_LOAD
                const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp0);
#endif

                float acc0_0[MAX_M], acc1_0[MAX_M], acc0_1[MAX_M], acc1_1[MAX_M];
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    acc0_0[m] = 0.0f; acc1_0[m] = 0.0f;
                    acc0_1[m] = 0.0f; acc1_1[m] = 0.0f;
                }

                if (cnt == 1) {
                    int32_t pid0 = u_pairs[0];
#if defined(__HIP_DEVICE_COMPILE__)
                    pid0 = __builtin_amdgcn_readfirstlane(pid0);
#endif
                    const uint32_t* x0_start_u32 =
                        a1_u32 + static_cast<size_t>(pid0) * static_cast<size_t>(FF >> 1) + (k_start << 3);
                    w83_splitk_tile_loop_2n_cnt1_d4<NT>(
#if NC_EXL3_HAS_RAW_BUF_LOAD
                        wp_rsrc,
#else
                        wp0,
#endif
                        x0_start_u32, kt_stride_bytes, n_kt, lane, meta,
                        acc0_0[0], acc1_0[0], acc0_1[0], acc1_1[0]);
                } else {
                    did_a1_lds = true;
                    // Issue trellis prefetch right after a1_rot staging loads (overlaps barrier & ds_store!).
                    w83_stage_a1_lds_pipe(s_a1_u32, a1_u32, u_pairs, cnt, FF >> 1, k_start << 3, slice_u32);
                    if (n_kt >= 4) {
                        uint32_t pre0, pre1, pre2, pre3;
#if NC_EXL3_HAS_RAW_BUF_LOAD
                        const uint32_t w_voff = meta.lane_dw << 2;
                        constexpr int W_AUX = NT ? 6 : 0;
                        pre0 = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, w_voff, 0u, W_AUX);
                        pre1 = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, w_voff, kt_stride_bytes, W_AUX);
                        pre2 = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, w_voff, kt_stride_bytes * 2u, W_AUX);
                        pre3 = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, w_voff, kt_stride_bytes * 3u, W_AUX);
#else
                        const size_t kt_stride = static_cast<size_t>(kt_stride_bytes >> 2);
                        pre0 = nc_exl3_ld_weight_global<NT>(wp0 + meta.lane_dw);
                        pre1 = nc_exl3_ld_weight_global<NT>(wp0 + kt_stride + meta.lane_dw);
                        pre2 = nc_exl3_ld_weight_global<NT>(wp0 + 2 * kt_stride + meta.lane_dw);
                        pre3 = nc_exl3_ld_weight_global<NT>(wp0 + 3 * kt_stride + meta.lane_dw);
#endif
                        w81_lds_barrier();

                        if (cnt == 2) {
                            w83_splitk_tile_loop_2n_lds_d4<2, NT, BIAS_FREE>(
#if NC_EXL3_HAS_RAW_BUF_LOAD
                                wp_rsrc,
#else
                                wp0,
#endif
                                s_a1_u32, kt_stride_bytes, n_kt, lane, slice_u32, meta,
                                acc0_0, acc1_0, acc0_1, acc1_1, pre0, pre1, pre2, pre3);
                        } else if constexpr (MAX_M >= 3) {
                            if (cnt == 3) {
                                w83_splitk_tile_loop_2n_lds_d4<3, NT, BIAS_FREE>(
#if NC_EXL3_HAS_RAW_BUF_LOAD
                                    wp_rsrc,
#else
                                    wp0,
#endif
                                    s_a1_u32, kt_stride_bytes, n_kt, lane, slice_u32, meta,
                                    acc0_0, acc1_0, acc0_1, acc1_1, pre0, pre1, pre2, pre3);
                            } else if constexpr (MAX_M >= 4) {
                                if (cnt == 4) {
                                    w83_splitk_tile_loop_2n_lds_d4<4, NT, BIAS_FREE>(
#if NC_EXL3_HAS_RAW_BUF_LOAD
                                        wp_rsrc,
#else
                                        wp0,
#endif
                                        s_a1_u32, kt_stride_bytes, n_kt, lane, slice_u32, meta,
                                        acc0_0, acc1_0, acc0_1, acc1_1, pre0, pre1, pre2, pre3);
                                } else if constexpr (MAX_M >= 5) {
                                    if (cnt == 5) {
                                        w83_splitk_tile_loop_2n_lds_d4<5, NT, BIAS_FREE>(
#if NC_EXL3_HAS_RAW_BUF_LOAD
                                            wp_rsrc,
#else
                                            wp0,
#endif
                                            s_a1_u32, kt_stride_bytes, n_kt, lane, slice_u32, meta,
                                            acc0_0, acc1_0, acc0_1, acc1_1, pre0, pre1, pre2, pre3);
                                    } else if constexpr (MAX_M >= 6) {
                                        if (cnt == 6) {
                                            w83_splitk_tile_loop_2n_lds_d4<6, NT, BIAS_FREE>(
#if NC_EXL3_HAS_RAW_BUF_LOAD
                                                wp_rsrc,
#else
                                                wp0,
#endif
                                                s_a1_u32, kt_stride_bytes, n_kt, lane, slice_u32, meta,
                                                acc0_0, acc1_0, acc0_1, acc1_1, pre0, pre1, pre2, pre3);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        w81_lds_barrier();
                        const uint32_t* x_base = s_a1_u32 + (lane & 3);
                        const uint32_t row_u32 = static_cast<uint32_t>(slice_u32);
#pragma unroll 1
                        for (int t = 0; t < n_kt; ++t) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                            const uint32_t w_reg = __builtin_amdgcn_raw_buffer_load_b32(
                                wp_rsrc, meta.lane_dw << 2, static_cast<uint32_t>(t) * kt_stride_bytes, NT ? 6 : 0);
#else
                            const uint32_t w_reg = nc_exl3_ld_weight_global<NT>(
                                wp0 + static_cast<size_t>(t) * static_cast<size_t>(kt_stride_bytes >> 2) + meta.lane_dw);
#endif
                            const uint32_t u0_a = w81_bpermute_u32(meta.bperm_a0, w_reg);
                            const uint32_t u0_b = w81_bpermute_u32(meta.bperm_b0, w_reg);
                            const uint32_t u1_a = w81_bpermute_u32(meta.bperm_a1, w_reg);
                            const uint32_t u1_b = w81_bpermute_u32(meta.bperm_b1, w_reg);
                            uint32_t a0, a1, a2, a3;
                            w81_dq8_215_from_words<BIAS_FREE>(u0_a, u0_b, meta, a0, a1, a2, a3);
                            for (int k = 0; k < cnt; ++k) {
                                const uint32_t* xp = x_base + static_cast<uint32_t>(k) * row_u32 + static_cast<uint32_t>(t << 3);
                                const uint32_t b0 = xp[0], b1 = xp[4];
                                acc0_0[k] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, acc0_0[k]));
                                acc1_0[k] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, acc1_0[k]));
                            }
                            w81_dq8_215_from_words<BIAS_FREE>(u1_a, u1_b, meta, a0, a1, a2, a3);
                            for (int k = 0; k < cnt; ++k) {
                                const uint32_t* xp = x_base + static_cast<uint32_t>(k) * row_u32 + static_cast<uint32_t>(t << 3);
                                const uint32_t b0 = xp[0], b1 = xp[4];
                                acc0_1[k] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, acc0_1[k]));
                                acc1_1[k] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, acc1_1[k]));
                            }
                        }
                    }
                }

#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < cnt) {
                        acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 1);
                        acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 2);
                        acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 1);
                        acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 2);
                        acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 1);
                        acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 2);
                        acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 1);
                        acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 2);
                        const int32_t pid_m = u_pairs[m];
                        if constexpr (BIAS_FREE) {
                            if (cnt > 1) {
                                const float xsum_m = nc_exl3_sum_x_u32_f16<true>(s_a1_u32 + m * slice_u32, slice_u32, lane);
                                acc0_0[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc0_0[m] * hf::EXL3_MUL1_KINV_F32);
                                acc1_0[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc1_0[m] * hf::EXL3_MUL1_KINV_F32);
                                acc0_1[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc0_1[m] * hf::EXL3_MUL1_KINV_F32);
                                acc1_1[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc1_1[m] * hf::EXL3_MUL1_KINV_F32);
                            }
                        }
                        if ((lane & 3) == 0) {
                            const int r = lane >> 2;
                            float* dst = partials +
                                (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid_m)) *
                                static_cast<size_t>(L) + (nt0 << 4);
                            dst[r]      = acc0_0[m];
                            dst[r + 8]  = acc1_0[m];
                            dst[r + 16] = acc0_1[m];
                            dst[r + 24] = acc1_1[m];
                        }
                    }
                }
            }
        }
        if (persistent && did_a1_lds && uk + step_uk < total_uk) {
            w81_lds_barrier();
        }
    }

    if constexpr (FUSED_REDUCE) {
        if (my_arr > 0) {
            const int n_other = other_num_uniq ? *other_num_uniq : 0;
            const int total_arr = (num_u + n_other * other_arr_mult) * k_grid;
            auto* s_acc = reinterpret_cast<float (*)[128]>(s_w2_smem_u4);
            nc_exl3_w2_fused_epilogue_sacc_n(
                s_acc, partials, topk_ids_out, topk_w_out, experts, y_out_f32,
                done_counters, nb, total_arr, my_arr, L, M_out, K_out, E, k_grid, add_to_y);
        }
    }
}

// ============================================================================
// Wave-92 Track 2: Isolated W2 cnt==1 do_a1_lds=true at DEPTH=2 (0 extra LDS)
//   + Graph-safe per-nb self-resetting atomic dynamic next_uk work-stealing.
//   Gated behind NEFON_EXL3_MOE_W2_W92_DYN_LDS (0=off, 1=cnt1_lds, 2=dyn_steal, 3=both).
//   Leaves W75 ALL_LDS, W81 UNIFIED, W83 W2_2N_PIPE, and default =0 100% untouched.
// ============================================================================
static __device__ __forceinline__ uint32_t w92_dyn_fetch_add_relaxed(uint32_t* p, uint32_t val) {
#if defined(__HIP_PLATFORM_AMD__)
    return __scoped_atomic_fetch_add(p, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#else
    return atomicAdd(p, val);
#endif
}

static __device__ __forceinline__ uint32_t w92_dyn_fetch_add_acq_rel(uint32_t* p, uint32_t val) {
#if defined(__HIP_PLATFORM_AMD__)
    return __scoped_atomic_fetch_add(p, val, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
    return atomicAdd(p, val);
#endif
}

static __device__ __forceinline__ void w92_dyn_store_release(uint32_t* p, uint32_t val) {
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_store_n(p, val, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
    *p = val;
#endif
}

template <int BITS_MODE, int MAX_M, bool NT = true, bool FUSED_REDUCE = true, bool VARA2 = true,
          bool BIAS_FREE = true, bool CNT1_LDS = false, bool DYN_STEAL = false>
__global__ __launch_bounds__(128, (MAX_M <= 4) ? 16 : 1)
void w92_exl3_moe_w2_splitk_2n_grouped_kernel(
    const half* __restrict__ a1_rot,                 // [total_pairs, FF]
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    float* __restrict__ partials,                    // [k_grid, total_pairs, L]
    int FF, int L, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    uint32_t* __restrict__ dyn_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    bool use_a1_lds = false,
    const int32_t* __restrict__ other_num_uniq = nullptr,
    int other_arr_mult = 0,
    bool persistent = true)
{
    static_assert(BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215,
                  "w92 W2 2n kernel requires uniform/mixed bits mode {2, 15, 215}");
    static_assert(MAX_M >= 2 && MAX_M <= 4,
                  "w92 W2 2n kernel targets decode MAX_M in {2, 3, 4}");
    static_assert(CNT1_LDS || DYN_STEAL,
                  "w92 W2 2n kernel expects at least one W92 sub-lever enabled");
    extern __shared__ uint4 s_w2_smem_u4[];
    __shared__ uint32_t s_dyn_uk[DYN_STEAL ? 2 : 1];

    const int num_u = *plan.num_uniq;
    const int total_arr_fused = FUSED_REDUCE
        ? ((num_u + (other_num_uniq ? *other_num_uniq : 0) * other_arr_mult) * k_grid)
        : 0;
    if (num_u <= 0) {
        if constexpr (FUSED_REDUCE) {
            // Preserve !add_to_y zero-output contract when every slot is sentinel -1 (e.g. CG-ASS all-dead step).
            if (!add_to_y && total_arr_fused <= 0 && blockIdx.y == 0 && blockIdx.z == 0) {
                const int col = (blockIdx.x << 7) + threadIdx.x;
                if (col < L) {
                    for (int m = 0; m < M_out; ++m) {
                        y_out_f32[static_cast<size_t>(m) * static_cast<size_t>(L) + col] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int nb       = blockIdx.x;
    const int nt0      = (nb << 3) + (warp << 1);
    const int n_tiles  = L >> 4;
    const int total_kt = FF >> 4;
    const int kt_per   = (total_kt + k_grid - 1) / k_grid;

    const int total_uk = (DYN_STEAL || persistent) ? (num_u * k_grid) : 1;
    const int step_uk  = (!DYN_STEAL && persistent) ? static_cast<int>(gridDim.y) : 1;

    int uk = persistent ? static_cast<int>(blockIdx.y) : 0;
    if constexpr (DYN_STEAL) {
        if (threadIdx.x == 0) {
            const uint32_t doff = static_cast<uint32_t>(nb) * static_cast<uint32_t>(w92::kW92W2DynCounterStride);
            s_dyn_uk[0] = w92_dyn_fetch_add_relaxed(dyn_counters + doff + w92::kW92W2DynOffNextUk, 1u);
        }
        __syncthreads();
        uk = static_cast<int>(s_dyn_uk[0]);
    }

    int my_arr = 0;
    while (static_cast<uint32_t>(uk) < static_cast<uint32_t>(total_uk)) {
        int uk_eff = uk;
        if constexpr (!DYN_STEAL) {
            if (persistent && plan.uniq_idx != nullptr) {
                const int pass_idx = uk / step_uk;
                if (pass_idx & 1) {
                    const int base_pass = pass_idx * step_uk;
                    const int pass_end  = min(base_pass + step_uk, total_uk);
                    uk_eff = (pass_end - 1) - (uk - base_pass);
                }
            }
        }
        const int kp    = (DYN_STEAL || persistent) ? (uk_eff % k_grid) : static_cast<int>(blockIdx.y);
        const int u_raw = (DYN_STEAL || persistent) ? (uk_eff / k_grid) : static_cast<int>(blockIdx.z);
        if (!DYN_STEAL && !persistent && u_raw >= num_u) return;
        ++my_arr;
        const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : u_raw;

        const int e   = plan.uniq_e[u];
        const int cnt = plan.uniq_cnt[u];
        const bool valid_exp = (e >= 0 && e < E && cnt > 0 && experts[e].w2_trellis != nullptr);
        const int k_start    = kp * kt_per;
        const int k_end      = min(total_kt, k_start + kt_per);
        bool did_a1_lds      = false;

        if (valid_exp && k_start < k_end) {
            const Exl3MoeExpertDev& ex = experts[e];
            const int32_t* pids = plan.uniq_pairs + u * EXL3_GRP_MAX_M;
            const uint32_t* a1_u32 = reinterpret_cast<const uint32_t*>(a1_rot);
            uint32_t* s_a1_u32     = reinterpret_cast<uint32_t*>(s_w2_smem_u4);
            const int slice_u32    = (k_end - k_start) << 3;
            const bool do_a1_lds   = CNT1_LDS ? true : (use_a1_lds && (cnt > 1));
            did_a1_lds = do_a1_lds;

            const uint32_t* trellis_u32 = (nt0 + 1 < n_tiles)
                ? nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis))
                : nullptr;
            uint32_t pre0 = 0u, pre1 = 0u;
            if constexpr (CNT1_LDS) {
                // Stage L2-hot a1_rot BEFORE trellis prefetch so ds_store_b128 never waits on GDDR6 vmcnt!
                nc_exl3_stage_a1_lds_tuned(s_a1_u32, a1_u32, pids, cnt, FF >> 1, k_start << 3, slice_u32);
            }
            if (trellis_u32 != nullptr) {
                const int n_kt_p = k_end - k_start;
                if (BITS_MODE == 2 || ex.w2_bits == 2) {
                    constexpr size_t T2 = static_cast<size_t>(hf::exl3_tile_u32(2));
                    const uint32_t* wp0 = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) * T2;
                    nc_exl3_prefetch2_pair_2n<2, NT>(wp0, static_cast<size_t>(n_tiles) * T2, n_kt_p, lane, pre0, pre1);
                } else if (BITS_MODE == 15 || ex.w2_bits == 15) {
                    constexpr size_t T15 = static_cast<size_t>(hf::exl3_tile_u32(15));
                    const uint32_t* wp0 = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) * T15;
                    nc_exl3_prefetch2_pair_2n<15, NT>(wp0, static_cast<size_t>(n_tiles) * T15, n_kt_p, lane, pre0, pre1);
                }
            }
            if constexpr (CNT1_LDS) {
                __syncthreads();
            } else if (do_a1_lds) {
                nc_exl3_stage_a1_lds(s_a1_u32, a1_u32, pids, cnt, FF >> 1, k_start << 3, slice_u32);
                __syncthreads();
            }

            if (nt0 + 1 < n_tiles) {
                float acc0_0[MAX_M], acc1_0[MAX_M], acc0_1[MAX_M], acc1_1[MAX_M];
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    acc0_0[m] = 0.0f; acc1_0[m] = 0.0f;
                    acc0_1[m] = 0.0f; acc1_1[m] = 0.0f;
                }

                auto run_w92_b = [&]<int B, bool LDS>() {
                    constexpr bool BF = BIAS_FREE && (B == 2 || B == 15);
                    const uint32_t* src_u32 = LDS ? s_a1_u32 : a1_u32;
                    if (cnt == 1) {
                        // Preserve Wave-64 / T-A13 containment: cnt==1 W2 stays BIAS_FREE=false.
                        // When CNT1_LDS=true, reads staged 1-row a1_rot from existing LDS at DEPTH=2 (0 extra LDS).
                        nc_exl3_splitk_tile_loop_2n_tuned<B, 1, NT, CNT1_LDS, false, true, 2>(
                            trellis_u32, CNT1_LDS ? s_a1_u32 : a1_u32, pids, 1, FF, n_tiles, nt0, k_start, k_end, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                    } else if (cnt == 2) {
                        nc_exl3_splitk_tile_loop_2n_tuned<B, 2, NT, LDS, BF, true, 2>(
                            trellis_u32, src_u32, pids, 2, FF, n_tiles, nt0, k_start, k_end, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                    } else if constexpr (MAX_M >= 3) {
                        if (cnt == 3) {
                            nc_exl3_splitk_tile_loop_2n_tuned<B, 3, NT, LDS, BF, true, 2>(
                                trellis_u32, src_u32, pids, 3, FF, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                        } else if constexpr (MAX_M >= 4) {
                            if (cnt == 4) {
                                nc_exl3_splitk_tile_loop_2n_tuned<B, 4, NT, LDS, BF, true, 2>(
                                    trellis_u32, src_u32, pids, 4, FF, n_tiles, nt0, k_start, k_end, lane,
                                    acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                            }
                        }
                    }
                };
                auto dispatch_w92_lds = [&]<bool LDS>() {
                    if constexpr (BITS_MODE == 2)       run_w92_b.template operator()<2, LDS>();
                    else if constexpr (BITS_MODE == 15) run_w92_b.template operator()<15, LDS>();
                    else {
                        if (ex.w2_bits == 2)       run_w92_b.template operator()<2, LDS>();
                        else if (ex.w2_bits == 15) run_w92_b.template operator()<15, LDS>();
                    }
                };
                if constexpr (CNT1_LDS) dispatch_w92_lds.template operator()<true>();
                else if (do_a1_lds)     dispatch_w92_lds.template operator()<true>();
                else                    dispatch_w92_lds.template operator()<false>();

#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < cnt) {
                        acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 1);
                        acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 2);
                        acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 1);
                        acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 2);
                        acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 1);
                        acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 2);
                        acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 1);
                        acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 2);
                        const int32_t pid_m = pids[m];
                        if constexpr (BIAS_FREE) {
                            if (cnt > 1) {
                                const float xsum_m = do_a1_lds
                                    ? nc_exl3_sum_x_u32_f16<true>(s_a1_u32 + m * slice_u32, slice_u32, lane)
                                    : nc_exl3_sum_x_u32_f16<false>(
                                          a1_u32 + static_cast<size_t>(pid_m) * static_cast<size_t>(FF >> 1) + (k_start << 3),
                                          slice_u32, lane);
                                acc0_0[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc0_0[m] * hf::EXL3_MUL1_KINV_F32);
                                acc1_0[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc1_0[m] * hf::EXL3_MUL1_KINV_F32);
                                acc0_1[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc0_1[m] * hf::EXL3_MUL1_KINV_F32);
                                acc1_1[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc1_1[m] * hf::EXL3_MUL1_KINV_F32);
                            }
                        }
                        if ((lane & 3) == 0) {
                            const int r = lane >> 2;
                            float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid_m)) * static_cast<size_t>(L) + (nt0 << 4);
                            dst[r]      = acc0_0[m];
                            dst[r + 8]  = acc1_0[m];
                            dst[r + 16] = acc0_1[m];
                            dst[r + 24] = acc1_1[m];
                        }
                    }
                }
            }
        }

        if constexpr (DYN_STEAL) {
            (void)did_a1_lds;
            const int slot_w = my_arr & 1;
            if (threadIdx.x == 0) {
                const uint32_t doff = static_cast<uint32_t>(nb) * static_cast<uint32_t>(w92::kW92W2DynCounterStride);
                s_dyn_uk[slot_w] = w92_dyn_fetch_add_relaxed(dyn_counters + doff + w92::kW92W2DynOffNextUk, 1u);
            }
            __syncthreads();
            uk = static_cast<int>(s_dyn_uk[slot_w]);
        } else {
            uk += step_uk;
            if (persistent && did_a1_lds && uk < total_uk) {
                __syncthreads();
            }
        }
    }

    if constexpr (DYN_STEAL) {
        if (threadIdx.x == 0) {
            uint32_t* const db = dyn_counters + static_cast<uint32_t>(nb) * static_cast<uint32_t>(w92::kW92W2DynCounterStride);
            w92::w92_w2_dyn_exit_and_reset(
                db + w92::kW92W2DynOffNextUk, db + w92::kW92W2DynOffExitCnt, gridDim.y,
                [](uint32_t* p, uint32_t v) { return w92_dyn_fetch_add_acq_rel(p, v); },
                [](uint32_t* p, uint32_t v) { w92_dyn_store_release(p, v); });
        }
    }

    if constexpr (FUSED_REDUCE) {
        if (my_arr > 0) {
            auto* s_acc = reinterpret_cast<float (*)[128]>(s_w2_smem_u4);
            nc_exl3_w2_fused_epilogue_sacc_n(
                s_acc, partials, topk_ids_out, topk_w_out, experts, y_out_f32,
                done_counters, nb, total_arr_fused, my_arr, L, M_out, K_out, E, k_grid, add_to_y);
        }
    }
}

} // namespace

namespace pool_detail {

template<bool NT, bool FUSED, bool VARA2>
void launch_w2_group_2n(const DecodeGroup& args)
{
    const auto pv = unpack(args.plan);
    const int env_2n_grid = nc_exl3_env_moe_2n_grid();
    const bool env_2n_tuned = nc_exl3_env_moe_2n_tuned();
    const bool env_w2_all_lds = nc_exl3_env_moe_w2_2n_all_lds();
    const bool env_w2_unified = nc_exl3_env_moe_w2_2n_unified();
    const bool env_w2_pipe    = nc_exl3_env_moe_w2_2n_pipe();
    const int  env_w2_w92     = nc_exl3_env_moe_w2_w92_dyn_lds();
    dispatch_mm(args.grp_max_m, [&](auto max_m_tag) {
        constexpr int MM = decltype(max_m_tag)::value;
        constexpr int MM_EXOTIC = (MM == 5 || MM == 6) ? EXL3_GRP_MAX_M : MM;
        const int p_uk_grp = nc_exl3_resolve_2n_w2_uk_grid(
            args.k_grid2, args.grp_u_cap, args.n_nb_w2, args.persist_target_ctas, env_2n_grid);
        const dim3 g_w2_2n(args.n_nb_w2,
                           args.use_persist_w2 ? p_uk_grp : args.k_grid2,
                           args.use_persist_w2 ? 1 : args.grp_u_cap);
        auto launch_w2_g2n = [&]<int BM, bool NB = false>() {
            if constexpr (NT && VARA2 && FUSED && (BM == 2 || BM == 15 || BM == 215)) {
                if constexpr (!NB && MM <= 6) {
                    if constexpr (MM >= 2 && (MM <= 4 || BM != 2)) {
                        if (env_w2_pipe && args.use_a1_lds && !env_w2_all_lds && args.use_bf_decode) {
                            w83_exl3_moe_w2_splitk_2n_pipe_kernel<BM, MM, NT, FUSED, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                                args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                                args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                                args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                            return;
                        }
                    }
                    if constexpr (MM >= 2) {
                        if (env_2n_tuned && args.use_a1_lds && !env_w2_all_lds && env_w2_unified && args.use_bf_decode) {
                            w81_exl3_moe_w2_splitk_2n_unified_kernel<BM, MM, NT, FUSED, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                                args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                                args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                                args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                            return;
                        }
                    }
                    if (env_2n_tuned && args.use_a1_lds && (env_w2_all_lds || MM > 4) && args.use_bf_decode) {
                        nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<BM, MM, NT, FUSED, VARA2, true, false, true, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                            args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                            args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                            args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                        return;
                    }
                    if (env_2n_tuned && args.use_a1_lds && (env_w2_all_lds || MM > 4)) {
                        nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<BM, MM, NT, FUSED, VARA2, false, false, true, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                            args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                            args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                            args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                        return;
                    }
                    if constexpr (MM <= 4) {
                        if constexpr (MM >= 2) {
                            if (env_2n_tuned && env_w2_w92 != 0 && !env_w2_all_lds && !env_w2_pipe && !env_w2_unified && args.use_bf_decode) {
                                const bool w92_c1 = w92::w92_w2_use_cnt1_lds(env_w2_w92, args.use_a1_lds);
                                const bool w92_ds = w92::w92_w2_use_dyn_steal(env_w2_w92, args.use_persist_w2, args.dyn_counters != nullptr);
                                if (w92_c1 && w92_ds) {
                                    w92_exl3_moe_w2_splitk_2n_grouped_kernel<BM, MM, NT, FUSED, VARA2, true, true, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                                        args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.dyn_counters, args.M, args.K, args.add_to_y,
                                        args.use_a1_lds, args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                                    return;
                                }
                                if (w92_c1) {
                                    w92_exl3_moe_w2_splitk_2n_grouped_kernel<BM, MM, NT, FUSED, VARA2, true, true, false><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                                        args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.dyn_counters, args.M, args.K, args.add_to_y,
                                        args.use_a1_lds, args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                                    return;
                                }
                                if (w92_ds) {
                                    w92_exl3_moe_w2_splitk_2n_grouped_kernel<BM, MM, NT, FUSED, VARA2, true, false, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                                        args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.dyn_counters, args.M, args.K, args.add_to_y,
                                        args.use_a1_lds, args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                                    return;
                                }
                            }
                        }
                        if (env_2n_tuned && args.use_bf_decode) {
                            nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<BM, MM, NT, FUSED, VARA2, true, false, true, false><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                                args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                                args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                                args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                            return;
                        }
                        if (env_2n_tuned) {
                            nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<BM, MM, NT, FUSED, VARA2, false, false, true, false><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                                args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                                args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                                args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                            return;
                        }
                    }
                }
                if (args.use_bf_decode) {
                    nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<BM, MM, NT, FUSED, VARA2, true, NB><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                        args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                        args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                    return;
                }
            }
            nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<BM, MM, NT, FUSED, VARA2, false, NB><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
        };
        if (args.use_nblock_outer) launch_w2_g2n.template operator()<215, true>();
        else switch (args.w2_mode) {
            case 2:   launch_w2_g2n.template operator()<2>(); break;
            case 3:
                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<3, MM_EXOTIC, NT, FUSED, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                    args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                    args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                break;
            case 15:  launch_w2_g2n.template operator()<15>(); break;
            case 23:
                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<23, MM_EXOTIC, NT, FUSED, VARA2><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                    args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                    args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                break;
            case 215: launch_w2_g2n.template operator()<215>(); break;
            case 253:
                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<253, MM_EXOTIC, NT, FUSED, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                    args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                    args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                break;
            default:
                if constexpr (MM <= 4) {
                    nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<0, MM, NT, FUSED, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                        args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                        args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                }
                break;
        }
    });
}

template void launch_w2_group_2n<false, false, false>(const DecodeGroup&);
template void launch_w2_group_2n<false, false, true>(const DecodeGroup&);
template void launch_w2_group_2n<false, true, true>(const DecodeGroup&);
template void launch_w2_group_2n<true, false, false>(const DecodeGroup&);
template void launch_w2_group_2n<true, false, true>(const DecodeGroup&);
template void launch_w2_group_2n<true, true, true>(const DecodeGroup&);

} // namespace pool_detail
} // namespace hf::nemochonk
