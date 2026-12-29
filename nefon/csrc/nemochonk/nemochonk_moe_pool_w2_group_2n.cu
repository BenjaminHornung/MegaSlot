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
    if (num_u <= 0) {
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
    const int n_tiles = L >> 4;
    const int total_kt = FF >> 4;
    const int kt_per   = NB_OUTER ? ((((total_kt >> 3) + k_grid - 1) / k_grid) << 3)
                                  : ((total_kt + k_grid - 1) / k_grid);

    const int total_uk = persistent ? (num_u * k_grid) : 1;
    const int start_uk = persistent ? static_cast<int>(blockIdx.y) : 0;
    const int step_uk  = persistent ? static_cast<int>(gridDim.y) : 1;
    int my_arr = 0;
    for (int uk = start_uk; uk < total_uk; uk += step_uk) {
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
                            // For MAX_M > 4, disable DEEP15 on cnt==1 to avoid inflating VGPR/SGPR of
                            // the grouped kernel (keeps M <= 4 100% identical).
                            nc_exl3_splitk_tile_loop_2n<B, NT, VARA2, (MAX_M <= 4), false>(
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
            const int n_other = other_num_uniq ? *other_num_uniq : 0;
            const int total_arr = (num_u + n_other * other_arr_mult) * k_grid;
            auto* s_acc = reinterpret_cast<float (*)[128]>(s_w2_smem_u4);
            nc_exl3_w2_fused_epilogue_sacc_n(
                s_acc, partials, topk_ids_out, topk_w_out, experts, y_out_f32,
                done_counters, nb, total_arr, my_arr, L, M_out, K_out, E, k_grid, add_to_y);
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
    dispatch_mm(args.grp_max_m, [&](auto max_m_tag) {
        constexpr int MM = decltype(max_m_tag)::value;
        const int p_uk_grp = nc_exl3_resolve_2n_w2_uk_grid(
            args.k_grid2, args.grp_u_cap, args.n_nb_w2, args.persist_target_ctas, env_2n_grid);
        const dim3 g_w2_2n(args.n_nb_w2,
                           args.use_persist_w2 ? p_uk_grp : args.k_grid2,
                           args.use_persist_w2 ? 1 : args.grp_u_cap);
        auto launch_w2_g2n = [&]<int BM, bool NB = false>() {
            if constexpr (NT && VARA2 && FUSED && (BM == 2 || BM == 15 || BM == 215)) {
                if constexpr (!NB && MM <= 4) {
                    if (env_2n_tuned && args.use_a1_lds && env_w2_all_lds && args.use_bf_decode) {
                        nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<BM, MM, NT, FUSED, VARA2, true, false, true, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                            args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                            args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                            args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                        return;
                    }
                    if (env_2n_tuned && args.use_a1_lds && env_w2_all_lds) {
                        nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<BM, MM, NT, FUSED, VARA2, false, false, true, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                            args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                            args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                            args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                        return;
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
                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<3, MM, NT, FUSED, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                    args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                    args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                break;
            case 15:  launch_w2_g2n.template operator()<15>(); break;
            case 23:
                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<23, MM, NT, FUSED, VARA2><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
                    args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                    args.w2_grp_other_n, args.w2_grp_other_m, args.use_persist_w2);
                break;
            case 215: launch_w2_g2n.template operator()<215>(); break;
            case 253:
                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<253, MM, NT, FUSED, true><<<g_w2_2n, 128, args.w2_grp_smem, args.compute_stream>>>(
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
