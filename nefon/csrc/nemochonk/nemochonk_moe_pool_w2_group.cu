#include "nemochonk_moe_pool_internal.cuh"

namespace hf::nemochonk {
namespace {

// Grouped Split-K W2 GEMV for M=2..8: loads & dequantizes W2 trellis ONCE across cnt <= MAX_M tokens!
// Supports optional LDS-staging of CTA's a1_rot slice, X_PREFETCH register ring, and FUSED_REDUCE epilogue.
template <int BITS_MODE, int MAX_M, bool NT = false, bool FUSED_REDUCE = false, bool VARA2 = true>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w2_splitk_grouped_kernel(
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
    int other_arr_mult = 0)
{
    extern __shared__ uint4 s_w2_smem_u4[];

    const int u_raw = blockIdx.z;
    const int num_u = *plan.num_uniq;
    if (num_u <= 0) {
        if constexpr (FUSED_REDUCE) {
            const int n_other = other_num_uniq ? *other_num_uniq : 0;
            // Preserve !add_to_y zero-output contract when every slot is sentinel -1 (e.g. CG-ASS all-dead step).
            if (!add_to_y && n_other <= 0 && u_raw == 0 && blockIdx.y == 0 && (blockIdx.x & 1) == 0) {
                const int col = ((blockIdx.x >> 1) << 7) + threadIdx.x;
                if (col < L) {
                    for (int m = 0; m < M_out; ++m) {
                        y_out_f32[static_cast<size_t>(m) * static_cast<size_t>(L) + col] = 0.0f;
                    }
                }
            }
        }
        return;
    }
    if (u_raw >= num_u) return;
    const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : u_raw;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt   = blockIdx.x * 4 + warp;
    const int kp   = blockIdx.y;
    const int n_tiles = L >> 4;

    const int e   = plan.uniq_e[u];
    const int cnt = plan.uniq_cnt[u];
    const bool valid_exp = (e >= 0 && e < E && cnt > 0 && experts[e].w2_trellis != nullptr);
    const int total_kt = FF >> 4;
    const int kt_per   = (total_kt + k_grid - 1) / k_grid;
    const int k_start  = kp * kt_per;
    const int k_end    = min(total_kt, k_start + kt_per);

    if (valid_exp && k_start < k_end) {
        const Exl3MoeExpertDev& ex = experts[e];
        int32_t pair_ids[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            pair_ids[m] = (m < cnt) ? plan.uniq_pairs[u * EXL3_GRP_MAX_M + m] : 0;
        }

        const uint32_t* a1_u32 = reinterpret_cast<const uint32_t*>(a1_rot);
        uint32_t* s_a1_u32 = reinterpret_cast<uint32_t*>(s_w2_smem_u4);
        const int slice_u32 = (k_end - k_start) << 3;
        const bool do_a1_lds = use_a1_lds && (cnt > 1);
        if (do_a1_lds) {
            nc_exl3_stage_a1_lds(s_a1_u32, a1_u32, pair_ids, cnt, FF >> 1, k_start << 3, slice_u32);
            __syncthreads();
        }

        if (nt < n_tiles) {
            const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
            float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }

            auto run_loop = [&]<bool XP, bool LDS>() {
                const uint32_t* src_u32 = LDS ? s_a1_u32 : a1_u32;
                if (cnt == 1) {
                    const uint32_t* x0_u32 = a1_u32 + static_cast<size_t>(pair_ids[0]) * static_cast<size_t>(FF >> 1);
                    auto run_1 = [&]<int B>() {
                        nc_exl3_splitk_tile_loop<B, NT, VARA2>(trellis_u32, x0_u32, n_tiles, nt, k_start, k_end, lane, acc0[0], acc1[0]);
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
                        nc_exl3_splitk_tile_loop_grouped<B, MAX_M, NT, XP, LDS, VARA2>(
                            trellis_u32, src_u32, pair_ids, cnt, FF, n_tiles, nt, k_start, k_end, lane, acc0, acc1, slice_u32);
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
            if (do_a1_lds) {
                if (x_prefetch) run_loop.template operator()<true, true>();
                else            run_loop.template operator()<false, true>();
            } else {
                if (x_prefetch) run_loop.template operator()<true, false>();
                else            run_loop.template operator()<false, false>();
            }

#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < cnt) {
                    acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 1);
                    acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 2);
                    acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 1);
                    acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 2);
                    if ((lane & 3) == 0) {
                        const int r = lane >> 2;
                        float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair_ids[m])) * static_cast<size_t>(L) + (nt << 4);
                        dst[r]     = acc0[m];
                        dst[r + 8] = acc1[m];
                    }
                }
            }
        }
    }

    if constexpr (FUSED_REDUCE) {
        const int n_other = other_num_uniq ? *other_num_uniq : 0;
        const int total_arr = (num_u * 2 + n_other * other_arr_mult) * k_grid;
        auto* s_acc = reinterpret_cast<float (*)[128]>(s_w2_smem_u4);
        nc_exl3_w2_fused_epilogue_sacc(
            s_acc, partials, topk_ids_out, topk_w_out, experts, y_out_f32,
            done_counters, blockIdx.x >> 1, total_arr, L, M_out, K_out, E, k_grid, add_to_y);
    }
}

} // namespace

namespace pool_detail {

template<bool NT, bool FUSED, bool VARA2>
void launch_w2_group(const DecodeGroup& args)
{
    const auto pv = unpack(args.plan);
    dispatch_mm(args.grp_max_m, [&](auto max_m_tag) {
        constexpr int MM_RAW = decltype(max_m_tag)::value;
        constexpr int MM = (MM_RAW == 5 || MM_RAW == 6) ? EXL3_GRP_MAX_M : MM_RAW;
        switch (args.w2_mode) {
            case 2:
                nemochonk_exl3_moe_w2_splitk_grouped_kernel<2, MM, NT, FUSED, VARA2><<<args.g_w2, 128, args.w2_grp_smem, args.compute_stream>>>(
                    args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                    args.w2_grp_other_n, args.w2_grp_other_m);
                break;
            case 3:
                nemochonk_exl3_moe_w2_splitk_grouped_kernel<3, MM, NT, FUSED, true><<<args.g_w2, 128, args.w2_grp_smem, args.compute_stream>>>(
                    args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                    args.w2_grp_other_n, args.w2_grp_other_m);
                break;
            case 15:
                nemochonk_exl3_moe_w2_splitk_grouped_kernel<15, MM, NT, FUSED, true><<<args.g_w2, 128, args.w2_grp_smem, args.compute_stream>>>(
                    args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                    args.w2_grp_other_n, args.w2_grp_other_m);
                break;
            case 23:
                nemochonk_exl3_moe_w2_splitk_grouped_kernel<23, MM, NT, FUSED, VARA2><<<args.g_w2, 128, args.w2_grp_smem, args.compute_stream>>>(
                    args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                    args.w2_grp_other_n, args.w2_grp_other_m);
                break;
            case 215:
                nemochonk_exl3_moe_w2_splitk_grouped_kernel<215, MM, NT, FUSED, VARA2><<<args.g_w2, 128, args.w2_grp_smem, args.compute_stream>>>(
                    args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                    args.w2_grp_other_n, args.w2_grp_other_m);
                break;
            case 253:
                nemochonk_exl3_moe_w2_splitk_grouped_kernel<253, MM, NT, FUSED, true><<<args.g_w2, 128, args.w2_grp_smem, args.compute_stream>>>(
                    args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                    args.w2_grp_other_n, args.w2_grp_other_m);
                break;
            default:
                nemochonk_exl3_moe_w2_splitk_grouped_kernel<0, MM, NT, FUSED, true><<<args.g_w2, 128, args.w2_grp_smem, args.compute_stream>>>(
                    args.a1_rot, pv, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y, args.use_a1_lds, args.xpref,
                    args.w2_grp_other_n, args.w2_grp_other_m);
                break;
        }
    });
}

template void launch_w2_group<false, false, false>(const DecodeGroup&);
template void launch_w2_group<false, false, true>(const DecodeGroup&);
template void launch_w2_group<false, true, true>(const DecodeGroup&);
template void launch_w2_group<true, false, false>(const DecodeGroup&);
template void launch_w2_group<true, false, true>(const DecodeGroup&);
template void launch_w2_group<true, true, true>(const DecodeGroup&);

void launch_scalar_w2(const ScalarW2& args)
{
    const auto plan_view = unpack(args.plan);
    switch (args.w2_mode) {
        case 2:
            nemochonk_exl3_moe_w2_splitk_grouped_kernel<2, EXL3_GRP_MAX_M, false><<<args.g_w2, 128, 0, args.compute_stream>>>(
                args.d_a1_rot, plan_view, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 3:
            nemochonk_exl3_moe_w2_splitk_grouped_kernel<3, EXL3_GRP_MAX_M, false><<<args.g_w2, 128, 0, args.compute_stream>>>(
                args.d_a1_rot, plan_view, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 15:
            nemochonk_exl3_moe_w2_splitk_grouped_kernel<15, EXL3_GRP_MAX_M, false><<<args.g_w2, 128, 0, args.compute_stream>>>(
                args.d_a1_rot, plan_view, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 23:
            nemochonk_exl3_moe_w2_splitk_grouped_kernel<23, EXL3_GRP_MAX_M, false><<<args.g_w2, 128, 0, args.compute_stream>>>(
                args.d_a1_rot, plan_view, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        case 215:
            nemochonk_exl3_moe_w2_splitk_grouped_kernel<215, EXL3_GRP_MAX_M, false><<<args.g_w2, 128, 0, args.compute_stream>>>(
                args.d_a1_rot, plan_view, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
        default:
            nemochonk_exl3_moe_w2_splitk_grouped_kernel<0, EXL3_GRP_MAX_M, false><<<args.g_w2, 128, 0, args.compute_stream>>>(
                args.d_a1_rot, plan_view, args.d_experts, args.d_partials, args.FF, args.L, args.tp, args.E, args.k_grid2);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace pool_detail
} // namespace hf::nemochonk
