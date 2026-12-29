#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// Wave-84 Track E: Shared host/device helpers for non-hot routed-MoE prefill optimization.
//   - NEFON_EXL3_MOE_PF_W84_OPT=0       : 4-band descending LPT bucket ordering inside tile-group
//                                         builder (bit-exact, 0 extra launches, 0 extra VRAM).
//   - NEFON_EXL3_MOE_PF_W1_IU8_BM128=0  : extend routed-MoE prefill W1 Direct-IU8 across ALL
//                                         non-hot tiles via 3-bucket BM=256 / BM=128 (32 KiB LDS)
//                                         / BM=64 (24 KiB LDS, 256T).
// Pure header with zero HIP/CUDA hard dependency so it compiles identically under g++ ASan/UBSan.

#if defined(__CUDACC__) || defined(__HIPCC__)
#define W84_HD __host__ __device__ __forceinline__
#else
#define W84_HD inline
#endif

namespace hf::nemochonk::w84 {

// LPT priority band for a hot BM=256 pair whose second tile holds cnt1 pairs (0 = launch first).
W84_HD int w84_lpt_band_bm256(int cnt1) noexcept {
    return (cnt1 >= 65) ? 0 : 1;
}

// LPT priority band for a non-hot single tile holding cnt0 in [1, 128] pairs (0 = launch first).
//   combined == true  (BM=0, bucket 0 holds 1..128): 0=[97..128], 1=[65..96], 2=[33..64], 3=[1..32]
//   combined == false (3-bkt, b1=65..128, b0=1..64):
//     inside b1: 0=[97..128], 1=[65..96]
//     inside b0: 0=[33..64],  1=[1..32]
W84_HD int w84_lpt_band_nonhot(int cnt0, bool combined) noexcept {
    if (combined) {
        if (cnt0 > 96) return 0;
        if (cnt0 > 64) return 1;
        if (cnt0 > 32) return 2;
        return 3;
    }
    if (cnt0 > 64) return (cnt0 > 96) ? 0 : 1;
    return (cnt0 > 32) ? 0 : 1;
}

struct W84BucketPlanResult {
    int n_bkt[3] = {0, 0, 0};
    std::vector<int32_t> bkt_idx[3];
};

// Pure-CPU reference matching nemochonk_exl3_moe_build_tile_groups_kernel's bucket + LPT logic
// over one contiguous tile group [start_t, end_t).
inline W84BucketPlanResult w84_build_tile_group_bucket_lpt(
    const int32_t* tile_e,
    const int32_t* tile_cnt,
    const int32_t* tile_ord,
    int start_t,
    int end_t,
    bool pair_hot,
    int hot_min_pairs,
    bool combine_non_hot,
    bool lpt_bkt_sort)
{
    W84BucketPlanResult res;
    if (!tile_e || !tile_cnt || !tile_ord || start_t >= end_t) return res;
    const int e0 = tile_e[start_t];
    const int ord0 = tile_ord[start_t];
    auto pair_first = [&](int i) -> bool {
        if (!pair_hot || i < start_t || i + 1 >= end_t) return false;
        const int e = tile_e[i];
        if (tile_e[i + 1] != e || tile_cnt[i + 1] < hot_min_pairs - 128) return false;
        return ((tile_ord[i] - (e == e0 ? ord0 : 0)) & 1) == 0;
    };

    const int n_bands = lpt_bkt_sort ? (combine_non_hot ? 4 : 2) : 1;
    for (int band = 0; band < n_bands; ++band) {
        for (int i = start_t; i < end_t; ++i) {
            int b = -1;
            if (pair_first(i)) {
                if (!lpt_bkt_sort || (band < 2 && w84_lpt_band_bm256(tile_cnt[i + 1]) == band)) b = 2;
            } else if (!pair_first(i - 1)) {
                const int c0 = tile_cnt[i];
                if (combine_non_hot) {
                    if (!lpt_bkt_sort || w84_lpt_band_nonhot(c0, true) == band) b = 0;
                } else {
                    const int bk = (c0 > 64) ? 1 : 0;
                    if (!lpt_bkt_sort || (band < 2 && w84_lpt_band_nonhot(c0, false) == band)) b = bk;
                }
            }
            if (b >= 0) {
                res.bkt_idx[b].push_back(i);
                ++res.n_bkt[b];
            }
        }
    }
    return res;
}

struct W84W1PolicyInput {
    bool use_tm128 = false;
    bool use_bf = false;
    bool use_nblock_outer = false;
    bool env_bm256 = false;
    bool w2_iu8_215_unified_shape = false;
    int  env_split_bm = 0;           // 0..3
    int  w1_mode = 0;
    int  w2_mode = 0;
    int  FF = 0;
    int  L = 0;
    int  E = 0;
    int  K = 0;
    int  bm256_tiles_grid = 0;
    int  bkt_tiles_grid = 0;
    int  grp_tiles_grid = 0;
    bool env_w1_iu8 = false;         // NEFON_EXL3_MOE_PF_W1_IU8
    bool env_w1_iu8_b0 = false;      // NEFON_EXL3_MOE_PF_W1_IU8_B0
    bool env_w1_iu8_bm128 = false;   // NEFON_EXL3_MOE_PF_W1_IU8_BM128
    bool env_epi2 = true;            // exl3_mr_wht_i8_epi2_enabled()
    bool is_gfx12 = false;
    bool ptrs_ok_common = true;
    bool x_rot_aligned16 = true;
    bool a1_aligned16 = true;
    bool b0_ptrs_ok = true;
    bool b1_ptrs_ok = true;
};

struct W84W1PolicyOutput {
    bool use_bm256 = false;
    bool bm256_3bkt = false;
    bool combine_non_hot = false;
    bool use_w1_iu8 = false;
    bool use_w1_iu8_b1 = false;      // bucket(1) BM=128 Direct-IU8 (3bkt only)
    bool use_w1_iu8_b0 = false;      // bucket(0) Direct-IU8
    bool w1_b0_is_bm64 = false;      // true -> launch BM=64 kernel; false -> launch BM=128 kernel
    bool prerot_f16_b2 = false;
    bool prerot_f16_b1 = false;
    bool prerot_f16_b0 = false;
    int  subprof_w1_i8_b0 = 0;       // 0=FP16, 1=b0 BM=128, 2=b1 BM=128 + b0 BM=64
};

// Exact mirror of nemochonk_moe_pool.cu's W1 bucket dispatch decision.
inline W84W1PolicyOutput w84_select_w1_bkt_policy(const W84W1PolicyInput& in) noexcept {
    W84W1PolicyOutput out;
    const bool iu8_base_env = in.env_w1_iu8 && !in.is_gfx12 && in.env_epi2 &&
                              (in.FF == 4096) && (in.L == 768) && (in.E > 0);
    const bool use_bm256_pre = (in.env_bm256 || in.w2_iu8_215_unified_shape) &&
                               in.use_tm128 && in.use_bf && in.w1_mode != 0 && in.w2_mode != 0;
    const bool bm128_3bkt_shape =
        in.env_w1_iu8_bm128 && !in.use_nblock_outer && use_bm256_pre &&
        (in.w1_mode == 2) && iu8_base_env && (in.bkt_tiles_grid > 0);
    out.use_bm256 = use_bm256_pre;
    out.bm256_3bkt = use_bm256_pre &&
                     ((in.env_split_bm == 3) || in.w2_iu8_215_unified_shape || bm128_3bkt_shape);
    out.combine_non_hot = out.use_bm256 && !out.bm256_3bkt;

    const bool ptrs_ok = in.ptrs_ok_common && (in.K > 0) && in.x_rot_aligned16 && in.a1_aligned16;
    out.use_w1_iu8 = !in.use_nblock_outer && out.use_bm256 && in.use_bf &&
                     (in.w1_mode == 2) && ptrs_ok && iu8_base_env && (in.bm256_tiles_grid > 0);
    const int b0_grid = out.bm256_3bkt ? in.bkt_tiles_grid : in.grp_tiles_grid;
    const bool b1_elig = (in.env_w1_iu8_b0 || in.env_w1_iu8_bm128) && in.env_w1_iu8_bm128;
    const bool b0_bm64_elig = in.env_w1_iu8_bm128 && out.bm256_3bkt;

    out.use_w1_iu8_b1 = out.use_w1_iu8 && out.bm256_3bkt && (in.bkt_tiles_grid > 0) &&
                        in.b1_ptrs_ok && b1_elig;
    out.w1_b0_is_bm64 = b0_bm64_elig;
    out.use_w1_iu8_b0 = out.use_w1_iu8 && (b0_grid > 0) && in.b0_ptrs_ok &&
                        (out.w1_b0_is_bm64 ? in.env_w1_iu8_bm128
                                           : (in.env_w1_iu8_b0 || in.env_w1_iu8_bm128));

    if (!out.use_w1_iu8) {
        out.prerot_f16_b2 = true;
        out.prerot_f16_b1 = out.bm256_3bkt;
        out.prerot_f16_b0 = true;
    } else if (out.bm256_3bkt) {
        out.prerot_f16_b1 = !out.use_w1_iu8_b1;
        out.prerot_f16_b0 = !out.use_w1_iu8_b0;
    } else {
        out.prerot_f16_b0 = !out.use_w1_iu8_b0;
    }
    if (out.use_w1_iu8_b1 && out.use_w1_iu8_b0 && out.w1_b0_is_bm64) {
        out.subprof_w1_i8_b0 = 2;
    } else if (out.use_w1_iu8_b0) {
        out.subprof_w1_i8_b0 = 1;
    } else {
        out.subprof_w1_i8_b0 = 0;
    }
    return out;
}

// Analytical prefill throughput projection helper grounded in w80b_pf_ref [M] wall & subprof.
inline double w84_project_prefill_tps(
    int tokens,
    double ref_wall_ms,
    double moe_delta_ms_per_4096) noexcept
{
    if (tokens <= 0 || ref_wall_ms <= 0.0) return 0.0;
    const double sbs = static_cast<double>(tokens) / 4096.0;
    const double proj_wall = std::max(1.0, ref_wall_ms + sbs * moe_delta_ms_per_4096);
    return 1000.0 * static_cast<double>(tokens) / proj_wall;
}

} // namespace hf::nemochonk::w84

#undef W84_HD
