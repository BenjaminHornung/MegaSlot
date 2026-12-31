#pragma once
// ============================================================================
// Wave-112 Track C: Pure C++20 Prefill MoE / W58 / Box64 Turbo Planners
//
// Zero CUDA/HIP runtime dependencies so both nemochonk_moe_pool.cu (HIP/CUDA)
// and ASan+UBSan C++20 CPU unit tests share the exact production math.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hf::nemochonk::w112_prefill {

inline constexpr int kW58PlanBlocks = 48;
inline constexpr int kW58PlanExperts = 512;
inline constexpr int kW58RegCacheMaxPairsPerThread = 4;
inline constexpr int kW58RegCacheMaxTotalPairs = kW58PlanBlocks * 256 * kW58RegCacheMaxPairsPerThread; // 49,152

// GFX1100 (RX 7900 XTX) physical geometry: 96 CUs = 48 WGPs.
inline constexpr int kGfx1100Wgps = 48;
inline constexpr int kCoreFF = 4096;
inline constexpr int kCoreL = 768;

// Occupancy-aware grid_u caps (all W1/W2 IU8 & DB kernels grid-stride over u_raw < n_uniq).
// W1 launches (FF >> 7) = 32 CTAs per tile, while prerot_x_i8 launches grid_u CTAs total.
// Keeping W1 grid_u >= 48 saturates all 48 WGPs in prerot_x_i8 and launches >= 1,536 CTAs
// (8.5-16 full waves) in W1 GEMM while cutting empty-CTA launch/retire burn 2.5x-5x.
// W2 launches (L >> 7) = 6 CTAs per tile:
//   - BM=256 (2 CTAs/WGP = 96 slots): 64 * 6 = 384 CTAs = 4.0 waves
//   - BM=128 (2-4 CTAs/WGP = 96-192 slots): 96 * 6 = 576 CTAs = 3.0-6.0 waves
//   - BM=64  (5 CTAs/WGP = 240 slots): 128 * 6 = 768 CTAs = 3.2 waves
inline constexpr int kW1GridCapBm256 = 48;
inline constexpr int kW1GridCapBm128 = 64;
inline constexpr int kW1GridCapBm64  = 64;
inline constexpr int kW2GridCapBm256 = 64;
inline constexpr int kW2GridCapBm128 = 96;
inline constexpr int kW2GridCapBm64  = 128;

// Exact check whether every CTA/wave slice in W58 covers <= 4 columns so p2_scan_scatter
// can buffer all expert IDs in 4 registers per thread and skip the 2nd global ids pass.
[[nodiscard]] inline constexpr bool w58_p2_reg_cache_eligible(int total_pairs) noexcept {
    if (total_pairs <= 0 || total_pairs > kW58RegCacheMaxTotalPairs) return false;
    const int columns = ((total_pairs + 4095) >> 12) * 16;
    // Maximum slice width across part in [0..47] is ceil(columns / 48).
    return ((columns + kW58PlanBlocks - 1) / kW58PlanBlocks) <= kW58RegCacheMaxPairsPerThread;
}

[[nodiscard]] inline constexpr int w58_max_slice_cols(int total_pairs) noexcept {
    if (total_pairs <= 0) return 0;
    const int columns = ((total_pairs + 4095) >> 12) * 16;
    return (columns + kW58PlanBlocks - 1) / kW58PlanBlocks;
}

// Returns true iff 4 consecutive W58 columns [j..j+3] for any lane lie contiguously inside a
// single 16-column lane block [c0..c0+15] and in-bounds [0..total_pairs), making a 16 B int4
// global_load_b128 exact and 100% aligned (assuming 16 B-aligned ids base pointer).
[[nodiscard]] inline constexpr bool w58_col_quad_contiguous(
    int j, int j_last, int group, int lane, int total_pairs) noexcept {
    if (j + 4 > j_last || (j & 3) != 0) return false;
    const int base = (group / 6) * 512;
    const int p0 = base + (j >> 4) * 4096 + lane * 16 + (j & 15);
    return p0 >= 0 && (p0 + 4) <= total_pairs;
}

struct MoeBucketGrids {
    int w1_b2 = 1;
    int w1_b1 = 1;
    int w1_b0 = 1;
    int w2_b2 = 1;
    int w2_b1 = 1;
    int w2_b0 = 1;
};

[[nodiscard]] inline constexpr MoeBucketGrids compute_w112_moe_bucket_grids(
    int bm256_tiles_grid,
    int bkt_tiles_grid,
    int grp_tiles_grid,
    int w2_tiles_grid,
    bool combine_non_hot,
    bool cap_enabled,
    int FF = kCoreFF,
    int L = kCoreL) noexcept {
    const int raw_w1_b2 = (bm256_tiles_grid > 0) ? bm256_tiles_grid : 1;
    const int raw_w1_b1 = (bkt_tiles_grid > 0) ? bkt_tiles_grid : 1;
    const int raw_w1_b0 = combine_non_hot
        ? ((grp_tiles_grid > 0) ? grp_tiles_grid : 1)
        : ((bkt_tiles_grid > 0) ? bkt_tiles_grid : 1);
    const int raw_w2_b2 = (bm256_tiles_grid > 0) ? bm256_tiles_grid : 1;
    const int raw_w2_b1 = (bkt_tiles_grid > 0) ? bkt_tiles_grid : 1;
    const int raw_w2_b0 = combine_non_hot
        ? ((w2_tiles_grid > 0) ? w2_tiles_grid : 1)
        : ((bkt_tiles_grid > 0) ? bkt_tiles_grid : 1);
    if (!cap_enabled || FF != kCoreFF || L != kCoreL) {
        return {raw_w1_b2, raw_w1_b1, raw_w1_b0, raw_w2_b2, raw_w2_b1, raw_w2_b0};
    }
    return {
        std::min(raw_w1_b2, kW1GridCapBm256),
        std::min(raw_w1_b1, kW1GridCapBm128),
        std::min(raw_w1_b0, kW1GridCapBm64),
        std::min(raw_w2_b2, kW2GridCapBm256),
        std::min(raw_w2_b1, kW2GridCapBm128),
        std::min(raw_w2_b0, kW2GridCapBm64),
    };
}

// Workspace bytes required for global d_partials: strictly 0 when NEFON_EXL3_MOE_PF_ATOMIC_Y=1
// accumulates W2 straight into y_slice (saves 30 MiB @ tp=20480, 60 MiB @ tp=40960 FP16).
[[nodiscard]] inline constexpr size_t compute_w112_tiled_partials_bytes(
    size_t tp, int L, int kg2, size_t partial_bytes, bool omit_partials) noexcept {
    if (omit_partials) return 0ULL;
    const size_t raw = static_cast<size_t>(kg2) * tp * static_cast<size_t>(L) * partial_bytes;
    return (raw + 255ULL) & ~255ULL;
}

// Host reference matching nemochonk_exl3_moe_build_tile_groups_kernel's exact single-pass
// band-tagged bucket assignment (100% bit-identical to the legacy 2..4-pass loop).
struct TileGroupBucketRef {
    std::vector<int32_t> grp_start;
    std::vector<int32_t> grp_cnt;
    std::vector<int32_t> grp_local_base;
    std::vector<int32_t> bkt_cnt;
    std::vector<int32_t> bkt_idx;
};

inline int w112_lpt_band_bm256(int cnt1) noexcept {
    // Mirrors w84::w84_lpt_band_bm256 verbatim (hot tail >= 65 goes first, else band 1).
    return (cnt1 >= 65) ? 0 : 1;
}

inline int w112_lpt_band_nonhot(int c0, bool combine_non_hot) noexcept {
    if (combine_non_hot) {
        if (c0 > 96) return 0;
        if (c0 > 64) return 1;
        if (c0 > 32) return 2;
        return 3;
    }
    if (c0 > 64) return (c0 > 96) ? 0 : 1;
    return (c0 > 32) ? 0 : 1;
}

inline TileGroupBucketRef w112_build_tile_groups_single_pass_ref(
    int nt,
    const int32_t* tile_cnt,
    const int32_t* tile_base,
    const int32_t* tile_e,
    const int32_t* tile_ord,
    int max_groups,
    int max_group_pairs,
    int mt,
    bool pair_hot,
    int hot_min_pairs,
    bool combine_non_hot,
    bool lpt_bkt_sort,
    int tile_m_128 = 128) {
    TileGroupBucketRef out;
    out.grp_start.assign(static_cast<size_t>(max_groups), 0);
    out.grp_cnt.assign(static_cast<size_t>(max_groups), 0);
    out.grp_local_base.assign(static_cast<size_t>(mt), 0);
    out.bkt_cnt.assign(static_cast<size_t>(max_groups) * 3u, 0);
    out.bkt_idx.assign(static_cast<size_t>(max_groups) * 3u * static_cast<size_t>(mt), -1);

    int t = 0;
    for (int g = 0; g < max_groups; ++g) {
        const int start_t = t;
        if (start_t < nt) {
            const int base0 = tile_base[start_t];
            int end_t = start_t + 1;
            while (end_t < nt && (tile_base[end_t] + tile_cnt[end_t] - base0) <= max_group_pairs) {
                ++end_t;
            }
            t = end_t;
            for (int i = start_t; i < t; ++i) {
                out.grp_local_base[static_cast<size_t>(i)] = tile_base[i] - base0;
            }
        }
        out.grp_start[static_cast<size_t>(g)] = (start_t < nt) ? start_t : 0;
        out.grp_cnt[static_cast<size_t>(g)] = t - start_t;

        if (!tile_e || !tile_ord) continue;
        const int e0 = (start_t < t) ? tile_e[start_t] : -1;
        const int ord0 = (start_t < t) ? tile_ord[start_t] : 0;
        auto pair_first = [&](int i) -> bool {
            if (!pair_hot || i < start_t || i + 1 >= t) return false;
            const int e = tile_e[i];
            if (tile_e[i + 1] != e || tile_cnt[i + 1] < hot_min_pairs - tile_m_128) return false;
            return ((tile_ord[i] - (e == e0 ? ord0 : 0)) & 1) == 0;
        };
        const int len = t - start_t;
        std::vector<int8_t> cls_b(static_cast<size_t>(len), -1);
        std::vector<int8_t> cls_band(static_cast<size_t>(len), -1);
        for (int off = 0; off < len; ++off) {
            const int i = start_t + off;
            if (pair_first(i)) {
                cls_b[static_cast<size_t>(off)] = 2;
                cls_band[static_cast<size_t>(off)] = lpt_bkt_sort ? static_cast<int8_t>(w112_lpt_band_bm256(tile_cnt[i + 1])) : 0;
            } else if (!pair_first(i - 1)) {
                const int c0 = tile_cnt[i];
                if (combine_non_hot) {
                    cls_b[static_cast<size_t>(off)] = 0;
                    cls_band[static_cast<size_t>(off)] = lpt_bkt_sort ? static_cast<int8_t>(w112_lpt_band_nonhot(c0, true)) : 0;
                } else {
                    cls_b[static_cast<size_t>(off)] = (c0 > 64) ? 1 : 0;
                    cls_band[static_cast<size_t>(off)] = lpt_bkt_sort ? static_cast<int8_t>(w112_lpt_band_nonhot(c0, false)) : 0;
                }
            }
        }
        const int n_bands = lpt_bkt_sort ? (combine_non_hot ? 4 : 2) : 1;
        int n_bkt[3] = {0, 0, 0};
        for (int band = 0; band < n_bands; ++band) {
            for (int off = 0; off < len; ++off) {
                const int b = cls_b[static_cast<size_t>(off)];
                if (b < 0 || cls_band[static_cast<size_t>(off)] != band) continue;
                if (b == 2 && band >= 2) continue;
                out.bkt_idx[(static_cast<size_t>(g) * 3u + static_cast<size_t>(b)) * static_cast<size_t>(mt) +
                            static_cast<size_t>(n_bkt[b]++)] = start_t + off;
            }
        }
        for (int k = 0; k < 3; ++k) {
            out.bkt_cnt[static_cast<size_t>(g) * 3u + static_cast<size_t>(k)] = n_bkt[k];
        }
    }
    return out;
}

// Analytical diagnostic explaining why axis-aligned Box64 over WHT-128 isotropic 4-bit keys
// yields skip = 0.00% at 32K..416K tokens (used in unit test + Wave-112b report).
struct Box64IsotropicAnalysis {
    double expected_coord_absmax_sigma = 0.0; // E[max_{i=1..B} |Z_i|] approximation
    double expected_box_corner_sigma = 0.0;   // E[||q||_1 / ||q||_2] * absmax
    double expected_tau_sigma = 0.0;          // 4-head ReLU quantile estimate for topk/n_samples
    double inflation_ratio = 0.0;             // corner / tau (> 1 => 0% skip)
    bool likely_zero_skip = false;
};

[[nodiscard]] inline Box64IsotropicAnalysis w112_box64_isotropic_skip_bound(
    int head_dim, int block_size, int n_samples, int topk, int num_heads = 4) noexcept {
    Box64IsotropicAnalysis r{};
    if (head_dim <= 0 || block_size <= 1 || n_samples <= topk || topk <= 0 || num_heads <= 0) {
        return r;
    }
    // Asymptotic median of max_{1..B} |Z_i| for Z_i ~ N(0,1): Phi^{-1}(1 - 0.5 / B).
    // For B=64: 1 - 0.5/64 = 0.9922 => ~2.42 sigma; we use conservative 2.33 sigma.
    const double tail_p = 1.0 - 0.5 / static_cast<double>(block_size);
    const double z_b = std::sqrt(2.0 * std::log(1.0 / (1.0 - tail_p))) * 0.94;
    // E[|N(0,1)|] = sqrt(2 / pi) ~= 0.79788456.
    constexpr double kSqrt2OverPi = 0.7978845608028654;
    const double l1_over_l2 = kSqrt2OverPi * std::sqrt(static_cast<double>(head_dim));
    // Single-head ReLU(Z) upper quantile scaled by sqrt(num_heads) conservative envelope.
    const double p_keep = std::clamp(static_cast<double>(topk) / static_cast<double>(n_samples), 1e-6, 0.99);
    const double q_single = (p_keep >= 0.5) ? 0.6745 : std::sqrt(2.0 * std::log(1.0 / p_keep));
    const double tau_4h = static_cast<double>(num_heads) * 0.5 * (q_single + 0.35);
    const double corner_4h = static_cast<double>(num_heads) * 0.5 * (z_b * l1_over_l2);
    r.expected_coord_absmax_sigma = z_b;
    r.expected_box_corner_sigma = z_b * l1_over_l2;
    r.expected_tau_sigma = tau_4h / (static_cast<double>(num_heads) * 0.5);
    r.inflation_ratio = (tau_4h > 0.0) ? (corner_4h / tau_4h) : 1e9;
    r.likely_zero_skip = (r.inflation_ratio > 1.05);
    return r;
}

} // namespace hf::nemochonk::w112_prefill
