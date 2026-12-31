#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace hf::v4_pair_mall {

// RX 7900 XTX (gfx1100) on-chip MALL / L3 Infinity Cache capacity.
inline constexpr size_t kMallBytes = 96ULL * 1024ULL * 1024ULL;  // 100,663,296 B

// Core v7++ / Core v7.5-S V4 pair topology (8 pairs, identical byte counts across all pairs).
inline constexpr int kNumV4Pairs = 8;
inline constexpr std::array<int, kNumV4Pairs> kPairGdpBlocks = {2, 6, 11, 16, 21, 26, 31, 35};
inline constexpr std::array<int, kNumV4Pairs> kPairDsaBlocks = {3, 7, 12, 17, 22, 27, 32, 36};
inline constexpr std::array<int, kNumV4Pairs> kPairGdpLayers = {4, 11, 20, 29, 38, 47, 56, 63};
inline constexpr std::array<int, kNumV4Pairs> kPairDsaLayers = {5, 12, 21, 30, 39, 48, 57, 64};

// Exact per-pair weight byte census verified read-only from safetensors headers of BOTH
// /mnt/models/core_v7pp_final_exl3/ and /mnt/models/core_v75s_final_exl3/ (all 8 pairs identical).
struct V4PairWeightBytes {
    // Block b0 (GDP, EXL3 4b + BF16 decay/beta + conv1d/norms/conn)
    size_t b0_gdp_4out = 14180356ULL + 7093252ULL + 4730884ULL + 2368516ULL;  // 28,373,008 B (27.059 MiB)
    size_t b0_gdp_wo = 2368516ULL;                                             //  2,368,516 B ( 2.259 MiB)
    size_t b0_gdp_decay_beta = 147456ULL + 442368ULL;                          //    589,824 B ( 0.562 MiB)
    size_t b0_conv_norms_conn = 144612ULL;                                     //    144,612 B ( 0.138 MiB)

    // Block b1 (DSA + Shortcut-MoE dense, excluding 512E routed experts)
    size_t b1_dsa_wq_wo = 7878660ULL * 2ULL;                                   // 15,757,320 B (15.027 MiB)
    size_t b1_dsa_wk_wv = 793092ULL * 2ULL;                                    //  1,586,184 B ( 1.513 MiB)
    size_t b1_shexp_w1_w2 = 7878660ULL * 2ULL;                                 // 15,757,320 B (15.027 MiB)
    size_t b1_routed_down_up = 2366980ULL * 2ULL;                              //  4,733,960 B ( 4.515 MiB)
    size_t b1_gate = 3145728ULL;                                               //  3,145,728 B ( 3.000 MiB)
    size_t b1_idx_wq_b = 3145728ULL;                                           //  3,145,728 B ( 3.000 MiB)
    size_t b1_idx_wk = 786432ULL;                                              //    786,432 B ( 0.750 MiB)
    size_t b1_idx_wproj_norms = 24576ULL + 12288ULL + 512ULL;                  //     37,376 B ( 0.036 MiB)
    size_t b1_norms_bias_conn = 22064ULL;                                      //     22,064 B ( 0.021 MiB)

    constexpr size_t b0_total() const noexcept {
        return b0_gdp_4out + b0_gdp_wo + b0_gdp_decay_beta + b0_conv_norms_conn;
    }
    constexpr size_t b1_indexer_total() const noexcept {
        return b1_idx_wq_b + b1_idx_wk + b1_idx_wproj_norms;
    }
    constexpr size_t b1_dense_total() const noexcept {
        return b1_dsa_wq_wo + b1_dsa_wk_wv + b1_shexp_w1_w2 + b1_routed_down_up +
               b1_gate + b1_indexer_total() + b1_norms_bias_conn;
    }
    constexpr size_t pair_dense_total() const noexcept {
        return b0_total() + b1_dense_total();
    }
};

inline constexpr V4PairWeightBytes kCoreV7PairWeights{};

static_assert(kCoreV7PairWeights.b0_total() == 31475960ULL, "Core v7 GDP pair block byte mismatch");
static_assert(kCoreV7PairWeights.b1_dense_total() == 44972112ULL, "Core v7 DSA/MoE dense pair block byte mismatch");
static_assert(kCoreV7PairWeights.pair_dense_total() == 76448072ULL, "Core v7 total dense pair byte mismatch");
static_assert(kCoreV7PairWeights.pair_dense_total() < kMallBytes, "Full dense pair working set must fit in 96 MiB MALL");

// Scalar FFN reuse classification mirroring v4_nested::M2FfnMode without pulling the 530 KB CUDA header.
enum class V4PairFfnMode : uint8_t {
    Full = 0,
    SharedOnly = 1,
    Skip = 2,
    ReuseRoutes = 3,
};

// Resolved nt_override values passed into kernel launchers inside run_v4_pair_micro_loop.
// -1 = legacy default (respects global NEFON_HIP_NONTEMPORAL_W / NT=1 on gfx1100 for M<=17).
//  0 = force cached (GL0/GL2/MALL LRU, aux=0).
//  1 = force non-temporal streaming (slc=1 dlc=1, aux=6).
struct V4PairMallNtPolicy {
    int dense = -1;               // b0 GDP projections + b1 DSA wq/wo (and fused wq/wk/wv[/idx_wk] on m=1)
    int dsa_kv = -1;              // unfused b1 DSA wk/wv (cached only when !ro_skip_kv_eligible)
    int indexer = -1;             // b1 indexer wq_b/wk/weights_proj (cached only when !reuse_m1_topk_active)
    int shexp = -1;               // b1 shared_experts w1/w2 (cached only when ffn_mode != Skip)
    int routed_bridge = -1;       // b1 routed_down / routed_up (cached when Full, ReuseRoutes, or LC-DMoE)
    int gate = -1;                // b1 router gate (cached when Full or LC-DMoE; incl. M=1 fused gate+idx_wk)
    int routed_moe_experts = -1;  // INVARIANT: 512E routed MoE W1/W2 MUST stay -1 (NT=1) to avoid MALL eviction!

    static constexpr V4PairMallNtPolicy legacy() noexcept {
        return V4PairMallNtPolicy{};
    }

    constexpr bool operator==(const V4PairMallNtPolicy& o) const noexcept {
        return dense == o.dense &&
               dsa_kv == o.dsa_kv &&
               indexer == o.indexer &&
               shexp == o.shexp &&
               routed_bridge == o.routed_bridge &&
               gate == o.gate &&
               routed_moe_experts == o.routed_moe_experts;
    }
    constexpr bool operator!=(const V4PairMallNtPolicy& o) const noexcept {
        return !(*this == o);
    }
};

// NEFON_V4_PAIR_MALL_CACHE modes:
//   0: Legacy (-1 everywhere; 100% bit-identical to 47b90ed).
//   1: Temporal MALL-cached (nt_override = 0) across all micro-passes m=1..k_micro (0/0/0 for 3x1, 0/0 for 2x1).
//   2: Same as 1 for m < k_micro, plus nt_override = 1 (slc=1 dlc=1) on final pass m == k_micro (0/0/1 for 3x1, 0/1 for 2x1).
//      When w96_mall_color_opt=true (NEFON_W96_MALL_COLOR_OPT=1) and mall_shexp_reuse=false, mode 2 also forces
//      b1_shexp (15.03 MiB) to nt_override = 1 (slc dlc) across all micro-passes so cached pair weights + MTP/DH20K
//      fit <= 96 MiB MALL. When mall_shexp_reuse=true (NEFON_V4_MALL_SHEXP_REUSE=1), b1_shexp follows target_nt
//      (NT=0 / MALL-cached on m < k_micro where it IS reused, NT=1 on final pass m == k_micro), avoiding
//      126-252 MB/step of unnecessary DRAM traffic under 8-pair LRU eviction while keeping all other W96 bypasses ON.
// Only activates when eff_k_micro >= 2 and 1 <= M <= 17 (nefon_nontemporal_weight_loads range).
// Non-reused projections (indexer under reuse_m1_topk, shexp under Skip, routed_bridge/gate when skipped in m>=2,
// unfused dsa_kv under ro_skip_kv) stay -1 so they never pollute the 96 MiB MALL.
// 512E routed MoE experts ALWAYS stay -1 (NT=1).
constexpr V4PairMallNtPolicy resolve_v4_pair_mall_policy(
    int mode,
    int micro_pass,
    int eff_k_micro,
    int M,
    V4PairFfnMode ffn_mode,
    bool v4_speed_lc_active,
    bool reuse_m1_topk_active,
    bool dsa_ro_skip_kv_active,
    bool w96_mall_color_opt = false,
    bool mall_shexp_reuse = false) noexcept
{
    if (mode <= 0 || mode > 2 || eff_k_micro < 2 || M < 1 || M > 17 ||
        micro_pass < 1 || micro_pass > eff_k_micro) {
        return V4PairMallNtPolicy::legacy();
    }
    const int target_nt = (mode == 2 && micro_pass == eff_k_micro) ? 1 : 0;
    const bool reuse_shexp = (ffn_mode != V4PairFfnMode::Skip);
    const bool force_shexp_nt = (mode == 2 && w96_mall_color_opt && !mall_shexp_reuse);
    const bool reuse_routed_bridge =
        (ffn_mode == V4PairFfnMode::Full) ||
        (ffn_mode == V4PairFfnMode::ReuseRoutes) ||
        v4_speed_lc_active;
    const bool reuse_gate =
        (ffn_mode == V4PairFfnMode::Full) ||
        v4_speed_lc_active;

    V4PairMallNtPolicy p{};
    p.dense = target_nt;
    p.dsa_kv = dsa_ro_skip_kv_active ? -1 : target_nt;
    p.indexer = reuse_m1_topk_active ? -1 : target_nt;
    p.shexp = reuse_shexp ? (force_shexp_nt ? 1 : target_nt) : -1;
    p.routed_bridge = reuse_routed_bridge ? target_nt : -1;
    p.gate = reuse_gate ? target_nt : -1;
    p.routed_moe_experts = -1;  // Strictly invariant: never cache 512E routed MoE in MALL.
    return p;
}

// Computes exact weight bytes reused across m=2..k_micro (including small norms/conv1d/conn),
// plus the peak weight bytes tagged NT=0 on m=1 (accounts for m=1 fused dsa_wq/wk/wv/idx_wk).
struct V4PairMallFootprint {
    size_t reused_total_bytes = 0;      // Re-read on every m=2..k_micro pass (incl. norms/conv1d/conn)
    size_t reused_linear_bytes = 0;     // Re-read linear weight projections only
    size_t m1_cached_bytes = 0;         // Peak bytes loaded with NT=0 on m=1 (incl. fused wk/wv/idx_wk)
    size_t mall_headroom_bytes = 0;     // 96 MiB - m1_cached_bytes (0 if over budget)
};

constexpr V4PairMallFootprint compute_v4_pair_mall_footprint(
    V4PairFfnMode ffn_mode,
    bool v4_speed_lc_active,
    bool reuse_m1_topk_active,
    bool dsa_ro_skip_kv_active,
    const V4PairWeightBytes& w = kCoreV7PairWeights,
    bool w96_mall_color_opt = false,
    bool mall_shexp_reuse = false) noexcept
{
    const bool reuse_shexp = (ffn_mode != V4PairFfnMode::Skip) && (!w96_mall_color_opt || mall_shexp_reuse);
    const bool reuse_routed_bridge =
        (ffn_mode == V4PairFfnMode::Full) ||
        (ffn_mode == V4PairFfnMode::ReuseRoutes) ||
        v4_speed_lc_active;
    const bool reuse_gate =
        (ffn_mode == V4PairFfnMode::Full) ||
        v4_speed_lc_active;

    size_t lin = w.b0_gdp_4out + w.b0_gdp_wo + w.b0_gdp_decay_beta + w.b1_dsa_wq_wo;
    if (!dsa_ro_skip_kv_active) lin += w.b1_dsa_wk_wv;
    if (!reuse_m1_topk_active) lin += (w.b1_idx_wq_b + w.b1_idx_wk + 24576ULL);
    if (reuse_shexp) lin += w.b1_shexp_w1_w2;
    if (reuse_routed_bridge) lin += w.b1_routed_down_up;
    if (reuse_gate) lin += w.b1_gate;

    size_t tot = lin + w.b0_conv_norms_conn + w.b1_norms_bias_conn;
    if (!reuse_m1_topk_active) tot += (12288ULL + 512ULL);

    // On m=1, b1 dsa_wq/wk/wv/idx_wk execute in a single fused launch_exl3_matrix_linear_multi call,
    // so wk/wv/idx_wk are fetched with NT=0 alongside wq even when ro_skip_kv / reuse_m1_topk skip them on m>=2.
    size_t m1_cached = tot;
    if (dsa_ro_skip_kv_active) m1_cached += w.b1_dsa_wk_wv;
    if (reuse_m1_topk_active) m1_cached += w.b1_idx_wk;

    V4PairMallFootprint fp{};
    fp.reused_total_bytes = tot;
    fp.reused_linear_bytes = lin;
    fp.m1_cached_bytes = m1_cached;
    fp.mall_headroom_bytes = (m1_cached < kMallBytes) ? (kMallBytes - m1_cached) : 0ULL;
    return fp;
}

// Wave-100 P1 (W100-P0): Under V4 Mode 2 + NEFON_W96_MALL_COLOR_OPT=1, stream the 19E MTP
// routed experts (26.95 MiB, run once per outer step) with NT=1 (slc) so
// V4 Pair (46.50 MiB) + Draft20K (30.10 MiB) + MTP Dense (18.35 MiB) = 94.95 MiB <= 96.00 MiB
// remains 100% MALL-resident without capacity eviction!
inline constexpr size_t kMtpDenseBytes      = 19241370ULL; // ~18.35 MiB
inline constexpr size_t kMtp19ExpertsBytes  = 28259123ULL; // ~26.95 MiB
inline constexpr size_t kDraft20kBytes      = 31562138ULL; // ~30.10 MiB

constexpr int resolve_mtp_19e_nt_override(
    bool v4_loop_enabled,
    int v4_pair_mall_cache,
    bool w96_mall_color_opt) noexcept
{
    return (v4_loop_enabled && v4_pair_mall_cache == 2 && w96_mall_color_opt) ? 1 : -1;
}

constexpr size_t compute_v4_pair_pass_mall_bytes(
    int mode,
    int micro_pass,
    int eff_k_micro,
    V4PairFfnMode ffn_mode,
    bool v4_speed_lc_active,
    bool reuse_m1_topk_active,
    bool dsa_ro_skip_kv_active,
    bool w96_mall_color_opt = false,
    bool mall_shexp_reuse = false,
    const V4PairWeightBytes& w = kCoreV7PairWeights) noexcept
{
    if (mode <= 0 || mode > 2 || eff_k_micro < 2 || micro_pass < 1 || micro_pass > eff_k_micro) {
        return 0ULL;
    }
    if (mode == 2 && micro_pass == eff_k_micro) {
        return 0ULL;
    }
    const bool effective_bypass_shexp = (mode == 2 && w96_mall_color_opt && !mall_shexp_reuse);
    const auto fp = compute_v4_pair_mall_footprint(
        ffn_mode, v4_speed_lc_active, reuse_m1_topk_active, dsa_ro_skip_kv_active,
        w, effective_bypass_shexp, false);
    return (micro_pass == 1) ? fp.m1_cached_bytes : fp.reused_total_bytes;
}

constexpr size_t compute_v4_mode2_mall_resident_bytes(
    bool w96_mall_color_opt,
    bool v4_speed_lc_active = false,
    bool reuse_m1_topk_active = true,
    bool dsa_ro_skip_kv_active = true,
    bool mall_shexp_reuse = false) noexcept
{
    const auto fp = compute_v4_pair_mall_footprint(
        V4PairFfnMode::SharedOnly,
        v4_speed_lc_active,
        reuse_m1_topk_active,
        dsa_ro_skip_kv_active,
        kCoreV7PairWeights,
        w96_mall_color_opt,
        mall_shexp_reuse);
    const size_t mtp_bytes = w96_mall_color_opt
        ? kMtpDenseBytes
        : (kMtpDenseBytes + kMtp19ExpertsBytes);
    return fp.m1_cached_bytes + kDraft20kBytes + mtp_bytes;
}

}  // namespace hf::v4_pair_mall
