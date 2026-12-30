#pragma once

#include <cstddef>
#include <cstdint>

namespace hf::nemochonk::mtp_compose {

// Pure C++20 composition policy shared between nemochonk_engine.cu and CPU unit tests
// for Wave-94 Track 2 MTP-4b stack composition:
//   W89-T1 (NEFON_MTP_W89_TURBO) x W88-T1 (NEFON_MTP_DIAGSPLIT_ENABLE)
//   x W85-T3 (NEFON_MTP_WIDERES_TAP_ENABLE) x W84-D (NEFON_DH16_TREE2_ENABLE)
//   x W91-T1 (DraftHead-20K) x W83-T5 (NEFON_MTP_GRAPH_OPT)
//   x W83-T2 (NEFON_DH16_NOWAIT_BIAS) x W82 (NEFON_MTP_TOPK_OVERRIDE).

inline constexpr bool w89_pairnorm_dualnorm_eligible(
    bool mtp_w89_turbo,
    bool mtp_graph_opt,
    bool mtp_linear_is_exl3,
    bool mtp_diagsplit_active,
    int in_features,
    int out_features,
    int H) noexcept
{
    return mtp_w89_turbo && mtp_graph_opt && mtp_linear_is_exl3 && !mtp_diagsplit_active &&
           H > 0 && in_features == 2 * H && out_features == H;
}

struct W89IdxFusedQuery {
    bool mtp_w89_turbo = false;
    bool graph_mode = false;
    bool dig_active = false;
    bool scorer_sparse = false;
    bool idx_int4 = false;
    bool use_mtp_seeded = false;
    bool dsa_str_active = false;
    bool kv_k4v2 = false;
    bool kv_eden_unbiased = false;
    bool kv_is_ring = false;
    int mqa_splits = 1;
    int n_heads = 0;
    int idx_h = 0;
    int idx_d = 0;
    int topk = 0;
    int mtp_idx_cap = 0;
    size_t scores_buf_bytes = 0;
};

// When kv_is_ring is true, skipping nemochonk_set_mtp_dig_pos_kernel leaves d_pos_ptr unclamped;
// only dsa_sparse_mqa_k4v2_eden_d256_m1_fused_kernel enforces dig_cap_clamp, which requires
// kv_eden_unbiased=true, mqa_splits>1, and 0 < n_heads <= 16.
inline constexpr bool w89_idx_fused_eligible(const W89IdxFusedQuery& q) noexcept {
    if (!q.mtp_w89_turbo || !q.graph_mode || !q.dig_active || !q.scorer_sparse || !q.idx_int4) {
        return false;
    }
    if (q.use_mtp_seeded || q.dsa_str_active || !q.kv_k4v2) {
        return false;
    }
    if (q.kv_is_ring && (!q.kv_eden_unbiased || q.mqa_splits <= 1 || q.n_heads <= 0 || q.n_heads > 16)) {
        return false;
    }
    if (q.idx_h != 4 || q.idx_d != 128 || q.topk <= 0 || q.topk > 4096) {
        return false;
    }
    if (q.mtp_idx_cap <= q.topk || q.mtp_idx_cap > 16384) {
        return false;
    }
    return q.scores_buf_bytes >= static_cast<size_t>(q.mtp_idx_cap) * sizeof(uint32_t);
}

inline constexpr int m1_dig16k_cap_clamp(bool kv_is_ring, bool did_w89_idx, int mtp_kv_cap) noexcept {
    return (kv_is_ring && did_w89_idx && mtp_kv_cap > 0) ? mtp_kv_cap : 0;
}

// Greedy DH16 Tree2 needs top-2 from step 0; in-graph step-0 tail only emits top-1.
inline constexpr bool allow_ingraph_step0_with_tree2(
    bool dh16_tree2_enabled,
    bool draft_head_16k_active,
    bool dice_16k_active) noexcept
{
    return !(dh16_tree2_enabled && draft_head_16k_active && !dice_16k_active);
}

// AQL zero-sync bridge does not mirror d_dh16_top2_{tok2,prob2}_; bypass it when top-2 readback
// is required on d0==0 so last_draft_top2_ never goes stale.
inline constexpr bool allow_v3_aql_bridge_for_step(
    bool dsa_str_active,
    bool want_top2_rb,
    bool aql_bridge_bound,
    bool ctrl_in_bridge) noexcept
{
    return !dsa_str_active && !want_top2_rb && aql_bridge_bound && ctrl_in_bridge;
}

inline constexpr bool nowait_dh16_row_count_ok(int dh16_draft_vocab, uint32_t max_rows) noexcept {
    return dh16_draft_vocab > 0 && static_cast<uint32_t>(dh16_draft_vocab) <= max_rows;
}

// NemoChonkMoePool::begin_route_async / finish_exl3_batch use fixed row stride cfg_.moe_top_k for
// batched M >= 2 routing, so draft_mtp_batch intentionally runs at full model_top_k (while solo
// draft_mtp and emit_ingraph_step0_mtp_tail both apply NEFON_MTP_TOPK_OVERRIDE).
inline constexpr int batch_mtp_effective_topk(int model_top_k) noexcept {
    return model_top_k;
}

} // namespace hf::nemochonk::mtp_compose
