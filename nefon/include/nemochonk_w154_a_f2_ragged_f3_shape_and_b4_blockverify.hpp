#pragma once

// ============================================================================
// WAVE-154-A: Final Live F2 (ragged_batch) + F3 (bad_shape) Unlock & Live B=4
//             SunBlockVerifier (arXiv:2403.10444) Engine Wiring
//
// Pure ISO C++20 flat header for host helpers:
//   - ZERO <regex>
//   - ZERO __int128
//   - ZERO CUDA/HIP includes in host helpers
//
// All symbols live strictly under hf::nemochonk::w154a.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "nemochonk_w146_a_f1_qkv_gate_and_mall_nt.hpp"
#include "nemochonk_w150_a_f2_delta_f3_wideres_and_hmm_live.hpp"
#include "nemochonk_w151_b_f1_exl3_f2_ghost_f3_full.hpp"
#include "nemochonk_w152_a_f2_slowmask_f3_decensor.hpp"
#include "nemochonk_w153_e_block_verify_tool_copy_follow.hpp"

namespace hf {
namespace nemochonk {
namespace w154a {

using w146a::F2RejectReason;
using w146a::F3RejectReason;
using w146a::F3WiringDecision;
using w146a::Status;
using w146a::kBsInt16Bias;
using w146a::kBsInt16MaxExp;
using w146a::kBsInt16MaxMag;
using w146a::kBsInt16MinExp;
using w146a::kGdpDk;
using w146a::kGdpDv;
using w146a::kGdpHeads;
using w146a::kGdpRank;
using w146a::kInvSqrtDk128;
using w146a::kMaxBatchB;
using w146a::kMaxBatchM;
using w146a::kMaxChunkC;
using w150a::kF3MaxNumRes;
using w150a::kF3MaxRegPerThr;
using w150a::kMaxWySteps;
using w150a::kWyDvTile;
using w150a::kWyTriElems;
using w151b::F2W151bStrictInput;

// ============================================================================
// Pillar 1: Ragged F2 (per-slot row_off[b] / row_len[b] in [0..kMaxChunkC])
// ============================================================================

struct F2RaggedBatchPlan {
    bool           eligible      = false;
    bool           is_ragged     = false;
    int            B             = 0;
    int            M             = 0;
    int            max_c_used    = 0;
    int            active_slots  = 0;
    int32_t        row_off[kMaxBatchB] = {};
    int32_t        row_len[kMaxBatchB] = {};
    Status         status        = Status::InvalidShape;
    F2RejectReason reject_reason = F2RejectReason::BadGeometry;
};

// Validates ragged or uniform batch layout for B in [1..kMaxBatchB], M in [1..max_total_rows].
// When row_off != nullptr:
//   - row_off[0] must be 0
//   - row_off must be monotonically non-decreasing with row_off[b] <= M
//   - row_len[b] = ((b + 1 < B) ? row_off[b + 1] : M) - row_off[b]
//   - every row_len[b] must lie in [0..max_c] (0 permitted for compacted V4 passes)
//   - at least one slot must have row_len[b] > 0
//   - when verify_slot_dk && slot_dk != nullptr, slot_dk[b] >= 0 && slot_dk[b] + 1 == row_len[b]
// When row_off == nullptr: falls back strictly to uniform M % B == 0.
inline F2RaggedBatchPlan plan_f2_ragged_batch(
    bool flag_on,
    int B,
    int M,
    int max_b,
    int max_c,
    const int32_t* row_off,
    const int32_t* slot_dk,
    bool verify_slot_dk,
    bool save_spec_hist,
    bool use_v4_m2_lane,
    int QK_H,
    int V_H,
    int DK,
    int DV,
    int R) noexcept
{
    F2RaggedBatchPlan p{};
    if (!flag_on) {
        p.status = Status::InvalidParam;
        p.reject_reason = F2RejectReason::FlagOff;
        return p;
    }
    if (save_spec_hist) {
        p.status = Status::InvalidParam;
        p.reject_reason = F2RejectReason::SaveSpecHist;
        return p;
    }
    if (use_v4_m2_lane) {
        p.status = Status::InvalidParam;
        p.reject_reason = F2RejectReason::V4M2Lane;
        return p;
    }
    if (B <= 0 || B > kMaxBatchB || B > max_b || max_c <= 0 || max_c > kMaxChunkC ||
        M <= 0 || M > kMaxBatchM || M > max_b * max_c ||
        QK_H != V_H || V_H <= 0 || DK != kGdpDk || DV != kGdpDv || R != kGdpRank) {
        p.status = Status::InvalidShape;
        p.reject_reason = F2RejectReason::BadGeometry;
        return p;
    }

    if (row_off == nullptr) {
        if ((M % B) != 0) {
            p.status = Status::RaggedBatch;
            p.reject_reason = F2RejectReason::RaggedBatch;
            return p;
        }
        const int C = M / B;
        if (C <= 0 || C > max_c) {
            p.status = Status::InvalidShape;
            p.reject_reason = F2RejectReason::BadGeometry;
            return p;
        }
        for (int b = 0; b < B; ++b) {
            p.row_off[b] = b * C;
            p.row_len[b] = C;
            if (verify_slot_dk && slot_dk != nullptr &&
                (slot_dk[b] < 0 || slot_dk[b] + 1 != C)) {
                p.status = Status::RaggedBatch;
                p.reject_reason = F2RejectReason::RaggedBatch;
                return p;
            }
        }
        p.eligible = true;
        p.is_ragged = false;
        p.B = B;
        p.M = M;
        p.max_c_used = C;
        p.active_slots = B;
        p.status = Status::Ok;
        p.reject_reason = F2RejectReason::None;
        return p;
    }

    if (row_off[0] != 0) {
        p.status = Status::RaggedBatch;
        p.reject_reason = F2RejectReason::RaggedBatch;
        return p;
    }

    int max_c_used = 0;
    int active_slots = 0;
    int first_len = -1;
    bool ragged = false;
    for (int b = 0; b < B; ++b) {
        const int r0 = row_off[b];
        const int r1 = (b + 1 < B) ? row_off[b + 1] : M;
        if (r0 < 0 || r1 < r0 || r1 > M) {
            p.status = Status::RaggedBatch;
            p.reject_reason = F2RejectReason::RaggedBatch;
            return p;
        }
        const int len = r1 - r0;
        if (len > max_c) {
            p.status = Status::InvalidShape;
            p.reject_reason = F2RejectReason::BadGeometry;
            return p;
        }
        if (verify_slot_dk && slot_dk != nullptr &&
            (slot_dk[b] < 0 || slot_dk[b] + 1 != len)) {
            p.status = Status::RaggedBatch;
            p.reject_reason = F2RejectReason::RaggedBatch;
            return p;
        }
        p.row_off[b] = r0;
        p.row_len[b] = len;
        if (len > max_c_used) max_c_used = len;
        if (len > 0) ++active_slots;
        if (b == 0) {
            first_len = len;
        } else if (len != first_len) {
            ragged = true;
        }
    }

    if (active_slots <= 0 || max_c_used <= 0) {
        p.status = Status::InvalidShape;
        p.reject_reason = F2RejectReason::BadGeometry;
        return p;
    }

    p.eligible = true;
    p.is_ragged = ragged;
    p.B = B;
    p.M = M;
    p.max_c_used = max_c_used;
    p.active_slots = active_slots;
    p.status = Status::Ok;
    p.reject_reason = F2RejectReason::None;
    return p;
}

// Strict Wave-154-A F2 planner: enforces ALL Wave-151-B and Wave-152-A fail-closed
// invariants (flag, ptrs, layer ordinal, early_stop, spectral_anchor, slow_head_mask
// residency, delta/pre-state/m0/ghost pointers, slot_id validity & uniqueness), while
// supporting ragged per-slot row_off[b] / row_len[b] in [0..kMaxChunkC].
inline F2RaggedBatchPlan plan_f2_w154a_ragged_strict(
    const F2W151bStrictInput& din,
    bool slow_mask_ready,
    bool verify_slot_dk = false) noexcept
{
    const auto& in = din.base;
    F2RaggedBatchPlan p{};
    if (!in.flag_on) {
        p.status = Status::InvalidParam;
        p.reject_reason = F2RejectReason::FlagOff;
        return p;
    }
    if (!in.ptrs_ready) {
        p.status = Status::NullPointer;
        p.reject_reason = F2RejectReason::MissingPtrs;
        return p;
    }
    if (in.gdp_ordinal < 0 || in.gdp_ordinal >= in.num_gdp_layers) {
        p.status = Status::InvalidShape;
        p.reject_reason = F2RejectReason::BadLayerOrdinal;
        return p;
    }
    if (in.early_stop_active) {
        p.status = Status::InvalidParam;
        p.reject_reason = F2RejectReason::EarlyStopActive;
        return p;
    }
    if (in.spectral_anchor_armed) {
        p.status = Status::InvalidParam;
        p.reject_reason = F2RejectReason::SpectralAnchorArmed;
        return p;
    }
    if (in.slow_head_mask_active && !slow_mask_ready) {
        p.status = Status::InvalidParam;
        p.reject_reason = F2RejectReason::SlowHeadMaskActive;
        return p;
    }
    if (in.v4_ro_ghost) {
        if (!din.allow_ro_ghost || !din.ro_ghost_ptrs_ready) {
            p.status = Status::InvalidParam;
            p.reject_reason = F2RejectReason::V4RoGhost;
            return p;
        }
    } else {
        if (in.batch_delta_active && (!din.delta_ptrs_ready || din.delta_max_drafts <= 0)) {
            p.status = Status::NullPointer;
            p.reject_reason = F2RejectReason::MissingPtrs;
            return p;
        }
        if (din.save_v4_pre_state && !din.pre_state_ptrs_ready) {
            p.status = Status::NullPointer;
            p.reject_reason = F2RejectReason::MissingPtrs;
            return p;
        }
        if (din.save_v4_m0_delta && (!din.v4_m0_delta_ready || din.v4_m0_delta_max_drafts <= 0)) {
            p.status = Status::NullPointer;
            p.reject_reason = F2RejectReason::MissingPtrs;
            return p;
        }
    }
    if (in.CK != 4 || in.V_H != kGdpHeads) {
        p.status = Status::InvalidShape;
        p.reject_reason = F2RejectReason::BadGeometry;
        return p;
    }

    const bool eff_v4_m2 = in.use_v4_m2_lane && !(in.v4_ro_ghost && din.is_v4_m2_ro_ghost);
    p = plan_f2_ragged_batch(
        in.flag_on, in.B, in.M, in.max_b, in.max_c,
        in.row_off, in.slot_dk, verify_slot_dk,
        in.save_spec_hist, eff_v4_m2,
        in.QK_H, in.V_H, in.DK, in.DV, in.R);
    if (!p.eligible) return p;

    if (in.slot_ids != nullptr) {
        for (int b = 0; b < p.B; ++b) {
            if (in.slot_ids[b] < 0) {
                p.eligible = false;
                p.status = Status::InvalidParam;
                p.reject_reason = F2RejectReason::SlotIdInvalidOrDup;
                return p;
            }
            for (int j = b + 1; j < p.B; ++j) {
                if (in.slot_ids[b] == in.slot_ids[j]) {
                    p.eligible = false;
                    p.status = Status::InvalidParam;
                    p.reject_reason = F2RejectReason::SlotIdInvalidOrDup;
                    return p;
                }
            }
        }
    }
    return p;
}

// ============================================================================
// Pure ISO C++20 host references for Ragged F2 (pack + BS_INT16/FP32 slow WY)
// ============================================================================

inline float w154a_host_silu_safe(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return x / (1.0f + e);
    }
    const float e = std::exp(x);
    return x * (e / (1.0f + e));
}

inline Status f2_conv_silu_l2_pack_ragged_ref(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    const float* g_log_in,
    const float* beta_in,
    const int32_t* slot_ids,
    size_t conv_slot_stride,
    float* q_f2,
    float* k_f2,
    float* v_f2,
    float* g_f2,
    float* beta_f2,
    const int32_t* row_draft_idx,
    int max_draft_rows,
    float* delta_qkv_raw,
    float* delta_kn,
    float* delta_g_exp,
    const int32_t* row_off,
    int B,
    int M,
    int n_heads,
    bool ro_ghost = false,
    float* pre_conv_dst = nullptr,
    size_t pre_conv_slot_stride = 0u,
    float* v4_m0_qkv_raw = nullptr,
    float* v4_m0_kn = nullptr,
    float* v4_m0_g_exp = nullptr,
    int v4_m0_max_drafts = 0) noexcept
{
    if (!conv_w || !conv_state || !g_log_in || !beta_in || !slot_ids ||
        !q_f2 || !k_f2 || !v_f2 || !g_f2 || !beta_f2 || !row_off) {
        return Status::NullPointer;
    }
    if (B <= 0 || B > kMaxBatchB || M <= 0 || M > kMaxBatchM || n_heads <= 0) {
        return Status::InvalidShape;
    }
    const size_t q_dim = static_cast<size_t>(n_heads) * kGdpDk;
    const size_t k_dim = q_dim * kGdpRank;
    const size_t v_dim = static_cast<size_t>(n_heads) * kGdpRank * kGdpDv;
    const size_t qkv_stride = q_dim + k_dim + v_dim;
    const size_t g_dim = static_cast<size_t>(n_heads);
    const size_t beta_dim = static_cast<size_t>(n_heads) * kGdpRank;

    for (int b = 0; b < B; ++b) {
        const int slot = slot_ids[b];
        if (slot < 0) continue;
        const int r0 = row_off[b];
        const int r1 = (b + 1 < B) ? row_off[b + 1] : M;
        const int C_b = r1 - r0;
        if (C_b <= 0 || C_b > kMaxChunkC || r0 < 0 || r1 > M) continue;

        float* c_slot = conv_state + static_cast<size_t>(slot) * conv_slot_stride;
        float* pre_slot = (!ro_ghost && pre_conv_dst != nullptr)
            ? (pre_conv_dst + static_cast<size_t>(slot) * pre_conv_slot_stride)
            : nullptr;
        if (pre_slot != nullptr) {
            std::memcpy(pre_slot, c_slot, qkv_stride * 3u * sizeof(float));
        }
        const bool want_m0 = (!ro_ghost) && (C_b > 1) && (v4_m0_kn != nullptr) &&
                             (v4_m0_g_exp != nullptr) && (b < v4_m0_max_drafts);

        std::vector<float> hist(qkv_stride * 3u);
        std::memcpy(hist.data(), c_slot, qkv_stride * 3u * sizeof(float));

        for (int t = 0; t < C_b; ++t) {
            const size_t m = static_cast<size_t>(r0 + t);
            const int draft_idx = (!ro_ghost && row_draft_idx != nullptr) ? row_draft_idx[m] : -1;
            const bool emit_draft = (!ro_ghost) && (row_draft_idx != nullptr) &&
                                    (draft_idx >= 0) && (draft_idx < max_draft_rows);
            const bool emit_m0 = want_m0 && (t == 0);

            for (int h = 0; h < n_heads; ++h) {
                // Q
                {
                    const size_t local_base = static_cast<size_t>(h) * kGdpDk;
                    const size_t ch_base = local_base;
                    float y[kGdpDk]{};
                    float sq = 0.0f;
                    for (int d = 0; d < kGdpDk; ++d) {
                        const size_t ch = ch_base + static_cast<size_t>(d);
                        float* dst = q_f2 + m * q_dim + local_base + static_cast<size_t>(d);
                        const float x = (qkv_in != nullptr) ? qkv_in[m * qkv_stride + ch] : *dst;
                        if (emit_draft && delta_qkv_raw != nullptr) {
                            delta_qkv_raw[static_cast<size_t>(draft_idx) * qkv_stride + ch] = x;
                        }
                        if (emit_m0 && v4_m0_qkv_raw != nullptr) {
                            v4_m0_qkv_raw[static_cast<size_t>(b) * qkv_stride + ch] = x;
                        }
                        const float h0 = hist[ch * 3u + 0u];
                        const float h1 = hist[ch * 3u + 1u];
                        const float h2 = hist[ch * 3u + 2u];
                        const float* w = conv_w + ch * 4u;
                        y[d] = w154a_host_silu_safe(w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x);
                        sq += y[d] * y[d];
                        if (!ro_ghost) {
                            hist[ch * 3u + 0u] = h1;
                            hist[ch * 3u + 1u] = h2;
                            hist[ch * 3u + 2u] = x;
                            if (draft_idx < 0) {
                                c_slot[ch * 3u + 0u] = h1;
                                c_slot[ch * 3u + 1u] = h2;
                                c_slot[ch * 3u + 2u] = x;
                            }
                        }
                    }
                    const float inv = (1.0f / std::sqrt(sq + 1e-6f)) * kInvSqrtDk128;
                    for (int d = 0; d < kGdpDk; ++d) {
                        q_f2[m * q_dim + local_base + static_cast<size_t>(d)] = y[d] * inv;
                    }
                }
                // K
                for (int u = 0; u < kGdpRank; ++u) {
                    const size_t local_base = (static_cast<size_t>(h) * kGdpRank + static_cast<size_t>(u)) * kGdpDk;
                    const size_t ch_base = q_dim + local_base;
                    float y[kGdpDk]{};
                    float sq = 0.0f;
                    for (int d = 0; d < kGdpDk; ++d) {
                        const size_t ch = ch_base + static_cast<size_t>(d);
                        float* dst = k_f2 + m * k_dim + local_base + static_cast<size_t>(d);
                        const float x = (qkv_in != nullptr) ? qkv_in[m * qkv_stride + ch] : *dst;
                        if (emit_draft && delta_qkv_raw != nullptr) {
                            delta_qkv_raw[static_cast<size_t>(draft_idx) * qkv_stride + ch] = x;
                        }
                        if (emit_m0 && v4_m0_qkv_raw != nullptr) {
                            v4_m0_qkv_raw[static_cast<size_t>(b) * qkv_stride + ch] = x;
                        }
                        const float h0 = hist[ch * 3u + 0u];
                        const float h1 = hist[ch * 3u + 1u];
                        const float h2 = hist[ch * 3u + 2u];
                        const float* w = conv_w + ch * 4u;
                        y[d] = w154a_host_silu_safe(w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x);
                        sq += y[d] * y[d];
                        if (!ro_ghost) {
                            hist[ch * 3u + 0u] = h1;
                            hist[ch * 3u + 1u] = h2;
                            hist[ch * 3u + 2u] = x;
                            if (draft_idx < 0) {
                                c_slot[ch * 3u + 0u] = h1;
                                c_slot[ch * 3u + 1u] = h2;
                                c_slot[ch * 3u + 2u] = x;
                            }
                        }
                    }
                    const float inv = 1.0f / std::sqrt(sq + 1e-6f);
                    for (int d = 0; d < kGdpDk; ++d) {
                        const float yn = y[d] * inv;
                        k_f2[m * k_dim + local_base + static_cast<size_t>(d)] = yn;
                        if (emit_draft && delta_kn != nullptr) {
                            const size_t kn_off =
                                ((static_cast<size_t>(draft_idx) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                 kGdpRank + static_cast<size_t>(u)) * kGdpDk + static_cast<size_t>(d);
                            delta_kn[kn_off] = yn;
                        }
                        if (emit_m0 && v4_m0_kn != nullptr) {
                            const size_t kn_off =
                                ((static_cast<size_t>(b) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                 kGdpRank + static_cast<size_t>(u)) * kGdpDk + static_cast<size_t>(d);
                            v4_m0_kn[kn_off] = yn;
                        }
                    }
                }
                // V
                for (int u = 0; u < kGdpRank; ++u) {
                    const size_t local_base = (static_cast<size_t>(h) * kGdpRank + static_cast<size_t>(u)) * kGdpDv;
                    const size_t ch_base = q_dim + k_dim + local_base;
                    for (int d = 0; d < kGdpDv; ++d) {
                        const size_t ch = ch_base + static_cast<size_t>(d);
                        float* dst = v_f2 + m * v_dim + local_base + static_cast<size_t>(d);
                        const float x = (qkv_in != nullptr) ? qkv_in[m * qkv_stride + ch] : *dst;
                        if (emit_draft && delta_qkv_raw != nullptr) {
                            delta_qkv_raw[static_cast<size_t>(draft_idx) * qkv_stride + ch] = x;
                        }
                        if (emit_m0 && v4_m0_qkv_raw != nullptr) {
                            v4_m0_qkv_raw[static_cast<size_t>(b) * qkv_stride + ch] = x;
                        }
                        const float h0 = hist[ch * 3u + 0u];
                        const float h1 = hist[ch * 3u + 1u];
                        const float h2 = hist[ch * 3u + 2u];
                        const float* w = conv_w + ch * 4u;
                        *dst = w154a_host_silu_safe(w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x);
                        if (!ro_ghost) {
                            hist[ch * 3u + 0u] = h1;
                            hist[ch * 3u + 1u] = h2;
                            hist[ch * 3u + 2u] = x;
                            if (draft_idx < 0) {
                                c_slot[ch * 3u + 0u] = h1;
                                c_slot[ch * 3u + 1u] = h2;
                                c_slot[ch * 3u + 2u] = x;
                            }
                        }
                    }
                }
                // g / beta
                const float gv = g_log_in[m * g_dim + static_cast<size_t>(h)];
                g_f2[m * g_dim + static_cast<size_t>(h)] = gv;
                if (!ro_ghost) {
                    const float gc = std::isfinite(gv) ? std::min(gv, 0.0f) : 0.0f;
                    const float ge = std::exp(gc);
                    if (emit_draft && delta_g_exp != nullptr) {
                        delta_g_exp[static_cast<size_t>(draft_idx) * g_dim + static_cast<size_t>(h)] = ge;
                    }
                    if (emit_m0 && v4_m0_g_exp != nullptr) {
                        v4_m0_g_exp[static_cast<size_t>(b) * g_dim + static_cast<size_t>(h)] = ge;
                    }
                }
                for (int u = 0; u < kGdpRank; ++u) {
                    const size_t bi = m * beta_dim + static_cast<size_t>(h) * kGdpRank + static_cast<size_t>(u);
                    beta_f2[bi] = beta_in[bi];
                }
            }
        }
    }
    return Status::Ok;
}

inline Status f2_wy_bs_int16_ragged_ref(
    const float* q_f32,
    const float* k_f32,
    const float* v_f32,
    const float* g_log_f32,
    const float* beta_f32,
    float* ssm_state_slots,
    const int32_t* slot_ids,
    size_t ssm_slot_stride,
    const int32_t* row_draft_idx,
    int max_draft_rows,
    float* delta_dv,
    float* out_f32,
    const int32_t* row_off,
    int B,
    int M,
    int n_heads,
    bool ro_ghost = false,
    float* pre_ssm_dst = nullptr,
    size_t pre_ssm_slot_stride = 0u,
    float* v4_m0_dv = nullptr,
    int v4_m0_max_drafts = 0,
    const uint8_t* slow_head_mask = nullptr) noexcept
{
    if (!q_f32 || !k_f32 || !v_f32 || !g_log_f32 || !beta_f32 ||
        !ssm_state_slots || !slot_ids || !out_f32 || !row_off) {
        return Status::NullPointer;
    }
    if (B <= 0 || B > kMaxBatchB || M <= 0 || M > kMaxBatchM || n_heads <= 0) {
        return Status::InvalidShape;
    }

    for (int b = 0; b < B; ++b) {
        const int slot = slot_ids[b];
        if (slot < 0) continue;
        const int r0 = row_off[b];
        const int r1 = (b + 1 < B) ? row_off[b + 1] : M;
        const int C_b = r1 - r0;
        if (C_b <= 0 || C_b > kMaxChunkC || r0 < 0 || r1 > M) continue;
        const int N = C_b * kGdpRank;
        const bool want_m0 = (!ro_ghost) && (C_b > 1) && (v4_m0_dv != nullptr) && (b < v4_m0_max_drafts);

        for (int h = 0; h < n_heads; ++h) {
            float* s_h = ssm_state_slots +
                static_cast<size_t>(slot) * ssm_slot_stride +
                static_cast<size_t>(h) * (kGdpDv * kGdpDk);
            float* pre_h = (!ro_ghost && pre_ssm_dst != nullptr)
                ? (pre_ssm_dst + static_cast<size_t>(slot) * pre_ssm_slot_stride +
                   static_cast<size_t>(h) * (kGdpDv * kGdpDk))
                : nullptr;
            if (pre_h != nullptr) {
                std::memcpy(pre_h, s_h, kGdpDv * kGdpDk * sizeof(float));
            }
            const bool is_slow = (slow_head_mask != nullptr) && (slow_head_mask[h] != 0u);

            std::vector<float> s_work(kGdpDv * kGdpDk, 0.0f);
            if (is_slow) {
                std::memcpy(s_work.data(), s_h, kGdpDv * kGdpDk * sizeof(float));
            } else {
                for (int r = 0; r < kGdpDv; ++r) {
                    const float* row = s_h + static_cast<size_t>(r) * kGdpDk;
                    float row_max = 0.0f;
                    for (int c = 0; c < kGdpDk; ++c) {
                        if (std::isfinite(row[c])) row_max = std::max(row_max, std::fabs(row[c]));
                    }
                    int8_t exp2_val = 0;
                    float inv_scale = 0.0f;
                    if (std::isfinite(row_max) && row_max > 0.0f) {
                        int ef = 0;
                        (void)std::frexp(row_max, &ef);
                        int e = std::clamp(ef - 1, kBsInt16MinExp, kBsInt16MaxExp);
                        exp2_val = static_cast<int8_t>(e);
                        inv_scale = std::ldexp(1.0f, kBsInt16Bias - e);
                    }
                    const float scale_r = std::ldexp(1.0f, static_cast<int>(exp2_val) - kBsInt16Bias);
                    for (int c = 0; c < kGdpDk; ++c) {
                        const float v = std::isfinite(row[c]) ? row[c] : 0.0f;
                        const float qc = std::clamp(std::rint(v * inv_scale),
                                                    -static_cast<float>(kBsInt16MaxMag),
                                                    static_cast<float>(kBsInt16MaxMag));
                        s_work[static_cast<size_t>(r) * kGdpDk + static_cast<size_t>(c)] =
                            static_cast<float>(static_cast<int16_t>(static_cast<int>(qc))) * scale_r;
                    }
                }
            }

            if (ro_ghost) {
                for (int t = 0; t < C_b; ++t) {
                    const size_t m = static_cast<size_t>(r0 + t);
                    float qc[kGdpDk]{};
                    const float* q_ptr = q_f32 + (m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpDk;
                    std::memcpy(qc, q_ptr, kGdpDk * sizeof(float));
                    float cu[kGdpRank]{};
                    for (int u = kGdpRank - 1; u >= 0; --u) {
                        const float bu_raw = beta_f32[(m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpRank + static_cast<size_t>(u)];
                        const float bu = std::isfinite(bu_raw) ? bu_raw : 0.0f;
                        const float* ku = k_f32 + ((m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpRank + static_cast<size_t>(u)) * kGdpDk;
                        float dot = 0.0f;
                        for (int c = 0; c < kGdpDk; ++c) dot += ku[c] * qc[c];
                        cu[u] = bu * dot;
                        for (int c = 0; c < kGdpDk; ++c) qc[c] -= cu[u] * ku[c];
                    }
                    float gv = g_log_f32[m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)];
                    if (!std::isfinite(gv)) gv = 0.0f;
                    const float ge = std::exp(std::min(gv, 0.0f));
                    for (int r = 0; r < kGdpDv; ++r) {
                        float p_q = 0.0f;
                        for (int c = 0; c < kGdpDk; ++c) {
                            p_q += s_work[static_cast<size_t>(r) * kGdpDk + static_cast<size_t>(c)] * qc[c];
                        }
                        float o = ge * p_q;
                        for (int u = 0; u < kGdpRank; ++u) {
                            const float vr = v_f32[((m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpRank + static_cast<size_t>(u)) * kGdpDv + static_cast<size_t>(r)];
                            o += cu[u] * vr;
                        }
                        out_f32[(m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpDv + static_cast<size_t>(r)] = o;
                    }
                }
                continue;
            }

            std::vector<float> g_cum(static_cast<size_t>(C_b), 0.0f);
            float acc = 0.0f;
            for (int t = 0; t < C_b; ++t) {
                float gt = g_log_f32[static_cast<size_t>(r0 + t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)];
                if (!std::isfinite(gt)) gt = 0.0f;
                acc += std::min(gt, 0.0f);
                g_cum[static_cast<size_t>(t)] = acc;
            }
            std::vector<float> gamma(static_cast<size_t>(N), 0.0f);
            std::vector<float> beta(static_cast<size_t>(N), 0.0f);
            for (int i = 0; i < N; ++i) {
                const int t = i / kGdpRank;
                const int u = i - t * kGdpRank;
                gamma[static_cast<size_t>(i)] = std::exp(g_cum[static_cast<size_t>(t)]);
                const float bt = beta_f32[(static_cast<size_t>(r0 + t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpRank + static_cast<size_t>(u)];
                beta[static_cast<size_t>(i)] = std::isfinite(bt) ? bt : 0.0f;
            }
            int t_commit = -1;
            for (int t = 0; t < C_b; ++t) {
                const int d_idx = (row_draft_idx != nullptr) ? row_draft_idx[r0 + t] : -1;
                if (d_idx < 0) t_commit = t;
            }
            std::vector<float> L_tri(static_cast<size_t>((N * (N - 1)) / 2), 0.0f);
            for (int i = 1; i < N; ++i) {
                const int ti = i / kGdpRank;
                const int ui = i - ti * kGdpRank;
                const float* ki = k_f32 + ((static_cast<size_t>(r0 + ti) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpRank + static_cast<size_t>(ui)) * kGdpDk;
                const int tri_base = (i * (i - 1)) >> 1;
                for (int j = 0; j < i; ++j) {
                    const int tj = j / kGdpRank;
                    const int uj = j - tj * kGdpRank;
                    const float* kj = k_f32 + ((static_cast<size_t>(r0 + tj) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpRank + static_cast<size_t>(uj)) * kGdpDk;
                    float dot = 0.0f;
                    for (int c = 0; c < kGdpDk; ++c) dot += ki[c] * kj[c];
                    const float coc = std::exp(std::min(g_cum[static_cast<size_t>(ti)] - g_cum[static_cast<size_t>(tj)], 0.0f));
                    L_tri[static_cast<size_t>(tri_base + j)] = beta[static_cast<size_t>(i)] * coc * dot;
                }
            }

            std::vector<float> delta(static_cast<size_t>(kGdpDv * N), 0.0f);
            for (int r = 0; r < kGdpDv; ++r) {
                float* drow = delta.data() + static_cast<size_t>(r * N);
                for (int i = 0; i < N; ++i) {
                    const int ti = i / kGdpRank;
                    const int ui = i - ti * kGdpRank;
                    const float* ki = k_f32 + ((static_cast<size_t>(r0 + ti) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpRank + static_cast<size_t>(ui)) * kGdpDk;
                    float dot = 0.0f;
                    for (int c = 0; c < kGdpDk; ++c) dot += s_work[static_cast<size_t>(r) * kGdpDk + static_cast<size_t>(c)] * ki[c];
                    const float vir = v_f32[((static_cast<size_t>(r0 + ti) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpRank + static_cast<size_t>(ui)) * kGdpDv + static_cast<size_t>(r)];
                    drow[i] = beta[static_cast<size_t>(i)] * (vir - gamma[static_cast<size_t>(i)] * dot);
                }
                for (int i = 1; i < N; ++i) {
                    float sum = drow[i];
                    const int tri_base = (i * (i - 1)) >> 1;
                    for (int j = 0; j < i; ++j) {
                        sum -= L_tri[static_cast<size_t>(tri_base + j)] * drow[j];
                    }
                    drow[i] = sum;
                }
                if (row_draft_idx != nullptr && delta_dv != nullptr) {
                    for (int t = 0; t < C_b; ++t) {
                        const int d_idx = row_draft_idx[r0 + t];
                        if (d_idx >= 0 && d_idx < max_draft_rows) {
                            for (int u = 0; u < kGdpRank; ++u) {
                                const size_t dv_off =
                                    ((static_cast<size_t>(d_idx) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                     kGdpRank + static_cast<size_t>(u)) * kGdpDv + static_cast<size_t>(r);
                                delta_dv[dv_off] = drow[t * kGdpRank + u];
                            }
                        }
                    }
                }
                if (want_m0) {
                    for (int u = 0; u < kGdpRank; ++u) {
                        const size_t dv_off =
                            ((static_cast<size_t>(b) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                             kGdpRank + static_cast<size_t>(u)) * kGdpDv + static_cast<size_t>(r);
                        v4_m0_dv[dv_off] = drow[u];
                    }
                }
                for (int t = 0; t < C_b; ++t) {
                    const size_t m = static_cast<size_t>(r0 + t);
                    const float* qt = q_f32 + (m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpDk;
                    float p_q = 0.0f;
                    for (int c = 0; c < kGdpDk; ++c) p_q += s_work[static_cast<size_t>(r) * kGdpDk + static_cast<size_t>(c)] * qt[c];
                    const float gt = g_cum[static_cast<size_t>(t)];
                    float o = std::exp(gt) * p_q;
                    const int n_t = (t + 1) * kGdpRank;
                    for (int j = 0; j < n_t; ++j) {
                        const int tj = j / kGdpRank;
                        const int uj = j - tj * kGdpRank;
                        const float* kj = k_f32 + ((static_cast<size_t>(r0 + tj) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpRank + static_cast<size_t>(uj)) * kGdpDk;
                        float dkq = 0.0f;
                        for (int c = 0; c < kGdpDk; ++c) dkq += kj[c] * qt[c];
                        const float coc = std::exp(std::min(gt - g_cum[static_cast<size_t>(tj)], 0.0f));
                        o += coc * drow[j] * dkq;
                    }
                    out_f32[(m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpDv + static_cast<size_t>(r)] = o;
                }
                if (t_commit >= 0) {
                    const float g_c = g_cum[static_cast<size_t>(t_commit)];
                    const float gec = std::exp(g_c);
                    const int n_c = (t_commit + 1) * kGdpRank;
                    float* s_row = s_h + static_cast<size_t>(r) * kGdpDk;
                    for (int c = 0; c < kGdpDk; ++c) s_row[c] *= gec;
                    for (int j = 0; j < n_c; ++j) {
                        const int tj = j / kGdpRank;
                        const int uj = j - tj * kGdpRank;
                        const float* kj = k_f32 + ((static_cast<size_t>(r0 + tj) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * kGdpRank + static_cast<size_t>(uj)) * kGdpDk;
                        const float dw = drow[j] * std::exp(std::min(g_c - g_cum[static_cast<size_t>(tj)], 0.0f));
                        for (int c = 0; c < kGdpDk; ++c) s_row[c] += dw * kj[c];
                    }
                }
            }
        }
    }
    return Status::Ok;
}

// ============================================================================
// Pillar 2: F3 WideRes-FP24 Any-M Eligibility (lifts artificial M <= 16 cap)
// ============================================================================

inline constexpr int kF3MaxGridM = 65535;

inline constexpr int compute_f3_stats_cap_m(int max_chunk) noexcept {
    if (max_chunk <= kMaxBatchM) return kMaxBatchM;
    return (max_chunk < kF3MaxGridM) ? max_chunk : kF3MaxGridM;
}

inline F3WiringDecision evaluate_f3_wideres_fp24_any_m_eligibility(
    bool flag_on,
    bool wide_res_fp24,
    int M,
    int max_m_cap,
    int H,
    int num_res,
    int read_lim,
    bool wr_tiled,
    bool ptrs_ready) noexcept
{
    F3WiringDecision d{};
    if (!flag_on) {
        d.status = Status::InvalidParam;
        d.reject_reason = F3RejectReason::FlagOff;
        return d;
    }
    if (!wide_res_fp24 || wr_tiled) {
        d.status = Status::InvalidParam;
        d.reject_reason = F3RejectReason::WideResIncompatible;
        return d;
    }
    if (max_m_cap <= 0 || max_m_cap > kF3MaxGridM ||
        M <= 0 || M > max_m_cap ||
        H <= 0 || num_res <= 0 || num_res > kF3MaxNumRes ||
        read_lim > M) {
        d.status = Status::InvalidShape;
        d.reject_reason = F3RejectReason::BadShape;
        return d;
    }
    if (!ptrs_ready) {
        d.status = Status::NullPointer;
        d.reject_reason = F3RejectReason::MissingPtrs;
        return d;
    }
    d.eligible = true;
    d.status = Status::Ok;
    d.reject_reason = F3RejectReason::None;
    return d;
}

inline Status f3_wideres_fp24_any_m_ref(
    uint16_t* streams_hi,
    uint8_t* streams_lo,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    float* sum_sq_out,
    float* inv_rms_out,
    int M,
    int H,
    int num_res,
    float eps,
    int read_lim) noexcept
{
    if (!streams_hi || !streams_lo || !write_logit || !retention_logit) {
        return Status::NullPointer;
    }
    if (M <= 0 || M > kF3MaxGridM || H <= 0 || num_res <= 0 || num_res > kF3MaxNumRes || read_lim > M) {
        return Status::InvalidShape;
    }
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(max_forget)) {
        return Status::InvalidParam;
    }

    float ws[kF3MaxNumRes]{}, rets[kF3MaxNumRes]{}, r1s[kF3MaxNumRes]{}, r2s[kF3MaxNumRes]{};
    for (int s = 0; s < num_res; ++s) {
        ws[s]   = 2.0f * w150a::sigmoid_safe_ref(write_logit[s]);
        rets[s] = 1.0f - max_forget * w150a::sigmoid_neg_safe_ref(retention_logit[s]);
        if (read_logit1) r1s[s] = w150a::sigmoid_safe_ref(read_logit1[s]);
        if (read_logit2) r2s[s] = w150a::sigmoid_safe_ref(read_logit2[s]);
    }
    const int eff_lim = (read_lim < 0) ? M : read_lim;

    for (int m = 0; m < M; ++m) {
        const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
        const size_t base_off = tok_off * static_cast<size_t>(num_res);
        const bool do_read = (m < eff_lim);
        const bool has_out1 = do_read && out1 && read_logit1;
        const bool has_out2 = do_read && out2 && read_logit2;

        float sq1 = 0.0f, sq2 = 0.0f;
        std::vector<float> m1(has_out1 ? static_cast<size_t>(H) : 0u, 0.0f);
        std::vector<float> m2(has_out2 ? static_cast<size_t>(H) : 0u, 0.0f);
        for (int d = 0; d < H; ++d) {
            const float u = (update ? update[tok_off + static_cast<size_t>(d)] : 0.0f) +
                            (extra_update ? extra_update[tok_off + static_cast<size_t>(d)] : 0.0f);
            float mix1 = 0.0f, mix2 = 0.0f;
            for (int s = 0; s < num_res; ++s) {
                const size_t off = base_off + static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d);
                const float oldv = w150a::fp24_to_fp32_ref(streams_hi[off], streams_lo[off]);
                const float upd = std::fma(oldv, rets[s], u * ws[s]);
                w150a::fp32_to_fp24_rne_ref(upd, streams_hi[off], streams_lo[off]);
                if (has_out1) mix1 = std::fma(r1s[s], upd, mix1);
                if (has_out2) mix2 = std::fma(r2s[s], upd, mix2);
            }
            if (has_out1) {
                m1[static_cast<size_t>(d)] = mix1;
                sq1 = std::fma(mix1, mix1, sq1);
            }
            if (has_out2) {
                m2[static_cast<size_t>(d)] = mix2;
                sq2 = std::fma(mix2, mix2, sq2);
            }
        }
        if (has_out1) {
            const float inv1 = 1.0f / std::sqrt(sq1 / static_cast<float>(H) + eps);
            if (sum_sq_out) sum_sq_out[m] = sq1;
            if (inv_rms_out) inv_rms_out[m] = inv1;
            for (int d = 0; d < H; ++d) {
                const float w1 = norm_w1 ? norm_w1[d] : 1.0f;
                out1[tok_off + static_cast<size_t>(d)] = m1[static_cast<size_t>(d)] * (inv1 * w1);
            }
        }
        if (has_out2) {
            const float inv2 = 1.0f / std::sqrt(sq2 / static_cast<float>(H) + eps);
            for (int d = 0; d < H; ++d) {
                const float w2 = norm_w2 ? norm_w2[d] : 1.0f;
                out2[tok_off + static_cast<size_t>(d)] = m2[static_cast<size_t>(d)] * (inv2 * w2);
            }
        }
    }
    return Status::Ok;
}

// ============================================================================
// Pillar 3: Live B=4 SunBlockVerifier (arXiv:2403.10444, exact TVD=0)
// ============================================================================

struct alignas(16) BlockVerifyRowExport {
    float   p_draft  = 0.0f; // Exact filtered target probability P(draft_m | x) in [0, 1]
    int32_t tok_all  = -1;   // Exact Gumbel-max sample from full filtered target p_m
    int32_t tok_ex   = -1;   // Exact Gumbel-max sample from p_m \ {draft_m}
    int32_t draft_id = -1;   // Draft token id checked at this row (-1 on bonus row)
};
static_assert(sizeof(BlockVerifyRowExport) == 16u, "BlockVerifyRowExport must stay 16 bytes");

inline bool parse_b4_block_verify_2403_env(const char* raw) noexcept {
    return w153e::parse_env_bool_default_false(raw);
}

inline int resolve_b4_block_verify_stop_limit(
    const int64_t* draft_ids,
    int dk,
    int32_t stop_tok) noexcept
{
    if (dk <= 0) return 0;
    if (!draft_ids || stop_tok < 0) return dk;
    for (int i = 0; i < dk; ++i) {
        if (draft_ids[i] == static_cast<int64_t>(stop_tok)) {
            return i;
        }
    }
    return dk;
}

inline uint64_t derive_b4_block_verify_seed(uint64_t row_seed, int slot_idx) noexcept {
    uint64_t s = row_seed ^ 0x240310444ULL ^ (static_cast<uint64_t>(slot_idx + 1) * 0x9e3779b97f4a7c15ULL);
    return w153e::splitmix64_next(s);
}

// Applies exact Sun et al. (arXiv:2403.10444) point-mass Block Verification for one
// sampled B=4 slot using the GPU-exported exact (p_draft, tok_all, tok_ex, draft_id) rows.
// Fail-closed: if any exported row has draft_id mismatch or invalid tok_all, returns
// used_bv=false so the caller falls back verbatim to the GPU sampler output.
struct B4BlockVerifySlotOutcome {
    bool used_bv = false;
    int  kept    = 0;
    int  emitted = 1;
};

inline B4BlockVerifySlotOutcome apply_b4_block_verify_slot_point_mass(
    const BlockVerifyRowExport* row_exports,
    const int64_t* draft_ids,
    int dk,
    int32_t stop_tok,
    uint64_t row_seed,
    int slot_idx,
    int64_t emitted_out[5],
    w153e::W153eTelemetry* telem = nullptr) noexcept
{
    B4BlockVerifySlotOutcome out{};
    if (!row_exports || !draft_ids || !emitted_out || dk <= 0 || dk > 4) {
        return out;
    }
    // Validate exported rows fail-closed before mutating emitted_out.
    double p_at[4] = {};
    int32_t d_i32[4] = {};
    for (int i = 0; i < dk; ++i) {
        if (row_exports[i].draft_id != static_cast<int32_t>(draft_ids[i])) {
            return out;
        }
        if (row_exports[i].tok_all < 0) {
            return out;
        }
        const float pd = row_exports[i].p_draft;
        p_at[i] = (std::isfinite(pd)) ? std::clamp(static_cast<double>(pd), 0.0, 1.0) : 0.0;
        d_i32[i] = static_cast<int32_t>(draft_ids[i]);
    }
    if (row_exports[dk].tok_all < 0) {
        return out;
    }

    const int eff_limit = resolve_b4_block_verify_stop_limit(draft_ids, dk, stop_tok);
    uint64_t rng_state = derive_b4_block_verify_seed(row_seed, slot_idx);
    const auto bv = w153e::SunBlockVerifier::verify_block_point_mass(
        p_at, d_i32, dk, rng_state,
        [row_exports](int row_idx, int excl, double /*u*/) -> int32_t {
            const auto& ex = row_exports[row_idx];
            if (excl >= 0 && ex.tok_ex >= 0) return ex.tok_ex;
            return ex.tok_all;
        },
        eff_limit);

    for (int i = 0; i < bv.kept; ++i) {
        emitted_out[i] = static_cast<int64_t>(d_i32[i]);
    }
    emitted_out[bv.kept] = static_cast<int64_t>(bv.next_token);

    if (telem != nullptr) {
        telem->block_verify_calls.fetch_add(1, std::memory_order_relaxed);
        telem->block_verify_point_mass_calls.fetch_add(1, std::memory_order_relaxed);
        telem->block_verify_kept_tokens.fetch_add(
            static_cast<uint64_t>(bv.kept), std::memory_order_relaxed);
    }

    out.used_bv = true;
    out.kept = bv.kept;
    out.emitted = 1 + bv.kept;
    return out;
}

// ============================================================================
// Device-side bodies (compiled on HIP/gfx1100 and optionally in CPU lane tests)
// ============================================================================
#if defined(__HIPCC__) || defined(HF_W154A_DEVICE_CODE)

__device__ __forceinline__ float w154a_hw_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
    return v;
}

__device__ __forceinline__ float w154a_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
    return w154a_hw_sum(v);
}

__device__ __forceinline__ float w154a_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16, 32));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8, 32));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4, 32));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2, 32));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1, 32));
    return v;
}

__device__ __forceinline__ bool w154a_isfinite(float x) {
    return isfinite(x);
}

__device__ __forceinline__ float w154a_silu_safe(float x) {
    if (x >= 0.0f) {
        const float e = __expf(-x);
        return x / (1.0f + e);
    }
    const float e = __expf(x);
    return x * (e / (1.0f + e));
}

template <bool RO_GHOST>
__device__ __forceinline__ void f2_conv_silu_l2_pack_ragged_slot_body(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    const float* __restrict__ g_log_in,
    const float* __restrict__ beta_in,
    const int32_t* __restrict__ slot_ids,
    size_t conv_slot_stride,
    float* __restrict__ q_f2,
    float* __restrict__ k_f2,
    float* __restrict__ v_f2,
    float* __restrict__ g_f2,
    float* __restrict__ beta_f2,
    const int32_t* __restrict__ d_row_draft_idx,
    int max_draft_rows,
    float* __restrict__ delta_qkv_raw,
    float* __restrict__ delta_kn,
    float* __restrict__ delta_g_exp,
    float* __restrict__ pre_conv_dst,
    size_t pre_conv_slot_stride,
    float* __restrict__ v4_m0_qkv_raw,
    float* __restrict__ v4_m0_kn,
    float* __restrict__ v4_m0_g_exp,
    int v4_m0_max_drafts,
    const int32_t* __restrict__ d_row_off,
    int B,
    int M,
    int n_heads)
{
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (h >= n_heads || b >= B || M <= 0) return;

    const int r0 = (d_row_off != nullptr) ? d_row_off[b] : 0;
    const int r1 = (d_row_off != nullptr) ? ((b + 1 < B) ? d_row_off[b + 1] : M) : M;
    const int C_b = r1 - r0;
    if (C_b <= 0 || C_b > kMaxChunkC || r0 < 0 || r1 > M) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int DK = kGdpDk;
    constexpr int DV = kGdpDv;
    constexpr int R  = kGdpRank;
    const size_t q_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(DK);
    const size_t k_dim = q_dim * static_cast<size_t>(R);
    const size_t v_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(R) * static_cast<size_t>(DV);
    const size_t qkv_stride = q_dim + k_dim + v_dim;
    const size_t g_dim = static_cast<size_t>(n_heads);
    const size_t beta_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(R);

    float* const c_slot = conv_state + static_cast<size_t>(slot) * conv_slot_stride;
    float* const pre_slot = (!RO_GHOST && pre_conv_dst != nullptr)
        ? (pre_conv_dst + static_cast<size_t>(slot) * pre_conv_slot_stride)
        : nullptr;
    const bool want_m0 = (!RO_GHOST) && (C_b > 1) && (v4_m0_kn != nullptr) &&
                         (v4_m0_g_exp != nullptr) && (b < v4_m0_max_drafts);

    if (warp <= R) {
        const bool is_q = (warp == 0);
        const int u = warp - 1;
        const size_t local_base = is_q
            ? (static_cast<size_t>(h) * static_cast<size_t>(DK))
            : ((static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK));
        const size_t ch_base = (is_q ? local_base : (q_dim + local_base)) + static_cast<size_t>(lane << 2);
        const size_t conv_off = ch_base * 3u;

        const float4 w0 = *reinterpret_cast<const float4*>(conv_w + ch_base * 4u);
        const float4 w1 = *reinterpret_cast<const float4*>(conv_w + ch_base * 4u + 4u);
        const float4 w2 = *reinterpret_cast<const float4*>(conv_w + ch_base * 4u + 8u);
        const float4 w3 = *reinterpret_cast<const float4*>(conv_w + ch_base * 4u + 12u);

        const float4 p0 = *reinterpret_cast<const float4*>(c_slot + conv_off);
        const float4 p1 = *reinterpret_cast<const float4*>(c_slot + conv_off + 4u);
        const float4 p2 = *reinterpret_cast<const float4*>(c_slot + conv_off + 8u);
        if constexpr (!RO_GHOST) {
            if (pre_slot != nullptr) {
                *reinterpret_cast<float4*>(pre_slot + conv_off)      = p0;
                *reinterpret_cast<float4*>(pre_slot + conv_off + 4u) = p1;
                *reinterpret_cast<float4*>(pre_slot + conv_off + 8u) = p2;
            }
        }
        float4 h0 = make_float4(p0.x, p0.w, p1.z, p2.y);
        float4 h1 = make_float4(p0.y, p1.x, p1.w, p2.z);
        float4 h2 = make_float4(p0.z, p1.y, p2.x, p2.w);

        const float4 cw0 = make_float4(w0.x, w1.x, w2.x, w3.x);
        const float4 cw1 = make_float4(w0.y, w1.y, w2.y, w3.y);
        const float4 cw2 = make_float4(w0.z, w1.z, w2.z, w3.z);
        const float4 cw3 = make_float4(w0.w, w1.w, w2.w, w3.w);

        for (int t = 0; t < C_b; ++t) {
            const size_t m = static_cast<size_t>(r0 + t);
            const int draft_idx = (!RO_GHOST && d_row_draft_idx != nullptr) ? d_row_draft_idx[m] : -1;
            const bool emit_draft = (!RO_GHOST) && (d_row_draft_idx != nullptr) &&
                                    (draft_idx >= 0) && (draft_idx < max_draft_rows);
            const bool emit_m0 = want_m0 && (t == 0);
            float* const dst = (is_q ? (q_f2 + m * q_dim) : (k_f2 + m * k_dim))
                               + local_base + static_cast<size_t>(lane << 2);
            const float* const src = (qkv_in != nullptr)
                ? (qkv_in + m * qkv_stride + ch_base)
                : dst;
            const float4 x = *reinterpret_cast<const float4*>(src);
            if constexpr (!RO_GHOST) {
                if (emit_draft && delta_qkv_raw != nullptr) {
                    *reinterpret_cast<float4*>(
                        delta_qkv_raw + static_cast<size_t>(draft_idx) * qkv_stride + ch_base) = x;
                }
                if (emit_m0 && v4_m0_qkv_raw != nullptr) {
                    *reinterpret_cast<float4*>(
                        v4_m0_qkv_raw + static_cast<size_t>(b) * qkv_stride + ch_base) = x;
                }
            }
            const float4 y = make_float4(
                w154a_silu_safe(fmaf(cw0.x, h0.x, fmaf(cw1.x, h1.x, fmaf(cw2.x, h2.x, cw3.x * x.x)))),
                w154a_silu_safe(fmaf(cw0.y, h0.y, fmaf(cw1.y, h1.y, fmaf(cw2.y, h2.y, cw3.y * x.y)))),
                w154a_silu_safe(fmaf(cw0.z, h0.z, fmaf(cw1.z, h1.z, fmaf(cw2.z, h2.z, cw3.z * x.z)))),
                w154a_silu_safe(fmaf(cw0.w, h0.w, fmaf(cw1.w, h1.w, fmaf(cw2.w, h2.w, cw3.w * x.w)))));
            if constexpr (!RO_GHOST) {
                h0 = h1; h1 = h2; h2 = x;
                if (draft_idx < 0) {
                    *reinterpret_cast<float4*>(c_slot + conv_off)      = make_float4(h0.x, h1.x, h2.x, h0.y);
                    *reinterpret_cast<float4*>(c_slot + conv_off + 4u) = make_float4(h1.y, h2.y, h0.z, h1.z);
                    *reinterpret_cast<float4*>(c_slot + conv_off + 8u) = make_float4(h2.z, h0.w, h1.w, h2.w);
                }
            }

            float sq = w154a_warp_sum(fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w))));
            float inv = rsqrtf(sq + 1e-6f);
            if (is_q) inv *= kInvSqrtDk128;
            const float4 yn = make_float4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
            *reinterpret_cast<float4*>(dst) = yn;
            if constexpr (!RO_GHOST) {
                if (emit_draft && !is_q && delta_kn != nullptr) {
                    const size_t kn_off =
                        ((static_cast<size_t>(draft_idx) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                         static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK) +
                        static_cast<size_t>(lane << 2);
                    *reinterpret_cast<float4*>(delta_kn + kn_off) = yn;
                }
                if (emit_m0 && !is_q && v4_m0_kn != nullptr) {
                    const size_t kn_off =
                        ((static_cast<size_t>(b) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                         static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK) +
                        static_cast<size_t>(lane << 2);
                    *reinterpret_cast<float4*>(v4_m0_kn + kn_off) = yn;
                }
            }
        }
    } else if (warp <= 2 * R) {
        const int u = warp - (R + 1);
        const size_t local_base = (static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DV);
        const size_t ch0 = q_dim + k_dim + local_base + static_cast<size_t>(lane);
        const size_t ch1 = ch0 + 32u;

        const float4 w0 = *reinterpret_cast<const float4*>(conv_w + ch0 * 4u);
        const float4 w1 = *reinterpret_cast<const float4*>(conv_w + ch1 * 4u);
        float h0a = c_slot[ch0 * 3u], h1a = c_slot[ch0 * 3u + 1u], h2a = c_slot[ch0 * 3u + 2u];
        float h0b = c_slot[ch1 * 3u], h1b = c_slot[ch1 * 3u + 1u], h2b = c_slot[ch1 * 3u + 2u];
        if constexpr (!RO_GHOST) {
            if (pre_slot != nullptr) {
                pre_slot[ch0 * 3u] = h0a; pre_slot[ch0 * 3u + 1u] = h1a; pre_slot[ch0 * 3u + 2u] = h2a;
                pre_slot[ch1 * 3u] = h0b; pre_slot[ch1 * 3u + 1u] = h1b; pre_slot[ch1 * 3u + 2u] = h2b;
            }
        }

        for (int t = 0; t < C_b; ++t) {
            const size_t m = static_cast<size_t>(r0 + t);
            const int draft_idx = (!RO_GHOST && d_row_draft_idx != nullptr) ? d_row_draft_idx[m] : -1;
            const bool emit_draft = (!RO_GHOST) && (d_row_draft_idx != nullptr) &&
                                    (draft_idx >= 0) && (draft_idx < max_draft_rows);
            const bool emit_m0 = want_m0 && (t == 0);
            float* const dst0 = v_f2 + m * v_dim + local_base + static_cast<size_t>(lane);
            float* const dst1 = dst0 + 32u;
            const float xa = (qkv_in != nullptr) ? qkv_in[m * qkv_stride + ch0] : *dst0;
            const float xb = (qkv_in != nullptr) ? qkv_in[m * qkv_stride + ch1] : *dst1;
            if constexpr (!RO_GHOST) {
                if (emit_draft && delta_qkv_raw != nullptr) {
                    delta_qkv_raw[static_cast<size_t>(draft_idx) * qkv_stride + ch0] = xa;
                    delta_qkv_raw[static_cast<size_t>(draft_idx) * qkv_stride + ch1] = xb;
                }
                if (emit_m0 && v4_m0_qkv_raw != nullptr) {
                    v4_m0_qkv_raw[static_cast<size_t>(b) * qkv_stride + ch0] = xa;
                    v4_m0_qkv_raw[static_cast<size_t>(b) * qkv_stride + ch1] = xb;
                }
            }
            const float ya = w154a_silu_safe(fmaf(w0.x, h0a, fmaf(w0.y, h1a, fmaf(w0.z, h2a, w0.w * xa))));
            const float yb = w154a_silu_safe(fmaf(w1.x, h0b, fmaf(w1.y, h1b, fmaf(w1.z, h2b, w1.w * xb))));
            if constexpr (!RO_GHOST) {
                h0a = h1a; h1a = h2a; h2a = xa;
                h0b = h1b; h1b = h2b; h2b = xb;
                if (draft_idx < 0) {
                    c_slot[ch0 * 3u] = h0a; c_slot[ch0 * 3u + 1u] = h1a; c_slot[ch0 * 3u + 2u] = h2a;
                    c_slot[ch1 * 3u] = h0b; c_slot[ch1 * 3u + 1u] = h1b; c_slot[ch1 * 3u + 2u] = h2b;
                }
            }
            *dst0 = ya;
            *dst1 = yb;
        }
    } else if (lane == 0) {
        for (int t = 0; t < C_b; ++t) {
            const size_t m = static_cast<size_t>(r0 + t);
            const float gv = g_log_in[m * g_dim + static_cast<size_t>(h)];
            g_f2[m * g_dim + static_cast<size_t>(h)] = gv;
            if constexpr (!RO_GHOST) {
                const float gc = w154a_isfinite(gv) ? fminf(gv, 0.0f) : 0.0f;
                const float ge = expf(gc);
                if (d_row_draft_idx != nullptr && delta_g_exp != nullptr) {
                    const int draft_idx = d_row_draft_idx[m];
                    if (draft_idx >= 0 && draft_idx < max_draft_rows) {
                        delta_g_exp[static_cast<size_t>(draft_idx) * g_dim + static_cast<size_t>(h)] = ge;
                    }
                }
                if (want_m0 && t == 0) {
                    v4_m0_g_exp[static_cast<size_t>(b) * g_dim + static_cast<size_t>(h)] = ge;
                }
            }
            for (int u = 0; u < R; ++u) {
                const size_t bi = m * beta_dim + static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u);
                beta_f2[bi] = beta_in[bi];
            }
        }
    }
}

template <bool RO_GHOST>
__device__ __forceinline__ void f2_wy_bs_int16_ragged_slot_body(
    const float* __restrict__ q_f32,
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    const float* __restrict__ g_log_f32,
    const float* __restrict__ beta_f32,
    float* __restrict__ ssm_state_slots,
    const int32_t* __restrict__ slot_ids,
    size_t ssm_slot_stride,
    const int32_t* __restrict__ d_row_draft_idx,
    int max_draft_rows,
    float* __restrict__ delta_dv,
    float* __restrict__ out_f32,
    float* __restrict__ pre_ssm_dst,
    size_t pre_ssm_slot_stride,
    float* __restrict__ v4_m0_dv,
    int v4_m0_max_drafts,
    const uint8_t* __restrict__ slow_head_mask,
    const int32_t* __restrict__ d_row_off,
    int B,
    int M,
    int n_heads)
{
    __shared__ int16_t s_state[kGdpDv * kGdpDk];           // 16,384 B
    __shared__ float   s_L_tri[kWyTriElems];               //  4,512 B
    __shared__ float   s_delta[kWyDvTile * kMaxWySteps];   //  3,072 B
    __shared__ float   s_q_buf[kGdpDk];                    //    512 B
    __shared__ float   s_k_buf[kGdpDk];                    //    512 B
    __shared__ float   s_g_cum[kMaxChunkC];                //     64 B
    __shared__ float   s_gamma[kMaxWySteps];               //    192 B
    __shared__ float   s_beta[kMaxWySteps];                //    192 B
    [[maybe_unused]] __shared__ float s_red[8];            //     32 B
    __shared__ int8_t  s_exp[kGdpDv];                      //     64 B

    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (h >= n_heads || b >= B || M <= 0) return;

    const int r0 = (d_row_off != nullptr) ? d_row_off[b] : 0;
    const int r1 = (d_row_off != nullptr) ? ((b + 1 < B) ? d_row_off[b + 1] : M) : M;
    const int C_b = r1 - r0;
    if (C_b <= 0 || C_b > kMaxChunkC || r0 < 0 || r1 > M) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw   = lane >> 4;
    const int ln   = lane & 15;
    const int c0   = ln << 3;
    const int N    = C_b * kGdpRank;

    float* const s_h_f32 = ssm_state_slots +
        static_cast<size_t>(slot) * ssm_slot_stride +
        static_cast<size_t>(h) * static_cast<size_t>(kGdpDv * kGdpDk);
    float* const pre_h_f32 = (!RO_GHOST && pre_ssm_dst != nullptr)
        ? (pre_ssm_dst +
           static_cast<size_t>(slot) * pre_ssm_slot_stride +
           static_cast<size_t>(h) * static_cast<size_t>(kGdpDv * kGdpDk))
        : nullptr;

    const bool is_slow = (slow_head_mask != nullptr) && (slow_head_mask[h] != 0u);

    if (is_slow) {
        if constexpr (!RO_GHOST) {
            if (pre_h_f32 != nullptr) {
                for (int idx = tid; idx < kGdpDv * kGdpDk; idx += 256) {
                    pre_h_f32[idx] = s_h_f32[idx];
                }
            }
        }
    } else {
        for (int r = warp; r < kGdpDv; r += 8) {
            const float* const src = s_h_f32 + static_cast<size_t>(r) * static_cast<size_t>(kGdpDk);
            int16_t* const dst = s_state + r * kGdpDk;
            float local_max = 0.0f;
            for (int c = lane; c < kGdpDk; c += 32) {
                const float v = src[c];
                if constexpr (!RO_GHOST) {
                    if (pre_h_f32 != nullptr) {
                        pre_h_f32[static_cast<size_t>(r) * static_cast<size_t>(kGdpDk) + static_cast<size_t>(c)] = v;
                    }
                }
                if (w154a_isfinite(v)) local_max = fmaxf(local_max, fabsf(v));
            }
            const float row_max = w154a_warp_max(local_max);
            int8_t exp2_val = 0;
            float inv_scale = 0.0f;
            if (w154a_isfinite(row_max) && row_max > 0.0f) {
                int e_frexp = 0;
                (void)frexpf(row_max, &e_frexp);
                int e = e_frexp - 1;
                if (e < kBsInt16MinExp) e = kBsInt16MinExp;
                if (e > kBsInt16MaxExp) e = kBsInt16MaxExp;
                exp2_val = static_cast<int8_t>(e);
                inv_scale = ldexpf(1.0f, kBsInt16Bias - e);
            }
            if (lane == 0) {
                s_exp[r] = exp2_val;
            }
            for (int c = lane; c < kGdpDk; c += 32) {
                const float v = w154a_isfinite(src[c]) ? src[c] : 0.0f;
                const float qf = rintf(v * inv_scale);
                const float qc = fminf(fmaxf(qf, -static_cast<float>(kBsInt16MaxMag)),
                                       static_cast<float>(kBsInt16MaxMag));
                dst[c] = static_cast<int16_t>(static_cast<int>(qc));
            }
        }
    }

    if constexpr (RO_GHOST) {
        __syncthreads();
        float* const s_k_ghost = s_L_tri;
        for (int t = 0; t < C_b; ++t) {
            const size_t m = static_cast<size_t>(r0 + t);
            const size_t q_off = (m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * static_cast<size_t>(kGdpDk);
            if (tid < kGdpDk) {
                s_q_buf[tid] = q_f32[q_off + static_cast<size_t>(tid)];
            }
            for (int u = 0; u < kGdpRank; ++u) {
                if (tid < kGdpDk) {
                    const size_t k_off = ((m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                          static_cast<size_t>(kGdpRank) + static_cast<size_t>(u)) * static_cast<size_t>(kGdpDk);
                    s_k_ghost[u * kGdpDk + tid] = k_f32[k_off + static_cast<size_t>(tid)];
                }
            }
            if (tid < kGdpRank) {
                const float bt = beta_f32[(m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                          static_cast<size_t>(kGdpRank) + static_cast<size_t>(tid)];
                s_beta[tid] = w154a_isfinite(bt) ? bt : 0.0f;
            }
            if (tid == 0) {
                float gv = g_log_f32[m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)];
                if (!w154a_isfinite(gv)) gv = 0.0f;
                s_g_cum[0] = expf(fminf(gv, 0.0f));
            }
            __syncthreads();

            if (warp == 0) {
                const int c4 = lane << 2;
                float4 qc = *reinterpret_cast<const float4*>(s_q_buf + c4);
                for (int u = kGdpRank - 1; u >= 0; --u) {
                    const float bu = s_beta[u];
                    const float4 ku = *reinterpret_cast<const float4*>(s_k_ghost + u * kGdpDk + c4);
                    const float dot = w154a_warp_sum(
                        fmaf(ku.x, qc.x, fmaf(ku.y, qc.y, fmaf(ku.z, qc.z, ku.w * qc.w))));
                    const float cu = bu * dot;
                    qc.x = fmaf(-cu, ku.x, qc.x);
                    qc.y = fmaf(-cu, ku.y, qc.y);
                    qc.z = fmaf(-cu, ku.z, qc.z);
                    qc.w = fmaf(-cu, ku.w, qc.w);
                    if (lane == 0) s_beta[u] = cu;
                }
                *reinterpret_cast<float4*>(s_q_buf + c4) = qc;
            }
            __syncthreads();

            const float ge = s_g_cum[0];
            for (int r_base = 0; r_base < kGdpDv; r_base += 16) {
                const int dr = warp * 2 + hw;
                const int r = r_base + dr;
                float scale_r = 1.0f;
                if (!is_slow) scale_r = ldexpf(1.0f, static_cast<int>(s_exp[r]) - kBsInt16Bias);
                float p_q = 0.0f;
                if (is_slow) {
                    const float* srow = s_h_f32 + static_cast<size_t>(r) * static_cast<size_t>(kGdpDk) +
                                        static_cast<size_t>(c0);
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        p_q = fmaf(srow[d], s_q_buf[c0 + d], p_q);
                    }
                } else {
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        p_q = fmaf(static_cast<float>(s_state[r * kGdpDk + c0 + d]), s_q_buf[c0 + d], p_q);
                    }
                }
                p_q = w154a_hw_sum(p_q) * scale_r;
                if (ln == 0) {
                    float o = ge * p_q;
                    for (int u = 0; u < kGdpRank; ++u) {
                        const size_t v_off = ((m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                              static_cast<size_t>(kGdpRank) + static_cast<size_t>(u)) *
                                             static_cast<size_t>(kGdpDv) + static_cast<size_t>(r);
                        o = fmaf(s_beta[u], v_f32[v_off], o);
                    }
                    out_f32[(m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                            static_cast<size_t>(kGdpDv) + static_cast<size_t>(r)] = o;
                }
            }
            __syncthreads();
        }
        return;
    }

    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < C_b; ++t) {
            float gt = g_log_f32[static_cast<size_t>(r0 + t) * static_cast<size_t>(n_heads) +
                                 static_cast<size_t>(h)];
            if (!w154a_isfinite(gt)) gt = 0.0f;
            gt = fminf(gt, 0.0f);
            acc += gt;
            s_g_cum[t] = acc;
        }
    }
    __syncthreads();

    if (tid < N) {
        const int t = tid / kGdpRank;
        const int u = tid - t * kGdpRank;
        s_gamma[tid] = expf(s_g_cum[t]);
        const float bt = beta_f32[(static_cast<size_t>(r0 + t) * static_cast<size_t>(n_heads) +
                                   static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank) +
                                  static_cast<size_t>(u)];
        s_beta[tid] = w154a_isfinite(bt) ? bt : 0.0f;
    }
    __syncthreads();

    int t_commit = -1;
    for (int t = 0; t < C_b; ++t) {
        const int d_idx = (d_row_draft_idx != nullptr) ? d_row_draft_idx[r0 + t] : -1;
        if (d_idx < 0) t_commit = t;
    }
    const bool want_m0 = (C_b > 1) && (v4_m0_dv != nullptr) && (b < v4_m0_max_drafts);

    for (int i = 1; i < N; ++i) {
        const int ti = i / kGdpRank;
        const int ui = i - ti * kGdpRank;
        const float* ki_ptr = k_f32 + ((static_cast<size_t>(r0 + ti) * static_cast<size_t>(n_heads) +
                                        static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank) +
                                       static_cast<size_t>(ui)) * static_cast<size_t>(kGdpDk);
        if (tid < kGdpDk) {
            s_k_buf[tid] = ki_ptr[tid];
        }
        __syncthreads();

        const float gi = s_g_cum[ti];
        const float bi = s_beta[i];
        const int tri_base = (i * (i - 1)) >> 1;
        for (int j = warp; j < i; j += 8) {
            const int tj = j / kGdpRank;
            const int uj = j - tj * kGdpRank;
            const float* kj_ptr = k_f32 + ((static_cast<size_t>(r0 + tj) * static_cast<size_t>(n_heads) +
                                            static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank) +
                                           static_cast<size_t>(uj)) * static_cast<size_t>(kGdpDk);
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int c = (lane << 2) + d;
                dot = fmaf(s_k_buf[c], kj_ptr[c], dot);
            }
            dot = w154a_warp_sum(dot);
            if (lane == 0) {
                const float coc = expf(fminf(gi - s_g_cum[tj], 0.0f));
                s_L_tri[tri_base + j] = bi * coc * dot;
            }
        }
        __syncthreads();
    }

    for (int r_base = 0; r_base < kGdpDv; r_base += kWyDvTile) {
        const int dr = warp * 2 + hw;
        const int r  = r_base + dr;
        float scale_r = 1.0f;
        if (!is_slow) scale_r = ldexpf(1.0f, static_cast<int>(s_exp[r]) - kBsInt16Bias);

        for (int i = 0; i < N; ++i) {
            const int ti = i / kGdpRank;
            const int ui = i - ti * kGdpRank;
            const float* ki_ptr = k_f32 + ((static_cast<size_t>(r0 + ti) * static_cast<size_t>(n_heads) +
                                            static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank) +
                                           static_cast<size_t>(ui)) * static_cast<size_t>(kGdpDk);
            if (tid < kGdpDk) {
                s_k_buf[tid] = ki_ptr[tid];
            }
            __syncthreads();

            float dot = 0.0f;
            if (is_slow) {
                const float* srow = s_h_f32 + static_cast<size_t>(r) * static_cast<size_t>(kGdpDk) +
                                    static_cast<size_t>(c0);
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    dot = fmaf(srow[d], s_k_buf[c0 + d], dot);
                }
            } else {
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    dot = fmaf(static_cast<float>(s_state[r * kGdpDk + c0 + d]), s_k_buf[c0 + d], dot);
                }
            }
            dot = w154a_hw_sum(dot) * scale_r;
            if (ln == 0) {
                const float vir = v_f32[((static_cast<size_t>(r0 + ti) * static_cast<size_t>(n_heads) +
                                          static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank) +
                                         static_cast<size_t>(ui)) * static_cast<size_t>(kGdpDv) +
                                        static_cast<size_t>(r)];
                s_delta[dr * N + i] = s_beta[i] * (vir - s_gamma[i] * dot);
            }
            __syncthreads();
        }

        if (tid < kWyDvTile) {
            float* drow = s_delta + tid * N;
            for (int i = 1; i < N; ++i) {
                float sum = drow[i];
                const int tri_base = (i * (i - 1)) >> 1;
                for (int j = 0; j < i; ++j) {
                    sum = fmaf(-s_L_tri[tri_base + j], drow[j], sum);
                }
                drow[i] = sum;
            }
            const int r_out = r_base + tid;
            if (d_row_draft_idx != nullptr && delta_dv != nullptr) {
                for (int t = 0; t < C_b; ++t) {
                    const int d_idx = d_row_draft_idx[r0 + t];
                    if (d_idx >= 0 && d_idx < max_draft_rows) {
                        for (int u = 0; u < kGdpRank; ++u) {
                            const size_t dv_off =
                                ((static_cast<size_t>(d_idx) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                 static_cast<size_t>(kGdpRank) + static_cast<size_t>(u)) * static_cast<size_t>(kGdpDv) +
                                static_cast<size_t>(r_out);
                            delta_dv[dv_off] = drow[t * kGdpRank + u];
                        }
                    }
                }
            }
            if (want_m0) {
                for (int u = 0; u < kGdpRank; ++u) {
                    const size_t dv_off =
                        ((static_cast<size_t>(b) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                         static_cast<size_t>(kGdpRank) + static_cast<size_t>(u)) * static_cast<size_t>(kGdpDv) +
                        static_cast<size_t>(r_out);
                    v4_m0_dv[dv_off] = drow[u];
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < C_b; ++t) {
            const size_t m = static_cast<size_t>(r0 + t);
            const float* qt_ptr = q_f32 + (m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                          static_cast<size_t>(kGdpDk);
            if (tid < kGdpDk) {
                s_q_buf[tid] = qt_ptr[tid];
            }
            __syncthreads();

            float p_q = 0.0f;
            if (is_slow) {
                const float* srow = s_h_f32 + static_cast<size_t>(r) * static_cast<size_t>(kGdpDk) +
                                    static_cast<size_t>(c0);
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    p_q = fmaf(srow[d], s_q_buf[c0 + d], p_q);
                }
            } else {
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    p_q = fmaf(static_cast<float>(s_state[r * kGdpDk + c0 + d]), s_q_buf[c0 + d], p_q);
                }
            }
            p_q = w154a_hw_sum(p_q) * scale_r;
            if (ln == 0) {
                s_k_buf[kMaxWySteps + dr] = p_q;
            }

            const int n_t = (t + 1) * kGdpRank;
            for (int j = warp; j < n_t; j += 8) {
                const int tj = j / kGdpRank;
                const int uj = j - tj * kGdpRank;
                const float* kj_ptr = k_f32 + ((static_cast<size_t>(r0 + tj) * static_cast<size_t>(n_heads) +
                                                static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank) +
                                               static_cast<size_t>(uj)) * static_cast<size_t>(kGdpDk);
                float dkq = 0.0f;
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const int c = (lane << 2) + d;
                    dkq = fmaf(kj_ptr[c], s_q_buf[c], dkq);
                }
                dkq = w154a_warp_sum(dkq);
                if (lane == 0) {
                    s_k_buf[j] = dkq;
                }
            }
            __syncthreads();

            if (tid < kWyDvTile) {
                const float gt = s_g_cum[t];
                float o = expf(gt) * s_k_buf[kMaxWySteps + tid];
                const float* drow = s_delta + tid * N;
                for (int j = 0; j < n_t; ++j) {
                    const float coc = expf(fminf(gt - s_g_cum[j / kGdpRank], 0.0f));
                    o = fmaf(coc * drow[j], s_k_buf[j], o);
                }
                out_f32[(m * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                        static_cast<size_t>(kGdpDv) + static_cast<size_t>(r_base + tid)] = o;
            }
            __syncthreads();
        }

        if (t_commit >= 0) {
            const float g_c = s_g_cum[t_commit];
            const float gec = expf(g_c);
            const int n_c = (t_commit + 1) * kGdpRank;
            for (int idx = tid; idx < kWyDvTile * N; idx += 256) {
                const int j = idx % N;
                if (j < n_c) {
                    s_delta[idx] *= expf(fminf(g_c - s_g_cum[j / kGdpRank], 0.0f));
                }
            }
            __syncthreads();

            float* const s_row = s_h_f32 + static_cast<size_t>(r) * static_cast<size_t>(kGdpDk) + static_cast<size_t>(c0);
            float4 a0 = *reinterpret_cast<const float4*>(s_row);
            float4 a1 = *reinterpret_cast<const float4*>(s_row + 4);
            a0.x *= gec; a0.y *= gec; a0.z *= gec; a0.w *= gec;
            a1.x *= gec; a1.y *= gec; a1.z *= gec; a1.w *= gec;

            for (int j = 0; j < n_c; ++j) {
                const int tj = j / kGdpRank;
                const int uj = j - tj * kGdpRank;
                const float* kj_ptr = k_f32 + ((static_cast<size_t>(r0 + tj) * static_cast<size_t>(n_heads) +
                                                static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank) +
                                               static_cast<size_t>(uj)) * static_cast<size_t>(kGdpDk) +
                                      static_cast<size_t>(c0);
                const float dw = s_delta[dr * N + j];
                const float4 k0 = *reinterpret_cast<const float4*>(kj_ptr);
                const float4 k1 = *reinterpret_cast<const float4*>(kj_ptr + 4);
                a0.x = fmaf(dw, k0.x, a0.x); a0.y = fmaf(dw, k0.y, a0.y);
                a0.z = fmaf(dw, k0.z, a0.z); a0.w = fmaf(dw, k0.w, a0.w);
                a1.x = fmaf(dw, k1.x, a1.x); a1.y = fmaf(dw, k1.y, a1.y);
                a1.z = fmaf(dw, k1.z, a1.z); a1.w = fmaf(dw, k1.w, a1.w);
            }
            *reinterpret_cast<float4*>(s_row)     = a0;
            *reinterpret_cast<float4*>(s_row + 4) = a1;
        }
        __syncthreads();
    }
}

#endif // defined(__HIPCC__) || defined(HF_W154A_DEVICE_CODE)

// ============================================================================
// HIP launchers (defined in nemochonk_kernels.cu)
// ============================================================================
#if defined(__HIPCC__) || defined(NEFON_USE_HIP)

} // namespace w154a
struct GpuSampleRowOut;
namespace w128b { struct B4RowSampleParam; }
namespace w154a {

Status launch_gdp_f2_conv_silu_l2_pack_ragged_slots(
    const float* d_qkv_in,
    const float* d_conv_w,
    float* d_conv_state,
    const float* d_g_log_in,
    const float* d_beta_in,
    const int32_t* d_slot_ids,
    size_t conv_slot_stride,
    float* d_q_f2,
    float* d_k_f2,
    float* d_v_f2,
    float* d_g_f2,
    float* d_beta_f2,
    const int32_t* d_row_draft_idx,
    int max_draft_rows,
    float* d_delta_qkv_raw,
    float* d_delta_kn,
    float* d_delta_g_exp,
    const int32_t* d_row_off,
    int B,
    int M,
    int n_heads,
    int DK,
    int DV,
    int R,
    bool ro_ghost,
    float* d_pre_conv_dst,
    size_t pre_conv_slot_stride,
    float* d_v4_m0_qkv_raw,
    float* d_v4_m0_kn,
    float* d_v4_m0_g_exp,
    int v4_m0_max_drafts,
    cudaStream_t stream) noexcept;

Status launch_gdp_wy_bs_int16_ragged_slot(
    const float* d_q_f2,
    const float* d_k_f2,
    const float* d_v_f2,
    const float* d_g_log_f2,
    const float* d_beta_f2,
    float* d_ssm_state_slots,
    const int32_t* d_slot_ids,
    size_t ssm_slot_stride,
    const int32_t* d_row_draft_idx,
    int max_draft_rows,
    float* d_delta_dv,
    float* d_out_f32,
    const int32_t* d_row_off,
    int B,
    int M,
    int n_heads,
    int DK,
    int DV,
    int R,
    bool ro_ghost,
    float* d_pre_ssm_dst,
    size_t pre_ssm_slot_stride,
    float* d_v4_m0_dv,
    int v4_m0_max_drafts,
    const uint8_t* d_slow_head_mask,
    cudaStream_t stream) noexcept;

Status launch_gdp_f3_wideres_fp24_any_m(
    uint16_t* d_streams_hi,
    uint8_t* d_streams_lo,
    const float* d_update,
    const float* d_extra_update,
    const float* d_write_logit,
    const float* d_retention_logit,
    float max_forget,
    const float* d_read_logit1,
    const float* d_norm_w1,
    float* d_out1,
    const float* d_read_logit2,
    const float* d_norm_w2,
    float* d_out2,
    float* d_sum_sq_out,
    float* d_inv_rms_out,
    int M,
    int H,
    int num_res,
    float eps,
    int read_lim,
    const int32_t* d_early_stop,
    cudaStream_t stream) noexcept;

const BlockVerifyRowExport* get_b4_bv2403_export_dev_ptr() noexcept;

void launch_nemochonk_gpu_sample_verify_bv2403(
    const float* d_logits,
    int M, int V,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    uint64_t rng_seed,
    const int32_t* d_draft_ids,
    int n_drafts,
    ::hf::nemochonk::GpuSampleRowOut* d_out,
    int bv_export_row_off,
    cudaStream_t stream,
    bool mask_reserved_992_995,
    const uint64_t* d_row_seeds);

void launch_nemochonk_gpu_sample_verify_pkt_bv2403(
    const float* d_logits,
    int M, int V,
    const ::hf::nemochonk::w128b::B4RowSampleParam* d_row_params,
    const int32_t* d_draft_ids,
    int n_drafts,
    ::hf::nemochonk::GpuSampleRowOut* d_out,
    cudaStream_t stream,
    bool mask_reserved_992_995);

#endif // defined(__HIPCC__) || defined(NEFON_USE_HIP)

} // namespace w154a
} // namespace nemochonk
} // namespace hf
