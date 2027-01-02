#pragma once

// ============================================================================
// WAVE-151-B: 100% Live-Silicon Unlock for:
//   1. F2 (`v4_ro_ghost` + `save_v4_pre_state` + `v4_m0_delta`):
//      - Distinguishes true read-only ghost (`use_v4_ro_ghost=true`, zero
//        mutation to persistent conv_state/ssm_state or delta buffers, exact
//        frozen-state Householder-R readout) from V4 m=1 normal pass with
//        `active_batch_v4_ro_ghost_` armed (saves pre_conv/pre_ssm + m0_delta
//        BEFORE mutating persistent state).
//   2. F3 (`WideRes FP24` full non-decensor layouts):
//      - Supports single-read (`out2==nullptr`), dual-read (`out2!=nullptr`),
//        split `read_lim` (`0 < read_lim < M`: write all M, read/norm
//        [0, read_lim)), and `extra_update != nullptr`.
//      - Stays strictly fail-closed on genuinely incompatible cases
//        (`has_decensor`, `wr_tiled`, `!wide_res_fp24`, bad shapes/ptrs).
//   3. N113-H213 F1-EXL3 `C4_K64_SWZ` (gfx1100 Wave32):
//      - Exact MegaSlot `mul1` (`0x83DCD12Du`) fused unpack for bpw in {3, 4}.
//      - Bank-conflict-free `stride=36` swizzled LDS (`<= 2,048 B`, `0 BC`).
//      - Col-tiled QKV + Z-Gate + Decay + Beta reference & parity helpers
//        across B in {1, 4, 8, 12} x bpw in {3, 4}.
//
// Pure C++20 header-only (zero <regex>, zero CUDA/HIP deps on CPU builds,
// strict -Wall -Wextra -Werror -Wpedantic). Namespace: hf::nemochonk::w151b.
// ============================================================================

#include "nemochonk_w146_a_f1_qkv_gate_and_mall_nt.hpp"
#include "nemochonk_w150_a_f2_delta_f3_wideres_and_hmm_live.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(NEFON_USE_HIP)
#include <cuda_runtime.h>
#endif

namespace hf {
namespace nemochonk {
namespace w151b {

using w146a::F2BatchPlan;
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

// ============================================================================
// Part A: F2 Strict Planner & CPU Reference (ro_ghost + save_v4_pre_state)
// ============================================================================
struct F2W151bStrictInput {
    w146a::F2StrictInput base{};
    bool                 delta_ptrs_ready       = false;
    int                  delta_max_drafts       = 0;
    bool                 save_v4_pre_state      = false;
    bool                 pre_state_ptrs_ready   = false;
    bool                 save_v4_m0_delta       = false;
    bool                 v4_m0_delta_ready      = false;
    int                  v4_m0_delta_max_drafts = 0;
    bool                 allow_ro_ghost         = false;
    bool                 ro_ghost_ptrs_ready    = false;
    bool                 is_v4_m2_ro_ghost      = false;
};

inline F2BatchPlan plan_f2_w151b_strict(const F2W151bStrictInput& din) noexcept {
    F2BatchPlan p{};
    const auto& in = din.base;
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
    if (in.v4_ro_ghost) {
        if (!din.allow_ro_ghost || !din.ro_ghost_ptrs_ready) {
            p.status = Status::InvalidParam;
            p.reject_reason = F2RejectReason::V4RoGhost;
            return p;
        }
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
    if (in.slow_head_mask_active) {
        p.status = Status::InvalidParam;
        p.reject_reason = F2RejectReason::SlowHeadMaskActive;
        return p;
    }
    if (in.CK != 4 || in.V_H != kGdpHeads) {
        p.status = Status::InvalidShape;
        p.reject_reason = F2RejectReason::BadGeometry;
        return p;
    }

    // Allow use_v4_m2_lane strictly when running true read-only ghost mode.
    const bool m2_for_base = (in.v4_ro_ghost && din.is_v4_m2_ro_ghost) ? false : in.use_v4_m2_lane;
    p = w146a::plan_f2_uniform_batch(
        in.flag_on, in.B, in.M, in.row_off, in.slot_dk,
        in.save_spec_hist, m2_for_base,
        in.QK_H, in.V_H, in.DK, in.DV, in.R);
    if (!p.eligible) return p;

    if (p.B > in.max_b || p.C > in.max_c) {
        p.eligible = false;
        p.status = Status::InvalidShape;
        p.reject_reason = F2RejectReason::BadGeometry;
        return p;
    }
    if (in.slot_ids != nullptr) {
        for (int b = 0; b < p.B; ++b) {
            if (in.slot_ids[b] < 0) {
                p.eligible = false;
                p.status = Status::InvalidParam;
                p.reject_reason = F2RejectReason::SlotIdInvalidOrDup;
                return p;
            }
            for (int b2 = b + 1; b2 < p.B; ++b2) {
                if (in.slot_ids[b] == in.slot_ids[b2]) {
                    p.eligible = false;
                    p.status = Status::AliasConflict;
                    p.reject_reason = F2RejectReason::SlotIdInvalidOrDup;
                    return p;
                }
            }
        }
    }

    if (!in.v4_ro_ghost) {
        if (in.batch_delta_active) {
            const int need_drafts = p.B * (p.C - 1);
            if (!din.delta_ptrs_ready || din.delta_max_drafts < need_drafts) {
                p.eligible = false;
                p.status = Status::InvalidParam;
                p.reject_reason = F2RejectReason::BatchDeltaActive;
                return p;
            }
        }
        if (din.save_v4_pre_state && !din.pre_state_ptrs_ready) {
            p.eligible = false;
            p.status = Status::NullPointer;
            p.reject_reason = F2RejectReason::MissingPtrs;
            return p;
        }
        if (din.save_v4_m0_delta &&
            (!din.v4_m0_delta_ready || din.v4_m0_delta_max_drafts < p.B)) {
            p.eligible = false;
            p.status = Status::InvalidParam;
            p.reject_reason = F2RejectReason::BatchDeltaActive;
            return p;
        }
    }
    return p;
}

// CPU reference: per-slot causal conv1d(CK=4) + SiLU + L2-norm(Q*inv_sqrt_dk, K)
// + pack + speculative delta snapshot + optional V4 pre-state snapshot + m0_delta
// + full read-only ghost support (`ro_ghost == true`: 0 byte mutations to
// conv_state, pre_conv_dst, delta_*, or v4_m0_*, and frozen h0/h1/h2 per row).
inline Status f2_conv1d_silu_l2_pack_delta_ghost_slots_ref(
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
    const int32_t* d_row_draft_idx,
    int max_draft_rows,
    float* delta_qkv_raw,
    float* delta_kn,
    float* delta_g_exp,
    int B,
    int C,
    bool ro_ghost = false,
    float* pre_conv_dst = nullptr,
    size_t pre_conv_slot_stride = 0,
    float* v4_m0_qkv_raw = nullptr,
    float* v4_m0_kn = nullptr,
    float* v4_m0_g_exp = nullptr,
    int v4_m0_max_drafts = 0,
    int n_heads = kGdpHeads,
    int DK = kGdpDk,
    int DV = kGdpDv,
    int R = kGdpRank) noexcept
{
    if (!conv_w || !conv_state || !g_log_in || !beta_in || !slot_ids ||
        !q_f2 || !k_f2 || !v_f2 || !g_f2 || !beta_f2) {
        return Status::NullPointer;
    }
    if (!ro_ghost && d_row_draft_idx != nullptr &&
        (!delta_kn || !delta_g_exp || max_draft_rows < 0)) {
        return Status::NullPointer;
    }
    if (B <= 0 || C <= 0 || C > kMaxChunkC || n_heads <= 0 ||
        DK != kGdpDk || DV != kGdpDv || R != kGdpRank) {
        return Status::InvalidShape;
    }

    const size_t q_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(DK);
    const size_t k_dim = q_dim * static_cast<size_t>(R);
    const size_t v_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(R) * static_cast<size_t>(DV);
    const size_t qkv_stride = q_dim + k_dim + v_dim;
    const size_t g_dim = static_cast<size_t>(n_heads);
    const size_t beta_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(R);

    for (int b = 0; b < B; ++b) {
        const int slot = slot_ids[b];
        if (slot < 0) continue;
        float* c_slot = conv_state + static_cast<size_t>(slot) * conv_slot_stride;
        float* pre_slot = (!ro_ghost && pre_conv_dst != nullptr)
            ? (pre_conv_dst + static_cast<size_t>(slot) * pre_conv_slot_stride)
            : nullptr;
        const bool want_m0 = (!ro_ghost) && (C > 1) && (v4_m0_kn != nullptr) &&
                             (v4_m0_g_exp != nullptr) && (b < v4_m0_max_drafts);

        for (int h = 0; h < n_heads; ++h) {
            // Q channels
            {
                const size_t q_ch_base = static_cast<size_t>(h) * static_cast<size_t>(DK);
                float h0[kGdpDk], h1[kGdpDk], h2[kGdpDk];
                float c0[kGdpDk], c1[kGdpDk], c2[kGdpDk];
                bool any_commit = false;
                for (int d = 0; d < DK; ++d) {
                    const size_t off3 = (q_ch_base + static_cast<size_t>(d)) * 3u;
                    const float* st = c_slot + off3;
                    h0[d] = st[0]; h1[d] = st[1]; h2[d] = st[2];
                    c0[d] = st[0]; c1[d] = st[1]; c2[d] = st[2];
                    if (pre_slot != nullptr) {
                        pre_slot[off3 + 0] = st[0];
                        pre_slot[off3 + 1] = st[1];
                        pre_slot[off3 + 2] = st[2];
                    }
                }
                for (int t = 0; t < C; ++t) {
                    const int m = b * C + t;
                    const int draft_idx = (!ro_ghost && d_row_draft_idx) ? d_row_draft_idx[m] : -1;
                    const bool emit_draft = (!ro_ghost) && (d_row_draft_idx != nullptr) &&
                                            (draft_idx >= 0) && (draft_idx < max_draft_rows);
                    const bool emit_m0 = want_m0 && (t == 0);
                    float* q_dst = q_f2 + static_cast<size_t>(m) * q_dim + q_ch_base;
                    const float* q_src = qkv_in
                        ? (qkv_in + static_cast<size_t>(m) * qkv_stride + q_ch_base)
                        : q_dst;
                    float y[kGdpDk];
                    float sq = 0.0f;
                    for (int d = 0; d < DK; ++d) {
                        const size_t ch = q_ch_base + static_cast<size_t>(d);
                        const float* w = conv_w + ch * 4u;
                        const float x = q_src[d];
                        if (emit_draft && delta_qkv_raw != nullptr) {
                            delta_qkv_raw[static_cast<size_t>(draft_idx) * qkv_stride + ch] = x;
                        }
                        if (emit_m0 && v4_m0_qkv_raw != nullptr) {
                            v4_m0_qkv_raw[static_cast<size_t>(b) * qkv_stride + ch] = x;
                        }
                        const float val = w146a::silu_safe_ref(
                            std::fma(w[0], h0[d], std::fma(w[1], h1[d], std::fma(w[2], h2[d], w[3] * x))));
                        if (!ro_ghost) {
                            h0[d] = h1[d]; h1[d] = h2[d]; h2[d] = x;
                            if (draft_idx < 0) {
                                c0[d] = h0[d]; c1[d] = h1[d]; c2[d] = h2[d];
                                any_commit = true;
                            }
                        }
                        y[d] = val;
                        sq = std::fma(val, val, sq);
                    }
                    const float inv = (1.0f / std::sqrt(sq + 1e-6f)) * kInvSqrtDk128;
                    for (int d = 0; d < DK; ++d) q_dst[d] = y[d] * inv;
                }
                if (!ro_ghost && any_commit) {
                    for (int d = 0; d < DK; ++d) {
                        float* st = c_slot + (q_ch_base + static_cast<size_t>(d)) * 3u;
                        st[0] = c0[d]; st[1] = c1[d]; st[2] = c2[d];
                    }
                }
            }
            // K channels
            for (int u = 0; u < R; ++u) {
                const size_t local_base = (static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u)) *
                                          static_cast<size_t>(DK);
                const size_t ch_base = q_dim + local_base;
                float h0[kGdpDk], h1[kGdpDk], h2[kGdpDk];
                float c0[kGdpDk], c1[kGdpDk], c2[kGdpDk];
                bool any_commit = false;
                for (int d = 0; d < DK; ++d) {
                    const size_t off3 = (ch_base + static_cast<size_t>(d)) * 3u;
                    const float* st = c_slot + off3;
                    h0[d] = st[0]; h1[d] = st[1]; h2[d] = st[2];
                    c0[d] = st[0]; c1[d] = st[1]; c2[d] = st[2];
                    if (pre_slot != nullptr) {
                        pre_slot[off3 + 0] = st[0];
                        pre_slot[off3 + 1] = st[1];
                        pre_slot[off3 + 2] = st[2];
                    }
                }
                for (int t = 0; t < C; ++t) {
                    const int m = b * C + t;
                    const int draft_idx = (!ro_ghost && d_row_draft_idx) ? d_row_draft_idx[m] : -1;
                    const bool emit_draft = (!ro_ghost) && (d_row_draft_idx != nullptr) &&
                                            (draft_idx >= 0) && (draft_idx < max_draft_rows);
                    const bool emit_m0 = want_m0 && (t == 0);
                    float* k_dst = k_f2 + static_cast<size_t>(m) * k_dim + local_base;
                    const float* k_src = qkv_in
                        ? (qkv_in + static_cast<size_t>(m) * qkv_stride + ch_base)
                        : k_dst;
                    float y[kGdpDk];
                    float sq = 0.0f;
                    for (int d = 0; d < DK; ++d) {
                        const size_t ch = ch_base + static_cast<size_t>(d);
                        const float* w = conv_w + ch * 4u;
                        const float x = k_src[d];
                        if (emit_draft && delta_qkv_raw != nullptr) {
                            delta_qkv_raw[static_cast<size_t>(draft_idx) * qkv_stride + ch] = x;
                        }
                        if (emit_m0 && v4_m0_qkv_raw != nullptr) {
                            v4_m0_qkv_raw[static_cast<size_t>(b) * qkv_stride + ch] = x;
                        }
                        const float val = w146a::silu_safe_ref(
                            std::fma(w[0], h0[d], std::fma(w[1], h1[d], std::fma(w[2], h2[d], w[3] * x))));
                        if (!ro_ghost) {
                            h0[d] = h1[d]; h1[d] = h2[d]; h2[d] = x;
                            if (draft_idx < 0) {
                                c0[d] = h0[d]; c1[d] = h1[d]; c2[d] = h2[d];
                                any_commit = true;
                            }
                        }
                        y[d] = val;
                        sq = std::fma(val, val, sq);
                    }
                    const float inv = 1.0f / std::sqrt(sq + 1e-6f);
                    for (int d = 0; d < DK; ++d) {
                        const float yn = y[d] * inv;
                        k_dst[d] = yn;
                        if (emit_draft && delta_kn != nullptr) {
                            const size_t kn_off =
                                ((static_cast<size_t>(draft_idx) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                 static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK) +
                                static_cast<size_t>(d);
                            delta_kn[kn_off] = yn;
                        }
                        if (emit_m0 && v4_m0_kn != nullptr) {
                            const size_t kn_off =
                                ((static_cast<size_t>(b) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                 static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK) +
                                static_cast<size_t>(d);
                            v4_m0_kn[kn_off] = yn;
                        }
                    }
                }
                if (!ro_ghost && any_commit) {
                    for (int d = 0; d < DK; ++d) {
                        float* st = c_slot + (ch_base + static_cast<size_t>(d)) * 3u;
                        st[0] = c0[d]; st[1] = c1[d]; st[2] = c2[d];
                    }
                }
            }
            // V channels
            for (int u = 0; u < R; ++u) {
                const size_t local_base = (static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u)) *
                                          static_cast<size_t>(DV);
                const size_t ch_base = q_dim + k_dim + local_base;
                float h0[kGdpDv], h1[kGdpDv], h2[kGdpDv];
                float c0[kGdpDv], c1[kGdpDv], c2[kGdpDv];
                bool any_commit = false;
                for (int d = 0; d < DV; ++d) {
                    const size_t off3 = (ch_base + static_cast<size_t>(d)) * 3u;
                    const float* st = c_slot + off3;
                    h0[d] = st[0]; h1[d] = st[1]; h2[d] = st[2];
                    c0[d] = st[0]; c1[d] = st[1]; c2[d] = st[2];
                    if (pre_slot != nullptr) {
                        pre_slot[off3 + 0] = st[0];
                        pre_slot[off3 + 1] = st[1];
                        pre_slot[off3 + 2] = st[2];
                    }
                }
                for (int t = 0; t < C; ++t) {
                    const int m = b * C + t;
                    const int draft_idx = (!ro_ghost && d_row_draft_idx) ? d_row_draft_idx[m] : -1;
                    const bool emit_draft = (!ro_ghost) && (d_row_draft_idx != nullptr) &&
                                            (draft_idx >= 0) && (draft_idx < max_draft_rows);
                    const bool emit_m0 = want_m0 && (t == 0);
                    float* v_dst = v_f2 + static_cast<size_t>(m) * v_dim + local_base;
                    const float* v_src = qkv_in
                        ? (qkv_in + static_cast<size_t>(m) * qkv_stride + ch_base)
                        : v_dst;
                    for (int d = 0; d < DV; ++d) {
                        const size_t ch = ch_base + static_cast<size_t>(d);
                        const float* w = conv_w + ch * 4u;
                        const float x = v_src[d];
                        if (emit_draft && delta_qkv_raw != nullptr) {
                            delta_qkv_raw[static_cast<size_t>(draft_idx) * qkv_stride + ch] = x;
                        }
                        if (emit_m0 && v4_m0_qkv_raw != nullptr) {
                            v4_m0_qkv_raw[static_cast<size_t>(b) * qkv_stride + ch] = x;
                        }
                        const float val = w146a::silu_safe_ref(
                            std::fma(w[0], h0[d], std::fma(w[1], h1[d], std::fma(w[2], h2[d], w[3] * x))));
                        if (!ro_ghost) {
                            h0[d] = h1[d]; h1[d] = h2[d]; h2[d] = x;
                            if (draft_idx < 0) {
                                c0[d] = h0[d]; c1[d] = h1[d]; c2[d] = h2[d];
                                any_commit = true;
                            }
                        }
                        v_dst[d] = val;
                    }
                }
                if (!ro_ghost && any_commit) {
                    for (int d = 0; d < DV; ++d) {
                        float* st = c_slot + (ch_base + static_cast<size_t>(d)) * 3u;
                        st[0] = c0[d]; st[1] = c1[d]; st[2] = c2[d];
                    }
                }
            }
            // g_log + beta (+ g_exp snapshot for draft rows and m0)
            for (int t = 0; t < C; ++t) {
                const size_t m = static_cast<size_t>(b * C + t);
                const float gv = g_log_in[m * g_dim + static_cast<size_t>(h)];
                g_f2[m * g_dim + static_cast<size_t>(h)] = gv;
                if (!ro_ghost) {
                    const float gc = std::isfinite(gv) ? std::min(gv, 0.0f) : 0.0f;
                    const float ge = std::exp(gc);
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
    return Status::Ok;
}

// Exact CPU reference matching w150a_gdp_wy_bs_int16_delta_slot_kernel with
// `ro_ghost` + `pre_ssm_dst` + `v4_m0_dv` support.
inline Status f2_wy_bs_int16_delta_ghost_slot_ref(
    const float* q_f32,
    const float* k_f32,
    const float* v_f32,
    const float* g_log_f32,
    const float* beta_f32,
    float* ssm_state_slots,
    const int32_t* slot_ids,
    size_t ssm_slot_stride,
    const int32_t* d_row_draft_idx,
    int max_draft_rows,
    float* delta_dv,
    float* out_f32,
    int B,
    int C,
    bool ro_ghost = false,
    float* pre_ssm_dst = nullptr,
    size_t pre_ssm_slot_stride = 0,
    float* v4_m0_dv = nullptr,
    int v4_m0_max_drafts = 0,
    int n_heads = kGdpHeads,
    int DK = kGdpDk,
    int DV = kGdpDv,
    int R = kGdpRank) noexcept
{
    if (!q_f32 || !k_f32 || !v_f32 || !g_log_f32 || !beta_f32 ||
        !ssm_state_slots || !slot_ids || !out_f32) {
        return Status::NullPointer;
    }
    if (!ro_ghost && d_row_draft_idx != nullptr && (!delta_dv || max_draft_rows < 0)) {
        return Status::NullPointer;
    }
    if (B <= 0 || C <= 0 || C > kMaxChunkC || n_heads <= 0 ||
        DK != kGdpDk || DV != kGdpDv || R != kGdpRank) {
        return Status::InvalidShape;
    }

    const int N = C * R;
    for (int b = 0; b < B; ++b) {
        const int slot = slot_ids[b];
        if (slot < 0) continue;
        const bool want_m0 = (!ro_ghost) && (C > 1) && (v4_m0_dv != nullptr) && (b < v4_m0_max_drafts);
        int t_commit = -1;
        if (!ro_ghost) {
            for (int t = 0; t < C; ++t) {
                const int d_idx = d_row_draft_idx ? d_row_draft_idx[b * C + t] : -1;
                if (d_idx < 0) t_commit = t;
            }
        }

        for (int h = 0; h < n_heads; ++h) {
            float* s_h = ssm_state_slots +
                static_cast<size_t>(slot) * ssm_slot_stride +
                static_cast<size_t>(h) * static_cast<size_t>(DV * DK);
            float* pre_h = (!ro_ghost && pre_ssm_dst != nullptr)
                ? (pre_ssm_dst +
                   static_cast<size_t>(slot) * pre_ssm_slot_stride +
                   static_cast<size_t>(h) * static_cast<size_t>(DV * DK))
                : nullptr;
            if (pre_h != nullptr) {
                std::memcpy(pre_h, s_h, static_cast<size_t>(DV * DK) * sizeof(float));
            }

            if (ro_ghost) {
                // Exact frozen-state Householder-R backward-adjoint readout per token t
                // (zero writes to ssm_state_slots, pre_ssm_dst, delta_dv, or v4_m0_dv).
                for (int t = 0; t < C; ++t) {
                    const size_t q_off = (static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                          static_cast<size_t>(h)) * static_cast<size_t>(DK);
                    float gv = g_log_f32[static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                         static_cast<size_t>(h)];
                    if (!std::isfinite(gv)) gv = 0.0f;
                    const float ge = std::exp(std::min(gv, 0.0f));
                    float qc[kGdpDk];
                    for (int c = 0; c < DK; ++c) qc[c] = q_f32[q_off + static_cast<size_t>(c)];
                    float cu[kGdpRank]{};
                    for (int u = R - 1; u >= 0; --u) {
                        const size_t k_off = ((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                               static_cast<size_t>(h)) * static_cast<size_t>(R) +
                                              static_cast<size_t>(u)) * static_cast<size_t>(DK);
                        const float bt = beta_f32[(static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                                   static_cast<size_t>(h)) * static_cast<size_t>(R) +
                                                  static_cast<size_t>(u)];
                        float dot = 0.0f;
                        for (int c = 0; c < DK; ++c) dot = std::fma(k_f32[k_off + static_cast<size_t>(c)], qc[c], dot);
                        cu[u] = (std::isfinite(bt) ? bt : 0.0f) * dot;
                        for (int c = 0; c < DK; ++c) qc[c] = std::fma(-cu[u], k_f32[k_off + static_cast<size_t>(c)], qc[c]);
                    }
                    for (int r = 0; r < DV; ++r) {
                        const float* f_row = s_h + static_cast<size_t>(r) * static_cast<size_t>(DK);
                        float row_max = 0.0f;
                        for (int c = 0; c < DK; ++c) {
                            if (std::isfinite(f_row[c])) row_max = std::max(row_max, std::fabs(f_row[c]));
                        }
                        int8_t exp2_val = 0;
                        float inv_scale = 0.0f;
                        if (std::isfinite(row_max) && row_max > 0.0f) {
                            int e_frexp = 0;
                            (void)std::frexp(row_max, &e_frexp);
                            int e = std::clamp(e_frexp - 1, kBsInt16MinExp, kBsInt16MaxExp);
                            exp2_val = static_cast<int8_t>(e);
                            inv_scale = std::ldexp(1.0f, kBsInt16Bias - e);
                        }
                        const float scale_r = std::ldexp(1.0f, static_cast<int>(exp2_val) - kBsInt16Bias);
                        float p_q = 0.0f;
                        for (int c = 0; c < DK; ++c) {
                            const float v = std::isfinite(f_row[c]) ? f_row[c] : 0.0f;
                            const float qf = std::rint(v * inv_scale);
                            const float qc_i = std::clamp(qf, -static_cast<float>(kBsInt16MaxMag),
                                                          static_cast<float>(kBsInt16MaxMag));
                            p_q = std::fma(qc_i, qc[c], p_q);
                        }
                        float o = ge * (p_q * scale_r);
                        for (int u = 0; u < R; ++u) {
                            const size_t v_off = ((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                                   static_cast<size_t>(h)) * static_cast<size_t>(R) +
                                                  static_cast<size_t>(u)) * static_cast<size_t>(DV) +
                                                 static_cast<size_t>(r);
                            o = std::fma(cu[u], v_f32[v_off], o);
                        }
                        const size_t o_off = (static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                              static_cast<size_t>(h)) * static_cast<size_t>(DV) +
                                             static_cast<size_t>(r);
                        out_f32[o_off] = o;
                    }
                }
                continue;
            }

            // Normal (ro_ghost == false) path with BS_INT16_POW2 state quantization,
            // optional delta_dv & v4_m0_dv emit, and exact commit-row-only FP32 flush.
            float g_cum[kMaxChunkC]{};
            float gamma[kMaxWySteps]{};
            float beta_v[kMaxWySteps]{};
            {
                float acc = 0.0f;
                for (int t = 0; t < C; ++t) {
                    float gt = g_log_f32[static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                         static_cast<size_t>(h)];
                    if (!std::isfinite(gt)) gt = 0.0f;
                    acc += std::min(gt, 0.0f);
                    g_cum[t] = acc;
                }
                for (int i = 0; i < N; ++i) {
                    const int t = i / R;
                    const int u = i - t * R;
                    gamma[i] = std::exp(g_cum[t]);
                    const float bt = beta_f32[((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                                static_cast<size_t>(h)) * static_cast<size_t>(R)) +
                                              static_cast<size_t>(u)];
                    beta_v[i] = std::isfinite(bt) ? bt : 0.0f;
                }
            }
            auto k_ptr = [&](int t, int u) {
                return k_f32 + ((((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                                  static_cast<size_t>(h)) * static_cast<size_t>(R)) +
                                static_cast<size_t>(u)) * static_cast<size_t>(DK);
            };
            auto v_val = [&](int t, int u, int r) {
                return v_f32[((((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                                 static_cast<size_t>(h)) * static_cast<size_t>(R)) +
                               static_cast<size_t>(u)) * static_cast<size_t>(DV) + static_cast<size_t>(r)];
            };
            auto q_ptr = [&](int t) {
                return q_f32 + ((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                                static_cast<size_t>(h)) * static_cast<size_t>(DK);
            };

            float L_tri[kWyTriElems]{};
            for (int i = 1; i < N; ++i) {
                const int ti = i / R, ui = i - ti * R;
                const float* ki = k_ptr(ti, ui);
                const float gi = g_cum[ti], bi = beta_v[i];
                const int tri_base = (i * (i - 1)) / 2;
                for (int j = 0; j < i; ++j) {
                    const int tj = j / R, uj = j - tj * R;
                    const float* kj = k_ptr(tj, uj);
                    float dot = 0.0f;
                    for (int c = 0; c < DK; ++c) dot = std::fma(ki[c], kj[c], dot);
                    L_tri[tri_base + j] = bi * std::exp(std::min(gi - g_cum[tj], 0.0f)) * dot;
                }
            }

            for (int r = 0; r < DV; ++r) {
                const float* f_row = s_h + static_cast<size_t>(r) * static_cast<size_t>(DK);
                float row_max = 0.0f;
                for (int c = 0; c < DK; ++c) {
                    if (std::isfinite(f_row[c])) row_max = std::max(row_max, std::fabs(f_row[c]));
                }
                int8_t exp2_val = 0;
                float inv_scale = 0.0f;
                if (std::isfinite(row_max) && row_max > 0.0f) {
                    int e_frexp = 0;
                    (void)std::frexp(row_max, &e_frexp);
                    int e = std::clamp(e_frexp - 1, kBsInt16MinExp, kBsInt16MaxExp);
                    exp2_val = static_cast<int8_t>(e);
                    inv_scale = std::ldexp(1.0f, kBsInt16Bias - e);
                }
                int16_t sq_row[kGdpDk]{};
                for (int c = 0; c < DK; ++c) {
                    const float v = std::isfinite(f_row[c]) ? f_row[c] : 0.0f;
                    const float qf = std::rint(v * inv_scale);
                    const float qc_i = std::clamp(qf, -static_cast<float>(kBsInt16MaxMag),
                                                  static_cast<float>(kBsInt16MaxMag));
                    sq_row[c] = static_cast<int16_t>(static_cast<int>(qc_i));
                }
                const float scale_r = std::ldexp(1.0f, static_cast<int>(exp2_val) - kBsInt16Bias);

                float delta_r[kMaxWySteps]{};
                for (int i = 0; i < N; ++i) {
                    const int ti = i / R, ui = i - ti * R;
                    const float* ki = k_ptr(ti, ui);
                    float dot = 0.0f;
                    for (int c = 0; c < DK; ++c) dot = std::fma(static_cast<float>(sq_row[c]), ki[c], dot);
                    dot *= scale_r;
                    delta_r[i] = beta_v[i] * (v_val(ti, ui, r) - gamma[i] * dot);
                }
                for (int i = 1; i < N; ++i) {
                    float sum = delta_r[i];
                    const int tri_base = (i * (i - 1)) / 2;
                    for (int j = 0; j < i; ++j) sum = std::fma(-L_tri[tri_base + j], delta_r[j], sum);
                    delta_r[i] = sum;
                }
                if (d_row_draft_idx != nullptr && delta_dv != nullptr) {
                    for (int t = 0; t < C; ++t) {
                        const int d_idx = d_row_draft_idx[b * C + t];
                        if (d_idx >= 0 && d_idx < max_draft_rows) {
                            for (int u = 0; u < R; ++u) {
                                const size_t dv_off =
                                    ((static_cast<size_t>(d_idx) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                     static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DV) +
                                    static_cast<size_t>(r);
                                delta_dv[dv_off] = delta_r[t * R + u];
                            }
                        }
                    }
                }
                if (want_m0) {
                    for (int u = 0; u < R; ++u) {
                        const size_t dv_off =
                            ((static_cast<size_t>(b) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                             static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DV) +
                            static_cast<size_t>(r);
                        v4_m0_dv[dv_off] = delta_r[u];
                    }
                }
                for (int t = 0; t < C; ++t) {
                    const float* qt = q_ptr(t);
                    float p_q = 0.0f;
                    for (int c = 0; c < DK; ++c) p_q = std::fma(static_cast<float>(sq_row[c]), qt[c], p_q);
                    p_q *= scale_r;
                    const float gt = g_cum[t];
                    float o = std::exp(gt) * p_q;
                    const int n_t = (t + 1) * R;
                    for (int j = 0; j < n_t; ++j) {
                        const int tj = j / R, uj = j - tj * R;
                        const float* kj = k_ptr(tj, uj);
                        float dkq = 0.0f;
                        for (int c = 0; c < DK; ++c) dkq = std::fma(kj[c], qt[c], dkq);
                        o = std::fma(std::exp(std::min(gt - g_cum[tj], 0.0f)) * delta_r[j], dkq, o);
                    }
                    const size_t o_off = (static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                          static_cast<size_t>(h)) * static_cast<size_t>(DV) + static_cast<size_t>(r);
                    out_f32[o_off] = o;
                }
                if (t_commit >= 0) {
                    const float gc = g_cum[t_commit];
                    const float gec = std::exp(gc);
                    const int n_c = (t_commit + 1) * R;
                    float* dst_row = s_h + static_cast<size_t>(r) * static_cast<size_t>(DK);
                    for (int c = 0; c < DK; ++c) {
                        float acc = gec * dst_row[c];
                        for (int j = 0; j < n_c; ++j) {
                            const int tj = j / R, uj = j - tj * R;
                            acc = std::fma(std::exp(std::min(gc - g_cum[tj], 0.0f)) * delta_r[j], k_ptr(tj, uj)[c], acc);
                        }
                        dst_row[c] = acc;
                    }
                }
            }
        }
    }
    return Status::Ok;
}

// ============================================================================
// Part B: F3 WideRes-FP24 Full Non-Decensor Layout Support
//   - Single-read (out2 == nullptr)
//   - Dual-read   (out2 != nullptr && read_logit2 != nullptr)
//   - Split read_lim (< 0: all M; == 0: write-only; 0 < read_lim < M: read [0, read_lim))
//   - extra_update != nullptr
//   - Strictly fail-closed on has_decensor, wr_tiled, !wide_res_fp24, bad shapes/ptrs.
// ============================================================================
inline F3WiringDecision evaluate_f3_wideres_fp24_full_eligibility(
    bool flag_on,
    bool wide_res_fp24,
    bool has_decensor,
    int M,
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
    if (!wide_res_fp24) {
        d.status = Status::InvalidParam;
        d.reject_reason = F3RejectReason::WideResIncompatible;
        return d;
    }
    if (has_decensor || wr_tiled) {
        d.status = Status::InvalidParam;
        d.reject_reason = F3RejectReason::WideResIncompatible;
        return d;
    }
    if (M <= 0 || M > kMaxBatchM || H <= 0 || num_res <= 0 || num_res > kF3MaxNumRes) {
        d.status = Status::InvalidShape;
        d.reject_reason = F3RejectReason::BadShape;
        return d;
    }
    if (read_lim > M) {
        d.status = Status::InvalidParam;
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

inline Status f3_wideres_fp24_full_ref(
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
    int read_lim = -1) noexcept
{
    if (!streams_hi || !streams_lo || !write_logit || !retention_logit) {
        return Status::NullPointer;
    }
    if (M <= 0 || M > kMaxBatchM || H <= 0 || num_res <= 0 || num_res > kF3MaxNumRes) {
        return Status::InvalidShape;
    }
    if (read_lim > M || !std::isfinite(eps) || eps < 0.0f || !std::isfinite(max_forget)) {
        return Status::InvalidParam;
    }
    const int eff_read_lim = (read_lim < 0) ? M : read_lim;
    const bool has_out1 = (eff_read_lim > 0 && read_logit1 != nullptr && out1 != nullptr);
    const bool has_out2 = (eff_read_lim > 0 && read_logit2 != nullptr && out2 != nullptr);

    float ws[kF3MaxNumRes]{}, rets[kF3MaxNumRes]{}, r1s[kF3MaxNumRes]{}, r2s[kF3MaxNumRes]{};
    for (int s = 0; s < num_res; ++s) {
        ws[s] = 2.0f * w150a::sigmoid_safe_ref(write_logit[s]);
        rets[s] = 1.0f - max_forget * w150a::sigmoid_neg_safe_ref(retention_logit[s]);
        if (has_out1) r1s[s] = w150a::sigmoid_safe_ref(read_logit1[s]);
        if (has_out2) r2s[s] = w150a::sigmoid_safe_ref(read_logit2[s]);
    }

    for (int m = 0; m < M; ++m) {
        const bool do_read = (m < eff_read_lim) && (has_out1 || has_out2);
        const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
        const size_t base_off = tok_off * static_cast<size_t>(num_res);
        float sq1 = 0.0f;
        float sq2 = 0.0f;
        for (int d = 0; d < H; ++d) {
            const float u = (update ? update[tok_off + static_cast<size_t>(d)] : 0.0f) +
                            (extra_update ? extra_update[tok_off + static_cast<size_t>(d)] : 0.0f);
            float mix1 = 0.0f;
            float mix2 = 0.0f;
            for (int s = 0; s < num_res; ++s) {
                const size_t off = base_off + static_cast<size_t>(s) * static_cast<size_t>(H) +
                                   static_cast<size_t>(d);
                const float prev = w150a::fp24_to_fp32_ref(streams_hi[off], streams_lo[off]);
                const float upd = std::fma(prev, rets[s], u * ws[s]);
                w150a::fp32_to_fp24_rne_ref(upd, streams_hi[off], streams_lo[off]);
                if (do_read && has_out1) mix1 = std::fma(r1s[s], upd, mix1);
                if (do_read && has_out2) mix2 = std::fma(r2s[s], upd, mix2);
            }
            if (do_read && has_out1) {
                sq1 = std::fma(mix1, mix1, sq1);
                out1[tok_off + static_cast<size_t>(d)] = mix1;
            }
            if (do_read && has_out2) {
                sq2 = std::fma(mix2, mix2, sq2);
                out2[tok_off + static_cast<size_t>(d)] = mix2;
            }
        }
        if (do_read) {
            if (has_out1) {
                const float inv1 = 1.0f / std::sqrt(sq1 / static_cast<float>(H) + eps);
                if (sum_sq_out != nullptr) sum_sq_out[m] = sq1;
                if (inv_rms_out != nullptr) inv_rms_out[m] = inv1;
                for (int d = 0; d < H; ++d) {
                    out1[tok_off + static_cast<size_t>(d)] *= inv1 * (norm_w1 ? norm_w1[d] : 1.0f);
                }
            }
            if (has_out2) {
                const float inv2 = 1.0f / std::sqrt(sq2 / static_cast<float>(H) + eps);
                for (int d = 0; d < H; ++d) {
                    out2[tok_off + static_cast<size_t>(d)] *= inv2 * (norm_w2 ? norm_w2[d] : 1.0f);
                }
            }
        }
    }
    return Status::Ok;
}

// ============================================================================
// Part C: N113-H213 F1-EXL3 `C4_K64_SWZ` (gfx1100 Wave32, 0 BC, <= 36 VGPR)
//   - Exact MegaSlot EXL3 `mul1` hash constant (`0x83DCD12Du`)
//   - Swizzled `stride = 36` LDS layout (`2 * 4 * 36 * 4 B = 1,152 B <= 2,048 B`)
//     with proven 0 bank conflicts on row-load, 4x8-tile-read, & col-broadcast.
//   - Packed `bpw in {3, 4}` (8 weights per trellis tile -> uint8 [0..251]).
// ============================================================================
inline constexpr int      kF1Exl3TileB      = 4;
inline constexpr int      kF1Exl3TileK      = 64;
inline constexpr int      kF1Exl3HalfK      = 32;
inline constexpr int      kF1Exl3LdsStride  = 36; // N113-H213 padded stride (0 BC)
inline constexpr int      kF1Exl3LdsElems   = 2 * kF1Exl3TileB * kF1Exl3LdsStride; // 288 floats = 1,152 B
inline constexpr int      kF1Exl3LdsBytes   = kF1Exl3LdsElems * static_cast<int>(sizeof(float));
inline constexpr int      kF1Exl3ColsPerCta = 4;  // C4_K64_SWZ: 4 output columns / CTA (4 Wave32 warps)
inline constexpr uint32_t kExl3Mul1Const    = 0x83DCD12Du;
inline constexpr float    kExl3Mul1Kinv     = 0.0067672729492187500f;
inline constexpr float    kExl3Mul1SwU8     = 4.0f * kExl3Mul1Kinv;
inline constexpr float    kExl3Mul1ZwU8     = 127.69219f;

// Exact swizzled index mapping (r in [0..3], k in [0..63]) into LDS[288]:
//   half = k >> 5 (0 or 1), col = k & 31
//   bank(r, col) = (36*r + ((col ^ (r << 3)) - 4*r) & 31) % 32 == col ^ (r << 3)
// Properties (verified exhaustively by CPU test):
//   1. Row-load (r fixed, col = 0..31): exact bijection -> 0 bank conflicts!
//   2. 4x8 microtile read (r = lane >> 3, col = k_base + (lane & 7)): exact bijection -> 0 BC!
//   3. Col-broadcast (col fixed, r = 0..3): distinct banks {0,8,16,24} ^ col -> 0 BC!
constexpr int f1_exl3_swz_lds_idx(int r, int k) noexcept {
    const int half = k >> 5;
    const int col  = k & 31;
    const int swz  = ((col ^ ((r & 3) << 3)) - (4 * (r & 3))) & 31;
    return half * (kF1Exl3TileB * kF1Exl3LdsStride) + r * kF1Exl3LdsStride + swz;
}

constexpr uint32_t exl3_mul1_hash_u16_hi_ref(uint32_t s) noexcept {
    return (s >> 16) * kExl3Mul1Const;
}

constexpr uint32_t exl3_mul1_hash_u16_lo_ref(uint32_t s) noexcept {
    return (s & 0xFFFFu) * kExl3Mul1Const;
}

constexpr uint32_t exl3_mul1_u8_val_ref(uint32_t s, bool hi) noexcept {
    const uint32_t x = hi ? exl3_mul1_hash_u16_hi_ref(s) : exl3_mul1_hash_u16_lo_ref(s);
    const uint32_t sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    return (sum + 2u) >> 2;
}

// Decode 8 EXL3 mul1 weights from a packed 32-bit trellis state word for bpw in {3, 4}.
// Exact bit-for-bit match to the device kernel in nemochonk_w151_b_kernels.cu.
inline void exl3_mul1_unpack8_ref(int bpw, uint32_t word, uint8_t out_u8[8]) noexcept {
    if (bpw == 3) {
        out_u8[0] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word << 16, true));
        out_u8[1] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word << 13, true));
        out_u8[2] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word << 10, true));
        out_u8[3] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word << 7,  true));
        out_u8[4] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word << 4,  true));
        out_u8[5] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word << 1,  true));
        out_u8[6] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word >> 2,  false));
        out_u8[7] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word,       false));
    } else {
        // bpw == 4
        out_u8[0] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word << 16, true));
        out_u8[1] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word << 12, true));
        out_u8[2] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word << 8,  true));
        out_u8[3] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word << 4,  true));
        out_u8[4] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word,       true));
        out_u8[5] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word >> 4,  false));
        out_u8[6] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word >> 8,  false));
        out_u8[7] = static_cast<uint8_t>(exl3_mul1_u8_val_ref(word,       false));
    }
}

inline int f1_exl3_words_per_row(int H) noexcept {
    return (H + 7) / 8;
}

inline float exl3_dequant_u8_ref(uint8_t q, float row_scale) noexcept {
    return (static_cast<float>(q) - kExl3Mul1ZwU8) * kExl3Mul1SwU8 * row_scale;
}

// Compute exact CPU reference for F1-EXL3 C4_K64_SWZ fused QKV + Z-Gate + Decay + Beta.
// Each output row has `words_per_row = H / 8` packed uint32 trellis words and 1 FP32 row_scale.
inline Status f1_exl3_c4_k64_swz_ref(
    const float* x,
    const uint32_t* w_q_words, const float* w_q_scales,
    const uint32_t* w_k_words, const float* w_k_scales,
    const uint32_t* w_v_words, const float* w_v_scales,
    const uint32_t* w_z_words, const float* w_z_scales,
    const uint32_t* w_decay_words, const float* w_decay_scales,
    const uint32_t* w_beta_words, const float* w_beta_scales,
    float* out_q,
    float* out_k,
    float* out_v,
    float* out_z,
    float* out_decay,
    float* out_beta,
    int B,
    int H,
    int bpw,
    int q_dim,
    int k_dim,
    int v_dim,
    int z_dim,
    int decay_dim,
    int beta_dim) noexcept
{
    if (!x || !w_q_words || !w_q_scales || !w_k_words || !w_k_scales ||
        !w_v_words || !w_v_scales || !w_z_words || !w_z_scales ||
        !w_decay_words || !w_decay_scales || !w_beta_words || !w_beta_scales ||
        !out_q || !out_k || !out_v || !out_z || !out_decay || !out_beta) {
        return Status::NullPointer;
    }
    if (B <= 0 || B > 12 || H <= 0 || (H & 63) != 0 || (bpw != 3 && bpw != 4)) {
        return Status::InvalidShape;
    }
    const int wpr = f1_exl3_words_per_row(H);
    auto run_proj = [&](const uint32_t* w_words, const float* w_scales, float* out, int cols) {
        for (int b = 0; b < B; ++b) {
            const float* xb = x + static_cast<size_t>(b) * static_cast<size_t>(H);
            float* ob = out + static_cast<size_t>(b) * static_cast<size_t>(cols);
            for (int c = 0; c < cols; ++c) {
                const uint32_t* wr = w_words + static_cast<size_t>(c) * static_cast<size_t>(wpr);
                const float rs = w_scales[c];
                float acc = 0.0f;
                for (int w = 0; w < wpr; ++w) {
                    uint8_t u8[8];
                    exl3_mul1_unpack8_ref(bpw, wr[w], u8);
                    const int k0 = w * 8;
                    for (int i = 0; i < 8; ++i) {
                        acc = std::fma(xb[k0 + i], exl3_dequant_u8_ref(u8[i], rs), acc);
                    }
                }
                ob[c] = acc;
            }
        }
    };
    run_proj(w_q_words, w_q_scales, out_q, q_dim);
    run_proj(w_k_words, w_k_scales, out_k, k_dim);
    run_proj(w_v_words, w_v_scales, out_v, v_dim);
    run_proj(w_z_words, w_z_scales, out_z, z_dim);
    run_proj(w_decay_words, w_decay_scales, out_decay, decay_dim);
    run_proj(w_beta_words, w_beta_scales, out_beta, beta_dim);
    return Status::Ok;
}

#if defined(__HIPCC__) || defined(NEFON_USE_HIP)
// GPU launchers (defined in nemochonk_kernels.cu & nemochonk_w151_b_kernels.cu).
Status launch_gdp_f2_conv_silu_l2_pack_delta_ghost_slots(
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
    int B,
    int C,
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

Status launch_gdp_wy_bs_int16_delta_ghost_slot(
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
    int B,
    int C,
    int n_heads,
    int DK,
    int DV,
    int R,
    bool ro_ghost,
    float* d_pre_ssm_dst,
    size_t pre_ssm_slot_stride,
    float* d_v4_m0_dv,
    int v4_m0_max_drafts,
    cudaStream_t stream) noexcept;

Status launch_gdp_f3_wideres_fp24_full(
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

Status launch_f1_exl3_c4_k64_swz(
    const float* d_x,
    const uint32_t* d_w_q_words, const float* d_w_q_scales,
    const uint32_t* d_w_k_words, const float* d_w_k_scales,
    const uint32_t* d_w_v_words, const float* d_w_v_scales,
    const uint32_t* d_w_z_words, const float* d_w_z_scales,
    const uint32_t* d_w_decay_words, const float* d_w_decay_scales,
    const uint32_t* d_w_beta_words, const float* d_w_beta_scales,
    float* d_out_q,
    float* d_out_k,
    float* d_out_v,
    float* d_out_z,
    float* d_out_decay,
    float* d_out_beta,
    int B,
    int H,
    int bpw,
    int q_dim,
    int k_dim,
    int v_dim,
    int z_dim,
    int decay_dim,
    int beta_dim,
    cudaStream_t stream) noexcept;
#endif

} // namespace w151b
} // namespace nemochonk
} // namespace hf
