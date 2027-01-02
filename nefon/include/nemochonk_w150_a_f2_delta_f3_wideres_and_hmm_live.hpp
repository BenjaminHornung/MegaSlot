#pragma once

// ============================================================================
// WAVE-150-A: Real-Silicon Live Unblock for:
//   1. F2 (`batch_delta_active`): BS-INT16_POW2 Chunkwise-WY GDP-H3 with exact
//      speculative BatchGdpDeltaOut snapshot (kn, dv, g_exp, qkv_raw) and
//      commit-row-only conv_state / ssm_state updates (100% rollback parity).
//   2. F3 (`wide_res_fp24`): Fused post-gdp_wo WideRes-FP24 write + dual-read
//      + RMSNorm sum_sq / inv_rms + normalized out1(/out2) kernel.
//   3. H177B HMM Live Decode-Step Wiring: zero-alloc, zero-GPU-sync
//      LiveHmmDecodeObserver feeding committed tokens + accept-rate/novelty
//      into w148b::HmmJointController and publishing to w148b::live_hmm_state().
//
// Pure C++20 on CPU tests (zero CUDA/HIP deps when neither __HIPCC__ nor
// NEFON_USE_HIP is defined, zero <regex>, strict -Wall -Wextra -Werror -Wpedantic).
// All symbols live strictly under hf::nemochonk::w150a.
// ============================================================================

#include "nemochonk_w146_a_f1_qkv_gate_and_mall_nt.hpp"
#include "nemochonk_w148_b_hmm_controller.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#if defined(__HIPCC__) || defined(NEFON_USE_HIP)
#include <cuda_runtime.h>
#endif

namespace hf {
namespace nemochonk {
namespace w150a {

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

inline constexpr int    kWyDvTile         = 16;
inline constexpr int    kMaxWySteps       = kMaxChunkC * kGdpRank;                  // 48
inline constexpr int    kWyTriElems       = (kMaxWySteps * (kMaxWySteps - 1)) / 2;  // 1128
inline constexpr int    kF3MaxNumRes      = 32;
inline constexpr int    kF3MaxRegPerThr   = 16;
inline constexpr int    kHmmMaxSlots      = 8;
inline constexpr int    kHmmHistRing      = 32;

// Exact sigmoid matching nemochonk_kernels.cu::sigmoid_safe / sigmoid_neg_safe.
inline float sigmoid_safe_ref(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

inline float sigmoid_neg_safe_ref(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return e / (1.0f + e);
    }
    const float e = std::exp(x);
    return 1.0f / (1.0f + e);
}

// Bit-identical pure C++20 mirror of wide_res_fp24.cuh codec (zero CUDA/HIP deps on CPU).
inline void fp32_to_fp24_rne_ref(float v, uint16_t& hi, uint8_t& lo) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    const bool is_special = ((bits & 0x7F800000u) == 0x7F800000u);
    const uint32_t lsb = (bits >> 8) & 1u;
    const uint32_t rb = is_special ? bits : (bits + 0x7Fu + lsb);
    const uint32_t safe = (!is_special && ((rb & 0x7F800000u) == 0x7F800000u))
                              ? ((bits & 0x80000000u) | 0x7F7FFF00u)
                              : rb;
    hi = static_cast<uint16_t>(safe >> 16);
    lo = static_cast<uint8_t>((safe >> 8) & 0xFFu);
}

inline float fp24_to_fp32_ref(uint16_t hi, uint8_t lo) noexcept {
    const uint32_t bits = (static_cast<uint32_t>(hi) << 16) | (static_cast<uint32_t>(lo) << 8);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

// ============================================================================
// Pillar 1: F2 with speculative `batch_delta_active` (strict fail-closed plan)
// ============================================================================
struct F2DeltaStrictInput {
    w146a::F2StrictInput base{};
    bool                 delta_ptrs_ready = false;
    int                  delta_max_drafts = 0;
};

// Allows batch_delta_active == true ONLY when delta buffers are ready and large
// enough for every draft row in the uniform batch (B * (C - 1)). All other
// fail-closed guards (ro_ghost, early_stop, spectral_anchor, slow_head_mask,
// ragged batch, invalid/dup slot_ids, v4_m2_lane, save_spec_hist) stay strict.
inline F2BatchPlan plan_f2_batch_delta_strict(const F2DeltaStrictInput& din) noexcept {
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
        p.status = Status::InvalidParam;
        p.reject_reason = F2RejectReason::V4RoGhost;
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
    p = w146a::plan_f2_uniform_batch(
        in.flag_on, in.B, in.M, in.row_off, in.slot_dk,
        in.save_spec_hist, in.use_v4_m2_lane,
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
    if (in.batch_delta_active) {
        const int need_drafts = p.B * (p.C - 1);
        if (!din.delta_ptrs_ready || din.delta_max_drafts < need_drafts) {
            p.eligible = false;
            p.status = Status::InvalidParam;
            p.reject_reason = F2RejectReason::BatchDeltaActive;
            return p;
        }
    }
    return p;
}

// CPU reference: per-slot causal conv1d(CK=4) + SiLU + L2-norm(Q*inv_sqrt_dk, K)
// + pack into F2 buffers + optional speculative delta-log snapshot (qkv_raw, kn, g_exp)
// + commit-row-only conv_state[slot] update (draft rows never mutate conv_state!).
inline Status f2_conv1d_silu_l2_pack_delta_slots_ref(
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
    int n_heads = kGdpHeads,
    int DK = kGdpDk,
    int DV = kGdpDv,
    int R = kGdpRank) noexcept
{
    if (!conv_w || !conv_state || !g_log_in || !beta_in || !slot_ids ||
        !q_f2 || !k_f2 || !v_f2 || !g_f2 || !beta_f2) {
        return Status::NullPointer;
    }
    if (d_row_draft_idx != nullptr && (!delta_kn || !delta_g_exp || max_draft_rows < 0)) {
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
        for (int h = 0; h < n_heads; ++h) {
            // Q channels (warp 0)
            {
                const size_t q_ch_base = static_cast<size_t>(h) * static_cast<size_t>(DK);
                float h0[kGdpDk], h1[kGdpDk], h2[kGdpDk];
                float c0[kGdpDk], c1[kGdpDk], c2[kGdpDk];
                bool any_commit = false;
                for (int d = 0; d < DK; ++d) {
                    const float* st = c_slot + (q_ch_base + static_cast<size_t>(d)) * 3u;
                    h0[d] = st[0]; h1[d] = st[1]; h2[d] = st[2];
                    c0[d] = st[0]; c1[d] = st[1]; c2[d] = st[2];
                }
                for (int t = 0; t < C; ++t) {
                    const int m = b * C + t;
                    const int draft_idx = d_row_draft_idx ? d_row_draft_idx[m] : -1;
                    const bool emit_draft = (d_row_draft_idx != nullptr) &&
                                            (draft_idx >= 0) && (draft_idx < max_draft_rows);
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
                        const float val = w146a::silu_safe_ref(
                            std::fma(w[0], h0[d], std::fma(w[1], h1[d], std::fma(w[2], h2[d], w[3] * x))));
                        h0[d] = h1[d]; h1[d] = h2[d]; h2[d] = x;
                        if (draft_idx < 0) {
                            c0[d] = h0[d]; c1[d] = h1[d]; c2[d] = h2[d];
                            any_commit = true;
                        }
                        y[d] = val;
                        sq = std::fma(val, val, sq);
                    }
                    const float inv = (1.0f / std::sqrt(sq + 1e-6f)) * kInvSqrtDk128;
                    for (int d = 0; d < DK; ++d) q_dst[d] = y[d] * inv;
                }
                if (any_commit) {
                    for (int d = 0; d < DK; ++d) {
                        float* st = c_slot + (q_ch_base + static_cast<size_t>(d)) * 3u;
                        st[0] = c0[d]; st[1] = c1[d]; st[2] = c2[d];
                    }
                }
            }
            // K[0..R-1]
            for (int u = 0; u < R; ++u) {
                const size_t k_local_base = (static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK);
                const size_t k_ch_base = q_dim + k_local_base;
                float h0[kGdpDk], h1[kGdpDk], h2[kGdpDk];
                float c0[kGdpDk], c1[kGdpDk], c2[kGdpDk];
                bool any_commit = false;
                for (int d = 0; d < DK; ++d) {
                    const float* st = c_slot + (k_ch_base + static_cast<size_t>(d)) * 3u;
                    h0[d] = st[0]; h1[d] = st[1]; h2[d] = st[2];
                    c0[d] = st[0]; c1[d] = st[1]; c2[d] = st[2];
                }
                for (int t = 0; t < C; ++t) {
                    const int m = b * C + t;
                    const int draft_idx = d_row_draft_idx ? d_row_draft_idx[m] : -1;
                    const bool emit_draft = (d_row_draft_idx != nullptr) &&
                                            (draft_idx >= 0) && (draft_idx < max_draft_rows);
                    float* k_dst = k_f2 + static_cast<size_t>(m) * k_dim + k_local_base;
                    const float* k_src = qkv_in
                        ? (qkv_in + static_cast<size_t>(m) * qkv_stride + k_ch_base)
                        : k_dst;
                    float y[kGdpDk];
                    float sq = 0.0f;
                    for (int d = 0; d < DK; ++d) {
                        const size_t ch = k_ch_base + static_cast<size_t>(d);
                        const float* w = conv_w + ch * 4u;
                        const float x = k_src[d];
                        if (emit_draft && delta_qkv_raw != nullptr) {
                            delta_qkv_raw[static_cast<size_t>(draft_idx) * qkv_stride + ch] = x;
                        }
                        const float val = w146a::silu_safe_ref(
                            std::fma(w[0], h0[d], std::fma(w[1], h1[d], std::fma(w[2], h2[d], w[3] * x))));
                        h0[d] = h1[d]; h1[d] = h2[d]; h2[d] = x;
                        if (draft_idx < 0) {
                            c0[d] = h0[d]; c1[d] = h1[d]; c2[d] = h2[d];
                            any_commit = true;
                        }
                        y[d] = val;
                        sq = std::fma(val, val, sq);
                    }
                    const float inv = 1.0f / std::sqrt(sq + 1e-6f);
                    for (int d = 0; d < DK; ++d) {
                        const float kn = y[d] * inv;
                        k_dst[d] = kn;
                        if (emit_draft) {
                            const size_t kn_off = ((static_cast<size_t>(draft_idx) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                                   static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK) + static_cast<size_t>(d);
                            delta_kn[kn_off] = kn;
                        }
                    }
                }
                if (any_commit) {
                    for (int d = 0; d < DK; ++d) {
                        float* st = c_slot + (k_ch_base + static_cast<size_t>(d)) * 3u;
                        st[0] = c0[d]; st[1] = c1[d]; st[2] = c2[d];
                    }
                }
            }
            // V[0..R-1]
            for (int u = 0; u < R; ++u) {
                const size_t v_local_base = (static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DV);
                const size_t v_ch_base = q_dim + k_dim + v_local_base;
                float h0[kGdpDv], h1[kGdpDv], h2[kGdpDv];
                float c0[kGdpDv], c1[kGdpDv], c2[kGdpDv];
                bool any_commit = false;
                for (int d = 0; d < DV; ++d) {
                    const float* st = c_slot + (v_ch_base + static_cast<size_t>(d)) * 3u;
                    h0[d] = st[0]; h1[d] = st[1]; h2[d] = st[2];
                    c0[d] = st[0]; c1[d] = st[1]; c2[d] = st[2];
                }
                for (int t = 0; t < C; ++t) {
                    const int m = b * C + t;
                    const int draft_idx = d_row_draft_idx ? d_row_draft_idx[m] : -1;
                    const bool emit_draft = (d_row_draft_idx != nullptr) &&
                                            (draft_idx >= 0) && (draft_idx < max_draft_rows);
                    float* v_dst = v_f2 + static_cast<size_t>(m) * v_dim + v_local_base;
                    const float* v_src = qkv_in
                        ? (qkv_in + static_cast<size_t>(m) * qkv_stride + v_ch_base)
                        : v_dst;
                    for (int d = 0; d < DV; ++d) {
                        const size_t ch = v_ch_base + static_cast<size_t>(d);
                        const float* w = conv_w + ch * 4u;
                        const float x = v_src[d];
                        if (emit_draft && delta_qkv_raw != nullptr) {
                            delta_qkv_raw[static_cast<size_t>(draft_idx) * qkv_stride + ch] = x;
                        }
                        const float val = w146a::silu_safe_ref(
                            std::fma(w[0], h0[d], std::fma(w[1], h1[d], std::fma(w[2], h2[d], w[3] * x))));
                        h0[d] = h1[d]; h1[d] = h2[d]; h2[d] = x;
                        if (draft_idx < 0) {
                            c0[d] = h0[d]; c1[d] = h1[d]; c2[d] = h2[d];
                            any_commit = true;
                        }
                        v_dst[d] = val;
                    }
                }
                if (any_commit) {
                    for (int d = 0; d < DV; ++d) {
                        float* st = c_slot + (v_ch_base + static_cast<size_t>(d)) * 3u;
                        st[0] = c0[d]; st[1] = c1[d]; st[2] = c2[d];
                    }
                }
            }
            // g_log, beta, and delta_g_exp
            for (int t = 0; t < C; ++t) {
                const int m = b * C + t;
                const size_t gi = static_cast<size_t>(m) * g_dim + static_cast<size_t>(h);
                const float g_val = g_log_in[gi];
                g_f2[gi] = g_val;
                const int draft_idx = d_row_draft_idx ? d_row_draft_idx[m] : -1;
                if (d_row_draft_idx != nullptr && draft_idx >= 0 && draft_idx < max_draft_rows) {
                    const float g_clamped = std::isfinite(g_val) ? std::min(g_val, 0.0f) : 0.0f;
                    delta_g_exp[static_cast<size_t>(draft_idx) * g_dim + static_cast<size_t>(h)] =
                        std::exp(g_clamped);
                }
                for (int u = 0; u < R; ++u) {
                    const size_t bi = static_cast<size_t>(m) * beta_dim + static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u);
                    beta_f2[bi] = beta_in[bi];
                }
            }
        }
    }
    return Status::Ok;
}

// CPU reference matching w150a_gdp_wy_bs_int16_delta_slot_kernel exactly:
//   - Quantizes FP32 ssm_state[slot] -> BS_INT16_POW2 in scratch/LDS for WY solve.
//   - Solves exact FP32 (I + L) * delta = RHS (where delta[i] == exact sequential dv_i).
//   - Emits exact delta_dv for every draft row (draft_idx >= 0 && < max_draft_rows).
//   - Emits exact readout out_f32[b, t, h, r] for t = 0..C-1.
//   - Flushes exact FP32 ssm_state[slot] ONLY through last committed row t_commit
//     (using exact FP32 carry S_0 so repeated speculative rollbacks accumulate 0
//      quantization drift on committed state!).
inline Status f2_wy_bs_int16_delta_slots_ref(
    const float* q_f2,
    const float* k_f2,
    const float* v_f2,
    const float* g_log_f2,
    const float* beta_f2,
    float* ssm_state_slots,
    const int32_t* slot_ids,
    size_t ssm_slot_stride,
    const int32_t* d_row_draft_idx,
    int max_draft_rows,
    float* delta_dv,
    float* out_f32,
    int B,
    int C,
    int n_heads = kGdpHeads,
    int DK = kGdpDk,
    int DV = kGdpDv,
    int R = kGdpRank) noexcept
{
    if (!q_f2 || !k_f2 || !v_f2 || !g_log_f2 || !beta_f2 || !ssm_state_slots || !slot_ids || !out_f32) {
        return Status::NullPointer;
    }
    if (d_row_draft_idx != nullptr && (!delta_dv || max_draft_rows < 0)) {
        return Status::NullPointer;
    }
    if (B <= 0 || C <= 0 || C > kMaxChunkC || n_heads <= 0 ||
        DK != kGdpDk || DV != kGdpDv || R != kGdpRank) {
        return Status::InvalidShape;
    }

    const int N = C * R;
    const size_t q_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(DK);
    const size_t k_dim = q_dim * static_cast<size_t>(R);
    const size_t v_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(R) * static_cast<size_t>(DV);
    const size_t g_dim = static_cast<size_t>(n_heads);
    const size_t beta_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(R);

    for (int b = 0; b < B; ++b) {
        const int slot = slot_ids[b];
        if (slot < 0) continue;
        float* s_slot = ssm_state_slots + static_cast<size_t>(slot) * ssm_slot_stride;

        int t_commit = -1;
        for (int t = 0; t < C; ++t) {
            const int m = b * C + t;
            const int draft_idx = d_row_draft_idx ? d_row_draft_idx[m] : -1;
            if (draft_idx < 0) t_commit = t;
        }

        for (int h = 0; h < n_heads; ++h) {
            float g_cum[kMaxChunkC]{};
            float gamma[kMaxWySteps]{};
            float beta[kMaxWySteps]{};
            float L_tri[kWyTriElems]{};
            int16_t s_q[kGdpDv * kGdpDk]{};
            int8_t  s_exp[kGdpDv]{};

            float* s_h = s_slot + static_cast<size_t>(h) * static_cast<size_t>(DV * DK);
            // Quantize FP32 S_0 -> BS_INT16_POW2 (exact match to GPU Phase 0).
            for (int r = 0; r < DV; ++r) {
                const float* row = s_h + static_cast<size_t>(r) * static_cast<size_t>(DK);
                float row_max = 0.0f;
                for (int c = 0; c < DK; ++c) {
                    if (std::isfinite(row[c])) row_max = std::max(row_max, std::fabs(row[c]));
                }
                int8_t ev = 0;
                float inv_s = 0.0f;
                if (std::isfinite(row_max) && row_max > 0.0f) {
                    int ef = 0;
                    (void)std::frexp(row_max, &ef);
                    const int e = std::clamp(ef - 1, kBsInt16MinExp, kBsInt16MaxExp);
                    ev = static_cast<int8_t>(e);
                    inv_s = std::ldexp(1.0f, kBsInt16Bias - e);
                }
                s_exp[r] = ev;
                for (int c = 0; c < DK; ++c) {
                    const float v = std::isfinite(row[c]) ? row[c] : 0.0f;
                    const float qf = std::nearbyint(v * inv_s);
                    const float qc = std::clamp(qf, -static_cast<float>(kBsInt16MaxMag),
                                                static_cast<float>(kBsInt16MaxMag));
                    s_q[r * DK + c] = static_cast<int16_t>(static_cast<int>(qc));
                }
            }

            float acc_g = 0.0f;
            for (int t = 0; t < C; ++t) {
                const int m = b * C + t;
                float gt = g_log_f2[static_cast<size_t>(m) * g_dim + static_cast<size_t>(h)];
                if (!std::isfinite(gt)) gt = 0.0f;
                gt = std::min(gt, 0.0f);
                acc_g += gt;
                g_cum[t] = acc_g;
            }
            for (int i = 0; i < N; ++i) {
                const int t = i / R;
                const int u = i - t * R;
                const int m = b * C + t;
                gamma[i] = std::exp(g_cum[t]);
                const float bt = beta_f2[static_cast<size_t>(m) * beta_dim + static_cast<size_t>(h * R + u)];
                beta[i] = std::isfinite(bt) ? bt : 0.0f;
            }
            auto k_ptr = [&](int t, int u) -> const float* {
                const int m = b * C + t;
                return k_f2 + static_cast<size_t>(m) * k_dim + (static_cast<size_t>(h * R + u)) * static_cast<size_t>(DK);
            };
            auto v_ptr = [&](int t, int u) -> const float* {
                const int m = b * C + t;
                return v_f2 + static_cast<size_t>(m) * v_dim + (static_cast<size_t>(h * R + u)) * static_cast<size_t>(DV);
            };
            auto q_ptr = [&](int t) -> const float* {
                const int m = b * C + t;
                return q_f2 + static_cast<size_t>(m) * q_dim + static_cast<size_t>(h) * static_cast<size_t>(DK);
            };

            for (int i = 1; i < N; ++i) {
                const int ti = i / R;
                const int ui = i - ti * R;
                const float* ki = k_ptr(ti, ui);
                const int tri_base = (i * (i - 1)) >> 1;
                for (int j = 0; j < i; ++j) {
                    const int tj = j / R;
                    const int uj = j - tj * R;
                    const float* kj = k_ptr(tj, uj);
                    float dot = 0.0f;
                    for (int c = 0; c < DK; ++c) dot = std::fma(ki[c], kj[c], dot);
                    const float coc = std::exp(std::min(g_cum[ti] - g_cum[tj], 0.0f));
                    L_tri[tri_base + j] = beta[i] * coc * dot;
                }
            }

            float delta_r[kMaxWySteps]{};
            for (int r = 0; r < DV; ++r) {
                const float scale_r = std::ldexp(1.0f, static_cast<int>(s_exp[r]) - kBsInt16Bias);
                const int16_t* sq_row = s_q + r * DK;
                for (int i = 0; i < N; ++i) {
                    const int ti = i / R;
                    const int ui = i - ti * R;
                    const float* ki = k_ptr(ti, ui);
                    float dot = 0.0f;
                    for (int c = 0; c < DK; ++c) dot = std::fma(static_cast<float>(sq_row[c]), ki[c], dot);
                    dot *= scale_r;
                    delta_r[i] = beta[i] * (v_ptr(ti, ui)[r] - gamma[i] * dot);
                }
                for (int i = 1; i < N; ++i) {
                    float sum = delta_r[i];
                    const int tri_base = (i * (i - 1)) >> 1;
                    for (int j = 0; j < i; ++j) {
                        sum = std::fma(-L_tri[tri_base + j], delta_r[j], sum);
                    }
                    delta_r[i] = sum;
                }
                // Emit exact sequential dv_i for every draft row.
                if (d_row_draft_idx != nullptr) {
                    for (int t = 0; t < C; ++t) {
                        const int draft_idx = d_row_draft_idx[b * C + t];
                        if (draft_idx >= 0 && draft_idx < max_draft_rows) {
                            for (int u = 0; u < R; ++u) {
                                const size_t dv_off =
                                    ((static_cast<size_t>(draft_idx) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                     static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DV) + static_cast<size_t>(r);
                                delta_dv[dv_off] = delta_r[t * R + u];
                            }
                        }
                    }
                }
                // Token readouts o_t[r]
                for (int t = 0; t < C; ++t) {
                    const float* qt = q_ptr(t);
                    float p_q = 0.0f;
                    for (int c = 0; c < DK; ++c) p_q = std::fma(static_cast<float>(sq_row[c]), qt[c], p_q);
                    p_q *= scale_r;
                    const float gt = g_cum[t];
                    float o = std::exp(gt) * p_q;
                    const int n_t = (t + 1) * R;
                    for (int j = 0; j < n_t; ++j) {
                        const int tj = j / R;
                        const int uj = j - tj * R;
                        const float* kj = k_ptr(tj, uj);
                        float dkq = 0.0f;
                        for (int c = 0; c < DK; ++c) dkq = std::fma(kj[c], qt[c], dkq);
                        const float coc = std::exp(std::min(gt - g_cum[tj], 0.0f));
                        o = std::fma(coc * delta_r[j], dkq, o);
                    }
                    const size_t o_off = (static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                         static_cast<size_t>(DV) + static_cast<size_t>(r);
                    out_f32[o_off] = o;
                }
                // Exact commit-row-only FP32 state update (zero drift on rollback!).
                if (t_commit >= 0) {
                    const float gc = g_cum[t_commit];
                    const float gec = std::exp(gc);
                    const int n_c = (t_commit + 1) * R;
                    float* f_row = s_h + static_cast<size_t>(r) * static_cast<size_t>(DK);
                    for (int c = 0; c < DK; ++c) {
                        float acc = gec * f_row[c];
                        for (int j = 0; j < n_c; ++j) {
                            const int tj = j / R;
                            const int uj = j - tj * R;
                            const float coc = std::exp(std::min(gc - g_cum[tj], 0.0f));
                            acc = std::fma(coc * delta_r[j], k_ptr(tj, uj)[c], acc);
                        }
                        f_row[c] = acc;
                    }
                }
            }
        }
    }
    return Status::Ok;
}

// ============================================================================
// Pillar 2: F3 WideRes-FP24 post-gdp_wo fusion eligibility & CPU reference
// ============================================================================
inline F3WiringDecision evaluate_f3_wideres_fp24_eligibility(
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
    if (has_decensor || wr_tiled || (read_lim > 0 && read_lim < M)) {
        d.status = Status::InvalidParam;
        d.reject_reason = F3RejectReason::WideResIncompatible;
        return d;
    }
    if (M <= 0 || M > kMaxBatchM || H <= 0 || num_res <= 0 || num_res > kF3MaxNumRes) {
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

// Exact CPU reference matching w150a_gdp_f3_wideres_fp24_kernel and
// wide_res_write_and_dual_read_rmsnorm_fp24_kernel.
inline Status f3_wideres_fp24_ref(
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
    float eps) noexcept
{
    if (!streams_hi || !streams_lo || !write_logit || !retention_logit ||
        !read_logit1 || !out1 || !sum_sq_out) {
        return Status::NullPointer;
    }
    if (M <= 0 || M > kMaxBatchM || H <= 0 || num_res <= 0 || num_res > kF3MaxNumRes) {
        return Status::InvalidShape;
    }
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(max_forget)) {
        return Status::InvalidParam;
    }

    const bool has_out2 = (out2 != nullptr && read_logit2 != nullptr);
    float ws[kF3MaxNumRes]{}, rets[kF3MaxNumRes]{}, r1s[kF3MaxNumRes]{}, r2s[kF3MaxNumRes]{};
    for (int s = 0; s < num_res; ++s) {
        ws[s] = 2.0f * sigmoid_safe_ref(write_logit[s]);
        rets[s] = 1.0f - max_forget * sigmoid_neg_safe_ref(retention_logit[s]);
        r1s[s] = sigmoid_safe_ref(read_logit1[s]);
        if (has_out2) r2s[s] = sigmoid_safe_ref(read_logit2[s]);
    }

    for (int m = 0; m < M; ++m) {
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
                const size_t off = base_off + static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d);
                const float prev = fp24_to_fp32_ref(streams_hi[off], streams_lo[off]);
                const float upd = std::fma(prev, rets[s], u * ws[s]);
                fp32_to_fp24_rne_ref(upd, streams_hi[off], streams_lo[off]);
                mix1 = std::fma(r1s[s], upd, mix1);
                if (has_out2) mix2 = std::fma(r2s[s], upd, mix2);
            }
            sq1 = std::fma(mix1, mix1, sq1);
            if (has_out2) sq2 = std::fma(mix2, mix2, sq2);
            out1[tok_off + static_cast<size_t>(d)] = mix1;
            if (has_out2) out2[tok_off + static_cast<size_t>(d)] = mix2;
        }
        const float inv1 = 1.0f / std::sqrt(sq1 / static_cast<float>(H) + eps);
        const float inv2 = has_out2 ? (1.0f / std::sqrt(sq2 / static_cast<float>(H) + eps)) : 0.0f;
        sum_sq_out[m] = sq1;
        if (inv_rms_out != nullptr) inv_rms_out[m] = inv1;
        for (int d = 0; d < H; ++d) {
            const float w1 = norm_w1 ? norm_w1[d] : 1.0f;
            out1[tok_off + static_cast<size_t>(d)] *= inv1 * w1;
            if (has_out2) {
                const float w2 = norm_w2 ? norm_w2[d] : 1.0f;
                out2[tok_off + static_cast<size_t>(d)] *= inv2 * w2;
            }
        }
    }
    return Status::Ok;
}

// ============================================================================
// Pillar 3: Live H177B HMM Decode-Step Wiring (zero-alloc, zero GPU sync)
// ============================================================================
class LiveHmmDecodeObserver {
public:
    explicit LiveHmmDecodeObserver(
        w148b::LiveHmmState* target = &w148b::live_hmm_state(),
        w148b::HmmConfig cfg = {}) noexcept
        : target_(target), ctl_(cfg) {}

    void set_enabled(bool on) noexcept {
        enabled_.store(on, std::memory_order_release);
        if (target_) target_->set_enabled(on);
    }

    bool enabled() const noexcept {
        return enabled_.load(std::memory_order_acquire);
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        ctl_.reset();
        for (auto& s : slots_) {
            s.hist.fill(-1);
            s.head = 0;
            s.count = 0;
        }
        if (target_) {
            w148b::HmmStepDecision zero{};
            zero.active_state = static_cast<uint8_t>(w148b::HmmState::S2_DeepProof);
            zero.action = w148b::default_mkra_table(ctl_.config().r_deep)[zero.active_state];
            zero.posterior = ctl_.posterior();
            target_->publish(zero, 0, 0);
        }
    }

    uint64_t steps() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return ctl_.steps();
    }

    // Zero-GPU-sync host commit observation hook.
    // Derives bounded, finite (entropy H_t, margin m_t, novelty r_t) from the
    // committed token stream's bigram novelty and speculative accept ratio.
    void observe_token(int slot, int64_t token_id, int accept_count, int draft_k) noexcept {
        if (!enabled_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mtx_);

        const int s_idx = (slot >= 0 && slot < kHmmMaxSlots) ? slot : 0;
        auto& st = slots_[static_cast<size_t>(s_idx)];

        // Compute unigram + bigram repetition novelty in [0.08, 0.98].
        int matches = 0;
        const int n_check = std::min(st.count, kHmmHistRing);
        const int64_t prev_tok = (st.count > 0)
            ? st.hist[static_cast<size_t>((st.head + kHmmHistRing - 1) % kHmmHistRing)]
            : -1;
        for (int i = 0; i < n_check; ++i) {
            const int idx = (st.head + kHmmHistRing - 1 - i) % kHmmHistRing;
            if (st.hist[static_cast<size_t>(idx)] == token_id) {
                ++matches;
                if (i > 0 && prev_tok >= 0) {
                    const int pidx = (idx + kHmmHistRing - 1) % kHmmHistRing;
                    if (st.hist[static_cast<size_t>(pidx)] == prev_tok) {
                        matches += 2; // bigram loop hit
                    }
                }
            }
        }
        st.hist[static_cast<size_t>(st.head)] = token_id;
        st.head = (st.head + 1) % kHmmHistRing;
        if (st.count < kHmmHistRing) ++st.count;

        const double denom = static_cast<double>(std::max(1, n_check));
        const double repeat_frac = std::clamp(static_cast<double>(matches) / (denom * 1.5), 0.0, 1.0);
        const double novelty = std::clamp(0.95 - 0.85 * repeat_frac, 0.08, 0.98);

        // Speculative accept rate -> margin & entropy proxies in model range.
        const double acc_frac = (draft_k > 0)
            ? std::clamp(static_cast<double>(std::max(0, accept_count)) / static_cast<double>(draft_k), 0.0, 1.0)
            : 0.5;
        const double margin = std::clamp(0.24 + 0.44 * acc_frac + 0.14 * repeat_frac, 0.18, 0.82);
        const double entropy = std::clamp(1.75 - 0.55 * acc_frac - 0.35 * repeat_frac, 0.82, 2.05);

        const w148b::HmmStepDecision dec = ctl_.step(w148b::HmmObs{entropy, margin, novelty});
        if (target_) {
            target_->set_enabled(true);
            target_->publish(dec, ctl_.steps(), ctl_.mode_switches());
        }
    }

    void observe_batch_commit(
        int slot, const int64_t* tokens, int n_tokens, int accept_count, int draft_k) noexcept
    {
        if (!enabled_.load(std::memory_order_acquire) || !tokens || n_tokens <= 0) return;
        for (int i = 0; i < n_tokens; ++i) {
            observe_token(slot, tokens[i], accept_count, draft_k);
        }
    }

    void observe_batch_commit_i32(
        int slot, const int32_t* tokens, int n_tokens, int accept_count, int draft_k) noexcept
    {
        if (!enabled_.load(std::memory_order_acquire) || !tokens || n_tokens <= 0) return;
        for (int i = 0; i < n_tokens; ++i) {
            observe_token(slot, static_cast<int64_t>(tokens[i]), accept_count, draft_k);
        }
    }

private:
    struct SlotHist {
        std::array<int64_t, kHmmHistRing> hist{};
        int head = 0;
        int count = 0;
    };

    w148b::LiveHmmState* target_ = nullptr;
    mutable std::mutex mtx_{};
    std::atomic<bool> enabled_{false};
    w148b::HmmJointController ctl_{};
    std::array<SlotHist, kHmmMaxSlots> slots_{};
};

inline LiveHmmDecodeObserver& live_hmm_decode_observer() noexcept {
    static LiveHmmDecodeObserver obs{};
    return obs;
}

#if defined(__HIPCC__) || defined(NEFON_USE_HIP)
// ============================================================================
// GPU Launcher Declarations (defined in nemochonk_kernels.cu)
// All kernel basenames contain "gdp_" (and "wideres_fp24") with strictly
// flat 1-level pointer / scalar arguments -> graph_any_order Main + non-opaque.
// ============================================================================
Status launch_gdp_f2_conv_silu_l2_pack_delta_slots(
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
    cudaStream_t stream) noexcept;

Status launch_gdp_wy_bs_int16_delta_slot(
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
    cudaStream_t stream) noexcept;

Status launch_gdp_f3_wideres_fp24(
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
    const int32_t* d_early_stop,
    cudaStream_t stream) noexcept;
#endif

} // namespace w150a
} // namespace nemochonk
} // namespace hf
