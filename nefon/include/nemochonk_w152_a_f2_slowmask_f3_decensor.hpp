#pragma once

// ============================================================================
// WAVE-152-A: FINAL 100% Live-Silicon Unlock for:
//   1. F2 `slow_head_mask_active` (672 live fallbacks, 0 live calls):
//      - Production Core v7.5-S ships `gdp_spectral_anchor_mask_96b.bin`
//        (32 GDP-H3 layers x 24 heads = 768 head bits; the shipped mask marks
//        537 heads, 12..21 per layer, `[M]` read from /mnt/models). Every W145-C /
//        W146-A / W150-A / W151-B planner rejected the whole F2 call as soon as
//        the byte mask had any non-zero entry.
//      - `f2_wy_bs_int16_delta_slot_body<RO_GHOST>` is the exact W150-A
//        chunkwise-WY GDP-H3 kernel body with ONE addition: a CTA-uniform
//        `is_slow = (slow_head_mask != nullptr && slow_head_mask[h] != 0)`.
//        Slow (spectral-anchor) heads skip the BS_INT16_POW2 round-trip entirely
//        and read their exact FP32 state straight from `ssm_state[slot, h]`
//        (0 swamping, 0 overflow, 0 extra LDS bytes); fast heads keep the exact
//        BS_INT16_POW2 LDS path byte-for-byte. Both `RO_GHOST=false` (commit +
//        delta-log) and `RO_GHOST=true` (read-only Householder-R adjoint, 0 B
//        state writes) are supported.
//      - `plan_f2_w152a_strict` = `w151b::plan_f2_w151b_strict` with the
//        slow-head reject converted into a fail-closed pointer check
//        (`slow_head_mask_ready`), so every other reject reason is unchanged.
//   2. F3 `wide_res_incompatible` with `dec.valid() == true` (255 live calls,
//      777 rejected): ROOT CAUSE. The F3 site is the MIXER-SIDE WideRes WR of
//      FFN blocks (attn_conn write -> ffn_conn read). Its legacy fallback
//      `wr_write_dual_read` NEVER applies Decensor (Decensor runs once per block
//      in `emit_block_final_wr`, at the block's final WR). So the W150-A/W151-B
//      `has_decensor -> WideResIncompatible` reject was a FALSE reject: the live
//      `w150a_gdp_f3_wideres_fp24_kernel` (write + RMSNorm read, no decensor) is
//      the exact semantic twin of the fallback. `evaluate_f3_wideres_fp24_mixer_wr_
//      eligibility` lifts it (f3_calls 255 -> 1,032) with ZERO decensor skip and
//      ZERO semantic change. Wiring a decensor INTO this site would apply
//      Decensor a second time per block (parity break) and is deliberately NOT done.
//      The requested decensor-fused kernel is still delivered as a verified
//      building block for WR sites that DO decensor: `f3_wideres_fp24_decensor_
//      row<HAS_OUT1>` = `w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row
//      <HAS_OUT1, false, 4>` verbatim (+ F3 sum_sq / inv_rms handoff +
//      MEGA_EARLY_EXIT_IF_STOPPED), 0 ULP against the live W74 row (CPU lanes).
//
// Pure C++20 header-only planner/references (zero <regex>, zero HIP deps on CPU
// builds, strict -Wall -Wextra -Werror -Wpedantic). The device bodies live under
// HF_W152A_DEVICE_CODE so the CPU suite can execute them lane-by-lane through
// tests/cpu_lanes.hpp (same source text that is compiled for gfx1100).
// Namespace: hf::nemochonk::w152a.
// ============================================================================

#include "nemochonk_w151_b_f1_exl3_f2_ghost_f3_full.hpp"
#include "nemochonk_wideres_mall_tile.hpp"

// Device-only dependency (w74_fused::{load4, pack_store_*, sigmoid_*, warp_reduce_sum,
// scalar_ptr}); never pulled into pure-CPU builds, so the planner/references stay
// zero-HIP. Included at namespace scope so hf::nemochonk::w74_fused resolves correctly.
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__) || defined(__CUDACC__) || \
    defined(__HIPCC__) || defined(HF_W152A_CPU_TEST)
#include "wide_res_fp24.cuh"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__HIPCC__) || defined(NEFON_USE_HIP)
#include <cuda_runtime.h>
#endif

#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__) || defined(__CUDACC__) || \
    defined(__HIPCC__) || defined(HF_W152A_CPU_TEST)
#define HF_W152A_DEVICE_CODE 1
#endif

namespace hf {
namespace nemochonk {
namespace w152a {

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
using w146a::kMaxBatchB;
using w146a::kMaxBatchM;
using w146a::kMaxChunkC;
using w151b::F2W151bStrictInput;
using w150a::kF3MaxNumRes;
using w150a::kWyDvTile;
using w150a::kWyTriElems;
using w150a::kMaxWySteps;

// Shipped production companion: 32 layers x 24 heads, bit (l * 24 + h) of a
// little-endian uint32_t[24] array (HeadMask / expand_..._to_bytes convention).
inline constexpr int    kSpectralAnchorLayers = 32;
inline constexpr int    kSpectralAnchorHeads  = kGdpHeads;
inline constexpr int    kSpectralAnchorBytes  = kSpectralAnchorLayers * kSpectralAnchorHeads;
inline constexpr int    kWideResTailH         = 3072; // exact W74 Track-4A geometry
inline constexpr int    kWideResTailStreams   = 3;
inline constexpr int    kDecensorMaxRank      = 4;    // W74 MAX_K
// Static LDS of the F2 WY body (unchanged from W150-A: slow heads add 0 B).
inline constexpr int    kF2WyLdsBytes =
    static_cast<int>(sizeof(int16_t)) * kGdpDv * kGdpDk +
    static_cast<int>(sizeof(float)) * (kWyTriElems + kWyDvTile * kMaxWySteps + 2 * kGdpDk +
                                       kMaxChunkC + 2 * kMaxWySteps + 8) +
    static_cast<int>(sizeof(int8_t)) * kGdpDv;
static_assert(kF2WyLdsBytes == 25536, "Exact static LDS footprint of the F2 WY body");

// ============================================================================
// Part A: F2 strict planner with slow-anchor-head acceptance
// ============================================================================
// Identical to w151b::plan_f2_w151b_strict except that `slow_head_mask_active`
// no longer rejects: it requires `slow_head_mask_ready` (device byte mask for
// this layer non-null) and otherwise fails closed with MissingPtrs. Every other
// reject reason (flag, ptrs, ordinal, ro_ghost, early_stop, spectral_anchor
// ARMED, geometry, ragged batch, m2 lane, slot ids, delta/pre/m0 buffers) is
// delegated verbatim to the W151-B planner.
inline F2BatchPlan plan_f2_w152a_strict(const F2W151bStrictInput& din,
                                        bool slow_head_mask_ready) noexcept {
    if (din.base.slow_head_mask_active && !slow_head_mask_ready) {
        F2BatchPlan p{};
        p.eligible = false;
        p.status = Status::NullPointer;
        p.reject_reason = F2RejectReason::MissingPtrs;
        return p;
    }
    F2W151bStrictInput tmp = din;
    tmp.base.slow_head_mask_active = false;
    return w151b::plan_f2_w151b_strict(tmp);
}

// Per-layer slice of the [num_layers * n_heads] byte mask (nullptr when the mask
// is absent or the layer ordinal is out of range -> kernel treats all heads fast).
inline const uint8_t* slow_head_mask_layer(const uint8_t* byte_mask, int num_layers,
                                           int n_heads, int gdp_ordinal) noexcept {
    if (byte_mask == nullptr || num_layers <= 0 || n_heads <= 0 ||
        gdp_ordinal < 0 || gdp_ordinal >= num_layers) {
        return nullptr;
    }
    return byte_mask + static_cast<size_t>(gdp_ordinal) * static_cast<size_t>(n_heads);
}

inline bool slow_head_mask_has_any(const uint8_t* byte_mask, size_t n) noexcept {
    if (byte_mask == nullptr) return false;
    for (size_t i = 0; i < n; ++i) {
        if (byte_mask[i] != 0u) return true;
    }
    return false;
}

// ============================================================================
// Part B: F2 CPU reference (slow heads FP32, fast heads BS_INT16_POW2) and the
//         pure-FP32 oracle used to certify the slow-head path.
// ============================================================================

// Exact CPU reference of f2_wy_bs_int16_delta_slot_body (scalar form). For every
// (slot, head): `slow_head_mask[h] != 0` -> the state row is used as raw FP32
// (scale 1.0f, no rint/clamp, no frexp/ldexp), otherwise the W151-B BS_INT16_POW2
// row codec is applied. Everything else (WY recurrence, delta_dv / v4_m0_dv emit,
// commit-row-only FP32 flush, ro_ghost readout) matches w151b::
// f2_wy_bs_int16_delta_ghost_slot_ref step for step.
inline Status f2_wy_bs_int16_delta_slowmask_ref(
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
    const uint8_t* slow_head_mask,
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
            const bool is_slow = (slow_head_mask != nullptr) && (slow_head_mask[h] != 0u);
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

            // Per-row state codec: slow -> raw FP32 (scale 1), fast -> BS_INT16_POW2.
            auto load_row = [&](int r, float* row, float& scale_r) {
                const float* f_row = s_h + static_cast<size_t>(r) * static_cast<size_t>(DK);
                if (is_slow) {
                    for (int c = 0; c < DK; ++c) row[c] = f_row[c];
                    scale_r = 1.0f;
                    return;
                }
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
                for (int c = 0; c < DK; ++c) {
                    const float v = std::isfinite(f_row[c]) ? f_row[c] : 0.0f;
                    const float qf = std::rint(v * inv_scale);
                    const float qc_i = std::clamp(qf, -static_cast<float>(kBsInt16MaxMag),
                                                  static_cast<float>(kBsInt16MaxMag));
                    row[c] = static_cast<float>(static_cast<int16_t>(static_cast<int>(qc_i)));
                }
                scale_r = std::ldexp(1.0f, static_cast<int>(exp2_val) - kBsInt16Bias);
            };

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
                        float row[kGdpDk];
                        float scale_r = 1.0f;
                        load_row(r, row, scale_r);
                        float p_q = 0.0f;
                        for (int c = 0; c < DK; ++c) p_q = std::fma(row[c], qc[c], p_q);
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

            // Normal (ro_ghost == false) path.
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
                float sq_row[kGdpDk]{};
                float scale_r = 1.0f;
                load_row(r, sq_row, scale_r);

                float delta_r[kMaxWySteps]{};
                for (int i = 0; i < N; ++i) {
                    const int ti = i / R, ui = i - ti * R;
                    const float* ki = k_ptr(ti, ui);
                    float dot = 0.0f;
                    for (int c = 0; c < DK; ++c) dot = std::fma(sq_row[c], ki[c], dot);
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
                    for (int c = 0; c < DK; ++c) p_q = std::fma(sq_row[c], qt[c], p_q);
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

// Independent pure-FP32 oracle (double accumulation, no quantization anywhere):
// chunkwise-WY recurrence on the exact FP32 state, readouts for all C tokens and
// the commit-row-only state flush for t_commit (d_row_draft_idx == nullptr -> all).
// Used to certify that slow heads never lose a bit to BS_INT16_POW2.
inline Status f2_wy_pure_fp32_oracle(
    const float* q_f32,
    const float* k_f32,
    const float* v_f32,
    const float* g_log_f32,
    const float* beta_f32,
    const float* ssm_state_in,     // [max_slot, DV*DK] head slice (read-only)
    float* ssm_state_out,          // same layout (may alias ssm_state_in)
    const int32_t* slot_ids,
    size_t ssm_slot_stride,
    const int32_t* d_row_draft_idx,
    float* out_f32,
    int B,
    int C,
    int n_heads = kGdpHeads,
    int DK = kGdpDk,
    int DV = kGdpDv,
    int R = kGdpRank) noexcept
{
    if (!q_f32 || !k_f32 || !v_f32 || !g_log_f32 || !beta_f32 || !ssm_state_in ||
        !ssm_state_out || !slot_ids || !out_f32) {
        return Status::NullPointer;
    }
    if (B <= 0 || C <= 0 || C > kMaxChunkC || n_heads <= 0 ||
        DK != kGdpDk || DV != kGdpDv || R != kGdpRank) {
        return Status::InvalidShape;
    }
    const int N = C * R;
    std::vector<double> g_cum(static_cast<size_t>(C), 0.0);
    std::vector<double> gamma(static_cast<size_t>(N), 0.0);
    std::vector<double> beta_v(static_cast<size_t>(N), 0.0);
    std::vector<double> L_tri(static_cast<size_t>(kWyTriElems), 0.0);
    std::vector<double> delta(static_cast<size_t>(N), 0.0);
    std::vector<double> srow(static_cast<size_t>(DK), 0.0);
    std::vector<double> ki(static_cast<size_t>(DK), 0.0);
    std::vector<double> kj(static_cast<size_t>(DK), 0.0);
    std::vector<double> qt(static_cast<size_t>(DK), 0.0);

    for (int b = 0; b < B; ++b) {
        const int slot = slot_ids[b];
        if (slot < 0) continue;
        int t_commit = -1;
        for (int t = 0; t < C; ++t) {
            const int d_idx = d_row_draft_idx ? d_row_draft_idx[b * C + t] : -1;
            if (d_idx < 0) t_commit = t;
        }
        for (int h = 0; h < n_heads; ++h) {
            auto k_ptr = [&](int t, int u) {
                return k_f32 + ((((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                                  static_cast<size_t>(h)) * static_cast<size_t>(R)) +
                                static_cast<size_t>(u)) * static_cast<size_t>(DK);
            };
            auto q_ptr = [&](int t) {
                return q_f32 + ((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                                static_cast<size_t>(h)) * static_cast<size_t>(DK);
            };
            auto v_val = [&](int t, int u, int r) {
                return v_f32[((((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                                 static_cast<size_t>(h)) * static_cast<size_t>(R)) +
                               static_cast<size_t>(u)) * static_cast<size_t>(DV) + static_cast<size_t>(r)];
            };
            double g_acc = 0.0;
            for (int t = 0; t < C; ++t) {
                const float gt = g_log_f32[static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                           static_cast<size_t>(h)];
                g_acc += std::min(std::isfinite(gt) ? static_cast<double>(gt) : 0.0, 0.0);
                g_cum[static_cast<size_t>(t)] = g_acc;
            }
            for (int i = 0; i < N; ++i) {
                const int t = i / R;
                const int u = i - t * R;
                gamma[static_cast<size_t>(i)] = std::exp(g_cum[static_cast<size_t>(t)]);
                const float bt = beta_f32[((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                            static_cast<size_t>(h)) * static_cast<size_t>(R)) +
                                          static_cast<size_t>(u)];
                beta_v[static_cast<size_t>(i)] = std::isfinite(bt) ? static_cast<double>(bt) : 0.0;
            }
            for (int i = 1; i < N; ++i) {
                const float* kip = k_ptr(i / R, i - (i / R) * R);
                for (int c = 0; c < DK; ++c) ki[static_cast<size_t>(c)] = kip[c];
                const double gi = g_cum[static_cast<size_t>(i / R)];
                const int tri_base = (i * (i - 1)) / 2;
                for (int j = 0; j < i; ++j) {
                    const float* kjp = k_ptr(j / R, j - (j / R) * R);
                    for (int c = 0; c < DK; ++c) kj[static_cast<size_t>(c)] = kjp[c];
                    double dot = 0.0;
                    for (int c = 0; c < DK; ++c) dot += ki[static_cast<size_t>(c)] * kj[static_cast<size_t>(c)];
                    L_tri[static_cast<size_t>(tri_base + j)] =
                        beta_v[static_cast<size_t>(i)] * std::exp(std::min(gi - g_cum[static_cast<size_t>(j / R)], 0.0)) * dot;
                }
            }
            const float* s_in = ssm_state_in + static_cast<size_t>(slot) * ssm_slot_stride +
                                static_cast<size_t>(h) * static_cast<size_t>(DV * DK);
            float* s_out = ssm_state_out + static_cast<size_t>(slot) * ssm_slot_stride +
                           static_cast<size_t>(h) * static_cast<size_t>(DV * DK);
            for (int r = 0; r < DV; ++r) {
                for (int c = 0; c < DK; ++c) srow[static_cast<size_t>(c)] = s_in[static_cast<size_t>(r) * DK + c];
                for (int i = 0; i < N; ++i) {
                    const int ti = i / R, ui = i - ti * R;
                    const float* kip = k_ptr(ti, ui);
                    for (int c = 0; c < DK; ++c) ki[static_cast<size_t>(c)] = kip[c];
                    double p = 0.0;
                    for (int c = 0; c < DK; ++c) p += srow[static_cast<size_t>(c)] * ki[static_cast<size_t>(c)];
                    delta[static_cast<size_t>(i)] =
                        beta_v[static_cast<size_t>(i)] * (static_cast<double>(v_val(ti, ui, r)) - gamma[static_cast<size_t>(i)] * p);
                }
                for (int i = 1; i < N; ++i) {
                    double sum = delta[static_cast<size_t>(i)];
                    const int tri_base = (i * (i - 1)) / 2;
                    for (int j = 0; j < i; ++j) sum -= L_tri[static_cast<size_t>(tri_base + j)] * delta[static_cast<size_t>(j)];
                    delta[static_cast<size_t>(i)] = sum;
                }
                for (int t = 0; t < C; ++t) {
                    const float* qtp = q_ptr(t);
                    for (int c = 0; c < DK; ++c) qt[static_cast<size_t>(c)] = qtp[c];
                    double p_q = 0.0;
                    for (int c = 0; c < DK; ++c) p_q += srow[static_cast<size_t>(c)] * qt[static_cast<size_t>(c)];
                    const double gt = g_cum[static_cast<size_t>(t)];
                    double o = std::exp(gt) * p_q;
                    const int n_t = (t + 1) * R;
                    for (int j = 0; j < n_t; ++j) {
                        const float* kjp = k_ptr(j / R, j - (j / R) * R);
                        for (int c = 0; c < DK; ++c) kj[static_cast<size_t>(c)] = kjp[c];
                        double dkq = 0.0;
                        for (int c = 0; c < DK; ++c) dkq += kj[static_cast<size_t>(c)] * qt[static_cast<size_t>(c)];
                        o += std::exp(std::min(gt - g_cum[static_cast<size_t>(j / R)], 0.0)) *
                             delta[static_cast<size_t>(j)] * dkq;
                    }
                    out_f32[(static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                             static_cast<size_t>(h)) * static_cast<size_t>(DV) + static_cast<size_t>(r)] = static_cast<float>(o);
                }
                if (t_commit >= 0) {
                    const double gc = g_cum[static_cast<size_t>(t_commit)];
                    const int n_c = (t_commit + 1) * R;
                    for (int c = 0; c < DK; ++c) {
                        double acc = std::exp(gc) * srow[static_cast<size_t>(c)];
                        for (int j = 0; j < n_c; ++j) {
                            const float* kjp = k_ptr(j / R, j - (j / R) * R);
                            acc += std::exp(std::min(gc - g_cum[static_cast<size_t>(j / R)], 0.0)) *
                                   delta[static_cast<size_t>(j)] * static_cast<double>(kjp[c]);
                        }
                        s_out[static_cast<size_t>(r) * DK + c] = static_cast<float>(acc);
                    }
                } else if (s_out != s_in) {
                    std::memcpy(s_out + static_cast<size_t>(r) * DK, s_in + static_cast<size_t>(r) * DK,
                                static_cast<size_t>(DK) * sizeof(float));
                }
            }
        }
    }
    return Status::Ok;
}

// ============================================================================
// Part C: F3 eligibility + CPU references
// ============================================================================
// LIVE F3 SITE (`run_block_multi`, nemochonk_engine.cu: `w150a_f3_wideres_pending_flag()`
// block): this is the MIXER-SIDE WideRes WR of FFN blocks (attn_conn write ->
// ffn_conn read into d_ffn_in_). Its legacy fallback is `wr_write_dual_read(...)`
// = `wide_res_write_and_dual_read_rmsnorm_fp24_kernel`, which NEVER applies
// Decensor. Decensor is applied exactly once per block by `emit_block_final_wr`
// at the block's FINAL WR (ffn_conn for FFN blocks, attn_conn for GDP-only
// blocks; W56B E7 fix) and by the attention-side WR lambda when it carries a
// next-block read. Therefore `dec.valid()` is NOT an incompatibility for F3:
// `w150a_gdp_f3_wideres_fp24_kernel` (write + RMSNorm read, no decensor) is the
// exact semantic twin of the fallback (W150-A header: "Exact CPU reference
// matching w150a_gdp_f3_wideres_fp24_kernel and
// wide_res_write_and_dual_read_rmsnorm_fp24_kernel"). The W150-A/W151-B
// `has_decensor -> WideResIncompatible` reject was a false reject (777 live
// fallbacks that then ran the equally decensor-free legacy kernel).
inline F3WiringDecision evaluate_f3_wideres_fp24_mixer_wr_eligibility(
    bool flag_on,
    bool wide_res_fp24,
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
    if (wr_tiled) {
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

// Decensor-fused F3 (w152a_gdp_f3_wideres_fp24_decensor_kernel): ONLY for WR
// sites whose legacy path applies Decensor (e.g. `emit_block_final_wr` with
// dec.valid()). Accepts exactly the W74 Track-4A geometry (H=3072, R=3, K in
// [1,4]). `dec_ptrs_ready` = dec.{directions, thresholds, layer_weight,
// mode_strength} != nullptr && 1 <= dec.rank <= 4. Everything that W151-B
// rejected (wr_tiled, !wide_res_fp24, bad shapes, missing ptrs) still fails
// closed with the identical reject reason.
inline F3WiringDecision evaluate_f3_wideres_fp24_decensor_eligibility(
    bool flag_on,
    bool wide_res_fp24,
    int M,
    int H,
    int num_res,
    int read_lim,
    bool wr_tiled,
    bool ptrs_ready,
    bool dec_valid,
    bool dec_ptrs_ready,
    int dec_rank) noexcept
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
    if (wr_tiled) {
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
    // Decensor fusion is only defined for the exact W74 geometry.
    if (H != kWideResTailH || num_res != kWideResTailStreams) {
        d.status = Status::InvalidShape;
        d.reject_reason = F3RejectReason::WideResIncompatible;
        return d;
    }
    if (!dec_valid || !dec_ptrs_ready || dec_rank < 1 || dec_rank > kDecensorMaxRank) {
        d.status = Status::NullPointer;
        d.reject_reason = F3RejectReason::MissingPtrs;
        return d;
    }
    d.eligible = true;
    d.status = Status::Ok;
    d.reject_reason = F3RejectReason::None;
    return d;
}

// Independent scalar ground truth for the F3 decensor fusion: the standalone
// 3-launch path (wide_res_write_f4_fp24 -> decensor_fp24 -> wide_res_read_rmsnorm)
// with every intermediate FP24 round-trip, and the F3 telemetry outputs.
inline Status f3_wideres_fp24_decensor_ref(
    uint16_t* streams_hi,
    uint8_t* streams_lo,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* decensor_dirs,
    const float* decensor_taus,
    const float* decensor_layer_w,
    const float* decensor_mode_s,
    int K,
    float threshold_scale,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    float* sum_sq_out,
    float* inv_rms_out,
    int M,
    int decensor_mode_stride = 0,
    int H = kWideResTailH,
    int num_res = kWideResTailStreams,
    float eps = 1e-6f) noexcept
{
    if (!streams_hi || !streams_lo || !write_logit || !retention_logit || !read_logit1 || !out1 ||
        !decensor_dirs || !decensor_taus || !decensor_layer_w || !decensor_mode_s) {
        return Status::NullPointer;
    }
    if (M <= 0 || H != kWideResTailH || num_res != kWideResTailStreams ||
        K < 1 || K > kDecensorMaxRank || !std::isfinite(eps) || eps < 0.0f ||
        !std::isfinite(max_forget) || !std::isfinite(threshold_scale)) {
        return Status::InvalidShape;
    }
    using w150a::fp32_to_fp24_rne_ref;
    using w150a::fp24_to_fp32_ref;
    using w150a::sigmoid_safe_ref;
    using w150a::sigmoid_neg_safe_ref;

    float ws[kF3MaxNumRes]{}, rets[kF3MaxNumRes]{}, r1s[kF3MaxNumRes]{};
    for (int s = 0; s < num_res; ++s) {
        ws[s] = 2.0f * sigmoid_safe_ref(write_logit[s]);
        rets[s] = 1.0f - max_forget * sigmoid_neg_safe_ref(retention_logit[s]);
        r1s[s] = sigmoid_safe_ref(read_logit1[s]);
    }
    constexpr float kInvR = 1.0f / static_cast<float>(kWideResTailStreams);

    for (int m = 0; m < M; ++m) {
        const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
        const size_t base_off = tok_off * static_cast<size_t>(num_res);
        // Per-row (mode_stride != 0) or scalar (mode_stride == 0) decensor mode strength.
        const float mode_s = decensor_mode_s[decensor_mode_stride ? m : 0];
        const float eff_strength = (K > 0) ? (mode_s * (*decensor_layer_w)) : 0.0f;
        const bool do_decensor = (eff_strength > 0.0f && K > 0);
        // 1. wide_res_write (exact FP24 pack per stream).
        for (int d = 0; d < H; ++d) {
            const float u = (update ? update[tok_off + static_cast<size_t>(d)] : 0.0f) +
                            (extra_update ? extra_update[tok_off + static_cast<size_t>(d)] : 0.0f);
            for (int s = 0; s < num_res; ++s) {
                const size_t off = base_off + static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d);
                const float oldv = fp24_to_fp32_ref(streams_hi[off], streams_lo[off]);
                const float upd = std::fma(oldv, rets[s], u * ws[s]);
                fp32_to_fp24_rne_ref(upd, streams_hi[off], streams_lo[off]);
            }
        }
        // 2. decensor_fp24: rank-K mean projection, threshold gate, subtract, re-pack.
        if (do_decensor) {
            std::vector<double> proj(static_cast<size_t>(K), 0.0);
            for (int d = 0; d < H; ++d) {
                double hmean = 0.0;
                for (int s = 0; s < num_res; ++s) {
                    const size_t off = base_off + static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d);
                    hmean += static_cast<double>(fp24_to_fp32_ref(streams_hi[off], streams_lo[off]));
                }
                hmean *= static_cast<double>(kInvR);
                for (int j = 0; j < K; ++j) {
                    proj[static_cast<size_t>(j)] += hmean * static_cast<double>(decensor_dirs[static_cast<size_t>(j) * static_cast<size_t>(H) + static_cast<size_t>(d)]);
                }
            }
            std::vector<float> coeff(static_cast<size_t>(K), 0.0f);
            bool any_active = false;
            for (int j = 0; j < K; ++j) {
                const float p = static_cast<float>(proj[static_cast<size_t>(j)]);
                const float excess = p - decensor_taus[j] * threshold_scale;
                const float c = (excess > 0.0f) ? (eff_strength * excess) : 0.0f;
                coeff[static_cast<size_t>(j)] = c;
                if (c > 0.0f) any_active = true;
            }
            if (any_active) {
                for (int d = 0; d < H; ++d) {
                    float delta = 0.0f;
                    for (int j = 0; j < K; ++j) {
                        const float c = coeff[static_cast<size_t>(j)];
                        if (c > 0.0f) delta += c * decensor_dirs[static_cast<size_t>(j) * static_cast<size_t>(H) + static_cast<size_t>(d)];
                    }
                    if (delta == 0.0f) continue;
                    for (int s = 0; s < num_res; ++s) {
                        const size_t off = base_off + static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d);
                        const float cur = fp24_to_fp32_ref(streams_hi[off], streams_lo[off]);
                        fp32_to_fp24_rne_ref(cur - delta, streams_hi[off], streams_lo[off]);
                    }
                }
            }
        }
        // 3. wide_res_read_rmsnorm (single read) + F3 telemetry.
        double sq = 0.0;
        std::vector<float> mix(static_cast<size_t>(H), 0.0f);
        for (int d = 0; d < H; ++d) {
            float a1 = 0.0f;
            for (int s = 0; s < num_res; ++s) {
                const size_t off = base_off + static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d);
                a1 = std::fma(r1s[s], fp24_to_fp32_ref(streams_hi[off], streams_lo[off]), a1);
            }
            mix[static_cast<size_t>(d)] = a1;
            sq += static_cast<double>(a1) * static_cast<double>(a1);
        }
        const float t1 = static_cast<float>(sq);
        const float inv1 = 1.0f / std::sqrt(t1 / static_cast<float>(H) + eps);
        if (sum_sq_out) sum_sq_out[m] = t1;
        if (inv_rms_out) inv_rms_out[m] = inv1;
        for (int d = 0; d < H; ++d) {
            out1[tok_off + static_cast<size_t>(d)] = mix[static_cast<size_t>(d)] * inv1 * (norm_w1 ? norm_w1[d] : 1.0f);
        }
    }
    return Status::Ok;
}

// ============================================================================
// Part D: device bodies (compiled for gfx1100 inside nemochonk_kernels.cu and
//         executed lane-by-lane on the CPU through tests/cpu_lanes.hpp).
// ============================================================================
#if defined(HF_W152A_DEVICE_CODE)


__device__ __forceinline__ bool w152a_isfinite(float v) noexcept {
#if defined(__HIPCC__) || defined(__CUDA_ARCH__) || defined(__CUDACC__)
    return isfinite(v) != 0;
#else
    return std::isfinite(v);
#endif
}

__device__ __forceinline__ float w152a_hw_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
    return v;
}

__device__ __forceinline__ float w152a_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
    return w152a_hw_sum(v);
}

__device__ __forceinline__ float w152a_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16, 32));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8, 32));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4, 32));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2, 32));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1, 32));
    return v;
}

// Exact body of w150a_gdp_wy_bs_int16_delta_slot_impl_kernel<RO_GHOST> (WAVE-150-A)
// with the WAVE-152-A slow-anchor-head FP32 path. Grid dim3(n_heads, B), 256 threads,
// static LDS 25,536 B (unchanged: slow heads never touch s_state / s_exp).
//
// `slow_head_mask`: optional [n_heads] bytes for THIS layer; byte != 0 marks a
// spectral-anchor (slow) head. CTA-uniform. nullptr => byte-identical to W150-A.
template <bool RO_GHOST>
__device__ __forceinline__ void f2_wy_bs_int16_delta_slot_body(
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
    int B,
    int C,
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
    [[maybe_unused]] __shared__ float s_red[8];          //     32 B (W150-A LDS layout contract, unused)
    __shared__ int8_t  s_exp[kGdpDv];                      //     64 B

    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (h >= n_heads || b >= B || C <= 0 || C > kMaxChunkC) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw   = lane >> 4;
    const int ln   = lane & 15;
    const int c0   = ln << 3;
    const int N    = C * kGdpRank;

    float* const s_h_f32 = ssm_state_slots +
        static_cast<size_t>(slot) * ssm_slot_stride +
        static_cast<size_t>(h) * static_cast<size_t>(kGdpDv * kGdpDk);
    float* const pre_h_f32 = (!RO_GHOST && pre_ssm_dst != nullptr)
        ? (pre_ssm_dst +
           static_cast<size_t>(slot) * pre_ssm_slot_stride +
           static_cast<size_t>(h) * static_cast<size_t>(kGdpDv * kGdpDk))
        : nullptr;

    // WAVE-152-A: CTA-uniform slow-anchor-head flag (exact FP32 state path).
    const bool is_slow = (slow_head_mask != nullptr) && (slow_head_mask[h] != 0u);

    // Phase 0: Load FP32 ssm_state[slot, h] directly -> BS_INT16_POW2 in LDS.
    // When !RO_GHOST && pre_h_f32 != nullptr, snapshot pre-mutation FP32 state first.
    // WAVE-152-A: slow heads skip the quantization entirely (no s_state / s_exp use),
    //             but still take the exact FP32 pre-state snapshot.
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
                if (w152a_isfinite(v)) local_max = fmaxf(local_max, fabsf(v));
            }
            const float row_max = w152a_warp_max(local_max);
            int8_t exp2_val = 0;
            float inv_scale = 0.0f;
            if (w152a_isfinite(row_max) && row_max > 0.0f) {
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
                const float v = w152a_isfinite(src[c]) ? src[c] : 0.0f;
                const float qf = rintf(v * inv_scale);
                const float qc = fminf(fmaxf(qf, -static_cast<float>(kBsInt16MaxMag)),
                                       static_cast<float>(kBsInt16MaxMag));
                dst[c] = static_cast<int16_t>(static_cast<int>(qc));
            }
        }
    }

    if constexpr (RO_GHOST) {
        __syncthreads();
        // Exact frozen-state Householder-R backward-adjoint readout per token t.
        // Zero writes to ssm_state_slots, pre_ssm_dst, delta_dv, or v4_m0_dv.
        float* const s_k_ghost = s_L_tri; // reuse 4,512 B for [R=3][DK=128] = 384 floats
        for (int t = 0; t < C; ++t) {
            const size_t q_off = (static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                  static_cast<size_t>(h)) * static_cast<size_t>(kGdpDk);
            if (tid < kGdpDk) {
                s_q_buf[tid] = q_f32[q_off + static_cast<size_t>(tid)];
            }
            for (int u = 0; u < kGdpRank; ++u) {
                if (tid < kGdpDk) {
                    const size_t k_off = ((((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                                            static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank)) +
                                          static_cast<size_t>(u)) * static_cast<size_t>(kGdpDk);
                    s_k_ghost[u * kGdpDk + tid] = k_f32[k_off + static_cast<size_t>(tid)];
                }
            }
            if (tid < kGdpRank) {
                const float bt = beta_f32[((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                                           static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank) +
                                          static_cast<size_t>(tid)];
                s_beta[tid] = w152a_isfinite(bt) ? bt : 0.0f;
            }
            if (tid == 0) {
                float gv = g_log_f32[static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads) +
                                     static_cast<size_t>(h)];
                if (!w152a_isfinite(gv)) gv = 0.0f;
                s_g_cum[0] = expf(fminf(gv, 0.0f));
            }
            __syncthreads();

            if (warp == 0) {
                const int c4 = lane << 2;
                float4 qc = *reinterpret_cast<const float4*>(s_q_buf + c4);
                for (int u = kGdpRank - 1; u >= 0; --u) {
                    // Read beta[u] BEFORE the wave-wide shuffle reduction: the reduction ends in a
                    // wave barrier, so lane 0's store below can never overlap another lane's read
                    // (identical values to the W151-B lockstep form; makes the body deterministic
                    // under tests/cpu_lanes.hpp's random per-lane scheduler).
                    const float bu = s_beta[u];
                    const float4 ku = *reinterpret_cast<const float4*>(s_k_ghost + u * kGdpDk + c4);
                    const float dot = w152a_warp_sum(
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
                // WAVE-152-A: slow heads read the exact FP32 state (scale 1.0f),
                //             fast heads decode BS_INT16_POW2 from LDS.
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
                p_q = w152a_hw_sum(p_q) * scale_r;
                if (ln == 0) {
                    float o = ge * p_q;
                    for (int u = 0; u < kGdpRank; ++u) {
                        const size_t v_off = ((((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                                                static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank)) +
                                              static_cast<size_t>(u)) * static_cast<size_t>(kGdpDv) +
                                             static_cast<size_t>(r);
                        o = fmaf(s_beta[u], v_f32[v_off], o);
                    }
                    out_f32[((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                             static_cast<size_t>(h)) * static_cast<size_t>(kGdpDv) +
                            static_cast<size_t>(r)] = o;
                }
            }
            __syncthreads();
        }
        return;
    }

    // Phase 1: Prefix-sum log-decays g_t <= 0 and flatten gamma_init / beta.
    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < C; ++t) {
            float gt = g_log_f32[(static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                                 static_cast<size_t>(h)];
            if (!w152a_isfinite(gt)) gt = 0.0f;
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
        const float bt = beta_f32[((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                                   static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank) +
                                  static_cast<size_t>(u)];
        s_beta[tid] = w152a_isfinite(bt) ? bt : 0.0f;
    }
    __syncthreads();

    // Determine last committed row index t_commit in [0..C-1] (or -1 if none).
    int t_commit = -1;
    for (int t = 0; t < C; ++t) {
        const int d_idx = (d_row_draft_idx != nullptr) ? d_row_draft_idx[b * C + t] : -1;
        if (d_idx < 0) t_commit = t;
    }
    const bool want_m0 = (C > 1) && (v4_m0_dv != nullptr) && (b < v4_m0_max_drafts);

    // Phase 2: Build strictly lower-triangular WY matrix L[i,j].
    for (int i = 1; i < N; ++i) {
        const int ti = i / kGdpRank;
        const int ui = i - ti * kGdpRank;
        const float* ki_ptr = k_f32 + ((((static_cast<size_t>(b * C + ti) * static_cast<size_t>(n_heads)) +
                                         static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank)) +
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
            const float* kj_ptr = k_f32 + ((((static_cast<size_t>(b * C + tj) * static_cast<size_t>(n_heads)) +
                                             static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank)) +
                                           static_cast<size_t>(uj)) * static_cast<size_t>(kGdpDk);
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int c = (lane << 2) + d;
                dot = fmaf(s_k_buf[c], kj_ptr[c], dot);
            }
            dot = w152a_warp_sum(dot);
            if (lane == 0) {
                const float coc = expf(fminf(gi - s_g_cum[tj], 0.0f));
                s_L_tri[tri_base + j] = bi * coc * dot;
            }
        }
        __syncthreads();
    }

    // Phase 3: Process DV = 64 rows in 4 tiles of kWyDvTile = 16 rows.
    for (int r_base = 0; r_base < kGdpDv; r_base += kWyDvTile) {
        const int dr = warp * 2 + hw;
        const int r  = r_base + dr;
        // WAVE-152-A: slow heads use scale 1.0f and never read s_exp / s_state.
        float scale_r = 1.0f;
        if (!is_slow) scale_r = ldexpf(1.0f, static_cast<int>(s_exp[r]) - kBsInt16Bias);

        // 3a: RHS[i, dr] = beta_i * (v_i[r] - gamma_init[i] * (S_0[r] . k_i))
        for (int i = 0; i < N; ++i) {
            const int ti = i / kGdpRank;
            const int ui = i - ti * kGdpRank;
            const float* ki_ptr = k_f32 + ((((static_cast<size_t>(b * C + ti) * static_cast<size_t>(n_heads)) +
                                             static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank)) +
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
            dot = w152a_hw_sum(dot) * scale_r;
            if (ln == 0) {
                const float vir = v_f32[((((static_cast<size_t>(b * C + ti) * static_cast<size_t>(n_heads)) +
                                           static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank)) +
                                         static_cast<size_t>(ui)) * static_cast<size_t>(kGdpDv) +
                                        static_cast<size_t>(r)];
                s_delta[dr * N + i] = s_beta[i] * (vir - s_gamma[i] * dot);
            }
            __syncthreads();
        }

        // 3b: Exact FP32 forward substitution (I + L) * delta = RHS.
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
                for (int t = 0; t < C; ++t) {
                    const int d_idx = d_row_draft_idx[b * C + t];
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

        // 3c: Token readouts o_t[r] for t = 0..C-1.
        for (int t = 0; t < C; ++t) {
            const float* qt_ptr = q_f32 + ((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                                           static_cast<size_t>(h)) * static_cast<size_t>(kGdpDk);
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
            p_q = w152a_hw_sum(p_q) * scale_r;
            if (ln == 0) {
                s_k_buf[kMaxWySteps + dr] = p_q;
            }

            const int n_t = (t + 1) * kGdpRank;
            for (int j = warp; j < n_t; j += 8) {
                const int tj = j / kGdpRank;
                const int uj = j - tj * kGdpRank;
                const float* kj_ptr = k_f32 + ((((static_cast<size_t>(b * C + tj) * static_cast<size_t>(n_heads)) +
                                                 static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank)) +
                                               static_cast<size_t>(uj)) * static_cast<size_t>(kGdpDk);
                float dkq = 0.0f;
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const int c = (lane << 2) + d;
                    dkq = fmaf(kj_ptr[c], s_q_buf[c], dkq);
                }
                dkq = w152a_warp_sum(dkq);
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
                out_f32[((static_cast<size_t>(b * C + t) * static_cast<size_t>(n_heads)) +
                         static_cast<size_t>(h)) * static_cast<size_t>(kGdpDv) +
                        static_cast<size_t>(r_base + tid)] = o;
            }
            __syncthreads();
        }

        // 3d: Exact commit-row-only FP32 state update (zero quantization drift on rollback!).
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
                const float* kj_ptr = k_f32 + ((((static_cast<size_t>(b * C + tj) * static_cast<size_t>(n_heads)) +
                                                 static_cast<size_t>(h)) * static_cast<size_t>(kGdpRank)) +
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

// Fused F3 WideRes-FP24 write + exact W74 Track-4A decensor (rank-K mean
// projection, threshold gate, conditional FP24 re-pack) + single RMSNorm read
// + F3 sum_sq / inv_rms handoff. Verbatim arithmetic and reduction order of
// w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<HAS_OUT1, false, 4>
// (H=3072, R=3, K<=4) -> 0 ULP against the live decensor kernel.
template <bool HAS_OUT1>
__device__ __forceinline__ void f3_wideres_fp24_decensor_row(
    uint16_t* __restrict__ streams_hi,
    uint8_t* __restrict__ streams_lo,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ decensor_dirs,
    const float* __restrict__ decensor_taus,
    const float* __restrict__ decensor_layer_w,
    const float* __restrict__ decensor_mode_s,
    int K,
    float threshold_scale,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    float* __restrict__ sum_sq_out,
    float* __restrict__ inv_rms_out,
    int m,
    float eps,
    int decensor_mode_stride)
{
    constexpr int R = 3, IT = 3, H = kWideResTailH, MAX_K = kDecensorMaxRank;
    constexpr float kInvR = 1.0f / static_cast<float>(R);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_w[R];
    __shared__ float s_ret[R];
    __shared__ float s_r1[R];
    __shared__ float s_warp[8][MAX_K];
    __shared__ float s_coeff[MAX_K];
    __shared__ int s_any_active;
    __shared__ float s_red1[8];

    if (tid < R) {
        s_w[tid] = 2.0f * w74_fused::sigmoid_safe(write_logit[tid]);
        s_ret[tid] = 1.0f - max_forget * w74_fused::sigmoid_neg_safe(retention_logit[tid]);
        if constexpr (HAS_OUT1) s_r1[tid] = w74_fused::sigmoid_safe(read_logit1[tid]);
    }
    __syncthreads();

    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    const size_t base_off = static_cast<size_t>(m) * static_cast<size_t>(R) * static_cast<size_t>(H);
    uint16_t* hi_base = w74_fused::scalar_ptr(streams_hi + base_off);
    uint8_t* lo_base = w74_fused::scalar_ptr(streams_lo + base_off);
    const float* dirs_base = w74_fused::scalar_ptr(decensor_dirs);

    const float mode_s = decensor_mode_s[decensor_mode_stride ? m : 0];
    const float eff_strength = (K > 0) ? (mode_s * (*decensor_layer_w)) : 0.0f;
    const bool do_decensor = (eff_strength > 0.0f && K > 0);

    float partial[MAX_K];
    #pragma unroll
    for (int j = 0; j < MAX_K; ++j) partial[j] = 0.0f;

    // 1. wide_res_write + exact FP24 pack/store/unpack round-trip (+ rank-K mean projection).
    for (int it = 0; it < IT; ++it) {
        const int d4 = (tid + it * 256) << 2;
        float4 u = update ? *reinterpret_cast<const float4*>(update + tok_off + d4)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (extra_update) {
            const float4 eu = *reinterpret_cast<const float4*>(extra_update + tok_off + d4);
            u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
        }
        float4 h = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int s = 0; s < R; ++s) {
            const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d4);
            const float4 oldv = w74_fused::load4(hi_base + off, lo_base + off);
            const float4 upd = make_float4(
                fmaf(oldv.x, s_ret[s], u.x * s_w[s]),
                fmaf(oldv.y, s_ret[s], u.y * s_w[s]),
                fmaf(oldv.z, s_ret[s], u.z * s_w[s]),
                fmaf(oldv.w, s_ret[s], u.w * s_w[s]));
            const float4 rv = w74_fused::pack_store_unpack4(hi_base + off, lo_base + off, upd);
            h.x += rv.x; h.y += rv.y; h.z += rv.z; h.w += rv.w;
        }
        if (do_decensor) {
            h.x *= kInvR; h.y *= kInvR; h.z *= kInvR; h.w *= kInvR;
            for (int j = 0; j < K; ++j) {
                const float4 d4v = *reinterpret_cast<const float4*>(
                    dirs_base + static_cast<size_t>(j) * static_cast<size_t>(H) + static_cast<size_t>(d4));
                partial[j] += h.x * d4v.x + h.y * d4v.y + h.z * d4v.z + h.w * d4v.w;
            }
        }
    }

    // 2. decensor threshold gate + conditional subtraction + exact FP24 re-pack/store
    if (do_decensor) {
        for (int j = 0; j < K; ++j) {
            const float v = w74_fused::warp_reduce_sum(partial[j]);
            if (lane == 0) s_warp[warp][j] = v;
        }
        __syncthreads();
        if (tid == 0) {
            int any_active = 0;
            for (int j = 0; j < K; ++j) {
                float p = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) p += s_warp[w][j];
                const float excess = p - decensor_taus[j] * threshold_scale;
                const float c = (excess > 0.0f) ? (eff_strength * excess) : 0.0f;
                s_coeff[j] = c;
                if (c > 0.0f) any_active = 1;
            }
            s_any_active = any_active;
        }
        __syncthreads();
        if (s_any_active) {
            for (int it = 0; it < IT; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 delta = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int j = 0; j < K; ++j) {
                    const float c = s_coeff[j];
                    if (c > 0.0f) {
                        const float4 d4v = *reinterpret_cast<const float4*>(
                            dirs_base + static_cast<size_t>(j) * static_cast<size_t>(H) + static_cast<size_t>(d4));
                        delta.x += c * d4v.x;
                        delta.y += c * d4v.y;
                        delta.z += c * d4v.z;
                        delta.w += c * d4v.w;
                    }
                }
                if (delta.x == 0.0f && delta.y == 0.0f && delta.z == 0.0f && delta.w == 0.0f) continue;
                #pragma unroll
                for (int s = 0; s < R; ++s) {
                    const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d4);
                    const float4 cur = w74_fused::load4(hi_base + off, lo_base + off);
                    const float4 sub = make_float4(
                        cur.x - delta.x, cur.y - delta.y, cur.z - delta.z, cur.w - delta.w);
                    (void)w74_fused::pack_store_fp24x4(hi_base + off, lo_base + off, sub);
                }
            }
        }
    }

    if constexpr (!HAS_OUT1) {
        return;
    }

    // 3. trailing RMSNorm read directly from exact post-decensor FP24-round-tripped lines
    float4 mix1[IT];
    float sq1 = 0.0f;
    #pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d4 = (tid + it * 256) << 2;
        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int s = 0; s < R; ++s) {
            const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d4);
            const float4 sv = w74_fused::load4(hi_base + off, lo_base + off);
            const float r1 = s_r1[s];
            a1.x = fmaf(r1, sv.x, a1.x);
            a1.y = fmaf(r1, sv.y, a1.y);
            a1.z = fmaf(r1, sv.z, a1.z);
            a1.w = fmaf(r1, sv.w, a1.w);
        }
        mix1[it] = a1;
        sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
    }

    sq1 = w74_fused::warp_reduce_sum(sq1);
    if (lane == 0) s_red1[warp] = sq1;
    __syncthreads();
    if (warp == 0) {
        const float t1 = w74_fused::warp_reduce_sum((lane < 8) ? s_red1[lane] : 0.0f);
        if (lane == 0) {
            const float inv1 = rsqrtf(t1 / static_cast<float>(H) + eps);
            s_red1[0] = inv1;
            if (sum_sq_out != nullptr) sum_sq_out[m] = t1;
            if (inv_rms_out != nullptr) inv_rms_out[m] = inv1;
        }
    }
    __syncthreads();

    const float inv1 = s_red1[0];
    float* dst1 = out1 + tok_off;
    #pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d4 = (tid + it * 256) << 2;
        const float4 nw1 = norm_w1 ? *reinterpret_cast<const float4*>(norm_w1 + d4)
                                   : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        *reinterpret_cast<float4*>(dst1 + d4) = make_float4(
            mix1[it].x * inv1 * nw1.x, mix1[it].y * inv1 * nw1.y,
            mix1[it].z * inv1 * nw1.z, mix1[it].w * inv1 * nw1.w);
    }
}

#endif // HF_W152A_DEVICE_CODE

// ============================================================================
// Part E: HIP launchers (defined in nemochonk_kernels.cu, namespace hf::nemochonk::w152a)
// ============================================================================
#if defined(__HIPCC__) || defined(NEFON_USE_HIP)
// w150a_gdp_wy_bs_int16_delta_slot_impl_kernel<RO_GHOST> + slow_head_mask.
Status launch_gdp_wy_bs_int16_delta_ghost_slot_slowmask(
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
    const uint8_t* d_slow_head_mask,
    cudaStream_t stream) noexcept;

// w152a_gdp_f3_wideres_fp24_decensor_kernel<HAS_OUT1> (H=3072, R=3, K<=4).
Status launch_gdp_f3_wideres_fp24_decensor(
    uint16_t* d_streams_hi,
    uint8_t* d_streams_lo,
    const float* d_update,
    const float* d_extra_update,
    const float* d_write_logit,
    const float* d_retention_logit,
    float max_forget,
    const float* d_decensor_dirs,
    const float* d_decensor_taus,
    const float* d_decensor_layer_w,
    const float* d_decensor_mode_s,
    int decensor_rank,
    float threshold_scale,
    const float* d_read_logit1,
    const float* d_norm_w1,
    float* d_out1,
    float* d_sum_sq_out,
    float* d_inv_rms_out,
    int M,
    int H,
    int num_res,
    float eps,
    const int32_t* d_early_stop,
    cudaStream_t stream,
    int decensor_mode_stride = 0) noexcept;
#endif

} // namespace w152a
} // namespace nemochonk
} // namespace hf
