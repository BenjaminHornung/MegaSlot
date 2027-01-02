#pragma once

// ============================================================================
// WAVE-145-C: N96-H45A / N97-H49A Chunkwise-WY GDP-H3 BLOCK_SCALED_INT16_POW2
//             LDS Reference + F3 Fused (O_proj_post + Gate + Residual + sum_sq)
//
// Pure C++20 header (zero CUDA/HIP dependencies, no <regex>) shared by:
//   - nefon/include/nemochonk_kernels.cuh
//   - nefon/csrc/nemochonk/nemochonk_kernels.cu
//   - nefon/tests/test_w145_c_wy_gdp_lds_and_f3_cpu.cpp
//
// Strict opt-in flags (ALL default "0" in settings_registry.hpp):
//   - NEFON_B4_GDP_WY_BS_INT16_LDS        (F2: BLOCK_SCALED_INT16_POW2 WY LDS)
//   - NEFON_B4_GDP_F3_FUSED_OUT_RES_SUMSQ (F3: fused gate+res+RMSNorm sum_sq)
//
// Namespace rule: all symbols live strictly under hf::nemochonk::w145c.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w145c {

// ---- Audited Core v7.5-S / N96-H45A / N97-H49A geometry constants ----
inline constexpr int    kGdpLayers          = 32;
inline constexpr int    kGdpHeads           = 24;   // V_H = 24
inline constexpr int    kGdpTotalHeads      = kGdpLayers * kGdpHeads; // 768
inline constexpr int    kGdpSlowHeads       = 79;   // HET_FP32_SLOW79 safe mode
inline constexpr int    kGdpDk              = 128;
inline constexpr int    kGdpDv              = 64;
inline constexpr int    kGdpRank            = 3;    // H = 3 Householder updates/token
inline constexpr int    kHiddenH            = 3072;
inline constexpr int    kMaxChunkC          = 16;
inline constexpr int    kMaxWySteps         = kMaxChunkC * kGdpRank; // 48
inline constexpr int    kWyTriElems         = (kMaxWySteps * (kMaxWySteps - 1)) / 2; // 1128
inline constexpr int    kWyDvTile           = 16;
inline constexpr int    kF3MaxBatchM        = 16;

// BLOCK_SCALED_INT16_POW2 exponent encoding:
//   scale     = ldexpf(1.0f, exp2 - 14)
//   inv_scale = ldexpf(1.0f, 14 - exp2)
// Clamping exp2 to [-112, 127] guarantees BOTH scale and inv_scale are finite
// normal IEEE-754 binary32 values (scale in [2^-126, 2^113], inv_scale in [2^-113, 2^126]).
inline constexpr int    kBsInt16Bias        = 14;
inline constexpr int    kBsInt16MinExp      = -112;
inline constexpr int    kBsInt16MaxExp      = 127;
inline constexpr int    kBsInt16MaxMag      = 32767;

// Exact LDS footprint of w145c_gdp_h3_wy_bs_int16_lds_kernel (bytes).
inline constexpr size_t kWyLdsStateBytes    = static_cast<size_t>(kGdpDv) * kGdpDk * sizeof(int16_t); // 16,384
inline constexpr size_t kWyLdsExpBytes      = static_cast<size_t>(kGdpDv) * sizeof(int8_t);           // 64
inline constexpr size_t kWyLdsTriBytes      = static_cast<size_t>(kWyTriElems) * sizeof(float);       // 4,512
inline constexpr size_t kWyLdsDeltaBytes    = static_cast<size_t>(kWyDvTile) * kMaxWySteps * sizeof(float); // 3,072
inline constexpr size_t kWyLdsQBufBytes     = static_cast<size_t>(kGdpDk) * sizeof(float);            // 512
inline constexpr size_t kWyLdsKBufBytes     = static_cast<size_t>(kGdpDk) * sizeof(float);            // 512
inline constexpr size_t kWyLdsGCumBytes     = static_cast<size_t>(kMaxChunkC) * sizeof(float);        // 64
inline constexpr size_t kWyLdsGammaBytes    = static_cast<size_t>(kMaxWySteps) * sizeof(float);       // 192
inline constexpr size_t kWyLdsBetaBytes     = static_cast<size_t>(kMaxWySteps) * sizeof(float);       // 192
inline constexpr size_t kWyLdsRedBytes      = 8u * sizeof(float);                                     // 32
inline constexpr size_t kWyLdsTotalBytes    =
    kWyLdsStateBytes + kWyLdsExpBytes + kWyLdsTriBytes + kWyLdsDeltaBytes +
    kWyLdsQBufBytes + kWyLdsKBufBytes + kWyLdsGCumBytes + kWyLdsGammaBytes +
    kWyLdsBetaBytes + kWyLdsRedBytes; // 25,536 B
inline constexpr size_t kWyLdsTargetCap     = 25920u; // N97-H49A audited ceiling
inline constexpr size_t kWyLdsTwoCtaCap     = 28672u; // 2 CTAs/CU in 64 KiB LDS w/ headroom

static_assert(kGdpTotalHeads == 768, "Core v7.5-S total GDP heads must be 768");
static_assert(kMaxWySteps == 48, "N = C * R must be 48");
static_assert(kWyTriElems == 1128, "Strictly lower triangle of 48x48 must be 1128");
static_assert(kWyLdsTotalBytes == 25536u, "Exact WY LDS footprint check");
static_assert(kWyLdsTotalBytes <= kWyLdsTargetCap, "Must fit within N97-H49A 25,920 B LDS ceiling");
static_assert(kWyLdsTotalBytes * 2u <= 65536u, "Must fit 2 CTAs/CU in gfx1100 64 KiB LDS");

// ---- Status codes (fail-closed validation) ----
enum class Status : int {
    Ok              = 0,
    NullPointer     = 1,
    InvalidShape    = 2,
    InvalidParam    = 3,
    NonFiniteInput  = 4,
};

inline const char* status_name(Status s) noexcept {
    switch (s) {
        case Status::Ok:             return "Ok";
        case Status::NullPointer:    return "NullPointer";
        case Status::InvalidShape:   return "InvalidShape";
        case Status::InvalidParam:   return "InvalidParam";
        case Status::NonFiniteInput: return "NonFiniteInput";
    }
    return "Unknown";
}

// Strictly lower-triangular row-major index for 0 <= j < i.
constexpr int wy_tri_index(int i, int j) noexcept {
    return (i * (i - 1)) / 2 + j;
}

// ---- Pillar 1: BLOCK_SCALED_INT16_POW2 row representation ----
// Pure power-of-two per-row scaling: no division on encode or decode (frexpf/ldexpf only).
struct BlockScaledInt16StateRow {
    int8_t  exp2 = 0;                 // scale = ldexpf(1.0f, exp2 - 14)
    int16_t q[kGdpDk] = {};           // quantized mantissas in [-32767, 32767]

    float scale() const noexcept {
        return std::ldexp(1.0f, static_cast<int>(exp2) - kBsInt16Bias);
    }

    // Encodes `len` floats (len <= kGdpDk) using exact pow2 scaling.
    // Returns Status::NonFiniteInput and zeros the row if any input is NaN/Inf.
    Status encode(const float* src, int len = kGdpDk) noexcept {
        if (!src) return Status::NullPointer;
        if (len <= 0 || len > kGdpDk) return Status::InvalidShape;
        float row_max = 0.0f;
        for (int c = 0; c < len; ++c) {
            const float v = src[c];
            if (!std::isfinite(v)) {
                exp2 = 0;
                std::memset(q, 0, sizeof(q));
                return Status::NonFiniteInput;
            }
            row_max = std::max(row_max, std::fabs(v));
        }
        if (row_max == 0.0f) {
            exp2 = 0;
            std::memset(q, 0, sizeof(q));
            return Status::Ok;
        }
        int e_frexp = 0;
        (void)std::frexp(row_max, &e_frexp); // row_max = m * 2^e_frexp, m in [0.5, 1)
        int e = e_frexp - 1;                 // scale = 2^(e_frexp - 15) => max|q| in [16384, 32767]
        e = std::clamp(e, kBsInt16MinExp, kBsInt16MaxExp);
        exp2 = static_cast<int8_t>(e);
        const float inv_scale = std::ldexp(1.0f, kBsInt16Bias - e);
        for (int c = 0; c < len; ++c) {
            const float qf = std::nearbyint(src[c] * inv_scale);
            const float qc = std::clamp(qf, -static_cast<float>(kBsInt16MaxMag),
                                        static_cast<float>(kBsInt16MaxMag));
            q[c] = static_cast<int16_t>(static_cast<int>(qc));
        }
        for (int c = len; c < kGdpDk; ++c) {
            q[c] = 0;
        }
        return Status::Ok;
    }

    // Decodes `len` floats into dst using pure power-of-two multiplication (ldexpf).
    void decode(float* dst, int len = kGdpDk) const noexcept {
        if (!dst || len <= 0 || len > kGdpDk) return;
        const float s = scale();
        for (int c = 0; c < len; ++c) {
            dst[c] = static_cast<float>(q[c]) * s;
        }
    }
};

// Exact pow2 encode/decode for raw pointers (used by batch state helpers).
inline Status bs_int16_encode_row(
    const float* src, int len, int16_t* q_dst, int8_t* exp2_dst) noexcept
{
    if (!src || !q_dst || !exp2_dst) return Status::NullPointer;
    if (len <= 0) return Status::InvalidShape;
    float row_max = 0.0f;
    for (int c = 0; c < len; ++c) {
        const float v = src[c];
        if (!std::isfinite(v)) {
            *exp2_dst = 0;
            for (int i = 0; i < len; ++i) q_dst[i] = 0;
            return Status::NonFiniteInput;
        }
        row_max = std::max(row_max, std::fabs(v));
    }
    if (row_max == 0.0f) {
        *exp2_dst = 0;
        for (int i = 0; i < len; ++i) q_dst[i] = 0;
        return Status::Ok;
    }
    int e_frexp = 0;
    (void)std::frexp(row_max, &e_frexp);
    const int e = std::clamp(e_frexp - 1, kBsInt16MinExp, kBsInt16MaxExp);
    *exp2_dst = static_cast<int8_t>(e);
    const float inv_scale = std::ldexp(1.0f, kBsInt16Bias - e);
    for (int c = 0; c < len; ++c) {
        const float qf = std::nearbyint(src[c] * inv_scale);
        const float qc = std::clamp(qf, -static_cast<float>(kBsInt16MaxMag),
                                    static_cast<float>(kBsInt16MaxMag));
        q_dst[c] = static_cast<int16_t>(static_cast<int>(qc));
    }
    return Status::Ok;
}

inline void bs_int16_decode_row(
    const int16_t* q_src, int8_t exp2_src, int len, float* dst) noexcept
{
    if (!q_src || !dst || len <= 0) return;
    const float s = std::ldexp(1.0f, static_cast<int>(exp2_src) - kBsInt16Bias);
    for (int c = 0; c < len; ++c) {
        dst[c] = static_cast<float>(q_src[c]) * s;
    }
}

// ---- Exact FP64 token-serial GDP-H3 reference (single head) ----
// Layouts:
//   q:     [C, DK]
//   k:     [C, R, DK]
//   v:     [C, R, DV]
//   g_log: [C]         (per-token log decay <= 0; exp(g_log[t]) in (0, 1])
//   beta:  [C, R]      (already sigmoided in (0, 1))
//   state: [DV, DK]    (updated in place)
//   out:   [C, DV]
inline Status gdp_h3_serial_fp64_ref(
    const double* q,
    const double* k,
    const double* v,
    const double* g_log,
    const double* beta,
    double* state,
    double* out,
    int C,
    int DK = kGdpDk,
    int DV = kGdpDv,
    int R = kGdpRank) noexcept
{
    if (!q || !k || !v || !g_log || !beta || !state || !out) return Status::NullPointer;
    if (C <= 0 || C > kMaxChunkC || DK <= 0 || DV <= 0 || R <= 0) return Status::InvalidShape;

    for (int t = 0; t < C; ++t) {
        const double gt = g_log[t];
        if (!std::isfinite(gt) || gt > 0.0) return Status::InvalidParam;
        const double decay = std::exp(gt);
        for (int r = 0; r < DV; ++r) {
            double* srow = state + static_cast<size_t>(r) * DK;
            for (int c = 0; c < DK; ++c) {
                srow[c] *= decay;
            }
        }
        for (int u = 0; u < R; ++u) {
            const double* ku = k + (static_cast<size_t>(t) * R + u) * DK;
            const double* vu = v + (static_cast<size_t>(t) * R + u) * DV;
            const double bu = beta[static_cast<size_t>(t) * R + u];
            if (!std::isfinite(bu)) return Status::NonFiniteInput;
            for (int r = 0; r < DV; ++r) {
                double* srow = state + static_cast<size_t>(r) * DK;
                double p = 0.0;
                for (int c = 0; c < DK; ++c) {
                    p += srow[c] * ku[c];
                }
                const double delta = bu * (vu[r] - p);
                for (int c = 0; c < DK; ++c) {
                    srow[c] += delta * ku[c];
                }
            }
        }
        const double* qt = q + static_cast<size_t>(t) * DK;
        double* ot = out + static_cast<size_t>(t) * DV;
        for (int r = 0; r < DV; ++r) {
            const double* srow = state + static_cast<size_t>(r) * DK;
            double acc = 0.0;
            for (int c = 0; c < DK; ++c) {
                acc += srow[c] * qt[c];
            }
            ot[r] = acc;
        }
    }
    return Status::Ok;
}

// ---- Exact FP64 Chunkwise-WY GDP-H3 reference (single head) ----
// Matches the exact algorithm executed by w145c_gdp_h3_wy_bs_int16_lds_kernel:
//   1. Cumulative log-decay G_t = sum_{j<=t} g_log[j], causal cocycle gamma_{i,j} = exp(min(G(i)-G(j), 0)).
//   2. Strictly lower-triangular L[i,j] = beta_i * gamma_{i,j} * (k_i . k_j), j < i.
//   3. RHS[i,r] = beta_i * (v_i[r] - exp(G(i)) * (S_0[r] . k_i)).
//   4. Forward substitution (I + L) * delta = RHS  <=>  delta = T_wy * RHS.
//   5. Token readout o_t[r] = exp(G_t) * (S_0[r] . q_t) + sum_{j<(t+1)R} gamma_{t,j} * delta[j,r] * (k_j . q_t).
//   6. Chunk-end state S_C[r,c] = exp(G_{C-1}) * S_0[r,c] + sum_{j<N} gamma_{C-1,j} * delta[j,r] * k_j[c].
inline Status gdp_h3_chunkwise_wy_fp64_ref(
    const double* q,
    const double* k,
    const double* v,
    const double* g_log,
    const double* beta,
    double* state,
    double* out,
    int C,
    int DK = kGdpDk,
    int DV = kGdpDv,
    int R = kGdpRank)
{
    if (!q || !k || !v || !g_log || !beta || !state || !out) return Status::NullPointer;
    if (C <= 0 || C > kMaxChunkC || DK <= 0 || DV <= 0 || R <= 0) return Status::InvalidShape;

    const int N = C * R;
    std::vector<double> g_cum(static_cast<size_t>(C), 0.0);
    double g_acc = 0.0;
    for (int t = 0; t < C; ++t) {
        const double gt = g_log[t];
        if (!std::isfinite(gt) || gt > 0.0) return Status::InvalidParam;
        g_acc += gt;
        g_cum[static_cast<size_t>(t)] = g_acc;
    }

    std::vector<double> gamma_init(static_cast<size_t>(N), 0.0);
    std::vector<double> beta_flat(static_cast<size_t>(N), 0.0);
    for (int i = 0; i < N; ++i) {
        const int t = i / R;
        const int u = i % R;
        const double bi = beta[static_cast<size_t>(t) * R + u];
        if (!std::isfinite(bi)) return Status::NonFiniteInput;
        gamma_init[static_cast<size_t>(i)] = std::exp(g_cum[static_cast<size_t>(t)]);
        beta_flat[static_cast<size_t>(i)] = bi;
    }

    const size_t tri_n = static_cast<size_t>(N * (N - 1) / 2);
    std::vector<double> L_tri(tri_n, 0.0);
    for (int i = 1; i < N; ++i) {
        const double* ki = k + static_cast<size_t>(i) * DK;
        const double gi = g_cum[static_cast<size_t>(i / R)];
        for (int j = 0; j < i; ++j) {
            const double* kj = k + static_cast<size_t>(j) * DK;
            double dot = 0.0;
            for (int c = 0; c < DK; ++c) {
                dot += ki[c] * kj[c];
            }
            const double coc = std::exp(std::min(gi - g_cum[static_cast<size_t>(j / R)], 0.0));
            L_tri[static_cast<size_t>(wy_tri_index(i, j))] = beta_flat[static_cast<size_t>(i)] * coc * dot;
        }
    }

    std::vector<double> delta(static_cast<size_t>(N), 0.0);
    std::vector<double> kq(static_cast<size_t>(N), 0.0);
    const double gamma_end = std::exp(g_cum[static_cast<size_t>(C - 1)]);
    std::vector<double> gamma_end_step(static_cast<size_t>(N), 0.0);
    for (int j = 0; j < N; ++j) {
        gamma_end_step[static_cast<size_t>(j)] =
            std::exp(std::min(g_cum[static_cast<size_t>(C - 1)] - g_cum[static_cast<size_t>(j / R)], 0.0));
    }

    // Precompute k_j . q_t once per token t (stored lazily below).
    std::vector<std::vector<double>> kq_all(static_cast<size_t>(C));
    for (int t = 0; t < C; ++t) {
        const int n_t = (t + 1) * R;
        kq_all[static_cast<size_t>(t)].assign(static_cast<size_t>(n_t), 0.0);
        const double* qt = q + static_cast<size_t>(t) * DK;
        for (int j = 0; j < n_t; ++j) {
            const double* kj = k + static_cast<size_t>(j) * DK;
            double dot = 0.0;
            for (int c = 0; c < DK; ++c) {
                dot += kj[c] * qt[c];
            }
            kq_all[static_cast<size_t>(t)][static_cast<size_t>(j)] = dot;
        }
    }
    (void)kq;

    for (int r = 0; r < DV; ++r) {
        double* srow = state + static_cast<size_t>(r) * DK;
        // Build RHS
        for (int i = 0; i < N; ++i) {
            const double* ki = k + static_cast<size_t>(i) * DK;
            double p = 0.0;
            for (int c = 0; c < DK; ++c) {
                p += srow[c] * ki[c];
            }
            const double vir = v[static_cast<size_t>(i) * DV + r];
            delta[static_cast<size_t>(i)] =
                beta_flat[static_cast<size_t>(i)] * (vir - gamma_init[static_cast<size_t>(i)] * p);
        }
        // Forward substitution (I + L) * delta = RHS
        for (int i = 1; i < N; ++i) {
            double sum = delta[static_cast<size_t>(i)];
            for (int j = 0; j < i; ++j) {
                sum -= L_tri[static_cast<size_t>(wy_tri_index(i, j))] * delta[static_cast<size_t>(j)];
            }
            delta[static_cast<size_t>(i)] = sum;
        }
        // Token readouts
        for (int t = 0; t < C; ++t) {
            const double* qt = q + static_cast<size_t>(t) * DK;
            double p_q = 0.0;
            for (int c = 0; c < DK; ++c) {
                p_q += srow[c] * qt[c];
            }
            double o = std::exp(g_cum[static_cast<size_t>(t)]) * p_q;
            const int n_t = (t + 1) * R;
            for (int j = 0; j < n_t; ++j) {
                const double coc = std::exp(std::min(g_cum[static_cast<size_t>(t)] - g_cum[static_cast<size_t>(j / R)], 0.0));
                o += coc * delta[static_cast<size_t>(j)] * kq_all[static_cast<size_t>(t)][static_cast<size_t>(j)];
            }
            out[static_cast<size_t>(t) * DV + r] = o;
        }
        // Chunk-end state update
        for (int c = 0; c < DK; ++c) {
            double s_new = gamma_end * srow[c];
            for (int j = 0; j < N; ++j) {
                s_new += gamma_end_step[static_cast<size_t>(j)] * delta[static_cast<size_t>(j)] *
                         k[static_cast<size_t>(j) * DK + c];
            }
            srow[c] = s_new;
        }
    }
    return Status::Ok;
}

// ---- Exact FP32 Chunkwise-WY with BLOCK_SCALED_INT16_POW2 state (single head) ----
// Matches w145c_gdp_h3_wy_bs_int16_lds_kernel step-for-step, including HET_FP32_SLOW79 bypass.
inline Status gdp_h3_chunkwise_wy_bs_int16_ref(
    const float* q,
    const float* k,
    const float* v,
    const float* g_log,
    const float* beta,
    int16_t* state_q_i16,
    int8_t* state_exp2_i8,
    float* state_f32_slow,   // optional; used iff slow_head_fp32 == true
    bool slow_head_fp32,
    float* out,
    int C,
    int DK = kGdpDk,
    int DV = kGdpDv,
    int R = kGdpRank)
{
    if (!q || !k || !v || !g_log || !beta || !out) return Status::NullPointer;
    if (slow_head_fp32) {
        if (!state_f32_slow) return Status::NullPointer;
    } else {
        if (!state_q_i16 || !state_exp2_i8) return Status::NullPointer;
    }
    if (C <= 0 || C > kMaxChunkC || DK <= 0 || DV <= 0 || R <= 0) return Status::InvalidShape;

    const int N = C * R;
    std::vector<float> g_cum(static_cast<size_t>(C), 0.0f);
    float g_acc = 0.0f;
    for (int t = 0; t < C; ++t) {
        const float gt = g_log[t];
        if (!std::isfinite(gt) || gt > 0.0f) return Status::InvalidParam;
        g_acc += gt;
        g_cum[static_cast<size_t>(t)] = g_acc;
    }

    std::vector<float> gamma_init(static_cast<size_t>(N), 0.0f);
    std::vector<float> beta_flat(static_cast<size_t>(N), 0.0f);
    for (int i = 0; i < N; ++i) {
        const int t = i / R;
        const int u = i % R;
        const float bi = beta[static_cast<size_t>(t) * R + u];
        if (!std::isfinite(bi)) return Status::NonFiniteInput;
        gamma_init[static_cast<size_t>(i)] = std::exp(g_cum[static_cast<size_t>(t)]);
        beta_flat[static_cast<size_t>(i)] = bi;
    }

    std::vector<float> L_tri(static_cast<size_t>(N * (N - 1) / 2), 0.0f);
    for (int i = 1; i < N; ++i) {
        const float* ki = k + static_cast<size_t>(i) * DK;
        const float gi = g_cum[static_cast<size_t>(i / R)];
        for (int j = 0; j < i; ++j) {
            const float* kj = k + static_cast<size_t>(j) * DK;
            float dot = 0.0f;
            for (int c = 0; c < DK; ++c) dot = std::fma(ki[c], kj[c], dot);
            const float coc = std::exp(std::min(gi - g_cum[static_cast<size_t>(j / R)], 0.0f));
            L_tri[static_cast<size_t>(wy_tri_index(i, j))] = beta_flat[static_cast<size_t>(i)] * coc * dot;
        }
    }

    const float gamma_end = std::exp(g_cum[static_cast<size_t>(C - 1)]);
    std::vector<float> gamma_end_step(static_cast<size_t>(N), 0.0f);
    for (int j = 0; j < N; ++j) {
        gamma_end_step[static_cast<size_t>(j)] =
            std::exp(std::min(g_cum[static_cast<size_t>(C - 1)] - g_cum[static_cast<size_t>(j / R)], 0.0f));
    }

    std::vector<float> srow(static_cast<size_t>(DK), 0.0f);
    std::vector<float> delta(static_cast<size_t>(N), 0.0f);
    std::vector<float> kq(static_cast<size_t>(N), 0.0f);

    for (int r = 0; r < DV; ++r) {
        if (slow_head_fp32) {
            const float* src = state_f32_slow + static_cast<size_t>(r) * DK;
            for (int c = 0; c < DK; ++c) srow[static_cast<size_t>(c)] = src[c];
        } else {
            bs_int16_decode_row(state_q_i16 + static_cast<size_t>(r) * DK, state_exp2_i8[r], DK, srow.data());
        }

        for (int i = 0; i < N; ++i) {
            const float* ki = k + static_cast<size_t>(i) * DK;
            float p = 0.0f;
            for (int c = 0; c < DK; ++c) p = std::fma(srow[static_cast<size_t>(c)], ki[c], p);
            const float vir = v[static_cast<size_t>(i) * DV + r];
            delta[static_cast<size_t>(i)] =
                beta_flat[static_cast<size_t>(i)] * (vir - gamma_init[static_cast<size_t>(i)] * p);
        }
        for (int i = 1; i < N; ++i) {
            float sum = delta[static_cast<size_t>(i)];
            for (int j = 0; j < i; ++j) {
                sum = std::fma(-L_tri[static_cast<size_t>(wy_tri_index(i, j))], delta[static_cast<size_t>(j)], sum);
            }
            delta[static_cast<size_t>(i)] = sum;
        }
        for (int t = 0; t < C; ++t) {
            const float* qt = q + static_cast<size_t>(t) * DK;
            float p_q = 0.0f;
            for (int c = 0; c < DK; ++c) p_q = std::fma(srow[static_cast<size_t>(c)], qt[c], p_q);
            const int n_t = (t + 1) * R;
            for (int j = 0; j < n_t; ++j) {
                const float* kj = k + static_cast<size_t>(j) * DK;
                float dkq = 0.0f;
                for (int c = 0; c < DK; ++c) dkq = std::fma(kj[c], qt[c], dkq);
                kq[static_cast<size_t>(j)] = dkq;
            }
            float o = std::exp(g_cum[static_cast<size_t>(t)]) * p_q;
            for (int j = 0; j < n_t; ++j) {
                const float coc = std::exp(std::min(g_cum[static_cast<size_t>(t)] - g_cum[static_cast<size_t>(j / R)], 0.0f));
                o = std::fma(coc * delta[static_cast<size_t>(j)], kq[static_cast<size_t>(j)], o);
            }
            out[static_cast<size_t>(t) * DV + r] = o;
        }
        for (int c = 0; c < DK; ++c) {
            float s_new = gamma_end * srow[static_cast<size_t>(c)];
            for (int j = 0; j < N; ++j) {
                s_new = std::fma(gamma_end_step[static_cast<size_t>(j)] * delta[static_cast<size_t>(j)],
                                 k[static_cast<size_t>(j) * DK + c], s_new);
            }
            srow[static_cast<size_t>(c)] = s_new;
        }
        if (slow_head_fp32) {
            float* dst = state_f32_slow + static_cast<size_t>(r) * DK;
            for (int c = 0; c < DK; ++c) dst[c] = srow[static_cast<size_t>(c)];
        } else {
            const Status es = bs_int16_encode_row(
                srow.data(), DK, state_q_i16 + static_cast<size_t>(r) * DK, &state_exp2_i8[r]);
            if (es != Status::Ok) return es;
        }
    }
    return Status::Ok;
}

// ---- Pillar 2: F3 Fused O_proj_post + SiLU Gate + Residual + RMSNorm sum_sq ----
inline float silu_safe_ref(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return x / (1.0f + e);
    }
    const float e = std::exp(x);
    return x * (e / (1.0f + e));
}

// Computes for each token m in [0, M):
//   x_out[m, h]  = x_in[m, h] + silu(z_gate[m, h]) * o_proj[m, h]
//   sum_sq[m]    = sum_{h=0}^{H-1} x_out[m, h]^2
//   inv_rms[m]   = rsqrt(sum_sq[m] / H + eps)   (written if inv_rms_out != nullptr)
// Fail-closed on null pointers, invalid M/H/eps, or any NaN/Inf input/output.
inline Status f3_fused_gate_res_sumsq_ref(
    const float* o_proj,
    const float* z_gate,
    const float* x_in,
    float* x_out,
    float* sum_sq_out,
    float* inv_rms_out,
    int M,
    int H = kHiddenH,
    float eps = 1e-6f) noexcept
{
    if (!o_proj || !z_gate || !x_in || !x_out || !sum_sq_out) return Status::NullPointer;
    if (M <= 0 || M > kF3MaxBatchM || H <= 0) return Status::InvalidShape;
    if (!std::isfinite(eps) || eps < 0.0f) return Status::InvalidParam;

    const float inv_h = 1.0f / static_cast<float>(H);
    for (int m = 0; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * static_cast<size_t>(H);
        double sq = 0.0;
        for (int h = 0; h < H; ++h) {
            const float o = o_proj[base + h];
            const float z = z_gate[base + h];
            const float x = x_in[base + h];
            if (!std::isfinite(o) || !std::isfinite(z) || !std::isfinite(x)) {
                sum_sq_out[m] = std::numeric_limits<float>::quiet_NaN();
                if (inv_rms_out) inv_rms_out[m] = std::numeric_limits<float>::quiet_NaN();
                return Status::NonFiniteInput;
            }
            const float y = std::fma(silu_safe_ref(z), o, x);
            if (!std::isfinite(y)) {
                sum_sq_out[m] = std::numeric_limits<float>::quiet_NaN();
                if (inv_rms_out) inv_rms_out[m] = std::numeric_limits<float>::quiet_NaN();
                return Status::NonFiniteInput;
            }
            x_out[base + h] = y;
            const double yd = static_cast<double>(y);
            sq += yd * yd;
        }
        const float sq_f = static_cast<float>(sq);
        if (!std::isfinite(sq_f)) {
            sum_sq_out[m] = std::numeric_limits<float>::quiet_NaN();
            if (inv_rms_out) inv_rms_out[m] = std::numeric_limits<float>::quiet_NaN();
            return Status::NonFiniteInput;
        }
        sum_sq_out[m] = sq_f;
        if (inv_rms_out) {
            inv_rms_out[m] = 1.0f / std::sqrt(sq_f * inv_h + eps);
        }
    }
    return Status::Ok;
}

} // namespace w145c
} // namespace nemochonk
} // namespace hf
