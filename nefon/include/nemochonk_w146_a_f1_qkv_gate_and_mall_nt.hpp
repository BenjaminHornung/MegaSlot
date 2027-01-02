#pragma once

// ============================================================================
// WAVE-146-A: Live Wiring Support for W145-C F2/F3 + NEW F1 Col-Tiled
//             QKV+Gate + N101-H91C Non-Temporal Tier-2 MALL Guard
//
// Pure C++20 header (zero CUDA/HIP deps on host CPU tests, no <regex>).
// All symbols live strictly under hf::nemochonk::w146a.
//
// Strict opt-in flags (ALL default "0" in settings_registry.hpp):
//   - NEFON_B4_GDP_WY_BS_INT16_LDS        (W145-C F2 live wiring)
//   - NEFON_B4_GDP_F3_FUSED_OUT_RES_SUMSQ (W145-C F3 live wiring)
//   - NEFON_B4_GDP_F1_COLTILED_QKV_GATE   (NEW F1 col-tiled QKV+Gate+Decay+Beta)
//   - NEFON_B4_MALL_NT_TIER2_BYPASS       (N101-H91C NT Tier-2 MALL guard)
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__) || defined(NEFON_USE_HIP)
#include <cuda_runtime.h>
#endif

namespace hf {
namespace nemochonk {
namespace w146a {

// ---- Audited Core v7.5-S / N96-H45A / N101-H91C geometry constants ----
inline constexpr int    kGdpLayers          = 32;
inline constexpr int    kGdpHeads           = 24;   // V_H = 24
inline constexpr int    kGdpTotalHeads      = kGdpLayers * kGdpHeads; // 768
inline constexpr int    kGdpDk              = 128;
inline constexpr int    kGdpDv              = 64;
inline constexpr int    kGdpRank            = 3;
inline constexpr int    kHiddenH            = 3072;
inline constexpr int    kMaxBatchB          = 4;
inline constexpr int    kMaxChunkC          = 16;
inline constexpr int    kMaxBatchM          = 16;

inline constexpr int    kQDim               = kGdpHeads * kGdpDk;               // 3072
inline constexpr int    kKDim               = kGdpHeads * kGdpRank * kGdpDk;    // 9216
inline constexpr int    kVDim               = kGdpHeads * kGdpRank * kGdpDv;    // 4608
inline constexpr int    kZDim               = kGdpHeads * kGdpDv;               // 1536
inline constexpr int    kDecayDim           = kGdpHeads;                        // 24
inline constexpr int    kBetaDim            = kGdpHeads * kGdpRank;             // 72
inline constexpr int    kQkvDim             = kQDim + kKDim + kVDim;            // 16896
inline constexpr int    kF1TotalCols        = kQkvDim + kZDim + kDecayDim + kBetaDim; // 18528

// F1 Col-Tiled kernel geometry limits (gfx1100, 0/0 spills contract)
inline constexpr int    kF1BlockThreads     = 256; // 8 Wave32 warps
inline constexpr int    kF1ColsPerCta       = 8;   // 1 output col per Wave32 warp
inline constexpr int    kF1TileM            = 4;   // max tokens staged in LDS per CTA
inline constexpr int    kF1TileK            = 128; // K reduction chunk staged in LDS
inline constexpr size_t kF1LdsBytes         = static_cast<size_t>(kF1TileM) * kF1TileK * sizeof(float); // 2048 B
inline constexpr int    kF1MaxVgpr          = 104;
inline constexpr size_t kF1MaxLdsBytes      = 8192u;
static_assert(kF1LdsBytes <= kF1MaxLdsBytes, "F1 LDS must stay <= 8 KiB");

// BS_INT16_POW2 constants (mirrors w145c exact contract)
inline constexpr int    kBsInt16Bias        = 14;
inline constexpr int    kBsInt16MinExp      = -112;
inline constexpr int    kBsInt16MaxExp      = 127;
inline constexpr int    kBsInt16MaxMag      = 32767;

// N101-H91C RX 7900 XTX MALL budget constants (MiB)
inline constexpr double kMallCapMiB                 = 96.00;
inline constexpr double kMallGdpH3StateMiB          = 48.00;
inline constexpr double kMallH45bMiB                = 18.00;
inline constexpr double kMallTier1Int4R64MiB        = 5.06;
inline constexpr double kMallTier2Int8R192MiB       = 27.56;
inline constexpr double kMallResidentNoBypassMiB    =
    kMallGdpH3StateMiB + kMallH45bMiB + kMallTier1Int4R64MiB + kMallTier2Int8R192MiB; // 98.62 MiB
inline constexpr double kMallResidentWithBypassMiB  =
    kMallGdpH3StateMiB + kMallH45bMiB + kMallTier1Int4R64MiB; // 71.06 MiB
static_assert(kMallResidentNoBypassMiB > kMallCapMiB, "Unbypassed working set exceeds 96 MiB MALL");
static_assert(kMallResidentWithBypassMiB <= kMallCapMiB, "Bypassed working set must fit <= 96 MiB MALL");

// ---- Status codes (fail-closed validation) ----
enum class Status : int {
    Ok                 = 0,
    NullPointer        = 1,
    InvalidShape       = 2,
    InvalidParam       = 3,
    RaggedBatch        = 4,
    NonFiniteInput     = 5,
    MallBudgetExceeded = 6,
    AliasConflict      = 7,
};

inline const char* status_name(Status s) noexcept {
    switch (s) {
        case Status::Ok:                 return "Ok";
        case Status::NullPointer:        return "NullPointer";
        case Status::InvalidShape:       return "InvalidShape";
        case Status::InvalidParam:       return "InvalidParam";
        case Status::RaggedBatch:        return "RaggedBatch";
        case Status::NonFiniteInput:     return "NonFiniteInput";
        case Status::MallBudgetExceeded: return "MallBudgetExceeded";
        case Status::AliasConflict:      return "AliasConflict";
    }
    return "Unknown";
}

// Exact BF16 (IEEE binary16-truncated-bfloat) -> FP32 bitcast conversion.
constexpr float bf16_to_f32(uint16_t u) noexcept {
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    return __builtin_bit_cast(float, bits);
}

constexpr uint16_t f32_to_bf16_trunc(float x) noexcept {
    const uint32_t bits = __builtin_bit_cast(uint32_t, x);
    return static_cast<uint16_t>(bits >> 16);
}

// ---- Pillar 1 (F2): Contiguous pack buffer layout (16-B aligned slices) ----
struct F2PackLayout {
    size_t off_q      = 0;
    size_t off_k      = 0;
    size_t off_v      = 0;
    size_t off_g_log  = 0;
    size_t off_beta   = 0;
    size_t total_f32  = 0;

    static constexpr size_t align4(size_t n) noexcept {
        return (n + 3u) & ~size_t(3u); // 4 floats = 16 B alignment
    }

    static constexpr F2PackLayout compute(int B, int C, int n_heads, int DK, int DV, int R) noexcept {
        F2PackLayout l{};
        if (B <= 0 || C <= 0 || n_heads <= 0 || DK <= 0 || DV <= 0 || R <= 0) return l;
        const size_t bc_h = static_cast<size_t>(B) * static_cast<size_t>(C) * static_cast<size_t>(n_heads);
        l.off_q     = 0;
        l.off_k     = l.off_q + align4(bc_h * static_cast<size_t>(DK));
        l.off_v     = l.off_k + align4(bc_h * static_cast<size_t>(R) * static_cast<size_t>(DK));
        l.off_g_log = l.off_v + align4(bc_h * static_cast<size_t>(R) * static_cast<size_t>(DV));
        l.off_beta  = l.off_g_log + align4(bc_h);
        l.total_f32 = l.off_beta + align4(bc_h * static_cast<size_t>(R));
        return l;
    }

    constexpr size_t total_bytes() const noexcept {
        return total_f32 * sizeof(float);
    }
};

inline constexpr float  kInvSqrtDk128       = 0.08838834764831845f; // 1.0f / sqrtf(128.0f), matches nemochonk_kernels.cu

// ---- Pillar 1 (F2): Per-flag live telemetry reject reasons ----
enum class F1RejectReason : uint8_t {
    None            = 0,
    FlagOff         = 1,
    NotBf16Dense    = 2,
    HasLora         = 3,
    SmallProjDone   = 4,
    ShapeMismatch   = 5,
    PtrsNotReady    = 6,
    EarlyStopActive = 7,
    LaunchError     = 8,
};

inline const char* f1_reject_name(F1RejectReason r) noexcept {
    switch (r) {
        case F1RejectReason::None:            return "none";
        case F1RejectReason::FlagOff:         return "flag_off";
        case F1RejectReason::NotBf16Dense:    return "not_bf16_dense";
        case F1RejectReason::HasLora:         return "has_lora";
        case F1RejectReason::SmallProjDone:   return "small_proj_done";
        case F1RejectReason::ShapeMismatch:   return "shape_mismatch";
        case F1RejectReason::PtrsNotReady:    return "ptrs_not_ready";
        case F1RejectReason::EarlyStopActive: return "early_stop_active";
        case F1RejectReason::LaunchError:     return "launch_error";
    }
    return "unknown";
}

enum class F2RejectReason : uint8_t {
    None                = 0,
    FlagOff             = 1,
    MissingPtrs         = 2,
    BadLayerOrdinal     = 3,
    BadGeometry         = 4,
    SaveSpecHist        = 5,
    V4M2Lane            = 6,
    BatchDeltaActive    = 7,
    V4RoGhost           = 8,
    EarlyStopActive     = 9,
    SpectralAnchorArmed = 10,
    SlowHeadMaskActive  = 11,
    RaggedBatch         = 12,
    SlotIdInvalidOrDup  = 13,
    F1DirectPackMismatch= 14,
    PackError           = 15,
    SyncInError         = 16,
    KernelError         = 17,
    UnpackError         = 18,
    SyncOutError        = 19,
};

inline const char* f2_reject_name(F2RejectReason r) noexcept {
    switch (r) {
        case F2RejectReason::None:                 return "none";
        case F2RejectReason::FlagOff:              return "flag_off";
        case F2RejectReason::MissingPtrs:          return "missing_ptrs";
        case F2RejectReason::BadLayerOrdinal:      return "bad_layer_ordinal";
        case F2RejectReason::BadGeometry:          return "bad_geometry";
        case F2RejectReason::SaveSpecHist:         return "save_spec_hist";
        case F2RejectReason::V4M2Lane:             return "v4_m2_lane";
        case F2RejectReason::BatchDeltaActive:     return "batch_delta_active";
        case F2RejectReason::V4RoGhost:            return "v4_ro_ghost";
        case F2RejectReason::EarlyStopActive:      return "early_stop_active";
        case F2RejectReason::SpectralAnchorArmed:  return "spectral_anchor_armed";
        case F2RejectReason::SlowHeadMaskActive:   return "slow_head_mask_active";
        case F2RejectReason::RaggedBatch:          return "ragged_batch";
        case F2RejectReason::SlotIdInvalidOrDup:   return "slot_id_invalid_or_dup";
        case F2RejectReason::F1DirectPackMismatch: return "f1_direct_pack_mismatch";
        case F2RejectReason::PackError:            return "pack_error";
        case F2RejectReason::SyncInError:          return "sync_in_error";
        case F2RejectReason::KernelError:          return "kernel_error";
        case F2RejectReason::UnpackError:          return "unpack_error";
        case F2RejectReason::SyncOutError:         return "sync_out_error";
    }
    return "unknown";
}

enum class F3RejectReason : uint8_t {
    None                     = 0,
    FlagOff                  = 1,
    WideResFp24              = 2,
    LoraOnWo                 = 3,
    WoPrequantGem            = 4,
    BadShape                 = 5,
    MissingPtrs              = 6,
    PostWoZGateShapeMismatch = 7,
    WideResIncompatible      = 8,
    LaunchError              = 9,
};

inline const char* f3_reject_name(F3RejectReason r) noexcept {
    switch (r) {
        case F3RejectReason::None:                     return "none";
        case F3RejectReason::FlagOff:                  return "flag_off";
        case F3RejectReason::WideResFp24:              return "wide_res_fp24";
        case F3RejectReason::LoraOnWo:                 return "lora_on_wo";
        case F3RejectReason::WoPrequantGem:            return "wo_prequant_gem";
        case F3RejectReason::BadShape:                 return "bad_shape";
        case F3RejectReason::MissingPtrs:              return "missing_ptrs";
        case F3RejectReason::PostWoZGateShapeMismatch: return "post_wo_zgate_shape_mismatch";
        case F3RejectReason::WideResIncompatible:      return "wide_res_incompatible";
        case F3RejectReason::LaunchError:              return "launch_error";
    }
    return "unknown";
}

// Exact SiLU matching nemochonk_kernels.cu::silu_safe.
inline float silu_safe_ref(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return x / (1.0f + e);
    }
    const float e = std::exp(x);
    return x * (e / (1.0f + e));
}

// ---- Pillar 1 (F2): Uniform vs ragged batch packet guard ----
struct F2BatchPlan {
    bool           eligible      = false;
    int            B             = 0;
    int            C             = 0;
    Status         status        = Status::InvalidShape;
    F2RejectReason reject_reason = F2RejectReason::BadGeometry;
};

// Validates B=1..4, M in [B..16], M % B == 0, C = M/B in [1..kMaxChunkC].
// When row_off / slot_dk are supplied (batch packet path), strictly verifies
// uniform layout (row_off[b] == b*C and slot_dk[b] + 1 == C for all b in [0, B)).
// Any ragged batch fails closed with Status::RaggedBatch.
inline F2BatchPlan plan_f2_uniform_batch(
    bool flag_on,
    int B,
    int M,
    const int32_t* row_off,
    const int32_t* slot_dk,
    bool save_spec_hist,
    bool use_v4_m2_lane,
    int QK_H,
    int V_H,
    int DK,
    int DV,
    int R) noexcept
{
    F2BatchPlan p{};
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
    if (B <= 0 || B > kMaxBatchB || M <= 0 || M > kMaxBatchM ||
        QK_H != V_H || V_H <= 0 || DK != kGdpDk || DV != kGdpDv || R != kGdpRank) {
        p.status = Status::InvalidShape;
        p.reject_reason = F2RejectReason::BadGeometry;
        return p;
    }
    if ((M % B) != 0) {
        p.status = Status::RaggedBatch;
        p.reject_reason = F2RejectReason::RaggedBatch;
        return p;
    }
    const int C = M / B;
    if (C <= 0 || C > kMaxChunkC) {
        p.status = Status::InvalidShape;
        p.reject_reason = F2RejectReason::BadGeometry;
        return p;
    }
    if (row_off != nullptr) {
        for (int b = 0; b < B; ++b) {
            if (row_off[b] != b * C) {
                p.status = Status::RaggedBatch;
                p.reject_reason = F2RejectReason::RaggedBatch;
                return p;
            }
        }
    }
    if (slot_dk != nullptr) {
        for (int b = 0; b < B; ++b) {
            if (slot_dk[b] < 0 || (slot_dk[b] + 1) != C) {
                p.status = Status::RaggedBatch;
                p.reject_reason = F2RejectReason::RaggedBatch;
                return p;
            }
        }
    }
    p.eligible = true;
    p.B = B;
    p.C = C;
    p.status = Status::Ok;
    p.reject_reason = F2RejectReason::None;
    return p;
}

// Strict Wave-148-A F2 eligibility guard covering ALL real-silicon invariants:
//   - rejects speculative batch_delta (no BatchGdpDeltaOut emitted by W145-C kernel)
//   - rejects V4 read-only ghost (must not mutate conv_st / ssm_st)
//   - rejects active early-stop mask (W145-C kernel does not honor d_early_stop)
//   - rejects armed spectral anchor (W145-C kernel does not apply alpha_damp)
//   - rejects non-zero slow-head mask (prevents aliasing slot 0 in state_f32_slow)
//   - rejects negative or duplicate slot_ids (prevents concurrent write races)
//   - enforces exact Core v7.5-S geometry (CK=4, QK_H=V_H=24, DK=128, DV=64, R=3)
struct F2StrictInput {
    bool           flag_on               = false;
    bool           ptrs_ready            = false;
    int            gdp_ordinal           = -1;
    int            num_gdp_layers        = 0;
    int            B                     = 0;
    int            M                     = 0;
    int            max_b                 = kMaxBatchB;
    int            max_c                 = kMaxChunkC;
    const int32_t* row_off               = nullptr;
    const int32_t* slot_dk               = nullptr;
    const int32_t* slot_ids              = nullptr;
    bool           save_spec_hist        = false;
    bool           use_v4_m2_lane        = false;
    bool           batch_delta_active    = false;
    bool           v4_ro_ghost           = false;
    bool           early_stop_active     = false;
    bool           spectral_anchor_armed = false;
    bool           slow_head_mask_active = false;
    int            QK_H                  = kGdpHeads;
    int            V_H                   = kGdpHeads;
    int            DK                    = kGdpDk;
    int            DV                    = kGdpDv;
    int            R                     = kGdpRank;
    int            CK                    = 4;
};

inline F2BatchPlan plan_f2_batch_strict(const F2StrictInput& in) noexcept {
    F2BatchPlan p{};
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
    if (in.batch_delta_active) {
        p.status = Status::InvalidParam;
        p.reject_reason = F2RejectReason::BatchDeltaActive;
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
    p = plan_f2_uniform_batch(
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
    return p;
}

// Explicit 96-B bitmask (32x24 packed uint32_t) -> per-head byte-mask adapter.
// ZERO type-pun: extracts exact bit (layer * n_heads + head) using HeadMask convention.
inline Status expand_spectral_anchor_bitmask_to_bytes(
    const uint32_t* mask_words,
    size_t n_words,
    int num_layers,
    int n_heads,
    uint8_t* dst_bytes,
    size_t dst_cap) noexcept
{
    if (!mask_words || !dst_bytes) return Status::NullPointer;
    if (num_layers <= 0 || n_heads <= 0) return Status::InvalidShape;
    const size_t total_heads = static_cast<size_t>(num_layers) * static_cast<size_t>(n_heads);
    const size_t need_words = (total_heads + 31u) / 32u;
    if (n_words < need_words || dst_cap < total_heads) return Status::InvalidShape;
    for (int l = 0; l < num_layers; ++l) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t bit = static_cast<size_t>(l) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
            const uint32_t v = (mask_words[bit >> 5] >> (bit & 31u)) & 1u;
            dst_bytes[bit] = static_cast<uint8_t>(v);
        }
    }
    return Status::Ok;
}

// ---- Pillar 1 (F2): Bit-exact CPU reference pack/unpack adapters ----
// Engine layout:
//   qkv:      [M, q_dim + k_dim + v_dim]  where q=[QK_H*DK], k=[QK_H*R*DK], v=[V_H*R*DV]
//   g_log:    [M, V_H]
//   beta_sig: [M, V_H * R]
// F2 layout (uniform B * C == M, QK_H == V_H == n_heads):
//   q_f2:     [B, C, n_heads, DK]
//   k_f2:     [B, C, n_heads, R, DK]
//   v_f2:     [B, C, n_heads, R, DV]
//   g_f2:     [B, C, n_heads]
//   beta_f2:  [B, C, n_heads, R]
inline Status f2_pack_inputs_ref(
    const float* qkv_in,
    const float* g_log_in,
    const float* beta_in,
    float* q_f2_out,
    float* k_f2_out,
    float* v_f2_out,
    float* g_f2_out,
    float* beta_f2_out,
    int B,
    int C,
    int n_heads,
    int DK = kGdpDk,
    int DV = kGdpDv,
    int R  = kGdpRank) noexcept
{
    if (!qkv_in || !g_log_in || !beta_in ||
        !q_f2_out || !k_f2_out || !v_f2_out || !g_f2_out || !beta_f2_out) {
        return Status::NullPointer;
    }
    if (B <= 0 || C <= 0 || n_heads <= 0 || DK <= 0 || DV <= 0 || R <= 0) {
        return Status::InvalidShape;
    }
    const int M = B * C;
    const size_t q_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(DK);
    const size_t k_dim = q_dim * static_cast<size_t>(R);
    const size_t v_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(R) * static_cast<size_t>(DV);
    const size_t qkv_stride = q_dim + k_dim + v_dim;

    for (int m = 0; m < M; ++m) {
        const float* row = qkv_in + static_cast<size_t>(m) * qkv_stride;
        std::memcpy(q_f2_out + static_cast<size_t>(m) * q_dim, row, q_dim * sizeof(float));
        std::memcpy(k_f2_out + static_cast<size_t>(m) * k_dim, row + q_dim, k_dim * sizeof(float));
        std::memcpy(v_f2_out + static_cast<size_t>(m) * v_dim, row + q_dim + k_dim, v_dim * sizeof(float));
        std::memcpy(g_f2_out + static_cast<size_t>(m) * static_cast<size_t>(n_heads),
                    g_log_in + static_cast<size_t>(m) * static_cast<size_t>(n_heads),
                    static_cast<size_t>(n_heads) * sizeof(float));
        std::memcpy(beta_f2_out + static_cast<size_t>(m) * static_cast<size_t>(n_heads * R),
                    beta_in + static_cast<size_t>(m) * static_cast<size_t>(n_heads * R),
                    static_cast<size_t>(n_heads * R) * sizeof(float));
    }
    return Status::Ok;
}

inline Status f2_unpack_outputs_ref(
    const float* f2_out,
    float* eng_out,
    int B,
    int C,
    int n_heads,
    int DV = kGdpDv) noexcept
{
    if (!f2_out || !eng_out) return Status::NullPointer;
    if (B <= 0 || C <= 0 || n_heads <= 0 || DV <= 0) return Status::InvalidShape;
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(C) *
                         static_cast<size_t>(n_heads) * static_cast<size_t>(DV);
    std::memcpy(eng_out, f2_out, total * sizeof(float));
    return Status::Ok;
}

// ---- Wave-148-A (F2): Per-slot conv1d(CK=4)+SiLU+L2-norm+pack & state sync CPU refs ----
// Exact match to gdp_decode_fused_h3_batch_parallel_kernel:
//   - conv_state[slot * conv_slot_stride + c * 3 + 0..2] = (h0, h1, h2)
//   - conv_w[c * 4 + 0..3] = (w0, w1, w2, w3)
//   - y = silu_safe(fma(w0, h0, fma(w1, h1, fma(w2, h2, w3 * x))))
//   - Q L2-normed with rsqrt(sq + 1e-6) * kInvSqrtDk128
//   - K L2-normed with rsqrt(sq + 1e-6)
//   - V unnormalized after conv1d + SiLU
//   - If qkv_in == nullptr, reads raw Q/K/V in-place from q_f2/k_f2/v_f2 (F1 direct-pack mode).
inline Status f2_conv1d_silu_l2_pack_slots_ref(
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
    if (B <= 0 || C <= 0 || n_heads <= 0 || DK != kGdpDk || DV != kGdpDv || R != kGdpRank) {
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
            // Q: warp 0
            {
                const size_t q_ch_base = static_cast<size_t>(h) * static_cast<size_t>(DK);
                for (int t = 0; t < C; ++t) {
                    const int m = b * C + t;
                    float* q_dst = q_f2 + static_cast<size_t>(m) * q_dim + q_ch_base;
                    const float* q_src = qkv_in
                        ? (qkv_in + static_cast<size_t>(m) * qkv_stride + q_ch_base)
                        : q_dst;
                    float y[kGdpDk];
                    float sq = 0.0f;
                    for (int d = 0; d < DK; ++d) {
                        const size_t ch = q_ch_base + static_cast<size_t>(d);
                        const float* w = conv_w + ch * 4u;
                        float* st = c_slot + ch * 3u;
                        const float x = q_src[d];
                        const float val = silu_safe_ref(
                            std::fma(w[0], st[0], std::fma(w[1], st[1], std::fma(w[2], st[2], w[3] * x))));
                        st[0] = st[1]; st[1] = st[2]; st[2] = x;
                        y[d] = val;
                        sq = std::fma(val, val, sq);
                    }
                    const float inv = (1.0f / std::sqrt(sq + 1e-6f)) * kInvSqrtDk128;
                    for (int d = 0; d < DK; ++d) q_dst[d] = y[d] * inv;
                }
            }
            // K[0..R-1]
            for (int u = 0; u < R; ++u) {
                const size_t k_local_base = (static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK);
                const size_t k_ch_base = q_dim + k_local_base;
                for (int t = 0; t < C; ++t) {
                    const int m = b * C + t;
                    float* k_dst = k_f2 + static_cast<size_t>(m) * k_dim + k_local_base;
                    const float* k_src = qkv_in
                        ? (qkv_in + static_cast<size_t>(m) * qkv_stride + k_ch_base)
                        : k_dst;
                    float y[kGdpDk];
                    float sq = 0.0f;
                    for (int d = 0; d < DK; ++d) {
                        const size_t ch = k_ch_base + static_cast<size_t>(d);
                        const float* w = conv_w + ch * 4u;
                        float* st = c_slot + ch * 3u;
                        const float x = k_src[d];
                        const float val = silu_safe_ref(
                            std::fma(w[0], st[0], std::fma(w[1], st[1], std::fma(w[2], st[2], w[3] * x))));
                        st[0] = st[1]; st[1] = st[2]; st[2] = x;
                        y[d] = val;
                        sq = std::fma(val, val, sq);
                    }
                    const float inv = 1.0f / std::sqrt(sq + 1e-6f);
                    for (int d = 0; d < DK; ++d) k_dst[d] = y[d] * inv;
                }
            }
            // V[0..R-1]
            for (int u = 0; u < R; ++u) {
                const size_t v_local_base = (static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DV);
                const size_t v_ch_base = q_dim + k_dim + v_local_base;
                for (int t = 0; t < C; ++t) {
                    const int m = b * C + t;
                    float* v_dst = v_f2 + static_cast<size_t>(m) * v_dim + v_local_base;
                    const float* v_src = qkv_in
                        ? (qkv_in + static_cast<size_t>(m) * qkv_stride + v_ch_base)
                        : v_dst;
                    for (int d = 0; d < DV; ++d) {
                        const size_t ch = v_ch_base + static_cast<size_t>(d);
                        const float* w = conv_w + ch * 4u;
                        float* st = c_slot + ch * 3u;
                        const float x = v_src[d];
                        const float val = silu_safe_ref(
                            std::fma(w[0], st[0], std::fma(w[1], st[1], std::fma(w[2], st[2], w[3] * x))));
                        st[0] = st[1]; st[1] = st[2]; st[2] = x;
                        v_dst[d] = val;
                    }
                }
            }
            // g_log and beta
            for (int t = 0; t < C; ++t) {
                const size_t m = static_cast<size_t>(b * C + t);
                g_f2[m * g_dim + static_cast<size_t>(h)] = g_log_in[m * g_dim + static_cast<size_t>(h)];
                for (int u = 0; u < R; ++u) {
                    const size_t bi = m * beta_dim + static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u);
                    beta_f2[bi] = beta_in[bi];
                }
            }
        }
    }
    return Status::Ok;
}

inline Status f2_state_slots_fp32_to_bs_i16_ref(
    const float* state_f32_slots,
    const int32_t* slot_ids,
    size_t ssm_slot_stride,
    int16_t* state_q_i16,
    int8_t* state_exp2_i8,
    int B,
    int n_heads = kGdpHeads,
    int DV = kGdpDv,
    int DK = kGdpDk) noexcept
{
    if (!state_f32_slots || !slot_ids || !state_q_i16 || !state_exp2_i8) return Status::NullPointer;
    if (B <= 0 || n_heads <= 0 || DV <= 0 || DK <= 0) return Status::InvalidShape;
    for (int b = 0; b < B; ++b) {
        const int slot = slot_ids[b];
        if (slot < 0) continue;
        const float* s_slot = state_f32_slots + static_cast<size_t>(slot) * ssm_slot_stride;
        for (int h = 0; h < n_heads; ++h) {
            for (int r = 0; r < DV; ++r) {
                const size_t local_row = (static_cast<size_t>(h) * static_cast<size_t>(DV) + static_cast<size_t>(r));
                const size_t dst_row = static_cast<size_t>(b) * static_cast<size_t>(n_heads * DV) + local_row;
                const float* src = s_slot + local_row * static_cast<size_t>(DK);
                int16_t* dst = state_q_i16 + dst_row * static_cast<size_t>(DK);
                float row_max = 0.0f;
                for (int c = 0; c < DK; ++c) {
                    const float v = src[c];
                    if (std::isfinite(v)) row_max = std::max(row_max, std::fabs(v));
                }
                int8_t exp2_val = 0;
                float inv_scale = 0.0f;
                if (std::isfinite(row_max) && row_max > 0.0f) {
                    int e_frexp = 0;
                    (void)std::frexp(row_max, &e_frexp);
                    const int e = std::clamp(e_frexp - 1, kBsInt16MinExp, kBsInt16MaxExp);
                    exp2_val = static_cast<int8_t>(e);
                    inv_scale = std::ldexp(1.0f, kBsInt16Bias - e);
                }
                state_exp2_i8[dst_row] = exp2_val;
                for (int c = 0; c < DK; ++c) {
                    const float v = std::isfinite(src[c]) ? src[c] : 0.0f;
                    const float qf = std::nearbyint(v * inv_scale);
                    const float qc = std::clamp(qf, -static_cast<float>(kBsInt16MaxMag),
                                                static_cast<float>(kBsInt16MaxMag));
                    dst[c] = static_cast<int16_t>(static_cast<int>(qc));
                }
            }
        }
    }
    return Status::Ok;
}

inline Status f2_state_slots_bs_i16_to_fp32_ref(
    const int16_t* state_q_i16,
    const int8_t* state_exp2_i8,
    const int32_t* slot_ids,
    size_t ssm_slot_stride,
    float* state_f32_slots,
    int B,
    int n_heads = kGdpHeads,
    int DV = kGdpDv,
    int DK = kGdpDk) noexcept
{
    if (!state_q_i16 || !state_exp2_i8 || !slot_ids || !state_f32_slots) return Status::NullPointer;
    if (B <= 0 || n_heads <= 0 || DV <= 0 || DK <= 0) return Status::InvalidShape;
    for (int b = 0; b < B; ++b) {
        const int slot = slot_ids[b];
        if (slot < 0) continue;
        float* s_slot = state_f32_slots + static_cast<size_t>(slot) * ssm_slot_stride;
        for (int h = 0; h < n_heads; ++h) {
            for (int r = 0; r < DV; ++r) {
                const size_t local_row = (static_cast<size_t>(h) * static_cast<size_t>(DV) + static_cast<size_t>(r));
                const size_t src_row = static_cast<size_t>(b) * static_cast<size_t>(n_heads * DV) + local_row;
                const float scale = std::ldexp(1.0f, static_cast<int>(state_exp2_i8[src_row]) - kBsInt16Bias);
                const int16_t* src = state_q_i16 + src_row * static_cast<size_t>(DK);
                float* dst = s_slot + local_row * static_cast<size_t>(DK);
                for (int c = 0; c < DK; ++c) {
                    dst[c] = static_cast<float>(src[c]) * scale;
                }
            }
        }
    }
    return Status::Ok;
}

// ---- Pillar 2 (F3): Live wiring eligibility guard ----
struct F3WiringDecision {
    bool           eligible      = false;
    Status         status        = Status::InvalidParam;
    F3RejectReason reject_reason = F3RejectReason::FlagOff;
};

inline F3WiringDecision evaluate_f3_wiring_eligibility(
    bool flag_on,
    int M,
    int H,
    bool wide_res_fp24,
    bool runtime_lora_on_wo,
    bool wo_prequant_gem,
    bool ptrs_ready) noexcept
{
    F3WiringDecision d{};
    if (!flag_on) {
        d.status = Status::InvalidParam;
        d.reject_reason = F3RejectReason::FlagOff;
        return d;
    }
    if (wide_res_fp24) {
        d.status = Status::InvalidParam;
        d.reject_reason = F3RejectReason::WideResFp24;
        return d;
    }
    if (runtime_lora_on_wo) {
        d.status = Status::InvalidParam;
        d.reject_reason = F3RejectReason::LoraOnWo;
        return d;
    }
    if (wo_prequant_gem) {
        d.status = Status::InvalidParam;
        d.reject_reason = F3RejectReason::WoPrequantGem;
        return d;
    }
    if (M <= 0 || M > kMaxBatchM || H <= 0) {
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

// Strict Wave-148-A post-gdp_wo safety guard for w145c_gdp_f3_gate_res_sumsq_kernel.
// In GDP-H3:
//   1. silu(z_gate) is applied PRE-gdp_wo on [M, V_H * DV] (z_dim=1536 != H=3072).
//      Calling w145c_gdp_f3_gate_res_sumsq_kernel post-gdp_wo with d_buf_zgate_
//      both double-gates AND over-reads d_buf_zgate_ by 2x (OOB GPU read!).
//   2. Wide-residual models combine d_sublayer_y_ via wr_write_dual_read, NOT
//      simple x_in + silu(z_gate) * o_proj.
// Fails closed cleanly on either structural mismatch so logits and memory are never corrupted.
inline F3WiringDecision evaluate_f3_post_wo_safety(
    bool flag_on,
    int M,
    int H,
    int z_dim,
    bool wide_res_active,
    bool wide_res_fp24,
    bool runtime_lora_on_wo,
    bool wo_prequant_gem,
    bool ptrs_ready) noexcept
{
    F3WiringDecision d = evaluate_f3_wiring_eligibility(
        flag_on, M, H, wide_res_fp24, runtime_lora_on_wo, wo_prequant_gem, ptrs_ready);
    if (!d.eligible) return d;
    if (z_dim != H) {
        d.eligible = false;
        d.status = Status::InvalidShape;
        d.reject_reason = F3RejectReason::PostWoZGateShapeMismatch;
        return d;
    }
    if (wide_res_active) {
        d.eligible = false;
        d.status = Status::InvalidParam;
        d.reject_reason = F3RejectReason::WideResIncompatible;
        return d;
    }
    return d;
}

// ---- Pillar 3 (F1): Col-Tiled QKV+Gate+Decay+Beta eligibility & CPU ref ----
struct F1WiringInput {
    bool flag_on           = false;
    bool all_bf16_dense    = false; // true iff wq,wk,wv,wo_gate,w_decay,w_beta are BF16 (not EXL3/Q4/FP8)
    bool has_qkv_lora      = false;
    bool small_proj_done   = false;
    int  M                 = 0;
    int  H                 = 0;
    int  q_dim             = 0;
    int  k_dim             = 0;
    int  v_dim             = 0;
    int  z_dim             = 0;
    int  decay_dim         = 0;
    int  beta_dim          = 0;
    bool ptrs_ready        = false;
};

inline bool f1_coltiled_eligible(const F1WiringInput& in) noexcept {
    if (!in.flag_on || !in.all_bf16_dense || in.has_qkv_lora || in.small_proj_done || !in.ptrs_ready) {
        return false;
    }
    if (in.M <= 0 || in.M > kMaxBatchM || in.H <= 0) return false;
    if (in.q_dim <= 0 || in.k_dim <= 0 || in.v_dim <= 0 ||
        in.z_dim <= 0 || in.decay_dim <= 0 || in.beta_dim <= 0) {
        return false;
    }
    return true;
}

inline F1RejectReason f1_coltiled_check_strict(
    const F1WiringInput& in,
    bool shapes_match,
    bool early_stop_active) noexcept
{
    if (!in.flag_on) return F1RejectReason::FlagOff;
    if (!in.all_bf16_dense) return F1RejectReason::NotBf16Dense;
    if (in.has_qkv_lora) return F1RejectReason::HasLora;
    if (in.small_proj_done) return F1RejectReason::SmallProjDone;
    if (early_stop_active) return F1RejectReason::EarlyStopActive;
    if (!in.ptrs_ready) return F1RejectReason::PtrsNotReady;
    if (!shapes_match || in.M <= 0 || in.M > kMaxBatchM || in.H <= 0 ||
        in.q_dim <= 0 || in.k_dim <= 0 || in.v_dim <= 0 ||
        in.z_dim <= 0 || in.decay_dim <= 0 || in.beta_dim <= 0) {
        return F1RejectReason::ShapeMismatch;
    }
    return F1RejectReason::None;
}

// Reference implementation matching w146a_gdp_f1_coltiled_qkv_gate_bf16_kernel exactly
// (same K-chunked FP32 accumulation order for bit-exact parity across M=1..16).
inline Status f1_coltiled_qkv_gate_bf16_ref(
    const float* x,
    const uint16_t* w_q,
    const uint16_t* w_k,
    const uint16_t* w_v,
    const uint16_t* w_z,
    const uint16_t* w_decay,
    const uint16_t* w_beta,
    float* out_q,
    float* out_k,
    float* out_v,
    float* out_z,
    float* out_decay,
    float* out_beta,
    int M,
    int H,
    int q_dim,
    int k_dim,
    int v_dim,
    int z_dim,
    int decay_dim,
    int beta_dim,
    bool pack_qkv_interleaved) noexcept
{
    if (!x || !w_q || !w_k || !w_v || !w_z || !w_decay || !w_beta ||
        !out_q || !out_z || !out_decay || !out_beta) {
        return Status::NullPointer;
    }
    if (!pack_qkv_interleaved && (!out_k || !out_v)) return Status::NullPointer;
    if (M <= 0 || M > kMaxBatchM || H <= 0 ||
        q_dim <= 0 || k_dim <= 0 || v_dim <= 0 ||
        z_dim <= 0 || decay_dim <= 0 || beta_dim <= 0) {
        return Status::InvalidShape;
    }
    const int qkv_stride = q_dim + k_dim + v_dim;
    const int total_cols = qkv_stride + z_dim + decay_dim + beta_dim;
    for (int col = 0; col < total_cols; ++col) {
        const uint16_t* w_row = nullptr;
        float* dst_base = nullptr;
        int dst_stride = 0;
        int dst_col = 0;
        if (col < q_dim) {
            dst_col = col;
            w_row = w_q + static_cast<size_t>(dst_col) * static_cast<size_t>(H);
            dst_base = out_q;
            dst_stride = pack_qkv_interleaved ? qkv_stride : q_dim;
        } else if (col < q_dim + k_dim) {
            dst_col = col - q_dim;
            w_row = w_k + static_cast<size_t>(dst_col) * static_cast<size_t>(H);
            dst_base = pack_qkv_interleaved ? (out_q + q_dim) : out_k;
            dst_stride = pack_qkv_interleaved ? qkv_stride : k_dim;
        } else if (col < qkv_stride) {
            dst_col = col - q_dim - k_dim;
            w_row = w_v + static_cast<size_t>(dst_col) * static_cast<size_t>(H);
            dst_base = pack_qkv_interleaved ? (out_q + q_dim + k_dim) : out_v;
            dst_stride = pack_qkv_interleaved ? qkv_stride : v_dim;
        } else if (col < qkv_stride + z_dim) {
            dst_col = col - qkv_stride;
            w_row = w_z + static_cast<size_t>(dst_col) * static_cast<size_t>(H);
            dst_base = out_z;
            dst_stride = z_dim;
        } else if (col < qkv_stride + z_dim + decay_dim) {
            dst_col = col - qkv_stride - z_dim;
            w_row = w_decay + static_cast<size_t>(dst_col) * static_cast<size_t>(H);
            dst_base = out_decay;
            dst_stride = decay_dim;
        } else {
            dst_col = col - qkv_stride - z_dim - decay_dim;
            w_row = w_beta + static_cast<size_t>(dst_col) * static_cast<size_t>(H);
            dst_base = out_beta;
            dst_stride = beta_dim;
        }
        for (int m = 0; m < M; ++m) {
            const float* x_row = x + static_cast<size_t>(m) * static_cast<size_t>(H);
            float acc = 0.0f;
            for (int k = 0; k < H; ++k) {
                acc = std::fma(x_row[k], bf16_to_f32(w_row[k]), acc);
            }
            dst_base[static_cast<size_t>(m) * static_cast<size_t>(dst_stride) + static_cast<size_t>(dst_col)] = acc;
        }
    }
    return Status::Ok;
}

// ---- Pillar 4: N101-H91C Non-Temporal Tier-2 MALL Guard ----
struct MallNtTier2GuardInput {
    bool   flag_on                = false;
    bool   tier2_is_streaming     = true;
    bool   has_double_res_scratch = false;
    double gdp_h3_mib             = kMallGdpH3StateMiB;
    double h45b_mib               = kMallH45bMiB;
    double tier1_mib              = kMallTier1Int4R64MiB;
    double tier2_mib              = kMallTier2Int8R192MiB;
    double extra_scratch_mib      = 0.0;
};

struct MallNtTier2GuardDecision {
    bool   active               = false;
    bool   admitted             = true;
    int    tier2_nt_override    = -1;   // -1 = legacy, 1 = forced NT bypass
    int    scratch_nt_override  = -1;   // -1 = legacy, 1 = forced NT bypass
    double resident_mib         = kMallResidentNoBypassMiB;
    double mall_headroom_mib    = 0.0;
    Status status               = Status::Ok;
};

constexpr MallNtTier2GuardDecision evaluate_mall_nt_tier2_guard(
    const MallNtTier2GuardInput& in) noexcept
{
    MallNtTier2GuardDecision d{};
    const double raw_total = in.gdp_h3_mib + in.h45b_mib + in.tier1_mib + in.tier2_mib + in.extra_scratch_mib;
    if (!in.flag_on) {
        d.active = false;
        d.admitted = true;
        d.tier2_nt_override = -1;
        d.scratch_nt_override = -1;
        d.resident_mib = raw_total;
        d.mall_headroom_mib = (kMallCapMiB > raw_total) ? (kMallCapMiB - raw_total) : 0.0;
        d.status = Status::Ok;
        return d;
    }
    d.active = true;
    if (!(in.gdp_h3_mib >= 0.0) || !(in.h45b_mib >= 0.0) || !(in.tier1_mib >= 0.0) ||
        !(in.tier2_mib >= 0.0) || !(in.extra_scratch_mib >= 0.0) ||
        !(raw_total < 1.0e9)) {
        d.admitted = false;
        d.status = Status::InvalidParam;
        d.resident_mib = raw_total;
        return d;
    }
    if (in.has_double_res_scratch) {
        d.admitted = false;
        d.tier2_nt_override = 1;
        d.scratch_nt_override = 1;
        d.resident_mib = raw_total;
        d.status = Status::AliasConflict;
        return d;
    }
    d.tier2_nt_override = in.tier2_is_streaming ? 1 : -1;
    d.scratch_nt_override = (in.extra_scratch_mib > 0.0) ? 1 : -1;
    const double eff_tier2 = (d.tier2_nt_override == 1) ? 0.0 : in.tier2_mib;
    const double eff_scratch = (d.scratch_nt_override == 1) ? 0.0 : in.extra_scratch_mib;
    d.resident_mib = in.gdp_h3_mib + in.h45b_mib + in.tier1_mib + eff_tier2 + eff_scratch;
    if (d.resident_mib > kMallCapMiB) {
        d.admitted = false;
        d.mall_headroom_mib = 0.0;
        d.status = Status::MallBudgetExceeded;
        return d;
    }
    d.admitted = true;
    d.mall_headroom_mib = kMallCapMiB - d.resident_mib;
    d.status = Status::Ok;
    return d;
}

#if defined(__HIPCC__) || defined(NEFON_USE_HIP)
// ---- Standalone HIP kernel launchers (defined in nemochonk_w146_a_f1_kernels.cu) ----

Status launch_gdp_f1_coltiled_qkv_gate_bf16(
    const float* d_x,
    const uint16_t* d_w_q,
    const uint16_t* d_w_k,
    const uint16_t* d_w_v,
    const uint16_t* d_w_z,
    const uint16_t* d_w_decay,
    const uint16_t* d_w_beta,
    float* d_out_q,
    float* d_out_k,
    float* d_out_v,
    float* d_out_z,
    float* d_out_decay,
    float* d_out_beta,
    int M,
    int H,
    int q_dim,
    int k_dim,
    int v_dim,
    int z_dim,
    int decay_dim,
    int beta_dim,
    int pack_qkv_interleaved,
    cudaStream_t stream) noexcept;

Status launch_gdp_f2_pack_inputs(
    const float* d_qkv_in,
    const float* d_g_log_in,
    const float* d_beta_in,
    float* d_q_f2_out,
    float* d_k_f2_out,
    float* d_v_f2_out,
    float* d_g_f2_out,
    float* d_beta_f2_out,
    int B,
    int C,
    int n_heads,
    int DK,
    int DV,
    int R,
    cudaStream_t stream) noexcept;

Status launch_gdp_f2_unpack_outputs(
    const float* d_f2_out,
    float* d_eng_out,
    int B,
    int C,
    int n_heads,
    int DV,
    cudaStream_t stream) noexcept;

Status launch_gdp_f2_state_fp32_to_bs_i16(
    const float* d_state_f32,
    int16_t* d_state_q_i16,
    int8_t* d_state_exp2_i8,
    const uint8_t* d_slow_head_mask,
    int B,
    int n_heads,
    int DV,
    int DK,
    cudaStream_t stream) noexcept;

Status launch_gdp_f2_state_bs_i16_to_fp32(
    const int16_t* d_state_q_i16,
    const int8_t* d_state_exp2_i8,
    const uint8_t* d_slow_head_mask,
    float* d_state_f32,
    int B,
    int n_heads,
    int DV,
    int DK,
    cudaStream_t stream) noexcept;

Status launch_gdp_f2_conv_silu_l2_pack_slots(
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
    int B,
    int C,
    int n_heads,
    int DK,
    int DV,
    int R,
    cudaStream_t stream) noexcept;

Status launch_gdp_f2_state_slots_fp32_to_bs_i16(
    const float* d_state_f32_slots,
    const int32_t* d_slot_ids,
    size_t ssm_slot_stride,
    int16_t* d_state_q_i16,
    int8_t* d_state_exp2_i8,
    int B,
    int n_heads,
    int DV,
    int DK,
    cudaStream_t stream) noexcept;

Status launch_gdp_f2_state_slots_bs_i16_to_fp32(
    const int16_t* d_state_q_i16,
    const int8_t* d_state_exp2_i8,
    const int32_t* d_slot_ids,
    size_t ssm_slot_stride,
    float* d_state_f32_slots,
    int B,
    int n_heads,
    int DV,
    int DK,
    cudaStream_t stream) noexcept;
#endif

} // namespace w146a
} // namespace nemochonk
} // namespace hf
