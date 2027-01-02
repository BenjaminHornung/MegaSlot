#pragma once

// ============================================================================
// WAVE-144-C: Zero-VRAM Flush4 Task-Reset Pulse & 3.00x Het-Precision State
//
// Pure C++20 header (zero CUDA/HIP dependencies, no <regex>) shared by:
//   - nefon/include/nemochonk_kernels.cuh
//   - nefon/csrc/nemochonk/nemochonk_kernels.cu
//   - nefon/tests/test_w144_c_gdp_flush4_hetstate_ag_cpu.cpp
//
// Strict opt-in flags (ALL default "0" in settings_registry.hpp):
//   - NEFON_GDP_H3_FLUSH4_RESET       (N91-Inv21C: gamma=4 fast-head pulse)
//   - NEFON_W144_GDP3_HETSTATE_INT8   (N93-H17A: FP32_slow + INT8_SYM_fast)
//
// Namespace rule: all symbols live strictly under hf::nemochonk::w144c.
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
namespace w144c {

// ---- Audited Core-v8 / ak5_gdp3_ring geometry constants ----
inline constexpr int    kGdpLayers              = 32;
inline constexpr int    kGdpHeadsPerLayer       = 24;
inline constexpr int    kGdpTotalHeads          = kGdpLayers * kGdpHeadsPerLayer; // 768
inline constexpr int    kGdpSlowHeads           = 79;
inline constexpr int    kGdpFastHeads           = kGdpTotalHeads - kGdpSlowHeads; // 689
inline constexpr int    kGdpDk                  = 128;
inline constexpr int    kGdpDv                  = 64;
inline constexpr size_t kGdpStateElemsPerHead   = static_cast<size_t>(kGdpDk) * static_cast<size_t>(kGdpDv); // 8192
inline constexpr int    kGdpConvChannelsPerLayer = 16896;
inline constexpr int    kGdpConvTaps            = 3;
inline constexpr int    kGdpConvChannelsPerHead = kGdpConvChannelsPerLayer / kGdpHeadsPerLayer; // 704
inline constexpr size_t kGdpConvElemsPerHead    = static_cast<size_t>(kGdpConvChannelsPerHead) * static_cast<size_t>(kGdpConvTaps); // 2112
inline constexpr size_t kGdpMetaBytes           = 64u;
inline constexpr size_t kXtxRingBudgetBytes     = 128u * 1024u * 1024u; // 128 MiB
inline constexpr size_t kHetStateBudgetCapBytes = 10590618u; // 10.10 MiB rounded up (10.10 * 1048576 = 10590617.6)

static_assert(kGdpTotalHeads == 768, "GDP total heads must be 768 (32L x 24H)");
static_assert(kGdpSlowHeads + kGdpFastHeads == kGdpTotalHeads, "Slow + fast heads must equal total heads");
static_assert(kGdpStateElemsPerHead == 8192u, "SSM state must be 64 x 128 = 8192 elems/head");
static_assert(kGdpConvChannelsPerHead * kGdpHeadsPerLayer == kGdpConvChannelsPerLayer,
              "Conv channels must divide evenly across 24 heads");

// ---- Pillar 1: N91-Inv21C GDP-H3 flush4 (gamma=4) Zero-VRAM Task-Reset Pulse ----
inline constexpr float kFlush4DefaultGamma           = 4.0f;
inline constexpr float kDefaultSlowAlphaThreshold    = 0.985f;
inline constexpr float kDefaultSlowLogDecayThreshold = -0.0151136378f; // ln(0.985)

enum class Flush4Status : uint8_t {
    Ok                   = 0,
    Disabled             = 1,
    NullPointer          = 2,
    InvalidShape         = 3,
    ProtectGammaRejected = 4, // gamma < 1.0f or non-finite ("protect gamma<1" is KILL)
    InvalidDecay         = 5, // non-finite g or g > 0.0f
    HeadMaskMismatch     = 6,
};

inline const char* flush4_status_name(Flush4Status s) noexcept {
    switch (s) {
        case Flush4Status::Ok:                   return "ok";
        case Flush4Status::Disabled:             return "disabled";
        case Flush4Status::NullPointer:          return "null_pointer";
        case Flush4Status::InvalidShape:         return "invalid_shape";
        case Flush4Status::ProtectGammaRejected: return "protect_gamma_rejected";
        case Flush4Status::InvalidDecay:         return "invalid_decay";
        case Flush4Status::HeadMaskMismatch:     return "head_mask_mismatch";
    }
    return "unknown";
}

struct Flush4Policy {
    bool  enabled             = false;
    float gamma               = kFlush4DefaultGamma;
    float g_slow_thresh       = kDefaultSlowLogDecayThreshold;
    bool  preserve_conv_state = true;
    bool  mutate_decay_shift  = false;
};

struct Flush4PulseArm {
    bool     armed = false;
    uint64_t epoch = 0;

    void arm() noexcept {
        armed = true;
    }

    // Consumes exactly one pulse per task/turn boundary without touching gdp_decay_shift_.
    bool consume() noexcept {
        if (!armed) return false;
        armed = false;
        ++epoch;
        return true;
    }
};

struct Flush4Result {
    Flush4Status status                = Flush4Status::Disabled;
    int          fast_heads_pulsed     = 0;
    int          slow_heads_preserved  = 0;
    size_t       persistent_vram_bytes = 0;
    uint32_t     graph_key_delta       = 0;
    bool         conv_state_mutated    = false;
    bool         decay_shift_mutated   = false;
    const char*  reason                = "disabled";
};

inline Flush4Status validate_flush4_policy(const Flush4Policy& policy) noexcept {
    if (!policy.enabled) return Flush4Status::Disabled;
    if (!std::isfinite(policy.gamma) || policy.gamma < 1.0f) {
        return Flush4Status::ProtectGammaRejected;
    }
    if (!std::isfinite(policy.g_slow_thresh) || policy.g_slow_thresh > 0.0f) {
        return Flush4Status::InvalidDecay;
    }
    return Flush4Status::Ok;
}

inline bool is_valid_log_decay(float g) noexcept {
    return std::isfinite(g) && g <= 0.0f;
}

inline bool is_fast_head_by_decay(float g, float g_slow_thresh) noexcept {
    return is_valid_log_decay(g) && (g < g_slow_thresh);
}

// Fail-closed CPU reference for N91-Inv21C flush4 task-reset pulse.
// - Pre-validates ALL head log-decays before mutating any state element.
// - Applies S <- exp(gamma * g) * S (alpha^gamma) ONLY to fast heads.
// - Slow heads are skipped completely (0.0 ULP diff).
// - d_gdp_conv_state_ and gdp_decay_shift_ are never touched (0 B persistent VRAM, 0 graph keys).
inline Flush4Result flush4_pulse_cpu(
    float* state,
    int n_heads,
    int dk,
    int dv,
    const float* head_log_decay_g,
    const uint8_t* fast_head_mask, // optional: nullptr selects fast heads via g < g_slow_thresh
    const Flush4Policy& policy) noexcept
{
    Flush4Result res{};
    const Flush4Status ps = validate_flush4_policy(policy);
    if (ps != Flush4Status::Ok) {
        res.status = ps;
        res.reason = flush4_status_name(ps);
        return res;
    }
    if (!state || !head_log_decay_g) {
        res.status = Flush4Status::NullPointer;
        res.reason = flush4_status_name(res.status);
        return res;
    }
    if (n_heads <= 0 || dk <= 0 || dv <= 0) {
        res.status = Flush4Status::InvalidShape;
        res.reason = flush4_status_name(res.status);
        return res;
    }

    // Fail-closed pre-pass: reject any non-finite or positive log-decay before touching state.
    for (int h = 0; h < n_heads; ++h) {
        if (!is_valid_log_decay(head_log_decay_g[h])) {
            res.status = Flush4Status::InvalidDecay;
            res.reason = flush4_status_name(res.status);
            return res;
        }
    }

    const size_t elems_per_head = static_cast<size_t>(dk) * static_cast<size_t>(dv);
    for (int h = 0; h < n_heads; ++h) {
        const float g = head_log_decay_g[h];
        const bool is_fast = (fast_head_mask != nullptr)
            ? (fast_head_mask[h] != 0u)
            : is_fast_head_by_decay(g, policy.g_slow_thresh);
        if (!is_fast) {
            ++res.slow_heads_preserved;
            continue;
        }
        const float factor = std::exp(policy.gamma * g);
        float* head_ptr = state + static_cast<size_t>(h) * elems_per_head;
        for (size_t i = 0; i < elems_per_head; ++i) {
            head_ptr[i] *= factor;
        }
        ++res.fast_heads_pulsed;
    }

    res.status                = Flush4Status::Ok;
    res.persistent_vram_bytes = 0u;
    res.graph_key_delta       = 0u;
    res.conv_state_mutated    = false;
    res.decay_shift_mutated   = false;
    res.reason                = "ok";
    return res;
}

// Convenience wrapper that consumes a one-shot Flush4PulseArm before pulsing.
inline Flush4Result flush4_pulse_if_armed_cpu(
    Flush4PulseArm& arm,
    float* state,
    int n_heads,
    int dk,
    int dv,
    const float* head_log_decay_g,
    const uint8_t* fast_head_mask,
    const Flush4Policy& policy) noexcept
{
    Flush4Result res{};
    if (!policy.enabled) {
        res.status = Flush4Status::Disabled;
        res.reason = "disabled";
        return res;
    }
    if (!arm.consume()) {
        res.status = Flush4Status::Disabled;
        res.reason = "not_armed";
        return res;
    }
    return flush4_pulse_cpu(state, n_heads, dk, dv, head_log_decay_g, fast_head_mask, policy);
}

// ---- Pillar 2: N93-H17A Zero-SVD Het-Precision ak5_gdp3_ring ----
enum class HetStateStatus : uint8_t {
    Ok             = 0,
    Disabled       = 1,
    NullPointer    = 2,
    InvalidShape   = 3,
    NonFiniteInput = 4,
    InvalidMask    = 5,
    InvalidScale   = 6,
    BudgetExceeded = 7,
};

inline const char* hetstate_status_name(HetStateStatus s) noexcept {
    switch (s) {
        case HetStateStatus::Ok:             return "ok";
        case HetStateStatus::Disabled:       return "disabled";
        case HetStateStatus::NullPointer:    return "null_pointer";
        case HetStateStatus::InvalidShape:   return "invalid_shape";
        case HetStateStatus::NonFiniteInput: return "non_finite_input";
        case HetStateStatus::InvalidMask:    return "invalid_mask";
        case HetStateStatus::InvalidScale:   return "invalid_scale";
        case HetStateStatus::BudgetExceeded: return "budget_exceeded";
    }
    return "unknown";
}

struct HetStateLayout {
    int    n_layers                = kGdpLayers;
    int    n_heads_per_layer       = kGdpHeadsPerLayer;
    int    total_heads             = kGdpTotalHeads;
    int    slow_heads              = kGdpSlowHeads;
    int    fast_heads              = kGdpFastHeads;
    int    dk                      = kGdpDk;
    int    dv                      = kGdpDv;
    int    conv_channels_per_head  = kGdpConvChannelsPerHead;
    int    conv_taps               = kGdpConvTaps;
    size_t meta_bytes              = kGdpMetaBytes;

    size_t ssm_elems_per_head      = 0;
    size_t conv_elems_per_head     = 0;

    size_t baseline_ssm_bytes      = 0;
    size_t baseline_conv_bytes     = 0;
    size_t baseline_total_bytes    = 0;

    size_t slow_ssm_bytes          = 0;
    size_t fast_ssm_q_bytes        = 0;
    size_t fast_ssm_scale_bytes    = 0;

    size_t slow_conv_bytes         = 0;
    size_t fast_conv_q_bytes       = 0;
    size_t fast_conv_scale_bytes   = 0;

    size_t compressed_ssm_bytes    = 0;
    size_t compressed_conv_bytes   = 0;
    size_t compressed_total_bytes  = 0;
    size_t fp32_conv_total_bytes   = 0;
    uint64_t svd_flops             = 0;

    static constexpr HetStateLayout compute(
        int n_layers = kGdpLayers,
        int n_heads_per_layer = kGdpHeadsPerLayer,
        int slow_heads = kGdpSlowHeads,
        int dk = kGdpDk,
        int dv = kGdpDv,
        int conv_channels_per_head = kGdpConvChannelsPerHead,
        int conv_taps = kGdpConvTaps,
        size_t meta_bytes = kGdpMetaBytes) noexcept
    {
        HetStateLayout l{};
        l.n_layers               = n_layers;
        l.n_heads_per_layer      = n_heads_per_layer;
        l.total_heads            = n_layers * n_heads_per_layer;
        l.slow_heads             = slow_heads;
        l.fast_heads             = l.total_heads - slow_heads;
        l.dk                     = dk;
        l.dv                     = dv;
        l.conv_channels_per_head = conv_channels_per_head;
        l.conv_taps              = conv_taps;
        l.meta_bytes             = meta_bytes;

        if (n_layers <= 0 || n_heads_per_layer <= 0 || slow_heads < 0 ||
            slow_heads > l.total_heads || dk <= 0 || dv <= 0 ||
            conv_channels_per_head < 0 || conv_taps < 0) {
            return l;
        }

        l.ssm_elems_per_head   = static_cast<size_t>(dv) * static_cast<size_t>(dk);
        l.conv_elems_per_head  = static_cast<size_t>(conv_channels_per_head) * static_cast<size_t>(conv_taps);

        const size_t t_heads   = static_cast<size_t>(l.total_heads);
        const size_t s_heads   = static_cast<size_t>(l.slow_heads);
        const size_t f_heads   = static_cast<size_t>(l.fast_heads);

        l.baseline_ssm_bytes   = t_heads * l.ssm_elems_per_head * sizeof(float);
        l.baseline_conv_bytes  = t_heads * l.conv_elems_per_head * sizeof(float);
        l.baseline_total_bytes = l.baseline_ssm_bytes + l.baseline_conv_bytes + meta_bytes;

        l.slow_ssm_bytes       = s_heads * l.ssm_elems_per_head * sizeof(float);
        l.fast_ssm_q_bytes     = f_heads * l.ssm_elems_per_head * sizeof(int8_t);
        l.fast_ssm_scale_bytes = f_heads * static_cast<size_t>(dv) * sizeof(float); // per-row FP32 scale

        l.slow_conv_bytes       = s_heads * l.conv_elems_per_head * sizeof(float);
        l.fast_conv_q_bytes     = f_heads * l.conv_elems_per_head * sizeof(int8_t);
        l.fast_conv_scale_bytes = f_heads * sizeof(float); // per-head FP32 conv scale

        l.compressed_ssm_bytes   = l.slow_ssm_bytes + l.fast_ssm_q_bytes + l.fast_ssm_scale_bytes;
        l.compressed_conv_bytes  = l.slow_conv_bytes + l.fast_conv_q_bytes + l.fast_conv_scale_bytes;
        l.compressed_total_bytes = l.compressed_ssm_bytes + l.compressed_conv_bytes + meta_bytes;
        l.fp32_conv_total_bytes  = l.compressed_ssm_bytes + l.baseline_conv_bytes + meta_bytes;
        l.svd_flops              = 0u;
        return l;
    }

    constexpr size_t baseline_r_max_in_budget(size_t budget_bytes) const noexcept {
        return (baseline_total_bytes > 0u) ? (budget_bytes / baseline_total_bytes) : 0u;
    }

    constexpr size_t r_max_in_budget(size_t budget_bytes) const noexcept {
        return (compressed_total_bytes > 0u) ? (budget_bytes / compressed_total_bytes) : 0u;
    }

    constexpr size_t fp32_conv_r_max_in_budget(size_t budget_bytes) const noexcept {
        return (fp32_conv_total_bytes > 0u) ? (budget_bytes / fp32_conv_total_bytes) : 0u;
    }

    constexpr double compression_ratio() const noexcept {
        return (compressed_total_bytes > 0u)
            ? (static_cast<double>(baseline_total_bytes) / static_cast<double>(compressed_total_bytes))
            : 0.0;
    }

    constexpr double compressed_mib() const noexcept {
        return static_cast<double>(compressed_total_bytes) / (1024.0 * 1024.0);
    }

    constexpr double baseline_mib() const noexcept {
        return static_cast<double>(baseline_total_bytes) / (1024.0 * 1024.0);
    }
};

// Compile-time certification of audited N93-H17A byte budget (3.005x, R_max=12 in 128 MiB).
inline constexpr HetStateLayout kCanonicalHetStateLayout = HetStateLayout::compute();
static_assert(kCanonicalHetStateLayout.baseline_ssm_bytes == 25165824u,
              "Baseline SSM must be 24.00 MiB (25,165,824 B)");
static_assert(kCanonicalHetStateLayout.baseline_conv_bytes == 6488064u,
              "Baseline conv must be 6.1875 MiB (6,488,064 B)");
static_assert(kCanonicalHetStateLayout.baseline_total_bytes == 31653952u,
              "Baseline total must be 31,653,952 B (30.1876 MiB)");
static_assert(kCanonicalHetStateLayout.fast_ssm_scale_bytes == 176384u,
              "Fast SSM per-row scales must be 689 * 64 * 4 = 176,384 B");
static_assert(kCanonicalHetStateLayout.fast_conv_scale_bytes == 2756u,
              "Fast conv per-head scales must be 689 * 4 = 2,756 B");
static_assert(kCanonicalHetStateLayout.compressed_total_bytes == 10534724u,
              "Compressed FP32_slow+INT8_SYM_fast+het-conv must be 10,534,724 B (~10.047 MiB)");
static_assert(kCanonicalHetStateLayout.compressed_total_bytes <= kHetStateBudgetCapBytes,
              "Compressed state must fit within 10.10 MiB budget cap");
static_assert(kCanonicalHetStateLayout.baseline_r_max_in_budget(kXtxRingBudgetBytes) == 4u,
              "Uncompressed baseline must give R_max == 4 in 128 MiB");
static_assert(kCanonicalHetStateLayout.fp32_conv_r_max_in_budget(kXtxRingBudgetBytes) == 9u,
              "FP32-conv variant must give R_max == 9 in 128 MiB");
static_assert(kCanonicalHetStateLayout.r_max_in_budget(kXtxRingBudgetBytes) == 12u,
              "Het-conv FP32_slow+INT8_SYM_fast must give R_max == 12 in 128 MiB");
static_assert(kCanonicalHetStateLayout.svd_flops == 0u,
              "Zero-SVD HetState must require 0 SVD FLOPs");

struct HetStateHeadMap {
    std::vector<uint8_t> fast_head_mask; // [total_heads]: 0 = slow FP32, 1 = fast INT8_SYM
    std::vector<int32_t> head_slot;      // [total_heads]: dense index in slow or fast buffer
    int                  slow_count = 0;
    int                  fast_count = 0;
};

inline HetStateStatus build_hetstate_head_map(
    const uint8_t* fast_head_mask,
    int n_heads,
    HetStateHeadMap& out)
{
    out = {};
    if (!fast_head_mask) return HetStateStatus::NullPointer;
    if (n_heads <= 0) return HetStateStatus::InvalidShape;
    out.fast_head_mask.resize(static_cast<size_t>(n_heads));
    out.head_slot.resize(static_cast<size_t>(n_heads));
    for (int h = 0; h < n_heads; ++h) {
        const bool is_fast = (fast_head_mask[h] != 0u);
        out.fast_head_mask[static_cast<size_t>(h)] = is_fast ? 1u : 0u;
        if (is_fast) {
            out.head_slot[static_cast<size_t>(h)] = out.fast_count++;
        } else {
            out.head_slot[static_cast<size_t>(h)] = out.slow_count++;
        }
    }
    return HetStateStatus::Ok;
}

inline int8_t quantize_sym_i8_elem(float x, float inv_scale) noexcept {
    const float qf = std::rint(x * inv_scale);
    const float clamped = std::clamp(qf, -127.0f, 127.0f);
    return static_cast<int8_t>(static_cast<int>(clamped));
}

// Fail-closed per-row symmetric INT8 pack for a single vector of length `len`.
// Zero rows emit scale = 0.0f and all-zero codes (no division by zero, no NaN).
inline HetStateStatus pack_sym_i8_row_cpu(
    const float* src,
    int len,
    int8_t* dst_q,
    float* out_scale) noexcept
{
    if (!src || !dst_q || !out_scale) return HetStateStatus::NullPointer;
    if (len <= 0) return HetStateStatus::InvalidShape;

    float max_abs = 0.0f;
    for (int i = 0; i < len; ++i) {
        const float v = src[i];
        if (!std::isfinite(v)) return HetStateStatus::NonFiniteInput;
        const float av = std::fabs(v);
        if (av > max_abs) max_abs = av;
    }

    if (max_abs == 0.0f) {
        *out_scale = 0.0f;
        std::memset(dst_q, 0, static_cast<size_t>(len));
        return HetStateStatus::Ok;
    }

    const float scale = max_abs / 127.0f;
    const float inv_scale = 127.0f / max_abs;
    *out_scale = scale;
    for (int i = 0; i < len; ++i) {
        dst_q[i] = quantize_sym_i8_elem(src[i], inv_scale);
    }
    return HetStateStatus::Ok;
}

inline HetStateStatus unpack_sym_i8_row_cpu(
    const int8_t* src_q,
    int len,
    float scale,
    float* dst) noexcept
{
    if (!src_q || !dst) return HetStateStatus::NullPointer;
    if (len <= 0) return HetStateStatus::InvalidShape;
    if (!std::isfinite(scale) || scale < 0.0f) return HetStateStatus::InvalidScale;

    if (scale == 0.0f) {
        for (int i = 0; i < len; ++i) dst[i] = 0.0f;
        return HetStateStatus::Ok;
    }
    for (int i = 0; i < len; ++i) {
        dst[i] = static_cast<float>(src_q[i]) * scale;
    }
    return HetStateStatus::Ok;
}

// Fail-closed CPU pack reference for SSM [n_heads, dv, dk] into FP32_slow + INT8_SYM_fast.
// Validates ALL inputs for finiteness before returning Ok. Slow heads are copied bit-identically.
inline HetStateStatus pack_hetstate_ssm_cpu(
    const float* state_f32,
    int n_heads,
    int dv,
    int dk,
    const uint8_t* fast_head_mask,
    const int32_t* head_slot,
    int slow_heads,
    int fast_heads,
    float* slow_ssm_f32,
    int8_t* fast_ssm_q,
    float* fast_ssm_scales) noexcept
{
    if (!state_f32 || !fast_head_mask || !head_slot) return HetStateStatus::NullPointer;
    if (n_heads <= 0 || dv <= 0 || dk <= 0 || slow_heads < 0 || fast_heads < 0 ||
        slow_heads + fast_heads != n_heads) {
        return HetStateStatus::InvalidShape;
    }
    if (slow_heads > 0 && !slow_ssm_f32) return HetStateStatus::NullPointer;
    if (fast_heads > 0 && (!fast_ssm_q || !fast_ssm_scales)) return HetStateStatus::NullPointer;

    const size_t elems_per_head = static_cast<size_t>(dv) * static_cast<size_t>(dk);
    // Validate mask, slots, and finiteness up front so errors leave outputs untouched on bad heads.
    int seen_slow = 0;
    int seen_fast = 0;
    for (int h = 0; h < n_heads; ++h) {
        const bool is_fast = (fast_head_mask[h] != 0u);
        const int32_t slot = head_slot[h];
        if (is_fast) {
            if (slot < 0 || slot >= fast_heads) return HetStateStatus::InvalidMask;
            ++seen_fast;
        } else {
            if (slot < 0 || slot >= slow_heads) return HetStateStatus::InvalidMask;
            ++seen_slow;
        }
        const float* h_ptr = state_f32 + static_cast<size_t>(h) * elems_per_head;
        for (size_t i = 0; i < elems_per_head; ++i) {
            if (!std::isfinite(h_ptr[i])) return HetStateStatus::NonFiniteInput;
        }
    }
    if (seen_slow != slow_heads || seen_fast != fast_heads) return HetStateStatus::InvalidMask;

    for (int h = 0; h < n_heads; ++h) {
        const bool is_fast = (fast_head_mask[h] != 0u);
        const size_t slot = static_cast<size_t>(head_slot[h]);
        const float* h_src = state_f32 + static_cast<size_t>(h) * elems_per_head;
        if (!is_fast) {
            float* h_dst = slow_ssm_f32 + slot * elems_per_head;
            std::memcpy(h_dst, h_src, elems_per_head * sizeof(float));
        } else {
            int8_t* q_dst = fast_ssm_q + slot * elems_per_head;
            float* s_dst  = fast_ssm_scales + slot * static_cast<size_t>(dv);
            for (int r = 0; r < dv; ++r) {
                const HetStateStatus rs = pack_sym_i8_row_cpu(
                    h_src + static_cast<size_t>(r) * static_cast<size_t>(dk),
                    dk,
                    q_dst + static_cast<size_t>(r) * static_cast<size_t>(dk),
                    s_dst + static_cast<size_t>(r));
                if (rs != HetStateStatus::Ok) return rs;
            }
        }
    }
    return HetStateStatus::Ok;
}

// Fail-closed CPU unpack reference for SSM [n_heads, dv, dk] from FP32_slow + INT8_SYM_fast.
inline HetStateStatus unpack_hetstate_ssm_cpu(
    const float* slow_ssm_f32,
    const int8_t* fast_ssm_q,
    const float* fast_ssm_scales,
    int n_heads,
    int dv,
    int dk,
    const uint8_t* fast_head_mask,
    const int32_t* head_slot,
    int slow_heads,
    int fast_heads,
    float* state_f32_out) noexcept
{
    if (!state_f32_out || !fast_head_mask || !head_slot) return HetStateStatus::NullPointer;
    if (n_heads <= 0 || dv <= 0 || dk <= 0 || slow_heads < 0 || fast_heads < 0 ||
        slow_heads + fast_heads != n_heads) {
        return HetStateStatus::InvalidShape;
    }
    if (slow_heads > 0 && !slow_ssm_f32) return HetStateStatus::NullPointer;
    if (fast_heads > 0 && (!fast_ssm_q || !fast_ssm_scales)) return HetStateStatus::NullPointer;

    const size_t elems_per_head = static_cast<size_t>(dv) * static_cast<size_t>(dk);
    for (int h = 0; h < n_heads; ++h) {
        const bool is_fast = (fast_head_mask[h] != 0u);
        const int32_t slot_i = head_slot[h];
        if (is_fast) {
            if (slot_i < 0 || slot_i >= fast_heads) return HetStateStatus::InvalidMask;
            const size_t slot = static_cast<size_t>(slot_i);
            const float* s_src = fast_ssm_scales + slot * static_cast<size_t>(dv);
            for (int r = 0; r < dv; ++r) {
                if (!std::isfinite(s_src[r]) || s_src[r] < 0.0f) return HetStateStatus::InvalidScale;
            }
        } else {
            if (slot_i < 0 || slot_i >= slow_heads) return HetStateStatus::InvalidMask;
        }
    }

    for (int h = 0; h < n_heads; ++h) {
        const bool is_fast = (fast_head_mask[h] != 0u);
        const size_t slot = static_cast<size_t>(head_slot[h]);
        float* h_dst = state_f32_out + static_cast<size_t>(h) * elems_per_head;
        if (!is_fast) {
            const float* h_src = slow_ssm_f32 + slot * elems_per_head;
            std::memcpy(h_dst, h_src, elems_per_head * sizeof(float));
        } else {
            const int8_t* q_src = fast_ssm_q + slot * elems_per_head;
            const float* s_src  = fast_ssm_scales + slot * static_cast<size_t>(dv);
            for (int r = 0; r < dv; ++r) {
                const HetStateStatus rs = unpack_sym_i8_row_cpu(
                    q_src + static_cast<size_t>(r) * static_cast<size_t>(dk),
                    dk,
                    s_src[r],
                    h_dst + static_cast<size_t>(r) * static_cast<size_t>(dk));
                if (rs != HetStateStatus::Ok) return rs;
            }
        }
    }
    return HetStateStatus::Ok;
}

// Fail-closed CPU pack/unpack for het-conv [n_heads, conv_elems_per_head] (per-head scale on fast heads).
inline HetStateStatus pack_hetconv_cpu(
    const float* conv_f32,
    int n_heads,
    int conv_elems_per_head,
    const uint8_t* fast_head_mask,
    const int32_t* head_slot,
    int slow_heads,
    int fast_heads,
    float* slow_conv_f32,
    int8_t* fast_conv_q,
    float* fast_conv_scales) noexcept
{
    if (!conv_f32 || !fast_head_mask || !head_slot) return HetStateStatus::NullPointer;
    if (n_heads <= 0 || conv_elems_per_head <= 0 || slow_heads < 0 || fast_heads < 0 ||
        slow_heads + fast_heads != n_heads) {
        return HetStateStatus::InvalidShape;
    }
    if (slow_heads > 0 && !slow_conv_f32) return HetStateStatus::NullPointer;
    if (fast_heads > 0 && (!fast_conv_q || !fast_conv_scales)) return HetStateStatus::NullPointer;

    const size_t stride = static_cast<size_t>(conv_elems_per_head);
    for (int h = 0; h < n_heads; ++h) {
        const bool is_fast = (fast_head_mask[h] != 0u);
        const int32_t slot_i = head_slot[h];
        if (is_fast ? (slot_i < 0 || slot_i >= fast_heads) : (slot_i < 0 || slot_i >= slow_heads)) {
            return HetStateStatus::InvalidMask;
        }
        const float* h_src = conv_f32 + static_cast<size_t>(h) * stride;
        for (size_t i = 0; i < stride; ++i) {
            if (!std::isfinite(h_src[i])) return HetStateStatus::NonFiniteInput;
        }
    }

    for (int h = 0; h < n_heads; ++h) {
        const bool is_fast = (fast_head_mask[h] != 0u);
        const size_t slot = static_cast<size_t>(head_slot[h]);
        const float* h_src = conv_f32 + static_cast<size_t>(h) * stride;
        if (!is_fast) {
            std::memcpy(slow_conv_f32 + slot * stride, h_src, stride * sizeof(float));
        } else {
            const HetStateStatus rs = pack_sym_i8_row_cpu(
                h_src, conv_elems_per_head,
                fast_conv_q + slot * stride,
                fast_conv_scales + slot);
            if (rs != HetStateStatus::Ok) return rs;
        }
    }
    return HetStateStatus::Ok;
}

inline HetStateStatus unpack_hetconv_cpu(
    const float* slow_conv_f32,
    const int8_t* fast_conv_q,
    const float* fast_conv_scales,
    int n_heads,
    int conv_elems_per_head,
    const uint8_t* fast_head_mask,
    const int32_t* head_slot,
    int slow_heads,
    int fast_heads,
    float* conv_f32_out) noexcept
{
    if (!conv_f32_out || !fast_head_mask || !head_slot) return HetStateStatus::NullPointer;
    if (n_heads <= 0 || conv_elems_per_head <= 0 || slow_heads < 0 || fast_heads < 0 ||
        slow_heads + fast_heads != n_heads) {
        return HetStateStatus::InvalidShape;
    }
    if (slow_heads > 0 && !slow_conv_f32) return HetStateStatus::NullPointer;
    if (fast_heads > 0 && (!fast_conv_q || !fast_conv_scales)) return HetStateStatus::NullPointer;

    const size_t stride = static_cast<size_t>(conv_elems_per_head);
    for (int h = 0; h < n_heads; ++h) {
        const bool is_fast = (fast_head_mask[h] != 0u);
        const int32_t slot_i = head_slot[h];
        if (is_fast) {
            if (slot_i < 0 || slot_i >= fast_heads) return HetStateStatus::InvalidMask;
            if (!std::isfinite(fast_conv_scales[slot_i]) || fast_conv_scales[slot_i] < 0.0f) {
                return HetStateStatus::InvalidScale;
            }
        } else {
            if (slot_i < 0 || slot_i >= slow_heads) return HetStateStatus::InvalidMask;
        }
    }

    for (int h = 0; h < n_heads; ++h) {
        const bool is_fast = (fast_head_mask[h] != 0u);
        const size_t slot = static_cast<size_t>(head_slot[h]);
        float* h_dst = conv_f32_out + static_cast<size_t>(h) * stride;
        if (!is_fast) {
            std::memcpy(h_dst, slow_conv_f32 + slot * stride, stride * sizeof(float));
        } else {
            const HetStateStatus rs = unpack_sym_i8_row_cpu(
                fast_conv_q + slot * stride,
                conv_elems_per_head,
                fast_conv_scales[slot],
                h_dst);
            if (rs != HetStateStatus::Ok) return rs;
        }
    }
    return HetStateStatus::Ok;
}

} // namespace w144c
} // namespace nemochonk
} // namespace hf
