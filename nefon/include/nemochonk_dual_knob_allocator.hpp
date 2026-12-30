#pragma once
// ============================================================================
// Wave-95 Part B: Invention AB — Dual-Knob Compute Allocator (C++20 / HIP-ready)
//
// Ported from nemochonk-lab commit e8fda8a (csrc/nemochonk_dual_knob_allocator.hpp)
// with fail-closed JSON loader certified against:
//   /mnt/models/companions/dual_knob_v75s/dual_knob_policy_v1.json
//
// Couples V4 3x2 SpecDepth (Z4, M in {1, 4}, 0 new HIP graphs, 0 B VRAM) with
// Schur-WSP Thinkingless (alpha_wsp in [0, 1], 224 KiB resident Rank-1 cassette).
//
// Fail-closed guarantees:
//   - Default OFF (`NEFON_DUAL_KNOB_POLICY_PATH=""`, 0 B VRAM, 0 overhead).
//   - NaN/Inf on any runtime input -> {1, 3, 2, true, 0.0f} (full latent depth
//     + ZERO CoT cut!), short-circuiting || / && so quiet_NaN NEVER raises FE_INVALID.
//   - UngatedStaticWsp (-8.0 pp Hard collapse) & LatentOnlyFixed3x1 (Z1 collapse)
//     are PERMANENT HARD KILLS.
//   - AB5 asymmetric safety floor enforced: eps_he <= delta_a / (p_hard * hard_drop).
//   - wsp_loaded == false strictly forces alpha_wsp == 0.0f.
// ============================================================================

#include <bit>
#include <cstdint>
#include <limits>
#include <string>

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string_view>
#include <vector>
#include "json.hpp"
#include "nemochonk_specdepth_policy.hpp"
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#define NEMOCHONK_DUAL_KNOB_HD __host__ __device__
#else
#define NEMOCHONK_DUAL_KNOB_HD
#endif

namespace hf {
namespace nemochonk {
namespace dual_knob {

namespace detail {

NEMOCHONK_DUAL_KNOB_HD constexpr bool is_finite_f32(float x) noexcept {
    // IEEE-754 bit-level check: guarantees FE_INVALID == 0 on quiet_NaN even under Clang -O3
    // (where `(x == x) && (x <= kMax)` can fold to a signaling ordered FP compare).
    return (std::bit_cast<uint32_t>(x) & 0x7F800000u) != 0x7F800000u;
}

NEMOCHONK_DUAL_KNOB_HD constexpr float clamp_unit_f32(float x) noexcept {
    if (!is_finite_f32(x) || x <= 0.0f) {
        return 0.0f;
    }
    return (x >= 1.0f) ? 1.0f : x;
}

}  // namespace detail

inline constexpr uint32_t kSchurWspMaxBytes = 229376u;  // 224 KiB FP32 Rank-1 (8x NoPE-DSA wo)
inline constexpr float kDefaultHardDropPp = 8.0f;
inline constexpr float kDefaultLoopRecurrenceThreshold = 0.95f;
inline constexpr uint64_t kDualKnobPrefixSaltTag = 0x4455414C4B4E4F42ULL;  // "DUALKNOB"

enum class DualKnobMode : uint8_t {
    UnifiedZ4SchurWsp = 0,   // DEFAULT UNCONDITIONAL GO: Z4 M in {1, 4} x Schur-WSP
    Pure4SchurWsp = 1,       // GO: Pure 4-depth fixed M=4 (no M=1 isolation) x Schur-WSP
    UngatedStaticWsp = 2,    // PERMANENT HARD KILL (AB2): -8.0 pp Hard reasoning collapse
    LatentOnlyFixed3x1 = 3,  // PERMANENT HARD KILL (Z1/Z4): 0.70-0.82x recall collapse
};

enum class SignalDomain : uint8_t {
    CalibratedUncertainty01 = 0,  // Default: [0, 1] calibrated halt/uncertainty score (0.08 / 0.55)
    ShannonNats = 1,              // True Shannon entropy in nats (>= 0, e.g. Z's 0.45 / 1.15)
};

enum class ValidationCode : uint8_t {
    Ok = 0,
    RejectedUngatedStaticWsp = 1,
    RejectedLatentOnlyFixed3x1 = 2,
    RejectedUnknownMode = 3,
    RejectedHardCoTSuppression = 4,
    RejectedAb5SafetyFloorViolation = 5,
    RejectedShrinkOnlyEasyK3 = 6,
    InvalidNonFinite = 7,
    InvalidThresholds = 8,
    InvalidProbabilities = 9,
    InvalidAlphaWsp = 10,
    InvalidMicroMacroDepth = 11,
    InvalidTimingAnchor = 12,
    InvalidResourceBudget = 13,
};

struct ValidationResult {
    bool ok = false;
    ValidationCode code = ValidationCode::RejectedUnknownMode;
    const char* message = "uninitialized";

    NEMOCHONK_DUAL_KNOB_HD constexpr explicit operator bool() const noexcept { return ok; }
};

struct DualKnobDecision {
    uint8_t M;
    uint8_t k_micro;
    uint8_t r_macro;
    bool isolate_hard;
    float alpha_wsp;

    NEMOCHONK_DUAL_KNOB_HD constexpr bool operator==(const DualKnobDecision&) const noexcept =
        default;
};

struct Wave83TimingAnchors {
    float m4_base_ms = 8.05f;
    float m4_2x1_ms = 10.54f;
    float m4_v4_ms = 13.02f;
    float m4_3x2_ms = 19.47f;
    float m1_base_ms = 5.70f;
    float m1_2x1_ms = 7.62f;
    float m1_v4_ms = 9.51f;
    float m1_3x2_ms = 15.10f;
    float draft_step_ms = 0.25f;
    float macro_delta_ms = 6.45f;
    float gate_overhead_ms = 0.08f;
};

// Theorem AB1: exact iso-time CoT length L2 = L1 * (tau1 / tau2).
NEMOCHONK_DUAL_KNOB_HD constexpr float ab1_isotime_cot_length(
    float L1,
    float tau1,
    float tau2) noexcept {
    if (!detail::is_finite_f32(L1) || L1 <= 0.0f ||
        !detail::is_finite_f32(tau1) || tau1 <= 0.0f ||
        !detail::is_finite_f32(tau2) || tau2 <= 0.0f) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return L1 * (tau1 / tau2);
}

// Theorem AB2: exact bilinear synergy cross-term delta_L * delta_tau.
NEMOCHONK_DUAL_KNOB_HD constexpr float ab2_bilinear_synergy_delta(
    float delta_L,
    float delta_tau) noexcept {
    if (!detail::is_finite_f32(delta_L) || delta_L < 0.0f ||
        !detail::is_finite_f32(delta_tau) || delta_tau < 0.0f) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return delta_L * delta_tau;
}

// Theorem AB4: exact multiplicative compression factor (1 - delta_d) * (1 - delta_L).
NEMOCHONK_DUAL_KNOB_HD constexpr float ab4_multiplicative_compression_ratio(
    float delta_d,
    float delta_L) noexcept {
    if (!detail::is_finite_f32(delta_d) || delta_d < 0.0f || delta_d >= 1.0f ||
        !detail::is_finite_f32(delta_L) || delta_L < 0.0f || delta_L >= 1.0f) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return (1.0f - delta_d) * (1.0f - delta_L);
}

// Theorem AB5: exact asymmetric fail-closed accuracy safety cutoff delta_A / (p_H * Delta_A).
NEMOCHONK_DUAL_KNOB_HD constexpr float ab5_max_false_easy_rate(
    float delta_a,
    float p_hard,
    float hard_drop) noexcept {
    if (!detail::is_finite_f32(delta_a) || delta_a <= 0.0f ||
        !detail::is_finite_f32(p_hard) || p_hard <= 0.0f || p_hard > 1.0f ||
        !detail::is_finite_f32(hard_drop) || hard_drop <= 0.0f) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return delta_a / (p_hard * hard_drop);
}

// Theorem AB5: exact accuracy regret R_acc = p_H * eps_HE * Delta_A (0 dep on eps_EH).
NEMOCHONK_DUAL_KNOB_HD constexpr float ab5_accuracy_regret(
    float p_hard,
    float eps_he,
    float hard_drop) noexcept {
    if (!detail::is_finite_f32(p_hard) || p_hard <= 0.0f || p_hard > 1.0f ||
        !detail::is_finite_f32(eps_he) || eps_he < 0.0f || eps_he > 1.0f ||
        !detail::is_finite_f32(hard_drop) || hard_drop <= 0.0f) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return p_hard * eps_he * hard_drop;
}

struct DualKnobPolicy {
    DualKnobMode mode = DualKnobMode::UnifiedZ4SchurWsp;
    SignalDomain signal_domain = SignalDomain::CalibratedUncertainty01;
    float h_easy_nats = 0.08f;
    float h_hard_nats = 0.55f;
    float p_hard_threshold = 0.35f;
    float loop_recurrence_threshold = kDefaultLoopRecurrenceThreshold;
    uint8_t easy_k_micro = 1u;
    uint8_t med_k_micro = 3u;
    uint8_t hard_k_micro = 3u;
    uint8_t hard_r_macro = 2u;
    float easy_alpha_wsp = 0.85f;
    float med_alpha_wsp = 0.35f;
    float hard_alpha_wsp = 0.0f;
    float loop_alpha_wsp = 1.00f;
    float ab5_delta_a_pp = 0.05f;
    float ab5_p_hard_prior = 0.25f;
    float ab5_hard_drop_pp = kDefaultHardDropPp;
    float ab5_measured_eps_he = 0.005f;
    uint32_t wsp_bytes = kSchurWspMaxBytes;
    uint32_t extra_vram_bytes = 0u;
    uint8_t new_hip_graphs_required = 0u;
    Wave83TimingAnchors anchors{};

    // O(1), dependency-free, fail-closed dual-knob allocator.
    // Non-finite entropy_nats, p_hard, or loop_recurrence (or hard-killed mode)
    // ALWAYS fails safe to {1, 3, 2, true, 0.0f} (full latent depth + ZERO CoT cut!).
    // When mode == Pure4SchurWsp and inputs are finite, hard tier emits M=4 (no M=1 isolation).
    NEMOCHONK_DUAL_KNOB_HD constexpr DualKnobDecision select_dual_knob(
        float entropy_nats,
        float p_hard,
        bool wsp_loaded,
        float loop_recurrence = 0.0f) const noexcept {
        constexpr DualKnobDecision kFailSafeHard{1u, 3u, 2u, true, 0.0f};

        const bool allowed_mode =
            (mode == DualKnobMode::UnifiedZ4SchurWsp) || (mode == DualKnobMode::Pure4SchurWsp);
        if (!allowed_mode) {
            return kFailSafeHard;
        }

        // Short-circuit || / && with non_finite tested FIRST so quiet_NaN NEVER raises FE_INVALID.
        const bool non_finite =
            (!detail::is_finite_f32(entropy_nats)) ||
            (!detail::is_finite_f32(p_hard)) ||
            (!detail::is_finite_f32(loop_recurrence));
        if (non_finite) {
            return kFailSafeHard;
        }

        const bool is_hard = (entropy_nats >= h_hard_nats) || (p_hard >= p_hard_threshold);
        if (is_hard) {
            if (mode == DualKnobMode::Pure4SchurWsp) {
                return DualKnobDecision{4u, hard_k_micro, hard_r_macro, false, 0.0f};
            }
            return DualKnobDecision{1u, hard_k_micro, hard_r_macro, true, 0.0f};
        }

        const bool is_loop = loop_recurrence > loop_recurrence_threshold;
        const bool is_easy = (!is_loop) && (entropy_nats <= h_easy_nats);

        const uint8_t safe_easy_k = (easy_k_micro == 1u || easy_k_micro == 2u)
                                        ? easy_k_micro
                                        : uint8_t{1u};
        const uint8_t safe_med_k = (med_k_micro >= 1u && med_k_micro <= 3u)
                                       ? med_k_micro
                                       : uint8_t{3u};

        const uint8_t non_loop_k = is_easy ? safe_easy_k : safe_med_k;
        const uint8_t out_k = is_loop ? uint8_t{1u} : non_loop_k;

        const float non_loop_alpha = is_easy ? detail::clamp_unit_f32(easy_alpha_wsp)
                                             : detail::clamp_unit_f32(med_alpha_wsp);
        const float raw_alpha = is_loop ? detail::clamp_unit_f32(loop_alpha_wsp) : non_loop_alpha;
        const float out_alpha = wsp_loaded ? raw_alpha : 0.0f;

        return DualKnobDecision{4u, out_k, 1u, false, out_alpha};
    }
};

NEMOCHONK_DUAL_KNOB_HD constexpr ValidationResult validate_policy_fail_closed(
    const DualKnobPolicy& policy) noexcept {
    if (policy.mode == DualKnobMode::UngatedStaticWsp) {
        return ValidationResult{
            false,
            ValidationCode::RejectedUngatedStaticWsp,
            "HARD KILL (AB2): UngatedStaticWsp destroys -8.0 pp on hard Math/Lean/Code",
        };
    }
    if (policy.mode == DualKnobMode::LatentOnlyFixed3x1) {
        return ValidationResult{
            false,
            ValidationCode::RejectedLatentOnlyFixed3x1,
            "HARD KILL (Z1/Z4): LatentOnlyFixed3x1 collapses to 0.70-0.82x recall",
        };
    }
    if (policy.mode != DualKnobMode::UnifiedZ4SchurWsp &&
        policy.mode != DualKnobMode::Pure4SchurWsp) {
        return ValidationResult{
            false,
            ValidationCode::RejectedUnknownMode,
            "Rejected unknown DualKnobMode",
        };
    }

    if (!detail::is_finite_f32(policy.h_easy_nats) ||
        !detail::is_finite_f32(policy.h_hard_nats) ||
        !detail::is_finite_f32(policy.p_hard_threshold) ||
        !detail::is_finite_f32(policy.loop_recurrence_threshold) ||
        !detail::is_finite_f32(policy.easy_alpha_wsp) ||
        !detail::is_finite_f32(policy.med_alpha_wsp) ||
        !detail::is_finite_f32(policy.hard_alpha_wsp) ||
        !detail::is_finite_f32(policy.loop_alpha_wsp) ||
        !detail::is_finite_f32(policy.ab5_delta_a_pp) ||
        !detail::is_finite_f32(policy.ab5_p_hard_prior) ||
        !detail::is_finite_f32(policy.ab5_hard_drop_pp) ||
        !detail::is_finite_f32(policy.ab5_measured_eps_he)) {
        return ValidationResult{
            false,
            ValidationCode::InvalidNonFinite,
            "Non-finite policy parameter",
        };
    }

    const auto& a = policy.anchors;
    if (!detail::is_finite_f32(a.m4_base_ms) || a.m4_base_ms <= 0.0f ||
        !detail::is_finite_f32(a.m4_2x1_ms) || a.m4_2x1_ms <= a.m4_base_ms ||
        !detail::is_finite_f32(a.m4_v4_ms) || a.m4_v4_ms <= a.m4_2x1_ms ||
        !detail::is_finite_f32(a.m4_3x2_ms) || a.m4_3x2_ms <= a.m4_v4_ms ||
        !detail::is_finite_f32(a.m1_base_ms) || a.m1_base_ms <= 0.0f ||
        !detail::is_finite_f32(a.m1_2x1_ms) || a.m1_2x1_ms <= a.m1_base_ms ||
        !detail::is_finite_f32(a.m1_v4_ms) || a.m1_v4_ms <= a.m1_2x1_ms ||
        !detail::is_finite_f32(a.m1_3x2_ms) || a.m1_3x2_ms <= a.m1_v4_ms ||
        !detail::is_finite_f32(a.draft_step_ms) || a.draft_step_ms <= 0.0f ||
        !detail::is_finite_f32(a.macro_delta_ms) || a.macro_delta_ms <= 0.0f ||
        !detail::is_finite_f32(a.gate_overhead_ms) || a.gate_overhead_ms < 0.0f) {
        return ValidationResult{
            false,
            ValidationCode::InvalidTimingAnchor,
            "Invalid Wave-83 silicon timing anchor",
        };
    }

    if (policy.wsp_bytes > kSchurWspMaxBytes ||
        policy.extra_vram_bytes != 0u ||
        policy.new_hip_graphs_required != 0u) {
        return ValidationResult{
            false,
            ValidationCode::InvalidResourceBudget,
            "Require wsp_bytes <= 229376, extra_vram_bytes == 0, new_hip_graphs_required == 0",
        };
    }

    if (policy.signal_domain != SignalDomain::CalibratedUncertainty01 &&
        policy.signal_domain != SignalDomain::ShannonNats) {
        return ValidationResult{
            false,
            ValidationCode::InvalidThresholds,
            "Rejected unknown SignalDomain",
        };
    }
    if (policy.h_easy_nats < 0.0f || policy.h_hard_nats < policy.h_easy_nats) {
        return ValidationResult{
            false,
            ValidationCode::InvalidThresholds,
            "Require 0 <= h_easy_nats <= h_hard_nats",
        };
    }
    if (policy.signal_domain == SignalDomain::CalibratedUncertainty01 &&
        (policy.h_easy_nats > 1.0f || policy.h_hard_nats > 1.0f)) {
        return ValidationResult{
            false,
            ValidationCode::InvalidThresholds,
            "SignalDomain::CalibratedUncertainty01 requires 0 <= h_easy_nats <= h_hard_nats <= 1 (use ShannonNats for Z-style nats)",
        };
    }
    if (policy.p_hard_threshold <= 0.0f || policy.p_hard_threshold > 1.0f ||
        policy.loop_recurrence_threshold <= 0.0f || policy.loop_recurrence_threshold > 1.0f) {
        return ValidationResult{
            false,
            ValidationCode::InvalidProbabilities,
            "Require p_hard_threshold and loop_recurrence_threshold in (0, 1]",
        };
    }

    if (policy.hard_alpha_wsp != 0.0f) {
        return ValidationResult{
            false,
            ValidationCode::RejectedHardCoTSuppression,
            "HARD KILL (AB2): hard_alpha_wsp must be strictly 0.0f",
        };
    }
    if (policy.easy_alpha_wsp < 0.0f || policy.easy_alpha_wsp > 1.0f ||
        policy.med_alpha_wsp < 0.0f || policy.med_alpha_wsp > 1.0f ||
        policy.loop_alpha_wsp < 0.0f || policy.loop_alpha_wsp > 1.0f) {
        return ValidationResult{
            false,
            ValidationCode::InvalidAlphaWsp,
            "Require easy/med/loop alpha_wsp in [0, 1]",
        };
    }

    if (policy.hard_k_micro != 3u || policy.hard_r_macro != 2u ||
        policy.med_k_micro < 1u || policy.med_k_micro > 3u) {
        return ValidationResult{
            false,
            ValidationCode::InvalidMicroMacroDepth,
            "Require hard_k_micro=3, hard_r_macro=2, med_k_micro in {1, 2, 3}",
        };
    }
    if (policy.mode == DualKnobMode::UnifiedZ4SchurWsp && policy.easy_k_micro == 3u) {
        return ValidationResult{
            false,
            ValidationCode::RejectedShrinkOnlyEasyK3,
            "HARD KILL (Z1): UnifiedZ4SchurWsp with easy_k_micro=3 degenerates to fixed 3x1",
        };
    }
    if (policy.easy_k_micro != 1u && policy.easy_k_micro != 2u) {
        return ValidationResult{
            false,
            ValidationCode::InvalidMicroMacroDepth,
            "Require easy_k_micro in {1, 2}",
        };
    }

    const float max_eps_he = ab5_max_false_easy_rate(
        policy.ab5_delta_a_pp, policy.ab5_p_hard_prior, policy.ab5_hard_drop_pp);
    if (!detail::is_finite_f32(max_eps_he) ||
        policy.ab5_measured_eps_he < 0.0f ||
        policy.ab5_measured_eps_he > max_eps_he) {
        return ValidationResult{
            false,
            ValidationCode::RejectedAb5SafetyFloorViolation,
            "AB5 safety floor violated: eps_HE > delta_A / (p_H * Delta_A)",
        };
    }

    return ValidationResult{true, ValidationCode::Ok, "ok"};
}

NEMOCHONK_DUAL_KNOB_HD constexpr DualKnobDecision select_dual_knob(
    const DualKnobPolicy& policy,
    float entropy_nats,
    float p_hard,
    bool wsp_loaded,
    float loop_recurrence = 0.0f) noexcept {
    return policy.select_dual_knob(entropy_nats, p_hard, wsp_loaded, loop_recurrence);
}

NEMOCHONK_DUAL_KNOB_HD constexpr DualKnobPolicy make_default_unified_z4_policy() noexcept {
    return DualKnobPolicy{};
}

NEMOCHONK_DUAL_KNOB_HD constexpr DualKnobPolicy make_default_pure4_policy() noexcept {
    DualKnobPolicy p{};
    p.mode = DualKnobMode::Pure4SchurWsp;
    return p;
}

// ----------------------------------------------------------------------------
// Host-only Fail-Closed JSON Loader & SpecDepth Bridge (0 B VRAM)
// ----------------------------------------------------------------------------
struct DualKnobLoadedPolicy {
    bool           loaded = false;
    bool           enabled = false;
    std::string    config_sha256;
    uint64_t       config_sha256_lo64 = 0ULL;
    std::string    effective_mode;
    bool           has_logreg = false;
    float          logreg_a = 0.0f;
    float          logreg_b = 0.0f;
    bool           wsp_loaded = false;          // strictly false until Schur-WSP cassette resident
    bool           allow_persistent = false;
    bool           macro_r2_available = false;
    int            max_k_micro_available = 3;
    DualKnobPolicy policy{};

    uint64_t prefix_isolation_salt() const noexcept {
        return enabled ? (kDualKnobPrefixSaltTag ^ config_sha256_lo64) : 0ULL;
    }
};

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

namespace json_detail {

inline bool read_f32(const nlohmann::json& obj, const char* key, float& out, std::string& err) {
    if (!obj.contains(key) || !obj[key].is_number() || obj[key].is_boolean()) {
        err = std::string("field '") + key + "' must be a finite number";
        return false;
    }
    const double v = obj[key].get<double>();
    if (!std::isfinite(v)) {
        err = std::string("field '") + key + "' must be finite";
        return false;
    }
    const float f = static_cast<float>(v);
    if (!detail::is_finite_f32(f)) {
        err = std::string("field '") + key + "' overflows float32";
        return false;
    }
    out = f;
    return true;
}

inline bool read_u32(const nlohmann::json& obj, const char* key, uint32_t& out, std::string& err) {
    if (!obj.contains(key) ||
        (!obj[key].is_number_unsigned() && !obj[key].is_number_integer()) ||
        obj[key].is_boolean()) {
        err = std::string("field '") + key + "' must be an unsigned integer";
        return false;
    }
    if (obj[key].is_number_integer() && obj[key].get<int64_t>() < 0) {
        err = std::string("field '") + key + "' must be non-negative";
        return false;
    }
    const uint64_t v = obj[key].get<uint64_t>();
    if (v > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        err = std::string("field '") + key + "' overflows uint32";
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

inline bool read_u8(const nlohmann::json& obj, const char* key, uint8_t& out, std::string& err) {
    uint32_t tmp = 0u;
    if (!read_u32(obj, key, tmp, err)) return false;
    if (tmp > 255u) {
        err = std::string("field '") + key + "' overflows uint8";
        return false;
    }
    out = static_cast<uint8_t>(tmp);
    return true;
}

inline bool parse_mode_str(std::string_view s, DualKnobMode& out) noexcept {
    if (s == "unified_z4_schur_wsp") { out = DualKnobMode::UnifiedZ4SchurWsp; return true; }
    if (s == "pure4_schur_wsp")      { out = DualKnobMode::Pure4SchurWsp; return true; }
    if (s == "ungated_static_wsp")   { out = DualKnobMode::UngatedStaticWsp; return true; }
    if (s == "latent_only_fixed_3x1"){ out = DualKnobMode::LatentOnlyFixed3x1; return true; }
    return false;
}

inline float sigmoid_f32(float x) noexcept {
    if (!detail::is_finite_f32(x)) return std::numeric_limits<float>::quiet_NaN();
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

}  // namespace json_detail

inline bool parse_dual_knob_policy_json(
    const std::string& json_text,
    DualKnobLoadedPolicy& out,
    std::string& err)
{
    out = DualKnobLoadedPolicy{};
    err.clear();

    const nlohmann::json j = nlohmann::json::parse(json_text, /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (j.is_discarded() || !j.is_object()) {
        err = "invalid JSON or root is not an object";
        return false;
    }

    if (!j.contains("schema_version") || !j["schema_version"].is_string() ||
        j["schema_version"].get<std::string>() != "nemochonk_dual_knob_policy_v1") {
        err = "unsupported schema_version (expected 'nemochonk_dual_knob_policy_v1')";
        return false;
    }
    if (!j.contains("config_sha256") || !j["config_sha256"].is_string() ||
        !specdepth::is_lower_hex_64(j["config_sha256"].get<std::string>())) {
        err = "config_sha256 must be 64 lowercase hex characters";
        return false;
    }
    if (!j.contains("effective_mode") || !j["effective_mode"].is_string()) {
        err = "missing effective_mode string";
        return false;
    }

    DualKnobLoadedPolicy loaded{};
    loaded.config_sha256 = j["config_sha256"].get<std::string>();
    loaded.config_sha256_lo64 = specdepth::parse_hex_lo64(loaded.config_sha256);
    loaded.effective_mode = j["effective_mode"].get<std::string>();
    if (!json_detail::parse_mode_str(loaded.effective_mode, loaded.policy.mode)) {
        err = "unknown effective_mode: " + loaded.effective_mode;
        return false;
    }

    if (j.contains("requested_mode")) {
        if (!j["requested_mode"].is_string()) {
            err = "requested_mode must be a string";
            return false;
        }
        DualKnobMode req_mode = DualKnobMode::UngatedStaticWsp;
        if (!json_detail::parse_mode_str(j["requested_mode"].get<std::string>(), req_mode)) {
            err = "unknown requested_mode";
            return false;
        }
        if (req_mode == DualKnobMode::UngatedStaticWsp ||
            req_mode == DualKnobMode::LatentOnlyFixed3x1) {
            err = "requested_mode is a permanently killed policy";
            return false;
        }
    }

    // Strict allowed_M == [1, 4].
    if (!j.contains("allowed_M") || !j["allowed_M"].is_array()) {
        err = "missing allowed_M array";
        return false;
    }
    std::vector<int> allowed_m;
    for (const auto& el : j["allowed_M"]) {
        if (!el.is_number_integer() || el.is_boolean()) {
            err = "allowed_M entries must be integers";
            return false;
        }
        allowed_m.push_back(el.get<int>());
    }
    if (allowed_m.size() != 2u || allowed_m[0] != 1 || allowed_m[1] != 4) {
        err = "allowed_M must be strictly [1, 4]";
        return false;
    }

    if (!json_detail::read_u32(j, "wsp_bytes", loaded.policy.wsp_bytes, err) ||
        !json_detail::read_u32(j, "extra_vram_bytes", loaded.policy.extra_vram_bytes, err) ||
        !json_detail::read_u8(j, "new_hip_graphs_required", loaded.policy.new_hip_graphs_required, err)) {
        return false;
    }

    if (!j.contains("silicon_model") || !j["silicon_model"].is_object()) {
        err = "missing silicon_model object";
        return false;
    }
    const auto& sm = j["silicon_model"];
    auto& a = loaded.policy.anchors;
    if (!json_detail::read_f32(sm, "m4_base_ms", a.m4_base_ms, err) ||
        !json_detail::read_f32(sm, "m4_2x1_ms", a.m4_2x1_ms, err) ||
        !json_detail::read_f32(sm, "m4_v4_ms", a.m4_v4_ms, err) ||
        !json_detail::read_f32(sm, "m4_3x2_ms", a.m4_3x2_ms, err) ||
        !json_detail::read_f32(sm, "m1_base_ms", a.m1_base_ms, err) ||
        !json_detail::read_f32(sm, "m1_2x1_ms", a.m1_2x1_ms, err) ||
        !json_detail::read_f32(sm, "m1_v4_ms", a.m1_v4_ms, err) ||
        !json_detail::read_f32(sm, "m1_3x2_ms", a.m1_3x2_ms, err) ||
        !json_detail::read_f32(sm, "draft_step_ms", a.draft_step_ms, err) ||
        !json_detail::read_f32(sm, "macro_delta_ms", a.macro_delta_ms, err) ||
        !json_detail::read_f32(sm, "gate_overhead_ms", a.gate_overhead_ms, err)) {
        return false;
    }

    if (!j.contains("thresholds") || !j["thresholds"].is_object()) {
        err = "missing thresholds object";
        return false;
    }
    const auto& th = j["thresholds"];
    if (th.contains("signal_domain")) {
        if (!th["signal_domain"].is_string()) {
            err = "thresholds.signal_domain must be a string";
            return false;
        }
        const std::string sd = th["signal_domain"].get<std::string>();
        if (sd == "calibrated_uncertainty_01") {
            loaded.policy.signal_domain = SignalDomain::CalibratedUncertainty01;
        } else if (sd == "shannon_nats") {
            loaded.policy.signal_domain = SignalDomain::ShannonNats;
        } else {
            err = "unknown thresholds.signal_domain: " + sd;
            return false;
        }
    }
    if (!json_detail::read_f32(th, "h_easy_nats", loaded.policy.h_easy_nats, err) ||
        !json_detail::read_f32(th, "h_hard_nats", loaded.policy.h_hard_nats, err) ||
        !json_detail::read_f32(th, "p_hard_threshold", loaded.policy.p_hard_threshold, err) ||
        !json_detail::read_f32(th, "loop_recurrence_threshold", loaded.policy.loop_recurrence_threshold, err) ||
        !json_detail::read_u8(th, "easy_k_micro", loaded.policy.easy_k_micro, err) ||
        !json_detail::read_u8(th, "med_k_micro", loaded.policy.med_k_micro, err) ||
        !json_detail::read_u8(th, "hard_k_micro", loaded.policy.hard_k_micro, err) ||
        !json_detail::read_u8(th, "hard_r_macro", loaded.policy.hard_r_macro, err) ||
        !json_detail::read_f32(th, "easy_alpha_wsp", loaded.policy.easy_alpha_wsp, err) ||
        !json_detail::read_f32(th, "med_alpha_wsp", loaded.policy.med_alpha_wsp, err) ||
        !json_detail::read_f32(th, "hard_alpha_wsp", loaded.policy.hard_alpha_wsp, err) ||
        !json_detail::read_f32(th, "loop_alpha_wsp", loaded.policy.loop_alpha_wsp, err)) {
        return false;
    }
    if (th.contains("logreg_a") || th.contains("logreg_b")) {
        if (!json_detail::read_f32(th, "logreg_a", loaded.logreg_a, err) ||
            !json_detail::read_f32(th, "logreg_b", loaded.logreg_b, err)) {
            return false;
        }
        const float p_at_hard = json_detail::sigmoid_f32(
            loaded.logreg_a * loaded.policy.h_hard_nats + loaded.logreg_b);
        if (!detail::is_finite_f32(p_at_hard) ||
            std::fabs(p_at_hard - loaded.policy.p_hard_threshold) > 1e-4f) {
            err = "thresholds.logreg_a/b disagree with p_hard_threshold at h_hard_nats";
            return false;
        }
        loaded.has_logreg = true;
    }

    if (!j.contains("ab5_safety_floor") || !j["ab5_safety_floor"].is_object()) {
        err = "missing ab5_safety_floor object";
        return false;
    }
    const auto& sf = j["ab5_safety_floor"];
    if (!sf.contains("passes_safety_floor") || !sf["passes_safety_floor"].is_boolean() ||
        !sf["passes_safety_floor"].get<bool>()) {
        err = "ab5_safety_floor.passes_safety_floor must be true";
        return false;
    }
    if (!json_detail::read_f32(sf, "delta_a_pp", loaded.policy.ab5_delta_a_pp, err) ||
        !json_detail::read_f32(sf, "p_hard_prior", loaded.policy.ab5_p_hard_prior, err) ||
        !json_detail::read_f32(sf, "hard_drop_pp", loaded.policy.ab5_hard_drop_pp, err) ||
        !json_detail::read_f32(sf, "measured_false_easy_rate", loaded.policy.ab5_measured_eps_he, err)) {
        return false;
    }
    if (sf.contains("max_false_easy_rate")) {
        float j_max_eps = 0.0f;
        if (!json_detail::read_f32(sf, "max_false_easy_rate", j_max_eps, err)) {
            return false;
        }
        const float calc_max_eps = ab5_max_false_easy_rate(
            loaded.policy.ab5_delta_a_pp, loaded.policy.ab5_p_hard_prior, loaded.policy.ab5_hard_drop_pp);
        if (!detail::is_finite_f32(calc_max_eps) || std::fabs(calc_max_eps - j_max_eps) > 1e-4f) {
            err = "ab5_safety_floor.max_false_easy_rate disagrees with delta_a/(p_hard*hard_drop)";
            return false;
        }
    }

    const ValidationResult vr = validate_policy_fail_closed(loaded.policy);
    if (!vr.ok) {
        err = vr.message ? std::string(vr.message) : "validate_policy_fail_closed rejected policy";
        return false;
    }

    loaded.wsp_loaded = false;  // Strictly OFF until Schur-WSP Rank-1 cassette is resident.
    loaded.loaded = true;
    loaded.enabled = true;
    out = std::move(loaded);
    return true;
}

inline bool load_dual_knob_policy_json(
    const std::string& path,
    DualKnobLoadedPolicy& out,
    std::string& err)
{
    out = DualKnobLoadedPolicy{};
    err.clear();
    if (path.empty()) {
        err = "empty policy path";
        return false;
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "cannot open policy file '" + path + "'";
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (!ifs.good() && !ifs.eof()) {
        err = "failed reading policy file '" + path + "'";
        return false;
    }
    return parse_dual_knob_policy_json(oss.str(), out, err);
}

// Bridges DualKnobLoadedPolicy cleanly into SpecDepthDecision for NemoChonkServer.
// Fail-closed: returns applied=false when disabled, bypassed, or missing MTP draft probs.
inline specdepth::SpecDepthDecision decide_dual_knob_round(
    const DualKnobLoadedPolicy& lp,
    const specdepth::SpecDepthInput& in,
    float loop_recurrence = 0.0f,
    DualKnobDecision* out_raw = nullptr) noexcept
{
    specdepth::SpecDepthDecision res{};
    if (!lp.enabled || in.bypass_active || in.effort_is_none ||
        (in.persistent_mode && !lp.allow_persistent)) {
        return res;
    }
    if (!in.mtp_draft_source || in.p1 == nullptr || in.p1_count <= 0) {
        return res;
    }

    float signal = std::numeric_limits<float>::quiet_NaN();
    float p_hard = std::numeric_limits<float>::quiet_NaN();
    const float p1_0 = in.p1[0];
    if (detail::is_finite_f32(p1_0)) {
        const float p_clamped = detail::clamp_unit_f32(p1_0);
        if (lp.policy.signal_domain == SignalDomain::CalibratedUncertainty01) {
            signal = 1.0f - p_clamped;
        } else {
            signal = specdepth::h_min_from_p1(p_clamped);
        }
        p_hard = lp.has_logreg
            ? json_detail::sigmoid_f32(lp.logreg_a * signal + lp.logreg_b)
            : ((signal >= lp.policy.h_hard_nats) ? 1.0f : 0.0f);
    }

    const DualKnobDecision raw = lp.policy.select_dual_knob(
        signal, p_hard, lp.wsp_loaded, loop_recurrence);
    if (out_raw != nullptr) {
        *out_raw = raw;
    }

    const int eff_k = std::clamp(std::min<int>(raw.k_micro, lp.max_k_micro_available), 1, 3);
    const int eff_r = (lp.macro_r2_available && raw.r_macro >= 2u) ? 2 : 1;

    res.applied = true;
    res.k_micro_override = eff_k;
    res.r_macro_override = eff_r;
    res.h0 = detail::is_finite_f32(signal) ? signal : 0.0f;
    res.h_round = res.h0;
    res.p_hard_0 = detail::is_finite_f32(p_hard) ? p_hard : 1.0f;
    res.p_hard_round = res.p_hard_0;

    if (raw.M == 1u) {
        res.route = specdepth::SpecDepthRoute::Hard_3x2_M1;
        res.eff_dk = 0;
        res.evict_v4_tier_override = (eff_r >= 2) ? 2 : 1;
    } else if (raw.r_macro >= 2u) {
        res.route = specdepth::SpecDepthRoute::Hard_3x2_M4;
        res.eff_dk = std::clamp(in.dk, 0, 3);
        res.evict_v4_tier_override = (eff_r >= 2) ? 2 : 1;
    } else if (raw.k_micro <= 1u) {
        res.route = specdepth::SpecDepthRoute::Easy_1x1_M4;
        res.eff_dk = std::clamp(in.dk, 0, 3);
        res.evict_v4_tier_override = 0;
    } else {
        res.route = specdepth::SpecDepthRoute::Med_3x1_M4;
        res.eff_dk = std::clamp(in.dk, 0, 3);
        res.evict_v4_tier_override = 1;
    }
    return res;
}

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

}  // namespace dual_knob
}  // namespace nemochonk
}  // namespace hf
