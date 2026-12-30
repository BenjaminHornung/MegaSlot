#pragma once
// Invention AD: Grammar-Forced Zero-Verify Speculative Amplification (C++20 / HIP-ready).
//
// Zero external dependencies. Matches:
//   - docs/audits/overnight_inventions_2026_12_29/n11_5_neon_frontier_ad_ae_af.md (Invention AD)
//   - docs/audits/overnight_inventions_2026_12_29/CoreV8Wave11FrontierProofs.lean (AD1-AD5)
//   - scripts/opt_grammar_forced_spec_pack.py
//
// Verdicts enforced fail-closed:
//   - M4ZeroGraphPack       : DEFAULT, UNCONDITIONAL GO (M=4 Wave-83, 0 new HIP graphs, 0 B VRAM)
//   - PrefillJumpForcedOnly : CONDITIONAL GO (M_jump in [5, 16] ONLY on L_g >= 4 forced runs,
//                             fails closed to M4ZeroGraphPack if !prefill_jump_certified ||
//                             prefill_dispatch_ms >= 0.30f)
//   - UncertainMGt4         : PERMANENT HARD KILL (Hard Kill #17 & Theorem AD5)
//   - SkipKvGdpUpdate       : PERMANENT HARD KILL (corrupts 32L GDP-H3 & 8L NoPE-DSA state)

#include <cstdint>
#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define NEMOCHONK_GSPEC_HD __host__ __device__
#else
#define NEMOCHONK_GSPEC_HD
#endif

namespace nemochonk::grammar_spec {

namespace detail {

NEMOCHONK_GSPEC_HD constexpr bool is_finite_f32(float x) noexcept {
    // IEEE-754 finite check usable in C++20 constexpr and HIP/CUDA device code.
    constexpr float kMax = std::numeric_limits<float>::max();
    return (x == x) && (x <= kMax) && (x >= -kMax);
}

NEMOCHONK_GSPEC_HD constexpr float clamp_prob_fail_safe(float alpha) noexcept {
    if (!is_finite_f32(alpha) || alpha < 0.0f) {
        return 0.0f;
    }
    return (alpha > 1.0f) ? 1.0f : alpha;
}

NEMOCHONK_GSPEC_HD constexpr float expected_extra_free_tokens(
    float alpha_free,
    uint8_t n_free_slots) noexcept {
    float total = 0.0f;
    float p_alive = 1.0f;
    for (uint8_t i = 0u; i < n_free_slots; ++i) {
        p_alive *= alpha_free;
        total += p_alive;
    }
    return total;
}

}  // namespace detail

// Exact Wave-83 RX 7900 XTX silicon anchors & AD policy bounds.
inline constexpr float kM4BaseMs = 8.05f;
inline constexpr float kM4V4Ms = 13.02f;
inline constexpr float kDraftStepMs = 0.25f;
inline constexpr float kPrefillDispatchMaxMs = 0.30f;
inline constexpr uint8_t kVerifyM = 4u;
inline constexpr uint8_t kVerifyK = 3u;
inline constexpr uint8_t kPrefillJumpMinForcedRun = 4u;
inline constexpr uint8_t kPrefillJumpMaxM = 16u;

// MoE-union model constants (Theorem AD5, anchored to M=4 8.05 ms & M=16 17.62 ms).
inline constexpr float kMoeNumExperts = 512.0f;
inline constexpr float kMoeTopK = 10.0f;

enum class GrammarPackMode : uint8_t {
    M4ZeroGraphPack = 0,        // DEFAULT, UNCONDITIONAL GO: existing Wave-83 M=4 graph
    PrefillJumpForcedOnly = 1,  // CONDITIONAL GO: M_jump in [5, 16] on L_g >= 4 forced runs only
    UncertainMGt4 = 2,          // PERMANENT HARD KILL (Hard Kill #17 & Theorem AD5)
    SkipKvGdpUpdate = 3,        // PERMANENT HARD KILL (corrupts 32L GDP-H3 & 8L NoPE-DSA state)
};

enum class ValidationCode : uint8_t {
    Ok = 0,
    RejectedUncertainMGt4 = 1,
    RejectedSkipKvGdpUpdate = 2,
    RejectedUnknownMode = 3,
    RejectedPrefillDispatchOverhead = 4,
    InvalidTimingAnchor = 5,
    InvalidBatchBounds = 6,
    InvalidNonFinite = 7,
};

struct ValidationResult {
    bool ok = false;
    ValidationCode code = ValidationCode::RejectedUnknownMode;
    const char* message = "uninitialized";

    NEMOCHONK_GSPEC_HD constexpr explicit operator bool() const noexcept { return ok; }
};

struct PackDecision {
    uint8_t M_verify = kVerifyM;
    uint8_t n_forced = 0u;
    uint8_t n_mtp_draft = kVerifyK;
    bool early_flush = false;
    bool use_prefill_jump = false;

    // P1-9d: explicit valid/pad slot counts so early_flush (M=4, valid=2..3) masks 32L GDP-H3 pads.
    NEMOCHONK_GSPEC_HD constexpr uint8_t valid_batch_tokens() const noexcept {
        return static_cast<uint8_t>(1u + n_forced + n_mtp_draft);
    }

    NEMOCHONK_GSPEC_HD constexpr uint8_t pad_tokens() const noexcept {
        return (M_verify >= valid_batch_tokens())
                   ? static_cast<uint8_t>(M_verify - valid_batch_tokens())
                   : uint8_t{0u};
    }

    NEMOCHONK_GSPEC_HD constexpr bool requires_gdp_h3_pad_mask() const noexcept {
        return pad_tokens() > 0u;
    }

    NEMOCHONK_GSPEC_HD constexpr bool operator==(const PackDecision&) const noexcept = default;
};

// Theorem AD4 exact Early-Flush indifference threshold:
//   E_crit = (d_g + 1) * (n_mtp * c_d) / T_ver
// Returns NaN on invalid or non-finite inputs.
NEMOCHONK_GSPEC_HD constexpr float compute_ad4_early_flush_cutoff(
    uint32_t d_g,
    uint32_t n_mtp,
    float draft_step_ms,
    float verify_ms) noexcept {
    if (d_g < 1u || n_mtp < 1u || !detail::is_finite_f32(draft_step_ms) ||
        draft_step_ms <= 0.0f || !detail::is_finite_f32(verify_ms) || verify_ms <= 0.0f) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float guaranteed = static_cast<float>(d_g + 1u);
    const float draft_cost_ms = static_cast<float>(n_mtp) * draft_step_ms;
    return (guaranteed * draft_cost_ms) / verify_ms;
}

// Theorem AD4 sharp <-> Early-Flush decision:
//   Zero-MTP Early-Flush ((d_g + 1) / T_ver) strictly beats paying n_mtp MTP draft calls
//   for e_extra expected extra accepted tokens IF AND ONLY IF:
//     e_extra < (d_g + 1) * (n_mtp * c_d) / T_ver.
// Non-finite e_extra fails safe to true (early flush without wasted MTP calls).
NEMOCHONK_GSPEC_HD constexpr bool should_early_flush_ad4(
    uint32_t d_g,
    uint32_t n_mtp,
    float e_extra,
    float draft_step_ms,
    float verify_ms) noexcept {
    if (d_g < 1u || n_mtp < 1u) {
        return false;
    }
    const float e_crit = compute_ad4_early_flush_cutoff(d_g, n_mtp, draft_step_ms, verify_ms);
    if (!detail::is_finite_f32(e_crit)) {
        return false;
    }
    if (!detail::is_finite_f32(e_extra)) {
        return true;
    }
    return e_extra < e_crit;
}

// Theorem AD1: expected accepted tokens for unconstrained K-draft spec decode.
NEMOCHONK_GSPEC_HD constexpr float expected_acc_std_ad1(float alpha, uint32_t k_draft) noexcept {
    const float a = detail::clamp_prob_fail_safe(alpha);
    float sum = 0.0f;
    float pow_a = 1.0f;
    for (uint32_t j = 0u; j <= k_draft; ++j) {
        sum += pow_a;
        pow_a *= a;
    }
    return sum;
}

// Theorem AD1: expected accepted tokens with d_g leading grammar-forced tokens.
NEMOCHONK_GSPEC_HD constexpr float expected_acc_lead_ad1(
    float alpha,
    uint32_t k_draft,
    uint32_t d_g) noexcept {
    const uint32_t capped_d = (d_g > k_draft) ? k_draft : d_g;
    return static_cast<float>(capped_d) + expected_acc_std_ad1(alpha, k_draft - capped_d);
}

// Theorem AD5: expected unique MoE experts activated across M tokens:
//   U(M) = E * (1 - (1 - k / E)^M).
NEMOCHONK_GSPEC_HD constexpr float compute_moe_union_ad5(
    uint32_t batch_m,
    float num_experts = kMoeNumExperts,
    float top_k = kMoeTopK) noexcept {
    if (batch_m == 0u || !detail::is_finite_f32(num_experts) || num_experts <= 0.0f ||
        !detail::is_finite_f32(top_k) || top_k <= 0.0f || top_k >= num_experts) {
        return 0.0f;
    }
    const float r = 1.0f - (top_k / num_experts);
    float pow_r = 1.0f;
    for (uint32_t i = 0u; i < batch_m; ++i) {
        pow_r *= r;
    }
    return num_experts * (1.0f - pow_r);
}

struct GrammarPackConfig {
    GrammarPackMode mode = GrammarPackMode::M4ZeroGraphPack;
    float m4_base_ms = kM4BaseMs;
    float m4_v4_ms = kM4V4Ms;
    float draft_step_ms = kDraftStepMs;
    float prefill_dispatch_ms = 0.0f;
    float prefill_dispatch_max_ms = kPrefillDispatchMaxMs;
    uint8_t k_draft_slots = kVerifyK;  // MTP speculative draft slots (K = M - 1); not V4 k_micro.
    uint8_t prefill_jump_min_forced_run = kPrefillJumpMinForcedRun;
    uint8_t prefill_jump_max_m = kPrefillJumpMaxM;
    bool use_v4_verify = false;
    bool prefill_jump_certified = false;

    NEMOCHONK_GSPEC_HD constexpr float active_verify_ms() const noexcept {
        return use_v4_verify ? m4_v4_ms : m4_base_ms;
    }

    // 2-arg convenience overload using validated config fields (prevents caller gate override).
    NEMOCHONK_GSPEC_HD constexpr PackDecision plan_grammar_verify_step(
        uint32_t forced_run_len,
        float alpha_free) const noexcept {
        return plan_grammar_verify_step(
            forced_run_len, alpha_free, this->prefill_jump_certified, this->prefill_dispatch_ms);
    }

    // O(1), constexpr, noexcept planner matching scripts/opt_grammar_forced_spec_pack.py.
    // Fails closed to M4ZeroGraphPack (M=4, 0 new HIP graphs, 0 B VRAM) whenever:
    //   - mode is hard-killed (UncertainMGt4 / SkipKvGdpUpdate) or unknown,
    //   - mode is M4ZeroGraphPack (default),
    //   - prefill_jump_certified is false,
    //   - prefill_dispatch_ms is non-finite, < 0, or >= prefill_dispatch_max_ms (0.30 ms),
    //   - forced_run_len < prefill_jump_min_forced_run (4).
    NEMOCHONK_GSPEC_HD constexpr PackDecision plan_grammar_verify_step(
        uint32_t forced_run_len,
        float alpha_free,
        bool jump_certified,
        float dispatch_ms) const noexcept {
        const bool mode_ok = (mode == GrammarPackMode::M4ZeroGraphPack) ||
                             (mode == GrammarPackMode::PrefillJumpForcedOnly);
        if (!mode_ok) {
            return PackDecision{kVerifyM, 0u, kVerifyK, false, false};
        }

        const bool jump_gate_ok =
            (mode == GrammarPackMode::PrefillJumpForcedOnly) && jump_certified &&
            detail::is_finite_f32(dispatch_ms) && (dispatch_ms >= 0.0f) &&
            detail::is_finite_f32(prefill_dispatch_max_ms) &&
            (dispatch_ms < prefill_dispatch_max_ms) &&
            (forced_run_len >= static_cast<uint32_t>(prefill_jump_min_forced_run)) &&
            (prefill_jump_max_m >= 5u);

        if (jump_gate_ok) {
            const uint32_t max_m = static_cast<uint32_t>(prefill_jump_max_m);
            const uint32_t desired_m = (forced_run_len >= max_m) ? max_m : (forced_run_len + 1u);
            const uint8_t m_jump = static_cast<uint8_t>((desired_m > max_m) ? max_m : desired_m);
            return PackDecision{m_jump, static_cast<uint8_t>(m_jump - 1u), 0u, false, true};
        }

        // Mode 1: existing Wave-83 M=4 verify graph (K=3 speculative draft slots).
        const uint8_t k_win = (k_draft_slots == kVerifyK) ? k_draft_slots : kVerifyK;
        const uint8_t m_base = static_cast<uint8_t>(k_win + 1u);

        if (forced_run_len >= static_cast<uint32_t>(k_win)) {
            return PackDecision{m_base, k_win, 0u, false, false};
        }

        if (forced_run_len == 0u) {
            return PackDecision{m_base, 0u, k_win, false, false};
        }

        // Short leading forced run (1 <= d_g < K): evaluate Theorem AD4 Early-Flush cutoff.
        const uint8_t d_g = static_cast<uint8_t>(forced_run_len);
        const uint8_t n_rem = static_cast<uint8_t>(k_win - d_g);
        const float safe_alpha = detail::clamp_prob_fail_safe(alpha_free);
        const float e_extra = detail::expected_extra_free_tokens(safe_alpha, n_rem);
        const float t_ver = active_verify_ms();
        const bool flush = should_early_flush_ad4(
            static_cast<uint32_t>(d_g),
            static_cast<uint32_t>(n_rem),
            e_extra,
            draft_step_ms,
            t_ver);

        if (flush) {
            return PackDecision{m_base, d_g, 0u, true, false};
        }
        return PackDecision{m_base, d_g, n_rem, false, false};
    }
};

// Free-function fail-closed configuration validator.
NEMOCHONK_GSPEC_HD constexpr ValidationResult validate_config_fail_closed(
    const GrammarPackConfig& cfg) noexcept {
    if (cfg.mode == GrammarPackMode::UncertainMGt4) {
        return ValidationResult{
            false,
            ValidationCode::RejectedUncertainMGt4,
            "HARD KILL (Hard Kill #17 & Theorem AD5): uncertain_m_gt_4 is permanently rejected",
        };
    }
    if (cfg.mode == GrammarPackMode::SkipKvGdpUpdate) {
        return ValidationResult{
            false,
            ValidationCode::RejectedSkipKvGdpUpdate,
            "HARD KILL: skip_kv_gdp_update corrupts 32L GDP-H3 & 8L NoPE-DSA states",
        };
    }
    if (cfg.mode != GrammarPackMode::M4ZeroGraphPack &&
        cfg.mode != GrammarPackMode::PrefillJumpForcedOnly) {
        return ValidationResult{
            false,
            ValidationCode::RejectedUnknownMode,
            "Rejected unknown GrammarPackMode",
        };
    }

    if (!detail::is_finite_f32(cfg.m4_base_ms) || !detail::is_finite_f32(cfg.m4_v4_ms) ||
        !detail::is_finite_f32(cfg.draft_step_ms) ||
        !detail::is_finite_f32(cfg.prefill_dispatch_ms) ||
        !detail::is_finite_f32(cfg.prefill_dispatch_max_ms)) {
        return ValidationResult{
            false,
            ValidationCode::InvalidNonFinite,
            "Non-finite timing anchor or prefill dispatch overhead",
        };
    }

    if (cfg.m4_base_ms <= 0.0f || cfg.m4_v4_ms <= cfg.m4_base_ms || cfg.draft_step_ms <= 0.0f ||
        cfg.prefill_dispatch_ms < 0.0f || cfg.prefill_dispatch_max_ms <= 0.0f) {
        return ValidationResult{
            false,
            ValidationCode::InvalidTimingAnchor,
            "Invalid Wave-83 silicon timing anchor or prefill dispatch bound",
        };
    }

    if (cfg.k_draft_slots != kVerifyK ||
        cfg.prefill_jump_min_forced_run < kPrefillJumpMinForcedRun ||
        cfg.prefill_jump_max_m < 5u || cfg.prefill_jump_max_m > kPrefillJumpMaxM) {
        return ValidationResult{
            false,
            ValidationCode::InvalidBatchBounds,
            "Require k_draft_slots=3, prefill_jump_min_forced_run>=4, and prefill_jump_max_m in [5, 16]",
        };
    }

    if (cfg.mode == GrammarPackMode::PrefillJumpForcedOnly &&
        cfg.prefill_dispatch_ms >= cfg.prefill_dispatch_max_ms) {
        return ValidationResult{
            false,
            ValidationCode::RejectedPrefillDispatchOverhead,
            "Mode 2 gate failed closed: prefill_dispatch_ms >= 0.30 ms (fall back to M4ZeroGraphPack)",
        };
    }

    return ValidationResult{true, ValidationCode::Ok, "ok"};
}

NEMOCHONK_GSPEC_HD constexpr PackDecision plan_grammar_verify_step(
    const GrammarPackConfig& cfg,
    uint32_t forced_run_len,
    float alpha_free,
    bool prefill_jump_certified,
    float prefill_dispatch_ms) noexcept {
    return cfg.plan_grammar_verify_step(
        forced_run_len, alpha_free, prefill_jump_certified, prefill_dispatch_ms);
}

NEMOCHONK_GSPEC_HD constexpr GrammarPackConfig make_default_m4_zero_graph_config(
    bool use_v4_verify = false) noexcept {
    GrammarPackConfig cfg{};
    cfg.mode = GrammarPackMode::M4ZeroGraphPack;
    cfg.use_v4_verify = use_v4_verify;
    cfg.prefill_jump_certified = false;
    cfg.prefill_dispatch_ms = 0.0f;
    return cfg;
}

NEMOCHONK_GSPEC_HD constexpr GrammarPackConfig make_default_prefill_jump_config(
    float prefill_dispatch_ms = 0.0f,
    bool prefill_jump_certified = true,
    bool use_v4_verify = false) noexcept {
    GrammarPackConfig cfg{};
    cfg.mode = GrammarPackMode::PrefillJumpForcedOnly;
    cfg.prefill_dispatch_ms = prefill_dispatch_ms;
    cfg.prefill_jump_certified = prefill_jump_certified;
    cfg.use_v4_verify = use_v4_verify;
    return cfg;
}

}  // namespace nemochonk::grammar_spec
