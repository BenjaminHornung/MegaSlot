#pragma once
// Wave-136-B: B=4 MTP Draft Turbo (default OFF).
//
// Lever 1: B4 SpecSplice full-MTP skip when SpecDepth is on but W134-D NoDraft
//          EMA already provides confidence (100% TVD=0; verify unchanged).
// Lever 2: device-side low-confidence pass-2 stop at step 0 (p0 < tau) for
//          B=4 draft_mtp_batch graph/eager paths (100% TVD=0; verify unchanged).
//
// Pure C++20 policy helpers (no CUDA, no engine state). Used by the engine,
// the HTTP server, and CPU tests.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hf::nemochonk::w136b {

inline constexpr const char* kEnvConfStopTau = "NEFON_B4_MTP_CONF_STOP_TAU";
inline constexpr const char* kEnvSkipMtpWithEma = "NEFON_B4_SPECSPLICE_SKIP_MTP_WITH_EMA";
inline constexpr float kConfStopTauMin = 0.0f;
inline constexpr float kConfStopTauMax = 0.99f;

inline float clamp_conf_stop_tau(float v) noexcept {
    if (!std::isfinite(v)) return 0.0f;
    return std::clamp(v, kConfStopTauMin, kConfStopTauMax);
}

inline bool conf_stop_enabled(float tau) noexcept {
    return clamp_conf_stop_tau(tau) > 0.0f;
}

// Deterministic fail-closed conf-stop decision for step 0.
// Returns true when pass-2 should be skipped for this slot.
// NaN/Inf/out-of-range p0 => true (fail-closed: do not spend pass-2 on garbage).
inline bool should_conf_stop_step0(float p0, float tau) noexcept {
    const float t = clamp_conf_stop_tau(tau);
    if (t <= 0.0f) return false;
    if (!std::isfinite(p0) || p0 < 0.0f || p0 > 1.0f) return true;
    return p0 < t;
}

struct ConfStopSlotEval {
    bool conf_stopped = false; // true only when this rule caused the stop
    bool continue_pass2 = true;
};

inline ConfStopSlotEval eval_conf_stop_slot(
    bool normal_gate_would_continue,
    int step,
    int want_k,
    float p0,
    float tau) noexcept {
    ConfStopSlotEval out{};
    out.continue_pass2 = normal_gate_would_continue;
    out.conf_stopped = false;
    if (step != 0) return out;
    if (!normal_gate_would_continue) return out;
    if (want_k <= 1) return out;
    if (!should_conf_stop_step0(p0, tau)) return out;
    out.conf_stopped = true;
    out.continue_pass2 = false;
    return out;
}

struct ConfStopStepStats {
    int conf_stop_slots = 0;
    bool full_pass_skip = false; // all slots stopped after pass-0 and >=1 conf-stopped
};

// Compute counters for a step-0 result. `slot_conf_stopped[b]` is true only
// when conf-stop caused the stop; `slot_stopped[b]` is final stop state.
inline ConfStopStepStats compute_conf_stop_step_stats(
    const bool* slot_conf_stopped,
    const bool* slot_stopped,
    int B) noexcept {
    ConfStopStepStats st{};
    if (!slot_conf_stopped || !slot_stopped || B <= 0) return st;
    bool all_stopped = true;
    for (int b = 0; b < B; ++b) {
        if (slot_conf_stopped[b]) ++st.conf_stop_slots;
        if (!slot_stopped[b]) all_stopped = false;
    }
    st.full_pass_skip = (st.conf_stop_slots > 0 && all_stopped);
    return st;
}

// Lever 1: full MTP skip eligibility (pure decision).
struct SkipMtpWithEmaInput {
    bool flag_skip_mtp_with_ema = false;  // NEFON_B4_SPECSPLICE_SKIP_MTP_WITH_EMA
    bool specdepth_on = false;
    bool nodraft_ema_on = false;
    int B = 0;
    int budget = 0;
    const int* slot_max_k = nullptr;      // [B]
    const int* splice_draft_k = nullptr;   // [B]
};

struct SkipMtpWithEmaDecision {
    bool eligible = false;
    bool all_drafting_have_splice = false;
};

inline SkipMtpWithEmaDecision decide_skip_mtp_with_ema(const SkipMtpWithEmaInput& in) noexcept {
    SkipMtpWithEmaDecision out{};
    if (!in.flag_skip_mtp_with_ema) return out;
    if (!in.specdepth_on || !in.nodraft_ema_on) return out;
    if (in.B <= 0 || !in.slot_max_k || !in.splice_draft_k) return out;
    if (in.budget < 2 * in.B) return out;
    bool any_drafting = false;
    for (int b = 0; b < in.B; ++b) {
        if (in.slot_max_k[b] < 1) { out = {}; return out; } // conservative: all must be drafting
        any_drafting = true;
        if (in.splice_draft_k[b] < 2) { out = {}; return out; } // match select() skip threshold
    }
    out.all_drafting_have_splice = any_drafting;
    out.eligible = any_drafting;
    return out;
}

// Simple [SIM] step-time model for Lever 2.
// Models: baseline 2-pass MTP cost vs conf-stop where pass-1 is skipped for
// slots/steps below tau. No real hardware numbers claimed.
struct StepTimeSimInput {
    float pass0_ms = 2.0f;
    float pass1_ms = 2.0f;
    float verify_ms = 3.0f;
    float p0 = 0.5f;      // representative pass-0 draft probability
    float tau = 0.0f;     // 0 = off
    int B = 4;
    int drafting_slots = 4;
};

struct StepTimeSimResult {
    float baseline_ms = 0.0f;
    float confstop_ms = 0.0f;
    float saved_ms = 0.0f;
    bool pass2_skipped = false;
};

inline StepTimeSimResult simulate_step_time(const StepTimeSimInput& in) noexcept {
    StepTimeSimResult r{};
    r.baseline_ms = in.pass0_ms + in.pass1_ms + in.verify_ms;
    r.pass2_skipped = conf_stop_enabled(in.tau) && should_conf_stop_step0(in.p0, in.tau);
    const float pass1 = r.pass2_skipped ? 0.0f : in.pass1_ms;
    r.confstop_ms = in.pass0_ms + pass1 + in.verify_ms;
    r.saved_ms = r.baseline_ms - r.confstop_ms;
    (void)in.B;
    (void)in.drafting_slots;
    return r;
}

} // namespace hf::nemochonk::w136b
