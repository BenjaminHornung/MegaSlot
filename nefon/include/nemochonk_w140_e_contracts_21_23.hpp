// Wave-140-E / CONTRACT_21 + CONTRACT_23:
//   (A) CONTRACT_21 — N76-Pi119 / N79-Pi123: calibrated draft/verify surprise alarm
//       state machine, downward-only zero-straggler top-k drop SSOT, and the
//       4x256K Pro-VII elastic KV slab budget ledger.
//       [C] Python reference: nemochonk_torch/core_v8_draft_surprise_alarm_and_cap_topk.py
//   (B) CONTRACT_23 — N81-B73: 3,442,861,919 7-wave real-silicon SSOT ledger, exact
//       K*_strict = 63 MALL 96 MiB byte gate, ST06 two-pass law 4E/(1+3E) with
//       entropy-indexed K*(H) selector + mandatory tail-bucket, W138 hotperm parity /
//       LOO dominance / map stability, and the Wave-140 B=4 spilled-step decomposition
//       with the 5-lever ranking gate (#1 L1 Delta-KV iff T_spill >= 2.500 ms, else #1 L3).
//       [C] Python reference: nemochonk_torch/core_v8_7wave_344b_top63_and_w140_lever_gate.py
// Default OFF (NEFON_W140_CONTRACTS_21_23_GUARDS). Pure C++20, zero external deps,
// 0 B runtime VRAM delta, 0 GPU. Foundation + Python<->C++ parity contract only
// (no engine wiring).
//
// [C] Constants/formulas mirror the named Python reference modules 1:1 (expression order
//     preserved so IEEE-754 double results are identical; parity tolerance 1e-7).
// [SIM] Verdicts are deterministic CPU models over pinned constants — not hardware
//       measurements ([NOT RUN]: wire-counter T_spill, kernel profile phi, real teacher
//       tail mass, TVD=0 hardware gates, any GPU/torch/HTTP access).
// [C] Static typing replaces Python's runtime type hardening (bool-as-int, lying
//     subclasses, frozen slotted dataclasses, CWE-532 canary scanner over caller text):
//     every public entry point takes typed scalars/enums, every string key is validated
//     against a fixed allow-list, and no caller text is ever interpolated into an
//     exception message. NaN, +-Inf, -0.0 (C23), out-of-range and unknown keys fail closed.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf::nemochonk::w140e {

// ---- module identity -----------------------------------------------------------------------
inline constexpr const char* kModuleVersionC21 = "core_v8_draft_surprise_alarm_and_cap_topk/1.0.0";
inline constexpr const char* kModuleVersionC23 = "core_v8_7wave_344b_top63_and_w140_lever_gate/1.0.0";
// [M] Python self_test() reference digests (contract-pinned; verified at parity-vector time).
inline constexpr const char* kPythonSelfTestSha256C21 = "8eea9aec2a4a1ed67dbf249d08bee30d478d940a9380fb233fadfde449170292";
inline constexpr const char* kPythonSelfTestSha256C23 = "a9367ad732980f0c352ba808de78caecad7708e9777fc7ba7d6c2e985cc3cb18";

inline constexpr std::uint64_t kMib = 1ULL << 20;

// ---- errors (fail-closed; every rejection is a W140EException) ------------------------------
enum class W140EError : std::uint8_t {
    Ok = 0,
    InvalidInput,       // Python InvalidInputError (type/domain/unknown-key/derived-value)
    DraftSurpriseKill,  // Python DraftSurpriseKillError (C21 INV-1 hard kill)
    TopKDropKill,       // Python TopKDropKillError (C21 INV-2 hard kill)
    KVBudgetKill,       // Python KVBudgetKillError (C21 INV-3 hard kill)
};

inline constexpr const char* w140e_error_name(W140EError e) noexcept {
    switch (e) {
        case W140EError::Ok: return "ok";
        case W140EError::InvalidInput: return "InvalidInputError";
        case W140EError::DraftSurpriseKill: return "DraftSurpriseKillError";
        case W140EError::TopKDropKill: return "TopKDropKillError";
        case W140EError::KVBudgetKill: return "KVBudgetKillError";
    }
    return "unknown";
}

class W140EException : public std::runtime_error {
public:
    explicit W140EException(W140EError code, const std::string& msg, std::string reason = std::string())
        : std::runtime_error(msg), code_(code), reason_(std::move(reason)) {}
    W140EError code() const noexcept { return code_; }
    // Kill reason spelling (e.g. "ISOTOPK_STRAGGLER_TAX_KILL"); empty for InvalidInput.
    const std::string& reason() const noexcept { return reason_; }
private:
    W140EError code_;
    std::string reason_;
};

[[noreturn]] inline void w140e_fail(W140EError code, const std::string& msg, const std::string& reason = std::string()) {
    throw W140EException(code, msg, reason);
}

namespace detail {

// Overflow-checked unsigned product (Python relies on big ints + bit_length() guards; the
// C++ ledger envelope is uint64 and fails closed on overflow).
inline constexpr bool mul_overflow(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0 || b == 0) return false;
    return a > std::numeric_limits<std::uint64_t>::max() / b;
}

inline constexpr std::string_view ascii_trim(std::string_view s) noexcept {
    constexpr auto is_ws = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    };
    while (!s.empty() && is_ws(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_ws(s.back())) s.remove_suffix(1);
    return s;
}

inline std::string ascii_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

} // namespace detail

// =============================================================================================
// CONTRACT_21 — N76-Pi119 / N79-Pi123
// =============================================================================================
namespace c21 {

// ---- [C] pinned audit constants -------------------------------------------------------------
inline constexpr double kDeltaThresholdOp = 0.063241159;
inline constexpr double kAuditRocAuc = 0.999974391;
inline constexpr double kAuditPrecisionAtR90 = 1.0;
inline constexpr double kAuditRecallOp = 0.901875;
inline constexpr double kBareZeroCodeFpr = 0.479;
inline constexpr double kBareZeroMathFpr = 0.000750;

inline constexpr std::int64_t kTopKReal = 10;
inline constexpr std::int64_t kBaseAudit = 8;
inline constexpr std::int64_t kDropAudit = 6;
inline constexpr std::array<std::int64_t, 2> kBaseSupported = {8, 10};
inline constexpr double kQCrossover = 0.171840350;
inline constexpr double kQBoilerplateMin = kQCrossover;
inline constexpr double kQBoilerplateMax = 0.40;
inline constexpr double kQBoilerplate = 0.25;

inline constexpr double kPro7ElasticSlabMib = 8447.0;
inline constexpr std::uint64_t kPro7ElasticSlabBytes =
    static_cast<std::uint64_t>(kPro7ElasticSlabMib * static_cast<double>(kMib)); // 8,857,321,472
inline constexpr std::int64_t kKvBytesLastkv2l = 656;
inline constexpr std::int64_t kKvBytes8lNopedsa = 2624;
inline constexpr std::int64_t kKvBudgetBSlots = 4;
inline constexpr std::int64_t kKvBudgetTokensPerSlot = 256 * 1024;
inline constexpr std::int64_t kKvBudgetTokens = kKvBudgetBSlots * kKvBudgetTokensPerSlot; // 1,048,576
inline constexpr double kAuditHeadroomLastkv2lMib = kPro7ElasticSlabMib - (
    static_cast<double>(kKvBudgetTokens) * static_cast<double>(kKvBytesLastkv2l) / static_cast<double>(kMib)); // 7791.0
inline constexpr double kAuditHeadroom8lNopedsaMib = kPro7ElasticSlabMib - (
    static_cast<double>(kKvBudgetTokens) * static_cast<double>(kKvBytes8lNopedsa) / static_cast<double>(kMib)); // 5823.0

// ---- public decision/state spellings (constants, never caller-controlled) ------------------
inline constexpr const char* kNormal = "NORMAL";
inline constexpr const char* kMathHighEntropySafe = "MATH_HIGH_ENTROPY_SAFE";
inline constexpr const char* kLoopCollapseAlert = "LOOP_COLLAPSE_ALERT";
inline constexpr const char* kDriftHallucinationAlert = "DRIFT_HALLUCINATION_ALERT";
inline constexpr const char* kCondGo = "COND_GO";
inline constexpr const char* kKill = "KILL";
inline constexpr const char* kTtmCliffKill = "TTM_CLIFF_KILL";
inline constexpr const char* kBelowCrossoverKill = "BELOW_CROSSOVER_KILL";
inline constexpr const char* kIsotopkStragglerTaxKill = "ISOTOPK_STRAGGLER_TAX_KILL";
inline constexpr const char* kSlabLoosenedKill = "SLAB_LOOSENED_KILL";
inline constexpr const char* kNotDownwardOnlyKill = "NOT_DOWNWARD_ONLY_KILL";
inline constexpr const char* kUnsupportedKBaseKill = "UNSUPPORTED_K_BASE_KILL";
inline constexpr const char* kKvUsedAboveSlabKill = "KV_USED_ABOVE_SLAB_KILL";
inline constexpr const char* kKvRawAboveSlabKill = "KV_RAW_ABOVE_SLAB_KILL";
inline constexpr const char* kWindowNotMet = "WINDOW_NOT_MET";

inline constexpr std::array<std::string_view, 5> kDraftRegimes = {"math", "lean", "code", "loop", "drift"};

// ---- strict builtin validation (C21 flavour: finite + closed range) ------------------------
inline std::int64_t require_int(const char* name, std::int64_t v,
                                std::optional<std::int64_t> lo = std::nullopt,
                                std::optional<std::int64_t> hi = std::nullopt) {
    if (lo.has_value() && v < *lo) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " is below its minimum");
    }
    if (hi.has_value() && v > *hi) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " is above its maximum");
    }
    return v;
}

inline double require_real(const char* name, double v,
                           std::optional<double> lo = std::nullopt,
                           std::optional<double> hi = std::nullopt) {
    if (!std::isfinite(v)) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " must be finite");
    }
    if (lo.has_value() && v < *lo) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " is below its minimum");
    }
    if (hi.has_value() && v > *hi) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " is above its maximum");
    }
    return v;
}

inline bool require_bool(const char* /*name*/, bool v) noexcept { return v; }

// Regime text -> canonical lowercase spelling; unknown regime fails closed.
inline std::string require_regime(std::string_view raw) {
    const std::string regime = detail::ascii_lower(detail::ascii_trim(raw));
    for (std::string_view r : kDraftRegimes) {
        if (r == regime) return regime;
    }
    w140e_fail(W140EError::InvalidInput, "h_draft regime is not supported");
}

// ---- INV-1: calibrated draft/verify surprise state machine ----------------------------------
// Audit margin: max(min(a-.9, .5-H), min(.2-a, H-2)).
inline double draft_delta_raw(double accept_ema, double h_verify) {
    const double loop_margin = std::min(accept_ema - 0.9, 0.5 - h_verify);
    const double drift_margin = std::min(0.2 - accept_ema, h_verify - 2.0);
    const double delta = std::max(loop_margin, drift_margin);
    if (!std::isfinite(delta)) {
        w140e_fail(W140EError::InvalidInput, "draft surprise delta must be finite");
    }
    return delta;
}

inline double draft_surprise_delta(double accept_ema, double h_verify) {
    const double a = require_real("accept_ema", accept_ema, 0.0, 1.0);
    const double h = require_real("h_verify", h_verify, 0.0, std::nullopt);
    return draft_delta_raw(a, h);
}

struct DraftSurpriseStep {
    std::string state;
    double delta = 0.0;
    double accept_ema = 0.0;
    double h_verify = 0.0;
    double h_draft = 0.0;        // numeric h_draft (== h_verify when a regime label was given)
    std::string h_draft_regime;  // canonical regime label, empty when h_draft was numeric
    double threshold = 0.0;
    std::int64_t window_hits = 0;
    std::int64_t min_window_hits = 0;
    std::string decision;
    std::string reason;
    bool ok = false;
    bool pending = false;
    bool window_hit = false;
};

struct DraftSurpriseParams {
    double threshold = kDeltaThresholdOp;
    std::int64_t window_hits = 0;
    std::int64_t min_window_hits = 3;
    bool raise_on_kill = false;
};

inline DraftSurpriseStep finish_draft_step(const DraftSurpriseStep& s, bool strict) {
    if (strict && !s.ok) {
        w140e_fail(W140EError::DraftSurpriseKill, "draft surprise alert state is not safe to continue", s.state);
    }
    return s;
}

// Shared core (Python evaluate_draft_surprise_step). regime == nullptr -> numeric h_draft;
// otherwise the regime label is used and the report's numeric h_draft equals h_verify.
inline DraftSurpriseStep evaluate_draft_step_core(double accept_ema, double h_verify, double h_draft,
                                                  const std::string* regime, const DraftSurpriseParams& p) {
    const bool strict = require_bool("raise_on_kill", p.raise_on_kill);
    const double a = require_real("accept_ema", accept_ema, 0.0, 1.0);
    const double h = require_real("h_verify", h_verify, 0.0, std::nullopt);
    const double h_draft_value = (regime != nullptr) ? h : require_real("h_draft", h_draft, 0.0, std::nullopt);
    const double threshold = require_real("threshold", p.threshold);
    if (threshold <= 0.0 || threshold < kDeltaThresholdOp) {
        w140e_fail(W140EError::DraftSurpriseKill,
                   "draft surprise threshold must be positive and at least the calibrated operating point");
    }
    const std::int64_t hits = require_int("window_hits", p.window_hits, 0, std::nullopt);
    const std::int64_t minimum = require_int("min_window_hits", p.min_window_hits, 1, std::nullopt);
    const double delta = draft_delta_raw(a, h);
    const bool hit = delta > threshold;
    const bool is_loop_regime = regime != nullptr && *regime == "loop";
    const bool is_drift_regime = regime != nullptr && *regime == "drift";
    const bool is_safe_regime = regime != nullptr && (*regime == "math" || *regime == "lean");
    bool loop_like = (a >= 0.9 && h <= 0.5) || is_loop_regime;
    if (is_drift_regime) loop_like = false;
    bool pending = false;
    std::string state;
    if (hit) {
        if (loop_like) {
            state = kLoopCollapseAlert;
        } else if (hits >= minimum) {
            state = kDriftHallucinationAlert;
        } else {
            state = kNormal;
            pending = true;
        }
    } else if (is_safe_regime || (h_draft_value >= 2.0 && h >= 2.0)) {
        state = kMathHighEntropySafe;
    } else {
        state = kNormal;
    }
    std::string reason = state;
    if (pending) reason = kWindowNotMet;
    DraftSurpriseStep s;
    s.state = state;
    s.delta = delta;
    s.accept_ema = a;
    s.h_verify = h;
    s.h_draft = h_draft_value;
    s.h_draft_regime = regime ? *regime : std::string();
    s.threshold = threshold;
    s.window_hits = hits;
    s.min_window_hits = minimum;
    s.decision = state;
    s.reason = reason;
    s.ok = (state == kNormal || state == kMathHighEntropySafe);
    s.pending = pending;
    s.window_hit = hit;
    return finish_draft_step(s, strict);
}

// Numeric h_draft form (Python: h_draft is a real >= 0). Loop collapse is immediate; drift
// hallucination needs min_window_hits consecutive hits; a positive delta below the calibrated
// threshold is never promoted to an alert; threshold <= 0 or below the operating point is KILL.
inline DraftSurpriseStep evaluate_draft_surprise_step(double accept_ema, double h_verify, double h_draft,
                                                      const DraftSurpriseParams& p = {}) {
    return evaluate_draft_step_core(accept_ema, h_verify, h_draft, nullptr, p);
}

// Regime-label form (Python: h_draft in {math, lean, code, loop, drift}; case/whitespace folded;
// anything else is InvalidInput).
inline DraftSurpriseStep evaluate_draft_surprise_step_regime(double accept_ema, double h_verify,
                                                             std::string_view h_draft_regime,
                                                             const DraftSurpriseParams& p = {}) {
    const std::string regime = require_regime(h_draft_regime);
    return evaluate_draft_step_core(accept_ema, h_verify, 0.0, &regime, p);
}

// Strict form: an alert state raises DraftSurpriseKill.
inline DraftSurpriseStep enforce_draft_surprise_step(double accept_ema, double h_verify, double h_draft,
                                                     const DraftSurpriseParams& p = {}) {
    DraftSurpriseParams q = p;
    q.raise_on_kill = true;
    return evaluate_draft_surprise_step(accept_ema, h_verify, h_draft, q);
}

inline DraftSurpriseStep enforce_draft_surprise_step_regime(double accept_ema, double h_verify,
                                                            std::string_view h_draft_regime,
                                                            const DraftSurpriseParams& p = {}) {
    DraftSurpriseParams q = p;
    q.raise_on_kill = true;
    return evaluate_draft_surprise_step_regime(accept_ema, h_verify, h_draft_regime, q);
}

struct DraftStepInput {
    double accept_ema = 0.0;
    double h_verify = 0.0;
    double h_draft = 0.0;
    std::string h_draft_regime; // empty -> numeric h_draft
};

// Sequence evaluation threading consecutive drift-hit counts (Python evaluate_draft_surprise_sequence).
inline std::vector<DraftSurpriseStep> evaluate_draft_surprise_sequence(const std::vector<DraftStepInput>& steps,
                                                                       double threshold = kDeltaThresholdOp,
                                                                       std::int64_t min_window_hits = 3,
                                                                       bool raise_on_kill = false) {
    const bool strict = require_bool("raise_on_kill", raise_on_kill);
    const double t = require_real("threshold", threshold);
    if (t <= 0.0 || t < kDeltaThresholdOp) {
        w140e_fail(W140EError::DraftSurpriseKill,
                   "draft surprise threshold must be positive and at least the calibrated operating point");
    }
    const std::int64_t minimum = require_int("min_window_hits", min_window_hits, 1, std::nullopt);
    if (steps.empty()) {
        w140e_fail(W140EError::InvalidInput, "steps must not be empty");
    }
    std::vector<DraftSurpriseStep> reports;
    reports.reserve(steps.size());
    std::int64_t hits = 0;
    for (const DraftStepInput& step : steps) {
        DraftSurpriseParams p;
        p.threshold = t;
        p.window_hits = hits;
        p.min_window_hits = minimum;
        p.raise_on_kill = strict;
        DraftSurpriseStep report = step.h_draft_regime.empty()
            ? evaluate_draft_step_core(step.accept_ema, step.h_verify, step.h_draft, nullptr, p)
            : [&]() {
                  const std::string regime = require_regime(step.h_draft_regime);
                  return evaluate_draft_step_core(step.accept_ema, step.h_verify, 0.0, &regime, p);
              }();
        reports.push_back(report);
        if (report.window_hit) {
            ++hits;
        } else {
            hits = 0;
        }
    }
    return reports;
}

// ---- INV-2: downward-only zero-straggler top-k drop ----------------------------------------
// Deterministic [SIM] interpolation of the N76-Pi119 union-byte model (canonical 8->6 has exact
// endpoints at q=.25/.40 and a 4 % crossover at q=.171840350), scaled by dropped ranks.
inline constexpr std::array<std::pair<double, double>, 5> kUnionSavingPoints = {{
    {0.0, 0.0}, {kQCrossover, 4.0}, {0.25, 5.829346}, {0.40, 9.357898}, {1.0, 16.0},
}};

inline double union_saving_estimate(std::int64_t k_base, std::int64_t k_drop, double q) {
    if (q <= 0.0) return 0.0;
    const double scale = static_cast<double>(k_base - k_drop) / 2.0;
    if (scale <= 0.0) return 0.0;
    double value = 0.0;
    if (q <= kUnionSavingPoints[1].first) {
        const auto& [x0, y0] = kUnionSavingPoints[0];
        const auto& [x1, y1] = kUnionSavingPoints[1];
        value = y0 + (y1 - y0) * (q - x0) / (x1 - x0);
    } else {
        bool done = false;
        for (std::size_t i = 1; i + 1 < kUnionSavingPoints.size() && !done; ++i) {
            const auto& [x0, y0] = kUnionSavingPoints[i];
            const auto& [x1, y1] = kUnionSavingPoints[i + 1];
            if (q <= x1) {
                value = y0 + (y1 - y0) * (q - x0) / (x1 - x0);
                done = true;
            }
        }
        if (!done) {
            const auto& [x0, y0] = kUnionSavingPoints[kUnionSavingPoints.size() - 2];
            const auto& [x1, y1] = kUnionSavingPoints[kUnionSavingPoints.size() - 1];
            value = y0 + (y1 - y0) * (q - x0) / (x1 - x0);
        }
    }
    return value * scale;
}

struct TopKDropReport {
    std::string decision;
    std::int64_t k_base = kBaseAudit;
    std::int64_t k_drop = kDropAudit;
    std::vector<std::int64_t> k_slot; // single-element for a scalar slot
    double q_boilerplate = kQBoilerplate;
    double q_crossover = kQCrossover;
    double union_byte_saving_pct = 0.0;
    double selection_byte_saving_pct = 0.0;
    std::string reason;
    bool ok = false;
};

inline bool k_base_supported(std::int64_t k_base) noexcept {
    return k_base == kBaseSupported[0] || k_base == kBaseSupported[1];
}

inline TopKDropReport make_topk_kill_report(std::int64_t k_base, std::int64_t k_drop,
                                            const std::vector<std::int64_t>& slots, double q,
                                            const std::string& reason) {
    TopKDropReport r;
    r.decision = kKill;
    r.k_base = k_base;
    r.k_drop = k_drop;
    r.k_slot = slots;
    r.q_boilerplate = q;
    r.q_crossover = kQCrossover;
    r.union_byte_saving_pct = 0.0;
    r.selection_byte_saving_pct = 0.0;
    r.reason = reason;
    r.ok = false;
    return r;
}

// Shared evaluator. Validation follows Python's _validate_cap_topk_values order; InvalidInput
// always throws; a TopKDropKill becomes a KILL report unless raise_on_kill. The kill reason is
// re-derived with the Python except-block order (UNSUPPORTED_K_BASE -> NOT_DOWNWARD_ONLY ->
// ISOTOPK_STRAGGLER_TAX -> BELOW_CROSSOVER; later valid checks win, invalid fields are skipped).
inline TopKDropReport evaluate_cap_topk_core(std::int64_t k_base, std::int64_t k_drop,
                                             const std::vector<std::int64_t>& raw_slots, double q_raw,
                                             bool raise_on_kill) {
    require_bool("raise_on_kill", raise_on_kill);
    std::vector<std::int64_t> slots;
    try {
        require_int("k_base", k_base, std::nullopt, std::nullopt);
        if (!k_base_supported(k_base)) {
            w140e_fail(W140EError::TopKDropKill, "unsupported k_base; only 8 and 10 are allowed");
        }
        if (raw_slots.empty()) {
            w140e_fail(W140EError::InvalidInput, "k_slot must not be empty");
        }
        for (std::int64_t s : raw_slots) {
            slots.push_back(require_int("k_slot", s, 1, std::nullopt));
        }
        for (std::int64_t s : slots) {
            if (s > k_base) {
                w140e_fail(W140EError::TopKDropKill, "k_slot above k_base is an IsoTopK straggler tax");
            }
        }
        const std::int64_t kd = require_int("k_drop", k_drop, 1, std::nullopt);
        if (kd >= k_base) {
            w140e_fail(W140EError::TopKDropKill, "k_drop must be strictly below k_base");
        }
        const double qq = require_real("q_boilerplate", q_raw, 0.0, 1.0);
        if (qq < kQCrossover) {
            w140e_fail(W140EError::TopKDropKill, "q_boilerplate is below the audited crossover");
        }
    } catch (const W140EException& e) {
        if (e.code() != W140EError::TopKDropKill) throw;
        std::string reason = kUnsupportedKBaseKill;
        try {
            const std::int64_t kd = require_int("k_drop", k_drop, 1, std::nullopt);
            (void)require_int("k_base", k_base, std::nullopt, std::nullopt);
            if (kd >= k_base) reason = kNotDownwardOnlyKill;
        } catch (const W140EException&) { /* pass */ }
        try {
            std::vector<std::int64_t> sl;
            for (std::int64_t s : raw_slots) sl.push_back(require_int("k_slot", s, 1, std::nullopt));
            (void)require_int("k_base", k_base, std::nullopt, std::nullopt);
            for (std::int64_t s : sl) {
                if (s > k_base) { reason = kIsotopkStragglerTaxKill; break; }
            }
        } catch (const W140EException&) { /* pass */ }
        try {
            const double qq = require_real("q_boilerplate", q_raw, 0.0, 1.0);
            if (qq < kQCrossover) reason = kBelowCrossoverKill;
        } catch (const W140EException&) { /* pass */ }
        const TopKDropReport report = make_topk_kill_report(k_base, k_drop, raw_slots, q_raw, reason);
        if (raise_on_kill) {
            w140e_fail(W140EError::TopKDropKill, reason, reason);
        }
        return report;
    }
    // --- success report (Python _cap_topk_report) ---
    double mean_slot = 0.0;
    for (std::int64_t s : slots) mean_slot += static_cast<double>(s);
    mean_slot /= static_cast<double>(slots.size());
    const double m = 4.0 * q_raw;
    const double selection = 100.0 * (static_cast<double>(k_base) - mean_slot) * m / (4.0 * static_cast<double>(k_base));
    TopKDropReport r;
    r.decision = kCondGo;
    r.k_base = k_base;
    r.k_drop = k_drop;
    r.k_slot = slots;
    r.q_boilerplate = q_raw;
    r.q_crossover = kQCrossover;
    r.union_byte_saving_pct = union_saving_estimate(k_base, k_drop, q_raw);
    r.selection_byte_saving_pct = selection;
    r.reason = "DOWNWARD_ONLY_ZERO_STRAGGLER";
    r.ok = true;
    return r;
}

// Canonical scalar form: Python evaluate_cap_topk(k_base, k_drop, k_slot, q_boilerplate, *, raise_on_kill).
// Hard kills (UNSUPPORTED_K_BASE / NOT_DOWNWARD_ONLY / ISOTOPK_STRAGGLER_TAX / BELOW_CROSSOVER)
// raise by default; pass raise_on_kill=false to receive a KILL report.
inline TopKDropReport evaluate_cap_topk(std::int64_t k_base, std::int64_t k_drop, std::int64_t k_slot,
                                        double q_boilerplate, bool raise_on_kill = true) {
    return evaluate_cap_topk_core(k_base, k_drop, std::vector<std::int64_t>{k_slot}, q_boilerplate, raise_on_kill);
}

// Per-slot vector form (mean slot feeds the selection saving).
inline TopKDropReport evaluate_cap_topk_vector(std::int64_t k_base, std::int64_t k_drop,
                                               const std::vector<std::int64_t>& k_slot,
                                               double q_boilerplate, bool raise_on_kill = true) {
    return evaluate_cap_topk_core(k_base, k_drop, k_slot, q_boilerplate, raise_on_kill);
}

// Python 3-positional forms (k_base, k_slot, q): k_drop defaults to K_DROP_AUDIT for a slot
// vector, to k_slot itself for a scalar slot.
inline TopKDropReport evaluate_cap_topk3(std::int64_t k_base, std::int64_t k_slot, double q_boilerplate,
                                         bool raise_on_kill = true) {
    return evaluate_cap_topk_core(k_base, k_slot, std::vector<std::int64_t>{k_slot}, q_boilerplate, raise_on_kill);
}

inline TopKDropReport evaluate_cap_topk3_vector(std::int64_t k_base, const std::vector<std::int64_t>& k_slot,
                                                double q_boilerplate, bool raise_on_kill = true) {
    return evaluate_cap_topk_core(k_base, kDropAudit, k_slot, q_boilerplate, raise_on_kill);
}

// Report form (never raises on a kill; InvalidInput still throws).
inline TopKDropReport evaluate_cap_topk_report(std::int64_t k_base, std::int64_t k_drop, std::int64_t k_slot,
                                               double q_boilerplate) {
    return evaluate_cap_topk(k_base, k_drop, k_slot, q_boilerplate, false);
}

// Enforce form (kills raise).
inline TopKDropReport enforce_cap_topk(std::int64_t k_base, std::int64_t k_drop, std::int64_t k_slot,
                                       double q_boilerplate) {
    return evaluate_cap_topk(k_base, k_drop, k_slot, q_boilerplate, true);
}

// ---- INV-3: 4x256K Pro-VII elastic KV slab budget ------------------------------------------
struct KVBudgetReport {
    std::string decision;
    double used_mib = 0.0;
    double headroom_mib = 0.0;
    double slab_mib = kPro7ElasticSlabMib;
    double raw_mib = 0.0;
    double effective_mib = 0.0;
    double raw_headroom_mib = 0.0;
    double audit_headroom_mib = 0.0;
    std::int64_t ctx_per_slot = 0;
    std::int64_t b_slots = 0;
    std::int64_t kv_bytes_per_tok = 0;
    double dedup_frac = 0.0;
    double deadspan_mask_frac = 0.0;
    std::string reason;
    bool ok = false;
};

inline double audit_headroom_for(std::int64_t bytes_per_tok) {
    return kPro7ElasticSlabMib - (
        static_cast<double>(kKvBudgetTokens) * static_cast<double>(bytes_per_tok) / static_cast<double>(kMib));
}

inline KVBudgetReport make_kv_kill_report(std::int64_t ctx, std::int64_t slots, std::int64_t bytes_per_tok,
                                          double dedup, double mask, double slab, const std::string& reason) {
    const std::uint64_t a = static_cast<std::uint64_t>(ctx);
    const std::uint64_t b = static_cast<std::uint64_t>(slots);
    const std::uint64_t c = static_cast<std::uint64_t>(bytes_per_tok);
    if (detail::mul_overflow(a, b) || detail::mul_overflow(a * b, c)) {
        w140e_fail(W140EError::InvalidInput, "KV byte ledger is outside the finite numeric envelope");
    }
    const std::uint64_t raw = a * b * c;
    const double raw_mib = static_cast<double>(raw) / static_cast<double>(kMib);
    const double shared = static_cast<double>(slots - 1) / static_cast<double>(slots);
    const double effective_mib = raw_mib * (1.0 - shared * dedup) * (1.0 - mask);
    KVBudgetReport r;
    r.decision = kTtmCliffKill;
    r.used_mib = effective_mib;
    r.headroom_mib = slab - effective_mib;
    r.slab_mib = slab;
    r.raw_mib = raw_mib;
    r.effective_mib = effective_mib;
    r.raw_headroom_mib = slab - raw_mib;
    r.audit_headroom_mib = audit_headroom_for(bytes_per_tok);
    r.ctx_per_slot = ctx;
    r.b_slots = slots;
    r.kv_bytes_per_tok = bytes_per_tok;
    r.dedup_frac = dedup;
    r.deadspan_mask_frac = mask;
    r.reason = reason;
    r.ok = false;
    return r;
}

// Effective KV MiB + fail-closed slab/raw overflow. B=4 audit model: a duplicate fraction is
// shared by (b_slots - 1) of the slots; dead-span masking is multiplicative; dedup/masking can
// never hide a raw allocation above the slab.
inline KVBudgetReport evaluate_4x256k_kv_budget(std::int64_t ctx_per_slot, std::int64_t b_slots,
                                                std::int64_t kv_bytes_per_tok, double dedup_frac,
                                                double deadspan_mask_frac, double slab_mib = kPro7ElasticSlabMib,
                                                bool raise_on_kill = true) {
    const bool strict = require_bool("raise_on_kill", raise_on_kill);
    const std::int64_t ctx = require_int("ctx_per_slot", ctx_per_slot, 1, std::nullopt);
    const std::int64_t slots = require_int("b_slots", b_slots, 1, std::nullopt);
    const std::int64_t bytes_per_tok = require_int("kv_bytes_per_tok", kv_bytes_per_tok, 1, std::nullopt);
    const double dedup = require_real("dedup_frac", dedup_frac, 0.0, 1.0);
    const double mask = require_real("deadspan_mask_frac", deadspan_mask_frac, 0.0, 1.0);
    const double slab = require_real("slab_mib", slab_mib);
    if (slab <= 0.0) {
        w140e_fail(W140EError::InvalidInput, "slab_mib must be positive");
    }
    if (slab > kPro7ElasticSlabMib) {
        KVBudgetReport report = make_kv_kill_report(ctx, slots, bytes_per_tok, dedup, mask, slab, kSlabLoosenedKill);
        if (strict) w140e_fail(W140EError::KVBudgetKill, kSlabLoosenedKill, kSlabLoosenedKill);
        return report;
    }
    const std::uint64_t a = static_cast<std::uint64_t>(ctx);
    const std::uint64_t b = static_cast<std::uint64_t>(slots);
    const std::uint64_t c = static_cast<std::uint64_t>(bytes_per_tok);
    if (detail::mul_overflow(a, b) || detail::mul_overflow(a * b, c)) {
        w140e_fail(W140EError::InvalidInput, "KV raw byte ledger overflows");
    }
    const std::uint64_t raw_bytes = a * b * c;
    // B=4 audit model: (slots-1)/slots of a duplicate fraction is shared across slots.
    const double shared = static_cast<double>(slots - 1) / static_cast<double>(slots);
    const double dedup_factor = 1.0 - shared * dedup;
    const double mask_factor = 1.0 - mask;
    const double effective_bytes = static_cast<double>(raw_bytes) * dedup_factor * mask_factor;
    if (effective_bytes < 0.0 || !std::isfinite(effective_bytes)) {
        w140e_fail(W140EError::InvalidInput, "KV effective byte ledger is invalid");
    }
    const double raw_mib = static_cast<double>(raw_bytes) / static_cast<double>(kMib);
    // Unrounded effective value drives decision and report (Python's int() is a guard only).
    const double effective_mib = raw_mib * dedup_factor * mask_factor;
    if (!std::isfinite(effective_mib)) {
        w140e_fail(W140EError::InvalidInput, "KV effective MiB must be finite");
    }
    const double headroom = slab - effective_mib;
    const double raw_headroom = slab - raw_mib;
    const double audit_headroom = audit_headroom_for(bytes_per_tok);
    KVBudgetReport r;
    r.used_mib = effective_mib;
    r.headroom_mib = headroom;
    r.slab_mib = slab;
    r.raw_mib = raw_mib;
    r.effective_mib = effective_mib;
    r.raw_headroom_mib = raw_headroom;
    r.audit_headroom_mib = audit_headroom;
    r.ctx_per_slot = ctx;
    r.b_slots = slots;
    r.kv_bytes_per_tok = bytes_per_tok;
    r.dedup_frac = dedup;
    r.deadspan_mask_frac = mask;
    if (effective_mib > slab || raw_mib > slab) {
        const std::string reason = (effective_mib > slab) ? kKvUsedAboveSlabKill : kKvRawAboveSlabKill;
        r.decision = kTtmCliffKill;
        r.reason = reason;
        r.ok = false;
        if (strict) w140e_fail(W140EError::KVBudgetKill, reason, reason);
        return r;
    }
    r.decision = kCondGo;
    r.reason = "OK";
    r.ok = true;
    return r;
}

// Report form (kills return a TTM_CLIFF_KILL report instead of raising).
inline KVBudgetReport evaluate_4x256k_kv_budget_report(std::int64_t ctx_per_slot, std::int64_t b_slots,
                                                      std::int64_t kv_bytes_per_tok, double dedup_frac,
                                                      double deadspan_mask_frac, double slab_mib = kPro7ElasticSlabMib) {
    return evaluate_4x256k_kv_budget(ctx_per_slot, b_slots, kv_bytes_per_tok, dedup_frac, deadspan_mask_frac, slab_mib, false);
}

// Enforce form (kills raise KVBudgetKill).
inline KVBudgetReport enforce_4x256k_kv_budget(std::int64_t ctx_per_slot, std::int64_t b_slots,
                                               std::int64_t kv_bytes_per_tok, double dedup_frac,
                                               double deadspan_mask_frac, double slab_mib = kPro7ElasticSlabMib) {
    return evaluate_4x256k_kv_budget(ctx_per_slot, b_slots, kv_bytes_per_tok, dedup_frac, deadspan_mask_frac, slab_mib, true);
}

} // namespace c21

// =============================================================================================
// CONTRACT_23 — N81-B73
// =============================================================================================
namespace c23 {

// ---- verdict spellings -----------------------------------------------------------------------
inline constexpr const char* kVerdictGo = "GO";
inline constexpr const char* kVerdictCondGo = "COND_GO";
inline constexpr const char* kVerdictKill = "KILL";
inline constexpr const char* kVerdictPass = "PASS";

// ---- Pillar 1 — 7-wave SSOT ledger, K*_strict=63 MALL boundary, parity [C]/[M] ------------
inline constexpr std::array<std::string_view, 7> kWaveNames = {"w132b", "w133", "w134", "w135", "w136", "w137b", "w138"};
inline constexpr std::array<std::int64_t, 7> kWaveTotalsPin = {
    600'722'606, 462'782'213, 505'998'239, 426'343'229, 660'618'777, 252'170'899, 534'225'956};
inline constexpr std::int64_t kGrandTotalPin = 3'442'861'919;   // [M] exact 7-wave grand total
inline constexpr std::int64_t kSixWaveSubtotalPin = 2'908'635'963;
inline constexpr std::int64_t kW138TotalPin = 534'225'956;
inline constexpr std::int64_t kNLayers = 28;
inline constexpr std::int64_t kNExperts = 512;
inline constexpr std::int64_t kQuantumBytes = 196'608;
inline constexpr std::int64_t kExpertOverheadBytes = 19'464;
inline constexpr std::int64_t kExpertBytes44 = kQuantumBytes * 8 + kExpertOverheadBytes; // 1,592,328
inline constexpr std::int64_t kExpertBytes43 = kQuantumBytes * 7 + kExpertOverheadBytes; // 1,395,720
inline constexpr std::int64_t kExpertBytes33 = kQuantumBytes * 6 + kExpertOverheadBytes; // 1,199,112
inline constexpr std::int64_t kMallCapBytes = 100'663'296; // [C] 96 MiB MALL/L3 cap
inline constexpr double kMallCapMib = 96.0;
inline constexpr std::int64_t kTop62BytesPin = 98'724'336;
inline constexpr std::int64_t kTop63BytesPin = 100'316'664;
inline constexpr std::int64_t kTop63SlackPin = 346'632;
inline constexpr std::int64_t kTop64BytesPin = 101'908'992;
inline constexpr std::int64_t kTop64OverPin = 1'245'696;
inline constexpr std::int64_t kKStarStrictPin = 63;
inline constexpr std::int64_t kMixedK57Top64BytesPin = 100'532'736;
inline constexpr std::string_view kModeFree2 = "free2";
inline constexpr std::string_view kModeMixedK57 = "mixed_k57";
inline constexpr std::array<std::string_view, 2> kMallModes = {kModeFree2, kModeMixedK57};
inline constexpr double kMinGlobalRFloor = 0.9734;
inline constexpr double kW138MinGlobalRPin = 0.973498;
inline constexpr std::int64_t kL20E99RankPin = 2;
inline constexpr std::int64_t kLooFolds = 7;
inline constexpr std::int64_t kFree2WinsRepoPin = 7;
inline constexpr std::int64_t kFree2WinsMixedPin = 7;
inline constexpr std::int64_t kW138G2WakeupPin = 0;
inline constexpr double kJaccardFloor = 0.90;
inline constexpr double kJ62MinPin = 0.907692;
inline constexpr double kJ62MeanPin = 0.960775;
inline constexpr std::int64_t kHammingSlotsPin = 136;
inline constexpr std::int64_t kAllocSlotsTotal = 28'672;
inline constexpr std::int64_t kWaveTotalMax = 1'000'000'000'000LL; // [H] input envelope per-wave total

// ---- Pillar 2 — ST06 two-pass / storage / SNR constants --------------------------------------
inline constexpr std::int64_t kTwoPassMinEpochs = 2;
inline constexpr double kSpeedupCeiling = 4.0 / 3.0;
inline constexpr double kEStarComputePin = 1.0;
inline constexpr double kEpochsMax = 1'000'000.0;
inline constexpr double kIoOverheadMax = 1'000'000.0;
inline constexpr double kTailGo = 0.02;
inline constexpr double kTailCond = 0.10;
inline constexpr double kRelErrGate = 0.05;
inline constexpr double kTailBucketCutMinH3 = 27.0;
inline constexpr double kHPinLow = 0.5;
inline constexpr double kHPinMid = 1.5;
inline constexpr double kHPinHigh = 3.0;
inline constexpr double kHPinKill = 5.0;
inline constexpr double kHMaxEnvelope = 16.0;
inline constexpr std::int64_t kKStarLowH = 32;
inline constexpr std::int64_t kKStarH3TauGo = 1024;
inline constexpr std::int64_t kKStarH3TauCond = 64;
inline constexpr std::array<std::int64_t, 6> kKGrid = {32, 64, 128, 256, 512, 1024};
inline constexpr std::int64_t kKMaxEnvelope = 4096;
inline constexpr double kStreamBwGateMbS = 10.7;
inline constexpr double kModalVolBwBS = 1.0e9;
inline constexpr double kModalVolBwMbS = 1000.0;
inline constexpr std::int64_t kK256I32BytesPin = 1538;
inline constexpr double kSpotCapacityGbPin = 222.38;
inline constexpr std::array<std::int64_t, 4> kLayoutBytesAllowed = {1, 2, 4, 8};
inline constexpr double kBudgetUsd = 18.20;
inline constexpr double kOdRate = 4.29;
inline constexpr double kSpRate = 2.145;

namespace detail_p2 {
inline constexpr double kVocab = 131'072.0;
inline constexpr double kLSeq = 4'096.0;
inline constexpr double kDH = 4'096.0;
inline constexpr double kNLayersAttn = 32.0;
inline constexpr double kNAct = 6.7e9;
inline constexpr double kMfu = 0.35;
inline constexpr double kH100Bf16 = 989.5e12;
inline constexpr double kTCkptS = 45.0;
inline constexpr double kMtbfH = 3.0;
inline constexpr double kFwdTot = (2.0 * kNAct + 2.0 * kDH * kVocab + 4.0 * kLSeq * kDH * kNLayersAttn);
} // namespace detail_p2
// FLOP frame [H N80] — 5,209.08 / 6,945.44 / 20,836.31 tok/s.
inline constexpr double kTokOnlinePs = detail_p2::kH100Bf16 * detail_p2::kMfu / (4.0 * detail_p2::kFwdTot);
inline constexpr double kTokStudentPs = detail_p2::kH100Bf16 * detail_p2::kMfu / (3.0 * detail_p2::kFwdTot);
inline constexpr double kTokTeacherPs = detail_p2::kH100Bf16 * detail_p2::kMfu / detail_p2::kFwdTot;
inline constexpr double kOdS = (kBudgetUsd / kOdRate) * 3600.0;
inline constexpr double kSpS = (kBudgetUsd / kSpRate) * 3600.0;
inline constexpr double kOdOv = detail_p2::kTCkptS / 986.0;
// std::sqrt is not constexpr in strict C++20 (clang/libc++ reject it in constant expressions):
// runtime-initialized inline constants, defined in dependency order (identical IEEE result).
inline const double kDalyOv3h = 2.0 * std::sqrt(detail_p2::kTCkptS / (2.0 * detail_p2::kMtbfH * 3600.0));
inline constexpr double kTokOd = kOdS * kTokOnlinePs * (1.0 - kOdOv);   // ~75.93M tokens
inline const double kTokSp = kSpS * kTokOnlinePs * (1.0 - kDalyOv3h);   // ~144.59M tokens

// ---- Pillar 3 — Wave-140 lever constants [C]/[M]/[H] ------------------------------------------
inline constexpr double kTStepMs = 21.0;
inline constexpr double kTokPerStep = 4.0;
inline constexpr double kAgg0Pin = 190.476;
inline constexpr std::int64_t kNonroutedBytes = 4'257'562'720;
inline constexpr double kXTxEffGbS = 720.0;
inline constexpr double kMoeActiveB = 1.55e9;
inline constexpr double kKvLocalMs = 1.20;
inline constexpr double kTSpillDefaultMs = 6.00;
inline constexpr double kTLaunchDefaultMs = 3.50;
inline constexpr double kTNonroutedMs = static_cast<double>(kNonroutedBytes) / (kXTxEffGbS * 1e9) * 1000.0; // 5.9133
inline constexpr double kTMoeMs = kMoeActiveB / (kXTxEffGbS * 1e9) * 1000.0;                               // 2.1528
inline constexpr double kTComputeMs = kTStepMs - (kTNonroutedMs + kTMoeMs + kKvLocalMs
                                                  + kTSpillDefaultMs + kTLaunchDefaultMs);            // 2.2339
inline constexpr double kTSpillEnvelopeMs = 60.0;
inline constexpr double kTLaunchEnvelopeMs = 60.0;
inline constexpr double kTStepEnvelopeMs = 120.0;
inline constexpr std::int64_t kGdph3Fp8_4forkB = 31'653'888;
inline constexpr std::int64_t kGdph3Fp32_4forkB = 126'615'552;
inline constexpr double kL1CacheMib = static_cast<double>(kGdph3Fp8_4forkB) / static_cast<double>(kMib);               // 30.1875
inline constexpr double kL1FreedMib = static_cast<double>(kGdph3Fp32_4forkB - kGdph3Fp8_4forkB) / static_cast<double>(kMib); // 90.5625
inline constexpr double kL1NetVramMib = kL1CacheMib - kL1FreedMib;                                           // -60.375
inline constexpr std::int64_t kKvBPerPos8L = 2'624;
inline constexpr std::int64_t kL1WindowB = 4 * 4096 * kKvBPerPos8L;
inline constexpr double kL1HMax = static_cast<double>(kGdph3Fp8_4forkB) / static_cast<double>(kL1WindowB);
inline constexpr std::array<double, 3> kL1HGrid = {0.50, 0.70, 0.90};
inline constexpr std::array<double, 3> kL3PhiGrid = {0.30, 0.50, 0.70};
inline constexpr std::array<double, 2> kL2RedGrid = {0.058, 0.094};
inline constexpr double kTFlipMs = (0.5 * kTLaunchDefaultMs) / 0.70; // 2.500 ms L1-vs-L3 flip
inline constexpr double kN72APin = 0.321452420701;
inline constexpr double kN72C2Us = 11'980.0;
inline constexpr double kN72C3Us = 15'831.0;
inline constexpr double kL5MarginalPctPin = 0.02;
inline constexpr double kL5VsFixedK3PctPin = 14.83;
inline constexpr double kW138KibPerReqLo = 39.0;
inline constexpr double kW138KibPerReqHi = 52.0;
inline constexpr double kN80ReqPerMin = 418.0 / 37.51;
inline constexpr double kSysfsCliffMib = 50.0;
inline constexpr double kL4DriftLoMibPerMin = kW138KibPerReqLo * kN80ReqPerMin / 1024.0;
inline constexpr double kL4DriftHiMibPerMin = kW138KibPerReqHi * kN80ReqPerMin / 1024.0;
inline constexpr double kL4CliffLoMin = kSysfsCliffMib / kL4DriftHiMibPerMin; // 88.4 min
inline constexpr double kL4CliffHiMin = kSysfsCliffMib / kL4DriftLoMibPerMin; // 117.8 min

enum class Lever : std::uint8_t { L1 = 0, L2 = 1, L3 = 2, L4 = 3, L5 = 4 };
inline constexpr std::size_t kLeverCount = 5;
inline constexpr std::array<const char*, kLeverCount> kLeverIds = {"L1", "L2", "L3", "L4", "L5"};
inline constexpr std::array<const char*, kLeverCount> kLeverNames = {
    "XTX Hot-DSA-Block Delta-KV Cache",
    "Downward-Only Cap-8 Top-k=6",
    "EXL3 M=1..4 Fused Decode/MTP Launch Collapse",
    "Prefix-Checkpoint Compaction + Async KFD Pool Hygiene",
    "Adaptive K=2/K=3 Per-Step Spec-Depth Switcher",
};
inline constexpr std::array<const char*, kLeverCount> kLeverVerdicts = {
    kVerdictCondGo, kVerdictKill, kVerdictGo, kVerdictCondGo, kVerdictCondGo,
};
inline constexpr std::array<bool, kLeverCount> kLeverTvdZero = {true, false, true, true, true};
inline constexpr std::array<const char*, kLeverCount> kLeverComplexity = {
    "MEDIUM", "LOW-MED", "MEDIUM-HIGH", "MEDIUM", "LOW",
};

// ---- fail-closed validators (C23 flavour: NaN/+-Inf/-0.0/subnormal/envelope) ---------------
inline std::int64_t require_int(const char* name, std::int64_t v,
                                std::optional<std::int64_t> lo = std::nullopt,
                                std::optional<std::int64_t> hi = std::nullopt) {
    if (lo.has_value() && v < *lo) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " must be >= " + std::to_string(*lo));
    }
    if (hi.has_value() && v > *hi) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " must be <= " + std::to_string(*hi));
    }
    return v;
}

struct Range {
    std::optional<double> lo;
    std::optional<double> hi;
    bool lo_open = false;
    bool hi_open = false;
    bool allow_neg_zero = false;
};

inline double require_finite_number(const char* name, double v, const Range& r = {}) {
    if (!std::isfinite(v)) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " must be finite (NaN and +-Inf are rejected)");
    }
    if (std::fabs(v) >= 1e308) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " overflows the finite numeric envelope");
    }
    if (v != 0.0 && std::fabs(v) < 1e-300) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " is below the finite numeric floor");
    }
    if (v == 0.0 && !r.allow_neg_zero && std::signbit(v)) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " must not be negative zero");
    }
    if (r.lo.has_value()) {
        if (r.lo_open ? !(v > *r.lo) : !(v >= *r.lo)) {
            w140e_fail(W140EError::InvalidInput, std::string(name) + " is below its minimum");
        }
    }
    if (r.hi.has_value()) {
        if (r.hi_open ? !(v < *r.hi) : !(v <= *r.hi)) {
            w140e_fail(W140EError::InvalidInput, std::string(name) + " is above its maximum");
        }
    }
    return v;
}

inline double require_derived_finite(const char* name, double v) {
    if (!std::isfinite(v)) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " derived value is not finite");
    }
    if (v != 0.0 && std::fabs(v) < 1e-300) {
        w140e_fail(W140EError::InvalidInput, std::string(name) + " derived value is below the numeric floor");
    }
    return v;
}

inline bool require_bool(const char* /*name*/, bool v) noexcept { return v; }

inline std::string_view require_mall_mode(std::string_view mode) {
    for (std::string_view m : kMallModes) {
        if (m == mode) return m;
    }
    w140e_fail(W140EError::InvalidInput, "mode is not a pinned MALL mode");
}

// Unknown keys fail closed (Python _check_allowed_keys).
inline void check_allowed_keys(const std::vector<std::string>& keys, std::span<const std::string_view> allowed,
                               const char* name) {
    for (const std::string& k : keys) {
        bool found = false;
        for (std::string_view a : allowed) {
            if (a == k) { found = true; break; }
        }
        if (!found) {
            w140e_fail(W140EError::InvalidInput, std::string(name) + " has an unknown key");
        }
    }
}

// ---- Pillar 1 functions -----------------------------------------------------------------------
// Exact routed-expert byte cost QB*(u1+u2) + OH (mode-215 geometry; 3 = 1.5 bpw, 4 = 2.0 bpw).
inline std::int64_t expert_bytes(std::int64_t u1, std::int64_t u2) {
    const std::int64_t a = require_int("u1", u1, 0, 64);
    const std::int64_t b = require_int("u2", u2, 0, 64);
    return kQuantumBytes * (a + b) + kExpertOverheadBytes;
}

struct WaveLedgerResult {
    std::string wave_totals_json;
    std::int64_t n_waves = 0;
    std::int64_t grand_total = 0;
    std::int64_t sixwave_subtotal = 0;
    std::int64_t w138_total = 0;
    bool w138_hotperm = false;
    std::string verdict;
    std::string reason;
};

// Verify the 7-wave real-silicon SSOT ledger. `totals` must hold exactly the pinned wave names
// (unknown -> InvalidInput, missing -> InvalidInput); `hotperm` == nullptr means "unverified"
// (false). An unverified or false W138 hotperm flag yields KILL, never an exception-free pass.
inline WaveLedgerResult verify_wave_ledger(const std::map<std::string, std::int64_t>& totals,
                                           const std::map<std::string, bool>* hotperm = nullptr) {
    std::vector<std::string> keys;
    for (const auto& kv : totals) keys.push_back(kv.first);
    check_allowed_keys(keys, kWaveNames, "totals");
    for (std::string_view name : kWaveNames) {
        if (totals.find(std::string(name)) == totals.end()) {
            w140e_fail(W140EError::InvalidInput, "totals is missing a pinned wave");
        }
    }
    std::array<std::int64_t, 7> values{};
    for (std::size_t i = 0; i < kWaveNames.size(); ++i) {
        values[i] = require_int("totals[]", totals.at(std::string(kWaveNames[i])), 0, kWaveTotalMax);
    }
    bool w138_hotperm = false;
    if (hotperm != nullptr) {
        std::vector<std::string> hp_keys;
        for (const auto& kv : *hotperm) hp_keys.push_back(kv.first);
        check_allowed_keys(hp_keys, std::array<std::string_view, 1>{"w138"}, "hotperm");
        const auto it = hotperm->find("w138");
        if (it == hotperm->end()) {
            w140e_fail(W140EError::InvalidInput, "hotperm is missing the w138 flag");
        }
        w138_hotperm = require_bool("hotperm[w138]", it->second);
    }
    std::int64_t grand = 0;
    std::int64_t six = 0;
    for (std::int64_t v : values) grand += v;
    for (std::size_t i = 0; i < 6; ++i) six += values[i];
    const std::int64_t w138 = values[6];
    const bool ok = (grand == kGrandTotalPin && six == kSixWaveSubtotalPin && w138 == kW138TotalPin && w138_hotperm);
    WaveLedgerResult r;
    if (ok) {
        r.verdict = kVerdictGo;
        r.reason = "LEDGER_PIN_MATCH";
    } else if (!w138_hotperm) {
        r.verdict = kVerdictKill;
        r.reason = "W138_HOTPERM_UNVERIFIED";
    } else {
        r.verdict = kVerdictKill;
        r.reason = "LEDGER_PIN_MISMATCH";
    }
    std::string json = "[";
    for (std::size_t i = 0; i < kWaveNames.size(); ++i) {
        if (i) json += ",";
        json += "[\"" + std::string(kWaveNames[i]) + "\"," + std::to_string(values[i]) + "]";
    }
    json += "]";
    r.wave_totals_json = json;
    r.n_waves = static_cast<std::int64_t>(values.size());
    r.grand_total = grand;
    r.sixwave_subtotal = six;
    r.w138_total = w138;
    r.w138_hotperm = w138_hotperm;
    return r;
}

// Def-time-bound scope byte formula: free2 = k*B44; mixed_k57 = 57*B44 + (k-57)*B43 beyond 57.
inline std::int64_t scope_bytes_for(std::int64_t k, std::string_view mode) {
    if (mode == kModeFree2) return k * kExpertBytes44;
    if (k <= 57) return k * kExpertBytes44;
    return 57 * kExpertBytes44 + (k - 57) * kExpertBytes43;
}

// Exact strict K*: largest Top-k whose free2 scope fits the MALL cap (N81-Inv19: exactly 63).
inline std::int64_t compute_k_star_strict(std::int64_t cap = kMallCapBytes, std::int64_t b44 = kExpertBytes44,
                                          std::int64_t n_exp = kNExperts) {
    const std::int64_t c = require_int("cap", cap, 1, std::nullopt);
    const std::int64_t b = require_int("b44", b44, 1, std::nullopt);
    const std::int64_t n = require_int("n_exp", n_exp, 1, std::nullopt);
    const std::int64_t k = c / b;
    if (k < 0 || k > n) {
        w140e_fail(W140EError::InvalidInput, "derived K* is outside the expert envelope");
    }
    if (k * b > c || (k + 1) * b <= c) {
        w140e_fail(W140EError::InvalidInput, "derived K* failed the boundary verification");
    }
    return k;
}

struct MallKBoundaryResult {
    std::int64_t k = 0;
    std::string mode;
    std::int64_t scope_bytes = 0;
    std::int64_t cap_bytes = kMallCapBytes;
    std::int64_t margin_bytes = 0;
    bool fits_cap = false;
    bool is_k_star_strict = false;
    std::string verdict;
    std::string reason;
};

// Exact K-allocation MALL byte checker against the 96 MiB cap. Pins: Top-62 = 98,724,336 B PASS,
// Top-63 = 100,316,664 B PASS (slack 346,632 B, K*_strict = 63), Top-64 = 101,908,992 B KILL.
inline MallKBoundaryResult evaluate_mall_k_boundary(std::int64_t k, std::string_view mode = kModeFree2) {
    const std::int64_t kk = require_int("k", k, 0, kNExperts);
    const std::string_view mm = require_mall_mode(mode);
    const std::int64_t scope = scope_bytes_for(kk, mm);
    const std::int64_t margin = kMallCapBytes - scope;
    const bool fits = scope <= kMallCapBytes;
    const std::int64_t k_star = kMallCapBytes / kExpertBytes44;
    const bool is_star = (mm == kModeFree2 && kk == k_star && fits && scope_bytes_for(kk + 1, mm) > kMallCapBytes);
    MallKBoundaryResult r;
    r.k = kk;
    r.mode = std::string(mm);
    r.scope_bytes = scope;
    r.cap_bytes = kMallCapBytes;
    r.margin_bytes = margin;
    r.fits_cap = fits;
    r.is_k_star_strict = is_star;
    if (fits) {
        r.verdict = kVerdictPass;
        r.reason = is_star ? "K_STAR_STRICT_BOUNDARY" : "SCOPE_FITS_CAP";
    } else {
        r.verdict = kVerdictKill;
        r.reason = "SCOPE_EXCEEDS_MALL_CAP";
    }
    return r;
}

struct HotpermParityResult {
    double min_global_r = 0.0;
    std::string ranks_json;
    std::int64_t rank2_count = 0;
    std::string verdict;
    std::string reason;
};

// W138 hotperm parity gate: GO requires min_global_r >= 0.9734 and L20/e99 at rank 2 in all 7 waves.
inline HotpermParityResult evaluate_w138_hotperm_parity(double min_global_r, std::span<const std::int64_t> l20e99_ranks) {
    const double r = require_finite_number("min_global_r", min_global_r, Range{-1.0, 1.0});
    std::vector<std::int64_t> ranks;
    for (std::int64_t rank : l20e99_ranks) {
        ranks.push_back(require_int("l20e99_ranks[]", rank, 1, kNExperts));
    }
    if (ranks.size() != static_cast<std::size_t>(kLooFolds)) {
        w140e_fail(W140EError::InvalidInput, "l20e99_ranks must hold exactly 7 ranks");
    }
    std::int64_t rank2 = 0;
    for (std::int64_t rr : ranks) {
        if (rr == kL20E99RankPin) ++rank2;
    }
    HotpermParityResult res;
    if (r >= kMinGlobalRFloor && rank2 == kLooFolds) {
        res.verdict = kVerdictGo;
        res.reason = "HOTPERM_PARITY_CLEAN";
    } else if (r < kMinGlobalRFloor) {
        res.verdict = kVerdictKill;
        res.reason = "MIN_GLOBAL_R_BELOW_FLOOR";
    } else {
        res.verdict = kVerdictKill;
        res.reason = "L20_E99_RANK2_ANCHOR_BROKEN";
    }
    std::string json = "[";
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        if (i) json += ",";
        json += std::to_string(ranks[i]);
    }
    json += "]";
    res.min_global_r = r;
    res.ranks_json = json;
    res.rank2_count = rank2;
    return res;
}

struct LooDominanceResult {
    std::int64_t wins_vs_repo = 0;
    std::int64_t wins_vs_mixed_k57 = 0;
    std::int64_t w138_g2_wakeups = 0;
    std::int64_t folds = kLooFolds;
    std::string verdict;
    std::string reason;
};

// 7-fold LOO free2 dominance gate: GO requires free2 wins in every fold vs repo AND vs mixed_k57
// with zero W138 G2 cold-tier sleeper wakeups.
inline LooDominanceResult evaluate_loo_dominance(std::int64_t wins_vs_repo, std::int64_t wins_vs_mixed_k57,
                                                 std::int64_t w138_g2_wakeups, std::int64_t folds = kLooFolds) {
    const std::int64_t wr = require_int("wins_vs_repo", wins_vs_repo, 0, std::nullopt);
    const std::int64_t wm = require_int("wins_vs_mixed_k57", wins_vs_mixed_k57, 0, std::nullopt);
    const std::int64_t wake = require_int("w138_g2_wakeups", w138_g2_wakeups, 0, std::nullopt);
    const std::int64_t fd = require_int("folds", folds, 1, 64);
    if (wr > fd || wm > fd) {
        w140e_fail(W140EError::InvalidInput, "win counts exceed the fold count");
    }
    LooDominanceResult r;
    r.wins_vs_repo = wr;
    r.wins_vs_mixed_k57 = wm;
    r.w138_g2_wakeups = wake;
    r.folds = fd;
    if (wr == fd && wm == fd && wake == 0) {
        r.verdict = kVerdictGo;
        r.reason = "FREE2_LOO_DOMINANCE_7OF7";
    } else if (wake != 0) {
        r.verdict = kVerdictKill;
        r.reason = "W138_G2_SLEEPER_WAKEUP";
    } else {
        r.verdict = kVerdictKill;
        r.reason = "FREE2_LOO_DOMINANCE_BROKEN";
    }
    return r;
}

struct MapStabilityResult {
    double jaccard_min = 0.0;
    double jaccard_mean = 0.0;
    std::int64_t hamming_slots = 0;
    std::int64_t total_slots = kAllocSlotsTotal;
    double hamming_fraction = 0.0;
    bool fixed_point = false;
    std::string verdict;
    std::string reason;
};

// 6w->7w Top-62 map stability: GO requires per-layer Top-62 Jaccard min >= 0.90; the free2
// allocation Hamming fraction is tracked (pin 136/28,672 = 0.47 %, converging, not a fixed point).
inline MapStabilityResult evaluate_map_stability(double jaccard_min, double jaccard_mean, std::int64_t hamming_slots,
                                                 std::int64_t total_slots = kAllocSlotsTotal) {
    const double jmin = require_finite_number("jaccard_min", jaccard_min, Range{0.0, 1.0});
    const double jmean = require_finite_number("jaccard_mean", jaccard_mean, Range{0.0, 1.0});
    if (jmean < jmin) {
        w140e_fail(W140EError::InvalidInput, "jaccard_mean below jaccard_min");
    }
    const std::int64_t ham = require_int("hamming_slots", hamming_slots, 0, std::nullopt);
    const std::int64_t tot = require_int("total_slots", total_slots, 1, 10'000'000);
    if (ham > tot) {
        w140e_fail(W140EError::InvalidInput, "hamming_slots exceeds total_slots");
    }
    const double fraction = static_cast<double>(ham) / static_cast<double>(tot);
    const bool fixed = ham == 0;
    MapStabilityResult r;
    r.jaccard_min = jmin;
    r.jaccard_mean = jmean;
    r.hamming_slots = ham;
    r.total_slots = tot;
    r.hamming_fraction = fraction;
    r.fixed_point = fixed;
    if (jmin >= kJaccardFloor) {
        r.verdict = kVerdictGo;
        r.reason = fixed ? "MAP_FIXED_POINT" : "MAP_CONVERGING_NOT_FIXED";
    } else {
        r.verdict = kVerdictKill;
        r.reason = "JACCARD_BELOW_FLOOR";
    }
    return r;
}

// ---- Pillar 2 functions -----------------------------------------------------------------------
// Exact two-pass speedup 4E / (1 + 3E + io_overhead): E=1 -> 1.000000 exactly, E=2 -> 8/7,
// E=3 -> 1.2, asymptote 4/3 never reached; any positive io_overhead only lowers the speedup.
inline double two_pass_speedup(double epochs, double io_overhead = 0.0) {
    const double e = require_finite_number("epochs", epochs, Range{1.0, kEpochsMax});
    const double io = require_finite_number("io_overhead", io_overhead, Range{0.0, kIoOverheadMax});
    const double denom = 1.0 + 3.0 * e + io;
    const double speedup = 4.0 * e / denom;
    return require_derived_finite("speedup", speedup);
}

struct TwoPassGateResult {
    double epochs = 0.0;
    double io_overhead = 0.0;
    double speedup = 0.0;
    std::string verdict;
    std::string reason;
};

// Fail-closed two-pass verdict order (shared by evaluator and record re-derivation).
inline std::pair<const char*, const char*> two_pass_verdict(double epochs, double speedup) {
    if (speedup < 1.0) return {kVerdictKill, "IO_OVERHEAD_ERASES_GAIN"};
    if (epochs < static_cast<double>(kTwoPassMinEpochs)) return {kVerdictKill, "ONE_EPOCH_TWO_PASS_KILL"};
    if (speedup >= kSpeedupCeiling) return {kVerdictKill, "SPEEDUP_CEILING_VIOLATION"};
    return {kVerdictCondGo, "TWO_PASS_E_GE_2_COND_GO"};
}

// ST06 two-pass gate: 1-epoch two-pass is a hard KILL; allowed only at E >= 2 (COND GO) under the
// strict < 4/3 ceiling; I/O overhead pushing the speedup below 1.0 is a KILL.
inline TwoPassGateResult evaluate_two_pass_gate(double epochs, double io_overhead = 0.0) {
    const double e = require_finite_number("epochs", epochs, Range{1.0, kEpochsMax});
    const double io = require_finite_number("io_overhead", io_overhead, Range{0.0, kIoOverheadMax});
    const double speedup = require_derived_finite("speedup", 4.0 * e / (1.0 + 3.0 * e + io));
    const auto [verdict, reason] = two_pass_verdict(e, speedup);
    TwoPassGateResult r;
    r.epochs = e;
    r.io_overhead = io;
    r.speedup = speedup;
    r.verdict = verdict;
    r.reason = reason;
    return r;
}

struct StorageStreamingResult {
    std::int64_t k = 0;
    std::int64_t idx_bytes = 0;
    std::int64_t prob_bytes = 0;
    std::int64_t tail_bytes = 0;
    std::int64_t bytes_per_token = 0;
    double gb_od = 0.0;
    double gb_spot = 0.0;
    double required_mb_s = 0.0;
    bool streaming_not_binding = false;
    bool capacity_bound = false;
    std::string verdict;
    std::string reason;
};

// Fail-closed streaming verdict order (shared by evaluator and record re-derivation).
inline std::pair<const char*, const char*> storage_verdict(double required_mb_s, bool not_binding) {
    if (!not_binding) return {kVerdictKill, "STREAMING_BINDING"};
    if (required_mb_s > kStreamBwGateMbS) return {kVerdictKill, "REQUIRED_BW_OVER_VERIFIED_ENVELOPE"};
    return {kVerdictGo, "STREAMING_NOT_BINDING"};
}

// Storage/streaming bandwidth verifier: bytes/token = K*(idx+prob)+tail over the pinned N80 token
// budgets. Verified envelope K <= 256 (max 10.68 MB/s << Modal Volume 1,000 MB/s): streaming is
// never binding, storage CAPACITY is the constraint (222.38 GB spot @ K=256 i32). K > 256 rejected.
inline StorageStreamingResult evaluate_storage_streaming(std::int64_t k, std::int64_t idx_bytes = 4,
                                                         std::int64_t prob_bytes = 2, std::int64_t tail_bytes = 2) {
    const std::int64_t kk = require_int("k", k, 1, 256);
    const std::array<std::int64_t, 3> widths_in = {idx_bytes, prob_bytes, tail_bytes};
    const char* const names[3] = {"idx_bytes", "prob_bytes", "tail_bytes"};
    std::array<std::int64_t, 3> widths{};
    for (std::size_t i = 0; i < 3; ++i) {
        const std::int64_t w = require_int(names[i], widths_in[i], 1, 64);
        bool allowed = false;
        for (std::int64_t a : kLayoutBytesAllowed) {
            if (a == w) { allowed = true; break; }
        }
        if (!allowed) {
            w140e_fail(W140EError::InvalidInput, std::string(names[i]) + " is not an allowed layout width");
        }
        widths[i] = w;
    }
    const std::int64_t bpt = kk * (widths[0] + widths[1]) + widths[2];
    const double gb_od = require_derived_finite("gb_od", kTokOd * static_cast<double>(bpt) / 1e9);
    const double gb_spot = require_derived_finite("gb_spot", kTokSp * static_cast<double>(bpt) / 1e9);
    const double required_b_s = require_derived_finite("required_b_s", kTokStudentPs * static_cast<double>(bpt));
    const double required_mb_s = require_derived_finite("required_mb_s", required_b_s / 1e6);
    const bool not_binding = required_b_s < kModalVolBwBS;
    const auto [verdict, reason] = storage_verdict(required_mb_s, not_binding);
    StorageStreamingResult r;
    r.k = kk;
    r.idx_bytes = widths[0];
    r.prob_bytes = widths[1];
    r.tail_bytes = widths[2];
    r.bytes_per_token = bpt;
    r.gb_od = gb_od;
    r.gb_spot = gb_spot;
    r.required_mb_s = required_mb_s;
    r.streaming_not_binding = not_binding;
    r.capacity_bound = not_binding;
    r.verdict = verdict;
    r.reason = reason;
    return r;
}

// Entropy-indexed K*(H) selector. Pinned regimes (fail-closed outside them): H <= 1.5 -> 32;
// H == 3.0 -> 1024 at tau <= 2 % else 64 at tau <= 10 %; H >= 5.0 -> None (KILL: even K=1024
// leaves a 10.8 % tail). The open intervals (1.5, 3.0) and (3.0, 5.0) are unpinned -> rejected;
// tau > 10 % is rejected.
inline std::optional<std::int64_t> select_k_star(double h_nats, double tau = kTailCond) {
    const double h = require_finite_number("h_nats", h_nats, Range{0.0, kHMaxEnvelope});
    const double t = require_finite_number("tau", tau, Range{0.0, 1.0, /*lo_open=*/true});
    if (t > kTailCond) {
        w140e_fail(W140EError::InvalidInput, "tau exceeds the COND GO tail threshold");
    }
    if (h <= kHPinMid) return kKStarLowH;
    if (h < kHPinHigh) {
        w140e_fail(W140EError::InvalidInput, "unpinned entropy regime (1.5, 3.0)");
    }
    if (h == kHPinHigh) {
        return (t <= kTailGo) ? kKStarH3TauGo : kKStarH3TauCond;
    }
    if (h < kHPinKill) {
        w140e_fail(W140EError::InvalidInput, "unpinned entropy regime (3.0, 5.0)");
    }
    return std::nullopt;
}

// Effective bucket-cut requirement: 27x mandated at the pinned H=3.0 regime (0.025 bucket vs
// 0.675 truncation at K=32), 1x elsewhere. Not caller-overridable.
inline double effective_min_cut(double h_nats) noexcept {
    return (h_nats == kHPinHigh) ? kTailBucketCutMinH3 : 1.0;
}

struct EntropyKGateResult {
    double h_nats = 0.0;
    std::int64_t k = 0;
    double tau = 0.0;
    double tail_mass = 0.0;
    double rel_err_bucket = 0.0;
    std::optional<double> rel_err_trunc;
    bool use_tail_bucket = true;
    double min_bucket_cut = 1.0;
    std::optional<double> bucket_cut_ratio;
    std::string verdict;
    std::string reason;
};

// Fail-closed verdict order for the entropy K gate.
inline std::pair<const char*, const char*> entropy_verdict(double tail_mass, double tau, double rel_err_bucket,
                                                           const std::optional<double>& rel_err_trunc,
                                                           bool use_tail_bucket, double min_cut) {
    if (!use_tail_bucket) return {kVerdictKill, "TRUNCATION_WITHOUT_TAIL_BUCKET"};
    if (tail_mass > tau) return {kVerdictKill, "TAIL_MASS_EXCEEDS_TAU"};
    if (rel_err_bucket > kRelErrGate) return {kVerdictKill, "REL_ERR_EXCEEDS_GATE"};
    if (rel_err_trunc.has_value() && rel_err_bucket * min_cut > *rel_err_trunc) {
        return {kVerdictKill, "BUCKET_CUT_INSUFFICIENT"};
    }
    return {kVerdictGo, "TAIL_BUCKET_GO"};
}

// Entropy-indexed K gate with mandatory tail-bucket evidence. Fail-closed order: (1) truncation
// without the tail bucket is a hard KILL; (2) tail_mass > tau KILL (H=5.0 leaves 10.8 % even at
// K=1024); (3) rel_err_bucket > 0.05 KILL; (4) the bucket must cut the supplied truncation error
// by the effective minimum — 27x MANDATED at the pinned H=3.0 regime (where rel_err_trunc is itself
// mandatory), 1x elsewhere — else KILL; (5) otherwise GO.
inline EntropyKGateResult evaluate_entropy_k_gate(double h_nats, std::int64_t k, double tail_mass,
                                                  double rel_err_bucket, std::optional<double> rel_err_trunc = std::nullopt,
                                                  double tau = kTailCond, bool use_tail_bucket = true) {
    const double h = require_finite_number("h_nats", h_nats, Range{0.0, kHMaxEnvelope});
    const std::int64_t kk = require_int("k", k, 1, kKMaxEnvelope);
    const double t = require_finite_number("tau", tau, Range{0.0, 1.0, /*lo_open=*/true});
    const double tail = require_finite_number("tail_mass", tail_mass, Range{0.0, 1.0});
    const double rel_b = require_finite_number("rel_err_bucket", rel_err_bucket, Range{0.0, 1e6});
    if (rel_err_trunc.has_value()) {
        rel_err_trunc = require_finite_number("rel_err_trunc", *rel_err_trunc, Range{0.0, 1e6});
    }
    const bool bucket = require_bool("use_tail_bucket", use_tail_bucket);
    if (h == kHPinHigh && !rel_err_trunc.has_value()) {
        w140e_fail(W140EError::InvalidInput, "rel_err_trunc is mandatory at the pinned H=3.0 regime");
    }
    const double min_cut = effective_min_cut(h);
    std::optional<double> ratio;
    if (rel_err_trunc.has_value() && rel_b > 0.0) {
        ratio = require_derived_finite("bucket_cut_ratio", *rel_err_trunc / rel_b);
    }
    const auto [verdict, reason] = entropy_verdict(tail, t, rel_b, rel_err_trunc, bucket, min_cut);
    EntropyKGateResult r;
    r.h_nats = h;
    r.k = kk;
    r.tau = t;
    r.tail_mass = tail;
    r.rel_err_bucket = rel_b;
    r.rel_err_trunc = rel_err_trunc;
    r.use_tail_bucket = bucket;
    r.min_bucket_cut = min_cut;
    r.bucket_cut_ratio = ratio;
    r.verdict = verdict;
    r.reason = reason;
    return r;
}

// ---- Pillar 3 functions -----------------------------------------------------------------------
namespace detail_p3 {
inline double agg_of(double t_step_ms) { return kTokPerStep * 1000.0 / t_step_ms; }
// Compute-term remainder (identical parenthesization to the Python shared expression).
inline double compute_remainder(double t_step_ms, double kv_local_ms, double t_spill_ms, double t_launch_ms) {
    const double fixed = (kTNonroutedMs + kTMoeMs + kv_local_ms + t_spill_ms + t_launch_ms);
    return t_step_ms - fixed;
}
inline double l1_rank_gain(double t_spill_ms, double h) {
    return 100.0 * (std::min(h, kL1HMax) * t_spill_ms) / kTStepMs;
}
inline std::pair<double, double> l1_range(double t_spill_ms) {
    const double lo = 100.0 * (kL1HGrid[0] * t_spill_ms) / kTStepMs;
    const double hi = 100.0 * (std::min(kL1HGrid[2], kL1HMax) * t_spill_ms) / kTStepMs;
    return {lo, hi};
}
inline double l3_rank_gain(double phi) { return 100.0 * (phi * kTLaunchDefaultMs) / kTStepMs; }
inline std::pair<double, double> l3_range() {
    const double lo = 100.0 * (kL3PhiGrid[0] * kTLaunchDefaultMs) / kTStepMs;
    const double hi = 100.0 * (kL3PhiGrid[2] * kTLaunchDefaultMs) / kTStepMs;
    return {lo, hi};
}
struct L2Gains { double mid; double lo; double hi; };
inline L2Gains l2_gains() {
    const double lo = 100.0 * (kL2RedGrid[0] * kTMoeMs) / kTStepMs;
    const double hi = 100.0 * (kL2RedGrid[1] * kTMoeMs) / kTStepMs;
    const double mid = 100.0 * (0.5 * (kL2RedGrid[0] + kL2RedGrid[1]) * kTMoeMs) / kTStepMs;
    return {mid, lo, hi};
}
inline double l5_a_law() { return kN72C3Us / kN72C2Us - 1.0; }
} // namespace detail_p3

struct StepDecompositionResult {
    double t_step_ms = 0.0;
    double t_nonrouted_ms = kTNonroutedMs;
    double t_moe_ms = kTMoeMs;
    double kv_local_ms = 0.0;
    double t_spill_ms = 0.0;
    double t_launch_ms = 0.0;
    double t_compute_ms = 0.0;
    double agg_tok_s = 0.0;
};

// B=4 spilled step latency decomposition. Central 21.0 ms baseline: non-routed 5.9133 ms
// (4,257,562,720 B @ 720 GB/s) + active MoE 2.1528 ms (1.55 GB) + KV-local 1.20 ms + PCIe spill
// T_spill + launch T_launch + compute remainder 2.2339 ms. Fail-closed when the fixed components
// meet or exceed the step budget.
inline StepDecompositionResult decompose_spilled_step(double t_spill_ms = kTSpillDefaultMs,
                                                      double t_launch_ms = kTLaunchDefaultMs,
                                                      double kv_local_ms = kKvLocalMs,
                                                      double t_step_ms = kTStepMs) {
    const double spill = require_finite_number("t_spill_ms", t_spill_ms, Range{0.0, kTSpillEnvelopeMs});
    const double launch = require_finite_number("t_launch_ms", t_launch_ms, Range{0.0, kTLaunchEnvelopeMs});
    const double kv = require_finite_number("kv_local_ms", kv_local_ms, Range{0.0, kTLaunchEnvelopeMs});
    const double step = require_finite_number("t_step_ms", t_step_ms, Range{0.0, kTStepEnvelopeMs, /*lo_open=*/true});
    const double compute = detail_p3::compute_remainder(step, kv, spill, launch);
    if (compute <= 0.0) {
        w140e_fail(W140EError::InvalidInput, "spilled step components exceed the step budget");
    }
    require_derived_finite("t_compute_ms", compute);
    const double agg = require_derived_finite("agg_tok_s", detail_p3::agg_of(step));
    StepDecompositionResult r;
    r.t_step_ms = step;
    r.t_nonrouted_ms = kTNonroutedMs;
    r.t_moe_ms = kTMoeMs;
    r.kv_local_ms = kv;
    r.t_spill_ms = spill;
    r.t_launch_ms = launch;
    r.t_compute_ms = compute;
    r.agg_tok_s = agg;
    return r;
}

struct LeverResult {
    std::string lever_id;
    std::string name;
    std::string verdict;
    double gain_lo_pct = 0.0;
    double gain_hi_pct = 0.0;
    double rank_gain_pct = 0.0;
    double vram_net_mib = 0.0;
    bool tvd_zero = false;
    std::string complexity;
    std::string reason;
};

inline LeverResult make_lever_result(Lever lv, const char* reason, double lo, double hi, double rank, double vram) {
    const std::size_t i = static_cast<std::size_t>(lv);
    LeverResult r;
    r.lever_id = kLeverIds[i];
    r.name = kLeverNames[i];
    r.verdict = kLeverVerdicts[i];
    r.gain_lo_pct = require_derived_finite("gain_lo_pct", lo);
    r.gain_hi_pct = require_derived_finite("gain_hi_pct", hi);
    r.rank_gain_pct = require_derived_finite("rank_gain_pct", rank);
    r.vram_net_mib = vram;
    r.tvd_zero = kLeverTvdZero[i];
    r.complexity = kLeverComplexity[i];
    r.reason = reason;
    return r;
}

// L1 Hot-DSA-Block Delta-KV cache: save = min(h, h_max) * T_spill; net VRAM -60.375 MiB; TVD=0.
// Becomes the #1 lever iff measured T_spill >= 2.500 ms (wire counter [NOT RUN]).
inline LeverResult evaluate_l1_delta_kv(double t_spill_ms, double h = 0.70, double spill_env = kTSpillEnvelopeMs) {
    const double spill = require_finite_number("t_spill_ms", t_spill_ms, Range{0.0, spill_env});
    const double hh = require_finite_number("h", h, Range{0.0, 1.0, /*lo_open=*/true});
    const double rank = require_derived_finite("rank_gain_pct", detail_p3::l1_rank_gain(spill, hh));
    const auto [lo, hi] = detail_p3::l1_range(spill);
    return make_lever_result(Lever::L1, "COND_GO_GATED_ON_MEASURED_T_SPILL_WIRE_COUNTER",
                             lo, hi, rank, kL1NetVramMib);
}

// L3 EXL3 M=1..4 launch collapse: save = phi * 3.50 ms (phi grid 0.30/0.50/0.70 -> +5.0..+11.7 %),
// independent of T_spill; TVD=0 (pure kernel engineering).
inline LeverResult evaluate_l3_launch_collapse(double phi = 0.50) {
    const double ph = require_finite_number("phi", phi, Range{0.0, 1.0, /*lo_open=*/true});
    const double rank = require_derived_finite("rank_gain_pct", detail_p3::l3_rank_gain(ph));
    const auto [lo, hi] = detail_p3::l3_range();
    return make_lever_result(Lever::L3, "GO_SPILL_ROBUST_KERNEL_ENGINEERING", lo, hi, rank, -2.0);
}

// L2 downward-only Cap-8 Top-k=6: hard KILL (+0.595..+0.964 % wall-time gain against TVD>0
// router quality risk, top-k 10 -> 6 — the worst gain/risk ratio of the five levers).
inline LeverResult evaluate_l2_cap8_topk6() {
    const detail_p3::L2Gains g = detail_p3::l2_gains();
    return make_lever_result(Lever::L2, "KILL_TVD_GT_0_WORST_GAIN_RISK_RATIO", g.lo, g.hi, g.mid, 0.0);
}

// L5 adaptive K=2/K=3 spec-depth switcher: exact law constant a = C3/C2 - 1 = 0.321452420701
// (re-derived fail-closed from the pinned step costs); +0.02 % marginal over best-fixed.
inline LeverResult evaluate_l5_adaptive_k() {
    const double a_law = detail_p3::l5_a_law();
    if (std::fabs(a_law - kN72APin) >= 1e-9) {
        w140e_fail(W140EError::InvalidInput, "N72 law constant drifted from the pin");
    }
    return make_lever_result(Lever::L5, "COND_GO_INSURANCE_ONLY_MARGINAL_OVER_BEST_FIXED",
                             kL5MarginalPctPin, kL5VsFixedK3PctPin, kL5MarginalPctPin, 0.0);
}

// L4 prefix-compaction + KFD pool hygiene: 0 % direct speed; mandatory insurance against the
// SYSFS 50 MiB cliff at 0.424-0.566 MiB/min drift -> 88.4-117.8 min unmitigated.
inline LeverResult evaluate_l4_kfd_hygiene() {
    return make_lever_result(Lever::L4, "COND_GO_CLIFF_INSURANCE_MANDATORY_RELIABILITY", 0.0, 0.0, 0.0, 0.0);
}

struct LeverEntry {
    std::string id;
    std::string verdict;
    double rank_gain_pct = 0.0;
    double gain_lo_pct = 0.0;
    double gain_hi_pct = 0.0;
};

// Canonical per-lever entry list (shared expression source of truth).
inline std::array<LeverEntry, kLeverCount> expected_lever_entries(double t_spill_ms, double h, double phi) {
    const auto [l1_lo, l1_hi] = detail_p3::l1_range(t_spill_ms);
    const auto [l3_lo, l3_hi] = detail_p3::l3_range();
    const detail_p3::L2Gains l2 = detail_p3::l2_gains();
    std::array<LeverEntry, kLeverCount> e{};
    e[0] = {"L1", kLeverVerdicts[0], detail_p3::l1_rank_gain(t_spill_ms, h), l1_lo, l1_hi};
    e[1] = {"L2", kLeverVerdicts[1], l2.mid, l2.lo, l2.hi};
    e[2] = {"L3", kLeverVerdicts[2], detail_p3::l3_rank_gain(phi), l3_lo, l3_hi};
    e[3] = {"L4", kLeverVerdicts[3], 0.0, 0.0, 0.0};
    e[4] = {"L5", kLeverVerdicts[4], kL5MarginalPctPin, kL5MarginalPctPin, kL5VsFixedK3PctPin};
    return e;
}

struct LeverRankingResult {
    double t_spill_ms = 0.0;
    double h = 0.0;
    double phi = 0.0;
    double t_flip_ms = kTFlipMs;
    std::string top_lever;
    std::vector<std::string> ranking;
    std::vector<std::string> kill_levers;
    double l1_gain_lo_pct = 0.0;
    double l1_gain_hi_pct = 0.0;
    double l3_gain_lo_pct = 0.0;
    double l3_gain_hi_pct = 0.0;
    double l1_h_max = kL1HMax;
    double l5_a_law = 0.0;
    double l4_cliff_lo_min = kL4CliffLoMin;
    double l4_cliff_hi_min = kL4CliffHiMin;
    std::array<LeverEntry, kLeverCount> levers; // canonical L1..L5 order
};

// Wave-140 engine lever ranking gate: #1 = L1 Delta-KV (COND GO) iff measured T_spill >= 2.500 ms
// (flip t_flip = (0.5*3.50)/0.70 at h=0.70/phi=0.50 central), else #1 = L3 Launch Collapse (GO,
// spill-robust). L2 Cap-8 Top-k=6 is a hard KILL in every ranking (TVD>0). Ranking order is by
// honest central gain (rank_gain_pct), ties broken by lever id.
inline LeverRankingResult rank_wave140_levers(double t_spill_ms, double h = 0.70, double phi = 0.50) {
    const double spill = require_finite_number("t_spill_ms", t_spill_ms, Range{0.0, kTSpillEnvelopeMs});
    const double hh = require_finite_number("h", h, Range{0.0, 1.0, /*lo_open=*/true});
    const double ph = require_finite_number("phi", phi, Range{0.0, 1.0, /*lo_open=*/true});
    const std::array<LeverEntry, kLeverCount> entries = expected_lever_entries(spill, hh, ph);
    std::vector<LeverEntry> order(entries.begin(), entries.end());
    std::stable_sort(order.begin(), order.end(), [](const LeverEntry& a, const LeverEntry& b) {
        if (a.rank_gain_pct != b.rank_gain_pct) return a.rank_gain_pct > b.rank_gain_pct;
        return a.id < b.id;
    });
    LeverRankingResult r;
    for (const LeverEntry& e : order) {
        r.ranking.push_back(e.id);
        if (e.verdict == kVerdictKill) r.kill_levers.push_back(e.id);
    }
    r.t_spill_ms = spill;
    r.h = hh;
    r.phi = ph;
    r.t_flip_ms = kTFlipMs;
    r.top_lever = (spill >= kTFlipMs) ? "L1" : "L3";
    const auto [l1_lo, l1_hi] = detail_p3::l1_range(spill);
    const auto [l3_lo, l3_hi] = detail_p3::l3_range();
    r.l1_gain_lo_pct = l1_lo;
    r.l1_gain_hi_pct = l1_hi;
    r.l3_gain_lo_pct = l3_lo;
    r.l3_gain_hi_pct = l3_hi;
    r.l1_h_max = kL1HMax;
    r.l5_a_law = detail_p3::l5_a_law();
    r.l4_cliff_lo_min = kL4CliffLoMin;
    r.l4_cliff_hi_min = kL4CliffHiMin;
    r.levers = entries;
    return r;
}

} // namespace c23

} // namespace hf::nemochonk::w140e
