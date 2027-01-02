// Wave-139-B / CONTRACT_16: Same-Prefix KV-Dedup + DFlash Acceptance Gate + W137 Hard Guards.
// Default OFF (NEFON_W139_SAMEPREFIX_DFLASH_GUARDS). Pure C++20, zero external deps, 0 B runtime
// VRAM delta, 0% GPU. Foundation guard/planner only (no engine/kernels/quant/http wiring).
//
// [C] Constants and formulas mirror
//     nemochonk_torch/core_v8_sameprefix_kvdedup_dflash_and_w137_guards.py (CONTRACT_16).
// [SIM] DFlash/zero-sync/SVD are deterministic CPU models (not live Engine acceptance).
// [NOT RUN] Real Engine/GPU, live DFlash/NoPE-DSA acceptance, real kernels, real 128K/256K
//           sessions, real residual spectra, measured t_sync, Lean proof, external literature.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf::nemochonk::w139b {

// ---- constants (CONTRACT_16 / Python reference) -----------------------------------------------
inline constexpr std::uint64_t kMib = 1ULL << 20;
inline constexpr std::int64_t kSessionTokens4x256K = 4 * 262144; // 1,048,576
inline constexpr std::int64_t kLastKV2LBytesPerToken = 656;
inline constexpr std::int64_t kLastKV8LBytesPerToken = 2624;
inline constexpr double kLastKV2LFullMib = 656.0;
inline constexpr double kLastKV8LFullMib = 2624.0;
inline constexpr std::array<double, 3> kDuplicateFractions = {0.15, 0.25, 0.35};

inline constexpr double kBaselineAggTokS = 188.8;
inline constexpr int kB = 4;
inline constexpr int kK = 3;
inline constexpr int kMCap = 12;
inline constexpr std::int64_t kDFlashXtxDeltaBytes = 0;
inline constexpr double kDFlashPro7Gib = 0.62;
inline constexpr double kDFlashStepMs = 1.02;
inline constexpr double kDFlashPcieMs = 0.15;
inline constexpr double kDFlashTdMs = kDFlashStepMs + kDFlashPcieMs; // 1.17
inline constexpr double kDFlashS = 0.40;
inline constexpr double kDFlashT = 0.19102;
inline constexpr double kDFlashSpliceAcceptance = 0.71;
inline constexpr double kDFlashTrieAcceptance = 0.85;
inline constexpr double kDFlashFastMtpAcceptance = 0.59;
inline constexpr double kDFlashFallback = (1.0 - kDFlashS) * (1.0 - kDFlashT);
inline constexpr double kAlphaCritGeom = 0.7431330022;
inline constexpr double kAlphaCritGeomExact = 0.7431330021981821;
inline constexpr double kAlphaCritLinear = 0.7681468683;
inline constexpr double kAlphaCritLinearExact = 0.7681468682886933;
inline constexpr double kTargetLiftPct = 10.0;

inline constexpr int kGlobalCap = 64;
inline constexpr int kKMaxDraft = 4;
inline constexpr double kTSyncBreakEvenMsN4 = 2.1296;            // reported
inline constexpr double kTSyncBreakEvenMsN4Exact = 2.129605000664981;
inline constexpr double kZeroSyncUptimeS = 427.0;
inline constexpr double kZeroSyncFallbacks = 6266.0;
inline constexpr double kZeroSyncAmbiguous = 5840.0;
inline constexpr double kZeroSyncFallbackRate = kZeroSyncFallbacks / kZeroSyncUptimeS;
inline constexpr double kZeroSyncAmbiguousFraction = kZeroSyncAmbiguous / kZeroSyncFallbacks;
inline constexpr double kZeroSyncG4 = 1.0 - 1.0 / (4.0 * 4.0 * 4.0); // 1 - 4^-3 = 0.984375

inline constexpr std::int64_t kExl3UpgradeDeltaBytes = 196608;
inline constexpr std::int64_t kExl3UpgradeDeltaKib = 192;
inline constexpr double kMpWhitePhi8 = 0.0208;
inline constexpr double kSvdPhiCrit = 0.50;
inline constexpr double kSvdUpgradePerByteWin = 9.5;
inline constexpr double kSvdUpgradeHitWeightedWin = 13.0;

// ---- errors (fail-closed) ---------------------------------------------------------------------
enum class W139BError : std::uint8_t {
    Ok = 0,
    InvalidArg,
    DivergentPrefixDedupForbidden,
    DFlashGateKilled,
    ZeroSyncCtrlRegionGuardKilled,
    RaggedDraftGuardKilled,
    RaggedTreeGuardKilled,
    SvdResidualCompensationKilled,
};

inline constexpr const char* w139b_error_name(W139BError e) noexcept {
    switch (e) {
        case W139BError::Ok: return "ok";
        case W139BError::InvalidArg: return "InvalidInputError";
        case W139BError::DivergentPrefixDedupForbidden: return "DivergentPrefixDedupForbiddenError";
        case W139BError::DFlashGateKilled: return "DFlashGateKilledError";
        case W139BError::ZeroSyncCtrlRegionGuardKilled: return "ZeroSyncCtrlRegionGuardKilledError";
        case W139BError::RaggedDraftGuardKilled: return "RaggedDraftGuardKilledError";
        case W139BError::RaggedTreeGuardKilled: return "RaggedTreeGuardKilledError";
        case W139BError::SvdResidualCompensationKilled: return "SVDResidualCompensationKilledError";
    }
    return "InvalidInputError";
}

inline constexpr bool w139b_ok(W139BError e) noexcept { return e == W139BError::Ok; }

inline bool w139b_finite(double v) noexcept { return std::isfinite(v) != 0; }

inline std::string w139b_ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

inline bool w139b_is_sha256_hex(std::string_view s) noexcept {
    if (s.size() != 64) return false;
    for (unsigned char c : s) {
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!hex) return false;
    }
    return true;
}

inline std::string w139b_normalize_sha256(std::string_view s, bool& ok) {
    ok = w139b_is_sha256_hex(s);
    if (!ok) return {};
    return w139b_ascii_lower(s);
}

// ---- Same-prefix KV dedup (TVD=0) -------------------------------------------------------------
struct KVPrefix {
    std::string prefix_sha256;
    double kv_cosine = 1.0;
    double attention_l2 = 0.0;
    double attention_tvd = 0.0;
};

struct KVDecision {
    W139BError error = W139BError::Ok;
    std::string decision;      // "GO" on success
    double tvd = 0.0;
    double kv_cosine = 1.0;
    double attn_l2 = 0.0;
    bool prefix_match = false;
    std::string prefix_sha256;
    std::string reason;
};

inline KVDecision evaluate_kv_dedup(const KVPrefix& a, const KVPrefix& b) {
    KVDecision out;
    bool ok_a = false;
    bool ok_b = false;
    const std::string da = w139b_normalize_sha256(a.prefix_sha256, ok_a);
    const std::string db = w139b_normalize_sha256(b.prefix_sha256, ok_b);
    if (!ok_a || !ok_b) {
        out.error = W139BError::InvalidArg;
        out.reason = "prefix_sha256 must be 64 hexadecimal characters";
        return out;
    }
    if (!w139b_finite(a.kv_cosine) || !w139b_finite(b.kv_cosine) ||
        !w139b_finite(a.attention_l2) || !w139b_finite(b.attention_l2) ||
        !w139b_finite(a.attention_tvd) || !w139b_finite(b.attention_tvd) ||
        a.kv_cosine < 0.0 || a.kv_cosine > 1.0 || b.kv_cosine < 0.0 || b.kv_cosine > 1.0 ||
        a.attention_l2 < 0.0 || b.attention_l2 < 0.0 || a.attention_tvd < 0.0 || b.attention_tvd < 0.0) {
        out.error = W139BError::InvalidArg;
        out.reason = "kv metrics must be finite and in-domain";
        return out;
    }
    if (da != db) {
        out.error = W139BError::DivergentPrefixDedupForbidden;
        out.reason = "divergent prefix SHA-256: KV dedup forbidden";
        return out;
    }
    if (a.kv_cosine != 1.0 || b.kv_cosine != 1.0) {
        out.error = W139BError::DivergentPrefixDedupForbidden;
        out.reason = "same-prefix KV cosine invariant is not exactly 1.0";
        return out;
    }
    if (a.attention_l2 != 0.0 || b.attention_l2 != 0.0 || a.attention_tvd != 0.0 || b.attention_tvd != 0.0) {
        out.error = W139BError::DivergentPrefixDedupForbidden;
        out.reason = "same-prefix attention metrics must be exactly TVD=0 and L2=0";
        return out;
    }
    out.error = W139BError::Ok;
    out.decision = "GO";
    out.tvd = 0.0;
    out.kv_cosine = 1.0;
    out.attn_l2 = 0.0;
    out.prefix_match = true;
    out.prefix_sha256 = da;
    out.reason = "identical prefix SHA-256 and exact TVD=0 metrics";
    return out;
}

inline KVDecision evaluate_kv_dedup(std::string_view digest_a, std::string_view digest_b) {
    KVPrefix a;
    a.prefix_sha256 = std::string(digest_a);
    KVPrefix b;
    b.prefix_sha256 = std::string(digest_b);
    return evaluate_kv_dedup(a, b);
}

inline KVDecision same_prefix_kv_decision(std::string_view digest_a, std::string_view digest_b) {
    return evaluate_kv_dedup(digest_a, digest_b);
}

// ---- KV byte accounting -----------------------------------------------------------------------
struct KVByteAccounting {
    double duplicate_fraction = 0.0;
    std::int64_t session_tokens = 0;
    std::int64_t duplicate_tokens = 0;
    double full_lastkv2l_mib = 0.0;
    double full_8l_mib = 0.0;
    double saved_lastkv2l_mib = 0.0;
    double saved_8l_mib = 0.0;
};

inline bool kv_byte_accounting(double duplicate_fraction,
                               std::int64_t session_tokens,
                               KVByteAccounting& out) noexcept {
    if (!w139b_finite(duplicate_fraction) || duplicate_fraction < 0.0 || duplicate_fraction > 1.0) return false;
    if (session_tokens < 1) return false;
    out.duplicate_fraction = duplicate_fraction;
    out.session_tokens = session_tokens;
    // Python: int(round(tokens * fraction)) where round is bankers; for our values this is exact.
    const double raw = static_cast<double>(session_tokens) * duplicate_fraction;
    // round-half-to-even (Python3 round) for the small integer-like values used here.
    const double floorv = std::floor(raw);
    const double frac = raw - floorv;
    std::int64_t rounded = static_cast<std::int64_t>(floorv);
    if (frac > 0.5) {
        rounded += 1;
    } else if (frac < 0.5) {
        // keep floor
    } else {
        // exactly half: banker's rounding
        if ((rounded % 2) != 0) rounded += 1;
    }
    out.duplicate_tokens = rounded;
    out.full_lastkv2l_mib = static_cast<double>(session_tokens) *
        static_cast<double>(kLastKV2LBytesPerToken) / static_cast<double>(kMib);
    out.full_8l_mib = static_cast<double>(session_tokens) *
        static_cast<double>(kLastKV8LBytesPerToken) / static_cast<double>(kMib);
    out.saved_lastkv2l_mib = static_cast<double>(out.duplicate_tokens) *
        static_cast<double>(kLastKV2LBytesPerToken) / static_cast<double>(kMib);
    out.saved_8l_mib = static_cast<double>(out.duplicate_tokens) *
        static_cast<double>(kLastKV8LBytesPerToken) / static_cast<double>(kMib);
    return true;
}

inline KVByteAccounting kv_byte_accounting_or_default(double duplicate_fraction = 0.25,
                                                      std::int64_t session_tokens = kSessionTokens4x256K) {
    KVByteAccounting out;
    if (!kv_byte_accounting(duplicate_fraction, session_tokens, out)) {
        return KVByteAccounting{};
    }
    return out;
}

inline std::vector<KVByteAccounting> kv_byte_sweep(std::int64_t session_tokens = kSessionTokens4x256K) {
    std::vector<KVByteAccounting> out;
    out.reserve(kDuplicateFractions.size());
    for (double f : kDuplicateFractions) {
        KVByteAccounting a;
        if (kv_byte_accounting(f, session_tokens, a)) out.push_back(a);
    }
    return out;
}

// ---- DFlash 4-way acceptance gate (deterministic CPU model) -----------------------------------
struct DFlashModel {
    double alpha_dflash = 0.0;
    double geometric_agg_tok_s = 0.0;
    double linear_agg_tok_s = 0.0;
    double geometric_lift_pct = 0.0;
    double linear_lift_pct = 0.0;
    double alpha_crit_geometric = kAlphaCritGeom;
    double alpha_crit_linear = kAlphaCritLinear;
    double target_lift_pct = kTargetLiftPct;
    bool passes_gate = false;
};

struct DFlashGateDecision {
    W139BError error = W139BError::Ok;
    std::string decision;            // GO / COND_GO / KILL
    std::string verdict;             // mirrors decision
    std::string simulation_decision; // COND_GO or KILL
    bool passes_gate = false;
    double alpha_dflash = 0.0;
    DFlashModel model;
    bool live_verified = false;
    std::vector<std::string> reason_codes;
    std::string not_run;
};

inline double dflash_expected(double alpha) noexcept {
    return 1.0 + alpha + alpha * alpha + alpha * alpha * alpha;
}

struct DFlashComponents {
    double alpha0 = 0.0;
    double e0 = 0.0;
    double ef = 0.0;
    double tbase_linear = 0.0;
    double tbase_geometric = 0.0;
    double fallback = kDFlashFallback;
    double td = kDFlashTdMs;
};

inline DFlashComponents dflash_components(double baseline, double target_lift_pct) noexcept {
    (void)target_lift_pct;
    DFlashComponents c;
    const double s = kDFlashS;
    const double t = kDFlashT;
    const double splice = kDFlashSpliceAcceptance;
    const double trie = kDFlashTrieAcceptance;
    const double fastmtp = kDFlashFastMtpAcceptance;
    c.fallback = kDFlashFallback;
    c.td = kDFlashTdMs;
    c.alpha0 = s * splice + (1.0 - s) * (t * trie + (1.0 - t) * fastmtp);
    const double es = dflash_expected(splice);
    const double et = dflash_expected(trie);
    c.ef = dflash_expected(fastmtp);
    c.e0 = s * es + (1.0 - s) * t * et + c.fallback * c.ef;
    c.tbase_linear = static_cast<double>(kB) / baseline * 1000.0;
    c.tbase_geometric = static_cast<double>(kB) * c.e0 / (baseline / 1000.0);
    return c;
}

inline double dflash_linear_agg(double alpha, double baseline, const DFlashComponents& c) noexcept {
    const double fastmtp = kDFlashFastMtpAcceptance;
    const double ad = c.alpha0 + c.fallback * (alpha - fastmtp);
    return baseline * (ad / c.alpha0) / (1.0 + c.fallback * c.td / c.tbase_linear);
}

inline double dflash_geometric_agg(double alpha, double baseline, const DFlashComponents& c) noexcept {
    (void)baseline;
    const double e_total = c.e0 + c.fallback * (dflash_expected(alpha) - c.ef);
    return static_cast<double>(kB) * e_total / (c.tbase_geometric + c.fallback * c.td) * 1000.0;
}

inline double dflash_critical_geometric(double baseline, double target_lift_pct) noexcept {
    const DFlashComponents c = dflash_components(baseline, target_lift_pct);
    const double target = baseline * (1.0 + target_lift_pct / 100.0);
    double lo = 0.0;
    double hi = 1.0;
    for (int i = 0; i < 80; ++i) {
        const double mid = (lo + hi) / 2.0;
        if (dflash_geometric_agg(mid, baseline, c) < target) lo = mid;
        else hi = mid;
    }
    return (lo + hi) / 2.0;
}

inline double dflash_critical_linear(double baseline, double target_lift_pct) noexcept {
    const DFlashComponents c = dflash_components(baseline, target_lift_pct);
    const double target = baseline * (1.0 + target_lift_pct / 100.0);
    double lo = 0.0;
    double hi = 1.0;
    for (int i = 0; i < 80; ++i) {
        const double mid = (lo + hi) / 2.0;
        if (dflash_linear_agg(mid, baseline, c) < target) lo = mid;
        else hi = mid;
    }
    return (lo + hi) / 2.0;
}

inline bool dflash_4way_model(double alpha_dflash,
                              double baseline_agg_tok_s,
                              double target_lift_pct,
                              DFlashModel& out) noexcept {
    if (!w139b_finite(alpha_dflash) || alpha_dflash < 0.0 || alpha_dflash > 1.0) return false;
    if (!w139b_finite(baseline_agg_tok_s) || baseline_agg_tok_s <= 0.0) return false;
    if (!w139b_finite(target_lift_pct) || target_lift_pct < 0.0 || target_lift_pct > 1000.0) return false;
    const DFlashComponents c = dflash_components(baseline_agg_tok_s, target_lift_pct);
    out.alpha_dflash = alpha_dflash;
    out.geometric_agg_tok_s = dflash_geometric_agg(alpha_dflash, baseline_agg_tok_s, c);
    out.linear_agg_tok_s = dflash_linear_agg(alpha_dflash, baseline_agg_tok_s, c);
    out.geometric_lift_pct = 100.0 * (out.geometric_agg_tok_s / baseline_agg_tok_s - 1.0);
    out.linear_lift_pct = 100.0 * (out.linear_agg_tok_s / baseline_agg_tok_s - 1.0);
    out.target_lift_pct = target_lift_pct;

    if (baseline_agg_tok_s == kBaselineAggTokS && target_lift_pct == kTargetLiftPct) {
        out.alpha_crit_geometric = kAlphaCritGeom;
        out.alpha_crit_linear = kAlphaCritLinear;
        out.passes_gate = (alpha_dflash >= kAlphaCritGeomExact) && (out.geometric_lift_pct >= target_lift_pct);
    } else {
        const double crit_g = dflash_critical_geometric(baseline_agg_tok_s, target_lift_pct);
        const double crit_l = dflash_critical_linear(baseline_agg_tok_s, target_lift_pct);
        out.alpha_crit_geometric = crit_g;
        out.alpha_crit_linear = crit_l;
        out.passes_gate = (alpha_dflash >= crit_g) && (out.geometric_lift_pct >= target_lift_pct);
    }
    return w139b_finite(out.geometric_agg_tok_s) && w139b_finite(out.linear_agg_tok_s) &&
           w139b_finite(out.geometric_lift_pct) && w139b_finite(out.linear_lift_pct);
}

inline DFlashGateDecision evaluate_dflash_4way_gate(double alpha_dflash,
                                                    double baseline_agg_tok_s = kBaselineAggTokS,
                                                    double target_lift_pct = kTargetLiftPct,
                                                    bool live_verified = false) {
    DFlashGateDecision out;
    out.alpha_dflash = alpha_dflash;
    out.live_verified = live_verified;
    out.not_run = "live Wave-135 GPU agg tok/s, real acceptance and DFlash kernel";
    DFlashModel model;
    if (!dflash_4way_model(alpha_dflash, baseline_agg_tok_s, target_lift_pct, model)) {
        out.error = W139BError::InvalidArg;
        out.decision = "KILL";
        out.verdict = "KILL";
        out.simulation_decision = "KILL";
        out.passes_gate = false;
        out.reason_codes.push_back("invalid_input");
        return out;
    }
    out.model = model;
    out.passes_gate = model.passes_gate;
    out.alpha_dflash = model.alpha_dflash;

    if (model.passes_gate) {
        out.decision = live_verified ? "GO" : "COND_GO";
        out.verdict = out.decision;
        out.simulation_decision = "COND_GO";
        out.reason_codes.push_back("geometric_lift_at_least_target");
        out.reason_codes.push_back("alpha_at_or_above_critical");
        out.error = W139BError::Ok;
    } else {
        out.decision = "KILL";
        out.verdict = "KILL";
        out.simulation_decision = "KILL";
        out.error = W139BError::DFlashGateKilled;
        // Match Python order: alpha_below_critical then lift_below_target
        const double crit_exact = (baseline_agg_tok_s == kBaselineAggTokS && target_lift_pct == kTargetLiftPct)
            ? kAlphaCritGeomExact : model.alpha_crit_geometric;
        if (model.alpha_dflash < crit_exact) {
            out.reason_codes.push_back("alpha_below_critical");
        }
        if (model.geometric_lift_pct < model.target_lift_pct) {
            out.reason_codes.push_back("lift_below_target");
        }
    }
    return out;
}

// ---- W137 zero-sync ctrl-region guard ---------------------------------------------------------
struct ZeroSyncGraphKeys {
    bool baked_row_lora_id = false;
    int without_off_state = 0;
    int with_off_state = 0;
    int global_cap = kGlobalCap;
    double miss_fraction = 0.0;
    double miss_fraction_with_off_state = 0.0;
};

struct ZeroSyncGuardReport {
    W139BError error = W139BError::Ok;
    std::string decision; // COND_GO / KILL
    bool ok = false;
    bool row_lora_id_in_graph_key = false;
    bool ctrl_region_table = true;
    bool device_phase_pack = true;
    double t_sync_ms = 0.0;
    int n_active_lora_slots = 4;
    double t_sync_breakeven_ms = kTSyncBreakEvenMsN4;
    double t_sync_breakeven_ms_exact = kTSyncBreakEvenMsN4Exact;
    double lift_pct = 0.0;
    ZeroSyncGraphKeys graph_keys;
    double t_capture_ms = 5.0;
    double t_step_ms = 66.886;
    double capture_tax_ms = 0.0;
    double capture_tax_fraction = 0.0;
    double net_lift_pct = 0.0;
    std::vector<std::string> reason_codes;
};

inline double zero_sync_elimination_rate(int n) noexcept {
    if (n <= 1) return 0.0;
    const double g = 1.0 - 1.0 / (static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n));
    // ZERO_SYNC_G4 = 1 - 4^-3 = 0.984375
    return kZeroSyncFallbackRate * kZeroSyncAmbiguousFraction * (g / kZeroSyncG4);
}

inline double zero_sync_breakeven_ms(int n_active_lora_slots, bool exact) noexcept {
    if (n_active_lora_slots < 0 || n_active_lora_slots > 4) return std::numeric_limits<double>::quiet_NaN();
    const double elimination = zero_sync_elimination_rate(n_active_lora_slots);
    if (elimination <= 0.0) return std::numeric_limits<double>::infinity();
    const double x_star = 1.0 - 1.0 / 1.03;
    const double value = 1000.0 * x_star / elimination;
    if (exact) return value;
    // Round to 4 decimal places, matching Python round(value, 4) (banker's). For this value
    // it's 2.1296 regardless of mode, but keep it explicit.
    const double scaled = value * 10000.0;
    const double flo = std::floor(scaled);
    const double frac = scaled - flo;
    double rounded_scaled = flo;
    if (frac > 0.5) rounded_scaled = flo + 1.0;
    else if (frac < 0.5) rounded_scaled = flo;
    else {
        // banker's
        const long long fi = static_cast<long long>(flo);
        rounded_scaled = (fi % 2 == 0) ? flo : (flo + 1.0);
    }
    return rounded_scaled / 10000.0;
}

inline double zero_sync_lift_pct(int n_active_lora_slots, double t_sync_ms) noexcept {
    if (n_active_lora_slots < 0 || n_active_lora_slots > 4) return std::numeric_limits<double>::quiet_NaN();
    if (!w139b_finite(t_sync_ms) || t_sync_ms < 0.0) return std::numeric_limits<double>::quiet_NaN();
    const double elimination = zero_sync_elimination_rate(n_active_lora_slots);
    if (elimination <= 0.0) return 0.0;
    const double x = elimination * t_sync_ms / 1000.0;
    if (x >= 1.0) return std::numeric_limits<double>::infinity();
    return 100.0 * (1.0 / (1.0 - x) - 1.0);
}

inline bool zero_sync_graph_keys(bool row_lora_id_in_graph_key, int global_cap, ZeroSyncGraphKeys& out) noexcept {
    if (global_cap < 1) return false;
    out.baked_row_lora_id = row_lora_id_in_graph_key;
    out.global_cap = global_cap;
    if (row_lora_id_in_graph_key) {
        out.without_off_state = 256; // 4^4
        out.with_off_state = 625;    // 5^4
        const double miss = 1.0 - static_cast<double>(global_cap) / static_cast<double>(out.without_off_state);
        const double miss_off = 1.0 - static_cast<double>(global_cap) / static_cast<double>(out.with_off_state);
        out.miss_fraction = miss > 0.0 ? miss : 0.0;
        out.miss_fraction_with_off_state = miss_off > 0.0 ? miss_off : 0.0;
    } else {
        out.without_off_state = 0;
        out.with_off_state = 0;
        out.miss_fraction = 0.0;
        out.miss_fraction_with_off_state = 0.0;
    }
    return true;
}

inline bool zero_sync_guard_report(bool row_lora_id_in_graph_key,
                                   bool ctrl_region_table,
                                   bool device_phase_pack,
                                   double t_sync_ms,
                                   int n_active_lora_slots,
                                   int global_cap,
                                   double t_capture_ms,
                                   double t_step_ms,
                                   ZeroSyncGuardReport& out) noexcept {
    if (!w139b_finite(t_sync_ms) || t_sync_ms < 0.0) return false;
    if (!w139b_finite(t_capture_ms) || t_capture_ms < 0.0) return false;
    if (!w139b_finite(t_step_ms) || t_step_ms <= 0.0) return false;
    if (n_active_lora_slots < 0 || n_active_lora_slots > 4) return false;
    if (global_cap < 1) return false;

    ZeroSyncGraphKeys keys;
    if (!zero_sync_graph_keys(row_lora_id_in_graph_key, global_cap, keys)) return false;

    const double breakeven_exact = zero_sync_breakeven_ms(n_active_lora_slots, true);
    const double breakeven = zero_sync_breakeven_ms(n_active_lora_slots, false);
    const double lift = zero_sync_lift_pct(n_active_lora_slots, t_sync_ms);

    out = ZeroSyncGuardReport{};
    out.row_lora_id_in_graph_key = row_lora_id_in_graph_key;
    out.ctrl_region_table = ctrl_region_table;
    out.device_phase_pack = device_phase_pack;
    out.t_sync_ms = t_sync_ms;
    out.n_active_lora_slots = n_active_lora_slots;
    out.t_sync_breakeven_ms = breakeven;
    out.t_sync_breakeven_ms_exact = breakeven_exact;
    out.lift_pct = lift;
    out.graph_keys = keys;
    out.t_capture_ms = t_capture_ms;
    out.t_step_ms = t_step_ms;

    const bool structural = (!row_lora_id_in_graph_key) && ctrl_region_table && device_phase_pack;
    const bool t_ok = (t_sync_ms + 1e-12) >= breakeven_exact;
    out.reason_codes.clear();
    if (row_lora_id_in_graph_key) out.reason_codes.push_back("row_lora_id_in_graph_key");
    if (!ctrl_region_table) out.reason_codes.push_back("ctrl_region_table_required");
    if (!device_phase_pack) out.reason_codes.push_back("device_phase_pack_required");
    if (!t_ok) out.reason_codes.push_back("t_sync_below_breakeven");

    out.decision = (structural && t_ok) ? "COND_GO" : "KILL";
    out.ok = out.decision != "KILL";
    out.capture_tax_ms = keys.miss_fraction * t_capture_ms;
    out.capture_tax_fraction = out.capture_tax_ms / t_step_ms;
    if (std::isinf(lift)) {
        out.net_lift_pct = std::numeric_limits<double>::infinity();
    } else {
        out.net_lift_pct = 100.0 * ((1.0 + lift / 100.0) / (1.0 + out.capture_tax_fraction) - 1.0);
    }
    out.error = out.ok ? W139BError::Ok : W139BError::ZeroSyncCtrlRegionGuardKilled;
    return true;
}

inline ZeroSyncGuardReport evaluate_zero_sync_guard(bool row_lora_id_in_graph_key = false,
                                                    bool ctrl_region_table = true,
                                                    bool device_phase_pack = true,
                                                    double t_sync_ms = 1.0,
                                                    int n_active_lora_slots = 4,
                                                    int global_cap = kGlobalCap,
                                                    double t_capture_ms = 5.0,
                                                    double t_step_ms = 66.886,
                                                    bool raise_on_kill = false) {
    ZeroSyncGuardReport report;
    if (!zero_sync_guard_report(row_lora_id_in_graph_key, ctrl_region_table, device_phase_pack,
                                t_sync_ms, n_active_lora_slots, global_cap,
                                t_capture_ms, t_step_ms, report)) {
        report.error = W139BError::InvalidArg;
        report.decision = "KILL";
        report.ok = false;
        report.reason_codes.clear();
        report.reason_codes.push_back("invalid_input");
        return report;
    }
    const bool structural = (!report.row_lora_id_in_graph_key) &&
                            report.ctrl_region_table && report.device_phase_pack;
    if (!structural) {
        report.error = W139BError::ZeroSyncCtrlRegionGuardKilled;
        report.decision = "KILL";
        report.ok = false;
        return report;
    }
    if (raise_on_kill && !report.ok) {
        report.error = W139BError::ZeroSyncCtrlRegionGuardKilled;
        return report;
    }
    // For a non-structural but below-breakeven case with raise_on_kill=false, Python returns report.
    // Keep report as-is (KILL, ok=false, error already set by report builder).
    return report;
}

// ---- W137 ragged/tree M_cap=12 guard ----------------------------------------------------------
struct RaggedShapeCounts {
    int engine_legal = 0;
    int engine_full_cap = 0;
    int repo_legal = 0;
    int global_cap = kGlobalCap;
};

struct RaggedGuardReport {
    W139BError error = W139BError::Ok;
    std::string decision; // COND_GO / KILL
    bool ok = false;
    std::array<int, 4> k_values = {0, 0, 0, 0};
    int m_cap = kMCap;
    int k_max = kKMaxDraft;
    bool tree = true;
    double p_top1 = 0.0;
    double p_top2 = 0.0;
    bool tree_wins = false;
    std::vector<std::string> reason_codes;
};

inline W139BError validate_ragged_shape(const std::array<int, 4>& k_values,
                                        int m_cap,
                                        int k_max,
                                        int& out_sum) noexcept {
    out_sum = 0;
    if (m_cap < 1 || k_max < 0) return W139BError::InvalidArg;
    for (int i = 0; i < 4; ++i) {
        const int k = k_values[static_cast<std::size_t>(i)];
        if (k < 0) return W139BError::InvalidArg;
        if (k > k_max) return W139BError::RaggedDraftGuardKilled;
        out_sum += k;
    }
    if (out_sum > m_cap) return W139BError::RaggedDraftGuardKilled;
    return W139BError::Ok;
}

inline RaggedShapeCounts ragged_shape_counts(int m_cap = kMCap,
                                             int k_max = kKMaxDraft,
                                             int repo_k_max = 32) noexcept {
    RaggedShapeCounts out;
    out.global_cap = kGlobalCap;
    if (m_cap < 1 || k_max < 0 || repo_k_max < k_max) return out;
    for (int a = 0; a <= k_max; ++a) {
        for (int b = 0; b <= k_max; ++b) {
            for (int c = 0; c <= k_max; ++c) {
                for (int d = 0; d <= k_max; ++d) {
                    const int total = a + b + c + d;
                    if (total <= m_cap) {
                        ++out.engine_legal;
                        if (total == m_cap) ++out.engine_full_cap;
                    }
                }
            }
        }
    }
    for (int a = 0; a <= repo_k_max; ++a) {
        for (int b = 0; b <= repo_k_max; ++b) {
            for (int c = 0; c <= repo_k_max; ++c) {
                for (int d = 0; d <= repo_k_max; ++d) {
                    if (a + b + c + d <= m_cap) ++out.repo_legal;
                }
            }
        }
    }
    return out;
}

inline RaggedGuardReport evaluate_ragged_tree_guard(const std::array<int, 4>& k_values,
                                                    double p_top1,
                                                    double p_top2 = 0.18,
                                                    bool tree = true,
                                                    int m_cap = kMCap,
                                                    int k_max = kKMaxDraft) {
    RaggedGuardReport out;
    out.k_values = k_values;
    out.m_cap = m_cap;
    out.k_max = k_max;
    out.tree = tree;
    out.p_top1 = p_top1;
    out.p_top2 = p_top2;

    int sum = 0;
    const W139BError shape_err = validate_ragged_shape(k_values, m_cap, k_max, sum);
    (void)sum;
    if (shape_err != W139BError::Ok) {
        out.error = shape_err;
        out.decision = "KILL";
        out.ok = false;
        out.reason_codes.push_back(shape_err == W139BError::RaggedDraftGuardKilled
                                       ? "ragged_shape_guard_killed"
                                       : "invalid_input");
        return out;
    }
    if (!w139b_finite(p_top1) || p_top1 < 0.0 || p_top1 > 1.0 ||
        !w139b_finite(p_top2) || p_top2 < 0.0 || p_top2 > 1.0) {
        out.error = W139BError::InvalidArg;
        out.decision = "KILL";
        out.ok = false;
        out.reason_codes.push_back("invalid_input");
        return out;
    }
    if (p_top2 > p_top1) {
        out.error = W139BError::InvalidArg;
        out.decision = "KILL";
        out.ok = false;
        out.reason_codes.push_back("invalid_input");
        return out;
    }

    out.tree_wins = ((1.0 - p_top1) * p_top2) > (p_top1 * p_top1);
    if (tree && p_top1 >= 0.50) {
        out.decision = "KILL";
        out.ok = false;
        out.error = W139BError::RaggedTreeGuardKilled;
        out.reason_codes.push_back("width2_tree_p_top1_at_least_0_50");
        return out;
    }

    out.decision = "COND_GO";
    out.ok = true;
    out.error = W139BError::Ok;
    if (tree && !out.tree_wins) {
        out.reason_codes.push_back("tree_benefit_unproven");
    }
    return out;
}

inline RaggedGuardReport evaluate_ragged_guard(const std::array<int, 4>& k_values,
                                               double p_top1 = 0.55,
                                               double p_top2 = 0.18,
                                               bool tree = true,
                                               int m_cap = kMCap,
                                               int k_max = kKMaxDraft) {
    return evaluate_ragged_tree_guard(k_values, p_top1, p_top2, tree, m_cap, k_max);
}

// ---- W137 SVD residual compensation guard -----------------------------------------------------
struct SvdResidualGuardReport {
    W139BError error = W139BError::Ok;
    std::string decision; // COND_GO / KILL
    bool ok = false;
    double phi_r = 0.0;
    int rank_r = 8;
    bool fused_into_moe_kernel = false;
    double launch_overhead_us = 0.0;
    double launch_overhead_ms = 0.0;
    std::int64_t upgrade_delta_bytes = kExl3UpgradeDeltaBytes;
    std::int64_t upgrade_delta_kib = kExl3UpgradeDeltaKib;
    double svd_delta = 0.0;
    double upgrade_delta = 0.0;
    double ratio = 0.0;
    double per_byte_upgrade_win = 0.0;
    std::vector<std::string> reason_codes;
};

inline bool svd_residual_guard_report(double phi_r,
                                      int rank_r,
                                      double launch_overhead_us,
                                      bool fused_into_moe_kernel,
                                      SvdResidualGuardReport& out) noexcept {
    if (!w139b_finite(phi_r) || phi_r < 0.0 || phi_r > 1.0) return false;
    if (rank_r < 1 || rank_r > 768) return false;
    if (!w139b_finite(launch_overhead_us) || launch_overhead_us < 0.0) return false;

    out = SvdResidualGuardReport{};
    out.phi_r = phi_r;
    out.rank_r = rank_r;
    out.fused_into_moe_kernel = fused_into_moe_kernel;
    out.launch_overhead_us = launch_overhead_us;
    out.launch_overhead_ms = launch_overhead_us / 1000.0;
    out.upgrade_delta_bytes = kExl3UpgradeDeltaBytes;
    out.upgrade_delta_kib = kExl3UpgradeDeltaKib;

    const double q15 = 0.125;   // 2^-3
    const double q20 = 0.0625;  // 2^-4
    out.upgrade_delta = q15 - q20;
    out.svd_delta = phi_r * q15;
    out.ratio = (out.upgrade_delta == 0.0) ? std::numeric_limits<double>::infinity()
                                            : (out.svd_delta / out.upgrade_delta);
    const double adapter_bytes = static_cast<double>(rank_r) * (768.0 + 4096.0) * 2.0;
    if (out.svd_delta > 0.0) {
        out.per_byte_upgrade_win =
            (out.upgrade_delta / static_cast<double>(kExl3UpgradeDeltaBytes)) /
            (out.svd_delta / adapter_bytes);
    } else {
        out.per_byte_upgrade_win = std::numeric_limits<double>::infinity();
    }

    if (phi_r <= kSvdPhiCrit) {
        out.reason_codes.push_back("phi_r_at_or_below_0_50");
    }
    if (!fused_into_moe_kernel && launch_overhead_us > 0.0) {
        out.reason_codes.push_back("unfused_kernel_launch_overhead");
    }
    out.decision = out.reason_codes.empty() ? "COND_GO" : "KILL";
    out.ok = out.reason_codes.empty();
    out.error = out.ok ? W139BError::Ok : W139BError::SvdResidualCompensationKilled;
    return true;
}

inline SvdResidualGuardReport evaluate_svd_residual_guard(double phi_r,
                                                          int rank_r = 8,
                                                          double launch_overhead_us = 0.0,
                                                          bool fused_into_moe_kernel = false,
                                                          bool raise_on_kill = true) {
    SvdResidualGuardReport report;
    if (!svd_residual_guard_report(phi_r, rank_r, launch_overhead_us, fused_into_moe_kernel, report)) {
        report.error = W139BError::InvalidArg;
        report.decision = "KILL";
        report.ok = false;
        report.reason_codes.clear();
        report.reason_codes.push_back("invalid_input");
        return report;
    }
    if (!report.ok && raise_on_kill) {
        // Python raises; C++ signals via error (fail-closed).
        report.error = W139BError::SvdResidualCompensationKilled;
    }
    return report;
}

} // namespace hf::nemochonk::w139b
