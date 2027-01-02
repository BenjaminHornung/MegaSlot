// Wave-138-B / CONTRACT_14: GDP-H3 Fork Placement + B=4 IsoTopK Guard + Per-Row 2-LoRA Router.
// Default OFF (NEFON_GDPH3_FORK_PLANNER, NEFON_B4_PER_ROW_2LORA_DOMAIN_ROUTE). Pure C++20,
// zero external deps, 0 B runtime VRAM delta, 0 cohort parking.
//
// [C] Constants and formulas mirror
//     nemochonk_torch/core_v8_gdph3_fork_and_perrow_2lora_router.py (CONTRACT_14).
// [SIM] Placement/latency are deterministic planners (not a full 32-layer model run).
// [NOT RUN] Real Core v8 weights, real GPU residency, megaslot-serve B=4, HTTP/Modal.
#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf::nemochonk::w138b {

// ---- constants (CONTRACT_14 / Python reference) -----------------------------------------------
inline constexpr std::uint64_t kMib = 1ULL << 20;
inline constexpr std::uint64_t kGdpH3SnapshotBytes = 31'653'888ULL;   // 30.1875 MiB
inline constexpr double kGdpH3SnapshotMib =
    static_cast<double>(kGdpH3SnapshotBytes) / static_cast<double>(kMib);
inline constexpr std::uint64_t kGdpH3FourForkBytes = 4ULL * kGdpH3SnapshotBytes; // 126'615'552 B
inline constexpr double kGdpH3FourForkMib =
    static_cast<double>(kGdpH3FourForkBytes) / static_cast<double>(kMib);
inline constexpr std::uint64_t kCowNopeDsaKvCopyBytes = 0ULL;
inline constexpr double kDefaultPrefillTokPerSec = 2683.0;
inline constexpr double kPrefillTokS = kDefaultPrefillTokPerSec;
inline constexpr std::uint64_t kXtxMinFreeFloorBytes = 450ULL * 1024ULL * 1024ULL; // 450 MiB
inline constexpr double kXtxFloorMib = 450.0;
inline constexpr std::uint64_t kPro7ReserveBytes = 128ULL * 1024ULL * 1024ULL;      // 128 MiB
inline constexpr double kPro7HeadroomMib = 128.0;
inline constexpr int kLForkMin = 1024;
inline constexpr int kLForkMax = 524'288;
inline constexpr double kCosCritR8 = 0.944186047;
inline constexpr double kCosCritEqualParamR16 = 0.20;
inline constexpr double kMaxDeEnDriftPp = 1.0;

inline constexpr std::string_view kSlot3a = "slot3a";
inline constexpr std::string_view kSlot3b = "slot3b";
inline constexpr std::string_view kSlotBase = "";

// ---- errors (fail-closed) ---------------------------------------------------------------------
enum class W138BError : std::uint8_t {
    Ok = 0,
    IndependentKVBankForbidden, // N60-Pi103 attention L2 error 0.137-0.253
    XtxFloorBreached,           // no placement preserves the XTX Zero-TTM-Cliff floor
    InvalidArg,                 // type/domain/cross-field/range violation
};

inline constexpr const char* w138b_error_name(W138BError e) noexcept {
    switch (e) {
        case W138BError::Ok: return "ok";
        case W138BError::IndependentKVBankForbidden: return "IndependentKVBankForbidden";
        case W138BError::XtxFloorBreached: return "XtxFloorBreached";
        case W138BError::InvalidArg: return "InvalidArg";
    }
    return "InvalidArg";
}

inline constexpr bool w138b_ok(W138BError e) noexcept { return e == W138BError::Ok; }

// ---- small helpers ----------------------------------------------------------------------------
inline bool w138b_finite(double v) noexcept { return std::isfinite(v) != 0; }

inline bool w138b_finite_nonneg(double v) noexcept { return w138b_finite(v) && v >= 0.0; }

inline std::string w138b_ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

inline std::string w138b_trim_ascii(std::string_view s) {
    std::size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r' || s[b] == '\f' || s[b] == '\v')) ++b;
    std::size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r' || s[e - 1] == '\f' || s[e - 1] == '\v')) --e;
    return std::string(s.substr(b, e - b));
}


// ---- fork planner -----------------------------------------------------------------------------
enum class ForkMode : std::uint8_t {
    CowNopeDsa = 0,        // safe: CoW NoPE-DSA (default)
    IndependentKvBank = 1, // FORBIDDEN: N60-Pi103 attention L2 error 0.137-0.253
};

inline constexpr const char* fork_mode_name(ForkMode m) noexcept {
    switch (m) {
        case ForkMode::CowNopeDsa: return "cow_nope_dsa";
        case ForkMode::IndependentKvBank: return "independent_kv_bank";
    }
    return "cow_nope_dsa";
}

inline bool parse_fork_mode(std::string_view s, ForkMode& out) noexcept {
    const std::string v = w138b_ascii_lower(w138b_trim_ascii(s));
    if (v == "cow_nope_dsa" || v == "cow" || v == "cow_nope_dsa_kv" || v == "cow_nope_dsa_snapshot") {
        out = ForkMode::CowNopeDsa;
        return true;
    }
    if (v == "independent_kv_bank" || v == "independent_kv" || v == "independent") {
        out = ForkMode::IndependentKvBank;
        return true;
    }
    return false;
}

enum class ForkPlacement : std::uint8_t {
    Xtx = 0,
    Pro7Hbm2 = 1,
    Ddr5Pinned = 2,
};

inline constexpr const char* fork_placement_name(ForkPlacement p) noexcept {
    switch (p) {
        case ForkPlacement::Xtx: return "xtx";
        case ForkPlacement::Pro7Hbm2: return "pro7_hbm2";
        case ForkPlacement::Ddr5Pinned: return "ddr5_pinned";
    }
    return "xtx";
}

inline bool parse_fork_placement(std::string_view s, ForkPlacement& out) noexcept {
    const std::string v = w138b_ascii_lower(w138b_trim_ascii(s));
    if (v == "xtx") { out = ForkPlacement::Xtx; return true; }
    if (v == "pro7_hbm2" || v == "pro7" || v == "pro7-hbm2") { out = ForkPlacement::Pro7Hbm2; return true; }
    if (v == "ddr5_pinned" || v == "ddr5" || v == "ddr5-pinned") { out = ForkPlacement::Ddr5Pinned; return true; }
    return false;
}

struct GdpH3ForkPlan {
    std::int64_t n_forks = 0;
    ForkPlacement placement = ForkPlacement::Xtx;
    std::uint64_t total_fork_bytes = 0;
    double total_fork_mib = 0.0;
    double xtx_free_before_mib = 0.0;
    double pro7_free_before_mib = 0.0;
    double xtx_free_after_mib = 0.0;
    double pro7_free_after_mib = 0.0;
    bool ddr5_pinned = false;
    std::uint64_t cow_nope_dsa_kv_copy_bytes = kCowNopeDsaKvCopyBytes;
    double fidelity_error = 0.0;
    ForkMode mode = ForkMode::CowNopeDsa;
    double prefill_tok_s = kDefaultPrefillTokPerSec;
};

struct GdpH3ForkPlanResult {
    W138BError error = W138BError::Ok;
    GdpH3ForkPlan plan{};
};

inline GdpH3ForkPlanResult gdp_h3_fork_plan_error(W138BError e) noexcept {
    GdpH3ForkPlanResult r;
    r.error = e;
    return r;
}

inline GdpH3ForkPlanResult plan_gdph3_fork_placement(
    std::int64_t n_forks,
    double xtx_free_mib,
    double pro7_free_mib,
    double xtx_floor_mib = kXtxFloorMib,
    bool allow_ddr5_staging = false,
    ForkMode mode = ForkMode::CowNopeDsa,
    double prefill_tok_s = kDefaultPrefillTokPerSec) noexcept {
    // Fail-closed validation (mirrors Python _require_int/_require_real).
    if (n_forks < 1) return gdp_h3_fork_plan_error(W138BError::InvalidArg);
    if (!w138b_finite_nonneg(xtx_free_mib)) return gdp_h3_fork_plan_error(W138BError::InvalidArg);
    if (!w138b_finite_nonneg(pro7_free_mib)) return gdp_h3_fork_plan_error(W138BError::InvalidArg);
    if (!w138b_finite_nonneg(xtx_floor_mib)) return gdp_h3_fork_plan_error(W138BError::InvalidArg);
    if (!w138b_finite(prefill_tok_s) || prefill_tok_s <= 0.0) {
        return gdp_h3_fork_plan_error(W138BError::InvalidArg);
    }
    // Hard-kill independent KV bank (N60-Pi103 attention L2 error 0.137-0.253).
    if (mode == ForkMode::IndependentKvBank) {
        return gdp_h3_fork_plan_error(W138BError::IndependentKVBankForbidden);
    }
    if (mode != ForkMode::CowNopeDsa) {
        return gdp_h3_fork_plan_error(W138BError::InvalidArg);
    }

    const std::uint64_t total_fork_bytes =
        static_cast<std::uint64_t>(n_forks) * kGdpH3SnapshotBytes;
    const double total_fork_mib =
        static_cast<double>(total_fork_bytes) / static_cast<double>(kMib);

    GdpH3ForkPlan plan;
    plan.n_forks = n_forks;
    plan.total_fork_bytes = total_fork_bytes;
    plan.total_fork_mib = total_fork_mib;
    plan.xtx_free_before_mib = xtx_free_mib;
    plan.pro7_free_before_mib = pro7_free_mib;
    plan.xtx_free_after_mib = xtx_free_mib;
    plan.pro7_free_after_mib = pro7_free_mib;
    plan.ddr5_pinned = false;
    plan.cow_nope_dsa_kv_copy_bytes = kCowNopeDsaKvCopyBytes;
    plan.fidelity_error = 0.0;
    plan.mode = mode;
    plan.prefill_tok_s = prefill_tok_s;

    const double xtx_remaining = xtx_free_mib - total_fork_mib;
    // XTX only if xtx_free - total_fork >= 450 MiB (floor preserved after placement).
    if (xtx_remaining >= xtx_floor_mib) {
        plan.placement = ForkPlacement::Xtx;
        plan.xtx_free_after_mib = xtx_remaining;
    } else if (pro7_free_mib >= total_fork_mib + kPro7HeadroomMib) {
        plan.placement = ForkPlacement::Pro7Hbm2;
        plan.pro7_free_after_mib = pro7_free_mib - total_fork_mib;
    } else if (allow_ddr5_staging) {
        plan.placement = ForkPlacement::Ddr5Pinned;
        plan.ddr5_pinned = true;
    } else {
        return gdp_h3_fork_plan_error(W138BError::XtxFloorBreached);
    }

    GdpH3ForkPlanResult r;
    r.error = W138BError::Ok;
    r.plan = plan;
    return r;
}

// String-mode overload for parity with Python's mode strings.
inline GdpH3ForkPlanResult plan_gdph3_fork_placement(
    std::int64_t n_forks,
    double xtx_free_mib,
    double pro7_free_mib,
    double xtx_floor_mib,
    bool allow_ddr5_staging,
    std::string_view mode_str,
    double prefill_tok_s = kDefaultPrefillTokPerSec) noexcept {
    ForkMode mode = ForkMode::CowNopeDsa;
    if (!parse_fork_mode(mode_str, mode)) {
        // Python raises InvalidInputError for unknown modes; independent modes are
        // recognized then hard-killed by parse_fork_mode+planner.
        return gdp_h3_fork_plan_error(W138BError::InvalidArg);
    }
    return plan_gdph3_fork_placement(n_forks, xtx_free_mib, pro7_free_mib,
                                     xtx_floor_mib, allow_ddr5_staging, mode, prefill_tok_s);
}

// ---- re-prefill latency estimator -------------------------------------------------------------
struct GdpH3Latency {
    std::int64_t l_fork = 0;
    double re_prefill_s = 0.0;
    double full_restart_s = 0.0;
    double saved_s = 0.0;
    double speedup = 2.0;
    double prefill_tok_s = kDefaultPrefillTokPerSec;
};

struct GdpH3LatencyResult {
    W138BError error = W138BError::Ok;
    GdpH3Latency latency{};
};

inline GdpH3LatencyResult gdp_h3_latency_error(W138BError e) noexcept {
    GdpH3LatencyResult r;
    r.error = e;
    return r;
}

// Exact re-prefill time saved estimator.
//   re_prefill_s = l_fork / prefill_tok_s
//   full_restart_s = 2 * re_prefill_s
//   saved_s = re_prefill_s  (full restart is 2x; saved == re-prefill time)
// Validated: l_fork in [kLForkMin, kLForkMax], prefill_tok_s finite > 0.
inline GdpH3LatencyResult estimate_gdph3_reprefill_latency(
    std::int64_t l_fork,
    double prefill_tok_s = kDefaultPrefillTokPerSec) noexcept {
    if (l_fork < kLForkMin || l_fork > kLForkMax) {
        return gdp_h3_latency_error(W138BError::InvalidArg);
    }
    if (!w138b_finite(prefill_tok_s) || prefill_tok_s <= 0.0) {
        return gdp_h3_latency_error(W138BError::InvalidArg);
    }
    const double re_prefill_s = static_cast<double>(l_fork) / prefill_tok_s;
    const double full_restart_s = 2.0 * re_prefill_s;
    const double saved_s = full_restart_s - re_prefill_s;
    if (!w138b_finite(re_prefill_s) || !w138b_finite(full_restart_s) || !w138b_finite(saved_s)) {
        return gdp_h3_latency_error(W138BError::InvalidArg);
    }
    GdpH3LatencyResult r;
    r.error = W138BError::Ok;
    r.latency.l_fork = l_fork;
    r.latency.re_prefill_s = re_prefill_s;
    r.latency.full_restart_s = full_restart_s;
    r.latency.saved_s = saved_s;
    r.latency.speedup = 2.0;
    r.latency.prefill_tok_s = prefill_tok_s;
    return r;
}

inline GdpH3LatencyResult estimate_reprefill_saved_s(
    std::int64_t l_fork,
    double prefill_tok_s = kDefaultPrefillTokPerSec) noexcept {
    return estimate_gdph3_reprefill_latency(l_fork, prefill_tok_s);
}

// ---- B=4 IsoTopK guard ------------------------------------------------------------------------
enum class IsoTopKDecisionKind : std::uint8_t {
    Go = 0,      // B>1 uniform top-k
    CondGo = 1,  // B==1 and mean(k_values) <= iso_bandwidth_k
    Kill = 2,    // hard-killed (heterogeneous B>1 or B==1 mean>k or invalid)
};

inline constexpr const char* isotopk_decision_name(IsoTopKDecisionKind k) noexcept {
    switch (k) {
        case IsoTopKDecisionKind::Go: return "GO";
        case IsoTopKDecisionKind::CondGo: return "COND_GO";
        case IsoTopKDecisionKind::Kill: return "KILL";
    }
    return "KILL";
}

struct B4IsoTopKDecision {
    std::int64_t batch_size = 0;
    std::vector<std::int64_t> k_values{};
    double mean_k = 0.0;
    std::int64_t max_k = 0;
    bool uniform = false;
    bool iso_bandwidth_ok = false;
    IsoTopKDecisionKind decision = IsoTopKDecisionKind::Kill;
    std::string reason{};
};

struct B4IsoTopKResult {
    W138BError error = W138BError::Ok;
    B4IsoTopKDecision decision{};
};

inline B4IsoTopKResult isotopk_error(W138BError e, std::string reason = {}) {
    B4IsoTopKResult r;
    r.error = e;
    r.decision.decision = IsoTopKDecisionKind::Kill;
    r.decision.reason = std::move(reason);
    return r;
}

// Hard-kill heterogeneous per-slot top-k when B > 1 (e.g. B == 4).
// Allow uniform k across active slots.
// For B == 1, CondGo iff mean(k_values) <= iso_bandwidth_k (default 8.0).
// Fail-closed on NaN/0/neg/empty/invalid batch size.
inline B4IsoTopKResult evaluate_b4_isotopk_guard(
    std::int64_t batch_size,
    const std::vector<std::int64_t>& k_values,
    double iso_bandwidth_k = 8.0) noexcept {
    B4IsoTopKResult out;
    if (batch_size < 1) {
        return isotopk_error(W138BError::InvalidArg, "batch_size must be >= 1");
    }
    if (!w138b_finite(iso_bandwidth_k) || iso_bandwidth_k <= 0.0) {
        return isotopk_error(W138BError::InvalidArg, "iso_bandwidth_k must be finite > 0");
    }
    if (k_values.empty()) {
        return isotopk_error(W138BError::InvalidArg, "k_values must be non-empty");
    }
    std::int64_t max_k = 0;
    double sum = 0.0;
    bool uniform = true;
    for (std::size_t i = 0; i < k_values.size(); ++i) {
        const std::int64_t kv = k_values[i];
        if (kv < 1) {
            return isotopk_error(W138BError::InvalidArg, "k_values must be >= 1");
        }
        if (i == 0) max_k = kv;
        if (kv > max_k) max_k = kv;
        if (kv != k_values[0]) uniform = false;
        sum += static_cast<double>(kv);
    }
    const double mean_k = sum / static_cast<double>(k_values.size());
    if (!w138b_finite(mean_k)) {
        return isotopk_error(W138BError::InvalidArg, "k_values mean must be finite");
    }

    out.decision.batch_size = batch_size;
    out.decision.k_values = k_values;
    out.decision.mean_k = mean_k;
    out.decision.max_k = max_k;
    out.decision.uniform = uniform;
    out.decision.iso_bandwidth_ok = (mean_k <= iso_bandwidth_k);

    if (batch_size == 1) {
        if (!out.decision.iso_bandwidth_ok) {
            out.error = W138BError::InvalidArg;
            out.decision.decision = IsoTopKDecisionKind::Kill;
            out.decision.reason = "B=1 iso-bandwidth requires mean(k_values) <= 8.0";
            return out;
        }
        out.error = W138BError::Ok;
        out.decision.decision = IsoTopKDecisionKind::CondGo;
        out.decision.reason = "B=1 iso-bandwidth";
        return out;
    }

    // B > 1: heterogeneous per-slot top-k is a hard kill.
    if (!uniform) {
        out.error = W138BError::InvalidArg;
        out.decision.decision = IsoTopKDecisionKind::Kill;
        out.decision.reason = "heterogeneous B=4 top-k straggler tax; use uniform k";
        return out;
    }

    out.error = W138BError::Ok;
    out.decision.decision = IsoTopKDecisionKind::Go;
    out.decision.reason = "uniform top-k";
    return out;
}

// ---- Per-row 2-LoRA domain router (0 B runtime delta, 0 cohort parking) -----------------------
enum class AdapterMode : std::uint8_t {
    Disjoint = 0,  // per-row 2-LoRA (default)
    Unified = 1,   // unified LoRA (gated by cosine crossover)
    Base = 2,      // no adapter
};

inline constexpr const char* adapter_mode_name(AdapterMode m) noexcept {
    switch (m) {
        case AdapterMode::Disjoint: return "disjoint";
        case AdapterMode::Unified: return "unified";
        case AdapterMode::Base: return "base";
    }
    return "disjoint";
}

inline bool parse_adapter_mode(std::string_view s, AdapterMode& out) noexcept {
    const std::string v = w138b_ascii_lower(w138b_trim_ascii(s));
    if (v == "disjoint" || v == "two_lora" || v == "two-lora" || v == "2lora" || v == "2_lora") {
        out = AdapterMode::Disjoint;
        return true;
    }
    if (v == "unified" || v == "unified_lora") {
        out = AdapterMode::Unified;
        return true;
    }
    if (v == "base" || v == "none") {
        out = AdapterMode::Base;
        return true;
    }
    return false;
}

enum class LoraParameterMode : std::uint8_t {
    R8 = 0,
    EqualParamR16 = 1,
};

inline constexpr const char* lora_parameter_mode_name(LoraParameterMode m) noexcept {
    switch (m) {
        case LoraParameterMode::R8: return "r8";
        case LoraParameterMode::EqualParamR16: return "equal_param_r16";
    }
    return "r8";
}

inline bool parse_lora_parameter_mode(std::string_view s, LoraParameterMode& out) noexcept {
    const std::string v = w138b_ascii_lower(w138b_trim_ascii(s));
    if (v == "r8") { out = LoraParameterMode::R8; return true; }
    if (v == "equal_param_r16" || v == "equal_param" || v == "r16_equal_param" || v == "r16") {
        out = LoraParameterMode::EqualParamR16;
        return true;
    }
    return false;
}

enum class RouteError : std::uint8_t {
    Ok = 0,
    InvalidArg,
    UnifiedLoRaNegativeTransfer, // below cosine crossover or cos_sim < 0
    TeacherDriftViolation,       // DE/EN drift > 1.0 pp
};

inline constexpr const char* route_error_name(RouteError e) noexcept {
    switch (e) {
        case RouteError::Ok: return "ok";
        case RouteError::InvalidArg: return "InvalidArg";
        case RouteError::UnifiedLoRaNegativeTransfer: return "UnifiedLoRANegativeTransferError";
        case RouteError::TeacherDriftViolation: return "TeacherDriftViolationError";
    }
    return "InvalidArg";
}

struct RouteRequest {
    std::string request_id{};
    std::string task_domain{};
    AdapterMode adapter_mode = AdapterMode::Disjoint;
    double cos_sim = 1.0;
    bool has_cos_sim = false; // explicit presence (unified requires it)
    double de_en_drift_pp = 0.0;
    LoraParameterMode parameter_mode = LoraParameterMode::R8;
    bool has_cos_crit_override = false;
    double cos_crit_override = kCosCritR8;
};

struct RouteDecision {
    std::string request_id{};
    std::string task_domain{};
    std::string slot{}; // "slot3a" / "slot3b" / "" (base)
    AdapterMode adapter_mode = AdapterMode::Disjoint;
    double cos_sim = 1.0;
    double de_en_drift_pp = 0.0;
    std::int64_t cohort_parking = 0;              // always 0
    std::int64_t runtime_adapter_delta_bytes = 0; // always 0 B
    LoraParameterMode parameter_mode = LoraParameterMode::R8;
};

struct RouteResult {
    RouteError error = RouteError::Ok;
    RouteDecision decision{};
    std::string error_detail{};
};

inline RouteResult route_error(RouteError e, std::string detail = {}) {
    RouteResult r;
    r.error = e;
    r.error_detail = std::move(detail);
    return r;
}

inline bool domain_to_slot(std::string_view domain, std::string& out_slot) {
    const std::string d = w138b_ascii_lower(w138b_trim_ascii(domain));
    if (d == "cpp20" || d == "hip" || d == "python") { out_slot = std::string(kSlot3a); return true; }
    if (d == "lean4" || d == "math") { out_slot = std::string(kSlot3b); return true; }
    if (d == "general" || d == "de_en") { out_slot = std::string(kSlotBase); return true; }
    return false;
}

inline double default_cos_crit_for(LoraParameterMode pm) noexcept {
    return (pm == LoraParameterMode::EqualParamR16) ? kCosCritEqualParamR16 : kCosCritR8;
}

inline RouteResult route_per_row_2lora(const RouteRequest& req) noexcept {
    // request_id: must be non-empty (Python requires exact str non-empty).
    if (req.request_id.empty()) {
        return route_error(RouteError::InvalidArg, "request_id must be non-empty");
    }
    // domain mapping
    std::string slot;
    if (!domain_to_slot(req.task_domain, slot)) {
        // Distinguish empty/missing from unknown? Python: empty -> "task_domain must be non-empty",
        // unknown -> "unsupported task_domain"
        const std::string d = w138b_trim_ascii(req.task_domain);
        if (d.empty()) return route_error(RouteError::InvalidArg, "task_domain must be non-empty");
        return route_error(RouteError::InvalidArg, "unsupported task_domain");
    }

    // cos_sim validation
    double cos_sim = req.cos_sim;
    if (req.adapter_mode == AdapterMode::Unified) {
        if (!req.has_cos_sim) {
            return route_error(RouteError::InvalidArg, "cos_sim is required for unified LoRA");
        }
    } else {
        if (!req.has_cos_sim) {
            cos_sim = 1.0; // default for non-unified (matches Python)
        }
    }
    if (!w138b_finite(cos_sim) || cos_sim < -1.0 || cos_sim > 1.0) {
        return route_error(RouteError::InvalidArg, "cos_sim must be finite in [-1,1]");
    }

    // drift validation
    if (!w138b_finite(req.de_en_drift_pp) || req.de_en_drift_pp < 0.0) {
        return route_error(RouteError::InvalidArg, "de_en_drift_pp must be finite >= 0");
    }

    // cos_crit selection
    double cos_crit = req.has_cos_crit_override ? req.cos_crit_override
                                                : default_cos_crit_for(req.parameter_mode);
    if (!w138b_finite(cos_crit) || cos_crit < -1.0 || cos_crit > 1.0) {
        return route_error(RouteError::InvalidArg, "cos_crit must be finite in [-1,1]");
    }

    // Hard gate: DE/EN teacher-anchor drift > 1.0 pp.
    if (req.de_en_drift_pp > kMaxDeEnDriftPp) {
        return route_error(RouteError::TeacherDriftViolation, "DE/EN teacher drift exceeds 1.0 pp");
    }

    // Unified-LoRA cosine crossover / negative-transfer gate.
    if (req.adapter_mode == AdapterMode::Unified) {
        if (cos_sim < 0.0 || cos_sim < cos_crit) {
            return route_error(RouteError::UnifiedLoRaNegativeTransfer,
                               "unified LoRA negative transfer below cosine crossover");
        }
    }

    RouteResult out;
    out.error = RouteError::Ok;
    out.decision.request_id = req.request_id;
    out.decision.task_domain = w138b_ascii_lower(w138b_trim_ascii(req.task_domain));
    out.decision.slot = slot;
    out.decision.adapter_mode = req.adapter_mode;
    out.decision.cos_sim = cos_sim;
    out.decision.de_en_drift_pp = req.de_en_drift_pp;
    out.decision.cohort_parking = 0;
    out.decision.runtime_adapter_delta_bytes = 0;
    out.decision.parameter_mode = req.parameter_mode;
    return out;
}

// Convenience overload for the common case.
inline RouteResult route_per_row_2lora(
    std::string_view request_id,
    std::string_view task_domain,
    AdapterMode adapter_mode = AdapterMode::Disjoint,
    double cos_sim = 1.0,
    bool has_cos_sim = false,
    double de_en_drift_pp = 0.0,
    LoraParameterMode parameter_mode = LoraParameterMode::R8,
    bool has_cos_crit_override = false,
    double cos_crit_override = kCosCritR8) noexcept {
    RouteRequest req;
    req.request_id = std::string(request_id);
    req.task_domain = std::string(task_domain);
    req.adapter_mode = adapter_mode;
    req.cos_sim = cos_sim;
    req.has_cos_sim = has_cos_sim;
    req.de_en_drift_pp = de_en_drift_pp;
    req.parameter_mode = parameter_mode;
    req.has_cos_crit_override = has_cos_crit_override;
    req.cos_crit_override = cos_crit_override;
    return route_per_row_2lora(req);
}

// ---- Secret-canary safe checker (fail-closed, NEVER echoes matched bytes) ---------------------
// Normalization (ASCII/UTF-8 subset):
//   - decode UTF-8 (invalid UTF-8 => fail-closed)
//   - strip Unicode Cc control characters (ASCII Cc + common UTF-8 Cc codepoints)
//   - fold Unicode hyphen lookalikes to ASCII '-'
//   - then case-insensitive scan for known secret canary patterns
// Matched material is NEVER echoed.

enum class SecretScanError : std::uint8_t {
    Ok = 0,
    SecretCanaryDetected,
    InvalidArg, // invalid UTF-8 or bad input
};

inline constexpr const char* secret_scan_error_name(SecretScanError e) noexcept {
    switch (e) {
        case SecretScanError::Ok: return "ok";
        case SecretScanError::SecretCanaryDetected: return "SecretCanaryError";
        case SecretScanError::InvalidArg: return "InvalidArg";
    }
    return "InvalidArg";
}

struct SecretScanResult {
    SecretScanError error = SecretScanError::Ok;
    std::string message{}; // fixed, never includes matched material
};

inline bool w138b_is_ascii_cc(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u <= 0x1Fu) || (u == 0x7Fu);
}

inline bool w138b_decode_utf8(std::string_view s, std::vector<std::uint32_t>& out) noexcept {
    out.clear();
    out.reserve(s.size());
    std::size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        std::uint32_t cp = 0;
        std::size_t extra = 0;
        if ((c & 0x80u) == 0x00u) {
            cp = c;
            extra = 0;
        } else if ((c & 0xE0u) == 0xC0u) {
            cp = c & 0x1Fu;
            extra = 1;
            if (cp < 0x2) return false; // overlong
        } else if ((c & 0xF0u) == 0xE0u) {
            cp = c & 0x0Fu;
            extra = 2;
        } else if ((c & 0xF8u) == 0xF0u) {
            cp = c & 0x07u;
            extra = 3;
            if (cp > 0x10) return false;
        } else {
            return false;
        }
        if (i + extra >= s.size()) return false;
        for (std::size_t k = 1; k <= extra; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0u) != 0x80u) return false;
            cp = (cp << 6) | static_cast<std::uint32_t>(cc & 0x3Fu);
        }
        // Reject overlong 3/4-byte sequences and surrogates.
        if (extra == 2 && cp < 0x800u) return false;
        if (extra == 3 && cp < 0x10000u) return false;
        if (cp >= 0xD800u && cp <= 0xDFFFu) return false;
        if (cp > 0x10FFFFu) return false;
        out.push_back(cp);
        i += 1 + extra;
    }
    return true;
}

inline bool w138b_is_unicode_cc(std::uint32_t cp) noexcept {
    // Cc: ASCII C0/C1 controls + DEL, and common Unicode Cc ranges.
    if (cp <= 0x1Fu || cp == 0x7Fu) return true;
    if (cp >= 0x80u && cp <= 0x9Fu) return true;
    // Unicode category Cc also includes some others (e.g. Zl/Zp not Cc), but these
    // are the main Cc ranges; for ASCII/UTF-8 subset this is sufficient and fail-closed
    // behavior is preserved by pattern scanning after normalization.
    return false;
}

inline bool w138b_is_unicode_hyphen_lookalike(std::uint32_t cp) noexcept {
    // "‐‑‒–—―−﹘﹣－" (Python reference)
    switch (cp) {
        case 0x2010u: // HYPHEN
        case 0x2011u: // NON-BREAKING HYPHEN
        case 0x2012u: // FIGURE DASH
        case 0x2013u: // EN DASH
        case 0x2014u: // EM DASH
        case 0x2015u: // HORIZONTAL BAR
        case 0x2212u: // MINUS SIGN
        case 0xFE58u: // SMALL EM DASH
        case 0xFE63u: // SMALL HYPHEN-MINUS
        case 0xFF0Du: // FULLWIDTH HYPHEN-MINUS
            return true;
        default:
            return false;
    }
}

inline std::string w138b_normalize_for_secret_scan(std::string_view input, bool& ok) noexcept {
    ok = false;
    std::vector<std::uint32_t> cps;
    if (!w138b_decode_utf8(input, cps)) {
        return {};
    }
    std::string out;
    out.reserve(input.size());
    for (std::uint32_t cp : cps) {
        if (w138b_is_unicode_cc(cp)) {
            continue; // strip Cc controls
        }
        if (w138b_is_unicode_hyphen_lookalike(cp)) {
            out.push_back('-');
            continue;
        }
        // ASCII subset passthrough; non-ASCII non-hyphen chars are kept as UTF-8 bytes
        // (we need to re-encode). For pattern matching we only care about ASCII patterns.
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else {
            // Encode UTF-8
            if (cp <= 0x7FFu) {
                out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            } else if (cp <= 0xFFFFu) {
                out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            } else {
                out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
        }
    }
    ok = true;
    return out;
}

inline bool w138b_is_word_char(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
           (u >= '0' && u <= '9') || u == '_';
}

inline bool w138b_is_word_boundary(const std::string& s, std::size_t pos) noexcept {
    // Boundary at pos (between pos-1 and pos) like Python \b.
    const bool left = (pos > 0) && w138b_is_word_char(s[pos - 1]);
    const bool right = (pos < s.size()) && w138b_is_word_char(s[pos]);
    return left != right;
}

inline char w138b_ascii_lower_char(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    if (u >= 'A' && u <= 'Z') return static_cast<char>(u - 'A' + 'a');
    return static_cast<char>(u);
}

inline bool w138b_starts_with_ci(const std::string& s, std::size_t pos, std::string_view lit) noexcept {
    if (pos + lit.size() > s.size()) return false;
    for (std::size_t i = 0; i < lit.size(); ++i) {
        if (w138b_ascii_lower_char(s[pos + i]) != w138b_ascii_lower_char(lit[i])) return false;
    }
    return true;
}

inline bool w138b_is_token_char_sk(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
           (u >= '0' && u <= '9') || u == '_' || u == '-';
}

inline bool w138b_is_token_char_ghp(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
           (u >= '0' && u <= '9');
}

inline bool w138b_is_token_char_github_pat(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
           (u >= '0' && u <= '9') || u == '_';
}

inline bool w138b_is_token_char_bearer(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
           (u >= '0' && u <= '9') || u == '.' || u == '_' || u == '~' ||
           u == '+' || u == '/' || u == '-';
}

inline std::size_t w138b_count_token(const std::string& s, std::size_t pos, bool (*pred)(char) noexcept) noexcept {
    std::size_t n = 0;
    while (pos + n < s.size() && pred(s[pos + n])) ++n;
    return n;
}

inline bool w138b_secret_pattern_hit_normalized(const std::string& s) noexcept {
    // Scan for patterns (case-insensitive), with Python-like \b at start.
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (!w138b_is_word_boundary(s, i)) continue;

        // sk-ant-[A-Za-z0-9_-]{16,} (check before sk-)
        if (w138b_starts_with_ci(s, i, "sk-ant-")) {
            const std::size_t tail = w138b_count_token(s, i + 7, &w138b_is_token_char_sk);
            if (tail >= 16) return true;
        }
        // sk-[A-Za-z0-9_-]{16,}
        if (w138b_starts_with_ci(s, i, "sk-")) {
            const std::size_t tail = w138b_count_token(s, i + 3, &w138b_is_token_char_sk);
            if (tail >= 16) return true;
        }
        // ghp_[A-Za-z0-9]{16,}
        if (w138b_starts_with_ci(s, i, "ghp_")) {
            const std::size_t tail = w138b_count_token(s, i + 4, &w138b_is_token_char_ghp);
            if (tail >= 16) return true;
        }
        // github_pat_[A-Za-z0-9_]{16,}
        if (w138b_starts_with_ci(s, i, "github_pat_")) {
            const std::size_t tail = w138b_count_token(s, i + 11, &w138b_is_token_char_github_pat);
            if (tail >= 16) return true;
        }
        // Bearer\s+[A-Za-z0-9._~+/-]{16,}
        if (w138b_starts_with_ci(s, i, "Bearer")) {
            std::size_t j = i + 6;
            std::size_t ws = 0;
            while (j < s.size() && (s[j] == ' ' || s[j] == '\t' || s[j] == '\n' ||
                                    s[j] == '\r' || s[j] == '\f' || s[j] == '\v')) {
                ++j;
                ++ws;
            }
            if (ws >= 1) {
                const std::size_t tail = w138b_count_token(s, j, &w138b_is_token_char_bearer);
                if (tail >= 16) return true;
            }
        }
    }
    return false;
}

inline SecretScanResult scan_secret_canary(std::string_view text) noexcept {
    SecretScanResult r;
    bool ok = false;
    const std::string normalized = w138b_normalize_for_secret_scan(text, ok);
    if (!ok) {
        r.error = SecretScanError::InvalidArg;
        r.message = "invalid UTF-8 input (fail-closed)";
        return r;
    }
    if (w138b_secret_pattern_hit_normalized(normalized)) {
        r.error = SecretScanError::SecretCanaryDetected;
        r.message = "secret canary detected; matched material redacted"; // NEVER echo match
        return r;
    }
    r.error = SecretScanError::Ok;
    r.message = "ok";
    return r;
}

inline bool secret_canary_clean(std::string_view text) noexcept {
    return scan_secret_canary(text).error == SecretScanError::Ok;
}

// ---- Telemetry (read-only snapshot; zero hot-path overhead when OFF) --------------------------
// Wired for Wave-138-B. Default OFF via settings registry; no engine hot-path changes.
struct W138BGdpH3Fork2LoraTelemetry {
    std::atomic<std::uint64_t> fork_plan_calls{0};
    std::atomic<std::uint64_t> fork_plan_ok{0};
    std::atomic<std::uint64_t> fork_plan_rejected{0};
    std::atomic<std::uint64_t> isotopk_checks{0};
    std::atomic<std::uint64_t> isotopk_go{0};
    std::atomic<std::uint64_t> isotopk_cond_go{0};
    std::atomic<std::uint64_t> isotopk_killed{0};
    std::atomic<std::uint64_t> route_calls{0};
    std::atomic<std::uint64_t> route_ok{0};
    std::atomic<std::uint64_t> route_rejected{0};
    std::atomic<std::uint64_t> secret_scan_calls{0};
    std::atomic<std::uint64_t> secret_scan_rejected{0};
    // Last-plan snapshot (for diagnostics; not a hot-path product).
    std::atomic<std::int64_t> last_n_forks{0};
    std::atomic<std::int64_t> last_placement{static_cast<std::int64_t>(ForkPlacement::Xtx)};
    std::atomic<std::uint64_t> last_total_fork_bytes{0};

    void note_fork_plan(const GdpH3ForkPlanResult& r) noexcept {
        fork_plan_calls.fetch_add(1, std::memory_order_relaxed);
        if (r.error == W138BError::Ok) {
            fork_plan_ok.fetch_add(1, std::memory_order_relaxed);
            last_n_forks.store(r.plan.n_forks, std::memory_order_relaxed);
            last_placement.store(static_cast<std::int64_t>(r.plan.placement), std::memory_order_relaxed);
            last_total_fork_bytes.store(r.plan.total_fork_bytes, std::memory_order_relaxed);
        } else {
            fork_plan_rejected.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void note_isotopk(const B4IsoTopKResult& r) noexcept {
        isotopk_checks.fetch_add(1, std::memory_order_relaxed);
        if (r.error != W138BError::Ok) {
            isotopk_killed.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        switch (r.decision.decision) {
            case IsoTopKDecisionKind::Go: isotopk_go.fetch_add(1, std::memory_order_relaxed); break;
            case IsoTopKDecisionKind::CondGo: isotopk_cond_go.fetch_add(1, std::memory_order_relaxed); break;
            case IsoTopKDecisionKind::Kill: isotopk_killed.fetch_add(1, std::memory_order_relaxed); break;
        }
    }

    void note_route(const RouteResult& r) noexcept {
        route_calls.fetch_add(1, std::memory_order_relaxed);
        if (r.error == RouteError::Ok) route_ok.fetch_add(1, std::memory_order_relaxed);
        else route_rejected.fetch_add(1, std::memory_order_relaxed);
    }

    void note_secret_scan(const SecretScanResult& r) noexcept {
        secret_scan_calls.fetch_add(1, std::memory_order_relaxed);
        if (r.error != SecretScanError::Ok) secret_scan_rejected.fetch_add(1, std::memory_order_relaxed);
    }
};

inline W138BGdpH3Fork2LoraTelemetry& w138b_telemetry() noexcept {
    static W138BGdpH3Fork2LoraTelemetry t;
    return t;
}

} // namespace hf::nemochonk::w138b
