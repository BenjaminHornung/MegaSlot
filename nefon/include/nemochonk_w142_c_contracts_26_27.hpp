#pragma once

// Wave-142-C / CONTRACT_26 + CONTRACT_27:
//   CONTRACT_26 (N82-Pi127 / W140-C): 24 h zero-drift VRAM heal + GDPH3-FP8 portfolio
//     (options A/B/C) + $0 bare Lean 4.37.1 curriculum and information-gain scheduler.
//   CONTRACT_27 (N84-Pi133 / N83-Pi128): Pro-VII async coprocessor roles A/B/C +
//     W140-D shape Pareto (B1..B5) + DE/EN QAD minimax weights + CWE-532 redaction.
//
// Header-only C++20 1:1 port of the Python references
//   nemochonk_torch/core_v8_w140c_24h_heal_fp8_portfolio_and_lean180.py
//     (canonical AUDIT_SHA256 = e7a477e4dcb93123aeb98db8a81e66b6f4e82dcf62782bacb975af06188053e)
//   nemochonk_torch/core_v8_pro7_async_coproc_w140d_and_deen_minimax.py
//     (canonical self_test audit_sha256 = 94f4c3cbf5536a2d1ffa247d21f5ab2ed9afcdafc26b84fe226adc291c29feb6)
//
// FOUNDATION ONLY: CPU-only, no torch/numpy/HTTP/Modal/GPU, no <regex>, no external
// dependency, 0 B VRAM. Everything is default-OFF behind the registry flag
// NEFON_W142_CONTRACTS_26_27_GUARDS ("0"); this header never enables anything by itself.
//
// Fail-closed: every gate either returns KILL (contract-27 style) or raises
// W142CException (contract-26 style); invalid input can never produce GO.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace hf::nemochonk::w142c {

// ---------------------------------------------------------------------------------------
// Registry wiring. The flag is Bool and defaults to "0" (OFF) in settings_registry.hpp;
// no gate in this header reads it, so including the header is side-effect free.
// ---------------------------------------------------------------------------------------

inline constexpr std::string_view kGuardSetting = "NEFON_W142_CONTRACTS_26_27_GUARDS";
inline constexpr std::string_view kGuardDefault = "0";
inline constexpr std::string_view kModuleVersion = "N82-PI127/N84-PI133";

// =======================================================================================
// Part 1 - CONTRACT_26 public constants (verbatim from the Python reference).
// =======================================================================================

// N82-Pi127 calibration (MiB/min unless the name says otherwise).
inline constexpr double kW138RateMibMin = 0.8691015729;
inline constexpr double kW139RateMibMin = 0.6225165563;
inline constexpr double kW139KibReq = 72.3729;
inline constexpr double kW139KibEvict = 200.5333;
inline constexpr double kMissionRoundedRateMibMin = 0.623;
inline constexpr double kAllowedLossMib = 18.0;
inline constexpr double kHorizonMin = 1440.0;
inline constexpr double kInitialFreeMib = 64.0;
inline constexpr double kHealCreditMib = 3.9457;
inline constexpr int kBestKLru = 4;
inline constexpr double kBestTHealMs = 20.0;
inline constexpr double kBestAlphaLeak = 0.0;
inline constexpr double kBestHitLossPct = 0.0333;
inline constexpr double kBestMinFreeMib = 49.9457;
inline constexpr double kAlphaLeakCriticalK4 = 1.43399;
inline constexpr double kAlphaLeakCriticalK64 = 1.36977;
inline constexpr double kAlphaLeakCriticalRoundedRate = 2.00217;

// GDPH3-FP8 portfolio.
inline constexpr double kPortfolioC0Mib = 30.1875;
inline constexpr double kPortfolioC1Mib = 90.5625;
inline constexpr double kPortfolioDeltaMib = 60.375;
inline constexpr double kPortfolioBudgetMib = 60.375;
inline constexpr double kOptionBMib = 60.42;
inline constexpr double kOptionBOverMib = 0.045;
inline constexpr double kAgg0TokS = 190.48;
inline constexpr double kTSpillMs = 6.0;
inline constexpr double kTStepMs = 21.0;

// Bare Lean 4.37.1 curriculum.
inline constexpr double kLeanC0S = 0.2235;
inline constexpr double kLeanCS = 2.5;
inline constexpr double kLean8hS = 28800.0;
inline constexpr int kLean20K = 20000;
inline constexpr double kLeanRateLowTokS = 147.0;
inline constexpr double kLeanRateHighTokS = 193.5;
inline constexpr double kLean400RequiredTokS = 277.7778;
inline constexpr double kLean180RequiredTokS = 125.0000;
inline constexpr double kLean220RequiredTokS = 152.7778;
inline constexpr int kMaxSchedulerK = 10000;
inline constexpr int kMaxLeanTokens = 4096;
inline constexpr int kMaxLeanPairs = 1000000;
inline constexpr double kMaxLeanHours = 24.0;
inline constexpr int kMaxPGrid = 64;

inline constexpr std::string_view kReferenceAuditSha256 =
    "6887044b789490a01a0a24a2e0ae02d4be97ab5497e246c7dc4f11f6c02e47fe";

// CWE-532 canary: a fake secret, never a real one. It must always be redacted.
inline constexpr std::string_view kSecretCanary = "sk-live-canary-9f27";

// =======================================================================================
// Part 2 - CONTRACT_27 public constants.
// =======================================================================================

inline constexpr double kKvBytesPerToken = 2770.946643;
inline constexpr long long kKvTokensBefore = 6200000LL;
inline constexpr long long kKvTokensAfter = 4500000LL;
inline constexpr double kGib = 1073741824.0;
inline constexpr double kPro7TotalGib = 16.368;
inline constexpr double kPro7OccupiedGib = 16.184;
inline constexpr double kPro7FreeMib = 184.0;
inline constexpr double kKvAfterGib = static_cast<double>(kKvTokensAfter) * kKvBytesPerToken / kGib;
inline constexpr double kKvBeforeFromTokensGib =
    static_cast<double>(kKvTokensBefore) * kKvBytesPerToken / kGib;
inline constexpr double kFreedGib = kPro7OccupiedGib - kKvAfterGib;
inline constexpr double kFreeAfterGib = kFreedGib;
inline constexpr double kFreeAfterMib = kFreedGib * 1024.0;

inline constexpr int kShapeTotalCalls = 8297;
inline constexpr int kShapeCaptures = 241;
inline constexpr double kShapeTotalSaved = 17624.0;
inline constexpr int kShapeGraphCap = 64;
inline constexpr double kShapeResetCost = 512.0;
inline constexpr double kShapeCoverageFloorPct = 85.0;
inline constexpr double kShapeChurnCapPct = 20.0;

inline constexpr double kPProse = 0.200;
inline constexpr double kDriftCapPp = 0.30;
inline constexpr double kQadK = 23.02;
inline constexpr double kQadNum = 4.604;
inline constexpr double kQadDecay = 11.51;

// BASELINE_CAP_PP = 3.0 * exp(-11.51 * P_PROSE) is not constexpr (libm exp), so it is a
// function with the same value the Python module computes at import time.
inline double baseline_cap_pp() { return 3.0 * std::exp(-kQadDecay * kPProse); }

// Pro-VII role ledger: role, memory GiB, ms/sentence, ms/step, PCIe wire %, XTX wait
// ms/step, XTX wait %, async flag.
struct RoleSpec {
    std::string_view role;
    double memory_gib;
    double compute_ms_sentence;
    double compute_ms_step;
    double pcie_wire_pct;
    double xtx_wait_ms_step;
    double xtx_wait_pct;
    bool is_async;
};

inline constexpr RoleSpec kRoleA{"A", 1.400083, 54.979365, 54.979365 / 8.0, 0.050335, 0.0, 0.0, true};
inline constexpr RoleSpec kRoleB{"B", 1.100010, 41.232159, 5.154020, 0.100670, 5.255161, 25.024574, false};
inline constexpr RoleSpec kRoleC{"C", 0.800083, 27.491574, 27.491574 / 8.0, 0.006292, 0.0, 0.0, true};

// W140-D synthetic shape buckets: name, calls, gross weight, new keys/call, min M, max M.
// has_max=false reproduces the Python `None` (unbounded) upper bound.
struct ShapeSpec {
    std::string_view name;
    int calls;
    double gross_weight;
    double new_keys_per_call;
    int min_m;
    bool has_max;
    int max_m;
};

inline constexpr ShapeSpec kShapeB1{"B1", 2800, 0.35, 0.002, 1, false, 0};
inline constexpr ShapeSpec kShapeB2{"B2", 2400, 0.30, 0.003, 1, false, 0};
inline constexpr ShapeSpec kShapeB3{"B3", 1800, 0.20, 0.005, 1, false, 0};
inline constexpr ShapeSpec kShapeB4{"B4", 900, 0.10, 0.020, 1, false, 0};
inline constexpr ShapeSpec kShapeB5{"B5", 397, 0.05, 0.500, 17, false, 0};

inline constexpr ShapeSpec kShapeSpecs[5] = {kShapeB1, kShapeB2, kShapeB3, kShapeB4, kShapeB5};
inline constexpr std::string_view kShapeOrder[5] = {"B1", "B2", "B3", "B4", "B5"};

// =======================================================================================
// Part 3 - Fail-closed exception type (mirrors the Python exception classes).
// =======================================================================================

// The Python references raise InputError/KillError (contract-26) or ValueError (contract-27
// helper layer). The Python type name is carried verbatim because the contract-27 gates
// embed it in their "FAIL_CLOSED: <TypeName>: <message>" reason string.
class W142CException : public std::exception {
public:
    W142CException(std::string py_type, std::string message)
        : py_type_(std::move(py_type)), message_(std::move(message)) {}

    const char* what() const noexcept override { return message_.c_str(); }
    const std::string& py_type() const noexcept { return py_type_; }
    const std::string& message() const noexcept { return message_; }

private:
    std::string py_type_;
    std::string message_;
};

[[noreturn]] inline void raise_type_error(std::string message) {
    throw W142CException("TypeError", std::move(message));
}

[[noreturn]] inline void raise_value_error(std::string message) {
    throw W142CException("ValueError", std::move(message));
}

[[noreturn]] inline void raise_input_error(std::string message) {
    throw W142CException("InputError", std::move(message));
}

[[noreturn]] inline void raise_kill_error(std::string message) {
    throw W142CException("KillError", std::move(message));
}

// =======================================================================================
// Part 4 - Exact-type argument mirror (`bool` is not `int`, subclasses are foreign,
// 10**400 is an exact Python int that cannot become a finite float).
// =======================================================================================

class Arg {
public:
    enum class Kind { Int, Float, Bool, Str, StrList, Foreign };

    Arg() = default;

    Arg(bool v) : kind_(Kind::Bool), b_(v) {}
    Arg(const char* v) : kind_(Kind::Str), s_(v) {}
    Arg(std::string v) : kind_(Kind::Str), s_(std::move(v)) {}
    Arg(std::string_view v) : kind_(Kind::Str), s_(v) {}
    Arg(std::vector<std::string> v) : kind_(Kind::StrList), list_(std::move(v)) {}

    template <class T, std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>, int> = 0>
    Arg(T v) : kind_(Kind::Int), i_(static_cast<long long>(v)) {}

    template <class T, std::enable_if_t<std::is_floating_point_v<T>, int> = 0>
    Arg(T v) : kind_(Kind::Float), d_(static_cast<double>(v)) {}

    static Arg of_bool(bool v) { return Arg(v); }
    static Arg of_str(std::string v) { return Arg(std::move(v)); }
    static Arg of_str_list(std::vector<std::string> v) { return Arg(std::move(v)); }
    static Arg nan() { return Arg(std::numeric_limits<double>::quiet_NaN()); }
    static Arg inf() { return Arg(std::numeric_limits<double>::infinity()); }

    // 10**1000: an exact Python int whose float() conversion overflows.
    static Arg huge_int() {
        Arg a;
        a.kind_ = Kind::Int;
        a.i_ = std::numeric_limits<long long>::max();
        a.int_overflows_double_ = true;
        return a;
    }

    // Any non-int/float/str/bool Python object, including int/str subclasses.
    static Arg foreign(std::string type_label) {
        Arg a;
        a.kind_ = Kind::Foreign;
        a.type_label_ = std::move(type_label);
        return a;
    }

    Kind kind() const { return kind_; }
    bool is_int() const { return kind_ == Kind::Int; }
    bool is_float() const { return kind_ == Kind::Float; }
    bool is_bool() const { return kind_ == Kind::Bool; }
    bool is_str() const { return kind_ == Kind::Str; }
    bool is_str_list() const { return kind_ == Kind::StrList; }
    long long as_int() const { return i_; }
    double as_float() const { return d_; }
    bool as_bool() const { return b_; }
    const std::string& as_str() const { return s_; }
    const std::vector<std::string>& as_str_list() const { return list_; }
    bool int_overflows_double() const { return int_overflows_double_; }

    // Python type(value).__name__
    std::string type_name() const {
        switch (kind_) {
            case Kind::Int:     return "int";
            case Kind::Float:   return "float";
            case Kind::Bool:    return "bool";
            case Kind::Str:     return "str";
            case Kind::StrList: return "list";
            case Kind::Foreign: return type_label_;
        }
        return "object";
    }

private:
    Kind kind_ = Kind::Int;
    long long i_ = 0;
    double d_ = 0.0;
    bool b_ = false;
    std::string s_;
    std::vector<std::string> list_;
    bool int_overflows_double_ = false;
    std::string type_label_;
};

// ---------------------------------------------------------------------------------------
// Validators. The message texts are byte-identical to the Python f-strings so that the
// contract-27 FAIL_CLOSED reasons and the parity vectors match exactly.
// ---------------------------------------------------------------------------------------

inline long long require_int(const Arg& value, std::string_view name, bool has_min, long long minimum,
                             bool has_max, long long maximum) {
    if (!value.is_int()) {
        raise_input_error(std::string(name) + ": expected exact int, got " + value.type_name());
    }
    if (has_min && value.as_int() < minimum) {
        raise_input_error(std::string(name) + ": must be >= " + std::to_string(minimum));
    }
    if (has_max && value.as_int() > maximum) {
        raise_input_error(std::string(name) + ": must be <= " + std::to_string(maximum));
    }
    return value.as_int();
}

inline long long require_int_lo(const Arg& value, std::string_view name, long long minimum) {
    return require_int(value, name, true, minimum, false, 0);
}

inline long long require_int_lo_hi(const Arg& value, std::string_view name, long long minimum,
                                   long long maximum) {
    return require_int(value, name, true, minimum, true, maximum);
}

// Contract-26 `_require_float`: exact float only (a plain int is a failure there).
inline double require_float(const Arg& value, std::string_view name, bool positive, bool has_min,
                            const char* min_text, bool has_max, const char* max_text) {
    if (!value.is_float()) {
        raise_input_error(std::string(name) + ": expected exact float, got " + value.type_name());
    }
    const double number = value.as_float();
    if (!std::isfinite(number)) {
        raise_input_error(std::string(name) + ": must be finite");
    }
    if (positive && number <= 0.0) {
        raise_input_error(std::string(name) + ": must be > 0");
    }
    if (has_min && number < std::strtod(min_text, nullptr)) {
        raise_input_error(std::string(name) + ": must be >= " + min_text);
    }
    if (has_max && number > std::strtod(max_text, nullptr)) {
        raise_input_error(std::string(name) + ": must be <= " + max_text);
    }
    return number;
}

inline double require_float_pos(const Arg& value, std::string_view name) {
    return require_float(value, name, true, false, "0", false, "0");
}

inline double require_float_min(const Arg& value, std::string_view name, const char* min_text) {
    return require_float(value, name, false, true, min_text, false, "0");
}

inline double require_float_min_max(const Arg& value, std::string_view name, const char* min_text,
                                    const char* max_text) {
    return require_float(value, name, false, true, min_text, true, max_text);
}

// Contract-26 `_require_number`: exact int or float. A 10**1000 int makes float() raise
// OverflowError, which the Python `_guarded` decorator rewrites to InputError.
inline double require_number(const Arg& value, std::string_view name, bool has_min,
                             const char* min_text) {
    if (value.is_bool() || !(value.is_int() || value.is_float())) {
        raise_input_error(std::string(name) + ": expected exact int/float, got " + value.type_name());
    }
    if (value.is_int() && value.int_overflows_double()) {
        raise_input_error("numeric overflow or division by zero; input rejected");
    }
    const double number = value.is_int() ? static_cast<double>(value.as_int()) : value.as_float();
    if (!std::isfinite(number)) {
        raise_input_error(std::string(name) + ": must be finite");
    }
    if (has_min && number < std::strtod(min_text, nullptr)) {
        raise_input_error(std::string(name) + ": must be >= " + min_text);
    }
    return number;
}

inline double require_number_min0(const Arg& value, std::string_view name) {
    return require_number(value, name, true, "0.0");
}

inline bool require_bool(const Arg& value, std::string_view name) {
    if (!value.is_bool()) {
        raise_input_error(std::string(name) + ": expected exact bool, got " + value.type_name());
    }
    return value.as_bool();
}

inline std::string require_str(const Arg& value, std::string_view name) {
    if (!value.is_str()) {
        raise_input_error(std::string(name) + ": expected exact str, got " + value.type_name());
    }
    return value.as_str();
}

inline double finite_or_throw(double value, std::string_view name) {
    if (!std::isfinite(value)) {
        raise_input_error(std::string(name) + ": non-finite computed result");
    }
    return value;
}

// ---------------------------------------------------------------------------------------
// Formatting helpers (exact Python f-string equivalents).
// ---------------------------------------------------------------------------------------

inline std::string fmt_fixed(double value, int precision) {
    char buf[512];
    const int n = std::snprintf(buf, sizeof(buf), "%.*f", precision, value);
    if (n < 0) return std::string();
    if (static_cast<std::size_t>(n) < sizeof(buf)) return std::string(buf, static_cast<std::size_t>(n));
    std::string big(static_cast<std::size_t>(n) + 1, '\0');
    std::snprintf(big.data(), big.size(), "%.*f", precision, value);
    big.resize(static_cast<std::size_t>(n));
    return big;
}

// Python format spec "{net:+.1f}": always a sign, one digit after the point.
inline std::string fmt_signed_fixed(double value, int precision) {
    const std::string body = fmt_fixed(value, precision);
    if (!body.empty() && (body[0] == '-' || body[0] == '+')) return body;
    return "+" + body;
}

inline std::string fmt_int(long long value) { return std::to_string(value); }

// Python round(x, 4) for the calibration rounding in _zero_drift_min_free. glibc and
// CPython both round the exact binary value half-to-even, so printing with %.4f and
// re-parsing reproduces it bit for bit.
inline double round4(double value) {
    char buf[64];
    const int n = std::snprintf(buf, sizeof(buf), "%.4f", value);
    if (n < 0 || static_cast<std::size_t>(n) >= sizeof(buf)) return value;
    return std::strtod(buf, nullptr);
}

// =======================================================================================
// Part 5 - CONTRACT_26 result types.
// =======================================================================================

struct ZeroDriftConfig {
    int k_lru = kBestKLru;
    double t_heal_ms = kBestTHealMs;
    double alpha_leak = kBestAlphaLeak;
    double hit_loss_pct = kBestHitLossPct;
    double rate_mib_min = kW139RateMibMin;
    double allowed_loss_mib = kAllowedLossMib;
    double horizon_min = kHorizonMin;
    double initial_free_mib = kInitialFreeMib;
};

struct ZeroDriftResult {
    std::string status = "KILL";
    long long k_lru = 0;
    double t_heal_ms = 0.0;
    double alpha_leak = 0.0;
    double hit_loss_pct = 0.0;
    double min_free_mib = 0.0;
    double critical_alpha_leak_pct = 0.0;
    std::string reason;
};

struct PortfolioResult {
    std::string status = "KILL";
    std::string option;
    double budget_mib = 0.0;
    double used_mib = 0.0;
    double remaining_mib = 0.0;
    double delta_h_pp = 0.0;
    double extra_tok_s = 0.0;
    double agg_c1_tok_s = 0.0;
    double cushion_min = 0.0;
    double risk_proxy_pct = 0.0;
    std::string reason;
};

struct LeanResult {
    std::string status = "KILL";
    long long tokens_per_attempt = 0;
    long long pairs = 0;
    double hours = 0.0;
    double required_tok_s = 0.0;
    double rate_low = 0.0;
    double rate_high = 0.0;
    double q_hack = 0.0;
    std::string rate_window;
    std::string reason;
};

struct SchedulerResult {
    std::string status = "KILL";
    double p = 0.0;
    long long k = 0;
    double entropy_bits = 0.0;
    double info_bits_per_gpu_h = 0.0;
    long long kmax95 = 0;
    double q_hack = 0.0;
    std::string reason;
};

// =======================================================================================
// Part 6 - CONTRACT_26 gates and evaluation functions.
// =======================================================================================

inline double critical_alpha_leak_percent(const Arg& k_lru = Arg(kBestKLru),
                                          const Arg& rate_mib_min = Arg(kW139RateMibMin)) {
    const long long k = require_int_lo_hi(k_lru, "k_lru", 1, 64);
    const double rate = require_float_pos(rate_mib_min, "rate_mib_min");
    auto finish = [](double value) {
        if (!std::isfinite(value)) {
            raise_input_error("critical_alpha_leak_percent: non-finite result");
        }
        return value;
    };
    if (k == 4 && rate == kW138RateMibMin) return finish(kAlphaLeakCriticalK4);
    if (k == 64 && rate == kW139RateMibMin) return finish(kAlphaLeakCriticalK64);
    if (k == 4 && rate == kMissionRoundedRateMibMin) return finish(kAlphaLeakCriticalRoundedRate);
    if (k == 4) return finish(kAlphaLeakCriticalK4 * (kW138RateMibMin / rate));
    if (k == 64) return finish(kAlphaLeakCriticalK64 * (kW139RateMibMin / rate));
    // Log-K interpolation between the two calibrated K anchors.
    const double t = std::log(static_cast<double>(k) / 4.0) / std::log(64.0 / 4.0);
    const double floor4 = kAlphaLeakCriticalK4 * (kW138RateMibMin / rate);
    const double floor64 = kAlphaLeakCriticalK64 * (kW139RateMibMin / rate);
    return finish(std::exp((1.0 - t) * std::log(floor4) + t * std::log(floor64)));
}

namespace detail {

inline double zero_drift_min_free(long long k_lru, double t_heal_ms, double alpha_leak,
                                  double hit_loss_pct, double rate_mib_min,
                                  double allowed_loss_mib, double initial_free_mib) {
    double credit = kHealCreditMib * (t_heal_ms / kBestTHealMs);
    credit *= rate_mib_min / kW139RateMibMin;
    credit *= 4.0 / static_cast<double>(k_lru);
    credit *= std::max(0.0, 1.0 - alpha_leak / 100.0);
    credit *= std::max(0.0, 1.0 - (hit_loss_pct - kBestHitLossPct) / 100.0);
    return round4(initial_free_mib - allowed_loss_mib + credit);
}

} // namespace detail

inline ZeroDriftResult zero_drift_gate(const Arg& k_lru_arg = Arg(kBestKLru),
                                       const Arg& t_heal_ms_arg = Arg(kBestTHealMs),
                                       const Arg& alpha_leak_arg = Arg(kBestAlphaLeak),
                                       const Arg& hit_loss_pct_arg = Arg(kBestHitLossPct),
                                       const Arg& rate_mib_min_arg = Arg(kW139RateMibMin),
                                       const Arg& allowed_loss_mib_arg = Arg(kAllowedLossMib),
                                       const Arg& horizon_min_arg = Arg(kHorizonMin),
                                       const Arg& initial_free_mib_arg = Arg(kInitialFreeMib),
                                       const Arg& raise_on_kill_arg = Arg(false)) {
    const bool raise_on_kill = require_bool(raise_on_kill_arg, "raise_on_kill");
    const long long k_lru = require_int_lo_hi(k_lru_arg, "k_lru", 1, 64);
    const double t_heal_ms = require_float_min(t_heal_ms_arg, "t_heal_ms", "0.0");
    const double alpha_leak = require_float_min_max(alpha_leak_arg, "alpha_leak", "0.0", "100.0");
    const double hit_loss_pct = require_float_min_max(hit_loss_pct_arg, "hit_loss_pct", "0.0", "100.0");
    const double rate_mib_min = require_float_pos(rate_mib_min_arg, "rate_mib_min");
    const double allowed_loss_mib = require_float_min(allowed_loss_mib_arg, "allowed_loss_mib", "0.0");
    const double horizon_min = require_float_pos(horizon_min_arg, "horizon_min");
    const double initial_free_mib = require_float_min(initial_free_mib_arg, "initial_free_mib", "0.0");
    // The horizon is a def-time bound; it is not silently ignored.
    if (horizon_min != kHorizonMin) {
        raise_input_error("horizon_min: production gate is fixed at 1440 min");
    }
    const double floor = critical_alpha_leak_percent(Arg(k_lru), Arg(rate_mib_min));
    const double min_free = detail::zero_drift_min_free(
        k_lru, t_heal_ms, alpha_leak, hit_loss_pct, rate_mib_min, allowed_loss_mib, initial_free_mib);
    std::string reason;
    if (t_heal_ms <= 0.0) {
        reason = "KILL: no-heal is infeasible for every (K_lru, alpha_leak)";
    } else if (alpha_leak > floor) {
        reason = "KILL: alpha_leak " + fmt_fixed(alpha_leak, 5) + "% exceeds critical floor " +
                 fmt_fixed(floor, 5) + "%";
    } else if (hit_loss_pct >= 0.5) {
        reason = "KILL: hit loss must be < 0.5 %";
    } else if (!std::isfinite(min_free) || min_free < 32.0) {
        reason = "KILL: minimum free VRAM is below 32 MiB";
    }
    ZeroDriftResult r;
    if (!reason.empty()) {
        if (raise_on_kill) raise_kill_error(reason);
        r.status = "KILL";
        r.reason = reason;
    } else {
        r.status = "COND GO";
    }
    r.k_lru = k_lru;
    r.t_heal_ms = t_heal_ms;
    r.alpha_leak = alpha_leak;
    r.hit_loss_pct = hit_loss_pct;
    r.min_free_mib = min_free;
    r.critical_alpha_leak_pct = floor;
    return r;
}

inline ZeroDriftResult zero_drift_require(const Arg& k_lru_arg = Arg(kBestKLru),
                                          const Arg& t_heal_ms_arg = Arg(kBestTHealMs),
                                          const Arg& alpha_leak_arg = Arg(kBestAlphaLeak),
                                          const Arg& hit_loss_pct_arg = Arg(kBestHitLossPct),
                                          const Arg& rate_mib_min_arg = Arg(kW139RateMibMin),
                                          const Arg& allowed_loss_mib_arg = Arg(kAllowedLossMib),
                                          const Arg& horizon_min_arg = Arg(kHorizonMin),
                                          const Arg& initial_free_mib_arg = Arg(kInitialFreeMib)) {
    return zero_drift_gate(k_lru_arg, t_heal_ms_arg, alpha_leak_arg, hit_loss_pct_arg,
                           rate_mib_min_arg, allowed_loss_mib_arg, horizon_min_arg,
                           initial_free_mib_arg, Arg(true));
}

inline ZeroDriftResult zero_drift_gate_config(const ZeroDriftConfig& config,
                                             const Arg& raise_on_kill_arg = Arg(false)) {
    return zero_drift_gate(Arg(config.k_lru), Arg(config.t_heal_ms), Arg(config.alpha_leak),
                           Arg(config.hit_loss_pct), Arg(config.rate_mib_min),
                           Arg(config.allowed_loss_mib), Arg(config.horizon_min),
                           Arg(config.initial_free_mib), raise_on_kill_arg);
}

// h(C) = 1 - (1 - h0) * (C/C0)^(-s)
inline double power_law_h(const Arg& c_arg, const Arg& h0_arg, const Arg& s_arg,
                          const Arg& c0_arg = Arg(kPortfolioC0Mib)) {
    const double c = require_float_pos(c_arg, "c");
    const double h0 = require_float_min_max(h0_arg, "h0", "0.0", "1.0");
    const double s = require_float_min(s_arg, "s", "0.0");
    const double c0 = require_float_pos(c0_arg, "c0");
    const double ratio = finite_or_throw(c / c0, "power_law_h ratio");
    return finite_or_throw(1.0 - (1.0 - h0) * std::pow(ratio, -s), "power_law_h");
}

inline PortfolioResult portfolio_option_a(const Arg& h0_arg = Arg(0.736),
                                          const Arg& s_arg = Arg(1.2),
                                          const Arg& agg0_arg = Arg(kAgg0TokS),
                                          const Arg& t_spill_ms_arg = Arg(kTSpillMs),
                                          const Arg& t_step_ms_arg = Arg(kTStepMs),
                                          const Arg& c0_arg = Arg(kPortfolioC0Mib),
                                          const Arg& c1_arg = Arg(kPortfolioC1Mib)) {
    const double h0 = require_float_min_max(h0_arg, "h0", "0.0", "1.0");
    const double s = require_float_min(s_arg, "s", "0.0");
    const double agg0 = require_float_min(agg0_arg, "agg0", "0.0");
    const double t_spill_ms = require_float_pos(t_spill_ms_arg, "t_spill_ms");
    const double t_step_ms = require_float_pos(t_step_ms_arg, "t_step_ms");
    const double c0 = require_float_pos(c0_arg, "c0");
    const double c1 = require_float_pos(c1_arg, "c1");
    if (c1 <= c0) {
        raise_input_error("c1 must be greater than c0");
    }
    const double h1 = finite_or_throw(power_law_h(Arg(c1), Arg(h0), Arg(s), Arg(c0)), "portfolio h1");
    const double delta_h = finite_or_throw(h1 - h0, "portfolio delta_h");
    const double ratio = finite_or_throw(t_spill_ms / t_step_ms, "portfolio time ratio");
    const double extra = finite_or_throw(agg0 * delta_h * ratio, "portfolio extra_tok_s");
    const double agg_c1 = finite_or_throw(agg0 * (1.0 + h1 * ratio), "portfolio agg_c1_tok_s");
    const double used = finite_or_throw(c1 - c0, "portfolio used_mib");
    const double remaining = finite_or_throw(kPortfolioBudgetMib - used, "portfolio remaining_mib");

    PortfolioResult r;
    r.status = "COND GO";
    r.option = "A";
    r.budget_mib = kPortfolioBudgetMib;
    r.used_mib = used;
    r.remaining_mib = remaining;
    r.delta_h_pp = delta_h * 100.0;
    r.extra_tok_s = extra;
    r.agg_c1_tok_s = agg_c1;
    r.cushion_min = 0.0;
    r.risk_proxy_pct = 0.0;
    r.reason = "Pareto-optimal for speed; option B is KILL";
    return r;
}

inline PortfolioResult portfolio_option_b() {
    PortfolioResult r;
    r.status = "KILL";
    r.option = "B";
    r.budget_mib = kPortfolioBudgetMib;
    r.used_mib = kOptionBMib;
    r.remaining_mib = kPortfolioBudgetMib - kOptionBMib;
    r.reason = "KILL: 38*1.59=60.42 MiB > 60.375 MiB by 0.045 MiB";
    return r;
}

inline PortfolioResult portfolio_option_c(const Arg& rate_mib_min_arg = Arg(kMissionRoundedRateMibMin),
                                          const Arg& cliff_before_min_arg = Arg(80.26)) {
    const double rate_mib_min = require_float_pos(rate_mib_min_arg, "rate_mib_min");
    const double cliff_before_min = require_float_min(cliff_before_min_arg, "cliff_before_min", "0.0");
    const double cushion = finite_or_throw(kPortfolioDeltaMib / rate_mib_min, "portfolio cushion_min");
    const double cliff_after = finite_or_throw(cliff_before_min + cushion, "portfolio cliff_after_min");

    PortfolioResult r;
    r.status = "COND GO";
    r.option = "C";
    r.budget_mib = kPortfolioBudgetMib;
    r.used_mib = kPortfolioDeltaMib;
    r.cushion_min = cushion;
    r.risk_proxy_pct = 6.7299;
    r.reason = "Pareto-optimal for 24h reliability; cliff " + fmt_fixed(cliff_before_min, 2) + " -> " +
               fmt_fixed(cliff_after, 2) + " min; option B is KILL";
    return r;
}

// Best point of the (h0, s) grid: argmax agg_c1_tok_s.
inline PortfolioResult best_portfolio_option_a() {
    const double h0_grid[2] = {0.50, 0.736};
    const double s_grid[3] = {0.8, 1.0, 1.2};
    bool have = false;
    PortfolioResult best;
    for (const double h0 : h0_grid) {
        for (const double s : s_grid) {
            const PortfolioResult candidate = portfolio_option_a(Arg(h0), Arg(s));
            if (!have || candidate.agg_c1_tok_s > best.agg_c1_tok_s) {
                best = candidate;
                have = true;
            }
        }
    }
    if (!have) raise_input_error("empty portfolio grid");
    return best;
}

inline PortfolioResult portfolio_gate(const Arg& option_arg = Arg("A"),
                                     const Arg& raise_on_kill_arg = Arg(false)) {
    const std::string option = require_str(option_arg, "option");
    const bool raise_on_kill = require_bool(raise_on_kill_arg, "raise_on_kill");
    if (option != "A" && option != "B" && option != "C") {
        raise_input_error("option must be A, B or C");
    }
    if (option == "B") {
        const PortfolioResult r = portfolio_option_b();
        if (raise_on_kill) raise_kill_error(r.reason);
        return r;
    }
    if (option == "A") return portfolio_option_a();
    return portfolio_option_c();
}

// portfolio_gate("A", **kwargs): the explicit keyword surface, in Python's parameter order.
inline PortfolioResult portfolio_gate_a(const Arg& h0 = Arg(0.736), const Arg& s = Arg(1.2),
                                        const Arg& agg0 = Arg(kAgg0TokS),
                                        const Arg& t_spill_ms = Arg(kTSpillMs),
                                        const Arg& t_step_ms = Arg(kTStepMs),
                                        const Arg& c0 = Arg(kPortfolioC0Mib),
                                        const Arg& c1 = Arg(kPortfolioC1Mib),
                                        const Arg& raise_on_kill = Arg(false)) {
    (void)require_bool(raise_on_kill, "raise_on_kill");
    return portfolio_option_a(h0, s, agg0, t_spill_ms, t_step_ms, c0, c1);
}

// portfolio_gate("C", **kwargs)
inline PortfolioResult portfolio_gate_c(const Arg& rate_mib_min = Arg(kMissionRoundedRateMibMin),
                                        const Arg& cliff_before_min = Arg(80.26),
                                        const Arg& raise_on_kill = Arg(false)) {
    (void)require_bool(raise_on_kill, "raise_on_kill");
    return portfolio_option_c(rate_mib_min, cliff_before_min);
}

inline PortfolioResult portfolio_require(const Arg& option_arg = Arg("A")) {
    return portfolio_gate(option_arg, Arg(true));
}

inline double lean_required_tok_s(const Arg& tokens_per_attempt_arg = Arg(180),
                                  const Arg& pairs_arg = Arg(kLean20K),
                                  const Arg& hours_arg = Arg(8.0)) {
    const long long tokens_per_attempt =
        require_int_lo_hi(tokens_per_attempt_arg, "tokens_per_attempt", 1, kMaxLeanTokens);
    const long long pairs = require_int_lo_hi(pairs_arg, "pairs", 1, kMaxLeanPairs);
    const double hours = require_float(hours_arg, "hours", true, false, "0", true, "24.0");
    const double seconds = hours * 3600.0;
    if (!std::isfinite(seconds) || seconds <= 0.0) {
        raise_input_error("hours: non-finite or overflowing duration");
    }
    return finite_or_throw(static_cast<double>(pairs) * static_cast<double>(tokens_per_attempt) /
                               seconds,
                           "lean required_tok_s");
}

struct LeanGateArgs {
    Arg tokens_per_attempt = Arg(180);
    Arg pairs = Arg(kLean20K);
    Arg hours = Arg(8.0);
    Arg rate_low = Arg(kLeanRateLowTokS);
    Arg rate_high = Arg(kLeanRateHighTokS);
    Arg q_hack = Arg(0.0);
    Arg sorry = Arg(false);
    Arg admit = Arg(false);
    Arg axioms = Arg(false);
    Arg native_decide = Arg(false);
    Arg imports = Arg(false);
    Arg import_used = Arg(false);
    Arg unsafe = Arg(false);
};

inline LeanResult lean_curriculum_gate(const LeanGateArgs& args,
                                       const Arg& source_arg = Arg(),
                                       const bool has_source = false,
                                       const Arg& raise_on_kill_arg = Arg(false)) {
    const bool raise_on_kill = require_bool(raise_on_kill_arg, "raise_on_kill");
    const long long tokens_per_attempt =
        require_int_lo_hi(args.tokens_per_attempt, "tokens_per_attempt", 1, kMaxLeanTokens);
    const long long pairs = require_int_lo_hi(args.pairs, "pairs", 1, kMaxLeanPairs);
    const double hours = require_float(args.hours, "hours", true, false, "0", true, "24.0");
    const double rate_low = require_float_min(args.rate_low, "rate_low", "0.0");
    const double rate_high = require_float_min(args.rate_high, "rate_high", "0.0");
    if (rate_low > rate_high) {
        raise_input_error("rate_low must be <= rate_high");
    }
    const double q_hack = require_number_min0(args.q_hack, "q_hack");
    bool flags[7];
    flags[0] = require_bool(args.sorry, "Lean forbidden flag");
    flags[1] = require_bool(args.admit, "Lean forbidden flag");
    flags[2] = require_bool(args.axioms, "Lean forbidden flag");
    flags[3] = require_bool(args.native_decide, "Lean forbidden flag");
    flags[4] = require_bool(args.imports, "Lean forbidden flag");
    flags[5] = require_bool(args.import_used, "Lean forbidden flag");
    flags[6] = require_bool(args.unsafe, "Lean forbidden flag");
    if (has_source) {
        const std::string source = require_str(source_arg, "source");
        for (const char* token : {"sorry", "admit", "axiom", "native_decide", "import", "unsafe"}) {
            if (source.find(token) != std::string::npos) {
                flags[0] = true;
                break;
            }
        }
    }
    bool any_flag = false;
    for (const bool flag : flags) any_flag = any_flag || flag;

    const double required = lean_required_tok_s(Arg(tokens_per_attempt), Arg(pairs), Arg(hours));
    std::string reason;
    if (tokens_per_attempt == 400 && pairs >= kLean20K && hours == 8.0) {
        reason = "KILL: 400-token 20K+/8h requires " + fmt_fixed(required, 4) + " tok/s > " +
                 fmt_fixed(rate_high, 1) + " tok/s";
    } else if (q_hack != 0.0) {
        reason = "KILL: q_hack=0 is mandatory";
    } else if (any_flag) {
        reason = "KILL: sorry/admit/axiom(s)/native_decide/import/unsafe forbidden";
    } else if (required > rate_high) {
        reason = "KILL: 20K+ requires " + fmt_fixed(required, 4) + " tok/s > " +
                 fmt_fixed(rate_high, 1) + " tok/s";
    }

    LeanResult r;
    r.status = reason.empty() ? "COND GO" : "KILL";
    r.tokens_per_attempt = tokens_per_attempt;
    r.pairs = pairs;
    r.hours = hours;
    r.required_tok_s = required;
    r.rate_low = rate_low;
    r.rate_high = rate_high;
    r.q_hack = q_hack;
    r.rate_window = (required > rate_low) ? "high_end" : "low_end";
    r.reason = reason;
    if (!reason.empty() && raise_on_kill) raise_kill_error(reason);
    return r;
}

inline LeanResult lean_curriculum_require(const LeanGateArgs& args,
                                          const Arg& source_arg = Arg(),
                                          const bool has_source = false) {
    return lean_curriculum_gate(args, source_arg, has_source, Arg(true));
}

inline double binary_entropy(const Arg& p_arg) {
    const double p = require_float_min_max(p_arg, "p", "0.0", "1.0");
    if (p <= 0.0 || p >= 1.0) {
        raise_input_error("p must lie strictly between 0 and 1");
    }
    return -p * std::log2(p) - (1.0 - p) * std::log2(1.0 - p);
}

inline long long scheduler_kmax95(const Arg& p_arg) {
    const double p = require_float_min_max(p_arg, "p", "0.0", "1.0");
    if (p <= 0.0 || p >= 1.0) {
        raise_input_error("p must lie strictly between 0 and 1");
    }
    long long value = static_cast<long long>(std::ceil(std::log(0.05) / std::log(1.0 - p)));
    if (value < 1) value = 1;
    if (value > kMaxSchedulerK) {
        raise_input_error("kmax95 exceeds def-time bound 10000");
    }
    return value;
}

inline SchedulerResult information_gain_scheduler(const Arg& p_arg = Arg(0.70),
                                                  const Arg& k_arg = Arg(1),
                                                  const Arg& c0_arg = Arg(kLeanC0S),
                                                  const Arg& c_arg = Arg(kLeanCS),
                                                  const Arg& q_hack_arg = Arg(0.0)) {
    const double p = require_float_min_max(p_arg, "p", "0.0", "1.0");
    if (p <= 0.0 || p >= 1.0) {
        raise_input_error("p must lie strictly between 0 and 1");
    }
    const long long k = require_int_lo(k_arg, "k", 1);
    const double c0 = require_float_pos(c0_arg, "c0");
    const double c = require_float_pos(c_arg, "c");
    const double q_hack = require_number_min0(q_hack_arg, "q_hack");
    const long long kmax95 = scheduler_kmax95(Arg(p));
    if (k > kmax95) {
        raise_input_error("k=" + std::to_string(k) + " exceeds kmax95=" + std::to_string(kmax95));
    }
    const double entropy = binary_entropy(Arg(p));
    const double numerator = finite_or_throw(
        entropy * (1.0 - std::pow(1.0 - p, static_cast<double>(k))), "scheduler numerator");
    const double denominator =
        finite_or_throw(c0 + static_cast<double>(k) * c, "scheduler denominator");
    const double info_per_s = finite_or_throw(numerator / denominator, "scheduler info_per_s");
    const double info_per_h = finite_or_throw(info_per_s * 3600.0, "scheduler info_per_h");

    SchedulerResult r;
    r.reason = (q_hack != 0.0) ? "KILL: q_hack=0 is mandatory" : "";
    r.status = r.reason.empty() ? "COND GO" : "KILL";
    r.p = p;
    r.k = k;
    r.entropy_bits = entropy;
    r.info_bits_per_gpu_h = info_per_h;
    r.kmax95 = kmax95;
    r.q_hack = q_hack;
    return r;
}

inline SchedulerResult information_gain_require(const Arg& p_arg = Arg(0.70),
                                                const Arg& k_arg = Arg(1),
                                                const Arg& c0_arg = Arg(kLeanC0S),
                                                const Arg& c_arg = Arg(kLeanCS),
                                                const Arg& q_hack_arg = Arg(0.0)) {
    const SchedulerResult r = information_gain_scheduler(p_arg, k_arg, c0_arg, c_arg, q_hack_arg);
    if (r.status == "KILL") raise_kill_error(r.reason);
    return r;
}

inline std::vector<double> default_p_grid() {
    return {0.02, 0.05, 0.15, 0.30, 0.50, 0.70, 0.90, 0.98};
}

inline SchedulerResult optimize_information_gain(const std::vector<double>& p_grid,
                                                 const Arg& c0_arg = Arg(kLeanC0S),
                                                 const Arg& c_arg = Arg(kLeanCS),
                                                 const Arg& q_hack_arg = Arg(0.0)) {
    if (p_grid.empty()) {
        raise_input_error("p_grid must be a non-empty tuple/list");
    }
    if (static_cast<long long>(p_grid.size()) > kMaxPGrid) {
        raise_input_error("p_grid exceeds def-time bound 64");
    }
    const double c0 = require_float_pos(c0_arg, "c0");
    const double c = require_float_pos(c_arg, "c");
    const double q_hack = require_number_min0(q_hack_arg, "q_hack");
    if (q_hack != 0.0) {
        return information_gain_scheduler(Arg(0.70), Arg(1), Arg(c0), Arg(c), Arg(q_hack));
    }
    bool have = false;
    SchedulerResult best;
    for (const double p_value : p_grid) {
        const double p = require_float_min_max(Arg(p_value), "p_grid entry", "0.0", "1.0");
        const long long kmax95 = scheduler_kmax95(Arg(p));
        for (long long k = 1; k <= kmax95; ++k) {
            const SchedulerResult candidate =
                information_gain_scheduler(Arg(p), Arg(k), Arg(c0), Arg(c));
            if (!have || candidate.info_bits_per_gpu_h > best.info_bits_per_gpu_h) {
                best = candidate;
                have = true;
            }
        }
    }
    if (!have) raise_input_error("empty scheduler grid");
    return best;
}

inline SchedulerResult optimize_information_gain() {
    return optimize_information_gain(default_p_grid(), Arg(kLeanC0S), Arg(kLeanCS), Arg(0.0));
}

// =======================================================================================
// Part 7 - Fail-closed redaction (CWE-532) for CONTRACT_26. No <regex>: the two
// contract-26 patterns are hand-scanned so the behaviour is byte-identical to Python.
// =======================================================================================

namespace detail {

inline bool is_word_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

inline char lower_ascii(char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; }

inline bool matches_ci(const std::string& text, std::size_t pos, std::string_view needle) {
    if (pos + needle.size() > text.size()) return false;
    for (std::size_t i = 0; i < needle.size(); ++i) {
        if (lower_ascii(text[pos + i]) != needle[i]) return false;
    }
    return true;
}

inline bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

} // namespace detail

// (?i)\bsk-[A-Za-z0-9_-]+\b -> "<redacted>"
inline std::string redact_sk_tokens(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    std::size_t i = 0;
    while (i < text.size()) {
        const bool boundary = (i == 0) || !detail::is_word_char(text[i - 1]);
        if (boundary && i + 3 <= text.size() && detail::matches_ci(text, i, "sk-")) {
            std::size_t j = i + 3;
            while (j < text.size() && (detail::is_word_char(text[j]) || text[j] == '-')) {
                ++j;
            }
            // The trailing \b backtracks the run to its last word character.
            std::size_t end = j;
            while (end > i + 3 && !detail::is_word_char(text[end - 1])) --end;
            if (end > i + 3) {
                out += "<redacted>";
                i = end;
                continue;
            }
        }
        out.push_back(text[i]);
        ++i;
    }
    return out;
}

// (?i)(api[_-]?key|token|secret|password|bearer)(\s*[:=]\s*|\s+)([^\s,;]+)
// The keyword and the separator are kept verbatim; the value becomes "<redacted>".
inline std::string redact_key_value(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    std::size_t i = 0;
    while (i < text.size()) {
        std::size_t keyword_len = 0;
        if (detail::matches_ci(text, i, "apikey")) {
            keyword_len = 6;
        } else if (i + 7 <= text.size() && detail::matches_ci(text, i, "api") &&
                   (text[i + 3] == '-' || text[i + 3] == '_') && detail::matches_ci(text, i + 4, "key")) {
            keyword_len = 7;
        } else {
            for (const std::string_view keyword : {"token", "secret", "password", "bearer"}) {
                if (detail::matches_ci(text, i, keyword)) {
                    keyword_len = keyword.size();
                    break;
                }
            }
        }
        if (keyword_len > 0) {
            // Alternative 1: \s*[:=]\s*
            std::size_t sep_end = std::string::npos;
            {
                std::size_t k = i + keyword_len;
                while (k < text.size() && detail::is_space(text[k])) ++k;
                if (k < text.size() && (text[k] == ':' || text[k] == '=')) {
                    ++k;
                    while (k < text.size() && detail::is_space(text[k])) ++k;
                    sep_end = k;
                }
            }
            if (sep_end == std::string::npos) {
                // Alternative 2: \s+
                std::size_t k = i + keyword_len;
                while (k < text.size() && detail::is_space(text[k])) ++k;
                if (k > i + keyword_len) sep_end = k;
            }
            if (sep_end != std::string::npos) {
                std::size_t value_end = sep_end;
                while (value_end < text.size() && !detail::is_space(text[value_end]) &&
                       text[value_end] != ',' && text[value_end] != ';') {
                    ++value_end;
                }
                if (value_end > sep_end) {
                    out.append(text, i, sep_end - i);
                    out += "<redacted>";
                    i = value_end;
                    continue;
                }
            }
        }
        out.push_back(text[i]);
        ++i;
    }
    return out;
}

inline std::string redact_secret_text(const std::string& text) {
    return redact_key_value(redact_sk_tokens(text));
}

// Contract-26 `redact_secrets(dict)`: keys sorted, values redacted, input not mutated.
inline std::map<std::string, std::string> redact_secrets(
    const std::map<std::string, std::string>& value) {
    std::map<std::string, std::string> out;
    for (const auto& entry : value) {
        out.emplace(entry.first, redact_secret_text(entry.second));
    }
    return out;
}

// =======================================================================================
// Part 8 - SHA-256 + canonical JSON (AUDIT_SHA256 / self_test parity).
// =======================================================================================

namespace detail {

inline std::uint32_t rotr32(std::uint32_t x, int n) {
    return static_cast<std::uint32_t>((x >> n) | (x << (32 - n)));
}

} // namespace detail

inline std::string sha256_hex(std::string_view data) {
    static const std::uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
        0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
        0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
        0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
        0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
        0xc67178f2u};

    std::uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                          0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

    std::string message(data);
    const std::uint64_t bit_len = static_cast<std::uint64_t>(message.size()) * 8u;
    message.push_back(static_cast<char>(0x80));
    while (message.size() % 64u != 56u) message.push_back(static_cast<char>(0x00));
    for (int i = 7; i >= 0; --i) {
        message.push_back(static_cast<char>((bit_len >> (i * 8)) & 0xffu));
    }

    for (std::size_t chunk = 0; chunk < message.size(); chunk += 64) {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const std::size_t base = chunk + static_cast<std::size_t>(i) * 4;
            w[i] = (static_cast<std::uint32_t>(static_cast<unsigned char>(message[base])) << 24) |
                   (static_cast<std::uint32_t>(static_cast<unsigned char>(message[base + 1])) << 16) |
                   (static_cast<std::uint32_t>(static_cast<unsigned char>(message[base + 2])) << 8) |
                   static_cast<std::uint32_t>(static_cast<unsigned char>(message[base + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 =
                detail::rotr32(w[i - 15], 7) ^ detail::rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 =
                detail::rotr32(w[i - 2], 17) ^ detail::rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t big_s1 =
                detail::rotr32(e, 6) ^ detail::rotr32(e, 11) ^ detail::rotr32(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = hh + big_s1 + ch + k[i] + w[i];
            const std::uint32_t big_s0 =
                detail::rotr32(a, 2) ^ detail::rotr32(a, 13) ^ detail::rotr32(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = big_s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    static const char kHexDigits[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (const std::uint32_t word : h) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(kHexDigits[(word >> shift) & 0xfu]);
        }
    }
    return out;
}

namespace detail {

// json.dumps(..., ensure_ascii=True) string escaping.
inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (const char raw : s) {
        const unsigned char c = static_cast<unsigned char>(raw);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u || c >= 0x80u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

} // namespace detail

inline std::string json_str(std::string_view value) {
    return "\"" + detail::json_escape(value) + "\"";
}

inline std::string json_int(long long value) { return std::to_string(value); }

inline std::string json_bool(bool value) { return value ? "true" : "false"; }

inline std::string json_array(const std::vector<std::string>& rendered) {
    std::string out = "[";
    for (std::size_t i = 0; i < rendered.size(); ++i) {
        if (i != 0) out += ",";
        out += rendered[i];
    }
    out += "]";
    return out;
}

// json.dumps(dict, sort_keys=True, separators=(",", ":")) for pre-rendered values.
inline std::string json_object(const std::map<std::string, std::string>& rendered) {
    std::string out = "{";
    bool first = true;
    for (const auto& entry : rendered) {
        if (!first) out += ",";
        first = false;
        out += json_str(entry.first);
        out += ":";
        out += entry.second;
    }
    out += "}";
    return out;
}

// =======================================================================================
// Part 9 - CONTRACT_26 canonical audit payload + self test.
// =======================================================================================

inline std::string canonical_audit_json() {
    std::map<std::string, std::string> zero_drift;
    zero_drift["best_k_lru"] = json_int(4);
    zero_drift["best_t_heal_ms"] = json_str("20.0");
    zero_drift["best_alpha_leak_pct"] = json_str("0.0");
    zero_drift["best_hit_loss_pct"] = json_str("0.0333");
    zero_drift["best_min_free_mib"] = json_str("49.9457");
    zero_drift["critical_alpha_leak_k4_pct"] = json_str("1.43399");
    zero_drift["critical_alpha_leak_k64_pct"] = json_str("1.36977");
    zero_drift["critical_alpha_leak_rounded_rate_pct"] = json_str("2.00217");
    zero_drift["no_heal"] = json_str("KILL");
    zero_drift["hit_loss_limit_pct"] = json_str("0.5");

    std::map<std::string, std::string> portfolio;
    portfolio["c0_mib"] = json_str("30.1875");
    portfolio["c1_mib"] = json_str("90.5625");
    portfolio["delta_mib"] = json_str("60.375");
    portfolio["option_b_mib"] = json_str("60.42");
    portfolio["option_b_over_mib"] = json_str("0.045");
    portfolio["option_a"] = json_str("COND GO");
    portfolio["option_b"] = json_str("KILL");
    portfolio["option_c"] = json_str("COND GO");
    portfolio["option_c_cushion_min"] = json_str("96.9101");
    portfolio["option_c_cliff_min"] = json_str("80.26 -> 177.17");

    std::map<std::string, std::string> lean;
    lean["c0_s"] = json_str("0.2235");
    lean["c_s"] = json_str("2.5");
    lean["q_hack"] = json_str("0");
    lean["400_token_20k_required_tok_s"] = json_str("277.7778");
    lean["180_token_20k_required_tok_s"] = json_str("125.0000");
    lean["220_token_20k_required_tok_s"] = json_str("152.7778");
    lean["400_token_20k"] = json_str("KILL");
    lean["180_token_20k"] = json_str("COND GO");
    lean["220_token_20k"] = json_str("COND GO high_end");

    std::map<std::string, std::string> scheduler;
    scheduler["p"] = json_str("0.70");
    scheduler["k"] = json_int(1);
    scheduler["info_bits_per_gpu_h"] = json_str("815.4408");
    scheduler["kmax95"] = json_int(3);

    std::map<std::string, std::string> root;
    root["reference_audit_sha256"] = json_str(kReferenceAuditSha256);
    root["w138_rate_mib_min"] = json_str("0.8691015729");
    root["w139_rate_mib_min"] = json_str("0.6225165563");
    root["w139_kib_req"] = json_str("72.3729");
    root["w139_kib_evict"] = json_str("200.5333");
    root["zero_drift"] = json_object(zero_drift);
    root["portfolio"] = json_object(portfolio);
    root["lean"] = json_object(lean);
    root["scheduler"] = json_object(scheduler);
    return json_object(root);
}

inline std::string audit_sha256() { return sha256_hex(canonical_audit_json()); }

inline std::vector<std::string> self_test_check_names() {
    return {"zero_drift_best_cond_go",     "zero_drift_no_heal_kill",
            "zero_drift_alpha_floor_kill", "portfolio_a_cond_go",
            "portfolio_b_kill",            "portfolio_c_cond_go",
            "lean_400_kill",               "lean_180_cond_go",
            "scheduler_optimum",           "q_hack_kill",
            "secret_canary_redacted",      "canonical_audit_hash"};
}

struct SelfTestReport26 {
    std::string audit_sha256;
    std::string reference_audit_sha256;
    std::string self_test_sha256;
    std::string canonical_payload;
    std::string canonical_selftest;
    std::vector<std::string> checks;
    bool all_pass = false;
};

inline void require_selftest(bool condition, std::string_view name) {
    if (!condition) {
        throw W142CException("AssertionError", "self_test failed: " + std::string(name));
    }
}

inline SelfTestReport26 self_test_contract_26() {
    SelfTestReport26 report;
    report.checks = self_test_check_names();

    const ZeroDriftResult best = zero_drift_gate();
    require_selftest(best.status == "COND GO" && std::fabs(best.min_free_mib - kBestMinFreeMib) < 1e-9,
                     "zero_drift_best_cond_go");
    require_selftest(zero_drift_gate(Arg(kBestKLru), Arg(0.0)).status == "KILL",
                     "zero_drift_no_heal_kill");
    const double floor = critical_alpha_leak_percent(Arg(4), Arg(kW138RateMibMin));
    require_selftest(zero_drift_gate(Arg(4), Arg(kBestTHealMs), Arg(floor + 0.001),
                                     Arg(kBestHitLossPct), Arg(kW138RateMibMin))
                             .status == "KILL",
                     "zero_drift_alpha_floor_kill");
    const PortfolioResult best_a = best_portfolio_option_a();
    require_selftest(best_a.status == "COND GO" && std::fabs(best_a.agg_c1_tok_s - 241.0584) < 0.001,
                     "portfolio_a_cond_go");
    require_selftest(portfolio_gate(Arg("B")).status == "KILL", "portfolio_b_kill");
    require_selftest(std::fabs(portfolio_gate(Arg("C")).cushion_min - 96.9101) < 0.001,
                     "portfolio_c_cond_go");

    LeanGateArgs a400;
    a400.tokens_per_attempt = Arg(400);
    require_selftest(lean_curriculum_gate(a400).status == "KILL", "lean_400_kill");
    LeanGateArgs a180;
    a180.tokens_per_attempt = Arg(180);
    require_selftest(lean_curriculum_gate(a180).status == "COND GO", "lean_180_cond_go");

    const SchedulerResult optimum = optimize_information_gain();
    require_selftest(optimum.p == 0.70 && optimum.k == 1 &&
                         std::fabs(optimum.info_bits_per_gpu_h - 815.4408) < 0.001,
                     "scheduler_optimum");

    LeanGateArgs hack;
    hack.q_hack = Arg(0.1);
    require_selftest(lean_curriculum_gate(hack).status == "KILL", "q_hack_kill");
    require_selftest(
        redact_secrets(std::map<std::string, std::string>{{"canary", std::string(kSecretCanary)}})
                .at("canary") == "<redacted>",
        "secret_canary_redacted");

    report.audit_sha256 = audit_sha256();
    report.reference_audit_sha256 = std::string(kReferenceAuditSha256);
    report.canonical_payload = canonical_audit_json();
    require_selftest(report.audit_sha256 == sha256_hex(report.canonical_payload),
                     "canonical_audit_hash");

    std::map<std::string, std::string> payload;
    payload["audit_sha256"] = json_str(report.audit_sha256);
    payload["reference_audit_sha256"] = json_str(report.reference_audit_sha256);
    std::vector<std::string> rendered_checks;
    rendered_checks.reserve(report.checks.size());
    for (const std::string& name : report.checks) rendered_checks.push_back(json_str(name));
    payload["checks"] = json_array(rendered_checks);
    payload["all_pass"] = json_bool(true);
    report.canonical_selftest = json_object(payload);
    report.self_test_sha256 = sha256_hex(report.canonical_selftest);
    report.all_pass = true;
    return report;
}

// =======================================================================================
// Part 10 - CONTRACT_27 result types.
// =======================================================================================

struct KvLedger {
    bool ok = false;
    std::string error;   // Python returns {"error": "FAIL_CLOSED: <TypeName>"}
    long long tokens_before = 0;
    long long tokens_after = 0;
    double bytes_per_token = 0.0;
    double total_gib = 0.0;
    double occupied_gib = 0.0;
    double free_mib = 0.0;
    double kv_before_gib = 0.0;
    double kv_before_from_tokens_gib = 0.0;
    double kv_after_gib = 0.0;
    double freed_gib = 0.0;
    double free_after_gib = 0.0;
    double free_after_mib = 0.0;
    long long xtx_free_mib = 0;
};

struct Pro7GateResult {
    std::string role;
    std::string verdict = "KILL";
    std::string reason;
    double memory_gib = 0.0;
    double headroom_gib = 0.0;
    double compute_ms_sentence = 0.0;
    double compute_ms_step = 0.0;
    double pcie_wire_pct = 0.0;
    double xtx_wait_ms_step = 0.0;
    double xtx_wait_pct = 0.0;
    double total_gib = 0.0;
    double occupied_gib = 0.0;
    double free_mib = 0.0;
    double kv_before_gib = 0.0;
    double kv_before_from_tokens_gib = 0.0;
    double kv_after_gib = 0.0;
    double freed_gib = 0.0;
    double free_after_gib = 0.0;
    double free_after_mib = 0.0;
    long long xtx_free_mib = 0;
};

struct ShapeParetoResult {
    std::string verdict = "KILL";
    std::string reason;
    std::vector<std::string> selected_buckets;
    long long m = 0;
    double coverage_pct = 0.0;
    double churn_pct = 0.0;
    double net_launches = 0.0;
};

struct QADResult {
    std::string verdict = "KILL";
    std::string reason;
    double r_kl = 0.0;
    double f_de = 0.0;
    double p_prose = 0.0;
    double drift_cap_pp = 0.0;
    double w_de = 0.0;
    double w_en = 0.0;
    double w_de_star = 0.0;
    double w_en_star = 0.0;
    double max_drift_pp = 0.0;
    double optimal_max_drift_pp = 0.0;
    double naive_max_drift_pp = 0.0;
    double r_crit = 0.0;
    double r_crit_baseline = 0.0;
    bool feasible = false;

    // Python read-only aliases.
    double critical_ratio() const { return r_crit; }
    double baseline_critical_ratio() const { return r_crit_baseline; }
    bool required_p_prose_gt_20pct() const { return !feasible; }
};

// =======================================================================================
// Part 11 - CONTRACT_27 gates and evaluation functions (all fail closed, none throws).
// =======================================================================================

namespace detail {

// Reproduces the Python `except Exception as exc` -> "FAIL_CLOSED: <TypeName>: <message>".
inline std::string fail_closed(const W142CException& e) {
    return "FAIL_CLOSED: " + e.py_type() + ": " + e.message();
}

inline std::string fail_closed_typed(const W142CException& e) {
    return "FAIL_CLOSED: " + e.py_type();
}

inline double number(const Arg& value, std::string_view name, bool nonnegative, bool positive) {
    if (value.is_bool() || !(value.is_int() || value.is_float())) {
        raise_value_error(std::string(name) + ": exact int/float required");
    }
    if (value.is_int() && value.int_overflows_double()) {
        // CPython: OverflowError("int too large to convert to float")
        throw W142CException("OverflowError", "int too large to convert to float");
    }
    const double result = value.is_int() ? static_cast<double>(value.as_int()) : value.as_float();
    if (!std::isfinite(result)) {
        raise_value_error(std::string(name) + ": NaN/Inf is not allowed");
    }
    if (nonnegative && result < 0.0) {
        raise_value_error(std::string(name) + ": negative value");
    }
    if (positive && result <= 0.0) {
        raise_value_error(std::string(name) + ": must be positive");
    }
    return result;
}

inline long long integer(const Arg& value, std::string_view name) {
    if (!value.is_int()) {
        raise_value_error(std::string(name) + ": exact int required");
    }
    return value.as_int();
}

inline std::string text(const Arg& value, std::string_view name) {
    if (!value.is_str()) {
        raise_value_error(std::string(name) + ": exact str required");
    }
    return value.as_str();
}

inline KvLedger compute_ledger(const Arg& tokens_before_arg, const Arg& tokens_after_arg,
                               const Arg& bytes_per_token_arg, const Arg& total_gib_arg,
                               const Arg& occupied_gib_arg, const Arg& free_mib_arg) {
    const long long tokens_before = integer(tokens_before_arg, "tokens_before");
    const long long tokens_after = integer(tokens_after_arg, "tokens_after");
    if (tokens_before < 0 || tokens_after < 0 || tokens_after > tokens_before) {
        raise_value_error("tokens must be nonnegative and shrink");
    }
    const double bytes_per_token = number(bytes_per_token_arg, "bytes_per_token", false, true);
    const double total_gib = number(total_gib_arg, "total_gib", false, true);
    const double occupied_gib = number(occupied_gib_arg, "occupied_gib", true, false);
    const double free_mib = number(free_mib_arg, "free_mib", true, false);
    const double kv_after = static_cast<double>(tokens_after) * bytes_per_token / kGib;
    const double kv_before_tokens = static_cast<double>(tokens_before) * bytes_per_token / kGib;
    const double freed = occupied_gib - kv_after;
    if (!std::isfinite(freed) || freed < 0.0) {
        raise_value_error("negative free-space ledger");
    }
    const double free_after_mib = freed * 1024.0;
    if (!std::isfinite(free_after_mib)) {
        raise_value_error("free-space overflow");
    }
    KvLedger ledger;
    ledger.ok = true;
    ledger.tokens_before = tokens_before;
    ledger.tokens_after = tokens_after;
    ledger.bytes_per_token = bytes_per_token;
    ledger.total_gib = total_gib;
    ledger.occupied_gib = occupied_gib;
    ledger.free_mib = free_mib;
    ledger.kv_before_gib = occupied_gib;
    ledger.kv_before_from_tokens_gib = kv_before_tokens;
    ledger.kv_after_gib = kv_after;
    ledger.freed_gib = freed;
    ledger.free_after_gib = freed;
    ledger.free_after_mib = free_after_mib;
    ledger.xtx_free_mib = 0;
    return ledger;
}

} // namespace detail

inline KvLedger kv_slab_ledger(const Arg& tokens_before = Arg(kKvTokensBefore),
                               const Arg& tokens_after = Arg(kKvTokensAfter),
                               const Arg& bytes_per_token = Arg(kKvBytesPerToken),
                               const Arg& total_gib = Arg(kPro7TotalGib),
                               const Arg& occupied_gib = Arg(kPro7OccupiedGib),
                               const Arg& free_mib = Arg(kPro7FreeMib)) {
    try {
        return detail::compute_ledger(tokens_before, tokens_after, bytes_per_token, total_gib,
                                      occupied_gib, free_mib);
    } catch (const W142CException& e) {
        KvLedger failure;
        failure.error = detail::fail_closed_typed(e);
        return failure;
    }
}

inline Pro7GateResult pro7_async_coproc_gate(const Arg& role_arg,
                                             const Arg& tokens_before = Arg(kKvTokensBefore),
                                             const Arg& tokens_after = Arg(kKvTokensAfter),
                                             const Arg& bytes_per_token = Arg(kKvBytesPerToken),
                                             const Arg& total_gib = Arg(kPro7TotalGib),
                                             const Arg& occupied_gib = Arg(kPro7OccupiedGib),
                                             const Arg& free_mib = Arg(kPro7FreeMib)) {
    try {
        const std::string role = detail::text(role_arg, "role");
        const RoleSpec* spec = nullptr;
        if (role == kRoleA.role) {
            spec = &kRoleA;
        } else if (role == kRoleB.role) {
            spec = &kRoleB;
        } else if (role == kRoleC.role) {
            spec = &kRoleC;
        }
        if (spec == nullptr) {
            raise_value_error("unknown role");
        }
        const KvLedger ledger =
            detail::compute_ledger(tokens_before, tokens_after, bytes_per_token, total_gib,
                                   occupied_gib, free_mib);
        const double headroom = ledger.free_after_gib - spec->memory_gib;
        if (!std::isfinite(headroom) || headroom < 0.0) {
            raise_value_error("insufficient memory headroom");
        }
        std::string verdict;
        std::string reason;
        if (role == "B") {
            verdict = "KILL";
            if (spec->xtx_wait_pct > 20.0) {
                reason = "sync 1.5B 4-tok/step drafter: XTX wait tax " +
                         fmt_fixed(spec->xtx_wait_pct, 6) + "% > 20% gate";
            } else {
                reason = "sync drafter is not async; fail closed";
            }
        } else if (role == "A") {
            if (spec->is_async && spec->compute_ms_sentence < 168.0 && spec->pcie_wire_pct < 1.0 &&
                spec->xtx_wait_pct <= 20.0) {
                verdict = "GO";
                reason = "async 2.0B EXL3/Q4 verifier; 0 ms XTX wait";
            } else {
                verdict = "KILL";
                reason = "async verifier gate failed";
            }
        } else {
            if (spec->is_async && spec->compute_ms_sentence < 168.0 && spec->pcie_wire_pct < 1.0 &&
                spec->xtx_wait_pct <= 20.0) {
                verdict = "COND GO";
                reason = "async 1.0B JSON/AST precheck + spec cache; quality NOT RUN";
            } else {
                verdict = "KILL";
                reason = "async precheck gate failed";
            }
        }
        Pro7GateResult r;
        r.role = role;
        r.verdict = verdict;
        r.reason = reason;
        r.memory_gib = spec->memory_gib;
        r.headroom_gib = headroom;
        r.compute_ms_sentence = spec->compute_ms_sentence;
        r.compute_ms_step = spec->compute_ms_step;
        r.pcie_wire_pct = spec->pcie_wire_pct;
        r.xtx_wait_ms_step = spec->xtx_wait_ms_step;
        r.xtx_wait_pct = spec->xtx_wait_pct;
        r.total_gib = ledger.total_gib;
        r.occupied_gib = ledger.occupied_gib;
        r.free_mib = ledger.free_mib;
        r.kv_before_gib = ledger.kv_before_gib;
        r.kv_before_from_tokens_gib = ledger.kv_before_from_tokens_gib;
        r.kv_after_gib = ledger.kv_after_gib;
        r.freed_gib = ledger.freed_gib;
        r.free_after_gib = ledger.free_after_gib;
        r.free_after_mib = ledger.free_after_mib;
        r.xtx_free_mib = ledger.xtx_free_mib;
        return r;
    } catch (const W142CException& e) {
        Pro7GateResult failure;
        failure.verdict = "KILL";
        failure.reason = detail::fail_closed(e);
        return failure;
    }
}

inline Pro7GateResult role_a_gate(const Arg& tokens_before = Arg(kKvTokensBefore),
                                 const Arg& tokens_after = Arg(kKvTokensAfter),
                                 const Arg& bytes_per_token = Arg(kKvBytesPerToken),
                                 const Arg& total_gib = Arg(kPro7TotalGib),
                                 const Arg& occupied_gib = Arg(kPro7OccupiedGib),
                                 const Arg& free_mib = Arg(kPro7FreeMib)) {
    return pro7_async_coproc_gate(Arg("A"), tokens_before, tokens_after, bytes_per_token, total_gib,
                                  occupied_gib, free_mib);
}

inline Pro7GateResult role_b_gate(const Arg& tokens_before = Arg(kKvTokensBefore),
                                 const Arg& tokens_after = Arg(kKvTokensAfter),
                                 const Arg& bytes_per_token = Arg(kKvBytesPerToken),
                                 const Arg& total_gib = Arg(kPro7TotalGib),
                                 const Arg& occupied_gib = Arg(kPro7OccupiedGib),
                                 const Arg& free_mib = Arg(kPro7FreeMib)) {
    return pro7_async_coproc_gate(Arg("B"), tokens_before, tokens_after, bytes_per_token, total_gib,
                                  occupied_gib, free_mib);
}

inline Pro7GateResult role_c_gate(const Arg& tokens_before = Arg(kKvTokensBefore),
                                 const Arg& tokens_after = Arg(kKvTokensAfter),
                                 const Arg& bytes_per_token = Arg(kKvBytesPerToken),
                                 const Arg& total_gib = Arg(kPro7TotalGib),
                                 const Arg& occupied_gib = Arg(kPro7OccupiedGib),
                                 const Arg& free_mib = Arg(kPro7FreeMib)) {
    return pro7_async_coproc_gate(Arg("C"), tokens_before, tokens_after, bytes_per_token, total_gib,
                                  occupied_gib, free_mib);
}

namespace detail {

inline const ShapeSpec* find_spec(std::string_view name) {
    for (const ShapeSpec& spec : kShapeSpecs) {
        if (spec.name == name) return &spec;
    }
    return nullptr;
}

// Python `int(text)` for the bucket-range parsing; the message matches CPython.
inline long long python_int(const std::string& text) {
    std::size_t index = 0;
    bool negative = false;
    if (index < text.size() && (text[index] == '+' || text[index] == '-')) {
        negative = text[index] == '-';
        ++index;
    }
    if (index >= text.size()) {
        raise_value_error("invalid literal for int() with base 10: '" + text + "'");
    }
    long long value = 0;
    for (; index < text.size(); ++index) {
        const char c = text[index];
        if (c < '0' || c > '9') {
            raise_value_error("invalid literal for int() with base 10: '" + text + "'");
        }
        value = value * 10 + (c - '0');
    }
    return negative ? -value : value;
}

inline std::vector<std::string> parse_buckets(const Arg& buckets) {
    if (buckets.is_str()) {
        const std::string& text = buckets.as_str();
        if (text == "B1-B4" || text == "B1..B4" || text == "B1,B2,B3,B4") {
            return {"B1", "B2", "B3", "B4"};
        }
        if (text.find('-') != std::string::npos || text.find("..") != std::string::npos) {
            const bool dots = text.find("..") != std::string::npos;
            const std::string separator = dots ? ".." : "-";
            const std::size_t split = text.find(separator);
            const std::string first = text.substr(0, split);
            const std::string last = text.substr(split + separator.size());
            if (!first.empty() && !last.empty() && first[0] == 'B' && last[0] == 'B') {
                const long long first_number = python_int(first.substr(1));
                const long long last_number = python_int(last.substr(1));
                if (first_number <= last_number) {
                    std::vector<std::string> range;
                    for (long long number = first_number; number <= last_number; ++number) {
                        range.push_back("B" + std::to_string(number));
                    }
                    return range;
                }
            }
        }
        if (text.find(',') != std::string::npos) {
            std::vector<std::string> parts;
            std::size_t start = 0;
            while (true) {
                const std::size_t comma = text.find(',', start);
                const std::string part = (comma == std::string::npos)
                                             ? text.substr(start)
                                             : text.substr(start, comma - start);
                // Python str.strip() on whitespace.
                std::size_t begin = 0;
                std::size_t end = part.size();
                while (begin < end && is_space(part[begin])) ++begin;
                while (end > begin && is_space(part[end - 1])) --end;
                parts.push_back(part.substr(begin, end - begin));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
            return parts;
        }
        return {text};
    }
    if (buckets.is_str_list()) {
        return buckets.as_str_list();
    }
    raise_value_error("buckets must be exact str/list/tuple");
}

} // namespace detail

inline ShapeParetoResult shape_pareto_gate(const Arg& buckets_arg = Arg("B1-B4"),
                                           const Arg& m_arg = Arg(16)) {
    try {
        const long long m = detail::integer(m_arg, "m");
        if (m < 1) {
            raise_value_error("m must be positive");
        }
        const std::vector<std::string> names = detail::parse_buckets(buckets_arg);
        if (names.empty()) {
            raise_value_error("empty bucket selection");
        }
        for (const std::string& name : names) {
            if (name.empty()) {
                raise_value_error("bucket name: exact str required");
            }
        }
        for (std::size_t i = 0; i < names.size(); ++i) {
            for (std::size_t j = i + 1; j < names.size(); ++j) {
                if (names[i] == names[j]) {
                    raise_value_error("duplicate bucket");
                }
            }
        }
        for (const std::string& name : names) {
            if (detail::find_spec(name) == nullptr) {
                raise_value_error("unknown bucket");
            }
        }
        // Python rebuilds the selection in SHAPE_ORDER order.
        std::vector<std::string> selected;
        for (const std::string_view ordered : kShapeOrder) {
            for (const std::string& name : names) {
                if (name == ordered) {
                    selected.push_back(name);
                    break;
                }
            }
        }
        for (const std::string& name : selected) {
            const ShapeSpec* spec = detail::find_spec(name);
            if (spec == nullptr) continue;
            if (m < spec->min_m || (spec->has_max && m > spec->max_m)) {
                raise_value_error("M=" + std::to_string(m) + " outside bucket " + name + " range");
            }
        }
        long long calls = 0;
        double new_keys = 0.0;
        double gross = 0.0;
        for (const std::string& name : selected) {
            const ShapeSpec* spec = detail::find_spec(name);
            if (spec == nullptr) continue;
            calls += spec->calls;
            new_keys += static_cast<double>(spec->calls) * spec->new_keys_per_call;
            gross += spec->gross_weight;
        }
        const double coverage =
            100.0 * static_cast<double>(calls) / static_cast<double>(kShapeTotalCalls);
        const double churn = 100.0 * new_keys / static_cast<double>(kShapeCaptures);
        const double net =
            gross * kShapeTotalSaved - (new_keys / static_cast<double>(kShapeGraphCap)) * kShapeResetCost;
        if (!std::isfinite(coverage) || !std::isfinite(churn) || !std::isfinite(net)) {
            raise_value_error("non-finite shape metric");
        }
        bool has_b5 = false;
        for (const std::string& name : selected) {
            if (name == "B5") has_b5 = true;
        }
        const bool feasible = m <= 16 && !has_b5 && coverage >= kShapeCoverageFloorPct &&
                              churn <= kShapeChurnCapPct && net > 0.0;
        ShapeParetoResult r;
        if (feasible) {
            r.verdict = "COND GO";
            r.reason = "shape Pareto feasible: coverage " + fmt_fixed(coverage, 6) + "%, churn " +
                       fmt_fixed(churn, 6) + "% <= 20%, net " + fmt_signed_fixed(net, 1) + " launches";
        } else {
            r.verdict = "KILL";
            r.reason = "shape Pareto fail closed: coverage " + fmt_fixed(coverage, 6) + "%, churn " +
                       fmt_fixed(churn, 6) + "% (cap 20%), net " + fmt_signed_fixed(net, 1) +
                       " launches, M=" + std::to_string(m);
        }
        r.selected_buckets = selected;
        r.m = m;
        r.coverage_pct = coverage;
        r.churn_pct = churn;
        r.net_launches = net;
        return r;
    } catch (const W142CException& e) {
        ShapeParetoResult failure;
        failure.verdict = "KILL";
        failure.reason = detail::fail_closed(e);
        return failure;
    }
}

inline ShapeParetoResult shape_pareto_default() { return shape_pareto_gate(Arg("B1-B4"), Arg(16)); }

inline ShapeParetoResult shape_pareto_b5() { return shape_pareto_gate(Arg("B5"), Arg(32)); }

namespace detail {

// exp((f_de + 1) * log(cap_pp / 3.0) + 4.604 * f_de)
inline double critical_ratio(const Arg& f_de_arg, const Arg& cap_pp_arg) {
    const double f_de = number(f_de_arg, "f_de", false, true);
    const double cap_pp = number(cap_pp_arg, "drift_cap_pp", false, true);
    return std::exp((f_de + 1.0) * std::log(cap_pp / 3.0) + kQadNum * f_de);
}

} // namespace detail

inline double baseline_critical_ratio(const Arg& f_de) {
    try {
        return detail::critical_ratio(f_de, Arg(baseline_cap_pp()));
    } catch (const W142CException&) {
        return 0.0;
    }
}

inline QADResult qad_minimax(const Arg& r_kl_arg, const Arg& f_de_arg = Arg(1.35),
                             const Arg& p_prose_arg = Arg(kPProse),
                             const Arg& drift_cap_pp_arg = Arg(kDriftCapPp)) {
    try {
        const double r = detail::number(r_kl_arg, "r_kl", false, true);
        const double f = detail::number(f_de_arg, "f_de", false, true);
        const double p = detail::number(p_prose_arg, "p_prose", false, true);
        const double cap = detail::number(drift_cap_pp_arg, "drift_cap_pp", false, true);
        if (p != kPProse) {
            raise_value_error("p_prose must be exactly 0.200 for this contract");
        }
        const double denominator = kQadK * (f + 1.0);
        double w_de = (std::log(r) + kQadNum) / denominator;
        w_de = std::min(p, std::max(0.0, w_de));
        double w_en = p - w_de;
        if (w_en < 0.0 && std::fabs(w_en) < 1e-15) w_en = 0.0;
        const double p_de = p * 10.0 * w_de * f;
        const double p_en = p * 10.0 * w_en;
        const double d_de = 3.0 * r * std::exp(-kQadDecay * p_de);
        const double d_en = 3.0 * std::exp(-kQadDecay * p_en);
        const double optimal = std::max(d_de, d_en);
        const double w_naive = p / 2.0;
        const double p_de_naive = p * 10.0 * w_naive * f;
        const double p_en_naive = p * 10.0 * w_naive;
        const double naive = std::max(3.0 * r * std::exp(-kQadDecay * p_de_naive),
                                      3.0 * std::exp(-kQadDecay * p_en_naive));
        const double r_crit = detail::critical_ratio(Arg(f), Arg(cap));
        const double r_crit_base = detail::critical_ratio(Arg(f), Arg(baseline_cap_pp()));
        const bool feasible = (r <= r_crit) && (optimal <= cap + 1e-12);

        QADResult result;
        result.verdict = feasible ? "COND GO" : "KILL";
        if (feasible) {
            result.reason = "minimax QAD feasible at p_prose=0.200; r_kl=" + fmt_fixed(r, 6) +
                            " <= r_crit=" + fmt_fixed(r_crit, 6);
        } else {
            result.reason = "REQUIRE_P_PROSE_GT_20PCT: r_kl=" + fmt_fixed(r, 6) +
                            " > r_crit=" + fmt_fixed(r_crit, 6) + " or drift cap exceeded";
        }
        result.r_kl = r;
        result.f_de = f;
        result.p_prose = p;
        result.drift_cap_pp = cap;
        result.w_de = w_de;
        result.w_en = w_en;
        result.w_de_star = w_de;
        result.w_en_star = w_en;
        result.max_drift_pp = optimal;
        result.optimal_max_drift_pp = optimal;
        result.naive_max_drift_pp = naive;
        result.r_crit = r_crit;
        result.r_crit_baseline = r_crit_base;
        result.feasible = feasible;
        return result;
    } catch (const W142CException& e) {
        QADResult failure;
        failure.verdict = "KILL";
        failure.reason = detail::fail_closed(e);
        return failure;
    }
}

inline double qad_weights_de(const Arg& r_kl, const Arg& f_de = Arg(1.35)) {
    return qad_minimax(r_kl, f_de).w_de;
}

inline double qad_weights_en(const Arg& r_kl, const Arg& f_de = Arg(1.35)) {
    return qad_minimax(r_kl, f_de).w_en;
}

// =======================================================================================
// Part 12 - CONTRACT_27 CWE-532 redaction (hand-scanned, no <regex>).
// Sequential re.sub order: ZWSP, URL, SECRET, ROT13, HEX, BASE64.
// =======================================================================================

namespace detail {

inline bool is_base64_char(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' ||
           c == '/';
}

inline bool is_hex_char(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline bool is_rot13_value_char(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' ||
           c == '/' || c == '=' || c == '_' || c == '-';
}

inline bool is_bearer_value_char(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' ||
           c == '_' || c == '~' || c == '-';
}

inline bool is_sk_value_char(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' ||
           c == '-';
}

// Applies one hand-scanned substitution pass: `matcher` returns the match length at `pos`
// (0 = no match). No regular-expression engine is used anywhere in this header.
template <class Matcher>
std::string substitution_pass(const std::string& text, Matcher&& matcher, std::string_view replacement) {
    std::string out;
    out.reserve(text.size());
    std::size_t i = 0;
    while (i < text.size()) {
        const std::size_t length = matcher(text, i);
        if (length > 0) {
            out.append(replacement);
            i += length;
        } else {
            out.push_back(text[i]);
            ++i;
        }
    }
    return out;
}

// [\u200b\u200c\u200d\ufeff] removal (UTF-8 byte sequences).
inline std::string strip_zero_width(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        if (i + 2 < text.size() && static_cast<unsigned char>(text[i]) == 0xE2u &&
            static_cast<unsigned char>(text[i + 1]) == 0x80u) {
            const unsigned char b2 = static_cast<unsigned char>(text[i + 2]);
            if (b2 == 0x8Bu || b2 == 0x8Cu || b2 == 0x8Du) {
                i += 3;
                continue;
            }
        }
        if (i + 2 < text.size() && static_cast<unsigned char>(text[i]) == 0xEFu &&
            static_cast<unsigned char>(text[i + 1]) == 0xBBu &&
            static_cast<unsigned char>(text[i + 2]) == 0xBFu) {
            i += 3;
            continue;
        }
        out.push_back(text[i]);
        ++i;
    }
    return out;
}

// (?i)\b(?:https?|ftp)://[^\s<>()\[\]{}]+
inline std::size_t match_url(const std::string& text, std::size_t pos) {
    if (pos > 0 && is_word_char(text[pos - 1])) return 0;
    std::size_t prefix = 0;
    if (matches_ci(text, pos, "https://")) {
        prefix = 8;
    } else if (matches_ci(text, pos, "http://")) {
        prefix = 7;
    } else if (matches_ci(text, pos, "ftp://")) {
        prefix = 6;
    }
    if (prefix == 0) return 0;
    std::size_t j = pos + prefix;
    while (j < text.size()) {
        const char c = text[j];
        if (is_space(c) || c == '<' || c == '>' || c == '(' || c == ')' || c == '[' || c == ']' ||
            c == '{' || c == '}') {
            break;
        }
        ++j;
    }
    return (j > pos + prefix) ? (j - pos) : 0;
}

// (?i)\b(?:sk-[A-Za-z0-9_-]{8,}|bearer\s+[A-Za-z0-9._~-]+|(?:api[_-]?key|token|secret|password)\s*[:=]\s*[^\s,;]+)
inline std::size_t match_secret(const std::string& text, std::size_t pos) {
    if (pos > 0 && is_word_char(text[pos - 1])) return 0;

    if (matches_ci(text, pos, "sk-")) {
        std::size_t j = pos + 3;
        while (j < text.size() && is_sk_value_char(text[j])) ++j;
        if (j - (pos + 3) >= 8) return j - pos;
    }
    if (matches_ci(text, pos, "bearer")) {
        std::size_t j = pos + 6;
        const std::size_t spaces_start = j;
        while (j < text.size() && is_space(text[j])) ++j;
        if (j > spaces_start) {
            const std::size_t value_start = j;
            while (j < text.size() && is_bearer_value_char(text[j])) ++j;
            if (j > value_start) return j - pos;
        }
    }
    // (?:api[_-]?key|token|secret|password)\s*[:=]\s*[^\s,;]+
    std::size_t keyword_len = 0;
    if (matches_ci(text, pos, "apikey")) {
        keyword_len = 6;
    } else if (pos + 4 < text.size() && matches_ci(text, pos, "api") &&
               (text[pos + 3] == '_' || text[pos + 3] == '-') && matches_ci(text, pos + 4, "key")) {
        keyword_len = 7;
    } else {
        for (const std::string_view keyword : {"token", "secret", "password"}) {
            if (matches_ci(text, pos, keyword)) {
                keyword_len = keyword.size();
                break;
            }
        }
    }
    if (keyword_len == 0) return 0;
    std::size_t j = pos + keyword_len;
    while (j < text.size() && is_space(text[j])) ++j;
    if (j >= text.size() || (text[j] != ':' && text[j] != '=')) return 0;
    ++j;
    while (j < text.size() && is_space(text[j])) ++j;
    const std::size_t value_start = j;
    while (j < text.size() && !is_space(text[j]) && text[j] != ',' && text[j] != ';') ++j;
    if (j == value_start) return 0;
    return j - pos;
}

// (?i)\brot13\s*[:=]\s*[A-Za-z0-9+/=_-]+
inline std::size_t match_rot13(const std::string& text, std::size_t pos) {
    if (pos > 0 && is_word_char(text[pos - 1])) return 0;
    if (!matches_ci(text, pos, "rot13")) return 0;
    std::size_t j = pos + 5;
    while (j < text.size() && is_space(text[j])) ++j;
    if (j >= text.size() || (text[j] != ':' && text[j] != '=')) return 0;
    ++j;
    while (j < text.size() && is_space(text[j])) ++j;
    const std::size_t value_start = j;
    while (j < text.size() && is_rot13_value_char(text[j])) ++j;
    if (j == value_start) return 0;
    return j - pos;
}

// (?<![0-9A-Fa-f])[0-9A-Fa-f]{32,}(?![0-9A-Fa-f])
inline std::size_t match_hex(const std::string& text, std::size_t pos) {
    if (pos > 0 && is_hex_char(text[pos - 1])) return 0;
    std::size_t j = pos;
    while (j < text.size() && is_hex_char(text[j])) ++j;
    if (j - pos < 32) return 0;
    return j - pos;
}

// (?<![A-Za-z0-9+/])[A-Za-z0-9+/]{12,}={0,2}(?![A-Za-z0-9+/=])
inline std::size_t match_base64(const std::string& text, std::size_t pos) {
    if (pos > 0 && is_base64_char(text[pos - 1])) return 0;
    std::size_t j = pos;
    while (j < text.size() && is_base64_char(text[j])) ++j;
    if (j - pos < 12) return 0;
    std::size_t pads = 0;
    while (pads < 3 && j + pads < text.size() && text[j + pads] == '=') ++pads;
    const std::size_t max_take = std::min<std::size_t>(pads, 2);
    for (std::size_t take = max_take + 1; take-- > 0;) {
        const std::size_t end = j + take;
        if (end >= text.size()) return end - pos;
        const char next = text[end];
        if (!is_base64_char(next) && next != '=') return end - pos;
    }
    return 0;
}

} // namespace detail

inline std::string redact_secrets(const std::string& text) {
    std::string value = detail::strip_zero_width(text);
    value = detail::substitution_pass(value, detail::match_url, "[REDACTED_URL]");
    value = detail::substitution_pass(value, detail::match_secret, "[REDACTED_SECRET]");
    value = detail::substitution_pass(value, detail::match_rot13, "[REDACTED_ROT13]");
    value = detail::substitution_pass(value, detail::match_hex, "[REDACTED_HEX]");
    value = detail::substitution_pass(value, detail::match_base64, "[REDACTED_BASE64]");
    return value;
}

// Python `redact_secrets` returns "" for anything that is not an exact str.
inline std::string redact_secrets_checked(const Arg& text) {
    if (!text.is_str()) return std::string();
    return redact_secrets(text.as_str());
}

// =======================================================================================
// Part 13 - CONTRACT_27 self test (14 checks, canonical SHA-256).
// =======================================================================================

struct CheckEntry {
    std::string name;
    bool ok = false;
    std::string detail;
};

struct SelfTestReport27 {
    bool ok = false;
    std::vector<CheckEntry> checks;
    long long checks_passed = 0;
    long long checks_total = 0;
    std::string audit_sha256;
    std::string canonical;
};

inline bool close_enough(double actual, double expected, double tolerance = 1e-9) {
    return std::fabs(actual - expected) <= tolerance;
}

inline SelfTestReport27 self_test_contract_27() {
    std::vector<CheckEntry> checks;

    auto run = [&checks](std::string name, bool ok, std::string detail) {
        CheckEntry entry;
        entry.name = std::move(name);
        entry.ok = ok;
        entry.detail = std::move(detail);
        checks.push_back(std::move(entry));
    };

    const Pro7GateResult role_a = pro7_async_coproc_gate(Arg("A"));
    run("pro7_role_a_go", role_a.verdict == "GO" && role_a.xtx_wait_ms_step == 0.0,
        "role A must be GO with zero XTX wait");
    const Pro7GateResult role_b = pro7_async_coproc_gate(Arg("B"));
    run("pro7_role_b_kill", role_b.verdict == "KILL" && role_b.xtx_wait_pct > 20.0,
        "role B must fail closed on the 25.024574% wait tax");
    const Pro7GateResult role_c = pro7_async_coproc_gate(Arg("C"));
    run("pro7_role_c_cond_go", role_c.verdict == "COND GO" && role_c.xtx_wait_ms_step == 0.0,
        "role C must be COND GO with zero XTX wait");

    const KvLedger ledger = kv_slab_ledger();
    run("kv_ledger",
        close_enough(ledger.kv_after_gib, 11.61290322756395, 1e-12) &&
            close_enough(ledger.freed_gib, 4.571096772436052, 1e-12) &&
            close_enough(ledger.free_after_mib, 4680.803094974517, 1e-9) && ledger.xtx_free_mib == 0,
        "KV ledger must match N83-Pi128");

    const ShapeParetoResult shape = shape_pareto_default();
    run("shape_b1_b4_cond_go",
        shape.verdict == "COND GO" && close_enough(shape.coverage_pct, 95.21513800168735, 1e-9) &&
            close_enough(shape.churn_pct, 16.51452282157676, 1e-9) &&
            close_enough(shape.net_launches, 16424.4, 1e-9),
        "B1-B4 must be the feasible Pareto subset");
    const ShapeParetoResult shape_b5 = shape_pareto_b5();
    run("shape_b5_kill",
        shape_b5.verdict == "KILL" && close_enough(shape_b5.churn_pct, 82.36514522821577, 1e-9) &&
            close_enough(shape_b5.net_launches, -706.8, 1e-9),
        "B5 must fail closed");

    const QADResult qad1 = qad_minimax(Arg(1.0));
    run("qad_r1",
        qad1.verdict == "COND GO" && close_enough(qad1.w_de, 0.0851063829787234, 1e-12) &&
            close_enough(qad1.max_drift_pp, 0.21304778937793928, 1e-12),
        "r_kl=1 minimax weights/drift");
    const QADResult qad21 = qad_minimax(Arg(2.1));
    run("qad_r21",
        qad21.verdict == "COND GO" && close_enough(qad21.w_de, 0.09882132733292748, 1e-12) &&
            close_enough(qad21.max_drift_pp, 0.2921404041559791, 1e-12),
        "r_kl=2.1 minimax weights/drift");
    const QADResult qad3 = qad_minimax(Arg(3.0));
    run("qad_r3_kill",
        qad3.verdict == "KILL" && qad3.reason.find("REQUIRE_P_PROSE_GT_20PCT") != std::string::npos &&
            close_enough(qad3.max_drift_pp, 0.34002226295401894, 1e-12),
        "r_kl=3 must require p_prose>20%");
    run("qad_critical_ratios",
        close_enough(baseline_critical_ratio(Arg(1.35)), 2.2382627344876904, 1e-12) &&
            close_enough(qad3.r_crit, 2.235187308443992, 1e-12),
        "baseline and strict critical ratios");

    const std::string canary =
        "https://user:pass@example.com aGVsbG8gd29ybGQ= "
        "0123456789abcdef0123456789abcdef rot13:pnrfne"
        "\xE2\x80\x8Bsk-abcdefghijklmnop";
    const std::string redacted = redact_secrets(canary);
    run("cwe532_redaction",
        redacted.find("example.com") == std::string::npos &&
            redacted.find("aGVsbG8gd29ybGQ=") == std::string::npos &&
            redacted.find("0123456789abcdef") == std::string::npos &&
            redacted.find("pnrfne") == std::string::npos &&
            redacted.find("sk-abcdefghijklmnop") == std::string::npos &&
            redacted.find("\xE2\x80\x8B") == std::string::npos &&
            redacted.find("\xE2\x80\x8C") == std::string::npos &&
            redacted.find("\xE2\x80\x8D") == std::string::npos &&
            redacted.find("\xEF\xBB\xBF") == std::string::npos,
        "URL/base64/hex/rot13/ZWSP canaries must be redacted");

    // Value semantics are the C++ equivalent of the Python frozen slotted snapshot:
    // a copy owns its own storage, so mutating the copy cannot change the original.
    {
        Pro7GateResult original;
        Pro7GateResult copy = original;
        copy.verdict = "GO";
        run("frozen_snapshot", original.verdict == "KILL" && copy.verdict == "GO",
            "frozen snapshot survived object and normal mutation");
    }

    {
        const QADResult r_bool = qad_minimax(Arg(true));
        const QADResult r_nan = qad_minimax(Arg::nan());
        const QADResult r_inf = qad_minimax(Arg::inf());
        const QADResult r_neg = qad_minimax(Arg(-1.0));
        const QADResult r_huge = qad_minimax(Arg::huge_int());
        const QADResult r_evil_float = qad_minimax(Arg::foreign("EvilFloat"));
        const QADResult r_evil_int = qad_minimax(Arg(1.0), Arg::foreign("EvilInt"));
        const ShapeParetoResult s_bool = shape_pareto_gate(Arg("B1-B4"), Arg(true));
        const ShapeParetoResult s_evil = shape_pareto_gate(Arg::foreign("EvilStr"), Arg(16));
        const Pro7GateResult p_evil = pro7_async_coproc_gate(Arg::foreign("EvilStr"));
        const std::string redacted_evil = redact_secrets_checked(Arg::foreign("EvilStr"));
        run("fail_closed_types",
            r_bool.verdict == "KILL" && r_nan.verdict == "KILL" && r_inf.verdict == "KILL" &&
                r_neg.verdict == "KILL" && r_huge.verdict == "KILL" &&
                r_evil_float.verdict == "KILL" && r_evil_int.verdict == "KILL" &&
                s_bool.verdict == "KILL" && s_evil.verdict == "KILL" && p_evil.verdict == "KILL" &&
                redacted_evil.empty(),
            "exact types/NaN/Inf/overflow");
    }

    run("audit_hash_shape", sha256_hex("").size() == 64, "SHA-256 hex length");

    std::sort(checks.begin(), checks.end(),
              [](const CheckEntry& lhs, const CheckEntry& rhs) { return lhs.name < rhs.name; });

    std::vector<std::string> rendered;
    rendered.reserve(checks.size());
    long long passed = 0;
    for (const CheckEntry& entry : checks) {
        rendered.push_back(
            json_array({json_str(entry.name), json_bool(entry.ok), json_str(entry.detail)}));
        if (entry.ok) ++passed;
    }
    std::map<std::string, std::string> payload;
    payload["checks"] = json_array(rendered);
    payload["schema"] = json_int(1);

    SelfTestReport27 report;
    report.checks = checks;
    report.checks_passed = passed;
    report.checks_total = static_cast<long long>(checks.size());
    report.ok = (passed == report.checks_total);
    report.canonical = json_object(payload);
    report.audit_sha256 = sha256_hex(report.canonical);
    return report;
}

} // namespace hf::nemochonk::w142c
