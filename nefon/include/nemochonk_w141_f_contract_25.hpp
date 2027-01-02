#pragma once

// Wave-141-F / CONTRACT_25:
//   N83-Pi129 Wave-140 joint roofline + Top-62 MALL lock + ST06 Policy A/B/C + Lean W*.
//
// Header-only C++20 1:1 port of the Python reference
//   nemochonk_torch/core_v8_w140_joint_roofline_and_top62_lock.py
// (canonical self_test audit_sha256 =
//  1e95a8f0743c27216220806109c39c87b5c1c09dce08b1d5ef726adbb5304020, 51 checks).
//
// Foundations only: CPU-only, no torch/numpy/HTTP/Modal/GPU, no <regex>, no external
// dependency, default-OFF behind NEFON_W141_CONTRACT_25_GUARD. Every gate fails closed:
// invalid input can never produce GO.

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w141f {

// ---------------------------------------------------------------------------------------
// Public constants (verbatim from the Python reference).
// ---------------------------------------------------------------------------------------

// Wave-140 launch/roofline anchors [N83-Inv20].
inline constexpr int kLaunchesPerStep = 898;
inline constexpr double kGridMaxUs = 18.0;
inline constexpr double kLRem8334 = 833.4;
inline constexpr double kLRem8337 = 833.7;
inline constexpr double kLRem = kLRem8334 / static_cast<double>(kLaunchesPerStep);
inline constexpr double kCrossover200Us = 46.77;
inline constexpr double kCrossover170Us = 52.55;
inline constexpr double kCrossover220Us = 74.91;
inline constexpr double kPeakAgg50K = 183.00;
inline constexpr double kPeakAgg104K = 155.27;
inline constexpr double kL1RequiredAgg = 170.0;

// FP8/Delta-KV floor [N81-Pi124].
inline constexpr double kFp8BaseFreeMib = 22.5;
inline constexpr double kFp8SaveMib = 90.5625;
inline constexpr double kFp8FloorMib = 24.0;
inline constexpr double kFp8RawK32Mib = 20.5;
inline constexpr double kFp8RawK64Mib = 41.0;
inline constexpr double kFp8RawK128Mib = 82.0;
inline constexpr double kGraphMibPerSg = 40.0;
inline constexpr double kFp8FreeK32Mib = 92.5625;
inline constexpr double kThinkBiasBeta = 0.05;
inline constexpr double kThinkBiasE2ePct = 0.082344706;
inline constexpr double kThinkBiasE2eLimitPct = 0.5;
inline constexpr double kThinkBiasByteLiftPp = 0.0;

// 3.443B Top-62/63 MALL lock [N83-Inv20].
inline constexpr long long kMallCapB = 100663296;
inline constexpr long long kTop62Bytes = 98724336;
inline constexpr long long kTop63Bytes = 100316664;
inline constexpr long long kTop64Bytes = 101908992;
inline constexpr long long kTop62SlackB = 1938960;
inline constexpr long long kTop63SlackB = 346632;
inline constexpr long long kTop64OverB = 1245696;
inline constexpr double kTop63HitDeltaPp = 0.415309;
inline constexpr double kTop63AggTokS = 0.0681;
inline constexpr double kTop63StepPct = 0.0395;
inline constexpr double kTop63FlipThresholdPct = 0.1551;

// ST06 policy anchors [N83-Inv20].
inline constexpr double kSt06SpotUsd = 18.20;
inline constexpr double kSt06MtbfCrossoverS = 329.03;
inline constexpr double kSt06ATokens3hM = 144.59;
inline constexpr double kSt06BComputeDStar = 0.7500;
inline constexpr double kSt06BCacheDStar3h = 0.8536;
inline constexpr double kSt06BCacheDStarWin = 0.90;
inline constexpr int kSt06KMax = 64;
inline constexpr double kSt06K128Gb = 111.91;
inline constexpr double kSt06CapacityGb = 112.0;

// Parallel bare-Lean CPU worker anchors [N81-Pi124].
inline constexpr double kLeanTGenS = 3.125;
inline constexpr double kLeanTLeanS = 0.223528;
inline constexpr double kLeanDenominator = kLeanTGenS + kLeanTLeanS;
inline constexpr double kLeanGpuReference = 0.39;
inline constexpr int kLeanWStar = 2;
inline constexpr int kLeanMaxW = 16;
inline constexpr double kLeanRssW1Mib = 373.018156;
inline constexpr double kLeanRssStepMib = 373.0;
inline constexpr double kLeanRssW16Mib = 5968.018156;
inline constexpr int kLeanRssCapMib = 8192;
inline constexpr double kNightmixWLeanOld = 0.20;
inline constexpr double kNightmixWLeanNew = 0.35;
inline constexpr double kNightmixEtaLeanToCode = 1.607142857;
inline constexpr double kNightmixEtaLimit = 0.80;

// CWE-532 canary: never log or commit a real secret.
inline constexpr std::string_view kSecretCanary = "N83-PI129-SECRET-CANARY";
inline constexpr long long kMaxInt = (1LL << 62) - 1 + (1LL << 62); // (1<<63)-1
inline constexpr std::string_view kModuleVersion = "N83-PI129";

// ---------------------------------------------------------------------------------------
// Fail-closed decision + exception types.
// ---------------------------------------------------------------------------------------

enum class Decision { Go, Kill, CondGo };

inline std::string_view decision_str(Decision d) {
    switch (d) {
        case Decision::Go:     return "GO";
        case Decision::Kill:   return "KILL";
        case Decision::CondGo: return "COND GO";
    }
    return "KILL";
}

enum class ErrorCode {
    InvalidInput,
    TypeMismatch,
    RangeViolation,
    Overflow,
    Recursion,
    ContractViolation,
};

inline std::string_view error_code_str(ErrorCode c) {
    switch (c) {
        case ErrorCode::InvalidInput:      return "INVALID_INPUT";
        case ErrorCode::TypeMismatch:      return "TYPE_MISMATCH";
        case ErrorCode::RangeViolation:    return "RANGE_VIOLATION";
        case ErrorCode::Overflow:          return "OVERFLOW";
        case ErrorCode::Recursion:         return "RECURSION";
        case ErrorCode::ContractViolation: return "CONTRACT_VIOLATION";
    }
    return "INVALID_INPUT";
}

// Mirrors a Python exception: the reference turns TypeError/ValueError/OverflowError/
// RecursionError into a KILL with detail "<TypeName>: <message>", so the Python type name
// is carried verbatim.
class W141FException : public std::exception {
public:
    W141FException(std::string py_type, ErrorCode code, std::string message)
        : py_type_(std::move(py_type)), code_(code), message_(std::move(message)) {}

    const char* what() const noexcept override { return message_.c_str(); }
    const std::string& py_type() const noexcept { return py_type_; }
    ErrorCode code() const noexcept { return code_; }
    const std::string& message() const noexcept { return message_; }

private:
    std::string py_type_;
    ErrorCode code_;
    std::string message_;
};

[[noreturn]] inline void raise_type_error(std::string message) {
    throw W141FException("TypeError", ErrorCode::TypeMismatch, std::move(message));
}

[[noreturn]] inline void raise_value_error(std::string message) {
    throw W141FException("ValueError", ErrorCode::RangeViolation, std::move(message));
}

[[noreturn]] inline void raise_overflow_error(std::string message) {
    throw W141FException("OverflowError", ErrorCode::Overflow, std::move(message));
}

[[noreturn]] inline void raise_recursion_error(std::string message) {
    throw W141FException("RecursionError", ErrorCode::Recursion, std::move(message));
}

// ---------------------------------------------------------------------------------------
// GateResult: immutable, validated, all()/ok() mirror the Python properties.
// ---------------------------------------------------------------------------------------

struct GateResult {
    Decision decision = Decision::Kill;
    std::string code;
    std::string detail;

    bool ok() const { return decision == Decision::Go; }
    bool allowed() const { return decision == Decision::Go || decision == Decision::CondGo; }
    std::string_view decision_name() const { return decision_str(decision); }
};

// Python GateResult.__post_init__: decision in {GO, KILL, COND GO}, code non-empty.
inline GateResult make_gate_result(Decision decision, std::string code, std::string detail = {}) {
    if (code.empty()) {
        throw W141FException("ValueError", ErrorCode::ContractViolation,
                             "code must be a non-empty string");
    }
    GateResult r;
    r.decision = decision;
    r.code = std::move(code);
    r.detail = std::move(detail);
    return r;
}

// ---------------------------------------------------------------------------------------
// Typed input: reproduces the Python "exact type" fuzz contract (bool is not int, int
// subclasses are foreign, 10**400 overflows float()).
// ---------------------------------------------------------------------------------------

class Arg {
public:
    enum class Kind { Int, Float, Bool, Foreign };

    Arg() = default;

    Arg(bool v) : kind_(Kind::Bool), b_(v) {}

    template <class T, std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>, int> = 0>
    Arg(T v) : kind_(Kind::Int), i_(static_cast<long long>(v)) {}

    template <class T, std::enable_if_t<std::is_floating_point_v<T>, int> = 0>
    Arg(T v) : kind_(Kind::Float), d_(static_cast<double>(v)) {}

    static Arg of_int(long long v) { return Arg(v); }
    static Arg of_float(double v) { return Arg(v); }
    static Arg of_bool(bool v) { return Arg(v); }
    static Arg nan() { return Arg(std::nan("")); }
    static Arg inf() { return Arg(std::numeric_limits<double>::infinity()); }
    // 10**400: an exact Python int that float() cannot represent.
    static Arg huge_int() {
        Arg a;
        a.kind_ = Kind::Int;
        a.i_ = kMaxInt;
        a.int_overflows_double_ = true;
        return a;
    }
    // Any non-int/float/bool Python object, including int subclasses.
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
    long long as_int() const { return i_; }
    double as_float() const { return d_; }
    bool as_bool() const { return b_; }
    bool int_overflows_double() const { return int_overflows_double_; }

    // Python type(value).__name__
    std::string type_name() const {
        switch (kind_) {
            case Kind::Int:     return "int";
            case Kind::Float:   return "float";
            case Kind::Bool:    return "bool";
            case Kind::Foreign: return type_label_;
        }
        return "object";
    }

private:
    Kind kind_ = Kind::Int;
    long long i_ = 0;
    double d_ = 0.0;
    bool b_ = false;
    bool int_overflows_double_ = false;
    std::string type_label_;
};

inline std::string validate_int(const Arg& value, std::string_view name = "value") {
    if (!value.is_int()) {
        raise_type_error(std::string(name) + " must be exact int, got " + value.type_name());
    }
    if (value.int_overflows_double() || value.as_int() < 0 || value.as_int() > kMaxInt) {
        raise_value_error(std::string(name) + " outside [0, " + std::to_string(kMaxInt) + "]");
    }
    return std::to_string(value.as_int());
}

inline long long validate_int_value(const Arg& value, std::string_view name = "value") {
    (void)validate_int(value, name);
    return value.as_int();
}

inline double validate_float(const Arg& value, std::string_view name = "value", bool positive = false) {
    if (value.is_bool() || value.kind() == Arg::Kind::Foreign) {
        raise_type_error(std::string(name) + " must be exact int or float, got " + value.type_name());
    }
    if (value.is_int() && value.int_overflows_double()) {
        raise_value_error(std::string(name) + " is not representable as finite float");
    }
    const double number = value.is_int() ? static_cast<double>(value.as_int()) : value.as_float();
    if (!std::isfinite(number)) {
        raise_value_error(std::string(name) + " must be finite");
    }
    if (positive) {
        if (number <= 0.0) raise_value_error(std::string(name) + " must be positive");
    } else if (number < 0.0) {
        raise_value_error(std::string(name) + " must be non-negative");
    }
    return number;
}

inline bool validate_bool(const Arg& value, std::string_view name = "value") {
    if (!value.is_bool()) {
        raise_type_error(std::string(name) + " must be exact bool, got " + value.type_name());
    }
    return value.as_bool();
}

// Python `_gate_from_call`: validation/overflow/recursion failures become KILL, never GO.
template <class Fn>
GateResult gate_from_call(Fn&& fn) {
    try {
        return fn();
    } catch (const W141FException& e) {
        return GateResult{Decision::Kill, "INVALID_INPUT", e.py_type() + ": " + e.message()};
    } catch (const std::exception& e) {
        return GateResult{Decision::Kill, "INVALID_INPUT", std::string("Exception: ") + e.what()};
    }
}

// ---------------------------------------------------------------------------------------
// Detail formatting helpers (mirror Python f-string format specs).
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

inline std::string fmt_int(long long value) { return std::to_string(value); }

// Shortest round-trip float text, i.e. Python's str(float) for the diagnostics that use it.
inline std::string fmt_repr(double value) {
    if (std::isnan(value)) return "nan";
    if (std::isinf(value)) return value < 0.0 ? "-inf" : "inf";
    char buf[64];
    const std::to_chars_result res = std::to_chars(buf, buf + sizeof(buf), value);
    if (res.ec == std::errc()) return std::string(buf, res.ptr);
    return fmt_fixed(value, 6);
}

// ---------------------------------------------------------------------------------------
// Gate 1: Wave-140 roofline claims. L1 Delta-KV and TVD=0 are mandatory above 170 agg.
// ---------------------------------------------------------------------------------------

inline GateResult roofline_gate(const Arg& agg, const Arg& has_l1_delta_kv, const Arg& tvd_zero = true) {
    return gate_from_call([&]() -> GateResult {
        const double value = validate_float(agg, "agg");
        const bool has_l1 = validate_bool(has_l1_delta_kv, "has_l1_delta_kv");
        const bool tvd_zero_value = validate_bool(tvd_zero, "tvd_zero");
        if (value >= kL1RequiredAgg && !has_l1) {
            return make_gate_result(Decision::Kill, "L1_DELTA_KV_REQUIRED",
                                    "agg=" + fmt_fixed(value, 2) + " >= " +
                                        fmt_fixed(kL1RequiredAgg, 2) + "; L1 Delta-KV required");
        }
        if (value >= kL1RequiredAgg && !tvd_zero_value) {
            return make_gate_result(Decision::Kill, "TVD_NOT_ZERO",
                                    "L1 Delta-KV claim requires TVD=0");
        }
        return make_gate_result(Decision::Go, "ROOFLINE_CLAIM_ALLOWED", "agg=" + fmt_fixed(value, 2));
    });
}

// A crossover above the 18 us grid is not reachable -> KILL for grid claims.
inline GateResult launch_crossover_gate(const Arg& t_us) {
    return gate_from_call([&]() -> GateResult {
        const double value = validate_float(t_us, "t_us", true);
        if (value > kGridMaxUs) {
            return make_gate_result(Decision::Kill, "CROSSOVER_ABOVE_GRID",
                                    "t*=" + fmt_fixed(value, 2) + " us > grid max " +
                                        fmt_fixed(kGridMaxUs, 2) + " us");
        }
        return make_gate_result(Decision::Go, "CROSSOVER_ON_GRID", "t*=" + fmt_fixed(value, 2) + " us");
    });
}

inline GateResult l1_delta_kv_gate(const Arg& has_l1_delta_kv, const Arg& tvd_zero = true) {
    return gate_from_call([&]() -> GateResult {
        const bool has_l1 = validate_bool(has_l1_delta_kv, "has_l1_delta_kv");
        const bool tvd_zero_value = validate_bool(tvd_zero, "tvd_zero");
        if (!has_l1) {
            return make_gate_result(Decision::Kill, "L1_DELTA_KV_REQUIRED",
                                    "L1 Delta-KV is mandatory");
        }
        if (!tvd_zero_value) {
            return make_gate_result(Decision::Kill, "TVD_NOT_ZERO", "Delta-KV claim requires TVD=0");
        }
        return make_gate_result(Decision::Go, "L1_DELTA_KV_READY", "L1 Delta-KV, TVD=0");
    });
}

// Free MiB after FP8 release; graph_sg adds 40 MiB per graph slot.
inline double fp8_free_mib(const Arg& raw_mib, const Arg& graph_sg = 0) {
    const double raw = validate_float(raw_mib, "raw_mib");
    const long long sg = validate_int_value(graph_sg, "graph_sg");
    const double free_mib = kFp8BaseFreeMib + kFp8SaveMib - raw + kGraphMibPerSg * static_cast<double>(sg);
    if (!std::isfinite(free_mib)) {
        raise_value_error("free MiB overflow");
    }
    return free_mib;
}

// 24 MiB floor gate; K_idx=32 + FP8 gives exactly 92.5625 MiB free.
inline GateResult fp8_floor_gate(const Arg& k_idx, const Arg& fp8,
                                 const Arg& raw_mib = kFp8RawK32Mib,
                                 const Arg& graph_sg = 0) {
    return gate_from_call([&]() -> GateResult {
        const long long k = validate_int_value(k_idx, "k_idx");
        if (k != 32 && k != 64 && k != 128) {
            return make_gate_result(Decision::Kill, "UNSUPPORTED_K_IDX",
                                    "k_idx=" + fmt_int(k) + " not in 32/64/128");
        }
        const bool use_fp8 = validate_bool(fp8, "fp8");
        if (!use_fp8) {
            return make_gate_result(Decision::Kill, "FP8_RELEASE_REQUIRED",
                                    "without FP8 release the floor fails");
        }
        const double free_mib = fp8_free_mib(raw_mib, graph_sg);
        if (free_mib < kFp8FloorMib) {
            return make_gate_result(Decision::Kill, "FP8_FLOOR",
                                    "free=" + fmt_fixed(free_mib, 4) + " MiB < " +
                                        fmt_fixed(kFp8FloorMib, 1) + " MiB");
        }
        return make_gate_result(Decision::Go, "FP8_FLOOR_PASS",
                                "k_idx=" + fmt_int(k) + ", free=" + fmt_fixed(free_mib, 4) + " MiB");
    });
}

// Pinned beta=0.05 think-bias is KILL below the 0.5 % E2E threshold.
inline GateResult think_bias_gate(const Arg& beta, const Arg& e2e_pct,
                                  const Arg& byte_lift_pp = kThinkBiasByteLiftPp) {
    return gate_from_call([&]() -> GateResult {
        const double b = validate_float(beta, "beta");
        const double e2e = validate_float(e2e_pct, "e2e_pct");
        const double byte_lift = validate_float(byte_lift_pp, "byte_lift_pp");
        if (b == 0.0) {
            return make_gate_result(Decision::Go, "NO_THINK_BIAS",
                                    "beta=0, e2e=" + fmt_fixed(e2e, 6) + " %");
        }
        if (b != kThinkBiasBeta) {
            return make_gate_result(Decision::Kill, "UNPINNED_THINK_BIAS",
                                    "beta=" + fmt_repr(b) + " is not pinned 0.05");
        }
        if (e2e < kThinkBiasE2eLimitPct) {
            return make_gate_result(Decision::Kill, "THINK_BIAS_E2E_TOO_SMALL",
                                    "e2e=" + fmt_fixed(e2e, 6) + " % < " +
                                        fmt_fixed(kThinkBiasE2eLimitPct, 1) + " %; byte lift=" +
                                        fmt_fixed(byte_lift, 6) + " pp");
        }
        return make_gate_result(Decision::Go, "THINK_BIAS_E2E_PASS",
                                "e2e=" + fmt_fixed(e2e, 6) + " %");
    });
}

// ---------------------------------------------------------------------------------------
// Gate 2: Top-62 MALL lock. Top-63 slack loss and pin_k >= 64 fail closed.
// ---------------------------------------------------------------------------------------

inline GateResult top62_lock_gate(const Arg& pin_k) {
    return gate_from_call([&]() -> GateResult {
        const long long k = validate_int_value(pin_k, "pin_k");
        if (k == 62) {
            return make_gate_result(Decision::Go, "TOP62_LOCKED",
                                    "Top-62=" + fmt_int(kTop62Bytes) + " B, slack=" +
                                        fmt_int(kTop62SlackB) + " B");
        }
        if (k == 63) {
            return make_gate_result(Decision::Kill, "TOP63_SLACK_LOSS",
                                    "Top-63=" + fmt_int(kTop63Bytes) + " B, slack=" +
                                        fmt_int(kTop63SlackB) + " B (-82.12 %)");
        }
        if (k >= 64) {
            return make_gate_result(Decision::Kill, "MALL_CAP_EXCEEDED",
                                    "pin_k=" + fmt_int(k) + " exceeds 96 MiB cap " +
                                        fmt_int(kMallCapB) + " B");
        }
        return make_gate_result(Decision::Kill, "TOP62_REQUIRED",
                                "pin_k=" + fmt_int(k) + " < 62");
    });
}

// Top-63 flip needs measured wire counters and the 346,632 B slack floor.
inline GateResult top63_flip_gate(const Arg& conflict_pct, const Arg& wire_measured,
                                  const Arg& slack_floor_b = kTop63SlackB) {
    return gate_from_call([&]() -> GateResult {
        const double conflict = validate_float(conflict_pct, "conflict_pct");
        const bool measured = validate_bool(wire_measured, "wire_measured");
        const long long floor = validate_int_value(slack_floor_b, "slack_floor_b");
        if (!measured) {
            return make_gate_result(Decision::Kill, "WIRE_COUNTERS_MISSING",
                                    "no measured non-MoE conflict increase");
        }
        if (floor < kTop63SlackB) {
            return make_gate_result(Decision::Kill, "SLACK_FLOOR_TOO_SMALL",
                                    "slack floor " + fmt_int(floor) + " < " + fmt_int(kTop63SlackB));
        }
        if (conflict < kTop63FlipThresholdPct) {
            return make_gate_result(Decision::Go, "TOP63_FLIP_ALLOWED",
                                    "conflict=" + fmt_fixed(conflict, 4) + " % < 0.1551 %");
        }
        return make_gate_result(Decision::Kill, "CONFLICT_TOO_HIGH",
                                "conflict=" + fmt_fixed(conflict, 4) + " % >= 0.1551 %");
    });
}

// ---------------------------------------------------------------------------------------
// Gate 3: ST06 Policy A/B/C.
// ---------------------------------------------------------------------------------------

// Exact ST06 two-pass law 4E/(1+3E).
inline double st06_speedup(const Arg& e) {
    const long long e_value = validate_int_value(e, "e");
    if (e_value < 1) raise_value_error("e must be >= 1");
    return (4.0 * static_cast<double>(e_value)) / (1.0 + 3.0 * static_cast<double>(e_value));
}

// Per-config parity break-even H*(E) = (4E-1)/(3E).
inline double st06_h_star(const Arg& e) {
    const long long e_value = validate_int_value(e, "e");
    if (e_value < 1) raise_value_error("e must be >= 1");
    return (4.0 * static_cast<double>(e_value) - 1.0) / (3.0 * static_cast<double>(e_value));
}

// Online one-pass spot is GO only above the 329.03 s MTBF crossover.
inline GateResult st06_policy_a_gate(const Arg& mtbf_s) {
    return gate_from_call([&]() -> GateResult {
        const double mtbf = validate_float(mtbf_s, "mtbf_s", true);
        if (mtbf > kSt06MtbfCrossoverS) {
            return make_gate_result(Decision::Go, "ST06_A_GO",
                                    "MTBF=" + fmt_fixed(mtbf, 2) +
                                        " s > 329.03 s; 144.59M tok @3h");
        }
        return make_gate_result(Decision::Kill, "ST06_A_BELOW_CROSSOVER",
                                "MTBF=" + fmt_fixed(mtbf, 2) + " s <= 329.03 s");
    });
}

// E=2 sparse-K policy B; E=1 is KILL and K>64 is not allowed.
inline GateResult st06_policy_b_gate(const Arg& e, const Arg& k, const Arg& decay_epoch2,
                                     const Arg& tail_bucket = true) {
    return gate_from_call([&]() -> GateResult {
        const long long e_value = validate_int_value(e, "e");
        const long long k_value = validate_int_value(k, "k");
        const double decay = validate_float(decay_epoch2, "decay_epoch2");
        const bool tail = validate_bool(tail_bucket, "tail_bucket");
        if (e_value == 1) {
            return make_gate_result(Decision::Kill, "E1_TWO_PASS_KILL",
                                    "E=1 speedup is exactly 1.000000");
        }
        if (e_value != 2) {
            return make_gate_result(Decision::Kill, "POLICY_B_REQUIRES_E2",
                                    "Policy B is E=2 only; use Policy C for E>=3");
        }
        if (k_value > kSt06KMax) {
            if (k_value >= 128) {
                return make_gate_result(Decision::Kill, "K_CAPACITY",
                                        "K=" + fmt_int(k_value) + " needs 111.91/112 GB; cap is 112 GB");
            }
            return make_gate_result(Decision::Kill, "K_TOO_LARGE",
                                    "K=" + fmt_int(k_value) + " > 64");
        }
        if (k_value == 0) {
            return make_gate_result(Decision::Kill, "K_ZERO", "K must be positive");
        }
        if (!tail) {
            return make_gate_result(Decision::Kill, "TAIL_BUCKET_REQUIRED",
                                    "sparse-K requires the tail bucket");
        }
        if (decay > 1.0) {
            return make_gate_result(Decision::Kill, "DECAY_RANGE", "decay_epoch2 must be <= 1");
        }
        if (decay < kSt06BCacheDStar3h) {
            return make_gate_result(Decision::Kill, "CACHE_LOSS_CHOOSE_A",
                                    "decay=" + fmt_fixed(decay, 4) + " < 0.8536; choose Policy A");
        }
        if (decay >= kSt06BCacheDStarWin) {
            return make_gate_result(Decision::CondGo, "ST06_B_COND_GO",
                                    "decay=" + fmt_fixed(decay, 4) + " >= 0.90; E=2, K=" +
                                        fmt_int(k_value) + ", tail bucket");
        }
        return make_gate_result(Decision::Kill, "CACHE_LOSS_UNPROVEN",
                                "decay=" + fmt_fixed(decay, 4) +
                                    " in unproven middle band [0.8536, 0.90)");
    });
}

// Policy C is a sweep only for E>=3 and H>=2.
inline GateResult st06_policy_c_gate(const Arg& e, const Arg& h = 2) {
    return gate_from_call([&]() -> GateResult {
        const long long e_value = validate_int_value(e, "e");
        const long long h_value = validate_int_value(h, "h");
        if (e_value < 3) {
            return make_gate_result(Decision::Kill, "POLICY_C_REQUIRES_E3",
                                    "Policy C requires E>=3");
        }
        if (h_value < 2) {
            return make_gate_result(Decision::Kill, "NOT_A_SWEEP", "Policy C sweep requires H>=2");
        }
        return make_gate_result(Decision::Go, "ST06_C_GO",
                                "E=" + fmt_int(e_value) + ", H=" + fmt_int(h_value) + ", H*=" +
                                    fmt_fixed(st06_h_star(e_value), 6) + ", speedup=" +
                                    fmt_fixed(st06_speedup(e_value), 6));
    });
}

// ---------------------------------------------------------------------------------------
// Gate 4: parallel bare-Lean CPU workers (W*).
// ---------------------------------------------------------------------------------------

// Pairs/s for W bare-Lean workers (N81-Pi124 ideal model).
inline double lean_rate(const Arg& w) {
    const long long w_value = validate_int_value(w, "w");
    if (w_value < 1) raise_value_error("w must be >= 1");
    return static_cast<double>(w_value) / kLeanDenominator;
}

// Conservative mission RSS model; W=16 is 5,968.018156 MiB.
inline double lean_rss_mib(const Arg& w) {
    const long long w_value = validate_int_value(w, "w");
    if (w_value < 1) raise_value_error("w must be >= 1");
    const double rss = kLeanRssW1Mib + static_cast<double>(w_value - 1) * kLeanRssStepMib;
    if (!std::isfinite(rss)) raise_value_error("RSS overflow");
    return rss;
}

// W=2 is optimal; W=1 is slower than the GPU and W>16 exceeds policy.
inline GateResult lean_worker_gate(const Arg& w) {
    return gate_from_call([&]() -> GateResult {
        const long long w_value = validate_int_value(w, "w");
        if (w_value < 1 || w_value > kLeanMaxW) {
            return make_gate_result(Decision::Kill, "LEAN_W_RANGE",
                                    "W=" + fmt_int(w_value) + " outside 1..16");
        }
        const double rate = lean_rate(w_value);
        const double rss = lean_rss_mib(w_value);
        if (w_value == 1 || rate <= kLeanGpuReference) {
            return make_gate_result(Decision::Kill, "LEAN_W1_SLOW",
                                    "W=1 rate=" + fmt_fixed(rate, 6) + " <= 0.39 pairs/s");
        }
        if (rss >= static_cast<double>(kLeanRssCapMib)) {
            return make_gate_result(Decision::Kill, "LEAN_RSS_CAP",
                                    "RSS=" + fmt_fixed(rss, 6) + " MiB >= 8192 MiB");
        }
        return make_gate_result(Decision::Go, "LEAN_WORKER_GO",
                                "W=" + fmt_int(w_value) + ", rate=" + fmt_fixed(rate, 6) +
                                    " pairs/s, RSS=" + fmt_fixed(rss, 6) + " MiB");
    });
}

// ---------------------------------------------------------------------------------------
// Gate 5: NightMix lean<->code mix ratio (pinned 0.20 -> 0.35 is KILL).
// ---------------------------------------------------------------------------------------

inline GateResult nightmix_eta_gate(const Arg& eta_lean_to_code) {
    return gate_from_call([&]() -> GateResult {
        const double eta = validate_float(eta_lean_to_code, "eta_lean_to_code");
        if (eta < kNightmixEtaLimit) {
            return make_gate_result(Decision::Go, "NIGHTMIX_ETA_OK",
                                    "eta=" + fmt_fixed(eta, 6) + " < 0.80");
        }
        return make_gate_result(Decision::Kill, "NIGHTMIX_ETA_KILL",
                                "eta=" + fmt_fixed(eta, 6) + " >= 0.80; no proven improvement");
    });
}

inline GateResult nightmix_gate(const Arg& w_lean_old, const Arg& w_lean_new,
                                const Arg& eta_lean_to_code = kNightmixEtaLeanToCode) {
    return gate_from_call([&]() -> GateResult {
        const double old_w = validate_float(w_lean_old, "w_lean_old");
        const double new_w = validate_float(w_lean_new, "w_lean_new");
        if (old_w > 1.0 || new_w > 1.0 || new_w <= old_w) {
            return make_gate_result(Decision::Kill, "NIGHTMIX_TRANSITION",
                                    "require 0 <= old < new <= 1");
        }
        const GateResult eta_result = nightmix_eta_gate(eta_lean_to_code);
        if (eta_result.decision != Decision::Go) {
            return eta_result;
        }
        return make_gate_result(Decision::Go, "NIGHTMIX_TRANSITION_OK",
                                fmt_fixed(old_w, 2) + " -> " + fmt_fixed(new_w, 2));
    });
}

// ---------------------------------------------------------------------------------------
// CWE-532 redaction (no <regex>: hand-rolled equivalent of the two reference patterns).
// ---------------------------------------------------------------------------------------

namespace detail {

inline bool is_word_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

inline char ascii_lower(char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; }

// Python `\b` at position p.
inline bool word_boundary(std::string_view s, std::size_t p) {
    const bool prev = p > 0 && is_word_char(s[p - 1]);
    const bool cur = p < s.size() && is_word_char(s[p]);
    return prev != cur;
}

// Python `\s` (ASCII plus the C0 separators CPython's Py_UNICODE_ISSPACE accepts).
inline bool is_space_char(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' ||
           (c >= '\x1c' && c <= '\x1f');
}

inline bool is_token_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-';
}

inline bool is_plain_alnum(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

// `[^"'\s,}]+` at start, greedy; returns end or npos.
inline std::size_t scan_value_class(std::string_view s, std::size_t start) {
    std::size_t i = start;
    while (i < s.size()) {
        const char c = s[i];
        if (c == '"' || c == '\'' || c == ',' || c == '}' || is_space_char(c)) break;
        ++i;
    }
    return i > start ? i : std::string_view::npos;
}

// Keyword alternation `api[_-]?key|token|secret|password|authorization`, case-insensitive.
// Returns the matched length at pos (0 if none).
inline std::size_t match_keyword(std::string_view s, std::size_t pos) {
    auto at = [&](std::size_t off) -> char {
        return pos + off < s.size() ? ascii_lower(s[pos + off]) : '\0';
    };
    static constexpr std::string_view kApiPrefix = "api";
    (void)kApiPrefix;
    if (at(0) == 'a' && at(1) == 'p' && at(2) == 'i') {
        std::size_t off = 3;
        if (at(off) == '_' || at(off) == '-') ++off;
        if (at(off) == 'k' && at(off + 1) == 'e' && at(off + 2) == 'y') return off + 3;
    }
    if (at(0) == 't' && at(1) == 'o' && at(2) == 'k' && at(3) == 'e' && at(4) == 'n') return 5;
    if (at(0) == 's' && at(1) == 'e' && at(2) == 'c' && at(3) == 'r' && at(4) == 'e' && at(5) == 't') return 6;
    if (at(0) == 'p' && at(1) == 'a' && at(2) == 's' && at(3) == 's' && at(4) == 'w' && at(5) == 'o' &&
        at(6) == 'r' && at(7) == 'd') {
        return 8;
    }
    if (at(0) == 'a' && at(1) == 'u' && at(2) == 't' && at(3) == 'h' && at(4) == 'o' && at(5) == 'r' &&
        at(6) == 'i' && at(7) == 'z' && at(8) == 'a' && at(9) == 't' && at(10) == 'i' && at(11) == 'o' &&
        at(12) == 'n') {
        return 13;
    }
    return 0;
}

// `\b(api[_-]?key|token|secret|password|authorization)\b\s*[:=]\s*["']?[^"'\s,}]+`
// Returns the match end and the keyword length, or npos.
inline std::size_t match_key_secret(std::string_view s, std::size_t pos, std::size_t* keyword_len) {
    if (!word_boundary(s, pos)) return std::string_view::npos;
    const std::size_t klen = match_keyword(s, pos);
    if (klen == 0) return std::string_view::npos;
    std::size_t i = pos + klen;
    if (!word_boundary(s, i)) return std::string_view::npos;
    while (i < s.size() && is_space_char(s[i])) ++i;
    if (i >= s.size() || (s[i] != ':' && s[i] != '=')) return std::string_view::npos;
    ++i;
    while (i < s.size() && is_space_char(s[i])) ++i;
    // `["']?` is greedy, but the following `+` must consume at least one character.
    std::size_t after_quote = i;
    if (i < s.size() && (s[i] == '"' || s[i] == '\'')) after_quote = i + 1;
    if (after_quote < s.size()) {
        const std::size_t end = scan_value_class(s, after_quote);
        if (end != std::string_view::npos) {
            *keyword_len = klen;
            return end;
        }
    }
    const std::size_t end_no_quote = scan_value_class(s, i);
    if (end_no_quote == std::string_view::npos) return std::string_view::npos;
    *keyword_len = klen;
    return end_no_quote;
}

// Greedy run of `class_ok` from pos with at least min_len chars, shrinking until a `\b`
// holds at the end (Python backtracking for a single greedy quantifier followed by `\b`).
inline std::size_t match_bounded_run(std::string_view s, std::size_t pos, std::size_t min_len,
                                    bool (*class_ok)(char)) {
    std::size_t end = pos;
    while (end < s.size() && class_ok(s[end])) ++end;
    if (end - pos < min_len) return std::string_view::npos;
    while (end > pos + min_len && !word_boundary(s, end)) --end;
    if (end - pos < min_len) return std::string_view::npos;
    if (!word_boundary(s, end)) return std::string_view::npos;
    return end;
}

inline bool is_single_p_or_other(char c) { return c == 'p' || c == 'o' || c == 'u' || c == 's' || c == 'r'; }

// `\b(sk-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]{8,}|`
// `xox[baprs]-[A-Za-z0-9-]{8,}|[A-Za-z0-9_-]{32,})\b`
inline std::size_t match_secret_value(std::string_view s, std::size_t pos) {
    if (!word_boundary(s, pos)) return std::string_view::npos;
    auto lit = [&](std::size_t off, std::string_view text) -> bool {
        if (pos + off + text.size() > s.size()) return false;
        for (std::size_t i = 0; i < text.size(); ++i) {
            if (s[pos + off + i] != text[i]) return false;
        }
        return true;
    };
    // 1) sk-[A-Za-z0-9_-]{8,}
    if (lit(0, "sk-")) {
        const std::size_t end = match_bounded_run(s, pos + 3, 8, is_token_char);
        if (end != std::string_view::npos) return end;
    }
    // 2) gh[pousr]_[A-Za-z0-9]{8,}
    if (lit(0, "gh") && pos + 2 < s.size() && is_single_p_or_other(s[pos + 2]) && lit(3, "_")) {
        const std::size_t end = match_bounded_run(s, pos + 4, 8, is_plain_alnum);
        if (end != std::string_view::npos) return end;
    }
    // 3) github_pat_[A-Za-z0-9_]{8,}
    if (lit(0, "github_pat_")) {
        const std::size_t end = match_bounded_run(s, pos + 11, 8, [](char c) {
            return is_plain_alnum(c) || c == '_';
        });
        if (end != std::string_view::npos) return end;
    }
    // 4) xox[baprs]-[A-Za-z0-9-]{8,}
    if (lit(0, "xox") && pos + 3 < s.size() &&
        (s[pos + 3] == 'b' || s[pos + 3] == 'a' || s[pos + 3] == 'p' || s[pos + 3] == 'r' ||
         s[pos + 3] == 's') &&
        lit(4, "-")) {
        const std::size_t end = match_bounded_run(s, pos + 5, 8, is_token_char);
        if (end != std::string_view::npos) return end;
    }
    // 5) [A-Za-z0-9_-]{32,}
    return match_bounded_run(s, pos, 32, is_token_char);
}

inline std::string replace_all_literal(std::string_view text, std::string_view needle,
                                       std::string_view replacement) {
    if (needle.empty()) return std::string(text);
    std::string out;
    std::size_t pos = 0;
    while (true) {
        const std::size_t hit = text.find(needle, pos);
        if (hit == std::string_view::npos) break;
        out.append(text.substr(pos, hit - pos));
        out.append(replacement);
        pos = hit + needle.size();
    }
    out.append(text.substr(pos));
    return out;
}

inline std::string sub_key_secrets(std::string_view text) {
    std::string out;
    std::size_t i = 0;
    while (i < text.size()) {
        std::size_t klen = 0;
        const std::size_t end = match_key_secret(text, i, &klen);
        if (end == std::string_view::npos) {
            out.push_back(text[i]);
            ++i;
            continue;
        }
        out.append(text.substr(i, klen));
        out.append(": <REDACTED>");
        i = end;
    }
    return out;
}

inline std::string sub_value_secrets(std::string_view text) {
    std::string out;
    std::size_t i = 0;
    while (i < text.size()) {
        const std::size_t end = match_secret_value(text, i);
        if (end == std::string_view::npos) {
            out.push_back(text[i]);
            ++i;
            continue;
        }
        out.append("<REDACTED>");
        i = end;
    }
    return out;
}

// ---- SHA-256 (FIPS 180-4), used only to reproduce the canonical audit digest. -----------

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_[0] = 0x6a09e667u; state_[1] = 0xbb67ae85u; state_[2] = 0x3c6ef372u; state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu; state_[5] = 0x9b05688cu; state_[6] = 0x1f83d9abu; state_[7] = 0x5be0cd19u;
        total_ = 0;
        used_ = 0;
    }

    void update(const std::uint8_t* data, std::size_t len) {
        total_ += len;
        while (len > 0) {
            const std::size_t take = (len < 64 - used_) ? len : (64 - used_);
            for (std::size_t i = 0; i < take; ++i) buf_[used_ + i] = data[i];
            used_ += take;
            data += take;
            len -= take;
            if (used_ == 64) {
                transform();
                used_ = 0;
            }
        }
    }

    void update(std::string_view text) {
        update(reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
    }

    std::string hex_digest() {
        const std::uint64_t bit_length = total_ * 8ull;
        const std::uint8_t pad = 0x80;
        update(&pad, 1);
        const std::uint8_t zero = 0x00;
        while (used_ != 56) update(&zero, 1);
        std::uint8_t tail[8];
        for (int i = 0; i < 8; ++i) tail[i] = static_cast<std::uint8_t>((bit_length >> (56 - 8 * i)) & 0xffu);
        update(tail, 8);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                const std::uint32_t byte = (state_[i] >> (24 - 8 * j)) & 0xffu;
                out[static_cast<std::size_t>(i) * 8 + static_cast<std::size_t>(j) * 2] = kHex[byte >> 4];
                out[static_cast<std::size_t>(i) * 8 + static_cast<std::size_t>(j) * 2 + 1] = kHex[byte & 0xf];
            }
        }
        return out;
    }

private:
    static std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void transform() {
        static constexpr std::uint32_t k[64] = {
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
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(buf_[i * 4]) << 24) |
                   (static_cast<std::uint32_t>(buf_[i * 4 + 1]) << 16) |
                   (static_cast<std::uint32_t>(buf_[i * 4 + 2]) << 8) |
                   static_cast<std::uint32_t>(buf_[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        std::uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = s0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::uint32_t state_[8]{};
    std::uint64_t total_ = 0;
    std::size_t used_ = 0;
    std::uint8_t buf_[64]{};
};

} // namespace detail

// CWE-532 redaction of the canary, keyed secrets and common token formats.
inline std::string redact_secrets(std::string_view text) {
    std::string redacted = detail::replace_all_literal(text, kSecretCanary, "<REDACTED>");
    redacted = detail::sub_key_secrets(redacted);
    return detail::sub_value_secrets(redacted);
}

inline std::string sha256_hex(std::string_view text) {
    detail::Sha256 h;
    h.update(text);
    return h.hex_digest();
}

// ---------------------------------------------------------------------------------------
// self_test(): the 51 canonical checks, sorted, canonical JSON, SHA-256.
// ---------------------------------------------------------------------------------------

struct SelfTestCheck {
    std::string name;
    bool passed = false;
};

struct SelfTestReport {
    std::vector<SelfTestCheck> checks;
    std::string canonical_json;
    std::string audit_sha256;
    bool passed = false;
};

namespace detail {

inline std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 2);
    for (const char c : text) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (static_cast<unsigned char>(c) < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out.append(buf);
                } else {
                    out.push_back(c);
                }
        }
    }
    return out;
}

} // namespace detail

// Deterministic frozen report; audit_sha256 is the canonical JSON SHA-256.
inline SelfTestReport self_test() {
    SelfTestReport report;
    std::vector<SelfTestCheck>& checks = report.checks;
    auto check = [&checks](std::string name, bool condition) {
        checks.push_back(SelfTestCheck{std::move(name), condition});
    };
    auto decision = [](const GateResult& r) { return std::string(r.decision_name()); };
    auto gate = [](auto&& fn) -> std::string {
        try {
            return std::string(fn().decision_name());
        } catch (...) {
            return "KILL";
        }
    };

    check("roofline_peak_50k", kPeakAgg50K == 183.00);
    check("roofline_peak_104k", kPeakAgg104K == 155.27);
    check("crossover_200", kCrossover200Us == 46.77);
    check("crossover_170", kCrossover170Us == 52.55);
    check("crossover_220", kCrossover220Us == 74.91);
    check("crossover_200_kill", decision(launch_crossover_gate(kCrossover200Us)) == "KILL");
    check("crossover_170_kill", decision(launch_crossover_gate(kCrossover170Us)) == "KILL");
    check("crossover_220_kill", decision(launch_crossover_gate(kCrossover220Us)) == "KILL");
    check("roofline_200_without_l1_kill", decision(roofline_gate(200.0, false)) == "KILL");
    check("roofline_220_without_l1_kill", decision(roofline_gate(220.0, false)) == "KILL");
    check("roofline_200_with_l1_go", decision(roofline_gate(200.0, true)) == "GO");
    check("roofline_220_tvd_kill", decision(roofline_gate(220.0, true, false)) == "KILL");
    check("fp8_k32_free", std::fabs(fp8_free_mib(kFp8RawK32Mib) - kFp8FreeK32Mib) < 1e-12);
    check("fp8_k32_floor_go", decision(fp8_floor_gate(32, true)) == "GO");
    check("fp8_without_release_kill", decision(fp8_floor_gate(32, false)) == "KILL");
    check("think_bias_kill", decision(think_bias_gate(kThinkBiasBeta, kThinkBiasE2ePct)) == "KILL");
    check("think_bias_byte_lift_zero", kThinkBiasByteLiftPp == 0.0);
    check("top62_go", decision(top62_lock_gate(62)) == "GO");
    check("top63_kill", decision(top62_lock_gate(63)) == "KILL");
    check("top64_kill", decision(top62_lock_gate(64)) == "KILL");
    check("top65_kill", decision(top62_lock_gate(65)) == "KILL");
    check("top61_kill", decision(top62_lock_gate(61)) == "KILL");
    check("st06_a_go", decision(st06_policy_a_gate(10800.0)) == "GO");
    check("st06_a_crossover_kill", decision(st06_policy_a_gate(kSt06MtbfCrossoverS)) == "KILL");
    check("st06_e1_kill", decision(st06_policy_b_gate(1, 64, 0.95)) == "KILL");
    check("st06_b_low_decay_kill", decision(st06_policy_b_gate(2, 64, 0.85)) == "KILL");
    check("st06_b_high_decay_cond_go", decision(st06_policy_b_gate(2, 64, 0.90)) == "COND GO");
    check("st06_b_k128_kill", decision(st06_policy_b_gate(2, 128, 0.95)) == "KILL");
    check("st06_b_tail_kill", decision(st06_policy_b_gate(2, 64, 0.95, false)) == "KILL");
    check("st06_c_go", decision(st06_policy_c_gate(3)) == "GO");
    check("st06_c_e2_kill", decision(st06_policy_c_gate(2)) == "KILL");
    check("st06_speedup_e1", st06_speedup(1) == 1.0);
    check("st06_speedup_e2", std::fabs(st06_speedup(2) - 8.0 / 7.0) < 1e-15);
    check("st06_h_star_e3", std::fabs(st06_h_star(3) - 11.0 / 9.0) < 1e-15);
    check("lean_w2_go", decision(lean_worker_gate(2)) == "GO");
    check("lean_w1_kill", decision(lean_worker_gate(1)) == "KILL");
    check("lean_w16_go", decision(lean_worker_gate(16)) == "GO");
    check("lean_w17_kill", decision(lean_worker_gate(17)) == "KILL");
    check("lean_rate_w2", std::fabs(lean_rate(2) - 0.597277371) < 1e-9);
    check("lean_rss_w16", std::fabs(lean_rss_mib(16) - kLeanRssW16Mib) < 1e-9);
    check("nightmix_kill", decision(nightmix_gate(kNightmixWLeanOld, kNightmixWLeanNew)) == "KILL");
    check("nightmix_eta_kill", decision(nightmix_eta_gate(kNightmixEtaLeanToCode)) == "KILL");
    check("secret_canary_redacted", redact_secrets(kSecretCanary).find(kSecretCanary) == std::string::npos);
    check("secret_token_redacted",
          redact_secrets("token=sk-abcdefghijklmnop").find("sk-abcdefghijklmnop") == std::string::npos);
    check("bool_not_int", decision(top62_lock_gate(true)) == "KILL");
    check("nan_kill", decision(roofline_gate(Arg::nan(), false)) == "KILL");
    check("inf_kill", decision(roofline_gate(Arg::inf(), false)) == "KILL");
    check("negative_kill", decision(roofline_gate(-1.0, false)) == "KILL");
    check("overflow_kill", decision(fp8_floor_gate(32, true, Arg::huge_int())) == "KILL");
    check("evil_int_subclass_kill", decision(top62_lock_gate(Arg::foreign("EvilInt"))) == "KILL");
    check("recursion_kill", gate([]() -> GateResult {
              raise_recursion_error("recursive");
          }) == "KILL");

    // Python `checks.sort(key=lambda item: item[0])` sorts the list it reports.
    for (std::size_t i = 1; i < checks.size(); ++i) {
        SelfTestCheck key = checks[i];
        std::size_t j = i;
        while (j > 0 && checks[j - 1].name > key.name) {
            checks[j] = checks[j - 1];
            --j;
        }
        checks[j] = std::move(key);
    }

    std::string canonical = "{\"checks\":[";
    for (std::size_t i = 0; i < checks.size(); ++i) {
        if (i != 0) canonical.push_back(',');
        canonical.append("[\"");
        canonical.append(detail::json_escape(checks[i].name));
        canonical.append("\",");
        canonical.append(checks[i].passed ? "true" : "false");
        canonical.push_back(']');
    }
    canonical.append("],\"version\":\"");
    canonical.append(detail::json_escape(kModuleVersion));
    canonical.append("\"}");

    report.canonical_json = canonical;
    report.audit_sha256 = sha256_hex(canonical);
    report.passed = true;
    for (const auto& c : checks) {
        if (!c.passed) report.passed = false;
    }
    return report;
}

} // namespace w141f
} // namespace nemochonk
} // namespace hf
