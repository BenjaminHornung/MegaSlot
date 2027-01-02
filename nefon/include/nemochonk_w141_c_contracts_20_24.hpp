// Wave-141-C / CONTRACT_20 + CONTRACT_24:
//   (A) B=4 MTP K2/K3 exact threshold law + W138-G occupancy / measured 1:1 A-B silicon gate
//       + mixed-k57 L3 mall comparison + joint-cloud relocation result.
//       [C] Python reference: nemochonk_torch/core_v8_mtp_k2_law_and_w138g_occupancy_gate.py
//   (B) Delta-KV hidden-step policy + FP8 net VRAM saving + 28 KiB think-only router bias
//       + $0 bare-Lean 4.37.1 RLVR contract and DDR5 worker budget.
//       [C] Python reference: nemochonk_torch/core_v8_deltakv_thinkbias_and_barelean_rlvr.py
// Default OFF (NEFON_W141_CONTRACTS_20_24_GUARDS=0). Pure C++20, header-only, zero external
// deps, 0 B runtime VRAM delta, 0 GPU. Foundation + Python-parity contract only (no engine
// wiring, no kernel change).
//
// [C] Constants, fail-closed gates and evaluation functions mirror both named Python reference
//     modules 1:1 (same names, same validation order, same reason tags, same verdict strings).
// [SIM] All numeric outputs are the deterministic analytic law/gate results, not silicon
//       measurements; the A/B and TTM numbers are the recorded N72/N77 mission inputs.
// [NOT RUN] Real GPU kernels/ROCm, real router activations, real Lean kernel, real cloud billing.
#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf::nemochonk::w141c {

// ---- default-OFF guard (settings_registry.hpp: NEFON_W141_CONTRACTS_20_24_GUARDS) --------------
inline constexpr std::string_view kGuardSetting = "NEFON_W141_CONTRACTS_20_24_GUARDS";
inline constexpr bool kGuardsDefaultEnabled = false;
inline constexpr std::string_view kGuardDisabledDecision = "DISABLED";

struct GuardStatus {
    std::string_view setting = kGuardSetting;
    bool enabled = kGuardsDefaultEnabled;
    std::string_view decision = kGuardDisabledDecision;
    std::string_view reason = "NEFON_W141_CONTRACTS_20_24_GUARDS=0 (foundation only)";
};

// The contract numbers below are always evaluable (pure functions, 0 % GPU, 0 B VRAM); this
// status only reports whether an engine would be allowed to act on them. Default OFF.
inline GuardStatus guard_status(bool enabled = kGuardsDefaultEnabled) {
    GuardStatus status;
    status.enabled = enabled;
    if (enabled) {
        status.decision = "ENABLED";
        status.reason = "NEFON_W141_CONTRACTS_20_24_GUARDS=1 (operator opt-in)";
    }
    return status;
}

// ---- typed argument (exact Python int/float/bool/str/None distinction, fail-closed) ------------
enum class ArgKind : std::uint8_t { None = 0, Int, Float, Bool, Text };

struct Arg {
    ArgKind kind = ArgKind::None;
    std::int64_t i = 0;
    double d = 0.0;
    bool b = false;
    std::string s;
};

inline Arg arg_int(std::int64_t v) {
    Arg a;
    a.kind = ArgKind::Int;
    a.i = v;
    a.d = static_cast<double>(v);
    return a;
}
inline Arg arg_float(double v) {
    Arg a;
    a.kind = ArgKind::Float;
    a.d = v;
    return a;
}
inline Arg arg_bool(bool v) {
    Arg a;
    a.kind = ArgKind::Bool;
    a.b = v;
    return a;
}
inline Arg arg_text(std::string_view v) {
    Arg a;
    a.kind = ArgKind::Text;
    a.s = std::string(v);
    return a;
}
inline Arg arg_none() { return Arg{}; }

class FailClosedError : public std::invalid_argument {
  public:
    explicit FailClosedError(const std::string& message) : std::invalid_argument(message) {}
};

namespace detail {

inline constexpr std::int64_t kMaxInt64 = std::numeric_limits<std::int64_t>::max();

// Multiplication with an explicit rounding barrier: -ffp-contract=fast must not retarget the
// bisection polynomial onto an FMA unit, because the Python reference evaluates every product
// as a separately rounded double. Keeps -O1/-O3/FMA builds bit-identical.
inline double rounded_mul(double lhs, double rhs) {
    volatile double product = lhs * rhs;
    return product;
}

// Python: _number(value, name, positive=, nonnegative=, upper=)
inline double number(const Arg& value, const char* name, bool positive = false,
                     bool nonnegative = false, std::optional<double> upper = std::nullopt) {
    if (value.kind != ArgKind::Int && value.kind != ArgKind::Float) {
        throw FailClosedError(std::string(name) + " must be int or float");
    }
    const double result = value.d;
    if (!std::isfinite(result)) {
        throw FailClosedError(std::string(name) + " is not finite");
    }
    if (positive && result <= 0.0) {
        throw FailClosedError(std::string(name) + " must be positive");
    }
    if (nonnegative && result < 0.0) {
        throw FailClosedError(std::string(name) + " must be nonnegative");
    }
    if (upper.has_value() && result > *upper) {
        throw FailClosedError(std::string(name) + " is outside its allowed range");
    }
    return result;
}

// Python: _integer(value, name, minimum=, maximum=)
inline std::int64_t integer(const Arg& value, const char* name,
                            std::optional<std::int64_t> minimum = std::nullopt,
                            std::optional<std::int64_t> maximum = std::nullopt) {
    if (value.kind != ArgKind::Int) {
        throw FailClosedError(std::string(name) + " must be int");
    }
    if (minimum.has_value() && value.i < *minimum) {
        throw FailClosedError(std::string(name) + " is below its minimum");
    }
    if (maximum.has_value() && value.i > *maximum) {
        throw FailClosedError(std::string(name) + " is above its maximum");
    }
    return value.i;
}

// Python: _text(value, name)
inline const std::string& text(const Arg& value, const char* name) {
    if (value.kind != ArgKind::Text) {
        throw FailClosedError(std::string(name) + " must be str");
    }
    return value.s;
}

// Python (CONTRACT_24): _as_int / _as_positive_int / _as_float over 0 .. MAX_INT64.
inline std::int64_t as_int(const Arg& value, const char* message) {
    if (value.kind != ArgKind::Int) {
        throw FailClosedError(message);
    }
    if (value.i < 0 || value.i > kMaxInt64) {
        throw FailClosedError(message);
    }
    return value.i;
}

inline std::int64_t as_positive_int(const Arg& value, const char* message) {
    const std::int64_t result = as_int(value, message);
    if (result == 0) {
        throw FailClosedError(message);
    }
    return result;
}

inline double as_float(const Arg& value, const char* message) {
    if (value.kind != ArgKind::Int && value.kind != ArgKind::Float) {
        throw FailClosedError(message);
    }
    if (value.kind == ArgKind::Int && (value.i < 0 || value.i > kMaxInt64)) {
        throw FailClosedError(message);
    }
    const double result = value.d;
    if (!std::isfinite(result)) {
        throw FailClosedError(message);
    }
    return result;
}

// Python repr(float) / json.dumps(ensure_ascii=True) number formatting: shortest round-trip
// digits with CPython's fixed-vs-exponential switch at decpt <= -4 or decpt > 16.
inline std::string python_float_repr(double value) {
    if (std::isnan(value)) {
        return "nan";
    }
    if (std::isinf(value)) {
        return value > 0.0 ? "inf" : "-inf";
    }
    const bool negative = std::signbit(value);
    char buffer[64];
    const double magnitude = negative ? -value : value;
    const auto converted = std::to_chars(buffer, buffer + sizeof(buffer), magnitude,
                                        std::chars_format::scientific);
    const std::string_view text(buffer, static_cast<std::size_t>(converted.ptr - buffer));
    const std::size_t exponent_at = text.find('e');
    if (exponent_at == std::string_view::npos) {
        return std::string(text);
    }
    std::string digits;
    digits.reserve(24);
    for (std::size_t index = 0; index < exponent_at; ++index) {
        if (text[index] != '.') {
            digits.push_back(text[index]);
        }
    }
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
    }
    int exponent = 0;
    {
        const std::string_view exponent_text = text.substr(exponent_at + 1);
        std::size_t cursor = 0;
        bool negative_exponent = false;
        if (cursor < exponent_text.size() &&
            (exponent_text[cursor] == '+' || exponent_text[cursor] == '-')) {
            negative_exponent = exponent_text[cursor] == '-';
            ++cursor;
        }
        for (; cursor < exponent_text.size(); ++cursor) {
            const char digit = exponent_text[cursor];
            if (digit < '0' || digit > '9') {
                break;
            }
            exponent = exponent * 10 + (digit - '0');
        }
        if (negative_exponent) {
            exponent = -exponent;
        }
    }
    const int decpt = exponent + 1;
    const int digit_count = static_cast<int>(digits.size());
    std::string out;
    if (negative) {
        out.push_back('-');
    }
    if (decpt <= -4 || decpt > 16) {
        out.push_back(digits[0]);
        if (digit_count > 1) {
            out.push_back('.');
            out.append(digits, 1, std::string::npos);
        }
        const int shown_exponent = decpt - 1;
        out.push_back('e');
        out.push_back(shown_exponent < 0 ? '-' : '+');
        const int magnitude_exponent = shown_exponent < 0 ? -shown_exponent : shown_exponent;
        if (magnitude_exponent < 10) {
            out.push_back('0');
        }
        out += std::to_string(magnitude_exponent);
        return out;
    }
    if (decpt <= 0) {
        out += "0.";
        out.append(static_cast<std::size_t>(-decpt), '0');
        out += digits;
        return out;
    }
    if (decpt >= digit_count) {
        out += digits;
        out.append(static_cast<std::size_t>(decpt - digit_count), '0');
        out += ".0";
        return out;
    }
    out.append(digits, 0, static_cast<std::size_t>(decpt));
    out.push_back('.');
    out.append(digits, static_cast<std::size_t>(decpt), std::string::npos);
    return out;
}


// ---- explicit pattern matchers (Python re semantics, no <regex> dependency) -------------------
// The Python reference uses small, fixed patterns. They are replicated operation-for-operation
// instead of by std::regex: exact control over the `\b` / `\s` / non-greedy semantics, no heavy
// template instantiation, and no library -Wmaybe-uninitialized noise at -O1 -fsanitize.
inline bool is_word_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

inline bool is_space_char(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

inline char lower_char(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool starts_with_ci(std::string_view text, std::size_t at, std::string_view needle) {
    if (at + needle.size() > text.size()) {
        return false;
    }
    for (std::size_t index = 0; index < needle.size(); ++index) {
        if (lower_char(text[at + index]) != lower_char(needle[index])) {
            return false;
        }
    }
    return true;
}

inline bool starts_with_cs(std::string_view text, std::size_t at, std::string_view needle) {
    return at + needle.size() <= text.size() && text.substr(at, needle.size()) == needle;
}

inline std::size_t find_ci(std::string_view text, std::string_view needle, std::size_t from) {
    if (needle.empty()) {
        return from <= text.size() ? from : std::string_view::npos;
    }
    for (std::size_t at = from; at + needle.size() <= text.size(); ++at) {
        if (starts_with_ci(text, at, needle)) {
            return at;
        }
    }
    return std::string_view::npos;
}

inline bool boundary_at(std::string_view text, std::size_t at) {
    // Python \b: the two neighbouring characters differ in word-ness.
    const bool before = at > 0 && is_word_char(text[at - 1]);
    const bool after = at < text.size() && is_word_char(text[at]);
    return before != after;
}

// Python: \b<word>\b
inline bool contains_word(std::string_view text, std::string_view word) {
    for (std::size_t at = 0; at + word.size() <= text.size(); ++at) {
        if (starts_with_cs(text, at, word) && boundary_at(text, at) &&
            boundary_at(text, at + word.size())) {
            return true;
        }
    }
    return false;
}

// Python: \b<base>(?:<suffix>)?\b  (the optional suffix is preferred, then backtracked)
inline bool contains_word_optional(std::string_view text, std::string_view base,
                                   std::string_view suffix) {
    for (std::size_t at = 0; at + base.size() <= text.size(); ++at) {
        if (!starts_with_cs(text, at, base) || !boundary_at(text, at)) {
            continue;
        }
        const std::size_t after_base = at + base.size();
        if (starts_with_cs(text, after_base, suffix) && boundary_at(text, after_base + suffix.size())) {
            return true;
        }
        if (boundary_at(text, after_base)) {
            return true;
        }
    }
    return false;
}

// Python: -----BEGIN [^-]+-----.*?-----END [^-]+-----   (re.S | re.I)
inline std::string redact_pem_blocks(std::string_view text, std::string_view replacement) {
    std::string out;
    out.reserve(text.size());
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        const std::size_t begin = find_ci(text, "-----BEGIN ", cursor);
        if (begin == std::string_view::npos) {
            out.append(text.substr(cursor));
            break;
        }
        std::size_t label_start = begin + 11;  // strlen("-----BEGIN ")
        std::size_t label_end = label_start;
        while (label_end < text.size() && text[label_end] != '-') {
            ++label_end;
        }
        if (label_end == label_start || !starts_with_cs(text, label_end, "-----")) {
            out.append(text.substr(cursor, label_start - cursor));
            cursor = label_start;
            continue;
        }
        // Earliest (non-greedy) "-----END " that carries a valid [^-]+ label and closing dashes.
        std::size_t search = label_end + 5;
        std::size_t match_end = std::string_view::npos;
        while (search < text.size()) {
            const std::size_t end_at = find_ci(text, "-----END ", search);
            if (end_at == std::string_view::npos) {
                break;
            }
            std::size_t tail_start = end_at + 9;  // strlen("-----END ")
            std::size_t tail_end = tail_start;
            while (tail_end < text.size() && text[tail_end] != '-') {
                ++tail_end;
            }
            if (tail_end != tail_start && starts_with_cs(text, tail_end, "-----")) {
                match_end = tail_end + 5;
                break;
            }
            search = end_at + 1;
        }
        if (match_end == std::string_view::npos) {
            out.append(text.substr(cursor, label_start - cursor));
            cursor = label_start;
            continue;
        }
        out.append(text.substr(cursor, begin - cursor));
        out.append(replacement);
        cursor = match_end;
    }
    return out;
}

// Python keyword alternative: api[_-]?key | token | secret | password | passwd | authorization |
// credential(s) | access[_-]?key | private[_-]?key (case-insensitive).
inline std::size_t match_secret_keyword(std::string_view text, std::size_t at) {
    const auto separated_key = [&](std::string_view prefix) -> std::size_t {
        if (!starts_with_ci(text, at, prefix)) {
            return 0;
        }
        std::size_t cursor = at + prefix.size();
        if (cursor < text.size() && (text[cursor] == '_' || text[cursor] == '-')) {
            ++cursor;
        }
        if (!starts_with_ci(text, cursor, "key")) {
            return 0;
        }
        return cursor + 3 - at;
    };
    std::size_t length = separated_key("api");
    if (length != 0) {
        return length;
    }
    length = separated_key("access");
    if (length != 0) {
        return length;
    }
    length = separated_key("private");
    if (length != 0) {
        return length;
    }
    static const std::string_view kPlain[] = {"credentials", "credential", "authorization",
                                              "password",    "passwd",     "secret",
                                              "token"};
    for (const std::string_view keyword : kPlain) {
        if (starts_with_ci(text, at, keyword)) {
            return keyword.size();
        }
    }
    return 0;
}

// Python: (?i)\b(<keyword>)\b\s*[:=]\s*(?:"[^"]*"|'[^']*'|[^\s,;]+) -> <keyword>=[REDACTED]
inline std::string redact_key_values(std::string_view text, std::string_view replacement) {
    std::string out;
    out.reserve(text.size());
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        bool matched = false;
        if (boundary_at(text, cursor)) {
            const std::size_t keyword_length = match_secret_keyword(text, cursor);
            if (keyword_length != 0 && boundary_at(text, cursor + keyword_length)) {
                std::size_t scan = cursor + keyword_length;
                while (scan < text.size() && is_space_char(text[scan])) {
                    ++scan;
                }
                if (scan < text.size() && (text[scan] == ':' || text[scan] == '=')) {
                    ++scan;
                    while (scan < text.size() && is_space_char(text[scan])) {
                        ++scan;
                    }
                    std::size_t value_end = scan;
                    if (scan < text.size() && (text[scan] == '"' || text[scan] == '\'')) {
                        const char quote = text[scan];
                        value_end = scan + 1;
                        while (value_end < text.size() && text[value_end] != quote) {
                            ++value_end;
                        }
                        if (value_end < text.size()) {
                            ++value_end;
                        }
                    } else {
                        while (value_end < text.size() && !is_space_char(text[value_end]) &&
                               text[value_end] != ',' && text[value_end] != ';') {
                            ++value_end;
                        }
                    }
                    if (value_end > scan) {
                        // Python: m.group(1) + "=" + REDACTED
                        out.append(text.substr(cursor, keyword_length));
                        out.push_back('=');
                        out.append(replacement);
                        cursor = value_end;
                        matched = true;
                    }
                }
            }
        }
        if (!matched) {
            out.push_back(text[cursor]);
            ++cursor;
        }
    }
    return out;
}

inline bool is_token_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
           c == '_' || c == '~' || c == '+' || c == '/' || c == '-';
}

// Python: (?i)\bBearer\s+[A-Za-z0-9._~+/-]+ -> "Bearer " + REDACTED
inline std::string redact_bearer_tokens(std::string_view text, std::string_view replacement) {
    std::string out;
    out.reserve(text.size());
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        bool matched = false;
        if (boundary_at(text, cursor) && starts_with_ci(text, cursor, "bearer")) {
            std::size_t scan = cursor + 6;
            if (scan < text.size() && is_space_char(text[scan])) {
                while (scan < text.size() && is_space_char(text[scan])) {
                    ++scan;
                }
                const std::size_t token_start = scan;
                while (scan < text.size() && is_token_char(text[scan])) {
                    ++scan;
                }
                if (scan > token_start) {
                    out.append("Bearer ");
                    out.append(replacement);
                    cursor = scan;
                    matched = true;
                }
            }
        }
        if (!matched) {
            out.push_back(text[cursor]);
            ++cursor;
        }
    }
    return out;
}

// Python: \b(?:sk|ghp|github_pat|xox[baprs])[_-][A-Za-z0-9_-]+\b -> REDACTED
inline bool is_prefix_run_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
           c == '-';
}

inline std::string redact_token_prefixes(std::string_view text, std::string_view replacement) {
    static const std::string_view kPrefixes[] = {"github_pat", "ghp", "xoxb", "xoxa",
                                                "xoxp",       "xoxr", "xoxs", "sk"};
    std::string out;
    out.reserve(text.size());
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        bool matched = false;
        if (boundary_at(text, cursor)) {
            for (const std::string_view prefix : kPrefixes) {
                if (!starts_with_cs(text, cursor, prefix)) {
                    continue;
                }
                std::size_t scan = cursor + prefix.size();
                if (scan >= text.size() || (text[scan] != '_' && text[scan] != '-')) {
                    continue;
                }
                const std::size_t body_start = scan + 1;
                scan = body_start;
                while (scan < text.size() && is_prefix_run_char(text[scan])) {
                    ++scan;
                }
                // The greedy [A-Za-z0-9_-]+ backtracks so the match ends on a \b.
                while (scan > body_start && !is_word_char(text[scan - 1])) {
                    --scan;
                }
                if (scan <= body_start) {
                    continue;
                }
                if (!boundary_at(text, scan)) {
                    continue;
                }
                out.append(replacement);
                cursor = scan;
                matched = true;
                break;
            }
        }
        if (!matched) {
            out.push_back(text[cursor]);
            ++cursor;
        }
    }
    return out;
}

// Python: \b(?:sk|token|api[_-]?key|password|secret)[-_:= ]+[^\s,;]+ -> REDACTED
inline std::size_t match_bare_secret_keyword(std::string_view text, std::size_t at) {
    std::size_t length = match_secret_keyword(text, at);
    if (length != 0) {
        return length;
    }
    if (starts_with_ci(text, at, "sk")) {
        return 2;
    }
    return 0;
}

inline std::string redact_bare_secrets(std::string_view text, std::string_view replacement) {
    std::string out;
    out.reserve(text.size());
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        bool matched = false;
        if (boundary_at(text, cursor)) {
            const std::size_t keyword_length = match_bare_secret_keyword(text, cursor);
            if (keyword_length != 0) {
                std::size_t scan = cursor + keyword_length;
                const std::size_t separator_start = scan;
                while (scan < text.size() && (text[scan] == '-' || text[scan] == '_' ||
                                              text[scan] == ':' || text[scan] == '=' ||
                                              text[scan] == ' ')) {
                    ++scan;
                }
                if (scan > separator_start) {
                    const std::size_t value_start = scan;
                    while (scan < text.size() && !is_space_char(text[scan]) && text[scan] != ',' &&
                           text[scan] != ';') {
                        ++scan;
                    }
                    if (scan > value_start) {
                        out.append(replacement);
                        cursor = scan;
                        matched = true;
                    }
                }
            }
        }
        if (!matched) {
            out.push_back(text[cursor]);
            ++cursor;
        }
    }
    return out;
}

}  // namespace detail

// ---- minimal canonical JSON model (Python json.dumps sort_keys=True, separators=(",", ":")) ----
namespace json {

enum class Type : std::uint8_t { Null = 0, Bool, Int, Double, String, Array, Object };

struct Value {
    Type type = Type::Null;
    bool boolean = false;
    std::int64_t integer = 0;
    double number = 0.0;
    std::string text;          // string payload
    std::string key;           // object member key (never serialized as payload)
    std::vector<Value> items;  // array elements, or object members
};

inline Value null() { return Value{}; }
inline Value boolean(bool v) {
    Value out;
    out.type = Type::Bool;
    out.boolean = v;
    return out;
}
inline Value integer(std::int64_t v) {
    Value out;
    out.type = Type::Int;
    out.integer = v;
    return out;
}
inline Value number(double v) {
    Value out;
    out.type = Type::Double;
    out.number = v;
    return out;
}
inline Value string(std::string_view v) {
    Value out;
    out.type = Type::String;
    out.text = std::string(v);
    return out;
}
inline Value array() {
    Value out;
    out.type = Type::Array;
    return out;
}
inline Value object() {
    Value out;
    out.type = Type::Object;
    return out;
}
inline Value& member(Value& parent, std::string_view key, Value value) {
    value.key = std::string(key);
    parent.items.push_back(std::move(value));
    return parent.items.back();
}
inline Value& push(Value& parent, Value value) {
    parent.items.push_back(std::move(value));
    return parent.items.back();
}
inline const Value* find(const Value& parent, std::string_view key) {
    for (const auto& item : parent.items) {
        if (item.key == key) {
            return &item;
        }
    }
    return nullptr;
}

namespace detail {

inline void append_escaped(std::string& out, std::string_view text) {
    out.push_back('"');
    std::size_t index = 0;
    while (index < text.size()) {
        const unsigned char byte = static_cast<unsigned char>(text[index]);
        if (byte < 0x80U) {
            ++index;
            switch (byte) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                default:
                    if (byte < 0x20U) {
                        char escaped[8];
                        std::snprintf(escaped, sizeof(escaped), "\\u%04x",
                                      static_cast<unsigned>(byte));
                        out += escaped;
                    } else {
                        out.push_back(static_cast<char>(byte));
                    }
                    break;
            }
            continue;
        }
        std::uint32_t code = 0;
        std::size_t length = 1;
        if ((byte & 0xE0U) == 0xC0U) {
            code = byte & 0x1FU;
            length = 2;
        } else if ((byte & 0xF0U) == 0xE0U) {
            code = byte & 0x0FU;
            length = 3;
        } else if ((byte & 0xF8U) == 0xF0U) {
            code = byte & 0x07U;
            length = 4;
        } else {
            out += "\\ufffd";
            ++index;
            continue;
        }
        if (index + length > text.size()) {
            out += "\\ufffd";
            break;
        }
        for (std::size_t taken = 1; taken < length; ++taken) {
            code = (code << 6) | (static_cast<unsigned char>(text[index + taken]) & 0x3FU);
        }
        index += length;
        char escaped[16];
        if (code > 0xFFFFU) {
            const std::uint32_t adjusted = code - 0x10000U;
            const std::uint32_t high = 0xD800U + (adjusted >> 10);
            const std::uint32_t low = 0xDC00U + (adjusted & 0x3FFU);
            std::snprintf(escaped, sizeof(escaped), "\\u%04x\\u%04x", static_cast<unsigned>(high),
                          static_cast<unsigned>(low));
        } else {
            std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned>(code));
        }
        out += escaped;
    }
    out.push_back('"');
}

inline void append_canonical(std::string& out, const Value& value) {
    switch (value.type) {
        case Type::Null:
            out += "null";
            return;
        case Type::Bool:
            out += value.boolean ? "true" : "false";
            return;
        case Type::Int:
            out += std::to_string(value.integer);
            return;
        case Type::Double:
            out += ::hf::nemochonk::w141c::detail::python_float_repr(value.number);
            return;
        case Type::String:
            append_escaped(out, value.text);
            return;
        case Type::Array: {
            out.push_back('[');
            bool first = true;
            for (const auto& item : value.items) {
                if (!first) {
                    out.push_back(',');
                }
                first = false;
                append_canonical(out, item);
            }
            out.push_back(']');
            return;
        }
        case Type::Object: {
            std::vector<const Value*> members;
            members.reserve(value.items.size());
            for (const auto& item : value.items) {
                members.push_back(&item);
            }
            std::stable_sort(members.begin(), members.end(),
                             [](const Value* lhs, const Value* rhs) { return lhs->key < rhs->key; });
            out.push_back('{');
            bool first = true;
            for (const Value* item : members) {
                if (!first) {
                    out.push_back(',');
                }
                first = false;
                append_escaped(out, item->key);
                out.push_back(':');
                append_canonical(out, *item);
            }
            out.push_back('}');
            return;
        }
    }
}

}  // namespace detail

inline std::string canonical(const Value& value) {
    std::string out;
    out.reserve(1024);
    detail::append_canonical(out, value);
    return out;
}

}  // namespace json

// ---- SHA-256 (FIPS 180-4), zero external deps ------------------------------------------------
namespace sha256 {

inline std::uint32_t rotr(std::uint32_t value, unsigned bits) {
    return (value >> bits) | (value << (32U - bits));
}

inline std::string hex(std::string_view text) {
    static constexpr std::uint32_t kRound[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
        0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
        0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
        0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
        0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
        0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

    std::uint32_t state[8] = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                              0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};

    std::vector<unsigned char> message(text.begin(), text.end());
    const std::uint64_t bit_length = static_cast<std::uint64_t>(message.size()) * 8U;
    message.push_back(0x80U);
    while ((message.size() % 64U) != 56U) {
        message.push_back(0U);
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
        message.push_back(static_cast<unsigned char>((bit_length >> shift) & 0xFFU));
    }

    for (std::size_t offset = 0; offset < message.size(); offset += 64U) {
        std::uint32_t schedule[64] = {0U};
        for (std::size_t index = 0; index < 16U; ++index) {
            const std::size_t base = offset + index * 4U;
            schedule[index] = (static_cast<std::uint32_t>(message[base]) << 24U) |
                              (static_cast<std::uint32_t>(message[base + 1U]) << 16U) |
                              (static_cast<std::uint32_t>(message[base + 2U]) << 8U) |
                              static_cast<std::uint32_t>(message[base + 3U]);
        }
        for (std::size_t index = 16U; index < 64U; ++index) {
            const std::uint32_t s0 = rotr(schedule[index - 15U], 7U) ^
                                     rotr(schedule[index - 15U], 18U) ^
                                     (schedule[index - 15U] >> 3U);
            const std::uint32_t s1 = rotr(schedule[index - 2U], 17U) ^
                                     rotr(schedule[index - 2U], 19U) ^
                                     (schedule[index - 2U] >> 10U);
            schedule[index] = schedule[index - 16U] + s0 + schedule[index - 7U] + s1;
        }
        std::uint32_t a = state[0];
        std::uint32_t b = state[1];
        std::uint32_t c = state[2];
        std::uint32_t d = state[3];
        std::uint32_t e = state[4];
        std::uint32_t f = state[5];
        std::uint32_t g = state[6];
        std::uint32_t h = state[7];
        for (std::size_t index = 0; index < 64U; ++index) {
            const std::uint32_t sum1 = rotr(e, 6U) ^ rotr(e, 11U) ^ rotr(e, 25U);
            const std::uint32_t choose = (e & f) ^ (~e & g);
            const std::uint32_t temp1 = h + sum1 + choose + kRound[index] + schedule[index];
            const std::uint32_t sum0 = rotr(a, 2U) ^ rotr(a, 13U) ^ rotr(a, 22U);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = sum0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    std::string out;
    out.reserve(64);
    char word[16];
    for (const std::uint32_t value : state) {
        std::snprintf(word, sizeof(word), "%08x", static_cast<unsigned>(value));
        out += word;
    }
    return out;
}

}  // namespace sha256

// ==============================================================================================
// CONTRACT_20 — B=4 K2/K3 law + W138-G occupancy/A-B gate + mixed-k57 L3
// ==============================================================================================
namespace c20 {

// ---- B=4 draft-depth law constants (N72-Pi115) ------------------------------------------------
inline constexpr double C2_US = 11980.0;
inline constexpr double C3_US = 15831.0;
inline constexpr double C2 = C2_US;
inline constexpr double C3 = C3_US;
inline constexpr double A = 0.321452420701;
inline constexpr double A_REPO_BONUS_TOKEN = A;
inline constexpr int B = 4;
inline constexpr int K2 = 2;
inline constexpr int K3 = 3;
inline constexpr int M_CAP = 12;
inline constexpr double TIE_TOL = 1.0e-12;
inline constexpr double D1_CRITICAL_P1_ROUNDED = 0.982070509;
inline constexpr double D_LE_085 = 0.85;
inline constexpr double D_LE_070 = 0.70;

// ---- W138-A / W139-A launch contract ----------------------------------------------------------
inline constexpr int W138A_LAUNCHES_BASELINE = 14;
inline constexpr int W138A_LAUNCHES_K2 = 6;
inline constexpr int W138A_LAUNCHES_SAVED = 8;
inline constexpr int W139A_ADD_TO_Y = 0;
inline constexpr int W139A_D_EARLY_STOP = 0;

// ---- W138-G occupancy and measured 1:1 A/B silicon gate ---------------------------------------
inline constexpr std::string_view NEFON_B4_M1_KV_DEDUP = "NEFON_B4_M1_KV_DEDUP";
inline constexpr std::string_view W138G_FLAG = NEFON_B4_M1_KV_DEDUP;
inline constexpr int GFX1100_CU = 96;
inline constexpr int MIN_CTAS = 32;
inline constexpr int W135B_V1_CTAS = 4;
inline constexpr int W135B_V1_CU = 96;
inline constexpr double W135B_V1_CU_FRACTION = 4.0 / 96.0;
inline constexpr double W135B_V1_SPEED_CLIFF_PCT = -30.0;
inline constexpr int RECOMMENDED_FLAG = 0;
inline constexpr int KILL = 0;
inline constexpr int GO = 1;
inline constexpr double AGG_TOK_S_ON = 141.76;
inline constexpr double AGG_TOK_S_OFF = 172.30;
inline constexpr double AGG_SECONDS_ON = 8.00;
inline constexpr double AGG_SECONDS_OFF = 6.98;
inline constexpr double AGG_SPEEDUP_WITHOUT_PCT = 21.5;

// ---- L3 mall comparison (N72-Pi115) -----------------------------------------------------------
inline constexpr std::int64_t L3_CAP_B = 100663296;
inline constexpr double L3_CAP_MIB = 96.0;
inline constexpr std::int64_t MIXED_K57_BYTES = 100532736;
inline constexpr double MIXED_K57_MIB = 95.875488;
inline constexpr double MIXED_K57_MIB_EXACT =
    static_cast<double>(MIXED_K57_BYTES) / (1024.0 * 1024.0);
inline constexpr std::int64_t MIXED_K57_SLACK_B = 130560;
inline constexpr double MIXED_K57_OOS_CUT_PCT = 34.672271;
inline constexpr double MIXED_K57_RETENTION_PCT = 95.84;
inline constexpr double MIXED_K57_RETENTION_PCT_EXACT = 95.842849;
inline constexpr double FREE2_TOP62_OOS_CUT_PCT = 36.05;
inline constexpr std::int64_t FREE2_TOP63_BYTES = 100316664;
inline constexpr std::int64_t FREE2_TOP63_SLACK_B = 346632;
inline constexpr std::int64_t RAW_K64_BYTES = 101908992;
inline constexpr std::string_view RAW_K64_DECISION = "KILL";

// ---- joint cloud relocation result ------------------------------------------------------------
inline constexpr double RELOCATION_S1_USD = 25.10;
inline constexpr double RELOCATION_S2_USD = 37.50;
inline constexpr double RELOCATION_P_BOTH = 0.9500;
inline constexpr bool RELOCATION_OPTIMAL = false;
inline constexpr bool MANDATORY_STAGES_UNCHANGED = true;

inline constexpr std::string_view SECRET_CANARY = "CWE-532-SECRET-CANARY";
inline constexpr std::string_view REDACTED = "[REDACTED]";

// ---- results (1:1 field names with the Python dataclasses) ------------------------------------
struct MTPLawResult {
    std::string_view decision = "KILL";
    bool k2_better = false;
    bool k3_better = false;
    std::optional<double> p1;
    std::optional<double> d;
    std::optional<double> p2;
    std::optional<double> p3;
    double margin = 0.0;
    std::optional<double> threshold_p1;
    std::optional<double> critical_p1_value;
    std::string_view error;
    std::optional<double> lhs;
    std::optional<double> rhs;

    bool k2_wins() const { return k2_better; }
    bool k3_wins() const { return k3_better; }
};

struct LaunchPlan {
    std::int64_t baseline_launches = W138A_LAUNCHES_BASELINE;
    std::int64_t k2_launches = W138A_LAUNCHES_K2;
    std::int64_t saved_launches = W138A_LAUNCHES_SAVED;
    std::int64_t add_to_y = W139A_ADD_TO_Y;
    std::int64_t d_early_stop = W139A_D_EARLY_STOP;
    std::string_view decision = "COND_GO";
};

struct LiveFlags {
    std::int64_t add_to_y = W139A_ADD_TO_Y;
    std::int64_t d_early_stop = W139A_D_EARLY_STOP;
    std::string_view decision = "LIVE";
};

struct OccupancyResult {
    std::string_view decision = "KILL";
    std::int64_t recommended_flag = RECOMMENDED_FLAG;
    std::optional<std::int64_t> ctas;
    std::optional<std::int64_t> cu;
    std::optional<double> fraction;
    std::string_view reason;
};

struct ABGateResult {
    std::string_view decision = "KILL";
    std::int64_t recommended_flag = RECOMMENDED_FLAG;
    std::optional<double> agg_tok_s_on;
    std::optional<double> agg_tok_s_off;
    std::optional<double> speedup_pct;
    std::string_view reason;
};

struct W138GResult {
    std::string_view decision = "KILL";
    std::int64_t recommended_flag = RECOMMENDED_FLAG;
    OccupancyResult occupancy;
    ABGateResult ab;
    std::string_view reason;
};

struct L3MallResult {
    std::int64_t mixed_k57_bytes = MIXED_K57_BYTES;
    double mixed_k57_mib = MIXED_K57_MIB;
    std::int64_t mixed_k57_slack_b = MIXED_K57_SLACK_B;
    double mixed_k57_oos_cut_pct = MIXED_K57_OOS_CUT_PCT;
    double mixed_k57_retention_pct = MIXED_K57_RETENTION_PCT;
    double free2_top62_oos_cut_pct = FREE2_TOP62_OOS_CUT_PCT;
    std::int64_t free2_top63_bytes = FREE2_TOP63_BYTES;
    std::int64_t free2_top63_slack_b = FREE2_TOP63_SLACK_B;
    std::int64_t raw_k64_bytes = RAW_K64_BYTES;
    std::string_view mixed_k57_decision = "GO";
    std::string_view free2_top63_decision = "GO";
    std::string_view raw_k64_decision = "KILL";
    std::string_view dominant_plan = "mixed_k57";
    std::string_view decision = "GO";
};

struct RelocationResult {
    bool relocation_optimal = RELOCATION_OPTIMAL;
    bool no_relocation_optimal = true;
    double s1_usd = RELOCATION_S1_USD;
    double s2_usd = RELOCATION_S2_USD;
    double p_both = RELOCATION_P_BOTH;
    bool mandatory_stages_unchanged = MANDATORY_STAGES_UNCHANGED;
    std::string_view decision = "NO_RELOCATION";
};

struct SelfTestResult {
    std::string_view status = "PASS";
    std::string audit_sha256;
    std::int64_t checks = 0;
    std::vector<std::string> failed;
};

// ---- redaction (CWE-532) ---------------------------------------------------------------------
// Python order: literal canary, PEM block, key/value pair, Bearer token, provider token prefix.
inline std::string redact_secrets(const Arg& value) {
    if (value.kind != ArgKind::Text) {
        return std::string(REDACTED);
    }
    std::string text = value.s;
    std::string::size_type at = text.find(SECRET_CANARY);
    while (at != std::string::npos) {
        text.replace(at, SECRET_CANARY.size(), REDACTED);
        at = text.find(SECRET_CANARY, at + REDACTED.size());
    }
    text = detail::redact_pem_blocks(text, REDACTED);
    text = detail::redact_key_values(text, REDACTED);
    text = detail::redact_bearer_tokens(text, REDACTED);
    text = detail::redact_token_prefixes(text, REDACTED);
    return text;
}

// American spelling alias for callers using the CWE-532 terminology.
inline std::string redact_secret(const Arg& value) { return redact_secrets(value); }

// ---- K2/K3 law -------------------------------------------------------------------------------
inline double critical_p1(Arg d = arg_float(1.0), Arg a = arg_float(A)) {
    const double d_value = detail::number(d, "d", true);
    const double a_value = detail::number(a, "a", true);
    const double d3 = detail::rounded_mul(detail::rounded_mul(d_value, d_value), d_value);
    if (!std::isfinite(d3)) {
        throw FailClosedError("law overflow");
    }
    const double a_d = detail::rounded_mul(a_value, d_value);
    // Python: d3 * x * x * x - a * d * x * x - a * x - a  (left-associative, every product
    // rounded separately), replicated operation-for-operation so -O1 and -O3 agree bit-exactly.
    const auto polynomial = [&](double x) {
        double cubic = detail::rounded_mul(d3, x);
        cubic = detail::rounded_mul(cubic, x);
        cubic = detail::rounded_mul(cubic, x);
        double quadratic = detail::rounded_mul(a_d, x);
        quadratic = detail::rounded_mul(quadratic, x);
        const double linear = detail::rounded_mul(a_value, x);
        const double value = ((cubic - quadratic) - linear) - a_value;
        if (!std::isfinite(value)) {
            throw FailClosedError("law overflow");
        }
        return value;
    };
    double lo = 0.0;
    double hi = 1.0;
    double f_hi = polynomial(hi);
    if (f_hi == 0.0) {
        return hi;
    }
    while (f_hi < 0.0) {
        lo = hi;
        hi *= 2.0;
        if (!std::isfinite(hi) || hi > 1.0e300) {
            throw FailClosedError("law root overflow");
        }
        f_hi = polynomial(hi);
        if (f_hi == 0.0) {
            return hi;
        }
    }
    if (f_hi < 0.0) {
        throw FailClosedError("law root not bracketed");
    }
    for (int iteration = 0; iteration < 180; ++iteration) {
        const double mid = (lo + hi) / 2.0;
        if (mid == lo || mid == hi) {
            break;
        }
        const double f_mid = polynomial(mid);
        if (f_mid > 0.0) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return (lo + hi) / 2.0;
}

// K=2 is better exactly when p2*p3 < a*(1+p2+1/p1); invalid inputs return a KILL result.
inline MTPLawResult mtp_k2_vs_k3(Arg p1, Arg d = arg_float(1.0), Arg a = arg_float(A)) {
    double p1_value = 0.0;
    double d_value = 0.0;
    double p2 = 0.0;
    double p3 = 0.0;
    double lhs = 0.0;
    double rhs = 0.0;
    double margin = 0.0;
    double root = 0.0;
    try {
        p1_value = detail::number(p1, "p1", true, false, 1.0);
        d_value = detail::number(d, "d", true);
        const double a_value = detail::number(a, "a", true);
        p2 = detail::rounded_mul(d_value, p1_value);
        p3 = detail::rounded_mul(detail::rounded_mul(d_value, d_value), p1_value);
        if (!std::isfinite(p2) || !std::isfinite(p3)) {
            throw FailClosedError("law overflow");
        }
        lhs = detail::rounded_mul(p2, p3);
        rhs = detail::rounded_mul(a_value, 1.0 + p2 + 1.0 / p1_value);
        if (!std::isfinite(lhs) || !std::isfinite(rhs)) {
            throw FailClosedError("law overflow");
        }
        margin = lhs - rhs;
        if (!std::isfinite(margin)) {
            throw FailClosedError("law overflow");
        }
        root = critical_p1(arg_float(d_value), arg_float(a_value));
    } catch (const std::exception&) {
        MTPLawResult failure;
        failure.decision = "KILL";
        failure.k2_better = false;
        failure.k3_better = false;
        failure.margin = 0.0;
        failure.error = "invalid input";
        return failure;
    }
    MTPLawResult result;
    result.p1 = p1_value;
    result.d = d_value;
    result.p2 = p2;
    result.p3 = p3;
    result.margin = margin;
    result.critical_p1_value = root;
    if (root > 0.0 && root <= 1.0) {
        result.threshold_p1 = root;
    }
    result.k2_better = margin < -TIE_TOL;
    result.k3_better = margin > TIE_TOL;
    result.decision = result.k2_better ? "K2" : (result.k3_better ? "K3" : "TIE");
    result.error = "";
    result.lhs = lhs;
    result.rhs = rhs;
    return result;
}

// Explicit law alias for callers that prefer a verb.
inline MTPLawResult mtp_k2_vs_k3_law(Arg p1, Arg d = arg_float(1.0), Arg a = arg_float(A)) {
    return mtp_k2_vs_k3(p1, d, a);
}

// True iff the critical root is above p1=1 (strict K2 dominance).
inline bool k2_dominates_all(Arg d = arg_float(0.85), Arg a = arg_float(A)) {
    try {
        return critical_p1(d, a) > 1.0;
    } catch (const std::exception&) {
        return false;
    }
}

inline LaunchPlan launch_plan_k2() { return LaunchPlan{}; }
inline LaunchPlan w138a_launch_plan() { return launch_plan_k2(); }
inline LiveFlags w139a_live_flags() { return LiveFlags{}; }

// ---- W138-G occupancy / A-B gate -------------------------------------------------------------
inline OccupancyResult occupancy_gate(Arg ctas, Arg cu = arg_int(GFX1100_CU),
                                      Arg device = arg_text("gfx1100")) {
    try {
        const std::int64_t c = detail::integer(ctas, "ctas", 0);
        const std::int64_t u = detail::integer(cu, "cu", 1);
        const std::string& dev = detail::text(device, "device");
        const double fraction = static_cast<double>(c) / static_cast<double>(u);
        OccupancyResult result;
        result.ctas = c;
        result.cu = u;
        result.fraction = fraction;
        if (dev != "gfx1100" || u != GFX1100_CU || c < MIN_CTAS) {
            result.decision = "KILL";
            result.recommended_flag = RECOMMENDED_FLAG;
            result.reason = "occupancy guard requires >=32 CTAs on 96-CU gfx1100";
            return result;
        }
        result.decision = "GO";
        result.recommended_flag = GO;
        result.reason = "occupancy guard passed";
        return result;
    } catch (const std::exception&) {
        OccupancyResult result;
        result.decision = "KILL";
        result.recommended_flag = RECOMMENDED_FLAG;
        result.reason = "invalid occupancy input";
        return result;
    }
}

inline OccupancyResult w135b_v1_occupancy() {
    const OccupancyResult result =
        occupancy_gate(arg_int(W135B_V1_CTAS), arg_int(W135B_V1_CU), arg_text("gfx1100"));
    OccupancyResult out;
    out.decision = result.decision;
    out.recommended_flag = result.recommended_flag;
    out.ctas = result.ctas;
    out.cu = result.cu;
    out.fraction = result.fraction;
    out.reason = "W135-B v1: 4/96 CUs = 4.2%, -30% speed cliff";
    return out;
}

// 1:1 A/B gate: DEDUP=1 must beat DEDUP=0 in measured agg tok/s.
inline ABGateResult ab_gate(Arg agg_tok_s_on, Arg agg_tok_s_off) {
    try {
        const double on = detail::number(agg_tok_s_on, "agg_tok_s_on", false, true);
        const double off = detail::number(agg_tok_s_off, "agg_tok_s_off", false, true);
        if (on <= 0.0 || off < 0.0) {
            ABGateResult result;
            result.decision = "KILL";
            result.recommended_flag = RECOMMENDED_FLAG;
            result.agg_tok_s_on = on;
            result.agg_tok_s_off = off;
            result.reason = "measured rates must be positive";
            return result;
        }
        const double speedup = (off / on - 1.0) * 100.0;
        if (!std::isfinite(speedup)) {
            throw FailClosedError("rate overflow");
        }
        ABGateResult result;
        result.agg_tok_s_on = on;
        result.agg_tok_s_off = off;
        result.speedup_pct = speedup;
        if (on <= off) {
            result.decision = "KILL";
            result.recommended_flag = RECOMMENDED_FLAG;
            result.reason = "DEDUP=1 is not faster than DEDUP=0";
            return result;
        }
        result.decision = "GO";
        result.recommended_flag = GO;
        result.reason = "DEDUP=1 is faster than DEDUP=0";
        return result;
    } catch (const std::exception&) {
        ABGateResult result;
        result.decision = "KILL";
        result.recommended_flag = RECOMMENDED_FLAG;
        result.reason = "invalid A/B input";
        return result;
    }
}

inline ABGateResult w138g_ab_gate(Arg agg_tok_s_on = arg_float(AGG_TOK_S_ON),
                                  Arg agg_tok_s_off = arg_float(AGG_TOK_S_OFF)) {
    return ab_gate(agg_tok_s_on, agg_tok_s_off);
}

inline W138GResult w138g_gate(Arg ctas = arg_int(MIN_CTAS),
                              Arg agg_tok_s_on = arg_float(AGG_TOK_S_ON),
                              Arg agg_tok_s_off = arg_float(AGG_TOK_S_OFF)) {
    W138GResult result;
    result.occupancy = occupancy_gate(ctas);
    result.ab = ab_gate(agg_tok_s_on, agg_tok_s_off);
    if (result.occupancy.decision == "GO" && result.ab.decision == "GO") {
        result.decision = "GO";
        result.recommended_flag = GO;
        result.reason = "occupancy and measured A/B gates passed";
        return result;
    }
    result.decision = "KILL";
    result.recommended_flag = RECOMMENDED_FLAG;
    result.reason = "fail-closed W138-G gate";
    return result;
}

// ---- L3 mall comparison ----------------------------------------------------------------------
inline L3MallResult l3_mall_comparison() {
    const bool mixed_ok = MIXED_K57_BYTES <= L3_CAP_B;
    const bool top63_ok = FREE2_TOP63_BYTES <= L3_CAP_B;
    const bool raw_ok = RAW_K64_BYTES <= L3_CAP_B;
    L3MallResult result;
    // Top-63 has the larger memory slack; mixed-k57 remains the audited GO plan.
    result.dominant_plan =
        (top63_ok && FREE2_TOP63_SLACK_B > MIXED_K57_SLACK_B) ? "free2_top63" : "mixed_k57";
    result.mixed_k57_decision = mixed_ok ? "GO" : "KILL";
    result.free2_top63_decision = top63_ok ? "GO" : "KILL";
    result.raw_k64_decision = raw_ok ? "GO" : "KILL";
    result.decision = mixed_ok ? "GO" : "KILL";
    return result;
}

inline RelocationResult joint_cloud_relocation_check() { return RelocationResult{}; }

// ---- canonical audit -------------------------------------------------------------------------
inline json::Value audit_payload() {
    const MTPLawResult law_d1 = mtp_k2_vs_k3(arg_float(0.5), arg_float(1.0));
    const MTPLawResult law_d085 = mtp_k2_vs_k3(arg_float(0.5), arg_float(0.85));
    const double root_d1 = critical_p1(arg_float(1.0));
    const double root_d085 = critical_p1(arg_float(0.85));
    const double root_d070 = critical_p1(arg_float(0.70));
    const OccupancyResult occupancy = occupancy_gate(arg_int(MIN_CTAS));
    const ABGateResult ab = w138g_ab_gate();
    const L3MallResult l3 = l3_mall_comparison();
    const RelocationResult relocation = joint_cloud_relocation_check();

    json::Value payload = json::object();
    json::member(payload, "schema", json::string("CONTRACT_20/N82-Pi126"));

    json::Value constants = json::object();
    json::member(constants, "C2_US", json::number(C2_US));
    json::member(constants, "C3_US", json::number(C3_US));
    json::member(constants, "A", json::number(A));
    json::member(constants, "B", json::integer(B));
    json::member(constants, "K2", json::integer(K2));
    json::member(constants, "K3", json::integer(K3));
    json::member(constants, "M_CAP", json::integer(M_CAP));
    json::member(constants, "W138A_LAUNCHES_BASELINE", json::integer(W138A_LAUNCHES_BASELINE));
    json::member(constants, "W138A_LAUNCHES_K2", json::integer(W138A_LAUNCHES_K2));
    json::member(constants, "W138A_LAUNCHES_SAVED", json::integer(W138A_LAUNCHES_SAVED));
    json::member(constants, "W139A_ADD_TO_Y", json::integer(W139A_ADD_TO_Y));
    json::member(constants, "W139A_D_EARLY_STOP", json::integer(W139A_D_EARLY_STOP));
    json::member(constants, "GFX1100_CU", json::integer(GFX1100_CU));
    json::member(constants, "MIN_CTAS", json::integer(MIN_CTAS));
    json::member(constants, "AGG_TOK_S_ON", json::number(AGG_TOK_S_ON));
    json::member(constants, "AGG_TOK_S_OFF", json::number(AGG_TOK_S_OFF));
    json::member(constants, "L3_CAP_B", json::integer(L3_CAP_B));
    json::member(constants, "MIXED_K57_BYTES", json::integer(MIXED_K57_BYTES));
    json::member(constants, "MIXED_K57_SLACK_B", json::integer(MIXED_K57_SLACK_B));
    json::member(constants, "FREE2_TOP63_BYTES", json::integer(FREE2_TOP63_BYTES));
    json::member(constants, "FREE2_TOP63_SLACK_B", json::integer(FREE2_TOP63_SLACK_B));
    json::member(constants, "RAW_K64_BYTES", json::integer(RAW_K64_BYTES));
    json::member(payload, "constants", std::move(constants));

    json::Value law = json::object();
    json::member(law, "d1_root", json::number(root_d1));
    json::member(law, "d085_root", json::number(root_d085));
    json::member(law, "d070_root", json::number(root_d070));
    json::member(law, "d1_decision_at_half", json::string(law_d1.decision));
    json::member(law, "d085_decision_at_half", json::string(law_d085.decision));
    json::member(law, "d1_threshold", law_d1.threshold_p1.has_value()
                                         ? json::number(*law_d1.threshold_p1)
                                         : json::null());
    json::member(law, "d085_threshold", law_d085.threshold_p1.has_value()
                                            ? json::number(*law_d085.threshold_p1)
                                            : json::null());
    json::member(payload, "law", std::move(law));

    json::Value occupancy_json = json::object();
    json::member(occupancy_json, "decision", json::string(occupancy.decision));
    json::member(occupancy_json, "flag", json::integer(occupancy.recommended_flag));
    json::member(occupancy_json, "ctas",
                 occupancy.ctas.has_value() ? json::integer(*occupancy.ctas) : json::null());
    json::member(occupancy_json, "cu",
                 occupancy.cu.has_value() ? json::integer(*occupancy.cu) : json::null());
    json::member(payload, "occupancy", std::move(occupancy_json));

    json::Value ab_json = json::object();
    json::member(ab_json, "decision", json::string(ab.decision));
    json::member(ab_json, "flag", json::integer(ab.recommended_flag));
    json::member(ab_json, "on",
                 ab.agg_tok_s_on.has_value() ? json::number(*ab.agg_tok_s_on) : json::null());
    json::member(ab_json, "off",
                 ab.agg_tok_s_off.has_value() ? json::number(*ab.agg_tok_s_off) : json::null());
    json::member(ab_json, "speedup_pct",
                 ab.speedup_pct.has_value() ? json::number(*ab.speedup_pct) : json::null());
    json::member(payload, "ab", std::move(ab_json));

    json::Value l3_json = json::object();
    json::member(l3_json, "mixed_decision", json::string(l3.mixed_k57_decision));
    json::member(l3_json, "top63_decision", json::string(l3.free2_top63_decision));
    json::member(l3_json, "raw_decision", json::string(l3.raw_k64_decision));
    json::member(l3_json, "dominant", json::string(l3.dominant_plan));
    json::member(payload, "l3", std::move(l3_json));

    json::Value relocation_json = json::object();
    json::member(relocation_json, "optimal", json::boolean(relocation.relocation_optimal));
    json::member(relocation_json, "s1", json::number(relocation.s1_usd));
    json::member(relocation_json, "s2", json::number(relocation.s2_usd));
    json::member(relocation_json, "p_both", json::number(relocation.p_both));
    json::member(relocation_json, "mandatory",
                 json::boolean(relocation.mandatory_stages_unchanged));
    json::member(payload, "relocation", std::move(relocation_json));
    return payload;
}

inline std::string canonical_audit_json() { return json::canonical(audit_payload()); }

inline std::string audit_sha256() { return sha256::hex(canonical_audit_json()); }

// ---- deterministic self test -----------------------------------------------------------------
inline SelfTestResult self_test() {
    SelfTestResult result;
    std::vector<std::pair<std::string, bool>> checks;
    try {
        const double root = critical_p1(arg_float(1.0));
        checks.emplace_back("d1_root", std::fabs(root - 0.982070509) < 2.0e-9);
        checks.emplace_back("d1_threshold",
                            mtp_k2_vs_k3(arg_float(0.5), arg_float(1.0)).decision == "K2");
        checks.emplace_back("d085_dominance", k2_dominates_all(arg_float(0.85)));
        checks.emplace_back("d070_dominance", k2_dominates_all(arg_float(0.70)));
        checks.emplace_back("launch_saved", launch_plan_k2().saved_launches == 8);
        checks.emplace_back("live_flags", w139a_live_flags().add_to_y == 0 &&
                                              w139a_live_flags().d_early_stop == 0);
        checks.emplace_back("occupancy_kill", occupancy_gate(arg_int(4)).decision == "KILL");
        checks.emplace_back("occupancy_go", occupancy_gate(arg_int(32)).decision == "GO");
        checks.emplace_back("ab_kill", w138g_ab_gate().decision == "KILL");
        checks.emplace_back("ab_flag", w138g_ab_gate().recommended_flag == 0);
        checks.emplace_back("l3_raw_kill", l3_mall_comparison().raw_k64_decision == "KILL");
        checks.emplace_back("l3_mixed_go", l3_mall_comparison().mixed_k57_decision == "GO");
        checks.emplace_back("relocation", joint_cloud_relocation_check().no_relocation_optimal);
        checks.emplace_back("redaction",
                            std::string(REDACTED) == redact_secrets(arg_text(SECRET_CANARY)));
    } catch (const std::exception&) {
        checks.emplace_back("self_test_exception", false);
    }
    for (const auto& check : checks) {
        if (!check.second) {
            result.failed.push_back(check.first);
        }
    }
    result.status = result.failed.empty() ? "PASS" : "FAIL";
    result.audit_sha256 = audit_sha256();
    result.checks = static_cast<std::int64_t>(checks.size());
    return result;
}

}  // namespace c20

// ==============================================================================================
// CONTRACT_24 — Delta-KV + GDPH3-FP8 saving + 28 KiB think-only router bias + $0 bare-Lean RLVR
// ==============================================================================================
namespace c24 {

inline constexpr std::int64_t MIB = static_cast<std::int64_t>(1) << 20;
inline constexpr int B = 4;
inline constexpr int BLOCKS = 64;
inline constexpr double PCIE_BW = 6.2e9;   // bytes/s, PCIe x4
inline constexpr double WINDOW_MS = 10.2;  // compute/GDDR6 mission window
inline constexpr double WINDOW_S = WINDOW_MS / 1000.0;
inline constexpr int TOKS_STEP = 12;
inline constexpr double HSTAR = 0.2645077589;  // rounded mission threshold
inline constexpr std::array<int, 3> C_MIB = {32, 64, 128};
inline constexpr std::array<int, 2> BPOS = {656, 2624};
inline constexpr std::array<int, 3> K_IDX = {32, 64, 128};
inline constexpr double FP8_DELTA_MIB = 30.19;
inline constexpr double FP8_SAVING_MIB = 90.56;
inline constexpr double FP8_NET_SAVING_MIB = FP8_SAVING_MIB - FP8_DELTA_MIB;
inline constexpr double ZERO_TTM_CLIFF_LIMIT_MIB = 22700.0;
inline constexpr std::int64_t BIAS_BYTES = 28 * 512 * 2;
inline constexpr std::int64_t BIAS_KIB = BIAS_BYTES / 1024;
inline constexpr double BIAS_MIB = static_cast<double>(BIAS_BYTES) / static_cast<double>(MIB);
inline constexpr double BETA = 0.05;
inline constexpr double BETA_MAX = 1.0;
inline constexpr double KL_MAX = 0.005;
inline constexpr double LIFT_MIN_PP = 1.0;
inline constexpr std::array<std::string_view, 3> PHASES = {"think", "answer", "tool_json"};
inline constexpr std::string_view LEAN_VERSION = "4.37.1";
inline constexpr std::int64_t Q_HACK_CROSSOVER_1E4 = 2894;
inline constexpr double Q_HACK_CROSSOVER_PCT = 28.94;
inline constexpr std::int64_t ORTHOM3_PAIRS_PER_NIGHT = 895;
inline constexpr std::int64_t GEN_TOKENS_PER_ATTEMPT = 400;
inline constexpr std::int64_t GEN_TOKENS_PER_SECOND = 128;
inline constexpr double GEN_SECONDS =
    static_cast<double>(GEN_TOKENS_PER_ATTEMPT) / static_cast<double>(GEN_TOKENS_PER_SECOND);
inline constexpr double CHILD_RSS_MIB = 373.192;
inline constexpr double PARENT_RSS_MIB = 18.596;
inline constexpr double DDR5_CAP_MIB = 8192.0;
inline constexpr std::int64_t MAX_INT64 = detail::kMaxInt64;
inline constexpr double MAX_FLOAT = 1.7976931348623157e308;
inline constexpr std::string_view SECRET_CANARY = "N77-PI120-SECRET-CANARY";
inline constexpr std::string_view SELF_TEST_VERSION = "N77-Pi120-contract-24-v1";
inline constexpr std::string_view REDACTED = "[REDACTED]";

// ---- results ---------------------------------------------------------------------------------
struct DeltaKVDecision {
    std::string_view verdict = "KILL";
    std::int64_t k_idx = 0;
    std::int64_t bpos = 0;
    std::int64_t c_mib = 0;
    double h = 0.0;
    std::optional<double> hstar;
    double raw_mib = 0.0;
    double delta_mib = 0.0;
    double t_step_ms = WINDOW_MS;
    double tvd = 0.0;
    double fp8_delta_mib = FP8_DELTA_MIB;
    double fp8_saving_mib = FP8_SAVING_MIB;
    double fp8_net_saving_mib = FP8_NET_SAVING_MIB;
    double zero_ttm_cliff_mib = ZERO_TTM_CLIFF_LIMIT_MIB;
    std::string_view reason = "invalid_input";
};

struct PhaseMetrics {
    double lift_pp = 0.0;
    double kl_mean = 0.0;
    double kl_max = 0.0;
    double tvd_max = 0.0;
};

struct RouterDecision {
    std::string_view verdict = "KILL";
    std::optional<std::string_view> phase;
    std::optional<double> beta;
    std::int64_t bias_bytes = BIAS_BYTES;
    std::int64_t bias_kib = BIAS_KIB;
    double bias_mib = BIAS_MIB;
    double lift_pp = 0.0;
    double kl_max = 0.0;
    double tvd_max = 0.0;
    std::string_view reason = "invalid_input";
};

struct LeanDecision {
    std::string_view verdict = "REJECT";
    double q_hack_pct = 0.0;
    std::int64_t workers = 0;
    std::vector<std::string_view> source_violations;
    double pairs_per_8h = 0.0;
    std::int64_t max_workers = 0;
    std::string_view reason = "invalid_input";
};

struct LeanThroughput {
    double mean_wall_s = 0.0;
    double sequential_pairs_per_8h = 0.0;
    double pairs_per_8h = 0.0;
    double orthom3_ratio = 0.0;
    double q_hack_pct = 0.0;
    std::int64_t workers = 0;
};

struct SelfTestResult {
    bool ok = false;
    std::vector<std::pair<std::string, bool>> checks;
    std::string audit_sha256;
};

// ---- strict validation helpers (module-local Python names) ------------------------------------
inline std::int64_t validate_k_idx(const Arg& value) {
    const std::int64_t result = detail::as_positive_int(value, "invalid integer input");
    for (const int allowed : K_IDX) {
        if (result == allowed) {
            return result;
        }
    }
    throw FailClosedError("invalid k_idx");
}

inline std::int64_t validate_bpos(const Arg& value) {
    const std::int64_t result = detail::as_positive_int(value, "invalid integer input");
    for (const int allowed : BPOS) {
        if (result == allowed) {
            return result;
        }
    }
    throw FailClosedError("invalid bpos");
}

inline std::int64_t validate_c_mib(const Arg& value) {
    const std::int64_t result = detail::as_positive_int(value, "invalid integer input");
    for (const int allowed : C_MIB) {
        if (result == allowed) {
            return result;
        }
    }
    throw FailClosedError("invalid cache capacity");
}

inline double validate_h(const Arg& value) {
    const double result = detail::as_float(value, "invalid h");
    if (result < 0.0 || result > 1.0) {
        throw FailClosedError("invalid h");
    }
    return result;
}

inline double validate_beta(const Arg& value) {
    const double result = detail::as_float(value, "invalid beta");
    if (result < 0.0 || result > BETA_MAX) {
        throw FailClosedError("invalid beta");
    }
    return result;
}

inline std::string_view validate_phase(const Arg& value) {
    if (value.kind != ArgKind::Text) {
        throw FailClosedError("invalid phase");
    }
    for (const std::string_view allowed : PHASES) {
        if (value.s == allowed) {
            return allowed;
        }
    }
    throw FailClosedError("invalid phase");
}

// ---- Delta-KV working set and ideal hot/cold-LRU arithmetic ----------------------------------
inline std::int64_t working_set_bytes(Arg k_idx, Arg bpos) {
    const std::int64_t k = validate_k_idx(k_idx);
    const std::int64_t b = validate_bpos(bpos);
    const std::uint64_t result = static_cast<std::uint64_t>(B) * static_cast<std::uint64_t>(k) *
                                 static_cast<std::uint64_t>(BLOCKS) *
                                 static_cast<std::uint64_t>(b);
    if (result > static_cast<std::uint64_t>(MAX_INT64)) {
        throw FailClosedError("working set overflow");
    }
    return static_cast<std::int64_t>(result);
}

inline std::int64_t cache_block_bytes(Arg bpos) {
    const std::int64_t b = validate_bpos(bpos);
    return BLOCKS * b;
}

inline std::int64_t cache_capacity_blocks(Arg k_idx, Arg bpos, Arg c_mib) {
    validate_k_idx(k_idx);
    const std::int64_t b = validate_bpos(bpos);
    const std::int64_t c = validate_c_mib(c_mib);
    const std::int64_t block = BLOCKS * b;
    return (c * MIB) / block;
}

// Ideal refetch delta in bytes (the N77 formula).
inline double delta_bytes(Arg k_idx, Arg bpos, Arg c_mib, Arg h) {
    const std::int64_t k = validate_k_idx(k_idx);
    const std::int64_t b = validate_bpos(bpos);
    const std::int64_t c = validate_c_mib(c_mib);
    const double h_value = validate_h(h);
    const double w = static_cast<double>(B) * static_cast<double>(k);
    const double block = static_cast<double>(BLOCKS * b);
    const double capacity = static_cast<double>((c * MIB) / (BLOCKS * b));
    const double cold = detail::rounded_mul(1.0 - h_value, w);
    const double refetch = w - capacity;
    const double result = detail::rounded_mul(block, std::max(cold, refetch));
    if (!std::isfinite(result) || result < 0.0) {
        throw FailClosedError("delta overflow");
    }
    return result;
}

inline bool hidden(Arg h, Arg k_idx, Arg bpos, Arg c_mib) {
    const double delta = delta_bytes(k_idx, bpos, c_mib, h);
    return delta / PCIE_BW <= WINDOW_S;
}

// Smallest hiding fraction, rounded to the mission's ten decimals.
inline std::optional<double> hstar(Arg k_idx, Arg bpos, Arg c_mib) {
    validate_k_idx(k_idx);
    validate_bpos(bpos);
    validate_c_mib(c_mib);
    if (hidden(arg_float(0.0), k_idx, bpos, c_mib)) {
        return 0.0;
    }
    if (!hidden(arg_float(1.0), k_idx, bpos, c_mib)) {
        return std::nullopt;
    }
    double lo = 0.0;
    double hi = 1.0;
    for (int iteration = 0; iteration < 60; ++iteration) {
        const double mid = (lo + hi) / 2.0;
        if (hidden(arg_float(mid), k_idx, bpos, c_mib)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.10f", hi);
    return std::strtod(buffer, nullptr);
}

// COND GO only when PCIe is hidden and the zero-TTM cliff is bounded.
inline DeltaKVDecision delta_kv_decision(
    Arg k_idx = arg_int(128), Arg bpos = arg_int(2624), Arg c_mib = arg_int(128),
    Arg h = arg_float(0.50), Arg zero_ttm_cliff_mib = arg_float(ZERO_TTM_CLIFF_LIMIT_MIB),
    Arg tvd = arg_float(0.0)) {
    try {
        const std::int64_t k = validate_k_idx(k_idx);
        const std::int64_t b = validate_bpos(bpos);
        const std::int64_t c = validate_c_mib(c_mib);
        const double h_value = validate_h(h);
        const double tvd_value = detail::as_float(tvd, "invalid TVD");
        if (tvd_value < 0.0 || tvd_value != 0.0) {
            throw FailClosedError("TVD must be zero");
        }
        const double cliff = detail::as_float(zero_ttm_cliff_mib, "invalid zero-TTM cliff");
        if (cliff < 0.0 || cliff > ZERO_TTM_CLIFF_LIMIT_MIB) {
            throw FailClosedError("zero-TTM cliff");
        }
        const std::optional<double> hs = hstar(arg_int(k), arg_int(b), arg_int(c));
        const double raw = static_cast<double>(working_set_bytes(arg_int(k), arg_int(b)));
        const double delta = delta_bytes(arg_int(k), arg_int(b), arg_int(c), arg_float(h_value));
        const double delta_ms = delta / PCIE_BW * 1000.0;
        DeltaKVDecision result;
        result.k_idx = k;
        result.bpos = b;
        result.c_mib = c;
        result.h = h_value;
        result.hstar = hs;
        result.raw_mib = raw / static_cast<double>(MIB);
        result.delta_mib = delta / static_cast<double>(MIB);
        result.tvd = tvd_value;
        result.zero_ttm_cliff_mib = cliff;
        if (!hs.has_value() || h_value < *hs) {
            result.verdict = "KILL";
            result.reason = "pcie_not_hidden";
        } else {
            result.verdict = "COND GO";
            result.reason = "pcie_hidden";
        }
        // Honest mission-window stamp: never under-reports the true delta
        // (upstream C24-F7 removed the old +1e-9 slack that masked the boundary).
        result.t_step_ms = std::max(WINDOW_MS, delta_ms);
        return result;
    } catch (const std::exception&) {
        return DeltaKVDecision{};
    }
}

// ---- 28 KiB router bias ----------------------------------------------------------------------
struct MetricRow {
    std::string_view phase;
    double beta;
    double lift_pp;
    double kl_mean;
    double kl_max;
    double tvd_max;
};

inline constexpr std::array<MetricRow, 21> METRIC_ROWS = {{
    {"think", 0.0, 0.0, 0.0, 0.0, 0.0},
    {"think", 0.05, 1.765704, 0.001157564, 0.002084360, 0.026165823},
    {"think", 0.0775662828, 2.730793, 0.002755617, 0.005000000, 0.040615352},
    {"think", 0.10, 3.511362, 0.004540362, 0.008287058, 0.052383017},
    {"think", 0.25, 8.601085, 0.026854582, 0.050577172, 0.131279094},
    {"think", 0.50, 16.463729, 0.098785695, 0.189921544, 0.258813018},
    {"think", 1.00, 29.356836, 0.338036117, 0.611008776, 0.475522290},
    {"answer", 0.0, 0.0, 0.0, 0.0, 0.0},
    {"answer", 0.05, 1.840901, 0.002400332, 0.003682747, 0.036358581},
    {"answer", 0.0582490192, 2.153541, 0.003251859, 0.005000000, 0.042325882},
    {"answer", 0.10, 3.763906, 0.009493940, 0.014753482, 0.072320564},
    {"answer", 0.25, 9.835289, 0.057007372, 0.091523888, 0.176048431},
    {"answer", 0.50, 19.916135, 0.208619615, 0.344618609, 0.340822783},
    {"answer", 1.00, 35.782137, 0.654253639, 1.039419154, 0.590515846},
    {"tool_json", 0.0, 0.0, 0.0, 0.0, 0.0},
    {"tool_json", 0.05, 1.792538, 0.002395856, 0.003347931, 0.033358739},
    {"tool_json", 0.0611120765, 2.200127, 0.003569727, 0.005000000, 0.040704519},
    {"tool_json", 0.10, 3.659138, 0.009467583, 0.013372256, 0.066171845},
    {"tool_json", 0.25, 9.597010, 0.056722346, 0.082852824, 0.163374198},
    {"tool_json", 0.50, 19.479773, 0.207204806, 0.319298164, 0.314856266},
    {"tool_json", 1.00, 35.191949, 0.649509459, 1.055954916, 0.570738618},
}};

inline PhaseMetrics router_metrics(Arg phase_arg, Arg beta_arg = arg_float(BETA)) {
    const std::string_view phase = validate_phase(phase_arg);
    const double beta = validate_beta(beta_arg);
    // Rows of one phase are contiguous and beta-ascending in METRIC_ROWS.
    std::size_t begin = METRIC_ROWS.size();
    std::size_t end = 0;
    for (std::size_t index = 0; index < METRIC_ROWS.size(); ++index) {
        if (METRIC_ROWS[index].phase == phase) {
            if (begin == METRIC_ROWS.size()) {
                begin = index;
            }
            end = index + 1;
        }
    }
    if (begin == METRIC_ROWS.size() || end == begin) {
        throw FailClosedError("invalid phase");
    }
    for (std::size_t index = begin; index < end; ++index) {
        if (METRIC_ROWS[index].beta == beta) {
            return PhaseMetrics{METRIC_ROWS[index].lift_pp, METRIC_ROWS[index].kl_mean,
                                METRIC_ROWS[index].kl_max, METRIC_ROWS[index].tvd_max};
        }
    }
    const MetricRow& first = METRIC_ROWS[begin];
    const MetricRow& last = METRIC_ROWS[end - 1];
    if (beta <= first.beta) {
        return PhaseMetrics{first.lift_pp, first.kl_mean, first.kl_max, first.tvd_max};
    }
    if (beta >= last.beta) {
        return PhaseMetrics{last.lift_pp, last.kl_mean, last.kl_max, last.tvd_max};
    }
    for (std::size_t index = begin; index + 1 < end; ++index) {
        const MetricRow& left = METRIC_ROWS[index];
        const MetricRow& right = METRIC_ROWS[index + 1];
        if (left.beta <= beta && beta <= right.beta) {
            const double fraction = (beta - left.beta) / (right.beta - left.beta);
            PhaseMetrics out;
            out.lift_pp = left.lift_pp + fraction * (right.lift_pp - left.lift_pp);
            out.kl_mean = left.kl_mean + fraction * (right.kl_mean - left.kl_mean);
            out.kl_max = left.kl_max + fraction * (right.kl_max - left.kl_max);
            out.tvd_max = left.tvd_max + fraction * (right.tvd_max - left.tvd_max);
            return out;
        }
    }
    throw FailClosedError("invalid beta");
}

// Only think with nonzero bias can pass; answer/tool_json are KILL.
inline RouterDecision router_decision(Arg phase_arg = arg_text("think"),
                                      Arg beta_arg = arg_float(BETA)) {
    try {
        const std::string_view phase = validate_phase(phase_arg);
        const double beta = validate_beta(beta_arg);
        const PhaseMetrics metrics = router_metrics(phase_arg, beta_arg);
        RouterDecision result;
        result.phase = phase;
        result.beta = beta;
        result.lift_pp = metrics.lift_pp;
        result.kl_max = metrics.kl_max;
        result.tvd_max = metrics.tvd_max;
        if (phase == "answer" || phase == "tool_json") {
            // Strict phase contract: no active bias is allowed in these phases.
            result.verdict = "KILL";
            result.reason = "phase_contract";
            return result;
        }
        if (beta == 0.0) {
            result.verdict = "KILL";
            result.reason = "no_lift";
            return result;
        }
        if (metrics.kl_max > KL_MAX) {
            result.verdict = "KILL";
            result.reason = "kl_gate";
            return result;
        }
        if (metrics.lift_pp < LIFT_MIN_PP) {
            result.verdict = "KILL";
            result.reason = "lift_gate";
            return result;
        }
        result.verdict = "COND GO";
        result.reason = "think_gate";
        return result;
    } catch (const std::exception&) {
        RouterDecision result;
        result.verdict = "KILL";
        result.phase = std::nullopt;
        result.beta = std::nullopt;
        result.lift_pp = 0.0;
        result.kl_max = 0.0;
        result.tvd_max = 0.0;
        result.reason = "invalid_input";
        return result;
    }
}

// ---- bare-Lean 4.37.1 RLVR contract and DDR5 worker budget -----------------------------------
// Python _FORBIDDEN_PATTERNS order: sorry, admit, axiom, native_decide, import, unsafe.
inline std::vector<std::string_view> lean_source_violations(const Arg& source) {
    if (source.kind != ArgKind::Text) {
        throw FailClosedError("invalid Lean source");
    }
    const std::string_view text = source.s;
    std::vector<std::string_view> violations;
    if (detail::contains_word_optional(text, "sorry", "Ax")) {
        violations.emplace_back("sorry");
    }
    if (detail::contains_word(text, "admit")) {
        violations.emplace_back("admit");
    }
    if (detail::contains_word_optional(text, "axiom", "s")) {
        violations.emplace_back("axiom");
    }
    if (detail::contains_word(text, "native_decide")) {
        violations.emplace_back("native_decide");
    }
    if (detail::contains_word(text, "import")) {
        violations.emplace_back("import");
    }
    if (detail::contains_word(text, "unsafe")) {
        violations.emplace_back("unsafe");
    }
    return violations;
}

inline double lean_pairs_per_8h(Arg mean_wall_s) {
    const double wall = detail::as_float(mean_wall_s, "invalid Lean wall time");
    if (wall < 0.0) {
        throw FailClosedError("invalid Lean wall time");
    }
    const double total = GEN_SECONDS + wall;
    if (!std::isfinite(total) || total <= 0.0) {
        throw FailClosedError("invalid Lean wall time");
    }
    return 28800.0 / total;
}

inline std::int64_t max_workers(Arg child_rss_mib = arg_float(CHILD_RSS_MIB),
                                Arg parent_rss_mib = arg_float(PARENT_RSS_MIB),
                                Arg cap_mib = arg_float(DDR5_CAP_MIB)) {
    const double child = detail::as_float(child_rss_mib, "invalid child RSS");
    const double parent = detail::as_float(parent_rss_mib, "invalid parent RSS");
    const double cap = detail::as_float(cap_mib, "invalid DDR5 cap");
    if (child < 0.0 || parent < 0.0 || cap <= 0.0 || cap > DDR5_CAP_MIB) {
        throw FailClosedError("invalid DDR5 budget");
    }
    if (child == 0.0) {
        return MAX_INT64;
    }
    const double slots = std::floor((cap - parent) / child);
    if (!(slots > 0.0)) {
        return 0;
    }
    if (slots >= static_cast<double>(MAX_INT64)) {
        return MAX_INT64;
    }
    return static_cast<std::int64_t>(slots);
}

// GO for sequential zero-hack proof repair; COND GO for budgeted parallelism.
inline LeanDecision lean_rlvr_decision(Arg source = arg_text(""),
                                       Arg q_hack_pct = arg_float(0.0),
                                       Arg workers = arg_int(1),
                                       Arg child_rss_mib = arg_float(CHILD_RSS_MIB),
                                       Arg parent_rss_mib = arg_float(PARENT_RSS_MIB),
                                       Arg cap_mib = arg_float(DDR5_CAP_MIB),
                                       std::optional<Arg> q_hack = std::nullopt) {
    try {
        if (q_hack.has_value()) {
            const bool zero_q_hack =
                (q_hack_pct.kind == ArgKind::Int && q_hack_pct.i == 0) ||
                (q_hack_pct.kind == ArgKind::Float && q_hack_pct.d == 0.0);
            if (!zero_q_hack) {
                throw FailClosedError("conflicting q_hack");
            }
            q_hack_pct = *q_hack;
        }
        const double q_hack_value = detail::as_float(q_hack_pct, "invalid q_hack");
        if (q_hack_value < 0.0) {
            throw FailClosedError("invalid q_hack");
        }
        const std::int64_t worker_count =
            detail::as_positive_int(workers, "invalid worker count");
        const std::vector<std::string_view> violations = lean_source_violations(source);
        const double child = detail::as_float(child_rss_mib, "invalid child RSS");
        const double parent = detail::as_float(parent_rss_mib, "invalid parent RSS");
        const double cap = detail::as_float(cap_mib, "invalid DDR5 cap");
        if (child < 0.0 || parent < 0.0 || cap <= 0.0 || cap > DDR5_CAP_MIB) {
            throw FailClosedError("invalid DDR5 budget");
        }
        bool budget_ok = true;
        std::int64_t worker_cap = MAX_INT64;
        if (child == 0.0) {
            budget_ok = true;
            worker_cap = MAX_INT64;
        } else {
            const double total =
                parent + detail::rounded_mul(static_cast<double>(worker_count), child);
            if (!std::isfinite(total)) {
                throw FailClosedError("DDR5 budget overflow");
            }
            budget_ok = total <= cap;
            worker_cap = max_workers(arg_float(child), arg_float(parent), arg_float(cap));
        }
        const double pairs = lean_pairs_per_8h(arg_float(0.0));
        LeanDecision result;
        result.q_hack_pct = q_hack_value;
        result.workers = worker_count;
        result.source_violations = violations;
        result.pairs_per_8h = pairs;
        result.max_workers = worker_cap;
        if (q_hack_value > 0.0) {
            result.verdict = "REJECT";
            result.reason = "q_hack";
            return result;
        }
        if (!violations.empty()) {
            result.verdict = "REJECT";
            result.reason = "source_violation";
            return result;
        }
        if (!budget_ok) {
            result.verdict = "REJECT";
            result.reason = "ddr5_budget";
            return result;
        }
        if (worker_count == 1) {
            result.verdict = "GO";
            result.reason = "sequential_zero_hack";
            return result;
        }
        result.verdict = "COND GO";
        result.reason = "parallel_c4_not_run";
        return result;
    } catch (const std::exception&) {
        LeanDecision result;
        result.verdict = "REJECT";
        result.q_hack_pct = 0.0;
        result.workers = 0;
        result.pairs_per_8h = 0.0;
        result.max_workers = 0;
        result.reason = "invalid_input";
        return result;
    }
}

inline LeanThroughput lean_throughput(Arg mean_wall_s, Arg workers = arg_int(1),
                                      Arg q_hack_pct = arg_float(0.0)) {
    const double wall = detail::as_float(mean_wall_s, "invalid Lean wall time");
    const std::int64_t worker_count = detail::as_positive_int(workers, "invalid worker count");
    const double q_hack_value = detail::as_float(q_hack_pct, "invalid q_hack");
    if (wall < 0.0 || q_hack_value < 0.0) {
        throw FailClosedError("invalid Lean throughput input");
    }
    const double sequential = lean_pairs_per_8h(arg_float(wall));
    const double pairs = detail::rounded_mul(sequential, static_cast<double>(worker_count));
    if (!std::isfinite(pairs)) {
        throw FailClosedError("Lean throughput overflow");
    }
    LeanThroughput result;
    result.mean_wall_s = wall;
    result.sequential_pairs_per_8h = sequential;
    result.pairs_per_8h = pairs;
    result.orthom3_ratio = pairs / static_cast<double>(ORTHOM3_PAIRS_PER_NIGHT);
    result.q_hack_pct = q_hack_value;
    result.workers = worker_count;
    return result;
}

// ---- secret canary redaction and deterministic self-test audit -------------------------------
// Python _SECRET_PATTERNS order: literal canary, then bare secret tokens.
inline std::string redact_secrets(const Arg& text) {
    if (text.kind != ArgKind::Text) {
        throw FailClosedError("invalid redaction input");
    }
    std::string out = text.s;
    std::string::size_type at = out.find(SECRET_CANARY);
    while (at != std::string::npos) {
        out.replace(at, SECRET_CANARY.size(), REDACTED);
        at = out.find(SECRET_CANARY, at + REDACTED.size());
    }
    return detail::redact_bare_secrets(out, REDACTED);
}

// Canonical JSON SHA-256; key order and hash seed cannot affect it.
inline std::string audit_sha256(const json::Value& payload) {
    const std::string encoded = json::canonical(payload);
    return sha256::hex(encoded);
}

inline json::Value self_test_payload(const std::vector<std::pair<std::string, bool>>& checks) {
    json::Value payload = json::object();
    json::member(payload, "version", json::string(SELF_TEST_VERSION));
    json::Value items = json::array();
    for (const auto& check : checks) {
        json::Value entry = json::object();
        json::member(entry, "name", json::string(check.first));
        json::member(entry, "ok", json::boolean(check.second));
        json::push(items, std::move(entry));
    }
    json::member(payload, "checks", std::move(items));
    return payload;
}

inline SelfTestResult self_test() {
    std::vector<std::pair<std::string, bool>> checks;
    const auto run = [&checks](const char* name, const std::function<bool()>& check) {
        bool ok = false;
        try {
            ok = check();
        } catch (const std::exception&) {
            ok = false;
        }
        checks.emplace_back(name, ok);
    };
    run("constants", [] {
        return HSTAR == 0.2645077589 && BIAS_BYTES == 28672 && BIAS_KIB == 28 &&
               std::fabs(BIAS_MIB - 0.02734375) < 1e-15 &&
               std::fabs(FP8_NET_SAVING_MIB - 60.37) < 1e-12;
    });
    run("working_set", [] {
        return working_set_bytes(arg_int(128), arg_int(656)) == 21495808 &&
               working_set_bytes(arg_int(128), arg_int(2624)) == 85983232 &&
               std::fabs(static_cast<double>(working_set_bytes(arg_int(128), arg_int(2624))) /
                             static_cast<double>(MIB) -
                         82.0) < 1e-12;
    });
    run("hstar", [] {
        const std::optional<double> value = hstar(arg_int(128), arg_int(2624), arg_int(128));
        return value.has_value() && std::fabs(*value - HSTAR) < 1e-9;
    });
    run("delta_hidden", [] {
        return hidden(arg_float(0.50), arg_int(128), arg_int(2624), arg_int(128)) &&
               hidden(arg_float(0.95), arg_int(128), arg_int(2624), arg_int(128)) &&
               !hidden(arg_float(0.0), arg_int(128), arg_int(2624), arg_int(128));
    });
    run("delta_decisions", [] {
        for (const int c : C_MIB) {
            for (const double h : {0.50, 0.95}) {
                const DeltaKVDecision decision =
                    delta_kv_decision(arg_int(128), arg_int(2624), arg_int(c), arg_float(h));
                if (decision.verdict != "COND GO" || decision.tvd != 0.0 ||
                    std::fabs(decision.t_step_ms - WINDOW_MS) >= 1e-9) {
                    return false;
                }
            }
        }
        return true;
    });
    run("delta_fail_closed", [] {
        return delta_kv_decision(arg_int(128), arg_int(2624), arg_int(128), arg_float(-0.1))
                       .verdict == "KILL" &&
               delta_kv_decision(arg_int(128), arg_int(2624), arg_int(128), arg_float(1.1))
                       .verdict == "KILL" &&
               delta_kv_decision(arg_int(128), arg_int(2624), arg_int(128),
                                 arg_float(std::nan("")))
                       .verdict == "KILL" &&
               delta_kv_decision(arg_int(128), arg_int(2624), arg_int(128), arg_bool(true))
                       .verdict == "KILL" &&
               delta_kv_decision(arg_int(128), arg_int(2624), arg_int(128), arg_float(0.5),
                                 arg_float(22701.0), arg_float(0.0))
                       .verdict == "KILL" &&
               delta_kv_decision(arg_int(128), arg_int(2624), arg_int(128), arg_float(0.5),
                                 arg_float(ZERO_TTM_CLIFF_LIMIT_MIB), arg_float(0.1))
                       .verdict == "KILL" &&
               delta_kv_decision(arg_int(128), arg_int(2624), arg_int(128), arg_float(0.5),
                                 arg_float(ZERO_TTM_CLIFF_LIMIT_MIB), arg_float(std::nan("")))
                       .verdict == "KILL";
    });
    run("router_bias", [] {
        const RouterDecision think = router_decision(arg_text("think"), arg_float(0.05));
        return think.verdict == "COND GO" && std::fabs(think.lift_pp - 1.765704) < 1e-9 &&
               think.kl_max <= KL_MAX &&
               router_decision(arg_text("answer"), arg_float(0.05)).verdict == "KILL" &&
               router_decision(arg_text("tool_json"), arg_float(0.05)).verdict == "KILL" &&
               router_decision(arg_text("think"), arg_float(0.10)).verdict == "KILL" &&
               router_decision(arg_text("think"), arg_float(-0.1)).verdict == "KILL" &&
               router_decision(arg_text("think"), arg_bool(true)).verdict == "KILL";
    });
    run("lean_source", [] {
        return lean_source_violations(arg_text("import Mathlib\n#check 1")) ==
                   std::vector<std::string_view>{"import"} &&
               lean_source_violations(arg_text("theorem x : True := by decide")).empty() &&
               lean_source_violations(arg_text("sorry")) ==
                   std::vector<std::string_view>{"sorry"} &&
               lean_source_violations(arg_text("axiom x")) ==
                   std::vector<std::string_view>{"axiom"} &&
               lean_source_violations(arg_text("native_decide")) ==
                   std::vector<std::string_view>{"native_decide"};
    });
    run("lean_decision", [] {
        return lean_rlvr_decision().verdict == "GO" &&
               lean_rlvr_decision(arg_text(""), arg_float(0.0), arg_int(1),
                                  arg_float(CHILD_RSS_MIB), arg_float(PARENT_RSS_MIB),
                                  arg_float(DDR5_CAP_MIB), arg_float(0.0))
                       .verdict == "GO" &&
               lean_rlvr_decision(arg_text(""), arg_float(0.0), arg_int(1),
                                  arg_float(CHILD_RSS_MIB), arg_float(PARENT_RSS_MIB),
                                  arg_float(DDR5_CAP_MIB), arg_float(0.1))
                       .verdict == "REJECT" &&
               lean_rlvr_decision(arg_text("sorry")).verdict == "REJECT" &&
               lean_rlvr_decision(arg_text(""), arg_float(0.0), arg_int(2)).verdict == "COND GO" &&
               lean_rlvr_decision(arg_text(""), arg_float(0.0), arg_int(22)).verdict == "REJECT" &&
               max_workers() == 21;
    });
    run("throughput", [] {
        const double low = lean_pairs_per_8h(arg_float(0.223528));
        const double high = lean_pairs_per_8h(arg_float(0.182531));
        return 8600.0 < low && low < 8601.0 && 8707.0 < high && high < 8708.0 &&
               lean_throughput(arg_float(0.2), arg_int(2)).pairs_per_8h ==
                   2 * lean_pairs_per_8h(arg_float(0.2));
    });
    run("redaction", [] {
        return redact_secrets(arg_text(std::string("x ") + std::string(SECRET_CANARY) + " y")) ==
                   "x [REDACTED] y" &&
               redact_secrets(arg_text("password=abc123")).find("abc123") == std::string::npos;
    });
    // Python: _frozen_check() asserts the frozen decision dataclass rejects mutation. The C++
    // decision structs are value types, so the equivalent guarantee is copy isolation: mutating a
    // copy must never change the returned contract value.
    run("frozen", [] {
        const DeltaKVDecision original = delta_kv_decision();
        DeltaKVDecision mutated = original;
        mutated.verdict = "KILL";
        return original.verdict == "COND GO" && mutated.verdict == "KILL";
    });

    SelfTestResult result;
    result.checks = checks;
    bool ok = true;
    for (const auto& check : checks) {
        ok = ok && check.second;
    }
    result.ok = ok;
    result.audit_sha256 = audit_sha256(self_test_payload(checks));
    return result;
}

}  // namespace c24

}  // namespace hf::nemochonk::w141c
