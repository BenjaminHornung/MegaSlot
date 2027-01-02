// Wave-141-C / CONTRACT_20 + CONTRACT_24 Python<->C++ parity + fail-closed gate test.
//   (A) CONTRACT_20: B=4 MTP K2/K3 law, W138-G occupancy + measured 1:1 A-B gate, mixed-k57 L3.
//   (B) CONTRACT_24: Delta-KV hidden-step policy, 28 KiB think-only router bias, $0 bare-Lean RLVR.
// CPU-only, 0% GPU, 0 B VRAM. Pure C++20. Replays deterministic reference vectors produced from
// BOTH Python contract modules (importlib, PYTHONDONTWRITEBYTECODE=1) and reports mismatches.
#include "nemochonk_w141_c_contracts_20_24.hpp"
#include "settings_registry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace w141c = hf::nemochonk::w141c;

namespace {

int g_fail = 0;
int g_checks = 0;
int g_mismatches = 0;

#define CHECK(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

#define CHECK_EQ_I(a, b, msg) do { \
    ++g_checks; \
    long long _a = (long long)(a); \
    long long _b = (long long)(b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=%lld expected=%lld (%s:%d)\n", (msg), _a, _b, \
                     __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

#define CHECK_STR(a, b, msg) do { \
    ++g_checks; \
    std::string _a{static_cast<std::string>((a))}; \
    std::string _b{static_cast<std::string>((b))}; \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=\"%s\" expected=\"%s\" (%s:%d)\n", (msg), _a.c_str(), \
                     _b.c_str(), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

// Derived sums/logs allow <= 1e-7 relative slack so -O1 (ASan/UBSan) and -O3 (strict release)
// agree even on an FMA-capable target; integer-valued leaves are compared exactly.
constexpr double kTolerance = 1e-7;

bool nearly_equal(double got, double expected, bool exact) {
    if (std::isnan(got) || std::isnan(expected)) {
        return false;
    }
    if (exact) {
        return got == expected;
    }
    return std::fabs(got - expected) <= kTolerance * std::fmax(1.0, std::fabs(expected));
}

// ---- minimal JSON parser (objects/arrays/strings/numbers/bool/null) --------------------------
struct JVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string raw;  // number literal, to distinguish int from float expectations
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::string> obj_keys;
    std::vector<JVal> obj_vals;

    bool is_null() const { return type == NUL; }
    bool is_obj() const { return type == OBJ; }
    bool is_arr() const { return type == ARR; }
    bool is_str() const { return type == STR; }
    bool is_num() const { return type == NUM; }
    bool is_bool() const { return type == BOOL; }

    bool number_is_integral() const {
        return raw.find('.') == std::string::npos && raw.find('e') == std::string::npos &&
               raw.find('E') == std::string::npos;
    }

    const JVal* get(const std::string& key) const {
        if (type != OBJ) {
            return nullptr;
        }
        for (std::size_t index = 0; index < obj_keys.size(); ++index) {
            if (obj_keys[index] == key) {
                return &obj_vals[index];
            }
        }
        return nullptr;
    }
    bool has(const std::string& key) const { return get(key) != nullptr; }
    const JVal& at(const std::string& key) const {
        const JVal* value = get(key);
        if (value == nullptr) {
            std::fprintf(stderr, "JSON missing key: %s\n", key.c_str());
            std::abort();
        }
        return *value;
    }
    double get_num(const std::string& key, double fallback = 0.0) const {
        const JVal* value = get(key);
        return (value != nullptr && value->is_num()) ? value->num : fallback;
    }
    std::string get_str(const std::string& key, const std::string& fallback = "") const {
        const JVal* value = get(key);
        return (value != nullptr && value->is_str()) ? value->str : fallback;
    }
};

struct JParser {
    const std::string& text;
    std::size_t cursor = 0;

    explicit JParser(const std::string& source) : text(source) {}

    void skip_ws() {
        while (cursor < text.size()) {
            const char c = text[cursor];
            if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
                ++cursor;
            } else {
                break;
            }
        }
    }
    char peek() {
        skip_ws();
        return cursor < text.size() ? text[cursor] : '\0';
    }
    bool consume(char expected) {
        skip_ws();
        if (cursor < text.size() && text[cursor] == expected) {
            ++cursor;
            return true;
        }
        return false;
    }
    void fail(const char* message) {
        std::fprintf(stderr, "JSON parse error at %zu: %s\n", cursor, message);
        std::abort();
    }
    std::string parse_string() {
        skip_ws();
        if (cursor >= text.size() || text[cursor] != '"') {
            fail("expected string");
        }
        ++cursor;
        std::string out;
        while (cursor < text.size()) {
            const char c = text[cursor++];
            if (c == '"') {
                return out;
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (cursor >= text.size()) {
                fail("bad escape");
            }
            const char escape = text[cursor++];
            switch (escape) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (cursor + 4 > text.size()) {
                        fail("bad unicode escape");
                    }
                    unsigned code = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = text[cursor++];
                        code <<= 4;
                        if (h >= '0' && h <= '9') {
                            code |= static_cast<unsigned>(h - '0');
                        } else if (h >= 'a' && h <= 'f') {
                            code |= static_cast<unsigned>(h - 'a' + 10);
                        } else if (h >= 'A' && h <= 'F') {
                            code |= static_cast<unsigned>(h - 'A' + 10);
                        } else {
                            fail("bad unicode hex");
                        }
                    }
                    if (code < 0x80U) {
                        out.push_back(static_cast<char>(code));
                    } else if (code < 0x800U) {
                        out.push_back(static_cast<char>(0xC0U | (code >> 6)));
                        out.push_back(static_cast<char>(0x80U | (code & 0x3FU)));
                    } else {
                        out.push_back(static_cast<char>(0xE0U | (code >> 12)));
                        out.push_back(static_cast<char>(0x80U | ((code >> 6) & 0x3FU)));
                        out.push_back(static_cast<char>(0x80U | (code & 0x3FU)));
                    }
                    break;
                }
                default: fail("unknown escape"); break;
            }
        }
        fail("unterminated string");
        return out;
    }
    JVal parse_value() {
        skip_ws();
        if (cursor >= text.size()) {
            fail("unexpected end of input");
        }
        const char c = text[cursor];
        if (c == '"') {
            JVal value;
            value.type = JVal::STR;
            value.str = parse_string();
            return value;
        }
        if (c == '{') {
            ++cursor;
            JVal value;
            value.type = JVal::OBJ;
            if (consume('}')) {
                return value;
            }
            while (true) {
                const std::string key = parse_string();
                if (!consume(':')) {
                    fail("expected ':'");
                }
                value.obj_keys.push_back(key);
                value.obj_vals.push_back(parse_value());
                if (consume('}')) {
                    return value;
                }
                if (!consume(',')) {
                    fail("expected ',' or '}'");
                }
            }
        }
        if (c == '[') {
            ++cursor;
            JVal value;
            value.type = JVal::ARR;
            if (consume(']')) {
                return value;
            }
            while (true) {
                value.arr.push_back(parse_value());
                if (consume(']')) {
                    return value;
                }
                if (!consume(',')) {
                    fail("expected ',' or ']'");
                }
            }
        }
        if (text.compare(cursor, 4, "true") == 0) {
            cursor += 4;
            JVal value;
            value.type = JVal::BOOL;
            value.b = true;
            return value;
        }
        if (text.compare(cursor, 5, "false") == 0) {
            cursor += 5;
            JVal value;
            value.type = JVal::BOOL;
            value.b = false;
            return value;
        }
        if (text.compare(cursor, 4, "null") == 0) {
            cursor += 4;
            return JVal{};
        }
        const std::size_t start = cursor;
        if (cursor < text.size() && (text[cursor] == '-' || text[cursor] == '+')) {
            ++cursor;
        }
        while (cursor < text.size()) {
            const char digit = text[cursor];
            if ((digit >= '0' && digit <= '9') || digit == '.' || digit == 'e' || digit == 'E' ||
                digit == '+' || digit == '-') {
                ++cursor;
            } else {
                break;
            }
        }
        if (cursor == start) {
            fail("expected value");
        }
        JVal value;
        value.type = JVal::NUM;
        value.raw = text.substr(start, cursor - start);
        value.num = std::strtod(value.raw.c_str(), nullptr);
        return value;
    }
};

JVal parse_json(const std::string& text) {
    JParser parser(text);
    return parser.parse_value();
}

std::string read_file(const std::string& path) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return buffer.str();
}

// ---- JVal -> json::Value (for the CONTRACT_24 audit payload replay) --------------------------
w141c::json::Value to_json_value(const JVal& value) {
    using w141c::json::Value;
    switch (value.type) {
        case JVal::NUL:
            return w141c::json::null();
        case JVal::BOOL:
            return w141c::json::boolean(value.b);
        case JVal::NUM:
            if (value.number_is_integral()) {
                return w141c::json::integer(static_cast<std::int64_t>(value.num));
            }
            return w141c::json::number(value.num);
        case JVal::STR:
            return w141c::json::string(value.str);
        case JVal::ARR: {
            Value out = w141c::json::array();
            for (const auto& item : value.arr) {
                w141c::json::push(out, to_json_value(item));
            }
            return out;
        }
        case JVal::OBJ: {
            Value out = w141c::json::object();
            for (std::size_t index = 0; index < value.obj_keys.size(); ++index) {
                w141c::json::member(out, value.obj_keys[index], to_json_value(value.obj_vals[index]));
            }
            return out;
        }
    }
    return w141c::json::null();
}

// ---- result -> json::Value (mirrors the Python expectation converter key-for-key) ------------
w141c::json::Value mtp_to_json(const w141c::c20::MTPLawResult& result) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "decision", w141c::json::string(result.decision));
    w141c::json::member(out, "k2_better", w141c::json::boolean(result.k2_better));
    w141c::json::member(out, "k3_better", w141c::json::boolean(result.k3_better));
    w141c::json::member(out, "p1", result.p1.has_value() ? w141c::json::number(*result.p1)
                                                         : w141c::json::null());
    w141c::json::member(out, "d", result.d.has_value() ? w141c::json::number(*result.d)
                                                       : w141c::json::null());
    w141c::json::member(out, "p2", result.p2.has_value() ? w141c::json::number(*result.p2)
                                                         : w141c::json::null());
    w141c::json::member(out, "p3", result.p3.has_value() ? w141c::json::number(*result.p3)
                                                         : w141c::json::null());
    w141c::json::member(out, "margin", w141c::json::number(result.margin));
    w141c::json::member(out, "threshold_p1",
                        result.threshold_p1.has_value() ? w141c::json::number(*result.threshold_p1)
                                                        : w141c::json::null());
    w141c::json::member(out, "critical_p1",
                        result.critical_p1_value.has_value()
                            ? w141c::json::number(*result.critical_p1_value)
                            : w141c::json::null());
    w141c::json::member(out, "error", w141c::json::string(result.error));
    w141c::json::member(out, "lhs", result.lhs.has_value() ? w141c::json::number(*result.lhs)
                                                           : w141c::json::null());
    w141c::json::member(out, "rhs", result.rhs.has_value() ? w141c::json::number(*result.rhs)
                                                           : w141c::json::null());
    return out;
}

w141c::json::Value launch_to_json(const w141c::c20::LaunchPlan& plan) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "baseline_launches", w141c::json::integer(plan.baseline_launches));
    w141c::json::member(out, "k2_launches", w141c::json::integer(plan.k2_launches));
    w141c::json::member(out, "saved_launches", w141c::json::integer(plan.saved_launches));
    w141c::json::member(out, "add_to_y", w141c::json::integer(plan.add_to_y));
    w141c::json::member(out, "d_early_stop", w141c::json::integer(plan.d_early_stop));
    w141c::json::member(out, "decision", w141c::json::string(plan.decision));
    return out;
}

w141c::json::Value live_to_json(const w141c::c20::LiveFlags& flags) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "add_to_y", w141c::json::integer(flags.add_to_y));
    w141c::json::member(out, "d_early_stop", w141c::json::integer(flags.d_early_stop));
    w141c::json::member(out, "decision", w141c::json::string(flags.decision));
    return out;
}

w141c::json::Value occupancy_to_json(const w141c::c20::OccupancyResult& result) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "decision", w141c::json::string(result.decision));
    w141c::json::member(out, "recommended_flag", w141c::json::integer(result.recommended_flag));
    w141c::json::member(out, "ctas", result.ctas.has_value() ? w141c::json::integer(*result.ctas)
                                                             : w141c::json::null());
    w141c::json::member(out, "cu", result.cu.has_value() ? w141c::json::integer(*result.cu)
                                                         : w141c::json::null());
    w141c::json::member(out, "fraction",
                        result.fraction.has_value() ? w141c::json::number(*result.fraction)
                                                    : w141c::json::null());
    w141c::json::member(out, "reason", w141c::json::string(result.reason));
    return out;
}

w141c::json::Value ab_to_json(const w141c::c20::ABGateResult& result) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "decision", w141c::json::string(result.decision));
    w141c::json::member(out, "recommended_flag", w141c::json::integer(result.recommended_flag));
    w141c::json::member(out, "agg_tok_s_on",
                        result.agg_tok_s_on.has_value() ? w141c::json::number(*result.agg_tok_s_on)
                                                        : w141c::json::null());
    w141c::json::member(out, "agg_tok_s_off",
                        result.agg_tok_s_off.has_value() ? w141c::json::number(*result.agg_tok_s_off)
                                                         : w141c::json::null());
    w141c::json::member(out, "speedup_pct",
                        result.speedup_pct.has_value() ? w141c::json::number(*result.speedup_pct)
                                                       : w141c::json::null());
    w141c::json::member(out, "reason", w141c::json::string(result.reason));
    return out;
}

w141c::json::Value w138g_to_json(const w141c::c20::W138GResult& result) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "decision", w141c::json::string(result.decision));
    w141c::json::member(out, "recommended_flag", w141c::json::integer(result.recommended_flag));
    w141c::json::member(out, "occupancy", occupancy_to_json(result.occupancy));
    w141c::json::member(out, "ab", ab_to_json(result.ab));
    w141c::json::member(out, "reason", w141c::json::string(result.reason));
    return out;
}

w141c::json::Value l3_to_json(const w141c::c20::L3MallResult& result) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "mixed_k57_bytes", w141c::json::integer(result.mixed_k57_bytes));
    w141c::json::member(out, "mixed_k57_mib", w141c::json::number(result.mixed_k57_mib));
    w141c::json::member(out, "mixed_k57_slack_b", w141c::json::integer(result.mixed_k57_slack_b));
    w141c::json::member(out, "mixed_k57_oos_cut_pct",
                        w141c::json::number(result.mixed_k57_oos_cut_pct));
    w141c::json::member(out, "mixed_k57_retention_pct",
                        w141c::json::number(result.mixed_k57_retention_pct));
    w141c::json::member(out, "free2_top62_oos_cut_pct",
                        w141c::json::number(result.free2_top62_oos_cut_pct));
    w141c::json::member(out, "free2_top63_bytes", w141c::json::integer(result.free2_top63_bytes));
    w141c::json::member(out, "free2_top63_slack_b",
                        w141c::json::integer(result.free2_top63_slack_b));
    w141c::json::member(out, "raw_k64_bytes", w141c::json::integer(result.raw_k64_bytes));
    w141c::json::member(out, "mixed_k57_decision",
                        w141c::json::string(result.mixed_k57_decision));
    w141c::json::member(out, "free2_top63_decision",
                        w141c::json::string(result.free2_top63_decision));
    w141c::json::member(out, "raw_k64_decision", w141c::json::string(result.raw_k64_decision));
    w141c::json::member(out, "dominant_plan", w141c::json::string(result.dominant_plan));
    w141c::json::member(out, "decision", w141c::json::string(result.decision));
    return out;
}

w141c::json::Value relocation_to_json(const w141c::c20::RelocationResult& result) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "relocation_optimal", w141c::json::boolean(result.relocation_optimal));
    w141c::json::member(out, "no_relocation_optimal",
                        w141c::json::boolean(result.no_relocation_optimal));
    w141c::json::member(out, "s1_usd", w141c::json::number(result.s1_usd));
    w141c::json::member(out, "s2_usd", w141c::json::number(result.s2_usd));
    w141c::json::member(out, "p_both", w141c::json::number(result.p_both));
    w141c::json::member(out, "mandatory_stages_unchanged",
                        w141c::json::boolean(result.mandatory_stages_unchanged));
    w141c::json::member(out, "decision", w141c::json::string(result.decision));
    return out;
}

w141c::json::Value dkv_to_json(const w141c::c24::DeltaKVDecision& result) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "verdict", w141c::json::string(result.verdict));
    w141c::json::member(out, "k_idx", w141c::json::integer(result.k_idx));
    w141c::json::member(out, "bpos", w141c::json::integer(result.bpos));
    w141c::json::member(out, "c_mib", w141c::json::integer(result.c_mib));
    w141c::json::member(out, "h", w141c::json::number(result.h));
    w141c::json::member(out, "hstar", result.hstar.has_value() ? w141c::json::number(*result.hstar)
                                                               : w141c::json::null());
    w141c::json::member(out, "raw_mib", w141c::json::number(result.raw_mib));
    w141c::json::member(out, "delta_mib", w141c::json::number(result.delta_mib));
    w141c::json::member(out, "t_step_ms", w141c::json::number(result.t_step_ms));
    w141c::json::member(out, "tvd", w141c::json::number(result.tvd));
    w141c::json::member(out, "fp8_delta_mib", w141c::json::number(result.fp8_delta_mib));
    w141c::json::member(out, "fp8_saving_mib", w141c::json::number(result.fp8_saving_mib));
    w141c::json::member(out, "fp8_net_saving_mib",
                        w141c::json::number(result.fp8_net_saving_mib));
    w141c::json::member(out, "zero_ttm_cliff_mib",
                        w141c::json::number(result.zero_ttm_cliff_mib));
    w141c::json::member(out, "reason", w141c::json::string(result.reason));
    return out;
}

w141c::json::Value metrics_to_json(const w141c::c24::PhaseMetrics& metrics) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "lift_pp", w141c::json::number(metrics.lift_pp));
    w141c::json::member(out, "kl_mean", w141c::json::number(metrics.kl_mean));
    w141c::json::member(out, "kl_max", w141c::json::number(metrics.kl_max));
    w141c::json::member(out, "tvd_max", w141c::json::number(metrics.tvd_max));
    return out;
}

w141c::json::Value router_to_json(const w141c::c24::RouterDecision& result) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "verdict", w141c::json::string(result.verdict));
    w141c::json::member(out, "phase", result.phase.has_value()
                                         ? w141c::json::string(*result.phase)
                                         : w141c::json::null());
    w141c::json::member(out, "beta", result.beta.has_value() ? w141c::json::number(*result.beta)
                                                             : w141c::json::null());
    w141c::json::member(out, "bias_bytes", w141c::json::integer(result.bias_bytes));
    w141c::json::member(out, "bias_kib", w141c::json::integer(result.bias_kib));
    w141c::json::member(out, "bias_mib", w141c::json::number(result.bias_mib));
    w141c::json::member(out, "lift_pp", w141c::json::number(result.lift_pp));
    w141c::json::member(out, "kl_max", w141c::json::number(result.kl_max));
    w141c::json::member(out, "tvd_max", w141c::json::number(result.tvd_max));
    w141c::json::member(out, "reason", w141c::json::string(result.reason));
    return out;
}

w141c::json::Value lean_to_json(const w141c::c24::LeanDecision& result) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "verdict", w141c::json::string(result.verdict));
    w141c::json::member(out, "q_hack_pct", w141c::json::number(result.q_hack_pct));
    w141c::json::member(out, "workers", w141c::json::integer(result.workers));
    w141c::json::Value violations = w141c::json::array();
    for (const std::string_view violation : result.source_violations) {
        w141c::json::push(violations, w141c::json::string(violation));
    }
    w141c::json::member(out, "source_violations", std::move(violations));
    w141c::json::member(out, "pairs_per_8h", w141c::json::number(result.pairs_per_8h));
    w141c::json::member(out, "max_workers", w141c::json::integer(result.max_workers));
    w141c::json::member(out, "reason", w141c::json::string(result.reason));
    return out;
}

w141c::json::Value throughput_to_json(const w141c::c24::LeanThroughput& result) {
    w141c::json::Value out = w141c::json::object();
    w141c::json::member(out, "mean_wall_s", w141c::json::number(result.mean_wall_s));
    w141c::json::member(out, "sequential_pairs_per_8h",
                        w141c::json::number(result.sequential_pairs_per_8h));
    w141c::json::member(out, "pairs_per_8h", w141c::json::number(result.pairs_per_8h));
    w141c::json::member(out, "orthom3_ratio", w141c::json::number(result.orthom3_ratio));
    w141c::json::member(out, "q_hack_pct", w141c::json::number(result.q_hack_pct));
    w141c::json::member(out, "workers", w141c::json::integer(result.workers));
    return out;
}

// ---- comparison ------------------------------------------------------------------------------
void compare(const w141c::json::Value& got, const JVal& expected, const std::string& path);

void compare_array(const w141c::json::Value& got, const JVal& expected, const std::string& path) {
    if (got.items.size() != expected.arr.size()) {
        std::fprintf(stderr, "MISMATCH %s: array length got=%zu expected=%zu\n", path.c_str(),
                     got.items.size(), expected.arr.size());
        ++g_mismatches;
        return;
    }
    for (std::size_t index = 0; index < expected.arr.size(); ++index) {
        compare(got.items[index], expected.arr[index],
                path + "[" + std::to_string(index) + "]");
    }
}

void compare(const w141c::json::Value& got, const JVal& expected, const std::string& path) {
    using w141c::json::Type;
    ++g_checks;
    switch (expected.type) {
        case JVal::NUL:
            if (got.type != Type::Null) {
                std::fprintf(stderr, "MISMATCH %s: expected null, got type %d\n", path.c_str(),
                             static_cast<int>(got.type));
                ++g_mismatches;
            }
            return;
        case JVal::BOOL:
            if (got.type != Type::Bool || got.boolean != expected.b) {
                std::fprintf(stderr, "MISMATCH %s: bool\n", path.c_str());
                ++g_mismatches;
            }
            return;
        case JVal::NUM:
            if (got.type != Type::Double && got.type != Type::Int) {
                std::fprintf(stderr, "MISMATCH %s: expected number, got type %d\n", path.c_str(),
                             static_cast<int>(got.type));
                ++g_mismatches;
                return;
            }
            {
                const double actual = got.type == Type::Int ? static_cast<double>(got.integer)
                                                            : got.number;
                if (!nearly_equal(actual, expected.num, expected.number_is_integral())) {
                    std::fprintf(stderr, "MISMATCH %s: got=%.17g expected=%s\n", path.c_str(),
                                 actual, expected.raw.c_str());
                    ++g_mismatches;
                }
            }
            return;
        case JVal::STR:
            if (got.type != Type::String || got.text != expected.str) {
                std::fprintf(stderr, "MISMATCH %s: got=\"%s\" expected=\"%s\"\n", path.c_str(),
                             got.type == Type::String ? got.text.c_str() : "<non-string>",
                             expected.str.c_str());
                ++g_mismatches;
            }
            return;
        case JVal::ARR:
            if (got.type != Type::Array) {
                std::fprintf(stderr, "MISMATCH %s: expected array, got type %d\n", path.c_str(),
                             static_cast<int>(got.type));
                ++g_mismatches;
                return;
            }
            compare_array(got, expected, path);
            return;
        case JVal::OBJ:
            if (got.type != Type::Object) {
                std::fprintf(stderr, "MISMATCH %s: expected object, got type %d\n", path.c_str(),
                             static_cast<int>(got.type));
                ++g_mismatches;
                return;
            }
            for (std::size_t index = 0; index < expected.obj_keys.size(); ++index) {
                const w141c::json::Value* member =
                    w141c::json::find(got, expected.obj_keys[index]);
                if (member == nullptr) {
                    std::fprintf(stderr, "MISMATCH %s: missing key %s\n", path.c_str(),
                                 expected.obj_keys[index].c_str());
                    ++g_mismatches;
                    continue;
                }
                compare(*member, expected.obj_vals[index],
                        path + "." + expected.obj_keys[index]);
            }
            return;
    }
}

// ---- typed argument decoding ----------------------------------------------------------------
w141c::Arg decode_arg(const JVal& value) {
    const std::string kind = value.get_str("t");
    if (kind == "int") {
        return w141c::arg_int(static_cast<std::int64_t>(value.get_num("v")));
    }
    if (kind == "float") {
        const JVal* payload = value.get("v");
        if (payload != nullptr && payload->is_str()) {
            if (payload->str == "nan") {
                return w141c::arg_float(std::nan(""));
            }
            if (payload->str == "inf") {
                return w141c::arg_float(std::numeric_limits<double>::infinity());
            }
            if (payload->str == "-inf") {
                return w141c::arg_float(-std::numeric_limits<double>::infinity());
            }
        }
        return w141c::arg_float(value.get_num("v"));
    }
    if (kind == "bool") {
        const JVal* payload = value.get("v");
        return w141c::arg_bool(payload != nullptr && payload->b);
    }
    if (kind == "str") {
        return w141c::arg_text(value.get_str("v"));
    }
    return w141c::arg_none();
}

// ---- replay dispatcher (function name -> C++ contract call) ---------------------------------
w141c::json::Value dispatch(const std::string& name, const std::vector<w141c::Arg>& args) {
    namespace c20 = w141c::c20;
    namespace c24 = w141c::c24;
    const std::size_t n = args.size();
    const auto need = [&](std::size_t count) {
        if (n < count) {
            throw std::runtime_error("arity " + name);
        }
    };
    if (name == "c20.critical_p1") {
        need(1);
        return w141c::json::number(n >= 2 ? c20::critical_p1(args[0], args[1])
                                          : c20::critical_p1(args[0]));
    }
    if (name == "c20.mtp_k2_vs_k3" || name == "c20.mtp_k2_vs_k3_law") {
        need(1);
        if (n == 1) {
            return mtp_to_json(c20::mtp_k2_vs_k3(args[0]));
        }
        if (n == 2) {
            return mtp_to_json(c20::mtp_k2_vs_k3(args[0], args[1]));
        }
        return mtp_to_json(c20::mtp_k2_vs_k3(args[0], args[1], args[2]));
    }
    if (name == "c20.k2_dominates_all") {
        need(1);
        return w141c::json::boolean(n >= 2 ? c20::k2_dominates_all(args[0], args[1])
                                           : c20::k2_dominates_all(args[0]));
    }
    if (name == "c20.launch_plan_k2") return launch_to_json(c20::launch_plan_k2());
    if (name == "c20.w138a_launch_plan") return launch_to_json(c20::w138a_launch_plan());
    if (name == "c20.w139a_live_flags") return live_to_json(c20::w139a_live_flags());
    if (name == "c20.occupancy_gate") {
        need(1);
        if (n == 1) return occupancy_to_json(c20::occupancy_gate(args[0]));
        if (n == 2) return occupancy_to_json(c20::occupancy_gate(args[0], args[1]));
        return occupancy_to_json(c20::occupancy_gate(args[0], args[1], args[2]));
    }
    if (name == "c20.w135b_v1_occupancy") return occupancy_to_json(c20::w135b_v1_occupancy());
    if (name == "c20.ab_gate") {
        need(2);
        return ab_to_json(c20::ab_gate(args[0], args[1]));
    }
    if (name == "c20.w138g_ab_gate") {
        if (n == 0) return ab_to_json(c20::w138g_ab_gate());
        if (n == 1) return ab_to_json(c20::w138g_ab_gate(args[0]));
        return ab_to_json(c20::w138g_ab_gate(args[0], args[1]));
    }
    if (name == "c20.w138g_gate") {
        if (n == 0) return w138g_to_json(c20::w138g_gate());
        if (n == 1) return w138g_to_json(c20::w138g_gate(args[0]));
        if (n == 2) return w138g_to_json(c20::w138g_gate(args[0], args[1]));
        return w138g_to_json(c20::w138g_gate(args[0], args[1], args[2]));
    }
    if (name == "c20.l3_mall_comparison") return l3_to_json(c20::l3_mall_comparison());
    if (name == "c20.joint_cloud_relocation_check") {
        return relocation_to_json(c20::joint_cloud_relocation_check());
    }
    if (name == "c20.redact_secrets" || name == "c20.redact_secret") {
        need(1);
        return w141c::json::string(c20::redact_secrets(args[0]));
    }

    if (name == "c24.working_set_bytes") {
        need(2);
        return w141c::json::integer(c24::working_set_bytes(args[0], args[1]));
    }
    if (name == "c24.cache_block_bytes") {
        need(1);
        return w141c::json::integer(c24::cache_block_bytes(args[0]));
    }
    if (name == "c24.cache_capacity_blocks") {
        need(3);
        return w141c::json::integer(c24::cache_capacity_blocks(args[0], args[1], args[2]));
    }
    if (name == "c24.delta_bytes") {
        need(4);
        return w141c::json::number(c24::delta_bytes(args[0], args[1], args[2], args[3]));
    }
    if (name == "c24.hidden") {
        need(4);
        return w141c::json::boolean(c24::hidden(args[0], args[1], args[2], args[3]));
    }
    if (name == "c24.hstar") {
        need(3);
        const std::optional<double> value = c24::hstar(args[0], args[1], args[2]);
        return value.has_value() ? w141c::json::number(*value) : w141c::json::null();
    }
    if (name == "c24.delta_kv_decision") {
        if (n == 0) return dkv_to_json(c24::delta_kv_decision());
        if (n == 1) return dkv_to_json(c24::delta_kv_decision(args[0]));
        if (n == 2) return dkv_to_json(c24::delta_kv_decision(args[0], args[1]));
        if (n == 3) return dkv_to_json(c24::delta_kv_decision(args[0], args[1], args[2]));
        if (n == 4) return dkv_to_json(c24::delta_kv_decision(args[0], args[1], args[2], args[3]));
        if (n == 5) {
            return dkv_to_json(c24::delta_kv_decision(args[0], args[1], args[2], args[3], args[4]));
        }
        return dkv_to_json(
            c24::delta_kv_decision(args[0], args[1], args[2], args[3], args[4], args[5]));
    }
    if (name == "c24.router_metrics") {
        need(1);
        return metrics_to_json(n >= 2 ? c24::router_metrics(args[0], args[1])
                                      : c24::router_metrics(args[0]));
    }
    if (name == "c24.router_decision") {
        if (n == 0) return router_to_json(c24::router_decision());
        if (n == 1) return router_to_json(c24::router_decision(args[0]));
        return router_to_json(c24::router_decision(args[0], args[1]));
    }
    if (name == "c24.lean_source_violations") {
        need(1);
        w141c::json::Value out = w141c::json::array();
        for (const std::string_view violation : c24::lean_source_violations(args[0])) {
            w141c::json::push(out, w141c::json::string(violation));
        }
        return out;
    }
    if (name == "c24.lean_pairs_per_8h") {
        need(1);
        return w141c::json::number(c24::lean_pairs_per_8h(args[0]));
    }
    if (name == "c24.max_workers") {
        if (n == 0) return w141c::json::integer(c24::max_workers());
        if (n == 1) return w141c::json::integer(c24::max_workers(args[0]));
        if (n == 2) return w141c::json::integer(c24::max_workers(args[0], args[1]));
        return w141c::json::integer(c24::max_workers(args[0], args[1], args[2]));
    }
    if (name == "c24.lean_rlvr_decision") {
        if (n == 0) return lean_to_json(c24::lean_rlvr_decision());
        if (n == 1) return lean_to_json(c24::lean_rlvr_decision(args[0]));
        if (n == 2) return lean_to_json(c24::lean_rlvr_decision(args[0], args[1]));
        if (n == 3) return lean_to_json(c24::lean_rlvr_decision(args[0], args[1], args[2]));
        if (n == 4) {
            return lean_to_json(c24::lean_rlvr_decision(args[0], args[1], args[2], args[3]));
        }
        if (n == 5) {
            return lean_to_json(
                c24::lean_rlvr_decision(args[0], args[1], args[2], args[3], args[4]));
        }
        if (n == 6) {
            return lean_to_json(
                c24::lean_rlvr_decision(args[0], args[1], args[2], args[3], args[4], args[5]));
        }
        return lean_to_json(c24::lean_rlvr_decision(args[0], args[1], args[2], args[3], args[4],
                                                    args[5], args[6]));
    }
    if (name == "c24.lean_throughput") {
        need(1);
        if (n == 1) return throughput_to_json(c24::lean_throughput(args[0]));
        if (n == 2) return throughput_to_json(c24::lean_throughput(args[0], args[1]));
        return throughput_to_json(c24::lean_throughput(args[0], args[1], args[2]));
    }
    if (name == "c24.redact_secrets") {
        need(1);
        return w141c::json::string(c24::redact_secrets(args[0]));
    }
    throw std::runtime_error("unknown function " + name);
}

// ---- vector family replay -------------------------------------------------------------------
void replay_family(const JVal& root, const std::string& key) {
    const JVal& cases = root.at(key);
    if (!cases.is_arr()) {
        std::fprintf(stderr, "FAIL: %s is not an array\n", key.c_str());
        ++g_fail;
        return;
    }
    for (const JVal& item : cases.arr) {
        const std::string id = item.get_str("id");
        const std::string function = item.get_str("fn");
        std::vector<w141c::Arg> args;
        const JVal& encoded = item.at("args");
        for (const JVal& argument : encoded.arr) {
            args.push_back(decode_arg(argument));
        }
        const JVal& expected = item.at("expect");
        bool raised = false;
        w141c::json::Value got;
        try {
            got = dispatch(function, args);
        } catch (const std::exception&) {
            raised = true;
        }
        ++g_checks;
        if (expected.has("raised")) {
            if (!raised) {
                std::fprintf(stderr, "MISMATCH %s: expected %s, but the call returned a value\n",
                             id.c_str(), expected.get_str("raised").c_str());
                ++g_mismatches;
            }
            continue;
        }
        if (raised) {
            std::fprintf(stderr, "MISMATCH %s: expected a value, but the call raised\n", id.c_str());
            ++g_mismatches;
            continue;
        }
        compare(got, expected.at("value"), id);
    }
}

// ---- constants ------------------------------------------------------------------------------
struct NumericConstant {
    const char* key;
    double value;
};

struct TextConstant {
    const char* key;
    std::string_view value;
};

struct BoolConstant {
    const char* key;
    bool value;
};

void check_numeric_constants(const JVal& block, const NumericConstant* constants, std::size_t count,
                             const char* label) {
    for (std::size_t index = 0; index < count; ++index) {
        const JVal& expected = block.at(constants[index].key);
        ++g_checks;
        const bool exact = expected.number_is_integral();
        if (!nearly_equal(constants[index].value, expected.num, exact)) {
            std::fprintf(stderr, "MISMATCH %s.%s: C++=%.17g python=%s\n", label,
                         constants[index].key, constants[index].value, expected.raw.c_str());
            ++g_mismatches;
        }
    }
}

void check_text_constants(const JVal& block, const TextConstant* constants, std::size_t count,
                          const char* label) {
    for (std::size_t index = 0; index < count; ++index) {
        const JVal& expected = block.at(constants[index].key);
        ++g_checks;
        if (!expected.is_str() || expected.str != constants[index].value) {
            std::fprintf(stderr, "MISMATCH %s.%s: C++=\"%s\" python=\"%s\"\n", label,
                         constants[index].key, std::string(constants[index].value).c_str(),
                         expected.str.c_str());
            ++g_mismatches;
        }
    }
}

void check_bool_constants(const JVal& block, const BoolConstant* constants, std::size_t count,
                          const char* label) {
    for (std::size_t index = 0; index < count; ++index) {
        const JVal& expected = block.at(constants[index].key);
        ++g_checks;
        if (!expected.is_bool() || expected.b != constants[index].value) {
            std::fprintf(stderr, "MISMATCH %s.%s: bool\n", label, constants[index].key);
            ++g_mismatches;
        }
    }
}

void check_int_array(const JVal& block, const char* key, const std::vector<std::int64_t>& expected,
                     const char* label) {
    const JVal& array = block.at(key);
    ++g_checks;
    if (!array.is_arr() || array.arr.size() != expected.size()) {
        std::fprintf(stderr, "MISMATCH %s.%s: array shape\n", label, key);
        ++g_mismatches;
        return;
    }
    for (std::size_t index = 0; index < expected.size(); ++index) {
        ++g_checks;
        if (!array.arr[index].is_num() ||
            static_cast<std::int64_t>(array.arr[index].num) != expected[index]) {
            std::fprintf(stderr, "MISMATCH %s.%s[%zu]\n", label, key, index);
            ++g_mismatches;
        }
    }
}

void check_text_array(const JVal& block, const char* key,
                      const std::vector<std::string_view>& expected, const char* label) {
    const JVal& array = block.at(key);
    ++g_checks;
    if (!array.is_arr() || array.arr.size() != expected.size()) {
        std::fprintf(stderr, "MISMATCH %s.%s: array shape\n", label, key);
        ++g_mismatches;
        return;
    }
    for (std::size_t index = 0; index < expected.size(); ++index) {
        ++g_checks;
        if (!array.arr[index].is_str() || array.arr[index].str != expected[index]) {
            std::fprintf(stderr, "MISMATCH %s.%s[%zu]\n", label, key, index);
            ++g_mismatches;
        }
    }
}

void test_c20_constants(const JVal& root) {
    namespace c20 = w141c::c20;
    const JVal& block = root.at("c20_constants");
    static const NumericConstant kNumeric[] = {
        {"C2_US", c20::C2_US},
        {"C3_US", c20::C3_US},
        {"C2", c20::C2},
        {"C3", c20::C3},
        {"A", c20::A},
        {"A_REPO_BONUS_TOKEN", c20::A_REPO_BONUS_TOKEN},
        {"B", c20::B},
        {"K2", c20::K2},
        {"K3", c20::K3},
        {"M_CAP", c20::M_CAP},
        {"TIE_TOL", c20::TIE_TOL},
        {"D1_CRITICAL_P1_ROUNDED", c20::D1_CRITICAL_P1_ROUNDED},
        {"D_LE_085", c20::D_LE_085},
        {"D_LE_070", c20::D_LE_070},
        {"W138A_LAUNCHES_BASELINE", c20::W138A_LAUNCHES_BASELINE},
        {"W138A_LAUNCHES_K2", c20::W138A_LAUNCHES_K2},
        {"W138A_LAUNCHES_SAVED", c20::W138A_LAUNCHES_SAVED},
        {"W139A_ADD_TO_Y", c20::W139A_ADD_TO_Y},
        {"W139A_D_EARLY_STOP", c20::W139A_D_EARLY_STOP},
        {"GFX1100_CU", c20::GFX1100_CU},
        {"MIN_CTAS", c20::MIN_CTAS},
        {"W135B_V1_CTAS", c20::W135B_V1_CTAS},
        {"W135B_V1_CU", c20::W135B_V1_CU},
        {"W135B_V1_CU_FRACTION", c20::W135B_V1_CU_FRACTION},
        {"W135B_V1_SPEED_CLIFF_PCT", c20::W135B_V1_SPEED_CLIFF_PCT},
        {"RECOMMENDED_FLAG", c20::RECOMMENDED_FLAG},
        {"KILL", c20::KILL},
        {"GO", c20::GO},
        {"AGG_TOK_S_ON", c20::AGG_TOK_S_ON},
        {"AGG_TOK_S_OFF", c20::AGG_TOK_S_OFF},
        {"AGG_SECONDS_ON", c20::AGG_SECONDS_ON},
        {"AGG_SECONDS_OFF", c20::AGG_SECONDS_OFF},
        {"AGG_SPEEDUP_WITHOUT_PCT", c20::AGG_SPEEDUP_WITHOUT_PCT},
        {"L3_CAP_B", static_cast<double>(c20::L3_CAP_B)},
        {"L3_CAP_MIB", c20::L3_CAP_MIB},
        {"MIXED_K57_BYTES", static_cast<double>(c20::MIXED_K57_BYTES)},
        {"MIXED_K57_MIB", c20::MIXED_K57_MIB},
        {"MIXED_K57_MIB_EXACT", c20::MIXED_K57_MIB_EXACT},
        {"MIXED_K57_SLACK_B", static_cast<double>(c20::MIXED_K57_SLACK_B)},
        {"MIXED_K57_OOS_CUT_PCT", c20::MIXED_K57_OOS_CUT_PCT},
        {"MIXED_K57_RETENTION_PCT", c20::MIXED_K57_RETENTION_PCT},
        {"MIXED_K57_RETENTION_PCT_EXACT", c20::MIXED_K57_RETENTION_PCT_EXACT},
        {"FREE2_TOP62_OOS_CUT_PCT", c20::FREE2_TOP62_OOS_CUT_PCT},
        {"FREE2_TOP63_BYTES", static_cast<double>(c20::FREE2_TOP63_BYTES)},
        {"FREE2_TOP63_SLACK_B", static_cast<double>(c20::FREE2_TOP63_SLACK_B)},
        {"RAW_K64_BYTES", static_cast<double>(c20::RAW_K64_BYTES)},
        {"RELOCATION_S1_USD", c20::RELOCATION_S1_USD},
        {"RELOCATION_S2_USD", c20::RELOCATION_S2_USD},
        {"RELOCATION_P_BOTH", c20::RELOCATION_P_BOTH},
    };
    static const TextConstant kText[] = {
        {"NEFON_B4_M1_KV_DEDUP", c20::NEFON_B4_M1_KV_DEDUP},
        {"W138G_FLAG", c20::W138G_FLAG},
        {"RAW_K64_DECISION", c20::RAW_K64_DECISION},
        {"SECRET_CANARY", c20::SECRET_CANARY},
        {"REDACTED", c20::REDACTED},
    };
    static const BoolConstant kBool[] = {
        {"RELOCATION_OPTIMAL", c20::RELOCATION_OPTIMAL},
        {"MANDATORY_STAGES_UNCHANGED", c20::MANDATORY_STAGES_UNCHANGED},
    };
    check_numeric_constants(block, kNumeric, sizeof(kNumeric) / sizeof(kNumeric[0]), "c20");
    check_text_constants(block, kText, sizeof(kText) / sizeof(kText[0]), "c20");
    check_bool_constants(block, kBool, sizeof(kBool) / sizeof(kBool[0]), "c20");
}

void test_c24_constants(const JVal& root) {
    namespace c24 = w141c::c24;
    const JVal& block = root.at("c24_constants");
    static const NumericConstant kNumeric[] = {
        {"MIB", static_cast<double>(c24::MIB)},
        {"B", c24::B},
        {"BLOCKS", c24::BLOCKS},
        {"PCIE_BW", c24::PCIE_BW},
        {"WINDOW_MS", c24::WINDOW_MS},
        {"WINDOW_S", c24::WINDOW_S},
        {"TOKS_STEP", c24::TOKS_STEP},
        {"HSTAR", c24::HSTAR},
        {"FP8_DELTA_MIB", c24::FP8_DELTA_MIB},
        {"FP8_SAVING_MIB", c24::FP8_SAVING_MIB},
        {"FP8_NET_SAVING_MIB", c24::FP8_NET_SAVING_MIB},
        {"ZERO_TTM_CLIFF_LIMIT_MIB", c24::ZERO_TTM_CLIFF_LIMIT_MIB},
        {"BIAS_BYTES", static_cast<double>(c24::BIAS_BYTES)},
        {"BIAS_KIB", static_cast<double>(c24::BIAS_KIB)},
        {"BIAS_MIB", c24::BIAS_MIB},
        {"BETA", c24::BETA},
        {"BETA_MAX", c24::BETA_MAX},
        {"KL_MAX", c24::KL_MAX},
        {"LIFT_MIN_PP", c24::LIFT_MIN_PP},
        {"Q_HACK_CROSSOVER_1E4", static_cast<double>(c24::Q_HACK_CROSSOVER_1E4)},
        {"Q_HACK_CROSSOVER_PCT", c24::Q_HACK_CROSSOVER_PCT},
        {"ORTHOM3_PAIRS_PER_NIGHT", static_cast<double>(c24::ORTHOM3_PAIRS_PER_NIGHT)},
        {"GEN_TOKENS_PER_ATTEMPT", static_cast<double>(c24::GEN_TOKENS_PER_ATTEMPT)},
        {"GEN_TOKENS_PER_SECOND", static_cast<double>(c24::GEN_TOKENS_PER_SECOND)},
        {"GEN_SECONDS", c24::GEN_SECONDS},
        {"CHILD_RSS_MIB", c24::CHILD_RSS_MIB},
        {"PARENT_RSS_MIB", c24::PARENT_RSS_MIB},
        {"DDR5_CAP_MIB", c24::DDR5_CAP_MIB},
        {"MAX_INT64", static_cast<double>(c24::MAX_INT64)},
        {"MAX_FLOAT", c24::MAX_FLOAT},
    };
    static const TextConstant kText[] = {
        {"LEAN_VERSION", c24::LEAN_VERSION},
        {"SECRET_CANARY", c24::SECRET_CANARY},
        {"SELF_TEST_VERSION", c24::SELF_TEST_VERSION},
    };
    check_numeric_constants(block, kNumeric, sizeof(kNumeric) / sizeof(kNumeric[0]), "c24");
    check_text_constants(block, kText, sizeof(kText) / sizeof(kText[0]), "c24");
    check_int_array(block, "C_MIB", {c24::C_MIB[0], c24::C_MIB[1], c24::C_MIB[2]}, "c24");
    check_int_array(block, "BPOS", {c24::BPOS[0], c24::BPOS[1]}, "c24");
    check_int_array(block, "K_IDX", {c24::K_IDX[0], c24::K_IDX[1], c24::K_IDX[2]}, "c24");
    check_text_array(block, "PHASES", {c24::PHASES[0], c24::PHASES[1], c24::PHASES[2]}, "c24");
}

// ---- canonical audit digests ----------------------------------------------------------------
void test_audit_digests(const JVal& root) {
    namespace c20 = w141c::c20;
    namespace c24 = w141c::c24;
    const JVal& audit20 = root.at("c20_audit");

    const std::string canonical_json = c20::canonical_audit_json();
    ++g_checks;
    if (canonical_json != audit20.get_str("canonical_json")) {
        std::fprintf(stderr, "MISMATCH c20.canonical_audit_json: byte-identical JSON diverged\n");
        ++g_mismatches;
    }
    CHECK_STR(c20::audit_sha256(), audit20.get_str("audit_sha256"), "c20 audit_sha256");
    CHECK_STR(c20::audit_sha256(),
              "de0495223b7a63af3b1f133db829471aed646f481db83565ff4cd5270fdac6a5",
              "c20 audit_sha256 contract constant");

    const JVal& self20 = audit20.at("self_test");
    const w141c::c20::SelfTestResult result20 = c20::self_test();
    CHECK_STR(result20.status, self20.get_str("status"), "c20 self_test status");
    CHECK_STR(result20.audit_sha256, self20.get_str("audit_sha256"), "c20 self_test digest");
    CHECK_EQ_I(result20.checks, self20.get_num("checks"), "c20 self_test check count");
    CHECK(result20.failed.empty(), "c20 self_test has no failed checks");

    const JVal& audit24 = root.at("c24_audit");
    const w141c::json::Value payload = to_json_value(audit24.at("payload"));
    CHECK_STR(c24::audit_sha256(payload), audit24.get_str("audit_sha256"),
              "c24 audit_sha256(payload)");
    CHECK_STR(c24::audit_sha256(payload),
              "b81deb883176349c4fa671c6c13421ecec55d650db15a89679972cbd30a1a1cf",
              "c24 audit_sha256 contract constant");

    const w141c::c24::SelfTestResult result24 = c24::self_test();
    const JVal& self24 = audit24.at("self_test");
    CHECK(result24.ok == self24.get("ok")->b, "c24 self_test ok");
    CHECK_STR(result24.audit_sha256, self24.get_str("audit_sha256"), "c24 self_test digest");
    const JVal& expected_checks = self24.at("checks");
    CHECK_EQ_I(static_cast<std::int64_t>(result24.checks.size()),
               static_cast<std::int64_t>(expected_checks.arr.size()),
               "c24 self_test check count");
    for (std::size_t index = 0; index < expected_checks.arr.size(); ++index) {
        const JVal& expected = expected_checks.arr[index];
        CHECK_STR(result24.checks[index].first, expected.get_str("name"),
                  "c24 self_test check name");
        CHECK(result24.checks[index].second == expected.get("ok")->b, "c24 self_test check value");
    }
}

// ---- guard: default OFF, contract math always available -------------------------------------
void test_guard_default_off() {
    const w141c::GuardStatus status = w141c::guard_status();
    CHECK(!status.enabled, "guard default is OFF");
    CHECK_STR(std::string(status.setting), "NEFON_W141_CONTRACTS_20_24_GUARDS",
              "guard setting name");
    CHECK_STR(std::string(status.decision), "DISABLED", "guard default decision");
    const w141c::GuardStatus enabled = w141c::guard_status(true);
    CHECK(enabled.enabled, "guard opt-in reports enabled");
    CHECK_STR(std::string(enabled.decision), "ENABLED", "guard opt-in decision");
    // Fail-closed gates stay active regardless of the guard (0 % GPU, 0 B VRAM foundation).
    CHECK(w141c::c20::occupancy_gate(w141c::arg_int(4)).decision == "KILL",
          "occupancy gate kills 4 CTAs with guard OFF");
    CHECK(w141c::c24::router_decision(w141c::arg_text("answer"), w141c::arg_float(0.05)).verdict ==
              "KILL",
          "router bias kills answer phase with guard OFF");
}

// ---- wrong-type fail-closed spot checks (typed, not stringly) -------------------------------
void test_typed_fail_closed() {
    namespace c20 = w141c::c20;
    namespace c24 = w141c::c24;
    CHECK(c20::occupancy_gate(w141c::arg_bool(true)).decision == "KILL",
          "occupancy_gate rejects bool ctas");
    CHECK(c20::occupancy_gate(w141c::arg_none()).decision == "KILL",
          "occupancy_gate rejects None ctas");
    CHECK(c20::ab_gate(w141c::arg_text("141.76"), w141c::arg_float(172.3)).decision == "KILL",
          "ab_gate rejects str rate");
    CHECK(c20::redact_secrets(w141c::arg_int(1)) == "[REDACTED]",
          "c20 redaction returns REDACTED for non-str");
    bool raised = false;
    try {
        static_cast<void>(c24::working_set_bytes(w141c::arg_int(16), w141c::arg_int(656)));
    } catch (const w141c::FailClosedError&) {
        raised = true;
    }
    CHECK(raised, "working_set_bytes rejects k_idx=16");
    raised = false;
    try {
        static_cast<void>(c24::lean_pairs_per_8h(w141c::arg_float(-1.0)));
    } catch (const w141c::FailClosedError&) {
        raised = true;
    }
    CHECK(raised, "lean_pairs_per_8h rejects negative wall time");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string vectors_path = "nefon/tests/w141_c_parity_vectors.json";
        std::string registry_path = "nefon/include/settings_registry.hpp";
        if (argc >= 2) {
            vectors_path = argv[1];
        }
        if (argc >= 3) {
            registry_path = argv[2];
        }
        const std::string json = read_file(vectors_path);
        const JVal root = parse_json(json);

        // Metadata sanity: the reference vectors were generated without torch/numpy.
        const JVal& meta = root.at("meta");
        CHECK(!meta.get("torch_imported")->b, "vectors generated without torch");
        CHECK(!meta.get("numpy_imported")->b, "vectors generated without numpy");

        test_c20_constants(root);
        test_c24_constants(root);
        replay_family(root, "c20_law_cases");
        replay_family(root, "c20_plan_cases");
        replay_family(root, "c20_occupancy_cases");
        replay_family(root, "c20_ab_cases");
        replay_family(root, "c20_misc_cases");
        replay_family(root, "c20_redact_cases");
        replay_family(root, "c24_working_set_cases");
        replay_family(root, "c24_delta_cases");
        replay_family(root, "c24_dkv_cases");
        replay_family(root, "c24_router_cases");
        replay_family(root, "c24_lean_cases");
        replay_family(root, "c24_redact_cases");
        test_audit_digests(root);
        test_guard_default_off();
        test_typed_fail_closed();

        // Settings-registry uniqueness: NEFON_W141_CONTRACTS_20_24_GUARDS exactly once, OFF.
        {
            const std::string source = read_file(registry_path);
            const std::string key = "NEFON_W141_CONTRACTS_20_24_GUARDS";
            std::size_t position = 0;
            int occurrences = 0;
            while (true) {
                position = source.find(key, position);
                if (position == std::string::npos) {
                    break;
                }
                ++occurrences;
                position += key.size();
            }
            CHECK_EQ_I(occurrences, 1, "settings registry key appears exactly once");
            CHECK(source.find("mk_bool(\"NEFON_W141_CONTRACTS_20_24_GUARDS\", \"0\"") !=
                      std::string::npos,
                  "settings registry default is OFF (\"0\")");
        }

        std::printf(
            "W141-C CONTRACT_20+CONTRACT_24 contracts/parity: %d checks, %d mismatches, "
            "%d FAIL\n",
            g_checks, g_mismatches, g_fail);
        return (g_fail == 0 && g_mismatches == 0) ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ERROR: %s\n", error.what());
        return 2;
    }
}
