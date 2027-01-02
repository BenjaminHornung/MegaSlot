// Wave-142-C / CONTRACT_26 + CONTRACT_27 CPU parity harness.
//
// CPU-only, 0 % GPU, 0 B VRAM. Pure C++20, no <regex>, no external dependency.
// Verifies nefon/include/nemochonk_w142_c_contracts_26_27.hpp against deterministic
// Python vectors generated from
//   nemochonk_torch/core_v8_w140c_24h_heal_fp8_portfolio_and_lean180.py
//     (AUDIT_SHA256 e7a477e40dcb93123aeb98db8a81e66b6f4e82dcf62782bacb975af06188053e)
//   nemochonk_torch/core_v8_pro7_async_coproc_w140d_and_deen_minimax.py
//     (self_test audit_sha256 94f4c3cbf5536a2d1ffa247d21f5ab2ed9afcdafc26b84fe226adc291c29feb6)
// via importlib with PYTHONDONTWRITEBYTECODE=1 (no __pycache__ in nemochonk-lab).
//
// argv[1] = parity vectors JSON, argv[2] = settings_registry.hpp path.

#include "nemochonk_w142_c_contracts_26_27.hpp"
#include "settings_registry.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace w142c = hf::nemochonk::w142c;

namespace {

int g_fail = 0;
int g_checks = 0;
int g_mismatch = 0;

#define CHECK(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

#define CHECK_EQ_I(a, b, msg) do { \
    ++g_checks; \
    const long long ck_a = (long long)(a); const long long ck_b = (long long)(b); \
    if (ck_a != ck_b) { \
        std::fprintf(stderr, "FAIL: %s got=%lld expected=%lld (%s:%d)\n", \
                     (msg), ck_a, ck_b, __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

#define CHECK_STR(a, b, msg) do { \
    ++g_checks; \
    const std::string ck_a = (a); const std::string ck_b = (b); \
    if (ck_a != ck_b) { \
        std::fprintf(stderr, "FAIL: %s got=\"%s\" expected=\"%s\" (%s:%d)\n", \
                     (msg), ck_a.c_str(), ck_b.c_str(), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

#define CHECK_NEAR(a, b, msg) do { \
    ++g_checks; \
    const double ck_a = (double)(a); const double ck_b = (double)(b); \
    if (!(std::fabs(ck_a - ck_b) <= 1e-7 * std::max(1.0, std::fabs(ck_b)))) { \
        std::fprintf(stderr, "FAIL: %s got=%.17g expected=%.17g (%s:%d)\n", \
                     (msg), ck_a, ck_b, __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(2);
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

// ---- Minimal JSON parser (objects/arrays/strings/numbers/bool/null) ------------------

struct JVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::string> obj_keys;
    std::vector<JVal> obj_vals;

    bool is_arr() const { return type == ARR; }
    bool is_obj() const { return type == OBJ; }

    const JVal* get(const std::string& key) const {
        if (type != OBJ) return nullptr;
        for (std::size_t i = 0; i < obj_keys.size(); ++i) {
            if (obj_keys[i] == key) return &obj_vals[i];
        }
        return nullptr;
    }
    const JVal& at(const std::string& key) const {
        const JVal* value = get(key);
        if (value == nullptr) {
            std::fprintf(stderr, "JSON missing key: %s\n", key.c_str());
            std::abort();
        }
        return *value;
    }
    std::string get_str(const std::string& key, const std::string& fallback = std::string()) const {
        const JVal* value = get(key);
        return (value != nullptr && value->type == STR) ? value->str : fallback;
    }
    double get_num(const std::string& key, double fallback = 0.0) const {
        const JVal* value = get(key);
        return (value != nullptr && value->type == NUM) ? value->num : fallback;
    }
    long long get_i64(const std::string& key, long long fallback = 0) const {
        const JVal* value = get(key);
        return (value != nullptr && value->type == NUM) ? static_cast<long long>(value->num) : fallback;
    }
};

struct JParser {
    const std::string& s;
    std::size_t i = 0;
    explicit JParser(const std::string& text) : s(text) {}

    void skip_ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }
    [[noreturn]] void fail(const char* msg) const {
        std::fprintf(stderr, "JSON parse error at %zu: %s\n", i, msg);
        std::abort();
    }
    std::string parse_string() {
        skip_ws();
        if (i >= s.size() || s[i] != '"') fail("expected string");
        ++i;
        std::string out;
        while (i < s.size()) {
            const char c = s[i++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (i >= s.size()) fail("bad escape");
            const char e = s[i++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 > s.size()) fail("bad unicode escape");
                    unsigned code = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char digit = s[i++];
                        code <<= 4;
                        if (digit >= '0' && digit <= '9') code |= static_cast<unsigned>(digit - '0');
                        else if (digit >= 'a' && digit <= 'f') code |= static_cast<unsigned>(digit - 'a' + 10);
                        else if (digit >= 'A' && digit <= 'F') code |= static_cast<unsigned>(digit - 'A' + 10);
                        else fail("bad unicode hex");
                    }
                    if (code < 0x80u) {
                        out.push_back(static_cast<char>(code));
                    } else if (code < 0x800u) {
                        out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                    }
                    break;
                }
                default: fail("unknown escape");
            }
        }
        fail("unterminated string");
        return out;
    }
    JVal parse_value() {
        skip_ws();
        if (i >= s.size()) fail("unexpected eof");
        const char c = s[i];
        if (c == '{') {
            ++i;
            JVal out;
            out.type = JVal::OBJ;
            skip_ws();
            if (i < s.size() && s[i] == '}') {
                ++i;
                return out;
            }
            while (true) {
                out.obj_keys.push_back(parse_string());
                skip_ws();
                if (i >= s.size() || s[i] != ':') fail("expected ':'");
                ++i;
                out.obj_vals.push_back(parse_value());
                skip_ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == '}') {
                    ++i;
                    return out;
                }
                fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++i;
            JVal out;
            out.type = JVal::ARR;
            skip_ws();
            if (i < s.size() && s[i] == ']') {
                ++i;
                return out;
            }
            while (true) {
                out.arr.push_back(parse_value());
                skip_ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == ']') {
                    ++i;
                    return out;
                }
                fail("expected ',' or ']'");
            }
        }
        if (c == '"') {
            JVal out;
            out.type = JVal::STR;
            out.str = parse_string();
            return out;
        }
        if (s.compare(i, 4, "true") == 0) {
            i += 4;
            JVal out;
            out.type = JVal::BOOL;
            out.b = true;
            return out;
        }
        if (s.compare(i, 5, "false") == 0) {
            i += 5;
            JVal out;
            out.type = JVal::BOOL;
            out.b = false;
            return out;
        }
        if (s.compare(i, 4, "null") == 0) {
            i += 4;
            JVal out;
            out.type = JVal::NUL;
            return out;
        }
        const char* begin = s.c_str() + i;
        char* end = nullptr;
        const double number = std::strtod(begin, &end);
        if (end == begin) fail("expected number");
        i += static_cast<std::size_t>(end - begin);
        JVal out;
        out.type = JVal::NUM;
        out.num = number;
        return out;
    }
};

JVal parse_json(const std::string& text) {
    JParser parser(text);
    JVal root = parser.parse_value();
    parser.skip_ws();
    return root;
}

// ---- Tagged values: decoded straight into the header's Arg type ------------------------

w142c::Arg decode_tagged(const JVal& node) {
    const std::string kind = node.get_str("t");
    if (kind == "int") return w142c::Arg(node.get_i64("v"));
    if (kind == "float") return w142c::Arg(node.get_num("v"));
    if (kind == "bool") {
        const JVal* value = node.get("v");
        return w142c::Arg(value != nullptr && value->b);
    }
    if (kind == "str") return w142c::Arg(node.get_str("v"));
    if (kind == "strlist") {
        std::vector<std::string> items;
        for (const JVal& item : node.at("v").arr) items.push_back(item.str);
        return w142c::Arg::of_str_list(items);
    }
    if (kind == "nan") return w142c::Arg::nan();
    if (kind == "inf") return w142c::Arg::inf();
    if (kind == "huge") return w142c::Arg::huge_int();
    if (kind == "foreign") return w142c::Arg::foreign(node.get_str("v"));
    if (kind == "none") return w142c::Arg::foreign("None");
    std::fprintf(stderr, "unknown tagged kind: %s\n", kind.c_str());
    std::abort();
}

using Fields = std::map<std::string, w142c::Arg>;

w142c::Arg arg_or(const std::vector<w142c::Arg>& args, std::size_t index, const w142c::Arg& fallback) {
    return (index < args.size()) ? args[index] : fallback;
}

void put_int(Fields& fields, const char* key, long long value) { fields[key] = w142c::Arg(value); }
void put_dbl(Fields& fields, const char* key, double value) { fields[key] = w142c::Arg(value); }
void put_str(Fields& fields, const char* key, const std::string& value) { fields[key] = w142c::Arg(value); }
void put_bool(Fields& fields, const char* key, bool value) { fields[key] = w142c::Arg(value); }

void fields_zero_drift(Fields& out, const w142c::ZeroDriftResult& r) {
    put_str(out, "status", r.status);
    put_int(out, "k_lru", r.k_lru);
    put_dbl(out, "t_heal_ms", r.t_heal_ms);
    put_dbl(out, "alpha_leak", r.alpha_leak);
    put_dbl(out, "hit_loss_pct", r.hit_loss_pct);
    put_dbl(out, "min_free_mib", r.min_free_mib);
    put_dbl(out, "critical_alpha_leak_pct", r.critical_alpha_leak_pct);
    put_str(out, "reason", r.reason);
}

void fields_portfolio(Fields& out, const w142c::PortfolioResult& r) {
    put_str(out, "status", r.status);
    put_str(out, "option", r.option);
    put_dbl(out, "budget_mib", r.budget_mib);
    put_dbl(out, "used_mib", r.used_mib);
    put_dbl(out, "remaining_mib", r.remaining_mib);
    put_dbl(out, "delta_h_pp", r.delta_h_pp);
    put_dbl(out, "extra_tok_s", r.extra_tok_s);
    put_dbl(out, "agg_c1_tok_s", r.agg_c1_tok_s);
    put_dbl(out, "cushion_min", r.cushion_min);
    put_dbl(out, "risk_proxy_pct", r.risk_proxy_pct);
    put_str(out, "reason", r.reason);
}

void fields_lean(Fields& out, const w142c::LeanResult& r) {
    put_str(out, "status", r.status);
    put_int(out, "tokens_per_attempt", r.tokens_per_attempt);
    put_int(out, "pairs", r.pairs);
    put_dbl(out, "hours", r.hours);
    put_dbl(out, "required_tok_s", r.required_tok_s);
    put_dbl(out, "rate_low", r.rate_low);
    put_dbl(out, "rate_high", r.rate_high);
    put_dbl(out, "q_hack", r.q_hack);
    put_str(out, "rate_window", r.rate_window);
    put_str(out, "reason", r.reason);
}

void fields_scheduler(Fields& out, const w142c::SchedulerResult& r) {
    put_str(out, "status", r.status);
    put_dbl(out, "p", r.p);
    put_int(out, "k", r.k);
    put_dbl(out, "entropy_bits", r.entropy_bits);
    put_dbl(out, "info_bits_per_gpu_h", r.info_bits_per_gpu_h);
    put_int(out, "kmax95", r.kmax95);
    put_dbl(out, "q_hack", r.q_hack);
    put_str(out, "reason", r.reason);
}

void fields_ledger(Fields& out, const w142c::KvLedger& r) {
    if (!r.error.empty()) {
        put_str(out, "error", r.error);
        return;
    }
    put_int(out, "tokens_before", r.tokens_before);
    put_int(out, "tokens_after", r.tokens_after);
    put_dbl(out, "bytes_per_token", r.bytes_per_token);
    put_dbl(out, "total_gib", r.total_gib);
    put_dbl(out, "occupied_gib", r.occupied_gib);
    put_dbl(out, "free_mib", r.free_mib);
    put_dbl(out, "kv_before_gib", r.kv_before_gib);
    put_dbl(out, "kv_before_from_tokens_gib", r.kv_before_from_tokens_gib);
    put_dbl(out, "kv_after_gib", r.kv_after_gib);
    put_dbl(out, "freed_gib", r.freed_gib);
    put_dbl(out, "free_after_gib", r.free_after_gib);
    put_dbl(out, "free_after_mib", r.free_after_mib);
    put_int(out, "xtx_free_mib", r.xtx_free_mib);
}

void fields_pro7(Fields& out, const w142c::Pro7GateResult& r) {
    put_str(out, "role", r.role);
    put_str(out, "verdict", r.verdict);
    put_str(out, "reason", r.reason);
    put_dbl(out, "memory_gib", r.memory_gib);
    put_dbl(out, "headroom_gib", r.headroom_gib);
    put_dbl(out, "compute_ms_sentence", r.compute_ms_sentence);
    put_dbl(out, "compute_ms_step", r.compute_ms_step);
    put_dbl(out, "pcie_wire_pct", r.pcie_wire_pct);
    put_dbl(out, "xtx_wait_ms_step", r.xtx_wait_ms_step);
    put_dbl(out, "xtx_wait_pct", r.xtx_wait_pct);
    put_dbl(out, "total_gib", r.total_gib);
    put_dbl(out, "occupied_gib", r.occupied_gib);
    put_dbl(out, "free_mib", r.free_mib);
    put_dbl(out, "kv_before_gib", r.kv_before_gib);
    put_dbl(out, "kv_before_from_tokens_gib", r.kv_before_from_tokens_gib);
    put_dbl(out, "kv_after_gib", r.kv_after_gib);
    put_dbl(out, "freed_gib", r.freed_gib);
    put_dbl(out, "free_after_gib", r.free_after_gib);
    put_dbl(out, "free_after_mib", r.free_after_mib);
    put_int(out, "xtx_free_mib", r.xtx_free_mib);
}

void fields_shape(Fields& out, const w142c::ShapeParetoResult& r) {
    put_str(out, "verdict", r.verdict);
    put_str(out, "reason", r.reason);
    std::string joined;
    for (std::size_t i = 0; i < r.selected_buckets.size(); ++i) {
        if (i != 0) joined += ",";
        joined += r.selected_buckets[i];
    }
    put_str(out, "selected_buckets", joined);
    put_int(out, "m", r.m);
    put_dbl(out, "coverage_pct", r.coverage_pct);
    put_dbl(out, "churn_pct", r.churn_pct);
    put_dbl(out, "net_launches", r.net_launches);
}

void fields_qad(Fields& out, const w142c::QADResult& r) {
    put_str(out, "verdict", r.verdict);
    put_str(out, "reason", r.reason);
    put_dbl(out, "r_kl", r.r_kl);
    put_dbl(out, "f_de", r.f_de);
    put_dbl(out, "p_prose", r.p_prose);
    put_dbl(out, "drift_cap_pp", r.drift_cap_pp);
    put_dbl(out, "w_de", r.w_de);
    put_dbl(out, "w_en", r.w_en);
    put_dbl(out, "w_de_star", r.w_de_star);
    put_dbl(out, "w_en_star", r.w_en_star);
    put_dbl(out, "max_drift_pp", r.max_drift_pp);
    put_dbl(out, "optimal_max_drift_pp", r.optimal_max_drift_pp);
    put_dbl(out, "naive_max_drift_pp", r.naive_max_drift_pp);
    put_dbl(out, "r_crit", r.r_crit);
    put_dbl(out, "r_crit_baseline", r.r_crit_baseline);
    put_bool(out, "feasible", r.feasible);
}

w142c::LeanGateArgs make_lean_args(const std::vector<w142c::Arg>& a) {
    w142c::LeanGateArgs args;
    args.tokens_per_attempt = arg_or(a, 0, w142c::Arg(180));
    args.pairs = arg_or(a, 1, w142c::Arg(w142c::kLean20K));
    args.hours = arg_or(a, 2, w142c::Arg(8.0));
    args.rate_low = arg_or(a, 3, w142c::Arg(w142c::kLeanRateLowTokS));
    args.rate_high = arg_or(a, 4, w142c::Arg(w142c::kLeanRateHighTokS));
    args.q_hack = arg_or(a, 5, w142c::Arg(0.0));
    args.sorry = arg_or(a, 6, w142c::Arg(false));
    args.admit = arg_or(a, 7, w142c::Arg(false));
    args.axioms = arg_or(a, 8, w142c::Arg(false));
    args.native_decide = arg_or(a, 9, w142c::Arg(false));
    args.imports = arg_or(a, 10, w142c::Arg(false));
    args.import_used = arg_or(a, 11, w142c::Arg(false));
    args.unsafe = arg_or(a, 12, w142c::Arg(false));
    return args;
}

bool dispatch(const std::string& call, const std::vector<w142c::Arg>& a,
              const std::vector<double>& grid, bool has_source, Fields* out, bool* raised,
              std::string* py_type, std::string* message) {
    *raised = false;
    try {
        if (call == "critical_alpha_leak_percent") {
            put_dbl(*out, "value",
                    w142c::critical_alpha_leak_percent(arg_or(a, 0, w142c::Arg(w142c::kBestKLru)),
                                                       arg_or(a, 1, w142c::Arg(w142c::kW139RateMibMin))));
            return true;
        }
        if (call == "zero_drift_gate") {
            fields_zero_drift(*out, w142c::zero_drift_gate(
                                        arg_or(a, 0, w142c::Arg(w142c::kBestKLru)),
                                        arg_or(a, 1, w142c::Arg(w142c::kBestTHealMs)),
                                        arg_or(a, 2, w142c::Arg(w142c::kBestAlphaLeak)),
                                        arg_or(a, 3, w142c::Arg(w142c::kBestHitLossPct)),
                                        arg_or(a, 4, w142c::Arg(w142c::kW139RateMibMin)),
                                        arg_or(a, 5, w142c::Arg(w142c::kAllowedLossMib)),
                                        arg_or(a, 6, w142c::Arg(w142c::kHorizonMin)),
                                        arg_or(a, 7, w142c::Arg(w142c::kInitialFreeMib)),
                                        arg_or(a, 8, w142c::Arg(false))));
            return true;
        }
        if (call == "zero_drift_require") {
            fields_zero_drift(*out, w142c::zero_drift_require(
                                        arg_or(a, 0, w142c::Arg(w142c::kBestKLru)),
                                        arg_or(a, 1, w142c::Arg(w142c::kBestTHealMs)),
                                        arg_or(a, 2, w142c::Arg(w142c::kBestAlphaLeak)),
                                        arg_or(a, 3, w142c::Arg(w142c::kBestHitLossPct)),
                                        arg_or(a, 4, w142c::Arg(w142c::kW139RateMibMin)),
                                        arg_or(a, 5, w142c::Arg(w142c::kAllowedLossMib)),
                                        arg_or(a, 6, w142c::Arg(w142c::kHorizonMin)),
                                        arg_or(a, 7, w142c::Arg(w142c::kInitialFreeMib))));
            return true;
        }
        if (call == "zero_drift_gate_config") {
            w142c::ZeroDriftConfig config;
            config.k_lru = static_cast<int>(
                w142c::require_int_lo_hi(arg_or(a, 0, w142c::Arg(w142c::kBestKLru)), "k_lru", 1, 64));
            config.t_heal_ms = arg_or(a, 1, w142c::Arg(w142c::kBestTHealMs)).as_float();
            config.alpha_leak = arg_or(a, 2, w142c::Arg(w142c::kBestAlphaLeak)).as_float();
            config.hit_loss_pct = arg_or(a, 3, w142c::Arg(w142c::kBestHitLossPct)).as_float();
            config.rate_mib_min = arg_or(a, 4, w142c::Arg(w142c::kW139RateMibMin)).as_float();
            config.allowed_loss_mib = arg_or(a, 5, w142c::Arg(w142c::kAllowedLossMib)).as_float();
            config.horizon_min = arg_or(a, 6, w142c::Arg(w142c::kHorizonMin)).as_float();
            config.initial_free_mib = arg_or(a, 7, w142c::Arg(w142c::kInitialFreeMib)).as_float();
            fields_zero_drift(*out, w142c::zero_drift_gate_config(
                                       config, arg_or(a, 8, w142c::Arg(false))));
            return true;
        }
        if (call == "power_law_h") {
            put_dbl(*out, "value",
                    w142c::power_law_h(arg_or(a, 0, w142c::Arg(w142c::kPortfolioC1Mib)),
                                       arg_or(a, 1, w142c::Arg(0.736)),
                                       arg_or(a, 2, w142c::Arg(1.2)),
                                       arg_or(a, 3, w142c::Arg(w142c::kPortfolioC0Mib))));
            return true;
        }
        if (call == "portfolio_option_a") {
            fields_portfolio(*out, w142c::portfolio_option_a(
                                       arg_or(a, 0, w142c::Arg(0.736)), arg_or(a, 1, w142c::Arg(1.2)),
                                       arg_or(a, 2, w142c::Arg(w142c::kAgg0TokS)),
                                       arg_or(a, 3, w142c::Arg(w142c::kTSpillMs)),
                                       arg_or(a, 4, w142c::Arg(w142c::kTStepMs)),
                                       arg_or(a, 5, w142c::Arg(w142c::kPortfolioC0Mib)),
                                       arg_or(a, 6, w142c::Arg(w142c::kPortfolioC1Mib))));
            return true;
        }
        if (call == "portfolio_option_b") {
            fields_portfolio(*out, w142c::portfolio_option_b());
            return true;
        }
        if (call == "portfolio_option_c") {
            fields_portfolio(*out, w142c::portfolio_option_c(
                                       arg_or(a, 0, w142c::Arg(w142c::kMissionRoundedRateMibMin)),
                                       arg_or(a, 1, w142c::Arg(80.26))));
            return true;
        }
        if (call == "best_portfolio_option_a") {
            fields_portfolio(*out, w142c::best_portfolio_option_a());
            return true;
        }
        if (call == "portfolio_gate") {
            fields_portfolio(*out, w142c::portfolio_gate(arg_or(a, 0, w142c::Arg("A")),
                                                        arg_or(a, 1, w142c::Arg(false))));
            return true;
        }
        if (call == "portfolio_require") {
            fields_portfolio(*out, w142c::portfolio_require(arg_or(a, 0, w142c::Arg("A"))));
            return true;
        }
        if (call == "portfolio_gate_a") {
            fields_portfolio(*out, w142c::portfolio_gate_a(
                                       arg_or(a, 0, w142c::Arg(0.736)), arg_or(a, 1, w142c::Arg(1.2)),
                                       arg_or(a, 2, w142c::Arg(w142c::kAgg0TokS)),
                                       arg_or(a, 3, w142c::Arg(w142c::kTSpillMs)),
                                       arg_or(a, 4, w142c::Arg(w142c::kTStepMs)),
                                       arg_or(a, 5, w142c::Arg(w142c::kPortfolioC0Mib)),
                                       arg_or(a, 6, w142c::Arg(w142c::kPortfolioC1Mib)),
                                       arg_or(a, 7, w142c::Arg(false))));
            return true;
        }
        if (call == "portfolio_gate_c") {
            fields_portfolio(*out, w142c::portfolio_gate_c(
                                       arg_or(a, 0, w142c::Arg(w142c::kMissionRoundedRateMibMin)),
                                       arg_or(a, 1, w142c::Arg(80.26)),
                                       arg_or(a, 2, w142c::Arg(false))));
            return true;
        }
        if (call == "lean_required_tok_s") {
            put_dbl(*out, "value",
                    w142c::lean_required_tok_s(arg_or(a, 0, w142c::Arg(180)),
                                               arg_or(a, 1, w142c::Arg(w142c::kLean20K)),
                                               arg_or(a, 2, w142c::Arg(8.0))));
            return true;
        }
        if (call == "lean_curriculum_gate" || call == "lean_curriculum_require") {
            const w142c::LeanGateArgs args = make_lean_args(a);
            // Python order: (..., unsafe, source=None, *, raise_on_kill=False). The vector
            // row flags the presence of `source` explicitly.
            const w142c::Arg source = has_source ? a[13] : w142c::Arg();
            const w142c::Arg raise_on_kill =
                arg_or(a, has_source ? 14u : 13u, w142c::Arg(false));
            if (call == "lean_curriculum_gate") {
                fields_lean(*out, w142c::lean_curriculum_gate(args, source, has_source, raise_on_kill));
            } else {
                fields_lean(*out, w142c::lean_curriculum_require(args, source, has_source));
            }
            return true;
        }
        if (call == "binary_entropy") {
            put_dbl(*out, "value", w142c::binary_entropy(arg_or(a, 0, w142c::Arg(0.5))));
            return true;
        }
        if (call == "scheduler_kmax95") {
            put_int(*out, "value", w142c::scheduler_kmax95(arg_or(a, 0, w142c::Arg(0.70))));
            return true;
        }
        if (call == "information_gain_scheduler") {
            fields_scheduler(*out, w142c::information_gain_scheduler(
                                       arg_or(a, 0, w142c::Arg(0.70)), arg_or(a, 1, w142c::Arg(1)),
                                       arg_or(a, 2, w142c::Arg(w142c::kLeanC0S)),
                                       arg_or(a, 3, w142c::Arg(w142c::kLeanCS)),
                                       arg_or(a, 4, w142c::Arg(0.0))));
            return true;
        }
        if (call == "information_gain_require") {
            fields_scheduler(*out, w142c::information_gain_require(
                                       arg_or(a, 0, w142c::Arg(0.70)), arg_or(a, 1, w142c::Arg(1)),
                                       arg_or(a, 2, w142c::Arg(w142c::kLeanC0S)),
                                       arg_or(a, 3, w142c::Arg(w142c::kLeanCS)),
                                       arg_or(a, 4, w142c::Arg(0.0))));
            return true;
        }
        if (call == "optimize_information_gain_default") {
            fields_scheduler(*out, w142c::optimize_information_gain());
            return true;
        }
        if (call == "optimize_information_gain") {
            fields_scheduler(*out, w142c::optimize_information_gain(
                                       grid, arg_or(a, 0, w142c::Arg(w142c::kLeanC0S)),
                                       arg_or(a, 1, w142c::Arg(w142c::kLeanCS)),
                                       arg_or(a, 2, w142c::Arg(0.0))));
            return true;
        }
        if (call == "kv_slab_ledger") {
            fields_ledger(*out, w142c::kv_slab_ledger(
                                    arg_or(a, 0, w142c::Arg(w142c::kKvTokensBefore)),
                                    arg_or(a, 1, w142c::Arg(w142c::kKvTokensAfter)),
                                    arg_or(a, 2, w142c::Arg(w142c::kKvBytesPerToken)),
                                    arg_or(a, 3, w142c::Arg(w142c::kPro7TotalGib)),
                                    arg_or(a, 4, w142c::Arg(w142c::kPro7OccupiedGib)),
                                    arg_or(a, 5, w142c::Arg(w142c::kPro7FreeMib))));
            return true;
        }
        if (call == "pro7_async_coproc_gate") {
            fields_pro7(*out, w142c::pro7_async_coproc_gate(
                                       a.at(0), arg_or(a, 1, w142c::Arg(w142c::kKvTokensBefore)),
                                       arg_or(a, 2, w142c::Arg(w142c::kKvTokensAfter)),
                                       arg_or(a, 3, w142c::Arg(w142c::kKvBytesPerToken)),
                                       arg_or(a, 4, w142c::Arg(w142c::kPro7TotalGib)),
                                       arg_or(a, 5, w142c::Arg(w142c::kPro7OccupiedGib)),
                                       arg_or(a, 6, w142c::Arg(w142c::kPro7FreeMib))));
            return true;
        }
        if (call == "role_a_gate" || call == "role_b_gate" || call == "role_c_gate") {
            const w142c::Arg tb = arg_or(a, 0, w142c::Arg(w142c::kKvTokensBefore));
            const w142c::Arg ta = arg_or(a, 1, w142c::Arg(w142c::kKvTokensAfter));
            const w142c::Arg bpt = arg_or(a, 2, w142c::Arg(w142c::kKvBytesPerToken));
            const w142c::Arg tg = arg_or(a, 3, w142c::Arg(w142c::kPro7TotalGib));
            const w142c::Arg og = arg_or(a, 4, w142c::Arg(w142c::kPro7OccupiedGib));
            const w142c::Arg fm = arg_or(a, 5, w142c::Arg(w142c::kPro7FreeMib));
            if (call == "role_a_gate") fields_pro7(*out, w142c::role_a_gate(tb, ta, bpt, tg, og, fm));
            else if (call == "role_b_gate") fields_pro7(*out, w142c::role_b_gate(tb, ta, bpt, tg, og, fm));
            else fields_pro7(*out, w142c::role_c_gate(tb, ta, bpt, tg, og, fm));
            return true;
        }
        if (call == "shape_pareto_gate") {
            fields_shape(*out, w142c::shape_pareto_gate(arg_or(a, 0, w142c::Arg("B1-B4")),
                                                        arg_or(a, 1, w142c::Arg(16))));
            return true;
        }
        if (call == "shape_pareto_default") {
            fields_shape(*out, w142c::shape_pareto_default());
            return true;
        }
        if (call == "shape_pareto_b5") {
            fields_shape(*out, w142c::shape_pareto_b5());
            return true;
        }
        if (call == "baseline_critical_ratio") {
            put_dbl(*out, "value", w142c::baseline_critical_ratio(arg_or(a, 0, w142c::Arg(1.35))));
            return true;
        }
        if (call == "qad_minimax") {
            fields_qad(*out, w142c::qad_minimax(arg_or(a, 0, w142c::Arg(1.0)),
                                                arg_or(a, 1, w142c::Arg(1.35)),
                                                arg_or(a, 2, w142c::Arg(w142c::kPProse)),
                                                arg_or(a, 3, w142c::Arg(w142c::kDriftCapPp))));
            return true;
        }
        if (call == "qad_weights") {
            const w142c::QADResult r = w142c::qad_minimax(arg_or(a, 0, w142c::Arg(1.0)),
                                                          arg_or(a, 1, w142c::Arg(1.35)));
            put_dbl(*out, "w_de", r.w_de);
            put_dbl(*out, "w_en", r.w_en);
            return true;
        }
    } catch (const w142c::W142CException& e) {
        *raised = true;
        *py_type = e.py_type();
        *message = e.message();
        return true;
    }
    return false;
}

// ---- field comparison -----------------------------------------------------------------

std::string describe(const w142c::Arg& value) {
    switch (value.kind()) {
        case w142c::Arg::Kind::Int:   return std::to_string(value.as_int());
        case w142c::Arg::Kind::Float: {
            char buffer[64];
            std::snprintf(buffer, sizeof(buffer), "%.17g", value.as_float());
            return std::string(buffer);
        }
        case w142c::Arg::Kind::Bool:  return value.as_bool() ? "true" : "false";
        case w142c::Arg::Kind::Str:   return value.as_str();
        case w142c::Arg::Kind::StrList:
        case w142c::Arg::Kind::Foreign: return value.type_name();
    }
    return std::string();
}

bool compare_field(const std::string& key, const w142c::Arg& expected, const w142c::Arg& actual) {
    switch (expected.kind()) {
        case w142c::Arg::Kind::Float: {
            if (!actual.is_float()) return false;
            const double want = expected.as_float();
            const double got = actual.as_float();
            if (std::isnan(want) || std::isnan(got)) return std::isnan(want) && std::isnan(got);
            if (std::isinf(want) || std::isinf(got)) return want == got;
            return std::fabs(got - want) <= 1e-7 * std::max(1.0, std::fabs(want));
        }
        case w142c::Arg::Kind::Int:
            return actual.is_int() && actual.as_int() == expected.as_int();
        case w142c::Arg::Kind::Bool:
            return actual.is_bool() && actual.as_bool() == expected.as_bool();
        case w142c::Arg::Kind::Str:
            return actual.is_str() && actual.as_str() == expected.as_str();
        case w142c::Arg::Kind::StrList:
        case w142c::Arg::Kind::Foreign:
            (void)key;
            return false;
    }
    return false;
}

void compare_fields(const std::string& call, const Fields& expected, const Fields& actual) {
    for (const auto& entry : expected) {
        const auto found = actual.find(entry.first);
        ++g_checks;
        if (found == actual.end()) {
            std::fprintf(stderr, "MISMATCH %s.%s: field missing\n", call.c_str(), entry.first.c_str());
            ++g_mismatch;
            ++g_fail;
            continue;
        }
        if (!compare_field(entry.first, entry.second, found->second)) {
            std::fprintf(stderr, "MISMATCH %s.%s: got kind=%s value=%s expected kind=%s value=%s\n",
                         call.c_str(), entry.first.c_str(), found->second.type_name().c_str(),
                         describe(found->second).c_str(), entry.second.type_name().c_str(),
                         describe(entry.second).c_str());
            ++g_mismatch;
            ++g_fail;
        }
    }
}

// ---- sections -------------------------------------------------------------------------

void test_reference_modules(const JVal& root) {
    const JVal& modules = root.at("reference_modules");
    CHECK(modules.is_arr(), "reference_modules is an array");
    std::size_t index = 0;
    for (const JVal& entry : modules.arr) {
        CHECK(!entry.get_str("module").empty(), "reference module name present");
        CHECK_EQ_I(entry.get_str("sha256").size(), 64, "reference module sha256 length");
        ++index;
    }
    CHECK_EQ_I(index, 2, "exactly two reference modules");
}

void test_constants(const JVal& root) {
    const JVal& constants = root.at("constants");

    const JVal& c26i = constants.at("c26_int");
    CHECK_EQ_I(w142c::kBestKLru, c26i.get_i64("BEST_K_LRU"), "BEST_K_LRU");
    CHECK_EQ_I(w142c::kLean20K, c26i.get_i64("LEAN_20K"), "LEAN_20K");
    CHECK_EQ_I(w142c::kMaxSchedulerK, c26i.get_i64("MAX_SCHEDULER_K"), "MAX_SCHEDULER_K");
    CHECK_EQ_I(w142c::kMaxLeanTokens, c26i.get_i64("MAX_LEAN_TOKENS"), "MAX_LEAN_TOKENS");
    CHECK_EQ_I(w142c::kMaxLeanPairs, c26i.get_i64("MAX_LEAN_PAIRS"), "MAX_LEAN_PAIRS");
    CHECK_EQ_I(w142c::kMaxPGrid, c26i.get_i64("MAX_P_GRID"), "MAX_P_GRID");

    const JVal& c26f = constants.at("c26_float");
    CHECK_NEAR(w142c::kW138RateMibMin, c26f.get_num("W138_RATE_MIB_MIN"), "W138_RATE_MIB_MIN");
    CHECK_NEAR(w142c::kW139RateMibMin, c26f.get_num("W139_RATE_MIB_MIN"), "W139_RATE_MIB_MIN");
    CHECK_NEAR(w142c::kW139KibReq, c26f.get_num("W139_KIB_REQ"), "W139_KIB_REQ");
    CHECK_NEAR(w142c::kW139KibEvict, c26f.get_num("W139_KIB_EVICT"), "W139_KIB_EVICT");
    CHECK_NEAR(w142c::kMissionRoundedRateMibMin, c26f.get_num("MISSION_ROUNDED_RATE_MIB_MIN"),
               "MISSION_ROUNDED_RATE_MIB_MIN");
    CHECK_NEAR(w142c::kAllowedLossMib, c26f.get_num("ALLOWED_LOSS_MIB"), "ALLOWED_LOSS_MIB");
    CHECK_NEAR(w142c::kHorizonMin, c26f.get_num("HORIZON_MIN"), "HORIZON_MIN");
    CHECK_NEAR(w142c::kInitialFreeMib, c26f.get_num("INITIAL_FREE_MIB"), "INITIAL_FREE_MIB");
    CHECK_NEAR(w142c::kHealCreditMib, c26f.get_num("HEAL_CREDIT_MIB"), "HEAL_CREDIT_MIB");
    CHECK_NEAR(w142c::kBestTHealMs, c26f.get_num("BEST_T_HEAL_MS"), "BEST_T_HEAL_MS");
    CHECK_NEAR(w142c::kBestAlphaLeak, c26f.get_num("BEST_ALPHA_LEAK"), "BEST_ALPHA_LEAK");
    CHECK_NEAR(w142c::kBestHitLossPct, c26f.get_num("BEST_HIT_LOSS_PCT"), "BEST_HIT_LOSS_PCT");
    CHECK_NEAR(w142c::kBestMinFreeMib, c26f.get_num("BEST_MIN_FREE_MIB"), "BEST_MIN_FREE_MIB");
    CHECK_NEAR(w142c::kAlphaLeakCriticalK4, c26f.get_num("ALPHA_LEAK_CRITICAL_K4"),
               "ALPHA_LEAK_CRITICAL_K4");
    CHECK_NEAR(w142c::kAlphaLeakCriticalK64, c26f.get_num("ALPHA_LEAK_CRITICAL_K64"),
               "ALPHA_LEAK_CRITICAL_K64");
    CHECK_NEAR(w142c::kAlphaLeakCriticalRoundedRate,
               c26f.get_num("ALPHA_LEAK_CRITICAL_ROUNDED_RATE"), "ALPHA_LEAK_CRITICAL_ROUNDED_RATE");
    CHECK_NEAR(w142c::kPortfolioC0Mib, c26f.get_num("PORTFOLIO_C0_MIB"), "PORTFOLIO_C0_MIB");
    CHECK_NEAR(w142c::kPortfolioC1Mib, c26f.get_num("PORTFOLIO_C1_MIB"), "PORTFOLIO_C1_MIB");
    CHECK_NEAR(w142c::kPortfolioDeltaMib, c26f.get_num("PORTFOLIO_DELTA_MIB"), "PORTFOLIO_DELTA_MIB");
    CHECK_NEAR(w142c::kPortfolioBudgetMib, c26f.get_num("PORTFOLIO_BUDGET_MIB"),
               "PORTFOLIO_BUDGET_MIB");
    CHECK_NEAR(w142c::kOptionBMib, c26f.get_num("OPTION_B_MIB"), "OPTION_B_MIB");
    CHECK_NEAR(w142c::kOptionBOverMib, c26f.get_num("OPTION_B_OVER_MIB"), "OPTION_B_OVER_MIB");
    CHECK_NEAR(w142c::kAgg0TokS, c26f.get_num("AGG0_TOK_S"), "AGG0_TOK_S");
    CHECK_NEAR(w142c::kTSpillMs, c26f.get_num("T_SPILL_MS"), "T_SPILL_MS");
    CHECK_NEAR(w142c::kTStepMs, c26f.get_num("T_STEP_MS"), "T_STEP_MS");
    CHECK_NEAR(w142c::kLeanC0S, c26f.get_num("LEAN_C0_S"), "LEAN_C0_S");
    CHECK_NEAR(w142c::kLeanCS, c26f.get_num("LEAN_C_S"), "LEAN_C_S");
    CHECK_NEAR(w142c::kLean8hS, c26f.get_num("LEAN_8H_S"), "LEAN_8H_S");
    CHECK_NEAR(w142c::kLeanRateLowTokS, c26f.get_num("LEAN_RATE_LOW_TOK_S"), "LEAN_RATE_LOW_TOK_S");
    CHECK_NEAR(w142c::kLeanRateHighTokS, c26f.get_num("LEAN_RATE_HIGH_TOK_S"),
               "LEAN_RATE_HIGH_TOK_S");
    CHECK_NEAR(w142c::kLean400RequiredTokS, c26f.get_num("LEAN_400_REQUIRED_TOK_S"),
               "LEAN_400_REQUIRED_TOK_S");
    CHECK_NEAR(w142c::kLean180RequiredTokS, c26f.get_num("LEAN_180_REQUIRED_TOK_S"),
               "LEAN_180_REQUIRED_TOK_S");
    CHECK_NEAR(w142c::kLean220RequiredTokS, c26f.get_num("LEAN_220_REQUIRED_TOK_S"),
               "LEAN_220_REQUIRED_TOK_S");
    CHECK_NEAR(w142c::kMaxLeanHours, c26f.get_num("MAX_LEAN_HOURS"), "MAX_LEAN_HOURS");

    const JVal& c26s = constants.at("c26_strings");
    CHECK_STR(std::string(w142c::kReferenceAuditSha256), c26s.get_str("reference_audit_sha256"),
              "reference audit sha256");
    CHECK_STR(std::string(w142c::kSecretCanary), c26s.get_str("secret_canary"), "secret canary");
    CHECK_STR(w142c::audit_sha256(), c26s.get_str("audit_sha256"), "AUDIT_SHA256");

    const JVal& c27i = constants.at("c27_int");
    CHECK_EQ_I(w142c::kShapeTotalCalls, c27i.get_i64("SHAPE_TOTAL_CALLS"), "SHAPE_TOTAL_CALLS");
    CHECK_EQ_I(w142c::kShapeCaptures, c27i.get_i64("SHAPE_CAPTURES"), "SHAPE_CAPTURES");
    CHECK_EQ_I(w142c::kShapeGraphCap, c27i.get_i64("SHAPE_GRAPH_CAP"), "SHAPE_GRAPH_CAP");
    CHECK_EQ_I(w142c::kKvTokensBefore, c27i.get_i64("KV_TOKENS_BEFORE"), "KV_TOKENS_BEFORE");
    CHECK_EQ_I(w142c::kKvTokensAfter, c27i.get_i64("KV_TOKENS_AFTER"), "KV_TOKENS_AFTER");

    const JVal& c27f = constants.at("c27_float");
    CHECK_NEAR(w142c::kKvBytesPerToken, c27f.get_num("kv_bytes_per_token"), "kv_bytes_per_token");
    CHECK_NEAR(w142c::kGib, 1073741824.0, "GIB");
    CHECK_NEAR(w142c::kPro7TotalGib, c27f.get_num("pro7_total_gib"), "pro7_total_gib");
    CHECK_NEAR(w142c::kPro7OccupiedGib, c27f.get_num("pro7_occupied_gib"), "pro7_occupied_gib");
    CHECK_NEAR(w142c::kPro7FreeMib, c27f.get_num("pro7_free_mib"), "pro7_free_mib");
    CHECK_NEAR(w142c::kKvAfterGib, c27f.get_num("kv_after_gib"), "kv_after_gib");
    CHECK_NEAR(w142c::kKvBeforeFromTokensGib, c27f.get_num("kv_before_from_tokens_gib"),
               "kv_before_from_tokens_gib");
    CHECK_NEAR(w142c::kFreedGib, c27f.get_num("freed_gib"), "freed_gib");
    CHECK_NEAR(w142c::kFreeAfterGib, c27f.get_num("free_after_gib"), "free_after_gib");
    CHECK_NEAR(w142c::kFreeAfterMib, c27f.get_num("free_after_mib"), "free_after_mib");
    CHECK_NEAR(w142c::kShapeTotalSaved, c27f.get_num("shape_total_saved"), "shape_total_saved");
    CHECK_NEAR(w142c::kShapeResetCost, c27f.get_num("shape_reset_cost"), "shape_reset_cost");
    CHECK_NEAR(w142c::kPProse, c27f.get_num("p_prose"), "p_prose");
    CHECK_NEAR(w142c::kDriftCapPp, c27f.get_num("drift_cap_pp"), "drift_cap_pp");
    CHECK_NEAR(w142c::baseline_cap_pp(), c27f.get_num("baseline_cap_pp"), "BASELINE_CAP_PP");
    CHECK_NEAR(w142c::kQadK, c27f.get_num("qad_k"), "qad_k");
    CHECK_NEAR(w142c::kQadNum, c27f.get_num("qad_num"), "qad_num");
    CHECK_NEAR(w142c::kQadDecay, c27f.get_num("qad_decay"), "qad_decay");

    const JVal& roles = constants.at("c27_roles");
    CHECK_EQ_I(roles.arr.size(), 3, "three Pro-VII roles");
    const w142c::RoleSpec expected_roles[3] = {w142c::kRoleA, w142c::kRoleB, w142c::kRoleC};
    for (std::size_t i = 0; i < roles.arr.size() && i < 3; ++i) {
        const JVal& row = roles.arr[i];
        CHECK_STR(std::string(expected_roles[i].role), row.get_str("role"), "role name");
        CHECK_NEAR(expected_roles[i].memory_gib, row.get_num("memory_gib"), "role memory_gib");
        CHECK_NEAR(expected_roles[i].compute_ms_sentence, row.get_num("compute_ms_sentence"),
                   "role compute_ms_sentence");
        CHECK_NEAR(expected_roles[i].compute_ms_step, row.get_num("compute_ms_step"),
                   "role compute_ms_step");
        CHECK_NEAR(expected_roles[i].pcie_wire_pct, row.get_num("pcie_wire_pct"), "role pcie_wire_pct");
        CHECK_NEAR(expected_roles[i].xtx_wait_ms_step, row.get_num("xtx_wait_ms_step"),
                   "role xtx_wait_ms_step");
        CHECK_NEAR(expected_roles[i].xtx_wait_pct, row.get_num("xtx_wait_pct"), "role xtx_wait_pct");
        const JVal* async_flag = row.get("is_async");
        CHECK_EQ_I(expected_roles[i].is_async ? 1 : 0,
                   (async_flag != nullptr && async_flag->b) ? 1 : 0, "role is_async");
    }

    const JVal& shapes = constants.at("c27_shapes");
    CHECK_EQ_I(shapes.arr.size(), 5, "five W140-D shape buckets");
    for (std::size_t i = 0; i < shapes.arr.size() && i < 5; ++i) {
        const JVal& row = shapes.arr[i];
        const w142c::ShapeSpec& spec = w142c::kShapeSpecs[i];
        CHECK_STR(std::string(spec.name), row.get_str("name"), "shape name");
        CHECK_EQ_I(spec.calls, row.get_i64("calls"), "shape calls");
        CHECK_NEAR(spec.gross_weight, row.get_num("gross_weight"), "shape gross_weight");
        CHECK_NEAR(spec.new_keys_per_call, row.get_num("new_keys_per_call"), "shape new_keys_per_call");
        CHECK_EQ_I(spec.min_m, row.get_i64("min_m"), "shape min_m");
    }

    // Contract invariants stated by CONTRACT_26/27.
    CHECK_NEAR(w142c::kPortfolioC1Mib - w142c::kPortfolioC0Mib, w142c::kPortfolioDeltaMib,
               "C1 - C0 == delta");
    CHECK_NEAR(w142c::kOptionBMib - w142c::kPortfolioBudgetMib, w142c::kOptionBOverMib, "B over by 0.045");
    CHECK(w142c::kOptionBMib > w142c::kPortfolioBudgetMib, "option B is strictly dominated");
}

void test_calls(const JVal& root) {
    const JVal& calls = root.at("calls");
    CHECK(calls.is_arr(), "calls is an array");
    for (const JVal& row : calls.arr) {
        const std::string call = row.get_str("call");
        std::vector<w142c::Arg> args;
        const JVal* raw_args = row.get("args");
        if (raw_args != nullptr) {
            for (const JVal& node : raw_args->arr) args.push_back(decode_tagged(node));
        }
        std::vector<double> grid;
        const JVal* raw_grid = row.get("grid");
        if (raw_grid != nullptr) {
            for (const JVal& node : raw_grid->arr) grid.push_back(node.num);
        }
        Fields actual;
        bool raised = false;
        std::string py_type;
        std::string message;
        const JVal* source_flag = row.get("has_source");
        const bool has_source = (source_flag != nullptr && source_flag->b);
        if (!dispatch(call, args, grid, has_source, &actual, &raised, &py_type, &message)) {
            std::fprintf(stderr, "FAIL: unhandled call %s with %zu args\n", call.c_str(), args.size());
            ++g_fail;
            ++g_checks;
            continue;
        }
        const std::string outcome = row.get_str("outcome");
        ++g_checks;
        if (outcome == "raise") {
            if (!raised) {
                std::fprintf(stderr, "MISMATCH %s: expected %s, got a value\n", call.c_str(),
                             row.get_str("py_type").c_str());
                ++g_mismatch;
                ++g_fail;
                continue;
            }
            const std::string expected_type = row.get_str("py_type");
            const std::string expected_message = row.get_str("message");
            if (py_type != expected_type) {
                std::fprintf(stderr, "MISMATCH %s: py_type got=%s expected=%s\n", call.c_str(),
                             py_type.c_str(), expected_type.c_str());
                ++g_mismatch;
                ++g_fail;
            }
            if (message != expected_message) {
                std::fprintf(stderr, "MISMATCH %s: message got=\"%s\" expected=\"%s\"\n",
                             call.c_str(), message.c_str(), expected_message.c_str());
                ++g_mismatch;
                ++g_fail;
            }
            continue;
        }
        if (raised) {
            std::fprintf(stderr, "MISMATCH %s: unexpected %s: %s\n", call.c_str(), py_type.c_str(),
                         message.c_str());
            ++g_mismatch;
            ++g_fail;
            continue;
        }
        Fields expected;
        const JVal& fields_node = row.at("fields");
        for (std::size_t i = 0; i < fields_node.obj_keys.size(); ++i) {
            expected[fields_node.obj_keys[i]] = decode_tagged(fields_node.obj_vals[i]);
        }
        compare_fields(call, expected, actual);
    }
}

void test_redaction(const JVal& root) {
    for (const JVal& row : root.at("redaction_c26").arr) {
        const std::string out = w142c::redact_secrets(
            std::map<std::string, std::string>{{"canary", row.get_str("in")}})["canary"];
        ++g_checks;
        if (out != row.get_str("out")) {
            std::fprintf(stderr, "MISMATCH redact_c26 in=\"%s\" got=\"%s\" expected=\"%s\"\n",
                         row.get_str("in").c_str(), out.c_str(), row.get_str("out").c_str());
            ++g_mismatch;
            ++g_fail;
        }
    }
    for (const JVal& row : root.at("redaction_c27").arr) {
        const std::string out = w142c::redact_secrets(row.get_str("in"));
        ++g_checks;
        if (out != row.get_str("out")) {
            std::fprintf(stderr, "MISMATCH redact_c27 in=\"%s\" got=\"%s\" expected=\"%s\"\n",
                         row.get_str("in").c_str(), out.c_str(), row.get_str("out").c_str());
            ++g_mismatch;
            ++g_fail;
        }
    }
}

void test_self_test(const JVal& root) {
    const JVal& section = root.at("self_test");
    const JVal& c26 = section.at("c26");
    const w142c::SelfTestReport26 report = w142c::self_test_contract_26();
    CHECK(report.all_pass, "contract-26 self_test all_pass");
    CHECK_STR(report.audit_sha256, c26.get_str("audit_sha256"), "contract-26 audit_sha256");
    CHECK_STR(report.reference_audit_sha256, c26.get_str("reference_audit_sha256"),
              "contract-26 reference audit_sha256");
    CHECK_STR(report.self_test_sha256, c26.get_str("self_test_sha256"), "contract-26 self_test_sha256");
    CHECK_STR(report.canonical_payload, c26.get_str("canonical_audit_payload"),
              "contract-26 canonical audit payload");
    const JVal& names = c26.at("checks");
    CHECK_EQ_I(report.checks.size(), names.arr.size(), "contract-26 check count");
    for (std::size_t i = 0; i < names.arr.size() && i < report.checks.size(); ++i) {
        CHECK_STR(report.checks[i], names.arr[i].str, "contract-26 check name");
    }

    const JVal& c27 = section.at("c27");
    const w142c::SelfTestReport27 report27 = w142c::self_test_contract_27();
    CHECK(report27.ok, "contract-27 self_test ok");
    CHECK_EQ_I(report27.checks_passed, c27.get_i64("checks_passed"), "contract-27 checks_passed");
    CHECK_EQ_I(report27.checks_total, c27.get_i64("checks_total"), "contract-27 checks_total");
    CHECK_STR(report27.audit_sha256, c27.get_str("audit_sha256"), "contract-27 audit_sha256");
}

void test_sha256_vectors() {
    CHECK_STR(w142c::sha256_hex(""),
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 empty");
    CHECK_STR(w142c::sha256_hex("abc"),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
    CHECK_STR(w142c::sha256_hex(std::string(200, 'a')),
              "c2a908d98f5df987ade41b5fce213067efbcc21ef2240212a41e54b5e7c28ae5",
              "sha256 200 x a");
    CHECK_STR(w142c::sha256_hex(std::string(1000000, 'a')),
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
              "sha256 1M x a");
}

void test_value_semantics() {
    // The C++ analogue of the Python frozen slotted snapshot: copies are independent.
    w142c::Pro7GateResult original;
    w142c::Pro7GateResult copy = original;
    copy.verdict = "GO";
    CHECK_STR(original.verdict, "KILL", "value semantics keep the original snapshot");

    // A gate never mutates shared state: two calls agree.
    CHECK_STR(w142c::audit_sha256(), w142c::audit_sha256(), "audit_sha256 is deterministic");
    CHECK_EQ_I(w142c::kv_slab_ledger().xtx_free_mib, 0, "KV ledger has 0 MiB XTX");
}

std::string g_settings_registry_path = "nefon/include/settings_registry.hpp";

void test_settings_registry_uniqueness() {
    const std::string source = read_file(g_settings_registry_path);
    const std::string key = "NEFON_W142_CONTRACTS_26_27_GUARDS";

    std::size_t position = 0;
    int count = 0;
    while (true) {
        position = source.find(key, position);
        if (position == std::string::npos) break;
        ++count;
        position += key.size();
    }
    CHECK_EQ_I(count, 1, "NEFON_W142_CONTRACTS_26_27_GUARDS appears exactly once in the header");

    const std::string needle = "mk_bool(\"" + key + "\", \"0\"";
    CHECK(source.find(needle) != std::string::npos, "registry default is OFF (\"0\")");

    const std::size_t entry = source.find(needle);
    if (entry != std::string::npos) {
        const std::string window = source.substr(entry, 1400);
        CHECK(window.find("CONTRACT_26") != std::string::npos, "entry documents CONTRACT_26");
        CHECK(window.find("CONTRACT_27") != std::string::npos, "entry documents CONTRACT_27");
        CHECK(window.find("default 0") != std::string::npos, "entry states default 0");
        CHECK(window.find("0 B VRAM") != std::string::npos, "entry states 0 B VRAM");
    }

    // Parsed-table check: exactly one Spec with this name, Bool, default "0", wired.
    const std::vector<hf::settings::Spec>& specs = hf::settings::registry();
    int hits = 0;
    for (const auto& spec : specs) {
        const std::string name = (spec.name != nullptr) ? spec.name : "";
        if (name != key) continue;
        ++hits;
        CHECK(spec.type == hf::settings::Type::Bool, "guard spec is Bool");
        CHECK_STR((spec.default_value != nullptr) ? spec.default_value : "", "0",
                  "guard spec default is 0");
        CHECK(!spec.reserved, "guard spec is wired, not reserved");
    }
    CHECK_EQ_I(hits, 1, "guard appears exactly once in the parsed registry");

    // The whole table stays injective.
    std::map<std::string, int> seen;
    int duplicates = 0;
    for (const auto& spec : specs) {
        const std::string name = (spec.name != nullptr) ? spec.name : "";
        if (++seen[name] > 1) ++duplicates;
    }
    CHECK_EQ_I(duplicates, 0, "settings registry has 0 duplicate flag names");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string json_path = (argc >= 2) ? argv[1] : "/tmp/w142c_gen/vectors.json";
        if (argc >= 3) g_settings_registry_path = argv[2];

        const JVal root = parse_json(read_file(json_path));
        CHECK_STR(root.get_str("contract"), "CONTRACT_26_27", "vector contract id");

        test_reference_modules(root);
        test_constants(root);
        test_calls(root);
        test_redaction(root);
        test_self_test(root);
        test_sha256_vectors();
        test_value_semantics();
        test_settings_registry_uniqueness();

        std::printf("W142-C CONTRACT_26/27 parity: %d checks, %d mismatches, %d FAIL\n", g_checks,
                    g_mismatch, g_fail);
        return (g_fail == 0) ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
}
