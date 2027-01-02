// Wave-141-F / CONTRACT_25:
//   N83-Pi129 Wave-140 joint roofline + Top-62 MALL lock + ST06 Policy A/B/C + Lean W*.
//
// CPU-only, 0% GPU, 0 B VRAM. Pure C++20. Verifies the C++20 foundation header
// (nemochonk_w141_f_contract_25.hpp) against deterministic Python reference vectors
// generated from nemochonk_torch/core_v8_w140_joint_roofline_and_top62_lock.py via
// importlib (canonical self_test audit_sha256
// 1e95a8f0743c27216220806109c39c87b5c1c09dce08b1d5ef726adbb5304020).
//
// argv[1] = parity vectors JSON, argv[2] = settings_registry.hpp path.
#include "nemochonk_w141_f_contract_25.hpp"
#include "settings_registry.hpp"

namespace w141f = hf::nemochonk::w141f;

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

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
    const long long _a = (long long)(a); const long long _b = (long long)(b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=%lld expected=%lld (%s:%d)\n", (msg), _a, _b, __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

#define CHECK_STR(a, b, msg) do { \
    ++g_checks; \
    const std::string _a = (a); const std::string _b = (b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=\"%s\" expected=\"%s\" (%s:%d)\n", \
                     (msg), _a.c_str(), _b.c_str(), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

static bool nearly_equal(double a, double b, double eps) {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (std::isinf(a) || std::isinf(b) || std::isnan(a) || std::isnan(b)) return a == b;
    return std::fabs(a - b) <= eps;
}

#define CHECK_NEAR(a, b, eps, msg) do { \
    ++g_checks; \
    const double _a = (double)(a); const double _b = (double)(b); \
    if (!nearly_equal(_a, _b, (eps))) { \
        std::fprintf(stderr, "FAIL: %s got=%.17g expected=%.17g (eps=%.3g) (%s:%d)\n", \
                     (msg), _a, _b, (double)(eps), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

// ---- Minimal JSON parser (objects/arrays/strings/numbers/bool/null) ------------------
struct JVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::string> obj_keys;
    std::vector<JVal> obj_vals;

    bool is_obj() const { return type == OBJ; }
    bool is_arr() const { return type == ARR; }
    bool is_str() const { return type == STR; }
    bool is_num() const { return type == NUM; }
    bool is_bool() const { return type == BOOL; }

    const JVal* get(const std::string& k) const {
        if (type != OBJ) return nullptr;
        for (std::size_t i = 0; i < obj_keys.size(); ++i) {
            if (obj_keys[i] == k) return &obj_vals[i];
        }
        return nullptr;
    }
    const JVal& at(const std::string& k) const {
        const JVal* v = get(k);
        if (!v) {
            std::fprintf(stderr, "JSON missing key: %s\n", k.c_str());
            std::abort();
        }
        return *v;
    }
    bool has(const std::string& k) const { return get(k) != nullptr; }
    std::string get_str(const std::string& k, const std::string& def = std::string()) const {
        const JVal* v = get(k);
        return (v && v->is_str()) ? v->str : def;
    }
    double get_num(const std::string& k, double def = 0.0) const {
        const JVal* v = get(k);
        return (v && v->is_num()) ? v->num : def;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        const JVal* v = get(k);
        return (v && v->is_bool()) ? v->b : def;
    }
    long long get_i64(const std::string& k, long long def = 0) const {
        const JVal* v = get(k);
        return (v && v->is_num()) ? static_cast<long long>(v->num) : def;
    }
};

struct JParser {
    const std::string& s;
    std::size_t i = 0;
    explicit JParser(const std::string& text) : s(text) {}

    void skip_ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }
    bool consume(char c) {
        skip_ws();
        if (i < s.size() && s[i] == c) {
            ++i;
            return true;
        }
        return false;
    }
    [[noreturn]] void fail(const char* msg) {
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
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 > s.size()) fail("bad unicode escape");
                    unsigned code = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = s[i++];
                        code <<= 4;
                        if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                        else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
                        else fail("bad unicode hex");
                    }
                    if (code < 0x80) {
                        out.push_back(static_cast<char>(code));
                    } else if (code < 0x800) {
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
        if (c == '"') {
            JVal v;
            v.type = JVal::STR;
            v.str = parse_string();
            return v;
        }
        if (c == '{') {
            ++i;
            JVal v;
            v.type = JVal::OBJ;
            skip_ws();
            if (consume('}')) return v;
            while (true) {
                const std::string k = parse_string();
                skip_ws();
                if (!consume(':')) fail("expected :");
                JVal val = parse_value();
                v.obj_keys.push_back(k);
                v.obj_vals.push_back(val);
                skip_ws();
                if (consume('}')) break;
                if (!consume(',')) fail("expected , or }");
            }
            return v;
        }
        if (c == '[') {
            ++i;
            JVal v;
            v.type = JVal::ARR;
            skip_ws();
            if (consume(']')) return v;
            while (true) {
                v.arr.push_back(parse_value());
                skip_ws();
                if (consume(']')) break;
                if (!consume(',')) fail("expected , or ]");
            }
            return v;
        }
        if (c == 't') {
            if (s.compare(i, 4, "true") == 0) {
                i += 4;
                JVal v;
                v.type = JVal::BOOL;
                v.b = true;
                return v;
            }
            fail("bad token");
        }
        if (c == 'f') {
            if (s.compare(i, 5, "false") == 0) {
                i += 5;
                JVal v;
                v.type = JVal::BOOL;
                v.b = false;
                return v;
            }
            fail("bad token");
        }
        if (c == 'n') {
            if (s.compare(i, 4, "null") == 0) {
                i += 4;
                return JVal();
            }
            fail("bad token");
        }
        const char* start = s.c_str() + i;
        char* endp = nullptr;
        const double num = std::strtod(start, &endp);
        if (endp == start) fail("bad number");
        i = static_cast<std::size_t>(endp - s.c_str());
        JVal v;
        v.type = JVal::NUM;
        v.num = num;
        return v;
    }
};

static JVal parse_json(const std::string& text) {
    JParser p(text);
    return p.parse_value();
}

static std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open: %s\n", path.c_str());
        std::abort();
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// ---- argument decoding ---------------------------------------------------------------

static w141f::Arg arg_from_json(const JVal& j) {
    const std::string t = j.get_str("type");
    if (t == "float") return w141f::Arg::of_float(j.get_num("v"));
    if (t == "int") return w141f::Arg::of_int(j.get_i64("v"));
    if (t == "bool") return w141f::Arg::of_bool(j.get_bool("v"));
    if (t == "nan") return w141f::Arg::nan();
    if (t == "inf") return w141f::Arg::inf();
    if (t == "huge_int") return w141f::Arg::huge_int();
    if (t == "evil_int") return w141f::Arg::foreign(j.get_str("label"));
    if (t == "str") return w141f::Arg::foreign("str");
    std::fprintf(stderr, "unknown arg type: %s\n", t.c_str());
    std::abort();
}

static std::vector<w141f::Arg> args_from_json(const JVal& row) {
    std::vector<w141f::Arg> out;
    const JVal& a = row.at("args");
    for (const auto& item : a.arr) out.push_back(arg_from_json(item));
    return out;
}

// ---- gate dispatch -------------------------------------------------------------------

static bool call_gate(const std::string& call, const std::vector<w141f::Arg>& a, w141f::GateResult* out) {
    const std::size_t n = a.size();
    if (call == "roofline_gate") {
        if (n == 2) { *out = w141f::roofline_gate(a[0], a[1]); return true; }
        if (n == 3) { *out = w141f::roofline_gate(a[0], a[1], a[2]); return true; }
    } else if (call == "launch_crossover_gate") {
        if (n == 1) { *out = w141f::launch_crossover_gate(a[0]); return true; }
    } else if (call == "l1_delta_kv_gate") {
        if (n == 1) { *out = w141f::l1_delta_kv_gate(a[0]); return true; }
        if (n == 2) { *out = w141f::l1_delta_kv_gate(a[0], a[1]); return true; }
    } else if (call == "fp8_floor_gate") {
        if (n == 2) { *out = w141f::fp8_floor_gate(a[0], a[1]); return true; }
        if (n == 3) { *out = w141f::fp8_floor_gate(a[0], a[1], a[2]); return true; }
        if (n == 4) { *out = w141f::fp8_floor_gate(a[0], a[1], a[2], a[3]); return true; }
    } else if (call == "think_bias_gate") {
        if (n == 2) { *out = w141f::think_bias_gate(a[0], a[1]); return true; }
        if (n == 3) { *out = w141f::think_bias_gate(a[0], a[1], a[2]); return true; }
    } else if (call == "top62_lock_gate") {
        if (n == 1) { *out = w141f::top62_lock_gate(a[0]); return true; }
    } else if (call == "top63_flip_gate") {
        if (n == 2) { *out = w141f::top63_flip_gate(a[0], a[1]); return true; }
        if (n == 3) { *out = w141f::top63_flip_gate(a[0], a[1], a[2]); return true; }
    } else if (call == "st06_policy_a_gate") {
        if (n == 1) { *out = w141f::st06_policy_a_gate(a[0]); return true; }
    } else if (call == "st06_policy_b_gate") {
        if (n == 3) { *out = w141f::st06_policy_b_gate(a[0], a[1], a[2]); return true; }
        if (n == 4) { *out = w141f::st06_policy_b_gate(a[0], a[1], a[2], a[3]); return true; }
    } else if (call == "st06_policy_c_gate") {
        if (n == 1) { *out = w141f::st06_policy_c_gate(a[0]); return true; }
        if (n == 2) { *out = w141f::st06_policy_c_gate(a[0], a[1]); return true; }
    } else if (call == "lean_worker_gate") {
        if (n == 1) { *out = w141f::lean_worker_gate(a[0]); return true; }
    } else if (call == "nightmix_eta_gate") {
        if (n == 1) { *out = w141f::nightmix_eta_gate(a[0]); return true; }
    } else if (call == "nightmix_gate") {
        if (n == 2) { *out = w141f::nightmix_gate(a[0], a[1]); return true; }
        if (n == 3) { *out = w141f::nightmix_gate(a[0], a[1], a[2]); return true; }
    }
    return false;
}

static bool call_number(const std::string& call, const std::vector<w141f::Arg>& a, double* out) {
    try {
        if (call == "st06_speedup") { *out = w141f::st06_speedup(a[0]); return true; }
        if (call == "st06_h_star") { *out = w141f::st06_h_star(a[0]); return true; }
        if (call == "lean_rate") { *out = w141f::lean_rate(a[0]); return true; }
        if (call == "lean_rss_mib") { *out = w141f::lean_rss_mib(a[0]); return true; }
        if (call == "fp8_free_mib") {
            *out = (a.size() == 1) ? w141f::fp8_free_mib(a[0]) : w141f::fp8_free_mib(a[0], a[1]);
            return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

// ---- sections ------------------------------------------------------------------------

static void test_constants(const JVal& root) {
    const JVal& ic = root.at("int_constants");
    auto ic_at = [&ic](const char* key) { return std::strtoll(ic.at(key).str.c_str(), nullptr, 10); };
    CHECK_EQ_I(w141f::kLaunchesPerStep, ic_at("launches_per_step"), "launches_per_step");
    CHECK_EQ_I(w141f::kMallCapB, ic_at("mall_cap_b"), "mall_cap_b");
    CHECK_EQ_I(w141f::kTop62Bytes, ic_at("top62_bytes"), "top62_bytes");
    CHECK_EQ_I(w141f::kTop63Bytes, ic_at("top63_bytes"), "top63_bytes");
    CHECK_EQ_I(w141f::kTop64Bytes, ic_at("top64_bytes"), "top64_bytes");
    CHECK_EQ_I(w141f::kTop62SlackB, ic_at("top62_slack_b"), "top62_slack_b");
    CHECK_EQ_I(w141f::kTop63SlackB, ic_at("top63_slack_b"), "top63_slack_b");
    CHECK_EQ_I(w141f::kTop64OverB, ic_at("top64_over_b"), "top64_over_b");
    CHECK_EQ_I(w141f::kSt06KMax, ic_at("st06_k_max"), "st06_k_max");
    CHECK_EQ_I(w141f::kLeanWStar, ic_at("lean_w_star"), "lean_w_star");
    CHECK_EQ_I(w141f::kLeanMaxW, ic_at("lean_max_w"), "lean_max_w");
    CHECK_EQ_I(w141f::kLeanRssCapMib, ic_at("lean_rss_cap_mib"), "lean_rss_cap_mib");
    CHECK_EQ_I(w141f::kMaxInt, ic_at("max_int"), "max_int");

    const JVal& fc = root.at("float_constants");
    auto fc_at = [&fc](const char* key) { return fc.at(key).num; };
    CHECK_NEAR(w141f::kGridMaxUs, fc_at("grid_max_us"), 0.0, "grid_max_us");
    CHECK_NEAR(w141f::kLRem8334, fc_at("l_rem_833_4"), 0.0, "l_rem_833_4");
    CHECK_NEAR(w141f::kLRem8337, fc_at("l_rem_833_7"), 0.0, "l_rem_833_7");
    CHECK_NEAR(w141f::kLRem, fc_at("l_rem"), 0.0, "l_rem");
    CHECK_NEAR(w141f::kCrossover200Us, fc_at("crossover_200_us"), 0.0, "crossover_200_us");
    CHECK_NEAR(w141f::kCrossover170Us, fc_at("crossover_170_us"), 0.0, "crossover_170_us");
    CHECK_NEAR(w141f::kCrossover220Us, fc_at("crossover_220_us"), 0.0, "crossover_220_us");
    CHECK_NEAR(w141f::kPeakAgg50K, fc_at("peak_agg_50k"), 0.0, "peak_agg_50k");
    CHECK_NEAR(w141f::kPeakAgg104K, fc_at("peak_agg_104k"), 0.0, "peak_agg_104k");
    CHECK_NEAR(w141f::kL1RequiredAgg, fc_at("l1_required_agg"), 0.0, "l1_required_agg");
    CHECK_NEAR(w141f::kFp8BaseFreeMib, fc_at("fp8_base_free_mib"), 0.0, "fp8_base_free_mib");
    CHECK_NEAR(w141f::kFp8SaveMib, fc_at("fp8_save_mib"), 0.0, "fp8_save_mib");
    CHECK_NEAR(w141f::kFp8FloorMib, fc_at("fp8_floor_mib"), 0.0, "fp8_floor_mib");
    CHECK_NEAR(w141f::kFp8RawK32Mib, fc_at("fp8_raw_k32_mib"), 0.0, "fp8_raw_k32_mib");
    CHECK_NEAR(w141f::kFp8RawK64Mib, fc_at("fp8_raw_k64_mib"), 0.0, "fp8_raw_k64_mib");
    CHECK_NEAR(w141f::kFp8RawK128Mib, fc_at("fp8_raw_k128_mib"), 0.0, "fp8_raw_k128_mib");
    CHECK_NEAR(w141f::kGraphMibPerSg, fc_at("graph_mib_per_sg"), 0.0, "graph_mib_per_sg");
    CHECK_NEAR(w141f::kFp8FreeK32Mib, fc_at("fp8_free_k32_mib"), 0.0, "fp8_free_k32_mib");
    CHECK_NEAR(w141f::kThinkBiasBeta, fc_at("think_bias_beta"), 0.0, "think_bias_beta");
    CHECK_NEAR(w141f::kThinkBiasE2ePct, fc_at("think_bias_e2e_pct"), 0.0, "think_bias_e2e_pct");
    CHECK_NEAR(w141f::kThinkBiasE2eLimitPct, fc_at("think_bias_e2e_limit_pct"), 0.0, "think_bias_e2e_limit_pct");
    CHECK_NEAR(w141f::kThinkBiasByteLiftPp, fc_at("think_bias_byte_lift_pp"), 0.0, "think_bias_byte_lift_pp");
    CHECK_NEAR(w141f::kTop63HitDeltaPp, fc_at("top63_hit_delta_pp"), 0.0, "top63_hit_delta_pp");
    CHECK_NEAR(w141f::kTop63AggTokS, fc_at("top63_agg_tok_s"), 0.0, "top63_agg_tok_s");
    CHECK_NEAR(w141f::kTop63StepPct, fc_at("top63_step_pct"), 0.0, "top63_step_pct");
    CHECK_NEAR(w141f::kTop63FlipThresholdPct, fc_at("top63_flip_threshold_pct"), 0.0, "top63_flip_threshold_pct");
    CHECK_NEAR(w141f::kSt06SpotUsd, fc_at("st06_spot_usd"), 0.0, "st06_spot_usd");
    CHECK_NEAR(w141f::kSt06MtbfCrossoverS, fc_at("st06_mtbf_crossover_s"), 0.0, "st06_mtbf_crossover_s");
    CHECK_NEAR(w141f::kSt06ATokens3hM, fc_at("st06_a_tokens_3h_m"), 0.0, "st06_a_tokens_3h_m");
    CHECK_NEAR(w141f::kSt06BComputeDStar, fc_at("st06_b_compute_d_star"), 0.0, "st06_b_compute_d_star");
    CHECK_NEAR(w141f::kSt06BCacheDStar3h, fc_at("st06_b_cache_d_star_3h"), 0.0, "st06_b_cache_d_star_3h");
    CHECK_NEAR(w141f::kSt06BCacheDStarWin, fc_at("st06_b_cache_d_star_win"), 0.0, "st06_b_cache_d_star_win");
    CHECK_NEAR(w141f::kSt06K128Gb, fc_at("st06_k128_gb"), 0.0, "st06_k128_gb");
    CHECK_NEAR(w141f::kSt06CapacityGb, fc_at("st06_capacity_gb"), 0.0, "st06_capacity_gb");
    CHECK_NEAR(w141f::kLeanTGenS, fc_at("lean_t_gen_s"), 0.0, "lean_t_gen_s");
    CHECK_NEAR(w141f::kLeanTLeanS, fc_at("lean_t_lean_s"), 0.0, "lean_t_lean_s");
    CHECK_NEAR(w141f::kLeanDenominator, fc_at("lean_denominator"), 0.0, "lean_denominator");
    CHECK_NEAR(w141f::kLeanGpuReference, fc_at("lean_gpu_reference"), 0.0, "lean_gpu_reference");
    CHECK_NEAR(w141f::kLeanRssW1Mib, fc_at("lean_rss_w1_mib"), 0.0, "lean_rss_w1_mib");
    CHECK_NEAR(w141f::kLeanRssStepMib, fc_at("lean_rss_step_mib"), 0.0, "lean_rss_step_mib");
    CHECK_NEAR(w141f::kLeanRssW16Mib, fc_at("lean_rss_w16_mib"), 0.0, "lean_rss_w16_mib");
    CHECK_NEAR(w141f::kNightmixWLeanOld, fc_at("nightmix_w_lean_old"), 0.0, "nightmix_w_lean_old");
    CHECK_NEAR(w141f::kNightmixWLeanNew, fc_at("nightmix_w_lean_new"), 0.0, "nightmix_w_lean_new");
    CHECK_NEAR(w141f::kNightmixEtaLeanToCode, fc_at("nightmix_eta_lean_to_code"), 0.0, "nightmix_eta_lean_to_code");
    CHECK_NEAR(w141f::kNightmixEtaLimit, fc_at("nightmix_eta_limit"), 0.0, "nightmix_eta_limit");

    CHECK_STR(std::string(w141f::kSecretCanary), "N83-PI129-SECRET-CANARY", "secret canary");
    CHECK_STR(std::string(w141f::kModuleVersion), "N83-PI129", "module version");

    // Contract invariants stated by CONTRACT_25.
    CHECK_EQ_I(w141f::kTop62Bytes + w141f::kTop62SlackB, w141f::kMallCapB, "Top-62 + slack == 96 MiB cap");
    CHECK_EQ_I(w141f::kTop63Bytes + w141f::kTop63SlackB, w141f::kMallCapB, "Top-63 + slack == 96 MiB cap");
    CHECK_EQ_I(w141f::kTop64Bytes - w141f::kMallCapB, w141f::kTop64OverB, "Top-64 over cap");
    CHECK(w141f::kTop63SlackB * 100 < w141f::kTop62SlackB * 19, "Top-63 slack loss is > 82 %");
    CHECK(w141f::kLRem > 0.92 && w141f::kLRem < 0.94, "L_rem per launch ~0.928");
}

static void test_gates(const JVal& root) {
    const JVal& rows = root.at("gates");
    CHECK(rows.is_arr(), "gates is an array");
    for (const auto& row : rows.arr) {
        const std::string call = row.get_str("call");
        const std::vector<w141f::Arg> args = args_from_json(row);
        w141f::GateResult got{};
        if (!call_gate(call, args, &got)) {
            std::fprintf(stderr, "FAIL: unhandled gate call %s with %zu args\n", call.c_str(), args.size());
            ++g_fail;
            ++g_checks;
            continue;
        }
        const std::string expected_decision = row.get_str("decision");
        const std::string expected_code = row.get_str("code");
        const std::string expected_detail = row.get_str("detail");
        ++g_checks;
        const bool decision_ok = std::string(got.decision_name()) == expected_decision;
        const bool code_ok = got.code == expected_code;
        const bool detail_ok = got.detail == expected_detail;
        const bool ok_ok = got.ok() == row.get_bool("ok");
        const bool allowed_ok = got.allowed() == row.get_bool("allowed");
        if (!(decision_ok && code_ok && detail_ok && ok_ok && allowed_ok)) {
            ++g_mismatch;
            ++g_fail;
            std::fprintf(stderr,
                         "FAIL: gate %s(%zu args)\n  decision got=%s expected=%s\n  code got=%s expected=%s\n"
                         "  detail got=\"%s\"\n         expected=\"%s\"\n",
                         call.c_str(), args.size(), std::string(got.decision_name()).c_str(),
                         expected_decision.c_str(), got.code.c_str(), expected_code.c_str(),
                         got.detail.c_str(), expected_detail.c_str());
        }
    }
}

static void test_numbers(const JVal& root) {
    const JVal& rows = root.at("numbers");
    CHECK(rows.is_arr(), "numbers is an array");
    for (const auto& row : rows.arr) {
        const std::string call = row.get_str("call");
        const std::vector<w141f::Arg> args = args_from_json(row);
        const double expected = row.get_num("value");
        double got = 0.0;
        ++g_checks;
        if (!call_number(call, args, &got)) {
            std::fprintf(stderr, "FAIL: unhandled number call %s\n", call.c_str());
            ++g_mismatch;
            ++g_fail;
            continue;
        }
        if (!nearly_equal(got, expected, 1e-7)) {
            ++g_mismatch;
            ++g_fail;
            std::fprintf(stderr, "FAIL: number %s got=%.17g expected=%.17g\n", call.c_str(), got, expected);
        }
    }
}

static void test_redaction(const JVal& root) {
    const JVal& rows = root.at("redaction");
    CHECK(rows.is_arr(), "redaction is an array");
    for (const auto& row : rows.arr) {
        const std::string input = row.get_str("in");
        const std::string expected = row.get_str("out");
        const std::string got = w141f::redact_secrets(input);
        ++g_checks;
        if (got != expected) {
            ++g_mismatch;
            ++g_fail;
            std::fprintf(stderr, "FAIL: redact(\"%s\")\n  got=\"%s\"\n  expected=\"%s\"\n",
                         input.c_str(), got.c_str(), expected.c_str());
        }
    }
}

static void test_self_test(const JVal& root) {
    const JVal& st = root.at("self_test");
    const std::string expected_digest = st.get_str("audit_sha256");
    CHECK_EQ_I(expected_digest.size(), std::size_t{64}, "reference digest length");
    CHECK_STR(expected_digest, "1e95a8f0743c27216220806109c39c87b5c1c09dce08b1d5ef726adbb5304020",
              "canonical reference digest");

    const w141f::SelfTestReport rep = w141f::self_test();
    CHECK(rep.passed, "C++ self_test passes");
    CHECK_EQ_I(rep.checks.size(), static_cast<long long>(st.at("count").num), "C++ self_test check count");
    CHECK_STR(rep.audit_sha256, expected_digest, "C++ self_test canonical audit_sha256");

    const JVal& checks = st.at("checks");
    CHECK(checks.is_arr(), "reference checks is an array");
    CHECK_EQ_I(rep.checks.size(), static_cast<long long>(checks.arr.size()), "check list size");
    for (std::size_t i = 0; i < checks.arr.size() && i < rep.checks.size(); ++i) {
        const JVal& item = checks.arr[i];
        CHECK(item.is_arr() && item.arr.size() == 2, "check row is [name, passed]");
        if (!item.is_arr() || item.arr.size() != 2) continue;
        ++g_checks;
        if (item.arr[0].str != rep.checks[i].name || item.arr[1].b != rep.checks[i].passed) {
            ++g_mismatch;
            ++g_fail;
            std::fprintf(stderr, "FAIL: self_test check %zu got=(%s,%d) expected=(%s,%d)\n", i,
                         rep.checks[i].name.c_str(), static_cast<int>(rep.checks[i].passed),
                         item.arr[0].str.c_str(), static_cast<int>(item.arr[1].b));
        }
    }

    // SHA-256 sanity (independent of the contract payload).
    CHECK_STR(w141f::sha256_hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
              "sha256 empty");
    CHECK_STR(w141f::sha256_hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "sha256 abc");
    CHECK_STR(w141f::sha256_hex(std::string(200, 'a')),
              "c2a908d98f5df987ade41b5fce213067efbcc21ef2240212a41e54b5e7c28ae5",
              "sha256 200 x a");
}

static void test_gate_result_contract() {
    bool threw = false;
    try {
        (void)w141f::make_gate_result(w141f::Decision::Kill, "", "empty code");
    } catch (const w141f::W141FException& e) {
        threw = true;
        CHECK_STR(e.py_type(), "ValueError", "empty code python type");
    }
    CHECK(threw, "make_gate_result rejects empty code");

    const w141f::GateResult cond = w141f::make_gate_result(w141f::Decision::CondGo, "ST06_B_COND_GO", "x");
    CHECK(!cond.ok(), "COND GO is not a hard GO");
    CHECK(cond.allowed(), "COND GO is allowed");
    CHECK_STR(std::string(cond.decision_name()), "COND GO", "COND GO name");
    CHECK_STR(std::string(w141f::decision_str(w141f::Decision::Kill)), "KILL", "KILL name");

    // Fail-closed: a throwing callable becomes KILL/INVALID_INPUT, never GO.
    const w141f::GateResult r = w141f::gate_from_call([]() -> w141f::GateResult {
        w141f::raise_recursion_error("recursive");
    });
    CHECK(r.decision == w141f::Decision::Kill, "recursion is KILL");
    CHECK_STR(r.code, "INVALID_INPUT", "recursion code");
    CHECK_STR(r.detail, "RecursionError: recursive", "recursion detail");

    // Exact-type validation mirrors Python type(value).__name__.
    CHECK_STR(w141f::Arg(true).type_name(), "bool", "Arg(bool) type name");
    CHECK_STR(w141f::Arg(62).type_name(), "int", "Arg(int) type name");
    CHECK_STR(w141f::Arg(0.5).type_name(), "float", "Arg(float) type name");
    CHECK_STR(w141f::Arg::foreign("EvilInt").type_name(), "EvilInt", "Arg(foreign) type name");

    bool type_threw = false;
    try {
        (void)w141f::validate_int(w141f::Arg(true), "pin_k");
    } catch (const w141f::W141FException& e) {
        type_threw = true;
        CHECK_STR(e.py_type(), "TypeError", "validate_int bool py type");
        CHECK_STR(e.message(), "pin_k must be exact int, got bool", "validate_int bool message");
    }
    CHECK(type_threw, "validate_int rejects bool");

    bool range_threw = false;
    try {
        (void)w141f::validate_int(w141f::Arg::huge_int(), "x");
    } catch (const w141f::W141FException& e) {
        range_threw = true;
        CHECK_STR(e.py_type(), "ValueError", "huge int py type");
        CHECK_STR(e.message(), "x outside [0, 9223372036854775807]", "huge int range message");
    }
    CHECK(range_threw, "validate_int rejects 10**400 (outside [0, MAX_INT])");

    bool overflow_threw = false;
    try {
        (void)w141f::validate_float(w141f::Arg::huge_int(), "raw_mib");
    } catch (const w141f::W141FException& e) {
        overflow_threw = true;
        CHECK_STR(e.py_type(), "ValueError", "huge float py type");
        CHECK_STR(e.message(), "raw_mib is not representable as finite float", "huge float message");
    }
    CHECK(overflow_threw, "validate_float rejects 10**400");

    // Idempotent / side-effect free: the registry flag stays default-OFF.
    const w141f::SelfTestReport a = w141f::self_test();
    const w141f::SelfTestReport b = w141f::self_test();
    CHECK_STR(a.audit_sha256, b.audit_sha256, "self_test is deterministic");
    const std::string canonical_twice = w141f::sha256_hex(a.canonical_json);
    CHECK_STR(canonical_twice, a.audit_sha256, "canonical JSON digest matches");
}

static std::string g_settings_registry_path = "nefon/include/settings_registry.hpp";

static void test_settings_registry_uniqueness() {
    const std::string src = read_file(g_settings_registry_path);
    const std::string key = "NEFON_W141_CONTRACT_25_GUARD";
    std::size_t pos = 0;
    int count = 0;
    while (true) {
        pos = src.find(key, pos);
        if (pos == std::string::npos) break;
        ++count;
        pos += key.size();
    }
    CHECK_EQ_I(count, 1, "NEFON_W141_CONTRACT_25_GUARD appears exactly once");

    const std::string needle = "mk_bool(\"" + key + "\", \"0\"";
    CHECK(src.find(needle) != std::string::npos, "settings registry default is OFF (\"0\")");

    // Fail-closed wiring: the guard must be documented as default-OFF foundation-only.
    const std::size_t entry = src.find(needle);
    CHECK(entry != std::string::npos, "guard entry present");
    if (entry != std::string::npos) {
        const std::string window = src.substr(entry, 1200);
        CHECK(window.find("CONTRACT_25") != std::string::npos, "guard documents CONTRACT_25");
        CHECK(window.find("default 0") != std::string::npos, "guard states default 0");
        CHECK(window.find("0 B VRAM") != std::string::npos, "guard states 0 B VRAM");
    }

    // Parsed-table check: exactly one Spec with this name, a Bool, default "0".
    const std::vector<hf::settings::Spec>& specs = hf::settings::registry();
    int spec_hits = 0;
    for (const auto& spec : specs) {
        const std::string name = spec.name != nullptr ? spec.name : "";
        if (name != key) continue;
        ++spec_hits;
        CHECK(spec.type == hf::settings::Type::Bool, "guard spec is Bool");
        CHECK_STR(spec.default_value != nullptr ? spec.default_value : "", "0", "guard spec default is 0");
        CHECK(!spec.reserved, "guard spec is wired, not reserved");
    }
    CHECK_EQ_I(spec_hits, 1, "guard appears exactly once in the parsed registry");

    // No duplicate names anywhere in the registry (the whole table stays injective).
    std::vector<std::string> names;
    names.reserve(specs.size());
    for (const auto& spec : specs) names.emplace_back(spec.name != nullptr ? spec.name : "");
    std::size_t dups = 0;
    for (std::size_t i = 0; i < names.size(); ++i) {
        for (std::size_t j = i + 1; j < names.size(); ++j) {
            if (names[i] == names[j]) ++dups;
        }
    }
    CHECK_EQ_I(dups, 0, "settings registry has 0 duplicate flag names");
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string json_path = (argc >= 2) ? argv[1] : "/tmp/w141f_gen/vectors.json";
        if (argc >= 3) g_settings_registry_path = argv[2];

        const std::string json = read_file(json_path);
        const JVal root = parse_json(json);

        CHECK_STR(root.get_str("contract"), "CONTRACT_25", "vector contract id");

        test_constants(root);
        test_gates(root);
        test_numbers(root);
        test_redaction(root);
        test_self_test(root);
        test_gate_result_contract();
        test_settings_registry_uniqueness();

        std::printf("W141-F CONTRACT_25 parity: %d checks, %d mismatches, %d FAIL\n",
                    g_checks, g_mismatch, g_fail);
        return (g_fail == 0) ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
}
