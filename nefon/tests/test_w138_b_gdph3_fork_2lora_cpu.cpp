// Wave-138-B / CONTRACT_14: GDP-H3 fork placement + B=4 IsoTopK guard + per-row 2-LoRA router.
// CPU-only, 0% GPU. Pure C++20. Verifies C++20 implementation parity against deterministic
// Python reference vectors (core_v8_gdph3_fork_and_perrow_2lora_router.py).
#include "nemochonk_w138_b_gdph3_fork_2lora.hpp"
#include "settings_registry.hpp"
namespace nemochonk = hf::nemochonk;

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;
int g_checks = 0;

#define CHECK(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

#define CHECK_EQ_I(a,b,msg) do { \
    ++g_checks; \
    long long _a = (long long)(a); long long _b = (long long)(b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=%lld expected=%lld (%s:%d)\n", (msg), _a, _b, __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

#define CHECK_EQ_U64(a,b,msg) do { \
    ++g_checks; \
    unsigned long long _a = (unsigned long long)(a); unsigned long long _b = (unsigned long long)(b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=%llu expected=%llu (%s:%d)\n", (msg), _a, _b, __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

static bool nearly_equal(double a, double b, double eps) {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (std::isinf(a) || std::isinf(b) || std::isnan(a) || std::isnan(b)) return a == b;
    return std::fabs(a - b) <= eps;
}

#define CHECK_NEAR(a,b,eps,msg) do { \
    ++g_checks; \
    double _a = (double)(a); double _b = (double)(b); \
    if (!nearly_equal(_a,_b,(eps))) { \
        std::fprintf(stderr, "FAIL: %s got=%.12g expected=%.12g (eps=%.3g) (%s:%d)\n", (msg), _a, _b, (double)(eps), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

// ---- Minimal JSON parser (handles objects/arrays/strings/numbers/bool/null/NaN/Infinity) ------
struct JVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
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

    const JVal* get(const std::string& k) const {
        if (type != OBJ) return nullptr;
        for (size_t i = 0; i < obj_keys.size(); ++i) if (obj_keys[i] == k) return &obj_vals[i];
        return nullptr;
    }
    const JVal& at(const std::string& k) const {
        const JVal* v = get(k);
        if (!v) { std::fprintf(stderr, "JSON missing key: %s\n", k.c_str()); std::abort(); }
        return *v;
    }
    bool has(const std::string& k) const { return get(k) != nullptr; }
    std::string get_str(const std::string& k, const std::string& def = "") const {
        const JVal* v = get(k); if (!v || !v->is_str()) return def; return v->str;
    }
    double get_num(const std::string& k, double def = 0.0) const {
        const JVal* v = get(k); if (!v || !v->is_num()) return def; return v->num;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        const JVal* v = get(k); if (!v || !v->is_bool()) return def; return v->b;
    }
    std::int64_t get_i64(const std::string& k, std::int64_t def = 0) const {
        const JVal* v = get(k); if (!v || !v->is_num()) return def; return static_cast<std::int64_t>(v->num);
    }
    std::uint64_t get_u64(const std::string& k, std::uint64_t def = 0) const {
        const JVal* v = get(k); if (!v || !v->is_num()) return def; return static_cast<std::uint64_t>(v->num);
    }
};

struct JParser {
    const std::string& s;
    std::size_t i = 0;
    explicit JParser(const std::string& s_) : s(s_) {}

    void skip_ws() { while (i < s.size() && (s[i]==' '||s[i]=='\n'||s[i]=='\r'||s[i]=='\t')) ++i; }

    bool consume(char c) { skip_ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }

    [[noreturn]] void fail(const char* msg) {
        std::fprintf(stderr, "JSON parse error at %zu: %s\n", i, msg);
        std::abort();
    }

    JVal parse() { skip_ws(); JVal v = parse_value(); skip_ws(); return v; }

    JVal parse_value() {
        skip_ws();
        if (i >= s.size()) fail("unexpected eof");
        char c = s[i];
        if (c == '{') return parse_obj();
        if (c == '[') return parse_arr();
        if (c == '"') return parse_str();
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') return parse_null();
        if (c == 'N') return parse_nan();
        if (c == 'I') return parse_inf();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_num();
        if (c == '-') {
            // maybe -Infinity
        }
        fail("unexpected char");
    }

    JVal parse_obj() {
        JVal v; v.type = JVal::OBJ;
        if (!consume('{')) fail("expected {");
        skip_ws();
        if (consume('}')) return v;
        while (true) {
            skip_ws();
            JVal k = parse_str();
            skip_ws();
            if (!consume(':')) fail("expected :");
            skip_ws();
            JVal val = parse_value();
            v.obj_keys.push_back(std::move(k.str));
            v.obj_vals.push_back(std::move(val));
            skip_ws();
            if (consume('}')) break;
            if (!consume(',')) fail("expected , or }");
        }
        return v;
    }

    JVal parse_arr() {
        JVal v; v.type = JVal::ARR;
        if (!consume('[')) fail("expected [");
        skip_ws();
        if (consume(']')) return v;
        while (true) {
            skip_ws();
            v.arr.push_back(parse_value());
            skip_ws();
            if (consume(']')) break;
            if (!consume(',')) fail("expected , or ]");
        }
        return v;
    }

    static int hexval(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + c - 'a';
        if (c >= 'A' && c <= 'F') return 10 + c - 'A';
        return -1;
    }

    JVal parse_str() {
        JVal v; v.type = JVal::STR;
        if (!consume('"')) fail("expected \"");
        std::string out;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') { v.str = out; return v; }
            if (static_cast<unsigned char>(c) < 0x20) fail("control in string");
            if (c == '\\') {
                if (i >= s.size()) fail("bad escape");
                char e = s[i++];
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
                        int cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            int h = hexval(s[i++]);
                            if (h < 0) fail("bad hex");
                            cp = (cp << 4) | h;
                        }
                        // Handle surrogate pairs minimally
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (i + 6 <= s.size() && s[i] == '\\' && s[i+1] == 'u') {
                                i += 2;
                                int cp2 = 0;
                                for (int k = 0; k < 4; ++k) {
                                    int h = hexval(s[i++]);
                                    if (h < 0) fail("bad hex");
                                    cp2 = (cp2 << 4) | h;
                                }
                                if (cp2 >= 0xDC00 && cp2 <= 0xDFFF) {
                                    cp = 0x10000 + ((cp - 0xD800) << 10) + (cp2 - 0xDC00);
                                } else {
                                    fail("bad surrogate pair");
                                }
                            } else {
                                fail("bad surrogate pair");
                            }
                        }
                        // encode cp as UTF-8
                        if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
                        else if (cp <= 0x7FF) {
                            out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else if (cp <= 0xFFFF) {
                            out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: fail("bad escape");
                }
            } else {
                out.push_back(c);
            }
        }
        fail("unterminated string");
    }

    JVal parse_bool() {
        JVal v; v.type = JVal::BOOL;
        if (s.compare(i, 4, "true") == 0) { i += 4; v.b = true; return v; }
        if (s.compare(i, 5, "false") == 0) { i += 5; v.b = false; return v; }
        fail("bad bool");
    }

    JVal parse_null() {
        JVal v; v.type = JVal::NUL;
        if (s.compare(i, 4, "null") == 0) { i += 4; return v; }
        fail("bad null");
    }

    JVal parse_nan() {
        JVal v; v.type = JVal::NUM;
        if (s.compare(i, 3, "NaN") == 0) { i += 3; v.num = std::numeric_limits<double>::quiet_NaN(); return v; }
        fail("bad NaN");
    }

    JVal parse_inf() {
        JVal v; v.type = JVal::NUM;
        if (s.compare(i, 8, "Infinity") == 0) { i += 8; v.num = std::numeric_limits<double>::infinity(); return v; }
        fail("bad Infinity");
    }

    JVal parse_num() {
        JVal v; v.type = JVal::NUM;
        std::size_t start = i;
        if (i < s.size() && s[i] == '-') {
            // -Infinity?
            if (s.compare(i, 9, "-Infinity") == 0) {
                i += 9; v.num = -std::numeric_limits<double>::infinity(); return v;
            }
            ++i;
        }
        if (i >= s.size()) fail("bad number");
        if (s[i] == '0') { ++i; }
        else if (s[i] >= '1' && s[i] <= '9') { while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i; }
        else fail("bad number");
        if (i < s.size() && s[i] == '.') {
            ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') fail("bad frac");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') fail("bad exp");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        const std::string numstr = s.substr(start, i - start);
        char* endp = nullptr;
        v.num = std::strtod(numstr.c_str(), &endp);
        if (!endp || *endp != '\0') fail("strtod failed");
        return v;
    }
};

static JVal load_json_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot open JSON: %s\n", path.c_str());
        std::abort();
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    JParser p(text);
    return p.parse();
}

static std::string json_error_name(const std::string& py_name) {
    // Map Python exception names to C++ enum names for comparison.
    if (py_name == "ok") return "ok";
    if (py_name == "IndependentKVBankForbiddenError") return "IndependentKVBankForbidden";
    if (py_name == "XTXFloorBreachedError") return "XtxFloorBreached";
    if (py_name == "InvalidInputError") return "InvalidArg";
    if (py_name == "HeterogeneousB4TopKStragglerError") return "InvalidArg"; // subclass of InvalidInputError
    if (py_name == "UnifiedLoRANegativeTransferError") return "UnifiedLoRANegativeTransferError";
    if (py_name == "TeacherDriftViolationError") return "TeacherDriftViolationError";
    if (py_name == "SecretCanaryError") return "SecretCanaryError";
    return py_name;
}

static void test_planner_parity(const JVal& root) {
    const JVal& cases = root.at("planner");
    int ok_count = 0;
    for (const auto& c : cases.arr) {
        const std::string name = c.get_str("name");
        const JVal& args = c.at("args");
        const bool expect_ok = c.get_bool("ok");
        const std::string expect_err = json_error_name(c.get_str("error"));

        const std::int64_t n_forks = args.get_i64("n_forks");
        const double xtx_free_mib = args.get_num("xtx_free_mib");
        const double pro7_free_mib = args.get_num("pro7_free_mib");
        const double xtx_floor_mib = args.get_num("xtx_floor_mib", 450.0);
        const bool allow_ddr5 = args.get_bool("allow_ddr5_staging", false);
        const std::string mode = args.get_str("mode", "cow_nope_dsa");
        const double prefill_tok_s = args.get_num("prefill_tok_s", 2683.0);

        auto r = nemochonk::w138b::plan_gdph3_fork_placement(
            n_forks, xtx_free_mib, pro7_free_mib, xtx_floor_mib, allow_ddr5, mode, prefill_tok_s);

        if (!expect_ok) {
            CHECK(!nemochonk::w138b::w138b_ok(r.error), ("planner should fail: " + name).c_str());
            CHECK(std::string(nemochonk::w138b::w138b_error_name(r.error)) == expect_err,
                  ("planner error name: " + name).c_str());
            ++ok_count;
            continue;
        }

        CHECK(nemochonk::w138b::w138b_ok(r.error), ("planner should succeed: " + name).c_str());
        if (!nemochonk::w138b::w138b_ok(r.error)) continue;
        const JVal& p = c.at("plan");
        CHECK_EQ_I(r.plan.n_forks, p.get_i64("n_forks"), ("n_forks: " + name).c_str());
        CHECK(std::string(nemochonk::w138b::fork_placement_name(r.plan.placement)) == p.get_str("placement"),
              ("placement: " + name).c_str());
        CHECK_EQ_U64(r.plan.total_fork_bytes, p.get_u64("total_fork_bytes"), ("total_fork_bytes: " + name).c_str());
        CHECK_NEAR(r.plan.total_fork_mib, p.get_num("total_fork_mib"), 1e-9, ("total_fork_mib: " + name).c_str());
        CHECK_NEAR(r.plan.xtx_free_before_mib, p.get_num("xtx_free_before_mib"), 1e-9, ("xtx_free_before_mib: " + name).c_str());
        CHECK_NEAR(r.plan.pro7_free_before_mib, p.get_num("pro7_free_before_mib"), 1e-9, ("pro7_free_before_mib: " + name).c_str());
        CHECK_NEAR(r.plan.xtx_free_after_mib, p.get_num("xtx_free_after_mib"), 1e-9, ("xtx_free_after_mib: " + name).c_str());
        CHECK_NEAR(r.plan.pro7_free_after_mib, p.get_num("pro7_free_after_mib"), 1e-9, ("pro7_free_after_mib: " + name).c_str());
        CHECK_EQ_I(r.plan.ddr5_pinned ? 1 : 0, p.get_bool("ddr5_pinned") ? 1 : 0, ("ddr5_pinned: " + name).c_str());
        CHECK_EQ_U64(r.plan.cow_nope_dsa_kv_copy_bytes, p.get_u64("cow_nope_dsa_kv_copy_bytes"), ("cow_nope_dsa_kv_copy_bytes: " + name).c_str());
        CHECK_NEAR(r.plan.fidelity_error, p.get_num("fidelity_error"), 0.0, ("fidelity_error: " + name).c_str());
        {
            // Semantic mode parity: Python preserves the alias string ("cow"), C++ canonicalizes
            // to "cow_nope_dsa". Both map to the same ForkMode.
            std::string got_mode = nemochonk::w138b::fork_mode_name(r.plan.mode);
            std::string expect_mode = p.get_str("mode");
            nemochonk::w138b::ForkMode got_fm = nemochonk::w138b::ForkMode::CowNopeDsa;
            nemochonk::w138b::ForkMode exp_fm = nemochonk::w138b::ForkMode::CowNopeDsa;
            bool got_parse = nemochonk::w138b::parse_fork_mode(got_mode, got_fm);
            bool exp_parse = nemochonk::w138b::parse_fork_mode(expect_mode, exp_fm);
            CHECK(got_parse && exp_parse && got_fm == exp_fm, ("mode: " + name).c_str());
        }
        CHECK_NEAR(r.plan.prefill_tok_s, p.get_num("prefill_tok_s"), 1e-12, ("prefill_tok_s: " + name).c_str());
        ++ok_count;
    }
    std::printf("  planner parity: %d cases\n", ok_count);
}

static void test_latency_parity(const JVal& root) {
    const JVal& cases = root.at("latency");
    int ok_count = 0;
    for (const auto& c : cases.arr) {
        const std::string name = c.get_str("name");
        const std::int64_t l_fork = c.get_i64("l_fork");
        const double prefill = c.get_num("prefill_tok_s");
        const bool expect_ok = c.get_bool("ok");
        const std::string expect_err = json_error_name(c.get_str("error"));

        auto r = nemochonk::w138b::estimate_gdph3_reprefill_latency(l_fork, prefill);
        if (!expect_ok) {
            CHECK(!nemochonk::w138b::w138b_ok(r.error), ("latency should fail: " + name).c_str());
            CHECK(std::string(nemochonk::w138b::w138b_error_name(r.error)) == expect_err,
                  ("latency error name: " + name).c_str());
            ++ok_count;
            continue;
        }
        CHECK(nemochonk::w138b::w138b_ok(r.error), ("latency should succeed: " + name).c_str());
        if (!nemochonk::w138b::w138b_ok(r.error)) continue;
        const JVal& p = c.at("latency");
        CHECK_EQ_I(r.latency.l_fork, p.get_i64("l_fork"), ("l_fork: " + name).c_str());
        CHECK_NEAR(r.latency.re_prefill_s, p.get_num("re_prefill_s"), 1e-12, ("re_prefill_s: " + name).c_str());
        CHECK_NEAR(r.latency.full_restart_s, p.get_num("full_restart_s"), 1e-12, ("full_restart_s: " + name).c_str());
        CHECK_NEAR(r.latency.saved_s, p.get_num("saved_s"), 1e-12, ("saved_s: " + name).c_str());
        CHECK_NEAR(r.latency.speedup, p.get_num("speedup"), 1e-12, ("speedup: " + name).c_str());
        CHECK_NEAR(r.latency.prefill_tok_s, p.get_num("prefill_tok_s"), 1e-12, ("prefill_tok_s: " + name).c_str());
        ++ok_count;
    }

    // Explicit named cases from prompt/contract.
    auto a = nemochonk::w138b::estimate_gdph3_reprefill_latency(16384, 2683.0);
    CHECK(nemochonk::w138b::w138b_ok(a.error), "latency 16384 ok");
    CHECK_NEAR(a.latency.re_prefill_s, 6.106597093, 1e-6, "latency 16384 re_prefill_s");
    CHECK_NEAR(a.latency.saved_s, 6.106597093, 1e-6, "latency 16384 saved_s");

    auto b = nemochonk::w138b::estimate_gdph3_reprefill_latency(262144, 2683.0);
    CHECK(nemochonk::w138b::w138b_ok(b.error), "latency 262144 ok");
    CHECK_NEAR(b.latency.re_prefill_s, 97.705553485, 1e-6, "latency 262144 re_prefill_s");
    CHECK_NEAR(b.latency.saved_s, 97.705553485, 1e-6, "latency 262144 saved_s");

    std::printf("  latency parity: %d cases (+2 named)\n", ok_count);
}

static void test_isotopk_parity(const JVal& root) {
    const JVal& cases = root.at("isotopk");
    int ok_count = 0;
    for (const auto& c : cases.arr) {
        const std::string name = c.get_str("name");
        const std::int64_t batch_size = c.get_i64("batch_size");
        const double iso = c.get_num("iso_bandwidth_k");
        std::vector<std::int64_t> kv;
        if (c.has("k_values") && c.at("k_values").is_arr()) {
            for (const auto& v : c.at("k_values").arr) kv.push_back(static_cast<std::int64_t>(v.num));
        }
        const bool expect_ok = c.get_bool("ok");
        const std::string expect_err = json_error_name(c.get_str("error"));

        auto r = nemochonk::w138b::evaluate_b4_isotopk_guard(batch_size, kv, iso);
        if (!expect_ok) {
            CHECK(r.error != nemochonk::w138b::W138BError::Ok, ("isotopk should fail: " + name).c_str());
            CHECK(std::string(nemochonk::w138b::w138b_error_name(r.error)) == expect_err,
                  ("isotopk error name: " + name).c_str());
            CHECK(r.decision.decision == nemochonk::w138b::IsoTopKDecisionKind::Kill,
                  ("isotopk kill decision: " + name).c_str());
            ++ok_count;
            continue;
        }
        CHECK(r.error == nemochonk::w138b::W138BError::Ok, ("isotopk should succeed: " + name).c_str());
        if (r.error != nemochonk::w138b::W138BError::Ok) continue;
        const JVal& d = c.at("decision");
        CHECK_EQ_I(r.decision.batch_size, d.get_i64("batch_size"), ("batch_size: " + name).c_str());
        CHECK_NEAR(r.decision.mean_k, d.get_num("mean_k"), 1e-12, ("mean_k: " + name).c_str());
        CHECK_EQ_I(r.decision.max_k, d.get_i64("max_k"), ("max_k: " + name).c_str());
        CHECK_EQ_I(r.decision.uniform ? 1 : 0, d.get_bool("uniform") ? 1 : 0, ("uniform: " + name).c_str());
        CHECK_EQ_I(r.decision.iso_bandwidth_ok ? 1 : 0, d.get_bool("iso_bandwidth_ok") ? 1 : 0, ("iso_bandwidth_ok: " + name).c_str());
        const std::string got_dec = nemochonk::w138b::isotopk_decision_name(r.decision.decision);
        CHECK(got_dec == d.get_str("decision"), ("decision: " + name).c_str());
        CHECK(r.decision.reason == d.get_str("reason"), ("reason: " + name).c_str());
        // k_values
        CHECK_EQ_I((long long)r.decision.k_values.size(), (long long)d.at("k_values").arr.size(), ("k_values size: " + name).c_str());
        ++ok_count;
    }
    std::printf("  isotopk parity: %d cases\n", ok_count);
}

static void test_router_parity(const JVal& root) {
    const JVal& cases = root.at("router");
    int ok_count = 0;
    for (const auto& c : cases.arr) {
        const std::string name = c.get_str("name");
        const JVal& reqj = c.at("request");
        const bool expect_ok = c.get_bool("ok");
        const std::string expect_err = json_error_name(c.get_str("error"));

        nemochonk::w138b::RouteRequest req;
        req.request_id = reqj.get_str("request_id", "");
        req.task_domain = reqj.get_str("task_domain", "");

        // adapter_mode
        const std::string am = reqj.get_str("adapter_mode", "disjoint");
        if (!nemochonk::w138b::parse_adapter_mode(am, req.adapter_mode)) {
            // Unknown adapter mode: mirror python's InvalidInputError by forcing a bad path.
            // We'll construct a request that will fail in our router? Our router doesn't parse adapter strings.
            // Instead handle directly.
            // Mark as invalid by using a sentinel: we'll check error below.
            // Easier: set a known mode but detect the parse failure.
            req.adapter_mode = nemochonk::w138b::AdapterMode::Disjoint; // placeholder
            // We'll special-case below.
        }

        // cos_sim
        req.has_cos_sim = reqj.has("cos_sim") && reqj.at("cos_sim").is_num();
        if (req.has_cos_sim) req.cos_sim = reqj.get_num("cos_sim");

        // de_en_drift_pp
        req.de_en_drift_pp = reqj.get_num("de_en_drift_pp", 0.0);

        // parameter_mode
        if (reqj.has("parameter_mode")) {
            const std::string pm = reqj.get_str("parameter_mode");
            if (!nemochonk::w138b::parse_lora_parameter_mode(pm, req.parameter_mode)) {
                // invalid parameter mode
                // handle below
            }
        } else {
            req.parameter_mode = nemochonk::w138b::LoraParameterMode::R8;
        }

        nemochonk::w138b::RouteResult r;
        // Handle parse-level failures that our C++ API expects to be caught by caller parsing.
        bool parse_fail = false;
        std::string parse_fail_name;
        if (!nemochonk::w138b::parse_adapter_mode(am, req.adapter_mode)) {
            parse_fail = true;
            parse_fail_name = "InvalidArg";
        } else if (reqj.has("parameter_mode") && !nemochonk::w138b::parse_lora_parameter_mode(reqj.get_str("parameter_mode"), req.parameter_mode)) {
            parse_fail = true;
            parse_fail_name = "InvalidArg";
        }

        if (parse_fail) {
            r = nemochonk::w138b::route_error(nemochonk::w138b::RouteError::InvalidArg, "parse error");
        } else {
            r = nemochonk::w138b::route_per_row_2lora(req);
        }

        if (!expect_ok) {
            CHECK(r.error != nemochonk::w138b::RouteError::Ok, ("router should fail: " + name).c_str());
            CHECK(std::string(nemochonk::w138b::route_error_name(r.error)) == expect_err,
                  ("router error name: " + name).c_str());
            ++ok_count;
            continue;
        }

        CHECK(r.error == nemochonk::w138b::RouteError::Ok, ("router should succeed: " + name).c_str());
        if (r.error != nemochonk::w138b::RouteError::Ok) {
            std::fprintf(stderr, "  router detail: %s name=%s\n", r.error_detail.c_str(), name.c_str());
            continue;
        }
        const JVal& d = c.at("decision");
        CHECK(r.decision.request_id == d.get_str("request_id"), ("request_id: " + name).c_str());
        CHECK(r.decision.task_domain == d.get_str("task_domain"), ("task_domain: " + name).c_str());
        CHECK(r.decision.slot == d.get_str("slot"), ("slot: " + name).c_str());
        CHECK(std::string(nemochonk::w138b::adapter_mode_name(r.decision.adapter_mode)) == d.get_str("adapter_mode"),
              ("adapter_mode: " + name).c_str());
        CHECK_NEAR(r.decision.cos_sim, d.get_num("cos_sim"), 1e-12, ("cos_sim: " + name).c_str());
        CHECK_NEAR(r.decision.de_en_drift_pp, d.get_num("de_en_drift_pp"), 1e-12, ("de_en_drift_pp: " + name).c_str());
        CHECK_EQ_I(r.decision.cohort_parking, d.get_i64("cohort_parking"), ("cohort_parking: " + name).c_str());
        CHECK_EQ_I(r.decision.runtime_adapter_delta_bytes, d.get_i64("runtime_adapter_delta_bytes"), ("runtime_adapter_delta_bytes: " + name).c_str());
        CHECK(std::string(nemochonk::w138b::lora_parameter_mode_name(r.decision.parameter_mode)) == d.get_str("parameter_mode"),
              ("parameter_mode: " + name).c_str());
        ++ok_count;
    }
    std::printf("  router parity: %d cases\n", ok_count);
}

static void test_canary_parity(const JVal& root) {
    const JVal& cases = root.at("canary");
    int ok_count = 0;
    for (const auto& c : cases.arr) {
        const std::string name = c.get_str("name");
        const std::string text = c.get_str("text");
        const bool expect_ok = c.get_bool("ok");
        const std::string expect_err = json_error_name(c.get_str("error"));

        auto r = nemochonk::w138b::scan_secret_canary(text);
        if (expect_ok) {
            CHECK(r.error == nemochonk::w138b::SecretScanError::Ok, ("canary should be clean: " + name).c_str());
        } else {
            CHECK(r.error == nemochonk::w138b::SecretScanError::SecretCanaryDetected,
                  ("canary should be detected: " + name).c_str());
            // NEVER echo matched material
            CHECK(r.message == "secret canary detected; matched material redacted",
                  ("canary message fixed: " + name).c_str());
            CHECK(r.message.find("ABCDEFGHIJKLMNOPQRSTUVWXYZ") == std::string::npos,
                  ("canary message must not echo secret: " + name).c_str());
        }
        (void)expect_err;
        ++ok_count;
    }

    // Extra C++-only fail-closed cases (invalid UTF-8).
    {
        const char bad[] = {'s', 'k', '-', (char)0x80, (char)0x00};
        auto r = nemochonk::w138b::scan_secret_canary(std::string_view(bad, 4));
        CHECK(r.error == nemochonk::w138b::SecretScanError::InvalidArg, "invalid utf8 rejected");
        ++ok_count;
    }
    {
        // overlong encoding
        const char bad[] = {(char)0xC0, (char)0xAF, 0};
        auto r = nemochonk::w138b::scan_secret_canary(std::string_view(bad, 2));
        CHECK(r.error == nemochonk::w138b::SecretScanError::InvalidArg, "overlong utf8 rejected");
        ++ok_count;
    }
    {
        // secret split by C0 control should be caught after control strip? "sk-ABCDEF\x01..." was tested.
        // Also null byte in middle: C++ string_view can contain it; scanner should strip Cc and detect.
        std::string s = "sk-ABCDEFGHIJ";
        s.push_back('\x00');
        s += "KLMNOPQRSTUVWXYZ";
        auto r = nemochonk::w138b::scan_secret_canary(s);
        // After Cc strip, becomes sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ... which matches.
        CHECK(r.error == nemochonk::w138b::SecretScanError::SecretCanaryDetected, "null-stripped canary detected");
        ++ok_count;
    }

    std::printf("  canary parity: %d cases (+3 C++ fail-closed)\n", ok_count);
}

static void test_settings_registry() {
    // Uniqueness check
    const auto& reg = hf::settings::registry();
    std::vector<std::string> names;
    names.reserve(reg.size());
    for (const auto& s : reg) names.push_back(s.name);
    std::sort(names.begin(), names.end());
    for (std::size_t i = 1; i < names.size(); ++i) {
        CHECK(names[i] != names[i - 1], "settings registry names must be unique");
        if (names[i] == names[i - 1]) {
            std::fprintf(stderr, "  duplicate: %s\n", names[i].c_str());
        }
    }

    // W138-B flags present, Bool, default "0"
    const auto* p = hf::settings::find_spec("NEFON_GDPH3_FORK_PLANNER");
    CHECK(p != nullptr, "NEFON_GDPH3_FORK_PLANNER registered");
    if (p) {
        CHECK(p->type == hf::settings::Type::Bool, "GDPH3_FORK_PLANNER is Bool");
        CHECK(std::string(p->default_value) == "0", "GDPH3_FORK_PLANNER default 0");
        CHECK(p->reserved == false, "GDPH3_FORK_PLANNER not reserved");
    }
    const auto* q = hf::settings::find_spec("NEFON_B4_PER_ROW_2LORA_DOMAIN_ROUTE");
    CHECK(q != nullptr, "NEFON_B4_PER_ROW_2LORA_DOMAIN_ROUTE registered");
    if (q) {
        CHECK(q->type == hf::settings::Type::Bool, "B4_PER_ROW_2LORA_DOMAIN_ROUTE is Bool");
        CHECK(std::string(q->default_value) == "0", "B4_PER_ROW_2LORA_DOMAIN_ROUTE default 0");
        CHECK(q->reserved == false, "B4_PER_ROW_2LORA_DOMAIN_ROUTE not reserved");
    }

    std::printf("  settings registry: %zu entries, unique, W138-B flags present\n", reg.size());
}

static void test_constants() {
    using namespace nemochonk::w138b;
    CHECK_EQ_U64(kGdpH3SnapshotBytes, 31653888ULL, "snapshot bytes");
    CHECK_EQ_U64(kGdpH3FourForkBytes, 126615552ULL, "four fork bytes");
    CHECK_EQ_U64(kCowNopeDsaKvCopyBytes, 0ULL, "cow nope dsa kv copy bytes");
    CHECK_NEAR(kDefaultPrefillTokPerSec, 2683.0, 0.0, "prefill tok/s");
    CHECK_EQ_U64(kXtxMinFreeFloorBytes, 450ULL * 1024ULL * 1024ULL, "xtx floor bytes");
    CHECK_EQ_U64(kPro7ReserveBytes, 128ULL * 1024ULL * 1024ULL, "pro7 reserve bytes");
    CHECK_NEAR(kGdpH3SnapshotMib, 30.1875, 1e-12, "snapshot MiB");
    CHECK_NEAR(kGdpH3FourForkMib, 120.75, 1e-12, "four fork MiB");
    CHECK_NEAR(kCosCritR8, 0.944186047, 1e-12, "cos crit r8");
    CHECK_NEAR(kCosCritEqualParamR16, 0.20, 1e-12, "cos crit r16");
    CHECK_NEAR(kMaxDeEnDriftPp, 1.0, 0.0, "max de/en drift pp");
    std::printf("  constants: OK\n");
}

static void test_telemetry_smoke() {
    using namespace nemochonk::w138b;
    auto& t = w138b_telemetry();
    // Smoke: note functions should not crash and should increment.
    const auto before = t.fork_plan_calls.load(std::memory_order_relaxed);
    auto plan = plan_gdph3_fork_placement(4, 600.0, 600.0);
    t.note_fork_plan(plan);
    CHECK(t.fork_plan_calls.load(std::memory_order_relaxed) == before + 1, "telemetry fork plan calls");

    auto bad = plan_gdph3_fork_placement(1, 0.0, 0.0, 450.0, false, ForkMode::IndependentKvBank);
    t.note_fork_plan(bad);
    CHECK(t.fork_plan_rejected.load(std::memory_order_relaxed) >= 1, "telemetry fork plan rejected");

    B4IsoTopKResult iso = evaluate_b4_isotopk_guard(4, {8,8,8,8});
    t.note_isotopk(iso);
    CHECK(t.isotopk_go.load(std::memory_order_relaxed) >= 1, "telemetry isotopk go");

    RouteRequest req;
    req.request_id = "t"; req.task_domain = "cpp20"; req.adapter_mode = AdapterMode::Disjoint;
    req.has_cos_sim = true; req.cos_sim = 0.1;
    auto rr = route_per_row_2lora(req);
    t.note_route(rr);
    CHECK(t.route_ok.load(std::memory_order_relaxed) >= 1, "telemetry route ok");

    auto sr = scan_secret_canary("hello");
    t.note_secret_scan(sr);
    CHECK(t.secret_scan_calls.load(std::memory_order_relaxed) >= 1, "telemetry secret scan");

    std::printf("  telemetry smoke: OK\n");
}

} // namespace

int main(int argc, char** argv) {
    std::string json_path;
    if (argc > 1) {
        json_path = argv[1];
    } else {
        // Fallbacks for local runs
        const char* env = std::getenv("W138B_PARITY_JSON");
        if (env && *env) json_path = env;
        else json_path = "nefon/tests/w138_b_parity_vectors.json";
    }

    std::printf("W138-B parity test\n");
    std::printf("  json: %s\n", json_path.c_str());

    const JVal root = load_json_file(json_path);

    test_constants();
    test_settings_registry();
    test_planner_parity(root);
    test_latency_parity(root);
    test_isotopk_parity(root);
    test_router_parity(root);
    test_canary_parity(root);
    test_telemetry_smoke();

    if (g_fail == 0) {
        std::printf("PASS: %d checks, 0 failures\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL: %d checks, %d failures\n", g_checks, g_fail);
    return 1;
}
