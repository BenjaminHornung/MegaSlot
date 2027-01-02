// Wave-140-E / CONTRACT_21 + CONTRACT_23: C++20 foundation parity test.
//   (A) CONTRACT_21 — N76-Pi119/N79-Pi123: draft surprise alarm state machine, downward-only
//       zero-straggler top-k drop SSOT, 4x256K Pro-VII elastic KV slab ledger.
//   (B) CONTRACT_23 — N81-B73: 3,442,861,919 7-wave ledger, K*_strict = 63 MALL 96 MiB byte gate,
//       ST06 4E/(1+3E) two-pass gate, entropy-indexed K*(H) + mandatory tail-bucket, W138 parity /
//       LOO / map stability, Wave-140 B=4 spilled-step decomposition + 5-lever ranking.
// CPU-only, 0% GPU. Pure C++20, header-only contract. Verifies 1:1 parity against the
// deterministic Python reference vectors (nefon/tests/w140_e_parity_vectors.json, generated via
// importlib from BOTH contract modules; self_test digests pinned in meta.sources).
//
// Float tolerance: |a-b| <= 1e-7 * max(1, |a|, |b|) (FMA-safe under -O1 and -O3).
// Error parity is class-level (InvalidInputError / *KillError) plus kill-reason spelling.
#include "nemochonk_w140_e_contracts_21_23.hpp"
#include "settings_registry.hpp"
namespace w = hf::nemochonk::w140e;
namespace c21 = hf::nemochonk::w140e::c21;
namespace c23 = hf::nemochonk::w140e::c23;

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

int g_fail = 0;
int g_checks = 0;
int g_mismatch = 0;
int g_rows = 0;
int g_typed_only = 0;

#define CHECK(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        ++g_fail; ++g_mismatch; \
    } \
} while (0)

#define CHECK_EQ_I(a,b,msg) do { \
    ++g_checks; \
    long long _a = (long long)(a); long long _b = (long long)(b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=%lld expected=%lld (%s:%d)\n", (msg), _a, _b, __FILE__, __LINE__); \
        ++g_fail; ++g_mismatch; \
    } \
} while (0)

#define CHECK_EQ_U64(a,b,msg) do { \
    ++g_checks; \
    unsigned long long _a = (unsigned long long)(a); unsigned long long _b = (unsigned long long)(b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=%llu expected=%llu (%s:%d)\n", (msg), _a, _b, __FILE__, __LINE__); \
        ++g_fail; ++g_mismatch; \
    } \
} while (0)

constexpr double kTol = 1e-7;

inline bool nearly_equal(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (std::isinf(a) || std::isinf(b) || std::isnan(a) || std::isnan(b)) return a == b;
    const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return std::fabs(a - b) <= kTol * scale;
}

#define CHECK_NEAR(a,b,msg) do { \
    ++g_checks; \
    double _a = (double)(a); double _b = (double)(b); \
    if (!nearly_equal(_a,_b)) { \
        std::fprintf(stderr, "FAIL: %s got=%.17g expected=%.17g (%s:%d)\n", (msg), _a, _b, __FILE__, __LINE__); \
        ++g_fail; ++g_mismatch; \
    } \
} while (0)

#define CHECK_STR(a,b,msg) do { \
    ++g_checks; \
    std::string _a = (a); std::string _b = (b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=\"%s\" expected=\"%s\" (%s:%d)\n", (msg), _a.c_str(), _b.c_str(), __FILE__, __LINE__); \
        ++g_fail; ++g_mismatch; \
    } \
} while (0)

// ---- Minimal JSON parser (objects/arrays/strings/numbers/bool/null) --------------------------
// Clang-strict: parallel key/value vectors (no std::vector<std::pair<std::string, Self>> with an
// incomplete Self).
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
    // Non-finite inputs are encoded as the strings "NaN"/"Infinity"/"-Infinity".
    double get_num_special(const std::string& k, double def = 0.0) const {
        const JVal* v = get(k);
        if (!v) return def;
        if (v->is_str()) {
            if (v->str == "NaN") return std::nan("");
            if (v->str == "Infinity") return HUGE_VAL;
            if (v->str == "-Infinity") return -HUGE_VAL;
        }
        return v->num;
    }
};

struct JParser {
    const std::string& s;
    std::size_t i = 0;
    explicit JParser(const std::string& s_) : s(s_) {}
    void skip_ws() { while (i < s.size() && (s[i]==' '||s[i]=='\n'||s[i]=='\r'||s[i]=='\t')) ++i; }
    bool consume(char c) { skip_ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    char peek() { skip_ws(); return i < s.size() ? s[i] : '\0'; }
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
            char c = s[i++];
            if (c == '"') return out;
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
                        unsigned code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[i++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= (unsigned)(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= (unsigned)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= (unsigned)(h - 'A' + 10);
                            else fail("bad unicode hex");
                        }
                        if (code < 0x80) out.push_back((char)code);
                        else if (code < 0x800) {
                            out.push_back((char)(0xC0 | (code >> 6)));
                            out.push_back((char)(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back((char)(0xE0 | (code >> 12)));
                            out.push_back((char)(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default: fail("unknown escape");
                }
            } else {
                out.push_back(c);
            }
        }
        fail("unterminated string");
        return out;
    }
    JVal parse_value() {
        skip_ws();
        if (i >= s.size()) fail("unexpected eof");
        char c = s[i];
        if (c == '"') { JVal v; v.type = JVal::STR; v.str = parse_string(); return v; }
        if (c == '{') {
            ++i; JVal v; v.type = JVal::OBJ;
            skip_ws();
            if (consume('}')) return v;
            while (true) {
                skip_ws();
                std::string k = parse_string();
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
            ++i; JVal v; v.type = JVal::ARR;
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
        if (c == 't') { if (s.substr(i,4)=="true") { i+=4; JVal v; v.type=JVal::BOOL; v.b=true; return v; } fail("bad token"); }
        if (c == 'f') { if (s.substr(i,5)=="false") { i+=5; JVal v; v.type=JVal::BOOL; v.b=false; return v; } fail("bad token"); }
        if (c == 'n') { if (s.substr(i,4)=="null") { i+=4; JVal v; v.type=JVal::NUL; return v; } fail("bad token"); }
        // number (strtod keeps the exact round-trip repr of the Python json emitter)
        const char* start = s.c_str() + i;
        char* endp = nullptr;
        double num = std::strtod(start, &endp);
        if (endp == start) fail("bad number");
        i = (std::size_t)(endp - s.c_str());
        JVal v; v.type = JVal::NUM; v.num = num; return v;
    }
};

static JVal parse_json(const std::string& s) {
    JParser p(s);
    JVal v = p.parse_value();
    return v;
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

// ---- error-capture helpers -----------------------------------------------------------------
// Runs fn(); returns true if it threw W140EException with the expected class. On a kill error the
// Python reference stores str(exc) == kill reason; C++ reason() must match it.
template <typename F>
static bool expect_error(F&& fn, const std::string& expected_type, const std::string& expected_reason,
                         const char* tag, int idx) {
    try {
        fn();
    } catch (const w::W140EException& e) {
        const std::string got = w::w140e_error_name(e.code());
        if (got != expected_type) {
            std::fprintf(stderr, "FAIL: %s[%d] error class got=%s expected=%s (%s:%d)\n", tag, idx, got.c_str(),
                         expected_type.c_str(), __FILE__, __LINE__);
            ++g_checks; ++g_fail; ++g_mismatch;
            return true;
        }
        if (!expected_reason.empty() && e.reason() != expected_reason) {
            std::fprintf(stderr, "FAIL: %s[%d] kill reason got=%s expected=%s (%s:%d)\n", tag, idx, e.reason().c_str(),
                         expected_reason.c_str(), __FILE__, __LINE__);
            ++g_checks; ++g_fail; ++g_mismatch;
            return true;
        }
        ++g_checks;
        return true;
    }
    std::fprintf(stderr, "FAIL: %s[%d] expected %s but no exception was thrown (%s:%d)\n", tag, idx,
                 expected_type.c_str(), __FILE__, __LINE__);
    ++g_checks; ++g_fail; ++g_mismatch;
    return false;
}

// Python kill errors carry str(exc) == reason for TopK/KV; for draft the message is fixed text.
static bool is_kill_type(const std::string& t) {
    return t == "DraftSurpriseKillError" || t == "TopKDropKillError" || t == "KVBudgetKillError";
}

static std::vector<std::int64_t> slots_of(const JVal& v) {
    std::vector<std::int64_t> out;
    if (v.is_arr()) {
        for (const JVal& x : v.arr) out.push_back(static_cast<std::int64_t>(x.num));
    } else {
        out.push_back(static_cast<std::int64_t>(v.num));
    }
    return out;
}

// =============================================================================================
// C21
// =============================================================================================
static void test_c21_constants(const JVal& root) {
    const JVal& c = root.at("c21_constants");
    CHECK_STR(std::string(w::kModuleVersionC21), c.get_str("module_version"), "c21 module_version");
    CHECK_EQ_U64(w::kMib, c.get_u64("mib"), "c21 mib");
    CHECK_NEAR(c21::kDeltaThresholdOp, c.get_num("delta_threshold_op"), "c21 delta_threshold_op");
    CHECK_NEAR(c21::kAuditRocAuc, c.get_num("audit_roc_auc"), "c21 audit_roc_auc");
    CHECK_NEAR(c21::kAuditPrecisionAtR90, c.get_num("audit_precision_at_r90"), "c21 precision@R90");
    CHECK_NEAR(c21::kAuditRecallOp, c.get_num("audit_recall_op"), "c21 recall_op");
    CHECK_NEAR(c21::kBareZeroCodeFpr, c.get_num("bare_zero_code_fpr"), "c21 bare_zero_code_fpr");
    CHECK_NEAR(c21::kBareZeroMathFpr, c.get_num("bare_zero_math_fpr"), "c21 bare_zero_math_fpr");
    CHECK_EQ_I(c21::kTopKReal, c.get_i64("top_k_real"), "c21 top_k_real");
    CHECK_EQ_I(c21::kBaseAudit, c.get_i64("k_base_audit"), "c21 k_base_audit");
    CHECK_EQ_I(c21::kDropAudit, c.get_i64("k_drop_audit"), "c21 k_drop_audit");
    CHECK_EQ_I(c21::kBaseSupported.size(), c.at("k_base_supported").arr.size(), "c21 k_base_supported size");
    for (size_t i = 0; i < c21::kBaseSupported.size(); ++i) {
        CHECK_EQ_I(c21::kBaseSupported[i], (std::int64_t)c.at("k_base_supported").arr[i].num, "c21 k_base_supported entry");
    }
    CHECK_NEAR(c21::kQCrossover, c.get_num("q_crossover"), "c21 q_crossover");
    CHECK_NEAR(c21::kQBoilerplateMin, c.get_num("q_boilerplate_min"), "c21 q_boilerplate_min");
    CHECK_NEAR(c21::kQBoilerplateMax, c.get_num("q_boilerplate_max"), "c21 q_boilerplate_max");
    CHECK_NEAR(c21::kQBoilerplate, c.get_num("q_boilerplate"), "c21 q_boilerplate");
    CHECK_NEAR(c21::kPro7ElasticSlabMib, c.get_num("pro7_elastic_slab_mib"), "c21 slab mib");
    CHECK_EQ_U64(c21::kPro7ElasticSlabBytes, c.get_u64("pro7_elastic_slab_bytes"), "c21 slab bytes");
    CHECK_EQ_I(c21::kKvBytesLastkv2l, c.get_i64("kv_bytes_lastkv2l"), "c21 kv bytes lastkv2l");
    CHECK_EQ_I(c21::kKvBytes8lNopedsa, c.get_i64("kv_bytes_8l_nopedsa"), "c21 kv bytes 8l");
    CHECK_EQ_I(c21::kKvBudgetBSlots, c.get_i64("kv_budget_b_slots"), "c21 kv budget slots");
    CHECK_EQ_I(c21::kKvBudgetTokensPerSlot, c.get_i64("kv_budget_tokens_per_slot"), "c21 tokens per slot");
    CHECK_EQ_I(c21::kKvBudgetTokens, c.get_i64("kv_budget_tokens"), "c21 kv budget tokens");
    CHECK_NEAR(c21::kAuditHeadroomLastkv2lMib, c.get_num("audit_headroom_lastkv2l_mib"), "c21 headroom lastkv2l");
    CHECK_NEAR(c21::kAuditHeadroom8lNopedsaMib, c.get_num("audit_headroom_8l_nopedsa_mib"), "c21 headroom 8l");
    // [C] contract pins
    CHECK(c21::kAuditHeadroomLastkv2lMib == 7791.0, "c21 headroom lastkv2l == 7791 (contract)");
    CHECK(c21::kAuditHeadroom8lNopedsaMib == 5823.0, "c21 headroom 8l == 5823 (contract)");
    CHECK(c21::kDeltaThresholdOp == 0.063241159, "c21 DELTA_THRESHOLD_OP pin");
    CHECK(c21::kQCrossover == 0.171840350, "c21 Q_CROSSOVER pin");
    CHECK(c21::kTopKReal == 10 && c21::kBaseSupported[0] == 8 && c21::kBaseSupported[1] == 10, "c21 top-k SSOT pins");
    CHECK(c21::kPro7ElasticSlabMib == 8447.0, "c21 slab 8447 MiB pin");
    CHECK(c21::kKvBytesLastkv2l == 656 && c21::kKvBytes8lNopedsa == 2624, "c21 656/2624 B/tok pins");
    const JVal& st = c.at("states");
    struct S { const char* k; const char* v; };
    const S rows[] = {
        {"NORMAL", c21::kNormal}, {"MATH_HIGH_ENTROPY_SAFE", c21::kMathHighEntropySafe},
        {"LOOP_COLLAPSE_ALERT", c21::kLoopCollapseAlert}, {"DRIFT_HALLUCINATION_ALERT", c21::kDriftHallucinationAlert},
        {"COND_GO", c21::kCondGo}, {"KILL", c21::kKill}, {"TTM_CLIFF_KILL", c21::kTtmCliffKill},
        {"BELOW_CROSSOVER_KILL", c21::kBelowCrossoverKill}, {"ISOTOPK_STRAGGLER_TAX_KILL", c21::kIsotopkStragglerTaxKill},
        {"SLAB_LOOSENED_KILL", c21::kSlabLoosenedKill}, {"NOT_DOWNWARD_ONLY_KILL", c21::kNotDownwardOnlyKill},
        {"UNSUPPORTED_K_BASE_KILL", c21::kUnsupportedKBaseKill}, {"KV_USED_ABOVE_SLAB_KILL", c21::kKvUsedAboveSlabKill},
        {"KV_RAW_ABOVE_SLAB_KILL", c21::kKvRawAboveSlabKill}, {"WINDOW_NOT_MET", c21::kWindowNotMet},
    };
    for (const auto& r : rows) CHECK_STR(std::string(r.v), st.get_str(r.k), r.k);
}

static void test_c21_delta_cases(const JVal& root) {
    const JVal& rows = root.at("c21_delta_cases");
    int idx = -1;
    for (const JVal& row : rows.arr) {
        ++idx; ++g_rows;
        const double a = row.get_num_special("a");
        const double h = row.get_num_special("h");
        if (row.get_str("outcome") == "ok") {
            double got = 0.0;
            bool threw = false;
            try { got = c21::draft_surprise_delta(a, h); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c21 delta case should not throw");
            if (!threw) CHECK_NEAR(got, row.get_num("delta"), "c21 delta");
        } else {
            expect_error([&] { (void)c21::draft_surprise_delta(a, h); }, row.get_str("error_type"), "", "c21_delta", idx);
        }
    }
    // exact pins
    CHECK(c21::draft_surprise_delta(0.97, 0.15) == std::max(std::min(0.97 - 0.9, 0.5 - 0.15), std::min(0.2 - 0.97, 0.15 - 2.0)),
          "c21 delta formula 0.97/0.15");
}

static void compare_step_report(const c21::DraftSurpriseStep& s, const JVal& r) {
    CHECK_STR(s.state, r.get_str("state"), "c21 step state");
    CHECK_NEAR(s.delta, r.get_num("delta"), "c21 step delta");
    CHECK_NEAR(s.accept_ema, r.get_num("accept_ema"), "c21 step accept_ema");
    CHECK_NEAR(s.h_verify, r.get_num("h_verify"), "c21 step h_verify");
    CHECK_STR(s.h_draft_regime, r.get_str("h_draft_regime"), "c21 step h_draft_regime");
    const JVal& hd = r.at("h_draft");
    if (hd.is_str()) {
        CHECK_NEAR(s.h_draft, r.get_num("h_verify"), "c21 step h_draft (regime -> h_verify)");
    } else {
        CHECK_NEAR(s.h_draft, hd.num, "c21 step h_draft");
    }
    CHECK_NEAR(s.threshold, r.get_num("threshold"), "c21 step threshold");
    CHECK_EQ_I(s.window_hits, r.get_i64("window_hits"), "c21 step window_hits");
    CHECK_EQ_I(s.min_window_hits, r.get_i64("min_window_hits"), "c21 step min_window_hits");
    CHECK_STR(s.decision, r.get_str("decision"), "c21 step decision");
    CHECK_STR(s.reason, r.get_str("reason"), "c21 step reason");
    CHECK(s.ok == r.get_bool("ok"), "c21 step ok");
    CHECK(s.pending == r.get_bool("pending"), "c21 step pending");
    CHECK(s.window_hit == r.get_bool("window_hit"), "c21 step window_hit");
}

static void test_c21_step_cases(const JVal& root) {
    const JVal& rows = root.at("c21_step_cases");
    int idx = -1;
    for (const JVal& row : rows.arr) {
        ++idx; ++g_rows;
        c21::DraftSurpriseParams p;
        if (row.has("threshold")) p.threshold = row.get_num_special("threshold");
        if (row.has("window_hits")) p.window_hits = row.get_i64("window_hits");
        if (row.has("min_window_hits")) p.min_window_hits = row.get_i64("min_window_hits");
        p.raise_on_kill = row.get_bool("raise_on_kill", false);
        const double a = row.get_num_special("a");
        const double h = row.get_num_special("h");
        const JVal& hd = row.at("h_draft");
        auto run = [&]() -> c21::DraftSurpriseStep {
            if (hd.is_str()) return c21::evaluate_draft_surprise_step_regime(a, h, hd.str, p);
            return c21::evaluate_draft_surprise_step(a, h, hd.num, p);
        };
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c21::DraftSurpriseStep s{};
            try { s = run(); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c21 step case should not throw");
            if (!threw) compare_step_report(s, row.at("report"));
        } else {
            expect_error([&] { (void)run(); }, row.get_str("error_type"), "", "c21_step", idx);
        }
    }
    // Contract pins: loop collapse immediate, drift needs window, threshold <= op is KILL.
    CHECK(std::string(c21::evaluate_draft_surprise_step(0.97, 0.15, 0.15).state) == c21::kLoopCollapseAlert, "c21 pin loop alert");
    CHECK(std::string(c21::evaluate_draft_surprise_step(0.08, 3.2, 3.2, c21::DraftSurpriseParams{c21::kDeltaThresholdOp, 3, 3, false}).state)
          == c21::kDriftHallucinationAlert, "c21 pin drift alert @3 hits");
    const c21::DraftSurpriseStep pend = c21::evaluate_draft_surprise_step(0.08, 3.2, 3.2, c21::DraftSurpriseParams{c21::kDeltaThresholdOp, 2, 3, false});
    CHECK(std::string(pend.state) == c21::kNormal && pend.pending && std::string(pend.reason) == c21::kWindowNotMet, "c21 pin window not met");
    for (double bad : {0.0, -1.0, 0.063241158}) {
        expect_error([&] { (void)c21::evaluate_draft_surprise_step(0.90, 0.45, 0.45, c21::DraftSurpriseParams{bad, 0, 3, false}); },
                     "DraftSurpriseKillError", "", "c21_pin_threshold", 0);
    }
    CHECK(std::string(c21::evaluate_draft_surprise_step(0.35, 2.8, 2.8).state) == c21::kMathHighEntropySafe, "c21 pin math safe");
    CHECK(std::string(c21::evaluate_draft_surprise_step(0.90, 0.45, 0.45).state) == c21::kNormal, "c21 pin normal");
}

static void test_c21_sequence_cases(const JVal& root) {
    const JVal& rows = root.at("c21_sequence_cases");
    int idx = -1;
    for (const JVal& row : rows.arr) {
        ++idx; ++g_rows;
        std::vector<c21::DraftStepInput> steps;
        for (const JVal& st : row.at("steps").arr) {
            c21::DraftStepInput in;
            in.accept_ema = st.arr[0].num;
            in.h_verify = st.arr[1].num;
            if (st.arr[2].is_str()) in.h_draft_regime = st.arr[2].str;
            else in.h_draft = st.arr[2].num;
            steps.push_back(in);
        }
        const double thr = row.get_num_special("threshold", c21::kDeltaThresholdOp);
        const std::int64_t min_hits = row.has("min_window_hits") ? row.get_i64("min_window_hits") : 3;
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            std::vector<c21::DraftSurpriseStep> reps;
            try { reps = c21::evaluate_draft_surprise_sequence(steps, thr, min_hits, false); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c21 sequence should not throw");
            if (threw) continue;
            CHECK_EQ_I(reps.size(), row.at("states").arr.size(), "c21 sequence length");
            for (size_t i = 0; i < reps.size() && i < row.at("states").arr.size(); ++i) {
                CHECK_STR(reps[i].state, row.at("states").arr[i].str, "c21 seq state");
                CHECK_EQ_I(reps[i].window_hits, (std::int64_t)row.at("window_hits").arr[i].num, "c21 seq window_hits");
                CHECK(reps[i].window_hit == row.at("window_hit").arr[i].b, "c21 seq window_hit");
                CHECK(reps[i].pending == row.at("pending").arr[i].b, "c21 seq pending");
                CHECK_NEAR(reps[i].delta, row.at("delta").arr[i].num, "c21 seq delta");
            }
        } else {
            expect_error([&] { (void)c21::evaluate_draft_surprise_sequence(steps, thr, min_hits, false); }, row.get_str("error_type"), "",
                         "c21_seq", idx);
        }
    }
}

static void compare_topk_report(const c21::TopKDropReport& r, const JVal& j) {
    CHECK_STR(r.decision, j.get_str("decision"), "c21 topk decision");
    CHECK_EQ_I(r.k_base, j.get_i64("k_base"), "c21 topk k_base");
    CHECK_EQ_I(r.k_drop, j.get_i64("k_drop"), "c21 topk k_drop");
    const std::vector<std::int64_t> js = slots_of(j.at("k_slot"));
    CHECK(r.k_slot == js, "c21 topk k_slot");
    CHECK_NEAR(r.q_boilerplate, j.get_num("q_boilerplate"), "c21 topk q");
    CHECK_NEAR(r.q_crossover, j.get_num("q_crossover"), "c21 topk q_crossover");
    CHECK_NEAR(r.union_byte_saving_pct, j.get_num("union_byte_saving_pct"), "c21 topk union saving");
    CHECK_NEAR(r.selection_byte_saving_pct, j.get_num("selection_byte_saving_pct"), "c21 topk selection saving");
    CHECK_STR(r.reason, j.get_str("reason"), "c21 topk reason");
    CHECK(r.ok == j.get_bool("ok"), "c21 topk ok");
}

static void test_c21_topk_cases(const JVal& root) {
    const JVal& rows = root.at("c21_topk_cases");
    int idx = -1;
    for (const JVal& row : rows.arr) {
        ++idx; ++g_rows;
        const std::int64_t kb = row.get_i64("k_base");
        const std::int64_t kd = row.get_i64("k_drop");
        const JVal& ks = row.at("k_slot");
        const double q = row.get_num_special("q");
        const bool strict = row.get_bool("strict", false);
        auto run = [&]() -> c21::TopKDropReport {
            if (ks.is_arr()) return c21::evaluate_cap_topk_vector(kb, kd, slots_of(ks), q, strict);
            return c21::evaluate_cap_topk(kb, kd, static_cast<std::int64_t>(ks.num), q, strict);
        };
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c21::TopKDropReport r{};
            try { r = run(); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c21 topk case should not throw");
            if (!threw) compare_topk_report(r, row.at("report"));
        } else {
            expect_error([&] { (void)run(); }, row.get_str("error_type"),
                         is_kill_type(row.get_str("error_type")) ? row.get_str("error_msg") : "", "c21_topk", idx);
        }
    }
    // Contract pins: 8->6 @ q=.25 COND_GO; upward k_slot kill; q below crossover kill; LATER check wins.
    const c21::TopKDropReport good = c21::evaluate_cap_topk(8, 6, 6, 0.25, false);
    CHECK(std::string(good.decision) == c21::kCondGo && good.ok && std::string(good.reason) == "DOWNWARD_ONLY_ZERO_STRAGGLER", "c21 pin 8->6 COND_GO");
    CHECK_NEAR(good.union_byte_saving_pct, 5.829346, "c21 pin union 8->6 @.25 == 5.829346");
    CHECK_NEAR(good.selection_byte_saving_pct, 6.25, "c21 pin selection 8->6 @.25 == 6.25 % (100*(8-6)*1.0/32)");
    const c21::TopKDropReport bad = c21::evaluate_cap_topk(8, 10, 6, 0.25, false);
    CHECK(std::string(bad.decision) == c21::kKill && std::string(bad.reason) == c21::kNotDownwardOnlyKill && !bad.ok, "c21 pin not-downward kill");
    const c21::TopKDropReport up = c21::evaluate_cap_topk(8, 6, 10, 0.25, false);
    CHECK(std::string(up.reason) == c21::kIsotopkStragglerTaxKill, "c21 pin upward straggler kill");
    const c21::TopKDropReport lowq = c21::evaluate_cap_topk(8, 6, 6, 0.10, false);
    CHECK(std::string(lowq.reason) == c21::kBelowCrossoverKill, "c21 pin below-crossover kill");
    const c21::TopKDropReport atx = c21::evaluate_cap_topk(8, 6, 6, c21::kQCrossover, false);
    CHECK(std::string(atx.decision) == c21::kCondGo && atx.union_byte_saving_pct == 4.0, "c21 pin q==crossover COND_GO union 4 %");
    const c21::TopKDropReport unsup = c21::evaluate_cap_topk(9, 6, 6, 0.25, false);
    CHECK(std::string(unsup.reason) == c21::kUnsupportedKBaseKill, "c21 pin unsupported k_base");
    // 3-positional forms
    CHECK(std::string(c21::evaluate_cap_topk3(8, 10, 0.25, false).reason) == c21::kIsotopkStragglerTaxKill, "c21 3-arg scalar (8,10,.25) straggler kill");
    CHECK(std::string(c21::evaluate_cap_topk3_vector(10, {10, 9, 8, 7, 6}, 0.3, false).decision) == c21::kCondGo, "c21 3-arg vector k_drop=6 COND_GO");
    // enforce raises with reason
    expect_error([&] { (void)c21::enforce_cap_topk(8, 10, 6, 0.25); }, "TopKDropKillError", c21::kNotDownwardOnlyKill, "c21_pin_enforce", 0);
}

static void compare_kv_report(const c21::KVBudgetReport& r, const JVal& j) {
    CHECK_STR(r.decision, j.get_str("decision"), "c21 kv decision");
    CHECK_NEAR(r.used_mib, j.get_num("used_mib"), "c21 kv used_mib");
    CHECK_NEAR(r.headroom_mib, j.get_num("headroom_mib"), "c21 kv headroom_mib");
    CHECK_NEAR(r.slab_mib, j.get_num("slab_mib"), "c21 kv slab_mib");
    CHECK_NEAR(r.raw_mib, j.get_num("raw_mib"), "c21 kv raw_mib");
    CHECK_NEAR(r.effective_mib, j.get_num("effective_mib"), "c21 kv effective_mib");
    CHECK_NEAR(r.raw_headroom_mib, j.get_num("raw_headroom_mib"), "c21 kv raw_headroom_mib");
    CHECK_NEAR(r.audit_headroom_mib, j.get_num("audit_headroom_mib"), "c21 kv audit_headroom_mib");
    CHECK_EQ_I(r.ctx_per_slot, j.get_i64("ctx_per_slot"), "c21 kv ctx_per_slot");
    CHECK_EQ_I(r.b_slots, j.get_i64("b_slots"), "c21 kv b_slots");
    CHECK_EQ_I(r.kv_bytes_per_tok, j.get_i64("kv_bytes_per_tok"), "c21 kv kv_bytes_per_tok");
    CHECK_NEAR(r.dedup_frac, j.get_num("dedup_frac"), "c21 kv dedup_frac");
    CHECK_NEAR(r.deadspan_mask_frac, j.get_num("deadspan_mask_frac"), "c21 kv deadspan_mask_frac");
    CHECK_STR(r.reason, j.get_str("reason"), "c21 kv reason");
    CHECK(r.ok == j.get_bool("ok"), "c21 kv ok");
}

static void test_c21_kv_cases(const JVal& root) {
    const JVal& rows = root.at("c21_kv_cases");
    int idx = -1;
    for (const JVal& row : rows.arr) {
        ++idx; ++g_rows;
        const std::int64_t ctx = row.get_i64("ctx");
        const std::int64_t slots = row.get_i64("slots");
        const std::int64_t bpt = row.get_i64("bpt");
        const double dedup = row.get_num_special("dedup");
        const double mask = row.get_num_special("mask");
        const double slab = row.has("slab") ? row.get_num_special("slab") : c21::kPro7ElasticSlabMib;
        const bool strict = row.get_bool("strict", false);
        auto run = [&]() -> c21::KVBudgetReport { return c21::evaluate_4x256k_kv_budget(ctx, slots, bpt, dedup, mask, slab, strict); };
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c21::KVBudgetReport r{};
            try { r = run(); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c21 kv case should not throw");
            if (!threw) compare_kv_report(r, row.at("report"));
        } else {
            expect_error([&] { (void)run(); }, row.get_str("error_type"),
                         is_kill_type(row.get_str("error_type")) ? row.get_str("error_msg") : "", "c21_kv", idx);
        }
    }
    // Contract pins: 4x256K @ 656 B/tok = 656 MiB (headroom 7791), @ 2624 = 2624 MiB (headroom 5823).
    const c21::KVBudgetReport kv = c21::evaluate_4x256k_kv_budget(262144, 4, 656, 0.0, 0.0, c21::kPro7ElasticSlabMib, false);
    CHECK(std::string(kv.decision) == c21::kCondGo && kv.used_mib == 656.0 && kv.audit_headroom_mib == 7791.0, "c21 pin 4x256K@656 COND_GO");
    const c21::KVBudgetReport kv8 = c21::evaluate_4x256k_kv_budget(262144, 4, 2624, 0.0, 0.0, c21::kPro7ElasticSlabMib, false);
    CHECK(std::string(kv8.decision) == c21::kCondGo && kv8.used_mib == 2624.0 && kv8.audit_headroom_mib == 5823.0, "c21 pin 4x256K@2624 COND_GO");
    const c21::KVBudgetReport raw_over = c21::evaluate_4x256k_kv_budget(1048576, 4, 2624, 0.9, 0.0, c21::kPro7ElasticSlabMib, false);
    CHECK(std::string(raw_over.decision) == c21::kTtmCliffKill && std::string(raw_over.reason) == c21::kKvRawAboveSlabKill, "c21 pin raw-above-slab kill");
    // Effective above slab while raw is still inside it: raw 5,248 MiB <= 8447, effective 5,248*(1-0.75*0.5)*(1-0.6) > 8447? no -> use big raw.
    const c21::KVBudgetReport used_over = c21::evaluate_4x256k_kv_budget(1048576, 4, 2624, 0.0, 0.0, 2400.0, false);
    CHECK(std::string(used_over.decision) == c21::kTtmCliffKill && std::string(used_over.reason) == c21::kKvUsedAboveSlabKill
          && used_over.raw_mib > 2400.0, "c21 pin used-above-slab kill (effective wins when both exceed)");
    const c21::KVBudgetReport loosened = c21::evaluate_4x256k_kv_budget(262144, 4, 656, 0.0, 0.0, 9000.0, false);
    CHECK(std::string(loosened.decision) == c21::kTtmCliffKill && std::string(loosened.reason) == c21::kSlabLoosenedKill, "c21 pin slab-loosened kill");
    expect_error([&] { (void)c21::enforce_4x256k_kv_budget(262144, 4, 656, 0.0, 0.0, 9000.0); }, "KVBudgetKillError", c21::kSlabLoosenedKill,
                 "c21_pin_kv_enforce", 0);
}

// =============================================================================================
// C23
// =============================================================================================
static void test_c23_constants(const JVal& root) {
    const JVal& p1 = root.at("c23_constants_p1");
    CHECK_EQ_I(c23::kWaveNames.size(), p1.at("wave_names").arr.size(), "c23 wave names size");
    for (size_t i = 0; i < c23::kWaveNames.size(); ++i) {
        CHECK_STR(std::string(c23::kWaveNames[i]), p1.at("wave_names").arr[i].str, "c23 wave name");
        CHECK_EQ_I(c23::kWaveTotalsPin[i], (std::int64_t)p1.at("wave_totals_pin").arr[i].num, "c23 wave total pin");
    }
    CHECK_EQ_I(c23::kGrandTotalPin, p1.get_i64("grand_total_pin"), "c23 grand total");
    CHECK_EQ_I(c23::kSixWaveSubtotalPin, p1.get_i64("sixwave_subtotal_pin"), "c23 sixwave subtotal");
    CHECK_EQ_I(c23::kW138TotalPin, p1.get_i64("w138_total_pin"), "c23 w138 total");
    CHECK_EQ_I(c23::kNLayers, p1.get_i64("n_layers"), "c23 n_layers");
    CHECK_EQ_I(c23::kNExperts, p1.get_i64("n_experts"), "c23 n_experts");
    CHECK_EQ_I(c23::kQuantumBytes, p1.get_i64("quantum_bytes"), "c23 quantum bytes");
    CHECK_EQ_I(c23::kExpertOverheadBytes, p1.get_i64("expert_overhead_bytes"), "c23 expert overhead");
    CHECK_EQ_I(c23::kExpertBytes44, p1.get_i64("expert_bytes_44"), "c23 expert bytes 44");
    CHECK_EQ_I(c23::kExpertBytes43, p1.get_i64("expert_bytes_43"), "c23 expert bytes 43");
    CHECK_EQ_I(c23::kExpertBytes33, p1.get_i64("expert_bytes_33"), "c23 expert bytes 33");
    CHECK_EQ_I(c23::kMallCapBytes, p1.get_i64("mall_cap_bytes"), "c23 mall cap bytes");
    CHECK_NEAR(c23::kMallCapMib, p1.get_num("mall_cap_mib"), "c23 mall cap mib");
    CHECK_EQ_I(c23::kTop62BytesPin, p1.get_i64("top62_bytes_pin"), "c23 top62 bytes");
    CHECK_EQ_I(c23::kTop63BytesPin, p1.get_i64("top63_bytes_pin"), "c23 top63 bytes");
    CHECK_EQ_I(c23::kTop63SlackPin, p1.get_i64("top63_slack_pin"), "c23 top63 slack");
    CHECK_EQ_I(c23::kTop64BytesPin, p1.get_i64("top64_bytes_pin"), "c23 top64 bytes");
    CHECK_EQ_I(c23::kTop64OverPin, p1.get_i64("top64_over_pin"), "c23 top64 over");
    CHECK_EQ_I(c23::kKStarStrictPin, p1.get_i64("k_star_strict_pin"), "c23 k* strict");
    CHECK_EQ_I(c23::kMixedK57Top64BytesPin, p1.get_i64("mixed_k57_top64_bytes_pin"), "c23 mixed_k57 top64");
    CHECK_STR(std::string(c23::kModeFree2), p1.get_str("mode_free2"), "c23 mode free2");
    CHECK_STR(std::string(c23::kModeMixedK57), p1.get_str("mode_mixed_k57"), "c23 mode mixed_k57");
    CHECK_EQ_I(c23::kMallModes.size(), p1.at("mall_modes").arr.size(), "c23 mall modes size");
    CHECK_NEAR(c23::kMinGlobalRFloor, p1.get_num("min_global_r_floor"), "c23 min global r floor");
    CHECK_NEAR(c23::kW138MinGlobalRPin, p1.get_num("w138_min_global_r_pin"), "c23 w138 min global r");
    CHECK_EQ_I(c23::kL20E99RankPin, p1.get_i64("l20_e99_rank_pin"), "c23 L20/e99 rank");
    CHECK_EQ_I(c23::kLooFolds, p1.get_i64("loo_folds"), "c23 loo folds");
    CHECK_EQ_I(c23::kFree2WinsRepoPin, p1.get_i64("free2_wins_repo_pin"), "c23 free2 wins repo");
    CHECK_EQ_I(c23::kFree2WinsMixedPin, p1.get_i64("free2_wins_mixed_pin"), "c23 free2 wins mixed");
    CHECK_EQ_I(c23::kW138G2WakeupPin, p1.get_i64("w138_g2_wakeup_pin"), "c23 w138 g2 wakeup");
    CHECK_NEAR(c23::kJaccardFloor, p1.get_num("jaccard_floor"), "c23 jaccard floor");
    CHECK_NEAR(c23::kJ62MinPin, p1.get_num("j62_min_pin"), "c23 j62 min");
    CHECK_NEAR(c23::kJ62MeanPin, p1.get_num("j62_mean_pin"), "c23 j62 mean");
    CHECK_EQ_I(c23::kHammingSlotsPin, p1.get_i64("hamming_slots_pin"), "c23 hamming slots");
    CHECK_EQ_I(c23::kAllocSlotsTotal, p1.get_i64("alloc_slots_total"), "c23 alloc slots total");
    CHECK_EQ_I(c23::kWaveTotalMax, p1.get_i64("wave_total_max"), "c23 wave total max");
    // [C] contract pins
    CHECK(c23::kGrandTotalPin == 3'442'861'919, "c23 grand total == 3,442,861,919");
    CHECK(c23::kSixWaveSubtotalPin == 2'908'635'963, "c23 six-wave subtotal pin");
    CHECK(c23::kExpertBytes44 == 1'592'328 && c23::kMallCapBytes == 100'663'296, "c23 expert_bytes(4,4) & 96 MiB pins");
    CHECK(c23::kTop63BytesPin == 100'316'664 && c23::kTop63SlackPin == 346'632 && c23::kKStarStrictPin == 63, "c23 Top-63 PASS pins");
    CHECK(c23::kTop64BytesPin == 101'908'992 && c23::kTop64OverPin == 1'245'696, "c23 Top-64 KILL pins");
    CHECK(c23::kMixedK57Top64BytesPin == 100'532'736, "c23 mixed_k57 Top-64 pin");
    // ledger sums
    std::int64_t sum = 0;
    for (std::int64_t v : c23::kWaveTotalsPin) sum += v;
    CHECK(sum == c23::kGrandTotalPin, "c23 wave totals sum to grand total");

    const JVal& p2 = root.at("c23_constants_p2");
    CHECK_EQ_I(c23::kTwoPassMinEpochs, p2.get_i64("two_pass_min_epochs"), "c23 two-pass min epochs");
    CHECK_NEAR(c23::kSpeedupCeiling, p2.get_num("speedup_ceiling"), "c23 speedup ceiling");
    CHECK_NEAR(c23::kEStarComputePin, p2.get_num("e_star_compute_pin"), "c23 e* pin");
    CHECK_NEAR(c23::kEpochsMax, p2.get_num("epochs_max"), "c23 epochs max");
    CHECK_NEAR(c23::kIoOverheadMax, p2.get_num("io_overhead_max"), "c23 io max");
    CHECK_NEAR(c23::kTailGo, p2.get_num("tail_go"), "c23 tail go");
    CHECK_NEAR(c23::kTailCond, p2.get_num("tail_cond"), "c23 tail cond");
    CHECK_NEAR(c23::kRelErrGate, p2.get_num("rel_err_gate"), "c23 rel err gate");
    CHECK_NEAR(c23::kTailBucketCutMinH3, p2.get_num("tail_bucket_cut_min_h3"), "c23 tail bucket cut H3");
    CHECK_NEAR(c23::kHPinLow, p2.get_num("h_pin_low"), "c23 h low");
    CHECK_NEAR(c23::kHPinMid, p2.get_num("h_pin_mid"), "c23 h mid");
    CHECK_NEAR(c23::kHPinHigh, p2.get_num("h_pin_high"), "c23 h high");
    CHECK_NEAR(c23::kHPinKill, p2.get_num("h_pin_kill"), "c23 h kill");
    CHECK_NEAR(c23::kHMaxEnvelope, p2.get_num("h_max_envelope"), "c23 h max envelope");
    CHECK_EQ_I(c23::kKStarLowH, p2.get_i64("k_star_low_h"), "c23 k* low H");
    CHECK_EQ_I(c23::kKStarH3TauGo, p2.get_i64("k_star_h3_tau_go"), "c23 k* H3 tau go");
    CHECK_EQ_I(c23::kKStarH3TauCond, p2.get_i64("k_star_h3_tau_cond"), "c23 k* H3 tau cond");
    CHECK_EQ_I(c23::kKGrid.size(), p2.at("k_grid").arr.size(), "c23 k grid size");
    for (size_t i = 0; i < c23::kKGrid.size(); ++i) CHECK_EQ_I(c23::kKGrid[i], (std::int64_t)p2.at("k_grid").arr[i].num, "c23 k grid entry");
    CHECK_EQ_I(c23::kKMaxEnvelope, p2.get_i64("k_max_envelope"), "c23 k max envelope");
    CHECK_NEAR(c23::kStreamBwGateMbS, p2.get_num("stream_bw_gate_mb_s"), "c23 stream bw gate");
    CHECK_NEAR(c23::kModalVolBwBS, p2.get_num("modal_vol_bw_b_s"), "c23 modal bw b/s");
    CHECK_NEAR(c23::kModalVolBwMbS, p2.get_num("modal_vol_bw_mb_s"), "c23 modal bw mb/s");
    CHECK_EQ_I(c23::kK256I32BytesPin, p2.get_i64("k256_i32_bytes_pin"), "c23 k256 i32 bytes");
    CHECK_NEAR(c23::kSpotCapacityGbPin, p2.get_num("spot_capacity_gb_pin"), "c23 spot capacity");
    CHECK_EQ_I(c23::kLayoutBytesAllowed.size(), p2.at("layout_bytes_allowed").arr.size(), "c23 layout size");
    for (size_t i = 0; i < c23::kLayoutBytesAllowed.size(); ++i) CHECK_EQ_I(c23::kLayoutBytesAllowed[i], (std::int64_t)p2.at("layout_bytes_allowed").arr[i].num, "c23 layout entry");
    CHECK_NEAR(c23::kBudgetUsd, p2.get_num("budget_usd"), "c23 budget usd");
    CHECK_NEAR(c23::kOdRate, p2.get_num("od_rate"), "c23 od rate");
    CHECK_NEAR(c23::kSpRate, p2.get_num("sp_rate"), "c23 sp rate");
    CHECK_NEAR(c23::kTokOnlinePs, p2.get_num("tok_online_ps"), "c23 tok online");
    CHECK_NEAR(c23::kTokStudentPs, p2.get_num("tok_student_ps"), "c23 tok student");
    CHECK_NEAR(c23::kTokTeacherPs, p2.get_num("tok_teacher_ps"), "c23 tok teacher");
    CHECK_NEAR(c23::kTokOd, p2.get_num("tok_od"), "c23 tok od");
    CHECK_NEAR(c23::kTokSp, p2.get_num("tok_sp"), "c23 tok sp");
    CHECK(c23::kTokStudentPs / c23::kTokOnlinePs == 4.0 / 3.0, "c23 student/online == 4/3 exact");

    const JVal& p3 = root.at("c23_constants_p3");
    CHECK_NEAR(c23::kTStepMs, p3.get_num("t_step_ms"), "c23 t step");
    CHECK_NEAR(c23::kTokPerStep, p3.get_num("tok_per_step"), "c23 tok per step");
    CHECK_NEAR(c23::kAgg0Pin, p3.get_num("agg0_pin"), "c23 agg0");
    CHECK_EQ_I(c23::kNonroutedBytes, p3.get_i64("nonrouted_bytes"), "c23 nonrouted bytes");
    CHECK_NEAR(c23::kXTxEffGbS, p3.get_num("xtx_eff_gb_s"), "c23 xtx eff");
    CHECK_NEAR(c23::kMoeActiveB, p3.get_num("moe_active_b"), "c23 moe active");
    CHECK_NEAR(c23::kKvLocalMs, p3.get_num("kv_local_ms"), "c23 kv local ms");
    CHECK_NEAR(c23::kTSpillDefaultMs, p3.get_num("t_spill_default_ms"), "c23 t spill default");
    CHECK_NEAR(c23::kTLaunchDefaultMs, p3.get_num("t_launch_default_ms"), "c23 t launch default");
    CHECK_NEAR(c23::kTNonroutedMs, p3.get_num("t_nonrouted_ms"), "c23 t nonrouted");
    CHECK_NEAR(c23::kTMoeMs, p3.get_num("t_moe_ms"), "c23 t moe");
    CHECK_NEAR(c23::kTComputeMs, p3.get_num("t_compute_ms"), "c23 t compute");
    CHECK_NEAR(c23::kTSpillEnvelopeMs, p3.get_num("t_spill_envelope_ms"), "c23 spill envelope");
    CHECK_NEAR(c23::kTLaunchEnvelopeMs, p3.get_num("t_launch_envelope_ms"), "c23 launch envelope");
    CHECK_NEAR(c23::kTStepEnvelopeMs, p3.get_num("t_step_envelope_ms"), "c23 step envelope");
    CHECK_EQ_I(c23::kGdph3Fp8_4forkB, p3.get_i64("gdph3_fp8_4fork_b"), "c23 gdph3 fp8");
    CHECK_EQ_I(c23::kGdph3Fp32_4forkB, p3.get_i64("gdph3_fp32_4fork_b"), "c23 gdph3 fp32");
    CHECK_NEAR(c23::kL1CacheMib, p3.get_num("l1_cache_mib"), "c23 l1 cache mib");
    CHECK_NEAR(c23::kL1FreedMib, p3.get_num("l1_freed_mib"), "c23 l1 freed mib");
    CHECK_NEAR(c23::kL1NetVramMib, p3.get_num("l1_net_vram_mib"), "c23 l1 net vram");
    CHECK_EQ_I(c23::kKvBPerPos8L, p3.get_i64("kv_b_per_pos_8l"), "c23 kv b per pos");
    CHECK_EQ_I(c23::kL1WindowB, p3.get_i64("l1_window_b"), "c23 l1 window");
    CHECK_NEAR(c23::kL1HMax, p3.get_num("l1_h_max"), "c23 l1 h max");
    CHECK_EQ_I(c23::kL1HGrid.size(), p3.at("l1_h_grid").arr.size(), "c23 l1 h grid size");
    for (size_t i = 0; i < c23::kL1HGrid.size(); ++i) CHECK_NEAR(c23::kL1HGrid[i], p3.at("l1_h_grid").arr[i].num, "c23 l1 h grid entry");
    CHECK_EQ_I(c23::kL3PhiGrid.size(), p3.at("l3_phi_grid").arr.size(), "c23 l3 phi grid size");
    for (size_t i = 0; i < c23::kL3PhiGrid.size(); ++i) CHECK_NEAR(c23::kL3PhiGrid[i], p3.at("l3_phi_grid").arr[i].num, "c23 l3 phi grid entry");
    CHECK_EQ_I(c23::kL2RedGrid.size(), p3.at("l2_red_grid").arr.size(), "c23 l2 red grid size");
    for (size_t i = 0; i < c23::kL2RedGrid.size(); ++i) CHECK_NEAR(c23::kL2RedGrid[i], p3.at("l2_red_grid").arr[i].num, "c23 l2 red grid entry");
    CHECK_NEAR(c23::kTFlipMs, p3.get_num("t_flip_ms"), "c23 t flip");
    CHECK_NEAR(c23::kN72APin, p3.get_num("n72_a_pin"), "c23 n72 a");
    CHECK_NEAR(c23::kN72C2Us, p3.get_num("n72_c2_us"), "c23 n72 c2");
    CHECK_NEAR(c23::kN72C3Us, p3.get_num("n72_c3_us"), "c23 n72 c3");
    CHECK_NEAR(c23::kL5MarginalPctPin, p3.get_num("l5_marginal_pct_pin"), "c23 l5 marginal");
    CHECK_NEAR(c23::kL5VsFixedK3PctPin, p3.get_num("l5_vs_fixed_k3_pct_pin"), "c23 l5 vs k3");
    CHECK_NEAR(c23::kW138KibPerReqLo, p3.get_num("w138_kib_per_req_lo"), "c23 w138 kib lo");
    CHECK_NEAR(c23::kW138KibPerReqHi, p3.get_num("w138_kib_per_req_hi"), "c23 w138 kib hi");
    CHECK_NEAR(c23::kN80ReqPerMin, p3.get_num("n80_req_per_min"), "c23 n80 req per min");
    CHECK_NEAR(c23::kSysfsCliffMib, p3.get_num("sysfs_cliff_mib"), "c23 sysfs cliff");
    CHECK_NEAR(c23::kL4DriftLoMibPerMin, p3.get_num("l4_drift_lo_mib_per_min"), "c23 l4 drift lo");
    CHECK_NEAR(c23::kL4DriftHiMibPerMin, p3.get_num("l4_drift_hi_mib_per_min"), "c23 l4 drift hi");
    CHECK_NEAR(c23::kL4CliffLoMin, p3.get_num("l4_cliff_lo_min"), "c23 l4 cliff lo");
    CHECK_NEAR(c23::kL4CliffHiMin, p3.get_num("l4_cliff_hi_min"), "c23 l4 cliff hi");
    const JVal& vd = p3.at("verdicts");
    CHECK_STR(std::string(c23::kVerdictGo), vd.get_str("GO"), "c23 verdict GO");
    CHECK_STR(std::string(c23::kVerdictCondGo), vd.get_str("COND_GO"), "c23 verdict COND_GO");
    CHECK_STR(std::string(c23::kVerdictKill), vd.get_str("KILL"), "c23 verdict KILL");
    CHECK_STR(std::string(c23::kVerdictPass), vd.get_str("PASS"), "c23 verdict PASS");
    CHECK_EQ_I(c23::kLeverIds.size(), p3.at("lever_ids").arr.size(), "c23 lever ids size");
    const JVal& ln = p3.at("lever_names");
    const JVal& lvd = p3.at("lever_verdicts");
    const JVal& ltvd = p3.at("lever_tvd_zero");
    const JVal& lcx = p3.at("lever_complexity");
    for (size_t i = 0; i < c23::kLeverCount; ++i) {
        CHECK_STR(std::string(c23::kLeverIds[i]), p3.at("lever_ids").arr[i].str, "c23 lever id");
        CHECK_STR(std::string(c23::kLeverNames[i]), ln.get_str(c23::kLeverIds[i]), "c23 lever name");
        CHECK_STR(std::string(c23::kLeverVerdicts[i]), lvd.get_str(c23::kLeverIds[i]), "c23 lever verdict");
        CHECK(c23::kLeverTvdZero[i] == ltvd.get_bool(c23::kLeverIds[i]), "c23 lever tvd");
        CHECK_STR(std::string(c23::kLeverComplexity[i]), lcx.get_str(c23::kLeverIds[i]), "c23 lever complexity");
    }
    // [C] contract pins: 4E/(1+3E) law, flip 2.500 ms, a = 0.321452420701, L1 net VRAM -60.375
    CHECK(c23::kTFlipMs == 2.5, "c23 t_flip == 2.5");
    CHECK(c23::kL1NetVramMib == -60.375, "c23 L1 net VRAM == -60.375 MiB");
    CHECK(std::fabs(c23::kN72C3Us / c23::kN72C2Us - 1.0 - c23::kN72APin) < 1e-9, "c23 N72 a-law pin");
    CHECK(c23::kLeverVerdicts[1] == std::string_view(c23::kVerdictKill), "c23 L2 Cap-8 KILL pin");
    CHECK(c23::kTNonroutedMs > 5.91 && c23::kTNonroutedMs < 5.92, "c23 non-routed 5.9133 ms pin");
    CHECK(c23::kTMoeMs > 2.15 && c23::kTMoeMs < 2.16, "c23 MoE 2.1528 ms pin");
    CHECK(c23::kTComputeMs > 2.23 && c23::kTComputeMs < 2.24, "c23 compute 2.2339 ms pin");
    CHECK(c23::kL1HMax > 0.73 && c23::kL1HMax < 0.74, "c23 L1 h_max in (0.73, 0.74)");
    CHECK(c23::kL4CliffLoMin > 88.0 && c23::kL4CliffLoMin < c23::kL4CliffHiMin && c23::kL4CliffHiMin < 118.0, "c23 L4 cliff 88.4..117.8 min");
}

static void test_c23_expert_bytes(const JVal& root) {
    int idx = -1;
    for (const JVal& row : root.at("c23_expert_bytes_cases").arr) {
        ++idx; ++g_rows;
        const std::int64_t u1 = row.get_i64("u1");
        const std::int64_t u2 = row.get_i64("u2");
        if (row.get_str("outcome") == "ok") {
            std::int64_t got = 0;
            bool threw = false;
            try { got = c23::expert_bytes(u1, u2); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 expert_bytes should not throw");
            if (!threw) CHECK_EQ_I(got, row.get_i64("bytes"), "c23 expert_bytes");
        } else {
            expect_error([&] { (void)c23::expert_bytes(u1, u2); }, row.get_str("error_type"), "", "c23_expert_bytes", idx);
        }
    }
    CHECK(c23::expert_bytes(4, 4) == 1'592'328 && c23::expert_bytes(4, 3) == 1'395'720 && c23::expert_bytes(3, 3) == 1'199'112,
          "c23 expert_bytes pins");
}

static void test_c23_ledger(const JVal& root) {
    int idx = -1;
    for (const JVal& row : root.at("c23_ledger_cases").arr) {
        ++idx; ++g_rows;
        std::map<std::string, std::int64_t> totals;
        for (size_t i = 0; i < row.at("totals").obj_keys.size(); ++i) {
            totals[row.at("totals").obj_keys[i]] = static_cast<std::int64_t>(row.at("totals").obj_vals[i].num);
        }
        if (row.get_bool("typed_only", false)) {
            // Python runtime type hardening (int-as-bool / float-as-int): unrepresentable in C++ static types.
            ++g_typed_only;
            continue;
        }
        const JVal& hp = row.at("hotperm");
        std::map<std::string, bool> hp_map;
        const std::map<std::string, bool>* hp_ptr = nullptr;
        if (!hp.is_null()) {
            for (size_t i = 0; i < hp.obj_keys.size(); ++i) {
                // Python stores 1 (int) for a non-bool flag; map to the raw truthiness (C++ types it).
                hp_map[hp.obj_keys[i]] = hp.obj_vals[i].is_bool() ? hp.obj_vals[i].b : (hp.obj_vals[i].num != 0.0);
            }
            hp_ptr = &hp_map;
        }
        auto run = [&] { return c23::verify_wave_ledger(totals, hp_ptr); };
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c23::WaveLedgerResult r{};
            try { r = run(); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 ledger should not throw");
            if (threw) continue;
            CHECK_STR(r.verdict, row.get_str("verdict"), "c23 ledger verdict");
            CHECK_STR(r.reason, row.get_str("reason"), "c23 ledger reason");
            CHECK_EQ_I(r.grand_total, row.get_i64("grand_total"), "c23 ledger grand");
            CHECK_EQ_I(r.sixwave_subtotal, row.get_i64("sixwave_subtotal"), "c23 ledger six");
            CHECK_EQ_I(r.w138_total, row.get_i64("w138_total"), "c23 ledger w138");
            CHECK(r.w138_hotperm == row.get_bool("w138_hotperm"), "c23 ledger hotperm");
            CHECK_EQ_I(r.n_waves, row.get_i64("n_waves"), "c23 ledger n_waves");
            CHECK_STR(r.wave_totals_json, row.get_str("wave_totals_json"), "c23 ledger wave_totals_json");
        } else {
            expect_error([&] { (void)run(); }, row.get_str("error_type"), "", "c23_ledger", idx);
        }
    }
    // Contract pins.
    std::map<std::string, std::int64_t> totals;
    for (size_t i = 0; i < c23::kWaveNames.size(); ++i) totals[std::string(c23::kWaveNames[i])] = c23::kWaveTotalsPin[i];
    const std::map<std::string, bool> hp_true{{"w138", true}};
    const c23::WaveLedgerResult ok = c23::verify_wave_ledger(totals, &hp_true);
    CHECK(std::string(ok.verdict) == c23::kVerdictGo && ok.grand_total == 3'442'861'919 && ok.sixwave_subtotal == 2'908'635'963
          && ok.w138_total == 534'225'956, "c23 pin ledger GO + exact totals");
    CHECK(std::string(c23::verify_wave_ledger(totals, nullptr).reason) == "W138_HOTPERM_UNVERIFIED", "c23 pin hotperm None -> KILL");
    const std::map<std::string, bool> hp_false{{"w138", false}};
    CHECK(std::string(c23::verify_wave_ledger(totals, &hp_false).reason) == "W138_HOTPERM_UNVERIFIED", "c23 pin hotperm False -> KILL");
    std::map<std::string, std::int64_t> bad = totals;
    bad["w138"] = 534'225'957;
    CHECK(std::string(c23::verify_wave_ledger(bad, &hp_true).reason) == "LEDGER_PIN_MISMATCH", "c23 pin bad total -> KILL");
}

static void test_c23_mall(const JVal& root) {
    int idx = -1;
    for (const JVal& row : root.at("c23_mall_cases").arr) {
        ++idx; ++g_rows;
        const std::int64_t k = row.get_i64("k");
        const std::string mode = row.get_str("mode");
        auto run = [&] { return c23::evaluate_mall_k_boundary(k, mode); };
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c23::MallKBoundaryResult r{};
            try { r = run(); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 mall should not throw");
            if (threw) continue;
            CHECK_EQ_I(r.k, k, "c23 mall k");
            CHECK_STR(r.mode, mode, "c23 mall mode");
            CHECK_EQ_I(r.scope_bytes, row.get_i64("scope_bytes"), "c23 mall scope");
            CHECK_EQ_I(r.cap_bytes, row.get_i64("cap_bytes"), "c23 mall cap");
            CHECK_EQ_I(r.margin_bytes, row.get_i64("margin_bytes"), "c23 mall margin");
            CHECK(r.fits_cap == row.get_bool("fits_cap"), "c23 mall fits");
            CHECK(r.is_k_star_strict == row.get_bool("is_k_star_strict"), "c23 mall is_k_star");
            CHECK_STR(r.verdict, row.get_str("verdict"), "c23 mall verdict");
            CHECK_STR(r.reason, row.get_str("reason"), "c23 mall reason");
        } else {
            expect_error([&] { (void)run(); }, row.get_str("error_type"), "", "c23_mall", idx);
        }
    }
    // Contract pins: Top-62 PASS, Top-63 PASS (slack 346,632, K*_strict), Top-64 KILL, mixed_k57 Top-64 PASS.
    const c23::MallKBoundaryResult b62 = c23::evaluate_mall_k_boundary(62);
    const c23::MallKBoundaryResult b63 = c23::evaluate_mall_k_boundary(63);
    const c23::MallKBoundaryResult b64 = c23::evaluate_mall_k_boundary(64);
    const c23::MallKBoundaryResult m64 = c23::evaluate_mall_k_boundary(64, c23::kModeMixedK57);
    CHECK(std::string(b62.verdict) == c23::kVerdictPass && b62.scope_bytes == 98'724'336, "c23 pin Top-62 PASS");
    CHECK(std::string(b63.verdict) == c23::kVerdictPass && b63.scope_bytes == 100'316'664 && b63.margin_bytes == 346'632 && b63.is_k_star_strict
          && std::string(b63.reason) == "K_STAR_STRICT_BOUNDARY", "c23 pin Top-63 PASS K*_strict");
    CHECK(std::string(b64.verdict) == c23::kVerdictKill && b64.scope_bytes == 101'908'992 && b64.margin_bytes == -1'245'696
          && std::string(b64.reason) == "SCOPE_EXCEEDS_MALL_CAP", "c23 pin Top-64 KILL");
    CHECK(std::string(m64.verdict) == c23::kVerdictPass && m64.scope_bytes == 100'532'736 && !m64.is_k_star_strict, "c23 pin mixed_k57 Top-64 PASS");
    CHECK(c23::compute_k_star_strict() == 63, "c23 pin compute_k_star_strict == 63");
    CHECK(!b62.is_k_star_strict && !c23::evaluate_mall_k_boundary(63, c23::kModeMixedK57).is_k_star_strict, "c23 K*_strict only at free2/63");
    CHECK(std::string(c23::evaluate_mall_k_boundary(0).reason) == "SCOPE_FITS_CAP", "c23 k=0 fits");
}

static void test_c23_kstar_strict(const JVal& root) {
    int idx = -1;
    for (const JVal& row : root.at("c23_kstar_strict_cases").arr) {
        ++idx; ++g_rows;
        const std::int64_t cap = row.get_i64("cap");
        const std::int64_t b44 = row.get_i64("b44");
        const std::int64_t n = row.get_i64("n_exp");
        if (row.get_str("outcome") == "ok") {
            std::int64_t got = 0;
            bool threw = false;
            try { got = c23::compute_k_star_strict(cap, b44, n); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 k* strict should not throw");
            if (!threw) CHECK_EQ_I(got, row.get_i64("k_star"), "c23 k* strict");
        } else {
            expect_error([&] { (void)c23::compute_k_star_strict(cap, b44, n); }, row.get_str("error_type"), "", "c23_kstar_strict", idx);
        }
    }
}

static void test_c23_parity_cases(const JVal& root) {
    // hotperm
    int idx = -1;
    for (const JVal& row : root.at("c23_hotperm_cases").arr) {
        ++idx; ++g_rows;
        const double r = row.get_num_special("min_global_r");
        std::vector<std::int64_t> ranks;
        for (const JVal& x : row.at("ranks").arr) ranks.push_back(static_cast<std::int64_t>(x.num));
        auto run = [&] { return c23::evaluate_w138_hotperm_parity(r, ranks); };
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c23::HotpermParityResult res{};
            try { res = run(); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 hotperm should not throw");
            if (threw) continue;
            CHECK_STR(res.verdict, row.get_str("verdict"), "c23 hotperm verdict");
            CHECK_STR(res.reason, row.get_str("reason"), "c23 hotperm reason");
            CHECK_EQ_I(res.rank2_count, row.get_i64("rank2_count"), "c23 hotperm rank2 count");
            CHECK_STR(res.ranks_json, row.get_str("ranks_json"), "c23 hotperm ranks_json");
        } else {
            expect_error([&] { (void)run(); }, row.get_str("error_type"), "", "c23_hotperm", idx);
        }
    }
    // loo
    idx = -1;
    for (const JVal& row : root.at("c23_loo_cases").arr) {
        ++idx; ++g_rows;
        const std::int64_t wr = row.get_i64("wins_repo");
        const std::int64_t wm = row.get_i64("wins_mixed");
        const std::int64_t wake = row.get_i64("wakeups");
        const std::int64_t folds = row.has("folds") ? row.get_i64("folds") : c23::kLooFolds;
        auto run = [&] { return c23::evaluate_loo_dominance(wr, wm, wake, folds); };
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c23::LooDominanceResult res{};
            try { res = run(); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 loo should not throw");
            if (threw) continue;
            CHECK_STR(res.verdict, row.get_str("verdict"), "c23 loo verdict");
            CHECK_STR(res.reason, row.get_str("reason"), "c23 loo reason");
        } else {
            expect_error([&] { (void)run(); }, row.get_str("error_type"), "", "c23_loo", idx);
        }
    }
    // map stability
    idx = -1;
    for (const JVal& row : root.at("c23_map_cases").arr) {
        ++idx; ++g_rows;
        const double jmin = row.get_num_special("jaccard_min");
        const double jmean = row.get_num_special("jaccard_mean");
        const std::int64_t ham = row.get_i64("hamming_slots");
        const std::int64_t tot = row.has("total_slots") ? row.get_i64("total_slots") : c23::kAllocSlotsTotal;
        auto run = [&] { return c23::evaluate_map_stability(jmin, jmean, ham, tot); };
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c23::MapStabilityResult res{};
            try { res = run(); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 map should not throw");
            if (threw) continue;
            CHECK_STR(res.verdict, row.get_str("verdict"), "c23 map verdict");
            CHECK_STR(res.reason, row.get_str("reason"), "c23 map reason");
            CHECK_NEAR(res.hamming_fraction, row.get_num("hamming_fraction"), "c23 map hamming fraction");
            CHECK(res.fixed_point == row.get_bool("fixed_point"), "c23 map fixed point");
        } else {
            expect_error([&] { (void)run(); }, row.get_str("error_type"), "", "c23_map", idx);
        }
    }
    // Contract pins
    CHECK(std::string(c23::evaluate_w138_hotperm_parity(0.973498, std::vector<std::int64_t>(7, 2)).verdict) == c23::kVerdictGo, "c23 pin hotperm GO");
    CHECK(std::string(c23::evaluate_w138_hotperm_parity(0.9734, std::vector<std::int64_t>(7, 2)).verdict) == c23::kVerdictGo, "c23 pin floor boundary GO");
    CHECK(std::string(c23::evaluate_w138_hotperm_parity(0.9733, std::vector<std::int64_t>(7, 2)).reason) == "MIN_GLOBAL_R_BELOW_FLOOR", "c23 pin below floor KILL");
    CHECK(std::string(c23::evaluate_loo_dominance(7, 7, 0).verdict) == c23::kVerdictGo, "c23 pin LOO 7/7 GO");
    CHECK(std::string(c23::evaluate_loo_dominance(7, 7, 1).reason) == "W138_G2_SLEEPER_WAKEUP", "c23 pin G2 wakeup KILL");
    const c23::MapStabilityResult st = c23::evaluate_map_stability(0.907692, 0.960775, 136);
    CHECK(std::string(st.verdict) == c23::kVerdictGo && !st.fixed_point && st.reason == "MAP_CONVERGING_NOT_FIXED", "c23 pin stability GO converging");
    CHECK(nearly_equal(st.hamming_fraction, 136.0 / 28672.0), "c23 pin hamming 136/28672");
    CHECK(std::string(c23::evaluate_map_stability(0.8999, 0.95, 0).verdict) == c23::kVerdictKill, "c23 pin jaccard below KILL");
}

static void test_c23_twopass(const JVal& root) {
    int idx = -1;
    for (const JVal& row : root.at("c23_twopass_cases").arr) {
        ++idx; ++g_rows;
        const double e = row.get_num_special("epochs");
        const double io = row.get_num_special("io");
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c23::TwoPassGateResult res{};
            double direct = 0.0;
            bool direct_threw = false;
            try { res = c23::evaluate_two_pass_gate(e, io); } catch (const w::W140EException&) { threw = true; }
            try { direct = c23::two_pass_speedup(e, io); } catch (const w::W140EException&) { direct_threw = true; }
            CHECK(!threw, "c23 two-pass should not throw");
            if (threw) continue;
            CHECK_NEAR(res.speedup, row.get_num("speedup"), "c23 two-pass speedup");
            CHECK(!direct_threw, "c23 two_pass_speedup should not throw");
            if (!direct_threw && row.at("speedup_direct").is_num()) CHECK_NEAR(direct, row.get_num("speedup_direct"), "c23 two_pass_speedup direct");
            CHECK_STR(res.verdict, row.get_str("verdict"), "c23 two-pass verdict");
            CHECK_STR(res.reason, row.get_str("reason"), "c23 two-pass reason");
        } else {
            expect_error([&] { (void)c23::evaluate_two_pass_gate(e, io); }, row.get_str("error_type"), "", "c23_twopass_gate", idx);
            if (row.has("direct_error") && !row.at("direct_error").is_null()) {
                expect_error([&] { (void)c23::two_pass_speedup(e, io); }, row.get_str("direct_error"), "", "c23_twopass_direct", idx);
            }
        }
    }
    // Contract pins: E=1 -> 1.0 exact KILL; E>=2 COND GO; ceiling < 4/3; io pushing < 1.0 KILL.
    const c23::TwoPassGateResult e1 = c23::evaluate_two_pass_gate(1);
    CHECK(std::string(e1.verdict) == c23::kVerdictKill && e1.speedup == 1.0 && e1.reason == "ONE_EPOCH_TWO_PASS_KILL", "c23 pin E=1 KILL 1.000000");
    const c23::TwoPassGateResult e2 = c23::evaluate_two_pass_gate(2);
    CHECK(std::string(e2.verdict) == c23::kVerdictCondGo && e2.speedup == 8.0 / 7.0, "c23 pin E=2 COND_GO 8/7");
    const c23::TwoPassGateResult e3 = c23::evaluate_two_pass_gate(3);
    CHECK(std::string(e3.verdict) == c23::kVerdictCondGo && e3.speedup == 1.2, "c23 pin E=3 COND_GO 1.2");
    CHECK(c23::two_pass_speedup(1e6) < 4.0 / 3.0, "c23 pin ceiling never reached");
    CHECK(std::string(c23::evaluate_two_pass_gate(2, 2.0).reason) == "IO_OVERHEAD_ERASES_GAIN", "c23 pin io KILL");
}

static void test_c23_storage(const JVal& root) {
    int idx = -1;
    for (const JVal& row : root.at("c23_storage_cases").arr) {
        ++idx; ++g_rows;
        const std::int64_t k = row.get_i64("k");
        const std::int64_t i = row.get_i64("idx");
        const std::int64_t p = row.get_i64("prob");
        const std::int64_t t = row.get_i64("tail");
        auto run = [&] { return c23::evaluate_storage_streaming(k, i, p, t); };
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c23::StorageStreamingResult res{};
            try { res = run(); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 storage should not throw");
            if (threw) continue;
            CHECK_EQ_I(res.bytes_per_token, row.get_i64("bytes_per_token"), "c23 storage bpt");
            CHECK_NEAR(res.gb_od, row.get_num("gb_od"), "c23 storage gb_od");
            CHECK_NEAR(res.gb_spot, row.get_num("gb_spot"), "c23 storage gb_spot");
            CHECK_NEAR(res.required_mb_s, row.get_num("required_mb_s"), "c23 storage mb/s");
            CHECK(res.streaming_not_binding == row.get_bool("streaming_not_binding"), "c23 storage not binding");
            CHECK(res.capacity_bound == row.get_bool("capacity_bound"), "c23 storage capacity bound");
            CHECK_STR(res.verdict, row.get_str("verdict"), "c23 storage verdict");
            CHECK_STR(res.reason, row.get_str("reason"), "c23 storage reason");
        } else {
            expect_error([&] { (void)run(); }, row.get_str("error_type"), "", "c23_storage", idx);
        }
    }
    // Contract pins: K=256 i32 = 1,538 B/tok, ~10.68 MB/s <= 10.7, ~222.38 GB spot, streaming not binding.
    const c23::StorageStreamingResult r = c23::evaluate_storage_streaming(256, 4, 2, 2);
    CHECK(r.bytes_per_token == 1538, "c23 pin K=256 i32 1,538 B/tok");
    CHECK(std::fabs(r.required_mb_s - 10.68) < 0.01 && r.required_mb_s <= 10.7, "c23 pin 10.68 MB/s <= 10.7 gate");
    CHECK(std::fabs(r.gb_spot - 222.38) < 0.01, "c23 pin 222.38 GB spot");
    CHECK(std::string(r.verdict) == c23::kVerdictGo && r.streaming_not_binding && r.capacity_bound, "c23 pin streaming GO");
    CHECK(c23::evaluate_storage_streaming(64, 2, 2, 2).bytes_per_token == 258, "c23 pin K=64 u16 258 B/tok");
}

static void test_c23_kstar_select(const JVal& root) {
    int idx = -1;
    for (const JVal& row : root.at("c23_kstar_select_cases").arr) {
        ++idx; ++g_rows;
        const double h = row.get_num_special("h");
        const double tau = row.has("tau") ? row.get_num_special("tau") : c23::kTailCond;
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            std::optional<std::int64_t> got;
            try { got = c23::select_k_star(h, tau); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 select_k_star should not throw");
            if (threw) continue;
            if (row.at("k_star").is_null()) CHECK(!got.has_value(), "c23 select_k_star None");
            else { CHECK(got.has_value(), "c23 select_k_star value present"); if (got) CHECK_EQ_I(*got, row.get_i64("k_star"), "c23 select_k_star"); }
        } else {
            expect_error([&] { (void)c23::select_k_star(h, tau); }, row.get_str("error_type"), "", "c23_kstar_select", idx);
        }
    }
    // Contract pins.
    CHECK(c23::select_k_star(0.5) == std::optional<std::int64_t>(32), "c23 pin H=0.5 -> 32");
    CHECK(c23::select_k_star(1.5) == std::optional<std::int64_t>(32), "c23 pin H=1.5 -> 32");
    CHECK(c23::select_k_star(3.0, 0.02) == std::optional<std::int64_t>(1024), "c23 pin H=3.0 tau<=2% -> 1024");
    CHECK(c23::select_k_star(3.0, 0.10) == std::optional<std::int64_t>(64), "c23 pin H=3.0 tau<=10% -> 64");
    CHECK(!c23::select_k_star(5.0).has_value(), "c23 pin H=5.0 -> None/KILL");
    CHECK(!c23::select_k_star(6.0).has_value(), "c23 pin H=6.0 -> None/KILL");
    expect_error([&] { (void)c23::select_k_star(2.0); }, "InvalidInputError", "", "c23_pin_unpinned_1.5_3.0", 0);
    expect_error([&] { (void)c23::select_k_star(4.0); }, "InvalidInputError", "", "c23_pin_unpinned_3.0_5.0", 0);
}

static void test_c23_entropy(const JVal& root) {
    int idx = -1;
    for (const JVal& row : root.at("c23_entropy_cases").arr) {
        ++idx; ++g_rows;
        const double h = row.get_num_special("h");
        const std::int64_t k = row.get_i64("k");
        const double tail = row.get_num_special("tail_mass");
        const double rel_b = row.get_num_special("rel_err_bucket");
        std::optional<double> rel_t;
        if (!row.at("rel_err_trunc").is_null()) rel_t = row.get_num_special("rel_err_trunc");
        const double tau = row.has("tau") ? row.get_num_special("tau") : c23::kTailCond;
        const bool bucket = row.get_bool("use_tail_bucket", true);
        auto run = [&] { return c23::evaluate_entropy_k_gate(h, k, tail, rel_b, rel_t, tau, bucket); };
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c23::EntropyKGateResult res{};
            try { res = run(); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 entropy should not throw");
            if (threw) continue;
            CHECK_NEAR(res.min_bucket_cut, row.get_num("min_bucket_cut"), "c23 entropy min cut");
            const JVal& ratio = row.at("bucket_cut_ratio");
            if (ratio.is_null()) CHECK(!res.bucket_cut_ratio.has_value(), "c23 entropy ratio None");
            else { CHECK(res.bucket_cut_ratio.has_value(), "c23 entropy ratio present"); if (res.bucket_cut_ratio) CHECK_NEAR(*res.bucket_cut_ratio, ratio.num, "c23 entropy ratio"); }
            CHECK_STR(res.verdict, row.get_str("verdict"), "c23 entropy verdict");
            CHECK_STR(res.reason, row.get_str("reason"), "c23 entropy reason");
        } else {
            expect_error([&] { (void)run(); }, row.get_str("error_type"), "", "c23_entropy", idx);
        }
    }
    // Contract pins: 27x mandatory at H=3.0; truncation without bucket KILL; H=5.0 tail KILL; rel_err gate.
    const c23::EntropyKGateResult g = c23::evaluate_entropy_k_gate(3.0, 32, 0.016, 0.025, 0.675, 0.10, true);
    CHECK(std::string(g.verdict) == c23::kVerdictGo && g.min_bucket_cut == 27.0, "c23 pin H=3.0 bucket 27x GO");
    CHECK(nearly_equal(*g.bucket_cut_ratio, 27.0), "c23 pin ratio 0.675/0.025 == 27");
    const c23::EntropyKGateResult g2 = c23::evaluate_entropy_k_gate(3.0, 32, 0.016, 0.026, 0.675, 0.10, true);
    CHECK(std::string(g2.verdict) == c23::kVerdictKill && g2.reason == "BUCKET_CUT_INSUFFICIENT", "c23 pin bucket 26x KILL");
    const c23::EntropyKGateResult g3 = c23::evaluate_entropy_k_gate(3.0, 32, 0.116, 0.025, 0.675, 0.10, true);
    CHECK(std::string(g3.verdict) == c23::kVerdictKill && g3.reason == "TAIL_MASS_EXCEEDS_TAU", "c23 pin tail KILL");
    const c23::EntropyKGateResult g4 = c23::evaluate_entropy_k_gate(5.0, 1024, 0.108, 0.03, 1.068, 0.10, true);
    CHECK(std::string(g4.verdict) == c23::kVerdictKill, "c23 pin H=5.0 KILL");
    const c23::EntropyKGateResult g6 = c23::evaluate_entropy_k_gate(0.5, 32, 0.00008, 0.001, 0.002, 0.10, false);
    CHECK(std::string(g6.verdict) == c23::kVerdictKill && g6.reason == "TRUNCATION_WITHOUT_TAIL_BUCKET", "c23 pin truncation KILL");
    expect_error([&] { (void)c23::evaluate_entropy_k_gate(3.0, 32, 0.016, 0.025); }, "InvalidInputError", "", "c23_pin_rel_trunc_mandatory", 0);
}

static void test_c23_decomp(const JVal& root) {
    int idx = -1;
    for (const JVal& row : root.at("c23_decomp_cases").arr) {
        ++idx; ++g_rows;
        const double spill = row.get_num_special("spill");
        const double launch = row.get_num_special("launch");
        const double kv = row.get_num_special("kv");
        const double step = row.get_num_special("step");
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c23::StepDecompositionResult res{};
            try { res = c23::decompose_spilled_step(spill, launch, kv, step); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 decomp should not throw");
            if (threw) continue;
            CHECK_NEAR(res.t_nonrouted_ms, row.get_num("t_nonrouted_ms"), "c23 decomp nonrouted");
            CHECK_NEAR(res.t_moe_ms, row.get_num("t_moe_ms"), "c23 decomp moe");
            CHECK_NEAR(res.t_compute_ms, row.get_num("t_compute_ms"), "c23 decomp compute");
            CHECK_NEAR(res.agg_tok_s, row.get_num("agg_tok_s"), "c23 decomp agg");
        } else {
            expect_error([&] { (void)c23::decompose_spilled_step(spill, launch, kv, step); }, row.get_str("error_type"), "", "c23_decomp", idx);
        }
    }
    // Contract pins: 21.0 ms = 5.9133 + 2.1528 + 1.20 + spill + 3.50 + compute 2.2339 (agg0 190.48 tok/s).
    const c23::StepDecompositionResult d = c23::decompose_spilled_step(6.0);
    const double total = d.t_nonrouted_ms + d.t_moe_ms + d.kv_local_ms + d.t_spill_ms + d.t_launch_ms + d.t_compute_ms;
    CHECK(std::fabs(total - 21.0) < 1e-9, "c23 pin decomposition sums to 21.0");
    CHECK(std::fabs(d.t_compute_ms - 2.2339) < 1e-3, "c23 pin compute 2.2339");
    CHECK(std::fabs(d.agg_tok_s - 190.476) < 0.01, "c23 pin agg0 190.476");
    expect_error([&] { (void)c23::decompose_spilled_step(20.0); }, "InvalidInputError", "", "c23_pin_overspend", 0);
    expect_error([&] { (void)c23::decompose_spilled_step(-0.0); }, "InvalidInputError", "", "c23_pin_neg_zero", 0);
}

static void compare_lever(const c23::LeverResult& r, const JVal& j) {
    CHECK_STR(r.lever_id, j.get_str("lever_id"), "c23 lever id");
    CHECK_STR(r.name, j.get_str("name"), "c23 lever name");
    CHECK_STR(r.verdict, j.get_str("verdict"), "c23 lever verdict");
    CHECK_NEAR(r.gain_lo_pct, j.get_num("gain_lo_pct"), "c23 lever gain lo");
    CHECK_NEAR(r.gain_hi_pct, j.get_num("gain_hi_pct"), "c23 lever gain hi");
    CHECK_NEAR(r.rank_gain_pct, j.get_num("rank_gain_pct"), "c23 lever rank gain");
    CHECK_NEAR(r.vram_net_mib, j.get_num("vram_net_mib"), "c23 lever vram");
    CHECK(r.tvd_zero == j.get_bool("tvd_zero"), "c23 lever tvd");
    CHECK_STR(r.complexity, j.get_str("complexity"), "c23 lever complexity");
    CHECK_STR(r.reason, j.get_str("reason"), "c23 lever reason");
}

static void test_c23_levers(const JVal& root) {
    int idx = -1;
    for (const JVal& row : root.at("c23_lever_cases").arr) {
        ++idx; ++g_rows;
        const std::string kind = row.get_str("kind");
        auto run = [&]() -> c23::LeverResult {
            if (kind == "L1") {
                const double sp = row.get_num_special("x");
                if (row.has("spill_env") && !row.at("spill_env").is_null()) {
                    // Python: evaluate_l1_delta_kv(x, _spill_env=<tighter envelope>) -> x must stay within it.
                    return c23::evaluate_l1_delta_kv(sp, 0.70, row.get_num("spill_env"));
                }
                return c23::evaluate_l1_delta_kv(sp);
            }
            if (kind == "L1h") return c23::evaluate_l1_delta_kv(row.get_num("spill"), row.get_num_special("x"));
            return c23::evaluate_l3_launch_collapse(row.get_num_special("x"));
        };
        if (kind == "L2" || kind == "L4" || kind == "L5") {
            c23::LeverResult r{};
            if (kind == "L2") r = c23::evaluate_l2_cap8_topk6();
            else if (kind == "L4") r = c23::evaluate_l4_kfd_hygiene();
            else r = c23::evaluate_l5_adaptive_k();
            compare_lever(r, row);
            continue;
        }
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c23::LeverResult r{};
            try { r = run(); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 lever should not throw");
            if (!threw) compare_lever(r, row);
        } else {
            expect_error([&] { (void)run(); }, row.get_str("error_type"), "", "c23_lever", idx);
        }
    }
    // Contract pins.
    const c23::LeverResult l1 = c23::evaluate_l1_delta_kv(6.0);
    CHECK(std::string(l1.verdict) == c23::kVerdictCondGo && l1.tvd_zero && std::fabs(l1.vram_net_mib - (-60.375)) < 1e-9, "c23 pin L1 COND_GO TVD=0 -60.375 MiB");
    CHECK(std::fabs(l1.gain_lo_pct - 14.2857) < 1e-3 && std::fabs(l1.gain_hi_pct - 21.0366) < 1e-3, "c23 pin L1 +14.3..21.0 %");
    CHECK(c23::evaluate_l1_delta_kv(6.0, 0.99).rank_gain_pct == c23::evaluate_l1_delta_kv(6.0, 0.90).rank_gain_pct, "c23 pin L1 h cap at h_max");
    const c23::LeverResult l3 = c23::evaluate_l3_launch_collapse();
    CHECK(std::string(l3.verdict) == c23::kVerdictGo && l3.tvd_zero && std::fabs(l3.gain_lo_pct - 5.0) < 1e-9 && std::fabs(l3.gain_hi_pct - 11.6667) < 1e-3,
          "c23 pin L3 GO +5.0..11.7 %");
    const c23::LeverResult l2 = c23::evaluate_l2_cap8_topk6();
    CHECK(std::string(l2.verdict) == c23::kVerdictKill && !l2.tvd_zero && l2.gain_lo_pct > 0.5 && l2.gain_hi_pct < 1.1, "c23 pin L2 KILL TVD>0");
    const c23::LeverResult l5 = c23::evaluate_l5_adaptive_k();
    CHECK(std::string(l5.verdict) == c23::kVerdictCondGo && l5.gain_lo_pct == 0.02 && l5.gain_hi_pct == 14.83, "c23 pin L5 insurance +0.02 %");
    const c23::LeverResult l4 = c23::evaluate_l4_kfd_hygiene();
    CHECK(std::string(l4.verdict) == c23::kVerdictCondGo && l4.gain_lo_pct == 0.0 && l4.gain_hi_pct == 0.0, "c23 pin L4 0 % direct");
}

static void test_c23_rank(const JVal& root) {
    int idx = -1;
    for (const JVal& row : root.at("c23_rank_cases").arr) {
        ++idx; ++g_rows;
        const double spill = row.get_num_special("spill");
        const double h = row.has("h") ? row.get_num_special("h") : 0.70;
        const double phi = row.has("phi") ? row.get_num_special("phi") : 0.50;
        auto run = [&] { return c23::rank_wave140_levers(spill, h, phi); };
        if (row.get_str("outcome") == "ok") {
            bool threw = false;
            c23::LeverRankingResult r{};
            try { r = run(); } catch (const w::W140EException&) { threw = true; }
            CHECK(!threw, "c23 rank should not throw");
            if (threw) continue;
            CHECK_STR(r.top_lever, row.get_str("top_lever"), "c23 rank top lever");
            CHECK_EQ_I(r.ranking.size(), row.at("ranking").arr.size(), "c23 ranking size");
            for (size_t i = 0; i < r.ranking.size() && i < row.at("ranking").arr.size(); ++i) CHECK_STR(r.ranking[i], row.at("ranking").arr[i].str, "c23 ranking entry");
            CHECK_EQ_I(r.kill_levers.size(), row.at("kill_levers").arr.size(), "c23 kill size");
            for (size_t i = 0; i < r.kill_levers.size() && i < row.at("kill_levers").arr.size(); ++i) CHECK_STR(r.kill_levers[i], row.at("kill_levers").arr[i].str, "c23 kill entry");
            CHECK_NEAR(r.t_flip_ms, row.get_num("t_flip_ms"), "c23 rank t_flip");
            CHECK_NEAR(r.l1_gain_lo_pct, row.get_num("l1_gain_lo_pct"), "c23 rank l1 lo");
            CHECK_NEAR(r.l1_gain_hi_pct, row.get_num("l1_gain_hi_pct"), "c23 rank l1 hi");
            CHECK_NEAR(r.l3_gain_lo_pct, row.get_num("l3_gain_lo_pct"), "c23 rank l3 lo");
            CHECK_NEAR(r.l3_gain_hi_pct, row.get_num("l3_gain_hi_pct"), "c23 rank l3 hi");
            CHECK_NEAR(r.l1_h_max, row.get_num("l1_h_max"), "c23 rank l1 h max");
            CHECK_NEAR(r.l5_a_law, row.get_num("l5_a_law"), "c23 rank l5 a law");
            CHECK_NEAR(r.l4_cliff_lo_min, row.get_num("l4_cliff_lo_min"), "c23 rank l4 cliff lo");
            CHECK_NEAR(r.l4_cliff_hi_min, row.get_num("l4_cliff_hi_min"), "c23 rank l4 cliff hi");
            CHECK_EQ_I(r.levers.size(), row.at("entries").arr.size(), "c23 entries size");
            for (size_t i = 0; i < r.levers.size() && i < row.at("entries").arr.size(); ++i) {
                const JVal& e = row.at("entries").arr[i];
                CHECK_STR(r.levers[i].id, e.get_str("id"), "c23 entry id");
                CHECK_STR(r.levers[i].verdict, e.get_str("verdict"), "c23 entry verdict");
                CHECK_NEAR(r.levers[i].rank_gain_pct, e.get_num("rank_gain_pct"), "c23 entry rank gain");
                CHECK_NEAR(r.levers[i].gain_lo_pct, e.get_num("gain_lo_pct"), "c23 entry gain lo");
                CHECK_NEAR(r.levers[i].gain_hi_pct, e.get_num("gain_hi_pct"), "c23 entry gain hi");
            }
        } else {
            expect_error([&] { (void)run(); }, row.get_str("error_type"), "", "c23_rank", idx);
        }
    }
    // Contract pins: #1 = L1 iff T_spill >= 2.500 ms, else #1 = L3; L2 always killed.
    CHECK(std::string(c23::rank_wave140_levers(2.49).top_lever) == "L3", "c23 pin flip below -> L3");
    CHECK(std::string(c23::rank_wave140_levers(2.50).top_lever) == "L1", "c23 pin flip at -> L1");
    const c23::LeverRankingResult r6 = c23::rank_wave140_levers(6.00);
    CHECK(std::string(r6.top_lever) == "L1" && r6.t_flip_ms == 2.5, "c23 pin flip above -> L1, t_flip 2.5");
    CHECK(r6.kill_levers == std::vector<std::string>{"L2"}, "c23 pin L2 always killed");
    CHECK(r6.ranking == std::vector<std::string>({"L1", "L3", "L2", "L5", "L4"}), "c23 pin ranking order @6 ms");
}

// ---- C++ mirror of the Python self-test domain checks (names preserved) ----------------------
static void test_self_test_domain_mirror() {
    int pass = 0;
    int total = 0;
    auto chk = [&](bool ok) { ++total; if (ok) ++pass; else { std::fprintf(stderr, "FAIL: self-test domain mirror check %d\n", total); ++g_fail; } };
    // C21 (7 of 9; canary_scanner + frozen_tamper_evidence are Python-runtime hardening, N/A in C++)
    chk(c21::kDeltaThresholdOp == 0.063241159 && c21::kAuditRocAuc == 0.999974391 && c21::kAuditPrecisionAtR90 == 1.0
        && c21::kAuditRecallOp == 0.901875 && c21::kBareZeroCodeFpr == 0.479 && c21::kTopKReal == 10
        && c21::kQCrossover == 0.171840350 && c21::kPro7ElasticSlabMib == 8447.0 && c21::kAuditHeadroomLastkv2lMib == 7791.0
        && c21::kAuditHeadroom8lNopedsaMib == 5823.0);
    chk(std::string(c21::evaluate_draft_surprise_step(0.97, 0.15, 0.15, {c21::kDeltaThresholdOp, 3, 3, false}).state) == c21::kLoopCollapseAlert
        && std::string(c21::evaluate_draft_surprise_step(0.08, 3.2, 3.2, {c21::kDeltaThresholdOp, 3, 3, false}).state) == c21::kDriftHallucinationAlert
        && std::string(c21::evaluate_draft_surprise_step(0.35, 2.8, 2.8).state) == c21::kMathHighEntropySafe
        && std::string(c21::evaluate_draft_surprise_step(0.90, 0.45, 0.45).state) == c21::kNormal);
    {
        bool all_kill = true;
        for (double bad : {0.0, -1.0, 0.063241158}) {
            try { (void)c21::evaluate_draft_surprise_step(0.90, 0.45, 0.45, {bad, 0, 3, false}); all_kill = false; }
            catch (const w::W140EException& e) { if (e.code() != w::W140EError::DraftSurpriseKill) all_kill = false; }
        }
        chk(all_kill);
    }
    chk(c21::evaluate_draft_surprise_step(0.08, 3.2, 3.2, {c21::kDeltaThresholdOp, 2, 3, false}).pending);
    // Python self_test: evaluate_cap_topk(8, 6, 0.25) is the 3-positional (k_base, k_slot, q) form.
    chk(std::string(c21::evaluate_cap_topk3(8, 6, 0.25, false).decision) == c21::kCondGo
        && std::string(c21::evaluate_cap_topk3(8, 10, 0.25, false).decision) == c21::kKill
        && std::string(c21::evaluate_cap_topk3(8, 10, 0.25, false).reason) == c21::kIsotopkStragglerTaxKill
        && std::string(c21::evaluate_cap_topk3(8, 6, 0.10, false).reason) == c21::kBelowCrossoverKill);
    chk(c21::evaluate_4x256k_kv_budget(262144, 4, 656, 0.0, 0.0, c21::kPro7ElasticSlabMib, false).used_mib == 656.0
        && c23::kVerdictPass != nullptr && c21::evaluate_4x256k_kv_budget(262144, 4, 2624, 0.0, 0.0, c21::kPro7ElasticSlabMib, false).used_mib == 2624.0);
    // C23 ledger (17)
    {
        std::map<std::string, std::int64_t> t;
        for (size_t i = 0; i < c23::kWaveNames.size(); ++i) t[std::string(c23::kWaveNames[i])] = c23::kWaveTotalsPin[i];
        const std::map<std::string, bool> hp{{"w138", true}};
        const c23::WaveLedgerResult r = c23::verify_wave_ledger(t, &hp);
        chk(std::string(r.verdict) == c23::kVerdictGo);
        chk(r.grand_total == 3'442'861'919 && r.sixwave_subtotal == 2'908'635'963 && r.w138_total == 534'225'956);
        chk(std::string(c23::verify_wave_ledger(t, nullptr).verdict) == c23::kVerdictKill);
        const std::map<std::string, bool> hpf{{"w138", false}};
        chk(std::string(c23::verify_wave_ledger(t, &hpf).verdict) == c23::kVerdictKill);
        std::map<std::string, std::int64_t> bad = t; bad["w138"] = 534'225'957;
        chk(std::string(c23::verify_wave_ledger(bad, &hp).verdict) == c23::kVerdictKill);
        chk(c23::expert_bytes(4, 4) == 1'592'328 && c23::expert_bytes(4, 3) == 1'395'720 && c23::expert_bytes(3, 3) == 1'199'112);
        const c23::MallKBoundaryResult b62 = c23::evaluate_mall_k_boundary(62);
        chk(std::string(b62.verdict) == c23::kVerdictPass && b62.scope_bytes == 98'724'336);
        const c23::MallKBoundaryResult b63 = c23::evaluate_mall_k_boundary(63);
        chk(std::string(b63.verdict) == c23::kVerdictPass && b63.scope_bytes == 100'316'664 && b63.margin_bytes == 346'632 && b63.is_k_star_strict);
        const c23::MallKBoundaryResult b64 = c23::evaluate_mall_k_boundary(64);
        chk(std::string(b64.verdict) == c23::kVerdictKill && b64.scope_bytes == 101'908'992 && b64.margin_bytes == -1'245'696);
        chk(c23::compute_k_star_strict() == 63);
        chk(std::string(c23::evaluate_mall_k_boundary(64, c23::kModeMixedK57).verdict) == c23::kVerdictPass
            && c23::evaluate_mall_k_boundary(64, c23::kModeMixedK57).scope_bytes == 100'532'736);
    }
    // C23 parity (12)
    {
        const std::vector<std::int64_t> seven2(7, 2);
        const c23::HotpermParityResult r = c23::evaluate_w138_hotperm_parity(0.973498, seven2);
        chk(std::string(r.verdict) == c23::kVerdictGo && r.rank2_count == 7);
        chk(std::string(c23::evaluate_w138_hotperm_parity(0.9734, seven2).verdict) == c23::kVerdictGo);
        chk(std::string(c23::evaluate_w138_hotperm_parity(0.9733, seven2).verdict) == c23::kVerdictKill);
        chk(std::string(c23::evaluate_w138_hotperm_parity(0.973498, std::vector<std::int64_t>{2, 2, 2, 2, 2, 2, 3}).verdict) == c23::kVerdictKill);
        chk(std::string(c23::evaluate_loo_dominance(7, 7, 0).verdict) == c23::kVerdictGo);
        chk(std::string(c23::evaluate_loo_dominance(6, 7, 0).verdict) == c23::kVerdictKill);
        chk(std::string(c23::evaluate_loo_dominance(7, 7, 1).verdict) == c23::kVerdictKill);
        const c23::MapStabilityResult st = c23::evaluate_map_stability(0.907692, 0.960775, 136);
        chk(std::string(st.verdict) == c23::kVerdictGo && !st.fixed_point);
        chk(std::fabs(st.hamming_fraction - 136.0 / 28672.0) < 1e-15);
        chk(std::string(c23::evaluate_map_stability(0.90, 0.95, 0).verdict) == c23::kVerdictGo);
        chk(std::string(c23::evaluate_map_stability(0.8999, 0.95, 0).verdict) == c23::kVerdictKill);
        chk(c23::evaluate_map_stability(0.95, 0.96, 0).fixed_point);
    }
    // C23 two-pass (9)
    {
        const c23::TwoPassGateResult e1 = c23::evaluate_two_pass_gate(1);
        chk(std::string(e1.verdict) == c23::kVerdictKill && e1.speedup == 1.0);
        chk(e1.reason == "ONE_EPOCH_TWO_PASS_KILL");
        const c23::TwoPassGateResult e2 = c23::evaluate_two_pass_gate(2);
        chk(std::string(e2.verdict) == c23::kVerdictCondGo && e2.speedup == 8.0 / 7.0);
        chk(c23::evaluate_two_pass_gate(3).speedup == 1.2);
        chk(c23::two_pass_speedup(2) == 8.0 / 7.0);
        chk(c23::two_pass_speedup(3) == 1.2);
        chk(c23::two_pass_speedup(1e6) < 4.0 / 3.0);
        chk(std::string(c23::evaluate_two_pass_gate(2, 2.0).verdict) == c23::kVerdictKill);
        chk(c23::kEStarComputePin == 1.0);
    }
    // C23 storage (7)
    {
        const c23::StorageStreamingResult r = c23::evaluate_storage_streaming(256, 4, 2, 2);
        chk(r.bytes_per_token == 1538);
        chk(std::fabs(r.gb_spot - 222.38) < 0.01);
        chk(std::fabs(r.gb_od - 116.77) < 0.01);
        chk(std::fabs(r.required_mb_s - 10.68) < 0.01 && r.required_mb_s <= 10.7);
        chk(std::string(r.verdict) == c23::kVerdictGo && r.streaming_not_binding && r.capacity_bound);
        chk(c23::evaluate_storage_streaming(64, 2, 2, 2).bytes_per_token == 258);
        bool all_nb = true;
        for (std::int64_t k : {32, 64, 128, 256}) {
            for (auto& lay : std::vector<std::array<std::int64_t, 3>>{{2, 2, 2}, {4, 2, 2}, {2, 2, 4}, {4, 2, 4}}) {
                all_nb = all_nb && c23::evaluate_storage_streaming(k, lay[0], lay[1], lay[2]).streaming_not_binding;
            }
        }
        chk(all_nb);
    }
    // C23 entropy (14)
    {
        chk(c23::select_k_star(0.5) == std::optional<std::int64_t>(32));
        chk(c23::select_k_star(1.5) == std::optional<std::int64_t>(32));
        chk(c23::select_k_star(3.0, 0.02) == std::optional<std::int64_t>(1024));
        chk(c23::select_k_star(3.0, 0.10) == std::optional<std::int64_t>(64));
        chk(!c23::select_k_star(5.0).has_value());
        chk(!c23::select_k_star(6.0).has_value());
        const c23::EntropyKGateResult g = c23::evaluate_entropy_k_gate(3.0, 32, 0.016, 0.025, 0.675, 0.10, true);
        chk(std::string(g.verdict) == c23::kVerdictGo && g.min_bucket_cut == 27.0);
        chk(c23::evaluate_entropy_k_gate(3.0, 32, 0.016, 0.026, 0.675, 0.10, true).reason == "BUCKET_CUT_INSUFFICIENT");
        chk(c23::evaluate_entropy_k_gate(3.0, 32, 0.116, 0.025, 0.675, 0.10, true).reason == "TAIL_MASS_EXCEEDS_TAU");
        chk(std::string(c23::evaluate_entropy_k_gate(5.0, 1024, 0.108, 0.03, 1.068, 0.10, true).verdict) == c23::kVerdictKill);
        chk(std::string(c23::evaluate_entropy_k_gate(0.5, 32, 0.00008, 0.001, 0.002, 0.10, true).verdict) == c23::kVerdictGo);
        chk(c23::evaluate_entropy_k_gate(0.5, 32, 0.00008, 0.001, 0.002, 0.10, false).reason == "TRUNCATION_WITHOUT_TAIL_BUCKET");
        chk(std::string(c23::evaluate_entropy_k_gate(3.0, 1024, 0.0171, 0.02, 0.54, 0.02, true).verdict) == c23::kVerdictGo);
        chk(std::string(c23::evaluate_entropy_k_gate(3.0, 1024, 0.0171, 0.06, 1.62, 0.02, true).verdict) == c23::kVerdictKill);
    }
    // C23 decomp (6)
    {
        const c23::StepDecompositionResult d = c23::decompose_spilled_step(6.0);
        chk(std::fabs(d.t_nonrouted_ms + d.t_moe_ms + d.kv_local_ms + d.t_spill_ms + d.t_launch_ms + d.t_compute_ms - 21.0) < 1e-9);
        chk(std::fabs(d.t_nonrouted_ms - 5.9133) < 1e-3);
        chk(std::fabs(d.t_moe_ms - 2.1528) < 1e-3);
        chk(std::fabs(d.t_compute_ms - 2.2339) < 1e-3);
        chk(std::fabs(d.agg_tok_s - 190.476) < 0.01);
        bool rejected = false;
        try { (void)c23::decompose_spilled_step(20.0); } catch (const w::W140EException& e) { rejected = e.code() == w::W140EError::InvalidInput; }
        chk(rejected);
    }
    // C23 levers (15 of 17; the two digest-tamper checks are Python frozen-record hardening)
    {
        const c23::LeverResult l1 = c23::evaluate_l1_delta_kv(6.0);
        chk(std::string(l1.verdict) == c23::kVerdictCondGo && l1.tvd_zero);
        chk(std::fabs(l1.gain_lo_pct - 14.2857) < 1e-3 && std::fabs(l1.gain_hi_pct - 21.0366) < 1e-3);
        chk(std::fabs(l1.vram_net_mib - (-60.375)) < 1e-9);
        chk(c23::evaluate_l1_delta_kv(6.0, 0.99).rank_gain_pct == c23::evaluate_l1_delta_kv(6.0, 0.90).rank_gain_pct);
        const c23::LeverResult l3 = c23::evaluate_l3_launch_collapse();
        chk(std::string(l3.verdict) == c23::kVerdictGo && l3.tvd_zero);
        chk(std::fabs(l3.gain_lo_pct - 5.0) < 1e-9 && std::fabs(l3.gain_hi_pct - 11.6667) < 1e-3);
        const c23::LeverResult l2 = c23::evaluate_l2_cap8_topk6();
        chk(std::string(l2.verdict) == c23::kVerdictKill && !l2.tvd_zero);
        chk(l2.gain_lo_pct > 0.5 && l2.gain_lo_pct < l2.gain_hi_pct && l2.gain_hi_pct < 1.1);
        const c23::LeverResult l5 = c23::evaluate_l5_adaptive_k();
        chk(std::string(l5.verdict) == c23::kVerdictCondGo && l5.gain_lo_pct == 0.02);
        chk(std::fabs(15831.0 / 11980.0 - 1.0 - 0.321452420701) < 1e-9);
        const c23::LeverResult l4 = c23::evaluate_l4_kfd_hygiene();
        chk(std::string(l4.verdict) == c23::kVerdictCondGo && l4.gain_lo_pct == 0.0 && l4.gain_hi_pct == 0.0);
        chk(std::string(c23::rank_wave140_levers(2.49).top_lever) == "L3");
        chk(std::string(c23::rank_wave140_levers(2.50).top_lever) == "L1");
        const c23::LeverRankingResult r6 = c23::rank_wave140_levers(6.00);
        chk(std::string(r6.top_lever) == "L1" && r6.t_flip_ms == 2.5);
        chk(r6.kill_levers == std::vector<std::string>{"L2"} && r6.ranking == std::vector<std::string>({"L1", "L3", "L2", "L5", "L4"})
            && 88.0 < r6.l4_cliff_lo_min && r6.l4_cliff_lo_min < r6.l4_cliff_hi_min && r6.l4_cliff_hi_min < 118.0);
    }
    ++g_checks;
    std::printf("self-test domain mirror: %d/%d checks PASS\n", pass, total);
    CHECK_EQ_I(pass, total, "self-test domain mirror all pass");
}

// ---- settings registry uniqueness -----------------------------------------------------------
static void test_settings_registry(const std::string& settings_registry_path) {
    // Programmatic: exactly one spec named NEFON_W140_CONTRACTS_21_23_GUARDS, Bool, default "0".
    int count = 0;
    for (const auto& s : hf::settings::registry()) {
        if (std::string(s.name) == "NEFON_W140_CONTRACTS_21_23_GUARDS") {
            ++count;
            CHECK(s.type == hf::settings::Type::Bool, "settings spec type is Bool");
            CHECK_STR(std::string(s.default_value), "0", "settings spec default is \"0\"");
        }
    }
    CHECK_EQ_I(count, 1, "NEFON_W140_CONTRACTS_21_23_GUARDS appears exactly once in registry()");
    // Whole-registry duplicate scan (0 duplicates).
    {
        std::map<std::string, int> seen;
        int dups = 0;
        for (const auto& s : hf::settings::registry()) {
            if (++seen[std::string(s.name)] > 1) {
                ++dups;
                std::fprintf(stderr, "FAIL: duplicate settings key: %s\n", s.name);
            }
        }
        CHECK_EQ_I(dups, 0, "settings registry has 0 duplicate keys");
    }
    // Text: default-OFF mk_bool spelling present exactly once in the source file.
    const std::string src = read_file(settings_registry_path);
    const std::string key = "NEFON_W140_CONTRACTS_21_23_GUARDS";
    std::size_t pos = 0;
    int text_count = 0;
    while (true) {
        pos = src.find(key, pos);
        if (pos == std::string::npos) break;
        ++text_count;
        pos += key.size();
    }
    CHECK_EQ_I(text_count, 1, "settings registry key appears exactly once in source");
    CHECK(src.find("mk_bool(\"NEFON_W140_CONTRACTS_21_23_GUARDS\", \"0\"") != std::string::npos, "settings registry default is OFF (\"0\")");
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string json_path;
        if (argc >= 2) {
            json_path = argv[1];
        } else {
            json_path = "nefon/tests/w140_e_parity_vectors.json";
        }
        std::string settings_registry_path = "nefon/include/settings_registry.hpp";
        if (argc >= 3) {
            settings_registry_path = argv[2];
        }
        const std::string json = read_file(json_path);
        const JVal root = parse_json(json);

        // Meta identity: the vectors were generated from the contract-pinned modules.
        CHECK_STR(root.at("meta").get_str("c21_module"), "core_v8_draft_surprise_alarm_and_cap_topk.py", "meta c21 module");
        CHECK_STR(root.at("meta").get_str("c23_module"), "core_v8_7wave_344b_top63_and_w140_lever_gate.py", "meta c23 module");
        CHECK_STR(root.at("meta").get_str("c21_self_test_pin"), std::string(w::kPythonSelfTestSha256C21), "meta c21 self_test pin == header pin");
        CHECK_STR(root.at("meta").get_str("c23_self_test_pin"), std::string(w::kPythonSelfTestSha256C23), "meta c23 self_test pin == header pin");
        CHECK_STR(root.at("c21_self_test").get_str("digest_sha256"), std::string(w::kPythonSelfTestSha256C21), "c21 python self_test digest == pin");
        CHECK_STR(root.at("c23_self_test").get_str("audit_sha256"), std::string(w::kPythonSelfTestSha256C23), "c23 python self_test audit_sha256 == pin");
        CHECK(root.at("c23_self_test").get_bool("ok") && root.at("c23_self_test").get_i64("n_checks") == 104
              && root.at("c23_self_test").get_i64("n_pass") == 104, "c23 python self_test 104/104");
        CHECK(root.at("c21_self_test").get_bool("ok") && root.at("c21_self_test").get_i64("n_checks") == 9, "c21 python self_test 9/9");
        CHECK(root.at("meta").get_bool("torch_imported", true) == false && root.at("meta").get_bool("numpy_imported", true) == false,
              "python generator imported no torch/numpy (0 % GPU)");

        test_c21_constants(root);
        test_c21_delta_cases(root);
        test_c21_step_cases(root);
        test_c21_sequence_cases(root);
        test_c21_topk_cases(root);
        test_c21_kv_cases(root);

        test_c23_constants(root);
        test_c23_expert_bytes(root);
        test_c23_ledger(root);
        test_c23_mall(root);
        test_c23_kstar_strict(root);
        test_c23_parity_cases(root);
        test_c23_twopass(root);
        test_c23_storage(root);
        test_c23_kstar_select(root);
        test_c23_entropy(root);
        test_c23_decomp(root);
        test_c23_levers(root);
        test_c23_rank(root);
        test_self_test_domain_mirror();
        test_settings_registry(settings_registry_path);

        std::printf("W140-E CONTRACT_21 + CONTRACT_23 parity: %d case rows (%d python-type-only rows N/A in C++ static typing), %d checks, %d mismatches, %d FAIL\n",
                    g_rows, g_typed_only, g_checks, g_mismatch, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
}
