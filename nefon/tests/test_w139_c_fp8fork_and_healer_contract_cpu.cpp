// Wave-139-C / CONTRACT_17 + CONTRACT_18:
//   (A) GDP-H3 FP8 fork + mixed-rank DP + HotPerm cadence (C17 parity)
//   (B) W138-F 24h VRAM-drift self-healer policy + analytical bounds (C18 parity)
// CPU-only, 0% GPU. Pure C++20. Verifies C++20 implementation parity against deterministic
// Python reference vectors from BOTH contract modules via importlib.
#include "nemochonk_w139_c_fp8fork_and_healer_contract.hpp"
#include "settings_registry.hpp"
namespace w139c = hf::nemochonk::w139c;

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
        std::fprintf(stderr, "FAIL: %s got=%.17g expected=%.17g (eps=%.3g) (%s:%d)\n", (msg), _a, _b, (double)(eps), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

#define CHECK_STR(a,b,msg) do { \
    ++g_checks; \
    std::string _a = (a); std::string _b = (b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=\"%s\" expected=\"%s\" (%s:%d)\n", (msg), _a.c_str(), _b.c_str(), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

// ---- Minimal JSON parser (objects/arrays/strings/numbers/bool/null) --------------------------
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
                        // minimal: parse 4 hex digits, emit UTF-8 for BMP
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
        // number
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
    p.skip_ws();
    if (p.i != s.size()) {
        // allow trailing whitespace
    }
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

static void test_c17_constants(const JVal& root) {
    const JVal& c = root.at("c17_constants");
    CHECK_STR(std::string(w139c::kModuleVersionC17), c.get_str("module_version"), "c17 module_version");
    CHECK_EQ_U64(w139c::kMib, c.get_u64("mib"), "c17 mib");
    CHECK_EQ_U64(w139c::kGdpH3SnapshotBytes, c.get_u64("gdph3_snapshot_bytes"), "c17 snapshot bytes");
    CHECK_NEAR(w139c::kGdpH3SnapshotMib, c.get_num("gdph3_snapshot_mib"), 0.0, "c17 snapshot mib");
    CHECK_EQ_U64(w139c::kGdpH3FourForkBytes, c.get_u64("gdph3_four_fork_bytes"), "c17 four fork bytes");
    CHECK_NEAR(w139c::kGdpH3FourForkMib, c.get_num("gdph3_four_fork_mib"), 0.0, "c17 four fork mib");
    CHECK_NEAR(w139c::kKlMaxLimit, c.get_num("kl_max_limit"), 0.0, "c17 kl_max_limit");
    CHECK_NEAR(w139c::kKlStrictLimit, c.get_num("kl_strict_limit"), 0.0, "c17 kl_strict_limit");
    CHECK_EQ_U64(w139c::kBudgetBytes, c.get_u64("budget_bytes"), "c17 budget_bytes");
    CHECK_EQ_I(w139c::kBudget256, c.get_i64("budget_256"), "c17 budget_256");
    CHECK_EQ_I(w139c::kGdpCost256, c.get_i64("gdp_cost_256"), "c17 gdp_cost_256");
    CHECK_EQ_I(w139c::kDsaCost256, c.get_i64("dsa_cost_256"), "c17 dsa_cost_256");
    CHECK_EQ_U64(w139c::kUniformR4Top8Plus8Bytes, c.get_u64("uniform_r4_top8plus8_bytes"), "c17 uniform_r4_top8plus8");
    CHECK_EQ_U64(w139c::kAll40R4Bytes, c.get_u64("all40_r4_bytes"), "c17 all40_r4");
    CHECK_EQ_U64(w139c::kAll40R8Bytes, c.get_u64("all40_r8_bytes"), "c17 all40_r8");
    CHECK_EQ_I(w139c::kHRatioCrit, c.get_i64("h_ratio_crit"), "c17 h_ratio_crit");
    CHECK_NEAR(w139c::kDaySeconds, c.get_num("day_seconds"), 0.0, "c17 day_seconds");
    CHECK_NEAR(w139c::kHit0, c.get_num("hit0"), 0.0, "c17 hit0");
    CHECK_NEAR(w139c::kRebuildSeconds, c.get_num("rebuild_seconds"), 0.0, "c17 rebuild_seconds");
    CHECK_EQ_I(w139c::kHotpermHorizonDays, c.get_i64("hotperm_horizon_days"), "c17 horizon_days");
    CHECK_EQ_I(w139c::kTRebuildMin, c.get_i64("t_rebuild_min"), "c17 t_rebuild_min");
    CHECK_EQ_I(w139c::kTRebuildMax, c.get_i64("t_rebuild_max"), "c17 t_rebuild_max");

    // ranks
    const JVal& ranks = c.at("ranks");
    CHECK(ranks.is_arr() && ranks.arr.size() == 5, "c17 ranks size");
    for (size_t i = 0; i < ranks.arr.size(); ++i) {
        CHECK_EQ_I(w139c::kRanks[i], (int)ranks.arr[i].num, "c17 rank value");
    }

    // phases
    const JVal& phases = c.at("phases");
    CHECK(phases.is_arr() && phases.arr.size() == 4, "c17 phases size");
    for (size_t i = 0; i < phases.arr.size(); ++i) {
        const JVal& p = phases.arr[i];
        CHECK_NEAR(w139c::kPhases[i].start, p.arr[0].num, 0.0, "c17 phase start");
        CHECK_NEAR(w139c::kPhases[i].stop, p.arr[1].num, 0.0, "c17 phase stop");
        CHECK_NEAR(w139c::kPhases[i].multiplier, p.arr[2].num, 0.0, "c17 phase mult");
    }

    // per-format snapshot bytes/mib/kl
    const JVal& fsb = c.at("format_snapshot_bytes");
    const JVal& ffb = c.at("format_four_fork_bytes");
    const JVal& fsm = c.at("format_snapshot_mib");
    const JVal& ffm = c.at("format_mib");
    const JVal& klo = c.at("kl_max_observed");
    struct FRow { const char* name; w139c::Gdph3Format f; };
    const FRow rows[] = {
        {"FP32", w139c::Gdph3Format::FP32},
        {"BF16", w139c::Gdph3Format::BF16},
        {"INT8_PER_HEAD", w139c::Gdph3Format::INT8_PER_HEAD},
        {"FP8_E4M3", w139c::Gdph3Format::FP8_E4M3},
        {"INT4", w139c::Gdph3Format::INT4},
    };
    for (const auto& row : rows) {
        CHECK_EQ_U64(w139c::gdph3_snapshot_bytes(row.f), (unsigned long long)fsb.at(row.name).num, "c17 snapshot_bytes");
        CHECK_EQ_U64(w139c::gdph3_four_fork_bytes(row.f), (unsigned long long)ffb.at(row.name).num, "c17 four_fork_bytes");
        CHECK_NEAR(w139c::gdph3_snapshot_mib(row.f), fsm.at(row.name).num, 0.0, "c17 snapshot_mib");
        CHECK_NEAR(w139c::gdph3_four_fork_mib(row.f), ffm.at(row.name).num, 0.0, "c17 four_fork_mib");
        CHECK_NEAR(w139c::gdph3_kl_max_observed(row.f), klo.at(row.name).num, 0.0, "c17 kl observed");
    }
}

static void test_c17_quantization(const JVal& root) {
    const JVal& rows = root.at("c17_quantization");
    CHECK(rows.is_arr(), "c17_quantization is array");
    for (const auto& row : rows.arr) {
        const std::string fmt = row.get_str("format");
        const bool ok = row.get_bool("ok");
        if (fmt == "INT4") {
            CHECK(!ok, "c17 INT4 must be rejected (python)");
            CHECK_STR(row.get_str("error_type"), "Int4StateQuantForbiddenError", "c17 INT4 python error type");
            bool threw = false;
            w139c::W139CError code = w139c::W139CError::Ok;
            try {
                (void)w139c::quantization_gate("INT4");
            } catch (const w139c::W139CException& e) {
                threw = true;
                code = e.code();
            }
            CHECK(threw, "c17 INT4 C++ must throw");
            CHECK(code == w139c::W139CError::Int4StateQuantForbidden, "c17 INT4 C++ error code");
            continue;
        }
        if (fmt == "BAD") {
            CHECK(!ok, "c17 BAD must be rejected (python)");
            bool threw = false;
            w139c::W139CError code = w139c::W139CError::Ok;
            try {
                (void)w139c::quantization_gate("BAD");
            } catch (const w139c::W139CException& e) {
                threw = true;
                code = e.code();
            }
            CHECK(threw, "c17 BAD C++ must throw");
            CHECK(code == w139c::W139CError::InvalidInput, "c17 BAD C++ error code");
            continue;
        }
        if (fmt == "FP8_E4M3_KL_OVER") {
            CHECK(!ok, "c17 FP8 KL over must be rejected");
            bool threw = false;
            w139c::W139CError code = w139c::W139CError::Ok;
            try {
                (void)w139c::quantization_gate("FP8_E4M3", 0.01);
            } catch (const w139c::W139CException& e) {
                threw = true;
                code = e.code();
            }
            CHECK(threw, "c17 FP8 KL over C++ must throw");
            CHECK(code == w139c::W139CError::QuantizationGateError, "c17 FP8 KL over code");
            continue;
        }

        // normal/alias cases
        CHECK(ok, "c17 quantization row should be ok");
        const w139c::QuantizationDecision d = w139c::quantization_gate(fmt);
        if (row.has("canonical")) {
            CHECK_STR(d.format, row.get_str("canonical"), "c17 alias canonical");
        } else {
            CHECK_STR(d.format, row.get_str("format"), "c17 format name");
        }
        CHECK_STR(d.decision, row.get_str("decision"), "c17 decision");
        CHECK_EQ_U64(d.four_fork_bytes, row.get_u64("four_fork_bytes"), "c17 four_fork_bytes");
        CHECK_NEAR(d.kl_max, row.get_num("kl_max"), 0.0, "c17 kl_max");
        CHECK(d.strict_pass == row.get_bool("strict_pass"), "c17 strict_pass");
        CHECK(d.recommended == row.get_bool("recommended"), "c17 recommended");
        if (row.has("snapshot_bytes")) {
            CHECK_EQ_U64(d.snapshot_bytes, row.get_u64("snapshot_bytes"), "c17 snapshot_bytes");
            CHECK_NEAR(d.snapshot_mib, row.get_num("snapshot_mib"), 0.0, "c17 snapshot_mib");
            CHECK_NEAR(d.four_fork_mib, row.get_num("four_fork_mib"), 0.0, "c17 four_fork_mib");
            CHECK_NEAR(d.kl_limit, row.get_num("kl_limit"), 0.0, "c17 kl_limit");
        }
    }
}

static void test_c17_mixed_rank(const JVal& root) {
    const JVal& rows = root.at("c17_mixed_rank");
    CHECK(rows.is_arr() && rows.arr.size() == 4, "c17 mixed_rank has 4 rows");
    for (const auto& row : rows.arr) {
        const std::int64_t h = row.get_i64("h_ratio");
        const w139c::MixedRankResult r = w139c::solve_mixed_rank(h);
        CHECK_EQ_I(r.h_ratio, row.get_i64("h_ratio"), "mr h_ratio");
        CHECK_NEAR(r.mixed_recovery, row.get_num("mixed_recovery"), 1e-15, "mr mixed_recovery");
        CHECK_NEAR(r.uniform_r4_recovery, row.get_num("uniform_r4_recovery"), 1e-15, "mr uniform_r4_recovery");
        CHECK_NEAR(r.gain_pp, row.get_num("gain_pp"), 1e-12, "mr gain_pp");
        CHECK_EQ_U64(r.used_bytes, row.get_u64("used_bytes"), "mr used_bytes");
        CHECK_EQ_U64(r.budget_bytes, row.get_u64("budget_bytes"), "mr budget_bytes");
        CHECK_EQ_I(r.best_budget_256, row.get_i64("best_budget_256"), "mr best_budget_256");
        CHECK_STR(r.mixed_numerator, row.get_str("mixed_numerator"), "mr mixed_numerator");
        CHECK_STR(r.mixed_denominator, row.get_str("mixed_denominator"), "mr mixed_denominator");
        CHECK_STR(r.baseline_numerator, row.get_str("baseline_numerator"), "mr baseline_numerator");
        CHECK_STR(r.baseline_denominator, row.get_str("baseline_denominator"), "mr baseline_denominator");
        CHECK_STR(r.best_utility, row.get_str("best_utility"), "mr best_utility");

        const JVal& alloc = row.at("allocation");
        CHECK(alloc.is_arr() && alloc.arr.size() == 40, "mr allocation size");
        for (size_t i = 0; i < 40; ++i) {
            CHECK_EQ_I(r.allocation[i], (int)alloc.arr[i].num, "mr allocation element");
        }

        // structural sanity
        CHECK(r.used_bytes <= w139c::kBudgetBytes, "mr within byte cap");
        CHECK(w139c::certify_mixed_rank_result(r), "mr certify");
    }
}

static void test_c17_cadence(const JVal& root) {
    const JVal& rows = root.at("c17_cadence");
    CHECK(rows.is_arr() && rows.arr.size() == 12, "c17 cadence has 12 rows");
    for (const auto& row : rows.arr) {
        const double delta = row.get_num("delta_pp_per_day");
        const double slope = row.get_num("miss_rate_slope");
        const w139c::HotPermCadenceReport rep = w139c::optimize_hotperm_cadence(delta, slope);

        CHECK_NEAR(rep.delta_pp_per_day, row.get_num("delta_pp_per_day"), 0.0, "cad delta");
        CHECK_NEAR(rep.miss_rate_slope, row.get_num("miss_rate_slope"), 0.0, "cad slope");
        CHECK_EQ_I(rep.optimal_interval_days, row.get_i64("optimal_interval_days"), "cad optimal_interval_days");
        CHECK_NEAR(rep.optimal_total_s, row.get_num("optimal_total_s"), 1e-7, "cad optimal_total_s");
        CHECK_NEAR(rep.static_total_s, row.get_num("static_total_s"), 1e-7, "cad static_total_s");
        CHECK_NEAR(rep.nightly_total_s, row.get_num("nightly_total_s"), 1e-7, "cad nightly_total_s");
        CHECK_NEAR(rep.net_saved_vs_static_s, row.get_num("net_saved_vs_static_s"), 1e-7, "cad net_saved_vs_static_s");
        CHECK_NEAR(rep.nightly_net_saved_s, row.get_num("nightly_net_saved_s"), 1e-7, "cad nightly_net_saved_s");
        CHECK(rep.nightly_rejected == row.get_bool("nightly_rejected"), "cad nightly_rejected");

        const JVal& cands = row.at("candidates");
        CHECK(cands.is_arr() && cands.arr.size() == rep.candidates.size(), "cad candidates size");
        for (size_t i = 0; i < cands.arr.size() && i < rep.candidates.size(); ++i) {
            CHECK_EQ_I(rep.candidates[i].interval_days, cands.arr[i].get_i64("interval_days"), "cad cand interval");
            CHECK_NEAR(rep.candidates[i].total_s, cands.arr[i].get_num("total_s"), 1e-7, "cad cand total_s");
        }
        CHECK(w139c::certify_cadence_report(rep), "cad certify");
    }

    // self_test_digest is a string in python - verify it is stable by recomputing from the same module output.
    // We don't recompute the full python self_test SHA in C++, but we verify the digest string is present.
    const std::string dig = root.get_str("c17_self_test_digest");
    CHECK(dig.size() == 64, "c17 self_test_digest length");
}

static void test_c18_constants(const JVal& root) {
    const JVal& c = root.at("c18_constants");
    CHECK_NEAR(w139c::kOverheadCap, c.get_num("overhead_cap"), 0.0, "c18 overhead_cap");
    CHECK_NEAR(w139c::kMinFreeTriggerMib, c.get_num("min_free_trigger_mib"), 0.0, "c18 min_free_trigger_mib");
    CHECK_NEAR(w139c::kEmergencyFreeMib, c.get_num("emergency_free_mib"), 0.0, "c18 emergency_free_mib");
    CHECK_NEAR(w139c::kCooldownS, c.get_num("cooldown_s"), 0.0, "c18 cooldown_s");
    CHECK_NEAR(w139c::kMinIdleMsDefault, c.get_num("min_idle_ms_default"), 0.0, "c18 min_idle_ms_default");
    CHECK_NEAR(w139c::kOverheadCoefPinned, c.get_num("overhead_coef_pinned"), 0.0, "c18 overhead_coef_pinned");
    CHECK_EQ_I(w139c::kGlobalCapReference, c.get_i64("global_cap_reference"), "c18 global_cap_reference");
    CHECK_STR(std::string(w139c::kGlobalCapKillReason), c.get_str("global_cap_kill_reason"), "c18 global_cap_kill_reason");
    CHECK_NEAR(w139c::kDriftMibPerEvictDefault, c.get_num("drift_mib_per_evict_default"), 0.0, "c18 drift_mib_per_evict_default");
    CHECK_NEAR(w139c::kSecondsPerEvictDefault, c.get_num("seconds_per_evict_default"), 0.0, "c18 seconds_per_evict_default");

    const JVal& states = c.at("vram_states");
    CHECK(states.is_arr() && states.arr.size() == w139c::kVramStates.size(), "c18 states size");
    for (size_t i = 0; i < w139c::kVramStates.size(); ++i) {
        CHECK_STR(std::string(w139c::kVramStates[i]), states.arr[i].str, "c18 state");
    }
    const JVal& actions = c.at("vram_actions");
    CHECK(actions.is_arr() && actions.arr.size() == w139c::kVramActions.size(), "c18 actions size");
    for (size_t i = 0; i < w139c::kVramActions.size(); ++i) {
        CHECK_STR(std::string(w139c::kVramActions[i]), actions.arr[i].str, "c18 action");
    }
}

static w139c::VramMitigationConfig cfg_from_json(const JVal& j) {
    w139c::VramMitigationConfig c;
    if (j.has("c_reset_s")) { c.c_reset_s = j.get_num("c_reset_s"); c.has_c_reset_s = true; }
    if (j.has("f_clean_mib")) { c.f_clean_mib = j.get_num("f_clean_mib"); c.has_f_clean_mib = true; }
    if (j.has("f_floor_mib")) { c.f_floor_mib = j.get_num("f_floor_mib"); c.has_f_floor_mib = true; }
    if (j.has("overhead_cap")) c.overhead_cap = j.get_num("overhead_cap");
    if (j.has("min_free_trigger_mib")) c.min_free_trigger_mib = j.get_num("min_free_trigger_mib");
    if (j.has("emergency_free_mib")) c.emergency_free_mib = j.get_num("emergency_free_mib");
    if (j.has("cooldown_s")) c.cooldown_s = j.get_num("cooldown_s");
    if (j.has("min_idle_ms")) c.min_idle_ms = j.get_num("min_idle_ms");
    if (j.has("b4_spill_graph_global_cap")) c.b4_spill_graph_global_cap = j.get_i64("b4_spill_graph_global_cap");
    if (j.has("graph_mem_trim_enabled")) c.graph_mem_trim_enabled = j.get_bool("graph_mem_trim_enabled");
    return c;
}

static w139c::VramMitigationTelemetry tel_from_json(const JVal& j) {
    w139c::VramMitigationTelemetry t;
    if (j.has("free_mib")) { t.free_mib = j.get_num("free_mib"); t.has_free_mib = true; }
    if (j.has("evictions_since_reset")) { t.evictions_since_reset = j.get_i64("evictions_since_reset"); t.has_evictions_since_reset = true; }
    if (j.has("active_decode_slots")) { t.active_decode_slots = j.get_i64("active_decode_slots"); t.has_active_decode_slots = true; }
    if (j.has("idle_gap_ms")) { t.idle_gap_ms = j.get_num("idle_gap_ms"); t.has_idle_gap_ms = true; }
    if (j.has("cooldown_remaining_s")) t.cooldown_remaining_s = j.get_num("cooldown_remaining_s");
    if (j.has("live_graphs")) t.live_graphs = j.get_i64("live_graphs");
    if (j.has("gtt_mib")) t.gtt_mib = j.get_num("gtt_mib");
    if (j.has("drift_mib_per_evict")) t.drift_mib_per_evict = j.get_num("drift_mib_per_evict");
    if (j.has("seconds_per_evict")) t.seconds_per_evict = j.get_num("seconds_per_evict");
    return t;
}

static void check_report(const w139c::MitigationPolicyReport& r, const JVal& e, const char* name) {
    (void)name;
    CHECK_STR(r.state, e.get_str("state"), "pol state");
    CHECK_STR(r.action, e.get_str("action"), "pol action");
    CHECK_STR(r.verdict, e.get_str("verdict"), "pol verdict");
    // reasons
    const JVal& reasons = e.at("reasons");
    CHECK(reasons.is_arr(), "pol reasons array");
    CHECK_EQ_I((long long)r.reasons.size(), (long long)reasons.arr.size(), "pol reasons size");
    for (size_t i = 0; i < r.reasons.size() && i < reasons.arr.size(); ++i) {
        CHECK_STR(r.reasons[i], reasons.arr[i].str, "pol reason");
    }
    CHECK_NEAR(r.free_mib, e.get_num("free_mib"), 0.0, "pol free_mib");
    CHECK_EQ_I(r.evictions_since_reset, e.get_i64("evictions_since_reset"), "pol evictions_since_reset");
    CHECK_EQ_I(r.active_decode_slots, e.get_i64("active_decode_slots"), "pol active_decode_slots");
    CHECK_NEAR(r.idle_gap_ms, e.get_num("idle_gap_ms"), 0.0, "pol idle_gap_ms");
    CHECK_NEAR(r.min_idle_ms, e.get_num("min_idle_ms"), 0.0, "pol min_idle_ms");
    CHECK_NEAR(r.cooldown_remaining_s, e.get_num("cooldown_remaining_s"), 0.0, "pol cooldown_remaining_s");
    CHECK_NEAR(r.cooldown_s, e.get_num("cooldown_s"), 0.0, "pol cooldown_s");
    CHECK(r.trim_enabled == e.get_bool("trim_enabled"), "pol trim_enabled");
    CHECK_NEAR(r.c_reset_s, e.get_num("c_reset_s"), 0.0, "pol c_reset_s");
    CHECK_NEAR(r.f_clean_mib, e.get_num("f_clean_mib"), 0.0, "pol f_clean_mib");
    CHECK_NEAR(r.f_floor_mib, e.get_num("f_floor_mib"), 0.0, "pol f_floor_mib");
    CHECK_NEAR(r.overhead_cap, e.get_num("overhead_cap"), 0.0, "pol overhead_cap");
    CHECK_NEAR(r.min_free_trigger_mib, e.get_num("min_free_trigger_mib"), 0.0, "pol min_free_trigger_mib");
    CHECK_NEAR(r.emergency_free_mib, e.get_num("emergency_free_mib"), 0.0, "pol emergency_free_mib");
    CHECK_NEAR(r.drift_mib_per_evict, e.get_num("drift_mib_per_evict"), 0.0, "pol drift_mib_per_evict");
    CHECK_NEAR(r.seconds_per_evict, e.get_num("seconds_per_evict"), 0.0, "pol seconds_per_evict");
    CHECK(r.idle_safe == e.get_bool("idle_safe"), "pol idle_safe");
    CHECK(r.reset_due == e.get_bool("reset_due"), "pol reset_due");
    CHECK_EQ_I(r.n_star_evictions, e.get_i64("n_star_evictions"), "pol n_star_evictions");
    CHECK_NEAR(r.t_period_s, e.get_num("t_period_s"), 1e-9, "pol t_period_s");
    CHECK_NEAR(r.overhead_frac, e.get_num("overhead_frac"), 1e-15, "pol overhead_frac");
    CHECK_NEAR(r.overhead_compact_rhs, e.get_num("overhead_compact_rhs"), 1e-12, "pol overhead_compact_rhs");
    CHECK(r.overhead_compact_ok == e.get_bool("overhead_compact_ok"), "pol overhead_compact_ok");
    CHECK(r.overhead_exact_ok == e.get_bool("overhead_exact_ok"), "pol overhead_exact_ok");
    CHECK(r.overhead_feasible == e.get_bool("overhead_feasible"), "pol overhead_feasible");
    CHECK_EQ_I(r.global_cap_reference, e.get_i64("global_cap_reference"), "pol global_cap_reference");
    // global_cap_requested can be null
    if (e.get("global_cap_requested") == nullptr || e.get("global_cap_requested")->is_null()) {
        CHECK(!r.global_cap_requested.has_value(), "pol global_cap_requested null");
    } else {
        CHECK(r.global_cap_requested.has_value(), "pol global_cap_requested present");
        if (r.global_cap_requested.has_value()) {
            CHECK_EQ_I(*r.global_cap_requested, e.get_i64("global_cap_requested"), "pol global_cap_requested value");
        }
    }
    CHECK(r.global_cap_reduction == e.get_bool("global_cap_reduction"), "pol global_cap_reduction");
    CHECK_NEAR(r.cap_delay_factor, e.get_num("cap_delay_factor"), 1e-12, "pol cap_delay_factor");
    CHECK_NEAR(r.cap_capacity_tax_pct, e.get_num("cap_capacity_tax_pct"), 1e-9, "pol cap_capacity_tax_pct");
    CHECK(r.zero_mid_decode_stall_ok == e.get_bool("zero_mid_decode_stall_ok"), "pol zero_mid_decode_stall_ok");
    CHECK_STR(r.audit_sha256, e.get_str("audit_sha256"), "pol audit_sha256");
}

static void test_c18_policy_cases(const JVal& root) {
    const JVal& cases = root.at("c18_policy_cases");
    CHECK(cases.is_arr(), "c18_policy_cases is array");
    for (const auto& tc : cases.arr) {
        const std::string name = tc.get_str("name");
        const w139c::VramMitigationConfig cfg = cfg_from_json(tc.at("config"));
        const w139c::VramMitigationTelemetry tel = tel_from_json(tc.at("telemetry"));
        const w139c::MitigationPolicyReport r = w139c::evaluate_vram_mitigation_policy(cfg, tel);
        check_report(r, tc.at("report"), name.c_str());
        // extra sanity
        CHECK(r.audit_sha256.size() == 64, "pol audit sha256 length");
    }
}

static void test_c18_error_cases(const JVal& root) {
    const JVal& cases = root.at("c18_error_cases");
    CHECK(cases.is_arr(), "c18_error_cases is array");
    for (const auto& tc : cases.arr) {
        const std::string name = tc.get_str("name");
        const bool py_ok = tc.get_bool("ok");
        CHECK(!py_ok, "c18 error case must be error in python");
        const w139c::VramMitigationConfig cfg = cfg_from_json(tc.at("config"));
        const w139c::VramMitigationTelemetry tel = tel_from_json(tc.at("telemetry"));
        bool threw = false;
        try {
            (void)w139c::evaluate_vram_mitigation_policy(cfg, tel);
        } catch (const w139c::W139CException&) {
            threw = true;
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, ("c18 error case must throw: " + name).c_str());
    }
}

static void test_c18_analytical_bounds(const JVal& root) {
    const JVal& b = root.at("c18_analytical_bounds");
    CHECK_NEAR(w139c::kEtaTrimGate, b.get_num("eta_trim_gate"), 0.0, "eta_trim_gate");
    CHECK_NEAR(w139c::kEtaTrimGate, 0.853, 0.0, "eta_trim_gate == 0.853");
    CHECK(w139c::kEtaTrimGate >= 0.853, "eta_trim >= 85.3% (gate)");
    CHECK_NEAR(w139c::kEtaTrimMinPct, b.get_num("eta_trim_min_pct"), 0.0, "eta_trim_min_pct");
    CHECK_NEAR(w139c::kREvictDefault, b.get_num("r_evict_default"), 0.0, "r_evict_default");
    CHECK_NEAR(w139c::kREvictDefault, 4.0, 0.0, "r_evict == 4x");
    CHECK_NEAR(w139c::kREvictConservative, b.get_num("r_evict_conservative"), 0.0, "r_evict_conservative");
    CHECK_NEAR(w139c::kFCleanMib, b.get_num("f_clean_mib"), 0.0, "f_clean_mib");
    CHECK_NEAR(w139c::kDriftMibPerMin, b.get_num("drift_mib_per_min"), 0.0, "drift_mib_per_min");
    CHECK_NEAR(w139c::kHorizonMin, b.get_num("horizon_min"), 0.0, "horizon_min");
    CHECK_NEAR(w139c::kTrimOverheadGate, b.get_num("trim_overhead_gate"), 0.0, "trim_overhead_gate");
    CHECK_NEAR(w139c::kEvictPerMin, b.get_num("evict_per_min"), 0.0, "evict_per_min");
    CHECK_NEAR(w139c::kKibPerEvict, b.get_num("kib_per_evict"), 0.0, "kib_per_evict");

    // Cliff horizon: R_evict = 4x cliff horizon 212 min (211.825... min exact)
    const double cliff_no_trim = w139c::cliff_horizon_min(w139c::kFCleanMib, w139c::kDriftMibPerMin, 1.0);
    const double cliff_4x = w139c::cliff_horizon_min(w139c::kFCleanMib, w139c::kDriftMibPerMin, w139c::kREvictDefault);
    CHECK_NEAR(cliff_no_trim, b.get_num("cliff_no_trim_min"), 1e-9, "cliff_no_trim_min");
    CHECK_NEAR(cliff_4x, b.get_num("cliff_4x_min"), 1e-9, "cliff_4x_min");
    CHECK_NEAR(cliff_4x, w139c::cliff_horizon_min_default_4x(), 0.0, "cliff_4x helper");
    // "212 min" bound (rounded name): exact is 211.825...
    CHECK(cliff_4x > 211.8 && cliff_4x < 212.0, "cliff_4x is ~212 min (211.825...)");
    CHECK_EQ_I((long long)std::llround(cliff_4x), (long long)b.get_i64("cliff_4x_rounded_min"), "cliff_4x rounds to 212 min");

    // eta_trim required (24h)
    const double eta_req = w139c::eta_trim_required_24h(w139c::kFCleanMib, w139c::kDriftMibPerMin, w139c::kHorizonMin, w139c::kREvictDefault);
    CHECK_NEAR(eta_req, b.get_num("cliff_4x_min") != 0.0 ? (1.0 - w139c::kFCleanMib / ((w139c::kDriftMibPerMin / w139c::kREvictDefault) * w139c::kHorizonMin)) : 0.0, 1e-12, "eta_trim_required formula");
    // eta_trim gate must be >= required
    CHECK(w139c::kEtaTrimGate >= 0.852 && w139c::kEtaTrimGate <= 0.854, "eta_trim_gate in [85.2%,85.4%]");
    CHECK(w139c::kEtaTrimGate >= eta_req - 1e-12, "eta_trim_gate >= eta_trim_required");

    // spot_faulttree cliff gate reference
    const JVal& cg = root.at("c18_cliff_gate_ref");
    CHECK_STR(cg.get_str("verdict"), "COND_GO", "cliff gate verdict");
    CHECK_STR(cg.get_str("reason"), "W138_COND_GO_PENDING_24H_HARDWARE_SOAK_N76_INV16", "cliff gate reason");
    CHECK_NEAR(cg.get_num("cliff_min_no_trim"), cliff_4x, 1e-9, "cliff gate cliff_min_no_trim matches 4x");
    CHECK_NEAR(cg.get_num("eta_trim_required"), eta_req, 1e-9, "cliff gate eta_trim_required");
    CHECK(cg.get_bool("gates_passed") == true, "cliff gate gates_passed");
    CHECK_NEAR(cg.get_num("overhead_fraction"), 0.01 / (60.0 * 5.0), 1e-12, "cliff gate overhead fraction (c_trim_s=0.010, interval=5min default)");
}

static std::string g_settings_registry_path = "nefon/include/settings_registry.hpp";

static void test_settings_registry_uniqueness() {
    // Verify NEFON_W139_FP8_FORK_AND_HEALER_CONTRACTS appears exactly once.
    const std::string src = read_file(g_settings_registry_path);
    const std::string key = "NEFON_W139_FP8_FORK_AND_HEALER_CONTRACTS";
    std::size_t pos = 0;
    int count = 0;
    while (true) {
        pos = src.find(key, pos);
        if (pos == std::string::npos) break;
        ++count;
        pos += key.size();
    }
    CHECK_EQ_I(count, 1, "settings registry key appears exactly once");

    // Also verify default is "0" (default OFF) by finding the entry.
    // Look for mk_bool("NEFON_W139_FP8_FORK_AND_HEALER_CONTRACTS", "0",
    const std::string needle = "mk_bool(\"NEFON_W139_FP8_FORK_AND_HEALER_CONTRACTS\", \"0\"";
    CHECK(src.find(needle) != std::string::npos, "settings registry default is OFF (\"0\")");
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string json_path;
        if (argc >= 2) {
            json_path = argv[1];
        } else {
            json_path = "/tmp/w139c_parity/vectors.json";
        }
        if (argc >= 3) {
            g_settings_registry_path = argv[2];
        }
        const std::string json = read_file(json_path);
        const JVal root = parse_json(json);

        test_c17_constants(root);
        test_c17_quantization(root);
        test_c17_mixed_rank(root);
        test_c17_cadence(root);
        test_c18_constants(root);
        test_c18_policy_cases(root);
        test_c18_error_cases(root);
        test_c18_analytical_bounds(root);
        test_settings_registry_uniqueness();

        std::printf("W139-C FP8 fork + VRAM drift self-healer contract parity: %d checks, %d FAIL\n",
                    g_checks, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
}
