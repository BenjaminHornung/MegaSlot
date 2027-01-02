// Wave-139-B / CONTRACT_16: Same-Prefix KV-Dedup + DFlash + W137 Hard Guards.
// CPU-only, 0% GPU. Pure C++20. Verifies C++20 implementation parity against deterministic
// Python reference vectors (core_v8_sameprefix_kvdedup_dflash_and_w137_guards.py).
#include "nemochonk_w139_b_sameprefix_dflash_guards.hpp"
#include "settings_registry.hpp"
namespace nemochonk = hf::nemochonk;

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
    const long long _a = static_cast<long long>(a); \
    const long long _b = static_cast<long long>(b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL: %s got=%lld expected=%lld (%s:%d)\n", (msg), _a, _b, __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

#define CHECK_EQ_U64(a,b,msg) do { \
    ++g_checks; \
    const unsigned long long _a = static_cast<unsigned long long>(a); \
    const unsigned long long _b = static_cast<unsigned long long>(b); \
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
    const double _a = static_cast<double>(a); \
    const double _b = static_cast<double>(b); \
    if (!nearly_equal(_a,_b,(eps))) { \
        std::fprintf(stderr, "FAIL: %s got=%.17g expected=%.17g (eps=%.3g) (%s:%d)\n", (msg), _a, _b, static_cast<double>(eps), __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

// ---- Minimal JSON parser (Clang-strict: parallel key/val vectors, no pair) -------------------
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
        for (std::size_t i = 0; i < obj_keys.size(); ++i) {
            if (obj_keys[i] == k) return &obj_vals[i];
        }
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
    std::int64_t get_i64(const std::string& k, std::int64_t def = 0) const {
        const JVal* v = get(k); if (!v || !v->is_num()) return def; return static_cast<std::int64_t>(v->num);
    }
    std::uint64_t get_u64(const std::string& k, std::uint64_t def = 0) const {
        const JVal* v = get(k); if (!v || !v->is_num()) return def; return static_cast<std::uint64_t>(v->num);
    }
    bool get_bool(const std::string& k, bool def = false) const {
        const JVal* v = get(k); if (!v || !v->is_bool()) return def; return v->b;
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

    static void append_utf8(std::string& out, unsigned code) {
        if (code <= 0x7Fu) {
            out.push_back(static_cast<char>(code));
        } else if (code <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | ((code >> 6) & 0x1Fu)));
            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
        } else if (code <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | ((code >> 12) & 0x0Fu)));
            out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | ((code >> 18) & 0x07u)));
            out.push_back(static_cast<char>(0x80u | ((code >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
        }
    }

    unsigned parse_hex4() {
        if (i + 4 > s.size()) fail("bad unicode escape");
        unsigned v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i++];
            unsigned d = 0;
            if (c >= '0' && c <= '9') d = static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<unsigned>(c - 'A' + 10);
            else fail("bad hex in unicode escape");
            v = (v << 4) | d;
        }
        return v;
    }

    std::string parse_string() {
        skip_ws();
        if (i >= s.size() || s[i] != '"') fail("expected string");
        ++i;
        std::string out;
        while (i < s.size()) {
            const char c = s[i++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) fail("control char in string");
            if (c != '\\') { out.push_back(c); continue; }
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
                    unsigned code = parse_hex4();
                    if (code >= 0xD800u && code <= 0xDBFFu) {
                        if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u') fail("bad surrogate pair");
                        i += 2;
                        const unsigned lo = parse_hex4();
                        if (lo < 0xDC00u || lo > 0xDFFFu) fail("bad low surrogate");
                        code = 0x10000u + (((code - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else if (code >= 0xDC00u && code <= 0xDFFFu) {
                        fail("unexpected low surrogate");
                    }
                    append_utf8(out, code);
                    break;
                }
                default: fail("bad escape");
            }
        }
        fail("unterminated string");
    }

    JVal parse_number() {
        skip_ws();
        const std::size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        bool saw_digit = false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') { saw_digit = true; ++i; }
        if (i < s.size() && s[i] == '.') {
            ++i;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') { saw_digit = true; ++i; }
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            bool exp_digit = false;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') { exp_digit = true; ++i; }
            if (!exp_digit) fail("bad exponent");
        }
        if (!saw_digit) fail("bad number");
        const std::string tok = s.substr(start, i - start);
        char* end = nullptr;
        const double v = std::strtod(tok.c_str(), &end);
        if (!end || *end != '\0') fail("bad number parse");
        JVal out; out.type = JVal::NUM; out.num = v; return out;
    }

    JVal parse_value() {
        skip_ws();
        if (i >= s.size()) fail("unexpected eof");
        const char c = s[i];
        if (c == '"') { JVal v; v.type = JVal::STR; v.str = parse_string(); return v; }
        if (c == '{') {
            ++i;
            JVal obj; obj.type = JVal::OBJ;
            skip_ws();
            if (consume('}')) return obj;
            while (true) {
                skip_ws();
                const std::string key = parse_string();
                skip_ws();
                if (!consume(':')) fail("expected ':'");
                JVal val = parse_value();
                obj.obj_keys.push_back(key);
                obj.obj_vals.push_back(std::move(val));
                skip_ws();
                if (consume('}')) break;
                if (!consume(',')) fail("expected ',' or '}'");
            }
            return obj;
        }
        if (c == '[') {
            ++i;
            JVal arr; arr.type = JVal::ARR;
            skip_ws();
            if (consume(']')) return arr;
            while (true) {
                arr.arr.push_back(parse_value());
                skip_ws();
                if (consume(']')) break;
                if (!consume(',')) fail("expected ',' or ']'");
            }
            return arr;
        }
        if (c == 't' && s.compare(i, 4, "true") == 0) { i += 4; JVal v; v.type = JVal::BOOL; v.b = true; return v; }
        if (c == 'f' && s.compare(i, 5, "false") == 0) { i += 5; JVal v; v.type = JVal::BOOL; v.b = false; return v; }
        if (c == 'n' && s.compare(i, 4, "null") == 0) { i += 4; JVal v; v.type = JVal::NUL; return v; }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        fail("unexpected token");
    }
};

static JVal parse_json(const std::string& s) {
    JParser p(s);
    JVal v = p.parse_value();
    p.skip_ws();
    if (p.i != s.size()) p.fail("trailing content");
    return v;
}

static const char* kParityJson = R"JSON(
{
  "constants": {
    "ALPHA_CRIT_GEOM": 0.7431330022,
    "ALPHA_CRIT_GEOM_EXACT": 0.7431330021981821,
    "ALPHA_CRIT_LINEAR": 0.7681468683,
    "ALPHA_CRIT_LINEAR_EXACT": 0.7681468682886933,
    "B": 4,
    "BASELINE_AGG_TOK_S": 188.8,
    "DFLASH_PCIE_MS": 0.15,
    "DFLASH_PRO7_GIB": 0.62,
    "DFLASH_STEP_MS": 1.02,
    "DFLASH_TD_MS": 1.17,
    "DFLASH_XTX_DELTA_BYTES": 0,
    "DUPLICATE_FRACTIONS": [
      0.15,
      0.25,
      0.35
    ],
    "EXL3_UPGRADE_DELTA_BYTES": 196608,
    "EXL3_UPGRADE_DELTA_KIB": 192,
    "GLOBAL_CAP": 64,
    "K": 3,
    "K_MAX_DRAFT": 4,
    "LASTKV2L_BYTES_PER_TOKEN": 656,
    "LASTKV2L_FULL_MIB": 656.0,
    "LASTKV8L_BYTES_PER_TOKEN": 2624,
    "LASTKV8L_FULL_MIB": 2624.0,
    "MIB": 1048576,
    "MP_WHITE_PHI_8": 0.0208,
    "M_CAP": 12,
    "SESSION_TOKENS_4X256K": 1048576,
    "SVD_PHI_CRIT": 0.5,
    "SVD_UPGRADE_HIT_WEIGHTED_WIN": 13.0,
    "SVD_UPGRADE_PER_BYTE_WIN": 9.5,
    "TARGET_LIFT_PCT": 10.0,
    "T_SYNC_BREAK_EVEN_MS_N4": 2.1296,
    "T_SYNC_BREAK_EVEN_MS_N4_EXACT": 2.129605000664981
  },
  "dflash": {
    "gate_kill_072": {
      "alpha_dflash": 0.72,
      "decision": "KILL",
      "live_verified": false,
      "model": {
        "alpha_crit_geometric": 0.7431330022,
        "alpha_crit_linear": 0.7681468683,
        "alpha_dflash": 0.72,
        "geometric_agg_tok_s": 204.1754139498336,
        "geometric_lift_pct": 8.14375738868305,
        "linear_agg_tok_s": 201.24534564178535,
        "linear_lift_pct": 6.591814428911724,
        "passes_gate": false,
        "target_lift_pct": 10.0
      },
      "not_run": "live Wave-135 GPU agg tok/s, real acceptance and DFlash kernel",
      "passes_gate": false,
      "reason_codes": [
        "alpha_below_critical",
        "lift_below_target"
      ],
      "simulation_decision": "KILL",
      "verdict": "KILL"
    },
    "gate_kill_074": {
      "alpha_dflash": 0.74,
      "decision": "KILL",
      "live_verified": false,
      "model": {
        "alpha_crit_geometric": 0.7431330022,
        "alpha_crit_linear": 0.7681468683,
        "alpha_dflash": 0.74,
        "geometric_agg_tok_s": 207.19788571433415,
        "geometric_lift_pct": 9.744642857168495,
        "linear_agg_tok_s": 203.9182731184519,
        "linear_lift_pct": 8.007559914434271,
        "passes_gate": false,
        "target_lift_pct": 10.0
      },
      "not_run": "live Wave-135 GPU agg tok/s, real acceptance and DFlash kernel",
      "passes_gate": false,
      "reason_codes": [
        "alpha_below_critical",
        "lift_below_target"
      ],
      "simulation_decision": "KILL",
      "verdict": "KILL"
    },
    "gate_live_078": {
      "alpha_dflash": 0.78,
      "decision": "GO",
      "live_verified": true,
      "model": {
        "alpha_crit_geometric": 0.7431330022,
        "alpha_crit_linear": 0.7681468683,
        "alpha_dflash": 0.78,
        "geometric_agg_tok_s": 213.53235743443557,
        "geometric_lift_pct": 13.09976559027306,
        "linear_agg_tok_s": 209.26412807178502,
        "linear_lift_pct": 10.83905088547934,
        "passes_gate": true,
        "target_lift_pct": 10.0
      },
      "not_run": "live Wave-135 GPU agg tok/s, real acceptance and DFlash kernel",
      "passes_gate": true,
      "reason_codes": [
        "geometric_lift_at_least_target",
        "alpha_at_or_above_critical"
      ],
      "simulation_decision": "COND_GO",
      "verdict": "GO"
    },
    "grid": [
      {
        "alpha": 0.65,
        "alpha_crit_geometric": 0.7431330022,
        "alpha_crit_linear": 0.7681468683,
        "gate_decision": "KILL",
        "gate_live_verified": false,
        "gate_not_run": "live Wave-135 GPU agg tok/s, real acceptance and DFlash kernel",
        "gate_passes": false,
        "gate_reason_codes": [
          "alpha_below_critical",
          "lift_below_target"
        ],
        "gate_simulation_decision": "KILL",
        "gate_verdict": "KILL",
        "geometric_agg_tok_s": 194.32627998707383,
        "geometric_lift_pct": 2.9270550778992765,
        "linear_agg_tok_s": 191.89009947345238,
        "linear_lift_pct": 1.6367052295828133,
        "passes_gate": false,
        "target_lift_pct": 10.0
      },
      {
        "alpha": 0.72,
        "alpha_crit_geometric": 0.7431330022,
        "alpha_crit_linear": 0.7681468683,
        "gate_decision": "KILL",
        "gate_live_verified": false,
        "gate_not_run": "live Wave-135 GPU agg tok/s, real acceptance and DFlash kernel",
        "gate_passes": false,
        "gate_reason_codes": [
          "alpha_below_critical",
          "lift_below_target"
        ],
        "gate_simulation_decision": "KILL",
        "gate_verdict": "KILL",
        "geometric_agg_tok_s": 204.1754139498336,
        "geometric_lift_pct": 8.14375738868305,
        "linear_agg_tok_s": 201.24534564178535,
        "linear_lift_pct": 6.591814428911724,
        "passes_gate": false,
        "target_lift_pct": 10.0
      },
      {
        "alpha": 0.78,
        "alpha_crit_geometric": 0.7431330022,
        "alpha_crit_linear": 0.7681468683,
        "gate_decision": "COND_GO",
        "gate_live_verified": false,
        "gate_not_run": "live Wave-135 GPU agg tok/s, real acceptance and DFlash kernel",
        "gate_passes": true,
        "gate_reason_codes": [
          "geometric_lift_at_least_target",
          "alpha_at_or_above_critical"
        ],
        "gate_simulation_decision": "COND_GO",
        "gate_verdict": "COND_GO",
        "geometric_agg_tok_s": 213.53235743443557,
        "geometric_lift_pct": 13.09976559027306,
        "linear_agg_tok_s": 209.26412807178502,
        "linear_lift_pct": 10.83905088547934,
        "passes_gate": true,
        "target_lift_pct": 10.0
      },
      {
        "alpha": 0.85,
        "alpha_crit_geometric": 0.7431330022,
        "alpha_crit_linear": 0.7681468683,
        "gate_decision": "COND_GO",
        "gate_live_verified": false,
        "gate_not_run": "live Wave-135 GPU agg tok/s, real acceptance and DFlash kernel",
        "gate_passes": true,
        "gate_reason_codes": [
          "geometric_lift_at_least_target",
          "alpha_at_or_above_critical"
        ],
        "gate_simulation_decision": "COND_GO",
        "gate_verdict": "COND_GO",
        "geometric_agg_tok_s": 225.5838566882938,
        "geometric_lift_pct": 19.482974940833575,
        "linear_agg_tok_s": 218.619374240118,
        "linear_lift_pct": 15.79416008480825,
        "passes_gate": true,
        "target_lift_pct": 10.0
      }
    ]
  },
  "kv": {
    "accounting_25": {
      "duplicate_fraction": 0.25,
      "duplicate_tokens": 262144,
      "full_8l_mib": 2624.0,
      "full_lastkv2l_mib": 656.0,
      "saved_8l_mib": 656.0,
      "saved_lastkv2l_mib": 164.0,
      "session_tokens": 1048576
    },
    "bad_metric_error": "DivergentPrefixDedupForbiddenError",
    "cosine_error": "DivergentPrefixDedupForbiddenError",
    "divergent_error": "DivergentPrefixDedupForbiddenError",
    "same": {
      "attn_l2": 0.0,
      "decision": "GO",
      "kv_cosine": 1.0,
      "prefix_match": true,
      "prefix_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "reason": "identical prefix SHA-256 and exact TVD=0 metrics",
      "tvd": 0.0
    },
    "sweep": [
      {
        "duplicate_fraction": 0.15,
        "duplicate_tokens": 157286,
        "full_8l_mib": 2624.0,
        "full_lastkv2l_mib": 656.0,
        "saved_8l_mib": 393.5989990234375,
        "saved_lastkv2l_mib": 98.39974975585938,
        "session_tokens": 1048576
      },
      {
        "duplicate_fraction": 0.25,
        "duplicate_tokens": 262144,
        "full_8l_mib": 2624.0,
        "full_lastkv2l_mib": 656.0,
        "saved_8l_mib": 656.0,
        "saved_lastkv2l_mib": 164.0,
        "session_tokens": 1048576
      },
      {
        "duplicate_fraction": 0.35,
        "duplicate_tokens": 367002,
        "full_8l_mib": 2624.0,
        "full_lastkv2l_mib": 656.0,
        "saved_8l_mib": 918.4010009765625,
        "saved_lastkv2l_mib": 229.60025024414062,
        "session_tokens": 1048576
      }
    ]
  },
  "meta": {
    "module": "core_v8_sameprefix_kvdedup_dflash_and_w137_guards.py",
    "self_test_digest": "d3b96fc5359420794561b42459602067dbdd6c05e7a394a4b613a49f30bc50d4",
    "self_test_ok": true
  },
  "ragged": {
    "counts": {
      "engine_full_cap": 35,
      "engine_legal": 590,
      "global_cap": 64,
      "repo_legal": 1820
    },
    "illegal_5322_error": "RaggedDraftGuardKilledError",
    "ok_shape": [
      3,
      3,
      3,
      3
    ],
    "sum_overflow_error": "RaggedDraftGuardKilledError",
    "tree_kill_error": "RaggedTreeGuardKilledError",
    "tree_no_tree": {
      "decision": "COND_GO",
      "k_max": 4,
      "k_values": [
        3,
        3,
        3,
        3
      ],
      "m_cap": 12,
      "ok": true,
      "p_top1": 0.55,
      "p_top2": 0.18,
      "reason_codes": [],
      "tree": false,
      "tree_wins": false
    },
    "tree_ok": {
      "decision": "COND_GO",
      "k_max": 4,
      "k_values": [
        3,
        3,
        3,
        3
      ],
      "m_cap": 12,
      "ok": true,
      "p_top1": 0.49,
      "p_top2": 0.18,
      "reason_codes": [
        "tree_benefit_unproven"
      ],
      "tree": true,
      "tree_wins": false
    }
  },
  "self_test": {
    "check_names": [
      "canary_base64",
      "canary_hex",
      "canary_raw_and_invisible",
      "constants",
      "dflash_gate",
      "dflash_grid",
      "kv_byte_accounting",
      "kv_divergent_hard_kill",
      "kv_same_prefix",
      "ragged_5322_kill",
      "ragged_shape_counts",
      "ragged_tree_kill",
      "svd_mp_white_kill",
      "svd_unfused_launch_kill",
      "validation_hardening",
      "zero_sync_baked_key_kill",
      "zero_sync_breakeven"
    ],
    "digest_sha256": "d3b96fc5359420794561b42459602067dbdd6c05e7a394a4b613a49f30bc50d4",
    "ok": true
  },
  "svd": {
    "fused_overhead_ok": {
      "decision": "COND_GO",
      "fused_into_moe_kernel": true,
      "launch_overhead_ms": 0.002,
      "launch_overhead_us": 2.0,
      "ok": true,
      "per_byte_upgrade_win": 0.2638888888888889,
      "phi_r": 0.75,
      "rank_r": 8,
      "ratio": 1.5,
      "reason_codes": [],
      "svd_delta": 0.09375,
      "upgrade_delta": 0.0625,
      "upgrade_delta_bytes": 196608,
      "upgrade_delta_kib": 192
    },
    "mp_white_error": "SVDResidualCompensationKilledError",
    "ok_report": {
      "decision": "COND_GO",
      "fused_into_moe_kernel": false,
      "launch_overhead_ms": 0.0,
      "launch_overhead_us": 0.0,
      "ok": true,
      "per_byte_upgrade_win": 0.2638888888888889,
      "phi_r": 0.75,
      "rank_r": 8,
      "ratio": 1.5,
      "reason_codes": [],
      "svd_delta": 0.09375,
      "upgrade_delta": 0.0625,
      "upgrade_delta_bytes": 196608,
      "upgrade_delta_kib": 192
    },
    "unfused_error": "SVDResidualCompensationKilledError"
  },
  "zero_sync": {
    "at_breakeven": {
      "capture_tax_fraction": 0.0,
      "capture_tax_ms": 0.0,
      "ctrl_region_table": true,
      "decision": "COND_GO",
      "device_phase_pack": true,
      "graph_keys": {
        "baked_row_lora_id": false,
        "global_cap": 64,
        "miss_fraction": 0.0,
        "miss_fraction_with_off_state": 0.0,
        "with_off_state": 0,
        "without_off_state": 0
      },
      "lift_pct": 3.0000000000000027,
      "n_active_lora_slots": 4,
      "net_lift_pct": 3.0000000000000027,
      "ok": true,
      "reason_codes": [],
      "row_lora_id_in_graph_key": false,
      "t_capture_ms": 5.0,
      "t_step_ms": 66.886,
      "t_sync_breakeven_ms": 2.1296,
      "t_sync_breakeven_ms_exact": 2.129605000664981,
      "t_sync_ms": 2.129605000664981
    },
    "bad_baked_error": "ZeroSyncCtrlRegionGuardKilledError",
    "bad_ctrl_error": "ZeroSyncCtrlRegionGuardKilledError",
    "bad_phase_error": "ZeroSyncCtrlRegionGuardKilledError",
    "below_breakeven": {
      "capture_tax_fraction": 0.0,
      "capture_tax_ms": 0.0,
      "ctrl_region_table": true,
      "decision": "KILL",
      "device_phase_pack": true,
      "graph_keys": {
        "baked_row_lora_id": false,
        "global_cap": 64,
        "miss_fraction": 0.0,
        "miss_fraction_with_off_state": 0.0,
        "with_off_state": 0,
        "without_off_state": 0
      },
      "lift_pct": 1.3866464051666805,
      "n_active_lora_slots": 4,
      "net_lift_pct": 1.3866464051666805,
      "ok": false,
      "reason_codes": [
        "t_sync_below_breakeven"
      ],
      "row_lora_id_in_graph_key": false,
      "t_capture_ms": 5.0,
      "t_step_ms": 66.886,
      "t_sync_breakeven_ms": 2.1296,
      "t_sync_breakeven_ms_exact": 2.129605000664981,
      "t_sync_ms": 1.0
    },
    "breakeven_exact": 2.129605000664981,
    "breakeven_reported": 2.1296,
    "keys_baked": {
      "baked_row_lora_id": true,
      "global_cap": 64,
      "miss_fraction": 0.75,
      "miss_fraction_with_off_state": 0.8976,
      "with_off_state": 625,
      "without_off_state": 256
    },
    "keys_clean": {
      "baked_row_lora_id": false,
      "global_cap": 64,
      "miss_fraction": 0.0,
      "miss_fraction_with_off_state": 0.0,
      "with_off_state": 0,
      "without_off_state": 0
    },
    "lift_at_breakeven": 3.0000000000000027,
    "report_good": {
      "capture_tax_fraction": 0.0,
      "capture_tax_ms": 0.0,
      "ctrl_region_table": true,
      "decision": "COND_GO",
      "device_phase_pack": true,
      "graph_keys": {
        "baked_row_lora_id": false,
        "global_cap": 64,
        "miss_fraction": 0.0,
        "miss_fraction_with_off_state": 0.0,
        "with_off_state": 0,
        "without_off_state": 0
      },
      "lift_pct": 3.1022426548706683,
      "n_active_lora_slots": 4,
      "net_lift_pct": 3.1022426548706683,
      "ok": true,
      "reason_codes": [],
      "row_lora_id_in_graph_key": false,
      "t_capture_ms": 5.0,
      "t_step_ms": 66.886,
      "t_sync_breakeven_ms": 2.1296,
      "t_sync_breakeven_ms_exact": 2.129605000664981,
      "t_sync_ms": 2.2
    }
  }
}
)JSON";


static std::string err_name(hf::nemochonk::w139b::W139BError e) {
    return std::string(hf::nemochonk::w139b::w139b_error_name(e));
}

static void test_constants(const JVal& root) {
    const JVal& c = root.at("constants");
    using namespace hf::nemochonk::w139b;
    CHECK_EQ_U64(kMib, c.get_u64("MIB"), "MIB");
    CHECK_EQ_I(kSessionTokens4x256K, c.get_i64("SESSION_TOKENS_4X256K"), "SESSION_TOKENS_4X256K");
    CHECK_EQ_I(kLastKV2LBytesPerToken, c.get_i64("LASTKV2L_BYTES_PER_TOKEN"), "LASTKV2L_BYTES_PER_TOKEN");
    CHECK_EQ_I(kLastKV8LBytesPerToken, c.get_i64("LASTKV8L_BYTES_PER_TOKEN"), "LASTKV8L_BYTES_PER_TOKEN");
    CHECK_NEAR(kLastKV2LFullMib, c.get_num("LASTKV2L_FULL_MIB"), 0.0, "LASTKV2L_FULL_MIB");
    CHECK_NEAR(kLastKV8LFullMib, c.get_num("LASTKV8L_FULL_MIB"), 0.0, "LASTKV8L_FULL_MIB");
    CHECK_NEAR(kBaselineAggTokS, c.get_num("BASELINE_AGG_TOK_S"), 0.0, "BASELINE_AGG_TOK_S");
    CHECK_EQ_I(kB, c.get_i64("B"), "B");
    CHECK_EQ_I(kK, c.get_i64("K"), "K");
    CHECK_EQ_I(kMCap, c.get_i64("M_CAP"), "M_CAP");
    CHECK_EQ_I(kDFlashXtxDeltaBytes, c.get_i64("DFLASH_XTX_DELTA_BYTES"), "DFLASH_XTX_DELTA_BYTES");
    CHECK_NEAR(kDFlashPro7Gib, c.get_num("DFLASH_PRO7_GIB"), 0.0, "DFLASH_PRO7_GIB");
    CHECK_NEAR(kDFlashStepMs, c.get_num("DFLASH_STEP_MS"), 0.0, "DFLASH_STEP_MS");
    CHECK_NEAR(kDFlashPcieMs, c.get_num("DFLASH_PCIE_MS"), 0.0, "DFLASH_PCIE_MS");
    CHECK_NEAR(kDFlashTdMs, c.get_num("DFLASH_TD_MS"), 1e-12, "DFLASH_TD_MS");
    CHECK_NEAR(kAlphaCritGeom, c.get_num("ALPHA_CRIT_GEOM"), 0.0, "ALPHA_CRIT_GEOM");
    CHECK_NEAR(kAlphaCritGeomExact, c.get_num("ALPHA_CRIT_GEOM_EXACT"), 0.0, "ALPHA_CRIT_GEOM_EXACT");
    CHECK_NEAR(kAlphaCritLinear, c.get_num("ALPHA_CRIT_LINEAR"), 0.0, "ALPHA_CRIT_LINEAR");
    CHECK_NEAR(kAlphaCritLinearExact, c.get_num("ALPHA_CRIT_LINEAR_EXACT"), 0.0, "ALPHA_CRIT_LINEAR_EXACT");
    CHECK_NEAR(kTargetLiftPct, c.get_num("TARGET_LIFT_PCT"), 0.0, "TARGET_LIFT_PCT");
    CHECK_EQ_I(kGlobalCap, c.get_i64("GLOBAL_CAP"), "GLOBAL_CAP");
    CHECK_EQ_I(kKMaxDraft, c.get_i64("K_MAX_DRAFT"), "K_MAX_DRAFT");
    CHECK_NEAR(kTSyncBreakEvenMsN4, c.get_num("T_SYNC_BREAK_EVEN_MS_N4"), 0.0, "T_SYNC_BREAK_EVEN_MS_N4");
    CHECK_NEAR(kTSyncBreakEvenMsN4Exact, c.get_num("T_SYNC_BREAK_EVEN_MS_N4_EXACT"), 0.0, "T_SYNC_BREAK_EVEN_MS_N4_EXACT");
    CHECK_EQ_I(kExl3UpgradeDeltaBytes, c.get_i64("EXL3_UPGRADE_DELTA_BYTES"), "EXL3_UPGRADE_DELTA_BYTES");
    CHECK_EQ_I(kExl3UpgradeDeltaKib, c.get_i64("EXL3_UPGRADE_DELTA_KIB"), "EXL3_UPGRADE_DELTA_KIB");
    CHECK_NEAR(kMpWhitePhi8, c.get_num("MP_WHITE_PHI_8"), 0.0, "MP_WHITE_PHI_8");
    CHECK_NEAR(kSvdPhiCrit, c.get_num("SVD_PHI_CRIT"), 0.0, "SVD_PHI_CRIT");
    CHECK_NEAR(kSvdUpgradePerByteWin, c.get_num("SVD_UPGRADE_PER_BYTE_WIN"), 0.0, "SVD_UPGRADE_PER_BYTE_WIN");
    CHECK_NEAR(kSvdUpgradeHitWeightedWin, c.get_num("SVD_UPGRADE_HIT_WEIGHTED_WIN"), 0.0, "SVD_UPGRADE_HIT_WEIGHTED_WIN");

    const JVal& fracs = c.at("DUPLICATE_FRACTIONS");
    CHECK(fracs.is_arr() && fracs.arr.size() == 3, "DUPLICATE_FRACTIONS size");
    CHECK_NEAR(kDuplicateFractions[0], fracs.arr[0].num, 0.0, "DUPLICATE_FRACTIONS[0]");
    CHECK_NEAR(kDuplicateFractions[1], fracs.arr[1].num, 0.0, "DUPLICATE_FRACTIONS[1]");
    CHECK_NEAR(kDuplicateFractions[2], fracs.arr[2].num, 0.0, "DUPLICATE_FRACTIONS[2]");
}

static void test_kv(const JVal& root) {
    using namespace hf::nemochonk::w139b;
    const JVal& kv = root.at("kv");
    const JVal& same = kv.at("same");
    const std::string digest = same.get_str("prefix_sha256");
    const auto d = evaluate_kv_dedup(digest, digest);
    CHECK(d.error == W139BError::Ok, "kv same ok");
    CHECK(d.decision == same.get_str("decision"), "kv same decision");
    CHECK_NEAR(d.tvd, same.get_num("tvd"), 0.0, "kv same tvd");
    CHECK_NEAR(d.kv_cosine, same.get_num("kv_cosine"), 0.0, "kv same cosine");
    CHECK_NEAR(d.attn_l2, same.get_num("attn_l2"), 0.0, "kv same l2");
    CHECK(d.prefix_match == same.get_bool("prefix_match"), "kv same prefix_match");
    CHECK(d.prefix_sha256 == digest, "kv same digest");
    CHECK(d.reason == same.get_str("reason"), "kv same reason");

    const auto div = evaluate_kv_dedup(std::string("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
                                       std::string("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"));
    CHECK(div.error == W139BError::DivergentPrefixDedupForbidden, "kv divergent error");
    CHECK(err_name(div.error) == kv.get_str("divergent_error"), "kv divergent error name");

    KVPrefix a; a.prefix_sha256 = digest; a.kv_cosine = 1.0; a.attention_l2 = 0.0; a.attention_tvd = 0.001;
    KVPrefix b = a;
    const auto badm = evaluate_kv_dedup(a, b);
    CHECK(badm.error == W139BError::DivergentPrefixDedupForbidden, "kv bad metric error");
    CHECK(err_name(badm.error) == kv.get_str("bad_metric_error"), "kv bad metric name");

    KVPrefix c1; c1.prefix_sha256 = digest; c1.kv_cosine = 0.999;
    KVPrefix c2; c2.prefix_sha256 = digest; c2.kv_cosine = 1.0;
    const auto coserr = evaluate_kv_dedup(c1, c2);
    CHECK(coserr.error == W139BError::DivergentPrefixDedupForbidden, "kv cosine error");
    CHECK(err_name(coserr.error) == kv.get_str("cosine_error"), "kv cosine name");

    const JVal& acct = kv.at("accounting_25");
    const KVByteAccounting a25 = kv_byte_accounting_or_default(0.25, kSessionTokens4x256K);
    CHECK_NEAR(a25.duplicate_fraction, acct.get_num("duplicate_fraction"), 0.0, "acct fraction");
    CHECK_EQ_I(a25.session_tokens, acct.get_i64("session_tokens"), "acct session_tokens");
    CHECK_EQ_I(a25.duplicate_tokens, acct.get_i64("duplicate_tokens"), "acct duplicate_tokens");
    CHECK_NEAR(a25.full_lastkv2l_mib, acct.get_num("full_lastkv2l_mib"), 0.0, "acct full_lastkv2l");
    CHECK_NEAR(a25.full_8l_mib, acct.get_num("full_8l_mib"), 0.0, "acct full_8l");
    CHECK_NEAR(a25.saved_lastkv2l_mib, acct.get_num("saved_lastkv2l_mib"), 0.0, "acct saved_lastkv2l");
    CHECK_NEAR(a25.saved_8l_mib, acct.get_num("saved_8l_mib"), 0.0, "acct saved_8l");

    const JVal& sweep = kv.at("sweep");
    const auto sw = kv_byte_sweep(kSessionTokens4x256K);
    CHECK(sw.size() == sweep.arr.size(), "sweep size");
    for (std::size_t i = 0; i < sw.size() && i < sweep.arr.size(); ++i) {
        const JVal& e = sweep.arr[i];
        CHECK_NEAR(sw[i].duplicate_fraction, e.get_num("duplicate_fraction"), 0.0, "sweep fraction");
        CHECK_EQ_I(sw[i].duplicate_tokens, e.get_i64("duplicate_tokens"), "sweep dup tokens");
        CHECK_NEAR(sw[i].full_lastkv2l_mib, e.get_num("full_lastkv2l_mib"), 0.0, "sweep full 2l");
        CHECK_NEAR(sw[i].full_8l_mib, e.get_num("full_8l_mib"), 0.0, "sweep full 8l");
        CHECK_NEAR(sw[i].saved_lastkv2l_mib, e.get_num("saved_lastkv2l_mib"), 0.0, "sweep saved 2l");
        CHECK_NEAR(sw[i].saved_8l_mib, e.get_num("saved_8l_mib"), 0.0, "sweep saved 8l");
    }
}

static void check_dflash_model_vs_json(const hf::nemochonk::w139b::DFlashModel& m, const JVal& j, const char* label) {
    (void)label;
    const double alpha_expected = j.has("alpha_dflash") ? j.get_num("alpha_dflash") : j.get_num("alpha");
    CHECK_NEAR(m.alpha_dflash, alpha_expected, 0.0, "dflash alpha");
    CHECK_NEAR(m.geometric_agg_tok_s, j.get_num("geometric_agg_tok_s"), 1e-9, "dflash geom agg");
    CHECK_NEAR(m.linear_agg_tok_s, j.get_num("linear_agg_tok_s"), 1e-9, "dflash linear agg");
    CHECK_NEAR(m.geometric_lift_pct, j.get_num("geometric_lift_pct"), 1e-9, "dflash geom lift");
    CHECK_NEAR(m.linear_lift_pct, j.get_num("linear_lift_pct"), 1e-9, "dflash linear lift");
    CHECK_NEAR(m.alpha_crit_geometric, j.get_num("alpha_crit_geometric"), 0.0, "dflash crit geom");
    CHECK_NEAR(m.alpha_crit_linear, j.get_num("alpha_crit_linear"), 0.0, "dflash crit linear");
    CHECK_NEAR(m.target_lift_pct, j.get_num("target_lift_pct"), 0.0, "dflash target");
    CHECK(m.passes_gate == j.get_bool("passes_gate"), "dflash passes");
}

static void check_dflash_gate_vs_json(const hf::nemochonk::w139b::DFlashGateDecision& g, const JVal& j) {
    CHECK(g.decision == j.get_str("decision"), "gate decision");
    CHECK(g.verdict == j.get_str("verdict"), "gate verdict");
    CHECK(g.simulation_decision == j.get_str("simulation_decision"), "gate sim decision");
    CHECK(g.passes_gate == j.get_bool("passes_gate"), "gate passes");
    CHECK_NEAR(g.alpha_dflash, j.get_num("alpha_dflash"), 0.0, "gate alpha");
    CHECK(g.live_verified == j.get_bool("live_verified"), "gate live_verified");
    CHECK(g.not_run == j.get_str("not_run"), "gate not_run");
    const JVal& rc = j.at("reason_codes");
    CHECK(rc.is_arr(), "gate reason_codes arr");
    CHECK_EQ_I(static_cast<long long>(g.reason_codes.size()), static_cast<long long>(rc.arr.size()), "gate reason_codes size");
    for (std::size_t i = 0; i < g.reason_codes.size() && i < rc.arr.size(); ++i) {
        CHECK(g.reason_codes[i] == rc.arr[i].str, "gate reason code");
    }
    check_dflash_model_vs_json(g.model, j.at("model"), "gate model");
}

static void test_dflash(const JVal& root) {
    using namespace hf::nemochonk::w139b;
    const JVal& d = root.at("dflash");
    const JVal& grid = d.at("grid");
    for (const auto& item : grid.arr) {
        const double alpha = item.get_num("alpha");
        DFlashModel m;
        const bool ok = dflash_4way_model(alpha, kBaselineAggTokS, kTargetLiftPct, m);
        CHECK(ok, "dflash model ok");
        check_dflash_model_vs_json(m, item, "grid model");
        const auto g = evaluate_dflash_4way_gate(alpha);
        CHECK(g.error == (g.passes_gate ? W139BError::Ok : W139BError::DFlashGateKilled), "dflash gate error code");
        CHECK(g.decision == item.get_str("gate_decision"), "grid gate decision");
        CHECK(g.verdict == item.get_str("gate_verdict"), "grid gate verdict");
        CHECK(g.simulation_decision == item.get_str("gate_simulation_decision"), "grid gate sim");
        CHECK(g.passes_gate == item.get_bool("gate_passes"), "grid gate passes");
        CHECK(g.live_verified == item.get_bool("gate_live_verified"), "grid gate live");
        CHECK(g.not_run == item.get_str("gate_not_run"), "grid gate not_run");
        const JVal& rc = item.at("gate_reason_codes");
        CHECK_EQ_I(static_cast<long long>(g.reason_codes.size()), static_cast<long long>(rc.arr.size()), "grid rc size");
        for (std::size_t i = 0; i < g.reason_codes.size() && i < rc.arr.size(); ++i) {
            CHECK(g.reason_codes[i] == rc.arr[i].str, "grid rc item");
        }
    }

    check_dflash_gate_vs_json(evaluate_dflash_4way_gate(0.78, kBaselineAggTokS, kTargetLiftPct, true), d.at("gate_live_078"));
    check_dflash_gate_vs_json(evaluate_dflash_4way_gate(0.72), d.at("gate_kill_072"));
    check_dflash_gate_vs_json(evaluate_dflash_4way_gate(0.74), d.at("gate_kill_074"));

    // NaN/Inf fail-closed
    DFlashModel bad;
    CHECK(!dflash_4way_model(std::numeric_limits<double>::quiet_NaN(), kBaselineAggTokS, kTargetLiftPct, bad), "nan rejected");
    CHECK(!dflash_4way_model(std::numeric_limits<double>::infinity(), kBaselineAggTokS, kTargetLiftPct, bad), "inf rejected");
    CHECK(!dflash_4way_model(0.5, std::numeric_limits<double>::infinity(), kTargetLiftPct, bad), "inf baseline rejected");
    const auto bad_gate = evaluate_dflash_4way_gate(std::numeric_limits<double>::quiet_NaN());
    CHECK(bad_gate.error == W139BError::InvalidArg, "nan gate invalid arg");
    CHECK(bad_gate.decision == "KILL", "nan gate kill");
}


static void check_zero_sync_keys(const hf::nemochonk::w139b::ZeroSyncGraphKeys& k, const JVal& j) {
    CHECK(k.baked_row_lora_id == j.get_bool("baked_row_lora_id"), "z keys baked");
    CHECK_EQ_I(k.without_off_state, j.get_i64("without_off_state"), "z keys without");
    CHECK_EQ_I(k.with_off_state, j.get_i64("with_off_state"), "z keys with_off");
    CHECK_EQ_I(k.global_cap, j.get_i64("global_cap"), "z keys cap");
    CHECK_NEAR(k.miss_fraction, j.get_num("miss_fraction"), 1e-12, "z keys miss");
    CHECK_NEAR(k.miss_fraction_with_off_state, j.get_num("miss_fraction_with_off_state"), 1e-12, "z keys miss_off");
}

static void check_zero_sync_report(const hf::nemochonk::w139b::ZeroSyncGuardReport& r, const JVal& j) {
    CHECK(r.decision == j.get_str("decision"), "z decision");
    CHECK(r.ok == j.get_bool("ok"), "z ok");
    CHECK(r.row_lora_id_in_graph_key == j.get_bool("row_lora_id_in_graph_key"), "z baked");
    CHECK(r.ctrl_region_table == j.get_bool("ctrl_region_table"), "z ctrl");
    CHECK(r.device_phase_pack == j.get_bool("device_phase_pack"), "z phase");
    CHECK_NEAR(r.t_sync_ms, j.get_num("t_sync_ms"), 1e-12, "z t_sync");
    CHECK_EQ_I(r.n_active_lora_slots, j.get_i64("n_active_lora_slots"), "z n");
    CHECK_NEAR(r.t_sync_breakeven_ms, j.get_num("t_sync_breakeven_ms"), 0.0, "z breakeven reported");
    CHECK_NEAR(r.t_sync_breakeven_ms_exact, j.get_num("t_sync_breakeven_ms_exact"), 1e-12, "z breakeven exact");
    CHECK_NEAR(r.lift_pct, j.get_num("lift_pct"), 1e-9, "z lift");
    CHECK_NEAR(r.t_capture_ms, j.get_num("t_capture_ms"), 1e-12, "z capture");
    CHECK_NEAR(r.t_step_ms, j.get_num("t_step_ms"), 1e-12, "z step");
    CHECK_NEAR(r.capture_tax_ms, j.get_num("capture_tax_ms"), 1e-12, "z capture_tax_ms");
    CHECK_NEAR(r.capture_tax_fraction, j.get_num("capture_tax_fraction"), 1e-12, "z capture_tax_fraction");
    CHECK_NEAR(r.net_lift_pct, j.get_num("net_lift_pct"), 1e-9, "z net lift");
    check_zero_sync_keys(r.graph_keys, j.at("graph_keys"));
    const JVal& rc = j.at("reason_codes");
    CHECK_EQ_I(static_cast<long long>(r.reason_codes.size()), static_cast<long long>(rc.arr.size()), "z reason size");
    for (std::size_t i = 0; i < r.reason_codes.size() && i < rc.arr.size(); ++i) {
        CHECK(r.reason_codes[i] == rc.arr[i].str, "z reason code");
    }
}

static void test_zero_sync(const JVal& root) {
    using namespace hf::nemochonk::w139b;
    const JVal& z = root.at("zero_sync");

    ZeroSyncGraphKeys baked;
    CHECK(zero_sync_graph_keys(true, 64, baked), "z keys baked ok");
    check_zero_sync_keys(baked, z.at("keys_baked"));
    ZeroSyncGraphKeys clean;
    CHECK(zero_sync_graph_keys(false, 64, clean), "z keys clean ok");
    check_zero_sync_keys(clean, z.at("keys_clean"));

    CHECK_NEAR(zero_sync_breakeven_ms(4, true), z.get_num("breakeven_exact"), 1e-12, "z breakeven exact");
    CHECK_NEAR(zero_sync_breakeven_ms(4, false), z.get_num("breakeven_reported"), 0.0, "z breakeven reported");
    CHECK_NEAR(zero_sync_lift_pct(4, 2.129605000664981), z.get_num("lift_at_breakeven"), 1e-9, "z lift at breakeven");

    ZeroSyncGuardReport good;
    CHECK(zero_sync_guard_report(false, true, true, 2.2, 4, 64, 5.0, 66.886, good), "z good report");
    check_zero_sync_report(good, z.at("report_good"));
    const auto good_eval = evaluate_zero_sync_guard(false, true, true, 2.2, 4, 64, 5.0, 66.886, false);
    CHECK(good_eval.error == W139BError::Ok, "z good eval ok");
    check_zero_sync_report(good_eval, z.at("report_good"));

    // Structural hard-kills (always fail-closed).
    const auto bad_baked = evaluate_zero_sync_guard(true, true, true, 2.2);
    CHECK(bad_baked.error == W139BError::ZeroSyncCtrlRegionGuardKilled, "z baked killed");
    CHECK(err_name(bad_baked.error) == z.get_str("bad_baked_error"), "z baked error name");
    CHECK(bad_baked.ok == false, "z baked not ok");
    CHECK(bad_baked.decision == "KILL", "z baked decision");

    const auto bad_ctrl = evaluate_zero_sync_guard(false, false, true, 2.2);
    CHECK(bad_ctrl.error == W139BError::ZeroSyncCtrlRegionGuardKilled, "z ctrl killed");
    CHECK(err_name(bad_ctrl.error) == z.get_str("bad_ctrl_error"), "z ctrl error name");

    const auto bad_phase = evaluate_zero_sync_guard(false, true, false, 2.2);
    CHECK(bad_phase.error == W139BError::ZeroSyncCtrlRegionGuardKilled, "z phase killed");
    CHECK(err_name(bad_phase.error) == z.get_str("bad_phase_error"), "z phase error name");

    // Below breakeven: KILL report but no structural raise (raise_on_kill=false returns report).
    const auto below = evaluate_zero_sync_guard(false, true, true, 1.0, 4, 64, 5.0, 66.886, false);
    CHECK(below.decision == "KILL", "z below decision");
    CHECK(below.ok == false, "z below ok");
    check_zero_sync_report(below, z.at("below_breakeven"));

    const auto at = evaluate_zero_sync_guard(false, true, true, 2.129605000664981, 4, 64, 5.0, 66.886, false);
    CHECK(at.decision == "COND_GO", "z at breakeven cond_go");
    CHECK(at.ok == true, "z at breakeven ok");
    check_zero_sync_report(at, z.at("at_breakeven"));

    // Invalid input fail-closed
    ZeroSyncGuardReport badrep;
    CHECK(!zero_sync_guard_report(false, true, true, std::numeric_limits<double>::quiet_NaN(), 4, 64, 5.0, 66.886, badrep), "z nan rejected");
    CHECK(!zero_sync_graph_keys(false, 0, clean), "z bad cap rejected");
}

static void test_ragged(const JVal& root) {
    using namespace hf::nemochonk::w139b;
    const JVal& rj = root.at("ragged");

    const auto counts = ragged_shape_counts();
    const JVal& cj = rj.at("counts");
    CHECK_EQ_I(counts.engine_legal, cj.get_i64("engine_legal"), "ragged engine_legal");
    CHECK_EQ_I(counts.engine_full_cap, cj.get_i64("engine_full_cap"), "ragged engine_full_cap");
    CHECK_EQ_I(counts.repo_legal, cj.get_i64("repo_legal"), "ragged repo_legal");
    CHECK_EQ_I(counts.global_cap, cj.get_i64("global_cap"), "ragged global_cap");

    int sum = 0;
    const std::array<int,4> ok_shape = {3,3,3,3};
    CHECK(validate_ragged_shape(ok_shape, kMCap, kKMaxDraft, sum) == W139BError::Ok, "ragged ok shape");
    CHECK_EQ_I(sum, 12, "ragged ok sum");
    const JVal& okj = rj.at("ok_shape");
    CHECK_EQ_I(ok_shape[0], okj.arr[0].num, "ragged ok[0]");
    CHECK_EQ_I(ok_shape[1], okj.arr[1].num, "ragged ok[1]");
    CHECK_EQ_I(ok_shape[2], okj.arr[2].num, "ragged ok[2]");
    CHECK_EQ_I(ok_shape[3], okj.arr[3].num, "ragged ok[3]");

    const std::array<int,4> bad_5322 = {5,3,2,2};
    const W139BError e5322 = validate_ragged_shape(bad_5322, kMCap, kKMaxDraft, sum);
    CHECK(e5322 == W139BError::RaggedDraftGuardKilled, "ragged 5+3+2+2 killed");
    CHECK(err_name(e5322) == rj.get_str("illegal_5322_error"), "ragged 5322 name");

    const std::array<int,4> bad_sum = {4,4,4,4};
    const W139BError esum = validate_ragged_shape(bad_sum, kMCap, kKMaxDraft, sum);
    CHECK(esum == W139BError::RaggedDraftGuardKilled, "ragged sum overflow killed");
    CHECK(err_name(esum) == rj.get_str("sum_overflow_error"), "ragged sum name");

    const auto tree_kill = evaluate_ragged_tree_guard(ok_shape, 0.55, 0.18, true);
    CHECK(tree_kill.error == W139BError::RaggedTreeGuardKilled, "tree kill error");
    CHECK(tree_kill.decision == "KILL", "tree kill decision");
    CHECK(tree_kill.ok == false, "tree kill ok false");
    CHECK(err_name(tree_kill.error) == rj.get_str("tree_kill_error"), "tree kill name");
    CHECK(tree_kill.reason_codes.size() == 1, "tree kill reason size");
    if (!tree_kill.reason_codes.empty()) CHECK(tree_kill.reason_codes[0] == "width2_tree_p_top1_at_least_0_50", "tree kill reason");

    const auto tree_ok = evaluate_ragged_tree_guard(ok_shape, 0.49, 0.18, true);
    const JVal& tree_ok_j = rj.at("tree_ok");
    CHECK(tree_ok.decision == tree_ok_j.get_str("decision"), "tree ok decision");
    CHECK(tree_ok.ok == tree_ok_j.get_bool("ok"), "tree ok");
    CHECK_NEAR(tree_ok.p_top1, tree_ok_j.get_num("p_top1"), 0.0, "tree ok p_top1");
    CHECK_NEAR(tree_ok.p_top2, tree_ok_j.get_num("p_top2"), 0.0, "tree ok p_top2");
    CHECK(tree_ok.tree == tree_ok_j.get_bool("tree"), "tree ok tree");
    CHECK(tree_ok.tree_wins == tree_ok_j.get_bool("tree_wins"), "tree ok wins");
    CHECK_EQ_I(static_cast<long long>(tree_ok.reason_codes.size()), static_cast<long long>(tree_ok_j.at("reason_codes").arr.size()), "tree ok reason size");
    if (!tree_ok.reason_codes.empty()) CHECK(tree_ok.reason_codes[0] == "tree_benefit_unproven", "tree ok reason");

    const auto tree_no = evaluate_ragged_tree_guard(ok_shape, 0.55, 0.18, false);
    const JVal& tree_no_j = rj.at("tree_no_tree");
    CHECK(tree_no.decision == tree_no_j.get_str("decision"), "tree no_tree decision");
    CHECK(tree_no.ok == tree_no_j.get_bool("ok"), "tree no_tree ok");
    CHECK(tree_no.tree == tree_no_j.get_bool("tree"), "tree no_tree tree flag");
    CHECK(tree_no.tree_wins == tree_no_j.get_bool("tree_wins"), "tree no_tree wins");
    CHECK(tree_no.reason_codes.empty(), "tree no_tree no reasons");
}

static void test_svd(const JVal& root) {
    using namespace hf::nemochonk::w139b;
    const JVal& s = root.at("svd");

    const auto mp_white = evaluate_svd_residual_guard(kMpWhitePhi8, 8, 0.0, false, true);
    CHECK(mp_white.error == W139BError::SvdResidualCompensationKilled, "svd mp_white killed");
    CHECK(err_name(mp_white.error) == s.get_str("mp_white_error"), "svd mp_white name");
    CHECK(mp_white.ok == false, "svd mp_white ok false");

    const auto unfused = evaluate_svd_residual_guard(0.75, 8, 2.0, false, true);
    CHECK(unfused.error == W139BError::SvdResidualCompensationKilled, "svd unfused killed");
    CHECK(err_name(unfused.error) == s.get_str("unfused_error"), "svd unfused name");

    SvdResidualGuardReport okr;
    CHECK(svd_residual_guard_report(0.75, 8, 0.0, false, okr), "svd ok report");
    const JVal& okj = s.at("ok_report");
    CHECK(okr.decision == okj.get_str("decision"), "svd ok decision");
    CHECK(okr.ok == okj.get_bool("ok"), "svd ok");
    CHECK(okr.fused_into_moe_kernel == okj.get_bool("fused_into_moe_kernel"), "svd ok fused");
    CHECK_NEAR(okr.launch_overhead_ms, okj.get_num("launch_overhead_ms"), 1e-12, "svd ok launch ms");
    CHECK_NEAR(okr.launch_overhead_us, okj.get_num("launch_overhead_us"), 1e-12, "svd ok launch us");
    CHECK_NEAR(okr.per_byte_upgrade_win, okj.get_num("per_byte_upgrade_win"), 1e-12, "svd ok per-byte");
    CHECK_NEAR(okr.phi_r, okj.get_num("phi_r"), 0.0, "svd ok phi");
    CHECK_EQ_I(okr.rank_r, okj.get_i64("rank_r"), "svd ok rank");
    CHECK_NEAR(okr.ratio, okj.get_num("ratio"), 1e-12, "svd ok ratio");
    CHECK_NEAR(okr.svd_delta, okj.get_num("svd_delta"), 1e-12, "svd ok svd_delta");
    CHECK_NEAR(okr.upgrade_delta, okj.get_num("upgrade_delta"), 1e-12, "svd ok upgrade_delta");
    CHECK_EQ_I(okr.upgrade_delta_bytes, okj.get_i64("upgrade_delta_bytes"), "svd ok bytes");
    CHECK_EQ_I(okr.upgrade_delta_kib, okj.get_i64("upgrade_delta_kib"), "svd ok kib");
    CHECK(okr.reason_codes.empty(), "svd ok no reasons");

    SvdResidualGuardReport fused;
    CHECK(svd_residual_guard_report(0.75, 8, 2.0, true, fused), "svd fused overhead ok");
    const JVal& fj = s.at("fused_overhead_ok");
    CHECK(fused.decision == fj.get_str("decision"), "svd fused decision");
    CHECK(fused.ok == fj.get_bool("ok"), "svd fused ok");
    CHECK(fused.fused_into_moe_kernel == fj.get_bool("fused_into_moe_kernel"), "svd fused flag");
    CHECK_NEAR(fused.launch_overhead_ms, fj.get_num("launch_overhead_ms"), 1e-12, "svd fused launch ms");
    CHECK(fused.reason_codes.empty(), "svd fused no reasons");

    // NaN/Inf fail-closed
    SvdResidualGuardReport bad;
    CHECK(!svd_residual_guard_report(std::numeric_limits<double>::quiet_NaN(), 8, 0.0, false, bad), "svd nan rejected");
    CHECK(!svd_residual_guard_report(0.75, 8, std::numeric_limits<double>::infinity(), false, bad), "svd inf rejected");
    CHECK(!svd_residual_guard_report(-0.1, 8, 0.0, false, bad), "svd negative phi rejected");
}

static void test_settings_registry() {
    using namespace hf::settings;
    const Spec* def = find_spec("NEFON_W139_SAMEPREFIX_DFLASH_GUARDS");
    CHECK(def != nullptr, "setting exists");
    if (!def) return;
    CHECK(def->type == Type::Bool, "setting kind bool");
    CHECK(std::string(def->default_value ? def->default_value : "") == "0", "setting default 0");
    CHECK(std::string(def->name ? def->name : "") == "NEFON_W139_SAMEPREFIX_DFLASH_GUARDS", "setting name");

    // Uniqueness check by name scan.
    const auto& defs = registry();
    int count = 0;
    for (const auto& d : defs) {
        if (d.name && std::string(d.name) == "NEFON_W139_SAMEPREFIX_DFLASH_GUARDS") ++count;
    }
    CHECK_EQ_I(count, 1, "setting unique");
}

} // namespace

int main() {
    const JVal root = parse_json(std::string(kParityJson));

    test_constants(root);
    test_kv(root);
    test_dflash(root);
    test_zero_sync(root);
    test_ragged(root);
    test_svd(root);
    test_settings_registry();

    const JVal& meta = root.at("meta");
    std::printf("W139-B parity test\n");
    std::printf("  module: %s\n", meta.get_str("module").c_str());
    std::printf("  python_self_test_sha256: %s\n", meta.get_str("self_test_digest").c_str());
    std::printf("  python_self_test_ok: %s\n", meta.get_bool("self_test_ok") ? "true" : "false");
    std::printf("  checks: %d\n", g_checks);
    std::printf("  failures: %d\n", g_fail);

    if (g_fail == 0) {
        std::printf("PASS: %d checks, 0 failures (Python↔C++ parity 0 mismatches)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL: %d checks, %d failures\n", g_checks, g_fail);
    return 1;
}
