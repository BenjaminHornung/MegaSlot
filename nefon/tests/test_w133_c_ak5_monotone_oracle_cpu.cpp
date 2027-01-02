#include "nemochonk_ak5_gdp3_ring.hpp"
#include "nemochonk_w133_c_monotone_oracle.hpp"
#include "settings_registry.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

using hf::nemochonk::ak5::Ak5Config;
using hf::nemochonk::ak5::AlarmRewindConfig;
using hf::nemochonk::ak5::kDefaultInterval;
using hf::nemochonk::ak5::kMinInterval;
using hf::nemochonk::ak5::kShortSpanIntervalMax;
using hf::nemochonk::ak5::kShortSpanIntervalMin;
using hf::nemochonk::ak5::kShortSpanIntervalOff;
using hf::nemochonk::ak5::snapshot_coverage_guaranteed;
using hf::nemochonk::w133c::JsonToolCallPrefixDFA;
using hf::nemochonk::w133c::JsonToolCallSchema;
using hf::nemochonk::w133c::JsonValueType;
using hf::nemochonk::w133c::LeanOracleMode;
using hf::nemochonk::w133c::LexedLean4ForbiddenKeywordDFA;
using hf::nemochonk::w133c::OracleResult;
using hf::nemochonk::w133c::OracleStatus;

static std::vector<std::pair<int64_t, std::string>> tokenize_bytes(const std::string& s) {
    std::vector<std::pair<int64_t, std::string>> out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        out.push_back({static_cast<int64_t>(i), std::string(1, s[i])});
    }
    return out;
}

static OracleResult feed_bytes(JsonToolCallPrefixDFA& dfa, const std::string& s) {
    dfa.reset();
    for (size_t i = 0; i < s.size(); ++i) {
        auto r = dfa.feed_token(static_cast<int64_t>(i), std::string_view(&s[i], 1));
        if (r.status == OracleStatus::Dead) return r;
    }
    return dfa.result();
}

static OracleResult feed_bytes(LexedLean4ForbiddenKeywordDFA& dfa, const std::string& s) {
    dfa.reset();
    for (size_t i = 0; i < s.size(); ++i) {
        auto r = dfa.feed_token(static_cast<int64_t>(i), std::string_view(&s[i], 1));
        if (r.status == OracleStatus::Dead) return r;
    }
    return dfa.result();
}

// ---------------------------------------------------------------------------
// 1. AK5 config / short-span / coverage
// ---------------------------------------------------------------------------
void test_ak5_legacy_default_unchanged() {
    Ak5Config cfg;
    check(cfg.enabled == false, "Ak5Config legacy enabled default is false");
    check(cfg.interval == kDefaultInterval, "Ak5Config legacy interval default == 1024");
    check(cfg.interval >= kMinInterval, "Ak5Config legacy interval >= 256");
    check(cfg.short_span_interval == kShortSpanIntervalOff, "Ak5Config short_span_interval default OFF (0)");
    check(cfg.effective_interval() == kDefaultInterval, "Ak5Config effective_interval() preserves legacy 1024 when OFF");

    Ak5Config sanitized = cfg.sanitized();
    check(sanitized.interval == kDefaultInterval, "sanitized legacy interval unchanged");
    check(sanitized.short_span_interval == 0, "sanitized legacy short_span_interval stays 0");
    check(sanitized.effective_interval() == 1024, "sanitized legacy effective_interval == 1024");

    // Legacy clamp still applies to legacy interval.
    Ak5Config weird;
    weird.interval = 1;
    weird.short_span_interval = 0;
    auto ws = weird.sanitized();
    check(ws.interval == kMinInterval, "legacy interval clamps to kMinInterval (256)");
    check(ws.effective_interval() == kMinInterval, "legacy effective_interval clamps to 256 when OFF");
}

void test_ak5_short_span_opt_in() {
    Ak5Config cfg;
    cfg.enabled = true;
    cfg.short_span_interval = 12;
    check(cfg.effective_interval() == 12, "short-span opt-in effective_interval == 12");
    auto s = cfg.sanitized();
    check(s.short_span_interval == 12, "sanitized short_span_interval keeps 12");
    check(s.effective_interval() == 12, "sanitized effective_interval keeps 12");

    Ak5Config lo;
    lo.short_span_interval = 1; // below min but enabled
    check(lo.sanitized().short_span_interval == kShortSpanIntervalMin, "short-span <8 clamps to 8");
    check(lo.sanitized().effective_interval() == kShortSpanIntervalMin, "short-span <8 effective clamps to 8");

    Ak5Config hi;
    hi.short_span_interval = 999;
    check(hi.sanitized().short_span_interval == kShortSpanIntervalMax, "short-span >64 clamps to 64");
    check(hi.sanitized().effective_interval() == kShortSpanIntervalMax, "short-span >64 effective clamps to 64");

    // Explicit contract cases.
    check(snapshot_coverage_guaranteed(256, 12) == false, "coverage guaranteed(256,12) == false");
    check(snapshot_coverage_guaranteed(12, 12) == true, "coverage guaranteed(12,12) == true");
    check(snapshot_coverage_guaranteed(8, 12) == true, "coverage guaranteed(8,12) == true");
    check(snapshot_coverage_guaranteed(13, 12) == false, "coverage guaranteed(13,12) == false");
    check(snapshot_coverage_guaranteed(0, 12) == false, "coverage guaranteed(0,12) == false");
    check(snapshot_coverage_guaranteed(12, 0) == false, "coverage guaranteed(12,0) == false");

    // Ring accepts short-span programming.
    hf::nemochonk::ak5::Ak5Gdp3SnapshotRing ring;
    ring.set_interval(12);
    check(ring.interval() == 12, "ring.set_interval accepts short-span 12");
    ring.set_interval(1024);
    check(ring.interval() == 1024, "ring.set_interval preserves legacy 1024");
}

// ---------------------------------------------------------------------------
// 2. AlarmRewindConfig Φ monotone descent + token_bound
// ---------------------------------------------------------------------------
void test_alarm_rewind_phi() {
    AlarmRewindConfig cfg;
    check(cfg.min_forward_progress == 12, "AlarmRewindConfig min_forward_progress == 12");
    check(cfg.t_max == 240, "AlarmRewindConfig t_max == 240");
    check(cfg.max_rewinds == 3, "AlarmRewindConfig max_rewinds == 3");
    check(cfg.max_span == 64, "AlarmRewindConfig max_span == 64");
    check(cfg.token_bound() == 432, "token_bound == 240 + 3*64 == 432");
    check(cfg.token_bound() == cfg.t_max + cfg.max_rewinds * cfg.max_span, "token_bound formula");
    check(cfg.within_token_bound(432), "within_token_bound(432)");
    check(!cfg.within_token_bound(433), "not within_token_bound(433)");

    // Φ(pos, r) = (t_max-pos) + r*(max_span+1)
    const int64_t phi0 = cfg.phi(0, 3);
    check(phi0 == static_cast<int64_t>(240) + static_cast<int64_t>(3) * static_cast<int64_t>(65),
          "phi(0,3) == 240 + 3*65");

    // Forward progress step: pos increases, rewinds unchanged => ΔΦ = -delta_pos <= -1
    {
        const int pos_before = 100;
        const int r_before = 3;
        const int pos_after = 112; // +12
        const int r_after = 3;
        const int64_t d = cfg.phi(pos_after, r_after) - cfg.phi(pos_before, r_before);
        check(d == -12, "forward +12 => delta_phi == -12");
        check(cfg.phi_descent_guard(pos_before, r_before, pos_after, r_after), "forward step guard accepts");
    }

    // Rewind step: pos goes back by at most max_span, rewinds decreases by 1.
    // ΔΦ = (pos_before - pos_after) - (max_span+1) <= max_span - (max_span+1) = -1
    {
        const int pos_before = 120;
        const int r_before = 2;
        const int pos_after = 56; // rewind by 64 (max_span)
        const int r_after = 1;
        const int64_t d = cfg.phi(pos_after, r_after) - cfg.phi(pos_before, r_before);
        check(d == -1, "max-span rewind => delta_phi == -1");
        check(cfg.phi_descent_guard(pos_before, r_before, pos_after, r_after), "max-span rewind guard accepts");
    }
    {
        // Smaller rewind (better)
        const int pos_before = 120;
        const int r_before = 2;
        const int pos_after = 100; // rewind by 20
        const int r_after = 1;
        const int64_t d = cfg.phi(pos_after, r_after) - cfg.phi(pos_before, r_before);
        check(d == -45, "small rewind => delta_phi == -45");
        check(cfg.phi_descent_guard(pos_before, r_before, pos_after, r_after), "small rewind guard accepts");
    }
    {
        // Forward + rewind in same accounting step (worst legal case): net forward -max_span, rewind -1
        const int pos_before = 100;
        const int r_before = 3;
        const int pos_after = 36;  // -64
        const int r_after = 2;     // -1 rewind
        const int64_t d = cfg.phi(pos_after, r_after) - cfg.phi(pos_before, r_before);
        check(d == -1, "worst-case rewind step delta_phi == -1");
        check(cfg.phi_descent_guard(pos_before, r_before, pos_after, r_after), "worst-case rewind guard accepts");
    }

    // Monotone over a full legal trace.
    {
        int pos = 0;
        int r = 3;
        int64_t prev = cfg.phi(pos, r);
        // 10 forward blocks of 12
        for (int i = 0; i < 10; ++i) {
            pos += 12;
            int64_t cur = cfg.phi(pos, r);
            check(cur - prev <= -1, "trace forward step has delta_phi <= -1");
            prev = cur;
        }
        // rewind by 12
        pos -= 12;
        r -= 1;
        int64_t cur = cfg.phi(pos, r);
        check(cur - prev <= -1, "trace rewind step has delta_phi <= -1");
        prev = cur;
        // more forward
        for (int i = 0; i < 5; ++i) {
            pos += 12;
            cur = cfg.phi(pos, r);
            check(cur - prev <= -1, "trace post-rewind forward step has delta_phi <= -1");
            prev = cur;
        }
        check(cfg.within_token_bound(pos), "trace stays within token_bound");
    }
}

// ---------------------------------------------------------------------------
// 3. JSON tool-call prefix DFA
// ---------------------------------------------------------------------------

static JsonToolCallSchema make_tool_schema() {
    JsonToolCallSchema s;
    s.allowed_top_level_keys = {"name", "arguments"};
    s.top_level_key_types = {
        {"name", JsonValueType::String},
        {"arguments", JsonValueType::Object},
    };
    s.require_top_level_object = true;
    return s;
}

static void assert_json_valid_at_every_byte_boundary(const std::string& sample, const JsonToolCallSchema& schema,
                                                     const char* name) {
    // Byte-by-byte feed.
    {
        JsonToolCallPrefixDFA dfa(schema);
        for (size_t i = 0; i < sample.size(); ++i) {
            auto r = dfa.feed_token(static_cast<int64_t>(i), std::string_view(&sample[i], 1));
            if (r.status != OracleStatus::ValidPrefix) {
                std::fprintf(stderr, "[FAIL] %s: byte-by-byte went Dead at byte %zu\n", name, i);
                ++g_failures;
                ++g_checks;
                return;
            }
            ++g_checks;
        }
        check(dfa.result().status == OracleStatus::ValidPrefix, name);
    }
    // Two-chunk split at every boundary.
    for (size_t split = 0; split <= sample.size(); ++split) {
        JsonToolCallPrefixDFA dfa(schema);
        std::string a = sample.substr(0, split);
        std::string b = sample.substr(split);
        auto r1 = dfa.feed_token(0, std::string_view(a.data(), a.size()));
        if (r1.status != OracleStatus::ValidPrefix) {
            std::fprintf(stderr, "[FAIL] %s: split at %zu went Dead on first chunk\n", name, split);
            ++g_failures; ++g_checks; continue;
        }
        auto r2 = dfa.feed_token(1, std::string_view(b.data(), b.size()));
        if (r2.status != OracleStatus::ValidPrefix) {
            std::fprintf(stderr, "[FAIL] %s: split at %zu went Dead on second chunk\n", name, split);
            ++g_failures; ++g_checks; continue;
        }
        ++g_checks;
    }
    // Whole-string single token.
    {
        JsonToolCallPrefixDFA dfa(schema);
        auto r = dfa.feed_token(42, std::string_view(sample.data(), sample.size()));
        check(r.status == OracleStatus::ValidPrefix, name);
    }
}

static void test_json_zero_fp_valid() {
    const JsonToolCallSchema schema = make_tool_schema();

    const std::vector<std::string> valid = {
        R"({"name":"read_file","arguments":{"path":"foo.txt"}})",
        R"({"name":"bash","arguments":{"command":"echo hello"}})",
        R"({"name":"tool","arguments":{}})",
        R"({"arguments":{"x":1},"name":"t"})",
        R"({"name":"t","arguments":{"nested":{"a":[1,2,3],"b":true,"c":false,"d":null}}})",
        R"({"name":"t","arguments":{"s":"line\nwith\tescapes\"and\\slash\/"}})",
        R"({"name":"t","arguments":{"u":"\u0041\u00e9"}})",
        R"({"name":"t","arguments":{"n":-12.5e+2}})",
        R"({"name":"t","arguments":{"n":0}})",
        R"({"name":"t","arguments":{"n":0.0}})",
        R"({"name":"t","arguments":{"n":-0}})",
        R"({"name":"t","arguments":{"arr":[{"k":"v"},[[]],-1,0,1.0e-3]}})",
        R"(  {  "name"  :  "t"  ,  "arguments"  :  {  }  }  )",
        R"({"name":"t","arguments":{"empty":"","arr":[],"obj":{}}})",
    };

    for (size_t i = 0; i < valid.size(); ++i) {
        std::string label = std::string("json valid #") + std::to_string(i);
        assert_json_valid_at_every_byte_boundary(valid[i], schema, label.c_str());
    }
}

static void test_json_zero_fp_open_prefixes() {
    // Open strings/objects/arrays/numbers/literals ALWAYS VALID_PREFIX.
    const JsonToolCallSchema schema = make_tool_schema();
    const std::vector<std::string> open_prefixes = {
        "{",
        R"({"name")",
        R"({"name":)",
        R"({"name":"read)",
        R"({"name":"read_file")",
        R"({"name":"read_file",)",
        R"({"name":"read_file","arguments")",
        R"({"name":"read_file","arguments":)",
        R"({"name":"read_file","arguments":{)",
        R"({"name":"read_file","arguments":{"path":")",
        R"({"name":"read_file","arguments":{"path":"foo)",
        R"({"name":"t","arguments":{"a":[)",
        R"({"name":"t","arguments":{"a":[1,)",
        R"({"name":"t","arguments":{"a":[1)",
        R"({"name":"t","arguments":{"n":-)",
        R"({"name":"t","arguments":{"n":0.)",
        R"({"name":"t","arguments":{"n":1e)",
        R"({"name":"t","arguments":{"n":1e+)",
        R"({"name":"t","arguments":{"n":1e-)",
        R"({"name":"t","arguments":{"b":t)",
        R"({"name":"t","arguments":{"b":tr)",
        R"({"name":"t","arguments":{"b":tru)",
        R"({"name":"t","arguments":{"b":f)",
        R"({"name":"t","arguments":{"b":fa)",
        R"({"name":"t","arguments":{"b":fal)",
        R"({"name":"t","arguments":{"b":fals)",
        R"({"name":"t","arguments":{"b":n)",
        R"({"name":"t","arguments":{"b":nu)",
        R"({"name":"t","arguments":{"b":nul)",
    };
    for (size_t i = 0; i < open_prefixes.size(); ++i) {
        JsonToolCallPrefixDFA dfa(schema);
        auto r = feed_bytes(dfa, open_prefixes[i]);
        if (r.status != OracleStatus::ValidPrefix) {
            std::fprintf(stderr, "[FAIL] open prefix #%zu should be ValidPrefix: %s\n", i, open_prefixes[i].c_str());
            ++g_failures;
        }
        ++g_checks;
    }
}

static void test_json_catches_invalid() {
    const JsonToolCallSchema schema = make_tool_schema();

    struct Case { std::string text; const char* name; };
    const std::vector<Case> bad = {
        {R"({"name":"t","arguments":{"x":NaN}})", "NaN literal"},
        {R"({"name":"t","arguments":{"x":Infinity}})", "Infinity literal"},
        {R"({"name":"t","arguments":{"x":-Infinity}})", "-Infinity literal"},
        {R"({"name":"t","arguments":{"a":1,}})", "trailing comma in object"},
        {R"({"name":"t","arguments":{"a":[1,]}})", "trailing comma in array"},
        {R"({"name":"t","arguments":{"a":"bad\q"}})", "bad escape"},
        {R"({"name":"t","arguments":{"a":"\u12"}})", "bad unicode escape short"},
        {R"({"name":"t","arguments":{"a":"\u12GZ"}})", "bad unicode escape non-hex"},
        {R"({"evil":1})", "disallowed top-level key"},
        {R"({"name":123})", "wrong value type on 1st char (name expects string)"},
        {R"({"name":"t","arguments":[]})", "wrong value type on 1st char (arguments expects object)"},
        {R"({"name":"t","arguments":{"n":01}})", "leading zero"},
        {R"({"name":"t","arguments":{"n":-01}})", "negative leading zero"},
        {R"({"name":"t","arguments":{"n":1.}})", "incomplete number then delimiter"},
        {R"({"name":"t","arguments":{"n":1e}})", "incomplete exponent then delimiter"},
        {R"({"name":"t","arguments":{"n":1e+}})", "incomplete exponent sign then delimiter"},
        {R"({"name":"t","arguments":{}} extra)", "trailing garbage"},
        {"{\"name\":\"t\",\"arguments\":{}})", "trailing garbage after top-level close"},
        // double comma
        {R"({"name":"t",,"arguments":{}})", "double comma"},
        // missing colon
        {R"({"name" "t"})", "missing colon"},
        // unescaped control char
        {std::string("{\"name\":\"t\",\"arguments\":{\"a\":\"bad") + std::string(1, '\x01') + "\"}}", "unescaped control char"},
        // literal mismatch
        {R"({"name":"t","arguments":{"a":truX}})", "literal mismatch true"},
        {R"({"name":"t","arguments":{"a":fals}})", "literal mismatch false"},
        {R"({"name":"t","arguments":{"a":nul}})", "literal mismatch null"},
    };

    for (const auto& c : bad) {
        JsonToolCallPrefixDFA dfa(schema);
        auto r = feed_bytes(dfa, c.text);
        if (r.status != OracleStatus::Dead) {
            std::fprintf(stderr, "[FAIL] JSON should be Dead: %s\n", c.name);
            ++g_failures;
        }
        ++g_checks;

        // Also verify reset_and_replay gives same result.
        auto toks = tokenize_bytes(c.text);
        JsonToolCallPrefixDFA dfa2(schema);
        auto rr = dfa2.reset_and_replay(toks);
        if (rr.status != OracleStatus::Dead) {
            std::fprintf(stderr, "[FAIL] JSON replay should be Dead: %s\n", c.name);
            ++g_failures;
        }
        ++g_checks;
    }
}

static void test_json_dead_is_absorbing() {
    const JsonToolCallSchema schema = make_tool_schema();
    JsonToolCallPrefixDFA dfa(schema);
    auto r1 = dfa.feed_token(0, std::string_view("{\"evil\":1}", 10));
    check(r1.status == OracleStatus::Dead, "json dead on disallowed key");
    const int32_t bad_pos = r1.first_bad_token_pos;
    const int64_t bad_id = r1.ban_token_id;
    auto r2 = dfa.feed_token(99, std::string_view("more", 4));
    check(r2.status == OracleStatus::Dead, "json dead is absorbing");
    check(r2.first_bad_token_pos == bad_pos, "json dead keeps first_bad_token_pos");
    check(r2.ban_token_id == bad_id, "json dead keeps ban_token_id");
}

static void test_json_targeted() {
    // No schema: any key allowed.
    {
        JsonToolCallPrefixDFA dfa;
        auto r = feed_bytes(dfa, R"({"any":"thing","nested":[1]})");
        check(r.status == OracleStatus::ValidPrefix, "no-schema accepts any key");
    }
    // reset_and_replay
    {
        JsonToolCallSchema schema = make_tool_schema();
        std::vector<std::pair<int64_t, std::string>> toks = {
            {10, "{\"name\":\"t\","},
            {11, "\"arguments\":{"},
            {12, "}}"},
        };
        JsonToolCallPrefixDFA dfa(schema);
        auto r = dfa.reset_and_replay(toks);
        check(r.status == OracleStatus::ValidPrefix, "reset_and_replay valid");
        // Replay a bad one
        std::vector<std::pair<int64_t, std::string>> bad = {
            {7, "{\"name\":"},
            {8, "123}"},
        };
        auto r2 = dfa.reset_and_replay(bad);
        check(r2.status == OracleStatus::Dead, "reset_and_replay bad detects");
        check(r2.ban_token_id == 8, "reset_and_replay bad ban_token_id");
        check(r2.first_bad_token_pos == 1, "reset_and_replay bad first_bad_token_pos");
    }
    // Wrong type at top level (not object) when require_top_level_object=true
    {
        JsonToolCallSchema schema = make_tool_schema();
        JsonToolCallPrefixDFA dfa(schema);
        auto r = feed_bytes(dfa, "[1,2]");
        check(r.status == OracleStatus::Dead, "top-level array rejected when object required");
    }
    // NaN/Infinity are illegal tokens (start with N/I which are not valid JSON literal starts)
    {
        JsonToolCallSchema schema = make_tool_schema();
        JsonToolCallPrefixDFA dfa(schema);
        auto r = feed_bytes(dfa, R"({"name":"t","arguments":{"x":NaN}})");
        check(r.status == OracleStatus::Dead, "NaN rejected");
    }
    {
        JsonToolCallSchema schema = make_tool_schema();
        JsonToolCallPrefixDFA dfa(schema);
        auto r = feed_bytes(dfa, R"({"name":"t","arguments":{"x":nan}})");
        check(r.status == OracleStatus::Dead, "nan (lowercase) rejected as literal mismatch");
    }
}

// ---------------------------------------------------------------------------
// 4. Lean 4 forbidden-keyword DFA
// ---------------------------------------------------------------------------

static void assert_lean_valid_at_every_byte_boundary(const std::string& sample, LeanOracleMode mode,
                                                     const char* name) {
    // Byte-by-byte.
    {
        LexedLean4ForbiddenKeywordDFA dfa(mode);
        for (size_t i = 0; i < sample.size(); ++i) {
            auto r = dfa.feed_token(static_cast<int64_t>(i), std::string_view(&sample[i], 1));
            if (r.status != OracleStatus::ValidPrefix) {
                std::fprintf(stderr, "[FAIL] %s: byte-by-byte went Dead at byte %zu (char=%02x)\n",
                             name, i, static_cast<unsigned char>(sample[i]));
                ++g_failures;
                ++g_checks;
                return;
            }
            ++g_checks;
        }
        check(dfa.result().status == OracleStatus::ValidPrefix, name);
    }
    // Two-chunk split at every boundary.
    for (size_t split = 0; split <= sample.size(); ++split) {
        LexedLean4ForbiddenKeywordDFA dfa(mode);
        std::string a = sample.substr(0, split);
        std::string b = sample.substr(split);
        auto r1 = dfa.feed_token(0, std::string_view(a.data(), a.size()));
        if (r1.status != OracleStatus::ValidPrefix) {
            std::fprintf(stderr, "[FAIL] %s: split %zu first chunk Dead\n", name, split);
            ++g_failures; ++g_checks; continue;
        }
        auto r2 = dfa.feed_token(1, std::string_view(b.data(), b.size()));
        if (r2.status != OracleStatus::ValidPrefix) {
            std::fprintf(stderr, "[FAIL] %s: split %zu second chunk Dead\n", name, split);
            ++g_failures; ++g_checks; continue;
        }
        ++g_checks;
    }
}

static void test_lean_zero_fp_valid_code_only() {
    const auto mode = LeanOracleMode::CodeOnly;
    const std::vector<std::string> valid = {
        // "sorry" in string is OK in code_only
        "def msg : String := \"sorry\"\n#eval msg\n",
        // sorry_helper is an identifier, not keyword
        "def sorry_helper := 1\ndef admit2 := 2\ndef axiom' := 3\n",
        // during/separate/ratio contain forbidden substrings but are not keywords
        "def during := 1\ndef separate := 2\ndef ratio := 3\ndef separation := 4\n",
        // nested block comments with sorry inside (ignored in code_only)
        "/- /- sorry admit axiom -/ still comment -/\ndef ok := 1\n",
        // line comment with sorry (ignored in code_only)
        "-- sorry admit axiom import\n def ok := 1\n",
        // import not at line start
        "open importFoo\n#check Nat\n",
        // normal lean
        "theorem t : True := by\n  trivial\n",
        // identifier with apostrophe
        "def foo' := sorry_helper\n",
        // string with escapes
        "def s := \"a \\\"sorry\\\" b\"\n",
        // import as part of identifier
        "def myimport := 1\ndef importAll := 2\n",
    };
    for (size_t i = 0; i < valid.size(); ++i) {
        std::string label = std::string("lean code_only valid #") + std::to_string(i);
        assert_lean_valid_at_every_byte_boundary(valid[i], mode, label.c_str());
    }
}

static void test_lean_zero_fp_valid_strict_raw_comments() {
    const auto mode = LeanOracleMode::StrictRawComments;
    // In strict_raw_comments: keywords forbidden in comments too, but strings still ignored.
    // "sorry" in strings is 0% FP (ignore_string_literals=True default).
    const std::vector<std::string> valid = {
        "def msg : String := \"sorry\"\n#eval msg\n",
        "def sorry_helper := 1\ndef admit2 := 2\ndef axiom' := 3\n",
        "def during := 1\ndef separate := 2\ndef ratio := 3\ndef separation := 4\n",
        // comments without forbidden keywords are fine
        "/- a nice comment -/\ndef ok := 1\n",
        "-- a comment\ndef ok := 1\n",
        "/- nested /- still fine -/ ok -/\ndef ok := 1\n",
        "theorem t : True := by\n  trivial\n",
        "def foo' := sorry_helper\n",
        "open importFoo\n#check Nat\n",
        "def s := \"a \\\"sorry\\\" b\"\n",
    };
    for (size_t i = 0; i < valid.size(); ++i) {
        std::string label = std::string("lean strict valid #") + std::to_string(i);
        assert_lean_valid_at_every_byte_boundary(valid[i], mode, label.c_str());
    }
}

static void test_lean_chunk_boundary_sorry_helper() {
    // "sorr" + "y_helper" has 0 % FP (waiting at chunk end mid-identifier).
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r1 = dfa.feed_token(0, std::string_view("def sorr", 8));
        check(r1.status == OracleStatus::ValidPrefix, "sorr prefix is ValidPrefix");
        auto r2 = dfa.feed_token(1, std::string_view("y_helper := 1\n", 14));
        check(r2.status == OracleStatus::ValidPrefix, "sorr+y_helper is ValidPrefix (0% FP)");
    }
    // Also split "sorry" at every internal boundary followed by identifier continuation.
    {
        // "sorry_helper" split at every point
        const std::string s = "sorry_helper";
        for (size_t split = 0; split <= s.size(); ++split) {
            LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
            dfa.feed_token(0, std::string_view(s.data(), split));
            auto r = dfa.feed_token(1, std::string_view(s.data() + split, s.size() - split));
            if (r.status != OracleStatus::ValidPrefix) {
                std::fprintf(stderr, "[FAIL] sorry_helper split at %zu went Dead\n", split);
                ++g_failures;
            }
            ++g_checks;
        }
    }
    // "sorry" alone at chunk end then space => should be Dead on boundary.
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r1 = dfa.feed_token(0, std::string_view("sorry", 5));
        // At end of chunk, mid-identifier that is exactly "sorry" - must NOT be dead yet (could become sorry_helper).
        check(r1.status == OracleStatus::ValidPrefix, "sorry at chunk end is ValidPrefix (could extend)");
        auto r2 = dfa.feed_token(1, std::string_view(" ", 1));
        check(r2.status == OracleStatus::Dead, "sorry + space boundary => Dead");
    }
    // "sorry" followed by newline in same token
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r = dfa.feed_token(0, std::string_view("sorry\n", 6));
        check(r.status == OracleStatus::Dead, "sorry+newline => Dead");
    }
}

static void test_lean_catches_forbidden() {
    struct Case { std::string text; LeanOracleMode mode; const char* name; };
    const std::vector<Case> bad = {
        {"theorem bad : False := by sorry\n", LeanOracleMode::CodeOnly, "sorry in code"},
        {"theorem bad : False := by admit\n", LeanOracleMode::CodeOnly, "admit in code"},
        {"axiom bad : False\n", LeanOracleMode::CodeOnly, "axiom in code"},
        {"import Foo\n", LeanOracleMode::CodeOnly, "line-start import"},
        {"  import Foo\n", LeanOracleMode::CodeOnly, "indented line-start import"},
        {"\timport Foo\n", LeanOracleMode::CodeOnly, "tab-indented line-start import"},
        {"def x := 1\nimport Foo\n", LeanOracleMode::CodeOnly, "line-start import after newline"},
        // strict_raw_comments catches in comments too
        {"-- sorry\n", LeanOracleMode::StrictRawComments, "sorry in line comment (strict)"},
        {"/- sorry -/\n", LeanOracleMode::StrictRawComments, "sorry in block comment (strict)"},
        {"/- /- sorry -/ -/\n", LeanOracleMode::StrictRawComments, "sorry in nested block comment (strict)"},
        {"/- admit -/\n", LeanOracleMode::StrictRawComments, "admit in block comment (strict)"},
        {"/- axiom -/\n", LeanOracleMode::StrictRawComments, "axiom in block comment (strict)"},
        // but substrings must not be caught
    };

    for (const auto& c : bad) {
        LexedLean4ForbiddenKeywordDFA dfa(c.mode);
        auto r = feed_bytes(dfa, c.text);
        if (r.status != OracleStatus::Dead) {
            std::fprintf(stderr, "[FAIL] Lean should be Dead: %s\n", c.name);
            ++g_failures;
        }
        ++g_checks;
    }

    // Substring safety (must NOT be Dead)
    const std::vector<Case> safe = {
        {"def during := 1\n", LeanOracleMode::CodeOnly, "during not sorry"},
        {"def separate := 1\n", LeanOracleMode::CodeOnly, "separate not admit? (has 'separ' not 'admit')"},
        {"def ratio := 1\n", LeanOracleMode::CodeOnly, "ratio not axiom?"},
        {"def importAll := 1\n", LeanOracleMode::CodeOnly, "importAll not import"},
        {"def myimport := 1\n", LeanOracleMode::CodeOnly, "myimport not import"},
        {"open Foo\nimportBar\n", LeanOracleMode::CodeOnly, "importBar mid-token"},
        // strict mode: substrings in comments also safe
        {"/- during separate ratio -/\n", LeanOracleMode::StrictRawComments, "substrings in comment strict"},
        {"-- during separate ratio\n", LeanOracleMode::StrictRawComments, "substrings in line comment strict"},
    };
    for (const auto& c : safe) {
        LexedLean4ForbiddenKeywordDFA dfa(c.mode);
        auto r = feed_bytes(dfa, c.text);
        if (r.status != OracleStatus::ValidPrefix) {
            std::fprintf(stderr, "[FAIL] Lean should be ValidPrefix: %s\n", c.name);
            ++g_failures;
        }
        ++g_checks;
    }
}

static void test_lean_code_only_ignores_comments_and_strings() {
    // code_only: sorry/admit/axiom inside comments/strings are ignored.
    const std::vector<std::string> ok = {
        "-- sorry\n",
        "/- sorry -/\n",
        "/- /- admit -/ axiom -/\n",
        "def s := \"sorry admit axiom\"\n",
        "/-\nsorry\n-/\ndef ok := 1\n",
    };
    for (size_t i = 0; i < ok.size(); ++i) {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r = feed_bytes(dfa, ok[i]);
        if (r.status != OracleStatus::ValidPrefix) {
            std::fprintf(stderr, "[FAIL] code_only should ignore #%zu\n", i);
            ++g_failures;
        }
        ++g_checks;
    }
}

static void test_lean_targeted() {
    // Dead is absorbing.
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r1 = dfa.feed_token(5, std::string_view("sorry\n", 6));
        check(r1.status == OracleStatus::Dead, "lean dead on sorry");
        check(r1.first_bad_token_pos == 0, "lean dead pos is 0");
        check(r1.ban_token_id == 5, "lean dead ban_token_id is 5");
        auto r2 = dfa.feed_token(6, std::string_view("more", 4));
        check(r2.status == OracleStatus::Dead, "lean dead absorbing");
        check(r2.ban_token_id == 5, "lean dead keeps ban_token_id");
    }

    // strict_raw_comments: string with "sorry" is still OK (ignore_string_literals=True default)
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::StrictRawComments);
        auto r = feed_bytes(dfa, "def s := \"sorry\"\n");
        check(r.status == OracleStatus::ValidPrefix, "strict mode ignores string literals");
    }

    // strict_raw_comments: import in comment is NOT caught (import only line-start in code)
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::StrictRawComments);
        auto r = feed_bytes(dfa, "-- import Foo\n");
        check(r.status == OracleStatus::ValidPrefix, "strict mode does not catch import in comment");
    }

    // import at line start after block comment+newline
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r = feed_bytes(dfa, "/- comment -/\nimport Foo\n");
        check(r.status == OracleStatus::Dead, "line-start import after block comment+newline");
    }

    // not line-start import after block comment on same line
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r = feed_bytes(dfa, "/- comment -/ import Foo\n");
        check(r.status == OracleStatus::ValidPrefix, "import after block comment on same line is not line-start");
    }

    // sorry at start of file
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r = feed_bytes(dfa, "sorry");
        // "sorry" at end of chunk with no boundary - valid prefix (could become sorry_helper)
        check(r.status == OracleStatus::ValidPrefix, "sorry at EOF-chunk-end is valid prefix (no boundary)");
    }
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r = feed_bytes(dfa, "sorry\n");
        check(r.status == OracleStatus::Dead, "sorry followed by newline is dead");
    }

    // axiom at boundary
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r = feed_bytes(dfa, "axiom Foo : Type\n");
        check(r.status == OracleStatus::Dead, "axiom keyword caught");
    }

    // admit at boundary
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r = feed_bytes(dfa, "admit\n");
        check(r.status == OracleStatus::Dead, "admit keyword caught");
    }

    // block comment nesting
    {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r = feed_bytes(dfa, "/- /- /- sorry -/ -/ -/\ndef ok := 1\n");
        check(r.status == OracleStatus::ValidPrefix, "deeply nested block comments ignored in code_only");
    }

    // reset_and_replay
    {
        std::vector<std::pair<int64_t, std::string>> toks = {
            {1, "def x := "},
            {2, "sorr"},
            {3, "y_helper\n"},
        };
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        auto r = dfa.reset_and_replay(toks);
        check(r.status == OracleStatus::ValidPrefix, "lean reset_and_replay across boundary");
    }
}

// ---------------------------------------------------------------------------
// 5. Settings registry
// ---------------------------------------------------------------------------
static void test_settings_registry() {
    const auto& defs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dupes = 0;
    for (const auto& d : defs) {
        if (!seen.insert(d.name).second) {
            std::fprintf(stderr, "[FAIL] duplicate setting: %s\n", d.name);
            ++dupes;
        }
    }
    check(dupes == 0, "settings_registry has 0 duplicate entries");

    auto find_def = [&](const char* name) -> const hf::settings::Spec* {
        for (const auto& d : defs) {
            if (std::strcmp(d.name, name) == 0) return &d;
        }
        return nullptr;
    };

    const auto* ak5 = find_def("NEFON_AK5_GDP3_EXCISION_RING");
    check(ak5 != nullptr && ak5->type == hf::settings::Type::Bool &&
              std::strcmp(ak5->default_value, "0") == 0,
          "NEFON_AK5_GDP3_EXCISION_RING registered Bool default 0");

    const auto* interval = find_def("NEFON_AK5_RING_INTERVAL");
    check(interval != nullptr && interval->type == hf::settings::Type::Int &&
              std::strcmp(interval->default_value, "1024") == 0 &&
              interval->min_value == 256.0 && interval->max_value == 4096.0,
          "NEFON_AK5_RING_INTERVAL registered Int [256..4096] default 1024");

    const auto* short_span = find_def("NEFON_AK5_SHORT_SPAN_INTERVAL");
    check(short_span != nullptr, "NEFON_AK5_SHORT_SPAN_INTERVAL registered");
    if (short_span) {
        check(short_span->type == hf::settings::Type::Int, "NEFON_AK5_SHORT_SPAN_INTERVAL is Int");
        check(std::strcmp(short_span->default_value, "0") == 0, "NEFON_AK5_SHORT_SPAN_INTERVAL default \"0\"");
        check(short_span->min_value == 0.0, "NEFON_AK5_SHORT_SPAN_INTERVAL min 0");
        check(short_span->max_value == 64.0, "NEFON_AK5_SHORT_SPAN_INTERVAL max 64");
    }
}

// ---------------------------------------------------------------------------
// 6. CPU micro-benchmark: per-12-token-block feed latency << 0.3 ms
// ---------------------------------------------------------------------------
static void test_cpu_microbenchmark() {
    // Build a representative 12-token JSON tool-call block and a 12-token Lean block.
    const std::vector<std::pair<int64_t, std::string>> json_tokens = {
        {1, "{"}, {2, "\"name\""}, {3, ":"}, {4, "\"bash\""}, {5, ","},
        {6, "\"arguments\""}, {7, ":"}, {8, "{"}, {9, "\"command\""}, {10, ":"},
        {11, "\"echo hi\""}, {12, "}}"}
    };
    const std::vector<std::pair<int64_t, std::string>> lean_tokens = {
        {1, "def "}, {2, "hello"}, {3, " : "}, {4, "String"}, {5, " := "},
        {6, "\"world\""}, {7, "\n"}, {8, "#eval "}, {9, "hello"}, {10, "\n"},
        {11, "theorem "}, {12, "t : True := by trivial\n"}
    };

    const int iters = 20000;

    // JSON benchmark
    volatile uint64_t sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        JsonToolCallPrefixDFA dfa(make_tool_schema());
        for (const auto& tok : json_tokens) {
            auto r = dfa.feed_token(tok.first, std::string_view(tok.second.data(), tok.second.size()));
            sink += static_cast<uint64_t>(r.status);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const double json_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters);
    const double json_ms = json_ns / 1e6;

    // Lean benchmark
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        LexedLean4ForbiddenKeywordDFA dfa(LeanOracleMode::CodeOnly);
        for (const auto& tok : lean_tokens) {
            auto r = dfa.feed_token(tok.first, std::string_view(tok.second.data(), tok.second.size()));
            sink += static_cast<uint64_t>(r.status);
        }
    }
    auto t3 = std::chrono::steady_clock::now();
    const double lean_ns = std::chrono::duration<double, std::nano>(t3 - t2).count() / static_cast<double>(iters);
    const double lean_ms = lean_ns / 1e6;

    std::fprintf(stderr, "[BENCH] JSON 12-token block: %.6f ms (%.1f ns)\n", json_ms, json_ns);
    std::fprintf(stderr, "[BENCH] Lean 12-token block: %.6f ms (%.1f ns)\n", lean_ms, lean_ns);
    std::fprintf(stderr, "[BENCH] sink=%llu\n", static_cast<unsigned long long>(sink));

    // Contract: < 0.3 ms per 12-token-block feed latency on Ryzen 7950X3D.
    // Use a generous ceiling for CI/ASan builds but still well under 0.3ms on target.
    check(json_ms < 0.3, "JSON 12-token-block feed latency < 0.3 ms");
    check(lean_ms < 0.3, "Lean 12-token-block feed latency < 0.3 ms");
    // Also report the stricter target.
    if (json_ms < 0.3 && lean_ms < 0.3) {
        std::fprintf(stderr, "[BENCH] PASS: both < 0.3 ms (target Ryzen 7950X3D)\n");
    }
}

} // namespace

int main() {
    test_ak5_legacy_default_unchanged();
    test_ak5_short_span_opt_in();
    test_alarm_rewind_phi();
    test_json_zero_fp_valid();
    test_json_zero_fp_open_prefixes();
    test_json_catches_invalid();
    test_json_dead_is_absorbing();
    test_json_targeted();
    test_lean_zero_fp_valid_code_only();
    test_lean_zero_fp_valid_strict_raw_comments();
    test_lean_chunk_boundary_sorry_helper();
    test_lean_catches_forbidden();
    test_lean_code_only_ignores_comments_and_strings();
    test_lean_targeted();
    test_settings_registry();
    test_cpu_microbenchmark();

    std::fprintf(stderr, "W133-C AK5 monotone oracle CPU: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
