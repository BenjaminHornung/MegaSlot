// Wave-107 Track-2 CPU unit test: Live-Fund #3
// Quoted [/THINK] leak in reasoning + never emit stray special [/THINK] token in visible content.
// Build & run (0% GPU):
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -pthread
//       -I nefon/include -I nefon/third_party
//       nefon/tests/test_w107_t2_think_quoted_close_cpu.cpp
//       nefon/csrc/nemochonk/nemochonk_chat.cpp
//       nefon/csrc/tokenizer/tekken_tokenizer.cpp
//       -lpcre2-8 -o /tmp/test_w107_t2_think_quoted_close_cpu && /tmp/test_w107_t2_think_quoted_close_cpu

#include "env_compat.hpp"
#include "json.hpp"
#include "nemochonk_chat.hpp"
#include "settings_registry.hpp"
#include "tekken_tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

using hf::nemochonk::Mistral5StreamParser;
using hf::nemochonk::TekkenTokenizer;
using hf::nemochonk::ThinkQuotedCloseGuard;
using hf::nemochonk::think_quoted_close_guard_enabled;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

std::string make_synthetic_tekken_json() {
    nlohmann::json root;
    root["config"] = {
        {"pattern",
         "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
         "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
         "|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
        {"default_num_special_tokens", 1000},
        {"default_vocab_size", 1300},
        {"version", "v15"}
    };
    root["special_tokens"] = nlohmann::json::array({
        {{"rank", 0},  {"token_str", "<unk>"}},
        {{"rank", 1},  {"token_str", "<s>"}},
        {{"rank", 2},  {"token_str", "</s>"}},
        {{"rank", 3},  {"token_str", "[INST]"}},
        {{"rank", 4},  {"token_str", "[/INST]"}},
        {{"rank", 5},  {"token_str", "[AVAILABLE_TOOLS]"}},
        {{"rank", 6},  {"token_str", "[/AVAILABLE_TOOLS]"}},
        {{"rank", 7},  {"token_str", "[TOOL_RESULTS]"}},
        {{"rank", 8},  {"token_str", "[/TOOL_RESULTS]"}},
        {{"rank", 9},  {"token_str", "[TOOL_CALLS]"}},
        {{"rank", 17}, {"token_str", "[SYSTEM_PROMPT]"}},
        {{"rank", 18}, {"token_str", "[/SYSTEM_PROMPT]"}},
        {{"rank", 32}, {"token_str", "[ARGS]"}},
        {{"rank", 34}, {"token_str", "[THINK]"}},
        {{"rank", 35}, {"token_str", "[/THINK]"}},
        {{"rank", 36}, {"token_str", "[MODEL_SETTINGS]"}},
        {{"rank", 37}, {"token_str", "[/MODEL_SETTINGS]"}}
    });
    auto b64_byte = [](uint8_t byte_val) -> std::string {
        static constexpr char kB64[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out(4, '=');
        out[0] = kB64[(byte_val >> 2) & 0x3F];
        out[1] = kB64[(byte_val & 0x03) << 4];
        return out;
    };
    nlohmann::json vocab = nlohmann::json::array();
    for (int b = 0; b < 256; ++b) {
        vocab.push_back({{"rank", b}, {"token_bytes", b64_byte(static_cast<uint8_t>(b))}});
    }
    root["vocab"] = std::move(vocab);
    return root.dump();
}

void append_ascii_tokens(std::vector<int64_t>& ids, const TekkenTokenizer& tok, std::string_view text) {
    auto enc = tok.encode(std::string(text), false, false, false);
    ids.insert(ids.end(), enc.begin(), enc.end());
}

std::pair<std::string, std::string> run_feed_tokens(
    const TekkenTokenizer& tok,
    const std::vector<int64_t>& ids,
    bool start_in_think = false)
{
    Mistral5StreamParser sp(start_in_think);
    std::string r_acc, c_acc;
    for (int64_t tid : ids) {
        auto [r, c] = sp.feed_token(tid, tok);
        r_acc += r;
        c_acc += c;
    }
    auto [rf, cf] = sp.finish();
    r_acc += rf;
    c_acc += cf;
    return {r_acc, c_acc};
}

std::pair<std::string, std::string> run_feed_chunked(std::string_view raw, size_t chunk_sz) {
    Mistral5StreamParser sp(false);
    std::string r_acc, c_acc;
    for (size_t i = 0; i < raw.size(); i += chunk_sz) {
        const size_t n = std::min(chunk_sz, raw.size() - i);
        auto [r, c] = sp.feed(raw.substr(i, n));
        r_acc += r;
        c_acc += c;
    }
    auto [rf, cf] = sp.finish();
    r_acc += rf;
    c_acc += cf;
    return {r_acc, c_acc};
}

void test_settings_registry_and_env() {
    const auto& specs = hf::settings::registry();
    int found = 0;
    for (const auto& s : specs) {
        if (std::string_view(s.name) == "NEFON_THINK_QUOTED_CLOSE_GUARD") {
            ++found;
            check(s.type == hf::settings::Type::Bool,
                  "settings_registry NEFON_THINK_QUOTED_CLOSE_GUARD type is Bool");
            check(std::string_view(s.default_value) == "1",
                  "settings_registry NEFON_THINK_QUOTED_CLOSE_GUARD default is \"1\"");
        }
    }
    check(found == 1, "settings_registry registers NEFON_THINK_QUOTED_CLOSE_GUARD exactly once");

    hf::env::unset("NEFON_THINK_QUOTED_CLOSE_GUARD");
    check(think_quoted_close_guard_enabled(), "env unset defaults to enabled");
    hf::env::set("NEFON_THINK_QUOTED_CLOSE_GUARD", "0");
    check(!think_quoted_close_guard_enabled(), "env \"0\" disables guard");
    hf::env::set("NEFON_THINK_QUOTED_CLOSE_GUARD", "FALSE");
    check(!think_quoted_close_guard_enabled(), "env \"FALSE\" disables guard");
    hf::env::set("NEFON_THINK_QUOTED_CLOSE_GUARD", "off");
    check(!think_quoted_close_guard_enabled(), "env \"off\" disables guard");
    hf::env::set("NEFON_THINK_QUOTED_CLOSE_GUARD", "no");
    check(!think_quoted_close_guard_enabled(), "env \"no\" disables guard");
    hf::env::set("NEFON_THINK_QUOTED_CLOSE_GUARD", "1");
    check(think_quoted_close_guard_enabled(), "env \"1\" enables guard");
    hf::env::set("NEFON_THINK_QUOTED_CLOSE_GUARD", "true");
    check(think_quoted_close_guard_enabled(), "env \"true\" enables guard");
    hf::env::unset("NEFON_THINK_QUOTED_CLOSE_GUARD");
}

void test_live_reproducer(const TekkenTokenizer& tok) {
    // Variant 1: ASCII "[THINK]/" + special token id=35 + rest + real id=35 + "Final answer."
    std::vector<int64_t> ids;
    ids.push_back(tok.think_open_id());
    append_ascii_tokens(ids, tok, "- Theorem 2 dual-mode [THINK]/");
    ids.push_back(tok.think_close_id());
    append_ascii_tokens(ids, tok, " state machine safety... I'll inspect.");
    ids.push_back(tok.think_close_id());
    append_ascii_tokens(ids, tok, "Final answer.");

    const auto [rs, cs] = run_feed_tokens(tok, ids);
    const std::string expected_r = "- Theorem 2 dual-mode [THINK]/[/THINK] state machine safety... I'll inspect.";
    check(rs == expected_r, "live reproducer (feed_token ASCII [THINK]/): reasoning intact");
    check(cs == "Final answer.", "live reproducer (feed_token ASCII [THINK]/): clean content");
    check(cs.find("[/THINK]") == std::string::npos, "live reproducer: zero [/THINK] in content");

    // Variant 2: special token id=34 ("[THINK]") + "/" + special token id=35 ("[/THINK]")
    std::vector<int64_t> ids_sp;
    ids_sp.push_back(tok.think_open_id());
    append_ascii_tokens(ids_sp, tok, "- Theorem 2 dual-mode ");
    ids_sp.push_back(tok.think_open_id());
    append_ascii_tokens(ids_sp, tok, "/");
    ids_sp.push_back(tok.think_close_id());
    append_ascii_tokens(ids_sp, tok, " state machine safety... I'll inspect.");
    ids_sp.push_back(tok.think_close_id());
    append_ascii_tokens(ids_sp, tok, "Final answer.");

    const auto [rs2, cs2] = run_feed_tokens(tok, ids_sp);
    check(rs2 == expected_r, "live reproducer (feed_token special [THINK] id=34 + /): reasoning intact");
    check(cs2 == "Final answer.", "live reproducer (feed_token special [THINK] id=34 + /): clean content");

    // Variant 3: streaming feed() with chunk sizes 1, 3, and full string
    const std::string raw = "[THINK]" + expected_r + "[/THINK]Final answer.";
    for (size_t sz : {size_t(1), size_t(3), raw.size()}) {
        const auto [rc, cc] = run_feed_chunked(raw, sz);
        check(rc == expected_r && cc == "Final answer.",
              "live reproducer (chunked feed): reasoning intact and clean content");
    }

    // Variant 4: non-streaming decode_tokens_with_think_guard + parse_response
    const std::string decoded = Mistral5StreamParser::decode_tokens_with_think_guard(tok, ids);
    std::string pr, pc;
    nlohmann::json calls;
    Mistral5StreamParser::parse_response(decoded, pr, pc, calls, "call_");
    check(pr == expected_r, "live reproducer (non-stream parse_response): reasoning intact");
    check(pc == "Final answer.", "live reproducer (non-stream parse_response): clean content");
    check(calls.is_array() && calls.empty(), "live reproducer (non-stream): no bogus tool calls");

    const std::string decoded_sp = Mistral5StreamParser::decode_tokens_with_think_guard(tok, ids_sp);
    Mistral5StreamParser::parse_response(decoded_sp, pr, pc, calls, "call_");
    check(pr == expected_r && pc == "Final answer.",
          "live reproducer (non-stream special id=34): reasoning intact and clean content");
}

void test_tag_pair_and_quote_variants(const TekkenTokenizer& tok) {
    struct Case {
        const char* label;
        const char* before_quoted;
        const char* after_quoted;
        const char* answer;
    };
    const Case cases[] = {
        {"THINK]/", "mode THINK]/", " note", "Done."},
        {"[THINK/", "mode [THINK/", " note", "Done."},
        {"[THINK] /", "mode [THINK] /", " note", "Done."},
        {"[THINK]/ ", "mode [THINK]/ ", " note", "Done."},
        {"backtick", "check `", "` handling", "Done."},
        {"backtick odd 3rd", "see `a` and `", "` handling", "Done."},
        {"backtick tag pair", "`[THINK]/", "` pair", "Done."},
        {"double quote after space", "emit \"", "\" cleanly", "Done."},
        {"single quote after space", "emit '", "' cleanly", "Done."},
        {"double quote after paren", "(\"", "\")", "Done."},
        {"double quote after colon", "tag:\"", "\"", "Done."},
        {"double quote after equals", "tag=\"", "\"", "Done."},
        {"double quote at start of line", "\n\"", "\" here", "Done."},
        {"double quote at start of reasoning", "\"", "\" here", "Done."},
        {"double quote after tab", "\t\"", "\" here", "Done."},
    };
    for (const Case& tc : cases) {
        std::vector<int64_t> ids;
        ids.push_back(tok.think_open_id());
        append_ascii_tokens(ids, tok, tc.before_quoted);
        ids.push_back(tok.think_close_id());
        append_ascii_tokens(ids, tok, tc.after_quoted);
        ids.push_back(tok.think_close_id());
        append_ascii_tokens(ids, tok, tc.answer);

        const std::string exp_r = std::string(tc.before_quoted) + "[/THINK]" + tc.after_quoted;
        const auto [rs, cs] = run_feed_tokens(tok, ids);
        check(rs == exp_r && cs == tc.answer, tc.label);

        const std::string decoded = Mistral5StreamParser::decode_tokens_with_think_guard(tok, ids);
        std::string pr, pc;
        nlohmann::json calls;
        Mistral5StreamParser::parse_response(decoded, pr, pc, calls, "call_");
        check(pr == exp_r.substr(exp_r.find_first_not_of(" \t\r\n")) && pc == tc.answer, tc.label);
    }

    // Truncated reasoning right after quoted [/THINK] keeps everything in reasoning.
    std::vector<int64_t> trunc_ids;
    trunc_ids.push_back(tok.think_open_id());
    append_ascii_tokens(trunc_ids, tok, "handling `[THINK]/");
    trunc_ids.push_back(tok.think_close_id());
    append_ascii_tokens(trunc_ids, tok, "` unfinished");
    const auto [rt, ct] = run_feed_tokens(tok, trunc_ids);
    check(rt == "handling `[THINK]/[/THINK]` unfinished" && ct.empty(),
          "truncated reasoning after quoted [/THINK] stays in reasoning");
}

void test_false_positive_guards(const TekkenTokenizer& tok) {
    struct Case {
        const char* label;
        const char* reasoning;
        const char* answer;
    };
    const Case cases[] = {
        {"plain sentence", "The answer is 42.", "42"},
        {"even backticks on line", "Checked `foo.cpp`", "Fixed."},
        {"four backticks on line", "Checked `a` and `b`", "Fixed."},
        {"closing triple-backtick fence", "code\n```", "Fixed."},
        {"closing double quote after period", "He said \"ok.\"", "Done."},
        {"closing double quote after letter", "He said \"ok\"", "Done."},
        {"closing single quote after letter", "dogs'", "Done."},
        {"empty double quotes", "empty \"\"", "Done."},
        {"path ending with slash", "Check /tmp/foo/", "Done."},
        {"ratio ending with slash", "ratio a/b/", "Done."},
        {"lowercase think slash", "let's think/", "Done."},
        {"empty think block", "", "Answer."},
        {"closing quote on newline boundary", "line1 \"open\nline2\"", "Done."},
        {"backslash before quote", "emit \\\"", "Done."},
    };
    for (const Case& tc : cases) {
        std::vector<int64_t> ids;
        ids.push_back(tok.think_open_id());
        append_ascii_tokens(ids, tok, tc.reasoning);
        ids.push_back(tok.think_close_id());
        append_ascii_tokens(ids, tok, tc.answer);

        const auto [rs, cs] = run_feed_tokens(tok, ids);
        check(rs == tc.reasoning && cs == tc.answer, tc.label);

        const std::string decoded = Mistral5StreamParser::decode_tokens_with_think_guard(tok, ids);
        std::string pr, pc;
        nlohmann::json calls;
        Mistral5StreamParser::parse_response(decoded, pr, pc, calls, "call_");
        check(pr == tc.reasoning && pc == tc.answer, tc.label);
    }

    // Long (>64 byte) lines: tail truncation must not fabricate a start-of-line opening quote.
    {
        std::string long_close(80, 'a');
        long_close.push_back('"');
        ThinkQuotedCloseGuard g(true);
        g.observe_text(long_close);
        check(!g.should_suppress_close(), "long truncated line ending in closing quote closes normally");
    }
    {
        std::string long_open(80, 'a');
        long_open += " emit \"";
        ThinkQuotedCloseGuard g(true);
        g.observe_text(long_open);
        check(g.should_suppress_close(), "long truncated line ending in opening quote suppresses");
    }
    {
        std::string long_close_after_period(80, 'x');
        long_close_after_period += " said \"ok.\"";
        ThinkQuotedCloseGuard g(true);
        g.observe_text(long_close_after_period);
        check(!g.should_suppress_close(), "long line ending in said \"ok.\" closes normally");
    }
}

void test_part_a_stray_special_close_vs_literal_ascii(const TekkenTokenizer& tok) {
    // 1. Stray special id=35 in State::InContent (streaming feed_token).
    {
        std::vector<int64_t> ids;
        ids.push_back(tok.think_open_id());
        append_ascii_tokens(ids, tok, "Brief thought.");
        ids.push_back(tok.think_close_id());
        append_ascii_tokens(ids, tok, "Visible ");
        ids.push_back(tok.think_close_id()); // stray!
        append_ascii_tokens(ids, tok, "answer.");
        ids.push_back(tok.think_close_id()); // stray trailing!

        const auto [rs, cs] = run_feed_tokens(tok, ids);
        check(rs == "Brief thought." && cs == "Visible answer.",
              "Part A: stray special id=35 in InContent suppressed (feed_token)");

        const std::string decoded = Mistral5StreamParser::decode_tokens_with_think_guard(tok, ids);
        std::string pr, pc;
        nlohmann::json calls;
        Mistral5StreamParser::parse_response(decoded, pr, pc, calls, "call_");
        check(pr == "Brief thought." && pc == "Visible answer.",
              "Part A: stray special id=35 in InContent suppressed (decode_tokens_with_think_guard)");
    }

    // 2. Stray special id=35 in State::Init (no [THINK] emitted).
    {
        std::vector<int64_t> ids;
        ids.push_back(tok.think_close_id()); // stray before any content!
        append_ascii_tokens(ids, tok, "Direct answer.");
        ids.push_back(tok.think_close_id()); // stray after direct answer!

        const auto [rs, cs] = run_feed_tokens(tok, ids);
        check(rs.empty() && cs == "Direct answer.",
              "Part A: stray special id=35 in Init and direct content suppressed (feed_token)");

        const std::string decoded = Mistral5StreamParser::decode_tokens_with_think_guard(tok, ids);
        std::string pr, pc;
        nlohmann::json calls;
        Mistral5StreamParser::parse_response(decoded, pr, pc, calls, "call_");
        check(pr.empty() && pc == "Direct answer.",
              "Part A: stray special id=35 in Init and direct content suppressed (non-stream)");
    }

    // 3. Literal ASCII '[', '/', 'T', 'H', 'I', 'N', 'K', ']' as separate tokens in content MUST remain visible!
    {
        std::vector<int64_t> ids;
        ids.push_back(tok.think_open_id());
        append_ascii_tokens(ids, tok, "Spelling the tag.");
        ids.push_back(tok.think_close_id());
        const char* chars[] = {"[", "/", "T", "H", "I", "N", "K", "]"};
        for (const char* ch : chars) {
            append_ascii_tokens(ids, tok, ch);
        }
        const auto [rs, cs] = run_feed_tokens(tok, ids);
        check(rs == "Spelling the tag." && cs == "[/THINK]",
              "Part A: literal ASCII [/THINK] spelled as separate tokens in content is preserved (feed_token)");

        const std::string decoded = Mistral5StreamParser::decode_tokens_with_think_guard(tok, ids);
        std::string pr, pc;
        nlohmann::json calls;
        Mistral5StreamParser::parse_response(decoded, pr, pc, calls, "call_");
        check(pr == "Spelling the tag." && pc == "[/THINK]",
              "Part A: literal ASCII [/THINK] spelled as separate tokens in content is preserved (non-stream)");
    }

    // 4. Live reproducer + stray trailing id=35 combined.
    {
        std::vector<int64_t> ids;
        ids.push_back(tok.think_open_id());
        append_ascii_tokens(ids, tok, "- Theorem 2 dual-mode [THINK]/");
        ids.push_back(tok.think_close_id());
        append_ascii_tokens(ids, tok, " rest.");
        ids.push_back(tok.think_close_id());
        append_ascii_tokens(ids, tok, "Clean.");
        ids.push_back(tok.think_close_id());
        const auto [rs, cs] = run_feed_tokens(tok, ids);
        check(rs == "- Theorem 2 dual-mode [THINK]/[/THINK] rest." && cs == "Clean.",
              "Part A+B combined: quoted kept in reasoning, real close exits, trailing stray suppressed");
    }
}

void test_safety_cap(const TekkenTokenizer& tok) {
    constexpr int kCap = ThinkQuotedCloseGuard::kMaxSuppressedPerTurn;
    check(kCap == 8, "safety cap constant is 8");

    std::vector<int64_t> ids;
    ids.push_back(tok.think_open_id());
    std::string expected_r;
    for (int i = 0; i < kCap + 1; ++i) {
        const std::string seg = " [THINK]/";
        append_ascii_tokens(ids, tok, seg);
        ids.push_back(tok.think_close_id());
        expected_r += seg;
        if (i < kCap) expected_r += "[/THINK]";
    }
    append_ascii_tokens(ids, tok, "After 9th.");

    Mistral5StreamParser sp(false);
    std::string rs, cs;
    for (int64_t tid : ids) {
        auto [r, c] = sp.feed_token(tid, tok);
        rs += r;
        cs += c;
    }
    auto [rf, cf] = sp.finish();
    rs += rf;
    cs += cf;

    check(sp.suppressed_quoted_close_count() == kCap, "safety cap suppresses exactly 8 quoted closes");
    check(rs == expected_r, "safety cap keeps mentions 1..8 in reasoning and closes on 9th");
    check(cs == "After 9th.", "safety cap routes text after 9th quoted mention to content");

    const std::string decoded = Mistral5StreamParser::decode_tokens_with_think_guard(tok, ids);
    std::string pr, pc;
    nlohmann::json calls;
    Mistral5StreamParser::parse_response(decoded, pr, pc, calls, "call_");
    check(pr == expected_r.substr(expected_r.find_first_not_of(' ')) && pc == "After 9th.",
          "safety cap matches in non-streaming decode_tokens_with_think_guard + parse_response");

    // reset_context() must preserve suppressed_count_ across multiple [THINK] blocks in a turn.
    ThinkQuotedCloseGuard g(true);
    for (int i = 0; i < kCap; ++i) {
        g.observe_text("[THINK]/");
        check(g.should_suppress_close(), "guard suppresses before cap");
        g.record_suppressed_close();
    }
    g.reset_context();
    g.observe_text("[THINK]/");
    check(!g.should_suppress_close(), "safety cap persists across reset_context()");
    check(g.suppressed_count() == kCap, "reset_context() preserves suppressed_count_");
}

void test_flag_disabled_restores_legacy(const TekkenTokenizer& tok) {
    hf::env::set("NEFON_THINK_QUOTED_CLOSE_GUARD", "0");

    // Quoted mention closes immediately when guard is OFF.
    std::vector<int64_t> ids;
    ids.push_back(tok.think_open_id());
    append_ascii_tokens(ids, tok, "dual [THINK]/");
    ids.push_back(tok.think_close_id());
    append_ascii_tokens(ids, tok, " leaked");
    ids.push_back(tok.think_close_id());

    const auto [rs, cs] = run_feed_tokens(tok, ids);
    check(rs == "dual [THINK]/" && cs == " leaked[/THINK]",
          "flag=0 restores legacy behavior (early close + stray [/THINK] emitted)");

    const std::string decoded = Mistral5StreamParser::decode_tokens_with_think_guard(tok, ids);
    std::string pr, pc;
    nlohmann::json calls;
    Mistral5StreamParser::parse_response(decoded, pr, pc, calls, "call_");
    check(pr == "dual [THINK]/" && pc == "leaked[/THINK]",
          "flag=0 restores legacy non-streaming behavior");

    hf::env::unset("NEFON_THINK_QUOTED_CLOSE_GUARD");
}

} // namespace

int main() {
    TekkenTokenizer tok;
    tok.load_from_json_string(make_synthetic_tekken_json());
    check(tok.think_open_id() == 34 && tok.think_close_id() == 35,
          "synthetic tokenizer has [THINK]=34, [/THINK]=35");

    test_settings_registry_and_env();
    test_live_reproducer(tok);
    test_tag_pair_and_quote_variants(tok);
    test_false_positive_guards(tok);
    test_part_a_stray_special_close_vs_literal_ascii(tok);
    test_safety_cap(tok);
    test_flag_disabled_restores_legacy(tok);

    std::printf("W107-T2 think_quoted_close tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
