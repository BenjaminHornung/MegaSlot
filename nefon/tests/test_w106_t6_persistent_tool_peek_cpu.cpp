// W106 Track 6: CPU-only ASan+UBSan regression tests for P1 persistent-mode
// verify injector firing on intermediate [TOOL_CALLS] turns (NEFON_PERSISTENT_TOOL_PEEK).
// 0% GPU, no model weights.
//
// Coverage:
//   1. settings_registry.hpp uniqueness + NEFON_PERSISTENT_TOOL_PEEK Bool default "1".
//   2. resolve_persistent_tool_peek_from_env() default ON & opt-out values.
//   3. persistent_mode + tools: [/THINK] -> [TOOL_CALLS] => 0 verify injections, commit in-place,
//      0 rollbacks, exact KV == Prompt + Stream, clean tool call SSE parsing.
//   4. persistent_mode + tools: [/THINK] -> "\n" / " " -> [TOOL_CALLS] => 0 verify injections,
//      2-token commit in-place, 0 rollbacks, exact KV == Prompt + Stream, deferred_peek_tok loop.
//   5. persistent_mode + tools: [/THINK] -> prose => bit-exact rollback of KV + GDP3 + hidden +
//      dfly21 + side indexes, [/THINK] suppressed from SSE, verify cue injected cleanly.
//   6. persistent_mode + tools: [/THINK] -> "\n" -> prose => bit-exact 2-token rollback + cue.
//   7. persistent_mode + tools multi-step: prose (cue #1 injected) -> think -> [/THINK] ->
//      [TOOL_CALLS] (cue #2 bypassed!).
//   8. Multi-token MTP verify batch: [TOOL_CALLS] at accepted[i+1], at bonus_tok, after ws in
//      accepted[i+2] / bonus_tok, prose at accepted[i+1], missing tok1/tok2 -> NeedEnginePeek.
//   9. persistent_mode + NO tools (and budget-exhausted / tool_choice=="none") => legacy behavior.
//  10. [VERIFIED] already emitted => should_intercept == false ("goal_met"), 0 peeks.
//  11. Fail-closed gates: env=0, force_tool, grammar, headroom/ctx, max_tool_nudges=0,
//      begin_tool_peek fail, step_tool_peek fail (step 0 & step 1), fixed-pass with tools.

#include "nemochonk_http_server.hpp"
#include "settings_registry.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fails;
    }
}

struct ScopedEnv {
    std::string key;
    bool had = false;
    std::string old_val;

    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had = true;
            old_val = cur;
        }
        if (v) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
    }
    ~ScopedEnv() {
        if (had) {
            setenv(key.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

constexpr int64_t kThinkOpen  = 34;
constexpr int64_t kThinkClose = 35;
constexpr int64_t kToolCalls  = 9;
constexpr int64_t kArgsTok    = 10;
constexpr int64_t kNewlineTok = 11;
constexpr int64_t kSpaceTok   = 12;
constexpr int64_t kTabTok     = 13;
constexpr int64_t kProseTok   = 100;
constexpr int64_t kProseTok2  = 101;
constexpr int64_t kNameTok    = 200;
constexpr int64_t kJsonTok    = 201;
constexpr int64_t kCueTok0    = 500;
constexpr int64_t kCueTok1    = 501;
constexpr int64_t kCueTok2    = 502;
constexpr int64_t kEosTok     = 2;

std::string fake_decode(int64_t tok) {
    switch (tok) {
        case kThinkOpen:  return "[THINK]";
        case kThinkClose: return "[/THINK]";
        case kToolCalls:  return "[TOOL_CALLS]";
        case kArgsTok:    return "[ARGS]";
        case kNewlineTok: return "\n";
        case kSpaceTok:   return " ";
        case kTabTok:     return "\t";
        case kProseTok:   return "The";
        case kProseTok2:  return " answer";
        case kNameTok:    return "Shell";
        case kJsonTok:    return "{\"cmd\":\"ls\"}";
        case kCueTok0:    return "\nWait";
        case kCueTok1:    return " verify";
        case kCueTok2:    return ".\n";
        case kEosTok:     return "</s>";
        default:          return "x";
    }
}

struct FakePeekEngine {
    struct ToolPeekSnapshot {
        bool active = false;
        std::vector<int64_t> kv;
        uint64_t gdp_state = 0;
        uint64_t v4_gdp_state = 0;
        uint64_t trunk_hidden = 0;
        uint64_t dfly21_h1 = 0;
        bool has_dfly21_h = false;
        bool cls_v2_pending = false;
        bool last_verify_valid = false;
        size_t scores_buf_bytes = 0;
        bool use_m1_graphs = false;
    };

    std::vector<int64_t> kv;
    uint64_t gdp_state = 0x1111ULL;
    uint64_t v4_gdp_state = 0x2222ULL;
    uint64_t trunk_hidden = 0x3333ULL;
    uint64_t dfly21_h1 = 0x4444ULL;
    bool has_dfly21_h = true;
    bool cls_v2_pending = true;
    bool last_verify_valid = true;
    bool use_m1_graphs = true;
    size_t scores_buf_bytes = 1048576u;

    // Side-index bookkeeping committed ONLY in commit_tool_peek()
    std::vector<int64_t> nanospec_ingested;
    std::vector<int64_t> prefix_saved_toks;
    int anchor_consumed = 0;

    // Fault injection / telemetry
    bool fail_begin = false;
    int fail_step_at = -1;
    int begin_calls = 0;
    int step_calls = 0;
    int commit_calls = 0;
    int rollback_calls = 0;
    int last_max_peek_tokens = 0;
    std::vector<int64_t> next_outputs;
    size_t out_cursor = 0;

    int current_seq_len() const noexcept { return static_cast<int>(kv.size()); }

    bool begin_tool_peek(ToolPeekSnapshot& snap, int max_peek_tokens = 1) noexcept {
        ++begin_calls;
        last_max_peek_tokens = max_peek_tokens;
        if (fail_begin || max_peek_tokens < 1) return false;
        snap.active = true;
        snap.kv = kv;
        snap.gdp_state = gdp_state;
        snap.v4_gdp_state = v4_gdp_state;
        snap.trunk_hidden = trunk_hidden;
        snap.dfly21_h1 = dfly21_h1;
        snap.has_dfly21_h = has_dfly21_h;
        snap.cls_v2_pending = cls_v2_pending;
        snap.last_verify_valid = last_verify_valid;
        snap.scores_buf_bytes = scores_buf_bytes;
        snap.use_m1_graphs = use_m1_graphs;
        // Simulate clamped scores + graphs disabled during peek.
        scores_buf_bytes = 524288u;
        use_m1_graphs = false;
        return true;
    }

    bool step_forward(int step_idx, int64_t tok_id, int64_t& out_tok) noexcept {
        ++step_calls;
        if (fail_step_at == step_idx) return false;
        kv.push_back(tok_id);
        gdp_state = gdp_state * 1315423911ULL ^ static_cast<uint64_t>(tok_id + 17);
        v4_gdp_state = v4_gdp_state * 2654435761ULL ^ static_cast<uint64_t>(tok_id + 31);
        trunk_hidden ^= (static_cast<uint64_t>(tok_id) << (step_idx + 1));
        dfly21_h1 += static_cast<uint64_t>(tok_id + 97);
        has_dfly21_h = false;
        cls_v2_pending = false;
        last_verify_valid = false;
        if (out_cursor < next_outputs.size()) {
            out_tok = next_outputs[out_cursor++];
        } else {
            out_tok = kProseTok;
        }
        return true;
    }

    void commit_tool_peek(ToolPeekSnapshot& snap, const int64_t* peeked_toks, int n_peeked) noexcept {
        if (!snap.active) return;
        ++commit_calls;
        scores_buf_bytes = snap.scores_buf_bytes;
        use_m1_graphs = snap.use_m1_graphs;
        last_verify_valid = false;
        cls_v2_pending = false;
        for (int i = 0; i < n_peeked; ++i) {
            nanospec_ingested.push_back(peeked_toks[i]);
            prefix_saved_toks.push_back(peeked_toks[i]);
        }
        anchor_consumed += n_peeked;
        snap.active = false;
    }

    void rollback_tool_peek(ToolPeekSnapshot& snap) noexcept {
        if (!snap.active) return;
        ++rollback_calls;
        kv = snap.kv;
        gdp_state = snap.gdp_state;
        v4_gdp_state = snap.v4_gdp_state;
        trunk_hidden = snap.trunk_hidden;
        dfly21_h1 = snap.dfly21_h1;
        has_dfly21_h = snap.has_dfly21_h;
        cls_v2_pending = snap.cls_v2_pending;
        scores_buf_bytes = snap.scores_buf_bytes;
        use_m1_graphs = snap.use_m1_graphs;
        last_verify_valid = false;
        snap.active = false;
    }

    int64_t eval_normal(int64_t tok_id, int pos_in, bool is_last) noexcept {
        check(pos_in == current_seq_len(), "FakePeekEngine: eval_normal pos == current_seq_len");
        kv.push_back(tok_id);
        gdp_state = gdp_state * 1315423911ULL ^ static_cast<uint64_t>(tok_id + 17);
        v4_gdp_state = v4_gdp_state * 2654435761ULL ^ static_cast<uint64_t>(tok_id + 31);
        trunk_hidden ^= static_cast<uint64_t>(tok_id);
        dfly21_h1 += static_cast<uint64_t>(tok_id + 97);
        if (!is_last) return -1;
        if (out_cursor < next_outputs.size()) return next_outputs[out_cursor++];
        return kEosTok;
    }
};

hf::nemochonk::PersistentVerifyController make_ctrl(
    bool has_active_tools, bool continuous = true, int fixed_passes = 0)
{
    hf::nemochonk::PersistentVerifyController ctrl;
    ctrl.continuous = continuous;
    ctrl.has_active_tools = has_active_tools;
    ctrl.max_checks = 6;
    ctrl.max_continuous_nudges = 6;
    ctrl.max_tool_nudges = 3;
    ctrl.passes_remaining = fixed_passes;
    ctrl.min_headroom = 64;
    ctrl.think_close_id = kThinkClose;
    ctrl.cue_ids = {kCueTok0, kCueTok1, kCueTok2};
    ctrl.cue_text = "\nWait verify.\n";
    ctrl.observe_think_phase(true, "[THINK]");
    return ctrl;
}

nlohmann::json make_shell_tools() {
    return nlohmann::json::array({
        {
            {"type", "function"},
            {"function", {
                {"name", "Shell"},
                {"description", "Run a shell command"},
                {"parameters", {{"type", "object"}}}
            }}
        }
    });
}

void test_settings_registry_and_env() {
    using namespace hf::settings;
    const auto& regs = registry();
    std::unordered_set<std::string> seen;
    const Spec* spec = nullptr;
    for (const auto& s : regs) {
        check(seen.insert(s.name).second, "settings_registry: unique keys");
        if (std::string(s.name) == "NEFON_PERSISTENT_TOOL_PEEK") {
            spec = &s;
        }
    }
    check(spec != nullptr, "settings_registry: NEFON_PERSISTENT_TOOL_PEEK registered");
    if (spec) {
        check(spec->type == Type::Bool, "settings_registry: NEFON_PERSISTENT_TOOL_PEEK is Bool");
        check(std::string(spec->default_value) == "1",
              "settings_registry: NEFON_PERSISTENT_TOOL_PEEK default is \"1\"");
    }

    {
        ScopedEnv e("NEFON_PERSISTENT_TOOL_PEEK", nullptr);
        check(hf::nemochonk::resolve_persistent_tool_peek_from_env(), "env unset -> true");
    }
    {
        ScopedEnv e("NEFON_PERSISTENT_TOOL_PEEK", "1");
        check(hf::nemochonk::resolve_persistent_tool_peek_from_env(), "env 1 -> true");
    }
    {
        ScopedEnv e("NEFON_PERSISTENT_TOOL_PEEK", "0");
        check(!hf::nemochonk::resolve_persistent_tool_peek_from_env(), "env 0 -> false");
    }
    {
        ScopedEnv e("NEFON_PERSISTENT_TOOL_PEEK", "OFF");
        check(!hf::nemochonk::resolve_persistent_tool_peek_from_env(), "env OFF -> false");
    }
    {
        ScopedEnv e("NEFON_PERSISTENT_TOOL_PEEK", "False");
        check(!hf::nemochonk::resolve_persistent_tool_peek_from_env(), "env False -> false");
    }
    check(hf::nemochonk::is_pure_ascii_ws_piece("\n"), "ws: \\n");
    check(hf::nemochonk::is_pure_ascii_ws_piece(" \t\r\n"), "ws: mixed");
    check(!hf::nemochonk::is_pure_ascii_ws_piece(""), "ws: empty is false");
    check(!hf::nemochonk::is_pure_ascii_ws_piece(" \nX"), "ws: non-ws is false");
}

struct SimRunOut {
    std::vector<int64_t> emitted_ids;
    std::vector<int64_t> kv_ids;
    std::string reasoning_sse;
    std::string content_sse;
    std::vector<nlohmann::json> tool_calls_sse;
    int verify_injections = 0;
    int peek_calls = 0;
};

SimRunOut run_sim_loop(
    FakePeekEngine& eng,
    hf::nemochonk::PersistentVerifyController& ctrl,
    bool tool_peek_enabled,
    bool persistent_enabled,
    const nlohmann::json& tools,
    int max_new,
    int ctx_cap,
    int64_t initial_next_tok)
{
    SimRunOut out;
    const std::vector<int64_t> prompt = eng.kv;
    bool in_think = true;
    int emitted = 0;
    int64_t next_tok = initial_next_tok;
    int64_t deferred_peek_tok = -1;

    hf::nemochonk::Mistral5StreamParser sp(true);
    hf::nemochonk::Mistral5ToolCallStreamParser tc_parser(tools, "call_1_", tools.is_array() && !tools.empty(), 0);

    auto emit_one = [&](int64_t tok) -> bool {
        if (tok == kEosTok) return false;
        out.emitted_ids.push_back(tok);
        ++emitted;
        if (tok == kThinkClose) in_think = false;
        else if (tok == kThinkOpen) in_think = true;
        const std::string piece = fake_decode(tok);
        ctrl.observe_think_phase(in_think, piece);
        if (in_think) ctrl.observe_think_token(tok, piece, kThinkOpen);
        auto [rd, cd] = sp.feed(piece);
        out.reasoning_sse += rd;
        if (!cd.empty()) {
            tc_parser.feed(
                cd,
                [&](const std::string& c) { out.content_sse += c; },
                [&](const nlohmann::json& tc) { out.tool_calls_sse.push_back(tc); });
        }
        return emitted < max_new;
    };

    auto eval_next_fn = [&](int64_t tok, int pos_in, bool is_last) -> int64_t {
        return eng.eval_normal(tok, pos_in, is_last);
    };

    while (emitted < max_new) {
        if (persistent_enabled &&
            ctrl.should_intercept(in_think, next_tok, max_new - emitted,
                                  std::chrono::steady_clock::now(), false)) {
            const int rem_out = max_new - emitted;
            const int ctx_rem = ctx_cap - eng.current_seq_len();
            bool bypassed = false;
            hf::nemochonk::PersistentToolPeekResult peek_res{};
            if (hf::nemochonk::persistent_tool_peek_eligible(
                    tool_peek_enabled, persistent_enabled, ctrl,
                    kThinkClose, kToolCalls, next_tok, rem_out, ctx_rem)) {
                ++out.peek_calls;
                peek_res = hf::nemochonk::execute_persistent_tool_peek(
                    eng, kThinkClose, kToolCalls, (rem_out >= 3 && ctx_rem >= 3),
                    [&](int sidx, int64_t in_t, int64_t& o_t) { return eng.step_forward(sidx, in_t, o_t); },
                    fake_decode);
                if (peek_res.outcome == hf::nemochonk::PersistentToolPeekOutcome::BypassToolCall) {
                    bypassed = true;
                    ctrl.cancel_pending_cue_for_tool_call();
                }
            }
            if (bypassed) {
                if (!emit_one(next_tok)) break;
                next_tok = peek_res.peek_tokens[0];
                if (peek_res.n_engine_advanced == 2) {
                    deferred_peek_tok = peek_res.peek_tokens[1];
                }
                continue;
            }
            ++out.verify_injections;
            if (!ctrl.inject_cue(eng, next_tok, ctx_cap, eval_next_fn, emit_one)) break;
            continue;
        }
        if (!emit_one(next_tok)) break;
        if (deferred_peek_tok >= 0) {
            next_tok = deferred_peek_tok;
            deferred_peek_tok = -1;
            continue;
        }
        next_tok = eval_next_fn(next_tok, eng.current_seq_len(), true);
    }

    auto [rf, cf] = sp.finish();
    out.reasoning_sse += rf;
    if (!cf.empty()) {
        tc_parser.feed(
            cf,
            [&](const std::string& c) { out.content_sse += c; },
            [&](const nlohmann::json& tc) { out.tool_calls_sse.push_back(tc); });
    }
    tc_parser.finish(
        [&](const std::string& c) { out.content_sse += c; },
        [&](const nlohmann::json& tc) { out.tool_calls_sse.push_back(tc); },
        true);

    out.kv_ids = eng.kv;
    std::vector<int64_t> expected_kv = prompt;
    expected_kv.insert(expected_kv.end(), out.emitted_ids.begin(), out.emitted_ids.end());
    check(out.kv_ids == expected_kv, "sim invariant: KV_IDs == Prompt + ConfirmedStreamedIDs");
    return out;
}

void test_direct_tool_call_bypass() {
    FakePeekEngine eng;
    eng.kv = {1, 2, 3, kThinkOpen, 50};
    eng.next_outputs = {kToolCalls, kNameTok, kArgsTok, kJsonTok, kEosTok};
    auto ctrl = make_ctrl(/*has_active_tools=*/true);

    auto out = run_sim_loop(eng, ctrl, /*tool_peek_enabled=*/true, /*persistent_enabled=*/true,
                            make_shell_tools(), 512, 1024, kThinkClose);

    check(out.verify_injections == 0, "direct tool call: 0 verify injections");
    check(out.peek_calls == 1, "direct tool call: 1 peek call");
    check(eng.commit_calls == 1, "direct tool call: 1 commit");
    check(eng.rollback_calls == 0, "direct tool call: 0 rollbacks");
    check(eng.step_calls == 1, "direct tool call: exactly 1 forward step (0 wasted)");
    check(ctrl.cues_requested == 0 && ctrl.cues_started == 0 && ctrl.passes_used == 0,
          "direct tool call: zero cue counters");
    check(ctrl.tool_peek_bypasses == 1, "direct tool call: tool_peek_bypasses == 1");
    check(ctrl.stop_reason == "tool_call_bypass", "direct tool call: stop_reason == tool_call_bypass");
    check(ctrl.think_phase == hf::nemochonk::PersistentVerifyController::ThinkPhase::Closed,
          "direct tool call: think_phase == Closed");
    check(eng.nanospec_ingested == std::vector<int64_t>{kThinkClose},
          "direct tool call: nanospec committed [/THINK]");
    check(eng.anchor_consumed == 1, "direct tool call: anchor_consumed == 1");
    check(eng.use_m1_graphs && eng.scores_buf_bytes == 1048576u,
          "direct tool call: scores_buf_bytes & use_m1_graphs restored");
    check(out.reasoning_sse.find("Wait verify") == std::string::npos,
          "direct tool call: no verify text in reasoning SSE");
    check(out.content_sse.empty(), "direct tool call: clean content SSE");
    check(out.tool_calls_sse.size() == 1 &&
              out.tool_calls_sse[0]["function"]["name"] == "Shell",
          "direct tool call: Shell tool call emitted cleanly");
}

void test_whitespace_then_tool_call_bypass() {
    for (int64_t ws_tok : {kNewlineTok, kSpaceTok, kTabTok}) {
        FakePeekEngine eng;
        eng.kv = {1, 2, 3, kThinkOpen, 50};
        eng.next_outputs = {ws_tok, kToolCalls, kNameTok, kArgsTok, kJsonTok, kEosTok};
        auto ctrl = make_ctrl(/*has_active_tools=*/true);

        auto out = run_sim_loop(eng, ctrl, true, true, make_shell_tools(), 512, 1024, kThinkClose);

        check(out.verify_injections == 0, "ws+tool call: 0 verify injections");
        check(eng.commit_calls == 1 && eng.rollback_calls == 0,
              "ws+tool call: 1 commit, 0 rollbacks");
        check(eng.step_calls == 2, "ws+tool call: exactly 2 peek steps (0 wasted)");
        check(eng.nanospec_ingested == (std::vector<int64_t>{kThinkClose, ws_tok}),
              "ws+tool call: nanospec committed [/THINK] + ws");
        check(eng.anchor_consumed == 2, "ws+tool call: anchor_consumed == 2");
        check(ctrl.cues_requested == 0 && ctrl.tool_peek_bypasses == 1,
              "ws+tool call: clean telemetry");
        check(out.reasoning_sse.find("Wait verify") == std::string::npos,
              "ws+tool call: no verify leak in reasoning SSE");
        check(out.tool_calls_sse.size() == 1 &&
                  out.tool_calls_sse[0]["function"]["name"] == "Shell",
              "ws+tool call: Shell tool call emitted cleanly");
    }
}

void test_prose_triggers_exact_rollback_and_cue() {
    FakePeekEngine eng;
    eng.kv = {1, 2, 3, kThinkOpen, 50};
    const auto saved_kv = eng.kv;
    const uint64_t saved_gdp = eng.gdp_state;
    const uint64_t saved_v4 = eng.v4_gdp_state;
    const uint64_t saved_hid = eng.trunk_hidden;
    const uint64_t saved_dfly = eng.dfly21_h1;

    // Step 0 peek yields kProseTok ("The"), rollback restores exact state, cue runs,
    // then next [/THINK] leads to [TOOL_CALLS] which bypasses cue #2!
    // Cue has 3 tokens: kCueTok0 (ignored), kCueTok1 (ignored), kCueTok2 -> 50 (re-think),
    // then 20x distinct tokens (avoid inter_nudge_short), then [/THINK] -> [TOOL_CALLS]!
    std::vector<int64_t> script;
    script.push_back(kProseTok); // peek step 0 -> triggers rollback!
    script.push_back(0);         // eval cue[0] (not last)
    script.push_back(0);         // eval cue[1] (not last)
    script.push_back(150);       // eval cue[2] -> next token 150 (start re-think)
    for (int i = 1; i <= 20; ++i) script.push_back(150 + i);
    script.push_back(kThinkClose);
    script.push_back(kToolCalls); // peek #2 -> bypass!
    script.push_back(kNameTok);
    script.push_back(kArgsTok);
    script.push_back(kJsonTok);
    script.push_back(kEosTok);
    eng.next_outputs = script;

    auto ctrl = make_ctrl(/*has_active_tools=*/true);

    // Direct rollback verification first (isolated from cue run).
    {
        FakePeekEngine e2 = eng;
        e2.out_cursor = 0;
        auto res = hf::nemochonk::execute_persistent_tool_peek(
            e2, kThinkClose, kToolCalls, true,
            [&](int sidx, int64_t in_t, int64_t& o_t) { return e2.step_forward(sidx, in_t, o_t); },
            fake_decode);
        check(res.outcome == hf::nemochonk::PersistentToolPeekOutcome::InjectVerify,
              "prose peek: outcome == InjectVerify");
        check(res.n_engine_advanced == 0, "prose peek: n_engine_advanced == 0");
        check(e2.rollback_calls == 1 && e2.commit_calls == 0, "prose peek: 1 rollback, 0 commits");
        check(e2.kv == saved_kv, "prose peek: bit-exact KV restored");
        check(e2.gdp_state == saved_gdp && e2.v4_gdp_state == saved_v4 &&
                  e2.trunk_hidden == saved_hid && e2.dfly21_h1 == saved_dfly &&
                  e2.has_dfly21_h && e2.cls_v2_pending && !e2.last_verify_valid &&
                  e2.use_m1_graphs && e2.scores_buf_bytes == 1048576u,
              "prose peek: bit-exact GDP3/v4/hidden/dfly21/flags restored");
        check(e2.nanospec_ingested.empty() && e2.prefix_saved_toks.empty() && e2.anchor_consumed == 0,
              "prose peek: zero side-index pollution on rollback");
    }

    // Now test 2-token rollback (ws -> prose).
    {
        FakePeekEngine e3;
        e3.kv = saved_kv;
        e3.gdp_state = saved_gdp;
        e3.v4_gdp_state = saved_v4;
        e3.trunk_hidden = saved_hid;
        e3.dfly21_h1 = saved_dfly;
        e3.next_outputs = {kNewlineTok, kProseTok};
        auto res = hf::nemochonk::execute_persistent_tool_peek(
            e3, kThinkClose, kToolCalls, true,
            [&](int sidx, int64_t in_t, int64_t& o_t) { return e3.step_forward(sidx, in_t, o_t); },
            fake_decode);
        check(res.outcome == hf::nemochonk::PersistentToolPeekOutcome::InjectVerify,
              "ws+prose peek: outcome == InjectVerify");
        check(res.n_peek_tokens == 2 && res.n_engine_advanced == 0,
              "ws+prose peek: 2 tokens peeked, 0 committed");
        check(e3.kv == saved_kv && e3.gdp_state == saved_gdp && e3.v4_gdp_state == saved_v4 &&
                  e3.trunk_hidden == saved_hid && e3.dfly21_h1 == saved_dfly &&
                  e3.nanospec_ingested.empty() && e3.anchor_consumed == 0,
              "ws+prose peek: bit-exact 2-token rollback");
    }

    // End-to-end multi-step: prose triggers cue #1, then [/THINK] -> [TOOL_CALLS] bypasses cue #2.
    auto out = run_sim_loop(eng, ctrl, true, true, make_shell_tools(), 512, 1024, kThinkClose);
    check(out.verify_injections == 1, "multi-step: exactly 1 verify injection (prose attempt only)");
    check(out.peek_calls == 2, "multi-step: 2 peek calls");
    check(eng.rollback_calls == 1 && eng.commit_calls == 1,
          "multi-step: 1 rollback (prose) + 1 commit (tool call)");
    check(ctrl.passes_used == 1 && ctrl.cues_completed == 1 && ctrl.cues_requested == 1,
          "multi-step: cue counters exact (1 requested, 1 completed, 2nd unwound)");
    check(ctrl.tool_peek_bypasses == 1 && ctrl.stop_reason == "tool_call_bypass",
          "multi-step: 2nd [/THINK] cleanly bypassed for tool call");
    check(out.tool_calls_sse.size() == 1 &&
              out.tool_calls_sse[0]["function"]["name"] == "Shell",
          "multi-step: Shell tool call emitted cleanly after 1 verify pass");
}

void test_verify_batch_lookahead() {
    using hf::nemochonk::VerifyBatchToolPeek;
    using hf::nemochonk::classify_verify_batch_tool_peek;

    // 1. [/THINK] + [TOOL_CALLS] both inside accepted[]
    {
        const int32_t acc[] = {50, static_cast<int32_t>(kThinkClose), static_cast<int32_t>(kToolCalls)};
        check(classify_verify_batch_tool_peek(acc, 3, 1, kProseTok, kToolCalls, true, fake_decode) ==
                  VerifyBatchToolPeek::BypassToolCall,
              "batch: [/THINK]+[TOOL_CALLS] in accepted[] -> BypassToolCall");
    }
    // 2. [/THINK] at end of accepted[], [TOOL_CALLS] in bonus_tok
    {
        const int32_t acc[] = {50, static_cast<int32_t>(kThinkClose)};
        check(classify_verify_batch_tool_peek(acc, 2, 1, kToolCalls, kToolCalls, true, fake_decode) ==
                  VerifyBatchToolPeek::BypassToolCall,
              "batch: [/THINK] last accepted + [TOOL_CALLS] bonus_tok -> BypassToolCall");
    }
    // 3. [/THINK] + "\n" + [TOOL_CALLS] in accepted[]
    {
        const int32_t acc[] = {static_cast<int32_t>(kThinkClose), static_cast<int32_t>(kNewlineTok),
                               static_cast<int32_t>(kToolCalls)};
        check(classify_verify_batch_tool_peek(acc, 3, 0, -1, kToolCalls, true, fake_decode) ==
                  VerifyBatchToolPeek::BypassToolCall,
              "batch: [/THINK]+\\n+[TOOL_CALLS] in accepted[] -> BypassToolCall");
    }
    // 4. [/THINK] + "\n" in accepted[], [TOOL_CALLS] in bonus_tok
    {
        const int32_t acc[] = {static_cast<int32_t>(kThinkClose), static_cast<int32_t>(kNewlineTok)};
        check(classify_verify_batch_tool_peek(acc, 2, 0, kToolCalls, kToolCalls, true, fake_decode) ==
                  VerifyBatchToolPeek::BypassToolCall,
              "batch: [/THINK]+\\n in accepted[] + [TOOL_CALLS] bonus_tok -> BypassToolCall");
    }
    // 5. [/THINK] + prose in accepted[]
    {
        const int32_t acc[] = {static_cast<int32_t>(kThinkClose), static_cast<int32_t>(kProseTok)};
        check(classify_verify_batch_tool_peek(acc, 2, 0, -1, kToolCalls, true, fake_decode) ==
                  VerifyBatchToolPeek::InjectVerify,
              "batch: [/THINK]+prose in accepted[] -> InjectVerify");
    }
    // 6. [/THINK] + "\n" + prose in accepted[]
    {
        const int32_t acc[] = {static_cast<int32_t>(kThinkClose), static_cast<int32_t>(kNewlineTok),
                               static_cast<int32_t>(kProseTok)};
        check(classify_verify_batch_tool_peek(acc, 3, 0, -1, kToolCalls, true, fake_decode) ==
                  VerifyBatchToolPeek::InjectVerify,
              "batch: [/THINK]+\\n+prose in accepted[] -> InjectVerify");
    }
    // 7. [/THINK] at end of accepted[] with no bonus_tok -> NeedEnginePeek
    {
        const int32_t acc[] = {static_cast<int32_t>(kThinkClose)};
        check(classify_verify_batch_tool_peek(acc, 1, 0, -1, kToolCalls, true, fake_decode) ==
                  VerifyBatchToolPeek::NeedEnginePeek,
              "batch: [/THINK] with no tok1 -> NeedEnginePeek");
    }
    // 8. [/THINK] + "\n" at end of accepted[] with no bonus_tok -> NeedEnginePeek
    {
        const int32_t acc[] = {static_cast<int32_t>(kThinkClose), static_cast<int32_t>(kNewlineTok)};
        check(classify_verify_batch_tool_peek(acc, 2, 0, -1, kToolCalls, true, fake_decode) ==
                  VerifyBatchToolPeek::NeedEnginePeek,
              "batch: [/THINK]+\\n with no tok2 -> NeedEnginePeek");
    }
    // 9. allow_ws_peek=false treats "\n" as non-tool-call -> InjectVerify
    {
        const int32_t acc[] = {static_cast<int32_t>(kThinkClose), static_cast<int32_t>(kNewlineTok),
                               static_cast<int32_t>(kToolCalls)};
        check(classify_verify_batch_tool_peek(acc, 3, 0, -1, kToolCalls, false, fake_decode) ==
                  VerifyBatchToolPeek::InjectVerify,
              "batch: allow_ws_peek=false -> InjectVerify on \\n");
    }
}

void test_no_tools_verified_and_fail_closed() {
    // 1. persistent_mode + NO tools => unchanged legacy behavior (0 peeks, cue injected)
    {
        FakePeekEngine eng;
        eng.kv = {1, 2, 3, kThinkOpen, 50};
        eng.next_outputs = {0, 0, kEosTok};
        auto ctrl = make_ctrl(/*has_active_tools=*/false);
        auto out = run_sim_loop(eng, ctrl, true, true, nlohmann::json::array(), 512, 1024, kThinkClose);
        check(out.peek_calls == 0 && out.verify_injections == 1 && eng.begin_calls == 0,
              "no tools: 0 peeks, legacy verify cue injected");
    }

    // 2. [VERIFIED] already emitted => no intercept, no peek, goal_met
    {
        auto ctrl = make_ctrl(/*has_active_tools=*/true);
        ctrl.observe_think_token(700, "Checked all numbers. [VERIFIED]", kThinkOpen);
        const bool intercept = ctrl.should_intercept(true, kThinkClose, 512,
                                                     std::chrono::steady_clock::now(), false);
        check(!intercept && ctrl.stop_reason == "goal_met" && ctrl.cues_requested == 0,
              "[VERIFIED]: should_intercept == false, goal_met, 0 cues requested");
    }

    // 3. Eligibility fail-closed checks
    {
        auto ctrl = make_ctrl(/*has_active_tools=*/true);
        check(!hf::nemochonk::persistent_tool_peek_eligible(
                  false, true, ctrl, kThinkClose, kToolCalls, kThinkClose, 512, 1024),
              "gate: env disabled -> false");
        check(!hf::nemochonk::persistent_tool_peek_eligible(
                  true, false, ctrl, kThinkClose, kToolCalls, kThinkClose, 512, 1024),
              "gate: persistent disabled -> false");
        check(!hf::nemochonk::persistent_tool_peek_eligible(
                  true, true, ctrl, kThinkClose, kToolCalls, kProseTok, 512, 1024),
              "gate: non-[/THINK] candidate -> false");
        check(!hf::nemochonk::persistent_tool_peek_eligible(
                  true, true, ctrl, kThinkClose, -1, kThinkClose, 512, 1024),
              "gate: invalid tool_calls_id -> false");
        check(!hf::nemochonk::persistent_tool_peek_eligible(
                  true, true, ctrl, kThinkClose, kToolCalls, kThinkClose, 1, 1024),
              "gate: rem_out < 2 -> false");
        check(!hf::nemochonk::persistent_tool_peek_eligible(
                  true, true, ctrl, kThinkClose, kToolCalls, kThinkClose, 512, 1),
              "gate: ctx_rem < 2 -> false");
        check(!hf::nemochonk::persistent_tool_peek_eligible(
                  true, true, ctrl, kThinkClose, kToolCalls, kThinkClose, 512, 1024, true, false),
              "gate: force_tool active -> false");
        check(!hf::nemochonk::persistent_tool_peek_eligible(
                  true, true, ctrl, kThinkClose, kToolCalls, kThinkClose, 512, 1024, false, true),
              "gate: grammar active -> false");
        ctrl.cues_suppressed = true;
        check(!hf::nemochonk::persistent_tool_peek_eligible(
                  true, true, ctrl, kThinkClose, kToolCalls, kThinkClose, 512, 1024),
              "gate: cues_suppressed -> false");
    }

    // 4. max_tool_nudges == 0 -> should_intercept returns false immediately
    {
        auto ctrl = make_ctrl(/*has_active_tools=*/true);
        ctrl.max_tool_nudges = 0;
        check(!ctrl.should_intercept(true, kThinkClose, 512,
                                     std::chrono::steady_clock::now(), false),
              "max_tool_nudges==0: should_intercept == false");
    }

    // 5. begin_tool_peek fails -> NotAvailable, falls back cleanly to cue injection
    {
        FakePeekEngine eng;
        eng.kv = {1, 2, 3, kThinkOpen, 50};
        eng.fail_begin = true;
        eng.next_outputs = {0, 0, kEosTok};
        auto ctrl = make_ctrl(/*has_active_tools=*/true);
        auto out = run_sim_loop(eng, ctrl, true, true, make_shell_tools(), 512, 1024, kThinkClose);
        check(out.peek_calls == 1 && out.verify_injections == 1 &&
                  eng.rollback_calls == 0 && eng.commit_calls == 0,
              "fail_begin: NotAvailable falls back cleanly to verify cue");
    }

    // 6. step_tool_peek fails at step 0 and step 1 -> clean rollback + NotAvailable
    for (int fail_at : {0, 1}) {
        FakePeekEngine eng;
        eng.kv = {1, 2, 3, kThinkOpen, 50};
        const auto saved_kv = eng.kv;
        const uint64_t saved_gdp = eng.gdp_state;
        eng.fail_step_at = fail_at;
        eng.next_outputs = {kNewlineTok};
        auto res = hf::nemochonk::execute_persistent_tool_peek(
            eng, kThinkClose, kToolCalls, true,
            [&](int sidx, int64_t in_t, int64_t& o_t) { return eng.step_forward(sidx, in_t, o_t); },
            fake_decode);
        check(res.outcome == hf::nemochonk::PersistentToolPeekOutcome::NotAvailable &&
                  eng.rollback_calls == 1 && eng.commit_calls == 0 &&
                  eng.kv == saved_kv && eng.gdp_state == saved_gdp,
              "fail_step: clean rollback + NotAvailable");
    }

    // 7. Fixed-pass mode with active tools + [TOOL_CALLS] -> 0 verify injections
    {
        FakePeekEngine eng;
        eng.kv = {1, 2, 3, kThinkOpen, 50};
        eng.next_outputs = {kToolCalls, kNameTok, kArgsTok, kJsonTok, kEosTok};
        auto ctrl = make_ctrl(/*has_active_tools=*/true, /*continuous=*/false, /*fixed_passes=*/2);
        auto out = run_sim_loop(eng, ctrl, true, true, make_shell_tools(), 512, 1024, kThinkClose);
        check(out.verify_injections == 0 && ctrl.passes_used == 0 &&
                  ctrl.passes_remaining == 0 && ctrl.tool_peek_bypasses == 1,
              "fixed-pass + tools: bypassed cleanly for [TOOL_CALLS]");
    }
}

} // namespace

int main() {
    test_settings_registry_and_env();
    test_direct_tool_call_bypass();
    test_whitespace_then_tool_call_bypass();
    test_prose_triggers_exact_rollback_and_cue();
    test_verify_batch_lookahead();
    test_no_tools_verified_and_fail_closed();

    std::printf("[w106_t6_persistent_tool_peek_cpu] checks=%d fails=%d\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
