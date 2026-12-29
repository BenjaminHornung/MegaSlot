// Wave-81 Astra 6.3 XHigh Audit (§3.3, §3.4, §3.5, §5.3) — CPU-only regression tests
// for Server Persister & Thinking-Mode P0/P1 fixes (0% GPU, no model weights).
//
// Matrices covered:
//   1. P0 Invisible Token in Entropy-Exit (think_force_close_exec):
//      2 paths (AlreadyEmitted vs UnemittedCandidate) x 2 pending/extra states
//      (close-only vs close+extra_after) x 3 stop points (reject tok 0, reject mid, complete) = 12 cases
//      + capacity failure + phase attribution checks.
//      Invariant: KV_IDs == Prompt + ConfirmedStreamedIDs (zero invisible tokens).
//   2. P0 Persistent Deadline Bypass + Leading-Whitespace Controller Kill:
//      2 modes (fixed passes vs continuous) x 2 prefix kinds (direct [THINK] vs leading ws -> [THINK])
//      x 3 times (T-eps, T, T+eps) = 12 boundary cases
//      + Absorbing Closed state + mid-cue cancel + requested/started/completed/interrupted counters.
//   3. P1 Decouple persistent_tool_nudges=0 from Text Verify Cues:
//      2 tool states (no tools vs active tools) x 3 values (omitted, 0, 1) = 6 cases
//      + cap 32 and validation error string consistency ("[0, 32]").
//   4. P1 PersistV3ThinkExitTracker Valid-Feature Gate:
//      uninitialized 0.0 / missing entropy / missing p_think_close / NaN / out-of-range /
//      paragraph-boundary clear on non-blank text / active_exit_ready() cue-suppression gate.
//   5. P1 ThinkBudget Monotonic Reserve & Off/0/Unlimited:
//      monotonicity over N=0..1024 (N=256->85, N=257->85, N=384->128, N=385->129),
//      close_cost subtraction, explicit Off / Zero / Limited / Unlimited (-1).
//   6. P1 Loop-Recovery CLM Exclusion + Zero Synthetic Tokens + Schnellspur K64 Inner Stop:
//      recovered_loop skips CLM, extract_clean_clm_segments removes 100% synthetic tokens without
//      cross-cue bridging, K64 burst inner stop halts at exact deadline / loop token (0 overshoot).
//   7. P1 CostBasedDraftPlanner (ctx_regime, v4_tier, lora_active) = 18 Classes & pos + M Check:
//      all 18 classes isolated round-trip, regime_saved_ mirror preserved, pos+M boundary at 524288
//      (524286+4=524290 -> regime 2, 524284+4=524288 -> regime 1, 524287+1/2, downshift).

#include "evict_planner.hpp"
#include "nemochonk_http_server.hpp"
#include "think_budget.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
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

struct FakeKvEngine {
    std::vector<int64_t> prompt;
    std::vector<int64_t> kv_tail;
    int pos = 0;

    int current_seq_len() const noexcept { return pos; }

    std::vector<int64_t> full_kv() const {
        std::vector<int64_t> out = prompt;
        out.insert(out.end(), kv_tail.begin(), kv_tail.end());
        return out;
    }
};

// ---------------------------------------------------------------------------
// 1. P0 — Invisible Token in Entropy-Exit (12-case matrix + edge checks)
// ---------------------------------------------------------------------------
void test_fix1_force_close_12_case_matrix() {
    using hf::PendingForceCloseKind;
    using hf::think_force_close_exec;

    constexpr int64_t kCloseId = 35;
    constexpr int64_t kToolCallsId = 9;
    const std::vector<int64_t> prompt = {1, 2, 3, 4};

    int cases_run = 0;
    for (int path_idx = 0; path_idx < 2; ++path_idx) {
        const auto kind = (path_idx == 0)
            ? PendingForceCloseKind::AlreadyEmitted
            : PendingForceCloseKind::UnemittedCandidate;

        for (int extra_idx = 0; extra_idx < 2; ++extra_idx) {
            const std::vector<int64_t> close_toks = {10, kCloseId}; // "\n", "[/THINK]"
            const std::vector<int64_t> extra_toks = {kToolCallsId, 77};
            const std::vector<int64_t>* extra_ptr = (extra_idx == 1) ? &extra_toks : nullptr;
            const size_t total_emit = close_toks.size() + (extra_ptr ? extra_ptr->size() : 0);

            for (int stop_idx = 0; stop_idx < 3; ++stop_idx) {
                ++cases_run;
                // stop_idx: 0 = reject tok 0, 1 = reject mid tok (index 1), 2 = accept all
                const size_t reject_at = (stop_idx == 0) ? 0u : ((stop_idx == 1) ? 1u : 999u);

                FakeKvEngine eng;
                eng.prompt = prompt;
                eng.kv_tail = {34, 100}; // [THINK], "a" already committed into KV
                eng.pos = static_cast<int>(prompt.size() + eng.kv_tail.size());

                std::vector<int64_t> confirmed_stream = {34, 100};
                int64_t pending = 555;
                if (kind == PendingForceCloseKind::AlreadyEmitted) {
                    confirmed_stream.push_back(pending);
                }

                bool in_think = true;
                bool fired = false;
                bool phase_was_true_on_pre_close = true;
                bool phase_was_false_after_close = true;
                size_t emit_calls = 0;

                auto eval_fn = [&](int64_t tok, int pos_in, bool is_last) -> int64_t {
                    check(pos_in == eng.current_seq_len(), "Fix1: eval_fn pos matches current_seq_len");
                    eng.kv_tail.push_back(tok);
                    ++eng.pos;
                    return is_last ? 888 : 0;
                };
                auto emit_fn = [&](int64_t tok) -> bool {
                    if (tok == 10 && !in_think) phase_was_true_on_pre_close = false;
                    if (emit_calls == reject_at) {
                        ++emit_calls;
                        return false;
                    }
                    ++emit_calls;
                    confirmed_stream.push_back(tok);
                    if (tok == kCloseId) {
                        // Simulate emit_one calling think_budget.observe(tok)
                        in_think = false;
                    } else if (tok == kToolCallsId && in_think) {
                        in_think = false;
                    }
                    if (tok != 10 && tok != kCloseId && in_think) {
                        phase_was_false_after_close = false;
                    }
                    return true;
                };

                const bool ok = think_force_close_exec(
                    eng, pending, /*max_ctx=*/64, eval_fn, emit_fn,
                    close_toks, extra_ptr, kind, in_think, fired, kCloseId, kToolCallsId);

                // Core invariant across ALL 12 cases: KV_IDs == Prompt + ConfirmedStreamedIDs
                std::vector<int64_t> want_kv = prompt;
                want_kv.insert(want_kv.end(), confirmed_stream.begin(), confirmed_stream.end());
                check(eng.full_kv() == want_kv,
                      "Fix1: KV_IDs == Prompt + ConfirmedStreamedIDs (zero invisible tokens)");

                // Verify unemitted candidate 555 never appears in KV or stream!
                if (kind == PendingForceCloseKind::UnemittedCandidate) {
                    bool found_555 = false;
                    for (int64_t t : eng.kv_tail) {
                        if (t == 555) found_555 = true;
                    }
                    check(!found_555, "Fix1: UnemittedCandidate is NEVER evaluated into KV");
                } else {
                    int count_555 = 0;
                    for (int64_t t : eng.kv_tail) {
                        if (t == 555) ++count_555;
                    }
                    check(count_555 == 1, "Fix1: AlreadyEmitted pending token is committed into KV exactly once");
                }

                check(phase_was_true_on_pre_close, "Fix1: pre-[/THINK] token attributed to in_think=true");
                check(phase_was_false_after_close, "Fix1: post-[/THINK] extra tokens attributed to in_think=false");

                if (stop_idx == 2) {
                    check(ok && fired && !in_think && pending == 888 &&
                              confirmed_stream.size() == (kind == PendingForceCloseKind::AlreadyEmitted ? 3u : 2u) + total_emit,
                          "Fix1: complete stop point emits all tokens, flips phase, returns next candidate");
                } else if (stop_idx == 0) {
                    check(!ok && !fired && in_think,
                          "Fix1: reject at tok 0 keeps fired=false and in_think=true");
                } else {
                    // reject_at == 1 rejects [/THINK] itself (tok 0 "\n" emitted, tok 1 rejected)
                    check(!ok && !fired && in_think,
                          "Fix1: reject at mid tok (before [/THINK] commits) keeps fired=false and in_think=true");
                }
            }
        }
    }
    check(cases_run == 12, "Fix1: executed exactly 12 cases (2 paths x 2 extra states x 3 stop points)");

    // Rejecting an extra token AFTER [/THINK] keeps [/THINK] emitted/evaluated and phase closed,
    // without evaluating the rejected extra token.
    {
        FakeKvEngine eng;
        eng.prompt = prompt;
        eng.kv_tail = {34, 100};
        eng.pos = 6;
        std::vector<int64_t> confirmed = {34, 100};
        int64_t pending = 555;
        bool in_think = true;
        bool fired = false;
        size_t calls = 0;
        const std::vector<int64_t> extra = {kToolCallsId, 77};
        const bool ok = think_force_close_exec(
            eng, pending, 64,
            [&](int64_t tok, int, bool is_last) { eng.kv_tail.push_back(tok); ++eng.pos; return is_last ? int64_t{888} : 0; },
            [&](int64_t tok) {
                if (calls++ == 2) return false; // reject first extra token after "\n", "[/THINK]"
                confirmed.push_back(tok);
                if (tok == kCloseId) in_think = false;
                return true;
            },
            {10, kCloseId}, &extra, PendingForceCloseKind::UnemittedCandidate,
            in_think, fired, kCloseId, kToolCallsId);
        std::vector<int64_t> want_kv = prompt;
        want_kv.insert(want_kv.end(), confirmed.begin(), confirmed.end());
        check(!ok && fired && !in_think && eng.full_kv() == want_kv,
              "Fix1: reject on extra token after [/THINK] keeps fired=true, in_think=false, KV == Stream");
    }

    // Capacity failure must not mutate KV, phase, or fired.
    {
        FakeKvEngine eng;
        eng.prompt = prompt;
        eng.kv_tail = {34, 100};
        eng.pos = 6;
        int64_t pending = 555;
        bool in_think = true;
        bool fired = false;
        const bool ok = think_force_close_exec(
            eng, pending, /*max_ctx=*/7,
            [&](int64_t tok, int, bool) { eng.kv_tail.push_back(tok); ++eng.pos; return int64_t{999}; },
            [&](int64_t) { return true; },
            {10, kCloseId}, nullptr, PendingForceCloseKind::UnemittedCandidate,
            in_think, fired, kCloseId, kToolCallsId);
        check(!ok && eng.pos == 6 && in_think && !fired && pending == 555,
              "Fix1: capacity failure leaves KV, phase, fired, and pending untouched");
    }
}

// ---------------------------------------------------------------------------
// 2. P0 — Persistent Deadline Bypass + Leading-Whitespace Controller Kill
// ---------------------------------------------------------------------------
void test_fix2_deadline_and_phase_state_machine_12_cases() {
    using hf::nemochonk::PersistentVerifyController;
    using Clock = std::chrono::steady_clock;

    const auto t0 = Clock::now();
    const auto t_deadline = t0 + std::chrono::milliseconds(1000);
    const auto eps = std::chrono::milliseconds(1);

    int cases_run = 0;
    for (int mode_idx = 0; mode_idx < 2; ++mode_idx) {
        const bool continuous = (mode_idx == 1);
        for (int prefix_idx = 0; prefix_idx < 2; ++prefix_idx) {
            const bool leading_ws = (prefix_idx == 1);
            for (int time_idx = 0; time_idx < 3; ++time_idx) {
                ++cases_run;
                const auto now = (time_idx == 0)
                    ? (t_deadline - eps)
                    : ((time_idx == 1) ? t_deadline : (t_deadline + eps));

                PersistentVerifyController ctrl;
                ctrl.continuous = continuous;
                ctrl.passes_remaining = continuous ? 0 : 2;
                ctrl.max_checks = 6;
                ctrl.max_continuous_nudges = 6;
                ctrl.min_headroom = 64;
                ctrl.think_close_id = 35;
                ctrl.cue_ids = {201, 202, 203};
                ctrl.timeout_s = 1.0;
                ctrl.start_clock(t0);

                if (leading_ws) {
                    // Simulate leading whitespace before [THINK]: MUST stay AwaitOpen!
                    ctrl.observe_think_phase(false, "   \n\t ");
                    check(ctrl.think_phase == PersistentVerifyController::ThinkPhase::AwaitOpen &&
                              !ctrl.disabled_for_turn,
                          "Fix2: leading whitespace before [THINK] stays in AwaitOpen and never disables controller");
                }
                // [THINK] arrives -> Thinking
                ctrl.observe_think_phase(true, "");
                check(ctrl.think_phase == PersistentVerifyController::ThinkPhase::Thinking &&
                          !ctrl.disabled_for_turn,
                      "Fix2: [THINK] transitions to Thinking");
                ctrl.observe_think_token(50, "working through step 1 carefully.", 34);

                const bool allow = ctrl.should_intercept(true, 35, 1024, now);
                if (time_idx == 0) {
                    check(allow, "Fix2: T-eps allows cue in both fixed and continuous modes");
                    check(ctrl.cues_requested == 1 && ctrl.cues_started == 0,
                          "Fix2: should_intercept increments requested only");
                } else {
                    check(!allow && ctrl.stop_reason == "deadline_exceeded" &&
                              ctrl.cues_requested == 0 && ctrl.cues_started == 0,
                          "Fix2: T and T+eps inject 0 cues in BOTH fixed and continuous modes");
                    // Mid-think deadline force-close MUST still work even after leading whitespace!
                    check(ctrl.should_force_close_mid_think(true, now) &&
                              ctrl.stop_reason == "deadline_exceeded",
                          "Fix2: mid-think deadline still fires after leading whitespace");
                }

                // Closing thinking transitions Thinking -> Closed (absorbing).
                ctrl.observe_think_phase(false, "");
                check(ctrl.think_phase == PersistentVerifyController::ThinkPhase::Closed &&
                          ctrl.disabled_for_turn,
                      "Fix2: Thinking -> Closed disables controller");
                ctrl.observe_think_phase(true, "");
                check(ctrl.think_phase == PersistentVerifyController::ThinkPhase::Closed &&
                          !ctrl.active() && !ctrl.should_intercept(true, 35, 1024, t_deadline - eps),
                      "Fix2: Closed state is absorbing (stray [THINK] cannot reopen)");
            }
        }
    }
    check(cases_run == 12, "Fix2: executed exactly 12 cases (2 modes x 2 prefixes x 3 times)");

    // Unified gate order: Cancel -> Deadline -> Headroom -> Loop/Tool -> Goal -> Pass.
    {
        PersistentVerifyController ctrl;
        ctrl.continuous = false; // fixed passes must obey the same order!
        ctrl.passes_remaining = 3;
        ctrl.min_headroom = 256;
        ctrl.think_close_id = 35;
        ctrl.cue_ids = {201, 202};
        ctrl.timeout_s = 5.0;
        ctrl.start_clock(t0);
        check(!ctrl.should_intercept(true, 35, 1024, t0 + std::chrono::seconds(10), /*cancelled=*/true) &&
                  ctrl.stop_reason == "cancelled" && ctrl.disabled_for_turn,
              "Fix2: Cancel takes priority over Deadline");

        PersistentVerifyController ctrl_dl;
        ctrl_dl.continuous = false;
        ctrl_dl.passes_remaining = 3;
        ctrl_dl.min_headroom = 256;
        ctrl_dl.think_close_id = 35;
        ctrl_dl.cue_ids = {201, 202};
        ctrl_dl.timeout_s = 5.0;
        ctrl_dl.start_clock(t0);
        check(!ctrl_dl.should_intercept(true, 35, 10, t0 + std::chrono::seconds(6)) &&
                  ctrl_dl.stop_reason == "deadline_exceeded",
              "Fix2: Deadline takes priority over Headroom in fixed-pass mode");

        PersistentVerifyController ctrl_hr;
        ctrl_hr.continuous = false;
        ctrl_hr.passes_remaining = 3;
        ctrl_hr.min_headroom = 256;
        ctrl_hr.think_close_id = 35;
        ctrl_hr.cue_ids = {201, 202};
        ctrl_hr.timeout_s = 5.0;
        ctrl_hr.start_clock(t0);
        check(!ctrl_hr.should_intercept(true, 35, 100, t0 + std::chrono::seconds(1)) &&
                  ctrl_hr.stop_reason == "headroom",
              "Fix2: Headroom takes priority over Pass in fixed-pass mode");

        // Fixed-pass loop guard must block repeated 24-token loop.
        PersistentVerifyController ctrl_lp;
        ctrl_lp.continuous = false;
        ctrl_lp.passes_remaining = 3;
        ctrl_lp.min_headroom = 64;
        ctrl_lp.think_close_id = 35;
        ctrl_lp.cue_ids = {201};
        ctrl_lp.start_clock(t0);
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < hf::nemochonk::ThinkLoopDetector::kDefaultNGram; ++k) {
                ctrl_lp.observe_think_token(9000 + k, "tok ", 34);
            }
        }
        check(!ctrl_lp.should_intercept(true, 35, 1024, t0) &&
                  ctrl_lp.stop_reason == "anti_loop" && ctrl_lp.disabled_for_turn,
              "Fix2: Loop guard blocks fixed-pass cue injection");
    }

    // Cancel between cue tokens + requested/started/completed/interrupted counters.
    {
        PersistentVerifyController ctrl;
        ctrl.continuous = true;
        ctrl.max_checks = 4;
        ctrl.min_headroom = 64;
        ctrl.think_close_id = 35;
        ctrl.cue_ids = {201, 202, 203, 204};
        ctrl.start_clock(t0);

        FakeKvEngine eng;
        eng.pos = 10;
        int64_t next_tok = 35;
        std::vector<int64_t> emitted;
        std::vector<int64_t> evaluated;

        // Cue 1 completes cleanly.
        check(ctrl.should_intercept(true, 35, 1024, t0), "Fix2: cue 1 requested");
        const bool ok1 = ctrl.inject_cue(
            eng, next_tok, 1024,
            [&](int64_t t, int, bool is_last) { evaluated.push_back(t); ++eng.pos; return is_last ? int64_t{77} : 0; },
            [&](int64_t t) { emitted.push_back(t); return true; },
            []() { return false; });
        check(ok1 && ctrl.cues_requested == 1 && ctrl.cues_started == 1 &&
                  ctrl.cues_completed == 1 && ctrl.cues_interrupted == 0,
              "Fix2: completed cue updates requested=1 started=1 completed=1 interrupted=0");
        check(emitted == evaluated, "Fix2: completed cue keeps emitted == evaluated");

        // Cue 2 cancelled between token 1 and token 2.
        ctrl.observe_think_token(1, "New reasoning segment with enough tokens to pass minimum length check.", 34);
        check(ctrl.should_intercept(true, 35, 1024, t0), "Fix2: cue 2 requested");
        int cancel_tick = 0;
        // cancel_fn is invoked once at entry, then before each token:
        // call 1 = entry, call 2 = before tok 0 (201), call 3 = before tok 1 (202), call 4 = before tok 2 (203).
        const bool ok2 = ctrl.inject_cue(
            eng, next_tok, 1024,
            [&](int64_t t, int, bool is_last) { evaluated.push_back(t); ++eng.pos; return is_last ? int64_t{88} : 0; },
            [&](int64_t t) { emitted.push_back(t); return true; },
            [&]() { return (++cancel_tick >= 4); });
        check(!ok2 && ctrl.cues_requested == 2 && ctrl.cues_started == 2 &&
                  ctrl.cues_completed == 1 && ctrl.cues_interrupted == 1 &&
                  ctrl.disabled_for_turn && ctrl.stop_reason == "cancelled",
              "Fix2: mid-cue cancel interrupts cleanly and tracks interrupted=1");
        check(emitted == evaluated && emitted.size() == 6u,
              "Fix2: mid-cue cancel does not evaluate cancelled token (KV == Stream)");
    }

    // Direct answer non-whitespace skipping [THINK] transitions AwaitOpen -> Closed.
    {
        PersistentVerifyController ctrl;
        ctrl.continuous = true;
        ctrl.cue_ids = {201};
        ctrl.observe_think_phase(false, "Hello");
        check(ctrl.think_phase == PersistentVerifyController::ThinkPhase::Closed &&
                  ctrl.disabled_for_turn && ctrl.stop_reason == "think_skipped",
              "Fix2: non-whitespace answer token before [THINK] transitions AwaitOpen -> Closed");
    }
}

// ---------------------------------------------------------------------------
// 3. P1 — Decouple persistent_tool_nudges=0 from Text Verify Cues (6-case matrix)
// ---------------------------------------------------------------------------
void test_fix3_tool_nudges_decoupling_6_cases() {
    using hf::nemochonk::PersistentVerifyController;
    using hf::nemochonk::parse_persistent_tool_nudges_from_json;

    check(PersistentVerifyController::kMaxToolNudgesCap == 32,
          "Fix3: kMaxToolNudgesCap == 32");
    std::string err;
    int val = -1;
    check(!parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", "bad"}}, val, err) &&
              err.find("[0, 32]") != std::string::npos && err.find("[0, 8]") == std::string::npos,
          "Fix3: non-integer validation error string matches cap [0, 32]");
    check(!parse_persistent_tool_nudges_from_json(nlohmann::json{{"persistent_tool_nudges", 1.5}}, val, err) &&
              err.find("[0, 32]") != std::string::npos && err.find("[0, 8]") == std::string::npos,
          "Fix3: fractional float validation error string matches cap [0, 32]");

    const nlohmann::json inputs[3] = {
        nlohmann::json::object(),                              // omitted -> default 3
        nlohmann::json{{"persistent_tool_nudges", 0}},         // explicit 0
        nlohmann::json{{"persistent_tool_nudges", 1}},         // explicit 1
    };
    const int expected_no_tools[3] = {6, 6, 6};
    const int expected_tools[3]    = {3, 0, 1};

    int cases_run = 0;
    for (int tool_state = 0; tool_state < 2; ++tool_state) {
        const bool has_active_tools = (tool_state == 1);
        for (int v_idx = 0; v_idx < 3; ++v_idx) {
            ++cases_run;
            int parsed = -1;
            std::string perr;
            check(parse_persistent_tool_nudges_from_json(inputs[v_idx], parsed, perr),
                  "Fix3: matrix JSON parses cleanly");

            PersistentVerifyController ctrl;
            ctrl.continuous = true;
            ctrl.has_active_tools = has_active_tools;
            ctrl.max_continuous_nudges = 6;
            ctrl.max_checks = 8;
            ctrl.max_tool_nudges = parsed;
            ctrl.cues_suppressed = (ctrl.max_continuous_nudges == 0); // matches run_generation
            ctrl.min_headroom = 64;
            ctrl.think_close_id = 35;
            ctrl.cue_ids = {201};

            const int want = has_active_tools ? expected_tools[v_idx] : expected_no_tools[v_idx];
            check(ctrl.effective_max_checks() == want,
                  "Fix3: 6-case matrix matches expected effective_max_checks");
            const bool intercept = ctrl.should_intercept(true, 35, 1024);
            check(intercept == (want > 0),
                  "Fix3: persistent_tool_nudges=0 disables tools ONLY, never text verify cues");
        }
    }
    check(cases_run == 6, "Fix3: executed exactly 6 matrix cases (2 tool states x 3 values)");
}

// ---------------------------------------------------------------------------
// 4. P1 — PersistV3ThinkExitTracker Valid-Feature Gate
// ---------------------------------------------------------------------------
void test_fix4_v3_valid_feature_gate() {
    using hf::nemochonk::PersistV3ThinkExitTracker;

    // Missing both entropy and p_think_close: uninitialized 0.0 MUST NOT trigger or suppress cues!
    {
        PersistV3ThinkExitTracker tr;
        tr.configure(/*enabled=*/true, /*lambda=*/0.4f, /*round=*/0, /*locked=*/false);
        tr.set_in_think(true);
        for (int i = 0; i < 48; ++i) {
            tr.observe_think_token();
            tr.observe_think_piece("word ");
        }
        tr.observe_think_piece("\n\n");
        tr.update_exit_score();
        check(!tr.has_entropy && !tr.has_p_think_close && !tr.has_required_features(),
              "Fix4: uninitialized tracker has false validity flags");
        check(tr.is_shadow_only() && !tr.active_exit_ready(),
              "Fix4: missing features keep V3 in shadow-only mode and do not suppress verify cues");
        check(tr.think_exit_score == 0.0f && !tr.should_force_think_close(),
              "Fix4: uninitialized 0.0 never produces synthetic 0.5 exit score or fires exit");
    }

    // Only entropy valid (missing p_think_close) -> still shadow-only.
    {
        PersistV3ThinkExitTracker tr;
        tr.configure(true, 0.2f, 0, false);
        tr.set_in_think(true);
        for (int i = 0; i < 40; ++i) {
            tr.observe_think_token();
            tr.observe_entropy(3.0f);
        }
        tr.observe_think_piece("\n\n");
        tr.update_exit_score();
        check(tr.has_entropy && !tr.has_p_think_close && tr.is_shadow_only() &&
                  !tr.active_exit_ready() && !tr.should_force_think_close() && tr.think_exit_score == 0.0f,
              "Fix4: missing p_think_close keeps V3 shadow-only");
    }

    // Only p_think_close valid (missing entropy) -> still shadow-only.
    {
        PersistV3ThinkExitTracker tr;
        tr.configure(true, 0.2f, 0, false);
        tr.set_in_think(true);
        for (int i = 0; i < 40; ++i) tr.observe_think_token();
        tr.set_p_think_close(0.95f);
        tr.observe_think_piece("\n\n");
        tr.update_exit_score();
        check(!tr.has_entropy && tr.has_p_think_close && tr.is_shadow_only() &&
                  !tr.active_exit_ready() && !tr.should_force_think_close() && tr.think_exit_score == 0.0f,
              "Fix4: missing entropy keeps V3 shadow-only");
    }

    // Invalid NaN / out-of-range values never flip validity flags.
    {
        PersistV3ThinkExitTracker tr;
        tr.observe_entropy(std::numeric_limits<float>::quiet_NaN());
        tr.observe_entropy(-1.0f);
        tr.set_p_think_close(std::numeric_limits<float>::quiet_NaN());
        tr.set_p_think_close(1.5f);
        tr.set_p_think_close(-0.1f);
        check(!tr.has_entropy && !tr.has_p_think_close,
              "Fix4: invalid NaN / out-of-range entropy and p_close ignored");
    }

    // Paragraph-boundary latch clears on new non-blank text (whitespace preserves it).
    {
        PersistV3ThinkExitTracker tr;
        tr.configure(true, 0.4f, 0, false);
        tr.set_in_think(true);
        for (int i = 0; i < 40; ++i) {
            tr.observe_think_token();
            tr.observe_entropy(3.0f);
        }
        tr.set_p_think_close(0.9f);
        tr.observe_think_piece("\n\n");
        check(tr.at_paragraph_boundary && tr.active_exit_ready() && tr.should_force_think_close(),
              "Fix4: valid features trigger at paragraph boundary");
        tr.observe_think_piece("   \t ");
        check(tr.at_paragraph_boundary, "Fix4: trailing whitespace preserves paragraph boundary");
        tr.observe_think_piece("continuing thought");
        check(!tr.at_paragraph_boundary && !tr.should_force_think_close(),
              "Fix4: non-blank text clears paragraph boundary latch immediately");
    }

    // Disabled V3 never reports active_exit_ready() -> cues never suppressed.
    {
        PersistV3ThinkExitTracker tr;
        tr.configure(false, 0.5f, 0, false);
        tr.observe_entropy(2.0f);
        tr.set_p_think_close(0.9f);
        check(!tr.active_exit_ready() && tr.is_shadow_only(),
              "Fix4: disabled V3 never suppresses verify cues");
    }
}

// ---------------------------------------------------------------------------
// 5. P1 — ThinkBudget Monotonic Reserve & Off / 0 / Unlimited
// ---------------------------------------------------------------------------
void test_fix5_think_budget_monotonic_and_modes() {
    using hf::ThinkBudgetMode;
    using hf::monotonic_answer_reserve;
    using hf::plan_think_budget;
    using hf::resolve_think_budget_plan;
    using hf::think_limit;

    check(monotonic_answer_reserve(256) == 171, "Fix5: reserve(256) == ceil(512/3) == 171");
    check(monotonic_answer_reserve(257) == 172, "Fix5: reserve(257) == ceil(514/3) == 172");
    check(monotonic_answer_reserve(384) == 256, "Fix5: reserve(384) == 256");
    check(think_limit(-1, 10000, 256) == 85, "Fix5: N=256 cap == 85");
    check(think_limit(-1, 10000, 257) == 85, "Fix5: N=257 cap == 85 (no 86->1 cliff)");
    check(think_limit(-1, 10000, 384) == 128, "Fix5: N=384 cap == 128");
    check(think_limit(-1, 10000, 385) == 129, "Fix5: N=385 cap == 129");
    check(think_limit(-1, 10000, 256, /*close_cost=*/2) == 83, "Fix5: close_cost subtracted cleanly");

    // Monotonic sweep across N = 0..1024 for requested = 10000.
    int prev = 0;
    for (int n = 0; n <= 1024; ++n) {
        const auto p = plan_think_budget(true, 10000, n, /*close_cost=*/2);
        check(p.limit >= prev, "Fix5: cap is monotonically non-decreasing across N=0..1024");
        prev = p.limit;
    }

    // Explicit Off / Zero (0 = direct answer) / Limited / Unlimited (-1).
    const auto p_off = plan_think_budget(false, -1, 4096);
    check(p_off.mode == ThinkBudgetMode::Off && p_off.limit == 0 && p_off.is_zero_or_off(),
          "Fix5: Off mode yields limit=0");

    const auto p_zero = plan_think_budget(true, 0, 4096);
    check(p_zero.mode == ThinkBudgetMode::Zero && p_zero.limit == 0 && p_zero.is_zero_or_off() &&
              !p_zero.is_unlimited(),
          "Fix5: explicit 0 yields Zero (direct answer, zero think), NOT Unlimited");

    const auto p_tiny = plan_think_budget(true, 50, 4, /*close_cost=*/2);
    check(p_tiny.mode == ThinkBudgetMode::Zero && p_tiny.limit == 0 && !p_tiny.is_unlimited(),
          "Fix5: zero remaining after reserve+close_cost yields Zero, NOT Unlimited");

    const auto p_unl = plan_think_budget(true, -1, 4096);
    check(p_unl.mode == ThinkBudgetMode::Unlimited && p_unl.limit == -1 && p_unl.is_unlimited(),
          "Fix5: -1 yields Unlimited");

    const auto r_unl = resolve_think_budget_plan(true, -1, 0, 4096);
    check(r_unl.mode == ThinkBudgetMode::Unlimited && r_unl.limit == -1,
          "Fix5: resolve_think_budget_plan(cfg=-1, client=0) yields Unlimited (-1)");
    check(think_limit(-1, 0, 4096) == 0 && think_limit(0, 0, 4096) == 2048,
          "Fix5: legacy think_limit(-1,0,4096)==0 and (0,0,4096)==2048 preserved");
}

// ---------------------------------------------------------------------------
// 6. P1 — Loop-Recovery CLM Exclusion + Synthetic Cue Filter + K64 Inner Stop
// ---------------------------------------------------------------------------
void test_fix6_clm_exclusion_and_k64_inner_stop() {
    using hf::nemochonk::InnerBurstStopReason;
    using hf::nemochonk::NemoChonkGenResult;
    using hf::nemochonk::PersistentVerifyController;
    using hf::nemochonk::check_inner_burst_post_emit_stop;
    using hf::nemochonk::extract_clean_clm_segments;
    using hf::nemochonk::should_skip_clm_learning_for_result;

    // recovered_loop skips CLM even when loop_stop_reason is empty and tool_flood_stopped is false.
    {
        NemoChonkGenResult res;
        res.finish_reason = "stop";
        check(!should_skip_clm_learning_for_result(res), "Fix6: clean turn allows CLM learning");
        res.recovered_loop = true;
        check(should_skip_clm_learning_for_result(res),
              "Fix6: recovered_loop=true excludes turn from CLM even when recovery succeeded");
    }

    // Synthetic cue/reminder tokens are 100% excluded from CLM and segments never bridge across cues.
    {
        const std::vector<int64_t> prompt = {1, 2, 3, 4};
        std::vector<int64_t> gen;
        for (int64_t i = 0; i < 8; ++i) gen.push_back(100 + i);     // [0..8)   clean seg 1
        const size_t cue1_b = gen.size();
        for (int64_t i = 0; i < 4; ++i) gen.push_back(9000 + i);    // [8..12)  synthetic cue 1
        const size_t cue1_e = gen.size();
        for (int64_t i = 0; i < 3; ++i) gen.push_back(200 + i);     // [12..15) too short (<6)
        const size_t cue2_b = gen.size();
        for (int64_t i = 0; i < 2; ++i) gen.push_back(9500 + i);    // [15..17) synthetic reminder
        const size_t cue2_e = gen.size();
        for (int64_t i = 0; i < 7; ++i) gen.push_back(300 + i);     // [17..24) clean seg 2

        const auto segs = extract_clean_clm_segments(
            prompt, gen, {{cue1_b, cue1_e}, {cue2_b, cue2_e}}, /*prompt_ctx_cap=*/4u, /*min_seg_tokens=*/6u);
        check(segs.size() == 2u, "Fix6: splits cleanly around synthetic cues and drops short middle span");
        check(segs[0].first_target_idx == 4u && segs[0].tokens.size() == 12u,
              "Fix6: first clean segment keeps prompt tail as context only");
        check(segs[1].first_target_idx == 0u && segs[1].tokens.size() == 7u,
              "Fix6: post-cue segment carries no cross-cue context");
        std::unordered_set<int32_t> seen;
        for (const auto& s : segs) {
            for (int32_t t : s.tokens) seen.insert(t);
        }
        int synth_found = 0;
        for (int32_t t = 9000; t < 9600; ++t) {
            if (seen.count(t)) ++synth_found;
        }
        check(synth_found == 0, "Fix6: 0 synthetic cue/reminder tokens ever enter CLM");
    }

    // Schnellspur K=64 burst inner stop: deadline and loop flags stop at exact token (0 overshoot).
    {
        const auto t0 = std::chrono::steady_clock::now();
        PersistentVerifyController ctrl_dl;
        ctrl_dl.continuous = true;
        ctrl_dl.timeout_s = 1.0;
        ctrl_dl.start_clock(t0);
        int committed = 0;
        InnerBurstStopReason stopped_reason = InnerBurstStopReason::None;
        for (int i = 0; i < 64; ++i) {
            ++committed;
            // Deadline expires exactly on committed token index 5 (6th token).
            const auto now = (i >= 5)
                ? (t0 + std::chrono::milliseconds(1000))
                : (t0 + std::chrono::milliseconds(999));
            stopped_reason = check_inner_burst_post_emit_stop(
                false, true, true, ctrl_dl, false, false, false, false, now);
            if (stopped_reason != InnerBurstStopReason::None) break;
        }
        check(committed == 6 && stopped_reason == InnerBurstStopReason::PersistentMidClose &&
                  ctrl_dl.stop_reason == "deadline_exceeded",
              "Fix6: K64 burst stops at exact deadline token (0 overshoot, not 63 tokens)");

        PersistentVerifyController ctrl_lp;
        ctrl_lp.continuous = true;
        int committed_lp = 0;
        InnerBurstStopReason stopped_lp = InnerBurstStopReason::None;
        for (int i = 0; i < 64; ++i) {
            ++committed_lp;
            const bool loop_flag = (i == 11);
            stopped_lp = check_inner_burst_post_emit_stop(
                loop_flag, true, true, ctrl_lp, false, false, false, false, t0);
            if (stopped_lp != InnerBurstStopReason::None) break;
        }
        check(committed_lp == 12 && stopped_lp == InnerBurstStopReason::ThinkLoopClose,
              "Fix6: K64 burst stops at exact think-loop flag token (0 overshoot)");
    }
}

// ---------------------------------------------------------------------------
// 7. P1 — evict_planner.hpp (regime, tier, lora) = 18 Classes & pos + M Check
// ---------------------------------------------------------------------------
void test_fix7_evict_18_classes_and_pos_plus_m() {
    using hf::CostBasedDraftPlanner;
    using hf::DraftSource;

    check(CostBasedDraftPlanner::NUM_COST_CLASSES == 18, "Fix7: NUM_COST_CLASSES == 18");
    check(CostBasedDraftPlanner::v4_tier_bucket(0) == 0 &&
              CostBasedDraftPlanner::v4_tier_bucket(1) == 0 &&
              CostBasedDraftPlanner::v4_tier_bucket(2) == 1 &&
              CostBasedDraftPlanner::v4_tier_bucket(3) == 2 &&
              CostBasedDraftPlanner::v4_tier_bucket(4) == 2 &&
              CostBasedDraftPlanner::v4_tier_bucket(5) == 2,
          "Fix7: v4_tier_bucket maps None/Low->0, Medium->1, High/Max/Persistent->2");

    // All 18 (ctx_regime x v4_tier x lora_active) classes are strictly isolated.
    {
        CostBasedDraftPlanner p;
        p.set_hot_tier_max_tokens(524288);
        const int64_t pos_for_r[3] = {1000, 100000, 600000};
        for (int r = 0; r < 3; ++r) {
            for (int t = 0; t < 3; ++t) {
                for (int l = 0; l < 2; ++l) {
                    const int cls = CostBasedDraftPlanner::cost_class_index(r, t, l != 0);
                    p.set_cost_class(pos_for_r[r], t, l != 0);
                    check(p.cost_class() == cls && p.context_regime() == r &&
                              p.v4_tier() == t && p.lora_active() == (l != 0),
                          "Fix7: set_cost_class selects exact (regime, tier, lora) class");
                    const float target_ms = 5.0f + static_cast<float>(cls) * 1.5f;
                    p.capture_guard_enabled = false;
                    for (int s = 0; s < 40; ++s) p.record_m1(target_ms);
                }
            }
        }
        // Round-trip verify zero cross-pollution across all 18 classes.
        for (int r = 0; r < 3; ++r) {
            for (int t = 0; t < 3; ++t) {
                for (int l = 0; l < 2; ++l) {
                    const int cls = CostBasedDraftPlanner::cost_class_index(r, t, l != 0);
                    p.set_cost_class(pos_for_r[r], t, l != 0);
                    const float target_ms = 5.0f + static_cast<float>(cls) * 1.5f;
                    check(std::fabs(p.t_m1_ms - target_ms) < 0.25f,
                          "Fix7: class table preserved with zero cross-pollution across all 18 classes");
                }
            }
        }
        // regime_saved_ mirror stays synced for default (t=0, lora=false).
        check(std::fabs(p.regime_saved_[0].t_m1_ms - 5.0f) < 0.25f &&
                  std::fabs(p.regime_saved_[2].t_m1_ms - (5.0f + 12 * 1.5f)) < 0.25f,
              "Fix7: regime_saved_ mirrors default (t=0, lora=false) slice");
    }

    // pos + M boundary tests at 524288 and after downshift to 163840.
    {
        CostBasedDraftPlanner p;
        p.set_hot_tier_max_tokens(524288);
        p.set_context_regime_for_round(524284, 4); // 524288 <= 524288 -> hot (1)
        check(p.context_regime() == 1, "Fix7: 524284 + 4 == 524288 stays in hot regime 1");
        p.set_context_regime_for_round(524286, 4); // 524290 > 524288 -> spilled (2)
        check(p.context_regime() == 2, "Fix7: 524286 + 4 == 524290 crosses into spilled regime 2");
        p.set_context_regime_for_round(524287, 1); // 524288 <= 524288 -> hot (1)
        check(p.context_regime() == 1, "Fix7: 524287 + 1 == 524288 stays in hot regime 1");
        p.set_context_regime_for_round(524287, 2); // 524289 > 524288 -> spilled (2)
        check(p.context_regime() == 2, "Fix7: 524287 + 2 == 524289 crosses into spilled regime 2");
        p.set_hot_tier_max_tokens(163840); // engine downshift
        p.set_context_regime_for_round(163839, 1);
        check(p.context_regime() == 1, "Fix7: downshift 163839 + 1 == 163840 stays in hot regime 1");
        p.set_context_regime_for_round(163839, 2);
        check(p.context_regime() == 2, "Fix7: downshift 163839 + 2 == 163841 crosses into spilled regime 2");
    }
}

} // namespace

int main() {
    test_fix1_force_close_12_case_matrix();
    test_fix2_deadline_and_phase_state_machine_12_cases();
    test_fix3_tool_nudges_decoupling_6_cases();
    test_fix4_v3_valid_feature_gate();
    test_fix5_think_budget_monotonic_and_modes();
    test_fix6_clm_exclusion_and_k64_inner_stop();
    test_fix7_evict_18_classes_and_pos_plus_m();

    if (g_fails == 0) {
        std::printf("ok (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAILED (%d of %d checks)\n", g_fails, g_checks);
    return 1;
}
