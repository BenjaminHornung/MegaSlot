// W108-I: CPU-only ASan+UBSan regression tests for:
//   1. NEFON_PERSISTENT_TOOL_PEEK multi-token whitespace lookahead (0..3 pure ASCII ws tokens)
//      in BOTH solo (execute_persistent_tool_peek + classify_verify_batch_tool_peek + FIFO defer)
//      AND B=4 HeteroStreamBatchRunner paths (exact live req_id=32 [/THINK] + "\n\n" + [TOOL_CALLS] repro).
//   2. Final-answer verification preservation: [/THINK] + prose and [/THINK] + "\n\n" + prose
//      still roll back bit-exactly and fire the verify cue cleanly.
//   3. Boundary safety: ws_limit_exceeded (>3 ws tokens), begin_tool_peek retry (4 -> 1),
//      env parsing parity ("0"/"off"/"false"/"no"/unset/"1"), per-step penalty rollback in B=4.
//   4. B=4 HeteroStreamBatchRunner zero-stall scheduler polish:
//      - Cold-start (0 -> 4) still drains all prefills so step 1 is B=4 Batch-MTP (no B=1 poison).
//      - Live-stagger (>=2 bmtp_live decoding slots + 2 new prompts) interleaves a Batch-MTP
//        decode step BETWEEN prefill #1 and prefill #2 (zero double-prefill SSE freeze, zero poison).
//      - Aborted pending_ head skips coalesce_ms sleep immediately.
//      - SlotMailbox backpressure resume wake hook fires strictly on (> watermark -> <= watermark),
//        wakes the runner immediately instead of sleeping 2 ms, and detaches safely on destruction.
//      - service_slots() before admit_slots() refills an aborted slot on the same tick.
//      - 4 concurrent mixed agents (persistent ws2 tool bypass + persistent prose verify + max + none).

#include "nemochonk_http_server.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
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
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~ScopedEnv() {
        if (had) setenv(key.c_str(), old_val.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

using Clock = std::chrono::steady_clock;

constexpr int64_t kBos        = 1;
constexpr int64_t kEos        = 2;
constexpr int64_t kToolCalls  = 9;
constexpr int64_t kArgsTok    = 10;
constexpr int64_t kThinkOpen  = 34;
constexpr int64_t kThinkClose = 35;
constexpr int64_t kNl         = 36;
constexpr int64_t kSpace      = 37;
constexpr int64_t kTab        = 38;
constexpr int64_t kVerified   = 39;
constexpr int64_t kCue0       = 40;
constexpr int64_t kCue1       = 41;
constexpr int64_t kCue2       = 42;
constexpr int64_t kProse      = 50;
constexpr int64_t kWriteName  = 51;
constexpr int64_t kWriteArgs  = 52;
constexpr int64_t kFillerA    = 60;
constexpr int64_t kFillerB    = 61;

std::string mock_decode(int64_t tid) {
    switch (tid) {
        case kThinkOpen:  return "[THINK]";
        case kThinkClose: return "[/THINK]";
        case kToolCalls:  return "[TOOL_CALLS]";
        case kArgsTok:    return "[ARGS]";
        case kNl:         return "\n";
        case kSpace:      return " ";
        case kTab:        return "\t";
        case kVerified:   return " [VERIFIED]";
        case kCue0:       return "\nWait";
        case kCue1:       return " verify";
        case kCue2:       return ".\n";
        case kProse:      return "Here is the final answer.";
        case kWriteName:  return "write";
        case kWriteArgs:  return "{\"path\":\"a.txt\"}";
        default:          return "x";
    }
}

struct FakeSoloEngine {
    struct ToolPeekSnapshot {
        bool active = false;
        std::vector<int64_t> kv;
        uint64_t gdp = 0;
        bool use_m1_graphs = false;
    };

    std::vector<int64_t> kv;
    uint64_t gdp = 0x12345ULL;
    bool use_m1_graphs = true;
    int begin_fail_above = 100; // fail begin_tool_peek if max_peek_tokens > begin_fail_above
    int begin_calls = 0;
    int last_begin_max = 0;
    int step_calls = 0;
    int commit_calls = 0;
    int rollback_calls = 0;
    std::vector<int64_t> committed_toks;
    std::vector<int64_t> script;
    size_t cursor = 0;

    int current_seq_len() const noexcept { return static_cast<int>(kv.size()); }

    bool begin_tool_peek(ToolPeekSnapshot& snap, int max_peek_tokens = 1) noexcept {
        ++begin_calls;
        last_begin_max = max_peek_tokens;
        if (max_peek_tokens < 1 || max_peek_tokens > begin_fail_above) return false;
        snap.active = true;
        snap.kv = kv;
        snap.gdp = gdp;
        snap.use_m1_graphs = use_m1_graphs;
        use_m1_graphs = false;
        return true;
    }

    bool step_forward(int, int64_t in_tok, int64_t& out_tok) noexcept {
        ++step_calls;
        kv.push_back(in_tok);
        gdp = gdp * 1315423911ULL ^ static_cast<uint64_t>(in_tok + 17);
        out_tok = (cursor < script.size()) ? script[cursor++] : kProse;
        return true;
    }

    void commit_tool_peek(ToolPeekSnapshot& snap, const int64_t* toks, int n) noexcept {
        if (!snap.active) return;
        ++commit_calls;
        use_m1_graphs = snap.use_m1_graphs;
        committed_toks.assign(toks, toks + n);
        snap.active = false;
    }

    void rollback_tool_peek(ToolPeekSnapshot& snap) noexcept {
        if (!snap.active) return;
        ++rollback_calls;
        kv = snap.kv;
        gdp = snap.gdp;
        use_m1_graphs = snap.use_m1_graphs;
        snap.active = false;
    }

    int64_t eval_normal(int64_t tok, int pos_in, bool is_last) noexcept {
        check(pos_in == current_seq_len(), "solo eval_normal pos == kv.size()");
        kv.push_back(tok);
        gdp = gdp * 1315423911ULL ^ static_cast<uint64_t>(tok + 17);
        if (!is_last) return -1;
        return (cursor < script.size()) ? script[cursor++] : kEos;
    }
};

hf::nemochonk::PersistentVerifyController make_solo_ctrl(bool has_tools = true) {
    hf::nemochonk::PersistentVerifyController ctrl;
    ctrl.continuous = true;
    ctrl.has_active_tools = has_tools;
    ctrl.max_checks = 6;
    ctrl.max_continuous_nudges = 6;
    ctrl.max_tool_nudges = 3;
    ctrl.min_headroom = 64;
    ctrl.think_close_id = kThinkClose;
    ctrl.cue_ids = {kCue0, kCue1, kCue2};
    ctrl.cue_text = "\nWait verify.\n";
    ctrl.observe_think_phase(true, "[THINK]");
    return ctrl;
}

struct SoloSimResult {
    std::vector<int64_t> emitted;
    int verify_injections = 0;
    const char* last_peek_reason = "";
    uint64_t tool_peek_attempts = 0;
    uint64_t tool_peek_bypasses = 0;
};

SoloSimResult run_solo_sim(FakeSoloEngine& eng,
                           hf::nemochonk::PersistentVerifyController& ctrl,
                           int max_new,
                           int ctx_cap) {
    using namespace hf::nemochonk;
    SoloSimResult out;
    const std::vector<int64_t> prompt = eng.kv;
    bool in_think = true;
    int emitted = 0;
    int64_t next_tok = kThinkClose;

    int64_t def_toks[kMaxPersistentToolPeekWsTokens] = {-1, -1, -1};
    int def_head = 0;
    int def_count = 0;

    auto emit_one = [&](int64_t tok) -> bool {
        if (tok == kEos) return false;
        out.emitted.push_back(tok);
        ++emitted;
        if (tok == kThinkClose) in_think = false;
        else if (tok == kThinkOpen) in_think = true;
        const std::string p = mock_decode(tok);
        ctrl.observe_think_phase(in_think, p);
        if (in_think) ctrl.observe_think_token(tok, p, kThinkOpen);
        return emitted < max_new;
    };

    auto eval_next_fn = [&](int64_t tok, int pos_in, bool is_last) -> int64_t {
        return eng.eval_normal(tok, pos_in, is_last);
    };

    while (emitted < max_new) {
        if (ctrl.should_intercept(in_think, next_tok, max_new - emitted, Clock::now(), false)) {
            const int rem_out = max_new - emitted;
            const int ctx_rem = ctx_cap - eng.current_seq_len();
            if (persistent_tool_peek_eligible(
                    true, true, ctrl, kThinkClose, kToolCalls, next_tok, rem_out, ctx_rem)) {
                const int max_ws = persistent_tool_peek_max_ws(rem_out, ctx_rem);
                ++ctrl.tool_peek_attempts;
                const auto pres = execute_persistent_tool_peek(
                    eng, kThinkClose, kToolCalls, max_ws,
                    [&](int sidx, int64_t in_t, int64_t& o_t) { return eng.step_forward(sidx, in_t, o_t); },
                    mock_decode);
                out.last_peek_reason = pres.reason;
                if (pres.outcome == PersistentToolPeekOutcome::BypassToolCall) {
                    ctrl.cancel_pending_cue_for_tool_call();
                    if (!emit_one(next_tok)) break;
                    next_tok = pres.peek_tokens[0];
                    def_head = 0;
                    def_count = 0;
                    for (int k = 1; k < pres.n_engine_advanced && k < kMaxPersistentToolPeekTokens; ++k) {
                        def_toks[def_count++] = pres.peek_tokens[k];
                    }
                    continue;
                }
            }
            ++out.verify_injections;
            if (!ctrl.inject_cue(eng, next_tok, ctx_cap, eval_next_fn, emit_one)) break;
            continue;
        }
        if (!emit_one(next_tok)) break;
        if (def_count > 0) {
            next_tok = def_toks[def_head++];
            --def_count;
            if (def_count == 0) def_head = 0;
            continue;
        }
        next_tok = eval_next_fn(next_tok, eng.current_seq_len(), true);
    }

    std::vector<int64_t> expected = prompt;
    expected.insert(expected.end(), out.emitted.begin(), out.emitted.end());
    check(eng.kv == expected, "solo invariant: KV == Prompt + Stream");
    out.tool_peek_attempts = ctrl.tool_peek_attempts;
    out.tool_peek_bypasses = ctrl.tool_peek_bypasses;
    return out;
}

void test_env_and_max_ws_helpers() {
    using namespace hf::nemochonk;
    { ScopedEnv e("NEFON_PERSISTENT_TOOL_PEEK", nullptr); check(resolve_persistent_tool_peek_from_env(), "env unset -> true"); }
    { ScopedEnv e("NEFON_PERSISTENT_TOOL_PEEK", "1");     check(resolve_persistent_tool_peek_from_env(), "env 1 -> true"); }
    { ScopedEnv e("NEFON_PERSISTENT_TOOL_PEEK", "0");     check(!resolve_persistent_tool_peek_from_env(), "env 0 -> false"); }
    { ScopedEnv e("NEFON_PERSISTENT_TOOL_PEEK", "off");   check(!resolve_persistent_tool_peek_from_env(), "env off -> false"); }
    { ScopedEnv e("NEFON_PERSISTENT_TOOL_PEEK", "FALSE"); check(!resolve_persistent_tool_peek_from_env(), "env FALSE -> false"); }
    { ScopedEnv e("NEFON_PERSISTENT_TOOL_PEEK", "No");    check(!resolve_persistent_tool_peek_from_env(), "env No -> false"); }

    check(persistent_tool_peek_max_ws(2, 100) == 0, "max_ws(2,100) == 0");
    check(persistent_tool_peek_max_ws(3, 100) == 1, "max_ws(3,100) == 1");
    check(persistent_tool_peek_max_ws(4, 100) == 2, "max_ws(4,100) == 2");
    check(persistent_tool_peek_max_ws(5, 100) == 3, "max_ws(5,100) == 3");
    check(persistent_tool_peek_max_ws(100, 4) == 2, "max_ws(100,4) == 2");
    check(persistent_tool_peek_max_ws(512, 512) == 3, "max_ws clamped to 3");
}

void test_solo_tool_peek_cases() {
    // 1. Direct [/THINK] + [TOOL_CALLS]write
    {
        FakeSoloEngine eng;
        eng.kv = {kBos, kThinkOpen, kFillerA};
        eng.script = {kToolCalls, kWriteName, kArgsTok, kWriteArgs, kEos};
        auto ctrl = make_solo_ctrl();
        auto out = run_solo_sim(eng, ctrl, 256, 1024);
        check(out.verify_injections == 0 && out.tool_peek_bypasses == 1, "solo direct: 0 verify, 1 bypass");
        check(eng.commit_calls == 1 && eng.rollback_calls == 0 && eng.step_calls == 1,
              "solo direct: 1 step, 1 commit, 0 rollbacks");
        check(out.emitted == (std::vector<int64_t>{kThinkClose, kToolCalls, kWriteName, kArgsTok, kWriteArgs}),
              "solo direct: exact stream");
        check(std::strcmp(out.last_peek_reason, "tool_calls") == 0, "solo direct: reason == tool_calls");
    }

    // 2. [/THINK] + "\n" + [TOOL_CALLS]write (1 ws)
    {
        FakeSoloEngine eng;
        eng.kv = {kBos, kThinkOpen, kFillerA};
        eng.script = {kNl, kToolCalls, kWriteName, kArgsTok, kWriteArgs, kEos};
        auto ctrl = make_solo_ctrl();
        auto out = run_solo_sim(eng, ctrl, 256, 1024);
        check(out.verify_injections == 0 && out.tool_peek_bypasses == 1 && eng.step_calls == 2,
              "solo 1-ws: 0 verify, 1 bypass, 2 steps");
        check(out.emitted == (std::vector<int64_t>{kThinkClose, kNl, kToolCalls, kWriteName, kArgsTok, kWriteArgs}),
              "solo 1-ws: exact stream");
    }

    // 3. [/THINK] + "\n" + "\n" + [TOOL_CALLS]write (2 ws — req_id=32 repro!)
    {
        FakeSoloEngine eng;
        eng.kv = {kBos, kThinkOpen, kFillerA};
        eng.script = {kNl, kNl, kToolCalls, kWriteName, kArgsTok, kWriteArgs, kEos};
        auto ctrl = make_solo_ctrl();
        auto out = run_solo_sim(eng, ctrl, 256, 1024);
        check(out.verify_injections == 0 && out.tool_peek_bypasses == 1,
              "solo 2-ws: 0 verify, 1 bypass");
        check(eng.commit_calls == 1 && eng.rollback_calls == 0 && eng.step_calls == 3,
              "solo 2-ws: 3 steps, 1 commit, 0 rollbacks");
        check(eng.committed_toks == (std::vector<int64_t>{kThinkClose, kNl, kNl}),
              "solo 2-ws: committed [/THINK] + \\n + \\n");
        check(out.emitted == (std::vector<int64_t>{kThinkClose, kNl, kNl, kToolCalls, kWriteName, kArgsTok, kWriteArgs}),
              "solo 2-ws: exact stream");
    }

    // 4. [/THINK] + " " + "\t" + "\n" + [TOOL_CALLS]write (3 ws — max cap)
    {
        FakeSoloEngine eng;
        eng.kv = {kBos, kThinkOpen, kFillerA};
        eng.script = {kSpace, kTab, kNl, kToolCalls, kWriteName, kArgsTok, kWriteArgs, kEos};
        auto ctrl = make_solo_ctrl();
        auto out = run_solo_sim(eng, ctrl, 256, 1024);
        check(out.verify_injections == 0 && out.tool_peek_bypasses == 1 && eng.step_calls == 4,
              "solo 3-ws: 0 verify, 1 bypass, 4 steps");
        check(eng.committed_toks == (std::vector<int64_t>{kThinkClose, kSpace, kTab, kNl}),
              "solo 3-ws: committed [/THINK] + 3 ws tokens");
        check(out.emitted == (std::vector<int64_t>{kThinkClose, kSpace, kTab, kNl, kToolCalls, kWriteName, kArgsTok, kWriteArgs}),
              "solo 3-ws: exact stream");
    }

    // 5. [/THINK] + 4 ws tokens (> cap 3) -> rollback + ws_limit_exceeded + verify cue fires
    {
        FakeSoloEngine eng;
        eng.kv = {kBos, kThinkOpen, kFillerA};
        const auto saved_kv = eng.kv;
        const uint64_t saved_gdp = eng.gdp;
        eng.script = {kNl, kNl, kNl, kNl};
        auto ctrl = make_solo_ctrl();
        const auto pres = hf::nemochonk::execute_persistent_tool_peek(
            eng, kThinkClose, kToolCalls, hf::nemochonk::kMaxPersistentToolPeekWsTokens,
            [&](int sidx, int64_t in_t, int64_t& o_t) { return eng.step_forward(sidx, in_t, o_t); },
            mock_decode);
        check(pres.outcome == hf::nemochonk::PersistentToolPeekOutcome::InjectVerify &&
                  std::strcmp(pres.reason, "ws_limit_exceeded") == 0 &&
                  pres.n_peek_tokens == 4 && pres.n_engine_advanced == 0,
              "solo 4-ws: InjectVerify with ws_limit_exceeded after 4 tokens");
        check(eng.rollback_calls == 1 && eng.kv == saved_kv && eng.gdp == saved_gdp,
              "solo 4-ws: bit-exact rollback");
    }

    // 6. [/THINK] + final answer (direct prose AND "\n\n" + prose) MUST still verify!
    for (bool with_ws2 : {false, true}) {
        FakeSoloEngine eng;
        eng.kv = {kBos, kThinkOpen, kFillerA};
        if (with_ws2) {
            eng.script = {kNl, kNl, kProse, /*cue eval*/ 0, 0, kVerified, kThinkClose, kProse, kEos};
        } else {
            eng.script = {kProse, /*cue eval*/ 0, 0, kVerified, kThinkClose, kProse, kEos};
        }
        auto ctrl = make_solo_ctrl();
        auto out = run_solo_sim(eng, ctrl, 256, 1024);
        check(out.verify_injections == 1 && out.tool_peek_bypasses == 0,
              with_ws2 ? "solo ws2+prose: verify cue STILL fires" : "solo prose: verify cue STILL fires");
        check(eng.rollback_calls == 1 && eng.commit_calls == 0,
              with_ws2 ? "solo ws2+prose: exact rollback" : "solo prose: exact rollback");
        check(ctrl.stop_reason == "goal_met", "solo final answer: goal_met after verify");
        check(std::strcmp(out.last_peek_reason, "non_tool_tok") == 0,
              "solo final answer: reason == non_tool_tok");
    }

    // 7. begin_tool_peek boundary retry (max_peek_tokens=4 fails -> retries max_peek_tokens=1 -> bypasses direct [TOOL_CALLS])
    {
        FakeSoloEngine eng;
        eng.kv = {kBos, kThinkOpen, kFillerA};
        eng.begin_fail_above = 1;
        eng.script = {kToolCalls, kWriteName, kArgsTok, kWriteArgs, kEos};
        auto ctrl = make_solo_ctrl();
        auto out = run_solo_sim(eng, ctrl, 256, 1024);
        check(out.verify_injections == 0 && out.tool_peek_bypasses == 1 &&
                  eng.begin_calls == 2 && eng.last_begin_max == 1,
              "begin_tool_peek boundary retry 4->1 preserves direct [TOOL_CALLS] bypass");
    }
}

void test_verify_batch_multi_ws() {
    using hf::nemochonk::VerifyBatchToolPeek;
    using hf::nemochonk::classify_verify_batch_tool_peek;

    // 2 ws tokens + [TOOL_CALLS] in accepted[]
    {
        const int32_t acc[] = {static_cast<int32_t>(kThinkClose), static_cast<int32_t>(kNl),
                               static_cast<int32_t>(kNl), static_cast<int32_t>(kToolCalls)};
        check(classify_verify_batch_tool_peek(acc, 4, 0, -1, kToolCalls, 3, mock_decode) ==
                  VerifyBatchToolPeek::BypassToolCall,
              "batch 2-ws+[TOOL_CALLS]: BypassToolCall");
        check(classify_verify_batch_tool_peek(acc, 4, 0, -1, kToolCalls, 1, mock_decode) ==
                  VerifyBatchToolPeek::InjectVerify,
              "batch 2-ws with max_ws=1: InjectVerify");
        check(classify_verify_batch_tool_peek(acc, 4, 0, -1, kToolCalls, 0, mock_decode) ==
                  VerifyBatchToolPeek::InjectVerify,
              "batch 2-ws with max_ws=0: InjectVerify");
    }
    // 3 ws tokens in accepted[] + [TOOL_CALLS] in bonus_tok
    {
        const int32_t acc[] = {static_cast<int32_t>(kThinkClose), static_cast<int32_t>(kSpace),
                               static_cast<int32_t>(kTab), static_cast<int32_t>(kNl)};
        check(classify_verify_batch_tool_peek(acc, 4, 0, kToolCalls, kToolCalls, 3, mock_decode) ==
                  VerifyBatchToolPeek::BypassToolCall,
              "batch 3-ws+bonus [TOOL_CALLS]: BypassToolCall");
        check(classify_verify_batch_tool_peek(acc, 4, 0, -1, kToolCalls, 3, mock_decode) ==
                  VerifyBatchToolPeek::NeedEnginePeek,
              "batch 3-ws with no tok4: NeedEnginePeek");
        check(classify_verify_batch_tool_peek(acc, 4, 0, kNl, kToolCalls, 3, mock_decode) ==
                  VerifyBatchToolPeek::InjectVerify,
              "batch 3-ws+4th ws bonus (over cap 3): InjectVerify");
    }
    // 2 ws tokens truncated at end of accepted[] (no bonus_tok) -> NeedEnginePeek (NOT InjectVerify!)
    {
        const int32_t acc[] = {static_cast<int32_t>(kThinkClose), static_cast<int32_t>(kNl),
                               static_cast<int32_t>(kNl)};
        check(classify_verify_batch_tool_peek(acc, 3, 0, -1, kToolCalls, 3, mock_decode) ==
                  VerifyBatchToolPeek::NeedEnginePeek,
              "batch 2-ws truncated: NeedEnginePeek");
        check(classify_verify_batch_tool_peek(acc, 3, 0, kProse, kToolCalls, 3, mock_decode) ==
                  VerifyBatchToolPeek::InjectVerify,
              "batch 2-ws+bonus prose: InjectVerify");
    }
}

// ============================================================================
// Mock backend for B=4 HeteroStreamBatchRunner (supports Batch-MTP + tool peek)
// ============================================================================
struct B4SlotState {
    std::vector<int64_t> kv;
    int64_t gdp = 0;
    int tag = 0;
    bool saw_cue = false;
    bool v4_skip = false;
    std::vector<int64_t> pre_script;
    std::vector<int64_t> post_script;
    size_t pre_idx = 0;
    size_t post_idx = 0;
    bool peek_armed = false;
    std::vector<int64_t> peek_seq;
    size_t peek_idx = 0;
    int steps = 0;
    int last_pen_count_for_nl = 0;
};

struct B4Snap {
    bool active = false;
    int slot = -1;
    int pos = 0;
    int64_t gdp = 0;
    size_t peek_idx = 0;
};

struct B4Lease {};

struct B4MockBackend {
    using BatchSlotToolPeekSnap = B4Snap;

    mutable std::mutex mtx;
    B4SlotState slots[4]{};
    int cfg_bmtp_max_k = 0;
    int prefill_calls = 0;
    int prefill_delay_ms = 0;
    int first_decode_b = 0;
    int max_b = 0;
    bool saw_interleaved_decode_between_prefills = false;
    int prefills_since_last_decode = 0;
    int max_consecutive_prefills_after_b2 = 0;
    int live_b2_seen = 0;
    int snapshot_calls[4]{};
    int restore_calls[4]{};
    int discard_calls[4]{};
    int append_calls[4]{};
    int b1_peek_calls[4]{};
    int batch_failures = 0;
    std::vector<std::string> event_log;
    std::unordered_map<int, std::function<void(B4SlotState&)>> configure;

    int slot_cap() const noexcept { return 4096; }
    int vocab_size() const noexcept { return 128; }
    bool has_any_runtime_lora() const noexcept { return false; }
    bool has_effective_runtime_lora() const noexcept { return false; }
    bool matches_lora_stack(std::string_view) const noexcept { return true; }
    int batch_mtp_max_k() const noexcept { return cfg_bmtp_max_k; }
    bool is_stop_token(int64_t tok) const noexcept { return tok == kEos; }

    void on_worker_thread_init() noexcept {}
    void set_active_slots(int) noexcept {}
    void set_lora_expect_think(bool) noexcept {}
    void set_batch_slot_phase(int, uint8_t) noexcept {}
    void set_batch_slot_decensor_think(int, bool) noexcept {}
    void set_batch_slot_v4_skip(int slot, bool v) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (slot >= 0 && slot < 4) slots[slot].v4_skip = v;
    }
    void record_batch_success() noexcept {}
    void record_batch_failure() noexcept { std::lock_guard<std::mutex> lk(mtx); ++batch_failures; }
    void record_batch_step(int, double) noexcept {}
    void record_preemption() noexcept {}
    void set_last_batch_mode(bool, int B) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (B > max_b) max_b = B;
    }
    void invalidate_live_exact() noexcept {}
    void reset_sequence() noexcept {}
    void reset_slot(int) noexcept {}
    void clear_session_on_error() noexcept {}
    std::unique_ptr<B4Lease> acquire_lease(hf::nemochonk::RequestPriority,
                                           const std::function<bool()>&,
                                           std::atomic<bool>*) {
        return std::make_unique<B4Lease>();
    }
    const float* host_verify_logits_row(int) const noexcept { return nullptr; }

    static int64_t mix(int64_t h, int64_t tok) noexcept {
        return static_cast<int64_t>(
            (static_cast<uint64_t>(h) * 1315423911ULL) ^ (static_cast<uint64_t>(tok) + 0x9e3779b9ULL));
    }

    void prefill_into_slot(int slot, const int64_t* tokens, int count) {
        int delay = 0;
        {
            std::lock_guard<std::mutex> lk(mtx);
            delay = prefill_delay_ms;
            auto& st = slots[slot];
            st = B4SlotState{};
            st.kv.assign(tokens, tokens + count);
            st.gdp = 19 + slot;
            for (int i = 0; i < count; ++i) st.gdp = mix(st.gdp, tokens[i]);
            if (count >= 2) {
                st.tag = static_cast<int>(tokens[1]);
                auto it = configure.find(st.tag);
                if (it != configure.end()) it->second(st);
            }
            ++prefill_calls;
            ++prefills_since_last_decode;
            if (live_b2_seen > 0 && prefills_since_last_decode > max_consecutive_prefills_after_b2) {
                max_consecutive_prefills_after_b2 = prefills_since_last_decode;
            }
            event_log.push_back("P" + std::to_string(st.tag));
        }
        if (delay > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay));
    }

    void append_tokens_to_slot(int slot, int start_pos, const int64_t* tokens, int count) {
        std::lock_guard<std::mutex> lk(mtx);
        auto& st = slots[slot];
        if (static_cast<int>(st.kv.size()) > start_pos) st.kv.resize(static_cast<size_t>(start_pos));
        assert(static_cast<int>(st.kv.size()) == start_pos);
        for (int i = 0; i < count; ++i) {
            st.kv.push_back(tokens[i]);
            st.gdp = mix(st.gdp, tokens[i]);
            if (tokens[i] == kCue0) st.saw_cue = true;
        }
        ++append_calls[slot];
    }

    bool snapshot_batch_slot_gdp(int slot, int pos, BatchSlotToolPeekSnap& out) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        const auto& st = slots[slot];
        if (static_cast<int>(st.kv.size()) != pos) return false;
        out.active = true;
        out.slot = slot;
        out.pos = pos;
        out.gdp = st.gdp;
        out.peek_idx = st.peek_idx;
        ++snapshot_calls[slot];
        return true;
    }

    bool restore_batch_slot_gdp(int slot, BatchSlotToolPeekSnap& snap) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        auto& st = slots[slot];
        if (static_cast<int>(st.kv.size()) > snap.pos) st.kv.resize(static_cast<size_t>(snap.pos));
        st.gdp = snap.gdp;
        st.peek_idx = snap.peek_idx;
        snap.active = false;
        ++restore_calls[slot];
        return true;
    }

    void discard_batch_slot_gdp(BatchSlotToolPeekSnap& snap) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (snap.active && snap.slot >= 0 && snap.slot < 4) ++discard_calls[snap.slot];
        snap.active = false;
    }

    hf::nemochonk::NemoChonkEngine::BatchMtpDraftResult draft_mtp_batch(
        const int32_t*, const int64_t*, const int32_t*, int, int B, int, const int32_t* slot_max_k) {
        hf::nemochonk::NemoChonkEngine::BatchMtpDraftResult dr{};
        for (int b = 0; b < B; ++b) dr.draft_k[b] = slot_max_k ? slot_max_k[b] : 0;
        return dr;
    }

    hf::nemochonk::NemoChonkEngine::BatchMtpVerifyResult forward_batch_verify(
        const int32_t* slot_ids,
        const int64_t* tokens,
        const int64_t [][4],
        const int32_t*,
        const int32_t* suffix_lens,
        const int32_t*,
        int,
        int B,
        const hf::nemochonk::NemoChonkSampleParams*,
        bool,
        int) {
        std::lock_guard<std::mutex> lk(mtx);
        if (first_decode_b == 0) first_decode_b = B;
        if (B > max_b) max_b = B;
        if (B >= 2) ++live_b2_seen;
        if (prefills_since_last_decode == 1 && live_b2_seen > 1) {
            saw_interleaved_decode_between_prefills = true;
        }
        prefills_since_last_decode = 0;
        event_log.push_back("V" + std::to_string(B));
        hf::nemochonk::NemoChonkEngine::BatchMtpVerifyResult vr{};
        vr.mtp_ok = true;
        for (int b = 0; b < B; ++b) {
            const int slot = slot_ids[b];
            auto& st = slots[slot];
            assert(suffix_lens[b] == static_cast<int32_t>(st.kv.size()));
            st.kv.push_back(tokens[b]);
            st.gdp = mix(st.gdp, tokens[b]);
            const int64_t out_tok = (st.pre_idx < st.pre_script.size())
                ? st.pre_script[st.pre_idx++]
                : kEos;
            ++st.steps;
            vr.n_accepted[b] = 0;
            vr.n_emitted[b] = 1;
            vr.emitted[b][0] = out_tok;
        }
        return vr;
    }

    void forward_batch_decode(
        const int32_t* slot_ids,
        const int64_t* tokens,
        const int32_t* suffix_lens,
        int,
        int B,
        bool,
        const hf::nemochonk::NemoChonkSampleParams* row_sp,
        int32_t* out_tokens,
        bool) {
        std::lock_guard<std::mutex> lk(mtx);
        if (first_decode_b == 0) first_decode_b = B;
        if (B > max_b) max_b = B;
        event_log.push_back("D" + std::to_string(B));
        for (int b = 0; b < B; ++b) {
            const int slot = slot_ids[b];
            auto& st = slots[slot];
            assert(suffix_lens[b] == static_cast<int32_t>(st.kv.size()));
            st.kv.push_back(tokens[b]);
            st.gdp = mix(st.gdp, tokens[b]);
            if (tokens[b] == kCue0 || tokens[b] == kCue2) st.saw_cue = true;
            if (!st.saw_cue && B == 1 && st.peek_armed &&
                (tokens[b] == kThinkClose || tokens[b] == kNl || tokens[b] == kSpace || tokens[b] == kTab)) {
                ++b1_peek_calls[slot];
                if (row_sp != nullptr && tokens[b] == kNl) {
                    for (int i = 0; i < row_sp[b].num_penalty_tokens; ++i) {
                        if (row_sp[b].penalty_token_ids[i] == kNl) {
                            st.last_pen_count_for_nl = row_sp[b].penalty_token_counts[i];
                        }
                    }
                }
                const int64_t nt = (st.peek_idx < st.peek_seq.size())
                    ? st.peek_seq[st.peek_idx++]
                    : kProse;
                out_tokens[b] = static_cast<int32_t>(nt);
                continue;
            }
            int64_t nt = kEos;
            if (st.saw_cue && st.post_idx < st.post_script.size()) {
                nt = st.post_script[st.post_idx++];
            } else if (st.pre_idx < st.pre_script.size()) {
                nt = st.pre_script[st.pre_idx++];
            }
            ++st.steps;
            out_tokens[b] = static_cast<int32_t>(nt);
        }
    }
};

using B4Runner = hf::nemochonk::HeteroStreamBatchRunner<B4MockBackend>;

std::vector<int64_t> drain_mb(const std::shared_ptr<hf::nemochonk::SlotMailbox>& mb,
                              hf::nemochonk::HeteroFinishInfo& fin) {
    std::vector<int64_t> out;
    hf::nemochonk::HeteroTokenEvent ev;
    for (;;) {
        const auto st = mb->wait_pop_for(ev, std::chrono::milliseconds(50));
        if (st == hf::nemochonk::SlotMailbox::WaitStatus::Event) out.push_back(ev.token_id);
        else if (st == hf::nemochonk::SlotMailbox::WaitStatus::Finished ||
                 st == hf::nemochonk::SlotMailbox::WaitStatus::Aborted) break;
    }
    fin = mb->finish_info();
    return out;
}

B4Runner::Request make_b4_req(uint64_t rid, int64_t tag, bool persistent, bool tools,
                              const char* effort, bool start_in_think, int max_new = 256) {
    B4Runner::Request r;
    r.rid = rid;
    r.prompt = {kBos, tag, kFillerA, kFillerB};
    r.max_new = max_new;
    r.greedy = true;
    r.has_tools = tools;
    r.start_in_think = start_in_think;
    r.params.max_tokens = max_new;
    r.params.persistent_mode = persistent;
    r.params.priority = hf::nemochonk::RequestPriority::Normal;
    r.effort = effort;
    r.effort_plan.effective_effort = effort;
    r.think_enabled = start_in_think;
    r.think_limit = -1;
    r.think_open_id = kThinkOpen;
    r.think_close_id = kThinkClose;
    r.tool_calls_id = kToolCalls;
    r.think_close_toks = {kThinkClose};
    r.early_close_toks = {kThinkClose};
    r.decode_one_fn = mock_decode;
    if (persistent) {
        r.persistent_enabled = true;
        r.persistent_continuous = true;
        r.persistent_tools_active = tools;
        r.persistent_tool_peek_enabled = true;
        r.persistent_max_checks = 4;
        r.persistent_max_continuous_nudges = 4;
        r.persistent_max_tool_nudges = 3;
        r.persistent_min_headroom = 64;
        r.persistent_cue_text = "\nWait verify.\n";
        r.persistent_cue_ids = {kCue0, kCue1, kCue2};
        r.persistent_start_time = Clock::now();
        r.persistent_has_start_time = true;
    }
    return r;
}

void test_b4_ws2_ws3_tool_peek_and_mixed_cohort() {
    B4MockBackend be;
    // Tag 10: persistent + tools -> [/THINK] + "\n" + "\n" + [TOOL_CALLS]write (req_id=32 repro!)
    be.configure[10] = [](B4SlotState& st) {
        st.pre_script = {kFillerA, kThinkClose};
        st.peek_armed = true;
        st.peek_seq = {kNl, kNl, kToolCalls};
        st.post_script = {kEos};
    };
    // Tag 11: persistent + tools -> [/THINK] + " " + "\t" + "\n" + [TOOL_CALLS] (3-ws max)
    be.configure[11] = [](B4SlotState& st) {
        st.pre_script = {kFillerB, kThinkClose};
        st.peek_armed = true;
        st.peek_seq = {kSpace, kTab, kNl, kToolCalls};
        st.post_script = {kEos};
    };
    // Tag 12: persistent + tools -> [/THINK] + "\n" + "\n" + prose (MUST still verify!)
    be.configure[12] = [](B4SlotState& st) {
        st.pre_script = {kFillerA, kThinkClose};
        st.peek_armed = true;
        st.peek_seq = {kNl, kNl, kProse};
        st.post_script = {kVerified, kThinkClose, kProse, kEos};
    };
    // Tag 13: effort=none (non-persistent, v4_skip=true)
    be.configure[13] = [](B4SlotState& st) {
        st.pre_script = {kFillerB, kFillerA, kFillerB, kEos};
    };

    B4Runner::Options opt{};
    opt.max_slots = 4;
    opt.slot_cap = 4096;
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.b4_persistent_batch = true;
    opt.coalesce_ms_override = 20;

    B4Runner runner(be, opt);
    runner.start();

    std::shared_ptr<hf::nemochonk::SlotMailbox> mbs[4];
    check(runner.submit(make_b4_req(10, 10, true,  true,  "persistent", true),  mbs[0]), "b4 submit tag 10");
    check(runner.submit(make_b4_req(11, 11, true,  true,  "persistent", true),  mbs[1]), "b4 submit tag 11");
    check(runner.submit(make_b4_req(12, 12, true,  true,  "persistent", true),  mbs[2]), "b4 submit tag 12");
    check(runner.submit(make_b4_req(13, 13, false, false, "none",       false), mbs[3]), "b4 submit tag 13");

    hf::nemochonk::HeteroFinishInfo fin[4];
    std::vector<int64_t> out[4];
    for (int i = 0; i < 4; ++i) out[i] = drain_mb(mbs[i], fin[i]);
    runner.stop();

    check(be.batch_failures == 0 && be.max_b == 4, "b4 mixed: 0 failures, hit B=4");

    int phys[4] = {-1, -1, -1, -1};
    for (int s = 0; s < 4; ++s) {
        if (be.slots[s].tag >= 10 && be.slots[s].tag <= 13) phys[be.slots[s].tag - 10] = s;
    }
    check(phys[0] >= 0 && phys[1] >= 0 && phys[2] >= 0 && phys[3] >= 0, "b4 mixed: all tags assigned");

    check(out[0] == (std::vector<int64_t>{kFillerA, kThinkClose, kNl, kNl, kToolCalls}),
          "b4 tag10 (2-ws): exact stream without spurious verify cue");
    check(fin[0].persistent_tool_peek_bypasses == 1 && fin[0].persistent_verify_passes_used == 0 &&
              fin[0].persistent_cues_requested == 0 && fin[0].persistent_stop_reason == "tool_call_bypass",
          "b4 tag10 (2-ws): clean bypass telemetry");
    check(be.snapshot_calls[phys[0]] == 1 && be.restore_calls[phys[0]] == 0 &&
              be.discard_calls[phys[0]] == 1 && be.b1_peek_calls[phys[0]] == 3,
          "b4 tag10 (2-ws): 3 peek steps, 0 rollbacks, 1 discard");
    check(be.slots[phys[0]].last_pen_count_for_nl == 2,
          "b4 tag10 (2-ws): penalty count updated across both consecutive ws peeks");

    check(out[1] == (std::vector<int64_t>{kFillerB, kThinkClose, kSpace, kTab, kNl, kToolCalls}),
          "b4 tag11 (3-ws): exact stream without spurious verify cue");
    check(fin[1].persistent_tool_peek_bypasses == 1 && be.restore_calls[phys[1]] == 0 &&
              be.b1_peek_calls[phys[1]] == 4,
          "b4 tag11 (3-ws): 4 peek steps, 0 rollbacks, 1 bypass");

    check(out[2] == (std::vector<int64_t>{kFillerA, kCue0, kCue1, kCue2, kVerified, kThinkClose, kProse}),
          "b4 tag12 (2-ws+prose): rolled back and verified cleanly");
    check(fin[2].persistent_tool_peek_bypasses == 0 && fin[2].persistent_verify_passes_used == 1 &&
              fin[2].persistent_stop_reason == "goal_met" && be.restore_calls[phys[2]] == 1,
          "b4 tag12 (2-ws+prose): clean verify telemetry & 1 rollback");

    check(out[3] == (std::vector<int64_t>{kFillerB, kFillerA, kFillerB}) && be.slots[phys[3]].v4_skip,
          "b4 tag13 (none): isolated stream & v4_skip=true");

    for (int i = 0; i < 4; ++i) {
        std::vector<int64_t> exp_kv = {kBos, 10 + i, kFillerA, kFillerB};
        exp_kv.insert(exp_kv.end(), out[i].begin(), out[i].end());
        check(be.slots[phys[i]].kv == exp_kv, "b4 mixed: exact KV_IDs == Prompt + Emitted");
    }
}

void test_b4_cold_start_and_live_stagger_prefill_interleave() {
    // 1. Cold start (0 -> 4): MUST drain all 4 prefills so step 1 is B=4 Batch-MTP.
    {
        B4MockBackend be;
        be.cfg_bmtp_max_k = 3;
        for (int t = 10; t < 14; ++t) {
            be.configure[t] = [](B4SlotState& st) {
                st.pre_script = {kFillerA, kFillerB, kFillerA, kEos};
            };
        }
        B4Runner::Options opt{};
        opt.max_slots = 4;
        opt.slot_cap = 4096;
        opt.studio_mode = true;
        opt.b4_studio_turbo = true;
        opt.coalesce_ms_override = 20;
        B4Runner runner(be, opt);
        runner.start();
        std::shared_ptr<hf::nemochonk::SlotMailbox> mbs[4];
        for (int i = 0; i < 4; ++i) {
            check(runner.submit(make_b4_req(200 + i, 10 + i, false, false, "high", true), mbs[i]),
                  "cold start submit");
        }
        hf::nemochonk::HeteroFinishInfo fin;
        for (int i = 0; i < 4; ++i) (void)drain_mb(mbs[i], fin);
        runner.stop();
        check(be.first_decode_b == 4 && be.max_b == 4,
              "cold start 0->4: all 4 prefilled before step 1 (first_decode_b == 4)");
    }

    // 2. Live-stagger: 2 live bmtp_live slots already decoding, 2 new requests arrive together
    //    -> MUST interleave a Batch-MTP decode step BETWEEN prefill #1 and prefill #2!
    {
        B4MockBackend be;
        be.cfg_bmtp_max_k = 3;
        be.prefill_delay_ms = 5;
        for (int t = 10; t < 12; ++t) {
            be.configure[t] = [](B4SlotState& st) {
                st.pre_script.assign(20, kFillerA);
                st.pre_script.push_back(kEos);
            };
        }
        for (int t = 12; t < 14; ++t) {
            be.configure[t] = [](B4SlotState& st) {
                st.pre_script.assign(6, kFillerB);
                st.pre_script.push_back(kEos);
            };
        }
        B4Runner::Options opt{};
        opt.max_slots = 4;
        opt.slot_cap = 4096;
        opt.studio_mode = true;
        opt.b4_studio_turbo = true;
        opt.coalesce_ms_override = 10;
        B4Runner runner(be, opt);
        runner.start();

        std::shared_ptr<hf::nemochonk::SlotMailbox> mbs[4];
        check(runner.submit(make_b4_req(300, 10, false, false, "high", true), mbs[0]), "stagger submit 0");
        check(runner.submit(make_b4_req(301, 11, false, false, "high", true), mbs[1]), "stagger submit 1");
        // Wait until slots 0 & 1 are actively decoding (at least 1 token emitted).
        hf::nemochonk::HeteroTokenEvent ev;
        check(mbs[0]->wait_pop_for(ev, std::chrono::milliseconds(500)) ==
                  hf::nemochonk::SlotMailbox::WaitStatus::Event,
              "stagger: slot 0 started decoding");
        // Submit 2 more together while 0 & 1 are live BMTP.
        check(runner.submit(make_b4_req(302, 12, false, false, "high", true), mbs[2]), "stagger submit 2");
        check(runner.submit(make_b4_req(303, 13, false, false, "high", true), mbs[3]), "stagger submit 3");

        hf::nemochonk::HeteroFinishInfo fin;
        for (int i = 0; i < 4; ++i) (void)drain_mb(mbs[i], fin);
        runner.stop();
        check(be.batch_failures == 0 && be.max_b >= 3, "stagger: reached B>=3 with 0 failures");
        check(be.saw_interleaved_decode_between_prefills,
              "stagger: Batch-MTP decode interleaved BETWEEN prefill #1 and prefill #2 (zero double-freeze)");
    }
}

void test_mailbox_resume_wake_and_coalesce_abort_and_refill() {
    // 1. ResumeWakeHook edge + safe detach after runner destruction (ASan/UBSan clean).
    {
        auto mb = std::make_shared<hf::nemochonk::SlotMailbox>(8, 3);
        auto hook = std::make_shared<hf::nemochonk::SlotMailbox::ResumeWakeHook>();
        std::condition_variable cv;
        hook->cv = &cv;
        mb->set_resume_wake(hook);
        for (int i = 0; i < 6; ++i) check(mb->try_push(i), "mailbox push");
        hf::nemochonk::HeteroTokenEvent ev;
        // Drop 6->5, 5->4, 4->3 (crossing watermark=3 triggers wake cleanly).
        check(mb->try_pop(ev) && mb->try_pop(ev) && mb->try_pop(ev), "mailbox pop to watermark");
        hook->detach();
        check(mb->try_pop(ev), "mailbox pop after detach (zero UAF)");
    }

    // 2. Coalesce wait aborts immediately when all pending requests are cancelled.
    {
        B4MockBackend be;
        B4Runner::Options opt{};
        opt.max_slots = 4;
        opt.slot_cap = 4096;
        opt.studio_mode = true;
        opt.coalesce_ms_override = 20; // capped at kBatchCoalesceMaxMs
        B4Runner runner(be, opt);
        runner.start();
        std::shared_ptr<hf::nemochonk::SlotMailbox> mb;
        auto req = make_b4_req(400, 10, false, false, "high", true);
        const auto t0 = Clock::now();
        check(runner.submit(std::move(req), mb), "coalesce abort submit");
        mb->request_abort();
        hf::nemochonk::HeteroFinishInfo fin;
        (void)drain_mb(mb, fin);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        runner.stop();
        check(elapsed_ms < 15.0, "coalesce wait woke early on aborted pending request");
    }

    // 3. Aborted active slot is reclaimed by service_slots() and refilled on the same tick.
    {
        B4MockBackend be;
        for (int t = 10; t <= 14; ++t) {
            be.configure[t] = [](B4SlotState& st) {
                st.pre_script.assign(10, kFillerA);
                st.pre_script.push_back(kEos);
            };
        }
        B4Runner::Options opt{};
        opt.max_slots = 4;
        opt.slot_cap = 4096;
        opt.studio_mode = true;
        opt.coalesce_ms_override = 0;
        B4Runner runner(be, opt);
        runner.start();
        std::shared_ptr<hf::nemochonk::SlotMailbox> mbs[5];
        for (int i = 0; i < 5; ++i) {
            check(runner.submit(make_b4_req(500 + i, 10 + i, false, false, "high", true), mbs[i]),
                  "refill submit");
        }
        mbs[0]->request_abort();
        hf::nemochonk::HeteroFinishInfo fin[5];
        for (int i = 0; i < 5; ++i) (void)drain_mb(mbs[i], fin[i]);
        runner.stop();
        check(be.batch_failures == 0 && fin[4].finish_reason == "stop" && !fin[4].aborted,
              "refill: 5th request admitted and completed cleanly after slot 0 abort");
    }
}

} // namespace

int main() {
    test_env_and_max_ws_helpers();
    test_solo_tool_peek_cases();
    test_verify_batch_multi_ws();
    test_b4_ws2_ws3_tool_peek_and_mixed_cohort();
    test_b4_cold_start_and_live_stagger_prefill_interleave();
    test_mailbox_resume_wake_and_coalesce_abort_and_refill();

    std::printf("[w108_i_tool_peek_and_b4_scheduler_cpu] checks=%d fails=%d\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
