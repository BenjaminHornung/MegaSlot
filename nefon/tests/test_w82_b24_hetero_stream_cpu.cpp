// Wave-82 Track B2: CPU-only ASan/UBSan/LSan test for continuous heterogeneous
// streaming batching of Studio agents (0% GPU, no model weights).
//
// Gates proven:
//   1. 4 concurrent streaming Studio agents (mixed prompts/lengths, tools,
//      nowait_bias=1.0, think_budget forced close, entropy_think_exit, mixed
//      RequestEffortPlan tiers, staggered arrival & staggered EOS/cancel) ALL
//      stream bit-exact SSE output with 0 cross-slot token leakage and exact
//      KV == Prompt + Emitted parity.
//   2. Solo-only requests (OpticPak Vision, Persistent, Grammar, Forced tool)
//      reject cleanly with exact reasons and interleave solo without crashing
//      or disabling subsequent batches.
//   3. Zero 20 ms wait -> exception -> B=1 fallback & zero permanent disable:
//      engine_batch_route_reject_reason precheck + BatchCircuitBreaker cooldown
//      and auto-recovery + live runner transient error recovery.
//   4. Real batch telemetry (batch_mode, batch_size_avg, batch_agg_tok_s,
//      non_batch_reason, coalesce_wait_ms), settings_registry.hpp registration,
//      X-MegaSlot-Session fairness, priority preemption, mailbox backpressure,
//      and consumer-initiated think_loop_force_close.

#include "nemochonk_http_server.hpp"
#include "settings_registry.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        std::fflush(stdout);
        ++g_fails;
    }
}

constexpr int32_t kTokEos = 2;
constexpr int32_t kTokThinkOpen = 34;
constexpr int32_t kTokThinkClose = 35;
constexpr int32_t kTokWait = 50; // Hesitation token penalized by nowait_bias
constexpr int32_t kTokToolCalls = 60;
constexpr int32_t kTokVocab = 512;

// Minimal mock engine capability structs for engine_batch_route_reject_reason tests.
struct MockUninitEngine {
    bool is_initialized() const { return false; }
    int max_batch_slots() const { return 4; }
};
struct MockB1Engine {
    bool is_initialized() const { return true; }
    int max_batch_slots() const { return 1; }
};
struct MockPageable8mBrokenEngine {
    bool is_initialized() const { return true; }
    int max_batch_slots() const { return 4; }
    bool batch_slab_mode() const { return false; }
    bool longctx_pageable_8m_active() const { return true; }
};
struct MockPageable8mW49aB1ReadyEngine {
    bool is_initialized() const { return true; }
    int max_batch_slots() const { return 4; }
    bool batch_slab_mode() const { return false; }
    bool longctx_pageable_8m_active() const { return true; }
    bool non_slab_batch_ready() const { return true; }
};
struct MockSlabEngineNoCap {
    bool is_initialized() const { return true; }
    int max_batch_slots() const { return 4; }
    bool batch_slab_mode() const { return true; }
    int slot_slab_cap() const { return 0; }
};
struct MockSlabEngineReady {
    bool is_initialized() const { return true; }
    int max_batch_slots() const { return 4; }
    bool batch_slab_mode() const { return true; }
    int slot_slab_cap() const { return 4096; }
};

// Mock engine backend matching HeteroStreamBatchRunner<Backend> concept.
struct MockHeteroBackend {
    struct SlotMem {
        int tag = -1; // encoded in prompt[0]
        std::vector<int64_t> kv_ids;
        int decode_steps = 0;
        uint8_t phase = 0;
        int eos_after_steps = -1;
        bool emit_wait_if_unbiased = false;
        bool emit_think_body = false;
        bool high_conf_think = false;
        bool emit_tool_call = false;
        std::vector<int64_t> emitted_by_engine;
    };

    hf::nemochonk::PriorityTurnGate turn_gate;
    hf::nemochonk::BatchCircuitBreaker circuit_breaker{3, 5000, 60000};
    hf::nemochonk::BatchTelemetryCounters telemetry;

    mutable std::mutex state_mtx;
    std::array<SlotMem, 8> slots{};
    std::vector<std::vector<float>> logits_rows;
    int max_batch_seen = 0;
    std::vector<int> batch_sizes_log;
    std::atomic<bool> inject_decode_error_once{false};
    std::atomic<bool> inject_reset_error_once{false};
    std::atomic<int> nowait_bias_hits_in_think{0};
    std::atomic<int> nowait_bias_hits_outside_think{0};
    std::atomic<int> solo_runs{0};
    std::atomic<int> reset_calls{0};
    std::atomic<int> step_delay_us{200};
    std::unordered_map<int, std::vector<int64_t>> final_kv_by_tag;

    int max_slots = 4;
    int max_ctx = 4096;

    void on_worker_thread_init() noexcept {}
    int max_batch_slots() const noexcept { return max_slots; }
    int slot_cap() const noexcept { return max_ctx; }
    int vocab_size() const noexcept { return kTokVocab; }
    bool has_any_runtime_lora() const noexcept { return false; }
    std::string bound_stack;
    bool matches_lora_stack(std::string_view expected) const { return expected == bound_stack; }
    void set_lora_expect_think(bool) noexcept {}
    bool is_stop_token(int64_t tok) const noexcept { return tok == kTokEos; }

    static int64_t make_tag_tok(int tag, int step) noexcept {
        // Guaranteed in [100, 499], disjoint per tag (1..8) and distinct from special tokens.
        return 100 + (tag * 40) + (step % 35);
    }

    static bool bias_penalizes(const hf::nemochonk::NemoChonkSampleParams& sp, int32_t tok) noexcept {
        for (int i = 0; i < sp.num_logit_bias; ++i) {
            if (sp.logit_bias_ids[i] == tok && sp.logit_bias_vals[i] < -0.5f) return true;
        }
        return false;
    }

    void prefill_into_slot(int slot, const int64_t* tokens, int count) {
        std::lock_guard<std::mutex> lk(state_mtx);
        SlotMem& sm = slots[static_cast<size_t>(slot)];
        sm = SlotMem{};
        sm.kv_ids.assign(tokens, tokens + count);
        sm.tag = (count > 0) ? static_cast<int>(tokens[0]) : 0;
        // Tag conventions encoded in prompt[1] bitmask:
        // bit 0: emit hesitation token kTokWait when unbiased
        // bit 1: high-confidence logits (for entropy_think_exit)
        // bit 2: emit tool call token at step 2
        // prompt[2] (if >= 0): EOS after N decode steps
        const int flags = (count > 1) ? static_cast<int>(tokens[1]) : 0;
        sm.emit_wait_if_unbiased = (flags & 1) != 0;
        sm.high_conf_think = (flags & 2) != 0;
        sm.emit_tool_call = (flags & 4) != 0;
        sm.emit_think_body = (flags & 8) != 0;
        sm.eos_after_steps = (count > 2 && tokens[2] > 0) ? static_cast<int>(tokens[2]) : -1;
    }

    void set_batch_slot_phase(int slot, uint8_t phase) noexcept {
        std::lock_guard<std::mutex> lk(state_mtx);
        slots[static_cast<size_t>(slot)].phase = phase;
    }

    void forward_batch_decode(
        const int32_t* slot_ids,
        const int64_t* tokens,
        const int32_t* /*suffix_lens*/,
        int /*shared_prefix_len*/,
        int B,
        bool /*all_greedy*/,
        const hf::nemochonk::NemoChonkSampleParams* row_sp,
        int32_t* out_tokens,
        bool return_logits)
    {
        if (inject_decode_error_once.exchange(false)) {
            throw std::runtime_error("mock transient forward_batch_decode failure");
        }
        const int delay = step_delay_us.load(std::memory_order_relaxed);
        if (delay > 0) std::this_thread::sleep_for(std::chrono::microseconds(delay));

        std::lock_guard<std::mutex> lk(state_mtx);
        if (B > max_batch_seen) max_batch_seen = B;
        batch_sizes_log.push_back(B);
        if (return_logits) {
            logits_rows.assign(static_cast<size_t>(B), std::vector<float>(kTokVocab, 0.0f));
        } else {
            logits_rows.clear();
        }

        for (int b = 0; b < B; ++b) {
            const int slot = slot_ids[b];
            SlotMem& sm = slots[static_cast<size_t>(slot)];
            sm.kv_ids.push_back(tokens[b]);
            const int step = sm.decode_steps++;
            final_kv_by_tag[sm.tag] = sm.kv_ids;

            const bool wait_penalized = bias_penalizes(row_sp[b], kTokWait);
            if (wait_penalized) {
                if (sm.phase == 1u) nowait_bias_hits_in_think.fetch_add(1);
                else nowait_bias_hits_outside_think.fetch_add(1);
            }

            if (sm.eos_after_steps > 0 && step >= sm.eos_after_steps) {
                out_tokens[b] = kTokEos;
                continue;
            }

            int32_t tok = static_cast<int32_t>(make_tag_tok(sm.tag, step));
            if (sm.emit_wait_if_unbiased) {
                if (!wait_penalized && step == 0) {
                    tok = kTokWait;
                } else if (step == 2 && sm.phase == 1u) {
                    // Transition naturally out of [THINK] to test nowait no-op outside [THINK].
                    tok = kTokThinkClose;
                    sm.phase = 2u;
                }
            } else if (sm.emit_tool_call && step == 2) {
                tok = kTokToolCalls;
            }

            if (return_logits) {
                auto& row = logits_rows[static_cast<size_t>(b)];
                if (sm.high_conf_think && sm.phase == 1u) {
                    row[static_cast<size_t>(tok)] = 20.0f; // top1_prob ~ 1.0 => uncertainty ~ 0.0
                } else {
                    row[static_cast<size_t>(tok)] = 1.0f;
                    row[static_cast<size_t>((tok + 1) % kTokVocab)] = 0.9f;
                }
            }
            out_tokens[b] = tok;
            sm.emitted_by_engine.push_back(tok);
        }
    }

    const float* host_verify_logits_row(int batch_idx) const noexcept {
        if (batch_idx < 0 || static_cast<size_t>(batch_idx) >= logits_rows.size()) return nullptr;
        return logits_rows[static_cast<size_t>(batch_idx)].data();
    }

    void reset_sequence() {
        reset_calls.fetch_add(1);
        if (inject_reset_error_once.exchange(false)) {
            throw std::runtime_error("mock transient reset_sequence failure");
        }
    }

    void clear_session_on_error() noexcept {}

    hf::nemochonk::PriorityTurnGate::Lease acquire_lease(
        hf::nemochonk::RequestPriority prio,
        const std::function<bool()>& stop_pred,
        std::atomic<bool>* bg_preempted)
    {
        return turn_gate.acquire(prio, stop_pred, 10, false, bg_preempted);
    }

    void invalidate_live_exact() noexcept {}
    void record_batch_success() noexcept { circuit_breaker.record_success(); }
    void record_batch_failure() noexcept {
        (void)circuit_breaker.record_failure(1000);
        telemetry.record_fallback();
    }
    void record_batch_step(int B, double step_us) noexcept { telemetry.record_batch_step(B, step_us); }
    void record_preemption() noexcept { telemetry.record_preemption(); }
    void set_active_slots(int n) noexcept { telemetry.set_active_slots(n); }
    void set_last_batch_mode(bool is_hetero, int peak_b) noexcept {
        telemetry.set_last_batch_mode(is_hetero, peak_b);
    }

    void run_solo_turn(int tag, hf::nemochonk::RequestPriority prio = hf::nemochonk::RequestPriority::Normal) {
        std::atomic<bool> bg_preempted{false};
        auto lease = turn_gate.acquire(prio, nullptr, 10, false, &bg_preempted);
        check(static_cast<bool>(lease), "solo request acquired turn gate cleanly");
        solo_runs.fetch_add(1);
        (void)tag;
    }
};

using MockRunner = hf::nemochonk::HeteroStreamBatchRunner<MockHeteroBackend>;

struct StreamResult {
    std::vector<int64_t> tokens;
    std::vector<std::string> sse_frames;
    hf::nemochonk::HeteroFinishInfo fin;
};

StreamResult consume_sse(const std::shared_ptr<hf::nemochonk::SlotMailbox>& mb,
                         int cancel_after = -1,
                         int force_close_after = -1,
                         int slow_ms_per_tok = 0)
{
    StreamResult out;
    hf::nemochonk::HeteroTokenEvent ev;
    for (;;) {
        auto st = mb->wait_pop_for(ev, std::chrono::milliseconds(10));
        if (st == hf::nemochonk::SlotMailbox::WaitStatus::Timeout) continue;
        if (st == hf::nemochonk::SlotMailbox::WaitStatus::Aborted) break;
        if (st == hf::nemochonk::SlotMailbox::WaitStatus::Finished) break;
        out.tokens.push_back(ev.token_id);
        std::ostringstream oss;
        oss << "data: {\"tok\":" << ev.token_id << "}\n\n";
        out.sse_frames.push_back(oss.str());
        if (slow_ms_per_tok > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(slow_ms_per_tok));
        }
        if (force_close_after > 0 && static_cast<int>(out.tokens.size()) == force_close_after) {
            mb->request_force_close_think();
        }
        if (cancel_after > 0 && static_cast<int>(out.tokens.size()) >= cancel_after) {
            mb->request_abort();
            break;
        }
    }
    for (int i = 0; i < 100 && !mb->finished(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    out.fin = mb->finish_info();
    std::ostringstream done;
    done << "data: {\"done\":true,\"batch_mode\":\"" << out.fin.batch_mode
         << "\",\"finish_reason\":\"" << out.fin.finish_reason << "\"}\n\n";
    out.sse_frames.push_back(done.str());
    return out;
}

MockRunner::Request make_req(uint64_t rid,
                             int tag,
                             int prompt_len,
                             int max_new,
                             int flags,
                             int eos_after,
                             hf::nemochonk::RequestPriority prio = hf::nemochonk::RequestPriority::Normal,
                             const std::string& effort = "high",
                             const std::string& session_key = {})
{
    MockRunner::Request r;
    r.rid = rid;
    r.prompt.resize(static_cast<size_t>(std::max(4, prompt_len)), 7);
    r.prompt[0] = tag;
    r.prompt[1] = flags;
    r.prompt[2] = eos_after;
    r.max_new = max_new;
    r.params.max_tokens = max_new;
    r.params.priority = prio;
    r.params.reasoning_effort = effort;
    r.effort_plan = hf::nemochonk::resolve_request_effort_plan(effort, effort);
    r.start_in_think = r.effort_plan.start_in_think;
    r.think_enabled = r.effort_plan.start_in_think;
    r.think_open_id = kTokThinkOpen;
    r.think_close_id = kTokThinkClose;
    r.tool_calls_id = kTokToolCalls;
    r.think_close_toks = {kTokThinkClose};
    r.early_close_toks = {kTokThinkClose};
    r.session_key = session_key;
    r.greedy = true;
    return r;
}

bool tok_belongs_to_tag_or_ctrl(int64_t tok, int tag) noexcept {
    if (tok == kTokWait || tok == kTokThinkOpen || tok == kTokThinkClose || tok == kTokToolCalls) {
        return true;
    }
    const int base = 100 + tag * 40;
    return tok >= base && tok < base + 35;
}

void test_env_registry_and_exclusions() {
    namespace hs = hf::settings;
    using hf::nemochonk::NemoChonkGenParams;
    using hf::nemochonk::batch_coalesce_reject_reason;
    using hf::nemochonk::hetero_studio_reject_reason;
    using hf::nemochonk::parse_hetero_studio_batch_env;
    using hf::nemochonk::format_batch_mode;

    // 1. Settings registry entry exists, default "0", validates cleanly.
    int found = 0;
    bool def_zero = false;
    for (const auto& sp : hs::registry()) {
        if (std::string(sp.name) == "NEFON_HETERO_STUDIO_BATCH") {
            ++found;
            def_zero = (std::string(sp.default_value) == "0");
        }
    }
    check(found == 1, "NEFON_HETERO_STUDIO_BATCH registered exactly once in settings_registry.hpp");
    check(def_zero, "NEFON_HETERO_STUDIO_BATCH defaults to \"0\"");

    // 2. Env parser.
    hf::env::unset("NEFON_HETERO_STUDIO_BATCH");
    check(!parse_hetero_studio_batch_env(), "NEFON_HETERO_STUDIO_BATCH unset => false");
    check(parse_hetero_studio_batch_env("1"), "parses 1");
    check(parse_hetero_studio_batch_env("true"), "parses true");
    check(parse_hetero_studio_batch_env("ON"), "parses ON");
    check(parse_hetero_studio_batch_env("yes"), "parses yes");
    check(!parse_hetero_studio_batch_env("0"), "rejects 0");
    check(!parse_hetero_studio_batch_env("off"), "rejects off");
    check(!parse_hetero_studio_batch_env(""), "rejects empty");

    // 3. format_batch_mode.
    check(std::string(format_batch_mode(true, 1)) == "solo", "B=1 => solo");
    check(std::string(format_batch_mode(true, 2)) == "hetero_b2", "B=2 hetero => hetero_b2");
    check(std::string(format_batch_mode(true, 3)) == "hetero_b4", "B=3 hetero => hetero_b4");
    check(std::string(format_batch_mode(true, 4)) == "hetero_b4", "B=4 hetero => hetero_b4");
    check(std::string(format_batch_mode(false, 2)) == "cohort_b2", "B=2 cohort => cohort_b2");

    // 4. Legacy W81 rejections preserved when hetero_studio_mode=false.
    NemoChonkGenParams p;
    p.max_tokens = 128;
    p.nowait_bias = 1.0f;
    p.think_budget = 64;
    p.entropy_think_exit = 0.05f;
    check(std::string(batch_coalesce_reject_reason(p, 32, true, false, true, true, false, false, false)) == "stream",
          "legacy mode still rejects stream");
    check(std::string(batch_coalesce_reject_reason(p, 32, true, false, false, false, false, false, false)) == "tools",
          "legacy mode still rejects tools");
    check(std::string(batch_coalesce_reject_reason(p, 32, false, false, false, false, false, false, false)) == "think_exit_or_nowait",
          "legacy mode still rejects nowait_bias / think_exit");

    // 5. Studio mode lifts artificial exclusions.
    check(std::string(batch_coalesce_reject_reason(p, 32, true, false, true, true, false, false, true)).empty(),
          "studio mode ALLOWS stream + tools + nowait_bias=1.0 + think_budget + think_early_exit");

    // 6. Genuinely solo-only ops stay solo with crisp reasons.
    NemoChonkGenParams pm = p; pm.has_media = true;
    check(std::string(hetero_studio_reject_reason(pm, 32, false, false, false, false)) == "media", "media stays solo");
    NemoChonkGenParams pp = p; pp.persistent_mode = true;
    check(std::string(hetero_studio_reject_reason(pp, 32, false, false, false, false)) == "persistent", "persistent stays solo");
    NemoChonkGenParams pg = p; pg.response_format.kind = hf::ResponseFormatSpec::Kind::JsonObject;
    check(std::string(hetero_studio_reject_reason(pg, 32, false, false, false, false)) == "grammar", "grammar stays solo");
    check(std::string(hetero_studio_reject_reason(p, 32, true, false, false, false)) == "forced_tool", "forced_tool stays solo");
    check(std::string(hetero_studio_reject_reason(p, 32, false, true, false, false)) == "runtime_lora", "runtime_lora stays solo");
    check(std::string(hetero_studio_reject_reason(p, 32, false, false, true, false)) == "decensor", "decensor stays solo");
    check(std::string(hetero_studio_reject_reason(p, 32, false, false, false, true)) == "clm_residual", "clm_residual stays solo");
    check(std::string(hetero_studio_reject_reason(p, 1, false, false, false, false)) == "prompt_too_short", "prompt<2 stays solo");
}

void test_route_precheck_and_circuit_breaker() {
    using hf::nemochonk::engine_batch_route_reject_reason;
    using hf::nemochonk::BatchCircuitBreaker;

    MockUninitEngine u;
    MockB1Engine b1;
    MockPageable8mBrokenEngine p8m;
    MockPageable8mW49aB1ReadyEngine w49a;
    MockSlabEngineNoCap slab0;
    MockSlabEngineReady slab_ok;

    check(std::string(engine_batch_route_reject_reason(u)) == "engine_uninitialized", "uninit rejected immediately");
    check(std::string(engine_batch_route_reject_reason(b1)) == "batch_disabled_or_b1", "B=1 rejected immediately");
    check(std::string(engine_batch_route_reject_reason(p8m)) == "pageable_8m_no_nonslab_batch",
          "8M pageable without non_slab_batch_ready rejected with 0 ms wait");
    check(std::string(engine_batch_route_reject_reason(w49a)).empty(),
          "Track B1 W49A non_slab_batch_ready unlocks non-slab 8M batching");
    check(std::string(engine_batch_route_reject_reason(slab0)) == "no_slot_capacity",
          "slab engine with cap=0 rejected immediately");
    check(std::string(engine_batch_route_reject_reason(slab_ok)).empty(),
          "slab engine with cap>=2 accepted");

    // Circuit breaker: bounded exponential cooldown, NEVER permanent disable.
    BatchCircuitBreaker cb(3, 5000, 20000);
    check(cb.allow(0), "CB starts closed");
    check(!cb.record_failure(100), "fail 1 keeps closed");
    check(!cb.record_failure(200), "fail 2 keeps closed");
    check(cb.record_failure(300), "fail 3 opens temporary 5s cooldown");
    check(!cb.allow(5299), "CB blocks during cooldown");
    check(cb.cooldown_active(5299), "cooldown_active true");
    check(cb.allow(5300), "CB half-open probe allowed right at cooldown expiry");
    check(cb.record_failure(5300), "fail 4 doubles cooldown to 10s");
    check(!cb.allow(15299) && cb.allow(15300), "10s exponential backoff exact");
    check(cb.record_failure(15300), "fail 5 caps cooldown at 20s");
    check(!cb.allow(35299) && cb.allow(35300), "cooldown capped at max_cooldown_ms");
    cb.record_success();
    check(cb.allow(35300) && cb.fail_streak() == 0 && cb.recoveries() == 1,
          "CB auto-recovers completely on success (never permanently disabled)");
}

void test_four_concurrent_streaming_agents_staggered() {
    MockHeteroBackend backend;
    backend.step_delay_us.store(800);
    MockRunner::Options opt;
    opt.max_slots = 4;
    opt.slot_cap = 4096;
    opt.studio_mode = true;
    opt.coalesce_ms_override = 10;
    MockRunner runner(backend, opt);
    runner.start();

    std::atomic<size_t> in_flight{1};
    check(runner.can_bypass_for_solo(in_flight), "idle runner permits immediate solo");
    std::shared_ptr<hf::nemochonk::SlotMailbox> pending;
    {
        auto lease = backend.turn_gate.acquire(hf::nemochonk::RequestPriority::Normal, nullptr, 10);
        auto base = make_req(100, 1, 8, 4, 0, 4);
        check(runner.submit(std::move(base), pending), "enqueue base behind solo lease");
        check(!runner.can_bypass_for_solo(in_flight), "pending mailbox prevents bypass before admission");
        backend.bound_stack = "slot2#p=0";
    }
    const auto stale = consume_sse(pending);
    check(stale.tokens.empty() && stale.fin.retry_solo, "changed cartridge retries before output");
    {
        auto lease = backend.turn_gate.acquire(hf::nemochonk::RequestPriority::Normal, nullptr, 10);
        backend.bound_stack.clear();
        check(runner.can_bypass_for_solo(in_flight), "unadmitted mailbox released");
    }

    // Agent 1 (tag=1): high effort, nowait_bias=1.0, hesitation suppressed ONLY inside [THINK]!
    // Agent 2 (tag=2): tools=true, effort=none, short prompt, staggered EOS after 6 tokens.
    // Agent 3 (tag=3): low effort, think_budget cap = 3 tokens -> forced [/THINK] mid-batch!
    // Agent 4 (tag=4): max effort, entropy_think_exit=0.05 (min=2, steps=2) -> early exit!
    auto r1 = make_req(101, 1, 16, 18, /*flags=*/1, /*eos=*/18, hf::nemochonk::RequestPriority::Normal, "high", "sess-a");
    r1.nowait_bias = 1.0f;
    r1.hesitation_ids = {kTokWait};

    auto r2 = make_req(102, 2, 8, 20, /*flags=*/4, /*eos=*/6, hf::nemochonk::RequestPriority::Normal, "none", "sess-b");
    r2.has_tools = true;

    auto r3 = make_req(103, 3, 24, 16, /*flags=*/0, /*eos=*/16, hf::nemochonk::RequestPriority::Normal, "low", "sess-c");
    r3.think_enabled = true;
    r3.start_in_think = true;
    r3.think_limit = 3;

    auto r4 = make_req(104, 4, 32, 16, /*flags=*/2, /*eos=*/16, hf::nemochonk::RequestPriority::Normal, "max", "sess-d");
    r4.entropy_think_exit = 0.05f;
    r4.think_exit_min_tokens = 2;
    r4.think_exit_steps = 2;

    std::shared_ptr<hf::nemochonk::SlotMailbox> mb1, mb2, mb3, mb4;
    check(runner.submit(std::move(r1), mb1), "submit agent 1");
    check(runner.submit(std::move(r2), mb2), "submit agent 2");

    // Staggered arrival: launch consumers for 1 & 2, let them enter decode, then submit 3 & 4!
    StreamResult sr1, sr2, sr3, sr4;
    std::thread t1([&]() { sr1 = consume_sse(mb1); });
    std::thread t2([&]() { sr2 = consume_sse(mb2); });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    check(runner.submit(std::move(r3), mb3), "staggered submit agent 3");
    check(runner.submit(std::move(r4), mb4), "staggered submit agent 4");
    std::thread t3([&]() { sr3 = consume_sse(mb3); });
    std::thread t4([&]() { sr4 = consume_sse(mb4); });

    t1.join(); t2.join(); t3.join(); t4.join();

    // Verify 0 cross-slot token leakage across all 4 agents!
    auto check_no_leak = [&](const StreamResult& sr, int tag, const char* name) {
        check(!sr.tokens.empty(), name);
        for (int64_t tok : sr.tokens) {
            if (!tok_belongs_to_tag_or_ctrl(tok, tag)) {
                std::printf("FAIL: token leakage %lld in agent tag=%d (%s)\n",
                            static_cast<long long>(tok), tag, name);
                ++g_fails;
                return;
            }
        }
        check(sr.sse_frames.size() == sr.tokens.size() + 1, "SSE frame count == tokens + final done frame");
    };
    check_no_leak(sr1, 1, "agent 1 emitted tokens with 0 leakage");
    check_no_leak(sr2, 2, "agent 2 emitted tokens with 0 leakage");
    check_no_leak(sr3, 3, "agent 3 emitted tokens with 0 leakage");
    check_no_leak(sr4, 4, "agent 4 emitted tokens with 0 leakage");

    // Agent 1: nowait_bias=1.0 suppressed kTokWait inside [THINK], and was NOT applied outside [THINK]!
    const bool r1_has_wait = std::find(sr1.tokens.begin(), sr1.tokens.end(), kTokWait) != sr1.tokens.end();
    const bool r1_closed = std::find(sr1.tokens.begin(), sr1.tokens.end(), kTokThinkClose) != sr1.tokens.end();
    check(!r1_has_wait && r1_closed, "agent 1 nowait_bias=1.0 suppressed hesitation token inside [THINK]");
    check(backend.nowait_bias_hits_in_think.load() > 0, "nowait_bias applied inside [THINK]");
    check(backend.nowait_bias_hits_outside_think.load() == 0, "nowait_bias is a no-op outside [THINK]");

    // Agent 2: tools enabled + staggered early EOS.
    const bool r2_has_tool = std::find(sr2.tokens.begin(), sr2.tokens.end(), kTokToolCalls) != sr2.tokens.end();
    check(r2_has_tool, "agent 2 streamed tool call token cleanly");
    check(sr2.fin.finish_reason == "stop" && sr2.tokens.size() == 6, "agent 2 hit early EOS at 6 tokens");

    // Agent 3: think_budget=3 forced [/THINK] mid-batch AND preserved KV == Prompt + Emitted!
    const bool r3_closed = std::find(sr3.tokens.begin(), sr3.tokens.end(), kTokThinkClose) != sr3.tokens.end();
    check(r3_closed && sr3.fin.think_forced, "agent 3 think_budget=3 forced [/THINK] without blocking batch");
    {
        std::lock_guard<std::mutex> lk(backend.state_mtx);
        const auto& kv3 = backend.final_kv_by_tag[3];
        // kv3 starts with 23 prompt tokens (prefill count = n - 1), then prompt.back()=7, then emitted tokens.
        bool kv_exact = (kv3.size() >= 24);
        if (kv_exact) {
            const size_t n_check = std::min(sr3.tokens.size(), kv3.size() - 24);
            for (size_t i = 0; i < n_check; ++i) {
                if (kv3[24 + i] != sr3.tokens[i]) kv_exact = false;
            }
        }
        check(kv_exact, "agent 3 force-close preserved exact KV == Prompt + Emitted invariant");
    }

    // Agent 4: entropy_think_exit triggered early [/THINK] close!
    const bool r4_closed = std::find(sr4.tokens.begin(), sr4.tokens.end(), kTokThinkClose) != sr4.tokens.end();
    check(r4_closed && sr4.fin.think_forced, "agent 4 entropy_think_exit forced [/THINK] early close");

    // Batching actually formed B>=2 (ideally B=3 or B=4 across staggered join).
    check(backend.max_batch_seen >= 2, "staggered streaming Studio agents actually batched concurrently");
    check(sr1.fin.batch_size >= 2 && sr1.fin.batch_size_avg > 1.0 &&
              (sr1.fin.batch_mode == "hetero_b2" || sr1.fin.batch_mode == "hetero_b4"),
          "per-request telemetry reports real hetero batch_mode and batch_size_avg > 1");
    check(backend.telemetry.batch_agg_tok_s() > 0.0, "batch_agg_tok_s > 0");

    // Staggered cancel: submit 2 agents, cancel one after 3 tokens, verify the other completes cleanly.
    auto c1 = make_req(201, 5, 10, 12, 0, 12, hf::nemochonk::RequestPriority::Normal, "none", "sess-e");
    auto c2 = make_req(202, 6, 10, 12, 0, 12, hf::nemochonk::RequestPriority::Normal, "none", "sess-f");
    std::shared_ptr<hf::nemochonk::SlotMailbox> mc1, mc2;
    check(runner.submit(std::move(c1), mc1) && runner.submit(std::move(c2), mc2), "submit cancel pair");
    StreamResult sc1, sc2;
    std::thread tc1([&]() { sc1 = consume_sse(mc1, /*cancel_after=*/3); });
    std::thread tc2([&]() { sc2 = consume_sse(mc2); });
    tc1.join(); tc2.join();
    check(sc1.tokens.size() == 3 && sc1.fin.aborted, "cancelled slot stopped at 3 tokens");
    check(sc2.tokens.size() == 12 && sc2.fin.finish_reason == "length", "sibling slot finished all 12 tokens uninterrupted (finish_reason=length)");

    // Solo interleaving (Vision/Persistent) does NOT crash or disable future batching!
    backend.run_solo_turn(99);
    auto v1 = make_req(301, 7, 12, 8, 0, 8, hf::nemochonk::RequestPriority::Normal, "none", "sess-g");
    auto v2 = make_req(302, 8, 12, 8, 0, 8, hf::nemochonk::RequestPriority::Normal, "none", "sess-h");
    std::shared_ptr<hf::nemochonk::SlotMailbox> mv1, mv2;
    check(runner.submit(std::move(v1), mv1) && runner.submit(std::move(v2), mv2), "submit post-solo batch");
    StreamResult sv1, sv2;
    std::thread tv1([&]() { sv1 = consume_sse(mv1); });
    std::thread tv2([&]() { sv2 = consume_sse(mv2); });
    tv1.join(); tv2.join();
    check(sv1.tokens.size() == 8 && sv2.tokens.size() == 8 &&
              sv1.fin.batch_size >= 2 && sv2.fin.batch_size >= 2,
          "batching resumes cleanly at B>=2 after solo turn");

    // Transient error recovery: decode error AND reset error NEVER permanently disable runner!
    const int resets_before_err = backend.reset_calls.load();
    backend.inject_decode_error_once.store(true);
    auto e1 = make_req(401, 1, 10, 6, 0, 6);
    std::shared_ptr<hf::nemochonk::SlotMailbox> me1;
    check(runner.submit(std::move(e1), me1), "submit transient-error probe");
    StreamResult se1 = consume_sse(me1);
    check(!se1.fin.error.empty() && !runner.stopping(),
          "transient decode error reported to caller without killing runner");
    for (int i = 0; i < 200 && backend.reset_calls.load() == resets_before_err; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const int resets_before_reset_err = backend.reset_calls.load();
    backend.inject_reset_error_once.store(true);
    auto r_ok1 = make_req(402, 2, 10, 6, 0, 6);
    auto r_ok2 = make_req(403, 3, 10, 6, 0, 6);
    std::shared_ptr<hf::nemochonk::SlotMailbox> mok1, mok2;
    check(runner.submit(std::move(r_ok1), mok1) && runner.submit(std::move(r_ok2), mok2),
          "submit post-error recovery batch");
    StreamResult sok1, sok2;
    std::thread tok1([&]() { sok1 = consume_sse(mok1); });
    std::thread tok2([&]() { sok2 = consume_sse(mok2); });
    tok1.join(); tok2.join();
    check(sok1.tokens.size() == 6 && sok2.tokens.size() == 6 && sok1.fin.error.empty(),
          "runner fully recovered and batched cleanly after transient decode error");
    for (int i = 0; i < 200 && (backend.reset_calls.load() == resets_before_reset_err || backend.circuit_breaker.fail_streak() == 0); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check(backend.circuit_breaker.fail_streak() == 1 && !runner.stopping(),
          "transient reset_sequence failure incremented fail_streak without killing runner");
    const int resets_before_final = backend.reset_calls.load();
    auto r_ok3 = make_req(404, 4, 10, 4, 0, 4);
    auto r_ok4 = make_req(405, 5, 10, 4, 0, 4);
    std::shared_ptr<hf::nemochonk::SlotMailbox> mok3, mok4;
    check(runner.submit(std::move(r_ok3), mok3) && runner.submit(std::move(r_ok4), mok4),
          "submit post-reset-error recovery batch");
    StreamResult sok3, sok4;
    std::thread tok3([&]() { sok3 = consume_sse(mok3); });
    std::thread tok4([&]() { sok4 = consume_sse(mok4); });
    tok3.join(); tok4.join();
    for (int i = 0; i < 200 && backend.reset_calls.load() == resets_before_final; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check(sok3.tokens.size() == 4 && sok4.tokens.size() == 4 && sok3.fin.error.empty(),
          "runner batched cleanly after transient reset_sequence failure");
    check(backend.circuit_breaker.fail_streak() == 0, "circuit breaker reset to 0 after recovery batch");

    runner.stop();
}

void test_fairness_preemption_force_close_and_backpressure() {
    // 1. X-MegaSlot-Session fairness in HeteroBatchScheduler.
    {
        hf::nemochonk::HeteroBatchScheduler::Options opt;
        opt.max_slots = 2;
        opt.srpt_aging_ms = 5000;
        hf::nemochonk::HeteroBatchScheduler sched(opt);
        const auto t0 = std::chrono::steady_clock::now();
        sched.enqueue(1, 100, hf::nemochonk::RequestPriority::Normal, t0, "sess-flood");
        sched.enqueue(2, 100, hf::nemochonk::RequestPriority::Normal, t0, "sess-flood");
        sched.enqueue(3, 500, hf::nemochonk::RequestPriority::Normal, t0, "sess-other");
        const int s0 = sched.admit_next(t0);
        const int s1 = sched.admit_next(t0);
        const uint64_t r0 = sched.slot_rid(s0);
        const uint64_t r1 = sched.slot_rid(s1);
        check((r0 == 1 && r1 == 3) || (r0 == 3 && r1 == 1),
              "X-MegaSlot-Session fairness admitted sess-other over sess-flood duplicate despite longer prompt");
    }

    // 2. Priority preemption: High interactive request preempts saturated Background slot cleanly.
    {
        MockHeteroBackend backend;
        backend.max_slots = 2;
        backend.step_delay_us.store(1500);
        MockRunner::Options opt;
        opt.max_slots = 2;
        opt.slot_cap = 4096;
        opt.studio_mode = true;
        opt.coalesce_ms_override = 2;
        MockRunner runner(backend, opt);
        runner.start();

        auto bg1 = make_req(501, 1, 10, 40, 0, 40, hf::nemochonk::RequestPriority::Background, "none", "bg-1");
        auto bg2 = make_req(502, 2, 10, 40, 0, 40, hf::nemochonk::RequestPriority::Background, "none", "bg-2");
        std::shared_ptr<hf::nemochonk::SlotMailbox> mbg1, mbg2, mhi;
        check(runner.submit(std::move(bg1), mbg1) && runner.submit(std::move(bg2), mbg2), "submit 2 background jobs");
        StreamResult sbg1, sbg2, shi;
        std::thread tb1([&]() { sbg1 = consume_sse(mbg1); });
        std::thread tb2([&]() { sbg2 = consume_sse(mbg2); });
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        auto hi = make_req(503, 3, 10, 10, 0, 5, hf::nemochonk::RequestPriority::High, "none", "user-hi");
        check(runner.submit(std::move(hi), mhi), "submit high-priority interactive request");
        shi = consume_sse(mhi);
        tb1.join(); tb2.join();
        check(shi.tokens.size() == 5 && shi.fin.finish_reason == "stop", "interactive High request finished cleanly at EOS=5");
        check(sbg1.fin.preempted || sbg2.fin.preempted, "at least one background slot was cleanly preempted");

        // 3. Consumer-initiated think_loop_force_close closes only that slot.
        auto fc = make_req(601, 4, 10, 12, 0, 12, hf::nemochonk::RequestPriority::Normal, "high", "fc");
        auto sib = make_req(602, 5, 10, 12, 0, 12, hf::nemochonk::RequestPriority::Normal, "high", "sib");
        std::shared_ptr<hf::nemochonk::SlotMailbox> mfc, msib;
        check(runner.submit(std::move(fc), mfc) && runner.submit(std::move(sib), msib), "submit force-close pair");
        StreamResult sfc, ssib;
        std::thread tfc([&]() { sfc = consume_sse(mfc, -1, /*force_close_after=*/2); });
        std::thread tsib([&]() { ssib = consume_sse(msib); });
        tfc.join(); tsib.join();
        check(std::find(sfc.tokens.begin(), sfc.tokens.end(), kTokThinkClose) != sfc.tokens.end(),
              "force_close_think closed [THINK] on target slot");
        check(std::find(ssib.tokens.begin(), ssib.tokens.end(), kTokThinkClose) == ssib.tokens.end(),
              "sibling slot was completely unaffected by force_close_think");

        // 4. Slow SSE consumer mailbox backpressure does not stall fast sibling.
        backend.step_delay_us.store(300);
        auto slow = make_req(701, 1, 10, 24, 0, 24, hf::nemochonk::RequestPriority::Normal, "none", "slow");
        auto fast = make_req(702, 2, 10, 10, 0, 10, hf::nemochonk::RequestPriority::Normal, "none", "fast");
        std::shared_ptr<hf::nemochonk::SlotMailbox> mslow, mfast;
        check(runner.submit(std::move(slow), mslow) && runner.submit(std::move(fast), mfast), "submit slow+fast pair");
        StreamResult sslow, sfast;
        std::thread tslow([&]() { sslow = consume_sse(mslow, -1, -1, /*slow_ms_per_tok=*/2); });
        std::thread tfast([&]() { sfast = consume_sse(mfast); });
        tfast.join();
        tslow.join();
        check(sfast.tokens.size() == 10 && sslow.tokens.size() == 24,
              "slow SSE consumer backpressure preserved all tokens on both slow and fast slots");

        // 5. Verify /api/stats telemetry JSON contract & append_batch_timing_json.
        const auto stats = backend.telemetry.to_json(true, true, 4, backend.circuit_breaker, 1000);
        check(stats.contains("batch_size_avg") && stats.contains("batch_agg_tok_s") &&
                  stats.contains("coalesce_wait_ms_avg") && stats.contains("non_batch_reasons") &&
                  stats.contains("mode") && stats.contains("preemptions"),
              "/api/stats batch telemetry JSON has all required fields");
        hf::nemochonk::NemoChonkGenResult gr;
        gr.batch_mode = "hetero_b4";
        gr.batch_size = 4;
        gr.batch_size_avg = 3.25;
        gr.batch_agg_tok_s = 412.5;
        gr.coalesce_wait_ms = 4.2;
        gr.non_batch_reason = "";
        nlohmann::json tj = nlohmann::json::object();
        hf::nemochonk::append_batch_timing_json(tj, gr);
        check(tj["batch_mode"] == "hetero_b4" &&
                  std::fabs(tj["batch_size_avg"].get<double>() - 3.25) < 1e-9 &&
                  std::fabs(tj["batch_agg_tok_s"].get<double>() - 412.5) < 1e-9 &&
                  std::fabs(tj["coalesce_wait_ms"].get<double>() - 4.2) < 1e-9 &&
                  tj["non_batch_reason"] == "none",
              "append_batch_timing_json emits batch_mode/batch_size_avg/batch_agg_tok_s/coalesce_wait_ms/non_batch_reason");

        runner.stop();
    }
}

} // namespace

int main() {
    std::printf("=== Wave-82 Track B2: Hetero Streaming Studio Batcher CPU Test ===\n");
    test_env_registry_and_exclusions();
    test_route_precheck_and_circuit_breaker();
    test_four_concurrent_streaming_agents_staggered();
    test_fairness_preemption_force_close_and_backpressure();
    std::printf("=== Summary: %d/%d checks passed (%d failed) ===\n",
                g_checks - g_fails, g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
