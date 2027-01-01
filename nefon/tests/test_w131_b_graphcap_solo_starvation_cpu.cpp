// Wave-131-B: graph-cache cap + solo-starvation CPU regression tests (0% GPU).
#include "nemochonk_http_server.hpp"
#include "nemochonk_w131_b_scheduling.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <filesystem>
#include <fstream>
#include <iterator>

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

// W131B_MOCK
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


template <class Pred>
bool wait_until(Pred pred, int timeout_ms = 2000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return pred();
}

void test_registry_and_graph_cache_cap() {
    std::set<std::string_view> names;
    int graph_entries = 0;
    int solo_entries = 0;
    for (const auto& s : hf::settings::registry()) {
        const std::string_view nm(s.name);
        check(names.insert(nm).second, "settings_registry names are unique");
        if (nm == "NEFON_B4_GRAPH_CACHE_CAP") {
            ++graph_entries;
            check(s.type == hf::settings::Type::Int, "graph cap is int");
            check(std::string_view(s.default_value) == "0", "graph cap defaults to 0");
        }
        if (nm == "NEFON_B4_SOLO_STARVATION_MS") {
            ++solo_entries;
            check(s.type == hf::settings::Type::Int, "starvation threshold is int");
            check(std::string_view(s.default_value) == "0", "starvation threshold defaults to 0");
        }
    }
    check(graph_entries == 1 && solo_entries == 1, "both Wave-131-B settings registered exactly once");
    check(hf::settings::validate({"NEFON_B4_GRAPH_CACHE_CAP=0"}).ok(), "graph cap 0 validates");
    check(hf::settings::validate({"NEFON_B4_GRAPH_CACHE_CAP=32"}).ok(), "graph cap 32 validates");
    check(hf::settings::validate({"NEFON_B4_SOLO_STARVATION_MS=30000"}).ok(), "starvation 30000 validates");

    using hf::nemochonk::w131b::graph_cache_slots;
    check(graph_cache_slots(0) == 0, "0 is the legacy sentinel");
    check(graph_cache_slots(-1) == 0, "negative values retain legacy behavior");
    check(graph_cache_slots(1) == 8 && graph_cache_slots(7) == 8, "small positive caps clamp to 8");
    check(graph_cache_slots(8) == 8 && graph_cache_slots(32) == 32 && graph_cache_slots(48) == 48,
          "cap=32/48 are preserved");
    check(graph_cache_slots(512) == 512 && graph_cache_slots(513) == 512 &&
          graph_cache_slots(1048576) == 512, "large caps clamp to 512");
}

void test_starvation_predicate() {
    using hf::nemochonk::w131b::solo_starvation_paused;
    check(!solo_starvation_paused(0, 1000000), "threshold 0 never freezes (legacy)");
    check(!solo_starvation_paused(-1, 1000000), "negative threshold never freezes");
    check(!solo_starvation_paused(30000, 0), "no solo waiter never freezes");
    check(!solo_starvation_paused(30000, 29999), "below threshold does not freeze");
    check(solo_starvation_paused(30000, 30000), "threshold boundary freezes");
    check(solo_starvation_paused(30000, 60000), "oldest waiter above threshold freezes");
}

void test_turn_gate_solo_waiter_accounting() {
    using Gate = hf::nemochonk::PriorityTurnGate;
    using Meta = Gate::QueueMeta;
    Gate gate(4, std::chrono::milliseconds(60000), -1, std::chrono::milliseconds(2000));
    auto holder = gate.acquire(hf::nemochonk::RequestPriority::High, nullptr, 25, false);
    check(static_cast<bool>(holder), "turn gate holder acquired");
    std::atomic<bool> done{false};
    std::thread waiter([&] {
        Meta meta;
        meta.solo = true;
        meta.req_id = 42;
        auto lease = gate.acquire(hf::nemochonk::RequestPriority::Normal, nullptr, 10, false,
                                  nullptr, 0, meta);
        done.store(static_cast<bool>(lease));
    });
    check(wait_until([&] { return gate.oldest_solo_wait_ms() > 0; }), "solo waiter becomes visible");
    check(gate.oldest_solo_wait_ms() > 0, "oldest solo wait is reported in ms");
    holder.release();
    check(wait_until([&] { return done.load(); }), "solo waiter is served after holder release");
    waiter.join();
    check(gate.oldest_solo_wait_ms() == 0, "served solo waiter is removed from accounting");

    auto holder2 = gate.acquire(hf::nemochonk::RequestPriority::High, nullptr, 25, false);
    std::atomic<bool> done2{false};
    std::thread non_solo([&] {
        Meta meta;
        meta.solo = false;
        auto lease = gate.acquire(hf::nemochonk::RequestPriority::Normal, nullptr, 10, false,
                                  nullptr, 0, meta);
        done2.store(static_cast<bool>(lease));
    });
    check(wait_until([&] { return gate.queue_counts().normal == 1; }), "non-solo waiter queued");
    check(gate.oldest_solo_wait_ms() == 0, "non-solo waiter does not trigger starvation");
    holder2.release();
    check(wait_until([&] { return done2.load(); }), "non-solo waiter is served");
    non_solo.join();
}

void run_one_request(MockRunner& runner, uint64_t rid, std::shared_ptr<hf::nemochonk::SlotMailbox>& mb) {
    auto req = make_req(rid, static_cast<int>(rid), 10, 4, 0, 4);
    check(runner.submit(std::move(req), mb), "submit one request");
    check(wait_until([&] { return mb->finished(); }, 3000), "request finishes");
    (void)consume_sse(mb);
}

void test_runner_zero_and_no_waiter() {
    for (int mode = 0; mode < 2; ++mode) {
        MockHeteroBackend backend;
        backend.max_slots = 2;
        backend.step_delay_us.store(1000);
        MockRunner::Options opt;
        opt.max_slots = 2;
        opt.slot_cap = 4096;
        opt.studio_mode = true;
        opt.coalesce_ms_override = 0;
        std::atomic<int64_t> oldest{0};
        const int threshold = mode == 0 ? 0 : 30;
        opt.solo_starvation_paused = [&] {
            return hf::nemochonk::w131b::solo_starvation_paused(threshold, oldest.load());
        };
        MockRunner runner(backend, opt);
        runner.start();
        if (mode == 0) oldest.store(1000000); // disabled threshold must ignore even a huge wait
        std::shared_ptr<hf::nemochonk::SlotMailbox> mb;
        run_one_request(runner, 10 + mode, mb);
        check(!runner.starvation_paused(), "zero threshold/no waiter leaves admission unpaused");
        runner.stop();
    }
}

void test_runner_pause_drain_and_resume() {
    MockHeteroBackend backend;
    backend.max_slots = 2;
    backend.step_delay_us.store(10000); // keep active slots alive long enough to observe the pause
    MockRunner::Options opt;
    opt.max_slots = 2;
    opt.slot_cap = 4096;
    opt.studio_mode = true;
    opt.coalesce_ms_override = 0;
    std::atomic<int64_t> oldest{0};
    constexpr int threshold = 30;
    opt.solo_starvation_paused = [&] {
        return hf::nemochonk::w131b::solo_starvation_paused(threshold, oldest.load());
    };
    MockRunner runner(backend, opt);
    runner.start();

    auto r1 = make_req(1, 1, 10, 20, 0, 20);
    auto r2 = make_req(2, 2, 10, 20, 0, 20);
    std::shared_ptr<hf::nemochonk::SlotMailbox> m1, m2, m3;
    check(runner.submit(std::move(r1), m1) && runner.submit(std::move(r2), m2),
          "submit initial batch");
    check(wait_until([&] { return runner.active_slot_count() > 0; }), "initial slots become active");

    oldest.store(threshold);
    runner.notify_solo_starvation_changed();
    check(wait_until([&] { return runner.starvation_paused(); }), "starvation pauses new admissions");

    auto r3 = make_req(3, 3, 10, 20, 0, 20);
    check(runner.submit(std::move(r3), m3), "new request is queued while paused");
    check(wait_until([&] { return runner.active_slot_count() == 0; }, 4000),
          "active slots drain while admission is paused");
    check(runner.starvation_paused(), "pause remains while oldest solo waiter is present");
    check(!m3->finished(), "queued request is not admitted during the pause");

    oldest.store(0);
    runner.notify_solo_starvation_changed();
    check(wait_until([&] { return !runner.starvation_paused(); }), "resume immediately when solo waiter clears");
    check(wait_until([&] { return m3->finished(); }, 4000), "queued request resumes after drain");
    (void)consume_sse(m1);
    (void)consume_sse(m2);
    (void)consume_sse(m3);
    runner.stop();
}

void test_static_wiring() {
    const std::filesystem::path here(__FILE__);
    const auto root = here.parent_path().parent_path();
    std::ifstream engine(root / "csrc/nemochonk/nemochonk_engine.cu");
    std::ifstream server(root / "csrc/nemochonk/nemochonk_http_server.cpp");
    const std::string e((std::istreambuf_iterator<char>(engine)), std::istreambuf_iterator<char>());
    const std::string s((std::istreambuf_iterator<char>(server)), std::istreambuf_iterator<char>());
    check(e.find("NEFON_B4_GRAPH_CACHE_CAP") != std::string::npos, "engine reads graph cap env");
    check(e.find("graph_cache_slots(graph_cache_cap)") != std::string::npos, "engine uses clamped cap helper");
    check(s.find("NEFON_B4_SOLO_STARVATION_MS") != std::string::npos, "server reads starvation env");
    check(s.find("b4_solo_starvation_yields") != std::string::npos, "starvation telemetry is wired");
    check(s.find("b4_spill_graph_cache_cap") != std::string::npos, "graph cap telemetry is wired");
}
} // namespace

int main() {
    test_registry_and_graph_cache_cap();
    test_starvation_predicate();
    test_turn_gate_solo_waiter_accounting();
    test_runner_zero_and_no_waiter();
    test_runner_pause_drain_and_resume();
    test_static_wiring();
    std::printf("Wave-131-B CPU checks=%d fail=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
