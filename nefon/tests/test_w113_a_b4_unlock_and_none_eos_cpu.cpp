#ifdef NDEBUG
#error "This standalone regression test requires assertions"
#endif
#include "nemochonk_http_server.hpp"
#include <cassert>
#include <cstdio>

using namespace hf::nemochonk;
using namespace std::chrono_literals;

namespace {
struct Backend {
    int ends[4]{};
    bool cache = false;
    int restores = 0;
    int saved = 0;
    bool slot_prefix_enabled() const { return cache; }
    int restore_longest_prefix_into_slot(int s, const int64_t* ids, int count, int shared) {
        assert(cache && !ends[s]);
        ++restores;
        if (ids[count - 1] != 20) return 0;
        assert(shared == 1792 || shared == 0);
        return ends[s] = 229888;
    }
    void checkpoint_slot_prefix(int s, const int64_t*, int end, int start) {
        assert(cache && end == ends[s] && end > start && end % 256 == 0);
        ++saved;
    }
    int stop[4]{};
    bool fork1792 = false;
    bool fork8192 = false;
    int rounds = 0;
    bool tools = false;
    bool mtp = false;
    bool extended_continuation = false;
    struct BatchSlotToolPeekSnap {};
    int vocab_size() const { return 1024; }
    int slot_cap() const { return 1550208; }
    int max_batch_slots() const { return 4; }
    int batch_mtp_max_k() const { return mtp ? 2 : 0; }
    bool has_effective_runtime_lora() const { return false; }
    bool has_active_runtime_lora() const { return false; }
    bool acquire_lease(RequestPriority, const std::function<bool()>&, std::atomic<bool>*) { return true; }
    void on_worker_thread_init() {}
    void clear_session_on_error() {}
    void invalidate_live_exact() {}
    void reset_sequence() {}
    void record_preemption() {}
    void set_active_slots(int) {}
    bool is_stop_token(int64_t tok) const { return tok == 2; }
    const float* host_verify_logits_row(int) const { return nullptr; }
    void reset_slot(int) {}
    void set_batch_slot_phase(int, uint8_t) {}
    void set_batch_slot_stop_tok(int s, int32_t t) { stop[s] = t; }
    void set_lora_expect_think(bool) {}
    void record_batch_success() {}
    void record_batch_failure() { assert(false); }
    void record_batch_step(int, double) {}
    void set_last_batch_mode(bool, int) {}

    void prefill_slot_range(int s, const int64_t*, int start, int end) {
        assert(start == ends[s] && start < end && end <= slot_cap());
        extended_continuation |= start > 0 && end > 262144;
        ends[s] = end;
    }
    void prefill_into_slot(int s, const int64_t* t, int n) { prefill_slot_range(s,t,0,n); }
    void copy_slot_prefix_from(int src, int dst, int n) {
        assert(ends[src] == n && ends[dst] <= n);
        ends[dst] = n;
        fork1792 |= n == 1792;
        fork8192 |= n == 8192;
    }
    static bool banned(const NemoChonkSampleParams* sp, int b, int tok) {
        if (sp) for (int i = 0; i < sp[b].num_logit_bias; ++i)
            if (sp[b].logit_bias_ids[i] == tok && sp[b].logit_bias_vals[i] < -1e8f) return true;
        return false;
    }
    void forward_batch_decode(const int32_t* slots, const int64_t*, const int32_t* lens,
            int, int B, bool, const NemoChonkSampleParams* sp, int32_t* out, bool) {
        assert(B == 4);
        for (int b = 0; b < B; ++b) {
            const int s = slots[b];
            assert(ends[s]++ == lens[b]);
            if (tools && rounds == 0) {
                if (mtp) assert(stop[s] == 4);
                out[b] = 4;
            } else if (rounds == int(tools)) {
                if (!tools) assert(banned(sp,b,3) && banned(sp,b,4) && banned(sp,b,5));
                out[b] = (banned(sp,b,2) || (!tools && s == 0)) ? 42 : 2;
            } else {
                assert(!banned(sp,b,2));
                out[b] = 2;
            }
        }
        ++rounds;
    }
    NemoChonkEngine::BatchMtpDraftResult draft_mtp_batch(const int32_t*, const int64_t*,
            const int32_t*, int, int B, int, const int32_t* limits) {
        NemoChonkEngine::BatchMtpDraftResult d{};
        for (int b = 0; b < B; ++b) {
            if (rounds == int(tools)) assert(limits[b] == 0);
            d.draft_k[b] = limits[b];
        }
        return d;
    }
    NemoChonkEngine::BatchMtpVerifyResult forward_batch_verify(const int32_t* slots,
            const int64_t* t, const int64_t (*)[4], const int32_t*, const int32_t* lens,
            const int32_t*, int, int B, const NemoChonkSampleParams* sp, bool, int) {
        NemoChonkEngine::BatchMtpVerifyResult v{};
        int32_t out[4]{};
        forward_batch_decode(slots,t,lens,0,B,false,sp,out,false);
        v.mtp_ok = true;
        for (int b = 0; b < B; ++b) {
            v.n_emitted[b] = 1;
            v.emitted[b][0] = out[b];
        }
        return v;
    }
};

void run(bool tools, bool mtp, bool extended_cow, bool forced = false, bool cache = false) {
    Backend be;
    be.cache = cache;
    be.tools = tools;
    be.mtp = mtp;
    using Runner = HeteroStreamBatchRunner<Backend>;
    Runner::Options opt{};
    opt.slot_cap = be.slot_cap();
    opt.batch_shared_cow_prefix = opt.batch_hugepage_and_unlock = true;
    if (cache && !extended_cow) opt.batch_shared_cow_prefix = false;
    opt.studio_mode = opt.b4_studio_turbo = true;
    opt.cow_prefill_limit = extended_cow ? 0 : 262144;
    hf::LiveSessionMonitor monitor;
    Runner runner(be,opt);
    std::shared_ptr<SlotMailbox> boxes[4];
    const int lengths[] = {230935,130622,371757,166682};
    for (int i = 0; i < 4; ++i) {
        Runner::Request r{};
        r.rid = i + 2;
        r.prompt.assign(lengths[i], 20 + i);
        if (cache && i == 0) {
            hf::LiveSessionMonitor::BeginTurnInfo info{};
            info.prompt_tokens = r.prompt.size();
            r.live_monitor = &monitor;
            r.live_turn_seq = monitor.begin_turn(info);
        }
        std::fill_n(r.prompt.begin(), 1792, 10);
        if (i == 1 || i == 3) std::fill_n(r.prompt.begin()+1792, 8192-1792, 11);
        r.max_new = 8;
        r.params.temperature = 0;
        r.params.repetition_penalty = 1;
        r.effort_plan.effective_effort = tools ? (i == 3 ? "high" : "max") : "none";
        r.has_tools = r.start_in_think = r.think_enabled = tools;
        r.think_limit = forced ? 0 : -1;
        if (forced) r.think_close_toks = {4};
        r.eos_id = 2;
        r.think_open_id = 3;
        r.think_close_id = 4;
        if (!tools) {
            r.bias_ids = {3,5};
            r.bias_vals = {-1e30f,-1e30f};
        }
        assert(runner.submit(std::move(r), boxes[i]));
    }
    const auto start = std::chrono::steady_clock::now();
    runner.start();
    for (auto& mb : boxes) {
        HeteroTokenEvent e{};
        if (tools) assert(mb->wait_pop_for(e,50ms) == SlotMailbox::WaitStatus::Event && e.token_id == 4);
        assert(mb->wait_pop_for(e,50ms) == SlotMailbox::WaitStatus::Event && e.token_id == 42);
        assert(mb->wait_pop_for(e,50ms) == SlotMailbox::WaitStatus::Finished);
        assert(mb->finish_info().finish_reason == "stop");
    }
    runner.stop();
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now()-start).count();
    if (cache) {
        assert(be.restores == 4 && be.saved >= 4);
        const auto turn = monitor.to_json().at("current");
        assert(turn.at("prefix_hit") == 229888 && turn.at("prefill_base_pos") == 229888);
        assert(turn.at("prefill_total_toks") == lengths[0] - 1 - 229888);
        const auto usage = hf::make_openai_usage(lengths[0], 1, int(boxes[0]->finish_info().prefix_hit));
        assert(usage.at("prompt_tokens_details").at("cached_tokens") == 229888);
        for (int i = 0; i < 4; ++i)
            assert(boxes[i]->finish_info().prefix_hit == (i == 0 ? 229888u : 0u));
        assert(be.fork1792 == extended_cow && be.fork8192 == extended_cow);
    } else {
        assert(!be.restores && !be.saved);
        assert(us < 50000 && be.fork1792 && be.fork8192 && be.extended_continuation == extended_cow);
    }
    std::printf("tools=%d mtp=%d extended_cow=%d runner=%lld us\n", tools,mtp,extended_cow,(long long)us);
}
}

int main() {
    for (bool mtp : {false,true}) {
        run(false,mtp,false);
        run(true,mtp,false);
        run(true,mtp,false,true);
    }
    run(false,false,true);
    run(true,true,true);
    run(false,false,true,false,true);
    run(false,false,false,false,true);
    PersistentContentLoopGuard g;
    g.ws_norm_enabled = true;
    const std::string prefix = "[TOOL_CALLS]write[ARGS]{\"rows\":[";
    g.observe(1,prefix);
    const std::string row = "{\"key\":\"alpha\",\"value\":\"" + std::string(77,'x') + "\"},";
    assert(row.size() == 104 && g.tool_call_active);
    std::string json = "{\"rows\":[";
    for (int i=0; i<9; ++i) {
        g.observe(10+i,row);
        json += row;
    }
    const std::string tail = "{\"key\":\"beta\",\"value\":2}]}";
    assert(nlohmann::json::accept(json + tail));
    auto valid = g;
    valid.observe(19,tail);
    assert(!valid.check(""));
    assert(!g.check(""));
    for (int i=9; i<17; ++i) g.observe(10+i,row);
    assert(g.ws_norm_hard_stop() && g.ws_norm_period() == 104);
    std::puts("W113-A PASS");
}
