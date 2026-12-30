#include "live_session_monitor.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static int g_checks = 0;

static void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static void verify_slot_schema(const nlohmann::json& s) {
    static constexpr const char* kKeys[] = {
        "slot_id", "req_id", "seq", "session_id", "client", "model", "effort",
        "phase", "prefill_pct", "prefill_done_toks", "prefill_total_toks",
        "live_prefill_tps", "live_decode_tps", "reasoning_tokens", "answer_tokens",
        "prompt_tokens", "prefix_hit", "prefix_hit_ratio", "spec_accept_pct",
        "spec_verified", "active"
    };
    for (const char* k : kKeys) {
        check(s.contains(k), k);
    }
    check(s["active"].is_boolean() && s["active"].get<bool>() == true, "slot.active == true");
}

static void verify_queued_schema(const nlohmann::json& q) {
    static constexpr const char* kKeys[] = {
        "req_id", "session_id", "client", "effort", "queue_position", "waiting_s", "prompt_tokens"
    };
    for (const char* k : kKeys) {
        check(q.contains(k), k);
    }
}

static void test_sanitize_session_id() {
    using M = hf::LiveSessionMonitor;
    check(M::sanitize_session_id("") == "", "empty session_id stays empty");
    check(M::sanitize_session_id("   \t\r\n  ") == "", "whitespace-only session_id trims to empty");
    check(M::sanitize_session_id("  chat_a\x01\x7f\xff-1  ") == "chat_a-1", "control and non-ascii stripped");
    const std::string long_id(256, 's');
    check(M::sanitize_session_id(long_id).size() == 128, "session_id capped at 128 printable ASCII chars");
}

static void test_four_concurrent_slots_no_bleed() {
    using M = hf::LiveSessionMonitor;
    M mon;
    mon.set_max_batch_slots(4);
    mon.set_max_context(131072);
    check(mon.max_batch_slots() == 4, "max_batch_slots setter/getter");

    struct SlotCfg {
        uint64_t req_id;
        int slot_id;
        const char* session_id;
        const char* client;
        const char* effort;
        size_t prompt_toks;
        size_t prefix_hit;
        size_t prefill_done;
        size_t prefill_total;
        size_t r_toks;
        size_t a_toks;
        size_t spec_ver;
        size_t spec_acc;
        const char* r_text;
        const char* a_text;
    };

    const SlotCfg cfgs[4] = {
        {101, 0, "chat_a", "studio", "low",        10000, 2000, 4000, 8000, 12,  8, 16, 12, "think_a ", "ans_a "},
        {102, 1, "chat_b", "studio", "high",       20000, 5000, 0,    15000, 30, 15, 20, 10, "think_b ", "ans_b "},
        {103, 2, "chat_c", "pi",     "max",        30000, 15000, 3000, 15000, 5, 20, 24, 18, "think_c ", "ans_c "},
        {104, 3, "chat_d", "cursor", "persistent", 40000, 0,    10000, 40000, 40, 2, 10, 9, "think_d ", "ans_d "},
    };

    uint64_t seqs[4] = {};
    // Register in scrambled slot order (3, 1, 2, 0) to verify sorting by (slot_id, seq).
    for (int idx : {3, 1, 2, 0}) {
        const auto& c = cfgs[idx];
        M::BeginTurnInfo bi;
        bi.req_id = c.req_id;
        bi.session_id = c.session_id;
        bi.client = c.client;
        bi.endpoint = "/v1/chat/completions";
        bi.model = "nemochonk-95b";
        bi.effort = c.effort;
        bi.prompt_tokens = c.prompt_toks;
        bi.starts_in_think = true;
        seqs[idx] = mon.begin_turn(bi);
    }

    // While all 4 are still "queued", slots[] must be empty!
    {
        auto jq = mon.to_json(0, 99999);
        check(jq["max_batch_slots"] == 4, "queued phase: max_batch_slots == 4");
        check(jq["active_slot_count"] == 0, "queued phase: active_slot_count == 0");
        check(jq["slots"].is_array() && jq["slots"].empty(), "queued phase: slots empty");
    }

    // Admit each into its real slot_id.
    for (int i = 0; i < 4; ++i) {
        mon.assign_slot(seqs[i], cfgs[i].slot_id, /*mark_prefill=*/false);
    }

    // Interleaved prefill: slot 0 & slot 2 & slot 3 have explicit progress; slot 1 has NO explicit progress.
    // Pass huge global live_seq_len=99999 to verify slot 1 does NOT bleed global progress!
    mon.mark_prefill_base(seqs[0], cfgs[0].prefix_hit);
    mon.mark_prefill_base(seqs[1], cfgs[1].prefix_hit);
    mon.mark_prefill_base(seqs[2], cfgs[2].prefix_hit);
    mon.mark_prefill_base(seqs[3], cfgs[3].prefix_hit);
    mon.update_prefill_progress(seqs[0], cfgs[0].prefill_done, cfgs[0].prefill_total);
    mon.update_prefill_progress(seqs[2], cfgs[2].prefill_done, cfgs[2].prefill_total);
    mon.update_prefill_progress(seqs[3], cfgs[3].prefill_done, cfgs[3].prefill_total);

    {
        auto jp = mon.to_json(0, 99999);
        check(jp["active_slot_count"] == 4, "4 active slots during prefill");
        check(jp["slots"].size() == 4, "slots.size() == 4");
        for (size_t i = 0; i < 4; ++i) {
            const auto& s = jp["slots"][i];
            verify_slot_schema(s);
            check(s["slot_id"] == static_cast<int>(i), "slots sorted ascending by slot_id");
            check(s["session_id"] == cfgs[i].session_id, "exact session_id per slot");
            check(s["req_id"] == cfgs[i].req_id, "exact req_id per slot");
            check(s["prefill_done_toks"] == cfgs[i].prefill_done, "no cross-slot prefill progress bleed");
            check(s["prefill_total_toks"] == cfgs[i].prefill_total, "exact prefill_total_toks");
            check(s["prefix_hit"] == cfgs[i].prefix_hit, "exact prefix_hit");
        }
        check(std::fabs(jp["slots"][0]["prefill_pct"].get<double>() - 50.0) < 0.2, "slot 0 prefill 50%");
        check(std::fabs(jp["slots"][1]["prefill_pct"].get<double>() - 0.0) < 0.2, "slot 1 prefill 0% (no bleed)");
        check(std::fabs(jp["slots"][2]["prefill_pct"].get<double>() - 20.0) < 0.2, "slot 2 prefill 20%");
        check(std::fabs(jp["slots"][3]["prefill_pct"].get<double>() - 25.0) < 0.2, "slot 3 prefill 25%");
    }

    // Complete prefill and interleave decode + spec updates across all 4 slots.
    for (int i = 0; i < 4; ++i) {
        mon.mark_prefill_done(seqs[i], cfgs[i].prefix_hit, 100.0 + i * 20.0, true);
    }
    mon.append_stream_delta(seqs[0], cfgs[0].r_text, "", cfgs[0].r_toks, 0);
    mon.append_stream_delta(seqs[2], cfgs[2].r_text, "", cfgs[2].r_toks, 0);
    mon.record_token(seqs[1], cfgs[1].r_text, "", true, cfgs[1].r_toks);
    mon.record_token(seqs[3], cfgs[3].r_text, "", true, cfgs[3].r_toks);
    mon.record_spec_step(seqs[0], cfgs[0].spec_ver, cfgs[0].spec_acc);
    mon.record_spec_step(seqs[1], cfgs[1].spec_ver, cfgs[1].spec_acc);
    mon.record_spec_step(seqs[2], cfgs[2].spec_ver, cfgs[2].spec_acc);
    mon.record_spec_step(seqs[3], cfgs[3].spec_ver, cfgs[3].spec_acc);
    mon.append_stream_delta(seqs[3], "", cfgs[3].a_text, 0, cfgs[3].a_toks);
    mon.append_stream_delta(seqs[1], "", cfgs[1].a_text, 0, cfgs[1].a_toks);
    mon.record_token(seqs[0], "", cfgs[0].a_text, false, cfgs[0].a_toks);
    mon.record_token(seqs[2], "", cfgs[2].a_text, false, cfgs[2].a_toks);

    // Queue 3 waiting requests (intentionally out-of-order queue_position).
    std::vector<M::QueuedRequestInfo> queued = {
        {203, "  chat_g\n", "pi",     "low",  3, 4.567, 8192},
        {201, "chat_e",     "studio", "high", 1, 1.234, 16384},
        {202, "chat_f",     "cursor", "max",  2, 2.345, 4096},
    };

    auto j4 = mon.to_json(0, 50000, std::nullopt, 0, queued);
    check(j4["active_slot_count"] == 4, "4 active slots during decode");
    check(j4["slots"].size() == 4, "slots.size() == 4 during decode");
    check(j4["current"].is_object(), "current populated for backward compat");
    check(j4["current"].contains("session_id") && j4["current"].contains("slot_id") &&
          j4["current"].contains("req_id"), "current has session_id, slot_id, req_id");
    for (size_t i = 0; i < 4; ++i) {
        const auto& s = j4["slots"][i];
        verify_slot_schema(s);
        check(s["slot_id"] == static_cast<int>(i), "decode slot_id matches");
        check(s["session_id"] == cfgs[i].session_id, "decode session_id matches");
        check(s["client"] == cfgs[i].client, "decode client matches");
        check(s["effort"] == cfgs[i].effort, "decode effort matches");
        check(s["reasoning_tokens"] == cfgs[i].r_toks, "independent reasoning_tokens");
        check(s["answer_tokens"] == cfgs[i].a_toks, "independent answer_tokens");
        check(s["reasoning"] == cfgs[i].r_text, "independent reasoning text");
        check(s["content"] == cfgs[i].a_text, "independent content text");
        check(s["spec_verified"] == cfgs[i].spec_ver, "independent spec_verified");
        const double exp_spec = (double(cfgs[i].spec_acc) / double(cfgs[i].spec_ver)) * 100.0;
        check(std::fabs(s["spec_accept_pct"].get<double>() - exp_spec) < 0.2, "independent spec_accept_pct");
    }

    // Verify queued[] ordering and schema.
    check(j4["queued"].size() == 3, "queued.size() == 3");
    for (size_t i = 0; i < 3; ++i) verify_queued_schema(j4["queued"][i]);
    check(j4["queued"][0]["req_id"] == 201 && j4["queued"][0]["queue_position"] == 1 &&
          j4["queued"][0]["session_id"] == "chat_e" && j4["queued"][0]["effort"] == "high" &&
          j4["queued"][0]["prompt_tokens"] == 16384 &&
          std::fabs(j4["queued"][0]["waiting_s"].get<double>() - 1.23) < 0.01, "queued[0]");
    check(j4["queued"][1]["req_id"] == 202 && j4["queued"][1]["queue_position"] == 2 &&
          j4["queued"][1]["session_id"] == "chat_f", "queued[1]");
    check(j4["queued"][2]["req_id"] == 203 && j4["queued"][2]["queue_position"] == 3 &&
          j4["queued"][2]["session_id"] == "chat_g", "queued[2] sanitized");

    // Verify ?session_id=chat_b filters current while returning full slots[] and queued[].
    auto j_filter = mon.to_json(0, 50000, std::nullopt, 0, queued, "chat_b");
    check(j_filter["slots"].size() == 4, "filter keeps full slots[]");
    check(j_filter["queued"].size() == 3, "filter keeps full queued[]");
    check(j_filter["current"]["session_id"] == "chat_b" &&
          j_filter["current"]["slot_id"] == 1 &&
          j_filter["current"]["req_id"] == 102, "filter selects chat_b as current");

    // Finish slot 1 while slots 0, 2, 3 continue!
    mon.finish_turn(seqs[1], "stop", 120.0, 500.0, 55, 35, 28, 14, 0.0, "think_b_final", "ans_b_final");
    mon.record_token(seqs[0], "", "more_a", false, 3);
    mon.record_token(seqs[2], "", "more_c", false, 4);
    mon.record_token(seqs[3], "", "more_d", false, 5);

    auto j3 = mon.to_json(0, 50000, std::nullopt, 0, queued);
    check(j3["active_slot_count"] == 3, "after slot 1 finishes: active_slot_count == 3");
    check(j3["slots"].size() == 3, "after slot 1 finishes: slots.size() == 3");
    check(j3["slots"][0]["slot_id"] == 0 && j3["slots"][0]["answer_tokens"] == cfgs[0].a_toks + 3, "slot 0 continued");
    check(j3["slots"][1]["slot_id"] == 2 && j3["slots"][1]["answer_tokens"] == cfgs[2].a_toks + 4, "slot 2 continued");
    check(j3["slots"][2]["slot_id"] == 3 && j3["slots"][2]["answer_tokens"] == cfgs[3].a_toks + 5, "slot 3 continued");
    check(j3["current"]["active"] == true, "current remains active from surviving slots");

    // Filtered query for finished chat_b returns its finished snapshot while keeping 3 active slots.
    auto j_fin_b = mon.to_json(0, 50000, std::nullopt, 0, queued, "chat_b");
    check(j_fin_b["slots"].size() == 3, "finished filter keeps 3 active slots");
    check(j_fin_b["current"]["session_id"] == "chat_b" &&
          j_fin_b["current"]["active"] == false &&
          j_fin_b["current"]["finish_reason"] == "stop" &&
          j_fin_b["current"]["content"] == "ans_b_final", "finished chat_b preserved");

    // Fire 20 unrelated turns; slots 0, 2, 3 must NOT be evicted from active_turns_!
    for (int i = 0; i < 20; ++i) {
        M::BeginTurnInfo g;
        g.req_id = 900 + i;
        g.session_id = "guest_" + std::to_string(i);
        g.client = "openai-api";
        g.endpoint = "/v1/chat/completions";
        g.prompt_tokens = 128;
        uint64_t gs = mon.begin_turn(g);
        mon.assign_slot(gs, 0, true);
        mon.finish_turn(gs, "stop", 5.0, 10.0, 4, 0, 0, 0);
    }
    auto j_after_guests = mon.to_json(0, 50000);
    check(j_after_guests["active_slot_count"] == 3, "20 guest turns cannot evict active slots");

    // Privacy off must strip BOTH active and finished turns.
    mon.set_capture_text(false);
    auto j_priv = mon.to_json(0, 50000);
    for (const auto& s : j_priv["slots"]) {
        check(s["reasoning"].get<std::string>().empty() && s["content"].get<std::string>().empty(),
              "capture_text=false strips active slots");
    }

    // Finish remaining slots cleanly.
    check(mon.finish_turn_if_active(seqs[0], "stop"), "finish seq 0");
    check(!mon.finish_turn_if_active(seqs[1], "cancelled"), "double finish returns false");
    check(mon.finish_turn_if_active(seqs[2], "cancelled"), "finish seq 2");
    check(mon.finish_turn_if_active(seqs[3], "error"), "finish seq 3");
    auto j0 = mon.to_json(0, 50000);
    check(j0["active_slot_count"] == 0 && j0["slots"].empty(), "all slots drained");
}

static void test_per_session_id_prefix_isolation() {
    using M = hf::LiveSessionMonitor;
    M mon;
    mon.set_max_batch_slots(4);
    std::vector<int64_t> pa(5000, 11);
    std::vector<int64_t> pb(5000, 22);

    M::BeginTurnInfo a;
    a.client = "studio";
    a.endpoint = "/v1/chat/completions";
    a.session_id = "chat_alpha";
    a.prompt_tokens = pa.size();
    a.is_linear_followup = true;
    uint64_t sa = mon.begin_turn(a);
    mon.assign_slot(sa, 0, true);
    auto xa = mon.record_prefix_xray(sa, pa.data(), pa.size(), 0, false);
    check(xa.cause == M::PrefixXray::Cause::NewSession, "chat_alpha is new session");

    M::BeginTurnInfo b = a;
    b.session_id = "chat_beta";
    b.prompt_tokens = pb.size();
    uint64_t sb = mon.begin_turn(b);
    mon.assign_slot(sb, 1, true);
    auto xb = mon.record_prefix_xray(sb, pb.data(), pb.size(), 0, false);
    check(xb.cause == M::PrefixXray::Cause::NewSession, "chat_beta is independent new session (no false bust)");
}

static void test_solo_backward_compat() {
    using M = hf::LiveSessionMonitor;
    M mon;
    M::BeginTurnInfo bi;
    bi.req_id = 77;
    bi.client = "megaslot-chat";
    bi.endpoint = "/v1/chat/completions";
    bi.prompt_tokens = 10000;
    uint64_t s = mon.begin_turn(bi);
    mon.assign_slot(s, 0);
    mon.mark_prefill_base(s, 2000);
    // In solo mode without explicit prefill progress, global live_seq_len lifts prefill progress.
    auto j = mon.to_json(0, 6000);
    check(j["max_batch_slots"] == 1, "default max_batch_slots == 1");
    check(j["active_slot_count"] == 1, "solo active_slot_count == 1");
    check(j["slots"].size() == 1, "solo slots.size() == 1");
    check(j["slots"][0]["prefill_done_toks"] == 4000, "solo global seq_len lifts prefill progress");
    check(std::fabs(j["slots"][0]["prefill_pct"].get<double>() - 50.0) < 0.2, "solo prefill 50%");
    check(j["current"]["req_id"] == 77 && j["current"]["slot_id"] == 0, "solo current compat");
    check(j["queued"].is_array() && j["queued"].empty(), "solo queued empty");
}

static void test_multithreaded_stress() {
    using M = hf::LiveSessionMonitor;
    M mon;
    mon.set_max_batch_slots(4);
    std::atomic<bool> done{false};
    std::atomic<uint64_t> reads{0};
    std::atomic<uint64_t> writes{0};

    std::vector<std::thread> writers;
    writers.reserve(4);
    for (int slot = 0; slot < 4; ++slot) {
        writers.emplace_back([&, slot]() {
            const std::string sid = "stress_chat_" + std::to_string(slot);
            const std::string marker = "S" + std::to_string(slot) + "_";
            for (int iter = 0; iter < 150; ++iter) {
                M::BeginTurnInfo bi;
                bi.req_id = static_cast<uint64_t>(slot * 10000 + iter + 1);
                bi.session_id = sid;
                bi.client = "studio";
                bi.endpoint = "/v1/chat/completions";
                bi.model = "nemochonk-95b";
                bi.effort = (slot % 2 == 0) ? "low" : "high";
                bi.prompt_tokens = 1000 + static_cast<size_t>(slot * 100);
                bi.starts_in_think = true;
                uint64_t sq = mon.begin_turn(bi);
                mon.assign_slot(sq, slot, true);
                mon.update_prefill_progress(sq, 500, bi.prompt_tokens);
                mon.mark_prefill_done(sq, static_cast<size_t>(slot * 50), 25.0, true);
                for (int k = 0; k < 4; ++k) {
                    mon.record_token(sq, marker + "r", "", true, 1);
                    mon.record_spec_step(sq, 4, static_cast<size_t>((slot + k) % 5));
                    mon.record_token(sq, "", marker + "a", false, 1);
                }
                mon.finish_turn(sq, "stop", 25.0, 40.0, 8, 4, 16, static_cast<size_t>(slot + 4));
                writes.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    std::thread reader([&]() {
        std::vector<M::QueuedRequestInfo> q = {
            {9001, "wait_1", "studio", "high", 1, 0.5, 4096},
            {9002, "wait_2", "pi",     "low",  2, 0.2, 2048},
        };
        while (!done.load(std::memory_order_relaxed)) {
            auto j = mon.to_json(0, 5000, std::nullopt, 0, q, "stress_chat_2");
            check(j["active_slot_count"].get<size_t>() == j["slots"].size(),
                  "stress invariant: active_slot_count == slots.size()");
            check(j["queued"].size() == 2, "stress invariant: queued.size() == 2");
            for (const auto& s : j["slots"]) {
                const int sid = s["slot_id"].get<int>();
                const std::string want = "stress_chat_" + std::to_string(sid);
                check(s["session_id"].get<std::string>() == want,
                      "stress invariant: zero cross-slot session_id bleed");
                check(s["active"].get<bool>() == true, "stress invariant: slot active");
            }
            reads.fetch_add(1, std::memory_order_relaxed);
        }
    });

    for (auto& w : writers) w.join();
    done.store(true, std::memory_order_relaxed);
    reader.join();

    auto jf = mon.to_json(0, 0);
    check(jf["active_slot_count"] == 0 && jf["slots"].empty(), "stress final state clean");
    check(writes.load() == 600 && reads.load() > 0, "stress executed both readers and writers");
}

int main() {
    test_sanitize_session_id();
    test_four_concurrent_slots_no_bleed();
    test_per_session_id_prefix_isolation();
    test_solo_backward_compat();
    test_multithreaded_stress();
    std::printf("PASS %d checks (test_w104_multibatch_live_monitor_cpu)\n", g_checks);
    return 0;
}
