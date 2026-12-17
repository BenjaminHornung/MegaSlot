// Strata/PolyStrata agent-serving & prefix-caching contracts (CPU only, no GPU, no weights).
//
// Covers:
//   1. Exact-prefix multi-turn reasoning restoration:
//        plain text, tool calls with mutated call ids, reordered JSON argument keys,
//        `"preserve_thinking": false` opt-out, LRU eviction bound, disabled-from-env.
//   2. Message-boundary token offset calculation (>= 8192 trigger vs < 8192 skip).
//   3. Anthropic `cache_control: {"type": "ephemeral"}` breakpoint extraction.
//   4. Non-evicting warm-up guard (>= 8192-token entries protected vs normal admission).
//
// usage: test_poly_serving_prefix     Exit code: 0 = passed, 1 = failed.

#include "chat_encoder.hpp"
#include "reasoning_restore_cache.hpp"
#include "server_helpers.hpp"
#include "serving_prefix_policy.hpp"

#include "json.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace hf;
using nlohmann::json;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

void check_eq(long long got, long long want, const char* what) {
    const bool ok = (got == want);
    std::printf("  [%s] %s (got %lld, want %lld)\n", ok ? "ok  " : "FAIL", what, got, want);
    if (!ok) ++g_fail;
}

ReasoningRestoreConfig small_config(size_t entries) {
    ReasoningRestoreConfig cfg;
    cfg.enabled = true;
    cfg.max_entries = entries;
    return cfg;
}

json user_msg(const std::string& text) {
    return json{{"role", "user"}, {"content", text}};
}

json assistant_msg(const std::string& text) {
    return json{{"role", "assistant"}, {"content", text}};
}

json tool_result(const std::string& id, const std::string& text) {
    return json{{"role", "tool"}, {"tool_call_id", id}, {"content", text}};
}

// ---------------------------------------------------------------------------
// 1. Exact-prefix multi-turn reasoning restoration
// ---------------------------------------------------------------------------
void test_reasoning_restore_plain_text() {
    std::printf("[reasoning] plain-text multi-turn restoration\n");
    ReasoningRestoreCache cache(small_config(64));

    json turn1 = json::array({user_msg("Fix the failing test in parser.cpp")});
    const std::string reasoning = "The test fails on the CRLF branch.\nLet me read the file first.";
    check(cache.record_turn(turn1, "I will read the file.", json::array(), reasoning),
          "record_turn stores a plain assistant turn");

    // The agent replays the turn with `reasoning_content` stripped, as coding agents do.
    json turn2 = json::array({user_msg("Fix the failing test in parser.cpp"),
                              assistant_msg("I will read the file."),
                              user_msg("Continue")});
    check(!turn2[1].contains("reasoning_content"), "replayed turn carries no reasoning_content");
    const size_t restored = cache.restore_messages(turn2);
    check_eq(static_cast<long long>(restored), 1, "one prior assistant turn restored");
    check(turn2[1].contains("reasoning_content"), "reasoning_content re-attached");
    check(turn2[1]["reasoning_content"].get<std::string>() == reasoning,
          "restored reasoning is byte-identical to the recorded text");
    check(!turn2[0].contains("reasoning_content") && !turn2[2].contains("reasoning_content"),
          "user turns are never touched");

    // Reasoning already present (agent kept it) must be preserved verbatim, not overwritten.
    json turn3 = json::array({user_msg("Fix the failing test in parser.cpp"),
                              json{{"role", "assistant"},
                                   {"content", "I will read the file."},
                                   {"reasoning_content", "client-side reasoning"}},
                              user_msg("Continue")});
    check_eq(static_cast<long long>(cache.restore_messages(turn3)), 0,
             "already-present reasoning is not restored over");
    check(turn3[1]["reasoning_content"].get<std::string>() == "client-side reasoning",
          "client reasoning preserved");

    // A different preceding conversation must not hit the same entry.
    json other = json::array({user_msg("Something else entirely"),
                              assistant_msg("I will read the file."),
                              user_msg("Continue")});
    check_eq(static_cast<long long>(cache.restore_messages(other)), 0,
             "different conversation prefix misses");

    const auto counters = cache.counters();
    check_eq(static_cast<long long>(counters.restored), 1, "restored counter");
    check_eq(static_cast<long long>(counters.recorded), 1, "recorded counter");
    check(counters.missed >= 1, "missed counter advanced");
}

void test_reasoning_restore_tool_calls_canonical() {
    std::printf("[reasoning] tool-call canonicalization (mutated ids, reordered keys)\n");
    ReasoningRestoreCache cache(small_config(64));

    // What the model emitted: arguments serialized in emission order, our own call id.
    const std::string args_model = R"({"path":"nefon/csrc/server/http_server.cpp","limit":40})";
    json reply_tools = json::array({
        {{"id", "call_7_1"},
         {"type", "function"},
         {"function", {{"name", "read_file"}, {"arguments", args_model}}}}
    });

    json turn1 = json::array({user_msg("Open the server file")});
    check(cache.record_turn(turn1, "Reading it now.", reply_tools,
                            "I should read the HTTP server first."),
          "record_turn stores an assistant turn with tool_calls");

    // What the agent replays: reordered argument keys, renamed id, extra tool_call_id field.
    const std::string args_replay = R"({"limit":40,"path":"nefon/csrc/server/http_server.cpp"})";
    json turn2 = json::array({
        user_msg("Open the server file"),
        json{{"role", "assistant"},
             {"content", "Reading it now."},
             {"tool_calls", json::array({
                 {{"id", "toolu_completely_different"},
                  {"type", "function"},
                  {"function", {{"name", "read_file"}, {"arguments", args_replay}}}}
             })}},
        tool_result("toolu_completely_different", "1\t#include ...")
    });
    check_eq(static_cast<long long>(cache.restore_messages(turn2)), 1,
             "restored despite rewritten tool_call_id and reordered argument keys");
    check(turn2[1]["reasoning_content"].get<std::string>() == "I should read the HTTP server first.",
          "restored reasoning matches");

    // A genuinely different argument value must not collide.
    const std::string args_diff = R"({"limit":80,"path":"nefon/csrc/server/http_server.cpp"})";
    json turn3 = json::array({
        user_msg("Open the server file"),
        json{{"role", "assistant"},
             {"content", "Reading it now."},
             {"tool_calls", json::array({
                 {{"id", "call_other"},
                  {"type", "function"},
                  {"function", {{"name", "read_file"}, {"arguments", args_diff}}}}
             })}},
        tool_result("call_other", "1\t#include ...")
    });
    check_eq(static_cast<long long>(cache.restore_messages(turn3)), 0,
             "different tool arguments do not collide");

    // Canonical argument serialization is key-sorted at every nesting level.
    const std::string a = ReasoningRestoreCache::canonical_args(json::parse(R"({"b":{"z":1,"a":2},"a":1})"));
    const std::string b = ReasoningRestoreCache::canonical_args(json::parse(R"({"a":1,"b":{"a":2,"z":1}})"));
    check(a == b, "canonical_args sorts keys recursively");
    check(a.find("\"a\":1") < a.find("\"b\""), "canonical_args emits keys alphabetically");
}

void test_reasoning_opt_out_and_env() {
    std::printf("[reasoning] opt-out + environment switches\n");
    ReasoningRestoreCache cache(small_config(32));
    json turn1 = json::array({user_msg("hello")});
    cache.record_turn(turn1, "hi there", json::array(), "greeting analysis");

    // preserve_thinking=false: the server counts the opt-out and never restores.
    cache.note_opt_out();
    check_eq(static_cast<long long>(cache.counters().disabled), 1, "opt-out counter");

    // A disabled cache restores nothing and records nothing.
    ReasoningRestoreConfig off;
    off.enabled = false;
    ReasoningRestoreCache off_cache(off);
    check(!off_cache.record_turn(turn1, "hi there", json::array(), "reasoning"), "disabled cache records nothing");
    json turn2 = json::array({user_msg("hello"), assistant_msg("hi there"), user_msg("again")});
    check_eq(static_cast<long long>(off_cache.restore_messages(turn2)), 0, "disabled cache restores nothing");

    // Environment switches: NEFON_RESTORE_REASONING=0 disables, the entry count sizes the LRU.
    setenv("NEFON_RESTORE_REASONING", "0", 1);
    const auto env_off = ReasoningRestoreConfig::from_env();
    check(!env_off.enabled, "NEFON_RESTORE_REASONING=0 disables");
    setenv("NEFON_RESTORE_REASONING", "1", 1);
    check(ReasoningRestoreConfig::from_env().enabled, "NEFON_RESTORE_REASONING=1 enables");
    setenv("NEFON_RESTORE_REASONING_ENTRIES", "123", 1);
    check_eq(static_cast<long long>(ReasoningRestoreConfig::from_env().max_entries), 123,
             "NEFON_RESTORE_REASONING_ENTRIES sizes the LRU");
    unsetenv("NEFON_RESTORE_REASONING");
    unsetenv("NEFON_RESTORE_REASONING_ENTRIES");
    check_eq(static_cast<long long>(ReasoningRestoreConfig::from_env().max_entries), 4096,
             "default capacity is 4096 entries");
}

void test_reasoning_lru_bound() {
    std::printf("[reasoning] bounded LRU\n");
    ReasoningRestoreCache cache(small_config(3));

    for (int i = 0; i < 8; ++i) {
        json msgs = json::array({user_msg("conversation " + std::to_string(i))});
        cache.record_turn(msgs, "reply " + std::to_string(i), json::array(),
                          "reasoning " + std::to_string(i));
    }
    check_eq(static_cast<long long>(cache.size()), 3, "LRU never exceeds its capacity");
    check_eq(static_cast<long long>(cache.counters().evicted), 5, "eviction counter");

    // The three newest survive, the oldest were evicted.
    auto restore_one = [&](int i) {
        json msgs = json::array({user_msg("conversation " + std::to_string(i)),
                                 assistant_msg("reply " + std::to_string(i)),
                                 user_msg("next")});
        return cache.restore_messages(msgs);
    };
    check_eq(static_cast<long long>(restore_one(0)), 0, "oldest entry evicted");
    check_eq(static_cast<long long>(restore_one(7)), 1, "newest entry still cached");
    check_eq(static_cast<long long>(restore_one(6)), 1, "second newest entry still cached");
    check_eq(static_cast<long long>(restore_one(5)), 1, "third newest entry still cached");

    // Capacity shrink drops entries immediately.
    cache.set_max_entries(1);
    check_eq(static_cast<long long>(cache.size()), 1, "shrinking capacity evicts down to it");

    // Oversized reasoning is dropped instead of unbounded memory growth.
    ReasoningRestoreConfig cfg = small_config(8);
    cfg.max_entry_bytes = 16;
    ReasoningRestoreCache tiny(cfg);
    json msgs = json::array({user_msg("x")});
    check(!tiny.record_turn(msgs, "y", json::array(), std::string(64, 'z')),
          "oversized reasoning rejected");
    check_eq(static_cast<long long>(tiny.counters().oversized), 1, "oversized counter");
}

void test_reasoning_encoder_contract() {
    std::printf("[reasoning] encoder honours restore + preserve_thinking\n");
    // encode_segments() is tokenizer-free, so a default-constructed tokenizer is enough here.
    static Qwen4Tokenizer tok;
    Qwen4ChatEncoder enc(tok);

    json msgs = json::array({
        user_msg("u1"),
        json{{"role", "assistant"}, {"content", "a1"}, {"reasoning_content", "r1"}},
        user_msg("u2")
    });
    ChatEncodeOptions keep;
    keep.add_generation_prompt = false;
    keep.preserve_thinking = true;
    std::string joined;
    std::vector<int> seg_msg;
    for (const auto& seg : enc.encode_segments(msgs, json::array(), keep, &seg_msg)) joined += seg.text;
    check(joined.find("r1") != std::string::npos, "preserve_thinking=true keeps the reasoning tokens");

    ChatEncodeOptions strip = keep;
    strip.preserve_thinking = false;
    std::string joined_strip;
    for (const auto& seg : enc.encode_segments(msgs, json::array(), strip)) joined_strip += seg.text;
    check(joined_strip.find("r1") == std::string::npos,
          "preserve_thinking=false drops the reasoning (opt-out path)");

    // Segment -> source message mapping is parallel to the segment list and covers every message.
    const auto segs = enc.encode_segments(msgs, json::array(), keep, &seg_msg);
    check(segs.size() == seg_msg.size(), "segment/message mapping is parallel");
    bool in_range = true;
    bool saw_msg2 = false;
    for (int mi : seg_msg) {
        if (mi < -1 || mi >= static_cast<int>(msgs.size())) in_range = false;
        if (mi == 2) saw_msg2 = true;
    }
    check(in_range, "mapped message indices are in range (-1 for synthetic segments)");
    check(saw_msg2, "the final user message produced at least one mapped segment");
}

// ---------------------------------------------------------------------------
// 2. Message-boundary checkpoints
// ---------------------------------------------------------------------------
void test_message_boundary_offsets() {
    std::printf("[boundary] message-boundary checkpoint offsets\n");
    // Prompt of 12,000 tokens: system+tools 2,000, history up to 10,500, final user turn 1,500.
    const int prompt = 12000;
    std::vector<int> ends = {2000, 3000, 4200, 5400, 6600, 8000, 9200, 10500, 12000};
    const int final_user = 8;

    MessageBoundaryPlan plan = plan_message_boundary_checkpoint(prompt, ends, final_user);
    check(plan.record, ">= 8192-token prompt with a short final user turn records a checkpoint");
    check_eq(plan.exact_offset, 10500, "exact boundary is the end of the message before the final user turn");
    check_eq(plan.aligned_offset, 10240, "checkpoint snaps down to the 2,048-token chunk grid");
    check_eq(plan.tail_tokens, 1500, "tail length");
    check(!plan.already_on_grid, "an off-grid boundary needs its own checkpoint");

    // Same prompt, tail too long (3,000 tokens): no extra checkpoint.
    std::vector<int> long_tail = {2000, 3000, 4200, 5400, 6600, 8000, 9200, 9000, 12000};
    check(!plan_message_boundary_checkpoint(prompt, long_tail, 8).record,
          "tail > 2,048 tokens is skipped");

    // Prompt below the 8,192-token floor: skipped regardless of the tail.
    const int small_prompt = 8000;
    std::vector<int> small_ends = {2000, 4000, 6000, 7000, 8000};
    MessageBoundaryPlan small = plan_message_boundary_checkpoint(small_prompt, small_ends, 4);
    check(!small.record, "< 8192-token prompt is skipped");
    check_eq(small.aligned_offset, 0, "skipped plan has no offset");

    // Exactly at the floor: 8192 tokens with a 512-token tail records.
    std::vector<int> at_floor = {2048, 4096, 6144, 7680, 8192};
    MessageBoundaryPlan floor_plan = plan_message_boundary_checkpoint(8192, at_floor, 4);
    check(floor_plan.record, "8192-token prompt triggers");
    check_eq(floor_plan.aligned_offset, 6144, "floor plan offset");

    // Boundary already on the periodic grid: no extra checkpoint is needed.
    std::vector<int> on_grid = {2048, 4096, 6144, 8192, 9000};
    MessageBoundaryPlan grid = plan_message_boundary_checkpoint(9000, on_grid, 4);
    check(grid.already_on_grid, "boundary already on the 2,048-token grid");
    check(!grid.record, "no extra checkpoint when the boundary is already periodic");

    // Degenerate inputs.
    check(!plan_message_boundary_checkpoint(prompt, ends, 0).record, "no preceding message -> skipped");
    check(!plan_message_boundary_checkpoint(prompt, {}, 8).record, "empty offset table -> skipped");
    check(!plan_message_boundary_checkpoint(prompt, ends, 99).record, "out-of-range index -> skipped");
}

void test_message_boundary_env() {
    std::printf("[boundary] NEFON_CACHE_MESSAGE_BOUNDARY is read as a flag\n");
    check(serving_env_flag("NEFON_CACHE_MESSAGE_BOUNDARY", true), "default-on when unset");
    setenv("NEFON_CACHE_MESSAGE_BOUNDARY", "0", 1);
    check(!serving_env_flag("NEFON_CACHE_MESSAGE_BOUNDARY", true), "0 opts out");
    setenv("NEFON_CACHE_MESSAGE_BOUNDARY", "1", 1);
    check(serving_env_flag("NEFON_CACHE_MESSAGE_BOUNDARY", true), "1 keeps it on");
    unsetenv("NEFON_CACHE_MESSAGE_BOUNDARY");
}

// ---------------------------------------------------------------------------
// 3. Anthropic cache_control breakpoints
// ---------------------------------------------------------------------------
void test_cache_control_extraction() {
    std::printf("[cache_control] ephemeral breakpoint extraction\n");
    const json body = json::parse(R"({
      "model": "claude-sonnet-4",
      "system": [
        {"type": "text", "text": "You are a coding agent."},
        {"type": "text", "text": "Project rules apply.", "cache_control": {"type": "ephemeral"}}
      ],
      "messages": [
        {"role": "user", "content": [
          {"type": "text", "text": "Read the file", "cache_control": {"type": "ephemeral"}}
        ]},
        {"role": "assistant", "content": [
          {"type": "text", "text": "Reading."},
          {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a.cpp"},
           "cache_control": {"type": "ephemeral"}}
        ]},
        {"role": "user", "content": [
          {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "int main(){}"}],
           "cache_control": {"type": "ephemeral"}},
          {"type": "text", "text": "Now optimize it"}
        ]}
      ]
    })");

    json o_msgs, o_tools;
    std::vector<int> breaks;
    convert_anthropic_to_openai(body, o_msgs, o_tools, &breaks);

    // Converted layout: [system, user, assistant, tool, user]
    check_eq(static_cast<long long>(o_msgs.size()), 5, "converted message count");
    check(o_msgs[0].value("role", "") == "system", "system message first");
    check(o_msgs[3].value("role", "") == "tool", "tool_result converted to a tool message");
    check_eq(static_cast<long long>(breaks.size()), 4, "four cache_control breakpoints found");
    const std::vector<int> want = {0, 1, 2, 3};
    check(breaks == want, "breakpoints map onto system/user/assistant/tool messages");

    // No cache_control anywhere: nothing is reported.
    json plain = json::parse(R"({"messages":[{"role":"user","content":"hi"}]})");
    json p_msgs, p_tools;
    std::vector<int> p_breaks;
    convert_anthropic_to_openai(plain, p_msgs, p_tools, &p_breaks);
    check(p_breaks.empty(), "no cache_control -> no breakpoints");
    // block_wants_cache tolerates future TTL knobs.
    check(block_wants_cache(json{{"cache_control", json::object()}}), "empty cache_control object counts");
    check(!block_wants_cache(json{{"cache_control", nullptr}}), "null cache_control ignored");
    check(!block_wants_cache(json{{"type", "text"}}), "block without cache_control ignored");

    // Breakpoints resolved to token offsets of the rendered prompt.
    const std::vector<int> message_end = {2100, 4200, 6400, 6500, 8400}; // [system,user,assistant,tool,user]
    const std::vector<int> exact = cache_breakpoint_offsets(message_end, breaks, 8400);
    const std::vector<int> want_exact = {2100, 4200, 6400, 6500};
    check(exact == want_exact, "exact breakpoint token offsets");
    const std::vector<int> aligned = align_cache_breakpoints(message_end, breaks, 8400);
    const std::vector<int> want_aligned = {2048, 4096, 6144};
    check(aligned == want_aligned, "aligned breakpoint offsets snap to the 2,048-token grid and dedup");
    // Duplicates collapse, unknown indices are ignored.
    check(align_cache_breakpoints(message_end, {3, 3, 99, -1}, 8400) == std::vector<int>{6144},
          "duplicate/out-of-range breakpoints collapse");
}

// ---------------------------------------------------------------------------
// 4. Non-evicting warm-up admission
// ---------------------------------------------------------------------------
void test_warmup_guard() {
    std::printf("[warmup] non-evicting admission guard\n");
    // A full pool of protected long sessions (>= 8192 tokens) with no free slots: refuse.
    std::vector<CacheSlotView> kv_protected;
    for (int i = 0; i < 4; ++i) kv_protected.push_back(CacheSlotView{12288, false, false, false});
    std::vector<CacheSlotView> state_protected = {CacheSlotView{12288, false, false, false}};

    WarmupAdmission adm = plan_non_evicting_warmup(0, kv_protected, 0, state_protected, 4096);
    check(!adm.admit, "warm-up refused when it would evict a protected session");
    check(std::string(adm.reason) == "would_evict_protected_kv", "refusal reason names the KV pool");
    check_eq(adm.protected_kv, 4, "protected KV slots counted");
    check_eq(adm.need_kv, 2, "a 4,096-token warm-up needs 2 KV chunks");

    // Same pool but a short (unprotected) entry can be reclaimed: admit.
    std::vector<CacheSlotView> kv_short = {
        CacheSlotView{12288, false, false, false},
        CacheSlotView{2048, false, false, false},
        CacheSlotView{4096, false, true, false} // message-boundary checkpoint
    };
    WarmupAdmission ok = plan_non_evicting_warmup(0, kv_short, 1, state_protected, 4096);
    check(ok.admit, "normal admission when only unprotected entries would go");
    check_eq(ok.evictable_kv, 2, "short + message-boundary entries are evictable");
    check_eq(ok.protected_kv, 1, "the long session stays protected");

    // Pinned and in-capture slots are never evictable, however short.
    std::vector<CacheSlotView> kv_pinned = {CacheSlotView{2048, true, false, false},
                                            CacheSlotView{2048, false, false, true}};
    WarmupAdmission pinned = plan_non_evicting_warmup(0, kv_pinned, 0, {}, 2048);
    check(!pinned.admit, "pinned/in-capture entries never count as evictable");
    check_eq(pinned.evictable_kv, 0, "no evictable slots");

    // Plenty of free space: admit, and a short warm-up needs no state slot.
    WarmupAdmission free_ok = plan_non_evicting_warmup(8, {}, 4, {}, 1024);
    check(free_ok.admit, "free capacity admits a short warm-up");
    check_eq(free_ok.need_state, 0, "sub-chunk warm-up needs no recurrent imprint");
    check_eq(plan_non_evicting_warmup(8, {}, 0, {}, 4096).need_state, 1,
             "chunked warm-up needs one leaf imprint");

    // State-pool exhaustion refuses even with KV space available.
    WarmupAdmission state_full = plan_non_evicting_warmup(8, {}, 0, state_protected, 4096);
    check(!state_full.admit, "state-pool exhaustion refuses the warm-up");
    check(std::string(state_full.reason) == "would_evict_protected_state",
          "refusal reason names the state pool");

    // protect_tokens == 0 disables the protection (every unpinned entry is evictable).
    WarmupAdmission unprotected = plan_non_evicting_warmup(0, kv_protected, 1, {}, 4096, 2048, 0);
    check(unprotected.admit, "protect_tokens=0 disables protection");
    check_eq(unprotected.protected_kv, 0, "no protected slots when protection is off");

    // Eviction preference: message-boundary checkpoints are the preferred victim.
    check(prefers_message_boundary_victim(CacheSlotView{4096, false, true, false}),
          "message-boundary checkpoint preferred as victim");
    check(!prefers_message_boundary_victim(CacheSlotView{4096, true, true, false}),
          "pinned message-boundary checkpoint is not a victim");
}

// ---------------------------------------------------------------------------
// Warm-up request parsing (header + JSON spellings)
// ---------------------------------------------------------------------------
void test_warmup_request_parsing() {
    std::printf("[warmup] request parsing\n");
    check(wants_non_evicting_warmup("non-evicting", json::object()), "header spelling");
    check(wants_non_evicting_warmup("Non_Evicting", json::object()), "header is case/underscore insensitive");
    check(!wants_non_evicting_warmup("", json::object()), "absent header");
    check(wants_non_evicting_warmup("", json::parse(R"({"cache_warmup":"non_evicting"})")), "JSON string form");
    check(wants_non_evicting_warmup("", json::parse(R"({"cache_warmup":true})")), "JSON boolean form");
    check(!wants_non_evicting_warmup("", json::parse(R"({"cache_warmup":false})")), "JSON false opts out");
}

} // namespace

int main() {
    std::printf("== PolyStrata agent-serving & prefix-caching tests ==\n");
    test_reasoning_restore_plain_text();
    test_reasoning_restore_tool_calls_canonical();
    test_reasoning_opt_out_and_env();
    test_reasoning_lru_bound();
    test_reasoning_encoder_contract();
    test_message_boundary_offsets();
    test_message_boundary_env();
    test_cache_control_extraction();
    test_warmup_guard();
    test_warmup_request_parsing();
    if (g_fail == 0) {
        std::printf("== PASS (0 failures) ==\n");
        return 0;
    }
    std::printf("== FAIL (%d failures) ==\n", g_fail);
    return 1;
}
