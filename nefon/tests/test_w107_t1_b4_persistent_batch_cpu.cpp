// ============================================================================
// Wave-107 Track 1 — CPU ASan+UBSan unit test for B=4 persistent batching
//
// Zero GPU dependency. Tests:
//   1. settings_registry.hpp: NEFON_B4_PERSISTENT_BATCH registered Bool default "0",
//      unique across entire registry.
//   2. Admission policy: evaluate_studio_unlock_admission,
//      hetero_studio_reject_reason, parse_b4_persistent_batch_env, and
//      b4_persistent_batch_gate_active triple-gate (NEFON_HETERO_STUDIO_BATCH +
//      NEFON_B4_STUDIO_TURBO + NEFON_B4_PERSISTENT_BATCH).
//   3. Simulated 4-slot concurrent HeteroStreamBatchRunner batch:
//      - Slot 0: persistent + tools -> emits [/THINK] followed by prose (NOT
//        [TOOL_CALLS]) -> transactional snapshot + B=1 peek + rollback -> injects
//        verify cue via append_tokens_to_slot -> emits [VERIFIED] + [/THINK] ->
//        finishes cleanly with ZERO cross-slot leak and KV_IDs == Prompt + Emitted!
//      - Slot 1: persistent + tools -> emits [/THINK] followed by [TOOL_CALLS]
//        (and a second sub-test for [/THINK] + '\n' + [TOOL_CALLS]) -> commits
//        in-place (0 rollbacks, 0 cue injection, tool_peek_bypasses == 1)!
//      - Slot 2: effort=max (non-persistent) -> runs concurrently with
//        batch_slot_v4_skip == false, untouched KV/tokens during slot 0/1 peeks
//        and cue appends!
//      - Slot 3: effort=none (non-persistent) -> runs concurrently with
//        batch_slot_v4_skip == true, untouched KV/tokens during slot 0/1 peeks
//        and cue appends!
//   4. Per-slot deadline & anti-loop bounds fire strictly on the offending slot
//      while sibling persistent slot continues unaffected.
//   5. Per-slot clock reminder injection via append_tokens_to_slot preserves
//      exact KV_IDs == Prompt + Emitted across sibling slots.
//   6. Backend lacking snapshot/restore fails closed cleanly to cue injection
//      (zero crash, zero corruption).
//   7. Fixed-pass persistent_verify_passes=1 + greedy user-bias honored on peek
//      + slot-level persistent_v4_skip stays strictly false even if effort=="none"
//      label is accidentally supplied alongside persistent_mode=true.
// ============================================================================

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "nemochonk_batch_unlock_policy.hpp"
#include "nemochonk_http_server.hpp"
#include "settings_registry.hpp"

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

using Clock = std::chrono::steady_clock;

// Token IDs for mock vocabulary (vocab = 64).
constexpr int32_t kTokBos       = 1;
constexpr int32_t kTokEos       = 2;
constexpr int32_t kTokThinkOpen = 34;
constexpr int32_t kTokThinkClose= 35;
constexpr int32_t kTokToolCalls = 36;
constexpr int32_t kTokNewline   = 37;
constexpr int32_t kTokSpace     = 38;
constexpr int32_t kTokVerified  = 39; // decodes to " [VERIFIED]"
constexpr int32_t kTokCue0      = 40;
constexpr int32_t kTokCue1      = 41;
constexpr int32_t kTokCue2      = 42;
constexpr int32_t kTokCue3      = 43;
constexpr int32_t kTokClock0    = 44;
constexpr int32_t kTokClock1    = 45;
constexpr int32_t kTokProse     = 50;
constexpr int32_t kTokA0        = 20;
constexpr int32_t kTokA1        = 21;
constexpr int32_t kTokA2        = 22;
constexpr int32_t kTokA3        = 23;
constexpr int32_t kTokLoop        = 55;
constexpr int32_t kTokB2        = 56;
constexpr int32_t kTokB3        = 57;
constexpr int32_t kTokThinkNl   = 58; // decodes to "ok\n"

std::string mock_decode_one(int64_t tid) {
    switch (tid) {
        case kTokThinkOpen:  return "[THINK]";
        case kTokThinkClose: return "[/THINK]";
        case kTokToolCalls:  return "[TOOL_CALLS]";
        case kTokNewline:    return "\n";
        case kTokSpace:      return " ";
        case kTokVerified:   return " [VERIFIED]";
        case kTokCue0:       return "Wait";
        case kTokCue1:       return " verify";
        case kTokCue2:       return " carefully";
        case kTokCue3:       return ".";
        case kTokClock0:     return "[Clock:";
        case kTokClock1:     return "tick]\n";
        case kTokProse:      return "Final";
        case kTokThinkNl:    return "step\n";
        case kTokLoop:       return " repeat";
        default:             return "t" + std::to_string(tid);
    }
}

std::vector<int64_t> mock_encode(const std::string&) {
    return {kTokClock0, kTokClock1};
}

struct MockSlotState {
    std::vector<int64_t> kv_tokens;
    int64_t gdp_hash = 0; // deterministic state digest evolving with every fed token
    uint8_t phase = 0;
    bool decensor_think = false;
    bool v4_skip = false;
    int step_idx = 0;
    int tag = 0;
    bool saw_cue = false;
    bool saw_clock = false;
    std::vector<int64_t> pre_cue_script;
    std::vector<int64_t> post_cue_script;
    int post_cue_idx = 0;
    int pre_cue_idx = 0;
    bool repeat_loop_after_start = false;
    int64_t peek_seq[2] = {kTokProse, kTokProse};
    bool peek_script_armed = false;
    int peek_calls = 0;
    bool last_peek_saw_sp = false;
    float last_peek_bias_seen = 0.0f;
};

struct MockSnap {
    bool active = false;
    int slot = -1;
    int pos = 0;
    int64_t gdp_hash = 0;
    uint8_t phase = 0;
    bool decensor_think = false;
    bool v4_skip = false;
    int step_idx = 0;
    int pre_cue_idx = 0;
    int post_cue_idx = 0;
    int peek_calls = 0;
    bool saw_cue = false;
    bool saw_clock = false;
};

struct MockLease {};

struct MockBackend {
    using BatchSlotToolPeekSnap = MockSnap;

    mutable std::mutex mtx;
    MockSlotState slots[4]{};
    int max_b_observed = 0;
    int active_slots = 0;
    int append_calls[4]{};
    int snapshot_calls[4]{};
    int restore_calls[4]{};
    int discard_calls[4]{};
    int b1_peek_calls[4]{};
    int batch_failures = 0;
    bool allow_snapshot = true;
    std::unordered_map<int, std::function<void(MockSlotState&)>> configure_by_tag;

    int slot_cap() const noexcept { return 4096; }
    int vocab_size() const noexcept { return 64; }
    bool has_any_runtime_lora() const noexcept { return false; }
    bool has_effective_runtime_lora() const noexcept { return false; }
    bool matches_lora_stack(std::string_view) const noexcept { return true; }
    int batch_mtp_max_k() const noexcept { return 3; }
    bool is_stop_token(int64_t tok) const noexcept { return tok == kTokEos; }

    void on_worker_thread_init() noexcept {}
    void set_active_slots(int n) noexcept { std::lock_guard<std::mutex> lk(mtx); active_slots = n; }
    void set_lora_expect_think(bool) noexcept {}
    void set_batch_slot_phase(int slot, uint8_t ph) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (slot >= 0 && slot < 4) slots[slot].phase = ph;
    }
    void set_batch_slot_decensor_think(int slot, bool v) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (slot >= 0 && slot < 4) slots[slot].decensor_think = v;
    }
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
        if (B > max_b_observed) max_b_observed = B;
    }
    void invalidate_live_exact() noexcept {}
    void reset_sequence() noexcept {}
    void reset_slot(int) noexcept {}
    void clear_session_on_error() noexcept {}
    std::unique_ptr<MockLease> acquire_lease(hf::nemochonk::RequestPriority,
                                             const std::function<bool()>&,
                                             std::atomic<bool>*) {
        return std::make_unique<MockLease>();
    }
    const float* host_verify_logits_row(int) const noexcept { return nullptr; }

    static int64_t mix_gdp(int64_t h, int64_t tok) noexcept {
        return static_cast<int64_t>(
            (static_cast<uint64_t>(h) * 1315423911ULL) ^ (static_cast<uint64_t>(tok) + 0x9e3779b9ULL));
    }

    void prefill_into_slot(int slot, const int64_t* tokens, int count) {
        std::lock_guard<std::mutex> lk(mtx);
        auto& st = slots[slot];
        st = MockSlotState{};
        st.kv_tokens.assign(tokens, tokens + count);
        st.gdp_hash = 17 + slot;
        for (int i = 0; i < count; ++i) st.gdp_hash = mix_gdp(st.gdp_hash, tokens[i]);
        if (count >= 2 && tokens[0] == kTokBos) {
            st.tag = static_cast<int>(tokens[1]);
            auto it = configure_by_tag.find(st.tag);
            if (it != configure_by_tag.end()) it->second(st);
        }
    }

    void append_tokens_to_slot(int slot, int start_pos, const int64_t* tokens, int count) {
        std::lock_guard<std::mutex> lk(mtx);
        auto& st = slots[slot];
        // Truncate any speculative peek tail past start_pos (matches GPU KV overwrite semantics).
        if (static_cast<int>(st.kv_tokens.size()) > start_pos) {
            st.kv_tokens.resize(static_cast<size_t>(start_pos));
        }
        assert(static_cast<int>(st.kv_tokens.size()) == start_pos);
        for (int i = 0; i < count; ++i) {
            st.kv_tokens.push_back(tokens[i]);
            st.gdp_hash = mix_gdp(st.gdp_hash, tokens[i]);
            if (tokens[i] == kTokCue0) st.saw_cue = true;
            if (tokens[i] == kTokClock0) st.saw_clock = true;
        }
        ++append_calls[slot];
    }

    bool snapshot_batch_slot_gdp(int slot, int pos, BatchSlotToolPeekSnap& out) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (!allow_snapshot || slot < 0 || slot >= 4) return false;
        const auto& st = slots[slot];
        if (static_cast<int>(st.kv_tokens.size()) != pos) return false;
        out.active = true;
        out.slot = slot;
        out.pos = pos;
        out.gdp_hash = st.gdp_hash;
        out.phase = st.phase;
        out.decensor_think = st.decensor_think;
        out.v4_skip = st.v4_skip;
        out.step_idx = st.step_idx;
        out.pre_cue_idx = st.pre_cue_idx;
        out.post_cue_idx = st.post_cue_idx;
        out.peek_calls = st.peek_calls;
        out.saw_cue = st.saw_cue;
        out.saw_clock = st.saw_clock;
        ++snapshot_calls[slot];
        return true;
    }

    bool restore_batch_slot_gdp(int slot, BatchSlotToolPeekSnap& snap) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (!snap.active || snap.slot != slot || slot < 0 || slot >= 4) return false;
        auto& st = slots[slot];
        // Truncate speculative KV row written during peek back to exact pre-[/THINK] length.
        if (static_cast<int>(st.kv_tokens.size()) > snap.pos) {
            st.kv_tokens.resize(static_cast<size_t>(snap.pos));
        }
        st.gdp_hash = snap.gdp_hash;
        st.phase = snap.phase;
        st.decensor_think = snap.decensor_think;
        st.v4_skip = snap.v4_skip;
        st.step_idx = snap.step_idx;
        st.pre_cue_idx = snap.pre_cue_idx;
        st.post_cue_idx = snap.post_cue_idx;
        st.peek_calls = snap.peek_calls;
        st.saw_cue = snap.saw_cue;
        st.saw_clock = snap.saw_clock;
        snap.active = false;
        ++restore_calls[slot];
        return true;
    }

    void discard_batch_slot_gdp(BatchSlotToolPeekSnap& snap) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (snap.active && snap.slot >= 0 && snap.slot < 4) {
            ++discard_calls[snap.slot];
        }
        snap.active = false;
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
        bool)
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (B > max_b_observed) max_b_observed = B;
        for (int b = 0; b < B; ++b) {
            const int slot = slot_ids[b];
            auto& st = slots[slot];
            // Verify strict per-slot KV position alignment (no cross-slot corruption).
            assert(suffix_lens[b] == static_cast<int32_t>(st.kv_tokens.size()));
            st.kv_tokens.push_back(tokens[b]);
            st.gdp_hash = mix_gdp(st.gdp_hash, tokens[b]);

            if (tokens[b] == kTokCue0 || tokens[b] == kTokCue3) st.saw_cue = true;
            if (tokens[b] == kTokClock0 || tokens[b] == kTokClock1) st.saw_clock = true;

            int64_t next_tok = kTokEos;
            if (st.repeat_loop_after_start) {
                static constexpr int64_t kPat[8] = {
                    kTokLoop, kTokA0, kTokA1, kTokA2, kTokA3, kTokB2, kTokB3, kTokLoop};
                next_tok = kPat[st.step_idx % 8];
            } else if (B == 1 && st.peek_script_armed &&
                           (tokens[b] == kTokThinkClose ||
                            tokens[b] == kTokNewline ||
                            tokens[b] == kTokSpace)) {
                ++b1_peek_calls[slot];
                if (row_sp != nullptr) {
                    st.last_peek_saw_sp = true;
                    for (int i = 0; i < row_sp[b].num_logit_bias; ++i) {
                        if (row_sp[b].logit_bias_ids[i] == kTokToolCalls) {
                            st.last_peek_bias_seen = row_sp[b].logit_bias_vals[i];
                        }
                    }
                }
                const int idx = std::min(1, st.peek_calls++);
                next_tok = st.peek_seq[idx];
            } else if (st.saw_cue && st.post_cue_idx < static_cast<int>(st.post_cue_script.size())) {
                next_tok = st.post_cue_script[static_cast<size_t>(st.post_cue_idx++)];
            } else if (st.pre_cue_idx < static_cast<int>(st.pre_cue_script.size())) {
                next_tok = st.pre_cue_script[static_cast<size_t>(st.pre_cue_idx++)];
            }
            ++st.step_idx;
            out_tokens[b] = static_cast<int32_t>(next_tok);
        }
    }
};

// Verify mock backend does NOT expose batch_mtp_verify (tests pure decode path).
using RunnerT = hf::nemochonk::HeteroStreamBatchRunner<MockBackend>;

std::vector<int64_t> drain_mailbox(const std::shared_ptr<hf::nemochonk::SlotMailbox>& mb,
                                   hf::nemochonk::HeteroFinishInfo& out_fin) {
    std::vector<int64_t> toks;
    hf::nemochonk::HeteroTokenEvent ev;
    for (;;) {
        const auto st = mb->wait_pop_for(ev, std::chrono::milliseconds(50));
        if (st == hf::nemochonk::SlotMailbox::WaitStatus::Event) {
            toks.push_back(ev.token_id);
        } else if (st == hf::nemochonk::SlotMailbox::WaitStatus::Finished ||
                   st == hf::nemochonk::SlotMailbox::WaitStatus::Aborted) {
            break;
        }
    }
    out_fin = mb->finish_info();
    return toks;
}

bool contains_tok(const std::vector<int64_t>& v, int64_t t) {
    for (int64_t x : v) {
        if (x == t) return true;
    }
    return false;
}

int count_tok(const std::vector<int64_t>& v, int64_t t) {
    int c = 0;
    for (int64_t x : v) {
        if (x == t) ++c;
    }
    return c;
}

void test_settings_registry() {
    const auto& specs = hf::settings::registry();
    std::unordered_set<std::string> names;
    bool found = false;
    bool is_bool = false;
    std::string def_val;
    int dup_count = 0;
    for (const auto& sp : specs) {
        if (!names.insert(sp.name).second) ++dup_count;
        if (std::strcmp(sp.name, "NEFON_B4_PERSISTENT_BATCH") == 0) {
            found = true;
            is_bool = (sp.type == hf::settings::Type::Bool);
            def_val = sp.default_value ? sp.default_value : "";
        }
    }
    check(dup_count == 0, "settings_registry: zero duplicate env names");
    check(found, "settings_registry: NEFON_B4_PERSISTENT_BATCH registered");
    check(is_bool, "settings_registry: NEFON_B4_PERSISTENT_BATCH is Bool");
    check(def_val == "0", "settings_registry: NEFON_B4_PERSISTENT_BATCH default is \"0\"");
}

void test_admission_policy() {
    namespace bu = hf::nemochonk::batch_unlock;
    check(!hf::nemochonk::parse_b4_persistent_batch_env(""), "env empty -> false");
    check(!hf::nemochonk::parse_b4_persistent_batch_env("0"), "env 0 -> false");
    check(hf::nemochonk::parse_b4_persistent_batch_env("1"), "env 1 -> true");
    check(hf::nemochonk::parse_b4_persistent_batch_env("TRUE"), "env TRUE -> true");
    check(!hf::nemochonk::b4_persistent_batch_gate_active(false, true, true), "triple gate requires hetero_studio");
    check(!hf::nemochonk::b4_persistent_batch_gate_active(true, false, true), "triple gate requires b4_studio_turbo");
    check(!hf::nemochonk::b4_persistent_batch_gate_active(true, true, false), "triple gate requires b4_persistent_batch");
    check(hf::nemochonk::b4_persistent_batch_gate_active(true, true, true), "triple gate true when all 3 ON");

    bu::BatchAdmissionPolicyInput in{};
    in.prompt_tokens = 64;
    in.max_tokens = 512;
    in.persistent_mode = true;
    in.b4_persistent_batch = false;
    check(std::strcmp(bu::evaluate_studio_unlock_admission(in), "persistent") == 0,
          "policy: persistent_mode rejected when b4_persistent_batch=false");

    in.b4_persistent_batch = true;
    check(std::strcmp(bu::evaluate_studio_unlock_admission(in), "") == 0,
          "policy: persistent_mode admitted when b4_persistent_batch=true");

    // Invalid combinations MUST remain rejected!
    in.has_media = true;
    check(std::strcmp(bu::evaluate_studio_unlock_admission(in), "media") == 0,
          "policy: persistent + media still rejected");
    in.has_media = false;
    in.forced_tool = true;
    check(std::strcmp(bu::evaluate_studio_unlock_admission(in), "forced_tool") == 0,
          "policy: persistent + forced_tool still rejected");
    in.forced_tool = false;
    in.deepconf = true;
    check(std::strcmp(bu::evaluate_studio_unlock_admission(in), "deepconf") == 0,
          "policy: persistent + deepconf still rejected");
    in.deepconf = false;
    in.has_grammar = true;
    in.unlock_enabled = false;
    check(std::strcmp(bu::evaluate_studio_unlock_admission(in), "grammar") == 0,
          "policy: persistent + grammar without unlock still rejected");
    in.has_grammar = false;
    in.clm_residual_active = true;
    check(std::strcmp(bu::evaluate_studio_unlock_admission(in), "clm_residual") == 0,
          "policy: persistent + clm_residual still rejected");
    in.clm_residual_active = false;
    in.has_runtime_lora = true;
    in.unlock_enabled = false;
    check(std::strcmp(bu::evaluate_studio_unlock_admission(in), "runtime_lora") == 0,
          "policy: persistent + runtime_lora without unlock still rejected");

    // Wrapper check (hetero_studio_reject_reason).
    hf::nemochonk::NemoChonkGenParams p{};
    p.max_tokens = 256;
    p.persistent_mode = true;
    check(std::strcmp(hf::nemochonk::hetero_studio_reject_reason(
              p, 64, false, false, false, false, false, true, false, {}, false, {}, false),
              "persistent") == 0,
          "wrapper: persistent rejected when b4_persistent_batch=false");
    check(std::strcmp(hf::nemochonk::hetero_studio_reject_reason(
              p, 64, false, false, false, false, false, true, false, {}, false, {}, true),
              "") == 0,
          "wrapper: persistent admitted when b4_persistent_batch=true");
}

void test_concurrent_b4_persistent_batch() {
    MockBackend be;
    // Tag 10: persistent + tools -> emits [/THINK] -> prose peek -> rollback -> cue inject -> [VERIFIED][/THINK] -> Final EOS.
    be.configure_by_tag[10] = [](MockSlotState& st) {
        st.pre_cue_script = {kTokA0, kTokThinkClose};
        st.peek_script_armed = true;
        st.peek_seq[0] = kTokProse; // NOT [TOOL_CALLS] -> must rollback and inject cue!
        st.peek_seq[1] = kTokProse;
        st.post_cue_script = {kTokVerified, kTokThinkClose, kTokProse, kTokEos};
    };
    // Tag 11: persistent + tools -> emits [/THINK] -> [TOOL_CALLS] direct bypass -> EOS (NO cue!).
    be.configure_by_tag[11] = [](MockSlotState& st) {
        st.pre_cue_script = {kTokA1, kTokThinkClose};
        st.peek_script_armed = true;
        st.peek_seq[0] = kTokToolCalls; // Direct bypass!
        st.post_cue_script = {kTokEos};
    };
    // Tag 12: effort=max (non-persistent).
    be.configure_by_tag[12] = [](MockSlotState& st) {
        st.pre_cue_script = {kTokA2, kTokB2, kTokA2, kTokB2, kTokA2, kTokB2, kTokEos};
    };
    // Tag 13: effort=none (non-persistent, v4_skip=true).
    be.configure_by_tag[13] = [](MockSlotState& st) {
        st.pre_cue_script = {kTokA3, kTokB3, kTokA3, kTokB3, kTokA3, kTokB3, kTokEos};
    };

    RunnerT::Options opt{};
    opt.max_slots = 4;
    opt.slot_cap = 4096;
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.b4_persistent_batch = true;
    opt.coalesce_ms_override = 25;

    RunnerT runner(be, opt);
    runner.start();

    auto make_req = [](uint64_t rid, int64_t tag, bool persistent, bool tools,
                       const char* effort, bool start_in_think) {
        RunnerT::Request r;
        r.rid = rid;
        r.prompt = {kTokBos, tag, kTokA0, kTokA1};
        r.max_new = 512;
        r.greedy = true;
        r.has_tools = tools;
        r.start_in_think = start_in_think;
        r.params.max_tokens = 512;
        r.params.persistent_mode = persistent;
        r.params.priority = hf::nemochonk::RequestPriority::Normal;
        r.effort = effort;
        r.effort_plan.effective_effort = effort;
        r.think_enabled = start_in_think;
        r.think_limit = -1;
        r.think_open_id = kTokThinkOpen;
        r.think_close_id = kTokThinkClose;
        r.tool_calls_id = kTokToolCalls;
        r.think_close_toks = {kTokThinkClose};
        r.early_close_toks = {kTokThinkClose};
        r.decode_one_fn = mock_decode_one;
        r.encode_fn = mock_encode;
        if (persistent) {
            r.persistent_enabled = true;
            r.persistent_continuous = true;
            r.persistent_tools_active = tools;
            r.persistent_tool_peek_enabled = true;
            r.persistent_max_checks = 4;
            r.persistent_max_continuous_nudges = 4;
            r.persistent_max_tool_nudges = 3;
            r.persistent_min_headroom = 64;
            r.persistent_cue_text = "Wait verify carefully.";
            r.persistent_cue_ids = {kTokCue0, kTokCue1, kTokCue2, kTokCue3};
            r.persistent_start_time = Clock::now();
            r.persistent_has_start_time = true;
        }
        return r;
    };

    std::shared_ptr<hf::nemochonk::SlotMailbox> mbs[4];
    check(runner.submit(make_req(100, 10, true,  true,  "persistent", true),  mbs[0]), "submit slot 0");
    check(runner.submit(make_req(101, 11, true,  true,  "persistent", true),  mbs[1]), "submit slot 1");
    check(runner.submit(make_req(102, 12, false, false, "max",        true),  mbs[2]), "submit slot 2");
    check(runner.submit(make_req(103, 13, false, false, "none",       false), mbs[3]), "submit slot 3");

    hf::nemochonk::HeteroFinishInfo fin[4];
    std::vector<int64_t> out[4];
    for (int i = 0; i < 4; ++i) out[i] = drain_mailbox(mbs[i], fin[i]);
    runner.stop();

    check(be.batch_failures == 0, "b4 persistent: zero backend failures");
    check(be.max_b_observed >= 2, "b4 persistent: slots actually batched together (B>=2)");

    // Identify which physical slot handled which tag (scheduler may reorder).
    int phys_by_tag[4] = {-1, -1, -1, -1};
    for (int s = 0; s < 4; ++s) {
        if (be.slots[s].tag >= 10 && be.slots[s].tag <= 13) {
            phys_by_tag[be.slots[s].tag - 10] = s;
        }
    }
    const int p0 = phys_by_tag[0], p1 = phys_by_tag[1], p2 = phys_by_tag[2], p3 = phys_by_tag[3];
    check(p0 >= 0 && p1 >= 0 && p2 >= 0 && p3 >= 0, "b4 persistent: all 4 tags assigned");

    // Slot 0 (tag 10): cue injected after peek rollback, then [VERIFIED][/THINK] + Prose.
    const std::vector<int64_t> exp0 = {
        kTokA0, kTokCue0, kTokCue1, kTokCue2, kTokCue3, kTokVerified, kTokThinkClose, kTokProse};
    check(out[0] == exp0, "slot0: exact token stream with cue inject and no leaked early [/THINK]");
    check(fin[0].persistent_verify_passes_used == 1, "slot0: passes_used == 1");
    check(fin[0].persistent_cues_completed == 1, "slot0: cues_completed == 1");
    check(fin[0].persistent_tool_peek_bypasses == 0, "slot0: tool_peek_bypasses == 0");
    check(fin[0].persistent_stop_reason == "goal_met", "slot0: stop_reason == goal_met");
    check(be.snapshot_calls[p0] == 1 && be.restore_calls[p0] == 1 && be.append_calls[p0] == 1,
          "slot0: snapshot=1, restore=1, append=1");
    check(!be.slots[p0].v4_skip, "slot0 (persistent): v4_skip strictly false");

    // Slot 1 (tag 11): direct [TOOL_CALLS] bypass (0 rollbacks, 0 cues).
    const std::vector<int64_t> exp1 = {kTokA1, kTokThinkClose, kTokToolCalls};
    check(out[1] == exp1, "slot1: exact direct [TOOL_CALLS] bypass stream");
    check(fin[1].persistent_verify_passes_used == 0, "slot1: passes_used == 0");
    check(fin[1].persistent_cues_requested == 0, "slot1: cues_requested unwound to 0");
    check(fin[1].persistent_tool_peek_bypasses == 1, "slot1: tool_peek_bypasses == 1");
    check(fin[1].persistent_stop_reason == "tool_call_bypass", "slot1: stop_reason == tool_call_bypass");
    check(be.snapshot_calls[p1] == 1 && be.restore_calls[p1] == 0 && be.discard_calls[p1] == 1 &&
          be.append_calls[p1] == 0,
          "slot1: commit in-place (snapshot=1, restore=0, discard=1, append=0)");
    check(!be.slots[p1].v4_skip, "slot1 (persistent): v4_skip strictly false");

    // Slot 2 (tag 12, effort=max): zero cue/tool bleed, v4_skip == false.
    const std::vector<int64_t> exp2 = {kTokA2, kTokB2, kTokA2, kTokB2, kTokA2, kTokB2};
    check(out[2] == exp2, "slot2 (max): exact isolated stream");
    check(!contains_tok(out[2], kTokCue0) && !contains_tok(out[2], kTokToolCalls),
          "slot2 (max): zero cross-slot cue/tool leak");
    check(be.append_calls[p2] == 0 && be.snapshot_calls[p2] == 0, "slot2 (max): no peek/append");
    check(!be.slots[p2].v4_skip, "slot2 (max): v4_skip strictly false");

    // Slot 3 (tag 13, effort=none): zero cue/tool bleed, v4_skip == true.
    const std::vector<int64_t> exp3 = {kTokA3, kTokB3, kTokA3, kTokB3, kTokA3, kTokB3};
    check(out[3] == exp3, "slot3 (none): exact isolated stream");
    check(!contains_tok(out[3], kTokCue0) && !contains_tok(out[3], kTokToolCalls),
          "slot3 (none): zero cross-slot cue/tool leak");
    check(be.append_calls[p3] == 0 && be.snapshot_calls[p3] == 0, "slot3 (none): no peek/append");
    check(be.slots[p3].v4_skip, "slot3 (none): v4_skip strictly true");

    // Exact KV_IDs == Prompt + Emitted on ALL 4 slots (note: trailing EOS is fed only after emit, so
    // KV holds [prompt..., out[i][0..n-1]] where the last emitted token was fed to produce EOS!).
    for (int i = 0; i < 4; ++i) {
        const int ps = phys_by_tag[i];
        std::vector<int64_t> expected_kv = {kTokBos, 10 + i, kTokA0, kTokA1};
        expected_kv.insert(expected_kv.end(), out[i].begin(), out[i].end());
        check(be.slots[ps].kv_tokens == expected_kv,
              "all slots: KV_IDs == Prompt + ConfirmedEmittedIDs");
    }
}

void test_ws_tool_peek_bypass_and_bias_honored() {
    MockBackend be;
    // Tag 10: [/THINK] -> '\n' (ASCII ws) -> [TOOL_CALLS] -> commit 2 tokens in-place!
    be.configure_by_tag[10] = [](MockSlotState& st) {
        st.pre_cue_script = {kTokA0, kTokThinkClose};
        st.peek_script_armed = true;
        st.peek_seq[0] = kTokNewline;
        st.peek_seq[1] = kTokToolCalls;
        st.post_cue_script = {kTokEos};
    };

    RunnerT::Options opt{};
    opt.max_slots = 4;
    opt.slot_cap = 4096;
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.b4_persistent_batch = true;
    opt.coalesce_ms_override = 0;

    RunnerT runner(be, opt);
    runner.start();

    RunnerT::Request r;
    r.rid = 200;
    r.prompt = {kTokBos, 10, kTokA0, kTokA1};
    r.max_new = 128;
    r.greedy = true;
    r.has_tools = true;
    r.start_in_think = true;
    r.params.max_tokens = 128;
    r.params.persistent_mode = true;
    r.effort = "none"; // Verify persistent_mode forces v4_skip=false even with stale effort string!
    r.effort_plan.effective_effort = "none";
    r.bias_ids = {kTokToolCalls};
    r.bias_vals = {0.25f}; // custom non-ban bias must still be passed to peek step!
    r.think_enabled = true;
    r.think_limit = -1;
    r.think_open_id = kTokThinkOpen;
    r.think_close_id = kTokThinkClose;
    r.tool_calls_id = kTokToolCalls;
    r.think_close_toks = {kTokThinkClose};
    r.early_close_toks = {kTokThinkClose};
    r.decode_one_fn = mock_decode_one;
    r.persistent_enabled = true;
    r.persistent_continuous = true;
    r.persistent_tools_active = true;
    r.persistent_tool_peek_enabled = true;
    r.persistent_max_checks = 4;
    r.persistent_max_continuous_nudges = 4;
    r.persistent_max_tool_nudges = 3;
    r.persistent_min_headroom = 64;
    r.persistent_cue_text = "Wait verify carefully.";
    r.persistent_cue_ids = {kTokCue0, kTokCue1, kTokCue2, kTokCue3};

    std::shared_ptr<hf::nemochonk::SlotMailbox> mb;
    check(runner.submit(std::move(r), mb), "ws peek: submit");
    hf::nemochonk::HeteroFinishInfo fin;
    const auto out = drain_mailbox(mb, fin);
    runner.stop();

    const std::vector<int64_t> exp = {kTokA0, kTokThinkClose, kTokNewline, kTokToolCalls};
    check(out == exp, "ws peek: exact [/THINK] + \\n + [TOOL_CALLS] stream");
    check(fin.persistent_tool_peek_bypasses == 1, "ws peek: bypass count == 1");
    check(fin.persistent_cues_completed == 0 && fin.persistent_cues_requested == 0,
          "ws peek: zero cue injected and requested unwound");
    check(fin.persistent_stop_reason == "tool_call_bypass", "ws peek: stop_reason");
    check(be.slots[0].last_peek_saw_sp && be.slots[0].last_peek_bias_seen == 0.25f,
          "ws peek: greedy peek still passes SampleParams with user bias");
    check(!be.slots[0].v4_skip, "ws peek: persistent_mode forces batch_slot_v4_skip=false");
    check(be.restore_calls[0] == 0 && be.discard_calls[0] == 1, "ws peek: committed in-place");

    std::vector<int64_t> exp_kv = {kTokBos, 10, kTokA0, kTokA1};
    exp_kv.insert(exp_kv.end(), out.begin(), out.end());
    check(be.slots[0].kv_tokens == exp_kv, "ws peek: exact KV == Prompt + Emitted");
}

void test_per_slot_antiloop_deadline_clock_and_fail_closed() {
    // Part A: Anti-loop fires on slot 0 while slot 1 finishes normally with cue verify.
    {
        MockBackend be;
        be.configure_by_tag[10] = [](MockSlotState& st) {
            st.pre_cue_script = {kTokA0};
            st.repeat_loop_after_start = true; // repeating 8-token (>=4 distinct) cycle triggers ThinkLoopDetector!
            st.post_cue_script = {kTokEos};
        };
        be.configure_by_tag[11] = [](MockSlotState& st) {
            st.pre_cue_script = {kTokA1, kTokThinkClose};
            st.post_cue_script = {kTokVerified, kTokThinkClose, kTokProse, kTokEos};
        };

        RunnerT::Options opt{};
        opt.max_slots = 4;
        opt.slot_cap = 4096;
        opt.studio_mode = true;
        opt.b4_studio_turbo = true;
        opt.b4_persistent_batch = true;
        opt.coalesce_ms_override = 20;

        RunnerT runner(be, opt);
        runner.start();

        auto make_p = [](uint64_t rid, int64_t tag, double timeout_s) {
            RunnerT::Request r;
            r.rid = rid;
            r.prompt = {kTokBos, tag, kTokA0, kTokA1};
            r.max_new = 512;
            r.greedy = true;
            r.start_in_think = true;
            r.params.max_tokens = 512;
            r.params.persistent_mode = true;
            r.effort = "persistent";
            r.effort_plan.effective_effort = "persistent";
            r.think_enabled = true;
            r.think_limit = -1;
            r.think_open_id = kTokThinkOpen;
            r.think_close_id = kTokThinkClose;
            r.think_close_toks = {kTokThinkClose};
            r.early_close_toks = {kTokThinkClose};
            r.decode_one_fn = mock_decode_one;
            r.persistent_enabled = true;
            r.persistent_continuous = true;
            r.persistent_max_checks = 4;
            r.persistent_max_continuous_nudges = 4;
            r.persistent_min_headroom = 64;
            r.persistent_timeout_s = timeout_s;
            r.persistent_cue_text = "Wait verify carefully.";
            r.persistent_cue_ids = {kTokCue0, kTokCue1, kTokCue2, kTokCue3};
            return r;
        };

        std::shared_ptr<hf::nemochonk::SlotMailbox> mb0, mb1;
        check(runner.submit(make_p(300, 10, 0.0), mb0), "antiloop: submit slot 0");
        check(runner.submit(make_p(301, 11, 0.0), mb1), "antiloop: submit slot 1");
        hf::nemochonk::HeteroFinishInfo fin0, fin1;
        const auto out0 = drain_mailbox(mb0, fin0);
        const auto out1 = drain_mailbox(mb1, fin1);
        runner.stop();

        check(fin0.persistent_stop_reason == "anti_loop", "antiloop: slot 0 stopped by anti_loop");
        check(contains_tok(out0, kTokThinkClose) && !contains_tok(out0, kTokCue0),
              "antiloop: slot 0 force-closed without cue inject");
        check(fin1.persistent_cues_completed == 1 && fin1.persistent_stop_reason == "goal_met",
              "antiloop: sibling slot 1 completed cue verify cleanly");
        check(count_tok(out1, kTokCue0) == 1, "antiloop: sibling slot 1 got cue");
    }

    // Part B: Deadline + clock reminder + fail-closed snapshot=false!
    {
        MockBackend be;
        be.allow_snapshot = false; // forces fail-closed cue inject when tool_peek is enabled!
        be.configure_by_tag[10] = [](MockSlotState& st) {
            // Immediate deadline expiry (start_time in the past).
            st.pre_cue_script = {kTokA0, kTokThinkClose, kTokProse, kTokEos};
        };
        be.configure_by_tag[11] = [](MockSlotState& st) {
            // Tool peek snapshot unavailable -> fails closed to cue injection without crashing!
            st.pre_cue_script = {kTokThinkNl, kTokThinkClose};
            st.post_cue_script = {kTokVerified, kTokThinkClose, kTokProse, kTokEos};
        };

        RunnerT::Options opt{};
        opt.max_slots = 4;
        opt.slot_cap = 4096;
        opt.studio_mode = true;
        opt.b4_studio_turbo = true;
        opt.b4_persistent_batch = true;
        opt.coalesce_ms_override = 20;

        RunnerT runner(be, opt);
        runner.start();

        RunnerT::Request r0;
        r0.rid = 400;
        r0.prompt = {kTokBos, 10, kTokA0, kTokA1};
        r0.max_new = 256;
        r0.greedy = true;
        r0.start_in_think = true;
        r0.params.max_tokens = 256;
        r0.params.persistent_mode = true;
        r0.effort = "persistent";
        r0.effort_plan.effective_effort = "persistent";
        r0.think_enabled = true;
        r0.think_limit = -1;
        r0.think_open_id = kTokThinkOpen;
        r0.think_close_id = kTokThinkClose;
        r0.think_close_toks = {kTokThinkClose};
        r0.decode_one_fn = mock_decode_one;
        r0.persistent_enabled = true;
        r0.persistent_continuous = true;
        r0.persistent_max_checks = 4;
        r0.persistent_max_continuous_nudges = 4;
        r0.persistent_min_headroom = 64;
        r0.persistent_timeout_s = 1.0;
        r0.persistent_start_time = Clock::now() - std::chrono::seconds(5);
        r0.persistent_has_start_time = true;
        r0.persistent_cue_text = "Wait verify carefully.";
        r0.persistent_cue_ids = {kTokCue0, kTokCue1, kTokCue2, kTokCue3};

        RunnerT::Request r1;
        r1.rid = 401;
        r1.prompt = {kTokBos, 11, kTokA0, kTokA1};
        r1.max_new = 256;
        r1.greedy = true;
        r1.has_tools = true;
        r1.start_in_think = true;
        r1.params.max_tokens = 256;
        r1.params.persistent_mode = true;
        r1.effort = "persistent";
        r1.effort_plan.effective_effort = "persistent";
        r1.think_enabled = true;
        r1.think_limit = -1;
        r1.think_open_id = kTokThinkOpen;
        r1.think_close_id = kTokThinkClose;
        r1.tool_calls_id = kTokToolCalls;
        r1.think_close_toks = {kTokThinkClose};
        r1.decode_one_fn = mock_decode_one;
        r1.encode_fn = mock_encode;
        r1.persistent_enabled = true;
        r1.persistent_continuous = true;
        r1.persistent_tools_active = true;
        r1.persistent_tool_peek_enabled = true;
        r1.persistent_max_checks = 4;
        r1.persistent_max_continuous_nudges = 4;
        r1.persistent_max_tool_nudges = 3;
        r1.persistent_min_headroom = 64;
        r1.persistent_timeout_s = 120.0;
        r1.persistent_clock_interval_s = 1.0;
        r1.persistent_start_time = Clock::now() - std::chrono::seconds(2);
        r1.persistent_has_start_time = true;
        r1.persistent_cue_text = "Wait verify carefully.";
        r1.persistent_cue_ids = {kTokCue0, kTokCue1, kTokCue2, kTokCue3};

        std::shared_ptr<hf::nemochonk::SlotMailbox> mb0, mb1;
        check(runner.submit(std::move(r0), mb0), "deadline/clock: submit slot 0");
        check(runner.submit(std::move(r1), mb1), "deadline/clock: submit slot 1");
        hf::nemochonk::HeteroFinishInfo fin0, fin1;
        const auto out0 = drain_mailbox(mb0, fin0);
        const auto out1 = drain_mailbox(mb1, fin1);
        runner.stop();

        check(fin0.persistent_stop_reason == "deadline_exceeded" && !contains_tok(out0, kTokCue0),
              "deadline: slot 0 stops with deadline_exceeded and 0 cues");
        check(contains_tok(out1, kTokClock0) && contains_tok(out1, kTokClock1),
              "clock: slot 1 injected periodic clock reminder on newline");
        check(fin1.persistent_cues_completed == 1 && fin1.persistent_stop_reason == "goal_met",
              "fail_closed: slot 1 fell back from unavailable snapshot to cue inject cleanly");
        check(be.batch_failures == 0, "deadline/clock/fail_closed: zero backend failures");

        int p1 = (be.slots[0].tag == 11) ? 0 : 1;
        std::vector<int64_t> exp1_kv = {kTokBos, 11, kTokA0, kTokA1};
        exp1_kv.insert(exp1_kv.end(), out1.begin(), out1.end());
        check(be.slots[p1].kv_tokens == exp1_kv,
              "clock + cue: exact KV_IDs == Prompt + Emitted");
    }
}

void test_fixed_pass_persistent() {
    MockBackend be;
    be.configure_by_tag[10] = [](MockSlotState& st) {
        st.pre_cue_script = {kTokA0, kTokThinkClose};
        // Emit >=16 tokens after cue so inter_nudge_short does not preempt fixed_passes.
        st.post_cue_script = {
            kTokA1, kTokA2, kTokA3, kTokB2, kTokB3, kTokA0, kTokA1, kTokA2,
            kTokA3, kTokB2, kTokB3, kTokA0, kTokA1, kTokA2, kTokA3, kTokB2,
            kTokThinkClose, kTokProse, kTokEos};
    };

    RunnerT::Options opt{};
    opt.max_slots = 4;
    opt.slot_cap = 4096;
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.b4_persistent_batch = true;
    opt.coalesce_ms_override = 0;

    RunnerT runner(be, opt);
    runner.start();

    RunnerT::Request r;
    r.rid = 500;
    r.prompt = {kTokBos, 10, kTokA0, kTokA1};
    r.max_new = 256;
    r.greedy = true;
    r.start_in_think = true;
    r.params.max_tokens = 256;
    r.params.persistent_mode = false;
    r.params.persistent_verify_passes = 1;
    r.think_enabled = true;
    r.think_limit = -1;
    r.think_open_id = kTokThinkOpen;
    r.think_close_id = kTokThinkClose;
    r.think_close_toks = {kTokThinkClose};
    r.persistent_enabled = true;
    r.persistent_continuous = false;
    r.persistent_verify_passes = 1;
    r.persistent_min_headroom = 64;
    r.persistent_cue_text = "Wait verify carefully.";
    r.persistent_cue_ids = {kTokCue0, kTokCue1, kTokCue2, kTokCue3};

    std::shared_ptr<hf::nemochonk::SlotMailbox> mb;
    check(runner.submit(std::move(r), mb), "fixed_pass: submit");
    hf::nemochonk::HeteroFinishInfo fin;
    const auto out = drain_mailbox(mb, fin);
    runner.stop();

    std::vector<int64_t> exp = {kTokA0, kTokCue0, kTokCue1, kTokCue2, kTokCue3};
    const std::vector<int64_t> tail = {
        kTokA1, kTokA2, kTokA3, kTokB2, kTokB3, kTokA0, kTokA1, kTokA2,
        kTokA3, kTokB2, kTokB3, kTokA0, kTokA1, kTokA2, kTokA3, kTokB2,
        kTokThinkClose, kTokProse};
    exp.insert(exp.end(), tail.begin(), tail.end());
    if (out != exp || fin.persistent_stop_reason != "fixed_passes") {
        std::fprintf(stderr, "fixed_pass diag: out_sz=%zu exp_sz=%zu passes=%d stop='%s' cues_c=%llu\nout:",
                     out.size(), exp.size(), fin.persistent_verify_passes_used,
                     fin.persistent_stop_reason.c_str(),
                     static_cast<unsigned long long>(fin.persistent_cues_completed));
        for (int64_t t : out) std::fprintf(stderr, " %lld", static_cast<long long>(t));
        std::fprintf(stderr, "\n");
    }
    check(out == exp, "fixed_pass: exact 1-pass cue inject stream");
    check(fin.persistent_verify_passes_used == 1 && fin.persistent_stop_reason == "fixed_passes",
          "fixed_pass: passes_used==1 and stop_reason==fixed_passes");
    std::vector<int64_t> exp_kv = {kTokBos, 10, kTokA0, kTokA1};
    exp_kv.insert(exp_kv.end(), out.begin(), out.end());
    check(be.slots[0].kv_tokens == exp_kv, "fixed_pass: exact KV_IDs == Prompt + Emitted");
}

} // namespace

int main() {
    test_settings_registry();
    test_admission_policy();
    test_concurrent_b4_persistent_batch();
    test_ws_tool_peek_bypass_and_bias_honored();
    test_per_slot_antiloop_deadline_clock_and_fail_closed();
    test_fixed_pass_persistent();
    std::printf("test_w107_t1_b4_persistent_batch_cpu: checks=%d fails=%d\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
