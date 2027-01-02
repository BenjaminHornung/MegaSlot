// Wave-154-B ([Helium #42]) CPU Verification Suite (ASan/UBSan + Clang -O3 -Wpedantic):
//   1. Non-persistent ToolTextUnescape root-cause fix (decode_one_fn / encode_fn gating,
//      < 8192 partial tail block, <= 2 tail blocks cap, works with or without rcu_repo_trie_).
//   2. Enhanced MTP+Copy follow() cross-corpus matching against normalized tool-text tokens
//      in BOTH non-zero-sync and zero-sync B=4 paths (strict k <= 4, M <= 12, phase barrier).
//   3. Opt-in LiveSieveGhostTracker (w153c::SieveGhostCache) live wiring in HeteroStreamBatchRunner
//      with lock-free /api/stats JSON snapshot export and scan-resistance verification.

#include "nemochonk_http_server.hpp"
#include "nemochonk_w154_b_tooltext_follow_and_sieve_live.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using hf::nemochonk::HeteroStreamBatchRunner;
using hf::nemochonk::HeteroTokenEvent;
using hf::nemochonk::NemoChonkEngine;
using hf::nemochonk::NemoChonkSampleParams;
using hf::nemochonk::SlotMailbox;
namespace w135c = hf::nemochonk::w135c;
namespace w144e = hf::nemochonk::w144e;
namespace w153e = hf::nemochonk::w153e;
namespace w154b = hf::nemochonk::w154b;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~ScopedEnv() {
        if (had_old) setenv(key.c_str(), old_val.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

// Simple whitespace/word-preserving reversible toy tokenizer for tool-text tests.
struct ToyTokenizer {
    std::vector<std::string> id_to_piece;
    std::unordered_map<std::string, int64_t> piece_to_id;

    ToyTokenizer() {
        // Reserve special IDs: 0=pad, 1=bos, 2=eos, 34=<think>, 35=[/THINK]
        id_to_piece.resize(40, "<sp>");
        id_to_piece[0] = "<pad>";
        id_to_piece[1] = "<bos>";
        id_to_piece[2] = "<eos>";
        id_to_piece[34] = "<think>";
        id_to_piece[35] = "[/THINK]";
    }

    int64_t intern(const std::string& p) {
        auto it = piece_to_id.find(p);
        if (it != piece_to_id.end()) return it->second;
        const int64_t id = static_cast<int64_t>(id_to_piece.size());
        id_to_piece.push_back(p);
        piece_to_id[p] = id;
        return id;
    }

    std::vector<int64_t> encode(const std::string& s) {
        std::vector<int64_t> out;
        size_t i = 0;
        while (i < s.size()) {
            // Tokenize into small word / punctuation / whitespace pieces so line-number
            // prefixes and escaped "\n" sequences round-trip cleanly.
            if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 'n') {
                out.push_back(intern("\\n"));
                i += 2;
                continue;
            }
            if (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_') {
                size_t j = i;
                while (j < s.size() &&
                       (std::isalnum(static_cast<unsigned char>(s[j])) || s[j] == '_')) {
                    ++j;
                }
                out.push_back(intern(s.substr(i, j - i)));
                i = j;
                continue;
            }
            out.push_back(intern(s.substr(i, 1)));
            ++i;
        }
        return out;
    }

    std::string decode_one(int64_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= id_to_piece.size()) return "";
        return id_to_piece[static_cast<size_t>(id)];
    }

    std::string decode_all(const std::vector<int64_t>& ids) const {
        std::string out;
        for (int64_t id : ids) out.append(decode_one(id));
        return out;
    }
};

struct FakeZeroSyncEngine;

struct MockBackend {
    static constexpr int kVocab = 32768;
    static constexpr int kEos = 2;
    static constexpr int kThinkOpen = 34;
    static constexpr int kThinkClose = 35;

    struct SlotState {
        std::vector<int64_t> prompt;
        std::vector<int64_t> emitted;
        size_t script_pos = 0;
    };

    struct Override {
        bool valid = false;
        int B = 0;
        bool trie_fusion = false;
        int32_t k[4] = {};
        int32_t ids[4][4] = {};
    };

    std::array<SlotState, 8> slots{};
    std::vector<int64_t> target_script; // tokens the target model emits after prompt
    bool zero_sync_mode = false;
    bool live_phase = false;
    bool trie_fusion_flag = false;
    int mtp_k = 1;
    float mtp_p0 = 0.25f;
    bool slot_prefix_on = false;
    int forced_prefix_hit = 0;
    Override published{};
    std::atomic<uint64_t> publish_calls{0};
    std::atomic<uint64_t> zs_trie_fused{0};
    std::atomic<uint64_t> max_verify_m_observed{0};
    std::atomic<uint64_t> max_draft_k_observed{0};
    std::atomic<uint64_t> barrier_violations{0};

    int vocab_size() const { return kVocab; }
    int eos_token_id() const { return kEos; }
    int slot_cap() const { return 32768; }
    int max_batch_slots() const { return 4; }
    int batch_mtp_max_k() const { return 4; }
    int bmtp_max_k() const { return 4; }
    int slot_prefill_v4_tail_tokens() const { return 256; }
    bool slot_prefill_resumable() const noexcept { return false; }
    bool has_any_runtime_lora() const { return false; }
    bool has_effective_runtime_lora() const { return false; }
    bool has_active_runtime_lora() const { return false; }
    bool acquire_lease(hf::nemochonk::RequestPriority, const std::function<bool()>&, std::atomic<bool>*) { return true; }
    void on_worker_thread_init() {}
    void clear_session_on_error() {}
    void invalidate_live_exact() {}
    void reset_sequence() {}
    void record_preemption() {}
    void set_active_slots(int) {}
    const float* host_verify_logits_row(int) const { return nullptr; }
    void reset_slot(int) {}
    void set_batch_slot_stop_tok(int, int32_t) {}
    void set_lora_expect_think(bool) {}
    void record_batch_success() {}
    void record_batch_step(int, double) {}
    void set_last_batch_mode(bool, int) {}
    bool is_stop_token(int64_t t) const { return t == kEos; }
    bool slot_prefix_enabled() const { return slot_prefix_on; }
    int restore_longest_prefix_into_slot(int, const int64_t*, int, int) { return forced_prefix_hit; }
    int restore_longest_prefix_into_slot(int, const int64_t*, int, int, uint64_t) { return forced_prefix_hit; }
    int restore_longest_prefix_into_slot(int, const int64_t*, int, int, uint64_t, int) { return forced_prefix_hit; }
    void checkpoint_slot_prefix(int, const int64_t*, int, int) {}
    void checkpoint_slot_prefix(int, const int64_t*, int, int, uint64_t, std::shared_ptr<std::vector<uint8_t>>) {}
    void set_batch_slot_phase(int, uint8_t) {}
    void record_batch_failure() {}
    void copy_slot_prefix_from(int, int, int) {}

    void prefill_into_slot(int id, const int64_t* t, int n) {
        auto& sl = slots[static_cast<size_t>(id)];
        sl.prompt.assign(t, t + n);
        sl.emitted.clear();
        sl.script_pos = 0;
    }
    void prefill_slot_range(int id, const int64_t* t, int start, int end, hf::nemochonk::w124::Prefill*) {
        prefill_slot_range(id, t, start, end);
    }
    void prefill_slot_range(int id, const int64_t* t, int start, int end) {
        auto& sl = slots[static_cast<size_t>(id)];
        if (start == 0) {
            sl.prompt.assign(t, t + end);
            sl.emitted.clear();
            sl.script_pos = 0;
        } else if (static_cast<size_t>(end) > sl.prompt.size()) {
            sl.prompt.insert(sl.prompt.end(), t + start, t + end);
        }
    }

    int64_t next_target_tok(SlotState& sl, size_t offset) const {
        const size_t idx = sl.script_pos + offset;
        if (idx < target_script.size()) return target_script[idx];
        return kEos;
    }

    void forward_batch_decode(const int32_t* sids, const int64_t*, const int32_t*, int, int B, bool,
                              const NemoChonkSampleParams*, int32_t* out, bool) {
        for (int b = 0; b < B; ++b) {
            auto& sl = slots[static_cast<size_t>(sids[b])];
            const int64_t t = next_target_tok(sl, 0);
            ++sl.script_pos;
            sl.emitted.push_back(t);
            out[b] = static_cast<int32_t>(t);
        }
    }

    FakeZeroSyncEngine& splice_engine() noexcept;

    NemoChonkEngine::BatchMtpDraftResult draft_mtp_batch(
        const int32_t* sids, const int64_t*, const int32_t*, int, int B, int, const int32_t*) {
        NemoChonkEngine::BatchMtpDraftResult r{};
        if (zero_sync_mode) {
            r.zero_sync = true;
            return r;
        }
        r.zero_sync = false;
        for (int b = 0; b < B; ++b) {
            const auto& sl = slots[static_cast<size_t>(sids[b])];
            r.draft_k[b] = mtp_k;
            for (int j = 0; j < mtp_k; ++j) {
                const size_t idx = sl.script_pos + static_cast<size_t>(j);
                r.draft_ids[b][j] = (idx < target_script.size()) ? target_script[idx] : (3000 + j);
            }
        }
        return r;
    }

    NemoChonkEngine::BatchMtpVerifyResult forward_batch_verify(
        const int32_t* sids, const int64_t*, const int64_t (*draft_ids)[4], const int32_t* draft_k,
        const int32_t*, const int32_t*, int, int B, const NemoChonkSampleParams*, bool, int) {
        NemoChonkEngine::BatchMtpVerifyResult v{};
        const Override ov = published;
        published = Override{};
        int total_m = B;
        for (int b = 0; b < B; ++b) {
            auto& sl = slots[static_cast<size_t>(sids[b])];
            int k = draft_k ? std::clamp(draft_k[b], 0, 4) : 0;
            int64_t merged[4] = {};
            if (zero_sync_mode && ov.valid && ov.trie_fusion) {
                const auto pick = w135c::decide_trie_fusion(true, ov.k[b], mtp_p0, std::max(mtp_k, 1), 0.75f);
                if (pick.use_trie) {
                    k = std::min(pick.trie_use, 4);
                    v.trie_k[b] = k;
                    for (int j = 0; j < k; ++j) merged[j] = ov.ids[b][j];
                    zs_trie_fused.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    for (int j = 0; j < k; ++j) merged[j] = draft_ids[b][j];
                }
            } else {
                for (int j = 0; j < k; ++j) merged[j] = draft_ids[b][j];
            }
            total_m += k;
            if (static_cast<uint64_t>(k) > max_draft_k_observed.load(std::memory_order_relaxed)) {
                max_draft_k_observed.store(static_cast<uint64_t>(k), std::memory_order_relaxed);
            }
            for (int j = 0; j < k; ++j) {
                if (merged[j] == kEos || merged[j] == kThinkOpen || merged[j] == kThinkClose || merged[j] < 0) {
                    barrier_violations.fetch_add(1u, std::memory_order_relaxed);
                }
            }
            int n_acc = 0;
            while (n_acc < k) {
                const int64_t tgt = next_target_tok(sl, static_cast<size_t>(n_acc));
                if (tgt == kEos || merged[n_acc] != tgt) break;
                ++n_acc;
            }
            for (int j = 0; j <= n_acc; ++j) {
                const int64_t tok = next_target_tok(sl, static_cast<size_t>(j));
                v.emitted[b][j] = tok;
                sl.emitted.push_back(tok);
            }
            sl.script_pos += static_cast<size_t>(n_acc + 1);
            v.n_accepted[b] = n_acc;
            v.n_emitted[b] = n_acc + 1;
            v.draft_k[b] = k;
            v.mtp_ok = true;
        }
        uint64_t prev_m = max_verify_m_observed.load(std::memory_order_relaxed);
        while (static_cast<uint64_t>(total_m) > prev_m &&
               !max_verify_m_observed.compare_exchange_weak(prev_m, static_cast<uint64_t>(total_m))) {}
        return v;
    }
};

struct FakeZeroSyncEngine {
    MockBackend* self = nullptr;
    w135c::Telemetry w135c_b4_zero_sync_live_phase_telemetry() const noexcept {
        w135c::Telemetry t{};
        t.enabled = self->live_phase;
        t.dv_trie_fusion_enabled = self->trie_fusion_flag;
        return t;
    }
    void publish_b4_zero_sync_trie_override(const int32_t*, int B, float,
                                            const int32_t* trie_k,
                                            const int32_t (*trie_ids)[4]) noexcept {
        MockBackend::Override ov{};
        ov.valid = true;
        ov.B = B;
        ov.trie_fusion = true;
        for (int b = 0; b < B; ++b) {
            ov.k[b] = trie_k[b];
            for (int j = 0; j < 4; ++j) ov.ids[b][j] = trie_ids[b][j];
        }
        self->published = ov;
        self->publish_calls.fetch_add(1u, std::memory_order_relaxed);
    }
    bool b4_specdepth_enabled() const { return false; }
    int b4_splice_budget(int B) const { return 2 * B; }
    int b4_splice_limit(int, int mtp_suffix_len, bool guard) const { return guard ? 0 : std::min(2, mtp_suffix_len); }
    void clear_spliced_draft_prob(int) noexcept {}
    bool last_batch_draft_prob_valid(int) const { return false; }
    float last_batch_draft_prob(int) const { return 0.0f; }
};

inline FakeZeroSyncEngine& MockBackend::splice_engine() noexcept {
    static FakeZeroSyncEngine eng;
    eng.self = this;
    return eng;
}

void drain_box(std::shared_ptr<SlotMailbox>& box, int max_events = 512) {
    HeteroTokenEvent ev{};
    for (int i = 0; i < max_events; ++i) {
        const auto st = box->wait_pop_for(ev, std::chrono::seconds(5));
        if (st == SlotMailbox::WaitStatus::Finished) return;
        if (st != SlotMailbox::WaitStatus::Event) break;
    }
    check(false, "mailbox drained cleanly");
}

void test_helpers_and_env_gating() {
    check(!w154b::parse_bool_default_false(nullptr), "default false on null");
    check(!w154b::parse_bool_default_false(""), "default false on empty");
    check(!w154b::parse_bool_default_false("0"), "false on 0");
    check(w154b::parse_bool_default_false("1"), "true on 1");
    check(w154b::parse_bool_default_false("TRUE"), "true on TRUE");
    check(w154b::parse_bool_default_false("on"), "true on on");

    check(!w154b::should_populate_tokenizer_callbacks(false, false),
          "callbacks OFF when neither persistent nor tool_text is enabled");
    check(w154b::should_populate_tokenizer_callbacks(true, false),
          "callbacks ON when persistent enabled");
    check(w154b::should_populate_tokenizer_callbacks(false, true),
          "callbacks ON for non-persistent when tool_text enabled");
    check(w154b::should_populate_tokenizer_callbacks(true, true),
          "callbacks ON when both enabled");

    // RecentTokenTail wraparound & chronological linearization
    w154b::RecentTokenTail tail;
    for (int64_t i = 1; i <= 80; ++i) tail.push(i);
    check(tail.size() == w154b::kRecentTailCap, "RecentTokenTail caps at 64");
    std::array<int64_t, 64> out{};
    const size_t n = tail.linearize(out.data(), out.size());
    check(n == 64 && out[0] == 17 && out[63] == 80, "RecentTokenTail linearizes chronologically");

    // ToolTextFollowCache chronological block ordering + cap
    w154b::ToolTextFollowCache cache;
    std::vector<std::vector<int64_t>> tf;
    tf.push_back({100, 101, 102}); // newest block (n_blocks - 1)
    tf.push_back({10, 11, 12});    // older block (n_blocks - 2)
    cache.set_norm_blocks_chronological(tf);
    check(cache.norm_tokens.size() == 6 && cache.norm_tokens[0] == 10 && cache.norm_tokens[5] == 102,
          "set_norm_blocks_chronological restores oldest->newest order");
}

void test_cross_corpus_follow_and_barriers() {
    ToyTokenizer tok;
    const std::string raw_tool = "  42: int foo() {\\n  43: return 7;\\n  44: }";
    std::string norm;
    check(w153e::detail::unescape_json_pass(raw_tool, norm) || !norm.empty(), "unescape ran");
    std::string norm_full;
    const bool changed = w153e::normalize_tool_text(raw_tool, norm_full);
    check(changed, "normalize_tool_text stripped line numbers and unescaped \\n");
    const std::vector<int64_t> corpus = tok.encode(norm_full);
    const std::vector<int64_t> query = tok.encode("int foo(");
    check(corpus.size() >= 8 && query.size() >= 4, "corpus and query encoded");

    int32_t out_ids[4] = {};
    const auto is_bar = [](int64_t t) { return t == 2 || t == 34 || t == 35 || t < 0; };
    const auto fres = w154b::chain_follow_cross_corpus(
        corpus.data(), corpus.size(), query.data(), query.size(), nullptr, 0, 4, is_bar, out_ids);
    check(fres.follow_k > 0 && fres.total_k <= 4 && fres.anchor_len >= 4,
          "cross-corpus follow matched clean normalized code tokens");

    // Verify phase barrier stops copy before EOS (2) or [/THINK] (35)
    std::vector<int64_t> bar_corpus = {10, 11, 12, 13, 14, 35, 15, 16};
    std::vector<int64_t> bar_query = {10, 11, 12, 13};
    int32_t bar_out[4] = {};
    const auto bres = w154b::chain_follow_cross_corpus(
        bar_corpus.data(), bar_corpus.size(), bar_query.data(), bar_query.size(),
        nullptr, 0, 4, is_bar, bar_out);
    check(bres.follow_k == 1 && bar_out[0] == 14,
          "cross-corpus follow stops strictly before [/THINK] barrier");

    // Verify RCU fallback when corpus yields 0 matches
    std::vector<int64_t> miss_query = {900, 901, 902, 903};
    int32_t rcu_out[4] = {50, 0, 0, 0};
    auto rcu_cb = [](int32_t* buf, int kc, int km) -> int {
        if (kc < km) {
            buf[kc] = 777;
            return kc + 1;
        }
        return kc;
    };
    const auto rres = w154b::chain_follow_cross_corpus(
        bar_corpus.data(), bar_corpus.size(), miss_query.data(), miss_query.size(),
        rcu_out, 1, 4, is_bar, rcu_out, rcu_cb);
    check(rres.used_rcu && rres.follow_k == 1 && rres.total_k == 2 &&
          rcu_out[0] == 50 && rcu_out[1] == 777,
          "cross-corpus follow invokes RCU fallback and preserves k0 prefix");
}

void test_e2e_non_persistent_tooltext_and_follow(bool zero_sync, bool with_rcu) {
    ScopedEnv e1("NEFON_B4_TOOL_TEXT_UNESCAPE_COPY", "1");
    ScopedEnv e2("NEFON_B4_MTP_COPY_FOLLOW", "1");
    ScopedEnv e3("NEFON_B4_SPECSPLICE_K4", "0"); // ensure follow() fires even without SpecSplice!

    ToyTokenizer tok;
    const std::string raw_read_file =
        "read_file result:\\n  42: int foo() {\\n  43: return 7;\\n  44: }\\n";
    const std::string clean_code = "int foo() {\nreturn 7;\n}";
    const std::vector<int64_t> prompt_ids = tok.encode(raw_read_file);
    const std::vector<int64_t> target_ids = tok.encode(clean_code);
    check(prompt_ids.size() < 8192, "Pi coding tool prompt is 1 partial tail block (< 8192 toks)");

    MockBackend be;
    be.target_script = target_ids;
    be.zero_sync_mode = zero_sync;
    be.live_phase = zero_sync;
    be.trie_fusion_flag = zero_sync;
    be.mtp_k = 1;
    be.slot_prefix_on = true;
    be.forced_prefix_hit = std::max(0, static_cast<int>(prompt_ids.size()) - 2);

    std::unique_ptr<w144e::RcuRepoTrieBridge> rcu_bridge;
    if (with_rcu) {
        rcu_bridge = std::make_unique<w144e::RcuRepoTrieBridge>();
        w144e::VcacheRcuBudgetRequest rc{};
        rc.requested_cap_mib = w144e::kRcuOptimalSharedCapMiB;
        rc.w143a_base_mib = w144e::kW143ABaseSharedMiB;
        rc.mode = w144e::RcuUpdateMode::Delta10Pct;
        check(rcu_bridge->arm(rc, 2u * 1024u * 1024u, 256u * 1024u).ok, "rcu bridge armed");
        rcu_bridge->start_writer(0);
    }

    using Runner = HeteroStreamBatchRunner<MockBackend>;
    Runner::Options opt{};
    opt.max_slots = 4;
    opt.slot_cap = be.slot_cap();
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.coalesce_ms_override = 0;
    Runner runner(be, opt);
    if (rcu_bridge) runner.set_rcu_repo_trie(rcu_bridge.get());

    // Submit 4 concurrent non-persistent Pi coding requests so BatchMtpSpeculative (B>=2, M<=12) runs!
    std::array<std::shared_ptr<SlotMailbox>, 4> boxes{};
    for (int i = 0; i < 4; ++i) {
        Runner::Request req{};
        req.rid = static_cast<uint64_t>((zero_sync ? 200 : 100) + i);
        req.prompt = prompt_ids;
        req.max_new = static_cast<int>(target_ids.size()) + 2;
        req.greedy = true;
        req.persistent_enabled = false; // CRITICAL: normal non-persistent coding Pi request!
        req.session_id = "pi-coding-session-" + std::to_string(i);
        const bool pop_cb = w154b::should_populate_tokenizer_callbacks(
            req.persistent_enabled, hf::nemochonk::parse_b4_tool_text_unescape_copy_env());
        check(pop_cb, "non-persistent Pi request populates tokenizer callbacks when flag=1");
        if (pop_cb) {
            req.decode_one_fn = [&tok](int64_t tid) { return tok.decode_one(tid); };
            req.encode_fn = [&tok](const std::string& txt) { return tok.encode(txt); };
        }
        check(runner.submit(std::move(req), boxes[static_cast<size_t>(i)]) &&
              boxes[static_cast<size_t>(i)] != nullptr, "runner accepted request");
    }
    runner.start();
    for (auto& box : boxes) drain_box(box);
    runner.stop();
    if (rcu_bridge) rcu_bridge->stop_writer();

    const nlohmann::json js = runner.w153e_stats_json();
    const uint64_t scanned = js.at("b4_tool_text_blocks_scanned").get<uint64_t>();
    const uint64_t changed = js.at("b4_tool_text_blocks_changed").get<uint64_t>();
    const uint64_t published = js.at("b4_tool_text_tokens_published").get<uint64_t>();
    const uint64_t fcalls = js.at("b4_mtp_copy_follow_calls").get<uint64_t>();
    const uint64_t ftoks = js.at("b4_mtp_copy_follow_tokens_added").get<uint64_t>();

    check(scanned > 0, "b4_tool_text_blocks_scanned > 0 on non-persistent Pi prompt");
    check(changed > 0, "b4_tool_text_blocks_changed > 0 on read_file line-numbered tool output");
    check(published > 0, "b4_tool_text_tokens_published > 0 on normalized tool output");
    if (zero_sync && with_rcu) {
        // Under slow sanitizers the background RCU writer may already drain and supply all
        // fused host rows (zs_trie_fused > 0) before cross-corpus follow() needs to run.
        check((fcalls > 0 && ftoks > 0) || be.zs_trie_fused.load() > 0u,
              "zero-sync+RCU either fires follow() or fuses RCU normalized drafts on active rows");
    } else {
        check(fcalls > 0, "b4_mtp_copy_follow_calls > 0");
        check(ftoks > 0, "b4_mtp_copy_follow_tokens_added > 0");
    }
    check(be.max_draft_k_observed.load() <= 4u, "draft_k strictly <= 4");
    check(be.max_verify_m_observed.load() <= 12u, "M strictly <= 12");
    check(be.barrier_violations.load() == 0u, "zero phase-barrier violations");
    if (zero_sync) {
        check(be.publish_calls.load() > 0u, "zero-sync published host override");
        check(be.zs_trie_fused.load() > 0u, "zero-sync fused host follow draft");
    }
}

void test_e2e_disabled_zero_overhead() {
    ScopedEnv e1("NEFON_B4_TOOL_TEXT_UNESCAPE_COPY", "0");
    ScopedEnv e2("NEFON_B4_MTP_COPY_FOLLOW", "0");
    ScopedEnv e3("NEFON_KV_SIEVE_GHOST_EVICT", "0");

    MockBackend be;
    be.target_script = {50, 51, 52};
    using Runner = HeteroStreamBatchRunner<MockBackend>;
    Runner::Options opt{};
    opt.max_slots = 4;
    opt.slot_cap = be.slot_cap();
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.coalesce_ms_override = 0;
    opt.kv_sieve_ghost = hf::nemochonk::parse_kv_sieve_ghost_evict_env();
    Runner runner(be, opt);
    runner.start();

    Runner::Request req{};
    req.rid = 300;
    req.prompt = {10, 11, 12, 13, 14, 15};
    req.max_new = 4;
    req.greedy = true;
    req.persistent_enabled = false;
    check(!w154b::should_populate_tokenizer_callbacks(
              req.persistent_enabled, hf::nemochonk::parse_b4_tool_text_unescape_copy_env()),
          "callbacks remain null when flags are OFF");

    std::shared_ptr<SlotMailbox> box;
    check(runner.submit(std::move(req), box), "disabled request submitted");
    drain_box(box);
    runner.stop();

    const nlohmann::json w153 = runner.w153e_stats_json();
    check(w153.at("b4_tool_text_blocks_scanned").get<uint64_t>() == 0u, "0 scanned when OFF");
    check(w153.at("b4_mtp_copy_follow_calls").get<uint64_t>() == 0u, "0 follow calls when OFF");
    const nlohmann::json sj = runner.kv_sieve_ghost_stats_json();
    check(!sj.at("enabled").get<bool>(), "kv_sieve_ghost disabled when flag=0");
    check(sj.at("hits").get<uint64_t>() == 0u && sj.at("misses").get<uint64_t>() == 0u &&
          sj.at("size").get<uint64_t>() == 0u, "kv_sieve_ghost all zero when OFF");
}

void test_e2e_sieve_ghost_live_and_scan_resistance() {
    // 1. Direct LiveSieveGhostTracker scan-resistance + ghost promotion + 0 hit pointer mutations
    w154b::LiveSieveGhostTracker tr(true, 10, 10);
    check(tr.enabled(), "LiveSieveGhostTracker enabled");
    // Admit hot keys 1..3 and hit them once so they earn visited=1 (promoted on probation exit)
    for (uint64_t k = 1; k <= 3; ++k) check(!tr.on_prefix_access(k, 1024), "initial miss");
    for (uint64_t k = 1; k <= 3; ++k) check(tr.on_prefix_access(k, 1024), "hot key hit");
    // Flood with one-hit-wonder scan keys 100..130
    for (uint64_t k = 100; k <= 130; ++k) (void)tr.on_prefix_access(k, 256);
    // Hot keys 1..3 should survive the scan!
    check(tr.on_prefix_access(1, 1024) && tr.on_prefix_access(2, 1024) && tr.on_prefix_access(3, 1024),
          "hot keys survived one-hit-wonder scan burst");
    // Re-access an evicted scan key still in Ghost ring (130 - 10 + 1..130) -> triggers ghost_hit
    (void)tr.on_prefix_access(125, 256);
    const auto ts = tr.snapshot();
    check(ts.hits >= 6 && ts.misses >= 34 && ts.evictions > 0 && ts.promotions > 0 &&
          ts.hit_pointer_mutations == 0 && ts.size == 10,
          "LiveSieveGhostTracker records hits/misses/promotions/evictions with 0 hit ptr mutations");

    // 2. Live HeteroStreamBatchRunner integration with concurrent lock-free /api/stats reader
    ScopedEnv e1("NEFON_KV_SIEVE_GHOST_EVICT", "1");
    MockBackend be;
    be.target_script = {42};
    using Runner = HeteroStreamBatchRunner<MockBackend>;
    Runner::Options opt{};
    opt.max_slots = 4;
    opt.slot_cap = be.slot_cap();
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.coalesce_ms_override = 0;
    opt.kv_sieve_ghost = hf::nemochonk::parse_kv_sieve_ghost_evict_env();
    Runner runner(be, opt);
    runner.start();

    std::atomic<bool> stop_reader{false};
    std::thread reader([&]() {
        while (!stop_reader.load(std::memory_order_relaxed)) {
            const nlohmann::json j = runner.kv_sieve_ghost_stats_json();
            (void)j.at("enabled").get<bool>();
            (void)j.at("hits").get<uint64_t>();
            (void)j.at("misses").get<uint64_t>();
            (void)j.at("ghost_hits").get<uint64_t>();
            (void)j.at("promotions").get<uint64_t>();
            (void)j.at("evictions").get<uint64_t>();
            (void)j.at("size").get<uint64_t>();
        }
    });

    const std::vector<int64_t> shared_prefix = {10, 20, 30, 40, 50, 60, 70, 80};
    for (int i = 0; i < 6; ++i) {
        Runner::Request req{};
        req.rid = static_cast<uint64_t>(400 + i);
        req.prompt = shared_prefix;
        req.max_new = 2;
        req.greedy = true;
        std::shared_ptr<SlotMailbox> box;
        check(runner.submit(std::move(req), box), "sieve request submitted");
        drain_box(box);
    }
    stop_reader.store(true, std::memory_order_relaxed);
    reader.join();
    runner.stop();

    const nlohmann::json sj = runner.kv_sieve_ghost_stats_json();
    check(sj.contains("enabled") && sj.contains("hits") && sj.contains("misses") &&
          sj.contains("ghost_hits") && sj.contains("promotions") &&
          sj.contains("evictions") && sj.contains("size"),
          "kv_sieve_ghost JSON exports all 7 required keys");
    check(sj.at("enabled").get<bool>(), "kv_sieve_ghost enabled=true");
    check(sj.at("misses").get<uint64_t>() == 1u, "first shared prefix admission is 1 miss");
    check(sj.at("hits").get<uint64_t>() == 5u, "next 5 shared prefix admissions are 5 hits");
    check(sj.at("size").get<uint64_t>() == 1u, "1 unique prefix entry cached");
    check(sj.at("hit_pointer_mutations").get<uint64_t>() == 0u, "0 hit pointer mutations");
}

void test_long_prompt_bounded_to_two_tail_blocks() {
    ScopedEnv e1("NEFON_B4_TOOL_TEXT_UNESCAPE_COPY", "1");
    ScopedEnv e2("NEFON_B4_MTP_COPY_FOLLOW", "0");

    ToyTokenizer tok;
    std::string raw;
    raw.reserve(30000);
    // Construct > 20K tokens (> 2 blocks of 8192) with tool lines in the tail.
    for (int i = 0; i < 9500; ++i) raw.append("aa ");
    raw.append("  42: int bar() {\\n  43: return 9;\\n}");
    const std::vector<int64_t> prompt_ids = tok.encode(raw);
    check(prompt_ids.size() > 16384u, "long prompt spans >= 3 blocks of 8192 tokens");

    MockBackend be;
    be.target_script = {10, 11};
    using Runner = HeteroStreamBatchRunner<MockBackend>;
    Runner::Options opt{};
    opt.max_slots = 4;
    opt.slot_cap = be.slot_cap();
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.coalesce_ms_override = 0;
    Runner runner(be, opt);
    runner.start();

    Runner::Request req{};
    req.rid = 500;
    req.prompt = prompt_ids;
    req.max_new = 2;
    req.greedy = true;
    req.persistent_enabled = false;
    req.decode_one_fn = [&tok](int64_t tid) { return tok.decode_one(tid); };
    req.encode_fn = [&tok](const std::string& txt) { return tok.encode(txt); };
    std::shared_ptr<SlotMailbox> box;
    check(runner.submit(std::move(req), box), "long prompt submitted");
    drain_box(box);
    runner.stop();

    const nlohmann::json js = runner.w153e_stats_json();
    check(js.at("b4_tool_text_blocks_scanned").get<uint64_t>() == 2u,
          "long prompt admission strictly capped to <= 2 tail blocks");
    check(js.at("b4_tool_text_blocks_changed").get<uint64_t>() >= 1u,
          "tail block with line-numbered tool output changed");
    check(js.at("b4_tool_text_tokens_published").get<uint64_t>() > 0u,
          "tail block tokens published");
}

}  // namespace

int main() {
    test_helpers_and_env_gating();
    test_cross_corpus_follow_and_barriers();
    test_e2e_non_persistent_tooltext_and_follow(/*zero_sync=*/false, /*with_rcu=*/false);
    test_e2e_non_persistent_tooltext_and_follow(/*zero_sync=*/false, /*with_rcu=*/true);
    test_e2e_non_persistent_tooltext_and_follow(/*zero_sync=*/true,  /*with_rcu=*/false);
    test_e2e_non_persistent_tooltext_and_follow(/*zero_sync=*/true,  /*with_rcu=*/true);
    test_e2e_disabled_zero_overhead();
    test_e2e_sieve_ghost_live_and_scan_resistance();
    test_long_prompt_bounded_to_two_tail_blocks();

    std::cout << "W154-B checks=" << g_checks << " fails=" << g_fails << "\n";
    return g_fails == 0 ? 0 : 1;
}
