// Wave-120 Track B: CPU-only ASan+UBSan test (0 % GPU).
//
// Part 1 - W119b-A Pro VII prefix skip vs the HTTP `reset_before_prefill` pre-reset:
//   * decide_http_reset(): flag OFF => always eager (bit-identical); no candidate / mm / AG
//     hybrid / MTP window / < 1 common block => eager; strict or diverging live
//     history with >= 1 shared block => defer. common_prefix_len() is bounded by the history
//     vector length (no OOB read on a history/cur_pos mismatch).
//   * engine_reset_before_prefill() (production helper from nemochonk_http_server.hpp) with a
//     mock engine that mirrors eval_prefill_impl's `!ag_hit` block line for line, on top of the
//     REAL w119b::ResidentPrefix stage/match/finish + same_block: a warm 432K turn whose disk
//     hit (432,384) exceeds the live length (432,306) keeps 432,128 Pro VII rows (hits=1), while
//     the old eager path forces the full re-upload (fallbacks=1, hits=0). Cache miss, reconnect
//     epoch change, KV byte mutation, restore exception, sidecar loss and flag=0 all fail closed
//     to an eager ResetSeq (truncate-to-0 + chain invalidation).
//   * Mock engines without the hook always reset eagerly (requires-expression fallback).
// Part 2 - xtx_phase stage_d2h split: ordinals of the six existing phases are unchanged, the two
//   new phases are appended, names resolve, the timer records them, out-of-range is rejected,
//   and the nested-scope accounting (d2h >= sync_wait + copy) used by the engine holds.
// Part 3 - SIGUSR1 live-deadlock stack dump: real install, real raise(SIGUSR1) on the main thread
//   and a real busy worker thread (100 % user-space spin, registered through
//   ComputeWorkerGuard + LiveTelemetry mirror + Pro7InflightGuard) => records in a temp log with
//   non-empty frame lists, an addr2line hint that resolves to this source file, the worker
//   snapshot line, no crash/deadlock; direct pthread_kill(SIGUSR2); mis-wired registration is
//   rejected; not-installed probes are no-ops; asafe::Buf formatters are overflow-safe.

#include "nemochonk_w119_pro7_prefix_skip.hpp"
#include "nemochonk_w117_c_xtx_phase.hpp"
#include "nemochonk_w120_pro7_prefix_skip_http.hpp"
#include "nemochonk_w120_sigusr1_backtrace.hpp"
#include "nemochonk_http_server.hpp"
#include "settings_registry.hpp"
#include "web_ui.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <pthread.h>
#include <signal.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace w119b = hf::nemochonk::w119b;
namespace w120b = hf::nemochonk::w120b;
namespace w117c = hf::nemochonk::w117c;
namespace w120sig = hf::nemochonk::w120sig;
using hf::Hash128;

static int g_fail = 0;
static int g_pass = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (cond) {                                                                 \
            ++g_pass;                                                               \
        } else {                                                                    \
            ++g_fail;                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
        }                                                                           \
    } while (0)

// Deterministic chain fixture (same shape as test_w119b_a_pro7_prefix_skip_cpu.cpp).
static Hash128 step(Hash128 h, const int64_t* ids, int n) {
    for (int i = 0; i < n; ++i) h.lo = (h.lo ^ uint64_t(ids[i])) * 1099511628211ULL;
    return h;
}
static std::vector<Hash128> chain_of(const Hash128& seed, const std::vector<int64_t>& ids, int n_blocks) {
    std::vector<Hash128> out;
    Hash128 h = seed;
    for (int b = 0; b < n_blocks; ++b) {
        h = step(h, ids.data() + size_t(b) * w119b::ResidentPrefix::block, int(w119b::ResidentPrefix::block));
        out.push_back(h);
    }
    return out;
}

// ============================================================================
// Part 1a: pure decision
// ============================================================================
static void test_decide_http_reset() {
    using enum w120b::HttpResetDecision;
    const auto warm = hf::nemochonk::plan_nemochonk_prefill(432276, 432128, 432400);
    CHECK(!warm.reset_before_prefill && warm.eval_start == 0);
    const auto warm_max = hf::nemochonk::plan_nemochonk_prefill(432605, 432384, 432607);
    CHECK(!warm_max.reset_before_prefill && warm_max.eval_start == 0);
    w120b::HttpResetDeferQuery q;
    q.flag_enabled = true; q.candidate_available = true;
    q.cur_pos = 432306; q.n_tokens = 432444; q.common_toks = 432128;
    CHECK(w120b::decide_http_reset(q) == kDeferToEvalPrefill);
    q.flag_enabled = false;
    CHECK(w120b::decide_http_reset(q) == kEagerReset);            // flag OFF: bit-identical eager
    q.flag_enabled = true; q.candidate_available = false;
    CHECK(w120b::decide_http_reset(q) == kEagerReset);            // nothing staged
    q.candidate_available = true; q.has_mm = true;
    CHECK(w120b::decide_http_reset(q) == kEagerReset);            // multimodal
    q.has_mm = false; q.ag_hybrid_enabled = true;
    CHECK(w120b::decide_http_reset(q) == kEagerReset);
    q.ag_hybrid_enabled = false; q.mtp_window_active = true;
    CHECK(w120b::decide_http_reset(q) == kEagerReset);
    q.mtp_window_active = false; q.common_toks = 255;
    CHECK(w120b::decide_http_reset(q) == kEagerReset);            // < 1 block: preserve can never be true
    q.common_toks = 256;
    CHECK(w120b::decide_http_reset(q) == kDeferToEvalPrefill);
    // Strict live prefix => defer and force longer disk restore.
    q.common_toks = q.cur_pos;
    CHECK(w120b::decide_http_reset(q) == kDeferToEvalPrefill);
    CHECK(w120b::live_is_strict_prefix(10, 20, 10));
    CHECK(!w120b::live_is_strict_prefix(20, 20, 20));   // live == prompt: not a strict prefix
    CHECK(!w120b::live_is_strict_prefix(30, 20, 20));   // live longer than prompt
    q.cur_pos = 300; q.n_tokens = 300; q.common_toks = 300;
    CHECK(w120b::decide_http_reset(q) == kDeferToEvalPrefill); // live == prompt: not a strict prefix
    q.cur_pos = 400; q.n_tokens = 300; q.common_toks = 300;
    CHECK(w120b::decide_http_reset(q) == kDeferToEvalPrefill); // live longer than prompt
    q.cur_pos = 0; q.n_tokens = 20; q.common_toks = 0;
    CHECK(w120b::decide_http_reset(q) == kEagerReset);
    q.cur_pos = 20; q.n_tokens = 0;
    CHECK(w120b::decide_http_reset(q) == kEagerReset);
    static_assert(w120b::decide_http_reset(w120b::HttpResetDeferQuery{}) == w120b::HttpResetDecision::kEagerReset);
    static_assert(w120b::live_is_strict_prefix(1, 2, 1));

    // common_prefix_len: bounded by history size even when cur_pos claims more (no OOB under ASan).
    std::vector<int64_t> hist{1, 2, 3, 4, 5};
    std::vector<int64_t> toks{1, 2, 3, 9, 9, 9};
    CHECK(w120b::common_prefix_len(hist, toks, 5) == 3);
    CHECK(w120b::common_prefix_len(hist, toks, 100) == 3);
    CHECK(w120b::common_prefix_len(hist, toks, 2) == 2);
    CHECK(w120b::common_prefix_len({}, toks, 5) == 0);
    CHECK(w120b::common_prefix_len(hist, {}, 5) == 0);
    std::vector<int64_t> same{1, 2, 3, 4, 5};
    CHECK(w120b::common_prefix_len(hist, same, 5) == 5);

    w120b::HttpResetDeferCounters c;
    c.defers.fetch_add(3); c.fallbacks.fetch_add(2);
    c.reset();
    CHECK(c.defers.load() == 0 && c.fallbacks.load() == 0);
}

// ============================================================================
// Part 1b: mock engine mirroring eval_prefill_impl's `!ag_hit` block on the real ResidentPrefix
// ============================================================================
struct MockEngine {
    static constexpr uint32_t block = w119b::ResidentPrefix::block;
    static constexpr size_t layers = 2;
    static constexpr size_t kv_row = 16, idx_row = 8;
    static constexpr size_t kv = block * kv_row, idx = block * idx_row;
    static constexpr size_t rows_cap = 1u << 20;

    bool flag = false;
    bool connected = true;
    bool has_mm = false;
    bool ag_hybrid = false;
    bool mtp_window = false;
    w119b::ResidentPrefix prefix;
    Hash128 seed{7, 9};
    uint32_t epoch = 5;
    std::vector<int64_t> history;
    int cur_pos = 0;
    std::array<uint32_t, layers> synced{};
    // sidecar accounting
    int reset_seq_calls = 0, truncate_calls = 0;
    uint32_t last_truncate_target = 0xffffffffu;
    uint64_t upload_calls = 0, uploaded_rows = 0;
    // restore state
    bool pending = false;
    uint32_t restore_rows = 0;
    int last_common = 0, last_restored = 0;
    bool http_deferred = false;
    int throw_in_restore = 0;
    w120b::HttpResetDeferCounters defer{};
    // disk cache (blocks the restore can serve)
    std::vector<Hash128> disk_chain;
    std::vector<std::vector<uint8_t>> disk_bufs;
    // host mirror of the sidecar's resident rows (what same_block compares against)
    std::vector<uint8_t> kv_mirror, idx_mirror; // [layer * rows_cap + row]

    // Scatter a serialized block [layer0 kv | layer1 kv | layer0 idx | layer1 idx] into the
    // per-layer strides of the host mirror (same layout as h_dsa_kv_pageable_ / h_dsa_idx_k_pageable_).
    void scatter_block(const std::vector<uint8_t>& buf, size_t b) {
        for (size_t l = 0; l < layers; ++l) {
            std::memcpy(kv_mirror.data() + l * rows_cap * kv_row + b * kv, buf.data() + l * kv, kv);
            std::memcpy(idx_mirror.data() + l * rows_cap * idx_row + b * idx, buf.data() + layers * kv + l * idx, idx);
        }
    }
    void alloc_mirror() {
        kv_mirror.assign(layers * rows_cap * kv_row, 0);
        idx_mirror.assign(layers * rows_cap * idx_row, 0);
    }
    // Serialized block as the disk restore hands it to pro7_check_restore:
    // [layer0 kv | layer1 kv | layer0 idx | layer1 idx]; `salt` mutates the bytes (same tokens).
    static std::vector<uint8_t> serialize_block(const std::vector<int64_t>& ids, size_t tok0, int salt = 0) {
        std::vector<uint8_t> out(layers * (kv + idx), 0);
        for (size_t l = 0; l < layers; ++l) {
            for (size_t r = 0; r < block; ++r) {
                const uint64_t t = uint64_t(ids[tok0 + r]) + 1000ull * l + uint64_t(salt) * 7;
                uint8_t* k = out.data() + l * kv + r * kv_row;
                for (size_t b = 0; b < kv_row; ++b) k[b] = uint8_t((t >> (b % 8)) & 0xff);
                uint8_t* x = out.data() + layers * kv + l * idx + r * idx_row;
                for (size_t b = 0; b < idx_row; ++b) x[b] = uint8_t((t >> ((b + 3) % 8)) & 0xff);
            }
        }
        return out;
    }
    // Simulated turn-1 prefill from zero: ingest tokens, upload full blocks, stage the chain.
    void ingest_from_zero(const std::vector<int64_t>& ids, int gen_tokens) {
        prefix.enabled = flag;
        history = ids;
        for (int i = 0; i < gen_tokens; ++i) history.push_back(int64_t{900000 + i}); // generated answer tokens
        cur_pos = int(history.size());
        synced.fill(static_cast<uint32_t>(cur_pos / int(block)) * block); // rows, like pro7_synced_rows_
        upload_calls += 1; uploaded_rows += synced[0];
        if (flag) prefix.stage(0, epoch, seed, history, /*from_zero=*/true, step);
    }
    // Publish a disk snapshot for `ids` (n_blocks full blocks), optionally with mutated bytes on one block.
    void publish_disk(const std::vector<int64_t>& ids, int n_blocks, int corrupt_block = -1) {
        disk_chain = chain_of(seed, ids, n_blocks);
        disk_bufs.clear();
        for (int b = 0; b < n_blocks; ++b) {
            disk_bufs.push_back(serialize_block(ids, size_t(b) * block, b == corrupt_block ? 3 : 0));
        }
    }

    // --- engine-side query (mirrors NemoChonkEngine::pro7_prefix_skip_defers_http_reset) ---
    bool pro7_prefix_skip_defers_http_reset(const int64_t* tokens, int n_tokens,
                                            const hf::nemochonk::omni::EmbedOverrideTable* mm) noexcept {
        if (!prefix.enabled.load()) return false;
        w120b::HttpResetDeferQuery q;
        q.flag_enabled = true;
        q.candidate_available = prefix.available();
        if (!q.candidate_available || !tokens || n_tokens <= 0 || cur_pos <= 0) return false;
        q.has_mm = has_mm || (mm != nullptr && !mm->empty());
        q.ag_hybrid_enabled = ag_hybrid;
        q.mtp_window_active = mtp_window;
        q.cur_pos = cur_pos;
        q.n_tokens = n_tokens;
        q.common_toks = w120b::common_prefix_len(
            history, std::span<const int64_t>(tokens, static_cast<size_t>(n_tokens)), cur_pos);
        if (w120b::decide_http_reset(q) != w120b::HttpResetDecision::kDeferToEvalPrefill) return false;
        defer.defers.fetch_add(1, std::memory_order_relaxed);
        http_deferred = true;
        return true;
    }
    void reset_sequence() { reset_sequence_impl(false); }
    void reset_sequence_impl(bool preserve) {
        if (!preserve && connected && (synced[0] > 0)) ++reset_seq_calls; // ResetSeq RPC
        if (!preserve) { prefix.invalidate(); synced.fill(0); }
        history.clear(); cur_pos = 0;
    }
    void truncate_if_needed(uint32_t target) {
        bool any_past = false;
        for (auto s : synced) any_past = any_past || (s > target);
        if (!any_past) return;
        if (!pending) prefix.clamp_to(target);
        ++truncate_calls; last_truncate_target = target;
        synced.fill(target);
    }
    // Mirrors pro7_check_restore(): real ResidentPrefix::match + real same_block.
    void check_restore(const std::vector<Hash128>& hashes, const std::vector<std::vector<uint8_t>>& bufs) {
        restore_rows = 0;
        if (!(synced[0] > 0) || synced[0] != synced[1]) return; // solo_prefix_ready
        if (!prefix.available() || !connected) return;
        auto next = bufs.begin();
        restore_rows = prefix.match(0, epoch, synced, uint32_t(last_common), hashes, [&](size_t b) {
            if (next == bufs.end()) return true;
            ++next;
            return b < bufs.size() && w119b::same_block(bufs[b], b, layers,
                kv_mirror.data(), rows_cap * kv_row, kv, idx_mirror.data(), rows_cap * idx_row, idx);
        });
    }
    // Mirrors restore_longest_prefix_impl's tail: check_restore (when pending), copy blocks,
    // upload what the sidecar does not already hold.
    int restore_longest_prefix(const int64_t* tokens, int max_restore_tokens) {
        if (throw_in_restore > 0) { --throw_in_restore; throw std::runtime_error("restore boom"); }
        if (disk_chain.empty()) return 0;
        std::vector<Hash128> hashes;
        Hash128 h = seed;
        const int n_blocks = std::min(int(disk_chain.size()), max_restore_tokens / int(block));
        int restored_blocks = 0;
        for (int b = 0; b < n_blocks; ++b) {
            h = step(h, tokens + size_t(b) * block, int(block));
            hashes.push_back(h);
            if (h == disk_chain[size_t(b)]) ++restored_blocks; else break;
        }
        if (restored_blocks == 0) return 0;
        const int restored = restored_blocks * int(block);
        std::vector<std::vector<uint8_t>> bufs(disk_bufs.begin(), disk_bufs.begin() + restored_blocks);
        if (pending) check_restore(hashes, bufs);
        for (int b = 0; b < restored_blocks; ++b) scatter_block(bufs[size_t(b)], size_t(b));
        // Like the engine: the restore itself never touches pro7_synced_rows_ (the resident
        // frontier stays where it was; the prefill tail below appends what is missing).
        return restored;
    }
    // Mirrors eval_prefill_impl entry + the `!ag_hit` block (AG hybrid disabled in the mock).
    int eval_prefill(const int64_t* tokens, int n_tokens) {
        const bool deferred = std::exchange(http_deferred, false);
        int common = 0;
        if (cur_pos > 0) {
            const int lim = std::min(cur_pos, n_tokens);
            while (common < lim && history[size_t(common)] == tokens[size_t(common)]) ++common;
        }
        last_common = common;
        const bool already_matches = !deferred && w120b::live_is_strict_prefix(cur_pos, n_tokens, common);
        if (already_matches) return cur_pos; // live extend (never taken after an HTTP deferral)
        const bool preserve = prefix.available() && common >= int(block) && connected && !has_mm;
        if (deferred && !preserve) defer.fallbacks.fetch_add(1, std::memory_order_relaxed);
        struct RestoreGuard {
            MockEngine& e;
            ~RestoreGuard() { if (e.pending) { e.pending = false; e.truncate_if_needed(0); e.prefix.finish(0); } }
        } restore_guard{*this};
        pending = preserve;
        restore_rows = 0;
        if (cur_pos > 0) reset_sequence_impl(preserve);
        const int restored = restore_longest_prefix(tokens, n_tokens - 1);
        if (preserve) {
            const uint32_t rows = restored > 0 ? restore_rows : 0;
            truncate_if_needed(rows);
            pending = false;
            prefix.finish(connected ? rows : 0);
        } else if (prefix.enabled && restored > 0) {
            prefix.finish(0);
        }
        last_restored = restored;
        // Prefill tail: remaining tokens computed on XTX; every row up to the last full block is
        // appended to the sidecar from the current frontier (this is the join upload).
        history.assign(tokens, tokens + n_tokens);
        cur_pos = n_tokens;
        const uint32_t final_synced = static_cast<uint32_t>(cur_pos / int(block)) * block;
        upload_calls += 1; uploaded_rows += uint64_t(final_synced) - uint64_t(synced[0]);
        synced.fill(final_synced);
        if (flag && prefix.available() && history.size() / block > 0) {
            prefix.stage(0, epoch, seed, history, /*from_zero=*/false, step); // extend the chain
        }
        return restored;
    }
};

// The 432K scenario of the live proof. Turn 1 = doc[0:432,128) + 146 question tokens = 432,274
// (+32 generated => live 432,306 rows = 1,688 full blocks + tail). Turn 2 = full doc (432,384 =
// 1,689 blocks) + 60 question tokens. Disk hit for turn 2 = 432,384 > live 432,306 =>
// reset_before_prefill, and the live/prompt divergence sits exactly on block boundary 1,688.
struct Scenario {
    std::vector<int64_t> doc, turn1, turn2;
    Scenario() {
        constexpr uint32_t doc_len = 432384;
        doc.resize(doc_len);
        std::iota(doc.begin(), doc.end(), int64_t{1});
        turn1 = doc;
        turn1.resize(432128);
        for (uint32_t i = 0; i < 146; ++i) turn1.push_back(int64_t{5'000'000 + i});
        turn2 = doc;
        for (uint32_t i = 0; i < 60; ++i) turn2.push_back(int64_t{6'000'000 + i});
        CHECK(turn1.size() == 432274 && turn2.size() == 432444);
    }
};

static void setup_turn1(MockEngine& e, const Scenario& s, bool flag) {
    e.flag = flag;
    e.alloc_mirror();
    e.ingest_from_zero(s.turn1, /*gen_tokens=*/32);
    // Resident sidecar bytes for every live full block (what Pro VII holds after turn 1).
    for (size_t b = 0; b * MockEngine::block < size_t(e.synced[0]); ++b) {
        e.scatter_block(MockEngine::serialize_block(e.history, b * MockEngine::block), b);
    }
    e.publish_disk(s.turn2, 1689);
}

// HTTP side exactly as nemochonk_http_server.cpp: plan_nemochonk_prefill + engine_reset_before_prefill.
static int http_turn(MockEngine& e, const std::vector<int64_t>& prompt, size_t raw_prefix_hit) {
    const auto plan = hf::nemochonk::plan_nemochonk_prefill(prompt.size(), raw_prefix_hit, e.cur_pos);
    CHECK(plan.reset_before_prefill == (plan.prefix_hit > size_t(std::max(0, e.cur_pos))));
    if (plan.reset_before_prefill) {
        hf::nemochonk::engine_reset_before_prefill(e, prompt.data(), int(prompt.size()), nullptr);
    }
    return e.eval_prefill(prompt.data(), int(prompt.size()));
}

static void test_http_deferral_warm_432k_hit() {
    Scenario s;
    // --- NEW path: flag ON, disk hit (432,384) > live (432,306) => deferred, 432,128 rows reused.
    {
        MockEngine e; setup_turn1(e, s, /*flag=*/true);
        CHECK(e.cur_pos == 432306 && e.synced[0] == 1688 * 256);
        CHECK(e.prefix.available());
        const int restored = http_turn(e, s.turn2, /*raw_prefix_hit=*/432384);
        CHECK(restored == 1689 * 256);                       // 432,384 rows restored from disk
        CHECK(e.defer.defers.load() == 1);                   // HTTP reset deferred into eval_prefill_impl
        CHECK(e.defer.fallbacks.load() == 0);
        CHECK(e.reset_seq_calls == 0);                       // no ResetSeq sent
        CHECK(e.prefix.hits.load() == 1);                    // W119b-A counted the reuse
        CHECK(e.prefix.fallbacks.load() == 0);
        CHECK(e.prefix.saved.load() == 1688 * 256);          // 432,128 rows skipped on the sidecar
        CHECK(e.last_common == 432128);                      // exact live/prompt divergence (block boundary)
        CHECK(e.truncate_calls == 0);                        // frontier == accepted rows: nothing to clamp
        CHECK(e.upload_calls == 2 && e.uploaded_rows == uint64_t(1688 * 256) + 256); // turn 1 + one new block
        CHECK(e.synced[0] == 1689 * 256);
        CHECK(e.cur_pos == 432444);
        CHECK(e.prefix.available());                         // chain continues from the accepted frontier
    }
    // --- OLD path, same state, flag OFF => eager reset, full re-upload (counters disabled).
    {
        MockEngine e; setup_turn1(e, s, /*flag=*/false);
        CHECK(!e.prefix.available());
        const int restored = http_turn(e, s.turn2, 432384);
        CHECK(restored == 1689 * 256);
        CHECK(e.reset_seq_calls == 1);                       // ResetSeq sent BEFORE eval
        CHECK(e.defer.defers.load() == 0);
        CHECK(e.prefix.hits.load() == 0 && e.prefix.fallbacks.load() == 0);
        CHECK(e.last_common == 0);                           // cur_pos_ == 0 at eval entry
        CHECK(e.uploaded_rows == 1688 * 256 + 1689 * 256);   // turn 1 + full turn-2 re-upload
    }
    // --- The live bypass reproduced: flag ON but the OLD eager HTTP reset applied by hand.
    {
        MockEngine e; setup_turn1(e, s, /*flag=*/true);
        e.reset_sequence();                                  // what nemochonk_http_server.cpp used to do
        CHECK(!e.prefix.available() && e.cur_pos == 0 && e.synced[0] == 0);
        e.eval_prefill(s.turn2.data(), int(s.turn2.size()));
        CHECK(e.prefix.hits.load() == 0 && e.prefix.fallbacks.load() == 1); // [M] live: hits=0, fallbacks=3
        CHECK(e.uploaded_rows == 1688 * 256 + 1689 * 256);
    }
    // --- Second warm turn reuses again from the continued chain (multi-turn stability).
    {
        MockEngine e; setup_turn1(e, s, true);
        http_turn(e, s.turn2, 432384);
        std::vector<int64_t> turn3 = s.doc;
        for (uint32_t i = 0; i < 70; ++i) turn3.push_back(int64_t{7'000'000 + i});
        // live = turn2 (432,444 rows, 1,688 full blocks); disk for turn3 = 1,689 blocks => pre-reset again
        e.publish_disk(turn3, 1689);
        const int restored = http_turn(e, turn3, 432384);
        CHECK(restored == 1689 * 256);
        CHECK(e.defer.defers.load() == 1);                  // live (432,444) > disk hit: no pre-reset here
        CHECK(e.prefix.hits.load() == 2);                   // the chain continued from the deferred turn
        CHECK(e.prefix.saved.load() == 1688 * 256 + 1689 * 256); // turn 2 extended the chain to 1,689 blocks: the whole doc is reused
        CHECK(e.reset_seq_calls == 0);
        CHECK(e.prefix.available());
    }
}

static void test_http_deferral_fail_closed() {
    Scenario s;
    // (a) cache miss: disk chain diverges at block 0 => restored 0 => truncate(0) + finish(0), chain dead.
    {
        MockEngine e; setup_turn1(e, s, true);
        std::vector<int64_t> other = s.turn2; other[0] += 1;
        e.publish_disk(other, 1689);
        const int restored = http_turn(e, s.turn2, 432384);   // HTTP defers (it cannot see the disk)
        CHECK(restored == 0);
        CHECK(e.defer.defers.load() == 1 && e.defer.fallbacks.load() == 0); // preserve was true at eval entry
        CHECK(e.reset_seq_calls == 0 && e.truncate_calls == 1 && e.last_truncate_target == 0); // ResetSeq-equivalent
        CHECK(!e.prefix.available() && e.prefix.fallbacks.load() == 1 && e.prefix.hits.load() == 0);
        CHECK(e.uploaded_rows == 1688 * 256 + 1689 * 256);  // full re-upload, the pre-fix cost
    }
    // (b) reconnect / epoch change between turns: match() rejects the generation.
    {
        MockEngine e; setup_turn1(e, s, true);
        e.epoch += 1;
        const int restored = http_turn(e, s.turn2, 432384);
        CHECK(restored == 1689 * 256);                       // restored from disk, but
        CHECK(e.prefix.hits.load() == 0 && e.prefix.fallbacks.load() == 1); // zero reuse, chain dead
        CHECK(!e.prefix.available());
        CHECK(e.truncate_calls == 1 && e.last_truncate_target == 0);
        CHECK(e.uploaded_rows == 1688 * 256 + 1689 * 256);
    }
    // (c) same tokens, different KV bytes (mutated block 100): distrust the mirror => 0 reuse.
    {
        MockEngine e; setup_turn1(e, s, true);
        e.publish_disk(s.turn2, 1689, /*corrupt_block=*/100);
        http_turn(e, s.turn2, 432384);
        CHECK(e.prefix.hits.load() == 0 && e.prefix.fallbacks.load() == 1);
        CHECK(e.restore_rows == 0 && e.last_truncate_target == 0);
    }
    // (d) exception inside the restore: RestoreGuard unwinds to truncate(0) + finish(0).
    {
        MockEngine e; setup_turn1(e, s, true);
        e.throw_in_restore = 1;
        bool threw = false;
        try { http_turn(e, s.turn2, 432384); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
        CHECK(e.defer.defers.load() == 1);
        CHECK(!e.pending && e.truncate_calls == 1 && e.last_truncate_target == 0);
        CHECK(e.prefix.fallbacks.load() == 1 && !e.prefix.available());
        CHECK(e.reset_seq_calls == 0);
    }
    // (e) deferred, but the sidecar is gone by eval entry: preserve false => the old eager reset
    //     (no RPC while disconnected) and a full re-upload once it is back; counted as fallback.
    {
        MockEngine e; setup_turn1(e, s, true);
        e.connected = false;
        http_turn(e, s.turn2, 432384);
        CHECK(e.defer.defers.load() == 1 && e.defer.fallbacks.load() == 1);
        CHECK(e.reset_seq_calls == 0 && e.synced[0] == 1689 * 256 && e.cur_pos == int(s.turn2.size()));
        CHECK(!e.prefix.available() && e.prefix.hits.load() == 0);
    }
}

static void test_http_eager_cases() {
    Scenario s;
    // flag OFF: the HTTP helper is exactly reset_sequence().
    {
        MockEngine e; setup_turn1(e, s, false);
        hf::nemochonk::engine_reset_before_prefill(e, s.turn2.data(), int(s.turn2.size()), nullptr);
        CHECK(e.reset_seq_calls == 1 && e.cur_pos == 0 && e.defer.defers.load() == 0);
    }
    // No candidate (chain invalidated by an explicit reset): eager.
    {
        MockEngine e; setup_turn1(e, s, true);
        e.prefix.invalidate();
        hf::nemochonk::engine_reset_before_prefill(e, s.turn2.data(), int(s.turn2.size()), nullptr);
        CHECK(e.reset_seq_calls == 1 && e.defer.defers.load() == 0);
    }
    // Multimodal / AG hybrid / MTP window: eager, deferral never recorded.
    for (int mode = 0; mode < 3; ++mode) {
        MockEngine e; setup_turn1(e, s, true);
        e.has_mm = (mode == 0); e.ag_hybrid = (mode == 1); e.mtp_window = (mode == 2);
        hf::nemochonk::engine_reset_before_prefill(e, s.turn2.data(), int(s.turn2.size()), nullptr);
        CHECK(e.reset_seq_calls == 1 && e.defer.defers.load() == 0);
    }
    // Strict prefix still selects a longer disk snapshot after deferral.
    {
        MockEngine e; setup_turn1(e, s, true);
        std::vector<int64_t> longer = e.history;
        longer.resize(432400, 7);
        e.publish_disk(longer, 1689);
        const auto plan = hf::nemochonk::plan_nemochonk_prefill(longer.size(), 432384, e.cur_pos);
        CHECK(plan.reset_before_prefill);
        hf::nemochonk::engine_reset_before_prefill(e, longer.data(), int(longer.size()), nullptr);
        CHECK(e.reset_seq_calls == 0 && e.defer.defers.load() == 1);
        CHECK(e.eval_prefill(longer.data(), int(longer.size())) == 432384);
        CHECK(e.prefix.saved == 432128);
    }
    // Fewer than one shared block: eager.
    {
        MockEngine e; setup_turn1(e, s, true);
        std::vector<int64_t> alien = s.doc;
        alien[10] = 99; alien[11] = 98;                       // diverges from the live history at token 10
        hf::nemochonk::engine_reset_before_prefill(e, alien.data(), int(alien.size()), nullptr);
        CHECK(e.reset_seq_calls == 1 && e.defer.defers.load() == 0);
    }
    // Mock engines without the hook always reset eagerly (requires-expression fallback); with a
    // truthy hook the reset is skipped.
    struct BareMock { int resets = 0; void reset_sequence() { ++resets; } } bare;
    hf::nemochonk::engine_reset_before_prefill(bare, s.turn2.data(), int(s.turn2.size()), nullptr);
    CHECK(bare.resets == 1);
    struct DeferMock {
        int resets = 0;
        void reset_sequence() { ++resets; }
        bool pro7_prefix_skip_defers_http_reset(const int64_t*, int, const hf::nemochonk::omni::EmbedOverrideTable*) noexcept { return true; }
    } defer;
    hf::nemochonk::engine_reset_before_prefill(defer, s.turn2.data(), int(s.turn2.size()), nullptr);
    CHECK(defer.resets == 0);
    // plan_nemochonk_prefill still produces the live-proof plan shape.
    const auto p = hf::nemochonk::plan_nemochonk_prefill(432610, 432384, 432306);
    CHECK(p.prefix_hit == 432384 && p.eval_start == 0 && p.reset_before_prefill);
}

// ============================================================================
// Part 2: xtx_phase stage_d2h split
// ============================================================================
static void test_xtx_phase_split() {
    CHECK(int(w117c::XtxPhase::StageD2h) == 0);
    CHECK(int(w117c::XtxPhase::JoinUpload) == 1);
    CHECK(int(w117c::XtxPhase::AppendRpc) == 2);
    CHECK(int(w117c::XtxPhase::DecodeRpc) == 3);
    CHECK(int(w117c::XtxPhase::GraphLaunch) == 4);
    CHECK(int(w117c::XtxPhase::TailCommit) == 5);
    CHECK(int(w117c::XtxPhase::StageSyncWait) == 6);
    CHECK(int(w117c::XtxPhase::StageCopy) == 7);
    CHECK(w117c::kNumXtxPhases == 8);
    CHECK(std::strcmp(w117c::xtx_phase_name(w117c::XtxPhase::StageSyncWait), "stage_sync_wait") == 0);
    CHECK(std::strcmp(w117c::xtx_phase_name(w117c::XtxPhase::StageCopy), "stage_copy") == 0);
    CHECK(std::strcmp(w117c::xtx_phase_name(w117c::XtxPhase::StageD2h), "stage_d2h") == 0);
    CHECK(std::strcmp(w117c::xtx_phase_name(static_cast<w117c::XtxPhase>(w117c::kNumXtxPhases)), "unknown") == 0);
    for (int i = 0; i < w117c::kNumXtxPhases; ++i) { // /api/stats emitter loops 0..kNumXtxPhases by name
        CHECK(std::strcmp(w117c::xtx_phase_name(static_cast<w117c::XtxPhase>(i)), "unknown") != 0);
    }
    w117c::XtxPhaseTimer t;
    t.configure(true);
    // Audit [C]: 424 calls, 440.2 ms total => 1,038.15 us avg is ONE event sync per DSA layer.
    t.record_ns(w117c::XtxPhase::StageD2h, 1038150);
    t.record_ns(w117c::XtxPhase::StageSyncWait, 1030000);
    t.record_ns(w117c::XtxPhase::StageCopy, 8000);
    t.record_ns(static_cast<w117c::XtxPhase>(w117c::kNumXtxPhases), 5);
    auto s = t.snapshot();
    CHECK(s.enabled);
    CHECK(s.at(w117c::XtxPhase::StageD2h).calls == 1 && s.at(w117c::XtxPhase::StageD2h).avg_us() > 1038.0);
    CHECK(s.at(w117c::XtxPhase::StageSyncWait).calls == 1 && s.at(w117c::XtxPhase::StageSyncWait).avg_us() > 1029.0);
    CHECK(s.at(w117c::XtxPhase::StageCopy).calls == 1 && s.at(w117c::XtxPhase::StageCopy).avg_us() == 8.0);
    CHECK(s.at(w117c::XtxPhase::DecodeRpc).calls == 0);
    t.record_ns(w117c::XtxPhase::StageSyncWait, 413000);
    CHECK(s.at(w117c::XtxPhase::StageSyncWait).calls == 1); // a snapshot is a copy
    s = t.snapshot();
    CHECK(s.at(w117c::XtxPhase::StageSyncWait).calls == 2 && s.at(w117c::XtxPhase::StageSyncWait).max_us() > 1029.0);
    // Nested-scope accounting exactly as the engine's wait site: d2h (outer) >= sync_wait + copy (inner).
    w117c::XtxPhaseTimer t2; t2.configure(true);
    volatile uint64_t sink = 0;
    {
        const w117c::ScopedXtxPhase d2h(t2, w117c::XtxPhase::StageD2h);
        w117c::ScopedXtxPhase wait(t2, w117c::XtxPhase::StageSyncWait);
        for (int i = 0; i < 200000; ++i) sink += uint64_t(i);
        wait.stop();
        wait.stop(); // idempotent
        {
            const w117c::ScopedXtxPhase copy(t2, w117c::XtxPhase::StageCopy);
            for (int i = 0; i < 100000; ++i) sink += uint64_t(i);
        }
    }
    const auto s2 = t2.snapshot();
    CHECK(s2.at(w117c::XtxPhase::StageD2h).calls == 1 && s2.at(w117c::XtxPhase::StageSyncWait).calls == 1 && s2.at(w117c::XtxPhase::StageCopy).calls == 1);
    CHECK(s2.at(w117c::XtxPhase::StageD2h).total_ns >= s2.at(w117c::XtxPhase::StageSyncWait).total_ns + s2.at(w117c::XtxPhase::StageCopy).total_ns);
    (void)sink;
    w117c::XtxPhaseTimer t3; // disabled: the new phases never record
    { const w117c::ScopedXtxPhase d(t3, w117c::XtxPhase::StageCopy); }
    CHECK(t3.snapshot().at(w117c::XtxPhase::StageCopy).calls == 0);
}

// ============================================================================
// Part 3: SIGUSR1 live-deadlock stack dump (real signals, real spinning thread)
// ============================================================================
static std::string read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static bool contains(const std::string& hay, const char* needle) { return hay.find(needle) != std::string::npos; }
static bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }
static size_t count_of(const std::string& hay, const char* needle) {
    size_t n = 0, pos = 0;
    const size_t len = std::strlen(needle);
    while ((pos = hay.find(needle, pos)) != std::string::npos) { ++n; pos += len; }
    return n;
}

static void test_not_installed_probes() {
    CHECK(!w120sig::diag().installed.load());
    CHECK(w120sig::register_compute_worker_tid(pthread_self(), 1, 1) == -1);
    w120sig::set_pro7_inflight_op(2); // silent no-op
    CHECK(w120sig::diag().pro7_inflight_op.load() == 0);
    { w120sig::Pro7InflightGuard g(4); }
    CHECK(w120sig::diag().pro7_inflight_op.load() == 0 && w120sig::diag().pro7_rpc_seq.load() == 0);
    hf::LiveTelemetry tel; // slot -1 => every mirror is a single relaxed load
    tel.begin_prefill(48, false, 188900);
    tel.mark_prefill_done(188000, 1);
    tel.add_output_tokens(1, 0);
    tel.end_request();
    CHECK(tel.active_phase() == 0);
    // asafe::Buf formatters
    char buf[64];
    w120sig::asafe::Buf b{buf, buf + sizeof(buf)};
    CHECK(b.str("x=") && b.u64(0) && b.put(' ') && b.u64(18446744073709551615ull) && b.put(' ') && b.i64(-42) && b.put(' ') && b.hex(0xdeadbeef));
    *b.p = '\0';
    CHECK(std::strcmp(buf, "x=0 18446744073709551615 -42 0xdeadbeef") == 0);
    w120sig::asafe::Buf tiny{buf, buf + 2};
    CHECK(!tiny.str("abc"));            // overflow-safe: stops at end, never writes past
    CHECK(buf[0] == 'a' && buf[1] == 'b');
}

static void test_sigusr1_dump() {
    const std::string log = "/tmp/w120_b_test_sigusr1_" + std::to_string(getpid()) + ".log";
    std::remove(log.c_str());
    test_not_installed_probes();
    CHECK(w120sig::install_sigusr1_handler(log.c_str(), nullptr) == 0);
    CHECK(w120sig::install_sigusr1_handler(log.c_str(), nullptr) == 0); // idempotent
    CHECK(w120sig::diag().installed.load());
    CHECK(w120sig::g_cfg.main_tid == w120sig::current_tid());
    CHECK(std::strcmp(w120sig::g_cfg.log_path, log.c_str()) == 0);
    CHECK(w120sig::g_cfg.exe_base != 0 && w120sig::g_cfg.exe_size > 0 && w120sig::g_cfg.exe_path[0] != '\0');
    // Mis-wired registration (someone else's pthread_t) is rejected.
    {
        pthread_t other{};
        std::thread th([&] { other = pthread_self(); });
        th.join();
        CHECK(w120sig::register_compute_worker_tid(other, 1, 1) == -1);
    }
    // Self-registration / update / unregister cycle on the main thread.
    {
        const int slot = w120sig::register_compute_worker_tid(pthread_self(), 7, 100);
        CHECK(slot >= 0);
        CHECK(w120sig::diag().worker[size_t(slot)].tid.load() == w120sig::current_tid());
        w120sig::update_compute_worker(slot, w120sig::kPhaseDecode, 0xffffffffu, 5);
        CHECK(w120sig::diag().worker[size_t(slot)].phase.load() == w120sig::kPhaseDecode);
        CHECK(w120sig::diag().worker[size_t(slot)].prompt_tokens.load() == 100); // unchanged sentinel
        CHECK(w120sig::diag().worker[size_t(slot)].output_tokens.load() == 5);
        w120sig::unregister_compute_worker(slot);
        CHECK(w120sig::diag().worker[size_t(slot)].tid.load() == 0);
        w120sig::update_compute_worker(-1, 0, 0, 0);
        w120sig::unregister_compute_worker(w120sig::kMaxWorkers); // out of range: ignored
    }
    // Pro7InflightGuard publishes the opcode while installed.
    {
        w120sig::Pro7InflightGuard g(2);
        CHECK(w120sig::diag().pro7_inflight_op.load() == 2);
        CHECK(w120sig::diag().pro7_inflight_since_ns.load() != 0);
    }
    CHECK(w120sig::diag().pro7_inflight_op.load() == 0);
    CHECK(w120sig::diag().pro7_rpc_seq.load() == 1);

    // The P0 shape: an inference thread spinning at 100 % user CPU with 0 syscalls, registered with
    // rid=48, 188,900 prompt tokens, phase=decode, 2 output tokens, a Decode RPC "in flight".
    std::atomic<int> spin{0};
    std::atomic<int> worker_ready{0};
    std::atomic<pthread_t> worker_pthread{};
    std::thread busy([&] {
        w120sig::ComputeWorkerGuard guard(48, 188900);
        hf::LiveTelemetry tel; // telemetry atomics linked to this slot (the mirror path)
        tel.set_w120_worker_slot(guard.slot());
        tel.begin_prefill(48, false, 188900);
        tel.mark_prefill_done(188000, 1);
        tel.add_output_tokens(1, 0);
        w120sig::Pro7InflightGuard inflight(2);
        worker_pthread.store(pthread_self());
        worker_ready.store(1);
        while (spin.load(std::memory_order_relaxed) == 0) { /* userspace spin, no syscall */ }
        tel.end_request();
    });
    while (worker_ready.load() == 0) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(raise(SIGUSR1) == 0);                                // process-directed: handler on main + re-signal
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    CHECK(pthread_kill(worker_pthread.load(), SIGUSR2) == 0);  // thread-directed
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    CHECK(spin.load() == 0);                                    // the worker was never disturbed
    spin.store(1);
    busy.join();                                                // no deadlock: clean exit
    w120sig::Pro7InflightGuard done(1);                         // the slot is free again after the guard
    CHECK(w120sig::diag().pro7_inflight_op.load() == 1);

    const std::string txt = read_file(log);
    CHECK(!txt.empty());
    CHECK(count_of(txt, "tag=SIGUSR1 signal=10 pid=") == 1);
    CHECK(count_of(txt, "tag=SIGUSR2-worker signal=12 pid=") == 2); // re-signal + pthread_kill
    CHECK(count_of(txt, "=== megaslot backtrace") == 3);
    CHECK(contains(txt, " tid=" + std::to_string(w120sig::g_cfg.main_tid) + " "));
    CHECK(contains(txt, "pro7: inflight_op=2 inflight_ms="));
    CHECK(contains(txt, "rpc_seq=1"));
    CHECK(contains(txt, "worker[slot=0 tid="));
    CHECK(contains(txt, " req=48 phase=2 prompt=188900 out=2 age_ms="));
    CHECK(contains(txt, "addr2line: addr2line -e "));
    CHECK(contains(txt, " -f -C -i 0x"));
    // Every record: non-empty frame list, raw PCs, and backtrace_symbols_fd output.
    size_t pos = 0; int records = 0;
    while ((pos = txt.find("=== megaslot backtrace", pos)) != std::string::npos) {
        ++records;
        const size_t eol = txt.find('\n', pos);
        const std::string header = txt.substr(pos, eol - pos);
        const int nf = std::atoi(header.c_str() + header.find("frames=") + 7);
        CHECK(nf >= 4);
        const size_t next = txt.find("=== megaslot backtrace", eol);
        const std::string rec = txt.substr(eol, (next == std::string::npos ? txt.size() : next) - eol);
        CHECK(count_of(rec, " 0x") >= size_t(nf));              // raw frame list
        CHECK(rec.find("[0x") != std::string::npos);            // backtrace_symbols_fd lines
        pos = eol;
    }
    CHECK(records == 3);
    // The worker's trace resolves to this source file through the addr2line hint (binary is not
    // -rdynamic, so backtrace_symbols_fd alone cannot name the spinning lambda).
    {
        const size_t hpos = txt.find("tag=SIGUSR2-worker");
        const size_t apos = txt.find("addr2line: addr2line -e ", hpos);
        CHECK(hpos != std::string::npos && apos != std::string::npos);
        const size_t eol = txt.find('\n', apos);
        const std::string cmd = txt.substr(apos + 10, eol - apos - 10); // "addr2line -e <exe> -f -C -i 0x.. ..."
        CHECK(std::system("command -v addr2line >/dev/null 2>&1") == 0);
        if (FILE* fp = ::popen((cmd + " 2>/dev/null").c_str(), "r")) {
            std::string out; char line[512];
            while (std::fgets(line, sizeof line, fp)) out += line;
            ::pclose(fp);
            CHECK(contains(out, "test_w120_b_prefix_skip_http_and_diag_cpu.cpp"));
        } else {
            CHECK(false && "popen addr2line failed");
        }
    }
    std::remove(log.c_str());
}

// ============================================================================
// Settings registry: new flags registered exactly once with the documented defaults
// ============================================================================
static void test_settings_registry() {
    const auto& specs = hf::settings::registry();
    int seen_d2h = 0, seen_sig = 0, seen_log = 0;
    for (const auto& s : specs) {
        if (std::strcmp(s.name, "NEFON_PRO7_STAGE_D2H_OPT") == 0) { ++seen_d2h; CHECK(s.type == hf::settings::Type::Bool && std::strcmp(s.default_value, "0") == 0); }
        if (std::strcmp(s.name, "NEFON_SIGUSR1_BACKTRACE") == 0) { ++seen_sig; CHECK(s.type == hf::settings::Type::Bool && std::strcmp(s.default_value, "1") == 0); }
        if (std::strcmp(s.name, "NEFON_SIGUSR1_LOG") == 0) { ++seen_log; CHECK(s.type == hf::settings::Type::String && std::strcmp(s.default_value, "/tmp/megaslot_4481_sigusr1.log") == 0); }
    }
    CHECK(seen_d2h == 1 && seen_sig == 1 && seen_log == 1);
}

int main() {
    test_decide_http_reset();
    test_http_deferral_warm_432k_hit();
    test_http_deferral_fail_closed();
    test_http_eager_cases();
    test_xtx_phase_split();
    test_settings_registry();
    test_sigusr1_dump();
    std::printf("w120_b: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
