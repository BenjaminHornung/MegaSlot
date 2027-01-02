// Wave-135-D: High-Precision SymbolTrie + MTP-Confidence Gate + Online Acceptance Backoff
// (W134-E live A/B fix) CPU regression + synthetic benchmark (0% GPU, 0 external deps).
#include "nemochonk_w134_e_threeway_draft_fusion.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>

using namespace hf::nemochonk::w134e;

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

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct MockDraft {
    int64_t draft_ids[4][4] = {};
    int draft_k[4] = {};
};

// ---------------------------------------------------------------------------------------
// 1) Depth-1 noisy bigram (1/1) rejected under live defaults
// ---------------------------------------------------------------------------------------
void test_depth1_oneoff_rejected() {
    // Sequence: ... A,B,C  (once). Then query after A,B -> trie has depth-1 node for B with
    // best_out=C, count=1, total=1 (a 1/1 one-off bigram, 100% conf but noisy/accidental).
    CpuSymbolSchemaTrieDrafter trie;
    const std::vector<int64_t> seq{10, 20, 30};  // 10,20 -> 30 observed once
    trie.insert_sequence(seq.data(), seq.size());

    int64_t out[4] = {};
    const int64_t ctx[2] = {10, 20};
    // Old loose defaults would accept this depth-1 1/1 bigram.
    const int k_old = trie.draft_continuation_gated(ctx, 2, out, 4, /*min_confidence=*/0.50, /*min_depth=*/1, /*min_count=*/1);
    check(k_old >= 1 && out[0] == 30, "old defaults (d=1,c=1,conf=0.50) accept one-off depth-1 bigram");

    // Live W135-D defaults reject: depth-1 < min_depth=2.
    const int k_new = trie.draft_continuation_gated(ctx, 2, out, 4, /*min_confidence=*/0.85, /*min_depth=*/2, /*min_count=*/2);
    check(k_new == 0, "W135-D live defaults (d=2,c=2,conf=0.85) reject noisy one-off depth-1 bigram");

    // Also rejected if only min_count is raised (1 < 2) even at depth=1.
    const int k_cnt = trie.draft_continuation_gated(ctx, 2, out, 4, /*min_confidence=*/0.50, /*min_depth=*/1, /*min_count=*/2);
    check(k_cnt == 0, "min_count=2 rejects 1/1 accidental count");

    // Also rejected if only min_depth is raised (len-1 context => only depth-1 possible).
    const int64_t ctx1[1] = {20};
    const int k_depth = trie.draft_continuation_gated(ctx1, 1, out, 4, /*min_confidence=*/0.50, /*min_depth=*/2, /*min_count=*/1);
    check(k_depth == 0, "min_depth=2 rejects depth-1 match (len-1 context)");

    // Control: a depth-1 bigram that IS recurring (count>=2, conf high) but still depth 1 is
    // rejected by min_depth=2 (we want depth>=2 for the live gate).
    CpuSymbolSchemaTrieDrafter rep;
    const std::vector<int64_t> seq2{10, 20, 30, 10, 20, 30};
    rep.insert_sequence(seq2.data(), seq2.size());
    const int k_rep_old = rep.draft_continuation_gated(ctx, 2, out, 4, 0.50, 1, 1);
    check(k_rep_old >= 1 && out[0] == 30, "recurring depth-1 accepted by old defaults");
    // With min_depth=2 but the actual deepest confident match is depth 2 (trigram 10,20->30 seen twice),
    // this should be ACCEPTED because the depth-2 node exists and is confident.
    const int k_rep_new = rep.draft_continuation_gated(ctx, 2, out, 4, 0.85, 2, 2);
    check(k_rep_new >= 1 && out[0] == 30, "recurring depth>=2 deterministic chain accepted under live defaults");
}

// ---------------------------------------------------------------------------------------
// 2) Recurring depth>=2 deterministic symbol/JSON chain accepted + TVD=0
// ---------------------------------------------------------------------------------------
void test_depth2_recurring_chain_tvd0() {
    // Deterministic JSON/key path-like chain repeated many times.
    // Tokens represent: {"key": "value", "key2": 42} pattern repeating.
    const std::vector<int64_t> pattern{101, 102, 103, 104, 105, 106, 107, 108, 109, 110};
    std::vector<int64_t> corpus;
    for (int r = 0; r < 64; ++r) corpus.insert(corpus.end(), pattern.begin(), pattern.end());

    CpuSymbolSchemaTrieDrafter trie;
    trie.insert_sequence(corpus.data(), corpus.size());
    check(!trie.overflowed(), "recurring chain corpus fits trie");

    // Query at end of pattern prefix: [.., 107, 108, 109] should predict 110,101,...
    const int64_t ctx[4] = {106, 107, 108, 109};
    int64_t draft[4] = {};
    const int k = trie.draft_continuation_gated(ctx, 4, draft, 4, /*min_confidence=*/0.85, /*min_depth=*/2, /*min_count=*/2);
    check(k >= 2, "depth>=2 deterministic chain drafts >=2 tokens under live defaults");
    check(draft[0] == 110 && draft[1] == 101, "draft matches deterministic chain (TVD=0 candidates)");
    // Verify TVD=0 property: every drafted token is the exact target next token.
    std::vector<int64_t> target_next = {110, 101, 102, 103};
    for (int i = 0; i < k; ++i) {
        check(draft[i] == target_next[static_cast<size_t>(i)], "TVD=0: drafted token equals exact target");
    }

    // Same chain must also pass the fuse_step shape preservation (exact draft_k).
    // Tail ends at ...109,110 so next deterministic tokens are 101,102,103.
    MockDraft d{};
    d.draft_k[0] = 3;
    d.draft_ids[0][0] = 900; d.draft_ids[0][1] = 901; d.draft_ids[0][2] = 902; // FastMTP wrong-but-present
    const int splice_k[1] = {0};
    FusionTelemetry tel;
    const FusionStep st = fuse_step(d, 1, splice_k, [&](int, int old_k, int32_t* out) {
        return trie.draft_continuation_raw(out, old_k, 0.85, 2, 2);
    }, tel);
    check(st.rows_ok && st.slot[0].source == DraftSource::Trie && st.slot[0].trie_k == 3, "fuse_step uses trie for deterministic chain");
    check(d.draft_k[0] == 3, "draft_k preserved (M cliff)");
    check(d.draft_ids[0][0] == 101 && d.draft_ids[0][1] == 102 && d.draft_ids[0][2] == 103, "fused draft is exact target prefix (tail context)");
}

// ---------------------------------------------------------------------------------------
// 3) MTP high-confidence skip
// ---------------------------------------------------------------------------------------
void test_mtp_highconf_skip() {
    check(mtp_prob_blocks_trie(true, 0.90, 0.75), "mtp_prob=0.90 >= 0.75 blocks trie (preserve FastMTP)");
    check(!mtp_prob_blocks_trie(true, 0.45, 0.75), "mtp_prob=0.45 < 0.75 allows trie");
    check(mtp_prob_blocks_trie(true, 0.75, 0.75), "mtp_prob==threshold blocks trie (>=)");
    check(!mtp_prob_blocks_trie(true, 0.7499, 0.75), "mtp_prob just below threshold allows trie");
    check(!mtp_prob_blocks_trie(false, 0.99, 0.75), "invalid MTP prob does not block trie");
    check(!mtp_prob_blocks_trie(true, std::numeric_limits<double>::quiet_NaN(), 0.75), "NaN MTP prob does not block trie");
    check(!mtp_prob_blocks_trie(true, std::numeric_limits<double>::infinity(), 0.75), "Inf MTP prob does not block trie");
    check(mtp_prob_blocks_trie(true, 0.90, 0.0), "mtp_prob_max=0.0 blocks any valid finite prob (conservative)");
    check(!mtp_prob_blocks_trie(true, 0.0, 1.0), "mtp_prob_max=1.0 allows prob 0.0");

    // Integration-style: simulate the server decision.
    // Case A: high-conf MTP (0.90) -> skip trie, keep FastMTP draft.
    MockDraft d{};
    d.draft_k[0] = 2;
    d.draft_ids[0][0] = 501; d.draft_ids[0][1] = 502;
    const int splice_k[1] = {0};
    FusionTelemetry tel;
    const bool mtp_valid = true;
    const double mtp_p = 0.90;
    const double mtp_prob_max = 0.75;
    const FusionStep st = fuse_step(d, 1, splice_k, [&](int, int old_k, int32_t* out) {
        if (mtp_prob_blocks_trie(mtp_valid, mtp_p, mtp_prob_max)) {
            tel.mtp_highconf_skips.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        for (int j = 0; j < old_k; ++j) out[j] = 999;
        return old_k;
    }, tel);
    check(st.slot[0].source == DraftSource::Mtp, "high-conf MTP: fusion keeps FastMTP");
    check(d.draft_ids[0][0] == 501 && d.draft_ids[0][1] == 502, "high-conf MTP: draft bytes preserved");
    check(tel.mtp_highconf_skips.load() == 1, "high-conf MTP: mtp_highconf_skips incremented");

    // Case B: low-conf MTP (0.45) -> allow trie.
    MockDraft d2{};
    d2.draft_k[0] = 2;
    d2.draft_ids[0][0] = 501; d2.draft_ids[0][1] = 502;
    FusionTelemetry tel2;
    const double mtp_p2 = 0.45;
    const FusionStep st2 = fuse_step(d2, 1, splice_k, [&](int, int old_k, int32_t* out) {
        if (mtp_prob_blocks_trie(true, mtp_p2, mtp_prob_max)) {
            tel2.mtp_highconf_skips.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        for (int j = 0; j < old_k; ++j) out[j] = 777;
        return old_k;
    }, tel2);
    check(st2.slot[0].source == DraftSource::Trie, "low-conf MTP: trie allowed");
    check(d2.draft_ids[0][0] == 777 && d2.draft_ids[0][1] == 777, "low-conf MTP: trie draft applied");
    check(tel2.mtp_highconf_skips.load() == 0, "low-conf MTP: no highconf skip");
}

// ---------------------------------------------------------------------------------------
// 4) Online EMA backoff triggers after 12 failed drafts, skips 32, recovers
// ---------------------------------------------------------------------------------------
void test_ema_backoff() {
    TrieEmaBackoffState st;
    check(st.ema == 0.75 && st.drafted_tokens == 0 && st.backoff_remaining == 0, "EMA state init (0.75, 0, 0)");

    const double floor = 0.60;
    // 11 failed drafted tokens (all rejected): EMA drops but gate must not trigger yet.
    for (int i = 0; i < 11; ++i) {
        trie_backoff_record(st, /*drafted=*/1, /*accepted=*/0, floor);
    }
    check(st.drafted_tokens == 11, "after 11 failed drafts: drafted_tokens==11");
    check(st.ema < floor, "after 11 failed drafts: EMA < 0.60");
    check(st.backoff_remaining == 0, "after 11 failed drafts: no cooldown yet (<12 drafted tokens gate)");

    // 12th failed draft triggers cooldown.
    trie_backoff_record(st, /*drafted=*/1, /*accepted=*/0, floor);
    check(st.backoff_remaining == 32, "12th failed draft triggers 32-step cooldown");
    check(st.drafted_tokens == 0, "cooldown entry resets drafted_tokens window");
    check(st.ema == 0.75, "cooldown entry resets EMA to 0.75 (clean recovery)");

    // Next 32 steps are skipped.
    for (int step = 0; step < 32; ++step) {
        check(trie_backoff_should_skip(st), "cooldown step is skipped");
        check(st.backoff_remaining == 31 - step, "cooldown decrements each step");
    }
    check(st.backoff_remaining == 0, "cooldown expires after 32 steps");
    check(!trie_backoff_should_skip(st), "after cooldown expiry: not skipped (clean recovery)");

    // After recovery, good accepts should keep it healthy (no re-trigger).
    for (int i = 0; i < 20; ++i) {
        trie_backoff_record(st, /*drafted=*/2, /*accepted=*/2, floor);
    }
    check(st.backoff_remaining == 0, "good accepts after recovery do not trigger backoff");
    check(st.ema > floor, "good accepts keep EMA above floor");

    // Bad streak again triggers again (self-protection re-arms).
    TrieEmaBackoffState st2;
    for (int i = 0; i < 12; ++i) trie_backoff_record(st2, /*drafted=*/1, /*accepted=*/0, floor);
    check(st2.backoff_remaining == 32, "backoff re-arms on subsequent bad streak");

    // Slot reset / new request recovery: reset() clears everything.
    st2.reset();
    check(st2.ema == 0.75 && st2.drafted_tokens == 0 && st2.backoff_remaining == 0, "reset() cleanly restores initial state");
    check(!trie_backoff_should_skip(st2), "reset() clears cooldown (slot reset / new request)");

    // Integration with fuse_step-like flow: count backoff skips.
    TrieEmaBackoffState st3;
    for (int i = 0; i < 12; ++i) trie_backoff_record(st3, /*drafted=*/1, /*accepted=*/0, floor);
    uint64_t backoff_skips = 0;
    int drafted_attempts = 0;
    for (int step = 0; step < 40; ++step) {
        TrieEmaBackoffState snap = st3;
        if (trie_backoff_should_skip(snap)) {
            ++backoff_skips;
            st3 = snap;
            continue;
        }
        st3 = snap;
        ++drafted_attempts; // would draft
    }
    check(backoff_skips == 32, "exactly 32 steps skipped during cooldown");
    check(drafted_attempts == 8, "after cooldown expiry remaining 8 steps are eligible");

    // Mixed acceptance: 1/2 acceptance keeps EMA around ~0.5; should trigger.
    TrieEmaBackoffState st4;
    for (int i = 0; i < 12; ++i) trie_backoff_record(st4, /*drafted=*/2, /*accepted=*/1, floor); // 50% sample
    // EMA converges toward 0.5 from 0.75; after 12 samples of 0.5: ema = 0.5 + (0.75-0.5)*0.85^12 = 0.5 + 0.25*0.1422 = 0.5356
    check(st4.ema < floor, "50% acceptance EMA falls below 0.60 floor");
    check(st4.backoff_remaining == 32, "50% acceptance triggers backoff (below 0.60 floor)");
}

// ---------------------------------------------------------------------------------------
// 5) Settings registry uniqueness + W135-D settings defaults/clamps
// ---------------------------------------------------------------------------------------
void test_settings_registry_w135d() {
    std::set<std::string_view> names;
    int min_depth = 0, min_count = 0, min_conf = 0, mtp_prob_max = 0, ema_floor = 0;
    int threeway = 0;
    for (const auto& s : hf::settings::registry()) {
        const std::string_view nm(s.name);
        check(names.insert(nm).second, "settings registry names are unique (including W135-D)");
        if (nm == "NEFON_B4_THREEWAY_DRAFT_FUSION") {
            ++threeway;
            check(s.type == hf::settings::Type::Bool && std::string_view(s.default_value) == "0", "THREEWAY_DRAFT_FUSION default OFF");
        }
        if (nm == "NEFON_B4_THREEWAY_MIN_DEPTH") {
            ++min_depth;
            check(s.type == hf::settings::Type::Int, "MIN_DEPTH is Int");
            check(std::string_view(s.default_value) == "2", "MIN_DEPTH default 2");
            check(s.has_range && s.min_value == 1.0 && s.max_value == 8.0, "MIN_DEPTH clamp [1,8]");
        }
        if (nm == "NEFON_B4_THREEWAY_MIN_COUNT") {
            ++min_count;
            check(s.type == hf::settings::Type::Int, "MIN_COUNT is Int");
            check(std::string_view(s.default_value) == "2", "MIN_COUNT default 2");
            check(s.has_range && s.min_value == 1.0 && s.max_value == 1000.0, "MIN_COUNT clamp [1,1000]");
        }
        if (nm == "NEFON_B4_THREEWAY_MIN_CONF") {
            ++min_conf;
            check(s.type == hf::settings::Type::Float, "MIN_CONF is Float");
            check(std::string_view(s.default_value) == "0.85", "MIN_CONF default 0.85");
            check(s.has_range && s.min_value == 0.50 && s.max_value == 1.00, "MIN_CONF clamp [0.50,1.00]");
        }
        if (nm == "NEFON_B4_THREEWAY_MTP_PROB_MAX") {
            ++mtp_prob_max;
            check(s.type == hf::settings::Type::Float, "MTP_PROB_MAX is Float");
            check(std::string_view(s.default_value) == "0.75", "MTP_PROB_MAX default 0.75");
            check(s.has_range && s.min_value == 0.0 && s.max_value == 1.0, "MTP_PROB_MAX clamp [0.0,1.0]");
        }
        if (nm == "NEFON_B4_THREEWAY_EMA_FLOOR") {
            ++ema_floor;
            check(s.type == hf::settings::Type::Float, "EMA_FLOOR is Float");
            check(std::string_view(s.default_value) == "0.60", "EMA_FLOOR default 0.60");
            check(s.has_range && s.min_value == 0.0 && s.max_value == 0.99, "EMA_FLOOR clamp [0.0,0.99]");
        }
    }
    check(threeway == 1, "NEFON_B4_THREEWAY_DRAFT_FUSION registered exactly once");
    check(min_depth == 1, "NEFON_B4_THREEWAY_MIN_DEPTH registered exactly once");
    check(min_count == 1, "NEFON_B4_THREEWAY_MIN_COUNT registered exactly once");
    check(min_conf == 1, "NEFON_B4_THREEWAY_MIN_CONF registered exactly once");
    check(mtp_prob_max == 1, "NEFON_B4_THREEWAY_MTP_PROB_MAX registered exactly once");
    check(ema_floor == 1, "NEFON_B4_THREEWAY_EMA_FLOOR registered exactly once");

    // Parser clamp/default behavior (runtime accessors use these).
    check(parse_int_env_w135d(nullptr, 2, 1, 8) == 2, "int env: null -> default");
    check(parse_int_env_w135d("", 2, 1, 8) == 2, "int env: empty -> default");
    check(parse_int_env_w135d("0", 2, 1, 8) == 1, "int env: below min clamps to 1");
    check(parse_int_env_w135d("99", 2, 1, 8) == 8, "int env: above max clamps to 8");
    check(parse_int_env_w135d("3", 2, 1, 8) == 3, "int env: in-range");
    check(parse_int_env_w135d("nope", 2, 1, 8) == 2, "int env: invalid -> default");

    check(parse_double_env_w135d(nullptr, 0.85, 0.50, 1.00) == 0.85, "double env: null -> default");
    check(parse_double_env_w135d("", 0.85, 0.50, 1.00) == 0.85, "double env: empty -> default");
    check(parse_double_env_w135d("0.1", 0.85, 0.50, 1.00) == 0.50, "double env: below min clamps");
    check(parse_double_env_w135d("2.0", 0.85, 0.50, 1.00) == 1.00, "double env: above max clamps");
    check(parse_double_env_w135d("0.9", 0.85, 0.50, 1.00) == 0.9, "double env: in-range");
    check(parse_double_env_w135d("nan", 0.85, 0.50, 1.00) == 0.85, "double env: nan -> default");
    check(parse_double_env_w135d("inf", 0.85, 0.50, 1.00) == 0.85, "double env: inf -> default");
    check(parse_double_env_w135d("bad", 0.85, 0.50, 1.00) == 0.85, "double env: invalid -> default");

    // Default-off behavior preserved.
    check(!threeway_fusion_enabled(), "threeway fusion default OFF (env unset)");
}

// ---------------------------------------------------------------------------------------
// 6) Synthetic corpus benchmark: old vs new precision/acceptance
// ---------------------------------------------------------------------------------------
struct BenchResult {
    uint64_t draft_events = 0;
    uint64_t drafted_tokens = 0;
    uint64_t accepted_tokens = 0;
    uint64_t mtp_highconf_skips = 0;
    uint64_t backoff_skips = 0;
    double us_per_lookup = 0.0;
};

static BenchResult run_bench(const std::vector<int64_t>& corpus,
                             int min_depth, int32_t min_count, double min_conf,
                             bool use_mtp_prob_gate, double mtp_prob_max,
                             bool use_ema_guard, double ema_floor) {
    BenchResult r{};
    CpuSymbolSchemaTrieDrafter trie;
    TrieEmaBackoffState ema;
    // "MTP" mock: gives a 2-token draft. On prose-like regions it is often high-confident.
    // We model MTP prob as a deterministic function of position for reproducibility.
    auto mtp_prob_at = [&](size_t pos) -> std::pair<bool, double> {
        // Deterministic pseudo-prob: varies by position; ~40% are high-conf.
        const double p = static_cast<double>((pos * 37u + 11u) % 100u) / 100.0;
        return {true, p};
    };

    const double t0 = now_us();
    uint64_t lookups = 0;

    // Online: index prefix, then at each position try to draft.
    // We seed trie with the first 256 tokens as "prompt".
    const size_t seed_n = std::min<size_t>(256, corpus.size());
    trie.insert_sequence(corpus.data(), seed_n);
    for (size_t i = seed_n; i + 4 < corpus.size(); ++i) {
        // Decide if trie would be consulted (SpecSplice did not fire in this model).
        const auto [mtp_valid, mtp_p] = mtp_prob_at(i);
        bool skipped = false;
        if (use_ema_guard) {
            TrieEmaBackoffState snap = ema;
            if (trie_backoff_should_skip(snap)) {
                ema = snap;
                ++r.backoff_skips;
                skipped = true;
            } else {
                ema = snap; // unchanged when not in backoff
            }
        }
        if (!skipped && use_mtp_prob_gate && mtp_prob_blocks_trie(mtp_valid, mtp_p, mtp_prob_max)) {
            ++r.mtp_highconf_skips;
            skipped = true;
        }

        if (!skipped) {
            int64_t ctx[8];
            const size_t n_ctx = std::min<size_t>(8, i);
            for (size_t j = 0; j < n_ctx; ++j) ctx[j] = corpus[i - n_ctx + j];
            int64_t out[4] = {};
            const int k = trie.draft_continuation(ctx, static_cast<int>(n_ctx), out, 4, min_conf, min_depth, min_count);
            ++lookups;
            if (k > 0) {
                ++r.draft_events;
                r.drafted_tokens += static_cast<uint64_t>(k);
                int accepted = 0;
                for (int j = 0; j < k && (i + static_cast<size_t>(j)) < corpus.size(); ++j) {
                    if (out[j] == corpus[i + static_cast<size_t>(j)]) ++accepted;
                    else break; // speculative verification stops at first mismatch
                }
                r.accepted_tokens += static_cast<uint64_t>(accepted);
                if (use_ema_guard) {
                    trie_backoff_record(ema, k, accepted, ema_floor);
                }
            }
        }

        // Commit the actual next token (online learning, same as server).
        trie.append(corpus[i]);
    }
    const double dt = now_us() - t0;
    r.us_per_lookup = (lookups > 0) ? (dt / static_cast<double>(lookups)) : 0.0;
    return r;
}

void test_synthetic_benchmark() {
    std::mt19937 rng(42);

    // Build mixed corpus: 60% noisy prose, 40% recurring JSON/code.
    std::vector<int64_t> corpus;
    corpus.reserve(20000);

    // Recurring JSON/code patterns (deterministic, high reuse).
    const std::vector<std::vector<int64_t>> json_patterns = {
        {1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008}, // {"k":"v"}
        {2001, 2002, 2003, 2004, 2005, 2006},             // path/to/file
        {3001, 3002, 3003, 3004, 3005, 3006, 3007},       // fn(arg, arg)
        {4001, 4002, 4003, 4004, 4005},                   // "status":true
    };
    // Noisy prose: low-repetition token stream (many unique bigrams).
    // We use a large vocabulary and random-ish but deterministic transitions.
    auto emit_prose = [&](size_t n) {
        int64_t cur = 50000 + static_cast<int64_t>(rng() % 1000);
        for (size_t i = 0; i < n; ++i) {
            // Mostly advance through a large space with occasional repeats -> many 1/1 bigrams.
            const int step = 1 + static_cast<int>(rng() % 97);
            cur = 50000 + ((cur - 50000 + step) % 8000);
            // Occasional local noise token
            if ((rng() % 7) == 0) cur = 70000 + static_cast<int64_t>(rng() % 5000);
            corpus.push_back(cur);
        }
    };
    auto emit_json = [&](size_t n) {
        size_t emitted = 0;
        while (emitted < n) {
            const auto& pat = json_patterns[static_cast<size_t>(rng() % json_patterns.size())];
            for (int64_t t : pat) {
                corpus.push_back(t);
                ++emitted;
                if (emitted >= n) break;
            }
        }
    };

    // Interleave: chunks of prose and JSON/code.
    for (int block = 0; block < 40; ++block) {
        emit_prose(300);  // noisy prose
        emit_json(200);   // recurring JSON/code
    }
    // Total ~20000 tokens.
    check(corpus.size() >= 18000, "synthetic corpus has expected size");

    // Old config: W134-E live behavior (depth=1,count=1,conf=0.50, no mtp gate, no ema guard)
    const BenchResult oldr = run_bench(corpus, /*min_depth=*/1, /*min_count=*/1, /*min_conf=*/0.50,
                                       /*use_mtp_prob_gate=*/false, /*mtp_prob_max=*/0.75,
                                       /*use_ema_guard=*/false, /*ema_floor=*/0.60);
    // New config: W135-D (depth=2,count=2,conf=0.85 + MTP gate + EMA guard)
    const BenchResult newr = run_bench(corpus, /*min_depth=*/2, /*min_count=*/2, /*min_conf=*/0.85,
                                       /*use_mtp_prob_gate=*/true, /*mtp_prob_max=*/0.75,
                                       /*use_ema_guard=*/true, /*ema_floor=*/0.60);

    auto pct = [](uint64_t num, uint64_t den) -> double {
        return den ? (100.0 * static_cast<double>(num) / static_cast<double>(den)) : 0.0;
    };

    const double old_acc = pct(oldr.accepted_tokens, oldr.drafted_tokens);
    const double new_acc = pct(newr.accepted_tokens, newr.drafted_tokens);
    const double old_fire = pct(oldr.draft_events, corpus.size() - 256);
    const double new_fire = pct(newr.draft_events, corpus.size() - 256);

    std::printf("bench[SIM] corpus=%zu\n", corpus.size());
    std::printf("  old(d=1,c=1,conf=0.50,no_gate,no_ema): events=%llu drafted=%llu accepted=%llu accept=%.2f%% fire=%.2f%% mtp_skips=%llu backoff_skips=%llu us/lookup=%.3f\n",
                (unsigned long long)oldr.draft_events, (unsigned long long)oldr.drafted_tokens,
                (unsigned long long)oldr.accepted_tokens, old_acc, old_fire,
                (unsigned long long)oldr.mtp_highconf_skips, (unsigned long long)oldr.backoff_skips,
                oldr.us_per_lookup);
    std::printf("  new(d=2,c=2,conf=0.85,mtp_gate=0.75,ema=0.60): events=%llu drafted=%llu accepted=%llu accept=%.2f%% fire=%.2f%% mtp_skips=%llu backoff_skips=%llu us/lookup=%.3f\n",
                (unsigned long long)newr.draft_events, (unsigned long long)newr.drafted_tokens,
                (unsigned long long)newr.accepted_tokens, new_acc, new_fire,
                (unsigned long long)newr.mtp_highconf_skips, (unsigned long long)newr.backoff_skips,
                newr.us_per_lookup);

    // Assertions: new config must be strictly more precise and fire less on noisy corpus.
    check(oldr.drafted_tokens > 0, "old config drafts some tokens");
    check(newr.drafted_tokens > 0, "new config still drafts on recurring JSON/code");
    check(new_acc > old_acc, "new config has higher acceptance precision than old config");
    check(newr.drafted_tokens < oldr.drafted_tokens, "new config drafts fewer (less noisy) tokens than old config");
    check(newr.mtp_highconf_skips > 0, "MTP high-conf gate actually skips in mixed corpus");
    // New acceptance should be meaningfully better (the whole point of the fix).
    check(new_acc >= old_acc + 10.0, "new config improves acceptance by >=10 percentage points on noisy+JSON corpus");
    // New config should keep a sane fire rate (not zero).
    check(new_fire > 0.5, "new config still fires on recurring JSON/code regions");
    // Old config over-fires on noisy prose (low precision).
    check(old_acc < new_acc, "old config is less precise (noisy 1/1 bigrams)");
}

}  // namespace

int main() {
    // Keep default-OFF / default-value assertions independent of the harness environment.
    ::unsetenv("NEFON_B4_THREEWAY_DRAFT_FUSION");
    ::unsetenv("NEFON_B4_THREEWAY_MIN_DEPTH");
    ::unsetenv("NEFON_B4_THREEWAY_MIN_COUNT");
    ::unsetenv("NEFON_B4_THREEWAY_MIN_CONF");
    ::unsetenv("NEFON_B4_THREEWAY_MTP_PROB_MAX");
    ::unsetenv("NEFON_B4_THREEWAY_EMA_FLOOR");

    test_depth1_oneoff_rejected();
    test_depth2_recurring_chain_tvd0();
    test_mtp_highconf_skip();
    test_ema_backoff();
    test_settings_registry_w135d();
    test_synthetic_benchmark();

    std::printf("test_w135_d_threeway_precision_cpu: %d checks, %d fails\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
