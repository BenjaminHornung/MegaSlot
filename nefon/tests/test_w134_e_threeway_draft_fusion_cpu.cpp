// Wave-134-E: 3-Way Zero-VRAM Draft Fusion (SpecSplice -> CPU SymbolTrie -> FastMTP, M <= 12) +
// DSA Dead-Span mask + Calibrated DSA adaptive-K CPU regression tests (0% GPU, 0 external deps).
#include "nemochonk_w134_e_threeway_draft_fusion.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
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

// Mirrors NemoChonkEngine::BatchMtpDraftResult (int64_t draft_ids[MAX_BATCH_SLOTS][4], int draft_k[]).
struct MockDraft {
    int64_t draft_ids[4][4] = {};
    int draft_k[4] = {};
};

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__) || \
    (defined(__has_feature) && (__has_feature(address_sanitizer) || __has_feature(undefined_sanitizer)))
inline constexpr bool kSanitized = true;
#else
inline constexpr bool kSanitized = false;
#endif

// ---------------------------------------------------------------------------------------
// (A) CpuSymbolSchemaTrieDrafter
// ---------------------------------------------------------------------------------------

void test_trie_basics() {
    const std::vector<int64_t> seq{1, 2, 3, 1, 2, 3, 1, 2, 3};
    CpuSymbolSchemaTrieDrafter trie;
    trie.insert_sequence(seq.data(), seq.size());
    int32_t out[4] = {};
    const int k = trie.draft_continuation_raw(out, 4);
    check(k == 4 && out[0] == 1 && out[1] == 2 && out[2] == 3 && out[3] == 1, "trie drafts 1,2,3,1 after ...1,2,3");
    check(trie.draft_continuation_raw(out, 1) == 1 && out[0] == 1, "k_max = 1 is respected");
    check(trie.draft_continuation_raw(out, 0) == 0, "k_max = 0 drafts nothing");
    check(trie.draft_continuation_raw(out, 4) == k, "deterministic across repeated lookups");

    // Deterministic tie-break: after 5 both 7 and 9 were seen once -> smaller id wins.
    CpuSymbolSchemaTrieDrafter tie;
    const std::vector<int64_t> ts{9, 5, 7, 5, 9};
    tie.insert_sequence(ts.data(), ts.size());
    const int64_t ctx5[1] = {5};
    int64_t o[4] = {};
    check(tie.draft_continuation(ctx5, 1, o, 4) >= 1 && o[0] == 7, "tie -> smaller token id");

    // Explicit context is newest-last and overrides the internal tail.
    const int64_t ctx123[3] = {1, 2, 3};
    check(trie.draft_continuation(ctx123, 3, o, 4) == 4 && o[0] == 1 && o[1] == 2, "explicit ctx newest-last");
    const int64_t ctx_unknown[1] = {777};
    check(trie.draft_continuation(ctx_unknown, 1, o, 4) == 0, "unknown context drafts nothing");
    check(trie.lookup_node(ctx123, 3) >= 0 && trie.lookup_node(ctx_unknown, 1) < 0, "lookup_node parity");
    int64_t tl[8] = {};
    check(trie.tail(tl, 8) == 8 && tl[7] == 3 && tl[0] == 2, "internal tail snapshot (newest last)");

    // Recurrence gate: all-distinct tokens never grow contexts deeper than gated_depth - 1.
    CpuSymbolSchemaTrieDrafter distinct;
    std::vector<int64_t> uniq(200);
    for (int i = 0; i < 200; ++i) uniq[static_cast<size_t>(i)] = 1000 + i;
    distinct.insert_sequence(uniq.data(), uniq.size());
    check(distinct.max_depth_seen() == kTrieGatedDepth - 1, "all-distinct corpus stops at gated_depth - 1");
    CpuSymbolSchemaTrieDrafter repeated;
    std::vector<int64_t> rep;
    for (int r = 0; r < 12; ++r) {
        for (int i = 0; i < 9; ++i) rep.push_back(2000 + i);
    }
    repeated.insert_sequence(rep.data(), rep.size());
    check(repeated.max_depth_seen() > kTrieGatedDepth - 1, "recurring chains grow past the gate");

    // Chain drafting from recurring symbol chains (9-token identifier chain).
    int64_t chain[4] = {};
    const int64_t ctx_chain[8] = {2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007};
    const int kc = repeated.draft_continuation(ctx_chain, 8, chain, 4);
    check(kc == 4 && chain[0] == 2008 && chain[1] == 2000 && chain[2] == 2001 && chain[3] == 2002,
          "symbol chain continues deterministically");

    // Phase barrier: never cross [/THINK]/[EOS]/stop tokens.
    CpuSymbolSchemaTrieDrafter bar;
    const std::vector<int64_t> bs{4, 5, 6, 3, 4, 5, 6, 3, 4, 5, 6};  // 3 == [/THINK] inside the loop
    bar.insert_sequence(bs.data(), bs.size());
    int64_t bo[4] = {};
    check(bar.draft_continuation(bo, 4, -1, -1, -1) == 4 && bo[0] == 3 && bo[1] == 4, "raw chain crosses 3");
    check(bar.draft_continuation(bo, 4, -1, 3, -1) == 0, "barrier: [/THINK] as the first draft token -> k = 0");
    check(bar.draft_continuation(bo, 4, -1, -1, 4) == 1 && bo[0] == 3, "barrier truncates BEFORE the [EOS]-labelled 4");
    const int64_t ctx65[2] = {6, 5};
    int64_t raw[4] = {};
    check(bar.draft_continuation(ctx65, 2, raw, 4) == 4 && raw[0] == 6 && raw[1] == 3 && raw[2] == 4, "explicit raw chain");
    check(bar.draft_continuation(ctx65, 2, bo, 4, -1, 3, -1) == 1 && bo[0] == 6, "barrier truncates BEFORE [/THINK] (ctx)");
    check(bar.draft_continuation(ctx65, 2, bo, 4, -1, -1, 6) == 0, "barrier: [EOS] at the front -> k = 0");
    check(bar.draft_continuation(ctx65, 2, bo, 4, -1, -1, -1, [](int64_t t) { return t == 4; }) == 2 &&
              bo[0] == 6 && bo[1] == 3,
          "barrier: extra stop token truncates before the stop");
    int32_t ids[3] = {7, 8, 9};
    check(phase_barrier(ids, 3, -1, 8, -1) == 1 && phase_barrier(ids, 3, 9, -1, -1) == 2 &&
              phase_barrier(ids, 3, -1, -1, -1) == 3 && phase_barrier(ids, 3, -1, -1, -1, [](int64_t t) { return t == 9; }) == 2 &&
              phase_barrier(nullptr, 3, -1, -1, -1) == 0 && phase_barrier(ids, 0, -1, -1, -1) == 0,
          "phase_barrier semantics == apply_speculative_phase_barrier");

    // Capacity overflow freezes fail-closed: no crash, deterministic answers, bounded counts.
    TrieConfig tiny{};
    tiny.node_cap = 4;
    tiny.out_cap = 8;
    CpuSymbolSchemaTrieDrafter small(tiny);
    std::vector<int64_t> many(500);
    for (int i = 0; i < 500; ++i) many[static_cast<size_t>(i)] = 10'000 + i;
    small.insert_sequence(many.data(), many.size());
    check(small.overflowed(), "tiny trie reports overflow");
    check(small.node_count() <= tiny.node_cap && small.out_count() <= tiny.out_cap, "caps are honoured");
    const int32_t a1 = small.draft_continuation_raw(out, 4);
    const int32_t first = out[0];
    const int32_t a2 = small.draft_continuation_raw(out, 4);
    check(a1 == a2 && out[0] == first, "frozen trie answers deterministically");
    int64_t tl8[8] = {};
    check(small.tail(tl8, 8) == 8 && tl8[7] == 10'499, "tail keeps tracking after the freeze");
    small.reset();
    check(!small.overflowed() && small.node_count() == 1 && small.out_count() == 0 && small.draft_continuation_raw(out, 4) == 0,
          "reset restores a fresh trie");

    // Memory: default drafter stays compact (< 6 MiB per slot).
    check(trie.memory_bytes() > 0 && trie.memory_bytes() < 6ull * 1024 * 1024, "default trie memory < 6 MiB");
    check(trie.tokens_seen() == seq.size(), "tokens_seen counts appended tokens");
    // Negative tokens are skipped defensively.
    trie.append(-7);
    check(trie.tokens_seen() == seq.size(), "negative token skipped");

    // insert_symbol (CONTRACT_10 API parity): weighted chain registration.
    CpuSymbolSchemaTrieDrafter sym;
    const int64_t path[4] = {3000, 3001, 3002, 3003};
    sym.insert_symbol(path, 4, 1);
    const int64_t ctx_p[2] = {3001, 3002};
    check(sym.draft_continuation(ctx_p, 2, o, 4) == 1 && o[0] == 3003, "insert_symbol registers the chain");
    check(CpuSymbolSchemaTrieDrafter{}.node_count() == 1, "fresh trie has only the root");
}

// ---------------------------------------------------------------------------------------
// (B) ThreeWayDraftFusionController: cascade priority + M <= 12 cliff
// ---------------------------------------------------------------------------------------

void test_cascade_priority() {
    MockDraft d{};
    // slot 0: SpecSplice hit (k=3) -> keep, trie must not even be queried.
    d.draft_k[0] = 3;
    d.draft_ids[0][0] = 90; d.draft_ids[0][1] = 91; d.draft_ids[0][2] = 92;
    // slot 1: trie fills the exact shape -> Trie.
    d.draft_k[1] = 3;
    d.draft_ids[1][0] = 80; d.draft_ids[1][1] = 81; d.draft_ids[1][2] = 82;
    // slot 2: trie front (1 tok) + FastMTP pad -> TriePlusMtp.
    d.draft_k[2] = 3;
    d.draft_ids[2][0] = 70; d.draft_ids[2][1] = 71; d.draft_ids[2][2] = 72;
    // slot 3: no trie hit -> Mtp untouched.
    d.draft_k[3] = 2;
    d.draft_ids[3][0] = 60; d.draft_ids[3][1] = 61;
    const int splice_k[4] = {3, 0, 0, 0};
    FusionTelemetry tel;
    int lookups[4] = {};
    const FusionStep st = fuse_step(d, 4, splice_k, [&](int b, int old_k, int32_t* out) {
        ++lookups[b];
        if (b == 1) { out[0] = 1; out[1] = 2; out[2] = 3; return 3; }  // exact shape
        if (b == 2) { out[0] = 5; return 1; }                          // short -> padded
        if (b == 3) return 0;                                           // miss
        out[0] = 9; out[1] = 9; out[2] = 9; out[3] = 9;
        return old_k + 7;  // over-long answer is clamped to old_k by the controller
    }, tel);
    check(st.rows_ok && st.rows_before == 11 && st.rows_after == 11, "rows preserved (11 <= 12)");
    check(st.slot[0].source == DraftSource::Splice && lookups[0] == 0, "slot 0: SpecSplice priority, no trie query");
    check(d.draft_ids[0][0] == 90 && d.draft_ids[0][1] == 91 && d.draft_ids[0][2] == 92, "slot 0: splice draft untouched");
    check(st.slot[1].source == DraftSource::Trie && st.slot[1].trie_k == 3, "slot 1: Trie fills exact shape");
    check(d.draft_ids[1][0] == 1 && d.draft_ids[1][1] == 2 && d.draft_ids[1][2] == 3, "slot 1: trie tokens at the front");
    check(st.slot[2].source == DraftSource::TriePlusMtp && st.slot[2].trie_k == 1, "slot 2: TriePlusMtp");
    check(d.draft_ids[2][0] == 5 && d.draft_ids[2][1] == 71 && d.draft_ids[2][2] == 72, "slot 2: FastMTP pads [1..2]");
    check(st.slot[3].source == DraftSource::Mtp && d.draft_ids[3][0] == 60 && d.draft_ids[3][1] == 61, "slot 3: FastMTP kept");
    check(d.draft_k[0] == 3 && d.draft_k[1] == 3 && d.draft_k[2] == 3 && d.draft_k[3] == 2, "draft_k never changes");
    check(tel.trie_slots.load() == 2 && tel.trie_drafted.load() == 4 && tel.trie_plus_mtp_slots.load() == 1,
          "telemetry: trie_slots=2, trie_drafted=4, trie_plus_mtp_slots=1");
    record_acceptance(st, 0, 3, tel);
    record_acceptance(st, 1, 2, tel);
    record_acceptance(st, 2, 9, tel);  // clamped to trie_k = 1
    check(tel.trie_accepted.load() == 3, "telemetry: accepted counts only trie slots, clamped to trie_k");

    // Over-long trie answers are clamped to the exact MTP shape (never expands M).
    MockDraft e{};
    e.draft_k[0] = 2;
    e.draft_ids[0][0] = 1; e.draft_ids[0][1] = 2;
    const int zero[1] = {0};
    FusionTelemetry t2;
    const FusionStep st2 = fuse_step(e, 1, zero, [&](int, int, int32_t* out) { out[0] = 7; out[1] = 8; out[2] = 9; return 3; }, t2);
    check(st2.slot[0].source == DraftSource::Trie && st2.slot[0].trie_k == 2 && e.draft_k[0] == 2 &&
              e.draft_ids[0][0] == 7 && e.draft_ids[0][1] == 8, "k_trie clamped to old_k");

    // draft_k == 0 slots (forced tokens / slot_max_k = 0) are never queried and stay None.
    MockDraft f{};
    f.draft_k[0] = 0;
    int called = 0;
    const FusionStep st3 = fuse_step(f, 1, zero, [&](int, int, int32_t*) { ++called; return 4; }, t2);
    check(st3.slot[0].source == DraftSource::None && called == 0 && f.draft_k[0] == 0, "draft_k = 0 -> None, no query");

    // Pure per-slot API.
    MockDraft g{};
    g.draft_k[0] = 3;
    const int32_t tr[3] = {11, 12, 13};
    check(fuse_slot(g, 0, 0, 2, tr).source == DraftSource::TriePlusMtp && g.draft_ids[0][0] == 11 && g.draft_ids[0][1] == 12,
          "fuse_slot front-splices k_trie tokens");
    check(fuse_slot(g, 0, 1, 3, tr).source == DraftSource::Splice && g.draft_ids[0][0] == 11, "fuse_slot splice priority");
    check(fuse_slot(g, 0, 0, 0, nullptr).source == DraftSource::Mtp, "fuse_slot mtp fallback");
    check(std::string_view(draft_source_name(DraftSource::TriePlusMtp)) == "trie_plus_mtp" &&
              std::string_view(draft_source_name(DraftSource::Trie)) == "symbol_trie" &&
              std::string_view(draft_source_name(DraftSource::Splice)) == "specsplice" &&
              std::string_view(draft_source_name(DraftSource::Mtp)) == "fastmtp" &&
              std::string_view(draft_source_name(DraftSource::None)) == "none",
          "source names match CONTRACT_11");
}

void test_m_cap_cliff() {
    check(m_cap_ok(4, 3) && !m_cap_ok(4, 4), "B=4: K=3 (M=12) ok, K=4 (M=16) is a KILL");
    check(m_cap_ok(3, 4) && m_cap_ok(2, 4) && m_cap_ok(4, 2) && m_cap_ok(1, 12), "other B*K combos within 12");
    check(!m_cap_ok(2, 7) && !m_cap_ok(3, 5) && !m_cap_ok(4, -1) && !m_cap_ok(-1, 1), "B*K above 12 or negative rejected");
    check(rows_within_cap(12) && !rows_within_cap(13) && rows_within_cap(8, 8) && !rows_within_cap(9, 8),
          "rows_within_cap honours min(m_cap, 12)");

    // 13 packed rows -> HARD cliff: nothing fused, drafts untouched, telemetry untouched.
    MockDraft d{};
    const int ks[4] = {4, 3, 3, 3};
    for (int b = 0; b < 4; ++b) {
        d.draft_k[b] = ks[b];
        for (int j = 0; j < ks[b]; ++j) d.draft_ids[b][j] = 100 * (b + 1) + j;
    }
    const MockDraft before = d;
    const int splice0[4] = {0, 0, 0, 0};
    FusionTelemetry tel;
    int called = 0;
    FusionStep st = fuse_step(d, 4, splice0, [&](int, int, int32_t*) { ++called; return 2; }, tel);
    check(!st.rows_ok && st.rows_before == 13 && called == 0, "13 rows -> fail-closed, trie never queried");
    check(std::equal(&d.draft_k[0], &d.draft_k[4], &before.draft_k[0]) &&
              std::equal(&d.draft_ids[0][0], &d.draft_ids[0][0] + 16, &before.draft_ids[0][0]),
          "13 rows -> drafts byte-identical");
    for (int b = 0; b < 4; ++b) check(st.slot[static_cast<size_t>(b)].source == DraftSource::Mtp, "13 rows -> source Mtp");
    check(tel.trie_slots.load() == 0 && tel.trie_drafted.load() == 0, "13 rows -> telemetry untouched");

    // 12 rows with ragged K (4,4,2,2): fused, exact shape preserved.
    MockDraft r{};
    const int rk[4] = {4, 4, 2, 2};
    for (int b = 0; b < 4; ++b) {
        r.draft_k[b] = rk[b];
        for (int j = 0; j < rk[b]; ++j) r.draft_ids[b][j] = 7;
    }
    st = fuse_step(r, 4, splice0, [&](int, int old_k, int32_t* out) {
        for (int j = 0; j < old_k; ++j) out[j] = 1 + j;
        return old_k;
    }, tel);
    check(st.rows_ok && st.rows_after == 12, "ragged 12 rows fused");
    check(r.draft_k[0] == 4 && r.draft_k[1] == 4 && r.draft_k[2] == 2 && r.draft_k[3] == 2, "ragged shape preserved");
    check(r.draft_ids[0][0] == 1 && r.draft_ids[3][1] == 2, "ragged rows carry trie tokens");

    // m_cap below 12 is honoured (min(m_cap, 12)): 3 slots x 3 drafts = 9 rows > 8.
    MockDraft h{};
    h.draft_k[0] = 3;
    h.draft_k[1] = 3;
    h.draft_k[2] = 3;
    st = fuse_step(h, 3, splice0, [&](int, int, int32_t*) { return 1; }, tel, 8);
    check(!st.rows_ok && h.draft_ids[0][0] == 0, "rows above m_cap=8 fail closed");
    // A malformed per-slot draft count (K > 4 cannot exist in BatchMtpDraftResult) fails closed too.
    MockDraft bad_k{};
    bad_k.draft_k[0] = 5;
    st = fuse_step(bad_k, 1, splice0, [&](int, int, int32_t*) { return 1; }, tel);
    check(!st.rows_ok && bad_k.draft_ids[0][0] == 0, "draft_k > 4 fails closed");

    // B > 4 is rejected outright.
    MockDraft b5{};
    b5.draft_k[0] = 1;
    st = fuse_step(b5, 5, splice0, [&](int, int, int32_t*) { return 1; }, tel);
    check(!st.rows_ok, "B=5 rejected");
    check(draft_rows(h, 3) == 9 && draft_rows(b5, 1) == 1, "draft_rows sums per-slot k");
}

// ---------------------------------------------------------------------------------------
// TVD = 0: exact-verify parity of the fused pipeline against pure autoregressive decoding (64 seeds)
// ---------------------------------------------------------------------------------------

struct Target {
    static constexpr int kV = 96;
    std::vector<int64_t> next;  // next[prev2 * V + prev1] = greedy argmax (deterministic target)
    explicit Target(unsigned seed) : next(static_cast<size_t>(kV) * kV) {
        std::mt19937 rng(seed * 7919u + 13u);
        for (int64_t p2 = 0; p2 < kV; ++p2) {
            for (int64_t p1 = 0; p1 < kV; ++p1) {
                int64_t t;
                if (p1 < 24) {
                    t = (p1 + 1) % 24;  // structured "key" sub-vocabulary (cycle)
                } else if (p1 < 48) {
                    t = 24 + static_cast<int64_t>(rng() % 24);  // "value" tokens, fixed per (p2, p1)
                } else {
                    t = 48 + ((p1 * 7 + p2 * 3 + static_cast<int64_t>(seed)) % 48);  // deterministic mix
                }
                next[static_cast<size_t>(p2 * kV + p1)] = t;
            }
        }
    }
    [[nodiscard]] int64_t operator()(int64_t p2, int64_t p1) const { return next[static_cast<size_t>(p2 * kV + p1)]; }
};

struct SimStats {
    uint64_t trie_slots = 0, trie_drafted = 0, trie_accepted = 0, steps = 0, mtp_only_steps = 0;
};

// One B=1 slot decoded for 400 tokens. fusion=false: no drafts at all (pure argmax reference).
// fusion=true: FastMTP mock drafts (2 tokens: a deliberately imperfect proposal) fused through the REAL
// fuse_step with the REAL CpuSymbolSchemaTrieDrafter; every draft token is verified against the exact
// target, the first mismatch emits the target token (bonus), exactly like forward_batch_verify.
std::vector<int64_t> simulate(unsigned seed, bool fusion, SimStats* stats) {
    const Target tgt(seed);
    std::mt19937 rng(seed * 31u + 7u);
    // Prompt: follow the target from a random (p2, p1) with occasional random jumps.
    std::vector<int64_t> prompt;
    prompt.reserve(1500);
    int64_t p2 = static_cast<int64_t>(rng() % Target::kV);
    int64_t p1 = static_cast<int64_t>(rng() % Target::kV);
    prompt.push_back(p2);
    prompt.push_back(p1);
    for (size_t i = 2; i < 1500; ++i) {
        int64_t t = tgt(p2, p1);
        if (rng() % 50 == 0) t = static_cast<int64_t>(rng() % Target::kV);
        prompt.push_back(t);
        p2 = p1;
        p1 = t;
    }
    CpuSymbolSchemaTrieDrafter trie;
    trie.insert_sequence(prompt.data(), prompt.size());
    FusionTelemetry tel;
    std::vector<int64_t> out;
    out.reserve(400);
    const int splice0[1] = {0};
    while (out.size() < 400) {
        MockDraft d;
        FusionStep st{};
        if (fusion) {
            d.draft_k[0] = 2;
            // FastMTP mock: right token with p=0.6, else a plausible-but-wrong token.
            d.draft_ids[0][0] = (rng() % 10 < 6) ? tgt(p2, p1) : (tgt(p2, p1) + 1) % Target::kV;
            d.draft_ids[0][1] = (rng() % 10 < 4) ? tgt(p1, tgt(p2, p1)) : (tgt(p1, tgt(p2, p1)) + 2) % Target::kV;
            st = fuse_step(d, 1, splice0, [&](int, int old_k, int32_t* o) { return trie.draft_continuation_raw(o, old_k); }, tel);
            if (st.slot[0].source == DraftSource::Mtp && stats) ++stats->mtp_only_steps;
        }
        int n_acc = 0;
        for (int j = 0; j < d.draft_k[0]; ++j) {
            const int64_t y = tgt(p2, p1);
            if (d.draft_ids[0][j] != y) break;
            out.push_back(y);
            p2 = p1;
            p1 = y;
            ++n_acc;
            if (out.size() >= 400) break;
        }
        if (out.size() < 400) {
            const int64_t y = tgt(p2, p1);  // bonus / correction token
            out.push_back(y);
            p2 = p1;
            p1 = y;
        }
        if (fusion) record_acceptance(st, 0, n_acc, tel);
    }
    if (stats) {
        stats->trie_slots = tel.trie_slots.load();
        stats->trie_drafted = tel.trie_drafted.load();
        stats->trie_accepted = tel.trie_accepted.load();
        stats->steps = out.size();
    }
    return out;
}

void test_tvd0_parity_64_seeds() {
    SimStats agg{};
    for (unsigned seed = 0; seed < 64; ++seed) {
        SimStats st{};
        const std::vector<int64_t> ref = simulate(seed, false, nullptr);
        const std::vector<int64_t> fused = simulate(seed, true, &st);
        check(ref.size() == 400 && fused == ref, "fused pipeline == pure autoregressive output (TVD = 0)");
        check(st.trie_accepted <= st.trie_drafted, "accepted <= drafted");
        agg.trie_slots += st.trie_slots;
        agg.trie_drafted += st.trie_drafted;
        agg.trie_accepted += st.trie_accepted;
        agg.mtp_only_steps += st.mtp_only_steps;
    }
    std::printf("tvd0: 64 seeds, trie_slots=%llu trie_drafted=%llu trie_accepted=%llu mtp_only_steps=%llu\n",
                static_cast<unsigned long long>(agg.trie_slots), static_cast<unsigned long long>(agg.trie_drafted),
                static_cast<unsigned long long>(agg.trie_accepted), static_cast<unsigned long long>(agg.mtp_only_steps));
    check(agg.trie_slots > 0 && agg.trie_drafted > 0, "the trie actually fired in the TVD=0 simulation (meaningful test)");
    check(agg.trie_slots + agg.mtp_only_steps > 0, "every fused step is either trie-sourced or Mtp-only");
}

// ---------------------------------------------------------------------------------------
// Fixture: code-like corpus with repeated identifiers / paths / JSON keys.
// ---------------------------------------------------------------------------------------

struct Fixture {
    std::vector<int64_t> corpus;
    int64_t next_id = 1000;
};

Fixture make_fixture(unsigned seed, size_t n_tokens) {
    std::mt19937 rng(seed);
    Fixture fx;
    // 24 identifiers (2-3 tokens each), 16 paths (3 tokens), 24 JSON keys (1-2 tokens), 12 values.
    std::vector<std::vector<int64_t>> idents, paths, keys, values;
    auto mk = [&](int len) {
        std::vector<int64_t> v(static_cast<size_t>(len));
        for (int64_t& t : v) t = fx.next_id++;
        return v;
    };
    for (int i = 0; i < 24; ++i) idents.push_back(mk(2 + static_cast<int>(rng() % 2)));
    for (int i = 0; i < 16; ++i) paths.push_back(mk(3));
    for (int i = 0; i < 24; ++i) keys.push_back(mk(1 + static_cast<int>(rng() % 2)));
    for (int i = 0; i < 12; ++i) values.push_back(mk(1));
    const int64_t dot = fx.next_id++, lparen = fx.next_id++, rparen = fx.next_id++, lbrace = fx.next_id++,
                rbrace = fx.next_id++, colon = fx.next_id++, comma = fx.next_id++, quote = fx.next_id++,
                newline = fx.next_id++, kw_return = fx.next_id++, kw_if = fx.next_id++, eq = fx.next_id++,
                lbracket = fx.next_id++, rbracket = fx.next_id++;
    auto emit = [&](const std::vector<int64_t>& v) { fx.corpus.insert(fx.corpus.end(), v.begin(), v.end()); };
    while (fx.corpus.size() < n_tokens) {
        const int kind = static_cast<int>(rng() % 6);
        if (kind == 0) {  // path . ident ( args )
            emit(paths[static_cast<size_t>(rng() % paths.size())]);
            fx.corpus.push_back(dot);
            emit(idents[static_cast<size_t>(rng() % idents.size())]);
            fx.corpus.push_back(lparen);
            emit(idents[static_cast<size_t>(rng() % idents.size())]);
            fx.corpus.push_back(comma);
            emit(idents[static_cast<size_t>(rng() % idents.size())]);
            fx.corpus.push_back(rparen);
        } else if (kind == 1) {  // { "key": value, "key": value }
            fx.corpus.push_back(lbrace);
            for (int j = 0; j < 3; ++j) {
                fx.corpus.push_back(quote);
                emit(keys[static_cast<size_t>(rng() % keys.size())]);
                fx.corpus.push_back(quote);
                fx.corpus.push_back(colon);
                emit(values[static_cast<size_t>(rng() % values.size())]);
                fx.corpus.push_back(comma);
            }
            fx.corpus.push_back(rbrace);
            fx.corpus.push_back(newline);
        } else if (kind == 2) {  // if ( ident == value ) return ident ;
            fx.corpus.push_back(kw_if);
            fx.corpus.push_back(lparen);
            emit(idents[static_cast<size_t>(rng() % idents.size())]);
            fx.corpus.push_back(eq);
            emit(values[static_cast<size_t>(rng() % values.size())]);
            fx.corpus.push_back(rparen);
            fx.corpus.push_back(kw_return);
            emit(idents[static_cast<size_t>(rng() % idents.size())]);
            fx.corpus.push_back(newline);
        } else if (kind == 3) {  // ident [ value ]
            emit(idents[static_cast<size_t>(rng() % idents.size())]);
            fx.corpus.push_back(lbracket);
            emit(values[static_cast<size_t>(rng() % values.size())]);
            fx.corpus.push_back(rbracket);
        } else if (kind == 4) {  // ident = ident . ident
            emit(idents[static_cast<size_t>(rng() % idents.size())]);
            fx.corpus.push_back(eq);
            emit(idents[static_cast<size_t>(rng() % idents.size())]);
            fx.corpus.push_back(dot);
            emit(idents[static_cast<size_t>(rng() % idents.size())]);
            fx.corpus.push_back(newline);
        } else {  // noise tokens (unique) to exercise the recurrence gate
            fx.corpus.push_back(fx.next_id++);
        }
    }
    fx.corpus.resize(n_tokens);
    return fx;
}

void test_microbenchmark_and_lift(bool latency_gate, bool build_gate) {
    const size_t n = 16384;
    const Fixture fx = make_fixture(11, n);
    CpuSymbolSchemaTrieDrafter trie;
    const double t0 = now_us();
    trie.insert_sequence(fx.corpus.data(), fx.corpus.size());
    const double build_us = now_us() - t0;
    check(!trie.overflowed(), "16K-token fixture fits the default caps (no freeze)");
    std::printf("bench: index 16384 tokens in %.3f ms (nodes=%d outs=%d mem=%.2f MiB, sanitized=%d)\n",
                build_us / 1000.0, trie.node_count(), trie.out_count(),
                static_cast<double>(trie.memory_bytes()) / (1024.0 * 1024.0), kSanitized ? 1 : 0);
    if (build_gate) check(build_us < 3000.0, "indexing 16K prompt tokens < 3 ms (one-time CPU work)");

    // Lookup microbenchmark: 200K random positions, best of 3 batches (CPU 7950X3D host).
    std::mt19937 rng(4242);
    constexpr int kLookups = 200000;
    std::vector<int32_t> pos(static_cast<size_t>(kLookups));
    for (int i = 0; i < kLookups; ++i) pos[static_cast<size_t>(i)] = 8 + static_cast<int32_t>(rng() % (static_cast<int>(n) - 8));
    int64_t out[4] = {};
    double best = 1e30;
    int sink = 0;
    for (int rep = 0; rep < 3; ++rep) {
        const double t1 = now_us();
        for (int i = 0; i < kLookups; ++i) {
            int64_t ctx[8];
            const size_t p = static_cast<size_t>(pos[static_cast<size_t>(i)]);
            for (int j = 0; j < 8; ++j) ctx[j] = fx.corpus[p - 8 + static_cast<size_t>(j)];
            sink += trie.draft_continuation(ctx, 8, out, 4);
        }
        best = std::min(best, (now_us() - t1) / kLookups);
    }
    check(sink > 0, "microbenchmark produced drafts");
    std::printf("bench: %.3f us/lookup (best of 3 x %d, sanitized=%d)\n", best, kLookups, kSanitized ? 1 : 0);
    if (latency_gate) check(best < 5.0, "SymbolTrie lookup < 5 us on 7950X3D");

    // Hit-rate lift on the fixture: SpecSplice proxy (exact 4-gram anchor seen earlier, the condition
    // b4_splice needs for k >= 2) vs SymbolTrie (deepest confident suffix, min_confidence 0.5).
    int trie_hit = 0, trie_ok = 0, splice_hit = 0, positions = 0;
    std::set<std::array<int64_t, 4>> seen4;
    CpuSymbolSchemaTrieDrafter online;
    for (size_t p = 0; p < n; ++p) {
        if (p >= 8 && p + 1 < n) {
            ++positions;
            int64_t o[4] = {};
            const int k = online.draft_continuation(fx.corpus.data() + p - 8, 8, o, 4);
            if (k >= 1) {
                ++trie_hit;
                if (o[0] == fx.corpus[p]) ++trie_ok;
            }
            if (p >= 4) {
                std::array<int64_t, 4> g{};
                for (int j = 0; j < 4; ++j) g[static_cast<size_t>(j)] = fx.corpus[p - 4 + static_cast<size_t>(j)];
                if (seen4.count(g)) ++splice_hit;
                seen4.insert(g);
            }
        }
        online.append(fx.corpus[p]);
    }
    const double trie_rate = static_cast<double>(trie_hit) / positions;
    const double splice_rate = static_cast<double>(splice_hit) / positions;
    const double acc = trie_hit ? static_cast<double>(trie_ok) / trie_hit : 0.0;
    std::printf("fixture: positions=%d specsplice_proxy_hit=%.3f%% symboltrie_hit=%.3f%% lift=%.2fx first_tok_acc=%.3f%%\n",
                positions, 100.0 * splice_rate, 100.0 * trie_rate, splice_rate > 0 ? trie_rate / splice_rate : 0.0,
                100.0 * acc);
    check(positions > 16000 && trie_hit > splice_hit, "SymbolTrie hits strictly more positions than the 4-gram splice proxy");
}

// ---------------------------------------------------------------------------------------
// (C1) DSADeadSpanMaskManager
// ---------------------------------------------------------------------------------------

void test_deadspan() {
    static_assert(DSADeadSpanMaskManager::bytes_for_tokens(kDsa512KTokens, kDsaBlockTokens) == 256);
    static_assert(DSADeadSpanMaskManager::bytes_for_slots(4, kDsa512KTokens, kDsaBlockTokens) == 1024);
    DSADeadSpanMaskManager m(kDsa512KTokens, kDsaBlockTokens, /*system_pin_blocks=*/1, /*recent_keep_blocks=*/4);
    check(m.n_blocks() == 2048 && m.bytes_per_slot() == 256, "512K -> 2048 blocks -> 256 B/slot");
    check(m.capacity_ok() && m.total_bytes() == 256, "single slot total bytes");
    check(DSADeadSpanMaskManager(kDsa512KTokens, kDsaBlockTokens, 0, 1, kDsaMaxTotalTokens, 4).total_bytes() == 1024,
          "B=4 slots -> 1 KiB");
    check(DSADeadSpanMaskManager(6200001).capacity_ok() == false, "capacity overflow detected");
    check(DSADeadSpanMaskManager(6200001).set_dead_spans(nullptr, 0) == DeadSpanStatus::CapacityOverflow,
          "capacity overflow fail-closed");
    check(m.prefix_cache_hit_pct() == 100.0 && !m.prefix_cache_invalidated(), "0 prefix-cache invalidation / 100 % hit");

    // Fully dead blocks only; partial blocks stay unmasked.
    check(m.add_dead_span(256, 512) == DeadSpanStatus::Ok && m.dead_block_count() == 1 && m.is_dead_block(1),
          "[256,512) -> block 1 dead");
    check(m.add_dead_span(1500, 1600) == DeadSpanStatus::Ok && m.dead_block_count() == 1, "partial block stays unmasked");
    check(m.add_dead_span(512, 1024) == DeadSpanStatus::Ok && m.is_dead_block(2) && m.is_dead_block(3),
          "[512,1024) -> blocks 2,3 dead");
    check(m.add_dead_span(0, 256) == DeadSpanStatus::Ok && m.is_dead_block(0) && !m.is_effectively_masked(0),
          "system-pin block is dead-but-protected");
    check(m.add_dead_span(2043 * 256, 2044 * 256) == DeadSpanStatus::Ok && m.is_effectively_masked(2043),
          "block 2043 dead + unprotected");
    check(m.is_protected_block(2044) && m.is_protected_block(2047) && !m.is_protected_block(2043),
          "recent window [2044,2048) protected");
    check(m.is_effectively_masked(1) && m.is_effectively_masked(2), "unprotected dead blocks are effectively masked");
    const auto dead = m.dead_blocks();
    check(dead.size() == 5 && dead[0] == 0 && dead[4] == 2043, "dead_blocks enumeration");
    m.clear_dead_spans();
    check(m.dead_block_count() == 0 && m.dead_spans().empty(), "clear resets the mask");

    // Adjacent spans merge to a fully dead block.
    DSADeadSpanMaskManager adj(kDsa512KTokens);
    check(adj.add_dead_span(256, 300) == DeadSpanStatus::Ok && adj.dead_block_count() == 0, "partial alone: nothing");
    check(adj.add_dead_span(300, 512) == DeadSpanStatus::Ok && adj.is_dead_block(1), "adjacent spans merge -> block 1 dead");

    // Validation (CONTRACT_10 kill gates).
    DSADeadSpanMaskManager v(kDsa512KTokens);
    const DeadSpan neg{-5, 100}, rev{300, 200}, oob{0, 524289}, ov1{0, 300}, ov2{200, 400}, ok1{0, 256}, ok2{300, 556};
    const DeadSpan pair_ov[2] = {ov1, ov2};
    const DeadSpan pair_ok[2] = {ok1, ok2};
    check(v.add_dead_spans(&neg, 1) == DeadSpanStatus::InvalidSpan, "negative span rejected");
    check(v.add_dead_spans(&rev, 1) == DeadSpanStatus::ReversedSpan, "reversed span rejected");
    check(v.add_dead_spans(&oob, 1) == DeadSpanStatus::OutOfBounds, "out-of-bounds span rejected");
    check(v.add_dead_spans(pair_ov, 2) == DeadSpanStatus::Overlap, "overlapping spans rejected");
    check(v.add_dead_spans(nullptr, 0) == DeadSpanStatus::EmptySpans, "empty add rejected");
    check(v.dead_spans().empty(), "rejected spans never commit");
    check(v.set_dead_spans(pair_ok, 2) == DeadSpanStatus::Ok && v.dead_block_count() == 1, "set_dead_spans accepts disjoint spans");
    check(v.add_dead_spans(&ov1, 1) == DeadSpanStatus::Overlap, "overlap against existing spans rejected");
    check(v.set_dead_spans(nullptr, 0) == DeadSpanStatus::Ok && v.dead_spans().empty(), "set(n=0) clears");
    check(v.add_dead_span(524288, 524289) == DeadSpanStatus::OutOfBounds, "end == total+1 rejected");
    check(v.add_dead_span(524288 - 256, 524288) == DeadSpanStatus::Ok && v.is_dead_block(2047) && !v.is_effectively_masked(2047),
          "last block dead but protected by the recent window");
    check(v.add_dead_span(524287, 524288) == DeadSpanStatus::Overlap, "overlap with [524032,524288) rejected");

    // mask_indexer_scores: -inf only on unprotected dead blocks; needle preserved.
    DSADeadSpanMaskManager s(kDsa512KTokens, kDsaBlockTokens, 2, 4);
    check(s.set_dead_span(0, 524288) == DeadSpanStatus::Ok && s.dead_block_count() == 2048, "all-dead mask");
    std::vector<float> scores(static_cast<size_t>(s.n_blocks()));
    for (size_t i = 0; i < scores.size(); ++i) scores[i] = 1.0f + static_cast<float>(i % 1000) / 1000.0f;
    const int64_t needle = 777;
    int64_t masked = 0;
    check(s.mask_indexer_scores(scores, &needle, 1, &masked) == DeadSpanStatus::Ok, "mask_indexer_scores ok");
    check(masked == 2048 - 2 - 4 - 1, "all-dead mask removes exactly the unprotected, non-needle blocks");
    check(std::isfinite(scores[0]) && std::isfinite(scores[1]) && std::isfinite(scores[2044]) && std::isfinite(scores[777]),
          "system-pin, recent window and needle scores survive an all-dead mask");
    check(std::isinf(scores[2]) && scores[2] < 0.0f && std::isinf(scores[2043]), "unprotected dead blocks are -inf");
    std::vector<float> bad(10, 1.0f);
    check(s.mask_indexer_scores(bad, nullptr, 0) == DeadSpanStatus::ScoreLengthMismatch, "score length mismatch rejected");
    std::vector<float> nan_scores(static_cast<size_t>(s.n_blocks()), 1.0f);
    nan_scores[5] = std::nanf("");
    check(s.mask_indexer_scores(nan_scores, nullptr, 0) == DeadSpanStatus::NonFiniteScore && nan_scores[5] != nan_scores[5],
          "NaN score rejected before any write");
    std::vector<double> tok(static_cast<size_t>(s.total_tokens()), 0.5);
    int64_t tok_masked = 0;
    check(s.mask_indexer_scores(tok, nullptr, 0, &tok_masked) == DeadSpanStatus::Ok && tok_masked == (2048 - 6) * 256,
          "token mode masks every token of unprotected dead blocks");
    const int64_t bad_blk = 2048;
    check(s.mask_indexer_scores(scores, &bad_blk, 1) == DeadSpanStatus::OutOfBounds, "out-of-range protected block rejected");

    // Needle guard: top-2 suspects by an independent margin signal are pinned and never dropped.
    DSADeadSpanMaskManager ng(kDsa512KTokens, kDsaBlockTokens, 0, 1);
    std::vector<double> margins(static_cast<size_t>(ng.n_blocks()), 0.0);
    margins[1500] = 3.0;
    margins[700] = 2.0;
    margins[0] = 9.0;      // sink-pinned already (mandatory Sink(2))
    margins[2047] = 5.0;   // recent-pinned
    check(ng.pin_needle_guard_from_margins(margins.data(), margins.size()) == DeadSpanStatus::Ok, "pin from margins ok");
    check(ng.system_pin_blocks() == 2 && ng.recent_keep_blocks() == 4, "mandatory Sink(2) + Recency(4) floors applied");
    check(ng.is_protected_block(1500) && ng.is_protected_block(700) && ng.is_protected_block(1), "suspects + sink pinned");
    check(ng.needle_guard_blocks().size() == 2, "exactly 2 needle suspects pinned");
    margins[3] = std::numeric_limits<double>::quiet_NaN();
    check(ng.pin_needle_guard_from_margins(margins.data(), margins.size()) == DeadSpanStatus::NonFiniteScore,
          "NaN margin rejected");
    check(ng.pin_needle_guard_from_margins(margins.data(), 7) == DeadSpanStatus::BadArgument, "wrong-length margins rejected");
    check(ng.set_dead_span(0, 524288) == DeadSpanStatus::Ok, "all-dead");
    std::vector<double> sc(static_cast<size_t>(ng.n_blocks()), 1.0);
    const auto sim = ng.simulate_active_needle(sc, 1500 * 256 + 5);
    check(sim.active_needle_preserved && sim.prefix_cache_hit_pct == 100.0 && !sim.prefix_cache_invalidated,
          "active-needle simulation preserves the needle and the prefix cache");
    check(sim.masked_blocks == 2048 - 2 - 4 - 2, "simulation masks exactly the unprotected non-suspect blocks");
    const auto sim2 = ng.simulate_active_needle(sc, 0);
    check(sim2.active_needle_preserved, "needle inside the system pin survives");
    const auto sim3 = ng.simulate_active_needle(sc, 524288);
    check(!sim3.active_needle_preserved, "out-of-range needle token rejected");
    int64_t none = 0;
    check(ng.pin_needle_guard_blocks(&none, 0) == DeadSpanStatus::Ok, "empty guard pin is a no-op");
    int64_t oob_blk = 2048;
    check(ng.pin_needle_guard_blocks(&oob_blk, 1) == DeadSpanStatus::OutOfBounds, "out-of-range guard block rejected");
    check(ng.pin_needle_guard_blocks(nullptr, 1) == DeadSpanStatus::BadArgument, "null guard list rejected");

    // Bitmask byte layout (little-endian bit order): block b <-> byte b/8, bit b%8.
    DSADeadSpanMaskManager bm(8192, 256);
    check(bm.bytes_per_slot() == 4, "32 blocks -> 4 bytes");
    check(bm.set_dead_span(9 * 256, 10 * 256) == DeadSpanStatus::Ok, "dead block 9");
    uint8_t bytes[4] = {};
    bm.export_bitmask(bytes, sizeof(bytes));
    check(bytes[1] == 0x02 && bytes[0] == 0 && bytes[2] == 0 && bytes[3] == 0, "bitmask layout parity");
}

// ---------------------------------------------------------------------------------------
// (C2) CalibratedDSAAdaptiveKController
// ---------------------------------------------------------------------------------------

std::vector<double> rank_scores(int64_t n_blocks) {
    std::vector<double> s(static_cast<size_t>(n_blocks));
    for (int64_t i = 0; i < n_blocks; ++i) s[static_cast<size_t>(i)] = -static_cast<double>(i) / 37.0;  // deterministic ranking
    return s;
}

void test_calibrated_adaptive_k() {
    using Reason = GateReason;
    const CalibratedDSAAdaptiveKController c;
    check(kIdxKMaxReductionRatio > 4.5555 && kIdxKMaxReductionRatio <= 4.5556, "IdxK floor (256+72)/72 <= 4.5556x");
    IndexerType it{};
    check(parse_indexer_type("margin_raw", it) && it == IndexerType::margin_raw, "parse margin_raw");
    check(parse_indexer_type("ce", it) && indexer_is_calibrated(it), "parse ce (calibrated)");
    check(parse_indexer_type("hybrid_ce_margin", it) && indexer_is_calibrated(it), "parse hybrid_ce_margin");
    check(parse_indexer_type("margin_platt_recalibrated", it) && indexer_is_calibrated(it), "parse margin_platt_recalibrated");
    check(!parse_indexer_type("margin Platt", it) && !parse_indexer_type(nullptr, it), "unknown indexer rejected");
    check(!indexer_is_calibrated(IndexerType::margin_raw), "margin_raw is uncalibrated");

    auto v = c.evaluate_calibration(IndexerType::margin_raw, 0.01, 131072, 0.05);
    check(!v.adaptive_enabled && v.forced_k == 64 && v.reason == Reason::UncalibratedIndexer, "margin_raw -> fail-closed K=64");
    v = c.evaluate_calibration(IndexerType::ce, 0.0501, 131072, 0.05);
    check(!v.adaptive_enabled && v.forced_k == 64 && v.reason == Reason::EceAboveMax, "ece > 0.05 -> fail-closed K=64");
    v = c.evaluate_calibration(IndexerType::ce, 0.05, 131072, 0.05);
    check(v.adaptive_enabled && v.reason == Reason::Calibrated, "ece == 0.05 boundary is adaptive");
    v = c.evaluate_calibration(IndexerType::hybrid_ce_margin, 0.02, 524288, 0.1001);
    check(!v.adaptive_enabled && v.forced_k == 64 && v.reason == Reason::CalibrationGate512K, "512K & tau > 0.10 -> fail-closed K=64");
    v = c.evaluate_calibration(IndexerType::hybrid_ce_margin, 0.02, 524288, 0.10);
    check(v.adaptive_enabled, "512K & tau == 0.10 passes");
    v = c.evaluate_calibration(IndexerType::ce, 0.02, 524287, 0.20);
    check(v.adaptive_enabled, "524287 tokens is below the 512K kill");
    bool threw = false;
    try {
        (void)c.evaluate_calibration_strict(IndexerType::ce, 0.02, 524288, 0.20);
    } catch (const CalibrationGateError&) {
        threw = true;
    }
    check(threw, "strict variant raises CalibrationGateError on the 512K tau kill");
    threw = false;
    try {
        (void)c.evaluate_calibration_strict(IndexerType::ce, std::nan(""), 1000, 0.05);
    } catch (const InvalidParameterError&) {
        threw = true;
    }
    check(threw, "strict variant rejects NaN ece");
    v = c.evaluate_calibration(IndexerType::ce, std::nan(""), 256, 0.05);
    check(!v.adaptive_enabled && v.forced_k == 64 && v.reason == Reason::InvalidInput, "NaN ece -> InvalidInput, K=64");
    v = c.evaluate_calibration(IndexerType::ce, 0.01, 256, std::numeric_limits<double>::infinity());
    check(v.reason == Reason::InvalidInput && !v.adaptive_enabled, "+Inf tau -> InvalidInput");
    v = c.evaluate_calibration(IndexerType::ce, 0.01, 256, -std::numeric_limits<double>::infinity());
    check(v.reason == Reason::InvalidInput, "-Inf tau -> InvalidInput");
    v = c.evaluate_calibration(IndexerType::ce, -1.0, 256, 0.05);
    check(v.reason == Reason::InvalidInput, "negative ece -> InvalidInput");
    v = c.evaluate_calibration(IndexerType::ce, 0.01, 0, 0.05);
    check(v.reason == Reason::InvalidInput, "ctx_tokens = 0 -> InvalidInput");

    // KV-read model anchors.
    check(kv_full_read_bytes(131072, 4) == 4 * 8 * 328 * 131072, "full read bytes B=4 @128K");
    check(kv_actual_read_bytes(131072, 16, 4) == 4 * 8 * (72 * 131072 + 256 * 256 * 16), "actual read bytes @128K/K16");
    const double red = kv_read_reduction_ratio(131072, 16);
    std::printf("kv: reduction @128K/K16 = %.4fx (anchor 4.10x), floor = %.4fx\n", red, kIdxKMaxReductionRatio);
    check(std::fabs(red - 4.10) < 0.01, "4.10x @128K/K16 anchor");
    check(kv_read_reduction_ratio(131072, 0) <= kIdxKMaxReductionRatio + 1e-9 &&
              kv_read_reduction_ratio(524288, 64) <= kIdxKMaxReductionRatio + 1e-9 &&
              kv_read_reduction_ratio(131072, 1) <= kIdxKMaxReductionRatio + 1e-9 &&
              kv_read_reduction_ratio(262144, 0) <= kIdxKMaxReductionRatio + 1e-9,
          "reduction never exceeds the 72 B/tok IdxK floor");
    check(kv_read_reduction_ratio(131072, 0) > 4.55 && kv_read_reduction_ratio(131072, 0) <= 4.5556, "floor is tight (4.5556x)");

    // Adaptive block selection with mandatory pins.
    const int64_t ctx = 131072;  // 512 blocks
    const int64_t nb = ctx / 256;
    std::vector<double> scores = rank_scores(nb), margins(static_cast<size_t>(nb), 0.0);
    margins[300] = 1.5;
    margins[100] = 0.5;
    margins[0] = 99.0;    // sink-pinned
    margins[511] = 9.0;   // recency-pinned
    const auto sel = c.select_adaptive_blocks(scores.data(), scores.size(), margins.data(), margins.size(), ctx, 0.10,
                                              IndexerType::ce, 0.02, 4);
    check(sel.k_adaptive == 16 || sel.k_adaptive == 24 || sel.k_adaptive == 32 || sel.k_adaptive == 48 || sel.k_adaptive == 64,
          "k_adaptive in allowed_k");
    check(sel.sink_block_ids.size() == 2 && sel.recency_block_ids.size() == 4 && sel.needle_guard_block_ids.size() == 2,
          "Sink(2) + Recency(4) + Top-2 needle guards present");
    check(sel.needle_guard_block_ids[0] == 300 && sel.needle_guard_block_ids[1] == 100, "needle suspects by margin (ties -> index)");
    check(sel.adaptive_enabled && sel.k_effective >= sel.k_adaptive, "pinned blocks can only enlarge K");
    check(std::is_sorted(sel.selected_blocks.begin(), sel.selected_blocks.end()), "selected blocks sorted");
    for (int64_t b : sel.selected_blocks) {
        const bool in_top = b < sel.k_adaptive;  // scores are decreasing in i -> top-k == [0, k)
        const bool pinned = b < 2 || b >= nb - 4 || b == 300 || b == 100;
        check(in_top || pinned, "selected = top-k U pins");
    }
    check(sel.kv_read_reduction <= kIdxKMaxReductionRatio + 1e-9, "selection reduction under the IdxK floor");
    check(sel.saved_bytes_per_step == sel.full_read_bytes - sel.actual_read_bytes && sel.saved_bytes_per_step > 0,
          "saved bytes per step");

    // Reference tail-mass check: smallest allowed k with tail mass <= tau.
    double mx = scores[0];
    for (double s : scores) mx = std::max(mx, s);
    double sum = 0.0;
    for (double s : scores) sum += std::exp(s - mx);
    double cum = 0.0;
    int expect = 64;
    for (int64_t i = 0; i < nb; ++i) {
        cum += std::exp(scores[static_cast<size_t>(i)] - mx) / sum;
        if (i + 1 == 16 || i + 1 == 24 || i + 1 == 32 || i + 1 == 48 || i + 1 == 64) {
            if (1.0 - cum <= 0.10) { expect = static_cast<int>(i + 1); break; }
        }
    }
    check(sel.k_adaptive == expect, "k_adaptive == smallest allowed k with tail mass <= tau");
    check(std::fabs(sel.tail_mass_at_k) <= 1.0 + 1e-12, "tail mass in [0, 1]");

    // Uncalibrated -> forced K=64 with the pins still applied.
    const auto forced = c.select_adaptive_blocks(scores.data(), scores.size(), margins.data(), margins.size(), ctx, 0.10,
                                                 IndexerType::margin_raw, 0.0, 4);
    check(!forced.adaptive_enabled && forced.k_adaptive == 64 && forced.needle_guard_block_ids.size() == 2,
          "margin_raw: K=64 forced, needle guard still mandatory");

    // Strict + fail-closed wrappers.
    std::vector<double> scores_2m = rank_scores(2048), margins_2m(2048, 0.0);
    threw = false;
    try {
        (void)c.select_adaptive_blocks(scores_2m.data(), scores_2m.size(), margins_2m.data(), margins_2m.size(), 524288, 0.20,
                                       IndexerType::ce, 0.02, 4);
    } catch (const CalibrationGateError&) {
        threw = true;
    }
    check(threw, "select_adaptive_blocks propagates the 512K kill");
    threw = false;
    try {
        std::vector<double> one(1, 1.0), mone(1, 0.0);
        (void)c.select_adaptive_blocks(one.data(), one.size(), mone.data(), mone.size(), 256, 0.05, IndexerType::ce, 0.02, 4);
    } catch (const InvalidParameterError&) {
        threw = true;
    }
    check(threw, "n_blocks < sink+recency+needle guard rejected");
    threw = false;
    try {
        (void)c.select_adaptive_blocks(scores.data(), scores.size() - 1, margins.data(), margins.size(), ctx, 0.05,
                                       IndexerType::ce, 0.02, 4);
    } catch (const InvalidParameterError&) {
        threw = true;
    }
    check(threw, "score length != n_blocks rejected (no out-of-bounds read)");
    threw = false;
    try {
        std::vector<double> nan_s(static_cast<size_t>(nb), 1.0);
        nan_s[3] = std::numeric_limits<double>::quiet_NaN();
        (void)c.select_adaptive_blocks(nan_s.data(), nan_s.size(), margins.data(), margins.size(), ctx, 0.05,
                                       IndexerType::ce, 0.02, 4);
    } catch (const InvalidParameterError&) {
        threw = true;
    }
    check(threw, "NaN block score rejected");
    check(!c.select_adaptive_blocks_or_forced(nullptr, 0, nullptr, 0, ctx, 0.05, IndexerType::ce, 0.02).ok,
          "or_forced: null inputs -> ok=false");
    check(!c.select_adaptive_blocks_or_forced(scores.data(), scores.size() - 1, margins.data(), margins.size(), ctx, 0.05,
                                              IndexerType::ce, 0.02).ok,
          "or_forced: wrong length -> ok=false");
    std::vector<double> inf_m(static_cast<size_t>(nb), 0.0);
    inf_m[7] = std::numeric_limits<double>::infinity();
    check(!c.select_adaptive_blocks_or_forced(scores.data(), scores.size(), inf_m.data(), inf_m.size(), ctx, 0.05,
                                              IndexerType::ce, 0.02).ok,
          "or_forced: Inf margin -> ok=false");
    const auto of = c.select_adaptive_blocks_or_forced(scores.data(), scores.size(), margins.data(), margins.size(), ctx, 0.05,
                                                       IndexerType::ce, std::nan(""), 4);
    check(!of.ok || (!of.adaptive_enabled && of.k_adaptive == 64), "or_forced: NaN ece -> fail-closed K=64 (or ok=false)");
    const auto of2 = c.select_adaptive_blocks_or_forced(scores_2m.data(), scores_2m.size(), margins_2m.data(), margins_2m.size(),
                                                        524288, 0.20, IndexerType::ce, 0.02, 4);
    check(of2.ok && !of2.adaptive_enabled && of2.k_adaptive == 64 && of2.needle_guard_block_ids.size() == 2 &&
              of2.sink_block_ids.size() == 2 && of2.recency_block_ids.size() == 4,
          "or_forced: 512K kill -> K=64 with mandatory guards, no throw");
    check(!c.select_adaptive_blocks_or_forced(scores_2m.data(), scores_2m.size(), margins_2m.data(), margins_2m.size(),
                                              524288 + 1, 0.20, IndexerType::ce, 0.02).ok,
          "or_forced: non-multiple-of-256 ctx -> ok=false");
    const auto of3 = c.select_adaptive_blocks_or_forced(scores.data(), scores.size(), margins.data(), margins.size(), ctx, 0.10,
                                                        IndexerType::ce, 0.02, 4);
    check(of3.ok && of3.adaptive_enabled && of3.k_adaptive == sel.k_adaptive && of3.selected_blocks == sel.selected_blocks,
          "or_forced: valid input agrees with the strict selection");
    DSAAdaptiveKConfig bad{};
    bad.allowed_k = {16, 16, 32, 48, 64};
    check(!bad.valid(), "duplicate allowed_k rejected");
    DSAAdaptiveKConfig bad2{};
    bad2.max_ece_for_adaptive = 1.5;
    check(!bad2.valid(), "out-of-range ece gate rejected");
    threw = false;
    try {
        const CalibratedDSAAdaptiveKController c2(bad);
        (void)c2;
    } catch (const InvalidParameterError&) {
        threw = true;
    }
    check(threw, "invalid config rejected");
    check(std::string_view(gate_reason_name(Reason::CalibrationGate512K)) == "calibration_gate_512k" &&
              std::string_view(gate_reason_name(Reason::EceAboveMax)) == "ece_above_max",
          "gate reason names");
}

// ---------------------------------------------------------------------------------------
// settings_registry uniqueness + the 3 new default-OFF flags
// ---------------------------------------------------------------------------------------

void test_settings_registry_unique() {
    std::set<std::string_view> names;
    int fusion = 0, deadspan = 0, adaptk = 0;
    for (const auto& s : hf::settings::registry()) {
        const std::string_view nm(s.name);
        check(names.insert(nm).second, "settings_registry names are unique");
        if (nm == "NEFON_B4_THREEWAY_DRAFT_FUSION") {
            ++fusion;
            check(s.type == hf::settings::Type::Bool, "THREEWAY_DRAFT_FUSION is bool");
            check(std::string_view(s.default_value) == "0", "THREEWAY_DRAFT_FUSION defaults to 0");
        }
        if (nm == "NEFON_DSA_DEADSPAN_MASK") {
            ++deadspan;
            check(s.type == hf::settings::Type::Bool, "DSA_DEADSPAN_MASK is bool");
            check(std::string_view(s.default_value) == "0", "DSA_DEADSPAN_MASK defaults to 0");
        }
        if (nm == "NEFON_DSA_ADAPTIVE_K_CALIBRATED") {
            ++adaptk;
            check(s.type == hf::settings::Type::Bool, "DSA_ADAPTIVE_K_CALIBRATED is bool");
            check(std::string_view(s.default_value) == "0", "DSA_ADAPTIVE_K_CALIBRATED defaults to 0");
        }
    }
    check(fusion == 1, "NEFON_B4_THREEWAY_DRAFT_FUSION registered exactly once");
    check(deadspan == 1, "NEFON_DSA_DEADSPAN_MASK registered exactly once");
    check(adaptk == 1, "NEFON_DSA_ADAPTIVE_K_CALIBRATED registered exactly once");
    std::printf("registry=%zu unique\n", names.size());
    // Default-OFF flag parsers (env unset: cleared at the top of main).
    check(!threeway_fusion_enabled() && !dsa_deadspan_mask_enabled() && !dsa_adaptive_k_calibrated_enabled(),
          "flags default OFF when the env is unset");
    check(parse_bool_env("1") && parse_bool_env("on") && parse_bool_env("TRUE") && parse_bool_env("yes") &&
              !parse_bool_env("0") && !parse_bool_env("") && !parse_bool_env(nullptr) && !parse_bool_env("maybe") &&
              !parse_bool_env("yesplease"),
          "strict bool parser");
    (void)threeway_stats();
    check(threeway_telemetry().fusion_enabled.load() == 0u, "fusion_enabled mirror is 0 while OFF");
}

}  // namespace

int main(int argc, char** argv) {
    // Make the default-OFF assertions independent of the harness environment.
    ::unsetenv("NEFON_B4_THREEWAY_DRAFT_FUSION");
    ::unsetenv("NEFON_DSA_DEADSPAN_MASK");
    ::unsetenv("NEFON_DSA_ADAPTIVE_K_CALIBRATED");
    bool latency_gate = true;
    bool build_gate = !kSanitized;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[static_cast<size_t>(i)]);
        if (a == "--no-latency-gate") latency_gate = false;
        if (a == "--build-gate") build_gate = true;
    }
    test_trie_basics();
    test_cascade_priority();
    test_m_cap_cliff();
    test_tvd0_parity_64_seeds();
    test_microbenchmark_and_lift(latency_gate, build_gate);
    test_deadspan();
    test_calibrated_adaptive_k();
    test_settings_registry_unique();
    std::printf("test_w134_e_threeway_draft_fusion_cpu: %d checks, %d fails\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
