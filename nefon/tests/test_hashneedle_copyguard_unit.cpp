// ============================================================================
// W28-6: CPU unit + stress tests for
//        nefon/include/nemochonk_hashneedle_copyguard.hpp
//
// 0% GPU. Deterministic. No network, no files, no ports.
//
// Suites:
//   1. Exact 64.00 MiB footprint (static_assert + runtime) and slot packing.
//   2. Hash/ingest correctness: chunk-boundary carry, block mapping,
//      reset(), 3-gram fallback, strict_zero_change (prefetch-only) mode.
//   3. 8M-token needle-in-a-haystack stress: Zipfian haystack + 50 planted
//      multi-token code/UUID/literal needles from position 100 to 7,999,000.
//      Asserts >= 98% exact block hit rate, < 0.1% false-positive tag rate,
//      0 post-verification false positives, and measures ns/lookup.
//   4. CopyGuard-DSA trigger gating: rep_t < 2 => 0 extra KV rows.
//   5. CopyGuard-DSA selection bounds: <= 32/head, <= 128/layer, <= 1024 total,
//      exact dedup vs the shared top-2048 set, zero OOB indices, zero dupes.
//   6. CopyGuard-DSA rho_max trigger-rate cap and entropy gate.
//   7. End-to-end: HashNeedleL3 hit -> CopyGuard private-token selection.
// ============================================================================

#include "nemochonk_hashneedle_copyguard.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace hn = hf::nemochonk::hashneedle;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         #cond);                                               \
            ++g_failed;                                                        \
        } else {                                                               \
            ++g_passed;                                                        \
        }                                                                      \
    } while (0)

#define CHECK_MSG(cond, fmt, ...)                                              \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s | " fmt "\n", __FILE__,     \
                         __LINE__, #cond, __VA_ARGS__);                        \
            ++g_failed;                                                        \
        } else {                                                               \
            ++g_passed;                                                        \
        }                                                                      \
    } while (0)

// Deterministic xoshiro-free PRNG (SplitMix64).
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) noexcept {
        return static_cast<uint32_t>(next() % n);
    }
    double unit() noexcept {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// ---------------------------------------------------------------------------
// Suite 1: footprint + packing
// ---------------------------------------------------------------------------

static_assert(hn::kTableBytes == 64ull * 1024ull * 1024ull,
              "64.00 MiB exactly");
static_assert(hn::kTableSlots == 16777216ull, "2^24 slots");
static_assert(sizeof(uint32_t) == 4, "4 B slots");
static_assert(hn::kBlockSize == 128, "128-token blocks");
static_assert(hn::kMaxTokens == 8388608ull, "8M addressable tokens");
static_assert(hn::kMaxHitTokens == 256, "<= 256 candidate tokens per hit");
static_assert(hn::kMaxPrivatePerLayer == 128, "<= 128 private tokens per layer");
static_assert(hn::kMaxPrivateTotal == 1024, "<= 1024 extra KV rows");

void test_footprint_and_packing() {
    CHECK(hn::HashNeedleL3::table_bytes() == 64u * 1024u * 1024u);
    CHECK(hn::kTableSlots * sizeof(uint32_t) == hn::kTableBytes);
    CHECK(hn::kBucketCount * hn::kBucketSlots == hn::kTableSlots);
    CHECK(hn::kBucketSlots * sizeof(uint32_t) == 64u);  // one cache line

    // Load factor at 8M distinct 4-grams.
    const double load = 8000000.0 / static_cast<double>(hn::kTableSlots);
    CHECK(std::fabs(load - 0.4768) < 0.001);

    // Slot packing round-trips and never collides with the empty marker.
    for (uint32_t i = 0; i < 4096; ++i) {
        const uint64_t h = hn::detail::splitmix64_mix(i * 0x1234567ull);
        const uint16_t tag = hn::tag_from_hash(h);
        const uint16_t blk = static_cast<uint16_t>(h & 0xffffu);
        const uint32_t slot = hn::pack_slot(tag, blk);
        CHECK(tag != 0);
        CHECK(slot != 0u);
        CHECK(hn::slot_tag(slot) == tag);
        CHECK(hn::slot_block(slot) == blk);
        CHECK(hn::bucket_from_hash(h) < hn::kBucketCount);
    }

    // Worst-case extra KV rows relative to the 3.75 MiB active set.
    const double worst = 1024.0 / (8.0 * 2048.0);
    CHECK(std::fabs(worst - 0.0625) < 1e-12);  // +6.25%
    const double avg = 0.10 * worst;
    CHECK(std::fabs(avg - 0.00625) < 1e-12);   // +0.63% at 10% trigger

    std::printf("[Suite 1] footprint 64.00 MiB, 2^20 x 16-slot cache-line "
                "buckets, load@8M %.4f OK\n", load);
}

// ---------------------------------------------------------------------------
// Suite 2: ingest / lookup correctness
// ---------------------------------------------------------------------------

void test_ingest_lookup_basics() {
    hn::HashNeedleConfig cfg;
    cfg.verify_with_tokens = true;
    auto table = std::make_unique<hn::HashNeedleL3>(cfg);

    std::vector<int32_t> toks(4096);
    Rng rng(0xA5A5);
    for (size_t i = 0; i < toks.size(); ++i) {
        toks[i] = static_cast<int32_t>(rng.below(40000) + 10);
    }
    // Plant a known literal at an exact position.
    const uint32_t needle_pos = 1000;  // needle occupies 1000..1007
    for (uint32_t j = 0; j < 8; ++j) {
        toks[needle_pos + j] = static_cast<int32_t>(900000 + j);
    }

    // Ingest in small, carry-crossing chunks.
    size_t base = 0;
    while (base < toks.size()) {
        const size_t n = std::min<size_t>(97, toks.size() - base);
        table->ingest_tokens(toks.data() + base, n, base);
        base += n;
    }
    table->set_token_view(toks.data(), toks.size());
    CHECK(table->context_len() == toks.size());
    CHECK(table->stats().tokens_ingested == toks.size());

    // The needle's last 4-gram must resolve to the block holding position 1007.
    auto r = table->lookup(toks[needle_pos + 4], toks[needle_pos + 5],
                           toks[needle_pos + 6], toks[needle_pos + 7]);
    const uint16_t want_block =
        static_cast<uint16_t>((needle_pos + 7) >> hn::kBlockShift);
    CHECK(r.n_blocks == 1);
    CHECK(r.rep_t == 1);
    CHECK(r.hits[0].block_id == want_block);
    CHECK(r.hits[0].verified);
    CHECK(r.hits[0].match_end == needle_pos + 7);
    CHECK(r.hits[0].span_begin ==
          (static_cast<uint32_t>(want_block) << hn::kBlockShift));
    CHECK(r.hits[0].span_len == hn::kBlockSize);
    CHECK(r.total_tokens <= hn::kMaxHitTokens);
    CHECK(r.injectable());

    // A 4-gram that was never ingested must miss after verification.
    auto miss = table->lookup(7000001, 7000002, 7000003, 7000004);
    CHECK(miss.empty());
    CHECK(miss.rep_t == 0);
    CHECK(miss.streak == 0);

    // Two occurrences of the same 4-gram in two distinct blocks -> rep_t == 2.
    {
        auto t2 = std::make_unique<hn::HashNeedleL3>(cfg);
        std::vector<int32_t> rep(1024, 5);
        const int32_t pat[4] = {777001, 777002, 777003, 777004};
        for (uint32_t j = 0; j < 4; ++j) {
            rep[100 + j] = pat[j];   // block 0
            rep[600 + j] = pat[j];   // block 4
        }
        t2->ingest_tokens(rep.data(), rep.size(), 0);
        t2->set_token_view(rep.data(), rep.size());
        auto rr = t2->lookup(pat[0], pat[1], pat[2], pat[3]);
        CHECK(rr.n_blocks == 2);
        CHECK(rr.rep_t == 2);
        CHECK(rr.total_tokens == 256);
        const uint16_t b_lo = std::min(rr.hits[0].block_id, rr.hits[1].block_id);
        const uint16_t b_hi = std::max(rr.hits[0].block_id, rr.hits[1].block_id);
        CHECK(b_lo == 0);
        CHECK(b_hi == 4);
        CHECK(rr.hits[0].verified && rr.hits[1].verified);

        // Streak tracking over repeated identical lookups.
        auto s1 = t2->lookup(pat[0], pat[1], pat[2], pat[3]);
        CHECK(s1.streak >= 2);

        // strict_zero_change / prefetch-only mode: hit, but not injectable.
        auto cfg_po = cfg;
        cfg_po.prefetch_only = true;
        t2->set_config(cfg_po);
        auto po = t2->lookup(pat[0], pat[1], pat[2], pat[3]);
        CHECK(po.n_blocks == 2);
        CHECK(po.prefetch_only);
        CHECK(!po.injectable());
    }

    // 3-gram fallback for short identifiers.
    {
        hn::HashNeedleConfig c3 = cfg;
        c3.enable_3gram_fallback = true;
        auto t3 = std::make_unique<hn::HashNeedleL3>(c3);
        std::vector<int32_t> s(512, 9);
        s[200] = 555001; s[201] = 555002; s[202] = 555003;
        t3->ingest_tokens(s.data(), s.size(), 0);
        t3->set_token_view(s.data(), s.size());
        auto r3 = t3->lookup3(555001, 555002, 555003);
        CHECK(r3.n_blocks >= 1);
        CHECK(r3.hits[0].block_id == static_cast<uint16_t>(202 >> hn::kBlockShift));
        // 4-gram domain is disjoint: the same triple must not hit there.
        auto r4 = t3->lookup(0, 555001, 555002, 555003);
        CHECK(r4.empty());
    }

    // reset() clears the table and the streaming state.
    table->reset();
    CHECK(table->context_len() == 0);
    CHECK(table->stats().tokens_ingested == 0);
    CHECK(table->stats().slots_used == 0);
    auto after = table->lookup(toks[needle_pos + 4], toks[needle_pos + 5],
                               toks[needle_pos + 6], toks[needle_pos + 7]);
    CHECK(after.empty());

    std::printf("[Suite 2] ingest/lookup, carry, rep_t=2, streak, 3-gram, "
                "prefetch-only, reset OK\n");
}

// ---------------------------------------------------------------------------
// Suite 3: 8M-token needle-in-a-haystack stress
// ---------------------------------------------------------------------------

void test_8m_needle_haystack() {
    constexpr size_t kN = 8'000'000;
    constexpr uint32_t kNeedles = 50;
    constexpr uint32_t kNeedleLen = 8;
    constexpr int32_t kNeedleBase = 1'000'000;  // disjoint from the haystack
    constexpr uint32_t kVocab = 50'000;

    std::vector<int32_t> toks(kN);

    // Zipfian-ish haystack: ~60% of mass on a 512-token hot head, which
    // produces heavy realistic 4-gram repetition.
    {
        Rng rng(0xDEADBEEF);
        for (size_t i = 0; i < kN; ++i) {
            const double u = rng.unit();
            uint32_t v;
            if (u < 0.60) {
                v = rng.below(512);
            } else if (u < 0.90) {
                v = rng.below(8192);
            } else {
                v = rng.below(kVocab);
            }
            toks[i] = static_cast<int32_t>(v + 10);
        }
    }

    // Plant 50 unique multi-token needles from position 100 to 7,999,000.
    std::array<uint32_t, kNeedles> needle_pos{};
    {
        const uint32_t lo = 100, hi = 7'999'000;
        for (uint32_t i = 0; i < kNeedles; ++i) {
            const uint64_t p = lo + static_cast<uint64_t>(hi - lo) * i / (kNeedles - 1);
            needle_pos[i] = static_cast<uint32_t>(p);
            for (uint32_t j = 0; j < kNeedleLen; ++j) {
                toks[needle_pos[i] + j] =
                    kNeedleBase + static_cast<int32_t>(i * kNeedleLen + j);
            }
        }
    }

    hn::HashNeedleConfig cfg;
    cfg.verify_with_tokens = true;
    auto table = std::make_unique<hn::HashNeedleL3>(cfg);

    // --- Ingest (chunked, as during prefill) ---
    const auto t_ing0 = std::chrono::steady_clock::now();
    {
        constexpr size_t kChunk = 1 << 16;
        for (size_t base = 0; base < kN; base += kChunk) {
            const size_t n = std::min(kChunk, kN - base);
            table->ingest_tokens(toks.data() + base, n, base);
        }
    }
    const auto t_ing1 = std::chrono::steady_clock::now();
    const double ingest_s =
        std::chrono::duration<double>(t_ing1 - t_ing0).count();
    table->set_token_view(toks.data(), toks.size());

    CHECK(table->context_len() == kN);
    CHECK(table->stats().tokens_ingested == kN);
    const double load = table->stats().load_factor();
    CHECK_MSG(load > 0.05 && load < 0.60, "load=%.4f", load);

    // --- Needle recall ---
    uint32_t exact_block_hits = 0, any_hits = 0, verified_hits = 0;
    for (uint32_t i = 0; i < kNeedles; ++i) {
        const uint32_t p = needle_pos[i];
        const auto r = table->lookup(toks[p + 4], toks[p + 5], toks[p + 6],
                                     toks[p + 7]);
        if (!r.empty()) ++any_hits;
        const uint16_t want = static_cast<uint16_t>((p + 7) >> hn::kBlockShift);
        for (uint32_t k = 0; k < r.n_blocks; ++k) {
            if (r.hits[k].block_id == want) {
                ++exact_block_hits;
                if (r.hits[k].verified && r.hits[k].match_end == p + 7) {
                    ++verified_hits;
                }
                break;
            }
        }
        // Candidate spans stay within the documented bound.
        CHECK(r.total_tokens <= hn::kMaxHitTokens);
    }
    const double recall = 100.0 * exact_block_hits / kNeedles;
    CHECK_MSG(recall >= 98.0, "needle exact-block recall=%.2f%% (%u/%u)", recall,
              exact_block_hits, kNeedles);
    CHECK(verified_hits == exact_block_hits);

    // --- False-positive tag rate (verification OFF) ---
    constexpr uint32_t kFpQueries = 200'000;
    uint32_t raw_fp = 0;
    {
        auto c_nv = cfg;
        c_nv.verify_with_tokens = false;
        table->set_config(c_nv);
        Rng rng(0xFEEDC0DE);
        for (uint32_t i = 0; i < kFpQueries; ++i) {
            // Token range never ingested => every hit is a 16-bit tag collision.
            const int32_t a = 2'000'000 + static_cast<int32_t>(rng.below(1u << 20));
            const int32_t b = 3'000'000 + static_cast<int32_t>(rng.below(1u << 20));
            const int32_t c = 4'000'000 + static_cast<int32_t>(rng.below(1u << 20));
            const int32_t d = 5'000'000 + static_cast<int32_t>(rng.below(1u << 20));
            if (!table->lookup(a, b, c, d).empty()) ++raw_fp;
        }
        table->set_config(cfg);
    }
    const double fp_rate = 100.0 * raw_fp / kFpQueries;
    CHECK_MSG(fp_rate < 0.1, "pre-verify tag false-positive rate=%.5f%% (%u/%u)",
              fp_rate, raw_fp, kFpQueries);

    // --- Post-verification false positives must be exactly 0 ---
    uint32_t verified_fp = 0;
    {
        Rng rng(0xFEEDC0DE);  // same stream
        for (uint32_t i = 0; i < kFpQueries; ++i) {
            const int32_t a = 2'000'000 + static_cast<int32_t>(rng.below(1u << 20));
            const int32_t b = 3'000'000 + static_cast<int32_t>(rng.below(1u << 20));
            const int32_t c = 4'000'000 + static_cast<int32_t>(rng.below(1u << 20));
            const int32_t d = 5'000'000 + static_cast<int32_t>(rng.below(1u << 20));
            if (!table->lookup(a, b, c, d).empty()) ++verified_fp;
        }
    }
    CHECK_MSG(verified_fp == 0, "post-verify false positives=%u", verified_fp);

    // --- Lookup latency ---
    // Measured in two parts, because they have different cost models:
    //   (a) the O(1) L3-resident table probe itself (one 64 B cache line)
    //       -> this is the "< 100 ns / lookup" budget from the brief;
    //   (b) the optional exact token verification, which scans up to 128 token
    //       IDs of the candidate block in the 32 MB host token array and is
    //       therefore DRAM-bound, not L3-bound (the brief budgets this
    //       separately at ~1 us; in the engine it is amortised by the KV
    //       prefetch that follows the hit anyway).
    constexpr uint32_t kLatQueries = 500'000;
    uint64_t sink = 0;
    double ns_probe = 0.0, ns_verified = 0.0;
    {
        // Pre-materialise the query stream so the timer measures only lookup.
        // 25% planted needles, 75% real haystack 4-grams.
        std::vector<std::array<int32_t, 4>> q(kLatQueries);
        Rng rng(0x1357BD);
        for (uint32_t i = 0; i < kLatQueries; ++i) {
            if ((i & 3u) == 0u) {
                const uint32_t p = needle_pos[rng.below(kNeedles)];
                q[i] = {toks[p + 4], toks[p + 5], toks[p + 6], toks[p + 7]};
            } else {
                const uint32_t p = 4 + rng.below(static_cast<uint32_t>(kN) - 8);
                q[i] = {toks[p], toks[p + 1], toks[p + 2], toks[p + 3]};
            }
        }
        // (a) probe-only
        auto c_nv = cfg;
        c_nv.verify_with_tokens = false;
        table->set_config(c_nv);
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < kLatQueries; ++i) {
            const auto r = table->lookup(q[i][0], q[i][1], q[i][2], q[i][3]);
            sink += r.n_blocks + r.probes;
        }
        const auto t1 = std::chrono::steady_clock::now();
        ns_probe = std::chrono::duration<double, std::nano>(t1 - t0).count() /
                   kLatQueries;

        // (b) probe + exact verification
        table->set_config(cfg);
        const auto t2 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < kLatQueries; ++i) {
            const auto r = table->lookup(q[i][0], q[i][1], q[i][2], q[i][3]);
            sink += r.n_blocks + r.probes;
        }
        const auto t3 = std::chrono::steady_clock::now();
        ns_verified = std::chrono::duration<double, std::nano>(t3 - t2).count() /
                      kLatQueries;
    }
    CHECK(sink != 0);
    CHECK_MSG(ns_probe < 100.0, "table probe ns/lookup=%.1f (target < 100)",
              ns_probe);
    CHECK_MSG(ns_verified < 2000.0,
              "verified ns/lookup=%.1f (token verify budget ~1 us)", ns_verified);

    const auto& st = table->stats();
    std::printf(
        "[Suite 3] 8M stress: ingest %.3f s (%.2f M tok/s) | load %.4f "
        "(slots_used=%llu, evicted=%llu, deduped=%llu)\n"
        "          needle exact-block recall %.2f%% (%u/%u, verified %u) | "
        "any-hit %u\n"
        "          pre-verify tag FP %.5f%% (%u/%u) | post-verify FP %u\n"
        "          lookup latency: table probe %.1f ns, probe+exact-verify "
        "%.1f ns (%u queries, 25%% planted needles)\n",
        ingest_s, kN / ingest_s / 1e6, load,
        static_cast<unsigned long long>(st.slots_used),
        static_cast<unsigned long long>(st.inserts_evicted),
        static_cast<unsigned long long>(st.inserts_deduped), recall,
        exact_block_hits, kNeedles, verified_hits, any_hits, fp_rate, raw_fp,
        kFpQueries, verified_fp, ns_probe, ns_verified, kLatQueries);
}

// ---------------------------------------------------------------------------
// CopyGuard helpers
// ---------------------------------------------------------------------------

hn::CopyGuardConfig make_cfg() {
    hn::CopyGuardConfig c;
    // 4 blind heads per layer, calibrated-style spread.
    for (uint32_t l = 0; l < hn::kDsaLayers; ++l) {
        const uint8_t heads[4] = {static_cast<uint8_t>((l * 3 + 0) % 16),
                                  static_cast<uint8_t>((l * 3 + 1) % 16),
                                  static_cast<uint8_t>((l * 3 + 7) % 16),
                                  static_cast<uint8_t>((l * 3 + 11) % 16)};
        uint16_t m = 0;
        for (uint32_t i = 0; i < 4; ++i) m = static_cast<uint16_t>(m | (1u << heads[i]));
        c.blind_mask[l] = m;
    }
    c.rho_max = 1.0;  // disable the cap unless a test exercises it
    return c;
}

hn::HashNeedleLookup fake_hit(uint32_t n_blocks, uint32_t b0, uint32_t b1) {
    hn::HashNeedleLookup r{};
    r.n_blocks = n_blocks;
    r.rep_t = n_blocks;
    const uint32_t blocks[2] = {b0, b1};
    for (uint32_t i = 0; i < n_blocks && i < hn::kMaxHitBlocks; ++i) {
        r.hits[i].block_id = static_cast<uint16_t>(blocks[i]);
        r.hits[i].span_begin = blocks[i] * hn::kBlockSize;
        r.hits[i].span_len = hn::kBlockSize;
        r.hits[i].match_end = r.hits[i].span_begin + hn::kBlockSize - 1;
        r.hits[i].verified = true;
        r.total_tokens += hn::kBlockSize;
    }
    return r;
}

// ---------------------------------------------------------------------------
// Suite 4: trigger gating
// ---------------------------------------------------------------------------

void test_copyguard_trigger_gate() {
    hn::CopyGuardDSA cg(make_cfg());
    auto sel = std::make_unique<hn::CopyGuardSelection>();

    const uint32_t ctx = 100000;
    std::vector<uint32_t> shared(hn::kSharedTopK);
    for (uint32_t i = 0; i < hn::kSharedTopK; ++i) shared[i] = i * 17u;
    std::sort(shared.begin(), shared.end());

    // rep_t = 0 (miss) -> no repair at all.
    {
        auto hit = fake_hit(0, 0, 0);
        hn::CopyGuardInput in;
        in.hit = &hit;
        in.cur_pos = 50000;
        in.context_len = ctx;
        in.shared_topk = shared.data();
        in.n_shared = hn::kSharedTopK;
        in.shared_is_sorted = true;
        CHECK(!cg.would_trigger(in));
        CHECK(cg.select(in, *sel) == 0);
        CHECK(!sel->triggered);
        CHECK(sel->total_rows == 0);
    }
    // rep_t = 1 (unique needle) -> bit-identical baseline, 0 extra rows.
    {
        auto hit = fake_hit(1, 40, 0);
        hn::CopyGuardInput in;
        in.hit = &hit;
        in.cur_pos = 50000;
        in.context_len = ctx;
        in.shared_topk = shared.data();
        in.n_shared = hn::kSharedTopK;
        in.shared_is_sorted = true;
        CHECK(!cg.would_trigger(in));
        CHECK(cg.select(in, *sel) == 0);
        CHECK(!sel->triggered);
        CHECK(sel->total_rows == 0);
        for (uint32_t l = 0; l < hn::kDsaLayers; ++l) CHECK(sel->rows_in_layer(l) == 0);
    }
    // nullptr hit -> no repair.
    {
        hn::CopyGuardInput in;
        in.cur_pos = 50000;
        in.context_len = ctx;
        CHECK(!cg.would_trigger(in));
        CHECK(cg.select(in, *sel) == 0);
    }
    CHECK(cg.stats().triggered == 0);
    CHECK(cg.stats().extra_rows == 0);
    CHECK(cg.stats().evaluated == 3);

    // rep_t = 2 -> repair arms.
    {
        auto hit = fake_hit(2, 40, 300);
        hn::CopyGuardInput in;
        in.hit = &hit;
        in.cur_pos = 50000;
        in.context_len = ctx;
        in.shared_topk = shared.data();
        in.n_shared = hn::kSharedTopK;
        in.shared_is_sorted = true;
        CHECK(cg.would_trigger(in));
        const uint32_t rows = cg.select(in, *sel);
        CHECK(rows > 0);
        CHECK(sel->triggered);
        CHECK(sel->rep_t == 2);
        CHECK(sel->total_rows == rows);
        CHECK(cg.stats().triggered == 1);
    }
    std::printf("[Suite 4] trigger gate: rep_t<2 => 0 extra KV rows, "
                "rep_t>=2 => armed OK\n");
}

// ---------------------------------------------------------------------------
// Suite 5: selection bounds, dedup, OOB
// ---------------------------------------------------------------------------

void test_copyguard_bounds_and_dedup() {
    hn::CopyGuardDSA cg(make_cfg());
    auto sel = std::make_unique<hn::CopyGuardSelection>();
    Rng rng(0xC0FFEE);

    for (uint32_t trial = 0; trial < 64; ++trial) {
        const uint32_t ctx = 20000 + rng.below(500000);
        const uint32_t cur = 1000 + rng.below(ctx - 1000);
        const uint32_t b_max = cur / hn::kBlockSize;
        if (b_max < 4) continue;
        auto hit = fake_hit(2, rng.below(b_max - 1), rng.below(b_max - 1));
        if (hit.hits[0].block_id == hit.hits[1].block_id) {
            hit.hits[1].block_id = static_cast<uint16_t>(hit.hits[0].block_id + 1);
            hit.hits[1].span_begin = hit.hits[1].block_id * hn::kBlockSize;
        }

        // Shared top-k: 2048 positions drawn from the live range, deliberately
        // overlapping both the hash blocks and the recent window.
        std::vector<uint32_t> shared;
        shared.reserve(hn::kSharedTopK);
        for (uint32_t i = 0; i < hn::kSharedTopK; ++i) {
            shared.push_back(rng.below(cur));
        }
        std::sort(shared.begin(), shared.end());
        shared.erase(std::unique(shared.begin(), shared.end()), shared.end());

        hn::CopyGuardInput in;
        in.hit = &hit;
        in.cur_pos = cur;
        in.context_len = ctx;
        in.shared_topk = shared.data();
        in.n_shared = static_cast<uint32_t>(shared.size());
        in.shared_is_sorted = (trial % 2 == 0);
        if (!in.shared_is_sorted) {
            // Shuffle to exercise the internal sorted-scratch path.
            for (size_t i = shared.size(); i > 1; --i) {
                std::swap(shared[i - 1], shared[rng.below(static_cast<uint32_t>(i))]);
            }
        }

        const uint32_t rows = cg.select(in, *sel);
        CHECK(rows == sel->total_rows);
        CHECK(rows <= hn::kMaxPrivateTotal);

        // Re-sort for membership checking.
        std::sort(shared.begin(), shared.end());

        uint32_t counted = 0;
        for (uint32_t l = 0; l < hn::kDsaLayers; ++l) {
            const auto& ls = sel->layer[l];
            CHECK(ls.n_heads <= hn::kMaxBlindHeadsPerLayer);
            uint32_t layer_rows = 0;
            std::array<uint8_t, hn::kMaxBlindHeadsPerLayer> seen_heads{};
            uint32_t n_seen = 0;
            for (uint32_t hh = 0; hh < ls.n_heads; ++hh) {
                CHECK(ls.head_id[hh] < hn::kDsaQueryHeads);
                CHECK(ls.n_tokens[hh] <= hn::kPrivateTokensPerHead);
                // Head ids unique within the layer.
                for (uint32_t s = 0; s < n_seen; ++s) CHECK(seen_heads[s] != ls.head_id[hh]);
                seen_heads[n_seen++] = ls.head_id[hh];

                layer_rows += ls.n_tokens[hh];
                uint32_t prev = 0;
                for (uint32_t t = 0; t < ls.n_tokens[hh]; ++t) {
                    const uint32_t p = ls.tokens[hh][t];
                    // Zero OOB: causal and inside the context.
                    CHECK(p < cur);
                    CHECK(p < ctx);
                    // Strictly ascending => no duplicates within a head.
                    if (t > 0) CHECK(p > prev);
                    prev = p;
                    // Deduplicated against the shared top-k set.
                    CHECK(!std::binary_search(shared.begin(), shared.end(), p));
                }
            }
            CHECK(layer_rows <= hn::kMaxPrivatePerLayer);  // <= 128
            CHECK(sel->rows_in_layer(l) == layer_rows);
            counted += layer_rows;
        }
        CHECK(counted == rows);
    }

    // Reduced per-head budget is honoured.
    {
        auto c = make_cfg();
        c.private_tokens_per_head = 8;
        hn::CopyGuardDSA cg8(c);
        auto hit = fake_hit(2, 10, 20);
        hn::CopyGuardInput in;
        in.hit = &hit;
        in.cur_pos = 50000;
        in.context_len = 100000;
        const uint32_t rows = cg8.select(in, *sel);
        CHECK(rows <= 8u * 4u * hn::kDsaLayers);
        for (uint32_t l = 0; l < hn::kDsaLayers; ++l) {
            for (uint32_t hh = 0; hh < sel->layer[l].n_heads; ++hh) {
                CHECK(sel->layer[l].n_tokens[hh] <= 8);
            }
        }
    }

    // A mask with more than 4 heads is trimmed to 4.
    {
        auto c = make_cfg();
        c.blind_mask.fill(0xFFFFu);  // all 16 heads requested
        hn::CopyGuardDSA cg_all(c);
        auto hit = fake_hit(2, 10, 20);
        hn::CopyGuardInput in;
        in.hit = &hit;
        in.cur_pos = 50000;
        in.context_len = 100000;
        const uint32_t rows = cg_all.select(in, *sel);
        CHECK(rows <= hn::kMaxPrivateTotal);
        for (uint32_t l = 0; l < hn::kDsaLayers; ++l) {
            CHECK(sel->layer[l].n_heads <= hn::kMaxBlindHeadsPerLayer);
            CHECK(sel->rows_in_layer(l) <= hn::kMaxPrivatePerLayer);
        }
    }

    // Empty blind mask -> zero rows even when triggered.
    {
        hn::CopyGuardConfig c;
        c.rho_max = 1.0;
        c.blind_mask.fill(0);
        hn::CopyGuardDSA cg0(c);
        auto hit = fake_hit(2, 10, 20);
        hn::CopyGuardInput in;
        in.hit = &hit;
        in.cur_pos = 50000;
        in.context_len = 100000;
        CHECK(cg0.select(in, *sel) == 0);
        CHECK(!sel->triggered);
    }

    std::printf("[Suite 5] bounds: <=32/head, <=128/layer, <=1024 total, exact "
                "shared-top-k dedup, 0 OOB, 0 dupes OK\n");
}

// ---------------------------------------------------------------------------
// Suite 6: rho_max cap + entropy gate
// ---------------------------------------------------------------------------

void test_copyguard_rho_and_entropy() {
    // rho_max = 0.25: at most ~25% of evaluated tokens may trigger.
    {
        auto c = make_cfg();
        c.rho_max = 0.25;
        hn::CopyGuardDSA cg(c);
        auto sel = std::make_unique<hn::CopyGuardSelection>();
        auto hit = fake_hit(2, 10, 20);
        for (uint32_t i = 0; i < 4000; ++i) {
            hn::CopyGuardInput in;
            in.hit = &hit;           // trigger condition true on every token
            in.cur_pos = 50000;
            in.context_len = 100000;
            in.slot = i % hn::kMaxSlots;
            cg.select(in, *sel);
        }
        const double rate = cg.stats().trigger_rate();
        CHECK_MSG(rate <= 0.2505, "trigger_rate=%.4f", rate);
        CHECK(rate > 0.20);
        CHECK(cg.stats().suppressed_rho > 0);
        // Average extra rows per evaluated token stays near the 0.63% budget.
        const double avg_rows = static_cast<double>(cg.stats().extra_rows) /
                                static_cast<double>(cg.stats().evaluated);
        CHECK_MSG(avg_rows <= 0.25 * hn::kMaxPrivateTotal + 1.0, "avg_rows=%.1f",
                  avg_rows);
        std::printf("          rho cap: trigger_rate=%.4f, avg extra rows/token "
                    "%.1f (%.2f%% of 16384)\n",
                    rate, avg_rows, 100.0 * avg_rows / 16384.0);
    }
    // Entropy gate.
    {
        auto c = make_cfg();
        c.entropy_tau = 1.5;
        hn::CopyGuardDSA cg(c);
        auto sel = std::make_unique<hn::CopyGuardSelection>();
        auto hit = fake_hit(2, 10, 20);
        hn::CopyGuardInput in;
        in.hit = &hit;
        in.cur_pos = 50000;
        in.context_len = 100000;
        in.topk_entropy = 0.4;  // below tau
        CHECK(!cg.would_trigger(in));
        CHECK(cg.select(in, *sel) == 0);
        in.topk_entropy = 2.1;  // above tau
        CHECK(cg.would_trigger(in));
        CHECK(cg.select(in, *sel) > 0);
    }
    // require_verified_evidence rejects unverified tag hits.
    {
        auto c = make_cfg();
        c.require_verified_evidence = true;
        hn::CopyGuardDSA cg(c);
        auto sel = std::make_unique<hn::CopyGuardSelection>();
        auto hit = fake_hit(2, 10, 20);
        hit.hits[0].verified = false;
        hit.hits[1].verified = false;
        hn::CopyGuardInput in;
        in.hit = &hit;
        in.cur_pos = 50000;
        in.context_len = 100000;
        CHECK(cg.select(in, *sel) == 0);
        CHECK(cg.stats().suppressed_no_evidence == 1);
        hit.hits[1].verified = true;
        CHECK(cg.select(in, *sel) > 0);
    }
    // reset() clears the rate accounting.
    {
        hn::CopyGuardDSA cg(make_cfg());
        auto sel = std::make_unique<hn::CopyGuardSelection>();
        auto hit = fake_hit(2, 10, 20);
        hn::CopyGuardInput in;
        in.hit = &hit;
        in.cur_pos = 50000;
        in.context_len = 100000;
        cg.select(in, *sel);
        CHECK(cg.stats().evaluated == 1);
        cg.reset();
        CHECK(cg.stats().evaluated == 0);
        CHECK(cg.stats().triggered == 0);
    }
    std::printf("[Suite 6] rho_max cap, entropy gate, verified-evidence gate, "
                "reset OK\n");
}

// ---------------------------------------------------------------------------
// Suite 7: HashNeedleL3 -> CopyGuardDSA end to end
// ---------------------------------------------------------------------------

void test_end_to_end() {
    hn::HashNeedleConfig hcfg;
    hcfg.verify_with_tokens = true;
    auto table = std::make_unique<hn::HashNeedleL3>(hcfg);

    constexpr uint32_t kCtx = 64 * 1024;
    std::vector<int32_t> toks(kCtx);
    Rng rng(0x7950A3D0BADULL);
    for (uint32_t i = 0; i < kCtx; ++i) {
        toks[i] = static_cast<int32_t>(rng.below(4096) + 10);
    }
    // Two competing occurrences of the same literal (look-alike copying case).
    const int32_t pat[4] = {600001, 600002, 600003, 600004};
    const uint32_t occ[2] = {5000, 41000};
    for (uint32_t o = 0; o < 2; ++o) {
        for (uint32_t j = 0; j < 4; ++j) toks[occ[o] + j] = pat[j];
    }
    table->ingest_tokens(toks.data(), toks.size(), 0);
    table->set_token_view(toks.data(), toks.size());

    const auto hit = table->lookup(pat[0], pat[1], pat[2], pat[3]);
    CHECK(hit.rep_t == 2);
    CHECK(hit.hits[0].verified && hit.hits[1].verified);

    hn::CopyGuardDSA cg(make_cfg());
    auto sel = std::make_unique<hn::CopyGuardSelection>();

    std::vector<uint32_t> shared(hn::kSharedTopK);
    for (uint32_t i = 0; i < hn::kSharedTopK; ++i) shared[i] = i * 29u;  // < 60k
    std::sort(shared.begin(), shared.end());

    hn::CopyGuardInput in;
    in.hit = &hit;
    in.cur_pos = kCtx - 1;
    in.context_len = kCtx;
    in.shared_topk = shared.data();
    in.n_shared = hn::kSharedTopK;
    in.shared_is_sorted = true;

    const uint32_t rows = cg.select(in, *sel);
    CHECK(rows > 0);
    CHECK(rows <= hn::kMaxPrivateTotal);
    CHECK(sel->triggered);

    // Every repaired head must actually surface tokens from the matched blocks
    // (that is the evidence CopyGuard exists to restore).
    uint32_t heads_with_evidence = 0, repaired_heads = 0;
    for (uint32_t l = 0; l < hn::kDsaLayers; ++l) {
        const auto& ls = sel->layer[l];
        for (uint32_t hh = 0; hh < ls.n_heads; ++hh) {
            ++repaired_heads;
            bool any = false;
            for (uint32_t t = 0; t < ls.n_tokens[hh]; ++t) {
                const uint32_t p = ls.tokens[hh][t];
                for (uint32_t b = 0; b < hit.n_blocks; ++b) {
                    const uint32_t lo = hit.hits[b].span_begin;
                    if (p >= lo && p < lo + hit.hits[b].span_len) { any = true; break; }
                }
                if (any) break;
            }
            if (any) ++heads_with_evidence;
        }
    }
    CHECK(repaired_heads == hn::kDsaLayers * hn::kMaxBlindHeadsPerLayer);  // 32
    CHECK(heads_with_evidence == repaired_heads);

    std::printf("[Suite 7] end-to-end: rep_t=2 -> %u repaired heads, %u extra KV "
                "rows (+%.2f%% of 16384) OK\n",
                repaired_heads, rows, 100.0 * rows / 16384.0);
}

}  // namespace

int main() {
    test_footprint_and_packing();
    test_ingest_lookup_basics();
    test_8m_needle_haystack();
    test_copyguard_trigger_gate();
    test_copyguard_bounds_and_dedup();
    test_copyguard_rho_and_entropy();
    test_end_to_end();

    std::printf("SUMMARY: passed=%d failed=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
