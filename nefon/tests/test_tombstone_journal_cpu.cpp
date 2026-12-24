#include "nemochonk_tombstone_journal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tj = hf::nemochonk::tombstone_journal;

static int g_passed = 0;
static int g_failed = 0;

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

namespace {

struct TestRng {
    uint64_t state = 0;
    explicit TestRng(uint64_t s) : state(s) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform(double lo = 0.0, double hi = 1.0) {
        const double u =
            static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * u;
    }
};

// ============================================================================
// Suite 1: TombstoneBitmap (8M-Scale Memory, Word-Ops, Edge Cases)
// ============================================================================
void test_tombstone_bitmap() {
    // 1. Exact memory budgets: 1 MiB @ 8 Mi tokens (<= 1.01 MiB total),
    //    128 KiB @ 1 Mi tokens.
    {
        constexpr size_t k8Mi = 8ULL * 1024ULL * 1024ULL;  // 8,388,608
        constexpr size_t k1Mi = 1ULL * 1024ULL * 1024ULL;  // 1,048,576
        tj::TombstoneBitmap bm8m(k8Mi);
        CHECK(bm8m.num_tokens() == k8Mi);
        CHECK(bm8m.word_count() == k8Mi / 64);
        CHECK(bm8m.bitmap_bytes() == 1048576ULL);  // exact 1.00 MiB
        CHECK(bm8m.memory_bytes() <=
              static_cast<size_t>(1.01 * 1024.0 * 1024.0));
        CHECK(bm8m.dead_count() == 0);
        CHECK(bm8m.live_count() == k8Mi);
        CHECK(bm8m.dead_ratio() == 0.0);

        // Large span tombstoning inside 8M bitmap + double-tombstone idempotency.
        const size_t n1 = bm8m.mark_range_dead(1000003, 1250007);
        CHECK(n1 == 250004);
        CHECK(bm8m.dead_count() == 250004);
        CHECK(bm8m.recount_dead() == 250004);
        CHECK(!bm8m.is_dead(1000002));
        CHECK(bm8m.is_dead(1000003));
        CHECK(bm8m.is_dead(1250006));
        CHECK(!bm8m.is_dead(1250007));

        // Double-tombstone exact same range -> 0 newly dead!
        CHECK(bm8m.mark_range_dead(1000003, 1250007) == 0);
        CHECK(bm8m.dead_count() == 250004);

        // Partially overlapping range [1200000, 1300000): only [1250007, 1300000) new!
        const size_t n2 = bm8m.mark_range_dead(1200000, 1300000);
        CHECK(n2 == (1300000 - 1250007));
        CHECK(bm8m.dead_count() == (1300000 - 1000003));
        CHECK(bm8m.recount_dead() == bm8m.dead_count());
        CHECK(bm8m.count_dead_in_range(1000000, 1300005) ==
              (1300000 - 1000003));

        tj::TombstoneBitmap bm1m(k1Mi);
        CHECK(bm1m.bitmap_bytes() == 131072ULL);  // exact 128 KiB
        CHECK(bm1m.memory_bytes() <= 129ULL * 1024ULL);

        std::printf("[TombstoneBitmap] 8Mi_bytes=%zu (%.4f MiB) 1Mi_bytes=%zu "
                    "(%.2f KiB) 8Mi_dead=%zu\n",
                    bm8m.memory_bytes(),
                    static_cast<double>(bm8m.memory_bytes()) /
                        (1024.0 * 1024.0),
                    bm1m.memory_bytes(),
                    static_cast<double>(bm1m.memory_bytes()) / 1024.0,
                    bm8m.dead_count());
    }

    // 2. Exhaustive bit-alignment & word-boundary fuzzing + edge cases.
    {
        constexpr size_t N = 263;  // 4 full words + 7 trailing bits
        tj::TombstoneBitmap bm(N);
        std::vector<uint8_t> ref(N, 0);

        // Edge cases: empty range, inverted range, OOB single & range.
        CHECK(bm.mark_range_dead(10, 10) == 0);
        CHECK(bm.mark_range_dead(50, 20) == 0);
        CHECK(bm.mark_range_dead(N, N + 100) == 0);
        CHECK(!bm.mark_dead(N));
        CHECK(!bm.mark_dead(N + 99999));
        CHECK(!bm.is_dead(N));
        CHECK(!bm.is_dead(N + 99999));
        CHECK(bm.dead_count() == 0);

        // Exact boundary checks (bit 0, bit 63, bit 64, bit 127, bit N-1).
        CHECK(bm.mark_dead(0));
        CHECK(!bm.mark_dead(0));  // idempotent
        ref[0] = 1;
        CHECK(bm.mark_dead(63));
        ref[63] = 1;
        CHECK(bm.mark_dead(64));
        ref[64] = 1;
        CHECK(bm.mark_dead(N - 1));
        ref[N - 1] = 1;

        // OOB clamping on mark_range_dead(N - 3, N + 50)
        const size_t clamped_added = bm.mark_range_dead(N - 3, N + 50);
        CHECK(clamped_added == 2);  // N-3 and N-2 were live; N-1 already dead
        ref[N - 3] = 1;
        ref[N - 2] = 1;

        // Random range operations compared against byte-array reference.
        TestRng rng(0x7011B5704E000001ULL);
        for (int iter = 0; iter < 150; ++iter) {
            const size_t a = static_cast<size_t>(rng.next_u64() % (N + 10));
            const size_t b = static_cast<size_t>(rng.next_u64() % (N + 10));
            size_t expected_new = 0;
            if (a < N && a < b) {
                const size_t hi = std::min(b, N);
                for (size_t i = a; i < hi; ++i) {
                    if (ref[i] == 0) {
                        ref[i] = 1;
                        ++expected_new;
                    }
                }
            }
            const size_t got_new = bm.mark_range_dead(a, b);
            CHECK(got_new == expected_new);
            size_t total_ref = 0;
            for (size_t i = 0; i < N; ++i) {
                CHECK(bm.is_dead(i) == (ref[i] != 0));
                total_ref += ref[i];
            }
            CHECK(bm.dead_count() == total_ref);
            CHECK(bm.recount_dead() == total_ref);
            CHECK(bm.live_count() == N - total_ref);
            CHECK(std::abs(bm.dead_ratio() -
                           static_cast<double>(total_ref) /
                               static_cast<double>(N)) < 1e-15);

            // Cross-check count_dead_in_range on random probe window.
            const size_t q0 = static_cast<size_t>(rng.next_u64() % (N + 5));
            const size_t q1 = static_cast<size_t>(rng.next_u64() % (N + 5));
            size_t ref_win = 0;
            if (q0 < N && q0 < q1) {
                for (size_t i = q0; i < std::min(q1, N); ++i) {
                    ref_win += ref[i];
                }
            }
            CHECK(bm.count_dead_in_range(q0, q1) == ref_win);
        }

        // Mark all dead -> check word_all_dead including partial tail word!
        bm.mark_range_dead(0, N);
        for (size_t w = 0; w < bm.word_count(); ++w) {
            CHECK(bm.word_has_any_dead(w));
            CHECK(bm.word_all_dead(w));
        }
        CHECK(bm.dead_count() == N && bm.dead_ratio() == 1.0);

        // Shrink resize clears bits beyond new length and updates dead_count.
        bm.resize(70);
        CHECK(bm.num_tokens() == 70);
        CHECK(bm.dead_count() == 70);
        CHECK(bm.recount_dead() == 70);
        CHECK(!bm.is_dead(70));
        bm.resize(130);
        CHECK(bm.dead_count() == 70);
        CHECK(bm.recount_dead() == 70);
        CHECK(bm.is_dead(69) && !bm.is_dead(70));

        bm.clear_all();
        CHECK(bm.dead_count() == 0 && bm.recount_dead() == 0);
        CHECK(!bm.word_has_any_dead(0));
    }
}

// ============================================================================
// Suite 2: FileSpanIndex, AppendOnlyHunkJournal, Erratum Headers & GDP Anchors
// ============================================================================
void test_file_span_index_and_journal() {
    // 1. Deterministic Erratum Header formatting (arXiv:2606.17107 mitigation).
    {
        CHECK(tj::format_erratum_header("src/engine.cpp", 42, 88) ==
              "[ERRATUM: supersedes src/engine.cpp lines 42-88; treat prior "
              "lines as obsolete]");
        CHECK(tj::format_erratum_header("src/engine.cpp", 88, 42) ==
              "[ERRATUM: supersedes src/engine.cpp lines 42-88; treat prior "
              "lines as obsolete]");
        CHECK(tj::format_erratum_header("include/types.hpp::Config", 15, 15) ==
              "[ERRATUM: supersedes include/types.hpp::Config lines 15-15; "
              "treat prior lines as obsolete]");
    }

    // 2. Multi-commit edit chain + partial-file span preservation + GDP anchors
    //    + compaction threshold check.
    {
        tj::AppendOnlyHunkJournal journal(4096);

        // Initial repository ingest: 3 files, with engine.cpp split into 3 spans.
        const uint64_t s_hdr = journal.ingest_span("include/types.hpp", 1, 120, 600);
        const uint64_t s_e1 = journal.ingest_span("src/engine.cpp", 1, 100, 500);
        const uint64_t s_e2 = journal.ingest_span("src/engine.cpp", 101, 200, 500);
        const uint64_t s_e3 = journal.ingest_span("src/engine.cpp", 201, 300, 500);
        const uint64_t s_util = journal.ingest_span("src/util.cpp", 1, 80, 400);
        CHECK(s_hdr == 1 && s_e1 == 2 && s_e2 == 3 && s_e3 == 4 && s_util == 5);
        CHECK(journal.total_tokens() == 2500);
        CHECK(journal.live_tokens() == 2500);
        CHECK(journal.dead_tokens() == 0);
        CHECK(journal.span_index().active_span_count() == 5);
        CHECK(!journal.needs_compaction(0.25));

        const auto a0 = journal.record_gdp_checkpoint();
        CHECK(a0.anchor_pos == 2500 && a0.commit_seq == 0 &&
              a0.live_tokens_before == 2500 && a0.dead_tokens_before == 0);

        // Commit 1: edit src/engine.cpp lines 110..180 -> ONLY s_e2 [1100, 1600)
        // is tombstoned; s_e1 and s_e3 remain LIVE!
        const auto c1 = journal.apply_edit("src/engine.cpp", 110, 180, 520, 101, 205);
        CHECK(c1.commit_seq == 1);
        CHECK(c1.tombstoned_ranges.size() == 1);
        CHECK(c1.tombstoned_ranges[0] == (std::pair<size_t, size_t>{1100, 1600}));
        CHECK(c1.newly_tombstoned_tokens == 500);
        CHECK(c1.appended_token_start == 2500 && c1.appended_token_end == 3020);
        CHECK(c1.gdp_anchor.anchor_pos == 2500);
        CHECK(c1.gdp_anchor.commit_seq == 1);
        CHECK(c1.gdp_anchor.live_tokens_before == 2000);
        CHECK(c1.gdp_anchor.dead_tokens_before == 500);
        // Opus Window #1 P2 (C5): s_e2 (lines 101..200) is tombstoned IN FULL,
        // so the erratum must name the WHOLE superseded span union
        // [101,200] — not just the edited lines [110,180].
        CHECK(c1.superseded_line_start == 101);
        CHECK(c1.superseded_line_end == 200);
        CHECK(c1.erratum_header ==
              "[ERRATUM: supersedes src/engine.cpp lines 101-200; treat prior "
              "lines as obsolete]");
        CHECK(journal.dead_tokens() == 500);
        CHECK(journal.live_tokens() == 2520);
        CHECK(journal.total_tokens() == 3020);
        // Verify sibling spans of engine.cpp stayed live!
        CHECK(!journal.bitmap().is_dead(600));   // s_e1 start
        CHECK(!journal.bitmap().is_dead(1099));  // s_e1 end-1
        CHECK(journal.bitmap().is_dead(1100));   // s_e2 start
        CHECK(journal.bitmap().is_dead(1599));   // s_e2 end-1
        CHECK(!journal.bitmap().is_dead(1600));  // s_e3 start
        CHECK(!journal.bitmap().is_dead(2500));  // new hunk start
        CHECK(journal.span_index().active_spans_for_file("src/engine.cpp").size() == 3);

        // Commit 2: second edit in chain overlapping BOTH c1 (lines 101..205)
        // AND s_e3 (lines 201..300) via lines 195..250!
        const auto c2 = journal.apply_edit("src/engine.cpp", 195, 250, 700, 101, 300);
        CHECK(c2.commit_seq == 2);
        CHECK(c2.tombstoned_ranges.size() == 2);
        CHECK(c2.newly_tombstoned_tokens == 500 + 520);  // s_e3 + c1
        CHECK(journal.dead_tokens() == 500 + 500 + 520);
        CHECK(journal.total_tokens() == 3020 + 700);
        CHECK(journal.live_tokens() == 3720 - 1520);
        CHECK(c2.gdp_anchor.anchor_pos == 3020);
        CHECK(c2.gdp_anchor.live_tokens_before == 1500);
        CHECK(journal.span_index().active_spans_for_file("src/engine.cpp").size() == 2);
        // C5: c2 tombstones c1's span [101,205] AND s_e3 [201,300] in full ->
        // erratum names the whole union [101,300].
        CHECK(c2.superseded_line_start == 101);
        CHECK(c2.superseded_line_end == 300);
        CHECK(c2.erratum_header ==
              "[ERRATUM: supersedes src/engine.cpp lines 101-300; treat prior "
              "lines as obsolete]");

        // Dead ratio is 1520 / 3720 = 40.86% >= 25% -> needs_compaction(0.25) == true!
        CHECK(journal.dead_ratio() > 0.40);
        CHECK(journal.needs_compaction(0.25));
        CHECK(!journal.needs_compaction(0.50));

        // Commit 3: repeated edit on same lines (chain depth 3) + Commit 4: delete file.
        const auto c3 = journal.apply_edit("src/engine.cpp", 150, 160, 680, 101, 300);
        CHECK(c3.commit_seq == 3 && c3.newly_tombstoned_tokens == 700);
        CHECK(journal.dead_tokens() == 1520 + 700);
        // C5: c3 tombstons c2's span [101,300] in full -> union [101,300].
        CHECK(c3.superseded_line_start == 101);
        CHECK(c3.superseded_line_end == 300);
        CHECK(c3.erratum_header ==
              "[ERRATUM: supersedes src/engine.cpp lines 101-300; treat prior "
              "lines as obsolete]");

        const auto c4 = journal.delete_file("src/util.cpp", 20);
        CHECK(c4.commit_seq == 4 && c4.newly_tombstoned_tokens == 400);
        CHECK(c4.erratum_header ==
              "[ERRATUM: supersedes src/util.cpp lines 1-80; treat prior lines "
              "as obsolete]");
        CHECK(journal.span_index().active_spans_for_file("src/util.cpp").empty());

        // Commit 5: edit to non-existent file (0 superseded spans, appends cleanly).
        const auto c5 = journal.apply_edit("src/brand_new.cpp", 1, 40, 200);
        CHECK(c5.commit_seq == 5 && c5.newly_tombstoned_tokens == 0);
        CHECK(c5.tombstoned_ranges.empty());
        // C5: no spans superseded -> union is just the edited range [1,40].
        CHECK(c5.superseded_line_start == 1 && c5.superseded_line_end == 40);
        CHECK(c5.erratum_header ==
              "[ERRATUM: supersedes src/brand_new.cpp lines 1-40; treat prior "
              "lines as obsolete]");
        CHECK(journal.span_index().active_spans_for_file("src/brand_new.cpp").size() == 1);

        // Verify live_token_positions consistency across all 5 commits.
        const auto live_pos = journal.live_token_positions();
        CHECK(live_pos.size() == journal.live_tokens());
        for (size_t i = 0; i < live_pos.size(); ++i) {
            CHECK(!journal.bitmap().is_dead(live_pos[i]));
            if (i > 0) {
                CHECK(live_pos[i] > live_pos[i - 1]);
            }
        }
        CHECK(journal.bitmap().recount_dead() == journal.dead_tokens());
        CHECK(journal.entries().size() == 5);
        CHECK(journal.checkpoints().size() == 6);  // 1 explicit + 5 edits
        CHECK(journal.latest_anchor() == c5.gdp_anchor);

        std::printf("[AppendOnlyHunkJournal] commits=%llu total=%zu live=%zu "
                    "dead=%zu dead_ratio=%.3f needs_compact(0.25)=%d\n",
                    static_cast<unsigned long long>(journal.commit_seq()),
                    journal.total_tokens(), journal.live_tokens(),
                    journal.dead_tokens(), journal.dead_ratio(),
                    journal.needs_compaction(0.25) ? 1 : 0);
    }
}

// ============================================================================
// Suite 3: Exact DSA Top-K Tombstone Masking + 0-Change Certificate (1,000 Q)
// ============================================================================
void test_dsa_topk_masking_and_certificate() {
    TestRng rng(0xCE471F1CA7E00003ULL);

    int total_queries = 0;
    int certified_pass = 0;
    int zero_tombstone_queries = 0;
    int zero_tombstone_bit_identical = 0;
    int hit_tombstone_queries = 0;

    // 1,000 randomized queries covering float/double, -FLT_MAX/-inf, ties,
    // 0-tombstone queries, heavy-tombstone queries, and K > live_count.
    for (int q = 0; q < 1000; ++q) {
        const size_t n = 64 + static_cast<size_t>(rng.next_u64() % 1024);
        const size_t k_choices[5] = {1, 8, 32, 64, 128};
        const size_t top_k = k_choices[q % 5];

        tj::TombstoneBitmap bm(n);
        // Tombstone 2-6 random spans.
        const int n_spans = 2 + static_cast<int>(rng.next_u64() % 5);
        for (int s = 0; s < n_spans; ++s) {
            const size_t a = static_cast<size_t>(rng.next_u64() % n);
            const size_t len = 1 + static_cast<size_t>(rng.next_u64() % (n / 4 + 1));
            bm.mark_range_dead(a, std::min(n, a + len));
        }

        const bool force_clean_topk = (q % 3 == 0) && (bm.live_count() >= top_k);
        const bool inject_ties = (q % 7 == 0);
        const auto mode = (q % 2 == 0) ? tj::TombstoneMaskMode::NegMaxFinite
                                       : tj::TombstoneMaskMode::NegInfinity;

        if (q < 750) {
            std::vector<float> scores(n);
            for (size_t i = 0; i < n; ++i) {
                float v = static_cast<float>(rng.uniform(-25.0, 25.0));
                if (inject_ties) {
                    v = std::round(v * 2.0f) * 0.5f;  // frequent exact ties!
                }
                if (force_clean_topk && bm.is_dead(i)) {
                    v -= 40.0f;  // ensure 0 tombstones in unmasked Top-K
                }
                scores[i] = v;
            }
            const auto cert = tj::verify_zero_change_certificate(
                scores.data(), n, top_k, bm, mode);
            ++total_queries;
            CHECK(cert.valid);
            CHECK(cert.certified);
            CHECK(cert.exact_compacted_parity);
            CHECK(cert.compacted_mismatches == 0);
            CHECK(cert.dead_leaked_into_masked_topk == 0);
            if (cert.certified) {
                ++certified_pass;
            }
            if (cert.unmasked_had_zero_tombstones) {
                ++zero_tombstone_queries;
                CHECK(cert.bit_identical_to_unmasked);
                if (cert.bit_identical_to_unmasked) {
                    ++zero_tombstone_bit_identical;
                }
            } else {
                ++hit_tombstone_queries;
            }
        } else {
            std::vector<double> scores(n);
            for (size_t i = 0; i < n; ++i) {
                double v = rng.uniform(-50.0, 50.0);
                if (inject_ties) {
                    v = std::round(v);
                }
                if (force_clean_topk && bm.is_dead(i)) {
                    v -= 80.0;
                }
                scores[i] = v;
            }
            const auto cert = tj::verify_zero_change_certificate(
                scores.data(), n, top_k, bm, mode);
            ++total_queries;
            CHECK(cert.valid);
            CHECK(cert.certified);
            CHECK(cert.exact_compacted_parity);
            CHECK(cert.compacted_mismatches == 0);
            CHECK(cert.dead_leaked_into_masked_topk == 0);
            if (cert.certified) {
                ++certified_pass;
            }
            if (cert.unmasked_had_zero_tombstones) {
                ++zero_tombstone_queries;
                CHECK(cert.bit_identical_to_unmasked);
                if (cert.bit_identical_to_unmasked) {
                    ++zero_tombstone_bit_identical;
                }
            } else {
                ++hit_tombstone_queries;
            }
        }
    }

    CHECK(total_queries == 1000);
    CHECK(certified_pass == 1000);
    CHECK(zero_tombstone_queries > 200);
    CHECK(zero_tombstone_bit_identical == zero_tombstone_queries);
    CHECK(hit_tombstone_queries > 200);

    // Direct mask_scores_with_tombstones & edge cases.
    {
        tj::TombstoneBitmap bm(130);
        bm.mark_range_dead(10, 75);
        std::vector<float> sc(150, 3.25f);  // longer than bitmap!
        const size_t masked = tj::mask_scores_with_tombstones(
            sc.data(), sc.size(), bm, tj::TombstoneMaskMode::NegMaxFinite);
        CHECK(masked == 65);
        for (size_t i = 0; i < sc.size(); ++i) {
            if (i >= 10 && i < 75) {
                CHECK(sc[i] == -std::numeric_limits<float>::max());
            } else {
                CHECK(sc[i] == 3.25f);
            }
        }

        // All-dead bitmap -> effective_k == 0, still certified!
        tj::TombstoneBitmap all_dead(32);
        all_dead.mark_range_dead(0, 32);
        std::vector<float> s32(32, 1.0f);
        const auto c_all_dead = tj::verify_zero_change_certificate(
            s32.data(), s32.size(), 8, all_dead);
        CHECK(c_all_dead.valid && c_all_dead.certified &&
              c_all_dead.effective_k == 0);
        CHECK(c_all_dead.top_k_clamped);  // 8 > 0 live

        // K > live_count -> effective_k == live_count, certified!
        tj::TombstoneBitmap few_live(32);
        few_live.mark_range_dead(0, 29);
        const auto c_few = tj::verify_zero_change_certificate(
            s32.data(), s32.size(), 16, few_live);
        CHECK(c_few.valid && c_few.certified && c_few.effective_k == 3);
        CHECK(c_few.top_k_clamped);  // 16 > 3 live
        CHECK(c_few.safe_top_k(16) == 3 && c_few.safe_top_k(2) == 2);

        // Opus Window #1 P2 (C5): live_count < top_k — effective_k is the SAFE
        // bound. Selecting with effective_k over masked scores excludes all
        // dead tokens, whereas plain top_k leaks dead sentinel entries.
        {
            tj::TombstoneBitmap bm64(64);
            bm64.mark_range_dead(0, 60);  // live tokens: 60..63 only
            std::vector<float> s64(64);
            for (size_t i = 0; i < 64; ++i) {
                s64[i] = static_cast<float>(i);  // strictly increasing
            }
            const auto c_safe = tj::verify_zero_change_certificate(
                s64.data(), s64.size(), 32, bm64);
            CHECK(c_safe.valid && c_safe.certified);
            CHECK(c_safe.live_count == 4);
            CHECK(c_safe.effective_k == 4);
            CHECK(c_safe.top_k_clamped);
            CHECK(c_safe.safe_top_k(32) == 4);

            std::vector<float> masked(s64);
            tj::mask_scores_with_tombstones(masked.data(), masked.size(), bm64);
            // Safe bound: only live tokens selected.
            const auto safe_topk = tj::select_topk_scores(
                masked.data(), masked.size(), c_safe.effective_k);
            CHECK(safe_topk.size() == 4);
            for (const auto& item : safe_topk) {
                CHECK(!bm64.is_dead(item.token_idx));
            }
            // Hazard demonstrated: plain top_k = 32 pads with 28 dead entries.
            const auto unsafe_topk = tj::select_topk_scores(
                masked.data(), masked.size(), 32);
            CHECK(unsafe_topk.size() == 32);
            size_t dead_in_unsafe = 0;
            for (const auto& item : unsafe_topk) {
                if (bm64.is_dead(item.token_idx)) {
                    ++dead_in_unsafe;
                }
            }
            CHECK(dead_in_unsafe == 28);
        }

        // Live score equal to -FLT_MAX fails NegMaxFinite cleanly, passes NegInfinity.
        tj::TombstoneBitmap bm4(4);
        bm4.mark_dead(1);
        std::vector<float> edge_sc = {1.0f, 5.0f, -std::numeric_limits<float>::max(), 2.0f};
        CHECK(!tj::verify_zero_change_certificate(
                   edge_sc.data(), 4, 2, bm4, tj::TombstoneMaskMode::NegMaxFinite)
                   .valid);
        CHECK(tj::verify_zero_change_certificate(
                  edge_sc.data(), 4, 2, bm4, tj::TombstoneMaskMode::NegInfinity)
                  .certified);

        // NaN score cleanly rejected.
        edge_sc[0] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!tj::verify_zero_change_certificate(edge_sc.data(), 4, 2, bm4).valid);
    }

    std::printf("[ZeroChangeCertificate] certified=%d/%d zero_tomb_bit_exact=%d/%d "
                "hit_tomb_queries=%d\n",
                certified_pass, total_queries, zero_tombstone_bit_identical,
                zero_tombstone_queries, hit_tombstone_queries);
}

// ============================================================================
// Suite 4: DSA-RevIdx Reverse-Attention Block Graph (512-Token Blocks)
// ============================================================================
void test_dsa_revidx_graph() {
    // 1. 1-hop / 2-hop / 3-hop chain + causal enforcement + deduplication.
    {
        tj::DsaReverseAttentionIndex idx(20, 512, true);
        CHECK(idx.block_tokens() == 512);
        CHECK(idx.block_of_token(0) == 0);
        CHECK(idx.block_of_token(511) == 0);
        CHECK(idx.block_of_token(512) == 1);

        // Self-edge & acausal edge rejected.
        CHECK(!idx.record_block_attention(5, 5));
        CHECK(!idx.record_block_attention(3, 7));

        // Chain: 2 -> 5 -> 9 -> 14, plus branch 2 -> 6 -> 12 and duplicate edge.
        CHECK(idx.record_block_attention(5, 2));
        CHECK(idx.record_block_attention(5, 2));  // duplicate -> deduplicated
        CHECK(idx.record_block_attention(6, 2));
        CHECK(idx.record_block_attention(9, 5));
        CHECK(idx.record_block_attention(12, 6));
        CHECK(idx.record_block_attention(14, 9));
        CHECK(idx.edge_count() == 5);

        const auto h0 = idx.affected_downstream_blocks({2}, 0, 0.99);
        CHECK(!h0.should_fallback_to_suffix_prefill && h0.affected_blocks.empty());

        const auto h1 = idx.affected_downstream_blocks({2}, 1, 0.99);
        CHECK(!h1.should_fallback_to_suffix_prefill);
        CHECK(h1.affected_blocks == (std::vector<uint32_t>{5, 6}));
        CHECK(h1.hops_explored == 1);

        const auto h2 = idx.affected_downstream_blocks({2}, 2, 0.99);
        CHECK(!h2.should_fallback_to_suffix_prefill);
        CHECK(h2.affected_blocks == (std::vector<uint32_t>{5, 6, 9, 12}));
        CHECK(h2.hops_explored == 2);

        const auto h3 = idx.affected_downstream_blocks({2}, 3, 0.99);
        CHECK(!h3.should_fallback_to_suffix_prefill);
        CHECK(h3.affected_blocks == (std::vector<uint32_t>{5, 6, 9, 12, 14}));
        CHECK(h3.hops_explored == 3);

        // Modified source block itself is never returned in affected_blocks.
        const auto multi = idx.affected_downstream_blocks({2, 5}, 1, 0.99);
        CHECK(multi.affected_blocks == (std::vector<uint32_t>{6, 9}));

        // Empty & OOB queries handled safely.
        CHECK(idx.affected_downstream_blocks({}, 2, 0.2).affected_blocks.empty());
        CHECK(idx.affected_downstream_blocks({999}, 2, 0.2).affected_blocks.empty());

        // Opus Window #1 P2 (C5): fail-open guards — coverage_ok / truncated.
        // h0 (max_hops=0): cut off immediately with frontier {2} unexplored.
        CHECK(h0.truncated && !h0.coverage_ok);
        CHECK(h0.unexplored_block_count == 1ULL);
        CHECK(h0.out_of_range_src_count == 0ULL);
        // h1/h2/h3: hop budget exhausted with unexplored frontier remaining.
        CHECK(h1.truncated && !h1.coverage_ok);
        CHECK(h1.unexplored_block_count == 2ULL);  // {5,6}
        CHECK(h2.truncated && !h2.coverage_ok);
        CHECK(h2.unexplored_block_count == 2ULL);  // {9,12}
        CHECK(h3.truncated && !h3.coverage_ok);
        CHECK(h3.unexplored_block_count == 1ULL);  // {14}
        CHECK(multi.truncated && !multi.coverage_ok);  // frontier {6,9}
        // One more hop explores the whole chain -> full coverage.
        const auto h4 = idx.affected_downstream_blocks({2}, 4, 0.99);
        CHECK(!h4.truncated && h4.coverage_ok);
        CHECK(h4.affected_blocks == (std::vector<uint32_t>{5, 6, 9, 12, 14}));
        CHECK(h4.hops_explored == 4);
        // Out-of-range source blocks are COUNTED, never silent.
        const auto oob = idx.affected_downstream_blocks({2, 999, 1000}, 4, 0.99);
        CHECK(!oob.coverage_ok);
        CHECK(oob.out_of_range_src_count == 2ULL);
        CHECK(!oob.truncated);  // 4 hops fully explore the chain
        CHECK(oob.affected_blocks == (std::vector<uint32_t>{5, 6, 9, 12, 14}));
        const auto all_oob = idx.affected_downstream_blocks({999}, 2, 0.2);
        CHECK(all_oob.affected_blocks.empty());
        CHECK(!all_oob.coverage_ok);
        CHECK(all_oob.out_of_range_src_count == 1ULL);
        const auto empty_q = idx.affected_downstream_blocks({}, 2, 0.2);
        CHECK(empty_q.coverage_ok && !empty_q.truncated);  // vacuous query
        // Cumulative counters across queries on this index.
        CHECK(idx.total_out_of_range_src_blocks() >= 4ULL);
        CHECK(idx.total_truncated_queries() >= 5ULL);
    }

    // 2. Central-header auto-fallback vs surgical leaf-file re-append
    //    (1,000-block = 512K-token repo).
    {
        constexpr size_t kBlocks = 1000;
        tj::DsaReverseAttentionIndex idx(kBlocks, 512, true);

        // Central header block 0 attended to by 350 downstream blocks (35%).
        for (uint32_t b = 1; b <= 350; ++b) {
            CHECK(idx.record_block_attention(b * 2 < kBlocks ? b * 2 : b, 0));
        }
        // Leaf file block 400 attended to by 3 direct blocks + 1 second-hop block.
        CHECK(idx.record_block_attention(405, 400));
        CHECK(idx.record_block_attention(412, 400));
        CHECK(idx.record_block_attention(420, 400));
        CHECK(idx.record_block_attention(450, 412));

        // Leaf edit: 4 / 600 = 0.67% <= 20% -> surgical re-append!
        const auto leaf = idx.affected_downstream_blocks({400}, 2, 0.20);
        CHECK(!leaf.should_fallback_to_suffix_prefill);
        CHECK(leaf.min_modified_block == 400);
        CHECK(leaf.suffix_block_count == 600);
        CHECK(leaf.downstream_block_count == 4);
        CHECK(leaf.affected_blocks == (std::vector<uint32_t>{405, 412, 420, 450}));
        CHECK(leaf.contamination_ratio < 0.01);
        // C5: hop budget (2) exhausted with frontier {450} unexplored.
        CHECK(leaf.truncated && !leaf.coverage_ok);
        CHECK(leaf.unexplored_block_count == 1ULL);

        // Central header edit: > 20% fan-out -> auto-fallback to suffix prefill!
        const auto header = idx.affected_downstream_blocks({0}, 2, 0.20);
        CHECK(header.should_fallback_to_suffix_prefill);
        CHECK(header.affected_blocks.empty());
        CHECK(header.min_modified_block == 0);
        CHECK(header.suffix_block_count == 1000);
        CHECK(header.downstream_block_count >= 350);
        CHECK(header.contamination_ratio > 0.20);
        // C5: hop budget 2 exhausted with frontier {450} unexplored (leaf edge
        // 412->450 was discovered at hop 2) -> truncated, not full coverage.
        CHECK(header.truncated && !header.coverage_ok);
        CHECK(header.unexplored_block_count == 1ULL);
        // One more hop explores {450} (no outgoing edges) -> full coverage.
        const auto header3 = idx.affected_downstream_blocks({0}, 3, 0.20);
        CHECK(header3.coverage_ok && !header3.truncated);
        CHECK(header3.downstream_block_count == header.downstream_block_count);

        std::printf("[DsaRevIdx] leaf(4/600=%.4f fallback=%d) "
                    "central_hdr(%zu/1000=%.4f fallback=%d)\n",
                    leaf.contamination_ratio,
                    leaf.should_fallback_to_suffix_prefill ? 1 : 0,
                    header.downstream_block_count, header.contamination_ratio,
                    header.should_fallback_to_suffix_prefill ? 1 : 0);
    }

    // 3. End-to-end integration: Journal edit -> Tombstone -> RevIdx ranges ->
    //    0-Change Certificate + 8M-scale CSR RAM footprint check.
    {
        tj::AppendOnlyHunkJournal journal;
        journal.ingest_span("hdr.hpp", 1, 50, 512);      // block 0: [0, 512)
        journal.ingest_span("leaf.cpp", 1, 100, 1024);   // blocks 1..2: [512, 1536)
        journal.ingest_span("caller.cpp", 1, 100, 1024); // blocks 3..4: [1536, 2560)
        journal.ingest_span("other.cpp", 1, 100, 5120);  // blocks 5..14: [2560, 7680)

        auto rev = tj::DsaReverseAttentionIndex::for_token_count(
            journal.total_tokens(), 512);
        CHECK(rev.num_blocks() == 15);
        // caller.cpp (block 3) attended to leaf.cpp (block 1); other.cpp (block 7)
        // attended to caller.cpp (block 3).
        CHECK(rev.record_token_attention(1600, 700));   // block 3 <- block 1
        CHECK(rev.record_token_attention(3800, 1700));  // block 7 <- block 3

        const auto edit = journal.apply_edit("leaf.cpp", 20, 60, 1024);
        const auto impact =
            rev.affected_downstream_blocks_for_ranges(edit.tombstoned_ranges, 2, 0.25);
        CHECK(!impact.should_fallback_to_suffix_prefill);
        CHECK(impact.affected_blocks == (std::vector<uint32_t>{3, 7}));
        // C5: hop budget 2 exhausted with frontier {7} unexplored.
        CHECK(impact.truncated && !impact.coverage_ok);
        CHECK(impact.out_of_range_src_count == 0ULL);

        // C5: token ranges extending beyond the index are COUNTED (not
        // silently clipped) and set coverage_ok = false.
        const auto clipped = rev.affected_downstream_blocks_for_ranges(
            {{7680, 999999}}, 2, 0.25);  // blocks 15..1953; index has 15
        CHECK(!clipped.coverage_ok);
        CHECK(clipped.out_of_range_src_count == 1939ULL);
        CHECK(clipped.affected_blocks.empty());
        CHECK(rev.total_out_of_range_src_blocks() >= 1939ULL);

        // Verify 0-Change Certificate on the live journal bitmap.
        TestRng rng(0xE2E0000000000004ULL);
        std::vector<float> scores(journal.total_tokens());
        for (float& s : scores) {
            s = static_cast<float>(rng.uniform(-10.0, 10.0));
        }
        const auto cert = tj::verify_zero_change_certificate(
            scores.data(), scores.size(), 64, journal.bitmap());
        CHECK(cert.certified && cert.compacted_mismatches == 0);

        // 8M-scale (16,384 blocks x 16 edges = 262,144 edges) CSR host RAM <= 2 MiB.
        constexpr size_t k8MiTokens = 8ULL * 1024ULL * 1024ULL;
        auto rev8m = tj::DsaReverseAttentionIndex::for_token_count(k8MiTokens, 512);
        CHECK(rev8m.num_blocks() == 16384);
        for (uint32_t dst = 16; dst < 16384; ++dst) {
            for (uint32_t off = 1; off <= 16; ++off) {
                rev8m.record_block_attention(dst, dst - off);
            }
        }
        rev8m.finalize_csr();
        CHECK(rev8m.edge_count() == (16384 - 16) * 16);
        const size_t ram_bytes = rev8m.memory_bytes();
        CHECK(ram_bytes <= 2ULL * 1024ULL * 1024ULL);
        std::printf("[DsaRevIdx 8M] blocks=%zu edges=%zu host_ram=%zu B (%.3f MiB)\n",
                    rev8m.num_blocks(), rev8m.edge_count(), ram_bytes,
                    static_cast<double>(ram_bytes) / (1024.0 * 1024.0));
    }
}

// ============================================================================
// Suite 5: apply_edit append limits (Opus Audit Window #2 P1)
// Huge / overflowing new_token_count must throw std::length_error BEFORE any
// mutation (strong exception guarantee): no wrap-around bitmap shrink, no
// erased tombstones, no half-superseded spans, no phantom commit_seq.
// ============================================================================
void test_apply_edit_append_limits() {
    {
        tj::AppendOnlyHunkJournal j;
        j.ingest_span("a.cpp", 1, 10, 100);
        // Tombstone the span so we can prove rejections preserve dead bits.
        // (lines 1..5 overlap the span's lines 1..10 -> superseded IN FULL)
        const auto c0 = j.apply_edit("a.cpp", 1, 5, 0);
        CHECK(c0.newly_tombstoned_tokens == 100);
        CHECK(j.dead_tokens() == 100);
        const auto before_entries = j.entries().size();
        const auto before_commits = j.commit_seq();
        const auto before_total = j.total_tokens();
        const auto before_dead = j.dead_tokens();
        const auto before_active = j.span_index().active_span_count();

        auto expect_length_error = [&](size_t n) {
            bool threw = false;
            try {
                j.apply_edit("a.cpp", 1, 10, n);
            } catch (const std::length_error&) {
                threw = true;
            }
            CHECK(threw);
            CHECK(j.entries().size() == before_entries);
            CHECK(j.commit_seq() == before_commits);
            CHECK(j.total_tokens() == before_total);
            CHECK(j.dead_tokens() == before_dead);
            CHECK(j.span_index().active_span_count() == before_active);
        };

        // 2^64-1 (wraps app_start + n), 2^63, limit+1, and a near-SIZE_MAX
        // value (limit and overflow checks both reject it; either way the
        // journal must be untouched).
        expect_length_error(std::numeric_limits<size_t>::max());
        expect_length_error(size_t{1} << 63);
        expect_length_error(tj::kMaxJournalAppendTokens + 1);
        expect_length_error(std::numeric_limits<size_t>::max() -
                            (before_total - 1));

        // Boundary: exactly kMaxJournalAppendTokens is accepted.
        const auto ok = j.apply_edit(
            "a.cpp", 1, 10, static_cast<size_t>(tj::kMaxJournalAppendTokens));
        CHECK(ok.commit_seq == before_commits + 1);
        CHECK(ok.appended_token_end - ok.appended_token_start ==
              tj::kMaxJournalAppendTokens);
        CHECK(j.total_tokens() == before_total + tj::kMaxJournalAppendTokens);
        // The journal still functions normally afterwards.
        const auto c2 = j.apply_edit("a.cpp", 1, 10, 5);
        CHECK(c2.commit_seq == before_commits + 2);
        CHECK(c2.appended_token_end - c2.appended_token_start == 5);
    }

    // Rejected huge appends must not erase existing tombstones (wrap-shrink).
    {
        tj::AppendOnlyHunkJournal j;
        j.ingest_span("a.cpp", 1, 10, 100);
        const auto c1 = j.apply_edit("a.cpp", 1, 10, 0);  // tombstones [0,100)
        CHECK(c1.newly_tombstoned_tokens == 100);
        CHECK(j.dead_tokens() == 100);
        bool threw = false;
        try {
            j.apply_edit("a.cpp", 1, 10, std::numeric_limits<size_t>::max());
        } catch (const std::length_error&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(j.total_tokens() == 100);   // bitmap NOT shrunk
        CHECK(j.dead_tokens() == 100);    // tombstones intact
        CHECK(j.bitmap().is_dead(0) && j.bitmap().is_dead(99));
        CHECK(j.commit_seq() == 1);       // no phantom commit
        CHECK(j.entries().size() == 1);   // no phantom entry
    }
}

// ============================================================================
// Suite 6: Audit2b A5a — geometric reserve growth (no per-edit realloc)
// reserve_span_slot / apply_edit used to reserve(size()+1) on every edit,
// reallocating the span/entry/checkpoint vectors each time (quadratic total
// copy cost: 32k edits ~4.7 s vs ~14 ms). The fix grows geometrically when
// full; this suite proves (a) capacity does NOT grow on every edit, (b) all
// sizes stay correct, (c) growth stays bounded (~2x), and (d) prints a timing
// comparison point with a generous regression bound.
// ============================================================================
void test_audit2b_geometric_reserve() {
    // (a) FileSpanIndex: reserve_span_slot + register_span must not grow the
    // span vector capacity on every registration.
    {
        tj::FileSpanIndex idx;
        const size_t kN = 2000;
        size_t capacity_growths = 0;
        size_t last_cap = idx.all_spans().capacity();
        for (size_t i = 0; i < kN; ++i) {
            idx.reserve_span_slot("f.cpp");
            idx.register_span("f.cpp", static_cast<uint32_t>(i + 1),
                              static_cast<uint32_t>(i + 1), i, i + 1);
            const size_t cap = idx.all_spans().capacity();
            if (cap != last_cap) {
                ++capacity_growths;
                last_cap = cap;
            }
        }
        CHECK(idx.total_span_count() == kN);
        CHECK(idx.all_spans().size() == kN);
        // Geometric growth: O(log n) capacity increases, not one per edit.
        CHECK(capacity_growths <= 16);
        CHECK(capacity_growths < kN / 4);
        // Bounded over-allocation: capacity stays within ~2x of size.
        CHECK(idx.all_spans().capacity() >= kN);
        CHECK(idx.all_spans().capacity() <= 2 * kN + 16);
        // reserve_span_slot on a non-full vector must not change capacity.
        const size_t cap_before = idx.all_spans().capacity();
        idx.reserve_span_slot("f.cpp");
        CHECK(idx.all_spans().capacity() == cap_before);
    }

    // (b) AppendOnlyHunkJournal apply_edit loop: entries_/checkpoints_ grow
    // geometrically and every size stays correct.
    {
        tj::AppendOnlyHunkJournal j;
        const size_t kEdits = 2000;
        size_t entry_growths = 0;
        size_t ckpt_growths = 0;
        size_t last_ecap = j.entries().capacity();
        size_t last_ccap = j.checkpoints().capacity();
        for (size_t i = 0; i < kEdits; ++i) {
            // Disjoint single-line edits on one file; each appends 1 token and
            // supersedes nothing (line i+1 is untouched by earlier spans).
            const auto e = j.apply_edit("g.cpp",
                                        static_cast<uint32_t>(i + 1),
                                        static_cast<uint32_t>(i + 1),
                                        1,
                                        static_cast<uint32_t>(i + 1),
                                        static_cast<uint32_t>(i + 1));
            CHECK(e.commit_seq == i + 1);
            CHECK(e.newly_tombstoned_tokens == 0);
            const size_t ecap = j.entries().capacity();
            const size_t ccap = j.checkpoints().capacity();
            if (ecap != last_ecap) { ++entry_growths; last_ecap = ecap; }
            if (ccap != last_ccap) { ++ckpt_growths; last_ccap = ccap; }
        }
        CHECK(j.entries().size() == kEdits);
        CHECK(j.checkpoints().size() == kEdits);  // one anchor per apply_edit
        CHECK(j.span_index().total_span_count() == kEdits);
        CHECK(j.total_tokens() == kEdits);
        CHECK(j.commit_seq() == kEdits);
        CHECK(entry_growths <= 16);
        CHECK(ckpt_growths <= 16);
        CHECK(j.entries().capacity() >= kEdits);
        CHECK(j.entries().capacity() <= 2 * kEdits + 16);
        CHECK(j.checkpoints().capacity() >= kEdits);
        CHECK(j.checkpoints().capacity() <= 2 * kEdits + 16);
    }

    // (c) Timing comparison point over 32k edits spread across 1024 files
    // (keeps the per-edit span scan O(1) so the measurement isolates the
    // reserve behavior). Printed, plus a generous bound that catches a
    // quadratic reserve regression (old code: ~4.7 s non-ASan) without
    // flaking on slow ASan/CI runs.
    {
        tj::AppendOnlyHunkJournal j;
        const size_t kEdits = 32000;
        const size_t kFiles = 1024;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < kEdits; ++i) {
            const std::string file = "perf_" + std::to_string(i % kFiles) + ".cpp";
            const uint32_t line = static_cast<uint32_t>(i / kFiles + 1);
            j.apply_edit(file, line, line, 1, line, line);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("[Audit2b A5a] %zu edits across %zu files in %.1f ms "
                    "(geometric reserve)\n",
                    kEdits, kFiles, ms);
        CHECK(j.entries().size() == kEdits);
        CHECK(j.total_tokens() == kEdits);
        CHECK(j.commit_seq() == kEdits);
        CHECK(ms < 60000.0);
    }
}

}  // namespace

int main() {
    test_tombstone_bitmap();
    test_file_span_index_and_journal();
    test_dsa_topk_masking_and_certificate();
    test_dsa_revidx_graph();
    test_apply_edit_append_limits();
    test_audit2b_geometric_reserve();

    std::printf("SUMMARY: passed=%d failed=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
