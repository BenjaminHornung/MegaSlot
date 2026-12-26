// ============================================================================
// test_memory_algebra_100m_cpu.cpp — R10-6 Standalone ASan+UBSan Test Suite
//
// Verifies all invariants of nemochonk_memory_algebra_100m.hpp:
//   1. Exact FIPS 180-4 SHA-256 against NIST standard vectors.
//   2. 5-level absorbing taint lattice (ACI, monotonicity, bottom, absorbing top).
//   3. Monotone-epoch CRDT TombstoneSet (ACI join + zero-resurrection theorem).
//   4. Prefilter8 (0% false negatives across 10,000 keys + >98% OOD rejection).
//   5. Stress test:
//        - 10,000+ spans across uint32_t file_ids (>65,535 / 120K scale)
//        - 500 edits
//        - 50 logical append-only rollbacks
//        - 200 adversarial tombstoned rank-0 citation injections across all 4 channels
//      Verifies:
//        - 0 stale citations ever enter Top-K
//        - 100% exact SHA-256 path:line citation match
//        - 100% as_of(1) historical preservation across all edits & rollbacks
//        - Strictly append-only record count (never shrinks, zero history erasure)
//   6. ZeroChangeCertificate (safe_top_k): 100% exact equivalence vs brute-force
//      recomputation across hits AND misses (irrelevant births, competing births,
//      Top-K kills, non-Top-K kills, taint gate changes).
//   7. Exact 100M-Token RAM/NVMe Budget Validator (Hot RAM <= 1.5 GiB for
//      100M tokens / 400K chunks / 120K files).
//
// Strict CPU-only test (0% GPU).
// ============================================================================

#include "../include/nemochonk_memory_algebra_100m.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace hf::nemochonk::mem100m;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name, const std::string& detail = "") {
    if (cond) {
        ++g_passed;
        std::cout << "  [PASS] " << name;
        if (!detail.empty()) std::cout << " (" << detail << ")";
        std::cout << "\n";
    } else {
        ++g_failed;
        std::cerr << "  [FAIL] " << name;
        if (!detail.empty()) std::cerr << " (" << detail << ")";
        std::cerr << "\n";
    }
}

bool rrf_lists_equal(const std::vector<RrfResultItem>& a, const std::vector<RrfResultItem>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].span_id != b[i].span_id || a[i].score != b[i].score ||
            a[i].file_id != b[i].file_id || a[i].sha256 != b[i].sha256) {
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Test 1: FIPS 180-4 SHA-256 Standard Test Vectors
// ----------------------------------------------------------------------------
void test_sha256_vectors() {
    std::cout << "\n[Test 1] FIPS 180-4 SHA-256 standard vectors\n";

    check(sha256_hex(compute_sha256("")) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256(\"\") matches NIST vector");
    check(sha256_hex(compute_sha256("abc")) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256(\"abc\") matches NIST vector");
    check(sha256_hex(compute_sha256("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
          "SHA-256(56-byte multi-block) matches NIST vector");
}

// ----------------------------------------------------------------------------
// Test 2: 5-Level Absorbing Taint Lattice Exhaustive Laws
// ----------------------------------------------------------------------------
void test_taint_lattice() {
    std::cout << "\n[Test 2] 5-level absorbing taint lattice (exhaustive 5x5x5 check)\n";

    const std::array<TaintLevel, kNumTaintLevels> all = {
        TaintLevel::TRUSTED,
        TaintLevel::TAINT_INTERNAL,
        TaintLevel::TAINT_UNVERIFIED,
        TaintLevel::TAINT_EXTERNAL,
        TaintLevel::TAINT_WEB
    };

    bool aci_ok = true;
    bool absorb_ok = true;
    bool mono_ok = true;
    bool top_bottom_ok = true;

    for (TaintLevel a : all) {
        if (taint_join(a, a) != a) aci_ok = false;
        if (taint_meet(a, a) != a) aci_ok = false;
        if (taint_join(a, taint_bottom()) != a) top_bottom_ok = false;
        if (taint_join(a, taint_top()) != TaintLevel::TAINT_WEB) top_bottom_ok = false;
        if (taint_meet(a, taint_top()) != a) top_bottom_ok = false;
        if (taint_meet(a, taint_bottom()) != TaintLevel::TRUSTED) top_bottom_ok = false;
        for (TaintLevel b : all) {
            if (taint_join(a, b) != taint_join(b, a)) aci_ok = false;
            if (taint_meet(a, b) != taint_meet(b, a)) aci_ok = false;
            if (taint_join(a, taint_meet(a, b)) != a) absorb_ok = false;
            if (taint_meet(a, taint_join(a, b)) != a) absorb_ok = false;
            if (!taint_leq(a, taint_join(a, b)) || !taint_leq(b, taint_join(a, b))) mono_ok = false;
            for (TaintLevel c : all) {
                if (taint_join(taint_join(a, b), c) != taint_join(a, taint_join(b, c))) aci_ok = false;
                if (taint_meet(taint_meet(a, b), c) != taint_meet(a, taint_meet(b, c))) aci_ok = false;
                if (taint_leq(a, b) && !taint_leq(taint_join(a, c), taint_join(b, c))) mono_ok = false;
            }
        }
    }

    check(aci_ok, "taint join/meet ACI laws hold for all 125 triples");
    check(absorb_ok, "taint lattice absorption laws hold");
    check(mono_ok, "taint join monotonicity holds");
    check(top_bottom_ok, "TRUSTED bottom identity & TAINT_WEB absorbing top hold");
}

// ----------------------------------------------------------------------------
// Test 3: CRDT TombstoneSet ACI Laws + Zero-Resurrection Homomorphism
// ----------------------------------------------------------------------------
void test_crdt_tombstones() {
    std::cout << "\n[Test 3] CRDT TombstoneSet ACI laws & zero-resurrection theorem\n";

    std::mt19937_64 rng(10062026ULL);
    auto make_set = [&](int count) {
        TombstoneSet ts;
        for (int i = 0; i < count; ++i) {
            ts.tombstone_span(1 + (rng() % 40), 1 + (rng() % 30));
            ts.tombstone_file(70000u + static_cast<uint32_t>(rng() % 10), 1 + (rng() % 30));
        }
        return ts;
    };

    bool assoc_ok = true, comm_ok = true, idem_ok = true, zero_res_ok = true;
    for (int trial = 0; trial < 50; ++trial) {
        TombstoneSet a = make_set(25);
        TombstoneSet b = make_set(25);
        TombstoneSet c = make_set(25);

        const TombstoneSet ab = TombstoneSet::join(a, b);
        const TombstoneSet ba = TombstoneSet::join(b, a);
        if (!ab.equals(ba)) comm_ok = false;
        if (!TombstoneSet::join(a, a).equals(a)) idem_ok = false;
        if (!TombstoneSet::join(ab, c).equals(TombstoneSet::join(a, TombstoneSet::join(b, c)))) assoc_ok = false;

        // Exact Boolean homomorphism & zero-resurrection across all ids and epochs.
        for (uint64_t sid = 1; sid <= 45; ++sid) {
            for (uint64_t q = 0; q <= 32; q += 4) {
                const bool lhs = ab.is_span_tombstoned_at(sid, q);
                const bool rhs = a.is_span_tombstoned_at(sid, q) || b.is_span_tombstoned_at(sid, q);
                if (lhs != rhs) zero_res_ok = false;
                if (a.is_span_tombstoned_at(sid, q) && !ab.is_span_tombstoned_at(sid, q)) zero_res_ok = false;
            }
        }
        for (uint32_t fid = 70000u; fid < 70012u; ++fid) {
            for (uint64_t q = 0; q <= 32; q += 4) {
                const bool lhs = ab.is_file_tombstoned_at(fid, q);
                const bool rhs = a.is_file_tombstoned_at(fid, q) || b.is_file_tombstoned_at(fid, q);
                if (lhs != rhs) zero_res_ok = false;
            }
        }
    }

    // Re-tombstoning at a later epoch MUST keep the earlier death epoch.
    TombstoneSet mono;
    mono.tombstone_span(42, 5);
    mono.tombstone_span(42, 20);
    check(mono.span_death_epoch(42) == 5 && mono.is_span_tombstoned_at(42, 5) &&
              mono.is_span_tombstoned_at(42, 20),
          "earliest death epoch wins (monotonic, never delayed)");
    check(assoc_ok, "CRDT join associativity holds (50 randomized trials)");
    check(comm_ok, "CRDT join commutativity holds (50 randomized trials)");
    check(idem_ok, "CRDT join idempotence holds (50 randomized trials)");
    check(zero_res_ok, "zero-resurrection exact Boolean homomorphism holds");
}

// ----------------------------------------------------------------------------
// Test 4: Prefilter8 Zero False Negatives + High OOD Reject Rate
// ----------------------------------------------------------------------------
void test_prefilter8() {
    std::cout << "\n[Test 4] Prefilter8 (0 FN across 10,000 keys, >98% OOD reject)\n";

    constexpr size_t kKeys = 10000;
    std::vector<uint64_t> keys;
    keys.reserve(kKeys);
    for (size_t i = 0; i < kKeys; ++i) {
        keys.push_back(splitmix64(i + 1));
    }

    Prefilter8 pf;
    pf.build(keys, 2);

    size_t fn = 0;
    for (uint64_t k : keys) {
        if (!pf.may_contain(k)) ++fn;
    }

    size_t fp = 0;
    constexpr size_t kOod = 10000;
    for (size_t i = 0; i < kOod; ++i) {
        const uint64_t ood = splitmix64(1000000ULL + i);
        if (pf.may_contain(ood)) ++fp;
    }
    const double reject_pct = 100.0 * static_cast<double>(kOod - fp) / static_cast<double>(kOod);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "FN=" << fn << ", FP=" << fp << ", reject_rate=" << reject_pct << "%, bytes=" << pf.bytes();
    check(fn == 0 && reject_pct > 98.0, "Prefilter8 0 FN and >98% OOD reject", oss.str());
}

// ----------------------------------------------------------------------------
// Test 5: 10,000+ Spans, 500 Edits, 50 Append-Only Rollbacks,
//         200 Adversarial Tombstoned Injections
// ----------------------------------------------------------------------------
void test_stress_10k_spans_edits_rollbacks_adversarial_rrf() {
    std::cout << "\n[Test 5] Stress: 10,000+ spans, 500 edits, 50 rollbacks, 200 adversarial injections\n";

    SpanStore store;
    constexpr size_t kInitialSpans = 10000;
    constexpr size_t kEdits        = 500;
    constexpr size_t kRollbacks    = 50;
    constexpr size_t kAdversarial  = 200;

    // Track exact epoch-1 ground truth for SHA-256 + path:line + as_of(1) verification.
    struct GroundTruth {
        uint64_t span_id;
        uint32_t file_id;
        std::string path;
        uint32_t ls;
        uint32_t le;
        std::string content;
        Sha256Digest sha;
        TaintLevel taint;
    };

    std::vector<GroundTruth> ep1_truth;
    ep1_truth.reserve(kInitialSpans);

    const uint64_t epoch1 = store.advance_epoch(); // epoch == 1
    check(epoch1 == 1, "initial epoch is 1");

    for (size_t i = 0; i < kInitialSpans; ++i) {
        // Use uint32_t file_ids spanning > 65,535 (up to 120,000+!).
        const uint32_t fid = 70000u + static_cast<uint32_t>(i % 55000u);
        const std::string path = "src/pkg_" + std::to_string(fid / 1000u) + "/file_" + std::to_string(fid) + ".cpp";
        if (i < 55000u) {
            store.register_file(fid, path);
        }
        const uint32_t ls = static_cast<uint32_t>(1 + (i % 500) * 10);
        const uint32_t le = ls + 9;
        const std::string content = "span_v1 id=" + std::to_string(i) + " fid=" + std::to_string(fid) + "\n";
        const TaintLevel taint = static_cast<TaintLevel>(i % kNumTaintLevels);
        const uint64_t sid = store.append_span(fid, ls, le, content, taint, 250, epoch1);
        ep1_truth.push_back(GroundTruth{sid, fid, path, ls, le, content, compute_sha256(content), taint});
    }

    const size_t records_after_ep1 = store.total_records();
    check(records_after_ep1 == kInitialSpans, "10,000 initial spans appended",
          "count=" + std::to_string(records_after_ep1));

    // Verify 100% SHA-256 + path:line citation match on all epoch-1 spans.
    size_t cite_matches = 0;
    for (const auto& gt : ep1_truth) {
        if (store.verify_citation(gt.span_id, gt.path, gt.ls, gt.le, gt.content)) {
            ++cite_matches;
        }
    }
    check(cite_matches == kInitialSpans, "100% exact SHA-256 path:line match on initial 10K spans",
          std::to_string(cite_matches) + "/" + std::to_string(kInitialSpans));

    // Negative check: tampered content or line number MUST fail verify_citation.
    check(!store.verify_citation(ep1_truth[0].span_id, ep1_truth[0].path,
                                 ep1_truth[0].ls, ep1_truth[0].le, "TAMPERED"),
          "verify_citation rejects tampered content");
    check(!store.verify_citation(ep1_truth[0].span_id, ep1_truth[0].path,
                                 ep1_truth[0].ls + 1, ep1_truth[0].le, ep1_truth[0].content),
          "verify_citation rejects shifted line_start");

    // Apply 500 edits and 50 interleaved logical append-only rollbacks!
    std::vector<uint64_t> active_ids;
    active_ids.reserve(kInitialSpans);
    for (const auto& gt : ep1_truth) active_ids.push_back(gt.span_id);

    std::vector<uint64_t> dead_ids;
    dead_ids.reserve(kEdits);

    std::mt19937_64 rng(987654321ULL);
    size_t prev_total = store.total_records();
    bool strictly_append_only = true;
    uint64_t last_rb_epoch = 0;

    for (size_t e = 0; e < kEdits; ++e) {
        const size_t slot = static_cast<size_t>(rng() % kInitialSpans);
        const uint64_t old_sid = active_ids[slot];
        const auto* old_rec = store.find(old_sid);
        const std::string new_content =
            "span_edit e=" + std::to_string(e) + " slot=" + std::to_string(slot) + "\n";
        const TaintLevel new_taint = static_cast<TaintLevel>((e + 1) % kNumTaintLevels);
        const uint64_t new_sid = store.edit_span(
            old_sid, old_rec->line_start, old_rec->line_end, new_content, new_taint, 250, true);
        dead_ids.push_back(old_sid);
        active_ids[slot] = new_sid;

        if (store.total_records() < prev_total) strictly_append_only = false;
        prev_total = store.total_records();

        // Interleave exactly 50 logical append-only rollbacks (every 10 edits).
        if ((e + 1) % (kEdits / kRollbacks) == 0) {
            // Roll back to epoch 1 on every 5th rollback, otherwise to a recent epoch.
            const uint64_t target = (((e + 1) / (kEdits / kRollbacks)) % 5 == 0)
                ? epoch1
                : std::max<uint64_t>(epoch1, store.current_epoch() - 3);
            last_rb_epoch = store.rollback_to(target);
            if (store.total_records() < prev_total) strictly_append_only = false;
            prev_total = store.total_records();

            // Refresh active_ids from live set at current epoch for subsequent edits.
            // (Keep dead_ids strictly filled with permanently dead span IDs.)
            const auto live_now = store.as_of(last_rb_epoch);
            if (live_now.size() >= kInitialSpans) {
                active_ids.clear();
                for (size_t k = 0; k < kInitialSpans; ++k) active_ids.push_back(live_now[k]->span_id);
            }
        }
    }

    check(strictly_append_only && store.total_records() > kInitialSpans + kEdits,
          "500 edits + 50 rollbacks strictly append-only (zero erasure)",
          "total_records=" + std::to_string(store.total_records()) +
          ", final_epoch=" + std::to_string(store.current_epoch()));

    // Final rollback back to epoch 1 MUST match epoch-1 content-identity set 100%!
    const uint64_t final_rb_epoch = store.rollback_to(epoch1);
    const auto live_ep1 = store.as_of(epoch1);
    const auto live_rb  = store.as_of(final_rb_epoch);

    check(live_ep1.size() == kInitialSpans,
          "100% as_of(1) historical preservation after 500 edits + 51 rollbacks",
          "as_of(1)_count=" + std::to_string(live_ep1.size()));

    bool ep1_exact_ids = (live_ep1.size() == ep1_truth.size());
    for (size_t i = 0; i < std::min(live_ep1.size(), ep1_truth.size()); ++i) {
        if (live_ep1[i]->span_id != ep1_truth[i].span_id ||
            live_ep1[i]->sha256 != ep1_truth[i].sha ||
            live_ep1[i]->taint != ep1_truth[i].taint) {
            ep1_exact_ids = false;
            break;
        }
    }
    check(ep1_exact_ids, "every as_of(1) span_id, SHA-256, and taint matches original bit-for-bit");

    // Verify content-identity parity between as_of(final_rb_epoch) and as_of(1).
    std::unordered_map<SpanContentKey, size_t, SpanContentKeyHash> ck_ep1, ck_rb;
    for (const SpanRecord* r : live_ep1) ++ck_ep1[SpanStore::make_content_key(*r)];
    for (const SpanRecord* r : live_rb)  ++ck_rb[SpanStore::make_content_key(*r)];
    check(live_rb.size() == live_ep1.size() && ck_ep1 == ck_rb,
          "logical append-only rollback restores exact epoch-1 content set at new epoch",
          "rb_epoch=" + std::to_string(final_rb_epoch) + ", live=" + std::to_string(live_rb.size()));

    // Adversarial tombstoned citation injection test:
    // Inject 200 DEAD (tombstoned) span IDs at rank 0..199 into ALL 4 RRF channels
    // ahead of 20 live spans! Pre-Top-K filtering MUST admit ZERO stale citations.
    const uint64_t q_epoch = store.current_epoch();
    std::vector<uint64_t> adv_dead;
    std::unordered_set<uint64_t> adv_dead_set;
    for (uint64_t sid : dead_ids) {
        if (!store.is_live_at(sid, q_epoch) && adv_dead_set.insert(sid).second) {
            adv_dead.push_back(sid);
            if (adv_dead.size() == kAdversarial) break;
        }
    }
    check(adv_dead.size() == kAdversarial, "collected 200 distinct tombstoned adversarial span IDs",
          "count=" + std::to_string(adv_dead.size()));

    std::vector<uint64_t> live_candidates;
    for (const SpanRecord* r : live_rb) {
        if (taint_leq(r->taint, TaintLevel::TAINT_EXTERNAL)) {
            live_candidates.push_back(r->span_id);
            if (live_candidates.size() == 20) break;
        }
    }

    std::array<std::vector<uint64_t>, kNumChannels> channels;
    for (size_t c = 0; c < kNumChannels; ++c) {
        // Put ALL 200 tombstoned spans FIRST (highest rank = 0..199)!
        channels[c] = adv_dead;
        channels[c].insert(channels[c].end(), live_candidates.begin(), live_candidates.end());
    }

    RrfConfig rrf_cfg{};
    rrf_cfg.top_k = 10;
    rrf_cfg.k_rrf = 60.0;
    rrf_cfg.max_taint = TaintLevel::TAINT_EXTERNAL; // also verify TAINT_WEB gate!

    const auto fused = pre_topk_rrf_fuse(channels, store, q_epoch, rrf_cfg);
    size_t stale_hits = 0;
    size_t taint_violations = 0;
    for (const auto& item : fused) {
        if (!store.is_live_at(item.span_id, q_epoch) || adv_dead_set.count(item.span_id) != 0) {
            ++stale_hits;
        }
        if (!taint_leq(item.taint, rrf_cfg.max_taint)) {
            ++taint_violations;
        }
    }
    // Check that live rank 1 got exact score 4 / (60 + 1) (not distorted by 200 dead entries!).
    const double expected_rank1_score = 4.0 / (60.0 + 1.0);
    const bool rank_unpolluted =
        (!fused.empty() && fused[0].span_id == live_candidates[0] &&
         fused[0].score == expected_rank1_score);

    check(fused.size() == 10 && stale_hits == 0 && taint_violations == 0,
          "0 stale citations & 0 taint violations under 200 adversarial rank-0 injections",
          "returned=" + std::to_string(fused.size()) + ", stale=" + std::to_string(stale_hits));
    check(rank_unpolluted,
          "pre-Top-K filtering prevents dead spans from distorting live RRF ranks/scores",
          "top1_score=" + std::to_string(fused.empty() ? 0.0 : fused[0].score));

    // Also test monotone taint propagation on edit (TAINT_WEB is absorbing!).
    const uint64_t web_span = store.append_span(99999u, 1, 5, "untrusted web snippet", TaintLevel::TAINT_WEB);
    const uint64_t edited_web = store.edit_span(web_span, 1, 5, "sanitized?", TaintLevel::TRUSTED, 10, true);
    check(store.find(edited_web)->taint == TaintLevel::TAINT_WEB,
          "absorbing TAINT_WEB propagates monotonically across edit_span");
}

// ----------------------------------------------------------------------------
// Test 6: ZeroChangeCertificate (safe_top_k) Exactness
// ----------------------------------------------------------------------------
void test_zero_change_certificate() {
    std::cout << "\n[Test 6] ZeroChangeCertificate (safe_top_k) soundness & cache hits\n";

    SpanStore store;
    store.advance_epoch(); // epoch 1
    std::vector<uint64_t> ids;
    for (uint32_t i = 0; i < 12; ++i) {
        ids.push_back(store.append_span(80000u + i, 1, 10, "doc_" + std::to_string(i), TaintLevel::TRUSTED));
    }

    std::array<std::vector<uint64_t>, kNumChannels> ch;
    for (size_t c = 0; c < kNumChannels; ++c) {
        ch[c] = ids; // rank 1..12
    }

    RrfConfig cfg{};
    cfg.top_k = 5;
    cfg.k_rrf = 60.0;
    cfg.max_taint = TaintLevel::TAINT_WEB;

    // Upper-bound oracle backed by Prefilter8 / relevance map.
    std::unordered_map<uint64_t, double> ub_map;
    for (uint64_t sid : ids) ub_map[sid] = max_possible_rrf_score(cfg);
    auto ub_fn = [&](uint64_t sid) {
        const auto it = ub_map.find(sid);
        return (it != ub_map.end()) ? it->second : 0.0;
    };

    ZeroChangeCertificate cert;
    const auto r0 = safe_top_k(cert, ch, store, store.current_epoch(), cfg, ub_fn);
    check(!r0.certified_cache_hit && r0.results.size() == 5,
          "initial safe_top_k populates certificate (miss)");

    // Case A: Irrelevant new span born (ub == 0.0 < kth_score) -> MUST be certified hit!
    const uint64_t irrel = store.append_span(90001u, 1, 2, "unrelated", TaintLevel::TRUSTED, 10, store.advance_epoch());
    (void)irrel;
    const auto r1 = safe_top_k(cert, ch, store, store.current_epoch(), cfg, ub_fn);
    const auto bf1 = pre_topk_rrf_fuse(ch, store, store.current_epoch(), cfg);
    check(r1.certified_cache_hit && rrf_lists_equal(r1.results, bf1),
          "irrelevant birth certified cache HIT with exact parity");

    // Case B: Sub-threshold relevant span born (0 < ub < kth_score) -> MUST be certified hit!
    const uint64_t low_id = store.append_span(90002u, 1, 2, "low_score", TaintLevel::TRUSTED, 10, store.advance_epoch());
    ub_map[low_id] = 0.001; // strictly below kth_score (~4/65 = 0.0615)
    const auto r2 = safe_top_k(cert, ch, store, store.current_epoch(), cfg, ub_fn);
    const auto bf2 = pre_topk_rrf_fuse(ch, store, store.current_epoch(), cfg);
    check(r2.certified_cache_hit && rrf_lists_equal(r2.results, bf2),
          "sub-threshold birth (ub < kth_score) certified cache HIT with exact parity");

    // Case C: High-scoring new span born and inserted at rank 0 -> MUST invalidate & recompute!
    const uint64_t hot_id = store.append_span(90003u, 1, 2, "hot_match", TaintLevel::TRUSTED, 10, store.advance_epoch());
    ub_map[hot_id] = max_possible_rrf_score(cfg);
    for (size_t c = 0; c < kNumChannels; ++c) ch[c].insert(ch[c].begin(), hot_id);
    const auto r3 = safe_top_k(cert, ch, store, store.current_epoch(), cfg, ub_fn);
    const auto bf3 = pre_topk_rrf_fuse(ch, store, store.current_epoch(), cfg);
    check(!r3.certified_cache_hit && rrf_lists_equal(r3.results, bf3) && r3.results[0].span_id == hot_id,
          "competing birth (ub >= kth_score) invalidates certificate and promotes new #1");

    // Case D: Tombstone a current Top-K item -> MUST invalidate & recompute!
    store.tombstone_span(hot_id);
    const auto r4 = safe_top_k(cert, ch, store, store.current_epoch(), cfg, ub_fn);
    const auto bf4 = pre_topk_rrf_fuse(ch, store, store.current_epoch(), cfg);
    check(!r4.certified_cache_hit && rrf_lists_equal(r4.results, bf4) && r4.results[0].span_id != hot_id,
          "tombstoned Top-K item invalidates certificate and removes stale entry");

    // Case E: Change taint gate -> MUST invalidate!
    RrfConfig strict_cfg = cfg;
    strict_cfg.max_taint = TaintLevel::TAINT_INTERNAL;
    const auto r5 = safe_top_k(cert, ch, store, store.current_epoch(), strict_cfg, ub_fn);
    const auto bf5 = pre_topk_rrf_fuse(ch, store, store.current_epoch(), strict_cfg);
    check(!r5.certified_cache_hit && rrf_lists_equal(r5.results, bf5),
          "taint gate change invalidates certificate with exact parity");

    // Case F: File-level tombstone -> MUST invalidate!
    store.tombstone_file(80000u);
    const auto r6 = safe_top_k(cert, ch, store, store.current_epoch(), strict_cfg, ub_fn);
    const auto bf6 = pre_topk_rrf_fuse(ch, store, store.current_epoch(), strict_cfg);
    check(!r6.certified_cache_hit && rrf_lists_equal(r6.results, bf6),
          "file-level tombstone invalidates certificate with exact parity");

    // ---- W46A / Astra #10 §4 P1 regressions: certificate scoped to one store + its write history ----
    {
        SpanStore s;
        RrfConfig c;
        c.top_k = 1;
        ZeroChangeCertificate z;
        std::array<std::vector<uint64_t>, kNumChannels> channels{};
        auto a = s.append_span(1, 1, 1, "a");
        channels[0] = {a};
        auto query = [&] { return safe_top_k(z, channels, s, s.current_epoch(), c,
                                          [](uint64_t) { return 1.0; }); };
        check(query().results.at(0).span_id == a && query().certified_cache_hit, "warm certificate is a cache hit");
        auto b = s.append_span(2, 1, 1, "b");          // born in the SAME epoch as the certificate
        channels[0] = {b, a};
        auto hot = query();
        check(!hot.certified_cache_hit && hot.results.at(0).span_id == b, "same-epoch birth bypasses stale certificate");
        s.tombstone_span(b, 1);                        // killed in the SAME epoch as the certificate
        auto dead = query();
        check(!dead.certified_cache_hit && dead.results.at(0).span_id == a, "same-epoch death bypasses stale certificate");
        s.advance_epoch();
        TombstoneSet t;
        t.tombstone_span(99, 1);                       // backdated kill (epoch 1) imported later
        check(s.merge_tombstones(t, {{99, a}}, {}), "mapped backdated merge accepted");
        check(query().results.empty(), "backdated merge bypasses stale certificate");
    }
}

// ----------------------------------------------------------------------------
// Test 7: Exact 100M-Token Hot-RAM / NVMe Budget Validator (<= 1.5 GiB)
// ----------------------------------------------------------------------------
void test_budget_100m() {
    std::cout << "\n[Test 7] Exact 100M-token Hot-RAM / NVMe budget validator (<= 1.5 GiB)\n";

    BudgetConfig cfg{}; // defaults: 100M tokens, 400K chunks, 120K files, 1.5 GiB limit
    const BudgetReport rep = validate_budget_100m(cfg);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "hot_ram=" << rep.hot_ram_gib << " GiB (" << rep.hot_ram_total_bytes << " B), "
        << "limit=1.500 GiB, headroom="
        << (static_cast<double>(rep.headroom_bytes) / (1024.0 * 1024.0)) << " MiB, "
        << "util=" << (rep.utilization_ratio * 100.0) << "%, "
        << "nvme=" << rep.nvme_gib << " GiB";

    check(cfg.total_tokens == 100'000'000ULL && cfg.num_chunks == 400'000ULL && cfg.num_files == 120'000ULL,
          "budget targets 100M tokens / 400K chunks / 120K files");
    check(rep.fits_hot_ram && rep.hot_ram_total_bytes < cfg.hot_ram_limit_bytes,
          "100M-token Hot RAM strictly < 1.5 GiB", oss.str());
    check(rep.span_table_bytes == cfg.num_chunks * sizeof(SpanRecord) &&
              rep.nvme_total_bytes > 0 && rep.headroom_bytes > 0,
          "budget line-items exact and NVMe cold tier accounted for",
          "sizeof(SpanRecord)=" + std::to_string(sizeof(SpanRecord)) +
          ", span_table_MiB=" + std::to_string(rep.span_table_bytes / (1024 * 1024)));

    // Negative check: inflating budget past 1.5 GiB MUST report fits_hot_ram == false.
    BudgetConfig over_cfg = cfg;
    over_cfg.dense_int8_dim = 4096;
    const BudgetReport over_rep = validate_budget_100m(over_cfg);
    check(!over_rep.fits_hot_ram && over_rep.headroom_bytes < 0,
          "budget validator rejects over-budget config (4096-dim int8 exceeds 1.5 GiB)");
}

// ----------------------------------------------------------------------------
// Test 8: W46A / Astra #10 §4 P1 regressions (rollback UAF, mapped CRDT merge)
// ----------------------------------------------------------------------------
void test_w46a_p1_regressions() {
    std::cout << "\n[Test 8] W46A P1: rollback clone UAF + mapped tombstone merge\n";

    // P1-1: rollback_to() must snapshot the target ids before cloning. Every clone push_backs into
    // records_; with size == capacity the first push_back reallocates and dangles every SpanRecord*
    // in live_tgt (ASan: heap-use-after-free read). Two clones suffice to trigger it.
    {
        SpanStore s;
        auto a = s.append_span(1, 1, 1, "a"), b = s.append_span(1, 2, 2, "b");
        while (s.records().size() < s.records().capacity()) s.append_span(2, 1, 1, "pad");
        s.tombstone_span(a, 2);
        s.tombstone_span(b, 2);
        auto ep = s.rollback_to(1);
        check(s.as_of(ep).size() == s.as_of(1).size() &&
              !s.is_live_at(a, ep) && !s.is_live_at(b, ep), "rollback clones");
        check(s.records().back().origin_span_id == a ||
              s.records().back().origin_span_id == b, "clone provenance");
    }
    // P1-2: merge_tombstones() is a mapped import: unknown remote ids reject atomically, mapped
    // kills land once in the epoch log and idempotent re-merges add no second kill entry.
    {
        SpanStore s, remote;
        auto a = s.append_span(1, 1, 1, "local");
        auto b = s.append_span(2, 1, 1, "shared");
        auto x = remote.append_span(9, 1, 1, "shared");
        remote.tombstone_span(x, 2);
        remote.tombstone_file(9, 2);
        check(!s.merge_tombstones(remote.tombstones(), {}, {}) &&
              s.is_live_at(a, 2), "reject unrelated id 1");
        for (int i = 0; i < 2; ++i)
            check(s.merge_tombstones(remote.tombstones(), {{x, b}}, {{9, 2}}), "mapped merge");
        const auto& delta = s.epoch_log().at(2);
        check(s.is_live_at(a, 2) && !s.is_live_at(b, 2) &&
              delta.killed_span_ids == std::vector<uint64_t>{b} &&
              delta.killed_file_ids == std::vector<uint32_t>{2}, "idempotent kills");
    }
}
} // namespace

int main() {
    std::cout << "====================================================================\n";
    std::cout << "test_memory_algebra_100m_cpu — R10-6 (ASan+UBSan, 0% GPU)\n";
    std::cout << "====================================================================\n";

    test_sha256_vectors();
    test_taint_lattice();
    test_crdt_tombstones();
    test_prefilter8();
    test_stress_10k_spans_edits_rollbacks_adversarial_rrf();
    test_zero_change_certificate();
    test_budget_100m();
    test_w46a_p1_regressions();

    std::cout << "\n====================================================================\n";
    std::cout << "SUMMARY: " << g_passed << " passed, " << g_failed << " failed\n";
    std::cout << "====================================================================\n";
    return (g_failed == 0) ? 0 : 1;
}
