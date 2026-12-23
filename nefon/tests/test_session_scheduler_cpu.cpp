// Standalone Pure C++20 CPU Unit & Stress Test Suite for Session-Slots Stufe 1 (P2-C).
// Zero GPU execution, zero external dependencies.
//
// Tests:
//   1. hot_slot_pool_and_errata      - 4-8 (1..16) DDR5 slots, exact 30.19 MiB GDP-H3 bytes,
//                                      ROCm/hip#3887 indirect slot table, Strata-rdna3#14 sync fallback,
//                                      pinned 4M primary protection under slot exhaustion
//   2. tool_wait_arbitrator_lifecycle - RUNNING -> TOOL_WAIT_HOT -> GUEST_ACTIVE (Chat B/Pi/Titler/Compaction)
//                                      -> WAIT_FOR_GUEST_YIELD -> RESUME_PRIMARY (~1.2 ms), 0 B eviction,
//                                      oversized guest protection, TTL crash expiry -> PARKED_DDR5,
//                                      Anthropic "tool_use" parity, disable switch
//   3. quantum_yield_fairness        - 2 & 4 concurrent interactive streams (Studio + Pi + Subagents),
//                                      round-robin balance, background non-preemption, primary resume preemption,
//                                      swap overhead ratio < 0.5% (exact 0.3% at 64 tok / 400 ms / 1.2 ms),
//                                      quantum=0 disables time-slicing
//   4. warm_chunk_preempt_guard      - 512-tok boundary invariant, cancel mid-chunk deferred to end-of-512,
//                                      waste <= 511 tok across every offset 0..511, 0 cold restarts,
//                                      valid GDP-H3 state at committed boundary
//   5. cow_prefix_tree_1m_dedup      - 4 branches sharing 1M-token prefix (256 & 512 tok pages):
//                                      exact 1x physical KV vs 4x logical KV (dedup_ratio == 4.0, 75% saved)
//   6. cow_prefix_tree_10k_stress    - 10,000 randomized fork/append/pin/release/evict operations verifying
//                                      refcount conservation, pin_count exactness, 0 leaks, 0 UAF, 0 double-free
//   7. tool_wait_thread_safety      - concurrent ToolWaitArbitrator guest & status stress (0 B eviction)

#include "nemochonk_session_scheduler.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace hf::nemochonk;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

SessionHash128 make_hash(uint64_t seed, uint64_t idx) noexcept {
    uint64_t x = seed * 0x9E3779B97F4A7C15ULL + (idx + 1ULL) * 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 30;
    x *= 0x94D049BB133111EBULL;
    uint64_t y = x ^ (idx * 0xD6E8FEB86659FD93ULL + 0x517CC1B727220A95ULL);
    y ^= y >> 27;
    y *= 0xBF58476D1CE4E5B9ULL;
    return SessionHash128{x | 1ULL, y | 1ULL};
}

// ---------------------------------------------------------------------------
// 1. HotSlotPool & Hardware Errata (ROCm/hip#3887 + Strata-rdna3#14)
// ---------------------------------------------------------------------------
void test_hot_slot_pool_and_errata() {
    std::printf("  [1/7] hot_slot_pool_and_errata...\n");

    // Exact GDP-H3 state bytes: 24.00 MiB SSM + 6.1875 MiB conv = 31,653,888 B (~30.19 MiB)
    check(kGdpH3StateBytes == 31653888ULL, "exact GDP-H3 FP32 state bytes == 31,653,888 (~30.19 MiB)");

    // Slot clamping 1..16
    HotSlotPool p_min(0);
    check(p_min.capacity() == 1, "HotSlotPool clamps 0 -> 1");
    HotSlotPool p_max(64);
    check(p_max.capacity() == 16, "HotSlotPool clamps 64 -> 16");

    HotSlotPool pool(4);
    check(pool.capacity() == 4, "HotSlotPool default requested capacity == 4");
    check(pool.total_ddr5_state_bytes() == 4ULL * kGdpH3StateBytes, "total DDR5 state bytes exact");

    constexpr uint64_t kFourM_KvBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL; // 8 GiB logical KV
    const int s0 = pool.allocate_or_get("primary_4m", 100, SessionPriorityClass::Interactive,
                                        /*pin_4m_primary=*/true, kFourM_KvBytes, 64ULL << 20);
    check(s0 == 0, "primary 4M allocated slot 0");
    check(pool.mark_running(s0, 100, /*sync_fallback_used=*/true), "mark_running ok");

    // ROCm/hip#3887 indirect table entry & Strata-rdna3#14 sync fallback flag
    const auto te = pool.bind_graph_slot(s0, 10, 20, 16384);
    check(!te.graph_pointer_baked && te.kv_table_index == 10 && te.idx_table_index == 20 &&
              te.page_count == 16384 && te.generation >= 2,
          "ROCm/hip#3887: bind_graph_slot keeps indirect table IDs with graph_pointer_baked==false");
    auto snap0 = pool.get_slot(s0);
    check(snap0 && snap0->needs_event_sync && snap0->sync_fallback_active &&
              snap0->sync_fallback_us == 1200u,
          "Strata-rdna3#14: slot carries needs_event_sync + 1.2 ms fallback flag");
    check(pool.complete_event_sync(s0, true), "complete_event_sync ok");
    snap0 = pool.get_slot(s0);
    check(snap0 && !snap0->needs_event_sync && snap0->sync_fallback_active, "event sync cleared cleanly");

    // Enter TOOL_WAIT_HOT and fill remaining 3 slots with parked sessions.
    check(pool.enter_tool_wait(s0, 200, 30000), "primary enters TOOL_WAIT_HOT");
    const int s1 = pool.allocate_or_get("parked_1", 210, SessionPriorityClass::Background, false, 1024, 64);
    const int s2 = pool.allocate_or_get("parked_2", 220, SessionPriorityClass::Background, false, 2048, 64);
    const int s3 = pool.allocate_or_get("parked_3", 230, SessionPriorityClass::Background, false, 4096, 64);
    check(s1 >= 0 && s2 >= 0 && s3 >= 0, "remaining 3 slots allocated");

    // Allocating a 5th session evicts LRU unpinned PARKED_DDR5 (parked_1), NEVER primary_4m!
    uint64_t evicted_kv = 0;
    const int s4 = pool.allocate_or_get("new_5", 240, SessionPriorityClass::Background, false, 512, 64, &evicted_kv);
    check(s4 == s1 && evicted_kv == 1024, "evicted LRU parked_1 (1024 B), not primary_4m");
    check(pool.find_by_session("primary_4m") == s0, "primary_4m still resident after eviction pressure");
    check(pool.get_slot(s0)->state == HotSlotState::ToolWaitHot, "primary_4m remains TOOL_WAIT_HOT");

    // If ALL slots are protected/active, allocation refuses rather than evicting primary!
    check(pool.enter_guest(s2, 250) && pool.enter_guest(s3, 250) && pool.enter_guest(s4, 250),
          "all other slots active");
    const int s_fail = pool.allocate_or_get("overflow", 260, SessionPriorityClass::Background, false, 128, 32);
    check(s_fail == -1, "allocation returns -1 instead of evicting protected slots");
    check(pool.summary().all_graph_ptrs_indirect, "summary verifies all graph pointers remain indirect");
    check(pool.summary().protected_kv_bytes >= kFourM_KvBytes, "protected_kv_bytes includes 4M primary");

    // hf::Hash128 duck-typed interop test
    struct ExternalHash { uint64_t hi; uint64_t lo; };
    const SessionHash128 conv = SessionHash128::from_hash(ExternalHash{0xAAULL, 0xBBULL});
    check(conv.hi == 0xAAULL && conv.lo == 0xBBULL, "SessionHash128::from_hash concept interop ok");
}

// ---------------------------------------------------------------------------
// 2. ToolWaitArbitrator Full Lifecycle + TTL Crash Expiry + 0 B Eviction
// ---------------------------------------------------------------------------
void test_tool_wait_arbitrator_lifecycle() {
    std::printf("  [2/7] tool_wait_arbitrator_lifecycle...\n");

    ToolWaitConfig cfg;
    cfg.hot_slots = 4;
    cfg.tool_wait_ttl_ms = 30000;
    cfg.guest_budget_bytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB guest budget
    cfg.restore_cost_us = 1200;
    cfg.enabled = true;
    ToolWaitArbitrator arb(cfg);

    constexpr uint64_t kPrimaryKv = 12ULL * 1024ULL * 1024ULL * 1024ULL; // 12 GiB 4M primary
    // Step 1: Primary Studio session starts.
    ToolWaitArbitrator::IncomingRequest prim;
    prim.session_id = "studio_4m";
    prim.label = "Studio";
    prim.priority = SessionPriorityClass::Interactive;
    prim.request_4m_pin = true;
    prim.kv_bytes = kPrimaryKv;
    prim.idx_bytes = 128ULL << 20;
    const auto r_start = arb.admit_request(prim, 1000);
    check(r_start.decision == ArbitrateDecision::RunPrimary && r_start.slot_id >= 0 &&
              r_start.evicted_primary_bytes == 0,
          "primary enters RUNNING");

    // While RUNNING, background request cannot preempt!
    ToolWaitArbitrator::IncomingRequest bg_early;
    bg_early.session_id = "titler";
    bg_early.priority = SessionPriorityClass::Background;
    bg_early.estimated_budget_bytes = 4ULL << 20;
    const auto r_early = arb.admit_request(bg_early, 1100);
    check(r_early.decision == ArbitrateDecision::QueueWait && r_early.evicted_primary_bytes == 0,
          "background cannot preempt RUNNING primary");

    // Step 2: Primary emits finish_reason == "tool_calls" -> TOOL_WAIT_HOT(ttl=30000)
    check(arb.finish_turn("studio_4m", "tool_calls", 2000), "finish_turn(tool_calls) enters TOOL_WAIT_HOT");
    auto st = arb.status(2500);
    check(st.tool_wait_hot && st.ttl_remaining_ms == 29500 && st.primary_session_id == "studio_4m",
          "TOOL_WAIT_HOT active with exact TTL remaining");

    // Step 3: Secondary / background guests run cleanly inside 32 MiB budget with 0 B eviction!
    const struct { const char* id; const char* lbl; uint64_t bytes; } guests[] = {
        {"chat_b",     "Chat B",     16ULL << 20},
        {"pi_agent",   "Pi",         24ULL << 20},
        {"titler",     "Titler",      8ULL << 20},
        {"compaction", "Compaction", 32ULL << 20},
    };
    uint64_t t = 3000;
    for (const auto& g : guests) {
        ToolWaitArbitrator::IncomingRequest gr;
        gr.session_id = g.id;
        gr.label = g.lbl;
        gr.priority = SessionPriorityClass::Background;
        gr.is_guest_eligible = true;
        gr.estimated_budget_bytes = g.bytes;
        const auto rg = arb.admit_request(gr, t);
        check(rg.decision == ArbitrateDecision::RunNonEvictingGuest &&
                  rg.primary_protected && rg.evicted_primary_bytes == 0,
              "guest admitted as non-evicting while primary TOOL_WAIT_HOT");
        // Oversized request while guest lane busy -> QueueWait, 0 B evicted.
        ToolWaitArbitrator::IncomingRequest big;
        big.session_id = "big_job";
        big.priority = SessionPriorityClass::Background;
        big.is_guest_eligible = false;
        big.estimated_budget_bytes = 512ULL << 20;
        const auto rb = arb.admit_request(big, t + 50);
        check(rb.evicted_primary_bytes == 0 && rb.primary_protected, "0 B evicted while guest lane busy");
        check(arb.finish_turn(g.id, "stop", t + 200), "guest finished cleanly");
        t += 500;
    }

    // Oversized background request when guest lane idle MUST STILL NOT evict primary!
    {
        ToolWaitArbitrator::IncomingRequest big;
        big.session_id = "huge_compact";
        big.priority = SessionPriorityClass::Background;
        big.is_guest_eligible = true;
        big.estimated_budget_bytes = 64ULL << 20; // > 32 MiB guest budget
        const auto rbig = arb.admit_request(big, t);
        check(rbig.decision == ArbitrateDecision::ProtectPrimaryConstrained &&
                  rbig.primary_protected && rbig.evicted_primary_bytes == 0,
              "oversized side request blocked from evicting TOOL_WAIT_HOT primary");
    }

    // Step 4: Guest starts, primary sends tool continuation mid-guest -> WAIT_FOR_GUEST_YIELD -> RESUME_PRIMARY!
    {
        ToolWaitArbitrator::IncomingRequest gr;
        gr.session_id = "pi_live";
        gr.label = "Pi";
        gr.priority = SessionPriorityClass::Background;
        gr.estimated_budget_bytes = 16ULL << 20;
        check(arb.admit_request(gr, t + 100).decision == ArbitrateDecision::RunNonEvictingGuest,
              "pi_live running as guest");

        ToolWaitArbitrator::IncomingRequest cont = prim;
        cont.is_tool_continuation = true;
        const auto rwait = arb.admit_request(cont, t + 150);
        check(rwait.decision == ArbitrateDecision::WaitForGuestYield &&
                  rwait.preempt_guest_requested && rwait.evicted_primary_bytes == 0,
              "primary continuation requests guest yield immediately");

        check(arb.yield_active_guest(t + 160), "guest yields cleanly at quantum boundary");
        ToolWaitArbitrator::ArbitrateResult rres;
        check(arb.resume_pending_primary(t + 161, rres), "resume_pending_primary succeeds");
        check(rres.decision == ArbitrateDecision::ResumePrimary &&
                  rres.restore_cost_us == 1200 && rres.evicted_primary_bytes == 0 &&
                  rres.slot_id == r_start.slot_id,
              "primary resumed (~1.2 ms) on exact original slot with 0 B eviction");
    }

    // Step 5: Anthropic "tool_use" parity + TTL crash expiry -> PARKED_DDR5!
    check(arb.finish_turn("studio_4m", "tool_use", 10000), "Anthropic tool_use enters TOOL_WAIT_HOT");
    check(arb.status(39999).tool_wait_hot, "still TOOL_WAIT_HOT at deadline - 1 ms");
    check(!arb.status(40000).tool_wait_hot, "read-only status reports false at exact TTL deadline");
    const size_t n_exp = arb.tick_ttl(40000);
    check(n_exp == 1, "tick_ttl demoted 1 crashed tool client");
    const auto slot_after = arb.get_slot_copy(r_start.slot_id);
    check(slot_after && slot_after->state == HotSlotState::ParkedDdr5,
          "expired TOOL_WAIT_HOT cleanly demoted to PARKED_DDR5");
    check(arb.status(40000).total_ttl_expiries == 1 &&
              arb.status(40000).total_primary_evicted_bytes == 0,
          "TTL expiry counter updated, primary evicted bytes == 0");

    // Disabled arbitrator does not enter TOOL_WAIT_HOT.
    ToolWaitConfig off_cfg = cfg;
    off_cfg.enabled = false;
    ToolWaitArbitrator arb_off(off_cfg);
    check(arb_off.admit_request(prim, 100).decision == ArbitrateDecision::RunPrimary, "off: primary runs");
    check(arb_off.finish_turn("studio_4m", "tool_calls", 200), "off: finish_turn ok");
    check(!arb_off.status(250).tool_wait_hot, "disabled arbitrator stays out of TOOL_WAIT_HOT");
}

// ---------------------------------------------------------------------------
// 3. QuantumYieldController Fairness (2 & 4 Interactive Streams) + <0.5% Overhead
// ---------------------------------------------------------------------------
void test_quantum_yield_fairness() {
    std::printf("  [3/7] quantum_yield_fairness...\n");

    // 2 concurrent interactive streams (Studio + Pi), 64-token quantum (~400 ms), 1.2 ms swap
    {
        QuantumConfig cfg;
        cfg.quantum_tokens = 64;
        cfg.min_other_waiters = 1;
        cfg.swap_cost_us = 1200;
        cfg.token_time_us = 6250;
        QuantumYieldController qc(cfg);

        qc.start_active("studio", SessionPriorityClass::Interactive);
        qc.enqueue("pi", SessionPriorityClass::Interactive);
        // Background waiter must NEVER preempt interactive while primary is RUNNING (not tool-wait/idle).
        qc.enqueue("titler_bg", SessionPriorityClass::Background);

        for (int step = 0; step < 640; ++step) {
            qc.on_decode_token(1);
            if (qc.should_yield(/*primary_tool_wait_or_idle=*/false)) {
                (void)qc.yield_and_select_next(/*primary_tool_wait_or_idle=*/false);
            }
        }
        check(qc.tokens_served("studio") == 320 && qc.tokens_served("pi") == 320,
              "2-stream round-robin balanced exactly 320 / 320 tokens");
        check(qc.tokens_served("titler_bg") == 0,
              "background never preempts RUNNING interactive streams");
        check(qc.total_yields() == 10, "exact 10 quantum yields over 640 tokens");
        const double ovh = qc.swap_overhead_ratio();
        check(std::fabs(ovh - 0.003) < 1e-6 && ovh < 0.005,
              "swap overhead ratio == 0.30% (< 0.5%)");
    }

    // 4 concurrent interactive streams (Studio + Pi + Subagent1 + Subagent2)
    {
        QuantumYieldController qc;
        qc.start_active("studio", SessionPriorityClass::Interactive);
        qc.enqueue("pi", SessionPriorityClass::Interactive);
        qc.enqueue("sub_1", SessionPriorityClass::Interactive);
        qc.enqueue("sub_2", SessionPriorityClass::Interactive);
        for (int step = 0; step < 1024; ++step) {
            qc.on_decode_token(1);
            if (qc.should_yield(false)) {
                (void)qc.yield_and_select_next(false);
            }
        }
        check(qc.tokens_served("studio") == 256 && qc.tokens_served("pi") == 256 &&
                  qc.tokens_served("sub_1") == 256 && qc.tokens_served("sub_2") == 256,
              "4-stream round-robin balanced exactly 256 tokens each");
        check(qc.swap_overhead_ratio() < 0.005, "4-stream swap overhead < 0.5%");
    }

    // Background allowed when primary is TOOL_WAIT_HOT/IDLE, preempted immediately on primary resume!
    {
        QuantumYieldController qc;
        qc.start_active("bg_compact", SessionPriorityClass::Background);
        check(!qc.should_yield(true, false), "background runs without waiting primary");
        qc.on_decode_token(5);
        check(qc.should_yield(true, /*primary_resume_pending=*/true),
              "primary_resume_pending immediately preempts background guest");
        auto next = qc.yield_and_select_next(true, true, "studio_primary");
        check(next && *next == "studio_primary", "studio_primary resumed immediately");
    }

    // quantum_tokens == 0 disables interactive time-slicing.
    {
        QuantumConfig off;
        off.quantum_tokens = 0;
        QuantumYieldController qc(off);
        qc.start_active("studio", SessionPriorityClass::Interactive);
        qc.enqueue("pi", SessionPriorityClass::Interactive);
        qc.on_decode_token(500);
        check(!qc.should_yield(false), "quantum_tokens==0 disables interactive yield");
    }
}

// ---------------------------------------------------------------------------
// 4. WarmChunkPreemptGuard (512-tok Boundary & <= 511 tok Waste Bound)
// ---------------------------------------------------------------------------
void test_warm_chunk_preempt_guard() {
    std::printf("  [4/7] warm_chunk_preempt_guard...\n");

    // Exhaustively test cancel arriving at EVERY token offset 0..511 inside chunk 1 ([512, 1024))!
    size_t max_waste = 0;
    bool all_valid = true;
    for (size_t offset = 0; offset < 512; ++offset) {
        WarmChunkPreemptGuard g(512);
        g.begin(0, 4096);

        // Chunk 0 completes normally -> committed_end == 512.
        const size_t c0 = g.begin_next_chunk();
        if (c0 != 512) all_valid = false;
        if (g.on_chunk_completed(c0, true) != WarmChunkAction::Continue) all_valid = false;
        if (g.committed_end() != 512) all_valid = false;

        if (offset == 0) {
            // Cancel strictly before chunk 1 starts -> 0 waste, committed stays 512!
            g.request_cancel();
            if (g.begin_next_chunk() != 0) all_valid = false;
            if (!g.yielded() || g.committed_end() != 512 || g.wasted_tokens() != 0) all_valid = false;
        } else {
            const size_t c1 = g.begin_next_chunk();
            if (c1 != 512) all_valid = false;
            g.observe_in_chunk_progress(offset);
            if (g.can_abort_now()) all_valid = false; // MUST refuse mid-chunk abort!
            g.request_cancel();
            if (g.can_abort_now()) all_valid = false; // STILL refuses mid-chunk!
            const auto act = g.on_chunk_completed(c1, true);
            if (act != WarmChunkAction::CommitAndYield) all_valid = false;
            if (g.committed_end() != 1024) all_valid = false;
            if (!g.gdp_valid_at_boundary() || g.cold_restarts() != 0) all_valid = false;
            const size_t w = g.wasted_tokens();
            if (w != (512 - offset)) all_valid = false;
            if (w > max_waste) max_waste = w;
        }
    }
    check(all_valid, "all 512 cancel offsets preserve valid GDP-H3 boundary & defer mid-chunk cancel");
    check(max_waste == 511, "worst-case waste strictly equals chunk_size - 1 (511 tokens)");

    // Full completion with non-multiple tail (2500 = 4*512 + 452)
    {
        WarmChunkPreemptGuard g(512);
        g.begin(0, 2500);
        size_t chunks = 0;
        while (size_t len = g.begin_next_chunk()) {
            ++chunks;
            const auto act = g.on_chunk_completed(len, true);
            if (act == WarmChunkAction::CommitAndFinish) break;
        }
        check(chunks == 5 && g.finished() && g.committed_end() == 2500 && g.wasted_tokens() == 0,
              "non-multiple tail completes in 5 chunks with 0 waste");
    }
}

// ---------------------------------------------------------------------------
// 5. HybridCowPrefixTree: 4 Branches Sharing 1M-Token Prefix (Exact 4x Dedup)
// ---------------------------------------------------------------------------
void test_cow_prefix_tree_1m_dedup() {
    std::printf("  [5/7] cow_prefix_tree_1m_dedup...\n");

    for (uint32_t page_tok : {256u, 512u}) {
        const uint32_t n_pages = (1u << 20) / page_tok; // 1M tokens (4096 @ 256 or 2048 @ 512)
        const uint64_t kv_per_page = uint64_t(page_tok) * 64ULL;
        const uint64_t idx_per_page = uint64_t(page_tok) * 4ULL;
        HybridCowPrefixTree tree(page_tok, kv_per_page, idx_per_page, kGdpH3StateBytes);

        std::vector<SessionHash128> shared(n_pages);
        for (uint32_t i = 0; i < n_pages; ++i) shared[i] = make_hash(42, i);

        check(tree.create_branch("b0"), "create root branch b0");
        check(tree.append_pages("b0", shared, /*attach_gdp_ckpt=*/true), "append 1M prefix to b0");
        check(tree.fork_branch("b0", "b1"), "fork b1");
        check(tree.fork_branch("b0", "b2"), "fork b2");
        check(tree.fork_branch("b0", "b3"), "fork b3");

        const auto acc = tree.accounting();
        const uint64_t one_x = uint64_t(n_pages) * (kv_per_page + idx_per_page);
        check(acc.physical_kv_bytes == one_x, "4 branches sharing 1M prefix use exactly 1x physical KV");
        check(acc.logical_kv_bytes == 4ULL * one_x, "4 branches have exactly 4x logical KV");
        check(acc.saved_kv_bytes == 3ULL * one_x, "saved KV bytes == exact 3x prefix");
        check(std::fabs(acc.kv_dedup_ratio - 4.0) < 1e-9, "kv_dedup_ratio == 4.0 exactly");
        check(acc.active_ckpts == 1 && acc.physical_ckpt_bytes == kGdpH3StateBytes,
              "all 4 branches share 1 fixed-size 30.19 MiB GDP-H3 checkpoint");
        check(tree.verify_invariants(), "invariants hold on 4-branch 1M tree");

        // Releasing all 4 branches + evicting unreferenced leaves 0 pages, 0 ckpts, 0 bytes!
        for (const char* b : {"b0", "b1", "b2", "b3"}) check(tree.release_branch(b), "release branch");
        const auto ev = tree.evict_all_unreferenced_unpinned();
        const auto fin = tree.accounting();
        check(ev.pages_evicted == n_pages && ev.ckpts_evicted == 1, "all pages and ckpt evicted");
        check(fin.total_pages == 0 && fin.total_ckpts == 0 && fin.sum_page_refcounts == 0 &&
                  fin.sum_ckpt_refcounts == 0 && fin.physical_kv_bytes == 0,
              "zero leaked pages, checkpoints, or refcounts after full release + evict");
    }
}

// ---------------------------------------------------------------------------
// 6. HybridCowPrefixTree: 10,000 Randomized Fork/Append/Pin/Release/Evict Stress
// ---------------------------------------------------------------------------
void test_cow_prefix_tree_10k_stress() {
    std::printf("  [6/7] cow_prefix_tree_10k_stress...\n");

    HybridCowPrefixTree tree(256, 32768ULL, 2048ULL, kGdpH3StateBytes);
    std::mt19937_64 rng(0xC0FFEE20261223ULL);
    std::vector<std::string> live_branches;
    std::vector<SessionHash128> hash_pool(32);
    for (size_t i = 0; i < hash_pool.size(); ++i) hash_pool[i] = make_hash(999, i);

    uint64_t next_branch_id = 0;
    bool all_inv_ok = true;
    std::string inv_err;

    for (int op = 0; op < 10000; ++op) {
        const uint64_t r = rng() % 100;
        if (live_branches.empty() || r < 15) {
            // Create new root branch.
            std::string id = "br_" + std::to_string(next_branch_id++);
            if (tree.create_branch(id)) live_branches.push_back(id);
        } else if (r < 40) {
            // Fork existing branch at random prefix depth.
            const std::string& par = live_branches[rng() % live_branches.size()];
            const size_t pcnt = tree.branch_page_count(par);
            const uint32_t fork_at = (pcnt == 0) ? 0u : static_cast<uint32_t>(rng() % (pcnt + 1));
            std::string id = "br_" + std::to_string(next_branch_id++);
            if (tree.fork_branch(par, id, fork_at, (rng() & 1) != 0)) {
                live_branches.push_back(id);
            }
        } else if (r < 68) {
            // Append 1..8 pages (drawn from small pool to trigger heavy content-address dedup!).
            const std::string& bid = live_branches[rng() % live_branches.size()];
            const size_t k = 1 + (rng() % 8);
            std::vector<SessionHash128> hs(k);
            for (size_t i = 0; i < k; ++i) hs[i] = hash_pool[rng() % 4];
            (void)tree.append_pages(bid, hs, (rng() % 3) == 0);
        } else if (r < 78) {
            // Toggle pin on a random branch.
            const std::string& bid = live_branches[rng() % live_branches.size()];
            (void)tree.pin_branch(bid, (rng() & 1) != 0);
        } else if (r < 90) {
            // Release a random branch.
            const size_t idx = rng() % live_branches.size();
            const std::string bid = live_branches[idx];
            (void)tree.release_branch(bid);
            live_branches.erase(live_branches.begin() + static_cast<ptrdiff_t>(idx));
        } else {
            // Evict random LRU unpinned byte target.
            const uint64_t target = (rng() % 2 == 0) ? (256ULL * 1024ULL) : (100ULL << 20);
            (void)tree.evict_lru_unpinned(target);
        }

        if ((op % 50) == 0 || op == 9999) {
            if (!tree.verify_invariants(&inv_err)) {
                all_inv_ok = false;
                std::fprintf(stderr, "INVARIANT FAIL at op %d: %s\n", op, inv_err.c_str());
                break;
            }
        }
    }
    check(all_inv_ok, "10,000 randomized CoW ops pass verify_invariants() with 0 leaks & 0 UAF");

    // Verify full cleanup leaves zero leaks.
    for (const auto& bid : live_branches) {
        (void)tree.release_branch(bid);
    }
    (void)tree.evict_all_unreferenced_unpinned();
    const auto fin = tree.accounting();
    check(fin.live_branches == 0 && fin.total_pages == 0 && fin.total_ckpts == 0 &&
              fin.sum_page_refcounts == 0 && fin.sum_ckpt_refcounts == 0 &&
              fin.physical_kv_bytes == 0 && fin.cached_zero_ref_kv_bytes == 0,
          "post-stress full release + evict frees 100% of pages & checkpoints");
}

// ---------------------------------------------------------------------------
// 7. Concurrent ToolWaitArbitrator Thread-Safety Smoke Test
// ---------------------------------------------------------------------------
void test_tool_wait_thread_safety() {
    std::printf("  [7/7] tool_wait_thread_safety...\n");
    ToolWaitArbitrator arb;
    ToolWaitArbitrator::IncomingRequest prim;
    prim.session_id = "prim";
    prim.request_4m_pin = true;
    prim.kv_bytes = 4ULL << 30;
    check(arb.admit_request(prim, 100).slot_id >= 0, "primary admitted");
    check(arb.finish_turn("prim", "tool_calls", 200), "primary enters TOOL_WAIT_HOT");

    std::atomic<uint64_t> max_evicted{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (int i = 0; i < 200; ++i) {
                ToolWaitArbitrator::IncomingRequest r;
                r.session_id = "g_" + std::to_string(t) + "_" + std::to_string(i % 3);
                r.priority = SessionPriorityClass::Background;
                r.is_guest_eligible = true;
                r.estimated_budget_bytes = (i % 4 == 0) ? (64ULL << 20) : (8ULL << 20);
                const auto res = arb.admit_request(r, 300 + static_cast<uint64_t>(i));
                if (res.evicted_primary_bytes > max_evicted.load()) {
                    max_evicted.store(res.evicted_primary_bytes);
                }
                if (res.decision == ArbitrateDecision::RunNonEvictingGuest) {
                    (void)arb.finish_turn(r.session_id, "stop", 301 + static_cast<uint64_t>(i));
                }
                (void)arb.status(302 + static_cast<uint64_t>(i));
            }
        });
    }
    for (auto& th : threads) th.join();
    check(max_evicted.load() == 0, "concurrent guest & status stress caused 0 B primary eviction");
    check(arb.status(1000).total_primary_evicted_bytes == 0, "total_primary_evicted_bytes == 0");
}

} // namespace

int main() {
    std::printf("Running Session-Slots Stufe 1 (P2-C) CPU Stress Tests...\n");
    test_hot_slot_pool_and_errata();
    test_tool_wait_arbitrator_lifecycle();
    test_quantum_yield_fairness();
    test_warm_chunk_preempt_guard();
    test_cow_prefix_tree_1m_dedup();
    test_cow_prefix_tree_10k_stress();
    test_tool_wait_thread_safety();
    std::printf("Session-Slots P2-C summary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
