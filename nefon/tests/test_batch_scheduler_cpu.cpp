#include "nemochonk_batch_scheduler.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <unordered_set>
#include <vector>

namespace {

using namespace hf::nemochonk::batch_sched;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

bool approx(double a, double b, double tol) {
    return std::fabs(a - b) <= tol;
}

void test_adaptive_verify_width_and_union_table() {
    std::printf("=== Test 1: M*(B, alpha) Policy, MoE Union & VRAM Table ===\n");
    std::printf("  B  M*  K*  B*M   U(352)   U(512)  GDP(MiB)  Tot(MiB)  vsRing   tp(0.655)  vsB1M1  vsB1Opt\n");

    const double alpha_ref = 0.655;
    for (uint32_t b = 1; b <= 8; ++b) {
        const auto d = choose_batch_verify_width(b, alpha_ref, true);
        check(d.batch_size == b, "decision batch_size matches input B");
        check(d.total_tokens == d.batch_size * d.verify_m, "total_tokens == B * M*");
        check(d.draft_k + 1u == d.verify_m, "draft_k + 1 == verify_m");
        check(d.estimated_vram_mib < kLegacyGdpRing7SlotMiB,
              "VRAM strictly less than 211.31 MiB 7-slot FP32 ring");

        if (b == 1) {
            const int expected_m = hf::nemochonk::adaptive_mtp::optimal_k(alpha_ref) + 1;
            check(static_cast<int>(d.verify_m) == expected_m,
                  "B=1 delegates directly to adaptive_mtp::optimal_k(alpha) + 1");
            check(!d.capped_for_expert_union, "B=1 is not capped for expert union");
        } else if (b == 2) {
            check(d.verify_m <= 2u && d.draft_k <= 1u, "B=2 caps M <= 2 (K <= 1)");
        } else {
            check(d.verify_m == 1u && d.draft_k == 0u, "B >= 3 enforces M = 1 (K = 0)");
            check(d.total_tokens <= 8u, "B >= 3 keeps B*M <= 8");
            check(d.predicted_moe_union_e512 <= 44.30,
                  "B >= 3 keeps predicted MoE expert union U(B*M; E=512) <= 44.3");
            check(approx(d.commit_replay_mib, 0.0, 1e-9),
                  "M = 1 requires 0 MiB commit-by-replay ring");
        }

        std::printf("  %u  %u   %u   %2u   %6.2f   %6.2f   %6.2f    %6.2f  %+6.2f    %.4f    %.2fx   %.2fx\n",
                    d.batch_size, d.verify_m, d.draft_k, d.total_tokens,
                    d.predicted_moe_union_e352, d.predicted_moe_union_e512,
                    d.gdp_state_mib, d.estimated_vram_mib,
                    d.estimated_vram_mib - kLegacyGdpRing7SlotMiB,
                    d.aggregate_throughput, d.speedup_vs_b1_m1, d.speedup_vs_b1_opt);
    }

    // Verify B=0 edge case.
    const auto d0 = choose_batch_verify_width(0, 0.75, true);
    check(d0.batch_size == 0 && d0.verify_m == 0 && approx(d0.estimated_vram_mib, 0.0, 1e-9),
          "B=0 returns empty zero-VRAM decision");

    // Verify B=1 across full alpha range matches adaptive_mtp::optimal_k.
    for (double a : {0.10, 0.468, 0.655, 0.75, 0.90}) {
        const auto d1 = choose_batch_verify_width(1, a, true);
        const uint32_t expected_m = static_cast<uint32_t>(hf::nemochonk::adaptive_mtp::optimal_k(a) + 1);
        check(d1.verify_m == expected_m, "B=1 matches adaptive_mtp::optimal_k across alpha checkpoints");
    }

    // Verify B=2 low-alpha rule (alpha < 0.45 -> M = 1) vs high-alpha (alpha >= 0.45 -> M = 2).
    const auto d2_low = choose_batch_verify_width(2, 0.44, true);
    const auto d2_hi = choose_batch_verify_width(2, 0.45, true);
    const auto d2_easy = choose_batch_verify_width(2, 0.95, true);
    check(d2_low.verify_m == 1u, "B=2, alpha=0.44 (<0.45) enforces M=1");
    check(d2_hi.verify_m == 2u, "B=2, alpha=0.45 allows M=2");
    check(d2_easy.verify_m == 2u && d2_easy.capped_for_expert_union,
          "B=2, alpha=0.95 caps M at 2 and sets capped_for_expert_union");

    // Verify exact VRAM budgets from W6-10 / Packet #5 P2.
    const auto d4 = choose_batch_verify_width(4, 0.75, true);
    const auto d8 = choose_batch_verify_width(8, 0.75, true);
    check(approx(d4.estimated_vram_mib, 78.49, 1e-6),
          "(B=4, M=1) VRAM == 78.49 MiB (-132.82 MiB vs 211.31 MiB ring)");
    check(approx(d8.estimated_vram_mib, 142.89, 1e-6),
          "(B=8, M=1) VRAM == 142.89 MiB (-68.42 MiB vs 211.31 MiB ring)");
    check(approx(d4.legacy_ring_savings_mib, 132.82, 1e-6),
          "(B=4, M=1) saves exactly 132.82 MiB vs 7-slot FP32 ring");
    check(approx(d8.legacy_ring_savings_mib, 68.42, 1e-6),
          "(B=8, M=1) saves exactly 68.42 MiB vs 7-slot FP32 ring");

    // Verify (B=8, M=4) reference matches BatchPareto 170.09 MiB exactly.
    double g84 = 0.0, r84 = 0.0, t84 = 0.0;
    compute_batch_vram_mib(8, 4, true, g84, r84, t84);
    check(approx(t84, 170.09, 1e-6), "(B=8, M=4) total VRAM == 170.09 MiB");

    // Prove (B=8, M=1) beats (B=8, M=7) on throughput, MoE union, and VRAM.
    const double u8_1 = predict_moe_expert_union(8, kMoEExpertsFull);
    const double u8_7 = predict_moe_expert_union(56, kMoEExpertsFull);
    double g87 = 0.0, r87 = 0.0, t87 = 0.0;
    compute_batch_vram_mib(8, 7, true, g87, r87, t87);
    const double tp_81 = predict_batch_throughput(8, 1, 0.7325, kMoEExpertsFull);
    const double tp_87 = predict_batch_throughput(8, 7, 0.7325, kMoEExpertsFull);
    const double gain_81_vs_87 = (tp_81 / tp_87 - 1.0) * 100.0;
    std::printf("  (B=8, M=1) vs (B=8, M=7) @ alpha=0.7325: U=%.2f vs %.2f | VRAM=%.2f vs %.2f MiB | tp=%.4f vs %.4f (%+.1f%%)\n",
                u8_1, u8_7, d8.estimated_vram_mib, t87, tp_81, tp_87, gain_81_vs_87);
    check(approx(u8_1, 44.29, 0.05), "U(8; E=512) ~= 44.3");
    check(approx(u8_7, 160.58, 0.05), "U(56; E=512) ~= 160.6");
    check(u8_1 < u8_7 * 0.30, "U(8) is < 30% of U(56)");
    check(d8.estimated_vram_mib < t87, "(B=8, M=1) VRAM < (B=8, M=7) VRAM");
    check(tp_81 > tp_87 * 1.50, "(B=8, M=1) beats (B=8, M=7) by > +50% at alpha=0.7325");
    for (double a : {0.10, 0.468, 0.655, 0.68, 0.7325, 0.75, 0.90}) {
        const double t1 = predict_batch_throughput(8, 1, a, kMoEExpertsFull);
        const double t7 = predict_batch_throughput(8, 7, a, kMoEExpertsFull);
        check(t1 > t7, "(B=8, M=1) beats (B=8, M=7) across all alpha in [0.10..0.90]");
    }
    check(d8.speedup_vs_b1_m1 >= 3.06 && d8.speedup_vs_b1_m1 <= 7.18,
          "(B=8, M=1) speedup vs B=1 inside Core-v6 [3.06x..7.18x] envelope");
}

void test_prefix_grouping_priority_and_fairness() {
    std::printf("=== Test 2: Prefix Grouping, Preemption & Fairness Aging ===\n");

    // 2A. Prefix-hash affinity grouping when admitting into a full-backlog queue.
    {
        SchedulerConfig cfg{};
        cfg.max_active_slots = 4;
        cfg.allow_background_preemption = false;
        ContinuousBatchScheduler sched(cfg);

        // Pre-fill slot 0 with prefix 0xAA, slot 1..3 with unrelated prefixes.
        check(sched.submit_request({1, RequestPriority::Background, 0xAA, 100, 10, 0.7}) == AdmitStatus::AdmittedImmediate, "fill 1");
        check(sched.submit_request({2, RequestPriority::Background, 0xBB, 100, 10, 0.7}) == AdmitStatus::AdmittedImmediate, "fill 2");
        check(sched.submit_request({3, RequestPriority::Background, 0xCC, 100, 10, 0.7}) == AdmitStatus::AdmittedImmediate, "fill 3");
        check(sched.submit_request({4, RequestPriority::Background, 0xDD, 100, 10, 0.7}) == AdmitStatus::AdmittedImmediate, "fill 4");

        // Queue ungrouped request #5 (older) and prefix-0xAA request #6 (newer).
        check(sched.submit_request({5, RequestPriority::Background, 0xEE, 100, 10, 0.7}) == AdmitStatus::Queued, "queue 5");
        check(sched.submit_request({6, RequestPriority::Background, 0xAA, 100, 10, 0.7}) == AdmitStatus::Queued, "queue 6");

        // Free slot 1; on next plan_decode_step, #6 (matching active 0xAA) must beat #5.
        check(sched.abort_request(2), "abort slot 1 (#2)");
        const auto plan = sched.plan_decode_step();
        check(plan.valid && plan.active_count == 4, "plan fills freed slot immediately");
        check(plan.prefix_cache_hits >= 1u, "prefix-hash match admitted into active batch");
        bool saw_6 = false;
        for (uint32_t i = 0; i < plan.active_count; ++i) {
            if (plan.request_ids[i] == 6) saw_6 = true;
        }
        check(saw_6, "prefix-affinity selected #6 (0xAA) ahead of unrelated older #5");
        check(sched.verify_invariants(), "invariants hold after prefix admission");
    }

    // 2B. Interactive priority preemption of Background slot with zero lost progress.
    {
        SchedulerConfig cfg{};
        cfg.max_active_slots = 8;
        cfg.allow_background_preemption = true;
        cfg.max_preemptions = 2;
        ContinuousBatchScheduler sched(cfg);

        for (uint64_t id = 1; id <= 8; ++id) {
            check(sched.submit_request({id, RequestPriority::Background, 0x100 + id, 64, 5, 0.7}) == AdmitStatus::AdmittedImmediate,
                  "fill 8 background slots");
        }
        auto p1 = sched.plan_decode_step();
        check(p1.active_count == 8 && p1.verify_m == 1, "B=8 background batch runs at M=1");
        sched.commit_step(p1, 1);

        // Submit Interactive request #100 -> must preempt one Background slot on next step!
        check(sched.submit_request({100, RequestPriority::Interactive, 0x999, 64, 2, 0.7}) == AdmitStatus::Queued,
              "interactive queued when all 8 slots busy");
        auto p2 = sched.plan_decode_step();
        check(p2.preempted_this_step == 1u, "interactive preempted exactly 1 background slot");
        check(sched.stats().total_preemptions == 1u, "total_preemptions == 1");
        bool saw_100 = false;
        for (uint32_t i = 0; i < p2.active_count; ++i) {
            if (p2.request_ids[i] == 100) saw_100 = true;
        }
        check(saw_100, "interactive request #100 is immediately active after preemption");
        check(sched.verify_invariants(), "invariants hold after preemption");

        // Run until all 9 requests finish cleanly; check zero leaks & exact accounting.
        int guard = 0;
        while ((sched.active_count() > 0 || sched.queued_count() > 0) && guard++ < 50) {
            auto p = sched.plan_decode_step();
            if (!p.valid) break;
            sched.commit_step(p, 1);
        }
        check(sched.active_count() == 0 && sched.queued_count() == 0, "all 9 requests drained");
        check(sched.stats().total_completed_len == 9u, "all 9 requests completed (including preempted one)");
        check(sched.stats().total_tokens_emitted == (8u * 5u + 2u),
              "exact token count preserved across preemption (42 tokens)");
        check(sched.verify_invariants(), "invariants hold after draining preemption test");
    }

    // 2C. Fairness aging guarantees Background request is NOT starved by endless Interactive stream.
    {
        SchedulerConfig cfg{};
        cfg.max_active_slots = 4;
        cfg.fairness_age_threshold = 4;
        cfg.allow_background_preemption = false;
        ContinuousBatchScheduler sched(cfg);

        // Fill all 4 slots with 1-token interactive requests.
        for (uint64_t id = 1; id <= 4; ++id) {
            sched.submit_request({id, RequestPriority::Interactive, 0x1, 32, 1, 0.7});
        }
        // Enqueue one Background request #50.
        sched.submit_request({50, RequestPriority::Background, 0x2, 32, 1, 0.7});

        bool bg_admitted = false;
        uint64_t next_id = 100;
        for (int step = 0; step < 12; ++step) {
            // Keep flooding Interactive requests every step.
            for (int k = 0; k < 4; ++k) {
                sched.submit_request({next_id++, RequestPriority::Interactive, 0x1, 32, 1, 0.7});
            }
            auto p = sched.plan_decode_step();
            for (uint32_t i = 0; i < p.active_count; ++i) {
                if (p.request_ids[i] == 50) {
                    bg_admitted = true;
                }
            }
            sched.commit_step(p, 1);
            if (bg_admitted) break;
        }
        check(bg_admitted, "fairness aging promoted Background #50 under continuous Interactive flood");
        check(sched.stats().total_fairness_promotions >= 1u, "total_fairness_promotions >= 1");
        check(sched.verify_invariants(), "invariants hold after fairness aging test");
    }

    // 2D. Duplicate/invalid/queue-full rejections.
    {
        ContinuousBatchScheduler sched;
        check(sched.submit_request({0, RequestPriority::Background, 0, 10, 5, 0.7}) == AdmitStatus::RejectedInvalid,
              "reject request_id == 0");
        check(sched.submit_request({7, RequestPriority::Background, 0, 10, 0, 0.7}) == AdmitStatus::RejectedInvalid,
              "reject max_new_tokens == 0");
        check(sched.submit_request({7, RequestPriority::Background, 0, 10, 5, 0.7}) == AdmitStatus::AdmittedImmediate,
              "admit valid id=7");
        check(sched.submit_request({7, RequestPriority::Background, 0, 10, 5, 0.7}) == AdmitStatus::RejectedDuplicateId,
              "reject duplicate id=7");
        check(!sched.abort_request(9999), "abort nonexistent request returns false");
        check(sched.abort_request(7), "abort active request #7 succeeds");
        check(sched.active_count() == 0, "slot immediately recycled after abort");
        check(sched.verify_invariants(), "invariants hold after rejection tests");
    }
}

void test_50_request_heterogeneous_simulation() {
    std::printf("=== Test 3: 50 Concurrent Heterogeneous Requests Simulation ===\n");

    SchedulerConfig cfg{};
    cfg.max_active_slots = kMaxSlots;
    cfg.stream0_fp32_anchor = true;
    cfg.allow_background_preemption = true;
    cfg.enable_prefix_grouping = true;
    cfg.fairness_age_threshold = 8;
    cfg.max_preemptions = 2;

    ContinuousBatchScheduler sched(cfg);
    std::mt19937_64 rng(0xB47C45C8ED0050ULL);
    std::uniform_int_distribution<uint32_t> prompt_dist(64, 4096);
    std::uniform_int_distribution<uint32_t> len_dist(8, 32);
    std::uniform_int_distribution<int> prefix_dist(0, 4);  // 5 shared prefixes
    std::uniform_int_distribution<int> prio_dist(0, 3);    // 25% Interactive, 75% Background
    std::uniform_real_distribution<double> alpha_dist(0.35, 0.90);

    constexpr uint32_t kTotalReqs = 50;
    const std::array<uint64_t, 5> shared_prefixes = {
        0xA11CE0001ULL, 0xB0B000002ULL, 0xC0DE00003ULL, 0xD0C500004ULL, 0x0ULL
    };

    std::unordered_set<uint64_t> scheduled_aborts = {7, 19, 33, 44};
    std::unordered_set<uint64_t> scheduled_eos = {3, 12, 25, 38, 49};
    std::unordered_set<uint64_t> aborted_done;

    uint32_t submitted = 0;
    uint32_t steps = 0;
    double max_vram_observed = 0.0;
    double max_union_b3plus = 0.0;
    uint32_t b8_steps = 0;
    uint32_t b8_m1_steps = 0;

    // Submit an initial burst of 24 concurrent requests to saturate B=8 immediately.
    auto submit_one = [&](uint64_t id) {
        BatchRequestSpec spec{};
        spec.request_id = id;
        spec.priority = (prio_dist(rng) == 0) ? RequestPriority::Interactive : RequestPriority::Background;
        spec.prefix_hash = shared_prefixes[static_cast<size_t>(prefix_dist(rng))];
        spec.prompt_len = prompt_dist(rng);
        spec.max_new_tokens = len_dist(rng);
        spec.alpha_est = alpha_dist(rng);
        const AdmitStatus st = sched.submit_request(spec);
        check(st == AdmitStatus::AdmittedImmediate || st == AdmitStatus::Queued,
              "50-req simulation submit accepted");
    };

    while (submitted < 24) {
        submit_one(++submitted);
    }

    // Run continuous batching loop until all 50 requests complete or abort.
    while ((submitted < kTotalReqs || sched.active_count() > 0 || sched.queued_count() > 0) && steps < 500) {
        // Inject remaining requests in small concurrent waves.
        if (submitted < kTotalReqs && (steps % 2 == 0)) {
            const uint32_t wave = std::min<uint32_t>(3u, kTotalReqs - submitted);
            for (uint32_t w = 0; w < wave; ++w) {
                submit_one(++submitted);
            }
        }

        // Trigger mid-flight aborts for selected active/queued requests.
        if (steps == 6 || steps == 14 || steps == 22) {
            for (uint64_t aid : scheduled_aborts) {
                if (aborted_done.count(aid) == 0 && sched.abort_request(aid)) {
                    aborted_done.insert(aid);
                }
            }
        }

        const auto plan = sched.plan_decode_step();
        check(sched.verify_invariants(), "invariants hold after plan_decode_step");
        if (!plan.valid) {
            continue;
        }
        ++steps;

        check(plan.active_count >= 1u && plan.active_count <= kMaxSlots, "active_count in [1..8]");
        check(plan.estimated_vram_mib <= 142.89 + 1e-6,
              "all planned steps stay <= 142.89 MiB (< 211.31 MiB FP32 ring)");
        if (plan.estimated_vram_mib > max_vram_observed) {
            max_vram_observed = plan.estimated_vram_mib;
        }

        if (plan.active_count >= 3u) {
            check(plan.verify_m == 1u && plan.draft_k == 0u,
                  "simulation enforces M=1 whenever active_count >= 3");
            if (plan.predicted_moe_union > max_union_b3plus) {
                max_union_b3plus = plan.predicted_moe_union;
            }
        }
        if (plan.active_count == 8u) {
            ++b8_steps;
            if (plan.verify_m == 1u) {
                ++b8_m1_steps;
            }
        }

        // Verify distinct slot_ids and gdp_slot_indices across active batch.
        std::array<bool, kMaxSlots> used_s{};
        std::array<bool, kMaxSlots> used_g{};
        for (uint32_t i = 0; i < plan.active_count; ++i) {
            check(plan.slot_ids[i] < kMaxSlots && !used_s[plan.slot_ids[i]], "unique slot_id in batch");
            check(plan.gdp_slot_indices[i] < kMaxSlots && !used_g[plan.gdp_slot_indices[i]],
                  "unique gdp_slot_idx in batch");
            used_s[plan.slot_ids[i]] = true;
            used_g[plan.gdp_slot_indices[i]] = true;
        }

        // Commit step with EOS signals for selected requests after >= 3 tokens generated.
        std::array<uint32_t, kMaxSlots> acc{};
        std::array<bool, kMaxSlots> eos{};
        for (uint32_t i = 0; i < plan.active_count; ++i) {
            acc[i] = 1u;  // M=1 or conservative single-token simulation advance
            const auto& slot = sched.slot(plan.slot_ids[i]);
            if (scheduled_eos.count(plan.request_ids[i]) > 0 && slot.tokens_generated >= 3u) {
                eos[i] = true;
            }
        }
        sched.commit_step(plan, acc, eos);
        check(sched.verify_invariants(), "invariants hold after commit_step");
    }

    const auto& st = sched.stats();
    const uint64_t total_accounted = st.total_completed_eos + st.total_completed_len + st.total_aborted;
    const double agg_lift = sched.aggregate_speedup_vs_serial_b1();

    std::printf("  steps=%u avg_B=%.2f max_B=%u b8_m1_steps=%u/%u\n",
                steps, sched.average_batch_size(), st.max_observed_batch, b8_m1_steps, b8_steps);
    std::printf("  completed_eos=%llu completed_len=%llu aborted=%llu accounted=%llu/%u\n",
                static_cast<unsigned long long>(st.total_completed_eos),
                static_cast<unsigned long long>(st.total_completed_len),
                static_cast<unsigned long long>(st.total_aborted),
                static_cast<unsigned long long>(total_accounted), kTotalReqs);
    std::printf("  prefix_hits=%llu preemptions=%llu fairness_promotions=%llu max_wait=%u\n",
                static_cast<unsigned long long>(st.total_prefix_hits),
                static_cast<unsigned long long>(st.total_preemptions),
                static_cast<unsigned long long>(st.total_fairness_promotions),
                st.max_observed_wait_steps);
    std::printf("  max_vram=%.2f MiB | max_U(B>=3)=%.2f/512 | agg_speedup_vs_serial_B1=%.2fx\n",
                max_vram_observed, max_union_b3plus, agg_lift);

    check(submitted == kTotalReqs, "all 50 requests submitted");
    check(sched.active_count() == 0 && sched.queued_count() == 0, "0 leaked active or queued slots");
    check(total_accounted == kTotalReqs, "100% completion/abort accounting (50/50)");
    check(st.total_aborted == scheduled_aborts.size(), "exact abort count matches scheduled aborts");
    check(st.total_completed_eos == scheduled_eos.size(), "exact EOS count matches scheduled EOS");
    check(st.total_prefix_hits > 0u, "prefix-hash grouping achieved cache hits");
    check(st.max_observed_batch == 8u, "scheduler saturated full B=8 batch width");
    check(b8_steps > 0u && b8_m1_steps == b8_steps, "100% of B=8 steps used M=1");
    check(max_vram_observed <= 142.89 + 1e-6, "max observed VRAM <= 142.89 MiB");
    check(max_union_b3plus <= 44.30, "max observed U(B>=3) <= 44.3 / 512");
    check(agg_lift >= 3.0, "aggregate throughput lift >= 3.0x vs serial B=1");
    check(sched.verify_invariants(), "final invariants hold with zero leaks");
}

void test_all_interactive_saturation_quantum_yield() {
    std::printf("=== Test 4: R11-5 500-Tick All-Interactive Saturation & Quantum-Yield Fairness ===\n");

    // 4A. Legacy baseline (quantum_tokens = 0): proves the R11-5 saturation stall.
    uint32_t legacy_wait = 0;
    {
        SchedulerConfig cfg{};
        cfg.max_active_slots = kMaxSlots;
        cfg.allow_background_preemption = true;
        cfg.max_preemptions = 2;
        cfg.fairness_age_threshold = 8;
        cfg.quantum_tokens = 0;  // Disabled -> legacy stall
        ContinuousBatchScheduler sched(cfg);

        for (uint64_t id = 1; id <= 8; ++id) {
            check(sched.submit_request({id, RequestPriority::Interactive, 0x100 + id, 128, 500, 0.75})
                      == AdmitStatus::AdmittedImmediate,
                  "legacy fill 8 long Interactive slots");
        }
        check(sched.submit_request({9, RequestPriority::Interactive, 0x209, 128, 16, 0.75})
                  == AdmitStatus::Queued,
              "legacy enqueue Interactive waiter #9");

        bool waiter_seen = false;
        for (uint32_t tick = 0; tick < 500; ++tick) {
            auto plan = sched.plan_decode_step();
            check(sched.verify_invariants(), "legacy saturation invariants hold");
            for (uint32_t i = 0; i < plan.active_count; ++i) {
                if (plan.request_ids[i] == 9) waiter_seen = true;
            }
            sched.commit_step(plan, 1);
        }
        legacy_wait = sched.stats().max_observed_wait_steps;
        check(!waiter_seen, "legacy quantum=0 starves waiter #9 across all 500 ticks");
        check(legacy_wait == 500u, "legacy quantum=0 max wait hits 500 ticks");
        check(sched.stats().total_quantum_yields == 0u, "legacy quantum=0 performs 0 yields");
    }

    // 4B. Fixed (quantum_tokens = 64 default): zero starvation, max wait <= 70 (exact 65)!
    uint32_t fixed_wait = 0;
    {
        SchedulerConfig cfg{};
        cfg.max_active_slots = kMaxSlots;
        cfg.allow_background_preemption = true;
        cfg.max_preemptions = 2;
        cfg.fairness_age_threshold = 8;
        check(cfg.quantum_tokens == 64u, "default quantum_tokens == 64");
        ContinuousBatchScheduler sched(cfg);

        for (uint64_t id = 1; id <= 8; ++id) {
            check(sched.submit_request({id, RequestPriority::Interactive, 0x100 + id, 128, 500, 0.75})
                      == AdmitStatus::AdmittedImmediate,
                  "fixed fill 8 long Interactive slots");
        }
        check(sched.submit_request({9, RequestPriority::Interactive, 0x209, 128, 16, 0.75})
                  == AdmitStatus::Queued,
              "fixed enqueue Interactive waiter #9");

        uint32_t waiter_admitted_tick = 0;
        bool waiter_seen = false;
        for (uint32_t tick = 0; tick < 500; ++tick) {
            auto plan = sched.plan_decode_step();
            check(sched.verify_invariants(), "quantum-yield saturation invariants hold");
            for (uint32_t i = 0; i < plan.active_count; ++i) {
                if (plan.request_ids[i] == 9 && !waiter_seen) {
                    waiter_seen = true;
                    waiter_admitted_tick = tick + 1u;
                }
            }
            for (uint32_t i = 0; i < kMaxSlots; ++i) {
                check(sched.slot(static_cast<uint8_t>(i)).preemptions == 0u,
                      "voluntary quantum yield never increments slot.preemptions");
            }
            sched.commit_step(plan, 1);
        }
        fixed_wait = sched.stats().max_observed_wait_steps;
        std::printf("  all-Interactive 500-tick max_wait: legacy=%u -> quantum=64=%u (admitted@tick %u, yields=%llu)\n",
                    legacy_wait, fixed_wait, waiter_admitted_tick,
                    static_cast<unsigned long long>(sched.stats().total_quantum_yields));
        check(waiter_seen, "waiter #9 admitted with quantum_tokens=64");
        check(waiter_admitted_tick == 65u, "waiter #9 admitted at exact tick 65");
        check(fixed_wait <= 70u, "max wait drops to <= 70 ticks (expected 65)");
        check(sched.stats().total_quantum_yields >= 1u, "quantum yields occurred");
        check(sched.stats().total_preemptions == 0u, "0 forced preemptions counted");
        check(sched.stats().total_completed_len >= 1u, "short waiter #9 completed cleanly");
    }

    // 4C. Aged Background waiter blocked by 8 long Interactive slots with max_preemptions = 2.
    {
        SchedulerConfig cfg{};
        cfg.max_active_slots = kMaxSlots;
        cfg.allow_background_preemption = true;
        cfg.max_preemptions = 2;
        cfg.fairness_age_threshold = 8;
        cfg.quantum_tokens = 64;
        ContinuousBatchScheduler sched(cfg);

        for (uint64_t id = 1; id <= 8; ++id) {
            sched.submit_request({id, RequestPriority::Interactive, 0x300 + id, 128, 500, 0.75});
        }
        // Enqueue 1 Background waiter (#50) and 2 Interactive waiters (#51, #52).
        sched.submit_request({50, RequestPriority::Background, 0x450, 128, 20, 0.75});
        sched.submit_request({51, RequestPriority::Interactive, 0x451, 128, 500, 0.75});
        sched.submit_request({52, RequestPriority::Interactive, 0x452, 128, 500, 0.75});

        std::array<bool, 11> ever_active{};
        for (uint32_t tick = 0; tick < 500; ++tick) {
            auto plan = sched.plan_decode_step();
            check(sched.verify_invariants(), "mixed saturation invariants hold");
            for (uint32_t i = 0; i < plan.active_count; ++i) {
                const uint64_t rid = plan.request_ids[i];
                if (rid >= 1 && rid <= 8) ever_active[rid - 1] = true;
                else if (rid == 50) ever_active[8] = true;
                else if (rid == 51) ever_active[9] = true;
                else if (rid == 52) ever_active[10] = true;
            }
            sched.commit_step(plan, 1);
        }
        bool all_served = true;
        for (bool b : ever_active) all_served = all_served && b;
        std::printf("  mixed 11-req saturation: max_wait=%u yields=%llu fairness_promotions=%llu preemptions=%llu\n",
                    sched.stats().max_observed_wait_steps,
                    static_cast<unsigned long long>(sched.stats().total_quantum_yields),
                    static_cast<unsigned long long>(sched.stats().total_fairness_promotions),
                    static_cast<unsigned long long>(sched.stats().total_preemptions));
        check(all_served, "all 11 requests (incl. aged Background #50) served without starvation");
        check(sched.stats().max_observed_wait_steps <= 70u, "mixed 11-req max wait <= 70 ticks");
        check(sched.stats().total_fairness_promotions >= 1u, "aged Background promoted on quantum yield");
        check(sched.stats().total_preemptions == 0u, "0 forced preemptions against max_preemptions");
    }

    // 4D. Un-aged Background does NOT rotate an Interactive slot before fairness_age_threshold.
    {
        SchedulerConfig cfg{};
        cfg.max_active_slots = 4;
        cfg.allow_background_preemption = false;
        cfg.fairness_age_threshold = 200;
        cfg.quantum_tokens = 64;
        ContinuousBatchScheduler sched(cfg);

        for (uint64_t id = 1; id <= 4; ++id) {
            sched.submit_request({id, RequestPriority::Interactive, 0x1, 64, 500, 0.75});
        }
        sched.submit_request({99, RequestPriority::Background, 0x2, 64, 10, 0.75});

        uint32_t bg_tick = 0;
        for (uint32_t tick = 0; tick < 250; ++tick) {
            auto plan = sched.plan_decode_step();
            check(sched.verify_invariants(), "priority guard invariants hold");
            for (uint32_t i = 0; i < plan.active_count; ++i) {
                if (plan.request_ids[i] == 99 && bg_tick == 0) {
                    bg_tick = tick + 1u;
                }
            }
            sched.commit_step(plan, 1);
            if (bg_tick > 0) break;
        }
        check(bg_tick == 200u, "un-aged Background waits until fairness_age_threshold (200) before rotating Interactive");
    }

    // 4E. Previously preempted slot at max_preemptions STILL yields voluntarily without exceeding cap.
    {
        SchedulerConfig cfg{};
        cfg.max_active_slots = 2;
        cfg.allow_background_preemption = true;
        cfg.max_preemptions = 1;
        cfg.fairness_age_threshold = 4;
        cfg.quantum_tokens = 64;
        ContinuousBatchScheduler sched(cfg);

        // Preempt Background #1 once via Interactive #10, hitting max_preemptions == 1.
        sched.submit_request({1, RequestPriority::Background, 0x1, 32, 200, 0.75});
        sched.submit_request({2, RequestPriority::Background, 0x2, 32, 200, 0.75});
        auto p0 = sched.plan_decode_step();
        sched.commit_step(p0, 1);
        sched.submit_request({10, RequestPriority::Interactive, 0xA, 32, 2, 0.75});
        auto p1 = sched.plan_decode_step();
        check(p1.preempted_this_step == 1u, "initial forced preemption succeeded");
        sched.commit_step(p1, 1);

        // Drain #10 so both Background #1 (preemptions=1) and #2 (preemptions=0) are active,
        // then enqueue Background #3 and run 100 ticks.
        auto p2 = sched.plan_decode_step();
        sched.commit_step(p2, 1);
        sched.submit_request({3, RequestPriority::Background, 0x3, 32, 200, 0.75});
        for (int t = 0; t < 100; ++t) {
            auto p = sched.plan_decode_step();
            check(sched.verify_invariants(), "post-preemption yield invariants hold");
            for (uint32_t i = 0; i < kMaxSlots; ++i) {
                check(sched.slot(static_cast<uint8_t>(i)).preemptions <= cfg.max_preemptions,
                      "slot.preemptions never exceeds max_preemptions during voluntary yields");
            }
            sched.commit_step(p, 1);
        }
        check(sched.stats().total_quantum_yields >= 1u, "voluntary yield succeeded after max_preemptions reached");
        check(sched.stats().total_preemptions == 1u, "total_preemptions remained 1");
    }
}

}  // namespace

int main() {
    test_adaptive_verify_width_and_union_table();
    test_prefix_grouping_priority_and_fairness();
    test_50_request_heterogeneous_simulation();
    test_all_interactive_saturation_quantum_yield();

    std::printf("test_batch_scheduler_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
