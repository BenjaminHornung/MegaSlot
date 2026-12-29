// CPU-only unit tests for the EVICT-lite MTP cost-utility planner
// (include/evict_planner.hpp). No GPU, no model weights, no CUDA headers.
//
// Covered contracts:
//   - exact argmax of E_tok(k) / C(k) under flat, default and steep cost curves
//   - high-acceptance regime climbs to k = 5, low-acceptance regime drops to k = 1
//   - the periodic exploration probe re-discovers a recovered acceptance regime
//   - NaN / zero / negative / infinite costs and survivals never poison a decision
//   - monotonic survival enforcement during evaluation
//   - only draft positions actually tested are updated
//   - opt-in default is disabled and reset_session() restores the priors

#include "evict_planner.hpp"

#include <cmath>
#include <cstdio>

namespace {

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++g_fails;
    }
}

void check_near(float got, float want, const char* what) {
    if (!(std::fabs(got - want) <= 1e-4f)) {
        std::printf("FAIL: %s (got %.6f, want %.6f)\n", what, got, want);
        ++g_fails;
    }
}

// Drives `steps` verified rounds with a fixed per-position acceptance pattern.
void drive(hf::EvictPlanner& p, int k, int accepted, int steps) {
    for (int i = 0; i < steps; ++i) p.observe(k, accepted);
}

} // namespace

int main() {
    using hf::EvictPlanner;

    // --- opt-in default is disabled -----------------------------------------
    {
        hf::EvictConfig cfg;
        check(!cfg.enabled, "EvictConfig defaults to disabled (upstream behaviour)");
        check_near(cfg.alpha, 0.06f, "default alpha");
        check(cfg.probe_interval == 32, "default probe interval");
    }

    // --- exact argmax under three cost curves --------------------------------
    {
        EvictPlanner p; // prior survival: 0.82 0.65 0.50 0.36 0.24
        check_near(p.expected_tokens(1), 1.82f, "E_tok(1)");
        check_near(p.expected_tokens(3), 2.97f, "E_tok(3)");
        check(p.select_k(5) == 4, "default cost curve picks k=4");

        for (int k = 1; k <= EvictPlanner::MAX_K; ++k) p.set_cost(k, 1.0f);
        check(p.select_k(5) == 5, "flat cost curve picks k=5 (E_tok strictly grows)");

        const float steep[EvictPlanner::MAX_K + 1] = {0.0f, 1.0f, 4.0f, 9.0f, 16.0f, 25.0f};
        for (int k = 1; k <= EvictPlanner::MAX_K; ++k) p.set_cost(k, steep[k]);
        check(p.select_k(5) == 1, "steep cost curve picks k=1");

        // max_k is a hard cap on the search.
        p.set_cost(1, 1.0f);
        p.set_cost(2, 1.2f);
        p.set_cost(3, 1.5f);
        p.set_cost(4, 1.6f);
        p.set_cost(5, 1.7f);
        check(p.select_k(2) == 2, "max_k caps the candidate set");
        check(p.select_k(1) == 1, "max_k=1 forces k=1");
        check(p.select_k(0) == 1, "max_k=0 is clamped to 1");
        check(p.select_k(99) == 5, "max_k above MAX_K is clamped");
    }

    // --- high / low acceptance regimes ---------------------------------------
    {
        EvictPlanner p;
        drive(p, 5, 5, 120); // every drafted position accepted
        check(p.select_k(5) == 5, "high-acceptance regime picks k=5");

        EvictPlanner q;
        drive(q, 5, 0, 120); // every drafted position rejected
        check(q.select_k(5) == 1, "low-acceptance regime drops to k=1");
    }

    // --- periodic probe recovers a low -> high regime ------------------------
    {
        EvictPlanner p;
        p.probe_interval = 4;
        p.probe_countdown_ = 4;
        for (int i = 0; i < 80; ++i) { // realistic closed loop, acceptance is zero
            const int k = p.select_k(5);
            p.observe(k, 0);
        }
        check(p.select_k(5) == 1, "pegged at k=1 before the regime change");
        int seen_above_one = 0;
        for (int i = 0; i < 400; ++i) {
            const int k = p.select_k(5);
            if (k > 1) ++seen_above_one;
            p.observe(k, k); // acceptance is high again
        }
        check(seen_above_one > 0, "probe explores above k=1 after acceptance recovers");
        check(p.select_k(5) == 5, "probe lets the planner recover to k=5");
    }

    // --- NaN / zero / negative / infinite cost safety ------------------------
    {
        EvictPlanner p;
        p.cost_ms[2] = 0.0f;
        p.cost_ms[3] = std::nanf("");
        p.cost_ms[4] = -3.0f;
        p.cost_ms[5] = INFINITY;
        const int k = p.select_k(5);
        check(k >= 1 && k <= 5, "invalid costs still yield a valid k");
        check(k == 4, "invalid costs fall back to the linear default curve");
        check(std::isfinite(p.utility(k)), "utility stays finite with invalid costs");

        EvictPlanner s;
        s.surv_ema[0] = std::nanf("");
        s.surv_ema[2] = INFINITY;
        s.surv_ema[4] = -1.0f;
        const int ks = s.select_k(5);
        check(ks >= 1 && ks <= 5, "invalid survivals still yield a valid k");
        check(std::isfinite(s.expected_tokens(5)), "E_tok stays finite with invalid survivals");
    }

    // --- monotonic survival enforcement in evaluation -----------------------
    {
        EvictPlanner p;
        p.surv_ema[0] = 0.90f;
        p.surv_ema[1] = 0.10f;
        p.surv_ema[2] = 0.95f; // noisy rise must not add tokens
        p.surv_ema[3] = 0.20f;
        p.surv_ema[4] = 0.99f;
        check_near(p.expected_tokens(5), 1.0f + 0.90f + 4 * 0.10f, "monotonic E_tok");
    }

    // --- only tested positions are updated ----------------------------------
    {
        EvictPlanner p;
        const float before[EvictPlanner::MAX_K] = {p.surv_ema[0], p.surv_ema[1], p.surv_ema[2],
                                                  p.surv_ema[3], p.surv_ema[4]};
        p.observe(2, 1);
        check(p.surv_ema[0] != before[0], "position 0 updated");
        check(p.surv_ema[1] != before[1], "position 1 updated");
        check(p.surv_ema[2] == before[2], "untested position 2 untouched");
        check(p.surv_ema[3] == before[3], "untested position 3 untouched");
        check(p.surv_ema[4] == before[4], "untested position 4 untouched");
        check(p.steps == 1, "observe counts one step");

        // Out-of-range observations are clamped, not propagated.
        p.observe(99, -5);
        for (int j = 0; j < EvictPlanner::MAX_K; ++j) {
            check(p.surv_ema[j] >= EvictPlanner::MIN_SURV && p.surv_ema[j] <= EvictPlanner::MAX_SURV,
                  "survival clamped to [0.01, 0.99]");
        }
    }

    // --- reset_session restores the priors ----------------------------------
    {
        EvictPlanner p;
        drive(p, 5, 0, 50);
        p.reset_session();
        check(p.steps == 0, "reset clears step count");
        check_near(p.surv_ema[0], 0.82f, "reset restores prior surv[0]");
        check_near(p.surv_ema[4], 0.24f, "reset restores prior surv[4]");
        check(p.probe_k_ == 0, "reset clears a pending probe");
    }

    // --- alpha override and invalid alpha fallback --------------------------
    {
        EvictPlanner p;
        p.alpha = 0.5f;
        p.observe(1, 1);
        check_near(p.surv_ema[0], 0.5f * 1.0f + 0.5f * 0.82f, "alpha=0.5 EMA step");

        EvictPlanner q;
        q.alpha = std::nanf("");
        q.observe(1, 1);
        check(std::isfinite(q.surv_ema[0]), "invalid alpha falls back to the default");
        check_near(q.surv_ema[0], 0.06f * 1.0f + 0.94f * 0.82f, "invalid alpha uses 0.06");
    }

    // --- CostBasedDraftPlanner (k=0 floor, multi-source, Suffix3 gate, probe) -
    {
        using hf::CostBasedDraftPlanner;
        using hf::DraftSource;
        CostBasedDraftPlanner cp;

        // Baseline k=0 utility = 1 / 8.68 (Wave-63 measured Core v7++ M=1 latency)
        check_near(cp.baseline_utility(), 1.0f / CostBasedDraftPlanner::kWave63VerifyMs[0],
                   "CostBased baseline utility");

        // Suffix3 starts below k=0 utility (conservative prior) so it is NOT selected cold.
        check(cp.best_k_for_source(DraftSource::Suffix3, 4) == 0,
              "Suffix3 stays gated OFF cold");
        // Suffix4/5/6 and Clm start above k=0 utility because draft cost is zero.
        check(cp.best_k_for_source(DraftSource::Suffix4, 4) >= 1,
              "Suffix4 beats k=0 cold");
        check(cp.best_k_for_source(DraftSource::Clm4, 4) >= 1,
              "Clm4 beats k=0 cold");
        // Higher match length beats shorter match length.
        check(cp.utility(DraftSource::Suffix6, 4) > cp.utility(DraftSource::Suffix4, 4),
              "Suffix6 utility > Suffix4 utility");

        // Low-acceptance MTP falls below k=0 and selects None (k=0).
        for (int i = 0; i < 30; ++i) {
            cp.record_outcome(DraftSource::Mtp, 2, 0, 2.0f, 9.6f, false);
        }
        check(cp.best_k_for_source(DraftSource::Mtp, 3) == 0,
              "Cold/failing MTP drops to k=0");
        CostBasedDraftPlanner::Candidate cands[1] = {{DraftSource::Mtp, 3}};
        // Disable probing by clearing budget -> guaranteed k=0 decision.
        cp.probe_budget_frac = 0.0f;
        const auto d_off = cp.choose_best(cands, 1, true);
        check(d_off.source == DraftSource::None && d_off.k == 0,
              "Zero probe budget enforces exact k=0 floor");

        // With 1% probe budget and enough elapsed decode time, a single probe fires.
        cp.probe_budget_frac = 0.01f;
        cp.elapsed_decode_ms = 2000.0f; // budget = 20 ms
        cp.probe_spent_ms = 0.0f;
        cp.steps_since_probe = cp.probe_cooldown;
        const auto d_probe = cp.choose_best(cands, 1, true);
        check(d_probe.source == DraftSource::Mtp && d_probe.k == 1 && d_probe.is_probe,
              "1% probe budget allows k=1 probe of losing source");
        // Immediately after probing, cooldown blocks repeat probing.
        const auto d_cool = cp.choose_best(cands, 1, true);
        check(d_cool.source == DraftSource::None && d_cool.k == 0,
              "Cooldown blocks back-to-back probes");

        // Reset session restores survival EMAs while preserving blended learned costs (P2-4).
        const float expected_m1 = 0.25f * 6.5f + 0.75f * cp.t_m1_ms;
        cp.record_m1(6.5f);
        cp.reset_session();
        check(cp.best_k_for_source(DraftSource::Mtp, 3) >= 1,
              "reset_session restores MTP prior");
        check_near(cp.t_m1_ms, expected_m1, "reset_session preserves learned t_m1_ms");

        // Suffix3 can unlock once observed survival beats k=0.
        for (int i = 0; i < 30; ++i) {
            cp.record_outcome(DraftSource::Suffix3, 2, 2, 0.0f, 9.6f, false);
        }
        check(cp.best_k_for_source(DraftSource::Suffix3, 2) >= 1,
              "Suffix3 unlocks once observed acceptance beats k=0");

        // P2-7: Clm4 < Suffix5 cold, while Clm12 > Suffix6 cold.
        CostBasedDraftPlanner cp2;
        check(cp2.utility(DraftSource::Clm4, 4) < cp2.utility(DraftSource::Suffix5, 4),
              "P2-7: Clm4 utility < Suffix5 utility");
        check(cp2.utility(DraftSource::Clm12, 4) > cp2.utility(DraftSource::Suffix6, 4),
              "P2-7: Clm12 utility > Suffix6 utility");

        // P2-4: First timing sample blends (doesn't overwrite) and outlier >2.5x is rejected.
        const float orig_m1 = cp2.t_m1_ms;
        cp2.record_m1(5.0f);
        check_near(cp2.t_m1_ms, 0.25f * 5.0f + 0.75f * orig_m1, "P2-4: first M=1 sample blends");
        const float after_first = cp2.t_m1_ms;
        cp2.record_m1(50.0f); // > 2.5x outlier spike
        check_near(cp2.t_m1_ms, after_first, "P2-4: outlier M=1 spike rejected");

        // P1-2: Passing verify_ms = -1.0f for Mtp does NOT poison verify_cost[pre_ext_dk].
        const float v1_before = cp2.verify_cost_ms[1];
        cp2.record_outcome(DraftSource::Mtp, 1, 1, 1.5f, -1.0f, false);
        check_near(cp2.verify_cost_ms[1], v1_before, "P1-2: negative verify_ms leaves verify_cost[1] untouched");
        cp2.record_outcome(DraftSource::Hybrid, 4, 3, 0.0f, 11.67f, false);
        check(cp2.verify_obs[4] == 1 && cp2.verify_obs[1] == 0,
              "P1-2: Hybrid records verify_cost[4] only");

        // P2-5: Successful probe (all accepted) credits emitted tokens -> 0 extra probe spend.
        cp2.probe_spent_ms = 0.0f;
        cp2.t_m1_ms = 7.0f;
        cp2.record_outcome(DraftSource::Mtp, 1, 1, 1.5f, 8.6f, /*is_probe=*/true);
        check_near(cp2.probe_spent_ms, 0.0f, "P2-5: successful probe credits emitted tokens");
        // Failed probe (0 accepted) charges excess over 1 * T_m1.
        cp2.record_outcome(DraftSource::Mtp, 1, 0, 1.5f, 8.6f, /*is_probe=*/true);
        check_near(cp2.probe_spent_ms, (1.5f + 8.6f) - 7.0f, "P2-5: failed probe charges net overhead");

        // P2-5: should_extend_hybrid compares base and extended on same non-abstain basis.
        check(cp2.should_extend_hybrid(1, 2), "P2-5: should_extend_hybrid accepts profitable tail");

        // FastMTP-v6-256 v3 + Wave-63 calibration regression: cold choose_best(max_k=6) never
        // starves below M=4 (k=3) under Wave-63's real M=4->5 cliff (and never picks dominated k=2),
        // yet adapts downward cleanly on repeated 0/6 low-accept observations.
        {
            CostBasedDraftPlanner cm;
            const CostBasedDraftPlanner::Candidate mcand[1] = {{DraftSource::Mtp, 6}};
            check_near(cm.sources[static_cast<int>(DraftSource::Mtp)].abstain_ema,
                       CostBasedDraftPlanner::DEFAULT_MTP_ABSTAIN,
                       "FastMTP v3: cold abstain_ema == 0.08");
            const auto d_cold = cm.choose_best(mcand, 1, /*allow_probe=*/false);
            check(d_cold.source == DraftSource::Mtp && d_cold.k >= 3 && d_cold.k != 2,
                  "FastMTP v3: cold choose_best(max_k=6) picks k >= 3 (never dominated k=2) at Wave-63 T_m1=8.68ms");

            // Check T_m1=9.5ms and 15.5ms (additive verify cost curves).
            for (float tm1 : {9.5f, 15.5f}) {
                CostBasedDraftPlanner ct;
                ct.t_m1_ms = tm1;
                ct.verify_cost_ms[0] = tm1;
                for (int k = 1; k <= CostBasedDraftPlanner::MAX_K; ++k) {
                    ct.verify_cost_ms[k] = tm1 + (CostBasedDraftPlanner::default_verify_cost(k) -
                                                  CostBasedDraftPlanner::kWave63VerifyMs[0]);
                }
                const auto dt = ct.choose_best(mcand, 1, /*allow_probe=*/false);
                check(dt.source == DraftSource::Mtp && dt.k >= 3 && dt.k != 2,
                      "FastMTP v3: cold choose_best(max_k=6) picks k >= 3 at elevated T_m1");
            }

            // Downward adaptation on repeated 0/6 observations.
            cm.probe_budget_frac = 0.0f;
            for (int i = 0; i < 10; ++i) {
                cm.record_outcome(DraftSource::Mtp, 6, 0, 2.9f, 18.10f, false);
            }
            const auto d_mid = cm.choose_best(mcand, 1, /*allow_probe=*/true);
            check(d_mid.utility < d_cold.utility && d_mid.k <= d_cold.k,
                  "FastMTP v3: 10x (0/6) lowers utility and never increases k");
            for (int i = 0; i < 20; ++i) {
                cm.record_outcome(DraftSource::Mtp, 6, 0, 2.9f, 18.10f, false);
            }
            const auto d_low = cm.choose_best(mcand, 1, /*allow_probe=*/true);
            check(d_low.source == DraftSource::None && d_low.k == 0,
                  "FastMTP v3: 30x (0/6) drops cleanly to k=0");

            // reset_session() restores optimistic k >= 3 prior and abstain_ema=0.08.
            cm.reset_session();
            check_near(cm.sources[static_cast<int>(DraftSource::Mtp)].abstain_ema,
                       CostBasedDraftPlanner::DEFAULT_MTP_ABSTAIN,
                       "FastMTP v3: reset_session restores abstain_ema == 0.08");
            const auto d_rst = cm.choose_best(mcand, 1, /*allow_probe=*/false);
            check(d_rst.source == DraftSource::Mtp && d_rst.k >= 3 && d_rst.k != 2,
                  "FastMTP v3: reset_session restores k >= 3");

            // Opus #22 mutant-audit gaps (#13 and #108):
            check(hf::suffix_source_for_match_len(3) == DraftSource::Suffix3,
                  "Opus #22 #13: match_len == 3 maps to Suffix3");
            check(hf::suffix_source_for_match_len(2) == DraftSource::None,
                  "Opus #22 #13: match_len == 2 maps to None");
            CostBasedDraftPlanner cm_cost;
            cm_cost.reset_session();
            auto& mtp_st = cm_cost.sources[static_cast<int>(DraftSource::Mtp)];
            const float k1_before = mtp_st.draft_ms[1];
            for (int i = 0; i < 100; ++i) {
                cm_cost.record_draft_only(DraftSource::Mtp, 6, 9.0f);
            }
            check(std::fabs(mtp_st.draft_ms[6] - 9.0f) < 0.5f,
                  "Opus #22 #108: draft cost lands at drafted K=6");
            check(mtp_st.draft_ms[1] == k1_before,
                  "Opus #22 #108: draft cost at K=6 does not mutate K=1");
        }

        // --- Wave-76B: cold-capture outlier guard (live silicon 14.8ms vs 7.4ms bug) ---
        {
            // Scenario 1: K=1 is warm at 7.4 ms; first K=2 call hits one-time HIP graph capture (14.8 ms).
            // Guard must skip latency EMA poisoning while still recording acceptance, and must keep
            // K=2 competitive instead of trapping the session on K=1.
            CostBasedDraftPlanner cg;
            cg.reset_all();
            cg.record_m1(7.4f);
            cg.record_m1(7.4f);
            for (int i = 0; i < 6; ++i) {
                cg.record_outcome(DraftSource::Mtp, 1, 1, 1.5f, 7.4f, false);
            }
            const float k1_warm = cg.verify_cost_ms[1];
            check(k1_warm < 8.5f, "Cold-capture test setup: K=1 warmed below 8.5 ms");
            const float k2_seed = cg.verify_cost_ms[2];
            const float k2_surv0_before = cg.sources[static_cast<int>(DraftSource::Mtp)].surv_ema[0];

            // First-ever K=2 call spikes to 14.8 ms (2.0x K=1!).
            cg.record_outcome(DraftSource::Mtp, 2, 2, 1.85f, 14.8f, false);
            check_near(cg.verify_cost_ms[2], k2_seed,
                       "Cold-capture guard: first-call 14.8 ms K=2 spike does NOT poison verify_cost_ms[2]");
            check(cg.verify_obs[2] == 0u,
                  "Cold-capture guard: skipped spike does not increment verify_obs[2]");
            check((cg.cold_capture_seen_mask & (1u << 2)) != 0u,
                  "Cold-capture guard: marks K=2 as seen");
            check(cg.sources[static_cast<int>(DraftSource::Mtp)].surv_ema[0] > k2_surv0_before,
                  "Cold-capture guard: acceptance EMA IS still updated on capture call");

            // Steady-state second K=2 call at 8.8 ms IS recorded normally.
            cg.record_outcome(DraftSource::Mtp, 2, 2, 1.85f, 8.8f, false);
            check(cg.verify_obs[2] == 1u,
                  "Cold-capture guard: steady second K=2 call updates verify_obs[2]");
            check(cg.verify_cost_ms[2] < k2_seed,
                  "Cold-capture guard: steady second K=2 call lowers verify_cost_ms[2]");

            // Scenario 2: Sustained real latency increase (e.g. long-context 14.8 ms across calls)
            // IS properly tracked after the single first-call skip.
            CostBasedDraftPlanner cs;
            cs.reset_all();
            cs.record_m1(7.4f);
            for (int i = 0; i < 6; ++i) {
                cs.record_outcome(DraftSource::Mtp, 1, 1, 1.5f, 7.4f, false);
            }
            cs.verify_cost_ms[2] = 9.0f;
            const float pre_spike = cs.verify_cost_ms[2];
            cs.record_outcome(DraftSource::Mtp, 2, 1, 1.85f, 14.8f, false); // skipped once
            check_near(cs.verify_cost_ms[2], pre_spike,
                       "Cold-capture guard: sustained test skips isolated first spike");
            for (int i = 0; i < 6; ++i) {
                cs.record_outcome(DraftSource::Mtp, 2, 1, 1.85f, 14.8f, false);
            }
            check(cs.verify_cost_ms[2] > 12.0f,
                  "Cold-capture guard: sustained real 14.8 ms latency IS tracked");

            // Scenario 3: Opt-out (capture_guard_enabled=false) preserves legacy behavior.
            CostBasedDraftPlanner co;
            co.reset_all();
            co.capture_guard_enabled = false;
            co.record_m1(7.4f);
            co.record_outcome(DraftSource::Mtp, 1, 1, 1.5f, 7.4f, false);
            const float co_seed = co.verify_cost_ms[2];
            co.record_outcome(DraftSource::Mtp, 2, 1, 1.85f, 14.8f, false);
            check(co.verify_cost_ms[2] > co_seed,
                  "Cold-capture guard opt-out records first 14.8 ms spike directly");
            check(co.verify_obs[2] == 1u,
                  "Cold-capture guard opt-out increments verify_obs[2]");

            // Scenario 4: Absolute spike guard (>25 ms when t_m1_ms < 15 ms) and reset_session().
            CostBasedDraftPlanner ca;
            ca.reset_all();
            const float k3_seed = ca.verify_cost_ms[3];
            ca.observe_verify_latency(3, 30.0f);
            check_near(ca.verify_cost_ms[3], k3_seed,
                       "Cold-capture guard: >25 ms first spike when t_m1 < 15 ms is skipped");
            ca.reset_session();
            check(ca.cold_capture_seen_mask == 0u,
                  "Cold-capture guard: reset_session clears cold_capture_seen_mask");

            // Scenario 5: Wave-76A live regression: after first K=2 capture spike (14.8 ms vs 7.4 ms K=1),
            // K=2 stays selectable when acceptance favors it instead of locking on K=1.
            CostBasedDraftPlanner w76;
            w76.reset_all();
            w76.t_m1_ms = 6.2f;
            w76.verify_cost_ms[0] = 6.2f;
            w76.m1_obs = 4;
            w76.verify_cost_ms[1] = 7.4f;
            w76.verify_obs[1] = 4;
            w76.verify_cost_ms[2] = 8.4f;
            w76.verify_obs[2] = 0; // first K=2 call not yet seen
            w76.record_outcome(DraftSource::Mtp, 2, 2, 1.85f, 14.8f, false);
            const CostBasedDraftPlanner::Candidate c2[1] = {{DraftSource::Mtp, 2}};
            const auto d2 = w76.choose_best(c2, 1, /*allow_probe=*/false);
            check(d2.source == DraftSource::Mtp && d2.k == 2,
                  "Wave-76A regression: K=2 remains selected after one-time 14.8 ms capture spike");
        }
    }

    // --- Wave-78 T2: context-regime bucketed cost tables (Neon #4 Bug E1, 335K M=1 cliff) ---
    {
        using hf::CostBasedDraftPlanner;
        using hf::DraftSource;
        const auto regime_of = &CostBasedDraftPlanner::context_regime_for_tokens;
        check(regime_of(0) == 0 && regime_of(2048) == 0,
              "regime: <= 2048 tokens is the dense bucket");
        check(regime_of(2049) == 1 && regime_of(163840) == 1,
              "regime: 2049..163840 is the hot-tier bucket");
        check(regime_of(163841) == 2 && regime_of(335255) == 2 &&
                  regime_of(8388608) == 2,
              "regime: > 163840 is the spilled-longctx bucket");

        CostBasedDraftPlanner p;
        check(p.context_regime() == 0, "regime: planner starts in the dense bucket");
        // Short chat warms M=1 = 11 ms and C_verify[3] = 14 ms.
        for (int i = 0; i < 6; ++i) p.record_m1(11.0f);
        for (int i = 0; i < 8; ++i) p.record_outcome(DraftSource::Mtp, 3, 2, 1.3f, 14.0f, false);
        const float short_m1 = p.t_m1_ms;
        const float short_v3 = p.verify_cost_ms[3];
        check(short_m1 < 11.5f && short_v3 < 14.5f, "regime: short chat warmed T_m1 and C_verify[3]");

        // 335K chat: switching regime must not inherit the short-context tables.
        p.reset_session();
        p.set_context_regime(335255);
        check(p.context_regime() == 2, "regime: switched to the spilled bucket");
        check(p.m1_obs == 0u && p.verify_obs[3] == 0u, "regime: spilled bucket starts cold (no cross-pollination)");
        check_near(p.t_m1_ms, CostBasedDraftPlanner::kWave63VerifyMs[0],
                   "regime: spilled T_m1 starts from the Wave-63 default, not the stale 11 ms");
        check_near(p.regime_saved_[0].t_m1_ms, short_m1, "regime: short chat snapshot preserved in slot 0");
        // Same bucket again is a no-op that keeps learned state.
        p.set_context_regime(400000);
        check(p.context_regime() == 2, "regime: same bucket is a no-op");

        // Drive 80 rounds at 335K (verify 53 ms, 47.9% acceptance, M=1 cliff 50 ms): never k=0.
        const CostBasedDraftPlanner::Candidate cands[1] = {{DraftSource::Mtp, 3}};
        int k0_rounds = 0;
        for (int r = 0; r < 80; ++r) {
            const auto d = p.choose_best(cands, 1, /*allow_probe=*/true);
            if (d.k == 0) {
                ++k0_rounds;
                p.record_m1(50.0f);
            } else {
                const int acc = (r % 3 == 0) ? 0 : ((r % 3 == 1) ? 1 : 2);
                p.record_outcome(DraftSource::Mtp, d.k, std::min(acc, d.k), 1.3f, 53.0f, d.is_probe);
            }
        }
        check(k0_rounds == 0, "regime: 335K chat after a short chat never drops to k=0 (M=1 cliff)");
        check(p.verify_cost_ms[3] > 45.0f, "regime: spilled C_verify[3] tracked the sustained 53 ms");
        check(p.t_m1_ms > CostBasedDraftPlanner::kWave63VerifyMs[0] + 10.0f,
              "regime: T_m1 rescaled proportionally to the shifted verify curve");
        check(p.utility(DraftSource::Mtp, 3) > p.baseline_utility(),
              "regime: M=4 beats the k=0 floor on the shifted curve");

        // Back to a short chat: the short-context tables come back untouched (no reverse pollution).
        p.reset_session();
        p.set_context_regime(1000);
        check(p.context_regime() == 0, "regime: switched back to the dense bucket");
        check_near(p.t_m1_ms, short_m1, "regime: short T_m1 restored (no reverse pollution)");
        check_near(p.verify_cost_ms[3], short_v3, "regime: short C_verify[3] restored (no reverse pollution)");
        // The hot-tier bucket is independent too, and the spilled snapshot survives the round trip.
        p.set_context_regime(120000);
        check(p.context_regime() == 1 && p.m1_obs == 0u && p.verify_obs[3] == 0u,
              "regime: hot-tier bucket starts cold");
        p.set_context_regime(335255);
        check(p.verify_cost_ms[3] > 45.0f, "regime: spilled snapshot survives a round trip");

        // reset_all() clears every bucket and returns to regime 0.
        p.reset_all();
        check(p.context_regime() == 0, "regime: reset_all returns to the dense bucket");
        p.set_context_regime(335255);
        check(p.m1_obs == 0u && p.verify_obs[3] == 0u, "regime: reset_all clears the saved buckets");
        check_near(p.t_m1_ms, CostBasedDraftPlanner::kWave63VerifyMs[0], "regime: reset_all restores defaults");
    }

    // --- Wave-78 T2: T_m1 rescale fires only on a genuine > 1.5x shape shift ---------------
    {
        using hf::CostBasedDraftPlanner;
        using hf::DraftSource;
        // Healthy Wave-63 curve (C_verify[3] = 12.68 vs T_m1 = 8.68): T_m1 stays untouched.
        CostBasedDraftPlanner q;
        for (int i = 0; i < 10; ++i) q.record_outcome(DraftSource::Mtp, 3, 2, 1.3f, 12.68f, false);
        check_near(q.t_m1_ms, CostBasedDraftPlanner::kWave63VerifyMs[0],
                   "rescale: healthy Wave-63 curve leaves T_m1 untouched");
        // Sustained 30 ms verify[3] (> 1.5x the 1.46x shape) lifts T_m1 proportionally.
        for (int i = 0; i < 12; ++i) q.record_outcome(DraftSource::Mtp, 3, 2, 1.3f, 30.0f, false);
        check(q.t_m1_ms >= CostBasedDraftPlanner::M1_RESCALE_RATIO * 19.0f,
              "rescale: sustained > 1.5x shape shift lifts T_m1");
        check_near(q.verify_cost_ms[0], q.t_m1_ms, "rescale: verify_cost_ms[0] mirrors T_m1");
        // observe_verify_latency takes the same path.
        CostBasedDraftPlanner o;
        o.observe_verify_latency(3, 53.0f);  // first k=3 sample: cold-capture skip (> 25 ms, T_m1 < 15)
        for (int i = 0; i < 3; ++i) o.observe_verify_latency(3, 53.0f);
        check(o.t_m1_ms > CostBasedDraftPlanner::kWave63VerifyMs[0] + 10.0f,
              "rescale: observe_verify_latency also rescales T_m1 on a sustained shift");
        // k = 0 never rescales.
        const float m1_before = o.t_m1_ms;
        o.rescale_m1_after_verify_shift(0);
        check_near(o.t_m1_ms, m1_before, "rescale: k=0 is ignored");
    }

    if (g_fails == 0) {
        std::printf("ok\n");
        return 0;
    }
    std::printf("FAILED (%d)\n", g_fails);
    return 1;
}
