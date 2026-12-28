// CPU-only regression test for Wave-66 Track A: eliminating the 62% M=1 SpecDec leak.
// Reproduces:
//   1. Stacked AdaptiveMtpKController x CostBasedDraftPlanner deadlock (k=1 -> k=0 freeze & 16-step k=0 veto).
//   2. Phase-barrier trim at pos 0 inflating abstain_ema vs record_barrier_draft_ms().
//   3. Slow k=1 probe recovery / depressed-tail starvation in CostBasedDraftPlanner.
//   4. End-to-end 14-request mixed / V4-asymmetric / oscillating / all-good / all-hard Studio traces.
//   5. Preserved TVD=0 / existing EvictPlanner contracts (0% probe floor, cooldown, legacy mode).
//
// Pure LF, 0% GPU, no CUDA/HIP headers.
//   g++ -std=c++20 -O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Wall -Wextra -Werror -Inefon/include nefon/tests/test_w66_specdec_m1_leak_cpu.cpp

#include "evict_planner.hpp"
#include "nemochonk_adaptive_mtp_k.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

using hf::CostBasedDraftPlanner;
using hf::DraftSource;
using hf::nemochonk::adaptive_mtp::AdaptiveMtpKController;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void check_near(double got, double want, double tol, const char* msg) {
    ++g_checks;
    if (!(std::fabs(got - want) <= tol)) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s (got %.6f, want %.6f, tol %.2e)\n", msg, got, want, tol);
    }
}

// Legacy CostBasedDraftPlanner snapshot mimicking pre-Wave-66 defaults (pf=0.01, pc=12, slow 0.08 probe EMA).
struct LegacyPlanner {
    float v[8]     = {8.68f, 10.49f, 12.70f, 12.68f, 15.64f, 17.75f, 18.10f, 19.00f};
    float d[8]     = {0.0f, 1.50f, 1.85f, 2.20f, 2.55f, 2.90f, 3.25f, 3.60f};
    float prior[7] = {0.74f, 0.62f, 0.52f, 0.44f, 0.36f, 0.28f, 0.22f};
    float surv[7]  = {0.74f, 0.62f, 0.52f, 0.44f, 0.36f, 0.28f, 0.22f};
    uint32_t obs[7] = {};
    float t_m1 = 8.68f;
    float abstain = 0.08f;
    float elapsed = 0.0f;
    float probe_spent = 0.0f;
    int steps_since_probe = 0;

    void set_costs(const float* v_in, const float* d_in) {
        for (int k = 0; k < 8; ++k) {
            v[k] = v_in[k];
            d[k] = d_in[k];
        }
        t_m1 = v[0];
    }

    void reset_session() {
        for (int j = 0; j < 7; ++j) {
            surv[j] = prior[j];
            obs[j] = 0;
        }
        abstain = 0.08f;
        elapsed = 0.0f;
        probe_spent = 0.0f;
        steps_since_probe = 0;
    }

    float eff_surv(int j) const {
        const float n = static_cast<float>(std::min<uint32_t>(obs[j], 64u));
        return (2.0f * prior[j] + n * surv[j]) / (2.0f + n);
    }

    float util(int k) const {
        float e = 1.0f;
        float prev = 1.0f;
        for (int j = 0; j < k; ++j) {
            const float s = std::min(prev, eff_surv(j));
            prev = s;
            e += s;
        }
        const float et = abstain + (1.0f - abstain) * e;
        const float ec = abstain * (d[1] + t_m1) + (1.0f - abstain) * (d[k] + v[k]);
        return et / ec;
    }

    std::pair<int, bool> choose(int max_k) {
        ++steps_since_probe;
        const float u0 = 1.0f / t_m1;
        int bk = 0;
        float bu = u0;
        for (int k = 1; k <= max_k; ++k) {
            const float u = util(k);
            if (u > bu + 1e-6f) {
                bu = u;
                bk = k;
            }
        }
        if (bk > 0 || max_k <= 0) return {bk, false};
        const float oh = std::max(0.5f, (v[1] + d[1]) - t_m1);
        if (elapsed >= 25.0f && steps_since_probe >= 12 && (probe_spent + oh) <= 0.01f * elapsed) {
            steps_since_probe = 0;
            return {1, true};
        }
        return {0, false};
    }

    void record(int dk, int ak, float dm, float vm, bool is_probe) {
        for (int j = 0; j < dk; ++j) {
            const float o = (j < ak) ? 1.0f : 0.0f;
            surv[j] = std::clamp(0.08f * o + 0.92f * surv[j], 0.01f, 0.99f);
            ++obs[j];
        }
        abstain *= 0.92f;
        elapsed += dm + vm;
        if (is_probe) {
            const float ex = (dm + vm) - static_cast<float>(1 + ak) * t_m1;
            if (ex > 0.0f) probe_spent += ex;
        }
    }

    void record_m1(float ms) { elapsed += ms; }
};

struct TracePhase {
    int   tokens;
    float p_accept;
};

struct SimResult {
    int    spec_steps = 0;
    int    m1_steps   = 0;
    int    acc_tokens = 0;
    int    emitted    = 0;
    double elapsed_ms = 0.0;

    double m1_frac() const {
        const int tot = spec_steps + m1_steps;
        return (tot > 0) ? (static_cast<double>(m1_steps) / static_cast<double>(tot)) : 0.0;
    }
    double avg_acc() const {
        return (spec_steps > 0) ? (static_cast<double>(acc_tokens) / static_cast<double>(spec_steps)) : 0.0;
    }
    double tok_per_s() const {
        return (elapsed_ms > 0.0) ? (1000.0 * static_cast<double>(emitted) / elapsed_ms) : 0.0;
    }
};

SimResult run_trace_legacy(
    const std::vector<TracePhase>& phases,
    const float* v_cost,
    const float* d_cost,
    bool stack_adaptive_k,
    uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    SimResult sr;
    LegacyPlanner pl;
    pl.set_costs(v_cost, d_cost);
    for (int req = 0; req < 14; ++req) {
        pl.reset_session();
        AdaptiveMtpKController adapt;
        adapt.reset(6);
        int toks = 0;
        for (const auto& ph : phases) {
            const int end_t = toks + ph.tokens;
            while (toks < end_t) {
                const int cap = stack_adaptive_k ? std::min(6, adapt.current_k()) : 6;
                const auto [dk, is_probe] = (cap >= 1) ? pl.choose(cap) : std::pair<int, bool>{0, false};
                if (dk >= 1) {
                    int ak = 0;
                    for (int j = 0; j < dk; ++j) {
                        if (u01(rng) < ph.p_accept) ++ak;
                        else break;
                    }
                    pl.record(dk, ak, d_cost[dk], v_cost[dk], is_probe);
                    if (stack_adaptive_k) (void)adapt.observe_verify_step(dk, ak);
                    ++sr.spec_steps;
                    sr.acc_tokens += ak;
                    sr.emitted += 1 + ak;
                    sr.elapsed_ms += d_cost[dk] + v_cost[dk];
                    toks += 1 + ak;
                } else {
                    pl.record_m1(v_cost[0]);
                    if (stack_adaptive_k && adapt.current_k() == 0) {
                        (void)adapt.observe_verify_step(0, 0);
                    }
                    ++sr.m1_steps;
                    sr.emitted += 1;
                    sr.elapsed_ms += v_cost[0];
                    toks += 1;
                }
            }
        }
    }
    return sr;
}

SimResult run_trace_fixed(
    const std::vector<TracePhase>& phases,
    const float* v_cost,
    const float* d_cost,
    uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    SimResult sr;
    CostBasedDraftPlanner pl;
    pl.set_verify_cost_table(v_cost, 8);
    auto& mtp_st = pl.sources[static_cast<int>(DraftSource::Mtp)];
    for (int k = 1; k <= CostBasedDraftPlanner::MAX_K; ++k) {
        mtp_st.draft_ms[k] = d_cost[k];
    }
    for (int req = 0; req < 14; ++req) {
        pl.reset_session();
        // Fixed server policy: adaptive_mtp_k_active = adaptive_mtp_k_enabled && !use_evict_planner == false.
        const bool adaptive_mtp_k_active = false;
        int toks = 0;
        for (const auto& ph : phases) {
            const int end_t = toks + ph.tokens;
            while (toks < end_t) {
                const int cap = adaptive_mtp_k_active ? 0 : 6;
                const CostBasedDraftPlanner::Candidate cand[1] = {{DraftSource::Mtp, cap}};
                const auto dec = pl.choose_best(cand, 1, /*allow_probe=*/true);
                if (dec.source == DraftSource::Mtp && dec.k >= 1) {
                    const int dk = dec.k;
                    int ak = 0;
                    for (int j = 0; j < dk; ++j) {
                        if (u01(rng) < ph.p_accept) ++ak;
                        else break;
                    }
                    pl.record_outcome(DraftSource::Mtp, dk, ak, d_cost[dk], v_cost[dk], dec.is_probe);
                    ++sr.spec_steps;
                    sr.acc_tokens += ak;
                    sr.emitted += 1 + ak;
                    sr.elapsed_ms += d_cost[dk] + v_cost[dk];
                    toks += 1 + ak;
                } else {
                    pl.record_m1(v_cost[0]);
                    ++sr.m1_steps;
                    sr.emitted += 1;
                    sr.elapsed_ms += v_cost[0];
                    toks += 1;
                }
            }
        }
    }
    return sr;
}

void test_stacked_controller_deadlock() {
    std::printf("[1] Stacked AdaptiveMtpKController x CostBasedDraftPlanner deadlock\n");

    // Configure realistic elevated V4 + chain-1 cost curve and medium survival (s0=0.45..0.55).
    CostBasedDraftPlanner pl;
    const float v_v4[8] = {8.68f, 11.50f, 13.80f, 13.80f, 16.80f, 18.80f, 19.20f, 20.00f};
    pl.set_verify_cost_table(v_v4, 8);
    auto& st = pl.sources[static_cast<int>(DraftSource::Mtp)];
    st.draft_ms[1] = 2.20f;
    st.draft_ms[2] = 2.70f;
    st.draft_ms[3] = 3.20f;
    st.draft_ms[4] = 3.70f;
    st.draft_ms[5] = 4.20f;
    st.draft_ms[6] = 4.70f;
    st.abstain_ema = 0.08f;
    const float surv_mid[7] = {0.50f, 0.44f, 0.39f, 0.33f, 0.28f, 0.22f, 0.16f};
    for (int j = 0; j < 7; ++j) {
        st.surv_ema[j] = surv_mid[j];
        st.obs_cnt[j] = 40;
    }

    const float u0 = pl.baseline_utility();
    const float u_k1 = pl.utility(DraftSource::Mtp, 1);
    const float u_k3 = pl.utility(DraftSource::Mtp, 3);
    check(u_k1 < u0, "at mid-survival under V4+chain1, u(Mtp, k=1) < baseline u0");
    check(u_k3 > u0, "at exact same survival, u(Mtp, k=3) > baseline u0");

    // Reproduce stacking bug: adaptive controller dips to k=1 -> planner drops to k=0 -> controller freezes.
    AdaptiveMtpKController ctrl;
    ctrl.reset(6);
    for (int i = 0; i < 6; ++i) (void)ctrl.observe_verify_step(3, 0);
    check(ctrl.current_k() == 1, "AdaptiveMtpKController drops to k=1 after brief hard streak");

    pl.probe_budget_frac = 0.0f;  // disable probe to isolate pure selection decision
    const CostBasedDraftPlanner::Candidate c_stacked[1] = {{DraftSource::Mtp, ctrl.current_k()}};
    const auto d_stacked = pl.choose_best(c_stacked, 1, /*allow_probe=*/true);
    check(d_stacked.source == DraftSource::None && d_stacked.k == 0,
          "stacking k=1 cap tricks CostBasedDraftPlanner into k=0 (deadlock)");

    // Simulate legacy M=1 loop guard (only ticks when current_k() == 0): stays frozen at k=1 forever!
    for (int step = 0; step < 100; ++step) {
        if (ctrl.current_k() == 0) (void)ctrl.observe_verify_step(0, 0);
    }
    check(ctrl.current_k() == 1, "frozen AdaptiveMtpKController never escapes k=1 on M=1 steps");

    // Fixed policy: evict_planner owns K selection (no stacked cap), so k=3 beats u0 cleanly!
    const CostBasedDraftPlanner::Candidate c_fixed[1] = {{DraftSource::Mtp, 6}};
    const auto d_fixed = pl.choose_best(c_fixed, 1, /*allow_probe=*/true);
    check(d_fixed.source == DraftSource::Mtp && d_fixed.k >= 3 && d_fixed.k != 2,
          "fixed policy (evict_planner authoritative) selects amortizing k>=3 (never dominated k=2)");

    // Also verify k=0 veto reproduction: 12 misses drop AdaptiveMtpKController to 0 for 16 M=1 steps.
    for (int i = 0; i < 12; ++i) (void)ctrl.observe_verify_step(1, 0);
    check(ctrl.current_k() == 0, "AdaptiveMtpKController drops to k=0 on sustained misses");
    int vetoed_steps = 0;
    for (int s = 0; s < 16; ++s) {
        if (ctrl.current_k() == 0) {
            ++vetoed_steps;
            (void)ctrl.observe_verify_step(0, 0);
        }
    }
    check(vetoed_steps == 16 && ctrl.current_k() == 1,
          "legacy k=0 veto blocks MTP for 16 consecutive M=1 steps before probing k=1");
}

void test_barrier_draft_accounting() {
    std::printf("[2] Phase-barrier draft accounting vs genuine abstain\n");

    CostBasedDraftPlanner pl;
    const int mtp_i = static_cast<int>(DraftSource::Mtp);
    const float abs_before = pl.sources[mtp_i].abstain_ema;
    const float spent_before = pl.probe_spent_ms;
    const float elapsed_before = pl.elapsed_decode_ms;

    // Valid phase barrier at pos 0 ([/THINK], [EOS], [ARGS]) must NOT inflate abstain_ema or probe spend.
    pl.record_barrier_draft_ms(1.85f);
    check_near(pl.sources[mtp_i].abstain_ema, abs_before, 1e-6,
               "record_barrier_draft_ms leaves abstain_ema untouched");
    check_near(pl.probe_spent_ms, spent_before, 1e-6,
               "record_barrier_draft_ms leaves probe_spent_ms untouched");
    check_near(pl.elapsed_decode_ms, elapsed_before + 1.85f, 1e-4,
               "record_barrier_draft_ms credits elapsed_decode_ms");

    // Non-finite, negative, and huge spike inputs are ignored safely.
    const float el_after = pl.elapsed_decode_ms;
    pl.record_barrier_draft_ms(std::numeric_limits<float>::quiet_NaN());
    pl.record_barrier_draft_ms(std::numeric_limits<float>::infinity());
    pl.record_barrier_draft_ms(-2.0f);
    pl.record_barrier_draft_ms(999.0f);
    check_near(pl.elapsed_decode_ms, el_after, 1e-6,
               "record_barrier_draft_ms ignores NaN/Inf/negative/spike values");

    // Genuine confidence abstain still raises abstain_ema and charges probe spend when is_probe=true.
    pl.record_draft_only(DraftSource::Mtp, 0, 1.85f, /*is_probe=*/true);
    check(pl.sources[mtp_i].abstain_ema > abs_before + 0.05f,
          "genuine abstain raises abstain_ema");
    check_near(pl.probe_spent_ms, spent_before + 1.85f, 1e-4,
               "genuine probe abstain charges probe_spent_ms");
}

void test_probe_recovery_and_tail_lift() {
    std::printf("[3] Fast k=1 probe recovery, tail relaxation & contract preservation\n");

    CostBasedDraftPlanner pl;
    const int mtp_i = static_cast<int>(DraftSource::Mtp);
    check_near(pl.probe_budget_frac, 0.02f, 1e-6, "default probe_budget_frac == 0.02");
    check(pl.probe_cooldown == 8, "default probe_cooldown == 8");

    // Crush survival via 25 consecutive 0/3 misses so planner enters k=0.
    for (int i = 0; i < 25; ++i) {
        pl.record_outcome(DraftSource::Mtp, 3, 0, 2.20f, 12.68f, false);
    }
    check(pl.best_k_for_source(DraftSource::Mtp, 6) == 0,
          "25x (0/3) drops MTP cleanly to k=0");
    const float s0_crushed = pl.sources[mtp_i].surv_ema[0];
    const float s1_crushed = pl.sources[mtp_i].surv_ema[1];
    const float s2_crushed = pl.sources[mtp_i].surv_ema[2];

    // Zero probe budget enforces strict k=0 floor.
    {
        CostBasedDraftPlanner p0 = pl;
        p0.probe_budget_frac = 0.0f;
        const CostBasedDraftPlanner::Candidate c[1] = {{DraftSource::Mtp, 6}};
        const auto d = p0.choose_best(c, 1, /*allow_probe=*/true);
        check(d.source == DraftSource::None && d.k == 0,
              "probe_budget_frac=0 enforces strict k=0 floor");
    }

    // Failed k=1 probe keeps slow EMA (0.08), no tail lift, no cooldown fast-forward, charges overhead.
    {
        CostBasedDraftPlanner pf = pl;
        pf.t_m1_ms = 8.68f;
        pf.probe_spent_ms = 0.0f;
        pf.steps_since_probe = 0;
        pf.record_outcome(DraftSource::Mtp, 1, 0, 1.50f, 10.49f, /*is_probe=*/true);
        check_near(pf.sources[mtp_i].surv_ema[0], 0.92f * s0_crushed, 1e-5,
                   "failed probe uses slow 0.08 EMA");
        check_near(pf.sources[mtp_i].surv_ema[1], s1_crushed, 1e-6,
                   "failed probe does not lift tail surv_ema[1]");
        check(pf.steps_since_probe == 0, "failed probe does not fast-forward cooldown");
        check_near(pf.probe_spent_ms, (1.50f + 10.49f) - 8.68f, 1e-4,
                   "failed probe charges net overhead to probe_spent_ms");
    }

    // Cooldown contract: immediately after choose_best returns a probe, next step returns None.
    {
        CostBasedDraftPlanner pc = pl;
        pc.elapsed_decode_ms = 2000.0f;
        pc.probe_spent_ms = 0.0f;
        pc.steps_since_probe = pc.probe_cooldown;
        const CostBasedDraftPlanner::Candidate c[1] = {{DraftSource::Mtp, 6}};
        const auto d1 = pc.choose_best(c, 1, /*allow_probe=*/true);
        check(d1.source == DraftSource::Mtp && d1.k == 1 && d1.is_probe,
              "eligible probe selects k=1 with is_probe=true");
        const auto d2 = pc.choose_best(c, 1, /*allow_probe=*/true);
        check(d2.source == DraftSource::None && d2.k == 0,
              "cooldown blocks immediate back-to-back probe before outcome");
    }

    // Succeeded k=1 probe uses recovery EMA >= 0.30, lifts depressed tail safely, credits tokens,
    // and permits immediate follow-up confirmation probe.
    {
        CostBasedDraftPlanner ps = pl;
        ps.probe_spent_ms = 0.0f;
        ps.steps_since_probe = 0;
        ps.record_outcome(DraftSource::Mtp, 1, 1, 1.50f, 10.49f, /*is_probe=*/true);
        check_near(ps.sources[mtp_i].surv_ema[0], 0.30f * 1.0f + 0.70f * s0_crushed, 1e-5,
                   "successful probe applies 0.30 recovery EMA");
        check(ps.sources[mtp_i].surv_ema[1] > s1_crushed &&
                  ps.sources[mtp_i].surv_ema[2] > s2_crushed,
              "successful probe relaxes depressed tail surv_ema[1..2]");
        for (int j = 0; j < CostBasedDraftPlanner::MAX_K; ++j) {
            check(ps.sources[mtp_i].surv_ema[j] <= ps.sources[mtp_i].prior_surv[j] + 1e-6f &&
                      std::isfinite(ps.sources[mtp_i].surv_ema[j]),
                  "relaxed tail remains finite and bounded by prior_surv");
        }
        check_near(ps.probe_spent_ms, 0.0f, 1e-6,
                   "successful probe credits emitted tokens (0 probe spend)");
        check(ps.steps_since_probe == ps.probe_cooldown - 1,
              "successful probe arms immediate follow-up confirmation step");

        // Second successful probe recovers cleanly to amortizing width (k >= 3, never dominated k=2).
        ps.record_outcome(DraftSource::Mtp, 1, 1, 1.50f, 10.49f, /*is_probe=*/true);
        const CostBasedDraftPlanner::Candidate c[1] = {{DraftSource::Mtp, 6}};
        const auto d_rec = ps.choose_best(c, 1, /*allow_probe=*/false);
        check(d_rec.source == DraftSource::Mtp && d_rec.k >= 3 && d_rec.k != 2,
              "2 successful probes exit k=0 directly to amortizing k>=3 (never dominated k=2)");
    }

    // reset_session preserves learned costs while restoring priors & abstain_ema=0.08.
    {
        pl.record_m1(9.10f);
        const float learned_m1 = pl.t_m1_ms;
        pl.reset_session();
        check_near(pl.t_m1_ms, learned_m1, 1e-5, "reset_session preserves learned t_m1_ms");
        check_near(pl.sources[mtp_i].abstain_ema, CostBasedDraftPlanner::DEFAULT_MTP_ABSTAIN, 1e-6,
                   "reset_session restores DEFAULT_MTP_ABSTAIN");
        check(pl.best_k_for_source(DraftSource::Mtp, 6) >= 3,
              "reset_session restores k >= 3");
    }
}

void test_end_to_end_studio_traces() {
    std::printf("[4] End-to-end 14-request Studio traces (M=1 leak reduction & tok/s)\n");

    const float v_v4[8]     = {8.68f, 11.50f, 13.80f, 13.80f, 16.80f, 18.80f, 19.20f, 20.00f};
    const float d_chain1[8] = {0.0f, 1.80f, 3.30f, 4.80f, 6.30f, 7.80f, 9.30f, 10.80f};
    const float v_asym[8]   = {6.50f, 11.50f, 13.80f, 13.80f, 16.50f, 18.20f, 18.80f, 19.50f};
    const float d_def[8]    = {0.0f, 1.50f, 1.85f, 2.20f, 2.55f, 2.90f, 3.25f, 3.60f};

    // Trace A: mixed hard prose/tool-args -> easy code (V4 + chain-1).
    {
        const std::vector<TracePhase> ph = {{120, 0.25f}, {260, 0.80f}};
        const auto old_r = run_trace_legacy(ph, v_v4, d_chain1, /*stack_adaptive_k=*/true, 42u);
        const auto fix_r = run_trace_fixed(ph, v_v4, d_chain1, 42u);
        std::printf("    mixed V4+chain1 : old m1=%.1f%% tps=%.1f | fixed m1=%.1f%% tps=%.1f\n",
                    100.0 * old_r.m1_frac(), old_r.tok_per_s(),
                    100.0 * fix_r.m1_frac(), fix_r.tok_per_s());
        check(old_r.m1_frac() > 0.60, "reproduces >60% M=1 leak on legacy stacked V4+chain1 trace");
        check(fix_r.m1_frac() + 0.25 < old_r.m1_frac(), "fixed policy drops M=1 leak by >25 pp");
        check(fix_r.tok_per_s() > old_r.tok_per_s(), "fixed policy strictly increases tok/s");
    }

    // Trace B: asymmetric V4 layer-skip (M=1=6.5ms vs M=4=13.8ms) mixed high-accept trace.
    {
        const std::vector<TracePhase> ph = {{120, 0.25f}, {260, 0.88f}};
        const auto old_r = run_trace_legacy(ph, v_asym, d_def, /*stack_adaptive_k=*/true, 7u);
        const auto fix_r = run_trace_fixed(ph, v_asym, d_def, 7u);
        std::printf("    asym V4 skip    : old m1=%.1f%% tps=%.1f | fixed m1=%.1f%% tps=%.1f\n",
                    100.0 * old_r.m1_frac(), old_r.tok_per_s(),
                    100.0 * fix_r.m1_frac(), fix_r.tok_per_s());
        check(old_r.m1_frac() > 0.60, "reproduces >60% M=1 leak on asymmetric V4 trace");
        check(fix_r.m1_frac() + 0.20 < old_r.m1_frac(), "fixed policy cuts asymmetric V4 M=1 leak by >20 pp");
        check(fix_r.tok_per_s() > old_r.tok_per_s() + 5.0, "fixed policy adds >5 tok/s on asymmetric V4 trace");
    }

    // Trace C: oscillating hard/easy multi-round trace.
    {
        const std::vector<TracePhase> ph = {
            {60, 0.20f}, {120, 0.80f}, {60, 0.20f}, {120, 0.80f}, {60, 0.20f}, {120, 0.80f}
        };
        const auto old_r = run_trace_legacy(ph, v_v4, d_chain1, /*stack_adaptive_k=*/true, 13u);
        const auto fix_r = run_trace_fixed(ph, v_v4, d_chain1, 13u);
        std::printf("    oscillating     : old m1=%.1f%% tps=%.1f | fixed m1=%.1f%% tps=%.1f\n",
                    100.0 * old_r.m1_frac(), old_r.tok_per_s(),
                    100.0 * fix_r.m1_frac(), fix_r.tok_per_s());
        check(fix_r.m1_frac() + 0.25 < old_r.m1_frac(), "fixed policy cuts oscillating M=1 leak by >25 pp");
        check(fix_r.tok_per_s() > old_r.tok_per_s(), "fixed policy strictly increases oscillating tok/s");
    }

    // Trace D: all-good trace -> 0% M=1 leak.
    {
        const std::vector<TracePhase> ph = {{380, 0.85f}};
        const auto fix_r = run_trace_fixed(ph, v_v4, d_chain1, 99u);
        std::printf("    all-good 0.85   : fixed m1=%.1f%% acc=%.3f tps=%.1f\n",
                    100.0 * fix_r.m1_frac(), fix_r.avg_acc(), fix_r.tok_per_s());
        check(fix_r.m1_steps == 0, "all-good 0.85 trace has exact 0 M=1 steps");
        check(fix_r.avg_acc() > 2.0, "all-good 0.85 trace sustains high avg_acc > 2.0");
    }

    // Trace E: pure-noise all-hard trace -> worst-case overhead stays tightly bounded (< 5% tok/s delta).
    {
        const std::vector<TracePhase> ph = {{380, 0.20f}};
        const auto old_r = run_trace_legacy(ph, v_v4, d_chain1, /*stack_adaptive_k=*/true, 101u);
        const auto fix_r = run_trace_fixed(ph, v_v4, d_chain1, 101u);
        std::printf("    all-hard 0.20   : old m1=%.1f%% tps=%.1f | fixed m1=%.1f%% tps=%.1f\n",
                    100.0 * old_r.m1_frac(), old_r.tok_per_s(),
                    100.0 * fix_r.m1_frac(), fix_r.tok_per_s());
        check(fix_r.m1_frac() > 0.80, "all-hard 0.20 trace still drops to >80% M=1 protection");
        check(fix_r.tok_per_s() >= old_r.tok_per_s() * 0.94, "all-hard worst-case overhead stays bounded");
    }
}

}  // namespace

int main() {
    test_stacked_controller_deadlock();
    test_barrier_draft_accounting();
    test_probe_recovery_and_tail_lift();
    test_end_to_end_studio_traces();
    std::printf("SUMMARY: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails != 0 ? 1 : 0;
}
