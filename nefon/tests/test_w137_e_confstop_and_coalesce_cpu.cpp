#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

#include "nemochonk_w136_b_mtp_turbo.hpp"
#include "nemochonk_w134_e_threeway_draft_fusion.hpp"
#include "settings_registry.hpp"

namespace {

int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s\n", msg); \
        ++g_fail; \
    } else { \
        std::fprintf(stdout, "[PASS] %s\n", msg); \
    } \
} while (0)

// [SIM] Mirror of nemochonk_kernels.cuh::turbo_v3_gate_step_decision (bellman=false legacy path
// and bellman=true path) for CPU forensic simulation. Keep in sync with the kernel contract.
static inline int sim_gate_step_decision(
    int step_d, int k_steps, float prob, float& cum_prob, int32_t& n_emit,
    bool bellman_mode, float spec_min, float spec_chain1, float spec_chain2,
    float gate_a, float gate_b0, bool spec_always_d0 = false) noexcept
{
    cum_prob *= prob;
    if (!bellman_mode) {
        if (spec_min > 0.0f) {
            if (step_d == 0) {
                if (!spec_always_d0 && prob < spec_min) {
                    n_emit = 0;
                    return -1;
                }
                n_emit = step_d + 1;
                if (step_d + 1 >= k_steps || prob < spec_chain1) {
                    return 0;
                }
            } else if (step_d < 3) {
                if (prob < spec_chain2) {
                    return 0;
                }
                n_emit = step_d + 1;
                if (step_d + 1 >= k_steps) {
                    return 0;
                }
                if (step_d == 1) {
                    if (prob < spec_chain1) return 0;
                } else {
                    if (prob < 0.78f || cum_prob < 0.48f) return 0;
                }
            } else {
                if (prob < 0.65f) {
                    return 0;
                }
                n_emit = step_d + 1;
                if (step_d + 1 >= k_steps) {
                    return 0;
                }
                const float next_p_min = (step_d == 3) ? 0.82f : 0.85f;
                const float next_c_min = (step_d == 3) ? 0.42f : 0.36f;
                if (prob < next_p_min || cum_prob < next_c_min) {
                    return 0;
                }
            }
        } else {
            n_emit = step_d + 1;
            if (step_d + 1 >= k_steps) {
                return 0;
            }
        }
        return 1;
    }
    // Bellman mode
    if (!(spec_always_d0 && step_d == 0) && cum_prob < gate_a) {
        return 0;
    }
    n_emit = step_d + 1;
    const float tau_b = gate_b0 + 0.03f * static_cast<float>(step_d);
    if (step_d + 1 >= k_steps || cum_prob < tau_b) {
        return 0;
    }
    return 1;
}

struct SimResult {
    int rc = 0;
    int n_emit = 0;
    float cum = 1.0f;
    bool conf_stopped = false;
    bool would_continue_after_normal = false;
};

static bool step0_conf_bad(float p0, float tau) {
    return hf::nemochonk::w136b::should_conf_stop_step0(p0, tau);
}

static SimResult simulate_step0_k2_legacy(float p0, float tau,
                                          float spec_min=0.30f, float spec_chain1=0.85f, float spec_chain2=0.70f) {
    SimResult r{};
    r.cum = 1.0f;
    r.rc = sim_gate_step_decision(/*step_d=*/0, /*k_steps=*/2, p0, r.cum, r.n_emit,
                                  /*bellman_mode=*/false, spec_min, spec_chain1, spec_chain2,
                                  0.0f, 0.0f, /*spec_always_d0=*/false);
    r.would_continue_after_normal = (r.rc > 0); // continue to pass-2
    // W136-B conf-stop (same contract as kernel): only if normal gate would continue.
    if (r.would_continue_after_normal && tau > 0.0f && step0_conf_bad(p0, tau)) {
        r.conf_stopped = true;
    }
    return r;
}

static SimResult simulate_step0_k2_bellman(float p0, float tau,
                                           float gate_a=0.23f, float gate_b0=0.46f) {
    SimResult r{};
    r.cum = 1.0f;
    r.rc = sim_gate_step_decision(/*step_d=*/0, /*k_steps=*/2, p0, r.cum, r.n_emit,
                                  /*bellman_mode=*/true, 0.0f, 0.0f, 0.0f,
                                  gate_a, gate_b0, /*spec_always_d0=*/false);
    r.would_continue_after_normal = (r.rc > 0);
    if (r.would_continue_after_normal && tau > 0.0f && step0_conf_bad(p0, tau)) {
        r.conf_stopped = true;
    }
    return r;
}

void test_part_a_legacy_shadowing() {
    // [SIM] Real B4 MTP batch path uses bellman_mode=false with spec_min=0.30/spec_chain1=0.85/spec_chain2=0.70 defaults.
    // K=2, step 0: rc=-1 when p0 < spec_min; rc=0 when spec_min <= p0 < spec_chain1; rc=1 when p0 >= spec_chain1.
    // W136-B conf-stop only fires when rc>0 (normal gate would continue). Therefore tau=0.25 is dead:
    // p0<0.25 is already aborted by spec_min (0.30), and the continue window is [0.85,1.0].
    const float tau_live = 0.25f;
    int conf_stops = 0;
    int normal_continues = 0;
    // sweep representative p0 values
    const float probs[] = {0.0f, 0.10f, 0.20f, 0.249f, 0.25f, 0.30f, 0.50f, 0.84f, 0.85f, 0.90f, 0.99f};
    for (float p0 : probs) {
        auto r = simulate_step0_k2_legacy(p0, tau_live);
        if (r.would_continue_after_normal) ++normal_continues;
        if (r.conf_stopped) ++conf_stops;
    }
    CHECK(conf_stops == 0, "PartA: tau=0.25 is shadowed by legacy spec gates (0 conf-stops in sweep)");
    CHECK(normal_continues == 3, "PartA: only p0>=spec_chain1 (0.85) continue to pass-2 under legacy gate");

    // Specific boundaries.
    auto r_abort = simulate_step0_k2_legacy(0.20f, tau_live);
    CHECK(r_abort.rc == -1 && r_abort.n_emit == 0 && !r_abort.conf_stopped,
          "PartA: p0=0.20 < spec_min => legacy abort, conf-stop not counted");
    auto r_mid = simulate_step0_k2_legacy(0.50f, tau_live);
    CHECK(r_mid.rc == 0 && r_mid.n_emit == 1 && !r_mid.conf_stopped,
          "PartA: p0=0.50 accepted d0 but stopped by spec_chain1, conf-stop not counted");
    auto r_cont = simulate_step0_k2_legacy(0.90f, tau_live);
    CHECK(r_cont.rc == 1 && r_cont.n_emit == 1 && !r_cont.conf_stopped,
          "PartA: p0=0.90 continues and tau=0.25 does not stop it (tau below p0)");

    // For legacy gate, conf-stop is only useful when tau > spec_chain1 (continue threshold).
    auto r_useful = simulate_step0_k2_legacy(0.87f, 0.90f);
    CHECK(r_useful.rc == 1 && r_useful.conf_stopped,
          "PartA: tau=0.90 stops a marginal continue (p0=0.87 >= chain1 but < tau)");
    auto r_not_useful = simulate_step0_k2_legacy(0.87f, 0.40f);
    CHECK(r_not_useful.rc == 1 && !r_not_useful.conf_stopped,
          "PartA: tau=0.40 is still dead for legacy gate because continue threshold is spec_chain1=0.85");
}

void test_part_a_bellman_sim_gate_a_023() {
    // [SIM] Bellman mode (single-stream TurboChip v3), K=2, gate_a=0.23, gate_b0=0.46 (engine defaults).
    // step 0: if cum_prob < gate_a => rc=0 (stop, n_emit=0)
    //         else n_emit=1, tau_b = gate_b0 + 0.03*0 = 0.46
    //              if step+1>=k_steps? (1>=2 no) or cum_prob < tau_b => rc=0
    //              else rc=1 (continue)
    // So continue window is [max(gate_a, gate_b0), 1.0] = [0.46, 1.0].
    const float gate_a = 0.23f;
    const float gate_b0 = 0.46f;
    const float tau_live = 0.25f;

    // tau=0.25 is below continue threshold (0.46), so also dead in bellman mode.
    int conf_stops = 0;
    const float probs[] = {0.10f, 0.22f, 0.23f, 0.25f, 0.30f, 0.45f, 0.46f, 0.60f, 0.90f};
    for (float p0 : probs) {
        auto r = simulate_step0_k2_bellman(p0, tau_live, gate_a, gate_b0);
        if (r.conf_stopped) ++conf_stops;
    }
    CHECK(conf_stops == 0, "PartA bellman: tau=0.25 dead because continue threshold is gate_b0=0.46");

    // Recommended tau: must be > continue threshold (gate_b0=0.46 for K=2 step0).
    // tau=0.40 is still below 0.46 => dead.
    auto r40 = simulate_step0_k2_bellman(0.50f, 0.40f, gate_a, gate_b0);
    CHECK(r40.rc == 1 && !r40.conf_stopped, "PartA bellman: tau=0.40 still below gate_b0 continue threshold");
    // tau=0.50 catches p0 in [0.46, 0.50) where bellman would continue.
    auto r50 = simulate_step0_k2_bellman(0.48f, 0.50f, gate_a, gate_b0);
    CHECK(r50.rc == 1 && r50.conf_stopped, "PartA bellman: tau=0.50 stops marginal continue p0=0.48 (>=0.46 but <0.50)");
    auto r50b = simulate_step0_k2_bellman(0.55f, 0.50f, gate_a, gate_b0);
    CHECK(r50b.rc == 1 && !r50b.conf_stopped, "PartA bellman: tau=0.50 keeps p0=0.55");

    // Also show gate_a alone matters for the low end: p0 < 0.23 is stopped by gate_a.
    auto rlow = simulate_step0_k2_bellman(0.20f, 0.50f, gate_a, gate_b0);
    CHECK(rlow.rc == 0 && rlow.n_emit == 0 && !rlow.conf_stopped,
          "PartA bellman: p0<gate_a stopped by gate_a (not conf-stop)");
}

void test_part_a_recommended_tau_quantification() {
    // [SIM] Quantify recommended tau for B4 batch MTP (legacy gate) and bellman.
    // Legacy B4 (actual batch path): spec_min=0.30, spec_chain1=0.85, K=2.
    // Continue window: [0.85, 1.0]. tau must be in (0.85, 1.0) to have any effect.
    // tau=0.25/0.40/0.45 are all dead. Useful tau is ~0.88-0.92 (tightens marginal continues).
    const float legacy_probs[] = {0.86f, 0.87f, 0.88f, 0.89f, 0.90f, 0.91f, 0.92f, 0.95f};
    int stopped_25 = 0, stopped_40 = 0, stopped_45 = 0, stopped_90 = 0;
    for (float p0 : legacy_probs) {
        if (simulate_step0_k2_legacy(p0, 0.25f).conf_stopped) ++stopped_25;
        if (simulate_step0_k2_legacy(p0, 0.40f).conf_stopped) ++stopped_40;
        if (simulate_step0_k2_legacy(p0, 0.45f).conf_stopped) ++stopped_45;
        if (simulate_step0_k2_legacy(p0, 0.90f).conf_stopped) ++stopped_90;
    }
    CHECK(stopped_25 == 0, "PartA quant: tau=0.25 stops 0/8 marginal-continue slots (legacy)");
    CHECK(stopped_40 == 0, "PartA quant: tau=0.40 stops 0/8 marginal-continue slots (legacy)");
    CHECK(stopped_45 == 0, "PartA quant: tau=0.45 stops 0/8 marginal-continue slots (legacy)");
    CHECK(stopped_90 == 4, "PartA quant: tau=0.90 stops 4/8 marginal-continue slots (legacy, p0<0.90)");

    // Bellman B4-like hypothetical (gate_a=0.23, gate_b0=0.46): continue window [0.46,1.0].
    int b_stopped_25 = 0, b_stopped_40 = 0, b_stopped_45 = 0, b_stopped_50 = 0;
    const float bellman_probs[] = {0.30f, 0.40f, 0.45f, 0.47f, 0.50f, 0.60f, 0.80f, 0.95f};
    for (float p0 : bellman_probs) {
        if (simulate_step0_k2_bellman(p0, 0.25f, 0.23f, 0.46f).conf_stopped) ++b_stopped_25;
        if (simulate_step0_k2_bellman(p0, 0.40f, 0.23f, 0.46f).conf_stopped) ++b_stopped_40;
        if (simulate_step0_k2_bellman(p0, 0.45f, 0.23f, 0.46f).conf_stopped) ++b_stopped_45;
        if (simulate_step0_k2_bellman(p0, 0.50f, 0.23f, 0.46f).conf_stopped) ++b_stopped_50;
    }
    CHECK(b_stopped_25 == 0, "PartA quant bellman: tau=0.25 stops 0/8 (below gate_b0 continue threshold)");
    CHECK(b_stopped_40 == 0, "PartA quant bellman: tau=0.40 stops 0/8 (below gate_b0 continue threshold)");
    CHECK(b_stopped_45 == 0, "PartA quant bellman: tau=0.45 stops 0/8 (below gate_b0 continue threshold)");
    // p0=0.47 is the only one in continue window [0.46,1.0) with p0 < 0.50.
    CHECK(b_stopped_50 == 1, "PartA quant bellman: tau=0.50 stops exactly 1/8 (p0=0.47; continue threshold is gate_b0=0.46)");
}

void test_part_b_threeway_full_cover_flag_and_telemetry() {
    // W137-E: new flag helper exists and defaults to OFF when env unset.
    // (We don't mutate process env here; just verify the symbol compiles/links and returns a bool.)
    const bool enabled = hf::nemochonk::w134e::threeway_full_cover_skip_mtp_enabled();
    (void)enabled; // default OFF in clean env; but don't assert env-dependent value.
    CHECK(true, "PartB: threeway_full_cover_skip_mtp_enabled() callable (default OFF in clean env)");

    // Telemetry counter exists and resets.
    auto& tel = hf::nemochonk::w134e::threeway_telemetry();
    tel.full_cover_mtp_skipped_steps.store(7, std::memory_order_relaxed);
    CHECK(tel.full_cover_mtp_skipped_steps.load() == 7, "PartB: full_cover_mtp_skipped_steps counter stores/loads");
    tel.reset();
    CHECK(tel.full_cover_mtp_skipped_steps.load() == 0, "PartB: full_cover_mtp_skipped_steps reset to 0");
}

void test_part_b_full_cover_decision_sim() {
    // [SIM] Pure decision logic for W137-E full-cover skip.
    // Conditions: flag on + threeway fusion on + specsplice_skip_mtp_with_ema on + B<=4 +
    // specdepth_keep + ema_on + budget>=2*B + every active slot covered by SpecSplice(>=want_k,>=2)
    // OR SymbolTrie (W135-D gates pass, backoff not active, EMA>=floor, no MTP-high-conf, phase barrier >= want_k).
    struct Slot {
        int want_k = 2;
        int splice_k = 0;
        bool has_trie = true;
        bool force_toks = false;
        int backoff_remaining = 0;
        uint32_t drafted_tokens = 0;
        double ema = 0.75;
        bool mtp_prob_valid = false;
        double mtp_prob = 0.0;
        int trie_k_ok = 0; // after phase barrier
    };
    auto can_skip = [&](const Slot s[4], int B, int budget, bool flag, bool threeway, bool splice_ema, bool specdepth, bool ema_on) {
        if (!flag || !threeway || !splice_ema) return false;
        if (B <= 0 || B > 4 || !specdepth || !ema_on || budget < 2 * B) return false;
        for (int b = 0; b < B; ++b) {
            const Slot& x = s[b];
            if (x.want_k < 1) return false;
            if (x.splice_k >= 2 && x.splice_k >= x.want_k) continue;
            if (!x.has_trie || x.force_toks) return false;
            if (x.backoff_remaining > 0) return false;
            if (x.drafted_tokens >= 12 && x.ema < 0.60) return false;
            if (x.mtp_prob_valid && std::isfinite(x.mtp_prob) && x.mtp_prob >= 0.75) return false;
            if (x.trie_k_ok < 2 || x.trie_k_ok < x.want_k) return false;
        }
        return true;
    };

    Slot s[4];
    for (auto& x : s) { x.want_k = 2; x.splice_k = 0; x.trie_k_ok = 2; }
    CHECK(can_skip(s, 4, 8, true, true, true, true, true), "PartB sim: all slots trie-covered => skip");
    s[0].trie_k_ok = 1;
    CHECK(!can_skip(s, 4, 8, true, true, true, true, true), "PartB sim: one slot not fully covered => no skip");
    s[0].trie_k_ok = 2;
    s[1].splice_k = 3;
    s[1].trie_k_ok = 0;
    CHECK(can_skip(s, 4, 8, true, true, true, true, true), "PartB sim: mix SpecSplice+Trie full cover => skip");
    s[2].mtp_prob_valid = true; s[2].mtp_prob = 0.90;
    CHECK(!can_skip(s, 4, 8, true, true, true, true, true), "PartB sim: MTP-high-conf gate blocks skip");
    s[2].mtp_prob_valid = false;
    s[3].backoff_remaining = 2;
    CHECK(!can_skip(s, 4, 8, true, true, true, true, true), "PartB sim: backoff active blocks skip");
    s[3].backoff_remaining = 0;
    s[3].drafted_tokens = 20; s[3].ema = 0.50;
    CHECK(!can_skip(s, 4, 8, true, true, true, true, true), "PartB sim: EMA below floor blocks skip");
    s[3].ema = 0.75;
    CHECK(can_skip(s, 4, 8, false, true, true, true, true) == false, "PartB sim: flag off => no skip");
    CHECK(can_skip(s, 4, 8, true, false, true, true, true) == false, "PartB sim: threeway off => no skip");
    CHECK(can_skip(s, 4, 8, true, true, false, true, true) == false, "PartB sim: specsplice_skip_mtp_with_ema off => no skip");
}

void test_part_c_coalesce_telemetry_separation() {
    // [SIM] Mirror of W137-E telemetry separation logic.
    struct Ctrs {
        uint64_t total_us = 0; uint64_t n = 0;
        uint64_t q_us = 0; uint64_t qn = 0;
        uint64_t w_us = 0; uint64_t wn = 0;
        void add_total(double ms) { if (ms < 0) ms = 0; total_us += (uint64_t)(ms*1000.0); ++n; }
        void add_q(double ms) { if (ms < 0) ms = 0; q_us += (uint64_t)(ms*1000.0); ++qn; }
        void add_w(double ms) { if (ms < 0) ms = 0; w_us += (uint64_t)(ms*1000.0); ++wn; }
        double avg_total() const { return n ? (double(total_us)/1000.0)/double(n) : 0.0; }
        double avg_q() const { return qn ? (double(q_us)/1000.0)/double(qn) : 0.0; }
        double avg_w() const { return wn ? (double(w_us)/1000.0)/double(wn) : 0.0; }
    };

    // Scenario matching live symptom: requests waited 1388ms in queue (batch busy),
    // but actual coalesce window sleep was ~0ms (deadline already past).
    Ctrs c;
    const double queue_wait = 1388.4;
    const double window_sleep = 0.2; // deadline already past; wait_until returned immediately
    c.add_total(queue_wait); c.add_q(queue_wait); c.add_w(window_sleep);
    CHECK(std::fabs(c.avg_total() - 1388.4) < 1.0, "PartC: total/coalesce_wait_ms_avg preserves 1388ms (backward compat)");
    CHECK(std::fabs(c.avg_q() - 1388.4) < 1.0, "PartC: queue_wait_ms_avg reports full enqueue->admission wait");
    CHECK(c.avg_w() < 1.0, "PartC: coalesce_window_wait_ms_avg reports actual window sleep (~0ms), not queue wait");

    // Case 2: idle worker, 15ms coalesce window actually slept.
    Ctrs c2;
    c2.add_total(15.0); c2.add_q(15.0); c2.add_w(15.0);
    CHECK(std::fabs(c2.avg_q() - 15.0) < 0.1, "PartC: when idle, queue_wait == window_wait == 15ms");
    CHECK(std::fabs(c2.avg_w() - 15.0) < 0.1, "PartC: actual window sleep reported correctly");
}

void test_settings_registry_uniqueness() {
    const auto& defs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    seen.reserve(defs.size() * 2);
    for (const auto& d : defs) {
        CHECK(d.name && d.name[0], "registry: non-empty name");
        const bool dup = !seen.insert(std::string(d.name)).second;
        CHECK(!dup, (std::string("registry: unique key ") + d.name).c_str());
    }

    auto find_def = [&](const char* name) -> const hf::settings::Spec* {
        for (const auto& d : defs) if (std::strcmp(d.name, name) == 0) return &d;
        return nullptr;
    };

    const auto* tau = find_def("NEFON_B4_MTP_CONF_STOP_TAU");
    CHECK(tau != nullptr, "registry: has NEFON_B4_MTP_CONF_STOP_TAU");
    if (tau) {
        CHECK(std::strcmp(tau->default_value, "0.0") == 0, "registry: conf-stop tau default 0.0");
    }

    const auto* full_cover = find_def("NEFON_B4_THREEWAY_FULL_COVER_SKIP_MTP");
    CHECK(full_cover != nullptr, "registry: has NEFON_B4_THREEWAY_FULL_COVER_SKIP_MTP");
    if (full_cover) {
        CHECK(full_cover->type == hf::settings::Type::Bool, "registry: full-cover skip is Bool");
        CHECK(std::strcmp(full_cover->default_value, "0") == 0, "registry: full-cover skip default OFF");
    }

    CHECK(find_def("NEFON_B4_THREEWAY_DRAFT_FUSION") != nullptr, "registry: has NEFON_B4_THREEWAY_DRAFT_FUSION");
    CHECK(find_def("NEFON_B4_THREEWAY_EMA_FLOOR") != nullptr, "registry: has NEFON_B4_THREEWAY_EMA_FLOOR");
}

void test_part_a_w136b_helpers_still_ok() {
    // Sanity: existing W136-B conf-stop helper contract unchanged.
    CHECK(!hf::nemochonk::w136b::conf_stop_enabled(0.0f), "W136-B helper: default OFF");
    CHECK(hf::nemochonk::w136b::conf_stop_enabled(0.25f), "W136-B helper: enabled at 0.25");
    CHECK(hf::nemochonk::w136b::should_conf_stop_step0(0.20f, 0.25f), "W136-B helper: 0.20 < 0.25 stops");
    CHECK(!hf::nemochonk::w136b::should_conf_stop_step0(0.30f, 0.25f), "W136-B helper: 0.30 >= 0.25 continues");
}

} // namespace

int main() {
    test_part_a_legacy_shadowing();
    test_part_a_bellman_sim_gate_a_023();
    test_part_a_recommended_tau_quantification();
    test_part_b_threeway_full_cover_flag_and_telemetry();
    test_part_b_full_cover_decision_sim();
    test_part_c_coalesce_telemetry_separation();
    test_settings_registry_uniqueness();
    test_part_a_w136b_helpers_still_ok();

    if (g_fail == 0) {
        std::fprintf(stdout, "[PASS] test_w137_e_confstop_and_coalesce_cpu: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_w137_e_confstop_and_coalesce_cpu: %d failures\n", g_fail);
    return 1;
}
