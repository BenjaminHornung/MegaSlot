#include "nemochonk_persist_early_exit.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace persist = nefon::nemochonk::persist;

static int g_passed = 0;
static int g_failed = 0;

static void check_impl(bool cond, const char* file, int line, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", file, line, expr);
        ++g_failed;
    } else {
        ++g_passed;
    }
}

namespace {

// Deterministic SplitMix64 PRNG for reproducible Monte Carlo audits.
struct TestRng {
    uint64_t state = 0;
    explicit TestRng(uint64_t seed) noexcept : state(seed) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    bool bernoulli(double p) noexcept {
        const double u =
            static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return u < p;
    }
};

// ============================================================================
// 1. ThinkBrakeMonitor Tests
// ============================================================================
void test_think_brake_monitor() {
    std::printf("--- ThinkBrakeMonitor ---\n");

    // Default config is strictly shadow/observation only.
    persist::ThinkBrakeMonitor shadow_mon;
    check_impl(!shadow_mon.config().enabled, __FILE__, __LINE__, "!shadow_mon.config().enabled");
    check_impl(shadow_mon.config().shadow_only, __FILE__, __LINE__, "shadow_mon.config().shadow_only");

    // Zero false triggers before min_think_tokens (default 32), even with margin = 0.0.
    for (uint32_t i = 0; i < 31; ++i) {
        const auto d = shadow_mon.observe(5.0, 5.0);
        check_impl(!d.would_trigger, __FILE__, __LINE__, "no trigger before min_think_tokens");
        check_impl(!d.should_exit, __FILE__, __LINE__, "no exit in shadow mode");
    }

    // Step 32: streak is 32 >= 4, so would_trigger flips true while should_exit stays false.
    const auto d32 = shadow_mon.observe(5.0, 4.9);
    check_impl(d32.would_trigger, __FILE__, __LINE__, "would_trigger at step 32");
    check_impl(!d32.should_exit, __FILE__, __LINE__, "shadow mode suppresses should_exit");
    check_impl(d32.shadow_only, __FILE__, __LINE__, "shadow_only flag set");

    // Active mode test with streak reset on genuine new subproblem spike.
    persist::ThinkBrakeConfig cfg{};
    cfg.enabled = true;
    cfg.shadow_only = false;
    cfg.margin_threshold = 0.50;
    cfg.ema_alpha = 0.25;
    cfg.min_think_tokens = 10;
    cfg.min_streak = 4;
    cfg.cgrs_prob_threshold = 0.90;
    cfg.cgrs_margin_threshold = 0.50;

    persist::ThinkBrakeMonitor mon(cfg);
    for (uint32_t i = 0; i < 9; ++i) {
        const auto d = mon.observe(10.0, 9.8);
        check_impl(!d.should_exit, __FILE__, __LINE__, "below min_think_tokens");
    }

    // Spike resets streak to 0!
    const auto spike = mon.observe(10.0, 4.0);
    check_impl(spike.low_margin_streak == 0, __FILE__, __LINE__, "spike resets streak");
    check_impl(!spike.should_exit, __FILE__, __LINE__, "no exit after spike");

    // Snapshot right after spike for rollback parity check.
    const auto snap = mon.snapshot();

    // 3 low-margin steps: streak = 3 < 4, must not exit yet.
    for (uint32_t i = 0; i < 3; ++i) {
        const auto d = mon.observe(10.0, 9.7);
        check_impl(d.low_margin_streak == i + 1, __FILE__, __LINE__, "streak increments");
        check_impl(!d.should_exit, __FILE__, __LINE__, "streak < min_streak");
    }

    // 4th low-margin step: triggers cleanly!
    const auto trigger = mon.observe(10.0, 9.6);
    check_impl(trigger.low_margin_streak == 4, __FILE__, __LINE__, "streak == 4");
    check_impl(trigger.would_trigger, __FILE__, __LINE__, "would_trigger on 4th low-margin step");
    check_impl(trigger.should_exit, __FILE__, __LINE__, "should_exit when active");

    // Bit-exact snapshot / restore parity check.
    const auto after_trigger = mon.snapshot();
    mon.restore(snap);
    const auto replayed_1 = mon.observe(10.0, 9.7);
    const auto replayed_2 = mon.observe(10.0, 9.7);
    const auto replayed_3 = mon.observe(10.0, 9.7);
    const auto replayed_4 = mon.observe(10.0, 9.6);
    const auto after_replay = mon.snapshot();
    (void)replayed_1;
    (void)replayed_2;
    (void)replayed_3;
    check_impl(replayed_4.should_exit, __FILE__, __LINE__, "replayed trigger matches");
    check_impl(after_replay.total_steps == after_trigger.total_steps, __FILE__, __LINE__, "snapshot total_steps exact");
    check_impl(after_replay.low_margin_streak == after_trigger.low_margin_streak, __FILE__, __LINE__, "snapshot streak exact");
    check_impl(after_replay.last_margin == after_trigger.last_margin, __FILE__, __LINE__, "snapshot last_margin exact");
    check_impl(after_replay.ema_margin == after_trigger.ema_margin, __FILE__, __LINE__, "snapshot ema_margin exact");
    check_impl(after_replay.triggered_ever == after_trigger.triggered_ever, __FILE__, __LINE__, "snapshot triggered_ever exact");

    // Non-finite input safety.
    const auto nan_d = mon.observe(std::numeric_limits<double>::quiet_NaN(), 1.0);
    check_impl(!nan_d.should_exit, __FILE__, __LINE__, "NaN does not trigger exit");
    check_impl(nan_d.low_margin_streak == 0, __FILE__, __LINE__, "NaN resets streak");

    // CGRS high-certainty wait-suppression tests.
    check_impl(mon.should_suppress_wait_token(0.95, 0.20, true), __FILE__, __LINE__, "CGRS suppresses Wait at high prob + small margin");
    check_impl(mon.should_suppress_wait_token(0.90, 0.50, true), __FILE__, __LINE__, "CGRS boundary inclusive");
    check_impl(!mon.should_suppress_wait_token(0.89, 0.20, true), __FILE__, __LINE__, "CGRS does not suppress when prob < 0.90");
    check_impl(!mon.should_suppress_wait_token(0.99, 0.80, true), __FILE__, __LINE__, "CGRS does not suppress when margin > threshold");
    check_impl(!mon.should_suppress_wait_token(0.99, 0.10, false), __FILE__, __LINE__, "CGRS does not suppress non-wait token");
    check_impl(!mon.should_suppress_wait_token(std::numeric_limits<double>::quiet_NaN(), 0.10, true), __FILE__, __LINE__, "CGRS NaN safe");

    // Reset clears state.
    mon.reset();
    const auto reset_snap = mon.snapshot();
    check_impl(reset_snap.total_steps == 0 && reset_snap.low_margin_streak == 0 && !reset_snap.has_observation,
               __FILE__, __LINE__, "reset clears state");
}

// ============================================================================
// 2. MtpAcceptAnomalyMonitor Tests
// ============================================================================
void test_mtp_accept_anomaly_monitor() {
    std::printf("--- MtpAcceptAnomalyMonitor ---\n");

    persist::MtpAnomalyConfig cfg{};
    cfg.window_size = 8;
    cfg.min_observations = 4;
    cfg.loop_accept_threshold = 0.90;
    cfg.loop_entropy_threshold = 0.25;
    cfg.difficulty_accept_threshold = 0.25;

    // Case A: Loop spike (accept ~0.98, entropy 0.05) -> LoopSuspected.
    persist::MtpAcceptAnomalyMonitor mon(cfg);
    persist::MtpAnomalyReport r{};
    for (int i = 0; i < 6; ++i) {
        r = mon.observe(49, 50, 0.05);
    }
    check_impl(r.state == persist::MtpAnomalyState::LoopSuspected, __FILE__, __LINE__, "loop spike detected as LoopSuspected");
    check_impl(std::fabs(r.mean_accept_rate - 0.98) < 1e-12, __FILE__, __LINE__, "mean_accept_rate == 0.98");
    check_impl(std::fabs(r.mean_entropy - 0.05) < 1e-12, __FILE__, __LINE__, "mean_entropy == 0.05");

    // Case B: High accept rate (0.98) with high entropy (1.5) -> Normal (not a loop).
    mon.reset();
    for (int i = 0; i < 6; ++i) {
        r = mon.observe(49, 50, 1.50);
    }
    check_impl(r.state == persist::MtpAnomalyState::Normal, __FILE__, __LINE__, "high accept + high entropy is Normal");

    // Case C: Difficulty collapse (accept 0.15) -> HighDifficulty.
    mon.reset();
    for (int i = 0; i < 6; ++i) {
        r = mon.observe(3, 20, 2.20);
    }
    check_impl(r.state == persist::MtpAnomalyState::HighDifficulty, __FILE__, __LINE__, "difficulty collapse detected as HighDifficulty");
    check_impl(std::fabs(r.mean_accept_rate - 0.15) < 1e-12, __FILE__, __LINE__, "mean_accept_rate == 0.15");

    // Case D: Healthy decaying accept rate over long reasoning (0.85 -> 0.35) -> Normal (no drift false-stop).
    mon.reset();
    const double rates[] = {0.85, 0.75, 0.65, 0.55, 0.50, 0.45, 0.40, 0.35};
    for (double rate : rates) {
        const uint32_t acc = static_cast<uint32_t>(std::llround(rate * 100.0));
        r = mon.observe(acc, 100, 0.80);
        check_impl(r.state == persist::MtpAnomalyState::Normal, __FILE__, __LINE__, "decaying valid accept rate stays Normal");
    }

    // Case E: Minimum observations guard.
    mon.reset();
    for (int i = 0; i < 3; ++i) {
        r = mon.observe(100, 100, 0.01);
        check_impl(r.state == persist::MtpAnomalyState::Normal, __FILE__, __LINE__, "below min_observations stays Normal");
    }
    r = mon.observe(100, 100, 0.01);
    check_impl(r.state == persist::MtpAnomalyState::LoopSuspected, __FILE__, __LINE__, "triggers at min_observations");
    // Snapshot / restore check.
    const auto snap = mon.snapshot();
    mon.observe(0, 100, 3.0);
    mon.restore(snap);
    const auto restored = mon.evaluate();
    check_impl(restored.state == persist::MtpAnomalyState::LoopSuspected, __FILE__, __LINE__, "snapshot restore recovers LoopSuspected");
}

// ============================================================================
// 3. BetaMixtureEValueStopper Mathematical Invariants & Monte Carlo Audit
// ============================================================================
void test_beta_mixture_e_value_stopper() {
    std::printf("--- BetaMixtureEValueStopper ---\n");

    const double alphas[] = {0.5, 1.0, 2.0};
    for (double a : alphas) {
        // Exact analytical check at m = 0: E_0 == 1.0.
        const double e0 = persist::BetaMixtureEValueStopper::e_value(0, 0, a);
        const double log_e0 = persist::BetaMixtureEValueStopper::log_e_value(0, 0, a);
        check_impl(std::fabs(log_e0) < 1e-15, __FILE__, __LINE__, "log E_0 == 0");
        check_impl(std::fabs(e0 - 1.0) < 1e-15, __FILE__, __LINE__, "E_0 == 1.0");

        // Symmetry: E(n1, n2) == E(n2, n1) and tie never stops.
        check_impl(std::fabs(persist::BetaMixtureEValueStopper::log_e_value(17, 5, a) -
                             persist::BetaMixtureEValueStopper::log_e_value(5, 17, a)) < 1e-12,
                   __FILE__, __LINE__, "symmetry E(n1,n2) == E(n2,n1)");
        check_impl(!persist::BetaMixtureEValueStopper::can_stop(100, 100, 0.05, 1, a),
                   __FILE__, __LINE__, "tie n1 == n2 never stops");

        // Monotonicity in lead S_m for fixed m = 40.
        double prev = persist::BetaMixtureEValueStopper::log_e_value(20, 20, a);
        for (uint64_t n1 = 21; n1 <= 40; ++n1) {
            const double cur = persist::BetaMixtureEValueStopper::log_e_value(n1, 40 - n1, a);
            check_impl(cur > prev, __FILE__, __LINE__, "strictly increasing in lead S_m");
            prev = cur;
        }
    }

    // Overflow safety at m = 50,000 and m = 100,000.
    {
        const double log_e_tie = persist::BetaMixtureEValueStopper::log_e_value(25000, 25000, 0.5);
        const double log_e_win = persist::BetaMixtureEValueStopper::log_e_value(25500, 24500, 0.5);
        const double log_e_100k = persist::BetaMixtureEValueStopper::log_e_value(50600, 49400, 0.5);
        check_impl(std::isfinite(log_e_tie), __FILE__, __LINE__, "log_e_value finite at m=50,000 tie");
        check_impl(std::isfinite(log_e_win), __FILE__, __LINE__, "log_e_value finite at m=50,000 win");
        check_impl(std::isfinite(log_e_100k), __FILE__, __LINE__, "log_e_value finite at m=100,000");
        check_impl(persist::BetaMixtureEValueStopper::can_stop(25600, 24400, 0.01, 1, 0.5),
                   __FILE__, __LINE__, "can_stop overflow-safe at m=50,000");
        check_impl(!persist::BetaMixtureEValueStopper::can_stop(25000, 25000, 0.05, 1, 0.5),
                   __FILE__, __LINE__, "tie does not stop at m=50,000");
        const double e_huge = persist::BetaMixtureEValueStopper::e_value(50000, 0, 0.5);
        check_impl(std::isinf(e_huge) && e_huge > 0.0, __FILE__, __LINE__, "e_value returns +inf cleanly on exp overflow");
    }

    // Exact martingale check: E_H0[E_m] == 1.0 by exact binomial enumeration for m = 1..16.
    double max_martingale_err = 0.0;
    for (uint32_t m = 1; m <= 16; ++m) {
        for (double a : alphas) {
            double log_coeff = -static_cast<double>(m) * persist::BetaMixtureEValueStopper::kLn2;
            double expectation = 0.0;
            for (uint32_t k = 0; k <= m; ++k) {
                const double log_binom =
                    std::lgamma(static_cast<double>(m) + 1.0) -
                    std::lgamma(static_cast<double>(k) + 1.0) -
                    std::lgamma(static_cast<double>(m - k) + 1.0);
                const double log_prob = log_binom + log_coeff;
                const double log_e = persist::BetaMixtureEValueStopper::log_e_value(k, m - k, a);
                expectation += std::exp(log_prob + log_e);
            }
            const double err = std::fabs(expectation - 1.0);
            if (err > max_martingale_err) {
                max_martingale_err = err;
            }
            check_impl(err < 1e-12, __FILE__, __LINE__, "exact martingale |E[E_m] - 1.0| < 1e-12");
        }
    }
    std::printf("  Max martingale error (m=1..16, alpha in {0.5,1,2}): %.3e\n", max_martingale_err);

    // min_lead_for_total consistency check.
    const uint64_t s10 = persist::BetaMixtureEValueStopper::min_lead_for_total(10, 0.05, 0.5);
    check_impl(s10 > 0, __FILE__, __LINE__, "min_lead_for_total(10, 0.05) > 0");
    {
        const uint64_t n1 = (10 + s10) / 2;
        const uint64_t n2 = (10 - s10) / 2;
        check_impl(persist::BetaMixtureEValueStopper::can_stop(n1, n2, 0.05, 1, 0.5),
                   __FILE__, __LINE__, "min_lead_for_total meets threshold");
        if (s10 > 2) {
            check_impl(!persist::BetaMixtureEValueStopper::can_stop(n1 - 1, n2 + 1, 0.05, 1, 0.5),
                       __FILE__, __LINE__, "min_lead_for_total is tight");
        }
    }
    check_impl(persist::BetaMixtureEValueStopper::min_lead_for_total(1, 0.05, 0.5) == 0,
               __FILE__, __LINE__, "m=1 cannot reach 1/0.05=20");

    // Multi-candidate evaluate_counts check.
    {
        const std::vector<uint32_t> counts = {2, 22, 3, 1};
        const auto res = persist::BetaMixtureEValueStopper::evaluate_counts(counts, 0.05, 5, 0.5);
        check_impl(res.leader_index == 1, __FILE__, __LINE__, "multi-candidate leader index");
        check_impl(res.runner_up_index == 2, __FILE__, __LINE__, "multi-candidate runner-up index");
        check_impl(res.n_lead == 22 && res.n_runner_up == 3, __FILE__, __LINE__, "multi-candidate counts");
        check_impl(res.pairwise_total == 25 && res.total_votes == 28, __FILE__, __LINE__, "multi-candidate totals");
        check_impl(res.can_stop, __FILE__, __LINE__, "multi-candidate stops decisively");
    }

    // Anytime-valid Type-I error Monte Carlo audit (Ville's inequality).
    // 20,000 trials of m = 1..200 under H_0: p = 0.5 at eps = 0.05.
    {
        constexpr int kTrials = 20000;
        constexpr int kHorizon = 200;
        constexpr double kEps = 0.05;
        TestRng rng(0xC0FFEE20261224ULL);
        int false_stops = 0;

        for (int t = 0; t < kTrials; ++t) {
            uint64_t n1 = 0;
            uint64_t n2 = 0;
            bool stopped = false;
            for (int m = 1; m <= kHorizon; ++m) {
                if (rng.bernoulli(0.5)) {
                    ++n1;
                } else {
                    ++n2;
                }
                const uint64_t lead = (n1 >= n2) ? n1 : n2;
                const uint64_t opp = (n1 >= n2) ? n2 : n1;
                if (persist::BetaMixtureEValueStopper::can_stop(lead, opp, kEps, 1, 0.5)) {
                    stopped = true;
                    break;
                }
            }
            if (stopped) {
                ++false_stops;
            }
        }
        const double fpr = static_cast<double>(false_stops) / static_cast<double>(kTrials);
        std::printf("  Ville Type-I audit (H0 p=0.5, 20000 trials, m<=200, eps=0.05): %d / %d = %.5f\n",
                    false_stops, kTrials, fpr);
        check_impl(fpr <= kEps, __FILE__, __LINE__, "empirical false-stop rate <= eps (0.05)");
    }

    // Power test under H_1: p = 0.80 (eps = 0.05) at m <= 40 and m <= 64 votes.
    {
        constexpr int kTrials = 10000;
        constexpr double kEps = 0.05;
        TestRng rng(0xBEEF20261224ULL);
        int detections_40 = 0;
        int detections_64 = 0;
        uint64_t stop_m_sum_40 = 0;
        uint64_t stop_m_sum_64 = 0;

        for (int t = 0; t < kTrials; ++t) {
            uint64_t n1 = 0;
            uint64_t n2 = 0;
            for (int m = 1; m <= 64; ++m) {
                if (rng.bernoulli(0.80)) {
                    ++n1;
                } else {
                    ++n2;
                }
                if (persist::BetaMixtureEValueStopper::can_stop(n1, n2, kEps, 1, 0.5)) {
                    if (m <= 40) {
                        ++detections_40;
                        stop_m_sum_40 += static_cast<uint64_t>(m);
                    }
                    ++detections_64;
                    stop_m_sum_64 += static_cast<uint64_t>(m);
                    break;
                }
            }
        }
        const double power_40 = static_cast<double>(detections_40) / static_cast<double>(kTrials);
        const double power_64 = static_cast<double>(detections_64) / static_cast<double>(kTrials);
        const double avg_stop_40 = (detections_40 > 0)
            ? static_cast<double>(stop_m_sum_40) / static_cast<double>(detections_40)
            : 0.0;
        const double avg_stop_64 = (detections_64 > 0)
            ? static_cast<double>(stop_m_sum_64) / static_cast<double>(detections_64)
            : 0.0;
        std::printf("  Power test (H1 p=0.80, 10000 trials, m<=40, eps=0.05): %d / %d = %.5f (avg stop m=%.2f)\n",
                    detections_40, kTrials, power_40, avg_stop_40);
        std::printf("  Power test (H1 p=0.80, 10000 trials, m<=64, eps=0.05): %d / %d = %.5f (avg stop m=%.2f)\n",
                    detections_64, kTrials, power_64, avg_stop_64);
        check_impl(power_40 > 0.85, __FILE__, __LINE__, "power > 0.85 under p=0.80 within m<=40");
        check_impl(power_64 > 0.95, __FILE__, __LINE__, "power > 0.95 under p=0.80 within m<=64");
    }
}

}  // namespace

int main() {
    test_think_brake_monitor();
    test_mtp_accept_anomaly_monitor();
    test_beta_mixture_e_value_stopper();

    std::printf("RESULT: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
