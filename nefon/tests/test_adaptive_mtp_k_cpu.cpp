#include "nemochonk_adaptive_mtp_k.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using hf::nemochonk::adaptive_mtp::AdaptiveMtpKConfig;
using hf::nemochonk::adaptive_mtp::AdaptiveMtpKController;
using hf::nemochonk::adaptive_mtp::expected_accepted_tokens;
using hf::nemochonk::adaptive_mtp::optimal_k;
using hf::nemochonk::adaptive_mtp::parse_adaptive_mtp_k_env;
using hf::nemochonk::adaptive_mtp::step_latency;
using hf::nemochonk::adaptive_mtp::step_throughput;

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

int sample_geometric_accepts(int drafted_k, double true_alpha, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    int acc = 0;
    for (int i = 0; i < drafted_k; ++i) {
        if (u01(rng) < true_alpha) {
            ++acc;
        } else {
            break;
        }
    }
    return acc;
}

struct SimResult {
    double speedup_vs_k6 = 0.0;
    double mean_k_tail = 0.0;
    double final_alpha_ema = 0.0;
    uint64_t switches = 0;
};

SimResult simulate_constant(double true_alpha, int steps, int seeds, int k_max = 6) {
    const AdaptiveMtpKConfig cfg{};
    double sum_speedup = 0.0;
    double sum_tail_k = 0.0;
    double sum_alpha = 0.0;
    uint64_t sum_sw = 0;

    for (int s = 0; s < seeds; ++s) {
        std::mt19937_64 rng(0x1337C0DEULL + static_cast<uint64_t>(s) * 997ULL);
        AdaptiveMtpKController ctrl(cfg);
        ctrl.reset(k_max);

        double adapt_tok = 0.0;
        double adapt_t = 0.0;
        double fixed_tok = 0.0;
        double fixed_t = 0.0;
        double tail_k = 0.0;
        int tail_n = 0;

        for (int i = 0; i < steps; ++i) {
            const int k = ctrl.current_k();
            const int acc = sample_geometric_accepts(k, true_alpha, rng);
            adapt_tok += static_cast<double>(1 + acc);
            adapt_t += step_latency(k, cfg);
            ctrl.observe_verify_step(k, acc);

            const int facc = sample_geometric_accepts(6, true_alpha, rng);
            fixed_tok += static_cast<double>(1 + facc);
            fixed_t += step_latency(6, cfg);

            if (i >= steps / 2) {
                tail_k += static_cast<double>(k);
                ++tail_n;
            }
        }
        const double adapt_tp = adapt_tok / adapt_t;
        const double fixed_tp = fixed_tok / fixed_t;
        sum_speedup += (adapt_tp / fixed_tp) - 1.0;
        sum_tail_k += tail_k / static_cast<double>(tail_n);
        sum_alpha += ctrl.alpha_ema();
        sum_sw += ctrl.k_switches();
    }

    SimResult out;
    out.speedup_vs_k6 = sum_speedup / static_cast<double>(seeds);
    out.mean_k_tail = sum_tail_k / static_cast<double>(seeds);
    out.final_alpha_ema = sum_alpha / static_cast<double>(seeds);
    out.switches = sum_sw / static_cast<uint64_t>(seeds);
    return out;
}

void test_curve_and_monotonicity() {
    const AdaptiveMtpKConfig cfg{};
    check(std::fabs(cfg.gamma - 0.7325) < 1e-9, "gamma == 0.7325");

    // Verify expected_accepted_tokens boundary behavior.
    check(std::fabs(expected_accepted_tokens(0, 0.5) - 1.0) < 1e-9, "E[L(0,0.5)] == 1");
    check(std::fabs(expected_accepted_tokens(6, 1.0) - 7.0) < 1e-9, "E[L(6,1.0)] == 7");
    check(std::fabs(expected_accepted_tokens(6, 0.0) - 1.0) < 1e-9, "E[L(6,0.0)] == 1");

    // Print K*(alpha) table for diagnostics and verify strict monotonicity.
    int prev_k = -1;
    bool mono = true;
    std::printf("K*(alpha) staircase (gamma=%.4f, c_base=%.2f, c_moe=%.2f, c_draft=%.2f):\n",
                cfg.gamma, cfg.c_base, cfg.c_moe, cfg.c_draft);
    for (int pct = 5; pct <= 98; ++pct) {
        const double a = static_cast<double>(pct) / 100.0;
        const int k = optimal_k(a, 6, cfg);
        if (k < prev_k) mono = false;
        if (k != prev_k) {
            const double gain = (step_throughput(k, a, cfg) / step_throughput(6, a, cfg) - 1.0) * 100.0;
            std::printf("  alpha=%.2f -> K*=%d (E[L]=%.3f, T=%.3f, vs K=6: %+.1f%%)\n",
                        a, k, expected_accepted_tokens(k, a), step_latency(k, cfg), gain);
            prev_k = k;
        }
    }
    check(mono, "K*(alpha) is monotonically non-decreasing across alpha in [0.05..0.98]");

    // Core-v6 calibrated checkpoints.
    const int k_hard = optimal_k(0.10, 6, cfg);
    const int k_de = optimal_k(0.468, 6, cfg);
    const int k_code = optimal_k(0.655, 6, cfg);
    const int k_cold = optimal_k(0.75, 6, cfg);
    const int k_easy = optimal_k(0.90, 6, cfg);
    check(k_hard == 0 || k_hard == 1, "K*(0.10) in {0, 1}");
    check(k_hard == 0, "K*(0.10) == 0");
    check(k_de == 1 || k_de == 2, "K*(0.468) in {1, 2}");
    check(k_code == 3 || k_code == 4, "K*(0.655) in {3, 4}");
    check(k_cold == 4 || k_cold == 5, "cold-start K*(0.75) in {4, 5}");
    check(k_easy == 6, "K*(0.90) == 6");

    // Analytical throughput gains vs fixed K=6.
    const double gain_de = step_throughput(k_de, 0.468, cfg) / step_throughput(6, 0.468, cfg) - 1.0;
    const double gain_code = step_throughput(k_code, 0.655, cfg) / step_throughput(6, 0.655, cfg) - 1.0;
    std::printf("  Analytical gain DE(0.468): %+.2f%% (K*=%d) | Code(0.655): %+.2f%% (K*=%d)\n",
                gain_de * 100.0, k_de, gain_code * 100.0, k_code);
    check(gain_de >= 0.20, "analytical DE(0.468) gain >= +20% vs fixed K=6");
    check(gain_code >= 0.10, "analytical Code(0.655) gain >= +10% vs fixed K=6");

    // Respect k_max clamping (e.g. k_max=3, k_max=0).
    check(optimal_k(0.95, 3, cfg) == 3, "optimal_k respects k_max=3");
    check(optimal_k(0.95, 0, cfg) == 0, "optimal_k respects k_max=0");
    // Above zero_draft_alpha=0.15, floor is k_min=1 even when K=0 has slightly higher utility.
    check(optimal_k(0.16, 6, cfg) >= 1, "optimal_k enforces k_min=1 when alpha >= 0.15");
}

void test_hysteresis_and_warmup() {
    AdaptiveMtpKConfig cfg{};
    cfg.warmup_steps = 4;
    cfg.hysteresis_steps = 2;
    AdaptiveMtpKController ctrl(cfg);
    ctrl.reset(6);

    check(ctrl.current_k() == 4, "cold-start current_k == 4 (alpha_init=0.75)");
    check(std::fabs(ctrl.alpha_ema() - 0.75) < 1e-9, "cold-start alpha_ema == 0.75");
    check(ctrl.step_count() == 0, "initial step_count == 0");
    check(ctrl.k_switches() == 0, "initial k_switches == 0");

    // Drive through warmup with strong acceptances -> reaches K>=5 in <= 6 steps.
    int k_after_6 = ctrl.current_k();
    for (int i = 0; i < 6; ++i) {
        k_after_6 = ctrl.observe_verify_step(ctrl.current_k(), ctrl.current_k());
    }
    check(k_after_6 == 6, "converges to K=6 within 6 all-accept steps");
    check(ctrl.step_count() == 6, "step_count == 6");
    check(ctrl.k_switches() >= 1, "k_switches recorded during warmup");

    // Single isolated zero-accept glitch after warmup must NOT immediately switch K
    // when hysteresis_steps == 2.
    ctrl.reset(6);
    for (int i = 0; i < 4; ++i) ctrl.observe_verify_step(ctrl.current_k(), ctrl.current_k());
    const int steady_k = ctrl.current_k();
    const uint64_t sw_before = ctrl.k_switches();
    const int after_one_glitch = ctrl.observe_verify_step(steady_k, 0);
    check(after_one_glitch == steady_k, "hysteresis blocks K oscillation on single glitch");
    check(ctrl.k_switches() == sw_before, "k_switches unchanged on single glitch");

    // Sustained zero-accepts break through hysteresis and lower K.
    for (int i = 0; i < 12; ++i) {
        ctrl.observe_verify_step(std::max(1, ctrl.current_k()), 0);
    }
    check(ctrl.current_k() < steady_k, "sustained rejections lower K past hysteresis");
    check(ctrl.k_switches() > sw_before, "k_switches incremented on sustained shift");

    // When parked at K=0, zero_probe_steps triggers recovery probe to K=1.
    ctrl.reset(6);
    for (int i = 0; i < 25 && ctrl.current_k() > 0; ++i) {
        ctrl.observe_verify_step(ctrl.current_k(), 0);
    }
    check(ctrl.current_k() == 0, "controller reaches K=0 on sustained 0% acceptance");
    int probed = 0;
    for (int i = 0; i < cfg.zero_probe_steps; ++i) {
        if (ctrl.observe_verify_step(0, 0) >= 1) {
            probed = 1;
            break;
        }
    }
    check(probed == 1, "K=0 emits recovery probe K=1 after zero_probe_steps");
}

void test_simulated_workloads() {
    const int steps = 400;
    const int seeds = 25;

    const SimResult de = simulate_constant(0.468, steps, seeds);
    const SimResult code = simulate_constant(0.655, steps, seeds);
    const SimResult easy = simulate_constant(0.900, steps, seeds);
    const SimResult hard = simulate_constant(0.100, steps, seeds);

    std::printf("Simulated %d steps x %d seeds vs fixed K=6:\n", steps, seeds);
    std::printf("  DE   (0.468): alpha_ema=%.3f mean_K=%.2f switches=%llu gain=%+.2f%%\n",
                de.final_alpha_ema, de.mean_k_tail,
                static_cast<unsigned long long>(de.switches), de.speedup_vs_k6 * 100.0);
    std::printf("  Code (0.655): alpha_ema=%.3f mean_K=%.2f switches=%llu gain=%+.2f%%\n",
                code.final_alpha_ema, code.mean_k_tail,
                static_cast<unsigned long long>(code.switches), code.speedup_vs_k6 * 100.0);
    std::printf("  Easy (0.900): alpha_ema=%.3f mean_K=%.2f switches=%llu gain=%+.2f%%\n",
                easy.final_alpha_ema, easy.mean_k_tail,
                static_cast<unsigned long long>(easy.switches), easy.speedup_vs_k6 * 100.0);
    std::printf("  Hard (0.100): alpha_ema=%.3f mean_K=%.2f switches=%llu gain=%+.2f%%\n",
                hard.final_alpha_ema, hard.mean_k_tail,
                static_cast<unsigned long long>(hard.switches), hard.speedup_vs_k6 * 100.0);

    check(de.speedup_vs_k6 >= 0.20, "simulated DE(0.468) gain >= +20% vs fixed K=6");
    check(code.speedup_vs_k6 >= 0.10, "simulated Code(0.655) gain >= +10% vs fixed K=6");
    check(easy.mean_k_tail >= 5.0, "simulated Easy(0.90) stays at K>=5");
    check(de.mean_k_tail >= 0.8 && de.mean_k_tail <= 2.3, "simulated DE(0.468) converges near K=1..2");
    check(code.mean_k_tail >= 1.8 && code.mean_k_tail <= 4.0, "simulated Code(0.655) converges near K=2..4");
    check(hard.mean_k_tail <= 0.5, "simulated Hard(0.10) stays near K=0");
    check(hard.speedup_vs_k6 >= 0.50, "simulated Hard(0.10) gain >= +50% vs fixed K=6");
}

void test_phase_transitions() {
    // Easy (0.90) -> Hard (0.10) -> Easy (0.90)
    AdaptiveMtpKController ctrl;
    ctrl.reset(6);

    auto run_phase = [&](double a, int n) -> double {
        std::mt19937_64 rng(0xFEEDFACEULL + static_cast<uint64_t>(a * 1000.0) + static_cast<uint64_t>(n));
        double sum_k = 0.0;
        int tail = std::max(1, n / 2);
        for (int i = 0; i < n; ++i) {
            const int k = ctrl.current_k();
            const int acc = sample_geometric_accepts(k, a, rng);
            ctrl.observe_verify_step(k, acc);
            if (i >= n - tail) sum_k += static_cast<double>(k);
        }
        return sum_k / static_cast<double>(tail);
    };

    const double k1 = run_phase(0.90, 80);
    const double k2 = run_phase(0.10, 80);
    const double k3 = run_phase(0.90, 140);
    std::printf("Phase transition Easy(0.90)->Hard(0.10)->Easy(0.90): mean_K=%.2f -> %.2f -> %.2f (switches=%llu)\n",
                k1, k2, k3, static_cast<unsigned long long>(ctrl.k_switches()));
    check(k1 >= 4.5, "phase 1 Easy reaches high K (>=4.5)");
    check(k2 <= 1.0, "phase 2 Hard drops to low K (<=1.0)");
    check(k3 >= 4.0, "phase 3 Easy recovers from K=0/1 back to high K (>=4.0)");
}

void test_env_parser() {
    hf::env::unset("NEFON_MTP_ADAPTIVE_K");
    check(!parse_adaptive_mtp_k_env(), "unset NEFON_MTP_ADAPTIVE_K -> false");

    hf::env::set("NEFON_MTP_ADAPTIVE_K", "0");
    check(!parse_adaptive_mtp_k_env(), "NEFON_MTP_ADAPTIVE_K=0 -> false");

    hf::env::set("NEFON_MTP_ADAPTIVE_K", "false");
    check(!parse_adaptive_mtp_k_env(), "NEFON_MTP_ADAPTIVE_K=false -> false");

    hf::env::set("NEFON_MTP_ADAPTIVE_K", "off");
    check(!parse_adaptive_mtp_k_env(), "NEFON_MTP_ADAPTIVE_K=off -> false");

    hf::env::set("NEFON_MTP_ADAPTIVE_K", "1");
    check(parse_adaptive_mtp_k_env(), "NEFON_MTP_ADAPTIVE_K=1 -> true");

    hf::env::set("NEFON_MTP_ADAPTIVE_K", "true");
    check(parse_adaptive_mtp_k_env(), "NEFON_MTP_ADAPTIVE_K=true -> true");

    hf::env::set("NEFON_MTP_ADAPTIVE_K", "on");
    check(parse_adaptive_mtp_k_env(), "NEFON_MTP_ADAPTIVE_K=on -> true");

    hf::env::set("NEFON_MTP_ADAPTIVE_K", "invalid");
    check(!parse_adaptive_mtp_k_env(), "NEFON_MTP_ADAPTIVE_K=invalid -> false");

    hf::env::unset("NEFON_MTP_ADAPTIVE_K");
}

}  // namespace

int main() {
    test_curve_and_monotonicity();
    test_hysteresis_and_warmup();
    test_simulated_workloads();
    test_phase_transitions();
    test_env_parser();

    std::printf("test_adaptive_mtp_k_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
