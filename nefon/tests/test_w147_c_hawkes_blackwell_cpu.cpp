// Wave-147-C CPU Verification Suite:
//   Pillar 1 — ZOOM24-3 Exact Hawkes Self-Exciting Avalanche Governor (1D & 2D)
//   Pillar 2 — V22-C Vector-Valued Blackwell Approachability 4D Multi-SLA :4481 Controller
//   Pillar 3 — Lock-free advisory telemetry state & default-OFF settings contract
//
// Compile with -UNDEBUG -Wall -Wextra -Werror -Wpedantic (g++ ASan/UBSan & clang++ -O3).

#include "nemochonk_w147_c_hawkes_blackwell_gov.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace w147c = hf::nemochonk::w147c;

static double quantile_sorted(const std::vector<double>& vals, double q) {
    if (vals.empty()) return 0.0;
    const std::size_t idx = std::min(
        vals.size() - 1,
        static_cast<std::size_t>(std::floor(q * static_cast<double>(vals.size()))));
    return vals[idx];
}

struct SimGovSummary {
    double n_branch = 0.0;
    std::size_t n_events = 0;
    double blind_p999 = 0.0;
    double blind_ovf_pct = 0.0;
    std::size_t blind_ovf = 0;
    double cap_p999 = 0.0;
    double cap_ovf_pct = 0.0;
    std::size_t cap_ovf = 0;
    double hawk_p999 = 0.0;
    double hawk_ovf_pct = 0.0;
    std::size_t hawk_ovf = 0;
    double hawk_thr_pct = 0.0;
    double hawk_adm_pct = 0.0;
};

static SimGovSummary run_governor_regime(const std::vector<double>& events,
                                         double n_branch,
                                         double service_rate = 7.5,
                                         double q_crit = 12.0,
                                         double beta_gov = 4.0,
                                         std::size_t pois_cap = 11) {
    double q_blind = 0.0, q_cap = 0.0;
    double t_prev = 0.0;
    std::deque<double> win_cap;
    std::vector<double> hb, hc, hh;
    hb.reserve(events.size());
    hc.reserve(events.size());
    hh.reserve(events.size());
    std::size_t ovf_blind = 0, ovf_cap = 0;

    w147c::GateConfig cfg{};
    cfg.mu_ref = w147c::kHawkesDefaultMu;
    cfg.beta_gov = beta_gov;
    cfg.alpha_gov = 0.80 * beta_gov;
    cfg.service_rate = service_rate;
    cfg.q_crit = q_crit;
    cfg.lam_thresh = w147c::kHawkesDefaultLamThresh;
    cfg.n_thresh = w147c::kHawkesDefaultNThresh;
    w147c::HawkesAvalancheGovernor gov(cfg);

    for (double t : events) {
        const double dt = t - t_prev;
        q_blind = std::max(0.0, q_blind - service_rate * dt) + 1.0;
        hb.push_back(q_blind);
        if (q_blind > q_crit) ++ovf_blind;

        q_cap = std::max(0.0, q_cap - service_rate * dt);
        while (!win_cap.empty() && t - win_cap.front() > 1.0) win_cap.pop_front();
        if (win_cap.size() >= pois_cap) {
            q_cap += 0.30;
        } else {
            q_cap += 1.0;
        }
        win_cap.push_back(t);
        hc.push_back(q_cap);
        if (q_cap > q_crit) ++ovf_cap;

        const w147c::GateDecision dec = gov.admit_or_defer(t, 1.0);
        hh.push_back(dec.queue_after);
        t_prev = t;
    }

    std::sort(hb.begin(), hb.end());
    std::sort(hc.begin(), hc.end());
    std::sort(hh.begin(), hh.end());
    const double inv_n = 100.0 / static_cast<double>(std::max<std::size_t>(1, events.size()));

    SimGovSummary s{};
    s.n_branch = n_branch;
    s.n_events = events.size();
    s.blind_p999 = quantile_sorted(hb, 0.999);
    s.blind_ovf = ovf_blind;
    s.blind_ovf_pct = static_cast<double>(ovf_blind) * inv_n;
    s.cap_p999 = quantile_sorted(hc, 0.999);
    s.cap_ovf = ovf_cap;
    s.cap_ovf_pct = static_cast<double>(ovf_cap) * inv_n;
    s.hawk_p999 = quantile_sorted(hh, 0.999);
    s.hawk_ovf = static_cast<std::size_t>(gov.overflow_count());
    s.hawk_ovf_pct = static_cast<double>(gov.overflow_count()) * inv_n;
    s.hawk_thr_pct = static_cast<double>(gov.throttle_count()) * inv_n;
    s.hawk_adm_pct = gov.admitted_work() * inv_n;
    return s;
}

static void test_hawkes_math_and_mle() {
    w147c::SplitMix64 rng(0x147C0001ULL);
    const double horizon_chk = 60.0;
    const auto ev_chk = w147c::hawkes_simulate_1d(rng, 0.8, 1.6, 2.5, horizon_chk);
    assert(ev_chk.size() >= 20);

    double max_ll_diff = 0.0;
    double max_grad_diff = 0.0;
    struct ParamTriple { double mu, alpha, beta; };
    const ParamTriple triples[3] = {{0.8, 1.6, 2.5}, {1.2, 0.9, 3.0}, {0.5, 2.0, 2.6}};
    for (const auto& tp : triples) {
        const auto lg = w147c::hawkes_loglik_and_grad_1d(ev_chk, horizon_chk, tp.mu, tp.alpha, tp.beta);
        const double ll_bf = w147c::hawkes_loglik_brute_1d(ev_chk, horizon_chk, tp.mu, tp.alpha, tp.beta);
        const double ll_diff = std::abs(lg.loglik - ll_bf);
        max_ll_diff = std::max(max_ll_diff, ll_diff);
        assert(ll_diff < 1e-10);

        constexpr double h = 1e-6;
        const double fd_m = (w147c::hawkes_loglik_brute_1d(ev_chk, horizon_chk, tp.mu + h, tp.alpha, tp.beta) -
                             w147c::hawkes_loglik_brute_1d(ev_chk, horizon_chk, tp.mu - h, tp.alpha, tp.beta)) / (2.0 * h);
        const double fd_a = (w147c::hawkes_loglik_brute_1d(ev_chk, horizon_chk, tp.mu, tp.alpha + h, tp.beta) -
                             w147c::hawkes_loglik_brute_1d(ev_chk, horizon_chk, tp.mu, tp.alpha - h, tp.beta)) / (2.0 * h);
        const double fd_b = (w147c::hawkes_loglik_brute_1d(ev_chk, horizon_chk, tp.mu, tp.alpha, tp.beta + h) -
                             w147c::hawkes_loglik_brute_1d(ev_chk, horizon_chk, tp.mu, tp.alpha, tp.beta - h)) / (2.0 * h);
        max_grad_diff = std::max({max_grad_diff, std::abs(lg.g_mu - fd_m), std::abs(lg.g_alpha - fd_a), std::abs(lg.g_beta - fd_b)});
        assert(std::abs(lg.g_mu - fd_m) < 1e-5);
        assert(std::abs(lg.g_alpha - fd_a) < 1e-5);
        assert(std::abs(lg.g_beta - fd_b) < 1e-5);
    }

    // Online recursion vs brute-force compensator & intensity.
    w147c::HawkesOnline1D online(w147c::HawkesParams1D{0.8, 1.6, 2.5});
    const auto dls = w147c::hawkes_time_rescaling_increments(ev_chk, 0.8, 1.6, 2.5);
    assert(dls.size() == ev_chk.size());
    double cum_vec = 0.0;
    double max_comp_err = 0.0;
    for (std::size_t i = 0; i < ev_chk.size(); ++i) {
        const auto step = online.observe(ev_chk[i]);
        cum_vec += dls[i];
        const double bf = w147c::hawkes_compensator_brute(ev_chk, ev_chk[i], 0.8, 1.6, 2.5);
        max_comp_err = std::max(max_comp_err, std::abs(step.cum_compensator - bf));
        max_comp_err = std::max(max_comp_err, std::abs(cum_vec - bf));
    }
    assert(max_comp_err < 1e-11);

    // Planted MLE recovery & Time-Rescaling KS test.
    const double t_mle = 600.0;
    const double mu_t = 0.8, alpha_t = 1.95, beta_t = 2.6;
    const double n_true = alpha_t / beta_t;
    const auto ev_mle = w147c::hawkes_simulate_1d(rng, mu_t, alpha_t, beta_t, t_mle);
    const auto p_mle = w147c::hawkes_mle_1d(ev_mle, t_mle);
    const double n_hat = p_mle.branching_ratio();
    assert(std::abs(n_hat - n_true) < 0.12);
    assert(std::abs(p_mle.mu - mu_t) < 0.25);

    auto to_u = [](const std::vector<double>& xs) {
        std::vector<double> u;
        u.reserve(xs.size());
        for (double dl : xs) u.push_back(1.0 - std::exp(-dl));
        return u;
    };
    const auto ks_true = w147c::ks_uniform_test(to_u(w147c::hawkes_time_rescaling_increments(ev_mle, mu_t, alpha_t, beta_t)));
    const auto ks_mle = w147c::ks_uniform_test(to_u(w147c::hawkes_time_rescaling_increments(ev_mle, p_mle.mu, p_mle.alpha, p_mle.beta)));
    const double lam_pois = static_cast<double>(ev_mle.size()) / t_mle;
    const auto ks_pois = w147c::ks_uniform_test(to_u(w147c::hawkes_time_rescaling_increments(ev_mle, lam_pois, 0.0, 1.0)));
    assert(ks_true.p_value > 0.05);
    assert(ks_mle.p_value > 0.05);
    assert(ks_pois.p_value < 1e-6);

    // 2D mutually exciting (prefill, tool_retry) verification + supercritical check.
    w147c::HawkesParams2D p2{};
    const auto sp2 = w147c::hawkes_spectral_radius_2d(p2);
    assert(!sp2.supercritical && sp2.spectral_radius < 1.0);
    std::array<double, 2> theo_mean{};
    assert(w147c::hawkes_theoretical_mean_2d(p2, theo_mean));

    const double t_2d = 800.0;
    const auto ev2 = w147c::hawkes_simulate_2d(rng, p2, t_2d);
    std::size_t c0 = 0, c1 = 0;
    w147c::HawkesOnline2D h2(p2);
    for (const auto& e : ev2) {
        if (e.ch == 0) ++c0; else ++c1;
        const auto s2 = h2.observe(e.t, e.ch);
        assert(std::isfinite(s2.total_lambda_pre) && s2.total_lambda_pre > 0.0);
    }
    const double emp0 = static_cast<double>(c0) / t_2d;
    const double emp1 = static_cast<double>(c1) / t_2d;
    assert(std::abs(emp0 - theo_mean[0]) / theo_mean[0] < 0.15);
    assert(std::abs(emp1 - theo_mean[1]) / theo_mean[1] < 0.15);

    w147c::HawkesParams2D p2_sup = p2;
    p2_sup.alpha = {{{{2.0, 1.5}}, {{1.5, 2.0}}}};
    const auto sp2_sup = w147c::hawkes_spectral_radius_2d(p2_sup);
    assert(sp2_sup.supercritical && sp2_sup.spectral_radius > 1.0);

    // Supercritical fail-closed gate check (n_hat >= 0.99).
    w147c::HawkesAvalancheGovernor gov_sup{};
    const auto dec_sup = gov_sup.admit_or_defer(0.5, 1.0, 0.995);
    assert(dec_sup.supercritical_fail_closed);
    assert(dec_sup.action == w147c::GateAction::PaceDefer);
    assert(dec_sup.admit_frac == 0.0);
    assert(dec_sup.wait_ms >= 250.0);
    assert(std::isfinite(dec_sup.expected_burst));

    std::printf(
        "HAWKES_MATH max_ll_diff=%.3e max_grad_diff=%.3e max_comp_err=%.3e "
        "MLE(mu=%.3f,a=%.3f,b=%.3f,n=%.3f) KS_true=(D=%.4f,p=%.4f) KS_mle=(D=%.4f,p=%.4f) "
        "KS_pois=(D=%.4f,p=%.3e) 2D_rho=%.4f emp=(%.3f,%.3f) theo=(%.3f,%.3f) sup_rho=%.4f\n",
        max_ll_diff, max_grad_diff, max_comp_err,
        p_mle.mu, p_mle.alpha, p_mle.beta, n_hat,
        ks_true.d_stat, ks_true.p_value,
        ks_mle.d_stat, ks_mle.p_value,
        ks_pois.d_stat, ks_pois.p_value,
        sp2.spectral_radius, emp0, emp1, theo_mean[0], theo_mean[1], sp2_sup.spectral_radius);
}

static void test_hawkes_avalanche_sweep_and_latency() {
    w147c::SplitMix64 rng(0x147C0002ULL);
    const double lam_target = 4.0;
    const double beta_sweep = 4.0;
    const double t_gov = 1500.0;
    const double regimes[5] = {0.0, 0.65, 0.80, 0.85, 0.92};

    std::vector<double> pois_events;
    for (double n_br : regimes) {
        const double mu_s = lam_target * (1.0 - n_br);
        const double alpha_s = n_br * beta_sweep;
        const auto ev_s = w147c::hawkes_simulate_1d(rng, mu_s, alpha_s, beta_sweep, t_gov);
        const auto s = run_governor_regime(ev_s, n_br);
        assert(s.hawk_ovf == 0);
        if (n_br == 0.0) {
            assert(s.hawk_thr_pct < 2.0);
            pois_events = ev_s;
        }
        std::printf(
            "HAWKES_SWEEP_1D n=%.2f ev=%zu blind_p999=%.3f blind_ovf=%.2f%%(%zu) "
            "cap_p999=%.3f cap_ovf=%.2f%%(%zu) hawk_p999=%.3f hawk_ovf=%.2f%%(%zu) "
            "hawk_thr=%.2f%% hawk_adm=%.2f%%\n",
            s.n_branch, s.n_events, s.blind_p999, s.blind_ovf_pct, s.blind_ovf,
            s.cap_p999, s.cap_ovf_pct, s.cap_ovf, s.hawk_p999, s.hawk_ovf_pct, s.hawk_ovf,
            s.hawk_thr_pct, s.hawk_adm_pct);
    }

    // 2D coupled sweep (rho = 0.72 and rho = 0.88).
    struct Regime2D { double rho_label; w147c::HawkesParams2D p; };
    const Regime2D r2d[2] = {
        {0.72, w147c::HawkesParams2D{{{0.56, 0.56}}, {{{{1.44, 1.44}}, {{1.44, 1.44}}}}, {{{{4.0, 4.0}}, {{4.0, 4.0}}}}}},
        {0.88, w147c::HawkesParams2D{{{0.24, 0.24}}, {{{{1.76, 1.76}}, {{1.76, 1.76}}}}, {{{{4.0, 4.0}}, {{4.0, 4.0}}}}}},
    };
    for (const auto& r : r2d) {
        const auto sp = w147c::hawkes_spectral_radius_2d(r.p);
        assert(!sp.supercritical);
        const auto ev2 = w147c::hawkes_simulate_2d(rng, r.p, 1000.0);
        std::vector<double> ts;
        ts.reserve(ev2.size());
        for (const auto& e : ev2) ts.push_back(e.t);
        const auto s = run_governor_regime(ts, sp.spectral_radius);
        assert(s.hawk_ovf == 0);
        std::printf(
            "HAWKES_SWEEP_2D rho=%.4f ev=%zu blind_p999=%.3f blind_ovf=%.2f%%(%zu) "
            "cap_p999=%.3f cap_ovf=%.2f%%(%zu) hawk_p999=%.3f hawk_ovf=%.2f%%(%zu) "
            "hawk_thr=%.2f%% hawk_adm=%.2f%%\n",
            sp.spectral_radius, s.n_events, s.blind_p999, s.blind_ovf_pct, s.blind_ovf,
            s.cap_p999, s.cap_ovf_pct, s.cap_ovf, s.hawk_p999, s.hawk_ovf_pct, s.hawk_ovf,
            s.hawk_thr_pct, s.hawk_adm_pct);
    }

    // Measure C++ hot-path latency for Hawkes O(1) recursion (200k events with varying dt).
    w147c::HawkesOnline1D bench_h{};
    w147c::SplitMix64 bench_rng(0x147CBEEFULL);
    std::array<double, 1024> dts{};
    for (auto& d : dts) d = bench_rng.next_exp(4.0);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    constexpr std::size_t kNBench = 200000;
    double cur_t = 0.0;
    for (std::size_t i = 0; i < kNBench; ++i) {
        cur_t += dts[i & 1023u];
        const auto st = bench_h.observe(cur_t);
        sink += st.lambda_pre;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ns_per_ev = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kNBench);
    volatile double prevent_opt = sink;
    (void)prevent_opt;
    std::printf("HAWKES_BENCH n=%zu ns_per_ev=%.2f us_per_ev=%.4f\n", kNBench, ns_per_ev, ns_per_ev * 1e-3);
    assert(ns_per_ev < 500.0);
}

struct BwCtrlSummary {
    const char* name = "";
    double final_dist_S = 0.0;
    double final_dist_Sdelta = 0.0;
    double ttft_ms = 0.0;
    double agg_tps = 0.0;
    double t_junc_c = 0.0;
    double hit_pct = 0.0;
    double worst_norm_margin = 0.0;
    double max_duality_gap = 0.0;
    int max_pivots = 0;
    double us_per_step = 0.0;
    bool all_sla_met = false;
};

static BwCtrlSummary simulate_blackwell_ctrl(const char* name,
                                             int mode,
                                             uint64_t seed,
                                             double target_margin,
                                             int t_steps = 5000) {
    w147c::SplitMix64 rng(seed);
    std::array<double, w147c::kBwDim> g_sum{};
    std::array<double, w147c::kBwDim> phys_sum{};

    const std::array<double, w147c::kBwDim> w_scalar{{0.42, 0.42, 0.11, 0.05}};
    const auto sol_scalar = w147c::blackwell_direction_solve(w_scalar);

    w147c::BlackwellController4D bw(target_margin);
    double max_gap = 0.0;
    int max_piv = 0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 1; t <= t_steps; ++t) {
        std::array<double, w147c::kBwDim> g_prev{};
        if (t > 1) {
            const double inv_p = 1.0 / static_cast<double>(t - 1);
            for (std::size_t i = 0; i < w147c::kBwDim; ++i) g_prev[i] = g_sum[i] * inv_p;
        }
        const auto proj = w147c::project_polytope_S(g_prev, target_margin);
        std::array<double, w147c::kBwDim> w_t{};
        double w_norm_sq = 0.0;
        for (std::size_t i = 0; i < w147c::kBwDim; ++i) {
            w_t[i] = g_prev[i] - proj[i];
            w_norm_sq += w_t[i] * w_t[i];
        }
        const double w_norm = std::sqrt(w_norm_sq);

        std::array<double, w147c::kBwNumActions> p_t{};
        if (mode == 0) {
            p_t[4] = 1.0;  // A4_BALANCED_B4_COALESCE
        } else if (mode == 1) {
            p_t = sol_scalar.p;
        } else if (mode == 2) {
            p_t[1] = 1.0;  // A1_MAX_BATCH4_TURBO
        } else {
            const auto dec = bw.decide();
            p_t = dec.p;
            if (dec.duality_gap > max_gap) max_gap = dec.duality_gap;
            if (dec.pivots > max_piv) max_piv = dec.pivots;
        }

        // Worst-case Blackwell adversary chooses regime y_t maximizing expected violation.
        std::size_t best_y = 0;
        double best_score = -1e30;
        for (std::size_t y = 0; y < w147c::kBwNumRegimes; ++y) {
            std::array<double, w147c::kBwDim> eu{};
            for (std::size_t i = 0; i < w147c::kBwDim; ++i) {
                double s = 0.0;
                for (std::size_t a = 0; a < w147c::kBwNumActions; ++a) {
                    s += p_t[a] * w147c::kNormPayoffs[a][y][i];
                }
                eu[i] = s;
            }
            double sc = 0.0;
            if (w_norm > 1e-12) {
                for (std::size_t i = 0; i < w147c::kBwDim; ++i) sc += w_t[i] * eu[i];
            } else {
                double mx1 = -1e30, mx2 = -1e30;
                for (std::size_t i = 0; i < w147c::kBwDim; ++i) {
                    mx1 = std::max(mx1, g_prev[i] + 0.05 * eu[i]);
                    mx2 = std::max(mx2, eu[i]);
                }
                sc = mx1 + 0.15 * mx2;
            }
            sc += 1e-6 * static_cast<double>((t + static_cast<int>(y)) % 4);
            if (sc > best_score) {
                best_score = sc;
                best_y = y;
            }
        }

        const std::size_t a_t = rng.next_choice(p_t);
        const auto& u_t = w147c::kNormPayoffs[a_t][best_y];
        const auto& ph_t = w147c::kPhysicalPayoffs[a_t][best_y];
        for (std::size_t i = 0; i < w147c::kBwDim; ++i) {
            g_sum[i] += u_t[i];
            phys_sum[i] += ph_t[i];
        }
        if (mode >= 3) {
            bw.observe(ph_t, u_t);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    std::array<double, w147c::kBwDim> g_fin{};
    std::array<double, w147c::kBwDim> ph_fin{};
    const double inv_T = 1.0 / static_cast<double>(t_steps);
    for (std::size_t i = 0; i < w147c::kBwDim; ++i) {
        g_fin[i] = g_sum[i] * inv_T;
        ph_fin[i] = phys_sum[i] * inv_T;
    }
    double worst_m = -g_fin[0];
    for (std::size_t i = 1; i < w147c::kBwDim; ++i) worst_m = std::min(worst_m, -g_fin[i]);

    BwCtrlSummary out{};
    out.name = name;
    out.final_dist_S = w147c::dist_to_S(g_fin, 0.0);
    out.final_dist_Sdelta = w147c::dist_to_S(g_fin, target_margin);
    out.ttft_ms = ph_fin[0];
    out.agg_tps = ph_fin[1];
    out.t_junc_c = ph_fin[2];
    out.hit_pct = ph_fin[3];
    out.worst_norm_margin = worst_m;
    out.max_duality_gap = max_gap;
    out.max_pivots = max_piv;
    out.us_per_step = std::chrono::duration<double, std::micro>(t1 - t0).count() * inv_T;
    out.all_sla_met = (worst_m >= 0.0);
    return out;
}

static void test_blackwell_4d_controller() {
    // 1. Verify Blackwell's half-space condition across 15 {0,1}^4 faces + 200 random w >= 0.
    w147c::SplitMix64 rng(0x22C0001ULL);
    std::vector<std::array<double, w147c::kBwDim>> dirs;
    for (int mask = 1; mask < 16; ++mask) {
        std::array<double, w147c::kBwDim> w{};
        double ns = 0.0;
        for (std::size_t i = 0; i < w147c::kBwDim; ++i) {
            w[i] = ((mask >> i) & 1) ? 1.0 : 0.0;
            ns += w[i] * w[i];
        }
        const double inv = 1.0 / std::sqrt(ns);
        for (auto& x : w) x *= inv;
        dirs.push_back(w);
    }
    for (int k = 0; k < 200; ++k) {
        std::array<double, w147c::kBwDim> w{};
        double ns = 0.0;
        for (std::size_t i = 0; i < w147c::kBwDim; ++i) {
            w[i] = -std::log(std::max(1e-15, rng.next_uniform()));
            ns += w[i] * w[i];
        }
        const double inv = 1.0 / std::sqrt(ns);
        for (auto& x : w) x *= inv;
        dirs.push_back(w);
    }

    double worst_v = -1e30;
    double worst_v_delta = -1e30;
    double max_gap = 0.0;
    int max_piv = 0;
    for (const auto& w : dirs) {
        const auto sol = w147c::blackwell_direction_solve(w);
        max_gap = std::max(max_gap, sol.duality_gap);
        max_piv = std::max(max_piv, sol.pivots);
        worst_v = std::max(worst_v, sol.value);
        double sw = 0.0;
        for (double x : w) sw += x;
        worst_v_delta = std::max(worst_v_delta, sol.value + w147c::kBwDefaultSafetyDelta * sw);
        assert(sol.duality_gap < 1e-12);
    }
    assert(worst_v < 0.0);
    assert(worst_v_delta < 0.0);

    // Every single pure action fails at least one regime.
    for (std::size_t a = 0; a < w147c::kBwNumActions; ++a) {
        double wd = 0.0;
        for (std::size_t y = 0; y < w147c::kBwNumRegimes; ++y) {
            wd = std::max(wd, w147c::dist_to_S(w147c::kNormPayoffs[a][y], 0.0));
        }
        assert(wd > 0.25);
    }

    std::printf(
        "BLACKWELL_LP_PROOF dirs=%zu worst_v=%.5f worst_v_delta=%.5f max_gap=%.3e max_pivots=%d D_max=%.4f\n",
        dirs.size(), worst_v, worst_v_delta, max_gap, max_piv, w147c::max_payoff_norm_D());

    // 2. Adversarial T = 5,000 simulation.
    const auto c_fix = simulate_blackwell_ctrl("FIXED_STATIC", 0, 0x22C101ULL, 0.0);
    const auto c_sca = simulate_blackwell_ctrl("SCALAR_WEIGHTED_SUM", 1, 0x22C102ULL, 0.0);
    const auto c_grd = simulate_blackwell_ctrl("GREEDY_MAX_TPS", 2, 0x22C103ULL, 0.0);
    const auto c_bw = simulate_blackwell_ctrl("BLACKWELL_APPROACHABILITY_4D", 3, 0x22C104ULL, w147c::kBwDefaultSafetyDelta);
    const auto c_bd = simulate_blackwell_ctrl("BLACKWELL_BOUNDARY_PROOF", 3, 0x22C104ULL, 0.0);

    assert(c_fix.final_dist_S > 0.50);
    assert(c_sca.final_dist_S > 0.50);
    assert(c_grd.final_dist_S > 0.50);
    assert(c_bw.final_dist_S == 0.0);
    assert(c_bw.all_sla_met && c_bw.worst_norm_margin > 0.0);
    assert(c_bw.max_duality_gap < 1e-12);
    assert(c_bd.final_dist_S < w147c::max_payoff_norm_D() / std::sqrt(5000.0));

    // Measure standalone C++ BlackwellController4D::decide() latency with varying breached states.
    w147c::BlackwellController4D bench_bw(w147c::kBwDefaultSafetyDelta);
    constexpr std::array<std::array<double, 4>, 4> kStates{{
        {{132.0, 154.0, 86.5, 53.0}},
        {{112.0, 150.0, 82.0, 48.0}},
        {{138.0, 172.0, 90.0, 58.0}},
        {{124.0, 158.0, 87.0, 55.0}},
    }};
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    constexpr std::size_t kSteps = 100000;
    for (std::size_t i = 0; i < kSteps; ++i) {
        bench_bw.observe_physical(kStates[i & 3u]);
        const auto d = bench_bw.decide();
        sink += d.p[i & 3u];
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double decide_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kSteps);
    volatile double prevent_opt = sink;
    (void)prevent_opt;

    for (const auto* c : {&c_fix, &c_sca, &c_grd, &c_bw, &c_bd}) {
        std::printf(
            "BLACKWELL_CTRL name=%s dist_S=%.6f dist_Sdelta=%.6f ttft=%.2f tps=%.2f "
            "tjunc=%.2f hit=%.2f%% worst_margin=%+.4f max_gap=%.3e max_piv=%d us_step=%.4f all_ok=%d\n",
            c->name, c->final_dist_S, c->final_dist_Sdelta,
            c->ttft_ms, c->agg_tps, c->t_junc_c, c->hit_pct,
            c->worst_norm_margin, c->max_duality_gap, c->max_pivots,
            c->us_per_step, c->all_sla_met ? 1 : 0);
    }
    std::printf("BLACKWELL_DECIDE_BENCH steps=%zu us_per_step=%.4f ns_per_step=%.2f\n",
                kSteps, decide_us, decide_us * 1000.0);
#if !defined(__SANITIZE_ADDRESS__)
    assert(decide_us < 1.0);
#endif
}

static void test_registry_and_telemetry() {
    const auto* spec = hf::settings::find_spec("NEFON_B4_HAWKES_BLACKWELL_GOV");
    assert(spec != nullptr);
    assert(spec->type == hf::settings::Type::Bool);
    assert(std::string(spec->default_value) == "0");
    assert(!spec->reserved);

    auto& gs = w147c::live_gov_state();
    gs.set_enabled(false);
    const auto snap_off = gs.snapshot();
    assert(!snap_off.enabled);

    gs.set_enabled(true);
    w147c::HawkesAvalancheGovernor gov{};
    const auto hdec = gov.admit_or_defer(0.1, 1.0);
    gs.publish_hawkes(hdec, gov.event_count(), gov.throttle_count());

    w147c::BlackwellController4D bw{};
    bw.observe_physical({{115.0, 165.0, 82.0, 65.0}});
    const auto bdec = bw.decide();
    gs.publish_blackwell(bdec);

    const auto snap_on = gs.snapshot();
    assert(snap_on.enabled);
    assert(snap_on.events_seen == 1);
    assert(snap_on.lambda_t > 0.0);
    assert(snap_on.dist_to_sla == 0.0);
    assert(snap_on.worst_sla_margin > 0.0);
    assert(snap_on.recommended_profile >= 0 && snap_on.recommended_profile < static_cast<int>(w147c::kBwNumActions));
    gs.set_enabled(false);
    std::printf("TELEMETRY_AND_REGISTRY PASS\n");
}

int main() {
    test_hawkes_math_and_mle();
    test_hawkes_avalanche_sweep_and_latency();
    test_blackwell_4d_controller();
    test_registry_and_telemetry();
    std::printf("W147_C_ALL_TESTS_PASS=1\n");
    return 0;
}
