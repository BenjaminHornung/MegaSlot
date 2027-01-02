#include "nemochonk_w151_d_dykstra_fdr_stomp.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace hf::nemochonk::w151d;

// Deterministic SplitMix64 PRNG (zero stdlib RNG drift).
struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) : state(seed) {}

    std::uint64_t next_u64() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double uniform_range(double lo, double hi) {
        return lo + (hi - lo) * uniform01();
    }

    double normal01() {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        const double u1 = std::max(uniform01(), 1e-300);
        const double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
    }
};

double interval_iou(std::int64_t a, std::int64_t b, std::size_t len) {
    const std::int64_t l = static_cast<std::int64_t>(len);
    const std::int64_t inter = std::max<std::int64_t>(0, std::min(a + l, b + l) - std::max(a, b));
    const std::int64_t uni = 2 * l - inter;
    return (uni > 0) ? (static_cast<double>(inter) / static_cast<double>(uni)) : 0.0;
}

std::vector<double> compute_layer_entropies(const ExpertHitMatrix& mat) {
    std::vector<double> ent(mat.total_layers, 0.0);
    for (std::uint32_t l = 0; l < mat.total_layers; ++l) {
        const double lsum = static_cast<double>(mat.layer_sum(l));
        double h = 0.0;
        for (std::uint32_t e = 0; e < mat.experts_per_layer; ++e) {
            const std::uint64_t c = mat.at(l, e);
            if (c > 0 && lsum > 0.0) {
                const double p = static_cast<double>(c) / lsum;
                h -= p * std::log(p);
            }
        }
        ent[l] = h;
    }
    return ent;
}

// Builds a realistic 28-layer coupled hardware allocation problem anchored to
// real 15W layer Shannon entropies and our exact hardware envelopes:
//   - XTX Zero-TTM:    22,700.0 MiB
//   - Pro-VII HBM2:     2,701.8 MiB
//   - OCuLink BW:           6.20 GB/s
//   - CCD0 V-Cache:        96.0 MiB
ProjectionProblem make_hw_projection_problem(const std::vector<double>& entropies,
                                             std::uint64_t seed,
                                             bool perturb) {
    const std::size_t n = entropies.size();
    assert(n == 28);
    SplitMix64 rng(seed);

    double h_min = *std::min_element(entropies.begin(), entropies.end());
    double h_max = *std::max_element(entropies.begin(), entropies.end());
    double h_span = std::max(1e-9, h_max - h_min);

    ProjectionProblem prob;
    prob.x0.resize(n);
    prob.box.lo.resize(n);
    prob.box.hi.resize(n);

    // Per-layer normalized heat [0, 1].
    std::vector<double> heat(n);
    for (std::size_t i = 0; i < n; ++i) {
        heat[i] = (entropies[i] - h_min) / h_span;
    }

    // Half-spaces: unit-scaled coefficients so KKT stationarity/complementarity
    // are strictly clean to <= 1e-12 in IEEE-754 double precision.
    HalfSpace hs_xtx;
    hs_xtx.name = "XTX_22700MiB";
    hs_xtx.a.resize(n);
    hs_xtx.b = 22700.0;

    HalfSpace hs_pro7;
    hs_pro7.name = "ProVII_2701p8MiB";
    hs_pro7.a.resize(n);
    hs_pro7.b = 2701.8;

    HalfSpace hs_ocu;
    hs_ocu.name = "OCuLink_6p20GBs";
    hs_ocu.a.resize(n);
    hs_ocu.b = 6.20;

    HalfSpace hs_ccd0;
    hs_ccd0.name = "CCD0_96MiB";
    hs_ccd0.a.resize(n);
    hs_ccd0.b = 96.0;

    for (std::size_t i = 0; i < n; ++i) {
        // Desired allocation per layer (in MiB), strictly interior to box [lo, hi].
        const double base_lo = 120.0;
        const double base_hi = 1400.0;
        prob.box.lo[i] = base_lo;
        prob.box.hi[i] = base_hi;

        const double jitter = perturb ? rng.uniform_range(-90.0, 90.0) : 0.0;
        prob.x0[i] = 740.0 + 360.0 * heat[i] + jitter;

        // Coupled hardware resource weights anchored to exact system envelopes:
        // XTX footprint (MiB/MiB, slightly higher on high-entropy layers)
        hs_xtx.a[i] = 0.85 + 0.25 * heat[i];
        // Pro-VII HBM2 staging coefficient (strongly skewed to middle/late layers)
        hs_pro7.a[i] = (i >= 14) ? (0.16 + 0.12 * heat[i]) : (0.04 + 0.03 * heat[i]);
        // OCuLink bandwidth coefficient (GB/s per MiB)
        hs_ocu.a[i] = (0.00014 + 0.00016 * (1.0 - heat[i]));
        // CCD0 V-Cache hot-set footprint (top-8 late hot layers dominate 96 MiB)
        const bool is_hot = (i >= 19 && i <= 27 && i != 20);
        hs_ccd0.a[i] = is_hot ? (0.0170 + 0.006 * heat[i]) : 0.0;
    }

    prob.halfspaces.push_back(std::move(hs_xtx));
    prob.halfspaces.push_back(std::move(hs_pro7));
    prob.halfspaces.push_back(std::move(hs_ocu));
    prob.halfspaces.push_back(std::move(hs_ccd0));
    return prob;
}

void test_settings_registry() {
    const char* flags[3] = {
        "NEFON_ALLOC_DYKSTRA_PROJECTION",
        "NEFON_MOE_BH_BY_FDR_DRIFT",
        "NEFON_TELEMETRY_STOMP_DISCORD",
    };
    for (const char* name : flags) {
        const auto* spec = hf::settings::find_spec(name);
        assert(spec != nullptr);
        assert(spec->type == hf::settings::Type::Bool);
        assert(std::string(spec->default_value) == "0");
    }
    const auto rep_off = hf::settings::validate({});
    assert(rep_off.ok());
    for (const char* name : flags) {
        assert(!rep_off.is_active(name));
    }
    const auto rep_on = hf::settings::validate({
        "NEFON_ALLOC_DYKSTRA_PROJECTION=1",
        "NEFON_MOE_BH_BY_FDR_DRIFT=1",
        "NEFON_TELEMETRY_STOMP_DISCORD=1",
    });
    assert(rep_on.ok());
    for (const char* name : flags) {
        assert(rep_on.is_active(name));
    }
    std::printf("[SETTINGS] PASS: 3/3 flags registered, default=0, opt-in validated\n");
}

void test_pillar1_dykstra_vs_pocs(const ExpertHitMatrix& mat15w) {
    const auto ent = compute_layer_entropies(mat15w);
    const ProjectionProblem prob = make_hw_projection_problem(ent, 151001ULL, false);

    // Measure wall-clock latency of Dykstra & POCS.
    const auto t0 = std::chrono::steady_clock::now();
    const ProjectionResult dyk = solve_dykstra(prob, 100000, 1e-14, false);
    const auto t1 = std::chrono::steady_clock::now();
    const ProjectionResult dyk_rev = solve_dykstra(prob, 100000, 1e-14, true);
    const ProjectionResult pocs = solve_pocs(prob, 100000, 1e-14, false);
    const ProjectionResult pocs_rev = solve_pocs(prob, 100000, 1e-14, true);
    const ProjectionResult qp = solve_active_set_qp_oracle(prob, 512, 1e-12);

    const double dyk_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    const double err_dyk_vs_qp = detail::vec_l2_diff(dyk.x, qp.x);
    const double err_pocs_vs_qp = detail::vec_l2_diff(pocs.x, qp.x);
    const double dyk_order_diff = detail::vec_l2_diff(dyk.x, dyk_rev.x);
    const double pocs_order_diff = detail::vec_l2_diff(pocs.x, pocs_rev.x);
    const double pocs_excess_dist = pocs.dist_to_x0 - qp.dist_to_x0;
    const double pocs_excess_pct = 100.0 * pocs_excess_dist / std::max(1e-12, qp.dist_to_x0);

    std::printf("[P1] Initial constraint violations (x0):\n");
    for (std::size_t i = 0; i < prob.halfspaces.size(); ++i) {
        const double lhs = detail::kahan_dot(prob.halfspaces[i].a, prob.x0);
        const double viol = lhs - prob.halfspaces[i].b;
        std::printf("     %-18s: lhs=%.4f cap=%.4f viol=%+.4f  lam_dyk=%.6e lam_qp=%.6e\n",
                    prob.halfspaces[i].name.c_str(), lhs, prob.halfspaces[i].b, viol,
                    dyk.lambda[i], qp.lambda[i]);
    }
    std::printf("[P1] Dykstra: ok=%d conv=%d infeas=%d iters=%zu time_us=%.2f ||x-x_qp||_2=%.3e ||x-x0||_2=%.6f "
                "order_diff=%.3e\n",
                dyk.ok ? 1 : 0, dyk.converged ? 1 : 0, dyk.infeasible_detected ? 1 : 0,
                dyk.iterations, dyk_us, err_dyk_vs_qp, dyk.dist_to_x0, dyk_order_diff);
    std::printf("[P1] Dykstra KKT: primal=%.3e dual_min=%.3e comp_abs=%.3e comp_rel=%.3e stat=%.3e stat_hs=%.3e\n",
                dyk.kkt.primal_violation, dyk.kkt.dual_min, dyk.kkt.comp_slackness,
                dyk.kkt.comp_slackness_rel, dyk.kkt.stationarity_norm,
                dyk.kkt.stationarity_hs_only_norm);
    std::printf("[P1] QP Oracle KKT: ok=%d conv=%d iters=%zu primal=%.3e dual_min=%.3e comp_abs=%.3e comp_rel=%.3e stat=%.3e\n",
                qp.ok ? 1 : 0, qp.converged ? 1 : 0, qp.iterations,
                qp.kkt.primal_violation, qp.kkt.dual_min, qp.kkt.comp_slackness,
                qp.kkt.comp_slackness_rel, qp.kkt.stationarity_norm);
    std::printf("[P1] POCS (cyclic): conv=%d iters=%zu ||x-x_qp||_2=%.6f MiB ||x-x0||_2=%.6f "
                "excess=%+.6f MiB (%+.4f%%) order_diff=%.6f\n",
                pocs.converged ? 1 : 0, pocs.iterations, err_pocs_vs_qp, pocs.dist_to_x0,
                pocs_excess_dist, pocs_excess_pct, pocs_order_diff);

    assert(dyk.ok && dyk.converged && !dyk.infeasible_detected);
    assert(dyk_rev.ok && dyk_rev.converged);
    assert(pocs.ok && pocs.converged);
    assert(pocs_rev.ok && pocs_rev.converged);
    assert(qp.ok && qp.converged);

    // Strict mathematical assertions for Dykstra vs QP oracle.
    assert(err_dyk_vs_qp < 1e-11);
    assert(dyk_order_diff < 1e-11);
    assert(dyk.kkt.primal_violation <= 1e-12);
    assert(dyk.kkt.dual_min >= -1e-12);
    assert(dyk.kkt.comp_slackness_rel <= 1e-12);
    assert(dyk.kkt.stationarity_norm <= 1e-11);
    assert(dyk.kkt.kkt_optimal);
    assert(qp.kkt.kkt_optimal);

    // Prove POCS is feasible but strictly suboptimal!
    assert(pocs.kkt.primal_violation <= 1e-12);
    assert(err_pocs_vs_qp > 1.0);
    assert(pocs_excess_dist > 0.0);
    assert(pocs_order_diff > 1.0);

    // 20-seed perturbation sweep.
    double max_dyk_err = 0.0;
    double min_pocs_err = std::numeric_limits<double>::infinity();
    double max_pocs_err = 0.0;
    double max_pocs_excess_pct = 0.0;
    std::size_t pocs_subopt_count = 0;
    std::size_t pocs_in_20_85 = 0;
    for (std::uint64_t s = 0; s < 20; ++s) {
        const auto p = make_hw_projection_problem(ent, 200000ULL + s * 997ULL, true);
        const auto r_d = solve_dykstra(p, 100000, 1e-14, false);
        const auto r_q = solve_active_set_qp_oracle(p, 512, 1e-12);
        const auto r_p = solve_pocs(p, 100000, 1e-14, false);
        assert(r_d.converged && r_q.converged && r_p.converged);
        assert(r_d.kkt.kkt_optimal);
        const double ed = detail::vec_l2_diff(r_d.x, r_q.x);
        const double ep = detail::vec_l2_diff(r_p.x, r_q.x);
        const double exc_pct = 100.0 * (r_p.dist_to_x0 - r_q.dist_to_x0) /
                               std::max(1e-12, r_q.dist_to_x0);
        max_dyk_err = std::max(max_dyk_err, ed);
        min_pocs_err = std::min(min_pocs_err, ep);
        max_pocs_err = std::max(max_pocs_err, ep);
        max_pocs_excess_pct = std::max(max_pocs_excess_pct, exc_pct);
        if (ep > 1e-3 && r_p.dist_to_x0 > r_q.dist_to_x0) ++pocs_subopt_count;
        if (ep >= 20.0 && ep <= 85.0) ++pocs_in_20_85;
    }
    std::printf("[P1] 20-seed sweep: max_dyk_err=%.3e pocs_subopt=%zu/20 "
                "pocs_l2_err=[%.4f, %.4f] MiB (in [20,85]: %zu/20) max_excess=%+.4f%%\n",
                max_dyk_err, pocs_subopt_count, min_pocs_err, max_pocs_err, pocs_in_20_85,
                max_pocs_excess_pct);
    assert(max_dyk_err < 1e-11);
    assert(pocs_subopt_count == 20);

    // Negative control: strictly infeasible intersection (19.5 GiB + 4.0 GiB > 22,700 MiB).
    ProjectionProblem inf_prob;
    inf_prob.x0 = {19968.0, 4096.0};
    inf_prob.box.lo = {19968.0, 4096.0};
    inf_prob.box.hi = {24000.0, 8192.0};
    inf_prob.halfspaces.push_back({{1.0, 1.0}, 22700.0, "XTX_22700MiB"});
    const auto r_inf = solve_dykstra(inf_prob, 200000, 1e-13, false);
    std::printf("[P1] Infeasible control: converged=%d infeasible_detected=%d iters=%zu "
                "primal_viol=%.4f MiB dual_norm: %.2f -> %.2f\n",
                r_inf.converged ? 1 : 0, r_inf.infeasible_detected ? 1 : 0, r_inf.iterations,
                r_inf.primal_violation, r_inf.dual_norm_first_iter, r_inf.dual_norm_final);
    assert(!r_inf.converged);
    assert(r_inf.infeasible_detected);
    assert(r_inf.dual_norm_final > 100.0 * r_inf.dual_norm_first_iter);
    assert(!r_inf.kkt.kkt_optimal);

    std::printf("[P1] PASS: Dykstra KKT exact + QP oracle match + POCS suboptimal + infeas guard\n");
}

void test_pillar2_fdr_silicon_and_controls(const ExpertHitMatrix& mat15w,
                                           const ExpertHitMatrix& mat_w149) {
    // 1. Parser negative controls.
    ExpertHitMatrix bad;
    std::string err;
    assert(!parse_expert_hits_json("{}", bad, &err));
    assert(!parse_expert_hits_json(R"({"counts": []})", bad, &err));
    assert(!parse_expert_hits_json(R"({"counts": [[1,2],[3]]})", bad, &err));
    assert(!parse_expert_hits_json(R"({"counts": [[1,-2]]})", bad, &err));
    assert(!parse_expert_hits_json(R"({"total_layers": 2, "counts": [[1,2]]})", bad, &err));

    // 2. Laplace Mills-ratio log-p continuity & exactness across |z| = 8.0 and extreme tails.
    const double lp_below = normal_two_sided_log_pvalue(7.999999);
    const double lp_at = normal_two_sided_log_pvalue(8.0);
    const double lp_above = normal_two_sided_log_pvalue(8.000001);
    const double lp_ref8 = std::log(std::erfc(8.0 / std::sqrt(2.0)));
    assert(std::abs(lp_at - lp_ref8) < 1e-13);
    assert(std::abs(lp_above - lp_below) < 1e-4);
    for (double z : {0.0, 0.5, 1.959963984540054, 3.0, 5.0, 8.0}) {
        const double p_ours = normal_two_sided_pvalue(z);
        const double p_ref = std::erfc(z / std::sqrt(2.0));
        assert(std::abs(p_ours - p_ref) < 1e-14);
    }
    const double lp_168 = normal_two_sided_log_pvalue(168.6173);
    const double lp_1000 = normal_two_sided_log_pvalue(1000.0);
    assert(std::isfinite(lp_168) && lp_168 < -14000.0);
    assert(std::isfinite(lp_1000) && lp_1000 < -499000.0);
    std::printf("[P2] Mills-ratio tail: |err(z=8)|=%.3e log_p(168.62)=%.2f log_p(1000)=%.2f\n",
                std::abs(lp_at - lp_ref8), lp_168, lp_1000);

    // 3. Real 16-wave silicon data (15W -> W149, 8.606B hits across 28x512 = 14,336 experts).
    const auto t0 = std::chrono::steady_clock::now();
    const DriftReport rep = detect_expert_drift(mat15w, mat_w149, 0.01, ShareMode::Global, 10);
    const auto t1 = std::chrono::steady_clock::now();
    const double drift_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    assert(rep.m == 14336);
    assert(rep.n1_total == 8397743885ULL);
    assert(rep.n2_total == 208505252ULL);
    assert(rep.n1_total + rep.n2_total == 8606249137ULL);
    assert(rep.nesting_invariant_ok);
    assert(rep.rej_bonferroni <= rep.rej_holm);
    assert(rep.rej_holm <= rep.rej_bh);
    assert(rep.rej_bh <= rep.rej_unadjusted);
    assert(rep.rej_by <= rep.rej_bh);

    std::printf("[P2] Real 15W->W149 (q=0.01, m=%zu, H_m=%.6f, N1=%llu, N2=%llu, sum=%llu, "
                "time_us=%.1f):\n",
                rep.m, rep.c_m_harmonic,
                static_cast<unsigned long long>(rep.n1_total),
                static_cast<unsigned long long>(rep.n2_total),
                static_cast<unsigned long long>(rep.n1_total + rep.n2_total),
                drift_us);
    std::printf("     Rejections: Unadj=%zu BH=%zu BY=%zu Holm=%zu Bonf=%zu "
                "(effect-gated BH: >=1e-4:%zu >=5e-4:%zu >=1e-3:%zu)\n",
                rep.rej_unadjusted, rep.rej_bh, rep.rej_by, rep.rej_holm, rep.rej_bonferroni,
                rep.bh_delta_ge_1e4, rep.bh_delta_ge_5e4, rep.bh_delta_ge_1e3);
    std::printf("     Top-5 drifted (layer, expert, z, log_p, delta_share, BH, BY):\n");
    for (std::size_t k = 0; k < std::min<std::size_t>(5, rep.top_drifted.size()); ++k) {
        const auto& e = rep.top_drifted[k];
        std::printf("       L%02u_E%03u: z=%+.4f |z|=%.4f log_p=%.2f dshare=%+.6e BH=%d BY=%d\n",
                    e.layer, e.expert, e.z, std::abs(e.z), e.log_p, e.delta_share,
                    e.rej_bh ? 1 : 0, e.rej_by ? 1 : 0);
    }

    // 4. Calibrated global null sweep at m = 14,336 (100 deterministic trials).
    //    Prove naive p < 0.05 yields ~717 false discoveries per trial (FDR = 1.000),
    //    while BH(q=0.01) & BY(q=0.01) hold empirical FDR <= 0.01!
    {
        constexpr std::size_t kM = 14336;
        constexpr std::size_t kTrials = 100;
        SplitMix64 rng(151002ULL);
        double sum_fa_unadj05 = 0.0;
        double sum_fdr_unadj05 = 0.0;
        double sum_fdr_bh = 0.0;
        double sum_fdr_by = 0.0;
        std::vector<double> log_p(kM);
        for (std::size_t t = 0; t < kTrials; ++t) {
            for (std::size_t i = 0; i < kM; ++i) {
                log_p[i] = normal_two_sided_log_pvalue(rng.normal01());
            }
            const auto m_u05 = unadjusted_mask_logp(log_p, 0.05);
            const auto m_bh = bh_fdr_mask_logp(log_p, 0.01);
            const auto m_by = by_fdr_mask_logp(log_p, 0.01);
            const std::size_t vu = count_true(m_u05);
            const std::size_t vb = count_true(m_bh);
            const std::size_t vy = count_true(m_by);
            sum_fa_unadj05 += static_cast<double>(vu);
            sum_fdr_unadj05 += (vu > 0 ? 1.0 : 0.0);
            sum_fdr_bh += (vb > 0 ? 1.0 : 0.0);
            sum_fdr_by += (vy > 0 ? 1.0 : 0.0);
        }
        const double mean_fa_u05 = sum_fa_unadj05 / static_cast<double>(kTrials);
        const double fdr_u05 = sum_fdr_unadj05 / static_cast<double>(kTrials);
        const double fdr_bh = sum_fdr_bh / static_cast<double>(kTrials);
        const double fdr_by = sum_fdr_by / static_cast<double>(kTrials);
        std::printf("[P2] Null calibration (m=%zu, %zu trials): "
                    "unadj(0.05) mean_FA=%.2f FDR=%.4f | BH(0.01) FDR=%.4f | BY(0.01) FDR=%.4f\n",
                    kM, kTrials, mean_fa_u05, fdr_u05, fdr_bh, fdr_by);
        assert(mean_fa_u05 > 690.0 && mean_fa_u05 < 745.0);
        assert(fdr_u05 > 0.999);
        assert(fdr_bh <= 0.04);  // MC 3-sigma bound around q=0.01 for 100 trials
        assert(fdr_by <= 0.02);
    }

    // 5. Anti-PRDS negative-dependence control (Guo-Rao / Benjamini-Yekutieli exact worst case):
    //    m = 20, q = 0.05, H_20 = 3.59774, exact continuous U(0,1) marginals.
    //    Theory: E[FDR_BH] = q * H_m = 0.17989 (3.60x violation), E[FDR_BY] <= 0.05.
    {
        constexpr std::size_t kM = 20;
        constexpr double kQ = 0.05;
        constexpr std::size_t kTrials = 10000;
        const double h_m = harmonic_number(kM);
        const double theo_bh = kQ * h_m;
        SplitMix64 rng(151003ULL);
        std::vector<double> cum_p(kM + 1, 0.0);
        for (std::size_t k = 1; k <= kM; ++k) {
            cum_p[k] = cum_p[k - 1] + (kQ / static_cast<double>(k));
        }
        std::vector<double> log_p(kM);
        std::vector<std::size_t> perm(kM);
        std::iota(perm.begin(), perm.end(), std::size_t{0});

        double sum_bh = 0.0;
        double sum_by = 0.0;
        for (std::size_t t = 0; t < kTrials; ++t) {
            const double u = rng.uniform01();
            std::size_t chosen_k = 0;
            for (std::size_t k = 1; k <= kM; ++k) {
                if (u < cum_p[k]) {
                    chosen_k = k;
                    break;
                }
            }
            if (chosen_k == 0) {
                for (std::size_t i = 0; i < kM; ++i) {
                    log_p[i] = std::log(rng.uniform_range(kQ, 1.0));
                }
            } else {
                // Fisher-Yates shuffle to pick random subset of size chosen_k.
                for (std::size_t i = 0; i < chosen_k; ++i) {
                    const std::size_t j = i + (rng.next_u64() % (kM - i));
                    std::swap(perm[i], perm[j]);
                }
                const double lo = (static_cast<double>(chosen_k - 1) * kQ) / static_cast<double>(kM);
                const double hi = (static_cast<double>(chosen_k) * kQ) / static_cast<double>(kM);
                for (std::size_t i = 0; i < chosen_k; ++i) {
                    log_p[perm[i]] = std::log(rng.uniform_range(lo, hi));
                }
                for (std::size_t i = chosen_k; i < kM; ++i) {
                    log_p[perm[i]] = std::log(rng.uniform_range(kQ, 1.0));
                }
            }
            const auto mbh = bh_fdr_mask_logp(log_p, kQ);
            const auto mby = by_fdr_mask_logp(log_p, kQ);
            if (count_true(mbh) > 0) sum_bh += 1.0;
            if (count_true(mby) > 0) sum_by += 1.0;
        }
        const double emp_bh = sum_bh / static_cast<double>(kTrials);
        const double emp_by = sum_by / static_cast<double>(kTrials);
        std::printf("[P2] Anti-PRDS control (m=%zu, q=%.2f, H_m=%.5f, %zu trials): "
                    "emp_BH=%.4f (theo=%.4f) | emp_BY=%.4f <= %.2f\n",
                    kM, kQ, h_m, kTrials, emp_bh, theo_bh, emp_by, kQ);
        assert(emp_bh > 0.15);   // clear violation of q=0.05 under negative dependence!
        assert(emp_by <= kQ);    // BY strictly controls FDR under arbitrary dependence!
    }

    std::printf("[P2] PASS: Real 8.606B silicon drift + Mills tail + null + anti-PRDS\n");
}

void test_pillar3_stomp_exactness_speed_discord() {
    constexpr double kPi = 3.14159265358979323846;

    // 1. Exactness vs brute-force naive O(n^2 m) & speedup at n=1,024, m=32.
    {
        constexpr std::size_t kN = 1024;
        constexpr std::size_t kM = 32;
        SplitMix64 rng(151004ULL);
        std::vector<double> ts(kN);
        double ar = 0.0;
        for (std::size_t t = 0; t < kN; ++t) {
            ar = 0.72 * ar + rng.normal01();
            ts[t] = 30.6 + 2.1 * ar + 1.4 * std::sin(2.0 * kPi * static_cast<double>(t) / 48.0);
        }

        const auto ts0 = std::chrono::steady_clock::now();
        const MatrixProfileResult mp_stomp = matrix_profile_stomp(ts, kM, -1, 1e-6);
        const auto ts1 = std::chrono::steady_clock::now();
        const MatrixProfileResult mp_naive = matrix_profile_naive(ts, kM, -1, 1e-6);
        const auto ts2 = std::chrono::steady_clock::now();

        const double stomp_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        const double naive_ms = std::chrono::duration<double, std::milli>(ts2 - ts1).count();
        const double speedup = naive_ms / std::max(1e-9, stomp_ms);

        assert(mp_stomp.exclusion_zone == kM / 2);
        assert(mp_stomp.nan_count == 0);
        assert(mp_naive.nan_count == 0);
        assert(mp_stomp.profile.size() == mp_naive.profile.size());

        double max_diff = 0.0;
        std::size_t idx_agree = 0;
        for (std::size_t i = 0; i < mp_stomp.profile.size(); ++i) {
            const double d = std::abs(mp_stomp.profile[i] - mp_naive.profile[i]);
            max_diff = std::max(max_diff, d);
            if (mp_stomp.index[i] == mp_naive.index[i]) ++idx_agree;
        }

        // Affine invariance test: y = 3.7 * ts + 42.5.
        std::vector<double> ts_aff(kN);
        for (std::size_t t = 0; t < kN; ++t) ts_aff[t] = 3.7 * ts[t] + 42.5;
        const MatrixProfileResult mp_aff = matrix_profile_stomp(ts_aff, kM, -1, 1e-6);
        double aff_diff = 0.0;
        for (std::size_t i = 0; i < mp_stomp.profile.size(); ++i) {
            aff_diff = std::max(aff_diff, std::abs(mp_stomp.profile[i] - mp_aff.profile[i]));
        }

        std::printf("[P3] n=%zu m=%zu ez=%zu: max_diff_vs_naive=%.3e idx_agree=%zu/%zu "
                    "aff_diff=%.3e | STOMP=%.3f ms Naive=%.3f ms Speedup=%.2fx\n",
                    kN, kM, mp_stomp.exclusion_zone, max_diff, idx_agree, mp_stomp.profile.size(),
                    aff_diff, stomp_ms, naive_ms, speedup);
        assert(max_diff < 1e-10);
        assert(idx_agree == mp_stomp.profile.size());
        assert(aff_diff < 1e-10);
        assert(speedup >= 4.0);
    }

    // 2. Motif & amplitude-matched shape-discord benchmark (anchored to W147 p50=30.6, p10=11.5).
    //    Inject a repeating thermal/GC stall motif at [120, 380] and an inverted wavelet
    //    shape-discord strictly inside [-1.5 sigma, +1.5 sigma] at index 255.
    {
        constexpr std::size_t kN = 600;
        constexpr std::size_t kM = 24;
        SplitMix64 rng(151009ULL);
        std::vector<double> ts(kN);
        double ar = 0.0;
        for (std::size_t t = 0; t < kN; ++t) {
            const double phase = 2.0 * kPi * static_cast<double>(t) / 24.0;
            // Realistic smooth AR(1) + decode ripple telemetry centered at W147 p50=30.6 tok/s.
            ar = 0.70 * ar + 0.35 * rng.normal01();
            ts[t] = 30.6 + 1.8 * std::sin(phase) + ar;
        }
        // Inject identical thermal/GC stall motif pair at 120 and 380 (amplitude reaches ~p10=11.5).
        constexpr std::size_t kMotifA = 120;
        constexpr std::size_t kMotifB = 380;
        for (std::size_t k = 0; k < kM; ++k) {
            const double u = static_cast<double>(k) / static_cast<double>(kM - 1);
            const double dip = -18.5 * std::exp(-0.5 * std::pow((u - 0.5) / 0.14, 2.0));
            const double ripple = 0.25 * std::sin(6.0 * kPi * u);
            ts[kMotifA + k] = 30.6 + dip + ripple;
            ts[kMotifB + k] = 30.6 + dip + ripple;
        }
        // Add tiny independent sensor jitter to the second copy so motif distance is tiny (>0) and realistic.
        for (std::size_t k = 0; k < kM; ++k) {
            ts[kMotifB + k] += 0.04 * rng.normal01();
        }
        // Compute global mean & std AFTER motif injection so discord stays strictly inside ±1.5σ.
        double gmean = 0.0;
        for (double v : ts) gmean += v;
        gmean /= static_cast<double>(kN);
        double gvar = 0.0;
        for (double v : ts) gvar += (v - gmean) * (v - gmean);
        const double gstd = std::sqrt(gvar / static_cast<double>(kN));

        // Inject amplitude-matched shape-discord (alternating orthogonal wavelet)
        // strictly inside [-1.4 sigma, +1.4 sigma] at index 255.
        constexpr std::size_t kDiscord = 255;
        double max_disc_z = 0.0;
        for (std::size_t k = 0; k < kM; ++k) {
            const double alt = (k % 2 == 0) ? 1.0 : -1.0;
            const double val = std::clamp(gmean + 0.9 * alt,
                                          gmean - 1.40 * gstd, gmean + 1.40 * gstd);
            ts[kDiscord + k] = val;
        }
        // Verify strictly inside [-1.5σ, +1.5σ] against final series stats.
        const auto z_flags = pointwise_zscore_anomalies(ts, 3.0);
        double fm = 0.0;
        for (double v : ts) fm += v;
        fm /= static_cast<double>(kN);
        double fv = 0.0;
        for (double v : ts) fv += (v - fm) * (v - fm);
        const double fstd = std::sqrt(fv / static_cast<double>(kN));
        std::size_t z_tp = 0, z_fp = 0;
        for (std::size_t t = 0; t < kN; ++t) {
            const bool in_disc = (t >= kDiscord && t < kDiscord + kM);
            const double z = std::abs(ts[t] - fm) / fstd;
            if (in_disc) max_disc_z = std::max(max_disc_z, z);
            if (z_flags[t]) {
                if (in_disc) ++z_tp;
                else ++z_fp;
            }
        }
        const double z_f1 = (z_tp == 0)
                                ? 0.0
                                : (2.0 * static_cast<double>(z_tp)) /
                                      static_cast<double>(2 * z_tp + z_fp + (kM - z_tp));

        const MatrixProfileResult mp = matrix_profile_stomp(ts, kM, -1, 1e-6);
        const MotifPair motif = find_top_motif(mp);
        const DiscordHit discord = find_top_discord(mp);
        assert(motif.valid && discord.valid);
        assert(mp.nan_count == 0);

        const double disc_iou = interval_iou(discord.idx, static_cast<std::int64_t>(kDiscord), kM);
        const bool stomp_hit = (disc_iou >= 0.5);
        const double stomp_f1 = stomp_hit ? 1.0 : 0.0;

        std::printf("[P3] Motif: planted=[%zu,%zu] found=[%lld,%lld] dist=%.4f med=%.4f\n",
                    kMotifA, kMotifB, static_cast<long long>(motif.idx_a),
                    static_cast<long long>(motif.idx_b), motif.distance, motif.median_profile);
        std::printf("[P3] Shape-Discord: planted=%zu found=%lld IoU=%.3f dist=%.4f (%.2fx med) "
                    "max_disc_z=%.4f | STOMP_F1=%.3f ZScore_F1=%.3f (z_fp=%zu)\n",
                    kDiscord, static_cast<long long>(discord.idx), disc_iou, discord.distance,
                    discord.ratio_to_median, max_disc_z, stomp_f1, z_f1, z_fp);

        assert(max_disc_z < 1.5);
        assert(motif.idx_a == static_cast<std::int64_t>(kMotifA));
        assert(motif.idx_b == static_cast<std::int64_t>(kMotifB));
        assert(stomp_f1 == 1.0);
        assert(z_f1 == 0.0);
    }

    // 3. Flatline pause negative control (sigma < 1e-6 fail-closed guard, 0 NaNs).
    {
        constexpr std::size_t kN = 320;
        constexpr std::size_t kM = 24;
        SplitMix64 rng(151005ULL);
        std::vector<double> ts(kN);
        for (std::size_t t = 0; t < kN; ++t) {
            ts[t] = 30.6 + std::sin(2.0 * kPi * static_cast<double>(t) / 20.0) + 0.1 * rng.normal01();
        }
        // Exact constant flatline pause [90..138)
        for (std::size_t t = 90; t < 138; ++t) ts[t] = 1000.0;
        // Epsilon-noise flatline pause [160..192)
        for (std::size_t t = 160; t < 192; ++t) ts[t] = 1000.0 + ((t % 2 == 0) ? 1e-12 : -1e-12);

        const MatrixProfileResult mp = matrix_profile_stomp(ts, kM, -1, 1e-6);
        const DiscordHit disc = find_top_discord(mp);
        assert(mp.nan_count == 0);
        assert(mp.masked_count >= 30);
        assert(disc.valid);
        assert(std::isfinite(disc.distance));
        assert(!mp.is_flatline[static_cast<std::size_t>(disc.idx)]);
        std::printf("[P3] Flatline guard: masked=%zu nan_count=%zu finite_count=%zu "
                    "clean_discord=%lld (dist=%.4f)\n",
                    mp.masked_count, mp.nan_count, mp.finite_count,
                    static_cast<long long>(disc.idx), disc.distance);
    }

    std::printf("[P3] PASS: STOMP exactness + speedup>=4x + F1=1.000 vs Z=0.000 + flatline guard\n");
}

}  // namespace

int main() {
    std::printf("=== Wave-151-D (N113-Z37) Exact Mathematical Serving Diagnostics Pack ===\n");

    test_settings_registry();

    const std::string path_15w = "/home/hornung/AI/scratch/w149_rocket/live_expert_hits_15waves.json";
    const std::string path_w149 = "/home/hornung/AI/scratch/live_4481_expert_hits_w149_final.json";
    ExpertHitMatrix mat15w, mat_w149;
    std::string err;
    if (!load_expert_hits_json_file(path_15w, mat15w, &err)) {
        std::fprintf(stderr, "FATAL: failed to load 15W JSON: %s\n", err.c_str());
        return 1;
    }
    if (!load_expert_hits_json_file(path_w149, mat_w149, &err)) {
        std::fprintf(stderr, "FATAL: failed to load W149 JSON: %s\n", err.c_str());
        return 1;
    }
    std::printf("[IO] Loaded 15W (%ux%u, hits=%llu, zeros=%u) and W149 (%ux%u, hits=%llu, zeros=%u)\n",
                mat15w.total_layers, mat15w.experts_per_layer,
                static_cast<unsigned long long>(mat15w.total_hits), mat15w.zero_hit_experts,
                mat_w149.total_layers, mat_w149.experts_per_layer,
                static_cast<unsigned long long>(mat_w149.total_hits), mat_w149.zero_hit_experts);

    test_pillar1_dykstra_vs_pocs(mat15w);
    test_pillar2_fdr_silicon_and_controls(mat15w, mat_w149);
    test_pillar3_stomp_exactness_speed_discord();

    std::printf("=== ALL WAVE-151-D GATES PASSED ===\n");
    return 0;
}
