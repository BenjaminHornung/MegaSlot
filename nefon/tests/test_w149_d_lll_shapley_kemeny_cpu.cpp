#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

#include "nemochonk_w149_d_lll_shapley_kemeny.hpp"
#include "settings_registry.hpp"

using namespace hf::nemochonk::w149d;

namespace {

static int g_pass = 0;
static int g_fail = 0;

void check(bool cond, const char* name, const char* detail = "") {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s %s\n", name, detail);
    }
}

void test_settings_registry_defaults() {
    std::printf("=== [0] Settings Registry Default-OFF Verification ===\n");
    const char* flags[3] = {
        "NEFON_EXL3_LLL_BABAI_QUANT",
        "NEFON_MOE_SHAPLEY_FOLKMAN_ALLOC",
        "NEFON_MOE_KEMENY_TIER_CUT",
    };
    for (const char* name : flags) {
        const auto* spec = hf::settings::find_spec(name);
        check(spec != nullptr, "registry_flag_exists", name);
        if (spec) {
            check(spec->type == hf::settings::Type::Bool, "registry_flag_bool", name);
            check(std::string(spec->default_value) == "0", "registry_flag_default_off", name);
            std::printf("  %s: type=%s default=\"%s\" PASS\n",
                        spec->name, hf::settings::type_name(spec->type), spec->default_value);
        }
    }
}

double sq_err(const std::vector<double>& a, const std::vector<double>& b, int d) {
    double s = 0.0;
    for (int i = 0; i < d; ++i) {
        const double e = a[static_cast<size_t>(i)] - b[static_cast<size_t>(i)];
        s += e * e;
    }
    return s;
}

void test_pillar1_v24a_lll_babai() {
    std::printf("\n=== [1] Pillar 1: V24-A Exact LLL (delta=3/4) + Babai EXL3 Quantizer ===\n");
    SplitMix64 rng(0x24A109190001ULL);

    // 1a. Exact Bareiss determinant sanity checks.
    {
        std::vector<i128> eye(16, 0);
        for (int i = 0; i < 4; ++i) eye[static_cast<size_t>(i * 4 + i)] = 1;
        const auto br = bareiss_det_i128(eye, 4);
        check(br.ok && br.det == 1, "bareiss_identity_4x4");

        // Unimodular matrix with det = -1.
        std::vector<i128> um = {
            1, 2, 0,
            0, 0, 1,
            0, 1, 3
        };
        const auto br2 = bareiss_det_i128(um, 3);
        check(br2.ok && br2.det == -1, "bareiss_unimodular_det_neg1");
    }

    // 1b. Exact Fincke-Pohst sphere-decoding CVP oracle comparison on d in {4, 6}.
    std::printf("  [CVP Oracle Verification (Fincke-Pohst)]\n");
    for (int d : {4, 6}) {
        const int n_bases = 8;
        const int n_targets = 12;
        double sum_lll_ratio = 0.0;
        double sum_unred_ratio = 0.0;
        double sum_naive_ratio = 0.0;
        double max_lll_ratio = 0.0;
        double max_unred_ratio = 0.0;
        double max_naive_ratio = 0.0;
        int count = 0;

        for (int bi = 0; bi < n_bases; ++bi) {
            std::vector<double> H, B;
            check(build_hessian_skewed_lattice(rng, d, 250.0, true, H, B), "cvp_build_lattice");
            std::vector<double> Bs0, mu0, ns0;
            gram_schmidt_cols(B, d, Bs0, mu0, ns0);

            const LllResult lll = lll_reduce(B, d, 0.75);
            check(lll.ok, "cvp_lll_ok");
            check(lll.det_u_ok && (lll.det_u == 1 || lll.det_u == -1), "cvp_lll_det_u_pm1");
            check(lll.size_reduced_ok, "cvp_lll_size_reduced");
            check(lll.lovasz_ok, "cvp_lll_lovasz");
            check(lll.recon_err < 1e-8, "cvp_lll_recon_err");

            for (int ti = 0; ti < n_targets; ++ti) {
                std::vector<double> y(static_cast<size_t>(d), 0.0);
                for (int r = 0; r < d; ++r) y[static_cast<size_t>(r)] = rng.uniform(-10.0, 10.0);

                const auto x_naive_ok_vec = [&]() {
                    std::vector<double> xn;
                    const bool ok = naive_axis_round(B, y, d, xn);
                    check(ok, "naive_round_ok");
                    return xn;
                }();
                const auto x_unred = babai_nearest_plane(B, Bs0, ns0, y, d);
                const auto x_lll = babai_nearest_plane(lll.B_red, lll.B_star, lll.norm_sq, y, d);
                const auto cvp = exact_cvp_sphere(lll.B_red, lll.B_star, lll.mu, lll.norm_sq, y, d);
                check(cvp.ok, "cvp_exact_finished");

                const double d_opt = std::sqrt(std::max(cvp.dist2, 1e-18));
                const double d_lll = std::sqrt(sq_err(y, x_lll, d));
                const double d_unred = std::sqrt(sq_err(y, x_unred, d));
                const double d_naive = std::sqrt(sq_err(y, x_naive_ok_vec, d));
                check(d_lll + 1e-9 >= d_opt, "cvp_optimality_lll");
                check(d_unred + 1e-9 >= d_opt, "cvp_optimality_unred");

                const double r_lll = d_lll / d_opt;
                const double r_unred = d_unred / d_opt;
                const double r_naive = d_naive / d_opt;
                sum_lll_ratio += r_lll;
                sum_unred_ratio += r_unred;
                sum_naive_ratio += r_naive;
                max_lll_ratio = std::max(max_lll_ratio, r_lll);
                max_unred_ratio = std::max(max_unred_ratio, r_unred);
                max_naive_ratio = std::max(max_naive_ratio, r_naive);
                ++count;
            }
        }
        const double mean_lll = sum_lll_ratio / count;
        const double mean_unred = sum_unred_ratio / count;
        const double mean_naive = sum_naive_ratio / count;
        std::printf("    d=%d: mean_ratio LLL=%.4fx (max %.4fx) | Unred=%.4fx (max %.4fx) | Naive=%.4fx (max %.4fx)\n",
                    d, mean_lll, max_lll_ratio, mean_unred, max_unred_ratio, mean_naive, max_naive_ratio);
        check(mean_lll <= 1.05, "cvp_lll_within_1_05x");
    }

    // 1c. Hessian-skewed sweep across d in {4, 6, 8, 16}, kappa in {10, 200, 500}.
    std::printf("  [Hessian-Skewed Sheared EXL3 Sweep (|det(U)|==1, B_red==B*U<1e-8)]\n");
    std::printf("    %3s %5s %14s %10s %10s %10s %9s %9s %7s\n",
                "d", "kappa", "OD_bef->aft", "MSE_naive", "MSE_unred", "MSE_LLL",
                "dB_naive", "dB_unred", "swaps");
    for (int d : {4, 6, 8, 16}) {
        for (double kappa : {10.0, 200.0, 500.0}) {
            const int n_bases = (d == 16) ? 16 : 24;
            const int n_targets = 20;
            double mse_naive = 0.0;
            double mse_unred = 0.0;
            double mse_lll = 0.0;
            double sum_od_bef = 0.0;
            double sum_od_aft = 0.0;
            double sum_swaps = 0.0;
            int total_t = 0;

            for (int bi = 0; bi < n_bases; ++bi) {
                std::vector<double> H, B;
                check(build_hessian_skewed_lattice(rng, d, kappa, true, H, B), "sweep_build");
                std::vector<double> Bs0, mu0, ns0;
                gram_schmidt_cols(B, d, Bs0, mu0, ns0);

                const LllResult lll = lll_reduce(B, d, 0.75);
                check(lll.ok, "sweep_lll_ok");
                check(lll.det_u_ok && (lll.det_u == 1 || lll.det_u == -1), "sweep_det_u_pm1");
                check(lll.recon_err < 1e-8, "sweep_recon_err");
                check(lll.size_reduced_ok, "sweep_size_reduced");
                check(lll.lovasz_ok, "sweep_lovasz");

                sum_od_bef += lll.od_before;
                sum_od_aft += lll.od_after;
                sum_swaps += static_cast<double>(lll.swaps);

                for (int ti = 0; ti < n_targets; ++ti) {
                    std::vector<double> y(static_cast<size_t>(d), 0.0);
                    for (int r = 0; r < d; ++r) y[static_cast<size_t>(r)] = rng.uniform(-12.0, 12.0);
                    std::vector<double> xn;
                    check(naive_axis_round(B, y, d, xn), "sweep_naive_ok");
                    const auto xu = babai_nearest_plane(B, Bs0, ns0, y, d);
                    const auto xl = babai_nearest_plane(lll.B_red, lll.B_star, lll.norm_sq, y, d);
                    mse_naive += sq_err(y, xn, d) / d;
                    mse_unred += sq_err(y, xu, d) / d;
                    mse_lll += sq_err(y, xl, d) / d;
                    ++total_t;
                }
            }
            mse_naive /= total_t;
            mse_unred /= total_t;
            mse_lll /= total_t;
            const double db_vs_naive = 10.0 * std::log10(mse_naive / mse_lll);
            const double db_vs_unred = 10.0 * std::log10(mse_unred / mse_lll);
            std::printf("    %3d %5.0f %6.2e->%5.2f %10.3f %10.3f %10.3f %+8.2f %+8.2f %7.1f\n",
                        d, kappa,
                        sum_od_bef / n_bases, sum_od_aft / n_bases,
                        mse_naive, mse_unred, mse_lll,
                        db_vs_naive, db_vs_unred, sum_swaps / n_bases);

            if (kappa >= 499.0 && (d == 4 || d == 8 || d == 16)) {
                check(db_vs_naive >= 10.0, "sweep_k500_beats_naive_10db");
                if (d == 4) check(db_vs_unred >= 2.5, "sweep_k500_d4_beats_unred");
                if (d == 8) check(db_vs_unred >= 1.5, "sweep_k500_d8_beats_unred");
                if (d == 16) check(db_vs_unred >= 0.8, "sweep_k500_d16_beats_unred");
            }
        }
    }

    // 1d. Mandatory Off-Diagonal kappa Gate: exact 0.0000 dB noop on H=I and diagonal H.
    std::printf("  [Off-Diagonal kappa Gate Verification]\n");
    for (int d : {8, 16}) {
        // Isotropic H = I
        std::vector<double> H_eye(static_cast<size_t>(d * d), 0.0);
        for (int i = 0; i < d; ++i) H_eye[static_cast<size_t>(i * d + i)] = 1.0;
        const auto g_eye = evaluate_lll_gate(H_eye, d);
        check(!g_eye.run_lll && g_eye.is_spd && std::fabs(g_eye.offdiag_ratio) < 1e-15, "gate_eye_false");

        // Diagonal H = diag(1..500)
        std::vector<double> H_diag(static_cast<size_t>(d * d), 0.0);
        for (int i = 0; i < d; ++i) {
            const double val = std::pow(500.0, static_cast<double>(i) / static_cast<double>(d - 1));
            H_diag[static_cast<size_t>(i * d + i)] = val;
        }
        const auto g_diag = evaluate_lll_gate(H_diag, d);
        check(!g_diag.run_lll && g_diag.is_spd && g_diag.kappa > 499.0 && g_diag.offdiag_ratio < 1e-15,
              "gate_diag_false_despite_high_kappa");

        // Confirm exact 0.0000 dB gain on diagonal H even if LLL is forced.
        std::vector<double> L_diag;
        check(cholesky_lower(H_diag, d, L_diag), "diag_chol_ok");
        std::vector<double> B_diag(static_cast<size_t>(d * d), 0.0);
        for (int c = 0; c < d; ++c) {
            for (int r = 0; r < d; ++r) B_diag[static_cast<size_t>(c * d + r)] = L_diag[static_cast<size_t>(c * d + r)];
        }
        std::vector<double> Bs_d, mu_d, ns_d;
        gram_schmidt_cols(B_diag, d, Bs_d, mu_d, ns_d);
        const LllResult lll_d = lll_reduce(B_diag, d, 0.75);
        check(lll_d.ok, "diag_lll_ok");
        double mse_u = 0.0, mse_l = 0.0;
        for (int ti = 0; ti < 32; ++ti) {
            std::vector<double> y(static_cast<size_t>(d), 0.0);
            for (int r = 0; r < d; ++r) y[static_cast<size_t>(r)] = rng.uniform(-10.0, 10.0);
            const auto xu = babai_nearest_plane(B_diag, Bs_d, ns_d, y, d);
            const auto xl = babai_nearest_plane(lll_d.B_red, lll_d.B_star, lll_d.norm_sq, y, d);
            mse_u += sq_err(y, xu, d);
            mse_l += sq_err(y, xl, d);
        }
        const double diag_db = 10.0 * std::log10(mse_u / mse_l);
        check(std::fabs(diag_db) < 1e-12, "diag_exact_0db_noop");

        // Sheared kappa=500 H must trigger the gate!
        std::vector<double> H_sh, B_sh;
        check(build_hessian_skewed_lattice(rng, d, 500.0, true, H_sh, B_sh), "gate_sh_build");
        const auto g_sh = evaluate_lll_gate(H_sh, d);
        check(g_sh.run_lll && g_sh.is_spd && g_sh.kappa >= 50.0 && g_sh.offdiag_ratio > 1e-3,
              "gate_sheared_true");
        std::vector<double> y0(static_cast<size_t>(d), 1.5);
        const auto gq_diag = quantize_lll_babai_gated(H_diag, y0, d);
        const auto gq_sh = quantize_lll_babai_gated(H_sh, y0, d);
        check(!gq_diag.ran_lll && gq_sh.ran_lll, "gated_quant_dispatch");
        std::printf("    d=%2d: I->run=%d (off=%.1e) | diag->run=%d (k=%.1f, dB=%.4f) | sheared->run=%d (k=%.1f, off=%.3f)\n",
                    d, g_eye.run_lll ? 1 : 0, g_eye.offdiag_ratio,
                    g_diag.run_lll ? 1 : 0, g_diag.kappa, diag_db,
                    g_sh.run_lll ? 1 : 0, g_sh.kappa, g_sh.offdiag_ratio);
    }

    // 1e. Real C++ latency benchmark (us/block) for d=8 and d=16.
    std::printf("  [C++20 LLL+Babai Latency Benchmark]\n");
    for (int d : {8, 16}) {
        const int n_blocks = (d == 8) ? 200 : 100;
        std::vector<std::vector<double>> bases;
        std::vector<std::vector<double>> targets;
        bases.reserve(static_cast<size_t>(n_blocks));
        targets.reserve(static_cast<size_t>(n_blocks));
        for (int i = 0; i < n_blocks; ++i) {
            std::vector<double> H, B;
            build_hessian_skewed_lattice(rng, d, 500.0, true, H, B);
            std::vector<double> y(static_cast<size_t>(d), 0.0);
            for (int r = 0; r < d; ++r) y[static_cast<size_t>(r)] = rng.uniform(-10.0, 10.0);
            bases.push_back(std::move(B));
            targets.push_back(std::move(y));
        }
        const auto t0 = std::chrono::steady_clock::now();
        volatile double sink = 0.0;
        int total_swaps = 0;
        for (int i = 0; i < n_blocks; ++i) {
            const LllResult lll = lll_reduce(bases[static_cast<size_t>(i)], d, 0.75);
            const auto xh = babai_nearest_plane(lll.B_red, lll.B_star, lll.norm_sq,
                                                targets[static_cast<size_t>(i)], d);
            sink += xh[0];
            total_swaps += lll.swaps;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us_total = std::chrono::duration<double, std::micro>(t1 - t0).count();
        std::printf("    d=%2d (k=500 sheared, %d blocks): %.2f us/block (avg_swaps=%.1f, sink=%.2e)\n",
                    d, n_blocks, us_total / n_blocks,
                    static_cast<double>(total_swaps) / n_blocks, static_cast<double>(sink));
    }
}

void test_pillar2_v24c1_shapley_folkman(const ExpertHitsPin& pin) {
    std::printf("\n=== [2] Pillar 2: V24-C1 Exact Shapley-Folkman Dantzig-Wolfe (N=14,336 Real 14W) ===\n");
    const size_t N = static_cast<size_t>(pin.total_layers) * static_cast<size_t>(pin.experts_per_layer);
    check(N == 14336, "pin_n_14336");
    check(pin.total_hits == 7860480050ULL, "pin_14w_total_hits");
    check(pin.zero_hits == 3, "pin_14w_zero_hits");
    std::printf("  Pin loaded: %dx%d=%zu experts, total_hits=%llu, zero_hits=%d\n",
                pin.total_layers, pin.experts_per_layer, N,
                static_cast<unsigned long long>(pin.total_hits), pin.zero_hits);

    SplitMix64 rng(0x24C109190001ULL);
    const std::array<double, kSfNumBudgets> B_FULL = {16400.0, 2701.8, 6.20};
    const double total_hits_d = static_cast<double>(pin.total_hits);

    std::vector<ExpertTierRow> table;
    table.reserve(N);
    for (int l = 0; l < pin.total_layers; ++l) {
        const double cs = std::cos(3.14159265358979323846 * static_cast<double>(l) / 27.0);
        const double layer_sens = 0.35 + 1.85 * cs * cs;
        for (int e = 0; e < pin.experts_per_layer; ++e) {
            const double hits = static_cast<double>(pin.counts[static_cast<size_t>(l)][static_cast<size_t>(e)]);
            const double p_i = (hits + 1.0) / (total_hits_d + 14336.0);
            const double w_i = (p_i * 1000.0) * layer_sens;
            const double j_e8 = 1.0 + 0.05 * (rng.next_f64() - 0.5);
            const double ocu_pro7 = p_i * 420.0;
            const double ocu_cold = p_i * 65.0;
            ExpertTierRow row;
            row.util = {w_i * 1.000 * j_e8, w_i * 0.945, w_i * 0.865, w_i * 0.220};
            row.cost[0] = {1.66, 0.0, 0.0};
            row.cost[1] = {1.36, 0.0, 0.0};
            row.cost[2] = {0.0, 1.38, ocu_pro7};
            row.cost[3] = {0.0, 0.0, ocu_cold};
            table.push_back(row);
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    const ShapleyFolkmanResult sf = solve_shapley_folkman_dw(table, B_FULL);
    const auto t1 = std::chrono::steady_clock::now();
    const double solve_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const GreedyLayerResult gr = naive_greedy_layer_local(table, B_FULL, 28, 512);

    std::printf("  DW iters=%d, cols=%d, time=%.2f ms\n", sf.dw_iters, sf.n_cols, solve_ms);
    std::printf("  D* = %.6f | LP* = %.6f | P_int = %.6f | gap_abs = %.6f (%.5f%%) | SF_bound = %.6f\n",
                sf.dual_opt, sf.lp_opt, sf.primal_int, sf.gap_abs, sf.gap_rel * 100.0, sf.sf_theory_bound);
    std::printf("  n_frac: pre_reduce=%d -> post_Caratheodory=%d (<=3)\n", sf.n_frac_pre_reduce, sf.n_frac);
    std::printf("  Usage: XTX=%.2f/%.1f MiB | Pro7=%.2f/%.1f MiB | OCuLink=%.4f/%.2f GB/s\n",
                sf.usage[0], B_FULL[0], sf.usage[1], B_FULL[1], sf.usage[2], B_FULL[2]);
    std::printf("  Dual lambda = (%.6f, %.6f, %.6f)\n", sf.lam[0], sf.lam[1], sf.lam[2]);
    std::printf("  Tiers: [E8=%d, BW16=%d, Pro7=%d, Cold=%d]\n",
                sf.tier_counts[0], sf.tier_counts[1], sf.tier_counts[2], sf.tier_counts[3]);
    std::printf("  Greedy layer-local: raw=(%.2f, %.2f, %.4f GB/s, breach=%d) -> repaired P=%.6f (loss=%.2f%% vs SF)\n",
                gr.raw_usage[0], gr.raw_usage[1], gr.raw_usage[2],
                gr.raw_breaches_budget ? 1 : 0, gr.repaired_primal,
                100.0 * (sf.primal_int - gr.repaired_primal) / sf.primal_int);

    check(sf.ok && sf.feasible, "sf_full_ok_feasible");
    check(sf.usage[0] <= B_FULL[0] + 1e-6 && sf.usage[0] + 6300.0 <= 22700.0 + 1e-6, "sf_full_xtx_budget");
    check(sf.usage[1] <= B_FULL[1] + 1e-6, "sf_full_pro7_budget");
    check(sf.usage[2] <= B_FULL[2] + 1e-6, "sf_full_ocu_budget");
    check(sf.lam[0] > 0.0 && sf.lam[1] > 0.0 && sf.lam[2] > 0.0, "sf_full_all3_dual_pos");
    check(sf.n_frac <= 3, "sf_full_n_frac_le_3");
    check(sf.gap_rel < 0.0005, "sf_full_gap_lt_0_05pct");
    check(sf.gap_abs <= sf.sf_theory_bound + 1e-9, "sf_full_within_sf_bound");
    check(sf.primal_int <= sf.dual_opt + 1e-9, "sf_full_weak_duality");
    check(sf.tier_counts[0] > 0 && sf.tier_counts[1] > 0 && sf.tier_counts[2] > 0 && sf.tier_counts[3] > 0,
          "sf_full_all4_tiers_active");
    check(gr.raw_breaches_budget, "greedy_raw_breaches_oculink");
    check(sf.primal_int > gr.repaired_primal * 1.02, "sf_beats_greedy_repaired_2pct");

    // Cross-check exact Pareto-DP oracle vs exhaustive 4^7 brute force.
    std::vector<ExpertTierRow> t7;
    for (int k = 0; k < 7; ++k) {
        const double w = rng.uniform(1.0, 10.0);
        ExpertTierRow row;
        row.util = {w * 1.0, w * 0.94, w * 0.85, w * 0.30};
        row.cost[0] = {1.64, 0.0, 0.0};
        row.cost[1] = {1.34, 0.0, 0.0};
        row.cost[2] = {0.0, 1.38, w * 0.12};
        row.cost[3] = {0.0, 0.0, w * 0.02};
        t7.push_back(row);
    }
    const std::array<double, kSfNumBudgets> B7 = {7.5, 2.8, 0.95};
    const double dp7 = exact_pareto_dp_oracle(t7, B7);
    double bf7 = -1.0;
    for (uint32_t code = 0; code < 16384u; ++code) {
        uint32_t tmp = code;
        double uu = 0.0, c0 = 0.0, c1 = 0.0, c2 = 0.0;
        for (int k = 0; k < 7; ++k) {
            const uint32_t t = tmp & 3u;
            tmp >>= 2u;
            uu += t7[static_cast<size_t>(k)].util[t];
            c0 += t7[static_cast<size_t>(k)].cost[t][0];
            c1 += t7[static_cast<size_t>(k)].cost[t][1];
            c2 += t7[static_cast<size_t>(k)].cost[t][2];
        }
        if (c0 <= B7[0] + 1e-9 && c1 <= B7[1] + 1e-9 && c2 <= B7[2] + 1e-9 && uu > bf7) bf7 = uu;
    }
    check(std::fabs(dp7 - bf7) < 1e-9, "pareto_dp_matches_4pow7_bruteforce");

    // Verify 6 real-anchored N=24 instances against exact Pareto-DP oracle.
    int violations = 0;
    double mean_opt_gap = 0.0;
    double mean_sf_gap = 0.0;
    for (int inst = 0; inst < 6; ++inst) {
        std::vector<ExpertTierRow> t24;
        for (int k = 0; k < 24; ++k) {
            const int l = (inst * 4 + k) % 28;
            const int e = (inst * 79 + k * 21) % 512;
            const double p_k = (static_cast<double>(pin.counts[static_cast<size_t>(l)][static_cast<size_t>(e)]) + 1.0) /
                               (total_hits_d + 14336.0);
            const double w = 1.0 + p_k * 20000.0 + rng.uniform(0.0, 2.0);
            ExpertTierRow row;
            row.util = {w * 1.00, w * 0.95, w * 0.87, w * 0.30};
            row.cost[0] = {1.64, 0.0, 0.0};
            row.cost[1] = {1.34, 0.0, 0.0};
            row.cost[2] = {0.0, 1.38, w * 0.08};
            row.cost[3] = {0.0, 0.0, w * 0.01};
            t24.push_back(row);
        }
        const std::array<double, kSfNumBudgets> B24 = {26.5, 5.6, 1.35};
        const auto sf24 = solve_shapley_folkman_dw(t24, B24);
        const double opt24 = exact_pareto_dp_oracle(t24, B24);
        const bool ok = sf24.ok && sf24.feasible && sf24.n_frac <= 3 &&
                        sf24.dual_opt + 1e-8 >= opt24 &&
                        opt24 + 1e-8 >= sf24.primal_int &&
                        (sf24.dual_opt - opt24) <= sf24.sf_theory_bound + 1e-8 &&
                        (sf24.dual_opt - sf24.primal_int) <= sf24.sf_theory_bound + 1e-8;
        if (!ok) ++violations;
        check(ok, "sf_n24_oracle_bound_ok");
        mean_opt_gap += (sf24.dual_opt - opt24) / sf24.dual_opt;
        mean_sf_gap += (sf24.dual_opt - sf24.primal_int) / sf24.dual_opt;
    }
    std::printf("  Exact Oracle N=7 (4^7=16,384): |DP - BF| = %.2e | N=24 (6 inst): violations=%d/6, mean_opt_gap=%.3f%%, mean_sf_gap=%.3f%%\n",
                std::fabs(dp7 - bf7), violations,
                100.0 * mean_opt_gap / 6.0, 100.0 * mean_sf_gap / 6.0);
}

void test_pillar3_v24c2_drazin_kemeny(const ExpertHitsPin& pin) {
    std::printf("\n=== [3] Pillar 3: V24-C2 Exact Perron-Frobenius + Drazin A^# Directed Kemeny Cut (n=32) ===\n");
    const std::vector<double> P = build_directed_moe_markov(pin.counts);
    const KemenyAnalysisResult res = analyze_markov_drazin_kemeny(P, 32, 1.0, 3.2, 18.5);
    check(res.ok, "kemeny_ok");
    check(res.stat_l1 < 1e-13, "kemeny_stat_l1_lt_1e13");
    check(res.pi_power_diff < 1e-12, "kemeny_pi_power_match");
    check(res.pi_min > 0.0, "kemeny_pi_positive");
    check(res.db_asym > 0.1, "kemeny_directed_nonreversible");
    check(res.inv_err < 1e-11, "kemeny_Z_inv_err");
    check(res.ax1 < 1e-11, "drazin_ax1_lt_1e11");
    check(res.ax2 < 1e-11, "drazin_ax2_lt_1e11");
    check(res.ax3 < 1e-11, "drazin_ax3_lt_1e11");
    check(res.kemeny_spread < 1e-11, "kemeny_spread_lt_1e11");
    check(res.kemeny_tr_err < 1e-11, "kemeny_tr_err_lt_1e11");
    check(std::fabs(res.tr_a_sharp - res.kemeny_k) < 1e-11, "kemeny_eq_tr_a_sharp");

    const double red_vs_hot = 100.0 * (1.0 - res.kemeny_cut.p_cross / res.hotperm.p_cross);
    const double red_vs_rnd = 100.0 * (1.0 - res.kemeny_cut.p_cross / res.rand_avg.p_cross);
    const double kmix_red_vs_hot = 100.0 * (1.0 - res.kemeny_cut.kemeny_mix_us / res.hotperm.kemeny_mix_us);
    const double kmix_red_vs_rnd = 100.0 * (1.0 - res.kemeny_cut.kemeny_mix_us / res.rand_avg.kemeny_mix_us);

    std::printf("  ||pi P - pi||_1 = %.2e | power_diff = %.2e | db_asym = %.4f | Z_inv_err = %.2e\n",
                res.stat_l1, res.pi_power_diff, res.db_asym, res.inv_err);
    std::printf("  Drazin axioms: ax1=%.2e, ax2=%.2e, ax3=%.2e\n", res.ax1, res.ax2, res.ax3);
    std::printf("  Kemeny K = %.6f | tr(A^#) = %.6f | row_spread = %.2e | tr_err = %.2e\n",
                res.kemeny_k, res.tr_a_sharp, res.kemeny_spread, res.kemeny_tr_err);
    std::printf("  %-26s %10s %10s %11s %10s %10s\n",
                "Policy", "p_cross", "E[step]us", "K_mix(us)", "RetSteps", "XTX_mass");
    std::printf("  %-26s %10.4f %10.3f %11.2f %10.2f %10.4f\n",
                "RANDOM (20 splits)", res.rand_avg.p_cross, res.rand_avg.exp_step_us,
                res.rand_avg.kemeny_mix_us, res.rand_avg.mfpt_return_steps, res.rand_avg.xtx_mass);
    std::printf("  %-26s %10.4f %10.3f %11.2f %10.2f %10.4f\n",
                "NAIVE_STATIC_HOTPERM", res.hotperm.p_cross, res.hotperm.exp_step_us,
                res.hotperm.kemeny_mix_us, res.hotperm.mfpt_return_steps, res.hotperm.xtx_mass);
    std::printf("  %-26s %10.4f %10.3f %11.2f %10.2f %10.4f\n",
                "KEMENY_MINIMIZING_TIER_CUT", res.kemeny_cut.p_cross, res.kemeny_cut.exp_step_us,
                res.kemeny_cut.kemeny_mix_us, res.kemeny_cut.mfpt_return_steps, res.kemeny_cut.xtx_mass);
    std::printf("  Cross-chip reduction: %.2f%% vs HotPerm (>=45%%) | %.2f%% vs Random (>=60%%)\n",
                red_vs_hot, red_vs_rnd);
    std::printf("  K_mix reduction:      %.2f%% vs HotPerm | %.2f%% vs Random\n",
                kmix_red_vs_hot, kmix_red_vs_rnd);

    check(red_vs_hot >= 45.0, "kemeny_cut_ge_45pct_vs_hotperm");
    check(red_vs_rnd >= 60.0, "kemeny_cut_ge_60pct_vs_random");
    check(res.kemeny_cut.kemeny_mix_us < res.hotperm.kemeny_mix_us, "kemeny_mix_beats_hotperm");
    check(res.hotperm.kemeny_mix_us < res.rand_avg.kemeny_mix_us, "hotperm_beats_random");
}

}  // namespace

int main() {
    test_settings_registry_defaults();
    test_pillar1_v24a_lll_babai();

    const std::string json_path = "/home/hornung/AI/scratch/w147_rocket/live_expert_hits_14waves.json";
    const ExpertHitsPin pin = parse_expert_hits_json(json_path);
    check(pin.ok, "load_14w_expert_hits_json", json_path.c_str());
    if (pin.ok) {
        test_pillar2_v24c1_shapley_folkman(pin);
        test_pillar3_v24c2_drazin_kemeny(pin);
    }

    std::printf("\n=== SUMMARY: PASS=%d FAIL=%d ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
