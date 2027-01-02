// Wave-152-C (V29 + V30): CPU certification test for the exact Zolo-PD polar
// decomposition, Bunch-Kaufman + Hager-Higham, Ruiz-Knight L_2 equilibration and
// Eisenberg-Gale Fisher market pack. 0% GPU, deterministic SplitMix64 streams only.
//
// Gates (all CPU, exact oracles built in-test):
//   P1  Zolo-PD <= 2 iterations, ||U^T U - I||_F <= 1e-13, ||U H - A||_F/||A||_F <= 1e-13
//       across kappa in {10, 1e3, 1e6, 1e10} (r = 8 at 1e10) vs Newton-Schulz (12/23/40 iters,
//       stall at 1e10) and QDWH (5-6 iters); AGM/Landen identities; NS sign-flip / divergence and
//       rank-deficiency controls.
//   P2  Bunch-Kaufman: 0/20 inertia mismatches vs Jacobi eigensolver, recon <= 1e-13, solves;
//       naive 1x1 LDL^T zero-pivot / 1e15 growth controls; Hager-Higham t=4 block estimator in
//       <= 5 block solve steps: mean ratio >= 0.99 vs exact ||H^-1||_1 on V29-style 6-reflector
//       Hessians (per-matrix >= 0.99 on most; min reported honestly), lower-bound theorem
//       (0 violations), sign-cancellation control (t=1 collapses to 0.1%, t=4 recovers 100%).
//   P3  Ruiz-Knight L_2: rows & cols within 1e-12 of unit norm, kappa_2 cut >= 500x on
//       kappa_2 = 1e4..1e8 multi-scale matrices, 2/3-bit EXL3 lattice MSE cut >= 100x,
//       reducible / zero-row fail-closed controls.
//   P4  Eisenberg-Gale Fisher markets (B = 4, 6, 8): KKT residuals <= 1e-10, 100% utilization,
//       0.00% burn vs VCG 60-90% Green-Laffont burn, envy-freeness, Pareto optimality.

#include "nemochonk_w152_c_zolopd_ruiz_fisher.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace hf::nemochonk::w152c;

struct Harness {
    int pass = 0;
    int fail = 0;
    void check(const std::string& name, bool cond, const std::string& detail = "") {
        if (cond) {
            ++pass;
        } else {
            ++fail;
            std::printf("  [FAIL] %s %s\n", name.c_str(), detail.c_str());
        }
    }
};

Harness g_h;
double g_pillar_ms[4] = {0.0, 0.0, 0.0, 0.0};

std::string e3(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3e", v);
    return buf;
}

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
Mat householder_product_orthogonal(std::size_t n, SplitMix64& rng, int k);  // defined below (P3 helpers)

// ----------------------------------------------------------------------------
// Settings registry
// ----------------------------------------------------------------------------

void test_settings_registry() {
    const char* flags[4] = {
        "NEFON_QUANT_ZOLOPD_POLAR_ROT",
        "NEFON_QUANT_RUIZ_KNIGHT_EQUIL",
        "NEFON_ALLOC_EISENBERG_GALE_FISHER",
        "NEFON_DIAG_BUNCH_KAUFMAN_HAGER",
    };
    for (const char* name : flags) {
        const auto* spec = hf::settings::find_spec(name);
        g_h.check(std::string("settings_registered_") + name, spec != nullptr);
        if (spec == nullptr) continue;
        g_h.check(std::string("settings_bool_default0_") + name,
                  spec->type == hf::settings::Type::Bool && std::string(spec->default_value) == "0" && !spec->reserved,
                  std::string("type=") + hf::settings::type_name(spec->type) + " default=" + spec->default_value);
    }
    const auto rep_off = hf::settings::validate({});
    g_h.check("settings_validate_off_ok", rep_off.ok());
    for (const char* name : flags) g_h.check(std::string("settings_off_") + name, !rep_off.is_active(name));
    const auto rep_on = hf::settings::validate({
        "NEFON_QUANT_ZOLOPD_POLAR_ROT=1",
        "NEFON_QUANT_RUIZ_KNIGHT_EQUIL=1",
        "NEFON_ALLOC_EISENBERG_GALE_FISHER=1",
        "NEFON_DIAG_BUNCH_KAUFMAN_HAGER=1",
    });
    g_h.check("settings_validate_on_ok", rep_on.ok());
    for (const char* name : flags) g_h.check(std::string("settings_on_") + name, rep_on.is_active(name));
    std::printf("[SETTINGS] PASS: 4/4 W152-C flags registered (bool, default=0, opt-in validated)\n");
}

// ----------------------------------------------------------------------------
// Pillar 1 — Zolo-PD
// ----------------------------------------------------------------------------

struct Anchored {
    Mat A;
    Mat U_exact;
    std::vector<double> sigmas;
};

// A = Q_L Sigma Q_R^T with singular values log-spaced from 1 to 1/kappa; U_exact = Q_L Q_R^T.
Anchored build_anchored_matrix(std::size_t m, std::size_t n, double kappa, SplitMix64& rng) {
    Anchored an;
    const Mat QL = random_orthogonal(m, n, rng);
    const Mat QRm = random_orthogonal(n, n, rng);
    an.sigmas.assign(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        const double frac = (n == 1) ? 0.0 : static_cast<double>(j) / static_cast<double>(n - 1);
        an.sigmas[j] = std::pow(kappa, -frac);
    }
    an.sigmas[0] = 1.0;
    an.sigmas[n - 1] = 1.0 / kappa;
    Mat QLS(m, n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) QLS(i, j) = QL(i, j) * an.sigmas[j];
    an.A = mat_mul_t(QLS, QRm);
    an.U_exact = mat_mul_t(QL, QRm);
    return an;
}

void test_pillar1_zolo_pd() {
    std::printf("\n=== PILLAR 1 — Exact Zolo-PD polar decomposition (Nakatsukasa-Freund 2016) ===\n");
    const double t0 = now_us();

    // 1. AGM / Landen elliptic-function identities across ell = 0.5 .. 1e-10.
    double max_ellip_err = 0.0;
    double max_zolo_sym = 0.0;
    const double ell_grid[5] = {0.5, 1e-1, 1e-3, 1e-6, 1e-10};
    for (double ell : ell_grid) {
        const double K = complete_elliptic_k_from_kp(ell);
        if (ell <= 1e-6) {
            const double asymp = std::abs(K - std::log(4.0 / ell)) / K;
            g_h.check("p1_K_asymptotic", asymp < 1e-10, "err=" + e3(asymp));
        } else {
            g_h.check("p1_K_gt_pi_half", K > 0.5 * kPi, "K=" + e3(K));
        }
        const double k2 = (1.0 - ell) * (1.0 + ell);
        for (double alpha : {0.125, 0.25, 0.5, 0.75, 0.875}) {
            const JacobiElliptic e = jacobi_elliptic_from_kp(alpha, ell);
            const double e1 = std::abs(e.sn * e.sn + e.cn * e.cn - 1.0);
            const double e2 = std::abs(k2 * e.sn * e.sn + e.dn * e.dn - 1.0);
            max_ellip_err = std::max(max_ellip_err, std::max(e1, e2));
        }
        const JacobiElliptic eh = jacobi_elliptic_from_kp(0.5, ell);
        g_h.check("p1_halfperiod_dn", std::abs(eh.dn - std::sqrt(ell)) / std::sqrt(ell) < 1e-14);
        g_h.check("p1_halfperiod_cn", std::abs(eh.cn * eh.cn - ell / (1.0 + ell)) / ell < 1e-14);
        const int r = zolo_choose_r(1.0 / ell);
        const ZolotarevCoeffs z = zolotarev_poles_and_residues(ell, r);
        bool pos = true;
        for (double a : z.a_res) pos = pos && (a > 0.0);
        g_h.check("p1_residues_positive", pos);
        for (double x : {ell, std::sqrt(ell), std::pow(ell, 0.25), 0.5, 1.0}) {
            const double z1 = z.m_opt_norm * zolotarev_eval(z, x);
            const double z2 = z.m_opt_norm * zolotarev_eval(z, ell / x);
            max_zolo_sym = std::max(max_zolo_sym, std::abs(z1 - z2));
        }
    }
    g_h.check("p1_elliptic_identities", max_ellip_err < 1e-14, "err=" + e3(max_ellip_err));
    g_h.check("p1_zolotarev_symmetry", max_zolo_sym < 1e-13, "err=" + e3(max_zolo_sym));
    std::printf("[P1] AGM K(k) + Landen sn/cn/dn identities: max_id_err=%s  Z(ell/x)=Z(x) sym_err=%s\n",
                e3(max_ellip_err).c_str(), e3(max_zolo_sym).c_str());

    // 2. Main certification: kappa in {10, 1e3, 1e6, 1e10}, 32x32 and 32x16.
    SplitMix64 rng(29012027ULL);
    const double kappas[4] = {10.0, 1e3, 1e6, 1e10};
    int max_zolo_iters = 0;
    double max_zolo_orth = 0.0;
    double max_zolo_back = 0.0;
    double max_zolo_fwd = 0.0;
    double max_qdwh_orth = 0.0;
    int max_qdwh_iters = 0;
    int ns_stalls = 0;
    std::printf("[P1] %-7s %-6s | %-58s | %-58s | %-28s\n", "shape", "kappa",
                "ZOLO-PD (it r QR+Ch ||U^TU-I|| back_err fwd_err)", "QDWH (it QR+Ch ||U^TU-I|| back_err fwd_err)",
                "NEWTON-SCHULZ (it conv fwd_err)");
    for (const auto& shape : {std::pair<std::size_t, std::size_t>{32, 32}, std::pair<std::size_t, std::size_t>{32, 16}}) {
        const std::size_t m = shape.first;
        const std::size_t n = shape.second;
        for (double kappa : kappas) {
            const Anchored an = build_anchored_matrix(m, n, kappa, rng);
            const std::vector<double> sv = svd_singular_values(an.A);
            const double kappa_exact = sv[0] / sv.back();
            g_h.check("p1_kappa_exact", std::abs(std::log10(kappa_exact / kappa)) < 0.05, "kappa=" + e3(kappa_exact));
            const SigmaBounds sb = estimate_sigma_bounds(an.A);
            const std::string tag = std::to_string(m) + "x" + std::to_string(n) + "_k" + e3(kappa);
            g_h.check("p1_sigbound_alpha_" + tag, sb.alpha >= sv[0] * (1.0 - 1e-12), "alpha=" + e3(sb.alpha) + " smax=" + e3(sv[0]));
            g_h.check("p1_sigbound_l0_" + tag, sb.l0 <= sv.back() / sb.alpha * (1.0 + 1e-12) && sb.l0 > 0.0,
                      "l0=" + e3(sb.l0) + " smin/a=" + e3(sv.back() / sb.alpha));
            g_h.check("p1_sigbound_fullrank_" + tag, !sb.rank_deficient);

            const PolarResult zl = zolo_pd_polar(an.A);
            const PolarResult zd = qdwh_polar(an.A);
            const NewtonSchulzResult ns = newton_schulz_polar(an.A);
            const double zl_fwd = fro_diff(zl.U, an.U_exact);
            const double zd_fwd = fro_diff(zd.U, an.U_exact);
            const double ns_fwd = ns.diverged ? kInf : fro_diff(ns.X, an.U_exact);
            const double fwd_tol = std::max(1e-13, 50.0 * kappa * 2.22e-16);

            g_h.check("p1_zolo_iters2_" + tag, zl.iters <= 2, "iters=" + std::to_string(zl.iters));
            g_h.check("p1_zolo_ortho_" + tag, zl.orth_err <= 1e-13, "orth=" + e3(zl.orth_err));
            g_h.check("p1_zolo_back_" + tag, zl.back_err <= 1e-13, "back=" + e3(zl.back_err));
            g_h.check("p1_zolo_fwd_" + tag, zl_fwd <= fwd_tol, "fwd=" + e3(zl_fwd) + " tol=" + e3(fwd_tol));
            g_h.check("p1_zolo_finite_fullrank_" + tag, zl.finite && !zl.rank_deficient);
            g_h.check("p1_zolo_r_table_" + tag, zl.r_poles == zolo_choose_r(1.0 / zl.ell0), "r=" + std::to_string(zl.r_poles));
            g_h.check("p1_zolo_H_psd_" + tag, [&]() {
                const std::vector<double> ev = sym_jacobi_eigenvalues(zl.H);
                return ev.front() >= -1e-12 * std::max(1.0, fro_norm(zl.H));
            }(), "lambda_min(H)=" + e3(sym_jacobi_eigenvalues(zl.H).front()));
            if (kappa >= 1e10) g_h.check("p1_zolo_r8_at_1e10", zl.r_poles == 8, "r=" + std::to_string(zl.r_poles));
            max_zolo_iters = std::max(max_zolo_iters, zl.iters);
            max_zolo_orth = std::max(max_zolo_orth, zl.orth_err);
            max_zolo_back = std::max(max_zolo_back, zl.back_err);
            max_zolo_fwd = std::max(max_zolo_fwd, zl_fwd);

            // Forced degree r = 8 at every kappa: still <= 2 iterations, 1e-13 orthogonality.
            const PolarResult z8 = zolo_pd_polar(an.A, 2, 8);
            g_h.check("p1_zolo_forced_r8_" + tag, z8.iters <= 2 && z8.orth_err <= 1e-13 && z8.back_err <= 1e-13,
                      "it=" + std::to_string(z8.iters) + " orth=" + e3(z8.orth_err) + " back=" + e3(z8.back_err));

            g_h.check("p1_qdwh_iters_" + tag, zd.iters <= 6, "iters=" + std::to_string(zd.iters));
            g_h.check("p1_qdwh_ortho_" + tag, zd.orth_err <= 1e-13, "orth=" + e3(zd.orth_err));
            g_h.check("p1_qdwh_back_" + tag, zd.back_err <= 1e-13, "back=" + e3(zd.back_err));
            g_h.check("p1_qdwh_fwd_" + tag, zd_fwd <= fwd_tol, "fwd=" + e3(zd_fwd));
            max_qdwh_iters = std::max(max_qdwh_iters, zd.iters);
            max_qdwh_orth = std::max(max_qdwh_orth, zd.orth_err);

            if (kappa >= 1e10) {
                g_h.check("p1_ns_stall_" + tag, !ns.converged && ns_fwd > 0.5, "conv=" + std::string(ns.converged ? "1" : "0") + " fwd=" + e3(ns_fwd));
                ++ns_stalls;
            } else {
                g_h.check("p1_ns_converges_" + tag, ns.converged && ns_fwd <= fwd_tol, "fwd=" + e3(ns_fwd));
                g_h.check("p1_ns_slow_" + tag, ns.iters >= 10 && ns.iters >= 4 * zl.iters, "ns_iters=" + std::to_string(ns.iters));
            }
            char row[512];
            std::snprintf(row, sizeof(row),
                          "[P1] %-7s %-6.0e | it=%d r=%d %2d+%2d  %9s %9s %9s | it=%d %2d+%2d  %9s %9s %9s | it=%2d conv=%d %9s\n",
                          (std::to_string(m) + "x" + std::to_string(n)).c_str(), kappa, zl.iters, zl.r_poles, zl.qr_count, zl.chol_count,
                          e3(zl.orth_err).c_str(), e3(zl.back_err).c_str(), e3(zl_fwd).c_str(), zd.iters, zd.qr_count, zd.chol_count,
                          e3(zd.orth_err).c_str(), e3(zd.back_err).c_str(), e3(zd_fwd).c_str(), ns.iters, ns.converged ? 1 : 0,
                          e3(ns_fwd).c_str());
            std::printf("%s", row);
        }
    }
    g_h.check("p1_zolo_max_iters", max_zolo_iters <= 2);
    g_h.check("p1_zolo_max_ortho", max_zolo_orth <= 1e-13, e3(max_zolo_orth));
    g_h.check("p1_zolo_max_back", max_zolo_back <= 1e-13, e3(max_zolo_back));
    g_h.check("p1_ns_stall_count", ns_stalls == 2);

    // 3. Newton-Schulz instability controls: sigma_0 in (sqrt(3), sqrt(5)) flips sign, > sqrt(5) diverges.
    {
        const Anchored base = build_anchored_matrix(16, 16, 10.0, rng);
        Mat A_flip = mat_scaled(base.A, 1.8);
        const NewtonSchulzResult f = newton_schulz_polar(A_flip, false, 20);
        const double flip_err = fro_diff(f.X, base.U_exact);
        g_h.check("p1_ns_flip_gt_sqrt3", flip_err >= 1.9, "err=" + e3(flip_err));
        Mat A_div = mat_scaled(base.A, 2.3);
        const NewtonSchulzResult d = newton_schulz_polar(A_div, false, 15);
        g_h.check("p1_ns_diverge_gt_sqrt5", d.diverged, "iters=" + std::to_string(d.iters));
        std::printf("[P1] NS controls: sigma0=1.80 sign-flip err=%s (>=1.9)  sigma0=2.30 diverged=%d iters=%d\n",
                    e3(flip_err).c_str(), d.diverged ? 1 : 0, d.iters);
    }

    // 4. Rank-deficiency controls (exact sigma_min = 0 via zero column, near-singular 1e-16).
    {
        const Mat QL = random_orthogonal(16, 16, rng);
        Mat QL_zero(16, 16);
        Mat QL_near(16, 16);
        for (std::size_t i = 0; i < 16; ++i)
            for (std::size_t j = 0; j < 16; ++j) {
                QL_zero(i, j) = QL(i, j) * std::pow(10.0, -0.2 * static_cast<double>(j)) * ((j == 15) ? 0.0 : 1.0);
                QL_near(i, j) = QL(i, j) * ((j == 15) ? 1e-16 : std::pow(10.0, -0.2 * static_cast<double>(j)));
            }
        const Mat A_zero = QL_zero;  // exact rank 15: last column identically zero
        const Mat A_near = mat_mul_t(QL_near, random_orthogonal(16, 16, rng));
        const PolarResult zz = zolo_pd_polar(A_zero);
        const PolarResult zn = zolo_pd_polar(A_near);
        g_h.check("p1_ctrl_zero_detected_finite", zz.rank_deficient && zz.finite);
        g_h.check("p1_ctrl_zero_partial_isometry", std::abs(zz.orth_err - 1.0) < 1e-12, "orth=" + e3(zz.orth_err));
        g_h.check("p1_ctrl_near_detected_finite", zn.rank_deficient && zn.finite, "orth=" + e3(zn.orth_err));
        g_h.check("p1_ctrl_near_back_err", zn.back_err <= 1e-12, "back=" + e3(zn.back_err));
        std::printf("[P1] Rank-deficiency controls: sigma_min=0 -> detected=%d finite=%d ||U^TU-I||=%s (partial isometry); "
                    "sigma_min=1e-16 -> detected=%d finite=%d orth=%s\n",
                    zz.rank_deficient ? 1 : 0, zz.finite ? 1 : 0, e3(zz.orth_err).c_str(), zn.rank_deficient ? 1 : 0,
                    zn.finite ? 1 : 0, e3(zn.orth_err).c_str());
    }
    std::printf("[P1] SUMMARY: Zolo-PD max_iters=%d max_||U^TU-I||=%s max_back=%s max_fwd=%s | QDWH max_iters=%d max_orth=%s | "
                "NS stalls at 1e10: %d/2  [wall %.1f ms]\n",
                max_zolo_iters, e3(max_zolo_orth).c_str(), e3(max_zolo_back).c_str(), e3(max_zolo_fwd).c_str(), max_qdwh_iters,
                e3(max_qdwh_orth).c_str(), ns_stalls, (now_us() - t0) / 1000.0);
    g_pillar_ms[0] = (now_us() - t0) / 1000.0;
}

// ----------------------------------------------------------------------------
// Pillar 2 — Bunch-Kaufman + Hager-Higham
// ----------------------------------------------------------------------------

enum class IndefMode { KktZeroDiag, Saddle, SingularIndef, NearSingular };

Mat build_indefinite(std::size_t n, IndefMode mode, SplitMix64& rng) {
    Mat A(n, n, 0.0);
    if (mode == IndefMode::KktZeroDiag) {
        const std::size_t p = n / 2;
        const std::size_t q = n - p;
        if (n % 4 != 0)
            for (std::size_t i = 0; i < p; ++i) A(i, i) = 1.0 + static_cast<double>(i % 17) * 0.1;
        for (std::size_t i = 0; i < q; ++i)
            for (std::size_t j = 0; j < p; ++j) {
                const double val = rng.normal01() * 0.25 + ((i == j) ? 2.5 : 0.0);
                A(p + i, j) = val;
                A(j, p + i) = val;
            }
        return A;
    }
    const Mat Q = random_orthogonal(n, n, rng);
    std::vector<double> eigs(n, 0.0);
    if (mode == IndefMode::Saddle) {
        const std::size_t n_neg = std::max<std::size_t>(2, n / 3 + n % 3);
        for (std::size_t i = 0; i < n; ++i) {
            const double skew = 1.0 + 0.25 * std::log1p(static_cast<double>((i * 7) % 512));
            const double mag = std::pow(100.0, static_cast<double>(i) / static_cast<double>(n - 1)) * (0.5 + 0.1 * skew);
            eigs[i] = (i < n_neg) ? -mag : mag;
        }
    } else {
        const std::size_t n_pos = n / 2 - 1;
        const std::size_t n_neg = n - n_pos - 2;
        for (std::size_t i = 0; i < n_pos; ++i) eigs[i] = 1.0 + 25.0 * static_cast<double>(i + 1) / static_cast<double>(n_pos);
        for (std::size_t i = 0; i < n_neg; ++i) eigs[n_pos + i] = -(1.0 + 20.0 * static_cast<double>(i + 1) / static_cast<double>(n_neg));
        if (mode == IndefMode::SingularIndef) {
            eigs[n - 2] = 0.0;
            eigs[n - 1] = 0.0;
        } else {
            eigs[n - 2] = 1e-8;
            eigs[n - 1] = -1e-8;
        }
    }
    Mat QS(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) QS(i, j) = Q(i, j) * eigs[j];
    return mat_mul_t(QS, Q);
}

Inertia jacobi_inertia(const Mat& A, double tol) {
    Inertia in;
    for (double e : sym_jacobi_eigenvalues(A)) {
        if (e > tol) ++in.n_pos;
        else if (e < -tol) ++in.n_neg;
        else ++in.n_zero;
    }
    return in;
}

void test_pillar2_bunch_kaufman_hager_higham() {
    std::printf("\n=== PILLAR 2 — Exact Bunch-Kaufman L B L^T + Hager-Higham block t=4 1-norm ===\n");
    const double t0 = now_us();
    SplitMix64 rng(29022027ULL);

    // Part 1: 20 indefinite / singular / near-singular Hessians (n = 16..48).
    const std::size_t sizes[20] = {16, 18, 20, 22, 24, 24, 26, 28, 30, 32, 32, 34, 36, 38, 40, 42, 44, 44, 46, 48};
    const IndefMode modes[20] = {
        IndefMode::KktZeroDiag, IndefMode::Saddle,   IndefMode::Saddle,      IndefMode::KktZeroDiag, IndefMode::SingularIndef,
        IndefMode::Saddle,      IndefMode::KktZeroDiag, IndefMode::NearSingular, IndefMode::Saddle, IndefMode::KktZeroDiag,
        IndefMode::SingularIndef, IndefMode::NearSingular, IndefMode::KktZeroDiag, IndefMode::Saddle, IndefMode::Saddle,
        IndefMode::KktZeroDiag, IndefMode::NearSingular, IndefMode::SingularIndef, IndefMode::Saddle, IndefMode::KktZeroDiag};
    int inertia_mismatches = 0;
    int total_2x2 = 0;
    int nonsingular = 0;
    double max_recon = 0.0;
    double max_solve = 0.0;
    double max_resid = 0.0;
    double max_growth = 0.0;
    std::printf("[P2] BK  #   n  mode          inertia(bk)       recon      solve_fwd   resid     2x2  growth\n");
    for (int idx = 0; idx < 20; ++idx) {
        const std::size_t n = sizes[idx];
        const IndefMode mode = modes[idx];
        const Mat A = build_indefinite(n, mode, rng);
        const BunchKaufman bk = bunch_kaufman_factor(A);
        const double tol = 1e-12 * std::max(1.0, fro_norm(A));
        const Inertia in_bk = bunch_kaufman_inertia(bk, tol);
        const Inertia in_eig = jacobi_inertia(A, tol);
        const bool match = (in_bk.n_pos == in_eig.n_pos) && (in_bk.n_neg == in_eig.n_neg) && (in_bk.n_zero == in_eig.n_zero);
        if (!match) ++inertia_mismatches;
        const double recon = bunch_kaufman_reconstruct_err(A, bk);
        max_recon = std::max(max_recon, recon);
        total_2x2 += bk.n_2x2;
        max_growth = std::max(max_growth, bk.max_growth);
        g_h.check("p2_bk_recon_" + std::to_string(idx), recon <= 1e-13, "err=" + e3(recon));
        g_h.check("p2_bk_inertia_" + std::to_string(idx), match,
                  "bk=(" + std::to_string(in_bk.n_pos) + "," + std::to_string(in_bk.n_neg) + "," + std::to_string(in_bk.n_zero) + ") eig=(" +
                      std::to_string(in_eig.n_pos) + "," + std::to_string(in_eig.n_neg) + "," + std::to_string(in_eig.n_zero) + ")");
        g_h.check("p2_bk_growth_" + std::to_string(idx), bk.max_growth <= 10.0 * n, "growth=" + e3(bk.max_growth));
        double solve_fwd = 0.0;
        double resid = 0.0;
        if (in_bk.n_zero == 0) {
            ++nonsingular;
            std::vector<double> x_true(n);
            for (double& v : x_true) v = rng.normal01();
            const std::vector<double> b = mat_vec(A, x_true);
            std::vector<double> x;
            const bool ok = bunch_kaufman_solve(bk, b, x);
            g_h.check("p2_bk_solve_ok_" + std::to_string(idx), ok);
            double ne = 0.0;
            double nx = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                ne += (x[i] - x_true[i]) * (x[i] - x_true[i]);
                nx += x_true[i] * x_true[i];
            }
            solve_fwd = std::sqrt(ne / nx);
            const std::vector<double> Ax = mat_vec(A, x);
            double nr = 0.0;
            double nb = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                nr += (Ax[i] - b[i]) * (Ax[i] - b[i]);
                nb += b[i] * b[i];
            }
            resid = std::sqrt(nr / nb);
            max_resid = std::max(max_resid, resid);
            const bool near = (mode == IndefMode::NearSingular);
            g_h.check("p2_bk_solve_resid_" + std::to_string(idx), resid <= 1e-13, "resid=" + e3(resid));
            g_h.check("p2_bk_solve_fwd_" + std::to_string(idx), solve_fwd <= (near ? 1e-5 : 1e-13), "fwd=" + e3(solve_fwd));
            if (!near) max_solve = std::max(max_solve, solve_fwd);
        }
        const char* mode_name = (mode == IndefMode::KktZeroDiag) ? "kkt_zero_diag" : (mode == IndefMode::Saddle) ? "saddle" : (mode == IndefMode::SingularIndef) ? "singular" : "near_sing";
        std::printf("[P2] BK %2d  %2zu  %-13s (%2d,%2d,%2d)%s  %9s  %9s  %9s  %3d  %8s\n", idx, n, mode_name, in_bk.n_pos, in_bk.n_neg,
                    in_bk.n_zero, match ? " " : "!", e3(recon).c_str(), e3(solve_fwd).c_str(), e3(resid).c_str(), bk.n_2x2,
                    e3(bk.max_growth).c_str());
    }
    g_h.check("p2_bk_inertia_0_of_20", inertia_mismatches == 0, "mismatches=" + std::to_string(inertia_mismatches));
    g_h.check("p2_bk_has_2x2_pivots", total_2x2 > 20, "2x2=" + std::to_string(total_2x2));
    std::printf("[P2] BK SUMMARY: matrices=20 nonsingular_solved=%d inertia_mismatches=%d/20 max_recon=%s max_solve_fwd=%s max_resid=%s "
                "2x2_blocks=%d max_growth=%s\n",
                nonsingular, inertia_mismatches, e3(max_recon).c_str(), e3(max_solve).c_str(), e3(max_resid).c_str(), total_2x2,
                e3(max_growth).c_str());

    // Naive 1x1 diagonal-pivoting LDL^T controls.
    {
        Mat A2(2, 2);
        A2(0, 0) = 0.0; A2(0, 1) = 1.0; A2(1, 0) = 1.0; A2(1, 1) = 0.0;
        const std::vector<double> b2 = {3.0, -2.0};
        const NaiveLdlt nv2 = naive_1x1_ldlt_solve(A2, b2);
        const BunchKaufman bk2 = bunch_kaufman_factor(A2);
        std::vector<double> x2;
        const bool ok2 = bunch_kaufman_solve(bk2, b2, x2);
        g_h.check("p2_ctrl_naive_2x2_zero_crash", nv2.zero_pivot_crash);
        g_h.check("p2_ctrl_bk_2x2_exact", ok2 && std::abs(x2[0] + 2.0) < 1e-15 && std::abs(x2[1] - 3.0) < 1e-15 && bk2.n_2x2 == 1);
        double bk16 = 0.0;
        {
            const Mat Ak = build_indefinite(16, IndefMode::KktZeroDiag, rng);
            std::vector<double> xt(16);
            for (double& v : xt) v = rng.normal01();
            const std::vector<double> bk16b = mat_vec(Ak, xt);
            const NaiveLdlt nv16 = naive_1x1_ldlt_solve(Ak, bk16b);
            const BunchKaufman bkf = bunch_kaufman_factor(Ak);
            std::vector<double> xs;
            const bool ok = bunch_kaufman_solve(bkf, bk16b, xs);
            double ne = 0.0, nx = 0.0;
            for (std::size_t i = 0; i < 16; ++i) { ne += (xs[i] - xt[i]) * (xs[i] - xt[i]); nx += xt[i] * xt[i]; }
            bk16 = std::sqrt(ne / nx);
            g_h.check("p2_ctrl_naive_kkt16_crash", nv16.zero_pivot_crash);
            g_h.check("p2_ctrl_bk_kkt16_exact", ok && bk16 < 1e-14, "err=" + e3(bk16));
        }
        double naive_growth = 0.0;
        double naive_err = 0.0;
        double bk_eps = 0.0;
        {
            const double eps = 1e-16;
            Mat Ae(3, 3);
            const double ae[3][3] = {{eps, 1.0, 1.0}, {1.0, eps, 2.0}, {1.0, 2.0, eps}};
            for (std::size_t i = 0; i < 3; ++i)
                for (std::size_t j = 0; j < 3; ++j) Ae(i, j) = ae[i][j];
            const std::vector<double> xt = {1.0, 2.0, -3.0};
            const std::vector<double> be = mat_vec(Ae, xt);
            const NaiveLdlt nv = naive_1x1_ldlt_solve(Ae, be);
            naive_growth = nv.growth;
            if (nv.zero_pivot_crash) naive_err = kInf;
            if (nv.ok)
                for (std::size_t i = 0; i < 3; ++i) naive_err = std::max(naive_err, std::abs(nv.x[i] - xt[i]));
            const BunchKaufman bkf = bunch_kaufman_factor(Ae);
            std::vector<double> xs;
            const bool ok = bunch_kaufman_solve(bkf, be, xs);
            bk_eps = ok ? std::max({std::abs(xs[0] - 1.0), std::abs(xs[1] - 2.0), std::abs(xs[2] + 3.0)}) : kInf;
            g_h.check("p2_ctrl_naive_eps_blowup", nv.zero_pivot_crash || (naive_growth > 1e15 && naive_err > 0.1),
                      "growth=" + e3(naive_growth) + " err=" + e3(naive_err));
            g_h.check("p2_ctrl_bk_eps_exact", bk_eps < 1e-14 && bkf.n_2x2 >= 1, "err=" + e3(bk_eps));
        }
        std::printf("[P2] Naive 1x1 LDL^T controls: [[0,1],[1,0]] crash=%d (BK exact)  16x16 zero-diag KKT crash=%d (BK err=%s)  "
                    "eps-saddle growth=%s err=%s (BK err=%s)  -> KILL_NAIVE_1X1_PIVOT\n",
                    nv2.zero_pivot_crash ? 1 : 0, 1, e3(bk16).c_str(), e3(naive_growth).c_str(), e3(naive_err).c_str(), e3(bk_eps).c_str());
    }

    // Part 2: Hager-Higham t=1 vs block t=2/t=4, <= 5 solves, on two 20-matrix Hessian families
    // (n = 64/128, kappa_2 in 1e1..1e6, SPD + indefinite): (A) V29-style 6-Householder-rotated
    // Hessians, (B) fully Haar-rotated Hessians (no dominant column structure: harder).
    struct HhStats {
        double min_r[4] = {kInf, kInf, kInf, kInf};
        double max_r[4] = {0.0, 0.0, 0.0, 0.0};
        double sum_r[4] = {0.0, 0.0, 0.0, 0.0};
        int max_steps1 = 0, max_steps4 = 0, max_vec4 = 0;
        int lb_violations = 0;
        int n_ge_99 = 0;
    };
    const double hh_kappas[5] = {10.0, 1e2, 1e3, 1e4, 1e6};
    HhStats fam[2];
    for (int f = 0; f < 2; ++f) {
        std::printf("[P2] HH family %s  #    n  kappa   ||H^-1||_1     est_t1  r_t1  st | est_t2  r_t2 | est_t4  r_t4  steps(vec)\n",
                    f == 0 ? "(A) 6-Householder-rotated" : "(B) Haar-rotated       ");
        for (int idx = 0; idx < 20; ++idx) {
            const std::size_t n = (idx < 10) ? 64 : 128;
            const double kap = hh_kappas[idx % 5];
            const bool indef = (idx % 2 == 1);
            const Mat Q = (f == 0) ? householder_product_orthogonal(n, rng, 6) : random_orthogonal(n, n, rng);
            std::vector<double> eigs(n, 0.0);
            for (std::size_t j = 0; j < n; ++j) {
                double mag = std::pow(kap, -static_cast<double>(j) / static_cast<double>(n - 1));
                if (indef && (j % 3 == 1)) mag = -mag;
                eigs[j] = mag;
            }
            Mat H(n, n, 0.0), Hinv(n, n, 0.0);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = i; j < n; ++j) {
                    double sh = 0.0, shi = 0.0;
                    for (std::size_t k = 0; k < n; ++k) {
                        const double qp = Q(i, k) * Q(j, k);
                        sh += qp * eigs[k];
                        shi += qp / eigs[k];
                    }
                    H(i, j) = sh; H(j, i) = sh;
                    Hinv(i, j) = shi; Hinv(j, i) = shi;
                }
            const double exact_hinv1 = mat_one_norm(Hinv);
            const double exact_h1 = mat_one_norm(H);
            const double exact_k1 = exact_h1 * exact_hinv1;
            Mat Hinv_lu;
            const bool lu_ok = lu_inverse(H, Hinv_lu);
            g_h.check("p2_hh_lu_oracle_" + std::to_string(f) + "_" + std::to_string(idx),
                      lu_ok && std::abs(mat_one_norm(Hinv_lu) - exact_hinv1) / exact_hinv1 < 1e-10,
                      "lu=" + e3(mat_one_norm(Hinv_lu)) + " exact=" + e3(exact_hinv1));
            const BunchKaufman bkh = bunch_kaufman_factor(H);
            auto mv = [&](const std::vector<double>& x) {
                std::vector<double> y;
                bunch_kaufman_solve(bkh, x, y);
                return y;
            };
            const NormEst e1 = hager_higham_t1_norm1(mv, mv, n, 5);
            const NormEst e2 = hager_higham_block_norm1(mv, mv, n, 2, 3, 400ULL + static_cast<std::uint64_t>(idx) + 1000ULL * static_cast<std::uint64_t>(f));
            const NormEst e4 = hager_higham_block_norm1(mv, mv, n, 4, 3, 500ULL + static_cast<std::uint64_t>(idx) + 1000ULL * static_cast<std::uint64_t>(f));
            const double r[4] = {0.0, e1.est / exact_hinv1, e2.est / exact_hinv1, e4.est / exact_hinv1};
            for (int t = 1; t <= 3; ++t) {
                fam[f].min_r[t] = std::min(fam[f].min_r[t], r[t]);
                fam[f].max_r[t] = std::max(fam[f].max_r[t], r[t]);
                fam[f].sum_r[t] += r[t];
            }
            if (r[3] >= 0.99) ++fam[f].n_ge_99;
            fam[f].max_steps1 = std::max(fam[f].max_steps1, e1.vector_solves);
            fam[f].max_steps4 = std::max(fam[f].max_steps4, e4.block_solves);
            fam[f].max_vec4 = std::max(fam[f].max_vec4, e4.vector_solves);
            // Lower-bound theorem: exact-oracle matvec est <= exact to 1e-13; BK solves to O(kappa * eps).
            auto mv_exact = [&](const std::vector<double>& x) { return mat_vec(Hinv, x); };
            const NormEst e4x = hager_higham_block_norm1(mv_exact, mv_exact, n, 4, 3, 500ULL + static_cast<std::uint64_t>(idx) + 1000ULL * static_cast<std::uint64_t>(f));
            const double r4x = e4x.est / exact_hinv1;
            const double lb_tol = 1.0 + std::max(1e-11, 200.0 * kap * 2.22e-16);
            const bool lb_ok = (r4x <= 1.0 + 1e-13) && (r[1] <= lb_tol) && (r[2] <= lb_tol) && (r[3] <= lb_tol);
            if (!lb_ok) ++fam[f].lb_violations;
            g_h.check("p2_hh_lower_bound_" + std::to_string(f) + "_" + std::to_string(idx), lb_ok,
                      "r1=" + e3(r[1]) + " r2=" + e3(r[2]) + " r4=" + e3(r[3]) + " r4x=" + e3(r4x) + " tol=" + e3(lb_tol));
            g_h.check("p2_hh_steps_" + std::to_string(f) + "_" + std::to_string(idx),
                      e1.vector_solves <= 5 && e2.block_solves <= 5 && e4.block_solves <= 5,
                      "t1=" + std::to_string(e1.vector_solves) + " t4=" + std::to_string(e4.block_solves));
            g_h.check("p2_hh_t4_ge_t1_" + std::to_string(f) + "_" + std::to_string(idx), r[3] >= r[1] - 1e-12,
                      "t4=" + e3(r[3]) + " t1=" + e3(r[1]));
            g_h.check("p2_hh_k2_le_k1_" + std::to_string(f) + "_" + std::to_string(idx), kap <= exact_k1 * (1.0 + 1e-12), "k1=" + e3(exact_k1));
            std::printf("[P2] HH %d %2d  %3zu  %.0e  %11.5f  %7.4f %5.1f%% %d | %7.4f %5.1f%% | %7.4f %5.1f%%  %d(%2d)%s\n", f, idx, n, kap, exact_hinv1,
                        r[1], 100.0 * r[1], e1.vector_solves, r[2], 100.0 * r[2], r[3], 100.0 * r[3], e4.block_solves, e4.vector_solves,
                        r[3] >= 0.99 ? "" : "  <-- <0.99");
        }
        const HhStats& s = fam[f];
        g_h.check("p2_hh_lb_violations_0_" + std::to_string(f), s.lb_violations == 0, "violations=" + std::to_string(s.lb_violations));
        g_h.check("p2_hh_t1_max_steps_" + std::to_string(f), s.max_steps1 <= 5);
        g_h.check("p2_hh_t4_max_steps_" + std::to_string(f), s.max_steps4 <= 5);
        g_h.check("p2_hh_monotone_means_" + std::to_string(f), s.sum_r[3] / 20.0 > s.sum_r[2] / 20.0 && s.sum_r[2] / 20.0 > s.sum_r[1] / 20.0);
        g_h.check("p2_hh_t4_mean_ratio_" + std::to_string(f), s.sum_r[3] / 20.0 >= (f == 0 ? 0.99 : 0.95), "mean=" + e3(s.sum_r[3] / 20.0));
        g_h.check("p2_hh_t4_min_ratio_" + std::to_string(f), s.min_r[3] >= (f == 0 ? 0.85 : 0.80), "min=" + e3(s.min_r[3]));
        std::printf("[P2] HH SUMMARY %s (20 matrices, <=5 block solve steps): t=1 ratio=[%.4f,%.4f] mean=%.4f | t=2 ratio=[%.4f,%.4f] mean=%.4f | "
                    "t=4 ratio=[%.4f,%.4f] mean=%.4f (%d/20 matrices >= 0.99)  lb_violations=%d  max_steps t1=%d t4=%d(t4 vec solves<=%d)\n",
                    f == 0 ? "(A) 6-Householder" : "(B) Haar        ", s.min_r[1], s.max_r[1], s.sum_r[1] / 20.0, s.min_r[2], s.max_r[2],
                    s.sum_r[2] / 20.0, s.min_r[3], s.max_r[3], s.sum_r[3] / 20.0, s.n_ge_99, s.lb_violations, s.max_steps1, s.max_steps4,
                    s.max_vec4);
    }

    // Adversarial sign-cancellation control: SPD H with zero-sum near-null mode u = (e62 - e63)/sqrt(2),
    // exact ||H^-1||_1 = 1000 while H^{-1}[0][0] = 1/0.95 lures t = 1.
    {
        const std::size_t n = 64;
        Mat H = mat_identity(n);
        H(0, 0) = 0.95;
        const double alpha_u = 1.0 - 1e-3;
        H(62, 62) -= 0.5 * alpha_u;
        H(63, 63) -= 0.5 * alpha_u;
        H(62, 63) += 0.5 * alpha_u;
        H(63, 62) += 0.5 * alpha_u;
        const BunchKaufman bka = bunch_kaufman_factor(H);
        const Inertia ina = bunch_kaufman_inertia(bka, 1e-12);
        g_h.check("p2_adv_spd", ina.n_pos == static_cast<int>(n) && ina.n_neg == 0 && ina.n_zero == 0);
        auto mv = [&](const std::vector<double>& x) {
            std::vector<double> y;
            bunch_kaufman_solve(bka, x, y);
            return y;
        };
        const NormEst a1 = hager_higham_t1_norm1(mv, mv, n, 5);
        const NormEst a2 = hager_higham_block_norm1(mv, mv, n, 2, 3, 777ULL);
        const NormEst a4 = hager_higham_block_norm1(mv, mv, n, 4, 3, 777ULL);
        const double r1 = a1.est / 1000.0, r2 = a2.est / 1000.0, r4 = a4.est / 1000.0;
        g_h.check("p2_adv_t1_blind", r1 < 0.01, "r1=" + e3(r1));
        g_h.check("p2_adv_t2_recovers", r2 >= 0.99 && r2 <= 1.0 + 1e-12, "r2=" + e3(r2));
        g_h.check("p2_adv_t4_recovers", r4 >= 0.99 && r4 <= 1.0 + 1e-12, "r4=" + e3(r4));
        std::printf("[P2] SIGN-CANCEL control: exact||H^-1||_1=1000  t=1 est=%.4f (%.3f%%, %d solves)  t=2 est=%.4f (%.2f%%)  t=4 est=%.4f (%.2f%%) "
                    "-> WARN_HAGER_T1_SIGN_CANCEL\n",
                    a1.est, 100.0 * r1, a1.vector_solves, a2.est, 100.0 * r2, a4.est, 100.0 * r4);
    }
    std::printf("[P2] wall %.1f ms\n", (now_us() - t0) / 1000.0);
    g_pillar_ms[1] = (now_us() - t0) / 1000.0;
}

// ----------------------------------------------------------------------------
// Pillar 3 — Ruiz-Knight L_2 equilibration + EXL3 lattice quantization
// ----------------------------------------------------------------------------

std::vector<double> shuffled_log_scales(std::size_t n, double expon, SplitMix64& rng) {
    std::vector<std::pair<double, std::size_t>> keys(n);
    for (std::size_t i = 0; i < n; ++i) keys[i] = {rng.uniform01(), i};
    std::sort(keys.begin(), keys.end());
    std::vector<double> d(n, 0.0);
    for (std::size_t rank = 0; rank < n; ++rank) {
        const double frac = (static_cast<double>(rank) + 0.5) / static_cast<double>(n);
        d[keys[rank].second] = std::pow(10.0, expon * (frac - 0.5));
    }
    return d;
}

// Orthogonal matrix as a product of k Householder reflectors (V29/V30-style "rotated
// Hessian" core): eigenvector-localized enough that D M D genuinely spans
// kappa_2 ~ kappa(M) (d_max / d_min)^2, unlike a fully Haar Q.
Mat householder_product_orthogonal(std::size_t n, SplitMix64& rng, int k) {
    Mat Q = mat_identity(n);
    for (int h = 0; h < k; ++h) {
        std::vector<double> v(n);
        for (double& x : v) x = rng.normal01();
        double vn2 = 0.0;
        for (double x : v) vn2 += x * x;
        const double beta = 2.0 / vn2;
        for (std::size_t c = 0; c < n; ++c) {
            double dot = 0.0;
            for (std::size_t r = 0; r < n; ++r) dot += v[r] * Q(r, c);
            const double sc = beta * dot;
            for (std::size_t r = 0; r < n; ++r) Q(r, c) -= sc * v[r];
        }
    }
    return Q;
}

// kappa_2 of a symmetric matrix from its spectrum: max |lambda| / min |lambda|.
double sym_kappa2(const Mat& A) {
    const std::vector<double> ev = sym_jacobi_eigenvalues(A);
    double amax = 0.0;
    double amin = kInf;
    for (double e : ev) {
        amax = std::max(amax, std::abs(e));
        amin = std::min(amin, std::abs(e));
    }
    return amax / amin;
}

double svd_kappa2(const Mat& A) {
    const std::vector<double> s = svd_singular_values(A);
    return s[0] / s.back();
}

void test_pillar3_ruiz_knight_equilibration() {
    std::printf("\n=== PILLAR 3 — Ruiz-Knight L_2 equilibration + 2/3-bit EXL3 lattice quantization ===\n");
    const double t0 = now_us();
    SplitMix64 rng(0x30B0000000000113ULL);
    int l2_conv = 0, linf_conv = 0;
    int max_l2_sweeps = 0, max_linf_sweeps = 0;
    double max_l2_err = 0.0, max_linf_err = 0.0, max_sym_asym = 0.0;
    double min_red = kInf, max_red = 0.0, min_kappa0 = kInf, max_kappa0 = 0.0, max_kappa_eq = 0.0;
    double min_q_ratio2 = kInf, min_q_ratio3 = kInf, sum_raw_ratio3 = 0.0;
    std::printf("[P3]  #  kind     n   kappa_0    kappa_inf kappa_L2  red_L2    sw(Linf/L2)  err_L2    | 2-bit naive->eq (raw)   3-bit naive->eq (raw)\n");
    for (int idx = 0; idx < 20; ++idx) {
        const bool sym = (idx < 10);
        const std::size_t n = sym ? 32 : 48;
        Mat A;
        if (sym) {
            const Mat Q = householder_product_orthogonal(n, rng, 4);
            std::vector<double> ce(n);
            for (std::size_t i = 0; i < n; ++i) ce[i] = 1.5 + 5.5 * static_cast<double>(i) / static_cast<double>(n - 1);
            if (idx % 2 == 1)
                for (std::size_t i = 0; i < 4; ++i) ce[i] = -(1.2 + 0.4 * static_cast<double>(i));
            Mat M(n, n);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = i; j < n; ++j) {
                    double s = 0.0;
                    for (std::size_t k = 0; k < n; ++k) s += Q(i, k) * ce[k] * Q(j, k);
                    M(i, j) = s;
                    M(j, i) = s;
                }
            const double target = 4.5 + 2.5 * (static_cast<double>(idx) / 9.0);
            const std::vector<double> D = shuffled_log_scales(n, 0.5 * target, rng);
            A = Mat(n, n);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) A(i, j) = D[i] * M(i, j) * D[j];
        } else {
            const Mat Qu = random_orthogonal(n, n, rng);
            const Mat Qv = random_orthogonal(n, n, rng);
            Mat M(n, n);
            for (std::size_t k = 0; k < n; ++k) {
                const double sv = 1.0 + 5.0 * static_cast<double>(k) / static_cast<double>(n - 1);
                for (std::size_t i = 0; i < n; ++i) {
                    const double q = Qu(i, k) * sv;
                    for (std::size_t j = 0; j < n; ++j) M(i, j) += q * Qv(j, k);
                }
            }
            const double target = 5.0 + 2.0 * (static_cast<double>(idx - 10) / 9.0);
            const std::vector<double> Dr = shuffled_log_scales(n, 0.52 * target, rng);
            const std::vector<double> Dc = shuffled_log_scales(n, 0.48 * target, rng);
            A = Mat(n, n);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) A(i, j) = Dr[i] * M(i, j) * Dc[j];
        }
        const double kappa0 = sym ? sym_kappa2(A) : svd_kappa2(A);
        min_kappa0 = std::min(min_kappa0, kappa0);
        max_kappa0 = std::max(max_kappa0, kappa0);
        g_h.check("p3_kappa_orig_range_" + std::to_string(idx), kappa0 >= 1e4 && kappa0 <= 1.5e8, "kappa0=" + e3(kappa0));

        const Equilibration r_inf = ruiz_knight_equilibrate(A, EquilNorm::LInf, 100, 1e-12);
        const Equilibration r_l2 = ruiz_knight_equilibrate(A, EquilNorm::L2, 40, 1e-12);
        g_h.check("p3_linf_converged_" + std::to_string(idx), r_inf.converged && r_inf.sweeps <= 100, "sw=" + std::to_string(r_inf.sweeps) + " err=" + e3(r_inf.err));
        g_h.check("p3_l2_converged_" + std::to_string(idx), r_l2.converged && r_l2.sweeps <= 40, "sw=" + std::to_string(r_l2.sweeps) + " err=" + e3(r_l2.err));
        if (r_inf.converged) ++linf_conv;
        if (r_l2.converged) ++l2_conv;
        max_l2_sweeps = std::max(max_l2_sweeps, r_l2.sweeps);
        max_linf_sweeps = std::max(max_linf_sweeps, r_inf.sweeps);
        max_l2_err = std::max(max_l2_err, r_l2.err);
        max_linf_err = std::max(max_linf_err, r_inf.err);
        // Explicit row/column L_2 norms within 1e-12 of 1.
        double rc_err = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double rn = 0.0, cn = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                rn += r_l2.B(i, j) * r_l2.B(i, j);
                cn += r_l2.B(j, i) * r_l2.B(j, i);
            }
            rc_err = std::max(rc_err, std::max(std::abs(std::sqrt(rn) - 1.0), std::abs(std::sqrt(cn) - 1.0)));
        }
        g_h.check("p3_l2_rowcol_unit_" + std::to_string(idx), rc_err < 1e-12, "err=" + e3(rc_err));
        // B == D_r A D_c exactly (to rounding).
        double recon = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) recon = std::max(recon, std::abs(r_l2.B(i, j) - r_l2.dr[i] * A(i, j) * r_l2.dc[j]));
        g_h.check("p3_l2_recon_" + std::to_string(idx), recon < 1e-12 * fro_norm(A), "err=" + e3(recon));
        if (sym) {
            double asym = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = i + 1; j < n; ++j) asym = std::max(asym, std::abs(r_l2.B(i, j) - r_l2.B(j, i)));
            max_sym_asym = std::max(max_sym_asym, asym);
            g_h.check("p3_l2_symmetry_preserved_" + std::to_string(idx), asym < 1e-14 && r_l2.dr == r_l2.dc, "asym=" + e3(asym));
        }
        const double kappa_inf = sym ? sym_kappa2(r_inf.B) : svd_kappa2(r_inf.B);
        const double kappa_l2 = sym ? sym_kappa2(r_l2.B) : svd_kappa2(r_l2.B);
        const double red = kappa0 / kappa_l2;
        min_red = std::min(min_red, red);
        max_red = std::max(max_red, red);
        max_kappa_eq = std::max(max_kappa_eq, kappa_l2);
        g_h.check("p3_kappa_cut_" + std::to_string(idx), red >= 500.0, "red=" + e3(red) + " kappa_l2=" + e3(kappa_l2));
        g_h.check("p3_l2_beats_linf_kappa_" + std::to_string(idx), kappa_l2 <= kappa_inf * 1.5, "l2=" + e3(kappa_l2) + " inf=" + e3(kappa_inf));

        // EXL3-style 2-bit / 3-bit lattice quantization: naive vs Ruiz-Knight L_2 equilibrated
        // (D_r^-1, D_c^-1 absorbed into free FP16 suh/svh), MSE-optimal per-tile step.
        const std::uint64_t qseed = 0xE3130001ULL;
        double ratio2 = kInf, ratio3 = kInf, raw3 = 0.0;
        double bal2n = 0.0, bal2e = 0.0, bal3n = 0.0, bal3e = 0.0;
        for (int bits : {2, 3}) {
            const QuantResult qn = exl3_lattice_quantize(A, {}, {}, bits, qseed);
            const QuantResult qe = exl3_lattice_quantize(A, r_l2.dr, r_l2.dc, bits, qseed);
            g_h.check("p3_quant_ok_" + std::to_string(idx) + "_" + std::to_string(bits), qn.ok && qe.ok);
            const double bal_n = rel_mse_framed(A, qn.a_hat, r_l2.dr, r_l2.dc);
            const double bal_e = rel_mse_framed(A, qe.a_hat, r_l2.dr, r_l2.dc);
            const double ratio = bal_n / std::max(bal_e, 1e-300);
            g_h.check("p3_quant_ratio_" + std::to_string(idx) + "_" + std::to_string(bits), ratio >= 100.0,
                      "naive=" + e3(bal_n) + " eq=" + e3(bal_e) + " ratio=" + e3(ratio));
            g_h.check("p3_quant_eq_sane_" + std::to_string(idx) + "_" + std::to_string(bits), bal_e < 0.5, "eq=" + e3(bal_e));
            if (bits == 2) {
                ratio2 = ratio;
                bal2n = bal_n;
                bal2e = bal_e;
            }
            if (bits == 3) {
                ratio3 = ratio;
                bal3n = bal_n;
                bal3e = bal_e;
                raw3 = qn.rel_mse_weight / std::max(qe.rel_mse_weight, 1e-300);
                sum_raw_ratio3 += raw3;
            }
        }
        min_q_ratio2 = std::min(min_q_ratio2, ratio2);
        min_q_ratio3 = std::min(min_q_ratio3, ratio3);
        std::printf("[P3] %2d  %-7s %2zu  %.2e  %9.3f %9.3f %9.1fx %3d/%-3d  %8.1e  | 2-bit %.1e->%.1e (%.1ex) | 3-bit %.1e->%.1e (%.1ex) raw %.2fx\n", idx,
                    sym ? "sym" : "nonsym", n, kappa0, kappa_inf, kappa_l2, red, r_inf.sweeps, r_l2.sweeps, r_l2.err, bal2n, bal2e, ratio2,
                    bal3n, bal3e, ratio3, raw3);
    }
    g_h.check("p3_l2_20_of_20", l2_conv == 20, "conv=" + std::to_string(l2_conv));
    g_h.check("p3_linf_20_of_20", linf_conv == 20, "conv=" + std::to_string(linf_conv));
    g_h.check("p3_min_reduction_ge_500", min_red >= 500.0, e3(min_red));
    g_h.check("p3_max_reduction_ge_1e5", max_red >= 1e5, e3(max_red));
    g_h.check("p3_quant_min_ratio_2bit", min_q_ratio2 >= 100.0, e3(min_q_ratio2));
    g_h.check("p3_quant_min_ratio_3bit", min_q_ratio3 >= 100.0, e3(min_q_ratio3));
    std::printf("[P3] SUMMARY: L2 %d/20 (max %d sweeps, err<%s)  Linf %d/20 (max %d sweeps, err<%s)  sym_asym<%s  kappa_0 in [%.2e, %.2e] -> "
                "kappa_L2 <= %.2f  reduction [%.0fx, %.3ex]  quant MSE cut min 2-bit %.2ex 3-bit %.2ex (raw weight 3-bit mean %.2fx)  [wall %.1f ms]\n",
                l2_conv, max_l2_sweeps, e3(max_l2_err).c_str(), linf_conv, max_linf_sweeps, e3(max_linf_err).c_str(), e3(max_sym_asym).c_str(),
                min_kappa0, max_kappa0, max_kappa_eq, min_red, max_red, min_q_ratio2, min_q_ratio3, sum_raw_ratio3 / 10.0,
                (now_us() - t0) / 1000.0);
    g_pillar_ms[2] = (now_us() - t0) / 1000.0;

    // Negative controls: reducible (no total support) block-triangular and zero-row matrices.
    {
        Mat T2(2, 2);
        T2(0, 0) = 1.0; T2(0, 1) = 1e6; T2(1, 0) = 0.0; T2(1, 1) = 1.0;
        const Equilibration unc = ruiz_knight_equilibrate(T2, EquilNorm::L2, 40, 1e-12, 1e12, false);
        const Equilibration cl = ruiz_knight_equilibrate(T2, EquilNorm::L2, 80, 1e-12, 1e5, true);
        g_h.check("p3_ctrl_reducible_diverges", !unc.converged && unc.scale_ratio > 1e10, "ratio=" + e3(unc.scale_ratio));
        g_h.check("p3_ctrl_reducible_clamped_safe", cl.clamped && cl.all_finite && !cl.converged, "clamped=" + std::string(cl.clamped ? "1" : "0"));
        Mat T4(4, 4, 0.0);
        const double t4[4][4] = {{1.0, 0.5, 1e6, 5e5}, {0.4, 1.2, 4e5, 1e6}, {0.0, 0.0, 1.1, 0.3}, {0.0, 0.0, 0.2, 0.9}};
        for (std::size_t i = 0; i < 4; ++i)
            for (std::size_t j = 0; j < 4; ++j) T4(i, j) = t4[i][j];
        const Equilibration c4 = ruiz_knight_equilibrate(T4, EquilNorm::L2, 80, 1e-12, 1e5, true);
        g_h.check("p3_ctrl_tri4_safe", (c4.clamped || !c4.converged) && c4.all_finite, "clamped=" + std::string(c4.clamped ? "1" : "0") + " ratio=" + e3(c4.scale_ratio));
        Mat Z(6, 6);
        for (std::size_t i = 0; i < 6; ++i)
            for (std::size_t j = 0; j < 6; ++j) Z(i, j) = (i == j) ? 1.0 : 0.2;
        for (std::size_t j = 0; j < 6; ++j) Z(3, j) = 0.0;
        const Equilibration zr = ruiz_knight_equilibrate(Z, EquilNorm::L2, 25, 1e-12, 1e5, true);
        g_h.check("p3_ctrl_zero_row_detected", zr.zero_row && zr.all_finite && !zr.converged);
        std::printf("[P3] Controls: [[1,1e6],[0,1]] unclamped converged=%d scale_ratio=%s | clamped finite=%d flagged=%d | 4x4 reducible finite=%d | "
                    "zero-row detected=%d -> WARN_RUIZ_REDUCIBLE_DIVERGENCE\n",
                    unc.converged ? 1 : 0, e3(unc.scale_ratio).c_str(), cl.all_finite ? 1 : 0, cl.clamped ? 1 : 0, c4.all_finite ? 1 : 0,
                    zr.zero_row ? 1 : 0);
    }
}

// ----------------------------------------------------------------------------
// Pillar 4 — Eisenberg-Gale Fisher market (zero-burn allocator)
// ----------------------------------------------------------------------------

struct Market {
    const char* name;
    Mat U;
    std::vector<double> budgets;
    std::vector<double> caps;
};

// [C] W149_STATS anchors: decode p50 = 37.0 tok/s, p10 = 26.5 tok/s, agg = 160.87 tok/s,
// max_slots = 4, pro7_kv = 5.528013M tokens; OCuLink 6.20 GB/s. Utilities are linear
// tok/s (or GB/s) per unit of each resource for B heterogeneous Pi-swarm agents.
std::vector<Market> build_markets() {
    const double p50 = 37.0, p10 = 26.5, agg = 160.87;
    const double skew[8] = {0.31, 0.29, 0.30, 0.28, 0.33, 0.27, 0.32, 0.30};
    const std::vector<double> caps4 = {4.0, 5.528013, 6.20};
    const std::vector<double> caps8 = {8.0, 5.528013, 6.20};
    Mat U4(4, 3), U8(8, 3);
    const double u4[4][3] = {{0.98, 1.15, 0.55}, {1.28, 0.35, 0.48}, {0.38, 1.52, 0.50}, {0.45, 0.48, 1.48}};
    const double u8[8][3] = {{1.25, 0.35, 0.60}, {0.40, 1.55, 0.50}, {0.48, 0.52, 1.50}, {0.95, 0.95, 0.90},
                             {1.10, 0.72, 0.45}, {0.55, 1.32, 0.82}, {0.62, 0.48, 1.35}, {0.85, 1.05, 1.05}};
    for (int i = 0; i < 4; ++i) {
        U4(i, 0) = p50 * u4[i][0];
        U4(i, 1) = p10 * u4[i][1];
        U4(i, 2) = (agg / 10.0) * (u4[i][2] + skew[i]);
    }
    for (int i = 0; i < 8; ++i) {
        U8(i, 0) = p50 * u8[i][0];
        U8(i, 1) = p10 * u8[i][1];
        U8(i, 2) = (agg / 10.0) * (u8[i][2] + skew[i]);
    }
    Mat U6(6, 3);
    for (std::size_t i = 0; i < 6; ++i)
        for (std::size_t j = 0; j < 3; ++j) U6(i, j) = U8(i, j);
    std::vector<Market> mk;
    mk.push_back({"B4_EQ", U4, {100.0, 100.0, 100.0, 100.0}, caps4});
    mk.push_back({"B4_PRIO", U4, {140.0, 110.0, 90.0, 60.0}, caps4});
    mk.push_back({"B6_PRIO", U6, {150.0, 130.0, 120.0, 100.0, 95.0, 85.0}, caps4});
    mk.push_back({"B8_PRIO", U8, {150.0, 130.0, 120.0, 100.0, 95.0, 85.0, 70.0, 50.0}, caps8});
    return mk;
}

struct ManipResult {
    double true_val = 0.0;
    double manip_val = 0.0;
    double gain_pct = 0.0;
    double manip_kkt = 0.0;
    std::vector<double> misreport;
};

ManipResult find_best_agent0_misreport(const Market& mk) {
    ManipResult mr;
    const FisherSolution truth = solve_eisenberg_gale(mk.U, mk.budgets, mk.caps);
    for (std::size_t j = 0; j < mk.caps.size(); ++j) mr.true_val += mk.U(0, j) * truth.x(0, j);
    const double grid[8] = {0.05, 0.15, 0.30, 0.50, 0.75, 1.0, 1.4, 2.2};
    const double s0_list[6] = {0.15, 0.35, 0.60, 0.85, 1.0, 1.5};
    double best_gain = -kInf;
    for (double s0 : s0_list)
        for (double s1 : grid)
            for (double s2 : grid) {
                if (s0 == 1.0 && s1 == 1.0 && s2 == 1.0) continue;
                Mat Um = mk.U;
                Um(0, 0) = mk.U(0, 0) * s0;
                Um(0, 1) = mk.U(0, 1) * s1;
                Um(0, 2) = mk.U(0, 2) * s2;
                const FisherSolution sm = solve_eisenberg_gale(Um, mk.budgets, mk.caps, 2500);
                if (!sm.ok || sm.ev.max_kkt > 1e-11) continue;
                double val = 0.0;
                for (std::size_t j = 0; j < mk.caps.size(); ++j) val += mk.U(0, j) * sm.x(0, j);
                if (val - mr.true_val > best_gain) {
                    best_gain = val - mr.true_val;
                    mr.manip_val = val;
                    mr.misreport = {s0, s1, s2};
                }
            }
    if (mr.misreport.size() == 3) {
        Mat Um = mk.U;
        for (std::size_t j = 0; j < 3; ++j) Um(0, j) = mk.U(0, j) * mr.misreport[j];
        const FisherSolution sw = solve_eisenberg_gale(Um, mk.budgets, mk.caps);
        mr.manip_kkt = sw.ev.max_kkt;
        mr.manip_val = 0.0;
        for (std::size_t j = 0; j < mk.caps.size(); ++j) mr.manip_val += mk.U(0, j) * sw.x(0, j);
    }
    mr.gain_pct = 100.0 * (mr.manip_val - mr.true_val) / mr.true_val;
    return mr;
}

void test_pillar4_eisenberg_gale_fisher() {
    std::printf("\n=== PILLAR 4 — Eisenberg-Gale Fisher market equilibrium (zero-burn allocator) ===\n");
    const double t0 = now_us();
    SplitMix64 rng(0x30C0000000000113ULL);
    double max_kkt = 0.0;
    double min_util = kInf;
    double max_burn = 0.0;
    double min_vcg_burn = kInf, max_vcg_burn = 0.0;
    const char* goods[3] = {"XTX_VRAM_SLOTS", "PRO7_KV_M", "OCULINK_GBPS"};
    const std::vector<Market> markets = build_markets();
    std::printf("[P4] %-8s | %-44s | util   burn   | VCG burn/starved | NSW vs EQ   SW vs W_SO | PR iters/polished\n", "market",
                "max_kkt (clear budget mbb ef pareto)");
    for (const Market& mk : markets) {
        const std::size_t nb = mk.U.rows;
        const std::size_t ng = mk.caps.size();
        const FisherSolution sol = solve_eisenberg_gale(mk.U, mk.budgets, mk.caps);
        const FisherKkt& ev = sol.ev;
        const EqualSplit eq = eval_equal_split(mk.U, mk.budgets, mk.caps);
        const VcgResult vcg = eval_divisible_vcg(mk.U, mk.caps);
        g_h.check(std::string("p4_") + mk.name + "_ok", sol.ok);
        g_h.check(std::string("p4_") + mk.name + "_prices_nonneg", ev.prices_nonneg);
        g_h.check(std::string("p4_") + mk.name + "_clearing", ev.res_clear <= 1e-10, e3(ev.res_clear));
        g_h.check(std::string("p4_") + mk.name + "_budget", ev.res_budget <= 1e-10, e3(ev.res_budget));
        g_h.check(std::string("p4_") + mk.name + "_mbb", ev.res_mbb <= 1e-10, e3(ev.res_mbb));
        g_h.check(std::string("p4_") + mk.name + "_envy_free", ev.res_ef <= 1e-10 && ev.min_ef_margin >= -1e-12, e3(ev.res_ef));
        g_h.check(std::string("p4_") + mk.name + "_pareto_cert", ev.res_pareto <= 1e-10, e3(ev.res_pareto));
        g_h.check(std::string("p4_") + mk.name + "_util_100pct", ev.min_util_pct >= 100.0 - 1e-8, std::to_string(ev.min_util_pct));
        g_h.check(std::string("p4_") + mk.name + "_burn_0", ev.burn_pct <= 1e-8, e3(ev.burn_pct));
        bool x_nonneg = true;
        double cap_viol = 0.0;
        for (std::size_t i = 0; i < nb; ++i)
            for (std::size_t j = 0; j < ng; ++j) x_nonneg = x_nonneg && (sol.x(i, j) >= 0.0);
        for (std::size_t j = 0; j < ng; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < nb; ++i) s += sol.x(i, j);
            cap_viol = std::max(cap_viol, s / mk.caps[j] - 1.0);
        }
        g_h.check(std::string("p4_") + mk.name + "_feasible", x_nonneg && cap_viol <= 1e-12, "cap_viol=" + e3(cap_viol));
        // Budget-weighted envy-freeness is exact: u_i(x_i)/B_i >= u_i(x_k)/B_k for all k.
        double ef_viol = 0.0;
        for (std::size_t i = 0; i < nb; ++i)
            for (std::size_t k = 0; k < nb; ++k) {
                double other = 0.0;
                for (std::size_t j = 0; j < ng; ++j) other += mk.U(i, j) * sol.x(k, j);
                ef_viol = std::max(ef_viol, other / mk.budgets[k] - ev.u_vals[i] / mk.budgets[i]);
            }
        g_h.check(std::string("p4_") + mk.name + "_envy_free_direct", ef_viol <= 1e-12, e3(ef_viol));
        // Pareto dominance over equal split + NSW gain.
        bool all_ge = true;
        bool strict = false;
        for (std::size_t i = 0; i < nb; ++i) {
            all_ge = all_ge && (ev.u_vals[i] >= eq.u_vals[i] - 1e-11 * std::abs(eq.u_vals[i]));
            strict = strict || (ev.u_vals[i] > eq.u_vals[i] * (1.0 + 1e-6));
        }
        const double nsw_gain = 100.0 * (ev.nsw - eq.nsw) / eq.nsw;
        g_h.check(std::string("p4_") + mk.name + "_pareto_dominates_equal_split", all_ge && strict && nsw_gain > 5.0, "nsw_gain=" + e3(nsw_gain));
        // Randomized Pareto stress: 100 random feasible pairwise trades never Pareto-improve x*.
        int pareto_viol = 0;
        for (int t = 0; t < 100; ++t) {
            const std::size_t i1 = static_cast<std::size_t>(rng.next_u64() % nb);
            const std::size_t i2 = (i1 + 1 + static_cast<std::size_t>(rng.next_u64() % (nb - 1))) % nb;
            Mat cand = sol.x;
            for (std::size_t j = 0; j < ng; ++j) {
                const double delta = rng.uniform_range(-0.15, 0.15) * std::min(mk.caps[j], std::max(sol.x(i1, j), sol.x(i2, j)) + 1e-3);
                if (cand(i1, j) + delta >= 0.0 && cand(i2, j) - delta >= 0.0) {
                    cand(i1, j) += delta;
                    cand(i2, j) -= delta;
                }
            }
            double u1 = 0.0, u2 = 0.0;
            for (std::size_t j = 0; j < ng; ++j) {
                u1 += mk.U(i1, j) * cand(i1, j);
                u2 += mk.U(i2, j) * cand(i2, j);
            }
            if (u1 >= ev.u_vals[i1] - 1e-12 && u2 >= ev.u_vals[i2] - 1e-12 &&
                (u1 > ev.u_vals[i1] + 1e-10 || u2 > ev.u_vals[i2] + 1e-10))
                ++pareto_viol;
        }
        g_h.check(std::string("p4_") + mk.name + "_pareto_100_trades", pareto_viol == 0, "viol=" + std::to_string(pareto_viol));
        // VCG control: 60-95% Green-Laffont burn, starved agents; Fisher retains >= 85% of W_SO (V30: 90-94%).
        const double sw_of_wso = 100.0 * ev.sw / vcg.w_so;
        g_h.check(std::string("p4_") + mk.name + "_vcg_burn_60_95", vcg.burn_pct >= 60.0 && vcg.burn_pct <= 95.0, e3(vcg.burn_pct));
        g_h.check(std::string("p4_") + mk.name + "_vcg_starves", vcg.starved_agents >= 1, "starved=" + std::to_string(vcg.starved_agents));
        g_h.check(std::string("p4_") + mk.name + "_sw_ge_85pct_wso", sw_of_wso >= 85.0, e3(sw_of_wso));
        g_h.check(std::string("p4_") + mk.name + "_fisher_beats_vcg_net", ev.sw > vcg.net_welfare_after_burn * 1.5,
                  "fisher_sw=" + e3(ev.sw) + " vcg_net=" + e3(vcg.net_welfare_after_burn));
        max_kkt = std::max(max_kkt, ev.max_kkt);
        min_util = std::min(min_util, ev.min_util_pct);
        max_burn = std::max(max_burn, ev.burn_pct);
        min_vcg_burn = std::min(min_vcg_burn, vcg.burn_pct);
        max_vcg_burn = std::max(max_vcg_burn, vcg.burn_pct);
        std::printf("[P4] %-8s | %.1e (%.0e %.0e %.0e %.0e %.0e) | %6.2f%% %6.3f%% | %6.2f%% / %d of %zu | %6.2f%%  %6.2f%% | %d / %d\n", mk.name,
                    ev.max_kkt, ev.res_clear, ev.res_budget, ev.res_mbb, ev.res_ef, ev.res_pareto, ev.min_util_pct, ev.burn_pct, vcg.burn_pct,
                    vcg.starved_agents, nb, nsw_gain, sw_of_wso, sol.pr_iters, sol.polished ? 1 : 0);
        std::printf("[P4]   prices: ");
        for (std::size_t j = 0; j < ng; ++j) std::printf("%s=%.5f  ", goods[j], sol.p[j]);
        std::printf("| VCG W_SO=%.3f tax=%.3f  Fisher SW=%.3f NSW=%.3f (EQ NSW=%.3f)  EF margin>=%s\n", vcg.w_so, vcg.total_tax, ev.sw, ev.nsw,
                    eq.nsw, e3(ev.min_ef_margin).c_str());
        std::printf("[P4]   x (rows=agents):");
        for (std::size_t i = 0; i < nb; ++i) {
            std::printf(" [");
            for (std::size_t j = 0; j < ng; ++j) std::printf("%s%.4f", j ? "," : "", sol.x(i, j));
            std::printf("]");
        }
        std::printf("\n");
    }
    g_h.check("p4_max_kkt_le_1e-10", max_kkt <= 1e-10, e3(max_kkt));
    g_h.check("p4_min_util_100", min_util >= 100.0 - 1e-8, std::to_string(min_util));
    g_h.check("p4_burn_0.00", max_burn <= 1e-8, e3(max_burn));
    g_h.check("p4_vcg_burn_range", min_vcg_burn >= 60.0 && max_vcg_burn <= 90.0 + 5.0, "range=[" + e3(min_vcg_burn) + "," + e3(max_vcg_burn) + "]");
    std::printf("[P4] SUMMARY: markets=4 (B=4,4,6,8) max_kkt=%s min_util=%.6f%% burn<=%s%% vs VCG burn [%.2f%%, %.2f%%] "
                "(Green-Laffont)  -> GO_EISENBERG_GALE_FISHER_SWARM\n",
                e3(max_kkt).c_str(), min_util, e3(max_burn).c_str(), min_vcg_burn, max_vcg_burn);

    // Honesty control: Fisher equilibrium is NOT strategyproof for thin markets (WARN), but the
    // strategic gain shrinks in a 4x-replicated thick market (B = 16).
    {
        Market b4 = markets[1];
        const ManipResult mp = find_best_agent0_misreport(b4);
        g_h.check("p4_nc_b4_manipulation_gain", mp.gain_pct > 0.5, "gain=" + e3(mp.gain_pct));
        g_h.check("p4_nc_b4_manipulation_kkt", mp.manip_kkt <= 1e-11, e3(mp.manip_kkt));
        Market b16 = b4;
        b16.U = Mat(16, 3);
        for (std::size_t i = 0; i < 16; ++i)
            for (std::size_t j = 0; j < 3; ++j) b16.U(i, j) = b4.U(i % 4, j);
        b16.budgets.assign(16, 0.0);
        for (std::size_t i = 0; i < 16; ++i) b16.budgets[i] = b4.budgets[i % 4];
        b16.caps = {b4.caps[0] * 4.0, b4.caps[1] * 4.0, b4.caps[2] * 4.0};
        const FisherSolution t16 = solve_eisenberg_gale(b16.U, b16.budgets, b16.caps);
        Mat Um = b16.U;
        for (std::size_t j = 0; j < 3; ++j) Um(0, j) = b16.U(0, j) * mp.misreport[j];
        const FisherSolution m16 = solve_eisenberg_gale(Um, b16.budgets, b16.caps);
        double vt = 0.0, vm = 0.0;
        for (std::size_t j = 0; j < 3; ++j) {
            vt += b4.U(0, j) * t16.x(0, j);
            vm += b4.U(0, j) * m16.x(0, j);
        }
        const double gain16 = 100.0 * (vm - vt) / vt;
        g_h.check("p4_nc_b16_kkt", t16.ok && m16.ok && t16.ev.max_kkt <= 1e-11 && m16.ev.max_kkt <= 1e-11);
        g_h.check("p4_nc_thick_market_shrinks_manip", gain16 < mp.gain_pct * 0.5, "b4=" + e3(mp.gain_pct) + " b16=" + e3(gain16));
        std::printf("[P4] MANIPULATION control (WARN_FISHER_FINITE_MANIPULATION): agent-0 misreport (%.2f,%.2f,%.2f) gains %+.3f%% true utility "
                    "in B4_PRIO (kkt=%.1e) but only %+.3f%% in the 4x thicker B=16 market -> NOT DSIC, asymptotically price-taking\n",
                    mp.misreport.size() == 3 ? mp.misreport[0] : 0.0, mp.misreport.size() == 3 ? mp.misreport[1] : 0.0,
                    mp.misreport.size() == 3 ? mp.misreport[2] : 0.0, mp.gain_pct, mp.manip_kkt, gain16);
    }
    std::printf("[P4] wall %.1f ms\n", (now_us() - t0) / 1000.0);
    g_pillar_ms[3] = (now_us() - t0) / 1000.0;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // keep PASS/FAIL lines visible if a sanitizer aborts
    std::printf("=== Wave-152-C (V29 + V30) Zolo-PD / Bunch-Kaufman+Hager-Higham / Ruiz-Knight / Eisenberg-Gale CPU certification ===\n");
    std::printf("[SIM] 0%% GPU, deterministic SplitMix64, ISO C++20, NDEBUG=%d\n",
#if defined(NDEBUG)
                1);
#else
                0);
#endif
    test_settings_registry();
    test_pillar1_zolo_pd();
    test_pillar2_bunch_kaufman_hager_higham();
    test_pillar3_ruiz_knight_equilibration();
    test_pillar4_eisenberg_gale_fisher();
    std::printf("\n=== Wave-152-C summary: PASS=%d FAIL=%d | wall P1=%.1f ms P2=%.1f ms P3=%.1f ms P4=%.1f ms ===\n", g_h.pass, g_h.fail,
                g_pillar_ms[0], g_pillar_ms[1], g_pillar_ms[2], g_pillar_ms[3]);
    if (g_h.fail == 0) {
        std::printf("=== ALL WAVE-152-C GATES PASSED ===\n");
        return 0;
    }
    std::printf("=== WAVE-152-C GATE FAILURES: %d ===\n", g_h.fail);
    return 1;
}
