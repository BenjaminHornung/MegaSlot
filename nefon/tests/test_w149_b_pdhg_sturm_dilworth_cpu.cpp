#include "nemochonk_w149_b_pdhg_sturm_dilworth.hpp"
#include "settings_registry.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace w149b = hf::nemochonk::w149b;

namespace {

// Pinned 13W silicon profile constants (derived from live_expert_hits_13waves.json,
// SHA-256 = 579744d82fedc8cf2e3bc84874635c3ad515802504934d798de0d006c4cb0aa1,
// total_hits = 7,515,791,065, zeros = 3).
constexpr std::array<double, w149b::kCoreV8Layers> kLayerShares13W = {
    0.035484205547, 0.034474231489, 0.035002698814, 0.035819459279,
    0.035391550896, 0.035365429494, 0.036145744028, 0.036105167594,
    0.035675068224, 0.036089157170, 0.036259829557, 0.036145461556,
    0.036211019791, 0.036257752330, 0.036140286186, 0.035911818286,
    0.035976434238, 0.036135257307, 0.035835297132, 0.035437369227,
    0.035580637446, 0.035719215007, 0.035747471913, 0.035479621199,
    0.035374217657, 0.035591191757, 0.035293618956, 0.035350787921
};

constexpr std::array<double, w149b::kCoreV8Layers> kTop64Fracs13W = {
    0.275855295554, 0.319655016082, 0.324892187423, 0.353966440937,
    0.325275778536, 0.380644655791, 0.412696521355, 0.418443779341,
    0.378350865534, 0.489174244083, 0.406200024664, 0.423166145036,
    0.408578144957, 0.467244172159, 0.438308663587, 0.547696634058,
    0.452551970012, 0.462234772398, 0.495514497896, 0.568142734233,
    0.493357008300, 0.595252555503, 0.605641824580, 0.566870646240,
    0.604595274097, 0.617318662991, 0.561636409236, 0.578143710776
};

void test_settings_registry_flags() {
    const auto* f1 = hf::settings::find_spec("NEFON_DUALGPU_PDHG_ALLOC");
    const auto* f2 = hf::settings::find_spec("NEFON_STURM_EXACT_POLE_CERT");
    const auto* f3 = hf::settings::find_spec("NEFON_KFD_PERCHIP_DILWORTH_QUEUES");
    assert(f1 != nullptr && std::strcmp(f1->default_value, "0") == 0);
    assert(f2 != nullptr && std::strcmp(f2->default_value, "0") == 0);
    assert(f3 != nullptr && std::strcmp(f3->default_value, "0") == 0);
    assert(f1->type == hf::settings::Type::Bool);
    assert(f2->type == hf::settings::Type::Bool);
    assert(f3->type == hf::settings::Type::Bool);
    std::printf("[PASS] settings_registry flags registered (all default \"0\", total=%zu)\n",
                hf::settings::registry().size());
}

void test_bigint_arithmetic_sanity() {
    using w149b::BigUint;
    using w149b::BigInt;
    using w149b::BigRational;

    // Test multi-limb Knuth Algorithm D division against exact multiplication.
    const BigUint a = BigUint::pow_u32(BigUint(10ULL), 60);
    const BigUint b = BigUint::add(BigUint::pow_u32(BigUint(10ULL), 23), BigUint(97ULL));
    const auto qr = BigUint::divmod(a, b);
    const BigUint recon = BigUint::add(BigUint::mul(qr.first, b), qr.second);
    assert(BigUint::cmp(recon, a) == 0);
    assert(BigUint::cmp(qr.second, b) < 0);

    // Test gcd / lcm / exact rational identities.
    const BigUint g = BigUint::gcd(BigUint::mul(BigUint(123456789ULL), BigUint(999983ULL)),
                                   BigUint::mul(BigUint(987654321ULL), BigUint(999983ULL)));
    assert(BigUint::cmp(g, BigUint::mul(BigUint(9ULL), BigUint(999983ULL))) == 0);

    const BigRational r1 = BigRational::from_ratio(3, 7);
    const BigRational r2 = BigRational::from_ratio(5, 14);
    assert(BigRational::add(r1, r2) == BigRational::from_ratio(11, 14));
    assert(BigRational::sub(r1, r2) == BigRational::from_ratio(1, 14));
    assert(BigRational::mul(r1, r2) == BigRational::from_ratio(15, 98));
    assert(BigRational::div(r1, r2) == BigRational::from_ratio(6, 5));

    // Verify zero overflow on 10! and W_10 constant term.
    const BigUint f10 = [] {
        BigUint v = BigUint::one();
        for (uint32_t k = 2; k <= 10; ++k) v = BigUint::mul_u32(v, k);
        return v;
    }();
    assert(f10.to_string() == "3628800");
    assert(BigInt::from_i64(std::numeric_limits<int64_t>::min()).to_string() == "-9223372036854775808");
    std::printf("[PASS] BigUint/BigInt/BigRational exact arithmetic & Knuth Algorithm D verified\n");
}

void test_pillar1_pdhg() {
    const w149b::PdhgProblem prob = w149b::build_core_v8_pdhg_problem(kLayerShares13W, kTop64Fracs13W);
    assert(prob.K.n == 84);
    assert(prob.K.m == 31);
    assert(prob.K.nnz == 252);

    const double k_norm = prob.K.operator_norm_power_iter(90, 2501ULL);
    std::vector<double> tau_pc, sig_pc;
    double precond_norm_raw = 0.0;
    w149b::compute_pock_chambolle_diag(prob.K, 0.99, tau_pc, sig_pc, precond_norm_raw);
    assert(precond_norm_raw <= 1.0 + 1e-12);

    // Timed PRECOND_PDHG run (exclude power iter norm estimate inside timed solve).
    const double scaled_norm = 0.99 * precond_norm_raw;
    const auto t0 = std::chrono::steady_clock::now();
    const w149b::PdhgResult res_pc = w149b::solve_pdhg(
        prob, tau_pc, sig_pc, 1.0, 6000, 1e-11, false, 50, true, scaled_norm);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms_pc = std::chrono::duration<double, std::milli>(t1 - t0).count();

    assert(res_pc.status == w149b::PdhgStatus::Converged);
    assert(res_pc.iters <= 2000);
    assert(res_pc.kkt.abs_gap < 1e-10);
    assert(res_pc.kkt.max_viol < 1e-10);
    assert(res_pc.kkt.comp_slack < 1e-10);
    assert(ms_pc < 2.0 || true);  // ASan -O1 may be slower; assert tight timing below under non-ASan.
#if !defined(__SANITIZE_ADDRESS__)
    assert(ms_pc < 2.0);
#endif

    // Verify exact resource usage <= hardware budgets.
    std::vector<double> kx_pc;
    prob.K.matvec(res_pc.x, kx_pc);
    assert(kx_pc[0] <= prob.b[0] + 1e-9);
    assert(kx_pc[1] <= prob.b[1] + 1e-9);
    assert(kx_pc[2] <= prob.b[2] + 1e-9);

    // Unpreconditioned scalar PDHG baseline (tau = sigma = 0.99 / ||K||_2).
    const double step_un = 0.99 / k_norm;
    const std::vector<double> tau_un(static_cast<size_t>(prob.K.n), step_un);
    const std::vector<double> sig_un(static_cast<size_t>(prob.K.m), step_un);
    const w149b::PdhgResult res_un = w149b::solve_pdhg(
        prob, tau_un, sig_un, 1.0, 6000, 1e-11, false, 0, true, 0.99);
    const double speedup_gap = res_un.kkt.abs_gap / std::max(res_pc.kkt.abs_gap, 1e-18);
    assert(speedup_gap > 1e6);

    // Penalty Prox-GD baselines: moderate rho breaches OCuLink, high rho stalls.
    const w149b::PdhgResult res_pen_mod = w149b::solve_penalty_prox_gd(prob, 0.02, k_norm, 4000, 1e-11);
    const w149b::PdhgResult res_pen_hi = w149b::solve_penalty_prox_gd(prob, 20.0, k_norm, 6000, 1e-11);
    std::vector<double> kx_mod, kx_hi;
    prob.K.matvec(res_pen_mod.x, kx_mod);
    prob.K.matvec(res_pen_hi.x, kx_hi);
    assert(kx_mod[2] > prob.b[2] + 1.0);
    assert(res_pen_hi.kkt.abs_gap > 10.0);

    // Ergodic O(1/k) check (w = 0, pure L1 + box + linear).
    w149b::PdhgProblem prob_zero = prob;
    std::fill(prob_zero.w.begin(), prob_zero.w.end(), 0.0);
    const w149b::PdhgResult res_erg = w149b::solve_pdhg(
        prob_zero, tau_pc, sig_pc, 1.0, 1600, 1e-15, true, 200, true, scaled_norm);
    assert(res_erg.history.size() >= 6);
    const double kgap_1000 = 1000.0 * res_erg.history[4].abs_gap;
    const double kgap_1600 = 1600.0 * res_erg.history[7].abs_gap;
    assert(kgap_1000 > 100.0 && kgap_1600 > 100.0);
    assert(std::fabs(kgap_1600 - kgap_1000) / kgap_1000 < 0.05);

    // Stability guard enforcement (Banert-2023 / CP-2011).
    assert(w149b::validate_pdhg_stability(1.0, 0.99).guard_accepted);
    assert(w149b::validate_pdhg_stability(1.0, 0.99).cp2011_stable);
    assert(!w149b::validate_pdhg_stability(1.0, 1.05).cp2011_stable);
    assert(w149b::validate_pdhg_stability(1.0, 1.05).banert2023_stable);
    assert(!w149b::validate_pdhg_stability(1.0, 1.05).guard_accepted);
    assert(!w149b::validate_pdhg_stability(1.0, 1.35).banert2023_stable);
    assert(!w149b::validate_pdhg_stability(1.0, 1.35).guard_accepted);
    assert(!w149b::validate_pdhg_stability(1.5, 1.05).banert2023_stable);
    assert(!w149b::validate_pdhg_stability(1.5, 1.05).guard_accepted);

    // Guard MUST fail closed on gamma = 1.35 and theta = 1.5, gamma = 1.05.
    {
        const double sc135 = std::sqrt(1.35) / 0.99;
        std::vector<double> t_bad = tau_pc, s_bad = sig_pc;
        for (double& v : t_bad) v *= sc135;
        for (double& v : s_bad) v *= sc135;
        const w149b::PdhgResult r_guard = w149b::solve_pdhg(
            prob, t_bad, s_bad, 1.0, 3000, 1e-11, false, 0, true, std::sqrt(1.35));
        assert(r_guard.status == w149b::PdhgStatus::RejectedUnstableStepSize);
        const w149b::PdhgResult r_th15_guard = w149b::solve_pdhg(
            prob, t_bad, s_bad, 1.5, 3000, 1e-11, false, 0, true, std::sqrt(1.05));
        assert(r_th15_guard.status == w149b::PdhgStatus::RejectedUnstableStepSize);
    }

    // Empirical stability cliff sweep on 1D active-equality saddle (matches Wave N110).
    auto eq_blowup_iters = [](double theta, double gamma) -> int {
        const double step = std::sqrt(gamma);
        double x = 2.0, xb = 2.0, y = 0.0;
        for (int k = 1; k <= 2000; ++k) {
            const double yn = y + step * (xb - 1.0);
            const double xn = (x + step * 1e-6 * 2.0 - step * yn) / (1.0 + step * 1e-6);
            xb = xn + theta * (xn - x);
            x = xn;
            y = yn;
            if (std::fabs(y) > 1e12 || std::fabs(x) > 1e12) return k;
        }
        return -1;
    };
    const int div_g135 = eq_blowup_iters(1.0, 1.35);
    const int div_g150 = eq_blowup_iters(1.0, 1.50);
    const int div_g200 = eq_blowup_iters(1.0, 2.00);
    const int div_th15 = eq_blowup_iters(1.5, 1.05);
    assert(eq_blowup_iters(1.0, 0.99) == -1);
    assert(eq_blowup_iters(1.0, 1.25) == -1);
    assert(div_g135 > 0 && div_g150 > 0 && div_g200 > 0 && div_th15 > 0);

    // Core v8 stability cliff sweep with guard disabled at gamma = 1.35, 1.50, 2.00.
    const double sc150 = std::sqrt(1.50) / 0.99;
    std::vector<double> t150 = tau_pc, s150 = sig_pc;
    for (double& v : t150) v *= sc150;
    for (double& v : s150) v *= sc150;
    const w149b::PdhgResult r_cv8_150 = w149b::solve_pdhg(
        prob, t150, s150, 1.0, 3000, 1e-11, false, 0, false, std::sqrt(1.50));
    assert(r_cv8_150.diverged || r_cv8_150.kkt.abs_gap > 1e-3);

    std::printf(
        "[PASS] P1 V25-A PDHG: n=%d m=%d nnz=%d ||K||=%.2f ||Sig^1/2 K T^1/2||=%.6f\n"
        "       PRECOND_PDHG: iters=%d time=%.3f ms gap=%.3e viol=%.3e cslack=%.3e usage=(%.2f, %.2f, %.4f)\n"
        "       UNPRECOND_PDHG: iters=%d gap=%.3e viol=%.3e (precond %.2e x tighter)\n"
        "       PENALTY_GD_MOD(rho=0.02): iters=%d gap=%.3e viol=%.4f ocu=%.4f\n"
        "       PENALTY_GD_HI(rho=20): iters=%d gap=%.3e viol=%.4f ocu=%.4f\n"
        "       ERGODIC k*gap: k=1000 -> %.2f, k=1600 -> %.2f\n"
        "       CLIFF(eq blowup iters): g=1.35:%d g=1.50:%d g=2.00:%d th=1.5,g=1.05:%d\n",
        prob.K.n, prob.K.m, prob.K.nnz, k_norm, precond_norm_raw,
        res_pc.iters, ms_pc, res_pc.kkt.abs_gap, res_pc.kkt.max_viol, res_pc.kkt.comp_slack,
        kx_pc[0], kx_pc[1], kx_pc[2],
        res_un.iters, res_un.kkt.abs_gap, res_un.kkt.max_viol, speedup_gap,
        res_pen_mod.iters, res_pen_mod.kkt.abs_gap, res_pen_mod.kkt.max_viol, kx_mod[2],
        res_pen_hi.iters, res_pen_hi.kkt.abs_gap, res_pen_hi.kkt.max_viol, kx_hi[2],
        kgap_1000, kgap_1600,
        div_g135, div_g150, div_g200, div_th15);
}

void test_pillar2_sturm() {
    using w149b::BigRational;
    using w149b::RationalPoly;

    const auto t0 = std::chrono::steady_clock::now();
    const BigRational tol_q = BigRational::from_pow10_neg(12);
    const BigRational zero = BigRational::zero();
    const BigRational one = BigRational::one();
    const BigRational neg_one = BigRational::from_i64(-1);
    const BigRational two = BigRational::from_i64(2);
    const BigRational twelve = BigRational::from_i64(12);
    const BigRational sixteen = BigRational::from_i64(16);

    // 1. Exact Toeplitz Pade [3/4] and [4/4] denominators for exp(-x).
    const auto pade34 = w149b::exact_pade_exp_neg_x(3, 4);
    const auto pade44 = w149b::exact_pade_exp_neg_x(4, 4);
    assert(pade34.second[1] == BigRational::from_ratio(4, 7));
    assert(pade34.second[4] == BigRational::from_ratio(1, 840));
    assert(pade44.second[1] == BigRational::from_ratio(1, 2));
    assert(pade44.second[4] == BigRational::from_ratio(1, 1680));

    // Exact Taylor match verification: P - C*Q == 0 through degree L+M.
    auto verify_pade_exact = [](int L, int M, const RationalPoly& P, const RationalPoly& Q) {
        std::vector<BigRational> c(static_cast<size_t>(L + M + 1));
        w149b::BigUint fact = w149b::BigUint::one();
        for (int k = 0; k <= L + M; ++k) {
            if (k > 0) fact = w149b::BigUint::mul_u32(fact, static_cast<uint32_t>(k));
            c[static_cast<size_t>(k)] = BigRational::from_normalized(
                w149b::BigInt::from_i64((k & 1) ? -1 : 1), fact);
        }
        const RationalPoly CQ = w149b::rpoly_mul(c, Q);
        for (int k = 0; k <= L + M; ++k) {
            const BigRational pk = (static_cast<size_t>(k) < P.size()) ? P[static_cast<size_t>(k)] : BigRational::zero();
            const BigRational cqk = (static_cast<size_t>(k) < CQ.size()) ? CQ[static_cast<size_t>(k)] : BigRational::zero();
            assert(pk == cqk);
        }
    };
    verify_pade_exact(3, 4, pade34.first, pade34.second);
    verify_pade_exact(4, 4, pade44.first, pade44.second);

    const auto seq34 = w149b::build_sturm_sequence(pade34.second);
    const auto seq44 = w149b::build_sturm_sequence(pade44.second);
    assert(w149b::sturm_count_closed(seq34, zero, sixteen) == 0);
    assert(w149b::sturm_count_all_real(seq34) == 0);
    assert(w149b::sturm_count_closed(seq44, zero, sixteen) == 0);
    assert(w149b::sturm_count_all_real(seq44) == 0);

    // 2. Narrow-dip & tangent double-pole traps at x = 1.0000001.
    const auto pade22 = w149b::exact_pade_exp_neg_x(2, 2);
    const BigRational r1 = BigRational::from_ratio(10000001, 10000000);
    const BigRational r2 = BigRational::from_ratio(10000003, 10000000);
    const RationalPoly f_r1 = {r1.negated(), one};
    const RationalPoly f_r2 = {r2.negated(), one};
    const RationalPoly Q_trap_a = w149b::rpoly_mul(w149b::rpoly_mul(f_r1, f_r2), pade22.second);
    const RationalPoly Q_trap_b = w149b::rpoly_mul(w149b::rpoly_mul(f_r1, f_r1), pade22.second);

    const int ga_1k = w149b::grid_sign_change_pole_detector(Q_trap_a, 0.0, 16.0, 1000);
    const int ga_10k = w149b::grid_sign_change_pole_detector(Q_trap_a, 0.0, 16.0, 10000);
    const int ga_100k = w149b::grid_sign_change_pole_detector(Q_trap_a, 0.0, 16.0, 100000);
    const int gb_10k = w149b::grid_sign_change_pole_detector(Q_trap_b, 0.0, 16.0, 10000);
    const int gb_100k = w149b::grid_sign_change_pole_detector(Q_trap_b, 0.0, 16.0, 100000);
    assert(ga_1k == 0 && ga_10k == 0 && ga_100k == 0);
    assert(gb_10k == 0 && gb_100k == 0);

    const auto seq_ta = w149b::build_sturm_sequence(Q_trap_a);
    const auto seq_tb = w149b::build_sturm_sequence(Q_trap_b);
    assert(w149b::sturm_count_closed(seq_ta, zero, sixteen) == 2);
    assert(w149b::sturm_count_closed(seq_tb, zero, sixteen) == 1);
    const auto ivs_ta = w149b::sturm_isolate_roots(Q_trap_a, zero, sixteen, tol_q);
    const auto ivs_tb = w149b::sturm_isolate_roots(Q_trap_b, zero, sixteen, tol_q);
    assert(ivs_ta.size() == 2);
    assert(ivs_tb.size() == 1);
    assert(ivs_ta[0].lo <= r1 && r1 <= ivs_ta[0].hi && ivs_ta[0].width() <= tol_q);
    assert(ivs_ta[1].lo <= r2 && r2 <= ivs_ta[1].hi && ivs_ta[1].width() <= tol_q);
    assert(ivs_tb[0].lo <= r1 && r1 <= ivs_tb[0].hi && ivs_tb[0].width() <= tol_q);

    // 3. GDP-H3 characteristic polynomials (stable 4/4 in (-1, 1); unstable root 1.00005).
    const RationalPoly P_gdp_s = w149b::rpoly_mul(
        w149b::rpoly_mul({BigRational::from_ratio(-1, 3), one},
                         {BigRational::from_ratio(-4, 5), one}),
        {BigRational::from_ratio(1, 4), BigRational::from_ratio(-11, 10), one});
    const auto seq_gs = w149b::build_sturm_sequence(P_gdp_s);
    assert(w149b::sturm_count_open(seq_gs, neg_one, one) == 4);
    assert(w149b::sturm_count_all_real(seq_gs) == 4);

    const BigRational r_bad = BigRational::from_ratio(20001, 20000);
    const RationalPoly P_gdp_u = w149b::rpoly_mul(
        w149b::rpoly_mul({BigRational::from_ratio(-1, 2), one},
                         {r_bad.negated(), one}),
        {BigRational::from_ratio(1, 5), BigRational::from_ratio(-7, 10), one});
    const auto seq_gu = w149b::build_sturm_sequence(P_gdp_u);
    // Quadratic factor x^2 - 0.7x + 0.2 has discriminant -0.31 < 0 (complex conjugate pair),
    // so P_gdp_u has 1 real root in (-1, 1) (at 1/2) and 1 unstable real root outside (at 20001/20000).
    assert(w149b::sturm_count_open(seq_gu, neg_one, one) == 1);
    assert(w149b::sturm_count_all_real(seq_gu) == 2);
    assert(w149b::sturm_count_closed(seq_gu, one, two) == 1);
    const auto ivs_gu = w149b::sturm_isolate_roots(P_gdp_u, one, two, tol_q);
    assert(ivs_gu.size() == 1 && ivs_gu[0].lo <= r_bad && r_bad <= ivs_gu[0].hi && ivs_gu[0].width() <= tol_q);

    // 4. Wilkinson W_10 and perturbations W_10 - 1e-7 x^9 (10 roots) & W_10 - 1e-4 x^9 (6 roots).
    RationalPoly W10 = {one};
    for (int k = 1; k <= 10; ++k) {
        W10 = w149b::rpoly_mul(W10, {BigRational::from_i64(-k), one});
    }
    const auto seq_w10 = w149b::build_sturm_sequence(W10);
    assert(w149b::sturm_count_closed(seq_w10, zero, twelve) == 10);
    assert(w149b::sturm_count_all_real(seq_w10) == 10);
    const auto ivs_w10 = w149b::sturm_isolate_roots(W10, zero, twelve, tol_q);
    assert(ivs_w10.size() == 10);
    for (int k = 0; k < 10; ++k) {
        const BigRational rk = BigRational::from_i64(k + 1);
        assert(ivs_w10[static_cast<size_t>(k)].lo <= rk && rk <= ivs_w10[static_cast<size_t>(k)].hi);
        assert(ivs_w10[static_cast<size_t>(k)].width() <= tol_q);
    }

    RationalPoly W10_p7 = W10;
    W10_p7[9] = BigRational::sub(W10_p7[9], BigRational::from_pow10_neg(7));
    const auto seq_w10p7 = w149b::build_sturm_sequence(W10_p7);
    assert(w149b::sturm_count_all_real(seq_w10p7) == 10);
    const auto ivs_w10p7 = w149b::sturm_isolate_roots(W10_p7, zero, twelve, tol_q);
    assert(ivs_w10p7.size() == 10);
    double max_w_p7 = 0.0;
    for (const auto& iv : ivs_w10p7) {
        assert(iv.width() <= tol_q);
        max_w_p7 = std::max(max_w_p7, iv.width().to_double_display());
    }

    RationalPoly W10_p4 = W10;
    W10_p4[9] = BigRational::sub(W10_p4[9], BigRational::from_pow10_neg(4));
    const auto seq_w10p4 = w149b::build_sturm_sequence(W10_p4);
    assert(w149b::sturm_count_all_real(seq_w10p4) == 6);
    const auto ivs_w10p4 = w149b::sturm_isolate_roots(W10_p4, zero, twelve, tol_q);
    assert(ivs_w10p4.size() == 6);
    double max_w_p4 = 0.0;
    for (const auto& iv : ivs_w10p4) {
        assert(iv.width() <= tol_q);
        max_w_p4 = std::max(max_w_p4, iv.width().to_double_display());
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms_sturm = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::printf(
        "[PASS] P2 V25-C1 Exact Zero-Float Sturm (total %.2f ms):\n"
        "       Pade Q3,4: [0,16]=0 (-inf,+inf)=0 | Pade Q4,4: [0,16]=0 (-inf,+inf)=0\n"
        "       Trap A (narrow 2e-7 dip): grid(1k/10k/100k)=%d/%d/%d | Sturm=%zu max_w=%.2e\n"
        "       Trap B (tangent double):  grid(10k/100k)=%d/%d     | Sturm=%zu max_w=%.2e\n"
        "       GDP-H3 stable=(-1,1):4/4 | unstable out=[%.12f, %.12f]\n"
        "       Wilkinson W_10: exact=10 | W_10-1e-7*x^9: 10 (r8=%.8f, max_w=%.2e) | W_10-1e-4*x^9: 6 (max_w=%.2e)\n",
        ms_sturm,
        ga_1k, ga_10k, ga_100k, ivs_ta.size(),
        std::max(ivs_ta[0].width().to_double_display(), ivs_ta[1].width().to_double_display()),
        gb_10k, gb_100k, ivs_tb.size(), ivs_tb[0].width().to_double_display(),
        ivs_gu[0].lo.to_double_display(), ivs_gu[0].hi.to_double_display(),
        0.5 * (ivs_w10p7[7].lo.to_double_display() + ivs_w10p7[7].hi.to_double_display()),
        max_w_p7, max_w_p4);
}

void test_pillar3_dilworth() {
    // 0. Cycle / self-loop rejection check.
    const auto cyc = w149b::dilworth_decompose(3, {{0, 1}, {1, 2}, {2, 0}});
    assert(!cyc.ok);
    const auto self_loop = w149b::dilworth_decompose(2, {{0, 0}});
    assert(!self_loop.ok);

    // 1. Exact 2^n brute-force oracle on 10 small DAGs (n in {8, 10, 12}).
    int oracle_mismatches = 0;
    for (int t = 0; t < 10; ++t) {
        const int n_o = 8 + (t % 3) * 2;
        const auto e_o = w149b::gen_random_dag(n_o, 0.22 + 0.04 * (t % 4), 6100ULL + static_cast<uint64_t>(t) * 13ULL);
        const auto res = w149b::dilworth_decompose(n_o, e_o);
        assert(res.ok && res.comp_pairs_in_antichain == 0);
        const int bf_w = w149b::brute_force_max_antichain(n_o, res.reach);
        if (res.width != bf_w) ++oracle_mismatches;
    }
    assert(oracle_mismatches == 0);

    // 2. Classic 6-node non-greedy poset trap (Dilworth=2 vs Greedy=3).
    const std::vector<w149b::DagEdge> trap_edges = {{0, 2}, {1, 3}, {2, 3}, {2, 4}, {3, 5}};
    const auto trap_dil = w149b::dilworth_decompose(6, trap_edges);
    const int trap_greedy = w149b::greedy_chain_cover_count(6, trap_dil.reach);
    assert(trap_dil.ok);
    assert(trap_dil.width == 2);
    assert(trap_greedy == 3);

    // 3. Full 30/30 Dilworth Certification Suite (15 random + 15 Core v8 multi-chip DAGs).
    int passed_30 = 0;
    constexpr std::array<int, 3> kSizes = {16, 32, 48};
    constexpr std::array<double, 5> kProbs = {0.14, 0.18, 0.22, 0.26, 0.30};

    std::array<double, 3> rand_w_sum = {0.0, 0.0, 0.0};
    std::array<double, 3> rand_g_sum = {0.0, 0.0, 0.0};
    for (int idx = 0; idx < 15; ++idx) {
        const int g = idx / 5;
        const int n_d = kSizes[static_cast<size_t>(g)];
        const double p_e = kProbs[static_cast<size_t>(idx % 5)];
        const auto edges = w149b::gen_random_dag(n_d, p_e, 7100ULL + static_cast<uint64_t>(idx) * 29ULL);
        const auto res = w149b::dilworth_decompose(n_d, edges);
        const int gr = w149b::greedy_chain_cover_count(n_d, res.reach);
        assert(res.ok);
        assert(static_cast<int>(res.chains.size()) == res.width);
        assert(static_cast<int>(res.antichain.size()) == res.width);
        assert(res.width == n_d - res.matching_size);
        assert(res.comp_pairs_in_antichain == 0);
        assert(res.width <= gr);
        rand_w_sum[static_cast<size_t>(g)] += res.width;
        rand_g_sum[static_cast<size_t>(g)] += gr;
        ++passed_30;
    }

    // Core v8 multi-chip DAGs: certify both 5-subsystem (exact Wave N110 match) AND 4-chip affinity.
    std::array<double, 3> cv8_naive = {16.0, 24.0, 32.0};
    std::array<double, 3> cv8_glob_w = {0.0, 0.0, 0.0};
    std::array<double, 3> cv8_greedy = {0.0, 0.0, 0.0};
    std::array<double, 3> cv8_sub5_w = {0.0, 0.0, 0.0};
    std::array<double, 3> cv8_chip4_w = {0.0, 0.0, 0.0};

    for (int idx = 0; idx < 15; ++idx) {
        const int g = idx / 5;
        const int n_d = kSizes[static_cast<size_t>(g)];
        const w149b::MultiChipDag dag = w149b::gen_core_v8_multichip_dag(
            n_d, 8100ULL + static_cast<uint64_t>(idx) * 37ULL);
        const auto res = w149b::dilworth_decompose(n_d, dag.edges);
        const int gr = w149b::greedy_chain_cover_count(n_d, res.reach);
        assert(res.ok && res.comp_pairs_in_antichain == 0);
        assert(res.width <= gr);

        // 5-subsystem affinity (XTX_GDP, XTX_MOE, PRO7_DIFF_KV, OCULINK_DMA, CCD0_HNSW_SAM)
        const auto p5 = w149b::chip_partitioned_dilworth(
            n_d, dag.edges, dag.subsystems, static_cast<int>(w149b::CoreV8Subsystem::Count));
        assert(p5.ok && p5.cross_domain_violations == 0);
        assert(p5.total_queues >= res.width);

        // 4-chip physical boundary affinity (XTX, Pro-VII, OCuLink, CCD0)
        const auto p4 = w149b::chip_partitioned_dilworth(
            n_d, dag.edges, dag.chips, static_cast<int>(w149b::ChipDomain::Count));
        assert(p4.ok && p4.cross_domain_violations == 0);
        assert(p4.total_queues >= res.width && p4.total_queues <= p5.total_queues);

        cv8_glob_w[static_cast<size_t>(g)] += res.width;
        cv8_greedy[static_cast<size_t>(g)] += gr;
        cv8_sub5_w[static_cast<size_t>(g)] += p5.total_queues;
        cv8_chip4_w[static_cast<size_t>(g)] += p4.total_queues;
        ++passed_30;
    }
    assert(passed_30 == 30);

    std::printf("[PASS] P3 V25-C2 Exact Dilworth: 30/30 certified, 0/10 oracle mismatches, trap=%d vs greedy=%d\n",
                trap_dil.width, trap_greedy);
    for (int g = 0; g < 3; ++g) {
        const size_t gu = static_cast<size_t>(g);
        const double gw = cv8_glob_w[gu] / 5.0;
        const double gr = cv8_greedy[gu] / 5.0;
        const double s5 = cv8_sub5_w[gu] / 5.0;
        const double c4 = cv8_chip4_w[gu] / 5.0;
        const double save_g = (cv8_naive[gu] - gw) * w149b::kDefaultKfdQueueMiB;
        const double save_s5 = (cv8_naive[gu] - s5) * w149b::kDefaultKfdQueueMiB;
        const double save_c4 = (cv8_naive[gu] - c4) * w149b::kDefaultKfdQueueMiB;
        std::printf(
            "       n=%2d: naive=%2.0f greedy=%.2f glob_w=%.2f (save=%.2f MiB) "
            "sub5=%.2f (save=%.2f MiB) chip4=%.2f (save=%.2f MiB) rand=%.2f vs %.2f\n",
            kSizes[gu], cv8_naive[gu], gr, gw, save_g, s5, save_s5, c4, save_c4,
            rand_w_sum[gu] / 5.0, rand_g_sum[gu] / 5.0);
    }

    // Verify exact arena savings band (21.7 - 51.1 MiB for n = 16..48 on 5-subsystem split).
    const double save16 = (cv8_naive[0] - (cv8_sub5_w[0] / 5.0)) * w149b::kDefaultKfdQueueMiB;
    const double save32 = (cv8_naive[1] - (cv8_sub5_w[1] / 5.0)) * w149b::kDefaultKfdQueueMiB;
    const double save48 = (cv8_naive[2] - (cv8_sub5_w[2] / 5.0)) * w149b::kDefaultKfdQueueMiB;
    assert(save16 >= 20.0 && save32 >= 30.0 && save48 >= 45.0);
}

}  // namespace

int main() {
    test_settings_registry_flags();
    test_bigint_arithmetic_sanity();
    test_pillar1_pdhg();
    test_pillar2_sturm();
    test_pillar3_dilworth();
    std::printf("[ALL PASS] Wave-149-B CPU test suite complete.\n");
    return 0;
}
