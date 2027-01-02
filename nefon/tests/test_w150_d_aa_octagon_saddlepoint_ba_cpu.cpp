// Wave-150-D (CONTRACT_50 V26 + Z32) CPU-only verification & benchmark suite.
// Strictly 0% GPU, Clang-strict (-Wall -Wextra -Werror -Wpedantic -UNDEBUG).

#include "nemochonk_w150_d_aa_octagon_saddlepoint_ba.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace w = hf::nemochonk::w150d;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::abort();
    }
}

double binary_entropy_bits(double p) {
    if (p <= 0.0 || p >= 1.0) return 0.0;
    return -p * std::log2(p) - (1.0 - p) * std::log2(1.0 - p);
}

// ============================================================================
// Pillar 1 Test: V26-A Safeguarded Anderson Acceleration AA(m)
// ============================================================================

void test_pillar1_anderson_aa() {
    std::printf("=== Pillar 1: V26-A Safeguarded Anderson Acceleration AA(m) ===\n");

    // 1. Validate m in [2, 8] fail-closed.
    auto trivial_map = [](const std::vector<double>& x, std::vector<double>& gx) {
        gx.assign(x.size(), 0.0);
        for (size_t i = 0; i < x.size(); ++i) gx[i] = 0.5 * x[i] + 1.0;
    };
    {
        w::AndersonConfig bad1; bad1.m = 1;
        require(w::solve_anderson_aa(trivial_map, {0.0, 0.0}, bad1).status ==
                    w::AndersonStatus::InvalidConfig,
                "AA(1) must be rejected");
        w::AndersonConfig bad2; bad2.m = 9;
        require(w::solve_anderson_aa(trivial_map, {0.0, 0.0}, bad2).status ==
                    w::AndersonStatus::InvalidConfig,
                "AA(9) must be rejected");
        for (int m = 2; m <= 8; ++m) {
            w::AndersonConfig ok; ok.m = m;
            auto r = w::solve_anderson_aa(trivial_map, {0.0, 0.0, 0.0}, ok);
            require(r.status == w::AndersonStatus::Converged && r.final_residual <= 1e-12,
                    "AA(m) must converge for all m in [2,8]");
        }
    }

    // 2. Nonlinear dual-GPU queue equilibrium (d=32, coupled XTX/Pro-VII/OCuLink congestion).
    constexpr size_t d_q = 32;
    w::SplitMix64 rng(0x150DA1ULL);
    std::vector<double> W(d_q * d_q, 0.0);
    std::vector<double> bias(d_q, 0.0);
    for (size_t i = 0; i < d_q; ++i) {
        bias[i] = 0.05 + 0.08 * rng.uniform01();
        double row_sum = 0.0;
        for (size_t j = 0; j < d_q; ++j) {
            // Structured ring + cross-chip coupling with slow spectral modes near rho=0.96.
            double v = (i == j) ? 0.55 : (0.12 * std::exp(-0.25 * std::abs(static_cast<double>(i) - static_cast<double>(j))));
            if ((i + 1) % d_q == j) v += 0.22;
            if ((i + d_q / 2) % d_q == j) v += 0.06;
            v *= (0.9 + 0.2 * rng.uniform01());
            W[i * d_q + j] = v;
            row_sum += v;
        }
        const double target = (i < d_q / 2) ? 0.965 : 0.945;
        for (size_t j = 0; j < d_q; ++j) W[i * d_q + j] *= (target / row_sum);
    }

    auto dual_gpu_queue_map = [&](const std::vector<double>& x, std::vector<double>& gx) {
        gx.assign(d_q, 0.0);
        for (size_t i = 0; i < d_q; ++i) {
            double s = 0.0;
            for (size_t j = 0; j < d_q; ++j) s += W[i * d_q + j] * x[j];
            // Soft nonlinear backpressure saturation (tanh coupling).
            gx[i] = bias[i] + 0.85 * s + 0.15 * std::tanh(s);
        }
    };
    std::vector<double> x0_q(d_q, 0.0);

    const auto pic_q = w::solve_picard(dual_gpu_queue_map, x0_q, 5000, 1e-12, 1.0);
    w::AndersonConfig cfg_q;
    cfg_q.m = 6;
    cfg_q.max_iters = 500;
    cfg_q.tol = 1e-12;
    cfg_q.rel_tikhonov = 1e-14;
    cfg_q.safeguard_tau = 1.05;
    cfg_q.safeguarded = true;

    const auto t0_aa = Clock::now();
    const auto aa_q = w::solve_anderson_aa(dual_gpu_queue_map, x0_q, cfg_q);
    const auto t1_aa = Clock::now();

    require(pic_q.status == w::AndersonStatus::Converged, "Picard queue eq must converge");
    require(aa_q.status == w::AndersonStatus::Converged, "AA(6) queue eq must converge");
    require(aa_q.final_residual < 1e-12, "AA(6) queue eq final residual < 1e-12");
    require(aa_q.max_mgs2_ortho_err < 1e-12, "MGS2 orthogonality error < 1e-12");
    require(aa_q.max_affine_sum_err < 1e-13, "Affine sum |sum(alpha)-1| < 1e-13");
    double queue_sol_diff = 0.0;
    for (size_t i = 0; i < d_q; ++i) {
        queue_sol_diff = std::max(queue_sol_diff, std::abs(aa_q.x[i] - pic_q.x[i]));
    }
    require(queue_sol_diff < 1e-10, "AA(6) and Picard must match fixed point");
    const double speedup_q = static_cast<double>(pic_q.iters) / static_cast<double>(aa_q.iters);
    std::printf("  Dual-GPU Queue Eq (d=32): Picard=%d it, AA(6)=%d it (%.2fx speedup), res=%.2e, "
                "MGS2_err=%.2e, aff_err=%.2e, time=%.1f us\n",
                pic_q.iters, aa_q.iters, speedup_q, aa_q.final_residual,
                aa_q.max_mgs2_ortho_err, aa_q.max_affine_sum_err, elapsed_us(t0_aa, t1_aa));
    require(speedup_q >= 3.0, "AA(6) queue eq must achieve >= 3x speedup vs Picard");

    // 3. Coupled 28-layer KV eviction equilibrium (d=64, spectral radius ~0.985 -> huge gain).
    constexpr size_t d_kv = 64;
    std::vector<double> lam_kv(d_kv, 0.0);
    for (size_t i = 0; i < d_kv; ++i) {
        // Anisotropic decay modes mimicking 28L MoE hot/warm/cold KV tiers.
        lam_kv[i] = 0.35 + 0.635 * (static_cast<double>(i) / static_cast<double>(d_kv - 1));
    }
    auto kv_evict_map = [&](const std::vector<double>& x, std::vector<double>& gx) {
        gx.assign(d_kv, 0.0);
        double mean_x = 0.0;
        for (double v : x) mean_x += v;
        mean_x /= static_cast<double>(d_kv);
        for (size_t i = 0; i < d_kv; ++i) {
            const double neigh = 0.5 * (x[(i + 1) % d_kv] + x[(i + d_kv - 1) % d_kv]);
            gx[i] = (1.0 - lam_kv[i]) * (0.2 + 0.01 * static_cast<double>(i % 7)) +
                    lam_kv[i] * (0.94 * x[i] + 0.04 * neigh + 0.02 * std::tanh(mean_x));
        }
    };
    std::vector<double> x0_kv(d_kv, 0.5);
    const auto pic_kv = w::solve_picard(kv_evict_map, x0_kv, 5000, 1e-12, 1.0);
    w::AndersonConfig cfg_kv;
    cfg_kv.m = 8;
    cfg_kv.max_iters = 500;
    cfg_kv.tol = 1e-12;
    cfg_kv.rel_tikhonov = 1e-14;
    cfg_kv.safeguard_tau = 1.0;
    cfg_kv.safeguarded = true;
    const auto aa_kv = w::solve_anderson_aa(kv_evict_map, x0_kv, cfg_kv);
    require(pic_kv.status == w::AndersonStatus::Converged, "Picard KV eq must converge");
    require(aa_kv.status == w::AndersonStatus::Converged, "AA(8) KV eq must converge");
    require(aa_kv.final_residual < 1e-12, "AA(8) KV eq residual < 1e-12");
    require(aa_kv.mono_violations == 0, "Safeguarded AA(8) KV eq must have 0 mono violations");
    const double speedup_kv = static_cast<double>(pic_kv.iters) / static_cast<double>(aa_kv.iters);
    std::printf("  KV Eviction Eq (d=64):    Picard=%d it, AA(8)=%d it (%.2fx speedup), res=%.2e, rejects=%d\n",
                pic_kv.iters, aa_kv.iters, speedup_kv, aa_kv.final_residual, aa_kv.safeguard_rejections);
    require(speedup_kv >= 5.0, "AA(8) KV eq must achieve >= 5x speedup vs Picard");

    // 4. Walker-Ni (2011) GMRES equivalence check on non-symmetric linear system (d=24).
    constexpr size_t d_wn = 24;
    w::CsrMatrix A_wn;
    A_wn.n = d_wn;
    A_wn.row_ptr.push_back(0);
    for (size_t i = 0; i < d_wn; ++i) {
        if (i > 0) { A_wn.col_idx.push_back(i - 1); A_wn.values.push_back(-0.18); }
        A_wn.col_idx.push_back(i);
        A_wn.values.push_back(1.0 - 0.15 - 0.10 * (static_cast<double>(i) / static_cast<double>(d_wn)));
        if (i + 1 < d_wn) { A_wn.col_idx.push_back(i + 1); A_wn.values.push_back(-0.31); }
        A_wn.row_ptr.push_back(A_wn.col_idx.size());
    }
    std::vector<double> b_wn(d_wn, 0.0);
    for (size_t i = 0; i < d_wn; ++i) b_wn[i] = std::sin(0.3 * static_cast<double>(i + 1));

    // Fixed-point map: g(x) = x + (b - A*x)  =>  f(x) = b - A*x.
    std::vector<double> ax_tmp(d_wn, 0.0);
    auto wn_map = [&](const std::vector<double>& x, std::vector<double>& gx) {
        A_wn.matvec(x, ax_tmp);
        gx.resize(d_wn);
        for (size_t i = 0; i < d_wn; ++i) gx[i] = x[i] + (b_wn[i] - ax_tmp[i]);
    };
    const auto gmres_wn = w::solve_gmres(A_wn, b_wn, 24, 2, 1e-13, w::KrylovPrecond::None);
    w::AndersonConfig cfg_wn;
    cfg_wn.m = 8;
    cfg_wn.max_iters = 100;
    cfg_wn.tol = 1e-13;
    cfg_wn.rel_tikhonov = 0.0;
    cfg_wn.safeguard_tau = 1e6;
    cfg_wn.safeguarded = false;
    const auto aa_wn = w::solve_anderson_aa(wn_map, std::vector<double>(d_wn, 0.0), cfg_wn);
    require(gmres_wn.status == w::KrylovStatus::Converged, "WN GMRES must converge");
    require(aa_wn.status == w::AndersonStatus::Converged, "WN AA must converge");
    double wn_err = 0.0;
    for (size_t i = 0; i < d_wn; ++i) wn_err = std::max(wn_err, std::abs(gmres_wn.x[i] - aa_wn.x[i]));
    std::printf("  Walker-Ni AA vs GMRES:    max|x_AA - x_GMRES|=%.2e (gmres_it=%d, aa_it=%d)\n",
                wn_err, gmres_wn.iters, aa_wn.iters);
    require(wn_err < 1e-11, "Walker-Ni AA vs GMRES solutions must match < 1e-11");

    // 5. Adversarial spiral-quintic oscillatory trap:
    //    Unsafeguarded AA(4) MUST diverge; Safeguarded AA(4) MUST converge cleanly to < 1e-12
    //    with 0 monotonicity violations and >= 1 rejected overshoot!
    //    Inside r <= 0.60, Picard contracts smoothly to 0; outside r >= 0.80, the steep
    //    polynomial term drives explosive divergence (classic non-global AA overshoot trap).
    auto spiral_trap = [](const std::vector<double>& x, std::vector<double>& gx) {
        const double x0 = x[0], x1 = x[1];
        const double r2 = x0 * x0 + x1 * x1;
        gx.resize(2);
        if (r2 > 1e6 || !std::isfinite(r2)) {
            gx[0] = std::numeric_limits<double>::quiet_NaN();
            gx[1] = std::numeric_limits<double>::quiet_NaN();
            return;
        }
        const double amp = 0.90 + 1.0 * (r2 * r2) * (r2 - 0.52);
        const double theta = 0.05 + 2.5 * r2;
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        gx[0] = amp * (c * x0 - s * x1);
        gx[1] = amp * (s * x0 + c * x1);
    };
    const std::vector<double> x0_trap = {0.72, 0.0};

    w::AndersonConfig cfg_unsafe;
    cfg_unsafe.m = 4;
    cfg_unsafe.max_iters = 100;
    cfg_unsafe.tol = 1e-12;
    cfg_unsafe.beta = 1.0;
    cfg_unsafe.picard_beta = 0.5;
    cfg_unsafe.rel_tikhonov = 0.0;
    cfg_unsafe.diverge_limit = 1e4;
    cfg_unsafe.safeguarded = false;
    const auto aa_unsafe = w::solve_anderson_aa(spiral_trap, x0_trap, cfg_unsafe);

    w::AndersonConfig cfg_safe;
    cfg_safe.m = 4;
    cfg_safe.max_iters = 500;
    cfg_safe.tol = 1e-12;
    cfg_safe.beta = 1.0;
    cfg_safe.picard_beta = 0.5;
    cfg_safe.rel_tikhonov = 1e-12;
    cfg_safe.safeguard_tau = 1.0;
    cfg_safe.safeguarded = true;
    const auto aa_safe = w::solve_anderson_aa(spiral_trap, x0_trap, cfg_safe);
    const auto pic_trap = w::solve_picard(spiral_trap, x0_trap, 2000, 1e-12, 0.5);

    std::printf("  Spiral-Quintic Trap:      Unsafeguarded=%d (max_r=%.2e, it=%d) vs "
                "Safeguarded=%d (res=%.2e, it=%d, rejects=%d, mono_viol=%d) vs Picard=%d it\n",
                static_cast<int>(aa_unsafe.status), aa_unsafe.max_residual, aa_unsafe.iters,
                static_cast<int>(aa_safe.status), aa_safe.final_residual, aa_safe.iters,
                aa_safe.safeguard_rejections, aa_safe.mono_violations, pic_trap.iters);
    require(aa_unsafe.status == w::AndersonStatus::Diverged ||
                aa_unsafe.status == w::AndersonStatus::NonFinite,
            "Unsafeguarded AA(4) must fail/diverge on spiral-quintic trap");
    require(aa_safe.status == w::AndersonStatus::Converged && aa_safe.final_residual < 1e-12,
            "Safeguarded AA(4) must converge to < 1e-12 on spiral-quintic trap");
    require(aa_safe.mono_violations == 0,
            "Safeguarded AA(4) must have 0 monotonicity violations on spiral-quintic trap");
    require(pic_trap.status == w::AndersonStatus::Converged, "Picard must converge on trap");
    require(aa_safe.iters < pic_trap.iters, "Safeguarded AA(4) must beat Picard on trap");
}

// ============================================================================
// Pillar 2 Test: V26-B Zero-Float Exact Integer Octagon DBM
// ============================================================================

void test_pillar2_octagon_dbm() {
    std::printf("=== Pillar 2: V26-B Zero-Float Exact Integer Octagon DBM ===\n");

    // 1. Integer tightening checks: 2x <= 5 => x <= 2; 2x == 5 => UNSAT.
    {
        w::OctagonDBM o(1);
        o.add_sum_le(0, 0, 5);
        require(o.close() && o.max_of(0) == 2 && o.is_strongly_closed(),
                "2x <= 5 must tighten to x <= 2");
        w::OctagonDBM o2(1);
        o2.add_sum_eq(0, 0, 5);
        require(!o2.close() && !o2.is_sat(), "2x == 5 must be UNSAT in Z");
    }

    // 2. Relational cancellation vs Interval Box (+3,000 MiB false-positive OOM!).
    {
        const int64_t budget_kib = 4208LL * 1024LL;
        w::OctagonDBM b1(2);  // Branch 1: b in [500, 1500] MiB, a + b == budget
        b1.add_ge(1, 500LL * 1024LL);
        b1.add_le(1, 1500LL * 1024LL);
        b1.add_sum_eq(0, 1, budget_kib);
        require(b1.close(), "Branch 1 must be SAT");

        w::OctagonDBM b2(2);  // Branch 2: b in [2500, 3500] MiB, a + b == budget
        b2.add_ge(1, 2500LL * 1024LL);
        b2.add_le(1, 3500LL * 1024LL);
        b2.add_sum_eq(0, 1, budget_kib);
        require(b2.close(), "Branch 2 must be SAT");

        const auto joined = w::OctagonDBM::join(b1, b2);
        require(joined.is_sat() && joined.is_strongly_closed(), "Joined octagon must be SAT & closed");
        const int64_t box_max_kib = joined.max_of(0) + joined.max_of(1);
        const int64_t oct_max_kib = joined.max_sum(0, 1);
        std::printf("  Relational Join:          IntervalBox=%lld MiB (+%lld MiB FALSE OOM) vs "
                    "Octagon=%lld MiB (slack=%lld KiB)\n",
                    static_cast<long long>(box_max_kib / 1024),
                    static_cast<long long>((box_max_kib - budget_kib) / 1024),
                    static_cast<long long>(oct_max_kib / 1024),
                    static_cast<long long>(budget_kib - oct_max_kib));
        require(box_max_kib - budget_kib == 3000LL * 1024LL,
                "Interval box must trigger exact +3000 MiB false positive");
        require(oct_max_kib == budget_kib,
                "Octagon DBM must prove exact 0-slack sum bound");
    }

    // 3. MegaSlot 3-Tier Hardware Envelope Zero-Slack SAT + (+1 KiB / +1 kB/s) UNSAT Proofs!
    const int64_t xtx_cap = w::MegaSlotHardwareCaps::kXtxMaxKib;        // 23,244,800 KiB
    const int64_t pro7_cap = w::MegaSlotHardwareCaps::kPro7FreeMaxKib;  //  2,766,643 KiB (2,701.8 MiB)
    const int64_t ccd0_cap = w::MegaSlotHardwareCaps::kCcd0MaxKib;      //     98,304 KiB (96 MiB)
    const int64_t ocu_cap = w::MegaSlotHardwareCaps::kOculinkMaxKbps;   //  6,200,000 kB/s (6.20 GB/s)

    const auto t0_oct = Clock::now();
    const auto cert_ok = w::certify_megaslot_envelope(
        18000LL * 1024LL, 21000LL * 1024LL, xtx_cap,
        1700LL * 1024LL, 4700LL * 1024LL,
        921LL * 1024LL, 1800LL * 1024LL, pro7_cap,
        900LL * 1024LL, 1845LL * 1024LL,
        48LL * 1024LL, 80LL * 1024LL, ccd0_cap,
        16LL * 1024LL, 48LL * 1024LL,
        2000000LL, 5000000LL, ocu_cap,
        1200000LL, 4200000LL,
        xtx_cap, pro7_cap, ccd0_cap, ocu_cap);  // force tight 0-slack equality!
    const auto t1_oct = Clock::now();
    require(cert_ok.sat && cert_ok.strongly_closed, "Zero-slack MegaSlot envelope must be SAT");
    require(cert_ok.xtx_slack_kib == 0, "XTX slack must be exactly 0 KiB");
    require(cert_ok.pro7_slack_kib == 0, "Pro-VII slack must be exactly 0 KiB");
    require(cert_ok.ccd0_slack_kib == 0, "CCD0 slack must be exactly 0 KiB");
    require(cert_ok.oculink_slack_kbps == 0, "OCuLink slack must be exactly 0 kB/s");

    // +1 KiB over-budget on EACH tier must be IMMEDIATELY caught UNSAT!
    const auto bad_xtx = w::certify_megaslot_envelope(
        18000LL * 1024LL, 21000LL * 1024LL, xtx_cap,
        1700LL * 1024LL, 4700LL * 1024LL,
        921LL * 1024LL, 1800LL * 1024LL, pro7_cap,
        900LL * 1024LL, 1845LL * 1024LL,
        48LL * 1024LL, 80LL * 1024LL, ccd0_cap,
        16LL * 1024LL, 48LL * 1024LL,
        2000000LL, 5000000LL, ocu_cap,
        1200000LL, 4200000LL,
        xtx_cap + 1, -1, -1, -1);
    const auto bad_pro7 = w::certify_megaslot_envelope(
        18000LL * 1024LL, 21000LL * 1024LL, xtx_cap,
        1700LL * 1024LL, 4700LL * 1024LL,
        921LL * 1024LL, 1800LL * 1024LL, pro7_cap,
        900LL * 1024LL, 1845LL * 1024LL,
        48LL * 1024LL, 80LL * 1024LL, ccd0_cap,
        16LL * 1024LL, 48LL * 1024LL,
        2000000LL, 5000000LL, ocu_cap,
        1200000LL, 4200000LL,
        -1, pro7_cap + 1, -1, -1);
    const auto bad_ccd0 = w::certify_megaslot_envelope(
        18000LL * 1024LL, 21000LL * 1024LL, xtx_cap,
        1700LL * 1024LL, 4700LL * 1024LL,
        921LL * 1024LL, 1800LL * 1024LL, pro7_cap,
        900LL * 1024LL, 1845LL * 1024LL,
        48LL * 1024LL, 80LL * 1024LL, ccd0_cap,
        16LL * 1024LL, 48LL * 1024LL,
        2000000LL, 5000000LL, ocu_cap,
        1200000LL, 4200000LL,
        -1, -1, ccd0_cap + 1, -1);
    const auto bad_ocu = w::certify_megaslot_envelope(
        18000LL * 1024LL, 21000LL * 1024LL, xtx_cap,
        1700LL * 1024LL, 4700LL * 1024LL,
        921LL * 1024LL, 1800LL * 1024LL, pro7_cap,
        900LL * 1024LL, 1845LL * 1024LL,
        48LL * 1024LL, 80LL * 1024LL, ccd0_cap,
        16LL * 1024LL, 48LL * 1024LL,
        2000000LL, 5000000LL, ocu_cap,
        1200000LL, 4200000LL,
        -1, -1, -1, ocu_cap + 1);
    require(!bad_xtx.sat && !bad_pro7.sat && !bad_ccd0.sat && !bad_ocu.sat,
            "Every +1 KiB / +1 kB/s over-budget constraint must be caught UNSAT");
    std::printf("  MegaSlot 3-Tier Envelope: 0-slack SAT (XTX=%lld, Pro7=%lld, CCD0=%lld KiB, "
                "OCuLink=%lld kB/s), 4/4 +1-unit UNSAT, time=%.2f us\n",
                static_cast<long long>(cert_ok.xtx_total_max_kib),
                static_cast<long long>(cert_ok.pro7_free_max_kib),
                static_cast<long long>(cert_ok.ccd0_total_max_kib),
                static_cast<long long>(cert_ok.oculink_max_kbps),
                elapsed_us(t0_oct, t1_oct));

    // 4. Widened loop ring invariant (write_ptr - read_ptr <= 4 <= 16, non-overlapping buffers).
    {
        w::OctagonDBM r0(4);  // 0: read_ptr, 1: write_ptr, 2: buf_a_end, 3: buf_b_start
        r0.add_eq(0, 0);
        r0.add_eq(1, 4);
        r0.add_diff_le(1, 0, 4);
        r0.add_diff_le(2, 3, -16);
        r0.close();

        w::OctagonDBM r1 = r0;
        r1.assign_add(0, 4);
        r1.assign_add(1, 4);
        r1.close();

        auto w_dom = w::OctagonDBM::widen(r0, r1);
        w_dom.close();
        require(w_dom.is_sat(), "Widened ring domain must be SAT");
        require(w_dom.max_of(0) == w::OctagonDBM::kInf, "Absolute read_ptr widens to +inf");
        require(w_dom.max_diff(1, 0) == 4, "Relational write_ptr - read_ptr stays <= 4");
        require(w_dom.max_diff(2, 3) == -16, "Buffer non-overlap buf_a_end - buf_b_start <= -16");
    }

    // 5. Honest Negative Control: non-octagonal 3x + y <= 100 loses tightness (+60% phantom vertex (30,70)).
    {
        auto pt = [](int64_t x, int64_t y) {
            w::OctagonDBM o(2);
            o.add_eq(0, x);
            o.add_eq(1, y);
            o.close();
            return o;
        };
        auto hull = w::OctagonDBM::join(w::OctagonDBM::join(pt(0, 0), pt(30, 0)),
                                        w::OctagonDBM::join(pt(30, 10), pt(0, 100)));
        require(hull.is_sat() && hull.is_strongly_closed(), "Hull must be SAT & closed");
        // Verify phantom vertex (30, 70) is inside the octagon hull (3*30 + 70 = 160 > 100).
        w::OctagonDBM probe = hull;
        probe.add_eq(0, 30);
        probe.add_eq(1, 70);
        require(probe.close(), "Phantom vertex (30,70) must be admitted by octagon hull");
        std::printf("  Non-Octagonal Control:    3x+y<=100 admits phantom (30,70) -> 160 (+60.0%% loss)\n");
    }

    // 6. Randomized 20-trial coherence & idempotence stress test (n=4).
    w::SplitMix64 rng(0x150DB2ULL);
    for (int t = 0; t < 20; ++t) {
        w::OctagonDBM o(4);
        for (int c = 0; c < 6; ++c) {
            const int i = static_cast<int>(rng.next_u64() % 4);
            const int j = static_cast<int>(rng.next_u64() % 4);
            const int64_t val = static_cast<int64_t>(rng.next_u64() % 40) - 5;
            if (i == j) o.add_le(i, val);
            else if (c & 1) o.add_diff_le(i, j, val);
            else o.add_sum_le(i, j, val + 20);
        }
        const bool sat = o.close();
        if (sat) {
            require(o.is_strongly_closed() && o.is_coherent(), "Random octagon must be strongly closed");
            const auto copy = o;
            require(o.close() && o.dbm == copy.dbm, "close() must be idempotent");
        }
    }
}

// ============================================================================
// Pillar 3 Test: V26-C Exact Lugannani-Rice Saddlepoint Extreme-Tail Risk
// ============================================================================

void test_pillar3_lugannani_rice() {
    std::printf("=== Pillar 3: V26-C Exact Lugannani-Rice Saddlepoint ===\n");

    // 1. Exact Erlang / Gamma(k=32, beta=1.0) down to 10^-12 (invert exact CDF via bisection).
    const w::GammaCGF g32{32.0, 1.0};
    const std::array<double, 5> targets = {1e-3, 1e-4, 1e-6, 1e-9, 1e-12};
    double max_rel_err_g32 = 0.0;
    const auto t0_lr = Clock::now();
    for (double p_tgt : targets) {
        double lo = 32.0, hi = 120.0;
        for (int it = 0; it < 120; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (g32.exact_erlang_sf(mid) > p_tgt) lo = mid;
            else hi = mid;
        }
        const double x = 0.5 * (lo + hi);
        const double exact_p = g32.exact_erlang_sf(x);
        const auto lr = w::eval_lugannani_rice(g32, x, false);
        require(lr.ok, "LR Gamma(32) must succeed");
        require(lr.k_eq_residual < 1e-13, "Saddlepoint |K'(t*)-x| < 1e-13");
        const double rel_err = std::abs(lr.tail_prob - exact_p) / exact_p;
        max_rel_err_g32 = std::max(max_rel_err_g32, rel_err);
        std::printf("  Gamma(32) p~%.0e: x=%.3f exact=%.6e LR=%.6e rel=%.4f%% CLT_under=10^%.2f x\n",
                    p_tgt, x, exact_p, lr.tail_prob, 100.0 * rel_err, lr.log10_clt_ratio);
        require(rel_err < 0.005, "LR Gamma(32) rel error must be < 0.5%");
        if (p_tgt <= 1e-12) {
            require(lr.log10_clt_ratio > 10.0, "CLT must underestimate 10^-12 Gamma(32) tail by > 10^10x");
        }
    }
    const auto t1_lr = Clock::now();
    std::printf("  Gamma(32) 5-point sweep:  max_rel_err=%.4f%%, avg_time=%.2f us/eval\n",
                100.0 * max_rel_err_g32, elapsed_us(t0_lr, t1_lr) / 5.0);

    // 2. Skewed Gamma(k=8, beta=1.0) down to 10^-12 (huge CLT breakdown > 10^25x!).
    const w::GammaCGF g8{8.0, 1.0};
    double max_rel_err_g8 = 0.0;
    for (double p_tgt : targets) {
        double lo = 8.0, hi = 80.0;
        for (int it = 0; it < 120; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (g8.exact_erlang_sf(mid) > p_tgt) lo = mid;
            else hi = mid;
        }
        const double x = 0.5 * (lo + hi);
        const double exact_p = g8.exact_erlang_sf(x);
        const auto lr = w::eval_lugannani_rice(g8, x, false);
        const double rel_err = std::abs(lr.tail_prob - exact_p) / exact_p;
        max_rel_err_g8 = std::max(max_rel_err_g8, rel_err);
        require(lr.ok && rel_err < 0.005, "LR Gamma(8) rel error must be < 0.5%");
        if (p_tgt <= 1e-12) {
            std::printf("  Gamma(8)  p~%.0e: x=%.3f exact=%.6e LR=%.6e rel=%.4f%% CLT_under=10^%.2f x\n",
                        p_tgt, x, exact_p, lr.tail_prob, 100.0 * rel_err, lr.log10_clt_ratio);
            require(lr.log10_clt_ratio > 25.0, "CLT must fail catastrophically on skewed Gamma(8)");
        }
    }
    require(max_rel_err_g8 < 0.005, "Gamma(8) max rel error < 0.5%");

    // 3. Empirical skewed discrete micro-stall sum (n=16) vs EXACT convolution DP down to 10^-12.
    {
        const std::vector<double> vals = {0, 1, 2, 3, 5, 8, 12, 18};
        const std::vector<double> probs = {0.72, 0.14, 0.06, 0.035, 0.022, 0.013, 0.007, 0.003};
        const int n_sum = 16;
        // Exact DP PMF of S_n.
        const size_t max_val = 18u * static_cast<size_t>(n_sum);
        std::vector<double> pmf(max_val + 1, 0.0);
        pmf[0] = 1.0;
        for (int step = 0; step < n_sum; ++step) {
            std::vector<double> next(max_val + 1, 0.0);
            for (size_t s = 0; s <= max_val; ++s) {
                if (pmf[s] == 0.0) continue;
                for (size_t k = 0; k < vals.size(); ++k) {
                    const size_t ns = s + static_cast<size_t>(vals[k]);
                    if (ns <= max_val) next[ns] += pmf[s] * probs[k];
                }
            }
            pmf.swap(next);
        }
        std::vector<double> sf(max_val + 1, 0.0);
        double acc = 0.0;
        for (size_t i = max_val + 1; i > 0; --i) {
            acc += pmf[i - 1];
            sf[i - 1] = acc;
        }
        const w::EmpiricalDiscreteCGF emp(vals, probs, n_sum);
        // Find integer k near 10^-6 and 10^-12.
        for (double tgt : {1e-6, 1e-12}) {
            size_t k_best = 0;
            double best_diff = 1e9;
            for (size_t k = 1; k <= max_val; ++k) {
                if (sf[k] <= 0.0) continue;
                const double diff = std::abs(std::log10(sf[k]) - std::log10(tgt));
                if (diff < best_diff) { best_diff = diff; k_best = k; }
            }
            const auto lr = w::eval_lugannani_rice(emp, static_cast<double>(k_best), true, 1.0);
            const double rel_err = std::abs(lr.tail_prob - sf[k_best]) / sf[k_best];
            std::printf("  EmpDP(16) p~%.0e: k=%zu exact=%.6e LR_B2=%.6e rel=%.3f%% CLT_under=10^%.2f x\n",
                        tgt, k_best, sf[k_best], lr.tail_prob, 100.0 * rel_err, lr.log10_clt_ratio);
            require(lr.ok && rel_err < 0.05, "Butler-2 LR on discrete micro-stall DP must be accurate");
            if (tgt <= 1e-12) {
                require(lr.log10_clt_ratio > 6.0, "CLT must severely underestimate discrete tail");
            }
        }
    }

    // 4. Inverse-Gaussian (TTM-cliff proxy) & Compound-Poisson (Hawkes burst proxy).
    {
        const w::InverseGaussianCGF ig{10.0, 40.0};
        const auto lr_ig = w::eval_lugannani_rice(ig, 65.0, false);
        std::printf("  IG(10,40) x=65:           ok=%d res=%.2e tail=%.6e CLT_under=10^%.2f x\n",
                    lr_ig.ok ? 1 : 0, lr_ig.k_eq_residual, lr_ig.tail_prob, lr_ig.log10_clt_ratio);
        require(lr_ig.ok && lr_ig.k_eq_residual / 65.0 < 1e-14 && lr_ig.tail_prob > 0.0 && lr_ig.tail_prob < 1e-2,
                "Inverse-Gaussian LR must succeed cleanly");
        const w::CompoundPoissonExpCGF cp{8.0, 1.0};
        const auto lr_cp = w::eval_lugannani_rice(cp, 35.0, false);
        std::printf("  CP(8,1)   x=35:           ok=%d res=%.2e tail=%.6e CLT_under=10^%.2f x\n",
                    lr_cp.ok ? 1 : 0, lr_cp.k_eq_residual, lr_cp.tail_prob, lr_cp.log10_clt_ratio);
        require(lr_cp.ok && lr_cp.k_eq_residual / 35.0 < 1e-14 && lr_cp.tail_prob > 0.0 && lr_cp.tail_prob < 1e-3,
                "Compound-Poisson LR must succeed cleanly");
    }

    // 5. Removable-singularity series near x -> E[S_n] (t* -> 0): naive blows up, series holds smoothly.
    {
        const double mu = g32.mean();
        for (double eps : {0.0, 1e-14, 1e-11, 1e-8}) {
            const auto lr = w::eval_lugannani_rice(g32, mu + eps, false);
            const double exact_p = g32.exact_erlang_sf(mu + eps);
            const double rel_err = std::abs(lr.tail_prob - exact_p) / exact_p;
            require(lr.ok && lr.used_singularity_series, "Near-mean LR must engage singularity series");
            require(std::isfinite(lr.tail_prob) && rel_err < 1e-3, "Near-mean LR must stay accurate");
            if (eps == 0.0) {
                require(!std::isfinite(lr.naive_lr_tail), "Naive LR at exact mean must hit NaN/Inf");
                std::printf("  Singularity eps=0:        naive=%g, safe_LR=%.8f exact=%.8f rel=%.2e\n",
                            lr.naive_lr_tail, lr.tail_prob, exact_p, rel_err);
            }
        }
    }
}

// ============================================================================
// Pillar 4 Test: Z32 Blahut-Arimoto + GMRES(20)+ILU(0)
// ============================================================================

void test_pillar4_blahut_arimoto_and_gmres() {
    std::printf("=== Pillar 4: Z32 Blahut-Arimoto & GMRES(20)+ILU(0) ===\n");

    // 4A.1 Exact Binary Symmetric Source (BSS) R(D) = H_2(p) - H_2(D).
    double max_bss_err = 0.0;
    for (double p : {0.10, 0.25, 0.40}) {
        const std::vector<double> px = {p, 1.0 - p};
        const std::vector<double> d_ham = {0.0, 1.0, 1.0, 0.0};
        for (double s : {-0.5, -1.0, -2.0, -4.0, -6.0}) {
            const auto r = w::solve_blahut_arimoto_rd(px, d_ham, 2, s, 5000, 1e-13);
            const double d_star = 1.0 / (1.0 + std::exp(-s));
            const double d_eff = std::min(p, d_star);
            const double r_exact = (d_eff >= p) ? 0.0 : (binary_entropy_bits(p) - binary_entropy_bits(d_eff));
            const double err = std::abs(r.rate_bits - r_exact);
            max_bss_err = std::max(max_bss_err, err);
            require(r.converged && r.kkt_z_err <= 1e-12 && r.dual_gap_bits <= 1e-12,
                    "BSS BA must converge with KKT <= 1e-12");
            require(err < 1e-12, "BSS BA must match exact analytic R(D) < 1e-12");
        }
    }
    std::printf("  BA BSS Analytic R(D):     max|err|=%.2e\n", max_bss_err);

    // 4A.2 Exact BSC & BEC & Ternary Abstain channel capacity.
    double max_cap_err = 0.0;
    for (double eps : {0.05, 0.20, 0.37205}) {
        const std::vector<double> W_bsc = {1.0 - eps, eps, eps, 1.0 - eps};
        const auto cb = w::solve_blahut_arimoto_capacity(W_bsc, 2, 2, 5000, 1e-13);
        const double exact_bsc = 1.0 - binary_entropy_bits(eps);
        max_cap_err = std::max(max_cap_err, std::abs(cb.capacity_bits - exact_bsc));
        require(cb.converged && cb.dual_gap_bits <= 1e-12, "BSC capacity must hit dual gap <= 1e-12");

        const std::vector<double> W_bec = {1.0 - eps, eps, 0.0, 0.0, eps, 1.0 - eps};
        const auto ce = w::solve_blahut_arimoto_capacity(W_bec, 2, 3, 5000, 1e-13);
        const double exact_bec = 1.0 - eps;
        max_cap_err = std::max(max_cap_err, std::abs(ce.capacity_bits - exact_bec));
        require(ce.converged && ce.dual_gap_bits <= 1e-12, "BEC capacity must hit dual gap <= 1e-12");
    }
    {
        // Ternary asymmetric abstain channel: noisy symbol 1 should get probability ~0.
        const double eps = 0.37205;
        const std::vector<double> W_ter = {
            1.0 - eps, 0.0, eps,
            0.5,       0.0, 0.5,
            eps,       0.0, 1.0 - eps
        };
        const auto ct = w::solve_blahut_arimoto_capacity(W_ter, 3, 3, 5000, 1e-13);
        require(ct.converged && ct.p_x[1] < 1e-10, "Abstain symbol probability must be driven to ~0");
    }
    std::printf("  BA BSC/BEC Capacity:      max|err|=%.2e\n", max_cap_err);
    require(max_cap_err < 1e-12, "BSC/BEC analytic capacity error < 1e-12");

    // 4A.3 Heavy-tailed 33-bin Laplace source R(D) curve (monotonicity, convexity, bits saving vs uniform scalar).
    {
        constexpr size_t M = 33;
        std::vector<double> grid(M, 0.0);
        std::vector<double> p(M, 0.0);
        double var_sum = 0.0, p_sum = 0.0;
        for (size_t i = 0; i < M; ++i) {
            grid[i] = -6.0 + 12.0 * static_cast<double>(i) / static_cast<double>(M - 1);
            // Unit-variance Laplace scale b = 1/sqrt(2)
            p[i] = std::exp(-std::sqrt(2.0) * std::abs(grid[i]));
            p_sum += p[i];
        }
        for (size_t i = 0; i < M; ++i) { p[i] /= p_sum; var_sum += p[i] * grid[i] * grid[i]; }
        const double inv_sd = 1.0 / std::sqrt(var_sum);
        for (size_t i = 0; i < M; ++i) grid[i] *= inv_sd;

        std::vector<double> d_mse(M * M, 0.0);
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < M; ++j) {
                const double diff = grid[i] - grid[j];
                d_mse[i * M + j] = diff * diff;
            }
        }
        const std::array<double, 5> slopes = {-12.0, -6.0, -3.0, -1.5, -0.8};
        std::vector<double> Rs, Ds;
        double worst_kkt = 0.0;
        const auto t0_ba = Clock::now();
        for (double s : slopes) {
            const auto r = w::solve_blahut_arimoto_rd(p, d_mse, M, s, 8000, 1e-12);
            worst_kkt = std::max(worst_kkt, r.kkt_z_err);
            std::printf("    Laplace-33 s=%6.2f: it=%d R=%.5f D=%.5f kkt_z=%.2e gap=%.2e\n",
                        s, r.iters, r.rate_bits, r.distortion, r.kkt_z_err, r.dual_gap_bits);
            require(r.kkt_z_err <= 1e-12 && r.dual_gap_bits <= 1e-12,
                    "Heavy-tailed Laplace BA must hit KKT & dual gap <= 1e-12");
            Rs.push_back(r.rate_bits);
            Ds.push_back(r.distortion);
        }
        const auto t1_ba = Clock::now();
        // Verify strict monotonicity & convexity of R(D).
        for (size_t i = 1; i < Rs.size(); ++i) {
            require(Ds[i] > Ds[i - 1], "Distortion must increase as |s| decreases");
            require(Rs[i] < Rs[i - 1], "Rate R(D) must decrease monotonically with D");
        }
        for (size_t i = 2; i < Rs.size(); ++i) {
            const double slope_prev = (Rs[i - 1] - Rs[i - 2]) / (Ds[i - 1] - Ds[i - 2]);
            const double slope_curr = (Rs[i] - Rs[i - 1]) / (Ds[i] - Ds[i - 1]);
            require(slope_curr >= slope_prev - 1e-9, "R(D) must be convex (non-decreasing derivative)");
        }
        // Compare against uniform 4-level (2.0 bpw) scalar quantizer over [-range, +range].
        double d_unif4 = 0.0;
        const double max_g = grid.back();
        const std::array<double, 4> levels = {-0.75 * max_g, -0.25 * max_g, 0.25 * max_g, 0.75 * max_g};
        for (size_t i = 0; i < M; ++i) {
            double best = 1e9;
            for (double lv : levels) best = std::min(best, (grid[i] - lv) * (grid[i] - lv));
            d_unif4 += p[i] * best;
        }
        // Find BA rate near or better than d_unif4 (slope=-3.0 gives far lower D at < 2.0 bpw!).
        std::printf("  BA Laplace-33 R(D):       s=-3.0 => R=%.3f bpw D=%.4f vs Unif4=2.000 bpw D=%.4f "
                    "(worst_KKT=%.2e, avg=%.2f us/pt)\n",
                    Rs[2], Ds[2], d_unif4, worst_kkt, elapsed_us(t0_ba, t1_ba) / static_cast<double>(slopes.size()));
        require(Rs[2] < 1.5 && Ds[2] < d_unif4, "BA R(D) must beat uniform 2.0 bpw scalar quantizer");
    }

    // 4B.1 Non-symmetric 256x256 CTMC / Kemeny resolvent (8x8x4 state lattice).
    constexpr size_t NX = 8, NY = 8, NZ = 4;
    constexpr size_t N = NX * NY * NZ;
    auto idx3 = [](size_t x, size_t y, size_t z) { return (x * NY + y) * NZ + z; };

    w::CsrMatrix A;
    A.n = N;
    A.row_ptr.push_back(0);
    for (size_t x = 0; x < NX; ++x) {
        for (size_t y = 0; y < NY; ++y) {
            for (size_t z = 0; z < NZ; ++z) {
                const size_t r = idx3(x, y, z);
                std::vector<std::pair<size_t, double>> row;
                double off_sum = 0.0;
                // Asymmetric directed Markov transitions (OCuLink + Pro-VII + XTX queue drift).
                const double r_px = (x + 1 < NX) ? 0.85 : 0.0;
                const double r_mx = (x > 0) ? 0.35 : 0.0;
                const double r_py = (y + 1 < NY) ? 0.75 : 0.0;
                const double r_my = (y > 0) ? 0.30 : 0.0;
                const double r_pz = 0.50;  // cyclic ring transition in z
                if (r_px > 0.0) { row.emplace_back(idx3(x + 1, y, z), -r_px); off_sum += r_px; }
                if (r_mx > 0.0) { row.emplace_back(idx3(x - 1, y, z), -r_mx); off_sum += r_mx; }
                if (r_py > 0.0) { row.emplace_back(idx3(x, y + 1, z), -r_py); off_sum += r_py; }
                if (r_my > 0.0) { row.emplace_back(idx3(x, y - 1, z), -r_my); off_sum += r_my; }
                row.emplace_back(idx3(x, y, (z + 1) % NZ), -r_pz); off_sum += r_pz;
                row.emplace_back(r, off_sum + 0.35);  // strictly diagonally dominant M-matrix resolvent
                std::sort(row.begin(), row.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& kv : row) {
                    A.col_idx.push_back(kv.first);
                    A.values.push_back(kv.second);
                }
                A.row_ptr.push_back(A.col_idx.size());
            }
        }
    }
    const double skew = A.skew_ratio();
    require(skew > 0.25, "CTMC resolvent must be genuinely non-symmetric");

    std::vector<double> b(N, 0.0);
    for (size_t i = 0; i < N; ++i) b[i] = 0.5 + std::sin(0.17 * static_cast<double>(i));

    // Zero-RHS quick check.
    const auto g_zero = w::solve_gmres(A, std::vector<double>(N, 0.0), 20, 10, 1e-12, w::KrylovPrecond::ILU0);
    require(g_zero.status == w::KrylovStatus::Converged && g_zero.matvecs == 0,
            "Zero RHS must return 0 matvecs");

    // Fail-closed CG symmetry guard + naive CG failure proof.
    const auto cg_safe = w::solve_cg(A, b, 512, 1e-12, true);
    require(cg_safe.status == w::KrylovStatus::NonSymmetricRejected,
            "CG with symmetry check must fail-closed on non-symmetric matrix");
    const auto cg_unsafe = w::solve_cg(A, b, 512, 1e-12, false);
    require(cg_unsafe.status != w::KrylovStatus::Converged && cg_unsafe.true_rel_residual > 1.0,
            "Naive CG without symmetry check must diverge on non-symmetric CTMC");

    const auto g_none = w::solve_gmres(A, b, 20, 200, 1e-12, w::KrylovPrecond::None);
    const auto g_jac = w::solve_gmres(A, b, 20, 200, 1e-12, w::KrylovPrecond::Jacobi);
    const auto t0_ilu = Clock::now();
    const auto g_ilu = w::solve_gmres(A, b, 20, 200, 1e-12, w::KrylovPrecond::ILU0);
    const auto t1_ilu = Clock::now();

    require(g_none.status == w::KrylovStatus::Converged && g_none.true_rel_residual < 1e-12,
            "Unpreconditioned GMRES(20) must converge");
    require(g_jac.status == w::KrylovStatus::Converged && g_jac.true_rel_residual < 1e-12,
            "Jacobi GMRES(20) must converge");
    require(g_ilu.status == w::KrylovStatus::Converged && g_ilu.true_rel_residual < 1e-12,
            "ILU(0) GMRES(20) must converge < 1e-12");
    require(g_ilu.max_arnoldi_ortho_err < 1e-12, "MGS2 Arnoldi orthogonality < 1e-12");
    const double mv_gain = static_cast<double>(g_none.matvecs) / static_cast<double>(g_ilu.matvecs);
    std::printf("  CTMC Resolvent (n=256):   skew=%.4f, CG_guard=REJECTED, CG_naive=%.2e, "
                "GMRES(20)=%d mv, +Jacobi=%d mv, +ILU(0)=%d mv (%.2fx fewer, res=%.2e, time=%.1f us)\n",
                skew, cg_unsafe.true_rel_residual, g_none.matvecs, g_jac.matvecs, g_ilu.matvecs,
                mv_gain, g_ilu.true_rel_residual, elapsed_us(t0_ilu, t1_ilu));
    require(mv_gain >= 3.0, "GMRES(20)+ILU(0) must cut matvecs by >= 3x vs unpreconditioned");

    // 4B.2 Non-normal cyclic shift stagnation negative control (n=64).
    constexpr size_t NS = 64;
    w::CsrMatrix S;
    S.n = NS;
    S.row_ptr.push_back(0);
    for (size_t i = 0; i < NS; ++i) {
        S.col_idx.push_back((i + 1) % NS);
        S.values.push_back(1.0);
        S.row_ptr.push_back(S.col_idx.size());
    }
    std::vector<double> bs(NS, 0.0);
    bs[0] = 1.0;
    const auto st4 = w::solve_gmres(S, bs, 4, 20, 1e-12, w::KrylovPrecond::None);
    const auto st64 = w::solve_gmres(S, bs, 64, 2, 1e-12, w::KrylovPrecond::None);
    require(st4.status != w::KrylovStatus::Converged && st4.true_rel_residual > 0.99,
            "Cyclic shift GMRES(4) must stagnate at ~1.0");
    require(st64.status == w::KrylovStatus::Converged && st64.true_rel_residual < 1e-12,
            "Cyclic shift GMRES(64) must converge exactly");
    std::printf("  Cyclic Shift Control:     GMRES(4) res=%.3f (stalled) vs GMRES(64) res=%.2e (%d it)\n",
                st4.true_rel_residual, st64.true_rel_residual, st64.iters);
}

// ============================================================================
// Settings Registry Verification (4 new flags, all default "0")
// ============================================================================

void test_settings_registry_flags() {
    std::printf("=== Settings Registry: 4 Wave-150-D Opt-In Flags (default \"0\") ===\n");
    const std::array<const char*, 4> flags = {
        "NEFON_SOLVER_SAFEGUARDED_AA",
        "NEFON_VRAM_OCTAGON_DBM_CERT",
        "NEFON_SLA_LUGANNANI_RICE_TAIL",
        "NEFON_RATE_DIST_BLAHUT_ARIMOTO",
    };
    for (const char* name : flags) {
        const auto* spec = hf::settings::find_spec(name);
        require(spec != nullptr, "Wave-150-D flag must exist in settings_registry.hpp");
        require(spec->type == hf::settings::Type::Bool, "Wave-150-D flag must be Bool");
        require(std::string(spec->default_value) == "0", "Wave-150-D flag default must be \"0\"");
        std::printf("  OK: %s (type=bool, default=\"%s\")\n", name, spec->default_value);
    }
}

}  // namespace

int main() {
    test_pillar1_anderson_aa();
    test_pillar2_octagon_dbm();
    test_pillar3_lugannani_rice();
    test_pillar4_blahut_arimoto_and_gmres();
    test_settings_registry_flags();
    std::printf("ALL WAVE-150-D TESTS PASSED (0%% GPU).\n");
    return 0;
}
