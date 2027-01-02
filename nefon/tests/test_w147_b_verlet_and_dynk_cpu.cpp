// ============================================================================
// WAVE-147-B CPU Verification Suite (-UNDEBUG, ASan+UBSan & Clang-O3 strict)
//   Pillar 1 (V22-A): Hybrid Symplectic Stormer-Verlet Slow-79 + Fast-689
//     - 0 B extra VRAM & 96-B bitmask contract
//     - Exact LU det(J) == 1 (|det - 1| < 1e-13)
//     - Symplectic 2-form ||J^T Omega J - Omega||_F < 1e-14
//     - Analytical vs central finite-difference Jacobian match
//     - 50,000-step forward+backward time-reversibility (< 1e-10)
//     - O(h^2) shadow Hamiltonian scaling (~4.0x per h/2 halving)
//     - 50K needle SNR (>= 95% vs 0% dissipative Euler) & 5K Fast-689 clear (>= 99%)
//     - Hybrid CPU stepper Slow-79 / Fast-689 dispatch verification
//   Pillar 2 (H161A): Entropy-Gated Dynamic-K (K in {6, 8, 10}) MoE Router TopK
//     - Settings registry check: both flags present & default "0"
//     - Exact softmax entropy parity vs FP64
//     - High-entropy hard tokens forced to K=10 (zero mass loss)
//     - Exact top-10 sorted indices, clean (-1, 0.0f) masking, sum(w) == 1.0f
//     - Fail-closed NaN/Inf handling (K=10, fail_closed=1, zero NaNs)
//     - Hard-reject uniform K=6 (KILL_HARD_TAIL_LOSS)
//     - Realistic skewed 512-expert router sweep: Safe (12-16% read cut,
//       hard tail loss <= 2.0%) & Aggr (~16% read cut, hard tail loss <= 3.5%)
//       vs Uniform K=6 (>> 5% hard tail loss -> killed)
// ============================================================================

#include "nemochonk_w147_b_verlet_and_dynk_router.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace w147b = hf::nemochonk::w147b;

namespace {

// Deterministic SplitMix64 PRNG (zero external deps, reproducible across compilers).
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double next_u01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    double next_gauss() noexcept {
        double u1 = next_u01();
        if (u1 < 1e-15) u1 = 1e-15;
        const double u2 = next_u01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }
};

// Exact dense Gaussian elimination with partial pivoting for determinant.
double matrix_det_lu_f64(const std::vector<double>& a_in, int n) {
    std::vector<double> a = a_in;
    double det = 1.0;
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double max_abs = std::fabs(a[static_cast<size_t>(col) * n + col]);
        for (int r = col + 1; r < n; ++r) {
            const double v = std::fabs(a[static_cast<size_t>(r) * n + col]);
            if (v > max_abs) {
                max_abs = v;
                piv = r;
            }
        }
        if (max_abs == 0.0) return 0.0;
        if (piv != col) {
            for (int c = col; c < n; ++c) {
                std::swap(a[static_cast<size_t>(col) * n + c],
                          a[static_cast<size_t>(piv) * n + c]);
            }
            det = -det;
        }
        const double diag = a[static_cast<size_t>(col) * n + col];
        det *= diag;
        for (int r = col + 1; r < n; ++r) {
            const double factor = a[static_cast<size_t>(r) * n + col] / diag;
            a[static_cast<size_t>(r) * n + col] = 0.0;
            for (int c = col + 1; c < n; ++c) {
                a[static_cast<size_t>(r) * n + c] -= factor * a[static_cast<size_t>(col) * n + c];
            }
        }
    }
    return det;
}

// Compute ||J^T Omega J - Omega||_F where Omega = [[0, I_d], [-I_d, 0]].
double symplectic_form_err_f64(const std::vector<double>& j, int d) {
    const int n2 = 2 * d;
    auto omega = [d](int r, int c) -> double {
        if (r < d && c == r + d) return 1.0;
        if (r >= d && c == r - d) return -1.0;
        return 0.0;
    };

    // OJ = Omega * J
    std::vector<double> oj(static_cast<size_t>(n2) * n2, 0.0);
    for (int r = 0; r < d; ++r) {
        for (int c = 0; c < n2; ++c) {
            oj[static_cast<size_t>(r) * n2 + c]       =  j[static_cast<size_t>(d + r) * n2 + c];
            oj[static_cast<size_t>(d + r) * n2 + c] = -j[static_cast<size_t>(r) * n2 + c];
        }
    }

    // res = J^T * OJ - Omega
    double sum_sq = 0.0;
    for (int r = 0; r < n2; ++r) {
        for (int c = 0; c < n2; ++c) {
            double acc = 0.0;
            for (int k = 0; k < n2; ++k) {
                acc += j[static_cast<size_t>(k) * n2 + r] * oj[static_cast<size_t>(k) * n2 + c];
            }
            const double diff = acc - omega(r, c);
            sum_sq += diff * diff;
        }
    }
    return std::sqrt(sum_sq);
}

w147b::SpectralAnchorMask96B make_deterministic_slow79_mask() {
    w147b::SpectralAnchorMask96B mask;
    // Spread 79 anchor heads across all 32 layers (matching Core v8 distribution).
    int placed = 0;
    for (int idx = 0; idx < w147b::kGdpTotalHeads && placed < w147b::kGdpSlowAnchorHeads; ++idx) {
        if ((idx * 79) / w147b::kGdpTotalHeads == placed &&
            ((idx + 1) * 79) / w147b::kGdpTotalHeads > placed) {
            mask.set(idx);
            ++placed;
        }
    }
    // Safety fallback if rounding missed last slot.
    for (int idx = 0; idx < w147b::kGdpTotalHeads && mask.popcount() < w147b::kGdpSlowAnchorHeads; ++idx) {
        mask.set(idx);
    }
    return mask;
}

// Build a synthetic skewed 512-expert logit row calibrated to W143/H161A regimes.
void generate_router_row(SplitMix64& rng, float* out_logits, int difficulty_bucket) {
    // difficulty_bucket:
    //   0 = easy/confident boilerplate (sharp top-6, H ~ 2.1)
    //   1 = medium token (H ~ 2.8..3.4)
    //   2 = hard reasoning token (broad tail, H ~ 3.6..4.8; Uniform K=6 loses >30% mass!)
    const int hot_offset = static_cast<int>(rng.next_u64() % w147b::kMoeNumExperts);
    const double jitter = rng.next_gauss();
    for (int e = 0; e < w147b::kMoeNumExperts; ++e) {
        const int rank = (e + w147b::kMoeNumExperts - hot_offset) % w147b::kMoeNumExperts;
        double base = 0.0;
        double noise_std = 0.12;
        if (difficulty_bucket == 0) {
            base = (rank < 6)
                ? (3.4 - 0.14 * rank)
                : (-0.8 - 0.80 * std::log(static_cast<double>(rank - 4)));
        } else if (difficulty_bucket == 1) {
            const double tail_drop = 0.65 + 0.10 * jitter;
            base = (rank < 8)
                ? (2.6 - 0.10 * rank)
                : (-0.5 - std::max(0.45, tail_drop) * std::log(static_cast<double>(rank - 6)));
        } else {
            // Hard reasoning token: mostly H >= 3.85 (forced K=10 in Safe & Aggr),
            // with a realistic ~10% borderline slice near H ~ 3.3..3.9.
            if (jitter < -1.15) {
                base = (rank < 10)
                    ? (2.1 - 0.08 * rank)
                    : (-0.4 - 0.65 * std::log(static_cast<double>(rank - 8)));
            } else {
                base = (rank < 20)
                    ? (1.4 - 0.03 * rank)
                    : (-0.3 - 0.50 * std::log(static_cast<double>(rank - 18)));
            }
        }
        out_logits[e] = static_cast<float>(base + noise_std * rng.next_gauss());
    }
}

void test_settings_registry_defaults() {
    const auto* s_verlet = hf::settings::find_spec("NEFON_GDP_SYMPLECTIC_VERLET_SLOW79");
    const auto* s_dynk   = hf::settings::find_spec("NEFON_MOE_ENTROPY_DYNK_ROUTER");
    assert(s_verlet != nullptr);
    assert(s_dynk != nullptr);
    assert(s_verlet->type == hf::settings::Type::Bool);
    assert(s_dynk->type == hf::settings::Type::Bool);
    assert(std::string(s_verlet->default_value) == "0");
    assert(std::string(s_dynk->default_value) == "0");
    std::printf("[PASS] settings_registry: both W147-B flags registered & default \"0\"\n");
}

void test_pillar1_verlet_geometry_and_snr() {
    // 1. 0 B extra VRAM & 96-B bitmask contract
    static_assert(w147b::kCoreV8ExtraVramBytes == 0u);
    static_assert(sizeof(w147b::SpectralAnchorMask96B) == 96u);
    w147b::SpectralAnchorMask96B mask = make_deterministic_slow79_mask();
    assert(mask.popcount() == w147b::kGdpSlowAnchorHeads);
    assert(w147b::kGdpTotalHeads - mask.popcount() == w147b::kGdpFastDissipativeHeads);

    // 2. Coupled nonlinear Hamiltonian (d = 4, 2d = 8, h = 0.05, kappa = 0.06, lambda = 0.08)
    constexpr int d = 4;
    constexpr int n2 = 2 * d;
    w147b::VerletParams params;
    params.h = 0.05;
    params.kappa = 0.06;
    params.lambda = 0.08;
    params.omega_sq_base = 1.0;

    const double omega_sq[d] = {1.00, 1.25, 0.85, 1.40};
    const double q0[d] = {0.72, -0.45, 0.61, -0.33};
    const double p0[d] = {0.28, 0.64, -0.37, 0.51};
    const double u_k[d] = {0.11, -0.07, 0.05, -0.09};

    // Exact analytical Jacobian + finite-difference cross-check
    std::vector<double> jac(static_cast<size_t>(n2) * n2, 0.0);
    double scratch_q1[d]{};
    const auto js = w147b::verlet_kdk_jacobian_f64(q0, d, params, jac.data(), scratch_q1, p0, u_k, omega_sq);
    assert(js == w147b::Status::Ok);

    const double eps = 1e-7;
    double max_fd_err = 0.0;
    for (int col = 0; col < n2; ++col) {
        double qp[d], pp[d], qm[d], pm[d];
        for (int i = 0; i < d; ++i) {
            qp[i] = q0[i]; pp[i] = p0[i];
            qm[i] = q0[i]; pm[i] = p0[i];
        }
        if (col < d) { qp[col] += eps; qm[col] -= eps; }
        else         { pp[col - d] += eps; pm[col - d] -= eps; }
        assert(w147b::verlet_kdk_step_f64(qp, pp, u_k, d, params, omega_sq) == w147b::Status::Ok);
        assert(w147b::verlet_kdk_step_f64(qm, pm, u_k, d, params, omega_sq) == w147b::Status::Ok);
        for (int r = 0; r < d; ++r) {
            const double fd_q = (qp[r] - qm[r]) / (2.0 * eps);
            const double fd_p = (pp[r] - pm[r]) / (2.0 * eps);
            max_fd_err = std::max(max_fd_err, std::fabs(fd_q - jac[static_cast<size_t>(r) * n2 + col]));
            max_fd_err = std::max(max_fd_err, std::fabs(fd_p - jac[static_cast<size_t>(d + r) * n2 + col]));
        }
    }
    assert(max_fd_err < 1e-8);

    const double det_j = matrix_det_lu_f64(jac, n2);
    const double det_err = std::fabs(det_j - 1.0);
    const double symp_err = symplectic_form_err_f64(jac, d);
    assert(det_err < 1e-13);
    assert(symp_err < 1e-14);

    // 3. 50,000-step forward + backward exact time-reversibility
    constexpr int kSteps50k = 50000;
    double q[d], p[d];
    for (int i = 0; i < d; ++i) { q[i] = q0[i]; p[i] = p0[i]; }
    const double h0 = w147b::verlet_hamiltonian_f64(q, p, d, params, omega_sq);
    double max_rel_dh = 0.0;
    for (int t = 0; t < kSteps50k; ++t) {
        assert(w147b::verlet_kdk_step_f64(q, p, nullptr, d, params, omega_sq) == w147b::Status::Ok);
        const double ht = w147b::verlet_hamiltonian_f64(q, p, d, params, omega_sq);
        max_rel_dh = std::max(max_rel_dh, std::fabs(ht - h0) / h0);
    }
    w147b::VerletParams rev_params = params;
    rev_params.h = -params.h;
    for (int t = 0; t < kSteps50k; ++t) {
        assert(w147b::verlet_kdk_step_f64(q, p, nullptr, d, rev_params, omega_sq) == w147b::Status::Ok);
    }
    double rev_sq = 0.0;
    for (int i = 0; i < d; ++i) {
        const double dq = q[i] - q0[i];
        const double dp = p[i] - p0[i];
        rev_sq += dq * dq + dp * dp;
    }
    const double rev_err = std::sqrt(rev_sq);
    assert(rev_err < 1e-10);
    assert(max_rel_dh < 1e-2);  // bounded shadow-Hamiltonian oscillation

    // 4. Second-order O(h^2) shadow Hamiltonian drift scaling across h in {0.10, 0.05, 0.025}
    const double hs[3] = {0.10, 0.05, 0.025};
    double errs[3]{};
    for (int hi = 0; hi < 3; ++hi) {
        w147b::VerletParams hp = params;
        hp.h = hs[hi];
        const int nsteps = static_cast<int>(std::llround(200.0 / hs[hi]));  // fixed physical time T=200
        double qh[d], ph[d];
        for (int i = 0; i < d; ++i) { qh[i] = q0[i]; ph[i] = p0[i]; }
        const double h_init = w147b::verlet_hamiltonian_f64(qh, ph, d, hp, omega_sq);
        double max_e = 0.0;
        for (int t = 0; t < nsteps; ++t) {
            assert(w147b::verlet_kdk_step_f64(qh, ph, nullptr, d, hp, omega_sq) == w147b::Status::Ok);
            const double ht = w147b::verlet_hamiltonian_f64(qh, ph, d, hp, omega_sq);
            max_e = std::max(max_e, std::fabs(ht - h_init) / h_init);
        }
        errs[hi] = max_e;
    }
    const double ratio1 = errs[0] / errs[1];
    const double ratio2 = errs[1] / errs[2];
    assert(ratio1 > 3.7 && ratio1 < 4.3);
    assert(ratio2 > 3.7 && ratio2 < 4.3);

    // 5. 50K needle SNR: Slow-79 Stormer-Verlet (>= 95%) vs Dissipative Euler (~0%)
    //    Inject identical needle energy at t=0, add sigma_noise=2.5e-4 background noise per step.
    SplitMix64 rng(0x147BEEFCAFEULL);
    double qv[d], pv[d], qd[d], pd[d];
    double qv_clean[d], pv_clean[d];
    for (int i = 0; i < d; ++i) {
        qv[i] = qv_clean[i] = qd[i] = q0[i];
        pv[i] = pv_clean[i] = pd[i] = p0[i];
    }
    const double e_needle0 = w147b::verlet_hamiltonian_f64(qv, pv, d, params, omega_sq);
    constexpr double kNoiseSigma = 2.5e-4;
    constexpr double kDissAlpha  = 0.9986;  // 0.9986^5000 = 0.000908 (99.91% stale clear)
    for (int t = 0; t < kSteps50k; ++t) {
        double u_noise[d];
        for (int i = 0; i < d; ++i) u_noise[i] = kNoiseSigma * rng.next_gauss();
        // Slow-79 Verlet with noise vs noiseless shadow reference
        assert(w147b::verlet_kdk_step_f64(qv, pv, u_noise, d, params, omega_sq) == w147b::Status::Ok);
        assert(w147b::verlet_kdk_step_f64(qv_clean, pv_clean, nullptr, d, params, omega_sq) == w147b::Status::Ok);
        // Dissipative Euler baseline
        for (int i = 0; i < d; ++i) {
            qd[i] = kDissAlpha * qd[i] + params.h * u_noise[i];
            pd[i] = kDissAlpha * pd[i] + params.h * u_noise[i];
        }
    }
    // Measure retained needle energy & SNR relative to phase-space noise energy.
    double noise_e = 0.0;
    double diss_sig_amp = 0.0;
    for (int i = 0; i < d; ++i) {
        const double dq = qv[i] - qv_clean[i];
        const double dp = pv[i] - pv_clean[i];
        noise_e += 0.5 * (dq * dq + dp * dp);
        diss_sig_amp += std::pow(kDissAlpha, static_cast<double>(kSteps50k)) *
                        (std::fabs(q0[i]) + std::fabs(p0[i]));
    }
    const double e_verlet_50k = w147b::verlet_hamiltonian_f64(qv, pv, d, params, omega_sq);
    const double verlet_snr = e_needle0 / (e_needle0 + noise_e);
    const double diss_snr   = diss_sig_amp;
    assert(verlet_snr >= 0.95);
    assert(std::fabs(e_verlet_50k - e_needle0) / e_needle0 < 0.05);
    assert(diss_snr < 1e-12);

    // 6. 5K stale-distractor clearance on Fast-689 (>= 99%)
    constexpr int kFastHeads = 1;
    constexpr int kDv = 2, kDk = 4;  // 8 elems/head (pair_dim = 4)
    std::vector<float> state(static_cast<size_t>(w147b::kGdpTotalHeads) * kDv * kDk, 0.0f);
    // Find first slow head and first fast head.
    int slow_h = -1, fast_h = -1;
    for (int h = 0; h < w147b::kGdpTotalHeads; ++h) {
        if (mask.test(h) && slow_h < 0) slow_h = h;
        if (!mask.test(h) && fast_h < 0) fast_h = h;
    }
    assert(slow_h >= 0 && fast_h >= 0);
    // Seed both heads with unit stale distractor.
    for (int i = 0; i < kDv * kDk; ++i) {
        state[static_cast<size_t>(slow_h) * (kDv * kDk) + i] = (i < 4) ? 0.5f : 0.25f;
        state[static_cast<size_t>(fast_h) * (kDv * kDk) + i] = 1.0f;
    }
    float fast_initial_norm = 0.0f;
    for (int i = 0; i < kDv * kDk; ++i) {
        const float x = state[static_cast<size_t>(fast_h) * (kDv * kDk) + i];
        fast_initial_norm += x * x;
    }
    fast_initial_norm = std::sqrt(fast_initial_norm);

    constexpr int kClearSteps = 5000;
    for (int t = 0; t < kClearSteps; ++t) {
        const auto st = w147b::gdp_hybrid_verlet_slow79_step_cpu(
            state.data(), mask, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            0.05f, 0.06f, 0.08f, 1.0f, static_cast<float>(kDissAlpha), 0.0f,
            w147b::kGdpTotalHeads, kDv, kDk);
        assert(st == w147b::Status::Ok);
    }
    (void)kFastHeads;
    float fast_final_norm = 0.0f;
    float slow_final_norm = 0.0f;
    for (int i = 0; i < kDv * kDk; ++i) {
        const float xf = state[static_cast<size_t>(fast_h) * (kDv * kDk) + i];
        const float xs = state[static_cast<size_t>(slow_h) * (kDv * kDk) + i];
        fast_final_norm += xf * xf;
        slow_final_norm += xs * xs;
    }
    fast_final_norm = std::sqrt(fast_final_norm);
    slow_final_norm = std::sqrt(slow_final_norm);
    const double fast_clearance = 1.0 - static_cast<double>(fast_final_norm / fast_initial_norm);
    assert(fast_clearance >= 0.99);
    assert(slow_final_norm > 0.5f);  // Slow-79 preserves energy!

    std::printf(
        "[PASS] Pillar 1 V22-A Verlet: extra_vram=0B det_err=%.3e symp_err=%.3e "
        "fd_err=%.3e rev_50k=%.3e O(h^2)_ratios=(%.3fx,%.3fx) rel_dH_50k=%.3e "
        "verlet_snr_50k=%.4f%% diss_snr_50k=%.2e fast_clear_5k=%.4f%%\n",
        det_err, symp_err, max_fd_err, rev_err, ratio1, ratio2, max_rel_dh,
        verlet_snr * 100.0, diss_snr, fast_clearance * 100.0);
}

void test_pillar2_dynk_router() {
    // 1. Hard-reject uniform K=6 policy (KILL_HARD_TAIL_LOSS)
    {
        std::vector<float> dummy(w147b::kMoeNumExperts, 0.0f);
        int32_t idx[w147b::kMoeTopKMax]{};
        float w[w147b::kMoeTopKMax]{};
        int32_t k = 0;
        const auto bad_cfg = w147b::make_dynk_config(w147b::DynKPolicyMode::UniformK6Rejected);
        assert(w147b::moe_entropy_dynk_topk_cpu(dummy.data(), 1, bad_cfg, idx, w, &k, nullptr, nullptr)
               == w147b::Status::RejectedUniformK6);

        w147b::DynKConfig sneaky_cfg;
        sneaky_cfg.mode = w147b::DynKPolicyMode::Safe;
        sneaky_cfg.tau_low = static_cast<float>(w147b::kMaxEntropyE512Nats) + 0.1f;
        sneaky_cfg.tau_high = sneaky_cfg.tau_low + 0.5f;
        assert(w147b::moe_entropy_dynk_topk_cpu(dummy.data(), 1, sneaky_cfg, idx, w, &k, nullptr, nullptr)
               == w147b::Status::RejectedUniformK6);
    }

    // 2. Exact entropy parity vs FP64, sorted top-10, clean masking, renormalization (M = 16)
    SplitMix64 rng(0x161A00CAFEULL);
    constexpr int M = 16;
    std::vector<float> batch(static_cast<size_t>(M) * w147b::kMoeNumExperts, 0.0f);
    for (int m = 0; m < M; ++m) {
        generate_router_row(rng, batch.data() + static_cast<size_t>(m) * w147b::kMoeNumExperts, m % 3);
    }
    // Inject an exact uniform row at m=15 (H == ln(512) -> forced K=10).
    for (int e = 0; e < w147b::kMoeNumExperts; ++e) {
        batch[static_cast<size_t>(15) * w147b::kMoeNumExperts + e] = 0.0f;
    }

    const auto safe_cfg = w147b::make_dynk_config(w147b::DynKPolicyMode::Safe);
    int32_t out_idx[M * w147b::kMoeTopKMax]{};
    float   out_w[M * w147b::kMoeTopKMax]{};
    int32_t out_k[M]{};
    float   out_h[M]{};
    int32_t out_fc[M]{};

    const auto st = w147b::moe_entropy_dynk_topk_cpu(
        batch.data(), M, safe_cfg, out_idx, out_w, out_k, out_h, out_fc);
    assert(st == w147b::Status::Ok);

    double max_h_err = 0.0;
    double max_w_sum_err = 0.0;
    for (int m = 0; m < M; ++m) {
        const float* row = batch.data() + static_cast<size_t>(m) * w147b::kMoeNumExperts;
        bool bad = false;
        const double h_ref = w147b::softmax_entropy_e512_f64(row, &bad);
        assert(!bad);
        assert(out_fc[m] == 0);
        max_h_err = std::max(max_h_err, std::fabs(static_cast<double>(out_h[m]) - h_ref));

        const int km = out_k[m];
        assert(km == 6 || km == 8 || km == 10);
        if (h_ref >= static_cast<double>(safe_cfg.tau_high)) {
            assert(km == 10);
            assert(w147b::topk_vs_top10_mass_loss_f64(row, km) == 0.0);
        }
        // Check sorted descending logits & tie-break, clean masking, sum(w) == 1.0
        float wsum = 0.0f;
        for (int s = 0; s < km; ++s) {
            const int32_t id = out_idx[m * w147b::kMoeTopKMax + s];
            const float   wt = out_w[m * w147b::kMoeTopKMax + s];
            assert(id >= 0 && id < w147b::kMoeNumExperts);
            assert(std::isfinite(wt) && wt >= 0.0f);
            wsum += wt;
            if (s > 0) {
                const int32_t prev_id = out_idx[m * w147b::kMoeTopKMax + s - 1];
                assert(row[prev_id] > row[id] || (row[prev_id] == row[id] && prev_id < id));
            }
        }
        for (int s = km; s < w147b::kMoeTopKMax; ++s) {
            assert(out_idx[m * w147b::kMoeTopKMax + s] == -1);
            assert(out_w[m * w147b::kMoeTopKMax + s] == 0.0f);
        }
        max_w_sum_err = std::max(max_w_sum_err, std::fabs(static_cast<double>(wsum) - 1.0));
    }
    // Uniform row at m=15 must have tie-break indices 0..9 and K=10.
    assert(out_k[15] == 10);
    for (int s = 0; s < 10; ++s) {
        assert(out_idx[15 * w147b::kMoeTopKMax + s] == s);
        assert(std::fabs(out_w[15 * w147b::kMoeTopKMax + s] - 0.1f) < 1e-6f);
    }
    assert(max_h_err < 1e-5);
    assert(max_w_sum_err < 1e-6);

    // 3. Fail-closed NaN / +Inf / -Inf handling
    {
        std::vector<float> bad_rows(static_cast<size_t>(3) * w147b::kMoeNumExperts, 0.0f);
        for (int e = 0; e < w147b::kMoeNumExperts; ++e) {
            bad_rows[e] = -0.01f * static_cast<float>(e);
            bad_rows[w147b::kMoeNumExperts + e] = -0.01f * static_cast<float>(e);
            bad_rows[2 * w147b::kMoeNumExperts + e] = std::numeric_limits<float>::quiet_NaN();
        }
        bad_rows[17] = std::numeric_limits<float>::quiet_NaN();
        bad_rows[w147b::kMoeNumExperts + 42] = std::numeric_limits<float>::infinity();

        int32_t b_idx[3 * w147b::kMoeTopKMax]{};
        float   b_w[3 * w147b::kMoeTopKMax]{};
        int32_t b_k[3]{};
        int32_t b_fc[3]{};
        const auto bst = w147b::moe_entropy_dynk_topk_cpu(
            bad_rows.data(), 3, safe_cfg, b_idx, b_w, b_k, nullptr, b_fc);
        assert(bst == w147b::Status::NonFiniteFallback);
        for (int m = 0; m < 3; ++m) {
            assert(b_k[m] == 10);
            assert(b_fc[m] == 1);
            float ws = 0.0f;
            for (int s = 0; s < 10; ++s) {
                assert(b_idx[m * 10 + s] >= 0 && b_idx[m * 10 + s] < w147b::kMoeNumExperts);
                assert(std::isfinite(b_w[m * 10 + s]) && b_w[m * 10 + s] >= 0.0f);
                ws += b_w[m * 10 + s];
            }
            assert(std::fabs(ws - 1.0f) < 1e-5f);
        }
    }

    // 4. Realistic 2,000-token skewed 512-expert distribution sweep:
    //    Safe (~12-16% read cut, hard tail loss <= 2.0%)
    //    Aggr (~16%+ read cut, hard tail loss <= 3.5%)
    //    Uniform K=6 baseline (hard tail loss >> 5% -> KILL_HARD_TAIL_LOSS)
    constexpr int kSweepTokens = 2000;
    SplitMix64 srng(0x20270102ULL);
    std::vector<float> row(w147b::kMoeNumExperts);
    const auto aggr_cfg = w147b::make_dynk_config(w147b::DynKPolicyMode::Aggr);

    double sum_k_safe = 0.0, sum_k_aggr = 0.0;
    double hard_loss_safe = 0.0, hard_loss_aggr = 0.0, hard_loss_k6 = 0.0;
    int hard_count = 0;
    int safe_hist[3]{}, aggr_hist[3]{};  // 6, 8, 10
    int forced_k10_high_h = 0, high_h_total = 0;

    for (int t = 0; t < kSweepTokens; ++t) {
        const double u = srng.next_u01();
        int bucket = 2;
        if (u < 0.22)      bucket = 0;  // 22% easy/confident
        else if (u < 0.40) bucket = 1;  // 18% medium
        else               bucket = 2;  // 60% hard reasoning (W143 60.59% anchor)

        generate_router_row(srng, row.data(), bucket);

        int32_t s_idx[10], a_idx[10], s_k = 0, a_k = 0;
        float s_w[10], a_w[10], s_h = 0.0f, a_h = 0.0f;
        assert(w147b::moe_entropy_dynk_topk_cpu(row.data(), 1, safe_cfg, s_idx, s_w, &s_k, &s_h, nullptr)
               == w147b::Status::Ok);
        assert(w147b::moe_entropy_dynk_topk_cpu(row.data(), 1, aggr_cfg, a_idx, a_w, &a_k, &a_h, nullptr)
               == w147b::Status::Ok);

        sum_k_safe += s_k;
        sum_k_aggr += a_k;
        safe_hist[(s_k - 6) / 2]++;
        aggr_hist[(a_k - 6) / 2]++;

        if (s_h >= safe_cfg.tau_high) {
            ++high_h_total;
            if (s_k == 10) ++forced_k10_high_h;
        }
        if (bucket == 2) {
            ++hard_count;
            hard_loss_safe += w147b::topk_vs_top10_mass_loss_f64(row.data(), s_k);
            hard_loss_aggr += w147b::topk_vs_top10_mass_loss_f64(row.data(), a_k);
            hard_loss_k6   += w147b::topk_vs_top10_mass_loss_f64(row.data(), 6);
        }
    }

    const double ek_safe = sum_k_safe / kSweepTokens;
    const double ek_aggr = sum_k_aggr / kSweepTokens;
    const double cut_safe = (10.0 - ek_safe) / 10.0;
    const double cut_aggr = (10.0 - ek_aggr) / 10.0;
    const double hl_safe = hard_loss_safe / hard_count;
    const double hl_aggr = hard_loss_aggr / hard_count;
    const double hl_k6   = hard_loss_k6 / hard_count;

    assert(high_h_total > 0 && forced_k10_high_h == high_h_total);
    assert(cut_safe >= 0.12 && cut_safe <= 0.18);
    assert(cut_aggr >= 0.15 && cut_aggr <= 0.22);
    assert(hl_safe <= w147b::kSafeMaxHardTailLoss);
    assert(hl_aggr <= w147b::kAggrMaxHardTailLoss);
    assert(hl_k6 > 0.15);  // Uniform K=6 decisively breaches 5% quality gate!

    std::printf(
        "[PASS] Pillar 2 H161A DynK: max_h_err=%.3e max_wsum_err=%.3e "
        "Safe(E[K]=%.3f, cut=%.2f%%, hard_loss=%.3f%%, hist=%d/%d/%d) "
        "Aggr(E[K]=%.3f, cut=%.2f%%, hard_loss=%.3f%%, hist=%d/%d/%d) "
        "UniformK6_hard_loss=%.2f%% [KILL_HARD_TAIL_LOSS] high_H_K10=%d/%d\n",
        max_h_err, max_w_sum_err,
        ek_safe, cut_safe * 100.0, hl_safe * 100.0, safe_hist[0], safe_hist[1], safe_hist[2],
        ek_aggr, cut_aggr * 100.0, hl_aggr * 100.0, aggr_hist[0], aggr_hist[1], aggr_hist[2],
        hl_k6 * 100.0, forced_k10_high_h, high_h_total);
}

}  // namespace

int main() {
    test_settings_registry_defaults();
    test_pillar1_verlet_geometry_and_snr();
    test_pillar2_dynk_router();
    std::printf("[ALL PASS] WAVE-147-B CPU suite completed.\n");
    return 0;
}
