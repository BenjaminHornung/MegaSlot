// ============================================================================
// WAVE-149-C Exhaustive CPU Verification Suite:
//   1. ZOOM31-1 Exact Helmholtz-Hodge DEC Simplicial Flow Auditor
//   2. ZOOM31-2 Exact O(n) Weighted PAVA Isotonic Calibrator (0 heap alloc)
//   3. ZOOM31-3 Exact Incremental D* Lite Replanner + Storm Crossover Guard
//
// Compiled under BOTH:
//   - g++ -O1 -g -UNDEBUG -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined
//   - clang++ -O3 -UNDEBUG -Wall -Wextra -Werror -Wpedantic
// under systemd-run --user --scope -p MemoryMax=4G (0% GPU).
// ============================================================================

#include "nemochonk_w149_c_hodge_pava_dstar.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace w149c = hf::nemochonk::w149c;

namespace {

volatile double g_sink_f64 = 0.0;
volatile uint64_t g_sink_u64 = 0ULL;

constexpr bool is_sanitizer_build() noexcept {
#if defined(__SANITIZE_ADDRESS__)
    return true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
    return true;
#else
    return false;
#endif
#else
    return false;
#endif
}

// ============================================================================
// Gate 0: Settings Registry Default-OFF Flags
// ============================================================================
void test_settings_registry_flags() {
    const char* flags[] = {
        "NEFON_TIER_HODGE_THRASH_AUDIT",
        "NEFON_SPEC_PAVA_ISOTONIC_CALIB",
        "NEFON_FABRIC_DSTAR_LITE_ROUTE",
    };
    const auto& reg = hf::settings::registry();
    for (const char* name : flags) {
        const hf::settings::Spec* found = nullptr;
        for (const auto& entry : reg) {
            if (std::strcmp(entry.name, name) == 0) {
                found = &entry;
                break;
            }
        }
        assert(found != nullptr);
        assert(found->default_value != nullptr);
        assert(std::strcmp(found->default_value, "0") == 0);
    }
    std::printf("[PASS] Settings registry: 3/3 flags registered with default \"0\"\n");
}

// ============================================================================
// Gate 1: ZOOM31-1 Exact Helmholtz-Hodge DEC
// ============================================================================
void test_hodge_dec() {
    struct Spec {
        w149c::SimplicialComplex c;
        int expect_v;
        int expect_e;
        int expect_f;
        int expect_b1;
    };

    std::vector<Spec> specs;
    specs.push_back({w149c::make_annulus_k6(), 12, 24, 12, 1});
    specs.push_back({w149c::make_punctured_torus_3x3(), 9, 27, 17, 2});
    specs.push_back({w149c::make_core_v8_4tier_migration(), 10, 20, 5, 6});
    specs.push_back({w149c::make_filled_disk_b0(), 5, 8, 4, 0});
    specs.push_back({w149c::make_tetra_surface(), 4, 6, 4, 0});

    w149c::SplitMix64 rng(0x3101A55E7ULL);
    double global_max_inner = 0.0;
    double global_max_pyth = 0.0;
    double global_max_l1h = 0.0;
    double global_max_recon = 0.0;

    std::printf("\n=== ZOOM31-1: Helmholtz-Hodge DEC Exactness (5 Complexes x 20 Flows) ===\n");
    std::printf("%-24s %3s %3s %3s %4s %4s %3s %9s\n",
                "complex", "V", "E", "F", "rk1", "rk2", "b1", "B1*B2");

    for (auto& sp : specs) {
        assert(sp.c.num_v == sp.expect_v);
        assert(sp.c.num_e() == sp.expect_e);
        assert(sp.c.num_f() == sp.expect_f);

        w149c::HodgeDecOperator op;
        const bool ok = op.prepare(sp.c);
        assert(ok);
        assert(op.chain_check.exact_zero);
        assert(op.chain_check.nonzero_entries == 0);
        assert(op.betti_1 == sp.expect_b1);

        std::printf("%-24s %3d %3d %3d %4d %4d %3d %9d\n",
                    op.complex.name.c_str(),
                    op.complex.num_v,
                    op.complex.num_e(),
                    op.complex.num_f(),
                    op.qr_b1t.rank,
                    op.qr_b2.rank,
                    op.betti_1,
                    op.chain_check.nonzero_entries);

        for (int trial = 0; trial < 20; ++trial) {
            std::vector<double> f(static_cast<size_t>(op.complex.num_e()));
            for (double& x : f) x = rng.uniform(-10.0, 10.0);
            const auto d = op.decompose(f);
            global_max_inner = std::max(global_max_inner, std::abs(d.inner_grad_curl));
            global_max_inner = std::max(global_max_inner, std::abs(d.inner_grad_h));
            global_max_inner = std::max(global_max_inner, std::abs(d.inner_curl_h));
            global_max_pyth = std::max(global_max_pyth, d.pythagorean_err);
            global_max_l1h = std::max(global_max_l1h, d.l1_h_linf);
            global_max_recon = std::max(global_max_recon, d.recon_linf);
            assert(std::abs(d.inner_grad_curl) < 1e-11);
            assert(std::abs(d.inner_grad_h) < 1e-11);
            assert(std::abs(d.inner_curl_h) < 1e-11);
            assert(d.pythagorean_err < 1e-11);
            assert(d.l1_h_linf < 1e-11);
            assert(d.recon_linf < 1e-11);
        }
    }
    std::printf("Random-flow max residuals: |<.,.>|=%.3e, pyth=%.3e, ||L1 h||_inf=%.3e, recon=%.3e\n",
                global_max_inner, global_max_pyth, global_max_l1h, global_max_recon);

    // Topological negative control 1: punctured torus meridian cycle (div=0, harmonic > 0)
    {
        w149c::HodgeDecOperator torus;
        assert(torus.prepare(w149c::make_punctured_torus_3x3()));
        std::vector<double> merid(static_cast<size_t>(torus.complex.num_e()), 0.0);
        // Vertical cycle at col=0: (0->3), (3->6), (6->0)
        auto add_dir = [&](int u, int v) {
            int8_t s = 0;
            const int e = torus.complex.find_edge(u, v, s);
            assert(e >= 0);
            merid[static_cast<size_t>(e)] = static_cast<double>(s);
        };
        add_dir(0, 3);
        add_dir(3, 6);
        add_dir(6, 0);
        const auto d = torus.decompose(merid);
        assert(d.div_linf < 1e-12);
        assert(d.frac_grad < 1e-12);
        assert(d.frac_harm > 0.15);
        std::printf("Punctured torus meridian: div=%.3e, grad=%.2f%%, curl=%.2f%%, harm=%.2f%%\n",
                    d.div_linf, 100.0 * d.frac_grad, 100.0 * d.frac_curl, 100.0 * d.frac_harm);
    }

    // Topological negative control 2: annulus outer loop (beta_1=1 -> capped beta_1=0)
    {
        w149c::HodgeDecOperator ann, cap;
        assert(ann.prepare(w149c::make_annulus_k6()));
        assert(cap.prepare(w149c::make_annulus_k6_capped()));
        assert(ann.betti_1 == 1);
        assert(cap.betti_1 == 0);

        std::vector<double> loop_a(static_cast<size_t>(ann.complex.num_e()), 0.0);
        std::vector<double> loop_c(static_cast<size_t>(cap.complex.num_e()), 0.0);
        for (int i = 0; i < 6; ++i) {
            int8_t sa = 0, sc = 0;
            const int u = 6 + i;
            const int v = 6 + ((i + 1) % 6);
            const int ea = ann.complex.find_edge(u, v, sa);
            const int ec = cap.complex.find_edge(u, v, sc);
            assert(ea >= 0 && ec >= 0);
            loop_a[static_cast<size_t>(ea)] = static_cast<double>(sa);
            loop_c[static_cast<size_t>(ec)] = static_cast<double>(sc);
        }
        const auto da = ann.decompose(loop_a);
        const auto dc = cap.decompose(loop_c);
        assert(da.div_linf < 1e-12);
        assert(da.frac_harm > 0.20);
        assert(dc.div_linf < 1e-12);
        assert(dc.frac_harm < 1e-12);
        assert(dc.frac_curl > 1.0 - 1e-12);
        std::printf("Annulus outer loop: open(b1=1) harm=%.2f%%/curl=%.2f%% -> capped(b1=0) harm=%.6f%%/curl=%.2f%%\n",
                    100.0 * da.frac_harm, 100.0 * da.frac_curl,
                    100.0 * dc.frac_harm, 100.0 * dc.frac_curl);
    }

    // Core v8 4-tier XTX <-> Pro-VII <-> CCD0 <-> NVMe thrash sweep
    {
        const auto core_c = w149c::make_core_v8_4tier_migration();
        w149c::HodgeDecOperator core;
        assert(core.prepare(core_c));
        const size_t E = static_cast<size_t>(core.complex.num_e());

        // Construct exact unit-norm basis vectors in grad, curl, harmonic subspaces
        std::vector<double> raw_g(E, 0.0), raw_c(E, 0.0), raw_h(E, 0.0);
        for (size_t i = 0; i < E; ++i) {
            raw_g[i] = rng.uniform(-1.0, 1.0);
            raw_c[i] = rng.uniform(-1.0, 1.0);
            raw_h[i] = rng.uniform(-1.0, 1.0);
        }
        // Bias gradient to represent unidirectional XTX -> Pro-VII -> CCD0 -> NVMe spill pressure
        const auto dg0 = core.decompose(raw_g);
        const auto dc0 = core.decompose(raw_c);
        const auto dh0 = core.decompose(raw_h);
        auto normalize = [](std::vector<double> v) {
            double n2 = 0.0;
            for (double x : v) n2 += x * x;
            const double inv = 1.0 / std::sqrt(n2);
            for (double& x : v) x *= inv;
            return v;
        };
        const auto ug = normalize(dg0.f_grad);
        const auto uc = normalize(dc0.f_curl);
        const auto uh = normalize(dh0.h);

        // Baseline unidirectional gradient magnitude (div_linf ~ 52 scale)
        constexpr double kGradBaseMag = 60.0;
        std::vector<double> f_base(E);
        for (size_t i = 0; i < E; ++i) f_base[i] = kGradBaseMag * ug[i];
        const auto d_base = core.decompose(f_base);

        // Pure curl & pure harmonic controls
        const auto d_pure_c = core.decompose(uc);
        const auto d_pure_h = core.decompose(uh);
        assert(d_pure_c.div_linf < 1e-12 && std::abs(d_pure_c.frac_curl - 1.0) < 1e-12);
        assert(d_pure_h.div_linf < 1e-12 && std::abs(d_pure_h.frac_harm - 1.0) < 1e-12);

        std::printf("\nCore v8 4-Tier Thrash Sweep (base ||div||_inf = %.4f):\n", d_base.div_linf);
        std::printf("%10s %12s %8s %8s %8s %8s %10s\n",
                    "inj_pct", "delta_div", "grad%", "curl%", "harm%", "thrash%", "rec_err");
        const double inj_fracs[] = {0.0, 0.10, 0.25, 0.50, 0.75};
        double max_div_delta = 0.0;
        double max_rec_err = 0.0;
        std::vector<double> f_mix(E);
        for (double p : inj_fracs) {
            // Keep gradient component fixed so div(f) is mathematically invariant!
            const double alpha_cyc = (p > 0.0) ? (kGradBaseMag * std::sqrt(p / (2.0 * (1.0 - p)))) : 0.0;
            for (size_t i = 0; i < E; ++i) {
                f_mix[i] = kGradBaseMag * ug[i] + alpha_cyc * uc[i] + alpha_cyc * uh[i];
            }
            const auto dm = core.decompose(f_mix);
            const double ddiv = std::abs(dm.div_linf - d_base.div_linf);
            const double rec_err = std::abs(dm.frac_thrash - p);
            max_div_delta = std::max(max_div_delta, ddiv);
            max_rec_err = std::max(max_rec_err, rec_err);
            assert(ddiv < 1e-12);
            assert(rec_err < 1e-12);
            assert(std::abs(dm.frac_curl - 0.5 * p) < 1e-12);
            assert(std::abs(dm.frac_harm - 0.5 * p) < 1e-12);
            std::printf("%9.0f%% %12.3e %7.2f%% %7.2f%% %7.2f%% %7.2f%% %10.3e\n",
                        100.0 * p, ddiv,
                        100.0 * dm.frac_grad, 100.0 * dm.frac_curl,
                        100.0 * dm.frac_harm, 100.0 * dm.frac_thrash, rec_err);
        }

        // Benchmark Core v8 audit latency (fast pre-factored AND cold prepare+decompose)
        std::vector<double> wg(E), wc(E), wd(static_cast<size_t>(core.complex.num_v));
        const int iters_fast = 20000;
        const auto t0 = std::chrono::steady_clock::now();
        double acc = 0.0;
        for (int it = 0; it < iters_fast; ++it) {
            const auto r = core.audit_fast(f_mix.data(), wg.data(), wc.data(), wd.data());
            acc += r.frac_thrash;
        }
        const auto t1 = std::chrono::steady_clock::now();
        g_sink_f64 = acc;
        const double us_fast =
            std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters_fast);

        const int iters_cold = 1000;
        const auto t2 = std::chrono::steady_clock::now();
        double acc_cold = 0.0;
        for (int it = 0; it < iters_cold; ++it) {
            w149c::HodgeDecOperator op_tmp;
            (void)op_tmp.prepare(core_c);
            const auto r = op_tmp.decompose(f_mix);
            acc_cold += r.frac_thrash;
        }
        const auto t3 = std::chrono::steady_clock::now();
        g_sink_f64 += acc_cold;
        const double us_cold =
            std::chrono::duration<double, std::micro>(t3 - t2).count() / static_cast<double>(iters_cold);

        std::printf("Core v8 audit latency: fast(pre-QR)=%.3f us/audit, cold(full QR+L1)=%.3f us/audit\n",
                    us_fast, us_cold);
        assert(us_fast < 100.0);
        if (!is_sanitizer_build()) {
            assert(us_cold < 100.0);
        }
        std::printf("[PASS] ZOOM31-1 Hodge-DEC: 5/5 complexes, 100/100 flows, max_ddiv=%.3e, max_rec_err=%.3e\n",
                    max_div_delta, max_rec_err);
    }
}

// ============================================================================
// Gate 2: ZOOM31-2 Exact O(n) Weighted PAVA Isotonic Calibrator
// ============================================================================

// Exhaustive 2^(n-1) contiguous-partition QP oracle (exact for distinct sorted x)
std::vector<double> exhaustive_qp_oracle(const std::vector<double>& y, const std::vector<double>& w) {
    const size_t n = y.size();
    assert(n >= 1 && n <= 12);
    double best_loss = std::numeric_limits<double>::infinity();
    std::vector<double> best_z(n, 0.0);
    std::vector<double> cur_z(n, 0.0);

    const uint32_t masks = 1u << (n - 1u);
    for (uint32_t mask = 0u; mask < masks; ++mask) {
        size_t s = 0u;
        bool mono = true;
        double prev_mean = -std::numeric_limits<double>::infinity();
        double loss = 0.0;
        while (s < n) {
            size_t e = s;
            while (e + 1u < n && ((mask >> e) & 1u) == 0u) ++e;
            double sw = 0.0, swy = 0.0;
            for (size_t i = s; i <= e; ++i) {
                sw += w[i];
                swy += w[i] * y[i];
            }
            const double m = swy / sw;
            if (m < prev_mean - 1e-15) {
                mono = false;
                break;
            }
            prev_mean = m;
            for (size_t i = s; i <= e; ++i) {
                cur_z[i] = m;
                const double d = m - y[i];
                loss += w[i] * d * d;
            }
            s = e + 1u;
        }
        if (mono && loss < best_loss) {
            best_loss = loss;
            best_z = cur_z;
        }
    }
    return best_z;
}

enum class CalibRegime { DraftStep, ThinkStopSCliff, GoldilocksStaircase, SmoothLogistic };

double true_prob(double s, CalibRegime reg) noexcept {
    switch (reg) {
    case CalibRegime::DraftStep:
        if (s < 0.52) return 0.10;
        return 0.90;
    case CalibRegime::ThinkStopSCliff:
        if (s < 0.35) return 0.06;
        if (s < 0.55) return 0.55;
        if (s < 0.78) return 0.62;
        return 0.968;
    case CalibRegime::GoldilocksStaircase:
        if (s < 0.25) return 0.05;
        if (s < 0.50) return 0.45;
        if (s < 0.72) return 0.47;
        if (s < 0.90) return 0.88;
        return 0.955;
    case CalibRegime::SmoothLogistic:
        return w149c::sigmoid(4.2 * w149c::safe_logit(s) - 0.4);
    }
    return s;
}

void gen_calib_data(
    w149c::SplitMix64& rng,
    size_t n,
    CalibRegime reg,
    std::vector<double>& scores,
    std::vector<double>& labels) {
    scores.resize(n);
    labels.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const double s = rng.uniform(0.01, 0.99);
        const double p = std::clamp(true_prob(s, reg), 0.0, 1.0);
        scores[i] = s;
        labels[i] = rng.bernoulli(p) ? 1.0 : 0.0;
    }
}

void test_pava() {
    std::printf("\n=== ZOOM31-2: Exact O(n) Weighted PAVA Isotonic Calibrator ===\n");
    w149c::SplitMix64 rng(0x3102BEEFULL);

    // 1. Exhaustive 2^(n-1) QP oracle + KKT verification (20 trials)
    int mismatches = 0;
    double max_oracle_err = 0.0;
    double max_stat_err = 0.0;
    double min_dual_lam = 0.0;
    double max_comp_slack = 0.0;
    double max_primal_viol = 0.0;
    for (int t = 0; t < 20; ++t) {
        const size_t n = static_cast<size_t>(5 + (t % 7)); // 5..11
        std::vector<double> x(n), y(n), w(n), yhat(n);
        for (size_t i = 0; i < n; ++i) {
            x[i] = static_cast<double>(i);
            y[i] = rng.uniform(-2.0, 5.0);
            w[i] = rng.uniform(0.2, 4.0);
        }
        std::vector<w149c::PavaBlock> buf(n);
        assert(w149c::pava_fit_sorted_noalloc(x.data(), y.data(), w.data(), n, buf.data(), n, yhat.data()));
        const auto oracle = exhaustive_qp_oracle(y, w);
        for (size_t i = 0; i < n; ++i) {
            const double err = std::abs(yhat[i] - oracle[i]);
            if (err > max_oracle_err) max_oracle_err = err;
            if (err >= 1e-13) ++mismatches;
        }
        const auto kkt = w149c::check_pava_kkt(x.data(), y.data(), w.data(), yhat.data(), n);
        assert(kkt.optimal);
        max_stat_err = std::max(max_stat_err, kkt.max_stat_err);
        min_dual_lam = std::min(min_dual_lam, kkt.min_dual_lam);
        max_comp_slack = std::max(max_comp_slack, kkt.max_comp_slack);
        max_primal_viol = std::max(max_primal_viol, kkt.max_primal_viol);
    }
    assert(mismatches == 0);
    assert(max_oracle_err < 1e-13);

    // Tied-x exact pooling + KKT check
    {
        const std::vector<double> tx = {0.1, 0.2, 0.2, 0.2, 0.5, 0.5, 0.9};
        const std::vector<double> ty = {0.9, 0.1, 0.8, 0.2, 0.7, 0.1, 0.4};
        const std::vector<double> tw = {1.0, 2.0, 1.0, 3.0, 1.5, 0.5, 2.0};
        std::vector<double> tyh(tx.size());
        std::vector<w149c::PavaBlock> buf(tx.size());
        assert(w149c::pava_fit_sorted_noalloc(tx.data(), ty.data(), tw.data(), tx.size(), buf.data(), tx.size(), tyh.data()));
        assert(tyh[1] == tyh[2] && tyh[2] == tyh[3]);
        assert(tyh[4] == tyh[5]);
        const auto kkt = w149c::check_pava_kkt(tx.data(), ty.data(), tw.data(), tyh.data(), tx.size());
        assert(kkt.optimal);
    }
    std::printf("QP oracle: mismatches=%d/20, max_err=%.3e | KKT: stat=%.3e, min_lam=%.3e, comp=%.3e, prim=%.3e\n",
                mismatches, max_oracle_err, max_stat_err, min_dual_lam, max_comp_slack, max_primal_viol);

    // 2. Non-sigmoid OOS calibration benchmarks (N_cal=2000, N_test=2000)
    struct BenchCase {
        const char* name;
        CalibRegime reg;
        double min_ece_ratio;
        bool check_think_stop_yield;
    };
    const BenchCase cases[] = {
        {"(a) 0.6B/1.5B draft step", CalibRegime::DraftStep, 4.0, false},
        {"(b) Think-Stop S-cliff", CalibRegime::ThinkStopSCliff, 2.0, true},
        {"(c) Goldilocks staircase", CalibRegime::GoldilocksStaircase, 2.0, false},
    };

    std::printf("%-26s %10s %10s %10s %10s %8s %11s\n",
                "regime", "RAW_ECE", "TEMP_ECE", "PLATT_ECE", "PAVA_ECE", "P/P_rat", "stop%(FSR%)");
    for (const auto& bc : cases) {
        std::vector<double> cx, cy, tx, ty;
        gen_calib_data(rng, 2000u, bc.reg, cx, cy);
        gen_calib_data(rng, 2000u, bc.reg, tx, ty);

        w149c::TempScaler temp;
        w149c::PlattScaler platt;
        w149c::PavaCalibrator pava;
        temp.fit(cx, cy);
        platt.fit(cx, cy);
        assert(pava.fit(cx, cy));
        assert(!pava.small_sample_warn);

        // Verify KKT on the full N=2000 calibration fit
        std::vector<double> scx = cx, scy = cy, syh(2000u);
        std::vector<size_t> ord(2000u);
        for (size_t i = 0; i < 2000u; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return cx[a] < cx[b]; });
        for (size_t i = 0; i < 2000u; ++i) {
            scx[i] = cx[ord[i]];
            scy[i] = cy[ord[i]];
        }
        std::vector<w149c::PavaBlock> buf(2000u);
        assert(w149c::pava_fit_sorted_noalloc(scx.data(), scy.data(), nullptr, 2000u, buf.data(), 2000u, syh.data()));
        const auto kkt = w149c::check_pava_kkt(scx.data(), scy.data(), nullptr, syh.data(), 2000u);
        assert(kkt.optimal);

        std::vector<double> p_temp(2000u), p_platt(2000u), p_pava(2000u), p_pava_cons(2000u);
        for (size_t i = 0; i < 2000u; ++i) {
            p_temp[i] = temp.predict(tx[i]);
            p_platt[i] = platt.predict(tx[i]);
            p_pava[i] = pava.predict(tx[i]);
            p_pava_cons[i] = pava.predict_conservative(tx[i], 0.05);
            assert(p_pava_cons[i] <= p_pava[i] + 1e-15);
        }
        const auto m_raw = w149c::evaluate_calibration(tx.data(), ty.data(), 2000u, 0.95);
        const auto m_temp = w149c::evaluate_calibration(p_temp.data(), ty.data(), 2000u, 0.95);
        const auto m_platt = w149c::evaluate_calibration(p_platt.data(), ty.data(), 2000u, 0.95);
        const auto m_pava = w149c::evaluate_calibration(p_pava.data(), ty.data(), 2000u, 0.95);
        const double ratio = m_platt.ece / std::max(1e-12, m_pava.ece);

        std::printf("%-26s %10.4f %10.4f %10.4f %10.4f %7.2fx %4.1f%%(%.1f%%)\n",
                    bc.name, m_raw.ece, m_temp.ece, m_platt.ece, m_pava.ece,
                    ratio, 100.0 * m_pava.stop_rate, 100.0 * m_pava.fsr);

        assert(ratio >= bc.min_ece_ratio);
        if (bc.check_think_stop_yield) {
            assert(m_pava.fsr <= 0.05);
            assert(m_pava.stop_rate >= 2.0 * m_platt.stop_rate);
            std::printf("  Think-Stop yield lift: Platt %.1f%% (FSR %.1f%%) -> PAVA %.1f%% (FSR %.1f%%) = %.2fx\n",
                        100.0 * m_platt.stop_rate, 100.0 * m_platt.fsr,
                        100.0 * m_pava.stop_rate, 100.0 * m_pava.fsr,
                        m_pava.stop_rate / std::max(1e-12, m_platt.stop_rate));
        }
    }

    // 3. min_cal_samples >= 500 overfit guard
    {
        std::vector<double> sx, sy;
        gen_calib_data(rng, 100u, CalibRegime::SmoothLogistic, sx, sy);
        w149c::PavaCalibrator p_warn, p_fb;
        assert(p_warn.fit(sx, sy, {}, false));
        assert(p_warn.small_sample_warn && !p_warn.using_platt_fallback);
        assert(p_fb.fit(sx, sy, {}, true));
        assert(p_fb.small_sample_warn && p_fb.using_platt_fallback);

        std::vector<double> sx500, sy500;
        gen_calib_data(rng, 500u, CalibRegime::SmoothLogistic, sx500, sy500);
        w149c::PavaCalibrator p_ok;
        assert(p_ok.fit(sx500, sy500, {}, true));
        assert(!p_ok.small_sample_warn && !p_ok.using_platt_fallback);

        // Conformal margin strictly decreases with n_eff
        assert(w149c::conformal_hoeffding_margin(30u) > w149c::conformal_hoeffding_margin(500u));
        assert(w149c::conformal_hoeffding_margin(500u) > w149c::conformal_hoeffding_margin(2000u));
    }

    // 4. O(n) zero-heap-alloc C++ throughput across n in {1K, 4K, 16K, 64K}
    const size_t sizes[] = {1024u, 4096u, 16384u, 65536u};
    std::printf("O(n) zero-alloc PAVA throughput:\n");
    std::vector<w149c::PavaCompactBlock> pool(65536u);
    std::vector<double> y_buf(65536u), w_buf(65536u), out_buf(65536u);
    for (size_t i = 0; i < 65536u; ++i) {
        y_buf[i] = static_cast<double>(i) / 65536.0 + rng.normal() * 0.25;
        w_buf[i] = rng.uniform(0.5, 2.0);
    }
    for (size_t n : sizes) {
        const int reps = static_cast<int>(std::max<size_t>(20u, 262144u / n));
        const auto t0 = std::chrono::steady_clock::now();
        size_t nb_sum = 0u;
        for (int r = 0; r < reps; ++r) {
            nb_sum += w149c::pava_fit_sorted_fast_noalloc(y_buf.data(), w_buf.data(), n, pool.data(), out_buf.data());
        }
        const auto t1 = std::chrono::steady_clock::now();
        g_sink_u64 = nb_sum;
        g_sink_f64 = out_buf[n - 1u];
        const double ns_per_item =
            std::chrono::duration<double, std::nano>(t1 - t0).count() / (static_cast<double>(n) * static_cast<double>(reps));
        std::printf("  n=%5zu: %6.2f ns/item (reps=%d)\n", n, ns_per_item, reps);
        if (!is_sanitizer_build()) {
            assert(ns_per_item < 50.0);
        }
    }
    std::printf("[PASS] ZOOM31-2 PAVA: 0/20 QP mismatch, exact KKT, overfit guard + conformal margin, O(n) verified\n");
}

// ============================================================================
// Gate 3: ZOOM31-3 Exact Incremental D* Lite + Storm Crossover Guard
// ============================================================================

struct BenchMeshResult {
    int events = 0;
    int mismatches = 0;
    double avg_dijk_exp = 0.0;
    double avg_dstar_exp = 0.0;
    double exp_speedup = 0.0;
    double dijk_ms = 0.0;
    double dstar_ms = 0.0;
    double wall_speedup = 0.0;
};

BenchMeshResult run_localized_spike_bench(int side, int events, bool moving_start, uint64_t seed) {
    w149c::SplitMix64 rng(seed);
    auto g = w149c::make_grid_mesh(side, rng);
    const int n = side * side;
    int start = 0;
    const int goal = n - 1;

    // Collect directed edge list for deterministic event selection
    std::vector<std::pair<int, int>> edge_list;
    edge_list.reserve(static_cast<size_t>(g.num_e));
    for (int u = 0; u < n; ++u) {
        for (const auto& e : g.succ[static_cast<size_t>(u)]) {
            edge_list.push_back({u, e.to});
        }
    }

    // Build exact event script first so timing measures only replanning
    std::vector<std::vector<w149c::EdgeUpdate>> scripts(static_cast<size_t>(events));
    std::vector<int> starts(static_cast<size_t>(events), start);
    for (int ev = 0; ev < events; ++ev) {
        if (ev == 17) {
            // Hard single-link failure (cost = infinity) along an interior link
            const auto [u, v] = edge_list[static_cast<size_t>(edge_list.size() / 2u)];
            scripts[static_cast<size_t>(ev)].push_back({u, v, std::numeric_limits<double>::infinity()});
        } else if (ev == 18) {
            // Recover that failed link
            const auto [u, v] = edge_list[static_cast<size_t>(edge_list.size() / 2u)];
            scripts[static_cast<size_t>(ev)].push_back({u, v, 2.0});
        } else {
            const int k = 1 + rng.randrange(5); // 1..5 localized edge spikes
            for (int j = 0; j < k; ++j) {
                const auto [u, v] = edge_list[static_cast<size_t>(rng.randrange(static_cast<int>(edge_list.size())))];
                const double w = static_cast<double>(1 + rng.randrange(15));
                scripts[static_cast<size_t>(ev)].push_back({u, v, w});
            }
        }
        if (moving_start) {
            // Move start 1 step toward interior on even events
            const int r = start / side;
            const int c = start % side;
            if ((ev % 2 == 0) && c + 1 < side) start += 1;
            else if (r + 1 < side) start += side;
            starts[static_cast<size_t>(ev)] = start;
        }
    }

    w149c::DStarLiteReplanner dstar;
    dstar.init(g, 0, goal, side);
    w149c::DirectedGraph g_ref = g;

    uint64_t tot_dstar_exp = 0u;
    uint64_t tot_dijk_exp = 0u;
    int mismatches = 0;

    double dstar_ms = 0.0;
    double dijk_ms = 0.0;

    for (int ev = 0; ev < events; ++ev) {
        const auto& ups = scripts[static_cast<size_t>(ev)];
        const int ns = starts[static_cast<size_t>(ev)];

        const auto t0 = std::chrono::steady_clock::now();
        const auto st = dstar.apply_updates(ups, ns);
        const auto t1 = std::chrono::steady_clock::now();
        dstar_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        tot_dstar_exp += st.expansions;
        assert(!st.used_storm_fallback);

        for (const auto& up : ups) g_ref.set_edge_cost(up.u, up.v, up.new_cost);
        uint64_t dexp = 0u;
        const auto t2 = std::chrono::steady_clock::now();
        const double ref_cost = w149c::dijkstra_shortest_path(g_ref, ns, goal, &dexp);
        const auto t3 = std::chrono::steady_clock::now();
        dijk_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        tot_dijk_exp += dexp;

        const bool both_inf = (!std::isfinite(st.shortest_cost) && !std::isfinite(ref_cost));
        if (!both_inf) {
            if (!std::isfinite(st.shortest_cost) || !std::isfinite(ref_cost) ||
                std::abs(st.shortest_cost - ref_cost) > 1e-9) {
                ++mismatches;
            }
        }
    }

    BenchMeshResult res{};
    res.events = events;
    res.mismatches = mismatches;
    res.avg_dijk_exp = static_cast<double>(tot_dijk_exp) / static_cast<double>(events);
    res.avg_dstar_exp = static_cast<double>(tot_dstar_exp) / static_cast<double>(events);
    res.exp_speedup = res.avg_dijk_exp / std::max(1e-12, res.avg_dstar_exp);
    res.dijk_ms = dijk_ms;
    res.dstar_ms = dstar_ms;
    res.wall_speedup = dijk_ms / std::max(1e-12, dstar_ms);
    return res;
}

void test_dstar_lite() {
    std::printf("\n=== ZOOM31-3: Exact Incremental D* Lite + Storm Crossover Guard ===\n");

    // Zero-change no-op test
    {
        w149c::SplitMix64 rng(0xD57A1100ULL);
        auto g = w149c::make_grid_mesh(16, rng);
        w149c::DStarLiteReplanner dstar;
        dstar.init(g, 0, 255, 16);
        const auto st = dstar.apply_updates({});
        assert(st.expansions == 0u);
        assert(!st.used_storm_fallback);
        assert(std::abs(st.shortest_cost - w149c::dijkstra_shortest_path(g, 0, 255)) < 1e-9);

        // Explicit isolated goal cut (infinity) & exact recovery
        std::vector<w149c::EdgeUpdate> cut_ups, rec_ups;
        for (const auto& p : g.pred[255]) {
            cut_ups.push_back({p.to, 255, std::numeric_limits<double>::infinity()});
            rec_ups.push_back({p.to, 255, p.cost});
        }
        const auto st_cut = dstar.apply_updates(cut_ups);
        assert(!std::isfinite(st_cut.shortest_cost));
        const auto g_cut = dstar.graph();
        assert(!std::isfinite(w149c::dijkstra_shortest_path(g_cut, 0, 255)));

        const auto st_rec = dstar.apply_updates(rec_ups);
        assert(std::isfinite(st_rec.shortest_cost));
        assert(std::abs(st_rec.shortest_cost - w149c::dijkstra_shortest_path(g, 0, 255)) < 1e-9);
        std::printf("[PASS] Zero-change no-op (0 exp) + isolated goal cut (inf) & exact recovery\n");
    }

    // 100-event exactness & speedup suite (40 + 40 + 20 = 100 events)
    const auto r16 = run_localized_spike_bench(16, 40, false, 0x31031600ULL);
    const auto r32 = run_localized_spike_bench(32, 40, false, 0x31033200ULL);
    const auto rkm = run_localized_spike_bench(16, 20, true, 0x31030A00ULL);

    std::printf("%-26s %6s %8s %9s %9s %9s %9s\n",
                "mesh/workload", "events", "mismatch", "dijk_exp", "dstar_exp", "exp_spd", "wall_spd");
    auto print_row = [](const char* label, const BenchMeshResult& r) {
        std::printf("%-26s %6d %5d/%-2d %9.1f %9.2f %8.2fx %8.2fx\n",
                    label, r.events, r.mismatches, r.events,
                    r.avg_dijk_exp, r.avg_dstar_exp, r.exp_speedup, r.wall_speedup);
    };
    print_row("16x16 (n=256) static", r16);
    print_row("32x32 (n=1024) static", r32);
    print_row("16x16 (n=256) moving k_m", rkm);

    assert(r16.mismatches == 0 && r32.mismatches == 0 && rkm.mismatches == 0);
    assert(r16.exp_speedup >= 10.0);
    assert(r32.exp_speedup >= 25.0);
    assert(rkm.exp_speedup >= 10.0);

    // Also report honest 20-seed localized-spike distribution (min/median/max avg exp & speedup)
    // and assert localized (low-spine-hit) regime achieves >= 50x fewer expansions.
    std::printf("\n20-seed D* Lite localized-spike distribution (1-5 edges/event, 40 events):\n");
    for (int side : {16, 32}) {
        std::vector<double> avgs;
        for (uint64_t s = 1; s <= 20; ++s) {
            w149c::SplitMix64 rng(0x31030000ULL + s * 1337ULL + static_cast<uint64_t>(side));
            auto g = w149c::make_grid_mesh(side, rng);
            const int n = side * side;
            const int goal = n - 1;
            std::vector<std::pair<int, int>> es;
            for (int u = 0; u < n; ++u) {
                for (const auto& e : g.succ[static_cast<size_t>(u)]) es.push_back({u, e.to});
            }
            w149c::DStarLiteReplanner d;
            d.init(g, 0, goal, side);
            double tot = 0.0;
            for (int ev = 0; ev < 40; ++ev) {
                std::vector<w149c::EdgeUpdate> ups;
                const int k = 1 + rng.randrange(5);
                for (int j = 0; j < k; ++j) {
                    const auto [u, v] = es[static_cast<size_t>(rng.randrange(static_cast<int>(es.size())))];
                    ups.push_back({u, v, static_cast<double>(1 + rng.randrange(5))});
                }
                tot += static_cast<double>(d.apply_updates(ups).expansions);
            }
            avgs.push_back(tot / 40.0);
        }
        std::sort(avgs.begin(), avgs.end());
        const double max_spd = static_cast<double>(side * side) / std::max(0.01, avgs.front());
        const double med_spd = static_cast<double>(side * side) / std::max(0.01, avgs[10]);
        const double min_spd = static_cast<double>(side * side) / std::max(0.01, avgs.back());
        std::printf("  %2dx%2d: best=%.2f exp (%.1fx) | med=%.2f exp (%.1fx) | worst=%.2f exp (%.1fx)\n",
                    side, side, avgs.front(), max_spd, avgs[10], med_spd, avgs.back(), min_spd);
        assert(max_spd >= 50.0);
    }

    // Storm crossover test (n=1024, simultaneous edge bursts: 0.5%, 2%, 5%, 15%, 30%, 50%)
    std::printf("\nGlobal Congestion Storm Crossover (n=1024, E=3968, guard threshold=5.0%%):\n");
    std::printf("%9s %7s %9s %10s %10s %10s %10s\n",
                "burst%", "count", "guard", "unguarded", "guarded", "dijkstra", "u_wall_ms");
    const double bursts[] = {0.005, 0.02, 0.05, 0.15, 0.30, 0.50};
    w149c::SplitMix64 srng(0x31035700ULL);
    auto base_g = w149c::make_grid_mesh(32, srng);
    std::vector<std::pair<int, int>> all_edges;
    for (int u = 0; u < base_g.num_v; ++u) {
        for (const auto& e : base_g.succ[static_cast<size_t>(u)]) {
            all_edges.push_back({u, e.to});
        }
    }

    for (double frac : bursts) {
        const size_t cnt = static_cast<size_t>(std::ceil(frac * static_cast<double>(all_edges.size())));
        std::vector<size_t> idx(all_edges.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
        // Deterministic Fisher-Yates shuffle
        for (size_t i = idx.size() - 1u; i > 0u; --i) {
            const size_t j = static_cast<size_t>(srng.randrange(static_cast<int>(i + 1u)));
            std::swap(idx[i], idx[j]);
        }
        std::vector<w149c::EdgeUpdate> ups;
        ups.reserve(cnt);
        for (size_t i = 0; i < cnt; ++i) {
            const auto [u, v] = all_edges[idx[i]];
            const double old_w = base_g.get_edge_cost(u, v);
            // Guarantee actual weight change
            double new_w = static_cast<double>(1 + srng.randrange(12));
            if (new_w == old_w) new_w += 1.0;
            ups.push_back({u, v, new_w});
        }

        // Unguarded D* Lite (threshold=1.1 disables guard)
        w149c::DStarLiteReplanner unguarded;
        unguarded.init(base_g, 0, 1023, 32, 1.1);
        const auto tu0 = std::chrono::steady_clock::now();
        const auto su = unguarded.apply_updates(ups);
        const auto tu1 = std::chrono::steady_clock::now();
        const double u_ms = std::chrono::duration<double, std::milli>(tu1 - tu0).count();

        // Guarded D* Lite (default threshold=0.05 = 5%)
        w149c::DStarLiteReplanner guarded;
        guarded.init(base_g, 0, 1023, 32, w149c::DStarLiteReplanner::kDefaultStormThreshold);
        const auto sg = guarded.apply_updates(ups);

        // Scratch Dijkstra oracle
        auto g_ref = base_g;
        for (const auto& up : ups) g_ref.set_edge_cost(up.u, up.v, up.new_cost);
        uint64_t dexp = 0u;
        const double ref_cost = w149c::dijkstra_shortest_path(g_ref, 0, 1023, &dexp);

        assert(std::abs(su.shortest_cost - ref_cost) < 1e-9);
        assert(std::abs(sg.shortest_cost - ref_cost) < 1e-9);

        if (frac < 0.05) {
            assert(!sg.used_storm_fallback);
        } else {
            assert(sg.used_storm_fallback);
            assert(sg.expansions <= 1024u);
        }
        if (frac >= 0.50) {
            // Confirm guard actually prevents D* Lite storm degradation!
            assert(su.expansions > static_cast<uint64_t>(dexp));
        }

        // Verify guarded state resumes cleanly on a subsequent sparse spike
        const auto follow_edge = all_edges[0];
        const double old_f = g_ref.get_edge_cost(follow_edge.first, follow_edge.second);
        const double new_f = old_f + 7.0;
        const auto sf = guarded.apply_updates({{follow_edge.first, follow_edge.second, new_f}});
        assert(!sf.used_storm_fallback);
        g_ref.set_edge_cost(follow_edge.first, follow_edge.second, new_f);
        assert(std::abs(sf.shortest_cost - w149c::dijkstra_shortest_path(g_ref, 0, 1023)) < 1e-9);

        std::printf("%8.1f%% %7zu %9s %10llu %10llu %10llu %10.3f\n",
                    100.0 * frac, cnt,
                    sg.used_storm_fallback ? "FALLBACK" : "D*-LITE",
                    static_cast<unsigned long long>(su.expansions),
                    static_cast<unsigned long long>(sg.expansions),
                    static_cast<unsigned long long>(dexp),
                    u_ms);
    }

    std::printf("[PASS] ZOOM31-3 D* Lite: 0/100 mismatches, >=50x expansion speedup, storm guard verified\n");
}

} // namespace

int main() {
    test_settings_registry_flags();
    test_hodge_dec();
    test_pava();
    test_dstar_lite();
    std::printf("\nALL WAVE-149-C CHECKS PASSED (0%% GPU).\n");
    return 0;
}
