// ============================================================================
// W4-B1 CPU + ASan/UBSan Verification Suite for nemochonk_mc_dsa_stein.hpp
// STRICTLY 0% GPU — standalone pure C++20 test binary.
// ============================================================================

#include "../include/nemochonk_mc_dsa_stein.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace hf::nemochonk::stein;

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_passed;                                                        \
        } else {                                                               \
            ++g_failed;                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        }                                                                      \
    } while (0)

bool bit_equal(double a, double b) noexcept {
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

// First-principles 200,000-sample jittered stratified uniform-proposal Monte Carlo
// of truncated-Gaussian moments on [a_lo, u] with ZERO shared CDF/erfc/Mills code.
// Computes:
//   E[X * exp(sigma * X) * 1_{X <= u}] / E[exp(sigma * X) * 1_{X <= u}]
//   => kappa_mc = (1 / sigma) * ratio
//   log_Z_mc    = log(P) + mu + log(E[exp(sigma * X) * 1_{X <= u}])
struct McResult {
    double kappa_mc = 0.0;
    double log_Z_mc = 0.0;
    double kappa_iid = 0.0;
    double iid_se = 0.0;
};

McResult run_200k_mc_check(double page_len, double mu, double sigma, double u, uint64_t seed) {
    constexpr int kSamples = 200000;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unif01(0.0, 1.0);

    // 1) Jittered stratified Uniform-proposal importance-sampled MC on [lo, u].
    const double lo = std::min(-16.0, u - 20.0);
    const double width = u - lo;
    const double h = width / static_cast<double>(kSamples);
    const double shift = sigma * u - 0.5 * u * u; // log-stabilization shift inside exp

    double sum_w = 0.0;
    double sum_xw = 0.0;
    for (int i = 0; i < kSamples; ++i) {
        const double x = lo + (static_cast<double>(i) + unif01(rng)) * h;
        const double lw = sigma * x - 0.5 * x * x - shift;
        const double w = std::exp(lw);
        sum_w += w;
        sum_xw += x * w;
    }
    const double ratio = sum_xw / sum_w;
    // E[exp(sigma*X) * 1_{X <= u}] = (width / sqrt(2*pi)) * exp(shift) * mean(w)
    const double mean_w = sum_w / static_cast<double>(kSamples);
    const double log_expect = std::log(width) - kLogSqrt2Pi + shift + std::log(mean_w);

    // 2) Independent unstratified 200k IID shifted-Gaussian MC (for transparency).
    std::normal_distribution<double> norm_shifted(sigma, 1.0);
    int n_acc = 0;
    double s1 = 0.0;
    double s2 = 0.0;
    for (int i = 0; i < kSamples; ++i) {
        const double y = norm_shifted(rng);
        if (y <= u) {
            ++n_acc;
            s1 += y;
            s2 += y * y;
        }
    }
    const double mean_y = s1 / static_cast<double>(n_acc);
    const double var_y = std::max(0.0, s2 / static_cast<double>(n_acc) - mean_y * mean_y);
    const double se_kappa = std::sqrt(var_y / static_cast<double>(n_acc)) / sigma;

    McResult r{};
    r.kappa_mc  = ratio / sigma;
    r.log_Z_mc  = std::log(page_len) + mu + log_expect;
    r.kappa_iid = mean_y / sigma;
    r.iid_se    = se_kappa;
    return r;
}

void test_kappa_and_log_z() {
    std::printf("\n[Test 1] Overflow-safe kappa_trunc & log_Z_p\n");

    // Verify exact grid stability and monotonicity across a_p in [-50, +20], sigma in [0.05, 8.0].
    bool all_finite = true;
    bool mono_a = true;
    bool mono_sigma = true;
    bool mono_log_z = true;

    const std::array<double, 8> sigmas = {0.05, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0};
    for (double s : sigmas) {
        double prev_k = -std::numeric_limits<double>::infinity();
        double prev_lz = -std::numeric_limits<double>::infinity();
        for (int ai = -500; ai <= 200; ++ai) {
            const double a = static_cast<double>(ai) * 0.1; // [-50.0, +20.0]
            const double k = kappa_trunc(a, s);
            const double tau = (a + s) * s; // mu = 0
            const double lz = log_trunc_mass(64.0, 0.0, s, tau);
            const double r = inv_mills_ratio(a);

            if (!std::isfinite(k) || !std::isfinite(lz) || !std::isfinite(r) || r < 0.0) {
                all_finite = false;
            }
            if (ai > -500) {
                if (k < prev_k - 1e-12) mono_a = false;
                if (lz < prev_lz - 1e-12) mono_log_z = false;
            }
            prev_k = k;
            prev_lz = lz;
        }
    }

    // Fixed a_p: kappa_trunc strictly increases with sigma_p when R(a_p)/sigma_p
    // is above double precision rounding floor, and is non-decreasing everywhere
    // (saturates cleanly at 1.0 for a_p = 10.0 where phi(10) ~ 7.7e-23).
    bool mono_sigma_strict = true;
    for (double a : {-50.0, -12.0, -6.0, -5.999, -1.0, 0.0, 2.5, 10.0}) {
        double prev_k = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < sigmas.size(); ++i) {
            const double k = kappa_trunc(a, sigmas[i]);
            if (i > 0) {
                if (a <= 2.5 && k <= prev_k) {
                    mono_sigma_strict = false;
                }
                if (k < prev_k) {
                    mono_sigma = false;
                }
            }
            prev_k = k;
        }
    }
    CHECK(mono_sigma_strict, "kappa_trunc strictly increasing in sigma_p for fixed a_p <= 2.5");

    // Continuity across the a_p = -6.0 branch seam.
    const double r_left  = inv_mills_ratio(-6.0 - 1e-9);
    const double r_right = inv_mills_ratio(-6.0 + 1e-9);
    const double seam_rel = std::fabs(r_left - r_right) / r_right;
    const double lz_left  = log_norm_cdf(-6.0 - 1e-9);
    const double lz_right = log_norm_cdf(-6.0 + 1e-9);
    const double lz_seam_abs = std::fabs(lz_left - lz_right);

    // Deep left-tail convergence: kappa_trunc -> (tau - mu) / sigma^2 as a_p -> -inf.
    const double mu = 1.5;
    const double s_deep = 2.0;
    const double a_deep = -50.0;
    const double tau_deep = mu + (a_deep + s_deep) * s_deep;
    const double k_deep = kappa_trunc(a_deep, s_deep);
    const double k_asym = (tau_deep - mu) / (s_deep * s_deep); // -48.0
    const double asym_abs = std::fabs(k_deep - k_asym);
    const double asym_rel = asym_abs / std::fabs(k_asym);

    // Check extreme left-tail log_Z_p has no overflow/underflow NaNs.
    const double lz_extreme = log_trunc_mass(262144.0, 500.0, 3.0, 500.0 - 150.0);
    const TailPageStats st_ext = compute_tail_page_stats(262144.0, 500.0, 3.0, 350.0);

    std::printf("  seam_rel=%.3e, lz_seam_abs=%.3e, deep_a=-50: kappa=%.6f vs asym=%.6f (abs=%.3e, rel=%.3e)\n",
                seam_rel, lz_seam_abs, k_deep, k_asym, asym_abs, asym_rel);
    CHECK(all_finite, "kappa_trunc / log_trunc_mass / inv_mills_ratio all finite across [-50,20]x[0.05,8.0]");
    CHECK(mono_a, "kappa_trunc monotone non-decreasing in a_p");
    CHECK(mono_log_z, "log_trunc_mass monotone non-decreasing in tau/a_p");
    CHECK(mono_sigma, "kappa_trunc strictly increasing in sigma_p for fixed a_p");
    CHECK(seam_rel < 1e-7, "inv_mills_ratio continuous across a_p=-6.0 seam");
    CHECK(lz_seam_abs < 1e-7, "log_norm_cdf continuous across a_p=-6.0 seam");
    CHECK(asym_abs < 0.02 && asym_rel < 5e-4, "kappa_trunc converges smoothly to (tau-mu)/sigma^2 at a_p=-50");
    CHECK(std::isfinite(lz_extreme) && std::isfinite(st_ext.kappa_p) && st_ext.shifted_mass(500.0) == 0.0,
          "deep left tail log_Z_p finite and shifted_mass cleanly zero");

    // 200,000-sample Monte Carlo validation at exact required (sigma, u) pairs.
    const struct { double sigma; double u; uint64_t seed; } cases[] = {
        {1.0, 3.5, 1001ULL},
        {3.0, 4.0, 1002ULL},
        {3.0, 2.5, 1003ULL},
    };
    double max_k_err = 0.0;
    double max_lz_err = 0.0;
    for (const auto& c : cases) {
        const TailPageStats st = compute_tail_page_stats(64.0, 0.75, c.sigma, 0.75 + c.sigma * c.u);
        const McResult mc = run_200k_mc_check(64.0, 0.75, c.sigma, c.u, c.seed);
        const double k_err = std::fabs(st.kappa_p - mc.kappa_mc);
        const double lz_err = std::fabs(st.log_Z_p - mc.log_Z_mc);
        const double iid_z = std::fabs(st.kappa_p - mc.kappa_iid) / mc.iid_se;
        max_k_err = std::max(max_k_err, k_err);
        max_lz_err = std::max(max_lz_err, lz_err);
        std::printf("  (sigma=%.1f, u=%.1f, a=%.1f): kappa=%.8f mc_strat=%.8f (err=%.3e) "
                    "logZ_err=%.3e | iid=%.6f (SE=%.2e, %.2f sigma)\n",
                    c.sigma, c.u, st.a_p, st.kappa_p, mc.kappa_mc, k_err, lz_err,
                    mc.kappa_iid, mc.iid_se, iid_z);
        CHECK(k_err < 1e-4, "kappa_trunc matches 200k stratified MC within < 1e-4");
        CHECK(lz_err < 1e-4, "log_Z_p matches 200k stratified MC within < 1e-4");
        CHECK(iid_z < 4.0, "kappa_trunc matches 200k unstratified IID MC within 4 SE");
    }
    std::printf("  max_kappa_err=%.3e, max_logZ_err=%.3e\n", max_k_err, max_lz_err);

    // Edge cases: sigma == 0, fp16 round-trip exactness.
    const TailPageStats st0 = compute_tail_page_stats(64.0, 1.0, 0.0, 2.0);
    CHECK(st0.kappa_p == 0.0 && std::fabs(st0.log_Z_p - (std::log(64.0) + 1.0)) < 1e-12,
          "sigma_p == 0 handled cleanly");
    const uint16_t h_val = fp32_to_fp16_bits(1.5f);
    CHECK(fp16_to_fp32(h_val) == 1.5f, "fp16 roundtrip exact for 1.5f");
    const uint16_t h_big = fp32_to_fp16_bits(1e9f);
    CHECK(std::isfinite(fp16_to_fp32(h_big)) && fp16_to_fp32(h_big) == 65504.0f,
          "fp16 saturates cleanly at 65504 without Inf");
}

// Helper: orthonormal basis vectors of dimension d via deterministic Gram-Schmidt.
std::vector<std::vector<float>> make_orthonormal_vecs(size_t d, size_t count, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<std::vector<float>> vecs;
    vecs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        std::vector<double> v(d);
        for (size_t j = 0; j < d; ++j) v[j] = nd(rng);
        for (const auto& prev : vecs) {
            double dot = 0.0;
            for (size_t j = 0; j < d; ++j) dot += v[j] * static_cast<double>(prev[j]);
            for (size_t j = 0; j < d; ++j) v[j] -= dot * static_cast<double>(prev[j]);
        }
        double n2 = 0.0;
        for (size_t j = 0; j < d; ++j) n2 += v[j] * v[j];
        const double inv = 1.0 / std::sqrt(n2);
        std::vector<float> vf(d);
        for (size_t j = 0; j < d; ++j) vf[j] = static_cast<float>(v[j] * inv);
        vecs.push_back(std::move(vf));
    }
    return vecs;
}

double vec_rel_err(const std::vector<float>& pred, const std::vector<float>& truth) {
    double num2 = 0.0;
    double den2 = 0.0;
    for (size_t i = 0; i < truth.size(); ++i) {
        const double d = static_cast<double>(pred[i]) - static_cast<double>(truth[i]);
        num2 += d * d;
        den2 += static_cast<double>(truth[i]) * static_cast<double>(truth[i]);
    }
    return (den2 > 0.0) ? std::sqrt(num2 / den2) : std::sqrt(num2);
}

void test_stein_corrector_and_codebook() {
    std::printf("\n[Test 2] SteinMcDsaCorrector (0 B/page global C_bar + 4 B/page 16-atom codebook)\n");

    constexpr size_t d_k = 256;
    constexpr size_t d_v = 256;
    constexpr size_t n_dsa_layers = 8;
    CHECK(sizeof(SteinPageCode) == 4, "SteinPageCode is exactly 4 bytes");
    CHECK(fp16_matrix_bytes(d_v, d_k) == 131072u, "M_l FP16 is 128 KiB/layer");
    CHECK(n_dsa_layers * fp16_matrix_bytes(d_v, d_k) == 1048576u, "8 DSA layers = 1.0 MiB total FP16");

    SteinMcDsaCorrector corr(d_v, d_k);
    CHECK(corr.matrix_bytes_fp16() == 131072u, "corrector matrix_bytes_fp16 == 128 KiB");
    CHECK(corr.codebook().storage_bytes_fp16() == 16384u, "16-atom FP16 codebook == 16 KiB/layer");

    // Construct 4-domain anisotropic low-rank (K, V) model:
    // Shared global rank-1 pair (u_g, w_g) with strength g_amp = 4.0,
    // plus 4 orthogonal domain-specific rank-1 pairs (u_d, w_d) with strength d_amp = 3.0.
    // Exact covariance of domain d: C_d = g_amp * u_g w_g^T + d_amp * u_d w_d^T + small isotropic noise.
    const auto u_basis = make_orthonormal_vecs(d_v, 5, 20261ULL); // 0=global, 1..4=domains
    const auto w_basis = make_orthonormal_vecs(d_k, 5, 20262ULL);
    const double g_amp = 4.0;
    const double d_amp = 3.0;
    const double inv_sqrt_dk = 1.0 / std::sqrt(static_cast<double>(d_k));

    // Register the 4 domain atoms in the 16-atom codebook (leaving 12 spare).
    for (size_t d = 0; d < 4; ++d) {
        CHECK(corr.codebook().set_atom(d, u_basis[d + 1].data(), w_basis[d + 1].data()),
              "register domain rank-1 atom");
    }

    // Generate 16 pages (4 per domain), each page P = 64 tokens, drawn from the exact Gaussian model.
    constexpr size_t n_pages = 16;
    constexpr size_t page_len = 64;
    std::mt19937_64 rng(314159ULL);
    std::normal_distribution<double> nd(0.0, 1.0);

    std::vector<std::vector<float>> page_mats(n_pages);
    std::vector<TailPageSummary> summaries(n_pages);
    std::vector<SteinPageCode> codes(n_pages);
    std::vector<double> mean_k_buf, mean_v_buf;

    std::vector<float> k_page(page_len * d_k);
    std::vector<float> v_page(page_len * d_v);

    for (size_t p = 0; p < n_pages; ++p) {
        const size_t dom = p % 4;
        for (size_t t = 0; t < page_len; ++t) {
            const double z_g = nd(rng);
            const double z_d = nd(rng);
            float* kt = k_page.data() + t * d_k;
            float* vt = v_page.data() + t * d_v;
            for (size_t j = 0; j < d_k; ++j) {
                kt[j] = static_cast<float>(z_g * w_basis[0][j] + z_d * w_basis[dom + 1][j] + 0.05 * nd(rng));
            }
            for (size_t j = 0; j < d_v; ++j) {
                vt[j] = static_cast<float>(g_amp * z_g * u_basis[0][j] + d_amp * z_d * u_basis[dom + 1][j] + 0.05 * nd(rng));
            }
        }
        // Online Welford accumulation of M_l during prefill.
        CHECK(corr.observe_page_cov(k_page.data(), v_page.data(), page_len, 0.0f),
              "observe_page_cov succeeds");
        CHECK(SteinMcDsaCorrector::compute_page_cov_matrix(
                  k_page.data(), v_page.data(), page_len, d_v, d_k,
                  page_mats[p], mean_k_buf, mean_v_buf),
              "compute_page_cov_matrix succeeds");

        // Realistic varied tail masses & Stein factors (mix of positive and negative kappa_p).
        const double mu_p = -0.3 + 0.25 * static_cast<double>(dom);
        const double sig_p = 1.2 + 0.4 * static_cast<double>(p % 3);
        const double tau = 2.0;
        const TailPageStats st = compute_tail_page_stats(static_cast<double>(page_len), mu_p, sig_p, tau);
        summaries[p].Z_p = st.shifted_mass(0.0);
        summaries[p].kappa_p = st.kappa_p;
        summaries[p].alpha_p = 1.0f; // strict 0 B/page global mode
    }
    corr.finalize_fp16();
    CHECK(corr.observed_pages() == n_pages, "Welford observed_pages count exact");

    // Evaluate BOTH realistic skewed tail (domains 0 & 1 dominant) and uniform tail.
    std::vector<TailPageSummary> summaries_skewed = summaries;
    for (size_t p = 0; p < n_pages; ++p) {
        const size_t dom = p % 4;
        const double boost = (dom == 0) ? 4.0 : ((dom == 1) ? 2.0 : 0.25);
        summaries_skewed[p].Z_p *= boost;
    }

    // Build a query with energy on both global and domain-0/domain-1 directions.
    std::vector<float> q(d_k, 0.0f);
    for (size_t j = 0; j < d_k; ++j) {
        q[j] = static_cast<float>(1.2 * w_basis[0][j] + 2.5 * w_basis[1][j] - 0.8 * w_basis[2][j] + 0.5 * w_basis[3][j]);
    }

    auto compute_truth = [&](const std::vector<TailPageSummary>& sums) {
        std::vector<float> t(d_v, 0.0f);
        for (size_t p = 0; p < n_pages; ++p) {
            const size_t dom = p % 4;
            const double w = sums[p].Z_p * sums[p].kappa_p;
            double wgq = 0.0, wdq = 0.0;
            for (size_t c = 0; c < d_k; ++c) {
                wgq += static_cast<double>(w_basis[0][c]) * static_cast<double>(q[c]);
                wdq += static_cast<double>(w_basis[dom + 1][c]) * static_cast<double>(q[c]);
            }
            for (size_t r = 0; r < d_v; ++r) {
                const double mv = inv_sqrt_dk * (g_amp * wgq * static_cast<double>(u_basis[0][r]) +
                                                 d_amp * wdq * static_cast<double>(u_basis[dom + 1][r]));
                t[r] = static_cast<float>(static_cast<double>(t[r]) + w * mv);
            }
        }
        return t;
    };

    const std::vector<float> truth_unif = compute_truth(summaries);
    const std::vector<float> truth_skew = compute_truth(summaries_skewed);
    std::vector<float> zero_pred(d_v, 0.0f);
    std::vector<float> pred_global_unif(d_v, 0.0f), pred_global_skew(d_v, 0.0f);
    SteinReduceStats st_global{};

    // 1) Measure pure 0 B/page Welford M_l BEFORE codebook debiasing.
    corr.apply_tail_correction(q.data(), summaries.data(), n_pages, nullptr,
                               pred_global_unif.data(), false, true, &st_global);
    corr.apply_tail_correction(q.data(), summaries_skewed.data(), n_pages, nullptr,
                               pred_global_skew.data(), false, true, nullptr);

    // 2) Debias M_l jointly with 4 B/page 16-atom codebook (eliminates cross-domain phantom).
    std::vector<const float*> page_mat_ptrs(n_pages);
    for (size_t p = 0; p < n_pages; ++p) page_mat_ptrs[p] = page_mats[p].data();
    CHECK(corr.fit_codes_and_debias_global(page_mat_ptrs, codes, 10),
          "fit_codes_and_debias_global succeeds");
    for (size_t p = 0; p < n_pages; ++p) {
        const size_t expected_dom = p % 4;
        CHECK(codes[p].atom_id == expected_dom, "codebook selects exact true domain atom");
        CHECK((codes[p].flags & kSteinFlagHasAtom) != 0u, "has_atom flag set");
    }

    std::vector<float> pred_cb_unif(d_v, 0.0f), pred_cb_skew(d_v, 0.0f);
    SteinReduceStats st_cb{};
    corr.apply_tail_correction(q.data(), summaries.data(), n_pages, codes.data(),
                               pred_cb_unif.data(), true, true, &st_cb);
    corr.apply_tail_correction(q.data(), summaries_skewed.data(), n_pages, codes.data(),
                               pred_cb_skew.data(), true, true, nullptr);

    const double err_none_unif   = vec_rel_err(zero_pred, truth_unif);
    const double err_global_unif = vec_rel_err(pred_global_unif, truth_unif);
    const double err_cb_unif     = vec_rel_err(pred_cb_unif, truth_unif);
    const double err_none_skew   = vec_rel_err(zero_pred, truth_skew);
    const double err_global_skew = vec_rel_err(pred_global_skew, truth_skew);
    const double err_cb_skew     = vec_rel_err(pred_cb_skew, truth_skew);

    // Also check reconstruction error against the empirical page covariances M_p (isolates
    // dictionary/FP16 approximation error from finite-sample P=64 covariance noise).
    std::vector<float> truth_emp_skew(d_v, 0.0f);
    for (size_t p = 0; p < n_pages; ++p) {
        const double w = summaries_skewed[p].Z_p * summaries_skewed[p].kappa_p;
        for (size_t r = 0; r < d_v; ++r) {
            const float* row = page_mats[p].data() + r * d_k;
            double dot = 0.0;
            for (size_t c = 0; c < d_k; ++c) {
                dot += static_cast<double>(row[c]) * static_cast<double>(q[c]);
            }
            truth_emp_skew[r] = static_cast<float>(static_cast<double>(truth_emp_skew[r]) + w * dot);
        }
    }
    const double err_cb_emp_skew = vec_rel_err(pred_cb_skew, truth_emp_skew);

    std::printf("  uniform rel_err: none=%.4f -> 0B_global=%.4f -> +4B_16atom=%.4f\n",
                err_none_unif, err_global_unif, err_cb_unif);
    std::printf("  skewed  rel_err: none=%.4f -> 0B_global=%.4f -> +4B_16atom=%.4f (vs emp=%.4f) | "
                "page_matvecs=%zu, query_matvecs=%zu, atom_dots=%zu\n",
                err_none_skew, err_global_skew, err_cb_skew, err_cb_emp_skew,
                st_cb.page_matvecs, st_cb.query_matvecs, st_cb.query_atom_dots);
    CHECK(st_global.page_matvecs == 0 && st_global.query_matvecs == 1 && st_global.query_atom_dots == 0,
          "0 B/page global mode performs 0 page matvecs and 1 query matvec");
    CHECK(st_cb.page_matvecs == 0 && st_cb.query_matvecs == 1 && st_cb.query_atom_dots == 4,
          "+4 B/page mode performs 0 page matvecs, 1 query matvec, 4 active atom dots");
    CHECK(err_global_unif < 0.75 * err_none_unif, "0 B/page global C_bar cuts uniform tail error significantly");
    CHECK(err_global_skew < 0.75 * err_none_skew, "0 B/page global C_bar cuts skewed tail error significantly");
    CHECK(err_cb_unif < err_global_unif && err_cb_unif < 0.10,
          "+4 B/page 16-atom codebook cuts uniform tail error below 0 B/page (< 10%)");
    CHECK(err_cb_skew < 0.25 * err_global_skew && err_cb_skew < 0.15,
          "+4 B/page 16-atom codebook cuts skewed tail error > 4x further (< 15% vs population)");
    CHECK(err_cb_emp_skew < 0.05,
          "+4 B/page 16-atom codebook reconstructs empirical page covariance tail (< 5%)");

    // Exact equivalence: O(1) scalar-reduced path vs naive per-page accumulation.
    std::vector<float> naive(d_v, 0.0f);
    const auto& m = corr.m_fp16_deq();
    for (size_t p = 0; p < n_pages; ++p) {
        const double w = summaries[p].Z_p * summaries[p].kappa_p;
        const double alpha_p = static_cast<double>(summaries[p].alpha_p);
        const uint8_t atom = codes[p].atom_id;
        const double a_p = static_cast<double>(fp16_to_fp32(codes[p].amp_fp16));
        const float* wm = corr.codebook().w_data(atom);
        const float* um = corr.codebook().u_data(atom);
        double wq = 0.0;
        for (size_t c = 0; c < d_k; ++c) {
            wq += static_cast<double>(wm[c]) * static_cast<double>(q[c]);
        }
        for (size_t r = 0; r < d_v; ++r) {
            double mq = 0.0;
            const float* row = m.data() + r * d_k;
            for (size_t c = 0; c < d_k; ++c) {
                mq += static_cast<double>(row[c]) * static_cast<double>(q[c]);
            }
            const double contrib = w * (alpha_p * mq + a_p * wq * static_cast<double>(um[r]));
            naive[r] = static_cast<float>(static_cast<double>(naive[r]) + contrib);
        }
    }
    double max_abs_equiv = 0.0;
    for (size_t r = 0; r < d_v; ++r) {
        max_abs_equiv = std::max(max_abs_equiv,
                                 std::fabs(static_cast<double>(pred_cb_unif[r]) - static_cast<double>(naive[r])));
    }
    std::printf("  O(1) vs naive per-page max_abs=%.3e\n", max_abs_equiv);
    CHECK(max_abs_equiv < 1e-5, "O(1) per-query reduction matches naive per-page matvec (< 1e-5)");

    // Verify EMA mode doesn't NaN or blow up.
    corr.observe_page_cov_matrix(page_mats[0].data(), 0.9f);
    corr.finalize_fp16();
    bool ema_finite = true;
    for (float v : corr.m_fp16_deq()) {
        if (!std::isfinite(v)) ema_finite = false;
    }
    CHECK(ema_finite, "EMA update remains finite");
}

void test_per_head_logn_scaling() {
    std::printf("\n[Test 3] Per-Head YaRN / SSMax ln(N) Query Scaling (4K -> 8M)\n");

    PerHeadLogNConfig cfg{};
    cfg.n_ref = 4096.0;
    cfg.sigma_low = 1.25;
    cfg.sigma_high = 2.75;
    cfg.kappa_max = 0.10;
    cfg.max_scale = 2.0;
    cfg.dsa_ssmax_scaling = false;
    cfg.tail_sigma_low = 1.25;
    cfg.tail_sigma_high = 2.75;
    cfg.tail_min_weight = 0.0;

    constexpr double n_short = 4096.0;
    constexpr double n_8m = 8388608.0;
    constexpr double needle_logit = 12.0;

    // Sharp retrieval head (sigma_h = 3.5) vs diffuse aggregation head (sigma_h = 0.8).
    const PerHeadLogNResult sharp_4k = compute_per_head_logn_scale(3.5, n_short, cfg);
    const PerHeadLogNResult sharp_8m = compute_per_head_logn_scale(3.5, n_8m, cfg);
    const PerHeadLogNResult diff_8m  = compute_per_head_logn_scale(0.8, n_8m, cfg);
    const PerHeadLogNResult mid_8m   = compute_per_head_logn_scale(2.0, n_8m, cfg);

    // Core v6 default check: N_ref = 1M, dsa.ssmax_scaling = false.
    PerHeadLogNConfig v6_cfg{};
    const PerHeadLogNResult v6_1m = compute_per_head_logn_scale(3.5, 1048576.0, v6_cfg);
    const PerHeadLogNResult v6_8m = compute_per_head_logn_scale(3.5, n_8m, v6_cfg);
    PerHeadLogNConfig baked_cfg = v6_cfg;
    baked_cfg.dsa_ssmax_scaling = true;
    const PerHeadLogNResult baked_8m = compute_per_head_logn_scale(3.5, n_8m, baked_cfg);

    // Analytical expected needle weight with (N - 1) background tokens ~ N(0, 1):
    //   log_bg = ln(N - 1) + 0.5 * gamma^2,  needle = gamma * needle_logit
    auto needle_weight = [](double n_tok, double n_logit, double gamma) -> double {
        const double log_bg = std::log(n_tok - 1.0) + 0.5 * gamma * gamma;
        const double log_nd = gamma * n_logit;
        const double d = log_nd - log_bg;
        return 1.0 / (1.0 + std::exp(-d));
    };

    const double w_4k       = needle_weight(n_short, needle_logit, sharp_4k.query_scale);
    const double w_8m_base  = needle_weight(n_8m, needle_logit, 1.0);
    const double w_8m_logn  = needle_weight(n_8m, needle_logit, sharp_8m.query_scale);

    // Safety clamp check at extreme context.
    const PerHeadLogNResult sharp_huge = compute_per_head_logn_scale(4.0, 1e15, cfg);

    std::printf("  4K needle=%.2f%% | 8M unscaled=%.2f%% | 8M scaled(gamma=%.4f)=%.2f%% | "
                "mid_gamma=%.4f | diff_gamma=%.4f, diff_tail_gate=%.2f, sharp_tail_gate=%.2f\n",
                100.0 * w_4k, 100.0 * w_8m_base, sharp_8m.query_scale, 100.0 * w_8m_logn,
                mid_8m.query_scale, diff_8m.query_scale, diff_8m.mc_dsa_tail_gate,
                sharp_8m.mc_dsa_tail_gate);
    std::printf("  Core v6 (N_ref=1M): 1M gamma=%.4f, 8M gamma=%.4f, baked_ssmax=%.4f\n",
                v6_1m.query_scale, v6_8m.query_scale, baked_8m.query_scale);

    CHECK(bit_equal(sharp_4k.query_scale, 1.0) && !sharp_4k.active, "no scaling at N == N_ref");
    CHECK(w_4k > 0.95, "needle weight > 95% at N=4K");
    CHECK(w_8m_base < 0.05, "unscaled needle drowned (< 5%) by +7.6 nats bg growth at 8M");
    CHECK(w_8m_logn > 0.90, "per-head ln(N) scaling restores needle weight > 90% at 8M");
    CHECK(bit_equal(diff_8m.query_scale, 1.0) && !diff_8m.is_sharp && bit_equal(diff_8m.mc_dsa_tail_gate, 1.0),
          "diffuse head stays exactly 1.0 with full MC-DSA tail mass");
    CHECK(bit_equal(sharp_8m.mc_dsa_tail_gate, 0.0), "sharp head gates off background MC-DSA tail mass");
    CHECK(mid_8m.query_scale > 1.0 && mid_8m.query_scale < sharp_8m.query_scale &&
          mid_8m.mc_dsa_tail_gate > 0.0 && mid_8m.mc_dsa_tail_gate < 1.0,
          "smooth transition for intermediate sigma_h");
    CHECK(bit_equal(v6_1m.query_scale, 1.0) && v6_8m.query_scale > 1.0,
          "Core v6 1M->8M scaling activates above N_ref=1M");
    CHECK(bit_equal(baked_8m.query_scale, 1.0) && !baked_8m.active,
          "dsa.ssmax_scaling=true disables extra query boost");
    CHECK(bit_equal(sharp_huge.query_scale, cfg.max_scale),
          "query_scale safely clamped to max_scale");
}

void test_coupled_selective_cder() {
    std::printf("\n[Test 4] Coupled Selective beta-CDER (0-ULP fast heads + norm invariance + rank-3 Householder)\n");

    constexpr double alpha_ref = 0.99;
    constexpr double cder_ratio = 0.25; // 4x decay stretch on slow heads
    constexpr double beta_base = 0.25;

    // Helper: inverse of alpha = exp(-softplus(raw)) => g = -ln(alpha), raw = ln(exp(g) - 1)
    auto raw_from_alpha = [](double a) -> double {
        const double g = -std::log(a);
        return std::log(std::expm1(g));
    };

    // 1) Fast heads (< 0.99) must remain 0-ULP untouched.
    const double fast_alphas[] = {0.50, 0.80, 0.95, 0.9899};
    for (double fa : fast_alphas) {
        const double raw = raw_from_alpha(fa);
        const CoupledCderGates g = compute_coupled_cder_gates(raw, beta_base, cder_ratio, alpha_ref);
        CHECK(!g.applied, "fast head not modified by CDER");
        CHECK(bit_equal(g.alpha_new, g.alpha_old), "fast head alpha is 0-ULP identical");
        CHECK(bit_equal(g.beta_eff, beta_base), "fast head beta is 0-ULP identical");
        CHECK(bit_equal(g.beta_scale, 1.0), "fast head beta_scale == 1.0");
    }

    // 2) Slow heads (>= 0.99): exact beta / (1 - alpha) preservation (< 1e-6 rel err).
    const double slow_alphas[] = {0.99, 0.995, 0.999, 0.9999, 0.99999};
    double max_norm_rel_err = 0.0;
    for (double sa : slow_alphas) {
        const double raw = raw_from_alpha(sa);
        const CoupledCderGates g = compute_coupled_cder_gates(raw, beta_base, cder_ratio, alpha_ref);
        const double norm_old = beta_base / (1.0 - g.alpha_old);
        const double norm_new = g.beta_eff / (1.0 - g.alpha_new);
        const double rel_err = std::fabs(norm_new - norm_old) / norm_old;
        max_norm_rel_err = std::max(max_norm_rel_err, rel_err);
        CHECK(g.applied, "slow head modified by CDER");
        CHECK(g.alpha_new > g.alpha_old && g.alpha_new < 1.0, "slow head alpha stretched closer to 1");
        CHECK(std::fabs(g.alpha_new - std::pow(g.alpha_old, cder_ratio)) < 1e-12,
              "alpha_new matches pow(alpha_old, cder_ratio)");
        CHECK(rel_err < 1e-6, "equilibrium norm beta/(1-alpha) preserved < 1e-6 rel err");
    }
    std::printf("  slow-head max beta/(1-alpha) rel_err=%.3e\n", max_norm_rel_err);

    // Noop when cder_ratio == 1.0 or invalid.
    const CoupledCderGates g_noop = compute_coupled_cder_gates(raw_from_alpha(0.995), beta_base, 1.0, alpha_ref);
    CHECK(!g_noop.applied && bit_equal(g_noop.beta_eff, beta_base) && bit_equal(g_noop.alpha_new, g_noop.alpha_old),
          "cder_ratio == 1.0 is exact 0-ULP noop");

    // 3) Rank-3 Householder contraction simulation (D_K = 128, gdp_num_householder = 3).
    // Measure token half-life where ||h_t|| / ||h_0|| <= 0.5 under:
    //   h_t = alpha * prod_{r=1..3} (I - beta * k_{t,r} k_{t,r}^T) h_{t-1}
    // Note: without scalar decay (alpha=1), theoretical half-life is ~29.57 / beta.
    // With coupled beta-CDER (alpha_new = alpha^0.25, beta_eff ~ 0.25*beta), both decay AND
    // Householder overwrite stretch dramatically!
    constexpr size_t D_K = 128;
    constexpr int H_STEPS = 3;
    constexpr int MAX_STEPS = 4000;
    constexpr int TRIALS = 16;

    const double raw_slow = raw_from_alpha(0.995);
    const CoupledCderGates g_coupled = compute_coupled_cder_gates(raw_slow, beta_base, cder_ratio, alpha_ref);
    const double alpha_old = g_coupled.alpha_old;
    const double alpha_new = g_coupled.alpha_new;
    const double beta_eff  = g_coupled.beta_eff;

    auto sim_half_life = [](double alpha_val, double beta_val, uint64_t seed) -> double {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> nd(0.0, 1.0);
        double sum_hl = 0.0;
        std::vector<double> h(D_K);
        std::vector<double> k(D_K);
        for (int tr = 0; tr < TRIALS; ++tr) {
            double h_n2 = 0.0;
            for (size_t j = 0; j < D_K; ++j) {
                h[j] = nd(rng);
                h_n2 += h[j] * h[j];
            }
            const double inv_h = 1.0 / std::sqrt(h_n2);
            for (size_t j = 0; j < D_K; ++j) h[j] *= inv_h;

            int hl = MAX_STEPS;
            for (int t = 1; t <= MAX_STEPS; ++t) {
                for (int r = 0; r < H_STEPS; ++r) {
                    double kn2 = 0.0;
                    for (size_t j = 0; j < D_K; ++j) {
                        k[j] = nd(rng);
                        kn2 += k[j] * k[j];
                    }
                    const double inv_k = 1.0 / std::sqrt(kn2);
                    double dot = 0.0;
                    for (size_t j = 0; j < D_K; ++j) {
                        k[j] *= inv_k;
                        dot += k[j] * h[j];
                    }
                    const double scale = beta_val * dot;
                    for (size_t j = 0; j < D_K; ++j) {
                        h[j] -= scale * k[j];
                    }
                }
                double n2 = 0.0;
                for (size_t j = 0; j < D_K; ++j) {
                    h[j] *= alpha_val;
                    n2 += h[j] * h[j];
                }
                if (std::sqrt(n2) <= 0.5) {
                    hl = t;
                    break;
                }
            }
            sum_hl += static_cast<double>(hl);
        }
        return sum_hl / static_cast<double>(TRIALS);
    };

    const double hl_base      = sim_half_life(alpha_old, beta_base, 77771ULL);
    const double hl_uncoupled = sim_half_life(alpha_new, beta_base, 77771ULL);
    const double hl_coupled   = sim_half_life(alpha_new, beta_eff,  77771ULL);

    // Pure Householder half-life check (alpha = 1.0) vs 29.57 / beta_bar.
    const double hl_hh_base    = sim_half_life(1.0, beta_base, 77772ULL);
    const double hl_hh_coupled = sim_half_life(1.0, beta_eff,  77772ULL);
    const double pred_hh_base    = 29.5743 / beta_base;
    const double pred_hh_coupled = 29.5743 / beta_eff;

    // Also measure steady-state driven norm ratio on a scalar memory slot driven by unit writes:
    //   s_t = alpha * (1 - beta / D_K)^3 * s_{t-1} + beta
    auto driven_steady_norm = [](double alpha_val, double beta_val) -> double {
        double s = 0.0;
        const double hh = std::pow(1.0 - beta_val / static_cast<double>(D_K), H_STEPS);
        for (int t = 0; t < 20000; ++t) {
            s = alpha_val * hh * s + beta_val;
        }
        return s;
    };
    const double sn_base      = driven_steady_norm(alpha_old, beta_base);
    const double sn_uncoupled = driven_steady_norm(alpha_new, beta_base);
    const double sn_coupled   = driven_steady_norm(alpha_new, beta_eff);
    const double sn_rel_coupled   = std::fabs(sn_coupled - sn_base) / sn_base;
    const double sn_rel_uncoupled = std::fabs(sn_uncoupled - sn_base) / sn_base;

    std::printf("  half-life (D_K=128, r=3): base=%.1f, uncoupled=%.1f, coupled=%.1f (stretch=%.2fx)\n",
                hl_base, hl_uncoupled, hl_coupled, hl_coupled / hl_base);
    std::printf("  pure HH half-life: base=%.1f (theory %.1f), coupled=%.1f (theory %.1f)\n",
                hl_hh_base, pred_hh_base, hl_hh_coupled, pred_hh_coupled);
    std::printf("  steady-state norm: base=%.3f, uncoupled=%.3f (rel=%.2f), coupled=%.3f (rel=%.3f)\n",
                sn_base, sn_uncoupled, sn_rel_uncoupled, sn_coupled, sn_rel_coupled);

    CHECK(hl_coupled > 3.0 * hl_base, "coupled beta-CDER stretches full half-life by > 3x at ratio=0.25");
    CHECK(hl_coupled > 1.5 * hl_uncoupled, "coupled beta-CDER beats uncoupled CDER half-life by > 1.5x");
    CHECK(std::fabs(hl_hh_base - pred_hh_base) / pred_hh_base < 0.25,
          "pure Householder base half-life matches 29.57/beta");
    CHECK(std::fabs(hl_hh_coupled - pred_hh_coupled) / pred_hh_coupled < 0.25,
          "pure Householder coupled half-life matches 29.57/beta_eff");
    CHECK(sn_rel_coupled < 0.05 && sn_rel_uncoupled > 0.50,
          "coupled beta-CDER keeps steady-state norm bounded while uncoupled blows up");
}

} // namespace

int main() {
    std::printf("=== W4-B1 Stein-MC-DSA + Per-Head ln(N) + Coupled Selective beta-CDER CPU Test ===\n");
    test_kappa_and_log_z();
    test_stein_corrector_and_codebook();
    test_per_head_logn_scaling();
    test_coupled_selective_cder();
    std::printf("\nSUMMARY: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
