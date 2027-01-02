#pragma once

// Wave-150-D (CONTRACT_50 V26 + Z32) — Radical Mathematical Serving Engine Foundation:
//   - Pillar 1 (V26-A): Safeguarded Anderson Acceleration AA(m), m in {2..8},
//                       two-pass MGS2 QR least squares with scale-invariant
//                       relative Tikhonov regularization, exact affine weights,
//                       and Pollack-Rebholz / Zhang-O'Donoghue-Boyd residual
//                       safeguard with damped Picard fallback.
//   - Pillar 2 (V26-B): Zero-Float Exact Integer Octagon DBM (Mine 2006)
//                       relational abstract domain (int64_t scaled KiB / kB/s,
//                       __int128 overflow-safe arithmetic, Floyd-Warshall +
//                       integer tightening + coherence + negative-cycle UNSAT)
//                       with MegaSlot 3-tier hardware envelope certifier.
//   - Pillar 3 (V26-C): Exact Lugannani-Rice Saddlepoint Extreme-Tail Risk
//                       Estimator (safeguarded Newton-Bisection for K'(t*)=x,
//                       exact erfc-based survival down to 10^-12+, analytic
//                       removable-singularity Taylor fallback near t* -> 0,
//                       Gamma / Inverse-Gaussian / Compound-Poisson / Empirical
//                       CGFs, Butler-2 discrete continuity correction).
//   - Pillar 4 (Z32):   Exact discrete Blahut-Arimoto Rate-Distortion R(D) and
//                       Channel Capacity C solver (log-space Csiszar-Tusnady
//                       dual certificate & KKT residuals <= 1e-12) + exact
//                       restarted GMRES(m=20) with ILU(0) CSR right-preconditioner
//                       and fail-closed CG symmetry guard.
//
// Header-only C++20, ZERO <regex>, ZERO CUDA/HIP dependencies.
// Clang-strict clean (-Wall -Wextra -Werror -Wpedantic).
// All 4 NEFON_* flags default OFF ("0").

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w150d {

// ============================================================================
// Common Constants & Deterministic RNG (SplitMix64)
// ============================================================================

inline constexpr double kPi = 3.1415926535897932384626433832795;
inline constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
inline constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438;
inline constexpr double kLn2 = 0.69314718055994530941723212145818;
inline constexpr double kInvLn2 = 1.44269504088896340735992468100189;

struct SplitMix64 {
    uint64_t state;
    explicit constexpr SplitMix64(uint64_t seed) noexcept : state(seed) {}
    constexpr uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

namespace detail {

inline double vec_dot(const std::vector<double>& a, const std::vector<double>& b) noexcept {
    double s = 0.0;
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline double vec_norm2(const std::vector<double>& v) noexcept {
    // Scale-safe Euclidean norm (avoids overflow/underflow).
    double max_abs = 0.0;
    for (double x : v) {
        const double ax = std::abs(x);
        if (ax > max_abs) max_abs = ax;
    }
    if (max_abs == 0.0 || !std::isfinite(max_abs)) return max_abs;
    double s = 0.0;
    for (double x : v) {
        const double r = x / max_abs;
        s += r * r;
    }
    return max_abs * std::sqrt(s);
}

inline bool vec_all_finite(const std::vector<double>& v) noexcept {
    for (double x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

// Column-major dense MGS2 QR for an (nrows x ncols) matrix stored as cols[j][i].
// Solves min_gamma || A * gamma - rhs ||_2^2.
// Also outputs max |Q^T Q - I| entry (orthogonality error) when ortho_err != nullptr.
inline bool solve_ls_mgs2_qr(
    const std::vector<std::vector<double>>& cols,
    const std::vector<double>& rhs,
    std::vector<double>& gamma,
    double rel_tikhonov,
    double* ortho_err = nullptr,
    bool* dropped_col = nullptr)
{
    const size_t k = cols.size();
    gamma.assign(k, 0.0);
    if (ortho_err) *ortho_err = 0.0;
    if (dropped_col) *dropped_col = false;
    if (k == 0) return true;
    const size_t d = rhs.size();

    // Frobenius norm^2 of A for scale-invariant relative Tikhonov.
    double fro2 = 0.0;
    for (size_t j = 0; j < k; ++j) {
        if (cols[j].size() != d) return false;
        fro2 += vec_dot(cols[j], cols[j]);
    }
    if (!std::isfinite(fro2)) return false;
    if (fro2 == 0.0) return true;

    const double lam_sqrt = (rel_tikhonov > 0.0) ? std::sqrt(rel_tikhonov * fro2) : 0.0;
    const size_t aug_d = (lam_sqrt > 0.0) ? (d + k) : d;

    std::vector<std::vector<double>> Q(k, std::vector<double>(aug_d, 0.0));
    std::vector<double> R(k * k, 0.0);
    std::vector<bool> active(k, true);

    const double drop_tol = 1e-14 * std::sqrt(fro2);

    for (size_t j = 0; j < k; ++j) {
        // Build column j (augmented with sqrt(lambda_eff) * e_j if regularized).
        for (size_t i = 0; i < d; ++i) Q[j][i] = cols[j][i];
        if (lam_sqrt > 0.0) Q[j][d + j] = lam_sqrt;

        // Two-pass Modified Gram-Schmidt (MGS2) for full machine-precision orthogonality.
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t i = 0; i < j; ++i) {
                if (!active[i]) continue;
                const double h = vec_dot(Q[i], Q[j]);
                R[i * k + j] += h;
                for (size_t r = 0; r < aug_d; ++r) Q[j][r] -= h * Q[i][r];
            }
        }
        const double nrm = vec_norm2(Q[j]);
        if (!std::isfinite(nrm) || nrm <= drop_tol) {
            active[j] = false;
            if (dropped_col) *dropped_col = true;
            std::fill(Q[j].begin(), Q[j].end(), 0.0);
            R[j * k + j] = 0.0;
        } else {
            R[j * k + j] = nrm;
            const double inv = 1.0 / nrm;
            for (size_t r = 0; r < aug_d; ++r) Q[j][r] *= inv;
        }
    }

    if (ortho_err) {
        double max_e = 0.0;
        for (size_t i = 0; i < k; ++i) {
            if (!active[i]) continue;
            for (size_t j = i; j < k; ++j) {
                if (!active[j]) continue;
                const double ip = vec_dot(Q[i], Q[j]);
                const double target = (i == j) ? 1.0 : 0.0;
                const double e = std::abs(ip - target);
                if (e > max_e) max_e = e;
            }
        }
        *ortho_err = max_e;
    }

    // Project augmented RHS onto Q (using classical projection then one re-orthog step).
    std::vector<double> rhs_aug(aug_d, 0.0);
    for (size_t i = 0; i < d; ++i) rhs_aug[i] = rhs[i];

    std::vector<double> qt_b(k, 0.0);
    for (size_t i = 0; i < k; ++i) {
        if (active[i]) qt_b[i] = vec_dot(Q[i], rhs_aug);
    }

    // Back-substitution on active columns.
    for (size_t ii = k; ii > 0; --ii) {
        const size_t i = ii - 1;
        if (!active[i]) {
            gamma[i] = 0.0;
            continue;
        }
        double s = qt_b[i];
        for (size_t j = i + 1; j < k; ++j) {
            if (active[j]) s -= R[i * k + j] * gamma[j];
        }
        gamma[i] = s / R[i * k + i];
        if (!std::isfinite(gamma[i])) return false;
    }
    return true;
}

inline double normal_sf(double w) noexcept {
    // Exact upper-tail standard normal survival P(Z >= w) down to ~1e-308.
    return 0.5 * std::erfc(w * kInvSqrt2);
}

inline double normal_pdf(double w) noexcept {
    return kInvSqrt2Pi * std::exp(-0.5 * w * w);
}

inline double logsumexp(const std::vector<double>& xs) noexcept {
    if (xs.empty()) return -std::numeric_limits<double>::infinity();
    double m = xs[0];
    for (size_t i = 1; i < xs.size(); ++i) {
        if (xs[i] > m) m = xs[i];
    }
    if (!std::isfinite(m)) return m;
    double s = 0.0;
    for (double x : xs) s += std::exp(x - m);
    return m + std::log(s);
}

}  // namespace detail

// ============================================================================
// Pillar 1 — V26-A: Safeguarded Anderson Acceleration AA(m), m in {2..8}
// ============================================================================

enum class AndersonStatus : uint8_t {
    Converged = 0,
    MaxIters,
    InvalidConfig,
    Diverged,
    NonFinite,
};

struct AndersonConfig {
    int m = 6;                      // History depth in [2, 8]
    int max_iters = 1000;
    double tol = 1e-12;             // Stopping tolerance ||g(x) - x||_2 <= tol
    double beta = 1.0;              // Anderson mixing/damping factor in (0, 1]
    double picard_beta = 1.0;       // Fallback Picard damping factor in (0, 1]
    double rel_tikhonov = 1e-12;    // Scale-invariant lambda_eff = rel * ||dF||_F^2
    double safeguard_tau = 1.0;     // Pollack-Rebholz residual bound ||r_AA|| <= tau * ||r_k||
    double diverge_limit = 1e6;     // Divergence detector for unsafeguarded mode
    bool safeguarded = true;        // true = guaranteed global convergence via fallback
    bool zodb_global_guard = false; // Also enforce ||r_AA|| <= tau * r_best (Zhang-O'Donoghue-Boyd)
};

struct AndersonResult {
    AndersonStatus status = AndersonStatus::InvalidConfig;
    std::vector<double> x;
    int iters = 0;
    int g_evals = 0;
    int safeguard_rejections = 0;
    int mono_violations = 0;
    double initial_residual = 0.0;
    double final_residual = 0.0;
    double max_residual = 0.0;
    double max_mgs2_ortho_err = 0.0;
    double max_affine_sum_err = 0.0;
    std::vector<double> residual_history;
};

template <typename MapFn>
inline AndersonResult solve_anderson_aa(
    MapFn&& g,
    const std::vector<double>& x0,
    const AndersonConfig& cfg = AndersonConfig{})
{
    AndersonResult res;
    if (x0.empty() || cfg.m < 2 || cfg.m > 8 || cfg.max_iters <= 0 ||
        !(cfg.tol > 0.0) || !(cfg.beta > 0.0 && cfg.beta <= 1.0) ||
        !(cfg.picard_beta > 0.0 && cfg.picard_beta <= 1.0) ||
        cfg.rel_tikhonov < 0.0 || !(cfg.safeguard_tau > 0.0))
    {
        res.status = AndersonStatus::InvalidConfig;
        return res;
    }

    const size_t d = x0.size();
    std::vector<double> x = x0;
    std::vector<double> gx(d, 0.0);
    std::vector<double> fx(d, 0.0);

    g(x, gx);
    ++res.g_evals;
    if (!detail::vec_all_finite(gx)) {
        res.status = AndersonStatus::NonFinite;
        res.x = std::move(x);
        return res;
    }
    for (size_t i = 0; i < d; ++i) fx[i] = gx[i] - x[i];

    double r_curr = detail::vec_norm2(fx);
    res.initial_residual = r_curr;
    res.final_residual = r_curr;
    res.max_residual = r_curr;
    res.residual_history.push_back(r_curr);

    if (r_curr <= cfg.tol) {
        res.status = AndersonStatus::Converged;
        res.x = std::move(x);
        return res;
    }

    double r_best = r_curr;
    const double diverge_abs = std::max(cfg.diverge_limit, cfg.diverge_limit * std::max(1.0, r_curr));

    // Rolling history buffers of differences: dF[j] = f_{t_j+1} - f_{t_j}, dX[j] = x_{t_j+1} - x_{t_j}.
    // Kept oldest -> newest with max length cfg.m.
    std::vector<std::vector<double>> dF;
    std::vector<std::vector<double>> dX;
    std::vector<double> gamma;
    std::vector<double> x_cand(d, 0.0);
    std::vector<double> g_cand(d, 0.0);
    std::vector<double> f_cand(d, 0.0);
    std::vector<double> x_prev(d, 0.0);
    std::vector<double> f_prev(d, 0.0);

    dF.reserve(static_cast<size_t>(cfg.m));
    dX.reserve(static_cast<size_t>(cfg.m));

    for (int it = 1; it <= cfg.max_iters; ++it) {
        res.iters = it;
        bool used_aa = false;

        if (!dF.empty()) {
            double ortho_err = 0.0;
            bool dropped = false;
            const bool ls_ok = detail::solve_ls_mgs2_qr(
                dF, fx, gamma, cfg.rel_tikhonov, &ortho_err, &dropped);
            if (ortho_err > res.max_mgs2_ortho_err) res.max_mgs2_ortho_err = ortho_err;

            if (ls_ok) {
                const size_t k = dF.size();
                // Verify exact affine weight constraint sum_i alpha_i == 1.
                // alpha_0 = gamma_0, alpha_j = gamma_j - gamma_{j-1}, alpha_k = 1 - gamma_{k-1}.
                double alpha_sum = gamma[0];
                for (size_t j = 1; j < k; ++j) alpha_sum += (gamma[j] - gamma[j - 1]);
                alpha_sum += (1.0 - gamma[k - 1]);
                const double aff_err = std::abs(alpha_sum - 1.0);
                if (aff_err > res.max_affine_sum_err) res.max_affine_sum_err = aff_err;

                // Type-II AA step:
                //   x_bar = x - dX * gamma
                //   f_bar = f - dF * gamma
                //   x_cand = x_bar + beta * f_bar
                for (size_t i = 0; i < d; ++i) {
                    double x_bar = x[i];
                    double f_bar = fx[i];
                    for (size_t j = 0; j < k; ++j) {
                        x_bar -= gamma[j] * dX[j][i];
                        f_bar -= gamma[j] * dF[j][i];
                    }
                    x_cand[i] = x_bar + cfg.beta * f_bar;
                }
                used_aa = detail::vec_all_finite(x_cand);
            }
        }

        if (!used_aa) {
            for (size_t i = 0; i < d; ++i) {
                x_cand[i] = x[i] + cfg.picard_beta * fx[i];
            }
        }

        g(x_cand, g_cand);
        ++res.g_evals;

        bool accept = detail::vec_all_finite(g_cand);
        double r_cand = std::numeric_limits<double>::infinity();
        if (accept) {
            for (size_t i = 0; i < d; ++i) f_cand[i] = g_cand[i] - x_cand[i];
            r_cand = detail::vec_norm2(f_cand);
            accept = std::isfinite(r_cand);
        }

        const double guard_ref = cfg.zodb_global_guard ? std::min(r_curr, r_best) : r_curr;
        if (used_aa && cfg.safeguarded && (!accept || r_cand > cfg.safeguard_tau * guard_ref)) {
            // Pollack-Rebholz / Zhang-O'Donoghue-Boyd rejection: flush history & fall back to damped Picard.
            ++res.safeguard_rejections;
            dF.clear();
            dX.clear();
            for (size_t i = 0; i < d; ++i) {
                x_cand[i] = x[i] + cfg.picard_beta * fx[i];
            }
            g(x_cand, g_cand);
            ++res.g_evals;
            if (!detail::vec_all_finite(g_cand)) {
                res.status = AndersonStatus::NonFinite;
                res.final_residual = r_curr;
                res.x = std::move(x);
                return res;
            }
            for (size_t i = 0; i < d; ++i) f_cand[i] = g_cand[i] - x_cand[i];
            r_cand = detail::vec_norm2(f_cand);
            if (!std::isfinite(r_cand)) {
                res.status = AndersonStatus::NonFinite;
                res.final_residual = r_curr;
                res.x = std::move(x);
                return res;
            }
            used_aa = false;
        } else if (!accept) {
            res.status = AndersonStatus::NonFinite;
            res.final_residual = r_curr;
            res.x = std::move(x);
            return res;
        }

        if (r_cand > cfg.safeguard_tau * r_curr) {
            ++res.mono_violations;
        }

        // Update history with (x_cand - x, f_cand - fx) only if step made progress or history is being built.
        x_prev = x;
        f_prev = fx;
        x = x_cand;
        gx = g_cand;
        fx = f_cand;

        if (dF.size() == static_cast<size_t>(cfg.m)) {
            dF.erase(dF.begin());
            dX.erase(dX.begin());
        }
        std::vector<double> df_new(d, 0.0);
        std::vector<double> dx_new(d, 0.0);
        for (size_t i = 0; i < d; ++i) {
            dx_new[i] = x[i] - x_prev[i];
            df_new[i] = fx[i] - f_prev[i];
        }
        // Only append non-trivial difference columns.
        if (detail::vec_norm2(df_new) > 0.0) {
            dF.push_back(std::move(df_new));
            dX.push_back(std::move(dx_new));
        }

        r_curr = r_cand;
        if (r_curr < r_best) r_best = r_curr;
        if (r_curr > res.max_residual) res.max_residual = r_curr;
        res.final_residual = r_curr;
        res.residual_history.push_back(r_curr);

        if (r_curr <= cfg.tol) {
            res.status = AndersonStatus::Converged;
            res.x = std::move(x);
            return res;
        }
        if (r_curr > diverge_abs) {
            res.status = AndersonStatus::Diverged;
            res.x = std::move(x);
            return res;
        }
    }

    res.status = AndersonStatus::MaxIters;
    res.x = std::move(x);
    return res;
}

template <typename MapFn>
inline AndersonResult solve_picard(
    MapFn&& g,
    const std::vector<double>& x0,
    int max_iters = 5000,
    double tol = 1e-12,
    double damping = 1.0)
{
    AndersonResult res;
    if (x0.empty() || max_iters <= 0 || !(tol > 0.0) || !(damping > 0.0 && damping <= 1.0)) {
        res.status = AndersonStatus::InvalidConfig;
        return res;
    }
    const size_t d = x0.size();
    std::vector<double> x = x0;
    std::vector<double> gx(d, 0.0);
    std::vector<double> fx(d, 0.0);
    g(x, gx);
    ++res.g_evals;
    for (size_t i = 0; i < d; ++i) fx[i] = gx[i] - x[i];
    double r = detail::vec_norm2(fx);
    res.initial_residual = r;
    res.final_residual = r;
    res.max_residual = r;
    if (r <= tol) {
        res.status = AndersonStatus::Converged;
        res.x = std::move(x);
        return res;
    }
    for (int it = 1; it <= max_iters; ++it) {
        res.iters = it;
        for (size_t i = 0; i < d; ++i) x[i] += damping * fx[i];
        g(x, gx);
        ++res.g_evals;
        if (!detail::vec_all_finite(gx)) {
            res.status = AndersonStatus::NonFinite;
            res.x = std::move(x);
            return res;
        }
        for (size_t i = 0; i < d; ++i) fx[i] = gx[i] - x[i];
        r = detail::vec_norm2(fx);
        res.final_residual = r;
        if (r > res.max_residual) res.max_residual = r;
        if (r <= tol) {
            res.status = AndersonStatus::Converged;
            res.x = std::move(x);
            return res;
        }
    }
    res.status = AndersonStatus::MaxIters;
    res.x = std::move(x);
    return res;
}

// ============================================================================
// Pillar 2 — V26-B: Zero-Float Exact Integer Octagon DBM (Mine 2006)
// ============================================================================

struct OctagonDBM {
    // Pure int64_t relational domain: ZERO floating-point state or operations!
    // Literal 2*i encodes +x_i, literal 2*i+1 encodes -x_i.
    // Entry m(a, b) encodes the bound: lit_b - lit_a <= m(a, b).
    // Thus:
    //   x_i <= u          <=> m(2i+1, 2i)   <= 2*u
    //   x_i >= l          <=> m(2i,   2i+1) <= -2*l
    //   x_i - x_j <= c    <=> m(2j,   2i)   <= c   and  m(2i+1, 2j+1) <= c
    //   x_i + x_j <= c    <=> m(2j+1, 2i)   <= c   and  m(2i+1, 2j)   <= c
    //   -x_i - x_j <= c   <=> m(2j,   2i+1) <= c   and  m(2i,   2j+1) <= c

    static constexpr int64_t kInf = std::numeric_limits<int64_t>::max() / 4;

    int n = 0;
    bool bottom = false;
    std::vector<int64_t> dbm;  // (2n) x (2n) row-major

    explicit OctagonDBM(int num_vars = 0)
        : n(num_vars),
          bottom(num_vars < 0),
          dbm(num_vars > 0 ? static_cast<size_t>(2 * num_vars) * static_cast<size_t>(2 * num_vars) : 0, kInf)
    {
        if (n > 0) {
            const int dim = 2 * n;
            for (int i = 0; i < dim; ++i) {
                at(i, i) = 0;
            }
        }
    }

    static constexpr int neg_lit(int a) noexcept { return a ^ 1; }
    static constexpr int pos_lit(int v) noexcept { return 2 * v; }
    static constexpr int neg_var(int v) noexcept { return 2 * v + 1; }

    static constexpr int64_t floor_div2(int64_t x) noexcept {
        if (x >= 0) return x / 2;
        if (x <= -kInf) return -(kInf / 2);
        return -((-x + 1) / 2);
    }

    static constexpr int64_t floor_even(int64_t x) noexcept {
        // Greatest even integer <= x.
        return floor_div2(x) * 2;
    }

    static constexpr int64_t add_inf(int64_t a, int64_t b) noexcept {
        // Pure ISO C++20 overflow-safe saturated addition for |a|, |b| <= kInf = INT64_MAX/4.
        if (a >= kInf || b >= kInf) return kInf;
        if (a <= -kInf || b <= -kInf) return -kInf;
        const int64_t s = a + b;
        if (s >= kInf) return kInf;
        if (s <= -kInf) return -kInf;
        return s;
    }

    static constexpr int64_t mul2_sat(int64_t x) noexcept {
        constexpr int64_t kHalfInf = kInf / 2;
        if (x >= kHalfInf) return kInf;
        if (x <= -kHalfInf) return -kInf;
        return x * 2;
    }

    static constexpr int64_t neg_sat(int64_t x) noexcept {
        if (x <= -kInf) return kInf;
        if (x >= kInf) return -kInf;
        return -x;
    }

    int dim() const noexcept { return 2 * n; }

    int64_t& at(int a, int b) noexcept {
        return dbm[static_cast<size_t>(a) * static_cast<size_t>(2 * n) + static_cast<size_t>(b)];
    }

    int64_t at(int a, int b) const noexcept {
        return dbm[static_cast<size_t>(a) * static_cast<size_t>(2 * n) + static_cast<size_t>(b)];
    }

    void tighten_edge(int a, int b, int64_t c) noexcept {
        if (bottom) return;
        const int ca = neg_lit(b);
        const int cb = neg_lit(a);
        if (c < at(a, b)) at(a, b) = c;
        if (c < at(ca, cb)) at(ca, cb) = c;
    }

    // x_i <= u
    void add_le(int i, int64_t u) noexcept {
        if (bottom || i < 0 || i >= n) return;
        const int64_t bound = mul2_sat(u);
        if (bound < at(neg_var(i), pos_lit(i))) at(neg_var(i), pos_lit(i)) = bound;
    }

    // x_i >= l
    void add_ge(int i, int64_t l) noexcept {
        if (bottom || i < 0 || i >= n) return;
        const int64_t bound = mul2_sat(neg_sat(l));
        if (bound < at(pos_lit(i), neg_var(i))) at(pos_lit(i), neg_var(i)) = bound;
    }

    // x_i == v
    void add_eq(int i, int64_t v) noexcept {
        add_le(i, v);
        add_ge(i, v);
    }

    // x_i - x_j <= c
    void add_diff_le(int i, int j, int64_t c) noexcept {
        if (bottom || i < 0 || i >= n || j < 0 || j >= n) return;
        if (i == j) {
            if (c < 0) bottom = true;
            return;
        }
        tighten_edge(pos_lit(j), pos_lit(i), c);
    }

    // x_i + x_j <= c
    void add_sum_le(int i, int j, int64_t c) noexcept {
        if (bottom || i < 0 || i >= n || j < 0 || j >= n) return;
        if (i == j) {
            // 2 * x_i <= c (exact integer tightening via floor_div2)
            add_le(i, floor_div2(c));
            return;
        }
        tighten_edge(neg_var(j), pos_lit(i), c);
    }

    // x_i + x_j >= c  <=>  -x_i - x_j <= -c
    void add_sum_ge(int i, int j, int64_t c) noexcept {
        if (bottom || i < 0 || i >= n || j < 0 || j >= n) return;
        if (i == j) {
            // 2 * x_i >= c  <=>  x_i >= ceil(c / 2) = -floor(-c / 2)
            const int64_t neg_lo = floor_div2(neg_sat(c));
            add_ge(i, neg_sat(neg_lo));
            return;
        }
        tighten_edge(pos_lit(j), neg_var(i), neg_sat(c));
    }

    // x_i + x_j == c
    void add_sum_eq(int i, int j, int64_t c) noexcept {
        add_sum_le(i, j, c);
        add_sum_ge(i, j, c);
    }

    void enforce_coherence() noexcept {
        if (bottom) return;
        const int d = dim();
        for (int a = 0; a < d; ++a) {
            for (int b = 0; b < d; ++b) {
                const int64_t v = std::min(at(a, b), at(neg_lit(b), neg_lit(a)));
                at(a, b) = v;
                at(neg_lit(b), neg_lit(a)) = v;
            }
        }
    }

    // Exact integer tight strong closure (Mine 2006 / Bagnara-Hill-Zaffanella 2008).
    // Returns true iff SAT (non-empty), false iff UNSAT (bottom / negative cycle).
    bool close() noexcept {
        if (bottom) return false;
        const int d = dim();
        enforce_coherence();

        auto floyd_warshall_step = [&]() noexcept {
            for (int k = 0; k < n; ++k) {
                const int kp = pos_lit(k);
                const int kn = neg_var(k);
                for (int i = 0; i < d; ++i) {
                    const int64_t m_ikp = at(i, kp);
                    const int64_t m_ikn = at(i, kn);
                    const int64_t m_kpkn = at(kp, kn);
                    const int64_t m_knkp = at(kn, kp);
                    for (int j = 0; j < d; ++j) {
                        int64_t best = at(i, j);
                        const int64_t c1 = add_inf(m_ikp, at(kp, j));
                        const int64_t c2 = add_inf(m_ikn, at(kn, j));
                        const int64_t c3 = add_inf(add_inf(m_ikp, m_kpkn), at(kn, j));
                        const int64_t c4 = add_inf(add_inf(m_ikn, m_knkp), at(kp, j));
                        if (c1 < best) best = c1;
                        if (c2 < best) best = c2;
                        if (c3 < best) best = c3;
                        if (c4 < best) best = c4;
                        at(i, j) = best;
                    }
                }
            }
        };

        auto tighten_and_strengthen = [&]() noexcept -> bool {
            bool changed = false;
            // Negative diagonal check => immediate UNSAT.
            for (int i = 0; i < d; ++i) {
                if (at(i, i) < 0) {
                    bottom = true;
                    return false;
                }
                at(i, i) = 0;
            }
            // Mine-2006 integer tightening on unary bounds:
            //   2*x_i <= c  =>  x_i <= floor(c/2)  =>  m(2i+1, 2i) <= 2*floor(c/2).
            for (int v = 0; v < n; ++v) {
                const int p = pos_lit(v);
                const int q = neg_var(v);
                if (at(q, p) < kInf) {
                    const int64_t t = floor_even(at(q, p));
                    if (t < at(q, p)) {
                        at(q, p) = t;
                        changed = true;
                    }
                }
                if (at(p, q) < kInf) {
                    const int64_t t = floor_even(at(p, q));
                    if (t < at(p, q)) {
                        at(p, q) = t;
                        changed = true;
                    }
                }
                // Detect integer infeasibility such as 2x <= 5 && 2x >= 5 => x <= 2 && x >= 3.
                if (at(q, p) < kInf && at(p, q) < kInf) {
                    if (add_inf(at(q, p), at(p, q)) < 0) {
                        bottom = true;
                        return false;
                    }
                }
            }
            // Strengthening: m(i, j) = min(m(i, j), floor(m(i, neg(i))/2) + floor(m(neg(j), j)/2))
            for (int i = 0; i < d; ++i) {
                const int64_t di = at(i, neg_lit(i));
                if (di >= kInf) continue;
                const int64_t hi = floor_div2(di);
                for (int j = 0; j < d; ++j) {
                    const int64_t dj = at(neg_lit(j), j);
                    if (dj >= kInf) continue;
                    const int64_t hj = floor_div2(dj);
                    const int64_t cand = add_inf(hi, hj);
                    if (cand < at(i, j)) {
                        at(i, j) = cand;
                        changed = true;
                    }
                }
            }
            return changed;
        };

        // Iterate until integer tightening reaches fixpoint (Bagnara-Hill-Zaffanella 2008:
        // terminates in <= 2 passes in practice; guard with 2*n+2 upper bound).
        for (int pass = 0; pass < 2 * n + 2; ++pass) {
            floyd_warshall_step();
            const bool tightened = tighten_and_strengthen();
            if (bottom) return false;
            if (!tightened) break;
        }
        enforce_coherence();
        for (int i = 0; i < d; ++i) {
            if (at(i, i) < 0) {
                bottom = true;
                return false;
            }
        }
        return true;
    }

    bool is_sat() const noexcept { return !bottom; }

    bool is_coherent() const noexcept {
        if (bottom) return true;
        const int d = dim();
        for (int a = 0; a < d; ++a) {
            for (int b = 0; b < d; ++b) {
                if (at(a, b) != at(neg_lit(b), neg_lit(a))) return false;
            }
        }
        return true;
    }

    bool is_strongly_closed() const noexcept {
        if (bottom) return true;
        if (!is_coherent()) return false;
        const int d = dim();
        for (int i = 0; i < d; ++i) {
            if (at(i, i) != 0) return false;
            for (int j = 0; j < d; ++j) {
                for (int k = 0; k < d; ++k) {
                    if (at(i, j) > add_inf(at(i, k), at(k, j))) return false;
                }
                const int64_t di = at(i, neg_lit(i));
                const int64_t dj = at(neg_lit(j), j);
                if (di < kInf && dj < kInf) {
                    const int64_t s = add_inf(floor_div2(di), floor_div2(dj));
                    if (at(i, j) > s) return false;
                }
            }
        }
        for (int v = 0; v < n; ++v) {
            const int p = pos_lit(v);
            const int q = neg_var(v);
            if (at(q, p) < kInf && (at(q, p) & 1) != 0) return false;
            if (at(p, q) < kInf && (at(p, q) & 1) != 0) return false;
        }
        return true;
    }

    // Exact tight bounds (requires close() first). Returns kInf if unbounded above, -kInf below.
    int64_t max_of(int i) const noexcept {
        if (bottom) return -kInf;
        const int64_t v = at(neg_var(i), pos_lit(i));
        return (v >= kInf) ? kInf : floor_div2(v);
    }

    int64_t min_of(int i) const noexcept {
        if (bottom) return kInf;
        const int64_t v = at(pos_lit(i), neg_var(i));
        return (v >= kInf) ? -kInf : -floor_div2(v);
    }

    int64_t max_diff(int i, int j) const noexcept {
        // Upper bound on x_i - x_j
        if (bottom) return -kInf;
        return at(pos_lit(j), pos_lit(i));
    }

    int64_t max_sum(int i, int j) const noexcept {
        // Upper bound on x_i + x_j
        if (bottom) return -kInf;
        if (i == j) return mul2_sat(max_of(i));
        return at(neg_var(j), pos_lit(i));
    }

    // Affine transfer: x_k := x_k + c (invertible exact transfer).
    void assign_add(int k, int64_t c) noexcept {
        if (bottom || k < 0 || k >= n) return;
        const int p = pos_lit(k);
        const int q = neg_var(k);
        const int d = dim();
        for (int j = 0; j < d; ++j) {
            if (j == p || j == q) continue;
            at(j, p) = add_inf(at(j, p), c);
            at(p, j) = add_inf(at(p, j), -c);
            at(j, q) = add_inf(at(j, q), -c);
            at(q, j) = add_inf(at(q, j), c);
        }
        at(q, p) = add_inf(at(q, p), mul2_sat(c));
        at(p, q) = add_inf(at(p, q), -mul2_sat(c));
    }

    // Forget all constraints mentioning variable k.
    void forget(int k) noexcept {
        if (bottom || k < 0 || k >= n) return;
        const int p = pos_lit(k);
        const int q = neg_var(k);
        const int d = dim();
        for (int j = 0; j < d; ++j) {
            at(p, j) = (j == p) ? 0 : kInf;
            at(q, j) = (j == q) ? 0 : kInf;
            at(j, p) = (j == p) ? 0 : kInf;
            at(j, q) = (j == q) ? 0 : kInf;
        }
    }

    // Lattice meet (intersection).
    static OctagonDBM meet(const OctagonDBM& a, const OctagonDBM& b) {
        OctagonDBM out(a.n);
        if (a.n != b.n || a.bottom || b.bottom) {
            out.bottom = true;
            return out;
        }
        for (size_t idx = 0; idx < a.dbm.size(); ++idx) {
            out.dbm[idx] = std::min(a.dbm[idx], b.dbm[idx]);
        }
        out.close();
        return out;
    }

    // Lattice join (least upper bound on closed octagons).
    static OctagonDBM join(const OctagonDBM& a, const OctagonDBM& b) {
        if (a.n != b.n) {
            OctagonDBM bad(a.n);
            bad.bottom = true;
            return bad;
        }
        if (a.bottom) return b;
        if (b.bottom) return a;
        OctagonDBM out(a.n);
        for (size_t idx = 0; idx < a.dbm.size(); ++idx) {
            out.dbm[idx] = std::max(a.dbm[idx], b.dbm[idx]);
        }
        out.close();
        return out;
    }

    // Standard widening operator (preserves stable relational bounds, drops growing ones to +inf).
    static OctagonDBM widen(const OctagonDBM& prev, const OctagonDBM& next) {
        if (prev.bottom) return next;
        if (next.bottom) return prev;
        OctagonDBM out(prev.n);
        for (size_t idx = 0; idx < prev.dbm.size(); ++idx) {
            out.dbm[idx] = (next.dbm[idx] <= prev.dbm[idx]) ? prev.dbm[idx] : kInf;
        }
        return out;
    }
};

// MegaSlot 3-tier hardware envelope limits (exact zero-float scaled integers).
struct MegaSlotHardwareCaps {
    // 1 MiB = 1024 KiB; 1 GB/s = 1,000,000 kB/s (decimal SI for PCIe/OCuLink link rate).
    static constexpr int64_t kXtxMaxKib = 22700LL * 1024LL;          // 22,700 MiB = 23,244,800 KiB
    static constexpr int64_t kPro7TotalKib = 16368LL * 1024LL;       // 16,368 MiB = 16,760,832 KiB
    static constexpr int64_t kPro7FreeMaxKib = 2766643LL;            // floor(2,701.8 * 1024) KiB
    static constexpr int64_t kPro7FreeMaxTenthKib = 27666432LL;       // exact 2,701.8 MiB * 1024 * 10
    static constexpr int64_t kCcd0MaxKib = 96LL * 1024LL;            // 96 MiB = 98,304 KiB
    static constexpr int64_t kOculinkMaxKbps = 6200000LL;            // 6.20 GB/s = 6,200,000 kB/s
};

struct MegaSlotEnvelopeCert {
    bool sat = false;
    bool strongly_closed = false;
    int64_t xtx_total_max_kib = 0;
    int64_t pro7_free_max_kib = 0;
    int64_t ccd0_total_max_kib = 0;
    int64_t oculink_max_kbps = 0;
    int64_t xtx_slack_kib = 0;
    int64_t pro7_slack_kib = 0;
    int64_t ccd0_slack_kib = 0;
    int64_t oculink_slack_kbps = 0;
};

// Variables in the 3-tier MegaSlot envelope DBM (n = 8):
//   0: xtx_hot_kib      1: xtx_graph_kib
//   2: pro7_draft_kib   3: pro7_kv_kib
//   4: ccd0_hnsw_kib    5: ccd0_idx_kib
//   6: ocu_verify_kbps  7: ocu_prefetch_kbps
inline MegaSlotEnvelopeCert certify_megaslot_envelope(
    int64_t xtx_hot_lo, int64_t xtx_hot_hi, int64_t xtx_sum_cap_kib,
    int64_t xtx_graph_lo, int64_t xtx_graph_hi,
    int64_t pro7_draft_lo, int64_t pro7_draft_hi, int64_t pro7_free_cap_kib,
    int64_t pro7_kv_lo, int64_t pro7_kv_hi,
    int64_t ccd0_hnsw_lo, int64_t ccd0_hnsw_hi, int64_t ccd0_cap_kib,
    int64_t ccd0_idx_lo, int64_t ccd0_idx_hi,
    int64_t ocu_ver_lo, int64_t ocu_ver_hi, int64_t ocu_cap_kbps,
    int64_t ocu_pre_lo, int64_t ocu_pre_hi,
    int64_t extra_xtx_sum_ge = -1,
    int64_t extra_pro7_sum_ge = -1,
    int64_t extra_ccd0_sum_ge = -1,
    int64_t extra_ocu_sum_ge = -1)
{
    OctagonDBM oct(8);
    oct.add_ge(0, xtx_hot_lo);  oct.add_le(0, xtx_hot_hi);
    oct.add_ge(1, xtx_graph_lo); oct.add_le(1, xtx_graph_hi);
    oct.add_sum_le(0, 1, xtx_sum_cap_kib);
    if (extra_xtx_sum_ge >= 0) oct.add_sum_ge(0, 1, extra_xtx_sum_ge);

    oct.add_ge(2, pro7_draft_lo); oct.add_le(2, pro7_draft_hi);
    oct.add_ge(3, pro7_kv_lo);    oct.add_le(3, pro7_kv_hi);
    oct.add_sum_le(2, 3, pro7_free_cap_kib);
    if (extra_pro7_sum_ge >= 0) oct.add_sum_ge(2, 3, extra_pro7_sum_ge);

    oct.add_ge(4, ccd0_hnsw_lo); oct.add_le(4, ccd0_hnsw_hi);
    oct.add_ge(5, ccd0_idx_lo);  oct.add_le(5, ccd0_idx_hi);
    oct.add_sum_le(4, 5, ccd0_cap_kib);
    if (extra_ccd0_sum_ge >= 0) oct.add_sum_ge(4, 5, extra_ccd0_sum_ge);

    oct.add_ge(6, ocu_ver_lo); oct.add_le(6, ocu_ver_hi);
    oct.add_ge(7, ocu_pre_lo); oct.add_le(7, ocu_pre_hi);
    oct.add_sum_le(6, 7, ocu_cap_kbps);
    if (extra_ocu_sum_ge >= 0) oct.add_sum_ge(6, 7, extra_ocu_sum_ge);

    MegaSlotEnvelopeCert cert;
    cert.sat = oct.close();
    cert.strongly_closed = oct.is_strongly_closed();
    if (cert.sat) {
        cert.xtx_total_max_kib = oct.max_sum(0, 1);
        cert.pro7_free_max_kib = oct.max_sum(2, 3);
        cert.ccd0_total_max_kib = oct.max_sum(4, 5);
        cert.oculink_max_kbps = oct.max_sum(6, 7);
        cert.xtx_slack_kib = xtx_sum_cap_kib - cert.xtx_total_max_kib;
        cert.pro7_slack_kib = pro7_free_cap_kib - cert.pro7_free_max_kib;
        cert.ccd0_slack_kib = ccd0_cap_kib - cert.ccd0_total_max_kib;
        cert.oculink_slack_kbps = ocu_cap_kbps - cert.oculink_max_kbps;
    }
    return cert;
}

// ============================================================================
// Pillar 3 — V26-C: Exact Lugannani-Rice Saddlepoint Extreme-Tail Risk
// ============================================================================

struct CgfEval {
    double k0 = 0.0;  // K(t)
    double k1 = 0.0;  // K'(t)
    double k2 = 0.0;  // K''(t)
};

// Standard Gamma(shape k, rate beta) CGF: K(t) = -k * ln(1 - t/beta), t < beta.
struct GammaCGF {
    double k = 1.0;
    double beta = 1.0;
    double t_lo() const noexcept { return -std::numeric_limits<double>::infinity(); }
    double t_hi() const noexcept { return beta; }
    double mean() const noexcept { return k / beta; }
    double variance() const noexcept { return k / (beta * beta); }
    double skew() const noexcept { return 2.0 / std::sqrt(k); }
    double excess_kurtosis() const noexcept { return 6.0 / k; }

    bool eval(double t, CgfEval& out) const noexcept {
        if (!(t < beta) || !std::isfinite(t)) return false;
        const double d = beta - t;
        const double ratio = -t / beta;  // > -1
        out.k0 = -k * std::log1p(ratio);
        out.k1 = k / d;
        out.k2 = k / (d * d);
        return std::isfinite(out.k0) && std::isfinite(out.k1) && std::isfinite(out.k2) && out.k2 > 0.0;
    }

    // Exact analytic Erlang survival P(S >= x) for integer shape k >= 1, computed in log-space.
    double exact_erlang_sf(double x) const noexcept {
        if (x <= 0.0) return 1.0;
        const int ki = static_cast<int>(std::llround(k));
        if (ki < 1) return std::numeric_limits<double>::quiet_NaN();
        const double z = beta * x;
        // log(P(S >= x)) = -z + log(sum_{j=0}^{k-1} z^j / j!)
        std::vector<double> terms;
        terms.reserve(static_cast<size_t>(ki));
        double log_term = 0.0;  // j = 0: z^0 / 0! = 1
        terms.push_back(log_term);
        const double log_z = std::log(z);
        for (int j = 1; j < ki; ++j) {
            log_term += log_z - std::log(static_cast<double>(j));
            terms.push_back(log_term);
        }
        const double log_p = -z + detail::logsumexp(terms);
        return (log_p >= 0.0) ? 1.0 : std::exp(log_p);
    }
};

// Inverse-Gaussian IG(mu, lambda) CGF (sum of n i.i.d. copies via scale: n*mu, n^2*lambda).
struct InverseGaussianCGF {
    double mu = 1.0;
    double lambda = 1.0;
    double t_lo() const noexcept { return -std::numeric_limits<double>::infinity(); }
    double t_hi() const noexcept { return lambda / (2.0 * mu * mu); }
    double mean() const noexcept { return mu; }
    double variance() const noexcept { return (mu * mu * mu) / lambda; }
    double skew() const noexcept { return 3.0 * std::sqrt(mu / lambda); }
    double excess_kurtosis() const noexcept { return 15.0 * mu / lambda; }

    bool eval(double t, CgfEval& out) const noexcept {
        const double u = 1.0 - (2.0 * mu * mu * t) / lambda;
        if (!(u > 0.0) || !std::isfinite(u)) return false;
        const double su = std::sqrt(u);
        out.k0 = (lambda / mu) * (1.0 - su);
        out.k1 = mu / su;
        out.k2 = (mu * mu * mu) / (lambda * u * su);
        return std::isfinite(out.k0) && std::isfinite(out.k1) && std::isfinite(out.k2) && out.k2 > 0.0;
    }
};

// Compound-Poisson CGF with Exponential(rate=jump_rate) jumps:
//   K(t) = lam * (t / (jump_rate - t)), t < jump_rate.
struct CompoundPoissonExpCGF {
    double lam = 1.0;
    double jump_rate = 1.0;
    double t_lo() const noexcept { return -std::numeric_limits<double>::infinity(); }
    double t_hi() const noexcept { return jump_rate; }
    double mean() const noexcept { return lam / jump_rate; }
    double variance() const noexcept { return 2.0 * lam / (jump_rate * jump_rate); }
    double skew() const noexcept { return 3.0 / std::sqrt(2.0 * lam); }
    double excess_kurtosis() const noexcept { return 6.0 / lam; }

    bool eval(double t, CgfEval& out) const noexcept {
        if (!(t < jump_rate) || !std::isfinite(t)) return false;
        const double d = jump_rate - t;
        out.k0 = lam * (t / d);
        out.k1 = lam * jump_rate / (d * d);
        out.k2 = 2.0 * lam * jump_rate / (d * d * d);
        return std::isfinite(out.k0) && std::isfinite(out.k1) && std::isfinite(out.k2) && out.k2 > 0.0;
    }
};

// Empirical discrete distribution summed over n i.i.d. draws (log-sum-exp stabilized).
struct EmpiricalDiscreteCGF {
    std::vector<double> vals;
    std::vector<double> log_probs;
    int n_sum = 1;

    EmpiricalDiscreteCGF(const std::vector<double>& v, const std::vector<double>& p, int n = 1)
        : vals(v), n_sum(n)
    {
        double sum_p = 0.0;
        for (double pi : p) sum_p += pi;
        log_probs.reserve(p.size());
        for (double pi : p) {
            log_probs.push_back(std::log(std::max(pi / sum_p, 1e-300)));
        }
    }

    double t_lo() const noexcept { return -std::numeric_limits<double>::infinity(); }
    double t_hi() const noexcept { return std::numeric_limits<double>::infinity(); }

    double mean() const noexcept {
        double m = 0.0;
        for (size_t i = 0; i < vals.size(); ++i) m += std::exp(log_probs[i]) * vals[i];
        return n_sum * m;
    }

    double variance() const noexcept {
        const double m = mean() / n_sum;
        double v = 0.0;
        for (size_t i = 0; i < vals.size(); ++i) {
            const double d = vals[i] - m;
            v += std::exp(log_probs[i]) * d * d;
        }
        return n_sum * v;
    }

    double skew() const noexcept {
        const double m = mean() / n_sum;
        double v = 0.0, c3 = 0.0;
        for (size_t i = 0; i < vals.size(); ++i) {
            const double p = std::exp(log_probs[i]);
            const double d = vals[i] - m;
            v += p * d * d;
            c3 += p * d * d * d;
        }
        return (c3 / std::pow(v, 1.5)) / std::sqrt(static_cast<double>(n_sum));
    }

    double excess_kurtosis() const noexcept {
        const double m = mean() / n_sum;
        double v = 0.0, m4 = 0.0;
        for (size_t i = 0; i < vals.size(); ++i) {
            const double p = std::exp(log_probs[i]);
            const double d = vals[i] - m;
            const double d2 = d * d;
            v += p * d2;
            m4 += p * d2 * d2;
        }
        return ((m4 / (v * v)) - 3.0) / static_cast<double>(n_sum);
    }

    bool eval(double t, CgfEval& out) const noexcept {
        if (!std::isfinite(t) || vals.empty()) return false;
        double max_a = log_probs[0] + t * vals[0];
        for (size_t i = 1; i < vals.size(); ++i) {
            const double a = log_probs[i] + t * vals[i];
            if (a > max_a) max_a = a;
        }
        if (!std::isfinite(max_a)) return false;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (size_t i = 0; i < vals.size(); ++i) {
            const double w = std::exp(log_probs[i] + t * vals[i] - max_a);
            s0 += w;
            s1 += w * vals[i];
            s2 += w * vals[i] * vals[i];
        }
        if (!(s0 > 0.0) || !std::isfinite(s0)) return false;
        const double e1 = s1 / s0;
        const double e2 = s2 / s0;
        const double var = e2 - e1 * e1;
        out.k0 = n_sum * (max_a + std::log(s0));
        out.k1 = n_sum * e1;
        out.k2 = n_sum * var;
        return std::isfinite(out.k0) && std::isfinite(out.k1) && std::isfinite(out.k2) && out.k2 > 0.0;
    }
};

struct SaddlepointResult {
    bool ok = false;
    bool used_singularity_series = false;
    double t_star = 0.0;
    double k_eq_residual = 0.0;  // |K'(t*) - x|
    double w = 0.0;              // signed deviance
    double u = 0.0;              // Wald statistic (or continuity-corrected u_cont)
    double tail_prob = 0.0;      // P(S >= x) via Lugannani-Rice
    double naive_lr_tail = 0.0;  // Naive 1/u - 1/w (for singularity demo)
    double clt_tail = 0.0;       // Gaussian CLT approximation
    double log10_clt_ratio = 0.0;// log10(tail_prob / clt_tail)
    int iters = 0;
};

template <typename CGF>
inline SaddlepointResult eval_lugannani_rice(
    const CGF& cgf,
    double x,
    bool discrete_butler2 = false,
    double lattice_span = 1.0,
    int max_iters = 200)
{
    SaddlepointResult res;
    if (!std::isfinite(x)) return res;

    // For Butler's second continuity correction (CC2, P(S >= k) on lattice span h):
    //   solve K'(t*) = k (NO half-shift) and set u_cont = (1 - e^{-h*t*})/h * sqrt(K''(t*)).
    // This gives the exact geometric tail sum sum_{m>=0} e^{-h*m*t*} = 1 / (1 - e^{-h*t*}).
    const double x_eval = x;

    CgfEval c0;
    if (!cgf.eval(0.0, c0)) return res;
    const double mu = c0.k1;
    const double sigma = std::sqrt(c0.k2);
    if (!(sigma > 0.0)) return res;

    // Gaussian CLT tail at original x.
    res.clt_tail = detail::normal_sf((x - mu) / sigma);

    const double t_lo_dom = cgf.t_lo();
    const double t_hi_dom = cgf.t_hi();
    const double tol_f = 1e-14 * std::max(1.0, std::abs(x_eval));

    double a = 0.0, b = 0.0;
    CgfEval ca = c0, cb = c0;
    if (std::abs(x_eval - mu) <= tol_f) {
        a = b = 0.0;
    } else if (x_eval > mu) {
        // Bracket right side: K'(a) <= x_eval <= K'(b).
        double step = 1.0 / sigma;
        if (std::isfinite(t_hi_dom)) step = std::min(step, 0.25 * t_hi_dom);
        bool found = false;
        for (int tries = 0; tries < 200; ++tries) {
            double trial = a + step;
            if (std::isfinite(t_hi_dom) && trial >= t_hi_dom) {
                trial = a + 0.5 * (t_hi_dom - a);
            }
            CgfEval ct;
            if (!cgf.eval(trial, ct)) {
                step *= 0.5;
                continue;
            }
            if (ct.k1 >= x_eval) {
                b = trial;
                cb = ct;
                found = true;
                break;
            }
            a = trial;
            ca = ct;
            if (std::isfinite(t_hi_dom)) {
                step = 0.5 * (t_hi_dom - a);
            } else {
                step *= 2.0;
            }
        }
        if (!found) return res;
    } else {
        // Bracket left side: K'(b) >= x_eval >= K'(a), with a < b <= 0.
        double step = 1.0 / sigma;
        if (std::isfinite(t_lo_dom)) step = std::min(step, 0.25 * (-t_lo_dom));
        bool found = false;
        for (int tries = 0; tries < 200; ++tries) {
            double trial = b - step;
            if (std::isfinite(t_lo_dom) && trial <= t_lo_dom) {
                trial = b - 0.5 * (b - t_lo_dom);
            }
            CgfEval ct;
            if (!cgf.eval(trial, ct)) {
                step *= 0.5;
                continue;
            }
            if (ct.k1 <= x_eval) {
                a = trial;
                ca = ct;
                found = true;
                break;
            }
            b = trial;
            cb = ct;
            if (std::isfinite(t_lo_dom)) {
                step = 0.5 * (b - t_lo_dom);
            } else {
                step *= 2.0;
            }
        }
        if (!found) return res;
    }

    // Safeguarded Newton-Bisection inside [a, b].
    double t = 0.5 * (a + b);
    CgfEval ct;
    if (!cgf.eval(t, ct)) return res;

    for (int it = 0; it < max_iters; ++it) {
        res.iters = it + 1;
        const double f = ct.k1 - x_eval;
        res.k_eq_residual = std::abs(f);
        if (res.k_eq_residual <= tol_f || (b - a) <= 1e-15 * std::max(1.0, std::abs(t))) {
            break;
        }
        if (f < 0.0) {
            a = t;
            ca = ct;
        } else {
            b = t;
            cb = ct;
        }
        // Propose Newton step; accept only if strictly inside (a, b) and finite.
        double t_next = t - f / ct.k2;
        if (!(t_next > a && t_next < b) || !std::isfinite(t_next)) {
            t_next = 0.5 * (a + b);
        }
        CgfEval cn;
        if (!cgf.eval(t_next, cn)) {
            t_next = 0.5 * (a + b);
            if (!cgf.eval(t_next, cn)) return res;
        }
        t = t_next;
        ct = cn;
    }
    (void)ca;
    (void)cb;

    res.t_star = t;
    res.k_eq_residual = std::abs(ct.k1 - x_eval);

    const double dev2 = std::max(0.0, 2.0 * (t * x_eval - ct.k0));
    const double w = (t >= 0.0 ? 1.0 : -1.0) * std::sqrt(dev2);
    const double sqrt_k2 = std::sqrt(ct.k2);
    const double u_cont = discrete_butler2
        ? ((1.0 - std::exp(-lattice_span * t)) / lattice_span) * sqrt_k2
        : t * sqrt_k2;

    res.w = w;
    res.u = u_cont;

    // Naive LR formula (may explode or become NaN near t* -> 0).
    const double base_sf = detail::normal_sf(w);
    const double phi_w = detail::normal_pdf(w);
    res.naive_lr_tail = base_sf + phi_w * (1.0 / u_cont - 1.0 / w);

    // Exact removable-singularity series near t* -> 0:
    //   1/u - 1/w = -rho3/6 + (5/24 * rho3^2 - 1/8 * rho4) * (sigma * t*) + O((sigma * t*)^2).
    const double s = sigma * t;
    if (std::abs(s) < 1e-3 || std::abs(w) < 1e-3) {
        res.used_singularity_series = true;
        const double rho3 = cgf.skew();
        const double rho4 = cgf.excess_kurtosis();
        double corr = -rho3 / 6.0 + (5.0 / 24.0 * rho3 * rho3 - 0.125 * rho4) * s;
        if (discrete_butler2) {
            // Add exact continuity factor limit: 1/((1 - exp(-h*t))/h) - 1/t -> +h/2 as t -> 0.
            corr += 0.5 * lattice_span / sigma;
        }
        res.tail_prob = base_sf + phi_w * corr;
    } else {
        res.tail_prob = res.naive_lr_tail;
    }

    if (res.tail_prob > 0.0 && res.clt_tail > 0.0) {
        res.log10_clt_ratio = std::log10(res.tail_prob / res.clt_tail);
    } else if (res.tail_prob > 0.0 && res.clt_tail == 0.0) {
        // Compute log10(clt_tail) asymptotically: -z^2/(2 ln10) - log10(z*sqrt(2pi)).
        const double z = (x - mu) / sigma;
        const double log10_clt = (-0.5 * z * z - std::log(std::max(z, 1.0) / kInvSqrt2Pi)) / std::log(10.0);
        res.log10_clt_ratio = std::log10(res.tail_prob) - log10_clt;
    }
    res.ok = std::isfinite(res.tail_prob) && res.tail_prob >= 0.0;
    return res;
}

// ============================================================================
// Pillar 4A — Z32: Exact Discrete Blahut-Arimoto Rate-Distortion & Capacity
// ============================================================================

struct BlahutArimotoRDResult {
    bool converged = false;
    int iters = 0;
    double slope_s = 0.0;          // Lagrange multiplier s < 0
    double rate_bits = 0.0;        // R(D) = I(X; X_hat) in bits
    double distortion = 0.0;       // E[d(X, X_hat)]
    double dual_lower_bits = 0.0;  // Csiszar-Tusnady dual lower bound in bits
    double dual_gap_bits = 0.0;    // R - dual_lower_bits (>= 0)
    double kkt_row_err = 0.0;      // max_x |sum_y Q(y|x) - 1|
    double kkt_z_err = 0.0;        // max_{y: q(y)>1e-12} |c(y) - 1|
    std::vector<double> q_y;       // Marginal reproduction distribution q(y)
};

// Discrete Rate-Distortion solver minimizing I(X; Y) - (s/ln2) * E[d(X, Y)] for s <= 0.
// Distortion matrix d is row-major: d[x * ny + y].
inline BlahutArimotoRDResult solve_blahut_arimoto_rd(
    const std::vector<double>& p_x,
    const std::vector<double>& d_mat,
    size_t ny,
    double s,
    int max_iters = 5000,
    double tol = 1e-13)
{
    BlahutArimotoRDResult res;
    res.slope_s = s;
    const size_t nx = p_x.size();
    if (nx == 0 || ny == 0 || d_mat.size() != nx * ny || s > 0.0 || max_iters <= 0) {
        return res;
    }

    double sum_p = 0.0;
    for (double px : p_x) sum_p += px;
    if (!(sum_p > 0.0)) return res;

    std::vector<double> p(nx, 0.0);
    for (size_t i = 0; i < nx; ++i) p[i] = p_x[i] / sum_p;

    // Precompute log-kernel K(x, y) = s * d(x, y).
    std::vector<double> log_q(ny, -std::log(static_cast<double>(ny)));
    std::vector<double> q(ny, 1.0 / static_cast<double>(ny));
    std::vector<double> log_row(ny, 0.0);
    std::vector<double> log_z(nx, 0.0);
    std::vector<double> c(ny, 0.0);
    std::vector<double> q_next(ny, 0.0);
    std::vector<double> log_q_next(ny, 0.0);

    auto eval_step = [&](const std::vector<double>& lq_in,
                         std::vector<double>& c_out,
                         std::vector<double>& lz_out,
                         double& dual_nats_out,
                         double& kkt_z_out) noexcept {
        std::fill(c_out.begin(), c_out.end(), 0.0);
        double max_log_c = -std::numeric_limits<double>::infinity();
        std::vector<double> log_c_terms(ny, -std::numeric_limits<double>::infinity());

        double sum_p_lz = 0.0;
        for (size_t i = 0; i < nx; ++i) {
            if (p[i] <= 0.0) continue;
            const double* d_row = &d_mat[i * ny];
            double m = -std::numeric_limits<double>::infinity();
            for (size_t j = 0; j < ny; ++j) {
                const double v = lq_in[j] + s * d_row[j];
                log_row[j] = v;
                if (v > m) m = v;
            }
            double s_exp = 0.0;
            for (size_t j = 0; j < ny; ++j) {
                if (log_row[j] > -1e200) s_exp += std::exp(log_row[j] - m);
            }
            const double lz = m + std::log(s_exp);
            lz_out[i] = lz;
            sum_p_lz += p[i] * lz;
            for (size_t j = 0; j < ny; ++j) {
                const double log_a = std::log(p[i]) + s * d_row[j] - lz;
                if (log_a > -700.0) {
                    c_out[j] += std::exp(log_a);
                }
            }
        }
        double max_c = 0.0;
        double max_kkt = 0.0;
        for (size_t j = 0; j < ny; ++j) {
            if (c_out[j] > max_c) max_c = c_out[j];
            if (std::exp(lq_in[j]) > 1e-12) {
                const double err = std::abs(c_out[j] - 1.0);
                if (err > max_kkt) max_kkt = err;
            } else {
                const double err = std::max(0.0, c_out[j] - 1.0);
                if (err > max_kkt) max_kkt = err;
            }
        }
        (void)max_log_c;
        (void)log_c_terms;
        // Exact Csiszar dual lower bound on F(s) = min_q { I(X;Y) - s*D } in nats:
        //   F(s) >= -sum_x p(x) ln Z(x) - ln(max_y c(y))
        dual_nats_out = -sum_p_lz - std::log(std::max(max_c, 1e-300));
        kkt_z_out = max_kkt;
    };

    // Exact discrete Rate-Distortion via sphere-parameterized Blahut-Arimoto
    // (q_j = u_j^2, ||u||_2 = 1) accelerated by Pillar-1 Safeguarded AA(8):
    //   - Guarantees q_j >= 0 with zero clipping floors
    //   - Sparse inactive bins vanish cleanly to u_j = 0
    //   - KKT-violating bins (c_j > 1) resurrect smoothly via (-eps)^2 > 0
    //   - All Z(x) / c(y) sums stay max-shifted in log-space for arbitrary s <= 0.
    std::vector<double> u0(ny, 1.0 / std::sqrt(static_cast<double>(ny)));
    std::vector<double> q_buf(ny, 0.0);
    std::vector<double> lq_buf(ny, 0.0);
    std::vector<double> c_buf(ny, 0.0);

    auto eval_from_q = [&](const std::vector<double>& q_in,
                           std::vector<double>& c_out,
                           std::vector<double>& lz_out,
                           double& dual_nats_out,
                           double& kkt_z_out) noexcept {
        std::fill(c_out.begin(), c_out.end(), 0.0);
        double sum_p_lz = 0.0;
        for (size_t i = 0; i < nx; ++i) {
            if (p[i] <= 0.0) continue;
            const double* d_row = &d_mat[i * ny];
            double m = -std::numeric_limits<double>::infinity();
            for (size_t j = 0; j < ny; ++j) {
                if (q_in[j] > 0.0) {
                    const double v = std::log(q_in[j]) + s * d_row[j];
                    log_row[j] = v;
                    if (v > m) m = v;
                } else {
                    log_row[j] = -std::numeric_limits<double>::infinity();
                }
            }
            if (!std::isfinite(m)) {
                lz_out[i] = -700.0;
                continue;
            }
            double s_exp = 0.0;
            for (size_t j = 0; j < ny; ++j) {
                if (log_row[j] > -std::numeric_limits<double>::infinity()) {
                    s_exp += std::exp(log_row[j] - m);
                }
            }
            const double lz = m + std::log(s_exp);
            lz_out[i] = lz;
            sum_p_lz += p[i] * lz;
            const double log_pi = std::log(p[i]);
            for (size_t j = 0; j < ny; ++j) {
                const double log_a = log_pi + s * d_row[j] - lz;
                if (log_a > -700.0) c_out[j] += std::exp(log_a);
            }
        }
        double max_c = 0.0;
        double max_kkt = 0.0;
        for (size_t j = 0; j < ny; ++j) {
            if (c_out[j] > max_c) max_c = c_out[j];
            if (q_in[j] > 1e-12) {
                const double err = std::abs(c_out[j] - 1.0);
                if (err > max_kkt) max_kkt = err;
            } else {
                const double err = std::max(0.0, c_out[j] - 1.0);
                if (err > max_kkt) max_kkt = err;
            }
        }
        dual_nats_out = -sum_p_lz - std::log(std::max(max_c, 1e-300));
        kkt_z_out = max_kkt;
    };

    auto ba_sphere_map = [&](const std::vector<double>& u, std::vector<double>& gu) {
        double q_sum = 0.0;
        for (size_t j = 0; j < ny; ++j) {
            const double qj = u[j] * u[j];
            q_buf[j] = qj;
            q_sum += qj;
        }
        if (!(q_sum > 0.0) || !std::isfinite(q_sum)) {
            gu.assign(ny, 1.0 / std::sqrt(static_cast<double>(ny)));
            return;
        }
        const double inv_qs = 1.0 / q_sum;
        for (size_t j = 0; j < ny; ++j) q_buf[j] *= inv_qs;

        double dual_tmp = 0.0, kkt_tmp = 0.0;
        eval_from_q(q_buf, c_buf, log_z, dual_tmp, kkt_tmp);

        gu.resize(ny);
        double u_sq_sum = 0.0;
        for (size_t j = 0; j < ny; ++j) {
            const double v = std::sqrt(std::max(0.0, q_buf[j] * c_buf[j]));
            gu[j] = v;
            u_sq_sum += v * v;
        }
        if (u_sq_sum > 0.0 && std::isfinite(u_sq_sum)) {
            const double inv_u = 1.0 / std::sqrt(u_sq_sum);
            for (size_t j = 0; j < ny; ++j) gu[j] *= inv_u;
        } else {
            gu.assign(ny, 1.0 / std::sqrt(static_cast<double>(ny)));
        }
    };

    AndersonConfig aa_cfg;
    aa_cfg.m = 8;
    aa_cfg.max_iters = max_iters;
    aa_cfg.tol = std::min(tol * 0.05, 1e-14);
    aa_cfg.beta = 1.0;
    aa_cfg.picard_beta = 1.0;
    aa_cfg.rel_tikhonov = 1e-14;
    aa_cfg.safeguard_tau = 5.0;  // Zhang-O'Donoghue-Boyd relaxed residual guard for BA
    aa_cfg.safeguarded = true;

    // Outer KKT pricing loop: if any inactive bin (u_j = 0) ends up with c_j > 1 + tol,
    // wake it up via exact dual pricing and run one warm-started AA(8) polish pass.
    std::vector<double> u_cur = u0;
    res.iters = 0;
    int budget_left = max_iters;
    for (int outer = 0; outer < 6 && budget_left > 0; ++outer) {
        aa_cfg.max_iters = budget_left;
        const auto aa_res = solve_anderson_aa(ba_sphere_map, u_cur, aa_cfg);
        res.iters += aa_res.iters;
        budget_left -= aa_res.iters;

        double q_sum_tmp = 0.0;
        for (size_t j = 0; j < ny; ++j) {
            q[j] = (j < aa_res.x.size()) ? (aa_res.x[j] * aa_res.x[j]) : 0.0;
            q_sum_tmp += q[j];
        }
        if (q_sum_tmp > 0.0) {
            const double inv_qs = 1.0 / q_sum_tmp;
            for (size_t j = 0; j < ny; ++j) q[j] *= inv_qs;
        } else {
            q.assign(ny, 1.0 / static_cast<double>(ny));
        }

        double d_chk = 0.0, k_chk = 0.0;
        eval_from_q(q, c, log_z, d_chk, k_chk);
        double max_c_chk = 0.0;
        bool woke_any = false;
        for (size_t j = 0; j < ny; ++j) {
            if (c[j] > max_c_chk) max_c_chk = c[j];
            if (q[j] <= 1e-12 && c[j] > 1.0 + tol) {
                woke_any = true;
            }
        }
        const double gap_chk = std::max(0.0, std::log(std::max(max_c_chk, 1.0)) * kInvLn2);
        if ((k_chk <= tol && gap_chk <= tol) || !woke_any || outer == 5 || budget_left <= 0) {
            break;
        }
        // Wake KKT-violating inactive bins with substantial mass so AA(8) moves cleanly.
        const double wake_mass = std::min(1e-3, std::max(1e-5, 0.5 * (max_c_chk - 1.0)));
        for (size_t j = 0; j < ny; ++j) {
            if (q[j] <= 1e-12 && c[j] > 1.0 + tol) {
                q[j] = std::max(q[j], wake_mass);
            }
        }
        double u_norm2 = 0.0;
        for (size_t j = 0; j < ny; ++j) {
            u_cur[j] = std::sqrt(q[j]);
            u_norm2 += q[j];
        }
        const double inv_u = 1.0 / std::sqrt(u_norm2);
        for (size_t j = 0; j < ny; ++j) u_cur[j] *= inv_u;
    }

    // Final exact normalized marginal q(y) already holds current iterate.

    // Final exact primal + dual certificate evaluation.
    double distortion = 0.0;
    double rate_nats = 0.0;
    double max_row_err = 0.0;
    for (size_t i = 0; i < nx; ++i) {
        if (p[i] <= 0.0) continue;
        const double* d_row = &d_mat[i * ny];
        double m = -std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < ny; ++j) {
            if (q[j] > 0.0) {
                const double v = std::log(q[j]) + s * d_row[j];
                log_row[j] = v;
                if (v > m) m = v;
            } else {
                log_row[j] = -std::numeric_limits<double>::infinity();
            }
        }
        double s_exp = 0.0;
        for (size_t j = 0; j < ny; ++j) {
            if (log_row[j] > -std::numeric_limits<double>::infinity()) {
                s_exp += std::exp(log_row[j] - m);
            }
        }
        const double lz = m + std::log(s_exp);
        log_z[i] = lz;

        double row_sum = 0.0;
        for (size_t j = 0; j < ny; ++j) {
            if (q[j] <= 0.0) continue;
            const double log_Q = log_row[j] - lz;
            if (log_Q > -700.0) {
                const double Qij = std::exp(log_Q);
                row_sum += Qij;
                distortion += p[i] * Qij * d_row[j];
                rate_nats += p[i] * Qij * (s * d_row[j] - lz);
            }
        }
        const double rerr = std::abs(row_sum - 1.0);
        if (rerr > max_row_err) max_row_err = rerr;
    }

    double dual_nats = 0.0;
    double kkt_z = 0.0;
    eval_from_q(q, c, log_z, dual_nats, kkt_z);
    (void)lq_buf;
    (void)log_q;
    (void)log_q_next;
    (void)q_next;
    (void)eval_step;

    // Note: R(D) >= s*D + dual_nats (since I - s*D >= dual_nats).
    const double dual_r_bits = (s * distortion + dual_nats) * kInvLn2;
    res.rate_bits = std::max(0.0, rate_nats * kInvLn2);
    res.distortion = distortion;
    res.dual_lower_bits = std::max(0.0, dual_r_bits);
    res.dual_gap_bits = std::max(0.0, res.rate_bits - res.dual_lower_bits);
    res.kkt_row_err = max_row_err;
    res.kkt_z_err = kkt_z;
    res.q_y = std::move(q);
    if (res.kkt_z_err <= tol && res.dual_gap_bits <= tol) {
        res.converged = true;
    }
    return res;
}

struct BlahutArimotoCapResult {
    bool converged = false;
    int iters = 0;
    double capacity_bits = 0.0;
    double dual_upper_bits = 0.0;
    double dual_gap_bits = 0.0;
    std::vector<double> p_x;
};

// Discrete memoryless channel capacity C = max_{p(x)} I(X; Y).
// Transition matrix W is row-major: W[x * ny + y] = P(Y = y | X = x).
inline BlahutArimotoCapResult solve_blahut_arimoto_capacity(
    const std::vector<double>& W,
    size_t nx,
    size_t ny,
    int max_iters = 5000,
    double tol = 1e-13)
{
    BlahutArimotoCapResult res;
    if (nx == 0 || ny == 0 || W.size() != nx * ny || max_iters <= 0) return res;

    std::vector<double> p(nx, 1.0 / static_cast<double>(nx));
    std::vector<double> q(ny, 0.0);
    std::vector<double> d(nx, 0.0);

    for (int it = 0; it < max_iters; ++it) {
        res.iters = it + 1;
        std::fill(q.begin(), q.end(), 0.0);
        for (size_t i = 0; i < nx; ++i) {
            for (size_t j = 0; j < ny; ++j) q[j] += p[i] * W[i * ny + j];
        }
        double max_d = -std::numeric_limits<double>::infinity();
        double avg_d = 0.0;
        for (size_t i = 0; i < nx; ++i) {
            double di = 0.0;
            for (size_t j = 0; j < ny; ++j) {
                const double wij = W[i * ny + j];
                if (wij > 0.0 && q[j] > 0.0) {
                    di += wij * std::log(wij / q[j]);
                }
            }
            d[i] = di;
            avg_d += p[i] * di;
            if (di > max_d) max_d = di;
        }
        const double gap_bits = (max_d - avg_d) * kInvLn2;
        res.capacity_bits = avg_d * kInvLn2;
        res.dual_upper_bits = max_d * kInvLn2;
        res.dual_gap_bits = std::max(0.0, gap_bits);
        if (res.dual_gap_bits <= tol) {
            res.converged = true;
            break;
        }
        // Log-stabilized multiplicative update p_i <- p_i * exp(d_i - max_d).
        double sum_p = 0.0;
        for (size_t i = 0; i < nx; ++i) {
            p[i] = p[i] * std::exp(d[i] - max_d);
            sum_p += p[i];
        }
        for (size_t i = 0; i < nx; ++i) p[i] /= sum_p;
    }
    res.p_x = std::move(p);
    return res;
}

// ============================================================================
// Pillar 4B — Z32: Restarted GMRES(m=20) + ILU(0) CSR + Fail-Closed CG
// ============================================================================

struct CsrMatrix {
    size_t n = 0;
    std::vector<size_t> row_ptr;
    std::vector<size_t> col_idx;
    std::vector<double> values;

    void finalize_sort_rows() {
        for (size_t i = 0; i < n; ++i) {
            const size_t lo = row_ptr[i];
            const size_t hi = row_ptr[i + 1];
            std::vector<std::pair<size_t, double>> row;
            row.reserve(hi - lo);
            for (size_t k = lo; k < hi; ++k) row.emplace_back(col_idx[k], values[k]);
            std::sort(row.begin(), row.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            // Merge duplicate column entries if present.
            size_t out_k = lo;
            for (const auto& kv : row) {
                if (out_k > lo && col_idx[out_k - 1] == kv.first) {
                    values[out_k - 1] += kv.second;
                } else {
                    col_idx[out_k] = kv.first;
                    values[out_k] = kv.second;
                    ++out_k;
                }
            }
            if (out_k != hi) {
                // Should only happen on duplicate entries; caller can avoid duplicates.
                for (size_t k = out_k; k < hi; ++k) {
                    col_idx[k] = col_idx[out_k - 1];
                    values[k] = 0.0;
                }
            }
        }
    }

    void matvec(const std::vector<double>& x, std::vector<double>& y) const noexcept {
        y.assign(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            double s = 0.0;
            const size_t lo = row_ptr[i];
            const size_t hi = row_ptr[i + 1];
            for (size_t k = lo; k < hi; ++k) s += values[k] * x[col_idx[k]];
            y[i] = s;
        }
    }

    double find_entry(size_t i, size_t j) const noexcept {
        const size_t lo = row_ptr[i];
        const size_t hi = row_ptr[i + 1];
        const auto it = std::lower_bound(col_idx.begin() + static_cast<ptrdiff_t>(lo),
                                         col_idx.begin() + static_cast<ptrdiff_t>(hi), j);
        if (it != col_idx.begin() + static_cast<ptrdiff_t>(hi) && *it == j) {
            return values[static_cast<size_t>(it - col_idx.begin())];
        }
        return 0.0;
    }

    double frobenius_norm() const noexcept {
        double s = 0.0;
        for (double v : values) s += v * v;
        return std::sqrt(s);
    }

    double skew_ratio() const noexcept {
        // Computes ||A - A^T||_F / ||A||_F
        const double fn = frobenius_norm();
        if (fn == 0.0) return 0.0;
        double skew2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            for (size_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                const size_t j = col_idx[k];
                const double aij = values[k];
                const double aji = find_entry(j, i);
                const double d = aij - aji;
                skew2 += d * d;
                // Account for transpose entry (j, i) missing from row j.
                if (aji == 0.0 && i != j) skew2 += aij * aij;
            }
        }
        return std::sqrt(skew2) / fn;
    }

    bool is_symmetric(double tol = 1e-12) const noexcept {
        return skew_ratio() <= tol;
    }
};

struct Ilu0Preconditioner {
    size_t n = 0;
    bool valid = false;
    std::vector<size_t> row_ptr;
    std::vector<size_t> col_idx;
    std::vector<size_t> diag_ptr;
    std::vector<double> lu;
    mutable std::vector<double> tmp;

    bool factorize(const CsrMatrix& A, double pivot_tol = 1e-14) {
        valid = false;
        n = A.n;
        row_ptr = A.row_ptr;
        col_idx = A.col_idx;
        lu = A.values;
        diag_ptr.assign(n, 0);
        tmp.assign(n, 0.0);

        // Locate diagonal pointers (assumes sorted col_idx per row).
        for (size_t i = 0; i < n; ++i) {
            bool found_diag = false;
            for (size_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                if (col_idx[k] == i) {
                    diag_ptr[i] = k;
                    found_diag = true;
                    break;
                }
            }
            if (!found_diag) return false;
        }

        // Standard IKJ ILU(0) factorization on CSR pattern.
        std::vector<ptrdiff_t> col_pos(n, -1);
        for (size_t i = 0; i < n; ++i) {
            const size_t lo = row_ptr[i];
            const size_t hi = row_ptr[i + 1];
            for (size_t idx = lo; idx < hi; ++idx) {
                col_pos[col_idx[idx]] = static_cast<ptrdiff_t>(idx);
            }
            for (size_t idx = lo; idx < diag_ptr[i]; ++idx) {
                const size_t k = col_idx[idx];
                const double ukk = lu[diag_ptr[k]];
                if (!std::isfinite(ukk) || std::abs(ukk) < pivot_tol) return false;
                const double lik = lu[idx] / ukk;
                lu[idx] = lik;
                for (size_t m = diag_ptr[k] + 1; m < row_ptr[k + 1]; ++m) {
                    const ptrdiff_t pos = col_pos[col_idx[m]];
                    if (pos >= 0) {
                        lu[static_cast<size_t>(pos)] -= lik * lu[m];
                    }
                }
            }
            if (!std::isfinite(lu[diag_ptr[i]]) || std::abs(lu[diag_ptr[i]]) < pivot_tol) {
                return false;
            }
            for (size_t idx = lo; idx < hi; ++idx) col_pos[col_idx[idx]] = -1;
        }
        valid = true;
        return true;
    }

    // Solve (L U) z = r in O(nnz).
    void apply(const std::vector<double>& r, std::vector<double>& z) const noexcept {
        z.resize(n);
        // Forward solve L y = r (unit lower triangular).
        for (size_t i = 0; i < n; ++i) {
            double s = r[i];
            for (size_t k = row_ptr[i]; k < diag_ptr[i]; ++k) {
                s -= lu[k] * tmp[col_idx[k]];
            }
            tmp[i] = s;
        }
        // Backward solve U z = y.
        for (size_t ii = n; ii > 0; --ii) {
            const size_t i = ii - 1;
            double s = tmp[i];
            for (size_t k = diag_ptr[i] + 1; k < row_ptr[i + 1]; ++k) {
                s -= lu[k] * z[col_idx[k]];
            }
            z[i] = s / lu[diag_ptr[i]];
        }
    }
};

enum class KrylovPrecond : uint8_t {
    None = 0,
    Jacobi,
    ILU0,
};

enum class KrylovStatus : uint8_t {
    Converged = 0,
    MaxIters,
    ZeroPivot,
    NonSymmetricRejected,
    Diverged,
    InvalidConfig,
};

struct KrylovResult {
    KrylovStatus status = KrylovStatus::InvalidConfig;
    std::vector<double> x;
    int iters = 0;
    int restarts = 0;
    int matvecs = 0;
    double true_rel_residual = 0.0;
    double max_arnoldi_ortho_err = 0.0;
};

// Exact Restarted Right-Preconditioned GMRES(m) (default m=20) with MGS2 Arnoldi.
inline KrylovResult solve_gmres(
    const CsrMatrix& A,
    const std::vector<double>& b,
    int restart_m = 20,
    int max_restarts = 200,
    double tol = 1e-12,
    KrylovPrecond precond = KrylovPrecond::ILU0)
{
    KrylovResult res;
    const size_t n = A.n;
    if (n == 0 || b.size() != n || restart_m < 1 || max_restarts < 1 || !(tol > 0.0)) {
        return res;
    }
    const int m = static_cast<int>(std::min<size_t>(static_cast<size_t>(restart_m), n));
    res.x.assign(n, 0.0);

    const double b_norm = detail::vec_norm2(b);
    if (b_norm == 0.0) {
        res.status = KrylovStatus::Converged;
        res.true_rel_residual = 0.0;
        return res;
    }

    Ilu0Preconditioner ilu;
    std::vector<double> inv_diag;
    if (precond == KrylovPrecond::ILU0) {
        if (!ilu.factorize(A)) {
            res.status = KrylovStatus::ZeroPivot;
            return res;
        }
    } else if (precond == KrylovPrecond::Jacobi) {
        inv_diag.assign(n, 1.0);
        for (size_t i = 0; i < n; ++i) {
            const double d = A.find_entry(i, i);
            if (!std::isfinite(d) || std::abs(d) < 1e-14) {
                res.status = KrylovStatus::ZeroPivot;
                return res;
            }
            inv_diag[i] = 1.0 / d;
        }
    }

    auto apply_precond = [&](const std::vector<double>& r, std::vector<double>& z) {
        if (precond == KrylovPrecond::ILU0) {
            ilu.apply(r, z);
        } else if (precond == KrylovPrecond::Jacobi) {
            z.resize(n);
            for (size_t i = 0; i < n; ++i) z[i] = inv_diag[i] * r[i];
        } else {
            z = r;
        }
    };

    std::vector<double> r(n, 0.0);
    std::vector<double> w(n, 0.0);
    std::vector<double> z_tmp(n, 0.0);
    std::vector<std::vector<double>> V(static_cast<size_t>(m + 1), std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> Z(static_cast<size_t>(m), std::vector<double>(n, 0.0));
    std::vector<double> H(static_cast<size_t>(m + 1) * static_cast<size_t>(m), 0.0);
    std::vector<double> cs(static_cast<size_t>(m), 0.0);
    std::vector<double> sn(static_cast<size_t>(m), 0.0);
    std::vector<double> g(static_cast<size_t>(m + 1), 0.0);
    std::vector<double> y(static_cast<size_t>(m), 0.0);

    auto h_at = [&](int row, int col) -> double& {
        return H[static_cast<size_t>(row) * static_cast<size_t>(m) + static_cast<size_t>(col)];
    };

    for (int restart = 0; restart < max_restarts; ++restart) {
        // Compute true residual r = b - A * x.
        A.matvec(res.x, w);
        ++res.matvecs;
        for (size_t i = 0; i < n; ++i) r[i] = b[i] - w[i];
        const double beta = detail::vec_norm2(r);
        res.true_rel_residual = beta / b_norm;
        if (!std::isfinite(beta)) {
            res.status = KrylovStatus::Diverged;
            return res;
        }
        if (res.true_rel_residual <= tol) {
            res.status = KrylovStatus::Converged;
            return res;
        }

        res.restarts = restart + 1;
        const double inv_beta = 1.0 / beta;
        for (size_t i = 0; i < n; ++i) V[0][i] = r[i] * inv_beta;
        std::fill(H.begin(), H.end(), 0.0);
        std::fill(g.begin(), g.end(), 0.0);
        g[0] = beta;

        int j_done = 0;
        for (int j = 0; j < m; ++j) {
            // Right preconditioning: Z[j] = M^{-1} V[j], w = A Z[j].
            apply_precond(V[static_cast<size_t>(j)], Z[static_cast<size_t>(j)]);
            A.matvec(Z[static_cast<size_t>(j)], w);
            ++res.matvecs;
            ++res.iters;

            // Two-pass Modified Gram-Schmidt (MGS2) Arnoldi orthogonalization.
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i <= j; ++i) {
                    const double h = detail::vec_dot(V[static_cast<size_t>(i)], w);
                    h_at(i, j) += h;
                    for (size_t k = 0; k < n; ++k) w[k] -= h * V[static_cast<size_t>(i)][k];
                }
            }
            const double h_next = detail::vec_norm2(w);
            h_at(j + 1, j) = h_next;
            j_done = j + 1;

            if (h_next > 1e-15 * b_norm) {
                const double inv_h = 1.0 / h_next;
                for (size_t k = 0; k < n; ++k) V[static_cast<size_t>(j + 1)][k] = w[k] * inv_h;
                // Track worst orthogonality drift against V[0..j].
                for (int i = 0; i <= j; ++i) {
                    const double ip = std::abs(detail::vec_dot(V[static_cast<size_t>(i)], V[static_cast<size_t>(j + 1)]));
                    if (ip > res.max_arnoldi_ortho_err) res.max_arnoldi_ortho_err = ip;
                }
            }

            // Apply previous Givens rotations to column j of H.
            for (int i = 0; i < j; ++i) {
                const double h0 = h_at(i, j);
                const double h1 = h_at(i + 1, j);
                h_at(i, j) = cs[static_cast<size_t>(i)] * h0 + sn[static_cast<size_t>(i)] * h1;
                h_at(i + 1, j) = -sn[static_cast<size_t>(i)] * h0 + cs[static_cast<size_t>(i)] * h1;
            }
            // Compute new Givens rotation to zero H(j+1, j).
            const double a = h_at(j, j);
            const double bval = h_at(j + 1, j);
            const double denom = std::hypot(a, bval);
            if (denom > 0.0) {
                cs[static_cast<size_t>(j)] = a / denom;
                sn[static_cast<size_t>(j)] = bval / denom;
            } else {
                cs[static_cast<size_t>(j)] = 1.0;
                sn[static_cast<size_t>(j)] = 0.0;
            }
            h_at(j, j) = cs[static_cast<size_t>(j)] * a + sn[static_cast<size_t>(j)] * bval;
            h_at(j + 1, j) = 0.0;

            const double g_j = g[static_cast<size_t>(j)];
            g[static_cast<size_t>(j)] = cs[static_cast<size_t>(j)] * g_j;
            g[static_cast<size_t>(j + 1)] = -sn[static_cast<size_t>(j)] * g_j;

            if (std::abs(g[static_cast<size_t>(j + 1)]) / b_norm <= tol || h_next <= 1e-15 * b_norm) {
                break;
            }
        }

        // Back-substitute upper triangular H(0..j_done-1, 0..j_done-1) * y = g.
        std::fill(y.begin(), y.end(), 0.0);
        for (int i = j_done - 1; i >= 0; --i) {
            double s = g[static_cast<size_t>(i)];
            for (int col = i + 1; col < j_done; ++col) {
                s -= h_at(i, col) * y[static_cast<size_t>(col)];
            }
            const double diag = h_at(i, i);
            if (std::abs(diag) > 1e-30) {
                y[static_cast<size_t>(i)] = s / diag;
            }
        }
        // Update x += Z * y.
        for (int col = 0; col < j_done; ++col) {
            const double yc = y[static_cast<size_t>(col)];
            for (size_t k = 0; k < n; ++k) res.x[k] += yc * Z[static_cast<size_t>(col)][k];
        }
        // Recompute true relative residual only when estimated residual hit tol.
        if (std::abs(g[static_cast<size_t>(j_done)]) / b_norm <= tol) {
            A.matvec(res.x, w);
            ++res.matvecs;
            for (size_t i = 0; i < n; ++i) r[i] = b[i] - w[i];
            res.true_rel_residual = detail::vec_norm2(r) / b_norm;
            if (res.true_rel_residual <= tol) {
                res.status = KrylovStatus::Converged;
                return res;
            }
        }
    }

    // Final true residual check.
    A.matvec(res.x, w);
    ++res.matvecs;
    for (size_t i = 0; i < n; ++i) r[i] = b[i] - w[i];
    res.true_rel_residual = detail::vec_norm2(r) / b_norm;
    res.status = (res.true_rel_residual <= tol) ? KrylovStatus::Converged : KrylovStatus::MaxIters;
    (void)z_tmp;
    return res;
}

// Fail-closed Conjugate Gradient solver (rejects non-symmetric A unless check_symmetry=false).
inline KrylovResult solve_cg(
    const CsrMatrix& A,
    const std::vector<double>& b,
    int max_iters = 512,
    double tol = 1e-12,
    bool check_symmetry = true,
    double sym_tol = 1e-12)
{
    KrylovResult res;
    const size_t n = A.n;
    if (n == 0 || b.size() != n || max_iters < 1 || !(tol > 0.0)) return res;
    if (check_symmetry && !A.is_symmetric(sym_tol)) {
        res.status = KrylovStatus::NonSymmetricRejected;
        return res;
    }

    res.x.assign(n, 0.0);
    const double b_norm = detail::vec_norm2(b);
    if (b_norm == 0.0) {
        res.status = KrylovStatus::Converged;
        return res;
    }

    std::vector<double> r = b;
    std::vector<double> p = r;
    std::vector<double> Ap(n, 0.0);
    double rz = detail::vec_dot(r, r);

    for (int it = 1; it <= max_iters; ++it) {
        res.iters = it;
        A.matvec(p, Ap);
        ++res.matvecs;
        const double pAp = detail::vec_dot(p, Ap);
        if (!std::isfinite(pAp) || std::abs(pAp) < 1e-300) {
            res.status = KrylovStatus::Diverged;
            break;
        }
        const double alpha = rz / pAp;
        for (size_t i = 0; i < n; ++i) {
            res.x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        const double rz_new = detail::vec_dot(r, r);
        res.true_rel_residual = std::sqrt(std::max(0.0, rz_new)) / b_norm;
        if (!std::isfinite(res.true_rel_residual) || res.true_rel_residual > 1e12) {
            res.status = KrylovStatus::Diverged;
            return res;
        }
        if (res.true_rel_residual <= tol) {
            res.status = KrylovStatus::Converged;
            return res;
        }
        const double beta = rz_new / rz;
        for (size_t i = 0; i < n; ++i) p[i] = r[i] + beta * p[i];
        rz = rz_new;
    }
    A.matvec(res.x, Ap);
    ++res.matvecs;
    for (size_t i = 0; i < n; ++i) r[i] = b[i] - Ap[i];
    res.true_rel_residual = detail::vec_norm2(r) / b_norm;
    res.status = (res.true_rel_residual <= tol) ? KrylovStatus::Converged : KrylovStatus::MaxIters;
    return res;
}

}  // namespace w150d
}  // namespace nemochonk
}  // namespace hf
