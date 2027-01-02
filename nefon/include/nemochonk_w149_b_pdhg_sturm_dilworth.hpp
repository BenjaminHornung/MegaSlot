#pragma once

// Wave-149-B:
//   - Pillar 1 (V25-A):  Exact Preconditioned Pock-Chambolle PDHG Multi-Scale
//                        Dual-GPU Allocator (O(nnz), ZERO matrix inversions,
//                        diagonal T_ii = 1/sum_j |K_ji|, Sigma_jj = 1/sum_i |K_ji|
//                        certifying ||Sigma^{1/2} K T^{1/2}||_2 <= 1.0,
//                        Banert-2023 / CP-2011 stability guard, exact Fenchel
//                        dual gap & KKT verification, unpreconditioned PDHG and
//                        penalty proximal-GD baselines).
//   - Pillar 2 (V25-C1): Exact Zero-Float Rational Sturm Real-Root & Pole
//                        Isolator (arbitrary-precision BigUint/BigInt/BigRational,
//                        primitive integer-polynomial Sturm sequence via strictly
//                        positive pseudo-remainder scaling, zero floats anywhere
//                        in Sturm/Pade/bisection, exact root isolation < 1e-12,
//                        Toeplitz Pade [L/M] exp(-x) verifier).
//   - Pillar 3 (V25-C2): Exact Per-Chip Dilworth DAG Minimum Queue-Chain
//                        Decomposition (Kahn cycle-check, transitive closure,
//                        Hopcroft-Karp O(E sqrt(V)) bipartite matching, Konig
//                        min vertex cover -> max antichain A*, self-verified
//                        |chains|==|A*|==n-|M*| & 0 comparable pairs, brute-force
//                        oracle, greedy baseline, per-chip affinity decomposition
//                        so hardware queues never cross chip boundaries).
//
// Header-only C++20, ZERO CUDA/HIP dependencies, NO <regex>.
// All new flags default OFF ("0").

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w149b {

// =============================================================================
// Core v8 Hardware & Reference Constants ([C] from Wave N110-Neon20 audit)
// =============================================================================
inline constexpr int kCoreV8Layers = 28;
inline constexpr int kCoreV8ExpertsPerLayer = 512;
inline constexpr double kExl3ThreeTierGiB = 18.0587;
inline constexpr double kXtxArenaMiB = 22700.0;
inline constexpr double kXtxHeadroomMiB = kXtxArenaMiB - (kExl3ThreeTierGiB * 1024.0);
inline constexpr double kPro7FreeMiB = 2701.80;
inline constexpr double kOcuLinkGBs = 6.20;
inline constexpr double kDefaultKfdQueueMiB = 3.5;

// =============================================================================
// Deterministic SplitMix64 PRNG (zero global state, exact cross-platform)
// =============================================================================
class SplitMix64 {
public:
    explicit SplitMix64(uint64_t seed) noexcept : state_(seed) {}

    uint64_t next_u64() noexcept {
        state_ += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double next_f64() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    }

    double next_rademacher() noexcept {
        return (next_u64() & 1ULL) ? 1.0 : -1.0;
    }

private:
    uint64_t state_;
};

// =============================================================================
// PILLAR 1: V25-A — Exact Preconditioned Pock-Chambolle PDHG Allocator
// =============================================================================

struct SparseTriplet {
    int row = 0;
    int col = 0;
    double val = 0.0;
};

struct SparseCsrMatrix {
    int m = 0;
    int n = 0;
    int nnz = 0;

    // CSR representation
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> values;

    // CSC representation (built once for zero-allocation O(nnz) rmatvec)
    std::vector<int> col_ptr;
    std::vector<int> row_idx;
    std::vector<double> col_values;

    SparseCsrMatrix() = default;

    SparseCsrMatrix(int rows, int cols, const std::vector<SparseTriplet>& triplets)
        : m(rows), n(cols), nnz(0), row_ptr(static_cast<size_t>(rows) + 1, 0),
          col_ptr(static_cast<size_t>(cols) + 1, 0) {
        std::vector<SparseTriplet> nz;
        nz.reserve(triplets.size());
        for (const auto& t : triplets) {
            if (t.row >= 0 && t.row < m && t.col >= 0 && t.col < n && t.val != 0.0) {
                nz.push_back(t);
                ++row_ptr[static_cast<size_t>(t.row) + 1];
                ++col_ptr[static_cast<size_t>(t.col) + 1];
            }
        }
        nnz = static_cast<int>(nz.size());
        for (int r = 0; r < m; ++r) {
            row_ptr[static_cast<size_t>(r) + 1] += row_ptr[static_cast<size_t>(r)];
        }
        for (int c = 0; c < n; ++c) {
            col_ptr[static_cast<size_t>(c) + 1] += col_ptr[static_cast<size_t>(c)];
        }

        col_idx.assign(static_cast<size_t>(nnz), 0);
        values.assign(static_cast<size_t>(nnz), 0.0);
        row_idx.assign(static_cast<size_t>(nnz), 0);
        col_values.assign(static_cast<size_t>(nnz), 0.0);

        std::vector<int> rpos = row_ptr;
        std::vector<int> cpos = col_ptr;
        for (const auto& t : nz) {
            const int ri = rpos[static_cast<size_t>(t.row)]++;
            col_idx[static_cast<size_t>(ri)] = t.col;
            values[static_cast<size_t>(ri)] = t.val;
            const int ci = cpos[static_cast<size_t>(t.col)]++;
            row_idx[static_cast<size_t>(ci)] = t.row;
            col_values[static_cast<size_t>(ci)] = t.val;
        }
    }

    void matvec(const std::vector<double>& x, std::vector<double>& out) const {
        out.assign(static_cast<size_t>(m), 0.0);
        for (int r = 0; r < m; ++r) {
            double s = 0.0;
            const int start = row_ptr[static_cast<size_t>(r)];
            const int end = row_ptr[static_cast<size_t>(r) + 1];
            for (int p = start; p < end; ++p) {
                s += values[static_cast<size_t>(p)] * x[static_cast<size_t>(col_idx[static_cast<size_t>(p)])];
            }
            out[static_cast<size_t>(r)] = s;
        }
    }

    void rmatvec(const std::vector<double>& y, std::vector<double>& out) const {
        out.assign(static_cast<size_t>(n), 0.0);
        for (int c = 0; c < n; ++c) {
            double s = 0.0;
            const int start = col_ptr[static_cast<size_t>(c)];
            const int end = col_ptr[static_cast<size_t>(c) + 1];
            for (int p = start; p < end; ++p) {
                s += col_values[static_cast<size_t>(p)] * y[static_cast<size_t>(row_idx[static_cast<size_t>(p)])];
            }
            out[static_cast<size_t>(c)] = s;
        }
    }

    std::vector<double> row_l1_norms() const {
        std::vector<double> out(static_cast<size_t>(m), 0.0);
        for (int r = 0; r < m; ++r) {
            double s = 0.0;
            const int start = row_ptr[static_cast<size_t>(r)];
            const int end = row_ptr[static_cast<size_t>(r) + 1];
            for (int p = start; p < end; ++p) {
                s += std::fabs(values[static_cast<size_t>(p)]);
            }
            out[static_cast<size_t>(r)] = s;
        }
        return out;
    }

    std::vector<double> col_l1_norms() const {
        std::vector<double> out(static_cast<size_t>(n), 0.0);
        for (int c = 0; c < n; ++c) {
            double s = 0.0;
            const int start = col_ptr[static_cast<size_t>(c)];
            const int end = col_ptr[static_cast<size_t>(c) + 1];
            for (int p = start; p < end; ++p) {
                s += std::fabs(col_values[static_cast<size_t>(p)]);
            }
            out[static_cast<size_t>(c)] = s;
        }
        return out;
    }

    // Power iteration for ||D_L * K * D_R||_2 using O(nnz) matvecs only.
    double operator_norm_power_iter(
        int iters = 90,
        uint64_t seed = 2501ULL,
        const std::vector<double>* left_diag = nullptr,
        const std::vector<double>* right_diag = nullptr) const {
        if (m <= 0 || n <= 0 || nnz == 0) return 0.0;
        SplitMix64 rng(seed);
        std::vector<double> v(static_cast<size_t>(n), 0.0);
        double nrm2 = 0.0;
        for (int i = 0; i < n; ++i) {
            const double val = rng.next_rademacher();
            v[static_cast<size_t>(i)] = val;
            nrm2 += val * val;
        }
        const double inv0 = 1.0 / std::sqrt(nrm2);
        for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] *= inv0;

        std::vector<double> vr(static_cast<size_t>(n), 0.0);
        std::vector<double> u(static_cast<size_t>(m), 0.0);
        std::vector<double> ul(static_cast<size_t>(m), 0.0);
        std::vector<double> v_new(static_cast<size_t>(n), 0.0);

        double sigma_est = 0.0;
        for (int it = 0; it < iters; ++it) {
            if (right_diag != nullptr) {
                for (int i = 0; i < n; ++i) {
                    vr[static_cast<size_t>(i)] = v[static_cast<size_t>(i)] * (*right_diag)[static_cast<size_t>(i)];
                }
                matvec(vr, u);
            } else {
                matvec(v, u);
            }
            if (left_diag != nullptr) {
                for (int j = 0; j < m; ++j) {
                    u[static_cast<size_t>(j)] *= (*left_diag)[static_cast<size_t>(j)];
                }
            }
            double u2 = 0.0;
            for (int j = 0; j < m; ++j) u2 += u[static_cast<size_t>(j)] * u[static_cast<size_t>(j)];
            const double unrm = std::sqrt(u2);
            if (unrm < 1e-18) return 0.0;
            const double inv_u = 1.0 / unrm;
            for (int j = 0; j < m; ++j) u[static_cast<size_t>(j)] *= inv_u;

            if (left_diag != nullptr) {
                for (int j = 0; j < m; ++j) {
                    ul[static_cast<size_t>(j)] = u[static_cast<size_t>(j)] * (*left_diag)[static_cast<size_t>(j)];
                }
                rmatvec(ul, v_new);
            } else {
                rmatvec(u, v_new);
            }
            if (right_diag != nullptr) {
                for (int i = 0; i < n; ++i) {
                    v_new[static_cast<size_t>(i)] *= (*right_diag)[static_cast<size_t>(i)];
                }
            }
            double v2 = 0.0;
            for (int i = 0; i < n; ++i) v2 += v_new[static_cast<size_t>(i)] * v_new[static_cast<size_t>(i)];
            const double vnrm = std::sqrt(v2);
            sigma_est = vnrm;
            if (vnrm < 1e-18) return 0.0;
            const double inv_v = 1.0 / vnrm;
            for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = v_new[static_cast<size_t>(i)] * inv_v;
        }
        return sigma_est;
    }
};

struct PdhgProblem {
    SparseCsrMatrix K;
    std::vector<double> b;
    std::vector<double> w;
    std::vector<double> x0;
    std::vector<double> lam;
    std::vector<double> lb;
    std::vector<double> ub;
};

struct PdhgKktMetrics {
    double primal_obj = 0.0;
    double dual_obj = 0.0;
    double gap = 0.0;
    double abs_gap = 0.0;
    double max_viol = 0.0;
    double comp_slack = 0.0;
};

enum class PdhgStatus {
    Converged,
    MaxItersReached,
    Diverged,
    RejectedUnstableStepSize
};

struct PdhgStabilityCheck {
    double theta = 1.0;
    double gamma = 0.0;
    double cp2011_lyap_eig_min = 0.0;
    double banert2023_limit = 0.0;
    bool cp2011_stable = false;
    bool banert2023_stable = false;
    bool guard_accepted = false;
};

inline PdhgStabilityCheck validate_pdhg_stability(double theta, double gamma) noexcept {
    PdhgStabilityCheck chk;
    chk.theta = theta;
    chk.gamma = gamma;
    if (!std::isfinite(theta) || !std::isfinite(gamma) || theta < 0.0 || gamma <= 0.0) {
        return chk;
    }
    chk.cp2011_lyap_eig_min = 1.0 - std::sqrt(gamma);
    chk.banert2023_limit = 4.0 / (1.0 + 2.0 * theta);
    chk.cp2011_stable = (std::fabs(theta - 1.0) <= 1e-12) && (gamma <= 1.0);
    chk.banert2023_stable = (gamma < chk.banert2023_limit);
    // Strict production guard: CP-2011 theta == 1.0 and gamma <= 0.99
    chk.guard_accepted = (std::fabs(theta - 1.0) <= 1e-12) && (gamma <= 0.99);
    return chk;
}

struct PdhgHistoryPoint {
    int iter = 0;
    double abs_gap = 0.0;
    double max_viol = 0.0;
    double y_max = 0.0;
};

struct PdhgResult {
    PdhgStatus status = PdhgStatus::MaxItersReached;
    std::vector<double> x;
    std::vector<double> y;
    int iters = 0;
    bool diverged = false;
    double y_max = 0.0;
    double precond_norm_raw = 0.0;
    PdhgKktMetrics kkt;
    std::vector<PdhgHistoryPoint> history;
};

// Exact closed-form prox_{T f}(z) for separable:
//   f(x) = sum_i [ 0.5*w_i*(x_i - x0_i)^2 + lam_i*|x_i| + I_{[lb_i, ub_i]}(x_i) ]
// ZERO matrix inversions, O(n).
inline void prox_f_box_l1_quad(
    const std::vector<double>& z,
    const std::vector<double>& tau_vec,
    const std::vector<double>& w,
    const std::vector<double>& x0,
    const std::vector<double>& lam,
    const std::vector<double>& lb,
    const std::vector<double>& ub,
    std::vector<double>& out) {
    const size_t n = z.size();
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const double ti = tau_vec[i];
        const double wi = w[i];
        const double denom = 1.0 + ti * wi;
        const double c = (z[i] + ti * wi * x0[i]) / denom;
        const double alpha = (ti * lam[i]) / denom;
        double val = 0.0;
        if (c > alpha) {
            val = c - alpha;
        } else if (c < -alpha) {
            val = c + alpha;
        }
        const double lo = lb[i];
        const double hi = ub[i];
        if (val < lo) val = lo;
        else if (val > hi) val = hi;
        out[i] = val;
    }
}

// Exact closed-form prox_{Sigma g*}(v) for g(p) = I_{p <= b}(p).
inline void prox_g_star_le_b(
    const std::vector<double>& v,
    const std::vector<double>& sigma_vec,
    const std::vector<double>& b,
    std::vector<double>& out) {
    const size_t m = v.size();
    out.resize(m);
    for (size_t j = 0; j < m; ++j) {
        const double val = v[j] - sigma_vec[j] * b[j];
        out[j] = (val > 0.0) ? val : 0.0;
    }
}

inline double primal_objective_raw(
    const std::vector<double>& x,
    const std::vector<double>& w,
    const std::vector<double>& x0,
    const std::vector<double>& lam) noexcept {
    double s = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double d = x[i] - x0[i];
        s += 0.5 * w[i] * d * d + lam[i] * std::fabs(x[i]);
    }
    return s;
}

// Exact Fenchel conjugate f*(s) = sum_i max_{x_i in [lb_i, ub_i]} [s_i*x_i - 0.5*w_i*(x_i-x0_i)^2 - lam_i*|x_i|].
inline double f_conjugate_exact(
    const std::vector<double>& s_vec,
    const std::vector<double>& w,
    const std::vector<double>& x0,
    const std::vector<double>& lam,
    const std::vector<double>& lb,
    const std::vector<double>& ub) noexcept {
    double total = 0.0;
    for (size_t i = 0; i < s_vec.size(); ++i) {
        const double si = s_vec[i];
        const double wi = w[i];
        const double x0i = x0[i];
        const double li = lam[i];
        const double lo = lb[i];
        const double hi = ub[i];
        double best = -1e300;
        if (hi >= 0.0) {
            const double a = (lo > 0.0) ? lo : 0.0;
            const double b_hi = hi;
            double val = 0.0;
            if (wi > 0.0) {
                double xp = x0i + (si - li) / wi;
                if (xp < a) xp = a;
                else if (xp > b_hi) xp = b_hi;
                const double d = xp - x0i;
                val = si * xp - 0.5 * wi * d * d - li * xp;
            } else {
                const double xp = ((si - li) >= 0.0) ? b_hi : a;
                val = (si - li) * xp;
            }
            if (val > best) best = val;
        }
        if (lo <= 0.0) {
            const double a = lo;
            const double b_hi = (hi < 0.0) ? hi : 0.0;
            double val = 0.0;
            if (wi > 0.0) {
                double xm = x0i + (si + li) / wi;
                if (xm < a) xm = a;
                else if (xm > b_hi) xm = b_hi;
                const double d = xm - x0i;
                val = si * xm - 0.5 * wi * d * d + li * xm;
            } else {
                const double xm = ((si + li) >= 0.0) ? b_hi : a;
                val = (si + li) * xm;
            }
            if (val > best) best = val;
        }
        total += best;
    }
    return total;
}

inline PdhgKktMetrics eval_pdhg_kkt(
    const SparseCsrMatrix& K,
    const std::vector<double>& b,
    const std::vector<double>& w,
    const std::vector<double>& x0,
    const std::vector<double>& lam,
    const std::vector<double>& lb,
    const std::vector<double>& ub,
    const std::vector<double>& x,
    const std::vector<double>& y,
    std::vector<double>& scratch_kx,
    std::vector<double>& scratch_kty) {
    K.matvec(x, scratch_kx);
    double max_viol = 0.0;
    double comp_slack = 0.0;
    for (int j = 0; j < K.m; ++j) {
        const size_t ju = static_cast<size_t>(j);
        const double v = scratch_kx[ju] - b[ju];
        if (v > max_viol) max_viol = v;
        const double cs = std::fabs(y[ju] * (b[ju] - scratch_kx[ju]));
        if (cs > comp_slack) comp_slack = cs;
    }
    const double p_obj = primal_objective_raw(x, w, x0, lam);
    K.rmatvec(y, scratch_kty);
    for (int i = 0; i < K.n; ++i) {
        scratch_kty[static_cast<size_t>(i)] = -scratch_kty[static_cast<size_t>(i)];
    }
    const double f_star = f_conjugate_exact(scratch_kty, w, x0, lam, lb, ub);
    double g_star = 0.0;
    for (int j = 0; j < K.m; ++j) {
        g_star += b[static_cast<size_t>(j)] * y[static_cast<size_t>(j)];
    }
    const double d_obj = -f_star - g_star;
    const double gap = p_obj - d_obj;
    return PdhgKktMetrics{p_obj, d_obj, gap, std::fabs(gap), max_viol, comp_slack};
}

inline void compute_pock_chambolle_diag(
    const SparseCsrMatrix& K,
    double safety_factor,
    std::vector<double>& tau_out,
    std::vector<double>& sigma_out,
    double& precond_norm_raw_out) {
    const std::vector<double> row_l1 = K.row_l1_norms();
    const std::vector<double> col_l1 = K.col_l1_norms();
    std::vector<double> tau_raw(static_cast<size_t>(K.n), 0.0);
    std::vector<double> sig_raw(static_cast<size_t>(K.m), 0.0);
    std::vector<double> sqrt_t(static_cast<size_t>(K.n), 0.0);
    std::vector<double> sqrt_s(static_cast<size_t>(K.m), 0.0);
    for (int i = 0; i < K.n; ++i) {
        const double t = 1.0 / std::max(col_l1[static_cast<size_t>(i)], 1e-15);
        tau_raw[static_cast<size_t>(i)] = t;
        sqrt_t[static_cast<size_t>(i)] = std::sqrt(t);
    }
    for (int j = 0; j < K.m; ++j) {
        const double s = 1.0 / std::max(row_l1[static_cast<size_t>(j)], 1e-15);
        sig_raw[static_cast<size_t>(j)] = s;
        sqrt_s[static_cast<size_t>(j)] = std::sqrt(s);
    }
    // Lemma 2 (Pock-Chambolle 2011): ||Sigma^{1/2} K T^{1/2}||_2 <= 1 automatically.
    precond_norm_raw_out = K.operator_norm_power_iter(90, 2502ULL, &sqrt_s, &sqrt_t);
    tau_out.resize(static_cast<size_t>(K.n));
    sigma_out.resize(static_cast<size_t>(K.m));
    for (int i = 0; i < K.n; ++i) {
        tau_out[static_cast<size_t>(i)] = safety_factor * tau_raw[static_cast<size_t>(i)];
    }
    for (int j = 0; j < K.m; ++j) {
        sigma_out[static_cast<size_t>(j)] = safety_factor * sig_raw[static_cast<size_t>(j)];
    }
}

inline PdhgResult solve_pdhg(
    const PdhgProblem& prob,
    const std::vector<double>& tau_vec,
    const std::vector<double>& sigma_vec,
    double theta = 1.0,
    int max_iters = 6000,
    double tol = 1e-11,
    bool track_ergodic = false,
    int record_every = 0,
    bool enforce_stability_guard = true,
    double precomputed_scaled_norm = -1.0) {
    PdhgResult res;
    const SparseCsrMatrix& K = prob.K;
    const int n = K.n;
    const int m = K.m;
    const size_t nu = static_cast<size_t>(n);
    const size_t mu = static_cast<size_t>(m);

    double scaled_norm = precomputed_scaled_norm;
    if (scaled_norm < 0.0) {
        std::vector<double> sqrt_t(nu), sqrt_s(mu);
        for (size_t i = 0; i < nu; ++i) sqrt_t[i] = std::sqrt(std::max(0.0, tau_vec[i]));
        for (size_t j = 0; j < mu; ++j) sqrt_s[j] = std::sqrt(std::max(0.0, sigma_vec[j]));
        scaled_norm = K.operator_norm_power_iter(90, 2503ULL, &sqrt_s, &sqrt_t);
    }
    res.precond_norm_raw = scaled_norm;
    const double gamma = scaled_norm * scaled_norm;
    if (enforce_stability_guard) {
        const PdhgStabilityCheck chk = validate_pdhg_stability(theta, gamma);
        if (!chk.guard_accepted) {
            res.status = PdhgStatus::RejectedUnstableStepSize;
            res.diverged = true;
            return res;
        }
    }

    std::vector<double> x(nu, 0.0);
    for (size_t i = 0; i < nu; ++i) {
        x[i] = std::max(prob.lb[i], std::min(prob.ub[i], prob.x0[i]));
    }
    std::vector<double> x_bar = x;
    std::vector<double> x_new(nu, 0.0);
    std::vector<double> x_in(nu, 0.0);
    std::vector<double> y(mu, 0.0);
    std::vector<double> y_new(mu, 0.0);
    std::vector<double> y_in(mu, 0.0);
    std::vector<double> kx_bar(mu, 0.0);
    std::vector<double> kty_new(nu, 0.0);
    std::vector<double> x_erg_sum;
    std::vector<double> y_erg_sum;
    std::vector<double> x_erg;
    std::vector<double> y_erg;
    if (track_ergodic) {
        x_erg_sum.assign(nu, 0.0);
        y_erg_sum.assign(mu, 0.0);
        x_erg.assign(nu, 0.0);
        y_erg.assign(mu, 0.0);
    }
    std::vector<double> scratch_kx(mu, 0.0);
    std::vector<double> scratch_kty(nu, 0.0);

    bool diverged = false;
    int iters_done = 0;
    double y_max = 0.0;
    bool converged = false;

    for (int k = 1; k <= max_iters; ++k) {
        iters_done = k;
        // Dual update: y^{k+1} = prox_{Sigma g*}(y^k + Sigma K x_bar^k)
        K.matvec(x_bar, kx_bar);
        for (size_t j = 0; j < mu; ++j) {
            y_in[j] = y[j] + sigma_vec[j] * kx_bar[j];
        }
        prox_g_star_le_b(y_in, sigma_vec, prob.b, y_new);

        // Primal update: x^{k+1} = prox_{T f}(x^k - T K^T y^{k+1})
        K.rmatvec(y_new, kty_new);
        for (size_t i = 0; i < nu; ++i) {
            x_in[i] = x[i] - tau_vec[i] * kty_new[i];
        }
        prox_f_box_l1_quad(x_in, tau_vec, prob.w, prob.x0, prob.lam, prob.lb, prob.ub, x_new);

        // Over-relaxation: x_bar^{k+1} = x^{k+1} + theta*(x^{k+1} - x^k)
        for (size_t i = 0; i < nu; ++i) {
            x_bar[i] = x_new[i] + theta * (x_new[i] - x[i]);
        }
        x.swap(x_new);
        y.swap(y_new);

        if (track_ergodic) {
            for (size_t i = 0; i < nu; ++i) x_erg_sum[i] += x[i];
            for (size_t j = 0; j < mu; ++j) y_erg_sum[j] += y[j];
        }

        y_max = 0.0;
        bool nonfinite = false;
        for (size_t j = 0; j < mu; ++j) {
            const double yj = y[j];
            if (!std::isfinite(yj)) {
                nonfinite = true;
                break;
            }
            if (yj > y_max) y_max = yj;
        }
        if (nonfinite || y_max > 1e12) {
            diverged = true;
            break;
        }

        const bool check_now = (k % 25 == 0) || (k == max_iters) ||
                               (record_every > 0 && k % record_every == 0);
        if (check_now) {
            PdhgKktMetrics kkt;
            if (track_ergodic) {
                const double inv_k = 1.0 / static_cast<double>(k);
                for (size_t i = 0; i < nu; ++i) x_erg[i] = x_erg_sum[i] * inv_k;
                for (size_t j = 0; j < mu; ++j) y_erg[j] = y_erg_sum[j] * inv_k;
                kkt = eval_pdhg_kkt(K, prob.b, prob.w, prob.x0, prob.lam, prob.lb, prob.ub,
                                    x_erg, y_erg, scratch_kx, scratch_kty);
            } else {
                kkt = eval_pdhg_kkt(K, prob.b, prob.w, prob.x0, prob.lam, prob.lb, prob.ub,
                                    x, y, scratch_kx, scratch_kty);
            }
            if (record_every > 0 && (k % record_every == 0 || k == max_iters)) {
                res.history.push_back(PdhgHistoryPoint{k, kkt.abs_gap, kkt.max_viol, y_max});
            }
            if (kkt.abs_gap < tol && kkt.max_viol < tol && kkt.comp_slack < tol) {
                converged = true;
                break;
            }
        }
    }

    res.iters = iters_done;
    res.diverged = diverged;
    res.y_max = y_max;
    if (diverged) {
        res.status = PdhgStatus::Diverged;
        res.kkt.primal_obj = std::numeric_limits<double>::infinity();
        res.kkt.dual_obj = -std::numeric_limits<double>::infinity();
        res.kkt.gap = std::numeric_limits<double>::infinity();
        res.kkt.abs_gap = std::numeric_limits<double>::infinity();
        res.kkt.max_viol = std::numeric_limits<double>::infinity();
        res.kkt.comp_slack = std::numeric_limits<double>::infinity();
        return res;
    }
    if (track_ergodic && iters_done > 0) {
        const double inv_k = 1.0 / static_cast<double>(iters_done);
        for (size_t i = 0; i < nu; ++i) x_erg[i] = x_erg_sum[i] * inv_k;
        for (size_t j = 0; j < mu; ++j) y_erg[j] = y_erg_sum[j] * inv_k;
        res.x = std::move(x_erg);
        res.y = std::move(y_erg);
    } else {
        res.x = std::move(x);
        res.y = std::move(y);
    }
    res.kkt = eval_pdhg_kkt(K, prob.b, prob.w, prob.x0, prob.lam, prob.lb, prob.ub,
                            res.x, res.y, scratch_kx, scratch_kty);
    res.status = converged ? PdhgStatus::Converged : PdhgStatus::MaxItersReached;
    return res;
}

inline PdhgResult solve_penalty_prox_gd(
    const PdhgProblem& prob,
    double rho,
    double k_norm,
    int max_iters = 6000,
    double tol = 1e-11) {
    const SparseCsrMatrix& K = prob.K;
    const size_t nu = static_cast<size_t>(K.n);
    const size_t mu = static_cast<size_t>(K.m);
    double w_max = 0.0;
    for (double wi : prob.w) {
        if (wi > w_max) w_max = wi;
    }
    const double L = w_max + rho * (k_norm * k_norm);
    const double step = 0.99 / L;
    const std::vector<double> tau_vec(nu, step);
    const std::vector<double> w_zero(nu, 0.0);
    std::vector<double> x(nu, 0.0);
    for (size_t i = 0; i < nu; ++i) {
        x[i] = std::max(prob.lb[i], std::min(prob.ub[i], prob.x0[i]));
    }
    std::vector<double> x_new(nu, 0.0);
    std::vector<double> z(nu, 0.0);
    std::vector<double> kx(mu, 0.0);
    std::vector<double> viol_vec(mu, 0.0);
    std::vector<double> grad_pen(nu, 0.0);

    int iters_done = 0;
    for (int k = 1; k <= max_iters; ++k) {
        iters_done = k;
        K.matvec(x, kx);
        for (size_t j = 0; j < mu; ++j) {
            const double v = kx[j] - prob.b[j];
            viol_vec[j] = (v > 0.0) ? (v * rho) : 0.0;
        }
        K.rmatvec(viol_vec, grad_pen);
        for (size_t i = 0; i < nu; ++i) {
            z[i] = x[i] - step * (prob.w[i] * (x[i] - prob.x0[i]) + grad_pen[i]);
        }
        prox_f_box_l1_quad(z, tau_vec, w_zero, prob.x0, prob.lam, prob.lb, prob.ub, x_new);
        double diff = 0.0;
        for (size_t i = 0; i < nu; ++i) {
            const double d = std::fabs(x_new[i] - x[i]);
            if (d > diff) diff = d;
        }
        x.swap(x_new);
        if (diff < tol && k >= 20) break;
    }

    K.matvec(x, kx);
    std::vector<double> y_hat(mu, 0.0);
    for (size_t j = 0; j < mu; ++j) {
        const double v = kx[j] - prob.b[j];
        y_hat[j] = (v > 0.0) ? (v * rho) : 0.0;
    }
    PdhgResult res;
    res.iters = iters_done;
    res.kkt = eval_pdhg_kkt(K, prob.b, prob.w, prob.x0, prob.lam, prob.lb, prob.ub,
                            x, y_hat, kx, grad_pen);
    res.x = std::move(x);
    res.y = std::move(y_hat);
    res.status = (res.kkt.abs_gap < 1e-10 && res.kkt.max_viol < 1e-10)
                     ? PdhgStatus::Converged
                     : PdhgStatus::MaxItersReached;
    return res;
}

inline PdhgProblem build_core_v8_pdhg_problem(
    const std::array<double, kCoreV8Layers>& layer_shares,
    const std::array<double, kCoreV8Layers>& top64_fracs) {
    constexpr int L = kCoreV8Layers;
    constexpr int n = 3 * L;  // 84
    constexpr int m = 3 + L;  // 31
    PdhgProblem prob;
    std::vector<SparseTriplet> triplets;
    triplets.reserve(9 * L);  // 252
    prob.w.assign(static_cast<size_t>(n), 0.0);
    prob.x0.assign(static_cast<size_t>(n), 0.0);
    prob.lam.assign(static_cast<size_t>(n), 0.0);
    prob.lb.assign(static_cast<size_t>(n), 0.0);
    prob.ub.assign(static_cast<size_t>(n), 1.0);
    prob.b.assign(static_cast<size_t>(m), 1.35);
    prob.b[0] = kXtxHeadroomMiB;
    prob.b[1] = kPro7FreeMiB;
    prob.b[2] = kOcuLinkGBs;

    for (int l = 0; l < L; ++l) {
        const size_t lu = static_cast<size_t>(l);
        const double s_rel = layer_shares[lu] * static_cast<double>(L);
        const double skew = top64_fracs[lu];

        const double c_xtx_out = 185.0 * (0.85 + 0.30 * skew);
        const double c_xtx_kv_spill = 42.0 * s_rel;
        const double c_pro7_kv = 138.0 * (0.80 + 0.40 * s_rel);
        const double c_pro7_pf = 24.0 * (0.75 + 0.50 * skew);
        const double c_ocu_kv = 0.145 * s_rel;
        const double c_ocu_pf = 0.295 * (0.80 + 0.40 * skew);

        const int i0 = 3 * l;
        const int i1 = 3 * l + 1;
        const int i2 = 3 * l + 2;
        triplets.push_back(SparseTriplet{0, i0, c_xtx_out});
        triplets.push_back(SparseTriplet{0, i1, c_xtx_kv_spill});
        triplets.push_back(SparseTriplet{1, i1, c_pro7_kv});
        triplets.push_back(SparseTriplet{1, i2, c_pro7_pf});
        triplets.push_back(SparseTriplet{2, i1, c_ocu_kv});
        triplets.push_back(SparseTriplet{2, i2, c_ocu_pf});
        triplets.push_back(SparseTriplet{3 + l, i0, 0.80});
        triplets.push_back(SparseTriplet{3 + l, i1, 0.70});
        triplets.push_back(SparseTriplet{3 + l, i2, 0.65});

        const size_t u0 = static_cast<size_t>(i0);
        const size_t u1 = static_cast<size_t>(i1);
        const size_t u2 = static_cast<size_t>(i2);
        prob.w[u0] = 2.0 + 1.5 * skew;
        prob.w[u1] = 1.6 + 1.0 * s_rel;
        prob.w[u2] = 1.2 + 0.8 * skew;
        prob.x0[u0] = 0.92;
        prob.x0[u1] = 0.88;
        prob.x0[u2] = 0.85;
        prob.lam[u0] = 0.18 * (1.0 - 0.35 * skew);
        prob.lam[u1] = 0.12;
        prob.lam[u2] = 0.22 * (1.0 - 0.30 * s_rel);
    }
    prob.K = SparseCsrMatrix(m, n, triplets);
    return prob;
}

// =============================================================================
// PILLAR 2: V25-C1 — Exact Zero-Float Arbitrary-Precision Rational Sturm
//                    Real-Root & Pole Isolator
// =============================================================================

class BigUint {
public:
    // Little-endian base 2^32 limbs; invariant: no trailing zero limbs (0 is empty).
    std::vector<uint32_t> limbs;

    BigUint() = default;

    explicit BigUint(uint64_t v) {
        if (v != 0) {
            limbs.push_back(static_cast<uint32_t>(v & 0xFFFFFFFFULL));
            const uint32_t hi = static_cast<uint32_t>(v >> 32);
            if (hi != 0) limbs.push_back(hi);
        }
    }

    static BigUint one() { return BigUint(1ULL); }

    bool is_zero() const noexcept { return limbs.empty(); }
    bool is_one() const noexcept { return limbs.size() == 1 && limbs[0] == 1U; }
    bool is_even() const noexcept { return limbs.empty() || ((limbs[0] & 1U) == 0U); }

    void trim() noexcept {
        while (!limbs.empty() && limbs.back() == 0U) limbs.pop_back();
    }

    static int cmp(const BigUint& a, const BigUint& b) noexcept {
        if (a.limbs.size() != b.limbs.size()) {
            return (a.limbs.size() < b.limbs.size()) ? -1 : 1;
        }
        for (size_t i = a.limbs.size(); i-- > 0;) {
            if (a.limbs[i] != b.limbs[i]) {
                return (a.limbs[i] < b.limbs[i]) ? -1 : 1;
            }
        }
        return 0;
    }

    static BigUint add(const BigUint& a, const BigUint& b) {
        const size_t n = std::max(a.limbs.size(), b.limbs.size());
        BigUint out;
        out.limbs.resize(n + 1, 0U);
        uint64_t carry = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t av = (i < a.limbs.size()) ? a.limbs[i] : 0ULL;
            const uint64_t bv = (i < b.limbs.size()) ? b.limbs[i] : 0ULL;
            const uint64_t s = av + bv + carry;
            out.limbs[i] = static_cast<uint32_t>(s & 0xFFFFFFFFULL);
            carry = s >> 32;
        }
        out.limbs[n] = static_cast<uint32_t>(carry);
        out.trim();
        return out;
    }

    // Requires a >= b.
    static BigUint sub_ge(const BigUint& a, const BigUint& b) {
        BigUint out;
        out.limbs.resize(a.limbs.size(), 0U);
        uint64_t borrow = 0;
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            const uint64_t av = a.limbs[i];
            const uint64_t bv = (i < b.limbs.size()) ? b.limbs[i] : 0ULL;
            const uint64_t diff = av - bv - borrow;
            out.limbs[i] = static_cast<uint32_t>(diff & 0xFFFFFFFFULL);
            borrow = (diff >> 63) & 1ULL;
        }
        out.trim();
        return out;
    }

    static BigUint mul_u32(const BigUint& a, uint32_t k) {
        if (a.is_zero() || k == 0U) return BigUint();
        if (k == 1U) return a;
        BigUint out;
        out.limbs.resize(a.limbs.size() + 1, 0U);
        uint64_t carry = 0;
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            const uint64_t p = static_cast<uint64_t>(a.limbs[i]) * static_cast<uint64_t>(k) + carry;
            out.limbs[i] = static_cast<uint32_t>(p & 0xFFFFFFFFULL);
            carry = p >> 32;
        }
        out.limbs[a.limbs.size()] = static_cast<uint32_t>(carry);
        out.trim();
        return out;
    }

    static BigUint mul(const BigUint& a, const BigUint& b) {
        if (a.is_zero() || b.is_zero()) return BigUint();
        if (a.limbs.size() == 1) return mul_u32(b, a.limbs[0]);
        if (b.limbs.size() == 1) return mul_u32(a, b.limbs[0]);
        BigUint out;
        out.limbs.assign(a.limbs.size() + b.limbs.size(), 0U);
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            const uint64_t ai = a.limbs[i];
            if (ai == 0) continue;
            uint64_t carry = 0;
            for (size_t j = 0; j < b.limbs.size(); ++j) {
                const uint64_t cur = static_cast<uint64_t>(out.limbs[i + j]) +
                                     ai * static_cast<uint64_t>(b.limbs[j]) + carry;
                out.limbs[i + j] = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                carry = cur >> 32;
            }
            size_t k = i + b.limbs.size();
            while (carry != 0) {
                const uint64_t cur = static_cast<uint64_t>(out.limbs[k]) + carry;
                out.limbs[k] = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                carry = cur >> 32;
                ++k;
            }
        }
        out.trim();
        return out;
    }

    static BigUint shl_bits_small(const BigUint& a, int shift) {
        if (a.is_zero() || shift == 0) return a;
        BigUint out;
        out.limbs.resize(a.limbs.size() + 1, 0U);
        uint64_t carry = 0;
        const int rshift = 32 - shift;
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            const uint64_t v = a.limbs[i];
            out.limbs[i] = static_cast<uint32_t>(((v << shift) | carry) & 0xFFFFFFFFULL);
            carry = v >> rshift;
        }
        out.limbs[a.limbs.size()] = static_cast<uint32_t>(carry);
        out.trim();
        return out;
    }

    static BigUint shr_bits_small(const BigUint& a, int shift) {
        if (a.is_zero() || shift == 0) return a;
        BigUint out;
        out.limbs.resize(a.limbs.size(), 0U);
        uint64_t carry = 0;
        const int lshift = 32 - shift;
        for (size_t i = a.limbs.size(); i-- > 0;) {
            const uint64_t v = a.limbs[i];
            out.limbs[i] = static_cast<uint32_t>((v >> shift) | carry);
            carry = (v << lshift) & 0xFFFFFFFFULL;
        }
        out.trim();
        return out;
    }

    // Divide by single uint32_t > 0, returning (quotient, remainder).
    static std::pair<BigUint, uint32_t> divmod_u32(const BigUint& a, uint32_t d) {
        BigUint q;
        q.limbs.assign(a.limbs.size(), 0U);
        uint64_t rem = 0;
        for (size_t i = a.limbs.size(); i-- > 0;) {
            const uint64_t cur = (rem << 32) | static_cast<uint64_t>(a.limbs[i]);
            q.limbs[i] = static_cast<uint32_t>(cur / d);
            rem = cur % d;
        }
        q.trim();
        return {std::move(q), static_cast<uint32_t>(rem)};
    }

    // Knuth Algorithm D division in base 2^32 (zero UB, zero float, b > 0 required).
    static std::pair<BigUint, BigUint> divmod(const BigUint& a, const BigUint& b) {
        if (b.is_zero()) {
            return {BigUint(), BigUint()};
        }
        const int c = cmp(a, b);
        if (c < 0) return {BigUint(), a};
        if (c == 0) return {BigUint::one(), BigUint()};
        if (b.limbs.size() == 1) {
            auto qr = divmod_u32(a, b.limbs[0]);
            return {std::move(qr.first), BigUint(qr.second)};
        }

        const size_t n = b.limbs.size();
        const size_t m = a.limbs.size() - n;
        const int shift = std::countl_zero(b.limbs[n - 1]);

        BigUint u = shl_bits_small(a, shift);
        u.limbs.resize(m + n + 1, 0U);
        BigUint v = shl_bits_small(b, shift);
        v.limbs.resize(n, 0U);

        BigUint q;
        q.limbs.assign(m + 1, 0U);

        const uint64_t vn1 = v.limbs[n - 1];
        const uint64_t vn2 = v.limbs[n - 2];

        for (size_t j = m + 1; j-- > 0;) {
            const uint64_t num = (static_cast<uint64_t>(u.limbs[j + n]) << 32) |
                                 static_cast<uint64_t>(u.limbs[j + n - 1]);
            uint64_t qhat = num / vn1;
            uint64_t rhat = num % vn1;
            while (qhat >= (1ULL << 32) ||
                   qhat * vn2 > ((rhat << 32) | static_cast<uint64_t>(u.limbs[j + n - 2]))) {
                --qhat;
                rhat += vn1;
                if (rhat >= (1ULL << 32)) break;
            }

            uint64_t carry = 0;
            uint64_t borrow = 0;
            for (size_t i = 0; i < n; ++i) {
                const uint64_t prod = qhat * static_cast<uint64_t>(v.limbs[i]) + carry;
                carry = prod >> 32;
                const uint64_t sub_lo = prod & 0xFFFFFFFFULL;
                const uint64_t diff = static_cast<uint64_t>(u.limbs[j + i]) - sub_lo - borrow;
                u.limbs[j + i] = static_cast<uint32_t>(diff & 0xFFFFFFFFULL);
                borrow = (diff >> 63) & 1ULL;
            }
            const uint64_t top_diff = static_cast<uint64_t>(u.limbs[j + n]) - carry - borrow;
            u.limbs[j + n] = static_cast<uint32_t>(top_diff & 0xFFFFFFFFULL);
            const bool neg = ((top_diff >> 63) & 1ULL) != 0ULL;
            if (neg) {
                --qhat;
                uint64_t ac = 0;
                for (size_t i = 0; i < n; ++i) {
                    const uint64_t s = static_cast<uint64_t>(u.limbs[j + i]) +
                                       static_cast<uint64_t>(v.limbs[i]) + ac;
                    u.limbs[j + i] = static_cast<uint32_t>(s & 0xFFFFFFFFULL);
                    ac = s >> 32;
                }
                u.limbs[j + n] = static_cast<uint32_t>(static_cast<uint64_t>(u.limbs[j + n]) + ac);
            }
            q.limbs[j] = static_cast<uint32_t>(qhat);
        }

        BigUint r;
        r.limbs.assign(u.limbs.begin(), u.limbs.begin() + static_cast<ptrdiff_t>(n));
        r.trim();
        r = shr_bits_small(r, shift);
        q.trim();
        r.trim();
        return {std::move(q), std::move(r)};
    }

    static BigUint gcd(BigUint a, BigUint b) {
        while (!b.is_zero()) {
            BigUint r = divmod(a, b).second;
            a = std::move(b);
            b = std::move(r);
        }
        return a;
    }

    static BigUint lcm(const BigUint& a, const BigUint& b) {
        if (a.is_zero() || b.is_zero()) return BigUint();
        const BigUint g = gcd(a, b);
        return mul(divmod(a, g).first, b);
    }

    static BigUint pow_u32(BigUint base, unsigned exp) {
        BigUint res = BigUint::one();
        while (exp > 0) {
            if (exp & 1U) res = mul(res, base);
            exp >>= 1U;
            if (exp > 0) base = mul(base, base);
        }
        return res;
    }

    std::string to_string() const {
        if (is_zero()) return "0";
        BigUint tmp = *this;
        std::vector<uint32_t> chunks;
        while (!tmp.is_zero()) {
            auto qr = divmod_u32(tmp, 1000000000U);
            chunks.push_back(qr.second);
            tmp = std::move(qr.first);
        }
        std::string s = std::to_string(chunks.back());
        for (size_t i = chunks.size() - 1; i-- > 0;) {
            const std::string part = std::to_string(chunks[i]);
            s.append(9 - part.size(), '0');
            s.append(part);
        }
        return s;
    }

    // DISPLAY-ONLY approximate conversion (never used inside Sturm or exact arithmetic).
    double to_double_display() const noexcept {
        double out = 0.0;
        for (size_t i = limbs.size(); i-- > 0;) {
            out = std::ldexp(out, 32) + static_cast<double>(limbs[i]);
        }
        return out;
    }
};

struct BigInt {
    bool neg = false;  // invariant: false when mag.is_zero()
    BigUint mag;

    BigInt() = default;

    static BigInt from_i64(int64_t v) {
        BigInt out;
        if (v < 0) {
            out.neg = true;
            const uint64_t m = 0ULL - static_cast<uint64_t>(v);
            out.mag = BigUint(m);
        } else {
            out.mag = BigUint(static_cast<uint64_t>(v));
        }
        return out;
    }

    static BigInt from_mag(bool is_neg, BigUint m) {
        BigInt out;
        out.mag = std::move(m);
        out.neg = (!out.mag.is_zero()) && is_neg;
        return out;
    }

    static BigInt zero() { return BigInt(); }
    static BigInt one() { return from_i64(1); }

    bool is_zero() const noexcept { return mag.is_zero(); }
    int sign() const noexcept { return is_zero() ? 0 : (neg ? -1 : 1); }

    BigInt negated() const {
        BigInt out = *this;
        if (!out.is_zero()) out.neg = !out.neg;
        return out;
    }

    BigInt abs_val() const { return from_mag(false, mag); }

    static int cmp(const BigInt& a, const BigInt& b) noexcept {
        const int sa = a.sign();
        const int sb = b.sign();
        if (sa != sb) return (sa < sb) ? -1 : 1;
        if (sa == 0) return 0;
        const int mc = BigUint::cmp(a.mag, b.mag);
        return (sa > 0) ? mc : -mc;
    }

    static BigInt add(const BigInt& a, const BigInt& b) {
        if (a.is_zero()) return b;
        if (b.is_zero()) return a;
        if (a.neg == b.neg) {
            return from_mag(a.neg, BigUint::add(a.mag, b.mag));
        }
        const int c = BigUint::cmp(a.mag, b.mag);
        if (c == 0) return BigInt::zero();
        if (c > 0) return from_mag(a.neg, BigUint::sub_ge(a.mag, b.mag));
        return from_mag(b.neg, BigUint::sub_ge(b.mag, a.mag));
    }

    static BigInt sub(const BigInt& a, const BigInt& b) {
        return add(a, b.negated());
    }

    static BigInt mul(const BigInt& a, const BigInt& b) {
        if (a.is_zero() || b.is_zero()) return BigInt::zero();
        return from_mag(a.neg != b.neg, BigUint::mul(a.mag, b.mag));
    }

    // Exact division (caller guarantees b divides a evenly, or truncating toward zero).
    static BigInt div_trunc(const BigInt& a, const BigInt& b) {
        if (a.is_zero()) return BigInt::zero();
        return from_mag(a.neg != b.neg, BigUint::divmod(a.mag, b.mag).first);
    }

    static BigInt div_pos(const BigInt& a, const BigUint& d) {
        if (a.is_zero()) return BigInt::zero();
        return from_mag(a.neg, BigUint::divmod(a.mag, d).first);
    }

    static BigInt mul_mag(const BigInt& a, const BigUint& m) {
        if (a.is_zero() || m.is_zero()) return BigInt::zero();
        return from_mag(a.neg, BigUint::mul(a.mag, m));
    }

    std::string to_string() const {
        if (is_zero()) return "0";
        return neg ? ("-" + mag.to_string()) : mag.to_string();
    }

    double to_double_display() const noexcept {
        const double m = mag.to_double_display();
        return neg ? -m : m;
    }

    friend bool operator==(const BigInt& a, const BigInt& b) noexcept { return cmp(a, b) == 0; }
    friend bool operator!=(const BigInt& a, const BigInt& b) noexcept { return cmp(a, b) != 0; }
    friend bool operator<(const BigInt& a, const BigInt& b) noexcept { return cmp(a, b) < 0; }
    friend bool operator<=(const BigInt& a, const BigInt& b) noexcept { return cmp(a, b) <= 0; }
    friend bool operator>(const BigInt& a, const BigInt& b) noexcept { return cmp(a, b) > 0; }
    friend bool operator>=(const BigInt& a, const BigInt& b) noexcept { return cmp(a, b) >= 0; }
};

struct BigRational {
    BigInt num;   // signed numerator
    BigUint den;  // strictly positive denominator; gcd(|num|, den) == 1

    BigRational() : num(BigInt::zero()), den(BigUint::one()) {}

    static BigRational from_normalized(BigInt n, BigUint d) {
        BigRational out;
        if (n.is_zero()) {
            out.num = BigInt::zero();
            out.den = BigUint::one();
            return out;
        }
        const BigUint g = BigUint::gcd(n.mag, d);
        if (!g.is_one()) {
            n.mag = BigUint::divmod(n.mag, g).first;
            d = BigUint::divmod(d, g).first;
        }
        out.num = std::move(n);
        out.den = std::move(d);
        return out;
    }

    static BigRational from_i64(int64_t n) {
        BigRational out;
        out.num = BigInt::from_i64(n);
        out.den = BigUint::one();
        return out;
    }

    static BigRational from_ratio(int64_t n, int64_t d) {
        BigInt bn = BigInt::from_i64(n);
        BigInt bd = BigInt::from_i64(d);
        if (bd.neg) {
            bn = bn.negated();
            bd.neg = false;
        }
        return from_normalized(std::move(bn), std::move(bd.mag));
    }

    static BigRational from_pow10_neg(unsigned k) {
        BigUint d = BigUint::pow_u32(BigUint(10ULL), k);
        return from_normalized(BigInt::one(), std::move(d));
    }

    static BigRational zero() { return BigRational(); }
    static BigRational one() { return from_i64(1); }

    bool is_zero() const noexcept { return num.is_zero(); }
    int sign() const noexcept { return num.sign(); }

    BigRational negated() const {
        BigRational out = *this;
        out.num = out.num.negated();
        return out;
    }

    static int cmp(const BigRational& a, const BigRational& b) {
        const int sa = a.sign();
        const int sb = b.sign();
        if (sa != sb) return (sa < sb) ? -1 : 1;
        if (sa == 0) return 0;
        const BigUint lhs = BigUint::mul(a.num.mag, b.den);
        const BigUint rhs = BigUint::mul(b.num.mag, a.den);
        const int mc = BigUint::cmp(lhs, rhs);
        return (sa > 0) ? mc : -mc;
    }

    static BigRational add(const BigRational& a, const BigRational& b) {
        if (a.is_zero()) return b;
        if (b.is_zero()) return a;
        if (BigUint::cmp(a.den, b.den) == 0) {
            return from_normalized(BigInt::add(a.num, b.num), a.den);
        }
        const BigUint g = BigUint::gcd(a.den, b.den);
        const BigUint ad = BigUint::divmod(a.den, g).first;
        const BigUint bd = BigUint::divmod(b.den, g).first;
        const BigInt t1 = BigInt::mul_mag(a.num, bd);
        const BigInt t2 = BigInt::mul_mag(b.num, ad);
        const BigUint new_den = BigUint::mul(ad, b.den);
        return from_normalized(BigInt::add(t1, t2), new_den);
    }

    static BigRational sub(const BigRational& a, const BigRational& b) {
        return add(a, b.negated());
    }

    static BigRational mul(const BigRational& a, const BigRational& b) {
        if (a.is_zero() || b.is_zero()) return BigRational::zero();
        const BigUint g1 = BigUint::gcd(a.num.mag, b.den);
        const BigUint g2 = BigUint::gcd(b.num.mag, a.den);
        const BigUint n1 = g1.is_one() ? a.num.mag : BigUint::divmod(a.num.mag, g1).first;
        const BigUint d2 = g1.is_one() ? b.den : BigUint::divmod(b.den, g1).first;
        const BigUint n2 = g2.is_one() ? b.num.mag : BigUint::divmod(b.num.mag, g2).first;
        const BigUint d1 = g2.is_one() ? a.den : BigUint::divmod(a.den, g2).first;
        BigRational out;
        out.num = BigInt::from_mag(a.num.neg != b.num.neg, BigUint::mul(n1, n2));
        out.den = BigUint::mul(d1, d2);
        return out;
    }

    static BigRational div(const BigRational& a, const BigRational& b) {
        if (a.is_zero()) return BigRational::zero();
        BigRational inv;
        inv.num = BigInt::from_mag(b.num.neg, b.den);
        inv.den = b.num.mag;
        return mul(a, inv);
    }

    static BigRational midpoint(const BigRational& a, const BigRational& b) {
        return mul(add(a, b), from_ratio(1, 2));
    }

    std::string to_string() const {
        if (den.is_one()) return num.to_string();
        return num.to_string() + "/" + den.to_string();
    }

    // DISPLAY-ONLY approximate conversion (never used inside Sturm logic).
    double to_double_display() const noexcept {
        if (is_zero()) return 0.0;
        const int a_bits = static_cast<int>(num.mag.limbs.size() * 32);
        const int b_bits = static_cast<int>(den.limbs.size() * 32);
        // Scale down safely if limbs exceed IEEE-754 double range (~10^308).
        const int max_bits = std::max(a_bits, b_bits);
        if (max_bits > 900) {
            const size_t drop = static_cast<size_t>((max_bits - 900) / 32);
            double na = 0.0;
            for (size_t i = num.mag.limbs.size(); i-- > drop;) {
                na = std::ldexp(na, 32) + static_cast<double>(num.mag.limbs[i]);
            }
            double da = 0.0;
            for (size_t i = den.limbs.size(); i-- > drop;) {
                da = std::ldexp(da, 32) + static_cast<double>(den.limbs[i]);
            }
            const double val = na / da;
            return num.neg ? -val : val;
        }
        return num.to_double_display() / den.to_double_display();
    }

    friend bool operator==(const BigRational& a, const BigRational& b) { return cmp(a, b) == 0; }
    friend bool operator!=(const BigRational& a, const BigRational& b) { return cmp(a, b) != 0; }
    friend bool operator<(const BigRational& a, const BigRational& b) { return cmp(a, b) < 0; }
    friend bool operator<=(const BigRational& a, const BigRational& b) { return cmp(a, b) <= 0; }
    friend bool operator>(const BigRational& a, const BigRational& b) { return cmp(a, b) > 0; }
    friend bool operator>=(const BigRational& a, const BigRational& b) { return cmp(a, b) >= 0; }
};

using RationalPoly = std::vector<BigRational>;  // ascending [c_0, ..., c_d]
using IntPoly = std::vector<BigInt>;            // ascending [c_0, ..., c_d]

inline void rpoly_trim(RationalPoly& p) {
    while (!p.empty() && p.back().is_zero()) p.pop_back();
}

inline void ipoly_trim(IntPoly& p) {
    while (!p.empty() && p.back().is_zero()) p.pop_back();
}

inline int ipoly_deg(const IntPoly& p) noexcept {
    return static_cast<int>(p.size()) - 1;
}

inline RationalPoly rpoly_mul(const RationalPoly& a, const RationalPoly& b) {
    if (a.empty() || b.empty()) return {};
    RationalPoly out(a.size() + b.size() - 1, BigRational::zero());
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].is_zero()) continue;
        for (size_t j = 0; j < b.size(); ++j) {
            if (b[j].is_zero()) continue;
            out[i + j] = BigRational::add(out[i + j], BigRational::mul(a[i], b[j]));
        }
    }
    rpoly_trim(out);
    return out;
}

// Convert RationalPoly to primitive IntPoly preserving sign strictly everywhere (scale > 0).
inline IntPoly rpoly_to_primitive_pos(const RationalPoly& p_in) {
    RationalPoly p = p_in;
    rpoly_trim(p);
    if (p.empty()) return {};
    BigUint lcm_den = BigUint::one();
    for (const auto& c : p) {
        if (!c.is_zero()) lcm_den = BigUint::lcm(lcm_den, c.den);
    }
    IntPoly out(p.size());
    BigUint g_num;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i].is_zero()) {
            out[i] = BigInt::zero();
        } else {
            const BigUint mult = BigUint::divmod(lcm_den, p[i].den).first;
            out[i] = BigInt::mul_mag(p[i].num, mult);
            g_num = g_num.is_zero() ? out[i].mag : BigUint::gcd(g_num, out[i].mag);
        }
    }
    if (!g_num.is_zero() && !g_num.is_one()) {
        for (auto& c : out) c = BigInt::div_pos(c, g_num);
    }
    ipoly_trim(out);
    return out;
}

// Divide IntPoly by positive content GCD (strictly preserves signs everywhere).
inline void ipoly_primitive_pos_inplace(IntPoly& p) {
    ipoly_trim(p);
    if (p.empty()) return;
    BigUint g;
    for (const auto& c : p) {
        if (!c.is_zero()) {
            g = g.is_zero() ? c.mag : BigUint::gcd(g, c.mag);
            if (g.is_one()) return;
        }
    }
    if (!g.is_zero() && !g.is_one()) {
        for (auto& c : p) c = BigInt::div_pos(c, g);
    }
}

inline IntPoly ipoly_deriv_primitive_pos(const IntPoly& p) {
    if (p.size() <= 1) return {};
    IntPoly d(p.size() - 1);
    for (size_t i = 1; i < p.size(); ++i) {
        d[i - 1] = BigInt::mul(p[i], BigInt::from_i64(static_cast<int64_t>(i)));
    }
    ipoly_primitive_pos_inplace(d);
    return d;
}

// Strictly-positive pseudo-remainder: computes |lc(b)|^k * rem_Q(a, b) with k >= 0.
// Preserves sign identically to exact rational remainder with ZERO fraction arithmetic.
inline IntPoly ipoly_pos_pseudo_rem(const IntPoly& a_in, const IntPoly& b_in) {
    IntPoly a = a_in;
    IntPoly b = b_in;
    ipoly_trim(a);
    ipoly_trim(b);
    const int db = ipoly_deg(b);
    if (db < 0) return {};
    int da = ipoly_deg(a);
    if (da < db) return a;

    const BigUint b_abs_lc = b.back().mag;
    const bool b_neg = b.back().neg;

    for (int shift = da - db; shift >= 0; --shift) {
        const size_t top = static_cast<size_t>(shift + db);
        if (top >= a.size() || a[top].is_zero()) continue;
        // Scale entire remainder by |lc(b)| > 0, then subtract sign(lc(b))*a[top]*b*x^shift.
        const BigInt lead = b_neg ? a[top].negated() : a[top];
        for (size_t i = 0; i < top; ++i) {
            if (!a[i].is_zero()) a[i] = BigInt::mul_mag(a[i], b_abs_lc);
        }
        a[top] = BigInt::zero();
        for (int j = 0; j < db; ++j) {
            const size_t idx = static_cast<size_t>(shift + j);
            if (!b[static_cast<size_t>(j)].is_zero()) {
                a[idx] = BigInt::sub(a[idx], BigInt::mul(lead, b[static_cast<size_t>(j)]));
            }
        }
    }
    ipoly_trim(a);
    ipoly_primitive_pos_inplace(a);
    return a;
}

// Exact GCD in Q[x] returned as primitive IntPoly with positive leading coeff.
inline IntPoly ipoly_gcd(IntPoly a, IntPoly b) {
    ipoly_primitive_pos_inplace(a);
    ipoly_primitive_pos_inplace(b);
    while (!b.empty()) {
        IntPoly r = ipoly_pos_pseudo_rem(a, b);
        a = std::move(b);
        b = std::move(r);
    }
    if (!a.empty() && a.back().neg) {
        for (auto& c : a) c = c.negated();
    }
    return a;
}

// Exact polynomial division in Q[x] for primitive a, b where b | a (returns primitive quotient).
// Uses scaled integer long division (a * lc(b)^k) followed by primitive normalization.
inline IntPoly ipoly_div_exact_primitive(const IntPoly& a_in, const IntPoly& b_in) {
    IntPoly a = a_in;
    IntPoly b = b_in;
    ipoly_trim(a);
    ipoly_trim(b);
    const int da = ipoly_deg(a);
    const int db = ipoly_deg(b);
    if (da < db) return {};
    if (db == 0) {
        if (b[0].neg) {
            for (auto& c : a) c = c.negated();
        }
        ipoly_primitive_pos_inplace(a);
        return a;
    }

    const BigUint b_abs_lc = b.back().mag;
    const bool b_neg = b.back().neg;
    const int qlen = da - db + 1;
    IntPoly q(static_cast<size_t>(qlen), BigInt::zero());

    for (int shift = da - db; shift >= 0; --shift) {
        const size_t top = static_cast<size_t>(shift + db);
        const BigInt coeff_num = b_neg ? a[top].negated() : a[top];
        // Maintain common denominator b_abs_lc: scale previously set q terms by b_abs_lc.
        for (int s2 = shift + 1; s2 < qlen; ++s2) {
            if (!q[static_cast<size_t>(s2)].is_zero()) {
                q[static_cast<size_t>(s2)] = BigInt::mul_mag(q[static_cast<size_t>(s2)], b_abs_lc);
            }
        }
        q[static_cast<size_t>(shift)] = coeff_num;
        if (!coeff_num.is_zero()) {
            for (size_t i = 0; i < top; ++i) {
                if (!a[i].is_zero()) a[i] = BigInt::mul_mag(a[i], b_abs_lc);
            }
            a[top] = BigInt::zero();
            for (int j = 0; j < db; ++j) {
                const size_t idx = static_cast<size_t>(shift + j);
                if (!b[static_cast<size_t>(j)].is_zero()) {
                    a[idx] = BigInt::sub(a[idx], BigInt::mul(coeff_num, b[static_cast<size_t>(j)]));
                }
            }
        }
    }
    ipoly_primitive_pos_inplace(q);
    return q;
}

// Square-free primitive deflation preserving positive leading coefficient (or exact sign of input).
inline IntPoly ipoly_squarefree(const IntPoly& p_in) {
    IntPoly p = p_in;
    ipoly_primitive_pos_inplace(p);
    if (ipoly_deg(p) <= 1) {
        if (!p.empty() && p.back().neg) {
            for (auto& c : p) c = c.negated();
        }
        return p;
    }
    const IntPoly dp = ipoly_deriv_primitive_pos(p);
    const IntPoly g = ipoly_gcd(p, dp);
    IntPoly q = (ipoly_deg(g) > 0) ? ipoly_div_exact_primitive(p, g) : p;
    if (!q.empty() && q.back().neg) {
        for (auto& c : q) c = c.negated();
    }
    return q;
}

// Exact homogeneous sign evaluation sign(p(num / den)) with ZERO fractions and ZERO floats!
// Since den > 0, sum_{i=0}^d c_i * num^i * den^{d-i} has the exact same sign as p(num / den).
inline int ipoly_eval_sign(const IntPoly& p, const BigRational& x) {
    if (p.empty()) return 0;
    const size_t d = p.size() - 1;
    if (d == 0) return p[0].sign();
    if (x.den.is_one()) {
        // Pure Horner evaluation
        BigInt acc = p[d];
        for (size_t i = d; i-- > 0;) {
            acc = BigInt::add(BigInt::mul(acc, x.num), p[i]);
        }
        return acc.sign();
    }
    BigInt acc = p[d];
    BigUint den_pow = BigUint::one();
    for (size_t i = d; i-- > 0;) {
        den_pow = BigUint::mul(den_pow, x.den);
        acc = BigInt::mul(acc, x.num);
        if (!p[i].is_zero()) {
            acc = BigInt::add(acc, BigInt::mul_mag(p[i], den_pow));
        }
    }
    return acc.sign();
}

// Deflate primitive IntPoly p by exact root r = (r.num / r.den), assuming p(r) == 0.
// Uses exact primitive linear divisor (r.den * x - r.num).
inline IntPoly ipoly_deflate_exact_root(const IntPoly& p, const BigRational& r) {
    const int d = ipoly_deg(p);
    if (d <= 0) return {};
    IntPoly lin(2);
    lin[0] = r.num.negated();
    lin[1] = BigInt::from_mag(false, r.den);
    return ipoly_div_exact_primitive(p, lin);
}

using SturmSequence = std::vector<IntPoly>;

inline SturmSequence build_sturm_sequence_int(const IntPoly& p_in) {
    const IntPoly p0 = ipoly_squarefree(p_in);
    SturmSequence seq;
    if (p0.empty()) return seq;
    seq.push_back(p0);
    if (ipoly_deg(p0) == 0) return seq;
    IntPoly p1 = ipoly_deriv_primitive_pos(p0);
    seq.push_back(std::move(p1));
    while (ipoly_deg(seq.back()) > 0) {
        IntPoly r = ipoly_pos_pseudo_rem(seq[seq.size() - 2], seq[seq.size() - 1]);
        if (r.empty()) break;
        for (auto& c : r) c = c.negated();
        seq.push_back(std::move(r));
    }
    return seq;
}

inline SturmSequence build_sturm_sequence(const RationalPoly& p) {
    return build_sturm_sequence_int(rpoly_to_primitive_pos(p));
}

inline int sign_changes_ints(const std::vector<int>& signs) noexcept {
    int prev = 0;
    int cnt = 0;
    for (int s : signs) {
        if (s == 0) continue;
        if (prev != 0 && s != prev) ++cnt;
        prev = s;
    }
    return cnt;
}

inline int sturm_variations_at(const SturmSequence& seq, const BigRational& x) {
    std::vector<int> signs;
    signs.reserve(seq.size());
    for (const auto& poly : seq) {
        signs.push_back(ipoly_eval_sign(poly, x));
    }
    return sign_changes_ints(signs);
}

inline int sturm_variations_inf(const SturmSequence& seq, bool pos_inf) {
    std::vector<int> signs;
    signs.reserve(seq.size());
    for (const auto& poly : seq) {
        int s = poly.back().sign();
        if (!pos_inf && ((ipoly_deg(poly) & 1) != 0)) s = -s;
        signs.push_back(s);
    }
    return sign_changes_ints(signs);
}

inline int sturm_count_all_real(const SturmSequence& seq) {
    return sturm_variations_inf(seq, false) - sturm_variations_inf(seq, true);
}

inline int sturm_count_open(const SturmSequence& seq, const BigRational& a, const BigRational& b) {
    if (seq.empty() || !(a < b)) return 0;
    const IntPoly& p0 = seq[0];
    const bool at_a = (ipoly_eval_sign(p0, a) == 0);
    const bool at_b = (ipoly_eval_sign(p0, b) == 0);
    if (!at_a && !at_b) {
        return sturm_variations_at(seq, a) - sturm_variations_at(seq, b);
    }
    IntPoly q = p0;
    if (at_a) q = ipoly_deflate_exact_root(q, a);
    if (at_b) q = ipoly_deflate_exact_root(q, b);
    const SturmSequence sub_seq = build_sturm_sequence_int(q);
    return sturm_variations_at(sub_seq, a) - sturm_variations_at(sub_seq, b);
}

inline int sturm_count_closed(const SturmSequence& seq, const BigRational& a, const BigRational& b) {
    if (seq.empty() || a > b) return 0;
    const IntPoly& p0 = seq[0];
    int cnt = 0;
    if (ipoly_eval_sign(p0, a) == 0) ++cnt;
    if (b > a && ipoly_eval_sign(p0, b) == 0) ++cnt;
    if (b > a) cnt += sturm_count_open(seq, a, b);
    return cnt;
}

struct RootInterval {
    BigRational lo;
    BigRational hi;

    BigRational width() const { return BigRational::sub(hi, lo); }
};

inline std::vector<RootInterval> sturm_isolate_roots(
    const RationalPoly& p,
    const BigRational& a,
    const BigRational& b,
    const BigRational& max_width) {
    const SturmSequence seq = build_sturm_sequence(p);
    std::vector<RootInterval> found;
    if (seq.empty() || a > b) return found;

    IntPoly q = seq[0];
    if (ipoly_eval_sign(q, a) == 0) {
        found.push_back(RootInterval{a, a});
        q = ipoly_deflate_exact_root(q, a);
    }
    if (b > a && ipoly_eval_sign(q, b) == 0) {
        found.push_back(RootInterval{b, b});
        q = ipoly_deflate_exact_root(q, b);
    }
    if (!(a < b) || ipoly_deg(q) <= 0) {
        std::sort(found.begin(), found.end(),
                  [](const RootInterval& x, const RootInterval& y) { return x.lo < y.lo; });
        return found;
    }

    SturmSequence q_seq = build_sturm_sequence_int(q);
    struct Frame {
        BigRational lo;
        BigRational hi;
        int vlo;
        int vhi;
    };
    std::vector<Frame> stack;
    const int va = sturm_variations_at(q_seq, a);
    const int vb = sturm_variations_at(q_seq, b);
    if (va - vb > 0) {
        stack.push_back(Frame{a, b, va, vb});
    }

    while (!stack.empty()) {
        Frame fr = std::move(stack.back());
        stack.pop_back();
        const int n_roots = fr.vlo - fr.vhi;
        if (n_roots <= 0) continue;
        if (n_roots == 1 && BigRational::sub(fr.hi, fr.lo) <= max_width) {
            found.push_back(RootInterval{std::move(fr.lo), std::move(fr.hi)});
            continue;
        }
        const BigRational mid = BigRational::midpoint(fr.lo, fr.hi);
        if (ipoly_eval_sign(q, mid) == 0) {
            found.push_back(RootInterval{mid, mid});
            q = ipoly_deflate_exact_root(q, mid);
            q_seq = build_sturm_sequence_int(q);
            const int vlo2 = sturm_variations_at(q_seq, fr.lo);
            const int vmid2 = sturm_variations_at(q_seq, mid);
            const int vhi2 = sturm_variations_at(q_seq, fr.hi);
            if (vmid2 - vhi2 > 0) stack.push_back(Frame{mid, fr.hi, vmid2, vhi2});
            if (vlo2 - vmid2 > 0) stack.push_back(Frame{fr.lo, mid, vlo2, vmid2});
            continue;
        }
        const int vmid = sturm_variations_at(q_seq, mid);
        if (vmid - fr.vhi > 0) stack.push_back(Frame{mid, fr.hi, vmid, fr.vhi});
        if (fr.vlo - vmid > 0) stack.push_back(Frame{fr.lo, mid, fr.vlo, vmid});
    }

    std::sort(found.begin(), found.end(),
              [](const RootInterval& x, const RootInterval& y) { return x.lo < y.lo; });
    return found;
}

// Exact Gaussian elimination over Q (BigRational, zero floats).
inline std::vector<BigRational> solve_linear_exact_rational(
    const std::vector<std::vector<BigRational>>& A,
    const std::vector<BigRational>& rhs) {
    const size_t n = rhs.size();
    std::vector<std::vector<BigRational>> M(n, std::vector<BigRational>(n + 1));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) M[i][j] = A[i][j];
        M[i][n] = rhs[i];
    }
    for (size_t col = 0; col < n; ++col) {
        size_t piv = n;
        for (size_t r = col; r < n; ++r) {
            if (!M[r][col].is_zero()) {
                piv = r;
                break;
            }
        }
        if (piv == n) return {};
        if (piv != col) std::swap(M[col], M[piv]);
        const BigRational pv = M[col][col];
        for (size_t j = col; j <= n; ++j) M[col][j] = BigRational::div(M[col][j], pv);
        for (size_t r = 0; r < n; ++r) {
            if (r != col && !M[r][col].is_zero()) {
                const BigRational fac = M[r][col];
                for (size_t j = col; j <= n; ++j) {
                    M[r][j] = BigRational::sub(M[r][j], BigRational::mul(fac, M[col][j]));
                }
            }
        }
    }
    std::vector<BigRational> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = M[i][n];
    return out;
}

// Exact Toeplitz Pade [L/M] approximant P(x)/Q(x) for exp(-x) over Q.
inline std::pair<RationalPoly, RationalPoly> exact_pade_exp_neg_x(int L, int M) {
    const int deg_sum = L + M;
    std::vector<BigRational> c(static_cast<size_t>(deg_sum + 1));
    BigUint fact = BigUint::one();
    for (int k = 0; k <= deg_sum; ++k) {
        if (k > 0) fact = BigUint::mul_u32(fact, static_cast<uint32_t>(k));
        c[static_cast<size_t>(k)] = BigRational::from_normalized(
            BigInt::from_i64((k & 1) ? -1 : 1), fact);
    }
    std::vector<std::vector<BigRational>> A(
        static_cast<size_t>(M),
        std::vector<BigRational>(static_cast<size_t>(M), BigRational::zero()));
    std::vector<BigRational> rhs(static_cast<size_t>(M), BigRational::zero());
    for (int i = 1; i <= M; ++i) {
        rhs[static_cast<size_t>(i - 1)] = c[static_cast<size_t>(L + i)].negated();
        for (int j = 1; j <= M; ++j) {
            const int idx = L + i - j;
            A[static_cast<size_t>(i - 1)][static_cast<size_t>(j - 1)] =
                (idx >= 0) ? c[static_cast<size_t>(idx)] : BigRational::zero();
        }
    }
    const std::vector<BigRational> q_tail = solve_linear_exact_rational(A, rhs);
    RationalPoly Q;
    Q.reserve(static_cast<size_t>(M + 1));
    Q.push_back(BigRational::one());
    for (const auto& qv : q_tail) Q.push_back(qv);
    RationalPoly P;
    P.reserve(static_cast<size_t>(L + 1));
    for (int k = 0; k <= L; ++k) {
        BigRational s = BigRational::zero();
        const int lim = std::min(k, M);
        for (int j = 0; j <= lim; ++j) {
            s = BigRational::add(s, BigRational::mul(c[static_cast<size_t>(k - j)],
                                                     Q[static_cast<size_t>(j)]));
        }
        P.push_back(s);
    }
    rpoly_trim(P);
    rpoly_trim(Q);
    return {std::move(P), std::move(Q)};
}

// Naive float grid sign-change baseline (for demonstrating grid pole blindness ONLY).
inline int grid_sign_change_pole_detector(
    const RationalPoly& poly_rat, double a, double b, int n_pts) {
    std::vector<double> cf(poly_rat.size());
    for (size_t i = 0; i < poly_rat.size(); ++i) cf[i] = poly_rat[i].to_double_display();
    auto ev = [&](double x) {
        double acc = 0.0;
        for (size_t i = cf.size(); i-- > 0;) acc = acc * x + cf[i];
        return acc;
    };
    int changes = 0;
    double prev = ev(a);
    const double step = (b - a) / static_cast<double>(n_pts);
    for (int k = 1; k <= n_pts; ++k) {
        const double x = a + static_cast<double>(k) * step;
        const double cur = ev(x);
        if (prev == 0.0 || (prev > 0.0 && cur < 0.0) || (prev < 0.0 && cur > 0.0)) {
            ++changes;
        }
        prev = cur;
    }
    return changes;
}

// =============================================================================
// PILLAR 3: V25-C2 — Exact Per-Chip Dilworth DAG Minimum Queue-Chain Decomp
// =============================================================================

struct DagEdge {
    int u = 0;
    int v = 0;
};

struct BitRow {
    std::vector<uint64_t> words;

    explicit BitRow(int n = 0) : words(static_cast<size_t>((n + 63) / 64), 0ULL) {}

    void set(int bit) noexcept {
        words[static_cast<size_t>(bit >> 6)] |= (1ULL << (bit & 63));
    }

    bool test(int bit) const noexcept {
        return ((words[static_cast<size_t>(bit >> 6)] >> (bit & 63)) & 1ULL) != 0ULL;
    }

    void or_with(const BitRow& other) noexcept {
        for (size_t i = 0; i < words.size(); ++i) words[i] |= other.words[i];
    }

    int popcount() const noexcept {
        int c = 0;
        for (uint64_t w : words) c += std::popcount(w);
        return c;
    }
};

struct TopoResult {
    bool is_dag = false;
    std::vector<int> order;
    std::vector<std::vector<int>> adj;
};

inline TopoResult topo_sort_dag(int n, const std::vector<DagEdge>& edges) {
    TopoResult res;
    if (n < 0) return res;
    const size_t nu = static_cast<size_t>(n);
    res.adj.assign(nu, {});
    std::vector<int> indeg(nu, 0);
    for (const auto& e : edges) {
        if (e.u < 0 || e.u >= n || e.v < 0 || e.v >= n || e.u == e.v) return res;
        res.adj[static_cast<size_t>(e.u)].push_back(e.v);
        ++indeg[static_cast<size_t>(e.v)];
    }
    std::queue<int> q;
    for (int u = 0; u < n; ++u) {
        if (indeg[static_cast<size_t>(u)] == 0) q.push(u);
    }
    res.order.reserve(nu);
    while (!q.empty()) {
        const int u = q.front();
        q.pop();
        res.order.push_back(u);
        for (int v : res.adj[static_cast<size_t>(u)]) {
            if (--indeg[static_cast<size_t>(v)] == 0) q.push(v);
        }
    }
    res.is_dag = (static_cast<int>(res.order.size()) == n);
    return res;
}

struct TransitiveClosure {
    bool is_dag = false;
    std::vector<BitRow> reach;
    std::vector<int> order;
};

inline TransitiveClosure transitive_closure_bits(int n, const std::vector<DagEdge>& edges) {
    TransitiveClosure tc;
    TopoResult tr = topo_sort_dag(n, edges);
    if (!tr.is_dag) return tc;
    tc.is_dag = true;
    tc.order = std::move(tr.order);
    tc.reach.assign(static_cast<size_t>(n), BitRow(n));
    for (size_t idx = tc.order.size(); idx-- > 0;) {
        const int u = tc.order[idx];
        BitRow& ru = tc.reach[static_cast<size_t>(u)];
        for (int v : tr.adj[static_cast<size_t>(u)]) {
            ru.set(v);
            ru.or_with(tc.reach[static_cast<size_t>(v)]);
        }
    }
    return tc;
}

struct HopcroftKarpResult {
    int matching_size = 0;
    std::vector<int> pair_u;
    std::vector<int> pair_v;
};

inline HopcroftKarpResult hopcroft_karp(
    int n_left, int n_right, const std::vector<std::vector<int>>& adj_left) {
    constexpr int kInf = 1000000000;
    HopcroftKarpResult res;
    res.pair_u.assign(static_cast<size_t>(n_left), -1);
    res.pair_v.assign(static_cast<size_t>(n_right), -1);
    std::vector<int> dist(static_cast<size_t>(n_left), kInf);
    std::queue<int> q;

    auto bfs = [&]() -> bool {
        bool found_aug = false;
        for (int u = 0; u < n_left; ++u) {
            if (res.pair_u[static_cast<size_t>(u)] == -1) {
                dist[static_cast<size_t>(u)] = 0;
                q.push(u);
            } else {
                dist[static_cast<size_t>(u)] = kInf;
            }
        }
        while (!q.empty()) {
            const int u = q.front();
            q.pop();
            const int du = dist[static_cast<size_t>(u)];
            for (int v : adj_left[static_cast<size_t>(u)]) {
                const int pu = res.pair_v[static_cast<size_t>(v)];
                if (pu == -1) {
                    found_aug = true;
                } else if (dist[static_cast<size_t>(pu)] == kInf) {
                    dist[static_cast<size_t>(pu)] = du + 1;
                    q.push(pu);
                }
            }
        }
        return found_aug;
    };

    auto dfs = [&](auto&& self, int u) -> bool {
        const int du = dist[static_cast<size_t>(u)];
        for (int v : adj_left[static_cast<size_t>(u)]) {
            const int pu = res.pair_v[static_cast<size_t>(v)];
            if (pu == -1 || (dist[static_cast<size_t>(pu)] == du + 1 && self(self, pu))) {
                res.pair_u[static_cast<size_t>(u)] = v;
                res.pair_v[static_cast<size_t>(v)] = u;
                return true;
            }
        }
        dist[static_cast<size_t>(u)] = kInf;
        return false;
    };

    while (bfs()) {
        for (int u = 0; u < n_left; ++u) {
            if (res.pair_u[static_cast<size_t>(u)] == -1 && dfs(dfs, u)) {
                ++res.matching_size;
            }
        }
    }
    return res;
}

struct DilworthResult {
    bool ok = false;
    int n = 0;
    int matching_size = 0;
    int width = 0;
    int comp_pairs_in_antichain = 0;
    int konig_cover_size = 0;
    std::vector<std::vector<int>> chains;
    std::vector<int> antichain;
    std::vector<BitRow> reach;
};

inline DilworthResult dilworth_decompose(int n, const std::vector<DagEdge>& edges) {
    DilworthResult out;
    out.n = n;
    if (n == 0) {
        out.ok = true;
        return out;
    }
    TransitiveClosure tc = transitive_closure_bits(n, edges);
    if (!tc.is_dag) return out;
    out.reach = std::move(tc.reach);

    const size_t nu = static_cast<size_t>(n);
    std::vector<std::vector<int>> adj_left(nu);
    for (int u = 0; u < n; ++u) {
        const BitRow& ru = out.reach[static_cast<size_t>(u)];
        for (int v = 0; v < n; ++v) {
            if (ru.test(v)) adj_left[static_cast<size_t>(u)].push_back(v);
        }
    }

    const HopcroftKarpResult hk = hopcroft_karp(n, n, adj_left);
    out.matching_size = hk.matching_size;
    out.width = n - hk.matching_size;

    // Reconstruct minimum chain partition
    for (int u = 0; u < n; ++u) {
        if (hk.pair_v[static_cast<size_t>(u)] == -1) {
            std::vector<int> ch;
            int cur = u;
            while (cur != -1) {
                ch.push_back(cur);
                cur = hk.pair_u[static_cast<size_t>(cur)];
            }
            out.chains.push_back(std::move(ch));
        }
    }

    // Konig alternating reachability from unmatched vertices in L
    std::vector<uint8_t> vis_l(nu, 0);
    std::vector<uint8_t> vis_r(nu, 0);
    std::queue<int> q;
    for (int u = 0; u < n; ++u) {
        if (hk.pair_u[static_cast<size_t>(u)] == -1) {
            vis_l[static_cast<size_t>(u)] = 1;
            q.push(u);
        }
    }
    while (!q.empty()) {
        const int u = q.front();
        q.pop();
        for (int v : adj_left[static_cast<size_t>(u)]) {
            if (v != hk.pair_u[static_cast<size_t>(u)] && !vis_r[static_cast<size_t>(v)]) {
                vis_r[static_cast<size_t>(v)] = 1;
                const int w = hk.pair_v[static_cast<size_t>(v)];
                if (w != -1 && !vis_l[static_cast<size_t>(w)]) {
                    vis_l[static_cast<size_t>(w)] = 1;
                    q.push(w);
                }
            }
        }
    }

    int cover_sz = 0;
    for (int u = 0; u < n; ++u) {
        const bool in_cl = (vis_l[static_cast<size_t>(u)] == 0);
        const bool in_cr = (vis_r[static_cast<size_t>(u)] != 0);
        if (in_cl) ++cover_sz;
        if (in_cr) ++cover_sz;
        if (!in_cl && !in_cr) out.antichain.push_back(u);
    }
    out.konig_cover_size = cover_sz;

    // Self-verify Dilworth certificate mathematically
    bool cert_ok = (static_cast<int>(out.chains.size()) == out.width) &&
                   (static_cast<int>(out.antichain.size()) == out.width) &&
                   (out.konig_cover_size == out.matching_size);
    std::vector<uint8_t> seen(nu, 0);
    int seen_cnt = 0;
    for (const auto& ch : out.chains) {
        for (size_t i = 0; i < ch.size(); ++i) {
            const int u = ch[i];
            if (u < 0 || u >= n || seen[static_cast<size_t>(u)]) {
                cert_ok = false;
                break;
            }
            seen[static_cast<size_t>(u)] = 1;
            ++seen_cnt;
            if (i + 1 < ch.size()) {
                if (!out.reach[static_cast<size_t>(u)].test(ch[i + 1])) cert_ok = false;
            }
        }
    }
    if (seen_cnt != n) cert_ok = false;

    int comp_pairs = 0;
    for (size_t i = 0; i < out.antichain.size(); ++i) {
        const int u = out.antichain[i];
        for (size_t j = i + 1; j < out.antichain.size(); ++j) {
            const int v = out.antichain[j];
            if (out.reach[static_cast<size_t>(u)].test(v) ||
                out.reach[static_cast<size_t>(v)].test(u)) {
                ++comp_pairs;
            }
        }
    }
    out.comp_pairs_in_antichain = comp_pairs;
    out.ok = cert_ok && (comp_pairs == 0);
    return out;
}

// Greedy longest-chain peeling baseline (strictly suboptimal on general posets).
inline int greedy_chain_cover_count(int n, const std::vector<BitRow>& reach) {
    const size_t nu = static_cast<size_t>(n);
    std::vector<uint8_t> alive(nu, 1);
    std::vector<int> out_count(nu, 0);
    for (int u = 0; u < n; ++u) out_count[static_cast<size_t>(u)] = reach[static_cast<size_t>(u)].popcount();

    int remaining = n;
    int chains = 0;
    std::vector<int> rem_list;
    std::vector<int> dp(nu, 1);
    std::vector<int> nxt(nu, -1);

    while (remaining > 0) {
        rem_list.clear();
        for (int u = 0; u < n; ++u) {
            if (alive[static_cast<size_t>(u)]) rem_list.push_back(u);
        }
        std::sort(rem_list.begin(), rem_list.end(), [&](int a, int b) {
            if (out_count[static_cast<size_t>(a)] != out_count[static_cast<size_t>(b)]) {
                return out_count[static_cast<size_t>(a)] < out_count[static_cast<size_t>(b)];
            }
            return a < b;
        });
        for (int u : rem_list) {
            const BitRow& ru = reach[static_cast<size_t>(u)];
            int best_len = 1;
            int best_v = -1;
            for (int v : rem_list) {
                if (ru.test(v) && dp[static_cast<size_t>(v)] + 1 > best_len) {
                    best_len = dp[static_cast<size_t>(v)] + 1;
                    best_v = v;
                }
            }
            dp[static_cast<size_t>(u)] = best_len;
            nxt[static_cast<size_t>(u)] = best_v;
        }
        // Choose longest chain, tie-break by smallest vertex id
        int start = rem_list[0];
        for (int u : rem_list) {
            const int du = dp[static_cast<size_t>(u)];
            const int ds = dp[static_cast<size_t>(start)];
            if (du > ds || (du == ds && u < start)) start = u;
        }
        int cur = start;
        while (cur != -1) {
            alive[static_cast<size_t>(cur)] = 0;
            --remaining;
            cur = nxt[static_cast<size_t>(cur)];
        }
        ++chains;
    }
    return chains;
}

// Exact 2^n brute-force oracle for small posets (n <= 16).
inline int brute_force_max_antichain(int n, const std::vector<BitRow>& reach) {
    if (n <= 0 || n > 16) return -1;
    std::vector<uint32_t> comp(static_cast<size_t>(n), 0U);
    for (int u = 0; u < n; ++u) {
        for (int v = 0; v < n; ++v) {
            if (reach[static_cast<size_t>(u)].test(v) || reach[static_cast<size_t>(v)].test(u)) {
                comp[static_cast<size_t>(u)] |= (1U << v);
            }
        }
    }
    int best = 0;
    const uint32_t total = 1U << n;
    for (uint32_t mask = 1U; mask < total; ++mask) {
        const int sz = std::popcount(mask);
        if (sz <= best) continue;
        bool ok = true;
        uint32_t tmp = mask;
        while (tmp != 0U) {
            const int u = std::countr_zero(tmp);
            if ((comp[static_cast<size_t>(u)] & mask) != 0U) {
                ok = false;
                break;
            }
            tmp &= (tmp - 1U);
        }
        if (ok) best = sz;
    }
    return best;
}

inline std::vector<DagEdge> gen_random_dag(int n, double edge_prob, uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<DagEdge> edges;
    for (int u = 0; u < n; ++u) {
        for (int v = u + 1; v < n; ++v) {
            if (rng.next_f64() < edge_prob) {
                edges.push_back(DagEdge{u, v});
            }
        }
    }
    return edges;
}

enum class CoreV8Subsystem : int {
    XtxGdp = 0,
    XtxMoe = 1,
    Pro7DiffKv = 2,
    OcuLinkDma = 3,
    Ccd0HnswSam = 4,
    Count = 5
};

enum class ChipDomain : int {
    Xtx = 0,
    Pro7 = 1,
    OcuLink = 2,
    Ccd0 = 3,
    Count = 4
};

inline ChipDomain subsystem_to_chip(int subsystem_id) noexcept {
    switch (subsystem_id) {
        case 0:
        case 1: return ChipDomain::Xtx;
        case 2: return ChipDomain::Pro7;
        case 3: return ChipDomain::OcuLink;
        default: return ChipDomain::Ccd0;
    }
}

struct MultiChipDag {
    int n = 0;
    std::vector<DagEdge> edges;
    std::vector<int> subsystems;  // CoreV8Subsystem id per node
    std::vector<int> chips;       // ChipDomain id per node (4 physical domains)
};

inline MultiChipDag gen_core_v8_multichip_dag(int n, uint64_t seed) {
    SplitMix64 rng(seed);
    MultiChipDag dag;
    dag.n = n;
    const int ops_per_wave = (n == 16) ? 4 : ((n == 32) ? 6 : 8);
    dag.subsystems.resize(static_cast<size_t>(n));
    dag.chips.resize(static_cast<size_t>(n));
    std::vector<int> waves(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int w_id = i / ops_per_wave;
        waves[static_cast<size_t>(i)] = w_id;
        const int sub = (i + (w_id % 3)) % static_cast<int>(CoreV8Subsystem::Count);
        dag.subsystems[static_cast<size_t>(i)] = sub;
        dag.chips[static_cast<size_t>(i)] = static_cast<int>(subsystem_to_chip(sub));
    }

    for (int u = 0; u < n; ++u) {
        const int wu = waves[static_cast<size_t>(u)];
        const int cu = dag.subsystems[static_cast<size_t>(u)];
        for (int v = u + 1; v < n; ++v) {
            const int wv = waves[static_cast<size_t>(v)];
            const int cv = dag.subsystems[static_cast<size_t>(v)];
            const int dw = wv - wu;
            if (dw == 0) {
                if ((cu == 4 && cv == 3) || (cu == 3 && cv == 2) || (cu == 0 && cv == 1)) {
                    if (rng.next_f64() < 0.45) dag.edges.push_back(DagEdge{u, v});
                }
            } else if (dw == 1) {
                const double p_dep = (cu == cv) ? 0.55 : 0.28;
                if (rng.next_f64() < p_dep) dag.edges.push_back(DagEdge{u, v});
            } else if (dw == 2) {
                if ((cu == 0 || cu == 2) && (cv == 0 || cv == 1 || cv == 2) && rng.next_f64() < 0.14) {
                    dag.edges.push_back(DagEdge{u, v});
                }
            }
        }
    }
    return dag;
}

struct PerChipDilworthResult {
    bool ok = false;
    int total_queues = 0;
    int num_domains = 0;
    std::vector<int> domain_widths;
    // Chains expressed in original DAG node IDs; every chain lies strictly inside one domain.
    std::vector<std::vector<int>> domain_chains_global_ids;
    int cross_domain_violations = 0;
};

inline PerChipDilworthResult chip_partitioned_dilworth(
    int n,
    const std::vector<DagEdge>& edges,
    const std::vector<int>& domain_ids,
    int num_domains) {
    PerChipDilworthResult out;
    out.num_domains = num_domains;
    out.domain_widths.assign(static_cast<size_t>(num_domains), 0);
    if (static_cast<int>(domain_ids.size()) != n || num_domains <= 0) return out;
    TransitiveClosure tc = transitive_closure_bits(n, edges);
    if (!tc.is_dag) return out;

    bool all_ok = true;
    for (int d = 0; d < num_domains; ++d) {
        std::vector<int> nodes;
        for (int u = 0; u < n; ++u) {
            if (domain_ids[static_cast<size_t>(u)] == d) nodes.push_back(u);
        }
        if (nodes.empty()) continue;
        std::vector<int> idx_map(static_cast<size_t>(n), -1);
        for (size_t idx = 0; idx < nodes.size(); ++idx) {
            idx_map[static_cast<size_t>(nodes[idx])] = static_cast<int>(idx);
        }
        std::vector<DagEdge> sub_edges;
        for (int u : nodes) {
            const BitRow& ru = tc.reach[static_cast<size_t>(u)];
            for (int v : nodes) {
                if (u != v && ru.test(v)) {
                    sub_edges.push_back(DagEdge{idx_map[static_cast<size_t>(u)],
                                                idx_map[static_cast<size_t>(v)]});
                }
            }
        }
        DilworthResult dr = dilworth_decompose(static_cast<int>(nodes.size()), sub_edges);
        if (!dr.ok) all_ok = false;
        out.domain_widths[static_cast<size_t>(d)] = dr.width;
        out.total_queues += dr.width;
        for (const auto& ch : dr.chains) {
            std::vector<int> gch;
            gch.reserve(ch.size());
            for (int local_id : ch) {
                const int gid = nodes[static_cast<size_t>(local_id)];
                if (domain_ids[static_cast<size_t>(gid)] != d) ++out.cross_domain_violations;
                gch.push_back(gid);
            }
            out.domain_chains_global_ids.push_back(std::move(gch));
        }
    }
    out.ok = all_ok && (out.cross_domain_violations == 0);
    return out;
}

}  // namespace w149b
}  // namespace nemochonk
}  // namespace hf
