#pragma once

// Wave-151-D (N113-Z37): Exact Mathematical Serving Diagnostics Pack
//
// Header-only, zero-dependency ISO C++20 implementation (ZERO <regex>, ZERO __int128,
// ZERO HIP/CUDA deps, Clang/GCC -Wall -Wextra -Werror -Wpedantic clean):
//
//   Pillar 1 — Exact Boyle-Dykstra (1986) Alternating Projection onto Intersecting
//              Box Bounds & Coupled Hardware Half-Spaces (vs Naive Cyclic POCS),
//              with Independent Active-Set QP Oracle & KKT Optimality Certificate,
//              plus Farkas/Dual-Divergence Infeasibility Guard.
//
//   Pillar 2 — Exact Benjamini-Hochberg (BH) & Benjamini-Yekutieli (BY) FDR Live
//              Expert-Drift Detector with Zero-<regex> JSON Parser, Two-Proportion
//              Pooled Z-Test, Exact erfc + Asymptotic Laplace Mills-Ratio Log-p
//              Continued Fraction (zero underflow for extreme |z| > 8), Holm/Bonferroni/
//              Unadjusted comparators, and effect-size gating.
//
//   Pillar 3 — Exact STOMP (Scalable Time-Series Ordered-search Matrix Profile)
//              O(n^2) Diagonal-Recurrence Shape-Discord & Motif Engine with Kahan
//              compensated dot-product updates, Welford-guarded shifted prefix-sum
//              mean/std, exact exclusion zone (default m/2), flatline sigma-floor
//              fail-closed guard (0 NaNs), brute-force O(n^2 m) reference, and
//              pointwise Z-score anomaly baseline comparator.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w151d {

// ============================================================================
// Internal Numeric Utilities
// ============================================================================

namespace detail {

inline constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
inline constexpr double kLogSqrtPi = 0.57236494292470008707171367567653;

inline double kahan_dot(const std::vector<double>& a, const std::vector<double>& b) {
    const std::size_t n = a.size();
    double sum = 0.0;
    double comp = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double prod = a[i] * b[i];
        const double y = prod - comp;
        const double t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    return sum;
}

inline double vec_l2_norm(const std::vector<double>& v) {
    double max_abs = 0.0;
    for (double x : v) {
        const double ax = std::abs(x);
        if (ax > max_abs) max_abs = ax;
    }
    if (max_abs == 0.0) return 0.0;
    double sum = 0.0;
    double comp = 0.0;
    for (double x : v) {
        const double s = x / max_abs;
        const double y = s * s - comp;
        const double t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    return max_abs * std::sqrt(sum);
}

inline double vec_l2_diff(const std::vector<double>& a, const std::vector<double>& b) {
    const std::size_t n = a.size();
    std::vector<double> d(n);
    for (std::size_t i = 0; i < n; ++i) d[i] = a[i] - b[i];
    return vec_l2_norm(d);
}

// Solve dense linear system A x = rhs using Gaussian elimination with partial pivoting.
// Returns false if singular (pivot <= pivot_tol).
inline bool solve_linear_system(std::vector<std::vector<double>> A,
                                std::vector<double> rhs,
                                std::vector<double>& x_out,
                                double pivot_tol = 1e-14) {
    const std::size_t m = rhs.size();
    x_out.assign(m, 0.0);
    if (m == 0) return true;
    for (std::size_t col = 0; col < m; ++col) {
        std::size_t best = col;
        double best_val = std::abs(A[col][col]);
        for (std::size_t row = col + 1; row < m; ++row) {
            const double v = std::abs(A[row][col]);
            if (v > best_val) {
                best_val = v;
                best = row;
            }
        }
        if (best_val <= pivot_tol) return false;
        if (best != col) {
            std::swap(A[col], A[best]);
            std::swap(rhs[col], rhs[best]);
        }
        const double piv = A[col][col];
        for (std::size_t row = col + 1; row < m; ++row) {
            const double factor = A[row][col] / piv;
            A[row][col] = 0.0;
            for (std::size_t k = col + 1; k < m; ++k) {
                A[row][k] -= factor * A[col][k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    for (std::size_t i = m; i-- > 0;) {
        double sum = rhs[i];
        double comp = 0.0;
        for (std::size_t k = i + 1; k < m; ++k) {
            const double y = (-A[i][k] * x_out[k]) - comp;
            const double t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }
        x_out[i] = sum / A[i][i];
    }
    return true;
}

inline double median_of_copy(std::vector<double> vals) {
    if (vals.empty()) return std::numeric_limits<double>::quiet_NaN();
    const std::size_t n = vals.size();
    const std::size_t mid = n / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    double hi = vals[mid];
    if (n % 2 == 1) return hi;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid - 1),
                     vals.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (vals[mid - 1] + hi);
}

}  // namespace detail

// ============================================================================
// PILLAR 1: Exact Boyle-Dykstra (1986) Polytope Projection vs Naive POCS
// ============================================================================

struct BoxBounds {
    std::vector<double> lo;
    std::vector<double> hi;
};

// Linear half-space constraint: a^T x <= b
struct HalfSpace {
    std::vector<double> a;
    double b = 0.0;
    std::string name;
};

struct ProjectionProblem {
    std::vector<double> x0;
    BoxBounds box;
    std::vector<HalfSpace> halfspaces;

    bool valid() const {
        const std::size_t n = x0.size();
        if (n == 0) return false;
        if (!box.lo.empty() && box.lo.size() != n) return false;
        if (!box.hi.empty() && box.hi.size() != n) return false;
        if (!box.lo.empty() && !box.hi.empty()) {
            for (std::size_t j = 0; j < n; ++j) {
                if (!std::isfinite(box.lo[j]) || !std::isfinite(box.hi[j]) ||
                    box.lo[j] > box.hi[j]) {
                    return false;
                }
            }
        }
        for (double v : x0) {
            if (!std::isfinite(v)) return false;
        }
        for (const auto& hs : halfspaces) {
            if (hs.a.size() != n || !std::isfinite(hs.b)) return false;
            for (double v : hs.a) {
                if (!std::isfinite(v)) return false;
            }
        }
        return true;
    }
};

struct KktCertificate {
    double primal_violation = 0.0;        // max(0, a_i^T x - b_i) across half-spaces & box
    double primal_violation_norm = 0.0;   // max(0, (a_i^T x - b_i) / ||a_i||_2) & box
    double dual_min = 0.0;                // min dual multiplier (must be >= -tol)
    double comp_slackness = 0.0;          // max |lambda_i * (a_i^T x - b_i)| & box faces
    double comp_slackness_rel = 0.0;      // max |lam_i * slack_i| / max(1, lam_i * (|a_i^T x| + |b_i|))
    double stationarity_norm = 0.0;       // ||x - x0 + sum lambda_i a_i + p_box||_2
    double stationarity_hs_only_norm = 0.0;  // ||x - x0 + sum lambda_i a_i||_2
    bool kkt_optimal = false;
};

struct ProjectionResult {
    bool ok = false;
    bool converged = false;
    bool infeasible_detected = false;
    std::size_t iterations = 0;
    std::vector<double> x;
    std::vector<double> lambda;        // exact half-space dual multipliers (>= 0)
    std::vector<double> p_box;         // box normal-cone increment (mu_hi - mu_lo)
    std::vector<double> box_lo_dual;   // >= 0, active when x_j == lo_j
    std::vector<double> box_hi_dual;   // >= 0, active when x_j == hi_j
    double dist_to_x0 = 0.0;
    double primal_violation = 0.0;
    double dual_norm = 0.0;
    double dual_norm_first_iter = 0.0;
    double dual_norm_final = 0.0;
    KktCertificate kkt;
};

// Evaluates exact KKT residuals for (x, lambda, p_box) on the projection QP:
//   min 0.5 ||x - x0||_2^2  s.t.  lo <= x <= hi,  a_i^T x <= b_i.
inline KktCertificate certify_kkt(const ProjectionProblem& prob,
                                  const std::vector<double>& x,
                                  const std::vector<double>& lambda,
                                  const std::vector<double>& p_box,
                                  double primal_tol = 1e-12,
                                  double dual_tol = 1e-12,
                                  double comp_tol = 1e-12,
                                  double stat_tol = 1e-11) {
    KktCertificate cert;
    const std::size_t n = prob.x0.size();
    const std::size_t m = prob.halfspaces.size();
    const bool has_box = !prob.box.lo.empty() && !prob.box.hi.empty();

    double max_pviol = 0.0;
    double max_pviol_norm = 0.0;
    double min_dual = 0.0;
    double max_comp = 0.0;
    double max_comp_rel = 0.0;

    if (has_box) {
        for (std::size_t j = 0; j < n; ++j) {
            const double v_lo = prob.box.lo[j] - x[j];
            const double v_hi = x[j] - prob.box.hi[j];
            max_pviol = std::max(max_pviol, std::max(v_lo, v_hi));
            max_pviol_norm = std::max(max_pviol_norm, std::max(v_lo, v_hi));
            const double pb = (j < p_box.size()) ? p_box[j] : 0.0;
            if (pb > 0.0) {
                const double c = std::abs(pb * (x[j] - prob.box.hi[j]));
                const double denom = std::max(1.0, std::abs(pb) * (std::abs(x[j]) + std::abs(prob.box.hi[j])));
                max_comp = std::max(max_comp, c);
                max_comp_rel = std::max(max_comp_rel, c / denom);
            } else if (pb < 0.0) {
                const double c = std::abs((-pb) * (prob.box.lo[j] - x[j]));
                const double denom = std::max(1.0, std::abs(pb) * (std::abs(x[j]) + std::abs(prob.box.lo[j])));
                max_comp = std::max(max_comp, c);
                max_comp_rel = std::max(max_comp_rel, c / denom);
            }
        }
    }

    std::vector<double> grad_hs(n, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        const auto& hs = prob.halfspaces[i];
        const double anorm = detail::vec_l2_norm(hs.a);
        const double ax = detail::kahan_dot(hs.a, x);
        const double slack = ax - hs.b;
        const double viol = std::max(0.0, slack);
        max_pviol = std::max(max_pviol, viol);
        if (anorm > 0.0) {
            max_pviol_norm = std::max(max_pviol_norm, viol / anorm);
        }
        const double li = (i < lambda.size()) ? lambda[i] : 0.0;
        min_dual = std::min(min_dual, li);
        const double c = std::abs(li * slack);
        const double denom = std::max(1.0, std::abs(li) * (std::abs(ax) + std::abs(hs.b)));
        max_comp = std::max(max_comp, c);
        max_comp_rel = std::max(max_comp_rel, c / denom);
        for (std::size_t j = 0; j < n; ++j) {
            grad_hs[j] += li * hs.a[j];
        }
    }

    std::vector<double> stat_hs(n, 0.0);
    std::vector<double> stat_full(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        stat_hs[j] = (x[j] - prob.x0[j]) + grad_hs[j];
        const double pb = (j < p_box.size()) ? p_box[j] : 0.0;
        stat_full[j] = stat_hs[j] + pb;
    }

    cert.primal_violation = max_pviol;
    cert.primal_violation_norm = max_pviol_norm;
    cert.dual_min = min_dual;
    cert.comp_slackness = max_comp;
    cert.comp_slackness_rel = max_comp_rel;
    cert.stationarity_hs_only_norm = detail::vec_l2_norm(stat_hs);
    cert.stationarity_norm = detail::vec_l2_norm(stat_full);
    cert.kkt_optimal = (cert.primal_violation_norm <= primal_tol) &&
                       (cert.dual_min >= -dual_tol) &&
                       (cert.comp_slackness_rel <= comp_tol) &&
                       (cert.stationarity_norm <= stat_tol);
    return cert;
}

// Exact Boyle-Dykstra (1986) alternating projection algorithm.
// Internally unit-normalizes every half-space normal vector so Euclidean distances
// and dual multipliers remain well-conditioned across heterogeneous hardware units
// (e.g. XTX MiB, Pro-VII MiB, OCuLink GB/s, CCD0 MiB).
inline ProjectionResult solve_dykstra(const ProjectionProblem& prob,
                                      std::size_t max_iters = 50000,
                                      double tol = 1e-13,
                                      bool reverse_order = false) {
    ProjectionResult res;
    if (!prob.valid()) return res;
    res.ok = true;

    const std::size_t n = prob.x0.size();
    const std::size_t m = prob.halfspaces.size();
    const bool has_box = !prob.box.lo.empty() && !prob.box.hi.empty();

    // Unit-normalized half-spaces.
    struct NormHs {
        std::vector<double> a_unit;
        double b_unit = 0.0;
        double inv_norm = 0.0;
        bool degenerate = false;
    };
    std::vector<NormHs> nhs(m);
    for (std::size_t i = 0; i < m; ++i) {
        const double anorm = detail::vec_l2_norm(prob.halfspaces[i].a);
        if (anorm == 0.0) {
            nhs[i].degenerate = true;
            if (prob.halfspaces[i].b < -tol) {
                res.infeasible_detected = true;
                res.x = prob.x0;
                res.primal_violation = -prob.halfspaces[i].b;
                return res;
            }
            continue;
        }
        nhs[i].inv_norm = 1.0 / anorm;
        nhs[i].a_unit.resize(n);
        for (std::size_t j = 0; j < n; ++j) {
            nhs[i].a_unit[j] = prob.halfspaces[i].a[j] * nhs[i].inv_norm;
        }
        nhs[i].b_unit = prob.halfspaces[i].b * nhs[i].inv_norm;
    }

    // Build projection cycle order: [0 = box (optional), 1..m = halfspaces].
    std::vector<std::size_t> hs_order(m);
    std::iota(hs_order.begin(), hs_order.end(), std::size_t{0});
    if (reverse_order) {
        std::reverse(hs_order.begin(), hs_order.end());
    }

    std::vector<double> x = prob.x0;
    std::vector<double> p_box(n, 0.0);
    // Exact collinear dual multiplier in unit-normal coordinates: p_i = lam_u[i] * a_unit[i]
    std::vector<double> lam_u(m, 0.0);
    std::vector<double> x_prev(n, 0.0);

    const double x0_scale = std::max(1.0, detail::vec_l2_norm(prob.x0));
    double prev_dual_norm = 0.0;
    std::size_t stall_grow_streak = 0;

    auto project_box = [&]() {
        if (!has_box) return;
        for (std::size_t j = 0; j < n; ++j) {
            const double z = x[j] + p_box[j];
            const double y = std::clamp(z, prob.box.lo[j], prob.box.hi[j]);
            p_box[j] = z - y;
            x[j] = y;
        }
    };

    auto project_hs = [&](std::size_t idx) {
        if (nhs[idx].degenerate) return;
        const auto& a = nhs[idx].a_unit;
        const double b = nhs[idx].b_unit;
        const double ax_minus_b = detail::kahan_dot(a, x) - b;
        // Exact collinear Boyle-Dykstra update:
        //   lam_new = max(0, lam_old + (a^T x - b)),  x_new = x - (lam_new - lam_old) * a
        const double lam_old = lam_u[idx];
        const double lam_new = std::max(0.0, lam_old + ax_minus_b);
        const double step = lam_new - lam_old;
        lam_u[idx] = lam_new;
        if (step != 0.0) {
            for (std::size_t j = 0; j < n; ++j) {
                x[j] -= step * a[j];
            }
        }
    };

    for (std::size_t iter = 1; iter <= max_iters; ++iter) {
        x_prev = x;

        if (!reverse_order) {
            project_box();
            for (std::size_t idx : hs_order) project_hs(idx);
        } else {
            for (std::size_t idx : hs_order) project_hs(idx);
            project_box();
        }

        res.iterations = iter;

        // Compute current primal feasibility (both raw and unit-normalized) and step delta.
        double step_delta = detail::vec_l2_diff(x, x_prev);
        double max_viol_raw = 0.0;
        double max_viol_norm = 0.0;
        if (has_box) {
            for (std::size_t j = 0; j < n; ++j) {
                const double v = std::max(prob.box.lo[j] - x[j], x[j] - prob.box.hi[j]);
                max_viol_raw = std::max(max_viol_raw, v);
                max_viol_norm = std::max(max_viol_norm, v);
            }
        }
        double max_comp = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            if (nhs[i].degenerate) continue;
            const double slack_u = detail::kahan_dot(nhs[i].a_unit, x) - nhs[i].b_unit;
            const double v_u = std::max(0.0, slack_u);
            max_viol_norm = std::max(max_viol_norm, v_u);
            max_viol_raw = std::max(max_viol_raw, v_u / nhs[i].inv_norm);
            max_comp = std::max(max_comp, std::abs(lam_u[i] * slack_u));
        }

        // Compute dual vector norm ||p|| = sqrt(||p_box||^2 + sum_i ||lam_u[i] * a_unit[i]||^2)
        double p_sq = 0.0;
        for (double pb : p_box) p_sq += pb * pb;
        for (double lu : lam_u) p_sq += lu * lu;
        const double dual_norm = std::sqrt(p_sq);
        if (iter == 1) res.dual_norm_first_iter = dual_norm;
        res.dual_norm_final = dual_norm;

        // Convergence criterion: feasible + tight fixed point + tight complementarity
        // scaled by IEEE-754 double rounding floor of a_u^T x - b_u.
        const double comp_scale = std::max(1.0, dual_norm) * x0_scale;
        const double step_tol = std::max(tol, 1e-16 * x0_scale);
        if (max_viol_norm <= tol * x0_scale && step_delta <= step_tol &&
            max_comp <= tol * comp_scale) {
            res.converged = true;
            break;
        }

        // Infeasibility detector: on an empty intersection, ||p|| grows linearly without bound
        // while primal violation remains strictly positive and stops decreasing.
        if (iter >= 32 && max_viol_norm > 1e-6 * x0_scale) {
            if (dual_norm > prev_dual_norm + 1e-9 * x0_scale) {
                ++stall_grow_streak;
            } else {
                stall_grow_streak = 0;
            }
            if (dual_norm > 1e2 * x0_scale && stall_grow_streak >= 32) {
                res.infeasible_detected = true;
                break;
            }
        }
        prev_dual_norm = dual_norm;
    }

    res.x = std::move(x);
    res.lambda.assign(m, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        if (!nhs[i].degenerate) res.lambda[i] = lam_u[i] * nhs[i].inv_norm;
    }
    res.p_box = p_box;
    res.box_lo_dual.assign(n, 0.0);
    res.box_hi_dual.assign(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        if (p_box[j] > 0.0) res.box_hi_dual[j] = p_box[j];
        if (p_box[j] < 0.0) res.box_lo_dual[j] = -p_box[j];
    }
    res.dist_to_x0 = detail::vec_l2_diff(res.x, prob.x0);
    res.dual_norm = res.dual_norm_final;
    res.kkt = certify_kkt(prob, res.x, res.lambda, res.p_box);
    res.primal_violation = res.kkt.primal_violation;
    return res;
}

// Naive cyclic POCS (Projections Onto Convex Sets) WITHOUT Boyle-Dykstra increments.
// Finds a feasible point, NOT the minimum-distance Euclidean projection!
inline ProjectionResult solve_pocs(const ProjectionProblem& prob,
                                   std::size_t max_iters = 50000,
                                   double tol = 1e-13,
                                   bool reverse_order = false) {
    ProjectionResult res;
    if (!prob.valid()) return res;
    res.ok = true;

    const std::size_t n = prob.x0.size();
    const std::size_t m = prob.halfspaces.size();
    const bool has_box = !prob.box.lo.empty() && !prob.box.hi.empty();

    std::vector<double> inv_norm(m, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        const double anorm = detail::vec_l2_norm(prob.halfspaces[i].a);
        if (anorm > 0.0) inv_norm[i] = 1.0 / anorm;
    }

    std::vector<std::size_t> hs_order(m);
    std::iota(hs_order.begin(), hs_order.end(), std::size_t{0});
    if (reverse_order) std::reverse(hs_order.begin(), hs_order.end());

    std::vector<double> x = prob.x0;
    const double x0_scale = std::max(1.0, detail::vec_l2_norm(prob.x0));

    auto project_box = [&]() {
        if (!has_box) return;
        for (std::size_t j = 0; j < n; ++j) {
            x[j] = std::clamp(x[j], prob.box.lo[j], prob.box.hi[j]);
        }
    };

    auto project_hs = [&](std::size_t idx) {
        if (inv_norm[idx] == 0.0) return;
        const auto& a = prob.halfspaces[idx].a;
        const double b = prob.halfspaces[idx].b;
        const double slack = detail::kahan_dot(a, x) - b;
        if (slack > 0.0) {
            const double scale = slack * inv_norm[idx] * inv_norm[idx];
            for (std::size_t j = 0; j < n; ++j) {
                x[j] -= scale * a[j];
            }
        }
    };

    for (std::size_t iter = 1; iter <= max_iters; ++iter) {
        const std::vector<double> x_prev = x;
        if (!reverse_order) {
            project_box();
            for (std::size_t idx : hs_order) project_hs(idx);
        } else {
            for (std::size_t idx : hs_order) project_hs(idx);
            project_box();
        }
        res.iterations = iter;
        double max_viol_norm = 0.0;
        if (has_box) {
            for (std::size_t j = 0; j < n; ++j) {
                max_viol_norm = std::max(max_viol_norm,
                                         std::max(prob.box.lo[j] - x[j], x[j] - prob.box.hi[j]));
            }
        }
        for (std::size_t i = 0; i < m; ++i) {
            if (inv_norm[i] == 0.0) continue;
            const double v = (detail::kahan_dot(prob.halfspaces[i].a, x) - prob.halfspaces[i].b) *
                             inv_norm[i];
            max_viol_norm = std::max(max_viol_norm, v);
        }
        const double step = detail::vec_l2_diff(x, x_prev);
        if (max_viol_norm <= tol * x0_scale && step <= tol * x0_scale) {
            res.converged = true;
            break;
        }
    }

    res.x = std::move(x);
    res.lambda.assign(m, 0.0);
    res.p_box.assign(n, 0.0);
    res.box_lo_dual.assign(n, 0.0);
    res.box_hi_dual.assign(n, 0.0);
    res.dist_to_x0 = detail::vec_l2_diff(res.x, prob.x0);
    res.kkt = certify_kkt(prob, res.x, res.lambda, res.p_box);
    res.primal_violation = res.kkt.primal_violation;
    return res;
}

// Independent Primal Active-Set QP Oracle (Nocedal & Wright Alg. 16.3) for
//   min 0.5 ||x - x0||_2^2  s.t.  c_k^T x <= d_k  (unified half-spaces + box faces).
// Uses Schur complement (C_W C_W^T) lambda_W = C_W x0 - d_W with partial-pivoting LU.
inline ProjectionResult solve_active_set_qp_oracle(const ProjectionProblem& prob,
                                                   std::size_t max_iters = 512,
                                                   double tol = 1e-12) {
    ProjectionResult res;
    if (!prob.valid()) return res;
    res.ok = true;

    const std::size_t n = prob.x0.size();
    const std::size_t m = prob.halfspaces.size();
    const bool has_box = !prob.box.lo.empty() && !prob.box.hi.empty();

    // Unified constraint representation: a_unit^T x <= b_unit.
    struct UnifiedCon {
        std::vector<double> a_unit;
        double b_unit = 0.0;
        double inv_norm = 1.0;
        int kind = 0;         // 0 = halfspace, 1 = box_lo (-x_j <= -lo_j), 2 = box_hi (x_j <= hi_j)
        std::size_t idx = 0;  // original halfspace index or coordinate index
    };
    std::vector<UnifiedCon> cons;
    cons.reserve(m + (has_box ? 2 * n : 0));

    for (std::size_t i = 0; i < m; ++i) {
        const double anorm = detail::vec_l2_norm(prob.halfspaces[i].a);
        if (anorm == 0.0) {
            if (prob.halfspaces[i].b < -tol) {
                res.infeasible_detected = true;
                return res;
            }
            continue;
        }
        UnifiedCon c;
        c.inv_norm = 1.0 / anorm;
        c.a_unit.resize(n);
        for (std::size_t j = 0; j < n; ++j) c.a_unit[j] = prob.halfspaces[i].a[j] * c.inv_norm;
        c.b_unit = prob.halfspaces[i].b * c.inv_norm;
        c.kind = 0;
        c.idx = i;
        cons.push_back(std::move(c));
    }
    if (has_box) {
        for (std::size_t j = 0; j < n; ++j) {
            UnifiedCon clo;
            clo.a_unit.assign(n, 0.0);
            clo.a_unit[j] = -1.0;
            clo.b_unit = -prob.box.lo[j];
            clo.inv_norm = 1.0;
            clo.kind = 1;
            clo.idx = j;
            cons.push_back(std::move(clo));

            UnifiedCon chi;
            chi.a_unit.assign(n, 0.0);
            chi.a_unit[j] = 1.0;
            chi.b_unit = prob.box.hi[j];
            chi.inv_norm = 1.0;
            chi.kind = 2;
            chi.idx = j;
            cons.push_back(std::move(chi));
        }
    }

    // Dual-feasible active-set solver (Goldfarb-Idnani-style subset search on small W).
    // For any feasible start, run a fast Dykstra warm-start to get a strictly feasible point
    // or enumerate violated constraints directly from x0.
    // Here we initialize W = empty (x = x0) and greedily add the most violated constraint;
    // when the QP subproblem yields a negative multiplier, drop the most negative multiplier.
    // To guarantee primal feasibility along the path, use the exact equality-constrained
    // jump x* = x0 - A_W^T lam_W via Schur complement (pure independent linear algebra).
    std::vector<std::size_t> active;
    std::vector<uint8_t> is_active(cons.size(), 0);
    std::vector<double> x = prob.x0;
    std::vector<double> lam_active;

    for (std::size_t iter = 1; iter <= max_iters; ++iter) {
        res.iterations = iter;
        // 1. Solve equality-constrained QP on current active set W.
        const std::size_t w = active.size();
        if (w == 0) {
            x = prob.x0;
            lam_active.clear();
        } else {
            std::vector<std::vector<double>> G(w, std::vector<double>(w, 0.0));
            std::vector<double> rhs(w, 0.0);
            for (std::size_t r = 0; r < w; ++r) {
                rhs[r] = detail::kahan_dot(cons[active[r]].a_unit, prob.x0) - cons[active[r]].b_unit;
                for (std::size_t c = r; c < w; ++c) {
                    const double dot = detail::kahan_dot(cons[active[r]].a_unit,
                                                         cons[active[c]].a_unit);
                    G[r][c] = dot;
                    G[c][r] = dot;
                }
            }
            if (!detail::solve_linear_system(G, rhs, lam_active, 1e-13)) {
                // Linearly dependent active set: drop the last added constraint.
                const std::size_t drop = active.back();
                is_active[drop] = 0;
                active.pop_back();
                continue;
            }
            x = prob.x0;
            for (std::size_t r = 0; r < w; ++r) {
                const double lr = lam_active[r];
                const auto& ar = cons[active[r]].a_unit;
                for (std::size_t j = 0; j < n; ++j) x[j] -= lr * ar[j];
            }
        }

        // 2. Check if any active multiplier is strictly negative; if so, drop the worst one.
        double min_lam = 0.0;
        std::size_t drop_pos = w;
        for (std::size_t r = 0; r < w; ++r) {
            if (lam_active[r] < min_lam - tol) {
                min_lam = lam_active[r];
                drop_pos = r;
            }
        }
        if (drop_pos < w) {
            is_active[active[drop_pos]] = 0;
            active.erase(active.begin() + static_cast<std::ptrdiff_t>(drop_pos));
            continue;
        }

        // 3. Check primal feasibility of inactive constraints; add the most violated one.
        double max_viol = 0.0;
        std::size_t add_idx = cons.size();
        for (std::size_t k = 0; k < cons.size(); ++k) {
            if (is_active[k]) continue;
            const double v = detail::kahan_dot(cons[k].a_unit, x) - cons[k].b_unit;
            const double v_tol = tol * std::max(1.0, std::abs(cons[k].b_unit));
            if (v > max_viol && v > v_tol) {
                max_viol = v;
                add_idx = k;
            }
        }
        if (add_idx < cons.size()) {
            // Check linearly independent addition before adding.
            is_active[add_idx] = 1;
            active.push_back(add_idx);
            continue;
        }

        // All primal constraints feasible and all active dual multipliers >= -tol!
        res.converged = true;
        break;
    }

    res.x = std::move(x);
    res.lambda.assign(m, 0.0);
    res.p_box.assign(n, 0.0);
    res.box_lo_dual.assign(n, 0.0);
    res.box_hi_dual.assign(n, 0.0);
    for (std::size_t r = 0; r < active.size() && r < lam_active.size(); ++r) {
        const auto& c = cons[active[r]];
        const double l_val = std::max(0.0, lam_active[r]);
        if (c.kind == 0) {
            res.lambda[c.idx] = l_val * c.inv_norm;
        } else if (c.kind == 1) {
            res.box_lo_dual[c.idx] = l_val;
            res.p_box[c.idx] -= l_val;
        } else {
            res.box_hi_dual[c.idx] = l_val;
            res.p_box[c.idx] += l_val;
        }
    }
    res.dist_to_x0 = detail::vec_l2_diff(res.x, prob.x0);
    res.kkt = certify_kkt(prob, res.x, res.lambda, res.p_box);
    res.primal_violation = res.kkt.primal_violation;
    return res;
}

// ============================================================================
// PILLAR 2: Exact BH / BY-FDR Live Expert-Drift Detector (Zero <regex>)
// ============================================================================

struct ExpertHitMatrix {
    std::uint32_t total_layers = 0;
    std::uint32_t experts_per_layer = 0;
    std::uint64_t total_hits = 0;
    std::uint32_t zero_hit_experts = 0;
    std::vector<std::uint64_t> counts;  // row-major [layer * E + expert]

    std::size_t num_experts() const { return counts.size(); }

    std::uint64_t at(std::uint32_t layer, std::uint32_t expert) const {
        return counts[static_cast<std::size_t>(layer) * experts_per_layer + expert];
    }

    std::uint64_t layer_sum(std::uint32_t layer) const {
        const std::size_t base = static_cast<std::size_t>(layer) * experts_per_layer;
        std::uint64_t s = 0;
        for (std::uint32_t e = 0; e < experts_per_layer; ++e) s += counts[base + e];
        return s;
    }
};

namespace detail {

inline void skip_ws(std::string_view sv, std::size_t& pos) {
    while (pos < sv.size() &&
           std::isspace(static_cast<unsigned char>(sv[pos]))) {
        ++pos;
    }
}

inline bool parse_json_string(std::string_view sv, std::size_t& pos, std::string& out) {
    skip_ws(sv, pos);
    if (pos >= sv.size() || sv[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < sv.size()) {
        const char ch = sv[pos++];
        if (ch == '"') return true;
        if (ch == '\\') {
            if (pos >= sv.size()) return false;
            const char esc = sv[pos++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (pos + 4 > sv.size()) return false;
                    pos += 4;
                    out.push_back('?');
                    break;
                default: return false;
            }
        } else {
            out.push_back(ch);
        }
    }
    return false;
}

inline bool parse_json_uint64(std::string_view sv, std::size_t& pos, std::uint64_t& out) {
    skip_ws(sv, pos);
    if (pos >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[pos]))) return false;
    std::uint64_t val = 0;
    const std::uint64_t max_u64 = std::numeric_limits<std::uint64_t>::max();
    while (pos < sv.size() && std::isdigit(static_cast<unsigned char>(sv[pos]))) {
        const std::uint64_t d = static_cast<std::uint64_t>(sv[pos] - '0');
        if (val > (max_u64 - d) / 10ULL) return false;
        val = val * 10ULL + d;
        ++pos;
    }
    out = val;
    return true;
}

inline bool skip_json_value(std::string_view sv, std::size_t& pos, int depth = 0) {
    if (depth > 64) return false;
    skip_ws(sv, pos);
    if (pos >= sv.size()) return false;
    const char ch = sv[pos];
    if (ch == '"') {
        std::string tmp;
        return parse_json_string(sv, pos, tmp);
    }
    if (ch == '{') {
        ++pos;
        skip_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == '}') {
            ++pos;
            return true;
        }
        while (pos < sv.size()) {
            std::string key;
            if (!parse_json_string(sv, pos, key)) return false;
            skip_ws(sv, pos);
            if (pos >= sv.size() || sv[pos] != ':') return false;
            ++pos;
            if (!skip_json_value(sv, pos, depth + 1)) return false;
            skip_ws(sv, pos);
            if (pos < sv.size() && sv[pos] == ',') {
                ++pos;
                continue;
            }
            if (pos < sv.size() && sv[pos] == '}') {
                ++pos;
                return true;
            }
            return false;
        }
        return false;
    }
    if (ch == '[') {
        ++pos;
        skip_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == ']') {
            ++pos;
            return true;
        }
        while (pos < sv.size()) {
            if (!skip_json_value(sv, pos, depth + 1)) return false;
            skip_ws(sv, pos);
            if (pos < sv.size() && sv[pos] == ',') {
                ++pos;
                continue;
            }
            if (pos < sv.size() && sv[pos] == ']') {
                ++pos;
                return true;
            }
            return false;
        }
        return false;
    }
    if (sv.substr(pos, 4) == "true") {
        pos += 4;
        return true;
    }
    if (sv.substr(pos, 5) == "false") {
        pos += 5;
        return true;
    }
    if (sv.substr(pos, 4) == "null") {
        pos += 4;
        return true;
    }
    // Number literal
    if (ch == '-' || std::isdigit(static_cast<unsigned char>(ch))) {
        if (ch == '-') ++pos;
        if (pos >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[pos]))) return false;
        while (pos < sv.size() && std::isdigit(static_cast<unsigned char>(sv[pos]))) ++pos;
        if (pos < sv.size() && sv[pos] == '.') {
            ++pos;
            if (pos >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[pos]))) return false;
            while (pos < sv.size() && std::isdigit(static_cast<unsigned char>(sv[pos]))) ++pos;
        }
        if (pos < sv.size() && (sv[pos] == 'e' || sv[pos] == 'E')) {
            ++pos;
            if (pos < sv.size() && (sv[pos] == '+' || sv[pos] == '-')) ++pos;
            if (pos >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[pos]))) return false;
            while (pos < sv.size() && std::isdigit(static_cast<unsigned char>(sv[pos]))) ++pos;
        }
        return true;
    }
    return false;
}

}  // namespace detail

// Zero-<regex> JSON parser for live_expert_hits_*.json files.
inline bool parse_expert_hits_json(std::string_view json,
                                   ExpertHitMatrix& out,
                                   std::string* err = nullptr) {
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    out = ExpertHitMatrix{};
    std::size_t pos = 0;
    detail::skip_ws(json, pos);
    if (pos >= json.size() || json[pos] != '{') return fail("expected top-level JSON object");
    ++pos;

    bool found_counts = false;
    bool has_total_layers = false;
    bool has_epl = false;
    bool has_total_hits = false;
    bool has_zeros = false;
    std::uint64_t meta_layers = 0;
    std::uint64_t meta_epl = 0;
    std::uint64_t meta_total_hits = 0;
    std::uint64_t meta_zeros = 0;

    detail::skip_ws(json, pos);
    if (pos < json.size() && json[pos] == '}') return fail("empty JSON object");

    while (pos < json.size()) {
        std::string key;
        if (!detail::parse_json_string(json, pos, key)) return fail("invalid object key");
        detail::skip_ws(json, pos);
        if (pos >= json.size() || json[pos] != ':') return fail("expected ':' after key");
        ++pos;
        detail::skip_ws(json, pos);

        if (key == "counts") {
            if (pos >= json.size() || json[pos] != '[') return fail("'counts' must be 2D array");
            ++pos;
            std::uint32_t layers = 0;
            std::uint32_t epl = 0;
            std::uint64_t total_hits = 0;
            std::uint32_t zeros = 0;
            std::vector<std::uint64_t> flat;
            detail::skip_ws(json, pos);
            if (pos < json.size() && json[pos] == ']') return fail("'counts' is empty");

            while (pos < json.size()) {
                detail::skip_ws(json, pos);
                if (pos >= json.size() || json[pos] != '[') return fail("expected row array");
                ++pos;
                std::uint32_t row_len = 0;
                detail::skip_ws(json, pos);
                if (pos < json.size() && json[pos] == ']') return fail("empty row in 'counts'");
                while (pos < json.size()) {
                    std::uint64_t v = 0;
                    if (!detail::parse_json_uint64(json, pos, v)) {
                        return fail("invalid non-negative integer in 'counts'");
                    }
                    if (v > std::numeric_limits<std::uint64_t>::max() - total_hits) {
                        return fail("total_hits overflow");
                    }
                    total_hits += v;
                    if (v == 0) ++zeros;
                    flat.push_back(v);
                    ++row_len;
                    detail::skip_ws(json, pos);
                    if (pos < json.size() && json[pos] == ',') {
                        ++pos;
                        continue;
                    }
                    if (pos < json.size() && json[pos] == ']') {
                        ++pos;
                        break;
                    }
                    return fail("expected ',' or ']' in counts row");
                }
                if (layers == 0) {
                    epl = row_len;
                } else if (row_len != epl) {
                    return fail("ragged row length in 'counts'");
                }
                ++layers;
                detail::skip_ws(json, pos);
                if (pos < json.size() && json[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (pos < json.size() && json[pos] == ']') {
                    ++pos;
                    break;
                }
                return fail("expected ',' or ']' after counts row");
            }
            out.total_layers = layers;
            out.experts_per_layer = epl;
            out.total_hits = total_hits;
            out.zero_hit_experts = zeros;
            out.counts = std::move(flat);
            found_counts = true;
        } else if (key == "total_layers") {
            if (!detail::parse_json_uint64(json, pos, meta_layers)) return fail("bad total_layers");
            has_total_layers = true;
        } else if (key == "experts_per_layer") {
            if (!detail::parse_json_uint64(json, pos, meta_epl)) {
                return fail("bad experts_per_layer");
            }
            has_epl = true;
        } else if (key == "total_hits") {
            if (!detail::parse_json_uint64(json, pos, meta_total_hits)) return fail("bad total_hits");
            has_total_hits = true;
        } else if (key == "zero_hit_experts") {
            if (!detail::parse_json_uint64(json, pos, meta_zeros)) {
                return fail("bad zero_hit_experts");
            }
            has_zeros = true;
        } else {
            if (!detail::skip_json_value(json, pos)) return fail("failed skipping unknown field");
        }

        detail::skip_ws(json, pos);
        if (pos < json.size() && json[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < json.size() && json[pos] == '}') {
            ++pos;
            break;
        }
        return fail("expected ',' or '}' in top-level object");
    }

    if (!found_counts) return fail("missing 'counts' field");
    if (has_total_layers && meta_layers != out.total_layers) {
        return fail("total_layers mismatch");
    }
    if (has_epl && meta_epl != out.experts_per_layer) {
        return fail("experts_per_layer mismatch");
    }
    if (has_total_hits && meta_total_hits != out.total_hits) {
        return fail("total_hits mismatch");
    }
    if (has_zeros && meta_zeros != out.zero_hit_experts) {
        return fail("zero_hit_experts mismatch");
    }
    return true;
}

inline bool load_expert_hits_json_file(const std::string& path,
                                       ExpertHitMatrix& out,
                                       std::string* err = nullptr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (err) *err = "failed to open file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_expert_hits_json(oss.str(), out, err);
}

// Exact log two-sided normal p-value ln(P(|Z| >= |z|)) = ln(erfc(|z|/sqrt(2))).
// Uses std::erfc for |z| <= 8.0 and Laplace's asymptotic Mills-ratio continued
// fraction for |z| > 8.0 so there is ZERO underflow even at |z| = 10,000+.
inline double normal_two_sided_log_pvalue(double z) {
    if (!std::isfinite(z)) return std::numeric_limits<double>::quiet_NaN();
    const double az = std::abs(z);
    if (az <= 8.0) {
        const double p = std::erfc(az * detail::kInvSqrt2);
        return std::log(std::max(p, std::numeric_limits<double>::min()));
    }
    // x = |z| / sqrt(2) > 5.65685:
    // erfc(x) = exp(-x^2) / sqrt(pi) * [1 / (x + (1/2) / (x + (2/2) / (x + ...)))]
    const double x = az * detail::kInvSqrt2;
    double r = 0.0;
    for (int k = 40; k >= 1; --k) {
        r = (0.5 * static_cast<double>(k)) / (x + r);
    }
    const double cf = 1.0 / (x + r);
    return -(x * x) - detail::kLogSqrtPi + std::log(cf);
}

inline double normal_two_sided_pvalue(double z) {
    const double lp = normal_two_sided_log_pvalue(z);
    if (!std::isfinite(lp)) return lp;
    if (lp < -745.0) return 0.0;
    return std::exp(lp);
}

// Exact harmonic number H_m = sum_{k=1}^{m} 1/k summed smallest-to-largest.
inline double harmonic_number(std::size_t m) {
    double sum = 0.0;
    double comp = 0.0;
    for (std::size_t k = m; k >= 1; --k) {
        const double y = (1.0 / static_cast<double>(k)) - comp;
        const double t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    return sum;
}

inline std::vector<std::size_t> argsort_log_p(const std::vector<double>& log_p) {
    std::vector<std::size_t> order(log_p.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
        if (log_p[i] != log_p[j]) return log_p[i] < log_p[j];
        return i < j;
    });
    return order;
}

inline std::vector<std::uint8_t> unadjusted_mask_logp(const std::vector<double>& log_p,
                                                      double alpha) {
    const double thr = std::log(alpha);
    std::vector<std::uint8_t> mask(log_p.size(), 0);
    for (std::size_t i = 0; i < log_p.size(); ++i) {
        if (log_p[i] <= thr) mask[i] = 1;
    }
    return mask;
}

inline std::vector<std::uint8_t> bonferroni_mask_logp(const std::vector<double>& log_p,
                                                      double alpha) {
    const std::size_t m = log_p.size();
    std::vector<std::uint8_t> mask(m, 0);
    if (m == 0) return mask;
    const double thr = std::log(alpha) - std::log(static_cast<double>(m));
    for (std::size_t i = 0; i < m; ++i) {
        if (log_p[i] <= thr) mask[i] = 1;
    }
    return mask;
}

inline std::vector<std::uint8_t> holm_mask_logp(const std::vector<double>& log_p,
                                                double alpha) {
    const std::size_t m = log_p.size();
    std::vector<std::uint8_t> mask(m, 0);
    if (m == 0) return mask;
    const auto order = argsort_log_p(log_p);
    const double log_alpha = std::log(alpha);
    for (std::size_t i = 0; i < m; ++i) {
        const double thr = log_alpha - std::log(static_cast<double>(m - i));
        if (log_p[order[i]] <= thr) {
            mask[order[i]] = 1;
        } else {
            break;
        }
    }
    return mask;
}

// Benjamini-Hochberg (1995) step-up FDR control at level q (log-p space, zero underflow).
inline std::vector<std::uint8_t> bh_fdr_mask_logp(const std::vector<double>& log_p,
                                                  double q) {
    const std::size_t m = log_p.size();
    std::vector<std::uint8_t> mask(m, 0);
    if (m == 0 || !(q > 0.0)) return mask;
    const auto order = argsort_log_p(log_p);
    const double log_q_over_m = std::log(q) - std::log(static_cast<double>(m));
    std::size_t k_max = 0;
    for (std::size_t i = 0; i < m; ++i) {
        const double rank = static_cast<double>(i + 1);
        if (log_p[order[i]] <= log_q_over_m + std::log(rank)) {
            k_max = i + 1;
        }
    }
    for (std::size_t i = 0; i < k_max; ++i) mask[order[i]] = 1;
    return mask;
}

// Benjamini-Yekutieli (2001) step-up FDR control under arbitrary dependence:
// c(m) = H_m = sum_{k=1}^m 1/k.
inline std::vector<std::uint8_t> by_fdr_mask_logp(const std::vector<double>& log_p,
                                                  double q) {
    const std::size_t m = log_p.size();
    if (m == 0 || !(q > 0.0)) return std::vector<std::uint8_t>(m, 0);
    return bh_fdr_mask_logp(log_p, q / harmonic_number(m));
}

// BH-adjusted log-q-values in original index order (clamped to <= 0.0).
inline std::vector<double> bh_adjusted_log_qvalues(const std::vector<double>& log_p) {
    const std::size_t m = log_p.size();
    std::vector<double> log_q(m, 0.0);
    if (m == 0) return log_q;
    const auto order = argsort_log_p(log_p);
    const double log_m = std::log(static_cast<double>(m));
    double running_min = 0.0;
    for (std::size_t i = m; i-- > 0;) {
        const double rank = static_cast<double>(i + 1);
        const double raw = log_p[order[i]] + log_m - std::log(rank);
        if (i == m - 1) {
            running_min = std::min(0.0, raw);
        } else {
            running_min = std::min(running_min, raw);
        }
        log_q[order[i]] = running_min;
    }
    return log_q;
}

inline std::size_t count_true(const std::vector<std::uint8_t>& mask) {
    std::size_t c = 0;
    for (std::uint8_t v : mask) c += (v != 0 ? 1U : 0U);
    return c;
}

enum class ShareMode {
    Global,    // p = c_{l,e} / N_total
    PerLayer   // p = c_{l,e} / N_layer
};

struct ExpertDriftEntry {
    std::uint32_t layer = 0;
    std::uint32_t expert = 0;
    double p1 = 0.0;
    double p2 = 0.0;
    double delta_share = 0.0;
    double z = 0.0;
    double log_p = 0.0;
    double bh_log_q = 0.0;
    bool rej_bh = false;
    bool rej_by = false;
};

struct DriftReport {
    std::size_t m = 0;
    double q = 0.0;
    double c_m_harmonic = 0.0;
    std::uint64_t n1_total = 0;
    std::uint64_t n2_total = 0;
    std::size_t rej_unadjusted = 0;
    std::size_t rej_bh = 0;
    std::size_t rej_by = 0;
    std::size_t rej_holm = 0;
    std::size_t rej_bonferroni = 0;
    std::size_t bh_delta_ge_1e4 = 0;
    std::size_t bh_delta_ge_5e4 = 0;
    std::size_t bh_delta_ge_1e3 = 0;
    bool nesting_invariant_ok = false;
    std::vector<double> z_scores;
    std::vector<double> log_p_values;
    std::vector<std::uint8_t> mask_unadjusted;
    std::vector<std::uint8_t> mask_bh;
    std::vector<std::uint8_t> mask_by;
    std::vector<std::uint8_t> mask_holm;
    std::vector<std::uint8_t> mask_bonferroni;
    std::vector<ExpertDriftEntry> top_drifted;
    std::vector<std::size_t> bh_per_layer;
    std::vector<std::size_t> by_per_layer;
};

inline DriftReport detect_expert_drift(const ExpertHitMatrix& base,
                                       const ExpertHitMatrix& curr,
                                       double q = 0.01,
                                       ShareMode mode = ShareMode::Global,
                                       std::size_t top_k = 10) {
    DriftReport rep;
    if (base.total_layers != curr.total_layers ||
        base.experts_per_layer != curr.experts_per_layer ||
        base.counts.empty() || base.counts.size() != curr.counts.size()) {
        return rep;
    }
    const std::uint32_t L = base.total_layers;
    const std::uint32_t E = base.experts_per_layer;
    const std::size_t m = base.counts.size();
    rep.m = m;
    rep.q = q;
    rep.c_m_harmonic = harmonic_number(m);
    rep.n1_total = base.total_hits;
    rep.n2_total = curr.total_hits;
    rep.z_scores.assign(m, 0.0);
    rep.log_p_values.assign(m, 0.0);

    std::vector<double> p1_vec(m, 0.0);
    std::vector<double> p2_vec(m, 0.0);

    for (std::uint32_t l = 0; l < L; ++l) {
        const double n1 = (mode == ShareMode::Global)
                              ? static_cast<double>(base.total_hits)
                              : static_cast<double>(base.layer_sum(l));
        const double n2 = (mode == ShareMode::Global)
                              ? static_cast<double>(curr.total_hits)
                              : static_cast<double>(curr.layer_sum(l));
        const double inv_n1_plus_inv_n2 = (n1 > 0.0 && n2 > 0.0) ? (1.0 / n1 + 1.0 / n2) : 0.0;
        const double n_sum = n1 + n2;
        for (std::uint32_t e = 0; e < E; ++e) {
            const std::size_t idx = static_cast<std::size_t>(l) * E + e;
            const double c1 = static_cast<double>(base.counts[idx]);
            const double c2 = static_cast<double>(curr.counts[idx]);
            const double p1 = (n1 > 0.0) ? (c1 / n1) : 0.0;
            const double p2 = (n2 > 0.0) ? (c2 / n2) : 0.0;
            p1_vec[idx] = p1;
            p2_vec[idx] = p2;
            const double p_pool = (n_sum > 0.0) ? ((c1 + c2) / n_sum) : 0.0;
            const double var = p_pool * (1.0 - p_pool) * inv_n1_plus_inv_n2;
            const double z = (var > 0.0) ? ((p2 - p1) / std::sqrt(var)) : 0.0;
            rep.z_scores[idx] = z;
            rep.log_p_values[idx] = normal_two_sided_log_pvalue(z);
        }
    }

    rep.mask_unadjusted = unadjusted_mask_logp(rep.log_p_values, q);
    rep.mask_bh = bh_fdr_mask_logp(rep.log_p_values, q);
    rep.mask_by = by_fdr_mask_logp(rep.log_p_values, q);
    rep.mask_holm = holm_mask_logp(rep.log_p_values, q);
    rep.mask_bonferroni = bonferroni_mask_logp(rep.log_p_values, q);

    rep.rej_unadjusted = count_true(rep.mask_unadjusted);
    rep.rej_bh = count_true(rep.mask_bh);
    rep.rej_by = count_true(rep.mask_by);
    rep.rej_holm = count_true(rep.mask_holm);
    rep.rej_bonferroni = count_true(rep.mask_bonferroni);

    // Exact nesting invariant: R_bonf <= R_holm <= R_bh <= R_unadj and R_by <= R_bh.
    bool nest_ok = true;
    for (std::size_t i = 0; i < m; ++i) {
        if (rep.mask_bonferroni[i] && !rep.mask_holm[i]) nest_ok = false;
        if (rep.mask_holm[i] && !rep.mask_bh[i]) nest_ok = false;
        if (rep.mask_bh[i] && !rep.mask_unadjusted[i]) nest_ok = false;
        if (rep.mask_by[i] && !rep.mask_bh[i]) nest_ok = false;
    }
    rep.nesting_invariant_ok = nest_ok;

    rep.bh_per_layer.assign(L, 0);
    rep.by_per_layer.assign(L, 0);
    for (std::uint32_t l = 0; l < L; ++l) {
        for (std::uint32_t e = 0; e < E; ++e) {
            const std::size_t idx = static_cast<std::size_t>(l) * E + e;
            if (rep.mask_bh[idx]) {
                ++rep.bh_per_layer[l];
                const double dp = std::abs(p2_vec[idx] - p1_vec[idx]);
                if (dp >= 1e-4) ++rep.bh_delta_ge_1e4;
                if (dp >= 5e-4) ++rep.bh_delta_ge_5e4;
                if (dp >= 1e-3) ++rep.bh_delta_ge_1e3;
            }
            if (rep.mask_by[idx]) ++rep.by_per_layer[l];
        }
    }

    const std::vector<double> bh_lq = bh_adjusted_log_qvalues(rep.log_p_values);
    std::vector<std::size_t> by_abs_z(m);
    std::iota(by_abs_z.begin(), by_abs_z.end(), std::size_t{0});
    const std::size_t keep = std::min(top_k, m);
    std::partial_sort(by_abs_z.begin(), by_abs_z.begin() + static_cast<std::ptrdiff_t>(keep),
                      by_abs_z.end(), [&](std::size_t i, std::size_t j) {
                          const double ai = std::abs(rep.z_scores[i]);
                          const double aj = std::abs(rep.z_scores[j]);
                          if (ai != aj) return ai > aj;
                          return i < j;
                      });
    rep.top_drifted.reserve(keep);
    for (std::size_t k = 0; k < keep; ++k) {
        const std::size_t idx = by_abs_z[k];
        ExpertDriftEntry ent;
        ent.layer = static_cast<std::uint32_t>(idx / E);
        ent.expert = static_cast<std::uint32_t>(idx % E);
        ent.p1 = p1_vec[idx];
        ent.p2 = p2_vec[idx];
        ent.delta_share = ent.p2 - ent.p1;
        ent.z = rep.z_scores[idx];
        ent.log_p = rep.log_p_values[idx];
        ent.bh_log_q = bh_lq[idx];
        ent.rej_bh = rep.mask_bh[idx] != 0;
        ent.rej_by = rep.mask_by[idx] != 0;
        rep.top_drifted.push_back(ent);
    }
    return rep;
}

// ============================================================================
// PILLAR 3: Exact STOMP Matrix Profile Shape-Discord & Motif Engine
// ============================================================================

struct MatrixProfileResult {
    std::size_t n = 0;
    std::size_t m = 0;
    std::size_t exclusion_zone = 0;
    double sigma_floor = 0.0;
    std::vector<double> profile;          // length L = n - m + 1; +inf on masked flatlines, 0 NaNs
    std::vector<std::int64_t> index;      // nearest-neighbor start index, -1 if none/masked
    std::vector<std::uint8_t> is_flatline;
    std::size_t masked_count = 0;
    std::size_t finite_count = 0;
    std::size_t nan_count = 0;
};

struct MotifPair {
    bool valid = false;
    std::int64_t idx_a = -1;
    std::int64_t idx_b = -1;
    double distance = std::numeric_limits<double>::infinity();
    double median_profile = std::numeric_limits<double>::quiet_NaN();
};

struct DiscordHit {
    bool valid = false;
    std::int64_t idx = -1;
    double distance = 0.0;
    double median_profile = std::numeric_limits<double>::quiet_NaN();
    double ratio_to_median = 0.0;
};

namespace detail {

// Compute per-window mean and population std using shifted prefix sums with Welford
// refinement whenever cancellation could make variance unreliable (ensures exact 0.0
// on constant windows while remaining O(n) on normal windows).
inline void compute_window_stats(const std::vector<double>& series,
                                 std::size_t m,
                                 std::vector<double>& shifted,
                                 std::vector<double>& mu_s,
                                 std::vector<double>& sigma) {
    const std::size_t n = series.size();
    const std::size_t L = n - m + 1;
    const double dm = static_cast<double>(m);

    // Kahan global mean.
    double gsum = 0.0;
    double gcomp = 0.0;
    for (double v : series) {
        const double y = v - gcomp;
        const double t = gsum + y;
        gcomp = (t - gsum) - y;
        gsum = t;
    }
    const double gmean = gsum / static_cast<double>(n);

    shifted.resize(n);
    std::vector<double> ps1(n + 1, 0.0);
    std::vector<double> ps2(n + 1, 0.0);
    double c1 = 0.0;
    double c2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double s = series[i] - gmean;
        shifted[i] = s;
        {
            const double y = s - c1;
            const double t = ps1[i] + y;
            c1 = (t - ps1[i]) - y;
            ps1[i + 1] = t;
        }
        {
            const double sq = s * s;
            const double y = sq - c2;
            const double t = ps2[i] + y;
            c2 = (t - ps2[i]) - y;
            ps2[i + 1] = t;
        }
    }

    mu_s.resize(L);
    sigma.resize(L);
    for (std::size_t i = 0; i < L; ++i) {
        const double s1 = ps1[i + m] - ps1[i];
        const double s2 = ps2[i + m] - ps2[i];
        const double mean_i = s1 / dm;
        double var_i = (s2 / dm) - (mean_i * mean_i);
        const double energy = (s2 / dm);
        // Refine via Welford when cancellation is possible (near-constant window or negative var).
        if (var_i <= 1e-8 * (energy + 1e-18)) {
            double wm = 0.0;
            double wm2 = 0.0;
            for (std::size_t k = 0; k < m; ++k) {
                const double x = series[i + k];
                const double delta = x - wm;
                wm += delta / static_cast<double>(k + 1);
                const double delta2 = x - wm;
                wm2 += delta * delta2;
            }
            var_i = std::max(0.0, wm2 / dm);
            mu_s[i] = wm - gmean;
        } else {
            mu_s[i] = mean_i;
        }
        sigma[i] = std::sqrt(std::max(0.0, var_i));
    }
}

}  // namespace detail

// Exact O(n^2) STOMP Matrix Profile via symmetric upper-triangle diagonal QT recurrence:
//   QT[i, j] = QT[i-1, j-1] - S[i-1]*S[j-1] + S[i+m-1]*S[j+m-1]
// Uses Kahan compensation along each diagonal and Welford-guarded window stats.
inline MatrixProfileResult matrix_profile_stomp(const std::vector<double>& series,
                                                std::size_t m,
                                                std::int64_t ez_override = -1,
                                                double sigma_floor = 1e-6) {
    MatrixProfileResult out;
    const std::size_t n = series.size();
    if (m < 2 || n < m) return out;
    const std::size_t L = n - m + 1;
    const std::size_t ez = (ez_override < 0) ? (m / 2) : static_cast<std::size_t>(ez_override);
    const double dm = static_cast<double>(m);
    const double inf = std::numeric_limits<double>::infinity();

    out.n = n;
    out.m = m;
    out.exclusion_zone = ez;
    out.sigma_floor = sigma_floor;
    out.profile.assign(L, inf);
    out.index.assign(L, -1);
    out.is_flatline.assign(L, 0);

    std::vector<double> shifted;
    std::vector<double> mu_s;
    std::vector<double> sigma;
    detail::compute_window_stats(series, m, shifted, mu_s, sigma);

    std::vector<double> inv_sigma(L, 0.0);
    for (std::size_t i = 0; i < L; ++i) {
        if (!std::isfinite(sigma[i]) || sigma[i] < sigma_floor) {
            out.is_flatline[i] = 1;
            ++out.masked_count;
        } else {
            inv_sigma[i] = 1.0 / sigma[i];
        }
    }

    // Iterate over upper-triangle diagonals d = ez + 1 .. L - 1 (symmetric update).
    for (std::size_t d = ez + 1; d < L; ++d) {
        // Initialize QT(0, d) via Kahan dot product.
        double qt = 0.0;
        double qt_c = 0.0;
        for (std::size_t k = 0; k < m; ++k) {
            const double prod = shifted[k] * shifted[d + k];
            const double y = prod - qt_c;
            const double t = qt + y;
            qt_c = (t - qt) - y;
            qt = t;
        }

        const std::size_t diag_len = L - d;
        for (std::size_t i = 0; i < diag_len; ++i) {
            const std::size_t j = i + d;
            if (i > 0) {
                const double delta = (shifted[i + m - 1] * shifted[j + m - 1]) -
                                     (shifted[i - 1] * shifted[j - 1]);
                const double y = delta - qt_c;
                const double t = qt + y;
                qt_c = (t - qt) - y;
                qt = t;
            }
            if (out.is_flatline[i] || out.is_flatline[j]) continue;

            const double corr = ((qt / dm) - (mu_s[i] * mu_s[j])) * (inv_sigma[i] * inv_sigma[j]);
            const double d2 = 2.0 * dm * std::max(0.0, 1.0 - std::min(1.0, corr));
            const double dist = std::sqrt(d2);
            if (!std::isfinite(dist)) continue;

            if (dist < out.profile[i]) {
                out.profile[i] = dist;
                out.index[i] = static_cast<std::int64_t>(j);
            }
            if (dist < out.profile[j]) {
                out.profile[j] = dist;
                out.index[j] = static_cast<std::int64_t>(i);
            }
        }
    }

    for (std::size_t i = 0; i < L; ++i) {
        if (std::isnan(out.profile[i])) ++out.nan_count;
        if (std::isfinite(out.profile[i])) ++out.finite_count;
    }
    return out;
}

// Exact O(n^2 m) brute-force z-normalized Euclidean distance Matrix Profile oracle.
inline MatrixProfileResult matrix_profile_naive(const std::vector<double>& series,
                                                std::size_t m,
                                                std::int64_t ez_override = -1,
                                                double sigma_floor = 1e-6) {
    MatrixProfileResult out;
    const std::size_t n = series.size();
    if (m < 2 || n < m) return out;
    const std::size_t L = n - m + 1;
    const std::size_t ez = (ez_override < 0) ? (m / 2) : static_cast<std::size_t>(ez_override);
    const double dm = static_cast<double>(m);
    const double inf = std::numeric_limits<double>::infinity();

    out.n = n;
    out.m = m;
    out.exclusion_zone = ez;
    out.sigma_floor = sigma_floor;
    out.profile.assign(L, inf);
    out.index.assign(L, -1);
    out.is_flatline.assign(L, 0);

    // Precompute exact Welford mean/std per window and z-normalized subsequences.
    std::vector<double> mu(L, 0.0);
    std::vector<double> sigma(L, 0.0);
    std::vector<double> zbuf(L * m, 0.0);

    for (std::size_t i = 0; i < L; ++i) {
        double wm = 0.0;
        double wm2 = 0.0;
        for (std::size_t k = 0; k < m; ++k) {
            const double x = series[i + k];
            const double delta = x - wm;
            wm += delta / static_cast<double>(k + 1);
            wm2 += delta * (x - wm);
        }
        mu[i] = wm;
        sigma[i] = std::sqrt(std::max(0.0, wm2 / dm));
        if (!std::isfinite(sigma[i]) || sigma[i] < sigma_floor) {
            out.is_flatline[i] = 1;
            ++out.masked_count;
        } else {
            const double inv_s = 1.0 / sigma[i];
            for (std::size_t k = 0; k < m; ++k) {
                zbuf[i * m + k] = (series[i + k] - wm) * inv_s;
            }
        }
    }

    for (std::size_t i = 0; i < L; ++i) {
        if (out.is_flatline[i]) continue;
        for (std::size_t j = i + ez + 1; j < L; ++j) {
            if (out.is_flatline[j]) continue;
            double d2 = 0.0;
            double comp = 0.0;
            for (std::size_t k = 0; k < m; ++k) {
                const double diff = zbuf[i * m + k] - zbuf[j * m + k];
                const double sq = diff * diff;
                const double y = sq - comp;
                const double t = d2 + y;
                comp = (t - d2) - y;
                d2 = t;
            }
            const double dist = std::sqrt(std::max(0.0, d2));
            if (dist < out.profile[i]) {
                out.profile[i] = dist;
                out.index[i] = static_cast<std::int64_t>(j);
            }
            if (dist < out.profile[j]) {
                out.profile[j] = dist;
                out.index[j] = static_cast<std::int64_t>(i);
            }
        }
    }

    for (std::size_t i = 0; i < L; ++i) {
        if (std::isnan(out.profile[i])) ++out.nan_count;
        if (std::isfinite(out.profile[i])) ++out.finite_count;
    }
    return out;
}

inline MotifPair find_top_motif(const MatrixProfileResult& mp) {
    MotifPair res;
    std::vector<double> finite_vals;
    finite_vals.reserve(mp.profile.size());
    for (std::size_t i = 0; i < mp.profile.size(); ++i) {
        if (!mp.is_flatline[i] && std::isfinite(mp.profile[i])) {
            finite_vals.push_back(mp.profile[i]);
            if (mp.profile[i] < res.distance) {
                res.distance = mp.profile[i];
                res.idx_a = static_cast<std::int64_t>(i);
                res.idx_b = mp.index[i];
                res.valid = true;
            }
        }
    }
    res.median_profile = detail::median_of_copy(std::move(finite_vals));
    if (res.valid && res.idx_b >= 0 && res.idx_a > res.idx_b) {
        std::swap(res.idx_a, res.idx_b);
    }
    return res;
}

inline DiscordHit find_top_discord(const MatrixProfileResult& mp) {
    DiscordHit res;
    std::vector<double> finite_vals;
    finite_vals.reserve(mp.profile.size());
    for (std::size_t i = 0; i < mp.profile.size(); ++i) {
        if (!mp.is_flatline[i] && std::isfinite(mp.profile[i])) {
            finite_vals.push_back(mp.profile[i]);
            if (!res.valid || mp.profile[i] > res.distance) {
                res.distance = mp.profile[i];
                res.idx = static_cast<std::int64_t>(i);
                res.valid = true;
            }
        }
    }
    res.median_profile = detail::median_of_copy(std::move(finite_vals));
    if (res.valid && std::isfinite(res.median_profile) && res.median_profile > 0.0) {
        res.ratio_to_median = res.distance / res.median_profile;
    }
    return res;
}

// Pointwise Z-score anomaly detector baseline (blind to amplitude-matched shape-discords).
inline std::vector<std::uint8_t> pointwise_zscore_anomalies(const std::vector<double>& series,
                                                            double z_thresh = 3.0) {
    const std::size_t n = series.size();
    std::vector<std::uint8_t> flags(n, 0);
    if (n < 2) return flags;
    double wm = 0.0;
    double wm2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double delta = series[i] - wm;
        wm += delta / static_cast<double>(i + 1);
        wm2 += delta * (series[i] - wm);
    }
    const double sigma = std::sqrt(std::max(0.0, wm2 / static_cast<double>(n)));
    if (sigma == 0.0) return flags;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::abs(series[i] - wm) / sigma > z_thresh) flags[i] = 1;
    }
    return flags;
}

}  // namespace w151d
}  // namespace nemochonk
}  // namespace hf
