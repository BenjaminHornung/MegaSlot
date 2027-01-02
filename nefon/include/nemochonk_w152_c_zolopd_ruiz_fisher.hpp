#pragma once

// Wave-152-C (V29 + V30): Radical Numerical Linear Algebra & Zero-Burn Market Allocator Pack
//
// Header-only, zero-dependency ISO C++20 implementation (ZERO <regex>, ZERO __int128,
// ZERO HIP/CUDA deps, Clang/GCC -Wall -Wextra -Werror -Wpedantic clean, CPU-only, 0% GPU):
//
//   Pillar 1 — Exact Zolo-PD polar decomposition A = U H (Nakatsukasa & Freund 2016):
//              Gauss-AGM complete elliptic integral K(k), descending/ascending Landen
//              Jacobi sn/cn/dn, exact Zolotarev type-(2r-1, 2r) poles c_j and partial-
//              fraction residues a_j (r = 8 at kappa = 1e10), matrix-free sigma bounds
//              (power iteration + Hager-Higham 1-norm of R^-1), QR step + Cholesky step,
//              <= 2 iterations to ||U^T U - I||_F <= 1e-13. QDWH + Newton-Schulz baselines.
//
//   Pillar 2 — Exact Bunch-Kaufman (1977) P A P^T = L B L^T (1x1/2x2 pivots,
//              alpha = (1 + sqrt(17))/8), exact Sylvester inertia (n_+, n_-, n_0) and
//              Ax = b solve; Hager (1984)/Higham (1988) t = 1 and Higham-Tisseur (2000)
//              block t = 4 matrix-free ||A^-1||_1 estimators (<= 5 block solve steps).
//
//   Pillar 3 — Ruiz (2001) L_inf and Knight-Ruiz (2013) L_2 matrix equilibration
//              B = D_r A D_c (symmetric Newton-CG core, non-symmetric alternating
//              row/column L_2 sweeps = Sinkhorn on A o A), fail-closed zero-row/col +
//              scale-ratio clamp guards, and EXL3-style WHT-rotated 2/3-bit lattice
//              quantization with D_r^-1 / D_c^-1 absorbed into free FP16 suh/svh scales.
//
//   Pillar 4 — Exact Eisenberg-Gale Fisher market equilibrium
//              max_x sum_i B_i log(u_i(x_i)) s.t. sum_i x_ij <= c_j, x >= 0 via
//              proportional-response (Shmyrev dual mirror ascent) + active-set
//              connected-component price polish + RAS/Sinkhorn flow balancing; KKT
//              certificates (clearing, budget exhaustion, bang-per-buck, budget-weighted
//              envy-freeness, Pareto weighted-sum certificate), divisible VCG control
//              (Green-Laffont burn) and equal-split comparator.
//
// All randomness is a deterministic SplitMix64 stream (zero <random> drift).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w152c {

inline constexpr double kPi = 3.14159265358979323846264338327950288;
inline constexpr double kInf = std::numeric_limits<double>::infinity();
// Bunch-Kaufman / Bunch-Parlett pivot threshold (1 + sqrt(17)) / 8.
inline constexpr double kBunchKaufmanAlpha = 0.6403882032022076;

// ============================================================================
// 0. Shared exact dense kernels (row-major double, m >= n where stated)
// ============================================================================

class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed) : state_(seed) {}

    std::uint64_t next_u64() {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double uniform01() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    double sign() { return ((next_u64() & 1ULL) == 0ULL) ? 1.0 : -1.0; }
    double uniform_range(double lo, double hi) { return lo + (hi - lo) * uniform01(); }
    double normal01() {
        const double u1 = std::max(uniform01(), 1e-300);
        const double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }

private:
    std::uint64_t state_;
};

struct Mat {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<double> a;

    Mat() = default;
    Mat(std::size_t r, std::size_t c, double fill = 0.0) : rows(r), cols(c), a(r * c, fill) {}

    double& operator()(std::size_t i, std::size_t j) { return a[i * cols + j]; }
    const double& operator()(std::size_t i, std::size_t j) const { return a[i * cols + j]; }
    double* row(std::size_t i) { return a.data() + i * cols; }
    const double* row(std::size_t i) const { return a.data() + i * cols; }
};

inline Mat mat_identity(std::size_t n) {
    Mat I(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) I(i, i) = 1.0;
    return I;
}

inline Mat mat_scaled(const Mat& A, double s) {
    Mat C(A.rows, A.cols);
    for (std::size_t k = 0; k < A.a.size(); ++k) C.a[k] = A.a[k] * s;
    return C;
}

inline Mat mat_transpose(const Mat& A) {
    Mat T(A.cols, A.rows);
    for (std::size_t i = 0; i < A.rows; ++i)
        for (std::size_t j = 0; j < A.cols; ++j) T(j, i) = A(i, j);
    return T;
}

// C = A * B (A: m x k, B: k x n)
inline Mat mat_mul(const Mat& A, const Mat& B) {
    Mat C(A.rows, B.cols, 0.0);
    for (std::size_t i = 0; i < A.rows; ++i) {
        const double* Ai = A.row(i);
        double* Ci = C.row(i);
        for (std::size_t k = 0; k < A.cols; ++k) {
            const double aik = Ai[k];
            const double* Bk = B.row(k);
            for (std::size_t j = 0; j < B.cols; ++j) Ci[j] += aik * Bk[j];
        }
    }
    return C;
}

// C = A * B^T (A: m x k, B: n x k) -> C: m x n
inline Mat mat_mul_t(const Mat& A, const Mat& B) {
    Mat C(A.rows, B.rows, 0.0);
    for (std::size_t i = 0; i < A.rows; ++i) {
        const double* Ai = A.row(i);
        double* Ci = C.row(i);
        for (std::size_t j = 0; j < B.rows; ++j) {
            const double* Bj = B.row(j);
            double s = 0.0;
            for (std::size_t k = 0; k < A.cols; ++k) s += Ai[k] * Bj[k];
            Ci[j] = s;
        }
    }
    return C;
}

// C = A^T * B (A: k x m, B: k x n) -> C: m x n
inline Mat mat_t_mul(const Mat& A, const Mat& B) {
    Mat C(A.cols, B.cols, 0.0);
    for (std::size_t k = 0; k < A.rows; ++k) {
        const double* Ak = A.row(k);
        const double* Bk = B.row(k);
        for (std::size_t i = 0; i < A.cols; ++i) {
            const double aki = Ak[i];
            double* Ci = C.row(i);
            for (std::size_t j = 0; j < B.cols; ++j) Ci[j] += aki * Bk[j];
        }
    }
    return C;
}

inline std::vector<double> mat_vec(const Mat& A, const std::vector<double>& x) {
    std::vector<double> y(A.rows, 0.0);
    for (std::size_t i = 0; i < A.rows; ++i) {
        const double* Ai = A.row(i);
        double s = 0.0;
        for (std::size_t j = 0; j < A.cols; ++j) s += Ai[j] * x[j];
        y[i] = s;
    }
    return y;
}

inline double fro_norm(const Mat& A) {
    double s = 0.0;
    for (double v : A.a) s += v * v;
    return std::sqrt(s);
}

inline double fro_diff(const Mat& A, const Mat& B) {
    double s = 0.0;
    for (std::size_t k = 0; k < A.a.size(); ++k) {
        const double d = A.a[k] - B.a[k];
        s += d * d;
    }
    return std::sqrt(s);
}

inline double mat_one_norm(const Mat& A) {
    double best = 0.0;
    for (std::size_t j = 0; j < A.cols; ++j) {
        double s = 0.0;
        for (std::size_t i = 0; i < A.rows; ++i) s += std::abs(A(i, j));
        best = std::max(best, s);
    }
    return best;
}

inline double mat_inf_norm(const Mat& A) {
    double best = 0.0;
    for (std::size_t i = 0; i < A.rows; ++i) {
        double s = 0.0;
        const double* Ai = A.row(i);
        for (std::size_t j = 0; j < A.cols; ++j) s += std::abs(Ai[j]);
        best = std::max(best, s);
    }
    return best;
}

inline bool mat_is_finite(const Mat& A) {
    for (double v : A.a)
        if (!std::isfinite(v)) return false;
    return true;
}

inline double vec_norm2(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

inline double vec_sum_abs(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += std::abs(x);
    return s;
}

// ||U^T U - I||_F for m x n U (m >= n).
inline double ortho_err(const Mat& U) {
    const Mat G = mat_t_mul(U, U);
    double s = 0.0;
    for (std::size_t i = 0; i < U.cols; ++i)
        for (std::size_t j = 0; j < U.cols; ++j) {
            const double d = G(i, j) - ((i == j) ? 1.0 : 0.0);
            s += d * d;
        }
    return std::sqrt(s);
}

struct QRFactors {
    Mat Q;  // m x n, orthonormal columns
    Mat R;  // n x n, upper triangular
};

// Householder thin QR of m x n A (m >= n) without column pivoting.
inline QRFactors householder_qr_thin(const Mat& A) {
    const std::size_t m = A.rows;
    const std::size_t n = A.cols;
    Mat W = A;
    std::vector<std::vector<double>> vs(n);
    std::vector<double> betas(n, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
        double sigma = 0.0;
        for (std::size_t i = k + 1; i < m; ++i) {
            const double v = W(i, k);
            sigma += v * v;
        }
        const double x0 = W(k, k);
        if (sigma == 0.0) continue;  // column already reduced
        const double norm_x = std::sqrt(x0 * x0 + sigma);
        const double v0 = (x0 <= 0.0) ? (x0 - norm_x) : (-sigma / (x0 + norm_x));
        std::vector<double>& v = vs[k];
        v.assign(m - k, 0.0);
        v[0] = 1.0;
        const double inv_v0 = 1.0 / v0;
        for (std::size_t i = k + 1; i < m; ++i) v[i - k] = W(i, k) * inv_v0;
        const double beta = 2.0 * (v0 * v0) / (sigma + v0 * v0);
        betas[k] = beta;
        for (std::size_t j = k; j < n; ++j) {
            double dot = 0.0;
            for (std::size_t idx = 0; idx < m - k; ++idx) dot += v[idx] * W(k + idx, j);
            const double scale = beta * dot;
            for (std::size_t idx = 0; idx < m - k; ++idx) W(k + idx, j) -= scale * v[idx];
        }
        for (std::size_t i = k + 1; i < m; ++i) W(i, k) = 0.0;
    }
    QRFactors out;
    out.R = Mat(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i; j < n; ++j) out.R(i, j) = W(i, j);
    out.Q = Mat(m, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) out.Q(i, i) = 1.0;
    for (std::size_t kk = n; kk-- > 0;) {
        const double beta = betas[kk];
        if (beta == 0.0) continue;
        const std::vector<double>& v = vs[kk];
        for (std::size_t j = kk; j < n; ++j) {
            double dot = 0.0;
            for (std::size_t idx = 0; idx < m - kk; ++idx) dot += v[idx] * out.Q(kk + idx, j);
            const double scale = beta * dot;
            for (std::size_t idx = 0; idx < m - kk; ++idx) out.Q(kk + idx, j) -= scale * v[idx];
        }
    }
    return out;
}

// A = L L^T for SPD A (row-wise bordered form). Returns false if not numerically SPD.
inline bool cholesky_lower(const Mat& A, Mat& L) {
    const std::size_t n = A.rows;
    L = Mat(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double* Li = L.row(i);
        for (std::size_t j = 0; j < i; ++j) {
            const double* Lj = L.row(j);
            double s = A(i, j);
            for (std::size_t k = 0; k < j; ++k) s -= Li[k] * Lj[k];
            Li[j] = s / Lj[j];
        }
        double s = A(i, i);
        for (std::size_t k = 0; k < i; ++k) s -= Li[k] * Li[k];
        if (!(s > 0.0) || !std::isfinite(s)) return false;
        Li[i] = std::sqrt(s);
    }
    return true;
}

// X = (L L^T)^-1 B. Requires a successful cholesky_lower (positive diagonal).
inline Mat cholesky_solve_mat(const Mat& L, const Mat& B) {
    const std::size_t n = L.rows;
    const std::size_t p = B.cols;
    Mat X(n, p, 0.0);
    for (std::size_t c = 0; c < p; ++c) {
        for (std::size_t i = 0; i < n; ++i) {
            const double* Li = L.row(i);
            double s = B(i, c);
            for (std::size_t k = 0; k < i; ++k) s -= Li[k] * X(k, c);
            X(i, c) = s / Li[i];
        }
        for (std::size_t i = n; i-- > 0;) {
            const double lii = L(i, i);
            if (!(lii > 0.0)) return Mat();
            double s = X(i, c);
            for (std::size_t k = i + 1; k < n; ++k) s -= L(k, i) * X(k, c);
            X(i, c) = s / lii;
        }
    }
    return X;
}

inline bool solve_upper_tri(const Mat& R, const std::vector<double>& b, std::vector<double>& x) {
    const std::size_t n = R.rows;
    x.assign(n, 0.0);
    for (std::size_t i = n; i-- > 0;) {
        const double* Ri = R.row(i);
        double s = b[i];
        for (std::size_t j = i + 1; j < n; ++j) s -= Ri[j] * x[j];
        if (!(std::abs(Ri[i]) > 1e-300)) return false;
        x[i] = s / Ri[i];
    }
    return true;
}

inline bool solve_upper_tri_t(const Mat& R, const std::vector<double>& b, std::vector<double>& x) {
    const std::size_t n = R.rows;
    x.assign(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double s = b[i];
        for (std::size_t j = 0; j < i; ++j) s -= R(j, i) * x[j];
        if (!(std::abs(R(i, i)) > 1e-300)) return false;
        x[i] = s / R(i, i);
    }
    return true;
}

// Dense inverse via LU with partial pivoting (independent oracle for ||A^-1||_1).
inline bool lu_inverse(const Mat& A, Mat& Ainv) {
    const std::size_t n = A.rows;
    Mat LU = A;
    std::vector<std::size_t> piv(n);
    for (std::size_t i = 0; i < n; ++i) piv[i] = i;
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        double maxv = std::abs(LU(k, k));
        for (std::size_t i = k + 1; i < n; ++i) {
            const double v = std::abs(LU(i, k));
            if (v > maxv) {
                maxv = v;
                p = i;
            }
        }
        if (!(maxv > 0.0) || !std::isfinite(maxv)) return false;
        if (p != k) {
            std::swap_ranges(LU.row(p), LU.row(p) + n, LU.row(k));
            std::swap(piv[p], piv[k]);
        }
        const double* LUk = LU.row(k);
        for (std::size_t i = k + 1; i < n; ++i) {
            double* LUi = LU.row(i);
            const double lik = LUi[k] / LUk[k];
            LUi[k] = lik;
            for (std::size_t j = k + 1; j < n; ++j) LUi[j] -= lik * LUk[j];
        }
    }
    Ainv = Mat(n, n, 0.0);
    std::vector<double> x(n, 0.0);
    for (std::size_t col = 0; col < n; ++col) {
        for (std::size_t i = 0; i < n; ++i) {
            const double* LUi = LU.row(i);
            double s = (piv[i] == col) ? 1.0 : 0.0;
            for (std::size_t j = 0; j < i; ++j) s -= LUi[j] * x[j];
            x[i] = s;
        }
        for (std::size_t i = n; i-- > 0;) {
            const double* LUi = LU.row(i);
            double s = x[i];
            for (std::size_t j = i + 1; j < n; ++j) s -= LUi[j] * x[j];
            if (!(std::abs(LUi[i]) > 1e-300)) return false;
            x[i] = s / LUi[i];
        }
        for (std::size_t i = 0; i < n; ++i) Ainv(i, col) = x[i];
    }
    return true;
}

// Haar-random m x n (m >= n) with orthonormal columns via QR of a Gaussian matrix.
inline Mat random_orthogonal(std::size_t m, std::size_t n, SplitMix64& rng) {
    Mat G(m, n);
    for (double& v : G.a) v = rng.normal01();
    QRFactors qr = householder_qr_thin(G);
    for (std::size_t j = 0; j < n; ++j)
        if (qr.R(j, j) < 0.0)
            for (std::size_t i = 0; i < m; ++i) qr.Q(i, j) = -qr.Q(i, j);
    return qr.Q;
}

// Symmetric cyclic Jacobi eigenvalues (sorted ascending). Convergence threshold is
// relative to max(||A||_F, 1).
inline std::vector<double> sym_jacobi_eigenvalues(const Mat& A, int max_sweeps = 60, double tol = 1e-15) {
    const std::size_t n = A.rows;
    Mat M(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i; j < n; ++j) {
            const double avg = 0.5 * (A(i, j) + A(j, i));
            M(i, j) = avg;
            M(j, i) = avg;
        }
    const double scale = std::max(fro_norm(M), 1.0);
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (std::size_t p = 0; p + 1 < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = M(p, q);
                const double aapq = std::abs(apq);
                if (aapq > max_off) max_off = aapq;
                if (aapq <= tol * scale) continue;
                const double app = M(p, p);
                const double aqq = M(q, q);
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                                              : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                M(p, p) = app - t * apq;
                M(q, q) = aqq + t * apq;
                M(p, q) = 0.0;
                M(q, p) = 0.0;
                for (std::size_t k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    const double mkp = M(k, p);
                    const double mkq = M(k, q);
                    const double np = c * mkp - s * mkq;
                    const double nq = s * mkp + c * mkq;
                    M(k, p) = np;
                    M(p, k) = np;
                    M(k, q) = nq;
                    M(q, k) = nq;
                }
            }
        }
        if (max_off <= tol * scale) break;
    }
    std::vector<double> eigs(n);
    for (std::size_t i = 0; i < n; ++i) eigs[i] = M(i, i);
    std::sort(eigs.begin(), eigs.end());
    return eigs;
}

// Singular values (sorted descending) of m x n A (m >= n) via QR preconditioning +
// one-sided Hestenes-Jacobi on the columns of R (never forms A^T A explicitly).
inline std::vector<double> svd_singular_values(const Mat& A, int max_sweeps = 40, double tol = 1e-15) {
    const std::size_t n = A.cols;
    const QRFactors qr = householder_qr_thin(A);
    std::vector<std::vector<double>> cols(n, std::vector<double>(n, 0.0));
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < n; ++i) cols[j][i] = qr.R(i, j);
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (std::size_t p = 0; p + 1 < n; ++p) {
            std::vector<double>& cp = cols[p];
            for (std::size_t q = p + 1; q < n; ++q) {
                std::vector<double>& cq = cols[q];
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (std::size_t k = 0; k < n; ++k) {
                    const double vp = cp[k];
                    const double vq = cq[k];
                    app += vp * vp;
                    aqq += vq * vq;
                    apq += vp * vq;
                }
                const double denom = std::sqrt(app * aqq);
                if (denom <= 1e-300) continue;
                const double rel = std::abs(apq) / denom;
                if (rel > max_off) max_off = rel;
                if (rel <= tol) continue;
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                                              : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                for (std::size_t k = 0; k < n; ++k) {
                    const double a = cp[k];
                    const double b = cq[k];
                    cp[k] = c * a - s * b;
                    cq[k] = s * a + c * b;
                }
            }
        }
        if (max_off <= tol) break;
    }
    std::vector<double> sig(n);
    for (std::size_t j = 0; j < n; ++j) sig[j] = vec_norm2(cols[j]);
    std::sort(sig.begin(), sig.end(), std::greater<double>());
    return sig;
}

// ============================================================================
// 0b. Hager (1984) / Higham (1988) t = 1 and Higham-Tisseur (2000) block t >= 2
//     matrix-free 1-norm estimators (shared by Pillar 1 sigma bounds and Pillar 2).
//     mv(x) = A x, mvt(x) = A^T x (any matrix-free operator / triangular solve).
// ============================================================================

struct NormEst {
    double est = 0.0;
    int iters = 0;
    int block_solves = 0;  // one block step = t vector solves
    int vector_solves = 0;
};

template <class MV, class MVT>
inline NormEst hager_higham_t1_norm1(MV&& mv, MVT&& mvt, std::size_t n, int itmax) {
    NormEst out;
    std::vector<double> x(n, 1.0 / static_cast<double>(n));
    double best = 0.0;
    const int max_loops = std::max(1, (itmax + 1) / 2);
    for (int k = 1; k <= max_loops; ++k) {
        out.iters = k;
        std::vector<double> y = mv(x);
        ++out.vector_solves;
        ++out.block_solves;
        const double gamma = vec_sum_abs(y);
        if (k > 1 && gamma <= best) break;
        if (gamma > best) best = gamma;
        if (out.vector_solves + 2 > itmax) break;
        std::vector<double> xi(n);
        for (std::size_t i = 0; i < n; ++i) xi[i] = (y[i] >= 0.0) ? 1.0 : -1.0;
        std::vector<double> z = mvt(xi);
        ++out.vector_solves;
        ++out.block_solves;
        std::size_t j_max = 0;
        double z_max = std::abs(z[0]);
        for (std::size_t i = 1; i < n; ++i) {
            const double ai = std::abs(z[i]);
            if (ai > z_max) {
                z_max = ai;
                j_max = i;
            }
        }
        double ztx = 0.0;
        for (std::size_t i = 0; i < n; ++i) ztx += z[i] * x[i];
        if (k > 1 && z_max <= ztx) break;  // est == ||z||_inf == exact ||A||_1
        x.assign(n, 0.0);
        x[j_max] = 1.0;
    }
    out.est = best;
    return out;
}

inline bool hh_cols_parallel(const std::vector<double>& a, const std::vector<double>& b) {
    bool same = true;
    bool neg = true;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) same = false;
        if (a[i] != -b[i]) neg = false;
    }
    return same || neg;
}

// Higham-Tisseur (2000) Algorithm 2.4 block 1-norm estimator with t columns. Each
// iteration costs one block solve with A and one with A^T; with itmax = 3 this is
// at most 3 forward + 2 transpose = 5 block solve steps. est <= ||A||_1 always.
// W152-C candidate rule: every sign probe's argmax index first (so the t = 1 Hager path is
// always contained in the block path), then the largest-h untested indices; the full itmax
// budget is always spent (no early break), so est is the max over all evaluated columns.
template <class MV, class MVT>
inline NormEst hager_higham_block_norm1(MV&& mv, MVT&& mvt, std::size_t n, int t_in, int itmax,
                                        std::uint64_t seed) {
    NormEst out;
    const int t = std::max(1, std::min(t_in, static_cast<int>(n)));
    SplitMix64 rng(seed + 17ULL * static_cast<std::uint64_t>(t) + 31ULL * static_cast<std::uint64_t>(n));
    const double inv_n = 1.0 / static_cast<double>(n);
    std::vector<std::vector<double>> Xcols;
    Xcols.push_back(std::vector<double>(n, inv_n));
    if (t >= 2) {
        std::vector<double> c(n);
        for (std::size_t i = 0; i < n; ++i) c[i] = ((i % 2 == 0) ? 1.0 : -1.0) * inv_n;
        Xcols.push_back(c);
    }
    for (int c_idx = 2; c_idx < t; ++c_idx) {
        bool placed = false;
        for (int tr = 0; tr < 20 && !placed; ++tr) {
            std::vector<double> col(n);
            for (std::size_t i = 0; i < n; ++i) col[i] = rng.sign() * inv_n;
            bool parallel = false;
            for (const auto& prev : Xcols)
                if (hh_cols_parallel(col, prev)) parallel = true;
            if (!parallel) {
                Xcols.push_back(col);
                placed = true;
            }
        }
        if (!placed) {
            std::vector<double> col(n);
            for (std::size_t i = 0; i < n; ++i) col[i] = rng.sign() * inv_n;
            Xcols.push_back(col);
        }
    }
    double best_est = 0.0;
    std::vector<char> used(n, 0);
    std::vector<std::vector<double>> S_hist;
    for (int it = 1; it <= itmax; ++it) {
        out.iters = it;
        const int tc = static_cast<int>(Xcols.size());
        std::vector<std::vector<double>> Ycols(tc);
        double cur_max = 0.0;
        for (int c = 0; c < tc; ++c) {
            Ycols[c] = mv(Xcols[c]);
            ++out.vector_solves;
            const double nm = vec_sum_abs(Ycols[c]);
            if (nm > cur_max) cur_max = nm;
        }
        ++out.block_solves;
        if (it > 1 && cur_max <= best_est) break;
        if (cur_max > best_est) best_est = cur_max;
        if (it == itmax) break;

        std::vector<std::vector<double>> Scols(tc);
        for (int c = 0; c < tc; ++c) {
            std::vector<double> sc(n);
            for (std::size_t i = 0; i < n; ++i) sc[i] = (Ycols[c][i] >= 0.0) ? 1.0 : -1.0;
            for (int tr = 0; tr < 12; ++tr) {
                bool parallel = false;
                for (const auto& prev : S_hist)
                    if (hh_cols_parallel(sc, prev)) parallel = true;
                for (int cc = 0; cc < c && !parallel; ++cc)
                    if (hh_cols_parallel(sc, Scols[cc])) parallel = true;
                if (!parallel) break;
                for (std::size_t i = 0; i < n; ++i) sc[i] = rng.sign();
            }
            Scols[c] = sc;
        }
        for (const auto& sc : Scols) S_hist.push_back(sc);
        std::vector<std::vector<double>> Zcols(tc);
        for (int c = 0; c < tc; ++c) {
            Zcols[c] = mvt(Scols[c]);
            ++out.vector_solves;
        }
        ++out.block_solves;
        std::vector<double> h(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            double mx = 0.0;
            for (int c = 0; c < tc; ++c) mx = std::max(mx, std::abs(Zcols[c][i]));
            h[i] = mx;
        }
        std::vector<std::size_t> ranked(n);
        for (std::size_t i = 0; i < n; ++i) ranked[i] = i;
        std::stable_sort(ranked.begin(), ranked.end(),
                         [&](std::size_t a, std::size_t b) { return h[a] > h[b]; });
        // Candidate rule (W152-C): (1) the argmax of every sign probe, in probe order, so the
        // t = 1 Hager path (the ones/n column) is always contained in the block path; then
        // (2) the largest-h untested indices (Higham-Tisseur Alg. 2.4). The full itmax budget is
        // always spent — the estimate is a max over evaluated columns and can only rise.
        std::vector<std::size_t> chosen;
        std::vector<char> picked(n, 0);
        // (1) every sign probe's own argmax, in probe order — the t = 1 Hager path is the first probe.
        for (int c = 0; c < tc && static_cast<int>(chosen.size()) < t; ++c) {
            std::size_t jm = 0;
            double mx = -1.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double a = std::abs(Zcols[c][i]);
                if (a > mx) {
                    mx = a;
                    jm = i;
                }
            }
            if (!used[jm] && !picked[jm]) {
                chosen.push_back(jm);
                picked[jm] = 1;
            }
        }
        // (2) fill with the largest-h untested candidates (Alg. 2.4).
        for (std::size_t idx : ranked) {
            if (static_cast<int>(chosen.size()) >= t) break;
            if (!used[idx] && !picked[idx]) {
                chosen.push_back(idx);
                picked[idx] = 1;
            }
        }
        if (chosen.empty()) break;
        for (std::size_t idx : chosen) used[idx] = 1;
        Xcols.assign(chosen.size(), std::vector<double>(n, 0.0));
        for (std::size_t c = 0; c < chosen.size(); ++c) Xcols[c][chosen[c]] = 1.0;
    }
    out.est = best_est;
    return out;
}

// ============================================================================
// 1. PILLAR 1 — Exact Zolo-PD polar decomposition (Nakatsukasa & Freund 2016)
// ============================================================================

// Complete elliptic integral K(k) from the complementary modulus k' = kp in (0, 1]:
// K(k) = pi / (2 AGM(1, k')) — zero cancellation even at k' = 1e-15.
inline double complete_elliptic_k_from_kp(double kp) {
    double a = 1.0;
    double b = kp;
    for (int it = 0; it < 60; ++it) {
        const double an = 0.5 * (a + b);
        const double bn = std::sqrt(a * b);
        if (std::abs(an - bn) <= 1e-16 * an) {
            a = an;
            break;
        }
        a = an;
        b = bn;
    }
    return 0.5 * kPi / a;
}

struct JacobiElliptic {
    double sn = 0.0;
    double cn = 0.0;
    double dn = 0.0;
};

// sn, cn, dn at u = alpha * K(k) (alpha in [0, 1], k' = kp) via the descending Landen
// chain on k' and the strictly-positive ascending Landen recurrence.
inline JacobiElliptic jacobi_elliptic_from_kp(double alpha, double kp) {
    if (alpha <= 0.0) return JacobiElliptic{0.0, 1.0, 1.0};
    if (alpha >= 1.0) return JacobiElliptic{1.0, 0.0, kp};
    double kps[48];
    double mus[48];
    int len = 0;
    double cur = kp;
    for (int i = 0; i < 40; ++i) {
        const double mu = (1.0 - cur) / (1.0 + cur);
        if (mu <= 1e-16) break;
        kps[len] = cur;
        mus[len] = mu;
        ++len;
        cur = (2.0 * std::sqrt(cur)) / (1.0 + cur);
    }
    const double phi = alpha * 0.5 * kPi;  // base level k = 0: sn(u) = sin(u)
    double sn = std::sin(phi);
    double cn = std::cos(phi);
    double dn = 1.0;
    for (int i = len - 1; i >= 0; --i) {
        const double mu = mus[i];
        const double kpi = kps[i];
        const double denom = 1.0 + mu * sn * sn;
        const double sn_new = ((1.0 + mu) * sn) / denom;
        const double cn_new = (cn * dn) / denom;
        const double dn_new = ((2.0 * kpi) / (1.0 + kpi) + mu * cn * cn) / denom;
        sn = sn_new;
        cn = cn_new;
        dn = dn_new;
    }
    return JacobiElliptic{sn, cn, dn};
}

// Exact Zolotarev type-(2r-1, 2r) rational approximation of sign(x) on [ell, 1]:
//   Z(x) = M * sum_{j=1..r} a_j * x / (x^2 + c_odd[j])
// with poles c_m = ell^2 sn^2(mK/(2r)) / cn^2(mK/(2r)), m = 1..2r-1 and the exact
// symmetry c_{2r-m} = ell^2 / c_m.
struct ZolotarevCoeffs {
    std::vector<double> c_odd;   // r poles
    std::vector<double> c_even;  // r-1 zeros
    std::vector<double> a_res;   // r partial-fraction residues (> 0)
    double m_max_norm = 0.0;     // maps [ell, 1] -> [ell_next, 1]
    double m_opt_norm = 0.0;     // equioscillates symmetrically around 1
    double ell_next = 0.0;
    double max_err_opt = 0.0;
};

inline ZolotarevCoeffs zolotarev_poles_and_residues(double ell, int r) {
    ZolotarevCoeffs z;
    z.c_odd.assign(static_cast<std::size_t>(r), 0.0);
    z.c_even.assign(static_cast<std::size_t>(r - 1), 0.0);
    z.a_res.assign(static_cast<std::size_t>(r), 0.0);
    std::vector<double> c(static_cast<std::size_t>(2 * r), 0.0);  // c[m], m = 1..2r-1
    for (int m = 1; m <= r; ++m) {
        if (m == r) {
            c[static_cast<std::size_t>(m)] = ell;  // c_r = ell^2 sn^2(K/2)/cn^2(K/2) = ell
        } else {
            const JacobiElliptic e = jacobi_elliptic_from_kp(static_cast<double>(m) / (2.0 * static_cast<double>(r)), ell);
            const double sc = e.sn / e.cn;
            const double val = (ell * sc) * (ell * sc);
            c[static_cast<std::size_t>(m)] = val;
            c[static_cast<std::size_t>(2 * r - m)] = (ell * ell) / val;
        }
    }
    for (int j = 0; j < r; ++j) z.c_odd[static_cast<std::size_t>(j)] = c[static_cast<std::size_t>(2 * j + 1)];
    for (int j = 0; j < r - 1; ++j) z.c_even[static_cast<std::size_t>(j)] = c[static_cast<std::size_t>(2 * j + 2)];
    for (int j = 0; j < r; ++j) {
        const double cj = z.c_odd[static_cast<std::size_t>(j)];
        double num = 1.0;
        for (double ce : z.c_even) num *= (ce - cj);
        double den = 1.0;
        for (int k = 0; k < r; ++k)
            if (k != j) den *= (z.c_odd[static_cast<std::size_t>(k)] - cj);
        z.a_res[static_cast<std::size_t>(j)] = num / den;
    }
    auto eval_unnorm = [&](double x) {
        const double x2 = x * x;
        double s = 0.0;
        for (int j = 0; j < r; ++j) s += z.a_res[static_cast<std::size_t>(j)] * x / (x2 + z.c_odd[static_cast<std::size_t>(j)]);
        return s;
    };
    const double f_min = eval_unnorm(1.0);  // exact minimum on [ell, 1] at x = 1 (and x = ell)
    const JacobiElliptic e1 = jacobi_elliptic_from_kp(1.0 / (2.0 * static_cast<double>(r)), ell);
    const double x_peak = ell / e1.dn;      // exact maximum at x = ell / dn(K/(2r))
    const double f_max = eval_unnorm(x_peak);
    z.m_max_norm = 1.0 / f_max;
    z.m_opt_norm = 2.0 / (f_min + f_max);
    z.ell_next = std::min(1.0, f_min / f_max);
    z.max_err_opt = std::abs(f_max - f_min) / (f_max + f_min);
    return z;
}

// Nakatsukasa & Freund (2016) Table 3.1 degree selection for 2-iteration convergence.
inline int zolo_choose_r(double kappa_est) {
    if (kappa_est < 1.001) return 1;
    if (kappa_est < 2.0) return 2;
    if (kappa_est < 6.5) return 3;
    if (kappa_est < 180.0) return 4;
    if (kappa_est < 1.5e4) return 5;
    if (kappa_est < 2.0e6) return 6;
    if (kappa_est < 1.0e9) return 7;
    return 8;
}

// Evaluate the (unnormalised) Zolotarev rational function Z(x) at x > 0.
inline double zolotarev_eval(const ZolotarevCoeffs& z, double x) {
    const double x2 = x * x;
    double s = 0.0;
    for (std::size_t j = 0; j < z.c_odd.size(); ++j) s += z.a_res[j] * x / (x2 + z.c_odd[j]);
    return s;
}

struct SigmaBounds {
    double alpha = 0.0;          // upper bound on sigma_max(A)
    double l0 = 0.0;             // lower bound on sigma_min(A / alpha)
    bool rank_deficient = false;
    double kappa_est = 0.0;
};

// Matrix-free sigma bounds (no SVD): up to 30 power iterations tighten alpha, which is made a
// certified upper bound on sigma_max via alpha = min(||A||_F, max(s_est*1.02, sqrt(||A||_1 ||A||_inf)));
// a thin QR of X0 = A / alpha gives R and the Higham-Tisseur t = 2 1-norm estimate of R^-1
// gives L0 = 0.85 / (sqrt(n) * est) <= 0.85 / (sqrt(n) ||R^-1||_1) <= 0.85 * sigma_min(X0).
inline SigmaBounds estimate_sigma_bounds(const Mat& A) {
    SigmaBounds sb;
    const std::size_t m = A.rows;
    const std::size_t n = A.cols;
    const double fro = fro_norm(A);
    if (!(fro > 0.0)) {
        sb.rank_deficient = true;
        sb.kappa_est = kInf;
        return sb;
    }
    std::vector<double> v(n, 1.0 / std::sqrt(static_cast<double>(n)));
    double s_est = fro;
    double s_prev = 0.0;
    bool zero = false;
    for (int it = 0; it < 30; ++it) {
        std::vector<double> Av(m, 0.0), w(n, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            const double* Ai = A.row(i);
            double s = 0.0;
            for (std::size_t j = 0; j < n; ++j) s += Ai[j] * v[j];
            Av[i] = s;
        }
        const double nrm = vec_norm2(Av);
        if (!(nrm > 1e-300)) {
            zero = true;
            break;
        }
        for (std::size_t i = 0; i < m; ++i) Av[i] /= nrm;
        for (std::size_t k = 0; k < m; ++k) {
            const double* Ak = A.row(k);
            const double uk = Av[k];
            for (std::size_t j = 0; j < n; ++j) w[j] += Ak[j] * uk;
        }
        const double wnrm = vec_norm2(w);
        if (!(wnrm > 1e-300)) {
            zero = true;
            break;
        }
        s_est = wnrm;
        for (std::size_t j = 0; j < n; ++j) v[j] = w[j] / wnrm;
        if (it >= 8 && std::abs(s_est - s_prev) <= 1e-4 * s_est) break;
        s_prev = s_est;
    }
    if (zero) {
        sb.rank_deficient = true;
        sb.kappa_est = kInf;
        return sb;
    }
    // Certified upper bound: sigma_max(A) <= ||A||_F and sigma_max(A)^2 <= ||A||_1 ||A||_inf
    // (Holder), so alpha = min(||A||_F, max(s_est * 1.02, sqrt(||A||_1 ||A||_inf))) >= sigma_max(A)
    // always; the power iteration just keeps it tight.
    sb.alpha = std::min(fro, std::max(s_est * 1.02, std::sqrt(mat_one_norm(A) * mat_inf_norm(A))));
    Mat X0 = mat_scaled(A, 1.0 / sb.alpha);
    const QRFactors qr = householder_qr_thin(X0);
    double min_diag = kInf;
    double max_diag = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = std::abs(qr.R(i, i));
        min_diag = std::min(min_diag, d);
        max_diag = std::max(max_diag, d);
    }
    if (min_diag <= 1e-14 * std::max(max_diag, 1.0)) {
        sb.rank_deficient = true;
        sb.kappa_est = kInf;
        return sb;
    }
    auto mv = [&](const std::vector<double>& x) {
        std::vector<double> y;
        solve_upper_tri(qr.R, x, y);
        return y;
    };
    auto mvt = [&](const std::vector<double>& x) {
        std::vector<double> y;
        solve_upper_tri_t(qr.R, x, y);
        return y;
    };
    const NormEst ne = hager_higham_block_norm1(mv, mvt, n, 2, 3, 911ULL);
    if (!(ne.est > 0.0) || !std::isfinite(ne.est)) {
        sb.rank_deficient = true;
        sb.kappa_est = kInf;
        return sb;
    }
    sb.kappa_est = ne.est * mat_one_norm(qr.R);
    if (sb.kappa_est >= 1e14) {
        sb.rank_deficient = true;
        sb.l0 = 1.0 / sb.kappa_est;
        return sb;
    }
    sb.l0 = std::min(0.999999, std::max(1e-14, 0.85 / (std::sqrt(static_cast<double>(n)) * ne.est)));
    return sb;
}

struct PolarResult {
    Mat U;                        // orthogonal polar factor (m x n, U^T U = I)
    Mat H;                        // symmetric PSD factor, A = U H (exactly in exact arithmetic)
    int iters = 0;
    int r_poles = 0;
    int qr_count = 0;
    int chol_count = 0;
    bool rank_deficient = false;
    bool finite = false;
    double kappa_est = 0.0;
    double ell0 = 0.0;
    double orth_err = 0.0;        // ||U^T U - I||_F
    double back_err = 0.0;        // ||U H - A||_F / ||A||_F with H = sym(U^T A)
};

inline void polar_finalize(PolarResult& res, const Mat& A) {
    res.orth_err = ortho_err(res.U);
    res.finite = mat_is_finite(res.U);
    const Mat UtA = mat_t_mul(res.U, A);
    const std::size_t n = A.cols;
    res.H = Mat(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) res.H(i, j) = 0.5 * (UtA(i, j) + UtA(j, i));
    res.back_err = fro_diff(mat_mul(res.U, res.H), A) / fro_norm(A);
    if (res.orth_err > 1e-6) res.rank_deficient = true;
}

// One Zolo-QDWH map X <- M * sum_j a_j X (X^T X + c_j I)^-1 on the singular values in
// [ell, 1] using the QR branch [X; sqrt(c_j) I] = [Q1; Q2] R  =>  X(X^T X + c_j I)^-1 = Q1 Q2^T / sqrt(c_j)
// (ill-conditioned Z = X^T X + c_j I) or the Cholesky branch (well-conditioned Z).
inline void zolo_apply_map(const Mat& X, const ZolotarevCoeffs& z, double m_use, bool prefer_chol,
                           Mat& Xn, int& qr_count, int& chol_count) {
    const std::size_t m = X.rows;
    const std::size_t n = X.cols;
    const int r = static_cast<int>(z.c_odd.size());
    Mat XtX, Xt;
    if (prefer_chol) {
        XtX = mat_t_mul(X, X);
        Xt = mat_transpose(X);
    }
    for (int j = 0; j < r; ++j) {
        const double cj = z.c_odd[static_cast<std::size_t>(j)];
        const double w = m_use * z.a_res[static_cast<std::size_t>(j)];
        bool done = false;
        if (prefer_chol) {
            Mat Z = XtX;
            for (std::size_t i = 0; i < n; ++i) Z(i, i) += cj;
            Mat Lc;
            if (cholesky_lower(Z, Lc)) {
                const Mat Y = cholesky_solve_mat(Lc, Xt);  // (X^T X + c_j I) Y = X^T  (n x m)
                if (Y.rows == n && Y.cols == m) {
                    for (std::size_t i = 0; i < m; ++i)
                        for (std::size_t q = 0; q < n; ++q) Xn(i, q) += w * Y(q, i);
                    ++chol_count;
                    done = true;
                }
            }
        }
        if (done) continue;
        const double sc = std::sqrt(cj);
        Mat B(m + n, n);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t q = 0; q < n; ++q) B(i, q) = X(i, q);
        for (std::size_t i = 0; i < n; ++i) B(m + i, i) = sc;
        const QRFactors qr = householder_qr_thin(B);
        Mat Q1(m, n), Q2(n, n);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t q = 0; q < n; ++q) Q1(i, q) = qr.Q(i, q);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t q = 0; q < n; ++q) Q2(i, q) = qr.Q(m + i, q);
        const Mat Q1Q2T = mat_mul_t(Q1, Q2);
        const double coeff = w / sc;
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t q = 0; q < n; ++q) Xn(i, q) += coeff * Q1Q2T(i, q);
        ++qr_count;
    }
}

// Exact Zolo-PD (Nakatsukasa & Freund 2016): 2 iterations. Step 0 maps [ell, 1] ->
// [ell_next, 1] with M_max (QR branch, ill-conditioned), the final step uses the
// equioscillating M_opt (Cholesky branch) to land U^T U = I at machine precision.
// force_r > 0 overrides the Table 3.1 degree selection (e.g. force_r = 8).
inline PolarResult zolo_pd_polar(const Mat& A, int max_iter = 2, int force_r = 0) {
    PolarResult res;
    const std::size_t m = A.rows;
    const std::size_t n = A.cols;
    const SigmaBounds sb = estimate_sigma_bounds(A);
    res.kappa_est = sb.kappa_est;
    res.rank_deficient = sb.rank_deficient;
    if (!(sb.alpha > 0.0)) {
        res.U = Mat(m, n);
        polar_finalize(res, A);
        return res;
    }
    Mat X = mat_scaled(A, 1.0 / sb.alpha);
    double ell = std::max(sb.l0, 1e-14);
    res.ell0 = ell;
    const int r = (force_r > 0) ? force_r : zolo_choose_r(1.0 / ell);
    res.r_poles = r;
    const int hard_max = std::max(max_iter, 2);
    for (int step = 0; step < hard_max; ++step) {
        res.iters = step + 1;
        const ZolotarevCoeffs z = zolotarev_poles_and_residues(ell, r);
        const bool is_final = (step == 1) || (z.max_err_opt <= 1e-15);
        const double m_use = is_final ? z.m_opt_norm : z.m_max_norm;
        const bool prefer_chol = ell > 1e-2;
        Mat Xn(m, n, 0.0);
        zolo_apply_map(X, z, m_use, prefer_chol, Xn, res.qr_count, res.chol_count);
        X = Xn;
        ell = z.ell_next;
        if (is_final) break;
    }
    // Safeguard: if 2 steps did not reach orthogonality (never hit for sigma in [ell, 1]),
    // keep iterating with M_opt on the updated ell.
    if (hard_max > 2) {
        double o = ortho_err(X);
        while (res.iters < hard_max && o > 1e-12) {
            const ZolotarevCoeffs z = zolotarev_poles_and_residues(ell, r);
            Mat Xn(m, n, 0.0);
            zolo_apply_map(X, z, z.m_opt_norm, true, Xn, res.qr_count, res.chol_count);
            X = Xn;
            ell = z.ell_next;
            ++res.iters;
            o = ortho_err(X);
        }
    }
    res.U = X;  // polar(A) = polar(A / alpha) for alpha > 0: scale-invariant, never rescale U
    polar_finalize(res, A);
    return res;
}

// QDWH (Nakatsukasa-Bai-Gygi 2010) baseline: Newton-like (a, b, c) iteration with the
// QR branch when c > 100 and the Cholesky branch otherwise.
inline PolarResult qdwh_polar(const Mat& A, int max_iter = 8) {
    PolarResult res;
    const std::size_t m = A.rows;
    const std::size_t n = A.cols;
    const SigmaBounds sb = estimate_sigma_bounds(A);
    res.kappa_est = sb.kappa_est;
    res.rank_deficient = sb.rank_deficient;
    if (!(sb.alpha > 0.0)) {
        res.U = Mat(m, n);
        polar_finalize(res, A);
        return res;
    }
    Mat X = mat_scaled(A, 1.0 / sb.alpha);
    double lk = std::max(sb.l0, 1e-14);
    for (int k = 0; k < max_iter; ++k) {
        res.iters = k + 1;
        double ak, bk, ck;
        if (lk >= 1.0 - 1e-15) {
            ak = 3.0;
            bk = 1.0;
            ck = 3.0;
        } else {
            const double om = (1.0 - lk) * (1.0 + lk);
            const double dk = std::cbrt((4.0 * om) / (lk * lk * lk * lk));
            const double sq = std::sqrt(1.0 + dk);
            const double inner = std::max(0.0, 8.0 - 4.0 * dk + (8.0 * (2.0 - lk * lk)) / (lk * lk * sq));
            ak = sq + 0.5 * std::sqrt(inner);
            bk = 0.25 * (ak - 1.0) * (ak - 1.0);
            ck = ak + bk - 1.0;
        }
        const double l_next = std::min(1.0, lk * (ak + bk * lk * lk) / (1.0 + ck * lk * lk));
        const double w1 = bk / ck;
        const double w2 = ak - w1;
        Mat Xn(m, n, 0.0);
        bool done = false;
        if (ck <= 100.0) {
            Mat Z = mat_scaled(mat_t_mul(X, X), ck);  // I + c X^T X (QDWH form, not X^T X + c I)
            for (std::size_t i = 0; i < n; ++i) Z(i, i) += 1.0;
            Mat Lc;
            if (cholesky_lower(Z, Lc)) {
                const Mat Y = cholesky_solve_mat(Lc, mat_transpose(X));
                if (Y.rows == n && Y.cols == m) {
                    for (std::size_t i = 0; i < m; ++i)
                        for (std::size_t q = 0; q < n; ++q) Xn(i, q) = w1 * X(i, q) + w2 * Y(q, i);
                    ++res.chol_count;
                    done = true;
                }
            }
        }
        if (!done) {
            const double sc = std::sqrt(ck);
            Mat B(m + n, n);
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t q = 0; q < n; ++q) B(i, q) = sc * X(i, q);
            for (std::size_t i = 0; i < n; ++i) B(m + i, i) = 1.0;
            const QRFactors qr = householder_qr_thin(B);
            Mat Q1(m, n), Q2(n, n);
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t q = 0; q < n; ++q) Q1(i, q) = qr.Q(i, q);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t q = 0; q < n; ++q) Q2(i, q) = qr.Q(m + i, q);
            const Mat Q1Q2T = mat_mul_t(Q1, Q2);
            const double coeff = w2 / sc;
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t q = 0; q < n; ++q) Xn(i, q) = w1 * X(i, q) + coeff * Q1Q2T(i, q);
            ++res.qr_count;
        }
        const double diff = fro_diff(Xn, X);
        X = Xn;
        lk = l_next;
        if (diff <= 1e-14 * std::sqrt(static_cast<double>(n)) && std::abs(1.0 - lk) <= 1e-13) break;
    }
    res.U = X;  // scale-invariant polar factor
    polar_finalize(res, A);
    return res;
}

// Newton-Schulz baseline X_{k+1} = 0.5 X_k (3I - X_k^T X_k). Converges quadratically only
// for sigma(X_0) < sqrt(3); stalls at small sigma (kappa = 1e10), flips sign for
// sigma_0 in (sqrt(3), sqrt(5)) and diverges for sigma_0 > sqrt(5).
struct NewtonSchulzResult {
    Mat X;
    int iters = 0;
    bool converged = false;
    bool diverged = false;
    double orth_err = 0.0;
};

inline NewtonSchulzResult newton_schulz_polar(const Mat& A, bool scale_by_sigma_max = true, int max_iter = 50,
                                              double tol = 1e-13) {
    NewtonSchulzResult res;
    const std::size_t n = A.cols;
    Mat X;
    if (scale_by_sigma_max) {
        // Same certified sigma_max upper bound as Zolo-PD / QDWH (power iteration + QR bound).
        const SigmaBounds sb = estimate_sigma_bounds(A);
        const double alpha = (sb.alpha > 0.0) ? sb.alpha : fro_norm(A);
        X = (alpha > 0.0) ? mat_scaled(A, 1.0 / alpha) : A;
    } else {
        X = A;
    }
    for (int k = 0; k < max_iter; ++k) {
        res.iters = k + 1;
        const Mat XtX = mat_t_mul(X, X);
        Mat M(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) M(i, j) = ((i == j) ? 3.0 : 0.0) - XtX(i, j);
        Mat Xn = mat_scaled(mat_mul(X, M), 0.5);
        if (!mat_is_finite(Xn) || fro_norm(Xn) > 1e50) {
            res.diverged = true;
            res.X = Xn;
            break;
        }
        const double diff = fro_diff(Xn, X);
        X = Xn;
        if (diff <= tol * std::sqrt(static_cast<double>(n)) && ortho_err(X) <= tol * std::sqrt(static_cast<double>(n))) {
            res.converged = true;
            break;
        }
    }
    res.X = X;
    if (!res.diverged) res.orth_err = ortho_err(X);
    return res;
}

// ============================================================================
// 2. PILLAR 2 — Exact Bunch-Kaufman L B L^T + Sylvester inertia + 1-norm estimators
// ============================================================================

struct BKBlock {
    int size = 1;  // 1 or 2
    double e00 = 0.0;
    double e01 = 0.0;
    double e11 = 0.0;
};

struct BunchKaufman {
    std::size_t n = 0;
    std::vector<std::size_t> perm;  // (P A P^T)[i][j] = A[perm[i]][perm[j]]
    Mat L;                          // unit lower triangular
    std::vector<BKBlock> blocks;    // block b occupies permuted indices offset[b] .. offset[b]+size-1
    std::vector<std::size_t> offset;
    int n_2x2 = 0;
    double max_growth = 0.0;        // max |trailing entry| during factorization / max|A|
};

// Exact Bunch-Kaufman (1977) symmetric indefinite factorization P A P^T = L B L^T with
// 1x1 / 2x2 pivots and alpha = (1 + sqrt(17)) / 8 (Bunch-Parlett growth bound <= 2.78).
inline BunchKaufman bunch_kaufman_factor(const Mat& A) {
    const std::size_t n = A.rows;
    BunchKaufman bk;
    bk.n = n;
    Mat M(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i; j < n; ++j) {
            const double avg = 0.5 * (A(i, j) + A(j, i));
            M(i, j) = avg;
            M(j, i) = avg;
        }
    bk.L = mat_identity(n);
    bk.perm.resize(n);
    for (std::size_t i = 0; i < n; ++i) bk.perm[i] = i;
    double a_max0 = 0.0;
    for (double v : A.a) a_max0 = std::max(a_max0, std::abs(v));
    double max_entry = a_max0;
    auto sym_swap = [&](std::size_t i1, std::size_t i2, std::size_t k_done) {
        if (i1 == i2) return;
        std::swap(bk.perm[i1], bk.perm[i2]);
        std::swap_ranges(M.row(i1), M.row(i1) + n, M.row(i2));
        for (std::size_t i = 0; i < n; ++i) std::swap(M(i, i1), M(i, i2));
        for (std::size_t j = 0; j < k_done; ++j) std::swap(bk.L(i1, j), bk.L(i2, j));
    };
    std::size_t k = 0;
    while (k < n) {
        const double akk = std::abs(M(k, k));
        double lam = 0.0;
        std::size_t r = k;
        for (std::size_t i = k + 1; i < n; ++i) {
            const double v = std::abs(M(i, k));
            if (v > lam) {
                lam = v;
                r = i;
            }
        }
        if (std::max(akk, lam) == 0.0) {
            bk.blocks.push_back(BKBlock{1, 0.0, 0.0, 0.0});
            bk.offset.push_back(k);
            ++k;
            continue;
        }
        int s = 1;
        if (!(akk >= kBunchKaufmanAlpha * lam)) {
            double sigma = 0.0;
            for (std::size_t i = k; i < n; ++i) {
                if (i == r) continue;
                const double v = std::abs(M(i, r));
                if (v > sigma) sigma = v;
            }
            if (akk * sigma >= kBunchKaufmanAlpha * lam * lam) {
                s = 1;
            } else if (std::abs(M(r, r)) >= kBunchKaufmanAlpha * sigma) {
                sym_swap(k, r, k);
                s = 1;
            } else {
                sym_swap(k + 1, r, k);
                s = 2;
            }
        }
        // A 2x2 pivot with an exactly zero determinant (measure-zero event) is split into
        // two 1x1 pivots so that L B L^T == P A P^T holds exactly in every case.
        if (s == 2) {
            const double e00 = M(k, k), e01 = M(k, k + 1), e11 = M(k + 1, k + 1);
            if ((e00 * e11 - e01 * e01) == 0.0) s = 1;
        }
        if (s == 1) {
            const double d = M(k, k);
            bk.blocks.push_back(BKBlock{1, d, 0.0, 0.0});
            bk.offset.push_back(k);
            if (d != 0.0) {
                const double inv_d = 1.0 / d;
                for (std::size_t i = k + 1; i < n; ++i) bk.L(i, k) = M(i, k) * inv_d;
                for (std::size_t i = k + 1; i < n; ++i) {
                    const double lik = bk.L(i, k);
                    double* Mi = M.row(i);
                    for (std::size_t j = i; j < n; ++j) {
                        const double val = Mi[j] - lik * M(j, k);
                        Mi[j] = val;
                        M(j, i) = val;
                        max_entry = std::max(max_entry, std::abs(val));
                    }
                }
            }
            ++k;
        } else {
            const double e00 = M(k, k), e01 = M(k, k + 1), e11 = M(k + 1, k + 1);
            bk.blocks.push_back(BKBlock{2, e00, e01, e11});
            bk.offset.push_back(k);
            ++bk.n_2x2;
            const double det = e00 * e11 - e01 * e01;
            const double inv_det = 1.0 / det;
            const std::size_t m_rem = n - (k + 2);
            std::vector<double> v0(m_rem, 0.0), v1(m_rem, 0.0);
            for (std::size_t idx = 0; idx < m_rem; ++idx) {
                v0[idx] = M(k + 2 + idx, k);
                v1[idx] = M(k + 2 + idx, k + 1);
            }
            for (std::size_t idx = 0; idx < m_rem; ++idx) {
                bk.L(k + 2 + idx, k) = (e11 * v0[idx] - e01 * v1[idx]) * inv_det;
                bk.L(k + 2 + idx, k + 1) = (-e01 * v0[idx] + e00 * v1[idx]) * inv_det;
            }
            for (std::size_t ia = 0; ia < m_rem; ++ia) {
                const std::size_t i = k + 2 + ia;
                const double l0 = bk.L(i, k), l1 = bk.L(i, k + 1);
                double* Mi = M.row(i);
                for (std::size_t jb = ia; jb < m_rem; ++jb) {
                    const std::size_t j = k + 2 + jb;
                    const double val = Mi[j] - (l0 * v0[jb] + l1 * v1[jb]);
                    Mi[j] = val;
                    M(j, i) = val;
                    max_entry = std::max(max_entry, std::abs(val));
                }
            }
            k += 2;
        }
    }
    bk.max_growth = (a_max0 > 0.0) ? (max_entry / a_max0) : 0.0;
    return bk;
}

// Dense L B L^T in permuted coordinates.
inline Mat bunch_kaufman_dense(const BunchKaufman& bk) {
    const std::size_t n = bk.n;
    Mat LB(n, n, 0.0);
    for (std::size_t b = 0; b < bk.blocks.size(); ++b) {
        const BKBlock& blk = bk.blocks[b];
        const std::size_t k = bk.offset[b];
        for (std::size_t i = 0; i < n; ++i) {
            const double lik = bk.L(i, k);
            if (blk.size == 1) {
                for (std::size_t j = 0; j < n; ++j) LB(i, j) += lik * blk.e00 * bk.L(j, k);
            } else {
                const double lik1 = bk.L(i, k + 1);
                const double t0 = lik * blk.e00 + lik1 * blk.e01;
                const double t1 = lik * blk.e01 + lik1 * blk.e11;
                for (std::size_t j = 0; j < n; ++j) LB(i, j) += t0 * bk.L(j, k) + t1 * bk.L(j, k + 1);
            }
        }
    }
    return LB;
}

// ||P A P^T - L B L^T||_F / ||A||_F.
inline double bunch_kaufman_reconstruct_err(const Mat& A, const BunchKaufman& bk) {
    const Mat LBLt = bunch_kaufman_dense(bk);
    double num = 0.0;
    for (std::size_t i = 0; i < bk.n; ++i)
        for (std::size_t j = 0; j < bk.n; ++j) {
            const double d = A(bk.perm[i], bk.perm[j]) - LBLt(i, j);
            num += d * d;
        }
    return std::sqrt(num) / fro_norm(A);
}

struct Inertia {
    int n_pos = 0;
    int n_neg = 0;
    int n_zero = 0;
};

// Exact Sylvester inertia (n_+, n_-, n_0) from the 1x1 / 2x2 pivots: inertia(A) =
// inertia(B) by Sylvester's law. |pivot| <= tol counts as zero.
inline Inertia bunch_kaufman_inertia(const BunchKaufman& bk, double tol) {
    Inertia in;
    for (const BKBlock& blk : bk.blocks) {
        if (blk.size == 1) {
            if (blk.e00 > tol) ++in.n_pos;
            else if (blk.e00 < -tol) ++in.n_neg;
            else ++in.n_zero;
        } else {
            const double tr = blk.e00 + blk.e11;
            const double disc = std::sqrt((blk.e00 - blk.e11) * (blk.e00 - blk.e11) + 4.0 * blk.e01 * blk.e01);
            const double l_large = 0.5 * (tr + ((tr >= 0.0) ? disc : -disc));
            const double det = blk.e00 * blk.e11 - blk.e01 * blk.e01;
            const double l_small = (l_large != 0.0) ? (det / l_large) : 0.0;
            for (double lam : {l_large, l_small}) {
                if (lam > tol) ++in.n_pos;
                else if (lam < -tol) ++in.n_neg;
                else ++in.n_zero;
            }
        }
    }
    return in;
}

// Exact A x = b through P A P^T = L B L^T. Returns false on a singular pivot.
inline bool bunch_kaufman_solve(const BunchKaufman& bk, const std::vector<double>& b, std::vector<double>& x) {
    const std::size_t n = bk.n;
    std::vector<double> y(n);
    for (std::size_t i = 0; i < n; ++i) y[i] = b[bk.perm[i]];
    for (std::size_t i = 0; i < n; ++i) {
        const double* Li = bk.L.row(i);
        double s = y[i];
        for (std::size_t j = 0; j < i; ++j) s -= Li[j] * y[j];
        y[i] = s;
    }
    std::vector<double> w(n, 0.0);
    for (std::size_t bi = 0; bi < bk.blocks.size(); ++bi) {
        const BKBlock& blk = bk.blocks[bi];
        const std::size_t k = bk.offset[bi];
        if (blk.size == 1) {
            if (!(std::abs(blk.e00) > 1e-300)) return false;
            w[k] = y[k] / blk.e00;
        } else {
            const double det = blk.e00 * blk.e11 - blk.e01 * blk.e01;
            if (!(std::abs(det) > 1e-300)) return false;
            const double inv_det = 1.0 / det;
            w[k] = (blk.e11 * y[k] - blk.e01 * y[k + 1]) * inv_det;
            w[k + 1] = (-blk.e01 * y[k] + blk.e00 * y[k + 1]) * inv_det;
        }
    }
    for (std::size_t i = n; i-- > 0;) {
        double s = w[i];
        for (std::size_t j = i + 1; j < n; ++j) s -= bk.L(j, i) * w[j];
        w[i] = s;
    }
    x.assign(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) x[bk.perm[i]] = w[i];
    return true;
}

// Naive symmetric LDL^T with 1x1 diagonal pivoting only (control): crashes on zero
// diagonals and explodes with ~1/eps growth on eps-perturbed saddle blocks.
struct NaiveLdlt {
    bool zero_pivot_crash = false;
    bool ok = false;
    double growth = 0.0;
    std::vector<double> x;
};

inline NaiveLdlt naive_1x1_ldlt_solve(const Mat& A, const std::vector<double>& b_in) {
    NaiveLdlt res;
    const std::size_t n = A.rows;
    Mat M = A;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i + 1; j < n; ++j) {
            const double avg = 0.5 * (M(i, j) + M(j, i));
            M(i, j) = avg;
            M(j, i) = avg;
        }
    Mat L = mat_identity(n);
    std::vector<double> D(n, 0.0);
    std::vector<double> b = b_in;
    double a_max = 0.0;
    for (double v : A.a) a_max = std::max(a_max, std::abs(v));
    double max_entry = a_max;
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t best_i = k;
        double best_d = std::abs(M(k, k));
        for (std::size_t i = k + 1; i < n; ++i) {
            if (std::abs(M(i, i)) > best_d) {
                best_d = std::abs(M(i, i));
                best_i = i;
            }
        }
        if (best_d == 0.0) {
            res.zero_pivot_crash = true;
            res.growth = kInf;
            return res;
        }
        if (best_i != k) {
            std::swap_ranges(M.row(k), M.row(k) + n, M.row(best_i));
            for (std::size_t r = 0; r < n; ++r) std::swap(M(r, k), M(r, best_i));
            std::swap(b[k], b[best_i]);
            for (std::size_t j = 0; j < k; ++j) std::swap(L(k, j), L(best_i, j));
        }
        const double d = M(k, k);
        D[k] = d;
        const double inv_d = 1.0 / d;
        for (std::size_t i = k + 1; i < n; ++i) L(i, k) = M(i, k) * inv_d;
        for (std::size_t i = k + 1; i < n; ++i) {
            const double lik = L(i, k);
            for (std::size_t j = i; j < n; ++j) {
                const double val = M(i, j) - lik * M(j, k);
                M(i, j) = val;
                M(j, i) = val;
                max_entry = std::max(max_entry, std::abs(val));
            }
        }
    }
    std::vector<double> y = b;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < i; ++j) y[i] -= L(i, j) * y[j];
    std::vector<double> w(n);
    for (std::size_t i = 0; i < n; ++i) w[i] = y[i] / D[i];
    for (std::size_t i = n; i-- > 0;)
        for (std::size_t j = i + 1; j < n; ++j) w[i] -= L(j, i) * w[j];
    res.x = w;
    res.ok = true;
    res.growth = max_entry / std::max(a_max, 1e-300);
    return res;
}

// ============================================================================
// 3. PILLAR 3 — Ruiz / Knight-Ruiz matrix equilibration + EXL3 lattice quantization
// ============================================================================

enum class EquilNorm { L2, LInf };

struct Equilibration {
    bool ok = false;
    Mat B;                        // D_r A D_c
    std::vector<double> dr, dc;   // positive diagonal scales (B = diag(dr) A diag(dc))
    int sweeps = 0;
    double err = kInf;            // max |row_norm/tau_r - 1|, |col_norm/tau_c - 1|
    bool converged = false;
    bool zero_row = false;
    bool zero_col = false;
    bool clamped = false;
    bool all_finite = false;
    bool is_sym = false;
    double scale_ratio = 0.0;
};

inline bool detect_symmetric(const Mat& A, double rel = 1e-13) {
    if (A.rows != A.cols) return false;
    for (std::size_t i = 0; i < A.rows; ++i)
        for (std::size_t j = i + 1; j < A.cols; ++j)
            if (std::abs(A(i, j) - A(j, i)) > rel * std::max(1.0, std::abs(A(i, j)))) return false;
    return true;
}

// Knight-Ruiz (2013) Algorithm 1 Newton-CG step on the symmetric matrix B in rescaled
// coordinates: with P = B o B, r = P 1, solve (diag(r) + P) delta = 1 - r by matrix-free
// diagonal-preconditioned CG, then d = sqrt(1 + step * delta) with a backtracking line
// search that keeps ||1 - (d o) P (d o)||_inf decreasing.
inline bool kr_sym_l2_newton_step(const Mat& B, std::vector<double>& d_step, int max_cg = 14) {
    const std::size_t n = B.rows;
    Mat P(n, n);
    std::vector<double> r(n, 0.0), rhs(n, 0.0), inv_diag(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) P(i, j) = B(i, j) * B(i, j);
        for (std::size_t j = 0; j < n; ++j) r[i] += P(i, j);
        rhs[i] = 1.0 - r[i];
        inv_diag[i] = 1.0 / std::max(1e-30, r[i] + P(i, i));
    }
    double cur_err = 0.0;
    for (double v : rhs) cur_err = std::max(cur_err, std::abs(v));
    d_step.assign(n, 1.0);
    if (cur_err < 1e-15) return true;
    auto apply_h = [&](const std::vector<double>& v) {
        std::vector<double> out(n, 0.0);
        for (std::size_t k = 0; k < n; ++k) {
            const double* Pk = P.row(k);
            const double vk = v[k];
            for (std::size_t j = 0; j < n; ++j) out[j] += Pk[j] * vk;
        }
        for (std::size_t i = 0; i < n; ++i) out[i] += r[i] * v[i];
        return out;
    };
    std::vector<double> delta(n, 0.0), rcg = rhs, z(n, 0.0), p(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        z[i] = inv_diag[i] * rcg[i];
        p[i] = z[i];
    }
    double rz = 0.0;
    for (std::size_t i = 0; i < n; ++i) rz += rcg[i] * z[i];
    const double b_norm = vec_norm2(rhs);
    for (int it = 0; it < max_cg; ++it) {
        const std::vector<double> Ap = apply_h(p);
        double pAp = 0.0;
        for (std::size_t i = 0; i < n; ++i) pAp += p[i] * Ap[i];
        if (!(pAp > 1e-30)) break;
        const double alpha = rz / pAp;
        for (std::size_t i = 0; i < n; ++i) {
            delta[i] += alpha * p[i];
            rcg[i] -= alpha * Ap[i];
        }
        if (vec_norm2(rcg) <= 1e-6 * b_norm) break;
        double rz_new = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            z[i] = inv_diag[i] * rcg[i];
            rz_new += rcg[i] * z[i];
        }
        const double beta = rz_new / rz;
        for (std::size_t i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
        rz = rz_new;
    }
    double step = 1.0;
    for (int tr = 0; tr < 14; ++tr) {
        std::vector<double> x(n);
        double min_x = kInf;
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = 1.0 + step * delta[i];
            min_x = std::min(min_x, x[i]);
        }
        if (min_x > 1e-12) {
            std::vector<double> Px(n, 0.0);
            for (std::size_t k = 0; k < n; ++k) {
                const double* Pk = P.row(k);
                const double xk = x[k];
                for (std::size_t j = 0; j < n; ++j) Px[j] += Pk[j] * xk;
            }
            double err_c = 0.0;
            for (std::size_t i = 0; i < n; ++i) err_c = std::max(err_c, std::abs(1.0 - x[i] * Px[i]));
            if (err_c < cur_err) {
                for (std::size_t i = 0; i < n; ++i) d_step[i] = std::sqrt(x[i]);
                return true;
            }
        }
        step *= 0.5;
    }
    for (std::size_t i = 0; i < n; ++i) d_step[i] = 1.0 / std::sqrt(std::max(1e-30, std::sqrt(r[i])));
    return false;
}

// Ruiz (2001) L_inf / Knight-Ruiz (2013) L_2 equilibration B = D_r A D_c, O(nnz) per sweep.
//   sym & L2  : strictly symmetry-preserving (D_r == D_c): 3 Ruiz warm-up sweeps, then
//               Newton-CG steps to max_i | ||row_i(B)||_2 - 1 | < tol.
//   otherwise : alternating Gauss-Seidel row-then-column sweeps (L_2 = Sinkhorn on A o A).
// Square matrices target unit row AND column norms (tau = 1); rectangular m x n L_2 uses
// the RMS-consistent targets tau_r = (n/m)^{1/4}, tau_c = (m/n)^{1/4}.
// Fail-closed: zero row/col detection, scale-ratio clamp [1/clamp_max, clamp_max], finite check.
inline Equilibration ruiz_knight_equilibrate(const Mat& A, EquilNorm norm, int max_sweeps = 25, double tol = 1e-12,
                                             double clamp_max = 1e12, bool enable_clamp = true) {
    Equilibration res;
    const std::size_t m = A.rows;
    const std::size_t n = A.cols;
    res.is_sym = detect_symmetric(A);
    res.B = A;
    res.dr.assign(m, 1.0);
    res.dc.assign(n, 1.0);
    const bool is_l2 = (norm == EquilNorm::L2);
    const double tau_r = (!is_l2 || m == n) ? 1.0 : std::pow(static_cast<double>(n) / static_cast<double>(m), 0.25);
    const double tau_c = (!is_l2 || m == n) ? 1.0 : std::pow(static_cast<double>(m) / static_cast<double>(n), 0.25);
    auto row_norm = [&](std::size_t i) {
        double s = 0.0;
        const double* Bi = res.B.row(i);
        if (!is_l2) {
            for (std::size_t j = 0; j < n; ++j) s = std::max(s, std::abs(Bi[j]));
            return s;
        }
        for (std::size_t j = 0; j < n; ++j) s += Bi[j] * Bi[j];
        return std::sqrt(s);
    };
    auto col_norm = [&](std::size_t j) {
        double s = 0.0;
        if (!is_l2) {
            for (std::size_t i = 0; i < m; ++i) s = std::max(s, std::abs(res.B(i, j)));
            return s;
        }
        for (std::size_t i = 0; i < m; ++i) s += res.B(i, j) * res.B(i, j);
        return std::sqrt(s);
    };
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (A(i, j) == 0.0) {
                bool all = true;
                for (std::size_t jj = 0; jj < n && all; ++jj)
                    if (A(i, jj) != 0.0) all = false;
                if (all) res.zero_row = true;
            }
    for (std::size_t j = 0; j < n; ++j) {
        bool all = true;
        for (std::size_t i = 0; i < m && all; ++i)
            if (A(i, j) != 0.0) all = false;
        if (all) res.zero_col = true;
    }
    if (res.zero_row || res.zero_col) {
        res.all_finite = mat_is_finite(res.B);
        res.ok = true;
        return res;
    }
    if (res.is_sym && is_l2) {
        std::vector<double> d(n, 1.0);
        for (int k = 1; k <= max_sweeps; ++k) {
            res.sweeps = k;
            std::vector<double> s_step(n, 1.0);
            if (k <= 3) {
                for (std::size_t i = 0; i < n; ++i) s_step[i] = 1.0 / row_norm(i);
            } else {
                kr_sym_l2_newton_step(res.B, s_step);
            }
            for (std::size_t i = 0; i < n; ++i) {
                const double dn = d[i] * s_step[i];
                if (enable_clamp && (dn > clamp_max || dn < 1.0 / clamp_max)) {
                    res.clamped = true;
                    break;
                }
                d[i] = dn;
            }
            if (res.clamped) break;
            for (std::size_t i = 0; i < n; ++i) {
                double* Bi = res.B.row(i);
                const double si = s_step[i];
                for (std::size_t j = 0; j < n; ++j) Bi[j] *= si * s_step[j];
            }
            double err = 0.0;
            for (std::size_t i = 0; i < n; ++i) err = std::max(err, std::abs(row_norm(i) - 1.0));
            res.err = err;
            if (err < tol) break;
        }
        res.dr = d;
        res.dc = d;
    } else if (res.is_sym && !is_l2) {
        for (int k = 1; k <= max_sweeps; ++k) {
            res.sweeps = k;
            double err = 0.0;
            for (std::size_t i = 0; i < n; ++i) err = std::max(err, std::abs(row_norm(i) - 1.0));
            if (err < tol) {
                res.sweeps = k - 1;
                break;
            }
            std::vector<double> sr(n);
            for (std::size_t i = 0; i < n; ++i) sr[i] = 1.0 / std::sqrt(row_norm(i));  // symmetric Ruiz: geometric mean
            for (std::size_t i = 0; i < n; ++i)
                if (enable_clamp && (res.dr[i] * sr[i] > clamp_max || res.dr[i] * sr[i] < 1.0 / clamp_max)) res.clamped = true;
            if (res.clamped) break;
            for (std::size_t i = 0; i < n; ++i) res.dr[i] *= sr[i];
            res.dc = res.dr;
            for (std::size_t i = 0; i < n; ++i) {
                double* Bi = res.B.row(i);
                const double si = sr[i];
                for (std::size_t j = 0; j < n; ++j) Bi[j] *= si * sr[j];
            }
        }
        double err = 0.0;
        for (std::size_t i = 0; i < n; ++i) err = std::max(err, std::abs(row_norm(i) - 1.0));
        res.err = err;
    } else {
        for (int k = 1; k <= max_sweeps; ++k) {
            res.sweeps = k;
            std::vector<double> sr(m), sc(n);
            for (std::size_t i = 0; i < m; ++i) sr[i] = tau_r / row_norm(i);
            if (enable_clamp)
                for (std::size_t i = 0; i < m; ++i)
                    if (res.dr[i] * sr[i] > clamp_max || res.dr[i] * sr[i] < 1.0 / clamp_max) res.clamped = true;
            if (res.clamped) break;
            for (std::size_t i = 0; i < m; ++i) {
                res.dr[i] *= sr[i];
                double* Bi = res.B.row(i);
                const double f = sr[i];
                for (std::size_t j = 0; j < n; ++j) Bi[j] *= f;
            }
            for (std::size_t j = 0; j < n; ++j) sc[j] = tau_c / col_norm(j);
            if (enable_clamp)
                for (std::size_t j = 0; j < n; ++j)
                    if (res.dc[j] * sc[j] > clamp_max || res.dc[j] * sc[j] < 1.0 / clamp_max) res.clamped = true;
            if (res.clamped) break;
            for (std::size_t j = 0; j < n; ++j) {
                res.dc[j] *= sc[j];
                const double f = sc[j];
                for (std::size_t i = 0; i < m; ++i) res.B(i, j) *= f;
            }
            double err = 0.0;
            for (std::size_t i = 0; i < m; ++i) err = std::max(err, std::abs(row_norm(i) / tau_r - 1.0));
            for (std::size_t j = 0; j < n; ++j) err = std::max(err, std::abs(col_norm(j) / tau_c - 1.0));
            res.err = err;
            if (err < tol) break;
        }
    }
    res.all_finite = mat_is_finite(res.B);
    for (double v : res.dr) res.all_finite = res.all_finite && std::isfinite(v);
    for (double v : res.dc) res.all_finite = res.all_finite && std::isfinite(v);
    double dmax = 0.0;
    double dmin = kInf;
    for (double v : res.dr) {
        dmax = std::max(dmax, v);
        dmin = std::min(dmin, v);
    }
    for (double v : res.dc) {
        dmax = std::max(dmax, v);
        dmin = std::min(dmin, v);
    }
    res.scale_ratio = (dmin > 0.0) ? (dmax / dmin) : kInf;
    res.converged = (!res.zero_row && !res.zero_col && !res.clamped && res.err < tol && res.all_finite);
    res.ok = true;
    return res;
}

// Normalized Fast Walsh-Hadamard Transform in place (len must be a power of two; self-inverse).
inline void fwht_inplace(double* v, std::size_t len) {
    for (std::size_t h = 1; h < len; h <<= 1) {
        for (std::size_t i = 0; i < len; i += h << 1) {
            for (std::size_t j = i; j < i + h; ++j) {
                const double u = v[j];
                const double w = v[j + h];
                v[j] = u + w;
                v[j + h] = u - w;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(len));
    for (std::size_t i = 0; i < len; ++i) v[i] *= inv;
}

// Mid-riser uniform lattice quantizer: floor(x / step) + 0.5 clipped to +/- half_levels.
inline double lattice_quantize_scalar(double x, double step, double half_levels) {
    double q = std::floor(x / step) + 0.5;
    q = std::max(-half_levels, std::min(half_levels, q));
    return q * step;
}

// MSE-optimal per-tile lattice step (coarse grid over [0.15, 4.0] x rms followed by a
// golden-section refinement) — the calibrated-scale analogue of Max (1960) 0.586 * rms.
inline double optimal_lattice_step(const Mat& B, int bits) {
    const double half = static_cast<double>((1 << bits) / 2) - 0.5;
    double ss = 0.0;
    for (double v : B.a) ss += v * v;
    const double rms = std::sqrt(ss / static_cast<double>(B.a.size()));
    if (!(rms > 0.0)) return 1.0;
    auto mse = [&](double step) {
        double s = 0.0;
        for (double v : B.a) {
            const double d = lattice_quantize_scalar(v, step, half) - v;
            s += d * d;
        }
        return s;
    };
    const int G = 77;
    const double span = 3.85;
    double best = rms;
    double best_mse = kInf;
    for (int g = 0; g <= G; ++g) {
        const double ratio = 0.15 + span * static_cast<double>(g) / static_cast<double>(G);
        const double e = mse(ratio * rms);
        if (e < best_mse) {
            best_mse = e;
            best = ratio * rms;
        }
    }
    const double hw = (span / static_cast<double>(G)) * rms;
    double lo = std::max(0.05 * rms, best - hw);
    double hi = best + hw;
    const double gr = 0.5 * (std::sqrt(5.0) - 1.0);
    double c = hi - gr * (hi - lo);
    double d = lo + gr * (hi - lo);
    double fc = mse(c);
    double fd = mse(d);
    for (int it = 0; it < 40; ++it) {
        if (fc < fd) {
            hi = d;
            d = c;
            fd = fc;
            c = hi - gr * (hi - lo);
            fc = mse(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + gr * (hi - lo);
            fd = mse(d);
        }
    }
    return 0.5 * (lo + hi);
}

// EXL3-style 2/3-bit lattice quantization with optional Ruiz-Knight equilibration whose
// D_r^-1 / D_c^-1 are absorbed into free FP16 suh/svh channel scales:
//   B = S_r D_r A D_c S_c -> right WHT (largest power-of-two block dividing n) + left
//   block-16 WHT -> MSE-optimal uniform mid-riser lattice -> inverse WHTs -> A_hat = S_r D_r^-1 Bq D_c^-1 S_c.
struct QuantResult {
    bool ok = false;
    Mat a_hat;
    double rel_mse_weight = 0.0;  // ||A - A_hat||_F^2 / ||A||_F^2
    double step = 0.0;
};

inline QuantResult exl3_lattice_quantize(const Mat& A, const std::vector<double>& dr, const std::vector<double>& dc,
                                         int bits, std::uint64_t seed) {
    QuantResult res;
    const std::size_t m = A.rows;
    const std::size_t n = A.cols;
    // Right-transform block size: largest power of two dividing n (n = 32 -> 32, n = 48 -> 16);
    // left-transform blocks are 16 (m % 16 == 0), mirroring EXL3 suh/svh + Hadamard tiles.
    std::size_t rb = 1;
    while ((n % (rb * 2)) == 0) rb *= 2;
    if (bits < 1 || bits > 8 || rb < 2 || (m % 16) != 0) return res;
    if (!dr.empty() && dr.size() != m) return res;
    if (!dc.empty() && dc.size() != n) return res;
    SplitMix64 rng(seed ^ (static_cast<std::uint64_t>(m) * 31ULL + static_cast<std::uint64_t>(n)));
    std::vector<double> sr(m), sc(n);
    for (std::size_t i = 0; i < m; ++i) sr[i] = rng.sign();
    for (std::size_t j = 0; j < n; ++j) sc[j] = rng.sign();
    Mat B(m, n);
    for (std::size_t i = 0; i < m; ++i) {
        const double dri = dr.empty() ? 1.0 : dr[i];
        for (std::size_t j = 0; j < n; ++j) {
            const double dcj = dc.empty() ? 1.0 : dc[j];
            B(i, j) = sr[i] * dri * A(i, j) * dcj * sc[j];
        }
    }
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t blk = 0; blk < n; blk += rb) fwht_inplace(B.row(i) + blk, rb);
    std::vector<double> col(16, 0.0);
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t blk = 0; blk < m; blk += 16) {
            for (std::size_t r = 0; r < 16; ++r) col[r] = B(blk + r, j);
            fwht_inplace(col.data(), 16);
            for (std::size_t r = 0; r < 16; ++r) B(blk + r, j) = col[r];
        }
    res.step = optimal_lattice_step(B, bits);
    const double half = static_cast<double>((1 << bits) / 2) - 0.5;
    for (double& v : B.a) v = lattice_quantize_scalar(v, res.step, half);
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t blk = 0; blk < m; blk += 16) {
            for (std::size_t r = 0; r < 16; ++r) col[r] = B(blk + r, j);
            fwht_inplace(col.data(), 16);
            for (std::size_t r = 0; r < 16; ++r) B(blk + r, j) = col[r];
        }
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t blk = 0; blk < n; blk += rb) fwht_inplace(B.row(i) + blk, rb);
    res.a_hat = Mat(m, n);
    for (std::size_t i = 0; i < m; ++i) {
        const double dri = dr.empty() ? 1.0 : dr[i];
        for (std::size_t j = 0; j < n; ++j) {
            const double dcj = dc.empty() ? 1.0 : dc[j];
            res.a_hat(i, j) = B(i, j) / (sr[i] * dri * dcj * sc[j]);
        }
    }
    res.rel_mse_weight = fro_diff(A, res.a_hat) / fro_norm(A);
    res.rel_mse_weight *= res.rel_mse_weight;
    res.ok = true;
    return res;
}

// Balanced-frame relative MSE ||D_r (A - A_hat) D_c||_F^2 / ||D_r A D_c||_F^2 (error seen
// by channel-balanced downstream activations; D = identity gives the raw weight MSE).
inline double rel_mse_framed(const Mat& A, const Mat& Ahat, const std::vector<double>& dr, const std::vector<double>& dc) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < A.rows; ++i) {
        const double dri = dr.empty() ? 1.0 : dr[i];
        for (std::size_t j = 0; j < A.cols; ++j) {
            const double dcj = dc.empty() ? 1.0 : dc[j];
            const double d = dri * (A(i, j) - Ahat(i, j)) * dcj;
            const double w = dri * A(i, j) * dcj;
            num += d * d;
            den += w * w;
        }
    }
    return num / std::max(den, 1e-300);
}

// ============================================================================
// 4. PILLAR 4 — Eisenberg-Gale Fisher market equilibrium (zero-burn allocator)
// ============================================================================

struct FisherKkt {
    bool prices_nonneg = true;
    double res_clear = 0.0;    // complementary slackness: sum_i x_ij = c_j whenever p_j > 0 (and <= c_j otherwise)
    double res_budget = 0.0;   // budget exhaustion: sum_j p_j x_ij = B_i
    double res_mbb = 0.0;      // bang-per-buck: u_ij / p_j = alpha_i on every allocated edge
    double res_ef = 0.0;       // budget-weighted envy-freeness: u_i(x_i)/B_i >= u_i(x_k)/B_k
    double res_pareto = 0.0;   // sum_i U_i / alpha_i == sum_j p_j c_j (weighted-sum Pareto certificate)
    double max_kkt = 0.0;
    double min_ef_margin = kInf;
    std::vector<double> u_vals;   // U_i = u_i(x_i)
    std::vector<double> alphas;   // alpha_i = max_j u_ij / p_j
    std::vector<double> util_pct;  // 100 * sum_i x_ij / c_j
    double min_util_pct = 0.0;
    double nsw = 0.0;            // budget-weighted Nash social welfare
    double sw = 0.0;             // sum_i U_i
    double burn_pct = 0.0;       // 100 * max_i (B_i - sum_j p_j x_ij) / B_i (unspent / burned budget)
};

inline FisherKkt eval_fisher_kkt(const Mat& U, const std::vector<double>& budgets, const std::vector<double>& caps,
                                 const Mat& x, const std::vector<double>& p) {
    FisherKkt ev;
    const std::size_t nb = U.rows;
    const std::size_t ng = U.cols;
    ev.u_vals.assign(nb, 0.0);
    ev.alphas.assign(nb, 0.0);
    ev.util_pct.assign(ng, 0.0);
    ev.min_util_pct = kInf;
    for (std::size_t j = 0; j < ng; ++j) {
        if (!(p[j] >= 0.0) || !std::isfinite(p[j])) ev.prices_nonneg = false;
        double s = 0.0;
        for (std::size_t i = 0; i < nb; ++i) s += x(i, j);
        ev.util_pct[j] = 100.0 * s / caps[j];
        if (p[j] > 0.0) {
            ev.res_clear = std::max(ev.res_clear, std::abs(s - caps[j]) / caps[j]);
            ev.min_util_pct = std::min(ev.min_util_pct, ev.util_pct[j]);
        } else {
            ev.res_clear = std::max(ev.res_clear, std::max(0.0, s - caps[j]) / caps[j]);
        }
    }
    for (std::size_t i = 0; i < nb; ++i) {
        double spend = 0.0;
        double u = 0.0;
        double alpha = 0.0;
        for (std::size_t j = 0; j < ng; ++j) {
            spend += p[j] * x(i, j);
            u += U(i, j) * x(i, j);
            alpha = std::max(alpha, U(i, j) / p[j]);
        }
        ev.res_budget = std::max(ev.res_budget, std::abs(spend - budgets[i]) / budgets[i]);
        ev.burn_pct = std::max(ev.burn_pct, 100.0 * std::max(0.0, budgets[i] - spend) / budgets[i]);
        ev.u_vals[i] = u;
        ev.alphas[i] = alpha;
        for (std::size_t j = 0; j < ng; ++j)
            if (x(i, j) > 1e-13 * caps[j]) ev.res_mbb = std::max(ev.res_mbb, std::abs(alpha - U(i, j) / p[j]) / alpha);
    }
    for (std::size_t i = 0; i < nb; ++i) {
        const double own = ev.u_vals[i] / budgets[i];
        for (std::size_t k = 0; k < nb; ++k) {
            double other = 0.0;
            for (std::size_t j = 0; j < ng; ++j) other += U(i, j) * x(k, j);
            other /= budgets[k];
            const double margin = own - other;
            ev.min_ef_margin = std::min(ev.min_ef_margin, margin);
            if (other > own) ev.res_ef = std::max(ev.res_ef, (other - own) / std::max(1e-300, own));
        }
    }
    double wsw = 0.0;
    double btot = 0.0;
    double logsum = 0.0;
    for (std::size_t i = 0; i < nb; ++i) {
        wsw += ev.u_vals[i] / ev.alphas[i];
        ev.sw += ev.u_vals[i];
        btot += budgets[i];
        logsum += budgets[i] * std::log(std::max(1e-300, ev.u_vals[i]));
    }
    double max_possible = 0.0;
    for (std::size_t j = 0; j < ng; ++j) max_possible += p[j] * caps[j];
    ev.res_pareto = std::abs(wsw - max_possible) / std::max(1e-300, max_possible);
    ev.nsw = std::exp(logsum / btot);
    ev.max_kkt = std::max(std::max(ev.res_clear, ev.res_budget), std::max(ev.res_mbb, std::max(ev.res_ef, ev.res_pareto)));
    return ev;
}

struct FisherSolution {
    bool ok = false;
    Mat x;                     // x_ij >= 0, allocation of good j to agent i
    std::vector<double> p;     // prices p_j >= 0
    Mat y;                     // money spent y_ij = p_j x_ij
    FisherKkt ev;
    int pr_iters = 0;
    bool polished = false;
};

// Active-set connected-component price solver + RAS/Sinkhorn flow balancing on the MBB
// bipartite graph E* = {(i, j) : u_ij / p_j >= alpha_i (1 - eps)}: exact price ratios
// inside each component, component scalar from budget = supply value, then Sinkhorn.
inline bool fisher_active_set_polish(const Mat& U, const std::vector<double>& budgets, const std::vector<double>& caps,
                                     const Mat& y_init, const std::vector<double>& p_init, Mat& x_out,
                                     std::vector<double>& p_out, Mat& y_out, FisherKkt& ev_out) {
    const std::size_t nb = U.rows;
    const std::size_t ng = U.cols;
    bool have_best = false;
    const double eps_list[5] = {1e-4, 1e-5, 1e-6, 1e-3, 1e-7};
    for (double eps_act : eps_list) {
        std::vector<std::vector<std::size_t>> adj_i(nb), adj_j(ng);
        for (std::size_t i = 0; i < nb; ++i) {
            double alpha = 0.0;
            for (std::size_t j = 0; j < ng; ++j) alpha = std::max(alpha, U(i, j) / p_init[j]);
            for (std::size_t j = 0; j < ng; ++j) {
                if (U(i, j) / p_init[j] >= alpha * (1.0 - eps_act)) {
                    adj_i[i].push_back(j);
                    adj_j[j].push_back(i);
                }
            }
        }
        bool degenerate = false;
        for (std::size_t i = 0; i < nb; ++i)
            if (adj_i[i].empty()) degenerate = true;
        for (std::size_t j = 0; j < ng; ++j)
            if (adj_j[j].empty()) degenerate = true;
        if (degenerate) continue;

        std::vector<double> p_new(ng, 0.0);
        std::vector<char> vis_i(nb, 0), vis_j(ng, 0);
        bool ok_comp = true;
        for (std::size_t j0 = 0; j0 < ng && ok_comp; ++j0) {
            if (vis_j[j0]) continue;
            std::vector<std::size_t> comp_i, comp_j;
            std::vector<double> rel_p(ng, 0.0);
            std::vector<char> has_rel(ng, 0);
            comp_j.push_back(j0);
            vis_j[j0] = 1;
            rel_p[j0] = 1.0;
            has_rel[j0] = 1;
            std::vector<std::pair<int, std::size_t>> queue;
            queue.push_back({1, j0});
            for (std::size_t head = 0; head < queue.size() && ok_comp; ++head) {
                const int kind = queue[head].first;
                const std::size_t u = queue[head].second;
                if (kind == 1) {
                    for (std::size_t i : adj_j[u]) {
                        if (!vis_i[i]) {
                            vis_i[i] = 1;
                            comp_i.push_back(i);
                            queue.push_back({0, i});
                        }
                    }
                } else {
                    std::size_t ref_j = ng;
                    for (std::size_t j : adj_i[u])
                        if (has_rel[j]) {
                            ref_j = j;
                            break;
                        }
                    if (ref_j == ng) {
                        ok_comp = false;
                        break;
                    }
                    for (std::size_t j : adj_i[u]) {
                        if (!has_rel[j]) {
                            vis_j[j] = 1;
                            comp_j.push_back(j);
                            rel_p[j] = rel_p[ref_j] * (U(u, j) / U(u, ref_j));
                            has_rel[j] = 1;
                            queue.push_back({1, j});
                        }
                    }
                }
            }
            if (!ok_comp || comp_i.empty()) {
                ok_comp = false;
                break;
            }
            double b_comp = 0.0;
            for (std::size_t i : comp_i) b_comp += budgets[i];
            double denom = 0.0;
            for (std::size_t j : comp_j) denom += caps[j] * rel_p[j];
            if (!(denom > 0.0)) {
                ok_comp = false;
                break;
            }
            const double p_base = b_comp / denom;
            for (std::size_t j : comp_j) p_new[j] = p_base * rel_p[j];
        }
        if (!ok_comp) continue;
        for (std::size_t j = 0; j < ng; ++j)
            if (!(p_new[j] > 0.0)) ok_comp = false;
        if (!ok_comp) continue;

        Mat y(nb, ng, 0.0);
        for (std::size_t i = 0; i < nb; ++i)
            for (std::size_t j : adj_i[i]) y(i, j) = std::max(y_init(i, j), 1e-6 * budgets[i] / static_cast<double>(adj_i[i].size()));
        std::vector<double> col_targets(ng, 0.0);
        for (std::size_t j = 0; j < ng; ++j) col_targets[j] = caps[j] * p_new[j];
        for (int it = 0; it < 600 && ok_comp; ++it) {
            double max_r = 0.0;
            for (std::size_t i = 0; i < nb && ok_comp; ++i) {
                double s = 0.0;
                for (std::size_t j : adj_i[i]) s += y(i, j);
                if (!(s > 0.0)) {
                    ok_comp = false;
                    break;
                }
                const double fac = budgets[i] / s;
                max_r = std::max(max_r, std::abs(fac - 1.0));
                for (std::size_t j : adj_i[i]) y(i, j) *= fac;
            }
            if (!ok_comp) break;
            double max_c = 0.0;
            for (std::size_t j = 0; j < ng && ok_comp; ++j) {
                double s = 0.0;
                for (std::size_t i : adj_j[j]) s += y(i, j);
                if (!(s > 0.0)) {
                    ok_comp = false;
                    break;
                }
                const double fac = col_targets[j] / s;
                max_c = std::max(max_c, std::abs(fac - 1.0));
                for (std::size_t i : adj_j[j]) y(i, j) *= fac;
            }
            if (!ok_comp) break;
            if (std::max(max_r, max_c) < 1e-15) break;
        }
        if (!ok_comp) continue;
        Mat x_new(nb, ng, 0.0);
        for (std::size_t i = 0; i < nb; ++i)
            for (std::size_t j : adj_i[i]) x_new(i, j) = y(i, j) / p_new[j];
        const FisherKkt ev = eval_fisher_kkt(U, budgets, caps, x_new, p_new);
        if (!have_best || ev.max_kkt < ev_out.max_kkt) {
            have_best = true;
            x_out = x_new;
            p_out = p_new;
            y_out = y;
            ev_out = ev;
        }
        if (ev.max_kkt < 1e-14) break;
    }
    return have_best;
}

// Exact Eisenberg-Gale Fisher market equilibrium
//   max_{x >= 0} sum_i B_i log(sum_j u_ij x_ij)   s.t.  sum_i x_ij <= c_j
// Stage 1: proportional response (exact mirror descent on the Shmyrev dual in money
//          coordinates y_ij): p_j = sum_i y_ij / c_j, x_ij = y_ij / p_j,
//          y_ij <- B_i * u_ij x_ij / u_i(x_i).
// Stage 2: active-set connected-component price polish + RAS flow balancing to ~1e-15.
// Requires u_ij > 0, B_i > 0, c_j > 0.
inline FisherSolution solve_eisenberg_gale(const Mat& U, const std::vector<double>& budgets, const std::vector<double>& caps,
                                           int max_pr_iters = 8000) {
    FisherSolution sol;
    const std::size_t nb = U.rows;
    const std::size_t ng = U.cols;
    if (budgets.size() != nb || caps.size() != ng || nb == 0 || ng == 0) return sol;
    for (std::size_t i = 0; i < nb; ++i)
        if (!(budgets[i] > 0.0)) return sol;
    for (std::size_t j = 0; j < ng; ++j)
        if (!(caps[j] > 0.0)) return sol;
    for (double v : U.a)
        if (!(v > 0.0)) return sol;
    Mat y(nb, ng);
    for (std::size_t i = 0; i < nb; ++i)
        for (std::size_t j = 0; j < ng; ++j) y(i, j) = budgets[i] / static_cast<double>(ng);
    std::vector<double> p(ng, 0.0);
    Mat x(nb, ng, 0.0);
    double max_budget = 0.0;
    for (double b : budgets) max_budget = std::max(max_budget, b);
    for (int it = 1; it <= max_pr_iters; ++it) {
        sol.pr_iters = it;
        for (std::size_t j = 0; j < ng; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < nb; ++i) s += y(i, j);
            p[j] = s / caps[j];
        }
        double max_dy = 0.0;
        for (std::size_t i = 0; i < nb; ++i) {
            double u_tot = 0.0;
            for (std::size_t j = 0; j < ng; ++j) {
                x(i, j) = y(i, j) / p[j];
                u_tot += U(i, j) * x(i, j);
            }
            const double inv_u = budgets[i] / u_tot;
            for (std::size_t j = 0; j < ng; ++j) {
                const double y_new = U(i, j) * x(i, j) * inv_u;
                max_dy = std::max(max_dy, std::abs(y_new - y(i, j)));
                y(i, j) = y_new;
            }
        }
        if (it % 50 == 0 && max_dy < 1e-13 * max_budget) break;
    }
    for (std::size_t j = 0; j < ng; ++j) {
        double s = 0.0;
        for (std::size_t i = 0; i < nb; ++i) s += y(i, j);
        p[j] = s / caps[j];
    }
    for (std::size_t i = 0; i < nb; ++i)
        for (std::size_t j = 0; j < ng; ++j) x(i, j) = y(i, j) / p[j];
    sol.x = x;
    sol.p = p;
    sol.y = y;
    sol.ev = eval_fisher_kkt(U, budgets, caps, x, p);
    sol.ok = true;
    if (sol.ev.max_kkt > 1e-13) {
        Mat xp, yp;
        std::vector<double> pp;
        FisherKkt evp;
        if (fisher_active_set_polish(U, budgets, caps, y, p, xp, pp, yp, evp) && evp.max_kkt < sol.ev.max_kkt) {
            sol.x = xp;
            sol.p = pp;
            sol.y = yp;
            sol.ev = evp;
            sol.polished = true;
        }
    }
    return sol;
}

// Divisible-goods VCG (Clarke pivot) control on the same market: every good goes to its
// highest-value agent, who pays the second-highest value (Green-Laffont budget burn).
struct VcgResult {
    double w_so = 0.0;
    double total_tax = 0.0;
    double burn_pct = 0.0;
    double net_welfare_after_burn = 0.0;
    int starved_agents = 0;
    std::vector<double> u_vals;
};

inline VcgResult eval_divisible_vcg(const Mat& U, const std::vector<double>& caps) {
    VcgResult vcg;
    const std::size_t nb = U.rows;
    const std::size_t ng = U.cols;
    vcg.u_vals.assign(nb, 0.0);
    std::vector<double> taxes(nb, 0.0);
    for (std::size_t j = 0; j < ng; ++j) {
        std::size_t winner = 0;
        double top = -kInf;
        double sec = -kInf;
        for (std::size_t i = 0; i < nb; ++i) {
            const double v = U(i, j);
            if (v > top) {
                sec = top;
                top = v;
                winner = i;
            } else if (v > sec) {
                sec = v;
            }
        }
        vcg.w_so += top * caps[j];
        vcg.u_vals[winner] += top * caps[j];
        taxes[winner] += sec * caps[j];
    }
    for (double t : taxes) vcg.total_tax += t;
    vcg.burn_pct = 100.0 * vcg.total_tax / std::max(1e-300, vcg.w_so);
    vcg.net_welfare_after_burn = vcg.w_so - vcg.total_tax;
    for (double u : vcg.u_vals)
        if (u == 0.0) ++vcg.starved_agents;
    return vcg;
}

// Naive budget-proportional equal-split allocation (comparator).
struct EqualSplit {
    Mat x;
    std::vector<double> u_vals;
    double nsw = 0.0;
    double sw = 0.0;
};

inline EqualSplit eval_equal_split(const Mat& U, const std::vector<double>& budgets, const std::vector<double>& caps) {
    EqualSplit eq;
    const std::size_t nb = U.rows;
    const std::size_t ng = U.cols;
    double btot = 0.0;
    for (double b : budgets) btot += b;
    eq.x = Mat(nb, ng, 0.0);
    eq.u_vals.assign(nb, 0.0);
    double logsum = 0.0;
    for (std::size_t i = 0; i < nb; ++i) {
        for (std::size_t j = 0; j < ng; ++j) {
            eq.x(i, j) = caps[j] * (budgets[i] / btot);
            eq.u_vals[i] += U(i, j) * eq.x(i, j);
        }
        eq.sw += eq.u_vals[i];
        logsum += budgets[i] * std::log(std::max(1e-300, eq.u_vals[i]));
    }
    eq.nsw = std::exp(logsum / btot);
    return eq;
}

}  // namespace w152c
}  // namespace nemochonk
}  // namespace hf
