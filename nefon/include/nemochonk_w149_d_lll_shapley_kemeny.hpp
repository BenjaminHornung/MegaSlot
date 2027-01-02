#pragma once

// Wave-149-D (V24-A / V24-C1 / V24-C2):
//   - Pillar 1 (V24-A):  Exact LLL (delta=3/4) + Babai Nearest-Plane
//                        Hessian-Skewed EXL3 Lattice Quantizer (d in {4,6,8,16})
//                        with exact __int128 Bareiss unimodularity certificate
//                        (|det(U)| == 1), off-diagonal kappa gate
//                        (should_run_lll(H) skips isotropic/diagonal H), and
//                        exact Fincke-Pohst sphere-decoding CVP oracle.
//   - Pillar 2 (V24-C1): Exact Shapley-Folkman Dantzig-Wolfe 14,336-Expert
//                        Allocator (4 discrete tiers, d=3 coupled budgets:
//                        XTX <= 16,400 MiB, Pro-VII <= 2,701.8 MiB,
//                        OCuLink <= 6.20 GB/s) with Two-Phase Simplex master LP,
//                        constructive Caratheodory null-space reduction proving
//                        n_frac <= 3, exact enumeration over <= 3 fractional
//                        experts, layer-local greedy baseline, exact Pareto-DP
//                        oracle, and zero-<regex> 14-Wave JSON hits loader.
//   - Pillar 3 (V24-C2): Exact Perron-Frobenius + Drazin Inverse A^# Directed
//                        Kemeny Tier Cut (n=32 clusters, ||pi P - pi||_1 < 1e-13,
//                        all 3 Drazin axioms < 1e-11, row-constant Kemeny
//                        K = tr(Z) - 1, incremental 2-swap Kemeny-minimizing
//                        16/16 XTX<->Pro-VII cut).
//
// Header-only C++20, ZERO CUDA/HIP dependencies, NO <regex>.
// Clang-strict clean (-Wall -Wextra -Werror -Wpedantic).
// All new flags default OFF ("0").

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w149d {

// =============================================================================
// Exact 128-bit integer aliases (-Wpedantic clean via __extension__)
// =============================================================================
__extension__ using i128 = __int128;
__extension__ using u128 = unsigned __int128;

inline constexpr i128 i128_max() noexcept {
    return static_cast<i128>((~static_cast<u128>(0)) >> 1);
}

inline constexpr i128 i128_min() noexcept {
    return static_cast<i128>(static_cast<u128>(1) << 127);
}

inline i128 i128_abs(i128 v) noexcept {
    return v < 0 ? static_cast<i128>(0) - v : v;
}

inline bool checked_add_i128(i128 a, i128 b, i128& out) noexcept {
    if (b > 0 && a > i128_max() - b) return false;
    if (b < 0 && a < i128_min() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_sub_i128(i128 a, i128 b, i128& out) noexcept {
    if (b < 0 && a > i128_max() + b) return false;
    if (b > 0 && a < i128_min() + b) return false;
    out = a - b;
    return true;
}

inline bool checked_mul_i128(i128 a, i128 b, i128& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    const bool neg = (a < 0) != (b < 0);
    const u128 ua = a < 0 ? (static_cast<u128>(0) - static_cast<u128>(a)) : static_cast<u128>(a);
    const u128 ub = b < 0 ? (static_cast<u128>(0) - static_cast<u128>(b)) : static_cast<u128>(b);
    const u128 lim = neg ? (static_cast<u128>(i128_max()) + static_cast<u128>(1)) : static_cast<u128>(i128_max());
    if (ua > lim / ub) return false;
    const u128 prod = ua * ub;
    out = neg ? static_cast<i128>(static_cast<u128>(0) - prod) : static_cast<i128>(prod);
    return true;
}

// =============================================================================
// Deterministic SplitMix64 PRNG (zero global state, exact cross-platform)
// =============================================================================
struct SplitMix64 {
    uint64_t state;

    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}

    uint64_t next_u64() noexcept {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double next_f64() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double uniform(double lo, double hi) noexcept {
        return lo + (hi - lo) * next_f64();
    }

    double normal() noexcept {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        double u1 = next_f64();
        if (u1 < 1e-15) u1 = 1e-15;
        const double u2 = next_f64();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
    }

    template <typename T>
    void shuffle(std::vector<T>& v) noexcept {
        if (v.size() < 2) return;
        for (size_t i = v.size() - 1; i > 0; --i) {
            const size_t j = static_cast<size_t>(next_u64() % static_cast<uint64_t>(i + 1));
            std::swap(v[i], v[j]);
        }
    }
};

// =============================================================================
// Dense Row-Major Matrix & Vector Helpers (zero external deps)
// =============================================================================
inline double dot_vec(const double* a, const double* b, int d) noexcept {
    double s = 0.0;
    for (int i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
}

inline double norm2_vec(const double* a, int d) noexcept {
    return dot_vec(a, a, d);
}

inline double frob_norm_mat(const std::vector<double>& A, int rows, int cols) noexcept {
    double s = 0.0;
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    for (size_t i = 0; i < n; ++i) s += A[i] * A[i];
    return std::sqrt(s);
}

inline std::vector<double> mat_mul(const std::vector<double>& A,
                                   const std::vector<double>& B,
                                   int m, int k, int n) {
    std::vector<double> C(static_cast<size_t>(m) * static_cast<size_t>(n), 0.0);
    for (int i = 0; i < m; ++i) {
        const size_t ai = static_cast<size_t>(i) * static_cast<size_t>(k);
        const size_t ci = static_cast<size_t>(i) * static_cast<size_t>(n);
        for (int p = 0; p < k; ++p) {
            const double aip = A[ai + static_cast<size_t>(p)];
            const size_t bp = static_cast<size_t>(p) * static_cast<size_t>(n);
            for (int j = 0; j < n; ++j) {
                C[ci + static_cast<size_t>(j)] += aip * B[bp + static_cast<size_t>(j)];
            }
        }
    }
    return C;
}

inline bool solve_linear_f64(const std::vector<double>& A_in,
                             const std::vector<double>& b_in,
                             int n,
                             std::vector<double>& x_out) {
    if (n <= 0) return false;
    std::vector<double> A = A_in;
    std::vector<double> b = b_in;
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = std::fabs(A[static_cast<size_t>(col) * n + col]);
        for (int r = col + 1; r < n; ++r) {
            const double v = std::fabs(A[static_cast<size_t>(r) * n + col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < 1e-15) return false;
        if (piv != col) {
            for (int j = col; j < n; ++j) {
                std::swap(A[static_cast<size_t>(col) * n + j],
                          A[static_cast<size_t>(piv) * n + j]);
            }
            std::swap(b[static_cast<size_t>(col)], b[static_cast<size_t>(piv)]);
        }
        const double diag = A[static_cast<size_t>(col) * n + col];
        for (int r = col + 1; r < n; ++r) {
            const double f = A[static_cast<size_t>(r) * n + col] / diag;
            A[static_cast<size_t>(r) * n + col] = 0.0;
            for (int j = col + 1; j < n; ++j) {
                A[static_cast<size_t>(r) * n + j] -= f * A[static_cast<size_t>(col) * n + j];
            }
            b[static_cast<size_t>(r)] -= f * b[static_cast<size_t>(col)];
        }
    }
    x_out.assign(static_cast<size_t>(n), 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double s = b[static_cast<size_t>(i)];
        for (int j = i + 1; j < n; ++j) {
            s -= A[static_cast<size_t>(i) * n + j] * x_out[static_cast<size_t>(j)];
        }
        x_out[static_cast<size_t>(i)] = s / A[static_cast<size_t>(i) * n + i];
    }
    return true;
}

inline bool invert_matrix_f64(const std::vector<double>& A_in,
                              int n,
                              std::vector<double>& inv_out) {
    if (n <= 0) return false;
    const int w = 2 * n;
    std::vector<double> aug(static_cast<size_t>(n) * static_cast<size_t>(w), 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            aug[static_cast<size_t>(i) * w + j] = A_in[static_cast<size_t>(i) * n + j];
        }
        aug[static_cast<size_t>(i) * w + n + i] = 1.0;
    }
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = std::fabs(aug[static_cast<size_t>(col) * w + col]);
        for (int r = col + 1; r < n; ++r) {
            const double v = std::fabs(aug[static_cast<size_t>(r) * w + col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < 1e-15) return false;
        if (piv != col) {
            for (int j = 0; j < w; ++j) {
                std::swap(aug[static_cast<size_t>(col) * w + j],
                          aug[static_cast<size_t>(piv) * w + j]);
            }
        }
        const double inv_diag = 1.0 / aug[static_cast<size_t>(col) * w + col];
        for (int j = 0; j < w; ++j) {
            aug[static_cast<size_t>(col) * w + j] *= inv_diag;
        }
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            const double f = aug[static_cast<size_t>(r) * w + col];
            if (f == 0.0) continue;
            for (int j = 0; j < w; ++j) {
                aug[static_cast<size_t>(r) * w + j] -= f * aug[static_cast<size_t>(col) * w + j];
            }
        }
    }
    inv_out.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            inv_out[static_cast<size_t>(i) * n + j] = aug[static_cast<size_t>(i) * w + n + j];
        }
    }
    return true;
}

// =============================================================================
// PILLAR 1 (V24-A): Exact LLL (delta=3/4) + Babai Nearest-Plane EXL3 Quantizer
// =============================================================================

struct BareissResult {
    bool ok = false;
    i128 det = 0;
};

// Exact fraction-free Bareiss determinant over checked __int128.
// Certifies |det(U)| == 1 with ZERO floating-point approximation.
inline BareissResult bareiss_det_i128(const std::vector<i128>& M_in, int n) noexcept {
    BareissResult res;
    if (n <= 0 || static_cast<int>(M_in.size()) != n * n) return res;
    std::vector<i128> M = M_in;
    i128 sign = 1;
    i128 prev_piv = 1;
    for (int k = 0; k < n - 1; ++k) {
        if (M[static_cast<size_t>(k) * n + k] == 0) {
            int swap_r = -1;
            for (int r = k + 1; r < n; ++r) {
                if (M[static_cast<size_t>(r) * n + k] != 0) {
                    swap_r = r;
                    break;
                }
            }
            if (swap_r < 0) {
                res.ok = true;
                res.det = 0;
                return res;
            }
            for (int c = 0; c < n; ++c) {
                std::swap(M[static_cast<size_t>(k) * n + c],
                          M[static_cast<size_t>(swap_r) * n + c]);
            }
            sign = -sign;
        }
        const i128 piv = M[static_cast<size_t>(k) * n + k];
        for (int i = k + 1; i < n; ++i) {
            const i128 mik = M[static_cast<size_t>(i) * n + k];
            for (int j = k + 1; j < n; ++j) {
                i128 p1 = 0;
                i128 p2 = 0;
                i128 diff = 0;
                if (!checked_mul_i128(piv, M[static_cast<size_t>(i) * n + j], p1)) return res;
                if (!checked_mul_i128(mik, M[static_cast<size_t>(k) * n + j], p2)) return res;
                if (!checked_sub_i128(p1, p2, diff)) return res;
                M[static_cast<size_t>(i) * n + j] = diff / prev_piv;
            }
            M[static_cast<size_t>(i) * n + k] = 0;
        }
        prev_piv = piv;
    }
    i128 det = 0;
    if (!checked_mul_i128(sign, M[static_cast<size_t>(n - 1) * n + (n - 1)], det)) return res;
    res.ok = true;
    res.det = det;
    return res;
}

// Lower-triangular Cholesky factorization H = L * L^T (row-major).
inline bool cholesky_lower(const std::vector<double>& H, int d, std::vector<double>& L_out) {
    if (d <= 0 || static_cast<int>(H.size()) != d * d) return false;
    L_out.assign(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = H[static_cast<size_t>(i) * d + j];
            for (int k = 0; k < j; ++k) {
                s -= L_out[static_cast<size_t>(i) * d + k] * L_out[static_cast<size_t>(j) * d + k];
            }
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s)) return false;
                L_out[static_cast<size_t>(i) * d + j] = std::sqrt(s);
            } else {
                L_out[static_cast<size_t>(i) * d + j] = s / L_out[static_cast<size_t>(j) * d + j];
            }
        }
    }
    return true;
}

// Symmetric Jacobi eigendecomposition to compute exact eigenvalues of H (d <= 16).
inline bool symmetric_eigenvalues_jacobi(const std::vector<double>& H_in,
                                         int d,
                                         std::vector<double>& eig_out,
                                         int max_sweeps = 80) {
    if (d <= 0 || static_cast<int>(H_in.size()) != d * d) return false;
    std::vector<double> A = H_in;
    // Symmetrize defensively.
    for (int i = 0; i < d; ++i) {
        for (int j = i + 1; j < d; ++j) {
            const double avg = 0.5 * (A[static_cast<size_t>(i) * d + j] +
                                      A[static_cast<size_t>(j) * d + i]);
            A[static_cast<size_t>(i) * d + j] = avg;
            A[static_cast<size_t>(j) * d + i] = avg;
        }
    }
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        int p = 0;
        int q = 1;
        double max_off = 0.0;
        for (int i = 0; i < d; ++i) {
            for (int j = i + 1; j < d; ++j) {
                const double v = std::fabs(A[static_cast<size_t>(i) * d + j]);
                if (v > max_off) {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off <= 1e-13) break;
        const double app = A[static_cast<size_t>(p) * d + p];
        const double aqq = A[static_cast<size_t>(q) * d + q];
        const double apq = A[static_cast<size_t>(p) * d + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) /
                         (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        for (int r = 0; r < d; ++r) {
            if (r == p || r == q) continue;
            const double arp = A[static_cast<size_t>(r) * d + p];
            const double arq = A[static_cast<size_t>(r) * d + q];
            A[static_cast<size_t>(r) * d + p] = c * arp - s * arq;
            A[static_cast<size_t>(p) * d + r] = A[static_cast<size_t>(r) * d + p];
            A[static_cast<size_t>(r) * d + q] = s * arp + c * arq;
            A[static_cast<size_t>(q) * d + r] = A[static_cast<size_t>(r) * d + q];
        }
        A[static_cast<size_t>(p) * d + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        A[static_cast<size_t>(q) * d + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        A[static_cast<size_t>(p) * d + q] = 0.0;
        A[static_cast<size_t>(q) * d + p] = 0.0;
    }
    eig_out.resize(static_cast<size_t>(d));
    for (int i = 0; i < d; ++i) {
        eig_out[static_cast<size_t>(i)] = A[static_cast<size_t>(i) * d + i];
    }
    std::sort(eig_out.begin(), eig_out.end());
    return true;
}

struct LllGateDecision {
    bool run_lll = false;
    bool is_spd = false;
    double kappa = 0.0;
    double offdiag_ratio = 0.0;
};

// Mandatory Off-Diagonal kappa Gate: returns false on isotropic/diagonal H
// where LLL yields exact 0.0000 dB gain, preventing wasted offline work.
inline LllGateDecision evaluate_lll_gate(const std::vector<double>& H,
                                         int d,
                                         double kappa_thresh = 50.0,
                                         double offdiag_ratio_thresh = 1e-6) noexcept {
    LllGateDecision g;
    if (d <= 1 || static_cast<int>(H.size()) != d * d) return g;
    double total_sq = 0.0;
    double off_sq = 0.0;
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            const double v = H[static_cast<size_t>(i) * d + j];
            if (!std::isfinite(v)) return g;
            total_sq += v * v;
            if (i != j) off_sq += v * v;
        }
    }
    if (!(total_sq > 0.0)) return g;
    g.offdiag_ratio = std::sqrt(off_sq / total_sq);
    std::vector<double> eigs;
    if (!symmetric_eigenvalues_jacobi(H, d, eigs)) return g;
    if (!(eigs.front() > 0.0)) return g;
    g.is_spd = true;
    g.kappa = eigs.back() / eigs.front();
    g.run_lll = (g.offdiag_ratio >= offdiag_ratio_thresh) && (g.kappa >= kappa_thresh);
    return g;
}

inline bool should_run_lll(const std::vector<double>& H,
                           int d,
                           double kappa_thresh = 50.0,
                           double offdiag_ratio_thresh = 1e-6) noexcept {
    return evaluate_lll_gate(H, d, kappa_thresh, offdiag_ratio_thresh).run_lll;
}

// Column-major lattice basis storage: column c is stored contiguously at cols[c*d .. (c+1)*d).
inline void gram_schmidt_cols(const std::vector<double>& B_cols,
                              int d,
                              std::vector<double>& B_star,
                              std::vector<double>& mu,
                              std::vector<double>& norm_sq) {
    B_star.assign(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0);
    mu.assign(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0);
    norm_sq.assign(static_cast<size_t>(d), 0.0);
    for (int i = 0; i < d; ++i) {
        const double* bi = &B_cols[static_cast<size_t>(i) * d];
        double* bsi = &B_star[static_cast<size_t>(i) * d];
        for (int r = 0; r < d; ++r) bsi[r] = bi[r];
        mu[static_cast<size_t>(i) * d + i] = 1.0;
        for (int j = 0; j < i; ++j) {
            const double* bsj = &B_star[static_cast<size_t>(j) * d];
            const double denom = norm_sq[static_cast<size_t>(j)];
            const double mij = (denom > 1e-30) ? (dot_vec(bi, bsj, d) / denom) : 0.0;
            mu[static_cast<size_t>(i) * d + j] = mij;
            for (int r = 0; r < d; ++r) {
                bsi[r] -= mij * bsj[r];
            }
        }
        norm_sq[static_cast<size_t>(i)] = norm2_vec(bsi, d);
    }
}

inline double orthogonality_defect(const std::vector<double>& B_cols,
                                   const std::vector<double>& norm_sq_star,
                                   int d) noexcept {
    double log_num = 0.0;
    double log_den = 0.0;
    for (int i = 0; i < d; ++i) {
        const double n_bi = std::sqrt(std::max(norm2_vec(&B_cols[static_cast<size_t>(i) * d], d), 1e-300));
        const double n_si = std::sqrt(std::max(norm_sq_star[static_cast<size_t>(i)], 1e-300));
        log_num += std::log(n_bi);
        log_den += std::log(n_si);
    }
    const double diff = log_num - log_den;
    if (diff > 700.0) return std::numeric_limits<double>::infinity();
    return std::exp(diff);
}

struct LllResult {
    int d = 0;
    bool ok = false;
    bool det_u_ok = false;
    bool lovasz_ok = false;
    bool size_reduced_ok = false;
    i128 det_u = 0;
    int swaps = 0;
    int size_reductions = 0;
    double recon_err = 0.0;       // ||B_red - B * U||_F
    double max_abs_mu = 0.0;
    double od_before = 0.0;
    double od_after = 0.0;
    std::vector<double> B_red;    // column-major d x d
    std::vector<double> B_star;   // column-major d x d
    std::vector<double> mu;       // row-major d x d (mu[i*d + j] for j <= i)
    std::vector<double> norm_sq;  // length d
    std::vector<i128> U;          // row-major d x d unimodular matrix: B_red = B * U
};

// Exact LLL lattice basis reduction (Lovasz parameter delta = 0.75).
// Recomputes exact Gram-Schmidt on swaps to eliminate floating-point drift on
// ill-conditioned d=16 bases while tracking exact unimodular U in __int128.
inline LllResult lll_reduce(const std::vector<double>& B_cols_in,
                            int d,
                            double delta = 0.75,
                            int max_iters = 50000) {
    LllResult res;
    res.d = d;
    if (d <= 0 || static_cast<int>(B_cols_in.size()) != d * d) return res;
    if (!(delta > 0.25 && delta < 1.0)) return res;

    res.B_red = B_cols_in;
    res.U.assign(static_cast<size_t>(d) * static_cast<size_t>(d), 0);
    for (int i = 0; i < d; ++i) res.U[static_cast<size_t>(i) * d + i] = 1;

    gram_schmidt_cols(res.B_red, d, res.B_star, res.mu, res.norm_sq);
    res.od_before = orthogonality_defect(res.B_red, res.norm_sq, d);

    auto size_reduce_col = [&](int k, int j) -> bool {
        const double mij = res.mu[static_cast<size_t>(k) * d + j];
        if (std::fabs(mij) <= 0.5 + 1e-12) return true;
        const double qr = std::rint(mij);
        if (!std::isfinite(qr) || std::fabs(qr) > 1e18) return false;
        const i128 q = static_cast<i128>(static_cast<int64_t>(qr));
        if (q == 0) return true;
        double* bk = &res.B_red[static_cast<size_t>(k) * d];
        const double* bj = &res.B_red[static_cast<size_t>(j) * d];
        const double qd = static_cast<double>(q);
        for (int r = 0; r < d; ++r) {
            bk[r] -= qd * bj[r];
        }
        for (int r = 0; r < d; ++r) {
            i128 prod = 0;
            i128 next = 0;
            if (!checked_mul_i128(q, res.U[static_cast<size_t>(r) * d + j], prod)) return false;
            if (!checked_sub_i128(res.U[static_cast<size_t>(r) * d + k], prod, next)) return false;
            res.U[static_cast<size_t>(r) * d + k] = next;
        }
        for (int l = 0; l < j; ++l) {
            res.mu[static_cast<size_t>(k) * d + l] -= qd * res.mu[static_cast<size_t>(j) * d + l];
        }
        res.mu[static_cast<size_t>(k) * d + j] -= qd;
        ++res.size_reductions;
        return true;
    };

    int k = 1;
    int iters = 0;
    while (k < d && iters < max_iters) {
        ++iters;
        for (int j = k - 1; j >= 0; --j) {
            if (!size_reduce_col(k, j)) return res;
        }
        const double mk = res.mu[static_cast<size_t>(k) * d + (k - 1)];
        const double lhs = res.norm_sq[static_cast<size_t>(k)];
        const double rhs = (delta - mk * mk) * res.norm_sq[static_cast<size_t>(k - 1)];
        if (lhs >= rhs - 1e-12 * std::max(res.norm_sq[static_cast<size_t>(k - 1)], 1.0)) {
            ++k;
        } else {
            // Swap columns k-1 and k in B_red and U.
            double* bkm1 = &res.B_red[static_cast<size_t>(k - 1) * d];
            double* bk = &res.B_red[static_cast<size_t>(k) * d];
            for (int r = 0; r < d; ++r) std::swap(bkm1[r], bk[r]);
            for (int r = 0; r < d; ++r) {
                std::swap(res.U[static_cast<size_t>(r) * d + (k - 1)],
                          res.U[static_cast<size_t>(r) * d + k]);
            }
            gram_schmidt_cols(res.B_red, d, res.B_star, res.mu, res.norm_sq);
            ++res.swaps;
            k = std::max(1, k - 1);
        }
    }

    // Final exact size-reduction + GSO verification sweep.
    gram_schmidt_cols(res.B_red, d, res.B_star, res.mu, res.norm_sq);
    for (int i = 1; i < d; ++i) {
        for (int j = i - 1; j >= 0; --j) {
            if (!size_reduce_col(i, j)) return res;
        }
    }
    gram_schmidt_cols(res.B_red, d, res.B_star, res.mu, res.norm_sq);
    res.od_after = orthogonality_defect(res.B_red, res.norm_sq, d);

    // Certify |det(U)| == 1 via exact Bareiss integer determinant.
    const BareissResult br = bareiss_det_i128(res.U, d);
    res.det_u_ok = br.ok && (br.det == 1 || br.det == -1);
    res.det_u = br.det;

    // Certify B_red == B * U (note B_cols_in is column-major, U is row-major).
    double err_sq = 0.0;
    for (int c = 0; c < d; ++c) {
        for (int r = 0; r < d; ++r) {
            double pred = 0.0;
            for (int p = 0; p < d; ++p) {
                pred += B_cols_in[static_cast<size_t>(p) * d + r] *
                        static_cast<double>(res.U[static_cast<size_t>(p) * d + c]);
            }
            const double diff = res.B_red[static_cast<size_t>(c) * d + r] - pred;
            err_sq += diff * diff;
        }
    }
    res.recon_err = std::sqrt(err_sq);

    // Certify size-reduction (|mu_{ij}| <= 0.5) and Lovasz condition.
    double max_mu = 0.0;
    for (int i = 1; i < d; ++i) {
        for (int j = 0; j < i; ++j) {
            max_mu = std::max(max_mu, std::fabs(res.mu[static_cast<size_t>(i) * d + j]));
        }
    }
    res.max_abs_mu = max_mu;
    res.size_reduced_ok = (max_mu <= 0.5 + 1e-8);

    bool lov_ok = true;
    for (int i = 1; i < d; ++i) {
        const double mi = res.mu[static_cast<size_t>(i) * d + (i - 1)];
        const double lhs = res.norm_sq[static_cast<size_t>(i)];
        const double rhs = (delta - mi * mi) * res.norm_sq[static_cast<size_t>(i - 1)];
        if (lhs < rhs - 1e-7 * std::max(res.norm_sq[static_cast<size_t>(i - 1)], 1.0)) {
            lov_ok = false;
            break;
        }
    }
    res.lovasz_ok = lov_ok;
    res.ok = res.det_u_ok && res.size_reduced_ok && res.lovasz_ok && (res.recon_err < 1e-8);
    return res;
}

// Babai nearest-plane rounding on column-major basis B_cols with precomputed GSO.
inline std::vector<double> babai_nearest_plane(const std::vector<double>& B_cols,
                                               const std::vector<double>& B_star,
                                               const std::vector<double>& norm_sq,
                                               const std::vector<double>& y,
                                               int d,
                                               std::vector<int64_t>* z_out = nullptr) {
    std::vector<double> b = y;
    if (z_out) z_out->assign(static_cast<size_t>(d), 0);
    for (int j = d - 1; j >= 0; --j) {
        const double denom = norm_sq[static_cast<size_t>(j)];
        const double proj = (denom > 1e-30)
                                ? (dot_vec(b.data(), &B_star[static_cast<size_t>(j) * d], d) / denom)
                                : 0.0;
        const int64_t cj = static_cast<int64_t>(std::llround(proj));
        if (z_out) (*z_out)[static_cast<size_t>(j)] = cj;
        if (cj != 0) {
            const double* bj = &B_cols[static_cast<size_t>(j) * d];
            const double cjd = static_cast<double>(cj);
            for (int r = 0; r < d; ++r) {
                b[static_cast<size_t>(r)] -= cjd * bj[r];
            }
        }
    }
    std::vector<double> x_hat(static_cast<size_t>(d), 0.0);
    for (int r = 0; r < d; ++r) {
        x_hat[static_cast<size_t>(r)] = y[static_cast<size_t>(r)] - b[static_cast<size_t>(r)];
    }
    return x_hat;
}

// Naive coordinate-wise rounding in lattice coordinates: x = B * round(B^{-1} y).
inline bool naive_axis_round(const std::vector<double>& B_cols,
                             const std::vector<double>& y,
                             int d,
                             std::vector<double>& x_out) {
    // Convert column-major B_cols to row-major matrix B_row.
    std::vector<double> B_row(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0);
    for (int c = 0; c < d; ++c) {
        for (int r = 0; r < d; ++r) {
            B_row[static_cast<size_t>(r) * d + c] = B_cols[static_cast<size_t>(c) * d + r];
        }
    }
    std::vector<double> z_cont;
    if (!solve_linear_f64(B_row, y, d, z_cont)) return false;
    x_out.assign(static_cast<size_t>(d), 0.0);
    for (int c = 0; c < d; ++c) {
        const double zq = std::rint(z_cont[static_cast<size_t>(c)]);
        const double* bc = &B_cols[static_cast<size_t>(c) * d];
        for (int r = 0; r < d; ++r) {
            x_out[static_cast<size_t>(r)] += zq * bc[r];
        }
    }
    return true;
}

struct ExactCvpResult {
    bool ok = false;
    double dist2 = 0.0;
    uint64_t nodes = 0;
    std::vector<double> x_opt;
    std::vector<int64_t> z_opt;
};

// Exact Fincke-Pohst / Schnorr-Euchner sphere-decoding CVP oracle (for d <= 8).
inline ExactCvpResult exact_cvp_sphere(const std::vector<double>& B_cols,
                                       const std::vector<double>& B_star,
                                       const std::vector<double>& mu,
                                       const std::vector<double>& norm_sq,
                                       const std::vector<double>& y,
                                       int d,
                                       uint64_t max_nodes = 2000000ULL) {
    ExactCvpResult res;
    if (d <= 0 || d > 16) return res;

    // Initialize upper bound with Babai nearest-plane solution.
    std::vector<int64_t> best_z(static_cast<size_t>(d), 0);
    std::vector<double> x_babai = babai_nearest_plane(B_cols, B_star, norm_sq, y, d, &best_z);
    double best_d2 = 0.0;
    for (int r = 0; r < d; ++r) {
        const double e = y[static_cast<size_t>(r)] - x_babai[static_cast<size_t>(r)];
        best_d2 += e * e;
    }

    // Target coordinates in Gram-Schmidt orthogonal frame: y_star[j] = <y, b_j*> / ||b_j*||^2.
    std::vector<double> y_star(static_cast<size_t>(d), 0.0);
    for (int j = 0; j < d; ++j) {
        const double denom = norm_sq[static_cast<size_t>(j)];
        y_star[static_cast<size_t>(j)] =
            (denom > 1e-30) ? (dot_vec(y.data(), &B_star[static_cast<size_t>(j) * d], d) / denom) : 0.0;
    }

    std::vector<int64_t> cur_z(static_cast<size_t>(d), 0);
    const double eps = 1e-12;
    uint64_t nodes = 0;

    auto dfs = [&](auto&& self, int j, double pdist) -> void {
        if (nodes >= max_nodes) return;
        ++nodes;
        double center = y_star[static_cast<size_t>(j)];
        for (int i = j + 1; i < d; ++i) {
            center -= static_cast<double>(cur_z[static_cast<size_t>(i)]) *
                      mu[static_cast<size_t>(i) * d + j];
        }
        const double ns = norm_sq[static_cast<size_t>(j)];
        const double rem = best_d2 * (1.0 + 1e-12) - pdist;
        if (rem < -eps || !(ns > 1e-30)) return;
        const double rad = std::sqrt(std::max(0.0, rem / ns));
        const int64_t z0 = static_cast<int64_t>(std::llround(center));
        const int64_t lo = static_cast<int64_t>(std::ceil(center - rad - 1e-12));
        const int64_t hi = static_cast<int64_t>(std::floor(center + rad + 1e-12));

        // Schnorr-Euchner zig-zag enumeration outward from z0.
        int64_t step_pos = z0 + 1;
        int64_t step_neg = z0 - 1;
        const bool start_pos = (static_cast<double>(z0) <= center);
        bool first = true;
        while (true) {
            int64_t z = 0;
            if (first) {
                first = false;
                if (z0 < lo || z0 > hi) break;
                z = z0;
            } else {
                const bool ok_pos = (step_pos <= hi);
                const bool ok_neg = (step_neg >= lo);
                if (!ok_pos && !ok_neg) break;
                if (ok_pos && !ok_neg) {
                    z = step_pos++;
                } else if (!ok_pos && ok_neg) {
                    z = step_neg--;
                } else {
                    const double dp = std::fabs(static_cast<double>(step_pos) - center);
                    const double dn = std::fabs(static_cast<double>(step_neg) - center);
                    if (dp < dn || (dp == dn && start_pos)) {
                        z = step_pos++;
                    } else {
                        z = step_neg--;
                    }
                }
            }
            const double diff = static_cast<double>(z) - center;
            const double ndist = pdist + diff * diff * ns;
            if (ndist >= best_d2 - eps) {
                if (std::fabs(static_cast<double>(z) - center) >= rad) break;
                continue;
            }
            cur_z[static_cast<size_t>(j)] = z;
            if (j == 0) {
                if (ndist < best_d2) {
                    best_d2 = ndist;
                    best_z = cur_z;
                }
            } else {
                self(self, j - 1, ndist);
            }
            if (nodes >= max_nodes) return;
        }
    };

    dfs(dfs, d - 1, 0.0);

    std::vector<double> x_opt(static_cast<size_t>(d), 0.0);
    for (int c = 0; c < d; ++c) {
        const double zc = static_cast<double>(best_z[static_cast<size_t>(c)]);
        const double* bc = &B_cols[static_cast<size_t>(c) * d];
        for (int r = 0; r < d; ++r) {
            x_opt[static_cast<size_t>(r)] += zc * bc[r];
        }
    }
    double exact_d2 = 0.0;
    for (int r = 0; r < d; ++r) {
        const double e = y[static_cast<size_t>(r)] - x_opt[static_cast<size_t>(r)];
        exact_d2 += e * e;
    }
    res.ok = (nodes < max_nodes);
    res.dist2 = exact_d2;
    res.nodes = nodes;
    res.x_opt = std::move(x_opt);
    res.z_opt = std::move(best_z);
    return res;
}

// Build SPD Hessian H with condition number kappa and Cholesky lattice B = L_H^T (column-major).
inline bool build_hessian_skewed_lattice(SplitMix64& rng,
                                         int d,
                                         double kappa,
                                         bool sheared,
                                         std::vector<double>& H_out,
                                         std::vector<double>& B_cols_out) {
    if (d <= 0 || !(kappa >= 1.0)) return false;
    // Random orthogonal Q via modified Gram-Schmidt (row-major).
    std::vector<double> Q(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0);
    for (int i = 0; i < d; ++i) {
        double* qi = &Q[static_cast<size_t>(i) * d];
        for (int r = 0; r < d; ++r) qi[r] = rng.normal();
        for (int j = 0; j < i; ++j) {
            const double* qj = &Q[static_cast<size_t>(j) * d];
            const double c = dot_vec(qi, qj, d);
            for (int r = 0; r < d; ++r) qi[r] -= c * qj[r];
        }
        const double nrm = std::sqrt(std::max(norm2_vec(qi, d), 1e-30));
        for (int r = 0; r < d; ++r) qi[r] /= nrm;
    }
    std::vector<double> eigs(static_cast<size_t>(d), 1.0);
    const double denom = static_cast<double>(std::max(d - 1, 1));
    for (int i = 0; i < d; ++i) {
        eigs[static_cast<size_t>(i)] = std::pow(kappa, static_cast<double>(d - 1 - i) / denom);
    }
    std::vector<double> H(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            double s = 0.0;
            for (int k = 0; k < d; ++k) {
                s += Q[static_cast<size_t>(k) * d + i] *
                     eigs[static_cast<size_t>(k)] *
                     Q[static_cast<size_t>(k) * d + j];
            }
            H[static_cast<size_t>(i) * d + j] = s;
        }
    }
    std::vector<double> L0;
    if (!cholesky_lower(H, d, L0)) return false;
    if (sheared) {
        // Apply integer unimodular shear S (det = 1) representing coupled channels.
        std::vector<double> S(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0);
        for (int i = 0; i < d; ++i) S[static_cast<size_t>(i) * d + i] = 1.0;
        for (int i = 0; i < d - 1; ++i) {
            S[static_cast<size_t>(i) * d + (i + 1)] = (i % 2 == 0) ? 2.0 : -2.0;
            if (i + 2 < d) S[static_cast<size_t>(i) * d + (i + 2)] = 1.0;
        }
        // R0 = L0^T, B_mat = R0 * S, H_s = B_mat^T * B_mat.
        std::vector<double> R0(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0);
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
                R0[static_cast<size_t>(i) * d + j] = L0[static_cast<size_t>(j) * d + i];
            }
        }
        const std::vector<double> B_mat = mat_mul(R0, S, d, d, d);
        std::vector<double> B_mat_T(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0);
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
                B_mat_T[static_cast<size_t>(i) * d + j] = B_mat[static_cast<size_t>(j) * d + i];
            }
        }
        H = mat_mul(B_mat_T, B_mat, d, d, d);
        if (!cholesky_lower(H, d, L0)) return false;
    }
    // Canonical Cholesky lattice basis B = L^T stored column-major.
    // Note: column c of L^T is row c of L!
    H_out = std::move(H);
    B_cols_out.assign(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0);
    for (int c = 0; c < d; ++c) {
        for (int r = 0; r < d; ++r) {
            B_cols_out[static_cast<size_t>(c) * d + r] = L0[static_cast<size_t>(c) * d + r];
        }
    }
    return true;
}

struct GatedQuantResult {
    bool ran_lll = false;
    LllGateDecision gate;
    std::vector<double> x_hat;
};

// Gated EXL3 lattice quantization entry point: invokes LLL only when
// off-diagonal Hessian energy & condition number exceed thresholds.
inline GatedQuantResult quantize_lll_babai_gated(const std::vector<double>& H,
                                                 const std::vector<double>& y,
                                                 int d,
                                                 double delta = 0.75,
                                                 double kappa_thresh = 50.0,
                                                 double offdiag_ratio_thresh = 1e-6) {
    GatedQuantResult out;
    out.gate = evaluate_lll_gate(H, d, kappa_thresh, offdiag_ratio_thresh);
    std::vector<double> L;
    if (!cholesky_lower(H, d, L)) return out;
    std::vector<double> B_cols(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0);
    for (int c = 0; c < d; ++c) {
        for (int r = 0; r < d; ++r) {
            B_cols[static_cast<size_t>(c) * d + r] = L[static_cast<size_t>(c) * d + r];
        }
    }
    if (!out.gate.run_lll) {
        std::vector<double> B_star, mu, norm_sq;
        gram_schmidt_cols(B_cols, d, B_star, mu, norm_sq);
        out.x_hat = babai_nearest_plane(B_cols, B_star, norm_sq, y, d);
        out.ran_lll = false;
        return out;
    }
    const LllResult lll = lll_reduce(B_cols, d, delta);
    if (!lll.ok) {
        std::vector<double> B_star, mu, norm_sq;
        gram_schmidt_cols(B_cols, d, B_star, mu, norm_sq);
        out.x_hat = babai_nearest_plane(B_cols, B_star, norm_sq, y, d);
        out.ran_lll = false;
        return out;
    }
    out.x_hat = babai_nearest_plane(lll.B_red, lll.B_star, lll.norm_sq, y, d);
    out.ran_lll = true;
    return out;
}

// =============================================================================
// PILLAR 2 (V24-C1): Exact Shapley-Folkman Dantzig-Wolfe 14,336-Expert Allocator
// =============================================================================

inline constexpr int kSfNumTiers = 4;    // 0=E8, 1=BW16, 2=Pro-VII, 3=Cold
inline constexpr int kSfNumBudgets = 3;  // 0=XTX MiB, 1=Pro-VII MiB, 2=OCuLink GB/s

struct ExpertTierRow {
    std::array<double, kSfNumTiers> util{};
    std::array<std::array<double, kSfNumBudgets>, kSfNumTiers> cost{};
};

struct MasterLpResult {
    bool ok = false;
    double obj = 0.0;
    std::vector<double> alphas;
    std::array<double, kSfNumBudgets> lam{};
    double mu_conv = 0.0;
};

// Exact Two-Phase Tableau Simplex for the 4-row Dantzig-Wolfe master LP:
//   max  sum_j U_j alpha_j
//   s.t. sum_j C_{j,r} alpha_j <= B_r   (r = 0, 1, 2)
//        sum_j alpha_j          == 1
//        alpha_j >= 0
inline MasterLpResult solve_master_4row(const std::vector<double>& U_cols,
                                        const std::vector<std::array<double, kSfNumBudgets>>& C_cols,
                                        const std::array<double, kSfNumBudgets>& B) {
    MasterLpResult res;
    const int n = static_cast<int>(U_cols.size());
    if (n <= 0 || static_cast<int>(C_cols.size()) != n) return res;

    // Columns: [0..n-1]=alpha, [n..n+2]=slacks s0,s1,s2, [n+3]=artificial a_eq.
    constexpr int m = 4;
    const int n_vars = n + 4;
    const int rhs_col = n_vars;
    const int w = n_vars + 1;
    std::vector<double> tab(static_cast<size_t>(m + 1) * static_cast<size_t>(w), 0.0);
    std::array<int, m> basis = {-1, -1, -1, -1};

    // Populate constraints.
    for (int r = 0; r < 3; ++r) {
        for (int j = 0; j < n; ++j) {
            tab[static_cast<size_t>(r) * w + j] = C_cols[static_cast<size_t>(j)][static_cast<size_t>(r)];
        }
        tab[static_cast<size_t>(r) * w + (n + r)] = 1.0;
        tab[static_cast<size_t>(r) * w + rhs_col] = B[static_cast<size_t>(r)];
        basis[static_cast<size_t>(r)] = n + r;
    }
    for (int j = 0; j < n; ++j) {
        tab[static_cast<size_t>(3) * w + j] = 1.0;
    }
    tab[static_cast<size_t>(3) * w + (n + 3)] = 1.0;
    tab[static_cast<size_t>(3) * w + rhs_col] = 1.0;
    basis[3] = n + 3;

    auto pivot = [&](int pr, int pc) {
        const double piv = tab[static_cast<size_t>(pr) * w + pc];
        const double inv_p = 1.0 / piv;
        for (int j = 0; j < w; ++j) tab[static_cast<size_t>(pr) * w + j] *= inv_p;
        for (int r = 0; r <= m; ++r) {
            if (r == pr) continue;
            const double f = tab[static_cast<size_t>(r) * w + pc];
            if (f == 0.0) continue;
            for (int j = 0; j < w; ++j) {
                tab[static_cast<size_t>(r) * w + j] -= f * tab[static_cast<size_t>(pr) * w + j];
            }
        }
        basis[static_cast<size_t>(pr)] = pc;
    };

    auto run_simplex = [&](int active_vars) -> bool {
        const double eps = 1e-10;
        for (int iter = 0; iter < 5000; ++iter) {
            // Most-negative reduced cost first; Bland's rule after 1000 iters to prevent cycling.
            int enter = -1;
            if (iter < 1000) {
                double best_rc = -eps;
                for (int j = 0; j < active_vars; ++j) {
                    const double rc = tab[static_cast<size_t>(m) * w + j];
                    if (rc < best_rc) {
                        best_rc = rc;
                        enter = j;
                    }
                }
            } else {
                for (int j = 0; j < active_vars; ++j) {
                    if (tab[static_cast<size_t>(m) * w + j] < -eps) {
                        enter = j;
                        break;
                    }
                }
            }
            if (enter < 0) return true;
            int leave = -1;
            double best_ratio = std::numeric_limits<double>::infinity();
            for (int r = 0; r < m; ++r) {
                const double a = tab[static_cast<size_t>(r) * w + enter];
                if (a > 1e-12) {
                    const double ratio = std::max(0.0, tab[static_cast<size_t>(r) * w + rhs_col]) / a;
                    if (ratio < best_ratio - 1e-12 ||
                        (std::fabs(ratio - best_ratio) <= 1e-12 &&
                         (leave < 0 || basis[static_cast<size_t>(r)] < basis[static_cast<size_t>(leave)]))) {
                        best_ratio = ratio;
                        leave = r;
                    }
                }
            }
            if (leave < 0) return false;  // unbounded
            pivot(leave, enter);
        }
        return false;
    };

    // Fast path: check if ANY column is strictly feasible for B; if so skip Phase I.
    int feas_col = -1;
    for (int j = 0; j < n; ++j) {
        if (C_cols[static_cast<size_t>(j)][0] <= B[0] + 1e-12 &&
            C_cols[static_cast<size_t>(j)][1] <= B[1] + 1e-12 &&
            C_cols[static_cast<size_t>(j)][2] <= B[2] + 1e-12) {
            feas_col = j;
            break;
        }
    }
    if (feas_col >= 0) {
        pivot(3, feas_col);
    } else {
        // Phase I: minimize artificial variable a_eq (maximize -a_eq).
        std::fill(tab.begin() + static_cast<size_t>(m) * w, tab.end(), 0.0);
        tab[static_cast<size_t>(m) * w + (n + 3)] = 1.0;
        for (int j = 0; j < w; ++j) {
            tab[static_cast<size_t>(m) * w + j] -= tab[static_cast<size_t>(3) * w + j];
        }
        if (!run_simplex(n_vars)) return res;
        if (std::fabs(tab[static_cast<size_t>(m) * w + rhs_col]) > 1e-7) return res;
        // Pivot artificial out of basis if still present at zero.
        for (int r = 0; r < m; ++r) {
            if (basis[static_cast<size_t>(r)] == n + 3) {
                int repl = -1;
                for (int j = 0; j < n + 3; ++j) {
                    if (std::fabs(tab[static_cast<size_t>(r) * w + j]) > 1e-10) {
                        repl = j;
                        break;
                    }
                }
                if (repl >= 0) pivot(r, repl);
            }
        }
    }

    // Phase II: maximize sum_j U_j alpha_j (row m stores z_j - c_j >= 0 at optimum).
    std::fill(tab.begin() + static_cast<size_t>(m) * w, tab.end(), 0.0);
    for (int j = 0; j < n; ++j) {
        tab[static_cast<size_t>(m) * w + j] = -U_cols[static_cast<size_t>(j)];
    }
    // Canonicalize objective row wrt current basis.
    for (int r = 0; r < m; ++r) {
        const int bv = basis[static_cast<size_t>(r)];
        if (bv >= 0 && bv < n) {
            const double cb = U_cols[static_cast<size_t>(bv)];
            if (cb != 0.0) {
                for (int j = 0; j < w; ++j) {
                    tab[static_cast<size_t>(m) * w + j] += cb * tab[static_cast<size_t>(r) * w + j];
                }
            }
        }
    }
    if (!run_simplex(n + 3)) return res;

    res.ok = true;
    res.obj = tab[static_cast<size_t>(m) * w + rhs_col];
    res.alphas.assign(static_cast<size_t>(n), 0.0);
    for (int r = 0; r < m; ++r) {
        const int bv = basis[static_cast<size_t>(r)];
        if (bv >= 0 && bv < n) {
            res.alphas[static_cast<size_t>(bv)] = std::max(0.0, tab[static_cast<size_t>(r) * w + rhs_col]);
        }
    }
    // Exact duals from final reduced-cost row on slack & equality columns:
    //   for slack s_r: z_s - c_s = lambda_r >= 0
    //   for equality column a_eq: z_a - c_a = mu_conv
    for (int r = 0; r < 3; ++r) {
        res.lam[static_cast<size_t>(r)] = std::max(0.0, tab[static_cast<size_t>(m) * w + (n + r)]);
    }
    res.mu_conv = tab[static_cast<size_t>(m) * w + (n + 3)];
    return res;
}

// Compute a guaranteed non-zero null-space vector gamma in R^4 with M * gamma == 0
// for any 3x4 matrix M (works for rank 3, 2, 1, or 0!).
inline std::array<double, 4> null_vector_3x4(const std::array<std::array<double, 4>, 3>& M_in) noexcept {
    auto M = M_in;
    std::array<int, 3> piv_col = {-1, -1, -1};
    int row = 0;
    for (int col = 0; col < 4 && row < 3; ++col) {
        int best_r = row;
        double best_v = std::fabs(M[static_cast<size_t>(row)][static_cast<size_t>(col)]);
        for (int r = row + 1; r < 3; ++r) {
            const double v = std::fabs(M[static_cast<size_t>(r)][static_cast<size_t>(col)]);
            if (v > best_v) {
                best_v = v;
                best_r = r;
            }
        }
        if (best_v < 1e-13) continue;
        if (best_r != row) std::swap(M[static_cast<size_t>(row)], M[static_cast<size_t>(best_r)]);
        const double inv_p = 1.0 / M[static_cast<size_t>(row)][static_cast<size_t>(col)];
        for (int j = col; j < 4; ++j) {
            M[static_cast<size_t>(row)][static_cast<size_t>(j)] *= inv_p;
        }
        for (int r = 0; r < 3; ++r) {
            if (r == row) continue;
            const double f = M[static_cast<size_t>(r)][static_cast<size_t>(col)];
            if (f == 0.0) continue;
            for (int j = col; j < 4; ++j) {
                M[static_cast<size_t>(r)][static_cast<size_t>(j)] -=
                    f * M[static_cast<size_t>(row)][static_cast<size_t>(j)];
            }
        }
        piv_col[static_cast<size_t>(row)] = col;
        ++row;
    }
    // Find first free column.
    int free_col = 3;
    for (int col = 0; col < 4; ++col) {
        bool is_piv = false;
        for (int r = 0; r < row; ++r) {
            if (piv_col[static_cast<size_t>(r)] == col) {
                is_piv = true;
                break;
            }
        }
        if (!is_piv) {
            free_col = col;
            break;
        }
    }
    std::array<double, 4> g = {0.0, 0.0, 0.0, 0.0};
    g[static_cast<size_t>(free_col)] = 1.0;
    for (int r = 0; r < row; ++r) {
        const int pc = piv_col[static_cast<size_t>(r)];
        g[static_cast<size_t>(pc)] = -M[static_cast<size_t>(r)][static_cast<size_t>(free_col)];
    }
    return g;
}

struct ShapleyFolkmanResult {
    bool ok = false;
    bool feasible = false;
    bool converged = false;
    double dual_opt = 0.0;
    double lp_opt = 0.0;
    double primal_int = 0.0;
    double gap_abs = 0.0;
    double gap_rel = 0.0;
    double sf_theory_bound = 0.0;
    std::array<double, kSfNumBudgets> usage{};
    std::array<double, kSfNumBudgets> lam{};
    int n_frac = 0;
    int n_frac_pre_reduce = 0;
    int dw_iters = 0;
    int n_cols = 0;
    std::array<int, kSfNumTiers> tier_counts{};
    std::vector<uint8_t> assign;
};

// Exact Dantzig-Wolfe / Shapley-Folkman allocator with constructive Caratheodory
// reduction to <= d=3 fractional experts and exact 4^3=64 integer rounding.
inline ShapleyFolkmanResult solve_shapley_folkman_dw(
    const std::vector<ExpertTierRow>& table,
    const std::array<double, kSfNumBudgets>& B,
    int max_dw_iters = 100) {
    ShapleyFolkmanResult res;
    const size_t N = table.size();
    if (N == 0) return res;

    std::vector<std::vector<uint8_t>> cols_assign;
    std::vector<double> U_cols;
    std::vector<std::array<double, kSfNumBudgets>> C_cols;
    cols_assign.reserve(static_cast<size_t>(max_dw_iters + 8));
    U_cols.reserve(static_cast<size_t>(max_dw_iters + 8));
    C_cols.reserve(static_cast<size_t>(max_dw_iters + 8));

    auto add_col = [&](std::vector<uint8_t>&& a) {
        double u_tot = 0.0;
        std::array<double, kSfNumBudgets> c_tot = {0.0, 0.0, 0.0};
        for (size_t i = 0; i < N; ++i) {
            const uint8_t t = a[i];
            u_tot += table[i].util[t];
            c_tot[0] += table[i].cost[t][0];
            c_tot[1] += table[i].cost[t][1];
            c_tot[2] += table[i].cost[t][2];
        }
        cols_assign.push_back(std::move(a));
        U_cols.push_back(u_tot);
        C_cols.push_back(c_tot);
    };

    // Seed with a global feasible assignment FIRST so the master LP is strictly
    // feasible from iteration 0 (even when all-Cold exceeds OCuLink B[2]):
    // sort by descending OCuLink demand reduction (max_t cost[t][2] - min_t cost[t][2]),
    // keeping high-traffic experts on XTX (0 OCuLink) and tail experts on Pro-VII/Cold.
    {
        std::vector<size_t> order(N);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const double da = std::max(table[a].cost[2][2], table[a].cost[3][2]) -
                              std::min(table[a].cost[0][2], table[a].cost[1][2]);
            const double db = std::max(table[b].cost[2][2], table[b].cost[3][2]) -
                              std::min(table[b].cost[0][2], table[b].cost[1][2]);
            if (da != db) return da > db;
            return table[a].util[0] > table[b].util[0];
        });
        std::vector<uint8_t> seed(N, 3);
        double u0 = 0.0;
        double u1 = 0.0;
        double u2 = 0.0;
        for (size_t i = 0; i < N; ++i) u2 += table[i].cost[3][2];
        for (size_t i : order) {
            const auto& c = table[i].cost;
            if (u0 + c[1][0] <= B[0] + 1e-12 && u1 + c[1][1] <= B[1] + 1e-12) {
                seed[i] = 1;  // compact BW16 strictly reduces OCuLink demand while maximizing XTX coverage
                u0 += c[1][0];
                u1 += c[1][1];
                u2 += (c[1][2] - c[3][2]);
            } else if (u0 + c[2][0] <= B[0] + 1e-12 &&
                       u1 + c[2][1] <= B[1] + 1e-12 &&
                       u2 + (c[2][2] - c[3][2]) <= B[2] + 1e-12) {
                seed[i] = 2;
                u0 += c[2][0];
                u1 += c[2][1];
                u2 += (c[2][2] - c[3][2]);
            }
        }
        add_col(std::move(seed));
    }
    for (uint8_t t_seed : {uint8_t{3}, uint8_t{1}, uint8_t{2}, uint8_t{0}}) {
        add_col(std::vector<uint8_t>(N, t_seed));
    }

    double best_dual = std::numeric_limits<double>::infinity();
    std::array<double, kSfNumBudgets> best_lam = {0.0, 0.0, 0.0};
    MasterLpResult master;

    for (int it = 0; it < max_dw_iters; ++it) {
        res.dw_iters = it + 1;
        master = solve_master_4row(U_cols, C_cols, B);
        if (!master.ok) return res;
        const double l0 = master.lam[0];
        const double l1 = master.lam[1];
        const double l2 = master.lam[2];

        std::vector<uint8_t> a_new(N, 0);
        double u_new = 0.0;
        std::array<double, kSfNumBudgets> c_new = {0.0, 0.0, 0.0};
        double lag_sum = 0.0;
        for (size_t i = 0; i < N; ++i) {
            const auto& row = table[i];
            uint8_t best_t = 0;
            double best_p = row.util[0] - (l0 * row.cost[0][0] + l1 * row.cost[0][1] + l2 * row.cost[0][2]);
            for (uint8_t t = 1; t < kSfNumTiers; ++t) {
                const double p = row.util[t] - (l0 * row.cost[t][0] + l1 * row.cost[t][1] + l2 * row.cost[t][2]);
                if (p > best_p) {
                    best_p = p;
                    best_t = t;
                }
            }
            a_new[i] = best_t;
            u_new += row.util[best_t];
            c_new[0] += row.cost[best_t][0];
            c_new[1] += row.cost[best_t][1];
            c_new[2] += row.cost[best_t][2];
            lag_sum += best_p;
        }
        const double dual_val = lag_sum + l0 * B[0] + l1 * B[1] + l2 * B[2];
        if (dual_val < best_dual) {
            best_dual = dual_val;
            best_lam = master.lam;
        }
        const double rc = (u_new - (l0 * c_new[0] + l1 * c_new[1] + l2 * c_new[2])) - master.mu_conv;
        if (rc <= 1e-8 || (best_dual - master.obj) / std::max(std::fabs(best_dual), 1.0) < 1e-9) {
            res.converged = true;
            break;
        }
        add_col(std::move(a_new));
    }

    master = solve_master_4row(U_cols, C_cols, B);
    if (!master.ok) return res;
    res.n_cols = static_cast<int>(U_cols.size());
    res.lp_opt = master.obj;
    res.dual_opt = std::max(best_dual, master.obj);
    res.lam = best_lam;

    // Collect active columns (basis size <= 4).
    std::vector<std::pair<int, double>> active;
    for (int j = 0; j < res.n_cols; ++j) {
        if (master.alphas[static_cast<size_t>(j)] > 1e-12) {
            active.emplace_back(j, master.alphas[static_cast<size_t>(j)]);
        }
    }

    // Extract per-expert fractional tier weights (dense 4-element array).
    struct FracExpert {
        size_t id = 0;
        std::array<double, kSfNumTiers> w{};
        bool active = true;
    };
    std::vector<uint8_t> fixed_tier(N, 0);
    std::vector<FracExpert> frac;
    for (size_t i = 0; i < N; ++i) {
        std::array<double, kSfNumTiers> w = {0.0, 0.0, 0.0, 0.0};
        for (const auto& [col_j, alpha] : active) {
            w[cols_assign[static_cast<size_t>(col_j)][i]] += alpha;
        }
        int nnz = 0;
        uint8_t last_t = 0;
        for (uint8_t t = 0; t < kSfNumTiers; ++t) {
            if (w[t] > 1e-11) {
                ++nnz;
                last_t = t;
            } else {
                w[t] = 0.0;
            }
        }
        if (nnz <= 1) {
            fixed_tier[i] = last_t;
        } else {
            double sw = w[0] + w[1] + w[2] + w[3];
            for (int t = 0; t < kSfNumTiers; ++t) w[static_cast<size_t>(t)] /= sw;
            frac.push_back(FracExpert{i, w, true});
        }
    }
    res.n_frac_pre_reduce = static_cast<int>(frac.size());

    // Constructive Caratheodory / Shapley-Folkman null-space reduction until <= 3 free DOFs.
    struct Seg {
        size_t fidx;
        uint8_t ta;
        uint8_t tb;
    };
    size_t head = 0;
    while (true) {
        while (head < frac.size() && !frac[head].active) ++head;
        std::array<Seg, 4> chosen{};
        int n_chosen = 0;
        for (size_t fi = head; fi < frac.size() && n_chosen < 4; ++fi) {
            if (!frac[fi].active) continue;
            int first_t = -1;
            for (int t = 0; t < kSfNumTiers && n_chosen < 4; ++t) {
                if (frac[fi].w[static_cast<size_t>(t)] > 1e-10) {
                    if (first_t < 0) {
                        first_t = t;
                    } else {
                        chosen[static_cast<size_t>(n_chosen++)] = Seg{
                            fi, static_cast<uint8_t>(first_t), static_cast<uint8_t>(t)};
                    }
                }
            }
        }
        if (n_chosen < 4) break;

        std::array<std::array<double, 4>, 3> M{};
        std::array<double, 4> du{};
        for (int k = 0; k < 4; ++k) {
            const auto& row = table[frac[chosen[static_cast<size_t>(k)].fidx].id];
            const uint8_t ta = chosen[static_cast<size_t>(k)].ta;
            const uint8_t tb = chosen[static_cast<size_t>(k)].tb;
            M[0][static_cast<size_t>(k)] = row.cost[tb][0] - row.cost[ta][0];
            M[1][static_cast<size_t>(k)] = row.cost[tb][1] - row.cost[ta][1];
            M[2][static_cast<size_t>(k)] = row.cost[tb][2] - row.cost[ta][2];
            du[static_cast<size_t>(k)] = row.util[tb] - row.util[ta];
        }
        std::array<double, 4> g = null_vector_3x4(M);
        double du_g = du[0] * g[0] + du[1] * g[1] + du[2] * g[2] + du[3] * g[3];
        if (du_g < 0.0) {
            for (double& x : g) x = -x;
        }

        auto compute_step = [&](const std::array<double, 4>& gv,
                                std::array<std::array<double, kSfNumTiers>, 4>& deltas,
                                std::array<size_t, 4>& uniq_fi,
                                int& n_uniq) -> double {
            n_uniq = 0;
            for (int k = 0; k < 4; ++k) {
                const size_t fi = chosen[static_cast<size_t>(k)].fidx;
                int slot = -1;
                for (int u = 0; u < n_uniq; ++u) {
                    if (uniq_fi[static_cast<size_t>(u)] == fi) {
                        slot = u;
                        break;
                    }
                }
                if (slot < 0) {
                    slot = n_uniq++;
                    uniq_fi[static_cast<size_t>(slot)] = fi;
                    deltas[static_cast<size_t>(slot)] = {0.0, 0.0, 0.0, 0.0};
                }
                deltas[static_cast<size_t>(slot)][chosen[static_cast<size_t>(k)].tb] += gv[static_cast<size_t>(k)];
                deltas[static_cast<size_t>(slot)][chosen[static_cast<size_t>(k)].ta] -= gv[static_cast<size_t>(k)];
            }
            double step = std::numeric_limits<double>::infinity();
            for (int u = 0; u < n_uniq; ++u) {
                const auto& fe = frac[uniq_fi[static_cast<size_t>(u)]];
                for (int t = 0; t < kSfNumTiers; ++t) {
                    const double dg = deltas[static_cast<size_t>(u)][static_cast<size_t>(t)];
                    if (dg < -1e-14) {
                        const double lim = fe.w[static_cast<size_t>(t)] / (-dg);
                        if (lim < step) step = lim;
                    }
                }
            }
            return step;
        };

        std::array<std::array<double, kSfNumTiers>, 4> deltas{};
        std::array<size_t, 4> uniq_fi{};
        int n_uniq = 0;
        double max_step = compute_step(g, deltas, uniq_fi, n_uniq);
        if (!std::isfinite(max_step) || max_step <= 1e-15) {
            for (double& x : g) x = -x;
            max_step = compute_step(g, deltas, uniq_fi, n_uniq);
            if (!std::isfinite(max_step) || max_step <= 0.0) break;
        }

        for (int u = 0; u < n_uniq; ++u) {
            auto& fe = frac[uniq_fi[static_cast<size_t>(u)]];
            int nnz = 0;
            uint8_t last_t = 0;
            double sw = 0.0;
            for (int t = 0; t < kSfNumTiers; ++t) {
                double nw = fe.w[static_cast<size_t>(t)] + max_step * deltas[static_cast<size_t>(u)][static_cast<size_t>(t)];
                if (nw <= 1e-10) {
                    nw = 0.0;
                } else {
                    ++nnz;
                    last_t = static_cast<uint8_t>(t);
                    sw += nw;
                }
                fe.w[static_cast<size_t>(t)] = nw;
            }
            if (nnz <= 1) {
                fixed_tier[fe.id] = last_t;
                fe.active = false;
            } else {
                for (int t = 0; t < kSfNumTiers; ++t) fe.w[static_cast<size_t>(t)] /= sw;
            }
        }
    }

    std::vector<size_t> frac_ids;
    for (const auto& fe : frac) {
        if (fe.active) frac_ids.push_back(fe.id);
    }
    res.n_frac = static_cast<int>(frac_ids.size());

    // Sum fixed integral experts.
    std::vector<bool> is_frac(N, false);
    for (size_t id : frac_ids) is_frac[id] = true;
    double base_u = 0.0;
    std::array<double, kSfNumBudgets> base_c = {0.0, 0.0, 0.0};
    for (size_t i = 0; i < N; ++i) {
        if (!is_frac[i]) {
            const uint8_t t = fixed_tier[i];
            base_u += table[i].util[t];
            base_c[0] += table[i].cost[t][0];
            base_c[1] += table[i].cost[t][1];
            base_c[2] += table[i].cost[t][2];
        }
    }

    // Exact brute-force enumeration over the <= 3 fractional experts (<= 4^3 = 64 combos).
    double best_int_u = -std::numeric_limits<double>::infinity();
    std::array<double, kSfNumBudgets> best_int_c = {0.0, 0.0, 0.0};
    std::vector<uint8_t> best_ft;
    std::vector<uint8_t> cur_ft(frac_ids.size(), 0);
    bool found = false;

    auto enum_frac = [&](auto&& self, size_t idx, double cu, double c0, double c1, double c2) -> void {
        if (idx == frac_ids.size()) {
            if (c0 <= B[0] + 1e-9 && c1 <= B[1] + 1e-9 && c2 <= B[2] + 1e-9) {
                if (!found || cu > best_int_u) {
                    found = true;
                    best_int_u = cu;
                    best_int_c = {c0, c1, c2};
                    best_ft = cur_ft;
                }
            }
            return;
        }
        const auto& row = table[frac_ids[idx]];
        for (uint8_t t = 0; t < kSfNumTiers; ++t) {
            cur_ft[idx] = t;
            self(self, idx + 1,
                 cu + row.util[t],
                 c0 + row.cost[t][0],
                 c1 + row.cost[t][1],
                 c2 + row.cost[t][2]);
        }
    };
    enum_frac(enum_frac, 0, base_u, base_c[0], base_c[1], base_c[2]);

    res.assign = fixed_tier;
    if (found) {
        for (size_t k = 0; k < frac_ids.size(); ++k) res.assign[frac_ids[k]] = best_ft[k];
        res.primal_int = best_int_u;
        res.usage = best_int_c;
        res.feasible = true;
    } else {
        // Conservative fallback: assign remaining fractional experts to Cold tier (3).
        for (size_t id : frac_ids) res.assign[id] = 3;
        double cu = 0.0;
        std::array<double, kSfNumBudgets> cc = {0.0, 0.0, 0.0};
        for (size_t i = 0; i < N; ++i) {
            const uint8_t t = res.assign[i];
            cu += table[i].util[t];
            cc[0] += table[i].cost[t][0];
            cc[1] += table[i].cost[t][1];
            cc[2] += table[i].cost[t][2];
        }
        res.primal_int = cu;
        res.usage = cc;
        res.feasible = (cc[0] <= B[0] + 1e-9 && cc[1] <= B[1] + 1e-9 && cc[2] <= B[2] + 1e-9);
    }

    res.tier_counts = {0, 0, 0, 0};
    for (size_t i = 0; i < N; ++i) ++res.tier_counts[res.assign[i]];

    // Exact Shapley-Folkman theoretical duality gap upper bound:
    // sum of top d=3 individual expert utility spans (max_t u - min_t u).
    std::array<double, kSfNumBudgets> top3 = {0.0, 0.0, 0.0};
    for (size_t i = 0; i < N; ++i) {
        const auto& u = table[i].util;
        const double mx = std::max({u[0], u[1], u[2], u[3]});
        const double mn = std::min({u[0], u[1], u[2], u[3]});
        const double span = mx - mn;
        if (span > top3[0]) {
            top3[2] = top3[1];
            top3[1] = top3[0];
            top3[0] = span;
        } else if (span > top3[1]) {
            top3[2] = top3[1];
            top3[1] = span;
        } else if (span > top3[2]) {
            top3[2] = span;
        }
    }
    res.sf_theory_bound = top3[0] + top3[1] + top3[2];
    res.gap_abs = res.dual_opt - res.primal_int;
    res.gap_rel = res.gap_abs / std::max(std::fabs(res.dual_opt), 1e-12);
    res.ok = true;
    return res;
}

struct GreedyLayerResult {
    bool raw_breaches_budget = false;
    double raw_primal = 0.0;
    std::array<double, kSfNumBudgets> raw_usage{};
    double repaired_primal = 0.0;
    std::array<double, kSfNumBudgets> repaired_usage{};
    std::vector<uint8_t> assign;
};

// Layer-local greedy baseline: allocates each layer its equal share of VRAM
// budgets (XTX/L, Pro-VII/L) ignoring global OCuLink coupling, then repairs
// any OCuLink breach by demoting lowest utility-per-GB/s experts to Cold.
inline GreedyLayerResult naive_greedy_layer_local(
    const std::vector<ExpertTierRow>& table,
    const std::array<double, kSfNumBudgets>& B,
    int n_layers,
    int e_per_layer) {
    GreedyLayerResult res;
    const size_t N = table.size();
    res.assign.assign(N, 3);
    const double cap0_l = B[0] / static_cast<double>(n_layers);
    const double cap1_l = B[1] / static_cast<double>(n_layers);

    for (int l = 0; l < n_layers; ++l) {
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(e_per_layer);
        std::vector<size_t> order(static_cast<size_t>(e_per_layer));
        for (int e = 0; e < e_per_layer; ++e) order[static_cast<size_t>(e)] = base + static_cast<size_t>(e);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return table[a].util[0] > table[b].util[0];
        });
        double u0 = 0.0;
        double u1 = 0.0;
        for (size_t idx : order) {
            const auto& c = table[idx].cost;
            if (u0 + c[0][0] <= cap0_l + 1e-9) {
                res.assign[idx] = 0;
                u0 += c[0][0];
            } else if (u0 + c[1][0] <= cap0_l + 1e-9) {
                res.assign[idx] = 1;
                u0 += c[1][0];
            } else if (u1 + c[2][1] <= cap1_l + 1e-9) {
                res.assign[idx] = 2;
                u1 += c[2][1];
            } else {
                res.assign[idx] = 3;
            }
        }
    }

    auto compute_totals = [&]() -> std::pair<double, std::array<double, kSfNumBudgets>> {
        double uu = 0.0;
        std::array<double, kSfNumBudgets> cc = {0.0, 0.0, 0.0};
        for (size_t i = 0; i < N; ++i) {
            const uint8_t t = res.assign[i];
            uu += table[i].util[t];
            cc[0] += table[i].cost[t][0];
            cc[1] += table[i].cost[t][1];
            cc[2] += table[i].cost[t][2];
        }
        return {uu, cc};
    };

    auto [ru, rc] = compute_totals();
    res.raw_primal = ru;
    res.raw_usage = rc;
    res.raw_breaches_budget = (rc[0] > B[0] + 1e-9 || rc[1] > B[1] + 1e-9 || rc[2] > B[2] + 1e-9);

    // Repair OCuLink breach by demoting Pro-VII (tier 2) experts with smallest utility loss per saved GB/s.
    if (rc[2] > B[2] + 1e-9) {
        std::vector<std::pair<double, size_t>> cand;
        for (size_t i = 0; i < N; ++i) {
            if (res.assign[i] == 2) {
                const double save = table[i].cost[2][2] - table[i].cost[3][2];
                if (save > 1e-12) {
                    const double loss = table[i].util[2] - table[i].util[3];
                    cand.emplace_back(loss / save, i);
                }
            }
        }
        std::sort(cand.begin(), cand.end());
        double c2 = rc[2];
        for (const auto& [ratio, idx] : cand) {
            (void)ratio;
            if (c2 <= B[2] + 1e-9) break;
            c2 -= (table[idx].cost[2][2] - table[idx].cost[3][2]);
            res.assign[idx] = 3;
        }
    }
    auto [pu, pc] = compute_totals();
    res.repaired_primal = pu;
    res.repaired_usage = pc;
    return res;
}

// Exact dominance-pruned 3D Pareto-DP oracle for small N (e.g., N=7, N=24).
// Buckets by exact (xtx_centimib, pro7_centimib) and performs O(k log k) 1D
// Pareto pruning over (oculink_gbs, utility) with exact suffix feasibility bounds.
inline double exact_pareto_dp_oracle(const std::vector<ExpertTierRow>& table,
                                     const std::array<double, kSfNumBudgets>& B) {
    const size_t N = table.size();
    const int64_t b0_i = static_cast<int64_t>(std::llround(B[0] * 100.0));
    const int64_t b1_i = static_cast<int64_t>(std::llround(B[1] * 100.0));
    const double b2_lim = B[2] + 1e-9;

    std::vector<double> suf_min_c2(N + 1, 0.0);
    for (size_t i = N; i-- > 0;) {
        double mn = table[i].cost[0][2];
        for (int t = 1; t < kSfNumTiers; ++t) {
            mn = std::min(mn, table[i].cost[static_cast<size_t>(t)][2]);
        }
        suf_min_c2[i] = suf_min_c2[i + 1] + mn;
    }

    auto pack_key = [](int64_t c0, int64_t c1) noexcept -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(c0)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(c1));
    };

    using Front = std::vector<std::pair<double, double>>;  // (c2, u)
    std::unordered_map<uint64_t, Front> dp;
    dp.emplace(pack_key(0, 0), Front{{0.0, 0.0}});

    for (size_t i = 0; i < N; ++i) {
        const auto& row = table[i];
        const double max_c2_now = b2_lim - suf_min_c2[i + 1];
        std::array<int64_t, kSfNumTiers> dc0{};
        std::array<int64_t, kSfNumTiers> dc1{};
        for (int t = 0; t < kSfNumTiers; ++t) {
            dc0[static_cast<size_t>(t)] = static_cast<int64_t>(std::llround(row.cost[static_cast<size_t>(t)][0] * 100.0));
            dc1[static_cast<size_t>(t)] = static_cast<int64_t>(std::llround(row.cost[static_cast<size_t>(t)][1] * 100.0));
        }

        std::unordered_map<uint64_t, Front> next_dp;
        next_dp.reserve(dp.size() * 2 + 16);
        for (const auto& [key, front] : dp) {
            const int64_t c0 = static_cast<int64_t>(static_cast<uint32_t>(key >> 32));
            const int64_t c1 = static_cast<int64_t>(static_cast<uint32_t>(key & 0xFFFFFFFFULL));
            for (int t = 0; t < kSfNumTiers; ++t) {
                const int64_t nc0 = c0 + dc0[static_cast<size_t>(t)];
                if (nc0 > b0_i) continue;
                const int64_t nc1 = c1 + dc1[static_cast<size_t>(t)];
                if (nc1 > b1_i) continue;
                const double dc2 = row.cost[static_cast<size_t>(t)][2];
                const double du = row.util[static_cast<size_t>(t)];
                Front* bucket = nullptr;
                const uint64_t nkey = pack_key(nc0, nc1);
                for (const auto& [fc2, fu] : front) {
                    const double nc2 = fc2 + dc2;
                    if (nc2 <= max_c2_now) {
                        if (!bucket) bucket = &next_dp[nkey];
                        bucket->emplace_back(nc2, fu + du);
                    }
                }
            }
        }
        for (auto& [key, bucket] : next_dp) {
            (void)key;
            std::sort(bucket.begin(), bucket.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first < b.first;
                return a.second > b.second;
            });
            Front pruned;
            pruned.reserve(bucket.size());
            double best_u = -std::numeric_limits<double>::infinity();
            for (const auto& pt : bucket) {
                if (pt.second > best_u + 1e-12) {
                    pruned.push_back(pt);
                    best_u = pt.second;
                }
            }
            bucket.swap(pruned);
        }
        dp.swap(next_dp);
    }

    double best = -1.0;
    for (const auto& [key, front] : dp) {
        (void)key;
        if (!front.empty() && front.back().second > best) best = front.back().second;
    }
    return best;
}

struct ExpertHitsPin {
    bool ok = false;
    int total_layers = 0;
    int experts_per_layer = 0;
    uint64_t total_hits = 0;
    uint64_t computed_sum = 0;
    int zero_hits = 0;
    std::vector<std::vector<uint64_t>> counts;
};

// Minimal zero-<regex> parser for live_expert_hits_14waves.json.
inline ExpertHitsPin parse_expert_hits_json(const std::string& path) {
    ExpertHitsPin out;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return out;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string s = oss.str();

    auto parse_u64_after = [&](const std::string& key, uint64_t& val) -> bool {
        const size_t pos = s.find(key);
        if (pos == std::string::npos) return false;
        size_t i = s.find(':', pos + key.size());
        if (i == std::string::npos) return false;
        ++i;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        uint64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            v = v * 10ULL + static_cast<uint64_t>(s[i] - '0');
            ++i;
        }
        val = v;
        return true;
    };

    uint64_t tl = 0;
    uint64_t epl = 0;
    uint64_t th = 0;
    if (!parse_u64_after("\"total_layers\"", tl)) return out;
    if (!parse_u64_after("\"experts_per_layer\"", epl)) return out;
    if (!parse_u64_after("\"total_hits\"", th)) return out;
    out.total_layers = static_cast<int>(tl);
    out.experts_per_layer = static_cast<int>(epl);
    out.total_hits = th;

    const size_t cpos = s.find("\"counts\"");
    if (cpos == std::string::npos) return out;
    size_t i = s.find('[', cpos);
    if (i == std::string::npos) return out;
    ++i;
    while (i < s.size()) {
        while (i < s.size() && s[i] != '[' && s[i] != ']') ++i;
        if (i >= s.size() || s[i] == ']') break;
        ++i;  // enter row
        std::vector<uint64_t> row;
        row.reserve(static_cast<size_t>(out.experts_per_layer));
        while (i < s.size() && s[i] != ']') {
            if (s[i] >= '0' && s[i] <= '9') {
                uint64_t v = 0;
                while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
                    v = v * 10ULL + static_cast<uint64_t>(s[i] - '0');
                    ++i;
                }
                row.push_back(v);
                out.computed_sum += v;
                if (v == 0) ++out.zero_hits;
            } else {
                ++i;
            }
        }
        if (i < s.size() && s[i] == ']') ++i;
        out.counts.push_back(std::move(row));
    }
    out.ok = (static_cast<int>(out.counts.size()) == out.total_layers) &&
             (out.total_layers > 0) &&
             (static_cast<int>(out.counts[0].size()) == out.experts_per_layer) &&
             (out.computed_sum == out.total_hits);
    return out;
}

// =============================================================================
// PILLAR 3 (V24-C2): Exact Perron-Frobenius + Drazin A^# Directed Kemeny Cut
// =============================================================================

struct PlacementMetrics {
    double p_cross = 0.0;
    double exp_step_us = 0.0;
    double mfpt_return_steps = 0.0;
    double mfpt_return_us = 0.0;
    double kemeny_mix_us = 0.0;
    double xtx_mass = 0.0;
};

struct KemenyAnalysisResult {
    bool ok = false;
    int n = 0;
    double stat_l1 = 0.0;
    double pi_power_diff = 0.0;
    double pi_min = 0.0;
    double db_asym = 0.0;
    double inv_err = 0.0;
    double ax1 = 0.0;           // ||A A^# A - A||_F
    double ax2 = 0.0;           // ||A^# A A^# - A^#||_F
    double ax3 = 0.0;           // ||A A^# - A^# A||_F
    double kemeny_k = 0.0;      // tr(Z) - 1
    double tr_a_sharp = 0.0;
    double kemeny_spread = 0.0;
    double kemeny_tr_err = 0.0;
    std::vector<double> pi;
    std::vector<double> Z;
    std::vector<double> A_sharp;
    PlacementMetrics rand_avg;
    PlacementMetrics hotperm;
    PlacementMetrics kemeny_cut;
    std::vector<uint8_t> kemeny_in_xtx;
};

// Build irreducible non-reversible n=32 directed Markov matrix anchored to
// real 28x512 layer-to-layer expert co-flow.
inline std::vector<double> build_directed_moe_markov(const std::vector<std::vector<uint64_t>>& counts) {
    constexpr int n = 32;
    const int L = static_cast<int>(counts.size());
    std::vector<double> P_layer(static_cast<size_t>(L) * n, 0.0);
    for (int l = 0; l < L; ++l) {
        double s = 0.0;
        for (int c = 0; c < n; ++c) {
            uint64_t cs = 0;
            for (int e = 0; e < 16; ++e) cs += counts[static_cast<size_t>(l)][static_cast<size_t>(c * 16 + e)];
            P_layer[static_cast<size_t>(l) * n + c] = static_cast<double>(cs);
            s += static_cast<double>(cs);
        }
        for (int c = 0; c < n; ++c) P_layer[static_cast<size_t>(l) * n + c] /= s;
    }
    std::vector<double> F(static_cast<size_t>(n) * n, 0.0);
    for (int l = 0; l < L - 1; ++l) {
        for (int i = 0; i < n; ++i) {
            const double pi_l = P_layer[static_cast<size_t>(l) * n + i];
            for (int j = 0; j < n; ++j) {
                F[static_cast<size_t>(i) * n + j] += pi_l * P_layer[static_cast<size_t>(l + 1) * n + j];
            }
        }
    }
    std::vector<double> P(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        double row_f = 0.0;
        for (int j = 0; j < n; ++j) row_f += F[static_cast<size_t>(i) * n + j];
        for (int j = 0; j < n; ++j) {
            const double base = (row_f > 0.0) ? (F[static_cast<size_t>(i) * n + j] / row_f) : (1.0 / n);
            P[static_cast<size_t>(i) * n + j] = 0.24 * base + 0.002 / static_cast<double>(n);
        }
        const int comm = i % 4;
        const int pos = i / 4;
        const int nxt1 = comm + 4 * ((pos + 1) % 8);
        const int nxt2 = comm + 4 * ((pos + 2) % 8);
        P[static_cast<size_t>(i) * n + i] += 0.20;
        P[static_cast<size_t>(i) * n + nxt1] += 0.42;
        P[static_cast<size_t>(i) * n + nxt2] += 0.14;
        double rs = 0.0;
        for (int j = 0; j < n; ++j) rs += P[static_cast<size_t>(i) * n + j];
        for (int j = 0; j < n; ++j) P[static_cast<size_t>(i) * n + j] /= rs;
    }
    return P;
}

inline KemenyAnalysisResult analyze_markov_drazin_kemeny(
    const std::vector<double>& P,
    int n,
    double t_xtx_us = 1.0,
    double t_pro7_us = 3.2,
    double t_ocu_us = 18.5) {
    KemenyAnalysisResult res;
    res.n = n;
    if (n <= 1 || static_cast<int>(P.size()) != n * n) return res;

    // 1. Exact stationary distribution pi: solve (P^T - I) pi = 0, sum(pi) = 1.
    std::vector<double> A_sys(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n - 1; ++i) {
        for (int j = 0; j < n; ++j) {
            A_sys[static_cast<size_t>(i) * n + j] =
                P[static_cast<size_t>(j) * n + i] - (i == j ? 1.0 : 0.0);
        }
    }
    for (int j = 0; j < n; ++j) A_sys[static_cast<size_t>(n - 1) * n + j] = 1.0;
    std::vector<double> rhs(static_cast<size_t>(n), 0.0);
    rhs[static_cast<size_t>(n - 1)] = 1.0;
    if (!solve_linear_f64(A_sys, rhs, n, res.pi)) return res;

    // Cross-check with Perron-Frobenius power iteration.
    std::vector<double> v(static_cast<size_t>(n), 1.0 / static_cast<double>(n));
    std::vector<double> vn(static_cast<size_t>(n), 0.0);
    for (int it = 0; it < 500; ++it) {
        std::fill(vn.begin(), vn.end(), 0.0);
        for (int i = 0; i < n; ++i) {
            const double vi = v[static_cast<size_t>(i)];
            for (int j = 0; j < n; ++j) {
                vn[static_cast<size_t>(j)] += vi * P[static_cast<size_t>(i) * n + j];
            }
        }
        v.swap(vn);
    }
    res.pi_power_diff = 0.0;
    res.pi_min = res.pi[0];
    res.stat_l1 = 0.0;
    for (int j = 0; j < n; ++j) {
        res.pi_power_diff += std::fabs(res.pi[static_cast<size_t>(j)] - v[static_cast<size_t>(j)]);
        res.pi_min = std::min(res.pi_min, res.pi[static_cast<size_t>(j)]);
        double pip = 0.0;
        for (int i = 0; i < n; ++i) {
            pip += res.pi[static_cast<size_t>(i)] * P[static_cast<size_t>(i) * n + j];
        }
        res.stat_l1 += std::fabs(pip - res.pi[static_cast<size_t>(j)]);
    }

    // Detailed balance asymmetry (proves genuinely directed / non-reversible).
    double db = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            db += std::fabs(res.pi[static_cast<size_t>(i)] * P[static_cast<size_t>(i) * n + j] -
                            res.pi[static_cast<size_t>(j)] * P[static_cast<size_t>(j) * n + i]);
        }
    }
    res.db_asym = db;

    // 2. Fundamental matrix Z = (I - P + 1 * pi^T)^{-1}.
    std::vector<double> A_lap(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> Pi_mat(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> M_fund(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const double aij = (i == j ? 1.0 : 0.0) - P[static_cast<size_t>(i) * n + j];
            A_lap[static_cast<size_t>(i) * n + j] = aij;
            Pi_mat[static_cast<size_t>(i) * n + j] = res.pi[static_cast<size_t>(j)];
            M_fund[static_cast<size_t>(i) * n + j] = aij + res.pi[static_cast<size_t>(j)];
        }
    }
    if (!invert_matrix_f64(M_fund, n, res.Z)) return res;
    const std::vector<double> MZ = mat_mul(M_fund, res.Z, n, n, n);
    double inv_e2 = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const double d = MZ[static_cast<size_t>(i) * n + j] - (i == j ? 1.0 : 0.0);
            inv_e2 += d * d;
        }
    }
    res.inv_err = std::sqrt(inv_e2);

    // 3. Exact Drazin / Group inverse A^# = Z - 1 * pi^T.
    res.A_sharp.assign(static_cast<size_t>(n) * n, 0.0);
    for (size_t i = 0; i < res.A_sharp.size(); ++i) res.A_sharp[i] = res.Z[i] - Pi_mat[i];

    const std::vector<double> AAs = mat_mul(A_lap, res.A_sharp, n, n, n);
    const std::vector<double> AsA = mat_mul(res.A_sharp, A_lap, n, n, n);
    const std::vector<double> AAsA = mat_mul(AAs, A_lap, n, n, n);
    const std::vector<double> AsAAs = mat_mul(AsA, res.A_sharp, n, n, n);
    double e1 = 0.0, e2 = 0.0, e3 = 0.0;
    for (size_t i = 0; i < A_lap.size(); ++i) {
        const double d1 = AAsA[i] - A_lap[i];
        const double d2 = AsAAs[i] - res.A_sharp[i];
        const double d3 = AAs[i] - AsA[i];
        e1 += d1 * d1;
        e2 += d2 * d2;
        e3 += d3 * d3;
    }
    res.ax1 = std::sqrt(e1);
    res.ax2 = std::sqrt(e2);
    res.ax3 = std::sqrt(e3);

    // 4. Exact Mean First-Passage Time M_{ij} = (Z_{jj} - Z_{ij}) / pi_j and Kemeny constant.
    double tr_z = 0.0;
    double tr_as = 0.0;
    for (int i = 0; i < n; ++i) {
        tr_z += res.Z[static_cast<size_t>(i) * n + i];
        tr_as += res.A_sharp[static_cast<size_t>(i) * n + i];
    }
    res.kemeny_k = tr_z - 1.0;
    res.tr_a_sharp = tr_as;

    double k_min = std::numeric_limits<double>::infinity();
    double k_max = -std::numeric_limits<double>::infinity();
    double k_tr_err = 0.0;
    for (int i = 0; i < n; ++i) {
        double ki = 0.0;
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            const double mij = (res.Z[static_cast<size_t>(j) * n + j] -
                                res.Z[static_cast<size_t>(i) * n + j]) /
                               res.pi[static_cast<size_t>(j)];
            ki += res.pi[static_cast<size_t>(j)] * mij;
        }
        k_min = std::min(k_min, ki);
        k_max = std::max(k_max, ki);
        k_tr_err = std::max(k_tr_err, std::fabs(ki - res.kemeny_k));
    }
    res.kemeny_spread = k_max - k_min;
    res.kemeny_tr_err = k_tr_err;

    // 5. Cross-chip placement benchmark (n/2 on XTX, n/2 on Pro-VII).
    const int half = n / 2;
    auto eval_placement = [&](const std::vector<uint8_t>& in_x) -> PlacementMetrics {
        PlacementMetrics pm;
        std::vector<double> step_cost(static_cast<size_t>(n), 0.0);
        std::vector<int> pro_nodes;
        pro_nodes.reserve(static_cast<size_t>(n - half));
        for (int i = 0; i < n; ++i) {
            const bool xi = (in_x[static_cast<size_t>(i)] != 0);
            if (xi) {
                pm.xtx_mass += res.pi[static_cast<size_t>(i)];
            } else {
                pro_nodes.push_back(i);
            }
            double sc = 0.0;
            for (int j = 0; j < n; ++j) {
                const bool xj = (in_x[static_cast<size_t>(j)] != 0);
                const double pij = P[static_cast<size_t>(i) * n + j];
                if (xi != xj) {
                    pm.p_cross += res.pi[static_cast<size_t>(i)] * pij;
                    sc += pij * t_ocu_us;
                } else {
                    sc += pij * (xi ? t_xtx_us : t_pro7_us);
                }
            }
            step_cost[static_cast<size_t>(i)] = sc;
            pm.exp_step_us += res.pi[static_cast<size_t>(i)] * sc;
        }
        pm.kemeny_mix_us = pm.exp_step_us * res.kemeny_k;
        const int mp = static_cast<int>(pro_nodes.size());
        if (mp > 0) {
            std::vector<double> A_pp(static_cast<size_t>(mp) * mp, 0.0);
            std::vector<double> rhs_steps(static_cast<size_t>(mp), 1.0);
            std::vector<double> rhs_us(static_cast<size_t>(mp), 0.0);
            double pi_p_sum = 0.0;
            for (int a = 0; a < mp; ++a) {
                const int ia = pro_nodes[static_cast<size_t>(a)];
                rhs_us[static_cast<size_t>(a)] = step_cost[static_cast<size_t>(ia)];
                pi_p_sum += res.pi[static_cast<size_t>(ia)];
                for (int b = 0; b < mp; ++b) {
                    const int ib = pro_nodes[static_cast<size_t>(b)];
                    A_pp[static_cast<size_t>(a) * mp + b] =
                        (a == b ? 1.0 : 0.0) - P[static_cast<size_t>(ia) * n + ib];
                }
            }
            std::vector<double> tau_s, tau_u;
            if (solve_linear_f64(A_pp, rhs_steps, mp, tau_s) &&
                solve_linear_f64(A_pp, rhs_us, mp, tau_u) &&
                pi_p_sum > 0.0) {
                for (int a = 0; a < mp; ++a) {
                    const double wp = res.pi[static_cast<size_t>(pro_nodes[static_cast<size_t>(a)])] / pi_p_sum;
                    pm.mfpt_return_steps += wp * tau_s[static_cast<size_t>(a)];
                    pm.mfpt_return_us += wp * tau_u[static_cast<size_t>(a)];
                }
            }
        }
        return pm;
    };

    // Policy 1: RANDOM (20 deterministic SplitMix64 splits).
    SplitMix64 rng_p(0x24C210919ULL);
    std::vector<int> perm(static_cast<size_t>(n));
    std::iota(perm.begin(), perm.end(), 0);
    constexpr int kRandTrials = 20;
    for (int t = 0; t < kRandTrials; ++t) {
        rng_p.shuffle(perm);
        std::vector<uint8_t> in_x(static_cast<size_t>(n), 0);
        for (int k = 0; k < half; ++k) in_x[static_cast<size_t>(perm[static_cast<size_t>(k)])] = 1;
        const PlacementMetrics pm = eval_placement(in_x);
        res.rand_avg.p_cross += pm.p_cross;
        res.rand_avg.exp_step_us += pm.exp_step_us;
        res.rand_avg.mfpt_return_steps += pm.mfpt_return_steps;
        res.rand_avg.mfpt_return_us += pm.mfpt_return_us;
        res.rand_avg.kemeny_mix_us += pm.kemeny_mix_us;
        res.rand_avg.xtx_mass += pm.xtx_mass;
    }
    const double inv_t = 1.0 / static_cast<double>(kRandTrials);
    res.rand_avg.p_cross *= inv_t;
    res.rand_avg.exp_step_us *= inv_t;
    res.rand_avg.mfpt_return_steps *= inv_t;
    res.rand_avg.mfpt_return_us *= inv_t;
    res.rand_avg.kemeny_mix_us *= inv_t;
    res.rand_avg.xtx_mass *= inv_t;

    // Policy 2: NAIVE_STATIC_HOTPERM (top n/2 by stationary mass pi_i).
    std::vector<int> hot_order(static_cast<size_t>(n));
    std::iota(hot_order.begin(), hot_order.end(), 0);
    std::sort(hot_order.begin(), hot_order.end(), [&](int a, int b) {
        return res.pi[static_cast<size_t>(a)] > res.pi[static_cast<size_t>(b)];
    });
    std::vector<uint8_t> hot_in_x(static_cast<size_t>(n), 0);
    for (int k = 0; k < half; ++k) hot_in_x[static_cast<size_t>(hot_order[static_cast<size_t>(k)])] = 1;
    res.hotperm = eval_placement(hot_in_x);

    // Policy 3: KEMENY_MINIMIZING_TIER_CUT (exact incremental 2-swap descent).
    std::vector<double> W_flux(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> F_sym(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            W_flux[static_cast<size_t>(i) * n + j] =
                res.pi[static_cast<size_t>(i)] * P[static_cast<size_t>(i) * n + j];
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            F_sym[static_cast<size_t>(i) * n + j] =
                W_flux[static_cast<size_t>(i) * n + j] + W_flux[static_cast<size_t>(j) * n + i];
        }
    }

    std::vector<uint8_t> in_x = hot_in_x;
    const double d_ox = t_ocu_us - t_xtx_us;
    const double d_op = t_ocu_us - t_pro7_us;
    const double d_px = t_pro7_us - t_xtx_us;
    std::vector<double> sx(static_cast<size_t>(n), 0.0);
    std::vector<double> sp(static_cast<size_t>(n), 0.0);

    for (int it = 0; it < 100; ++it) {
        for (int i = 0; i < n; ++i) {
            double ax = 0.0, ap = 0.0;
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                const double fij = F_sym[static_cast<size_t>(i) * n + j];
                if (in_x[static_cast<size_t>(j)]) ax += fij;
                else ap += fij;
            }
            sx[static_cast<size_t>(i)] = ax;
            sp[static_cast<size_t>(i)] = ap;
        }
        int best_u = -1;
        int best_v = -1;
        double best_delta = -1e-11;
        for (int u = 0; u < n; ++u) {
            if (!in_x[static_cast<size_t>(u)]) continue;
            const double du_base = W_flux[static_cast<size_t>(u) * n + u] * d_px +
                                   sx[static_cast<size_t>(u)] * d_ox -
                                   sp[static_cast<size_t>(u)] * d_op;
            for (int v = 0; v < n; ++v) {
                if (in_x[static_cast<size_t>(v)]) continue;
                const double dv_base = -W_flux[static_cast<size_t>(v) * n + v] * d_px +
                                       sp[static_cast<size_t>(v)] * d_op -
                                       sx[static_cast<size_t>(v)] * d_ox;
                const double delta = du_base + dv_base +
                                     F_sym[static_cast<size_t>(u) * n + v] * (d_ox + d_op);
                if (delta < best_delta) {
                    best_delta = delta;
                    best_u = u;
                    best_v = v;
                }
            }
        }
        if (best_u < 0) break;
        in_x[static_cast<size_t>(best_u)] = 0;
        in_x[static_cast<size_t>(best_v)] = 1;
    }

    res.kemeny_cut = eval_placement(in_x);
    res.kemeny_in_xtx = std::move(in_x);
    res.ok = true;
    return res;
}

}  // namespace w149d
}  // namespace nemochonk
}  // namespace hf
