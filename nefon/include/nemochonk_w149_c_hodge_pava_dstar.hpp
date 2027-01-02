#pragma once

// ============================================================================
// WAVE-149-C:
//   Pillar 1 — ZOOM31-1 Exact Helmholtz-Hodge DEC Simplicial Flow Auditor
//              (B_1 B_2 == 0 chain complex, column-pivoted Householder QR,
//              f = f_grad + f_curl + h, L_1 h = 0, cyclic tier-thrash audit).
//   Pillar 2 — ZOOM31-2 Exact O(n) Weighted PAVA Isotonic Calibrator
//              (zero-heap-alloc fixed-pool stack PAVA, exact KKT verifier,
//              min_cal_samples >= 500 overfit guard, conformal margin +delta_n,
//              Platt/Temperature baselines, ECE/Brier/FSR evaluation).
//   Pillar 3 — ZOOM31-3 Exact Incremental D* Lite Link-Spike Replanner
//              (Koenig & Likhachev g/rhs/k_m with lazy-delete min-heap,
//              automatic Storm Crossover Guard at >= 5% simultaneous edge
//              changes falling back to reverse scratch Dijkstra).
//
// Pure C++20 header-only foundation (flat layout under nefon/include/,
// zero CUDA/HIP deps, zero <regex>, Clang-strict
// -Wall -Wextra -Werror -Wpedantic clean).
//
// Opt-in flags (default "0" in settings_registry.hpp):
//   - NEFON_TIER_HODGE_THRASH_AUDIT
//   - NEFON_SPEC_PAVA_ISOTONIC_CALIB
//   - NEFON_FABRIC_DSTAR_LITE_ROUTE
//
// Namespace rule: all symbols live strictly under hf::nemochonk::w149c.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w149c {

// ============================================================================
// Shared Deterministic SplitMix64 PRNG (matching N111-Z31 audit)
// ============================================================================
class SplitMix64 {
public:
    explicit constexpr SplitMix64(uint64_t seed) noexcept : state_(seed) {}

    constexpr uint64_t next_u64() noexcept {
        state_ += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    constexpr double next_double() noexcept {
        constexpr double kInv53 = 1.0 / 9007199254740992.0; // 2^-53
        return static_cast<double>(next_u64() >> 11) * kInv53;
    }

    constexpr int randrange(int bound) noexcept {
        return bound > 0 ? static_cast<int>(next_u64() % static_cast<uint64_t>(bound)) : 0;
    }

    constexpr double uniform(double lo, double hi) noexcept {
        return lo + (hi - lo) * next_double();
    }

    double normal() noexcept {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        double u1 = next_double();
        if (u1 < 1e-15) u1 = 1e-15;
        const double u2 = next_double();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
    }

    bool bernoulli(double p) noexcept {
        return next_double() < p;
    }

private:
    uint64_t state_;
};

// ============================================================================
// Pillar 1 — ZOOM31-1: Exact Helmholtz-Hodge DEC Simplicial Flow Auditor
// ============================================================================

struct Edge {
    int u = 0;
    int v = 0;
};

struct Face {
    int a = 0;
    int b = 0;
    int c = 0;
};

struct ChainComplexCheck {
    bool exact_zero = false;
    int nonzero_entries = 0;
    int64_t max_abs_entry = 0;
};

struct SimplicialComplex {
    std::string name;
    int num_v = 0;
    std::vector<Edge> edges;
    std::vector<Face> faces;

    // Integer boundary matrices (row-major):
    //   B1: V x E, B1[u, e] = -1, B1[v, e] = +1
    //   B2: E x F, boundary of oriented triangle (a,b,c) = (a,b)+(b,c)+(c,a)
    std::vector<int8_t> b1;
    std::vector<int8_t> b2;

    int num_e() const noexcept { return static_cast<int>(edges.size()); }
    int num_f() const noexcept { return static_cast<int>(faces.size()); }

    int find_edge(int x, int y, int8_t& sign) const noexcept {
        const int E = num_e();
        for (int e = 0; e < E; ++e) {
            if (edges[static_cast<size_t>(e)].u == x && edges[static_cast<size_t>(e)].v == y) {
                sign = 1;
                return e;
            }
            if (edges[static_cast<size_t>(e)].u == y && edges[static_cast<size_t>(e)].v == x) {
                sign = -1;
                return e;
            }
        }
        sign = 0;
        return -1;
    }

    bool build_boundary_matrices() {
        const int V = num_v;
        const int E = num_e();
        const int F = num_f();
        if (V <= 0 || E <= 0) return false;
        b1.assign(static_cast<size_t>(V) * static_cast<size_t>(E), 0);
        b2.assign(static_cast<size_t>(E) * static_cast<size_t>(F), 0);

        for (int e = 0; e < E; ++e) {
            const Edge ed = edges[static_cast<size_t>(e)];
            if (ed.u < 0 || ed.u >= V || ed.v < 0 || ed.v >= V || ed.u == ed.v) return false;
            b1[static_cast<size_t>(ed.u) * static_cast<size_t>(E) + static_cast<size_t>(e)] = -1;
            b1[static_cast<size_t>(ed.v) * static_cast<size_t>(E) + static_cast<size_t>(e)] = 1;
        }
        for (int f = 0; f < F; ++f) {
            const Face fc = faces[static_cast<size_t>(f)];
            const std::array<std::pair<int, int>, 3> tri = {{
                {fc.a, fc.b},
                {fc.b, fc.c},
                {fc.c, fc.a},
            }};
            for (const auto& [x, y] : tri) {
                int8_t s = 0;
                const int e = find_edge(x, y, s);
                if (e < 0) return false;
                b2[static_cast<size_t>(e) * static_cast<size_t>(F) + static_cast<size_t>(f)] =
                    static_cast<int8_t>(
                        b2[static_cast<size_t>(e) * static_cast<size_t>(F) + static_cast<size_t>(f)] + s);
            }
        }
        return true;
    }

    ChainComplexCheck verify_chain_complex() const noexcept {
        ChainComplexCheck chk{};
        const int V = num_v;
        const int E = num_e();
        const int F = num_f();
        for (int v = 0; v < V; ++v) {
            for (int f = 0; f < F; ++f) {
                int64_t acc = 0;
                for (int e = 0; e < E; ++e) {
                    acc += static_cast<int64_t>(b1[static_cast<size_t>(v) * static_cast<size_t>(E) + static_cast<size_t>(e)]) *
                           static_cast<int64_t>(b2[static_cast<size_t>(e) * static_cast<size_t>(F) + static_cast<size_t>(f)]);
                }
                if (acc != 0) {
                    ++chk.nonzero_entries;
                    const int64_t ab = acc < 0 ? -acc : acc;
                    if (ab > chk.max_abs_entry) chk.max_abs_entry = ab;
                }
            }
        }
        chk.exact_zero = (chk.nonzero_entries == 0);
        return chk;
    }
};

// Column-pivoted Householder QR basis & least-squares factor for A (m x n).
struct RankRevealingQR {
    int m = 0;
    int n = 0;
    int rank = 0;
    std::vector<double> Q;    // m x m (column-major: Q[col * m + row])
    std::vector<double> R;    // m x n (column-major: R[col * m + row])
    std::vector<int> col_piv; // length n

    bool factorize_row_major(int rows, int cols, const std::vector<double>& A_rm, double rel_tol = 1e-11) {
        m = rows;
        n = cols;
        rank = 0;
        if (m <= 0 || n < 0) return false;

        Q.assign(static_cast<size_t>(m) * static_cast<size_t>(m), 0.0);
        for (int i = 0; i < m; ++i) {
            Q[static_cast<size_t>(i) * static_cast<size_t>(m) + static_cast<size_t>(i)] = 1.0;
        }
        R.assign(static_cast<size_t>(m) * static_cast<size_t>(n), 0.0);
        col_piv.resize(static_cast<size_t>(n));
        if (n == 0) return true;

        std::vector<double> col_norm2(static_cast<size_t>(n), 0.0);
        double max_norm2 = 0.0;
        for (int j = 0; j < n; ++j) {
            col_piv[static_cast<size_t>(j)] = j;
            double s = 0.0;
            for (int i = 0; i < m; ++i) {
                const double val = A_rm[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)];
                R[static_cast<size_t>(j) * static_cast<size_t>(m) + static_cast<size_t>(i)] = val;
                s += val * val;
            }
            col_norm2[static_cast<size_t>(j)] = s;
            if (s > max_norm2) max_norm2 = s;
        }

        const double max_norm = std::sqrt(max_norm2);
        const double tol = rel_tol * std::max(1.0, max_norm);
        const double tol2 = tol * tol;
        const int kmax = std::min(m, n);
        std::vector<double> v(static_cast<size_t>(m), 0.0);

        for (int k = 0; k < kmax; ++k) {
            int piv = k;
            double best = col_norm2[static_cast<size_t>(k)];
            for (int j = k + 1; j < n; ++j) {
                if (col_norm2[static_cast<size_t>(j)] > best) {
                    best = col_norm2[static_cast<size_t>(j)];
                    piv = j;
                }
            }
            if (best <= tol2) {
                break;
            }
            if (piv != k) {
                std::swap(col_piv[static_cast<size_t>(k)], col_piv[static_cast<size_t>(piv)]);
                std::swap(col_norm2[static_cast<size_t>(k)], col_norm2[static_cast<size_t>(piv)]);
                for (int i = 0; i < m; ++i) {
                    std::swap(
                        R[static_cast<size_t>(k) * static_cast<size_t>(m) + static_cast<size_t>(i)],
                        R[static_cast<size_t>(piv) * static_cast<size_t>(m) + static_cast<size_t>(i)]);
                }
            }

            // Householder vector on R[k:m, k]
            double norm_x2 = 0.0;
            for (int i = k; i < m; ++i) {
                const double xi = R[static_cast<size_t>(k) * static_cast<size_t>(m) + static_cast<size_t>(i)];
                v[static_cast<size_t>(i)] = xi;
                norm_x2 += xi * xi;
            }
            const double norm_x = std::sqrt(norm_x2);
            if (norm_x <= tol) {
                break;
            }
            const double sign = (v[static_cast<size_t>(k)] >= 0.0) ? 1.0 : -1.0;
            v[static_cast<size_t>(k)] += sign * norm_x;

            double vtv = 0.0;
            for (int i = k; i < m; ++i) {
                vtv += v[static_cast<size_t>(i)] * v[static_cast<size_t>(i)];
            }
            if (vtv <= 1e-300) break;
            const double beta = 2.0 / vtv;

            // Apply (I - beta v v^T) from left to R[k:m, k:n]
            for (int j = k; j < n; ++j) {
                double dot = 0.0;
                for (int i = k; i < m; ++i) {
                    dot += v[static_cast<size_t>(i)] *
                           R[static_cast<size_t>(j) * static_cast<size_t>(m) + static_cast<size_t>(i)];
                }
                const double scale = beta * dot;
                for (int i = k; i < m; ++i) {
                    R[static_cast<size_t>(j) * static_cast<size_t>(m) + static_cast<size_t>(i)] -=
                        scale * v[static_cast<size_t>(i)];
                }
            }
            // Enforce exact zeros below diagonal
            R[static_cast<size_t>(k) * static_cast<size_t>(m) + static_cast<size_t>(k)] = -sign * norm_x;
            for (int i = k + 1; i < m; ++i) {
                R[static_cast<size_t>(k) * static_cast<size_t>(m) + static_cast<size_t>(i)] = 0.0;
            }

            // Accumulate Q <- Q * (I - beta v v^T)
            for (int i = 0; i < m; ++i) {
                double dot = 0.0;
                for (int r = k; r < m; ++r) {
                    dot += Q[static_cast<size_t>(r) * static_cast<size_t>(m) + static_cast<size_t>(i)] *
                           v[static_cast<size_t>(r)];
                }
                const double scale = beta * dot;
                for (int r = k; r < m; ++r) {
                    Q[static_cast<size_t>(r) * static_cast<size_t>(m) + static_cast<size_t>(i)] -=
                        scale * v[static_cast<size_t>(r)];
                }
            }

            // Recompute trailing column norms cleanly to avoid cancellation
            for (int j = k + 1; j < n; ++j) {
                double s = 0.0;
                for (int i = k + 1; i < m; ++i) {
                    const double val = R[static_cast<size_t>(j) * static_cast<size_t>(m) + static_cast<size_t>(i)];
                    s += val * val;
                }
                col_norm2[static_cast<size_t>(j)] = s;
            }
            rank = k + 1;
        }
        return true;
    }

    // Projects b (length m) onto im(A), returning proj (length m) and
    // minimum-norm basic least-squares solution x (length n).
    void project_and_solve(const double* b, double* proj, double* x) const noexcept {
        for (int i = 0; i < m; ++i) proj[i] = 0.0;
        for (int j = 0; j < n; ++j) x[j] = 0.0;
        if (rank == 0) return;

        // c_k = Q[:, k]^T b, proj = sum_{k<rank} c_k Q[:, k]
        // Stack buffer for common sizes, fallback not needed if we compute in two passes or tiny vector
        std::vector<double> c(static_cast<size_t>(rank), 0.0);
        for (int k = 0; k < rank; ++k) {
            const double* qcol = &Q[static_cast<size_t>(k) * static_cast<size_t>(m)];
            double dot = 0.0;
            for (int i = 0; i < m; ++i) dot += qcol[i] * b[i];
            c[static_cast<size_t>(k)] = dot;
            for (int i = 0; i < m; ++i) proj[i] += dot * qcol[i];
        }

        // Back-substitution on R[0:rank, 0:rank] y = c
        std::vector<double> y(static_cast<size_t>(rank), 0.0);
        for (int k = rank - 1; k >= 0; --k) {
            double rhs = c[static_cast<size_t>(k)];
            for (int j = k + 1; j < rank; ++j) {
                rhs -= R[static_cast<size_t>(j) * static_cast<size_t>(m) + static_cast<size_t>(k)] *
                       y[static_cast<size_t>(j)];
            }
            const double diag = R[static_cast<size_t>(k) * static_cast<size_t>(m) + static_cast<size_t>(k)];
            y[static_cast<size_t>(k)] = (std::abs(diag) > 1e-15) ? (rhs / diag) : 0.0;
        }
        for (int k = 0; k < rank; ++k) {
            x[col_piv[static_cast<size_t>(k)]] = y[static_cast<size_t>(k)];
        }
    }
};

struct HodgeDecomposition {
    std::vector<double> f;
    std::vector<double> f_grad;
    std::vector<double> f_curl;
    std::vector<double> h;
    std::vector<double> u;     // vertex potential (f_grad = B1^T u)
    std::vector<double> v;     // face potential (f_curl = B2 v)
    std::vector<double> div_f; // B1 f
    std::vector<double> l1_h;  // L1 h = (B1^T B1 + B2 B2^T) h

    double norm2_f = 0.0;
    double norm2_grad = 0.0;
    double norm2_curl = 0.0;
    double norm2_h = 0.0;

    double frac_grad = 0.0;
    double frac_curl = 0.0;
    double frac_harm = 0.0;
    double frac_thrash = 0.0; // frac_curl + frac_harm

    double inner_grad_curl = 0.0;
    double inner_grad_h = 0.0;
    double inner_curl_h = 0.0;
    double pythagorean_err = 0.0;
    double div_linf = 0.0;
    double l1_h_linf = 0.0;
    double recon_linf = 0.0;
};

struct HodgeDecOperator {
    SimplicialComplex complex;
    ChainComplexCheck chain_check;
    RankRevealingQR qr_b1t; // E x V
    RankRevealingQR qr_b2;  // E x F
    int betti_1 = 0;
    bool ready = false;

    static double dot(const std::vector<double>& a, const std::vector<double>& b) noexcept {
        double s = 0.0;
        const size_t n = a.size();
        for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
        return s;
    }

    bool prepare(SimplicialComplex c) {
        ready = false;
        if (!c.build_boundary_matrices()) return false;
        chain_check = c.verify_chain_complex();
        if (!chain_check.exact_zero) return false;

        const int V = c.num_v;
        const int E = c.num_e();
        const int F = c.num_f();

        std::vector<double> b1t(static_cast<size_t>(E) * static_cast<size_t>(V), 0.0);
        for (int v = 0; v < V; ++v) {
            for (int e = 0; e < E; ++e) {
                b1t[static_cast<size_t>(e) * static_cast<size_t>(V) + static_cast<size_t>(v)] =
                    static_cast<double>(c.b1[static_cast<size_t>(v) * static_cast<size_t>(E) + static_cast<size_t>(e)]);
            }
        }
        std::vector<double> b2d(static_cast<size_t>(E) * static_cast<size_t>(F), 0.0);
        for (int i = 0; i < E * F; ++i) {
            b2d[static_cast<size_t>(i)] = static_cast<double>(c.b2[static_cast<size_t>(i)]);
        }

        if (!qr_b1t.factorize_row_major(E, V, b1t)) return false;
        if (!qr_b2.factorize_row_major(E, F, b2d)) return false;

        betti_1 = E - qr_b1t.rank - qr_b2.rank;
        complex = std::move(c);
        ready = true;
        return true;
    }

    // Apply B1 x (V-vector)
    void apply_b1(const std::vector<double>& x, std::vector<double>& out) const {
        const int V = complex.num_v;
        const int E = complex.num_e();
        out.assign(static_cast<size_t>(V), 0.0);
        for (int v = 0; v < V; ++v) {
            double s = 0.0;
            const size_t row = static_cast<size_t>(v) * static_cast<size_t>(E);
            for (int e = 0; e < E; ++e) {
                const int8_t coef = complex.b1[row + static_cast<size_t>(e)];
                if (coef != 0) s += static_cast<double>(coef) * x[static_cast<size_t>(e)];
            }
            out[static_cast<size_t>(v)] = s;
        }
    }

    // Apply B1^T y (E-vector)
    void apply_b1t(const std::vector<double>& y, std::vector<double>& out) const {
        const int E = complex.num_e();
        out.assign(static_cast<size_t>(E), 0.0);
        for (int e = 0; e < E; ++e) {
            const Edge ed = complex.edges[static_cast<size_t>(e)];
            out[static_cast<size_t>(e)] = y[static_cast<size_t>(ed.v)] - y[static_cast<size_t>(ed.u)];
        }
    }

    // Apply B2^T x (F-vector)
    void apply_b2t(const std::vector<double>& x, std::vector<double>& out) const {
        const int E = complex.num_e();
        const int F = complex.num_f();
        out.assign(static_cast<size_t>(F), 0.0);
        for (int e = 0; e < E; ++e) {
            const double xe = x[static_cast<size_t>(e)];
            const size_t row = static_cast<size_t>(e) * static_cast<size_t>(F);
            for (int f = 0; f < F; ++f) {
                const int8_t coef = complex.b2[row + static_cast<size_t>(f)];
                if (coef != 0) out[static_cast<size_t>(f)] += static_cast<double>(coef) * xe;
            }
        }
    }

    // Apply B2 z (E-vector)
    void apply_b2(const std::vector<double>& z, std::vector<double>& out) const {
        const int E = complex.num_e();
        const int F = complex.num_f();
        out.assign(static_cast<size_t>(E), 0.0);
        for (int e = 0; e < E; ++e) {
            double s = 0.0;
            const size_t row = static_cast<size_t>(e) * static_cast<size_t>(F);
            for (int f = 0; f < F; ++f) {
                const int8_t coef = complex.b2[row + static_cast<size_t>(f)];
                if (coef != 0) s += static_cast<double>(coef) * z[static_cast<size_t>(f)];
            }
            out[static_cast<size_t>(e)] = s;
        }
    }

    // Apply 1-form Hodge Laplacian L1 x = B1^T B1 x + B2 B2^T x
    void apply_l1(const std::vector<double>& x, std::vector<double>& out) const {
        std::vector<double> d, g, c, w;
        apply_b1(x, d);
        apply_b1t(d, g);
        apply_b2t(x, c);
        apply_b2(c, w);
        const size_t E = x.size();
        out.resize(E);
        for (size_t i = 0; i < E; ++i) out[i] = g[i] + w[i];
    }

    HodgeDecomposition decompose(const std::vector<double>& flow) const {
        HodgeDecomposition out{};
        const int V = complex.num_v;
        const int E = complex.num_e();
        const int F = complex.num_f();
        if (!ready || static_cast<int>(flow.size()) != E) return out;

        out.f = flow;
        out.f_grad.assign(static_cast<size_t>(E), 0.0);
        out.f_curl.assign(static_cast<size_t>(E), 0.0);
        out.h.assign(static_cast<size_t>(E), 0.0);
        out.u.assign(static_cast<size_t>(V), 0.0);
        out.v.assign(static_cast<size_t>(F), 0.0);

        qr_b1t.project_and_solve(flow.data(), out.f_grad.data(), out.u.data());
        if (F > 0) {
            qr_b2.project_and_solve(flow.data(), out.f_curl.data(), out.v.data());
        }

        double max_recon = 0.0;
        for (int e = 0; e < E; ++e) {
            const size_t i = static_cast<size_t>(e);
            out.h[i] = flow[i] - out.f_grad[i] - out.f_curl[i];
            const double re = std::abs(flow[i] - (out.f_grad[i] + out.f_curl[i] + out.h[i]));
            if (re > max_recon) max_recon = re;
        }
        out.recon_linf = max_recon;

        out.norm2_f = dot(out.f, out.f);
        out.norm2_grad = dot(out.f_grad, out.f_grad);
        out.norm2_curl = dot(out.f_curl, out.f_curl);
        out.norm2_h = dot(out.h, out.h);

        const double denom = out.norm2_f > 1e-30 ? out.norm2_f : 1.0;
        out.frac_grad = out.norm2_grad / denom;
        out.frac_curl = out.norm2_curl / denom;
        out.frac_harm = out.norm2_h / denom;
        out.frac_thrash = out.frac_curl + out.frac_harm;

        out.inner_grad_curl = dot(out.f_grad, out.f_curl);
        out.inner_grad_h = dot(out.f_grad, out.h);
        out.inner_curl_h = dot(out.f_curl, out.h);
        out.pythagorean_err =
            std::abs(out.norm2_f - (out.norm2_grad + out.norm2_curl + out.norm2_h)) / std::max(1.0, out.norm2_f);

        apply_b1(out.f, out.div_f);
        for (double val : out.div_f) {
            const double a = std::abs(val);
            if (a > out.div_linf) out.div_linf = a;
        }

        apply_l1(out.h, out.l1_h);
        for (double val : out.l1_h) {
            const double a = std::abs(val);
            if (a > out.l1_h_linf) out.l1_h_linf = a;
        }
        return out;
    }

    // Fast audit-only path: computes f_grad, f_curl, h and fractions without
    // allocating/computing potentials or L1 diagnostics (zero heap alloc when
    // caller provides scratch buffers of size E).
    struct FastAuditResult {
        double norm2_f = 0.0;
        double norm2_grad = 0.0;
        double norm2_curl = 0.0;
        double norm2_h = 0.0;
        double frac_grad = 0.0;
        double frac_curl = 0.0;
        double frac_harm = 0.0;
        double frac_thrash = 0.0;
        double div_linf = 0.0;
    };

    FastAuditResult audit_fast(const double* flow, double* work_grad, double* work_curl, double* work_div) const noexcept {
        FastAuditResult r{};
        const int V = complex.num_v;
        const int E = complex.num_e();
        if (!ready) return r;

        for (int e = 0; e < E; ++e) {
            work_grad[e] = 0.0;
            work_curl[e] = 0.0;
        }
        for (int k = 0; k < qr_b1t.rank; ++k) {
            const double* qcol = &qr_b1t.Q[static_cast<size_t>(k) * static_cast<size_t>(E)];
            double c = 0.0;
            for (int e = 0; e < E; ++e) c += qcol[e] * flow[e];
            r.norm2_grad += c * c;
            for (int e = 0; e < E; ++e) work_grad[e] += c * qcol[e];
        }
        for (int k = 0; k < qr_b2.rank; ++k) {
            const double* qcol = &qr_b2.Q[static_cast<size_t>(k) * static_cast<size_t>(E)];
            double c = 0.0;
            for (int e = 0; e < E; ++e) c += qcol[e] * flow[e];
            r.norm2_curl += c * c;
            for (int e = 0; e < E; ++e) work_curl[e] += c * qcol[e];
        }
        for (int e = 0; e < E; ++e) {
            const double fe = flow[e];
            const double he = fe - work_grad[e] - work_curl[e];
            r.norm2_f += fe * fe;
            r.norm2_h += he * he;
        }
        for (int v = 0; v < V; ++v) work_div[v] = 0.0;
        for (int e = 0; e < E; ++e) {
            const Edge ed = complex.edges[static_cast<size_t>(e)];
            work_div[ed.u] -= flow[e];
            work_div[ed.v] += flow[e];
        }
        for (int v = 0; v < V; ++v) {
            const double a = std::abs(work_div[v]);
            if (a > r.div_linf) r.div_linf = a;
        }
        const double denom = r.norm2_f > 1e-30 ? r.norm2_f : 1.0;
        r.frac_grad = r.norm2_grad / denom;
        r.frac_curl = r.norm2_curl / denom;
        r.frac_harm = r.norm2_h / denom;
        r.frac_thrash = r.frac_curl + r.frac_harm;
        return r;
    }
};

// ---- 5 Standard Simplicial Complexes (+ capped annulus control) ----

inline SimplicialComplex make_annulus_k6() {
    SimplicialComplex c;
    c.name = "annulus_k6";
    c.num_v = 12; // inner 0..5, outer 6..11
    for (int i = 0; i < 6; ++i) {
        const int next = (i + 1) % 6;
        c.edges.push_back({i, next});
        c.edges.push_back({6 + i, 6 + next});
        c.edges.push_back({i, 6 + i});
        c.edges.push_back({i, 6 + next});
    }
    for (int i = 0; i < 6; ++i) {
        const int next = (i + 1) % 6;
        c.faces.push_back({i, next, 6 + next});
        c.faces.push_back({i, 6 + next, 6 + i});
    }
    c.build_boundary_matrices();
    return c;
}

inline SimplicialComplex make_annulus_k6_capped() {
    SimplicialComplex c = make_annulus_k6();
    c.name = "annulus_k6_capped";
    // Cap inner hexagon with 3 chord edges + 4 triangles -> beta_1 = 0
    c.edges.push_back({0, 2});
    c.edges.push_back({0, 3});
    c.edges.push_back({0, 4});
    c.faces.push_back({0, 1, 2});
    c.faces.push_back({0, 2, 3});
    c.faces.push_back({0, 3, 4});
    c.faces.push_back({0, 4, 5});
    c.build_boundary_matrices();
    return c;
}

inline SimplicialComplex make_punctured_torus_3x3() {
    SimplicialComplex c;
    c.name = "punctured_torus_3x3";
    c.num_v = 9;
    auto id = [](int r, int col) { return 3 * (r % 3) + (col % 3); };
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
            c.edges.push_back({id(r, col), id(r, col + 1)});
            c.edges.push_back({id(r, col), id(r + 1, col)});
            c.edges.push_back({id(r, col), id(r + 1, col + 1)});
        }
    }
    int fcount = 0;
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
            c.faces.push_back({id(r, col), id(r, col + 1), id(r + 1, col + 1)});
            ++fcount;
            if (fcount < 17) {
                c.faces.push_back({id(r, col), id(r + 1, col + 1), id(r + 1, col)});
                ++fcount;
            }
        }
    }
    c.build_boundary_matrices();
    return c;
}

inline SimplicialComplex make_core_v8_4tier_migration() {
    SimplicialComplex c;
    c.name = "core_v8_4tier_migration";
    // 0:XTX_0 1:XTX_1 2:ProVII_0 3:ProVII_1 4:CCD0_0 5:CCD0_1 6:NVMe_0 7:NVMe_1
    // 8:OCuLink_Br 9:PCIe_Root
    c.num_v = 10;
    c.edges = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7}, // 0..3 intra-tier
        {0, 8}, {1, 8}, {2, 8}, {3, 8}, // 4..7 OCuLink bridge
        {4, 9}, {5, 9}, {6, 9}, {7, 9}, // 8..11 PCIe root
        {0, 2}, {1, 3}, {2, 4}, {3, 5}, // 12..15 inter-tier forward
        {4, 6}, {5, 7}, {8, 9}, {0, 6}, // 16..19 inter-tier / carousel
    };
    c.faces = {
        {0, 1, 8},
        {2, 3, 8},
        {4, 5, 9},
        {6, 7, 9},
        {0, 2, 8},
    };
    c.build_boundary_matrices();
    return c;
}

inline SimplicialComplex make_filled_disk_b0() {
    SimplicialComplex c;
    c.name = "filled_disk_b0";
    c.num_v = 5;
    c.edges = {
        {0, 1}, {0, 2}, {0, 3}, {0, 4},
        {1, 2}, {2, 3}, {3, 4}, {4, 1},
    };
    c.faces = {
        {0, 1, 2},
        {0, 2, 3},
        {0, 3, 4},
        {0, 4, 1},
    };
    c.build_boundary_matrices();
    return c;
}

inline SimplicialComplex make_tetra_surface() {
    SimplicialComplex c;
    c.name = "tetra_surface";
    c.num_v = 4;
    c.edges = {
        {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3},
    };
    // Outward-oriented boundary of tetrahedron: sum of 4 faces is 0 -> rank(B2)=3
    c.faces = {
        {0, 1, 2},
        {0, 2, 3},
        {0, 3, 1},
        {1, 3, 2},
    };
    c.build_boundary_matrices();
    return c;
}

// ============================================================================
// Pillar 2 — ZOOM31-2: Exact O(n) Weighted PAVA Isotonic Calibrator
// ============================================================================

static constexpr size_t kPavaDefaultMinCalSamples = 500u;

// Zero-heap-alloc block record for stack-based Pool Adjacent Violators.
struct PavaBlock {
    double sum_wy = 0.0;
    double sum_w = 0.0;
    double x_lo = 0.0;
    double x_hi = 0.0;
    size_t start = 0;
    size_t count = 0;

    double mean() const noexcept { return sum_wy / sum_w; }
};

// Compact 24-byte block for ultra-fast pre-sorted strictly-increasing-x PAVA.
struct PavaCompactBlock {
    double sum_wy = 0.0;
    double sum_w = 0.0;
    uint32_t start = 0;
    uint32_t count = 0;
};

// Exact O(n) weighted PAVA on pre-sorted (x[0] <= x[1] <= ... <= x[n-1]) data.
// ZERO heap allocations; caller supplies block_buf of capacity >= n.
// Handles ties in x exactly by pooling adjacent equal-x points into one block.
inline bool pava_fit_sorted_noalloc(
    const double* x,
    const double* y,
    const double* w,
    size_t n,
    PavaBlock* block_buf,
    size_t block_cap,
    double* out_yhat,
    size_t* out_num_blocks = nullptr) noexcept {
    if (n == 0) {
        if (out_num_blocks) *out_num_blocks = 0;
        return true;
    }
    if (!x || !y || !block_buf || !out_yhat || block_cap < n) return false;

    size_t top = 0;
    for (size_t i = 0; i < n; ++i) {
        const double wi = w ? w[i] : 1.0;
        if (!(wi > 0.0) || !std::isfinite(wi) || !std::isfinite(y[i]) || !std::isfinite(x[i])) {
            return false;
        }
        if (i > 0 && x[i] < x[i - 1]) return false;

        block_buf[top].sum_wy = wi * y[i];
        block_buf[top].sum_w = wi;
        block_buf[top].x_lo = x[i];
        block_buf[top].x_hi = x[i];
        block_buf[top].start = i;
        block_buf[top].count = 1u;
        ++top;

        // Pool equal-x ties unconditionally, and pool monotonicity violators.
        while (top >= 2u) {
            PavaBlock& prev = block_buf[top - 2u];
            const PavaBlock& curr = block_buf[top - 1u];
            const bool tied_x = (prev.x_hi == curr.x_lo);
            const bool violated = (prev.sum_wy * curr.sum_w > curr.sum_wy * prev.sum_w);
            if (!tied_x && !violated) break;
            prev.sum_wy += curr.sum_wy;
            prev.sum_w += curr.sum_w;
            prev.x_hi = curr.x_hi;
            prev.count += curr.count;
            --top;
        }
    }

    for (size_t b = 0; b < top; ++b) {
        const double val = block_buf[b].mean();
        const size_t s = block_buf[b].start;
        const size_t e = s + block_buf[b].count;
        for (size_t i = s; i < e; ++i) {
            out_yhat[i] = val;
        }
    }
    if (out_num_blocks) *out_num_blocks = top;
    return true;
}

// Fast-path zero-alloc O(n) PAVA for pre-sorted arrays with unit or positive weights
// where caller guarantees no equal-x ties (or handles ties prior to calling).
inline size_t pava_fit_sorted_fast_noalloc(
    const double* y,
    const double* w,
    size_t n,
    PavaCompactBlock* stack_buf,
    double* out_yhat) noexcept {
    if (n == 0) return 0u;
    size_t top = 0u;
    if (w) {
        for (size_t i = 0; i < n; ++i) {
            const double wi = w[i];
            double swy = wi * y[i];
            double sw = wi;
            uint32_t st = static_cast<uint32_t>(i);
            uint32_t cnt = 1u;
            while (top > 0u) {
                const PavaCompactBlock& prev = stack_buf[top - 1u];
                if (prev.sum_wy * sw <= swy * prev.sum_w) break;
                swy += prev.sum_wy;
                sw += prev.sum_w;
                st = prev.start;
                cnt += prev.count;
                --top;
            }
            stack_buf[top++] = PavaCompactBlock{swy, sw, st, cnt};
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            double swy = y[i];
            double sw = 1.0;
            uint32_t st = static_cast<uint32_t>(i);
            uint32_t cnt = 1u;
            while (top > 0u) {
                const PavaCompactBlock& prev = stack_buf[top - 1u];
                if (prev.sum_wy * sw <= swy * prev.sum_w) break;
                swy += prev.sum_wy;
                sw += prev.sum_w;
                st = prev.start;
                cnt += prev.count;
                --top;
            }
            stack_buf[top++] = PavaCompactBlock{swy, sw, st, cnt};
        }
    }
    for (size_t b = 0; b < top; ++b) {
        const double val = stack_buf[b].sum_wy / stack_buf[b].sum_w;
        const size_t s = stack_buf[b].start;
        const size_t e = s + stack_buf[b].count;
        for (size_t i = s; i < e; ++i) out_yhat[i] = val;
    }
    return top;
}

struct PavaKktReport {
    bool optimal = false;
    double max_stat_err = 0.0;
    double min_dual_lam = 0.0;
    double max_comp_slack = 0.0;
    double max_primal_viol = 0.0;
};

// Exact KKT optimality verifier for weighted isotonic regression (grouped on tied x).
inline PavaKktReport check_pava_kkt(
    const double* x,
    const double* y,
    const double* w,
    const double* yhat,
    size_t n,
    double tol = 1e-12) noexcept {
    PavaKktReport r{};
    if (n == 0) {
        r.optimal = true;
        return r;
    }

    // Group tied x values cleanly (primal check ensures yhat is constant on ties)
    std::vector<double> gw, gy, gz;
    gw.reserve(n);
    gy.reserve(n);
    gz.reserve(n);
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        double sw = w ? w[i] : 1.0;
        double swy = sw * y[i];
        const double zi = yhat[i];
        while (j < n && x[j] == x[i]) {
            const double tie_diff = std::abs(yhat[j] - zi);
            if (tie_diff > r.max_primal_viol) r.max_primal_viol = tie_diff;
            const double wj = w ? w[j] : 1.0;
            sw += wj;
            swy += wj * y[j];
            ++j;
        }
        gw.push_back(sw);
        gy.push_back(swy / sw);
        gz.push_back(zi);
        i = j;
    }

    const size_t m = gz.size();
    double lam = 0.0;
    r.min_dual_lam = 0.0;
    for (size_t k = 0; k < m; ++k) {
        const double gk = gw[k] * (gz[k] - gy[k]);
        if (k + 1u < m) {
            const double viol = gz[k] - gz[k + 1u];
            if (viol > r.max_primal_viol) r.max_primal_viol = viol;
            lam -= gk;
            if (lam < r.min_dual_lam) r.min_dual_lam = lam;
            const double cs = std::abs(lam * (gz[k] - gz[k + 1u]));
            if (cs > r.max_comp_slack) r.max_comp_slack = cs;
        } else {
            // Final stationarity residual: g_{m-1} - lam_{m-2} == sum_k g_k == 0
            r.max_stat_err = std::abs(gk - lam);
        }
    }
    r.optimal = (r.max_stat_err <= tol) &&
                (r.min_dual_lam >= -tol) &&
                (r.max_comp_slack <= tol) &&
                (r.max_primal_viol <= tol);
    return r;
}

// Finite-sample Hoeffding one-sided margin delta_n = sqrt(ln(1/conf_alpha)/(2*n)).
inline double conformal_hoeffding_margin(size_t n_eff, double conf_alpha = 0.05) noexcept {
    if (n_eff == 0u) return 1.0;
    const double a = std::clamp(conf_alpha, 1e-12, 0.999999);
    return std::sqrt(std::log(1.0 / a) / (2.0 * static_cast<double>(n_eff)));
}

struct CalibMetrics {
    double ece = 0.0;
    double brier = 0.0;
    double fsr = 0.0;       // empirical false-stop rate on stopped items (p >= thr)
    double stop_rate = 0.0; // fraction of items with p >= thr
    size_t stopped_n = 0;
    size_t false_stops = 0;
};

inline CalibMetrics evaluate_calibration(
    const double* probs,
    const double* labels,
    size_t n,
    double stop_threshold = 0.95,
    size_t num_bins = 15u) noexcept {
    CalibMetrics m{};
    if (n == 0u) return m;

    std::vector<double> bin_p(num_bins, 0.0);
    std::vector<double> bin_y(num_bins, 0.0);
    std::vector<size_t> bin_c(num_bins, 0u);

    double brier_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double p = std::clamp(probs[i], 0.0, 1.0);
        const double y = labels[i];
        const double d = p - y;
        brier_sum += d * d;

        size_t b = static_cast<size_t>(p * static_cast<double>(num_bins));
        if (b >= num_bins) b = num_bins - 1u;
        bin_p[b] += p;
        bin_y[b] += y;
        bin_c[b] += 1u;

        if (p >= stop_threshold) {
            ++m.stopped_n;
            if (y < 0.5) ++m.false_stops;
        }
    }

    double ece_sum = 0.0;
    for (size_t b = 0; b < num_bins; ++b) {
        if (bin_c[b] > 0u) {
            const double inv = 1.0 / static_cast<double>(bin_c[b]);
            const double mp = bin_p[b] * inv;
            const double my = bin_y[b] * inv;
            ece_sum += (static_cast<double>(bin_c[b]) / static_cast<double>(n)) * std::abs(mp - my);
        }
    }
    m.ece = ece_sum;
    m.brier = brier_sum / static_cast<double>(n);
    m.stop_rate = static_cast<double>(m.stopped_n) / static_cast<double>(n);
    m.fsr = (m.stopped_n > 0u) ? (static_cast<double>(m.false_stops) / static_cast<double>(m.stopped_n)) : 0.0;
    return m;
}

inline double safe_logit(double p) noexcept {
    const double pc = std::clamp(p, 1e-6, 1.0 - 1e-6);
    return std::log(pc / (1.0 - pc));
}

inline double sigmoid(double z) noexcept {
    if (z >= 0.0) {
        const double ez = std::exp(-z);
        return 1.0 / (1.0 + ez);
    }
    const double ez = std::exp(z);
    return ez / (1.0 + ez);
}

// 1-parameter Temperature scaling baseline: sigma(logit(s) / T).
struct TempScaler {
    double temp = 1.0;

    void fit(const std::vector<double>& scores, const std::vector<double>& labels) noexcept {
        const size_t n = scores.size();
        if (n == 0u) return;
        double log_t = 0.0;
        for (int it = 0; it < 40; ++it) {
            const double inv_t = std::exp(-log_t);
            double grad = 0.0;
            double hess = 1e-6;
            for (size_t i = 0; i < n; ++i) {
                const double z = safe_logit(scores[i]);
                const double p = sigmoid(z * inv_t);
                const double dz_dlogt = -z * inv_t;
                grad += (p - labels[i]) * dz_dlogt;
                hess += p * (1.0 - p) * dz_dlogt * dz_dlogt;
            }
            const double step = std::clamp(grad / hess, -1.0, 1.0);
            log_t = std::clamp(log_t - step, -4.0, 4.0);
            if (std::abs(step) < 1e-9) break;
        }
        temp = std::exp(log_t);
    }

    double predict(double s) const noexcept {
        return sigmoid(safe_logit(s) / temp);
    }
};

// 2-parameter Platt logistic regression baseline: sigma(a * logit(s) + b).
struct PlattScaler {
    double a = 1.0;
    double b = 0.0;

    void fit(const std::vector<double>& scores, const std::vector<double>& labels) noexcept {
        const size_t n = scores.size();
        if (n == 0u) return;
        a = 1.0;
        b = 0.0;
        for (int it = 0; it < 50; ++it) {
            double g0 = 0.0, g1 = 0.0;
            double h00 = 1e-6, h01 = 0.0, h11 = 1e-6;
            for (size_t i = 0; i < n; ++i) {
                const double x = safe_logit(scores[i]);
                const double p = sigmoid(a * x + b);
                const double d = p - labels[i];
                const double wt = p * (1.0 - p);
                g0 += d * x;
                g1 += d;
                h00 += wt * x * x;
                h01 += wt * x;
                h11 += wt;
            }
            const double det = h00 * h11 - h01 * h01;
            if (std::abs(det) < 1e-18) break;
            const double da = (h11 * g0 - h01 * g1) / det;
            const double db = (-h01 * g0 + h00 * g1) / det;
            a = std::clamp(a - std::clamp(da, -2.0, 2.0), -20.0, 20.0);
            b = std::clamp(b - std::clamp(db, -2.0, 2.0), -20.0, 20.0);
            if (std::abs(da) + std::abs(db) < 1e-9) break;
        }
    }

    double predict(double s) const noexcept {
        return sigmoid(a * safe_logit(s) + b);
    }
};

struct PavaCalibrator {
    std::vector<double> knots_hi;
    std::vector<double> values;
    std::vector<size_t> counts;
    size_t n_cal = 0;
    size_t min_cal_samples = kPavaDefaultMinCalSamples;
    bool small_sample_warn = false;
    bool using_platt_fallback = false;
    double conformal_alpha = 0.05;
    double global_delta_n = 0.0;
    PlattScaler platt_fallback{};

    bool fit(
        const std::vector<double>& scores,
        const std::vector<double>& labels,
        const std::vector<double>& weights = {},
        bool enable_small_sample_fallback = false,
        size_t min_samples = kPavaDefaultMinCalSamples,
        double conf_alpha = 0.05) {
        const size_t n = scores.size();
        if (n == 0u || labels.size() != n) return false;
        if (!weights.empty() && weights.size() != n) return false;

        n_cal = n;
        min_cal_samples = min_samples;
        conformal_alpha = conf_alpha;
        small_sample_warn = (n < min_cal_samples);
        global_delta_n = conformal_hoeffding_margin(n, conf_alpha);
        using_platt_fallback = false;

        if (small_sample_warn && enable_small_sample_fallback) {
            platt_fallback.fit(scores, labels);
            using_platt_fallback = true;
            knots_hi.clear();
            values.clear();
            counts.clear();
            return true;
        }

        std::vector<size_t> order(n);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](size_t ia, size_t ib) {
            return scores[ia] < scores[ib];
        });

        std::vector<double> sx(n), sy(n), sw(n), yhat(n);
        for (size_t i = 0; i < n; ++i) {
            const size_t idx = order[i];
            sx[i] = scores[idx];
            sy[i] = labels[idx];
            sw[i] = weights.empty() ? 1.0 : weights[idx];
        }

        std::vector<PavaBlock> blocks(n);
        size_t nb = 0u;
        if (!pava_fit_sorted_noalloc(sx.data(), sy.data(), sw.data(), n, blocks.data(), n, yhat.data(), &nb)) {
            return false;
        }

        knots_hi.resize(nb);
        values.resize(nb);
        counts.resize(nb);
        for (size_t b = 0; b < nb; ++b) {
            knots_hi[b] = blocks[b].x_hi;
            values[b] = blocks[b].mean();
            counts[b] = blocks[b].count;
        }
        return true;
    }

    double predict(double score) const noexcept {
        if (using_platt_fallback) return platt_fallback.predict(score);
        if (values.empty()) return score;
        const auto it = std::lower_bound(knots_hi.begin(), knots_hi.end(), score);
        if (it == knots_hi.end()) return values.back();
        const size_t idx = static_cast<size_t>(it - knots_hi.begin());
        return values[idx];
    }

    // Conservative prediction subtracting finite-sample conformal margin +delta_n.
    double predict_conservative(double score, double conf_alpha = 0.05) const noexcept {
        if (using_platt_fallback) {
            return std::max(0.0, platt_fallback.predict(score) - global_delta_n);
        }
        if (values.empty()) return 0.0;
        const auto it = std::lower_bound(knots_hi.begin(), knots_hi.end(), score);
        const size_t idx = (it == knots_hi.end()) ? (values.size() - 1u) : static_cast<size_t>(it - knots_hi.begin());
        const double delta = conformal_hoeffding_margin(counts[idx], conf_alpha);
        return std::max(0.0, values[idx] - delta);
    }
};

// ============================================================================
// Pillar 3 — ZOOM31-3: Exact Incremental D* Lite Replanner + Storm Guard
// ============================================================================

struct DirectedEdge {
    int to = 0;
    double cost = 1.0;
    int edge_id = 0;
};

struct EdgeUpdate {
    int u = 0;
    int v = 0;
    double new_cost = 1.0;
};

struct DirectedGraph {
    int num_v = 0;
    int num_e = 0;
    std::vector<std::vector<DirectedEdge>> succ;
    std::vector<std::vector<DirectedEdge>> pred; // stored as {from, cost, edge_id}

    void reset(int n_v) {
        num_v = n_v;
        num_e = 0;
        succ.assign(static_cast<size_t>(n_v), {});
        pred.assign(static_cast<size_t>(n_v), {});
    }

    int add_edge(int u, int v, double cost) {
        const int id = num_e++;
        succ[static_cast<size_t>(u)].push_back(DirectedEdge{v, cost, id});
        pred[static_cast<size_t>(v)].push_back(DirectedEdge{u, cost, id});
        return id;
    }

    // Returns true if edge existed and its cost actually changed.
    bool set_edge_cost(int u, int v, double new_cost, double* out_old_cost = nullptr) noexcept {
        bool found = false;
        bool changed = false;
        for (auto& e : succ[static_cast<size_t>(u)]) {
            if (e.to == v) {
                if (out_old_cost && !found) *out_old_cost = e.cost;
                if (e.cost != new_cost) {
                    e.cost = new_cost;
                    changed = true;
                }
                found = true;
                break;
            }
        }
        if (found && changed) {
            for (auto& e : pred[static_cast<size_t>(v)]) {
                if (e.to == u) {
                    e.cost = new_cost;
                    break;
                }
            }
        }
        return changed;
    }

    double get_edge_cost(int u, int v) const noexcept {
        for (const auto& e : succ[static_cast<size_t>(u)]) {
            if (e.to == v) return e.cost;
        }
        return std::numeric_limits<double>::infinity();
    }
};

inline DirectedGraph make_grid_mesh(int side, SplitMix64& rng) {
    DirectedGraph g;
    const int n = side * side;
    g.reset(n);
    auto id = [side](int r, int c) { return r * side + c; };
    const int seam = side / 2;
    const int dr[4] = {0, 0, -1, 1};
    const int dc[4] = {-1, 1, 0, 0};

    for (int r = 0; r < side; ++r) {
        for (int c = 0; c < side; ++c) {
            const int u = id(r, c);
            for (int d = 0; d < 4; ++d) {
                const int nr = r + dr[d];
                const int nc = c + dc[d];
                if (nr >= 0 && nr < side && nc >= 0 && nc < side) {
                    double w = static_cast<double>(1 + rng.randrange(5));
                    // OCuLink seam penalty between left and right halves
                    if ((c < seam && nc >= seam) || (c >= seam && nc < seam)) {
                        w += 2.0;
                    }
                    g.add_edge(u, id(nr, nc), w);
                }
            }
        }
    }
    return g;
}

inline double dijkstra_shortest_path(
    const DirectedGraph& g,
    int src,
    int dst,
    uint64_t* out_expansions = nullptr) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const int n = g.num_v;
    std::vector<double> dist(static_cast<size_t>(n), kInf);
    dist[static_cast<size_t>(src)] = 0.0;

    using Item = std::pair<double, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    pq.push({0.0, src});

    uint64_t exp = 0u;
    while (!pq.empty()) {
        const auto [du, u] = pq.top();
        pq.pop();
        if (du > dist[static_cast<size_t>(u)]) continue;
        ++exp;
        if (u == dst) break;
        for (const auto& e : g.succ[static_cast<size_t>(u)]) {
            if (!std::isfinite(e.cost)) continue;
            const double nd = du + e.cost;
            if (nd < dist[static_cast<size_t>(e.to)]) {
                dist[static_cast<size_t>(e.to)] = nd;
                pq.push({nd, e.to});
            }
        }
    }
    if (out_expansions) *out_expansions = exp;
    return dist[static_cast<size_t>(dst)];
}

struct DStarLiteKey {
    double k1 = std::numeric_limits<double>::infinity();
    double k2 = std::numeric_limits<double>::infinity();

    bool operator<(const DStarLiteKey& o) const noexcept {
        if (k1 != o.k1) return k1 < o.k1;
        return k2 < o.k2;
    }
    bool operator==(const DStarLiteKey& o) const noexcept {
        return k1 == o.k1 && k2 == o.k2;
    }
    bool operator!=(const DStarLiteKey& o) const noexcept {
        return !(*this == o);
    }
};

struct DStarLiteStats {
    uint64_t expansions = 0;
    uint64_t heap_pushes = 0;
    size_t changed_edges = 0;
    double changed_edge_frac = 0.0;
    bool used_storm_fallback = false;
    double shortest_cost = std::numeric_limits<double>::infinity();
};

class DStarLiteReplanner {
public:
    static constexpr double kDefaultStormThreshold = 0.05; // 5% simultaneous changed edges

    void init(
        DirectedGraph graph,
        int start,
        int goal,
        int grid_side = 0,
        double storm_threshold = kDefaultStormThreshold) {
        graph_ = std::move(graph);
        start_ = start;
        last_start_ = start;
        goal_ = goal;
        grid_side_ = grid_side;
        storm_threshold_ = storm_threshold;
        k_m_ = 0.0;

        constexpr double kInf = std::numeric_limits<double>::infinity();
        const int n = graph_.num_v;
        g_.assign(static_cast<size_t>(n), kInf);
        rhs_.assign(static_cast<size_t>(n), kInf);
        active_.assign(static_cast<size_t>(n), 0u);
        key_stamp_.assign(static_cast<size_t>(n), DStarLiteKey{kInf, kInf});
        pq_ = {};

        rhs_[static_cast<size_t>(goal_)] = 0.0;
        push_vertex(goal_, calculate_key(goal_));
        last_stats_ = DStarLiteStats{};
        compute_shortest_path(last_stats_);
        last_stats_.shortest_cost = g_[static_cast<size_t>(start_)];
    }

    const DirectedGraph& graph() const noexcept { return graph_; }
    const DStarLiteStats& last_stats() const noexcept { return last_stats_; }
    int start() const noexcept { return start_; }
    int goal() const noexcept { return goal_; }

    DStarLiteStats apply_updates(const std::vector<EdgeUpdate>& updates, int new_start = -1) {
        DStarLiteStats st{};
        const int eff_start = (new_start >= 0) ? new_start : start_;
        const bool start_moved = (eff_start != start_);
        if (start_moved) {
            k_m_ += heuristic(last_start_, eff_start);
            last_start_ = eff_start;
            start_ = eff_start;
        }

        std::vector<int> touched_u;
        touched_u.reserve(updates.size());
        size_t changed_count = 0u;
        for (const auto& up : updates) {
            if (graph_.set_edge_cost(up.u, up.v, up.new_cost)) {
                ++changed_count;
                touched_u.push_back(up.u);
            }
        }
        st.changed_edges = changed_count;
        st.changed_edge_frac =
            (graph_.num_e > 0) ? (static_cast<double>(changed_count) / static_cast<double>(graph_.num_e)) : 0.0;

        // Zero-change no-op check
        if (changed_count == 0u && !start_moved) {
            st.shortest_cost = g_[static_cast<size_t>(start_)];
            last_stats_ = st;
            return st;
        }

        // Storm Crossover Guard: fallback cleanly to exact reverse Dijkstra from goal
        // when simultaneous changed edges reach >= storm_threshold_ (default 5%).
        if (st.changed_edge_frac >= storm_threshold_) {
            st.used_storm_fallback = true;
            rebuild_from_scratch_reverse_dijkstra(st);
            st.shortest_cost = g_[static_cast<size_t>(start_)];
            last_stats_ = st;
            return st;
        }

        // Deduplicate touched source vertices cleanly
        std::sort(touched_u.begin(), touched_u.end());
        touched_u.erase(std::unique(touched_u.begin(), touched_u.end()), touched_u.end());
        for (int u : touched_u) {
            update_vertex(u, st);
        }

        compute_shortest_path(st);
        st.shortest_cost = g_[static_cast<size_t>(start_)];
        last_stats_ = st;
        return st;
    }

    double current_cost() const noexcept {
        return g_[static_cast<size_t>(start_)];
    }

private:
    struct HeapEntry {
        DStarLiteKey key;
        int u = 0;
        bool operator>(const HeapEntry& o) const noexcept {
            if (key != o.key) return o.key < key;
            return u > o.u;
        }
    };

    double heuristic(int a, int b) const noexcept {
        if (grid_side_ <= 0) return 0.0;
        const int ar = a / grid_side_;
        const int ac = a % grid_side_;
        const int br = b / grid_side_;
        const int bc = b % grid_side_;
        return static_cast<double>(std::abs(ar - br) + std::abs(ac - bc));
    }

    DStarLiteKey calculate_key(int s) const noexcept {
        constexpr double kInf = std::numeric_limits<double>::infinity();
        const double m = std::min(g_[static_cast<size_t>(s)], rhs_[static_cast<size_t>(s)]);
        if (!std::isfinite(m)) return DStarLiteKey{kInf, kInf};
        return DStarLiteKey{m + heuristic(start_, s) + k_m_, m};
    }

    void push_vertex(int u, const DStarLiteKey& k, DStarLiteStats* st = nullptr) {
        active_[static_cast<size_t>(u)] = 1u;
        key_stamp_[static_cast<size_t>(u)] = k;
        pq_.push(HeapEntry{k, u});
        if (st) ++st->heap_pushes;
    }

    void remove_vertex(int u) noexcept {
        active_[static_cast<size_t>(u)] = 0u;
    }

    void update_vertex(int u, DStarLiteStats& st) {
        constexpr double kInf = std::numeric_limits<double>::infinity();
        if (u != goal_) {
            double best = kInf;
            for (const auto& e : graph_.succ[static_cast<size_t>(u)]) {
                if (!std::isfinite(e.cost)) continue;
                const double gv = g_[static_cast<size_t>(e.to)];
                if (!std::isfinite(gv)) continue;
                const double cand = e.cost + gv;
                if (cand < best) best = cand;
            }
            rhs_[static_cast<size_t>(u)] = best;
        }
        remove_vertex(u);
        if (g_[static_cast<size_t>(u)] != rhs_[static_cast<size_t>(u)]) {
            push_vertex(u, calculate_key(u), &st);
        }
    }

    bool peek_valid_top(HeapEntry& out) {
        while (!pq_.empty()) {
            const HeapEntry& top = pq_.top();
            if (active_[static_cast<size_t>(top.u)] && top.key == key_stamp_[static_cast<size_t>(top.u)]) {
                out = top;
                return true;
            }
            pq_.pop();
        }
        return false;
    }

    void compute_shortest_path(DStarLiteStats& st) {
        constexpr double kInf = std::numeric_limits<double>::infinity();
        HeapEntry top{};
        while (peek_valid_top(top) &&
               (top.key < calculate_key(start_) ||
                rhs_[static_cast<size_t>(start_)] != g_[static_cast<size_t>(start_)])) {
            pq_.pop();
            const int u = top.u;
            const DStarLiteKey k_old = top.key;
            active_[static_cast<size_t>(u)] = 0u;
            ++st.expansions;

            const DStarLiteKey k_new = calculate_key(u);
            if (k_old < k_new) {
                push_vertex(u, k_new, &st);
            } else if (g_[static_cast<size_t>(u)] > rhs_[static_cast<size_t>(u)]) {
                g_[static_cast<size_t>(u)] = rhs_[static_cast<size_t>(u)];
                for (const auto& p : graph_.pred[static_cast<size_t>(u)]) {
                    update_vertex(p.to, st);
                }
            } else {
                g_[static_cast<size_t>(u)] = kInf;
                update_vertex(u, st);
                for (const auto& p : graph_.pred[static_cast<size_t>(u)]) {
                    update_vertex(p.to, st);
                }
            }
        }
    }

    // Exact reverse scratch Dijkstra from goal: resets D* Lite state cleanly so
    // future sparse updates resume incrementally with zero drift.
    void rebuild_from_scratch_reverse_dijkstra(DStarLiteStats& st) {
        constexpr double kInf = std::numeric_limits<double>::infinity();
        const int n = graph_.num_v;
        g_.assign(static_cast<size_t>(n), kInf);
        rhs_.assign(static_cast<size_t>(n), kInf);
        active_.assign(static_cast<size_t>(n), 0u);
        key_stamp_.assign(static_cast<size_t>(n), DStarLiteKey{kInf, kInf});
        pq_ = {};
        k_m_ = 0.0;
        last_start_ = start_;

        g_[static_cast<size_t>(goal_)] = 0.0;
        rhs_[static_cast<size_t>(goal_)] = 0.0;

        using Item = std::pair<double, int>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> dpq;
        dpq.push({0.0, goal_});
        ++st.heap_pushes;

        while (!dpq.empty()) {
            const auto [du, u] = dpq.top();
            dpq.pop();
            if (du > g_[static_cast<size_t>(u)]) continue;
            ++st.expansions;
            for (const auto& p : graph_.pred[static_cast<size_t>(u)]) {
                if (!std::isfinite(p.cost)) continue;
                const double nd = du + p.cost;
                if (nd < g_[static_cast<size_t>(p.to)]) {
                    g_[static_cast<size_t>(p.to)] = nd;
                    rhs_[static_cast<size_t>(p.to)] = nd;
                    dpq.push({nd, p.to});
                    ++st.heap_pushes;
                }
            }
        }
    }

    DirectedGraph graph_;
    int start_ = 0;
    int last_start_ = 0;
    int goal_ = 0;
    int grid_side_ = 0;
    double storm_threshold_ = kDefaultStormThreshold;
    double k_m_ = 0.0;

    std::vector<double> g_;
    std::vector<double> rhs_;
    std::vector<uint8_t> active_;
    std::vector<DStarLiteKey> key_stamp_;
    std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> pq_;
    DStarLiteStats last_stats_{};
};

} // namespace w149c
} // namespace nemochonk
} // namespace hf
