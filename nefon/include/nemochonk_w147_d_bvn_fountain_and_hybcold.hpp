#pragma once

// Wave-147-D (V22-B):
//   - V22-B1: Exact Birkhoff-von Neumann Doubly-Stochastic OCuLink/DMA TDM Switch
//             (Sinkhorn-Knopp projection, substochastic slack completion, exact
//             Hopcroft-Karp bipartite matching peeling, Caratheodory nullspace
//             reduction K <= (N-1)^2 + 1, smooth deficit-EDF collision-free TDM
//             slot emitter, crossbar comparison simulator).
//   - V22-B2: Rateless GF(256) (poly = 0x11D) Fountain Zero-RTT KV-Page Streamer
//             (full log/antilog + mul tables, carryless peasant cross-check,
//             deterministic SplitMix64 repair-row generator, arbitrary page size
//             64 B .. 64 KiB, full-pivot Gauss-Jordan decoder, Gilbert-Elliott
//             burst-erasure channel, 11.3 GiB @ 6.20 GB/s ARQ speedup model).
//
// Header-only C++20, ZERO CUDA/HIP dependencies, NO <regex>.
// All new flags default OFF ("0").

#include <algorithm>
#include <array>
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
namespace w147d {

// =============================================================================
// Deterministic SplitMix64 PRNG (zero global state, exact cross-platform)
// =============================================================================

inline constexpr uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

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

    // Uniform double in [0, 1).
    constexpr double next_double() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Uniform integer in [0, bound) via Lemire-style rejection sampling.
    constexpr uint64_t next_bound(uint64_t bound) noexcept {
        if (bound <= 1ULL) return 0ULL;
        const uint64_t threshold = (0ULL - bound) % bound;
        for (;;) {
            const uint64_t r = next_u64();
            if (r >= threshold) return r % bound;
        }
    }

private:
    uint64_t state_;
};

// =============================================================================
// Pillar 1 — V22-B1: Exact Birkhoff-von Neumann OCuLink/DMA TDM Switch
// =============================================================================

inline constexpr int bvn_caratheodory_bound(int n) noexcept {
    return (n > 0) ? ((n - 1) * (n - 1) + 1) : 0;
}

// Validate that M (n x n row-major) is nonnegative and finite.
inline bool is_valid_nonneg_matrix(const std::vector<double>& m, int n) noexcept {
    if (n <= 0 || m.size() != static_cast<size_t>(n) * static_cast<size_t>(n)) return false;
    for (double v : m) {
        if (!std::isfinite(v) || v < 0.0) return false;
    }
    return true;
}

// Check row and column sums of an n x n matrix against 1.0.
inline void doubly_stochastic_errors(const std::vector<double>& m,
                                     int n,
                                     double& out_max_row_err,
                                     double& out_max_col_err) noexcept {
    out_max_row_err = 0.0;
    out_max_col_err = 0.0;
    const size_t sn = static_cast<size_t>(n);
    for (size_t i = 0; i < sn; ++i) {
        double rs = 0.0;
        for (size_t j = 0; j < sn; ++j) rs += m[i * sn + j];
        out_max_row_err = std::max(out_max_row_err, std::abs(rs - 1.0));
    }
    for (size_t j = 0; j < sn; ++j) {
        double cs = 0.0;
        for (size_t i = 0; i < sn; ++i) cs += m[i * sn + j];
        out_max_col_err = std::max(out_max_col_err, std::abs(cs - 1.0));
    }
}

// Sinkhorn-Knopp projection of a strictly positive (or fully supported) n x n
// matrix to a doubly-stochastic matrix. Returns false on invalid input or zero row/col.
inline bool sinkhorn_doubly_stochastic(const std::vector<double>& m_raw,
                                       int n,
                                       std::vector<double>& out_m,
                                       double tol = 1e-15,
                                       int max_iter = 2000,
                                       std::string* err = nullptr) {
    out_m.clear();
    if (!is_valid_nonneg_matrix(m_raw, n) || max_iter <= 0 || !(tol > 0.0)) {
        if (err) *err = "w147d: invalid matrix or parameters for sinkhorn_doubly_stochastic";
        return false;
    }
    const size_t sn = static_cast<size_t>(n);
    out_m = m_raw;

    for (int iter = 0; iter < max_iter; ++iter) {
        for (size_t i = 0; i < sn; ++i) {
            double rs = 0.0;
            for (size_t j = 0; j < sn; ++j) rs += out_m[i * sn + j];
            if (!(rs > 0.0)) {
                out_m.clear();
                if (err) *err = "w147d: zero row sum in sinkhorn_doubly_stochastic";
                return false;
            }
            const double inv = 1.0 / rs;
            for (size_t j = 0; j < sn; ++j) out_m[i * sn + j] *= inv;
        }
        for (size_t j = 0; j < sn; ++j) {
            double cs = 0.0;
            for (size_t i = 0; i < sn; ++i) cs += out_m[i * sn + j];
            if (!(cs > 0.0)) {
                out_m.clear();
                if (err) *err = "w147d: zero col sum in sinkhorn_doubly_stochastic";
                return false;
            }
            const double inv = 1.0 / cs;
            for (size_t i = 0; i < sn; ++i) out_m[i * sn + j] *= inv;
        }
        double err_r = 0.0;
        double err_c = 0.0;
        doubly_stochastic_errors(out_m, n, err_r, err_c);
        if (err_r < tol && err_c < tol) {
            return true;
        }
    }
    // Accept if very close to doubly stochastic; otherwise fail closed.
    double err_r = 0.0;
    double err_c = 0.0;
    doubly_stochastic_errors(out_m, n, err_r, err_c);
    if (err_r <= 1e-12 && err_c <= 1e-12) {
        return true;
    }
    out_m.clear();
    if (err) *err = "w147d: sinkhorn_doubly_stochastic failed to converge";
    return false;
}

// Von Neumann substochastic-to-doubly-stochastic slack completion:
// Given any nonnegative n x n matrix M_sub with every row sum <= 1 + slack_tol
// and every col sum <= 1 + slack_tol, adds nonnegative slack so every row and
// column sums to exactly 1.0 (while preserving M_out[i,j] >= M_sub[i,j]).
inline bool complete_substochastic_slack(const std::vector<double>& m_sub,
                                         int n,
                                         std::vector<double>& out_m,
                                         double slack_tol = 1e-12,
                                         std::string* err = nullptr) {
    out_m.clear();
    if (!is_valid_nonneg_matrix(m_sub, n)) {
        if (err) *err = "w147d: invalid matrix for complete_substochastic_slack";
        return false;
    }
    const size_t sn = static_cast<size_t>(n);
    std::vector<double> row_slack(sn, 0.0);
    std::vector<double> col_slack(sn, 0.0);
    for (size_t i = 0; i < sn; ++i) {
        double rs = 0.0;
        for (size_t j = 0; j < sn; ++j) rs += m_sub[i * sn + j];
        if (rs > 1.0 + slack_tol) {
            if (err) *err = "w147d: row sum exceeds 1.0 in complete_substochastic_slack";
            return false;
        }
        row_slack[i] = std::max(0.0, 1.0 - rs);
    }
    for (size_t j = 0; j < sn; ++j) {
        double cs = 0.0;
        for (size_t i = 0; i < sn; ++i) cs += m_sub[i * sn + j];
        if (cs > 1.0 + slack_tol) {
            if (err) *err = "w147d: col sum exceeds 1.0 in complete_substochastic_slack";
            return false;
        }
        col_slack[j] = std::max(0.0, 1.0 - cs);
    }

    out_m = m_sub;
    // Exact greedy northwest-corner slack augmentation:
    // Because sum(row_slack) == n - sum(M) == sum(col_slack), this terminates
    // in at most 2n - 1 increments with exact row/col sums == 1.0!
    size_t i = 0;
    size_t j = 0;
    while (i < sn && j < sn) {
        const double delta = std::min(row_slack[i], col_slack[j]);
        if (delta > 0.0) {
            out_m[i * sn + j] += delta;
            row_slack[i] -= delta;
            col_slack[j] -= delta;
        }
        if (row_slack[i] <= col_slack[j]) {
            ++i;
        } else {
            ++j;
        }
    }

    // Polish tiny FP residual via Sinkhorn if all row/col sums remain positive.
    double err_r = 0.0;
    double err_c = 0.0;
    doubly_stochastic_errors(out_m, n, err_r, err_c);
    if (err_r > 1e-14 || err_c > 1e-14) {
        std::vector<double> polished;
        if (sinkhorn_doubly_stochastic(out_m, n, polished, 1e-15, 200, nullptr)) {
            out_m.swap(polished);
        }
    }
    return true;
}

// Exact O(E sqrt(V)) Hopcroft-Karp maximum bipartite matching on an n x n graph.
inline int hopcroft_karp_matching(const std::vector<std::vector<int>>& adj,
                                  int n,
                                  std::vector<int>& out_pair_u) {
    out_pair_u.assign(static_cast<size_t>(n), -1);
    std::vector<int> pair_v(static_cast<size_t>(n), -1);
    std::vector<int> dist(static_cast<size_t>(n), 0);
    constexpr int kInf = 1000000000;

    auto bfs = [&]() -> bool {
        std::queue<int> q;
        bool found_free = false;
        for (int u = 0; u < n; ++u) {
            if (out_pair_u[static_cast<size_t>(u)] == -1) {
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
            for (int v : adj[static_cast<size_t>(u)]) {
                const int pu = pair_v[static_cast<size_t>(v)];
                if (pu == -1) {
                    found_free = true;
                } else if (dist[static_cast<size_t>(pu)] == kInf) {
                    dist[static_cast<size_t>(pu)] = du + 1;
                    q.push(pu);
                }
            }
        }
        return found_free;
    };

    auto dfs = [&](auto& self, int u) -> bool {
        const int du = dist[static_cast<size_t>(u)];
        for (int v : adj[static_cast<size_t>(u)]) {
            const int pu = pair_v[static_cast<size_t>(v)];
            if (pu == -1 || (dist[static_cast<size_t>(pu)] == du + 1 && self(self, pu))) {
                out_pair_u[static_cast<size_t>(u)] = v;
                pair_v[static_cast<size_t>(v)] = u;
                return true;
            }
        }
        dist[static_cast<size_t>(u)] = kInf;
        return false;
    };

    int matching = 0;
    while (bfs()) {
        for (int u = 0; u < n; ++u) {
            if (out_pair_u[static_cast<size_t>(u)] == -1 && dfs(dfs, u)) {
                ++matching;
            }
        }
    }
    return matching;
}

// Find a nonzero vector alpha in the nullspace of A (n_rows x n_cols) via RREF.
// Used by Caratheodory linear-dependence reduction to guarantee K <= (N-1)^2 + 1.
inline bool find_nullspace_vector(const std::vector<std::vector<double>>& cols,
                                  int n_rows,
                                  std::vector<double>& out_alpha) {
    out_alpha.clear();
    const int n_cols = static_cast<int>(cols.size());
    if (n_rows <= 0 || n_cols <= 0) return false;

    std::vector<double> a(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols), 0.0);
    for (int c = 0; c < n_cols; ++c) {
        for (int r = 0; r < n_rows; ++r) {
            a[static_cast<size_t>(r) * static_cast<size_t>(n_cols) + static_cast<size_t>(c)] =
                cols[static_cast<size_t>(c)][static_cast<size_t>(r)];
        }
    }

    std::vector<std::pair<int, int>> piv_cols;
    std::vector<uint8_t> is_piv(static_cast<size_t>(n_cols), 0u);
    int row = 0;
    for (int col = 0; col < n_cols && row < n_rows; ++col) {
        int piv = -1;
        double best = 1e-11;
        for (int r = row; r < n_rows; ++r) {
            const double v = std::abs(a[static_cast<size_t>(r) * static_cast<size_t>(n_cols) +
                                        static_cast<size_t>(col)]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (piv == -1) continue;
        if (piv != row) {
            for (int c = col; c < n_cols; ++c) {
                std::swap(
                    a[static_cast<size_t>(row) * static_cast<size_t>(n_cols) + static_cast<size_t>(c)],
                    a[static_cast<size_t>(piv) * static_cast<size_t>(n_cols) + static_cast<size_t>(c)]);
            }
        }
        const double inv_p =
            1.0 / a[static_cast<size_t>(row) * static_cast<size_t>(n_cols) + static_cast<size_t>(col)];
        for (int c = col; c < n_cols; ++c) {
            a[static_cast<size_t>(row) * static_cast<size_t>(n_cols) + static_cast<size_t>(c)] *= inv_p;
        }
        for (int r = 0; r < n_rows; ++r) {
            if (r == row) continue;
            const double fac =
                a[static_cast<size_t>(r) * static_cast<size_t>(n_cols) + static_cast<size_t>(col)];
            if (std::abs(fac) > 1e-15) {
                for (int c = col; c < n_cols; ++c) {
                    a[static_cast<size_t>(r) * static_cast<size_t>(n_cols) + static_cast<size_t>(c)] -=
                        fac * a[static_cast<size_t>(row) * static_cast<size_t>(n_cols) +
                                static_cast<size_t>(c)];
                }
            }
        }
        piv_cols.emplace_back(row, col);
        is_piv[static_cast<size_t>(col)] = 1u;
        ++row;
    }

    int free_col = -1;
    for (int c = 0; c < n_cols; ++c) {
        if (!is_piv[static_cast<size_t>(c)]) {
            free_col = c;
            break;
        }
    }
    if (free_col == -1) return false;

    out_alpha.assign(static_cast<size_t>(n_cols), 0.0);
    out_alpha[static_cast<size_t>(free_col)] = 1.0;
    for (const auto& pc : piv_cols) {
        out_alpha[static_cast<size_t>(pc.second)] =
            -a[static_cast<size_t>(pc.first) * static_cast<size_t>(n_cols) +
               static_cast<size_t>(free_col)];
    }
    return true;
}

inline bool is_valid_permutation(const std::vector<int>& p, int n) noexcept {
    if (n <= 0 || static_cast<int>(p.size()) != n) return false;
    std::vector<uint8_t> seen(static_cast<size_t>(n), 0u);
    for (int v : p) {
        if (v < 0 || v >= n || seen[static_cast<size_t>(v)] != 0u) return false;
        seen[static_cast<size_t>(v)] = 1u;
    }
    return true;
}

struct BvnDecomposition {
    bool ok = false;
    int n = 0;
    int bvn_bound = 0;  // (n - 1)^2 + 1
    std::vector<std::vector<int>> perms;
    std::vector<double> weights;
    double max_recon_err = 0.0;
    double max_sum_err = 0.0;
    std::string error;
};

// Exact Birkhoff-von Neumann decomposition of a doubly-stochastic n x n matrix M:
//   M = sum_k c_k P_k,  c_k > 0,  sum c_k == 1.0,  K <= (n - 1)^2 + 1.
// Uses exact Hopcroft-Karp bipartite matching peeling + Caratheodory nullspace reduction.
inline BvnDecomposition bvn_decompose(const std::vector<double>& m,
                                      int n,
                                      double tol = 1e-13) {
    BvnDecomposition res;
    if (!is_valid_nonneg_matrix(m, n) || !(tol > 0.0)) {
        res.error = "w147d: invalid matrix for bvn_decompose";
        return res;
    }
    double err_r = 0.0;
    double err_c = 0.0;
    doubly_stochastic_errors(m, n, err_r, err_c);
    if (err_r > 1e-10 || err_c > 1e-10) {
        res.error = "w147d: input matrix to bvn_decompose is not doubly-stochastic";
        return res;
    }

    const size_t sn = static_cast<size_t>(n);
    std::vector<double> rem = m;
    std::vector<std::vector<int>> raw_perms;
    std::vector<double> raw_weights;
    const int max_iters = n * n + 20;

    for (int iter = 0; iter < max_iters; ++iter) {
        double rem_sum = 0.0;
        for (size_t j = 0; j < sn; ++j) rem_sum += rem[j];
        if (rem_sum <= tol) break;

        const double edge_thresh = std::max(tol * 0.1, rem_sum * 1e-14);
        std::vector<std::vector<int>> adj(sn);
        for (size_t i = 0; i < sn; ++i) {
            for (size_t j = 0; j < sn; ++j) {
                if (rem[i * sn + j] > edge_thresh) {
                    adj[i].push_back(static_cast<int>(j));
                }
            }
            std::sort(adj[i].begin(), adj[i].end(), [&](int a, int b) {
                const double va = rem[i * sn + static_cast<size_t>(a)];
                const double vb = rem[i * sn + static_cast<size_t>(b)];
                if (va != vb) return va > vb;
                return a < b;
            });
        }

        std::vector<int> perm;
        int matched = hopcroft_karp_matching(adj, n, perm);
        if (matched != n) {
            // Fallback: include any strictly positive residual edge.
            for (size_t i = 0; i < sn; ++i) {
                adj[i].clear();
                for (size_t j = 0; j < sn; ++j) {
                    if (rem[i * sn + j] > 0.0) adj[i].push_back(static_cast<int>(j));
                }
            }
            matched = hopcroft_karp_matching(adj, n, perm);
            if (matched != n) break;
        }

        double c_k = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < sn; ++i) {
            c_k = std::min(c_k, rem[i * sn + static_cast<size_t>(perm[i])]);
        }
        if (!(c_k > 0.0)) break;

        raw_perms.push_back(perm);
        raw_weights.push_back(c_k);
        for (size_t i = 0; i < sn; ++i) {
            double& cell = rem[i * sn + static_cast<size_t>(perm[i])];
            cell -= c_k;
            if (cell < 1e-15) cell = 0.0;
        }
    }

    // Merge duplicate permutations deterministically (preserving discovery order).
    std::vector<std::vector<int>> perms;
    std::vector<double> weights;
    for (size_t k = 0; k < raw_perms.size(); ++k) {
        bool found = false;
        for (size_t m_idx = 0; m_idx < perms.size(); ++m_idx) {
            if (perms[m_idx] == raw_perms[k]) {
                weights[m_idx] += raw_weights[k];
                found = true;
                break;
            }
        }
        if (!found) {
            perms.push_back(raw_perms[k]);
            weights.push_back(raw_weights[k]);
        }
    }

    // Exact Caratheodory linear-dependence reduction guaranteeing K <= (n - 1)^2 + 1.
    const int limit = bvn_caratheodory_bound(n);
    while (static_cast<int>(perms.size()) > limit) {
        std::vector<std::vector<double>> cols;
        cols.reserve(perms.size());
        for (const auto& p : perms) {
            std::vector<double> col(sn * sn, 0.0);
            for (size_t i = 0; i < sn; ++i) {
                col[i * sn + static_cast<size_t>(p[i])] = 1.0;
            }
            cols.push_back(std::move(col));
        }
        std::vector<double> alpha;
        if (!find_nullspace_vector(cols, n * n, alpha)) break;

        double max_alpha = -std::numeric_limits<double>::infinity();
        for (double a : alpha) max_alpha = std::max(max_alpha, a);
        if (max_alpha <= 1e-14) {
            for (double& a : alpha) a = -a;
        }

        double t_min = std::numeric_limits<double>::infinity();
        int drop_idx = -1;
        for (size_t k = 0; k < perms.size(); ++k) {
            if (alpha[k] > 1e-14) {
                const double ratio = weights[k] / alpha[k];
                if (ratio < t_min) {
                    t_min = ratio;
                    drop_idx = static_cast<int>(k);
                }
            }
        }
        if (drop_idx < 0) break;

        std::vector<std::vector<int>> next_perms;
        std::vector<double> next_weights;
        for (size_t k = 0; k < perms.size(); ++k) {
            const double wk = weights[k] - t_min * alpha[k];
            if (static_cast<int>(k) != drop_idx && wk > 1e-15) {
                next_perms.push_back(std::move(perms[k]));
                next_weights.push_back(wk);
            }
        }
        perms.swap(next_perms);
        weights.swap(next_weights);
    }

    // Normalize tiny FP rounding drift in sum(c_k).
    double w_sum = 0.0;
    for (double w : weights) w_sum += w;
    if (!(w_sum > 0.0)) {
        res.error = "w147d: empty BvN decomposition";
        return res;
    }
    for (double& w : weights) w /= w_sum;

    // Verify reconstruction error & weight sum error.
    std::vector<double> recon(sn * sn, 0.0);
    for (size_t k = 0; k < perms.size(); ++k) {
        const auto& p = perms[k];
        const double w = weights[k];
        for (size_t i = 0; i < sn; ++i) {
            recon[i * sn + static_cast<size_t>(p[i])] += w;
        }
    }
    double max_err = 0.0;
    for (size_t idx = 0; idx < sn * sn; ++idx) {
        max_err = std::max(max_err, std::abs(recon[idx] - m[idx]));
    }
    double final_sum = 0.0;
    for (double w : weights) final_sum += w;

    res.n = n;
    res.bvn_bound = limit;
    res.perms = std::move(perms);
    res.weights = std::move(weights);
    res.max_recon_err = max_err;
    res.max_sum_err = std::abs(final_sum - 1.0);
    res.ok = (static_cast<int>(res.perms.size()) <= limit) &&
             (res.max_recon_err < 1e-11) &&
             (res.max_sum_err < 1e-13);
    if (!res.ok) {
        res.error = "w147d: BvN decomposition failed precision or Caratheodory bound check";
    }
    return res;
}

// Convenience helper: complete a substochastic matrix (row/col sums <= 1.0) with
// slack and decompose it via exact BvN.
inline BvnDecomposition bvn_decompose_substochastic(const std::vector<double>& m_sub,
                                                    int n,
                                                    double tol = 1e-13) {
    std::vector<double> ds;
    std::string err;
    if (!complete_substochastic_slack(m_sub, n, ds, 1e-12, &err)) {
        BvnDecomposition fail;
        fail.error = err;
        return fail;
    }
    return bvn_decompose(ds, n, tol);
}

// Smooth weighted deficit-EDF TDM slot emitter over a BvN decomposition.
// Guarantees 0 port collisions and exact asymptotic service rate M[i][j].
class BvnTdmScheduler {
public:
    BvnTdmScheduler() = default;

    bool init(const BvnDecomposition& decomp) {
        if (!decomp.ok || decomp.perms.empty() || decomp.perms.size() != decomp.weights.size()) {
            return false;
        }
        for (const auto& p : decomp.perms) {
            if (!is_valid_permutation(p, decomp.n)) return false;
        }
        n_ = decomp.n;
        perms_ = decomp.perms;
        weights_ = decomp.weights;
        credits_.assign(perms_.size(), 0.0);
        emit_counts_.assign(perms_.size(), 0ULL);
        return true;
    }

    // Emit the next collision-free permutation index and return a const ref to it.
    const std::vector<int>& next_slot(size_t* out_perm_idx = nullptr) {
        size_t best_k = 0;
        double best_c = -std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < perms_.size(); ++k) {
            credits_[k] += weights_[k];
            if (credits_[k] > best_c) {
                best_c = credits_[k];
                best_k = k;
            }
        }
        credits_[best_k] -= 1.0;
        emit_counts_[best_k] += 1ULL;
        if (out_perm_idx) *out_perm_idx = best_k;
        return perms_[best_k];
    }

    int n() const noexcept { return n_; }
    size_t num_perms() const noexcept { return perms_.size(); }
    const std::vector<uint64_t>& emit_counts() const noexcept { return emit_counts_; }

private:
    int n_ = 0;
    std::vector<std::vector<int>> perms_;
    std::vector<double> weights_;
    std::vector<double> credits_;
    std::vector<uint64_t> emit_counts_;
};

// Generate realistic skewed burst doubly-stochastic matrices (XTX<->Pro7<->DDR5<->NVMe).
inline std::vector<std::vector<double>> generate_skewed_burst_matrices(int n,
                                                                       int count,
                                                                       uint64_t seed,
                                                                       double hot_bias) {
    SplitMix64 rng(seed);
    const size_t sn = static_cast<size_t>(n);
    std::vector<std::vector<double>> mats;
    mats.reserve(static_cast<size_t>(count));
    for (int idx = 0; idx < count; ++idx) {
        std::vector<double> m_raw(sn * sn, 0.0);
        for (size_t i = 0; i < sn * sn; ++i) {
            m_raw[i] = 0.02 + 0.05 * rng.next_double();
        }
        const size_t hot_src = static_cast<size_t>(idx % n);
        const size_t hot_dst = static_cast<size_t>((idx + 1) % n);
        m_raw[hot_src * sn + hot_dst] += hot_bias * (1.8 + 1.2 * rng.next_double());
        m_raw[hot_dst * sn + hot_src] += hot_bias * (1.2 + 0.8 * rng.next_double());
        const size_t s2 = static_cast<size_t>((idx + 2) % n);
        const size_t d2 = static_cast<size_t>((idx + 3) % n);
        m_raw[s2 * sn + d2] += hot_bias * (0.9 + 0.6 * rng.next_double());
        for (int s = 0; s < n; ++s) {
            const size_t r = static_cast<size_t>(rng.next_bound(static_cast<uint64_t>(n)));
            const size_t c = static_cast<size_t>(rng.next_bound(static_cast<uint64_t>(n)));
            m_raw[r * sn + c] += 0.4 * rng.next_double();
        }
        std::vector<double> ds;
        if (sinkhorn_doubly_stochastic(m_raw, n, ds)) {
            mats.push_back(std::move(ds));
        }
    }
    return mats;
}

struct CrossbarSimResult {
    double greedy_tput = 0.0;
    uint64_t greedy_hol_stalls = 0;
    double rr_tput = 0.0;
    double rr_analytic_cap = 0.0;
    double bvn_exact_cap = 0.0;
    double bvn_finite_tput = 0.0;
    uint64_t bvn_collisions = 0;
};

// Compare Greedy FIFO crossbar (HoL blocking), Oblivious Round-Robin (VOQ),
// and Exact BvN Deficit-EDF TDM switch (VOQ) on identical saturated traffic.
inline CrossbarSimResult simulate_crossbar_switch(const std::vector<double>& m,
                                                  int n,
                                                  const BvnDecomposition& decomp,
                                                  int n_slots = 1000,
                                                  uint64_t seed = 0xBEEFULL) {
    CrossbarSimResult out;
    if (!decomp.ok || n <= 0 || n_slots <= 0) return out;
    const size_t sn = static_cast<size_t>(n);

    // Precompute row CDFs.
    std::vector<double> row_cdfs(sn * sn, 0.0);
    for (size_t i = 0; i < sn; ++i) {
        double acc = 0.0;
        for (size_t j = 0; j < sn; ++j) {
            acc += m[i * sn + j];
            row_cdfs[i * sn + j] = acc;
        }
        row_cdfs[i * sn + (sn - 1u)] = 1.0;
    }

    // Generate deterministic saturated arrivals: 1 flit/input/slot with dst ~ M[i, :].
    SplitMix64 rng(seed);
    std::vector<int> arrivals(static_cast<size_t>(n_slots) * sn, 0);
    for (int t = 0; t < n_slots; ++t) {
        for (size_t i = 0; i < sn; ++i) {
            const double u = rng.next_double();
            int dst = n - 1;
            for (size_t j = 0; j < sn; ++j) {
                if (u <= row_cdfs[i * sn + j]) {
                    dst = static_cast<int>(j);
                    break;
                }
            }
            arrivals[static_cast<size_t>(t) * sn + i] = dst;
        }
    }
    const double total_offered = static_cast<double>(n_slots) * static_cast<double>(n);

    // 1. Greedy input-FIFO crossbar (classic HoL blocking).
    std::vector<std::queue<int>> fifo_q(sn);
    uint64_t greedy_served = 0;
    std::vector<uint8_t> used_out(sn, 0u);
    for (int t = 0; t < n_slots; ++t) {
        for (size_t i = 0; i < sn; ++i) {
            fifo_q[i].push(arrivals[static_cast<size_t>(t) * sn + i]);
        }
        std::fill(used_out.begin(), used_out.end(), uint8_t{0});
        const size_t start = static_cast<size_t>(t % n);
        for (size_t off = 0; off < sn; ++off) {
            const size_t i = (start + off) % sn;
            if (!fifo_q[i].empty()) {
                const int d = fifo_q[i].front();
                if (!used_out[static_cast<size_t>(d)]) {
                    used_out[static_cast<size_t>(d)] = 1u;
                    fifo_q[i].pop();
                    ++greedy_served;
                } else {
                    ++out.greedy_hol_stalls;
                }
            }
        }
    }
    out.greedy_tput = static_cast<double>(greedy_served) / total_offered;

    // 2. Oblivious round-robin (VOQs, uniform cyclic shift).
    std::vector<int> rr_voq(sn * sn, 0);
    uint64_t rr_served = 0;
    for (int t = 0; t < n_slots; ++t) {
        for (size_t i = 0; i < sn; ++i) {
            const int d = arrivals[static_cast<size_t>(t) * sn + i];
            rr_voq[i * sn + static_cast<size_t>(d)] += 1;
        }
        const size_t shift = static_cast<size_t>(t % n);
        for (size_t i = 0; i < sn; ++i) {
            const size_t d = (i + shift) % sn;
            if (rr_voq[i * sn + d] > 0) {
                rr_voq[i * sn + d] -= 1;
                ++rr_served;
            }
        }
    }
    out.rr_tput = static_cast<double>(rr_served) / total_offered;
    double rr_cap_sum = 0.0;
    const double inv_n = 1.0 / static_cast<double>(n);
    for (size_t idx = 0; idx < sn * sn; ++idx) {
        rr_cap_sum += std::min(m[idx], inv_n);
    }
    out.rr_analytic_cap = rr_cap_sum * inv_n;

    // 3. Exact BvN Deficit-EDF TDM switch (VOQs).
    BvnTdmScheduler sched;
    (void)sched.init(decomp);
    std::vector<int> bvn_voq(sn * sn, 0);
    uint64_t bvn_served = 0;
    std::vector<uint8_t> seen(sn, 0u);
    for (int t = 0; t < n_slots; ++t) {
        for (size_t i = 0; i < sn; ++i) {
            const int d = arrivals[static_cast<size_t>(t) * sn + i];
            bvn_voq[i * sn + static_cast<size_t>(d)] += 1;
        }
        const auto& p = sched.next_slot();
        std::fill(seen.begin(), seen.end(), uint8_t{0});
        for (size_t i = 0; i < sn; ++i) {
            const size_t d = static_cast<size_t>(p[i]);
            if (seen[d]) ++out.bvn_collisions;
            seen[d] = 1u;
            if (bvn_voq[i * sn + d] > 0) {
                bvn_voq[i * sn + d] -= 1;
                ++bvn_served;
            }
        }
    }
    out.bvn_finite_tput = static_cast<double>(bvn_served) / total_offered;

    // Exact asymptotic service capacity: sum_{i,j} min(M[i,j], sum_{k: P_k[i]=j} c_k) / n.
    std::vector<double> bvn_rate(sn * sn, 0.0);
    for (size_t k = 0; k < decomp.perms.size(); ++k) {
        const auto& p = decomp.perms[k];
        const double w = decomp.weights[k];
        for (size_t i = 0; i < sn; ++i) {
            bvn_rate[i * sn + static_cast<size_t>(p[i])] += w;
        }
    }
    double bvn_cap_sum = 0.0;
    for (size_t idx = 0; idx < sn * sn; ++idx) {
        bvn_cap_sum += std::min(m[idx], bvn_rate[idx]);
    }
    out.bvn_exact_cap = bvn_cap_sum * inv_n;
    return out;
}

// =============================================================================
// Pillar 2 — V22-B2: Rateless GF(256) (poly = 0x11D) Fountain Zero-RTT Streamer
// =============================================================================

inline constexpr uint16_t kGf256Poly = 0x11Du;  // x^8 + x^4 + x^3 + x^2 + 1 (primitive)
inline constexpr size_t kFountainMinPageBytes = 64u;
inline constexpr size_t kFountainMaxPageBytes = 65536u;
inline constexpr int kFountainDefaultK = 64;

inline constexpr double kDefaultSpillMiB = 11316.2;
inline constexpr double kDefaultOCuLinkGBs = 6.20;
inline constexpr double kDefaultOCuLinkRttUs = 15.0;
inline constexpr size_t kDefaultKvPageBytes = 65536u;  // 64 KiB

struct Gf256Tables {
    std::array<uint8_t, 512> exp{};
    std::array<uint8_t, 256> log{};

    constexpr Gf256Tables() noexcept {
        uint16_t x = 1u;
        for (size_t i = 0; i < 255u; ++i) {
            exp[i] = static_cast<uint8_t>(x);
            log[x] = static_cast<uint8_t>(i);
            x = static_cast<uint16_t>(x << 1u);
            if (x & 0x100u) x = static_cast<uint16_t>(x ^ kGf256Poly);
        }
        for (size_t i = 255u; i < 512u; ++i) {
            exp[i] = exp[i - 255u];
        }
        log[0] = 0u;
    }
};

inline constexpr Gf256Tables kGf256{};

// Branch-safe table multiply over GF(256) (poly = 0x11D).
inline constexpr uint8_t gf256_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return kGf256.exp[static_cast<size_t>(kGf256.log[a]) + static_cast<size_t>(kGf256.log[b])];
}

// Multiplicative inverse in GF(256); returns 0 (fail-closed) when a == 0.
inline constexpr uint8_t gf256_inv(uint8_t a, bool* ok = nullptr) noexcept {
    if (a == 0u) {
        if (ok) *ok = false;
        return 0u;
    }
    if (ok) *ok = true;
    return kGf256.exp[255u - static_cast<size_t>(kGf256.log[a])];
}

// Division a / b in GF(256); returns 0 (fail-closed) when b == 0.
inline constexpr uint8_t gf256_div(uint8_t a, uint8_t b, bool* ok = nullptr) noexcept {
    if (b == 0u) {
        if (ok) *ok = false;
        return 0u;
    }
    if (ok) *ok = true;
    if (a == 0u) return 0u;
    return kGf256.exp[static_cast<size_t>(kGf256.log[a]) + 255u -
                      static_cast<size_t>(kGf256.log[b])];
}

// Independent carryless peasant multiplication mod 0x11D for table verification.
inline constexpr uint8_t gf256_mul_peasant(uint8_t a, uint8_t b) noexcept {
    uint16_t res = 0u;
    uint16_t aa = a;
    uint16_t bb = b;
    while (bb != 0u) {
        if (bb & 1u) res = static_cast<uint16_t>(res ^ aa);
        aa = static_cast<uint16_t>(aa << 1u);
        if (aa & 0x100u) aa = static_cast<uint16_t>(aa ^ kGf256Poly);
        bb = static_cast<uint16_t>(bb >> 1u);
    }
    return static_cast<uint8_t>(res);
}

inline constexpr bool gf256_is_supported_page_size(size_t page_len) noexcept {
    return page_len >= kFountainMinPageBytes && page_len <= kFountainMaxPageBytes;
}

// Deterministic nonzero GF(256) repair coefficients in 1..255 via SplitMix64.
inline std::vector<uint8_t> gf256_repair_coeffs(int k, int repair_idx, uint64_t seed) {
    std::vector<uint8_t> coeffs;
    if (k <= 0 || repair_idx < 0) return coeffs;
    SplitMix64 rng(splitmix64_mix(
        seed ^ (static_cast<uint64_t>(repair_idx + 1) * 0x9E3779B97F4A7C15ULL)));
    coeffs.resize(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        coeffs[static_cast<size_t>(i)] = static_cast<uint8_t>(1ULL + rng.next_bound(255ULL));
    }
    return coeffs;
}

// Encode one rateless repair page: out = sum_{i=0}^{k-1} coeffs[i] * pages[i] over GF(256).
// Supports arbitrary page_len >= 1 (including full 64 B .. 64 KiB KV pages).
inline bool gf256_encode_repair(const std::vector<std::vector<uint8_t>>& pages,
                                size_t page_len,
                                const std::vector<uint8_t>& coeffs,
                                std::vector<uint8_t>& out_payload) {
    if (pages.empty() || page_len == 0u || coeffs.size() != pages.size()) return false;
    for (const auto& p : pages) {
        if (p.size() != page_len) return false;
    }
    out_payload.assign(page_len, uint8_t{0});
    for (size_t idx = 0; idx < pages.size(); ++idx) {
        const uint8_t c = coeffs[idx];
        if (c == 0u) continue;
        const size_t lc = static_cast<size_t>(kGf256.log[c]);
        const auto& src = pages[idx];
        if (c == 1u) {
            for (size_t b = 0; b < page_len; ++b) out_payload[b] ^= src[b];
        } else {
            for (size_t b = 0; b < page_len; ++b) {
                const uint8_t sb = src[b];
                if (sb != 0u) {
                    out_payload[b] ^= kGf256.exp[lc + static_cast<size_t>(kGf256.log[sb])];
                }
            }
        }
    }
    return true;
}

struct Gf256RepairSymbol {
    std::vector<uint8_t> coeffs;   // length k
    std::vector<uint8_t> payload;  // length page_len
};

// Exact GF(256) full-pivot Gauss-Jordan decoder:
//   - sys_present[i] != 0 means systematic page i survived and sys_pages[i] holds it.
//   - repairs holds received repair symbols (coeffs of length k, payload of length page_len).
// Peels known systematic variables first, then solves the reduced n_eq x n_miss system
// via full-pivot Gauss-Jordan elimination over GF(256). Fails closed if rank < n_miss.
inline bool gf256_gaussian_decode(int k,
                                  size_t page_len,
                                  const std::vector<uint8_t>& sys_present,
                                  const std::vector<std::vector<uint8_t>>& sys_pages,
                                  const std::vector<Gf256RepairSymbol>& repairs,
                                  std::vector<std::vector<uint8_t>>& out_pages) {
    out_pages.clear();
    if (k <= 0 || page_len == 0u) return false;
    const size_t sk = static_cast<size_t>(k);
    if (sys_present.size() != sk || sys_pages.size() != sk) return false;

    std::vector<size_t> missing;
    std::vector<size_t> known;
    missing.reserve(sk);
    known.reserve(sk);
    for (size_t i = 0; i < sk; ++i) {
        if (sys_present[i]) {
            if (sys_pages[i].size() != page_len) return false;
            known.push_back(i);
        } else {
            missing.push_back(i);
        }
    }

    const size_t n_miss = missing.size();
    if (n_miss == 0u) {
        out_pages = sys_pages;
        return true;
    }
    if (repairs.size() < n_miss) return false;

    const size_t n_eq = repairs.size();
    std::vector<uint8_t> mat(n_eq * n_miss, uint8_t{0});
    std::vector<std::vector<uint8_t>> rhs(n_eq, std::vector<uint8_t>(page_len, uint8_t{0}));

    // Peel known systematic pages from every repair equation.
    for (size_t r = 0; r < n_eq; ++r) {
        const auto& rep = repairs[r];
        if (rep.coeffs.size() != sk || rep.payload.size() != page_len) return false;
        auto& y = rhs[r];
        y = rep.payload;
        for (size_t ki : known) {
            const uint8_t c = rep.coeffs[ki];
            if (c == 0u) continue;
            const auto& src = sys_pages[ki];
            if (c == 1u) {
                for (size_t b = 0; b < page_len; ++b) y[b] ^= src[b];
            } else {
                const size_t lc = static_cast<size_t>(kGf256.log[c]);
                for (size_t b = 0; b < page_len; ++b) {
                    const uint8_t sb = src[b];
                    if (sb != 0u) {
                        y[b] ^= kGf256.exp[lc + static_cast<size_t>(kGf256.log[sb])];
                    }
                }
            }
        }
        for (size_t c = 0; c < n_miss; ++c) {
            mat[r * n_miss + c] = rep.coeffs[missing[c]];
        }
    }

    // Full-pivot Gauss-Jordan elimination over GF(256) with column permutation tracking.
    std::vector<size_t> col_perm(n_miss);
    std::iota(col_perm.begin(), col_perm.end(), size_t{0});

    for (size_t step = 0; step < n_miss; ++step) {
        size_t piv_r = n_eq;
        size_t piv_c = n_miss;
        for (size_t r = step; r < n_eq && piv_r == n_eq; ++r) {
            for (size_t c = step; c < n_miss; ++c) {
                if (mat[r * n_miss + c] != 0u) {
                    piv_r = r;
                    piv_c = c;
                    break;
                }
            }
        }
        if (piv_r == n_eq) return false;  // rank < n_miss (fail-closed)

        if (piv_r != step) {
            for (size_t c = step; c < n_miss; ++c) {
                std::swap(mat[step * n_miss + c], mat[piv_r * n_miss + c]);
            }
            rhs[step].swap(rhs[piv_r]);
        }
        if (piv_c != step) {
            for (size_t r = 0; r < n_eq; ++r) {
                std::swap(mat[r * n_miss + step], mat[r * n_miss + piv_c]);
            }
            std::swap(col_perm[step], col_perm[piv_c]);
        }

        const uint8_t piv_val = mat[step * n_miss + step];
        if (piv_val != 1u) {
            const uint8_t inv_p = kGf256.exp[255u - static_cast<size_t>(kGf256.log[piv_val])];
            const size_t linv = static_cast<size_t>(kGf256.log[inv_p]);
            mat[step * n_miss + step] = 1u;
            for (size_t c = step + 1u; c < n_miss; ++c) {
                const uint8_t ac = mat[step * n_miss + c];
                if (ac != 0u) {
                    mat[step * n_miss + c] =
                        kGf256.exp[linv + static_cast<size_t>(kGf256.log[ac])];
                }
            }
            auto& yrow = rhs[step];
            for (size_t b = 0; b < page_len; ++b) {
                const uint8_t yb = yrow[b];
                if (yb != 0u) {
                    yrow[b] = kGf256.exp[linv + static_cast<size_t>(kGf256.log[yb])];
                }
            }
        }

        const auto& ypiv = rhs[step];
        for (size_t r = 0; r < n_eq; ++r) {
            if (r == step) continue;
            const uint8_t fac = mat[r * n_miss + step];
            if (fac == 0u) continue;
            mat[r * n_miss + step] = 0u;
            const size_t lfac = static_cast<size_t>(kGf256.log[fac]);
            for (size_t c = step + 1u; c < n_miss; ++c) {
                const uint8_t ac = mat[step * n_miss + c];
                if (ac != 0u) {
                    mat[r * n_miss + c] ^=
                        kGf256.exp[lfac + static_cast<size_t>(kGf256.log[ac])];
                }
            }
            auto& yr = rhs[r];
            if (fac == 1u) {
                for (size_t b = 0; b < page_len; ++b) yr[b] ^= ypiv[b];
            } else {
                for (size_t b = 0; b < page_len; ++b) {
                    const uint8_t yb = ypiv[b];
                    if (yb != 0u) {
                        yr[b] ^= kGf256.exp[lfac + static_cast<size_t>(kGf256.log[yb])];
                    }
                }
            }
        }
    }

    // Reassemble all k pages using col_perm to map reduced vars back to missing indices.
    out_pages.assign(sk, {});
    for (size_t ki : known) {
        out_pages[ki] = sys_pages[ki];
    }
    for (size_t idx = 0; idx < n_miss; ++idx) {
        out_pages[missing[col_perm[idx]]] = std::move(rhs[idx]);
    }
    return true;
}

// 2-state Gilbert-Elliott burst-erasure channel:
// Exact stationary erasure probability == p_loss, exact mean burst length == mean_burst.
inline std::vector<uint8_t> gilbert_elliott_burst_erasure(int n_pkts,
                                                          double p_loss,
                                                          double mean_burst,
                                                          SplitMix64& rng) {
    std::vector<uint8_t> lost(static_cast<size_t>(std::max(0, n_pkts)), uint8_t{0});
    if (n_pkts <= 0 || p_loss <= 0.0) return lost;
    if (p_loss >= 1.0) {
        std::fill(lost.begin(), lost.end(), uint8_t{1});
        return lost;
    }
    const double r_exit = 1.0 / std::max(1.0, mean_burst);
    const double p_enter = r_exit * p_loss / (1.0 - p_loss);
    bool in_bad = (rng.next_double() < p_loss);
    for (int i = 0; i < n_pkts; ++i) {
        if (in_bad) {
            lost[static_cast<size_t>(i)] = 1u;
            if (rng.next_double() < r_exit) in_bad = false;
        } else {
            if (rng.next_double() < p_enter) in_bad = true;
        }
    }
    return lost;
}

struct FountainSpillTiming {
    double page_wire_us = 0.0;
    double n_pages_spill = 0.0;
    double ideal_spill_s = 0.0;
    double arq_spill_s = 0.0;
    double rs_spill_s = 0.0;
    double fountain_spill_s = 0.0;
    double speedup_vs_arq = 0.0;
};

// Exact spill timing model over OCuLink (default: 11,316.2 MiB, 64 KiB pages,
// 6.20 GB/s, 15 us RTT).
inline FountainSpillTiming compute_fountain_spill_timing(int k,
                                                         int rs_n,
                                                         double arq_avg_tx_per_page,
                                                         double arq_avg_rtt_per_page,
                                                         double fountain_mean_tx_syms,
                                                         double spill_mib = kDefaultSpillMiB,
                                                         double oculink_gbs = kDefaultOCuLinkGBs,
                                                         double rtt_us = kDefaultOCuLinkRttUs,
                                                         size_t page_bytes = kDefaultKvPageBytes) {
    FountainSpillTiming t;
    const double page_kib = static_cast<double>(page_bytes) / 1024.0;
    t.page_wire_us = static_cast<double>(page_bytes) / (oculink_gbs * 1e9) * 1e6;
    t.n_pages_spill = (spill_mib * 1024.0) / page_kib;
    t.ideal_spill_s = t.n_pages_spill * t.page_wire_us * 1e-6;
    t.arq_spill_s =
        t.n_pages_spill * (arq_avg_tx_per_page * t.page_wire_us + arq_avg_rtt_per_page * rtt_us) * 1e-6;
    t.rs_spill_s =
        t.n_pages_spill * (static_cast<double>(rs_n) / static_cast<double>(k)) * t.page_wire_us * 1e-6;
    t.fountain_spill_s =
        t.n_pages_spill * (fountain_mean_tx_syms / static_cast<double>(k)) * t.page_wire_us * 1e-6;
    if (t.fountain_spill_s > 0.0) {
        t.speedup_vs_arq = t.arq_spill_s / t.fountain_spill_s;
    }
    return t;
}

}  // namespace w147d
}  // namespace nemochonk
}  // namespace hf
