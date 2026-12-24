// PF-3 W8-9 CPU test: Wide Key-Outer StreamIndex planner (P1), Theorem-5 adaptive max(K-PCA, Q-PCA)
// 0-FN screener, and M=64 Tile-Union sparse FA2 planner. 0% GPU. Standalone build:
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Inefon/include nefon/tests/test_pca_dsa_prefill_cpu.cpp
#include "nemochonk_pca_dsa_prefill.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace hf::nemochonk::pca_dsa;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

constexpr size_t kMiB = 1ULL << 20;
constexpr size_t k4M  = 4ULL << 20;
constexpr size_t k8M  = 8ULL << 20;

const char* mode_name(PcaMode m) { return m == PcaMode::K_PCA ? "K-PCA" : "Q-PCA"; }

// ============================================================================
// Part A: WideKeyOuterSweepPlanner
// ============================================================================
void test_part_a_causal_blocks_bruteforce(size_t L, size_t S, size_t B) {
    size_t total_pairs = 0;
    size_t blocks = 0;
    for (size_t q_lo = 0; q_lo < L; q_lo += S) {
        const size_t q_hi = std::min(q_lo + S, L);
        // Sweep order: this super-batch streams exactly keys [0, keys_read) once, then masks inside.
        const size_t keys_read = causal_keys_read(q_hi, B, L);
        check(keys_read >= q_hi, "A: super-batch streams every causal key (keys_read >= q_hi)");
        check(keys_read <= ((q_hi - 1) / B + 1) * B, "A: never reads a strictly-future key chunk");
        check(keys_read <= L, "A: keys_read capped at L");
        for (size_t k_lo = 0; k_lo < L; k_lo += B) {
            const size_t k_hi = std::min(k_lo + B, L);
            const bool needed = causal_block_needed(q_lo, q_hi, k_lo, k_hi);
            const size_t pairs = causal_scored_pairs(q_lo, q_hi, k_lo, k_hi);
            // Brute force: causal pairs, future pairs.
            size_t brute_causal = 0, brute_future = 0;
            for (size_t q = q_lo; q < q_hi; ++q) {
                for (size_t k = k_lo; k < k_hi; ++k) {
                    if (causal_key_scored(q, k)) ++brute_causal; else ++brute_future;
                }
            }
            check(needed == (brute_causal > 0), "A: block needed iff it holds a causal pair");
            check(pairs == brute_causal, "A: causal_scored_pairs == brute force");
            // Strictly-future block: no pair scored. Strictly-past block: all pairs scored.
            if (k_lo >= q_hi) check(!needed && pairs == 0, "A: strictly-future block scores nothing (0 leakage)");
            if (k_hi <= q_lo) check(pairs == (q_hi - q_lo) * (k_hi - k_lo), "A: strictly-past block scores every pair");
            // Keys beyond keys_read must all be future for this super-batch.
            if (k_lo >= keys_read) check(!needed, "A: no needed block starts beyond keys_read");
            total_pairs += pairs;
            ++blocks;
        }
    }
    check(total_pairs == L * (L + 1) / 2, "A: every causal (q,k<=q) pair is scored exactly once");
    std::printf("  L=%zu S=%zu B=%zu: %zu blocks, scored pairs=%zu == L(L+1)/2, 0 future leakage\n",
                L, S, B, blocks, total_pairs);
}

void test_part_a_wide_key_outer_sweep() {
    std::printf("[1/3] Part A: WideKeyOuterSweepPlanner (PF-3 P1 wide key-outer StreamIndex sweep)\n");

    // A1: exact causal block algebra against brute force with ragged edges (S and B do not divide L).
    test_part_a_causal_blocks_bruteforce(5000, 1024, 700);
    test_part_a_causal_blocks_bruteforce(4100, 1024, 16384);   // key chunk wider than the super-batch
    test_part_a_causal_blocks_bruteforce(97, 64, 8);
    {
        bool ok = true;
        for (size_t q = 0; q < 40; ++q)
            for (size_t k = 0; k < 40; ++k) ok = ok && (causal_key_scored(q, k) == (k <= q));
        check(ok, "A: causal_key_scored(q,k) == (k <= q) on the full 40x40 grid");
    }

    // A2: 4M / 8M plans for every allowed S_sb: exact MALL footprint; S_sb=4096 must cut PCIe >= 120x.
    std::printf("  %-4s %-5s %-9s %-13s %-10s %-12s %-9s %-10s\n",
                "L", "S_sb", "MALL MiB", "legacy idx_k", "legacy s", "wide idx_k", "wide s", "reduction");
    for (size_t L : {k4M, k8M}) {
        const char* ln = (L == k4M) ? "4M" : "8M";
        const WideKeyOuterSweepPlan p4096 = plan_wide_key_outer_sweep(L, 4096);
        for (size_t S : {1024, 2048, 4096}) {
            const WideKeyOuterSweepPlan p = plan_wide_key_outer_sweep(L, S);
            check(p.valid, "A: plan valid for S_sb in [1024, 4096] (multiple of 64)");
            check(p.mall_q_bytes == S * 1024 && p.mall_q_bytes >= 1 * kMiB && p.mall_q_bytes <= 4 * kMiB,
                  "A: resident FP16 Q is exactly 1..4 MiB");
            check(p.mall_footprint_bytes == p.mall_q_bytes + p.mall_w_bytes + p.mall_key_chunk_bytes + p.mall_score_tile_bytes,
                  "A: MALL footprint is the exact sum of its parts");
            check(p.mall_footprint_bytes <= 16 * kMiB, "A: MALL footprint <= 16 MiB");
            check(p.mall_ok, "A: mall_ok (<= 16 MiB <= 96 MiB MALL)");
            check(p.wide.wall_s < p.legacy.wall_s, "A: wide wall-clock < legacy wall-clock");
            check(p.legacy.idx_k_bytes == p4096.legacy.idx_k_bytes, "A: legacy estimate independent of S_sb");
            // Legacy must reproduce PF-3's 9 L^2 closed form (whole-chunk diagonal reads add < 2%).
            const double ratio = static_cast<double>(p.legacy.idx_k_bytes) / legacy_mt2_report_bytes(L);
            check(ratio > 0.999 && ratio < 1.02, "A: legacy MT=2 estimate matches 9 L^2 within 2%");
            check(p.wide.q_h2d_bytes == p.legacy.q_h2d_bytes, "A: Q upload identical between tilings");
            if (S == 1024) {
                check(p.idx_k_reduction_x >= 30.0, "A: S_sb=1024 gives >= 30x (32x nominal)");
            } else if (S == 2048) {
                check(p.idx_k_reduction_x >= 60.0, "A: S_sb=2048 gives >= 60x (64x nominal)");
            } else {
                check(p.idx_k_reduction_x >= 120.0, "A: S_sb=4096 idx_k PCIe reduction >= 120x (4M and 8M)");
                check(p.wide.idx_k_bytes * 120 <= p.legacy.idx_k_bytes, "A: wide bytes * 120 <= legacy bytes (integer form)");
                if (L == k4M) {
                    check(p.legacy.wall_s > 6000.0 && p.legacy.wall_s < 6700.0, "A: legacy 4M wall ~= 6,333 s");
                    check(p.wide.wall_s < 60.0, "A: wide 4M wall < 60 s (PF-3: 47 s)");
                } else {
                    check(p.legacy.wall_s > 24000.0 && p.legacy.wall_s < 26000.0, "A: legacy 8M wall ~= 25,333 s");
                    check(p.wide.wall_s < 230.0, "A: wide 8M wall < 230 s (PF-3: 189 s)");
                }
            }
            std::printf("  %-4s %-5zu %-9.2f %-13.1f %-10.1f %-12.2f %-9.1f %-10.2fx\n",
                        ln, S, static_cast<double>(p.mall_footprint_bytes) / kMiB,
                        static_cast<double>(p.legacy.idx_k_bytes) / 1e12, p.legacy.wall_s,
                        static_cast<double>(p.wide.idx_k_bytes) / 1e9, p.wide.wall_s, p.idx_k_reduction_x);
        }
        const WideKeyOuterSweepPlan p1 = plan_wide_key_outer_sweep(L, 1024);
        const WideKeyOuterSweepPlan p2 = plan_wide_key_outer_sweep(L, 2048);
        check(p4096.idx_k_reduction_x > p2.idx_k_reduction_x && p2.idx_k_reduction_x > p1.idx_k_reduction_x,
              "A: reduction is monotone in S_sb");
        std::printf("  %s: legacy MT=2 %.1f TB -> %.1f s | wide S_sb=4096 %.2f GB -> %.1f s | %.2fx | Q upload %.0f GiB | VRAM top-k state %zu MiB\n",
                    ln, static_cast<double>(p4096.legacy.idx_k_bytes) / 1e12, p4096.legacy.wall_s,
                    static_cast<double>(p4096.wide.idx_k_bytes) / 1e9, p4096.wide.wall_s, p4096.idx_k_reduction_x,
                    static_cast<double>(p4096.wide.q_h2d_bytes) / (1ULL << 30), p4096.vram_running_topk_bytes >> 20);
    }

    // A3: validation of S_sb.
    check(!plan_wide_key_outer_sweep(k4M, 512).valid, "A: S_sb=512 rejected (< 1024)");
    check(!plan_wide_key_outer_sweep(k4M, 8192).valid, "A: S_sb=8192 rejected (> 4096)");
    check(!plan_wide_key_outer_sweep(k4M, 1000).valid, "A: S_sb=1000 rejected (not a multiple of 64)");
    check(!plan_wide_key_outer_sweep(0, 4096).valid, "A: L=0 rejected");
    check(plan_wide_key_outer_sweep(1, 1024).valid, "A: L=1 accepted (single partial super-batch)");
    check(plan_wide_key_outer_sweep(1, 1024).wide.idx_k_bytes == kIdxKBytesPerTok * kDsaLayers,
          "A: L=1 streams exactly one idx_k row per layer");
}

// ============================================================================
// Test-only offline PCA calibration (Jacobi eigen-decomposition; not part of the header contract)
// ============================================================================
void gram_schmidt_rows(std::vector<double>& M, int rows, int cols) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < i; ++j) {
            double d = 0.0;
            for (int c = 0; c < cols; ++c) d += M[static_cast<size_t>(i) * cols + c] * M[static_cast<size_t>(j) * cols + c];
            for (int c = 0; c < cols; ++c) M[static_cast<size_t>(i) * cols + c] -= d * M[static_cast<size_t>(j) * cols + c];
        }
        double n2 = 0.0;
        for (int c = 0; c < cols; ++c) n2 += M[static_cast<size_t>(i) * cols + c] * M[static_cast<size_t>(i) * cols + c];
        const double inv = 1.0 / std::sqrt(n2);
        for (int c = 0; c < cols; ++c) M[static_cast<size_t>(i) * cols + c] *= inv;
    }
}

// Symmetric Jacobi: A (n x n, row-major, copy destroyed) -> eigenvalues (descending) + eigenvectors
// (columns of evec, n x n, aligned with evals).
void jacobi_eigen(std::vector<double> A, int n, std::vector<double>& evals, std::vector<double>& evec) {
    evec.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) evec[static_cast<size_t>(i) * n + i] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0, diag = 0.0;
        for (int i = 0; i < n; ++i) {
            diag += A[static_cast<size_t>(i) * n + i] * A[static_cast<size_t>(i) * n + i];
            for (int j = i + 1; j < n; ++j) off += A[static_cast<size_t>(i) * n + j] * A[static_cast<size_t>(i) * n + j];
        }
        if (off <= 1e-30 * diag) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[static_cast<size_t>(p) * n + q];
                if (std::abs(apq) <= 1e-300) continue;
                const double app = A[static_cast<size_t>(p) * n + p];
                const double aqq = A[static_cast<size_t>(q) * n + q];
                const double theta = (aqq - app) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (int k = 0; k < n; ++k) {   // A <- A G
                    const double akp = A[static_cast<size_t>(k) * n + p];
                    const double akq = A[static_cast<size_t>(k) * n + q];
                    A[static_cast<size_t>(k) * n + p] = c * akp - s * akq;
                    A[static_cast<size_t>(k) * n + q] = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {   // A <- G^T A
                    const double apk = A[static_cast<size_t>(p) * n + k];
                    const double aqk = A[static_cast<size_t>(q) * n + k];
                    A[static_cast<size_t>(p) * n + k] = c * apk - s * aqk;
                    A[static_cast<size_t>(q) * n + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {   // evec <- evec G
                    const double vkp = evec[static_cast<size_t>(k) * n + p];
                    const double vkq = evec[static_cast<size_t>(k) * n + q];
                    evec[static_cast<size_t>(k) * n + p] = c * vkp - s * vkq;
                    evec[static_cast<size_t>(k) * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return A[static_cast<size_t>(a) * n + a] > A[static_cast<size_t>(b) * n + b]; });
    evals.resize(static_cast<size_t>(n));
    std::vector<double> sorted(static_cast<size_t>(n) * n);
    for (int j = 0; j < n; ++j) {
        evals[static_cast<size_t>(j)] = A[static_cast<size_t>(order[static_cast<size_t>(j)]) * n + order[static_cast<size_t>(j)]];
        for (int i = 0; i < n; ++i) sorted[static_cast<size_t>(i) * n + j] = evec[static_cast<size_t>(i) * n + order[static_cast<size_t>(j)]];
    }
    evec.swap(sorted);
}

// Entropy effective rank exp(H) of the eigenvalue spectrum (PF-3 "effR").
double effective_rank(const std::vector<double>& evals) {
    double tot = 0.0;
    for (double e : evals) tot += std::max(e, 0.0);
    double h = 0.0;
    for (double e : evals) {
        const double p = std::max(e, 0.0) / tot;
        if (p > 1e-15) h -= p * std::log(p);
    }
    return std::exp(h);
}

// Fit a top-r PCA basis from row-major samples X (rows x 128): centred on the mean (K-PCA) or uncentred (Q-PCA).
double fit_pca_basis(const std::vector<double>& X, int rows, bool centered, int r, PcaMode mode, PcaBasis& out) {
    std::vector<double> mu(kIdxDim, 0.0);
    if (centered) {
        for (int i = 0; i < rows; ++i)
            for (int c = 0; c < kIdxDim; ++c) mu[static_cast<size_t>(c)] += X[static_cast<size_t>(i) * kIdxDim + c] / rows;
    }
    std::vector<double> C(static_cast<size_t>(kIdxDim) * kIdxDim, 0.0);
    std::vector<double> xc(kIdxDim);
    for (int i = 0; i < rows; ++i) {
        for (int c = 0; c < kIdxDim; ++c) xc[static_cast<size_t>(c)] = X[static_cast<size_t>(i) * kIdxDim + c] - mu[static_cast<size_t>(c)];
        for (int a = 0; a < kIdxDim; ++a)
            for (int b = 0; b < kIdxDim; ++b) C[static_cast<size_t>(a) * kIdxDim + b] += xc[static_cast<size_t>(a)] * xc[static_cast<size_t>(b)] / rows;
    }
    std::vector<double> evals, evec;
    jacobi_eigen(C, kIdxDim, evals, evec);
    out.r = r;
    out.mode = mode;
    for (int c = 0; c < kIdxDim; ++c) out.mu[c] = centered ? mu[static_cast<size_t>(c)] : 0.0;
    for (int j = 0; j < r; ++j)
        for (int c = 0; c < kIdxDim; ++c) out.U[j][c] = evec[static_cast<size_t>(c) * kIdxDim + j];   // column j = row j
    std::vector<double> rowsM(out.U[0], out.U[0] + static_cast<size_t>(r) * kIdxDim);
    gram_schmidt_rows(rowsM, r, kIdxDim);                                                              // exact orthonormal rows
    for (int j = 0; j < r; ++j)
        for (int c = 0; c < kIdxDim; ++c) out.U[j][c] = rowsM[static_cast<size_t>(j) * kIdxDim + c];
    for (int j = r; j < kPcaMaxRank; ++j)
        for (int c = 0; c < kIdxDim; ++c) out.U[j][c] = 0.0;
    return effective_rank(evals);
}

// ============================================================================
// Part B: AdaptivePca0FnScreener on synthetic low-rank Core-v6-like layers
// ============================================================================
struct Spectrum {
    int    flat = 0;       // leading singular values held at 1
    double knee = 16.0;    // then geometric decay exp(-(i - flat) / knee); knee >= 1e8 == isotropic
};

// A vector is built from weighted components, each in its own orthonormal direction set:
//   v = sum_c sqrt(w_c) * sum_i z_i sigma^c_i B_c[i],  E||v||^2 = sum_c w_c.  B_0 = shared U, B_1 = private V.
struct Comp { double w; int basis; Spectrum s; };

struct LayerSpec {
    std::vector<Comp> q, k;
    double q_mu_frac   = 0.0;   // fraction of query energy along the key-mean direction (added component)
    double k_mean_norm = 0.0;   // ||mu|| added to every key
};

struct Layer {
    int N = 0, Mq = 0, MqCal = 0;
    std::vector<double> K;      // N x 128
    std::vector<double> Q;      // Mq x 4 x 128 (evaluation queries, held out of the Q-PCA fit)
    std::vector<double> Qcal;   // MqCal x 4 x 128 (offline calibration queries for the Q-PCA fit)
    std::vector<double> W;      // Mq x 4 signed head weights
    double neg_frac = 0.0;
};

Layer make_layer(std::mt19937& rng, int N, int Mq, int MqCal, const LayerSpec& spec, double neg_prob) {
    Layer L;
    L.N = N;
    L.Mq = Mq;
    L.MqCal = MqCal;
    std::normal_distribution<double> g(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> U[2];
    for (auto& B : U) {
        B.assign(static_cast<size_t>(kIdxDim) * kIdxDim, 0.0);
        for (auto& v : B) v = g(rng);
        gram_schmidt_rows(B, kIdxDim, kIdxDim);
    }
    std::vector<double> mu_hat(kIdxDim);
    {
        double n = 0.0;
        for (auto& v : mu_hat) { v = g(rng); n += v * v; }
        for (auto& v : mu_hat) v = 1.0 / std::sqrt(n);   // unit direction of the key mean
    }

    auto sigma = [](const Spectrum& s, int i) {
        return (i < s.flat) ? 1.0 : std::exp(-static_cast<double>(i - s.flat) / s.knee);
    };
    auto draw = [&](const std::vector<Comp>& comps, double* out) {
        for (int c = 0; c < kIdxDim; ++c) out[c] = 0.0;
        for (const Comp& comp : comps) {
            std::vector<double> s(kIdxDim);
            double n2 = 0.0;
            for (int i = 0; i < kIdxDim; ++i) {
                s[static_cast<size_t>(i)] = sigma(comp.s, i);
                n2 += s[static_cast<size_t>(i)] * s[static_cast<size_t>(i)];
            }
            const double sc = std::sqrt(comp.w / n2);
            const std::vector<double>& B = U[comp.basis];
            for (int i = 0; i < kIdxDim; ++i) {
                const double z = g(rng) * s[static_cast<size_t>(i)] * sc;
                for (int c = 0; c < kIdxDim; ++c) out[c] += z * B[static_cast<size_t>(i) * kIdxDim + c];
            }
        }
    };
    L.K.assign(static_cast<size_t>(N) * kIdxDim, 0.0);
    for (int j = 0; j < N; ++j) {
        double* k = &L.K[static_cast<size_t>(j) * kIdxDim];
        draw(spec.k, k);
        for (int c = 0; c < kIdxDim; ++c) k[c] += spec.k_mean_norm * mu_hat[static_cast<size_t>(c)];
    }
    auto draw_queries = [&](int M, std::vector<double>& Q, std::vector<double>* W) {
        Q.assign(static_cast<size_t>(M) * kIdxHeads * kIdxDim, 0.0);
        if (W) W->assign(static_cast<size_t>(M) * kIdxHeads, 0.0);
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < kIdxHeads; ++h) {
                double* q = &Q[(static_cast<size_t>(m) * kIdxHeads + h) * kIdxDim];
                draw(spec.q, q);
                // E||q||^2 = (1 - f) * sum_c w_c + f = 1 with fraction f of the energy along the key mean.
                const double f = spec.q_mu_frac;
                for (int c = 0; c < kIdxDim; ++c) q[c] = q[c] * std::sqrt(1.0 - f) + std::sqrt(f) * mu_hat[static_cast<size_t>(c)];
                if (W) {
                    const double sign = (u01(rng) < neg_prob) ? -1.0 : 1.0;
                    (*W)[static_cast<size_t>(m) * kIdxHeads + h] = sign * (0.5 + 0.5 * u01(rng));
                }
            }
        }
    };
    draw_queries(Mq, L.Q, &L.W);
    draw_queries(MqCal, L.Qcal, nullptr);
    int neg = 0;
    for (double w : L.W) neg += (w < 0.0) ? 1 : 0;
    L.neg_frac = static_cast<double>(neg) / static_cast<double>(L.W.size());
    return L;
}

struct EvalResult {
    double skip     = 0.0;   // pruned fraction over all (query, key) pairs
    int    fn       = 0;     // true top-K members pruned
    int    ub_viol  = 0;     // pairs with ub < exact score (must be 0)
    int    pairs    = 0;
};

EvalResult eval_layer(const Layer& L, const PcaBasis& B, const AdaptivePca0FnScreener& sc, int topk) {
    EvalResult r;
    std::vector<KeyProj> kp(static_cast<size_t>(L.N));
    for (int j = 0; j < L.N; ++j) project_key(&L.K[static_cast<size_t>(j) * kIdxDim], B, kp[static_cast<size_t>(j)]);
    std::vector<double> exact(static_cast<size_t>(L.N));
    for (int m = 0; m < L.Mq; ++m) {
        QueryProj qp;
        const double (*q)[kIdxDim] = reinterpret_cast<const double (*)[kIdxDim]>(&L.Q[static_cast<size_t>(m) * kIdxHeads * kIdxDim]);
        const double* w = &L.W[static_cast<size_t>(m) * kIdxHeads];
        project_query(q, w, B, qp);
        for (int j = 0; j < L.N; ++j) exact[static_cast<size_t>(j)] = exact_signed_relu_score(q, w, &L.K[static_cast<size_t>(j) * kIdxDim]);
        std::vector<double> sorted(exact);
        std::nth_element(sorted.begin(), sorted.begin() + (L.N - topk), sorted.end());
        const double tau = sorted[static_cast<size_t>(L.N - topk)];   // topk-th largest exact score
        for (int j = 0; j < L.N; ++j) {
            const double ub = sc.certified_ub(qp, kp[static_cast<size_t>(j)]);
            const bool keep = ub >= tau;
            const double s = exact[static_cast<size_t>(j)];
            r.ub_viol += (ub < s) ? 1 : 0;
            r.fn += (s >= tau && !keep) ? 1 : 0;
            r.skip += keep ? 0.0 : 1.0;
            ++r.pairs;
        }
    }
    r.skip /= static_cast<double>(r.pairs);
    return r;
}

// Offline calibration: K-PCA from the keys (centred), Q-PCA from the held-out calibration queries (uncentred).
void fit_layer_bases(const Layer& L, PcaBasis (&out)[2], double& effK, double& effQ) {
    effK = fit_pca_basis(L.K, L.N, true, 96, PcaMode::K_PCA, out[0]);
    effQ = fit_pca_basis(L.Qcal, L.MqCal * kIdxHeads, false, 96, PcaMode::Q_PCA, out[1]);
}

void test_part_b_adaptive_pca_screener() {
    std::printf("[2/3] Part B: AdaptivePca0FnScreener (Theorem 5 max(K-PCA, Q-PCA) 0-FN)\n");

    // B1: Theorem 1A sign handling on hand values.
    check(signed_relu_head_ub(2.0, 1.0, 0.5) == 3.0, "B1: w>0 -> w*ReLU(z+e)");
    check(signed_relu_head_ub(-2.0, 1.0, 0.5) == -1.0, "B1: w<0 -> w*ReLU(z-e)");
    check(signed_relu_head_ub(-2.0, 0.3, 0.5) == 0.0, "B1: w<0, z-e<0 -> 0 (true value is <= 0)");
    check(signed_relu_head_ub(2.0, -0.3, 0.5) == 0.4, "B1: w>0, z+e>0 -> w*(z+e)");
    check(signed_relu_head_ub(2.0, -1.0, 0.5) == 0.0, "B1: w>0, z+e<0 -> 0");
    check(signed_relu_head_ub(-2.0, 1.0, 0.5) >= -2.0 * 1.0, "B1: negative-weight bound >= w*ReLU(z)");
    check(AdaptivePca0FnScreener::adaptive_mode(0.10, 0.30) == PcaMode::Q_PCA, "B1: adaptive picks Q when Q skips more");
    check(AdaptivePca0FnScreener::adaptive_mode(0.30, 0.10) == PcaMode::K_PCA, "B1: adaptive picks K when K skips more");
    check(AdaptivePca0FnScreener::adaptive_mode(0.30, 0.30) == PcaMode::K_PCA, "B1: tie -> K");
    check(kGamma128F32 > 2.0 * kGamma128F64 && kGamma128F32 < 1e-5 && kGamma128F64 < 2e-14, "B1: gamma_128 constants");

    const int N = 4096, Mq = 256, MqCal = 2048, TOPK = 256;
    const double negp = 0.45;

    // B2: high-dimensional barrier (isotropic Gaussian keys/queries, no low-rank structure): the bound must
    // still be exact (0 FN, ub >= exact on every pair) even though it prunes nothing.
    {
        std::mt19937 rng(11u);
        LayerSpec iso;
        iso.q = {{1.0, 0, Spectrum{128, 1e9}}};
        iso.k = {{1.0, 0, Spectrum{128, 1e9}}};
        Layer L = make_layer(rng, N, 64, 64, iso, negp);
        PcaBasis bases[2];
        double effK = 0.0, effQ = 0.0;
        fit_layer_bases(L, bases, effK, effQ);
        EvalResult r = eval_layer(L, bases[0], AdaptivePca0FnScreener(64, PcaMode::K_PCA), TOPK);
        std::printf("  B2 isotropic (K_effR=%.1f, %.1f%% neg w): skip=%.2f%% FN=%d ub_violations=%d / %d pairs\n",
                    effK, 100.0 * L.neg_frac, 100.0 * r.skip, r.fn, r.ub_viol, r.pairs);
        check(effK > 100.0, "B2: isotropic layer has full effective rank");
        check(r.fn == 0 && r.ub_viol == 0, "B2: isotropic layer: 0 FN and ub >= exact everywhere");
        check(r.skip < 0.02, "B2: isotropic layer prunes ~nothing (high_dim_ball_barrier holds for PCA too)");
    }

    // B3: the PF-3 scenario.
    //   Layer A: Q is low rank (~20: 20%% along the key mean, sharp shared spectrum, small K-shaped tail,
    //            3%% isotropic) and K is broader (~60: flat top + knee, 3%% isotropic) -> Q-PCA must win.
    //   Layer B: Q is broad (flat + knee) while K is sharp but half of it lives in a private subspace V that
    //            Q's basis never sees -> K-PCA must win. Adaptive max() must beat both single-side means.
    std::mt19937 rng(20261223u);
    const Spectrum sharp{0, 16.0}, broad{34, 25.0}, isotropic{128, 1e9};
    LayerSpec specA;
    specA.q = {{0.65, 0, sharp}, {0.07, 0, broad}, {0.08, 0, isotropic}};
    specA.k = {{0.94, 0, broad}, {0.06, 0, isotropic}};
    specA.q_mu_frac = 0.20;
    specA.k_mean_norm = 0.5;
    LayerSpec specB;
    specB.q = {{0.77, 0, broad}, {0.03, 0, isotropic}};
    specB.k = {{0.345, 0, sharp}, {0.645, 1, sharp}, {0.01, 0, isotropic}};
    specB.q_mu_frac = 0.20;
    specB.k_mean_norm = 0.5;
    Layer A = make_layer(rng, N, Mq, MqCal, specA, negp);
    Layer Bsw = make_layer(rng, N, Mq, MqCal, specB, negp);
    check(A.neg_frac >= 0.40 && A.neg_frac <= 0.50, "B3: layer A has 40-50%% negative w_h");
    check(Bsw.neg_frac >= 0.40 && Bsw.neg_frac <= 0.50, "B3: layer B has 40-50%% negative w_h");

    PcaBasis basesA[2], basesB[2];
    double effK_A = 0.0, effQ_A = 0.0, effK_B = 0.0, effQ_B = 0.0;
    fit_layer_bases(A, basesA, effK_A, effQ_A);
    fit_layer_bases(Bsw, basesB, effK_B, effQ_B);
    std::printf("  Layer A: Q_effR=%.1f K_effR=%.1f neg_w=%.1f%% | Layer B: Q_effR=%.1f K_effR=%.1f neg_w=%.1f%%\n",
                effQ_A, effK_A, 100.0 * A.neg_frac, effQ_B, effK_B, 100.0 * Bsw.neg_frac);
    check(effQ_A >= 15.0 && effQ_A <= 35.0, "B3: layer A Q effective rank ~ 20 (real CV6 range 11.6-34.4)");
    check(effK_A >= 45.0 && effK_A <= 75.0, "B3: layer A K effective rank ~ 60");

    struct Row { int r; EvalResult kA, qA, kB, qB; };
    std::vector<Row> rows;
    std::printf("  %-3s | %-18s %-18s %-5s | %-18s %-18s %-5s\n", "r",
                "A: K-PCA skip/FN", "A: Q-PCA skip/FN", "Awin", "B: K-PCA skip/FN", "B: Q-PCA skip/FN", "Bwin");
    double sumK = 0.0, sumQ = 0.0, sumAdapt = 0.0;
    double skip64_adapt = 0.0, skip96_adapt = 0.0;
    int total_fn = 0, total_viol = 0, total_pairs = 0;
    for (int r : {32, 64, 96}) {
        Row row{};
        row.r = r;
        basesA[0].r = r; basesA[1].r = r; basesB[0].r = r; basesB[1].r = r;
        row.kA = eval_layer(A, basesA[0], AdaptivePca0FnScreener(r, PcaMode::K_PCA), TOPK);
        row.qA = eval_layer(A, basesA[1], AdaptivePca0FnScreener(r, PcaMode::Q_PCA), TOPK);
        row.kB = eval_layer(Bsw, basesB[0], AdaptivePca0FnScreener(r, PcaMode::K_PCA), TOPK);
        row.qB = eval_layer(Bsw, basesB[1], AdaptivePca0FnScreener(r, PcaMode::Q_PCA), TOPK);
        rows.push_back(row);
        const PcaMode adaptA = AdaptivePca0FnScreener::adaptive_mode(row.kA.skip, row.qA.skip);
        const PcaMode adaptB = AdaptivePca0FnScreener::adaptive_mode(row.kB.skip, row.qB.skip);
        const double bestA = std::max(row.kA.skip, row.qA.skip), bestB = std::max(row.kB.skip, row.qB.skip);
        std::printf("  %-3d | %7.2f%% / %-6d %7.2f%% / %-6d %-5s | %7.2f%% / %-6d %7.2f%% / %-6d %-5s\n",
                    r, 100.0 * row.kA.skip, row.kA.fn, 100.0 * row.qA.skip, row.qA.fn, mode_name(adaptA),
                    100.0 * row.kB.skip, row.kB.fn, 100.0 * row.qB.skip, row.qB.fn, mode_name(adaptB));
        check(mode_name(adaptA)[0] == (row.kA.skip >= row.qA.skip ? 'K' : 'Q'), "B3: adaptive mode == argmax on layer A");
        check(mode_name(adaptB)[0] == (row.kB.skip >= row.qB.skip ? 'K' : 'Q'), "B3: adaptive mode == argmax on layer B");
        for (const EvalResult* e : {&row.kA, &row.qA, &row.kB, &row.qB}) {
            total_fn += e->fn;
            total_viol += e->ub_viol;
            total_pairs += e->pairs;
            check(e->pairs == N * Mq, "B3: evaluated 4096 x 256 pairs");
        }
        check(row.kA.fn == 0 && row.qA.fn == 0 && row.kB.fn == 0 && row.qB.fn == 0,
              "B3: 0 False Negatives against exact full-D=128 Top-K (both modes, both layers)");
        check(row.kA.ub_viol == 0 && row.qA.ub_viol == 0 && row.kB.ub_viol == 0 && row.qB.ub_viol == 0,
              "B3: certified UB >= exact score on every (query, key) pair (both modes, both layers)");
        check(adaptA == PcaMode::Q_PCA, "B3: layer A (Q_effR~20, K_effR~60) selects Q-PCA");
        check(adaptB == PcaMode::K_PCA, "B3: layer B (broad Q, private-subspace K) selects K-PCA");
        if (r == 64) skip64_adapt = bestA;
        if (r == 96) skip96_adapt = bestA;
        sumK += 0.5 * (row.kA.skip + row.kB.skip);
        sumQ += 0.5 * (row.qA.skip + row.qB.skip);
        sumAdapt += 0.5 * (bestA + bestB);
    }
    std::printf("  Totals over 2 layers x 2 modes x 3 ranks: %d pairs, FN=%d, ub_violations=%d\n",
                total_pairs, total_fn, total_viol);
    check(total_fn == 0 && total_viol == 0, "B3: aggregate 0 FN and 0 UB violations");
    check(skip64_adapt >= 0.35, "B3: adaptive skip >= 35%% at r=64 on layer A");
    check(skip96_adapt >= 0.70, "B3: adaptive skip >= 70%% at r=96 on layer A");
    check(skip96_adapt > skip64_adapt, "B3: more skip at r=96 than r=64");
    const double meanK = sumK / 3.0, meanQ = sumQ / 3.0, meanAdapt = sumAdapt / 3.0;
    std::printf("  Mean over layers A+B and r in {32,64,96}: K-PCA only %.2f%% | Q-PCA only %.2f%% | adaptive max %.2f%%\n",
                100.0 * meanK, 100.0 * meanQ, 100.0 * meanAdapt);
    check(meanAdapt >= meanK && meanAdapt >= meanQ, "B3: adaptive >= each single-side PCA");
    check(meanAdapt > meanK + 0.01 && meanAdapt > meanQ + 0.01, "B3: adaptive strictly beats both single-side PCAs (>1 pt)");

    // B4: tight pure-double guard (gamma_128 in double, tiny abs_eps): still 0 FN, skip within 0.1 pt.
    {
        ScreenerConfig tight{};
        tight.gamma = kGamma128F64;
        tight.abs_eps = 1e-13;
        basesA[0].r = 64;
        basesA[1].r = 64;
        const EvalResult rk = eval_layer(A, basesA[0], AdaptivePca0FnScreener(64, PcaMode::K_PCA, tight), TOPK);
        const EvalResult rq = eval_layer(A, basesA[1], AdaptivePca0FnScreener(64, PcaMode::Q_PCA, tight), TOPK);
        std::printf("  B4 tight double guard (r=64): K-PCA skip=%.2f%% (default %.2f%%) | Q-PCA skip=%.2f%% (default %.2f%%) | FN=%d/%d ub_viol=%d/%d\n",
                    100.0 * rk.skip, 100.0 * rows[1].kA.skip, 100.0 * rq.skip, 100.0 * rows[1].qA.skip,
                    rk.fn, rq.fn, rk.ub_viol, rq.ub_viol);
        check(rk.fn == 0 && rq.fn == 0 && rk.ub_viol == 0 && rq.ub_viol == 0, "B4: tight guard keeps 0 FN and ub >= exact");
        check(std::abs(rk.skip - rows[1].kA.skip) < 1e-3 && std::abs(rq.skip - rows[1].qA.skip) < 1e-3,
              "B4: tight guard changes skip by < 0.1 pt");
    }

    // B5: allocation-free batched screen() agrees with the per-key keep() rule.
    {
        basesA[1].r = 64;
        std::vector<KeyProj> kp(static_cast<size_t>(A.N));
        for (int j = 0; j < A.N; ++j) project_key(&A.K[static_cast<size_t>(j) * kIdxDim], basesA[1], kp[static_cast<size_t>(j)]);
        QueryProj qp;
        const double (*q)[kIdxDim] = reinterpret_cast<const double (*)[kIdxDim]>(&A.Q[0]);
        project_query(q, &A.W[0], basesA[1], qp);
        std::vector<double> exact(static_cast<size_t>(A.N));
        for (int j = 0; j < A.N; ++j) exact[static_cast<size_t>(j)] = exact_signed_relu_score(q, &A.W[0], &A.K[static_cast<size_t>(j) * kIdxDim]);
        std::vector<double> sorted(exact);
        std::nth_element(sorted.begin(), sorted.begin() + (A.N - TOPK), sorted.end());
        const double tau = sorted[static_cast<size_t>(A.N - TOPK)];
        const AdaptivePca0FnScreener sc(64, PcaMode::Q_PCA);
        std::vector<uint8_t> mask(static_cast<size_t>(A.N), 0xFF);
        const size_t pruned = sc.screen(qp, kp.data(), static_cast<size_t>(A.N), 1, tau, mask.data());
        size_t ref = 0, fn = 0;
        for (int j = 0; j < A.N; ++j) {
            const bool keep = sc.keep(qp, kp[static_cast<size_t>(j)], tau);
            check(mask[static_cast<size_t>(j)] == (keep ? 1u : 0u), "B5: screen() mask == keep()");
            ref += keep ? 0u : 1u;
            fn += (exact[static_cast<size_t>(j)] >= tau && !keep) ? 1u : 0u;
        }
        check(pruned == ref, "B5: screen() pruned count == sum(mask == 0)");
        check(fn == 0, "B5: screen() 0 FN");
    }

    // B6: projections fitted ONCE at r=96 and screened at r in {32, 64, 96}: the Pythagorean residual
    // recomputation must reproduce the rank-specific fits of B3 (0 FN, identical skip) -> one stored
    // projection serves every rank. (A mismatch here is exactly the "lost energy" FN hazard.)
    {
        basesA[1].r = 96;
        basesA[0].r = 96;
        for (int i = 0; i < 3; ++i) {
            const int r = (i == 0) ? 32 : (i == 1 ? 64 : 96);
            const EvalResult eq = eval_layer(A, basesA[1], AdaptivePca0FnScreener(r, PcaMode::Q_PCA), TOPK);
            const EvalResult ek = eval_layer(A, basesA[0], AdaptivePca0FnScreener(r, PcaMode::K_PCA), TOPK);
            std::printf("  B6 fit@96 screen@%d: Q-PCA skip=%.2f%% (fit@r %.2f%%) FN=%d/%d | K-PCA skip=%.2f%% (fit@r %.2f%%) FN=%d/%d\n",
                        r, 100.0 * eq.skip, 100.0 * rows[static_cast<size_t>(i)].qA.skip, eq.fn, eq.ub_viol,
                        100.0 * ek.skip, 100.0 * rows[static_cast<size_t>(i)].kA.skip, ek.fn, ek.ub_viol);
            check(eq.fn == 0 && eq.ub_viol == 0 && ek.fn == 0 && ek.ub_viol == 0,
                  "B6: fit@96 screen@r: 0 FN and ub >= exact");
            check(std::abs(eq.skip - rows[static_cast<size_t>(i)].qA.skip) < 1e-4 &&
                  std::abs(ek.skip - rows[static_cast<size_t>(i)].kA.skip) < 1e-4,
                  "B6: fit@96 screen@r == fit@r skip (Pythagoras residual)");
        }
    }

    // B7: outlier stress (1% of keys scaled 50x in norm, K-PCA centred basis refitted): scores reach O(100),
    // the guards must still certify (0 FN, ub >= exact) and the isotropic outliers must survive screening.
    {
        Layer O = A;
        for (int j = 0; j < O.N; j += 100) {
            double* k = &O.K[static_cast<size_t>(j) * kIdxDim];
            for (int c = 0; c < kIdxDim; ++c) k[c] *= 50.0;
        }
        PcaBasis bo[2];
        double effK = 0.0, effQ = 0.0;
        fit_layer_bases(O, bo, effK, effQ);
        bo[0].r = 96;
        bo[1].r = 96;
        const EvalResult ek = eval_layer(O, bo[0], AdaptivePca0FnScreener(96, PcaMode::K_PCA), TOPK);
        const EvalResult eq = eval_layer(O, bo[1], AdaptivePca0FnScreener(96, PcaMode::Q_PCA), TOPK);
        std::printf("  B7 outliers (41 keys x50, K_effR=%.1f): K-PCA skip=%.2f%% | Q-PCA skip=%.2f%% | FN=%d/%d ub_viol=%d/%d\n",
                    effK, 100.0 * ek.skip, 100.0 * eq.skip, ek.fn, eq.fn, ek.ub_viol, eq.ub_viol);
        check(ek.fn == 0 && eq.fn == 0 && ek.ub_viol == 0 && eq.ub_viol == 0, "B7: outliers: 0 FN and ub >= exact");
        check(ek.skip > 0.5 && eq.skip > 0.5, "B7: outliers: bulk still pruned (> 50%%)");
    }
}

// ============================================================================
// Part C: TileUnionSparseFa2Planner
// ============================================================================
std::vector<int32_t> gen_lists(std::mt19937& rng, int M, int K, double p, int64_t L, std::set<int32_t>& generated) {
    std::vector<int32_t> lists(static_cast<size_t>(M) * K);
    std::uniform_int_distribution<int64_t> idx(0, L - 1);
    auto fresh = [&]() {
        for (;;) {
            const int32_t v = static_cast<int32_t>(idx(rng));
            if (generated.insert(v).second) return v;
        }
    };
    for (int t = 0; t < M; ++t) {
        int32_t* row = &lists[static_cast<size_t>(t) * K];
        const int keep = (t == 0) ? 0 : static_cast<int>(std::lround(p * K));
        if (keep > 0) {
            std::vector<int32_t> prev(&lists[static_cast<size_t>(t - 1) * K], &lists[static_cast<size_t>(t - 1) * K] + K);
            std::shuffle(prev.begin(), prev.end(), rng);
            for (int i = 0; i < keep; ++i) row[i] = prev[static_cast<size_t>(i)];
        }
        for (int i = keep; i < K; ++i) row[i] = fresh();
    }
    return lists;
}

void test_part_c_tile_union() {
    std::printf("[3/3] Part C: TileUnionSparseFa2Planner (M=64 exact union, 0-ULP reuse)\n");
    const int M = kFa2TileQueries, K = kTopK;
    const int64_t L = static_cast<int64_t>(k8M);
    std::vector<int32_t> scratch(static_cast<size_t>(M) * K);
    std::printf("  %-9s %-8s %-7s %-9s %-10s %s\n", "adj_ovlp", "|U_64|", "reuse", "MiB@240B", "model U", "fits 15MiB");
    for (double p : {0.531, 0.660, 0.781, 0.900, 0.950, 1.0, 0.0}) {
        std::mt19937 rng(777u + static_cast<uint32_t>(p * 1000.0));
        std::set<int32_t> generated;
        const std::vector<int32_t> lists = gen_lists(rng, M, K, p, L, generated);
        const size_t n = tile_union_exact(lists.data(), M, K, scratch.data());
        check(n == generated.size(), "C: exact union size == number of distinct generated indices");
        check(n >= static_cast<size_t>(K) && n <= static_cast<size_t>(M) * K, "C: K <= |U_64| <= M*K");
        check(std::is_sorted(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(n)), "C: union is sorted");
        check(std::adjacent_find(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(n)) == scratch.begin() + static_cast<std::ptrdiff_t>(n),
              "C: union has no duplicates");
        // 0 missed indices: every entry of every list is in the union.
        size_t missed = 0;
        for (int32_t v : lists) missed += std::binary_search(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(n), v) ? 0u : 1u;
        check(missed == 0, "C: 0 missed indices (every Top-K entry present in the union)");
        const TileUnionPlan plan = plan_tile_union(static_cast<size_t>(L), M, K, n);
        const double model = expected_union_upper_bound(K, M, p);
        std::printf("  %-9.3f %-8zu %-7.2f %-9.2f %-10.0f %s\n", p, n, plan.reuse_x,
                    static_cast<double>(plan.gather_bytes) / kMiB, model, plan.fits_scratch ? "yes" : "NO");
        if (p >= 0.531 && p < 1.0) {
            check(plan.reuse_x >= 2.0 && plan.reuse_x <= 16.0, "C: reuse factor in [2.1x .. 15.4x] band (CV6 + sharp)");
            check(std::abs(static_cast<double>(n) - model) / model < 0.10, "C: exact |U_64| within 10%% of PF-3 model");
            check(plan.fits_scratch == (p >= 0.53), "C: fits 15 MiB exactly for CV6-like overlaps at 8M (p=0.531 is the limit)");
        }
        if (p == 0.531) {
            check(plan.reuse_x >= 2.0 && plan.reuse_x <= 2.3, "C: CV6 L4 overlap -> ~2.1x reuse");
            check(plan.gather_bytes <= 15 * kMiB, "C: U_64 * 240 B <= 15 MiB even at 8M (CV6 worst layer)");
        }
        if (p == 0.95) check(plan.reuse_x >= 13.0 && plan.reuse_x <= 17.0, "C: sharp heads -> ~15.4x reuse");
        if (p == 1.0) { check(n == static_cast<size_t>(K), "C: identical lists -> |U| = K"); check(plan.reuse_x == 64.0, "C: identical lists -> 64x"); }
        if (p == 0.0) {
            check(n == static_cast<size_t>(M) * K, "C: disjoint lists -> |U| = M*K");
            check(!plan.fits_scratch, "C: disjoint lists (30 MiB) do NOT fit 15 MiB (planner flags it)");
            check(plan.naive_bytes == plan.gather_bytes, "C: disjoint lists -> no reduction");
        }
    }
    // Budget arithmetic: U_64 = 62,560 rows (PF-3 L4 figure) = 14.32 MiB @ 240 B.
    {
        const TileUnionPlan p = plan_tile_union(k8M, 64, 2048, 62560);
        check(p.gather_bytes == 62560u * 240u, "C: gather bytes == |U| * 240");
        check(p.fits_scratch && p.gather_bytes < 15 * kMiB, "C: 62,560 rows fit the 15 MiB budget");
        check(!plan_tile_union(k8M, 64, 2048, 65537).fits_scratch, "C: 65,537 rows exceed 15 MiB");
        check(plan_tile_union(k8M, 64, 2048, 65536).fits_scratch, "C: 65,536 rows == exactly 15 MiB (fits)");
        check(tile_union_exact(nullptr, 64, 2048, scratch.data()) == 0, "C: null lists -> 0");
        check(tile_union_exact(scratch.data(), 0, 2048, scratch.data()) == 0, "C: M=0 -> 0");
        check(tile_union_exact(scratch.data(), 64, 0, scratch.data()) == 0, "C: K=0 -> 0");
    }
}

} // namespace

int main() {
    std::printf("PF-3 W8-9 CPU test: PCA/DSA prefill planners (0%% GPU, ASan+UBSan)\n");
    test_part_a_wide_key_outer_sweep();
    test_part_b_adaptive_pca_screener();
    test_part_c_tile_union();
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures != 0) {
        std::fprintf(stderr, "PF-3 PCA/DSA PREFILL CPU TEST FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("ALL PF-3 PCA/DSA PREFILL CPU TESTS PASSED.\n");
    return 0;
}
