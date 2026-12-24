// Standalone ASan+UBSan CPU verification for nemochonk_gdp_wy_wmma.cuh (W8-10 / PF-2 GO).
//
// Build (0% GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Inefon/include
//       nefon/tests/test_gdp_wy_wmma_cpu.cpp -o /tmp/test_gdp_wy_wmma_cpu
//
// Sections:
//   [1] Split-FP16 helpers (RNE binary16 rounding, subnormals, hi+lo ~22-bit mantissa)
//   [2] Stage-1 T: closed-form 3x3 + 2x2 Schur tree vs direct FP64 solve, collinear closed form
//   [3] FP64 exactness (< 1e-13) of Stage-1 T + fused Stage-2+3 vs the sequential golden
//       (realistic Core v6 beta in (0,1), slow-head CDER g ~ -1e-4, adversarial beta -> 1, g = 0)
//   [4] Split-FP16-3 WMMA accuracy (< 1e-5) over 512 and 2,048 tokens, zero exponential drift
//   [5] Scratch accounting: 6.75 MiB T-only vs 51.14 MiB legacy (7.6x)

#include "nemochonk_gdp_wy_wmma.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace hf::nemochonk::gdp_wy_wmma;

namespace {

int g_checks = 0;

void check_true(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
        std::exit(1);
    }
    ++g_checks;
}

template <typename T>
double rel_err(const std::vector<T>& got, const std::vector<double>& ref) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-300);
}

template <typename T>
double max_abs(const std::vector<T>& got, const std::vector<double>& ref) {
    double m = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::abs(double(got[i]) - ref[i]));
    return m;
}

bool all_finite(const std::vector<float>& x) {
    for (float v : x) if (!std::isfinite(v)) return false;
    return true;
}

// ----------------------------------------------------------------------------
// Test cases (per head): q [L][dk] (unit x 1/sqrt(dk)), k [L][R][dk] (unit),
// v [L][R][dv], g [L] <= 0, beta [L][R], S0 [dv][dk]. Port of verify_pf2_gdp_wy.py.
// ----------------------------------------------------------------------------

enum class CaseKind { kRealisticCoreV6, kSlowHeadCder, kAdvBeta1G0Collinear };

struct Case {
    std::vector<double> q, k, v, g, beta, S0;
    int L = 0;
};

Case make_case(CaseKind kind, int L, uint64_t seed) {
    constexpr int DK = kDk, DV = kDv, R = kR;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    Case c;
    c.L = L;
    std::vector<double> q_raw(size_t(L) * DK), k_raw(size_t(L) * R * DK);
    c.v.assign(size_t(L) * R * DV, 0.0);
    c.g.assign(size_t(L), 0.0);
    c.beta.assign(size_t(L) * R, 0.0);
    c.S0.assign(size_t(DV) * DK, 0.0);
    for (auto& x : c.S0) x = nd(rng) * 0.05;

    if (kind == CaseKind::kAdvBeta1G0Collinear) {
        std::vector<double> base_k(DK);
        for (auto& x : base_k) x = nd(rng);
        for (int t = 0; t < L; ++t) {
            for (int d = 0; d < DK; ++d) q_raw[size_t(t) * DK + d] = nd(rng);
            for (int u = 0; u < R; ++u) {
                for (int d = 0; d < DK; ++d) k_raw[(size_t(t) * R + u) * DK + d] = base_k[d];
                for (int d = 0; d < DV; ++d) c.v[(size_t(t) * R + u) * DV + d] = nd(rng) * 0.5;
            }
        }
        std::fill(c.g.begin(), c.g.end(), 0.0);
        std::fill(c.beta.begin(), c.beta.end(), 1.0 - 1e-4);
    } else {
        std::uniform_real_distribution<double> ud_g(kind == CaseKind::kRealisticCoreV6 ? 0.005 : 1e-5,
                                                     kind == CaseKind::kRealisticCoreV6 ? 0.15 : 2e-4);
        const double beta_scale = (kind == CaseKind::kRealisticCoreV6) ? 1.5 : 2.0;
        const double beta_shift = (kind == CaseKind::kRealisticCoreV6) ? 0.0 : -1.0;
        for (int t = 0; t < L; ++t) {
            for (int d = 0; d < DK; ++d) q_raw[size_t(t) * DK + d] = nd(rng);
            c.g[size_t(t)] = -ud_g(rng);
            for (int u = 0; u < R; ++u) {
                for (int d = 0; d < DK; ++d) k_raw[(size_t(t) * R + u) * DK + d] = nd(rng);
                for (int d = 0; d < DV; ++d) c.v[(size_t(t) * R + u) * DV + d] = nd(rng) * 0.5;
                c.beta[size_t(t) * R + u] = 1.0 / (1.0 + std::exp(-(nd(rng) * beta_scale + beta_shift)));
            }
        }
    }
    // L2-normalize in FP64 (eps = 1e-6 like the kernel), q x 1/sqrt(dk).
    c.q.assign(size_t(L) * DK, 0.0);
    c.k.assign(size_t(L) * R * DK, 0.0);
    const double inv_sqrt_dk = 1.0 / std::sqrt(double(DK));
    for (int t = 0; t < L; ++t) {
        double sq = 0.0;
        for (int d = 0; d < DK; ++d) sq += q_raw[size_t(t) * DK + d] * q_raw[size_t(t) * DK + d];
        const double inv = 1.0 / std::sqrt(sq + 1e-6) * inv_sqrt_dk;
        for (int d = 0; d < DK; ++d) c.q[size_t(t) * DK + d] = q_raw[size_t(t) * DK + d] * inv;
        for (int u = 0; u < R; ++u) {
            sq = 0.0;
            for (int d = 0; d < DK; ++d) {
                const double x = k_raw[(size_t(t) * R + u) * DK + d];
                sq += x * x;
            }
            const double inv = 1.0 / std::sqrt(sq + 1e-6);
            for (int d = 0; d < DK; ++d) c.k[(size_t(t) * R + u) * DK + d] = k_raw[(size_t(t) * R + u) * DK + d] * inv;
        }
    }
    return c;
}

const char* case_name(CaseKind k) {
    switch (k) {
        case CaseKind::kRealisticCoreV6:   return "realistic_core_v6 (beta in (0,1), g in [-0.15,-0.005])";
        case CaseKind::kSlowHeadCder:      return "slow_head_cder (g in [-2e-4,-1e-5])";
        case CaseKind::kAdvBeta1G0Collinear: return "adv_beta1_g0_collinear (beta=1-1e-4, g=0)";
    }
    return "?";
}

// ----------------------------------------------------------------------------
// Direct FP64 reference for T = (I + A)^-1 (row forward substitution).
// ----------------------------------------------------------------------------

void direct_T_ref(const std::vector<double>& k_n, const std::vector<double>& g_c,
                  const std::vector<double>& beta_c, std::vector<double>& T, int L) {
    constexpr int N = kStepsN, R = kR;
    const int n_cur = L * R;
    std::vector<double> G(N, 0.0), B(N, 0.0), AT(size_t(N) * N, 0.0);
    double acc_g = 0.0;
    for (int t = 0; t < L; ++t) {
        acc_g += g_c[size_t(t)];
        for (int u = 0; u < R; ++u) { G[size_t(t * R + u)] = acc_g; B[size_t(t * R + u)] = beta_c[size_t(t * R + u)]; }
    }
    for (int j = n_cur; j < N; ++j) G[size_t(j)] = n_cur > 0 ? G[size_t(n_cur - 1)] : 0.0;
    for (int i = 0; i < N; ++i) {
        AT[size_t(i) * N + size_t(i)] = 1.0;
        for (int j = 0; j < i; ++j) {
            double dot = 0.0;
            if (i < n_cur && j < n_cur) {
                for (int d = 0; d < kDk; ++d) dot += k_n[size_t(i) * kDk + d] * k_n[size_t(j) * kDk + d];
            }
            AT[size_t(i) * N + size_t(j)] = (i < n_cur && j < n_cur) ? B[size_t(i)] * std::exp(G[size_t(i)] - G[size_t(j)]) * dot : 0.0;
        }
    }
    std::vector<double> a_row(N, 0.0);
    for (int i = 1; i < N; ++i) {
        for (int j = 0; j < i; ++j) a_row[size_t(j)] = AT[size_t(i) * N + size_t(j)];
        for (int j = 0; j < i; ++j) {
            double sum = 0.0;
            for (int m = j; m < i; ++m) sum += a_row[size_t(m)] * AT[size_t(m) * N + size_t(j)];
            AT[size_t(i) * N + size_t(j)] = -sum;
        }
    }
    T.swap(AT);
}

// Stage-1 T for every chunk of one head (Real = double or float), from per-token inputs.
template <typename Real>
std::vector<Real> stage1_all(const Case& c) {
    constexpr int N = kStepsN, R = kR;
    const int nc = int(gdp_wy_wmma_num_chunks(c.L));
    std::vector<Real> T_all(size_t(nc) * N * N, Real(0));
    std::vector<Real> k_n(size_t(N) * kDk, Real(0)), g_c(kChunkC, Real(0)), b_c(N, Real(0));
    for (int b = 0; b < nc; ++b) {
        const int m0 = b * kChunkC;
        const int Lc = std::min(kChunkC, c.L - m0);
        std::fill(k_n.begin(), k_n.end(), Real(0));
        for (int t = 0; t < Lc; ++t) {
            g_c[size_t(t)] = Real(c.g[size_t(m0 + t)]);
            for (int u = 0; u < R; ++u) {
                const int j = t * R + u;
                b_c[size_t(j)] = Real(c.beta[size_t(m0 + t) * R + u]);
                for (int d = 0; d < kDk; ++d) k_n[size_t(j) * kDk + d] = Real(c.k[(size_t(m0 + t) * R + u) * kDk + d]);
            }
        }
        gdp_wy_stage1_compute_T_cpu<Real>(k_n.data(), g_c.data(), b_c.data(), T_all.data() + size_t(b) * N * N, Lc, kDk);
    }
    return T_all;
}

template <typename Real>
std::vector<Real> to_real(const std::vector<double>& x) {
    std::vector<Real> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = Real(x[i]);
    return y;
}

struct Errs { double o = 0.0, s = 0.0; };

template <typename Real, bool kSplit>
Errs run_wy(const Case& c, const std::vector<double>& O_ref, const std::vector<double>& S_ref) {
    const size_t lo = size_t(c.L) * kDv, sd = size_t(kDv) * kDk;
    std::vector<Real> O(lo, Real(0)), S_out(sd, Real(0));
    const std::vector<Real> T_all = stage1_all<Real>(c);
    gdp_wy_stage23_fused_cpu<Real, kSplit>(
        to_real<Real>(c.q).data(), to_real<Real>(c.k).data(), to_real<Real>(c.v).data(),
        to_real<Real>(c.g).data(), to_real<Real>(c.beta).data(), T_all.data(),
        to_real<Real>(c.S0).data(), O.data(), S_out.data(), c.L);
    if constexpr (std::is_same_v<Real, float>) {
        check_true(all_finite(O) && all_finite(S_out), "WY outputs finite");
    }
    Errs e;
    e.o = rel_err(O, O_ref);
    e.s = rel_err(S_out, S_ref);
    return e;
}

std::pair<std::vector<double>, std::vector<double>> run_golden(const Case& c) {
    std::vector<double> O(size_t(c.L) * kDv, 0.0), S(size_t(kDv) * kDk, 0.0);
    gdp_h3_sequential_fp64_ref<double>(c.q.data(), c.k.data(), c.v.data(), c.g.data(), c.beta.data(),
                                       c.S0.data(), O.data(), S.data(), c.L);
    return {O, S};
}

constexpr double kTolExact = 1e-13;
constexpr double kTolSplit = 1e-5;

}  // namespace

int main() {
    std::printf("=== test_gdp_wy_wmma_cpu (W8-10 / PF-2 GO: C*=16, N=48, H=24, dk=128, dv=64, R=3) ===\n");

    // ------------------------------------------------------------------------
    // [1] Split-FP16 helpers
    // ------------------------------------------------------------------------
    std::printf("\n[1] Split-FP16 helpers\n");
    check_true(f32_to_f16_bits_rne(1.0f) == 0x3C00, "f16(1.0) = 0x3C00");
    check_true(f32_to_f16_bits_rne(-2.0f) == 0xC000, "f16(-2.0) = 0xC000");
    check_true(f32_to_f16_bits_rne(6.103515625e-05f) == 0x0400, "f16(min normal 2^-14) = 0x0400");
    check_true(f32_to_f16_bits_rne(5.9604644775390625e-08f) == 0x0001, "f16(2^-24) = 0x0001 (min subnormal)");
    check_true(f32_to_f16_bits_rne(2.9802322387695312e-08f) == 0x0000, "f16(2^-25) = 0 ties-to-even -> 0");
    check_true(f32_to_f16_bits_rne(8.9406967163085938e-08f) == 0x0002, "f16(3*2^-25) ties -> even 0x0002");
    check_true(f32_to_f16_bits_rne(65504.0f) == 0x7BFF, "f16(65504) = 0x7BFF (max finite)");
    check_true(f32_to_f16_bits_rne(65520.0f) == 0x7C00, "f16(65520) rounds to inf");
    check_true(f32_to_f16_bits_rne(0.0f) == 0x0000 && f32_to_f16_bits_rne(-0.0f) == 0x8000, "signed zeros");
    check_true(f16_bits_to_f32(0x0001) == 5.9604644775390625e-08f, "subnormal back-transform exact");
    check_true(f16_bits_to_f32(0x0400) == 6.103515625e-05f, "min normal back-transform exact");
    {
        std::mt19937_64 rng(7);
        std::normal_distribution<double> nd(0.0, 1.0);
        double worst_bound = 0.0, worst_rel_oper = 0.0;
        for (int i = 0; i < 20000; ++i) {
            const double mag = std::pow(10.0, -3.0 + 4.0 * (double(i) / 19999.0));   // 1e-3 .. 10
            const float x = float(nd(rng) * mag);
            const SplitFp16Pair p = split_fp16(x);
            const double rec = double(f16_bits_to_f32(p.hi)) + double(f16_bits_to_f32(p.lo));
            const double err = std::abs(rec - double(x));
            // hi: |err| <= 2^-12 |x| so |lo| <= 2^-12 |x|; lo RNE: <= 2^-12 |lo| (normal) or <= 2^-25 (subnormal floor).
            const double bound = std::ldexp(1.0, -23) * std::abs(double(x)) + std::ldexp(1.0, -25);
            worst_bound = std::max(worst_bound, err / bound);
            if (std::abs(double(x)) >= 0.05) worst_rel_oper = std::max(worst_rel_oper, err / std::abs(double(x)));
        }
        std::printf("  split_fp16 over 20,000 samples |x| in 1e-3..10: worst |x-(hi+lo)| / (2^-23|x| + 2^-25) = %.3f (<= 1)\n", worst_bound);
        std::printf("  split_fp16 for operand range |x| >= 0.05 (S/K/Q/T/Delta entries): worst relative error %.3e (fp16 alone ~ 4.9e-4, ~%.0fx better)\n",
                    worst_rel_oper, worst_rel_oper > 0 ? 4.9e-4 / worst_rel_oper : 0.0);
        check_true(worst_bound <= 1.0, "Split-FP16 hi+lo error <= 2^-23|x| + 2^-25 (RNE, subnormal lo floor)");
        check_true(worst_rel_oper < 2.0e-6, "Split-FP16 recovers ~19-22 significant bits for |x| >= 0.05 (rel err < 2e-6)");
    }

    // ------------------------------------------------------------------------
    // [2] Stage-1 T exactness (closed-form 3x3 + 2x2 Schur tree vs direct FP64 solve)
    // ------------------------------------------------------------------------
    std::printf("\n[2] Stage-1 T: closed-form 3x3 diagonal blocks + 4-level 2x2 Schur tree\n");
    {
        double worst_T = 0.0, worst_T_f32 = 0.0;
        for (int rep = 0; rep < 8; ++rep) {
            const Case c = make_case(CaseKind::kRealisticCoreV6, kChunkC, 100 + uint64_t(rep));
            std::vector<double> T(size_t(kStepsN) * kStepsN, 0.0), Tref;
            std::vector<double> g_c(c.g.begin(), c.g.end()), b_c(c.beta.begin(), c.beta.end());
            gdp_wy_stage1_compute_T_cpu<double>(c.k.data(), g_c.data(), b_c.data(), T.data(), kChunkC, kDk);
            direct_T_ref(c.k, g_c, b_c, Tref, kChunkC);
            worst_T = std::max(worst_T, max_abs(T, Tref));
            // structure: unit diagonal, strictly upper zero
            for (int i = 0; i < kStepsN; ++i) {
                check_true(T[size_t(i) * kStepsN + i] == 1.0, "unit diagonal");
                for (int j = i + 1; j < kStepsN; ++j) check_true(T[size_t(i) * kStepsN + j] == 0.0, "upper triangle zero");
            }
            std::vector<float> Tf(size_t(kStepsN) * kStepsN, 0.0f);
            gdp_wy_stage1_compute_T_cpu<float>(to_real<float>(c.k).data(), to_real<float>(g_c).data(),
                                               to_real<float>(b_c).data(), Tf.data(), kChunkC, kDk);
            worst_T_f32 = std::max(worst_T_f32, max_abs(Tf, Tref));
        }
        std::printf("  vs direct FP64 forward substitution (8 random chunks): max|T - T_ref| = %.3e (FP64), %.3e (FP32 path)\n",
                    worst_T, worst_T_f32);
        check_true(worst_T < 1e-14, "FP64 T matches direct solve to < 1e-14");
        check_true(worst_T_f32 < 1e-5, "FP32 T matches direct solve to < 1e-5");
        // Collinear closed form: for k_i = k_j (unit, exactly), g = 0, beta: T[i][j] = -beta (1-beta)^(i-j-1).
        const double beta = 1.0 - 1e-4;
        std::vector<double> k_unit(size_t(kStepsN) * kDk, 0.0), g0(size_t(kChunkC), 0.0), b0(size_t(kStepsN), beta);
        for (int j = 0; j < kStepsN; ++j) k_unit[size_t(j) * kDk] = 1.0;   // k_j = e_0 -> k_i . k_j = 1 exactly
        std::vector<double> T(size_t(kStepsN) * kStepsN, 0.0);
        gdp_wy_stage1_compute_T_cpu<double>(k_unit.data(), g0.data(), b0.data(), T.data(), kChunkC, kDk);
        double worst_cf = 0.0;
        for (int i = 0; i < kStepsN; ++i) {
            for (int j = 0; j < i; ++j) {
                worst_cf = std::max(worst_cf, std::abs(T[size_t(i) * kStepsN + j] - (-beta * std::pow(1.0 - beta, i - j - 1))));
            }
        }
        std::printf("  collinear closed form T_ij = -beta(1-beta)^(i-j-1) (beta=1-1e-4, g=0, N=48): max|T - formula| = %.3e\n", worst_cf);
        check_true(worst_cf < 1e-12, "collinear closed form matches");
        // Same with beta -> 2^- (worst-case Householder, outside live Core v6): |T_ij| -> 2, k_inf = (2N-1)^2 = 9025.
        const double beta2 = 1.9999;
        std::vector<double> b2(size_t(kStepsN), beta2), T2(size_t(kStepsN) * kStepsN, 0.0);
        gdp_wy_stage1_compute_T_cpu<double>(k_unit.data(), g0.data(), b2.data(), T2.data(), kChunkC, kDk);
        double worst_cf2 = 0.0, max_T = 0.0;
        for (int i = 0; i < kStepsN; ++i) {
            for (int j = 0; j < i; ++j) {
                const double v = T2[size_t(i) * kStepsN + j];
                max_T = std::max(max_T, std::abs(v));
                worst_cf2 = std::max(worst_cf2, std::abs(v - (-beta2 * std::pow(1.0 - beta2, i - j - 1))));
            }
        }
        std::printf("  collinear closed form at beta=1.9999 (adversarial, outside live range): max|T - formula| = %.3e, max|T_ij| = %.4f (bound 2)\n", worst_cf2, max_T);
        check_true(worst_cf2 < 1e-9 && max_T <= 2.0, "closed form + unconditional |T_ij| <= 2 bound at beta -> 2");
    }

    // ------------------------------------------------------------------------
    // [3] FP64 exactness of Stage-1 T + fused Stage-2+3 vs sequential golden
    // ------------------------------------------------------------------------
    std::printf("\n[3] FP64 exactness (< %.0e) of Stage-1 T + fused Stage-2+3 vs sequential golden\n", kTolExact);
    {
        double worst = 0.0;
        const int heads = 3;
        for (CaseKind kind : {CaseKind::kRealisticCoreV6, CaseKind::kSlowHeadCder, CaseKind::kAdvBeta1G0Collinear}) {
            double o_all = 0.0, s_all = 0.0;
            for (int h = 0; h < heads; ++h) {
                const Case c = make_case(kind, 512, 1000 + 17 * uint64_t(h) + uint64_t(kind) * 101);
                const auto [O_ref, S_ref] = run_golden(c);
                const Errs e = run_wy<double, false>(c, O_ref, S_ref);
                o_all = std::max(o_all, e.o);
                s_all = std::max(s_all, e.s);
            }
            std::printf("  %-58s L=512  x%d heads: O_rel = %.3e  S_rel = %.3e\n", case_name(kind), heads, o_all, s_all);
            worst = std::max(worst, std::max(o_all, s_all));
        }
        {
            double o_all = 0.0, s_all = 0.0;
            for (int h = 0; h < 2; ++h) {
                const Case c = make_case(CaseKind::kRealisticCoreV6, 2048, 3000 + 13 * uint64_t(h));
                const auto [O_ref, S_ref] = run_golden(c);
                const Errs e = run_wy<double, false>(c, O_ref, S_ref);
                o_all = std::max(o_all, e.o);
                s_all = std::max(s_all, e.s);
            }
            std::printf("  %-58s L=2048 x2 heads: O_rel = %.3e  S_rel = %.3e\n", case_name(CaseKind::kRealisticCoreV6), o_all, s_all);
            worst = std::max(worst, std::max(o_all, s_all));
        }
        check_true(worst < kTolExact, "FP64 WY (3x3 closed form + Schur tree + fused chunk algebra) exact to < 1e-13");
    }

    // ------------------------------------------------------------------------
    // [4] Split-FP16-3 WMMA accuracy (< 1e-5), zero exponential drift
    // ------------------------------------------------------------------------
    std::printf("\n[4] Split-FP16-3 WMMA (hi*hi + hi*lo + lo*hi, FP32 accumulate) vs FP64 sequential golden, tol < %.0e\n", kTolSplit);
    {
        for (CaseKind kind : {CaseKind::kRealisticCoreV6, CaseKind::kAdvBeta1G0Collinear}) {
            Errs e512, e2048;
            for (int h = 0; h < 3; ++h) {
                const Case c = make_case(kind, 512, 4000 + 17 * uint64_t(h) + uint64_t(kind) * 101);
                const auto [O_ref, S_ref] = run_golden(c);
                const Errs e = run_wy<float, true>(c, O_ref, S_ref);
                e512.o = std::max(e512.o, e.o);
                e512.s = std::max(e512.s, e.s);
            }
            for (int h = 0; h < 2; ++h) {
                const Case c = make_case(kind, 2048, 5000 + 13 * uint64_t(h) + uint64_t(kind) * 101);
                const auto [O_ref, S_ref] = run_golden(c);
                const Errs e = run_wy<float, true>(c, O_ref, S_ref);
                e2048.o = std::max(e2048.o, e.o);
                e2048.s = std::max(e2048.s, e.s);
            }
            const double drift_o = e2048.o / std::max(e512.o, 1e-300);
            const double drift_s = e2048.s / std::max(e512.s, 1e-300);
            std::printf("  %-58s Split-FP16-3: L=512 O_rel = %.3e S_rel = %.3e | L=2048 O_rel = %.3e S_rel = %.3e | drift ratio (2048/512, linear bound 4) O %.2f S %.2f\n",
                        case_name(kind), e512.o, e512.s, e2048.o, e2048.s, drift_o, drift_s);
            check_true(e512.o < kTolSplit && e512.s < kTolSplit, "Split-FP16-3 L=512 O_rel, S_rel < 1e-5");
            check_true(e2048.o < kTolSplit && e2048.s < kTolSplit, "Split-FP16-3 L=2048 O_rel, S_rel < 1e-5");
            check_true(drift_o <= 4.0 && drift_s <= 4.0, "error growth <= linear in #chunks (zero exponential drift)");
        }
        {   // FP32 T + exact FP32 GEMMs (legacy-style numerics) for reference.
            double o_all = 0.0, s_all = 0.0;
            for (int h = 0; h < 3; ++h) {
                const Case c = make_case(CaseKind::kRealisticCoreV6, 512, 4000 + 17 * uint64_t(h));
                const auto [O_ref, S_ref] = run_golden(c);
                const Errs e = run_wy<float, false>(c, O_ref, S_ref);
                o_all = std::max(o_all, e.o);
                s_all = std::max(s_all, e.s);
            }
            std::printf("  %-58s FP32 GEMMs (no split): L=512 O_rel = %.3e S_rel = %.3e\n",
                        case_name(CaseKind::kRealisticCoreV6), o_all, s_all);
            check_true(o_all < kTolSplit && s_all < kTolSplit, "FP32 WY reference < 1e-5");
        }
    }

    // ------------------------------------------------------------------------
    // [5] Scratch accounting
    // ------------------------------------------------------------------------
    std::printf("\n[5] Scratch accounting (M = %d tokens, H_V = %d, %d chunks)\n", kDefaultChunkTokens, kHeads, kChunksPerLayer);
    check_true(kScratchBytesPerLayer == 7'077'888ULL, "kScratchBytesPerLayer == 7,077,888 B");
    check_true(double(kScratchBytesPerLayer) / (1024.0 * 1024.0) == 6.75, "kScratchBytesPerLayer == 6.75 MiB exactly");
    check_true(kLegacyScratchBytesPerLayer == 53'624'832ULL, "kLegacyScratchBytesPerLayer == 53,624,832 B (51.14 MiB)");
    check_true(std::abs(double(kLegacyScratchBytesPerLayer) / (1024.0 * 1024.0) - 51.140625) < 1e-9, "legacy == 51.140625 MiB");
    check_true(std::fabs(kScratchReductionX - 7.5765) < 1e-3, "reduction 51.14/6.75 = 7.58x (rounds to 7.6x)");
    check_true(gdp_wy_wmma_scratch_bytes(512, 24) == kScratchBytesPerLayer, "gdp_wy_wmma_scratch_bytes(512, 24) == 6.75 MiB");
    check_true(gdp_wy_wmma_scratch_bytes(16, 24) == 24 * 9216, "one chunk x 24 heads = 24 x 9 KiB");
    check_true(gdp_wy_wmma_scratch_bytes(17, 24) == 48 * 9216, "ceil(17/16) = 2 chunks");
    check_true(gdp_wy_wmma_scratch_bytes(0, 24) == 0 && gdp_wy_wmma_scratch_bytes(512, 0) == 0, "invalid dims -> 0");
    check_true(kTSlotBytes == 9216 && kStage1GridCtas == 768 && kStage23GridCtas == 96 && kStepsN == 48 && kChunkC == 16,
               "constants: C=16, N=48, T slot 9 KiB, 768 / 96 CTAs");
    std::printf("  T-only FP32 scratch: %zu B = %.2f MiB/layer | legacy W+U+Kn+Qn+G: %zu B = %.2f MiB/layer | %.2fx smaller\n",
                kScratchBytesPerLayer, double(kScratchBytesPerLayer) / 1048576.0,
                kLegacyScratchBytesPerLayer, double(kLegacyScratchBytesPerLayer) / 1048576.0, kScratchReductionX);

    std::printf("\n[OK] all %d checks passed\n", g_checks);
    return 0;
}
