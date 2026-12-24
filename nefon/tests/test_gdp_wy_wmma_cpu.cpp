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
//   [6] W11-6 regression: triangular index formulas (0..1127, 0..119, 0..135),
//       exact Core-v6 (M=512, H=24, DK=128, DV=64, R=3) + tail (M=37) Stage-1
//       and Stage-2+3 GPU-layout simulation (XOR swizzle, pack_s0t_to_b,
//       reduce_tile_tree binary-tree parity, Step-12-before-9, Step-13 warp-0-only,
//       Step-14 K^T*Delta_dec, ASan-checked state_f32/T_scratch/LDS bounds)

#include "nemochonk_gdp_wy_wmma.cuh"

#include <algorithm>
#include <array>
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

// Mirrors device k_block() in nemochonk_gdp_wy_wmma.cu.
int sim_k_block(int dk0, int j) { return ((dk0 >> 4) ^ (j & 7)) * 16; }

// Mirrors device split2() in nemochonk_gdp_wy_wmma.cu (with +-65504 saturation).
void sim_split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const SplitFp16Pair p0 = split_fp16(x0);
    const SplitFp16Pair p1 = split_fp16(x1);
    hi = uint32_t(p0.hi) | (uint32_t(p1.hi) << 16);
    lo = uint32_t(p0.lo) | (uint32_t(p1.lo) << 16);
}

using SimFragF = std::array<std::array<float, 8>, 32>;     // [lane][k] D-layout (2k+hi, l16)
using SimFragH = std::array<std::array<uint16_t, 16>, 32>; // [lane][m] A/B operand (row l16, col m)

SimFragH sim_ld_hv(const uint16_t* base, int row_stride) {
    SimFragH out{};
    for (int lane = 0; lane < 32; ++lane) {
        const int l16 = lane & 15;
        for (int m = 0; m < 16; ++m) out[lane][m] = base[l16 * row_stride + m];
    }
    return out;
}

SimFragF sim_wmma_split3(const SimFragH& ah, const SimFragH& al,
                         const SimFragH& bh, const SimFragH& bl, SimFragF c) {
    for (int lane = 0; lane < 32; ++lane) {
        const int l16 = lane & 15;
        const int hi  = lane >> 4;
        for (int k = 0; k < 8; ++k) {
            const int row = 2 * k + hi;
            const int col = l16;
            float acc = c[lane][k];
            for (int m = 0; m < 16; ++m) {
                const float a_h = f16_bits_to_f32(ah[row][m]);
                const float b_h = f16_bits_to_f32(bh[col][m]);
                acc = std::fma(a_h, b_h, acc);
            }
            for (int m = 0; m < 16; ++m) {
                const float a_h = f16_bits_to_f32(ah[row][m]);
                const float b_l = f16_bits_to_f32(bl[col][m]);
                acc = std::fma(a_h, b_l, acc);
            }
            for (int m = 0; m < 16; ++m) {
                const float a_l = f16_bits_to_f32(al[row][m]);
                const float b_h = f16_bits_to_f32(bh[col][m]);
                acc = std::fma(a_l, b_h, acc);
            }
            c[lane][k] = acc;
        }
    }
    return c;
}

// Mirrors fixed pack_s0t_to_b() with exact lane^16 shuffle bit packing.
void sim_pack_s0t_to_b(const SimFragF& s0t, SimFragH& b_hi, SimFragH& b_lo) {
    std::array<std::array<uint32_t, 8>, 32> own{};
    for (int lane = 0; lane < 32; ++lane) {
        for (int m = 0; m < 8; ++m) {
            uint32_t ph = 0, pl = 0;
            sim_split2(s0t[lane][m], 0.0f, ph, pl);
            own[lane][m] = (ph << 16) | (pl & 0xFFFFu);
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int hi = lane >> 4;
        for (int m = 0; m < 8; ++m) {
            const uint32_t o      = own[lane][m];
            const uint32_t other  = own[lane ^ 16][m];
            const uint32_t even_v = hi ? other : o;
            const uint32_t odd_v  = hi ? o     : other;
            const uint32_t hw = (even_v >> 16) | (odd_v & 0xFFFF0000u);
            const uint32_t lw = (even_v & 0x0000FFFFu) | (odd_v << 16);
            b_hi[lane][2 * m + 0] = uint16_t(hw & 0xFFFFu);
            b_hi[lane][2 * m + 1] = uint16_t(hw >> 16);
            b_lo[lane][2 * m + 0] = uint16_t(lw & 0xFFFFu);
            b_lo[lane][2 * m + 1] = uint16_t(lw >> 16);
        }
    }
}

// Mirrors reduce_tile_tree() across 8 warps using s_red[4][256].
SimFragF sim_reduce_tile_tree(std::array<SimFragF, 8> acc,
                              std::vector<float>& s_red,
                              float* final_dst) {
    check_true(s_red.size() == 4 * 256, "s_red size == 4*256 floats");
    auto slot = [&](int s) -> float* { return s_red.data() + size_t(s) * 256; };
    for (int w = 4; w < 8; ++w) {
        float* dst = slot(w - 4);
        for (int l = 0; l < 32; ++l) {
            const int base = (l & 15) * 16 + (l >> 4);
            for (int k = 0; k < 8; ++k) dst[base + 2 * k] = acc[w][l][k];
        }
    }
    for (int w = 0; w < 4; ++w) {
        const float* src = slot(w);
        for (int l = 0; l < 32; ++l) {
            const int base = (l & 15) * 16 + (l >> 4);
            for (int k = 0; k < 8; ++k) acc[w][l][k] += src[base + 2 * k];
        }
        if (w >= 2) {
            float* dst = slot(w);
            for (int l = 0; l < 32; ++l) {
                const int base = (l & 15) * 16 + (l >> 4);
                for (int k = 0; k < 8; ++k) dst[base + 2 * k] = acc[w][l][k];
            }
        }
    }
    float* last_slot = (final_dst != nullptr) ? final_dst : slot(1);
    for (int w = 0; w < 2; ++w) {
        const float* src = slot(w + 2);
        for (int l = 0; l < 32; ++l) {
            const int base = (l & 15) * 16 + (l >> 4);
            for (int k = 0; k < 8; ++k) acc[w][l][k] += src[base + 2 * k];
        }
        if (w == 1) {
            for (int l = 0; l < 32; ++l) {
                const int base = (l & 15) * 16 + (l >> 4);
                for (int k = 0; k < 8; ++k) last_slot[base + 2 * k] = acc[w][l][k];
            }
        }
    }
    for (int l = 0; l < 32; ++l) {
        const int base = (l & 15) * 16 + (l >> 4);
        for (int k = 0; k < 8; ++k) acc[0][l][k] += last_slot[base + 2 * k];
    }
    return acc[0];
}

// Simulates the fixed Stage-1 GPU kernel layout & indexing (bounds-checked by ASan).
void sim_stage1_gpu_cta(const float* qkv, const float* g_f32, const float* beta_f32,
                        float* T_scratch, int M, int H_QK, int H_V, int c_idx, int h) {
    constexpr int C = kChunkC, N = kStepsN, DK = kDk, DV = kDv, R = kR, KS = DK + 4;
    const int m0    = c_idx * C;
    const int L     = std::min(C, M - m0);
    const int n_cur = L * R;
    const int h_qk  = (h * H_QK) / H_V;
    const size_t q_dim   = size_t(H_QK) * DK;
    const size_t k_dim   = size_t(H_QK) * R * DK;
    const size_t qkv_dim = q_dim + k_dim + size_t(H_V) * R * DV;

    std::vector<float> s_mem(size_t(N) * KS, 0.0f);
    std::vector<float> s_D(size_t(C) * 9, 0.0f);
    std::vector<float> s_G(size_t(N), 0.0f), s_b(size_t(N), 0.0f);
    float* s_T = s_mem.data();

    float g_acc = 0.0f;
    for (int t = 0; t < L; ++t) {
        g_acc += g_f32[size_t(m0 + t) * size_t(H_V) + size_t(h)];
        s_G[t * R + 0] = g_acc; s_G[t * R + 1] = g_acc; s_G[t * R + 2] = g_acc;
    }
    for (int j = n_cur; j < N; ++j) s_G[j] = g_acc;
    for (int j = 0; j < N; ++j) {
        s_b[j] = (j < n_cur) ? beta_f32[(size_t(m0 + j / R) * size_t(H_V) + size_t(h)) * R + size_t(j % R)] : 0.0f;
    }
    const float* base = qkv + size_t(m0) * qkv_dim + q_dim + size_t(h_qk) * R * DK;
    for (int j = 0; j < N; ++j) {
        float sq = 0.0f;
        std::array<float, DK> row{};
        if (j < n_cur) {
            const float* src = base + size_t(j / R) * qkv_dim + size_t(j % R) * DK;
            for (int d = 0; d < DK; ++d) { row[d] = src[d]; sq = std::fma(row[d], row[d], sq); }
        }
        const float inv = 1.0f / std::sqrt(sq + kNormEps);
        for (int d = 0; d < DK; ++d) s_mem[size_t(j) * KS + size_t(d)] = row[d] * inv;
    }

    constexpr int kPairs = N * (N - 1) / 2;
    std::vector<float> a_val(kPairs, 0.0f);
    for (int idx = 0; idx < kPairs; ++idx) {
        int i = 0, j = 0;
        tri_strict_lower_idx(idx, i, j);
        check_true(i >= 1 && i < N && j >= 0 && j < i, "Stage-1 P2 tri_strict_lower_idx bounds");
        float dot = 0.0f;
        for (int d = 0; d < DK; ++d) dot = std::fma(s_mem[size_t(i) * KS + d], s_mem[size_t(j) * KS + d], dot);
        a_val[idx] = s_b[i] * std::exp(s_G[i] - s_G[j]) * dot;
    }
    for (int e = 0; e < N * N; ++e) s_T[e] = (e / N == e % N) ? 1.0f : 0.0f;
    for (int idx = 0; idx < kPairs; ++idx) {
        int i = 0, j = 0;
        tri_strict_lower_idx(idx, i, j);
        s_T[size_t(i) * N + size_t(j)] = a_val[idx];
    }
    for (int t = 0; t < C; ++t) {
        const int b = t * R;
        const float a10 = s_T[(b + 1) * N + b];
        const float a20 = s_T[(b + 2) * N + b];
        const float a21 = s_T[(b + 2) * N + b + 1];
        float* d = &s_D[size_t(t) * 9];
        d[0] = 1.0f; d[1] = 0.0f; d[2] = 0.0f;
        d[3] = -a10; d[4] = 1.0f; d[5] = 0.0f;
        d[6] = std::fma(a21, a10, -a20); d[7] = -a21; d[8] = 1.0f;
    }
    // Phase 5 (fixed arow = t*R, NOT t*R + rr)
    constexpr int kBlocks = C * (C - 1) / 2;
    constexpr int kEntries5 = kBlocks * 9;
    std::vector<float> m_val(kEntries5, 0.0f);
    for (int e = 0; e < kEntries5; ++e) {
        const int b = e / 9;
        int t = 0, s = 0;
        tri_strict_lower_idx(b, t, s);
        check_true(t >= 1 && t < C && s >= 0 && s < t, "Stage-1 P5 tri_strict_lower_idx bounds");
        const int rr = (e % 9) / 3, cc = e % 3;
        const float* d = &s_D[size_t(t) * 9];
        const float* arow = s_T + size_t(t * R) * N + size_t(s * R + cc);
        float acc = 0.0f;
        for (int m = 0; m < R; ++m) {
            check_true(size_t(t * R + m) < size_t(N), "Stage-1 P5 arow in [0, 48)");
            acc = std::fma(d[rr * 3 + m], arow[m * N], acc);
        }
        m_val[e] = (s == t - 1 && (t & 1) != 0) ? -acc : acc;
    }
    for (int e = 0; e < kEntries5; ++e) {
        const int b = e / 9;
        int t = 0, s = 0;
        tri_strict_lower_idx(b, t, s);
        const int rr = (e % 9) / 3, cc = e % 3;
        s_T[size_t(t * R + rr) * N + size_t(s * R + cc)] = m_val[e];
    }
    for (int t = 0; t < C; ++t) {
        const int b = t * R;
        s_T[(b + 1) * N + b]     = 0.0f;
        s_T[(b + 2) * N + b]     = 0.0f;
        s_T[(b + 2) * N + b + 1] = 0.0f;
    }
    // Phase 6 (fixed disjoint scratch [3*p + r][3*mid + c])
    for (int width = 4; width <= C; width <<= 1) {
        const int n_merge = C / width;
        const int rows = 3 * width / 2, cols = 3 * width / 2;
        const int total = n_merge * rows * cols;
        std::vector<uint8_t> written(size_t(N) * N, 0);
        for (int e = 0; e < total; ++e) {
            const int mg = e / (rows * cols), rc = e - mg * rows * cols;
            const int r = rc / cols, c = rc - r * cols;
            const int p = mg * width, mid = p + width / 2;
            const int i = 3 * mid + r, j = 3 * p + c;
            float acc = 0.0f;
            for (int m = 3 * p; m < 3 * mid; ++m) acc = std::fma(s_T[size_t(i) * N + m], s_T[size_t(m) * N + j], acc);
            const size_t sc = size_t(3 * p + r) * N + size_t(3 * mid + c);
            check_true((3 * p + r) < (3 * mid + c) && written[sc] == 0, "Stage-1 P6 disjoint strictly-upper scratch");
            written[sc] = 1;
            s_T[sc] = acc;
        }
        for (int e = 0; e < total; ++e) {
            const int mg = e / (rows * cols), rc = e - mg * rows * cols;
            const int r = rc / cols, c = rc - r * cols;
            const int p = mg * width, mid = p + width / 2;
            const int i = 3 * mid + r, j = 3 * p + c;
            float acc = 0.0f;
            for (int m = 3 * mid; m < 3 * (p + width); ++m) {
                acc = std::fma(s_T[size_t(i) * N + m], s_T[size_t(3 * p + (m - 3 * mid)) * N + size_t(3 * mid + c)], acc);
            }
            s_T[size_t(i) * N + j] = -acc;
        }
        if (width < C) {
            for (int e = 0; e < total; ++e) {
                const int mg = e / (rows * cols), rc = e - mg * rows * cols;
                const int r = rc / cols, c = rc - r * cols;
                const int p = mg * width, mid = p + width / 2;
                s_T[size_t(3 * p + r) * N + size_t(3 * mid + c)] = 0.0f;
            }
        }
    }
    // Phase 7 (fixed tri_lower_idx)
    constexpr int kBlocksT = C * (C + 1) / 2;
    constexpr int kEntries7 = kBlocksT * 9;
    std::vector<float> t_val(kEntries7, 0.0f);
    for (int e = 0; e < kEntries7; ++e) {
        const int b = e / 9;
        int t = 0, s = 0;
        tri_lower_idx(b, t, s);
        check_true(t >= 0 && t < C && s >= 0 && s <= t, "Stage-1 P7 tri_lower_idx bounds");
        const int rr = (e % 9) / 3, cc = e % 3;
        const float* urow = s_T + size_t(t * R + rr) * N + size_t(s * R);
        const float* d = &s_D[size_t(s) * 9];
        float acc = 0.0f;
        for (int m = 0; m < R; ++m) acc = std::fma(urow[m], d[m * 3 + cc], acc);
        t_val[e] = acc;
    }
    for (int e = 0; e < kEntries7; ++e) {
        const int b = e / 9;
        int t = 0, s = 0;
        tri_lower_idx(b, t, s);
        const int rr = (e % 9) / 3, cc = e % 3;
        s_T[size_t(t * R + rr) * N + size_t(s * R + cc)] = t_val[e];
    }
    float* dst = T_scratch + (size_t(c_idx) * size_t(H_V) + size_t(h)) * (size_t(N) * N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            dst[size_t(i) * N + size_t(j)] = (j > i) ? 0.0f : s_T[size_t(i) * N + size_t(j)];
        }
    }
}

// Simulates the fixed Stage-2+3 GPU kernel (exact R12-4 execution order & layouts).
void sim_stage23_gpu_cta(const float* qkv, const float* g_f32, const float* beta_f32,
                         const float* T_scratch, float* state_f32, float* out_f32,
                         int M, int H_QK, int H_V, int num_chunks, int cta_idx) {
    constexpr int C = kChunkC, N = kStepsN, DK = kDk, DV = kDv, R = kR;
    const int h = cta_idx >> 2;
    const int s = cta_idx & 3;
    const int dv0 = s * kDvRowsPerCta;
    const int h_qk = (h * H_QK) / H_V;
    const size_t q_dim = size_t(H_QK) * DK;
    const size_t k_dim = size_t(H_QK) * R * DK;
    const size_t qkv_dim = q_dim + k_dim + size_t(H_V) * R * DV;
    const size_t q_off = size_t(h_qk) * DK;
    const size_t k_off = q_dim + size_t(h_qk) * R * DK;
    const size_t v_off = q_dim + k_dim + size_t(h) * R * DV + size_t(dv0);

    std::vector<uint16_t> s_k_hi(size_t(N) * DK, 0), s_k_lo(size_t(N) * DK, 0);
    std::vector<uint16_t> s_y_hilo(size_t(3) * 2 * C * C, 0);
    std::vector<float> s_red(size_t(4) * C * C, 0.0f);
    std::vector<float> s_G(N, 0.0f), s_b(N, 0.0f), s_bg(N, 0.0f), s_c(N, 0.0f), s_egp(C, 0.0f), s_qinv(C, 0.0f);

    // Fixed state_f32 indexing: st[2*k] (NOT st[2*k*DK]).
    std::array<SimFragF, 8> S0T{};
    for (int w = 0; w < 8; ++w) {
        for (int l = 0; l < 32; ++l) {
            const int l16 = l & 15, hi = l >> 4;
            const size_t base = (size_t(h) * DV + size_t(dv0) + size_t(l16)) * DK + size_t(16 * w + hi);
            for (int k = 0; k < 8; ++k) {
                check_true(base + size_t(2 * k) < size_t(H_V) * DV * DK, "state_f32 load in bounds");
                S0T[w][l][k] = state_f32[base + size_t(2 * k)];
            }
        }
    }

    for (int c_idx = 0; c_idx < num_chunks; ++c_idx) {
        const int m0 = c_idx * C;
        const int L = std::min(C, M - m0);
        const int n_cur = L * R;

        float g_acc = 0.0f;
        for (int t = 0; t < L; ++t) {
            g_acc += g_f32[size_t(m0 + t) * size_t(H_V) + size_t(h)];
            s_G[t * R + 0] = g_acc; s_G[t * R + 1] = g_acc; s_G[t * R + 2] = g_acc;
        }
        for (int j = n_cur; j < N; ++j) s_G[j] = g_acc;
        const float s_gend = g_acc;
        const float s_ge = std::exp(s_gend);
        for (int j = 0; j < N; ++j) {
            s_b[j] = (j < n_cur) ? beta_f32[(size_t(m0 + j / R) * size_t(H_V) + size_t(h)) * R + size_t(j % R)] : 0.0f;
            s_bg[j] = s_b[j] * std::exp(std::min(s_G[j], 0.0f));
            s_c[j] = std::exp(std::min(s_gend - s_G[j], 0.0f));
        }
        for (int t = 0; t < C; ++t) s_egp[t] = std::exp(std::min(s_G[t * R + R - 1], 0.0f));

        for (int j = 0; j < N; ++j) {
            float sq = 0.0f;
            std::array<float, DK> row{};
            if (j < n_cur) {
                const float* src = qkv + size_t(m0 + j / R) * qkv_dim + k_off + size_t(j % R) * DK;
                for (int d = 0; d < DK; ++d) { row[d] = src[d]; sq = std::fma(row[d], row[d], sq); }
            }
            const float inv = 1.0f / std::sqrt(sq + kNormEps);
            for (int lane = 0; lane < 32; ++lane) {
                const int off = j * DK + sim_k_block(4 * lane, j) + 4 * (lane & 3);
                check_true(off + 3 < N * DK, "s_k_hi/lo swizzle write in bounds");
                uint32_t vh = 0, vl = 0;
                sim_split2(row[4 * lane + 0] * inv, row[4 * lane + 1] * inv, vh, vl);
                s_k_hi[off + 0] = uint16_t(vh & 0xFFFFu); s_k_hi[off + 1] = uint16_t(vh >> 16);
                s_k_lo[off + 0] = uint16_t(vl & 0xFFFFu); s_k_lo[off + 1] = uint16_t(vl >> 16);
                sim_split2(row[4 * lane + 2] * inv, row[4 * lane + 3] * inv, vh, vl);
                s_k_hi[off + 2] = uint16_t(vh & 0xFFFFu); s_k_hi[off + 3] = uint16_t(vh >> 16);
                s_k_lo[off + 2] = uint16_t(vl & 0xFFFFu); s_k_lo[off + 3] = uint16_t(vl >> 16);
            }
        }
        for (int t = 0; t < C; ++t) {
            float sq = 0.0f;
            if (t < L) {
                const float* src = qkv + size_t(m0 + t) * qkv_dim + q_off;
                for (int d = 0; d < DK; ++d) sq = std::fma(src[d], src[d], sq);
            }
            s_qinv[t] = (t < L) ? (1.0f / std::sqrt(sq + kNormEps)) * kInvSqrtDk : 0.0f;
        }

        // (3) + (5) Y = K S0^T
        std::array<std::array<SimFragF, 8>, 3> acc_y{};
        for (int w = 0; w < 8; ++w) {
            SimFragH s0h{}, s0l{};
            sim_pack_s0t_to_b(S0T[w], s0h, s0l);
            for (int jt = 0; jt < 3; ++jt) {
                SimFragH ah{}, al{};
                for (int l = 0; l < 32; ++l) {
                    const int j = 16 * jt + (l & 15);
                    const int off = j * DK + sim_k_block(16 * w, j);
                    for (int m = 0; m < 16; ++m) { ah[l][m] = s_k_hi[off + m]; al[l][m] = s_k_lo[off + m]; }
                }
                SimFragF z{};
                z = sim_wmma_split3(ah, al, s0h, s0l, z);
                for (int l = 0; l < 32; ++l) {
                    for (int k = 0; k < 8; ++k) z[l][k] *= s_bg[16 * jt + 2 * k + (l >> 4)];
                }
                acc_y[jt][w] = z;
            }
        }

        // (6+7) Binary-tree reduction + parity check vs serial for(w=0..7)
        std::vector<float> y_tmp(256, 0.0f);
        for (int jt = 0; jt < 3; ++jt) {
            const SimFragF tree = sim_reduce_tile_tree(acc_y[jt], s_red, y_tmp.data());
            for (int l = 0; l < 32; ++l) {
                const int l16 = l & 15, hi = l >> 4;
                for (int k = 0; k < 8; ++k) {
                    float ser = 0.0f;
                    for (int w = 0; w < 8; ++w) ser += acc_y[jt][w][l][k];
                    const float diff = std::abs(tree[l][k] - ser);
                    check_true(diff <= 1e-5f * std::max(1.0f, std::abs(ser)), "Step 6 binary-tree == serial sum");
                    const SplitFp16Pair p = split_fp16(tree[l][k]);
                    const size_t e = size_t(l16) * C + size_t(2 * k + hi);
                    s_y_hilo[size_t(jt) * 512 + e] = p.hi;
                    s_y_hilo[size_t(jt) * 512 + 256 + e] = p.lo;
                }
            }
        }

        // (8) U = T diag(beta) V, T Y -> Delta (un-decayed so Gamma[t][j] in (0, 1])
        std::array<SimFragF, 3> delta_tile{};
        for (int w = 0; w < 3; ++w) {
            SimFragF acc_u{}, acc_ty{};
            const float* Tblk = T_scratch + (size_t(c_idx) * size_t(H_V) + size_t(h)) * (size_t(N) * N);
            for (int jt = 0; jt <= w; ++jt) {
                SimFragH th{}, tl{}, vh{}, vl{};
                for (int l = 0; l < 32; ++l) {
                    const int l16 = l & 15;
                    const float* Trow = Tblk + size_t(16 * w + l16) * N + size_t(16 * jt);
                    for (int m = 0; m < 16; ++m) {
                        const SplitFp16Pair tp = split_fp16(Trow[m]);
                        th[l][m] = tp.hi; tl[l][m] = tp.lo;
                        const int j = 16 * jt + m;
                        float xv = 0.0f;
                        if (j < n_cur) {
                            xv = qkv[size_t(m0 + j / R) * qkv_dim + v_off + size_t(j % R) * DV + size_t(l16)] * s_b[j];
                        }
                        const SplitFp16Pair vp = split_fp16(xv);
                        vh[l][m] = vp.hi; vl[l][m] = vp.lo;
                    }
                }
                acc_u = sim_wmma_split3(th, tl, vh, vl, acc_u);
                const SimFragH yh = sim_ld_hv(&s_y_hilo[size_t(jt) * 512], C);
                const SimFragH yl = sim_ld_hv(&s_y_hilo[size_t(jt) * 512 + 256], C);
                acc_ty = sim_wmma_split3(th, tl, yh, yl, acc_ty);
            }
            for (int l = 0; l < 32; ++l) {
                for (int k = 0; k < 8; ++k) delta_tile[w][l][k] = acc_u[l][k] - acc_ty[l][k];
            }
        }
        for (int w = 0; w < 3; ++w) {
            for (int l = 0; l < 32; ++l) {
                const int l16 = l & 15, hi = l >> 4;
                for (int k = 0; k < 8; ++k) {
                    const SplitFp16Pair p = split_fp16(delta_tile[w][l][k]);
                    const size_t e = size_t(l16) * C + size_t(2 * k + hi);
                    s_y_hilo[size_t(w) * 512 + e] = p.hi;
                    s_y_hilo[size_t(w) * 512 + 256 + e] = p.lo;
                }
            }
        }

        // Load Q once per chunk (reused in Steps 12 and 9).
        std::array<SimFragH, 8> q_hi{}, q_lo{};
        for (int w = 0; w < 8; ++w) {
            for (int l = 0; l < 32; ++l) {
                const int l16 = l & 15;
                for (int m = 0; m < 16; ++m) {
                    float xv = 0.0f;
                    if (l16 < L) xv = qkv[size_t(m0 + l16) * qkv_dim + q_off + size_t(16 * w + m)] * s_qinv[l16];
                    const SplitFp16Pair p = split_fp16(xv);
                    q_hi[w][l][m] = p.hi; q_lo[w][l][m] = p.lo;
                }
            }
        }

        // (12) O_inter = Q S0^T -> binary tree -> out_f32
        std::array<SimFragF, 8> acc_oi_w{};
        for (int w = 0; w < 8; ++w) {
            SimFragH s0h{}, s0l{};
            sim_pack_s0t_to_b(S0T[w], s0h, s0l);
            SimFragF z{};
            acc_oi_w[w] = sim_wmma_split3(q_hi[w], q_lo[w], s0h, s0l, z);
        }
        const SimFragF acc_oi = sim_reduce_tile_tree(acc_oi_w, s_red, nullptr);
        for (int l = 0; l < 32; ++l) {
            const int l16 = l & 15, hi = l >> 4;
            for (int k = 0; k < 8; ++k) {
                const int t = 2 * k + hi;
                if (t < L) out_f32[(size_t(m0 + t) * size_t(H_V) + size_t(h)) * DV + size_t(dv0 + l16)] = s_egp[t] * acc_oi[l][k];
            }
        }

        // (9) + (10) P = Q K^T -> binary tree
        std::array<std::array<SimFragF, 8>, 3> acc_p_w{};
        for (int w = 0; w < 8; ++w) {
            for (int jt = 0; jt < 3; ++jt) {
                SimFragH kh{}, kl{};
                for (int l = 0; l < 32; ++l) {
                    const int j = 16 * jt + (l & 15);
                    const int off = j * DK + sim_k_block(16 * w, j);
                    for (int m = 0; m < 16; ++m) { kh[l][m] = s_k_hi[off + m]; kl[l][m] = s_k_lo[off + m]; }
                }
                SimFragF z{};
                acc_p_w[jt][w] = sim_wmma_split3(q_hi[w], q_lo[w], kh, kl, z);
            }
        }
        std::array<SimFragF, 3> acc_p{};
        for (int jt = 0; jt < 3; ++jt) acc_p[jt] = sim_reduce_tile_tree(acc_p_w[jt], s_red, nullptr);

        // (11+13) Warp 0 only: Gamma P -> p_hilo (in s_red[0..2]) -> O += (Gamma P) Delta
        std::vector<uint16_t> p_hilo(size_t(3) * 2 * C * C, 0);
        for (int jt = 0; jt < 3; ++jt) {
            for (int l = 0; l < 32; ++l) {
                const int l16 = l & 15, hi = l >> 4;
                const int j = 16 * jt + l16;
                const float g_j = s_G[j];
                for (int k = 0; k < 8; ++k) {
                    const int t = 2 * k + hi;
                    const float p = (j <= t * R + R - 1)
                        ? acc_p[jt][l][k] * std::exp(std::min(s_G[t * R + R - 1] - g_j, 0.0f))
                        : 0.0f;
                    const SplitFp16Pair pp = split_fp16(p);
                    p_hilo[size_t(jt) * 512 + size_t(t) * C + size_t(l16)] = pp.hi;
                    p_hilo[size_t(jt) * 512 + 256 + size_t(t) * C + size_t(l16)] = pp.lo;
                }
            }
        }
        SimFragF acc_o{};
        for (int jt = 0; jt < 3; ++jt) {
            const SimFragH ph = sim_ld_hv(&p_hilo[size_t(jt) * 512], C);
            const SimFragH pl = sim_ld_hv(&p_hilo[size_t(jt) * 512 + 256], C);
            const SimFragH dh = sim_ld_hv(&s_y_hilo[size_t(jt) * 512], C);
            const SimFragH dl = sim_ld_hv(&s_y_hilo[size_t(jt) * 512 + 256], C);
            acc_o = sim_wmma_split3(ph, pl, dh, dl, acc_o);
        }
        for (int l = 0; l < 32; ++l) {
            const int l16 = l & 15, hi = l >> 4;
            for (int k = 0; k < 8; ++k) {
                const int t = 2 * k + hi;
                if (t < L) out_f32[(size_t(m0 + t) * size_t(H_V) + size_t(h)) * DV + size_t(dv0 + l16)] += acc_o[l][k];
            }
        }

        // (14) S0T <- e^{G_end} S0T + (diag(c_dec) K)^T Delta
        for (int w = 0; w < 8; ++w) {
            for (int l = 0; l < 32; ++l) {
                for (int k = 0; k < 8; ++k) S0T[w][l][k] *= s_ge;
            }
            for (int jt = 0; jt < 3; ++jt) {
                SimFragH kh{}, kl{};
                const int jb = 16 * jt;
                for (int l = 0; l < 32; ++l) {
                    const int l16 = l & 15;
                    for (int m = 0; m < 16; ++m) {
                        const int j = jb + m;
                        const float ksc = (f16_bits_to_f32(s_k_hi[j * DK + sim_k_block(16 * w, j) + l16]) +
                                           f16_bits_to_f32(s_k_lo[j * DK + sim_k_block(16 * w, j) + l16])) * s_c[j];
                        const SplitFp16Pair kp = split_fp16(ksc);
                        kh[l][m] = kp.hi;
                        kl[l][m] = kp.lo;
                    }
                }
                const SimFragH bh = sim_ld_hv(&s_y_hilo[size_t(jt) * 512], C);
                const SimFragH bl = sim_ld_hv(&s_y_hilo[size_t(jt) * 512 + 256], C);
                S0T[w] = sim_wmma_split3(kh, kl, bh, bl, S0T[w]);
            }
        }
    }

    for (int w = 0; w < 8; ++w) {
        for (int l = 0; l < 32; ++l) {
            const int l16 = l & 15, hi = l >> 4;
            const size_t base = (size_t(h) * DV + size_t(dv0) + size_t(l16)) * DK + size_t(16 * w + hi);
            for (int k = 0; k < 8; ++k) {
                check_true(base + size_t(2 * k) < size_t(H_V) * DV * DK, "state_f32 store in bounds");
                state_f32[base + size_t(2 * k)] = S0T[w][l][k];
            }
        }
    }
}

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

    // ------------------------------------------------------------------------
    // [6] W11-6 regression: triangular index bounds + exact Core-v6 GPU layout sim
    // ------------------------------------------------------------------------
    std::printf("\n[6] W11-6 regression: triangular index formulas + exact Core-v6 (M=512, H=24) & tail (M=37) GPU-layout parity\n");
    {
        for (int i = 1; i < kStepsN; ++i) {
            for (int j = 0; j < i; ++j) {
                const int idx = i * (i - 1) / 2 + j;
                int gi = -1, gj = -1;
                tri_strict_lower_idx(idx, gi, gj);
                check_true(gi == i && gj == j, "tri_strict_lower_idx exact for 0..1127");
            }
        }
        for (int t = 1; t < kChunkC; ++t) {
            for (int s = 0; s < t; ++s) {
                const int b = t * (t - 1) / 2 + s;
                int gt = -1, gs = -1;
                tri_strict_lower_idx(b, gt, gs);
                check_true(gt == t && gs == s, "tri_strict_lower_idx exact for 0..119");
            }
        }
        for (int t = 0; t < kChunkC; ++t) {
            for (int s = 0; s <= t; ++s) {
                const int b = t * (t + 1) / 2 + s;
                int gt = -1, gs = -1;
                tri_lower_idx(b, gt, gs);
                check_true(gt == t && gs == s, "tri_lower_idx exact for 0..135");
            }
        }
        std::printf("  triangular inverses exact across P2 (0..1127), P5 (0..119), P7 (0..135)\n");

        // Exact Core-v6 shape (M=512) + unaligned tail (M=37), H_QK=H_V=24, DK=128, DV=64, R=3.
        for (int M : {512, 37}) {
            constexpr int H = kHeads, DK = kDk, DV = kDv, R = kR;
            const int nc = int(gdp_wy_wmma_num_chunks(M));
            const size_t q_dim = size_t(H) * DK;
            const size_t k_dim = size_t(H) * R * DK;
            const size_t qkv_dim = q_dim + k_dim + size_t(H) * R * DV;
            std::vector<float> qkv(size_t(M) * qkv_dim, 0.0f);
            std::vector<float> g(size_t(M) * H, 0.0f);
            std::vector<float> beta(size_t(M) * H * R, 0.0f);
            std::vector<float> state(size_t(H) * DV * DK, 0.0f);
            std::vector<float> out(size_t(M) * H * DV, 0.0f);
            std::vector<float> T_scratch(gdp_wy_wmma_scratch_bytes(M, H) / sizeof(float), 0.0f);

            std::mt19937_64 rng(9000 + uint64_t(M));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::uniform_real_distribution<float> ud_g(0.005f, 0.15f);
            for (float& x : qkv) x = nd(rng);
            for (float& x : g) x = -ud_g(rng);
            for (float& x : beta) x = 1.0f / (1.0f + std::exp(-nd(rng)));
            for (float& x : state) x = nd(rng) * 0.05f;
            const std::vector<float> state_init = state;

            // Test head 0 and head 23 (boundary check on last head / last d_v tile 63, dk 127!)
            // plus verify Stage-1 T matches CPU reference on all chunks for those heads.
            double worst_T = 0.0, worst_O = 0.0, worst_S = 0.0;
            for (int h : {0, 23}) {
                for (int c_idx = 0; c_idx < nc; ++c_idx) {
                    sim_stage1_gpu_cta(qkv.data(), g.data(), beta.data(), T_scratch.data(), M, H, H, c_idx, h);
                }
                for (int s = 0; s < kDvTiles; ++s) {
                    sim_stage23_gpu_cta(qkv.data(), g.data(), beta.data(), T_scratch.data(),
                                        state.data(), out.data(), M, H, H, nc, (h << 2) | s);
                }
                // Build per-head FP64 golden from exact normalized q, k, v, g, beta, S0.
                std::vector<double> qh(size_t(M) * DK), kh(size_t(M) * R * DK), vh(size_t(M) * R * DV);
                std::vector<double> gh(M), bh(size_t(M) * R), S0h(size_t(DV) * DK);
                for (int t = 0; t < M; ++t) {
                    gh[t] = double(g[size_t(t) * H + h]);
                    double sq = 0.0;
                    for (int d = 0; d < DK; ++d) {
                        const double x = double(qkv[size_t(t) * qkv_dim + size_t(h) * DK + d]);
                        qh[size_t(t) * DK + d] = x; sq += x * x;
                    }
                    const double qinv = 1.0 / std::sqrt(sq + double(kNormEps)) * double(kInvSqrtDk);
                    for (int d = 0; d < DK; ++d) qh[size_t(t) * DK + d] *= qinv;
                    for (int u = 0; u < R; ++u) {
                        bh[size_t(t) * R + u] = double(beta[(size_t(t) * H + h) * R + u]);
                        sq = 0.0;
                        for (int d = 0; d < DK; ++d) {
                            const double x = double(qkv[size_t(t) * qkv_dim + q_dim + (size_t(h) * R + u) * DK + d]);
                            kh[(size_t(t) * R + u) * DK + d] = x; sq += x * x;
                        }
                        const double kinv = 1.0 / std::sqrt(sq + double(kNormEps));
                        for (int d = 0; d < DK; ++d) kh[(size_t(t) * R + u) * DK + d] *= kinv;
                        for (int d = 0; d < DV; ++d) {
                            vh[(size_t(t) * R + u) * DV + d] = double(qkv[size_t(t) * qkv_dim + q_dim + k_dim + (size_t(h) * R + u) * DV + d]);
                        }
                    }
                }
                for (size_t i = 0; i < S0h.size(); ++i) S0h[i] = double(state_init[size_t(h) * DV * DK + i]);
                for (int c_idx = 0; c_idx < nc; ++c_idx) {
                    const int m0 = c_idx * kChunkC, Lc = std::min(kChunkC, M - m0);
                    std::vector<double> Tref(size_t(kStepsN) * kStepsN, 0.0);
                    gdp_wy_stage1_compute_T_cpu<double>(
                        kh.data() + size_t(m0) * R * DK, gh.data() + m0, bh.data() + size_t(m0) * R, Tref.data(), Lc, DK);
                    const float* Tgot = T_scratch.data() + (size_t(c_idx) * H + h) * kTSlotFloats;
                    for (size_t i = 0; i < kTSlotFloats; ++i) {
                        worst_T = std::max(worst_T, std::abs(double(Tgot[i]) - Tref[i]));
                    }
                }
                std::vector<double> Oref(size_t(M) * DV, 0.0), Sref(size_t(DV) * DK, 0.0);
                gdp_h3_sequential_fp64_ref<double>(qh.data(), kh.data(), vh.data(), gh.data(), bh.data(), S0h.data(), Oref.data(), Sref.data(), M);
                std::vector<float> Ogot(size_t(M) * DV, 0.0f), Sgot(size_t(DV) * DK, 0.0f);
                for (int t = 0; t < M; ++t) {
                    for (int d = 0; d < DV; ++d) Ogot[size_t(t) * DV + d] = out[(size_t(t) * H + h) * DV + d];
                }
                for (size_t i = 0; i < Sgot.size(); ++i) Sgot[i] = state[size_t(h) * DV * DK + i];
                check_true(all_finite(Ogot) && all_finite(Sgot), "Core-v6 GPU-sim outputs finite");
                worst_O = std::max(worst_O, rel_err(Ogot, Oref));
                worst_S = std::max(worst_S, rel_err(Sgot, Sref));
            }
            std::printf("  Core-v6 M=%-3d H=24 DK=128 DV=64 R=3 (heads 0,23): max|T-Tref| = %.3e  O_rel = %.3e  S_rel = %.3e\n",
                        M, worst_T, worst_O, worst_S);
            check_true(worst_T < 1e-5, "Stage-1 GPU-sim T matches FP64 ref < 1e-5");
            check_true(worst_O < kTolSplit && worst_S < kTolSplit, "Stage-2+3 GPU-sim O/S match FP64 golden < 1e-5");
        }
    }

    // Exact mirror of gdp_recurrence_h3_cpu from nefon/csrc/nemochonk/nemochonk_kernels.cu
    // (lines 17105-17205) for ground-truth Core-v6 end-to-end verification in Section [7].
    auto gdp_recurrence_h3_ref_exact = [](
        const float* qkv_convolved,
        const float* g_f32,
        const float* beta_f32,
        float* state_f32,
        float* out_f32,
        int M, int H_QK, int H_V, int DK, int DV, int num_householder)
    {
        if (M <= 0 || H_QK <= 0 || H_V <= 0 || DK <= 0 || DV <= 0 || num_householder <= 0) return;
        const size_t q_dim = static_cast<size_t>(H_QK) * static_cast<size_t>(DK);
        const size_t k_dim = static_cast<size_t>(H_QK) * static_cast<size_t>(num_householder) * static_cast<size_t>(DK);
        const size_t v_dim = static_cast<size_t>(H_V) * static_cast<size_t>(num_householder) * static_cast<size_t>(DV);
        const size_t qkv_dim = q_dim + k_dim + v_dim;
        const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(DK));

        std::vector<float> q_norm(static_cast<size_t>(DK));
        std::vector<float> k_norm(static_cast<size_t>(DK));
        std::vector<float> v_pred(static_cast<size_t>(DV));

        for (int m = 0; m < M; ++m) {
            const float* row = qkv_convolved + static_cast<size_t>(m) * qkv_dim;
            for (int h = 0; h < H_V; ++h) {
                const int h_qk = (h * H_QK) / H_V;
                float* S = state_f32 + static_cast<size_t>(h) * static_cast<size_t>(DV) * static_cast<size_t>(DK);

                const float* q_ptr = row + static_cast<size_t>(h_qk) * static_cast<size_t>(DK);
                double q_sq = 0.0;
                for (int j = 0; j < DK; ++j) q_sq += static_cast<double>(q_ptr[j]) * static_cast<double>(q_ptr[j]);
                const float q_inv = (1.0f / std::sqrt(static_cast<float>(q_sq) + 1e-6f)) * inv_sqrt_dk;
                for (int j = 0; j < DK; ++j) q_norm[static_cast<size_t>(j)] = q_ptr[j] * q_inv;

                const float g_exp = std::exp(g_f32[static_cast<size_t>(m) * H_V + h]);

                for (int u = 0; u < num_householder; ++u) {
                    const float* k_ptr = row + q_dim + (static_cast<size_t>(h_qk) * num_householder + u) * static_cast<size_t>(DK);
                    const float* v_ptr = row + q_dim + k_dim + (static_cast<size_t>(h) * num_householder + u) * static_cast<size_t>(DV);
                    const float beta_u = beta_f32[(static_cast<size_t>(m) * H_V + h) * num_householder + u];

                    double k_sq = 0.0;
                    for (int j = 0; j < DK; ++j) k_sq += static_cast<double>(k_ptr[j]) * static_cast<double>(k_ptr[j]);
                    const float k_inv = 1.0f / std::sqrt(static_cast<float>(k_sq) + 1e-6f);
                    for (int j = 0; j < DK; ++j) k_norm[static_cast<size_t>(j)] = k_ptr[j] * k_inv;

                    if (u == 0) {
                        const size_t elems = static_cast<size_t>(DV) * static_cast<size_t>(DK);
                        for (size_t idx = 0; idx < elems; ++idx) S[idx] *= g_exp;
                    }

                    for (int i = 0; i < DV; ++i) {
                        float* s_row = S + static_cast<size_t>(i) * static_cast<size_t>(DK);
                        float vp = 0.0f;
                        for (int j = 0; j < DK; ++j) vp += s_row[j] * k_norm[static_cast<size_t>(j)];
                        v_pred[static_cast<size_t>(i)] = vp;
                    }

                    for (int i = 0; i < DV; ++i) {
                        float* s_row = S + static_cast<size_t>(i) * static_cast<size_t>(DK);
                        const float dv = beta_u * (v_ptr[i] - v_pred[static_cast<size_t>(i)]);
                        for (int j = 0; j < DK; ++j) s_row[j] += dv * k_norm[static_cast<size_t>(j)];
                    }
                }

                float* o_ptr = out_f32 + (static_cast<size_t>(m) * H_V + h) * static_cast<size_t>(DV);
                for (int i = 0; i < DV; ++i) {
                    const float* s_row = S + static_cast<size_t>(i) * static_cast<size_t>(DK);
                    float op = 0.0f;
                    for (int j = 0; j < DK; ++j) op += s_row[j] * q_norm[static_cast<size_t>(j)];
                    o_ptr[i] = op;
                }
            }
        }
    };

    // ------------------------------------------------------------------------
    // [7] W12-0 regression: exact launch_gdp_recurrence_h3 mirror @ Core-v6
    //     (M=512, H=24, DK=128, DV=64, R=3) with fast-decay heads (g in [-20, 0]),
    //     large non-zero initial state_f32, and >65504 outlier saturation check.
    // ------------------------------------------------------------------------
    std::printf("\n[7] W12-0 regression: exact gdp_recurrence_h3 mirror @ Core-v6 (M=512, H=24) fast-decay + large S0 + >65504 outliers\n");
    {
        constexpr int M = 512, H = kHeads, DK = kDk, DV = kDv, R = kR;
        const int nc = int(gdp_wy_wmma_num_chunks(M));
        const size_t q_dim = size_t(H) * DK;
        const size_t k_dim = size_t(H) * R * DK;
        const size_t qkv_dim = q_dim + k_dim + size_t(H) * R * DV;
        std::vector<float> qkv(size_t(M) * qkv_dim, 0.0f);
        std::vector<float> g(size_t(M) * H, 0.0f);
        std::vector<float> beta(size_t(M) * H * R, 0.0f);
        std::vector<float> state_ref(size_t(H) * DV * DK, 0.0f);
        std::vector<float> out_ref(size_t(M) * H * DV, 0.0f);
        std::vector<float> T_scratch(gdp_wy_wmma_scratch_bytes(M, H) / sizeof(float), 0.0f);

        std::mt19937_64 rng(20261224ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& x : qkv) x = nd(rng);
        for (float& x : beta) x = 1.0f / (1.0f + std::exp(-nd(rng) * 2.0f));
        // Realistic large non-zero initial state (std = 2.0, peaks ~ +-10).
        for (float& x : state_ref) x = nd(rng) * 2.0f;

        // Assign diverse decay regimes across ALL 24 heads:
        //   0..3:   g = 0 (no decay)
        //   4..7:   slow CDER heads g in [-2e-4, -1e-5]
        //   8..11:  normal heads g in [-0.15, -0.005]
        //   12..15: moderate fast heads g in [-1.5, -0.5]  (exp(G_t - G_end) up to ~6e9 -> old kernel NaN!)
        //   16..19: fast heads g in [-6.0, -1.5]           (exp(G_t - G_end) up to ~1e39 -> old kernel FP32 INF/NaN!)
        //   20..23: extreme fast heads g in [-20.0, -5.0]  (exp(G_t - G_end) up to ~1e130 -> old kernel total NaN!)
        for (int t = 0; t < M; ++t) {
            for (int h = 0; h < H; ++h) {
                float gv = 0.0f;
                const int grp = h / 4;
                if (grp == 0)      gv = 0.0f;
                else if (grp == 1) gv = -std::uniform_real_distribution<float>(1e-5f, 2e-4f)(rng);
                else if (grp == 2) gv = -std::uniform_real_distribution<float>(0.005f, 0.15f)(rng);
                else if (grp == 3) gv = -std::uniform_real_distribution<float>(0.5f, 1.5f)(rng);
                else if (grp == 4) gv = -std::uniform_real_distribution<float>(1.5f, 6.0f)(rng);
                else               gv = -std::uniform_real_distribution<float>(5.0f, 20.0f)(rng);
                g[size_t(t) * H + h] = gv;
            }
        }

        std::vector<float> state_got = state_ref;
        std::vector<float> out_got(size_t(M) * H * DV, 0.0f);

        gdp_recurrence_h3_ref_exact(qkv.data(), g.data(), beta.data(), state_ref.data(), out_ref.data(), M, H, H, DK, DV, R);
        for (int h = 0; h < H; ++h) {
            for (int c_idx = 0; c_idx < nc; ++c_idx) {
                sim_stage1_gpu_cta(qkv.data(), g.data(), beta.data(), T_scratch.data(), M, H, H, c_idx, h);
            }
            for (int s = 0; s < kDvTiles; ++s) {
                sim_stage23_gpu_cta(qkv.data(), g.data(), beta.data(), T_scratch.data(),
                                    state_got.data(), out_got.data(), M, H, H, nc, (h << 2) | s);
            }
        }
        check_true(all_finite(out_got) && all_finite(state_got), "W12-0 all 24 heads finite (0 NaN/Inf)");
        std::vector<double> out_ref_d(out_ref.begin(), out_ref.end());
        std::vector<double> state_ref_d(state_ref.begin(), state_ref.end());
        const double o_rel = rel_err(out_got, out_ref_d);
        const double s_rel = rel_err(state_got, state_ref_d);
        double worst_h_o = 0.0, worst_h_s = 0.0;
        for (int h = 0; h < H; ++h) {
            double on = 0.0, od = 0.0, sn = 0.0, sd = 0.0;
            for (int t = 0; t < M; ++t) {
                for (int d = 0; d < DV; ++d) {
                    const size_t idx = (size_t(t) * H + h) * DV + d;
                    const double diff = double(out_got[idx]) - double(out_ref[idx]);
                    on += diff * diff;
                    od += double(out_ref[idx]) * double(out_ref[idx]);
                }
            }
            for (size_t i = 0; i < size_t(DV) * DK; ++i) {
                const size_t idx = size_t(h) * DV * DK + i;
                const double diff = double(state_got[idx]) - double(state_ref[idx]);
                sn += diff * diff;
                sd += double(state_ref[idx]) * double(state_ref[idx]);
            }
            worst_h_o = std::max(worst_h_o, std::sqrt(on) / std::max(std::sqrt(od), 1e-300));
            worst_h_s = std::max(worst_h_s, std::sqrt(sn) / std::max(std::sqrt(sd), 1e-300));
        }
        std::printf("  all 24 heads (g in [-20, 0], std(S0)=2.0): O_rel = %.3e (worst head %.3e)  S_rel = %.3e (worst head %.3e)\n",
                    o_rel, worst_h_o, s_rel, worst_h_s);
        check_true(o_rel < 1e-4 && worst_h_o < 1e-4, "W12-0 O rel_l2 < 1e-4 across all 24 heads");
        check_true(s_rel < 1e-4 && worst_h_s < 1e-4, "W12-0 S rel_l2 < 1e-4 across all 24 heads");

        // Fast-decay sweep through public header API (exact cases that previously exploded to NaN).
        for (double g_val : {-0.15, -0.5, -0.75, -1.0, -1.2, -1.5, -2.0, -6.0, -20.0}) {
            constexpr int L = 512;
            Case c = make_case(CaseKind::kRealisticCoreV6, L, 7777);
            std::fill(c.g.begin(), c.g.end(), g_val);
            const auto [O_ref, S_ref] = run_golden(c);
            const Errs e = run_wy<float, true>(c, O_ref, S_ref);
            check_true(e.o < 1e-5 && e.s < 1e-5, "fast-decay sweep O_rel/S_rel < 1e-5 (0 NaN)");
        }
        std::printf("  fast-decay sweep g in {-0.15, -0.5, -0.75, -1.0, -1.2, -1.5, -2.0, -6.0, -20.0}: all O_rel, S_rel < 1e-5 (0 NaN)\n");

        // Outlier > 65504 saturation check (no (+inf) + (-inf) = NaN).
        {
            const SplitFp16Pair p_pos = split_fp16(70000.0f);
            const SplitFp16Pair p_neg = split_fp16(-70000.0f);
            const SplitFp16Pair p_huge = split_fp16(500000.0f);
            const float rec_pos = f16_bits_to_f32(p_pos.hi) + f16_bits_to_f32(p_pos.lo);
            const float rec_neg = f16_bits_to_f32(p_neg.hi) + f16_bits_to_f32(p_neg.lo);
            const float rec_huge = f16_bits_to_f32(p_huge.hi) + f16_bits_to_f32(p_huge.lo);
            check_true(std::isfinite(rec_pos) && std::abs(rec_pos - 70000.0f) <= 4.0f, "split_fp16(+70000) exact finite");
            check_true(std::isfinite(rec_neg) && std::abs(rec_neg + 70000.0f) <= 4.0f, "split_fp16(-70000) exact finite");
            check_true(std::isfinite(rec_huge) && rec_huge > 0.0f, "split_fp16(+500000) finite positive");
            std::printf("  split_fp16 >65504 saturation: 70000 -> %.1f, -70000 -> %.1f, 500000 -> %.1f (0 Inf/NaN)\n",
                        rec_pos, rec_neg, rec_huge);
        }
    }

    std::printf("\n[OK] all %d checks passed\n", g_checks);
    return 0;
}
