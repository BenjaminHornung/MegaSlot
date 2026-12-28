// Wave-64 Phase-A Track 1: CPU + ASan/UBSan parity test for Full-WMMA BT=32 (N=96)
// GDP-H3 Block-WY prefill algorithm (exact mirror of gdp_wy_bt32_stage1_kernel and
// gdp_wy_bt32_stage23_kernel in nefon/csrc/nemochonk/nemochonk_gdp_wy_wmma.cu)
// against FP64 exact sequential R=3 Householder recurrence across L=4096+.
//
// Build & run (0% GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I nefon/include nefon/tests/test_w64_gdp_wy_wmma_bt32_cpu.cpp -o /tmp/w64_t1_bt32_cpu
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -I nefon/include nefon/tests/test_w64_gdp_wy_wmma_bt32_cpu.cpp -o /tmp/w64_t1_bt32_asan

#include "nemochonk_gdp_wy_wmma.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using hf::nemochonk::gdp_wy_wmma::f16_bits_to_f32;
using hf::nemochonk::gdp_wy_wmma::f32_to_f16_bits_rne;
using hf::nemochonk::gdp_wy_wmma::gdp_h3_sequential_fp64_ref;
using hf::nemochonk::gdp_wy_wmma::kDk;
using hf::nemochonk::gdp_wy_wmma::kDv;
using hf::nemochonk::gdp_wy_wmma::kF16MaxFinite;
using hf::nemochonk::gdp_wy_wmma::kInvSqrtDk;
using hf::nemochonk::gdp_wy_wmma::kNormEps;
using hf::nemochonk::gdp_wy_wmma::kR;

constexpr int   kBt32C         = 32;
constexpr int   kBt32N         = 3 * kBt32C;  // 96
constexpr int   kBt32TrilTiles = 21;
constexpr int   kBt32GpTiles   = 9;
constexpr float kLog2E         = 1.44269504088896340736f;

inline int bt32_tril_idx(int r, int c) noexcept {
    return ((r * (r + 1)) >> 1) + c;
}

inline int bt32_swz64(int row, int col) noexcept {
    return (row << 6) + ((((col >> 3) ^ (row & 7)) << 3) | (col & 7));
}

inline float clamp_f16_round(float x) noexcept {
    const float xc = std::min(std::max(x, -kF16MaxFinite), kF16MaxFinite);
    return f16_bits_to_f32(f32_to_f16_bits_rne(xc));
}

inline int pow2_scale_exp(float mx) noexcept {
    if (!(mx > 4096.0f)) return 0;
    int e = static_cast<int>(std::ceil(std::log2(mx * (1.0f / 2048.0f))));
    if (e < 0) e = 0;
    if (e > 100) e = 100;
    return e;
}

// Simulated single-tile 16x16x16 FP16->FP32 WMMA: C[16][16] += A_f16 * B_f16^T
// A_row[16][16] row-major, B_row[16][16] row-major (transposed in product), C[16][16] FP32.
inline void wmma_tile_abT(const float* A_f16, const float* B_f16, float* C_f32) noexcept {
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            float acc = C_f32[r * 16 + c];
            for (int k = 0; k < 16; ++k) {
                acc = std::fma(A_f16[r * 16 + k], B_f16[c * 16 + k], acc);
            }
            C_f32[r * 16 + c] = acc;
        }
    }
}

// Simulated single-tile 16x16x16 FP16->FP32 WMMA: C[16][16] += A_f16 * B_f16 (non-transposed B).
inline void wmma_tile_ab(const float* A_f16, const float* B_f16, float* C_f32) noexcept {
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            float acc = C_f32[r * 16 + c];
            for (int k = 0; k < 16; ++k) {
                acc = std::fma(A_f16[r * 16 + k], B_f16[k * 16 + c], acc);
            }
            C_f32[r * 16 + c] = acc;
        }
    }
}

// Exact CPU mirror of gdp_wy_bt32_stage1_kernel + gdp_wy_bt32_stage23_kernel (single head).
void run_bt32_wmma_cpu_model(
    const float* q_raw,     // [M][128]
    const float* k_raw,     // [M][3][128]
    const float* v_raw,     // [M][3][64]
    const float* g_raw,     // [M]
    const float* beta_raw,  // [M][3]
    const float* S0_f32,    // [64][128]
    float*       O_out,     // [M][64]
    float*       S_out,     // [64][128]
    int          M)
{
    std::vector<float> S(S0_f32, S0_f32 + size_t(kDv) * size_t(kDk));
    const int nc = (M + kBt32C - 1) / kBt32C;

    // Reusable per-chunk buffers matching Stage 1 -> Stage 2+3 contract.
    std::vector<float> K_f16(size_t(kBt32N) * kDk, 0.0f);
    std::vector<float> Q_f16(size_t(kBt32C) * kDk, 0.0f);
    std::vector<float> G_log2(kBt32N, 0.0f);
    std::vector<float> B(kBt32N, 0.0f);
    std::vector<float> bg(kBt32N, 0.0f);
    std::vector<float> c_end(kBt32N, 0.0f);
    std::vector<float> egp(kBt32C, 0.0f);

    std::vector<float> T_f32(size_t(kBt32TrilTiles) * 256, 0.0f);
    std::vector<float> GP_f32(size_t(kBt32GpTiles) * 256, 0.0f);

    for (int c_idx = 0; c_idx < nc; ++c_idx) {
        const int m0      = c_idx * kBt32C;
        const int L       = std::min(kBt32C, M - m0);
        const int n_cur   = L * kR;
        const int n_tiles = (L <= 16) ? 3 : 6;

        // ----- Stage 1a: Prefix-scan g and decay metadata -----
        float g_acc = 0.0f;
        float G_tok[kBt32C];
        for (int t = 0; t < kBt32C; ++t) {
            const float gt = (t < L) ? (std::min(g_raw[m0 + t], 0.0f) * kLog2E) : 0.0f;
            g_acc += gt;
            G_tok[t] = g_acc;
        }
        const float G_end = G_tok[kBt32C - 1];
        const float ge    = std::exp2(std::min(G_end, 0.0f));
        for (int t = 0; t < kBt32C; ++t) {
            const float e_gt = std::exp2(std::min(G_tok[t], 0.0f));
            const float ce   = std::exp2(std::min(G_end - G_tok[t], 0.0f));
            egp[t] = e_gt;
            for (int u = 0; u < kR; ++u) {
                const int j = t * kR + u;
                const float bj = (t < L) ? beta_raw[(m0 + t) * kR + u] : 0.0f;
                G_log2[j] = G_tok[t];
                B[j]      = bj;
                bg[j]     = bj * e_gt;
                c_end[j]  = ce;
            }
        }

        // ----- Stage 1b: L2-normalize K and Q -> FP16 -----
        std::fill(K_f16.begin(), K_f16.end(), 0.0f);
        std::fill(Q_f16.begin(), Q_f16.end(), 0.0f);
        for (int j = 0; j < n_cur; ++j) {
            const float* src = k_raw + size_t(m0 * kR + j) * kDk;
            float sq = 0.0f;
            for (int d = 0; d < kDk; ++d) sq = std::fma(src[d], src[d], sq);
            const float inv = 1.0f / std::sqrt(sq + kNormEps);
            for (int d = 0; d < kDk; ++d) K_f16[size_t(j) * kDk + d] = clamp_f16_round(src[d] * inv);
        }
        for (int t = 0; t < L; ++t) {
            const float* src = q_raw + size_t(m0 + t) * kDk;
            float sq = 0.0f;
            for (int d = 0; d < kDk; ++d) sq = std::fma(src[d], src[d], sq);
            const float inv = (1.0f / std::sqrt(sq + kNormEps)) * kInvSqrtDk;
            for (int d = 0; d < kDk; ++d) Q_f16[size_t(t) * kDk + d] = clamp_f16_round(src[d] * inv);
        }

        // ----- Stage 1c: WMMA A = K K^T (21 lower tiles) and GP = Q K^T (9 causal tiles) -----
        float diag_L[6][256];
        float a_intra[6][256];
        float a_inter[9][256];
        std::memset(diag_L, 0, sizeof(diag_L));
        std::memset(a_intra, 0, sizeof(a_intra));
        std::memset(a_inter, 0, sizeof(a_inter));
        std::fill(T_f32.begin(), T_f32.end(), 0.0f);
        std::fill(GP_f32.begin(), GP_f32.end(), 0.0f);

        auto extract_16x16 = [](const std::vector<float>& mat, int r0, int k0, float dst[256]) {
            for (int r = 0; r < 16; ++r) {
                for (int k = 0; k < 16; ++k) {
                    dst[r * 16 + k] = mat[size_t(r0 + r) * kDk + size_t(k0 + k)];
                }
            }
        };

        for (int rb = 0; rb < 6; ++rb) {
            for (int cb = 0; cb <= rb; ++cb) {
                float acc[256] = {};
                for (int k16 = 0; k16 < 8; ++k16) {
                    float a_t[256], b_t[256];
                    extract_16x16(K_f16, rb * 16, k16 * 16, a_t);
                    extract_16x16(K_f16, cb * 16, k16 * 16, b_t);
                    wmma_tile_abT(a_t, b_t, acc);
                }
                if (rb == cb) {
                    for (int rl = 0; rl < 16; ++rl) {
                        for (int cl = 0; cl < 16; ++cl) {
                            float v = 0.0f;
                            if (rl == cl) {
                                v = 1.0f;
                            } else if (rl > cl) {
                                const int i = rb * 16 + rl;
                                const int j = cb * 16 + cl;
                                v = acc[rl * 16 + cl] * B[i] * std::exp2(std::min(G_log2[i] - G_log2[j], 0.0f));
                            }
                            diag_L[rb][rl * 16 + cl] = v;
                        }
                    }
                } else {
                    float* dst = nullptr;
                    if (rb >= 3 && cb < 3) {
                        dst = a_inter[(rb - 3) * 3 + cb];
                    } else {
                        const int base_i = (rb >= 3) ? 3 : 0;
                        const int lr = rb - base_i;
                        const int lc = cb - base_i;
                        const int idx = base_i + ((lr == 1) ? 0 : ((lc == 0) ? 1 : 2));
                        dst = a_intra[idx];
                    }
                    for (int rl = 0; rl < 16; ++rl) {
                        for (int cl = 0; cl < 16; ++cl) {
                            const int i = rb * 16 + rl;
                            const int j = cb * 16 + cl;
                            const float v = acc[rl * 16 + cl] * B[i] * std::exp2(std::min(G_log2[i] - G_log2[j], 0.0f));
                            dst[rl * 16 + cl] = clamp_f16_round(v);
                        }
                    }
                }
            }
        }

        // GP tiles: qrb=0 -> cb=0..2; qrb=1 -> cb=0..5.
        for (int qrb = 0; qrb < 2; ++qrb) {
            const int max_cb = (qrb == 0) ? 3 : 6;
            for (int cb = 0; cb < max_cb; ++cb) {
                float acc[256] = {};
                for (int k16 = 0; k16 < 8; ++k16) {
                    float a_t[256], b_t[256];
                    extract_16x16(Q_f16, qrb * 16, k16 * 16, a_t);
                    extract_16x16(K_f16, cb * 16, k16 * 16, b_t);
                    wmma_tile_abT(a_t, b_t, acc);
                }
                const int gidx = (qrb == 0) ? cb : (3 + cb);
                float* gdst = GP_f32.data() + size_t(gidx) * 256;
                for (int rl = 0; rl < 16; ++rl) {
                    const int t = qrb * 16 + rl;
                    const int g_end_t = t * kR + (kR - 1);
                    for (int cl = 0; cl < 16; ++cl) {
                        const int j = cb * 16 + cl;
                        gdst[rl * 16 + cl] = (j <= g_end_t && t < L && j < n_cur)
                            ? (acc[rl * 16 + cl] * std::exp2(std::min(G_log2[g_end_t] - G_log2[j], 0.0f)))
                            : 0.0f;
                    }
                }
            }
        }

        // ----- Stage 1 Phase 2: Exact FP32 diagonal 16x16 forward substitution -----
        float diag_D[6][256];
        float d_f16[6][256];
        for (int b = 0; b < 6; ++b) {
            for (int c = 0; c < 16; ++c) {
                for (int r = 0; r < 16; ++r) {
                    float val = 0.0f;
                    if (r == c) {
                        val = 1.0f;
                    } else if (r > c) {
                        float acc = diag_L[b][r * 16 + c];
                        for (int k = c + 1; k < r; ++k) {
                            acc = std::fma(diag_L[b][r * 16 + k], diag_D[b][k * 16 + c], acc);
                        }
                        val = -acc;
                    }
                    diag_D[b][r * 16 + c] = val;
                    T_f32[size_t(bt32_tril_idx(b, b)) * 256 + size_t(r * 16 + c)] = val;
                    d_f16[b][r * 16 + c] = clamp_f16_round(val);
                }
            }
        }

        // ----- Stage 1 Phase 2b/2c: Two parallel 3x3 Schur inverses (T0 and T1) -----
        constexpr int kDIdx[6]  = {0, 0, 1, 3, 3, 4};
        constexpr int kDLIdx[6] = {1, 2, 2, 4, 5, 5};
        float x_f16[6][256];
        for (int w = 0; w < 6; ++w) {
            float acc[256] = {};
            wmma_tile_ab(a_intra[w], d_f16[kDIdx[w]], acc);
            for (int i = 0; i < 256; ++i) x_f16[w][i] = clamp_f16_round(acc[i]);
        }

        float m20[256], m53[256];
        float t0_f16[3][3][256] = {};
        float t1_f16[3][3][256] = {};
        for (int i = 0; i < 3; ++i) {
            std::memcpy(t0_f16[i][i], d_f16[i], sizeof(d_f16[i]));
            std::memcpy(t1_f16[i][i], d_f16[3 + i], sizeof(d_f16[3 + i]));
        }

        for (int w = 0; w < 6; ++w) {
            float acc[256] = {};
            wmma_tile_ab(d_f16[kDLIdx[w]], x_f16[w], acc);
            for (int i = 0; i < 256; ++i) acc[i] = -acc[i];
            if (w == 0) {
                std::memcpy(&T_f32[size_t(bt32_tril_idx(1, 0)) * 256], acc, sizeof(acc));
                for (int i = 0; i < 256; ++i) t0_f16[1][0][i] = clamp_f16_round(acc[i]);
            } else if (w == 1) {
                std::memcpy(m20, acc, sizeof(acc));
            } else if (w == 2) {
                std::memcpy(&T_f32[size_t(bt32_tril_idx(2, 1)) * 256], acc, sizeof(acc));
                for (int i = 0; i < 256; ++i) t0_f16[2][1][i] = clamp_f16_round(acc[i]);
            } else if (w == 3) {
                std::memcpy(&T_f32[size_t(bt32_tril_idx(4, 3)) * 256], acc, sizeof(acc));
                for (int i = 0; i < 256; ++i) t1_f16[1][0][i] = clamp_f16_round(acc[i]);
            } else if (w == 4) {
                std::memcpy(m53, acc, sizeof(acc));
            } else {
                std::memcpy(&T_f32[size_t(bt32_tril_idx(5, 4)) * 256], acc, sizeof(acc));
                for (int i = 0; i < 256; ++i) t1_f16[2][1][i] = clamp_f16_round(acc[i]);
            }
        }
        {
            float prod0[256] = {}, prod1[256] = {};
            wmma_tile_ab(t0_f16[2][1], x_f16[0], prod0);
            wmma_tile_ab(t1_f16[2][1], x_f16[3], prod1);
            for (int i = 0; i < 256; ++i) {
                const float v0 = m20[i] - prod0[i];
                const float v1 = m53[i] - prod1[i];
                T_f32[size_t(bt32_tril_idx(2, 0)) * 256 + i] = v0;
                T_f32[size_t(bt32_tril_idx(5, 3)) * 256 + i] = v1;
                t0_f16[2][0][i] = clamp_f16_round(v0);
                t1_f16[2][0][i] = clamp_f16_round(v1);
            }
        }

        // ----- Stage 1 Phase 3: Y = A_10 * T_0, T_10 = -T_1 * Y -> FP32 T_f32 -----
        float y_f16[9][256];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                float acc[256] = {};
                for (int k = c; k < 3; ++k) {
                    wmma_tile_ab(a_inter[r * 3 + k], t0_f16[k][c], acc);
                }
                for (int i = 0; i < 256; ++i) y_f16[r * 3 + c][i] = clamp_f16_round(acc[i]);
            }
        }
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                float acc[256] = {};
                for (int k = 0; k <= r; ++k) {
                    wmma_tile_ab(t1_f16[r][k], y_f16[k * 3 + c], acc);
                }
                float* dst = &T_f32[size_t(bt32_tril_idx(3 + r, c)) * 256];
                for (int i = 0; i < 256; ++i) dst[i] = -acc[i];
            }
        }

        // ----- Stage 2+3: Process each 16-row DV tile identically to GPU CTAs -----
        for (int dvt = 0; dvt < 4; ++dvt) {
            const int dv0 = dvt * 16;

            // Step 0: power-of-2 overflow guard on S[dv0..dv0+15][0..127]
            float smax = 0.0f;
            for (int d = 0; d < 16; ++d) {
                for (int k = 0; k < kDk; ++k) {
                    smax = std::max(smax, std::fabs(S[size_t(dv0 + d) * kDk + k]));
                }
            }
            const int se = pow2_scale_exp(smax);
            const float s_inv = std::ldexp(1.0f, -se);
            const float s_fwd = std::ldexp(1.0f, se);

            std::vector<float> S_f16(16 * kDk, 0.0f);
            for (int d = 0; d < 16; ++d) {
                for (int k = 0; k < kDk; ++k) {
                    S_f16[size_t(d) * kDk + k] = clamp_f16_round(S[size_t(dv0 + d) * kDk + k] * s_inv);
                }
            }

            // Step 1: Y = K S_0^T (96x16), QS = Q S_0^T (32x16)
            std::vector<float> E_f32(size_t(kBt32N) * 16, 0.0f);
            std::vector<float> QS_f32(size_t(kBt32C) * 16, 0.0f);
            for (int jt = 0; jt < 6; ++jt) {
                float acc[256] = {};
                for (int k16 = 0; k16 < 8; ++k16) {
                    float a_t[256], b_t[256];
                    extract_16x16(K_f16, jt * 16, k16 * 16, a_t);
                    extract_16x16(S_f16, 0, k16 * 16, b_t);
                    wmma_tile_abT(a_t, b_t, acc);
                }
                for (int i = 0; i < 256; ++i) E_f32[size_t(jt) * 256 + i] = acc[i] * s_fwd;
            }
            for (int qt = 0; qt < 2; ++qt) {
                float acc[256] = {};
                for (int k16 = 0; k16 < 8; ++k16) {
                    float a_t[256], b_t[256];
                    extract_16x16(Q_f16, qt * 16, k16 * 16, a_t);
                    extract_16x16(S_f16, 0, k16 * 16, b_t);
                    wmma_tile_abT(a_t, b_t, acc);
                }
                for (int i = 0; i < 256; ++i) QS_f32[size_t(qt) * 256 + i] = acc[i] * s_fwd;
            }

            // E = beta * V - bg * Y in FP32 + overflow guard
            float rmax = 0.0f;
            for (int j = 0; j < n_tiles * 16; ++j) {
                const int tok = j / kR;
                const int u   = j - tok * kR;
                for (int d = 0; d < 16; ++d) {
                    const float vval = (tok < L)
                        ? v_raw[(size_t(m0 + tok) * kR + u) * kDv + dv0 + d]
                        : 0.0f;
                    const float e_val = std::fma(-bg[j], E_f32[size_t(j) * 16 + d], B[j] * vval);
                    E_f32[size_t(j) * 16 + d] = e_val;
                    rmax = std::max(rmax, std::fabs(e_val));
                }
            }
            const int re = pow2_scale_exp(rmax);
            const float r_inv = std::ldexp(1.0f, -re);
            const float r_fwd = std::ldexp(1.0f, re);

            std::vector<float> E_f16(size_t(n_tiles) * 256, 0.0f);
            for (size_t i = 0; i < E_f16.size(); ++i) E_f16[i] = clamp_f16_round(E_f32[i] * r_inv);

            // Step 2: Delta = T * E (FP32 T converted to FP16 at WMMA tile input)
            std::vector<float> D_f32(size_t(n_tiles) * 256, 0.0f);
            float dmax = 0.0f;
            for (int rb = 0; rb < n_tiles; ++rb) {
                float acc[256] = {};
                for (int kt = 0; kt <= rb; ++kt) {
                    float t_h[256];
                    const float* t_src = &T_f32[size_t(bt32_tril_idx(rb, kt)) * 256];
                    for (int i = 0; i < 256; ++i) t_h[i] = clamp_f16_round(t_src[i]);
                    wmma_tile_ab(t_h, &E_f16[size_t(kt) * 256], acc);
                }
                for (int i = 0; i < 256; ++i) {
                    const float val = acc[i] * r_fwd;
                    D_f32[size_t(rb) * 256 + i] = val;
                    dmax = std::max(dmax, std::fabs(val));
                }
            }
            const int de = pow2_scale_exp(dmax);
            const float d_inv = std::ldexp(1.0f, -de);
            const float d_fwd = std::ldexp(1.0f, de);

            std::vector<float> D_f16(size_t(n_tiles) * 256, 0.0f);
            std::vector<float> D_dec_T_f16(size_t(n_tiles) * 256, 0.0f);  // [kt][16_dv][16_j]
            for (int kt = 0; kt < n_tiles; ++kt) {
                for (int j_in = 0; j_in < 16; ++j_in) {
                    const int j = kt * 16 + j_in;
                    for (int d = 0; d < 16; ++d) {
                        const float dv_sc = D_f32[size_t(j) * 16 + d] * d_inv;
                        D_f16[size_t(j) * 16 + d] = clamp_f16_round(dv_sc);
                        D_dec_T_f16[size_t(kt) * 256 + size_t(d) * 16 + j_in] = clamp_f16_round(dv_sc * c_end[j]);
                    }
                }
            }

            // Step 3a: O = diag(e^G) QS + d_fwd * (GP * Delta)
            for (int qrb = 0; qrb < 2; ++qrb) {
                if (qrb == 1 && L <= 16) continue;
                const int gp_base = (qrb == 0) ? 0 : 3;
                const int k_cnt   = (qrb == 0) ? 3 : n_tiles;
                float oc[256] = {};
                for (int kt = 0; kt < k_cnt; ++kt) {
                    float gp_h[256];
                    const float* gp_src = &GP_f32[size_t(gp_base + kt) * 256];
                    for (int i = 0; i < 256; ++i) gp_h[i] = clamp_f16_round(gp_src[i]);
                    wmma_tile_ab(gp_h, &D_f16[size_t(kt) * 256], oc);
                }
                for (int rl = 0; rl < 16; ++rl) {
                    const int t = qrb * 16 + rl;
                    if (t >= L) continue;
                    for (int d = 0; d < 16; ++d) {
                        O_out[size_t(m0 + t) * kDv + dv0 + d] =
                            std::fma(egp[t], QS_f32[size_t(t) * 16 + d], oc[rl * 16 + d] * d_fwd);
                    }
                }
            }

            // Step 3b: S <- ge * S + d_fwd * (Delta_dec^T * K)
            for (int dk_blk = 0; dk_blk < 8; ++dk_blk) {
                float dS[256] = {};
                for (int kt = 0; kt < n_tiles; ++kt) {
                    float kt_h[256];  // [16_dk][16_j]
                    for (int d = 0; d < 16; ++d) {
                        for (int j_in = 0; j_in < 16; ++j_in) {
                            kt_h[d * 16 + j_in] = K_f16[size_t(kt * 16 + j_in) * kDk + size_t(dk_blk * 16 + d)];
                        }
                    }
                    wmma_tile_abT(&D_dec_T_f16[size_t(kt) * 256], kt_h, dS);
                }
                for (int d = 0; d < 16; ++d) {
                    for (int k = 0; k < 16; ++k) {
                        float& cell = S[size_t(dv0 + d) * kDk + size_t(dk_blk * 16 + k)];
                        cell = std::fma(dS[d * 16 + k], d_fwd, cell * ge);
                    }
                }
            }
        }
    }
    std::copy(S.begin(), S.end(), S_out);
}

struct ParityResult {
    std::string name;
    int         L;
    double      o_rel_err;
    double      s_rel_err;
    int         nan_inf_count;
    bool        pass;
};

ParityResult run_case(
    const std::string& name,
    int                L,
    uint32_t           seed,
    float              v_scale,
    float              s0_scale,
    float              g_min,
    float              g_max,
    float              beta_min,
    float              beta_max,
    double             max_o_rel_tol)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ug(g_min, g_max);
    std::uniform_real_distribution<float> ub(beta_min, beta_max);

    std::vector<float> q_raw(static_cast<size_t>(L) * kDk);
    std::vector<float> k_raw(static_cast<size_t>(L) * kR * kDk);
    std::vector<float> v_raw(static_cast<size_t>(L) * kR * kDv);
    std::vector<float> g_raw(static_cast<size_t>(L));
    std::vector<float> beta_raw(static_cast<size_t>(L) * kR);
    std::vector<float> S0_f32(static_cast<size_t>(kDv) * kDk);

    for (auto& x : q_raw) x = nd(rng);
    for (auto& x : k_raw) x = nd(rng);
    for (auto& x : v_raw) x = nd(rng) * v_scale;
    for (auto& x : g_raw) x = ug(rng);
    for (auto& x : beta_raw) x = ub(rng);
    for (auto& x : S0_f32) x = nd(rng) * s0_scale;

    // FP64 golden reference (with exact FP64 L2-normalization of Q & K).
    std::vector<double> q_ref(static_cast<size_t>(L) * kDk);
    std::vector<double> k_ref(static_cast<size_t>(L) * kR * kDk);
    std::vector<double> v_ref(static_cast<size_t>(L) * kR * kDv);
    std::vector<double> g_ref(static_cast<size_t>(L));
    std::vector<double> b_ref(static_cast<size_t>(L) * kR);
    std::vector<double> S0_ref(static_cast<size_t>(kDv) * kDk);

    for (int t = 0; t < L; ++t) {
        double sq = 0.0;
        for (int d = 0; d < kDk; ++d) {
            const double val = double(q_raw[size_t(t) * kDk + d]);
            sq = std::fma(val, val, sq);
        }
        const double inv = (1.0 / std::sqrt(sq + double(kNormEps))) * double(kInvSqrtDk);
        for (int d = 0; d < kDk; ++d) q_ref[size_t(t) * kDk + d] = double(q_raw[size_t(t) * kDk + d]) * inv;
    }
    for (int j = 0; j < L * kR; ++j) {
        double sq = 0.0;
        for (int d = 0; d < kDk; ++d) {
            const double val = double(k_raw[size_t(j) * kDk + d]);
            sq = std::fma(val, val, sq);
        }
        const double inv = 1.0 / std::sqrt(sq + double(kNormEps));
        for (int d = 0; d < kDk; ++d) k_ref[size_t(j) * kDk + d] = double(k_raw[size_t(j) * kDk + d]) * inv;
    }
    for (size_t i = 0; i < v_raw.size(); ++i) v_ref[i] = double(v_raw[i]);
    for (size_t i = 0; i < g_raw.size(); ++i) g_ref[i] = double(std::min(g_raw[i], 0.0f));
    for (size_t i = 0; i < beta_raw.size(); ++i) b_ref[i] = double(beta_raw[i]);
    for (size_t i = 0; i < S0_f32.size(); ++i) S0_ref[i] = double(S0_f32[i]);

    std::vector<double> O_ref(size_t(L) * kDv, 0.0);
    std::vector<double> S_ref(size_t(kDv) * kDk, 0.0);
    gdp_h3_sequential_fp64_ref<double>(
        q_ref.data(), k_ref.data(), v_ref.data(), g_ref.data(), b_ref.data(),
        S0_ref.data(), O_ref.data(), S_ref.data(), L, kDk, kDv, kR);

    std::vector<float> O_got(size_t(L) * kDv, 0.0f);
    std::vector<float> S_got(size_t(kDv) * kDk, 0.0f);
    run_bt32_wmma_cpu_model(
        q_raw.data(), k_raw.data(), v_raw.data(), g_raw.data(), beta_raw.data(),
        S0_f32.data(), O_got.data(), S_got.data(), L);

    int nan_inf = 0;
    double o_diff2 = 0.0, o_ref2 = 0.0;
    for (size_t i = 0; i < O_got.size(); ++i) {
        if (!std::isfinite(O_got[i])) ++nan_inf;
        const double d = double(O_got[i]) - O_ref[i];
        o_diff2 += d * d;
        o_ref2  += O_ref[i] * O_ref[i];
    }
    double s_diff2 = 0.0, s_ref2 = 0.0;
    for (size_t i = 0; i < S_got.size(); ++i) {
        if (!std::isfinite(S_got[i])) ++nan_inf;
        const double d = double(S_got[i]) - S_ref[i];
        s_diff2 += d * d;
        s_ref2  += S_ref[i] * S_ref[i];
    }
    const double o_rel = std::sqrt(o_diff2) / (std::sqrt(o_ref2) + 1e-12);
    const double s_rel = std::sqrt(s_diff2) / (std::sqrt(s_ref2) + 1e-12);
    const bool pass = (nan_inf == 0) && (o_rel <= max_o_rel_tol) && (s_rel <= max_o_rel_tol);
    return {name, L, o_rel, s_rel, nan_inf, pass};
}

bool test_swizzle_and_layout() {
    // Verify BK=64 XOR swizzle is an exact bijection on [0..127] x [0..63] and preserves 8-half alignment.
    std::vector<int> seen(128 * 64, 0);
    for (int r = 0; r < 128; ++r) {
        for (int c = 0; c < 64; ++c) {
            const int idx = bt32_swz64(r, c);
            if (idx < 0 || idx >= 128 * 64) return false;
            if (++seen[size_t(idx)] != 1) return false;
            if ((c & 7) == 0 && (idx & 7) != 0) return false;  // uint4 16-byte alignment preserved
        }
    }
    // Verify triangular index bijection on 0 <= c <= r < 6 -> 0..20.
    int expected = 0;
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c <= r; ++c) {
            if (bt32_tril_idx(r, c) != expected++) return false;
        }
    }
    return expected == kBt32TrilTiles;
}

}  // namespace

int main() {
    if (!test_swizzle_and_layout()) {
        std::fprintf(stderr, "FAIL: BK=64 swizzle / triangular tile bijection check failed!\n");
        return 1;
    }

    const std::vector<ParityResult> results = {
        run_case("L=4096_standard_prefill",      4096, 1001u,     1.0f,     1.0f,  -0.30f, -0.002f, 0.05f, 0.85f, 1e-3),
        run_case("L=4112_M_mod_32_eq_16_tail",   4112, 2002u,     1.0f,     1.0f,  -0.25f, -0.003f, 0.10f, 0.80f, 1e-3),
        run_case("L=48_short_32_plus_16_tail",     48, 3003u,     1.0f,     1.0f,  -0.20f, -0.005f, 0.10f, 0.90f, 1e-3),
        run_case("L=4096_large_values_overflow", 4096, 4004u, 15000.0f, 50000.0f,  -0.20f, -0.005f, 0.10f, 0.85f, 1e-3),
        run_case("L=4096_hard_forget_gates",     4096, 5005u,     2.0f,     2.0f, -20.00f, -0.001f, 0.05f, 0.95f, 1e-3),
        run_case("L=4096_slow_decay_high_beta",  4096, 6006u,     1.0f,     1.0f,  -0.003f, -0.0001f, 0.70f, 0.98f, 1e-3),
    };

    double max_o_rel = 0.0;
    double max_s_rel = 0.0;
    int total_nan_inf = 0;
    bool all_pass = true;

    std::printf("%-30s | %5s | %12s | %12s | %7s | %s\n",
                "Test Case", "L", "O_rel_err", "S_rel_err", "NaN/Inf", "Status");
    std::printf("---------------------------------------------------------------------------------------\n");
    for (const auto& r : results) {
        max_o_rel = std::max(max_o_rel, r.o_rel_err);
        max_s_rel = std::max(max_s_rel, r.s_rel_err);
        total_nan_inf += r.nan_inf_count;
        all_pass = all_pass && r.pass;
        std::printf("%-30s | %5d | %12.4e | %12.4e | %7d | %s\n",
                    r.name.c_str(), r.L, r.o_rel_err, r.s_rel_err, r.nan_inf_count,
                    r.pass ? "PASS" : "FAIL");
    }
    std::printf("---------------------------------------------------------------------------------------\n");
    std::printf("SUMMARY: max_O_rel=%.4e | max_S_rel=%.4e | total_NaN_Inf=%d | %s\n",
                max_o_rel, max_s_rel, total_nan_inf, all_pass ? "ALL PASS" : "FAIL");
    return all_pass ? 0 : 1;
}
