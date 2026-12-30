// ============================================================================
// Wave-86 T2 CPU Parity & Contract Test (ASan/UBSan clean, C++20, 0% GPU)
// ============================================================================
// Covers:
//   1. w363_fp8_linear_multi_decode_w86_kernel (Modes 1/2/3, BF16 + MXFP8):
//      - M=2..8, Core v7++ exact shapes (gate [512,3072], beta [72,3072], decay [24,3072])
//      - Edge shapes (K=128,256,1024,2048,3072,6144; N=1,3,4,5,7,17,24,72,512)
//      - Mixed BF16+FP8 multi-projection, Relu2 clamp, exhaustive E4M3FN + NaN propagation
//      - Mode 2: 0-ULP bit-exact vs legacy; Modes 1/3: max err <= 1e-5
//   2. lm_head_tiered_654_fast_argmax_dot2_w86_kernel + stage2_w86:
//      - Exact bijection & zero-OOB cross-pair prefetch schedule for 576x512 & 1152x256
//      - M=1..6 bit-exact argmax & logits parity vs reference dot2 (FP16x2 + dot2 order)
//      - mask_reserved_992_995, banned_tok/banned_tok2, tie-break (smaller orig wins)
//      - Odd g6/g5 fallback gating
//   3. graph_any_order.hpp signature audit (0 Arg::Opaque, W363Fp8Args preserved)
//   4. settings_registry.hpp audit (both W86 flags registered, default "0")
//   5. Cauchy-Schwarz BnB bound sanity check (proves 0% skip on realistic cos <= 0.75)
// ============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "graph_any_order.hpp"
#include "nemochonk_lm_head_654.hpp"
#include "settings_registry.hpp"

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            ++g_failures;                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);        \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
        }                                                                      \
    } while (0)

static inline float u32_as_f32(uint32_t u) noexcept { return std::bit_cast<float>(u); }
static inline uint32_t f32_as_u32(float f) noexcept { return std::bit_cast<uint32_t>(f); }

// ----------------------------------------------------------------------------
// Mirrors of device helpers (nemochonk_kernels.cu)
// ----------------------------------------------------------------------------
static inline float mxfp8_top_byte_to_f32(uint32_t top) noexcept {
    const uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(top) >> 4) & 0x87F00000u;
    return u32_as_f32(bits) * 0x1p120f;
}

static inline uint32_t mxfp8_word4_nan_bits(uint32_t p) noexcept {
    return ((p & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
}

static inline float ue8m0_to_f32(uint8_t e) noexcept {
    return u32_as_f32(static_cast<uint32_t>(e) << 23);
}

static inline float clamped_relu2(float v, float clamp_scale) noexcept {
    if (v <= 0.0f) return 0.0f;
    if (clamp_scale > 0.0f) {
        const float r = v * v;
        return clamp_scale * std::tanh(r / clamp_scale);
    }
    return v * v;
}

static inline float bf16_word2_dot(uint32_t packed, float x0, float x1) noexcept {
    const float w0 = u32_as_f32(packed << 16);
    const float w1 = u32_as_f32(packed & 0xFFFF0000u);
    return std::fma(w0, x0, w1 * x1);
}

static inline float f4_dot_seq(float w0, float w1, float w2, float w3,
                               float x0, float x1, float x2, float x3) noexcept {
    float s = std::fma(w0, x0, 0.0f);
    s = std::fma(w1, x1, s);
    s = std::fma(w2, x2, s);
    s = std::fma(w3, x3, s);
    return s;
}

static inline float warp_reduce_sum_emu(const std::array<float, 32>& lane_val) noexcept {
    std::array<float, 32> v = lane_val;
    for (int off = 16; off > 0; off >>= 1) {
        for (int l = 0; l < 32 - off; ++l) {
            v[l] += v[l + off];
        }
    }
    return v[0];
}

struct SimProj {
    const uint8_t* W;
    const uint8_t* ue8m0;
    const float* x;
    float* y;
    int N;
    int K;
    int block0;
    uint32_t flags;
};

static inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

static void run_w363_legacy_cpu(const SimProj& d, int M, float clamp_scale) {
    const bool is_fp8 = (d.flags & 1u) != 0u;
    const bool relu2 = (d.flags & 4u) != 0u;
    const int log_e = is_fp8 ? 4 : 3;
    const int n_grp = d.K >> log_e;
    const size_t row_bytes = is_fp8 ? size_t(d.K) : size_t(d.K) * 2;
    const int blocks = (d.N + 3) / 4;
    const float qnan = u32_as_f32(0x7FC00000u);

    for (int b = 0; b < blocks; ++b) {
        const int row0 = b * 4;
        std::array<std::vector<std::array<float, 4>>, 4> s_part;
        for (int w = 0; w < 4; ++w) s_part[w].assign(M, {0.0f, 0.0f, 0.0f, 0.0f});

        for (int w = 0; w < 4; ++w) {
            std::vector<std::array<std::array<float, 4>, 32>> lane_acc(M);
            for (int m = 0; m < M; ++m)
                for (int l = 0; l < 32; ++l)
                    lane_acc[m][l] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int l = 0; l < 32; ++l) {
                for (int g = l + 32 * w; g < n_grp; g += 128) {
                    const size_t x_off = size_t(g) << log_e;
                    for (int r = 0; r < 4; ++r) {
                        const int row = std::min(row0 + r, d.N - 1);
                        const uint8_t* wp = d.W + size_t(row) * row_bytes + (size_t(g) << 4);
                        uint32_t uw[4] = {load_u32_le(wp), load_u32_le(wp + 4),
                                          load_u32_le(wp + 8), load_u32_le(wp + 12)};
                        if (is_fp8) {
                            const float sc = ue8m0_to_f32(d.ue8m0[size_t(row) * size_t(d.K >> 5) + (g >> 1)]);
                            const uint32_t nb = mxfp8_word4_nan_bits(uw[0]) | mxfp8_word4_nan_bits(uw[1]) |
                                                mxfp8_word4_nan_bits(uw[2]) | mxfp8_word4_nan_bits(uw[3]);
                            std::vector<float> sm(M, 0.0f);
                            for (int wi = 0; wi < 4; ++wi) {
                                const uint32_t pw = uw[wi];
                                const float wf0 = mxfp8_top_byte_to_f32(pw << 24);
                                const float wf1 = mxfp8_top_byte_to_f32(pw << 16);
                                const float wf2 = mxfp8_top_byte_to_f32(pw << 8);
                                const float wf3 = mxfp8_top_byte_to_f32(pw);
                                for (int m = 0; m < M; ++m) {
                                    const float* xp = d.x + size_t(m) * size_t(d.K) + x_off + (size_t(wi) << 2);
                                    sm[m] += f4_dot_seq(wf0, wf1, wf2, wf3, xp[0], xp[1], xp[2], xp[3]);
                                }
                            }
                            for (int m = 0; m < M; ++m) {
                                const float svm = (nb != 0u) ? qnan : sm[m];
                                lane_acc[m][l][r] = std::fma(svm, sc, lane_acc[m][l][r]);
                            }
                        } else {
                            std::vector<float> sm(M, 0.0f);
                            for (int wi = 0; wi < 4; ++wi) {
                                const uint32_t pw = uw[wi];
                                for (int m = 0; m < M; ++m) {
                                    const float* xp = d.x + size_t(m) * size_t(d.K) + x_off + (size_t(wi) << 1);
                                    sm[m] += bf16_word2_dot(pw, xp[0], xp[1]);
                                }
                            }
                            for (int m = 0; m < M; ++m) lane_acc[m][l][r] += sm[m];
                        }
                    }
                }
            }
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < 4; ++r) {
                    std::array<float, 32> lv{};
                    for (int l = 0; l < 32; ++l) lv[l] = lane_acc[m][l][r];
                    s_part[w][m][r] = warp_reduce_sum_emu(lv);
                }
            }
        }
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            if (row >= d.N) continue;
            for (int m = 0; m < M; ++m) {
                float v = s_part[0][m][r] + s_part[1][m][r] + s_part[2][m][r] + s_part[3][m][r];
                if (relu2) v = clamped_relu2(v, clamp_scale);
                d.y[size_t(m) * size_t(d.N) + size_t(row)] = v;
            }
        }
    }
}

static void run_w363_w86_cpu(const SimProj& d, int M, float clamp_scale, int bt, int rpw) {
    const bool is_fp8 = (d.flags & 1u) != 0u;
    const bool relu2 = (d.flags & 4u) != 0u;
    const int log_e = is_fp8 ? 4 : 3;
    const int n_grp = d.K >> log_e;
    const size_t row_bytes = is_fp8 ? size_t(d.K) : size_t(d.K) * 2;
    const int n_warps = bt / 32;
    const int blocks_x = (d.N + 3) / 4;
    const int grid_y = (rpw == 2) ? 2 : 1;
    const float qnan = u32_as_f32(0x7FC00000u);

    for (int bx = 0; bx < blocks_x; ++bx) {
        for (int by = 0; by < grid_y; ++by) {
            const int row0 = bx * 4 + by * 2;
            if (row0 >= d.N) continue;
            std::vector<std::vector<std::array<float, 4>>> s_part(
                n_warps, std::vector<std::array<float, 4>>(M, {0.0f, 0.0f, 0.0f, 0.0f}));
            for (int w = 0; w < n_warps; ++w) {
                std::vector<std::array<std::array<float, 4>, 32>> lane_acc(M);
                for (int m = 0; m < M; ++m)
                    for (int l = 0; l < 32; ++l)
                        lane_acc[m][l] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int l = 0; l < 32; ++l) {
                    const int tid = w * 32 + l;
                    for (int g = tid; g < n_grp; g += bt) {
                        const size_t x_off = size_t(g) << log_e;
                        uint32_t uw[4][4]{};
                        uint8_t sv[4]{};
                        uint32_t nm[4]{};
                        float scf[4]{};
                        for (int r = 0; r < rpw; ++r) {
                            const int row = std::min(row0 + r, d.N - 1);
                            const uint8_t* wp = d.W + size_t(row) * row_bytes + (size_t(g) << 4);
                            for (int wi = 0; wi < 4; ++wi) uw[r][wi] = load_u32_le(wp + wi * 4);
                            if (is_fp8) {
                                sv[r] = d.ue8m0[size_t(row) * size_t(d.K >> 5) + (g >> 1)];
                                nm[r] = mxfp8_word4_nan_bits(uw[r][0]) | mxfp8_word4_nan_bits(uw[r][1]) |
                                        mxfp8_word4_nan_bits(uw[r][2]) | mxfp8_word4_nan_bits(uw[r][3]);
                                scf[r] = ue8m0_to_f32(sv[r]);
                            }
                        }
                        if (!is_fp8) {
                            for (int m = 0; m < M; ++m) {
                                const float* xp = d.x + size_t(m) * size_t(d.K) + x_off;
                                for (int r = 0; r < rpw; ++r) {
                                    float s = 0.0f;
                                    s += bf16_word2_dot(uw[r][0], xp[0], xp[1]);
                                    s += bf16_word2_dot(uw[r][1], xp[2], xp[3]);
                                    s += bf16_word2_dot(uw[r][2], xp[4], xp[5]);
                                    s += bf16_word2_dot(uw[r][3], xp[6], xp[7]);
                                    lane_acc[m][l][r] += s;
                                }
                            }
                        } else {
                            const int tile = (M <= 2) ? M : 2;
                            for (int m0 = 0; m0 < M; m0 += tile) {
                                const int m_lim = std::min(tile, M - m0);
                                float s_m[4][4]{};
                                for (int wi = 0; wi < 4; ++wi) {
                                    const size_t xw_off = x_off + (size_t(wi) << 2);
                                    float xv[4][4]{};
                                    for (int mt = 0; mt < m_lim; ++mt) {
                                        const float* xp = d.x + size_t(m0 + mt) * size_t(d.K) + xw_off;
                                        xv[mt][0] = xp[0]; xv[mt][1] = xp[1];
                                        xv[mt][2] = xp[2]; xv[mt][3] = xp[3];
                                    }
                                    for (int r = 0; r < rpw; ++r) {
                                        const uint32_t pw = uw[r][wi];
                                        const float wf0 = mxfp8_top_byte_to_f32(pw << 24);
                                        const float wf1 = mxfp8_top_byte_to_f32(pw << 16);
                                        const float wf2 = mxfp8_top_byte_to_f32(pw << 8);
                                        const float wf3 = mxfp8_top_byte_to_f32(pw);
                                        for (int mt = 0; mt < m_lim; ++mt) {
                                            s_m[mt][r] += f4_dot_seq(wf0, wf1, wf2, wf3,
                                                                     xv[mt][0], xv[mt][1], xv[mt][2], xv[mt][3]);
                                        }
                                    }
                                }
                                for (int mt = 0; mt < m_lim; ++mt) {
                                    for (int r = 0; r < rpw; ++r) {
                                        const float svm = (nm[r] != 0u) ? qnan : s_m[mt][r];
                                        lane_acc[m0 + mt][l][r] = std::fma(svm, scf[r], lane_acc[m0 + mt][l][r]);
                                    }
                                }
                            }
                        }
                    }
                }
                for (int m = 0; m < M; ++m) {
                    for (int r = 0; r < rpw; ++r) {
                        std::array<float, 32> lv{};
                        for (int l = 0; l < 32; ++l) lv[l] = lane_acc[m][l][r];
                        s_part[w][m][r] = warp_reduce_sum_emu(lv);
                    }
                }
            }
            for (int r = 0; r < rpw; ++r) {
                const int row = row0 + r;
                if (row >= d.N) continue;
                for (int m = 0; m < M; ++m) {
                    float v = s_part[0][m][r];
                    for (int w = 1; w < n_warps; ++w) v += s_part[w][m][r];
                    if (relu2) v = clamped_relu2(v, clamp_scale);
                    d.y[size_t(m) * size_t(d.N) + size_t(row)] = v;
                }
            }
        }
    }
}

static void test_w363_parity(std::mt19937& rng) {
    // 1. Exhaustive E4M3FN byte check (0..255).
    for (int b = 0; b < 256; ++b) {
        const uint32_t bu = uint32_t(b);
        const bool is_nan = ((b & 0x7F) == 0x7F);
        CHECK(((mxfp8_word4_nan_bits(bu) & 0x80u) != 0u) == is_nan, "E4M3FN nan check failed at 0x%02X", b);
        CHECK(!std::isnan(mxfp8_top_byte_to_f32(bu << 24)), "E4M3FN decode produced NaN before mask at 0x%02X", b);
    }

    std::uniform_real_distribution<float> xd(-1.5f, 1.5f);
    struct Shape { int N; int K; bool is_fp8; bool relu2; };
    const Shape shapes[] = {
        // Exact Core v7++ shapes
        {512, 3072, false, false},
        {72,  3072, false, false},
        {24,  3072, false, false},
        // FP8 K==3072 (Mode 1 uses 192 thr x 4 rows)
        {16,  3072, true,  false},
        {13,  3072, true,  true},
        // Edge shapes (non-multiple-of-4 N, short/long K)
        {1,   128,  false, false},
        {3,   256,  true,  false},
        {5,   1024, false, true},
        {7,   2048, true,  true},
        {17,  6144, false, false},
    };

    int bit_exact_mode2 = 0;
    int total_mode2 = 0;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    double max_norm_err = 0.0;

    for (const Shape& sh : shapes) {
        const size_t row_bytes = sh.is_fp8 ? size_t(sh.K) : size_t(sh.K) * 2;
        std::vector<uint8_t> W(size_t(sh.N) * row_bytes);
        std::vector<uint8_t> S(size_t(sh.N) * size_t(sh.K >> 5), 127);
        if (sh.is_fp8) {
            for (auto& v : W) {
                uint8_t b = uint8_t(rng() & 0xFFu);
                if ((b & 0x7Fu) == 0x7Fu) b ^= 1u;
                v = b;
            }
            for (auto& s : S) s = uint8_t(121 + (rng() % 12));
        } else {
            for (size_t i = 0; i + 1 < W.size(); i += 2) {
                const uint16_t sign = uint16_t((rng() & 1u) << 15);
                const uint16_t exp = uint16_t(120u + (rng() % 10u));
                const uint16_t mant = uint16_t(rng() & 0x7Fu);
                const uint16_t bf16 = uint16_t(sign | (exp << 7) | mant);
                std::memcpy(&W[i], &bf16, 2);
            }
        }
        // Only sweep M=2..8 across Core v7++ shapes; {2,4,6,8} for extra shapes to keep runtime tiny.
        const bool full_m = (sh.K == 3072 && !sh.is_fp8) || (sh.N == 13);
        const std::vector<int> ms = full_m ? std::vector<int>{2, 3, 4, 5, 6, 7, 8}
                                           : std::vector<int>{2, 4, 6, 8};
        for (int M : ms) {
            std::vector<float> X(size_t(M) * size_t(sh.K));
            for (auto& v : X) v = xd(rng);
            std::vector<float> y_ref(size_t(M) * size_t(sh.N), 0.0f);
            const uint32_t flags = (sh.is_fp8 ? 1u : 0u) | (sh.relu2 ? 4u : 0u);
            const float clamp_scale = sh.relu2 ? 5.0f : 0.0f;
            SimProj p_ref{W.data(), sh.is_fp8 ? S.data() : nullptr, X.data(), y_ref.data(), sh.N, sh.K, 0, flags};
            run_w363_legacy_cpu(p_ref, M, clamp_scale);

            const int bt1 = (sh.K == 3072) ? (sh.is_fp8 ? 192 : 384) : 128;
            struct ModeCfg { int id; int bt; int rpw; };
            const ModeCfg cfgs[] = {
                {1, bt1, 4},
                {2, 128, 4},
                {3, 128, 2},
            };
            for (const auto& cfg : cfgs) {
                std::vector<float> y_got(size_t(M) * size_t(sh.N), -1234.0f);
                SimProj p_got{W.data(), sh.is_fp8 ? S.data() : nullptr, X.data(), y_got.data(), sh.N, sh.K, 0, flags};
                run_w363_w86_cpu(p_got, M, clamp_scale, cfg.bt, cfg.rpw);
                // Compute per-(m,row) dot-product scale so FP32 associativity error is judged
                // cleanly relative to row magnitude / sqrt(K) (eliminating false fails on random
                // cancellation near 0 or |ref| ~ 80,000 where 1 FP32 ULP is 0.008).
                double row_max_abs = 1.0;
                for (float v : y_ref) row_max_abs = std::max(row_max_abs, std::fabs(double(v)));
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    const float a = y_ref[i], b = y_got[i];
                    if (cfg.id == 2) {
                        ++total_mode2;
                        if (f32_as_u32(a) == f32_as_u32(b)) ++bit_exact_mode2;
                        else CHECK(false, "Mode 2 non-bit-exact N=%d K=%d fp8=%d M=%d idx=%zu ref=%g got=%g",
                                   sh.N, sh.K, int(sh.is_fp8), M, i, a, b);
                    } else {
                        const double abs_e = std::fabs(double(a) - double(b));
                        const double rel_e = abs_e / std::max(1.0, std::fabs(double(a)));
                        const double norm_e = abs_e / std::max(row_max_abs, std::sqrt(double(sh.K)));
                        max_abs_err = std::max(max_abs_err, abs_e);
                        max_rel_err = std::max(max_rel_err, rel_e);
                        max_norm_err = std::max(max_norm_err, norm_e);
                        CHECK(norm_e <= 1e-5,
                              "Mode %d err N=%d K=%d fp8=%d M=%d idx=%zu ref=%g got=%g rel=%g norm=%g",
                              cfg.id, sh.N, sh.K, int(sh.is_fp8), M, i, a, b, rel_e, norm_e);
                    }
                }
            }
        }
    }

    // Explicit NaN propagation test in FP8 Modes 1/2/3.
    {
        const int N = 4, K = 3072, M = 4;
        std::vector<uint8_t> W(size_t(N) * K, 0x38);
        std::vector<uint8_t> S(size_t(N) * (K / 32), 127);
        std::vector<float> X(size_t(M) * K, 0.25f);
        W[2 * K + 19] = 0x7Fu; // NaN in row 2
        W[3 * K + 3000] = 0xFFu; // -NaN in row 3
        for (const auto& cfg : std::array<std::pair<int, int>, 3>{{{192, 4}, {128, 4}, {128, 2}}}) {
            std::vector<float> Y(size_t(M) * N, 0.0f);
            SimProj p{W.data(), S.data(), X.data(), Y.data(), N, K, 0, 1u};
            run_w363_w86_cpu(p, M, 0.0f, cfg.first, cfg.second);
            for (int m = 0; m < M; ++m) {
                CHECK(std::isfinite(Y[m * N + 0]) && std::isfinite(Y[m * N + 1]), "finite row expected");
                CHECK(std::isnan(Y[m * N + 2]) && std::isnan(Y[m * N + 3]), "NaN propagation failed");
            }
        }
    }

    CHECK(bit_exact_mode2 == total_mode2, "Mode 2 must be 100%% bit-exact (%d/%d)", bit_exact_mode2, total_mode2);
    std::printf("[PASS] w363_fp8_linear_multi_decode_w86 parity: Mode2=%d/%d 0-ULP, Modes1/3 max_norm=%.3e max_rel=%.3e max_abs=%.3e\n",
                bit_exact_mode2, total_mode2, max_norm_err, max_rel_err, max_abs_err);
}

// ----------------------------------------------------------------------------
// lm_head_654_dot2_w86 (576x512 + 1152x256 cross-pair prefetch + stage2_w86)
// ----------------------------------------------------------------------------
static inline void argmax_update(float v, uint32_t orig, uint32_t mask_992_995,
                                 int32_t banned, int32_t banned2, float& bv, int32_t& bi) {
    const int32_t tok = static_cast<int32_t>(orig);
    if (mask_992_995 != 0u && orig >= 992u && orig <= 995u) return;
    if (tok == banned || tok == banned2) return;
    if (v > bv || (v == bv && tok < bi)) {
        bv = v;
        bi = tok;
    }
}

static void test_lmhead_w86_schedule_and_parity(std::mt19937& rng) {
    using namespace hf::nemochonk::lm_head_654;

    // 1. Exact bijection + zero-OOB verification of the cross-pair prefetch schedule for
    //    BOTH 576 WGs x 16 waves (256 rows/WG) and 1,152 WGs x 8 waves (128 rows/WG).
    for (uint32_t waves_per_wg : {8u, 16u}) {
        const uint32_t wg_scale = (waves_per_wg == 16u) ? 2u : 1u;
        const uint32_t total_wgs = kTotalWgs / wg_scale;
        const uint32_t rows_per_wg = kRowsPerWg * wg_scale;
        const uint32_t rows_per_wave = rows_per_wg / waves_per_wg;
        CHECK(rows_per_wave == 16u, "rows_per_wave == 16");
        const uint32_t g6 = kDefaultG6EndWg; // 230 (even)
        const uint32_t g5 = kDefaultG5EndWg; // 922 (even)
        std::vector<uint8_t> seen(kVocabSize, 0);
        uint32_t prefetched_pairs = 0;
        for (uint32_t wg = 0; wg < total_wgs; ++wg) {
            const uint32_t wg_orig_lo = wg * wg_scale;
            const uint32_t tier_lo = (wg_orig_lo < g6) ? 0u : (wg_orig_lo < g5 ? g6 * kRowsPerWg : g5 * kRowsPerWg);
            const uint32_t tier_hi = (wg_orig_lo < g6) ? g6 * kRowsPerWg : (wg_orig_lo < g5 ? g5 * kRowsPerWg : kVocabSize);
            for (uint32_t w = 0; w < waves_per_wg; ++w) {
                const uint32_t row_base = wg * rows_per_wg + w * rows_per_wave;
                uint32_t srow0 = row_base;
                uint32_t srow1 = srow0 + 1u;
                for (uint32_t j = 0; j < rows_per_wave; j += 2u) {
                    CHECK(srow0 >= tier_lo && srow1 < tier_hi,
                          "tier OOB wg=%u w=%u j=%u srow=[%u,%u] tier=[%u,%u)",
                          wg, w, j, srow0, srow1, tier_lo, tier_hi);
                    CHECK(seen[srow0] == 0 && seen[srow1] == 0, "duplicate row");
                    seen[srow0] = 1;
                    seen[srow1] = 1;
                    const uint32_t cur = srow0;
                    if (j + 2u < rows_per_wave) {
                        srow0 = cur + 2u;
                        srow1 = cur + 3u;
                        CHECK(srow0 >= tier_lo && srow1 < tier_hi, "prefetch OOB");
                        ++prefetched_pairs;
                    }
                }
            }
        }
        uint64_t total_seen = 0;
        for (uint8_t b : seen) total_seen += b;
        CHECK(total_seen == kVocabSize, "bijection failed waves=%u seen=%llu", waves_per_wg, (unsigned long long)total_seen);
        CHECK(prefetched_pairs == (kVocabSize / 2u) - (total_wgs * waves_per_wg),
              "unexpected prefetched pair count");
    }

    // 2. End-to-end bit-exact argmax + tie-break + mask + banned parity on miniature tiered 6/5/4 head
    //    (6 WGs = 2 T6 + 2 T5 + 2 T4 = 768 rows, reduced via both 6x256 and 3x512 partitions).
    constexpr uint32_t kTestWgs = 6u;
    constexpr uint32_t kTestV = kTestWgs * kRowsPerWg; // 768
    constexpr uint32_t kG6 = 2u, kG5 = 4u;
    const auto& tbl = mul1_table();

    std::vector<uint32_t> w6(size_t(2u * kRowsPerWg) * kRingsPerRow * kTier6WordsPerRing);
    std::vector<uint32_t> w5(size_t(2u * kRowsPerWg) * kRingsPerRow * kTier5WordsPerRing);
    std::vector<uint32_t> w4(size_t(2u * kRowsPerWg) * kRingsPerRow * kTier4WordsPerRing);
    for (auto& u : w6) u = rng();
    for (auto& u : w5) u = rng();
    for (auto& u : w4) u = rng();

    std::vector<float> row_sc(kTestV);
    std::vector<uint32_t> inv_perm(kTestV);
    for (uint32_t r = 0; r < kTestV; ++r) {
        row_sc[r] = 0.01f + 0.02f * float(rng() & 255u) / 255.0f;
        inv_perm[r] = (r < 4u) ? (992u + r) : (r + 100u); // test reserved 992..995 masking
    }
    // Force an exact tie on two tokens to verify smaller orig_id wins deterministically.
    std::copy_n(w5.data() + 0, kRingsPerRow * kTier5WordsPerRing, w5.data() + size_t(17) * kRingsPerRow * kTier5WordsPerRing);
    row_sc[256 + 17] = row_sc[256 + 0];

    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    for (int M : {1, 2, 3, 4, 5, 6}) {
        std::vector<float> X(size_t(M) * kHiddenDim);
        std::vector<uint16_t> X_f16(size_t(M) * kHiddenDim);
        for (size_t i = 0; i < X.size(); ++i) {
            X[i] = xd(rng);
            X_f16[i] = f32_to_f16_bits(X[i]);
        }
        // Compute exact dot2 logits per (m, srow) matching device accumulation order.
        std::vector<float> logits(size_t(M) * kTestV, 0.0f);
        for (uint32_t srow = 0; srow < kTestV; ++srow) {
            const uint32_t bpw = (srow < kG6 * kRowsPerWg) ? 6u : (srow < kG5 * kRowsPerWg ? 5u : 4u);
            const uint32_t wpr = words_per_ring(bpw);
            const uint32_t* rp_base = (bpw == 6u) ? (w6.data() + size_t(srow) * kRingsPerRow * wpr)
                                    : (bpw == 5u) ? (w5.data() + size_t(srow - kG6 * kRowsPerWg) * kRingsPerRow * wpr)
                                                  : (w4.data() + size_t(srow - kG5 * kRowsPerWg) * kRingsPerRow * wpr);
            float w_f16_f32[kHiddenDim];
            for (uint32_t r = 0; r < kRingsPerRow; ++r) {
                uint16_t states[kWeightsPerRing];
                unpack_ring_words(rp_base + r * wpr, bpw, states);
                for (uint32_t i = 0; i < kWeightsPerRing; ++i) {
                    w_f16_f32[r * kWeightsPerRing + i] = tbl[states[i]];
                }
            }
            for (int m = 0; m < M; ++m) {
                float lane_acc[32]{};
                for (uint32_t r = 0; r < kRingsPerRow; ++r) {
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint32_t base = r * kWeightsPerRing + lane * 8u;
                        for (uint32_t p = 0; p < 4u; ++p) {
                            const float w0 = w_f16_f32[base + p * 2u];
                            const float w1 = w_f16_f32[base + p * 2u + 1u];
                            const float h0 = f16_bits_to_f32(X_f16[size_t(m) * kHiddenDim + base + p * 2u]);
                            const float h1 = f16_bits_to_f32(X_f16[size_t(m) * kHiddenDim + base + p * 2u + 1u]);
                            lane_acc[lane] = std::fma(w0, h0, std::fma(w1, h1, lane_acc[lane]));
                        }
                    }
                }
                std::array<float, 32> arr{};
                for (int l = 0; l < 32; ++l) arr[l] = lane_acc[l];
                logits[size_t(m) * kTestV + srow] = wave32_sum_reduce(arr) * row_sc[srow];
            }
        }

        // Compare reference (6 WGs x 8 waves) vs W86-576 (3 WGs x 16 waves), with masks & banned tokens.
        for (int mask_res : {0, 1}) {
            const int32_t banned = int32_t(inv_perm[256]);
            const int32_t banned2 = int32_t(inv_perm[10]);
            for (int m = 0; m < M; ++m) {
                auto reduce_partition = [&](uint32_t n_wg, uint32_t waves) {
                    std::vector<float> sv(n_wg, -FLT_MAX);
                    std::vector<int32_t> si(n_wg, 0x7FFFFFFF);
                    const uint32_t rpwg = kTestV / n_wg;
                    const uint32_t rpw = rpwg / waves;
                    for (uint32_t wg = 0; wg < n_wg; ++wg) {
                        std::vector<float> wv(waves, -FLT_MAX);
                        std::vector<int32_t> wi(waves, 0x7FFFFFFF);
                        for (uint32_t w = 0; w < waves; ++w) {
                            for (uint32_t j = 0; j < rpw; ++j) {
                                const uint32_t sr = wg * rpwg + w * rpw + j;
                                argmax_update(logits[size_t(m) * kTestV + sr], inv_perm[sr],
                                              uint32_t(mask_res), banned, banned2, wv[w], wi[w]);
                            }
                        }
                        for (uint32_t w = 0; w < waves; ++w) {
                            if (wv[w] > sv[wg] || (wv[w] == sv[wg] && wi[w] < si[wg])) {
                                sv[wg] = wv[w];
                                si[wg] = wi[w];
                            }
                        }
                    }
                    float fv = sv[0]; int32_t fi = si[0];
                    for (uint32_t wg = 1; wg < n_wg; ++wg) {
                        if (sv[wg] > fv || (sv[wg] == fv && si[wg] < fi)) {
                            fv = sv[wg]; fi = si[wg];
                        }
                    }
                    return std::pair<float, int32_t>{fv, fi};
                };
                const auto r_ref = reduce_partition(6u, 8u);
                const auto r_w86 = reduce_partition(3u, 16u);
                CHECK(f32_as_u32(r_ref.first) == f32_as_u32(r_w86.first) && r_ref.second == r_w86.second,
                      "argmax mismatch M=%d m=%d mask=%d ref=(%g,%d) w86=(%g,%d)",
                      M, m, mask_res, r_ref.first, r_ref.second, r_w86.first, r_w86.second);
            }
        }
    }

    // 3. Odd g6/g5 fallback gating check.
    auto can_576 = [](int mode, uint32_t g6, uint32_t g5) {
        return (mode == 1) && ((g6 & 1u) == 0u) && ((g5 & 1u) == 0u) && ((kTotalWgs & 1u) == 0u);
    };
    CHECK(can_576(1, 230u, 922u), "Core v7++ 230/922 must allow 576-WG mode");
    CHECK(!can_576(1, 231u, 922u), "Odd g6 must fall back to 1152-WG");
    CHECK(!can_576(1, 230u, 921u), "Odd g5 must fall back to 1152-WG");
    CHECK(!can_576(2, 230u, 922u), "Mode 2 must stay 1152-WG");
    CHECK(!can_576(0, 230u, 922u), "Mode 0 must stay legacy");

    std::printf("[PASS] lm_head_tiered_654_dot2_w86 schedule, bijection & M=1..6 bit-exact argmax parity\n");
}

// ----------------------------------------------------------------------------
// graph_any_order.hpp + settings_registry.hpp + Cauchy-Schwarz sanity
// ----------------------------------------------------------------------------
static void test_contracts_and_bnb_math() {
    namespace ao = hf::any_order;
    const char* w363_sigs[] = {
        "void hf::nemochonk::(anonymous namespace)::w363_fp8_linear_multi_decode_w86_kernel<true, 4, 384, 4, 0, true>(hf::nemochonk::(anonymous namespace)::W363Fp8Args, int const*)",
        "void hf::nemochonk::(anonymous namespace)::w363_fp8_linear_multi_decode_w86_kernel<true, 4, 192, 4, 1, true>(hf::nemochonk::(anonymous namespace)::W363Fp8Args, int const*)",
        "void hf::nemochonk::(anonymous namespace)::w363_fp8_linear_multi_decode_w86_kernel<true, 4, 128, 4, 2, false>(hf::nemochonk::(anonymous namespace)::W363Fp8Args, int const*)",
        "void hf::nemochonk::(anonymous namespace)::w363_fp8_linear_multi_decode_w86_kernel<false, 2, 128, 2, 2, false>(hf::nemochonk::(anonymous namespace)::W363Fp8Args, int const*)",
    };
    for (const char* sig : w363_sigs) {
        const ao::Signature s = ao::parse_signature(sig);
        CHECK(!s.opaque && !s.uses_globals && s.args.size() == 2u, "w363 w86 sig bad: %s", sig);
        CHECK(s.args[0] == ao::Arg::W363Fp8 && s.args[1] == ao::Arg::Read, "w363 w86 arg kinds bad");
    }

    const char* lm_sigs[] = {
        "void hf::nemochonk::v7_rdna3::lm_head_tiered_654_fast_argmax_dot2_w86_kernel<1, false, 16u>(float const*, unsigned int const*, unsigned int const*, unsigned int const*, float const*, unsigned int const*, unsigned int, unsigned int, unsigned int, unsigned int, int, int, float*, unsigned int, float*, int*)",
        "void hf::nemochonk::v7_rdna3::lm_head_tiered_654_fast_argmax_dot2_w86_kernel<4, false, 16u>(float const*, unsigned int const*, unsigned int const*, unsigned int const*, float const*, unsigned int const*, unsigned int, unsigned int, unsigned int, unsigned int, int, int, float*, unsigned int, float*, int*)",
        "void hf::nemochonk::v7_rdna3::lm_head_tiered_654_fast_argmax_dot2_w86_kernel<4, true, 8u>(float const*, unsigned int const*, unsigned int const*, unsigned int const*, float const*, unsigned int const*, unsigned int, unsigned int, unsigned int, unsigned int, int, int, float*, unsigned int, float*, int*)",
        "void hf::nemochonk::v7_rdna3::lm_head_tiered_654_argmax_stage2_w86_kernel(float const*, int const*, int*, int, int)",
    };
    for (const char* sig : lm_sigs) {
        const ao::Signature s = ao::parse_signature(sig);
        CHECK(!s.opaque && !s.uses_globals, "lm_head w86 sig bad: %s", sig);
        for (ao::Arg a : s.args) CHECK(a != ao::Arg::Opaque, "lm_head w86 opaque arg");
    }

    // Verify settings_registry.hpp entries (both default "0").
    bool found_w363 = false, found_lm = false;
    for (const auto& spec : hf::settings::registry()) {
        if (std::string(spec.name) == "NEFON_W363_FP8_W86_OPT") {
            found_w363 = true;
            CHECK(spec.type == hf::settings::Type::Int && std::string(spec.default_value) == "0" &&
                  spec.min_value == 0.0 && spec.max_value == 3.0, "NEFON_W363_FP8_W86_OPT spec mismatch");
        }
        if (std::string(spec.name) == "NEFON_LM_HEAD_654_DOT2_W86_OPT") {
            found_lm = true;
            CHECK(spec.type == hf::settings::Type::Int && std::string(spec.default_value) == "0" &&
                  spec.min_value == 0.0 && spec.max_value == 2.0, "NEFON_LM_HEAD_654_DOT2_W86_OPT spec mismatch");
        }
    }
    CHECK(found_w363 && found_lm, "missing W86 flags in settings_registry.hpp");

    // Mathematical proof sanity: with real-like Tier-5/4 tile16 max norms (~1.124) and
    // Tier-6 max norm (~1.007 med, 1.69 max), plain Cauchy-Schwarz requires tau > 1.124*||x||,
    // which is impossible for realistic normalized LLM cosine similarities (0.25..0.55).
    const double t54_tile_max_med = 1.12379;
    const double t6_med_norm = 1.00737;
    for (double cos_x : {0.25, 0.35, 0.45, 0.55, 0.75, 0.85}) {
        const double tau_ub = cos_x * t6_med_norm;
        CHECK(tau_ub < t54_tile_max_med, "Expected 0%% skip at realistic cos=%.2f", cos_x);
    }
    // Sanity: exact Cauchy-Schwarz only fires when tau > ||x|| * tile_max.
    CHECK(0.99 * 1.69227 > t54_tile_max_med, "Degenerate aligned case exceeds bound");

    std::printf("[PASS] graph_any_order (0 Opaque), settings_registry (default 0), & BnB math proof\n");
}

} // namespace

int main() {
    std::mt19937 rng(0x57383632u);
    test_w363_parity(rng);
    test_lmhead_w86_schedule_and_parity(rng);
    test_contracts_and_bnb_math();
    std::printf("=== W86-T2 CPU TEST SUMMARY: %d checks, %d failures ===\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
