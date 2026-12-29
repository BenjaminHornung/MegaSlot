// Wave-71A Track 1 CPU unit test for:
//   1. Astra Ticket #2B: Shared-x pre-rotated input WHT-128 for multi-output EXL3 (GDP 4-out)
//      (NEFON_EXL3_GDP_PREROT) vs original per-CTA WHT-128.
//   2. Astra Ticket #2C: Pre-normalized + pre-rotated routed_up RMSNorm+WHT-128
//      (NEFON_EXL3_ROUTED_UP_PRENORM) vs original per-CTA RMSNorm+WHT-128.
//
// Pure C++20, zero GPU/CUDA/HIP, pure LF.
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       nefon/tests/test_w71_exl3_prerot_cpu.cpp -o /tmp/test_w71_exl3_prerot_cpu
//       && /tmp/test_w71_exl3_prerot_cpu

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

static constexpr float kWht128Rscale = 0.08838834764831845f; // 2^(-7/2) = 1/sqrt(128)

static void fail(const char* msg, int line) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
    std::exit(1);
}

#define CHECK(cond)                                    \
    do {                                               \
        if (!(cond)) fail(#cond, __LINE__);            \
    } while (0)

// Exact IEEE-754 binary16 round-to-nearest-even conversion (matching __floats2half2_rn / __half2float).
static uint16_t f32_to_f16_rn(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x7F800000u) {
        // Inf or NaN
        const uint16_t mant = (absx > 0x7F800000u) ? 0x0200u : 0x0000u;
        return static_cast<uint16_t>(sign | 0x7C00u | mant);
    }
    if (absx >= 0x47800000u) {
        // Overflow -> +-inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (absx < 0x38800000u) {
        // Subnormal or zero in fp16
        if (absx < 0x33000000u) return static_cast<uint16_t>(sign);
        const int exp = static_cast<int>((absx >> 23) & 0xFFu) - 127;
        const uint32_t mant = (absx & 0x007FFFFFu) | 0x00800000u;
        const int shift = -1 - exp; // 13 (fp32->fp16 mantissa) + (-14 - exp) (subnormal shift), in [14, 24]
        const uint32_t rounded = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        const uint32_t inc = (rem > half || (rem == half && (rounded & 1u))) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (rounded + inc));
    }
    const uint32_t exp_h = ((absx >> 23) - 112u) << 10;
    const uint32_t mant_f = absx & 0x007FFFFFu;
    const uint32_t mant_h = mant_f >> 13;
    const uint32_t rem = mant_f & 0x1FFFu;
    const uint32_t inc = (rem > 0x1000u || (rem == 0x1000u && (mant_h & 1u))) ? 1u : 0u;
    const uint32_t combined = exp_h + mant_h + inc;
    if (combined >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | combined);
}

static float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static float flip_sign(float x, bool neg) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if (neg) u ^= 0x80000000u;
    float r = 0.0f;
    std::memcpy(&r, &u, sizeof(r));
    return r;
}

// Exact mirror of hf::wht128_warp_f32 (mcg_codebook.cuh:712-752) across 32 lanes x 4 floats.
static void wht128_warp_f32_cpu(std::array<float, 128>& blk) noexcept {
    std::array<std::array<float, 4>, 32> h{};
    for (int lane = 0; lane < 32; ++lane) {
        const float v0 = blk[(lane << 2) + 0];
        const float v1 = blk[(lane << 2) + 1];
        const float v2 = blk[(lane << 2) + 2];
        const float v3 = blk[(lane << 2) + 3];
        const float s0 = v0 + v1;
        const float d0 = v0 - v1;
        const float s1 = v2 + v3;
        const float d1 = v2 - v3;
        h[lane][0] = s0 + s1;
        h[lane][1] = d0 + d1;
        h[lane][2] = s0 - s1;
        h[lane][3] = d0 - d1;
    }
    for (int stride = 1; stride < 32; stride <<= 1) {
        std::array<std::array<float, 4>, 32> next{};
        for (int lane = 0; lane < 32; ++lane) {
            const int partner = lane ^ stride;
            const bool neg = (lane & stride) != 0;
            for (int c = 0; c < 4; ++c) {
                next[lane][c] = flip_sign(h[lane][c], neg) + h[partner][c];
            }
        }
        h = next;
    }
    for (int lane = 0; lane < 32; ++lane) {
        for (int c = 0; c < 4; ++c) {
            blk[(lane << 2) + c] = h[lane][c] * kWht128Rscale;
        }
    }
}

static size_t align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

// Mirror of exl3_gdp_prerot_mode eligibility in moe_trellis_verify_multi.cu.
static bool gdp_prerot_eligible(
    int gdp_prerot_mode, bool fused_reduce, int count, int K, int cum_blk128, int M,
    bool x_aligned, bool suh_aligned, bool has_scratch
) noexcept {
    const size_t x_rot_bytes_pre = align256(
        static_cast<size_t>(count) * static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t));
    return fused_reduce &&
           count >= 2 &&
           (K & 127) == 0 &&
           x_aligned &&
           suh_aligned &&
           has_scratch &&
           x_rot_bytes_pre <= (4ULL << 20) &&
           ((gdp_prerot_mode >= 2) ||
            (gdp_prerot_mode == 1 &&
             (cum_blk128 >= count * 16 || (M >= 2 && cum_blk128 >= count * 8))));
}

// Simulate per-CTA exl3_multi_splitk_f32_lds_kernel (PREROT_IN=false) vs
// 1-pass wht128_in_multi_f32_shared_x_kernel + PREROT_IN=true.
static void test_ticket_2b_case(
    int M, int K, int count, const std::vector<int>& out_n, int k_grid, uint32_t seed
) {
    CHECK(count >= 2 && count <= 4);
    CHECK(static_cast<int>(out_n.size()) == count);
    CHECK((K & 127) == 0);
    const int k_blocks = K >> 7;
    CHECK(k_blocks % k_grid == 0);
    const int kb_per = k_blocks / k_grid;
    const int slice_K = kb_per << 7;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist_x(-2.5f, 2.5f);
    std::uniform_real_distribution<float> dist_w(-0.15f, 0.15f);
    std::uniform_int_distribution<int> dist_sgn(0, 1);

    std::vector<float> x_f32(static_cast<size_t>(M) * K);
    for (float& v : x_f32) v = dist_x(rng);
    // Inject extreme/adversarial values to verify rounding & sign handling.
    if (M * K >= 16) {
        x_f32[0] = 1e-6f;
        x_f32[1] = -3.75f;
        x_f32[2] = 0.0f;
        x_f32[3] = -0.0f;
    }

    int cum_blk128 = 0;
    std::vector<int> blk128_off(count + 1, 0);
    std::vector<int> y_row_stride(count, 0);
    std::vector<std::vector<uint16_t>> suh(count, std::vector<uint16_t>(K));
    std::vector<std::vector<uint16_t>> svh(count);
    std::vector<std::vector<uint16_t>> W_rot(count); // [K, out_n[p]] in fp16 (simulates dequantized trellis)

    for (int p = 0; p < count; ++p) {
        blk128_off[p] = cum_blk128;
        CHECK((out_n[p] & 127) == 0);
        cum_blk128 += (out_n[p] >> 7);
        y_row_stride[p] = out_n[p] + ((p == 1) ? 16 : 0); // exercise non-default y_row_stride
        for (int k = 0; k < K; ++k) {
            suh[p][k] = f32_to_f16_rn(dist_sgn(rng) ? 1.0f : -1.0f);
        }
        // Force distinct sign vectors across matrices.
        suh[p][p] = f32_to_f16_rn(1.0f);
        suh[p][(p + 1) % count] = f32_to_f16_rn(-1.0f);
        svh[p].resize(out_n[p]);
        for (int n = 0; n < out_n[p]; ++n) {
            svh[p][n] = f32_to_f16_rn(dist_sgn(rng) ? 1.0f : -1.0f);
        }
        W_rot[p].resize(static_cast<size_t>(K) * out_n[p]);
        for (uint16_t& wv : W_rot[p]) {
            wv = f32_to_f16_rn(dist_w(rng));
        }
    }
    blk128_off[count] = cum_blk128;

    // 1) Baseline: per-CTA WHT-128 inside every (g_cta, ks) CTA.
    long long base_wht_ops = 0;
    std::vector<std::vector<float>> y_base_f32(count);
    std::vector<std::vector<uint16_t>> y_base_f16(count);
    for (int p = 0; p < count; ++p) {
        y_base_f32[p].assign(static_cast<size_t>(M) * y_row_stride[p], 0.0f);
        y_base_f16[p].assign(static_cast<size_t>(M) * y_row_stride[p], 0u);
    }

    // Store partials [k_grid, M, total_N]
    int total_N = 0;
    std::vector<int> n_off(count, 0);
    for (int p = 0; p < count; ++p) {
        n_off[p] = total_N;
        total_N += out_n[p];
    }
    std::vector<float> parts_base(static_cast<size_t>(k_grid) * M * total_N, 0.0f);

    for (int g_cta = 0; g_cta < cum_blk128; ++g_cta) {
        int p = 0;
        for (int i = 0; i < count; ++i) {
            if (g_cta >= blk128_off[i]) p = i;
        }
        const int local_cta = g_cta - blk128_off[p];
        const int col_start = local_cta << 7;
        for (int ks = 0; ks < k_grid; ++ks) {
            const int kb_start = ks * kb_per;
            std::vector<uint16_t> s_x(static_cast<size_t>(M) * slice_K, 0u);
            for (int m = 0; m < M; ++m) {
                for (int lkb = 0; lkb < kb_per; ++lkb) {
                    std::array<float, 128> blk{};
                    const int g_base = (kb_start + lkb) << 7;
                    for (int c = 0; c < 128; ++c) {
                        blk[c] = x_f32[static_cast<size_t>(m) * K + g_base + c] *
                                 f16_to_f32(suh[p][g_base + c]);
                    }
                    wht128_warp_f32_cpu(blk);
                    ++base_wht_ops;
                    const int l_base = lkb << 7;
                    for (int c = 0; c < 128; ++c) {
                        s_x[static_cast<size_t>(m) * slice_K + l_base + c] = f32_to_f16_rn(blk[c]);
                    }
                }
            }
            // GEMM slice into partials
            for (int m = 0; m < M; ++m) {
                for (int nc = 0; nc < 128; ++nc) {
                    const int n = col_start + nc;
                    float acc = 0.0f;
                    for (int lk = 0; lk < slice_K; ++lk) {
                        const int gk = (kb_start << 7) + lk;
                        const float a = f16_to_f32(W_rot[p][static_cast<size_t>(gk) * out_n[p] + n]);
                        const float b = f16_to_f32(s_x[static_cast<size_t>(m) * slice_K + lk]);
                        acc = std::fma(a, b, acc);
                    }
                    parts_base[(static_cast<size_t>(ks) * M + m) * total_N + n_off[p] + n] = acc;
                }
            }
        }
    }

    auto reduce_epilogue = [&](const std::vector<float>& parts,
                               std::vector<std::vector<float>>& yf32,
                               std::vector<std::vector<uint16_t>>& yf16) {
        const size_t ks_stride = static_cast<size_t>(M) * total_N;
        for (int p = 0; p < count; ++p) {
            const int blks = out_n[p] >> 7;
            for (int b = 0; b < blks; ++b) {
                const int local_col = b << 7;
                for (int m = 0; m < M; ++m) {
                    std::array<float, 128> blk{};
                    for (int c = 0; c < 128; ++c) {
                        const size_t base = static_cast<size_t>(m) * total_N + n_off[p] + local_col + c;
                        float v = 0.0f;
                        int k = 0;
                        for (; k + 3 < k_grid; k += 4) {
                            const float p0 = parts[(k + 0) * ks_stride + base];
                            const float p1 = parts[(k + 1) * ks_stride + base];
                            const float p2 = parts[(k + 2) * ks_stride + base];
                            const float p3 = parts[(k + 3) * ks_stride + base];
                            v += (p0 + p1) + (p2 + p3);
                        }
                        for (; k < k_grid; ++k) v += parts[k * ks_stride + base];
                        blk[c] = v;
                    }
                    wht128_warp_f32_cpu(blk);
                    for (int c = 0; c < 128; ++c) {
                        const float v = blk[c] * f16_to_f32(svh[p][local_col + c]);
                        const size_t idx = static_cast<size_t>(m) * y_row_stride[p] + local_col + c;
                        yf32[p][idx] = v;
                        yf16[p][idx] = f32_to_f16_rn(v);
                    }
                }
            }
        }
    };
    reduce_epilogue(parts_base, y_base_f32, y_base_f16);

    // 2) Pre-rotated: 1-pass wht128_in_multi_f32_shared_x_kernel (reads x_f32 ONCE,
    //    writes coalesced lane-pair uint4 layout) + PREROT_IN=true split-K.
    long long prerot_wht_ops = 0;
    const size_t proj_stride = static_cast<size_t>(M) * K;
    std::vector<uint16_t> x_rot_all(static_cast<size_t>(count) * proj_stride, 0u);
    for (int m = 0; m < M; ++m) {
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int g_base = kb << 7;
            // Read x_f32 slice ONCE into registers (simulating float4 xv per lane).
            std::array<float, 128> xreg{};
            for (int c = 0; c < 128; ++c) xreg[c] = x_f32[static_cast<size_t>(m) * K + g_base + c];
            for (int p = 0; p < count; ++p) {
                std::array<float, 128> blk{};
                for (int c = 0; c < 128; ++c) blk[c] = xreg[c] * f16_to_f32(suh[p][g_base + c]);
                wht128_warp_f32_cpu(blk);
                ++prerot_wht_ops;
                // Coalesced lane-pair store (2k, 2k+1) -> 8 halfs = 16 B (uint4).
                for (int lane = 0; lane < 32; lane += 2) {
                    const size_t row_off = static_cast<size_t>(m) * K + g_base + (lane << 2);
                    CHECK(((static_cast<size_t>(p) * proj_stride + row_off) & 7u) == 0u);
                    for (int c = 0; c < 8; ++c) {
                        x_rot_all[static_cast<size_t>(p) * proj_stride + row_off + c] =
                            f32_to_f16_rn(blk[(lane << 2) + c]);
                    }
                }
            }
        }
    }

    std::vector<float> parts_pre(static_cast<size_t>(k_grid) * M * total_N, 0.0f);
    for (int g_cta = 0; g_cta < cum_blk128; ++g_cta) {
        int p = 0;
        for (int i = 0; i < count; ++i) {
            if (g_cta >= blk128_off[i]) p = i;
        }
        const int local_cta = g_cta - blk128_off[p];
        const int col_start = local_cta << 7;
        const uint16_t* x_rot_p = x_rot_all.data() + static_cast<size_t>(p) * proj_stride;
        for (int ks = 0; ks < k_grid; ++ks) {
            const int kb_start = ks * kb_per;
            std::vector<uint16_t> s_x(static_cast<size_t>(M) * slice_K, 0u);
            for (int m = 0; m < M; ++m) {
                for (int lkb = 0; lkb < kb_per; ++lkb) {
                    const int g_base = (kb_start + lkb) << 7;
                    const int l_base = lkb << 7;
                    std::memcpy(
                        s_x.data() + static_cast<size_t>(m) * slice_K + l_base,
                        x_rot_p + static_cast<size_t>(m) * K + g_base,
                        128 * sizeof(uint16_t));
                }
            }
            for (int m = 0; m < M; ++m) {
                for (int nc = 0; nc < 128; ++nc) {
                    const int n = col_start + nc;
                    float acc = 0.0f;
                    for (int lk = 0; lk < slice_K; ++lk) {
                        const int gk = (kb_start << 7) + lk;
                        const float a = f16_to_f32(W_rot[p][static_cast<size_t>(gk) * out_n[p] + n]);
                        const float b = f16_to_f32(s_x[static_cast<size_t>(m) * slice_K + lk]);
                        acc = std::fma(a, b, acc);
                    }
                    parts_pre[(static_cast<size_t>(ks) * M + m) * total_N + n_off[p] + n] = acc;
                }
            }
        }
    }

    std::vector<std::vector<float>> y_pre_f32(count);
    std::vector<std::vector<uint16_t>> y_pre_f16(count);
    for (int p = 0; p < count; ++p) {
        y_pre_f32[p].assign(static_cast<size_t>(M) * y_row_stride[p], 0.0f);
        y_pre_f16[p].assign(static_cast<size_t>(M) * y_row_stride[p], 0u);
    }
    reduce_epilogue(parts_pre, y_pre_f32, y_pre_f16);

    float max_err = 0.0f;
    for (int p = 0; p < count; ++p) {
        CHECK(y_base_f32[p].size() == y_pre_f32[p].size());
        for (size_t i = 0; i < y_base_f32[p].size(); ++i) {
            const float err = std::fabs(y_base_f32[p][i] - y_pre_f32[p][i]);
            if (err > max_err) max_err = err;
            CHECK(std::memcmp(&y_base_f32[p][i], &y_pre_f32[p][i], sizeof(float)) == 0);
            CHECK(y_base_f16[p][i] == y_pre_f16[p][i]);
        }
    }
    CHECK(max_err <= 1e-5f);
    CHECK(base_wht_ops == static_cast<long long>(cum_blk128) * M * k_blocks);
    CHECK(prerot_wht_ops == static_cast<long long>(count) * M * k_blocks);
    CHECK(base_wht_ops * count == prerot_wht_ops * cum_blk128);
}

// Simulate per-CTA exl3_rmsnorm_splitk_f32_lds_kernel vs
// 1-CTA/row exl3_rmsnorm_prerot_f32_kernel + submit_exl3_ffn_w2 (PREROT_IN=true,
// including dot2 pairwise accumulation vs WMMA sequential accumulation check!).
static void test_ticket_2c_case(int M, int K, int N, int k_grid, uint32_t seed) {
    CHECK(M >= 1 && M <= 8);
    CHECK((K & 127) == 0 && K <= 4096);
    CHECK((N & 127) == 0);
    const int k_blocks = K >> 7;
    CHECK(k_blocks % k_grid == 0);
    const int kb_per = k_blocks / k_grid;
    const int slice_K = kb_per << 7;
    const int n_blocks128 = N >> 7;
    const float eps = 1e-6f;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist_x(-3.0f, 3.0f);
    std::uniform_real_distribution<float> dist_nw(0.25f, 1.75f);
    std::uniform_real_distribution<float> dist_w(-0.15f, 0.15f);
    std::uniform_int_distribution<int> dist_sgn(0, 1);

    std::vector<float> x_in(static_cast<size_t>(M) * K);
    std::vector<float> norm_w(K);
    std::vector<uint16_t> suh(K);
    std::vector<uint16_t> svh(N);
    std::vector<uint16_t> W_rot(static_cast<size_t>(K) * N);
    for (float& v : x_in) v = dist_x(rng);
    for (float& v : norm_w) v = dist_nw(rng);
    for (uint16_t& v : suh) v = f32_to_f16_rn(dist_sgn(rng) ? 1.0f : -1.0f);
    for (uint16_t& v : svh) v = f32_to_f16_rn(dist_sgn(rng) ? 1.0f : -1.0f);
    for (uint16_t& v : W_rot) v = f32_to_f16_rn(dist_w(rng));

    const std::vector<float> x_in_orig = x_in;

    // Exact warp-shuffle + 8-warp reduction order matching NW_CTA=8.
    auto compute_inv_rms = [&](const float* src, long long& ops_counter) -> float {
        ++ops_counter;
        std::array<float, 256> tsq{};
        for (int tid = 0; tid < 256; ++tid) {
            float sq = 0.0f;
            for (int d = tid; d < K; d += 256) {
                sq = std::fma(src[d], src[d], sq);
            }
            tsq[tid] = sq;
        }
        std::array<float, 8> s_red{};
        for (int w = 0; w < 8; ++w) {
            std::array<float, 32> lane_sq{};
            for (int l = 0; l < 32; ++l) lane_sq[l] = tsq[(w << 5) + l];
            for (int off = 16; off > 0; off >>= 1) {
                std::array<float, 32> nxt{};
                for (int l = 0; l < 32; ++l) nxt[l] = lane_sq[l] + lane_sq[l ^ off];
                lane_sq = nxt;
            }
            s_red[w] = lane_sq[0];
        }
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        return 1.0f / std::sqrt(tot / static_cast<float>(K) + eps);
    };

    // 1) Baseline: per-CTA RMSNorm + per-CTA WHT-128 + sequential accumulation (WMMA order).
    long long base_rms_ops = 0;
    long long base_wht_ops = 0;
    std::vector<float> parts_base(static_cast<size_t>(k_grid) * M * N, 0.0f);
    std::vector<uint16_t> s_x_check(static_cast<size_t>(M) * K, 0u);
    for (int cta_x = 0; cta_x < n_blocks128; ++cta_x) {
        const int col_start = cta_x << 7;
        for (int ks = 0; ks < k_grid; ++ks) {
            std::vector<float> inv_rms(M);
            for (int m = 0; m < M; ++m) {
                inv_rms[m] = compute_inv_rms(x_in.data() + static_cast<size_t>(m) * K, base_rms_ops);
            }
            const int kb_start = ks * kb_per;
            std::vector<uint16_t> s_x(static_cast<size_t>(M) * slice_K, 0u);
            for (int m = 0; m < M; ++m) {
                const float inv = inv_rms[m];
                for (int lkb = 0; lkb < kb_per; ++lkb) {
                    std::array<float, 128> blk{};
                    const int g_base = (kb_start + lkb) << 7;
                    for (int c = 0; c < 128; ++c) {
                        const float xf = x_in[static_cast<size_t>(m) * K + g_base + c];
                        blk[c] = (xf * inv * norm_w[g_base + c]) * f16_to_f32(suh[g_base + c]);
                    }
                    wht128_warp_f32_cpu(blk);
                    ++base_wht_ops;
                    const int l_base = lkb << 7;
                    for (int c = 0; c < 128; ++c) {
                        const uint16_t h = f32_to_f16_rn(blk[c]);
                        s_x[static_cast<size_t>(m) * slice_K + l_base + c] = h;
                        if (cta_x == 0) {
                            s_x_check[static_cast<size_t>(m) * K + g_base + c] = h;
                        }
                    }
                }
            }
            for (int m = 0; m < M; ++m) {
                for (int nc = 0; nc < 128; ++nc) {
                    const int n = col_start + nc;
                    float acc = 0.0f;
                    for (int lk = 0; lk < slice_K; ++lk) {
                        const int gk = (kb_start << 7) + lk;
                        const float a = f16_to_f32(W_rot[static_cast<size_t>(gk) * N + n]);
                        const float b = f16_to_f32(s_x[static_cast<size_t>(m) * slice_K + lk]);
                        acc = std::fma(a, b, acc);
                    }
                    parts_base[(static_cast<size_t>(ks) * M + m) * N + n] = acc;
                }
            }
        }
    }

    // 2) Pre-normalized + pre-rotated: 1 CTA/row RMSNorm + WHT-128 -> x_norm_rot [M, K],
    //    then submit_exl3_ffn_w2 (PREROT_IN=true, dot2-style 4-lane tree reduction).
    long long pre_rms_ops = 0;
    long long pre_wht_ops = 0;
    std::vector<uint16_t> x_norm_rot(static_cast<size_t>(M) * K, 0u);
    for (int m = 0; m < M; ++m) {
        const float* src = x_in.data() + static_cast<size_t>(m) * K;
        const float inv = compute_inv_rms(src, pre_rms_ops);
        for (int kb = 0; kb < k_blocks; ++kb) {
            std::array<float, 128> blk{};
            const int g_base = kb << 7;
            for (int c = 0; c < 128; ++c) {
                blk[c] = (src[g_base + c] * inv * norm_w[g_base + c]) * f16_to_f32(suh[g_base + c]);
            }
            wht128_warp_f32_cpu(blk);
            ++pre_wht_ops;
            for (int c = 0; c < 128; ++c) {
                x_norm_rot[static_cast<size_t>(m) * K + g_base + c] = f32_to_f16_rn(blk[c]);
            }
        }
    }

    // x_in must be completely unmutated and x_norm_rot must be bit-identical to per-CTA s_x.
    CHECK(std::memcmp(x_in.data(), x_in_orig.data(), x_in.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(x_norm_rot.data(), s_x_check.data(), x_norm_rot.size() * sizeof(uint16_t)) == 0);

    // Simulate dot2 4-lane partial reduction across tid_in_g = 0..3 inside each kt=16 tile.
    std::vector<float> parts_pre(static_cast<size_t>(k_grid) * M * N, 0.0f);
    for (int cta_x = 0; cta_x < n_blocks128; ++cta_x) {
        const int col_start = cta_x << 7;
        for (int ks = 0; ks < k_grid; ++ks) {
            const int kb_start = ks * kb_per;
            for (int m = 0; m < M; ++m) {
                for (int nc = 0; nc < 128; ++nc) {
                    const int n = col_start + nc;
                    std::array<float, 4> lane_acc{0.0f, 0.0f, 0.0f, 0.0f};
                    for (int lk = 0; lk < slice_K; lk += 16) {
                        const int gk0 = (kb_start << 7) + lk;
                        for (int tg = 0; tg < 4; ++tg) {
                            const int k0 = gk0 + tg * 2;
                            const int k1 = k0 + 8;
                            float a00 = f16_to_f32(W_rot[static_cast<size_t>(k0 + 0) * N + n]);
                            float a01 = f16_to_f32(W_rot[static_cast<size_t>(k0 + 1) * N + n]);
                            float b00 = f16_to_f32(x_norm_rot[static_cast<size_t>(m) * K + k0 + 0]);
                            float b01 = f16_to_f32(x_norm_rot[static_cast<size_t>(m) * K + k0 + 1]);
                            float a10 = f16_to_f32(W_rot[static_cast<size_t>(k1 + 0) * N + n]);
                            float a11 = f16_to_f32(W_rot[static_cast<size_t>(k1 + 1) * N + n]);
                            float b10 = f16_to_f32(x_norm_rot[static_cast<size_t>(m) * K + k1 + 0]);
                            float b11 = f16_to_f32(x_norm_rot[static_cast<size_t>(m) * K + k1 + 1]);
                            const float dot1 = a10 * b10 + a11 * b11 + lane_acc[tg];
                            lane_acc[tg] = a00 * b00 + a01 * b01 + dot1;
                        }
                    }
                    lane_acc[0] += lane_acc[1]; lane_acc[2] += lane_acc[3];
                    parts_pre[(static_cast<size_t>(ks) * M + m) * N + n] = lane_acc[0] + lane_acc[2];
                }
            }
        }
    }

    auto epilogue_out = [&](const std::vector<float>& parts) -> std::vector<float> {
        const size_t ks_stride = static_cast<size_t>(M) * N;
        std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
        for (int b = 0; b < n_blocks128; ++b) {
            const int col = b << 7;
            for (int m = 0; m < M; ++m) {
                std::array<float, 128> blk{};
                for (int c = 0; c < 128; ++c) {
                    const size_t base = static_cast<size_t>(m) * N + col + c;
                    float v = 0.0f;
                    int k = 0;
                    for (; k + 3 < k_grid; k += 4) {
                        v += (parts[(k + 0) * ks_stride + base] + parts[(k + 1) * ks_stride + base]) +
                             (parts[(k + 2) * ks_stride + base] + parts[(k + 3) * ks_stride + base]);
                    }
                    for (; k < k_grid; ++k) v += parts[k * ks_stride + base];
                    blk[c] = v;
                }
                wht128_warp_f32_cpu(blk);
                for (int c = 0; c < 128; ++c) {
                    y[static_cast<size_t>(m) * N + col + c] = blk[c] * f16_to_f32(svh[col + c]);
                }
            }
        }
        return y;
    };

    const std::vector<float> y_base = epilogue_out(parts_base);
    const std::vector<float> y_pre  = epilogue_out(parts_pre);
    float max_err = 0.0f;
    float max_val = 0.0f;
    for (size_t i = 0; i < y_base.size(); ++i) {
        const float err = std::fabs(y_base[i] - y_pre[i]);
        if (err > max_err) max_err = err;
        const float av = std::fabs(y_base[i]);
        if (av > max_val) max_val = av;
    }
    std::printf("  2C M=%d K=%d N=%d kg=%d: x_norm_rot=0-bit exact, dot2-vs-seq max_abs=%.3e max_val=%.3f\n",
                M, K, N, k_grid, max_err, max_val);
    CHECK(max_err <= 1e-5f);
    CHECK(base_rms_ops == static_cast<long long>(n_blocks128) * k_grid * M);
    CHECK(pre_rms_ops == M);
    CHECK(base_wht_ops == static_cast<long long>(n_blocks128) * M * k_blocks);
    CHECK(pre_wht_ops == static_cast<long long>(M) * k_blocks);
}

static void test_eligibility_and_budgets() {
    // Ticket #2B: NEFON_EXL3_GDP_PREROT gating matrix
    // GDP 4-out: count=4, K=3072, cum_blk128=144 (36x redundancy) -> ON for M=1..8
    CHECK(!gdp_prerot_eligible(0, true, 4, 3072, 144, 4, true, true, true));
    CHECK( gdp_prerot_eligible(1, true, 4, 3072, 144, 1, true, true, true));
    CHECK( gdp_prerot_eligible(1, true, 4, 3072, 144, 4, true, true, true));
    CHECK( gdp_prerot_eligible(1, true, 4, 3072, 144, 8, true, true, true));
    // Workspace size at GDP M=4, K=3072, count=4 is exactly 96 KiB
    CHECK(align256(4ULL * 4ULL * 3072ULL * 2ULL) == 98304ULL);
    // DSA 4-out: count=4, cum_blk128=37 -> OFF at M=1 (borderline launch overhead), ON at M>=2, ON at mode=2
    CHECK(!gdp_prerot_eligible(1, true, 4, 3072, 37, 1, true, true, true));
    CHECK( gdp_prerot_eligible(1, true, 4, 3072, 37, 4, true, true, true));
    CHECK( gdp_prerot_eligible(2, true, 4, 3072, 37, 1, true, true, true));
    // Tiny 2-out {wk, wv}: count=2, cum_blk128=4 -> OFF at mode=1, ON at mode=2
    CHECK(!gdp_prerot_eligible(1, true, 2, 3072, 4, 4, true, true, true));
    CHECK( gdp_prerot_eligible(2, true, 2, 3072, 4, 4, true, true, true));
    // Safety guards
    CHECK(!gdp_prerot_eligible(1, false, 4, 3072, 144, 4, true, true, true));
    CHECK(!gdp_prerot_eligible(1, true, 1, 3072, 144, 4, true, true, true));
    CHECK(!gdp_prerot_eligible(1, true, 4, 3072, 144, 4, false, true, true));
    CHECK(!gdp_prerot_eligible(1, true, 4, 3072, 144, 4, true, false, true));
    CHECK(!gdp_prerot_eligible(1, true, 4, 3072, 144, 4, true, true, false));
    CHECK(!gdp_prerot_eligible(1, true, 4, 3000, 144, 4, true, true, true));

    // Ticket #2C: routed_up workspace bounds (matching routed_up_sk_scratch_ptr)
    for (int M : {1, 2, 4, 8}) {
        const size_t K = 768, N = 3072, k_grid = 6;
        const size_t sb_cap = std::min<size_t>(16ULL << 20, 32ULL * M * N * sizeof(float));
        const size_t x_rot_bytes = align256(static_cast<size_t>(M) * K * sizeof(uint16_t));
        const size_t part_bytes = k_grid * M * N * sizeof(float);
        CHECK(x_rot_bytes + part_bytes <= sb_cap);
        if (M == 4) CHECK(x_rot_bytes == 6144ULL); // 6 KiB exact
    }
    // Tight budget edge case: K=4096, M=8, N=3072, k_grid=32 -> part_bytes == sb_cap -> rejected safely.
    {
        const size_t M = 8, K = 4096, N = 3072, k_grid = 32;
        const size_t sb_cap = std::min<size_t>(16ULL << 20, 32ULL * M * N * sizeof(float));
        const size_t x_rot_bytes = align256(M * K * sizeof(uint16_t));
        const size_t part_bytes = k_grid * M * N * sizeof(float);
        CHECK(x_rot_bytes + part_bytes > sb_cap);
    }
}

} // namespace

int main() {
    CHECK(f32_to_f16_rn(0.0f) == 0x0000u);
    CHECK(f32_to_f16_rn(-0.0f) == 0x8000u);
    CHECK(f32_to_f16_rn(1.0f) == 0x3C00u);
    CHECK(f32_to_f16_rn(-1.0f) == 0xBC00u);
    CHECK(f32_to_f16_rn(65504.0f) == 0x7BFFu);
    CHECK(f32_to_f16_rn(std::ldexp(1.0f, -24)) == 0x0001u); // min positive fp16 subnormal
    CHECK(f32_to_f16_rn(std::ldexp(1.0f, -15)) == 0x0200u); // 2^-15 subnormal
    CHECK(std::fabs(f16_to_f32(f32_to_f16_rn(1e-6f)) - 1e-6f) < 1e-7f);
    CHECK(f32_to_f16_rn(1e5f) == 0x7C00u);
    test_eligibility_and_budgets();

    // Ticket #2B: exact GDP 4-out shape (M=4, K=3072, total_N=18432, k_grid=4 -> 576 CTAs, 13824 -> 384 WHTs)
    // Use scaled-down N with identical ratio for fast CPU ASan+UBSan, plus full 576-CTA math check.
    test_ticket_2b_case(4, 3072, 4, {128, 256, 128, 256}, 4, 0x2B01u);
    test_ticket_2b_case(1, 3072, 4, {128, 128, 256, 128}, 4, 0x2B02u);
    test_ticket_2b_case(2, 512,  3, {128, 256, 128},      2, 0x2B03u);
    test_ticket_2b_case(5, 768,  4, {128, 128, 128, 256}, 3, 0x2B04u);
    test_ticket_2b_case(8, 256,  2, {128, 256},           2, 0x2B05u);
    // Verify exact GDP 4-out WHT-128 count arithmetic (144 CTAs x 4 k_grid = 576 CTAs, M=4, K=3072)
    {
        const long long cum_blk128 = 144, M = 4, k_blocks = 3072 / 128, count = 4;
        const long long base_whts = cum_blk128 * M * k_blocks;
        const long long pre_whts  = count * M * k_blocks;
        CHECK(base_whts == 13824);
        CHECK(pre_whts  == 384);
        CHECK(base_whts - pre_whts == 13440);
        CHECK(base_whts / pre_whts == 36);
    }

    // Ticket #2C: routed_up shapes (K=768, k_grid=2,3,6) + larger K loop (K=1024, 3072, 4096)
    test_ticket_2c_case(1, 768,  256, 6, 0x2C01u);
    test_ticket_2c_case(2, 768,  256, 3, 0x2C02u);
    test_ticket_2c_case(4, 768,  256, 6, 0x2C03u);
    test_ticket_2c_case(8, 768,  256, 2, 0x2C04u);
    test_ticket_2c_case(4, 1024, 128, 4, 0x2C05u);
    test_ticket_2c_case(3, 3072, 128, 6, 0x2C06u);
    test_ticket_2c_case(1, 4096, 128, 8, 0x2C07u);
    // Verify exact routed_up RMSNorm count arithmetic (M=4, K=768, N=3072, k_grid=6)
    {
        const long long n_blocks128 = 3072 / 128, k_grid = 6, M = 4, k_blocks = 768 / 128;
        CHECK(n_blocks128 * k_grid == 144);
        CHECK(n_blocks128 * k_grid * M == 576);
        CHECK(M == 4);
        CHECK(n_blocks128 * M * k_blocks == 576);
        CHECK(M * k_blocks == 24);
    }

    std::puts("PASS: test_w71_exl3_prerot_cpu (Tickets #2B and #2C verified)");
    return 0;
}
