#include "nemochonk_w84_prefill_moe_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const char* msg, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        ++g_fails;
    }
}
#define CHECK(c) check((c), #c, __LINE__)

// Exact WHT-128 normalized butterfly matching wht128_warp_f32 (H_128 / sqrt(128)).
void wht128_f32_ref(float x[128]) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) x[i] *= inv_sqrt;
}

float clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    const float c = std::tanh(x / clamp_scale) * clamp_scale;
    return c * c;
}

// Mirror of Exl3MrWhtIu8Bm128Smem and Exl3MrWhtIu8Bm64Smem layout bounds.
struct SmemBm128Check {
    union {
        struct {
            int8_t  A[2][128][64];
            uint8_t B[2][128][64];
        } gemm;
        int32_t ep[64][128];
    };
};
struct SmemBm64Check {
    union {
        struct {
            int8_t  A[2][64][64];
            uint8_t B[2][128][64];
        } gemm;
        int32_t ep[32][128];
    };
};
static_assert(sizeof(SmemBm128Check) == 32768);
static_assert(sizeof(SmemBm64Check)  == 24576);

// Exact FP32 vs IU8 quantization+GEMM+epilogue CPU emulation matching:
//   - exl3_moe_w1_prerot_x_i8_kernel<1> (single per-768-col scale + row_sum)
//   - exl3_moe_w1_iu8_bm256_k2_kernel<*, false, 128> (32 KiB 2-phase epilogue + dead-row skip)
//   - exl3_moe_w1_iu8_bm64_k2_kernel<*> (24 KiB 2-phase epilogue + m_off loop for cnt0 in [1..128])
void run_w1_bm_emulation(
    int bm_mode, // 64, 128, or 256 (reference)
    int cnt0,
    int L, int FF, float clamp_scale,
    const std::vector<float>& x_f32,     // [cnt0, L]
    const std::vector<float>& w_suh,     // [L]
    const std::vector<uint8_t>& w_u8,    // [FF, L] (centered: w = (u8 - zw) * sw)
    const std::vector<float>& w_svh,     // [FF]
    const std::vector<float>& w2_suh,    // [FF]
    std::vector<float>& out_a1_f16)      // [FF/128, cnt0, 128]
{
    constexpr float kSw = 0.027f;
    constexpr float kZw = 128.0f;
    const int k_blks = L / 128;
    const int n_blks = FF / 128;

    // 1. Prerot x -> INT8 per-row slot grid [cnt0][L/128][128] + (sx, row_sum)
    std::vector<int8_t> x_q(static_cast<size_t>(cnt0) * static_cast<size_t>(L), 0);
    std::vector<float> sx(static_cast<size_t>(cnt0), 0.0f);
    std::vector<int32_t> rsum(static_cast<size_t>(cnt0), 0);
    for (int r = 0; r < cnt0; ++r) {
        std::vector<float> rot(static_cast<size_t>(L), 0.0f);
        float mx = 0.0f;
        for (int kb = 0; kb < k_blks; ++kb) {
            float blk[128];
            for (int c = 0; c < 128; ++c) {
                blk[c] = x_f32[static_cast<size_t>(r) * L + kb * 128 + c] * w_suh[kb * 128 + c];
            }
            wht128_f32_ref(blk);
            for (int c = 0; c < 128; ++c) {
                rot[kb * 128 + c] = blk[c];
                mx = std::max(mx, std::fabs(blk[c]));
            }
        }
        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        int32_t rs = 0;
        for (int c = 0; c < L; ++c) {
            const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(rot[c] * inv))));
            x_q[static_cast<size_t>(r) * L + c] = static_cast<int8_t>(q);
            rs += q;
        }
        sx[r] = mx * (1.0f / 127.0f);
        rsum[r] = rs;
    }

    // 2. GEMM + epilogue matching exact m_off slicing (BM=64), 2-phase epilogue (BM=64/128),
    //    and dead warp_m >= 4 skip (BM=128, cnt0 <= 64).
    out_a1_f16.assign(static_cast<size_t>(cnt0) * static_cast<size_t>(FF), -999.0f);
    const int slice_rows = (bm_mode == 64) ? 64 : 128;
    const int ep_rows    = (bm_mode == 64) ? 32 : ((bm_mode == 128) ? 64 : 128);
    std::vector<int32_t> ep_lds(static_cast<size_t>(ep_rows) * 128u, 0);

    for (int nb = 0; nb < n_blks; ++nb) {
        const int bn = nb * 128;
        const int n_slices = (cnt0 > slice_rows) ? ((cnt0 + slice_rows - 1) / slice_rows) : 1;
        for (int ms = 0; ms < n_slices; ++ms) {
            const int m_off = ms * slice_rows;
            std::vector<int32_t> acc(static_cast<size_t>(slice_rows) * 128u, 0);
            for (int rm = 0; rm < slice_rows; ++rm) {
                const int warp_m = rm / 16;
                if (bm_mode == 128 && (warp_m * 16 >= cnt0)) {
                    // Dead warp skipped in compute_k64_tile_stage.
                    continue;
                }
                const int g_row = m_off + rm;
                if (g_row >= cnt0) continue;
                for (int cn = 0; cn < 128; ++cn) {
                    int32_t s = 0;
                    const int8_t* xr = &x_q[static_cast<size_t>(g_row) * L];
                    const uint8_t* wr = &w_u8[static_cast<size_t>(bn + cn) * L];
                    for (int k = 0; k < L; ++k) {
                        s += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wr[k]);
                    }
                    acc[static_cast<size_t>(rm) * 128u + cn] = s;
                }
            }
            const int n_ep = slice_rows / ep_rows;
            for (int ep_p = 0; ep_p < n_ep; ++ep_p) {
                const int row_base = m_off + ep_p * ep_rows;
                if (row_base >= cnt0) break;
                // Stage ep_rows into LDS
                for (int r = 0; r < ep_rows; ++r) {
                    for (int c = 0; c < 128; ++c) {
                        ep_lds[static_cast<size_t>(r) * 128u + c] =
                            acc[static_cast<size_t>(ep_p * ep_rows + r) * 128u + c];
                    }
                }
                // Read ep_rows -> WHT-128 -> ClampedReLU2 -> WHT-128 -> write [nb][ep_r][128]
                for (int r = 0; r < ep_rows; ++r) {
                    const int ep_r = row_base + r;
                    if (ep_r >= cnt0) continue;
                    const float rs_zw = static_cast<float>(rsum[ep_r]) * kZw;
                    float v[128];
                    for (int c = 0; c < 128; ++c) {
                        v[c] = static_cast<float>(ep_lds[static_cast<size_t>(r) * 128u + c]) - rs_zw;
                    }
                    wht128_f32_ref(v);
                    for (int c = 0; c < 128; ++c) {
                        v[c] = clamped_relu2(v[c] * (sx[ep_r] * kSw * w_svh[bn + c]), clamp_scale) * w2_suh[bn + c];
                    }
                    wht128_f32_ref(v);
                    float* dst = &out_a1_f16[(static_cast<size_t>(nb) * cnt0 + ep_r) * 128u];
                    for (int c = 0; c < 128; ++c) dst[c] = v[c];
                }
            }
        }
    }
}

void run_w1_fp32_ref(
    int cnt0, int L, int FF, float clamp_scale,
    const std::vector<float>& x_f32,
    const std::vector<float>& w_suh,
    const std::vector<uint8_t>& w_u8,
    const std::vector<float>& w_svh,
    const std::vector<float>& w2_suh,
    std::vector<float>& out_a1)
{
    constexpr float kSw = 0.027f;
    constexpr float kZw = 128.0f;
    const int k_blks = L / 128;
    const int n_blks = FF / 128;
    out_a1.assign(static_cast<size_t>(cnt0) * static_cast<size_t>(FF), 0.0f);
    std::vector<float> x_rot(static_cast<size_t>(cnt0) * L, 0.0f);
    for (int r = 0; r < cnt0; ++r) {
        for (int kb = 0; kb < k_blks; ++kb) {
            float blk[128];
            for (int c = 0; c < 128; ++c) {
                blk[c] = x_f32[static_cast<size_t>(r) * L + kb * 128 + c] * w_suh[kb * 128 + c];
            }
            wht128_f32_ref(blk);
            for (int c = 0; c < 128; ++c) x_rot[static_cast<size_t>(r) * L + kb * 128 + c] = blk[c];
        }
    }
    for (int nb = 0; nb < n_blks; ++nb) {
        const int bn = nb * 128;
        for (int r = 0; r < cnt0; ++r) {
            float v[128];
            for (int cn = 0; cn < 128; ++cn) {
                float s = 0.0f;
                for (int k = 0; k < L; ++k) {
                    const float w = (static_cast<float>(w_u8[static_cast<size_t>(bn + cn) * L + k]) - kZw) * kSw;
                    s += x_rot[static_cast<size_t>(r) * L + k] * w;
                }
                v[cn] = s;
            }
            wht128_f32_ref(v);
            for (int cn = 0; cn < 128; ++cn) {
                v[cn] = clamped_relu2(v[cn] * w_svh[bn + cn], clamp_scale) * w2_suh[bn + cn];
            }
            wht128_f32_ref(v);
            float* dst = &out_a1[(static_cast<size_t>(nb) * cnt0 + r) * 128u];
            for (int cn = 0; cn < 128; ++cn) dst[cn] = v[cn];
        }
    }
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_lpt_bucket_planner() {
    using namespace hf::nemochonk::w84;
    std::mt19937 rng(20261229u);
    for (int trial = 0; trial < 500; ++trial) {
        const int n_tiles = 1 + static_cast<int>(rng() % 180);
        std::vector<int32_t> tile_e(n_tiles), tile_cnt(n_tiles), tile_ord(n_tiles);
        int e = 0, ord = 0;
        for (int i = 0; i < n_tiles; ++i) {
            if (i > 0 && (rng() % 3 == 0)) {
                ++e;
                ord = static_cast<int>(rng() % 2); // group boundary can start on odd ord
            }
            tile_e[i] = e;
            tile_ord[i] = ord++;
            const bool has_next_same = (i + 1 < n_tiles && (rng() % 3 != 0));
            tile_cnt[i] = has_next_same ? 128 : (1 + static_cast<int>(rng() % 128));
        }
        // Force interior tiles of same expert to have cnt == 128
        for (int i = 0; i + 1 < n_tiles; ++i) {
            if (tile_e[i] == tile_e[i + 1]) tile_cnt[i] = 128;
        }
        const int start_t = static_cast<int>(rng() % std::min(5, n_tiles));
        const int end_t = n_tiles;
        const int hot_min = 129 + static_cast<int>(rng() % 64);

        for (bool combine : {false, true}) {
            const auto base = w84_build_tile_group_bucket_lpt(
                tile_e.data(), tile_cnt.data(), tile_ord.data(),
                start_t, end_t, /*pair_hot=*/true, hot_min, combine, /*lpt=*/false);
            const auto lpt = w84_build_tile_group_bucket_lpt(
                tile_e.data(), tile_cnt.data(), tile_ord.data(),
                start_t, end_t, /*pair_hot=*/true, hot_min, combine, /*lpt=*/true);

            // Exact multiset bijection with legacy planner per bucket
            for (int k = 0; k < 3; ++k) {
                CHECK(base.n_bkt[k] == lpt.n_bkt[k]);
                std::vector<int32_t> s0 = base.bkt_idx[k], s1 = lpt.bkt_idx[k];
                std::sort(s0.begin(), s0.end());
                std::sort(s1.begin(), s1.end());
                CHECK(s0 == s1);
            }
            // Exact group coverage: every tile covered exactly once (hot pair = i and i+1)
            std::vector<int> seen(end_t - start_t, 0);
            for (int idx : lpt.bkt_idx[2]) {
                CHECK(idx >= start_t && idx + 1 < end_t);
                CHECK(tile_e[idx] == tile_e[idx + 1]);
                CHECK(tile_cnt[idx + 1] >= hot_min - 128);
                seen[idx - start_t] += 1;
                seen[idx + 1 - start_t] += 1;
            }
            for (int idx : lpt.bkt_idx[1]) {
                CHECK(idx >= start_t && idx < end_t);
                CHECK(!combine);
                CHECK(tile_cnt[idx] > 64);
                seen[idx - start_t] += 1;
            }
            for (int idx : lpt.bkt_idx[0]) {
                CHECK(idx >= start_t && idx < end_t);
                if (!combine) CHECK(tile_cnt[idx] <= 64);
                seen[idx - start_t] += 1;
            }
            for (int c : seen) CHECK(c == 1);

            // Non-decreasing LPT band invariant in every bucket
            int prev_b2 = -1;
            for (int idx : lpt.bkt_idx[2]) {
                const int b = w84_lpt_band_bm256(tile_cnt[idx + 1]);
                CHECK(b >= prev_b2);
                prev_b2 = b;
            }
            int prev_b1 = -1;
            for (int idx : lpt.bkt_idx[1]) {
                const int b = w84_lpt_band_nonhot(tile_cnt[idx], false);
                CHECK(b >= prev_b1);
                prev_b1 = b;
            }
            int prev_b0 = -1;
            for (int idx : lpt.bkt_idx[0]) {
                const int b = w84_lpt_band_nonhot(tile_cnt[idx], combine);
                CHECK(b >= prev_b0);
                prev_b0 = b;
            }
        }
    }
}

void test_w1_dispatch_policy_matrix() {
    using namespace hf::nemochonk::w84;
    W84W1PolicyInput base;
    base.use_tm128 = true;
    base.use_bf = true;
    base.env_bm256 = true;
    base.env_split_bm = 2; // matches launch_4481_w65.sh
    base.w1_mode = 2;
    base.w2_mode = 215;
    base.FF = 4096;
    base.L = 768;
    base.E = 512;
    base.K = 10;
    base.bm256_tiles_grid = 96;
    base.bkt_tiles_grid = 64;
    base.grp_tiles_grid = 96;
    base.env_w1_iu8 = true;

    // 1. Default (w80b_pf_ref): W1_IU8=1, B0=0, BM128=0 -> 2-bkt, b2 IU8, b0 FP16
    {
        const auto p = w84_select_w1_bkt_policy(base);
        CHECK(p.use_bm256 && !p.bm256_3bkt && p.combine_non_hot);
        CHECK(p.use_w1_iu8 && !p.use_w1_iu8_b1 && !p.use_w1_iu8_b0);
        CHECK(!p.prerot_f16_b2 && !p.prerot_f16_b1 && p.prerot_f16_b0);
        CHECK(p.subprof_w1_i8_b0 == 0);
    }
    // 2. Legacy W1_IU8_B0=1: 2-bkt, b2 IU8 + b0 BM=128 IU8, no FP16 prerot
    {
        auto in = base;
        in.env_w1_iu8_b0 = true;
        const auto p = w84_select_w1_bkt_policy(in);
        CHECK(!p.bm256_3bkt && p.combine_non_hot);
        CHECK(p.use_w1_iu8 && !p.use_w1_iu8_b1 && p.use_w1_iu8_b0 && !p.w1_b0_is_bm64);
        CHECK(!p.prerot_f16_b2 && !p.prerot_f16_b1 && !p.prerot_f16_b0);
        CHECK(p.subprof_w1_i8_b0 == 1);
    }
    // 3. Wave-84 W1_IU8_BM128=1 on top of SPLIT_BM=2 -> auto-promotes 3-bkt, ALL 3 IU8, ZERO FP16 prerot
    {
        auto in = base;
        in.env_w1_iu8_bm128 = true;
        const auto p = w84_select_w1_bkt_policy(in);
        CHECK(p.bm256_3bkt && !p.combine_non_hot);
        CHECK(p.use_w1_iu8 && p.use_w1_iu8_b1 && p.use_w1_iu8_b0 && p.w1_b0_is_bm64);
        CHECK(!p.prerot_f16_b2 && !p.prerot_f16_b1 && !p.prerot_f16_b0);
        CHECK(p.subprof_w1_i8_b0 == 2);
    }
    // 4. Fail-closed when W1_IU8=0 even if BM128=1
    {
        auto in = base;
        in.env_w1_iu8 = false;
        in.env_w1_iu8_bm128 = true;
        const auto p = w84_select_w1_bkt_policy(in);
        CHECK(!p.bm256_3bkt && !p.use_w1_iu8 && !p.use_w1_iu8_b1 && !p.use_w1_iu8_b0);
        CHECK(p.prerot_f16_b2 && p.prerot_f16_b0);
        CHECK(p.subprof_w1_i8_b0 == 0);
    }
    // 5. Fail-closed on w1_mode != 2, gfx12, unaligned ptr, or NB_OUTER
    for (int bad = 0; bad < 6; ++bad) {
        auto in = base;
        in.env_w1_iu8_bm128 = true;
        if (bad == 0) in.w1_mode = 215;
        if (bad == 1) in.is_gfx12 = true;
        if (bad == 2) in.x_rot_aligned16 = false;
        if (bad == 3) in.a1_aligned16 = false;
        if (bad == 4) in.use_nblock_outer = true;
        if (bad == 5) in.env_epi2 = false;
        const auto p = w84_select_w1_bkt_policy(in);
        CHECK(!p.use_w1_iu8 && !p.use_w1_iu8_b1 && !p.use_w1_iu8_b0);
        CHECK(p.prerot_f16_b2 && p.prerot_f16_b0);
        if (bad == 2 || bad == 3) CHECK(p.bm256_3bkt && p.prerot_f16_b1);
        else CHECK(!p.bm256_3bkt && !p.prerot_f16_b1);
    }
    // 6. Partial pointer reject on b1 or b0 keeps FP16 prerot armed ONLY for the rejected bucket
    {
        auto in = base;
        in.env_w1_iu8_bm128 = true;
        in.b1_ptrs_ok = false;
        const auto p = w84_select_w1_bkt_policy(in);
        CHECK(p.bm256_3bkt && !p.use_w1_iu8_b1 && p.use_w1_iu8_b0);
        CHECK(!p.prerot_f16_b2 && p.prerot_f16_b1 && !p.prerot_f16_b0);
        CHECK(p.subprof_w1_i8_b0 == 1);
    }
    {
        auto in = base;
        in.env_w1_iu8_bm128 = true;
        in.b0_ptrs_ok = false;
        const auto p = w84_select_w1_bkt_policy(in);
        CHECK(p.bm256_3bkt && p.use_w1_iu8_b1 && !p.use_w1_iu8_b0);
        CHECK(!p.prerot_f16_b2 && !p.prerot_f16_b1 && p.prerot_f16_b0);
        CHECK(p.subprof_w1_i8_b0 == 0);
    }
}

void test_w1_iu8_bm64_bm128_parity() {
    constexpr int L = 768;
    constexpr int FF = 256; // 2 N-blocks of 128 cols (matches kernel NB-block logic identically)
    constexpr float kClamp = 7.0f;
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> wd(0, 255);

    std::vector<float> w_suh(L), w_svh(FF), w2_suh(FF);
    for (int i = 0; i < L; ++i) w_suh[i] = (nd(rng) >= 0.0f) ? 1.0f : -1.0f;
    for (int i = 0; i < FF; ++i) {
        w_svh[i] = 0.25f + 0.5f * std::fabs(nd(rng));
        w2_suh[i] = (nd(rng) >= 0.0f) ? 1.0f : -1.0f;
    }
    std::vector<uint8_t> w_u8(static_cast<size_t>(FF) * L);
    for (auto& b : w_u8) b = static_cast<uint8_t>(wd(rng));

    // Covers edge rows, warp boundaries, epilogue phase boundaries, dead-warp skip (cnt <= 64),
    // and multi-slice safety for BM=64 (cnt > 64).
    const std::vector<int> cnts = {1, 7, 16, 17, 31, 32, 33, 48, 63, 64, 65, 80, 96, 111, 127, 128};
    double min_cos = 1.0;
    for (int cnt0 : cnts) {
        std::vector<float> x_f32(static_cast<size_t>(cnt0) * L);
        for (auto& v : x_f32) v = nd(rng);
        std::vector<float> ref_f32, out_256, out_128, out_64;
        run_w1_fp32_ref(cnt0, L, FF, kClamp, x_f32, w_suh, w_u8, w_svh, w2_suh, ref_f32);
        run_w1_bm_emulation(256, cnt0, L, FF, kClamp, x_f32, w_suh, w_u8, w_svh, w2_suh, out_256);
        run_w1_bm_emulation(128, cnt0, L, FF, kClamp, x_f32, w_suh, w_u8, w_svh, w2_suh, out_128);
        run_w1_bm_emulation(64,  cnt0, L, FF, kClamp, x_f32, w_suh, w_u8, w_svh, w2_suh, out_64);

        // Bit-exact equivalence between BM=256 ref, BM=128 (32 KiB + dead-row skip), and BM=64 (24 KiB + m_off)
        CHECK(std::memcmp(out_256.data(), out_128.data(), out_256.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(out_256.data(), out_64.data(),  out_256.size() * sizeof(float)) == 0);

        const double c = cosine_sim(ref_f32, out_64);
        min_cos = std::min(min_cos, c);
        CHECK(c >= 0.9999);
    }
    std::printf("  [parity] min_cos(IU8 vs FP32 across 16 tile sizes 1..128)=%.6f, BM64==BM128==BM256 bit-exact!\n", min_cos);
}

void test_w80b_projection_sanity() {
    using namespace hf::nemochonk::w84;
    // Exact w80b_pf_ref [M] anchors
    const double tps_26k_ref  = w84_project_prefill_tps(26554,  5357.0, 0.0);
    const double tps_106k_ref = w84_project_prefill_tps(106354, 21463.8, 0.0);
    const double tps_228k_ref = w84_project_prefill_tps(228058, 49355.6, 0.0);
    CHECK(std::fabs(tps_26k_ref  - 4956.9) < 0.2);
    CHECK(std::fabs(tps_106k_ref - 4955.0) < 0.2);
    CHECK(std::fabs(tps_228k_ref - 4620.7) < 0.2);

    // Check required delta for 5,300 tok/s at 26K/106K
    const double req_delta_26k = (1000.0 * 26554.0 / 5300.0 - 5357.0) / (26554.0 / 4096.0);
    const double proj_26k_opt  = w84_project_prefill_tps(26554, 5357.0, -35.0);
    const double proj_106k_opt = w84_project_prefill_tps(106354, 21463.8, -35.0);
    const double proj_228k_opt = w84_project_prefill_tps(228058, 49355.6, -35.0);
    CHECK(req_delta_26k < -53.0);
    CHECK(proj_26k_opt > 5170.0 && proj_106k_opt > 5170.0 && proj_228k_opt > 4800.0);
    std::printf("  [proj] req_ms_per_SB_for_5300@26K=%.1fms | at -35ms/SB: 26K=%.1f 106K=%.1f 228K=%.1f tok/s\n",
                req_delta_26k, proj_26k_opt, proj_106k_opt, proj_228k_opt);
}

} // namespace

int main() {
    test_lpt_bucket_planner();
    test_w1_dispatch_policy_matrix();
    test_w1_iu8_bm64_bm128_parity();
    test_w80b_projection_sanity();
    std::printf("test_w84_prefill_nonhot_moe_cpu: %d checks, %d fails\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
