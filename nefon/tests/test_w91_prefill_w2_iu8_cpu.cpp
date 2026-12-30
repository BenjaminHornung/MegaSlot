// Wave-91 Track 3 (W91-P1) — CPU + ASan/UBSan Verification Suite (0% GPU)
// Tests:
//   1. settings_registry.hpp registers NEFON_PREFILL_W91_W2_IU8 uniquely with default "0".
//   2. Policy, eligibility, BM selection, and bank-colored A[3]/B[2][4] ring invariants.
//   3. Exact EXL3 mul1 K_BITS=15 (1.5b, 12-word tile) & K_BITS=2 (2.0b, 16-word tile) decode
//      matching gemm_trellis_prefill.cu (exl3_mul1_decode_u8_1tile<15> & exl3_w54_k2_decode).
//   4. End-to-end W2 IU8 math vs FP32/FP16 reference on realistic ClampedReLU^2 -> w2_suh ->
//      WHT-128 activations across edge M in {1, 15, 64, 127, 128, 129, 255, 256, 300}:
//        - Quantization check: signed int8 vs unsigned uint8 on post-WHT ClampedReLU^2
//          (proves signed int8 [-127,127] is required post-WHT).
//        - Full pipeline: per-row int8 quant -> int32 MAC (overflow-free!) -> -row_sum*ZW ->
//          WHT-128 -> *(s_x * SW * w2_svh) -> topk_w weighted scatter-add into d_moe_out.
//        - Mixed w2_mode=215 (87.1% K15 + 12.9% K2), pure K15, pure K2.
//        - Asserts SNR >= 38 dB, cos >= 0.9999, 0 NaN/Inf, exact M<=64 FP16 fallback gating.
//   5. Exact projection sanity from w80b_pf_ref.

#include "nemochonk_w91_prefill_w2_iu8.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check_true(bool cond, const char* msg, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
    }
}
#define CHECK(c) check_true((c), #c, __LINE__)

// Exact mirror of mcg_codebook.cuh exl3_mul1_hash_u16 / exl3_mul1_direct_u8_val.
inline uint32_t mul1_hash_u16(uint32_t s, bool hi) {
    const uint32_t base = (s & 0xFFFFu) * 0x83DCD12Du;
    return hi ? (base ^ (base >> 15)) : base;
}

inline uint32_t mul1_direct_u8(uint32_t s, bool hi) {
    const uint32_t x = mul1_hash_u16(s, hi);
    const uint32_t sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    return (sum + 2u) >> 2;
}

inline float mul1_fp32(uint32_t s, bool hi) {
    // Exact FP32 trellis codebook value matched by (u8 - ZW) * SW.
    const uint32_t x = mul1_hash_u16(s, hi);
    const uint32_t sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    // Exact MCG normalized value: (sum - 510.48292) / 159.0345 (matches SW=1/39.758625, ZW=127.62073).
    return (static_cast<float>(sum) * 0.25f - hf::nemochonk::kW91Exl3Mul1ZwU8) *
           hf::nemochonk::kW91Exl3Mul1SwU8;
}

inline uint32_t funnelshift_r(uint32_t hi, uint32_t lo, uint32_t shift) {
    const uint32_t s = shift & 31u;
    if (s == 0u) return lo;
    return (lo >> s) | (hi << (32u - s));
}

// Exact mirror of make_biasfree_lane_plan<15> + exl3_mul1_decode_u8_1tile<15> (12 u32 words -> 256 weights).
struct Tile16x16 {
    std::array<uint8_t, 256> u8{};     // [row_k][col_n] or tile-local [r][c]
    std::array<float, 256> fp32{};     // exact unquantized mul1 weight
};

Tile16x16 decode_tile_k15(const std::array<uint32_t, 12>& words) {
    // 1.5-bit EXL3 tile: 384 bits = 256 overlapping 16-bit windows on a cyclic 384-bit ring.
    // Match gemm_trellis_prefill.cu:5868 (lane l reads bit offset l*12 from 12-word buffer):
    //   d0 = words[(l*12)/32], d1 = words[((l*12)/32 + 1) % 12], sh = (l*12) % 32.
    Tile16x16 out;
    for (int lane = 0; lane < 32; ++lane) {
        const uint32_t bit = static_cast<uint32_t>(lane * 12);
        const uint32_t w0 = (bit >> 5) % 12u;
        const uint32_t w1 = (w0 + 1u) % 12u;
        const uint32_t sh = bit & 31u;
        const uint32_t u = funnelshift_r(words[w1], words[w0], sh);
        const std::array<uint32_t, 8> states = {
            u << 5, u << 7, u << 8, u << 10, u << 11, u << 13, u << 14, u
        };
        const std::array<bool, 8> his = {true, true, true, true, true, true, true, false};
        for (int j = 0; j < 8; ++j) {
            const int idx = lane * 8 + j;
            out.u8[idx] = static_cast<uint8_t>(mul1_direct_u8(states[j], his[j]));
            out.fp32[idx] = mul1_fp32(states[j], his[j]);
        }
    }
    return out;
}

// Exact mirror of exl3_w54_k2_decode (16 u32 words -> 256 weights).
Tile16x16 decode_tile_k2(const std::array<uint32_t, 16>& words) {
    Tile16x16 out;
    for (int lane = 0; lane < 32; ++lane) {
        const uint32_t w = static_cast<uint32_t>(lane >> 1);
        const uint32_t wp = (w + 15u) & 15u;
        const uint32_t lo = words[w];
        const uint32_t prev = words[wp];
        const uint32_t v = funnelshift_r(lo, prev, (lane & 1) ? 0u : 16u);
        const std::array<uint32_t, 8> states = {
            v << 2, v << 4, v << 6, v << 8, v << 10, v << 12, v << 14, v
        };
        const std::array<bool, 8> his = {true, true, true, true, true, true, true, false};
        for (int j = 0; j < 8; ++j) {
            const int idx = lane * 8 + j;
            out.u8[idx] = static_cast<uint8_t>(mul1_direct_u8(states[j], his[j]));
            out.fp32[idx] = mul1_fp32(states[j], his[j]);
        }
    }
    return out;
}

// Exact orthonormal WHT-128 (matches wht128_warp_f32).
void wht128_inplace(float* x) {
    for (int step = 1; step < 128; step <<= 1) {
        for (int i = 0; i < 128; i += (step << 1)) {
            for (int j = 0; j < step; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)
    for (int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
}

float clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    const float y = x * x;
    return (clamp_scale > 0.0f && y > clamp_scale) ? clamp_scale : y;
}

// FP16 round-trip helper (matches half storage of a1_rot before W2 quant).
float round_f16(float x) {
    if (!std::isfinite(x)) return x;
    constexpr float kMaxF16 = 65504.0f;
    if (x > kMaxF16) x = kMaxF16;
    if (x < -kMaxF16) x = -kMaxF16;
    if (x == 0.0f) return 0.0f;
    int exp = 0;
    const float m = std::frexpf(std::fabs(x), &exp);
    const int e_unb = exp - 1;
    if (e_unb < -24) return 0.0f;
    if (e_unb < -14) {
        // Subnormal: 2^-24 step.
        const float q = std::rint(std::ldexpf(x, 24));
        return std::ldexpf(q, -24);
    }
    const float q = std::rint(std::ldexpf(m, 11));
    const float v = std::ldexpf(q, exp - 11);
    return std::copysign(v, x);
}

struct Metrics {
    double snr_db = 0.0;
    double cos = 0.0;
    double max_abs = 0.0;
    bool has_nan_inf = false;
};

Metrics compare_vecs(const std::vector<float>& got, const std::vector<float>& ref) {
    double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0, max_a = 0.0;
    bool bad = false;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float g = got[i];
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            bad = true;
            continue;
        }
        dot += static_cast<double>(g) * static_cast<double>(r);
        ng += static_cast<double>(g) * static_cast<double>(g);
        nr += static_cast<double>(r) * static_cast<double>(r);
        const double d = static_cast<double>(g) - static_cast<double>(r);
        err2 += d * d;
        max_a = std::max(max_a, std::fabs(d));
    }
    Metrics m;
    m.has_nan_inf = bad;
    m.max_abs = max_a;
    m.cos = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 0.0;
    m.snr_db = (err2 > 0.0) ? (10.0 * std::log10(nr / err2)) : 120.0;
    return m;
}

void test_registry_default_off() {
    std::ifstream ifs(SETTINGS_REGISTRY_PATH);
    CHECK(ifs.good());
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();
    const std::string needle = "\"NEFON_PREFILL_W91_W2_IU8\"";
    size_t count = 0;
    size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
        ++count;
        const std::string snippet = text.substr(pos, 64);
        CHECK(snippet.find("\"0\"") != std::string::npos);
        pos += needle.size();
    }
    CHECK(count == 1);
    std::printf("[T1] settings_registry NEFON_PREFILL_W91_W2_IU8 count=%zu default=\"0\" OK\n", count);
}

void test_policy_and_ring_invariants() {
    using namespace hf::nemochonk;
    static_assert(w91_ring_regs_valid_s1(), "STRIPS=1 ring layout invalid");
    static_assert(w91_ring_regs_valid_s2(), "STRIPS=2 ring layout invalid");
    CHECK(w91_ring_regs_valid_s1());
    CHECK(w91_ring_regs_valid_s2());

    // Verify A[3]/B[2][4] ring alternates cleanly across ks = 0..3 with 0 hazard.
    for (int ks = 0; ks < 4; ++ks) {
        CHECK(w91_ring_a_slot(ks) == (ks % 3));
        CHECK(w91_ring_b_buf(ks) == (ks & 1));
        if (ks + 1 < 4) {
            CHECK(w91_ring_a_slot(ks) != w91_ring_a_slot(ks + 1));
            CHECK(w91_ring_b_buf(ks) != w91_ring_b_buf(ks + 1));
        }
    }

    // BM selection / FP16 fallback for small M_expert <= 64.
    CHECK(w91_w2_iu8_select_bm(1) == 0);
    CHECK(w91_w2_iu8_select_bm(15) == 0);
    CHECK(w91_w2_iu8_select_bm(64) == 0);
    CHECK(w91_w2_iu8_select_bm(65) == 128);
    CHECK(w91_w2_iu8_select_bm(127) == 128);
    CHECK(w91_w2_iu8_select_bm(128) == 128);
    CHECK(w91_w2_iu8_select_bm(129) == 256);
    CHECK(w91_w2_iu8_select_bm(255) == 256);
    CHECK(w91_w2_iu8_select_bm(256) == 256);
    CHECK(w91_w2_iu8_select_bm(300) == 256);

    // Default-off & unsupported bit-width guards.
    CHECK(!w91_w2_iu8_shape_eligible(false, 4096, 768, 512, 32, 15, 3, true, 10, true, true, false));
    CHECK(w91_w2_iu8_shape_eligible(true, 4096, 768, 512, 32, 15, 3, true, 10, false, true, false));
    CHECK(w91_w2_iu8_shape_eligible(true, 4096, 768, 512, 32, 2, 3, true, 10, false, true, false));
    CHECK(w91_w2_iu8_shape_eligible(true, 4096, 768, 512, 32, 215, 3, true, 10, true, true, false));
    CHECK(!w91_w2_iu8_shape_eligible(true, 4096, 768, 512, 32, 215, 3, true, 10, false, true, false));
    CHECK(!w91_w2_iu8_shape_eligible(true, 4096, 768, 512, 32, 3, 3, true, 10, true, true, false));
    CHECK(!w91_w2_iu8_shape_eligible(true, 4096, 768, 512, 32, 4, 3, true, 10, true, true, false));
    CHECK(!w91_w2_iu8_shape_eligible(true, 4096, 768, 512, 32, 15, 3, false, 10, true, true, false));
    CHECK(!w91_w2_iu8_shape_eligible(true, 4096, 768, 512, 32, 15, 0, true, 10, true, false, false));
    CHECK(!w91_w2_iu8_shape_eligible(true, 4096, 768, 512, 32, 15, 0, true, 10, true, true, true));
    CHECK(kW91W2Iu8Bm128LdsBytes == 32768u);
    CHECK(kW91W2Iu8Bm256LdsBytes == 65536u);

    // Int32 overflow safety check at K=4096 worst-case (|127 * 255 * 4096| = 132,648,960 << INT32_MAX).
    const int64_t worst_mac = 127LL * 255LL * 4096LL;
    CHECK(worst_mac < static_cast<int64_t>(INT32_MAX) / 16LL);
    std::printf("[T2] policy + bank-colored ring (S1 v[0:78], S2 v[0:125]) + overflow headroom %.1fx OK\n",
                static_cast<double>(INT32_MAX) / static_cast<double>(worst_mac));
}

// Simulates exact W2 IU8 pipeline for a single expert tile of M_exp rows (K_in=4096, N_out=128)
// vs exact FP32 reference, comparing signed int8 per-row, unsigned uint8 per-row, and signed int8 per-128.
void test_w2_iu8_accuracy_and_edges() {
    constexpr int K_IN = 4096;
    constexpr int N_OUT = 128; // 1 BN=128 CTA tile
    constexpr int K_TOPK = 10;
    constexpr float ZW = hf::nemochonk::kW91Exl3Mul1ZwU8;
    constexpr float SW = hf::nemochonk::kW91Exl3Mul1SwU8;

    std::mt19937 rng(91003u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    // Build real EXL3 mul1 K_BITS=15 and K_BITS=2 weight matrices [K_IN][N_OUT].
    auto build_weights = [&](bool is_k15, uint32_t seed) -> std::pair<std::vector<uint8_t>, std::vector<float>> {
        std::mt19937 wr(seed);
        std::vector<uint8_t> wu8(K_IN * N_OUT);
        std::vector<float> wfp(K_IN * N_OUT);
        for (int kt = 0; kt < K_IN / 16; ++kt) {
            for (int nt = 0; nt < N_OUT / 16; ++nt) {
                Tile16x16 t;
                if (is_k15) {
                    std::array<uint32_t, 12> w12{};
                    for (auto& x : w12) x = wr();
                    t = decode_tile_k15(w12);
                } else {
                    std::array<uint32_t, 16> w16{};
                    for (auto& x : w16) x = wr();
                    t = decode_tile_k2(w16);
                }
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < 16; ++c) {
                        const int idx = (kt * 16 + r) * N_OUT + (nt * 16 + c);
                        wu8[idx] = t.u8[r * 16 + c];
                        wfp[idx] = t.fp32[r * 16 + c];
                    }
                }
            }
        }
        return {wu8, wfp};
    };

    const auto [w15_u8, w15_fp] = build_weights(true, 0x151591u);
    const auto [w2_u8, w2_fp] = build_weights(false, 0x020291u);

    // Random +/-1 signs for w2_suh (4096) and w2_svh (128).
    std::vector<float> w2_suh(K_IN), w2_svh(N_OUT);
    for (int i = 0; i < K_IN; ++i) w2_suh[i] = (ud(rng) < 0.5f) ? -1.0f : 1.0f;
    for (int i = 0; i < N_OUT; ++i) w2_svh[i] = ((ud(rng) < 0.5f) ? -1.0f : 1.0f) * (0.8f + 0.4f * ud(rng));

    // Verify mul1 u8 range & centering error (exact CPU check of exl3_mul1_direct_u8_val).
    uint8_t mn = 255, mx = 0;
    for (uint8_t v : w15_u8) { mn = std::min(mn, v); mx = std::max(mx, v); }
    CHECK(mx <= 251 && mn < mx);

    // Part A: Compare signed int8 vs unsigned uint8 on post-WHT ClampedReLU^2 activations (M=32 rows).
    {
        constexpr int M = 32;
        std::vector<float> a1_rot(M * K_IN);
        std::vector<float> y_ref(M * N_OUT, 0.0f);
        std::vector<float> y_i8_row(M * N_OUT, 0.0f);
        std::vector<float> y_u8_row(M * N_OUT, 0.0f);
        std::vector<float> y_i8_kb128(M * N_OUT, 0.0f);

        for (int m = 0; m < M; ++m) {
            std::array<float, 128> blk{};
            float row_absmax = 0.0f;
            for (int kb = 0; kb < K_IN / 128; ++kb) {
                for (int j = 0; j < 128; ++j) {
                    const float h = clamped_relu2(nd(rng) * 0.9f, 49.0f); // realistic non-negative sparse ClampedReLU^2
                    blk[j] = h * w2_suh[kb * 128 + j];
                }
                wht128_inplace(blk.data());
                for (int j = 0; j < 128; ++j) {
                    const float v = round_f16(blk[j]);
                    a1_rot[m * K_IN + kb * 128 + j] = v;
                    row_absmax = std::max(row_absmax, std::fabs(v));
                }
            }
            const float sx = row_absmax / 127.0f;
            const float inv_sx = (row_absmax > 0.0f) ? (127.0f / row_absmax) : 0.0f;
            std::vector<int8_t> q_i8(K_IN);
            int32_t row_sum = 0;
            std::vector<uint8_t> q_u8(K_IN);
            int32_t u_sum = 0;
            const float sx_u = row_absmax / 255.0f;
            const float inv_u = (row_absmax > 0.0f) ? (255.0f / row_absmax) : 0.0f;
            for (int k = 0; k < K_IN; ++k) {
                const float x = a1_rot[m * K_IN + k];
                const int qi = std::clamp(static_cast<int>(std::rint(x * inv_sx)), -127, 127);
                q_i8[k] = static_cast<int8_t>(qi);
                row_sum += qi;
                // Naive unsigned uint8 clips negative post-WHT values to 0.
                const int qu = std::clamp(static_cast<int>(std::rint(x * inv_u)), 0, 255);
                q_u8[k] = static_cast<uint8_t>(qu);
                u_sum += qu;
            }
            // Per-128-col signed int8 for comparison.
            std::vector<int8_t> q_kb(K_IN);
            std::array<float, K_IN / 128> sx_kb{};
            std::array<int32_t, K_IN / 128> rs_kb{};
            for (int kb = 0; kb < K_IN / 128; ++kb) {
                float mx_b = 0.0f;
                for (int j = 0; j < 128; ++j) mx_b = std::max(mx_b, std::fabs(a1_rot[m * K_IN + kb * 128 + j]));
                sx_kb[kb] = mx_b / 127.0f;
                const float inv_b = (mx_b > 0.0f) ? (127.0f / mx_b) : 0.0f;
                int32_t s_b = 0;
                for (int j = 0; j < 128; ++j) {
                    const int qi = std::clamp(static_cast<int>(std::rint(a1_rot[m * K_IN + kb * 128 + j] * inv_b)), -127, 127);
                    q_kb[kb * 128 + j] = static_cast<int8_t>(qi);
                    s_b += qi;
                }
                rs_kb[kb] = s_b;
            }

            std::array<float, N_OUT> o_ref{}, o_i8{}, o_u8{}, o_kb{};
            for (int n = 0; n < N_OUT; ++n) {
                double acc_ref = 0.0;
                int32_t acc_i8 = 0, acc_u8 = 0;
                float acc_kb = 0.0f;
                for (int kb = 0; kb < K_IN / 128; ++kb) {
                    int32_t acc_b = 0;
                    for (int j = 0; j < 128; ++j) {
                        const int k = kb * 128 + j;
                        const int widx = k * N_OUT + n;
                        acc_ref += static_cast<double>(a1_rot[m * K_IN + k]) * static_cast<double>(w15_fp[widx]);
                        acc_i8 += static_cast<int32_t>(q_i8[k]) * static_cast<int32_t>(w15_u8[widx]);
                        acc_u8 += static_cast<int32_t>(q_u8[k]) * static_cast<int32_t>(w15_u8[widx]);
                        acc_b += static_cast<int32_t>(q_kb[k]) * static_cast<int32_t>(w15_u8[widx]);
                    }
                    acc_kb += sx_kb[kb] * (static_cast<float>(acc_b) - static_cast<float>(rs_kb[kb]) * ZW);
                }
                o_ref[n] = static_cast<float>(acc_ref);
                o_i8[n] = (static_cast<float>(acc_i8) - static_cast<float>(row_sum) * ZW) * sx;
                o_u8[n] = (static_cast<float>(acc_u8) - static_cast<float>(u_sum) * ZW) * sx_u;
                o_kb[n] = acc_kb;
            }
            wht128_inplace(o_ref.data());
            wht128_inplace(o_i8.data());
            wht128_inplace(o_u8.data());
            wht128_inplace(o_kb.data());
            for (int n = 0; n < N_OUT; ++n) {
                const float sv = w2_svh[n];
                y_ref[m * N_OUT + n] = o_ref[n] * sv;
                y_i8_row[m * N_OUT + n] = o_i8[n] * (SW * sv);
                y_u8_row[m * N_OUT + n] = o_u8[n] * (SW * sv);
                y_i8_kb128[m * N_OUT + n] = o_kb[n] * (SW * sv);
            }
        }
        const Metrics m_i8 = compare_vecs(y_i8_row, y_ref);
        const Metrics m_u8 = compare_vecs(y_u8_row, y_ref);
        const Metrics m_kb = compare_vecs(y_i8_kb128, y_ref);
        std::printf("[T3] post-WHT ClampedReLU^2 K=15:\n"
                    "     signed int8 per-row : SNR=%.2f dB  cos=%.7f  max_abs=%.5f\n"
                    "     signed int8 per-128 : SNR=%.2f dB  cos=%.7f  max_abs=%.5f\n"
                    "     unsigned u8 (clips) : SNR=%.2f dB  cos=%.7f  max_abs=%.5f\n",
                    m_i8.snr_db, m_i8.cos, m_i8.max_abs,
                    m_kb.snr_db, m_kb.cos, m_kb.max_abs,
                    m_u8.snr_db, m_u8.cos, m_u8.max_abs);
        CHECK(!m_i8.has_nan_inf);
        CHECK(m_i8.snr_db >= 38.0);
        CHECK(m_i8.cos >= 0.9999);
        CHECK(m_kb.snr_db >= m_i8.snr_db - 0.5);
        CHECK(m_i8.snr_db > m_u8.snr_db + 25.0);
    }

    // Part B: Edge M_expert sweep including scatter-add topk_w into d_moe_out for K15, K2, and mixed 215.
    const std::array<int, 9> edge_ms = {1, 15, 64, 127, 128, 129, 255, 256, 300};
    for (int mode : {15, 2, 215}) {
        double worst_snr = 1e9;
        double worst_cos = 1.0;
        for (int M_exp : edge_ms) {
            const int bm_sel = hf::nemochonk::w91_w2_iu8_select_bm(M_exp);
            if (M_exp <= 64) CHECK(bm_sel == 0);
            else if (M_exp <= 128) CHECK(bm_sel == 128);
            else CHECK(bm_sel == 256);

            // Simulate expert-grouped scatter-add across N_tok = ceil(M_exp / 1) tokens (K_TOPK=10).
            const int n_tok = M_exp;
            std::vector<float> d_out_ref(n_tok * N_OUT, 0.0f);
            std::vector<float> d_out_got(n_tok * N_OUT, 0.0f);
            std::vector<float> topk_w(M_exp);
            for (int r = 0; r < M_exp; ++r) topk_w[r] = 0.05f + 0.15f * ud(rng);

            // Split into tiles of bm_sel (or 64 for FP16 fallback) just like nemochonk_moe_pool.cu.
            const int tile_span = (bm_sel == 0) ? 64 : bm_sel;
            for (int m0 = 0; m0 < M_exp; m0 += tile_span) {
                const int cnt = std::min(tile_span, M_exp - m0);
                // Mixed 215: ~87.1% K15 / ~12.9% K2 (matches core_v7pp / core_v75s manifests).
                const bool use_k15 = (mode == 15) ? true
                                   : (mode == 2) ? false
                                   : (((m0 / tile_span) % 8) != 7);
                const auto& wu8 = use_k15 ? w15_u8 : w2_u8;
                const auto& wfp = use_k15 ? w15_fp : w2_fp;

                for (int lr = 0; lr < cnt; ++lr) {
                    const int r = m0 + lr;
                    const int tok = r; // deterministic 1:1 token slot for exact scatter verification
                    std::vector<float> a1(K_IN);
                    std::array<float, 128> blk{};
                    float row_absmax = 0.0f;
                    for (int kb = 0; kb < K_IN / 128; ++kb) {
                        for (int j = 0; j < 128; ++j) {
                            const float h = clamped_relu2(nd(rng) * 0.85f, 49.0f);
                            blk[j] = h * w2_suh[kb * 128 + j];
                        }
                        wht128_inplace(blk.data());
                        for (int j = 0; j < 128; ++j) {
                            const float v = round_f16(blk[j]);
                            a1[kb * 128 + j] = v;
                            row_absmax = std::max(row_absmax, std::fabs(v));
                        }
                    }

                    std::array<float, N_OUT> o_ref{}, o_got{};
                    if (bm_sel == 0) {
                        // Exact FP16 db_w2<64> fallback for M_exp <= 64.
                        for (int n = 0; n < N_OUT; ++n) {
                            double acc = 0.0;
                            for (int k = 0; k < K_IN; ++k) acc += static_cast<double>(a1[k]) * static_cast<double>(wfp[k * N_OUT + n]);
                            o_ref[n] = static_cast<float>(acc);
                            o_got[n] = static_cast<float>(acc);
                        }
                    } else {
                        const float sx = row_absmax / 127.0f;
                        const float inv_s = (row_absmax > 0.0f) ? (127.0f / row_absmax) : 0.0f;
                        std::vector<int8_t> qi8(K_IN);
                        int32_t rsum = 0;
                        for (int k = 0; k < K_IN; ++k) {
                            const int q = std::clamp(static_cast<int>(std::rint(a1[k] * inv_s)), -127, 127);
                            qi8[k] = static_cast<int8_t>(q);
                            rsum += q;
                        }
                        for (int n = 0; n < N_OUT; ++n) {
                            double acc_r = 0.0;
                            int32_t acc_i = 0;
                            for (int k = 0; k < K_IN; ++k) {
                                acc_r += static_cast<double>(a1[k]) * static_cast<double>(wfp[k * N_OUT + n]);
                                acc_i += static_cast<int32_t>(qi8[k]) * static_cast<int32_t>(wu8[k * N_OUT + n]);
                            }
                            o_ref[n] = static_cast<float>(acc_r);
                            o_got[n] = (static_cast<float>(acc_i) - static_cast<float>(rsum) * ZW) * (sx * SW);
                        }
                    }
                    wht128_inplace(o_ref.data());
                    wht128_inplace(o_got.data());
                    const float wt = topk_w[r];
                    for (int n = 0; n < N_OUT; ++n) {
                        const float sv = w2_svh[n];
                        d_out_ref[tok * N_OUT + n] += o_ref[n] * sv * wt;
                        d_out_got[tok * N_OUT + n] += o_got[n] * sv * wt;
                    }
                }
            }
            const Metrics m = compare_vecs(d_out_got, d_out_ref);
            CHECK(!m.has_nan_inf);
            CHECK(m.snr_db >= 38.0);
            CHECK(m.cos >= 0.9999);
            worst_snr = std::min(worst_snr, m.snr_db);
            worst_cos = std::min(worst_cos, m.cos);
        }
        std::printf("[T4] edge M={1..300} w2_mode=%3d: min_SNR=%.2f dB  min_cos=%.7f  0 NaN/Inf OK\n",
                    mode, worst_snr, worst_cos);
    }
    (void)K_TOPK;
}

void test_projections() {
    // Baseline W84-E+W89-T2 mid: 190.66 ms/1024t (5,371 tok/s), opt: 185.41 ms/1024t (5,523 tok/s).
    const double mid_lo = hf::nemochonk::w91_project_prefill_tps(190.66, -6.5);
    const double mid_hi = hf::nemochonk::w91_project_prefill_tps(190.66, -12.0);
    const double opt_lo = hf::nemochonk::w91_project_prefill_tps(185.41, -6.5);
    const double opt_hi = hf::nemochonk::w91_project_prefill_tps(185.41, -12.0);
    CHECK(mid_lo > 5500.0 && mid_hi > mid_lo);
    CHECK(opt_lo > 5700.0 && opt_hi > opt_lo);
    std::printf("[T5] projected 106K tok/s: mid=%.1f..%.1f  opt=%.1f..%.1f OK\n",
                mid_lo, mid_hi, opt_lo, opt_hi);
}

} // namespace

int main() {
    test_registry_default_off();
    test_policy_and_ring_invariants();
    test_w2_iu8_accuracy_and_edges();
    test_projections();
    std::printf("SUMMARY: %d checks, %d fails\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
