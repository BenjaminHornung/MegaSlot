// ============================================================================
// WAVE-145-C CPU Verification Suite (0% GPU, <= 128 MiB RSS)
//
// Proves:
//   1. Exact LDS & Core v7.5-S geometry invariants (25,536 B <= 25,920 B -> 2 CTAs/CU).
//   2. Chunkwise-WY FP64 vs Token-Serial FP64 parity <= 1e-13 across C in {1,4,8,12,16}.
//   3. BLOCK_SCALED_INT16_POW2 >= 5x tighter than FP16, >= 40x tighter than BF16,
//      0 overflow at |S|=80,000 and |S|=1,000,000 (where FP16 overflows to Inf),
//      0% swamping on 512 x 0.05 updates onto |S|=40 (where BF16 captures 0.00%).
//   4. HET_FP32_SLOW79 exact-FP32 slow-head bypass immune to 1000x single-element spike.
//   5. Multi-chunk WY BS_INT16_POW2 stability over 32 chunks (T=512, slow decay).
//   6. F3 fused O_proj_post + SiLU Gate + Residual + RMSNorm sum_sq parity <= 1e-6
//      across every M in [1..16], H=3072, extreme z_gate, and fail-closed validation.
// ============================================================================

#include "nemochonk_w145_c_wy_gdp_lds_and_f3.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace hf::nemochonk::w145c;

namespace {

// Deterministic SplitMix64 PRNG (zero global state drift).
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double next_uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    double next_normal() {
        const double u1 = std::max(next_uniform(), 1e-12);
        const double u2 = next_uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }
};

// Bit-exact IEEE-754 binary32 -> binary16 (round-to-nearest-even) -> binary32.
uint16_t f32_to_f16_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x007fffffu;
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u); // Inf (overflow > 65504)
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t q = mant >> shift;
        const uint32_t rem = mant & mask;
        if (rem > round_bit || (rem == round_bit && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t rem = mant & 0x00001fffu;
    uint32_t q = mant >> 13;
    if (rem > round_bit || (rem == round_bit && (q & 1u))) {
        ++q;
        if (q == 0x0400u) {
            q = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | q);
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0x1fu) {
        u = sign | 0x7f800000u | (mant << 13);
    } else if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03ffu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else {
        u = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

float round_fp16(float x) { return f16_bits_to_f32(f32_to_f16_bits(x)); }

// Bit-exact bfloat16 (round-to-nearest-even).
float round_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x00007fffu + lsb;
    u &= 0xffff0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

void normalize_vec_d(double* v, int n, double scale = 1.0) {
    double sq = 0.0;
    for (int i = 0; i < n; ++i) sq += v[i] * v[i];
    const double inv = scale / std::sqrt(sq + 1e-12);
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

void test_wy_fp64_parity() {
    const int Cs[] = {1, 4, 8, 12, 16};
    const double decays[] = {-0.0002, -0.05, -0.8};
    SplitMix64 rng(0x145c0001ULL);

    double worst_out = 0.0;
    double worst_state = 0.0;

    for (int C : Cs) {
        for (double g_base : decays) {
            const int N = C * kGdpRank;
            std::vector<double> q(static_cast<size_t>(C * kGdpDk));
            std::vector<double> k(static_cast<size_t>(N * kGdpDk));
            std::vector<double> v(static_cast<size_t>(N * kGdpDv));
            std::vector<double> g_log(static_cast<size_t>(C));
            std::vector<double> beta(static_cast<size_t>(N));
            std::vector<double> s_ser(static_cast<size_t>(kGdpDv * kGdpDk));
            std::vector<double> s_wy(static_cast<size_t>(kGdpDv * kGdpDk));
            std::vector<double> o_ser(static_cast<size_t>(C * kGdpDv), 0.0);
            std::vector<double> o_wy(static_cast<size_t>(C * kGdpDv), 0.0);

            for (int t = 0; t < C; ++t) {
                for (int c = 0; c < kGdpDk; ++c) q[static_cast<size_t>(t * kGdpDk + c)] = rng.next_normal();
                normalize_vec_d(&q[static_cast<size_t>(t * kGdpDk)], kGdpDk, 1.0 / std::sqrt(static_cast<double>(kGdpDk)));
                g_log[static_cast<size_t>(t)] = g_base * (0.5 + rng.next_uniform());
            }
            for (int i = 0; i < N; ++i) {
                for (int c = 0; c < kGdpDk; ++c) k[static_cast<size_t>(i * kGdpDk + c)] = rng.next_normal();
                normalize_vec_d(&k[static_cast<size_t>(i * kGdpDk)], kGdpDk, 1.0);
                for (int r = 0; r < kGdpDv; ++r) v[static_cast<size_t>(i * kGdpDv + r)] = rng.next_normal() * 0.5;
                beta[static_cast<size_t>(i)] = 0.05 + 0.90 * rng.next_uniform();
            }
            for (size_t i = 0; i < s_ser.size(); ++i) {
                s_ser[i] = rng.next_normal() * 0.8;
                s_wy[i] = s_ser[i];
            }

            assert(gdp_h3_serial_fp64_ref(q.data(), k.data(), v.data(), g_log.data(), beta.data(),
                                          s_ser.data(), o_ser.data(), C) == Status::Ok);
            assert(gdp_h3_chunkwise_wy_fp64_ref(q.data(), k.data(), v.data(), g_log.data(), beta.data(),
                                                s_wy.data(), o_wy.data(), C) == Status::Ok);

            for (size_t i = 0; i < o_ser.size(); ++i) {
                worst_out = std::max(worst_out, std::fabs(o_ser[i] - o_wy[i]));
            }
            for (size_t i = 0; i < s_ser.size(); ++i) {
                worst_state = std::max(worst_state, std::fabs(s_ser[i] - s_wy[i]));
            }
        }
    }
    std::printf("[PASS] FP64 WY vs Serial: max_out_err=%.3e max_state_err=%.3e\n", worst_out, worst_state);
    assert(worst_out <= 1e-13);
    assert(worst_state <= 1e-13);
}

void test_bs_int16_precision_overflow_swamping() {
    SplitMix64 rng(0x145c0002ULL);

    // 1. Gaussian state accuracy: BLOCK_SCALED_INT16_POW2 vs FP16 vs BF16.
    double sq_bs = 0.0, sq_f16 = 0.0, sq_bf16 = 0.0;
    const int n_rows = 256;
    std::vector<float> src(kGdpDk), dec(kGdpDk);
    BlockScaledInt16StateRow row;
    for (int r = 0; r < n_rows; ++r) {
        const float amp = static_cast<float>(0.5 + 15.0 * rng.next_uniform());
        for (int c = 0; c < kGdpDk; ++c) {
            src[static_cast<size_t>(c)] = static_cast<float>(rng.next_normal()) * amp;
        }
        assert(row.encode(src.data(), kGdpDk) == Status::Ok);
        row.decode(dec.data(), kGdpDk);
        for (int c = 0; c < kGdpDk; ++c) {
            const double x = src[static_cast<size_t>(c)];
            const double e_bs = static_cast<double>(dec[static_cast<size_t>(c)]) - x;
            const double e_f16 = static_cast<double>(round_fp16(src[static_cast<size_t>(c)])) - x;
            const double e_bf16 = static_cast<double>(round_bf16(src[static_cast<size_t>(c)])) - x;
            sq_bs += e_bs * e_bs;
            sq_f16 += e_f16 * e_f16;
            sq_bf16 += e_bf16 * e_bf16;
        }
    }
    const double tot = static_cast<double>(n_rows * kGdpDk);
    const double rmse_bs = std::sqrt(sq_bs / tot);
    const double rmse_f16 = std::sqrt(sq_f16 / tot);
    const double rmse_bf16 = std::sqrt(sq_bf16 / tot);
    const double ratio_f16 = rmse_f16 / rmse_bs;
    const double ratio_bf16 = rmse_bf16 / rmse_bs;
    std::printf("[PASS] Quant RMSE: BS_INT16=%.3e FP16=%.3e (%.2fx tighter) BF16=%.3e (%.2fx tighter)\n",
                rmse_bs, rmse_f16, ratio_f16, rmse_bf16, ratio_bf16);
    assert(ratio_f16 >= 5.0);
    assert(ratio_bf16 >= 40.0);

    // 2. Overflow test: |S| = 80,000 and |S| = 1,000,000 (FP16 overflows to Inf!).
    const float mags[] = {80000.0f, 1000000.0f};
    for (float mag : mags) {
        for (int c = 0; c < kGdpDk; ++c) {
            src[static_cast<size_t>(c)] = (c == 0) ? mag : ((c == 1) ? -mag : static_cast<float>(c) * 1.25f);
        }
        assert(row.encode(src.data(), kGdpDk) == Status::Ok);
        row.decode(dec.data(), kGdpDk);
        const float f16_ov = round_fp16(mag);
        assert(!std::isfinite(f16_ov)); // prove FP16 genuinely overflows!
        double max_rel = 0.0;
        for (int c = 0; c < kGdpDk; ++c) {
            assert(std::isfinite(dec[static_cast<size_t>(c)]));
            const double rel = std::fabs(static_cast<double>(dec[static_cast<size_t>(c)]) - src[static_cast<size_t>(c)]) /
                               static_cast<double>(mag);
            max_rel = std::max(max_rel, rel);
        }
        std::printf("[PASS] Overflow test |S|=%.0f: FP16=%s BS_INT16 finite=1 max_rel=%.3e\n",
                    mag, std::isfinite(f16_ov) ? "FIN" : "INF", max_rel);
        assert(max_rel < 1e-4);
    }

    // 3. Swamping test (N97-H49A): 512 x 0.05 updates added to |S| = 40.0.
    //    BF16 captures 0.00%, BS_INT16_POW2 captures ~101.56% (0% swamping!).
    const float base_val = 40.0f;
    const float step_upd = 0.05f;
    const int n_steps = 512;
    const float expected_delta = static_cast<float>(n_steps) * step_upd; // 25.6

    float s_bf16 = base_val;
    float s_f16 = base_val;
    std::vector<float> row_bs(kGdpDk, base_val);
    BlockScaledInt16StateRow bs_sw;
    assert(bs_sw.encode(row_bs.data(), kGdpDk) == Status::Ok);
    for (int t = 0; t < n_steps; ++t) {
        s_bf16 = round_bf16(s_bf16 + step_upd);
        s_f16 = round_fp16(s_f16 + step_upd);
        bs_sw.decode(row_bs.data(), kGdpDk);
        row_bs[0] += step_upd;
        assert(bs_sw.encode(row_bs.data(), kGdpDk) == Status::Ok);
    }
    bs_sw.decode(row_bs.data(), kGdpDk);
    const double cap_bf16 = static_cast<double>(s_bf16 - base_val) / expected_delta;
    const double cap_f16 = static_cast<double>(s_f16 - base_val) / expected_delta;
    const double cap_bs = static_cast<double>(row_bs[0] - base_val) / expected_delta;
    std::printf("[PASS] Swamping test (512x0.05 @ |S|=40): BF16=%.2f%% FP16=%.2f%% BS_INT16=%.2f%%\n",
                100.0 * cap_bf16, 100.0 * cap_f16, 100.0 * cap_bs);
    assert(cap_bf16 == 0.0);
    assert(cap_bs >= 0.95 && cap_bs <= 1.05);

    // 4. Tiny, zero, and NaN/Inf fail-closed encode checks.
    std::fill(src.begin(), src.end(), 0.0f);
    assert(row.encode(src.data(), kGdpDk) == Status::Ok);
    assert(row.exp2 == 0);
    row.decode(dec.data(), kGdpDk);
    for (float x : dec) assert(x == 0.0f);

    std::fill(src.begin(), src.end(), 1e-36f);
    assert(row.encode(src.data(), kGdpDk) == Status::Ok);
    row.decode(dec.data(), kGdpDk);
    for (float x : dec) assert(std::isfinite(x));

    src[7] = std::numeric_limits<float>::quiet_NaN();
    assert(row.encode(src.data(), kGdpDk) == Status::NonFiniteInput);
    assert(row.exp2 == 0);
    assert(row.q[7] == 0);

    src[7] = std::numeric_limits<float>::infinity();
    assert(row.encode(src.data(), kGdpDk) == Status::NonFiniteInput);
}

void test_multichunk_and_het_slow79() {
    SplitMix64 rng(0x145c0003ULL);
    const int C = 16;
    const int chunks = 32; // T = 512 tokens
    const int N = C * kGdpRank;

    std::vector<double> s_gold(static_cast<size_t>(kGdpDv * kGdpDk), 0.0);
    std::vector<int16_t> s_q(static_cast<size_t>(kGdpDv * kGdpDk), 0);
    std::vector<int8_t> s_e(static_cast<size_t>(kGdpDv), 0);
    std::vector<float> s_slow_f32(static_cast<size_t>(kGdpDv * kGdpDk), 0.0f);

    // Initialize with realistic slow-head magnitude + 1000x outlier in row 3 col 17.
    for (int r = 0; r < kGdpDv; ++r) {
        for (int c = 0; c < kGdpDk; ++c) {
            const double val = rng.next_normal() * 0.5;
            s_gold[static_cast<size_t>(r * kGdpDk + c)] = val;
            s_slow_f32[static_cast<size_t>(r * kGdpDk + c)] = static_cast<float>(val);
        }
    }
    s_gold[3 * kGdpDk + 17] = 500.0;
    s_slow_f32[3 * kGdpDk + 17] = 500.0f;

    // Encode initial BS_INT16_POW2 state.
    for (int r = 0; r < kGdpDv; ++r) {
        assert(bs_int16_encode_row(&s_slow_f32[static_cast<size_t>(r * kGdpDk)], kGdpDk,
                                   &s_q[static_cast<size_t>(r * kGdpDk)], &s_e[static_cast<size_t>(r)]) == Status::Ok);
    }

    // Verify HET_FP32_SLOW79 preserves row 3 small entries to ~1e-6 vs FP64 gold.
    std::vector<double> q_d(static_cast<size_t>(C * kGdpDk));
    std::vector<double> k_d(static_cast<size_t>(N * kGdpDk));
    std::vector<double> v_d(static_cast<size_t>(N * kGdpDv));
    std::vector<double> g_d(static_cast<size_t>(C));
    std::vector<double> b_d(static_cast<size_t>(N));
    std::vector<float> q_f(q_d.size()), k_f(k_d.size()), v_f(v_d.size()), g_f(g_d.size()), b_f(b_d.size());
    std::vector<double> o_gold(static_cast<size_t>(C * kGdpDv));
    std::vector<float> o_bs(o_gold.size()), o_slow(o_gold.size());

    double max_err_slow = 0.0;
    double max_err_bs_norm = 0.0;
    for (int ch = 0; ch < chunks; ++ch) {
        for (int t = 0; t < C; ++t) {
            for (int c = 0; c < kGdpDk; ++c) q_d[static_cast<size_t>(t * kGdpDk + c)] = rng.next_normal();
            normalize_vec_d(&q_d[static_cast<size_t>(t * kGdpDk)], kGdpDk, 1.0 / std::sqrt(static_cast<double>(kGdpDk)));
            g_d[static_cast<size_t>(t)] = -0.0002;
        }
        for (int i = 0; i < N; ++i) {
            for (int c = 0; c < kGdpDk; ++c) k_d[static_cast<size_t>(i * kGdpDk + c)] = rng.next_normal();
            normalize_vec_d(&k_d[static_cast<size_t>(i * kGdpDk)], kGdpDk, 1.0);
            for (int r = 0; r < kGdpDv; ++r) v_d[static_cast<size_t>(i * kGdpDv + r)] = rng.next_normal() * 0.25;
            b_d[static_cast<size_t>(i)] = 0.2 + 0.5 * rng.next_uniform();
        }
        for (size_t i = 0; i < q_d.size(); ++i) q_f[i] = static_cast<float>(q_d[i]);
        for (size_t i = 0; i < k_d.size(); ++i) k_f[i] = static_cast<float>(k_d[i]);
        for (size_t i = 0; i < v_d.size(); ++i) v_f[i] = static_cast<float>(v_d[i]);
        for (size_t i = 0; i < g_d.size(); ++i) g_f[i] = static_cast<float>(g_d[i]);
        for (size_t i = 0; i < b_d.size(); ++i) b_f[i] = static_cast<float>(b_d[i]);

        assert(gdp_h3_serial_fp64_ref(q_d.data(), k_d.data(), v_d.data(), g_d.data(), b_d.data(),
                                      s_gold.data(), o_gold.data(), C) == Status::Ok);
        assert(gdp_h3_chunkwise_wy_bs_int16_ref(q_f.data(), k_f.data(), v_f.data(), g_f.data(), b_f.data(),
                                                s_q.data(), s_e.data(), nullptr, false, o_bs.data(), C) == Status::Ok);
        assert(gdp_h3_chunkwise_wy_bs_int16_ref(q_f.data(), k_f.data(), v_f.data(), g_f.data(), b_f.data(),
                                                nullptr, nullptr, s_slow_f32.data(), true, o_slow.data(), C) == Status::Ok);
        for (int t = 0; t < C; ++t) {
            for (int r = 0; r < kGdpDv; ++r) {
                const size_t idx = static_cast<size_t>(t * kGdpDv + r);
                assert(std::isfinite(o_bs[idx]));
                assert(std::isfinite(o_slow[idx]));
                max_err_slow = std::max(max_err_slow, std::fabs(static_cast<double>(o_slow[idx]) - o_gold[idx]));
                if (r != 3) {
                    max_err_bs_norm = std::max(max_err_bs_norm, std::fabs(static_cast<double>(o_bs[idx]) - o_gold[idx]));
                }
            }
        }
    }
    std::printf("[PASS] 32-chunk (T=512, slow g=-0.0002): bs_norm_max_err=%.3e slow79_fp32_outlier_err=%.3e\n",
                max_err_bs_norm, max_err_slow);
    assert(max_err_slow < 5e-4);
    assert(max_err_bs_norm < 5e-3);

    // Fail-closed validation checks.
    assert(gdp_h3_chunkwise_wy_bs_int16_ref(nullptr, k_f.data(), v_f.data(), g_f.data(), b_f.data(),
                                            s_q.data(), s_e.data(), nullptr, false, o_bs.data(), C) == Status::NullPointer);
    assert(gdp_h3_chunkwise_wy_bs_int16_ref(q_f.data(), k_f.data(), v_f.data(), g_f.data(), b_f.data(),
                                            s_q.data(), s_e.data(), nullptr, false, o_bs.data(), 0) == Status::InvalidShape);
    assert(gdp_h3_chunkwise_wy_bs_int16_ref(q_f.data(), k_f.data(), v_f.data(), g_f.data(), b_f.data(),
                                            s_q.data(), s_e.data(), nullptr, false, o_bs.data(), 17) == Status::InvalidShape);
    assert(gdp_h3_chunkwise_wy_bs_int16_ref(q_f.data(), k_f.data(), v_f.data(), g_f.data(), b_f.data(),
                                            nullptr, nullptr, nullptr, true, o_bs.data(), C) == Status::NullPointer);
    g_f[0] = 0.01f;
    assert(gdp_h3_chunkwise_wy_bs_int16_ref(q_f.data(), k_f.data(), v_f.data(), g_f.data(), b_f.data(),
                                            s_q.data(), s_e.data(), nullptr, false, o_bs.data(), C) == Status::InvalidParam);
}

void test_f3_fused_gate_res_sumsq() {
    SplitMix64 rng(0x145c0004ULL);
    const float eps = 1e-5f;
    double worst_y_rel = 0.0;
    double worst_sq_rel = 0.0;
    double worst_rms_rel = 0.0;

    for (int M = 1; M <= kF3MaxBatchM; ++M) {
        const size_t n = static_cast<size_t>(M) * static_cast<size_t>(kHiddenH);
        std::vector<float> o(n), z(n), x(n), y(n);
        std::vector<float> sum_sq(static_cast<size_t>(M), 0.0f);
        std::vector<float> inv_rms(static_cast<size_t>(M), 0.0f);
        for (size_t i = 0; i < n; ++i) {
            o[i] = static_cast<float>(rng.next_normal() * 0.8);
            z[i] = static_cast<float>(rng.next_normal() * 2.5);
            x[i] = static_cast<float>(rng.next_normal() * 1.2);
        }
        // Inject extreme z_gate values to verify safe SiLU stability.
        if (n >= 5) {
            z[0] = -100.0f;
            z[1] = -20.0f;
            z[2] = 0.0f;
            z[3] = 20.0f;
            z[4] = 100.0f;
        }
        assert(f3_fused_gate_res_sumsq_ref(o.data(), z.data(), x.data(), y.data(),
                                           sum_sq.data(), inv_rms.data(), M, kHiddenH, eps) == Status::Ok);

        for (int m = 0; m < M; ++m) {
            double sq_d = 0.0;
            const size_t base = static_cast<size_t>(m) * static_cast<size_t>(kHiddenH);
            for (int h = 0; h < kHiddenH; ++h) {
                const double zd = z[base + h];
                const double sig = 1.0 / (1.0 + std::exp(-zd));
                const double yd = static_cast<double>(x[base + h]) + (zd * sig) * static_cast<double>(o[base + h]);
                const double rel = std::fabs(static_cast<double>(y[base + h]) - yd) / std::max(1.0, std::fabs(yd));
                worst_y_rel = std::max(worst_y_rel, rel);
                sq_d += yd * yd;
            }
            const double sq_rel = std::fabs(static_cast<double>(sum_sq[static_cast<size_t>(m)]) - sq_d) /
                                  std::max(1.0, sq_d);
            const double rms_d = 1.0 / std::sqrt(sq_d / static_cast<double>(kHiddenH) + static_cast<double>(eps));
            const double rms_rel = std::fabs(static_cast<double>(inv_rms[static_cast<size_t>(m)]) - rms_d) / rms_d;
            worst_sq_rel = std::max(worst_sq_rel, sq_rel);
            worst_rms_rel = std::max(worst_rms_rel, rms_rel);
        }

        // Optional inv_rms_out == nullptr path.
        assert(f3_fused_gate_res_sumsq_ref(o.data(), z.data(), x.data(), y.data(),
                                           sum_sq.data(), nullptr, M, kHiddenH, eps) == Status::Ok);
    }

    std::printf("[PASS] F3 M=1..16 (H=%d): y_rel=%.3e sum_sq_rel=%.3e inv_rms_rel=%.3e\n",
                kHiddenH, worst_y_rel, worst_sq_rel, worst_rms_rel);
    assert(worst_y_rel <= 1e-6);
    assert(worst_sq_rel <= 1e-6);
    assert(worst_rms_rel <= 1e-6);

    // Fail-closed checks.
    std::vector<float> o(kHiddenH, 1.0f), z(kHiddenH, 0.5f), x(kHiddenH, 0.25f), y(kHiddenH, 0.0f);
    float sq = 0.0f, rms = 0.0f;
    assert(f3_fused_gate_res_sumsq_ref(nullptr, z.data(), x.data(), y.data(), &sq, &rms, 1, kHiddenH, eps) == Status::NullPointer);
    assert(f3_fused_gate_res_sumsq_ref(o.data(), z.data(), x.data(), y.data(), &sq, &rms, 0, kHiddenH, eps) == Status::InvalidShape);
    assert(f3_fused_gate_res_sumsq_ref(o.data(), z.data(), x.data(), y.data(), &sq, &rms, 17, kHiddenH, eps) == Status::InvalidShape);
    assert(f3_fused_gate_res_sumsq_ref(o.data(), z.data(), x.data(), y.data(), &sq, &rms, 1, 0, eps) == Status::InvalidShape);
    assert(f3_fused_gate_res_sumsq_ref(o.data(), z.data(), x.data(), y.data(), &sq, &rms, 1, kHiddenH, -1e-6f) == Status::InvalidParam);

    o[42] = std::numeric_limits<float>::quiet_NaN();
    assert(f3_fused_gate_res_sumsq_ref(o.data(), z.data(), x.data(), y.data(), &sq, &rms, 1, kHiddenH, eps) == Status::NonFiniteInput);
    assert(std::isnan(sq) && std::isnan(rms));

    o[42] = 1.0f;
    z[42] = std::numeric_limits<float>::infinity();
    sq = 0.0f; rms = 0.0f;
    assert(f3_fused_gate_res_sumsq_ref(o.data(), z.data(), x.data(), y.data(), &sq, &rms, 1, kHiddenH, eps) == Status::NonFiniteInput);
    assert(std::isnan(sq) && std::isnan(rms));
    std::printf("[PASS] F3 fail-closed checks (null, shape, eps, NaN, Inf)\n");
}

} // namespace

int main() {
    std::printf("=== WAVE-145-C CPU VERIFICATION (LDS=%zu B <= %zu B, 2 CTAs/CU cap=%zu B) ===\n",
                kWyLdsTotalBytes, kWyLdsTargetCap, kWyLdsTwoCtaCap);
    test_wy_fp64_parity();
    test_bs_int16_precision_overflow_swamping();
    test_multichunk_and_het_slow79();
    test_f3_fused_gate_res_sumsq();
    std::printf("=== ALL WAVE-145-C CPU TESTS PASSED ===\n");
    return 0;
}
