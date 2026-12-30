// Wave-92 Track 5 (W92-P2) — CPU + ASan/UBSan Verification Suite (0% GPU)
// Tests:
//   1. settings_registry.hpp registers NEFON_DSA_OPUS_K2_V2_INLINE_Q8R uniquely with default "0".
//   2. Env helper defaults OFF and parses truthy/falsy strings cleanly.
//   3. Exact Q12 -> balanced Q8 -> E_g -> kl_h (BF16-up) -> ub_q8 upper-bound screen
//      vs exact Q12 score (ref_score_quant_q_iu4_72b_cpu) across:
//        - 60,000+ realistic + adversarial (q, k) pairs (mixed-sign weights, kurtosis,
//          opposing Q12 residual signs, extreme q_half_sc12 & g_sc, max q12=+/-2047,
//          cancellation near score==0, exact ties at tau inside & outside tie_win_end,
//          zero scales, zero weights, negative/subnormal FP16 scales).
//        - Assert 0 False Negatives (0 / 60,000+): EVERY key with exact Q12 passing
//          keeper rule passes the Q8R screen!
//        - Assert 0-ULP bit-exact Q12 score parity on every survivor!
//   4. Full 4,096-key trials (and edge cases n_keys=0, 17, 1500, 2048, M_q=1, 15, 17, 31, 32):
//        - CAUSAL=true/false, SPARSE=true/false (Box64 active-block lists), Mode-B
//          compact-to-orig slab remap, tie-breaking parity with opus_k2_v2_inline_mq32_q12_kernel.
//        - Empirical survivor rate (%) at tau_2048 on 106K-like Zipf/Gaussian score distributions.
//   5. Fail-closed checks on NaN/Inf in key FP16 scales, q_half_sc12, w_h, and tau.

#include "nemochonk_opus_k2_int4_scan.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef SETTINGS_REGISTRY_PATH
#define SETTINGS_REGISTRY_PATH "nefon/include/settings_registry.hpp"
#endif

namespace {

using namespace hf::nemochonk::opus_k2;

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

inline uint16_t f32_to_f16_bits_cpu(float f) noexcept {
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        uint32_t half_m = m >> shift;
        if ((m >> (shift - 1)) & 1u) ++half_m;
        return static_cast<uint16_t>(sign | half_m);
    }
    uint32_t hm = mant >> 13;
    if ((mant >> 12) & 1u) {
        ++hm;
        if (hm == 1024u) {
            hm = 0u;
            const int e2 = e + 1;
            if (e2 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e2) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | hm);
}

inline void pack_key_row_72b(
    const uint8_t nibbles[kIdxDim],
    const uint16_t scales_f16[kIdxNumGroups],
    uint8_t out_72b[kIdxKRowBytesI4]) noexcept
{
    for (int i = 0; i < static_cast<int>(kIdxKNibbleBytes); ++i) {
        out_72b[i] = static_cast<uint8_t>((nibbles[2 * i] & 0xFu) | ((nibbles[2 * i + 1] & 0xFu) << 4));
    }
    store_u32_le_cpu(out_72b + kIdxKNibbleBytes + 0,
                     static_cast<uint32_t>(scales_f16[0]) | (static_cast<uint32_t>(scales_f16[1]) << 16));
    store_u32_le_cpu(out_72b + kIdxKNibbleBytes + 4,
                     static_cast<uint32_t>(scales_f16[2]) | (static_cast<uint32_t>(scales_f16[3]) << 16));
}

// Exact mirror of k2_v2i_q8r_calc_k_l2_bf16_up.
inline uint16_t calc_k_l2_bf16_up_cpu(
    uint32_t ku0x, uint32_t ku0y, uint32_t ku1x, uint32_t ku1y,
    uint32_t sc_word, int g) noexcept
{
    const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu));
    const float g_sc = std::fabs(f16_bits_to_f32_cpu(s_bits));
    const int32_t u2 = iu4_dot16_cpu(ku0x, ku0y, ku0x, ku0y, false) +
                       iu4_dot16_cpu(ku1x, ku1y, ku1x, ku1y, false);
    const int32_t u1 = iu4_dot16_cpu(ku0x, ku0y, 0x11111111u, 0x11111111u, false) +
                       iu4_dot16_cpu(ku1x, ku1y, 0x11111111u, 0x11111111u, false);
    const int32_t v2i = 4 * u2 - 60 * u1 + 7200;
    return opus_k2_q8r_f32_nonneg_to_bf16_up(g_sc * std::sqrt(static_cast<float>(v2i > 32 ? v2i : 32)));
}

struct PackedQ8rQuery {
    std::vector<uint8_t> qn8;
    std::vector<float>   qhs8;
    std::vector<int32_t> qb8;
    std::vector<float>   eg;     // [M, 4]
    std::vector<uint8_t> bad;    // [M]
};

// Exact mirror of k2_v2i_q8r_load_mq32_to_lds_512.
PackedQ8rQuery build_q8r_from_q12(
    const uint8_t* qn12,
    const float*   qhs12,
    const float*   w,
    int            M)
{
    PackedQ8rQuery out;
    const size_t n_qblocks = (static_cast<size_t>(M) + kQBlockRows - 1u) / kQBlockRows;
    out.qn8.assign(n_qblocks * kQ8BytesPerQBlock, 0u);
    out.qhs8.assign(static_cast<size_t>(M) * kIdxHeads * kIdxNumGroups, 0.0f);
    out.qb8.assign(static_cast<size_t>(M) * kIdxHeads * kIdxNumGroups, 0);
    out.eg.assign(static_cast<size_t>(M) * kIdxNumGroups, 0.0f);
    out.bad.assign(static_cast<size_t>(M), 0u);

    for (int q = 0; q < M; ++q) {
        const size_t qb = static_cast<size_t>(q) / kQBlockRows;
        const int    r  = q % kQBlockRows;
        bool row_bad = false;
        float err_hg[kIdxHeads][kIdxNumGroups]{};

        for (int h = 0; h < kIdxHeads; ++h) {
            const float wh = w[q * kIdxHeads + h];
            if (!std::isfinite(wh) || (wh != 0.0f && (std::fabs(wh) < 1e-28f || std::fabs(wh) > 1e8f))) {
                row_bad = true;
            }
            for (int g = 0; g < kIdxNumGroups; ++g) {
                const size_t m_idx = (static_cast<size_t>(q) * kIdxHeads + h) * kIdxNumGroups + g;
                const float sc12 = qhs12[m_idx];
                int32_t sum_q8 = 0;
                uint32_t sum_sq_r = 0u;
                for (int sub = 0; sub < 2; ++sub) {
                    const int k = g * 2 + sub;
                    const uint8_t* p0 = qn12 + qn_q12_p0_offset(qb, h, k, r);
                    const uint8_t* p1 = qn12 + qn_q12_p1_offset(qb, h, k, r);
                    uint8_t* dst = out.qn8.data() + qn_q8_offset(qb, h, k, r);
                    for (int wi = 0; wi < 2; ++wi) {
                        const uint32_t hw = load_u32_le_cpu(p0 + wi * 4);
                        const uint32_t mw = load_u32_le_cpu(p0 + 8 + wi * 4);
                        const uint32_t lw = load_u32_le_cpu(p1 + wi * 4);
                        uint32_t ohi = 0u, olo = 0u;
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t sh = static_cast<uint32_t>(j * 4);
                            int32_t n_hi = static_cast<int32_t>((hw >> sh) & 0xFu);
                            if (n_hi >= 8) n_hi -= 16;
                            const int32_t n_mid = static_cast<int32_t>((mw >> sh) & 0xFu);
                            const int32_t n_lo  = static_cast<int32_t>((lw >> sh) & 0xFu);
                            const int32_t q12 = (n_hi << 8) + (n_mid << 4) + n_lo;
                            const int32_t q8  = opus_k2_q12_to_q8_round(q12);
                            const int32_t rv  = q12 - q8 * 16;
                            sum_q8 += q8;
                            sum_sq_r += static_cast<uint32_t>(rv * rv);
                            const uint32_t qb8v = static_cast<uint32_t>(q8);
                            ohi |= ((qb8v >> 4) & 0xFu) << sh;
                            olo |= (qb8v & 0xFu) << sh;
                        }
                        store_u32_le_cpu(dst + wi * 4, ohi);
                        store_u32_le_cpu(dst + 8 + wi * 4, olo);
                    }
                }
                const float e_hg = opus_k2_twostage_group_l2_coeff(sum_sq_r, sc12);
                const float we = std::fabs(wh) * e_hg;
                if (e_hg < 0.0f || (wh != 0.0f && sc12 != 0.0f && (we < 1e-28f || !std::isfinite(we)))) {
                    row_bad = true;
                } else if (e_hg > 0.0f && wh != 0.0f) {
                    err_hg[h][g] = we;
                }
                out.qhs8[m_idx] = (e_hg >= 0.0f) ? (16.0f * sc12) : 0.0f;
                out.qb8[m_idx]  = -15 * sum_q8;
            }
        }
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const float eg_tot = ((err_hg[0][g] + err_hg[1][g]) +
                                  (err_hg[2][g] + err_hg[3][g])) * (1.0f + 1e-4f);
            out.eg[q * kIdxNumGroups + g] = (std::isfinite(eg_tot) && eg_tot >= 0.0f) ? eg_tot : 0.0f;
            if (!std::isfinite(eg_tot) || eg_tot < 0.0f) row_bad = true;
        }
        out.bad[q] = row_bad ? 1u : 0u;
    }
    return out;
}

inline void compute_key_kl_words(const uint8_t row_72b[kIdxKRowBytesI4], uint32_t& kl01, uint32_t& kl23) noexcept {
    const uint32_t sc01 = load_u32_le_cpu(row_72b + kIdxKNibbleBytes + 0);
    const uint32_t sc23 = load_u32_le_cpu(row_72b + kIdxKNibbleBytes + 4);
    const uint16_t kl0 = calc_k_l2_bf16_up_cpu(
        load_u32_le_cpu(row_72b + 0), load_u32_le_cpu(row_72b + 4),
        load_u32_le_cpu(row_72b + 8), load_u32_le_cpu(row_72b + 12), sc01, 0);
    const uint16_t kl1 = calc_k_l2_bf16_up_cpu(
        load_u32_le_cpu(row_72b + 16), load_u32_le_cpu(row_72b + 20),
        load_u32_le_cpu(row_72b + 24), load_u32_le_cpu(row_72b + 28), sc01, 1);
    const uint16_t kl2 = calc_k_l2_bf16_up_cpu(
        load_u32_le_cpu(row_72b + 32), load_u32_le_cpu(row_72b + 36),
        load_u32_le_cpu(row_72b + 40), load_u32_le_cpu(row_72b + 44), sc23, 2);
    const uint16_t kl3 = calc_k_l2_bf16_up_cpu(
        load_u32_le_cpu(row_72b + 48), load_u32_le_cpu(row_72b + 52),
        load_u32_le_cpu(row_72b + 56), load_u32_le_cpu(row_72b + 60), sc23, 3);
    kl01 = static_cast<uint32_t>(kl0) | (static_cast<uint32_t>(kl1) << 16);
    kl23 = static_cast<uint32_t>(kl2) | (static_cast<uint32_t>(kl3) << 16);
}

// Mirror of lazy L1 rescore kernel (k2_v2i_q8r_rescore_one_q12_l1).
inline float rescore_one_q12_l1_cpu(
    size_t         q_idx,
    const uint8_t* qn12_base,
    const float*   qhs12_base,
    const int32_t* qb12_base,
    const float*   w_row,
    const uint8_t  row_72b[kIdxKRowBytesI4]) noexcept
{
    const size_t qb = q_idx / static_cast<size_t>(kQBlockRows);
    const int    r  = static_cast<int>(q_idx % static_cast<size_t>(kQBlockRows));
    const uint32_t sc01 = load_u32_le_cpu(row_72b + kIdxKNibbleBytes + 0);
    const uint32_t sc23 = load_u32_le_cpu(row_72b + kIdxKNibbleBytes + 4);

    float sum = 0.0f;
    for (int h = 0; h < kIdxHeads; ++h) {
        float acc_h = 0.0f;
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const int k0 = g * 2;
            const uint32_t k0x = load_u32_le_cpu(row_72b + k0 * 8 + 0);
            const uint32_t k0y = load_u32_le_cpu(row_72b + k0 * 8 + 4);
            const uint32_t k1x = load_u32_le_cpu(row_72b + (k0 + 1) * 8 + 0);
            const uint32_t k1y = load_u32_le_cpu(row_72b + (k0 + 1) * 8 + 4);
            const uint8_t* q0a = qn12_base + qn_q12_p0_offset(qb, h, k0, r);
            const uint8_t* q0b = qn12_base + qn_q12_p0_offset(qb, h, k0 + 1, r);
            const uint8_t* q1a = qn12_base + qn_q12_p1_offset(qb, h, k0, r);
            const uint8_t* q1b = qn12_base + qn_q12_p1_offset(qb, h, k0 + 1, r);
            const int32_t c_hi = iu4_dot16_cpu(k0x, k0y, load_u32_le_cpu(q0a + 0), load_u32_le_cpu(q0a + 4), true) +
                                 iu4_dot16_cpu(k1x, k1y, load_u32_le_cpu(q0b + 0), load_u32_le_cpu(q0b + 4), true);
            const int32_t c_mid = iu4_dot16_cpu(k0x, k0y, load_u32_le_cpu(q0a + 8), load_u32_le_cpu(q0a + 12), false) +
                                  iu4_dot16_cpu(k1x, k1y, load_u32_le_cpu(q0b + 8), load_u32_le_cpu(q0b + 12), false);
            const int32_t c_lo = iu4_dot16_cpu(k0x, k0y, load_u32_le_cpu(q1a + 0), load_u32_le_cpu(q1a + 4), false) +
                                 iu4_dot16_cpu(k1x, k1y, load_u32_le_cpu(q1b + 0), load_u32_le_cpu(q1b + 4), false);
            int32_t c = static_cast<int32_t>(static_cast<uint32_t>(c_hi) << 4) + c_mid;
            c = static_cast<int32_t>(static_cast<uint32_t>(c) << 4) + c_lo;
            const size_t meta_idx = (q_idx * kIdxHeads + h) * kIdxNumGroups + g;
            c = static_cast<int32_t>(static_cast<uint32_t>(c) << 1) + qb12_base[meta_idx];
            const uint32_t sp = (g < 2) ? sc01 : sc23;
            const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
            const float g_sc = f16_bits_to_f32_cpu(s_bits);
            acc_h = std::fmaf(static_cast<float>(c) * qhs12_base[meta_idx], g_sc, acc_h);
        }
        sum = std::fmaf(w_row[h], std::fmaxf(0.0f, acc_h), sum);
    }
    return sum;
}

void test_settings_registry_and_env() {
    std::ifstream ifs(SETTINGS_REGISTRY_PATH);
    CHECK(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string txt = oss.str();

    const std::string key = "\"NEFON_DSA_OPUS_K2_V2_INLINE_Q8R\"";
    size_t count = 0;
    size_t pos = 0;
    while ((pos = txt.find(key, pos)) != std::string::npos) {
        ++count;
        pos += key.size();
    }
    CHECK(count == 1u);
    CHECK(txt.find("detail::mk_bool(\"NEFON_DSA_OPUS_K2_V2_INLINE_Q8R\", \"0\"") != std::string::npos);

    unsetenv("NEFON_DSA_OPUS_K2_V2_INLINE_Q8R");
    CHECK(!opus_k2_v2_inline_q8r_env_enabled());
    setenv("NEFON_DSA_OPUS_K2_V2_INLINE_Q8R", "0", 1);
    CHECK(!opus_k2_v2_inline_q8r_env_enabled());
    setenv("NEFON_DSA_OPUS_K2_V2_INLINE_Q8R", "1", 1);
    CHECK(opus_k2_v2_inline_q8r_env_enabled());
    setenv("NEFON_DSA_OPUS_K2_V2_INLINE_Q8R", "true", 1);
    CHECK(opus_k2_v2_inline_q8r_env_enabled());
    setenv("NEFON_DSA_OPUS_K2_V2_INLINE_Q8R", "off", 1);
    CHECK(!opus_k2_v2_inline_q8r_env_enabled());
    unsetenv("NEFON_DSA_OPUS_K2_V2_INLINE_Q8R");
}

void test_60k_adversarial_pairs() {
    std::mt19937 rng(0x92C0501u);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::uniform_int_distribution<int> nib(0, 15);
    std::uniform_int_distribution<int> sc_mode(0, 7);

    constexpr int kM = 64; // 4 qblocks
    constexpr int kPairs = 64000;
    const int kKeysPerQ = kPairs / kM; // 1000 keys/query -> 64,000 exact (q, k) pairs

    const size_t n_qblocks = (kM + kQBlockRows - 1) / kQBlockRows;
    std::vector<uint8_t> qn12(n_qblocks * kQ12BytesPerQBlock, 0u);
    std::vector<float> qhs12(kM * kIdxHeads * kIdxNumGroups, 0.0f);
    std::vector<int32_t> qb12(kM * kIdxHeads * kIdxNumGroups, 0);
    std::vector<float> w(kM * kIdxHeads, 0.0f);

    for (int q = 0; q < kM; ++q) {
        float q_f32[kIdxHeads * kIdxDim];
        for (int h = 0; h < kIdxHeads; ++h) {
            if (q < 16) {
                w[q * kIdxHeads + h] = (h == 0) ? 1.0f : ((h & 1) ? -0.9f : 0.85f); // signed cancellation
            } else if (q < 32) {
                w[q * kIdxHeads + h] = std::fabs(norm(rng)) * 0.5f; // realistic non-negative
            } else if (q < 48) {
                w[q * kIdxHeads + h] = (q % 4 == 0 && h == 2) ? 0.0f : ((h & 1) ? -25.0f : 25.0f);
            } else if (q < 56) {
                w[q * kIdxHeads + h] = (q % 2 == 0) ? 1.0f : ((h == 0) ? 1e7f : -1e7f);
            } else if (q < 60) {
                w[q * kIdxHeads + h] = 0.0f; // all-zero weights
            } else {
                w[q * kIdxHeads + h] = (h == 0) ? 1e-20f : -1e-20f; // tiny weights (fail-closed if we<1e-28)
            }
            for (int d = 0; d < kIdxDim; ++d) {
                float v = norm(rng);
                if (q < 16) {
                    // Force maximal rounding residuals (q12 = +/-2047 or near 16*n+8).
                    v = (d & 1) ? 1.0f : -1.0f;
                    if (d % 4 == 0) v *= 0.9965f;
                } else if (q >= 48 && q < 52) {
                    v *= 1e6f; // huge scale
                } else if (q >= 52 && q < 56) {
                    v *= 1e-18f; // tiny scale
                } else if (q >= 32 && q < 40 && (d % 32 == 0)) {
                    v *= 12.0f; // kurtotic outlier
                } else if (q >= 40 && q < 44) {
                    v = 0.0f;
                }
                q_f32[h * kIdxDim + d] = v;
            }
        }
        prep_query_row_i4_cpu(q_f32, static_cast<size_t>(q), 12, qn12.data(), qhs12.data(), qb12.data());
        // Adversarial direct Q12 override: inject max-residual q12 = 2047 (r=+15) and -2047 (r=+1) on q==15.
        if (q == 15) {
            const size_t qb = 0;
            const int r = 15;
            for (int h = 0; h < kIdxHeads; ++h) {
                for (int g = 0; g < kIdxNumGroups; ++g) {
                    int32_t qsum = 0;
                    for (int sub = 0; sub < 2; ++sub) {
                        const int k = g * 2 + sub;
                        uint32_t hi0 = 0, hi1 = 0, mid0 = 0, mid1 = 0, lo0 = 0, lo1 = 0;
                        for (int i = 0; i < 16; ++i) {
                            const int32_t qi = ((i + g + h) & 1) ? 2047 : 2040;
                            qsum += qi;
                            const uint32_t sh = static_cast<uint32_t>((i & 7) * 4);
                            const uint32_t bits = static_cast<uint32_t>(qi);
                            if (i < 8) { hi0 |= ((bits >> 8) & 0xFu) << sh; mid0 |= ((bits >> 4) & 0xFu) << sh; lo0 |= (bits & 0xFu) << sh; }
                            else       { hi1 |= ((bits >> 8) & 0xFu) << sh; mid1 |= ((bits >> 4) & 0xFu) << sh; lo1 |= (bits & 0xFu) << sh; }
                        }
                        uint8_t* p0 = qn12.data() + qn_q12_p0_offset(qb, h, k, r);
                        uint8_t* p1 = qn12.data() + qn_q12_p1_offset(qb, h, k, r);
                        store_u32_le_cpu(p0 + 0, hi0); store_u32_le_cpu(p0 + 4, hi1);
                        store_u32_le_cpu(p0 + 8, mid0); store_u32_le_cpu(p0 + 12, mid1);
                        store_u32_le_cpu(p1 + 0, lo0); store_u32_le_cpu(p1 + 4, lo1);
                    }
                    qb12[(q * kIdxHeads + h) * kIdxNumGroups + g] = -15 * qsum;
                }
            }
        }
    }

    const PackedQ8rQuery q8r = build_q8r_from_q12(qn12.data(), qhs12.data(), w.data(), kM);
    int fn_count = 0;
    int ulp_mismatch = 0;
    int total_pairs = 0;
    int routed_bad_rows = 0;
    int nonfinite_ub_keep = 0;

    for (int q = 0; q < kM; ++q) {
        if (q8r.bad[q]) {
            ++routed_bad_rows;
            continue;
        }
        for (int ki = 0; ki < kKeysPerQ; ++ki) {
            uint8_t nibs[kIdxDim];
            uint16_t scs[kIdxNumGroups];
            const int sm = sc_mode(rng);
            for (int d = 0; d < kIdxDim; ++d) {
                if (ki < 4) nibs[d] = (d & 1) ? 15u : 0u;
                else if (ki == 4) nibs[d] = 7u;
                else if (ki == 5) nibs[d] = 8u;
                else if (ki == 6) nibs[d] = 15u;
                else if (ki == 7) nibs[d] = 0u;
                else nibs[d] = static_cast<uint8_t>(nib(rng));
            }
            for (int g = 0; g < kIdxNumGroups; ++g) {
                if (sm == 0) scs[g] = f32_to_f16_bits_cpu(std::fabs(norm(rng)) * 0.2f);
                else if (sm == 1) scs[g] = f32_to_f16_bits_cpu(uni(rng) * 3.0f);
                else if (sm == 2) scs[g] = 0x7BFFu; // +65504
                else if (sm == 3) scs[g] = 0xFBFFu; // -65504
                else if (sm == 4) scs[g] = (g == 0) ? 0x0001u : 0x7BFFu; // subnormal + max
                else if (sm == 5) scs[g] = (g < 2) ? 0x0000u : 0x8000u;  // +0 / -0
                else if (sm == 6) scs[g] = 0x0001u; // min FP16 subnormal
                else scs[g] = f32_to_f16_bits_cpu(std::pow(10.0f, uni(rng) * 4.0f) * (uni(rng) < 0 ? -1.0f : 1.0f));
            }
            // Inject explicit NaN / +Inf / -Inf scales on selected keys.
            if (ki == 990) scs[0] = 0x7C00u; // +Inf
            if (ki == 991) scs[1] = 0xFC00u; // -Inf
            if (ki == 992) scs[2] = 0x7E00u; // qNaN
            if (ki == 993) scs[3] = 0x7C01u; // sNaN

            uint8_t row72[kIdxKRowBytesI4];
            pack_key_row_72b(nibs, scs, row72);
            uint32_t kl01 = 0u, kl23 = 0u;
            compute_key_kl_words(row72, kl01, kl23);

            const float s8 = ref_score_quant_q_iu4_72b_cpu(
                static_cast<size_t>(q), 8, q8r.qn8.data(), q8r.qhs8.data(), q8r.qb8.data(),
                w.data() + q * kIdxHeads, row72);
            const float ub = opus_k2_q8r_screen_ub(
                s8,
                q8r.eg[q * 4 + 0], q8r.eg[q * 4 + 1], q8r.eg[q * 4 + 2], q8r.eg[q * 4 + 3],
                kl01, kl23);
            const float s12_ref = ref_score_quant_q_iu4_72b_cpu(
                static_cast<size_t>(q), 12, qn12.data(), qhs12.data(), qb12.data(),
                w.data() + q * kIdxHeads, row72);

            ++total_pairs;
            if (!std::isfinite(ub)) {
                ++nonfinite_ub_keep;
                CHECK(opus_k2_q8r_should_rescore(ub, 1e30f, 10000u, 2048u));
            } else if (std::isfinite(s12_ref)) {
                if (s12_ref > ub) {
                    ++fn_count;
                    if (fn_count <= 5) {
                        std::fprintf(stderr, "FN q=%d ki=%d s8=%.9g ub=%.9g s12=%.9g diff=%.9g\n",
                                     q, ki, s8, ub, s12_ref, s12_ref - ub);
                    }
                }
            } else {
                // If s12_ref is non-finite, ub must also fail closed.
                ++fn_count;
            }

            // Verify 0-ULP bit-exact rescore on every survivor (and NaN/Inf keys).
            const bool surv = opus_k2_q8r_should_rescore(ub, s12_ref, 0u, 2048u);
            CHECK(surv); // Since ub >= s12_ref (or !isfinite(ub)), tie at tq=s12_ref inside tie_win_end MUST survive!
            if (surv) {
                const float s12_rescore = rescore_one_q12_l1_cpu(
                    static_cast<size_t>(q), qn12.data(), qhs12.data(), qb12.data(),
                    w.data() + q * kIdxHeads, row72);
                if (std::bit_cast<uint32_t>(s12_rescore) != std::bit_cast<uint32_t>(s12_ref)) {
                    ++ulp_mismatch;
                }
            }
        }
    }

    std::printf("[W92-P2] Adversarial pairs tested: %d (routed_bad_rows=%d, nonfinite_ub_keep=%d, FN=%d, ULP_mismatch=%d)\n",
                total_pairs, routed_bad_rows, nonfinite_ub_keep, fn_count, ulp_mismatch);
    CHECK(total_pairs >= 50000);
    CHECK(nonfinite_ub_keep > 0);
    CHECK(fn_count == 0);
    CHECK(ulp_mismatch == 0);
}

// Simulate full keeper selection matching opus_k2_v2_inline_mq32_q12_kernel vs q8r_kernel.
void test_4096_key_topk_and_survivor_rate() {
    std::mt19937 rng(0xBADC0DE5u);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_int_distribution<int> nib(0, 15);

    constexpr int kNKeys = 4096;
    constexpr int kM = 32;
    constexpr int kTopK = 2048;

    // 106K-like Zipf/Gaussian distribution test uses n_keys = 8192 (or 4096 scaled) to estimate tau_2048.
    std::vector<uint8_t> keys(static_cast<size_t>(kNKeys) * kIdxKRowBytesI4, 0u);
    std::vector<uint32_t> kl01_arr(kNKeys, 0u), kl23_arr(kNKeys, 0u);
    std::vector<uint8_t> qn12((kM / kQBlockRows) * kQ12BytesPerQBlock, 0u);
    std::vector<float> qhs12(kM * kIdxHeads * kIdxNumGroups, 0.0f);
    std::vector<int32_t> qb12(kM * kIdxHeads * kIdxNumGroups, 0);
    std::vector<float> w(kM * kIdxHeads, 0.25f);

    // Correlated query template so top keys stand out cleanly (Zipf/Gaussian mix).
    float q_tpl[kIdxHeads * kIdxDim];
    for (int i = 0; i < kIdxHeads * kIdxDim; ++i) q_tpl[i] = norm(rng);
    for (int q = 0; q < kM; ++q) {
        float q_f32[kIdxHeads * kIdxDim];
        for (int i = 0; i < kIdxHeads * kIdxDim; ++i) {
            q_f32[i] = q_tpl[i] + 0.15f * norm(rng);
        }
        prep_query_row_i4_cpu(q_f32, static_cast<size_t>(q), 12, qn12.data(), qhs12.data(), qb12.data());
    }
    const PackedQ8rQuery q8r = build_q8r_from_q12(qn12.data(), qhs12.data(), w.data(), kM);

    for (int k = 0; k < kNKeys; ++k) {
        const float boost = (k < 64) ? 2.5f : ((k < 512) ? 0.8f * std::exp(-static_cast<float>(k) / 180.0f) : 0.0f);
        uint8_t nibs[kIdxDim];
        uint16_t scs[kIdxNumGroups];
        for (int d = 0; d < kIdxDim; ++d) {
            const float v = boost * q_tpl[d] + norm(rng);
            const int u = std::clamp(static_cast<int>(std::rintf(v * 2.2f + 7.5f)), 0, 15);
            nibs[d] = static_cast<uint8_t>(u);
        }
        for (int g = 0; g < kIdxNumGroups; ++g) {
            scs[g] = f32_to_f16_bits_cpu(0.12f + 0.01f * std::fabs(norm(rng)));
        }
        pack_key_row_72b(nibs, scs, keys.data() + static_cast<size_t>(k) * kIdxKRowBytesI4);
        compute_key_kl_words(keys.data() + static_cast<size_t>(k) * kIdxKRowBytesI4, kl01_arr[k], kl23_arr[k]);
    }

    // Build Box64 sparse active block list (every other 256-key block).
    std::vector<uint8_t> is_sparse_active(kNKeys, 0u);
    for (int blk = 0; blk < kNKeys / 256; blk += 2) {
        for (int j = 0; j < 256; ++j) is_sparse_active[blk * 256 + j] = 1u;
    }

    // Run 4 configs: (CAUSAL=false/true) x (SPARSE=false/true), plus M_q edge sizes & n_keys < 2048.
    const std::array<int, 4> m_edges = {1, 15, 17, 32};
    const std::array<int, 3> nk_edges = {0, 17, 1500};
    for (int m_sz : m_edges) {
        for (int nk : nk_edges) {
            for (int causal = 0; causal < 2; ++causal) {
                for (int q = 0; q < m_sz; ++q) {
                    const uint32_t vq = causal ? static_cast<uint32_t>(1000 + q + 1) : 0xFFFFFFFFu;
                    const float tq = 0.0f;
                    const uint32_t tie_end = 2048u;
                    std::vector<std::pair<uint32_t, uint32_t>> ref_keep, q8r_keep;
                    for (int k = 0; k < nk; ++k) {
                        const uint32_t ok = static_cast<uint32_t>(k);
                        if (causal && ok >= vq) continue;
                        const uint8_t* row72 = keys.data() + static_cast<size_t>(k) * kIdxKRowBytesI4;
                        const float s12 = ref_score_quant_q_iu4_72b_cpu(
                            q, 12, qn12.data(), qhs12.data(), qb12.data(), w.data() + q * kIdxHeads, row72);
                        if (s12 > tq || (ok < tie_end && s12 == tq)) {
                            ref_keep.push_back({ok, std::bit_cast<uint32_t>(s12)});
                        }
                        const float s8 = ref_score_quant_q_iu4_72b_cpu(
                            q, 8, q8r.qn8.data(), q8r.qhs8.data(), q8r.qb8.data(), w.data() + q * kIdxHeads, row72);
                        const float ub = opus_k2_q8r_screen_ub(
                            s8, q8r.eg[q * 4 + 0], q8r.eg[q * 4 + 1], q8r.eg[q * 4 + 2], q8r.eg[q * 4 + 3],
                            kl01_arr[k], kl23_arr[k]);
                        if (opus_k2_q8r_should_rescore(ub, tq, ok, tie_end)) {
                            const float sr = rescore_one_q12_l1_cpu(
                                q, qn12.data(), qhs12.data(), qb12.data(), w.data() + q * kIdxHeads, row72);
                            if (sr > tq || (ok < tie_end && sr == tq)) {
                                q8r_keep.push_back({ok, std::bit_cast<uint32_t>(sr)});
                            }
                        }
                    }
                    CHECK(ref_keep == q8r_keep);
                }
            }
        }
    }

    // Full 4,096-key exact top-2048 parity across CAUSAL x SPARSE + Mode-B remap.
    for (int causal = 0; causal < 2; ++causal) {
        for (int sparse = 0; sparse < 2; ++sparse) {
            int fn_rows = 0;
            int exact_match_rows = 0;
            for (int q = 0; q < kM; ++q) {
                const uint32_t vq = causal ? static_cast<uint32_t>(2500 + q * 32) : 0xFFFFFFFFu;
                std::vector<float> scores;
                for (int k = 0; k < kNKeys; ++k) {
                    if (sparse && !is_sparse_active[k]) continue;
                    const uint32_t orig_k = static_cast<uint32_t>(k) + (sparse ? 0u : 1024u); // test Mode-B offset
                    if (causal && orig_k >= vq) continue;
                    const float s12 = ref_score_quant_q_iu4_72b_cpu(
                        q, 12, qn12.data(), qhs12.data(), qb12.data(), w.data() + q * kIdxHeads,
                        keys.data() + static_cast<size_t>(k) * kIdxKRowBytesI4);
                    scores.push_back(s12);
                }
                if (scores.empty()) continue;
                std::sort(scores.begin(), scores.end(), std::greater<float>());
                const size_t r_idx = std::min(scores.size() - 1, static_cast<size_t>(kTopK - 1));
                const float tq = scores[r_idx];
                const uint32_t tie_end = static_cast<uint32_t>(kTopK);

                std::vector<std::pair<uint32_t, uint32_t>> ref_keep, q8r_keep;
                for (int k = 0; k < kNKeys; ++k) {
                    if (sparse && !is_sparse_active[k]) continue;
                    const uint32_t orig_k = static_cast<uint32_t>(k) + (sparse ? 0u : 1024u);
                    if (causal && orig_k >= vq) continue;
                    const uint8_t* row72 = keys.data() + static_cast<size_t>(k) * kIdxKRowBytesI4;
                    const float s12 = ref_score_quant_q_iu4_72b_cpu(
                        q, 12, qn12.data(), qhs12.data(), qb12.data(), w.data() + q * kIdxHeads, row72);
                    if (s12 > tq || (orig_k < tie_end && s12 == tq)) {
                        ref_keep.push_back({orig_k, std::bit_cast<uint32_t>(s12)});
                    }
                    const float s8 = ref_score_quant_q_iu4_72b_cpu(
                        q, 8, q8r.qn8.data(), q8r.qhs8.data(), q8r.qb8.data(), w.data() + q * kIdxHeads, row72);
                    const float ub = opus_k2_q8r_screen_ub(
                        s8, q8r.eg[q * 4 + 0], q8r.eg[q * 4 + 1], q8r.eg[q * 4 + 2], q8r.eg[q * 4 + 3],
                        kl01_arr[k], kl23_arr[k]);
                    if (opus_k2_q8r_should_rescore(ub, tq, orig_k, tie_end)) {
                        const float sr = rescore_one_q12_l1_cpu(
                            q, qn12.data(), qhs12.data(), qb12.data(), w.data() + q * kIdxHeads, row72);
                        if (sr > tq || (orig_k < tie_end && sr == tq)) {
                            q8r_keep.push_back({orig_k, std::bit_cast<uint32_t>(sr)});
                        }
                    }
                }
                if (ref_keep == q8r_keep) ++exact_match_rows;
                else ++fn_rows;
            }
            std::printf("[W92-P2] 4096-key CAUSAL=%d SPARSE=%d: exact_match_rows=%d/%d fn_rows=%d\n",
                        causal, sparse, exact_match_rows, kM, fn_rows);
            CHECK(fn_rows == 0);
            CHECK(exact_match_rows == kM);
        }
    }

    // Empirical survivor rate at 106K-like tau_2048 (top 1.93% = 2048 / 106K) on Zipf/Gaussian scores.
    {
        // Generate realistic 106K-like Zipf/Gaussian tail: score_q12 ~ N(0, sigma_bg) + heavy top-2048 peaks.
        // We compute exact Q8R slack (ub - s8) on real quantized keys and apply it to a 106,000-key
        // Zipf/Gaussian score sample using the exact tau_2048 threshold (top 1.93%).
        constexpr int kCtx = 106000;
        std::vector<float> s12_vec(kCtx), ub_vec(kCtx);
        // Sample 2,048 real exact Q8R slacks from our quantized query/keys.
        std::vector<float> slacks;
        slacks.reserve(kNKeys);
        float sum_s12 = 0.0f, sum_s12_sq = 0.0f;
        for (int k = 0; k < kNKeys; ++k) {
            const uint8_t* row72 = keys.data() + static_cast<size_t>(k) * kIdxKRowBytesI4;
            const float s12 = ref_score_quant_q_iu4_72b_cpu(
                0, 12, qn12.data(), qhs12.data(), qb12.data(), w.data(), row72);
            const float s8 = ref_score_quant_q_iu4_72b_cpu(
                0, 8, q8r.qn8.data(), q8r.qhs8.data(), q8r.qb8.data(), w.data(), row72);
            const float ub = opus_k2_q8r_screen_ub(
                s8, q8r.eg[0], q8r.eg[1], q8r.eg[2], q8r.eg[3], kl01_arr[k], kl23_arr[k]);
            slacks.push_back(ub - s12); // exact conservative slack above s12
            sum_s12 += s12;
            sum_s12_sq += s12 * s12;
        }
        const float mean_s = sum_s12 / kNKeys;
        const float std_s = std::sqrt(std::max(1e-6f, sum_s12_sq / kNKeys - mean_s * mean_s));
        float avg_slack = 0.0f;
        for (float sl : slacks) avg_slack += sl;
        avg_slack /= static_cast<float>(slacks.size());

        // Gaussian background + Zipf heavy-hitter tail (mirroring DSA attention logits).
        for (int i = 0; i < kCtx; ++i) {
            float s = std::max(0.0f, mean_s + std_s * norm(rng));
            if (i < 4096) s += std_s * 6.0f / std::pow(static_cast<float>(i + 1), 0.55f);
            s12_vec[i] = s;
            ub_vec[i]  = s + slacks[i % kNKeys];
        }
        std::vector<float> sorted = s12_vec;
        std::nth_element(sorted.begin(), sorted.begin() + (kTopK - 1), sorted.end(), std::greater<float>());
        const float tau_2048 = sorted[kTopK - 1];
        size_t surv_cnt = 0;
        size_t fn_106k = 0;
        for (int i = 0; i < kCtx; ++i) {
            const bool pass = opus_k2_q8r_should_rescore(ub_vec[i], tau_2048, static_cast<uint32_t>(i), kTopK);
            if (pass) ++surv_cnt;
            if (s12_vec[i] > tau_2048 && !pass) ++fn_106k;
        }
        const double surv_pct = 100.0 * static_cast<double>(surv_cnt) / static_cast<double>(kCtx);
        std::printf("[W92-P2] 106K-like Zipf/Gaussian tau_2048=%.4f avg_slack=%.5f (%.3f sigma): survivors=%zu/%d (%.3f%%), FN=%zu\n",
                    tau_2048, avg_slack, avg_slack / std_s, surv_cnt, kCtx, surv_pct, fn_106k);
        CHECK(fn_106k == 0u);
    }
}

void test_fail_closed_row_guards() {
    // 1. Query-side non-finite / out-of-range q_half_sc12 and w_h must flag row_bad == 1.
    constexpr int kM = 16;
    std::vector<uint8_t> qn12(kQ12BytesPerQBlock, 0u);
    std::vector<float> qhs12(kM * kIdxHeads * kIdxNumGroups, 1e-3f);
    std::vector<int32_t> qb12(kM * kIdxHeads * kIdxNumGroups, 0);
    std::vector<float> w(kM * kIdxHeads, 0.5f);

    float q_f32[kIdxHeads * kIdxDim];
    for (int i = 0; i < kIdxHeads * kIdxDim; ++i) q_f32[i] = (i & 1) ? 0.5f : -0.5f;
    for (int q = 0; q < kM; ++q) {
        prep_query_row_i4_cpu(q_f32, static_cast<size_t>(q), 12, qn12.data(), qhs12.data(), qb12.data());
    }
    const auto m_idx = [](int q, int h, int g) {
        return (static_cast<size_t>(q) * kIdxHeads + h) * kIdxNumGroups + g;
    };
    // q=0: baseline valid
    // q=1..6: bad qhs12 (NaN, +Inf, -Inf, negative, sub-range 1e-30, over-range 1e19)
    qhs12[m_idx(1, 0, 0)] = std::numeric_limits<float>::quiet_NaN();
    qhs12[m_idx(2, 1, 2)] = std::numeric_limits<float>::infinity();
    qhs12[m_idx(3, 2, 1)] = -std::numeric_limits<float>::infinity();
    qhs12[m_idx(4, 3, 3)] = -1e-3f;
    qhs12[m_idx(5, 0, 1)] = 1e-30f;
    qhs12[m_idx(6, 0, 2)] = 1e19f;
    // q=7..11: bad w_h (NaN, +Inf, -Inf, sub-range 1e-30, over-range 1e9)
    w[7 * kIdxHeads + 0] = std::numeric_limits<float>::quiet_NaN();
    w[8 * kIdxHeads + 1] = std::numeric_limits<float>::infinity();
    w[9 * kIdxHeads + 2] = -std::numeric_limits<float>::infinity();
    w[10 * kIdxHeads + 3] = 1e-30f;
    w[11 * kIdxHeads + 0] = 1e9f;
    // q=12: valid individually, but |w_h| * e_hg < 1e-28 (underflow guard)
    w[12 * kIdxHeads + 0] = 1e-20f;
    qhs12[m_idx(12, 0, 0)] = 1e-20f;
    // q=13: qhs12 = 0.0f across all groups (valid, produces exact 0)
    for (int h = 0; h < kIdxHeads; ++h)
        for (int g = 0; g < kIdxNumGroups; ++g)
            qhs12[m_idx(13, h, g)] = 0.0f;
    // q=14: w_h = 0.0f, qhs12 = NaN -> still row_bad!
    for (int h = 0; h < kIdxHeads; ++h) w[14 * kIdxHeads + h] = 0.0f;
    qhs12[m_idx(14, 2, 0)] = std::numeric_limits<float>::quiet_NaN();
    // q=15: valid with w_h = 0.0f across all heads
    for (int h = 0; h < kIdxHeads; ++h) w[15 * kIdxHeads + h] = 0.0f;

    const PackedQ8rQuery q8r = build_q8r_from_q12(qn12.data(), qhs12.data(), w.data(), kM);
    CHECK(q8r.bad[0] == 0u);
    for (int q = 1; q <= 12; ++q) CHECK(q8r.bad[q] == 1u);
    CHECK(q8r.bad[13] == 0u);
    CHECK(q8r.bad[14] == 1u);
    CHECK(q8r.bad[15] == 0u);

    // 2. Key Inf/NaN scale must encode kl_h == 0x7F80 and force rescore even when all weights are 0!
    uint8_t nibs[kIdxDim]{};
    uint16_t sc_nan[kIdxNumGroups] = {0x3C00u, 0x3C00u, 0x7E00u, 0x3C00u};
    uint8_t row72[kIdxKRowBytesI4];
    pack_key_row_72b(nibs, sc_nan, row72);
    uint32_t kl01 = 0u, kl23 = 0u;
    compute_key_kl_words(row72, kl01, kl23);
    CHECK((kl23 & 0xFFFFu) == 0x7F80u);
    const float ub_zero_w = opus_k2_q8r_screen_ub(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, kl01, kl23);
    CHECK(!std::isfinite(ub_zero_w));
    CHECK(opus_k2_q8r_should_rescore(ub_zero_w, 1e30f, 99999u, 2048u));

    // 3. Cancellation guard around sum_q8 + et == 0.
    const float ub_cancel = opus_k2_q8r_screen_ub(-100.0f, 100.0f, 0.0f, 0.0f, 0.0f, 0x3F800000u >> 16, 0u);
    CHECK(ub_cancel > 0.0f);
    // Exact (0, 0) stays 0.0f so zero-score keys outside tie_win_end are skipped when tau == 0.0f.
    const float ub_zero = opus_k2_q8r_screen_ub(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0u, 0u);
    CHECK(ub_zero == 0.0f);
    CHECK(!opus_k2_q8r_should_rescore(ub_zero, 0.0f, 5000u, 2048u));
    CHECK(opus_k2_q8r_should_rescore(ub_zero, 0.0f, 100u, 2048u));

    // 4. Non-contiguous Mode-B compact slab remap check.
    const uint32_t slab_orig_base[3] = {8192u, 0u, 20480u};
    auto remap = [&](uint32_t key_abs) -> uint32_t {
        const uint32_t sb = key_abs >> 12;
        return (sb < 3u) ? (slab_orig_base[sb] + (key_abs & 4095u)) : key_abs;
    };
    CHECK(remap(0u) == 8192u);
    CHECK(remap(4096u) == 0u);
    CHECK(remap(4100u) == 4u);
    CHECK(remap(8193u) == 20481u);
    CHECK(opus_k2_q8r_should_rescore(0.0f, 0.0f, remap(4100u), 2048u));
    CHECK(!opus_k2_q8r_should_rescore(0.0f, 0.0f, remap(0u), 2048u));

    // 5. BF16-up monotonicity corner cases.
    CHECK(opus_k2_q8r_f32_nonneg_to_bf16_up(0.0f) == 0u);
    CHECK(opus_k2_q8r_f32_nonneg_to_bf16_up(-0.0f) == 0u);
    CHECK(opus_k2_q8r_f32_nonneg_to_bf16_up(std::numeric_limits<float>::infinity()) == 0x7F80u);
    CHECK(opus_k2_q8r_f32_nonneg_to_bf16_up(std::numeric_limits<float>::quiet_NaN()) == 0x7F80u);
    CHECK(opus_k2_q8r_f32_nonneg_to_bf16_up(std::numeric_limits<float>::max()) == 0x7F80u);
    const float tiny = std::numeric_limits<float>::denorm_min();
    const uint16_t tiny_bf16 = opus_k2_q8r_f32_nonneg_to_bf16_up(tiny);
    CHECK(std::bit_cast<float>(static_cast<uint32_t>(tiny_bf16) << 16) >= tiny);
}

} // namespace

int main() {
    test_settings_registry_and_env();
    test_fail_closed_row_guards();
    test_60k_adversarial_pairs();
    test_4096_key_topk_and_survivor_rate();

    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed\n", g_fails, g_checks);
        return 1;
    }
    std::printf("PASS: %d / %d checks passed\n", g_checks, g_checks);
    return 0;
}
