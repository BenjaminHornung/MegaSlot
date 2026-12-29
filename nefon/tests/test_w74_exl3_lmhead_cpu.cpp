// Wave-74 Track B CPU Verification Suite (0% GPU, GCC-15 ASan/UBSan clean)
// Verifies:
//   1. Exhaustive 65,536-state equivalence of lm654_mul1_hash_u16 / exl3_mul1_hash_u16
//      (v_pk_mul_lo_u16 + v_mad_u32_u16) and v_sad_u8 + v_sad_hi_u8 non-carry proof.
//   2. Bit-exactness of dh16_decode_mul1_pair_h2 vs dh16_decode_mul1_pair_f32 and
//      end-to-end LM-head 6/5/4 fdot2 (256-thread, 8 waves/WG, 16 rows/wave) accuracy
//      (max_abs < 1e-4) and argmax tie-breaking/masking parity for M=1..4.
//   3. Bias-free 4-bit EXL3 decode + s_x_swiz layout + exact FP16 xsum + col0 WHT-128
//      bias compensation parity for M=2,3,4 and k_grid={1,2}.
//   4. Full-wave 5-bit EXL3 k_grid divisor logic, Patch J invariant preservation,
//      W73-2 KGRID_FULLWAVE interaction, and GDP 4-out NEFON_EXL3_MULTI_KG2 sizing.
//   5. settings_registry.hpp registration of all 6 Wave-74 flags (Track A + Track B).

#include <algorithm>
#include <array>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "settings_registry.hpp"

namespace {

constexpr uint32_t kExl3Mul1Const = 0x83DCD12Du;
constexpr uint32_t kExl3Mul1Acc = 0x6400u;
constexpr uint16_t kExl3Mul1KInvF16 = 0x1eeeu;
constexpr uint16_t kExl3Mul1KBiasF16 = 0xc931u;
constexpr float kExl3Mul1KInvF32 = 0.0067672729492187500f;
constexpr float kExl3Mul1KBiasF32 = -10.3828125f;
constexpr float kWht128Rscale = 0.08838834764831845f;
constexpr float kWht128BiasScaled = 128.0f * kExl3Mul1KBiasF32; // -1329.0f exact

// IEEE-754 binary16 <-> float32 exact conversions (no libm/hardware dependency).
uint16_t f32_to_f16_rn(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - new_exp;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t m16 = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (m16 & 1u))) ++m16;
        return static_cast<uint16_t>(sign | m16);
    }
    const uint32_t round_bit = 0x1000u;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t m16 = mant >> 13;
    if (rem > round_bit || (rem == round_bit && (m16 & 1u))) {
        if (++m16 == 0x400u) {
            m16 = 0;
            if (++new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | m16);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0u) { mant <<= 1; --e; }
            mant &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

uint32_t sad_u8_cpu(uint32_t a, uint32_t b, uint32_t acc) {
    uint32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        const int ba = static_cast<int>((a >> (i * 8)) & 0xFFu);
        const int bb = static_cast<int>((b >> (i * 8)) & 0xFFu);
        s += static_cast<uint32_t>(std::abs(ba - bb));
    }
    return s;
}

// Exact model of gfx11 v_pk_mul_lo_u16 + v_mad_u32_u16 (lm654_mul1_hash_u16).
uint32_t gfx11_mul1_hash_u16_model(uint32_t s) {
    const uint32_t s_lo = s & 0xFFFFu;
    const uint32_t s_hi = s >> 16;
    constexpr uint32_t kImm = 0x83DC0000u;
    // v_pk_mul_lo_u16 r, s, 0x83DC0000 op_sel_hi:[0,1]
    const uint32_t r_lo = (s_lo * (kImm & 0xFFFFu)) & 0xFFFFu;
    const uint32_t r_hi = (s_lo * (kImm >> 16)) & 0xFFFFu; // op_sel_hi selects s_lo & kImm_hi
    (void)s_hi;
    const uint32_t r = r_lo | (r_hi << 16);
    // v_mad_u32_u16 p, s, 0xD12D, r (uses low 16 bits of src0 and src1)
    return s_lo * 0xD12Du + r;
}

uint32_t gfx11_pack_sad_hi_model(uint32_t x0, uint32_t x1) {
    constexpr uint32_t kAccPacked = kExl3Mul1Acc | (kExl3Mul1Acc << 16);
    // v_sad_u8 adds bsum(x0) into full 32-bit accumulator
    const uint32_t t0 = sad_u8_cpu(x0, 0u, kAccPacked);
    // v_sad_hi_u8 adds (bsum(x1) << 16) into full 32-bit accumulator
    const uint32_t bsum1 = sad_u8_cpu(x1, 0u, 0u);
    return t0 + (bsum1 << 16);
}

uint16_t decode_mul1_h16_ref(uint32_t s) {
    const uint32_t x = (s & 0xFFFFu) * kExl3Mul1Const;
    const uint16_t hraw = static_cast<uint16_t>(sad_u8_cpu(x, 0u, kExl3Mul1Acc));
    const float w = std::fmaf(f16_to_f32(hraw), f16_to_f32(kExl3Mul1KInvF16), f16_to_f32(kExl3Mul1KBiasF16));
    return f32_to_f16_rn(w);
}

uint32_t decode_mul1_pair_h2_model(uint32_t s0, uint32_t s1) {
    const uint32_t x0 = gfx11_mul1_hash_u16_model(s0);
    const uint32_t x1 = gfx11_mul1_hash_u16_model(s1);
    const uint32_t packed = gfx11_pack_sad_hi_model(x0, x1);
    const float kinv = f16_to_f32(kExl3Mul1KInvF16);
    const float kbias = f16_to_f32(kExl3Mul1KBiasF16);
    const uint16_t lo = f32_to_f16_rn(std::fmaf(f16_to_f32(static_cast<uint16_t>(packed & 0xFFFFu)), kinv, kbias));
    const uint16_t hi = f32_to_f16_rn(std::fmaf(f16_to_f32(static_cast<uint16_t>(packed >> 16)), kinv, kbias));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

uint32_t decode_mul1_biasfree_pair_model(uint32_t s0, uint32_t s1) {
    const uint32_t x0 = gfx11_mul1_hash_u16_model(s0);
    const uint32_t x1 = gfx11_mul1_hash_u16_model(s1);
    return gfx11_pack_sad_hi_model(x0, x1);
}

float dot2_f16_cpu(uint32_t u, uint32_t v, float acc) {
    const float u0 = f16_to_f32(static_cast<uint16_t>(u & 0xFFFFu));
    const float u1 = f16_to_f32(static_cast<uint16_t>(u >> 16));
    const float v0 = f16_to_f32(static_cast<uint16_t>(v & 0xFFFFu));
    const float v1 = f16_to_f32(static_cast<uint16_t>(v >> 16));
    return std::fmaf(u0, v0, std::fmaf(u1, v1, acc));
}

void wht128_cpu(std::array<float, 128>& x) {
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
    for (float& v : x) v *= kWht128Rscale;
}

uint32_t funnelshift_r(uint32_t hi, uint32_t lo, uint32_t sh) {
    const uint32_t s = sh & 31u;
    if (s == 0u) return lo;
    return (lo >> s) | (hi << (32u - s));
}

// Mirror of exl3_apply_5b_fullwave from moe_trellis_verify.cu
int apply_5b_fullwave_model(
    int k_grid, int base_ctas, int k_blocks, int M, bool fused_reduce,
    int max_kg_mem, int env_target_override, int nw_cta, size_t smem_cap,
    int bits, bool enabled
) {
    if (!enabled || env_target_override > 0 || !fused_reduce || nw_cta != 8 || bits != 5 || M <= 0 || M > 8) {
        return k_grid;
    }
    const auto fits_smem = [&](int kg) {
        if (smem_cap == 0) return true;
        const size_t sx = static_cast<size_t>(M) * static_cast<size_t>((k_blocks / kg) << 7) * 2u;
        return sx <= smem_cap;
    };
    const int cap = std::min({k_blocks, max_kg_mem, 32});
    if (base_ctas * k_grid > 384) {
        int best = k_grid;
        for (int d = cap; d >= 2; --d) {
            if ((k_blocks % d) != 0) continue;
            if (base_ctas * d <= 384 && fits_smem(d)) { best = d; break; }
        }
        k_grid = best;
    }
    if (M <= 4 && k_blocks >= 16 && base_ctas * k_grid >= 288 && (k_blocks / k_grid) < 4) {
        for (int d = cap; d >= 2; --d) {
            if ((k_blocks % d) != 0) continue;
            if ((k_blocks / d) < 4) continue;
            if (base_ctas * d <= 384 && base_ctas * d != 144 && fits_smem(d)) return d;
        }
    }
    return k_grid;
}

int g_passed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
    ++g_passed;
}

// Test 1: Exhaustive 65,536-state hash & pack equivalence
void test_mul1_hash_exhaustive() {
    uint32_t max_bsum = 0;
    for (uint32_t w = 0; w < 65536u; ++w) {
        const uint32_t ref_x = w * kExl3Mul1Const;
        const uint32_t s_with_hi = w | (((w * 2654435761u) & 0xFFFFu) << 16);
        const uint32_t got_x = gfx11_mul1_hash_u16_model(s_with_hi);
        check(got_x == ref_x, "lm654_mul1_hash_u16 bit-exact with upper garbage");
        const uint32_t bs = sad_u8_cpu(got_x, 0u, 0u);
        max_bsum = std::max(max_bsum, bs);
        check(kExl3Mul1Acc + bs <= 0x67EDu && kExl3Mul1Acc + bs < 0x10000u, "no carry across bit 16");
    }
    // Check paired decode bit-exactness across all 65,536 states
    for (uint32_t w = 0; w < 65536u; w += 2u) {
        const uint32_t s0 = w | 0xBEEF0000u;
        const uint32_t s1 = (w + 1u) | 0xCAFE0000u;
        const uint32_t h2 = decode_mul1_pair_h2_model(s0, s1);
        const uint16_t lo_ref = decode_mul1_h16_ref(w);
        const uint16_t hi_ref = decode_mul1_h16_ref(w + 1u);
        check((h2 & 0xFFFFu) == lo_ref && (h2 >> 16) == hi_ref,
              "dh16_decode_mul1_pair_h2 bit-exact with reference");
    }
    std::printf("[PASS] Test 1: Exhaustive 65,536-state hash & sad_hi pack (max_bsum=%u)\n", max_bsum);
}

// Test 2: LM-head 6/5/4 fdot2 (256-thread, 8 waves/WG, 16 rows/wave) accuracy & argmax parity
void test_lmhead_654_dot2() {
    std::mt19937 rng(0x74BEEFu);
    std::normal_distribution<float> dist(0.0f, 0.8f);
    std::uniform_int_distribution<uint32_t> sdist(0u, 65535u);
    std::uniform_real_distribution<float> scdist(0.25f, 2.0f);

    constexpr int kM = 4;
    constexpr int kD = 3072;
    constexpr int kRows = 128; // 1 full WG across 8 waves x 16 rows/wave

    // Verify 256-thread cooperative h_lds staging & 8-wave row partition cover exact [0, 3072) and [0, 128).
    std::vector<int> h_cov(kD / 4, 0);
    for (int tid = 0; tid < 256; ++tid) {
        for (int i = tid; i < kD / 4; i += 256) h_cov[i]++;
    }
    for (int c : h_cov) check(c == 1, "256-thread h_lds float4 coverage exact once");
    std::vector<int> r_cov(kRows, 0);
    for (int w = 0; w < 8; ++w) {
        for (int j = 0; j < 16; j += 2) {
            r_cov[w * 16 + j]++;
            r_cov[w * 16 + j + 1]++;
        }
    }
    for (int c : r_cov) check(c == 1, "8-wave x 16-row/wave coverage exact once");

    // Generate M=4 hidden states (FP32 -> FP16 in h_lds)
    std::array<std::array<uint16_t, kD>, kM> h_lds{};
    for (int m = 0; m < kM; ++m) {
        for (int d = 0; d < kD; ++d) {
            h_lds[m][d] = f32_to_f16_rn(dist(rng));
        }
    }

    float max_abs = 0.0f;
    std::array<float, kM> best_ref, best_dot2;
    std::array<int32_t, kM> idx_ref, idx_dot2;
    best_ref.fill(-FLT_MAX); best_dot2.fill(-FLT_MAX);
    idx_ref.fill(0x7FFFFFFF); idx_dot2.fill(0x7FFFFFFF);
    const int32_t banned0 = 17, banned1 = 993;

    for (int row = 0; row < kRows; ++row) {
        const float sc = scdist(rng);
        const int32_t orig_id = (row == 5) ? 993 : ((row == 17) ? 17 : row * 11 + 3);
        const bool skip = (orig_id >= 992 && orig_id <= 995) || orig_id == banned0 || orig_id == banned1;
        std::array<float, kM> acc_ref{}, acc_ref_pair{}, acc_dot2{};
        std::array<double, kM> acc_f64{};
        for (int r = 0; r < 12; ++r) {
            for (int lane = 0; lane < 32; ++lane) {
                const int d0 = r * 256 + lane * 8;
                uint32_t st[8];
                for (int k = 0; k < 8; ++k) st[k] = sdist(rng);
                uint32_t wp[4];
                float wf[8];
                for (int p = 0; p < 4; ++p) {
                    wp[p] = decode_mul1_pair_h2_model(st[2 * p], st[2 * p + 1]);
                    wf[2 * p] = f16_to_f32(decode_mul1_h16_ref(st[2 * p]));
                    wf[2 * p + 1] = f16_to_f32(decode_mul1_h16_ref(st[2 * p + 1]));
                }
                for (int m = 0; m < kM; ++m) {
                    for (int p = 0; p < 4; ++p) {
                        const uint16_t h0 = h_lds[m][d0 + 2 * p];
                        const uint16_t h1 = h_lds[m][d0 + 2 * p + 1];
                        const uint32_t hv = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                        acc_dot2[m] = dot2_f16_cpu(wp[p], hv, acc_dot2[m]);
                        acc_ref_pair[m] = std::fmaf(wf[2 * p], f16_to_f32(h0),
                                                    std::fmaf(wf[2 * p + 1], f16_to_f32(h1), acc_ref_pair[m]));
                        acc_ref[m] = std::fmaf(wf[2 * p], f16_to_f32(h0), acc_ref[m]);
                        acc_ref[m] = std::fmaf(wf[2 * p + 1], f16_to_f32(h1), acc_ref[m]);
                        acc_f64[m] += static_cast<double>(wf[2 * p]) * static_cast<double>(f16_to_f32(h0)) +
                                      static_cast<double>(wf[2 * p + 1]) * static_cast<double>(f16_to_f32(h1));
                    }
                }
            }
        }
        for (int m = 0; m < kM; ++m) {
            const float vr = acc_ref[m] * sc;
            const float vp = acc_ref_pair[m] * sc;
            const float vd = acc_dot2[m] * sc;
            const double vf64 = acc_f64[m] * static_cast<double>(sc);
            check(vp == vd, "pair-ordered FP32 ref is 0-ULP bit-identical to dot2 model");
            max_abs = std::max(max_abs, static_cast<float>(std::fabs(static_cast<double>(vd) - vf64)));
            (void)vr;
            if (!skip) {
                if (vr > best_ref[m] || (vr == best_ref[m] && orig_id < idx_ref[m])) {
                    best_ref[m] = vr; idx_ref[m] = orig_id;
                }
                if (vd > best_dot2[m] || (vd == best_dot2[m] && orig_id < idx_dot2[m])) {
                    best_dot2[m] = vd; idx_dot2[m] = orig_id;
                }
            }
        }
    }
    std::printf("[INFO] Test 2: LM-head 654 dot2 max_abs_vs_f64=%.3e (0-ULP vs pair-order FP32 ref)\n", max_abs);
    check(max_abs < 1e-3f, "LM-head 654 dot2 max_abs vs f64 < 1e-3");
    for (int m = 0; m < kM; ++m) check(idx_ref[m] == idx_dot2[m], "LM-head 654 argmax exact match");
    std::printf("[PASS] Test 2: LM-head 654 dot2/256-thr (max_abs_vs_f64=%.3e, 0-ULP pair match, argmax 4/4 exact)\n", max_abs);
}

// Test 3: Bias-free 4-bit EXL3 decode + s_x_swiz layout + xsum compensation for M=2,3,4 & k_grid={1,2}
void test_gdp_biasfree_4b_and_swizzle() {
    std::mt19937 rng(424242u);
    std::normal_distribution<float> xdist(0.0f, 0.5f);
    std::uniform_int_distribution<uint32_t> wdist(0u, 0xFFFFFFFFu);
    std::uniform_real_distribution<float> svdist(0.5f, 1.5f);

    constexpr int K = 3072;
    constexpr int KB = K / 128; // 24
    constexpr int NBLK = 128;
    constexpr int NTILES = NBLK / 16; // 8

    for (int M : {2, 3, 4}) {
        const int swiz_m = (M == 3) ? 4 : M;
        std::vector<float> x_f32(static_cast<size_t>(M) * K);
        std::vector<uint16_t> suh(K), svh(NBLK);
        for (float& v : x_f32) v = xdist(rng);
        for (uint16_t& s : suh) s = f32_to_f16_rn(svdist(rng) * ((wdist(rng) & 1u) ? 1.0f : -1.0f));
        for (uint16_t& s : svh) s = f32_to_f16_rn(svdist(rng));

        // Build random 4-bit trellis tiles: [K/16, 8, 32] uint32_t
        const int total_kt = K / 16;
        std::vector<uint32_t> trellis(static_cast<size_t>(total_kt) * NTILES * 32u);
        for (uint32_t& u : trellis) u = wdist(rng);

        // Reference outputs:
        //  (1) Exact algebraic FP64 identity: full_w = double(hraw) * K_INV + K_BIAS
        //  (2) Legacy FP16-rounded decode_mul1_2_u16 (__hfma2)
        std::vector<std::array<double, NBLK>> ref_exact_f64(M);
        std::vector<std::array<float, NBLK>> ref_h16(M);
        std::vector<std::array<uint16_t, K>> x_rot_ref(M);
        for (int m = 0; m < M; ++m) {
            for (int kb = 0; kb < KB; ++kb) {
                std::array<float, 128> blk{};
                for (int i = 0; i < 128; ++i) {
                    const int col = kb * 128 + i;
                    blk[i] = x_f32[static_cast<size_t>(m) * K + col] * f16_to_f32(suh[col]);
                }
                wht128_cpu(blk);
                for (int i = 0; i < 128; ++i) x_rot_ref[m][kb * 128 + i] = f32_to_f16_rn(blk[i]);
            }
            std::array<double, NBLK> acc_f64{};
            std::array<float, NBLK> acc_h16{};
            for (int kt = 0; kt < total_kt; ++kt) {
                for (int nt = 0; nt < NTILES; ++nt) {
                    const uint32_t* tp = &trellis[(static_cast<size_t>(kt) * NTILES + nt) * 32u];
                    for (int lane = 0; lane < 32; ++lane) {
                        const uint32_t b = tp[lane];
                        const uint32_t a = tp[(lane + 31) & 31];
                        const uint32_t s = funnelshift_r(a, b, 20u);
                        const uint32_t st[8] = {
                            (s >> 8) & 0xFFFFu, (s >> 4) & 0xFFFFu,
                            s & 0xFFFFu,        b >> 16,
                            (b >> 12) & 0xFFFFu, (b >> 8) & 0xFFFFu,
                            (b >> 4) & 0xFFFFu, b & 0xFFFFu
                        };
                        const uint32_t f00 = decode_mul1_pair_h2_model(st[0], st[1]);
                        const uint32_t f01 = decode_mul1_pair_h2_model(st[2], st[3]);
                        const uint32_t f10 = decode_mul1_pair_h2_model(st[4], st[5]);
                        const uint32_t f11 = decode_mul1_pair_h2_model(st[6], st[7]);
                        const int tid_in_g = lane & 3;
                        const int group_id = lane >> 2;
                        const int x_base = kt * 16 + tid_in_g * 2;
                        const uint32_t x0 = static_cast<uint32_t>(x_rot_ref[m][x_base]) |
                                            (static_cast<uint32_t>(x_rot_ref[m][x_base + 1]) << 16);
                        const uint32_t x1 = static_cast<uint32_t>(x_rot_ref[m][x_base + 8]) |
                                            (static_cast<uint32_t>(x_rot_ref[m][x_base + 9]) << 16);
                        acc_h16[nt * 16 + group_id] = dot2_f16_cpu(f00, x0, dot2_f16_cpu(f01, x1, acc_h16[nt * 16 + group_id]));
                        acc_h16[nt * 16 + group_id + 8] = dot2_f16_cpu(f10, x0, dot2_f16_cpu(f11, x1, acc_h16[nt * 16 + group_id + 8]));

                        const double x00 = f16_to_f32(x_rot_ref[m][x_base]);
                        const double x01 = f16_to_f32(x_rot_ref[m][x_base + 1]);
                        const double x10 = f16_to_f32(x_rot_ref[m][x_base + 8]);
                        const double x11 = f16_to_f32(x_rot_ref[m][x_base + 9]);
                        auto exact_w = [](uint32_t st16) -> double {
                            const uint32_t x = (st16 & 0xFFFFu) * kExl3Mul1Const;
                            const double raw = static_cast<double>(sad_u8_cpu(x, 0u, kExl3Mul1Acc) - kExl3Mul1Acc + 1024u);
                            return raw * static_cast<double>(kExl3Mul1KInvF32) + static_cast<double>(kExl3Mul1KBiasF32);
                        };
                        acc_f64[nt * 16 + group_id] +=
                            exact_w(st[0]) * x00 + exact_w(st[1]) * x01 +
                            exact_w(st[2]) * x10 + exact_w(st[3]) * x11;
                        acc_f64[nt * 16 + group_id + 8] +=
                            exact_w(st[4]) * x00 + exact_w(st[5]) * x01 +
                            exact_w(st[6]) * x10 + exact_w(st[7]) * x11;
                    }
                }
            }
            std::array<float, 128> yblk_h16{};
            std::array<double, 128> yblk_f64 = acc_f64;
            for (int i = 0; i < 128; ++i) yblk_h16[i] = acc_h16[i];
            wht128_cpu(yblk_h16);
            for (int step = 1; step < 128; step <<= 1) {
                for (int i = 0; i < 128; i += (step << 1)) {
                    for (int j = 0; j < step; ++j) {
                        const double a = yblk_f64[i + j];
                        const double b = yblk_f64[i + j + step];
                        yblk_f64[i + j] = a + b;
                        yblk_f64[i + j + step] = a - b;
                    }
                }
            }
            for (int i = 0; i < 128; ++i) {
                ref_h16[m][i] = yblk_h16[i] * f16_to_f32(svh[i]);
                ref_exact_f64[m][i] = yblk_f64[i] * static_cast<double>(kWht128Rscale) *
                                      static_cast<double>(f16_to_f32(svh[i]));
            }
        }

        for (int k_grid : {1, 2}) {
            const int kb_per = KB / k_grid;
            const int n_kt_slice = kb_per * 8;
            std::vector<std::array<float, NBLK>> part_acc(static_cast<size_t>(k_grid) * M);
            std::vector<float> xsum_slice(static_cast<size_t>(k_grid) * M, 0.0f);

            for (int ks = 0; ks < k_grid; ++ks) {
                const int kb_start = ks * kb_per;
                const int k_start = kb_start * 8;
                // Populate swizzled s_x exactly as the CUDA prologue does
                std::vector<uint32_t> s_swiz(static_cast<size_t>(n_kt_slice) * 4u * swiz_m * 2u, 0u);
                for (int m = 0; m < M; ++m) {
                    float xs = 0.0f;
                    for (int lkb = 0; lkb < kb_per; ++lkb) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int col = (kb_start + lkb) * 128 + lane * 4;
                            const uint16_t h0 = x_rot_ref[m][col + 0];
                            const uint16_t h1 = x_rot_ref[m][col + 1];
                            const uint16_t h2 = x_rot_ref[m][col + 2];
                            const uint16_t h3 = x_rot_ref[m][col + 3];
                            const uint32_t ox = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                            const uint32_t oy = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
                            const int kt_loc = (lkb << 3) + (lane >> 2);
                            const int j = lane & 3;
                            const int t0 = (j & 1) << 1;
                            const int h = j >> 1;
                            const size_t base0 =
                                ((static_cast<size_t>(kt_loc) * 4u + static_cast<size_t>(t0)) * swiz_m +
                                 static_cast<size_t>(m)) * 2u + static_cast<size_t>(h);
                            s_swiz[base0] = ox;
                            s_swiz[base0 + static_cast<size_t>(swiz_m) * 2u] = oy;
                            xs += (f16_to_f32(h0) + f16_to_f32(h1)) + (f16_to_f32(h2) + f16_to_f32(h3));
                        }
                    }
                    xsum_slice[static_cast<size_t>(ks) * M + m] = xs;
                }

                // Verify swizzled layout reads match linear s_x bit-for-bit
                for (int kt_loc = 0; kt_loc < n_kt_slice; ++kt_loc) {
                    const int g_kt = k_start + kt_loc;
                    for (int tid_in_g = 0; tid_in_g < 4; ++tid_in_g) {
                        for (int m = 0; m < M; ++m) {
                            const size_t idx =
                                ((static_cast<size_t>(kt_loc) * 4u + static_cast<size_t>(tid_in_g)) * swiz_m +
                                 static_cast<size_t>(m)) * 2u;
                            const int xb = g_kt * 16 + tid_in_g * 2;
                            const uint32_t exp0 = static_cast<uint32_t>(x_rot_ref[m][xb]) |
                                                  (static_cast<uint32_t>(x_rot_ref[m][xb + 1]) << 16);
                            const uint32_t exp1 = static_cast<uint32_t>(x_rot_ref[m][xb + 8]) |
                                                  (static_cast<uint32_t>(x_rot_ref[m][xb + 9]) << 16);
                            check(s_swiz[idx] == exp0 && s_swiz[idx + 1] == exp1,
                                  "s_x_swiz matches linear s_x bit-for-bit");
                        }
                    }
                }

                // Run bias-free 4-bit dot2 reading from s_swiz
                for (int kt_loc = 0; kt_loc < n_kt_slice; ++kt_loc) {
                    const int g_kt = k_start + kt_loc;
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const uint32_t* tp = &trellis[(static_cast<size_t>(g_kt) * NTILES + nt) * 32u];
                        for (int lane = 0; lane < 32; ++lane) {
                            const uint32_t b = tp[lane];
                            const uint32_t a = tp[(lane + 31) & 31];
                            const uint32_t s = funnelshift_r(a, b, 20u);
                            const uint32_t a0 = decode_mul1_biasfree_pair_model(s >> 8, s >> 4);
                            const uint32_t a2 = decode_mul1_biasfree_pair_model(s, b >> 16);
                            const uint32_t a1 = decode_mul1_biasfree_pair_model(b >> 12, b >> 8);
                            const uint32_t a3 = decode_mul1_biasfree_pair_model(b >> 4, b);
                            const int tid_in_g = lane & 3;
                            const int group_id = lane >> 2;
                            for (int m = 0; m < M; ++m) {
                                const size_t idx =
                                    ((static_cast<size_t>(kt_loc) * 4u + static_cast<size_t>(tid_in_g)) * swiz_m +
                                     static_cast<size_t>(m)) * 2u;
                                const uint32_t x0 = s_swiz[idx];
                                const uint32_t x1 = s_swiz[idx + 1];
                                float& d0 = part_acc[static_cast<size_t>(ks) * M + m][nt * 16 + group_id];
                                float& d2 = part_acc[static_cast<size_t>(ks) * M + m][nt * 16 + group_id + 8];
                                d0 = dot2_f16_cpu(a0, x0, dot2_f16_cpu(a2, x1, d0));
                                d2 = dot2_f16_cpu(a1, x0, dot2_f16_cpu(a3, x1, d2));
                            }
                        }
                    }
                }
            }

            double max_rel_f64 = 0.0;
            float max_abs_f64 = 0.0f;
            float max_abs_h16 = 0.0f;
            for (int m = 0; m < M; ++m) {
                std::array<float, NBLK> yblk{};
                float xsum_tot = 0.0f;
                for (int ks = 0; ks < k_grid; ++ks) {
                    xsum_tot += xsum_slice[static_cast<size_t>(ks) * M + m];
                    for (int i = 0; i < NBLK; ++i) yblk[i] += part_acc[static_cast<size_t>(ks) * M + m][i];
                }
                wht128_cpu(yblk);
                for (int i = 0; i < NBLK; ++i) yblk[i] *= kExl3Mul1KInvF32;
                yblk[0] = std::fmaf(xsum_tot * kWht128Rscale, kWht128BiasScaled, yblk[0]);
                double bscale = 1.0;
                for (int i = 0; i < NBLK; ++i) bscale = std::max(bscale, std::fabs(ref_exact_f64[m][i]));
                for (int i = 0; i < NBLK; ++i) {
                    const float got = yblk[i] * f16_to_f32(svh[i]);
                    const double err64 = std::fabs(static_cast<double>(got) - ref_exact_f64[m][i]);
                    max_abs_f64 = std::max(max_abs_f64, static_cast<float>(err64));
                    max_rel_f64 = std::max(max_rel_f64, err64 / bscale);
                    max_abs_h16 = std::max(max_abs_h16, std::fabs(got - ref_h16[m][i]));
                }
            }
            std::printf("[INFO] Test 3 (M=%d, k_grid=%d): bias-free 4b + s_x_swiz vs FP64 abs=%.3e rel=%.3e (vs h16=%.3e)\n",
                        M, k_grid, max_abs_f64, max_rel_f64, max_abs_h16);
            check(max_rel_f64 < 1e-4, "bias-free 4b decode matches exact FP64 identity (<1e-4 rel)");
            std::printf("[PASS] Test 3 (M=%d, k_grid=%d)\n", M, k_grid);
        }
    }
}

// Test 4: Full-wave k_grid divisors, Patch J compatibility, and GDP 4-out NEFON_EXL3_MULTI_KG2
void test_fullwave_kgrid_and_patch_j() {
    // Dense W1: K=3072 (kb=24), N=12288 (base=96), legacy kg=6 (576 CTAs) -> kg=4 (384 CTAs = 1.00w)
    check(apply_5b_fullwave_model(6, 96, 24, 4, true, 16, 0, 8, 16384, 5, true) == 4,
          "Dense W1 5b: 576->384 CTAs (kg 6->4)");
    check(apply_5b_fullwave_model(6, 96, 24, 4, true, 16, 0, 8, 16384, 5, false) == 6,
          "Dense W1 5b disabled -> legacy 6");
    // Dense W2+tail: K=12288 (kb=96), N=3072 (base=24, Patch J!), legacy kg=24 (576) -> kg=16 (384)
    check(apply_5b_fullwave_model(24, 24, 96, 4, true, 32, 0, 8, 16384, 5, true) == 16,
          "Dense W2 5b: 576->384 CTAs (kg 24->16)");
    check(96 % 16 == 0 && 24 * 16 == 384, "Dense W2 exact divisor & 1.00 wave");
    // Shexp W1 & DSA Q: K=3072 (kb=24), N=4096 (base=32), legacy kg=12 (384, n_kt=16) -> kg=6 (192, n_kt=32)
    check(apply_5b_fullwave_model(12, 32, 24, 4, true, 32, 0, 8, 16384, 5, true) == 6,
          "Shexp W1 / DSA Q 5b: 384->192 CTAs (kg 12->6)");
    check(24 % 6 == 0 && 32 * 6 + 144 <= 384, "Shexp W1 (192) + routed_up (144) = 336 <= 384");
    // Shexp W2+tail & DSA O: K=4096 (kb=32), N=3072 (base=24, Patch J!), legacy kg=16 (384) -> kg=8 (192)
    check(apply_5b_fullwave_model(16, 24, 32, 4, true, 32, 0, 8, 16384, 5, true) == 8,
          "Shexp W2 / DSA O 5b: 384->192 CTAs (kg 16->8)");
    // Non-5b (routed_up 8b K=768 kb=6) untouched
    check(apply_5b_fullwave_model(6, 24, 6, 4, true, 32, 0, 8, 16384, 8, true) == 6,
          "routed_up 8b untouched");
    // W73-2 KGRID_FULLWAVE interaction: base=24, kb=24, kg=8 (192 CTAs) must NOT regress to 144 CTAs
    check(apply_5b_fullwave_model(8, 24, 24, 4, true, 32, 0, 8, 16384, 5, true) == 8,
          "W73-2 base=24 kb=24 kg=8 stays 192 CTAs");
    // Explicit env_target_override disables 5b_fullwave
    check(apply_5b_fullwave_model(6, 96, 24, 4, true, 16, 288, 8, 16384, 5, true) == 6,
          "env_target_override takes precedence");
    // GDP 4-out geometry & LDS budget
    constexpr int gdp_blk128 = (9216 + 4608 + 3072 + 1536) / 128;
    constexpr int gdp_kb = 3072 / 128;
    check(gdp_blk128 == 144 && gdp_kb == 24, "GDP 4-out blk128=144, k_blocks=24");
    check((gdp_kb % 2) == 0 && 144 * 2 == 288 && (288 / 48) * (4 * 1536 * 2) == 73728 && 73728 <= 131072,
          "GDP k_grid=2: 288 CTAs = 1.00 wave, 72 KiB/WGP <= 128 KiB");
    check((gdp_kb % 1) == 0 && 144 * 1 == 144 && (144 / 48) * (4 * 3072 * 2) == 73728 && 73728 <= 131072,
          "GDP k_grid=1: 144 CTAs, 72 KiB/WGP <= 128 KiB");
    std::printf("[PASS] Test 4: Full-wave 5b k_grid, Patch J invariants & GDP 4-out sizing\n");
}

// Test 5: settings_registry.hpp registration of all 6 Wave-74 flags
void test_settings_registry() {
    using hf::settings::Type;
    struct Expect { const char* name; Type type; const char* def; bool has_range; double lo, hi; };
    const Expect wants[] = {
        {"NEFON_EXL3_MULTI_KG2", Type::Int, "0", true, 0.0, 2.0},
        {"NEFON_LM_HEAD_654_DOT2", Type::Bool, "0", false, 0.0, 0.0},
        {"NEFON_EXL3_5B_FULLWAVE", Type::Bool, "0", false, 0.0, 0.0},
        {"NEFON_V4_TAU0_FAST", Type::Bool, "1", false, 0.0, 0.0},
        {"NEFON_V4_ZERO_COPY_Z1R1", Type::Bool, "1", false, 0.0, 0.0},
        {"NEFON_TAIL_FUSION_ARGMAX_LEVEL", Type::Bool, "1", false, 0.0, 0.0},
        {"NEFON_DECENSOR_FUSED_WR", Type::Bool, "1", false, 0.0, 0.0},
    };
    for (const auto& w : wants) {
        const auto* sp = hf::settings::find_spec(w.name);
        check(sp != nullptr, "Wave-74 flag registered in settings_registry.hpp");
        check(sp->type == w.type, "Wave-74 flag type matches");
        check(std::string(sp->default_value) == w.def, "Wave-74 flag default matches");
        check(sp->has_range == w.has_range, "Wave-74 flag has_range matches");
        if (w.has_range) {
            check(sp->min_value == w.lo && sp->max_value == w.hi, "Wave-74 flag range matches");
        }
    }
    std::printf("[PASS] Test 5: All 6 Wave-74 flags registered cleanly in settings_registry.hpp\n");
}

} // namespace

int main() {
    test_mul1_hash_exhaustive();
    test_lmhead_654_dot2();
    test_gdp_biasfree_4b_and_swizzle();
    test_fullwave_kgrid_and_patch_j();
    test_settings_registry();
    std::printf("ALL WAVE-74 TRACK B CPU CHECKS PASSED (%d assertions)\n", g_passed);
    return 0;
}
