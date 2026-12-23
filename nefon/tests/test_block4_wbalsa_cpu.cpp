// ============================================================================
// Block 4A: Exhaustive C++20 CPU Verification Suite for W-BALSA / RQ-BALSA /
//           Page-BALSA / GVR (0% GPU — standalone compilation!)
// ============================================================================

#include "nemochonk_wbalsa.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace hf::nemochonk::wbalsa;

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                     \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n",                       \
                         __FILE__, __LINE__, ##__VA_ARGS__);                      \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

static double compute_sqnr_db(const std::vector<float>& ref, const std::vector<float>& approx) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double e = r - static_cast<double>(approx[i]);
        sig += r * r;
        err += e * e;
    }
    if (err <= 1e-24) return 99.9;
    return 10.0 * std::log10(std::max(sig, 1e-24) / err);
}

// ----------------------------------------------------------------------------
// Test 1: Subspace R-WHT-64(+)64, R-WHT-32, R-WHT-32(+)64(+)32 Orthogonality
// ----------------------------------------------------------------------------
static void test_subspace_rwht_orthogonality() {
    std::printf("=== Test 1: Subspace R-WHT Orthogonality & Isolation ===\n");
    const uint64_t sp = 0x123456789ABCDEF0ULL;
    const uint64_t sm = 0xFEDCBA9876543210ULL;
    const uint64_t st = 0x0F1E2D3C4B5A6978ULL;

    // 1a. Full 32x32 matrix Q32 orthogonality
    std::vector<double> Q32(32 * 32, 0.0);
    for (int col = 0; col < 32; ++col) {
        float e[32] = {};
        e[col] = 1.0f;
        rwht_32_forward(e, sp);
        for (int row = 0; row < 32; ++row) Q32[row * 32 + col] = e[row];
    }
    double err32 = 0.0;
    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < 32; ++j) {
            double s = 0.0;
            for (int r = 0; r < 32; ++r) s += Q32[r * 32 + i] * Q32[r * 32 + j];
            err32 = std::max(err32, std::fabs(s - (i == j ? 1.0 : 0.0)));
        }
    }
    CHECK(err32 < 1e-6, "R-WHT-32 orthogonality error %.3e >= 1e-6", err32);

    // 1b. Full 128x128 matrix Q64x64 orthogonality + ZERO cross-subspace mixing
    std::vector<double> Q128(128 * 128, 0.0);
    for (int col = 0; col < 128; ++col) {
        float e[128] = {};
        e[col] = 1.0f;
        rwht_64x64_forward(e, sp, st);
        for (int row = 0; row < 128; ++row) Q128[row * 128 + col] = e[row];
    }
    double err64x64 = 0.0;
    double cross_mix_64 = 0.0;
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            double s = 0.0;
            for (int r = 0; r < 128; ++r) s += Q128[r * 128 + i] * Q128[r * 128 + j];
            err64x64 = std::max(err64x64, std::fabs(s - (i == j ? 1.0 : 0.0)));
            if ((i < 64) != (j < 64)) {
                cross_mix_64 = std::max(cross_mix_64, std::fabs(Q128[i * 128 + j]));
            }
        }
    }
    CHECK(err64x64 < 1e-6, "R-WHT-64(+)64 orthogonality error %.3e >= 1e-6", err64x64);
    CHECK(cross_mix_64 == 0.0, "R-WHT-64(+)64 leaked across split boundary: %.3e", cross_mix_64);

    // 1c. Full 128x128 matrix Q32_64_32 orthogonality + ZERO cross-subspace mixing
    std::vector<double> Q363(128 * 128, 0.0);
    for (int col = 0; col < 128; ++col) {
        float e[128] = {};
        e[col] = 1.0f;
        rwht_32_64_32_forward(e, sp, sm, st);
        for (int row = 0; row < 128; ++row) Q363[row * 128 + col] = e[row];
    }
    double err363 = 0.0;
    double cross_mix_363 = 0.0;
    auto blk_id = [](int idx) { return (idx < 32) ? 0 : ((idx < 96) ? 1 : 2); };
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            double s = 0.0;
            for (int r = 0; r < 128; ++r) s += Q363[r * 128 + i] * Q363[r * 128 + j];
            err363 = std::max(err363, std::fabs(s - (i == j ? 1.0 : 0.0)));
            if (blk_id(i) != blk_id(j)) {
                cross_mix_363 = std::max(cross_mix_363, std::fabs(Q363[i * 128 + j]));
            }
        }
    }
    CHECK(err363 < 1e-6, "R-WHT-32(+)64(+)32 orthogonality error %.3e >= 1e-6", err363);
    CHECK(cross_mix_363 == 0.0, "R-WHT-32(+)64(+)32 leaked across blocks: %.3e", cross_mix_363);

    // 1d. 10,000 random inner-product & inverse round-trip checks
    std::mt19937_64 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double max_ip_err = 0.0;
    double max_inv_err = 0.0;
    for (int t = 0; t < 10000; ++t) {
        float a[128], b[128], ra[128], rb[128];
        double dot_ref = 0.0, dot_rot = 0.0;
        for (int i = 0; i < 128; ++i) {
            a[i] = ra[i] = nd(rng);
            b[i] = rb[i] = nd(rng);
            dot_ref += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        rwht_64x64_forward(ra, sp, st);
        rwht_64x64_forward(rb, sp, st);
        for (int i = 0; i < 128; ++i) {
            dot_rot += static_cast<double>(ra[i]) * static_cast<double>(rb[i]);
        }
        max_ip_err = std::max(max_ip_err, std::fabs(dot_rot - dot_ref));
        rwht_64x64_inverse(ra, sp, st);
        for (int i = 0; i < 128; ++i) {
            max_inv_err = std::max(max_inv_err, std::fabs(static_cast<double>(ra[i] - a[i])));
        }
    }
    CHECK(max_ip_err < 1e-4, "Inner product error %.3e", max_ip_err);
    CHECK(max_inv_err < 1e-5, "Inverse roundtrip error %.3e", max_inv_err);
    std::printf("  R-WHT-32 err=%.2e, 64(+)64 err=%.2e (cross=0), 32(+)64(+)32 err=%.2e (cross=0)\n",
                err32, err64x64, err363);
    std::printf("  10K random pairs: max_ip_err=%.2e, max_inv_err=%.2e\n", max_ip_err, max_inv_err);
}

// ----------------------------------------------------------------------------
// Test 2: Tikhonov-Floored Biorthogonal Basis at 10^6 Condition Number
// ----------------------------------------------------------------------------
static std::vector<double> make_random_ortho(int n, std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> A(static_cast<size_t>(n) * n);
    for (auto& v : A) v = nd(rng);
    // Modified Gram-Schmidt (2 passes for machine-precision orthogonality)
    for (int j = 0; j < n; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < j; ++k) {
                double dot = 0.0;
                for (int i = 0; i < n; ++i) dot += A[i * n + k] * A[i * n + j];
                for (int i = 0; i < n; ++i) A[i * n + j] -= dot * A[i * n + k];
            }
        }
        double nrm = 0.0;
        for (int i = 0; i < n; ++i) nrm += A[i * n + j] * A[i * n + j];
        nrm = std::sqrt(nrm);
        for (int i = 0; i < n; ++i) A[i * n + j] /= nrm;
    }
    return A;
}

static std::vector<double> build_spd_with_spectrum(
    const std::vector<double>& Q,
    const std::vector<double>& eigs,
    int n)
{
    std::vector<double> C(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int k = 0; k < n; ++k) s += Q[i * n + k] * eigs[k] * Q[j * n + k];
            C[i * n + j] = s;
        }
    }
    return C;
}

static void test_tikhonov_biorthogonality() {
    std::printf("=== Test 2: Tikhonov Biorthogonality @ 10^6 Condition Number ===\n");
    constexpr int D = 128;
    std::mt19937_64 rng(20261223);
    const auto Qk = make_random_ortho(D, rng);
    const auto Qq = make_random_ortho(D, rng);

    // Case A: cond(sigma) ~ 10^6 (key spectrum spans 1..1e-12, query spectrum moderate 1..1e-1)
    //         -> cond(C_k) = 10^12, cond(L_k) = 10^6, cond(C_q) = 10, cond(M) ~ 10^6!
    std::vector<double> eig_k_a(D), eig_q_a(D);
    for (int i = 0; i < D; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(D - 1);
        eig_k_a[i] = std::pow(10.0, -12.0 * t); // sigma(L_k) spans 1..1e-6
        eig_q_a[i] = std::pow(10.0, -1.0 * t);  // well-conditioned L_q (cond ~ 3.16)
    }
    const auto Ck_a = build_spd_with_spectrum(Qk, eig_k_a, D);
    const auto Cq_a = build_spd_with_spectrum(Qq, eig_q_a, D);

    const BalsaBasis raw_a = build_tikhonov_balsa_basis_from_cov(Ck_a, Cq_a, D, 0.0);
    const BalsaBasis reg_a = build_tikhonov_balsa_basis_from_cov(Ck_a, Cq_a, D, 1e-2);

    std::printf("  Case A (cond(sigma)~1e6, cond(C_q)=10): raw cond=%.2e ||Tk||=%.2f | reg cond=%.2f ||Tk||=%.2f floored=%d\n",
                raw_a.cond_raw, raw_a.tk_op_norm, reg_a.cond_reg, reg_a.tk_op_norm, reg_a.n_floored_modes);
    std::printf("    Case A biorth_err_f64=%.2e, biorth_err_f32=%.2e\n",
                reg_a.biorth_err_f64, reg_a.biorth_err_f32);

    CHECK(reg_a.cond_raw > 5e5, "Case A should hit ~10^6 condition number, got %.2e", reg_a.cond_raw);
    CHECK(reg_a.cond_reg <= 100.0 + 1e-6, "Tikhonov floor failed to cap cond_reg <= 100: %.4f", reg_a.cond_reg);
    CHECK(reg_a.biorth_err_f64 < 1e-12, "Case A FP64 biorth err %.3e >= 1e-12", reg_a.biorth_err_f64);
    CHECK(reg_a.biorth_err_f32 < 1e-5, "Case A FP32 biorth err %.3e >= 1e-5", reg_a.biorth_err_f32);
    CHECK(reg_a.tk_op_norm < raw_a.tk_op_norm * 0.05, "Tikhonov should dramatically reduce ||T_k||_2");

    // Case B: Doubly ill-conditioned cond(C_k)=10^6 AND cond(C_q)=10^6
    std::vector<double> eig_k_b(D), eig_q_b(D);
    for (int i = 0; i < D; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(D - 1);
        eig_k_b[i] = std::pow(10.0, -6.0 * t);
        eig_q_b[i] = std::pow(10.0, -6.0 * t);
    }
    const auto Ck_b = build_spd_with_spectrum(Qk, eig_k_b, D);
    const auto Cq_b = build_spd_with_spectrum(Qq, eig_q_b, D);
    const BalsaBasis reg_b = build_tikhonov_balsa_basis_from_cov(Ck_b, Cq_b, D, 1e-2);
    std::printf("  Case B (cond(C_k)=1e6, cond(C_q)=1e6): raw cond=%.2e | reg cond=%.2f biorth_f64=%.2e biorth_f32=%.2e\n",
                reg_b.cond_raw, reg_b.cond_reg, reg_b.biorth_err_f64, reg_b.biorth_err_f32);
    CHECK(reg_b.biorth_err_f64 < 1e-12, "Case B FP64 biorth err %.3e >= 1e-12", reg_b.biorth_err_f64);
    CHECK(reg_b.cond_reg <= 100.0 + 1e-6, "Case B cond_reg %.4f > 100", reg_b.cond_reg);
}

// ----------------------------------------------------------------------------
// Test 3: Exhaustive FP8-Ceil & FP16-Ceil Soundness (0 Violations!)
// ----------------------------------------------------------------------------
static void test_exhaustive_fp8_fp16_ceil() {
    std::printf("=== Test 3: Exhaustive FP8-Ceil & FP16-Ceil Soundness ===\n");
    int fp8_viol = 0;
    int fp16_viol = 0;

    // 3a. Exhaustive OCP FP8 E4M3FN finite codes (0x00..0x7E positive, 0x80..0xFE negative)
    for (int s = 0; s < 2; ++s) {
        for (int mag = 0; mag <= 0x7E; ++mag) {
            const uint8_t code = static_cast<uint8_t>((s << 7) | mag);
            const float val = fp8_e4m3fn_code_to_f32(code);
            bool ov = false;
            const uint8_t enc = f32_to_fp8_e4m3fn_ceil_code(val, &ov);
            const float dec = fp8_e4m3fn_code_to_f32(enc);
            if (ov || dec < val || (val > 0.0f && dec != val) || (val < 0.0f && dec != val)) {
                ++fp8_viol;
            }
            // Test nextafter toward +inf and -inf
            const float up = std::nextafter(val, std::numeric_limits<float>::infinity());
            const float dn = std::nextafter(val, -std::numeric_limits<float>::infinity());
            bool ov_u = false, ov_d = false;
            const uint8_t cu = f32_to_fp8_e4m3fn_ceil_code(up, &ov_u);
            const uint8_t cd = f32_to_fp8_e4m3fn_ceil_code(dn, &ov_d);
            if (!ov_u && fp8_e4m3fn_code_to_f32(cu) < up) ++fp8_viol;
            if (val == 448.0f && !ov_u) ++fp8_viol; // 448 + ULP MUST signal overflow!
            if (!ov_d && fp8_e4m3fn_code_to_f32(cd) < dn) ++fp8_viol;
        }
    }
    // Check NaN code skipped
    CHECK(std::isnan(fp8_e4m3fn_code_to_f32(0x7Fu)), "0x7F must be NaN");
    CHECK(std::isnan(fp8_e4m3fn_code_to_f32(0xFFu)), "0xFF must be NaN");

    // 3b. Exhaustive ALL finite IEEE-754 FP16 values + neighbors
    int fp16_codes_checked = 0;
    for (int s = 0; s < 2; ++s) {
        for (int mag = 0; mag <= 0x7BFF; ++mag) {
            const uint16_t h = static_cast<uint16_t>((s << 15) | mag);
            const float val = fp16_bits_to_f32(h);
            const uint16_t he = f32_to_fp16_ceil_bits(val);
            const float dec = fp16_bits_to_f32(he);
            if (dec < val || (val != 0.0f && dec != val)) ++fp16_viol;

            const float up = std::nextafter(val, std::numeric_limits<float>::infinity());
            const float dn = std::nextafter(val, -std::numeric_limits<float>::infinity());
            if (fp16_bits_to_f32(f32_to_fp16_ceil_bits(up)) < up) ++fp16_viol;
            if (fp16_bits_to_f32(f32_to_fp16_ceil_bits(dn)) < dn) ++fp16_viol;
            ++fp16_codes_checked;
        }
    }

    // 3c. 1,000,000 random finite floats across subnormals, normals, huge, negative
    std::mt19937_64 rng(999111);
    std::uniform_int_distribution<uint32_t> udist(0u, 0xFFFFFFFFu);
    int checked_rand = 0;
    int fp8_scaled_viol = 0;
    int fp16_rand_viol = 0;
    int fp8_raw_viol = 0;
    int fp8_min_viol = 0;
    int fp16_min_viol = 0;

    while (checked_rand < 1000000) {
        float x = 0.0f;
        if (checked_rand < 200000) {
            // Subnormals and ultra-small normals
            const uint32_t u = (udist(rng) & 0x80000000u) | (udist(rng) & 0x01FFFFFFu);
            x = bitcast_u32_f32(u);
        } else if (checked_rand < 600000) {
            // Uniform bit-pattern finite floats (covers ALL exponents -149..+127!)
            const uint32_t u = udist(rng);
            x = bitcast_u32_f32(u);
        } else if (checked_rand < 850000) {
            // Dense in FP8 range [0, 448]
            std::uniform_real_distribution<float> r(0.0f, 448.0f);
            x = r(rng);
        } else {
            // Dense around FP8 subnormals & FP16 max [0, 0.02] and [440, 65536]
            if (checked_rand & 1) {
                std::uniform_real_distribution<float> r(-0.02f, 0.02f);
                x = r(rng);
            } else {
                std::uniform_real_distribution<float> r(440.0f, 65600.0f);
                x = r(rng);
            }
        }
        if (!std::isfinite(x)) continue;
        ++checked_rand;

        // FP16-ceil soundness + minimality
        const uint16_t h16 = f32_to_fp16_ceil_bits(x);
        const float d16 = fp16_bits_to_f32(h16);
        if (d16 < x) ++fp16_rand_viol;
        if (std::isfinite(d16) && d16 > -kFp16MaxFinite) {
            uint16_t hprev = h16;
            if (hprev == 0x0000u || hprev == 0x8000u) {
                hprev = 0x8001u;
            } else if ((hprev & 0x8000u) == 0u) {
                hprev = static_cast<uint16_t>(hprev - 1u);
            } else {
                hprev = static_cast<uint16_t>(hprev + 1u);
            }
            if (fp16_bits_to_f32(hprev) >= x) ++fp16_min_viol;
        }

        // FP8-ceil raw soundness (for x <= 448.0f) + minimality
        if (x <= kFp8E4M3FnMax) {
            bool ov = false;
            const uint8_t c8 = f32_to_fp8_e4m3fn_ceil_code(x, &ov);
            const float d8 = fp8_e4m3fn_code_to_f32(c8);
            if (ov || d8 < x) ++fp8_raw_viol;
            if (d8 > -kFp8E4M3FnMax) {
                uint8_t cprev = c8;
                if (cprev == 0x00u || cprev == 0x80u) {
                    cprev = 0x81u;
                } else if ((cprev & 0x80u) == 0u) {
                    cprev = static_cast<uint8_t>(cprev - 1u);
                } else {
                    cprev = static_cast<uint8_t>(cprev + 1u);
                }
                if (fp8_e4m3fn_code_to_f32(cprev) >= x) ++fp8_min_viol;
            }
        }

        // FP8-ceil scaled soundness across ALL finite floats including FLT_MAX & subnormals!
        if (x >= 0.0f) {
            const float sc = compute_fp8_e4m3fn_pow2_scale(x);
            bool ov = false;
            const uint8_t c8 = f32_to_fp8_e4m3fn_ceil_scaled(x, sc, &ov);
            const double val_d = static_cast<double>(fp8_e4m3fn_code_to_f32(c8)) * static_cast<double>(sc);
            if (ov || val_d < static_cast<double>(x)) ++fp8_scaled_viol;
        }
    }

    CHECK(fp8_viol == 0, "FP8 exhaustive violations: %d", fp8_viol);
    CHECK(fp16_viol == 0, "FP16 exhaustive violations: %d", fp16_viol);
    CHECK(fp8_raw_viol == 0, "FP8 raw random violations: %d", fp8_raw_viol);
    CHECK(fp8_scaled_viol == 0, "FP8 scaled random violations: %d", fp8_scaled_viol);
    CHECK(fp16_rand_viol == 0, "FP16 random violations: %d", fp16_rand_viol);
    CHECK(fp8_min_viol == 0, "FP8 minimality violations: %d", fp8_min_viol);
    CHECK(fp16_min_viol == 0, "FP16 minimality violations: %d", fp16_min_viol);

    std::printf("  Exhaustive FP8 (254 finite + neighbors): viol=%d\n", fp8_viol);
    std::printf("  Exhaustive FP16 (%d finite + neighbors): viol=%d\n", fp16_codes_checked, fp16_viol);
    std::printf("  1,000,000 random finite floats: fp8_raw_viol=%d, fp8_scaled_viol=%d, fp8_min_viol=%d, fp16_viol=%d, fp16_min_viol=%d\n",
                fp8_raw_viol, fp8_scaled_viol, fp8_min_viol, fp16_rand_viol, fp16_min_viol);
}

// ----------------------------------------------------------------------------
// Test 4: 100,000 (q, k_hat) Stress Sweep — W-BALSA-38, RQ-BALSA-28 (sign64 & 2bit32),
//         INT4 7.5f Dequantized-Norm Inflation, Negative-Head Tightness & SQNR Gain
// ----------------------------------------------------------------------------
static void test_100k_bound_stress_and_sqnr() {
    std::printf("=== Test 4: 100,000 (q, k_hat) Bound Stress Sweep & SQNR Gain ===\n");
    constexpr int H = 32;
    constexpr int D = 128;
    constexpr int N_PAIRS = 100000;
    const uint64_t seed_p = 0x1111222233334444ULL;
    const uint64_t seed_m = 0x5555666677778888ULL;
    const uint64_t seed_t = 0x9999AAAABBBBCCCCULL;

    std::mt19937_64 rng(777888);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Mixed signed ReLU weights: 24 positive, 8 negative
    float w[H];
    for (int h = 0; h < H; ++h) {
        w[h] = (h % 4 == 0) ? -(0.3f + 0.1f * static_cast<float>(h % 7))
                            :  (0.4f + 0.15f * static_cast<float>(h % 5));
    }

    int viol_w38 = 0, viol_rq_s64 = 0, viol_rq_2b32 = 0, viol_vault = 0;
    int preq_norm_fail_count = 0;
    int neg_head_tighter_count = 0;
    double neg_head_gap_sum = 0.0;
    int overflow_tested = 0;

    // Also measure SQNR gain of R-WHT-64(+)64 vs raw unrotated anisotropic BALSA prefix!
    constexpr int N_SQNR = 4096;
    std::vector<float> raw_prefix_ref(N_SQNR * 64), raw_prefix_deq(N_SQNR * 64);
    std::vector<float> rot_prefix_ref(N_SQNR * 64), rot_prefix_deq(N_SQNR * 64);
    std::vector<float> wht128_ref(N_SQNR * 128), wht128_deq(N_SQNR * 128);
    for (int i = 0; i < N_SQNR; ++i) {
        float k[128], kw[128], k128[128];
        for (int d = 0; d < 128; ++d) {
            // Anisotropic power-law spectrum + spike modes 0..1 (like real Core v6 BALSA!)
            const float sig = std::pow(static_cast<float>(d + 1), -0.65f) + 0.04f;
            k[d] = nd(rng) * sig;
        }
        k[0] += 3.5f * nd(rng);
        k[1] += 2.2f * nd(rng);
        std::copy(k, k + 128, kw);
        std::copy(k, k + 128, k128);
        rwht_64x64_forward(kw, seed_p, seed_t);
        fwht_64(k128);
        fwht_64(k128 + 64);
        // Full 128 butterfly
        for (int j = 0; j < 64; ++j) {
            const float a = k128[j], b = k128[j + 64];
            k128[j] = (a + b) * 0.7071067811865476f;
            k128[j + 64] = (a - b) * 0.7071067811865476f;
        }
        uint8_t pk[16];
        uint16_t sc = 0;
        for (int g = 0; g < 2; ++g) {
            std::copy(k + g * 32, k + (g + 1) * 32, raw_prefix_ref.data() + i * 64 + g * 32);
            quantize_int4_group32_midriser(k + g * 32, pk, &sc, raw_prefix_deq.data() + i * 64 + g * 32);
            std::copy(kw + g * 32, kw + (g + 1) * 32, rot_prefix_ref.data() + i * 64 + g * 32);
            quantize_int4_group32_midriser(kw + g * 32, pk, &sc, rot_prefix_deq.data() + i * 64 + g * 32);
        }
        for (int g = 0; g < 4; ++g) {
            std::copy(k128 + g * 32, k128 + (g + 1) * 32, wht128_ref.data() + i * 128 + g * 32);
            quantize_int4_group32_midriser(k128 + g * 32, pk, &sc, wht128_deq.data() + i * 128 + g * 32);
        }
    }
    const double sqnr_raw_p  = compute_sqnr_db(raw_prefix_ref, raw_prefix_deq);
    const double sqnr_rot_p  = compute_sqnr_db(rot_prefix_ref, rot_prefix_deq);
    const double sqnr_wht128 = compute_sqnr_db(wht128_ref, wht128_deq);
    CHECK(sqnr_rot_p > sqnr_raw_p + 2.0,
          "Expected R-WHT-64(+)64 prefix SQNR gain > +2 dB over raw BALSA: rot=%.2f vs raw=%.2f",
          sqnr_rot_p, sqnr_raw_p);

    // Calibrated alpha values for RQ-BALSA-28
    const float alpha_m  = 0.79788456f * 0.25f; // E[|N(0, sigma^2)|]
    const float alpha_2b = 0.20f;

    std::vector<float> q_heads(H * D);
    std::vector<float> q_tn64(H), q_rn96(H);
    float k_raw[D], k_w64[D], k_w363[D], k_hat_w38[D], k_hat_s64[D], k_hat_2b32[D];

    for (int t = 0; t < N_PAIRS; ++t) {
        // Generate diverse queries & keys (normal, sparse-spike, zero-tail, >448 overflow, OOD)
        for (int i = 0; i < H * D; ++i) q_heads[i] = nd(rng) * 0.35f;
        for (int h = 0; h < H; ++h) {
            q_tn64[h] = l2_norm_upper_f32(q_heads.data() + h * D + 64, 64);
            q_rn96[h] = l2_norm_upper_f32(q_heads.data() + h * D + 32, 96);
        }

        if (t % 5000 == 0) {
            // Exact zero tail
            for (int d = 0; d < 64; ++d) k_raw[d] = nd(rng);
            for (int d = 64; d < 128; ++d) k_raw[d] = 0.0f;
        } else if (t % 5000 == 1) {
            // Extreme tail norm > 448.0f (tests kWBalsaFlagTailOverflow lossless fallback!)
            for (int d = 0; d < 64; ++d) k_raw[d] = nd(rng);
            for (int d = 64; d < 128; ++d) k_raw[d] = nd(rng) * 120.0f;
            ++overflow_tested;
        } else if (t % 5 == 0) {
            // Sparse spike in tail -> triggers ||k_hat_T||_2 > ||k_T||_2 under mid-riser 7.5f!
            for (int d = 0; d < 128; ++d) k_raw[d] = 0.0f;
            k_raw[0] = nd(rng) * 2.0f;
            k_raw[64] = 7.5f * 0.5f;
            k_raw[65] = 0.0f; // mid-riser pushes 0.0 -> +0.5 * scale!
            for (int d = 66; d < 96; ++d) k_raw[d] = (d & 1) ? 0.001f : -0.001f;
        } else {
            for (int d = 0; d < D; ++d) {
                const float sig = (d < 64) ? 0.6f : 0.25f;
                k_raw[d] = nd(rng) * sig;
            }
        }

        // Check pre-quantization FP32 tail norm failure rate (why External Carbon P0 fix matters!)
        std::copy(k_raw, k_raw + D, k_w64);
        std::copy(k_raw, k_raw + D, k_w363);
        if (t % 5 != 0) {
            rwht_64x64_forward(k_w64, seed_p, seed_t);
            rwht_32_64_32_forward(k_w363, seed_p, seed_m, seed_t);
        }

        // W-BALSA-38
        WBalsa38Row r38{};
        encode_wbalsa38_row(k_w64, &r38, 1.0f, k_hat_w38);
        const float fp32_tn = l2_norm_upper_f32(k_w64 + 64, 64);
        const float deq_tn  = l2_norm_upper_f32(k_hat_w38 + 64, 64);
        if (deq_tn > fp32_tn * 1.0001f) ++preq_norm_fail_count;

        const double s38 = score_signed_relu_f64(q_heads.data(), k_hat_w38, w, H, D);
        const ScoreBounds b38 = wbalsa38_score_bounds(q_heads.data(), q_tn64.data(), w, H, r38, 1.0f);
        if (s38 < static_cast<double>(b38.lower) || s38 > static_cast<double>(b38.upper)) {
            ++viol_w38;
        }

        // Verify tight negative-head upper bound <= loose (dropping negative heads to 0)
        if (std::isfinite(b38.upper)) {
            float kp[64];
            decode_wbalsa38_prefix(r38, kp);
            const float kn_ceil = decode_wbalsa38_tail_norm_ceil(r38, 1.0f);
            double loose_hi = 0.0;
            for (int h = 0; h < H; ++h) {
                const float* qh = q_heads.data() + h * D;
                double zp = 0.0;
                for (int d = 0; d < 64; ++d) zp += static_cast<double>(qh[d]) * static_cast<double>(kp[d]);
                const double eh = static_cast<double>(q_tn64[h]) * static_cast<double>(kn_ceil);
                if (w[h] >= 0.0f) {
                    const double arg = zp + eh;
                    loose_hi += (arg > 0.0) ? (static_cast<double>(w[h]) * arg) : 0.0;
                }
            }
            if (static_cast<double>(b38.upper) < loose_hi - 1e-6) {
                ++neg_head_tighter_count;
                neg_head_gap_sum += (loose_hi - static_cast<double>(b38.upper));
            }
        }

        // RQ-BALSA-28 (64-dim 1-bit sign sketch)
        RqBalsa28Row r28s{};
        encode_rqbalsa28_sign64_row(k_w363, alpha_m, &r28s, k_hat_s64);
        const double s28s = score_signed_relu_f64(q_heads.data(), k_hat_s64, w, H, D);
        const ScoreBounds b28s = rqbalsa28_sign64_score_bounds(
            q_heads.data(), q_rn96.data(), w, H, r28s, alpha_m, nullptr);
        if (s28s < static_cast<double>(b28s.lower) || s28s > static_cast<double>(b28s.upper)) {
            ++viol_rq_s64;
        }
        // Test OOD Vault exact tail path on every 50th vector
        if (t % 50 == 0) {
            rqbalsa28_set_vault(&r28s, true);
            CHECK(rqbalsa28_is_vault(r28s), "Vault bit must be set");
            const ScoreBounds bv = rqbalsa28_sign64_score_bounds(
                q_heads.data(), q_rn96.data(), w, H, r28s, alpha_m, k_hat_s64 + 32);
            if (s28s < static_cast<double>(bv.lower) || s28s > static_cast<double>(bv.upper)) {
                ++viol_vault;
            }
        }

        // RQ-BALSA-28 (32-dim 2-bit sketch)
        RqBalsa28Row r28b{};
        encode_rqbalsa28_2bit32_row(k_w363, alpha_2b, &r28b, k_hat_2b32);
        const double s28b = score_signed_relu_f64(q_heads.data(), k_hat_2b32, w, H, D);
        const ScoreBounds b28b = rqbalsa28_2bit32_score_bounds(
            q_heads.data(), q_rn96.data(), w, H, r28b, alpha_2b);
        if (s28b < static_cast<double>(b28b.lower) || s28b > static_cast<double>(b28b.upper)) {
            ++viol_rq_2b32;
        }
    }

    CHECK(viol_w38 == 0, "W-BALSA-38 violations: %d", viol_w38);
    CHECK(viol_rq_s64 == 0, "RQ-BALSA-28 sign64 violations: %d", viol_rq_s64);
    CHECK(viol_rq_2b32 == 0, "RQ-BALSA-28 2bit32 violations: %d", viol_rq_2b32);
    CHECK(viol_vault == 0, "RQ-BALSA-28 vault violations: %d", viol_vault);
    CHECK(preq_norm_fail_count > 0, "Expected dequantized INT4 norm > FP32 norm counterexamples");
    CHECK(neg_head_tighter_count > 0, "Expected tight negative-head bound to beat naive 0.0 on isotropic sweep");

    // 4b. Dedicated 10,000-pair aligned-prefix anisotropic check (z_P > e_h on active tokens)
    int aligned_tight_wins = 0;
    int aligned_viol = 0;
    double aligned_gap_sum = 0.0;
    for (int t = 0; t < 10000; ++t) {
        float dir_p[64] = {};
        double nsq = 0.0;
        for (int d = 0; d < 64; ++d) {
            dir_p[d] = nd(rng);
            nsq += static_cast<double>(dir_p[d]) * static_cast<double>(dir_p[d]);
        }
        const float invn = static_cast<float>(1.0 / std::sqrt(nsq));
        for (int d = 0; d < 64; ++d) dir_p[d] *= invn;

        for (int d = 0; d < 64; ++d) k_raw[d] = 4.0f * dir_p[d] + 0.05f * nd(rng);
        for (int d = 64; d < 128; ++d) k_raw[d] = 0.04f * nd(rng);
        rwht_64x64_forward(k_raw, seed_p, seed_t);

        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < 64; ++d) q_heads[h * D + d] = 2.0f * dir_p[d] + 0.05f * nd(rng);
            for (int d = 64; d < 128; ++d) q_heads[h * D + d] = 0.04f * nd(rng);
            rwht_64x64_forward(q_heads.data() + h * D, seed_p, seed_t);
            q_tn64[h] = l2_norm_upper_f32(q_heads.data() + h * D + 64, 64);
        }

        WBalsa38Row r38{};
        encode_wbalsa38_row(k_raw, &r38, 1.0f, k_hat_w38);
        const double s38 = score_signed_relu_f64(q_heads.data(), k_hat_w38, w, H, D);
        const ScoreBounds b38 = wbalsa38_score_bounds(q_heads.data(), q_tn64.data(), w, H, r38, 1.0f);
        if (s38 < static_cast<double>(b38.lower) || s38 > static_cast<double>(b38.upper)) {
            ++aligned_viol;
        }
        float kp[64];
        decode_wbalsa38_prefix(r38, kp);
        const float kn_ceil = decode_wbalsa38_tail_norm_ceil(r38, 1.0f);
        double loose_hi = 0.0;
        for (int h = 0; h < H; ++h) {
            const float* qh = q_heads.data() + h * D;
            double zp = 0.0;
            for (int d = 0; d < 64; ++d) zp += static_cast<double>(qh[d]) * static_cast<double>(kp[d]);
            const double eh = static_cast<double>(q_tn64[h]) * static_cast<double>(kn_ceil);
            if (w[h] >= 0.0f && zp + eh > 0.0) loose_hi += static_cast<double>(w[h]) * (zp + eh);
        }
        if (static_cast<double>(b38.upper) < loose_hi - 1e-4) {
            ++aligned_tight_wins;
            aligned_gap_sum += (loose_hi - static_cast<double>(b38.upper));
        }
    }
    CHECK(aligned_viol == 0, "Aligned-prefix W-BALSA-38 violations: %d", aligned_viol);
    CHECK(aligned_tight_wins > 9000, "Expected tight neg-head bound to win on >90%% aligned pairs, got %d/10000",
          aligned_tight_wins);

    std::printf("  SQNR prefix: raw_BALSA=%.2f dB -> W-BALSA(R-WHT-64(+)64)=%.2f dB (gain=%+.2f dB) | WHT-128=%.2f dB\n",
                sqnr_raw_p, sqnr_rot_p, sqnr_rot_p - sqnr_raw_p, sqnr_wht128);
    std::printf("  100K sweep (overflow_tested=%d): viol_w38=%d, viol_rq_s64=%d, viol_rq_2b32=%d, viol_vault=%d\n",
                overflow_tested, viol_w38, viol_rq_s64, viol_rq_2b32, viol_vault);
    std::printf("  ||k_hat_T|| > ||k_T|| cases=%d/100000 (proves pre-quant FP32 norm is unsound!)\n", preq_norm_fail_count);
    std::printf("  Tight neg-head < 0.0: isotropic=%d/%d (mean gap=%.3f) | aligned-prefix=%d/10000 (mean gap=%.3f, viol=%d)\n",
                neg_head_tighter_count, N_PAIRS - overflow_tested,
                neg_head_gap_sum / std::max(1, neg_head_tighter_count),
                aligned_tight_wins, aligned_gap_sum / std::max(1, aligned_tight_wins), aligned_viol);
}

// ----------------------------------------------------------------------------
// Test 5: GVR + Page-BALSA + Certified Exact Top-K (K=2048) over 65,536
//         Realistic Anisotropic Keys + 10-bit Angular PageBalsaBucket68
// ----------------------------------------------------------------------------
static void test_64k_exact_topk_gvr_and_page_balsa() {
    std::printf("=== Test 5: 65,536 Anisotropic Keys — GVR + Page-BALSA + Exact Top-2048 ===\n");
    constexpr int N = 65536;
    constexpr int M = 16;
    constexpr int H = 32;
    constexpr int D = 128;
    constexpr int K = 2048;
    const uint64_t seed_p = 0xCAFEBABE12345678ULL;
    const uint64_t seed_t = 0xDEADBEEF87654321ULL;

    const auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(31415926);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Anisotropic spectrum simulating post-BALSA balanced coordinates (strong prefix, weak tail)
    std::vector<float> spec_k(D), spec_q(D);
    for (int d = 0; d < D; ++d) {
        spec_k[d] = std::pow(static_cast<float>(d + 1), -0.60f) + 0.03f;
        spec_q[d] = std::pow(static_cast<float>(d + 1), -0.55f) + 0.03f;
    }

    // Signed ReLU weights (~75% positive, ~25% negative)
    std::vector<float> w(H);
    for (int h = 0; h < H; ++h) {
        w[h] = (h % 4 == 0) ? -(0.35f + 0.08f * static_cast<float>(h % 5))
                            :  (0.50f + 0.12f * static_cast<float>(h % 7));
    }

    // Temporally coherent topic-clustered 64-token pages (realistic document structure)
    // + planted rare orthogonal OOD needles!
    std::vector<float> k_rot_all(static_cast<size_t>(N) * D);
    std::vector<float> k_balsa_ord(static_cast<size_t>(N) * D);
    std::vector<float> k_hat_all(static_cast<size_t>(N) * D);
    std::vector<float> k_hat_p_all(static_cast<size_t>(N) * 64);
    std::vector<float> k_hat_t_norm_all(static_cast<size_t>(N));
    std::vector<WBalsa38Row> wbalsa_rows(static_cast<size_t>(N));
    std::vector<float> global_mean_p(64, 0.0f);

    constexpr int n_pages = N / kPageSize;
    std::vector<float> page_center(64, 0.0f);
    for (int pg = 0; pg < n_pages; ++pg) {
        // Each 64-token page shares a dominant local topic vector (realistic prose/code page!)
        for (int d = 0; d < 64; ++d) page_center[d] = nd(rng) * spec_k[d] * 1.1f;
        for (int i = 0; i < kPageSize; ++i) {
            const int idx = pg * kPageSize + i;
            float v[D];
            for (int d = 0; d < 64; ++d) v[d] = page_center[d] + nd(rng) * spec_k[d] * 0.25f;
            for (int d = 64; d < D; ++d) v[d] = nd(rng) * spec_k[d] * 0.65f;
            std::copy(v, v + D, k_balsa_ord.data() + static_cast<size_t>(idx) * D);
            rwht_64x64_forward(v, seed_p, seed_t);
            std::copy(v, v + D, k_rot_all.data() + static_cast<size_t>(idx) * D);
        }
    }

    // Plant 16 strong OOD needles across early/mid context
    std::vector<int32_t> needle_pos(M);
    std::vector<float> q_all(static_cast<size_t>(M) * H * D);
    for (int m = 0; m < M; ++m) {
        const int pos = 1000 + m * 3500;
        needle_pos[m] = pos;
        float needle_dir[D];
        double nsq = 0.0;
        for (int d = 0; d < D; ++d) { needle_dir[d] = nd(rng); nsq += needle_dir[d] * needle_dir[d]; }
        const float invn = static_cast<float>(1.0 / std::sqrt(nsq));
        for (int d = 0; d < D; ++d) needle_dir[d] *= invn;
        float nk[D];
        for (int d = 0; d < D; ++d) nk[d] = 4.5f * needle_dir[d];
        std::copy(nk, nk + D, k_balsa_ord.data() + static_cast<size_t>(pos) * D);
        rwht_64x64_forward(nk, seed_p, seed_t);
        std::copy(nk, nk + D, k_rot_all.data() + static_cast<size_t>(pos) * D);

        for (int h = 0; h < H; ++h) {
            float qv[D];
            for (int d = 0; d < D; ++d) qv[d] = nd(rng) * spec_q[d];
            if (w[h] > 0.0f && h < 16) {
                for (int d = 0; d < D; ++d) qv[d] += 1.6f * needle_dir[d];
            }
            rwht_64x64_forward(qv, seed_p, seed_t);
            std::copy(qv, qv + D, q_all.data() + (static_cast<size_t>(m) * H + h) * D);
        }
    }

    // Encode all 65,536 tokens into W-BALSA-38 & collect dequantized k_hat
    for (int idx = 0; idx < N; ++idx) {
        encode_wbalsa38_row(
            k_rot_all.data() + static_cast<size_t>(idx) * D,
            &wbalsa_rows[static_cast<size_t>(idx)],
            1.0f,
            k_hat_all.data() + static_cast<size_t>(idx) * D);
        std::copy(
            k_hat_all.data() + static_cast<size_t>(idx) * D,
            k_hat_all.data() + static_cast<size_t>(idx) * D + 64,
            k_hat_p_all.data() + static_cast<size_t>(idx) * 64);
        k_hat_t_norm_all[static_cast<size_t>(idx)] =
            l2_norm_upper_f32(k_hat_all.data() + static_cast<size_t>(idx) * D + 64, 64);
        for (int d = 0; d < 64; ++d) global_mean_p[d] += k_hat_p_all[static_cast<size_t>(idx) * 64 + d];
    }
    for (int d = 0; d < 64; ++d) global_mean_p[d] /= static_cast<float>(N);

    // Build sequential Page-BALSA-64 pages (1024 pages of 64 tokens each)
    std::vector<PageBalsa64> pages(static_cast<size_t>(n_pages));
    for (int pg = 0; pg < n_pages; ++pg) {
        build_page_balsa64(
            wbalsa_rows.data() + static_cast<size_t>(pg) * kPageSize,
            kPageSize,
            static_cast<uint32_t>(pg * kPageSize),
            1.0f,
            &pages[static_cast<size_t>(pg)],
            global_mean_p.data());
    }

    // Build 10-bit angular buckets (PageBalsaBucket68) using centered k_balsa_ord[0..9]
    std::vector<float> ord_mean(kAngularBucketBits, 0.0f);
    for (int idx = 0; idx < N; ++idx) {
        for (int b = 0; b < kAngularBucketBits; ++b) {
            ord_mean[b] += k_balsa_ord[static_cast<size_t>(idx) * D + b];
        }
    }
    for (int b = 0; b < kAngularBucketBits; ++b) ord_mean[b] /= static_cast<float>(N);

    std::vector<std::vector<int32_t>> bucket_members(kAngularBuckets);
    for (int idx = 0; idx < N; ++idx) {
        const uint16_t bid = compute_angular_bucket_10b(
            k_balsa_ord.data() + static_cast<size_t>(idx) * D, ord_mean.data());
        bucket_members[bid].push_back(idx);
    }
    std::vector<PageBalsaBucket68> ang_buckets(kAngularBuckets);
    int non_empty_buckets = 0;
    for (int b = 0; b < kAngularBuckets; ++b) {
        if (!bucket_members[b].empty()) {
            ++non_empty_buckets;
            build_page_balsa_bucket68(
                k_hat_p_all.data(), k_hat_t_norm_all.data(),
                bucket_members[b].data(),
                static_cast<int>(bucket_members[b].size()),
                &ang_buckets[b]);
        }
    }

    // Run brute-force vs GVR + Page-BALSA-64 + W-BALSA-38 across all M=16 queries
    int total_fn = 0;
    int total_exact_mismatch = 0;
    int total_bucket_viol = 0;
    int total_bucket_fn = 0;
    int needle_hits = 0;
    double sum_page_skip = 0.0;
    double sum_tok_surv = 0.0;
    double sum_tok_surv_no_page = 0.0;
    double sum_ang_bucket_skip = 0.0;
    double sum_ang_key_skip = 0.0;

    std::vector<ScoredToken> all_scores(static_cast<size_t>(N));
    std::vector<float> q_pn(H), q_tn(H);

    for (int m = 0; m < M; ++m) {
        const float* qm = q_all.data() + static_cast<size_t>(m) * H * D;
        for (int h = 0; h < H; ++h) {
            q_pn[h] = l2_norm_upper_f32(qm + h * D, 64);
            q_tn[h] = l2_norm_upper_f32(qm + h * D + 64, 64);
        }

        // Brute-force exact Top-2048 over dequantized k_hat
        for (int idx = 0; idx < N; ++idx) {
            all_scores[static_cast<size_t>(idx)] = ScoredToken{
                score_signed_relu_f64(qm, k_hat_all.data() + static_cast<size_t>(idx) * D, w.data(), H, D),
                idx};
        }
        std::vector<ScoredToken> sorted_ref = all_scores;
        std::partial_sort(
            sorted_ref.begin(), sorted_ref.begin() + K, sorted_ref.end(), scored_token_better);
        const double tau_exact = sorted_ref[K - 1].score;
        const int32_t tau_exact_idx = sorted_ref[K - 1].idx;

        // Check planted needle is in Top-2048
        for (int r = 0; r < K; ++r) {
            if (sorted_ref[r].idx == needle_pos[m]) ++needle_hits;
        }

        // Certified exact Top-2048 (GVR + Page-BALSA-64 + W-BALSA-38)
        const ExactTopKStats st = certified_exact_topk_wbalsa38(
            qm, w.data(), H, wbalsa_rows, pages, k_hat_all.data(), K, 1.0f);

        // Verify 100.000% exact ordered match!
        std::vector<uint8_t> got_mask(static_cast<size_t>(N), 0u);
        for (int32_t idx : st.topk_indices) got_mask[static_cast<size_t>(idx)] = 1u;
        for (int r = 0; r < K; ++r) {
            if (got_mask[static_cast<size_t>(sorted_ref[r].idx)] == 0u) ++total_fn;
            if (st.topk_indices[static_cast<size_t>(r)] != sorted_ref[r].idx) ++total_exact_mismatch;
        }

        sum_page_skip += static_cast<double>(st.pages_skipped) / static_cast<double>(st.pages_total);
        sum_tok_surv  += static_cast<double>(st.survivors_exact_eval + st.seed_tokens) / static_cast<double>(N);

        // Also compute pure token-level W-BALSA-38 survivor rate (static GVR threshold, no dynamic tightening)
        int raw_surv = 0;
        for (int idx = 0; idx < N; ++idx) {
            const ScoreBounds tb = wbalsa38_score_bounds(qm, q_tn.data(), w.data(), H, wbalsa_rows[static_cast<size_t>(idx)], 1.0f);
            if (static_cast<double>(tb.upper) > st.gvr_initial_tau ||
                (static_cast<double>(tb.upper) == st.gvr_initial_tau && idx <= tau_exact_idx))
            {
                ++raw_surv;
            }
        }
        sum_tok_surv_no_page += static_cast<double>(raw_surv) / static_cast<double>(N);

        // Verify 10-bit angular PageBalsaBucket68 containment & skip rate (0 viol, 0 FN!)
        int ang_skipped_b = 0;
        int ang_skipped_k = 0;
        std::vector<uint8_t> ang_kept(static_cast<size_t>(N), 0u);
        for (int b = 0; b < kAngularBuckets; ++b) {
            if (bucket_members[b].empty()) continue;
            const ScoreBounds bb = page_balsa_bucket68_bounds(
                qm, q_pn.data(), q_tn.data(), w.data(), H, ang_buckets[b]);
            for (int32_t idx : bucket_members[b]) {
                const double sc = all_scores[static_cast<size_t>(idx)].score;
                if (sc < static_cast<double>(bb.lower) || sc > static_cast<double>(bb.upper)) {
                    ++total_bucket_viol;
                }
            }
            if (static_cast<double>(bb.upper) < tau_exact) {
                ++ang_skipped_b;
                ang_skipped_k += static_cast<int>(bucket_members[b].size());
            } else {
                for (int32_t idx : bucket_members[b]) ang_kept[static_cast<size_t>(idx)] = 1u;
            }
        }
        for (int r = 0; r < K; ++r) {
            if (ang_kept[static_cast<size_t>(sorted_ref[r].idx)] == 0u) ++total_bucket_fn;
        }
        sum_ang_bucket_skip += static_cast<double>(ang_skipped_b) / static_cast<double>(non_empty_buckets);
        sum_ang_key_skip    += static_cast<double>(ang_skipped_k) / static_cast<double>(N);
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(total_fn == 0, "Certified Top-2048 false negatives: %d", total_fn);
    CHECK(total_exact_mismatch == 0, "Certified Top-2048 ordered mismatches: %d", total_exact_mismatch);
    CHECK(total_bucket_viol == 0, "PageBalsaBucket68 containment violations: %d", total_bucket_viol);
    CHECK(total_bucket_fn == 0, "PageBalsaBucket68 false negatives: %d", total_bucket_fn);
    CHECK(needle_hits == M, "Expected all %d planted OOD needles in Top-2048, got %d", M, needle_hits);

    std::printf("  [5A harsh-tail] Queries=%d, N=%d, K=%d, planted_needles=%d/%d, time=%.2fs\n",
                M, N, K, needle_hits, M, secs);
    std::printf("    Exact Top-2048 FN=%d, ordered_mismatch=%d (recall=100.000%%!)\n",
                total_fn, total_exact_mismatch);
    std::printf("    W-BALSA-38 token survivor (GVR static): %.2f%% | (GVR+Page+dynamic): %.2f%%\n",
                100.0 * (sum_tok_surv_no_page / M), 100.0 * (sum_tok_surv / M));
    std::printf("    Page-BALSA-64 sequential page skip: %.2f%% (%d pages)\n",
                100.0 * (sum_page_skip / M), n_pages);
    std::printf("    PageBalsaBucket68 (10-bit, %d buckets): viol=%d, FN=%d, bucket_skip=%.2f%%, key_skip=%.2f%%\n",
                non_empty_buckets, total_bucket_viol, total_bucket_fn,
                100.0 * (sum_ang_bucket_skip / M), 100.0 * (sum_ang_key_skip / M));

    // 5B: Post-BALSA dominant-prefix profile (strong prefix anisotropy, compact tail energy,
    //     matching Core v6 real-weight regime) over N=65,536, verifying both K=2048 & K=128 (0.2% 1M ratio)!
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<float> spec_kb(D), spec_qb(D);
    for (int d = 0; d < D; ++d) {
        if (d < 64) {
            spec_kb[d] = std::pow(static_cast<float>(d + 1), -0.65f) * 1.4f;
            spec_qb[d] = std::pow(static_cast<float>(d + 1), -0.60f) * 1.4f;
        } else {
            spec_kb[d] = 0.035f * std::pow(static_cast<float>(d - 63), -0.35f);
            spec_qb[d] = 0.035f * std::pow(static_cast<float>(d - 63), -0.35f);
        }
    }
    std::vector<float> global_mean_b(64, 0.0f);
    for (int pg = 0; pg < n_pages; ++pg) {
        for (int d = 0; d < 64; ++d) page_center[d] = nd(rng) * spec_kb[d] * 1.25f;
        for (int i = 0; i < kPageSize; ++i) {
            const int idx = pg * kPageSize + i;
            float v[D];
            for (int d = 0; d < 64; ++d) v[d] = page_center[d] + nd(rng) * spec_kb[d] * 0.12f;
            for (int d = 64; d < D; ++d) v[d] = nd(rng) * spec_kb[d];
            std::copy(v, v + D, k_balsa_ord.data() + static_cast<size_t>(idx) * D);
            rwht_64x64_forward(v, seed_p, seed_t);
            std::copy(v, v + D, k_rot_all.data() + static_cast<size_t>(idx) * D);
        }
    }
    // Plant 16 prefix-strong OOD needles + matching queries
    for (int m = 0; m < M; ++m) {
        const int pos = 1200 + m * 3600;
        needle_pos[m] = pos;
        float ndir[64];
        double nsq = 0.0;
        for (int d = 0; d < 64; ++d) { ndir[d] = nd(rng); nsq += ndir[d] * ndir[d]; }
        const float invn = static_cast<float>(1.0 / std::sqrt(nsq));
        for (int d = 0; d < 64; ++d) ndir[d] *= invn;
        float nk[D] = {};
        for (int d = 0; d < 64; ++d) nk[d] = 4.2f * ndir[d];
        for (int d = 64; d < D; ++d) nk[d] = 0.05f * nd(rng);
        std::copy(nk, nk + D, k_balsa_ord.data() + static_cast<size_t>(pos) * D);
        rwht_64x64_forward(nk, seed_p, seed_t);
        std::copy(nk, nk + D, k_rot_all.data() + static_cast<size_t>(pos) * D);

        for (int h = 0; h < H; ++h) {
            float qv[D] = {};
            for (int d = 0; d < 64; ++d) qv[d] = nd(rng) * spec_qb[d];
            for (int d = 64; d < D; ++d) qv[d] = nd(rng) * spec_qb[d];
            if (w[h] > 0.0f && h < 16) {
                for (int d = 0; d < 64; ++d) qv[d] += 1.8f * ndir[d];
            }
            rwht_64x64_forward(qv, seed_p, seed_t);
            std::copy(qv, qv + D, q_all.data() + (static_cast<size_t>(m) * H + h) * D);
        }
    }
    for (int idx = 0; idx < N; ++idx) {
        encode_wbalsa38_row(
            k_rot_all.data() + static_cast<size_t>(idx) * D,
            &wbalsa_rows[static_cast<size_t>(idx)],
            1.0f,
            k_hat_all.data() + static_cast<size_t>(idx) * D);
        std::copy(
            k_hat_all.data() + static_cast<size_t>(idx) * D,
            k_hat_all.data() + static_cast<size_t>(idx) * D + 64,
            k_hat_p_all.data() + static_cast<size_t>(idx) * 64);
        k_hat_t_norm_all[static_cast<size_t>(idx)] =
            l2_norm_upper_f32(k_hat_all.data() + static_cast<size_t>(idx) * D + 64, 64);
        for (int d = 0; d < 64; ++d) global_mean_b[d] += k_hat_p_all[static_cast<size_t>(idx) * 64 + d];
    }
    for (int d = 0; d < 64; ++d) global_mean_b[d] /= static_cast<float>(N);
    for (int pg = 0; pg < n_pages; ++pg) {
        build_page_balsa64(
            wbalsa_rows.data() + static_cast<size_t>(pg) * kPageSize,
            kPageSize, static_cast<uint32_t>(pg * kPageSize), 1.0f,
            &pages[static_cast<size_t>(pg)], global_mean_b.data());
    }
    std::fill(ord_mean.begin(), ord_mean.end(), 0.0f);
    for (int idx = 0; idx < N; ++idx) {
        for (int b = 0; b < kAngularBucketBits; ++b) ord_mean[b] += k_balsa_ord[static_cast<size_t>(idx) * D + b];
    }
    for (int b = 0; b < kAngularBucketBits; ++b) ord_mean[b] /= static_cast<float>(N);
    for (int b = 0; b < kAngularBuckets; ++b) bucket_members[b].clear();
    for (int idx = 0; idx < N; ++idx) {
        const uint16_t bid = compute_angular_bucket_10b(
            k_balsa_ord.data() + static_cast<size_t>(idx) * D, ord_mean.data());
        bucket_members[bid].push_back(idx);
    }
    int ne_b = 0;
    for (int b = 0; b < kAngularBuckets; ++b) {
        if (!bucket_members[b].empty()) {
            ++ne_b;
            build_page_balsa_bucket68(
                k_hat_p_all.data(), k_hat_t_norm_all.data(),
                bucket_members[b].data(),
                static_cast<int>(bucket_members[b].size()),
                &ang_buckets[b]);
        }
    }

    int fn_b2048 = 0, fn_b128 = 0, bviol_b = 0, bfn_cert = 0, bfn_orac = 0;
    double surv_b2048 = 0.0, pskip_b2048 = 0.0, ang_cert_b = 0.0, ang_orac_b = 0.0, ang_orac_k = 0.0;
    double surv_b128 = 0.0, pskip_b128 = 0.0;
    for (int m = 0; m < M; ++m) {
        const float* qm = q_all.data() + static_cast<size_t>(m) * H * D;
        for (int h = 0; h < H; ++h) {
            q_pn[h] = l2_norm_upper_f32(qm + h * D, 64);
            q_tn[h] = l2_norm_upper_f32(qm + h * D + 64, 64);
        }
        for (int idx = 0; idx < N; ++idx) {
            all_scores[static_cast<size_t>(idx)] = ScoredToken{
                score_signed_relu_f64(qm, k_hat_all.data() + static_cast<size_t>(idx) * D, w.data(), H, D),
                idx};
        }
        std::vector<ScoredToken> sref = all_scores;
        std::partial_sort(sref.begin(), sref.begin() + K, sref.end(), scored_token_better);
        const double tau_k = sref[K - 1].score;

        const ExactTopKStats st2k = certified_exact_topk_wbalsa38(
            qm, w.data(), H, wbalsa_rows, pages, k_hat_all.data(), K, 1.0f);
        for (int r = 0; r < K; ++r) {
            if (st2k.topk_indices[static_cast<size_t>(r)] != sref[r].idx) ++fn_b2048;
        }
        surv_b2048  += static_cast<double>(st2k.survivors_exact_eval + st2k.seed_tokens) / static_cast<double>(N);
        pskip_b2048 += static_cast<double>(st2k.pages_skipped) / static_cast<double>(st2k.pages_total);

        const ExactTopKStats st128 = certified_exact_topk_wbalsa38(
            qm, w.data(), H, wbalsa_rows, pages, k_hat_all.data(), 128, 1.0f);
        for (int r = 0; r < 128; ++r) {
            if (st128.topk_indices[static_cast<size_t>(r)] != sref[r].idx) ++fn_b128;
        }
        surv_b128  += static_cast<double>(st128.survivors_exact_eval + st128.seed_tokens) / static_cast<double>(N);
        pskip_b128 += static_cast<double>(st128.pages_skipped) / static_cast<double>(st128.pages_total);

        // Zero-oracle bucket lower-bound threshold (cert_lower) & oracle_tau ceiling
        std::vector<std::pair<float, int>> b_lo;
        std::vector<float> b_hi(kAngularBuckets, -std::numeric_limits<float>::infinity());
        b_lo.reserve(static_cast<size_t>(ne_b));
        for (int b = 0; b < kAngularBuckets; ++b) {
            if (bucket_members[b].empty()) continue;
            const ScoreBounds bb = page_balsa_bucket68_bounds(
                qm, q_pn.data(), q_tn.data(), w.data(), H, ang_buckets[b]);
            b_hi[b] = bb.upper;
            b_lo.push_back({bb.lower, b});
            for (int32_t idx : bucket_members[b]) {
                const double sc = all_scores[static_cast<size_t>(idx)].score;
                if (sc < static_cast<double>(bb.lower) || sc > static_cast<double>(bb.upper)) ++bviol_b;
            }
        }
        std::sort(b_lo.begin(), b_lo.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        int cum = 0;
        double tau_cert = -std::numeric_limits<double>::infinity();
        for (const auto& p : b_lo) {
            cum += static_cast<int>(bucket_members[p.second].size());
            if (cum >= K) { tau_cert = static_cast<double>(p.first); break; }
        }
        int sk_c = 0, sk_o = 0, sk_ok = 0;
        std::vector<uint8_t> kept_c(static_cast<size_t>(N), 0u), kept_o(static_cast<size_t>(N), 0u);
        for (int b = 0; b < kAngularBuckets; ++b) {
            if (bucket_members[b].empty()) continue;
            if (static_cast<double>(b_hi[b]) < tau_cert) ++sk_c;
            else for (int32_t idx : bucket_members[b]) kept_c[static_cast<size_t>(idx)] = 1u;
            if (static_cast<double>(b_hi[b]) < tau_k) { ++sk_o; sk_ok += static_cast<int>(bucket_members[b].size()); }
            else for (int32_t idx : bucket_members[b]) kept_o[static_cast<size_t>(idx)] = 1u;
        }
        for (int r = 0; r < K; ++r) {
            if (kept_c[static_cast<size_t>(sref[r].idx)] == 0u) ++bfn_cert;
            if (kept_o[static_cast<size_t>(sref[r].idx)] == 0u) ++bfn_orac;
        }
        ang_cert_b += static_cast<double>(sk_c) / static_cast<double>(ne_b);
        ang_orac_b += static_cast<double>(sk_o) / static_cast<double>(ne_b);
        ang_orac_k += static_cast<double>(sk_ok) / static_cast<double>(N);
    }
    const double secs_b = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    CHECK(fn_b2048 == 0 && fn_b128 == 0, "5B exact Top-K mismatches: k2048=%d k128=%d", fn_b2048, fn_b128);
    CHECK(bviol_b == 0 && bfn_cert == 0 && bfn_orac == 0,
          "5B PageBalsaBucket68 viol=%d bfn_cert=%d bfn_orac=%d", bviol_b, bfn_cert, bfn_orac);
    std::printf("  [5B BALSA-dominant] N=%d, time=%.2fs | K=2048 exact_mismatch=%d | K=128 (0.2%% 1M-ratio) exact_mismatch=%d\n",
                N, secs_b, fn_b2048, fn_b128);
    std::printf("    K=2048: W-BALSA-38 surv=%.2f%%, Page-BALSA-64 page_skip=%.2f%%\n",
                100.0 * (surv_b2048 / M), 100.0 * (pskip_b2048 / M));
    std::printf("    K=128:  W-BALSA-38 surv=%.2f%%, Page-BALSA-64 page_skip=%.2f%%\n",
                100.0 * (surv_b128 / M), 100.0 * (pskip_b128 / M));
    std::printf("    PageBalsaBucket68 (10-bit, %d buckets, K=2048): viol=%d, FN_cert=%d, FN_orac=%d, cert_skip=%.2f%%, orac_b_skip=%.2f%%, orac_k_skip=%.2f%%\n",
                ne_b, bviol_b, bfn_cert, bfn_orac,
                100.0 * (ang_cert_b / M), 100.0 * (ang_orac_b / M), 100.0 * (ang_orac_k / M));
}

// ----------------------------------------------------------------------------
// Test 6: Struct Byte Sizes & Exact Memory Budget Verification
// ----------------------------------------------------------------------------
static void test_layouts_and_budgets() {
    std::printf("=== Test 6: Struct Byte Layouts & Exact 9-Layer / 8-Layer Budgets ===\n");
    static_assert(sizeof(WBalsa38Row) == 38);
    static_assert(sizeof(RqBalsa28Row) == 28);
    static_assert(sizeof(PageBalsaBucket68) == 68);
    CHECK(sizeof(WBalsa38Row) == 38, "WBalsa38Row size != 38");
    CHECK(sizeof(RqBalsa28Row) == 28, "RqBalsa28Row size != 28");
    CHECK(sizeof(PageBalsaBucket68) == 68, "PageBalsaBucket68 size != 68");

    // Verify 2% OOD vault marking sets bit 15 on exactly ceil(0.02 * N) rows
    std::vector<RqBalsa28Row> rows(1000);
    for (int i = 0; i < 1000; ++i) {
        rows[i] = RqBalsa28Row{};
        rows[i].tail_norm_fp16 = f32_to_fp16_ceil_bits(static_cast<float>(i) * 0.01f);
    }
    const int nv = mark_rqbalsa28_ood_vault(rows, 0.02f);
    int marked = 0;
    for (int i = 0; i < 1000; ++i) {
        if (rqbalsa28_is_vault(rows[i])) {
            ++marked;
            CHECK(i >= 980, "Vault should pick strictly highest 2%% residual norms, got %d", i);
        }
    }
    CHECK(nv == 20 && marked == 20, "Vault count expected 20, got nv=%d marked=%d", nv, marked);

    // Byte budgets (MiB = 1024^2)
    auto mib = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };
    const uint64_t tok_1m_dec = 1000000ULL, tok_1m_bin = 1048576ULL;
    const uint64_t tok_4m_bin = 4ULL * 1048576ULL;
    const uint64_t tok_8m_bin = 8ULL * 1048576ULL;
    const uint64_t tok_16m_bin = 16ULL * 1048576ULL;
    std::printf("  WBalsa38Row=38B, RqBalsa28Row=28B, PageBalsaBucket68=68B (vault_top2%%=%d/%d OK)\n",
                marked, static_cast<int>(rows.size()));
    std::printf("  W-BALSA-38 (9L): 1M(dec)=%.2f MiB, 1Mi(bin)=%.2f MiB, 4Mi=%.2f MiB, 8Mi=%.2f MiB, 16Mi=%.2f MiB\n",
                mib(tok_1m_dec * 9 * 38), mib(tok_1m_bin * 9 * 38),
                mib(tok_4m_bin * 9 * 38), mib(tok_8m_bin * 9 * 38), mib(tok_16m_bin * 9 * 38));
    std::printf("  RQ-BALSA-28 (8L/9L): 4Mi=%.2f/%.2f MiB, 8Mi=%.2f/%.2f MiB, 16Mi=%.2f/%.2f MiB\n",
                mib(tok_4m_bin * 8 * 28), mib(tok_4m_bin * 9 * 28),
                mib(tok_8m_bin * 8 * 28), mib(tok_8m_bin * 9 * 28),
                mib(tok_16m_bin * 8 * 28), mib(tok_16m_bin * 9 * 28));
}

static void test_opus_p2_bounds_cholesky_and_norm() {
    std::printf("=== Test 7: Opus P2 #4/#5/#6 (Vault +inf, NaN Cholesky, NaN/Underflow Norm) ===\n");
    // P2 #4: Vaulted W-BALSA-38 and RQ-BALSA-28 rows MUST return +inf without an exact tail.
    WBalsa38Row wrow{};
    wrow.flags = kWBalsaFlagOodVault;
    CHECK(std::isinf(decode_wbalsa38_tail_norm_ceil(wrow, 1.0f)) &&
              decode_wbalsa38_tail_norm_ceil(wrow, 1.0f) > 0.0f,
          "Vaulted WBalsa38Row tail norm must be +inf");
    float q_h[128] = {};
    float q_tn[1] = {1.0f};
    float w_h[1] = {1.0f};
    const ScoreBounds wb = wbalsa38_score_bounds(q_h, q_tn, w_h, 1, wrow, 1.0f);
    CHECK(std::isinf(wb.upper) && wb.upper > 0.0f && std::isinf(wb.lower) && wb.lower < 0.0f,
          "Vaulted WBalsa38Row score_bounds must be {-inf, +inf}");

    RqBalsa28Row rrow{};
    rrow.tail_norm_fp16 = f32_to_fp16_ceil_bits(1.25f);
    rqbalsa28_set_vault(&rrow, true);
    CHECK(std::isinf(rqbalsa28_effective_residual_norm_ceil(rrow)) &&
              rqbalsa28_effective_residual_norm_ceil(rrow) > 0.0f,
          "Vaulted RqBalsa28Row effective residual norm must be +inf");
    const ScoreBounds rb_no_tail = rqbalsa28_sign64_score_bounds(q_h, q_tn, w_h, 1, rrow, 0.5f, nullptr);
    CHECK(std::isinf(rb_no_tail.upper) && rb_no_tail.upper > 0.0f,
          "Vaulted RqBalsa28Row sign64 without exact tail must return +inf upper bound");
    float exact_tail[96] = {};
    const ScoreBounds rb_with_tail = rqbalsa28_sign64_score_bounds(q_h, q_tn, w_h, 1, rrow, 0.5f, exact_tail);
    CHECK(std::isfinite(rb_with_tail.upper) && std::isfinite(rb_with_tail.lower),
          "Vaulted RqBalsa28Row sign64 WITH exact tail must return finite bounds");
    const ScoreBounds rb_2bit = rqbalsa28_2bit32_score_bounds(q_h, q_tn, w_h, 1, rrow, 0.5f);
    CHECK(std::isinf(rb_2bit.upper) && rb_2bit.upper > 0.0f,
          "Vaulted RqBalsa28Row 2bit32 without exact tail must return +inf upper bound");

    // P2 #5: Cholesky must fail cleanly on NaN covariance (never report biorth_err == 0.0).
    constexpr int B = 4;
    std::vector<double> ck(B * B, 0.0), cq(B * B, 0.0);
    for (int i = 0; i < B; ++i) {
        ck[static_cast<size_t>(i) * B + i] = 1.0;
        cq[static_cast<size_t>(i) * B + i] = 1.0;
    }
    ck[0] = std::numeric_limits<double>::quiet_NaN();
    const BalsaBasis bad_basis = build_tikhonov_balsa_basis_from_cov(ck, cq, B);
    CHECK(bad_basis.tk_f64.empty() && bad_basis.tq_f64.empty() &&
              !std::isfinite(bad_basis.biorth_err_f64) && !std::isfinite(bad_basis.biorth_err_f32),
          "NaN covariance must fail cleanly from Cholesky with non-finite biorth_err");

    // P2 #6: Fast FP32 norm returns +inf on NaN/Inf and stays positive on underflowing inputs.
    const float nan_vec[4] = {0.5f, std::numeric_limits<float>::quiet_NaN(), 0.25f, 0.0f};
    const float inf_vec[4] = {0.5f, std::numeric_limits<float>::infinity(), 0.25f, 0.0f};
    const float zero_vec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float tiny_vec[4] = {1e-25f, 1e-25f, 1e-25f, 1e-25f};
    const float sub_vec[4]  = {1e-44f, 0.0f, 0.0f, 0.0f};
    CHECK(std::isinf(l2_norm_upper_fast_f32(nan_vec, 4)) && l2_norm_upper_fast_f32(nan_vec, 4) > 0.0f,
          "l2_norm_upper_fast_f32(NaN) must be +inf");
    CHECK(std::isinf(l2_norm_upper_fast_f32(inf_vec, 4)) && l2_norm_upper_fast_f32(inf_vec, 4) > 0.0f,
          "l2_norm_upper_fast_f32(Inf) must be +inf");
    CHECK(l2_norm_upper_fast_f32(zero_vec, 4) == 0.0f,
          "l2_norm_upper_fast_f32(0) must be 0.0f");
    const float tiny_n = l2_norm_upper_fast_f32(tiny_vec, 4);
    const float sub_n  = l2_norm_upper_fast_f32(sub_vec, 4);
    CHECK(tiny_n >= 2e-25f && std::isfinite(tiny_n),
          "l2_norm_upper_fast_f32(1e-25) must stay positive and >= true norm");
    CHECK(sub_n >= 1e-44f && std::isfinite(sub_n),
          "l2_norm_upper_fast_f32(1e-44) must stay positive and >= true norm");
    std::printf("  PASS (vault +inf, NaN Cholesky rejection, NaN/Inf/underflow fast norm)\n");
}

int main() {
    test_subspace_rwht_orthogonality();
    test_tikhonov_biorthogonality();
    test_exhaustive_fp8_fp16_ceil();
    test_100k_bound_stress_and_sqnr();
    test_64k_exact_topk_gvr_and_page_balsa();
    test_layouts_and_budgets();
    test_opus_p2_bounds_cholesky_and_norm();

    if (g_failures == 0) {
        std::printf("\n[PASS] ALL Block 4A W-BALSA/RQ-BALSA/Page-BALSA/GVR CPU tests PASSED with 0 failures!\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] Block 4A CPU suite finished with %d failure(s)!\n", g_failures);
    return 1;
}
