// ============================================================================
// WAVE-149-A CPU Verification Suite:
//   - Settings registry default-OFF check (NEFON_DSA_PARSEVAL_WHT64_NOPE,
//     NEFON_VALU_REMEZ_EXP_SILU)
//   - Pillar 1: H180A Parseval WHT-64 Fused NoPE-DSA Q·K^T
//       * exact Parseval identity (< 1e-13 across 128 pairs) & involution
//       * exact 27 B/key layout, 4.74x compression, 7.11x VGPR reduction
//       * STRICT fail-closed RoPE kill guard + commutator > 1.0 + rel_err > 1.0
//       * heavy-tailed 2-bit SNR (>= 10.0 dB, >= +5.5 dB vs raw 2-bit)
//       * spike-aligned logit MAE (>= 3.5x lower vs raw 2-bit)
//       * Wave32 shuffle-butterfly bit-level simulation parity
//   - Pillar 2: V24-B Remez deg 5/7 exp(-x), Even Remez deg 6 SiLU, Pade [3/4]
//       * equioscillation verification (alternating extrema, spread < 1e-11)
//       * runtime Remez exchange solver check
//       * dense 100k-point FP32 error & ULP verification
//       * Pade [3/4] & [4/4] exact Taylor match, 0 real poles, [0,16] dominance
//
// Compile with -UNDEBUG -Wall -Wextra -Werror -Wpedantic under ASan+UBSan and
// Clang -O3.
// ============================================================================

#include "nemochonk_w149_a_parseval_wht_and_remez.hpp"
#include "settings_registry.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace hf::nemochonk::w149a;

namespace {

int g_pass = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::abort();
    }
    ++g_pass;
}

double exact_silu_f64(double x) noexcept {
    return x / (1.0 + std::exp(-x));
}

double exact_silu_even_u_f64(double u) noexcept {
    const double x = std::sqrt(u);
    if (x == 0.0) return 0.0;
    const double ex = std::exp(-x);
    return 0.5 * x * (1.0 - ex) / (1.0 + ex);
}

double eval_taylor_exp_neg_f64(double x, size_t deg) noexcept {
    double sum = 1.0;
    double term = 1.0;
    for (size_t k = 1u; k <= deg; ++k) {
        term *= (-x) / static_cast<double>(k);
        sum += term;
    }
    return sum;
}

// Simulate Wave32 lane-pair WHT-64 butterfly on CPU to prove HIP kernel equivalence
std::array<float, kHeadDim> wave32_sim_wht64_f32(const std::array<float, kHeadDim>& x) noexcept {
    std::array<float, 32> v0{};
    std::array<float, 32> v1{};
    for (int lane = 0; lane < 32; ++lane) {
        v0[lane] = x[2 * lane];
        v1[lane] = x[2 * lane + 1];
    }
    // Stage 0: in-lane pair butterfly
    for (int lane = 0; lane < 32; ++lane) {
        const float a = v0[lane] + v1[lane];
        const float b = v0[lane] - v1[lane];
        v0[lane] = a;
        v1[lane] = b;
    }
    // Stages 1..5: shuffle xor 1, 2, 4, 8, 16
    for (int s = 0; s < 5; ++s) {
        const int mask = 1 << s;
        std::array<float, 32> n0{};
        std::array<float, 32> n1{};
        for (int lane = 0; lane < 32; ++lane) {
            const float o0 = v0[lane ^ mask];
            const float o1 = v1[lane ^ mask];
            const bool upper = (lane & mask) != 0;
            n0[lane] = upper ? (o0 - v0[lane]) : (v0[lane] + o0);
            n1[lane] = upper ? (o1 - v1[lane]) : (v1[lane] + o1);
        }
        v0 = n0;
        v1 = n1;
    }
    std::array<float, kHeadDim> out{};
    for (int lane = 0; lane < 32; ++lane) {
        out[2 * lane]     = v0[lane] * 0.125f;
        out[2 * lane + 1] = v1[lane] * 0.125f;
    }
    return out;
}

double compute_snr_db(const std::vector<double>& ref, const std::vector<double>& est) noexcept {
    double sig_sq = 0.0;
    double err_sq = 0.0;
    for (size_t i = 0u; i < ref.size(); ++i) {
        sig_sq += ref[i] * ref[i];
        const double d = est[i] - ref[i];
        err_sq += d * d;
    }
    return 10.0 * std::log10(sig_sq / std::max(err_sq, 1e-30));
}

double compute_mae(const std::vector<double>& ref, const std::vector<double>& est) noexcept {
    double sum = 0.0;
    for (size_t i = 0u; i < ref.size(); ++i) {
        sum += std::fabs(est[i] - ref[i]);
    }
    return sum / static_cast<double>(ref.size());
}

void test_settings_defaults() {
    const auto* s1 = hf::settings::find_spec("NEFON_DSA_PARSEVAL_WHT64_NOPE");
    const auto* s2 = hf::settings::find_spec("NEFON_VALU_REMEZ_EXP_SILU");
    check_true(s1 != nullptr, "NEFON_DSA_PARSEVAL_WHT64_NOPE registered");
    check_true(s2 != nullptr, "NEFON_VALU_REMEZ_EXP_SILU registered");
    check_true(std::strcmp(s1->default_value, "0") == 0, "NEFON_DSA_PARSEVAL_WHT64_NOPE default == \"0\"");
    check_true(std::strcmp(s2->default_value, "0") == 0, "NEFON_VALU_REMEZ_EXP_SILU default == \"0\"");
    std::printf("[PASS] Settings registry defaults: both flags default=\"0\"\n");
}

void test_fp16_roundtrip() {
    SplitMix64 rng(0x149A0001ULL);
    double max_rel = 0.0;
    for (int i = 0; i < 1000; ++i) {
        const float x = static_cast<float>(rng.normal() * 5.0);
        const uint16_t h = fp32_to_fp16(x);
        const float y = fp16_to_fp32(h);
        if (std::fabs(x) > 1e-3f) {
            const double rel = std::fabs(static_cast<double>(y) - static_cast<double>(x)) /
                               std::fabs(static_cast<double>(x));
            if (rel > max_rel) max_rel = rel;
        }
    }
    check_true(max_rel < 1e-3, "FP16 round-trip relative error < 1e-3");
    check_true(fp16_to_fp32(fp32_to_fp16(0.0f)) == 0.0f, "FP16 +0 exact");
    std::printf("[PASS] FP16 RNE round-trip max_rel=%.3e\n", max_rel);
}

void test_pillar1_parseval_and_rope_kill() {
    SplitMix64 rng(0x180A0001ULL);

    // 1. Exact Parseval identity & involution across 128 pairs
    double max_parseval_err = 0.0;
    double max_inv_err = 0.0;
    for (int p = 0; p < 128; ++p) {
        std::array<double, kHeadDim> q{};
        std::array<double, kHeadDim> k{};
        for (size_t i = 0u; i < kHeadDim; ++i) {
            q[i] = rng.normal();
            k[i] = rng.normal();
        }
        const double ref_dot = dot_f64(q, k);
        auto hq = q;
        auto hk = k;
        wht64_inplace_f64(hq);
        wht64_inplace_f64(hk);
        const double wht_dot = dot_f64(hq, hk);
        const double pe = std::fabs(ref_dot - wht_dot);
        if (pe > max_parseval_err) max_parseval_err = pe;

        auto inv_k = hk;
        wht64_inplace_f64(inv_k);
        for (size_t i = 0u; i < kHeadDim; ++i) {
            const double ie = std::fabs(inv_k[i] - k[i]);
            if (ie > max_inv_err) max_inv_err = ie;
        }
    }
    check_true(max_parseval_err < 1e-13, "Parseval |<q,k> - <Hq,Hk>| < 1e-13 across 128 pairs");
    check_true(max_inv_err < 1e-14, "WHT-64 involution ||H(H(k)) - k||_inf < 1e-14");

    // 2. Wave32 shuffle-butterfly simulation parity vs canonical WHT-64
    std::array<float, kHeadDim> qf{};
    for (size_t i = 0u; i < kHeadDim; ++i) qf[i] = static_cast<float>(rng.normal());
    auto qf_ref = qf;
    wht64_inplace_f32(qf_ref);
    const auto qf_wave = wave32_sim_wht64_f32(qf);
    float max_wave_diff = 0.0f;
    for (size_t i = 0u; i < kHeadDim; ++i) {
        const float d = std::fabs(qf_ref[i] - qf_wave[i]);
        if (d > max_wave_diff) max_wave_diff = d;
    }
    check_true(max_wave_diff < 1e-6f, "Wave32 shuffle WHT-64 matches canonical butterfly");

    // 3. Layout, compression, VGPR & transform savings metrics
    static_assert(sizeof(Wht64Key27B) == 27u, "27 B/key");
    static_assert(sizeof(Raw2bKey18B) == 18u, "18 B/key");
    const auto sav = compute_parseval_savings(128u);
    check_true(std::fabs(sav.compression_ratio_27b - (128.0 / 27.0)) < 1e-12, "4.74x compression");
    check_true(std::fabs(sav.vgpr_reduction_2b_scale - (32.0 / 4.5)) < 1e-12, "7.11x VGPR reduction");
    check_true(sav.saved_key_inv_xforms == 8192u, "P=128 saves 8,192 inverse key transforms");

    // 4. STRICT RoPE fail-closed guard + commutator break proof
    float dummy_q[64]{};
    Wht64Key27B dummy_k[64]{};
    const auto elig_rope = check_parseval_eligibility(true, kHeadDim, 1u, dummy_q, dummy_k);
    check_true(!elig_rope.eligible, "RoPE layer MUST be rejected");
    check_true(elig_rope.reason == ParsevalRejectReason::RejectRoPEParsevalBreak,
               "RoPE reject reason == RejectRoPEParsevalBreak");
    const auto elig_nope = check_parseval_eligibility(false, kHeadDim, 1u, dummy_q, dummy_k);
    check_true(elig_nope.eligible, "NoPE-DSA d=64 layer MUST be eligible");
    const auto elig_dim = check_parseval_eligibility(false, 128u, 1u, dummy_q, dummy_k);
    check_true(!elig_dim.eligible && elig_dim.reason == ParsevalRejectReason::RejectInvalidDim,
               "Invalid dim rejected");
    const auto elig_null = check_parseval_eligibility(false, kHeadDim, 1u, nullptr, dummy_k);
    check_true(!elig_null.eligible && elig_null.reason == ParsevalRejectReason::RejectNullInput,
               "Null input rejected");

    // Ensure score_pages_parseval_wht64_nope fails closed without mutating out_logits
    std::array<float, kHeadDim> q_arr{};
    std::vector<Wht64Key27B> k_vec(kKeysPerPage);
    std::vector<float> logits(kKeysPerPage, -999.0f);
    const auto call_rej = score_pages_parseval_wht64_nope(true, &q_arr, k_vec.data(), 1u, logits.data());
    check_true(!call_rej.eligible && call_rej.reason == ParsevalRejectReason::RejectRoPEParsevalBreak,
               "score_pages rejects RoPE");
    check_true(logits[0] == -999.0f && logits[63] == -999.0f, "Rejected RoPE leaves out_logits untouched");

    // Exact Frobenius commutator ||[H_64, R_pos]||_F / ||R_pos||_F > 1.0
    const double comm_17  = compute_wht64_rope_commutator_rel_err(17);
    const double comm_987 = compute_wht64_rope_commutator_rel_err(987);
    check_true(comm_17 > 1.0, "||[H_64, R_17]||_F / ||R_17||_F > 1.0");
    check_true(comm_987 > 1.0, "||[H_64, R_987]||_F / ||R_987||_F > 1.0");

    // Exact RoPE dot-product relative error at p==k vs p!=k
    std::array<double, kHeadDim> rq{};
    std::array<double, kHeadDim> rk{};
    for (size_t i = 0u; i < kHeadDim; ++i) {
        rq[i] = rng.normal();
        rk[i] = rng.normal();
    }
    const double rope_eq_0  = compute_rope_parseval_dot_rel_err(rq, rk, 0, 0, true);
    const double rope_eq_17 = compute_rope_parseval_dot_rel_err(rq, rk, 17, 17, true);
    const double rope_17_5  = compute_rope_parseval_dot_rel_err(rq, rk, 17, 5, true);
    const double rope_hi    = compute_rope_parseval_dot_rel_err(rq, rk, 1234, 987, true);
    check_true(rope_eq_0 < 1e-13, "RoPE p==k (0,0) exact");
    check_true(rope_eq_17 < 1e-13, "RoPE p==k (17,17) exact");
    check_true(rope_17_5 > 1.0, "RoPE p!=k (17,5) rel_err > 1.0");
    check_true(rope_hi > 1.0, "RoPE p!=k (1234,987) rel_err > 1.0");

    std::printf(
        "[PASS] Pillar 1 Parseval & RoPE wall: parseval_err=%.3e inv_err=%.3e wave32_diff=%.3e "
        "comm(17)=%.4f comm(987)=%.4f rel_err(17,5)=%.4f rel_err(1234,987)=%.4f "
        "comp=%.2fx vgpr=%.2fx\n",
        max_parseval_err, max_inv_err, max_wave_diff,
        comm_17, comm_987, rope_17_5, rope_hi,
        sav.compression_ratio_27b, sav.vgpr_reduction_2b_scale);
}

void test_pillar1_snr_and_mae() {
    SplitMix64 rng(0x180A27B0ULL);
    constexpr size_t kNumTrials = 256u;
    constexpr double kSpikeProb = 0.05;  // ~3 spikes per 64-dim heavy-tailed key (matches H180A)

    std::vector<double> ref_dots(kNumTrials);
    std::vector<double> raw_dots(kNumTrials);
    std::vector<double> wht0_dots(kNumTrials);
    std::vector<double> wht3_dots(kNumTrials);

    std::vector<double> ref_spike_dots(kNumTrials);
    std::vector<double> raw_spike_dots(kNumTrials);
    std::vector<double> wht0_spike_dots(kNumTrials);
    std::vector<double> wht3_spike_dots(kNumTrials);

    for (size_t t = 0u; t < kNumTrials; ++t) {
        std::array<float, kHeadDim> k{};
        std::array<float, kHeadDim> q_gauss{};
        std::array<float, kHeadDim> q_spike{};
        std::vector<size_t> spike_idx;
        for (size_t i = 0u; i < kHeadDim; ++i) {
            float v = static_cast<float>(rng.normal());
            if (rng.next_double() < kSpikeProb) {
                const float mag = 6.0f + 1.5f * static_cast<float>(rng.next_double());
                v *= mag;
                spike_idx.push_back(i);
            }
            k[i] = v;
            q_gauss[i] = static_cast<float>(rng.normal());
            q_spike[i] = static_cast<float>(0.2 * rng.normal());
        }
        // Spike-aligned induction query (H180A heavy-tailed Q·K^T regime)
        if (!spike_idx.empty()) {
            for (size_t idx : spike_idx) {
                q_spike[idx] += (k[idx] >= 0.0f ? 1.5f : -1.5f);
            }
        } else {
            // Ensure at least one dominant outlier channel per trial
            const size_t idx = t & 63u;
            k[idx] = (k[idx] >= 0.0f ? 7.0f : -7.0f);
            q_spike[idx] += (k[idx] >= 0.0f ? 1.5f : -1.5f);
        }

        // Normalize query to unit L2 for clean logit MAE scale
        double qn_g = 0.0, qn_s = 0.0;
        for (size_t i = 0u; i < kHeadDim; ++i) {
            qn_g += static_cast<double>(q_gauss[i]) * static_cast<double>(q_gauss[i]);
            qn_s += static_cast<double>(q_spike[i]) * static_cast<double>(q_spike[i]);
        }
        const float inv_g = static_cast<float>(1.0 / std::sqrt(qn_g));
        const float inv_s = static_cast<float>(1.0 / std::sqrt(qn_s));
        for (size_t i = 0u; i < kHeadDim; ++i) {
            q_gauss[i] *= inv_g;
            q_spike[i] *= inv_s;
        }

        const Raw2bKey18B raw_k = encode_raw_2b_key_18b(k);
        const Wht64Key27B wht0_k = encode_wht64_key_27b(k, false);
        const Wht64Key27B wht3_k = encode_wht64_key_27b(k, true);

        auto qg_wht = q_gauss;
        auto qs_wht = q_spike;
        wht64_inplace_f32(qg_wht);
        wht64_inplace_f32(qs_wht);

        // Normalize key in ref scale
        double kn = 0.0;
        for (size_t i = 0u; i < kHeadDim; ++i) kn += static_cast<double>(k[i]) * static_cast<double>(k[i]);
        const double inv_k = 1.0 / std::sqrt(kn);

        ref_dots[t]  = static_cast<double>(dot_f32(q_gauss, k)) * inv_k;
        raw_dots[t]  = static_cast<double>(dot_raw_2b_key_18b(q_gauss, raw_k)) * inv_k;
        wht0_dots[t] = static_cast<double>(dot_wht64_key_27b(qg_wht, wht0_k)) * inv_k;
        wht3_dots[t] = static_cast<double>(dot_wht64_key_27b(qg_wht, wht3_k)) * inv_k;

        ref_spike_dots[t]  = static_cast<double>(dot_f32(q_spike, k)) * inv_k;
        raw_spike_dots[t]  = static_cast<double>(dot_raw_2b_key_18b(q_spike, raw_k)) * inv_k;
        wht0_spike_dots[t] = static_cast<double>(dot_wht64_key_27b(qs_wht, wht0_k)) * inv_k;
        wht3_spike_dots[t] = static_cast<double>(dot_wht64_key_27b(qs_wht, wht3_k)) * inv_k;
    }

    const double snr_raw  = compute_snr_db(ref_spike_dots, raw_spike_dots);
    const double snr_wht0 = compute_snr_db(ref_spike_dots, wht0_spike_dots);
    const double snr_wht3 = compute_snr_db(ref_spike_dots, wht3_spike_dots);
    const double snr_wht3_g = compute_snr_db(ref_dots, wht3_dots);

    const double mae_raw  = compute_mae(ref_spike_dots, raw_spike_dots);
    const double mae_wht0 = compute_mae(ref_spike_dots, wht0_spike_dots);
    const double mae_wht3 = compute_mae(ref_spike_dots, wht3_spike_dots);
    const double mae_ratio = mae_raw / std::max(mae_wht3, 1e-12);

    std::printf(
        "[INFO] Heavy-tailed 2b SNR (spike-aligned, N=%zu): RAW_2B=%.2f dB  WHT64_0EXC=%.2f dB  "
        "WHT64_3EXC=%.2f dB (delta=+%.2f dB vs RAW) | gauss WHT64_3EXC=%.2f dB\n",
        kNumTrials, snr_raw, snr_wht0, snr_wht3, snr_wht3 - snr_raw, snr_wht3_g);
    std::printf(
        "[INFO] Spike-aligned logit MAE: RAW_2B=%.4f  WHT64_0EXC=%.4f  WHT64_3EXC=%.4f (%.2fx lower vs RAW)\n",
        mae_raw, mae_wht0, mae_wht3, mae_ratio);

    check_true(snr_wht3 >= 10.0, "WHT64 + 3 FP16 outliers SNR >= 10.0 dB");
    check_true((snr_wht3 - snr_raw) >= 5.5, "WHT64 + 3 outliers >= +5.5 dB over RAW_2B");
    check_true(mae_ratio >= 3.5, "WHT64 + 3 outliers >= 3.5x lower logit MAE vs RAW_2B");

    // Multi-page fused scoring parity check (P = 8 pages = 512 keys)
    constexpr size_t kPages = 8u;
    std::array<float, kHeadDim> q_mp{};
    for (size_t i = 0u; i < kHeadDim; ++i) q_mp[i] = static_cast<float>(rng.normal());
    std::vector<Wht64Key27B> keys_mp(kPages * kKeysPerPage);
    for (size_t k = 0u; k < keys_mp.size(); ++k) {
        std::array<float, kHeadDim> kv{};
        for (size_t i = 0u; i < kHeadDim; ++i) kv[i] = static_cast<float>(rng.normal());
        keys_mp[k] = encode_wht64_key_27b(kv, true);
    }
    std::vector<float> logits_mp(keys_mp.size(), 0.0f);
    const auto elig = score_pages_parseval_wht64_nope(false, &q_mp, keys_mp.data(), kPages, logits_mp.data());
    check_true(elig.eligible, "Multi-page NoPE-DSA scoring eligible");
    auto q_mp_wht = q_mp;
    wht64_inplace_f32(q_mp_wht);
    for (size_t k = 0u; k < keys_mp.size(); ++k) {
        const float expected = dot_wht64_key_27b(q_mp_wht, keys_mp[k]);
        check_true(logits_mp[k] == expected, "Multi-page logit matches direct dot bit-for-bit");
    }
    std::printf("[PASS] Pillar 1 SNR/MAE & multi-page parity (P=8, 512 keys)\n");
}

void test_pillar2_remez_and_pade() {
    auto exp_neg = [](double x) { return std::exp(-x); };

    // 1. Equioscillation certificates on exact precomputed Remez coefficients
    const std::vector<double> r5(kExpRemez5F64.begin(), kExpRemez5F64.end());
    const std::vector<double> r7(kExpRemez7F64.begin(), kExpRemez7F64.end());
    const std::vector<double> s6(kSiluEvenRemez6UF64.begin(), kSiluEvenRemez6UF64.end());

    const auto rep_r5 = verify_equioscillation_f64(exp_neg, r5, 0.0, kLn2F64, 4000u, 1e-11);
    const auto rep_r7 = verify_equioscillation_f64(exp_neg, r7, 0.0, kLn2F64, 4000u, 1e-11);
    const auto rep_s6 = verify_equioscillation_f64(exact_silu_even_u_f64, s6, 0.0, 36.0, 4000u, 1e-11);

    check_true(rep_r5.passed, "exp Remez deg 5 equioscillation PASS");
    check_true(rep_r5.max_abs_err <= 6.0e-8, "exp Remez deg 5 L_inf <= 6e-8");
    check_true(rep_r7.passed, "exp Remez deg 7 equioscillation PASS");
    check_true(rep_r7.max_abs_err <= 1.0e-10, "exp Remez deg 7 L_inf <= 1e-10");
    check_true(rep_s6.passed, "SiLU even Remez deg 6 equioscillation PASS");
    check_true(rep_s6.max_abs_err <= 4.0e-2, "SiLU even Remez deg 6 L_inf <= 4.0e-2");

    std::printf(
        "[PASS] Equioscillation: exp_r5(ext=%zu, E=%.6e, sp=%.3e) "
        "exp_r7(ext=%zu, E=%.6e, sp=%.3e) silu_r6(ext=%zu, E=%.6e, sp=%.3e)\n",
        rep_r5.num_extrema, rep_r5.max_abs_err, rep_r5.spread,
        rep_r7.num_extrema, rep_r7.max_abs_err, rep_r7.spread,
        rep_s6.num_extrema, rep_s6.max_abs_err, rep_s6.spread);

    // 2. Runtime Remez exchange solver reproduces kExpRemez5F64
    std::vector<double> solved_r5;
    double solved_err = 0.0;
    const bool ok_sol = remez_exchange_f64(exp_neg, 0.0, kLn2F64, 5u, solved_r5, solved_err);
    check_true(ok_sol && solved_r5.size() == 6u, "Runtime Remez exchange solver converged");
    double max_coeff_diff = 0.0;
    for (size_t k = 0u; k < 6u; ++k) {
        const double d = std::fabs(solved_r5[k] - kExpRemez5F64[k]);
        if (d > max_coeff_diff) max_coeff_diff = d;
    }
    check_true(max_coeff_diff < 1e-11, "Runtime Remez deg 5 matches precomputed coeffs < 1e-11");
    std::printf("[PASS] Runtime Remez exchange deg 5 coeff diff=%.3e E=%.6e\n",
                max_coeff_diff, solved_err);

    // 3. Dense FP32 sweep: 100,001 points on [0, 8] (exp) and [-6, 6] (SiLU)
    constexpr size_t kN = 100000u;
    double max_err_r5 = 0.0;
    double max_err_r7 = 0.0;
    uint64_t max_ulp_r5 = 0u;
    uint64_t max_ulp_r7 = 0u;
    for (size_t i = 0u; i <= kN; ++i) {
        const float x = static_cast<float>(8.0 * static_cast<double>(i) / static_cast<double>(kN));
        const float ref_f32 = static_cast<float>(std::exp(-static_cast<double>(x)));
        const float y5 = exp_neg_remez5_f32(x);
        const float y7 = exp_neg_remez7_f32(x);

        const double e5 = std::fabs(static_cast<double>(y5) - std::exp(-static_cast<double>(x)));
        const double e7 = std::fabs(static_cast<double>(y7) - std::exp(-static_cast<double>(x)));
        if (e5 > max_err_r5) max_err_r5 = e5;
        if (e7 > max_err_r7) max_err_r7 = e7;

        const uint64_t u5 = fp32_ulp_diff(y5, ref_f32);
        const uint64_t u7 = fp32_ulp_diff(y7, ref_f32);
        if (u5 > max_ulp_r5) max_ulp_r5 = u5;
        if (u7 > max_ulp_r7) max_ulp_r7 = u7;
    }

    double max_err_silu = 0.0;
    for (size_t i = 0u; i <= kN; ++i) {
        const float x = static_cast<float>(-6.0 + 12.0 * static_cast<double>(i) / static_cast<double>(kN));
        const float ys = silu_remez6_even_f32(x);
        const double es = std::fabs(static_cast<double>(ys) - exact_silu_f64(static_cast<double>(x)));
        if (es > max_err_silu) max_err_silu = es;
    }

    std::printf(
        "[INFO] FP32 sweep (N=%zu): exp_r5 max_err=%.3e max_ulp=%llu | "
        "exp_r7 max_err=%.3e max_ulp=%llu | silu_r6 max_err=%.6e\n",
        kN + 1u, max_err_r5, static_cast<unsigned long long>(max_ulp_r5),
        max_err_r7, static_cast<unsigned long long>(max_ulp_r7),
        max_err_silu);

    check_true(max_err_r5 <= 1.0e-7, "FP32 exp_neg_remez5 max_err <= 1e-7 on [0,8]");
    check_true(max_ulp_r5 <= 2u, "FP32 exp_neg_remez5 max_ulp <= 2 on [0,8]");
    check_true(max_err_r7 <= 1.0e-7, "FP32 exp_neg_remez7 max_err <= 1e-7 on [0,8]");
    check_true(max_ulp_r7 <= 1u, "FP32 exp_neg_remez7 max_ulp <= 1 on [0,8]");
    check_true(max_err_silu <= 4.0e-2, "FP32 silu_remez6_even max_err <= 4.0e-2 on [-6,6]");

    // 4. Pade [3/4] and [4/4] exact Taylor series match + 0 real poles + [0,16] dominance
    auto check_pade_taylor = [](const double* p, size_t L, const double* q, size_t M) {
        double max_res = 0.0;
        for (size_t n = 0u; n <= L + M; ++n) {
            const double lhs = (n <= L) ? p[n] : 0.0;
            double rhs = 0.0;
            double fact = 1.0;
            for (size_t k = 0u; k <= n; ++k) {
                const size_t d = n - k;
                if (k > 0u) fact *= static_cast<double>(d + 1u);
                // compute (-1)^d / d! directly
                double t = 1.0;
                for (size_t j = 1u; j <= d; ++j) t *= -1.0 / static_cast<double>(j);
                const double qk = (k <= M) ? q[k] : 0.0;
                rhs += qk * t;
            }
            (void)fact;
            const double r = std::fabs(lhs - rhs);
            if (r > max_res) max_res = r;
        }
        return max_res;
    };
    const double tay34 = check_pade_taylor(kExpPade34NumF64.data(), 3u, kExpPade34DenF64.data(), 4u);
    const double tay44 = check_pade_taylor(kExpPade44NumF64.data(), 4u, kExpPade44DenF64.data(), 4u);
    check_true(tay34 < 1e-15, "Pade [3/4] Taylor residual < 1e-15");
    check_true(tay44 < 1e-15, "Pade [4/4] Taylor residual < 1e-15");

    // Check denominator strictly positive across [-20, 20] (even M=4 => 0 real poles on R)
    double min_den34 = 1e30, min_den44 = 1e30;
    for (int i = -2000; i <= 2000; ++i) {
        const double x = static_cast<double>(i) * 0.01;
        double d34 = 0.0, d44 = 0.0;
        for (int k = 4; k >= 0; --k) {
            d34 = std::fma(d34, x, kExpPade34DenF64[static_cast<size_t>(k)]);
            d44 = std::fma(d44, x, kExpPade44DenF64[static_cast<size_t>(k)]);
        }
        if (d34 < min_den34) min_den34 = d34;
        if (d44 < min_den44) min_den44 = d44;
    }
    check_true(min_den34 > 0.0, "Pade [3/4] has ZERO real poles on [-20, 20]");
    check_true(min_den44 > 0.0, "Pade [4/4] has ZERO real poles on [-20, 20]");

    // Compare Pade [3/4] vs Remez deg 5 (unreduced) vs Taylor deg 8 on [0, 16]
    std::vector<double> r5_16;
    double r5_16_err = 0.0;
    check_true(remez_exchange_f64(exp_neg, 0.0, 16.0, 5u, r5_16, r5_16_err), "Remez5 [0,16] solved");
    double p34_08 = 0.0, p34_16 = 0.0, p44_08 = 0.0, t8_08 = 0.0, t8_16 = 0.0;
    for (size_t i = 0u; i <= 8000u; ++i) {
        const double x = 16.0 * static_cast<double>(i) / 8000.0;
        const double ex = std::exp(-x);
        const double e34 = std::fabs(exp_neg_pade34_f64(x) - ex);
        const double e44 = std::fabs(exp_neg_pade44_f64(x) - ex);
        const double et8 = std::fabs(eval_taylor_exp_neg_f64(x, 8u) - ex);
        if (e34 > p34_16) p34_16 = e34;
        if (et8 > t8_16)  t8_16 = et8;
        if (x <= 8.0) {
            if (e34 > p34_08) p34_08 = e34;
            if (e44 > p44_08) p44_08 = e44;
            if (et8 > t8_08)  t8_08 = et8;
        }
    }
    check_true(p34_16 < r5_16_err, "Pade [3/4] beats unreduced Remez5 on [0, 16]");
    check_true((t8_16 / p34_16) > 1.0e6, "Pade [3/4] beats Taylor8 by > 1e6x on [0, 16]");
    check_true((t8_08 / p44_08) > 2.0e4, "Pade [4/4] beats Taylor8 by > 2e4x on [0, 8]");

    std::printf(
        "[PASS] Pade: tay34=%.3e tay44=%.3e min_den34=%.4f min_den44=%.4f | "
        "[0,8]: P34=%.4e P44=%.4e Tay8=%.2e | [0,16]: P34=%.4e < Remez5=%.4e << Tay8=%.2e\n",
        tay34, tay44, min_den34, min_den44,
        p34_08, p44_08, t8_08, p34_16, r5_16_err, t8_16);
}

}  // namespace

int main() {
    test_settings_defaults();
    test_fp16_roundtrip();
    test_pillar1_parseval_and_rope_kill();
    test_pillar1_snr_and_mae();
    test_pillar2_remez_and_pade();
    std::printf("[ALL PASS] test_w149_a_parseval_wht_and_remez_cpu (%d checks)\n", g_pass);
    return 0;
}
