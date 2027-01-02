// ============================================================================
// WAVE-150-C CPU Forensic Test Suite (-Wall -Wextra -Werror -Wpedantic -UNDEBUG)
//   Pillar 1 — H199A Fused Gate+Up+SwiGLU + WHT-64 + Remez deg-6 SiLU
//   Pillar 2 — H198A 1.58-Bit Ternary (3^5=243<=256) + B=8 M=6 (T=48<64)
//              WMMA Cliff Guard + TOP64 vs FULL_V (131,072) TVD = 0.0 Proof
// ============================================================================

#include "nemochonk_w150_c_fused_gate_up_swiglu_and_ternary158.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace hf::nemochonk::w150c;

static size_t g_checks = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        ++g_checks;                                                             \
        assert((cond));                                                         \
    } while (0)

static void test_fp16_bf16_roundtrip() {
    SplitMix64 rng(0x150C0001ULL);
    double max_rel_fp16 = 0.0;
    double max_rel_bf16 = 0.0;
    for (int i = 0; i < 1024; ++i) {
        const float x = static_cast<float>(rng.normal() * 3.0);
        if (std::fabs(x) < 1e-3f) continue;
        const float f16 = fp16_to_fp32(fp32_to_fp16(x));
        const float bf  = bf16_to_fp32(fp32_to_bf16(x));
        max_rel_fp16 = std::max(max_rel_fp16, std::fabs(double(f16) - double(x)) / std::fabs(double(x)));
        max_rel_bf16 = std::max(max_rel_bf16, std::fabs(double(bf)  - double(x)) / std::fabs(double(x)));
    }
    CHECK(max_rel_fp16 < 1e-3);
    CHECK(max_rel_bf16 < 1e-2);
    CHECK(fp16_to_fp32(fp32_to_fp16(0.0f)) == 0.0f);
    CHECK(fp16_to_fp32(fp32_to_fp16(1.0f)) == 1.0f);
    CHECK(bf16_to_fp32(fp32_to_bf16(1.0f)) == 1.0f);
    std::printf("[PASS] fp16/bf16 roundtrip: max_rel_fp16=%.3e max_rel_bf16=%.3e\n",
                max_rel_fp16, max_rel_bf16);
}

static void test_wht64_parseval_and_remez_silu() {
    SplitMix64 rng(0x150C0002ULL);
    double max_parseval = 0.0;
    double max_inv      = 0.0;
    for (int t = 0; t < 128; ++t) {
        double q[64], k[64], hq[64], hk[64], hh[64];
        for (int i = 0; i < 64; ++i) {
            q[i]  = rng.normal();
            k[i]  = rng.normal();
            hq[i] = q[i];
            hk[i] = k[i];
        }
        fwht64_f64(hq);
        fwht64_f64(hk);
        double d1 = 0.0, d2 = 0.0;
        for (int i = 0; i < 64; ++i) {
            d1 += q[i] * k[i];
            d2 += hq[i] * hk[i];
            hh[i] = hk[i];
        }
        fwht64_f64(hh);
        max_parseval = std::max(max_parseval, std::fabs(d1 - d2));
        for (int i = 0; i < 64; ++i) {
            max_inv = std::max(max_inv, std::fabs(hh[i] - k[i]));
        }
    }
    CHECK(max_parseval < 1e-13);
    CHECK(max_inv < 1e-14);

    // Dense check of even Remez deg-6 SiLU on [-6, 6]
    double max_silu_err = 0.0;
    constexpr int kN = 12001;
    for (int i = 0; i < kN; ++i) {
        const float x = -6.0f + (12.0f * static_cast<float>(i)) / static_cast<float>(kN - 1);
        const double err = std::fabs(static_cast<double>(silu_remez6_even_f32(x)) -
                                     silu_exact_f64(static_cast<double>(x)));
        max_silu_err = std::max(max_silu_err, err);
    }
    CHECK(max_silu_err <= 4.0e-2);
    std::printf("[PASS] wht64+silu: parseval=%.3e inv=%.3e remez6_silu_err=%.6f\n",
                max_parseval, max_inv, max_silu_err);
}

static void test_h199a_tile_planner_and_roofline() {
    // Best H199A tile (16, 64, 32): <= 40 VGPR, <= 8 KiB LDS, 0 bank conflicts!
    const FusedFfnTilePlan best = plan_fused_ffn_tile(
        FusedFfnMode::FusedGateUpSwiglu, 16, 64, 32, false, false, true);
    CHECK(best.accepted);
    CHECK(best.reject_reason == FusedFfnRejectReason::None);
    CHECK(best.est_vgpr == 40u);
    CHECK(best.est_waves_per_simd >= 12u);
    CHECK(best.lds_model_bytes == 6336u);
    CHECK(best.lds_aligned_bytes == 6464u);
    CHECK(best.lds_aligned_bytes <= kH199aMaxLdsBytes);
    CHECK(best.lds_bank_conflicts == 0u);
    CHECK(!best.vgpr_spill_expected);

    // WHT-64 allowed on NoPE, strictly fail-closed on RoPE!
    const FusedFfnTilePlan wht_ok = plan_fused_ffn_tile(
        FusedFfnMode::FusedGateUpSwiglu, 16, 64, 32, true, false, true);
    CHECK(wht_ok.accepted);
    const FusedFfnTilePlan wht_rope = plan_fused_ffn_tile(
        FusedFfnMode::FusedGateUpSwiglu, 16, 64, 32, true, true, false);
    CHECK(!wht_rope.accepted);
    CHECK(wht_rope.reject_reason == FusedFfnRejectReason::RejectRoPEParsevalBreak);

    // Fused-All-3 (Gate+Up+Down) MUST FAIL-CLOSED!
    const FusedFfnTilePlan all3_bm4 = plan_fused_ffn_tile(
        FusedFfnMode::FusedAll3GateUpDown, 4, 32, 32, false, false, false);
    CHECK(!all3_bm4.accepted);
    CHECK(all3_bm4.reject_reason == FusedFfnRejectReason::RejectFusedAll3VgprSpill);
    CHECK(all3_bm4.vgpr_spill_expected);
    CHECK(all3_bm4.est_vgpr >= kH199aSpillCliffVgpr);

    const FusedFfnTilePlan all3_bm1 = plan_fused_ffn_tile(
        FusedFfnMode::FusedAll3GateUpDown, 1, 32, 32, false, false, false);
    CHECK(!all3_bm1.accepted);
    CHECK(all3_bm1.reject_reason == FusedFfnRejectReason::RejectFusedAll3VgprSpill);

    // Invalid shape fail-closed
    const FusedFfnTilePlan bad_shape = plan_fused_ffn_tile(
        FusedFfnMode::FusedGateUpSwiglu, 16, 30, 32, false, false, false);
    CHECK(!bad_shape.accepted);
    CHECK(bad_shape.reject_reason == FusedFfnRejectReason::RejectInvalidShape);

    // Stride conflict check: unpadded stride 32 has 32-way conflict, padded 33/17 has 1-way (0 conflicts!)
    CHECK(lds_bank_conflict_ways(32u) == 32u);
    CHECK(lds_bank_conflict_ways(33u) == 1u);
    CHECK(lds_bank_conflict_ways(17u) == 1u);

    // Roofline anchors (H199A: B1 e_acc=4.94, B4 e_acc=4.88 matching 2.74% / 1.58% step gains!)
    const H199aRooflineResult r_b1_820 = compute_h199a_roofline(1u, 820.0, 1253.1, 10.0000, 4.94);
    const H199aRooflineResult r_b4_820 = compute_h199a_roofline(4u, 820.0, 2415.4, 36.7305, 4.88);
    CHECK(std::fabs(r_b1_820.saved_launch_us - 98.0) < 1e-9);
    CHECK(r_b1_820.saved_inter_mb > 5.00 && r_b1_820.saved_inter_mb < 5.04);
    CHECK(r_b4_820.saved_inter_mb > 20.0 && r_b4_820.saved_inter_mb < 20.1);
    CHECK(r_b1_820.fused_gu_gain_pct > 2.5 && r_b1_820.fused_gu_gain_pct < 3.1);
    CHECK(r_b4_820.fused_gu_gain_pct > 1.4 && r_b4_820.fused_gu_gain_pct < 1.8);
    CHECK(r_b1_820.fused_gu_wht64_gain_pct > r_b1_820.fused_gu_gain_pct);
    CHECK(r_b1_820.fused_all3_gain_pct < 0.0);
    CHECK(r_b4_820.fused_all3_gain_pct < 0.0);

    std::printf("[PASS] H199A tile+roofline: best=(%u,%u,%u) vgpr=%u lds=%u/%u bc=%u b1_gu=%.1f(+%.2f%%) b4_gu=%.1f(+%.2f%%)\n",
                best.bm, best.bn, best.bk, best.est_vgpr, best.lds_model_bytes, best.lds_aligned_bytes,
                best.lds_bank_conflicts, r_b1_820.fused_gu_tok_s, r_b1_820.fused_gu_gain_pct,
                r_b4_820.fused_gu_tok_s, r_b4_820.fused_gu_gain_pct);
}

static void test_fused_gate_up_swiglu_oracle_parity() {
    constexpr size_t kM = 16;
    constexpr size_t kN = 32;
    constexpr size_t kK = 64;
    SplitMix64 rng(0x150C0003ULL);

    std::vector<double> x_d(kM * kK), wg_d(kN * kK), wu_d(kN * kK), y_d(kM * kN);
    std::vector<float>  x_f(kM * kK), y_f16(kM * kN), y_f16_rmz(kM * kN), y_bf16(kM * kN);
    std::vector<uint16_t> wg_h(kN * kK), wu_h(kN * kK), wg_bf(kN * kK), wu_bf(kN * kK);

    for (size_t i = 0; i < x_d.size(); ++i) {
        x_d[i] = rng.normal() * 0.25;
        x_f[i] = static_cast<float>(x_d[i]);
    }
    for (size_t i = 0; i < wg_d.size(); ++i) {
        const float gf = static_cast<float>(rng.normal() * 0.25);
        const float uf = static_cast<float>(rng.normal() * 0.25);
        wg_h[i]  = fp32_to_fp16(gf);
        wu_h[i]  = fp32_to_fp16(uf);
        wg_bf[i] = fp32_to_bf16(gf);
        wu_bf[i] = fp32_to_bf16(uf);
        // Align FP64 oracle to exact FP16-represented weights for <=1e-5 parity check
        wg_d[i]  = static_cast<double>(fp16_to_fp32(wg_h[i]));
        wu_d[i]  = static_cast<double>(fp16_to_fp32(wu_h[i]));
    }

    FusedFfnRejectReason rj = FusedFfnRejectReason::None;
    CHECK(fused_gate_up_swiglu_fp64_ref(x_d.data(), wg_d.data(), wu_d.data(), y_d.data(),
                                        kM, kN, kK, false, false, false, &rj));
    CHECK(fused_gate_up_swiglu_fp16_ref(x_f.data(), wg_h.data(), wu_h.data(), y_f16.data(),
                                        kM, kN, kK, false, false, false, &rj));
    CHECK(fused_gate_up_swiglu_fp16_ref(x_f.data(), wg_h.data(), wu_h.data(), y_f16_rmz.data(),
                                        kM, kN, kK, false, false, true, &rj));
    CHECK(fused_gate_up_swiglu_bf16_ref(x_f.data(), wg_bf.data(), wu_bf.data(), y_bf16.data(),
                                        kM, kN, kK, false));

    double max_err_fp32 = 0.0;
    double max_err_rmz  = 0.0;
    double max_err_bf16 = 0.0;
    double max_abs_u    = 0.0;
    for (size_t i = 0; i < y_d.size(); ++i) {
        const size_t m = i / kN;
        const size_t n = i % kN;
        double u_exact = 0.0;
        for (size_t k = 0; k < kK; ++k) u_exact += x_d[m * kK + k] * wu_d[n * kK + k];
        max_abs_u    = std::max(max_abs_u, std::fabs(u_exact));
        max_err_fp32 = std::max(max_err_fp32, std::fabs(static_cast<double>(y_f16[i]) - y_d[i]));
        max_err_rmz  = std::max(max_err_rmz,  std::fabs(static_cast<double>(y_f16_rmz[i]) - y_d[i]));
        max_err_bf16 = std::max(max_err_bf16, std::fabs(static_cast<double>(y_bf16[i]) - y_d[i]));
    }
    CHECK(max_err_fp32 <= 1e-5);
    CHECK(max_err_rmz  <= 0.04 * max_abs_u);  // Remez deg-6 SiLU error <= 3.87e-2 * |u|
    CHECK(max_err_bf16 <= 0.02);

    // WHT-64 Parseval invariance: <Hx, Hw> == <x, w> in FP64 oracle!
    std::vector<double> y_d_wht(kM * kN);
    CHECK(fused_gate_up_swiglu_fp64_ref(x_d.data(), wg_d.data(), wu_d.data(), y_d_wht.data(),
                                        kM, kN, kK, true, false, false, &rj));
    double max_wht_diff = 0.0;
    for (size_t i = 0; i < y_d.size(); ++i) {
        max_wht_diff = std::max(max_wht_diff, std::fabs(y_d_wht[i] - y_d[i]));
    }
    CHECK(max_wht_diff < 1e-13);

    // RoPE + WHT64 MUST fail-closed!
    CHECK(!fused_gate_up_swiglu_fp16_ref(x_f.data(), wg_h.data(), wu_h.data(), y_f16.data(),
                                         kM, kN, kK, true, true, false, &rj));
    CHECK(rj == FusedFfnRejectReason::RejectRoPEParsevalBreak);

    // 2-bit Lloyd-Max fused Gate+Up+SwiGLU smoke test
    constexpr size_t kBytes2b = kN * (kK / 4);
    constexpr size_t kGrp2b   = kN * (kK / 32);
    std::vector<uint8_t> wg2(kBytes2b, 0xE4u), wu2(kBytes2b, 0x1Bu);
    std::vector<uint16_t> sg2(kGrp2b, fp32_to_fp16(0.2f)), su2(kGrp2b, fp32_to_fp16(0.2f));
    std::vector<float> y_2b(kM * kN);
    CHECK(fused_gate_up_swiglu_2bit_ref(x_f.data(), wg2.data(), sg2.data(), wu2.data(), su2.data(),
                                        y_2b.data(), kM, kN, kK, 32u, false));
    for (float v : y_2b) CHECK(std::isfinite(v));

    std::printf("[PASS] fused Gate+Up+SwiGLU parity: fp32_err=%.3e wht64_diff=%.3e rmz_err=%.3e bf16_err=%.3e\n",
                max_err_fp32, max_wht_diff, max_err_rmz, max_err_bf16);
}

static void test_ternary_158_exhaustive_243_and_invalid_243_255() {
    // Exhaustive 243/243 base-3 roundtrip via BOTH LUT and branchless ALU magic-mul!
    for (uint32_t code = 0u; code < 243u; ++code) {
        int8_t lut_t[5] = {0}, alu_t[5] = {0};
        CHECK(unpack_byte_to_5trits_lut(static_cast<uint8_t>(code), lut_t));
        CHECK(unpack_byte_to_5trits_alu(static_cast<uint8_t>(code), alu_t));
        for (int i = 0; i < 5; ++i) {
            CHECK(lut_t[i] == alu_t[i]);
            CHECK(lut_t[i] >= -1 && lut_t[i] <= 1);
        }
        uint8_t re = 0u;
        CHECK(pack_5trits_to_byte(lut_t, re));
        CHECK(re == static_cast<uint8_t>(code));
    }

    // STRICT fail-closed on invalid codes 243..255!
    for (uint32_t code = 243u; code < 256u; ++code) {
        int8_t out_t[5] = {0};
        CHECK(!unpack_byte_to_5trits_lut(static_cast<uint8_t>(code), out_t));
        CHECK(!unpack_byte_to_5trits_alu(static_cast<uint8_t>(code), out_t));
        CHECK(kBase3Lut.valid[code] == 0u);
    }

    // STRICT fail-closed on invalid trit values outside {-1, 0, +1}
    uint8_t bad_code = 0u;
    const int8_t bad_t1[5] = {0, 2, 0, 0, 0};
    const int8_t bad_t2[5] = {-2, 0, 0, 0, 0};
    CHECK(!pack_5trits_to_byte(bad_t1, bad_code));
    CHECK(!pack_5trits_to_byte(bad_t2, bad_code));

    // H198C 4,096-weight pack pin: exact 820 B!
    CHECK(ternary_packed_bytes_for_cols(4096u) == 820u);

    // Pack/unpack matrix + exact 0.000 reconstruction error + GEMM parity + SwiGLU ternary
    constexpr size_t kRows = 16;
    constexpr size_t kCols = 133;  // deliberately non-multiple of 5 and 128!
    constexpr size_t kGrp  = 128;
    SplitMix64 rng(0x150C0004ULL);
    std::vector<int8_t> trits(kRows * kCols);
    for (size_t i = 0; i < trits.size(); ++i) {
        trits[i] = static_cast<int8_t>(static_cast<int>(rng.next_u64() % 3u) - 1);
    }
    const size_t n_grp = ternary_groups_for_cols(kCols, kGrp);
    std::vector<float> scales(kRows * n_grp);
    for (size_t i = 0; i < scales.size(); ++i) {
        scales[i] = 0.05f + 0.25f * static_cast<float>(rng.next_double());
    }

    PackedTernaryMatrix pm;
    CHECK(pack_ternary_matrix(trits.data(), scales.data(), kRows, kCols, kGrp, pm) ==
          TernaryRejectReason::None);
    CHECK(pm.row_bytes == ternary_packed_bytes_for_cols(kCols));
    CHECK(pm.row_bytes == 27u);

    std::vector<int8_t> rt_trits;
    std::vector<float>  rt_scales;
    CHECK(unpack_ternary_matrix(pm, rt_trits, rt_scales) == TernaryRejectReason::None);
    CHECK(rt_trits == trits);  // 0.000 exact reconstruction error!

    // GEMM parity vs explicit dequant
    constexpr size_t kM = 8;
    std::vector<float> x(kM * kCols);
    for (float& v : x) v = static_cast<float>(rng.normal());
    std::vector<float> y_gemm;
    CHECK(ternary158_gemm_ref(x.data(), pm, kM, y_gemm) == TernaryRejectReason::None);
    double max_gemm_err = 0.0;
    for (size_t m = 0; m < kM; ++m) {
        for (size_t r = 0; r < kRows; ++r) {
            double ref = 0.0;
            for (size_t c = 0; c < kCols; ++c) {
                ref += static_cast<double>(x[m * kCols + c]) *
                       static_cast<double>(trits[r * kCols + c]) *
                       static_cast<double>(rt_scales[r * n_grp + c / kGrp]);
            }
            max_gemm_err = std::max(max_gemm_err, std::fabs(static_cast<double>(y_gemm[m * kRows + r]) - ref));
        }
    }
    CHECK(max_gemm_err <= 1e-5);

    // Fused Gate+Up+SwiGLU over ternary packed matrices
    std::vector<float> y_swi;
    CHECK(fused_gate_up_swiglu_ternary158_ref(x.data(), pm, pm, kM, y_swi, false) ==
          TernaryRejectReason::None);
    for (size_t i = 0; i < y_swi.size(); ++i) {
        const float expected = silu_exact_f32(y_gemm[i]) * y_gemm[i];
        CHECK(std::fabs(y_swi[i] - expected) <= 1e-5f);
    }

    // Corrupt a single byte to 243 -> unpack & GEMM MUST fail-closed!
    pm.packed_bytes[0] = 243u;
    CHECK(unpack_ternary_matrix(pm, rt_trits, rt_scales) == TernaryRejectReason::RejectInvalidBase3Code);
    CHECK(ternary158_gemm_ref(x.data(), pm, kM, y_gemm) == TernaryRejectReason::RejectInvalidBase3Code);

    std::printf("[PASS] ternary 1.58b: 243/243 LUT+ALU exact, 243..255 rejected, 4096->%zuB, gemm_err=%.3e\n",
                ternary_packed_bytes_for_cols(4096u), max_gemm_err);
}

static void test_h198a_b8m6_wmma_cliff_and_top64_tvd() {
    // Valid B=8 M=6 (T=48 < 64) 1.58b QAT 1.5B config
    B8M6Config cfg{};
    const B8M6SolVerdict ok = evaluate_b8m6_sol(cfg, 0.0);
    CHECK(ok.accepted);
    CHECK(ok.total_tokens_t == 48u);
    CHECK(ok.dodges_wmma_cliff);
    CHECK(std::fabs(ok.draft_total_mib - kTernary1p5BFootprintMiB) < 0.2);
    CHECK(ok.agg_820_tok_s > 3000.0);
    CHECK(ok.sam_fits_ccd0);  // 16K/slot -> 14.0 MiB <= 16.0 MiB

    // Honest haircut check: -10% E[acc] drops agg820 below 3,000!
    const B8M6SolVerdict hc = evaluate_b8m6_sol(cfg, 0.10);
    CHECK(hc.accepted);
    CHECK(hc.agg_820_tok_s < 3000.0);

    // Un-trimmed 32K/slot SAM breaks CCD0 16 MiB cap (21.0 MiB!)
    B8M6Config sam32 = cfg;
    sam32.sam_diff_pool_k_per_slot = 32.0;
    const B8M6SolVerdict s32 = evaluate_b8m6_sol(sam32, 0.0);
    CHECK(!s32.sam_fits_ccd0);
    CHECK(std::fabs(s32.sam_ccd0_mib - 21.0) < 1e-9);

    // B=8 M=12 (T=96 >= 64) -> KILL_WMMA_CLIFF!
    B8M6Config m12 = cfg;
    m12.spec_m = 12u;
    const B8M6SolVerdict kill_m12 = evaluate_b8m6_sol(m12, 0.0);
    CHECK(!kill_m12.accepted);
    CHECK(kill_m12.reject_reason == TernaryRejectReason::RejectWmmaCliff);
    CHECK(!kill_m12.dodges_wmma_cliff);

    // PTQ-only -> KILL!
    B8M6Config ptq = cfg;
    ptq.is_qat_trained = false;
    const B8M6SolVerdict kill_ptq = evaluate_b8m6_sol(ptq, 0.0);
    CHECK(!kill_ptq.accepted);
    CHECK(kill_ptq.reject_reason == TernaryRejectReason::RejectPtqNotQat);

    // 4-bit draft budget violation -> KILL!
    B8M6Config b4 = cfg;
    b4.weight_bits_bpw = 4.25;
    const B8M6SolVerdict kill_4b = evaluate_b8m6_sol(b4, 0.0);
    CHECK(!kill_4b.accepted);
    CHECK(kill_4b.reject_reason == TernaryRejectReason::RejectDraft4BitBudget);

    // TOP64 vs FULL_V (131,072) exact TVD = 0.0 when full probability mass lies inside top-64!
    std::vector<double> p_full(kH198aFullVocabSize, 0.0);
    std::vector<uint32_t> top64;
    top64.reserve(kH198aTopKLogits);
    SplitMix64 rng(0x150C0005ULL);
    double sum_w = 0.0;
    for (uint32_t i = 0; i < kH198aTopKLogits; ++i) {
        const uint32_t idx = (i * 1999u + 17u) % kH198aFullVocabSize;
        top64.push_back(idx);
        p_full[idx] = 0.1 + rng.next_double();
        sum_w += p_full[idx];
    }
    for (uint32_t idx : top64) p_full[idx] /= sum_w;

    const Top64TvdResult tvd_exact0 = verify_top64_tvd(p_full.data(), p_full.size(), top64, 0.0, false);
    CHECK(tvd_exact0.accepted);
    CHECK(tvd_exact0.tvd == 0.0);
    CHECK(tvd_exact0.outside_tail_mass == 0.0);
    CHECK(tvd_exact0.bw_reduction_x > 600.0);

    const Top64TvdResult tvd_ok = verify_top64_tvd(p_full.data(), p_full.size(), top64, 1e-15, true);
    CHECK(tvd_ok.accepted);
    CHECK(tvd_ok.tvd <= 1e-15);
    CHECK(tvd_ok.outside_tail_mass == 0.0);

    // Leaked mass outside top-64 -> TVD > 0 -> FAIL-CLOSED!
    const double leak = 0.5 * p_full[top64[0]];
    const uint32_t leak_idx = (top64[0] + 1u) % kH198aFullVocabSize;  // guaranteed not in top64
    p_full[top64[0]] -= leak;
    p_full[leak_idx] += leak;
    const Top64TvdResult tvd_bad = verify_top64_tvd(p_full.data(), p_full.size(), top64, 1e-15, false);
    CHECK(!tvd_bad.accepted);
    CHECK(tvd_bad.reject_reason == TernaryRejectReason::RejectTop64TvdNonZero);
    CHECK(std::fabs(tvd_bad.tvd - 0.5 * leak) < 1e-14);
    const Top64TvdResult tvd_bad_norm = verify_top64_tvd(p_full.data(), p_full.size(), top64, 1e-15, true);
    CHECK(!tvd_bad_norm.accepted);
    CHECK(tvd_bad_norm.reject_reason == TernaryRejectReason::RejectTop64TvdNonZero);
    CHECK(std::fabs(tvd_bad_norm.tvd - leak) < 1e-14);

    std::printf("[PASS] B8M6+TOP64: T=%u draft=%.1fMiB agg820=%.1f (hc10%%=%.1f) sam=%.1fMiB tvd_exact=%.1e bw_cut=%.1fx\n",
                ok.total_tokens_t, ok.draft_total_mib, ok.agg_820_tok_s, hc.agg_820_tok_s,
                ok.sam_ccd0_mib, tvd_ok.tvd, tvd_ok.bw_reduction_x);
}

int main() {
    test_fp16_bf16_roundtrip();
    test_wht64_parseval_and_remez_silu();
    test_h199a_tile_planner_and_roofline();
    test_fused_gate_up_swiglu_oracle_parity();
    test_ternary_158_exhaustive_243_and_invalid_243_255();
    test_h198a_b8m6_wmma_cliff_and_top64_tvd();
    std::printf("ALL_W150C_CPU_TESTS_PASS checks=%zu\n", g_checks);
    return 0;
}
