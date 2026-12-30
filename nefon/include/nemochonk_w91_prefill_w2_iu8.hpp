#pragma once

#include <algorithm>
#include <cstdint>

namespace hf::nemochonk {

// Wave-91 Track 3 (W91-P1):
// Opt-in pure-rate routed-MoE W2 IU8 (BM=256 / BM=128, 512T, PER_KB=false, FOLD=false,
// BM=128 LDS=32 KiB) + W89-style Zero-Copy bank-colored A[3]/B[2][4] register ring
// on W2 (BM=256/128) and W1 BM=128 (leaving W1 BM=256 @ 189-190V and W1 BM=64 @ 130/144V untouched).
//
// Model bit-width reality verified against core_v7pp_final_exl3 & core_v75s_final_exl3:
//   - w1_bits: 100% K_BITS=2 (w1_mode == 2)
//   - w2_bits: 12,480/14,336 (87.1%) K_BITS=15 (1.5b) + 1,856/14,336 (12.9%) K_BITS=2 (2.0b)
//              -> 26 layers w2_mode == 215, 2 layers w2_mode == 2, 0 layers pure w2_mode == 15.
//   - Therefore W91-P1 supports w2_mode in {15, 2, 215} using pure, non-branching per-rate kernels
//     (1 pass for 15 or 2; 2 disjoint filter_bits passes for 215) with single per-row signed INT8
//     quantization (zero inner-loop FP32 FOLD drains, 512 threads, 2 CTAs/WGP target).
//
// Activation sign note:
//   - Pre-WHT ClampedReLU^2 output is non-negative [0, max], but W1's epilogue multiplies by
//     w2_suh (+/-1) and applies WHT-128 before writing a1_rot. Post-WHT a1_rot is signed and
//     zero-centered, so signed int8 [-127, 127] (neg_lo:[1,0,0], a_sign=true x uint8 weight)
//     is required; unsigned uint8 would clip ~50% of post-WHT elements.

inline constexpr int kW91W2Iu8MinM = 65;          // M_expert <= 64 falls back to FP16 db_w2<64> (5 CTAs/WGP).
inline constexpr int kW91W2Iu8Bm128MaxM = 128;
inline constexpr int kW91W2Iu8Bm256MaxM = 256;
inline constexpr uint32_t kW91W2Iu8Bm128LdsBytes = 32768u;
inline constexpr uint32_t kW91W2Iu8Bm256LdsBytes = 65536u;
inline constexpr int kW91W2Iu8Threads = 512;
inline constexpr int kW91W2Iu8CoreFF = 4096;
inline constexpr int kW91W2Iu8CoreL = 768;

// Exact EXL3 mul1 U8 dequantization constants (mirror of mcg_codebook.cuh / gemm_trellis_prefill.cu).
inline constexpr float kW91Exl3Mul1SwU8 = 1.0f / 39.758625f;
inline constexpr float kW91Exl3Mul1ZwU8 = 127.62073f;

inline constexpr bool w91_w2_iu8_mode_supported(int w2_mode) noexcept {
    return (w2_mode == 15) || (w2_mode == 2) || (w2_mode == 215);
}

// Returns 0 for FP16 fallback (cnt <= 64), 128 for bucket(1), 256 for bucket(2).
inline constexpr int w91_w2_iu8_select_bm(int cnt) noexcept {
    if (cnt < kW91W2Iu8MinM) return 0;
    if (cnt <= kW91W2Iu8Bm128MaxM) return 128;
    return 256;
}

inline constexpr bool w91_w2_iu8_shape_eligible(
    bool flag_on,
    int FF,
    int L,
    int E,
    int grid_u,
    int w2_mode,
    int out_mode,
    bool has_topk_w,
    int K,
    bool has_w2_bits_off,
    bool k_grid2_eq_1,
    bool nblock_outer
) noexcept {
    if (!flag_on || nblock_outer || !k_grid2_eq_1) return false;
    if (FF != kW91W2Iu8CoreFF || L != kW91W2Iu8CoreL) return false;
    if (E <= 0 || grid_u <= 0) return false;
    if (!w91_w2_iu8_mode_supported(w2_mode)) return false;
    if (w2_mode == 215 && !has_w2_bits_off) return false;
    if (out_mode < 0 || out_mode > 3) return false;
    if (out_mode == 3 && (!has_topk_w || K <= 0)) return false;
    return true;
}

// Disjoint bank-colored zero-copy A[3]/B[2][4] ring schedule (identical order to W89-T2):
//   ks in {0, 1, 2, 3}: A_CUR = ks % 3, B_BUF = ks & 1, B_SLOT = (ks & 1) * 4 + ni.
inline constexpr int w91_ring_a_slot(int ks) noexcept { return ks % 3; }
inline constexpr int w91_ring_b_buf(int ks) noexcept { return ks & 1; }
inline constexpr int w91_ring_b_slot(int ks, int ni) noexcept { return ((ks & 1) ? 4 : 0) + ni; }

// Compact STRIPS==1 pinned bank-colored VGPR layout (v[0:78], -47 regs ceiling vs v[118:125]):
//   C/D: wacc[0][0..3] in v[0:31]  (all base % 4 == 0 -> banks 0, 1)
//   A  : A_SLOT 0..2   in v[34:45] (all base % 4 == 2 -> bank 2)
//   B  : B_SLOT 0..7   in v[47:78] (all base % 4 == 3 -> bank 3)
inline constexpr int w91_s1_ring_c_base(int ni) noexcept { return ni * 8; }
inline constexpr int w91_s1_ring_a_base(int a_slot) noexcept { return 34 + a_slot * 4; }
inline constexpr int w91_s1_ring_b_base(int b_slot) noexcept { return 47 + b_slot * 4; }

// STRIPS==2 pinned bank-colored VGPR layout (reuses W89-T2 exl3_wmma_iu8_db_bank_free v[0:125]):
//   C/D: wacc[0..1][0..3] in v[0:63]              (base % 4 == 0 -> banks 0, 1)
//   A  : A_SLOT 0..1 in v[66:81], 2 in v[118:125] (base % 4 == 2 -> bank 2)
//   B  : B_SLOT 0..3 in v[83:98], 4..7 in v[99:114] (base % 4 == 3 -> bank 3)
inline constexpr int w91_s2_ring_c_base(int mi, int ni) noexcept { return (mi * 4 + ni) * 8; }
inline constexpr int w91_s2_ring_a_base(int a_slot, int mi) noexcept {
    return (a_slot < 2) ? (66 + a_slot * 8 + mi * 4) : (118 + mi * 4);
}
inline constexpr int w91_s2_ring_b_base(int b_slot) noexcept { return 83 + b_slot * 4; }

inline constexpr bool w91_ring_regs_valid_s1() noexcept {
    // Disjointness and bank coloring check across C[0..3], A[0..2], B[0..7].
    for (int ni = 0; ni < 4; ++ni) {
        if ((w91_s1_ring_c_base(ni) & 3) != 0) return false;
    }
    for (int a = 0; a < 3; ++a) {
        if ((w91_s1_ring_a_base(a) & 3) != 2) return false;
    }
    for (int b = 0; b < 8; ++b) {
        if ((w91_s1_ring_b_base(b) & 3) != 3) return false;
    }
    // Monotonic disjoint intervals: [0,31], [34,45], [47,78].
    return (w91_s1_ring_c_base(3) + 7 < w91_s1_ring_a_base(0)) &&
           (w91_s1_ring_a_base(2) + 3 < w91_s1_ring_b_base(0)) &&
           (w91_s1_ring_b_base(7) + 3 == 78);
}

inline constexpr bool w91_ring_regs_valid_s2() noexcept {
    for (int mi = 0; mi < 2; ++mi) {
        for (int ni = 0; ni < 4; ++ni) {
            if ((w91_s2_ring_c_base(mi, ni) & 3) != 0) return false;
        }
        for (int a = 0; a < 3; ++a) {
            if ((w91_s2_ring_a_base(a, mi) & 3) != 2) return false;
        }
    }
    for (int b = 0; b < 8; ++b) {
        if ((w91_s2_ring_b_base(b) & 3) != 3) return false;
    }
    return (w91_s2_ring_c_base(1, 3) + 7 < w91_s2_ring_a_base(0, 0)) &&
           (w91_s2_ring_a_base(1, 1) + 3 < w91_s2_ring_b_base(0)) &&
           (w91_s2_ring_b_base(7) + 3 < w91_s2_ring_a_base(2, 0));
}

// Conservative throughput projection from baseline 4,096-tok superbatch ms/SB.
inline double w91_project_prefill_tps(double base_ms_per_1024t, double delta_ms_per_1024t) noexcept {
    const double eff = std::max(1.0, base_ms_per_1024t + delta_ms_per_1024t);
    return 1024000.0 / eff;
}

} // namespace hf::nemochonk
