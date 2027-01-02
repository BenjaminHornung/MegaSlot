#pragma once

// ============================================================================
// WAVE-150-C (CONTRACT_50: H199A + H198A):
//   Pillar 1 — H199A gfx1100 Wave32 Fused Gate+Up+SwiGLU (+ WHT-64 Input)
//              - Best tile (BM=16, BN=64, BK=32): <= 40 VGPR, <= 8 KiB LDS
//                (6,336 B analytical / 6,464 B 4-byte-aligned 32-bank padded),
//                0 LDS bank conflicts, 0/0 VGPR/SGPR spills.
//              - Explicit FAIL-CLOSED rejection on Fused-All-3 (Gate+Up+Down)
//                due to VGPR spills (18/24 spill, 0/18 clean @ BM >= 4).
//              - Optional orthonormal WHT-64 input transform (strictly
//                fail-closed on RoPE layers where Parseval breaks).
//              - Exact FP32/FP64 SiLU AND even Remez deg-6 VALU SiLU (0 SFU).
//              - Supports FP16, BF16, 2-bit Lloyd-Max, and 1.58-bit ternary
//                packed Gate/Up weight tiles.
//
//   Pillar 2 — H198A 1.58-Bit Ternary QAT (3^5 = 243 <= 256 Base-3 Packing)
//              + B=8 M=6 (T=48 < 64 WMMA Cliff) SOL Guard + TOP64 TVD=0
//              - Exact 5-trit-per-byte {-1, 0, +1}^5 <-> [0..242] encoder,
//                256-entry LUT decoder, and magic-mul register unpack.
//              - STRICT fail-closed rejection on invalid codes [243..255]
//                and invalid trits outside {-1, 0, +1}.
//              - 1.60 bpw payload / 1.725 bpw w/ FP16 g=128 scale / 365 MiB
//                1.5B draft anchor.
//              - B=8 M=6 (T=48 < 64) WMMA cliff guard (dodges 61.4 TFLOPS cap),
//                fail-closed on PTQ-only, 4-bit draft budget violations, and
//                T >= 64 (e.g. B=8 M=12 -> T=96).
//              - Exact TOP64 vs FULL_V (131,072) TVD = 0.0 verifier.
//
// Pure C++20 header (flat layout under nefon/include/, zero CUDA/HIP deps,
// zero <regex>, Clang-strict -Wall -Wextra -Werror -Wpedantic clean).
//
// Opt-in flags (default "0" in settings_registry.hpp):
//   - NEFON_FFN_FUSED_GATE_UP_SWIGLU
//   - NEFON_DRAFT_TERNARY_1P58B_B8M6
//
// Namespace rule: all symbols live strictly under hf::nemochonk::w150c.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w150c {

// ---- Deterministic SplitMix64 PRNG (zero global state) ----
class SplitMix64 {
public:
    explicit constexpr SplitMix64(uint64_t seed) noexcept : state_(seed) {}

    constexpr uint64_t next_u64() noexcept {
        state_ += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    constexpr double next_double() noexcept {
        constexpr double kInv53 = 1.0 / 9007199254740992.0;  // 2^-53
        return static_cast<double>(next_u64() >> 11) * kInv53;
    }

    double normal() noexcept {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        double u1 = next_double();
        if (u1 < 1e-15) u1 = 1e-15;
        const double u2 = next_double();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
    }

private:
    uint64_t state_;
};

// ---- Portable IEEE-754 binary16 & bfloat16 conversions (RNE) ----
inline uint16_t fp32_to_fp16(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky_mask = round_bit - 1u;
        uint32_t half_mant = mant >> shift;
        if ((mant & round_bit) != 0u &&
            ((mant & sticky_mask) != 0u || (half_mant & 1u) != 0u)) {
            ++half_mant;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky_mask = 0x00000FFFu;
    uint32_t half_mant = mant >> 13;
    uint32_t half_exp = static_cast<uint32_t>(exp);
    if ((mant & round_bit) != 0u &&
        ((mant & sticky_mask) != 0u || (half_mant & 1u) != 0u)) {
        ++half_mant;
        if (half_mant == 0x0400u) {
            half_mant = 0u;
            ++half_exp;
            if (half_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (half_exp << 10) | half_mant);
}

inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t fp32_to_bf16(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);  // quiet NaN
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// ---- Exact & VALU Minimax Remez SiLU ----
inline double silu_exact_f64(double x) noexcept {
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return x / (1.0 + e);
    }
    const double e = std::exp(x);
    return (x * e) / (1.0 + e);
}

inline float silu_exact_f32(float x) noexcept {
    return static_cast<float>(silu_exact_f64(static_cast<double>(x)));
}

// V24-B / W149-A even-reduced Remez deg-6 SiLU on [-6, 6]: 5 VALU ops, 0 SFU
inline float silu_remez6_even_f32(float x) noexcept {
    const float u = x * x;
    float p = std::fmaf( 7.37518280801993617288e-05f, u, -5.70958677963711694425e-03f);
    p       = std::fmaf(p, u,  1.92883984348892041470e-01f);
    p       = std::fmaf(p, u,  3.87240532828264222724e-02f);
    return std::fmaf(0.5f, x, p);
}

// ---- Orthonormal WHT-64 (involution: H_64 * H_64 = I, 1/sqrt(64) = 1/8) ----
inline void fwht64_f64(double v[64]) noexcept {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr double kInvSqrt64 = 0.125;
    for (int i = 0; i < 64; ++i) {
        v[i] *= kInvSqrt64;
    }
}

inline void fwht64_f32(float v[64]) noexcept {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float kInvSqrt64 = 0.125f;
    for (int i = 0; i < 64; ++i) {
        v[i] *= kInvSqrt64;
    }
}

// Applies orthonormal WHT-64 per 64-element block of a vector (requires K % 64 == 0).
inline bool apply_wht64_blocks_f32(const float* in, float* out, size_t len) noexcept {
    if (in == nullptr || out == nullptr || (len % 64u) != 0u) return false;
    for (size_t off = 0; off < len; off += 64u) {
        float tmp[64];
        for (size_t i = 0; i < 64u; ++i) tmp[i] = in[off + i];
        fwht64_f32(tmp);
        for (size_t i = 0; i < 64u; ++i) out[off + i] = tmp[i];
    }
    return true;
}

inline bool apply_wht64_blocks_f64(const double* in, double* out, size_t len) noexcept {
    if (in == nullptr || out == nullptr || (len % 64u) != 0u) return false;
    for (size_t off = 0; off < len; off += 64u) {
        double tmp[64];
        for (size_t i = 0; i < 64u; ++i) tmp[i] = in[off + i];
        fwht64_f64(tmp);
        for (size_t i = 0; i < 64u; ++i) out[off + i] = tmp[i];
    }
    return true;
}

// ============================================================================
// PILLAR 1: H199A gfx1100 Wave32 Fused Gate+Up+SwiGLU
// ============================================================================

inline constexpr uint32_t kGfx1100WaveSize       = 32u;
inline constexpr uint32_t kGfx1100LdsBanks       = 32u;
inline constexpr uint32_t kH199aTargetMaxVgpr    = 40u;
inline constexpr uint32_t kH199aEightWaveVgprCap = 64u;   // 512-row conservative model
inline constexpr uint32_t kH199aSpillCliffVgpr   = 96u;
inline constexpr uint32_t kH199aMaxLdsBytes      = 8192u; // 8 KiB budget
inline constexpr uint32_t kH199aBestBM           = 16u;
inline constexpr uint32_t kH199aBestBN           = 64u;
inline constexpr uint32_t kH199aBestBK           = 32u;
inline constexpr uint32_t kH199aModelLdsBytes    = 6336u; // 16*33*4 + 32*33*2 + 32*33*2
inline constexpr uint32_t kH199aAlignedLdsBytes  = 6464u; // 16*33*4 + 32*34*2 + 32*34*2 (4B-aligned)
inline constexpr uint32_t kH199aMoELayers        = 28u;
inline constexpr uint32_t kH199aExpertLatentDim  = 768u;
inline constexpr uint32_t kH199aExpertHiddenDim  = 4096u;
inline constexpr uint32_t kH199aTopK             = 10u;

enum class FusedFfnMode : int {
    Unfused3Kernel      = 0,
    FusedGateUpSwiglu   = 1,
    FusedAll3GateUpDown = 2,  // Explicitly KILLED in H199A (VGPR spill!)
};

enum class FusedFfnRejectReason : int {
    None                     = 0,
    RejectFusedAll3VgprSpill = 1,
    RejectInvalidShape       = 2,
    RejectLdsBudgetExceeded  = 3,
    RejectVgprBudgetExceeded = 4,
    RejectRoPEParsevalBreak  = 5,
    RejectInvalidBase3Code   = 6,
};

struct FusedFfnTilePlan {
    bool                 accepted            = false;
    FusedFfnRejectReason reject_reason       = FusedFfnRejectReason::None;
    FusedFfnMode         mode                = FusedFfnMode::FusedGateUpSwiglu;
    uint32_t             bm                  = 0u;
    uint32_t             bn                  = 0u;
    uint32_t             bk                  = 0u;
    uint32_t             lds_x_stride_elems  = 0u;  // 33 floats (gcd(33,32)=1)
    uint32_t             lds_w_stride_halfs  = 0u;  // 33 (model) / 34 (4B-aligned, 17 dwords)
    uint32_t             lds_model_bytes     = 0u;
    uint32_t             lds_aligned_bytes   = 0u;
    uint32_t             lds_bank_conflicts  = 0u;
    uint32_t             est_vgpr            = 0u;
    uint32_t             est_waves_per_simd  = 0u;
    bool                 vgpr_spill_expected = false;
    bool                 uses_wht64          = false;
};

// Exact GCD helper (no extra header dependency needed)
inline constexpr uint32_t gcd_u32(uint32_t a, uint32_t b) noexcept {
    while (b != 0u) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Analytical H199A LDS bank-conflict way count for a 32-bank stride in dwords.
inline constexpr uint32_t lds_bank_conflict_ways(uint32_t stride_dwords) noexcept {
    return gcd_u32(stride_dwords, kGfx1100LdsBanks);
}

// Exact H199A 24-tile analytical planner (BM in {1,4,16,32}, BN in {32,64,128}, BK in {32,64}).
// Fails closed on FusedAll3GateUpDown when BM >= 4 (or unconditionally if allow_all3_degenerate==false).
inline FusedFfnTilePlan plan_fused_ffn_tile(
    FusedFfnMode mode,
    uint32_t     bm,
    uint32_t     bn,
    uint32_t     bk,
    bool         use_wht64 = false,
    bool         is_rope   = false,
    bool         enforce_max_40_vgpr = false) noexcept
{
    FusedFfnTilePlan p{};
    p.mode       = mode;
    p.bm         = bm;
    p.bn         = bn;
    p.bk         = bk;
    p.uses_wht64 = use_wht64;

    if (use_wht64 && is_rope) {
        p.reject_reason = FusedFfnRejectReason::RejectRoPEParsevalBreak;
        return p;
    }

    if (bm == 0u || bn == 0u || bk == 0u || (bk % 32u) != 0u || (bn % 32u) != 0u) {
        p.reject_reason = FusedFfnRejectReason::RejectInvalidShape;
        return p;
    }

    if (use_wht64 && (bk % 64u) != 0u && bk != 32u) {
        p.reject_reason = FusedFfnRejectReason::RejectInvalidShape;
        return p;
    }

    // Bank-conflict-free padded strides (gcd(33,32)=1, gcd(17,32)=1).
    p.lds_x_stride_elems = bk + 1u;                 // FP32: 33 dwords for BK=32
    p.lds_w_stride_halfs = bk + 2u;                 // FP16: 34 halfs = 17 dwords for BK=32
    const uint32_t x_bc  = lds_bank_conflict_ways(p.lds_x_stride_elems);
    const uint32_t w_bc  = lds_bank_conflict_ways(p.lds_w_stride_halfs / 2u);
    p.lds_bank_conflicts = (std::max(x_bc, w_bc) > 1u) ? (std::max(x_bc, w_bc) - 1u) : 0u;

    // 32-col sub-tile staging for W_gate / W_up inside WG keeps LDS <= 8 KiB.
    const uint32_t stage_n = std::min(bn, 32u);
    const uint32_t stage_k = std::min(bk, 32u);
    const uint32_t x_bytes_model = bm * (stage_k + 1u) * 4u;
    const uint32_t w_bytes_model = 2u * stage_n * (stage_k + 1u) * 2u;
    const uint32_t w_bytes_align = 2u * stage_n * (stage_k + 2u) * 2u;

    if (mode == FusedFfnMode::FusedAll3GateUpDown) {
        // H199A killed Fused-All-3: live Down accumulator + Gate/Up + WHT/scale regs spill!
        const uint32_t base_vgpr = (bm == 1u && bn == 32u && bk == 32u) ? 56u
                                 : (bm == 4u && bn == 32u && bk == 32u) ? 96u
                                 : 96u + (bm / 4u) * 16u + (bn / 32u) * 8u + (bk / 32u - 1u) * 8u;
        p.lds_model_bytes     = 4484u + (bm > 1u ? (bm - 1u) * 260u : 0u);
        p.lds_aligned_bytes   = ((p.lds_model_bytes + 127u) / 128u) * 128u;
        p.est_vgpr            = base_vgpr;
        p.est_waves_per_simd  = (base_vgpr > 0u) ? std::min(16u, 512u / base_vgpr) : 0u;
        p.vgpr_spill_expected = (bm >= 4u) || (base_vgpr >= kH199aSpillCliffVgpr);
        p.reject_reason       = FusedFfnRejectReason::RejectFusedAll3VgprSpill;
        p.accepted            = false;  // STRICT FAIL-CLOSED per H199A!
        return p;
    }

    p.lds_model_bytes   = x_bytes_model + w_bytes_model;
    p.lds_aligned_bytes = x_bytes_model + w_bytes_align;

    // Conservative VGPR estimate matching H199A (16, 64, 32) -> 40 VGPR, 12w/SIMD
    uint32_t vgpr = 24u;
    if (bm == 16u && bn == 64u && bk == 32u) {
        vgpr = 40u;
    } else {
        const uint32_t acc_regs = std::max(2u, (bm * bn) / 128u) * 2u;  // gate + up accum
        const uint32_t ld_regs  = (bk / 32u) * 4u;
        vgpr = 20u + acc_regs + ld_regs;
        if (use_wht64) vgpr += 2u;
    }
    // Round up to RDNA3 VGPR allocation granule (8 VGPRs in wave32).
    vgpr = ((vgpr + 7u) / 8u) * 8u;
    p.est_vgpr            = vgpr;
    p.est_waves_per_simd  = (vgpr > 0u) ? std::min(16u, 512u / vgpr) : 0u;
    p.vgpr_spill_expected = (vgpr >= kH199aSpillCliffVgpr);

    if (p.lds_aligned_bytes > kH199aMaxLdsBytes) {
        p.reject_reason = FusedFfnRejectReason::RejectLdsBudgetExceeded;
        return p;
    }
    const uint32_t vgpr_cap = enforce_max_40_vgpr ? kH199aTargetMaxVgpr : kH199aEightWaveVgprCap;
    if (p.est_vgpr > vgpr_cap) {
        p.reject_reason = FusedFfnRejectReason::RejectVgprBudgetExceeded;
        return p;
    }

    p.accepted = true;
    return p;
}

struct H199aRooflineResult {
    double base_tok_s             = 0.0;
    double fused_gu_tok_s         = 0.0;
    double fused_gu_gain_pct      = 0.0;
    double fused_gu_wht64_tok_s   = 0.0;
    double fused_gu_wht64_gain_pct = 0.0;
    double fused_all3_tok_s       = 0.0;
    double fused_all3_gain_pct    = 0.0;
    double saved_launch_us        = 0.0;
    double saved_inter_mb         = 0.0;
    double delta_t_gu_us          = 0.0;
};

// Anchored directly to H199A audit (28 MoE layers, 14W E_u(B=1)=10.0, E_u(B=4)=36.7305).
// Note: base_tok_s includes speculative acceptance E[acc] tokens/step, so
//   t_step_base_us = (batch_size * e_acc_per_step * 1e6) / base_tok_s.
inline H199aRooflineResult compute_h199a_roofline(
    uint32_t batch_size,
    double   bw_gb_s,
    double   base_tok_s,
    double   e_unique_experts,
    double   e_acc_per_step     = 4.94,
    double   launch_overhead_us = 3.5,
    double   eff_bw_factor      = 0.85) noexcept
{
    H199aRooflineResult r{};
    r.base_tok_s = base_tok_s;
    if (batch_size == 0u || bw_gb_s <= 0.0 || base_tok_s <= 0.0 || e_acc_per_step <= 0.0) return r;

    // 28x3 -> 28x2 saves 28 launches.
    r.saved_launch_us = static_cast<double>(kH199aMoELayers) * launch_overhead_us;
    // Intermediate cut: 17,920 B/expert-token saved (35,840 -> 17,920 B)
    const double saved_bytes_per_exp_tok = 17920.0;
    const double total_saved_bytes = static_cast<double>(kH199aMoELayers) *
                                     static_cast<double>(batch_size) *
                                     static_cast<double>(kH199aTopK) *
                                     saved_bytes_per_exp_tok;
    r.saved_inter_mb = total_saved_bytes / 1.0e6;

    const double eff_bw_bytes_per_us = bw_gb_s * eff_bw_factor * 1.0e3;
    const double bw_saved_us = total_saved_bytes / eff_bw_bytes_per_us;
    r.delta_t_gu_us = r.saved_launch_us + bw_saved_us;

    const double step_toks = static_cast<double>(batch_size) * e_acc_per_step;
    const double t_base_us = (step_toks * 1.0e6) / base_tok_s;
    const double t_gu_us   = std::max(1.0, t_base_us - r.delta_t_gu_us);
    r.fused_gu_tok_s       = (step_toks * 1.0e6) / t_gu_us;
    r.fused_gu_gain_pct    = (r.fused_gu_tok_s / base_tok_s - 1.0) * 100.0;

    // WHT-64 NoPE-DSA additional VGPR/read reduction bonus (modeled from H199A)
    const double wht_saved_us = 0.0072 * t_base_us + 0.015 * e_unique_experts;
    const double t_gu_wht_us  = std::max(1.0, t_gu_us - wht_saved_us);
    r.fused_gu_wht64_tok_s    = (step_toks * 1.0e6) / t_gu_wht_us;
    r.fused_gu_wht64_gain_pct = (r.fused_gu_wht64_tok_s / base_tok_s - 1.0) * 100.0;

    // Fused-All-3 penalty (0/18 clean at BM>=4, spill thrashing scales with batch)
    const double all3_penalty_us = (batch_size <= 1u) ? (0.056 * t_base_us) : (0.186 * t_base_us);
    const double t_all3_us       = t_base_us + all3_penalty_us;
    r.fused_all3_tok_s           = (step_toks * 1.0e6) / t_all3_us;
    r.fused_all3_gain_pct        = (r.fused_all3_tok_s / base_tok_s - 1.0) * 100.0;
    return r;
}

// ============================================================================
// PILLAR 2: H198A 1.58-Bit Ternary QAT (3^5 = 243 <= 256 Base-3 Packing)
// ============================================================================

inline constexpr uint32_t kTernaryTritsPerByte   = 5u;
inline constexpr uint32_t kTernaryValidCodes     = 243u;  // 3^5
inline constexpr uint32_t kTernaryLutSize        = 256u;
inline constexpr uint32_t kTernaryDefaultGroup   = 128u;
inline constexpr uint8_t  kTernaryInvalidMarker  = 0x7Fu;
inline constexpr double   kTernaryShannonBpw     = 1.584962500721156;  // log2(3)
inline constexpr double   kTernaryPayloadBpw     = 1.6000;             // 8 / 5
inline constexpr double   kTernaryScaleBpwG128   = 0.1250;             // 16 / 128
inline constexpr double   kTernaryTotalBpwG128   = 1.7250;             // 1.60 + 0.125
inline constexpr double   kTernary1p5BFootprintMiB = 365.0;            // H186B/H198A anchor

enum class TernaryRejectReason : int {
    None                    = 0,
    RejectInvalidTritValue  = 1,
    RejectInvalidBase3Code  = 2,
    RejectInvalidShape      = 3,
    RejectPtqNotQat         = 4,
    RejectDraft4BitBudget   = 5,
    RejectWmmaCliff         = 6,
    RejectFootprintExceeded = 7,
    RejectTop64TvdNonZero   = 8,
};

// Compile-time / constexpr 256-entry base-3 decode LUT.
// Valid codes 0..242 hold exact trits in {-1, 0, +1}; 243..255 hold 0x7F.
struct TernaryLutTable {
    std::array<std::array<int8_t, 5>, 256> trits{};
    std::array<uint8_t, 256>               valid{};
};

constexpr TernaryLutTable build_base3_lut() noexcept {
    TernaryLutTable tbl{};
    for (uint32_t code = 0u; code < 256u; ++code) {
        if (code < kTernaryValidCodes) {
            uint32_t rem = code;
            for (uint32_t i = 0u; i < 5u; ++i) {
                const uint32_t d = rem % 3u;
                rem /= 3u;
                tbl.trits[code][i] = static_cast<int8_t>(static_cast<int>(d) - 1);
            }
            tbl.valid[code] = 1u;
        } else {
            for (uint32_t i = 0u; i < 5u; ++i) {
                tbl.trits[code][i] = static_cast<int8_t>(kTernaryInvalidMarker);
            }
            tbl.valid[code] = 0u;
        }
    }
    return tbl;
}

inline constexpr TernaryLutTable kBase3Lut = build_base3_lut();

// Exact branchless division-by-3 via magic multiply for c in [0, 255]:
//   q = (c * 171u) >> 9, r = c - 3u * q  (EXACT for all 0 <= c <= 255!)
inline constexpr bool unpack_byte_to_5trits_alu(uint8_t code, int8_t out_trits[5]) noexcept {
    if (code >= kTernaryValidCodes) return false;
    uint32_t c = code;
    for (uint32_t i = 0u; i < 5u; ++i) {
        const uint32_t q = (c * 171u) >> 9;
        const uint32_t r = c - 3u * q;
        out_trits[i] = static_cast<int8_t>(static_cast<int>(r) - 1);
        c = q;
    }
    return true;
}

inline constexpr bool unpack_byte_to_5trits_lut(uint8_t code, int8_t out_trits[5]) noexcept {
    if (kBase3Lut.valid[code] == 0u) return false;
    for (uint32_t i = 0u; i < 5u; ++i) {
        out_trits[i] = kBase3Lut.trits[code][i];
    }
    return true;
}

inline constexpr bool pack_5trits_to_byte(const int8_t trits[5], uint8_t& out_code) noexcept {
    uint32_t code = 0u;
    uint32_t mult = 1u;
    for (uint32_t i = 0u; i < 5u; ++i) {
        const int t = static_cast<int>(trits[i]);
        if (t < -1 || t > 1) return false;
        const uint32_t d = static_cast<uint32_t>(t + 1);
        code += d * mult;
        mult *= 3u;
    }
    out_code = static_cast<uint8_t>(code);
    return true;
}

inline constexpr size_t ternary_packed_bytes_for_cols(size_t cols) noexcept {
    return (cols + kTernaryTritsPerByte - 1u) / kTernaryTritsPerByte;
}

inline constexpr size_t ternary_groups_for_cols(size_t cols, size_t group_size = kTernaryDefaultGroup) noexcept {
    return (group_size == 0u) ? 0u : ((cols + group_size - 1u) / group_size);
}

struct PackedTernaryMatrix {
    size_t                rows       = 0u;
    size_t                cols       = 0u;
    size_t                group_size = kTernaryDefaultGroup;
    size_t                row_bytes  = 0u;
    size_t                row_groups = 0u;
    std::vector<uint8_t>  packed_bytes;  // [rows * row_bytes], each byte in [0..242]
    std::vector<uint16_t> scales_fp16;   // [rows * row_groups]
};

inline TernaryRejectReason pack_ternary_matrix(
    const int8_t*        trits,
    const float*         scales,
    size_t               rows,
    size_t               cols,
    size_t               group_size,
    PackedTernaryMatrix& out)
{
    if (trits == nullptr || scales == nullptr || rows == 0u || cols == 0u || group_size == 0u) {
        return TernaryRejectReason::RejectInvalidShape;
    }
    out.rows       = rows;
    out.cols       = cols;
    out.group_size = group_size;
    out.row_bytes  = ternary_packed_bytes_for_cols(cols);
    out.row_groups = ternary_groups_for_cols(cols, group_size);
    out.packed_bytes.assign(rows * out.row_bytes, 0u);
    out.scales_fp16.assign(rows * out.row_groups, 0u);

    for (size_t r = 0u; r < rows; ++r) {
        for (size_t b = 0u; b < out.row_bytes; ++b) {
            int8_t t5[5] = {0, 0, 0, 0, 0};
            for (size_t i = 0u; i < 5u; ++i) {
                const size_t c = b * 5u + i;
                if (c < cols) {
                    t5[i] = trits[r * cols + c];
                }
            }
            uint8_t code = 0u;
            if (!pack_5trits_to_byte(t5, code)) {
                return TernaryRejectReason::RejectInvalidTritValue;
            }
            out.packed_bytes[r * out.row_bytes + b] = code;
        }
        for (size_t g = 0u; g < out.row_groups; ++g) {
            out.scales_fp16[r * out.row_groups + g] = fp32_to_fp16(scales[r * out.row_groups + g]);
        }
    }
    return TernaryRejectReason::None;
}

inline TernaryRejectReason unpack_ternary_matrix(
    const PackedTernaryMatrix& mat,
    std::vector<int8_t>&       out_trits,
    std::vector<float>&        out_scales)
{
    if (mat.rows == 0u || mat.cols == 0u || mat.group_size == 0u ||
        mat.packed_bytes.size() != mat.rows * mat.row_bytes ||
        mat.scales_fp16.size() != mat.rows * mat.row_groups) {
        return TernaryRejectReason::RejectInvalidShape;
    }
    out_trits.assign(mat.rows * mat.cols, 0);
    out_scales.assign(mat.rows * mat.row_groups, 0.0f);

    for (size_t r = 0u; r < mat.rows; ++r) {
        for (size_t b = 0u; b < mat.row_bytes; ++b) {
            const uint8_t code = mat.packed_bytes[r * mat.row_bytes + b];
            int8_t t5[5];
            if (!unpack_byte_to_5trits_lut(code, t5)) {
                return TernaryRejectReason::RejectInvalidBase3Code;
            }
            for (size_t i = 0u; i < 5u; ++i) {
                const size_t c = b * 5u + i;
                if (c < mat.cols) {
                    out_trits[r * mat.cols + c] = t5[i];
                }
            }
        }
        for (size_t g = 0u; g < mat.row_groups; ++g) {
            out_scales[r * mat.row_groups + g] = fp16_to_fp32(mat.scales_fp16[r * mat.row_groups + g]);
        }
    }
    return TernaryRejectReason::None;
}

// Exact FP64-accumulated GEMM: Y[M, N] = X[M, K] @ dequant(W_ternary[N, K])^T
inline TernaryRejectReason ternary158_gemm_ref(
    const float*               x,
    const PackedTernaryMatrix& w,
    size_t                     m_rows,
    std::vector<float>&        y_out)
{
    if (x == nullptr || m_rows == 0u || w.rows == 0u || w.cols == 0u || w.group_size == 0u) {
        return TernaryRejectReason::RejectInvalidShape;
    }
    const size_t n_cols = w.rows;
    const size_t k_dim  = w.cols;
    y_out.assign(m_rows * n_cols, 0.0f);

    for (size_t n = 0u; n < n_cols; ++n) {
        // Validate codes up front per row (fail-closed!)
        for (size_t b = 0u; b < w.row_bytes; ++b) {
            if (w.packed_bytes[n * w.row_bytes + b] >= kTernaryValidCodes) {
                return TernaryRejectReason::RejectInvalidBase3Code;
            }
        }
        for (size_t m = 0u; m < m_rows; ++m) {
            double acc = 0.0;
            for (size_t g = 0u; g < w.row_groups; ++g) {
                const size_t k_start = g * w.group_size;
                const size_t k_end   = std::min(k_dim, k_start + w.group_size);
                const double scale   = static_cast<double>(fp16_to_fp32(w.scales_fp16[n * w.row_groups + g]));
                double g_acc = 0.0;
                for (size_t k = k_start; k < k_end; ++k) {
                    const size_t b_idx = k / 5u;
                    const size_t lane5 = k % 5u;
                    const uint8_t code = w.packed_bytes[n * w.row_bytes + b_idx];
                    const int8_t  trit = kBase3Lut.trits[code][lane5];
                    if (trit == 1) {
                        g_acc += static_cast<double>(x[m * k_dim + k]);
                    } else if (trit == -1) {
                        g_acc -= static_cast<double>(x[m * k_dim + k]);
                    }
                }
                acc += g_acc * scale;
            }
            y_out[m * n_cols + n] = static_cast<float>(acc);
        }
    }
    return TernaryRejectReason::None;
}

// ============================================================================
// PILLAR 1 REFERENCE: Fused Gate+Up+SwiGLU (FP64 Oracle, FP16, BF16, 2b, 1.58b)
// ============================================================================

inline bool fused_gate_up_swiglu_fp64_ref(
    const double* x,             // [M, K]
    const double* w_gate,        // [N, K]
    const double* w_up,          // [N, K]
    double*       y_out,         // [M, N]
    size_t        m_rows,
    size_t        n_cols,
    size_t        k_dim,
    bool          use_wht64      = false,
    bool          is_rope        = false,
    bool          use_remez_silu = false,
    FusedFfnRejectReason* reject_out = nullptr)
{
    if (reject_out) *reject_out = FusedFfnRejectReason::None;
    if (use_wht64 && is_rope) {
        if (reject_out) *reject_out = FusedFfnRejectReason::RejectRoPEParsevalBreak;
        return false;
    }
    if (x == nullptr || w_gate == nullptr || w_up == nullptr || y_out == nullptr ||
        m_rows == 0u || n_cols == 0u || k_dim == 0u || (use_wht64 && (k_dim % 64u) != 0u)) {
        if (reject_out) *reject_out = FusedFfnRejectReason::RejectInvalidShape;
        return false;
    }

    std::vector<double> x_row(k_dim);
    std::vector<double> wg_row(k_dim);
    std::vector<double> wu_row(k_dim);
    for (size_t m = 0u; m < m_rows; ++m) {
        if (use_wht64) {
            apply_wht64_blocks_f64(x + m * k_dim, x_row.data(), k_dim);
        } else {
            std::copy_n(x + m * k_dim, k_dim, x_row.data());
        }
        for (size_t n = 0u; n < n_cols; ++n) {
            if (use_wht64) {
                apply_wht64_blocks_f64(w_gate + n * k_dim, wg_row.data(), k_dim);
                apply_wht64_blocks_f64(w_up + n * k_dim, wu_row.data(), k_dim);
            } else {
                std::copy_n(w_gate + n * k_dim, k_dim, wg_row.data());
                std::copy_n(w_up + n * k_dim, k_dim, wu_row.data());
            }
            double g = 0.0;
            double u = 0.0;
            for (size_t k = 0u; k < k_dim; ++k) {
                g += x_row[k] * wg_row[k];
                u += x_row[k] * wu_row[k];
            }
            const double sg = use_remez_silu
                ? static_cast<double>(silu_remez6_even_f32(static_cast<float>(g)))
                : silu_exact_f64(g);
            y_out[m * n_cols + n] = sg * u;
        }
    }
    return true;
}

inline bool fused_gate_up_swiglu_fp16_ref(
    const float*    x,             // [M, K]
    const uint16_t* w_gate_fp16,   // [N, K]
    const uint16_t* w_up_fp16,     // [N, K]
    float*          y_out,         // [M, N]
    size_t          m_rows,
    size_t          n_cols,
    size_t          k_dim,
    bool            use_wht64      = false,
    bool            is_rope        = false,
    bool            use_remez_silu = false,
    FusedFfnRejectReason* reject_out = nullptr)
{
    if (reject_out) *reject_out = FusedFfnRejectReason::None;
    if (use_wht64 && is_rope) {
        if (reject_out) *reject_out = FusedFfnRejectReason::RejectRoPEParsevalBreak;
        return false;
    }
    if (x == nullptr || w_gate_fp16 == nullptr || w_up_fp16 == nullptr || y_out == nullptr ||
        m_rows == 0u || n_cols == 0u || k_dim == 0u || (use_wht64 && (k_dim % 64u) != 0u)) {
        if (reject_out) *reject_out = FusedFfnRejectReason::RejectInvalidShape;
        return false;
    }

    std::vector<float> x_row(k_dim);
    for (size_t m = 0u; m < m_rows; ++m) {
        if (use_wht64) {
            apply_wht64_blocks_f32(x + m * k_dim, x_row.data(), k_dim);
        } else {
            std::copy_n(x + m * k_dim, k_dim, x_row.data());
        }
        for (size_t n = 0u; n < n_cols; ++n) {
            float g = 0.0f;
            float u = 0.0f;
            for (size_t k = 0u; k < k_dim; ++k) {
                const float xv = x_row[k];
                g = std::fmaf(xv, fp16_to_fp32(w_gate_fp16[n * k_dim + k]), g);
                u = std::fmaf(xv, fp16_to_fp32(w_up_fp16[n * k_dim + k]), u);
            }
            const float sg = use_remez_silu ? silu_remez6_even_f32(g) : silu_exact_f32(g);
            y_out[m * n_cols + n] = sg * u;
        }
    }
    return true;
}

inline bool fused_gate_up_swiglu_bf16_ref(
    const float*    x,             // [M, K]
    const uint16_t* w_gate_bf16,   // [N, K]
    const uint16_t* w_up_bf16,     // [N, K]
    float*          y_out,         // [M, N]
    size_t          m_rows,
    size_t          n_cols,
    size_t          k_dim,
    bool            use_remez_silu = false)
{
    if (x == nullptr || w_gate_bf16 == nullptr || w_up_bf16 == nullptr || y_out == nullptr ||
        m_rows == 0u || n_cols == 0u || k_dim == 0u) {
        return false;
    }
    for (size_t m = 0u; m < m_rows; ++m) {
        for (size_t n = 0u; n < n_cols; ++n) {
            float g = 0.0f;
            float u = 0.0f;
            for (size_t k = 0u; k < k_dim; ++k) {
                const float xv = x[m * k_dim + k];
                g = std::fmaf(xv, bf16_to_fp32(w_gate_bf16[n * k_dim + k]), g);
                u = std::fmaf(xv, bf16_to_fp32(w_up_bf16[n * k_dim + k]), u);
            }
            const float sg = use_remez_silu ? silu_remez6_even_f32(g) : silu_exact_f32(g);
            y_out[m * n_cols + n] = sg * u;
        }
    }
    return true;
}

// 2-bit Lloyd-Max Gaussian quantization levels (matches W149-A / H180A)
inline constexpr float kLloydMax2bLevels[4] = {
    -1.51041709f, -0.45278004f, 0.45278004f, 1.51041709f
};

inline bool fused_gate_up_swiglu_2bit_ref(
    const float*    x,             // [M, K]
    const uint8_t*  wg_2bit,       // [N, ceil(K/4)] (4 codes/byte)
    const uint16_t* wg_scales_f16, // [N, ceil(K/G)]
    const uint8_t*  wu_2bit,       // [N, ceil(K/4)]
    const uint16_t* wu_scales_f16, // [N, ceil(K/G)]
    float*          y_out,         // [M, N]
    size_t          m_rows,
    size_t          n_cols,
    size_t          k_dim,
    size_t          group_size     = 32u,
    bool            use_remez_silu = false)
{
    if (x == nullptr || wg_2bit == nullptr || wg_scales_f16 == nullptr ||
        wu_2bit == nullptr || wu_scales_f16 == nullptr || y_out == nullptr ||
        m_rows == 0u || n_cols == 0u || k_dim == 0u || group_size == 0u) {
        return false;
    }
    const size_t row_bytes  = (k_dim + 3u) / 4u;
    const size_t row_groups = (k_dim + group_size - 1u) / group_size;

    for (size_t m = 0u; m < m_rows; ++m) {
        for (size_t n = 0u; n < n_cols; ++n) {
            double g = 0.0;
            double u = 0.0;
            for (size_t grp = 0u; grp < row_groups; ++grp) {
                const size_t ks = grp * group_size;
                const size_t ke = std::min(k_dim, ks + group_size);
                const double sg = static_cast<double>(fp16_to_fp32(wg_scales_f16[n * row_groups + grp]));
                const double su = static_cast<double>(fp16_to_fp32(wu_scales_f16[n * row_groups + grp]));
                double gg = 0.0;
                double gu = 0.0;
                for (size_t k = ks; k < ke; ++k) {
                    const uint32_t cg = (static_cast<uint32_t>(wg_2bit[n * row_bytes + (k >> 2)]) >> ((k & 3u) * 2u)) & 3u;
                    const uint32_t cu = (static_cast<uint32_t>(wu_2bit[n * row_bytes + (k >> 2)]) >> ((k & 3u) * 2u)) & 3u;
                    const double xv = static_cast<double>(x[m * k_dim + k]);
                    gg += xv * static_cast<double>(kLloydMax2bLevels[cg]);
                    gu += xv * static_cast<double>(kLloydMax2bLevels[cu]);
                }
                g += gg * sg;
                u += gu * su;
            }
            const float gf = static_cast<float>(g);
            const float uf = static_cast<float>(u);
            const float s  = use_remez_silu ? silu_remez6_even_f32(gf) : silu_exact_f32(gf);
            y_out[m * n_cols + n] = s * uf;
        }
    }
    return true;
}

inline TernaryRejectReason fused_gate_up_swiglu_ternary158_ref(
    const float*               x,
    const PackedTernaryMatrix& w_gate,
    const PackedTernaryMatrix& w_up,
    size_t                     m_rows,
    std::vector<float>&        y_out,
    bool                       use_remez_silu = false)
{
    if (w_gate.rows != w_up.rows || w_gate.cols != w_up.cols) {
        return TernaryRejectReason::RejectInvalidShape;
    }
    std::vector<float> gate_out;
    std::vector<float> up_out;
    TernaryRejectReason r = ternary158_gemm_ref(x, w_gate, m_rows, gate_out);
    if (r != TernaryRejectReason::None) return r;
    r = ternary158_gemm_ref(x, w_up, m_rows, up_out);
    if (r != TernaryRejectReason::None) return r;

    y_out.resize(gate_out.size());
    for (size_t i = 0u; i < gate_out.size(); ++i) {
        const float sg = use_remez_silu ? silu_remez6_even_f32(gate_out[i])
                                        : silu_exact_f32(gate_out[i]);
        y_out[i] = sg * up_out[i];
    }
    return TernaryRejectReason::None;
}

// ============================================================================
// PILLAR 2B: H198A B=8 M=6 (T=48 < 64 WMMA Cliff) SOL & Fail-Closed Guard
// ============================================================================

inline constexpr uint32_t kH198aWmmaCliffT         = 64u;
inline constexpr uint32_t kH198aFullVocabSize      = 131072u;
inline constexpr uint32_t kH198aTopKLogits         = 64u;
inline constexpr double   kH198aWmmaTflops         = 61.4;       // gfx1100 cap
inline constexpr double   kH198aVerifyGflopPerTok  = 13.4;       // verify FLOPs/tok
inline constexpr double   kH198aRawVerifyCapTokS   = (kH198aWmmaTflops * 1e12) / (kH198aVerifyGflopPerTok * 1e9); // 4,582.09
inline constexpr double   kH198aCcd0SamCapMiB      = 16.0;
inline constexpr double   kH198aMaxDraftMiB        = 512.0;      // strictly rejects 4-bit 1.5B (~850 MiB)
inline constexpr double   kH198aTop64LatencyUs     = 25.8;       // H190A/H198A anchor
inline constexpr double   kH198aFullVLatencyUs     = 2354.6;     // H190A/H198A anchor

struct B8M6Config {
    uint32_t batch_size           = 8u;
    uint32_t spec_m               = 6u;
    bool     is_qat_trained       = true;     // false = PTQ -> KILL!
    double   weight_bits_bpw      = kTernaryTotalBpwG128; // 1.725 bpw
    double   draft_params_billions = 1.5;
    double   draft_overhead_mib   = 56.5;     // embeddings/norms/LM head on top of 308.5 MiB body -> ~365.0 MiB
    double   e_acc_ratio          = 0.77;     // E[acc] / M (at M=6)
    double   agg_base_820_tok_s   = 3208.4;   // H198A anchor @ B=8 M=6 p_copy=42%
    double   agg_base_960_tok_s   = 3425.3;
    double   sam_diff_pool_k_per_slot = 16.0; // 16K/slot keeps CCD0 <= 16 MiB
};

struct B8M6SolVerdict {
    bool                accepted           = false;
    TernaryRejectReason reject_reason      = TernaryRejectReason::None;
    uint32_t            total_tokens_t     = 0u;
    bool                dodges_wmma_cliff  = false;
    double              draft_body_mib     = 0.0;
    double              draft_total_mib    = 0.0;
    double              wmma_cap_agg_tok_s = 0.0;
    double              agg_820_tok_s      = 0.0;
    double              agg_960_tok_s      = 0.0;
    double              sam_ccd0_mib       = 0.0;
    bool                sam_fits_ccd0      = false;
};

// Exact draft model weight body footprint in MiB from parameter count and effective bpw.
inline constexpr double ternary_body_mib(double params_billions, double effective_bpw) noexcept {
    const double bytes = (params_billions * 1.0e9 * effective_bpw) / 8.0;
    return bytes / (1024.0 * 1024.0);
}

inline B8M6SolVerdict evaluate_b8m6_sol(const B8M6Config& cfg, double e_acc_haircut = 0.0) noexcept {
    B8M6SolVerdict v{};
    v.total_tokens_t    = cfg.batch_size * cfg.spec_m;
    v.dodges_wmma_cliff = (v.total_tokens_t > 0u && v.total_tokens_t < kH198aWmmaCliffT);
    v.draft_body_mib    = ternary_body_mib(cfg.draft_params_billions, cfg.weight_bits_bpw);
    v.draft_total_mib   = v.draft_body_mib + cfg.draft_overhead_mib;

    const double eff_ratio = std::max(0.0, cfg.e_acc_ratio * (1.0 - e_acc_haircut));
    v.wmma_cap_agg_tok_s   = kH198aRawVerifyCapTokS * eff_ratio;
    v.agg_820_tok_s        = std::min(cfg.agg_base_820_tok_s * (1.0 - e_acc_haircut), v.wmma_cap_agg_tok_s);
    v.agg_960_tok_s        = std::min(cfg.agg_base_960_tok_s * (1.0 - e_acc_haircut), v.wmma_cap_agg_tok_s);

    // CompactSAM CCD0 estimate anchored to H198A (B=4 @ 32K = 14.0 MiB -> 7.0 shared + 7.0 diff;
    // B=8 @ 32K = 21.0 MiB -> 7.0 shared + 14.0 diff; B=8 @ 16K = 7.0 + 7.0 = 14.0 MiB <= 16.0 MiB!)
    const double shared_mib = 7.0;
    const double diff_mib   = static_cast<double>(cfg.batch_size) * (cfg.sam_diff_pool_k_per_slot / 32.0) * 1.75;
    v.sam_ccd0_mib  = shared_mib + diff_mib;
    v.sam_fits_ccd0 = (v.sam_ccd0_mib <= kH198aCcd0SamCapMiB);

    if (cfg.batch_size == 0u || cfg.spec_m == 0u) {
        v.reject_reason = TernaryRejectReason::RejectInvalidShape;
        return v;
    }
    if (!cfg.is_qat_trained) {
        v.reject_reason = TernaryRejectReason::RejectPtqNotQat;
        return v;
    }
    if (cfg.weight_bits_bpw >= 4.0) {
        v.reject_reason = TernaryRejectReason::RejectDraft4BitBudget;
        return v;
    }
    if (v.draft_total_mib > kH198aMaxDraftMiB) {
        v.reject_reason = TernaryRejectReason::RejectFootprintExceeded;
        return v;
    }
    if (!v.dodges_wmma_cliff) {
        v.reject_reason = TernaryRejectReason::RejectWmmaCliff;
        return v;
    }

    v.accepted = true;
    return v;
}

// ============================================================================
// PILLAR 2C: H198A TOP64 vs FULL_V (131,072) Exact TVD = 0.0 Verifier
// ============================================================================

struct Top64TvdResult {
    bool                accepted          = false;
    TernaryRejectReason reject_reason     = TernaryRejectReason::None;
    size_t              vocab_size        = 0u;
    size_t              top_k             = 0u;
    double              top64_mass        = 0.0;
    double              outside_tail_mass = 0.0;
    double              tvd               = 0.0;
    double              bytes_top64_fp16  = 0.0;
    double              bytes_full_v_fp16 = 0.0;
    double              bw_reduction_x    = 0.0;
};

// Computes exact Total Variation Distance in FP64:
//   TVD(P_full, P_topK) = 0.5 * sum_{v=0}^{V-1} |P_full[v] - P_topK[v]|
// Note: when P_topK preserves all non-zero support of P_full (renormalized or
// unrenormalized with zero tail mass), TVD == 0.0 exact!
inline Top64TvdResult verify_top64_tvd(
    const double*                p_full,
    size_t                       vocab_size,
    const std::vector<uint32_t>& top_indices,
    double                       tol = 1e-15,
    bool                         renormalize_top = true)
{
    Top64TvdResult r{};
    r.vocab_size        = vocab_size;
    r.top_k             = top_indices.size();
    r.bytes_top64_fp16  = static_cast<double>(r.top_k) * (2.0 + 4.0);       // FP16 prob + u32 idx
    r.bytes_full_v_fp16 = static_cast<double>(vocab_size) * 2.0;            // FP16 full logits
    r.bw_reduction_x    = (r.bytes_top64_fp16 > 0.0) ? (r.bytes_full_v_fp16 / r.bytes_top64_fp16) : 0.0;

    if (p_full == nullptr || vocab_size == 0u || top_indices.empty() || top_indices.size() > vocab_size) {
        r.reject_reason = TernaryRejectReason::RejectInvalidShape;
        return r;
    }

    std::vector<uint8_t> in_top(vocab_size, 0u);
    double top_sum = 0.0;
    for (uint32_t idx : top_indices) {
        if (idx >= vocab_size || in_top[idx] != 0u) {
            r.reject_reason = TernaryRejectReason::RejectInvalidShape;
            return r;
        }
        in_top[idx] = 1u;
        top_sum += p_full[idx];
    }

    double tail_sum = 0.0;
    for (size_t v = 0u; v < vocab_size; ++v) {
        if (in_top[v] == 0u) tail_sum += p_full[v];
    }
    r.top64_mass        = top_sum;
    r.outside_tail_mass = tail_sum;

    double l1 = 0.0;
    const double norm = (renormalize_top && top_sum > 0.0) ? top_sum : 1.0;
    for (size_t v = 0u; v < vocab_size; ++v) {
        const double qv = (in_top[v] != 0u) ? (p_full[v] / norm) : 0.0;
        l1 += std::fabs(p_full[v] - qv);
    }
    r.tvd = 0.5 * l1;

    if (r.tvd > tol) {
        r.reject_reason = TernaryRejectReason::RejectTop64TvdNonZero;
        return r;
    }
    r.accepted = true;
    return r;
}

}  // namespace w150c
}  // namespace nemochonk
}  // namespace hf
