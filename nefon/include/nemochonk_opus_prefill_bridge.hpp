#pragma once

// nemochonk_opus_prefill_bridge.hpp
// Opus 5.6 (Paket #8 Grand Unified Report) Cross-Subsystem Bridge.
// Header-only C++20, stdlib + env_compat.hpp, hipcc-safe, zero heap allocations
// in hot decode paths.
//
// Components:
//   1) W2OverflowSafeRescaler     (Top-12 #2 / Section 9.2, Lean P6_relu2_rescale_exact &
//                                  P6_w2_shift6_safe: exact 2^-3 / 2^6 power-of-2 transform)
//   2) PerExpertKktBitAllocator   (Section 5.4 / 7.3, Lean P4_exchange_step: discrete KKT
//                                  marginal-slope allocator over 28 x E experts, freeing
//                                  ~4.6-4.7 GiB on Core-v6 and fitting Core-v7 512E <= 22.5 GiB)
//   3) IndexSpeculationController (Section 5.6, Lean P2_cascade_law_exact: draft K_spec tokens
//                                  using 1M VRAM tail = 0.56 GiB, verify K_spec+1 in ONE exact
//                                  8M DRAM/AVX-512 sweep -> 52-72 tok/s @ 8M, KL = 0 exact)
//   4) OpusPrefillPathSelector    (Section 4.1-4.7: runtime dispatch selector between
//                                  1-Pass EXL3, K1 Fused MoE WMMA, K2 INT4-WMMA DSA Scan,
//                                  K3 Fused Res+RMSNorm+WHT128, and 2-Pass Coarse-to-Fine)

#include "env_compat.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>

namespace hf::nemochonk::opus_bridge {

// ============================================================================
// Portable IEEE-754 binary16 software conversion (UB-free, hipcc-safe)
// ============================================================================
inline uint16_t f32_to_fp16_bits(float value) noexcept {
    const uint32_t f = std::bit_cast<uint32_t>(value);
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    const uint32_t exp = (f >> 23) & 0xFFu;
    const uint32_t mant = f & 0x7FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN (preserve quiet NaN payload if any).
        return (mant == 0u) ? static_cast<uint16_t>(sign | 0x7C00u)
                            : static_cast<uint16_t>(sign | 0x7E00u);
    }

    const int32_t unb_exp = static_cast<int32_t>(exp) - 127;
    if (unb_exp > 15) {
        // Overflow -> signed infinity (matches IEEE-754 round-to-nearest-even).
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (unb_exp < -24) {
        // Underflow to signed zero.
        return sign;
    }
    if (unb_exp < -14) {
        // Subnormal FP16.
        const uint32_t full_mant = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - unb_exp + 13);
        const uint32_t sub = full_mant >> shift;
        const uint32_t rem = full_mant & ((uint32_t{1} << shift) - 1u);
        const uint32_t half = uint32_t{1} << (shift - 1u);
        const bool round_up = (rem > half) || (rem == half && (sub & 1u) != 0u);
        return static_cast<uint16_t>(sign | (sub + (round_up ? 1u : 0u)));
    }

    // Normal FP16 with round-to-nearest-even.
    const uint32_t h_exp = static_cast<uint32_t>(unb_exp + 15) << 10;
    const uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    const bool round_up = (rem > 0x1000u) || (rem == 0x1000u && (h_mant & 1u) != 0u);
    const uint32_t combined = (h_exp | h_mant) + (round_up ? 1u : 0u);
    // Overflow into inf if rounding increments exponent to 31.
    return static_cast<uint16_t>(sign | (combined >= 0x7C00u ? 0x7C00u : combined));
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        // Subnormal -> normalize.
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
        return std::bit_cast<float>(sign | f_exp | (m << 13));
    }
    if (exp == 31u) {
        const uint32_t f_mant = (mant == 0u) ? 0u : 0x00400000u;
        return std::bit_cast<float>(sign | 0x7F800000u | f_mant);
    }
    const uint32_t f_exp = (exp + 112u) << 23;
    return std::bit_cast<float>(sign | f_exp | (mant << 13));
}

inline float round_to_fp16(float x) noexcept {
    return fp16_bits_to_f32(f32_to_fp16_bits(x));
}

// ============================================================================
// Component 1 (Opus 5.6 Top-12 #2 / Section 9.2): W2OverflowSafeRescaler
// ============================================================================
// Exact power-of-2 transform for MoE HH_HH GEMM (zero ULP mantissa drift):
//   svh(W1)       *= 2^-3   (0.125f)
//   clamped_relu2  : 16*tanh(x/16) -> 2*tanh(x/2)  (output in [0, 4], factor 2^-6)
//   svh(W2)       *= 2^+6   (64.0f)
// Prevents > 65504 FP16 overflow on W2 when activations saturate at 256.0:
//   unscaled worst-case |z| = 3.453125 * 64 * 256 * 64 = 3,620,864  (55x > 65504 -> inf/NaN)
//   rescaled worst-case |z| = 3,620,864 / 64           =    56,576  (< 65504 -> safe!)
class W2OverflowSafeRescaler {
public:
    // Exact EXL3 mul1 codebook bound: max_{s in [0, 1020]} |0.00676727294921875*(1024+s) - 10.3828125|
    static constexpr double kMaxCodebookAbsWeight = 3.453125;
    static constexpr double kFp16MaxFinite = 65504.0;
    static constexpr double kFp16MinNormal = 6.103515625e-5; // 2^-14

    static constexpr size_t kDefaultHiddenDim = 4096;
    static constexpr size_t kDefaultLatentDim = 768;

    static constexpr int kW1ShiftExp = -3;
    static constexpr int kW2ShiftExp = 6;
    static constexpr int kW2InputShiftExp = -6;

    static constexpr float kW1SvhFactor = 0.125f;         // 2^-3
    static constexpr float kW2SvhFactor = 64.0f;           // 2^+6
    static constexpr float kW2InputFactor = 0.015625f;     // 2^-6

    static constexpr float kOrigTanhScale = 16.0f;
    static constexpr float kSafeTanhScale = 2.0f;          // 16 * 2^-3
    static constexpr float kOrigRelu2Max = 256.0f;
    static constexpr float kSafeRelu2Max = 4.0f;           // 256 * 2^-6

    static constexpr double kWorstCaseW2UnscaledBound =
        kMaxCodebookAbsWeight * 64.0 * 256.0 * 64.0;       // 3,620,864.0
    static constexpr double kWorstCaseW2ScaledBound =
        kWorstCaseW2UnscaledBound / 64.0;                 //    56,576.0
    static constexpr double kMaxSafeUnscaledRmsH =
        kFp16MaxFinite / (kMaxCodebookAbsWeight * 64.0 * 64.0); // ~4.631

    // Exact power-of-2 exponent shift (0 ULP mantissa modification for normals).
    static float scale_pow2_f32(float x, int exp) noexcept {
        return std::ldexp(x, exp);
    }

    static float rescale_w1_svh(float svh_w1) noexcept {
        return scale_pow2_f32(svh_w1, kW1ShiftExp);
    }

    static float rescale_w2_svh(float svh_w2) noexcept {
        return scale_pow2_f32(svh_w2, kW2ShiftExp);
    }

    static float rescale_w2_input(float h) noexcept {
        return scale_pow2_f32(h, kW2InputShiftExp);
    }

    // Original clamped ReLU^2: (max(0, 16 * tanh(x / 16)))^2 in [0, 256].
    static float orig_clamped_relu2(float x) noexcept {
        if (std::isnan(x)) {
            return 0.0f;
        }
        const float t = kOrigTanhScale * std::tanh(x * (1.0f / kOrigTanhScale));
        const float r = (t > 0.0f) ? t : 0.0f;
        return r * r;
    }

    // Rescaled clamped ReLU^2 taking x_scaled = 2^-3 * x:
    // (max(0, 2 * tanh(x_scaled / 2)))^2 = 2^-6 * orig_clamped_relu2(x) in [0, 4].
    static float safe_clamped_relu2(float x_scaled) noexcept {
        if (std::isnan(x_scaled)) {
            return 0.0f;
        }
        const float t = kSafeTanhScale * std::tanh(x_scaled * (1.0f / kSafeTanhScale));
        const float r = (t > 0.0f) ? t : 0.0f;
        return r * r;
    }

    // Bulk transform (safe when out_svh_* aliases svh_*).
    static void transform_pair(const float* svh_w1,
                               const float* svh_w2,
                               float* out_svh_w1,
                               float* out_svh_w2,
                               size_t count) noexcept {
        if (!svh_w1 || !svh_w2 || !out_svh_w1 || !out_svh_w2) {
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            out_svh_w1[i] = rescale_w1_svh(svh_w1[i]);
            out_svh_w2[i] = rescale_w2_svh(svh_w2[i]);
        }
    }

    // Worst-case rotated W2 GEMM output bound before svh multiplication:
    //   |z| <= max_abs_w * sqrt(K) * max_activation * sqrt(K) * max_abs_suh
    // (Lean: P6_w2_shift6_safe; independent of context length L!).
    static double worst_case_w2_output_bound(double max_activation,
                                             size_t k_dim = kDefaultHiddenDim,
                                             double max_abs_w = kMaxCodebookAbsWeight,
                                             double max_abs_suh = 1.0) noexcept {
        if (!std::isfinite(max_activation) || max_activation < 0.0 ||
            !std::isfinite(max_abs_w) || max_abs_w < 0.0 ||
            !std::isfinite(max_abs_suh) || max_abs_suh < 0.0) {
            return std::numeric_limits<double>::infinity();
        }
        const double kd = static_cast<double>(k_dim);
        return max_abs_w * kd * max_activation * max_abs_suh;
    }

    static bool is_w2_fp16_safe(double max_activation,
                                size_t k_dim = kDefaultHiddenDim,
                                double max_abs_w = kMaxCodebookAbsWeight,
                                double max_abs_suh = 1.0) noexcept {
        return worst_case_w2_output_bound(max_activation, k_dim, max_abs_w, max_abs_suh) <
               kFp16MaxFinite;
    }

    // Smallest integer k >= 0 such that bound / 2^k < 65504.0 (returns 6 for W2 @ 256.0).
    static int compute_min_safe_shift_exp(double max_activation,
                                          size_t k_dim = kDefaultHiddenDim,
                                          double max_abs_w = kMaxCodebookAbsWeight,
                                          double max_abs_suh = 1.0) noexcept {
        const double bound =
            worst_case_w2_output_bound(max_activation, k_dim, max_abs_w, max_abs_suh);
        if (!std::isfinite(bound)) {
            return -1; // fail-closed invalid input
        }
        if (bound < kFp16MaxFinite) {
            return 0;
        }
        int k = 0;
        double scaled = bound;
        while (scaled >= kFp16MaxFinite && k < 64) {
            scaled *= 0.5;
            ++k;
        }
        return (scaled < kFp16MaxFinite) ? k : -1;
    }

    // Check FP16 bit-exactness of exact power-of-2 shift:
    //   fp16((2^k * h)) * 2^-k == fp16(h) for every normal result (>= 2^-14, <= 65504).
    static bool is_fp16_shift_bit_exact(float value, int shift_exp) noexcept {
        const uint16_t orig_bits = f32_to_fp16_bits(value);
        const float orig_h = fp16_bits_to_f32(orig_bits);
        const float shifted_h = round_to_fp16(scale_pow2_f32(orig_h, shift_exp));
        const float unshifted_h = round_to_fp16(scale_pow2_f32(shifted_h, -shift_exp));
        if (!std::isfinite(orig_h) || std::abs(orig_h) < kFp16MinNormal ||
            !std::isfinite(shifted_h) || std::abs(shifted_h) < kFp16MinNormal) {
            return true; // outside normal range (subnormal/overflow domain)
        }
        return f32_to_fp16_bits(unshifted_h) == orig_bits;
    }

    // Runtime opt-out flag via MEGASLOT_W2_SAFE_RESCALE / NEFON_W2_SAFE_RESCALE (default ON).
    static bool enabled_from_env() noexcept {
        const char* v = hf::env::get("NEFON_W2_SAFE_RESCALE");
        if (!v || v[0] == '\0') {
            return true;
        }
        return !(v[0] == '0' && v[1] == '\0');
    }
};

// ============================================================================
// Component 2 (Opus 5.6 Section 5.4 / 7.3): PerExpertKktBitAllocator
// ============================================================================
// Discrete KKT marginal-slope (Delta D / Delta Bytes) bit allocator over all
// 28 x E (E in {352, 512}) experts using the Viterbi-measured EXL3 mul1
// rate-distortion curve (strictly convex -> greedy is globally optimal up to
// at most one discrete rate step; Lean: P4_exchange_step).
class PerExpertKktBitAllocator {
public:
    static constexpr size_t kNumLayers = 28;
    static constexpr size_t kCoreV6ExpertsPerLayer = 352;
    static constexpr size_t kCoreV7ExpertsPerLayer = 512;
    static constexpr size_t kMaxTotalExperts = kNumLayers * kCoreV7ExpertsPerLayer; // 14,336
    static constexpr size_t kWeightsPerExpert = 2ULL * 768ULL * 4096ULL;            // 6,291,456 (6 Mi)
    static constexpr double kGiB = 1073741824.0;
    static constexpr double kMiB = 1048576.0;

    // Core-v6 / Core-v7 reference budgets from Opus 5.6 Section 5.4 & 7.3.
    static constexpr double kCoreV6BaselineBpw = 2.65;
    static constexpr double kCoreV6TotalModelGiB = 22.6;
    static constexpr double kCoreV7WeightBudgetGiB = 22.5;
    static constexpr double kCoreV7SavingsOffsetMiB = 53.0;
    static constexpr double kFull8MIndexGiB = 4.5; // 8 Mi * 576 B = 4.500 GiB exact

    // Measured EXL3 mul1 non-expert bytes = 22.6 GiB - 28 * 352 * 6Mi * 2.65 / 8 = 3.4703125 GiB.
    static constexpr double kCoreV6ExpertBaselineBytes =
        static_cast<double>(kNumLayers * kCoreV6ExpertsPerLayer) *
        static_cast<double>(kWeightsPerExpert) * (kCoreV6BaselineBpw / 8.0);
    static constexpr double kNonExpertBaselineBytes =
        kCoreV6TotalModelGiB * kGiB - kCoreV6ExpertBaselineBytes;

    // Primary 5-level rate menu specified for Core-v6/v7 quantization.
    static constexpr std::array<float, 5> kRates5 = {1.5f, 2.0f, 2.5f, 3.0f, 4.0f};
    // Full 7-level Opus 5.6 rate menu (allows 1.0 bpw cold floor and 3.5 bpw step).
    static constexpr std::array<float, 7> kRates7 = {1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f};

    enum class RateMenu : uint8_t {
        Levels5_1p5To4p0 = 0, // {1.5, 2.0, 2.5, 3.0, 4.0}
        Levels7_1p0To4p0 = 1, // {1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0}
    };

    // Viterbi-measured EXL3 mul1 distortion D(b) on N(0,1) (verify_packet8_grand_unified.py).
    static constexpr double distortion_at_bpw(double bpw) noexcept {
        struct Point {
            double b;
            double d;
        };
        constexpr std::array<Point, 8> kCurve = {{
            {0.0, 1.00000},
            {1.0, 0.28913},
            {1.5, 0.15033},
            {2.0, 0.07337},
            {2.5, 0.03854},
            {3.0, 0.01904},
            {3.5, 0.00987},
            {4.0, 0.00517},
        }};
        if (bpw <= kCurve.front().b) return kCurve.front().d;
        if (bpw >= kCurve.back().b) return kCurve.back().d;
        for (size_t i = 0; i + 1 < kCurve.size(); ++i) {
            if (bpw >= kCurve[i].b && bpw <= kCurve[i + 1].b) {
                const double t = (bpw - kCurve[i].b) / (kCurve[i + 1].b - kCurve[i].b);
                return (1.0 - t) * kCurve[i].d + t * kCurve[i + 1].d;
            }
        }
        return kCurve.back().d;
    }

    static constexpr bool is_menu_strictly_convex(std::span<const float> rates) noexcept {
        if (rates.size() < 2) {
            return false;
        }
        double prev_slope = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i + 1 < rates.size(); ++i) {
            if (!(rates[i + 1] > rates[i])) {
                return false;
            }
            const double d0 = distortion_at_bpw(static_cast<double>(rates[i]));
            const double d1 = distortion_at_bpw(static_cast<double>(rates[i + 1]));
            const double slope = (d0 - d1) / static_cast<double>(rates[i + 1] - rates[i]);
            if (!(slope > 0.0) || !(slope < prev_slope)) {
                return false;
            }
            prev_slope = slope;
        }
        return true;
    }

    struct HeapEntry {
        double neg_marginal_gain = 0.0; // -(p_e * DeltaD / DeltaBytes) for min-heap ordering
        uint32_t expert_idx = 0;
        uint8_t level = 0;
    };

    struct AllocationSummary {
        size_t num_layers = 0;
        size_t experts_per_layer = 0;
        size_t total_experts = 0;
        double mean_bpw = 0.0;
        double weighted_bpw = 0.0;       // sum(p_e * b_e) / sum(p_e)
        double expert_bytes = 0.0;
        double total_model_gib = 0.0;    // (non_expert_bytes + expert_bytes - savings_offset) / GiB
        double vram_freed_gib = 0.0;     // relative to Core-v6 352E @ 2.65 bpw baseline
        double weighted_distortion = 0.0;
        double min_bpw = 0.0;
        double max_bpw = 0.0;
        bool valid = false;
    };

    // Expert byte size for a given bit-width.
    static constexpr double bytes_for_bpw(double bpw) noexcept {
        return static_cast<double>(kWeightsPerExpert) * (bpw / 8.0);
    }

    // Fill normalized Zipf(s) routing probabilities across all layers x experts_per_layer.
    // Zero heap allocations (writes into caller buffer).
    static void fill_zipf_routing(size_t num_layers,
                                  size_t experts_per_layer,
                                  double zipf_s,
                                  float* out_probs) noexcept {
        if (!out_probs || num_layers == 0 || experts_per_layer == 0 ||
            !std::isfinite(zipf_s) || zipf_s < 0.0) {
            return;
        }
        double layer_sum = 0.0;
        for (size_t e = 0; e < experts_per_layer; ++e) {
            layer_sum += std::pow(static_cast<double>(e + 1), -zipf_s);
        }
        const double inv_total = 1.0 / (layer_sum * static_cast<double>(num_layers));
        for (size_t e = 0; e < experts_per_layer; ++e) {
            const float p = static_cast<float>(std::pow(static_cast<double>(e + 1), -zipf_s) * inv_total);
            for (size_t l = 0; l < num_layers; ++l) {
                out_probs[l * experts_per_layer + e] = p;
            }
        }
    }

    // Opus 5.6 Section 5.4 multi-domain safety rule:
    // Use elementwise MAXIMUM across domains (DE, Code, Reasoning), NOT the mean!
    static void combine_domain_routing_max(const float* const* domain_probs,
                                           size_t num_domains,
                                           size_t total_experts,
                                           float* out_combined) noexcept {
        if (!domain_probs || !out_combined || num_domains == 0 || total_experts == 0) {
            return;
        }
        double sum = 0.0;
        for (size_t i = 0; i < total_experts; ++i) {
            float m = 0.0f;
            for (size_t d = 0; d < num_domains; ++d) {
                if (domain_probs[d] && std::isfinite(domain_probs[d][i]) && domain_probs[d][i] > m) {
                    m = domain_probs[d][i];
                }
            }
            out_combined[i] = m;
            sum += static_cast<double>(m);
        }
        if (sum > 0.0) {
            const double inv = 1.0 / sum;
            for (size_t i = 0; i < total_experts; ++i) {
                out_combined[i] = static_cast<float>(static_cast<double>(out_combined[i]) * inv);
            }
        }
    }

    // Core zero-allocation discrete KKT marginal-slope solver.
    // Caller supplies out_bpw[total_experts], scratch_levels[total_experts],
    // and scratch_heap[total_experts].
    static AllocationSummary allocate_for_expert_budget_into(
        size_t num_layers,
        size_t experts_per_layer,
        const float* routing_probs,
        double max_expert_bytes,
        RateMenu menu,
        float* out_bpw,
        uint8_t* scratch_levels,
        HeapEntry* scratch_heap,
        double non_expert_bytes = kNonExpertBaselineBytes,
        double savings_offset_bytes = 0.0) noexcept {
        AllocationSummary res{};
        const size_t n = num_layers * experts_per_layer;
        if (!routing_probs || !out_bpw || !scratch_levels || !scratch_heap ||
            num_layers == 0 || experts_per_layer == 0 || n > kMaxTotalExperts ||
            !std::isfinite(max_expert_bytes) || max_expert_bytes <= 0.0) {
            return res;
        }

        const std::span<const float> rates = (menu == RateMenu::Levels5_1p5To4p0)
                                                 ? std::span<const float>(kRates5)
                                                 : std::span<const float>(kRates7);
        const size_t num_rates = rates.size();

        double prob_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(routing_probs[i]) || routing_probs[i] < 0.0f) {
                return res;
            }
            prob_sum += static_cast<double>(routing_probs[i]);
        }
        if (!(prob_sum > 0.0)) {
            return res;
        }

        const double base_bytes_per_exp = bytes_for_bpw(static_cast<double>(rates[0]));
        double used_bytes = base_bytes_per_exp * static_cast<double>(n);
        if (used_bytes > max_expert_bytes + 1.0) {
            // Even minimum bit-width floor exceeds requested budget.
            return res;
        }

        // Precompute step byte increments and distortion reductions.
        std::array<double, 8> step_bytes{};
        std::array<double, 8> step_delta_d{};
        for (size_t k = 0; k + 1 < num_rates; ++k) {
            step_bytes[k] = bytes_for_bpw(static_cast<double>(rates[k + 1] - rates[k]));
            step_delta_d[k] = distortion_at_bpw(static_cast<double>(rates[k])) -
                              distortion_at_bpw(static_cast<double>(rates[k + 1]));
        }

        // Initialize every expert to the minimum rate floor and build max-marginal-slope heap.
        for (size_t i = 0; i < n; ++i) {
            scratch_levels[i] = 0;
            const double p_norm = static_cast<double>(routing_probs[i]) / prob_sum;
            const double slope = (p_norm * step_delta_d[0]) / step_bytes[0];
            scratch_heap[i] = HeapEntry{-slope, static_cast<uint32_t>(i), 0};
        }

        // Note: comparator puts SMALLEST neg_marginal_gain (largest slope) at front().
        // Tie-break deterministically by expert_idx ascending.
        auto heap_cmp = [](const HeapEntry& a, const HeapEntry& b) noexcept {
            if (a.neg_marginal_gain != b.neg_marginal_gain) {
                return a.neg_marginal_gain > b.neg_marginal_gain;
            }
            return a.expert_idx > b.expert_idx;
        };

        size_t heap_size = n;
        std::make_heap(scratch_heap, scratch_heap + heap_size, heap_cmp);

        while (heap_size > 0) {
            std::pop_heap(scratch_heap, scratch_heap + heap_size, heap_cmp);
            HeapEntry top = scratch_heap[--heap_size];
            const size_t lvl = top.level;
            if (lvl + 1 >= num_rates) {
                continue;
            }
            const double inc = step_bytes[lvl];
            if (used_bytes + inc > max_expert_bytes + 1.0) {
                // Keep popping in case a smaller step (0.5 bpw vs 1.0 bpw) still fits,
                // wait: since rates5 has 1.0 bpw only at 3.0->4.0 (last step, smallest slope),
                // stopping early on non-uniform steps could miss a valid 0.5 bpw upgrade only
                // if slope(0.5) < slope(1.0), which can't happen here; continuing is harmless
                // and guarantees maximal budget utilization without exceeding max_expert_bytes.
                continue;
            }
            used_bytes += inc;
            const uint8_t next_lvl = static_cast<uint8_t>(lvl + 1);
            scratch_levels[top.expert_idx] = next_lvl;
            if (static_cast<size_t>(next_lvl) + 1 < num_rates) {
                const double p_norm = static_cast<double>(routing_probs[top.expert_idx]) / prob_sum;
                const double next_slope = (p_norm * step_delta_d[next_lvl]) / step_bytes[next_lvl];
                scratch_heap[heap_size++] = HeapEntry{-next_slope, top.expert_idx, next_lvl};
                std::push_heap(scratch_heap, scratch_heap + heap_size, heap_cmp);
            }
        }

        double bpw_sum = 0.0;
        double weighted_bpw_sum = 0.0;
        double weighted_d = 0.0;
        double min_b = std::numeric_limits<double>::infinity();
        double max_b = -std::numeric_limits<double>::infinity();

        for (size_t i = 0; i < n; ++i) {
            const float b = rates[scratch_levels[i]];
            out_bpw[i] = b;
            const double bd = static_cast<double>(b);
            const double p_norm = static_cast<double>(routing_probs[i]) / prob_sum;
            bpw_sum += bd;
            weighted_bpw_sum += p_norm * bd;
            weighted_d += p_norm * distortion_at_bpw(bd);
            min_b = std::min(min_b, bd);
            max_b = std::max(max_b, bd);
        }

        res.num_layers = num_layers;
        res.experts_per_layer = experts_per_layer;
        res.total_experts = n;
        res.mean_bpw = bpw_sum / static_cast<double>(n);
        res.weighted_bpw = weighted_bpw_sum;
        res.expert_bytes = used_bytes;
        res.total_model_gib = (non_expert_bytes + used_bytes - savings_offset_bytes) / kGiB;
        res.vram_freed_gib = (kCoreV6ExpertBaselineBytes - used_bytes) / kGiB;
        res.weighted_distortion = weighted_d;
        res.min_bpw = min_b;
        res.max_bpw = max_b;
        res.valid = true;
        return res;
    }

    // Core-v7 512E helper: finds the optimal KKT allocation fitting <= total_budget_gib
    // (default 22.5 GiB, accounting for Opus 5.6's 53 MiB offset).
    static AllocationSummary allocate_core_v7_512e_into(
        const float* routing_probs,
        double total_budget_gib,
        RateMenu menu,
        float* out_bpw,
        uint8_t* scratch_levels,
        HeapEntry* scratch_heap) noexcept {
        const double max_expert_bytes =
            total_budget_gib * kGiB - kNonExpertBaselineBytes + kCoreV7SavingsOffsetMiB * kMiB;
        return allocate_for_expert_budget_into(
            kNumLayers, kCoreV7ExpertsPerLayer, routing_probs, max_expert_bytes, menu,
            out_bpw, scratch_levels, scratch_heap,
            kNonExpertBaselineBytes, kCoreV7SavingsOffsetMiB * kMiB);
    }

    // Opus 5.6 Section 5.4 VRAM-for-context trade: binary-search the MINIMUM expert
    // bit budget that keeps weighted distortion <= target_distortion (default D(2.65)),
    // freeing ~4.64-4.66 GiB (~4.7 GiB) on Core-v6 352E @ Zipf 1.0 -> fitting the full
    // 4.500 GiB 8M INT4 index inside VRAM!
    static AllocationSummary allocate_for_target_distortion_into(
        size_t num_layers,
        size_t experts_per_layer,
        const float* routing_probs,
        double target_distortion,
        RateMenu menu,
        float* out_bpw,
        uint8_t* scratch_levels,
        HeapEntry* scratch_heap,
        double non_expert_bytes = kNonExpertBaselineBytes,
        double savings_offset_bytes = 0.0) noexcept {
        const size_t n = num_layers * experts_per_layer;
        if (n == 0 || !std::isfinite(target_distortion) || target_distortion <= 0.0) {
            return {};
        }
        const std::span<const float> rates = (menu == RateMenu::Levels5_1p5To4p0)
                                                 ? std::span<const float>(kRates5)
                                                 : std::span<const float>(kRates7);
        double lo = bytes_for_bpw(static_cast<double>(rates.front())) * static_cast<double>(n);
        double hi = bytes_for_bpw(static_cast<double>(rates.back())) * static_cast<double>(n);

        // Fail-closed check: even max rate must satisfy target_distortion.
        AllocationSummary check_hi = allocate_for_expert_budget_into(
            num_layers, experts_per_layer, routing_probs, hi, menu,
            out_bpw, scratch_levels, scratch_heap, non_expert_bytes, savings_offset_bytes);
        if (!check_hi.valid || check_hi.weighted_distortion > target_distortion) {
            return {};
        }

        for (int iter = 0; iter < 42; ++iter) {
            const double mid = 0.5 * (lo + hi);
            AllocationSummary cand = allocate_for_expert_budget_into(
                num_layers, experts_per_layer, routing_probs, mid, menu,
                out_bpw, scratch_levels, scratch_heap, non_expert_bytes, savings_offset_bytes);
            if (cand.valid && cand.weighted_distortion <= target_distortion) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        return allocate_for_expert_budget_into(
            num_layers, experts_per_layer, routing_probs, hi, menu,
            out_bpw, scratch_levels, scratch_heap, non_expert_bytes, savings_offset_bytes);
    }

    // Read target budget override via MEGASLOT_KKT_VRAM_BUDGET_GIB / NEFON_KKT_VRAM_BUDGET_GIB.
    static double budget_gib_from_env(double default_gib = kCoreV7WeightBudgetGiB) noexcept {
        const char* v = hf::env::get("NEFON_KKT_VRAM_BUDGET_GIB");
        if (!v || v[0] == '\0') {
            return default_gib;
        }
        char* end = nullptr;
        const double parsed = std::strtod(v, &end);
        if (end == v || !std::isfinite(parsed) || parsed <= 0.0 || parsed > 128.0) {
            return default_gib;
        }
        return parsed;
    }

    // Exact REAP-352 @ 2.65 bpw distortion benchmark for comparing against 512E KKT.
    static double reap352_baseline_distortion(const float* probs_512,
                                              size_t num_layers = kNumLayers) noexcept {
        if (!probs_512 || num_layers == 0) {
            return std::numeric_limits<double>::infinity();
        }
        const double rd265 = distortion_at_bpw(kCoreV6BaselineBpw);
        double total = 0.0;
        double psum = 0.0;
        for (size_t l = 0; l < num_layers; ++l) {
            const float* lp = probs_512 + l * kCoreV7ExpertsPerLayer;
            for (size_t e = 0; e < kCoreV7ExpertsPerLayer; ++e) {
                const double p = static_cast<double>(lp[e]);
                psum += p;
                total += p * ((e < kCoreV6ExpertsPerLayer) ? rd265 : 1.0);
            }
        }
        return (psum > 0.0) ? (total / psum) : std::numeric_limits<double>::infinity();
    }
};

// ============================================================================
// Component 3 (Opus 5.6 Section 5.6): IndexSpeculationController
// ============================================================================
// Draft K_spec tokens using the 1M VRAM tail index (576 MiB = 0.5625 GiB) and
// verify all K_spec + 1 tokens in ONE exact 8M DRAM/AVX-512 index sweep.
// Amortizes the 69 ms 8M DDR5 scan across K_spec+1 tokens -> 52-72 tok/s @ 8M
// independent of key coherence, with KL = 0 exact rejection verification
// (Lean: P2_cascade_law_exact).
//
// Zero heap allocations in hot decode!
class IndexSpeculationController {
public:
    static constexpr size_t kMaxDraftTokens = 15; // T = K_spec + 1 <= 16 (SAMPLER_MAX_M = 16)
    static constexpr size_t kMaxVerifyBatch = 16;
    static constexpr size_t kIndexBytesPerToken = 576; // 8 DSA layers * 72 B/tok INT4
    static constexpr size_t kVramTailTokens = 1ULL << 20; // 1M VRAM tail
    static constexpr size_t kFull8MTokens = 8ULL << 20;   // 8M full DRAM index
    static constexpr size_t kNumDsaLayers = 8;

    static constexpr double kVramTailGiB =
        (static_cast<double>(kVramTailTokens) * static_cast<double>(kIndexBytesPerToken)) /
        1073741824.0; // 0.5625 GiB (576 MiB)
    static constexpr double kFull8MIndexGiB =
        (static_cast<double>(kFull8MTokens) * static_cast<double>(kIndexBytesPerToken)) /
        1073741824.0; // 4.500 GiB exact

    struct CostModel {
        double dram_bw_bps = 70e9;           // DDR5 effective scan bandwidth (B/s)
        double hbm_bw_bps = 840e9;           // RX 7900 XTX VRAM bandwidth (B/s)
        double cpu_kq_per_s = 8.0e9;         // 15 Zen-4 cores AVX-512 VPDPBUSD
        double sync_per_dsa_layer_s = 120e-6;// GPU<->CPU doorbell roundtrip [E]
        double target_decode_step_s = 11e-3; // Base non-index decode step (11 ms)
        double target_tokens_per_step = 3.42;// Optimal tree(8, 0.7586) expected tokens
        double verify_efficiency = 0.55;     // Realized / SoL verify efficiency
        double dense_bytes = 2.65e9;         // Dense weights read per verify pass
        double expert_bytes = 6291456.0 * (2.65 / 8.0);
        size_t experts_per_layer = 352;
        size_t moe_top_k = 6;                // Configurable (6 in Opus brief, 10 in arch default)
        size_t num_moe_layers = 28;
        double expert_reuse_rho = 0.35;
        double gpu_clock_hz = 2.5e9;
        size_t simd_count = 192;
        size_t lanes_per_simd = 32;
        double active_dense_and_head_weights = 5.565e9; // P_DENSE + P_HEAD
        double expert_weights = 6291456.0;
    };

    struct Plan {
        size_t k_spec = 0;         // Draft token count (verify batch T = k_spec + 1)
        size_t verify_batch_t = 1; // T in [1, 16]
        double expected_tokens = 1.0;
        double draft_time_s = 0.0;
        double exact_sweep_s = 0.0;
        double projected_tps_seq = 0.0;
        double projected_tps_overlapped = 0.0;
        double direct_fullscan_tps = 0.0;
    };

    struct Stats {
        uint64_t rounds = 0;
        uint64_t tokens_drafted = 0;
        uint64_t tokens_accepted = 0;
        uint64_t full_accept_rounds = 0;
        uint64_t rejections = 0;
        double ema_alpha2 = 0.95;
    };

    IndexSpeculationController() noexcept = default;

    explicit IndexSpeculationController(CostModel model,
                                        double initial_alpha2 = 0.95,
                                        double ema_decay = 0.90) noexcept
        : model_(model), ema_decay_(ema_decay) {
        stats_.ema_alpha2 = clamp_alpha(initial_alpha2);
    }

    void reset(double initial_alpha2 = 0.95) noexcept {
        stats_ = {};
        stats_.ema_alpha2 = clamp_alpha(initial_alpha2);
    }

    // Exact GPU K2 VRAM scan time (seconds) for context length L (<= 1M tail).
    double estimate_gpu_vram_scan_s(size_t seq_len) const noexcept {
        const double l = static_cast<double>(seq_len);
        const double bw_t = (static_cast<double>(kIndexBytesPerToken) * l) / model_.hbm_bw_bps;
        const double alu_t =
            (l / 16.0) * static_cast<double>(kNumDsaLayers) * (1024.0 + 147.0) /
            (static_cast<double>(model_.simd_count) * model_.gpu_clock_hz) / 0.85;
        return std::max(bw_t, alu_t);
    }

    // Exact CPU DDR5 AVX-512 full scan time (seconds) for T queries sharing 1 DRAM sweep.
    double estimate_cpu_dram_scan_s(size_t seq_len, size_t batch_t, double skip_ratio = 0.0) const noexcept {
        const double l = static_cast<double>(seq_len);
        const double bw_t = (static_cast<double>(kIndexBytesPerToken) * l) / model_.dram_bw_bps;
        const double cpu_t =
            static_cast<double>(kNumDsaLayers) * l * static_cast<double>(batch_t) /
            model_.cpu_kq_per_s;
        return (1.0 - std::clamp(skip_ratio, 0.0, 0.999)) * std::max(bw_t, cpu_t);
    }

    // Verify-pass SoL time (seconds) matching verify_packet8_grand_unified.py::verify_pass.
    double estimate_verify_pass_sol_s(size_t batch_t) const noexcept {
        if (batch_t == 0) return 0.0;
        const double m = static_cast<double>(batch_t);
        const double e = static_cast<double>(model_.experts_per_layer);
        const double k = static_cast<double>(model_.moe_top_k);
        const double valu =
            static_cast<double>(model_.simd_count * model_.lanes_per_simd) * model_.gpu_clock_hz;
        auto cpw = [](double rows) noexcept {
            return 4.0 + std::min(0.5 * rows, 4.0 * std::ceil(rows / 16.0) + 0.25);
        };
        const double d_t = std::max(
            model_.dense_bytes / model_.hbm_bw_bps,
            model_.active_dense_and_head_weights * cpw(m) / valu);
        const double u =
            e * (1.0 - (1.0 - k / e) * std::pow(1.0 - k * (1.0 - model_.expert_reuse_rho) / e, m - 1.0));
        const double m_t =
            u * static_cast<double>(model_.num_moe_layers) *
            std::max(model_.expert_bytes / model_.hbm_bw_bps,
                     model_.expert_weights * cpw(std::max(1.0, k * m / u)) / valu);
        return d_t + m_t + m * 12e-6;
    }

    static double expected_tokens_geometric(size_t verify_batch_t, double alpha2) noexcept {
        if (verify_batch_t == 0) return 0.0;
        const double a = clamp_alpha(alpha2);
        if (a >= 0.999999) {
            return static_cast<double>(verify_batch_t);
        }
        return (1.0 - std::pow(a, static_cast<double>(verify_batch_t))) / (1.0 - a);
    }

    double direct_fullscan_tps(size_t seq_len, size_t direct_batch_t = 8) const noexcept {
        const double sync = static_cast<double>(kNumDsaLayers) * model_.sync_per_dsa_layer_s;
        const double scan = estimate_cpu_dram_scan_s(seq_len, direct_batch_t, 0.0);
        return model_.target_tokens_per_step / (model_.target_decode_step_s + scan + sync);
    }

    // Choose optimal K_spec in [1, kMaxDraftTokens] maximizing amortized tok/s
    // (capped at verify batch T <= 16 matching SAMPLER_MAX_M = 16 & AVX-512 MAXQ = 16).
    Plan select_optimal_plan(size_t seq_len,
                             double alpha2_override = -1.0,
                             size_t max_verify_t = kMaxVerifyBatch) const noexcept {
        const double alpha2 = (alpha2_override >= 0.0)
                                  ? clamp_alpha(alpha2_override)
                                  : stats_.ema_alpha2;
        const size_t cap_t = std::clamp<size_t>(max_verify_t, 2, kMaxVerifyBatch);
        const double sync = static_cast<double>(kNumDsaLayers) * model_.sync_per_dsa_layer_s;
        const double t_draft_tok =
            (model_.target_decode_step_s + estimate_gpu_vram_scan_s(std::min(seq_len, kVramTailTokens))) /
            model_.target_tokens_per_step;
        const double direct_tps = direct_fullscan_tps(seq_len, 8);

        Plan best{};
        best.direct_fullscan_tps = direct_tps;
        if (seq_len <= kVramTailTokens) {
            // Everything already fits in the 1M VRAM tail — no speculation needed!
            best.k_spec = 0;
            best.verify_batch_t = 1;
            best.expected_tokens = 1.0;
            best.projected_tps_seq = model_.target_tokens_per_step /
                                     (model_.target_decode_step_s + estimate_gpu_vram_scan_s(seq_len));
            best.projected_tps_overlapped = best.projected_tps_seq;
            return best;
        }

        for (size_t t = 2; t <= cap_t; ++t) {
            const double e_tok = expected_tokens_geometric(t, alpha2);
            const double draft_t = static_cast<double>(t) * t_draft_tok;
            const double ex_t = estimate_cpu_dram_scan_s(seq_len, t, 0.0) + sync +
                                estimate_verify_pass_sol_s(t) / model_.verify_efficiency;
            const double tps_seq = e_tok / (draft_t + ex_t);
            const double tps_ovl = e_tok / std::max(draft_t, ex_t);
            if (tps_seq > best.projected_tps_seq) {
                best.k_spec = t - 1;
                best.verify_batch_t = t;
                best.expected_tokens = e_tok;
                best.draft_time_s = draft_t;
                best.exact_sweep_s = ex_t;
                best.projected_tps_seq = tps_seq;
                best.projected_tps_overlapped = tps_ovl;
            }
        }
        return best;
    }

    // Exact KL = 0 rejection verification for one draft step (zero heap allocs!).
    // Given target prob p_tok (exact 8M index), draft prob q_tok (1M VRAM tail),
    // and uniform draw u01 in [0, 1):
    //   Accept iff u01 * q_tok <= p_tok (i.e. acceptance prob min(1, p_tok / q_tok)).
    static bool verify_token_accept(double p_target, double q_draft, double u01) noexcept {
        if (!(p_target > 0.0)) return false;
        if (!(q_draft > 0.0)) return true; // p > 0, q == 0 -> always accept
        return u01 * q_draft <= p_target;
    }

    // Compute exact normalized residual distribution r(x) = max(0, p(x) - q(x)) / Z
    // into caller-supplied buffer (zero heap allocs, KL = 0 exact; Lean P2_cascade_law_exact).
    // Returns normalizing mass Z (probability of rejection).
    static double compute_exact_residual(const double* p_target,
                                         const double* q_draft,
                                         size_t vocab_size,
                                         double* out_residual) noexcept {
        if (!p_target || !q_draft || !out_residual || vocab_size == 0) {
            return 0.0;
        }
        double z = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const double diff = p_target[i] - q_draft[i];
            const double pos = (diff > 0.0) ? diff : 0.0;
            out_residual[i] = pos;
            z += pos;
        }
        if (z > 0.0) {
            const double inv_z = 1.0 / z;
            for (size_t i = 0; i < vocab_size; ++i) {
                out_residual[i] *= inv_z;
            }
        }
        return z;
    }

    // Verify a K_spec-token drafted chain against exact target probabilities and update EMA.
    // draft_p_target[j], draft_q_draft[j], uniform_u01[j] for j = 0..k_spec-1.
    // Returns number of accepted draft tokens in [0, k_spec] (caller always emits
    // 1 corrected/bonus token afterward -> total emitted = accepted + 1).
    size_t verify_round(size_t k_spec,
                        const double* draft_p_target,
                        const double* draft_q_draft,
                        const double* uniform_u01) noexcept {
        if (!draft_p_target || !draft_q_draft || !uniform_u01) {
            return 0;
        }
        const size_t n = std::min(k_spec, kMaxDraftTokens);
        size_t accepted = 0;
        bool rejected = false;
        for (size_t j = 0; j < n; ++j) {
            if (verify_token_accept(draft_p_target[j], draft_q_draft[j], uniform_u01[j])) {
                ++accepted;
            } else {
                rejected = true;
                break;
            }
        }

        ++stats_.rounds;
        stats_.tokens_drafted += n;
        stats_.tokens_accepted += accepted;
        if (rejected) {
            ++stats_.rejections;
        } else if (n > 0) {
            ++stats_.full_accept_rounds;
        }
        if (n > 0) {
            const double round_rate = static_cast<double>(accepted) / static_cast<double>(n);
            stats_.ema_alpha2 = clamp_alpha(ema_decay_ * stats_.ema_alpha2 + (1.0 - ema_decay_) * round_rate);
        }
        return accepted;
    }

    // Read K_spec override from MEGASLOT_INDEX_SPEC_K / NEFON_INDEX_SPEC_K (0 = auto).
    static size_t k_spec_override_from_env() noexcept {
        const char* v = hf::env::get("NEFON_INDEX_SPEC_K");
        if (!v || v[0] == '\0') {
            return 0;
        }
        char* end = nullptr;
        const long k = std::strtol(v, &end, 10);
        if (end == v || k <= 0) {
            return 0;
        }
        return std::min(static_cast<size_t>(k), kMaxDraftTokens);
    }

    const Stats& stats() const noexcept { return stats_; }
    const CostModel& model() const noexcept { return model_; }

private:
    static double clamp_alpha(double a) noexcept {
        return std::clamp(std::isfinite(a) ? a : 0.0, 0.0, 0.9999);
    }

    CostModel model_{};
    double ema_decay_ = 0.90;
    Stats stats_{};
};

// ============================================================================
// Component 4 (Opus 5.6 Section 4.1-4.7): OpusPrefillPathSelector
// ============================================================================
// Clean runtime dispatch selector across the 5 Opus 5.6 prefill execution paths:
//   - OnePassExl3         : 2-stage / 1-pass EXL3 (dense or small-M / high hipBLASLt eta)
//   - K1FusedMoeWmma      : K1 fused EXL3->WMMA MoE joblist (BM >= 64, K % 64 == 0)
//   - K2Int4WmmaDsaScan   : K2 INT4-WMMA DSA scan + warm threshold (<= 131K or low cos)
//   - K3FusedResRmsWht128 : K3 fused 3-stream Residual + RMSNorm + suh + WHT-128
//   - TwoPassCoarseToFine : 2-pass coarse subset-norm block filter + exact refine (>131K, cos >= 0.976)
class OpusPrefillPathSelector {
public:
    enum class OpKind : uint8_t {
        DenseGemm = 0,
        MoeFfn = 1,
        DsaIndexScan = 2,
        ResidualNormWht128 = 3,
    };

    enum class Path : uint8_t {
        OnePassExl3 = 0,
        K1FusedMoeWmma = 1,
        K2Int4WmmaDsaScan = 2,
        K3FusedResRmsWht128 = 3,
        TwoPassCoarseToFine = 4,
    };

    struct Inputs {
        OpKind op = OpKind::DenseGemm;
        size_t seq_len = 65536;
        size_t chunk_m = 4096;
        size_t k_dim = 4096;
        size_t num_residual_streams = 3;
        float block_coherence_cos = 0.0f;    // Mean cos(key, block_center)
        float hipblaslt_peak_ratio = 0.78f;  // Measured hipBLASLt peak fraction
        bool has_wht128_rotation = true;
        bool bias_fold_enabled = true;
        bool k1_kernel_available = true;
        bool k2_kernel_available = true;
        bool k3_kernel_available = true;
        bool index_in_vram = true;
    };

    struct Decision {
        Path path = Path::OnePassExl3;
        double estimated_ms_per_1k = 0.0;
        double stage_effective_tps_low = 0.0;   // Stage/kernel throughput envelope (tok/s)
        double stage_effective_tps_high = 0.0;  // Can reach 15K-49K tok/s for DSA/MoE stages
        double full_model_sol_tps_2p5ghz = 0.0; // Lean P1_flop_law hard ceiling @ 2.5 GHz
        bool uses_subset_norm_filter = false;
        bool uses_w2_safe_rescale = false;
        const char* rationale = "";
    };

    // Opus 5.6 Lean P1_active_min_value = 5,283,381,248 (lower bound excluding 4 Dense-FFN layers)
    // Nominal with I_ffn = 16,384 -> 5,820,252,160 active weights.
    static constexpr uint64_t kActiveWeightsMin = 5283381248ULL;
    static constexpr uint64_t kActiveWeightsNominal = 5820252160ULL;
    static constexpr size_t kBruteForceDsaCrossoverLen = 131072; // 131K
    static constexpr float kMinCoherenceForTwoPass = 0.976f;     // >= 75% skip @ 8M with SubsetNorm15
    static constexpr float kK1DenseCrossoverEta = 0.79f;         // Opus Section 4.4 / 4.8
    static constexpr size_t kK1MinTileRows = 64;                 // BM >= 64 -> >= 78.9% peak ALU cap
    static constexpr size_t kK1KAlignment = 64;                  // K % 64 == 0

    static constexpr double full_model_sol_tps(double clock_ghz, bool nominal_ffn = true) noexcept {
        const double peak_flops = 96.0 * 512.0 * (clock_ghz * 1e9);
        const double weights =
            static_cast<double>(nominal_ffn ? kActiveWeightsNominal : kActiveWeightsMin);
        return peak_flops / (2.0 * weights);
    }

    static constexpr const char* path_name(Path p) noexcept {
        switch (p) {
            case Path::OnePassExl3:         return "1-Pass EXL3";
            case Path::K1FusedMoeWmma:      return "K1 Fused MoE WMMA";
            case Path::K2Int4WmmaDsaScan:   return "K2 INT4-WMMA DSA Scan";
            case Path::K3FusedResRmsWht128: return "K3 Fused Res+RMSNorm+WHT128";
            case Path::TwoPassCoarseToFine: return "2-Pass Coarse-to-Fine";
        }
        return "Unknown";
    }

    static Decision select(const Inputs& in) noexcept {
        Decision d{};
        d.full_model_sol_tps_2p5ghz = full_model_sol_tps(2.5, true);

        switch (in.op) {
            case OpKind::ResidualNormWht128: {
                if (in.k3_kernel_available && in.has_wht128_rotation &&
                    (in.num_residual_streams == 1 || in.num_residual_streams == 3)) {
                    d.path = Path::K3FusedResRmsWht128;
                    d.estimated_ms_per_1k = 7.0;
                    d.stage_effective_tps_low = 1e6 / 11.0;
                    d.stage_effective_tps_high = 1e6 / 4.0;
                    d.rationale = "K3 fuses residual streams + RMSNorm + suh + WHT-128 in 1 launch";
                } else {
                    d.path = Path::OnePassExl3;
                    d.estimated_ms_per_1k = 19.1;
                    d.stage_effective_tps_low = 1e6 / 22.0;
                    d.stage_effective_tps_high = 1e6 / 16.0;
                    d.rationale = "Fallback unfused residual/norm/WHT path";
                }
                return d;
            }

            case OpKind::MoeFfn: {
                const bool k1_eligible = in.k1_kernel_available &&
                                         in.chunk_m >= kK1MinTileRows &&
                                         (in.k_dim % kK1KAlignment == 0) &&
                                         in.has_wht128_rotation &&
                                         in.bias_fold_enabled;
                if (k1_eligible) {
                    d.path = Path::K1FusedMoeWmma;
                    d.estimated_ms_per_1k = 35.0; // Opus Section 4.2: 31-42 ms/1K (vs 97.2 ms)
                    d.stage_effective_tps_low = 1e6 / 42.0;  // ~23.8K tok/s stage rate
                    d.stage_effective_tps_high = 1e6 / 31.0; // ~32.3K tok/s stage rate
                    d.uses_w2_safe_rescale = false;          // K1 accumulates in FP32 internally
                    d.rationale = "K1 single-launch joblist fused EXL3->WMMA (0B FP16 writeback)";
                } else {
                    d.path = Path::OnePassExl3;
                    d.estimated_ms_per_1k = 71.0; // 2-stage EXL3 HH_HH + SAV
                    d.stage_effective_tps_low = 1e6 / 90.0;
                    d.stage_effective_tps_high = 1e6 / 45.0;
                    d.uses_w2_safe_rescale = true; // Mandatory 2^-3 / 2^6 rescaling for FP16 W2!
                    d.rationale = "1-Pass EXL3 HH_HH+SAV (enable W2 2^-3/2^6 overflow-safe rescale)";
                }
                return d;
            }

            case OpKind::DsaIndexScan: {
                const bool high_coherence = in.block_coherence_cos >= kMinCoherenceForTwoPass;
                if (in.seq_len > kBruteForceDsaCrossoverLen && high_coherence) {
                    // 2-Pass Coarse-to-Fine using SubsetNorm15Bound (89% skip @ cos=0.985, 0 FN).
                    const double scale_l = static_cast<double>(in.seq_len) / 524288.0;
                    const double base_scan_ms = 26.6 * scale_l;
                    const double skip_est = (in.block_coherence_cos >= 0.992f) ? 0.96
                                          : (in.block_coherence_cos >= 0.985f) ? 0.89
                                                                               : 0.76;
                    const double filtered_scan_ms = base_scan_ms * (1.0 - skip_est) * 1.30;
                    const double total_ms = std::max(14.0 + filtered_scan_ms, 20.4);
                    d.path = Path::TwoPassCoarseToFine;
                    d.estimated_ms_per_1k = total_ms;
                    // Stage DSA throughput easily spans 15K-49K tok/s when block-coherent.
                    d.stage_effective_tps_low = 15000.0;
                    d.stage_effective_tps_high = std::min(49000.0, 1e6 / total_ms);
                    d.uses_subset_norm_filter = true;
                    d.rationale = "2-Pass Coarse-to-Fine (SubsetNorm15Bound 0-FN, L > 131K, cos >= 0.976)";
                } else if (in.k2_kernel_available) {
                    const double scale_l = static_cast<double>(in.seq_len) / 65536.0;
                    const double scan_ms = 3.3 * scale_l;
                    d.path = Path::K2Int4WmmaDsaScan;
                    d.estimated_ms_per_1k = 14.0 + scan_ms;
                    d.stage_effective_tps_low = 1e6 / (20.0 + scan_ms * 1.3);
                    d.stage_effective_tps_high = 1e6 / (11.0 + scan_ms * 0.85);
                    d.uses_subset_norm_filter = false;
                    d.rationale = (in.seq_len <= kBruteForceDsaCrossoverLen)
                                      ? "K2 INT4-WMMA + warm threshold (pruning unnecessary <= 131K)"
                                      : "K2 INT4-WMMA + warm threshold (cos < 0.976 -> brute force wins)";
                } else {
                    d.path = Path::OnePassExl3;
                    d.estimated_ms_per_1k = 57.1 * (static_cast<double>(in.seq_len) / 65536.0);
                    d.stage_effective_tps_low = 1e6 / (d.estimated_ms_per_1k * 1.2);
                    d.stage_effective_tps_high = 1e6 / (d.estimated_ms_per_1k * 0.8);
                    d.rationale = "Fallback index scan path";
                }
                return d;
            }

            case OpKind::DenseGemm: {
                // Opus 5.6 Section 4.4 / 4.8: K1 fused beats hipBLASLt only if eta_BLAS < 79%.
                if (in.k1_kernel_available &&
                    in.chunk_m >= kK1MinTileRows &&
                    (in.k_dim % kK1KAlignment == 0) &&
                    in.has_wht128_rotation &&
                    in.bias_fold_enabled &&
                    in.hipblaslt_peak_ratio < kK1DenseCrossoverEta) {
                    d.path = Path::K1FusedMoeWmma;
                    d.estimated_ms_per_1k = 98.0;
                    d.stage_effective_tps_low = 1e6 / 112.0;
                    d.stage_effective_tps_high = 1e6 / 88.0;
                    d.rationale = "Fused K1 beats hipBLASLt when measured peak ratio < 79%";
                } else {
                    d.path = Path::OnePassExl3;
                    d.estimated_ms_per_1k = 102.0; // Opus Section 4.2: 92-116 ms/1K
                    d.stage_effective_tps_low = 1e6 / 116.0;
                    d.stage_effective_tps_high = 1e6 / 92.0;
                    d.rationale = "1-Pass EXL3 via hipBLASLt HH_HH + SAV";
                }
                return d;
            }
        }
        return d;
    }

    // Optional forced path override via MEGASLOT_OPUS_PREFILL_PATH / NEFON_OPUS_PREFILL_PATH.
    // Returns true if a recognized override string was present.
    static bool forced_path_from_env(Path& out_path) noexcept {
        const char* v = hf::env::get("NEFON_OPUS_PREFILL_PATH");
        if (!v || v[0] == '\0') {
            return false;
        }
        if (std::strcmp(v, "one_pass") == 0 || std::strcmp(v, "exl3") == 0) {
            out_path = Path::OnePassExl3;
            return true;
        }
        if (std::strcmp(v, "k1") == 0 || std::strcmp(v, "k1_moe") == 0) {
            out_path = Path::K1FusedMoeWmma;
            return true;
        }
        if (std::strcmp(v, "k2") == 0 || std::strcmp(v, "k2_dsa") == 0) {
            out_path = Path::K2Int4WmmaDsaScan;
            return true;
        }
        if (std::strcmp(v, "k3") == 0 || std::strcmp(v, "k3_norm") == 0) {
            out_path = Path::K3FusedResRmsWht128;
            return true;
        }
        if (std::strcmp(v, "two_pass") == 0 || std::strcmp(v, "coarse_to_fine") == 0) {
            out_path = Path::TwoPassCoarseToFine;
            return true;
        }
        return false;
    }
};

} // namespace hf::nemochonk::opus_bridge
