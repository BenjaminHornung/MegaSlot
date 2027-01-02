#pragma once

// ============================================================================
// WAVE-149-A:
//   Pillar 1 — H180A Parseval WHT-64 Fused NoPE-DSA Q·K^T
//              (4.74x compression: 27 B/key vs 128 B FP16;
//               7.11x VGPR reduction: 4.5 VGPR/key 2b+scale vs 32 VGPR/key FP16;
//               64*P fewer inverse key transforms;
//               STRICT fail-closed guard on RoPE layers!)
//   Pillar 2 — V24-B Range-Reduced Remez deg 5/7 exp(-x) (0 SFU, <=1-2/0-1 ULP),
//              Even-Reduced Remez deg 6 SiLU(x) (5 VALU ops, 0 SFU),
//              and Unreduced Wide-Tail Pade [3/4] / [4/4] exp(-x) on [0, 16].
//
// Pure C++20 header (flat layout under nefon/include/, zero CUDA/HIP deps,
// zero <regex>, Clang-strict -Wall -Wextra -Werror -Wpedantic clean).
//
// Opt-in flags (default "0" in settings_registry.hpp):
//   - NEFON_DSA_PARSEVAL_WHT64_NOPE
//   - NEFON_VALU_REMEZ_EXP_SILU
//
// Namespace rule: all symbols live strictly under hf::nemochonk::w149a.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w149a {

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

// ---- Portable IEEE-754 binary16 conversion (round-to-nearest-even) ----
inline uint16_t fp32_to_fp16(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u);  // quiet NaN
        return static_cast<uint16_t>(sign | 0x7C00u);                  // Inf
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);                  // overflow -> Inf
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);             // underflow -> +/-0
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
    // Normalized binary16 with RNE rounding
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
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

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

// ============================================================================
// Pillar 1: H180A Parseval WHT-64 Fused NoPE-DSA Q·K^T
// ============================================================================

inline constexpr size_t kHeadDim             = 64u;
inline constexpr size_t kKeysPerPage         = 64u;
inline constexpr size_t kPackedQ2Bytes       = 16u;
inline constexpr size_t kNumOutliers         = 3u;
inline constexpr size_t kKey27Bytes          = 27u;
inline constexpr size_t kKey18Bytes          = 18u;
inline constexpr size_t kFp16KeyBytes        = 128u;
inline constexpr double kFp16KeyVgprs        = 32.0;
inline constexpr double kPacked2bScaleVgprs  = 4.5;   // 16 B q2 + 2 B FP16 scale = 18 B = 4.5 VGPR
inline constexpr double kPacked27bVgprs      = 6.75;  // 27 B total incl. 3 FP16 outliers
inline constexpr double kWht64NormScale      = 0.125; // 1 / sqrt(64)
inline constexpr float  kWht64NormScaleF32   = 0.125f;

// Optimal 2-bit Gaussian Lloyd-Max reconstruction levels & threshold (unit variance)
inline constexpr std::array<float, 4> kLloydMaxLevels2b = {
    -1.51041709f, -0.45278004f, 0.45278004f, 1.51041709f
};
inline constexpr float kLloydMaxThresh2b = 0.98159856f;

inline constexpr uint32_t quantize_lloyd_max_2b(float v_norm) noexcept {
    if (v_norm < -kLloydMaxThresh2b) return 0u;
    if (v_norm < 0.0f)               return 1u;
    if (v_norm < kLloydMaxThresh2b)  return 2u;
    return 3u;
}

// Byte-exact 27 B/key layout (UB-free, zero struct padding, identical CPU/gfx1100):
//   [0..15]  : 64 x 2-bit Lloyd-Max codes (4 per byte, LSB-first)
//   [16..17] : FP16 scale (little-endian)
//   [18..20] : 3 salient outlier transform-domain indices in [0..63]
//   [21..26] : 3 exact FP16 transform-domain values (little-endian)
struct Wht64Key27B {
    uint8_t bytes[kKey27Bytes]{};

    uint8_t get_code(size_t i) const noexcept {
        return static_cast<uint8_t>((bytes[i >> 2] >> ((i & 3u) * 2u)) & 0x3u);
    }
    void set_code(size_t i, uint8_t code) noexcept {
        const uint32_t shift = static_cast<uint32_t>((i & 3u) * 2u);
        const uint8_t mask = static_cast<uint8_t>(0x3u << shift);
        bytes[i >> 2] = static_cast<uint8_t>((bytes[i >> 2] & ~mask) | ((code & 0x3u) << shift));
    }

    uint16_t get_scale_f16() const noexcept {
        return static_cast<uint16_t>(bytes[16]) |
               static_cast<uint16_t>(static_cast<uint16_t>(bytes[17]) << 8);
    }
    void set_scale_f16(uint16_t h) noexcept {
        bytes[16] = static_cast<uint8_t>(h & 0xFFu);
        bytes[17] = static_cast<uint8_t>((h >> 8) & 0xFFu);
    }

    uint8_t get_exc_idx(size_t m) const noexcept { return bytes[18u + m]; }
    void set_exc_idx(size_t m, uint8_t idx) noexcept { bytes[18u + m] = idx; }

    uint16_t get_exc_val_f16(size_t m) const noexcept {
        const size_t off = 21u + 2u * m;
        return static_cast<uint16_t>(bytes[off]) |
               static_cast<uint16_t>(static_cast<uint16_t>(bytes[off + 1u]) << 8);
    }
    void set_exc_val_f16(size_t m, uint16_t h) noexcept {
        const size_t off = 21u + 2u * m;
        bytes[off]      = static_cast<uint8_t>(h & 0xFFu);
        bytes[off + 1u] = static_cast<uint8_t>((h >> 8) & 0xFFu);
    }
};
static_assert(sizeof(Wht64Key27B) == 27u, "Wht64Key27B must be exactly 27 bytes");

// Spatial-domain raw 2-bit baseline (18 B/key = 16 B codes + 2 B FP16 scale)
struct Raw2bKey18B {
    uint8_t bytes[kKey18Bytes]{};

    uint8_t get_code(size_t i) const noexcept {
        return static_cast<uint8_t>((bytes[i >> 2] >> ((i & 3u) * 2u)) & 0x3u);
    }
    void set_code(size_t i, uint8_t code) noexcept {
        const uint32_t shift = static_cast<uint32_t>((i & 3u) * 2u);
        const uint8_t mask = static_cast<uint8_t>(0x3u << shift);
        bytes[i >> 2] = static_cast<uint8_t>((bytes[i >> 2] & ~mask) | ((code & 0x3u) << shift));
    }
    uint16_t get_scale_f16() const noexcept {
        return static_cast<uint16_t>(bytes[16]) |
               static_cast<uint16_t>(static_cast<uint16_t>(bytes[17]) << 8);
    }
    void set_scale_f16(uint16_t h) noexcept {
        bytes[16] = static_cast<uint8_t>(h & 0xFFu);
        bytes[17] = static_cast<uint8_t>((h >> 8) & 0xFFu);
    }
};
static_assert(sizeof(Raw2bKey18B) == 18u, "Raw2bKey18B must be exactly 18 bytes");

// Strict fail-closed Parseval eligibility gate (KILL on RoPE layers!)
enum class ParsevalRejectReason : uint8_t {
    None                    = 0,
    RejectRoPEParsevalBreak = 1,
    RejectInvalidDim        = 2,
    RejectInvalidPages      = 3,
    RejectNullInput         = 4
};

struct ParsevalEligibility {
    bool                 eligible   = false;
    ParsevalRejectReason reason     = ParsevalRejectReason::None;
    const char*          reason_str = "none";
};

inline constexpr ParsevalEligibility check_parseval_eligibility(
    bool is_rope,
    size_t head_dim,
    size_t num_pages,
    const void* q_ptr,
    const void* keys_ptr) noexcept
{
    if (is_rope) {
        return {false, ParsevalRejectReason::RejectRoPEParsevalBreak,
                "RejectRoPEParsevalBreak"};
    }
    if (head_dim != kHeadDim) {
        return {false, ParsevalRejectReason::RejectInvalidDim,
                "RejectInvalidDim"};
    }
    if (num_pages == 0u) {
        return {false, ParsevalRejectReason::RejectInvalidPages,
                "RejectInvalidPages"};
    }
    if (q_ptr == nullptr || keys_ptr == nullptr) {
        return {false, ParsevalRejectReason::RejectNullInput,
                "RejectNullInput"};
    }
    return {true, ParsevalRejectReason::None, "none"};
}

// Compression & transform savings metrics (exact H180A accounting)
struct ParsevalSavingsMetrics {
    double compression_ratio_27b    = 0.0;  // 128 / 27 = 4.7407x
    double vgpr_reduction_2b_scale  = 0.0;  // 32.0 / 4.5 = 7.1111x
    double vgpr_reduction_27b_total = 0.0;  // 32.0 / 6.75 = 4.7407x
    size_t num_keys                 = 0u;   // 64 * P
    size_t saved_key_inv_xforms     = 0u;   // 64 * P
    size_t xform_ratio              = 0u;   // 64 * P (1 q xform vs 64*P key xforms)
};

inline constexpr ParsevalSavingsMetrics compute_parseval_savings(size_t num_pages) noexcept {
    const size_t n_keys = kKeysPerPage * num_pages;
    return {
        static_cast<double>(kFp16KeyBytes) / static_cast<double>(kKey27Bytes),
        kFp16KeyVgprs / kPacked2bScaleVgprs,
        kFp16KeyVgprs / kPacked27bVgprs,
        n_keys,
        n_keys,
        n_keys
    };
}

// Exact orthonormal Sylvester WHT-64 butterfly: (1/8) * H_64
inline void wht64_inplace_f64(std::array<double, kHeadDim>& x) noexcept {
    for (size_t stride = 1u; stride < kHeadDim; stride <<= 1) {
        for (size_t base = 0u; base < kHeadDim; base += (stride << 1)) {
            for (size_t j = 0u; j < stride; ++j) {
                const double a = x[base + j];
                const double b = x[base + j + stride];
                x[base + j]          = a + b;
                x[base + j + stride] = a - b;
            }
        }
    }
    for (size_t i = 0u; i < kHeadDim; ++i) {
        x[i] *= kWht64NormScale;
    }
}

inline void wht64_inplace_f32(std::array<float, kHeadDim>& x) noexcept {
    for (size_t stride = 1u; stride < kHeadDim; stride <<= 1) {
        for (size_t base = 0u; base < kHeadDim; base += (stride << 1)) {
            for (size_t j = 0u; j < stride; ++j) {
                const float a = x[base + j];
                const float b = x[base + j + stride];
                x[base + j]          = a + b;
                x[base + j + stride] = a - b;
            }
        }
    }
    for (size_t i = 0u; i < kHeadDim; ++i) {
        x[i] *= kWht64NormScaleF32;
    }
}

inline double dot_f64(const std::array<double, kHeadDim>& a,
                      const std::array<double, kHeadDim>& b) noexcept {
    double acc = 0.0;
    for (size_t i = 0u; i < kHeadDim; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

inline float dot_f32(const std::array<float, kHeadDim>& a,
                     const std::array<float, kHeadDim>& b) noexcept {
    float acc = 0.0f;
    for (size_t i = 0u; i < kHeadDim; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

// ---- RoPE operator & exact commutator break proof (H180A kill guard) ----
inline std::array<double, kHeadDim> apply_rope_64_f64(
    const std::array<double, kHeadDim>& x,
    int pos,
    double theta_base = 10000.0) noexcept
{
    std::array<double, kHeadDim> y{};
    constexpr size_t kHalf = kHeadDim / 2u;
    for (size_t i = 0u; i < kHalf; ++i) {
        const double inv_freq = std::pow(theta_base, -2.0 * static_cast<double>(i) /
                                                     static_cast<double>(kHeadDim));
        const double angle = static_cast<double>(pos) * inv_freq;
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        const double x0 = x[2u * i];
        const double x1 = x[2u * i + 1u];
        y[2u * i]      = c * x0 - s * x1;
        y[2u * i + 1u] = s * x0 + c * x1;
    }
    return y;
}

// Exact Frobenius commutator norm: ||[H_64, R_pos]||_F / ||R_pos||_F
inline double compute_wht64_rope_commutator_rel_err(
    int pos,
    double theta_base = 10000.0) noexcept
{
    double comm_sq = 0.0;
    const double r_frob_sq = static_cast<double>(kHeadDim);  // orthogonal 64x64 => ||R||_F = sqrt(64)
    for (size_t col = 0u; col < kHeadDim; ++col) {
        std::array<double, kHeadDim> e{};
        e[col] = 1.0;

        // Term 1: H * (R * e_col)
        auto re = apply_rope_64_f64(e, pos, theta_base);
        wht64_inplace_f64(re);

        // Term 2: R * (H * e_col)
        auto he = e;
        wht64_inplace_f64(he);
        auto rhe = apply_rope_64_f64(he, pos, theta_base);

        for (size_t row = 0u; row < kHeadDim; ++row) {
            const double d = re[row] - rhe[row];
            comm_sq += d * d;
        }
    }
    return std::sqrt(comm_sq / r_frob_sq);
}

// Measures relative dot-product error when attempting WHT-64 fusion on RoPE'd q, k
inline double compute_rope_parseval_dot_rel_err(
    const std::array<double, kHeadDim>& q,
    const std::array<double, kHeadDim>& k,
    int pos_q,
    int pos_k,
    bool rotate_q_after_wht = true,
    double theta_base = 10000.0) noexcept
{
    const auto q_rope = apply_rope_64_f64(q, pos_q, theta_base);
    const auto k_rope = apply_rope_64_f64(k, pos_k, theta_base);
    const double ref_dot = dot_f64(q_rope, k_rope);

    // Erroneously fused transform-domain evaluation:
    // H*k is stored without pos; rotating in WHT domain (or skipping rot) fails iff pos_q != pos_k
    auto hk = k;
    wht64_inplace_f64(hk);
    auto hq = q;
    wht64_inplace_f64(hq);
    double approx_dot = 0.0;
    if (rotate_q_after_wht) {
        const auto hq_rel = apply_rope_64_f64(hq, pos_q - pos_k, theta_base);
        approx_dot = dot_f64(hq_rel, hk);
    } else {
        approx_dot = dot_f64(hq, hk);
    }
    const double denom = std::max(std::abs(ref_dot), 1e-12);
    return std::abs(approx_dot - ref_dot) / denom;
}

// ---- Transform-domain 2-bit + 3 FP16 salient outlier encoder / dot ----
inline Wht64Key27B encode_wht64_key_27b(
    const std::array<float, kHeadDim>& k_spatial,
    bool enable_outliers = true) noexcept
{
    std::array<float, kHeadDim> kw = k_spatial;
    wht64_inplace_f32(kw);

    // Deterministic top-3 outlier selection by |kw[i]| (tie-break: lowest index)
    std::array<uint8_t, kNumOutliers> top_idx = {0u, 1u, 2u};
    std::array<uint8_t, kHeadDim> is_outlier{};
    if (enable_outliers) {
        std::array<uint8_t, kHeadDim> order{};
        for (size_t i = 0u; i < kHeadDim; ++i) order[i] = static_cast<uint8_t>(i);
        std::partial_sort(
            order.begin(),
            order.begin() + static_cast<ptrdiff_t>(kNumOutliers),
            order.end(),
            [&kw](uint8_t a, uint8_t b) {
                const float aa = std::fabs(kw[a]);
                const float ab = std::fabs(kw[b]);
                if (aa != ab) return aa > ab;
                return a < b;
            });
        for (size_t m = 0u; m < kNumOutliers; ++m) {
            top_idx[m] = order[m];
            is_outlier[order[m]] = 1u;
        }
    }

    // RMS of non-outlier coordinates drives optimal Gaussian Lloyd-Max 2-bit scale
    double sum_sq = 0.0;
    size_t count = 0u;
    for (size_t i = 0u; i < kHeadDim; ++i) {
        if (!is_outlier[i]) {
            const double v = static_cast<double>(kw[i]);
            sum_sq += v * v;
            ++count;
        }
    }
    const float rms = (count > 0u) ? static_cast<float>(std::sqrt(sum_sq / static_cast<double>(count))) : 0.0f;
    const uint16_t scale_f16 = fp32_to_fp16(rms);
    const float scale = fp16_to_fp32(scale_f16);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    Wht64Key27B out{};
    out.set_scale_f16(scale_f16);
    for (size_t i = 0u; i < kHeadDim; ++i) {
        const float vn = kw[i] * inv_scale;
        out.set_code(i, static_cast<uint8_t>(quantize_lloyd_max_2b(vn)));
    }
    if (enable_outliers) {
        for (size_t m = 0u; m < kNumOutliers; ++m) {
            const uint8_t idx = top_idx[m];
            out.set_exc_idx(m, idx);
            out.set_exc_val_f16(m, fp32_to_fp16(kw[idx]));
        }
    } else {
        // Store 0-valued sentinel corrections at indices 0,1,2 matching their quantized value
        for (size_t m = 0u; m < kNumOutliers; ++m) {
            const uint8_t idx = static_cast<uint8_t>(m);
            const float q_deq = scale * kLloydMaxLevels2b[out.get_code(idx)];
            out.set_exc_idx(m, idx);
            out.set_exc_val_f16(m, fp32_to_fp16(q_deq));
        }
    }
    return out;
}

// Branch-free transform-domain fused dot product: 0 inverse key transforms!
inline float dot_wht64_key_27b(
    const std::array<float, kHeadDim>& q_wht,
    const Wht64Key27B& key) noexcept
{
    const float scale = fp16_to_fp32(key.get_scale_f16());
    float acc = 0.0f;
    for (size_t i = 0u; i < kHeadDim; ++i) {
        acc += q_wht[i] * kLloydMaxLevels2b[key.get_code(i)];
    }
    float dot = scale * acc;
    for (size_t m = 0u; m < kNumOutliers; ++m) {
        const uint8_t idx = key.get_exc_idx(m) & 63u;
        const float exc_val = fp16_to_fp32(key.get_exc_val_f16(m));
        const float q_deq = scale * kLloydMaxLevels2b[key.get_code(idx)];
        dot += q_wht[idx] * (exc_val - q_deq);
    }
    return dot;
}

inline Raw2bKey18B encode_raw_2b_key_18b(
    const std::array<float, kHeadDim>& k_spatial) noexcept
{
    double sum_sq = 0.0;
    for (size_t i = 0u; i < kHeadDim; ++i) {
        const double v = static_cast<double>(k_spatial[i]);
        sum_sq += v * v;
    }
    const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(kHeadDim)));
    const uint16_t scale_f16 = fp32_to_fp16(rms);
    const float scale = fp16_to_fp32(scale_f16);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    Raw2bKey18B out{};
    out.set_scale_f16(scale_f16);
    for (size_t i = 0u; i < kHeadDim; ++i) {
        out.set_code(i, static_cast<uint8_t>(quantize_lloyd_max_2b(k_spatial[i] * inv_scale)));
    }
    return out;
}

inline float dot_raw_2b_key_18b(
    const std::array<float, kHeadDim>& q_spatial,
    const Raw2bKey18B& key) noexcept
{
    const float scale = fp16_to_fp32(key.get_scale_f16());
    float acc = 0.0f;
    for (size_t i = 0u; i < kHeadDim; ++i) {
        acc += q_spatial[i] * kLloydMaxLevels2b[key.get_code(i)];
    }
    return scale * acc;
}

// Fail-closed multi-page NoPE-DSA Q·K^T scorer (transforms q ONCE, dots 64*P keys)
inline ParsevalEligibility score_pages_parseval_wht64_nope(
    bool is_rope,
    const std::array<float, kHeadDim>* q_spatial,
    const Wht64Key27B* keys,
    size_t num_pages,
    float* out_logits) noexcept
{
    const auto elig = check_parseval_eligibility(is_rope, kHeadDim, num_pages, q_spatial, keys);
    if (!elig.eligible) return elig;
    if (out_logits == nullptr) {
        return {false, ParsevalRejectReason::RejectNullInput, "RejectNullInput"};
    }
    std::array<float, kHeadDim> q_wht = *q_spatial;
    wht64_inplace_f32(q_wht);
    const size_t total_keys = num_pages * kKeysPerPage;
    for (size_t k = 0u; k < total_keys; ++k) {
        out_logits[k] = dot_wht64_key_27b(q_wht, keys[k]);
    }
    return elig;
}

// ============================================================================
// Pillar 2: V24-B Range-Reduced Remez deg 5/7 exp(-x), Even Remez deg 6 SiLU,
//           and Wide-Tail Unreduced Pade [3/4] / [4/4] exp(-x) on [0, 16]
// ============================================================================

inline constexpr double kLn2F64    = 0.69314718055994530941723212145818;
inline constexpr float  kLog2EF32  = 1.44269504088896340736f;
// Cody-Waite split of ln(2) in FP32 (kLn2HiF32 exact to top 16 mantissa bits)
inline constexpr float  kLn2HiF32  = 0.693145751953125f;          // 0x3f317200
inline constexpr float  kLn2LoF32  = 1.428606765330187045e-06f;   // ln(2) - kLn2HiF32

// Exact Remez minimax deg 5 for exp(-r) on [0, ln(2)] (E_max = 5.344459e-08)
inline constexpr std::array<double, 6> kExpRemez5F64 = {
     9.99999946555413339818e-01,
    -9.99994354816524858083e-01,
     4.99903238659985038420e-01,
    -1.66057036670917446310e-01,
     3.99097338844335808447e-02,
    -5.92634115554676945310e-03
};
inline constexpr std::array<float, 6> kExpRemez5F32 = {
     9.99999946555413339818e-01f,
    -9.99994354816524858083e-01f,
     4.99903238659985038420e-01f,
    -1.66057036670917446310e-01f,
     3.99097338844335808447e-02f,
    -5.92634115554676945310e-03f
};

// Exact Remez minimax deg 7 for exp(-r) on [0, ln(2)] (E_max = 2.862384e-11)
inline constexpr std::array<double, 8> kExpRemez7F64 = {
     9.99999999971376158933e-01,
    -9.99999994662392132345e-01,
     4.99999836626876779993e-01,
    -1.66664758773022982424e-01,
     4.16556913306392131943e-02,
    -8.29884376752731610638e-03,
     1.32810313831060898438e-03,
    -1.40885168002934553181e-04
};
inline constexpr std::array<float, 8> kExpRemez7F32 = {
     9.99999999971376158933e-01f,
    -9.99999994662392132345e-01f,
     4.99999836626876779993e-01f,
    -1.66664758773022982424e-01f,
     4.16556913306392131943e-02f,
    -8.29884376752731610638e-03f,
     1.32810313831060898438e-03f,
    -1.40885168002934553181e-04f
};

// Exact even-reduced Remez minimax deg 6 for SiLU(x) = 0.5*x + P_3(x^2) on [-6, 6]
// (E_max = 3.872405e-02, 5 VALU ops, 0 SFU ops!)
inline constexpr std::array<double, 4> kSiluEvenRemez6UF64 = {
     3.87240532828264222724e-02,
     1.92883984348892041470e-01,
    -5.70958677963711694425e-03,
     7.37518280801993617288e-05
};
inline constexpr std::array<float, 4> kSiluEvenRemez6UF32 = {
     3.87240532828264222724e-02f,
     1.92883984348892041470e-01f,
    -5.70958677963711694425e-03f,
     7.37518280801993617288e-05f
};

// Exact Pade [3/4] for exp(-x): P = [1, -3/7, 1/14, -1/210], Q = [1, 4/7, 1/7, 2/105, 1/840]
inline constexpr std::array<double, 4> kExpPade34NumF64 = {
     1.0,
    -3.0 / 7.0,
     1.0 / 14.0,
    -1.0 / 210.0
};
inline constexpr std::array<double, 5> kExpPade34DenF64 = {
     1.0,
     4.0 / 7.0,
     1.0 / 7.0,
     2.0 / 105.0,
     1.0 / 840.0
};

// Exact Pade [4/4] for exp(-x): P = [1, -1/2, 3/28, -1/84, 1/1680], Q = [1, 1/2, 3/28, 1/84, 1/1680]
inline constexpr std::array<double, 5> kExpPade44NumF64 = {
     1.0,
    -1.0 / 2.0,
     3.0 / 28.0,
    -1.0 / 84.0,
     1.0 / 1680.0
};
inline constexpr std::array<double, 5> kExpPade44DenF64 = {
     1.0,
     1.0 / 2.0,
     3.0 / 28.0,
     1.0 / 84.0,
     1.0 / 1680.0
};

// Zero-SFU IEEE-754 power-of-two scaling: 2^(-k) for 0 <= k <= 126
inline float ldexp_neg_k_zero_sfu_f32(float x, int k) noexcept {
    if (k >= 127) return 0.0f;
    if (k < -126) return std::numeric_limits<float>::infinity();
    const uint32_t pow2_bits = static_cast<uint32_t>(127 - k) << 23;
    float pow2 = 0.0f;
    std::memcpy(&pow2, &pow2_bits, sizeof(pow2));
    return x * pow2;
}

// Range-reduced exp(-x) on [0, 8] (valid up to [0, 88]) — Remez deg 5, 0 SFU
inline float exp_neg_remez5_f32(float x) noexcept {
    const float kf_raw = std::floor(x * kLog2EF32);
    int k = static_cast<int>(kf_raw);
    float r = std::fma(-kf_raw, kLn2HiF32, x);
    r = std::fma(-kf_raw, kLn2LoF32, r);
    // Guard tiny rounding drift at bin boundaries
    if (r < 0.0f) {
        r += kLn2HiF32 + kLn2LoF32;
        --k;
    }
    const auto& c = kExpRemez5F32;
    float p = c[5];
    p = std::fma(p, r, c[4]);
    p = std::fma(p, r, c[3]);
    p = std::fma(p, r, c[2]);
    p = std::fma(p, r, c[1]);
    p = std::fma(p, r, c[0]);
    return ldexp_neg_k_zero_sfu_f32(p, k);
}

// Range-reduced exp(-x) on [0, 8] (valid up to [0, 88]) — Remez deg 7, 0 SFU
inline float exp_neg_remez7_f32(float x) noexcept {
    const float kf_raw = std::floor(x * kLog2EF32);
    int k = static_cast<int>(kf_raw);
    float r = std::fma(-kf_raw, kLn2HiF32, x);
    r = std::fma(-kf_raw, kLn2LoF32, r);
    if (r < 0.0f) {
        r += kLn2HiF32 + kLn2LoF32;
        --k;
    }
    const auto& c = kExpRemez7F32;
    float p = c[7];
    p = std::fma(p, r, c[6]);
    p = std::fma(p, r, c[5]);
    p = std::fma(p, r, c[4]);
    p = std::fma(p, r, c[3]);
    p = std::fma(p, r, c[2]);
    p = std::fma(p, r, c[1]);
    p = std::fma(p, r, c[0]);
    return ldexp_neg_k_zero_sfu_f32(p, k);
}

// Even-reduced Remez deg 6 SiLU(x) on [-6, 6]: EXACTLY 5 VALU ops, 0 SFU ops!
inline float silu_remez6_even_f32(float x) noexcept {
    const auto& c = kSiluEvenRemez6UF32;
    const float u = x * x;                        // op 1: MUL
    float p = std::fma(c[3], u, c[2]);            // op 2: FMA
    p = std::fma(p, u, c[1]);                     // op 3: FMA
    p = std::fma(p, u, c[0]);                     // op 4: FMA
    return std::fma(0.5f, x, p);                  // op 5: FMA
}

// Unreduced wide-tail Pade [3/4] for exp(-x) on [0, 16] (0 real poles!)
inline double exp_neg_pade34_f64(double x) noexcept {
    const auto& p = kExpPade34NumF64;
    const auto& q = kExpPade34DenF64;
    const double num = ((p[3] * x + p[2]) * x + p[1]) * x + p[0];
    const double den = (((q[4] * x + q[3]) * x + q[2]) * x + q[1]) * x + q[0];
    return num / den;
}

inline float exp_neg_pade34_f32(float x) noexcept {
    return static_cast<float>(exp_neg_pade34_f64(static_cast<double>(x)));
}

// Unreduced Pade [4/4] for exp(-x) on [0, 8] (0 real poles!)
inline double exp_neg_pade44_f64(double x) noexcept {
    const auto& p = kExpPade44NumF64;
    const auto& q = kExpPade44DenF64;
    const double num = (((p[4] * x + p[3]) * x + p[2]) * x + p[1]) * x + p[0];
    const double den = (((q[4] * x + q[3]) * x + q[2]) * x + q[1]) * x + q[0];
    return num / den;
}

// Exact FP32 ULP distance (ordered integer mapping)
inline uint64_t fp32_ulp_diff(float a, float b) noexcept {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<uint64_t>::max();
    int32_t ia = 0;
    int32_t ib = 0;
    std::memcpy(&ia, &a, sizeof(ia));
    std::memcpy(&ib, &b, sizeof(ib));
    if (ia < 0) ia = static_cast<int32_t>(0x80000000u - static_cast<uint32_t>(ia));
    if (ib < 0) ib = static_cast<int32_t>(0x80000000u - static_cast<uint32_t>(ib));
    const int64_t d = static_cast<int64_t>(ia) - static_cast<int64_t>(ib);
    return static_cast<uint64_t>(d < 0 ? -d : d);
}

// Runtime polynomial evaluator (Horner)
inline double eval_poly_f64(const std::vector<double>& coeffs, double x) noexcept {
    double acc = 0.0;
    for (size_t i = coeffs.size(); i > 0u; --i) {
        acc = std::fma(acc, x, coeffs[i - 1u]);
    }
    return acc;
}

// Linear system solver (partial-pivoting Gaussian elimination) for Remez exchange
inline bool solve_linear_system_f64(
    std::vector<std::vector<double>> A,
    std::vector<double> b,
    std::vector<double>& x_out)
{
    const size_t n = b.size();
    if (n == 0u || A.size() != n) return false;
    for (size_t col = 0u; col < n; ++col) {
        size_t piv = col;
        double best = std::fabs(A[col][col]);
        for (size_t r = col + 1u; r < n; ++r) {
            const double v = std::fabs(A[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < 1e-30) return false;
        if (piv != col) {
            std::swap(A[col], A[piv]);
            std::swap(b[col], b[piv]);
        }
        const double inv_p = 1.0 / A[col][col];
        for (size_t j = col; j < n; ++j) A[col][j] *= inv_p;
        b[col] *= inv_p;
        for (size_t r = 0u; r < n; ++r) {
            if (r == col) continue;
            const double f = A[r][col];
            if (f == 0.0) continue;
            for (size_t j = col; j < n; ++j) A[r][j] -= f * A[col][j];
            b[r] -= f * b[col];
        }
    }
    x_out = std::move(b);
    return true;
}

struct RemezEquioscillationReport {
    bool   passed              = false;
    size_t num_extrema         = 0u;
    bool   strict_alternation  = false;
    double max_abs_err         = 0.0;
    double min_extremum_abs    = 0.0;
    double spread              = 0.0;
};

// Verifies Chebyshev equioscillation theorem for polynomial coeffs on [a, b]
inline RemezEquioscillationReport verify_equioscillation_f64(
    const std::function<double(double)>& f,
    const std::vector<double>& coeffs,
    double a,
    double b,
    size_t grid_samples = 4000u,
    double spread_tol = 1e-11)
{
    RemezEquioscillationReport rep{};
    if (coeffs.empty() || !(b > a) || grid_samples < 32u) return rep;
    const size_t expected_ext = coeffs.size() + 1u;  // deg + 2 extrema

    std::vector<double> xs(grid_samples + 1u);
    std::vector<double> errs(grid_samples + 1u);
    const double h = (b - a) / static_cast<double>(grid_samples);
    for (size_t i = 0u; i <= grid_samples; ++i) {
        const double x = a + h * static_cast<double>(i);
        xs[i] = x;
        errs[i] = f(x) - eval_poly_f64(coeffs, x);
    }

    auto refine_ext = [&](double x0, double sgn) -> double {
        double l = std::max(a, x0 - h);
        double r = std::min(b, x0 + h);
        constexpr double kPhi = 0.6180339887498948482;
        for (int it = 0; it < 48; ++it) {
            const double m1 = r - kPhi * (r - l);
            const double m2 = l + kPhi * (r - l);
            const double e1 = sgn * (f(m1) - eval_poly_f64(coeffs, m1));
            const double e2 = sgn * (f(m2) - eval_poly_f64(coeffs, m2));
            if (e1 > e2) r = m2;
            else         l = m1;
        }
        const double xm = 0.5 * (l + r);
        return f(xm) - eval_poly_f64(coeffs, xm);
    };

    struct Ext { double x; double e; };
    std::vector<Ext> exts;
    for (size_t i = 0u; i <= grid_samples; ++i) {
        if (i == 0u) {
            if (std::fabs(errs[0]) >= std::fabs(errs[1])) exts.push_back({a, errs[0]});
        } else if (i == grid_samples) {
            if (std::fabs(errs[grid_samples]) >= std::fabs(errs[grid_samples - 1u])) {
                exts.push_back({b, errs[grid_samples]});
            }
        } else {
            const bool is_max = (errs[i] >= errs[i - 1u] && errs[i] >= errs[i + 1u] && errs[i] > 0.0);
            const bool is_min = (errs[i] <= errs[i - 1u] && errs[i] <= errs[i + 1u] && errs[i] < 0.0);
            if (is_max || is_min) {
                const double sgn = is_max ? 1.0 : -1.0;
                exts.push_back({xs[i], refine_ext(xs[i], sgn)});
            }
        }
    }

    // Merge consecutive same-sign extrema keeping the larger magnitude
    std::vector<Ext> filtered;
    for (const auto& ex : exts) {
        if (filtered.empty()) {
            filtered.push_back(ex);
        } else if ((ex.e > 0.0) == (filtered.back().e > 0.0)) {
            if (std::fabs(ex.e) > std::fabs(filtered.back().e)) filtered.back() = ex;
        } else {
            filtered.push_back(ex);
        }
    }

    rep.num_extrema = filtered.size();
    rep.strict_alternation = (filtered.size() >= expected_ext);
    for (size_t i = 1u; i < filtered.size(); ++i) {
        if ((filtered[i].e > 0.0) == (filtered[i - 1u].e > 0.0)) {
            rep.strict_alternation = false;
        }
    }
    if (!filtered.empty()) {
        double mx = 0.0;
        double mn = std::numeric_limits<double>::infinity();
        for (const auto& ex : filtered) {
            const double ae = std::fabs(ex.e);
            if (ae > mx) mx = ae;
            if (ae < mn) mn = ae;
        }
        rep.max_abs_err = mx;
        rep.min_extremum_abs = mn;
        rep.spread = mx - mn;
    }
    rep.passed = (rep.num_extrema == expected_ext) &&
                 rep.strict_alternation &&
                 (rep.spread <= spread_tol);
    return rep;
}

// Runtime Remez exchange algorithm in double precision (self-contained oracle)
inline bool remez_exchange_f64(
    const std::function<double(double)>& f,
    double a,
    double b,
    size_t deg,
    std::vector<double>& coeffs_out,
    double& max_err_out,
    size_t max_iters = 25u,
    size_t grid_samples = 1600u)
{
    const size_t n = deg + 2u;
    std::vector<double> xs(n);
    constexpr double kPi = 3.1415926535897932384626433832795;
    for (size_t i = 0u; i < n; ++i) {
        xs[i] = 0.5 * (a + b) - 0.5 * (b - a) *
                std::cos(kPi * static_cast<double>(i) / static_cast<double>(n - 1u));
    }
    xs[0] = a;
    xs[n - 1u] = b;

    const double h = (b - a) / static_cast<double>(grid_samples);
    constexpr double kPhi = 0.6180339887498948482;

    for (size_t iter = 0u; iter < max_iters; ++iter) {
        std::vector<std::vector<double>> A(n, std::vector<double>(n, 0.0));
        std::vector<double> rhs(n, 0.0);
        for (size_t i = 0u; i < n; ++i) {
            double p = 1.0;
            for (size_t k = 0u; k <= deg; ++k) {
                A[i][k] = p;
                p *= xs[i];
            }
            A[i][n - 1u] = (i % 2u == 0u) ? 1.0 : -1.0;
            rhs[i] = f(xs[i]);
        }
        std::vector<double> sol;
        if (!solve_linear_system_f64(std::move(A), std::move(rhs), sol)) return false;
        coeffs_out.assign(sol.begin(), sol.begin() + static_cast<ptrdiff_t>(deg + 1u));

        std::vector<double> errs(grid_samples + 1u);
        for (size_t i = 0u; i <= grid_samples; ++i) {
            const double x = a + h * static_cast<double>(i);
            errs[i] = f(x) - eval_poly_f64(coeffs_out, x);
        }

        struct Ext { double x; double e; };
        std::vector<Ext> exts;
        for (size_t i = 0u; i <= grid_samples; ++i) {
            if (i == 0u) {
                if (std::fabs(errs[0]) >= std::fabs(errs[1])) exts.push_back({a, errs[0]});
            } else if (i == grid_samples) {
                if (std::fabs(errs[grid_samples]) >= std::fabs(errs[grid_samples - 1u])) {
                    exts.push_back({b, errs[grid_samples]});
                }
            } else {
                const bool is_max = (errs[i] >= errs[i - 1u] && errs[i] >= errs[i + 1u] && errs[i] > 0.0);
                const bool is_min = (errs[i] <= errs[i - 1u] && errs[i] <= errs[i + 1u] && errs[i] < 0.0);
                if (is_max || is_min) {
                    const double sgn = is_max ? 1.0 : -1.0;
                    double l = a + h * static_cast<double>(i - 1u);
                    double r = a + h * static_cast<double>(i + 1u);
                    for (int it = 0; it < 40; ++it) {
                        const double m1 = r - kPhi * (r - l);
                        const double m2 = l + kPhi * (r - l);
                        if (sgn * (f(m1) - eval_poly_f64(coeffs_out, m1)) >
                            sgn * (f(m2) - eval_poly_f64(coeffs_out, m2))) {
                            r = m2;
                        } else {
                            l = m1;
                        }
                    }
                    const double xm = 0.5 * (l + r);
                    exts.push_back({xm, f(xm) - eval_poly_f64(coeffs_out, xm)});
                }
            }
        }

        std::vector<Ext> filtered;
        for (const auto& ex : exts) {
            if (filtered.empty()) {
                filtered.push_back(ex);
            } else if ((ex.e > 0.0) == (filtered.back().e > 0.0)) {
                if (std::fabs(ex.e) > std::fabs(filtered.back().e)) filtered.back() = ex;
            } else {
                filtered.push_back(ex);
            }
        }
        while (filtered.size() > n) {
            size_t min_idx = 0u;
            for (size_t i = 1u; i < filtered.size(); ++i) {
                if (std::fabs(filtered[i].e) < std::fabs(filtered[min_idx].e)) min_idx = i;
            }
            filtered.erase(filtered.begin() + static_cast<ptrdiff_t>(min_idx));
        }
        if (filtered.size() == n) {
            for (size_t i = 0u; i < n; ++i) xs[i] = filtered[i].x;
        }
        double mx = 0.0;
        double mn = std::numeric_limits<double>::infinity();
        for (const auto& ex : filtered) {
            const double ae = std::fabs(ex.e);
            if (ae > mx) mx = ae;
            if (ae < mn) mn = ae;
        }
        max_err_out = mx;
        if ((mx - mn) < 1e-15) break;
    }
    return true;
}

}  // namespace w149a
}  // namespace nemochonk
}  // namespace hf
