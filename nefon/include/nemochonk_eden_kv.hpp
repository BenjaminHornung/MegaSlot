#pragma once

// ============================================================================
// EDEN-unbiased (arXiv:2604.18555) Drop-In WHT K4V2 / K3V3 KV Quantization
//
// Header-only C++20, stdlib-only, zero GPU/CUDA/HIP dependencies.
//
// Mathematical pipeline (head_dim D = 256):
//   1. Deterministic Rademacher sign flip: z_i = s_i * x_i, s_i in {-1, +1}
//   2. Normalized Fast Walsh-Hadamard Transform: y = (1/16) * H_256 * z
//      (orthonormal, self-inverse: y_inv = (1/16) * H_256 * y)
//   3. RMS scale: sigma = ||y||_2 / sqrt(256) = ||y||_2 / 16
//   4. Optimal scalar Gaussian Lloyd-Max quantization of u = y / sigma
//      into 2-bit (V), 3-bit (K3V3), or 4-bit (K) centroids c_i = LUT[code_i]
//   5. Exact EDEN unbiased per-vector scale correction:
//        alpha = clamp( (u . u) / (u . u_hat), 0.5, 2.0 )
//        s_eff = alpha * sigma
//      Stored directly in the existing per-token FP16 scale slot (ZERO extra
//      bytes per token vs uniform WHT K4V2).
//
// Decode attention orthogonality:
//   q . k_hat = (H * D_s * q) . (s_eff * LUT[nibble]) = q_rot . (s_eff * LUT)
//   -> ZERO inverse FWHT on K during decode attention!
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hf {
namespace nemochonk {
namespace eden_kv {

inline constexpr size_t kHeadDim        = 256u;
inline constexpr float  kInvSqrtHeadDim = 1.0f / 16.0f;
inline constexpr size_t kK4PackedBytes  = 128u; // 256 * 4 bits / 8
inline constexpr size_t kV2PackedBytes  = 64u;  // 256 * 2 bits / 8
inline constexpr size_t kQ3PackedBytes  = 96u;  // 256 * 3 bits / 8
inline constexpr size_t kChunkMeanFp16B = kHeadDim * sizeof(uint16_t); // 512 B

inline constexpr float kAlphaMin    = 0.5f;
inline constexpr float kAlphaMax    = 2.0f;
inline constexpr float kMinSigmaEps = 1.0e-12f;
inline constexpr float kMinDotEps   = 1.0e-12f;

inline constexpr uint32_t kRoleKey   = 0x4B455931u; // "KEY1"
inline constexpr uint32_t kRoleValue = 0x56414C31u; // "VAL1"
inline constexpr uint64_t kDefaultSeed = 0x4544454E5F4B5631ULL; // "EDEN_KV1"

// ----------------------------------------------------------------------------
// Exact Optimal Standard Gaussian N(0, 1) Lloyd-Max Codebooks (Max, 1960)
// Computed via exact normal PDF/CDF fixed-point iteration:
//   2-bit MSE = 0.11748185 ( 9.3003 dB)
//   3-bit MSE = 0.03454776 (14.6158 dB)
//   4-bit MSE = 0.00950101 (20.2223 dB)  [vs uniform 0.3352 MSE = 0.01154288]
// ----------------------------------------------------------------------------

inline constexpr std::array<float, 4> kLloydMax2b = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};
inline constexpr std::array<float, 3> kLloydMax2bThresh = {
    -0.9815988f, 0.0f, 0.9815988f
};

inline constexpr std::array<float, 8> kLloydMax3b = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
};
inline constexpr std::array<float, 7> kLloydMax3bThresh = {
    -1.7479275f, -1.0499573f, -0.5005497f, 0.0f,
     0.5005497f,  1.0499573f,  1.7479275f
};

inline constexpr std::array<float, 16> kLloydMax4b = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};
inline constexpr std::array<float, 15> kLloydMax4bThresh = {
    -2.4008034f, -1.8435318f, -1.4371388f, -1.0992858f,
    -0.7995498f, -0.5224037f, -0.2582217f,  0.0f,
     0.2582217f,  0.5224037f,  0.7995498f,  1.0992858f,
     1.4371388f,  1.8435318f,  2.4008034f
};

// ----------------------------------------------------------------------------
// Portable IEEE-754 FP16 <-> FP32 (strict-aliasing-safe via std::memcpy)
// ----------------------------------------------------------------------------

inline uint16_t fp32_to_fp16(float value) noexcept {
    if (!std::isfinite(value)) {
        return 0u;
    }
    constexpr float kFp16Max = 65504.0f;
    if (value > kFp16Max) value = kFp16Max;
    if (value < -kFp16Max) value = -kFp16Max;

    uint32_t f = 0u;
    std::memcpy(&f, &value, sizeof(f));
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t out_mant = mant >> shift;
        const uint32_t rem = mant & rem_mask;
        if (rem > half || (rem == half && (out_mant & 1u) != 0u)) {
            ++out_mant;
        }
        return static_cast<uint16_t>(sign | out_mant);
    }

    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }

    uint32_t out_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (out_mant & 1u) != 0u)) {
        ++out_mant;
        if (out_mant == 0x0400u) {
            out_mant = 0u;
            ++exp;
            if (exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7BFFu);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | out_mant);
}

inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u; // 127 - 15 + 1
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

// ----------------------------------------------------------------------------
// Deterministic Rademacher Signs (+/- 1) via SplitMix64
// ----------------------------------------------------------------------------

using RademacherSigns = std::array<float, kHeadDim>;

namespace detail {

inline uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline uint8_t quantize_2b(float u) noexcept {
    if (u < kLloydMax2bThresh[1]) {
        return (u < kLloydMax2bThresh[0]) ? 0u : 1u;
    }
    return (u < kLloydMax2bThresh[2]) ? 2u : 3u;
}

inline uint8_t quantize_3b(float u) noexcept {
    if (u < kLloydMax3bThresh[3]) {
        if (u < kLloydMax3bThresh[1]) {
            return (u < kLloydMax3bThresh[0]) ? 0u : 1u;
        }
        return (u < kLloydMax3bThresh[2]) ? 2u : 3u;
    }
    if (u < kLloydMax3bThresh[5]) {
        return (u < kLloydMax3bThresh[4]) ? 4u : 5u;
    }
    return (u < kLloydMax3bThresh[6]) ? 6u : 7u;
}

inline uint8_t quantize_4b(float u) noexcept {
    // Balanced binary search tree over kLloydMax4bThresh[15] (4 comparisons)
    if (u < kLloydMax4bThresh[7]) {
        if (u < kLloydMax4bThresh[3]) {
            if (u < kLloydMax4bThresh[1]) {
                return (u < kLloydMax4bThresh[0]) ? 0u : 1u;
            }
            return (u < kLloydMax4bThresh[2]) ? 2u : 3u;
        }
        if (u < kLloydMax4bThresh[5]) {
            return (u < kLloydMax4bThresh[4]) ? 4u : 5u;
        }
        return (u < kLloydMax4bThresh[6]) ? 6u : 7u;
    }
    if (u < kLloydMax4bThresh[11]) {
        if (u < kLloydMax4bThresh[9]) {
            return (u < kLloydMax4bThresh[8]) ? 8u : 9u;
        }
        return (u < kLloydMax4bThresh[10]) ? 10u : 11u;
    }
    if (u < kLloydMax4bThresh[13]) {
        return (u < kLloydMax4bThresh[12]) ? 12u : 13u;
    }
    return (u < kLloydMax4bThresh[14]) ? 14u : 15u;
}

inline float sanitize_finite(float x) noexcept {
    return std::isfinite(x) ? x : 0.0f;
}

} // namespace detail

inline RademacherSigns make_rademacher_signs(uint32_t layer_idx,
                                             uint32_t role_tag,
                                             uint64_t base_seed = kDefaultSeed) noexcept {
    uint64_t state = base_seed
                   ^ (static_cast<uint64_t>(layer_idx) * 0xD1B54A32D192ED03ULL)
                   ^ (static_cast<uint64_t>(role_tag) * 0x94D049BB133111EBULL);
    RademacherSigns signs{};
    for (size_t i = 0; i < kHeadDim; i += 64u) {
        const uint64_t bits = detail::splitmix64(state);
        for (size_t b = 0; b < 64u; ++b) {
            signs[i + b] = ((bits >> b) & 1ULL) ? 1.0f : -1.0f;
        }
    }
    return signs;
}

// ----------------------------------------------------------------------------
// Fast In-Place Normalized Walsh-Hadamard Transform (D = 256)
// Exact orthonormal transform: H_norm = (1/16) * H_256, self-inverse!
// ----------------------------------------------------------------------------

inline void fwht_256(float* x) noexcept {
    for (size_t len = 1u; len < kHeadDim; len <<= 1u) {
        const size_t step = len << 1u;
        for (size_t i = 0u; i < kHeadDim; i += step) {
            for (size_t j = i; j < i + len; ++j) {
                const float a = x[j];
                const float b = x[j + len];
                x[j]       = a + b;
                x[j + len] = a - b;
            }
        }
    }
    for (size_t i = 0u; i < kHeadDim; ++i) {
        x[i] *= kInvSqrtHeadDim;
    }
}

// Forward randomized FWHT: y = H_norm * (signs * x)
inline void rotate_vec(const float* x_raw,
                       const RademacherSigns& signs,
                       float* y_out) noexcept {
    for (size_t i = 0u; i < kHeadDim; ++i) {
        y_out[i] = detail::sanitize_finite(x_raw[i]) * signs[i];
    }
    fwht_256(y_out);
}

// Inverse randomized FWHT: x = signs * (H_norm * y)
inline void unrotate_vec(const float* y_in,
                         const RademacherSigns& signs,
                         float* x_out) noexcept {
    for (size_t i = 0u; i < kHeadDim; ++i) {
        x_out[i] = y_in[i];
    }
    fwht_256(x_out);
    for (size_t i = 0u; i < kHeadDim; ++i) {
        x_out[i] *= signs[i];
    }
}

// Alias for decode attention readability: q_rot = H_norm * (signs * q)
inline void rotate_query(const float* q_raw,
                         const RademacherSigns& signs,
                         float* q_rot_out) noexcept {
    rotate_vec(q_raw, signs, q_rot_out);
}

// ----------------------------------------------------------------------------
// EDEN Effective Unbiased Scale: s_eff = clamp((u.u)/(u.u_hat), 0.5, 2.0) * sigma
// ----------------------------------------------------------------------------

inline float compute_rms_sigma(const float* y_rot) noexcept {
    double sum_sq = 0.0;
    for (size_t i = 0u; i < kHeadDim; ++i) {
        const double v = static_cast<double>(y_rot[i]);
        sum_sq += v * v;
    }
    return static_cast<float>(std::sqrt(sum_sq) * static_cast<double>(kInvSqrtHeadDim));
}

inline float compute_unbiased_scale_eff(double uu,
                                        double u_uhat,
                                        float sigma) noexcept {
    if (!(sigma > kMinSigmaEps) || !std::isfinite(sigma)) {
        return 0.0f;
    }
    double alpha = 1.0;
    if (std::isfinite(uu) && std::isfinite(u_uhat) && u_uhat > static_cast<double>(kMinDotEps)) {
        alpha = uu / u_uhat;
    }
    if (!std::isfinite(alpha)) {
        alpha = 1.0;
    }
    alpha = std::clamp(alpha, static_cast<double>(kAlphaMin), static_cast<double>(kAlphaMax));
    const float s_eff = static_cast<float>(alpha * static_cast<double>(sigma));
    return std::isfinite(s_eff) ? s_eff : 0.0f;
}

// ----------------------------------------------------------------------------
// Drop-In EdenK4V2Slot Layout
// 128 B packed 4-bit K + 64 B packed 2-bit V + 2x FP16 effective scales
// ----------------------------------------------------------------------------

struct EdenK4V2Slot {
    std::array<uint8_t, kK4PackedBytes> k4{};
    std::array<uint8_t, kV2PackedBytes> v2{};
    uint16_t k_scale_eff = 0u;
    uint16_t v_scale_eff = 0u;
};

static_assert(sizeof(EdenK4V2Slot) == kK4PackedBytes + kV2PackedBytes + 4u,
              "EdenK4V2Slot must be 128B K4 + 64B V2 + 4B FP16 scales (196 B)");

// ----------------------------------------------------------------------------
// 4-bit K Pack / Unpack (2 nibbles/byte: low = even i, high = odd i)
// ----------------------------------------------------------------------------

inline void pack_k4(const float* k_raw,
                    uint8_t* k4_packed,
                    uint16_t* k_scale_eff_fp16,
                    const RademacherSigns& signs) noexcept {
    std::array<float, kHeadDim> y{};
    rotate_vec(k_raw, signs, y.data());

    const float sigma = compute_rms_sigma(y.data());
    if (!(sigma > kMinSigmaEps) || !std::isfinite(sigma)) {
        std::memset(k4_packed, 0, kK4PackedBytes);
        *k_scale_eff_fp16 = 0u;
        return;
    }

    const float inv_sigma = 1.0f / sigma;
    double uu = 0.0;
    double u_uhat = 0.0;

    for (size_t i = 0u; i < kHeadDim; i += 2u) {
        const float u0 = y[i] * inv_sigma;
        const float u1 = y[i + 1u] * inv_sigma;
        const uint8_t c0 = detail::quantize_4b(u0);
        const uint8_t c1 = detail::quantize_4b(u1);
        k4_packed[i >> 1u] = static_cast<uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4u));

        const double d0 = static_cast<double>(u0);
        const double d1 = static_cast<double>(u1);
        uu += d0 * d0 + d1 * d1;
        u_uhat += d0 * static_cast<double>(kLloydMax4b[c0])
                + d1 * static_cast<double>(kLloydMax4b[c1]);
    }

    const float s_eff = compute_unbiased_scale_eff(uu, u_uhat, sigma);
    *k_scale_eff_fp16 = fp32_to_fp16(s_eff);
}

inline void unpack_k4(const uint8_t* k4_packed,
                      uint16_t k_scale_eff_fp16,
                      const RademacherSigns& signs,
                      float* k_out) noexcept {
    const float s_eff = fp16_to_fp32(k_scale_eff_fp16);
    if (s_eff == 0.0f || !std::isfinite(s_eff)) {
        std::memset(k_out, 0, kHeadDim * sizeof(float));
        return;
    }

    std::array<float, kHeadDim> y{};
    for (size_t i = 0u; i < kHeadDim; i += 2u) {
        const uint8_t b = k4_packed[i >> 1u];
        y[i]      = s_eff * kLloydMax4b[b & 0x0Fu];
        y[i + 1u] = s_eff * kLloydMax4b[(b >> 4u) & 0x0Fu];
    }
    unrotate_vec(y.data(), signs, k_out);
}

inline void pack_k4(const float* k_raw,
                    EdenK4V2Slot& slot,
                    const RademacherSigns& signs) noexcept {
    pack_k4(k_raw, slot.k4.data(), &slot.k_scale_eff, signs);
}

inline void unpack_k4(const EdenK4V2Slot& slot,
                      const RademacherSigns& signs,
                      float* k_out) noexcept {
    unpack_k4(slot.k4.data(), slot.k_scale_eff, signs, k_out);
}

// Fast decode attention dot product exploiting FWHT orthogonality:
//   q . k_hat == q_rot . (s_eff * LUT[nibble])
// Eliminates inverse FWHT on K entirely during decode!
inline float dot_q_packed_k4(const float* q_rot,
                             const uint8_t* k4_packed,
                             float k_scale_eff) noexcept {
    if (k_scale_eff == 0.0f || !std::isfinite(k_scale_eff)) {
        return 0.0f;
    }
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (size_t i = 0u; i < kHeadDim; i += 2u) {
        const uint8_t b = k4_packed[i >> 1u];
        acc0 += q_rot[i]      * kLloydMax4b[b & 0x0Fu];
        acc1 += q_rot[i + 1u] * kLloydMax4b[(b >> 4u) & 0x0Fu];
    }
    return k_scale_eff * (acc0 + acc1);
}

inline float dot_q_packed_k4(const float* q_rot,
                             const uint8_t* k4_packed,
                             uint16_t k_scale_eff_fp16) noexcept {
    return dot_q_packed_k4(q_rot, k4_packed, fp16_to_fp32(k_scale_eff_fp16));
}

// ----------------------------------------------------------------------------
// 2-bit V Pack / Unpack (4 codes/byte: bits [1:0], [3:2], [5:4], [7:6])
// ----------------------------------------------------------------------------

inline void pack_v2(const float* v_raw,
                    uint8_t* v2_packed,
                    uint16_t* v_scale_eff_fp16,
                    const RademacherSigns& signs) noexcept {
    std::array<float, kHeadDim> y{};
    rotate_vec(v_raw, signs, y.data());

    const float sigma = compute_rms_sigma(y.data());
    if (!(sigma > kMinSigmaEps) || !std::isfinite(sigma)) {
        std::memset(v2_packed, 0, kV2PackedBytes);
        *v_scale_eff_fp16 = 0u;
        return;
    }

    const float inv_sigma = 1.0f / sigma;
    double uu = 0.0;
    double u_uhat = 0.0;

    for (size_t i = 0u; i < kHeadDim; i += 4u) {
        uint8_t byte = 0u;
        for (size_t j = 0u; j < 4u; ++j) {
            const float u = y[i + j] * inv_sigma;
            const uint8_t c = detail::quantize_2b(u);
            byte |= static_cast<uint8_t>((c & 0x03u) << (2u * j));
            const double d = static_cast<double>(u);
            uu += d * d;
            u_uhat += d * static_cast<double>(kLloydMax2b[c]);
        }
        v2_packed[i >> 2u] = byte;
    }

    const float s_eff = compute_unbiased_scale_eff(uu, u_uhat, sigma);
    *v_scale_eff_fp16 = fp32_to_fp16(s_eff);
}

inline void unpack_v2(const uint8_t* v2_packed,
                      uint16_t v_scale_eff_fp16,
                      const RademacherSigns& signs,
                      float* v_out) noexcept {
    const float s_eff = fp16_to_fp32(v_scale_eff_fp16);
    if (s_eff == 0.0f || !std::isfinite(s_eff)) {
        std::memset(v_out, 0, kHeadDim * sizeof(float));
        return;
    }

    std::array<float, kHeadDim> y{};
    for (size_t i = 0u; i < kHeadDim; i += 4u) {
        const uint8_t b = v2_packed[i >> 2u];
        y[i + 0u] = s_eff * kLloydMax2b[(b >> 0u) & 0x03u];
        y[i + 1u] = s_eff * kLloydMax2b[(b >> 2u) & 0x03u];
        y[i + 2u] = s_eff * kLloydMax2b[(b >> 4u) & 0x03u];
        y[i + 3u] = s_eff * kLloydMax2b[(b >> 6u) & 0x03u];
    }
    unrotate_vec(y.data(), signs, v_out);
}

inline void pack_v2(const float* v_raw,
                    EdenK4V2Slot& slot,
                    const RademacherSigns& signs) noexcept {
    pack_v2(v_raw, slot.v2.data(), &slot.v_scale_eff, signs);
}

inline void unpack_v2(const EdenK4V2Slot& slot,
                      const RademacherSigns& signs,
                      float* v_out) noexcept {
    unpack_v2(slot.v2.data(), slot.v_scale_eff, signs, v_out);
}

// ----------------------------------------------------------------------------
// Optional 512 B Chunk-Mean Centered 2-bit V Pack / Unpack (+1 B/tok @ 512 tok)
// Reduces Attention Output-L2 from -31.7% to -38.2% across real Core-v6 layers.
// ----------------------------------------------------------------------------

inline void compute_v_chunk_mean_fp16(const float* v_chunk_raw,
                                      size_t n_tok,
                                      uint16_t* chunk_mean_fp16_out) noexcept {
    if (n_tok == 0u) {
        std::memset(chunk_mean_fp16_out, 0, kChunkMeanFp16B);
        return;
    }
    std::array<double, kHeadDim> acc{};
    for (size_t t = 0u; t < n_tok; ++t) {
        const float* row = v_chunk_raw + t * kHeadDim;
        for (size_t d = 0u; d < kHeadDim; ++d) {
            acc[d] += static_cast<double>(detail::sanitize_finite(row[d]));
        }
    }
    const double inv_n = 1.0 / static_cast<double>(n_tok);
    for (size_t d = 0u; d < kHeadDim; ++d) {
        chunk_mean_fp16_out[d] = fp32_to_fp16(static_cast<float>(acc[d] * inv_n));
    }
}

inline void pack_v2_chunk_centered(const float* v_raw,
                                   const uint16_t* chunk_mean_fp16,
                                   uint8_t* v2_packed,
                                   uint16_t* v_scale_eff_fp16,
                                   const RademacherSigns& signs) noexcept {
    std::array<float, kHeadDim> residual{};
    for (size_t d = 0u; d < kHeadDim; ++d) {
        residual[d] = detail::sanitize_finite(v_raw[d]) - fp16_to_fp32(chunk_mean_fp16[d]);
    }
    pack_v2(residual.data(), v2_packed, v_scale_eff_fp16, signs);
}

inline void unpack_v2_chunk_centered(const uint8_t* v2_packed,
                                     uint16_t v_scale_eff_fp16,
                                     const uint16_t* chunk_mean_fp16,
                                     const RademacherSigns& signs,
                                     float* v_out) noexcept {
    unpack_v2(v2_packed, v_scale_eff_fp16, signs, v_out);
    for (size_t d = 0u; d < kHeadDim; ++d) {
        v_out[d] += fp16_to_fp32(chunk_mean_fp16[d]);
    }
}

inline void pack_v2_chunk_centered(const float* v_chunk_raw,
                                   size_t n_tok,
                                   uint8_t* v2_packed_out,
                                   uint16_t* v_scale_eff_fp16_out,
                                   uint16_t* chunk_mean_fp16_out,
                                   const RademacherSigns& signs) noexcept {
    compute_v_chunk_mean_fp16(v_chunk_raw, n_tok, chunk_mean_fp16_out);
    for (size_t t = 0u; t < n_tok; ++t) {
        pack_v2_chunk_centered(v_chunk_raw + t * kHeadDim,
                               chunk_mean_fp16_out,
                               v2_packed_out + t * kV2PackedBytes,
                               &v_scale_eff_fp16_out[t],
                               signs);
    }
}

// ----------------------------------------------------------------------------
// 3-bit Pack / Unpack & Quant-Dequant Helper (for K3V3 192 B/tok ultra-low-L2)
// Packs 8 x 3-bit codes into 3 bytes (96 B per 256-dim vector).
// ----------------------------------------------------------------------------

inline void pack_3b(const float* x_raw,
                    uint8_t* q3_packed,
                    uint16_t* scale_eff_fp16,
                    const RademacherSigns& signs) noexcept {
    std::array<float, kHeadDim> y{};
    rotate_vec(x_raw, signs, y.data());

    const float sigma = compute_rms_sigma(y.data());
    if (!(sigma > kMinSigmaEps) || !std::isfinite(sigma)) {
        std::memset(q3_packed, 0, kQ3PackedBytes);
        *scale_eff_fp16 = 0u;
        return;
    }

    const float inv_sigma = 1.0f / sigma;
    double uu = 0.0;
    double u_uhat = 0.0;

    for (size_t i = 0u; i < kHeadDim; i += 8u) {
        uint32_t w = 0u;
        for (size_t j = 0u; j < 8u; ++j) {
            const float u = y[i + j] * inv_sigma;
            const uint8_t c = detail::quantize_3b(u);
            w |= static_cast<uint32_t>(c & 0x07u) << (3u * j);
            const double d = static_cast<double>(u);
            uu += d * d;
            u_uhat += d * static_cast<double>(kLloydMax3b[c]);
        }
        const size_t off = (i >> 3u) * 3u;
        q3_packed[off + 0u] = static_cast<uint8_t>(w & 0xFFu);
        q3_packed[off + 1u] = static_cast<uint8_t>((w >> 8u) & 0xFFu);
        q3_packed[off + 2u] = static_cast<uint8_t>((w >> 16u) & 0xFFu);
    }

    const float s_eff = compute_unbiased_scale_eff(uu, u_uhat, sigma);
    *scale_eff_fp16 = fp32_to_fp16(s_eff);
}

inline void unpack_3b(const uint8_t* q3_packed,
                      uint16_t scale_eff_fp16,
                      const RademacherSigns& signs,
                      float* x_out) noexcept {
    const float s_eff = fp16_to_fp32(scale_eff_fp16);
    if (s_eff == 0.0f || !std::isfinite(s_eff)) {
        std::memset(x_out, 0, kHeadDim * sizeof(float));
        return;
    }

    std::array<float, kHeadDim> y{};
    for (size_t i = 0u; i < kHeadDim; i += 8u) {
        const size_t off = (i >> 3u) * 3u;
        const uint32_t w = static_cast<uint32_t>(q3_packed[off + 0u])
                         | (static_cast<uint32_t>(q3_packed[off + 1u]) << 8u)
                         | (static_cast<uint32_t>(q3_packed[off + 2u]) << 16u);
        for (size_t j = 0u; j < 8u; ++j) {
            const uint8_t c = static_cast<uint8_t>((w >> (3u * j)) & 0x07u);
            y[i + j] = s_eff * kLloydMax3b[c];
        }
    }
    unrotate_vec(y.data(), signs, x_out);
}

inline void eden_quant_dequant_3b(const float* x_raw,
                                  const RademacherSigns& signs,
                                  float* x_out) noexcept {
    std::array<uint8_t, kQ3PackedBytes> packed{};
    uint16_t scale_fp16 = 0u;
    pack_3b(x_raw, packed.data(), &scale_fp16, signs);
    unpack_3b(packed.data(), scale_fp16, signs, x_out);
}

} // namespace eden_kv
} // namespace nemochonk
} // namespace hf
