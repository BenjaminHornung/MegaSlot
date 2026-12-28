#pragma once
/*
 * nemochonk_avx512_sparse_mqa.hpp
 * ===============================
 * Pure C++20 header-only CPU AVX-512F + F16C Sparse MQA engine for NemoChonk
 * EDEN-unbiased WHT-256 Lloyd-Max K4V2 KV cache (240 B/row, d=256), plus the
 * Alt B fixed-capacity 2-way associative LRU Hot-KV delta planner.
 *
 * Bit-for-bit matched to nefon/csrc/nemochonk/nemochonk_kernels.cu:
 *   - dsa_kv_quant_store_k4v2_eden_d256_kernel (240 B/row layout):
 *       [0..127]   : 4-bit Max-1960 Lloyd-Max K (2 nibbles/byte, low=even)
 *       [128..191] : 2-bit Max-1960 Lloyd-Max V (4 crumbs/byte, LSB-first)
 *       [192..207] : 8x identical FP16 k_scale_eff = clamp((u.u)/(u.u_hat), 0.5, 2.0) * sigma
 *       [208..223] : 8x identical FP16 v_scale_eff = clamp((u.u)/(u.u_hat), 0.5, 2.0) * sigma
 *       [224..239] : 16 B zeros
 *   - dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel:
 *       Exploits FWHT-256 orthogonality:
 *         * Q is sign-flipped + FWHT-256 rotated ONCE per (head).
 *         * K4 & V2 are dequantized directly in rotated space via ZMM vpermps LUT.
 *         * Output accumulator is unrotated ONCE per (head) via FWHT-256 + sign-flip.
 *         * Single global ks / vs per row factored out of inner FMAs.
 *
 * Thread Safety & Allocation Invariants:
 *   - Strictly ZERO heap allocations in all hot decode / planner functions.
 *   - Exact portable scalar fallback when AVX-512F / F16C are unavailable.
 *   - Zero GPU dependencies (0% GPU).
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define NC_MQA_X86 1
#else
#define NC_MQA_X86 0
#endif

#if defined(__AVX512F__)
#define NC_MQA_HAS_AVX512F 1
#else
#define NC_MQA_HAS_AVX512F 0
#endif

#if defined(__F16C__)
#define NC_MQA_HAS_F16C 1
#else
#define NC_MQA_HAS_F16C 0
#endif

namespace hf::nemochonk::avx512_mqa {

// ============================================================================
// Architecture & Format Constants (exact match to nemochonk_kernels.cu)
// ============================================================================

inline constexpr std::size_t kCoreV6DsaLayers = 8;
inline constexpr std::size_t kCoreV6QHeads    = 16;  // NemoChonkConfig: n_heads=16, n_kv_heads=1
inline constexpr std::size_t kDim             = 256;
inline constexpr std::size_t kTopK            = 2048;
inline constexpr std::size_t kRowBytes        = 240; // payload bytes (unchanged for packed transports / CPU tests)
inline constexpr std::size_t kRowStrideBytes  = 256; // W39-2: cache-line-aligned GPU/host row stride (D=256)
inline constexpr std::size_t kK4Offset        = 0;
inline constexpr std::size_t kV2Offset        = 128;
inline constexpr std::size_t kKsOffset        = 192;
inline constexpr std::size_t kVsOffset        = 208;
inline constexpr std::size_t kPadOffset       = 224;
inline constexpr float       kInvSqrt256      = 0.0625f; // 1/16, exact power of 2
inline constexpr std::size_t kMaxTileHeads    = 16;
inline constexpr std::size_t kMaxSplitThreads = 32;

inline constexpr uint32_t kEdenRoleKey     = 0x4B455931u; // "KEY1"
inline constexpr uint32_t kEdenRoleValue   = 0x56414C31u; // "VAL1"
inline constexpr uint64_t kEdenDefaultSeed = 0x4544454E5F4B5631ULL; // "EDEN_KV1"

inline constexpr std::array<float, 4> kEdenLloydMax2b = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

inline constexpr std::array<float, 16> kEdenLloydMax4b = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

// ============================================================================
// Exact IEEE-754 Bitcast & FP16 Helpers (exact mirror of nc_* in kernels.cu)
// ============================================================================

inline uint32_t bitcast_f32_u32(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bitcast_u32_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16_bits(float f) noexcept {
    const uint32_t u = bitcast_f32_u32(f);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu) | 1u);
    }
    if (abs_u >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u <= 0x33000000u) {
            return sign;
        }
        const uint32_t exp = abs_u >> 23;
        const uint32_t m24 = 0x800000u | (abs_u & 0x7FFFFFu);
        const uint32_t shift = 126u - exp;
        uint32_t mant = m24 >> shift;
        const uint32_t rem = m24 & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (mant & 1u))) {
            ++mant;
        }
        return static_cast<uint16_t>(sign | mant);
    }
    uint32_t h_exp = (abs_u >> 23) - 112u;
    uint32_t h_mant = (abs_u & 0x7FFFFFu) >> 13;
    const uint32_t rem = abs_u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0u;
            ++h_exp;
        }
    }
    if (h_exp >= 31u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

inline float fp16_bits_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t f_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            f_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return bitcast_u32_f32(f_bits);
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
#if NC_MQA_HAS_F16C
    return _cvtsh_ss(h);
#else
    return fp16_bits_to_f32_scalar(h);
#endif
}

inline float read_scale_f32_safe(const uint8_t* ptr) noexcept {
    uint16_t bits = 0;
    std::memcpy(&bits, ptr, sizeof(bits));
    const float val = fp16_bits_to_f32(bits);
    return std::isfinite(val) ? val : 0.0f;
}

inline void cpu_pause() noexcept {
#if NC_MQA_X86
    _mm_pause();
#endif
}

// ============================================================================
// Exact EDEN Rademacher Signs, FWHT-256 & Quantize/Pack/Dequant
// ============================================================================

inline uint64_t eden_splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline uint8_t eden_rademacher_byte(uint32_t layer_idx, uint32_t role_tag, int lane) noexcept {
    uint64_t state = kEdenDefaultSeed
                   ^ (static_cast<uint64_t>(layer_idx) * 0xD1B54A32D192ED03ULL)
                   ^ (static_cast<uint64_t>(role_tag) * 0x94D049BB133111EBULL);
    const int target_chunk = lane >> 3; // 0..3
    uint64_t chosen = 0ULL;
    for (int c = 0; c < 4; ++c) {
        const uint64_t bits = eden_splitmix64(state);
        if (c == target_chunk) {
            chosen = bits;
        }
    }
    return static_cast<uint8_t>((chosen >> ((lane & 7) << 3)) & 0xFFULL);
}

inline void eden_apply_signs_256(float v[kDim], uint32_t layer_idx, uint32_t role_tag) noexcept {
    uint64_t state = kEdenDefaultSeed
                   ^ (static_cast<uint64_t>(layer_idx) * 0xD1B54A32D192ED03ULL)
                   ^ (static_cast<uint64_t>(role_tag) * 0x94D049BB133111EBULL);
    for (int c = 0; c < 4; ++c) {
        const uint64_t bits = eden_splitmix64(state);
        for (int b = 0; b < 8; ++b) {
            const uint8_t sign_byte = static_cast<uint8_t>((bits >> (b << 3)) & 0xFFULL);
            const std::size_t base = static_cast<std::size_t>((c << 3) + b) << 3;
            for (int j = 0; j < 8; ++j) {
                const float s = ((sign_byte >> j) & 1u) ? 1.0f : -1.0f;
                v[base + static_cast<std::size_t>(j)] *= s;
            }
        }
    }
}

// Exact self-inverse orthonormal FWHT-256 (matching wht256_warp_inplace).
inline void fwht256_inplace(float v[kDim]) noexcept {
    for (std::size_t len = 1; len < kDim; len <<= 1) {
        const std::size_t step = len << 1;
        for (std::size_t base = 0; base < kDim; base += step) {
            for (std::size_t i = 0; i < len; ++i) {
                const float a = v[base + i];
                const float b = v[base + i + len];
                v[base + i]       = a + b;
                v[base + i + len] = a - b;
            }
        }
    }
    for (std::size_t i = 0; i < kDim; ++i) {
        v[i] *= kInvSqrt256;
    }
}

inline uint32_t eden_quantize_2b(float u) noexcept {
    if (u < 0.0f) {
        return (u < -0.9815988f) ? 0u : 1u;
    }
    return (u < 0.9815988f) ? 2u : 3u;
}

inline uint32_t eden_quantize_4b(float u) noexcept {
    if (u < 0.0f) {
        if (u < -1.0992858f) {
            if (u < -1.8435318f) {
                return (u < -2.4008034f) ? 0u : 1u;
            }
            return (u < -1.4371388f) ? 2u : 3u;
        }
        if (u < -0.5224037f) {
            return (u < -0.7995498f) ? 4u : 5u;
        }
        return (u < -0.2582217f) ? 6u : 7u;
    }
    if (u < 1.0992858f) {
        if (u < 0.5224037f) {
            return (u < 0.2582217f) ? 8u : 9u;
        }
        return (u < 0.7995498f) ? 10u : 11u;
    }
    if (u < 1.8435318f) {
        return (u < 1.4371388f) ? 12u : 13u;
    }
    return (u < 2.4008034f) ? 14u : 15u;
}

// Bit-exact host mirror of dsa_kv_quant_store_k4v2_eden_d256_kernel for 1 row (240 B).
inline void pack_eden_k4v2_row_d256(
    const float k_src[kDim],
    const float v_src[kDim],
    uint8_t dst_row[kRowBytes],
    uint32_t layer_idx) noexcept
{
    auto pack_one = [&](const float src[kDim], uint32_t role_tag, bool is_key, uint8_t* out_codes) noexcept -> uint16_t {
        alignas(64) float y[kDim];
        for (std::size_t i = 0; i < kDim; ++i) {
            y[i] = std::isfinite(src[i]) ? src[i] : 0.0f;
        }
        eden_apply_signs_256(y, layer_idx, role_tag);
        fwht256_inplace(y);

        float ss = 0.0f;
        for (std::size_t i = 0; i < kDim; ++i) {
            ss = std::fmaf(y[i], y[i], ss);
        }
        const float sigma = std::sqrt(ss) * kInvSqrt256;
        if (!(sigma > 1.0e-12f) || !std::isfinite(sigma)) {
            std::memset(out_codes, 0, is_key ? 128u : 64u);
            return 0u;
        }

        const float inv_sigma = 1.0f / sigma;
        float uu = 0.0f;
        float u_uhat = 0.0f;

        if (is_key) {
            for (std::size_t lane = 0; lane < 32; ++lane) {
                const std::size_t d0 = lane << 3;
                uint32_t packed = 0u;
                for (int j = 0; j < 8; ++j) {
                    const float u = y[d0 + static_cast<std::size_t>(j)] * inv_sigma;
                    uu = std::fmaf(u, u, uu);
                    const uint32_t c = eden_quantize_4b(u);
                    packed |= (c & 0x0Fu) << (j << 2);
                    u_uhat = std::fmaf(u, kEdenLloydMax4b[c], u_uhat);
                }
                std::memcpy(out_codes + (lane << 2), &packed, sizeof(packed));
            }
        } else {
            for (std::size_t lane = 0; lane < 32; ++lane) {
                const std::size_t d0 = lane << 3;
                uint16_t packed = 0u;
                for (int j = 0; j < 8; ++j) {
                    const float u = y[d0 + static_cast<std::size_t>(j)] * inv_sigma;
                    uu = std::fmaf(u, u, uu);
                    const uint32_t c = eden_quantize_2b(u);
                    packed = static_cast<uint16_t>(packed | ((c & 0x03u) << (j << 1)));
                    u_uhat = std::fmaf(u, kEdenLloydMax2b[c], u_uhat);
                }
                std::memcpy(out_codes + (lane << 1), &packed, sizeof(packed));
            }
        }

        float alpha = 1.0f;
        if (std::isfinite(uu) && std::isfinite(u_uhat) && u_uhat > 1.0e-12f) {
            alpha = uu / u_uhat;
        }
        if (!std::isfinite(alpha)) {
            alpha = 1.0f;
        }
        alpha = std::min(std::max(alpha, 0.5f), 2.0f);
        float s_eff = alpha * sigma;
        if (!std::isfinite(s_eff)) {
            s_eff = 0.0f;
        }
        s_eff = std::min(std::max(s_eff, 0.0f), 65504.0f);
        return f32_to_fp16_bits(s_eff);
    };

    const uint16_t ks_bits = pack_one(k_src, kEdenRoleKey,   true,  dst_row + kK4Offset);
    const uint16_t vs_bits = pack_one(v_src, kEdenRoleValue, false, dst_row + kV2Offset);

    // Replicate ks_bits 8x across [192..207], vs_bits 8x across [208..223], zero [224..239]
    for (std::size_t g = 0; g < 8; ++g) {
        std::memcpy(dst_row + kKsOffset + g * 2u, &ks_bits, sizeof(ks_bits));
        std::memcpy(dst_row + kVsOffset + g * 2u, &vs_bits, sizeof(vs_bits));
    }
    std::memset(dst_row + kPadOffset, 0, 16u);
}

// Dequantizes 1 EDEN K4V2 row (240 B) directly in rotated WHT space (scalar).
inline void dequant_eden_k4v2_row_d256_rotated_scalar(
    const uint8_t row[kRowBytes],
    float k_rot_out[kDim],
    float v_rot_out[kDim]) noexcept
{
    const float ks = read_scale_f32_safe(row + kKsOffset);
    const float vs = read_scale_f32_safe(row + kVsOffset);

    for (std::size_t i = 0; i < 128; ++i) {
        const uint8_t b = row[kK4Offset + i];
        k_rot_out[i * 2u + 0u] = kEdenLloydMax4b[b & 0x0Fu] * ks;
        k_rot_out[i * 2u + 1u] = kEdenLloydMax4b[(b >> 4) & 0x0Fu] * ks;
    }
    for (std::size_t i = 0; i < 64; ++i) {
        const uint8_t b = row[kV2Offset + i];
        v_rot_out[i * 4u + 0u] = kEdenLloydMax2b[b & 0x03u] * vs;
        v_rot_out[i * 4u + 1u] = kEdenLloydMax2b[(b >> 2) & 0x03u] * vs;
        v_rot_out[i * 4u + 2u] = kEdenLloydMax2b[(b >> 4) & 0x03u] * vs;
        v_rot_out[i * 4u + 3u] = kEdenLloydMax2b[(b >> 6) & 0x03u] * vs;
    }
}

// Dequantizes 1 EDEN K4V2 row (240 B) directly in rotated WHT space (AVX-512F + F16C).
inline void dequant_eden_k4v2_row_d256_rotated_avx512(
    const uint8_t row[kRowBytes],
    float k_rot_out[kDim],
    float v_rot_out[kDim]) noexcept
{
#if NC_MQA_HAS_AVX512F
    const float ks = read_scale_f32_safe(row + kKsOffset);
    const float vs = read_scale_f32_safe(row + kVsOffset);
    const __m512 vks = _mm512_set1_ps(ks);
    const __m512 vvs = _mm512_set1_ps(vs);
    const __m512 lut4 = _mm512_loadu_ps(kEdenLloydMax4b.data());
    const __m512 lut2 = _mm512_set_ps(
        kEdenLloydMax2b[3], kEdenLloydMax2b[2], kEdenLloydMax2b[1], kEdenLloydMax2b[0],
        kEdenLloydMax2b[3], kEdenLloydMax2b[2], kEdenLloydMax2b[1], kEdenLloydMax2b[0],
        kEdenLloydMax2b[3], kEdenLloydMax2b[2], kEdenLloydMax2b[1], kEdenLloydMax2b[0],
        kEdenLloydMax2b[3], kEdenLloydMax2b[2], kEdenLloydMax2b[1], kEdenLloydMax2b[0]);
    const __m128i mask_f = _mm_set1_epi8(0x0F);
    const __m128i mask_3 = _mm_set1_epi8(0x03);

    for (std::size_t off = 0; off < 128; off += 16) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + kK4Offset + off));
        const __m128i lo = _mm_and_si128(bytes, mask_f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_f);
        const __m128i nib0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i nib1 = _mm_unpackhi_epi8(lo, hi);
        const __m512 k0 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib0), lut4), vks);
        const __m512 k1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib1), lut4), vks);
        _mm512_storeu_ps(k_rot_out + off * 2u,       k0);
        _mm512_storeu_ps(k_rot_out + off * 2u + 16u, k1);
    }

    for (std::size_t off = 0; off < 64; off += 16) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + kV2Offset + off));
        const __m128i c0 = _mm_and_si128(bytes, mask_3);
        const __m128i c1 = _mm_and_si128(_mm_srli_epi16(bytes, 2), mask_3);
        const __m128i c2 = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_3);
        const __m128i c3 = _mm_and_si128(_mm_srli_epi16(bytes, 6), mask_3);
        const __m128i c01_lo = _mm_unpacklo_epi8(c0, c1);
        const __m128i c23_lo = _mm_unpacklo_epi8(c2, c3);
        const __m128i c01_hi = _mm_unpackhi_epi8(c0, c1);
        const __m128i c23_hi = _mm_unpackhi_epi8(c2, c3);
        const __m128i i0 = _mm_unpacklo_epi16(c01_lo, c23_lo);
        const __m128i i1 = _mm_unpackhi_epi16(c01_lo, c23_lo);
        const __m128i i2 = _mm_unpacklo_epi16(c01_hi, c23_hi);
        const __m128i i3 = _mm_unpackhi_epi16(c01_hi, c23_hi);
        _mm512_storeu_ps(v_rot_out + off * 4u,       _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(i0), lut2), vvs));
        _mm512_storeu_ps(v_rot_out + off * 4u + 16u, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(i1), lut2), vvs));
        _mm512_storeu_ps(v_rot_out + off * 4u + 32u, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(i2), lut2), vvs));
        _mm512_storeu_ps(v_rot_out + off * 4u + 48u, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(i3), lut2), vvs));
    }
#else
    dequant_eden_k4v2_row_d256_rotated_scalar(row, k_rot_out, v_rot_out);
#endif
}

// Full dequant back to original (unrotated) K/V space.
inline void dequant_eden_k4v2_row_d256(
    const uint8_t row[kRowBytes],
    uint32_t layer_idx,
    float k_out[kDim],
    float v_out[kDim]) noexcept
{
    dequant_eden_k4v2_row_d256_rotated_avx512(row, k_out, v_out);
    fwht256_inplace(k_out);
    eden_apply_signs_256(k_out, layer_idx, kEdenRoleKey);
    fwht256_inplace(v_out);
    eden_apply_signs_256(v_out, layer_idx, kEdenRoleValue);
}

// ============================================================================
// Portable Scalar Reference Sparse MQA over EDEN K4V2 (240 B/row, d=256)
// ============================================================================

struct PartialMqaState {
    alignas(64) float m[kMaxTileHeads]{};
    alignas(64) float l[kMaxTileHeads]{};
    alignas(64) float o[kMaxTileHeads][kDim]{};
};

// Preallocated reusable scratch (allocate once outside hot decode path).
struct alignas(64) LayerMqaScratch {
    alignas(64) float q_rot[kMaxTileHeads][kDim]{};
    alignas(64) float o_rot[kMaxTileHeads][kDim]{};
    alignas(64) float scores[kTopK][kMaxTileHeads]{}; // used only by 2-pass kernel
    alignas(64) float vs_buf[kTopK]{};                // used only by 2-pass kernel
    PartialMqaState partials[4]{};                    // up to 4 KV-splits per layer
};

inline void compute_sparse_mqa_eden_scalar(
    const float* q_in,                  // [n_heads, 256]
    std::size_t n_heads,
    const uint8_t* kv_cache_bytes,      // [seq_len, 240]
    std::span<const int32_t> sel_ids,   // up to top_k selected token IDs
    int32_t seq_len,
    uint32_t layer_idx,
    float scale,
    const float* head_alpha,            // optional [n_heads], nullptr = 1.0
    float* out_f32,                     // [n_heads, 256]
    std::size_t row_stride = kRowBytes) noexcept
{
    if (n_heads == 0 || out_f32 == nullptr || q_in == nullptr) return;
    if (sel_ids.empty() || kv_cache_bytes == nullptr || seq_len <= 0) {
        std::memset(out_f32, 0, n_heads * kDim * sizeof(float));
        return;
    }

    for (std::size_t h0 = 0; h0 < n_heads; h0 += kMaxTileHeads) {
        const std::size_t ht = std::min(kMaxTileHeads, n_heads - h0);

        alignas(64) float q_rot[kMaxTileHeads][kDim];
        alignas(64) float o_rot[kMaxTileHeads][kDim];
        float m_state[kMaxTileHeads];
        float l_state[kMaxTileHeads];

        for (std::size_t h = 0; h < ht; ++h) {
            const float alpha_h = (head_alpha != nullptr) ? head_alpha[h0 + h] : 1.0f;
            const float sh = scale * alpha_h;
            const float* q_src = q_in + (h0 + h) * kDim;
            for (std::size_t d = 0; d < kDim; ++d) {
                q_rot[h][d] = q_src[d] * sh;
                o_rot[h][d] = 0.0f;
            }
            eden_apply_signs_256(q_rot[h], layer_idx, kEdenRoleKey);
            fwht256_inplace(q_rot[h]);
            m_state[h] = -1e38f;
            l_state[h] = 0.0f;
        }

        alignas(64) float k_rot[kDim];
        alignas(64) float v_rot[kDim];

        for (int32_t tok_id : sel_ids) {
            if (tok_id < 0 || tok_id >= seq_len) continue;
            const uint8_t* row = kv_cache_bytes + static_cast<std::size_t>(tok_id) * row_stride;
            const float ks = read_scale_f32_safe(row + kKsOffset);
            const float vs = read_scale_f32_safe(row + kVsOffset);

            for (std::size_t i = 0; i < 128; ++i) {
                const uint8_t b = row[kK4Offset + i];
                k_rot[i * 2u + 0u] = kEdenLloydMax4b[b & 0x0Fu];
                k_rot[i * 2u + 1u] = kEdenLloydMax4b[(b >> 4) & 0x0Fu];
            }
            for (std::size_t i = 0; i < 64; ++i) {
                const uint8_t b = row[kV2Offset + i];
                v_rot[i * 4u + 0u] = kEdenLloydMax2b[b & 0x03u];
                v_rot[i * 4u + 1u] = kEdenLloydMax2b[(b >> 2) & 0x03u];
                v_rot[i * 4u + 2u] = kEdenLloydMax2b[(b >> 4) & 0x03u];
                v_rot[i * 4u + 3u] = kEdenLloydMax2b[(b >> 6) & 0x03u];
            }

            for (std::size_t h = 0; h < ht; ++h) {
                float dot = 0.0f;
                for (std::size_t d = 0; d < kDim; ++d) {
                    dot = std::fmaf(q_rot[h][d], k_rot[d], dot);
                }
                const float score = dot * ks;
                const float mn = std::max(m_state[h], score);
                const float al = (l_state[h] > 0.0f) ? std::exp(m_state[h] - mn) : 0.0f;
                const float w = std::exp(score - mn);
                l_state[h] = l_state[h] * al + w;
                const float w_vs = w * vs;
                if (al != 1.0f) {
                    for (std::size_t d = 0; d < kDim; ++d) {
                        o_rot[h][d] = std::fmaf(w_vs, v_rot[d], o_rot[h][d] * al);
                    }
                } else {
                    for (std::size_t d = 0; d < kDim; ++d) {
                        o_rot[h][d] = std::fmaf(w_vs, v_rot[d], o_rot[h][d]);
                    }
                }
                m_state[h] = mn;
            }
        }

        for (std::size_t h = 0; h < ht; ++h) {
            fwht256_inplace(o_rot[h]);
            eden_apply_signs_256(o_rot[h], layer_idx, kEdenRoleValue);
            const float inv = (l_state[h] > 0.0f) ? (1.0f / l_state[h]) : 0.0f;
            float* dst = out_f32 + (h0 + h) * kDim;
            for (std::size_t d = 0; d < kDim; ++d) {
                dst[d] = o_rot[h][d] * inv;
            }
        }
    }
}

// Prepares rotated Q tile for up to 16 heads (zero heap alloc, portable scalar + AVX-512).
inline void prepare_q_rot_tile(
    const float* q_in,
    std::size_t h0,
    std::size_t ht,
    uint32_t layer_idx,
    float scale,
    const float* head_alpha,
    float q_rot[kMaxTileHeads][kDim]) noexcept
{
    for (std::size_t h = 0; h < ht; ++h) {
        const float alpha_h = (head_alpha != nullptr) ? head_alpha[h0 + h] : 1.0f;
        const float sh = scale * alpha_h;
        const float* q_src = q_in + (h0 + h) * kDim;
        for (std::size_t d = 0; d < kDim; ++d) {
            q_rot[h][d] = q_src[d] * sh;
        }
        eden_apply_signs_256(q_rot[h], layer_idx, kEdenRoleKey);
        fwht256_inplace(q_rot[h]);
    }
    for (std::size_t h = ht; h < kMaxTileHeads; ++h) {
        std::memset(q_rot[h], 0, kDim * sizeof(float));
    }
}

// ============================================================================
// AVX-512F + F16C Fast Helpers (zero heap alloc, max rel err < 5e-7)
// ============================================================================

#if NC_MQA_HAS_AVX512F

inline __m512 make_eden_lut2_ps() noexcept {
    return _mm512_set_ps(
        kEdenLloydMax2b[3], kEdenLloydMax2b[2], kEdenLloydMax2b[1], kEdenLloydMax2b[0],
        kEdenLloydMax2b[3], kEdenLloydMax2b[2], kEdenLloydMax2b[1], kEdenLloydMax2b[0],
        kEdenLloydMax2b[3], kEdenLloydMax2b[2], kEdenLloydMax2b[1], kEdenLloydMax2b[0],
        kEdenLloydMax2b[3], kEdenLloydMax2b[2], kEdenLloydMax2b[1], kEdenLloydMax2b[0]);
}

// Vectorized exp(x) for x <= 0 using degree-6 minimax polynomial for 2^f on [-0.5, 0.5].
// Max relative error < 5e-7 over [-87, 0]; flushes x < -87.3f cleanly to 0.0f.
inline __m512 fast_exp_nonpos_avx512(__m512 x) noexcept {
    const __m512 lo_clamp = _mm512_set1_ps(-87.33654475f);
    const __mmask16 nonzero = _mm512_cmp_ps_mask(x, lo_clamp, _CMP_GT_OQ);
    const __m512 xc = _mm512_max_ps(x, lo_clamp);
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 t = _mm512_mul_ps(xc, log2e);
    const __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f = _mm512_sub_ps(t, n);

    __m512 p = _mm512_set1_ps(0.00015403530f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.00133335581f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.00961812911f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.05550410866f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.24022650696f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.69314718056f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    const __m512 r = _mm512_scalef_ps(p, n);
    return _mm512_maskz_mov_ps(nonzero, r);
}

// Fast 16-row horizontal sum of 16 __m512 accumulators (used once per KV row).
// Pure in-register 4x4 transposes — zero stack store-to-load forwarding stalls.
inline __m512 reduce16_ps_avx512(const __m512 a[16]) noexcept {
    auto sum4_lanes = [](const __m512 x0, const __m512 x1, const __m512 x2, const __m512 x3) noexcept -> __m128 {
        const __m256 s0 = _mm256_add_ps(_mm512_castps512_ps256(x0), _mm512_extractf32x8_ps(x0, 1));
        const __m256 s1 = _mm256_add_ps(_mm512_castps512_ps256(x1), _mm512_extractf32x8_ps(x1, 1));
        const __m256 s2 = _mm256_add_ps(_mm512_castps512_ps256(x2), _mm512_extractf32x8_ps(x2, 1));
        const __m256 s3 = _mm256_add_ps(_mm512_castps512_ps256(x3), _mm512_extractf32x8_ps(x3, 1));
        const __m128 q0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
        const __m128 q1 = _mm_add_ps(_mm256_castps256_ps128(s1), _mm256_extractf128_ps(s1, 1));
        const __m128 q2 = _mm_add_ps(_mm256_castps256_ps128(s2), _mm256_extractf128_ps(s2, 1));
        const __m128 q3 = _mm_add_ps(_mm256_castps256_ps128(s3), _mm256_extractf128_ps(s3, 1));
        const __m128 t0 = _mm_unpacklo_ps(q0, q1);
        const __m128 t1 = _mm_unpackhi_ps(q0, q1);
        const __m128 t2 = _mm_unpacklo_ps(q2, q3);
        const __m128 t3 = _mm_unpackhi_ps(q2, q3);
        const __m128 r0 = _mm_movelh_ps(t0, t2);
        const __m128 r1 = _mm_movehl_ps(t2, t0);
        const __m128 r2 = _mm_movelh_ps(t1, t3);
        const __m128 r3 = _mm_movehl_ps(t3, t1);
        return _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
    };

    const __m128 g0 = sum4_lanes(a[0],  a[1],  a[2],  a[3]);
    const __m128 g1 = sum4_lanes(a[4],  a[5],  a[6],  a[7]);
    const __m128 g2 = sum4_lanes(a[8],  a[9],  a[10], a[11]);
    const __m128 g3 = sum4_lanes(a[12], a[13], a[14], a[15]);
    __m512 res = _mm512_castps128_ps512(g0);
    res = _mm512_insertf32x4(res, g1, 1);
    res = _mm512_insertf32x4(res, g2, 2);
    res = _mm512_insertf32x4(res, g3, 3);
    return res;
}

inline void prefetch_row_kv(const uint8_t* row) noexcept {
    _mm_prefetch(reinterpret_cast<const char*>(row + 0),   _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(row + 64),  _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(row + 128), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(row + 192), _MM_HINT_T0);
}

inline void prefetch_row_k(const uint8_t* row) noexcept {
    _mm_prefetch(reinterpret_cast<const char*>(row + 0),   _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(row + 64),  _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(row + 192), _MM_HINT_T0);
}

inline void prefetch_row_v(const uint8_t* row) noexcept {
    _mm_prefetch(reinterpret_cast<const char*>(row + 128), _MM_HINT_T0);
}

// Core AVX-512F + F16C K-dot for 16 heads reusing a single K4 row load (128 B).
// Returns vector of 16 scaled scores dot(q[h], k_rot) * ks.
inline __m512 dot_k4_16heads_avx512(
    const uint8_t* row,
    const float q_rot[kMaxTileHeads][kDim],
    const __m512 lut4,
    const __m128i mask_f) noexcept
{
    __m512 acc[16];
    for (std::size_t h = 0; h < 16; ++h) acc[h] = _mm512_setzero_ps();

    for (std::size_t off = 0; off < 128; off += 16) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + kK4Offset + off));
        const __m128i lo = _mm_and_si128(bytes, mask_f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_f);
        const __m128i nib0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i nib1 = _mm_unpackhi_epi8(lo, hi);
        const __m512 k0 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib0), lut4);
        const __m512 k1 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib1), lut4);
        const std::size_t d0 = off * 2u;
        const std::size_t d1 = d0 + 16u;
        for (std::size_t h = 0; h < 16; ++h) {
            acc[h] = _mm512_fmadd_ps(_mm512_load_ps(q_rot[h] + d0), k0, acc[h]);
            acc[h] = _mm512_fmadd_ps(_mm512_load_ps(q_rot[h] + d1), k1, acc[h]);
        }
    }

    const float ks = read_scale_f32_safe(row + kKsOffset);
    return _mm512_mul_ps(reduce16_ps_avx512(acc), _mm512_set1_ps(ks));
}

// Single-pass online softmax partial accumulation for up to 16 heads sharing 1 KV head.
inline void sparse_mqa_eden_tile_1pass_partial_avx512(
    const float q_rot[kMaxTileHeads][kDim],
    std::size_t ht,
    const uint8_t* kv_cache_bytes,
    std::span<const int32_t> sel_ids,
    int32_t seq_len,
    PartialMqaState& out_state,
    std::size_t row_stride = kRowBytes) noexcept
{
    const __m512 lut4 = _mm512_loadu_ps(kEdenLloydMax4b.data());
    const __m512 lut2 = make_eden_lut2_ps();
    const __m128i mask_f = _mm_set1_epi8(0x0F);
    const __m128i mask_3 = _mm_set1_epi8(0x03);
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_one  = _mm512_set1_ps(1.0f);

    __m512 vm = _mm512_set1_ps(-1e38f);
    __m512 vl = _mm512_setzero_ps();
    for (std::size_t h = 0; h < ht; ++h) {
        std::memset(out_state.o[h], 0, kDim * sizeof(float));
    }

    const std::size_t n_sel = sel_ids.size();
    constexpr std::size_t kPrefetchDist = 16;

    for (std::size_t idx = 0; idx < n_sel; ++idx) {
        if (idx + kPrefetchDist < n_sel) {
            const int32_t pf_id = sel_ids[idx + kPrefetchDist];
            if (pf_id >= 0 && pf_id < seq_len) {
                prefetch_row_kv(kv_cache_bytes + static_cast<std::size_t>(pf_id) * row_stride);
            }
        }

        const int32_t tok_id = sel_ids[idx];
        if (tok_id < 0 || tok_id >= seq_len) continue;
        const uint8_t* row = kv_cache_bytes + static_cast<std::size_t>(tok_id) * row_stride;

        // 1) Load K4 ONCE and compute scores for all 16 heads in registers
        const __m512 vscores = dot_k4_16heads_avx512(row, q_rot, lut4, mask_f);
        const float vs = read_scale_f32_safe(row + kVsOffset);

        // 2) Vectorized online-softmax state update across all 16 heads in 1 ZMM
        const __m512 vmn = _mm512_max_ps(vm, vscores);
        const __mmask16 has_l = _mm512_cmp_ps_mask(vl, v_zero, _CMP_GT_OQ);
        const __m512 val = _mm512_maskz_mov_ps(has_l, fast_exp_nonpos_avx512(_mm512_sub_ps(vm, vmn)));
        const __m512 vw  = fast_exp_nonpos_avx512(_mm512_sub_ps(vscores, vmn));
        vl = _mm512_fmadd_ps(vl, val, vw);
        vm = vmn;

        const __m512 vw_vs = _mm512_mul_ps(vw, _mm512_set1_ps(vs));
        const __mmask16 need_rescale = _mm512_cmp_ps_mask(val, v_one, _CMP_NEQ_OQ);

        alignas(64) float al_arr[16];
        alignas(64) float w_arr[16];
        _mm512_store_ps(al_arr, val);
        _mm512_store_ps(w_arr, vw_vs);

        // 3) Load V2 ONCE (64 B = 1 cache line) and update all ht output accumulators
        for (std::size_t off = 0; off < 64; off += 16) {
            const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + kV2Offset + off));
            const __m128i c0 = _mm_and_si128(bytes, mask_3);
            const __m128i c1 = _mm_and_si128(_mm_srli_epi16(bytes, 2), mask_3);
            const __m128i c2 = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_3);
            const __m128i c3 = _mm_and_si128(_mm_srli_epi16(bytes, 6), mask_3);
            const __m128i c01_lo = _mm_unpacklo_epi8(c0, c1);
            const __m128i c23_lo = _mm_unpacklo_epi8(c2, c3);
            const __m128i c01_hi = _mm_unpackhi_epi8(c0, c1);
            const __m128i c23_hi = _mm_unpackhi_epi8(c2, c3);
            const __m512 v0 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi16(c01_lo, c23_lo)), lut2);
            const __m512 v1 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi16(c01_lo, c23_lo)), lut2);
            const __m512 v2 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi16(c01_hi, c23_hi)), lut2);
            const __m512 v3 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi16(c01_hi, c23_hi)), lut2);
            const std::size_t d0 = off * 4u;

            if (need_rescale == 0u) {
                for (std::size_t h = 0; h < ht; ++h) {
                    const __m512 hw = _mm512_set1_ps(w_arr[h]);
                    float* o_ptr = out_state.o[h] + d0;
                    _mm512_store_ps(o_ptr +  0, _mm512_fmadd_ps(hw, v0, _mm512_load_ps(o_ptr +  0)));
                    _mm512_store_ps(o_ptr + 16, _mm512_fmadd_ps(hw, v1, _mm512_load_ps(o_ptr + 16)));
                    _mm512_store_ps(o_ptr + 32, _mm512_fmadd_ps(hw, v2, _mm512_load_ps(o_ptr + 32)));
                    _mm512_store_ps(o_ptr + 48, _mm512_fmadd_ps(hw, v3, _mm512_load_ps(o_ptr + 48)));
                }
            } else {
                for (std::size_t h = 0; h < ht; ++h) {
                    const __m512 hw = _mm512_set1_ps(w_arr[h]);
                    const __m512 ha = _mm512_set1_ps(al_arr[h]);
                    float* o_ptr = out_state.o[h] + d0;
                    _mm512_store_ps(o_ptr +  0, _mm512_fmadd_ps(hw, v0, _mm512_mul_ps(_mm512_load_ps(o_ptr +  0), ha)));
                    _mm512_store_ps(o_ptr + 16, _mm512_fmadd_ps(hw, v1, _mm512_mul_ps(_mm512_load_ps(o_ptr + 16), ha)));
                    _mm512_store_ps(o_ptr + 32, _mm512_fmadd_ps(hw, v2, _mm512_mul_ps(_mm512_load_ps(o_ptr + 32), ha)));
                    _mm512_store_ps(o_ptr + 48, _mm512_fmadd_ps(hw, v3, _mm512_mul_ps(_mm512_load_ps(o_ptr + 48), ha)));
                }
            }
        }
    }

    _mm512_store_ps(out_state.m, vm);
    _mm512_store_ps(out_state.l, vl);
}

// 2-Pass L2-resident AVX-512F + F16C partial accumulation (zero O-rescale, 1-cacheline Pass 2).
inline void sparse_mqa_eden_tile_2pass_partial_avx512(
    const float q_rot[kMaxTileHeads][kDim],
    std::size_t ht,
    const uint8_t* kv_cache_bytes,
    std::span<const int32_t> sel_ids,
    int32_t seq_len,
    float scores_buf[][kMaxTileHeads],
    float vs_buf[],
    PartialMqaState& out_state,
    std::size_t row_stride = kRowBytes) noexcept
{
    const __m512 lut4 = _mm512_loadu_ps(kEdenLloydMax4b.data());
    const __m512 lut2 = make_eden_lut2_ps();
    const __m128i mask_f = _mm_set1_epi8(0x0F);
    const __m128i mask_3 = _mm_set1_epi8(0x03);

    const std::size_t n_sel = sel_ids.size();
    constexpr std::size_t kPrefetchDist = 12;

    __m512 vm = _mm512_set1_ps(-1e38f);
    std::size_t valid_count = 0;

    // Pass 1: K4 (128 B) + ks/vs (1 cache line), compute all 16 scores in registers.
    for (std::size_t idx = 0; idx < n_sel; ++idx) {
        if (idx + kPrefetchDist < n_sel) {
            const int32_t pf_id = sel_ids[idx + kPrefetchDist];
            if (pf_id >= 0 && pf_id < seq_len) {
                prefetch_row_k(kv_cache_bytes + static_cast<std::size_t>(pf_id) * row_stride);
            }
        }
        const int32_t tok_id = sel_ids[idx];
        if (tok_id < 0 || tok_id >= seq_len) {
            _mm512_store_ps(scores_buf[idx], _mm512_set1_ps(-1e38f));
            vs_buf[idx] = 0.0f;
            continue;
        }
        const uint8_t* row = kv_cache_bytes + static_cast<std::size_t>(tok_id) * row_stride;
        const __m512 vscores = dot_k4_16heads_avx512(row, q_rot, lut4, mask_f);
        _mm512_store_ps(scores_buf[idx], vscores);
        vs_buf[idx] = read_scale_f32_safe(row + kVsOffset);
        vm = _mm512_max_ps(vm, vscores);
        ++valid_count;
    }

    for (std::size_t h = 0; h < ht; ++h) {
        std::memset(out_state.o[h], 0, kDim * sizeof(float));
    }
    if (valid_count == 0) {
        _mm512_store_ps(out_state.m, _mm512_set1_ps(-1e38f));
        _mm512_store_ps(out_state.l, _mm512_setzero_ps());
        return;
    }

    // Vectorized Softmax Pass: weights[idx] = exp(score - m) * vs (unnormalized by l for Split-KV)
    __m512 vl = _mm512_setzero_ps();
    for (std::size_t idx = 0; idx < n_sel; ++idx) {
        const int32_t tok_id = sel_ids[idx];
        if (tok_id < 0 || tok_id >= seq_len) {
            _mm512_store_ps(scores_buf[idx], _mm512_setzero_ps());
            continue;
        }
        const __m512 vs_raw = _mm512_load_ps(scores_buf[idx]);
        const __m512 w = fast_exp_nonpos_avx512(_mm512_sub_ps(vs_raw, vm));
        vl = _mm512_add_ps(vl, w);
        _mm512_store_ps(scores_buf[idx], _mm512_mul_ps(w, _mm512_set1_ps(vs_buf[idx])));
    }

    // Pass 2: V2 ONLY (64 B = 1 single cache line per row; warm in L2/L3!).
    for (std::size_t idx = 0; idx < n_sel; ++idx) {
        if (idx + kPrefetchDist < n_sel) {
            const int32_t pf_id = sel_ids[idx + kPrefetchDist];
            if (pf_id >= 0 && pf_id < seq_len) {
                prefetch_row_v(kv_cache_bytes + static_cast<std::size_t>(pf_id) * row_stride);
            }
        }
        const int32_t tok_id = sel_ids[idx];
        if (tok_id < 0 || tok_id >= seq_len) continue;
        const uint8_t* row = kv_cache_bytes + static_cast<std::size_t>(tok_id) * row_stride;
        const float* w_arr = scores_buf[idx];

        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + kV2Offset + 0));
        const __m128i bytes1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + kV2Offset + 16));
        const __m128i bytes2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + kV2Offset + 32));
        const __m128i bytes3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + kV2Offset + 48));

        auto unpack_accum64 = [&](__m128i b, std::size_t d0) noexcept {
            const __m128i c0 = _mm_and_si128(b, mask_3);
            const __m128i c1 = _mm_and_si128(_mm_srli_epi16(b, 2), mask_3);
            const __m128i c2 = _mm_and_si128(_mm_srli_epi16(b, 4), mask_3);
            const __m128i c3 = _mm_and_si128(_mm_srli_epi16(b, 6), mask_3);
            const __m128i c01_lo = _mm_unpacklo_epi8(c0, c1);
            const __m128i c23_lo = _mm_unpacklo_epi8(c2, c3);
            const __m128i c01_hi = _mm_unpackhi_epi8(c0, c1);
            const __m128i c23_hi = _mm_unpackhi_epi8(c2, c3);
            const __m512 v0 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi16(c01_lo, c23_lo)), lut2);
            const __m512 v1 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi16(c01_lo, c23_lo)), lut2);
            const __m512 v2 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi16(c01_hi, c23_hi)), lut2);
            const __m512 v3 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi16(c01_hi, c23_hi)), lut2);
            for (std::size_t h = 0; h < ht; ++h) {
                const __m512 hw = _mm512_set1_ps(w_arr[h]);
                float* o_ptr = out_state.o[h] + d0;
                _mm512_store_ps(o_ptr +  0, _mm512_fmadd_ps(hw, v0, _mm512_load_ps(o_ptr +  0)));
                _mm512_store_ps(o_ptr + 16, _mm512_fmadd_ps(hw, v1, _mm512_load_ps(o_ptr + 16)));
                _mm512_store_ps(o_ptr + 32, _mm512_fmadd_ps(hw, v2, _mm512_load_ps(o_ptr + 32)));
                _mm512_store_ps(o_ptr + 48, _mm512_fmadd_ps(hw, v3, _mm512_load_ps(o_ptr + 48)));
            }
        };

        unpack_accum64(bytes,    0);
        unpack_accum64(bytes1,  64);
        unpack_accum64(bytes2, 128);
        unpack_accum64(bytes3, 192);
    }

    _mm512_store_ps(out_state.m, vm);
    _mm512_store_ps(out_state.l, vl);
}

#endif // NC_MQA_HAS_AVX512F

// Finalizes a single partial or reduces num_splits partials, unrotates FWHT-256 + V signs, writes out_f32.
inline void finalize_and_unrotate_tile(
    const PartialMqaState* partials,
    std::size_t num_splits,
    std::size_t h0,
    std::size_t ht,
    uint32_t layer_idx,
    float* out_f32) noexcept
{
    alignas(64) float acc[kDim];
    for (std::size_t h = 0; h < ht; ++h) {
        float m_max = -1e38f;
        for (std::size_t s = 0; s < num_splits; ++s) {
            if (partials[s].l[h] > 0.0f && partials[s].m[h] > m_max) {
                m_max = partials[s].m[h];
            }
        }
        float l_sum = 0.0f;
        std::memset(acc, 0, sizeof(acc));
        for (std::size_t s = 0; s < num_splits; ++s) {
            if (!(partials[s].l[h] > 0.0f)) continue;
            const float alpha = std::exp(partials[s].m[h] - m_max);
            l_sum += partials[s].l[h] * alpha;
            const float* src = partials[s].o[h];
#if NC_MQA_HAS_AVX512F
            const __m512 va = _mm512_set1_ps(alpha);
            for (std::size_t d = 0; d < kDim; d += 16) {
                _mm512_store_ps(acc + d, _mm512_fmadd_ps(va, _mm512_load_ps(src + d), _mm512_load_ps(acc + d)));
            }
#else
            for (std::size_t d = 0; d < kDim; ++d) {
                acc[d] = std::fmaf(alpha, src[d], acc[d]);
            }
#endif
        }
        fwht256_inplace(acc);
        eden_apply_signs_256(acc, layer_idx, kEdenRoleValue);
        const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float* dst = out_f32 + (h0 + h) * kDim;
#if NC_MQA_HAS_AVX512F
        const __m512 vinv = _mm512_set1_ps(inv);
        for (std::size_t d = 0; d < kDim; d += 16) {
            _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_load_ps(acc + d), vinv));
        }
#else
        for (std::size_t d = 0; d < kDim; ++d) {
            dst[d] = acc[d] * inv;
        }
#endif
    }
}

// ============================================================================
// Public Single-Layer AVX-512F + F16C APIs (Zero Heap Allocation!)
// ============================================================================

// Single-pass online softmax (matches requirement literally; exact scalar fallback).
inline void compute_sparse_mqa_eden_avx512(
    const float* q_in,
    std::size_t n_heads,
    const uint8_t* kv_cache_bytes,
    std::span<const int32_t> sel_ids,
    int32_t seq_len,
    uint32_t layer_idx,
    float scale,
    const float* head_alpha,
    float* out_f32,
    LayerMqaScratch& scratch,
    std::size_t row_stride = kRowBytes) noexcept
{
#if NC_MQA_HAS_AVX512F
    if (n_heads == 0 || out_f32 == nullptr || q_in == nullptr) return;
    if (sel_ids.empty() || kv_cache_bytes == nullptr || seq_len <= 0) {
        std::memset(out_f32, 0, n_heads * kDim * sizeof(float));
        return;
    }
    for (std::size_t h0 = 0; h0 < n_heads; h0 += kMaxTileHeads) {
        const std::size_t ht = std::min(kMaxTileHeads, n_heads - h0);
        prepare_q_rot_tile(q_in, h0, ht, layer_idx, scale, head_alpha, scratch.q_rot);
        sparse_mqa_eden_tile_1pass_partial_avx512(
            scratch.q_rot, ht, kv_cache_bytes, sel_ids, seq_len, scratch.partials[0], row_stride);
        finalize_and_unrotate_tile(&scratch.partials[0], 1, h0, ht, layer_idx, out_f32);
    }
#else
    (void)scratch;
    compute_sparse_mqa_eden_scalar(
        q_in, n_heads, kv_cache_bytes, sel_ids, seq_len, layer_idx, scale, head_alpha, out_f32, row_stride);
#endif
}

// 2-Pass L2-resident variant (K-only pass -> vectorized softmax -> V-only 64B pass).
inline void compute_sparse_mqa_eden_avx512_2pass(
    const float* q_in,
    std::size_t n_heads,
    const uint8_t* kv_cache_bytes,
    std::span<const int32_t> sel_ids,
    int32_t seq_len,
    uint32_t layer_idx,
    float scale,
    const float* head_alpha,
    float* out_f32,
    LayerMqaScratch& scratch,
    std::size_t row_stride = kRowBytes) noexcept
{
#if NC_MQA_HAS_AVX512F
    if (n_heads == 0 || out_f32 == nullptr || q_in == nullptr) return;
    if (sel_ids.empty() || kv_cache_bytes == nullptr || seq_len <= 0) {
        std::memset(out_f32, 0, n_heads * kDim * sizeof(float));
        return;
    }
    if (sel_ids.size() > kTopK) {
        compute_sparse_mqa_eden_avx512(
            q_in, n_heads, kv_cache_bytes, sel_ids, seq_len, layer_idx, scale, head_alpha, out_f32, scratch, row_stride);
        return;
    }
    for (std::size_t h0 = 0; h0 < n_heads; h0 += kMaxTileHeads) {
        const std::size_t ht = std::min(kMaxTileHeads, n_heads - h0);
        prepare_q_rot_tile(q_in, h0, ht, layer_idx, scale, head_alpha, scratch.q_rot);
        sparse_mqa_eden_tile_2pass_partial_avx512(
            scratch.q_rot, ht, kv_cache_bytes, sel_ids, seq_len,
            scratch.scores, scratch.vs_buf, scratch.partials[0], row_stride);
        finalize_and_unrotate_tile(&scratch.partials[0], 1, h0, ht, layer_idx, out_f32);
    }
#else
    (void)scratch;
    compute_sparse_mqa_eden_scalar(
        q_in, n_heads, kv_cache_bytes, sel_ids, seq_len, layer_idx, scale, head_alpha, out_f32, row_stride);
#endif
}

// ============================================================================
// 8-Layer Multi-Threaded Persistent-Pool Runner (e.g., 16 threads on 7950X3D)
// ============================================================================

enum class MqaKernelMode : uint8_t {
    OnePass = 0,
    TwoPass = 1,
};

struct LayerJob {
    const float* q_in = nullptr;            // [n_heads, 256]
    const uint8_t* kv_cache_bytes = nullptr;// [seq_len, 240]
    std::span<const int32_t> sel_ids{};     // up to kTopK token IDs
    const float* head_alpha = nullptr;      // optional [n_heads]
    float* out_f32 = nullptr;               // [n_heads, 256]
    int32_t seq_len = 0;
    uint32_t layer_idx = 0;
    float scale = kInvSqrt256;
    std::size_t row_stride = kRowBytes; // W39-2: pass kRowStrideBytes (256) for aligned GPU/host KV caches
};

struct alignas(64) SplitScoreBuf {
    alignas(64) float scores[kTopK][kMaxTileHeads]{};
    alignas(64) float vs[kTopK]{};
};

class SparseMqaThreadPool {
public:
    explicit SparseMqaThreadPool(
        std::size_t num_layers = kCoreV6DsaLayers,
        std::size_t splits_per_layer = 2,
        bool pin_physical_cores = true)
        : num_layers_(num_layers),
          splits_per_layer_(std::clamp<std::size_t>(splits_per_layer, 1, 4)),
          num_threads_(num_layers * splits_per_layer_),
          pin_physical_cores_(pin_physical_cores),
          scratches_(num_layers_),
          split_bufs_(num_threads_)
    {
        // Launch (num_threads_ - 1) persistent workers; caller executes worker 0!
        if (num_threads_ > 1) {
            workers_.reserve(num_threads_ - 1);
            for (std::size_t tid = 1; tid < num_threads_; ++tid) {
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
        if (pin_physical_cores_) {
            pin_current_thread(0);
        }
    }

    ~SparseMqaThreadPool() {
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_acq_rel);
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    SparseMqaThreadPool(const SparseMqaThreadPool&) = delete;
    SparseMqaThreadPool& operator=(const SparseMqaThreadPool&) = delete;

    std::size_t num_threads() const noexcept { return num_threads_; }
    std::size_t splits_per_layer() const noexcept { return splits_per_layer_; }

    // Reset `cur_n_jobs_` cap to layer_done_.size()
    // Runs all layers in parallel with ZERO heap allocations during the call.
    void run_all_layers(
        std::span<const LayerJob> jobs,
        std::size_t n_heads,
        MqaKernelMode mode) noexcept
    {
        if (jobs.empty() || n_heads == 0) return;
        cur_jobs_ = jobs.data();
        cur_n_jobs_ = std::min({jobs.size(), num_layers_, layer_done_.size()});
        cur_n_heads_ = n_heads;
        cur_mode_ = mode;

        if (n_heads <= kMaxTileHeads) {
            // Fast path: 1 head tile, split KV across splits_per_layer_ threads!
            // Each layer also parallelizes finalize_and_unrotate_tile in the last finishing split!
            for (std::size_t l = 0; l < cur_n_jobs_; ++l) {
                layer_done_[l].store(0, std::memory_order_relaxed);
            }
            cur_h0_ = 0;
            cur_ht_ = n_heads;
            done_count_.store(0, std::memory_order_release);
            epoch_.fetch_add(1, std::memory_order_acq_rel);
            execute_worker(0);
            while (done_count_.load(std::memory_order_acquire) < num_threads_ - 1) {
                cpu_pause();
            }
        } else {
            // Multi-tile path (e.g. H_Q = 24): run each tile in parallel across splits_per_layer_
            for (std::size_t h0 = 0; h0 < n_heads; h0 += kMaxTileHeads) {
                for (std::size_t l = 0; l < cur_n_jobs_; ++l) {
                    layer_done_[l].store(0, std::memory_order_relaxed);
                }
                cur_h0_ = h0;
                cur_ht_ = std::min(kMaxTileHeads, n_heads - h0);
                done_count_.store(0, std::memory_order_release);
                epoch_.fetch_add(1, std::memory_order_acq_rel);
                execute_worker(0);
                while (done_count_.load(std::memory_order_acquire) < num_threads_ - 1) {
                    cpu_pause();
                }
            }
        }
        cur_h0_ = 0;
        cur_ht_ = 0;
    }

private:
    static void pin_current_thread(std::size_t tid) noexcept {
#if defined(__linux__)
        // On Ryzen 9 7950X3D in WSL2, even CPUs 0,2,4,...,30 map to distinct physical cores 0..15.
        const unsigned hw = std::thread::hardware_concurrency();
        if (hw >= 32 && tid < 16) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(static_cast<int>(tid * 2), &set);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        } else if (hw > 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(static_cast<int>(tid % hw), &set);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
#else
        (void)tid;
#endif
    }

    void worker_loop(std::size_t tid) noexcept {
        if (pin_physical_cores_) {
            pin_current_thread(tid);
        }
        uint64_t seen = 0;
        for (;;) {
            while (epoch_.load(std::memory_order_acquire) == seen) {
                cpu_pause();
            }
            seen = epoch_.load(std::memory_order_acquire);
            if (stop_.load(std::memory_order_acquire)) return;
            execute_worker(tid);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    void execute_worker(std::size_t tid) noexcept {
        const std::size_t layer_slot = tid / splits_per_layer_;
        const std::size_t split_id   = tid % splits_per_layer_;
        if (layer_slot >= cur_n_jobs_ || layer_slot >= layer_done_.size()) return;

        const LayerJob& job = cur_jobs_[layer_slot];
        const std::size_t h0 = (cur_ht_ > 0) ? cur_h0_ : 0;
        const std::size_t ht = (cur_ht_ > 0) ? cur_ht_ : cur_n_heads_;

        const std::size_t total = job.sel_ids.size();
        const std::size_t begin = (total * split_id) / splits_per_layer_;
        const std::size_t end   = (total * (split_id + 1)) / splits_per_layer_;
        const std::span<const int32_t> sub_ids = job.sel_ids.subspan(begin, end - begin);

        // Split 0 prepares q_rot once into shared layer scratch? Better: keep per-split local
        // stack q_rot (16 KiB) to avoid any cross-core false sharing or extra barrier!
        alignas(64) float q_rot_local[kMaxTileHeads][kDim];
        prepare_q_rot_tile(job.q_in, h0, ht, job.layer_idx, job.scale, job.head_alpha, q_rot_local);

        PartialMqaState& pstate = scratches_[layer_slot].partials[split_id];
#if NC_MQA_HAS_AVX512F
        if (cur_mode_ == MqaKernelMode::TwoPass && sub_ids.size() <= kTopK) {
            sparse_mqa_eden_tile_2pass_partial_avx512(
                q_rot_local, ht, job.kv_cache_bytes, sub_ids, job.seq_len,
                split_bufs_[tid].scores, split_bufs_[tid].vs, pstate, job.row_stride);
        } else {
            sparse_mqa_eden_tile_1pass_partial_avx512(
                q_rot_local, ht, job.kv_cache_bytes, sub_ids, job.seq_len, pstate, job.row_stride);
        }
#else
        (void)cur_mode_;
        // Scalar fallback populates one unnormalized partial
        for (std::size_t h = 0; h < ht; ++h) {
            pstate.m[h] = -1e38f;
            pstate.l[h] = 0.0f;
            std::memset(pstate.o[h], 0, kDim * sizeof(float));
        }
        alignas(64) float k_rot[kDim];
        alignas(64) float v_rot[kDim];
        for (int32_t tok_id : sub_ids) {
            if (tok_id < 0 || tok_id >= job.seq_len) continue;
            const uint8_t* row = job.kv_cache_bytes + static_cast<std::size_t>(tok_id) * job.row_stride;
            const float ks = read_scale_f32_safe(row + kKsOffset);
            const float vs = read_scale_f32_safe(row + kVsOffset);
            for (std::size_t i = 0; i < 128; ++i) {
                const uint8_t b = row[kK4Offset + i];
                k_rot[i * 2u + 0u] = kEdenLloydMax4b[b & 0x0Fu];
                k_rot[i * 2u + 1u] = kEdenLloydMax4b[(b >> 4) & 0x0Fu];
            }
            for (std::size_t i = 0; i < 64; ++i) {
                const uint8_t b = row[kV2Offset + i];
                v_rot[i * 4u + 0u] = kEdenLloydMax2b[b & 0x03u];
                v_rot[i * 4u + 1u] = kEdenLloydMax2b[(b >> 2) & 0x03u];
                v_rot[i * 4u + 2u] = kEdenLloydMax2b[(b >> 4) & 0x03u];
                v_rot[i * 4u + 3u] = kEdenLloydMax2b[(b >> 6) & 0x03u];
            }
            for (std::size_t h = 0; h < ht; ++h) {
                float dot = 0.0f;
                for (std::size_t d = 0; d < kDim; ++d) {
                    dot = std::fmaf(q_rot_local[h][d], k_rot[d], dot);
                }
                const float score = dot * ks;
                const float mn = std::max(pstate.m[h], score);
                const float al = (pstate.l[h] > 0.0f) ? std::exp(pstate.m[h] - mn) : 0.0f;
                const float w = std::exp(score - mn);
                pstate.l[h] = pstate.l[h] * al + w;
                const float w_vs = w * vs;
                for (std::size_t d = 0; d < kDim; ++d) {
                    pstate.o[h][d] = std::fmaf(w_vs, v_rot[d], pstate.o[h][d] * al);
                }
                pstate.m[h] = mn;
            }
        }
#endif
        // The last split of this layer to finish immediately merges & unrotates in parallel!
        const std::size_t done_prev = layer_done_[layer_slot].fetch_add(1, std::memory_order_acq_rel);
        if (done_prev + 1 == splits_per_layer_) {
            finalize_and_unrotate_tile(
                scratches_[layer_slot].partials, splits_per_layer_, h0, ht, job.layer_idx, job.out_f32);
        }
    }

    std::size_t num_layers_ = 0;
    std::size_t splits_per_layer_ = 1;
    std::size_t num_threads_ = 1;
    bool pin_physical_cores_ = true;

    std::vector<LayerMqaScratch> scratches_;
    std::vector<SplitScoreBuf> split_bufs_;
    std::vector<std::thread> workers_;
    std::array<std::atomic<std::size_t>, 32> layer_done_{};

    std::atomic<uint64_t> epoch_{0};
    std::atomic<std::size_t> done_count_{0};
    std::atomic<bool> stop_{false};

    const LayerJob* cur_jobs_ = nullptr;
    std::size_t cur_n_jobs_ = 0;
    std::size_t cur_n_heads_ = 0;
    std::size_t cur_h0_ = 0;
    std::size_t cur_ht_ = 0;
    MqaKernelMode cur_mode_ = MqaKernelMode::OnePass;
};

// ============================================================================
// Alt B: Fixed-Capacity, Zero-Allocation 2-Way Associative LRU Delta Planner
// ============================================================================
// Tracks which token IDs already reside in the 256-512 MiB GDDR6 Hot-KV cache.
// Uses unsigned Knuth multiplicative hashing (no signed-overflow UB under UBSan).
template <std::size_t Capacity>
class HotKvDeltaPlanner {
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0,
                  "Capacity must be a power of 2 >= 2");

public:
    HotKvDeltaPlanner() noexcept { reset(); }

    static constexpr std::size_t capacity() noexcept { return Capacity; }

    void reset() noexcept {
        for (std::size_t i = 0; i < Capacity; ++i) {
            tags_[i] = -1;
            last_used_[i] = 0;
        }
        tick_ = 1;
        last_hits_ = 0;
    }

    std::size_t last_hit_count() const noexcept { return last_hits_; }

    bool contains(int32_t id) const noexcept {
        if (id < 0) return false;
        const std::size_t mask = Capacity - 1;
        const std::size_t h0 = static_cast<std::size_t>(static_cast<uint32_t>(id) * 2654435761u) & mask;
        const std::size_t h1 = h0 ^ 1u;
        return (tags_[h0] == id) || (tags_[h1] == id);
    }

    // Returns number of delta misses written to `out_misses`.
    // Zero heap allocations; safe under -fsanitize=address,undefined.
    std::size_t plan_misses(
        std::span<const int32_t> requested_ids,
        std::span<int32_t> out_misses) noexcept
    {
        const uint64_t now = ++tick_;
        std::size_t miss_count = 0;
        std::size_t hit_count = 0;
        const std::size_t mask = Capacity - 1;

        for (int32_t id : requested_ids) {
            if (id < 0) continue;
            const std::size_t h0 = static_cast<std::size_t>(static_cast<uint32_t>(id) * 2654435761u) & mask;
            const std::size_t h1 = h0 ^ 1u;
            if (tags_[h0] == id) {
                last_used_[h0] = now;
                ++hit_count;
                continue;
            }
            if (tags_[h1] == id) {
                last_used_[h1] = now;
                ++hit_count;
                continue;
            }
            const std::size_t victim = (last_used_[h0] <= last_used_[h1]) ? h0 : h1;
            tags_[victim] = id;
            last_used_[victim] = now;
            if (miss_count < out_misses.size()) {
                out_misses[miss_count] = id;
            }
            ++miss_count;
        }
        last_hits_ = hit_count;
        return miss_count;
    }

private:
    std::array<int32_t, Capacity> tags_{};
    std::array<uint64_t, Capacity> last_used_{};
    uint64_t tick_ = 1;
    std::size_t last_hits_ = 0;
};

} // namespace hf::nemochonk::avx512_mqa
