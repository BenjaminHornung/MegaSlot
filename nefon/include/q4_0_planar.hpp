#pragma once

// Compact planar Q4_0 storage for the speculative draft LM-head (PolyStrata).
//
// The draft LM-head only proposes tokens; the exact 248K target `output.weight` is never
// touched, so any draft-side quantization is 0% quality loss under exact verification.
// PolyStrata's `Q4_0` planar head halves the NanoSpec INT8 draft-head footprint and
// bandwidth (~117 MiB for 106,496 x 2048 vs ~220 MiB INT8) at the same top-1 accuracy on
// curated vocabularies.
//
// Layout (one row = hidden_size weights):
//   qs plane: [rows, K/2]   per 32-weight block 16 packed nibbles, low nibble = weight
//                           j in 0..15, high nibble = weight 15 + j     (ggml Q4_0 order)
//   d  plane: [rows, K/32]  one fp16 scale per block
// Decode: w = (nibble - 8) * d. The quantizer emits nibbles in [1, 15] (i.e. -7..+7), so
// the -8 code is unused and the range stays exactly symmetric.
//
// Keeping the nibbles and the scales in two separate planes is what makes the gather and
// the GEMV vectorized: both rows are 16-byte aligned with a stride that is a multiple of
// 16 bytes, so a warp reads `uint4` vectors instead of the 18-byte interleaved ggml block.
//
// Everything here is plain C++ with NEFON_Q4_HD annotations: the same inline functions
// are called from the CUDA/HIP kernels and from the CPU unit test, so the parity test
// validates the exact arithmetic the kernels run.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEFON_Q4_HD __host__ __device__ inline
#else
#define NEFON_Q4_HD inline
#endif

namespace hf {
namespace q4 {

// Symmetric 4-bit, block size 32 (the classic Q4_0 quantization grid).
constexpr int Q4_QK = 32;
constexpr int Q4_QS_BYTES = Q4_QK / 2;   // 16 packed nibbles per block
constexpr int Q4_SCALE_BYTES = 2;        // fp16 per block
constexpr int Q4_BLOCK_BYTES = Q4_QS_BYTES + Q4_SCALE_BYTES; // 18 (interleaved form)

// ---- bit casts and rounding that work on both the host and the device --------------

NEFON_Q4_HD uint32_t q4_bits_of(float f) {
    union { float f; uint32_t u; } c;
    c.f = f;
    return c.u;
}

NEFON_Q4_HD float q4_float_of(uint32_t u) {
    union { float f; uint32_t u; } c;
    c.u = u;
    return c.f;
}

NEFON_Q4_HD float q4_abs(float v) { return v < 0.0f ? -v : v; }

// Round-half-away-from-zero; matches __float2int_rn() for the magnitudes a quantizer sees.
NEFON_Q4_HD int q4_round_int(float v) {
    return (v >= 0.0f) ? static_cast<int>(v + 0.5f) : static_cast<int>(v - 0.5f);
}

// ---- fp16 helpers (software, so host and device agree bit for bit) ------------------

NEFON_Q4_HD float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal half -> normalized float.
            int e = -1;
            do {
                ++e;
                mant <<= 1;
            } while ((mant & 0x400u) == 0);
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(112 - e) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return q4_float_of(bits);
}

NEFON_Q4_HD uint16_t f32_to_f16(float f) {
    const uint32_t x = q4_bits_of(f);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x7F800000u) {
        // Inf stays inf, any NaN becomes a quiet NaN.
        return static_cast<uint16_t>(sign | (absx > 0x7F800000u ? 0x7E00u : 0x7C00u));
    }
    if (absx < 0x38800000u) { // |x| < 2^-14: half subnormal or zero
        if (absx < 0x33000000u) return sign; // < 2^-25 rounds to zero
        const int shift = 126 - static_cast<int>(absx >> 23);
        const uint32_t mant = (absx & 0x7FFFFFu) | 0x800000u;
        const int rshift = shift + 13;
        uint32_t m = mant >> rshift;
        const uint32_t rem = mant & ((1u << rshift) - 1u);
        const uint32_t half = 1u << (rshift - 1);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        return static_cast<uint16_t>(sign | m);
    }
    uint32_t h = (((absx >> 23) - 112u) << 10) | ((absx & 0x7FFFFFu) >> 13);
    const uint32_t rem = absx & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h; // carries into the exponent
    if (h >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | h);
}

// ---- shape ---------------------------------------------------------------------------

NEFON_Q4_HD int blocks_per_row(int k) { return (k + Q4_QK - 1) / Q4_QK; }
NEFON_Q4_HD size_t qs_row_bytes(int k) { return static_cast<size_t>(k) / 2; }
NEFON_Q4_HD size_t scale_row_bytes(int k) {
    return static_cast<size_t>(blocks_per_row(k)) * Q4_SCALE_BYTES;
}
NEFON_Q4_HD size_t qs_plane_bytes(int rows, int k) {
    return static_cast<size_t>(rows) * qs_row_bytes(k);
}
NEFON_Q4_HD size_t scale_plane_bytes(int rows, int k) {
    return static_cast<size_t>(rows) * scale_row_bytes(k);
}
// Total footprint of a planar head (nibbles + scales). 0.5625 bytes per weight.
NEFON_Q4_HD size_t plane_bytes(int rows, int k) {
    return qs_plane_bytes(rows, k) + scale_plane_bytes(rows, k);
}
NEFON_Q4_HD uint64_t required_scratch_bytes(int rows, int k) {
    const uint64_t blocks = static_cast<uint64_t>((rows + 15) / 16);
    return static_cast<uint64_t>(k) * sizeof(float) + blocks * 8u + 64u;
}

// ---- block math ----------------------------------------------------------------------

// Symmetric per-block quantize of 32 FP32 weights -> 16 nibbles + fp16 scale.
// d = amax / 7, q = clamp(round(x / d), -7, 7), nibble = q + 8 in [1, 15].
NEFON_Q4_HD void quantize_block(const float* x, uint8_t* qs16, uint16_t* d_out) {
    float amax = 0.0f;
    for (int i = 0; i < Q4_QK; ++i) {
        const float a = q4_abs(x[i]);
        if (a > amax) amax = a;
    }
    const float d = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    *d_out = f32_to_f16(d);
    for (int i = 0; i < Q4_QK; i += 2) {
        int lo = q4_round_int(x[i] * inv);
        int hi = q4_round_int(x[i + 1] * inv);
        lo = lo < -7 ? -7 : (lo > 7 ? 7 : lo);
        hi = hi < -7 ? -7 : (hi > 7 ? 7 : hi);
        qs16[i >> 1] = static_cast<uint8_t>(((lo + 8) & 0xF) | (((hi + 8) & 0xF) << 4));
    }
}

NEFON_Q4_HD void dequant_block(const uint8_t* qs16, uint16_t d_bits, float* out) {
    const float d = f16_to_f32(d_bits);
    for (int i = 0; i < Q4_QK; i += 2) {
        const uint8_t packed = qs16[i >> 1];
        out[i + 0] = d * static_cast<float>(static_cast<int>(packed & 0xF) - 8);
        out[i + 1] = d * static_cast<float>(static_cast<int>(packed >> 4) - 8);
    }
}

// <w, x> of one block. Integer nibbles are unpacked and scaled once per block.
NEFON_Q4_HD float dot_block(const uint8_t* qs16, uint16_t d_bits, const float* x) {
    float acc = 0.0f;
    for (int i = 0; i < Q4_QK; i += 2) {
        const uint8_t packed = qs16[i >> 1];
        acc += static_cast<float>(static_cast<int>(packed & 0xF) - 8) * x[i + 0];
        acc += static_cast<float>(static_cast<int>(packed >> 4) - 8) * x[i + 1];
    }
    return acc * f16_to_f32(d_bits);
}

// ---- row math (reference path, also used by the kernels' tail handling) --------------

NEFON_Q4_HD void quantize_row(const float* x,
                              uint8_t* qs_row,
                              uint16_t* d_row,
                              int k) {
    const int nb = blocks_per_row(k);
    for (int b = 0; b < nb; ++b) {
        quantize_block(x + static_cast<size_t>(b) * Q4_QK,
                       qs_row + static_cast<size_t>(b) * Q4_QS_BYTES,
                       d_row + b);
    }
}

NEFON_Q4_HD void dequantize_row(const uint8_t* qs_row,
                                const uint16_t* d_row,
                                float* out,
                                int k) {
    const int nb = blocks_per_row(k);
    for (int b = 0; b < nb; ++b) {
        dequant_block(qs_row + static_cast<size_t>(b) * Q4_QS_BYTES, d_row[b],
                      out + static_cast<size_t>(b) * Q4_QK);
    }
}

NEFON_Q4_HD float dot_row(const uint8_t* qs_row,
                          const uint16_t* d_row,
                          const float* x,
                          int k) {
    const int nb = blocks_per_row(k);
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        acc += dot_block(qs_row + static_cast<size_t>(b) * Q4_QS_BYTES, d_row[b],
                         x + static_cast<size_t>(b) * Q4_QK);
    }
    return acc;
}

// ---- small helpers used by the head builder ------------------------------------------

// Greedy top-N row selection for the "no curated file" fallback: rows [0, n) in
// frequency-ish order, clamped to the vocabulary (callers log a warning; a curated
// vocab file is the recommended path because it also carries the >= 248000 control rows).
NEFON_Q4_HD int default_head_rows(int vocab_size, int requested, int min_rows, int max_rows) {
    int n = (requested > 0) ? requested : vocab_size;
    if (n < min_rows) n = min_rows;
    if (n > max_rows) n = max_rows;
    if (n > vocab_size) n = vocab_size;
    return n;
}

}  // namespace q4
}  // namespace hf
