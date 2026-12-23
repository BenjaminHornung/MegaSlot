#pragma once

// ============================================================================
// Block 4A: W-BALSA + RQ-BALSA + Page-BALSA + GVR Mathematical Core
// ----------------------------------------------------------------------------
// Header-only, C++20 / __host__ __device__-ready (zero CUDA/HIP runtime deps).
//
// Matches Core v6 / nemochonk_kernels.cu INT4 quantization convention exactly:
//   - Group size 32, symmetric mid-riser 16-level INT4 ({-7.5, ..., +7.5}):
//       raw_sc = (amax > 0) ? (amax / 7.5f) : 0.0f
//       h_sc   = f32_to_fp16_rn_bits(raw_sc)
//       sc_f   = fp16_bits_to_f32(h_sc)
//       u      = clamp(int(floorf(x * inv_sc + 8.0f)), 0, 15)
//       deq    = (float(u) - 7.5f) * sc_f
//   - Little-endian nibble packing: even dim in [3:0], odd dim in [7:4].
//
// Key Soundness Guarantees (External Carbon P0 Fixes):
//   1. Subspace R-WHT-64 (+) R-WHT-64 (and R-WHT-32 (+) R-WHT-64 (+) R-WHT-32)
//      applies deterministic +/-1 signs and orthonormal WHT strictly inside
//      each subspace — zero mixing across prefix/tail boundaries.
//   2. Tikhonov-floored biorthogonal basis (sigma_reg[i] = max(sigma[i],
//      rel_floor * sigma[0])) preserves T_q^T T_k = I_D while bounding
//      operator-norm blow-up on near-null modes.
//   3. All tail / residual norm certificates (OCP FP8 E4M3FN ceil and IEEE-754
//      FP16 ceil) are computed STRICTLY from DEQUANTIZED k_hat (with Higham
//      IEEE-754 rounding-error margin) — never from pre-quantization FP32 k!
//   4. Negative-weight head handling (w_h < 0) uses the tight exact penalty
//      lower bound |w_h| * ReLU(z_P - e_h) for the score upper bound and
//      w_h * ReLU(z_P + e_h) for the score lower bound.
//   5. Page-BALSA radius is computed around the DEQUANTIZED centroid mu_hat.
//   6. GVR threshold seeding computes exact scores on a subset of valid keys,
//      guaranteeing tau_gvr <= tau_exact_K (0.000% false negatives).
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#  define WBALSA_HD __host__ __device__
#  define WBALSA_INLINE __forceinline__
#elif defined(__CUDACC__) || defined(__HIPCC__)
#  define WBALSA_HD __host__ __device__
#  define WBALSA_INLINE inline
#else
#  define WBALSA_HD
#  define WBALSA_INLINE inline
#endif

namespace hf {
namespace nemochonk {
namespace wbalsa {

// ----------------------------------------------------------------------------
// Constants & Byte-Layout Sizes
// ----------------------------------------------------------------------------

inline constexpr int      kHeadDim                  = 128;
inline constexpr int      kPrefixDim64              = 64;
inline constexpr int      kTailDim64                = 64;
inline constexpr int      kPrefixDim32              = 32;
inline constexpr int      kMidDim64                 = 64;
inline constexpr int      kTailDim32                = 32;
inline constexpr int      kInt4GroupSize            = 32;
inline constexpr int      kPageSize                 = 64;
inline constexpr int      kAngularBucketBits        = 10;
inline constexpr int      kAngularBuckets           = 1 << kAngularBucketBits; // 1024
inline constexpr float    kFp8E4M3FnMax             = 448.0f;
inline constexpr float    kFp16MaxFinite            = 65504.0f;
inline constexpr float    kTikhonovFloorDefault     = 1e-2f;
inline constexpr double   kTikhonovFloorDefaultF64  = 1e-2;
inline constexpr float    kDefaultRqVaultFrac       = 0.02f;
inline constexpr float    kF32UnitRoundoff          = 5.960464477539063e-08f; // 2^-24
inline constexpr uint8_t  kWBalsaFlagTailOverflow   = 1u << 0; // decode tail norm as +inf (lossless!)
inline constexpr uint8_t  kWBalsaFlagOodVault       = 1u << 1; // exact tail held in OOD vault
inline constexpr uint8_t  kWBalsaFlagIsSink         = 1u << 2;
inline constexpr uint8_t  kWBalsaFlagTailZero       = 1u << 3;
inline constexpr uint16_t kRqBalsaVaultBit          = 0x8000u; // free sign bit of non-negative FP16 norm

// ----------------------------------------------------------------------------
// Bit-Cast & Higham IEEE-754 Rounding Helpers (__host__ __device__)
// ----------------------------------------------------------------------------

WBALSA_HD WBALSA_INLINE uint32_t bitcast_f32_u32(float f) noexcept {
    uint32_t u = 0u;
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&u, &f, sizeof(uint32_t));
#elif defined(__CUDA_ARCH__)
    memcpy(&u, &f, sizeof(uint32_t));
#else
    std::memcpy(&u, &f, sizeof(uint32_t));
#endif
    return u;
}

WBALSA_HD WBALSA_INLINE float bitcast_u32_f32(uint32_t u) noexcept {
    float f = 0.0f;
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&f, &u, sizeof(float));
#elif defined(__CUDA_ARCH__)
    memcpy(&f, &u, sizeof(float));
#else
    std::memcpy(&f, &u, sizeof(float));
#endif
    return f;
}

// Higham upper bound factor for FP32 Euclidean norm computed as sqrt(sum_{i=0}^{n-1} x_i^2):
//   fl(x_i^2) <= x_i^2 (1 + u)
//   fl(sum)   <= (sum x_i^2) (1 + u) (1 + gamma_n)
//   fl(sqrt)  <= ||x||_2 * sqrt((1 + u)(1 + gamma_n)) * (1 + u)
// where gamma_n = n*u / (1 - n*u), u = 2^-24.
// For n <= 128, multiplying by (1 + sqrt_norm_round_margin(n)) yields a provably
// safe upper bound on the exact real Euclidean norm ||x||_2.
WBALSA_HD WBALSA_INLINE float sqrt_norm_round_margin(int n) noexcept {
    const double u  = 5.9604644775390625e-8; // 2^-24 (IEEE-754 binary32 unit roundoff)
    const double nd = static_cast<double>(n > 0 ? n : 1);
    const double gn = (nd * u) / (1.0 - nd * u);
    const double factor = std::sqrt((1.0 + u) * (1.0 + gn)) * (1.0 + u);
    // Double the theoretical excess as conservative FP32 rounding slack (still < 1e-5 for n<=128).
    return static_cast<float>(2.0 * (factor - 1.0));
}

// Compute FP32-safe upper bound on exact real L2 norm ||x[0..n-1]||_2.
WBALSA_HD WBALSA_INLINE float l2_norm_upper_f32(const float* x, int n) noexcept {
    double sum_sq = 0.0;
    for (int i = 0; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    if (sum_sq <= 0.0) {
        return 0.0f;
    }
    const double exact_ish = std::sqrt(sum_sq);
    // Scale slightly up in FP64 before rounding to FP32 so FP32 result >= true real norm.
    // FP64 relative error over n<=128 terms is < 1e-13; + 1e-12 is > 10x margin, then bump
    // 1 FP32 ULP toward +inf if FP32 rounding fell below the FP64 upper bound.
    const double upper_d = exact_ish * (1.0 + static_cast<double>(n + 4) * 2.220446049250313e-16);
    float f = static_cast<float>(upper_d);
    if (static_cast<double>(f) < upper_d && std::isfinite(f)) {
        const uint32_t u = bitcast_f32_u32(f);
        f = bitcast_u32_f32(u + 1u);
    }
    return f;
}

// Compute FP32-safe upper bound on ||a[0..n-1] - b[0..n-1]||_2 in FP64 accumulation.
WBALSA_HD WBALSA_INLINE float l2_dist_upper_f32(const float* a, const float* b, int n) noexcept {
    double sum_sq = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum_sq += d * d;
    }
    if (sum_sq <= 0.0) {
        return 0.0f;
    }
    const double upper_d = std::sqrt(sum_sq) * (1.0 + static_cast<double>(n + 4) * 2.220446049250313e-16);
    float f = static_cast<float>(upper_d);
    if (static_cast<double>(f) < upper_d && std::isfinite(f)) {
        const uint32_t u = bitcast_f32_u32(f);
        f = bitcast_u32_f32(u + 1u);
    }
    return f;
}

// FP32-only device-friendly norm upper bound (zero FP64 instructions — great for RDNA3 VALU!).
// Returns +infinity on NaN/Inf input and avoids underflow/overflow on extreme magnitudes.
WBALSA_HD WBALSA_INLINE float l2_norm_upper_fast_f32(const float* x, int n) noexcept {
    if (n <= 0) {
        return 0.0f;
    }
    float max_abs = 0.0f;
    bool saw_nan = false;
    for (int i = 0; i < n; ++i) {
        const float ax = std::fabs(x[i]);
        if (std::isnan(ax)) {
            saw_nan = true;
        } else if (ax > max_abs) {
            max_abs = ax;
        }
    }
    if (saw_nan || !std::isfinite(max_abs)) {
        return std::numeric_limits<float>::infinity();
    }
    if (max_abs == 0.0f) {
        return 0.0f;
    }
    const float margin = sqrt_norm_round_margin(n);
    // Avoid FP32 square underflow (< 1e-18f) or overflow (> 1e18f) using ||x||_2 <= sqrt(n) * max_abs.
    if (max_abs < 1e-18f || max_abs > 1e18f) {
        const float up = max_abs * std::sqrt(static_cast<float>(n)) * (1.0f + margin);
        if (std::isfinite(up) && up > 0.0f) {
            return bitcast_u32_f32(bitcast_f32_u32(up) + 1u);
        }
        return (up == 0.0f) ? max_abs : std::numeric_limits<float>::infinity();
    }
    float sum_sq = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum_sq += x[i] * x[i];
    }
    if (std::isnan(sum_sq)) {
        return std::numeric_limits<float>::infinity();
    }
    const float r = std::sqrt(sum_sq) * (1.0f + margin);
    if (std::isnan(r)) {
        return std::numeric_limits<float>::infinity();
    }
    // Guarantee finite non-negative bump of +1 ULP if needed for extreme boundary values.
    if (std::isfinite(r) && r > 0.0f) {
        return bitcast_u32_f32(bitcast_f32_u32(r) + 1u);
    }
    // Underflow floor when max_abs > 0 yet product underflowed to 0.
    return (r == 0.0f) ? max_abs : r;
}

// ----------------------------------------------------------------------------
// IEEE-754 FP16 (RN & Exact Ceil / roundTowardPositive)
// ----------------------------------------------------------------------------

// Exact host/device FP32 -> FP16 round-to-nearest-even (matches nc_f32_to_fp16_bits).
WBALSA_HD WBALSA_INLINE uint16_t f32_to_fp16_rn_bits(float f) noexcept {
    const uint32_t u     = bitcast_f32_u32(f);
    const uint16_t sign  = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    if (abs_u > 0x7F800000u) {
        // NaN
        return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu) | 1u);
    }
    if (abs_u >= 0x47800000u) {
        // >= 65536 or +inf -> inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        // Subnormal or zero in FP16 (< 2^-14)
        if (abs_u <= 0x33000000u) {
            return sign; // <= 2^-25 rounds to +-0
        }
        const uint32_t exp = (abs_u >> 23) & 0xFFu;
        const uint32_t mant = (abs_u & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 126u - exp; // 14..24
        uint32_t sub = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    uint32_t exp = ((abs_u >> 23) & 0xFFu) - 112u;
    uint32_t mant = (abs_u >> 13) & 0x3FFu;
    const uint32_t rem = abs_u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) != 0u)) {
        ++mant;
        if (mant == 0x400u) {
            mant = 0u;
            ++exp;
            if (exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
}

// Exact IEEE-754 FP16 -> FP32 decode (matches nc_fp16_bits_to_f32 bit-for-bit).
WBALSA_HD WBALSA_INLINE float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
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

// Exact IEEE-754 roundTowardPositive (ceil) FP32 -> FP16.
// Proof: Every finite FP16 value is exactly representable in FP32, so the comparison
// fp16_bits_to_f32(h_rn) < x is exact in real arithmetic. By optimality of RN, if
// f_rn < x then the very next FP16 value toward +inf strictly satisfies f_next >= x.
WBALSA_HD WBALSA_INLINE uint16_t f32_to_fp16_ceil_bits(float x) noexcept {
    if (std::isnan(x)) {
        return 0x7E00u; // canonical qNaN
    }
    if (x == 0.0f) {
        return 0x0000u; // +0.0 >= +/-0.0
    }
    if (x > kFp16MaxFinite) {
        return 0x7C00u; // +inf
    }
    if (x == -std::numeric_limits<float>::infinity()) {
        return 0xFC00u; // -inf
    }
    if (x < -kFp16MaxFinite) {
        return 0xFBFFu; // -65504.0f > x
    }
    uint16_t h = f32_to_fp16_rn_bits(x);
    const float f = fp16_bits_to_f32(h);
    if (f < x) {
        if (h == 0x8000u || h == 0x0000u) {
            h = 0x0001u; // smallest positive subnormal +2^-24
        } else if ((h & 0x8000u) == 0u) {
            h = static_cast<uint16_t>(h + 1u);
        } else {
            h = static_cast<uint16_t>(h - 1u);
        }
    }
    return h;
}

WBALSA_HD WBALSA_INLINE float quantize_fp16_ceil_f32(float x) noexcept {
    return fp16_bits_to_f32(f32_to_fp16_ceil_bits(x));
}

// ----------------------------------------------------------------------------
// OCP FP8 E4M3FN (Decode, RN, Exact Ceil / roundTowardPositive, Pow2 Scaling)
// ----------------------------------------------------------------------------
// Format: 1 sign | 4 exp (bias 7) | 3 mant. No infinities; 0x7F/0xFF are NaN.
// Finite non-negative range: 0x00 (0.0) .. 0x7E (448.0).
// Subnormals (exp=0, mant=1..7): mant * 2^-9.
// Normals    (exp=1..15, mant=0..7, excluding 0x7F): (1 + mant/8) * 2^(exp-7).

WBALSA_HD WBALSA_INLINE float fp8_e4m3fn_code_to_f32(uint8_t code) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(code) & 0x80u) << 24;
    const uint32_t exp  = (static_cast<uint32_t>(code) >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(code) & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast_u32_f32(sign);
        }
        // mant * 2^-9 (exact in FP32)
        const float mag = static_cast<float>(mant) * 0.001953125f; // 2^-9
        return (sign != 0u) ? -mag : mag;
    }
    const uint32_t e32 = exp + 120u; // (exp - 7) + 127
    const uint32_t f_bits = sign | (e32 << 23) | (mant << 20);
    return bitcast_u32_f32(f_bits);
}

// Exact branch-light OCP FP8 E4M3FN ceil (roundTowardPositive) encoder.
// For x in (-inf, 448.0f]: returns finite code c with fp8_e4m3fn_code_to_f32(c) >= x
// and c is the SMALLEST representable FP8 E4M3FN value >= x.
// For x > 448.0f (unrepresentable in raw E4M3FN because there is no +inf):
//   saturates to 0x7E (448.0f) and sets *overflow = true if overflow != nullptr.
// Callers MUST either supply a power-of-2 scale via compute_fp8_e4m3fn_pow2_scale()
// or set kWBalsaFlagTailOverflow (decoding tail norm to +inf).
WBALSA_HD WBALSA_INLINE uint8_t f32_to_fp8_e4m3fn_ceil_code(float x, bool* overflow = nullptr) noexcept {
    if (overflow) *overflow = false;
    if (std::isnan(x)) {
        return 0x7Fu;
    }
    if (x == 0.0f) {
        return 0x00u; // +0.0 >= +/-0.0
    }
    if (x > 0.0f) {
        if (x > kFp8E4M3FnMax) {
            if (overflow) *overflow = true;
            return 0x7Eu;
        }
        // Subnormal positive range: (0, 2^-6) = (0, 0.015625)
        if (x < 0.015625f) {
            // 0x01 = 2^-9 = 0.001953125
            if (x <= 0.001953125f) {
                return 0x01u;
            }
            // Multiplying by 512 = 2^9 is exact in FP32 for x >= 2^-9!
            const float scaled = x * 512.0f;
            uint32_t m = static_cast<uint32_t>(scaled);
            if (static_cast<float>(m) < scaled) {
                ++m;
            }
            // m is in [2..8]; m == 8 -> 0x08 (normal 1.0 * 2^-6 = 0.015625)
            return static_cast<uint8_t>(m);
        }
        // Normal positive range: [2^-6, 448.0]
        const uint32_t u = bitcast_f32_u32(x);
        uint32_t e8  = ((u >> 23) & 0xFFu) - 120u; // [1..15]
        uint32_t m3  = (u >> 20) & 0x07u;
        const uint32_t rem = u & 0xFFFFFu;
        if (rem != 0u) {
            ++m3;
            if (m3 == 8u) {
                m3 = 0u;
                ++e8;
            }
        }
        const uint8_t code = static_cast<uint8_t>((e8 << 3) | m3);
        return (code > 0x7Eu) ? 0x7Eu : code;
    }
    // Negative finite (or -inf): round toward +inf == truncate magnitude toward 0.
    const float ax = -x;
    if (ax >= kFp8E4M3FnMax) {
        return 0xFEu; // -448.0f >= x
    }
    if (ax < 0.001953125f) {
        return 0x00u; // +0.0f > x
    }
    if (ax < 0.015625f) {
        const uint32_t m = static_cast<uint32_t>(ax * 512.0f); // truncates toward 0
        return static_cast<uint8_t>(0x80u | m);
    }
    const uint32_t u = bitcast_f32_u32(ax);
    const uint32_t e8 = ((u >> 23) & 0xFFu) - 120u;
    const uint32_t m3 = (u >> 20) & 0x07u; // drops lower 20 bits -> truncates toward 0
    return static_cast<uint8_t>(0x80u | (e8 << 3) | m3);
}

// Compute exact power-of-2 scale so that max_abs <= 448.0 * scale.
// Normal-range tensors (max_abs == 0 or in [0.0625, 448.0]) return 1.0f.
WBALSA_HD WBALSA_INLINE float compute_fp8_e4m3fn_pow2_scale(float max_abs) noexcept {
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
        return 1.0f;
    }
    if (max_abs >= 0.0625f && max_abs <= kFp8E4M3FnMax) {
        return 1.0f;
    }
    int exp = static_cast<int>(std::ceil(std::log2(static_cast<double>(max_abs) / static_cast<double>(kFp8E4M3FnMax))));
    double sc = std::ldexp(1.0, exp);
    while (static_cast<double>(max_abs) > static_cast<double>(kFp8E4M3FnMax) * sc) {
        sc *= 2.0;
    }
    // Clamp below FP32 overflow: max finite pow2 in FP32 is 2^127.
    if (sc > 1.7014118346046923e38) {
        return 1.7014118346046923e38f; // 2^127
    }
    if (sc < 1.1754943508222875e-38) {
        return 1.1754943508222875e-38f; // 2^-126 (min normal FP32)
    }
    return static_cast<float>(sc);
}

// Encode finite float x into OCP FP8 E4M3FN ceil with exact power-of-2 scale.
// Guarantees: fp8_e4m3fn_code_to_f32(code) * pow2_scale >= x whenever !overflow.
WBALSA_HD WBALSA_INLINE uint8_t f32_to_fp8_e4m3fn_ceil_scaled(
    float x,
    float pow2_scale,
    bool* overflow = nullptr) noexcept
{
    if (overflow) *overflow = false;
    if (std::isnan(x)) {
        return 0x7Fu;
    }
    if (x == 0.0f) {
        return 0x00u;
    }
    // Use FP64 division so scaling cannot underflow x into 0 for tiny normals.
    const double xs_d = static_cast<double>(x) / static_cast<double>(pow2_scale);
    if (xs_d > static_cast<double>(kFp8E4M3FnMax)) {
        if (overflow) *overflow = true;
        return 0x7Eu;
    }
    if (x > 0.0f && xs_d <= 0.001953125) {
        return 0x01u; // smallest positive subnormal * pow2_scale >= x
    }
    float xs = static_cast<float>(xs_d);
    if (static_cast<double>(xs) < xs_d && std::isfinite(xs)) {
        // Bump 1 ULP toward +inf so xs >= true x / pow2_scale before FP8 ceil.
        const uint32_t u = bitcast_f32_u32(xs);
        if (xs > 0.0f) {
            xs = bitcast_u32_f32(u + 1u);
        } else if (xs < 0.0f) {
            xs = bitcast_u32_f32(u - 1u);
        } else {
            xs = 0.0f;
        }
    }
    bool ov = false;
    uint8_t code = f32_to_fp8_e4m3fn_ceil_code(xs, &ov);
    // Final double-check against FP64 product in case of subnormal float boundary.
    while (!ov && code < 0x7Eu &&
           static_cast<double>(fp8_e4m3fn_code_to_f32(code)) * static_cast<double>(pow2_scale) < static_cast<double>(x))
    {
        ++code;
    }
    if (static_cast<double>(fp8_e4m3fn_code_to_f32(code)) * static_cast<double>(pow2_scale) < static_cast<double>(x)) {
        ov = true;
    }
    if (overflow) *overflow = ov;
    return code;
}

// Round-to-nearest-even OCP FP8 E4M3FN encoder (used for Page-BALSA FP8 centroid mu_hat).
WBALSA_HD WBALSA_INLINE uint8_t f32_to_fp8_e4m3fn_rn_code(float x) noexcept {
    if (std::isnan(x)) return 0x7Fu;
    const uint8_t sign = (bitcast_f32_u32(x) & 0x80000000u) ? 0x80u : 0x00u;
    const float ax = std::fabs(x);
    if (ax == 0.0f) return sign;
    if (ax >= kFp8E4M3FnMax) return static_cast<uint8_t>(sign | 0x7Eu);
    // Monotonic search over 127 non-negative finite codes (0x00..0x7E) — exact RNE with ties-to-even.
    uint8_t lo = 0u, hi = 0x7Eu;
    while (lo + 1u < hi) {
        const uint8_t mid = static_cast<uint8_t>((lo + hi) >> 1);
        if (fp8_e4m3fn_code_to_f32(mid) <= ax) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const float d_lo = ax - fp8_e4m3fn_code_to_f32(lo);
    const float d_hi = fp8_e4m3fn_code_to_f32(hi) - ax;
    const uint8_t mag = (d_hi < d_lo || (d_hi == d_lo && ((hi & 1u) == 0u))) ? hi : lo;
    return static_cast<uint8_t>(sign | mag);
}

// ----------------------------------------------------------------------------
// Deterministic +/-1 Sign Generator & Subspace Orthogonal R-WHT Transforms
// ----------------------------------------------------------------------------

// SplitMix64 bijective hash -> deterministic +/-1 sign identical on host & device.
WBALSA_HD WBALSA_INLINE float deterministic_sign(uint64_t seed, int idx) noexcept {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(idx) + 1ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? 1.0f : -1.0f;
}

WBALSA_HD WBALSA_INLINE void fwht_32(float x[32]) noexcept {
    for (int len = 1; len < 32; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 32; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    constexpr float kInvSqrt32 = 0.17677669529663689f; // 1 / sqrt(32)
    for (int i = 0; i < 32; ++i) {
        x[i] *= kInvSqrt32;
    }
}

WBALSA_HD WBALSA_INLINE void fwht_64(float x[64]) noexcept {
    for (int len = 1; len < 64; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 64; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    constexpr float kInvSqrt64 = 0.125f; // exact 2^-3 = 1 / sqrt(64)
    for (int i = 0; i < 64; ++i) {
        x[i] *= kInvSqrt64;
    }
}

WBALSA_HD WBALSA_INLINE void rwht_32_forward(float x[32], uint64_t seed) noexcept {
    for (int i = 0; i < 32; ++i) {
        x[i] *= deterministic_sign(seed, i);
    }
    fwht_32(x);
}

WBALSA_HD WBALSA_INLINE void rwht_32_inverse(float x[32], uint64_t seed) noexcept {
    fwht_32(x);
    for (int i = 0; i < 32; ++i) {
        x[i] *= deterministic_sign(seed, i);
    }
}

WBALSA_HD WBALSA_INLINE void rwht_64_forward(float x[64], uint64_t seed) noexcept {
    for (int i = 0; i < 64; ++i) {
        x[i] *= deterministic_sign(seed, i);
    }
    fwht_64(x);
}

WBALSA_HD WBALSA_INLINE void rwht_64_inverse(float x[64], uint64_t seed) noexcept {
    fwht_64(x);
    for (int i = 0; i < 64; ++i) {
        x[i] *= deterministic_sign(seed, i);
    }
}

// Block-diagonal R-WHT-64 (+) R-WHT-64: ZERO mixing between Prefix [0..63] and Tail [64..127].
WBALSA_HD WBALSA_INLINE void rwht_64x64_forward(float x[128], uint64_t seed_p, uint64_t seed_t) noexcept {
    rwht_64_forward(x, seed_p);
    rwht_64_forward(x + 64, seed_t);
}

WBALSA_HD WBALSA_INLINE void rwht_64x64_inverse(float x[128], uint64_t seed_p, uint64_t seed_t) noexcept {
    rwht_64_inverse(x, seed_p);
    rwht_64_inverse(x + 64, seed_t);
}

// Block-diagonal R-WHT-32 (+) R-WHT-64 (+) R-WHT-32 for RQ-BALSA-28:
// ZERO mixing between Prefix [0..31], Middle [32..95], and Tail [96..127].
WBALSA_HD WBALSA_INLINE void rwht_32_64_32_forward(
    float x[128],
    uint64_t seed_p,
    uint64_t seed_m,
    uint64_t seed_t) noexcept
{
    rwht_32_forward(x, seed_p);
    rwht_64_forward(x + 32, seed_m);
    rwht_32_forward(x + 96, seed_t);
}

WBALSA_HD WBALSA_INLINE void rwht_32_64_32_inverse(
    float x[128],
    uint64_t seed_p,
    uint64_t seed_m,
    uint64_t seed_t) noexcept
{
    rwht_32_inverse(x, seed_p);
    rwht_64_inverse(x + 32, seed_m);
    rwht_32_inverse(x + 96, seed_t);
}

// ----------------------------------------------------------------------------
// Tikhonov-Floored Biorthogonal BALSA Basis Builder (Host FP64, Zero Deps)
// ----------------------------------------------------------------------------

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

struct BalsaBasis {
    int                 dim             = kHeadDim;
    double              tikhonov_floor  = kTikhonovFloorDefaultF64;
    int                 n_floored_modes = 0;
    double              cond_raw        = 1.0;
    double              cond_reg        = 1.0;
    double              tk_op_norm      = 1.0;
    double              tq_op_norm      = 1.0;
    double              biorth_err_f64  = 0.0; // max |T_q^T T_k - I|
    double              biorth_err_f32  = 0.0;
    std::vector<double> sigma_raw;             // descending length D
    std::vector<double> sigma_reg;             // descending length D
    std::vector<double> tk_f64;                // row-major D x D (k' = T_k k)
    std::vector<double> tq_f64;                // row-major D x D (q' = T_q q)
    std::vector<float>  tk_f32;
    std::vector<float>  tq_f32;
};

namespace detail {

// Dense Cholesky factorization A = L L^T (lower triangular row-major L) with jitter.
inline bool cholesky_lower_spd(const std::vector<double>& a, int n, std::vector<double>& L) {
    L.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = a[static_cast<size_t>(i) * n + j];
            if (!std::isfinite(s)) {
                return false;
            }
            for (int k = 0; k < j; ++k) {
                s -= L[static_cast<size_t>(i) * n + k] * L[static_cast<size_t>(j) * n + k];
            }
            if (!std::isfinite(s)) {
                return false;
            }
            if (i == j) {
                if (!(s > 0.0)) {
                    return false;
                }
                L[static_cast<size_t>(i) * n + j] = std::sqrt(s);
            } else {
                const double v = s / L[static_cast<size_t>(j) * n + j];
                if (!std::isfinite(v)) {
                    return false;
                }
                L[static_cast<size_t>(i) * n + j] = v;
            }
        }
    }
    return true;
}

inline std::vector<double> safe_cholesky_lower(const std::vector<double>& mat, int n) {
    if (n <= 0 || mat.size() < static_cast<size_t>(n) * static_cast<size_t>(n)) {
        return {};
    }
    std::vector<double> sym(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    double tr = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const double aij = mat[static_cast<size_t>(i) * n + j];
            const double aji = mat[static_cast<size_t>(j) * n + i];
            if (!std::isfinite(aij) || !std::isfinite(aji)) {
                return {};
            }
            sym[static_cast<size_t>(i) * n + j] = 0.5 * (aij + aji);
        }
        tr += sym[static_cast<size_t>(i) * n + i];
    }
    if (!std::isfinite(tr)) {
        return {};
    }
    const double diag_mean = tr / static_cast<double>(std::max(1, n));
    double jitter = std::max(1e-14, std::fabs(diag_mean) * 1e-12);
    std::vector<double> L;
    if (cholesky_lower_spd(sym, n, L)) {
        return L;
    }
    for (int attempt = 0; attempt < 16; ++attempt) {
        std::vector<double> reg = sym;
        for (int i = 0; i < n; ++i) {
            reg[static_cast<size_t>(i) * n + i] += jitter;
        }
        if (cholesky_lower_spd(reg, n, L)) {
            return L;
        }
        jitter *= 10.0;
    }
    return {};
}

// Invert lower-triangular matrix L via forward substitution (exact to machine precision).
inline std::vector<double> invert_lower_triangular(const std::vector<double>& L, int n) {
    std::vector<double> Linv(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int col = 0; col < n; ++col) {
        Linv[static_cast<size_t>(col) * n + col] = 1.0 / L[static_cast<size_t>(col) * n + col];
        for (int row = col + 1; row < n; ++row) {
            double s = 0.0;
            for (int k = col; k < row; ++k) {
                s -= L[static_cast<size_t>(row) * n + k] * Linv[static_cast<size_t>(k) * n + col];
            }
            Linv[static_cast<size_t>(row) * n + col] = s / L[static_cast<size_t>(row) * n + row];
        }
    }
    return Linv;
}

// One-sided Jacobi SVD (Demmel-Veselic) of square n x n matrix M = V * diag(sigma) * U^T.
// High relative accuracy even on ill-conditioned matrices (cond >= 10^6).
// Outputs: sigma[0..n-1] sorted descending, U (row-major n x n, columns are right singular vectors).
inline void jacobi_svd_right(
    const std::vector<double>& M,
    int n,
    std::vector<double>& sigma_out,
    std::vector<double>& U_out)
{
    std::vector<double> A = M;
    std::vector<double> U(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        U[static_cast<size_t>(i) * n + i] = 1.0;
    }

    constexpr double kTol = 1e-15;
    constexpr int kMaxSweeps = 60;
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        bool converged = true;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (int r = 0; r < n; ++r) {
                    const double vp = A[static_cast<size_t>(r) * n + p];
                    const double vq = A[static_cast<size_t>(r) * n + q];
                    app += vp * vp;
                    aqq += vq * vq;
                    apq += vp * vq;
                }
                const double thresh = kTol * std::sqrt(app * aqq);
                if (std::fabs(apq) <= thresh) {
                    continue;
                }
                converged = false;
                const double zeta = (aqq - app) / (2.0 * apq);
                const double t = (zeta >= 0.0)
                    ? (1.0 / (zeta + std::sqrt(1.0 + zeta * zeta)))
                    : (-1.0 / (-zeta + std::sqrt(1.0 + zeta * zeta)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = c * t;

                for (int r = 0; r < n; ++r) {
                    const double vp = A[static_cast<size_t>(r) * n + p];
                    const double vq = A[static_cast<size_t>(r) * n + q];
                    A[static_cast<size_t>(r) * n + p] = c * vp - s * vq;
                    A[static_cast<size_t>(r) * n + q] = s * vp + c * vq;
                }
                for (int r = 0; r < n; ++r) {
                    const double up = U[static_cast<size_t>(r) * n + p];
                    const double uq = U[static_cast<size_t>(r) * n + q];
                    U[static_cast<size_t>(r) * n + p] = c * up - s * uq;
                    U[static_cast<size_t>(r) * n + q] = s * up + c * uq;
                }
            }
        }
        if (converged) {
            break;
        }
    }

    std::vector<double> sig(static_cast<size_t>(n), 0.0);
    std::vector<int> order(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) {
        double norm_sq = 0.0;
        for (int r = 0; r < n; ++r) {
            const double v = A[static_cast<size_t>(r) * n + j];
            norm_sq += v * v;
        }
        sig[static_cast<size_t>(j)] = std::sqrt(norm_sq);
        order[static_cast<size_t>(j)] = j;
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return sig[static_cast<size_t>(a)] > sig[static_cast<size_t>(b)];
    });

    sigma_out.resize(static_cast<size_t>(n));
    U_out.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int j = 0; j < n; ++j) {
        const int src = order[static_cast<size_t>(j)];
        sigma_out[static_cast<size_t>(j)] = sig[static_cast<size_t>(src)];
        for (int r = 0; r < n; ++r) {
            U_out[static_cast<size_t>(r) * n + j] = U[static_cast<size_t>(r) * n + src];
        }
    }
}

inline double spectral_norm_estimate(const std::vector<double>& M, int n) {
    std::vector<double> sig, U;
    jacobi_svd_right(M, n, sig, U);
    return sig.empty() ? 0.0 : sig[0];
}

} // namespace detail

// Build exact Tikhonov-floored biorthogonal BALSA basis from SPD covariances C_k, C_q (D x D):
//   C_k = L_k L_k^T,  C_q = L_q L_q^T
//   SVD(L_k^T L_q) = V diag(sigma) U^T
//   sigma_reg[i] = max(sigma[i], tikhonov_floor * sigma[0])
//   T_k = diag(sigma_reg^{-1/2}) U^T L_q^T
//   T_q = diag(sigma_reg^{+1/2}) U^T L_q^{-1}
// Exact identity for ANY positive sigma_reg:
//   T_q^T T_k = L_q^{-T} U diag(s^{1/2}) diag(s^{-1/2}) U^T L_q^T = I_D
//   T_q T_k^T = I_D
inline BalsaBasis build_tikhonov_balsa_basis_from_cov(
    const std::vector<double>& ck,
    const std::vector<double>& cq,
    int dim = kHeadDim,
    double tikhonov_floor = kTikhonovFloorDefaultF64)
{
    BalsaBasis out;
    out.dim = dim;
    out.tikhonov_floor = tikhonov_floor;

    auto fail_basis = [&]() -> BalsaBasis {
        out.cond_raw = std::numeric_limits<double>::infinity();
        out.cond_reg = std::numeric_limits<double>::infinity();
        out.biorth_err_f64 = std::numeric_limits<double>::infinity();
        out.biorth_err_f32 = std::numeric_limits<double>::infinity();
        out.tk_op_norm = std::numeric_limits<double>::infinity();
        out.tq_op_norm = std::numeric_limits<double>::infinity();
        out.tk_f64.clear();
        out.tq_f64.clear();
        out.tk_f32.clear();
        out.tq_f32.clear();
        return out;
    };

    const std::vector<double> Lk = detail::safe_cholesky_lower(ck, dim);
    const std::vector<double> Lq = detail::safe_cholesky_lower(cq, dim);
    const size_t dim_sq = static_cast<size_t>(dim) * static_cast<size_t>(dim);
    if (Lk.size() != dim_sq || Lq.size() != dim_sq) {
        return fail_basis();
    }
    const std::vector<double> Lq_inv = detail::invert_lower_triangular(Lq, dim);

    // M = L_k^T * L_q (avoids squaring condition number!)
    std::vector<double> M(static_cast<size_t>(dim) * static_cast<size_t>(dim), 0.0);
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            double s = 0.0;
            // Lk is lower triangular -> Lk^T[i, k] = Lk[k, i] nonzero for k >= i
            // Lq is lower triangular -> Lq[k, j] nonzero for k >= j
            const int k0 = std::max(i, j);
            for (int k = k0; k < dim; ++k) {
                s += Lk[static_cast<size_t>(k) * dim + i] * Lq[static_cast<size_t>(k) * dim + j];
            }
            M[static_cast<size_t>(i) * dim + j] = s;
        }
    }

    std::vector<double> U;
    detail::jacobi_svd_right(M, dim, out.sigma_raw, U);

    const double s0 = std::max(out.sigma_raw[0], 1e-30);
    const double s_min_safe = s0 * 1e-12;
    const double s_floor = (tikhonov_floor > 0.0) ? (tikhonov_floor * s0) : s_min_safe;

    out.sigma_reg.resize(static_cast<size_t>(dim));
    out.n_floored_modes = 0;
    for (int i = 0; i < dim; ++i) {
        const double sr = std::max(out.sigma_raw[static_cast<size_t>(i)], s_min_safe);
        if (tikhonov_floor > 0.0 && sr < s_floor) {
            out.sigma_reg[static_cast<size_t>(i)] = s_floor;
            ++out.n_floored_modes;
        } else {
            out.sigma_reg[static_cast<size_t>(i)] = sr;
        }
    }
    out.cond_raw = s0 / std::max(out.sigma_raw[static_cast<size_t>(dim - 1)], 1e-30);
    out.cond_reg = out.sigma_reg[0] / std::max(out.sigma_reg[static_cast<size_t>(dim - 1)], 1e-30);

    out.tk_f64.assign(static_cast<size_t>(dim) * static_cast<size_t>(dim), 0.0);
    out.tq_f64.assign(static_cast<size_t>(dim) * static_cast<size_t>(dim), 0.0);
    out.tk_f32.resize(static_cast<size_t>(dim) * static_cast<size_t>(dim));
    out.tq_f32.resize(static_cast<size_t>(dim) * static_cast<size_t>(dim));

    for (int i = 0; i < dim; ++i) {
        const double inv_sqrt_s = 1.0 / std::sqrt(out.sigma_reg[static_cast<size_t>(i)]);
        const double sqrt_s     = std::sqrt(out.sigma_reg[static_cast<size_t>(i)]);
        for (int j = 0; j < dim; ++j) {
            // (U^T * L_q^T)[i, j] = sum_{k>=j} U[k, i] * L_q[j, k]? Wait: L_q^T[k, j] = L_q[j, k], nonzero for k <= j!
            double sk = 0.0;
            for (int k = 0; k <= j; ++k) {
                sk += U[static_cast<size_t>(k) * dim + i] * Lq[static_cast<size_t>(j) * dim + k];
            }
            // (U^T * L_q^{-1})[i, j] = sum_{k>=j} U[k, i] * L_q^{-1}[k, j] (Lq_inv is lower triangular!)
            double sq = 0.0;
            for (int k = j; k < dim; ++k) {
                sq += U[static_cast<size_t>(k) * dim + i] * Lq_inv[static_cast<size_t>(k) * dim + j];
            }
            const double vk = inv_sqrt_s * sk;
            const double vq = sqrt_s * sq;
            out.tk_f64[static_cast<size_t>(i) * dim + j] = vk;
            out.tq_f64[static_cast<size_t>(i) * dim + j] = vq;
            out.tk_f32[static_cast<size_t>(i) * dim + j] = static_cast<float>(vk);
            out.tq_f32[static_cast<size_t>(i) * dim + j] = static_cast<float>(vq);
        }
    }

    // Measure exact biorthogonality error max |T_q^T T_k - I| in FP64 and FP32.
    double max_err_64 = 0.0;
    double max_err_32 = 0.0;
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            double s64 = 0.0;
            float  s32 = 0.0f;
            for (int r = 0; r < dim; ++r) {
                s64 += out.tq_f64[static_cast<size_t>(r) * dim + i] *
                       out.tk_f64[static_cast<size_t>(r) * dim + j];
                s32 += out.tq_f32[static_cast<size_t>(r) * dim + i] *
                       out.tk_f32[static_cast<size_t>(r) * dim + j];
            }
            const double target = (i == j) ? 1.0 : 0.0;
            const double err64 = std::fabs(s64 - target);
            const double err32 = std::fabs(static_cast<double>(s32) - target);
            if (!std::isfinite(err64)) {
                max_err_64 = std::numeric_limits<double>::infinity();
            } else if (std::isfinite(max_err_64)) {
                max_err_64 = std::max(max_err_64, err64);
            }
            if (!std::isfinite(err32)) {
                max_err_32 = std::numeric_limits<double>::infinity();
            } else if (std::isfinite(max_err_32)) {
                max_err_32 = std::max(max_err_32, err32);
            }
        }
    }
    out.biorth_err_f64 = max_err_64;
    out.biorth_err_f32 = max_err_32;
    out.tk_op_norm = detail::spectral_norm_estimate(out.tk_f64, dim);
    out.tq_op_norm = detail::spectral_norm_estimate(out.tq_f64, dim);
    return out;
}

// Build Tikhonov-floored biorthogonal basis directly from key/query samples (K: n_k x D, Q: n_q x D).
inline BalsaBasis build_tikhonov_balsa_basis(
    const float* k_samples,
    int n_k,
    const float* q_samples,
    int n_q,
    int dim = kHeadDim,
    double tikhonov_floor = kTikhonovFloorDefaultF64,
    double cov_reg_rel = 1e-6)
{
    std::vector<double> ck(static_cast<size_t>(dim) * static_cast<size_t>(dim), 0.0);
    std::vector<double> cq(static_cast<size_t>(dim) * static_cast<size_t>(dim), 0.0);
    const double inv_nk = 1.0 / static_cast<double>(std::max(1, n_k));
    const double inv_nq = 1.0 / static_cast<double>(std::max(1, n_q));

    for (int t = 0; t < n_k; ++t) {
        const float* row = k_samples + static_cast<size_t>(t) * dim;
        for (int i = 0; i < dim; ++i) {
            const double ri = static_cast<double>(row[i]) * inv_nk;
            for (int j = 0; j <= i; ++j) {
                ck[static_cast<size_t>(i) * dim + j] += ri * static_cast<double>(row[j]);
            }
        }
    }
    for (int t = 0; t < n_q; ++t) {
        const float* row = q_samples + static_cast<size_t>(t) * dim;
        for (int i = 0; i < dim; ++i) {
            const double ri = static_cast<double>(row[i]) * inv_nq;
            for (int j = 0; j <= i; ++j) {
                cq[static_cast<size_t>(i) * dim + j] += ri * static_cast<double>(row[j]);
            }
        }
    }
    double tr_k = 0.0, tr_q = 0.0;
    for (int i = 0; i < dim; ++i) {
        tr_k += ck[static_cast<size_t>(i) * dim + i];
        tr_q += cq[static_cast<size_t>(i) * dim + i];
        for (int j = i + 1; j < dim; ++j) {
            ck[static_cast<size_t>(i) * dim + j] = ck[static_cast<size_t>(j) * dim + i];
            cq[static_cast<size_t>(i) * dim + j] = cq[static_cast<size_t>(j) * dim + i];
        }
    }
    const double reg_k = cov_reg_rel * std::max(tr_k / static_cast<double>(dim), 1e-12);
    const double reg_q = cov_reg_rel * std::max(tr_q / static_cast<double>(dim), 1e-12);
    for (int i = 0; i < dim; ++i) {
        ck[static_cast<size_t>(i) * dim + i] += reg_k;
        cq[static_cast<size_t>(i) * dim + i] += reg_q;
    }
    return build_tikhonov_balsa_basis_from_cov(ck, cq, dim, tikhonov_floor);
}

#endif // !__CUDA_ARCH__ && !__HIP_DEVICE_COMPILE__

// ----------------------------------------------------------------------------
// Per-Group-32 Symmetric Mid-Riser INT4 Quantization (7.5f Convention!)
// Matches nemochonk_kernels.cu:3978-3991 & :4642-4645 bit-for-bit.
// ----------------------------------------------------------------------------

WBALSA_HD WBALSA_INLINE void quantize_int4_group32_midriser(
    const float src[32],
    uint8_t     packed_out[16],
    uint16_t*   scale_fp16_out,
    float       deq_out[32] = nullptr) noexcept
{
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float raw_sc = (amax > 0.0f) ? (amax * (1.0f / 7.5f)) : 0.0f;
    const uint16_t h_sc = f32_to_fp16_rn_bits(raw_sc);
    const float sc_f = fp16_bits_to_f32(h_sc);
    const bool valid_sc = (amax > 0.0f && sc_f > 0.0f && std::isfinite(sc_f));
    const float inv_sc = valid_sc ? (1.0f / sc_f) : 0.0f;
    const float eff_sc = valid_sc ? sc_f : 0.0f;

    *scale_fp16_out = h_sc;
    for (int j = 0; j < 16; ++j) {
        const float x0 = src[2 * j];
        const float x1 = src[2 * j + 1];
        int u0 = static_cast<int>(std::floor(x0 * inv_sc + 8.0f));
        int u1 = static_cast<int>(std::floor(x1 * inv_sc + 8.0f));
        u0 = (u0 < 0) ? 0 : ((u0 > 15) ? 15 : u0);
        u1 = (u1 < 0) ? 0 : ((u1 > 15) ? 15 : u1);
        packed_out[j] = static_cast<uint8_t>(u0 | (u1 << 4));
        if (deq_out) {
            deq_out[2 * j]     = (static_cast<float>(u0) - 7.5f) * eff_sc;
            deq_out[2 * j + 1] = (static_cast<float>(u1) - 7.5f) * eff_sc;
        }
    }
}

WBALSA_HD WBALSA_INLINE void dequantize_int4_group32_midriser(
    const uint8_t packed[16],
    uint16_t      scale_fp16,
    float         dst[32]) noexcept
{
    const float sc_f = fp16_bits_to_f32(scale_fp16);
    const float eff_sc = (sc_f > 0.0f && std::isfinite(sc_f)) ? sc_f : 0.0f;
    for (int j = 0; j < 16; ++j) {
        const uint8_t b = packed[j];
        const uint32_t u0 = b & 0x0Fu;
        const uint32_t u1 = (b >> 4) & 0x0Fu;
        dst[2 * j]     = (static_cast<float>(u0) - 7.5f) * eff_sc;
        dst[2 * j + 1] = (static_cast<float>(u1) - 7.5f) * eff_sc;
    }
}

// ----------------------------------------------------------------------------
// Layout 1: W-BALSA-38 (1M VRAM Profile: 38 B/tok/layer)
//   - 32 B INT4 prefix (r=64, 2x group-32 mid-riser [-7.5, +7.5])
//   -  4 B FP16 scales (2x uint16_t)
//   -  1 B OCP FP8 E4M3FN ceil tail norm (computed STRICTLY from dequantized k_hat_T!)
//   -  1 B flags (overflow/vault/sink/zero)
// ----------------------------------------------------------------------------

struct WBalsa38Row {
    uint8_t  prefix_i4[32];
    uint16_t prefix_sc[2];
    uint8_t  tail_norm_fp8;
    uint8_t  flags;
};
static_assert(sizeof(WBalsa38Row) == 38, "WBalsa38Row must be exactly 38 bytes");

// Encode a single W-BALSA-transformed 128-dim key into W-BALSA-38 + optional dequantized k_hat[128].
// CRITICAL: tail_norm_fp8 is computed STRICTLY from the DEQUANTIZED INT4 tail k_hat_T!
WBALSA_HD WBALSA_INLINE void encode_wbalsa38_row(
    const float k_rot[128],
    WBalsa38Row* out_row,
    float tensor_norm_scale = 1.0f,
    float k_hat_out[128] = nullptr,
    uint8_t extra_flags = 0u) noexcept
{
    float k_hat_local[128];
    float* k_hat = k_hat_out ? k_hat_out : k_hat_local;

    // Quantize prefix groups [0..31], [32..63] and tail groups [64..95], [96..127]
    quantize_int4_group32_midriser(k_rot +  0, out_row->prefix_i4 +  0, &out_row->prefix_sc[0], k_hat +  0);
    quantize_int4_group32_midriser(k_rot + 32, out_row->prefix_i4 + 16, &out_row->prefix_sc[1], k_hat + 32);

    uint8_t  tail_tmp[32];
    uint16_t tail_sc_tmp[2];
    quantize_int4_group32_midriser(k_rot + 64, tail_tmp +  0, &tail_sc_tmp[0], k_hat + 64);
    quantize_int4_group32_midriser(k_rot + 96, tail_tmp + 16, &tail_sc_tmp[1], k_hat + 96);

    // Upper bound on ||k_hat_T||_2 using strictly DEQUANTIZED k_hat[64..127].
    const float tail_norm_upper = l2_norm_upper_f32(k_hat + 64, 64);
    bool overflow = false;
    out_row->tail_norm_fp8 = f32_to_fp8_e4m3fn_ceil_scaled(tail_norm_upper, tensor_norm_scale, &overflow);
    out_row->flags = extra_flags;
    if (tail_norm_upper == 0.0f) {
        out_row->flags |= kWBalsaFlagTailZero;
    }
    if (overflow) {
        out_row->flags |= kWBalsaFlagTailOverflow;
    }
}

WBALSA_HD WBALSA_INLINE float decode_wbalsa38_tail_norm_ceil(
    const WBalsa38Row& row,
    float tensor_norm_scale = 1.0f) noexcept
{
    if ((row.flags & kWBalsaFlagOodVault) != 0u) {
        // Without an exact vault tail supplied, the only certified upper bound is +inf.
        return std::numeric_limits<float>::infinity();
    }
    if ((row.flags & kWBalsaFlagTailOverflow) != 0u) {
        return std::numeric_limits<float>::infinity();
    }
    if ((row.flags & kWBalsaFlagTailZero) != 0u) {
        return 0.0f;
    }
    return fp8_e4m3fn_code_to_f32(row.tail_norm_fp8) * tensor_norm_scale;
}

WBALSA_HD WBALSA_INLINE void decode_wbalsa38_prefix(
    const WBalsa38Row& row,
    float kp_out[64]) noexcept
{
    dequantize_int4_group32_midriser(row.prefix_i4 +  0, row.prefix_sc[0], kp_out +  0);
    dequantize_int4_group32_midriser(row.prefix_i4 + 16, row.prefix_sc[1], kp_out + 32);
}

// ----------------------------------------------------------------------------
// Layout 2: RQ-BALSA-28 (4M+ Native Profile: 28 B/tok/layer)
//   - 16 B INT4 prefix (r=32, R-WHT-32, 1x group-32 mid-riser [-7.5, +7.5])
//   -  2 B FP16 prefix scale
//   -  2 B FP16-ceil residual tail norm r_k (bit 15 = FREE 1-bit OOD Vault tag!)
//   -  8 B residual sketch:
//        * Primary mode (64 x 1-bit RaBitQ sign on dims [32..95] with calibrated alpha_m)
//        * Alternate mode (32 x 2-bit mid-riser sketch on dims [32..63] with calibrated alpha_2b)
// ----------------------------------------------------------------------------

struct RqBalsa28Row {
    uint8_t  prefix_i4[16];
    uint16_t prefix_sc;
    uint16_t tail_norm_fp16; // bit 15: kRqBalsaVaultBit; bits [14:0]: positive FP16-ceil r_k
    uint8_t  sketch_bits[8];
};
static_assert(sizeof(RqBalsa28Row) == 28, "RqBalsa28Row must be exactly 28 bytes");

WBALSA_HD WBALSA_INLINE bool rqbalsa28_is_vault(const RqBalsa28Row& row) noexcept {
    return (row.tail_norm_fp16 & kRqBalsaVaultBit) != 0u;
}

WBALSA_HD WBALSA_INLINE void rqbalsa28_set_vault(RqBalsa28Row* row, bool is_vault) noexcept {
    if (is_vault) {
        row->tail_norm_fp16 |= kRqBalsaVaultBit;
    } else {
        row->tail_norm_fp16 &= static_cast<uint16_t>(~kRqBalsaVaultBit);
    }
}

WBALSA_HD WBALSA_INLINE float rqbalsa28_raw_residual_norm_ceil(const RqBalsa28Row& row) noexcept {
    return fp16_bits_to_f32(static_cast<uint16_t>(row.tail_norm_fp16 & 0x7FFFu));
}

WBALSA_HD WBALSA_INLINE float rqbalsa28_effective_residual_norm_ceil(const RqBalsa28Row& row) noexcept {
    // Without an exact vault tail supplied, a vaulted row MUST return +inf so true top-k keys are never dropped.
    return rqbalsa28_is_vault(row)
        ? std::numeric_limits<float>::infinity()
        : rqbalsa28_raw_residual_norm_ceil(row);
}

// Compute calibrated middle-tier 1-bit RaBitQ scalar alpha = mean(||k_hat_M||_2^2 / ||k_hat_M||_1).
WBALSA_HD WBALSA_INLINE float rqbalsa28_compute_row_alpha_1bit(const float k_hat_m[64]) noexcept {
    double nsq = 0.0, l1 = 0.0;
    for (int i = 0; i < 64; ++i) {
        const double v = static_cast<double>(k_hat_m[i]);
        nsq += v * v;
        l1  += std::fabs(v);
    }
    return (l1 > 1e-12) ? static_cast<float>(nsq / l1) : 0.0f;
}

// Encode a 128-dim key (already in R-WHT-32 (+) R-WHT-64 (+) R-WHT-32 basis) into RQ-BALSA-28
// using the 64-dim 1-bit RaBitQ sign sketch on dims [32..95].
// CRITICAL: r_k = sqrt(||k_hat_M - k_rq_M||_2^2 + ||k_hat_T||_2^2) is computed strictly from
// DEQUANTIZED k_hat and the exact decoded VRAM sketch k_rq_M = +/- alpha_m!
WBALSA_HD WBALSA_INLINE void encode_rqbalsa28_sign64_row(
    const float   k_rot[128],
    float         alpha_m,
    RqBalsa28Row* out_row,
    float         k_hat_out[128] = nullptr) noexcept
{
    float k_hat_local[128];
    float* k_hat = k_hat_out ? k_hat_out : k_hat_local;

    quantize_int4_group32_midriser(k_rot +  0, out_row->prefix_i4, &out_row->prefix_sc, k_hat + 0);

    uint8_t  tmp[16];
    uint16_t tmp_sc = 0u;
    quantize_int4_group32_midriser(k_rot + 32, tmp, &tmp_sc, k_hat + 32);
    quantize_int4_group32_midriser(k_rot + 64, tmp, &tmp_sc, k_hat + 64);
    quantize_int4_group32_midriser(k_rot + 96, tmp, &tmp_sc, k_hat + 96);

    for (int byte_i = 0; byte_i < 8; ++byte_i) {
        out_row->sketch_bits[byte_i] = 0u;
    }

    double res_sq = 0.0;
    for (int i = 0; i < 64; ++i) {
        const bool pos = (k_hat[32 + i] >= 0.0f);
        if (pos) {
            out_row->sketch_bits[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
        }
        const double k_rq = pos ? static_cast<double>(alpha_m) : -static_cast<double>(alpha_m);
        const double d = static_cast<double>(k_hat[32 + i]) - k_rq;
        res_sq += d * d;
    }
    for (int i = 96; i < 128; ++i) {
        const double v = static_cast<double>(k_hat[i]);
        res_sq += v * v;
    }
    float rk_upper = 0.0f;
    if (res_sq > 0.0) {
        const double ud = std::sqrt(res_sq) * (1.0 + 100.0 * 2.220446049250313e-16);
        rk_upper = static_cast<float>(ud);
        if (static_cast<double>(rk_upper) < ud && std::isfinite(rk_upper)) {
            rk_upper = bitcast_u32_f32(bitcast_f32_u32(rk_upper) + 1u);
        }
    }
    out_row->tail_norm_fp16 = static_cast<uint16_t>(f32_to_fp16_ceil_bits(rk_upper) & 0x7FFFu);
}

// Alternate RQ-BALSA-28 encoder: 32 x 2-bit mid-riser sketch ({-1.5,-0.5,+0.5,+1.5} * alpha_2b)
// on dims [32..63], exact residual over dims [32..127].
WBALSA_HD WBALSA_INLINE void encode_rqbalsa28_2bit32_row(
    const float   k_rot[128],
    float         alpha_2b,
    RqBalsa28Row* out_row,
    float         k_hat_out[128] = nullptr) noexcept
{
    float k_hat_local[128];
    float* k_hat = k_hat_out ? k_hat_out : k_hat_local;

    quantize_int4_group32_midriser(k_rot +  0, out_row->prefix_i4, &out_row->prefix_sc, k_hat + 0);

    uint8_t  tmp[16];
    uint16_t tmp_sc = 0u;
    quantize_int4_group32_midriser(k_rot + 32, tmp, &tmp_sc, k_hat + 32);
    quantize_int4_group32_midriser(k_rot + 64, tmp, &tmp_sc, k_hat + 64);
    quantize_int4_group32_midriser(k_rot + 96, tmp, &tmp_sc, k_hat + 96);

    for (int byte_i = 0; byte_i < 8; ++byte_i) {
        out_row->sketch_bits[byte_i] = 0u;
    }

    const float inv_a = (alpha_2b > 0.0f && std::isfinite(alpha_2b)) ? (1.0f / alpha_2b) : 0.0f;
    double res_sq = 0.0;
    for (int i = 0; i < 32; ++i) {
        int c = static_cast<int>(std::floor(k_hat[32 + i] * inv_a + 2.0f));
        c = (c < 0) ? 0 : ((c > 3) ? 3 : c);
        out_row->sketch_bits[i >> 2] |= static_cast<uint8_t>(c << ((i & 3) * 2));
        const double k_2b = (static_cast<double>(c) - 1.5) * static_cast<double>(alpha_2b);
        const double d = static_cast<double>(k_hat[32 + i]) - k_2b;
        res_sq += d * d;
    }
    for (int i = 64; i < 128; ++i) {
        const double v = static_cast<double>(k_hat[i]);
        res_sq += v * v;
    }
    float rk_upper = 0.0f;
    if (res_sq > 0.0) {
        const double ud = std::sqrt(res_sq) * (1.0 + 100.0 * 2.220446049250313e-16);
        rk_upper = static_cast<float>(ud);
        if (static_cast<double>(rk_upper) < ud && std::isfinite(rk_upper)) {
            rk_upper = bitcast_u32_f32(bitcast_f32_u32(rk_upper) + 1u);
        }
    }
    out_row->tail_norm_fp16 = static_cast<uint16_t>(f32_to_fp16_ceil_bits(rk_upper) & 0x7FFFu);
}

WBALSA_HD WBALSA_INLINE void decode_rqbalsa28_sign64_vram(
    const RqBalsa28Row& row,
    float alpha_m,
    float k_vram_out[96]) noexcept
{
    dequantize_int4_group32_midriser(row.prefix_i4, row.prefix_sc, k_vram_out);
    for (int i = 0; i < 64; ++i) {
        const bool pos = ((row.sketch_bits[i >> 3] >> (i & 7)) & 1u) != 0u;
        k_vram_out[32 + i] = pos ? alpha_m : -alpha_m;
    }
}

WBALSA_HD WBALSA_INLINE void decode_rqbalsa28_2bit32_vram(
    const RqBalsa28Row& row,
    float alpha_2b,
    float k_vram_out[64]) noexcept
{
    dequantize_int4_group32_midriser(row.prefix_i4, row.prefix_sc, k_vram_out);
    for (int i = 0; i < 32; ++i) {
        const uint32_t c = (row.sketch_bits[i >> 2] >> ((i & 3) * 2)) & 0x03u;
        k_vram_out[32 + i] = (static_cast<float>(c) - 1.5f) * alpha_2b;
    }
}

// ----------------------------------------------------------------------------
// Certified Signed-ReLU Cauchy-Schwarz Bounds (Tight Negative-Weight Heads!)
// ----------------------------------------------------------------------------

struct ScoreBounds {
    float lower = 0.0f;
    float upper = 0.0f;
};

// Exact FP64 signed-ReLU score: sum_h w_h * ReLU(q_h . k).
WBALSA_HD WBALSA_INLINE double score_signed_relu_f64(
    const float* q_heads, // [n_heads * dim], row-major
    const float* k_vec,   // [dim]
    const float* w_heads, // [n_heads]
    int n_heads,
    int dim = kHeadDim) noexcept
{
    double total = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q_heads + h * dim;
        double dot = 0.0;
        for (int d = 0; d < dim; ++d) {
            dot += static_cast<double>(qh[d]) * static_cast<double>(k_vec[d]);
        }
        if (dot > 0.0) {
            total += static_cast<double>(w_heads[h]) * dot;
        }
    }
    return total;
}

WBALSA_HD WBALSA_INLINE float score_signed_relu_f32(
    const float* q_heads,
    const float* k_vec,
    const float* w_heads,
    int n_heads,
    int dim = kHeadDim) noexcept
{
    return static_cast<float>(score_signed_relu_f64(q_heads, k_vec, w_heads, n_heads, dim));
}

// Core certified signed-ReLU interval for a single key given prefix dot z_P and error radius e_h >= 0:
//   For w_h >= 0:
//     lower_h = w_h * ReLU(z_P - e_h)
//     upper_h = w_h * ReLU(z_P + e_h)
//   For w_h < 0 (tight exact lower bound on penalty |w_h| * ReLU(z)):
//     lower_h = w_h * ReLU(z_P + e_h)
//     upper_h = w_h * ReLU(z_P - e_h)    (strictly tighter than naive 0.0!)
WBALSA_HD WBALSA_INLINE ScoreBounds wbalsa_head_bound_accumulate(
    double z_p,
    double e_h,
    double w_h,
    double& lo_acc,
    double& hi_acc) noexcept
{
    const double hi_arg = (w_h >= 0.0) ? (z_p + e_h) : (z_p - e_h);
    const double lo_arg = (w_h >= 0.0) ? (z_p - e_h) : (z_p + e_h);
    hi_acc += (hi_arg > 0.0) ? (w_h * hi_arg) : 0.0;
    lo_acc += (lo_arg > 0.0) ? (w_h * lo_arg) : 0.0;
    return ScoreBounds{static_cast<float>(lo_acc), static_cast<float>(hi_acc)};
}

// Certified bounds for W-BALSA-38 (r=64 prefix, tail norm FP8-ceil).
// q_tail_norms[h] must be upper bounds on ||q_h[64..127]||_2 (via l2_norm_upper_f32).
WBALSA_HD WBALSA_INLINE ScoreBounds wbalsa38_score_bounds(
    const float*       q_heads,      // [n_heads * 128]
    const float*       q_tail_norms, // [n_heads]
    const float*       w_heads,      // [n_heads]
    int                n_heads,
    const WBalsa38Row& row,
    float              tensor_norm_scale = 1.0f) noexcept
{
    const float kn_tail = decode_wbalsa38_tail_norm_ceil(row, tensor_norm_scale);
    if (!std::isfinite(kn_tail)) {
        return ScoreBounds{-std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::infinity()};
    }
    float kp[64];
    decode_wbalsa38_prefix(row, kp);

    double lo_acc = 0.0;
    double hi_acc = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q_heads + h * 128;
        double z_p = 0.0;
        double abs_dot = 0.0;
        for (int d = 0; d < 64; ++d) {
            const double prod = static_cast<double>(qh[d]) * static_cast<double>(kp[d]);
            z_p += prod;
            abs_dot += std::fabs(prod);
        }
        // Account for FP64 accumulation rounding over 64 terms (< 1e-13 relative).
        const double dot_slack = 128.0 * 2.220446049250313e-16 * abs_dot;
        const double e_h = static_cast<double>(q_tail_norms[h]) * static_cast<double>(kn_tail) + dot_slack;
        wbalsa_head_bound_accumulate(z_p, e_h, static_cast<double>(w_heads[h]), lo_acc, hi_acc);
    }
    // Round lower toward -inf, upper toward +inf across n_heads summation.
    const double sum_slack = static_cast<double>(n_heads + 4) * 2.220446049250313e-16 *
                             (std::fabs(lo_acc) + std::fabs(hi_acc));
    float lo_f = static_cast<float>(lo_acc - sum_slack);
    float hi_f = static_cast<float>(hi_acc + sum_slack);
    if (static_cast<double>(lo_f) > lo_acc - sum_slack && std::isfinite(lo_f)) {
        lo_f = std::nextafter(lo_f, -std::numeric_limits<float>::infinity());
    }
    if (static_cast<double>(hi_f) < hi_acc + sum_slack && std::isfinite(hi_f)) {
        hi_f = std::nextafter(hi_f, std::numeric_limits<float>::infinity());
    }
    return ScoreBounds{lo_f, hi_f};
}

// Certified bounds for RQ-BALSA-28 (64-dim 1-bit sign sketch on dims [32..95]).
// q_res_norms[h] must be upper bounds on ||q_h[32..127]||_2.
WBALSA_HD WBALSA_INLINE ScoreBounds rqbalsa28_sign64_score_bounds(
    const float*        q_heads,     // [n_heads * 128]
    const float*        q_res_norms, // [n_heads]
    const float*        w_heads,     // [n_heads]
    int                 n_heads,
    const RqBalsa28Row& row,
    float               alpha_m,
    const float*        exact_vault_tail_96 = nullptr) noexcept
{
    const float r_k = (exact_vault_tail_96 != nullptr)
        ? 0.0f
        : rqbalsa28_effective_residual_norm_ceil(row);
    if (!std::isfinite(r_k)) {
        return ScoreBounds{-std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::infinity()};
    }
    float k_vram[96];
    decode_rqbalsa28_sign64_vram(row, alpha_m, k_vram);

    double lo_acc = 0.0;
    double hi_acc = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q_heads + h * 128;
        double z_vram = 0.0;
        double abs_dot = 0.0;
        if (exact_vault_tail_96 != nullptr) {
            for (int d = 0; d < 32; ++d) {
                const double prod = static_cast<double>(qh[d]) * static_cast<double>(k_vram[d]);
                z_vram += prod;
                abs_dot += std::fabs(prod);
            }
            for (int d = 0; d < 96; ++d) {
                const double prod = static_cast<double>(qh[32 + d]) * static_cast<double>(exact_vault_tail_96[d]);
                z_vram += prod;
                abs_dot += std::fabs(prod);
            }
        } else {
            for (int d = 0; d < 96; ++d) {
                const double prod = static_cast<double>(qh[d]) * static_cast<double>(k_vram[d]);
                z_vram += prod;
                abs_dot += std::fabs(prod);
            }
        }
        const double dot_slack = 256.0 * 2.220446049250313e-16 * abs_dot;
        const double e_h = static_cast<double>(q_res_norms[h]) * static_cast<double>(r_k) + dot_slack;
        wbalsa_head_bound_accumulate(z_vram, e_h, static_cast<double>(w_heads[h]), lo_acc, hi_acc);
    }
    const double sum_slack = static_cast<double>(n_heads + 4) * 2.220446049250313e-16 *
                             (std::fabs(lo_acc) + std::fabs(hi_acc));
    float lo_f = static_cast<float>(lo_acc - sum_slack);
    float hi_f = static_cast<float>(hi_acc + sum_slack);
    if (static_cast<double>(lo_f) > lo_acc - sum_slack && std::isfinite(lo_f)) {
        lo_f = std::nextafter(lo_f, -std::numeric_limits<float>::infinity());
    }
    if (static_cast<double>(hi_f) < hi_acc + sum_slack && std::isfinite(hi_f)) {
        hi_f = std::nextafter(hi_f, std::numeric_limits<float>::infinity());
    }
    return ScoreBounds{lo_f, hi_f};
}

// Certified bounds for RQ-BALSA-28 (32-dim 2-bit sketch on dims [32..63]).
WBALSA_HD WBALSA_INLINE ScoreBounds rqbalsa28_2bit32_score_bounds(
    const float*        q_heads,     // [n_heads * 128]
    const float*        q_res_norms, // [n_heads]
    const float*        w_heads,     // [n_heads]
    int                 n_heads,
    const RqBalsa28Row& row,
    float               alpha_2b) noexcept
{
    const float r_k = rqbalsa28_effective_residual_norm_ceil(row);
    if (!std::isfinite(r_k)) {
        return ScoreBounds{-std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::infinity()};
    }
    float k_vram[64];
    decode_rqbalsa28_2bit32_vram(row, alpha_2b, k_vram);

    double lo_acc = 0.0;
    double hi_acc = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q_heads + h * 128;
        double z_vram = 0.0;
        double abs_dot = 0.0;
        for (int d = 0; d < 64; ++d) {
            const double prod = static_cast<double>(qh[d]) * static_cast<double>(k_vram[d]);
            z_vram += prod;
            abs_dot += std::fabs(prod);
        }
        const double dot_slack = 256.0 * 2.220446049250313e-16 * abs_dot;
        const double e_h = static_cast<double>(q_res_norms[h]) * static_cast<double>(r_k) + dot_slack;
        wbalsa_head_bound_accumulate(z_vram, e_h, static_cast<double>(w_heads[h]), lo_acc, hi_acc);
    }
    const double sum_slack = static_cast<double>(n_heads + 4) * 2.220446049250313e-16 *
                             (std::fabs(lo_acc) + std::fabs(hi_acc));
    float lo_f = static_cast<float>(lo_acc - sum_slack);
    float hi_f = static_cast<float>(hi_acc + sum_slack);
    if (static_cast<double>(lo_f) > lo_acc - sum_slack && std::isfinite(lo_f)) {
        lo_f = std::nextafter(lo_f, -std::numeric_limits<float>::infinity());
    }
    if (static_cast<double>(hi_f) < hi_acc + sum_slack && std::isfinite(hi_f)) {
        hi_f = std::nextafter(hi_f, std::numeric_limits<float>::infinity());
    }
    return ScoreBounds{lo_f, hi_f};
}

// ----------------------------------------------------------------------------
// Layout 3: Page-BALSA (Lossless 64-Token Bounding Ball + 10-bit Angular Bucket)
// ----------------------------------------------------------------------------

// 10-bit angular bucket ID [0..1023] from sign of (v[b] - mean_v[b]) for b = 0..9.
WBALSA_HD WBALSA_INLINE uint16_t compute_angular_bucket_10b(
    const float* v,
    const float* mean_v = nullptr) noexcept
{
    uint16_t code = 0u;
    for (int b = 0; b < kAngularBucketBits; ++b) {
        const float val = mean_v ? (v[b] - mean_v[b]) : v[b];
        if (val >= 0.0f) {
            code |= static_cast<uint16_t>(1u << b);
        }
    }
    return code;
}

// Contiguous 64-token Page-BALSA bounding ball (FP32 center for ultra-tight pruning).
struct PageBalsa64 {
    float    center_p[64];
    float    radius_p;
    float    max_tail_norm;
    uint16_t bucket_id;
    uint16_t count;
    uint32_t page_start;
};

// Compact 68 B/bucket Page-BALSA entry (34.0 MiB @ 4M x 8L x 1,024 buckets/64K chunk):
// radius_p_fp16 is computed STRICTLY around the DEQUANTIZED FP8 centroid mu_hat!
struct PageBalsaBucket68 {
    uint8_t  center_p_fp8[64];
    uint16_t radius_p_fp16;
    uint16_t max_tail_fp16;
};
static_assert(sizeof(PageBalsaBucket68) == 68, "PageBalsaBucket68 must be exactly 68 bytes");

// Build a contiguous PageBalsa64 from up to 64 WBalsa38Row entries.
WBALSA_HD WBALSA_INLINE void build_page_balsa64(
    const WBalsa38Row* rows,
    int                count,
    uint32_t           page_start,
    float              tensor_norm_scale,
    PageBalsa64*       out_page,
    const float*       global_mean_p = nullptr) noexcept
{
    for (int d = 0; d < 64; ++d) {
        out_page->center_p[d] = 0.0f;
    }
    out_page->page_start = page_start;
    out_page->count = static_cast<uint16_t>(count > 0 ? count : 0);
    if (count <= 0) {
        out_page->radius_p = 0.0f;
        out_page->max_tail_norm = 0.0f;
        out_page->bucket_id = 0u;
        return;
    }

    float kp[64];
    double sum_p[64] = {};
    float max_tail = 0.0f;
    for (int i = 0; i < count; ++i) {
        decode_wbalsa38_prefix(rows[i], kp);
        for (int d = 0; d < 64; ++d) {
            sum_p[d] += static_cast<double>(kp[d]);
        }
        const float tn = decode_wbalsa38_tail_norm_ceil(rows[i], tensor_norm_scale);
        if (tn > max_tail) max_tail = tn;
    }
    const double inv_c = 1.0 / static_cast<double>(count);
    for (int d = 0; d < 64; ++d) {
        out_page->center_p[d] = static_cast<float>(sum_p[d] * inv_c);
    }

    // Radius strictly around the stored FP32 center_p!
    float max_rad = 0.0f;
    for (int i = 0; i < count; ++i) {
        decode_wbalsa38_prefix(rows[i], kp);
        const float dist = l2_dist_upper_f32(kp, out_page->center_p, 64);
        if (dist > max_rad) max_rad = dist;
    }
    out_page->radius_p = max_rad;
    out_page->max_tail_norm = max_tail;
    out_page->bucket_id = compute_angular_bucket_10b(out_page->center_p, global_mean_p);
}

// Build a compact 68 B PageBalsaBucket68 from dequantized k_hat_p rows selected by indices.
// CRITICAL: radius_p_fp16 is measured around the DEQUANTIZED FP8 centroid mu_hat!
inline void build_page_balsa_bucket68(
    const float*       k_hat_p_all,     // [N * 64]
    const float*       k_hat_t_norm_all,// [N] (upper-bounded ||k_hat_T||_2 per token)
    const int32_t*     member_idx,
    int                count,
    PageBalsaBucket68* out_bucket) noexcept
{
    if (count <= 0) {
        std::memset(out_bucket, 0, sizeof(*out_bucket));
        return;
    }
    double sum_p[64] = {};
    float max_tail = 0.0f;
    for (int i = 0; i < count; ++i) {
        const int32_t idx = member_idx[i];
        const float* kp = k_hat_p_all + static_cast<size_t>(idx) * 64;
        for (int d = 0; d < 64; ++d) {
            sum_p[d] += static_cast<double>(kp[d]);
        }
        const float tn = k_hat_t_norm_all[idx];
        if (tn > max_tail) max_tail = tn;
    }
    const double inv_c = 1.0 / static_cast<double>(count);
    float mu_hat[64];
    for (int d = 0; d < 64; ++d) {
        const uint8_t code = f32_to_fp8_e4m3fn_rn_code(static_cast<float>(sum_p[d] * inv_c));
        out_bucket->center_p_fp8[d] = code;
        mu_hat[d] = fp8_e4m3fn_code_to_f32(code);
    }
    float max_rad = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float* kp = k_hat_p_all + static_cast<size_t>(member_idx[i]) * 64;
        const float dist = l2_dist_upper_f32(kp, mu_hat, 64);
        if (dist > max_rad) max_rad = dist;
    }
    out_bucket->radius_p_fp16 = f32_to_fp16_ceil_bits(max_rad);
    out_bucket->max_tail_fp16 = f32_to_fp16_ceil_bits(max_tail);
}

// Certified lossless bounding-ball interval over an entire page / angular bucket:
//   min_{k in page} s_hat(q, k) >= lower,   max_{k in page} s_hat(q, k) <= upper.
WBALSA_HD WBALSA_INLINE ScoreBounds page_balsa_ball_bounds(
    const float* q_heads,      // [n_heads * 128]
    const float* q_pref_norms, // [n_heads] upper bound on ||q_h[0..63]||_2
    const float* q_tail_norms, // [n_heads] upper bound on ||q_h[64..127]||_2
    const float* w_heads,      // [n_heads]
    int          n_heads,
    const float  center_p[64],
    float        radius_p,
    float        max_tail_norm) noexcept
{
    if (!std::isfinite(radius_p) || !std::isfinite(max_tail_norm)) {
        return ScoreBounds{-std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::infinity()};
    }
    double lo_acc = 0.0;
    double hi_acc = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q_heads + h * 128;
        double z_c = 0.0;
        double abs_dot = 0.0;
        for (int d = 0; d < 64; ++d) {
            const double prod = static_cast<double>(qh[d]) * static_cast<double>(center_p[d]);
            z_c += prod;
            abs_dot += std::fabs(prod);
        }
        const double dot_slack = 128.0 * 2.220446049250313e-16 * abs_dot;
        const double e_h =
            static_cast<double>(q_pref_norms[h]) * static_cast<double>(radius_p) +
            static_cast<double>(q_tail_norms[h]) * static_cast<double>(max_tail_norm) +
            dot_slack;
        wbalsa_head_bound_accumulate(z_c, e_h, static_cast<double>(w_heads[h]), lo_acc, hi_acc);
    }
    const double sum_slack = static_cast<double>(n_heads + 4) * 2.220446049250313e-16 *
                             (std::fabs(lo_acc) + std::fabs(hi_acc));
    float lo_f = static_cast<float>(lo_acc - sum_slack);
    float hi_f = static_cast<float>(hi_acc + sum_slack);
    if (static_cast<double>(lo_f) > lo_acc - sum_slack && std::isfinite(lo_f)) {
        lo_f = std::nextafter(lo_f, -std::numeric_limits<float>::infinity());
    }
    if (static_cast<double>(hi_f) < hi_acc + sum_slack && std::isfinite(hi_f)) {
        hi_f = std::nextafter(hi_f, std::numeric_limits<float>::infinity());
    }
    return ScoreBounds{lo_f, hi_f};
}

WBALSA_HD WBALSA_INLINE ScoreBounds page_balsa64_bounds(
    const float*       q_heads,
    const float*       q_pref_norms,
    const float*       q_tail_norms,
    const float*       w_heads,
    int                n_heads,
    const PageBalsa64& page) noexcept
{
    return page_balsa_ball_bounds(
        q_heads, q_pref_norms, q_tail_norms, w_heads, n_heads,
        page.center_p, page.radius_p, page.max_tail_norm);
}

WBALSA_HD WBALSA_INLINE ScoreBounds page_balsa_bucket68_bounds(
    const float*             q_heads,
    const float*             q_pref_norms,
    const float*             q_tail_norms,
    const float*             w_heads,
    int                      n_heads,
    const PageBalsaBucket68& bucket) noexcept
{
    float mu_hat[64];
    for (int d = 0; d < 64; ++d) {
        mu_hat[d] = fp8_e4m3fn_code_to_f32(bucket.center_p_fp8[d]);
    }
    return page_balsa_ball_bounds(
        q_heads, q_pref_norms, q_tail_norms, w_heads, n_heads,
        mu_hat,
        fp16_bits_to_f32(bucket.radius_p_fp16),
        fp16_bits_to_f32(bucket.max_tail_fp16));
}

// ----------------------------------------------------------------------------
// GVR Threshold Seeding & Certified Exact Top-K (Host Reference / Verification)
// ----------------------------------------------------------------------------

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

struct ScoredToken {
    double  score = -std::numeric_limits<double>::infinity();
    int32_t idx   = std::numeric_limits<int32_t>::max();
};

inline bool scored_token_better(const ScoredToken& a, const ScoredToken& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    return a.idx < b.idx;
}

struct GvrSeedConfig {
    int recent_count  = 256;
    int sink_count    = 32;
    int strided_count = 0; // 0 => auto max(topk, 256) evenly spaced samples
};

struct GvrSeedResult {
    double               tau_score = -std::numeric_limits<double>::infinity();
    int32_t              tau_idx   = std::numeric_limits<int32_t>::max();
    bool                 active    = false; // true iff >= topk unique seeds evaluated
    std::vector<int32_t> seed_indices;
    std::vector<ScoredToken> initial_topk;  // sorted best-first, size <= topk
};

// Provably lossless GVR threshold seeding from [recent_256 U sink_32 U strided].
// Since initial_topk contains K distinct REAL indices from [0, n_tokens), the global
// K-th best score tau* ALWAYS satisfies (tau*, idx*) >= (tau_score, tau_idx) under
// strict total order (score DESC, idx ASC).
template <typename ScoreFn>
inline GvrSeedResult seed_topk_threshold(
    int                  n_tokens,
    int                  topk,
    ScoreFn&&            exact_score_fn,
    const GvrSeedConfig& cfg = GvrSeedConfig{})
{
    GvrSeedResult res;
    if (n_tokens <= 0 || topk <= 0) {
        return res;
    }
    const int eff_k = std::min(n_tokens, topk);
    std::vector<uint8_t> seen(static_cast<size_t>(n_tokens), 0u);
    auto add_idx = [&](int idx) {
        if (idx >= 0 && idx < n_tokens && seen[static_cast<size_t>(idx)] == 0u) {
            seen[static_cast<size_t>(idx)] = 1u;
            res.seed_indices.push_back(static_cast<int32_t>(idx));
        }
    };

    // 1. sink_32: [0, min(n_tokens, sink_count))
    const int sink_end = std::min(n_tokens, std::max(0, cfg.sink_count));
    for (int i = 0; i < sink_end; ++i) {
        add_idx(i);
    }
    // 2. recent_256: [max(0, n_tokens - recent_count), n_tokens)
    const int rec_start = std::max(0, n_tokens - std::max(0, cfg.recent_count));
    for (int i = rec_start; i < n_tokens; ++i) {
        add_idx(i);
    }
    // 3. strided: evenly spaced across [0, n_tokens)
    const int target_strided = (cfg.strided_count > 0) ? cfg.strided_count : std::max(eff_k, 256);
    const int stride = std::max(1, n_tokens / std::max(1, target_strided));
    for (int i = 0; i < n_tokens; i += stride) {
        add_idx(i);
    }

    std::vector<ScoredToken> scored;
    scored.reserve(res.seed_indices.size());
    for (int32_t idx : res.seed_indices) {
        scored.push_back(ScoredToken{exact_score_fn(idx), idx});
    }
    const size_t keep = std::min(scored.size(), static_cast<size_t>(eff_k));
    std::partial_sort(
        scored.begin(),
        scored.begin() + static_cast<std::ptrdiff_t>(keep),
        scored.end(),
        scored_token_better);
    scored.resize(keep);
    res.initial_topk = std::move(scored);
    if (static_cast<int>(res.initial_topk.size()) == eff_k) {
        res.active = true;
        res.tau_score = res.initial_topk.back().score;
        res.tau_idx   = res.initial_topk.back().idx;
    }
    return res;
}

// Mark the top ceil(vault_frac * n) rows by residual norm as OOD Vault resident (bit 15).
inline int mark_rqbalsa28_ood_vault(
    std::vector<RqBalsa28Row>& rows,
    float vault_frac = kDefaultRqVaultFrac)
{
    const size_t n = rows.size();
    if (n == 0 || vault_frac <= 0.0f) return 0;
    const size_t n_vault = std::min(n, std::max<size_t>(1, static_cast<size_t>(std::ceil(vault_frac * static_cast<float>(n)))));
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (auto& r : rows) {
        rqbalsa28_set_vault(&r, false);
    }
    std::nth_element(
        order.begin(),
        order.begin() + static_cast<std::ptrdiff_t>(n_vault),
        order.end(),
        [&](size_t a, size_t b) {
            const float ra = rqbalsa28_raw_residual_norm_ceil(rows[a]);
            const float rb = rqbalsa28_raw_residual_norm_ceil(rows[b]);
            if (ra != rb) return ra > rb;
            return a < b;
        });
    for (size_t i = 0; i < n_vault; ++i) {
        rqbalsa28_set_vault(&rows[order[i]], true);
    }
    return static_cast<int>(n_vault);
}

struct ExactTopKStats {
    int    n_tokens               = 0;
    int    topk                   = 0;
    int    pages_total            = 0;
    int    pages_skipped          = 0;
    int    seed_tokens            = 0;
    int    tokens_after_page_skip = 0;
    int    survivors_exact_eval   = 0; // non-seed tokens passing W-BALSA-38 U >= tau
    double gvr_initial_tau        = -std::numeric_limits<double>::infinity();
    double final_tau              = -std::numeric_limits<double>::infinity();
    std::vector<int32_t> topk_indices;
};

// Certified Exact Top-K combining:
//   1. GVR threshold seeding [recent_256 U sink_32 U strided]
//   2. Page-BALSA 64-token bounding-ball skip (0 FN!)
//   3. Token-level W-BALSA-38 certified upper bound U_tok >= tau (0 FN!)
//   4. Exact dequantized scoring on survivors (dynamic threshold tightening)
// Returns 100.000% identical Top-K to brute-force over exact_k_hat (under score DESC, idx ASC).
inline ExactTopKStats certified_exact_topk_wbalsa38(
    const float*                    q_heads,           // [n_heads * 128]
    const float*                    w_heads,           // [n_heads]
    int                             n_heads,
    const std::vector<WBalsa38Row>& wbalsa_rows,
    const std::vector<PageBalsa64>& pages,
    const float*                    exact_k_hat_all,   // [n_tokens * 128]
    int                             topk,
    float                           tensor_norm_scale = 1.0f,
    const GvrSeedConfig&            gvr_cfg = GvrSeedConfig{})
{
    ExactTopKStats st;
    const int n = static_cast<int>(wbalsa_rows.size());
    st.n_tokens = n;
    st.topk = std::min(n, std::max(0, topk));
    st.pages_total = static_cast<int>(pages.size());
    if (n <= 0 || st.topk <= 0) {
        return st;
    }

    std::vector<float> q_pref_norms(static_cast<size_t>(n_heads));
    std::vector<float> q_tail_norms(static_cast<size_t>(n_heads));
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q_heads + static_cast<size_t>(h) * 128;
        q_pref_norms[static_cast<size_t>(h)] = l2_norm_upper_f32(qh, 64);
        q_tail_norms[static_cast<size_t>(h)] = l2_norm_upper_f32(qh + 64, 64);
    }

    auto exact_score = [&](int32_t idx) -> double {
        return score_signed_relu_f64(q_heads, exact_k_hat_all + static_cast<size_t>(idx) * 128, w_heads, n_heads, 128);
    };

    // Step 1: GVR Threshold Seeding (provably lossless!)
    GvrSeedResult gvr = seed_topk_threshold(n, st.topk, exact_score, gvr_cfg);
    st.seed_tokens = static_cast<int>(gvr.seed_indices.size());
    st.gvr_initial_tau = gvr.tau_score;

    std::vector<uint8_t> already_eval(static_cast<size_t>(n), 0u);
    for (int32_t idx : gvr.seed_indices) {
        already_eval[static_cast<size_t>(idx)] = 1u;
    }

    // Min-heap comparator: worst of Top-K sits at heap.front().
    auto worst_first = [](const ScoredToken& a, const ScoredToken& b) {
        return scored_token_better(a, b);
    };
    std::vector<ScoredToken> heap = gvr.initial_topk;
    std::make_heap(heap.begin(), heap.end(), worst_first);

    auto can_enter = [&](float upper_f, int32_t idx_hint) -> bool {
        if (static_cast<int>(heap.size()) < st.topk) return true;
        const double ud = static_cast<double>(upper_f);
        const ScoredToken& w = heap.front();
        if (ud > w.score) return true;
        if (ud == w.score && idx_hint < w.idx) return true;
        return false;
    };

    auto try_push = [&](double sc, int32_t idx) {
        const ScoredToken cand{sc, idx};
        if (static_cast<int>(heap.size()) < st.topk) {
            heap.push_back(cand);
            std::push_heap(heap.begin(), heap.end(), worst_first);
        } else if (scored_token_better(cand, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), worst_first);
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end(), worst_first);
        }
    };

    // Step 2 & 3: Page-BALSA skip -> W-BALSA-38 per-token upper bound -> exact survivor eval
    for (const PageBalsa64& pg : pages) {
        const ScoreBounds pb = page_balsa64_bounds(
            q_heads, q_pref_norms.data(), q_tail_norms.data(), w_heads, n_heads, pg);
        if (!can_enter(pb.upper, static_cast<int32_t>(pg.page_start))) {
            ++st.pages_skipped;
            continue;
        }
        const int p_begin = static_cast<int>(pg.page_start);
        const int p_end = std::min(n, p_begin + static_cast<int>(pg.count));
        for (int idx = p_begin; idx < p_end; ++idx) {
            if (already_eval[static_cast<size_t>(idx)] != 0u) {
                continue;
            }
            ++st.tokens_after_page_skip;
            const ScoreBounds tb = wbalsa38_score_bounds(
                q_heads, q_tail_norms.data(), w_heads, n_heads,
                wbalsa_rows[static_cast<size_t>(idx)], tensor_norm_scale);
            if (can_enter(tb.upper, static_cast<int32_t>(idx))) {
                ++st.survivors_exact_eval;
                try_push(exact_score(static_cast<int32_t>(idx)), static_cast<int32_t>(idx));
            }
        }
    }

    std::sort(heap.begin(), heap.end(), scored_token_better);
    st.final_tau = heap.back().score;
    st.topk_indices.reserve(heap.size());
    for (const auto& t : heap) {
        st.topk_indices.push_back(t.idx);
    }
    return st;
}

#endif // !__CUDA_ARCH__ && !__HIP_DEVICE_COMPILE__

} // namespace wbalsa
} // namespace nemochonk
} // namespace hf
