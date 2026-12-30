#pragma once

// ============================================================================
// Wave-100 Patch 05 (Pure Wildcard) — AG-Monoid
// Contractive Rank-3 Householder-Affine Monoid State Teleportation
//
// Pure C++20 (+ optional host-only AVX-512 / F16C) header with ZERO CUDA/HIP
// kernel dependencies. Safe to include from both host .cpp TUs and HIP .cu TUs.
//
// Strictly gated by NEFON_AG_MONOID_TELEPORT=1 (default "0").
// When disabled, callers observe 0 B host RAM, 0 B GPU VRAM, and exact base
// behavior (100% bit-identical to f90c8858).
//
// Mathematical Contract (Theorem AGM-1):
//   1. Strict Spectral Contraction (zero overflow for any context length):
//        A_t = alpha_t * prod_{r=1..3} (I - beta_{t,r} * k_{t,r} k_{t,r}^T)
//        alpha_t in (0, 1), beta_{t,r} in (0, 1), ||k_{t,r}||_2 = 1
//        => ||A_t||_2 <= alpha_t < 1,  ||M_{[t1, t2)}||_2 <= prod alpha_t < 1.
//   2. Exact Associative Affine Monoid:
//        (M_1, C_1) o (M_2, C_2) = (M_1 * M_2,  C_1 * M_2 + C_2)
//        S_total = (((S_0 M_{F_1} + C_{F_1}) M_{F_2} + C_{F_2}) ...)
//   3. Zero-C_seg Exact Middle-Edit Cancellation:
//        S_T^new = S_T^old + (S_{t_b}^new - S_{t_b}^old) * M_{[t_b, T)}
//   4. Decay-Spectrum Sparsity (Core v7.5-S):
//        689 / 768 GDP-H3 heads (HL_0 < 1000) decay to < 4.7e-13 over L >= 8192.
//        Only the 79 ultra-long anchor heads (HL_0 >= 1000) need M_seg stored:
//        79 * 128 * 128 * 2 B (FP16) = 2,588,672 B = 2.46875 MiB host RAM/doc,
//        0 B GPU VRAM!
// ============================================================================

#include "nemochonk_gdp_spectral_anchor.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#  if defined(__AVX512F__) || defined(__F16C__)
#    include <immintrin.h>
#  endif
#endif

namespace hf {
namespace nemochonk {
namespace ag_monoid {

inline constexpr int    kDk                        = 128;
inline constexpr int    kDv                        = 64;
inline constexpr int    kRank                      = 3;
inline constexpr int    kCoreGdpLayers             = gdp_spectral_anchor::kCoreV7GdpLayers; // 32
inline constexpr int    kCoreGdpHeadsPerLayer      = gdp_spectral_anchor::kCoreV7GdpHeads;  // 24
inline constexpr int    kCoreTotalGdpHeads         = gdp_spectral_anchor::kCoreV7MaskBits;  // 768
inline constexpr int    kMinAnchorHeads            = 1;
inline constexpr int    kMaxAnchorHeads            = kCoreTotalGdpHeads;                    // 768
inline constexpr int    kDefaultAnchorHeads        = 79;
inline constexpr double kAnchorHalfLifeThreshold   = 1000.0;
inline constexpr size_t kDecaySparsityMinLen       = 8192u;
inline constexpr size_t kMatrixElemsM              = static_cast<size_t>(kDk) * static_cast<size_t>(kDk);     // 16384
inline constexpr size_t kMatrixBytesMFp16          = kMatrixElemsM * sizeof(uint16_t);                        // 32 KiB
inline constexpr size_t kStateElemsS               = static_cast<size_t>(kDv) * static_cast<size_t>(kDk);     // 8192
inline constexpr size_t kStateBytesSFp32           = kStateElemsS * sizeof(float);                            // 32 KiB
inline constexpr size_t kDefaultAnchorDocMBytes    = static_cast<size_t>(kDefaultAnchorHeads) * kMatrixBytesMFp16; // 2.46875 MiB
inline constexpr double kMaxSpectralExcess         = 1e-4;
inline constexpr double kMaxAllowedSpectralNorm    = 1.0 + kMaxSpectralExcess;
inline constexpr double kHouseholderUnitNormTol    = 1e-5;
inline constexpr int    kDefaultNormPowerIters     = 64;
inline constexpr double kDefaultNormPowerTol       = 1e-12;

enum class Status : uint8_t {
    Ok = 0,
    Disabled,
    NullPointer,
    HeadCountMismatch,
    InvalidAnchorHeads,
    InvalidHouseholderParams,
    NonFiniteMatrix,
    SpectralNormExceeded,
    DocNotFound,
    DuplicateDocId,
    RopeNotZero,
    InvalidSegment,
    EditEntryNotFound,
};

inline const char* status_name(Status s) noexcept {
    switch (s) {
        case Status::Ok:                       return "ok";
        case Status::Disabled:                 return "disabled";
        case Status::NullPointer:              return "null_pointer";
        case Status::HeadCountMismatch:        return "head_count_mismatch";
        case Status::InvalidAnchorHeads:       return "invalid_anchor_heads";
        case Status::InvalidHouseholderParams: return "invalid_householder_params";
        case Status::NonFiniteMatrix:          return "non_finite_matrix";
        case Status::SpectralNormExceeded:     return "spectral_norm_exceeded";
        case Status::DocNotFound:              return "doc_not_found";
        case Status::DuplicateDocId:           return "duplicate_doc_id";
        case Status::RopeNotZero:              return "rope_not_zero";
        case Status::InvalidSegment:           return "invalid_segment";
        case Status::EditEntryNotFound:        return "edit_entry_not_found";
    }
    return "unknown";
}

inline int clamp_anchor_heads(int raw) noexcept {
    return std::clamp(raw, kMinAnchorHeads, kMaxAnchorHeads);
}

// ----------------------------------------------------------------------------
// Portable IEEE-754 binary16 conversions (host F16C fast path when available)
// ----------------------------------------------------------------------------
inline bool fp16_is_finite(uint16_t bits) noexcept {
    return (bits & 0x7C00u) != 0x7C00u;
}

inline uint16_t fp32_to_fp16_bits(float value) noexcept {
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    uint32_t f = 0;
    std::memcpy(&f, &value, sizeof(f));
    const uint32_t sign = (f >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = f & 0x007FFFFFu;

    if (((f >> 23) & 0xFFu) == 0xFFu) {
        // Inf or NaN
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u);
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t rounded = (mant + half_lsb - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    // Round-to-nearest-even
    const uint32_t round_add = 0x00000FFFu + ((mant >> 13) & 1u);
    mant += round_add;
    uint32_t h_exp = static_cast<uint32_t>(exp);
    if (mant & 0x00800000u) {
        mant = 0u;
        ++h_exp;
        if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | (mant >> 13));
#endif
}

inline float fp16_bits_to_fp32(uint16_t bits) noexcept {
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && defined(__F16C__)
    return _cvtsh_ss(bits);
#else
    const uint32_t sign = (static_cast<uint32_t>(bits & 0x8000u)) << 16;
    const uint32_t exp  = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 15u + 1u;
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
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

inline bool all_fp16_finite(const uint16_t* data, size_t count) noexcept {
    if (count == 0u) return true;
    if (!data) return false;
    size_t i = 0u;
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i exp_mask = _mm512_set1_epi16(0x7C00);
    for (; i + 32u <= count; i += 32u) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
        const __m512i e = _mm512_and_si512(v, exp_mask);
        if (_mm512_cmpeq_epi16_mask(e, exp_mask) != 0u) return false;
    }
#endif
    for (; i < count; ++i) {
        if (!fp16_is_finite(data[i])) return false;
    }
    return true;
}

inline bool all_f32_finite(const float* data, size_t count) noexcept {
    if (count == 0u) return true;
    if (!data) return false;
    for (size_t i = 0u; i < count; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

inline bool all_f64_finite(const double* data, size_t count) noexcept {
    if (count == 0u) return true;
    if (!data) return false;
    for (size_t i = 0u; i < count; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

inline void convert_f64_to_fp16(const double* src, uint16_t* dst, size_t count) noexcept {
    for (size_t i = 0u; i < count; ++i) {
        dst[i] = fp32_to_fp16_bits(static_cast<float>(src[i]));
    }
}

inline void convert_f32_to_fp16(const float* src, uint16_t* dst, size_t count) noexcept {
    size_t i = 0u;
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && defined(__AVX512F__) && defined(__F16C__)
    for (; i + 16u <= count; i += 16u) {
        const __m512 v = _mm512_loadu_ps(src + i);
        const __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), h);
    }
#endif
    for (; i < count; ++i) {
        dst[i] = fp32_to_fp16_bits(src[i]);
    }
}

inline void convert_fp16_to_f64(const uint16_t* src, double* dst, size_t count) noexcept {
    for (size_t i = 0u; i < count; ++i) {
        dst[i] = static_cast<double>(fp16_bits_to_fp32(src[i]));
    }
}

inline void convert_fp16_to_f32(const uint16_t* src, float* dst, size_t count) noexcept {
    size_t i = 0u;
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && defined(__AVX512F__) && defined(__F16C__)
    for (; i + 16u <= count; i += 16u) {
        const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m512 v = _mm512_cvtph_ps(h);
        _mm512_storeu_ps(dst + i, v);
    }
#endif
    for (; i < count; ++i) {
        dst[i] = fp16_bits_to_fp32(src[i]);
    }
}

// ----------------------------------------------------------------------------
// Decay-Spectrum Sparsity Helpers (aligned with W88-T2 gdp_spectral_anchor)
// ----------------------------------------------------------------------------
inline double decay_bound_at_len(double hl_0, size_t seg_len) noexcept {
    if (!std::isfinite(hl_0)) return (hl_0 > 0.0) ? 1.0 : 0.0;
    if (hl_0 <= 0.0) return 0.0;
    return std::pow(2.0, -static_cast<double>(seg_len) / hl_0);
}

// Selects up to max_heads GDP-H3 anchor heads with HL_0 >= hl_threshold,
// sorted by ascending flat head index (layer * n_heads + head).
// When more than max_heads qualify, keeps the top max_heads longest-HL_0 heads
// before sorting indices ascending.
inline std::vector<uint16_t> select_anchor_heads_by_hl0(
    const float* a_log_all,
    const float* dt_bias_all,
    int n_layers,
    int n_heads_per_layer,
    bool has_lower_bound = false,
    float lower_bound = 0.0f,
    double hl_threshold = kAnchorHalfLifeThreshold,
    int max_heads = kDefaultAnchorHeads)
{
    std::vector<uint16_t> out;
    if (!a_log_all || !dt_bias_all || n_layers <= 0 || n_heads_per_layer <= 0 || max_heads <= 0) {
        return out;
    }
    const int total = n_layers * n_heads_per_layer;
    if (total > kCoreTotalGdpHeads) return out;
    struct Candidate {
        double hl;
        uint16_t idx;
    };
    std::vector<Candidate> cands;
    cands.reserve(static_cast<size_t>(total));
    for (int idx = 0; idx < total; ++idx) {
        const double hl = gdp_spectral_anchor::compute_half_life_tokens(
            a_log_all[idx], dt_bias_all[idx], has_lower_bound, lower_bound);
        if (hl >= hl_threshold) {
            cands.push_back(Candidate{hl, static_cast<uint16_t>(idx)});
        }
    }
    if (static_cast<int>(cands.size()) > max_heads) {
        std::partial_sort(
            cands.begin(), cands.begin() + max_heads, cands.end(),
            [](const Candidate& a, const Candidate& b) {
                if (a.hl != b.hl) return a.hl > b.hl;
                return a.idx < b.idx;
            });
        cands.resize(static_cast<size_t>(max_heads));
    }
    out.reserve(cands.size());
    for (const auto& c : cands) out.push_back(c.idx);
    std::sort(out.begin(), out.end());
    return out;
}

inline bool validate_anchor_head_indices(
    const std::vector<uint16_t>& indices,
    int expected_count) noexcept
{
    if (expected_count < kMinAnchorHeads || expected_count > kMaxAnchorHeads) return false;
    if (static_cast<int>(indices.size()) != expected_count) return false;
    for (size_t i = 0u; i < indices.size(); ++i) {
        if (indices[i] >= kCoreTotalGdpHeads) return false;
        if (i > 0u && indices[i] <= indices[i - 1u]) return false; // strictly ascending & unique
    }
    return true;
}

// ----------------------------------------------------------------------------
// Spectral Norm Estimator (returns +inf on non-finite input)
// Combines exact row/col norm lower bounds with symmetric power iteration on
// M^T M (seeded from the max-norm row so spikes cannot hide from iteration).
// ----------------------------------------------------------------------------
template <typename ElemAccessor>
inline double estimate_spectral_norm_128_impl(
    ElemAccessor&& elem,
    int max_iters = kDefaultNormPowerIters,
    double tol = kDefaultNormPowerTol) noexcept
{
    double max_row_norm_sq = 0.0;
    int max_row = 0;
    std::array<double, kDk> col_norm_sq{};
    col_norm_sq.fill(0.0);

    for (int i = 0; i < kDk; ++i) {
        double r_sq = 0.0;
        for (int j = 0; j < kDk; ++j) {
            const double v = elem(i, j);
            if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
            const double v2 = v * v;
            r_sq += v2;
            col_norm_sq[static_cast<size_t>(j)] += v2;
        }
        if (r_sq > max_row_norm_sq) {
            max_row_norm_sq = r_sq;
            max_row = i;
        }
    }
    double max_col_norm_sq = 0.0;
    for (int j = 0; j < kDk; ++j) {
        max_col_norm_sq = std::max(max_col_norm_sq, col_norm_sq[static_cast<size_t>(j)]);
    }
    double best_lb = std::sqrt(std::max(max_row_norm_sq, max_col_norm_sq));
    if (best_lb == 0.0) return 0.0;

    std::array<double, kDk> x{};
    std::array<double, kDk> y{};
    std::array<double, kDk> z{};

    // Seed with normalized max-norm row perturbed by a small non-degenerate golden phase.
    double x_sq = 0.0;
    for (int j = 0; j < kDk; ++j) {
        const double base = elem(max_row, j);
        const double pert = 1e-3 * best_lb * std::sin(static_cast<double>(j + 1) * 1.6180339887498948);
        x[static_cast<size_t>(j)] = base + pert;
        x_sq += x[static_cast<size_t>(j)] * x[static_cast<size_t>(j)];
    }
    if (!(x_sq > 0.0) || !std::isfinite(x_sq)) {
        return std::numeric_limits<double>::infinity();
    }
    double inv_x = 1.0 / std::sqrt(x_sq);
    for (int j = 0; j < kDk; ++j) x[static_cast<size_t>(j)] *= inv_x;

    double prev_sigma = best_lb;
    for (int it = 0; it < max_iters; ++it) {
        // y = M * x
        double y_sq = 0.0;
        for (int i = 0; i < kDk; ++i) {
            double acc = 0.0;
            for (int j = 0; j < kDk; ++j) {
                acc += elem(i, j) * x[static_cast<size_t>(j)];
            }
            y[static_cast<size_t>(i)] = acc;
            y_sq += acc * acc;
        }
        if (!std::isfinite(y_sq)) return std::numeric_limits<double>::infinity();
        const double sigma = std::sqrt(y_sq);
        if (sigma > best_lb) best_lb = sigma;
        if (sigma == 0.0) return best_lb;

        // z = M^T * (y / sigma)
        const double inv_s = 1.0 / sigma;
        for (int j = 0; j < kDk; ++j) z[static_cast<size_t>(j)] = 0.0;
        for (int i = 0; i < kDk; ++i) {
            const double yi = y[static_cast<size_t>(i)] * inv_s;
            for (int j = 0; j < kDk; ++j) {
                z[static_cast<size_t>(j)] += elem(i, j) * yi;
            }
        }
        double z_sq = 0.0;
        for (int j = 0; j < kDk; ++j) z_sq += z[static_cast<size_t>(j)] * z[static_cast<size_t>(j)];
        if (!std::isfinite(z_sq) || !(z_sq > 0.0)) return best_lb;
        const double z_norm = std::sqrt(z_sq);
        const double inv_z = 1.0 / z_norm;
        for (int j = 0; j < kDk; ++j) x[static_cast<size_t>(j)] = z[static_cast<size_t>(j)] * inv_z;

        if (std::abs(sigma - prev_sigma) <= tol * std::max(1.0, sigma)) {
            break;
        }
        prev_sigma = sigma;
    }
    return best_lb;
}

inline double estimate_spectral_norm_f64(
    const double* M,
    int max_iters = kDefaultNormPowerIters,
    double tol = kDefaultNormPowerTol) noexcept
{
    if (!M) return std::numeric_limits<double>::infinity();
    return estimate_spectral_norm_128_impl(
        [M](int i, int j) noexcept { return M[static_cast<size_t>(i) * kDk + static_cast<size_t>(j)]; },
        max_iters, tol);
}

inline double estimate_spectral_norm_f32(
    const float* M,
    int max_iters = 48,
    double tol = 1e-6) noexcept
{
    if (!M) return std::numeric_limits<double>::infinity();
    return estimate_spectral_norm_128_impl(
        [M](int i, int j) noexcept { return static_cast<double>(M[static_cast<size_t>(i) * kDk + static_cast<size_t>(j)]); },
        max_iters, tol);
}

inline double estimate_spectral_norm_f16(
    const uint16_t* M_fp16,
    int max_iters = 48,
    double tol = 1e-5) noexcept
{
    if (!M_fp16) return std::numeric_limits<double>::infinity();
    return estimate_spectral_norm_128_impl(
        [M_fp16](int i, int j) noexcept {
            const uint16_t bits = M_fp16[static_cast<size_t>(i) * kDk + static_cast<size_t>(j)];
            if (!fp16_is_finite(bits)) return std::numeric_limits<double>::infinity();
            return static_cast<double>(fp16_bits_to_fp32(bits));
        },
        max_iters, tol);
}

// ----------------------------------------------------------------------------
// Exact Rank-3 Householder-Affine Monoid Algebra (FP64 Reference & Composer)
// ----------------------------------------------------------------------------
struct HouseholderR3StepF64 {
    double alpha = 1.0;
    std::array<double, kRank> beta{};
    std::array<std::array<double, kDk>, kRank> k{};
};

struct MonoidPairF64 {
    std::vector<double> M; // [128, 128] row-major
    std::vector<double> C; // [64, 128]  row-major

    static MonoidPairF64 identity() {
        MonoidPairF64 p{};
        p.M.assign(kMatrixElemsM, 0.0);
        p.C.assign(kStateElemsS, 0.0);
        for (int i = 0; i < kDk; ++i) {
            p.M[static_cast<size_t>(i) * kDk + static_cast<size_t>(i)] = 1.0;
        }
        return p;
    }
};

// Computes A_t = alpha_t * prod_{r=0..2} (I - beta_{t,r} * k_{t,r} * k_{t,r}^T)
// Fails closed if alpha/beta not in (0, 1), non-finite, or ||k_r||_2 != 1.
inline Status build_householder_r3_transition_f64(
    const HouseholderR3StepF64& step,
    double* out_A) noexcept
{
    if (!out_A) return Status::NullPointer;
    if (!std::isfinite(step.alpha) || !(step.alpha > 0.0) || !(step.alpha < 1.0)) {
        return Status::InvalidHouseholderParams;
    }
    for (int r = 0; r < kRank; ++r) {
        const double b = step.beta[static_cast<size_t>(r)];
        if (!std::isfinite(b) || !(b > 0.0) || !(b < 1.0)) {
            return Status::InvalidHouseholderParams;
        }
        double norm_sq = 0.0;
        for (int i = 0; i < kDk; ++i) {
            const double ki = step.k[static_cast<size_t>(r)][static_cast<size_t>(i)];
            if (!std::isfinite(ki)) return Status::InvalidHouseholderParams;
            norm_sq += ki * ki;
        }
        if (std::abs(std::sqrt(norm_sq) - 1.0) > kHouseholderUnitNormTol) {
            return Status::InvalidHouseholderParams;
        }
    }

    // Initialize out_A = alpha * I.
    std::fill_n(out_A, kMatrixElemsM, 0.0);
    for (int i = 0; i < kDk; ++i) {
        out_A[static_cast<size_t>(i) * kDk + static_cast<size_t>(i)] = step.alpha;
    }

    // Right-multiply by each rank-1 Householder factor (I - beta_r * k_r * k_r^T):
    //   out_A <- out_A - beta_r * (out_A * k_r) * k_r^T
    std::array<double, kDk> ak{};
    for (int r = 0; r < kRank; ++r) {
        const double b = step.beta[static_cast<size_t>(r)];
        const auto& kr = step.k[static_cast<size_t>(r)];
        for (int i = 0; i < kDk; ++i) {
            const double* row = out_A + static_cast<size_t>(i) * kDk;
            double dot = 0.0;
            for (int j = 0; j < kDk; ++j) dot += row[j] * kr[static_cast<size_t>(j)];
            ak[static_cast<size_t>(i)] = b * dot;
        }
        for (int i = 0; i < kDk; ++i) {
            double* row = out_A + static_cast<size_t>(i) * kDk;
            const double aki = ak[static_cast<size_t>(i)];
            for (int j = 0; j < kDk; ++j) {
                row[j] -= aki * kr[static_cast<size_t>(j)];
            }
        }
    }
    return all_f64_finite(out_A, kMatrixElemsM) ? Status::Ok : Status::NonFiniteMatrix;
}

inline void mat_mul_128x128_f64(
    const double* A,
    const double* B,
    double* out_C) noexcept
{
    for (int i = 0; i < kDk; ++i) {
        double* c_row = out_C + static_cast<size_t>(i) * kDk;
        std::fill_n(c_row, kDk, 0.0);
        const double* a_row = A + static_cast<size_t>(i) * kDk;
        for (int k = 0; k < kDk; ++k) {
            const double aik = a_row[k];
            if (aik == 0.0) continue;
            const double* b_row = B + static_cast<size_t>(k) * kDk;
            for (int j = 0; j < kDk; ++j) {
                c_row[j] += aik * b_row[j];
            }
        }
    }
}

// out_S = S * M + (C_opt ? C_opt : 0)   [64x128] = [64x128]*[128x128] + [64x128]
inline void state_mul_add_128x128_f64(
    const double* S,
    const double* M,
    const double* C_opt,
    double* out_S) noexcept
{
    for (int v = 0; v < kDv; ++v) {
        double* o_row = out_S + static_cast<size_t>(v) * kDk;
        if (C_opt) {
            std::memcpy(o_row, C_opt + static_cast<size_t>(v) * kDk, kDk * sizeof(double));
        } else {
            std::fill_n(o_row, kDk, 0.0);
        }
        const double* s_row = S + static_cast<size_t>(v) * kDk;
        for (int k = 0; k < kDk; ++k) {
            const double svk = s_row[k];
            if (svk == 0.0) continue;
            const double* m_row = M + static_cast<size_t>(k) * kDk;
            for (int j = 0; j < kDk; ++j) {
                o_row[j] += svk * m_row[j];
            }
        }
    }
}

// Exact monoid composition: (M_a, C_a) o (M_b, C_b) = (M_a * M_b, C_a * M_b + C_b)
inline Status compose_monoid_f64(
    const MonoidPairF64& a,
    const MonoidPairF64& b,
    MonoidPairF64& out)
{
    if (a.M.size() != kMatrixElemsM || a.C.size() != kStateElemsS ||
        b.M.size() != kMatrixElemsM || b.C.size() != kStateElemsS) {
        return Status::InvalidSegment;
    }
    if (!all_f64_finite(a.M.data(), kMatrixElemsM) || !all_f64_finite(a.C.data(), kStateElemsS) ||
        !all_f64_finite(b.M.data(), kMatrixElemsM) || !all_f64_finite(b.C.data(), kStateElemsS)) {
        return Status::NonFiniteMatrix;
    }
    MonoidPairF64 res{};
    res.M.resize(kMatrixElemsM);
    res.C.resize(kStateElemsS);
    mat_mul_128x128_f64(a.M.data(), b.M.data(), res.M.data());
    state_mul_add_128x128_f64(a.C.data(), b.M.data(), b.C.data(), res.C.data());
    if (!all_f64_finite(res.M.data(), kMatrixElemsM) || !all_f64_finite(res.C.data(), kStateElemsS)) {
        return Status::NonFiniteMatrix;
    }
    out = std::move(res);
    return Status::Ok;
}

inline Status accumulate_segment_monoid_f64(
    const std::vector<HouseholderR3StepF64>& steps,
    const std::vector<double>& B_flat, // [steps.size(), 64, 128]
    MonoidPairF64& out_pair,
    double* out_max_step_excess = nullptr)
{
    if (B_flat.size() != steps.size() * kStateElemsS) {
        return Status::InvalidSegment;
    }
    MonoidPairF64 acc = MonoidPairF64::identity();
    std::vector<double> A(kMatrixElemsM);
    std::vector<double> next_M(kMatrixElemsM);
    std::vector<double> next_C(kStateElemsS);
    double max_excess = -1.0;

    for (size_t t = 0u; t < steps.size(); ++t) {
        const Status st = build_householder_r3_transition_f64(steps[t], A.data());
        if (st != Status::Ok) return st;
        if (out_max_step_excess) {
            const double norm = estimate_spectral_norm_f64(A.data());
            if (!std::isfinite(norm)) return Status::NonFiniteMatrix;
            max_excess = std::max(max_excess, norm - steps[t].alpha);
            if (norm > kMaxAllowedSpectralNorm) return Status::SpectralNormExceeded;
        }
        const double* Bt = B_flat.data() + t * kStateElemsS;
        if (!all_f64_finite(Bt, kStateElemsS)) return Status::NonFiniteMatrix;
        mat_mul_128x128_f64(acc.M.data(), A.data(), next_M.data());
        state_mul_add_128x128_f64(acc.C.data(), A.data(), Bt, next_C.data());
        acc.M.swap(next_M);
        acc.C.swap(next_C);
    }
    if (out_max_step_excess) *out_max_step_excess = max_excess;
    out_pair = std::move(acc);
    return Status::Ok;
}

// ----------------------------------------------------------------------------
// Fast Host AVX-512 + F16C Register-Blocked Kernel for Compact FP16 M_seg
// Computes:
//   if (add_to_out): out[v, j] += sum_k x[v, k] * fp16(M[k, j])
//   else:            out[v, j]  = (C_opt ? C_opt[v, j] : 0) + sum_k x[v, k] * fp16(M[k, j])
//
// Tiling: BM=4 rows x BN=64 cols (16 accumulator ZMMs + 4 converted M ZMMs +
// 1 broadcast x ZMM = 21 ZMMs => 0 spills, each 16 KiB M half stays in L1d).
// ----------------------------------------------------------------------------
inline void state_mul_f32_xf16_128x128(
    const float* x,           // [64, 128]
    const uint16_t* m_fp16,   // [128, 128]
    const float* c_opt,       // nullable [64, 128] (used when !add_to_out)
    float* out,               // [64, 128]
    bool add_to_out) noexcept
{
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && defined(__AVX512F__) && defined(__F16C__)
    for (int j0 = 0; j0 < kDk; j0 += 64) {
        for (int v0 = 0; v0 < kDv; v0 += 4) {
            __m512 acc00, acc01, acc02, acc03;
            __m512 acc10, acc11, acc12, acc13;
            __m512 acc20, acc21, acc22, acc23;
            __m512 acc30, acc31, acc32, acc33;

            if (add_to_out) {
                const float* o0 = out + static_cast<size_t>(v0 + 0) * kDk + j0;
                const float* o1 = out + static_cast<size_t>(v0 + 1) * kDk + j0;
                const float* o2 = out + static_cast<size_t>(v0 + 2) * kDk + j0;
                const float* o3 = out + static_cast<size_t>(v0 + 3) * kDk + j0;
                acc00 = _mm512_loadu_ps(o0 + 0);  acc01 = _mm512_loadu_ps(o0 + 16);
                acc02 = _mm512_loadu_ps(o0 + 32); acc03 = _mm512_loadu_ps(o0 + 48);
                acc10 = _mm512_loadu_ps(o1 + 0);  acc11 = _mm512_loadu_ps(o1 + 16);
                acc12 = _mm512_loadu_ps(o1 + 32); acc13 = _mm512_loadu_ps(o1 + 48);
                acc20 = _mm512_loadu_ps(o2 + 0);  acc21 = _mm512_loadu_ps(o2 + 16);
                acc22 = _mm512_loadu_ps(o2 + 32); acc23 = _mm512_loadu_ps(o2 + 48);
                acc30 = _mm512_loadu_ps(o3 + 0);  acc31 = _mm512_loadu_ps(o3 + 16);
                acc32 = _mm512_loadu_ps(o3 + 32); acc33 = _mm512_loadu_ps(o3 + 48);
            } else if (c_opt) {
                const float* c0 = c_opt + static_cast<size_t>(v0 + 0) * kDk + j0;
                const float* c1 = c_opt + static_cast<size_t>(v0 + 1) * kDk + j0;
                const float* c2 = c_opt + static_cast<size_t>(v0 + 2) * kDk + j0;
                const float* c3 = c_opt + static_cast<size_t>(v0 + 3) * kDk + j0;
                acc00 = _mm512_loadu_ps(c0 + 0);  acc01 = _mm512_loadu_ps(c0 + 16);
                acc02 = _mm512_loadu_ps(c0 + 32); acc03 = _mm512_loadu_ps(c0 + 48);
                acc10 = _mm512_loadu_ps(c1 + 0);  acc11 = _mm512_loadu_ps(c1 + 16);
                acc12 = _mm512_loadu_ps(c1 + 32); acc13 = _mm512_loadu_ps(c1 + 48);
                acc20 = _mm512_loadu_ps(c2 + 0);  acc21 = _mm512_loadu_ps(c2 + 16);
                acc22 = _mm512_loadu_ps(c2 + 32); acc23 = _mm512_loadu_ps(c2 + 48);
                acc30 = _mm512_loadu_ps(c3 + 0);  acc31 = _mm512_loadu_ps(c3 + 16);
                acc32 = _mm512_loadu_ps(c3 + 32); acc33 = _mm512_loadu_ps(c3 + 48);
            } else {
                acc00 = acc01 = acc02 = acc03 = _mm512_setzero_ps();
                acc10 = acc11 = acc12 = acc13 = _mm512_setzero_ps();
                acc20 = acc21 = acc22 = acc23 = _mm512_setzero_ps();
                acc30 = acc31 = acc32 = acc33 = _mm512_setzero_ps();
            }

            const float* x0 = x + static_cast<size_t>(v0 + 0) * kDk;
            const float* x1 = x + static_cast<size_t>(v0 + 1) * kDk;
            const float* x2 = x + static_cast<size_t>(v0 + 2) * kDk;
            const float* x3 = x + static_cast<size_t>(v0 + 3) * kDk;

            for (int k = 0; k < kDk; ++k) {
                const uint16_t* mk = m_fp16 + static_cast<size_t>(k) * kDk + j0;
                const __m512 m0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mk + 0)));
                const __m512 m1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mk + 16)));
                const __m512 m2 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mk + 32)));
                const __m512 m3 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mk + 48)));

                const __m512 b0 = _mm512_set1_ps(x0[k]);
                acc00 = _mm512_fmadd_ps(b0, m0, acc00);
                acc01 = _mm512_fmadd_ps(b0, m1, acc01);
                acc02 = _mm512_fmadd_ps(b0, m2, acc02);
                acc03 = _mm512_fmadd_ps(b0, m3, acc03);

                const __m512 b1 = _mm512_set1_ps(x1[k]);
                acc10 = _mm512_fmadd_ps(b1, m0, acc10);
                acc11 = _mm512_fmadd_ps(b1, m1, acc11);
                acc12 = _mm512_fmadd_ps(b1, m2, acc12);
                acc13 = _mm512_fmadd_ps(b1, m3, acc13);

                const __m512 b2 = _mm512_set1_ps(x2[k]);
                acc20 = _mm512_fmadd_ps(b2, m0, acc20);
                acc21 = _mm512_fmadd_ps(b2, m1, acc21);
                acc22 = _mm512_fmadd_ps(b2, m2, acc22);
                acc23 = _mm512_fmadd_ps(b2, m3, acc23);

                const __m512 b3 = _mm512_set1_ps(x3[k]);
                acc30 = _mm512_fmadd_ps(b3, m0, acc30);
                acc31 = _mm512_fmadd_ps(b3, m1, acc31);
                acc32 = _mm512_fmadd_ps(b3, m2, acc32);
                acc33 = _mm512_fmadd_ps(b3, m3, acc33);
            }

            float* o0 = out + static_cast<size_t>(v0 + 0) * kDk + j0;
            float* o1 = out + static_cast<size_t>(v0 + 1) * kDk + j0;
            float* o2 = out + static_cast<size_t>(v0 + 2) * kDk + j0;
            float* o3 = out + static_cast<size_t>(v0 + 3) * kDk + j0;
            _mm512_storeu_ps(o0 + 0,  acc00); _mm512_storeu_ps(o0 + 16, acc01);
            _mm512_storeu_ps(o0 + 32, acc02); _mm512_storeu_ps(o0 + 48, acc03);
            _mm512_storeu_ps(o1 + 0,  acc10); _mm512_storeu_ps(o1 + 16, acc11);
            _mm512_storeu_ps(o1 + 32, acc12); _mm512_storeu_ps(o1 + 48, acc13);
            _mm512_storeu_ps(o2 + 0,  acc20); _mm512_storeu_ps(o2 + 16, acc21);
            _mm512_storeu_ps(o2 + 32, acc22); _mm512_storeu_ps(o2 + 48, acc23);
            _mm512_storeu_ps(o3 + 0,  acc30); _mm512_storeu_ps(o3 + 16, acc31);
            _mm512_storeu_ps(o3 + 32, acc32); _mm512_storeu_ps(o3 + 48, acc33);
        }
    }
#else
    for (int v = 0; v < kDv; ++v) {
        float* o_row = out + static_cast<size_t>(v) * kDk;
        if (!add_to_out) {
            if (c_opt) {
                std::memcpy(o_row, c_opt + static_cast<size_t>(v) * kDk, kDk * sizeof(float));
            } else {
                std::fill_n(o_row, kDk, 0.0f);
            }
        }
        const float* x_row = x + static_cast<size_t>(v) * kDk;
        for (int k = 0; k < kDk; ++k) {
            const float xvk = x_row[k];
            if (xvk == 0.0f) continue;
            const uint16_t* m_row = m_fp16 + static_cast<size_t>(k) * kDk;
            for (int j = 0; j < kDk; ++j) {
                o_row[j] += xvk * fp16_bits_to_fp32(m_row[j]);
            }
        }
    }
#endif
}

inline void mat_mul_f16_via_f32_128x128(
    const uint16_t* A_fp16,
    const uint16_t* B_fp16,
    uint16_t* out_fp16) noexcept
{
    std::vector<float> a_f32(kMatrixElemsM);
    std::vector<float> b_f32(kMatrixElemsM);
    std::vector<float> c_f32(kMatrixElemsM, 0.0f);
    convert_fp16_to_f32(A_fp16, a_f32.data(), kMatrixElemsM);
    convert_fp16_to_f32(B_fp16, b_f32.data(), kMatrixElemsM);

    for (int i = 0; i < kDk; ++i) {
        float* c_row = c_f32.data() + static_cast<size_t>(i) * kDk;
        const float* a_row = a_f32.data() + static_cast<size_t>(i) * kDk;
        for (int k = 0; k < kDk; ++k) {
            const float aik = a_row[k];
            const float* b_row = b_f32.data() + static_cast<size_t>(k) * kDk;
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && defined(__AVX512F__)
            const __m512 va = _mm512_set1_ps(aik);
            for (int j = 0; j < kDk; j += 16) {
                const __m512 vc = _mm512_loadu_ps(c_row + j);
                const __m512 vb = _mm512_loadu_ps(b_row + j);
                _mm512_storeu_ps(c_row + j, _mm512_fmadd_ps(va, vb, vc));
            }
#else
            for (int j = 0; j < kDk; ++j) c_row[j] += aik * b_row[j];
#endif
        }
    }
    convert_f32_to_fp16(c_f32.data(), out_fp16, kMatrixElemsM);
}

// ----------------------------------------------------------------------------
// Configuration, Telemetry, NoPE-DSA Splice Descriptors, Document Cache
// ----------------------------------------------------------------------------
struct AgMonoidConfig {
    bool enabled      = false;
    int  anchor_heads = kDefaultAnchorHeads;
};

struct AgMonoidStats {
    bool        enabled           = false;
    int         anchor_heads      = kDefaultAnchorHeads;
    uint64_t    edits_teleported  = 0;
    uint64_t    rag_docs_composed = 0;
    uint64_t    rag_compose_calls = 0;
    double      avg_compose_us    = 0.0;
    double      last_compose_us   = 0.0;
    double      last_edit_us      = 0.0;
    uint64_t    cached_docs       = 0;
    uint64_t    cached_edits      = 0;
    size_t      host_ram_bytes    = 0;
    size_t      vram_bytes        = 0; // Always 0 B!
    uint64_t    rejects           = 0;
    const char* last_reason       = "disabled";
};

struct NopeDsaDocHandle {
    uint64_t doc_id                  = 0;
    size_t   token_count             = 0;
    int      rope_head_dim           = 0; // Must be strictly 0 (position-free NoPE-DSA)
    uint32_t block_size_tokens       = 256u;
    uint64_t kv_bytes_per_tok_layer  = 256u;
    uint64_t idx_bytes_per_tok_layer = 72u;
    std::vector<uint32_t> kv_block_ids;
    std::vector<uint32_t> idx_block_ids;
};

struct NopeDsaSpliceEntry {
    uint64_t doc_id                = 0;
    size_t   permutation_index     = 0;
    size_t   logical_token_start   = 0;
    size_t   token_count           = 0;
    uint32_t physical_kv_block_id  = 0;
    uint32_t physical_idx_block_id = 0;
    uint32_t block_token_len       = 0;
    int      rope_head_dim         = 0;
};

struct NopeDsaSpliceTable {
    size_t total_tokens  = 0;
    int    rope_head_dim = 0;
    std::vector<NopeDsaSpliceEntry> entries;
};

struct AgMonoidDocEntry {
    uint64_t              doc_id = 0;
    size_t                token_count = 0;
    int                   num_anchor_heads = 0;
    std::vector<uint16_t> anchor_head_indices;   // [num_anchor_heads], sorted unique in [0, 768)
    std::vector<uint16_t> m_seg_fp16;            // [num_anchor_heads, 128, 128] = 2.46875 MiB @ 79 heads
    std::vector<float>    c_seg_fp32;            // [num_anchor_heads, 64, 128] (optional additive end-state)
    std::vector<float>    fast_end_state_fp32;   // optional non-anchor end-state (M_seg == 0)
    double                max_spectral_norm = 0.0;
    bool                  has_c_seg = false;
    bool                  norm_verified = false;
    NopeDsaDocHandle      nope_dsa{};

    size_t m_seg_bytes() const noexcept {
        return m_seg_fp16.size() * sizeof(uint16_t);
    }
    size_t host_bytes() const noexcept {
        return m_seg_bytes() +
               c_seg_fp32.size() * sizeof(float) +
               fast_end_state_fp32.size() * sizeof(float);
    }
    static constexpr size_t vram_bytes() noexcept { return 0u; }
};

struct AgMonoidEditEntry {
    uint64_t              seq_tag = 0;
    size_t                old_tail_start = 0;    // t_b
    size_t                old_total_len = 0;     // T_old
    int                   num_anchor_heads = 0;
    std::vector<uint16_t> anchor_head_indices;   // [num_anchor_heads]
    std::vector<uint16_t> m_suffix_fp16;         // [num_anchor_heads, 128, 128] (Zero-C_seg!)
    std::vector<float>    s_tb_old_fp32;         // [num_anchor_heads, 64, 128]
    double                max_spectral_norm = 0.0;
    bool                  norm_verified = false;

    size_t m_seg_bytes() const noexcept {
        return m_suffix_fp16.size() * sizeof(uint16_t);
    }
    size_t host_bytes() const noexcept {
        return m_seg_bytes() + s_tb_old_fp32.size() * sizeof(float);
    }
    static constexpr size_t vram_bytes() noexcept { return 0u; }
};

inline Status validate_nope_dsa_handle(const NopeDsaDocHandle& h, size_t expected_tokens) noexcept {
    if (h.rope_head_dim != 0) return Status::RopeNotZero;
    if (expected_tokens > 0u && h.token_count != expected_tokens) return Status::InvalidSegment;
    if (h.kv_block_ids.size() != h.idx_block_ids.size()) return Status::InvalidSegment;
    if (h.block_size_tokens == 0u) return Status::InvalidSegment;
    if (!h.kv_block_ids.empty()) {
        const size_t min_blocks = (h.token_count + h.block_size_tokens - 1u) / h.block_size_tokens;
        if (h.kv_block_ids.size() < min_blocks) return Status::InvalidSegment;
    }
    return Status::Ok;
}

// ----------------------------------------------------------------------------
// Zero-C_seg Exact Middle-Edit Cancellation (FP64 reference & FP16 fast path)
//   S_T^new = S_T^old + (S_{t_b}^new - S_{t_b}^old) * M_{[t_b, T)}
// ----------------------------------------------------------------------------
inline Status apply_ag_monoid_edit_delta_f64(
    int num_anchor_heads,
    const double* s_t_old,
    const double* s_tb_old,
    const double* s_tb_new,
    const double* m_suffix_f64,
    double* out_s_t_new,
    bool verify_spectral_norm = true) noexcept
{
    if (num_anchor_heads < kMinAnchorHeads || num_anchor_heads > kMaxAnchorHeads) {
        return Status::HeadCountMismatch;
    }
    if (!s_t_old || !s_tb_old || !s_tb_new || !m_suffix_f64 || !out_s_t_new) {
        return Status::NullPointer;
    }
    std::array<double, kStateElemsS> delta_s{};
    std::array<double, kStateElemsS> contrib{};
    for (int h = 0; h < num_anchor_heads; ++h) {
        const size_t s_off = static_cast<size_t>(h) * kStateElemsS;
        const size_t m_off = static_cast<size_t>(h) * kMatrixElemsM;
        const double* mk = m_suffix_f64 + m_off;
        if (!all_f64_finite(mk, kMatrixElemsM)) return Status::NonFiniteMatrix;
        if (verify_spectral_norm) {
            const double sn = estimate_spectral_norm_f64(mk);
            if (!std::isfinite(sn)) return Status::NonFiniteMatrix;
            if (sn > kMaxAllowedSpectralNorm) return Status::SpectralNormExceeded;
        }
        for (size_t i = 0u; i < kStateElemsS; ++i) {
            const double a = s_t_old[s_off + i];
            const double b = s_tb_old[s_off + i];
            const double c = s_tb_new[s_off + i];
            if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c)) {
                return Status::NonFiniteMatrix;
            }
            delta_s[i] = c - b;
        }
        state_mul_add_128x128_f64(delta_s.data(), mk, nullptr, contrib.data());
        for (size_t i = 0u; i < kStateElemsS; ++i) {
            out_s_t_new[s_off + i] = s_t_old[s_off + i] + contrib[i];
        }
    }
    return Status::Ok;
}

inline Status apply_ag_monoid_edit_delta(
    const AgMonoidConfig& cfg,
    int num_anchor_heads,
    const float* s_t_old,        // [num_anchor_heads, 64, 128]
    const float* s_tb_old,       // [num_anchor_heads, 64, 128]
    const float* s_tb_new,       // [num_anchor_heads, 64, 128]
    const uint16_t* m_suffix_f16,// [num_anchor_heads, 128, 128]
    float* out_s_t_new,          // [num_anchor_heads, 64, 128] (may alias s_t_old)
    double cached_max_spectral_norm = 0.0,
    bool verify_spectral_norm = false,
    double* out_elapsed_us = nullptr) noexcept
{
    if (!cfg.enabled) return Status::Disabled;
    if (num_anchor_heads < kMinAnchorHeads || num_anchor_heads > kMaxAnchorHeads ||
        num_anchor_heads != cfg.anchor_heads) {
        return Status::HeadCountMismatch;
    }
    if (!s_t_old || !s_tb_old || !s_tb_new || !m_suffix_f16 || !out_s_t_new) {
        return Status::NullPointer;
    }
    const size_t total_m = static_cast<size_t>(num_anchor_heads) * kMatrixElemsM;
    const size_t total_s = static_cast<size_t>(num_anchor_heads) * kStateElemsS;
    if (!all_fp16_finite(m_suffix_f16, total_m)) return Status::NonFiniteMatrix;
    if (!all_f32_finite(s_t_old, total_s) ||
        !all_f32_finite(s_tb_old, total_s) ||
        !all_f32_finite(s_tb_new, total_s)) {
        return Status::NonFiniteMatrix;
    }
    if (!std::isfinite(cached_max_spectral_norm)) return Status::NonFiniteMatrix;
    if (cached_max_spectral_norm > kMaxAllowedSpectralNorm) {
        return Status::SpectralNormExceeded;
    }
    if (verify_spectral_norm) {
        for (int h = 0; h < num_anchor_heads; ++h) {
            const double sn = estimate_spectral_norm_f16(m_suffix_f16 + static_cast<size_t>(h) * kMatrixElemsM);
            if (!std::isfinite(sn)) return Status::NonFiniteMatrix;
            if (sn > kMaxAllowedSpectralNorm) return Status::SpectralNormExceeded;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::array<float, kStateElemsS> delta_s{};
    for (int h = 0; h < num_anchor_heads; ++h) {
        const size_t s_off = static_cast<size_t>(h) * kStateElemsS;
        const size_t m_off = static_cast<size_t>(h) * kMatrixElemsM;
        float* dst = out_s_t_new + s_off;
        if (dst != s_t_old + s_off) {
            std::memcpy(dst, s_t_old + s_off, kStateBytesSFp32);
        }
        size_t i = 0u;
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && defined(__AVX512F__)
        for (; i + 16u <= kStateElemsS; i += 16u) {
            const __m512 vn = _mm512_loadu_ps(s_tb_new + s_off + i);
            const __m512 vo = _mm512_loadu_ps(s_tb_old + s_off + i);
            _mm512_storeu_ps(delta_s.data() + i, _mm512_sub_ps(vn, vo));
        }
#endif
        for (; i < kStateElemsS; ++i) {
            delta_s[i] = s_tb_new[s_off + i] - s_tb_old[s_off + i];
        }
        state_mul_f32_xf16_128x128(
            delta_s.data(), m_suffix_f16 + m_off, /*c_opt=*/nullptr, dst, /*add_to_out=*/true);
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (out_elapsed_us) {
        *out_elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    return Status::Ok;
}

// ----------------------------------------------------------------------------
// Stateless Arbitrary-Order Multi-File RAG Monoid Composer
// ----------------------------------------------------------------------------
inline Status compose_rag_document_monoids(
    const AgMonoidConfig& cfg,
    const std::vector<const AgMonoidDocEntry*>& docs_in_order,
    const float* s0_anchor_opt,               // nullable [anchor_heads, 64, 128]; nullptr => S_0 = 0
    std::vector<float>& out_s_total_anchor,   // [anchor_heads, 64, 128]
    NopeDsaSpliceTable& out_splice_table,
    std::vector<uint16_t>* out_m_total_fp16 = nullptr,
    bool verify_spectral_norm = false,
    double* out_elapsed_us = nullptr)
{
    if (!cfg.enabled) return Status::Disabled;
    if (docs_in_order.empty()) return Status::InvalidSegment;

    const int n_heads = cfg.anchor_heads;
    const std::vector<uint16_t>* ref_indices = nullptr;

    for (const AgMonoidDocEntry* doc : docs_in_order) {
        if (!doc) return Status::NullPointer;
        if (doc->num_anchor_heads != n_heads) return Status::HeadCountMismatch;
        if (!validate_anchor_head_indices(doc->anchor_head_indices, n_heads)) {
            return Status::InvalidAnchorHeads;
        }
        if (!ref_indices) {
            ref_indices = &doc->anchor_head_indices;
        } else if (doc->anchor_head_indices != *ref_indices) {
            return Status::InvalidAnchorHeads;
        }
        if (doc->m_seg_fp16.size() != static_cast<size_t>(n_heads) * kMatrixElemsM) {
            return Status::InvalidSegment;
        }
        if (!doc->has_c_seg || doc->c_seg_fp32.size() != static_cast<size_t>(n_heads) * kStateElemsS) {
            return Status::InvalidSegment;
        }
        if (!std::isfinite(doc->max_spectral_norm) || doc->max_spectral_norm > kMaxAllowedSpectralNorm) {
            return Status::SpectralNormExceeded;
        }
        if (!all_fp16_finite(doc->m_seg_fp16.data(), doc->m_seg_fp16.size()) ||
            !all_f32_finite(doc->c_seg_fp32.data(), doc->c_seg_fp32.size())) {
            return Status::NonFiniteMatrix;
        }
        if (verify_spectral_norm || !doc->norm_verified) {
            for (int h = 0; h < n_heads; ++h) {
                const double sn = estimate_spectral_norm_f16(
                    doc->m_seg_fp16.data() + static_cast<size_t>(h) * kMatrixElemsM);
                if (!std::isfinite(sn)) return Status::NonFiniteMatrix;
                if (sn > kMaxAllowedSpectralNorm) return Status::SpectralNormExceeded;
            }
        }
        const Status nst = validate_nope_dsa_handle(doc->nope_dsa, doc->token_count);
        if (nst != Status::Ok) return nst;
    }

    const size_t total_s = static_cast<size_t>(n_heads) * kStateElemsS;
    if (s0_anchor_opt && !all_f32_finite(s0_anchor_opt, total_s)) {
        return Status::NonFiniteMatrix;
    }

    const auto t0 = std::chrono::steady_clock::now();

    out_s_total_anchor.resize(total_s);
    std::vector<float> tmp_s(total_s);
    std::vector<uint16_t> m_acc;
    std::vector<uint16_t> m_next;
    if (out_m_total_fp16) {
        m_acc.resize(static_cast<size_t>(n_heads) * kMatrixElemsM);
        m_next.resize(static_cast<size_t>(n_heads) * kMatrixElemsM);
    }

    out_splice_table = {};
    out_splice_table.rope_head_dim = 0;
    size_t logical_cursor = 0u;

    for (size_t d = 0u; d < docs_in_order.size(); ++d) {
        const AgMonoidDocEntry& doc = *docs_in_order[d];

        if (d == 0u && !s0_anchor_opt) {
            // Exact fast path: 0 * M_0 + C_0 == C_0 (zero matmul!).
            std::memcpy(out_s_total_anchor.data(), doc.c_seg_fp32.data(), total_s * sizeof(float));
        } else {
            const float* prev_s = (d == 0u) ? s0_anchor_opt : out_s_total_anchor.data();
            for (int h = 0; h < n_heads; ++h) {
                const size_t s_off = static_cast<size_t>(h) * kStateElemsS;
                const size_t m_off = static_cast<size_t>(h) * kMatrixElemsM;
                state_mul_f32_xf16_128x128(
                    prev_s + s_off,
                    doc.m_seg_fp16.data() + m_off,
                    doc.c_seg_fp32.data() + s_off,
                    tmp_s.data() + s_off,
                    /*add_to_out=*/false);
            }
            out_s_total_anchor.swap(tmp_s);
        }

        if (out_m_total_fp16) {
            if (d == 0u) {
                std::memcpy(m_acc.data(), doc.m_seg_fp16.data(), doc.m_seg_bytes());
            } else {
                for (int h = 0; h < n_heads; ++h) {
                    const size_t m_off = static_cast<size_t>(h) * kMatrixElemsM;
                    mat_mul_f16_via_f32_128x128(
                        m_acc.data() + m_off,
                        doc.m_seg_fp16.data() + m_off,
                        m_next.data() + m_off);
                }
                m_acc.swap(m_next);
            }
        }

        // Emit zero-copy NoPE-DSA (rope_head_dim = 0) page-table splice descriptors.
        const auto& nh = doc.nope_dsa;
        if (!nh.kv_block_ids.empty()) {
            size_t remaining = doc.token_count;
            const size_t bsz = static_cast<size_t>(nh.block_size_tokens);
            for (size_t b = 0u; b < nh.kv_block_ids.size() && remaining > 0u; ++b) {
                const size_t take = std::min(bsz, remaining);
                NopeDsaSpliceEntry e{};
                e.doc_id                = doc.doc_id;
                e.permutation_index     = d;
                e.logical_token_start   = logical_cursor;
                e.token_count           = doc.token_count;
                e.physical_kv_block_id  = nh.kv_block_ids[b];
                e.physical_idx_block_id = nh.idx_block_ids[b];
                e.block_token_len       = static_cast<uint32_t>(take);
                e.rope_head_dim         = 0;
                out_splice_table.entries.push_back(e);
                logical_cursor += take;
                remaining -= take;
            }
        } else {
            logical_cursor += doc.token_count;
        }
    }
    out_splice_table.total_tokens = logical_cursor;
    if (out_m_total_fp16) *out_m_total_fp16 = std::move(m_acc);

    const auto t1 = std::chrono::steady_clock::now();
    if (out_elapsed_us) {
        *out_elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    return Status::Ok;
}

// ----------------------------------------------------------------------------
// Thread-Safe Document & Suffix-Edit Monoid Cache (0 B when disabled)
// ----------------------------------------------------------------------------
class AgMonoidDocumentCache {
public:
    void configure(const AgMonoidConfig& cfg) {
        std::lock_guard<std::mutex> lk(mtx_);
        cfg_ = cfg;
        cfg_.anchor_heads = clamp_anchor_heads(cfg_.anchor_heads);
        stats_ = {};
        stats_.enabled = cfg_.enabled;
        stats_.anchor_heads = cfg_.anchor_heads;
        stats_.vram_bytes = 0u;
        stats_.last_reason = cfg_.enabled ? "idle" : "disabled";
        if (!cfg_.enabled) {
            docs_.clear();
            edits_.clear();
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mtx_);
        docs_.clear();
        edits_.clear();
        stats_.cached_docs = 0u;
        stats_.cached_edits = 0u;
        stats_.host_ram_bytes = 0u;
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return cfg_.enabled;
    }

    AgMonoidStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return stats_;
    }

    Status put_document(AgMonoidDocEntry doc, bool verify_spectral_norm = true) {
        std::lock_guard<std::mutex> lk(mtx_);
        auto reject = [&](Status st) noexcept -> Status {
            ++stats_.rejects;
            stats_.last_reason = status_name(st);
            return st;
        };
        if (!cfg_.enabled) return reject(Status::Disabled);
        if (doc.num_anchor_heads != cfg_.anchor_heads) return reject(Status::HeadCountMismatch);
        if (!validate_anchor_head_indices(doc.anchor_head_indices, cfg_.anchor_heads)) {
            return reject(Status::InvalidAnchorHeads);
        }
        if (doc.m_seg_fp16.size() != static_cast<size_t>(cfg_.anchor_heads) * kMatrixElemsM) {
            return reject(Status::InvalidSegment);
        }
        if (!doc.has_c_seg ||
            doc.c_seg_fp32.size() != static_cast<size_t>(cfg_.anchor_heads) * kStateElemsS) {
            return reject(Status::InvalidSegment);
        }
        if (!all_fp16_finite(doc.m_seg_fp16.data(), doc.m_seg_fp16.size()) ||
            !all_f32_finite(doc.c_seg_fp32.data(), doc.c_seg_fp32.size())) {
            return reject(Status::NonFiniteMatrix);
        }
        const Status nst = validate_nope_dsa_handle(doc.nope_dsa, doc.token_count);
        if (nst != Status::Ok) return reject(nst);

        if (verify_spectral_norm || !doc.norm_verified) {
            double max_sn = 0.0;
            for (int h = 0; h < cfg_.anchor_heads; ++h) {
                const double sn = estimate_spectral_norm_f16(
                    doc.m_seg_fp16.data() + static_cast<size_t>(h) * kMatrixElemsM);
                if (!std::isfinite(sn)) return reject(Status::NonFiniteMatrix);
                if (sn > kMaxAllowedSpectralNorm) return reject(Status::SpectralNormExceeded);
                max_sn = std::max(max_sn, sn);
            }
            doc.max_spectral_norm = max_sn;
            doc.norm_verified = true;
        } else if (!std::isfinite(doc.max_spectral_norm) || doc.max_spectral_norm > kMaxAllowedSpectralNorm) {
            return reject(Status::SpectralNormExceeded);
        }

        if (docs_.find(doc.doc_id) != docs_.end()) {
            return reject(Status::DuplicateDocId);
        }
        const size_t added = doc.host_bytes();
        docs_.emplace(doc.doc_id, std::move(doc));
        stats_.cached_docs = docs_.size();
        stats_.host_ram_bytes += added;
        stats_.last_reason = "ok";
        return Status::Ok;
    }

    Status put_suffix_edit_monoid(AgMonoidEditEntry edit, bool verify_spectral_norm = true) {
        std::lock_guard<std::mutex> lk(mtx_);
        auto reject = [&](Status st) noexcept -> Status {
            ++stats_.rejects;
            stats_.last_reason = status_name(st);
            return st;
        };
        if (!cfg_.enabled) return reject(Status::Disabled);
        if (edit.old_total_len <= edit.old_tail_start) return reject(Status::InvalidSegment);
        if (edit.num_anchor_heads != cfg_.anchor_heads) return reject(Status::HeadCountMismatch);
        if (!validate_anchor_head_indices(edit.anchor_head_indices, cfg_.anchor_heads)) {
            return reject(Status::InvalidAnchorHeads);
        }
        if (edit.m_suffix_fp16.size() != static_cast<size_t>(cfg_.anchor_heads) * kMatrixElemsM ||
            edit.s_tb_old_fp32.size() != static_cast<size_t>(cfg_.anchor_heads) * kStateElemsS) {
            return reject(Status::InvalidSegment);
        }
        if (!all_fp16_finite(edit.m_suffix_fp16.data(), edit.m_suffix_fp16.size()) ||
            !all_f32_finite(edit.s_tb_old_fp32.data(), edit.s_tb_old_fp32.size())) {
            return reject(Status::NonFiniteMatrix);
        }
        if (verify_spectral_norm || !edit.norm_verified) {
            double max_sn = 0.0;
            for (int h = 0; h < cfg_.anchor_heads; ++h) {
                const double sn = estimate_spectral_norm_f16(
                    edit.m_suffix_fp16.data() + static_cast<size_t>(h) * kMatrixElemsM);
                if (!std::isfinite(sn)) return reject(Status::NonFiniteMatrix);
                if (sn > kMaxAllowedSpectralNorm) return reject(Status::SpectralNormExceeded);
                max_sn = std::max(max_sn, sn);
            }
            edit.max_spectral_norm = max_sn;
            edit.norm_verified = true;
        } else if (!std::isfinite(edit.max_spectral_norm) || edit.max_spectral_norm > kMaxAllowedSpectralNorm) {
            return reject(Status::SpectralNormExceeded);
        }

        const EditKey key{edit.seq_tag, edit.old_tail_start, edit.old_total_len};
        auto it = edits_.find(key);
        if (it != edits_.end()) {
            stats_.host_ram_bytes -= it->second.host_bytes();
            it->second = std::move(edit);
            stats_.host_ram_bytes += it->second.host_bytes();
        } else {
            const size_t added = edit.host_bytes();
            edits_.emplace(key, std::move(edit));
            stats_.host_ram_bytes += added;
        }
        stats_.cached_edits = edits_.size();
        stats_.last_reason = "ok";
        return Status::Ok;
    }

    bool has_edit_entry(uint64_t seq_tag, size_t old_tail_start, size_t old_total_len) const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!cfg_.enabled) return false;
        const EditKey key{seq_tag, old_tail_start, old_total_len};
        return edits_.find(key) != edits_.end();
    }

    // Applies Zero-C_seg middle-edit delta directly to a full [total_heads, 64, 128]
    // GDP state buffer (in-place on out_full_s_t, reading s_tb_new from full_s_tb_new).
    Status apply_cached_edit_delta_full(
        uint64_t seq_tag,
        size_t old_tail_start,
        size_t old_total_len,
        int total_heads,
        const float* full_s_tb_new,
        float* inout_full_s_t,
        double* out_elapsed_us = nullptr)
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto reject = [&](Status st) noexcept -> Status {
            ++stats_.rejects;
            stats_.last_reason = status_name(st);
            return st;
        };
        if (!cfg_.enabled) return reject(Status::Disabled);
        if (total_heads != kCoreTotalGdpHeads) return reject(Status::HeadCountMismatch);
        if (!full_s_tb_new || !inout_full_s_t) return reject(Status::NullPointer);

        const EditKey key{seq_tag, old_tail_start, old_total_len};
        auto it = edits_.find(key);
        if (it == edits_.end()) return reject(Status::EditEntryNotFound);
        const AgMonoidEditEntry& e = it->second;

        const size_t n_ah = static_cast<size_t>(e.num_anchor_heads);
        std::vector<float> s_t_old(n_ah * kStateElemsS);
        std::vector<float> s_tb_new(n_ah * kStateElemsS);
        std::vector<float> s_t_new(n_ah * kStateElemsS);
        for (size_t i = 0u; i < n_ah; ++i) {
            const size_t flat_h = static_cast<size_t>(e.anchor_head_indices[i]);
            std::memcpy(
                s_t_old.data() + i * kStateElemsS,
                inout_full_s_t + flat_h * kStateElemsS,
                kStateBytesSFp32);
            std::memcpy(
                s_tb_new.data() + i * kStateElemsS,
                full_s_tb_new + flat_h * kStateElemsS,
                kStateBytesSFp32);
        }

        double us = 0.0;
        const Status st = apply_ag_monoid_edit_delta(
            cfg_, e.num_anchor_heads,
            s_t_old.data(), e.s_tb_old_fp32.data(), s_tb_new.data(),
            e.m_suffix_fp16.data(), s_t_new.data(),
            e.max_spectral_norm, /*verify_spectral_norm=*/false, &us);
        if (st != Status::Ok) return reject(st);

        for (size_t i = 0u; i < n_ah; ++i) {
            const size_t flat_h = static_cast<size_t>(e.anchor_head_indices[i]);
            std::memcpy(
                inout_full_s_t + flat_h * kStateElemsS,
                s_t_new.data() + i * kStateElemsS,
                kStateBytesSFp32);
        }
        ++stats_.edits_teleported;
        stats_.last_edit_us = us;
        stats_.last_reason = "ok";
        if (out_elapsed_us) *out_elapsed_us = us;
        return Status::Ok;
    }

    Status compose_documents(
        const std::vector<uint64_t>& doc_ids,
        const float* s0_anchor_opt,
        std::vector<float>& out_s_total_anchor,
        NopeDsaSpliceTable& out_splice_table,
        std::vector<uint16_t>* out_m_total_fp16 = nullptr,
        bool verify_spectral_norm = false,
        double* out_elapsed_us = nullptr)
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto reject = [&](Status st) noexcept -> Status {
            ++stats_.rejects;
            stats_.last_reason = status_name(st);
            return st;
        };
        if (!cfg_.enabled) return reject(Status::Disabled);
        if (doc_ids.empty()) return reject(Status::InvalidSegment);

        std::vector<const AgMonoidDocEntry*> ptrs;
        ptrs.reserve(doc_ids.size());
        for (uint64_t id : doc_ids) {
            auto it = docs_.find(id);
            if (it == docs_.end()) return reject(Status::DocNotFound);
            ptrs.push_back(&it->second);
        }

        double us = 0.0;
        const Status st = compose_rag_document_monoids(
            cfg_, ptrs, s0_anchor_opt, out_s_total_anchor, out_splice_table,
            out_m_total_fp16, verify_spectral_norm, &us);
        if (st != Status::Ok) return reject(st);

        ++stats_.rag_compose_calls;
        stats_.rag_docs_composed += doc_ids.size();
        stats_.last_compose_us = us;
        const double calls = static_cast<double>(stats_.rag_compose_calls);
        stats_.avg_compose_us = ((calls - 1.0) * stats_.avg_compose_us + us) / calls;
        stats_.last_reason = "ok";
        if (out_elapsed_us) *out_elapsed_us = us;
        return Status::Ok;
    }

private:
    struct EditKey {
        uint64_t seq_tag = 0;
        size_t   old_tail_start = 0;
        size_t   old_total_len = 0;

        bool operator==(const EditKey& o) const noexcept {
            return seq_tag == o.seq_tag &&
                   old_tail_start == o.old_tail_start &&
                   old_total_len == o.old_total_len;
        }
    };
    struct EditKeyHash {
        size_t operator()(const EditKey& k) const noexcept {
            uint64_t h = k.seq_tag ^ 0x9E3779B97F4A7C15ULL;
            h ^= static_cast<uint64_t>(k.old_tail_start) * 0xBF58476D1CE4E5B9ULL;
            h ^= static_cast<uint64_t>(k.old_total_len) * 0x94D049BB133111EBULL;
            h ^= h >> 30;
            return static_cast<size_t>(h);
        }
    };

    mutable std::mutex mtx_;
    AgMonoidConfig cfg_{};
    AgMonoidStats stats_{};
    std::unordered_map<uint64_t, AgMonoidDocEntry> docs_;
    std::unordered_map<EditKey, AgMonoidEditEntry, EditKeyHash> edits_;
};

// Deterministic FNV-1a 64-bit sequence tag for suffix-edit cache keys.
inline uint64_t compute_seq_tag_fnv1a(const int64_t* tokens, size_t count) noexcept {
    uint64_t h = 14695981039346656037ULL;
    if (!tokens) return h;
    for (size_t i = 0u; i < count; ++i) {
        const uint64_t v = static_cast<uint64_t>(tokens[i]);
        h ^= v;
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace ag_monoid
} // namespace nemochonk
} // namespace hf
