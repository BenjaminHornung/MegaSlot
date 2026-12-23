#pragma once

// ============================================================================
// W4-B1: Long-Context Quality Foundation
//   1. Overflow-safe truncated-Gaussian MC-DSA statistics (log_Z_p, kappa_trunc)
//      with exact inverse Mills ratio Laplace continued fraction for a_p <= -6.
//   2. 0 B/page global cross-covariance M_l = (1/sqrt(d_K)) * C_bar_l (FP16
//      128 KiB/layer, 1.0 MiB across 8 DSA layers) + optional 4 B/page 16-atom
//      rank-1 domain codebook (SteinPageCode, O(1) matvec per query).
//   3. Per-head YaRN / SSMax ln(N) query scaling + sigma_h-gated MC-DSA tail
//      weight for Core v6 (N_ref = 1,048,576, dsa.ssmax_scaling = false).
//   4. Coupled Selective beta-CDER gate helper preserving beta / (1 - alpha)
//      on slow heads while leaving fast heads 0-ULP untouched.
//
// Standalone, zero-dependency, pure C++20 header (CPU-only / host-safe).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace hf {
namespace nemochonk {
namespace stein {

// ----------------------------------------------------------------------------
// Core v6 Defaults & Constants
// ----------------------------------------------------------------------------
inline constexpr size_t kDefaultDimK         = 256;
inline constexpr size_t kDefaultDimV         = 256;
inline constexpr size_t kDefaultNumDsaLayers = 8;
inline constexpr size_t kNumAtoms            = 16;
inline constexpr double kCoreV6NTrain        = 1048576.0;
inline constexpr double kDefaultCderAlphaRef = 0.99;
inline constexpr double kMillsAsymptoticCut  = -6.0;

// SteinPageCode flags
inline constexpr uint8_t kSteinFlagHasAtom        = 0x01u;
inline constexpr uint8_t kSteinFlagSuppressGlobal = 0x02u;

// Mathematical constants
inline constexpr double kInvSqrt2   = 0.70710678118654752440084436210485;
inline constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438;
inline constexpr double kLogSqrt2Pi = 0.91893853320467274178032973640562;

inline constexpr size_t fp16_matrix_bytes(size_t d_v, size_t d_k) noexcept {
    return d_v * d_k * sizeof(uint16_t);
}

inline constexpr size_t fp16_codebook_bytes(size_t d_v, size_t d_k,
                                            size_t num_atoms = kNumAtoms) noexcept {
    return num_atoms * (d_v + d_k) * sizeof(uint16_t);
}

// ----------------------------------------------------------------------------
// Portable IEEE-754 Binary16 <-> Float32 (strict-aliasing-safe, no HW deps)
// ----------------------------------------------------------------------------
inline uint16_t fp32_to_fp16_bits(float value) noexcept {
    if (!std::isfinite(value)) {
        return 0u;
    }
    // Clamp to finite binary16 range to prevent Inf poisoning in tail sums.
    constexpr float kFp16Max = 65504.0f;
    if (value > kFp16Max) value = kFp16Max;
    if (value < -kFp16Max) value = -kFp16Max;

    uint32_t f = 0;
    std::memcpy(&f, &value, sizeof(f));
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return sign; // underflows to signed zero
        }
        // Subnormal binary16 with round-to-nearest-even.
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
        return static_cast<uint16_t>(sign | 0x7BFFu); // saturate at max finite
    }

    // Normal binary16 with round-to-nearest-even.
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
    uint32_t mant       = h & 0x03FFu;

    uint32_t f = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign;
        } else {
            // Subnormal binary16 -> normalized binary32.
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            f = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// ----------------------------------------------------------------------------
// 1. Overflow-Safe Truncated-Gaussian MC-DSA + Stein Factor kappa_trunc
// ----------------------------------------------------------------------------

// Computes the standard normal inverse Mills ratio R(a) = phi(a) / Phi(a).
// For a <= -6.0 (x = -a >= 6.0), evaluates the exact Laplace continued fraction
//   R(-x) = x + 1 / (x + 2 / (x + 3 / (x + ...)))
// matching the asymptotic series -a - 1/a + 2/a^3 - 10/a^5 + ... to full
// IEEE-754 double precision without Phi(a) underflow or 0/0 NaNs.
inline double inv_mills_ratio(double a) noexcept {
    if (a <= kMillsAsymptoticCut) {
        const double x = -a;
        if (x >= 1e4) {
            // 2 / x^3 < 2e-12, and relative to x it is 2 / x^4 < 2e-16.
            return x + 1.0 / x;
        }
        const int terms = (x < 10.0) ? 80 : ((x < 30.0) ? 40 : 16);
        double cf = 0.0;
        for (int k = terms; k >= 1; --k) {
            cf = static_cast<double>(k) / (x + cf);
        }
        return x + cf;
    }

    if (a > 38.0) {
        // phi(38) < 1e-314; Phi(38) == 1.0.
        return 0.0;
    }

    const double phi = kInvSqrt2Pi * std::exp(-0.5 * a * a);
    const double cdf = 0.5 * std::erfc(-a * kInvSqrt2);
    if (cdf <= 0.0) {
        return -a;
    }
    return phi / cdf;
}

// Computes log(Phi(a)) stably across the entire real line.
inline double log_norm_cdf(double a) noexcept {
    if (a <= kMillsAsymptoticCut) {
        const double r = inv_mills_ratio(a);
        return -kLogSqrt2Pi - 0.5 * a * a - std::log(r);
    }
    if (a >= 0.0) {
        // Avoid cancellation near Phi(a) == 1.
        const double tail = 0.5 * std::erfc(a * kInvSqrt2);
        return (tail <= 0.0) ? 0.0 : std::log1p(-tail);
    }
    const double cdf = 0.5 * std::erfc(-a * kInvSqrt2);
    return std::log(cdf);
}

// Stein truncation factor:
//   kappa_trunc(a_p, sigma_p) = 1.0 - phi(a_p) / (sigma_p * Phi(a_p))
// where u_p = (tau - mu_p) / sigma_p and a_p = u_p - sigma_p.
// Smoothly approaches (tau - mu_p) / sigma_p^2 as a_p -> -inf.
inline double kappa_trunc(double a_p, double sigma_p) noexcept {
    if (!std::isfinite(a_p) || !std::isfinite(sigma_p) || sigma_p <= 0.0) {
        return 0.0;
    }
    const double r = inv_mills_ratio(a_p);
    return 1.0 - (r / sigma_p);
}

// Log truncated-Gaussian partition mass on a dropped page of size P:
//   log_Z_p = log(P) + mu_p + 0.5 * sigma_p^2 + log_Phi(a_p)
inline double log_trunc_mass(double page_len, double mu_p, double sigma_p, double tau) noexcept {
    if (page_len <= 0.0 || !std::isfinite(mu_p) || !std::isfinite(sigma_p) ||
        !std::isfinite(tau) || sigma_p < 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (sigma_p == 0.0) {
        return (mu_p <= tau) ? (std::log(page_len) + mu_p)
                             : -std::numeric_limits<double>::infinity();
    }
    const double a_p = (tau - mu_p - sigma_p * sigma_p) / sigma_p;
    return std::log(page_len) + mu_p + 0.5 * sigma_p * sigma_p + log_norm_cdf(a_p);
}

struct TailPageStats {
    double u_p       = 0.0;
    double a_p       = 0.0;
    double sigma_p   = 0.0;
    double inv_mills = 0.0;
    double kappa_p   = 0.0;
    double log_Z_p   = -std::numeric_limits<double>::infinity();

    // Overflow-safe shifted mass Z_p * exp(-log_ref).
    double shifted_mass(double log_ref = 0.0) const noexcept {
        if (!std::isfinite(log_Z_p) || !std::isfinite(log_ref)) {
            return 0.0;
        }
        const double d = log_Z_p - log_ref;
        if (d < -745.0) {
            return 0.0;
        }
        if (d > 709.0) {
            return std::numeric_limits<double>::max();
        }
        return std::exp(d);
    }

    // Bounded 0 B/page global Stein factor:
    //   kappa_trunc(a_p, sigma_p) * alpha_p,
    // where alpha_p = sigma_p^2 / max(global_score_var, 1e-6) -> 0 as sigma_p -> 0.
    double scaled_kappa(double global_score_var) const noexcept {
        if (!std::isfinite(kappa_p) || !std::isfinite(sigma_p) || sigma_p <= 0.0) {
            return 0.0;
        }
        const double denom = (std::isfinite(global_score_var) && global_score_var > 0.0)
                                 ? std::max(global_score_var, 1e-6)
                                 : 1e-6;
        const double sp2 = sigma_p * sigma_p;
        if (!std::isfinite(sp2)) {
            return 0.0;
        }
        return kappa_p * (sp2 / denom);
    }
};

// Computes alpha_p = sigma_p^2 / max(global_score_var, 1e-6) for 0 B/page global mode.
inline double compute_global_alpha_scale(double sigma_p,
                                         double global_score_var) noexcept {
    if (!std::isfinite(sigma_p) || sigma_p <= 0.0) {
        return 0.0;
    }
    const double denom = (std::isfinite(global_score_var) && global_score_var > 0.0)
                             ? std::max(global_score_var, 1e-6)
                             : 1e-6;
    const double sp2 = sigma_p * sigma_p;
    return std::isfinite(sp2) ? (sp2 / denom) : 0.0;
}

inline TailPageStats compute_tail_page_stats(double page_len, double mu_p,
                                             double sigma_p, double tau) noexcept {
    TailPageStats st{};
    if (page_len <= 0.0 || !std::isfinite(mu_p) || !std::isfinite(sigma_p) ||
        !std::isfinite(tau) || sigma_p < 0.0) {
        return st;
    }
    st.sigma_p = sigma_p;
    if (sigma_p == 0.0) {
        st.kappa_p = 0.0;
        st.log_Z_p = (mu_p <= tau) ? (std::log(page_len) + mu_p)
                                   : -std::numeric_limits<double>::infinity();
        return st;
    }
    st.u_p       = (tau - mu_p) / sigma_p;
    st.a_p       = st.u_p - sigma_p;
    st.inv_mills = inv_mills_ratio(st.a_p);
    st.kappa_p   = 1.0 - (st.inv_mills / sigma_p);
    st.log_Z_p   = std::log(page_len) + mu_p + 0.5 * sigma_p * sigma_p + log_norm_cdf(st.a_p);
    return st;
}

// ----------------------------------------------------------------------------
// 2. 0 B/page Global Matrix M_l + Optional 4 B/page 16-Atom Domain Codebook
// ----------------------------------------------------------------------------

// Compact 4 B/page descriptor indexing a 16-atom rank-1 residual dictionary.
// Field order places uint16_t at offset 2 for natural 2-byte alignment (zero padding,
// single 32-bit coalesced load on CPU/GPU).
struct alignas(4) SteinPageCode {
    uint8_t  atom_id  = 0; // 0..15
    uint8_t  flags    = 0; // kSteinFlagHasAtom | kSteinFlagSuppressGlobal
    uint16_t amp_fp16 = 0; // IEEE-754 binary16 residual amplitude a_p
};
static_assert(sizeof(SteinPageCode) == 4, "SteinPageCode must be exactly 4 bytes per page");
static_assert(std::is_trivially_copyable_v<SteinPageCode>, "SteinPageCode must be trivially copyable");

struct TailPageSummary {
    double log_Z_p      = -std::numeric_limits<double>::infinity(); // overflow-safe log truncated mass
    double Z_p          = 0.0;   // legacy fallback (used only when log_Z_p == -inf)
    double kappa_p      = 0.0;
    double sigma_p      = -1.0;  // < 0 sentinel (-1.0) => unspecified; >= 0 enables sigma_p^2 / global_score_var
    float  alpha_p      = 1.0f;  // explicit global matrix scale (used when custom_alpha == true or sigma_p == -1.0)
    bool   custom_alpha = false; // true => override automatic sigma_p^2 / global_score_var scaling
};

// Returns finite log_Z_p if set; falls back to log(Z_p) only when log_Z_p is default -inf.
inline double tail_summary_log_z(const TailPageSummary& p) noexcept {
    if (std::isfinite(p.log_Z_p)) {
        return p.log_Z_p;
    }
    if (p.log_Z_p == -std::numeric_limits<double>::infinity() &&
        std::isfinite(p.Z_p) && p.Z_p > 0.0) {
        return std::log(p.Z_p);
    }
    return -std::numeric_limits<double>::infinity();
}

// Consistent all-or-nothing eligibility check used before log_ref, shifted_Z_sum,
// s_global, and s_atom accumulation. Rejects NaN fields and negative sigma_p != -1.0.
inline bool tail_summary_is_valid(const TailPageSummary& p) noexcept {
    if (!std::isfinite(p.kappa_p) || std::isnan(p.log_Z_p) ||
        std::isnan(p.Z_p) || std::isnan(p.sigma_p) || std::isnan(p.alpha_p)) {
        return false;
    }
    if (p.sigma_p < 0.0 && p.sigma_p != -1.0) {
        return false;
    }
    if (p.custom_alpha || p.sigma_p == -1.0) {
        if (!std::isfinite(p.alpha_p)) {
            return false;
        }
    } else {
        if (!std::isfinite(p.sigma_p) || !std::isfinite(p.sigma_p * p.sigma_p)) {
            return false;
        }
    }
    return std::isfinite(tail_summary_log_z(p));
}

struct SteinReduceStats {
    size_t num_pages        = 0;
    size_t page_matvecs     = 0; // always 0
    size_t query_matvecs    = 0; // 1 when s_global != 0
    size_t query_atom_dots  = 0; // count of active atoms (<= 16)
    double log_ref          = -std::numeric_limits<double>::infinity(); // max finite log_Z_p
    double shifted_Z_sum    = 0.0; // sum_p exp(log_Z_p - log_ref)
    double global_score_var = 0.0; // effective global_score_var used (>= 1e-6)
};

class SteinAtomCodebook {
public:
    SteinAtomCodebook(size_t d_v = kDefaultDimV, size_t d_k = kDefaultDimK)
        : d_v_(d_v),
          d_k_(d_k),
          u_fp32_(kNumAtoms * d_v, 0.0f),
          w_fp32_(kNumAtoms * d_k, 0.0f),
          u_fp16_(kNumAtoms * d_v, 0u),
          w_fp16_(kNumAtoms * d_k, 0u),
          active_{} {}

    size_t d_v() const noexcept { return d_v_; }
    size_t d_k() const noexcept { return d_k_; }
    bool   atom_active(size_t m) const noexcept { return m < kNumAtoms && active_[m]; }

    size_t storage_bytes_fp16() const noexcept {
        return fp16_codebook_bytes(d_v_, d_k_, kNumAtoms);
    }

    void clear() noexcept {
        std::fill(u_fp32_.begin(), u_fp32_.end(), 0.0f);
        std::fill(w_fp32_.begin(), w_fp32_.end(), 0.0f);
        std::fill(u_fp16_.begin(), u_fp16_.end(), uint16_t{0});
        std::fill(w_fp16_.begin(), w_fp16_.end(), uint16_t{0});
        active_.fill(false);
    }

    // Registers a rank-1 atom A_m = U_m W_m^T, unit-normalizing both vectors.
    // Returns false if m >= 16 or either vector has zero norm.
    bool set_atom(size_t m, const float* u, const float* w) noexcept {
        if (m >= kNumAtoms || !u || !w || d_v_ == 0 || d_k_ == 0) {
            return false;
        }
        double norm_u2 = 0.0;
        double norm_w2 = 0.0;
        for (size_t r = 0; r < d_v_; ++r) norm_u2 += static_cast<double>(u[r]) * static_cast<double>(u[r]);
        for (size_t c = 0; c < d_k_; ++c) norm_w2 += static_cast<double>(w[c]) * static_cast<double>(w[c]);
        if (norm_u2 <= 1e-24 || norm_w2 <= 1e-24 || !std::isfinite(norm_u2) || !std::isfinite(norm_w2)) {
            return false;
        }
        const double inv_u = 1.0 / std::sqrt(norm_u2);
        const double inv_w = 1.0 / std::sqrt(norm_w2);

        float* u_dst = u_fp32_.data() + m * d_v_;
        float* w_dst = w_fp32_.data() + m * d_k_;
        uint16_t* u_h = u_fp16_.data() + m * d_v_;
        uint16_t* w_h = w_fp16_.data() + m * d_k_;
        for (size_t r = 0; r < d_v_; ++r) {
            const float val = static_cast<float>(static_cast<double>(u[r]) * inv_u);
            u_h[r] = fp32_to_fp16_bits(val);
            u_dst[r] = fp16_to_fp32(u_h[r]); // match FP16 storage
        }
        for (size_t c = 0; c < d_k_; ++c) {
            const float val = static_cast<float>(static_cast<double>(w[c]) * inv_w);
            w_h[c] = fp32_to_fp16_bits(val);
            w_dst[c] = fp16_to_fp32(w_h[c]);
        }
        active_[m] = true;
        return true;
    }

    const float* u_data(size_t m) const noexcept { return u_fp32_.data() + m * d_v_; }
    const float* w_data(size_t m) const noexcept { return w_fp32_.data() + m * d_k_; }
    const uint16_t* u_fp16_data(size_t m) const noexcept { return u_fp16_.data() + m * d_v_; }
    const uint16_t* w_fp16_data(size_t m) const noexcept { return w_fp16_.data() + m * d_k_; }

    // Finds best rank-1 atom m* maximizing |U_m^T R W_m| for residual matrix R [d_v x d_k].
    SteinPageCode encode_residual(const float* residual_mat, bool suppress_global = false) const noexcept {
        SteinPageCode code{};
        if (suppress_global) {
            code.flags |= kSteinFlagSuppressGlobal;
        }
        if (!residual_mat || d_v_ == 0 || d_k_ == 0) {
            return code;
        }
        bool found = false;
        size_t best_m = 0;
        double best_amp = 0.0;
        double best_abs = -1.0;

        for (size_t m = 0; m < kNumAtoms; ++m) {
            if (!active_[m]) {
                continue;
            }
            const float* u = u_data(m);
            const float* w = w_data(m);
            double amp = 0.0;
            for (size_t r = 0; r < d_v_; ++r) {
                const float* row = residual_mat + r * d_k_;
                double rw = 0.0;
                for (size_t c = 0; c < d_k_; ++c) {
                    rw += static_cast<double>(row[c]) * static_cast<double>(w[c]);
                }
                amp += static_cast<double>(u[r]) * rw;
            }
            const double abs_amp = std::fabs(amp);
            if (abs_amp > best_abs) {
                best_abs = abs_amp;
                best_amp = amp;
                best_m = m;
                found = true;
            }
        }
        if (found) {
            code.atom_id = static_cast<uint8_t>(best_m);
            code.amp_fp16 = fp32_to_fp16_bits(static_cast<float>(best_amp));
            code.flags |= kSteinFlagHasAtom;
        }
        return code;
    }

private:
    size_t d_v_ = kDefaultDimV;
    size_t d_k_ = kDefaultDimK;
    std::vector<float> u_fp32_;
    std::vector<float> w_fp32_;
    std::vector<uint16_t> u_fp16_;
    std::vector<uint16_t> w_fp16_;
    std::array<bool, kNumAtoms> active_{};
};

// Per-layer Stein-MC-DSA tail output corrector.
// Global matrix M_l = (1 / sqrt(d_K)) * C_bar_l has shape [d_v x d_k] (row-major).
// In FP16: 256 x 256 x 2 B = 128 KiB/layer (1.0 MiB total across 8 DSA layers).
class SteinMcDsaCorrector {
public:
    SteinMcDsaCorrector(size_t d_v = kDefaultDimV, size_t d_k = kDefaultDimK)
        : d_v_(d_v),
          d_k_(d_k),
          inv_sqrt_dk_(d_k > 0 ? (1.0 / std::sqrt(static_cast<double>(d_k))) : 0.0),
          m_accum_(d_v * d_k, 0.0f),
          m_fp16_(d_v * d_k, 0u),
          m_fp16_deq_(d_v * d_k, 0.0f),
          mean_k_scratch_(d_k, 0.0),
          mean_v_scratch_(d_v, 0.0),
          page_m_scratch_(d_v * d_k, 0.0f),
          codebook_(d_v, d_k) {}

    size_t d_v() const noexcept { return d_v_; }
    size_t d_k() const noexcept { return d_k_; }
    uint64_t observed_pages() const noexcept { return observed_pages_; }
    bool is_debiased() const noexcept { return debiased_; }
    size_t matrix_bytes_fp16() const noexcept { return fp16_matrix_bytes(d_v_, d_k_); }
    size_t total_fixed_bytes_fp16() const noexcept {
        return matrix_bytes_fp16() + codebook_.storage_bytes_fp16();
    }

    SteinAtomCodebook&       codebook() noexcept { return codebook_; }
    const SteinAtomCodebook& codebook() const noexcept { return codebook_; }

    const std::vector<float>&    m_fp32() const noexcept { return m_accum_; }
    const std::vector<uint16_t>& m_fp16() const noexcept { return m_fp16_; }
    const std::vector<float>&    m_fp16_deq() const noexcept { return m_fp16_deq_; }

    void reset() noexcept {
        std::fill(m_accum_.begin(), m_accum_.end(), 0.0f);
        std::fill(m_fp16_.begin(), m_fp16_.end(), uint16_t{0});
        std::fill(m_fp16_deq_.begin(), m_fp16_deq_.end(), 0.0f);
        observed_pages_ = 0;
        fp16_dirty_ = false;
        debiased_ = false;
    }

    // Computes M_p = (1 / sqrt(d_K)) * Cov_unbiased(V, K) for a page with
    // k_page [page_len x d_k] and v_page [page_len x d_v].
    // Validates all input coordinates and output entries are finite.
    static bool compute_page_cov_matrix(const float* k_page, const float* v_page,
                                        size_t page_len, size_t d_v, size_t d_k,
                                        std::vector<float>& out_m_p,
                                        std::vector<double>& mean_k_buf,
                                        std::vector<double>& mean_v_buf) {
        if (!k_page || !v_page || page_len < 2 || d_v == 0 || d_k == 0) {
            return false;
        }
        for (size_t t = 0; t < page_len; ++t) {
            const float* kt = k_page + t * d_k;
            const float* vt = v_page + t * d_v;
            for (size_t c = 0; c < d_k; ++c) {
                if (!std::isfinite(kt[c])) {
                    return false;
                }
            }
            for (size_t r = 0; r < d_v; ++r) {
                if (!std::isfinite(vt[r])) {
                    return false;
                }
            }
        }
        mean_k_buf.assign(d_k, 0.0);
        mean_v_buf.assign(d_v, 0.0);
        for (size_t t = 0; t < page_len; ++t) {
            const float* kt = k_page + t * d_k;
            const float* vt = v_page + t * d_v;
            for (size_t c = 0; c < d_k; ++c) mean_k_buf[c] += static_cast<double>(kt[c]);
            for (size_t r = 0; r < d_v; ++r) mean_v_buf[r] += static_cast<double>(vt[r]);
        }
        const double inv_p = 1.0 / static_cast<double>(page_len);
        for (size_t c = 0; c < d_k; ++c) mean_k_buf[c] *= inv_p;
        for (size_t r = 0; r < d_v; ++r) mean_v_buf[r] *= inv_p;

        const size_t n = d_v * d_k;
        out_m_p.assign(n, 0.0f);
        const double scale = (1.0 / std::sqrt(static_cast<double>(d_k))) /
                             static_cast<double>(page_len - 1);
        for (size_t t = 0; t < page_len; ++t) {
            const float* kt = k_page + t * d_k;
            const float* vt = v_page + t * d_v;
            for (size_t r = 0; r < d_v; ++r) {
                const float dv = static_cast<float>((static_cast<double>(vt[r]) - mean_v_buf[r]) * scale);
                float* row = out_m_p.data() + r * d_k;
                for (size_t c = 0; c < d_k; ++c) {
                    row[c] += dv * static_cast<float>(static_cast<double>(kt[c]) - mean_k_buf[c]);
                }
            }
        }
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(out_m_p[i])) {
                return false;
            }
        }
        return true;
    }

    // Online prefill update from raw page matrix M_p [d_v x d_k].
    // Validates all entries (and ema_decay) are finite before mutating state.
    // Returns false without modifying state if debiased_ is true (call reset()
    // or re-run fit_codes_and_debias_global() instead of mixing raw M_p into
    // a debiased M_l).
    // ema_decay == 0.0 uses exact online Welford running mean;
    // ema_decay in (0, 1) uses EMA: M_l = ema_decay * M_l + (1 - ema_decay) * M_p.
    bool observe_page_cov_matrix(const float* m_p, float ema_decay = 0.0f) noexcept {
        if (!m_p || d_v_ == 0 || d_k_ == 0 || !std::isfinite(ema_decay) ||
            ema_decay < 0.0f || ema_decay >= 1.0f || debiased_) {
            return false;
        }
        const size_t n = d_v_ * d_k_;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(m_p[i])) {
                return false;
            }
        }
        if (observed_pages_ == 0) {
            for (size_t i = 0; i < n; ++i) {
                m_accum_[i] = m_p[i];
            }
            observed_pages_ = 1;
            fp16_dirty_ = true;
            return true;
        }
        ++observed_pages_;
        if (ema_decay > 0.0f && ema_decay < 1.0f) {
            const double d = static_cast<double>(ema_decay);
            const double one_minus = 1.0 - d;
            for (size_t i = 0; i < n; ++i) {
                m_accum_[i] = static_cast<float>(d * static_cast<double>(m_accum_[i]) +
                                                 one_minus * static_cast<double>(m_p[i]));
            }
        } else {
            const double inv_n = 1.0 / static_cast<double>(observed_pages_);
            for (size_t i = 0; i < n; ++i) {
                const double cur = static_cast<double>(m_accum_[i]);
                m_accum_[i] = static_cast<float>(cur + (static_cast<double>(m_p[i]) - cur) * inv_n);
            }
        }
        fp16_dirty_ = true;
        return true;
    }

    // Online prefill update directly from a page's (K, V) rows.
    // Validates all input coordinates are finite before mutating m_accum_ or observed_pages_.
    bool observe_page_cov(const float* k_page, const float* v_page,
                          size_t page_len, float ema_decay = 0.0f) {
        if (debiased_ || !std::isfinite(ema_decay) ||
            ema_decay < 0.0f || ema_decay >= 1.0f) {
            return false;
        }
        if (!compute_page_cov_matrix(k_page, v_page, page_len, d_v_, d_k_,
                                     page_m_scratch_, mean_k_scratch_, mean_v_scratch_)) {
            return false;
        }
        return observe_page_cov_matrix(page_m_scratch_.data(), ema_decay);
    }

    // Commits accumulated M_l to packed FP16 storage (128 KiB at 256x256).
    void finalize_fp16() noexcept {
        const size_t n = d_v_ * d_k_;
        for (size_t i = 0; i < n; ++i) {
            m_fp16_[i] = fp32_to_fp16_bits(m_accum_[i]);
            m_fp16_deq_[i] = fp16_to_fp32(m_fp16_[i]);
        }
        fp16_dirty_ = false;
    }

    // Computes optimal global scale alpha_p = <M_p, M_l>_F / ||M_l||_F^2.
    float compute_global_alpha(const float* m_p, bool use_fp16_weights = true) const noexcept {
        if (!m_p || d_v_ == 0 || d_k_ == 0) {
            return 0.0f;
        }
        const float* m = active_matrix_ptr(use_fp16_weights);
        const size_t n = d_v_ * d_k_;
        double dot = 0.0;
        double norm2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double mi = static_cast<double>(m[i]);
            dot += static_cast<double>(m_p[i]) * mi;
            norm2 += mi * mi;
        }
        if (norm2 <= 1e-24) {
            return 0.0f;
        }
        return static_cast<float>(dot / norm2);
    }

    // Fits a 4 B/page SteinPageCode on residual R_p = M_p - alpha_p * M_l.
    SteinPageCode fit_page_code_from_matrix(const float* m_p, float alpha_p = 1.0f,
                                            bool use_fp16_weights = true,
                                            bool suppress_global = false) const {
        if (!m_p || d_v_ == 0 || d_k_ == 0) {
            return SteinPageCode{};
        }
        const float* m = active_matrix_ptr(use_fp16_weights);
        const size_t n = d_v_ * d_k_;
        std::vector<float> residual(n);
        const float global_coeff = suppress_global ? 0.0f : alpha_p;
        for (size_t i = 0; i < n; ++i) {
            residual[i] = m_p[i] - global_coeff * m[i];
        }
        return codebook_.encode_residual(residual.data(), suppress_global);
    }

    SteinPageCode fit_page_code(const float* k_page, const float* v_page, size_t page_len,
                                float alpha_p = 1.0f, bool use_fp16_weights = true,
                                bool suppress_global = false) {
        if (!compute_page_cov_matrix(k_page, v_page, page_len, d_v_, d_k_,
                                     page_m_scratch_, mean_k_scratch_, mean_v_scratch_)) {
            return SteinPageCode{};
        }
        return fit_page_code_from_matrix(page_m_scratch_.data(), alpha_p,
                                         use_fp16_weights, suppress_global);
    }

    // Jointly fits 4 B/page atom codes and debiases M_l via alternating residual
    // minimization:
    //   code_p = encode(M_p - M_l)
    //   M_l    = mean_p(M_p - a_p * U_{m(p)} * W_{m(p)}^T)
    // Eliminates cross-domain phantom double-counting that occurs if M_l stays
    // at raw mean_p(M_p) while adding single-atom residual codes.
    // Recomputes m_accum_ cleanly from page_mats, syncs observed_pages_ to
    // page_mats.size(), and marks debiased_ = true so subsequent observe_* calls
    // cannot silently re-bias M_l.
    bool fit_codes_and_debias_global(const std::vector<const float*>& page_mats,
                                     std::vector<SteinPageCode>& out_codes,
                                     int num_iters = 8) {
        if (page_mats.empty() || d_v_ == 0 || d_k_ == 0 || num_iters <= 0) {
            return false;
        }
        const size_t n_pages = page_mats.size();
        const size_t n = d_v_ * d_k_;
        for (const float* mp : page_mats) {
            if (!mp) return false;
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(mp[i])) {
                    return false;
                }
            }
        }

        const double inv_p = 1.0 / static_cast<double>(n_pages);
        std::vector<float> residual(n, 0.0f);
        std::vector<double> mean_acc(n, 0.0);
        for (const float* mp : page_mats) {
            for (size_t i = 0; i < n; ++i) {
                mean_acc[i] += static_cast<double>(mp[i]);
            }
        }
        std::vector<float> next_m(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            next_m[i] = static_cast<float>(mean_acc[i] * inv_p);
        }

        std::vector<SteinPageCode> next_codes(n_pages, SteinPageCode{});
        for (int iter = 0; iter < num_iters; ++iter) {
            std::fill(mean_acc.begin(), mean_acc.end(), 0.0);
            for (size_t p = 0; p < n_pages; ++p) {
                const float* mp = page_mats[p];
                for (size_t i = 0; i < n; ++i) {
                    residual[i] = mp[i] - next_m[i];
                }
                const SteinPageCode code = codebook_.encode_residual(residual.data(), false);
                next_codes[p] = code;

                const bool has_atom = ((code.flags & kSteinFlagHasAtom) != 0u) &&
                                      (code.atom_id < kNumAtoms) &&
                                      codebook_.atom_active(code.atom_id);
                if (has_atom) {
                    const float amp = fp16_to_fp32(code.amp_fp16);
                    const float* u = codebook_.u_data(code.atom_id);
                    const float* w = codebook_.w_data(code.atom_id);
                    for (size_t r = 0; r < d_v_; ++r) {
                        const float* m_row = mp + r * d_k_;
                        double* a_row = mean_acc.data() + r * d_k_;
                        const double au = static_cast<double>(amp) * static_cast<double>(u[r]);
                        for (size_t c = 0; c < d_k_; ++c) {
                            a_row[c] += static_cast<double>(m_row[c]) - au * static_cast<double>(w[c]);
                        }
                    }
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        mean_acc[i] += static_cast<double>(mp[i]);
                    }
                }
            }
            for (size_t i = 0; i < n; ++i) {
                next_m[i] = static_cast<float>(mean_acc[i] * inv_p);
            }
        }

        // Build finalized FP16 buffers and run final encoding pass into temporaries
        // BEFORE committing any member state (strong exception safety).
        std::vector<uint16_t> next_fp16(n, 0u);
        std::vector<float> next_fp16_deq(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            next_fp16[i] = fp32_to_fp16_bits(next_m[i]);
            next_fp16_deq[i] = fp16_to_fp32(next_fp16[i]);
        }
        for (size_t p = 0; p < n_pages; ++p) {
            const float* mp = page_mats[p];
            for (size_t i = 0; i < n; ++i) {
                residual[i] = mp[i] - next_fp16_deq[i];
            }
            next_codes[p] = codebook_.encode_residual(residual.data(), false);
        }

        // Atomic non-throwing commit of debiased state, FP16 caches, and outputs.
        m_accum_ = std::move(next_m);
        m_fp16_ = std::move(next_fp16);
        m_fp16_deq_ = std::move(next_fp16_deq);
        observed_pages_ = static_cast<uint64_t>(n_pages);
        fp16_dirty_ = false;
        debiased_ = true;
        out_codes = std::move(next_codes);
        return true;
    }

    // Exact O(1)-matvec-per-query, zero-allocation tail-output correction:
    //   O_tail_corr = (sum_p w_p * kappa_p * alpha_p) * (M_l * q)
    //               + sum_{m=0..15} (sum_{p: atom==m} w_p * kappa_p * a_p) * <W_m, q> * U_m
    // where log_ref = max_{p in pages} log_Z_p is always computed internally and
    // w_p = exp(log_Z_p - log_ref) in [0, 1] (never overflows even for huge log_Z_p).
    // Output lives in the exp(-log_ref)-shifted softmax frame; stats->log_ref reports
    // the exact shift used.
    //
    // In 0 B/page global mode (custom_alpha == false, sigma_p >= 0):
    //   alpha_p = sigma_p^2 / max(eff_global_score_var, 1e-6),
    // where eff_global_score_var is global_score_var when > 0, else the mass-weighted
    // average sigma_p^2 across eligible pages (fallback 1.0). When custom_alpha == true,
    // explicit pages[p].alpha_p overrides automatic scaling.
    //
    // Zero heap allocations occur per query (stack arrays + caller-supplied out_corr).
    void apply_tail_correction(const float* q,
                               const TailPageSummary* pages,
                               size_t num_pages,
                               const SteinPageCode* codes,
                               float* out_corr,
                               bool use_codebook = true,
                               bool use_fp16_weights = true,
                               SteinReduceStats* stats = nullptr,
                               double global_score_var = 0.0) const noexcept {
        if (!out_corr || d_v_ == 0 || d_k_ == 0) {
            return;
        }
        std::fill(out_corr, out_corr + d_v_, 0.0f);
        if (stats) {
            *stats = SteinReduceStats{};
            stats->num_pages = num_pages;
        }
        if (!q || !pages || num_pages == 0) {
            return;
        }

        // Pass 1: Compute log_ref = max_{p in valid pages} log_Z_p internally.
        double log_ref = -std::numeric_limits<double>::infinity();
        for (size_t p = 0; p < num_pages; ++p) {
            if (!tail_summary_is_valid(pages[p])) {
                continue;
            }
            const double lz = tail_summary_log_z(pages[p]);
            if (lz > log_ref) {
                log_ref = lz;
            }
        }
        if (!std::isfinite(log_ref)) {
            return;
        }

        // Pass 2: Reduce all pages to 1 global scalar + 16 atom scalars (0 matvecs).
        // Every w_p = exp(log_Z_p - log_ref) lies in [0, 1].
        double z_sum = 0.0;
        double s_global_custom = 0.0;
        double s_global_sigma_num = 0.0;
        double var_num = 0.0;
        double var_den = 0.0;
        std::array<double, kNumAtoms> s_atom{};
        for (size_t p = 0; p < num_pages; ++p) {
            if (!tail_summary_is_valid(pages[p])) {
                continue;
            }
            const double lz = tail_summary_log_z(pages[p]);
            const double d = lz - log_ref;
            if (d < -745.0) {
                continue;
            }
            const double w_p = std::exp(d);
            z_sum += w_p;

            const double w = w_p * pages[p].kappa_p;
            const bool suppress_global =
                codes && ((codes[p].flags & kSteinFlagSuppressGlobal) != 0u);
            if (!suppress_global) {
                if (pages[p].custom_alpha || pages[p].sigma_p == -1.0) {
                    if (std::isfinite(pages[p].alpha_p) && std::isfinite(w) && w != 0.0) {
                        s_global_custom += w * static_cast<double>(pages[p].alpha_p);
                    }
                } else if (std::isfinite(pages[p].sigma_p) && pages[p].sigma_p >= 0.0) {
                    const double sp2 = pages[p].sigma_p * pages[p].sigma_p;
                    if (std::isfinite(sp2)) {
                        var_num += w_p * sp2;
                        var_den += w_p;
                        if (std::isfinite(w) && w != 0.0) {
                            s_global_sigma_num += w * sp2;
                        }
                    }
                }
            }
            if (use_codebook && codes && std::isfinite(w) && w != 0.0 &&
                ((codes[p].flags & kSteinFlagHasAtom) != 0u)) {
                const uint8_t m = codes[p].atom_id;
                if (m < kNumAtoms && codebook_.atom_active(m)) {
                    const double a_p = static_cast<double>(fp16_to_fp32(codes[p].amp_fp16));
                    s_atom[m] += w * a_p;
                }
            }
        }

        double eff_global_var = (std::isfinite(global_score_var) && global_score_var > 0.0)
                                    ? global_score_var
                                    : ((var_den > 0.0) ? (var_num / var_den) : 1.0);
        eff_global_var = std::max(eff_global_var, 1e-6);

        const double s_global = s_global_custom + (s_global_sigma_num / eff_global_var);
        if (stats) {
            stats->log_ref = log_ref;
            stats->shifted_Z_sum = z_sum;
            stats->global_score_var = eff_global_var;
        }

        // Phase 2: Precompute <= 16 rank-1 atom coefficients once per query (stack only).
        std::array<double, kNumAtoms> active_coeff{};
        std::array<const float*, kNumAtoms> active_u{};
        size_t num_active_atoms = 0;
        if (use_codebook && codes) {
            for (size_t m = 0; m < kNumAtoms; ++m) {
                if (!std::isfinite(s_atom[m]) || s_atom[m] == 0.0 || !codebook_.atom_active(m)) {
                    continue;
                }
                const float* w_vec = codebook_.w_data(m);
                double wq = 0.0;
                for (size_t c = 0; c < d_k_; ++c) {
                    wq += static_cast<double>(w_vec[c]) * static_cast<double>(q[c]);
                }
                active_coeff[num_active_atoms] = s_atom[m] * wq;
                active_u[num_active_atoms] = codebook_.u_data(m);
                ++num_active_atoms;
            }
        }

        const bool do_global = std::isfinite(s_global) && (s_global != 0.0);
        if (stats) {
            stats->query_matvecs = do_global ? 1 : 0;
            stats->query_atom_dots = num_active_atoms;
        }
        if (!do_global && num_active_atoms == 0) {
            return;
        }

        // Phase 3: Write out_corr directly without heap allocation (M_l * q done once).
        const float* m = do_global ? active_matrix_ptr(use_fp16_weights) : nullptr;
        for (size_t r = 0; r < d_v_; ++r) {
            double val = 0.0;
            if (do_global) {
                const float* row = m + r * d_k_;
                double dot = 0.0;
                for (size_t c = 0; c < d_k_; ++c) {
                    dot += static_cast<double>(row[c]) * static_cast<double>(q[c]);
                }
                val += s_global * dot;
            }
            for (size_t idx = 0; idx < num_active_atoms; ++idx) {
                val += active_coeff[idx] * static_cast<double>(active_u[idx][r]);
            }
            out_corr[r] = static_cast<float>(val);
        }
    }

    double inv_sqrt_dk() const noexcept { return inv_sqrt_dk_; }

private:
    const float* active_matrix_ptr(bool use_fp16_weights) const noexcept {
        if (use_fp16_weights && !fp16_dirty_) {
            return m_fp16_deq_.data();
        }
        return m_accum_.data();
    }

    size_t d_v_ = kDefaultDimV;
    size_t d_k_ = kDefaultDimK;
    double inv_sqrt_dk_ = 0.0;
    uint64_t observed_pages_ = 0;
    bool fp16_dirty_ = false;
    bool debiased_ = false;
    std::vector<float> m_accum_;
    std::vector<uint16_t> m_fp16_;
    std::vector<float> m_fp16_deq_;
    std::vector<double> mean_k_scratch_;
    std::vector<double> mean_v_scratch_;
    std::vector<float> page_m_scratch_;
    SteinAtomCodebook codebook_;
};

// ----------------------------------------------------------------------------
// 3. Per-Head YaRN / SSMax ln(N) Query Scaling & sigma_h-Gated MC-DSA Weight
// ----------------------------------------------------------------------------

struct PerHeadLogNConfig {
    double n_ref             = kCoreV6NTrain; // Core v6 default: 1,048,576
    double sigma_low         = 1.25;          // <= sigma_low: diffuse/aggregation (scale = 1.0)
    double sigma_high        = 2.75;          // >= sigma_high: full sharp retrieval head
    double kappa_max         = 0.10;          // slope on max(0, ln(N / N_ref))
    double max_scale         = 2.0;           // hard safety clamp [1.0, max_scale]
    bool   dsa_ssmax_scaling = false;         // Core v6: false (SSMax not baked in training)
    double tail_sigma_low    = 1.25;          // <= tail_sigma_low: full MC-DSA weight (1.0)
    double tail_sigma_high   = 2.75;          // >= tail_sigma_high: attenuated weight
    double tail_min_weight   = 0.0;           // min MC-DSA weight for ultra-sharp heads
};

struct PerHeadLogNResult {
    double query_scale      = 1.0;   // multiplicative boost on q_h (clamped to [1.0, max_scale])
    double kappa_h          = 0.0;   // per-head ln(N/N_ref) slope
    double mc_dsa_tail_gate = 1.0;   // multiplicative gate on MC-DSA + C_bar tail mass
    bool   is_sharp         = false; // sigma_h > sigma_low
    bool   active           = false; // true iff scaling applied (> 1.0)
};

inline double smoothstep01(double t) noexcept {
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t * t * (3.0 - 2.0 * t);
}

// Computes per-head query ln(N) boost and sigma_h-gated MC-DSA tail weight.
// - Diffuse heads (sigma_h <= sigma_low) stay strictly at query_scale = 1.0 and
//   mc_dsa_tail_gate = 1.0 so MC-DSA + C_bar tail mass is preserved intact.
// - Sharp retrieval heads (sigma_h > sigma_low) receive smooth ln(N / N_ref)
//   query scaling and attenuated MC-DSA tail weight so +7.6 nats background
//   growth at 8M never drowns needles.
inline PerHeadLogNResult compute_per_head_logn_scale(
    double sigma_h,
    double seq_len,
    const PerHeadLogNConfig& cfg = PerHeadLogNConfig{}) noexcept {
    PerHeadLogNResult res{};
    if (!std::isfinite(sigma_h) || sigma_h < 0.0) {
        return res;
    }

    // sigma_h-gated MC-DSA tail weight (independent of N so sharp heads never drown).
    const double tail_span = cfg.tail_sigma_high - cfg.tail_sigma_low;
    double tail_t = 0.0;
    if (sigma_h > cfg.tail_sigma_low) {
        tail_t = (tail_span > 1e-12)
                     ? smoothstep01((sigma_h - cfg.tail_sigma_low) / tail_span)
                     : 1.0;
    }
    const double min_w = std::clamp(cfg.tail_min_weight, 0.0, 1.0);
    res.mc_dsa_tail_gate = 1.0 - (1.0 - min_w) * tail_t;

    res.is_sharp = (sigma_h > cfg.sigma_low);
    if (!res.is_sharp || cfg.dsa_ssmax_scaling || !std::isfinite(seq_len) ||
        seq_len <= 0.0 || !std::isfinite(cfg.n_ref) || cfg.n_ref <= 0.0) {
        res.query_scale = 1.0;
        res.kappa_h = 0.0;
        res.active = false;
        return res;
    }

    const double span = cfg.sigma_high - cfg.sigma_low;
    const double blend = (span > 1e-12)
                             ? smoothstep01((sigma_h - cfg.sigma_low) / span)
                             : 1.0;
    res.kappa_h = std::max(0.0, cfg.kappa_max) * blend;

    const double log_ratio = (seq_len > cfg.n_ref) ? std::log(seq_len / cfg.n_ref) : 0.0;
    const double max_s = (std::isfinite(cfg.max_scale) && cfg.max_scale >= 1.0)
                             ? cfg.max_scale
                             : 1.0;
    const double raw_scale = 1.0 + res.kappa_h * log_ratio;
    res.query_scale = std::clamp(raw_scale, 1.0, max_s);
    res.active = (res.query_scale > 1.0);
    return res;
}

// ----------------------------------------------------------------------------
// 4. Coupled Selective beta-CDER Helper (Exact Equilibrium Norm Invariance)
// ----------------------------------------------------------------------------

struct CoupledCderGates {
    double alpha_old  = 0.0;
    double alpha_new  = 0.0;
    double beta_in    = 0.0;
    double beta_eff   = 0.0;
    double beta_scale = 1.0;
    bool   applied    = false; // false => fast head or noop (0-ULP untouched)
};

// Overflow-safe softplus(x) = ln(1 + exp(x)).
inline double softplus_stable(double x) noexcept {
    if (x > 36.0) {
        return x;
    }
    if (x > 0.0) {
        return x + std::log1p(std::exp(-x));
    }
    return std::log1p(std::exp(x));
}

// Computes coupled Selective beta-CDER gates given raw GDP decay logit:
//   g         = softplus(decay_raw)
//   alpha_old = exp(-g)
// On slow heads (alpha_old >= alpha_ref) with cder_ratio in (0, 1):
//   alpha_new = pow(alpha_old, cder_ratio) = exp(-cder_ratio * g)
//   beta_eff  = beta * ((-expm1(-cder_ratio * g)) / (-expm1(-g)))
// For g < 1e-15 (including g == 0), uses the exact analytic limit:
//   lim_{g->0} (1 - exp(-r * g)) / (1 - exp(-g)) = cder_ratio
// Preserves equilibrium norm ||S||_inf ~ beta / (1 - alpha) while stretching
// the 29.57 / beta_bar rank-3 Householder overwrite half-life (D_K = 128).
// Fast heads (alpha_old < alpha_ref) remain 0-ULP untouched.
//
// INTEGRATION WARNING: When wiring into nemochonk_kernels.cu, ensure
// apply_gdp_cder_f32 and compute_coupled_cder_gates are MUTUALLY EXCLUSIVE
// (never double-apply CDER to the same head/layer!).
inline CoupledCderGates compute_coupled_cder_gates(
    double decay_raw,
    double beta,
    double cder_ratio,
    double alpha_ref = kDefaultCderAlphaRef) noexcept {
    CoupledCderGates out{};
    const double g = softplus_stable(decay_raw);
    const double alpha_old = std::exp(-g);
    out.alpha_old  = alpha_old;
    out.alpha_new  = alpha_old; // exact 0-ULP copy when untouched
    out.beta_in    = beta;
    out.beta_eff   = beta;      // exact 0-ULP copy when untouched
    out.beta_scale = 1.0;
    out.applied    = false;

    if (!std::isfinite(decay_raw) || !std::isfinite(beta) || !std::isfinite(cder_ratio) ||
        !std::isfinite(alpha_ref)) {
        return out;
    }
    if (alpha_old < alpha_ref || cder_ratio <= 0.0 || cder_ratio >= 1.0) {
        return out;
    }

    const double g_new     = g * cder_ratio;
    const double alpha_new = std::exp(-g_new);
    double scale = cder_ratio;
    if (g >= 1e-15) {
        const double one_minus_old = -std::expm1(-g);
        const double one_minus_new = -std::expm1(-g_new);
        scale = (one_minus_old > 0.0) ? (one_minus_new / one_minus_old) : cder_ratio;
    }

    out.alpha_new  = alpha_new;
    out.beta_scale = scale;
    out.beta_eff   = beta * scale;
    out.applied    = true;
    return out;
}

} // namespace stein
} // namespace nemochonk
} // namespace hf
