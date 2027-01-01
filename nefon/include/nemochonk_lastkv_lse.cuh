#pragma once
// Wave-121 Track C: LastKV v2 log-sum-exp math shared verbatim by the gfx1100 kernels and the host
// mirror (init-time self-check oracle, CPU tests).
//
// Bit-exactness by construction: libm exp/log differ between the host and the AMD device library, so
// nothing here calls them. Every operation is an IEEE-754 binary64 add/sub/mul/div or an explicit fma,
// all correctly rounded on both sides, and implicit contraction is disabled for clang (HIP defaults to
// -ffp-contract=fast). FP64 is used internally; O and LSE leave as FP32.

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
#define NEFON_LASTKV_HD __host__ __device__ inline
#else
#define NEFON_LASTKV_HD inline
#endif
#if defined(__clang__)
#define NEFON_LASTKV_FP_STRICT _Pragma("clang fp contract(off)")
#else
#define NEFON_LASTKV_FP_STRICT
#endif

namespace hf::nemochonk::lastkv {

template <class To, class From>
NEFON_LASTKV_HD To lse_bit_cast(From v) noexcept {
    static_assert(sizeof(To) == sizeof(From));
#if defined(__CUDACC__) && !defined(__HIP__) && !defined(__HIPCC__)
    To out;
    memcpy(&out, &v, sizeof(out));
    return out;
#else
    return __builtin_bit_cast(To, v);
#endif
}
NEFON_LASTKV_HD double lse_fma(double a, double b, double c) noexcept {
#if defined(__CUDACC__) && !defined(__HIP__) && !defined(__HIPCC__)
    return fma(a, b, c);
#else
    return __builtin_fma(a, b, c);
#endif
}

NEFON_LASTKV_HD uint32_t lse_f32_bits(float f) noexcept { return lse_bit_cast<uint32_t>(f); }
NEFON_LASTKV_HD float lse_bits_f32(uint32_t u) noexcept { return lse_bit_cast<float>(u); }
NEFON_LASTKV_HD bool lse_finite(float f) noexcept { return (lse_f32_bits(f) & 0x7f800000u) != 0x7f800000u; }
NEFON_LASTKV_HD bool lse_is_neg_inf(float f) noexcept { return lse_f32_bits(f) == 0xff800000u; }
NEFON_LASTKV_HD float lse_neg_inf() noexcept { return lse_bits_f32(0xff800000u); }
// One canonical quiet NaN: an illegal branch poisons its row identically on host and device.
NEFON_LASTKV_HD float lse_poison() noexcept { return lse_bits_f32(0x7fc00000u); }

// exp(x) for x <= 0. Degree-13 Taylor on |r| <= ln2/2 (truncation < 5e-18); exp64_nonpos(0) == 1.
// Below -700 the weight (< 1e-304) cannot move an FP32 result and is returned as 0.
NEFON_LASTKV_HD double exp64_nonpos(double x) noexcept {
    NEFON_LASTKV_FP_STRICT
    if (!(x > -700.0)) return 0.0;
    const int k = static_cast<int>(x * 0x1.71547652b82fep+0 - 0.5);  // nearest, x <= 0
    const double kd = static_cast<double>(k);
    double r = lse_fma(-kd, 0x1.62e42fefa39efp-1, x);
    r = lse_fma(-kd, 0x1.abc9e3b39803fp-56, r);
    double p = 1.0 / 6227020800.0;
    p = lse_fma(p, r, 1.0 / 479001600.0);
    p = lse_fma(p, r, 1.0 / 39916800.0);
    p = lse_fma(p, r, 1.0 / 3628800.0);
    p = lse_fma(p, r, 1.0 / 362880.0);
    p = lse_fma(p, r, 1.0 / 40320.0);
    p = lse_fma(p, r, 1.0 / 5040.0);
    p = lse_fma(p, r, 1.0 / 720.0);
    p = lse_fma(p, r, 1.0 / 120.0);
    p = lse_fma(p, r, 1.0 / 24.0);
    p = lse_fma(p, r, 1.0 / 6.0);
    p = lse_fma(p, r, 0.5);
    p = lse_fma(p, r, 1.0);
    p = lse_fma(p, r, 1.0);
    return p * lse_bit_cast<double>(static_cast<uint64_t>(1023 + k) << 52);
}

// log(x) for normal positive x. x = 2^e * f, f in [sqrt(1/2), sqrt(2)); log f = 2 atanh((f-1)/(f+1)),
// |s| <= 0.1716, series to s^23 (truncation < 1e-18).
NEFON_LASTKV_HD double log64_pos(double x) noexcept {
    NEFON_LASTKV_FP_STRICT
    const uint64_t u = lse_bit_cast<uint64_t>(x);
    int e = static_cast<int>(u >> 52) - 1023;
    double f = lse_bit_cast<double>((u & 0x000fffffffffffffull) | 0x3ff0000000000000ull);
    if (f > 0x1.6a09e667f3bcdp+0) { f = f * 0.5; e = e + 1; }
    const double s = (f - 1.0) / (f + 1.0);
    const double z = s * s;
    double p = 1.0 / 23.0;
    p = lse_fma(p, z, 1.0 / 21.0);
    p = lse_fma(p, z, 1.0 / 19.0);
    p = lse_fma(p, z, 1.0 / 17.0);
    p = lse_fma(p, z, 1.0 / 15.0);
    p = lse_fma(p, z, 1.0 / 13.0);
    p = lse_fma(p, z, 1.0 / 11.0);
    p = lse_fma(p, z, 1.0 / 9.0);
    p = lse_fma(p, z, 1.0 / 7.0);
    p = lse_fma(p, z, 1.0 / 5.0);
    p = lse_fma(p, z, 1.0 / 3.0);
    p = lse_fma(p, z, 1.0);
    const double lf = (2.0 * s) * p;
    return lse_fma(static_cast<double>(e), 0x1.62e42fefa39efp-1, lf);
}

// ---------------------------------------------------------------------------
// Online-LSE merge of the consumer-local and donor-far branch of one (token, head) row.
// ---------------------------------------------------------------------------
enum class MergeKind : uint32_t { Local = 0, Donor = 1, Both = 2, Invalid = 3 };

struct MergeRow {
    MergeKind kind;
    float lse;            // merged FP32 LSE
    double wl, wd, inv;   // exp(lse_local - m), exp(lse_donor - m), 1 / (wl + wd); Both only
};

// `far_bias` is the adapter's far_lse_bias for this head (0 at step 0), added to the donor LSE.
// NaN, +Inf or two empty branches are illegal and yield MergeKind::Invalid.
NEFON_LASTKV_HD MergeRow merge_row(float lse_local, float lse_donor, float far_bias) noexcept {
    NEFON_LASTKV_FP_STRICT
    MergeRow w{MergeKind::Invalid, lse_poison(), 0.0, 0.0, 0.0};
    const bool empty_l = lse_is_neg_inf(lse_local), empty_d = lse_is_neg_inf(lse_donor);
    if ((!empty_l && !lse_finite(lse_local)) || (!empty_d && !lse_finite(lse_donor)) ||
        !lse_finite(far_bias) || (empty_l && empty_d)) {
        return w;
    }
    if (empty_d) {
        w.kind = MergeKind::Local;
        w.lse = lse_local;
        return w;
    }
    const double ld = static_cast<double>(lse_donor) + static_cast<double>(far_bias);
    if (empty_l) {
        w.kind = MergeKind::Donor;
        w.lse = far_bias == 0.0f ? lse_donor : static_cast<float>(ld);
        return w;
    }
    const double ll = static_cast<double>(lse_local);
    const double m = ll > ld ? ll : ld;
    w.wl = exp64_nonpos(ll - m);
    w.wd = exp64_nonpos(ld - m);
    const double denom = w.wl + w.wd;  // in [1, 2]
    w.inv = 1.0 / denom;
    w.kind = MergeKind::Both;
    const double lg = log64_pos(denom);
    w.lse = static_cast<float>(m + lg);
    return w;
}

// One output element. A non-finite payload in a branch that contributes poisons the element.
NEFON_LASTKV_HD float merge_value(const MergeRow& w, float o_local, float o_donor) noexcept {
    NEFON_LASTKV_FP_STRICT
    if (w.kind == MergeKind::Local) return lse_finite(o_local) ? o_local : lse_poison();
    if (w.kind == MergeKind::Donor) return lse_finite(o_donor) ? o_donor : lse_poison();
    if (w.kind == MergeKind::Invalid || !lse_finite(o_local) || !lse_finite(o_donor)) return lse_poison();
    const double far = w.wd * static_cast<double>(o_donor);
    const double sum = lse_fma(w.wl, static_cast<double>(o_local), far);
    return static_cast<float>(sum * w.inv);
}

// ---------------------------------------------------------------------------
// K4V2 LSE export: log(sum_s l_s * exp(m_s)) over the split-KV partials (m_s = running max logit,
// l_s = sum exp(logit - m_s)) the K4V2 split kernels already write. No selected row -> -inf.
// ---------------------------------------------------------------------------
NEFON_LASTKV_HD float lse_from_splits(const float* split_m, const float* split_l, int num_splits) noexcept {
    NEFON_LASTKV_FP_STRICT
    float m_tot = lse_neg_inf();
    for (int s = 0; s < num_splits; ++s) {
        const float l = split_l[s], m = split_m[s];
        if (!lse_finite(l) || l < 0.0f) return lse_poison();
        if (l > 0.0f) {
            if (!lse_finite(m)) return lse_poison();
            if (m > m_tot) m_tot = m;
        }
    }
    if (lse_is_neg_inf(m_tot)) return m_tot;
    const double mt = static_cast<double>(m_tot);
    double l_tot = 0.0;
    for (int s = 0; s < num_splits; ++s) {
        if (split_l[s] > 0.0f) {
            const double sc = exp64_nonpos(static_cast<double>(split_m[s]) - mt);
            l_tot = lse_fma(static_cast<double>(split_l[s]), sc, l_tot);
        }
    }
    const double lg = log64_pos(l_tot);
    return static_cast<float>(mt + lg);
}

// Calls launch_dsa_sparse_mqa_k4v2_dpos(out_lse != nullptr) can serve: the split-KV scratch covers
// M <= 64 and 32 heads at D=256. LogM-biased rows and the DIG ring clamp have no LSE contract.
constexpr bool k4v2_lse_export_supported(int M, int n_heads, int D, bool logm_bias,
                                         int dig_cap_clamp) noexcept {
    return M > 0 && M <= 64 && n_heads > 0 && n_heads <= 32 && D == 256 && !logm_bias &&
           dig_cap_clamp == 0;
}

} // namespace hf::nemochonk::lastkv
