#pragma once
// Wave-133-D (CONTRACT_06) — PCA-16 TVD=0 lm_head + Self-Cost E_k + LiveMem Real ZOH
// C++20, header-only, 0 external deps. Default OFF (settings-registry gated).
//
// Contract: /home/hornung/AI/scratch/CONTRACT_06_N51_PCA16_LMHEAD_AND_SELFCOST.md
//  - PCA-16 tail sketch: 16 FP16 coeffs + 1 FP16 residual norm = 34 B/row.
//    131072 rows * 34 B = 4,456,448 B = 4.25 MiB.
//  - Subset-only hot path: evaluate exact logits ONLY on hot_rows (M654 shortlist)
//    + pruned tail rows with ub_j >= tau_k (k-th highest hot logit). NO full W@x.
//  - Conservative FP16 rounding margin => ZERO false pruning => TVD = 0.
//  - Row-list cap 16,384: overflow => fail-closed RowListCapExceeded (never truncate).
//  - Greedy/top-k: stable original-index tie breaking (logit desc, row_id asc).
//  - Nucleus (top_p < 1) without explicit sidecar_exact_z_tail => fail-closed
//    NucleusCertificationKilled. Explicit sidecar is the only nucleus path.
//  - Self-Cost E_k = ||F(x_k)||_2: 0 lm_head calls, 0 B extra VRAM.
//    Trained loop only; hard k <= 4; nonconsecutive k rejected; tau_ratio=0.5;
//    early exit when E_k <= tau_ratio * E_1 OR divergence when E_k > diverge_ratio * E_prev.
//  - LiveMem real ZOH: q = exp(-gamma*dt), a = b0*(-expm1(-gamma*dt))/gamma (gamma->0 => b0*dt).
//    Fail-closed on dt <= 0, gamma < 0, or non-finite. Theorem-1 envelope check.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>
#include <cstring>
#include <unordered_set>

namespace hf::nemochonk::w133d {

// ---- Errors (fail-closed) ----------------------------------------------------------

enum class Error : uint8_t {
    Ok = 0,
    RowListCapExceeded,
    NucleusCertificationKilled,
    FrozenTrunkLoopKilled,
    InvalidInput,
};

inline constexpr const char* error_name(Error e) noexcept {
    switch (e) {
        case Error::Ok: return "Ok";
        case Error::RowListCapExceeded: return "RowListCapExceeded";
        case Error::NucleusCertificationKilled: return "NucleusCertificationKilled";
        case Error::FrozenTrunkLoopKilled: return "FrozenTrunkLoopKilled";
        case Error::InvalidInput: return "InvalidInput";
    }
    return "Unknown";
}

// ---- Constants ---------------------------------------------------------------------

inline constexpr uint32_t kPca16Rank = 16;
inline constexpr uint32_t kRowListCap = 16384;
inline constexpr uint32_t kPca16TailRowsContract = 131072;
inline constexpr uint32_t kPca16BytesPerRow = 34;
inline constexpr uint32_t kPca16SketchBytesContract = kPca16TailRowsContract * kPca16BytesPerRow; // 4,456,448
inline constexpr uint32_t kSelfCostMaxK = 4;
inline constexpr float kSelfCostTauRatio = 0.5f;

// ---- FP16 (IEEE 754 binary16) storage ---------------------------------------------
// Stored as uint16_t. Decode is exact to f32 (all f16 values are representable in f32).

inline constexpr float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign; // +/- 0
        } else {
            // Subnormal: normalize.
            int e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03ffu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 0x1fu) {
        // Inf/NaN. Preserve payload; canonicalize NaN payload to non-zero.
        const uint32_t mant32 = (mant << 13);
        out = sign | 0x7f800000u | (mant32 == 0 ? 0u : mant32);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    static_assert(sizeof(f) == sizeof(out));
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline bool f16_is_finite(uint16_t h) noexcept {
    return ((h >> 10) & 0x1fu) != 0x1fu;
}

// ---- Sketch row --------------------------------------------------------------------

struct Pca16TailSketchRow {
    uint16_t coeff_f16[16];
    uint16_t res_norm_f16;
};
static_assert(sizeof(Pca16TailSketchRow) == 34);
static_assert(sizeof(Pca16TailSketchRow) == kPca16BytesPerRow);
static_assert(static_cast<uint64_t>(kPca16TailRowsContract) * sizeof(Pca16TailSketchRow) == 4456448ull);

// ---- Numeric helpers ---------------------------------------------------------------

inline bool is_finite_f32(float v) noexcept {
    return std::isfinite(static_cast<double>(v)) != 0;
}

inline bool is_finite_f64(double v) noexcept {
    return std::isfinite(v) != 0;
}

inline constexpr double kF16MantissaEps = 0.0009765625; // 2^-10
inline constexpr double kF16HalfUlpFactor = 0.00048828125; // 2^-11
inline constexpr double kF16MinSubnormal = 5.960464477539063e-8; // 2^-24

// Conservative upper bound for one tail row.
// ub = dot(proj_x, coeff_j) + res_norm_j * x_perp_norm + margin
// Margin covers FP16 quantization of stored coeffs/res_norm and f64 arithmetic slack.
// This guarantees ZERO false pruning (TVD=0) when the sketch is built from nearest/any
// FP16-rounded coeffs and residual norms (including the +1e-6 residual padding).
struct Pca16UpperBound {
    double dot = 0.0;
    double res_term = 0.0;
    double margin = 0.0;
    double ub = -std::numeric_limits<double>::infinity();
    bool finite = false;
};

inline Pca16UpperBound pca16_upper_bound(const Pca16TailSketchRow& row,
                                         const float* proj_x,
                                         float x_perp_norm) noexcept {
    Pca16UpperBound out;
    if (!proj_x || !std::isfinite(static_cast<double>(x_perp_norm)) || x_perp_norm < 0.0f) {
        out.finite = false;
        out.ub = std::numeric_limits<double>::infinity(); // fail-safe: never prune on bad input
        return out;
    }
    double dot = 0.0;
    double margin = 0.0;
    bool ok = true;
    for (uint32_t i = 0; i < kPca16Rank; ++i) {
        const uint16_t h = row.coeff_f16[i];
        if (!f16_is_finite(h)) { ok = false; break; }
        const float cf = f16_to_f32(h);
        const float px = proj_x[i];
        if (!std::isfinite(static_cast<double>(px))) { ok = false; break; }
        const double c = static_cast<double>(cf);
        const double x = static_cast<double>(px);
        dot += c * x;
        // FP16 storage quantization margin (conservative half-ULP bound).
        margin += std::abs(x) * (std::ldexp(std::abs(c), -11) + kF16MinSubnormal);
    }
    if (!f16_is_finite(row.res_norm_f16)) ok = false;
    const float rn_f = f16_to_f32(row.res_norm_f16);
    const double rn = static_cast<double>(rn_f);
    if (!std::isfinite(rn) || rn < 0.0) ok = false;
    const double xp = static_cast<double>(x_perp_norm);
    const double res_term = rn * xp;
    margin += std::abs(xp) * (std::ldexp(std::abs(rn), -11) + kF16MinSubnormal);
    // f64 arithmetic slack (tiny, conservative).
    margin += 1e-12 * (1.0 + std::abs(dot) + std::abs(res_term));

    out.dot = dot;
    out.res_term = res_term;
    out.margin = margin;
    out.finite = ok && std::isfinite(dot) && std::isfinite(res_term) && std::isfinite(margin);
    // Fail-safe: non-finite bound => +inf (never prune).
    out.ub = out.finite ? (dot + res_term + margin) : std::numeric_limits<double>::infinity();
    return out;
}

// ---- Result types ------------------------------------------------------------------

struct TopKRow {
    uint32_t row_id = 0;
    float logit = -std::numeric_limits<float>::infinity();
};

struct CertifyResult {
    Error error = Error::Ok;
    std::vector<TopKRow> topk;          // sorted by (logit desc, row_id asc)
    uint32_t evaluated_tail_rows = 0;   // exact logits computed for tail survivors
    uint32_t pruned_tail_rows = 0;      // tail rows pruned by upper bound
    uint32_t hot_rows = 0;
    uint32_t tail_rows = 0;
    uint32_t row_list_size = 0;         // survivor tail rows considered for exact eval
    bool used_full_verify = false;      // audit path marker
    bool tvd_zero_certified = false;    // true only when subset certification invariants hold

    constexpr bool ok() const noexcept { return error == Error::Ok; }
};

// ---- Internal helpers --------------------------------------------------------------

inline bool is_valid_row_id(uint32_t /*id*/) noexcept { return true; }

inline bool topk_better(const TopKRow& a, const TopKRow& b) noexcept {
    // Sort key: logit desc, row_id asc (stable original-index tie breaking).
    if (a.logit != b.logit) return a.logit > b.logit;
    return a.row_id < b.row_id;
}

inline bool topk_equal_key(const TopKRow& a, const TopKRow& b) noexcept {
    return a.logit == b.logit && a.row_id == b.row_id;
}

// Deterministic k-th highest (1-indexed) by (logit desc, row_id asc) among hot rows.
// Precondition: hot_rows non-empty and 1 <= k <= hot_rows.size().
inline TopKRow kth_hot_threshold(const std::vector<TopKRow>& hot_rows_sorted, uint32_t k) {
    return hot_rows_sorted[k - 1];
}

template <typename ExactTailLogitFn>
inline CertifyResult certify_greedy_and_pruned_rows_impl(
        const float* proj_x,
        float x_perp_norm,
        std::span<const Pca16TailSketchRow> tail_sketch,
        const uint32_t* tail_row_ids, // may be null => identity 0..N-1
        std::span<const uint32_t> hot_row_ids,
        std::span<const float> hot_logits,
        uint32_t top_k,
        uint32_t row_list_cap,
        ExactTailLogitFn&& exact_tail_logit,
        bool verify_full) {
    CertifyResult out;
    out.hot_rows = static_cast<uint32_t>(hot_row_ids.size());
    out.tail_rows = static_cast<uint32_t>(tail_sketch.size());

    // ---- Fail-closed validation ----
    if (!proj_x) { out.error = Error::InvalidInput; return out; }
    if (!std::isfinite(static_cast<double>(x_perp_norm)) || x_perp_norm < 0.0f) {
        out.error = Error::InvalidInput; return out;
    }
    for (uint32_t i = 0; i < kPca16Rank; ++i) {
        if (!std::isfinite(static_cast<double>(proj_x[i]))) { out.error = Error::InvalidInput; return out; }
    }
    if (hot_row_ids.size() != hot_logits.size()) { out.error = Error::InvalidInput; return out; }
    if (top_k == 0) { out.error = Error::InvalidInput; return out; }
    if (row_list_cap == 0 || row_list_cap > kRowListCap) { out.error = Error::InvalidInput; return out; }
    if (hot_row_ids.empty() && tail_sketch.empty()) { out.error = Error::InvalidInput; return out; }
    const uint64_t total_rows = static_cast<uint64_t>(hot_row_ids.size()) + static_cast<uint64_t>(tail_sketch.size());
    if (static_cast<uint64_t>(top_k) > total_rows) { out.error = Error::InvalidInput; return out; }

    // Hot rows: validate ids/logits, reject NaN/Inf.
    std::vector<TopKRow> hot;
    hot.reserve(hot_row_ids.size());
    std::unordered_set<uint32_t> seen_hot;
    seen_hot.reserve(hot_row_ids.size() * 2 + 1);
    for (size_t i = 0; i < hot_row_ids.size(); ++i) {
        const float v = hot_logits[i];
        if (!std::isfinite(static_cast<double>(v))) { out.error = Error::InvalidInput; return out; }
        const uint32_t rid = hot_row_ids[i];
        if (!seen_hot.insert(rid).second) { out.error = Error::InvalidInput; return out; } // duplicate
        hot.push_back(TopKRow{rid, v});
    }
    // Validate tail sketch rows (finite FP16 coeffs/residuals) and tail row ids.
    std::unordered_set<uint32_t> seen_tail;
    seen_tail.reserve(tail_sketch.size() * 2 + 1);
    for (size_t j = 0; j < tail_sketch.size(); ++j) {
        const auto& row = tail_sketch[j];
        if (!f16_is_finite(row.res_norm_f16)) { out.error = Error::InvalidInput; return out; }
        const float rn = f16_to_f32(row.res_norm_f16);
        if (!std::isfinite(static_cast<double>(rn)) || rn < 0.0f) { out.error = Error::InvalidInput; return out; }
        for (uint32_t cidx = 0; cidx < kPca16Rank; ++cidx) {
            if (!f16_is_finite(row.coeff_f16[cidx])) { out.error = Error::InvalidInput; return out; }
            const float cv = f16_to_f32(row.coeff_f16[cidx]);
            if (!std::isfinite(static_cast<double>(cv))) { out.error = Error::InvalidInput; return out; }
        }
        const uint32_t rid = tail_row_ids ? tail_row_ids[j] : static_cast<uint32_t>(j);
        if (!seen_tail.insert(rid).second) { out.error = Error::InvalidInput; return out; } // duplicate tail
        if (seen_hot.find(rid) != seen_hot.end()) { out.error = Error::InvalidInput; return out; } // overlap
    }

    // Stable original-index tie breaking for hot rows.
    std::sort(hot.begin(), hot.end(), topk_better);

    // Determine threshold tau_k (k-th highest hot logit). If fewer than k hot rows exist,
    // we cannot certify pruning against hot-only threshold; no tail row may be pruned
    // by this threshold (tau = -inf). This is safe (never false prune) but may hit cap.
    double tau_k = -std::numeric_limits<double>::infinity();
    if (hot.size() >= top_k) {
        tau_k = static_cast<double>(hot[top_k - 1].logit);
    }

    // ---- Subset-only hot path: bound scan + exact eval only for survivors ----
    std::vector<TopKRow> survivors;
    survivors.clear();
    survivors.reserve(std::min<uint32_t>(static_cast<uint32_t>(tail_sketch.size()), row_list_cap));

    // Also collect full-verify exact logits if requested (audit-only).
    std::vector<TopKRow> full_tail_exact;
    if (verify_full) full_tail_exact.reserve(tail_sketch.size());

    for (size_t j = 0; j < tail_sketch.size(); ++j) {
        const uint32_t row_id = tail_row_ids ? tail_row_ids[j] : static_cast<uint32_t>(j);
        const Pca16UpperBound ub = pca16_upper_bound(tail_sketch[j], proj_x, x_perp_norm);
        // Fail-safe: non-finite ub is treated as +inf (never prune).
        const bool may_enter_topk = (!ub.finite) || (ub.ub >= tau_k);
        if (may_enter_topk) {
            if (static_cast<uint32_t>(survivors.size()) >= row_list_cap) {
                out.error = Error::RowListCapExceeded;
                out.row_list_size = static_cast<uint32_t>(survivors.size());
                return out; // NEVER truncate
            }
            const float exact = exact_tail_logit(row_id);
            if (!std::isfinite(static_cast<double>(exact))) { out.error = Error::InvalidInput; return out; }
            survivors.push_back(TopKRow{row_id, exact});
            if (verify_full) full_tail_exact.push_back(TopKRow{row_id, exact});
        } else {
            // Pruned by certified upper bound (ub < tau_k). No exact logit eval.
            out.pruned_tail_rows += 1;
            if (verify_full) {
                // Audit-only: compute exact logit to prove no false prune.
                const float exact = exact_tail_logit(row_id);
                if (!std::isfinite(static_cast<double>(exact))) { out.error = Error::InvalidInput; return out; }
                full_tail_exact.push_back(TopKRow{row_id, exact});
            }
        }
    }

    out.evaluated_tail_rows = static_cast<uint32_t>(survivors.size());
    out.row_list_size = static_cast<uint32_t>(survivors.size());

    // Merge hot + survivors and select top-k.
    std::vector<TopKRow> all;
    all.reserve(hot.size() + survivors.size());
    for (const auto& r : hot) all.push_back(r);
    for (const auto& r : survivors) all.push_back(r);

    if (all.size() < static_cast<size_t>(top_k)) { out.error = Error::InvalidInput; return out; }
    std::sort(all.begin(), all.end(), topk_better);
    out.topk.assign(all.begin(), all.begin() + top_k);

    // Audit-only full verify: compute true top-k from hot + ALL tail exact logits.
    if (verify_full) {
        std::vector<TopKRow> full_all;
        full_all.reserve(hot.size() + full_tail_exact.size());
        for (const auto& r : hot) full_all.push_back(r);
        for (const auto& r : full_tail_exact) full_all.push_back(r);
        std::sort(full_all.begin(), full_all.end(), topk_better);
        if (full_all.size() < static_cast<size_t>(top_k)) { out.error = Error::InvalidInput; return out; }
        // Must be bit-identical in row_id and logit.
        for (uint32_t i = 0; i < top_k; ++i) {
            if (!topk_equal_key(full_all[i], out.topk[i])) {
                // This would indicate a false prune / certification bug.
                out.error = Error::InvalidInput; // fail-closed: certification invariant broken
                out.tvd_zero_certified = false;
                out.used_full_verify = true;
                return out;
            }
        }
        out.used_full_verify = true;
    }

    out.tvd_zero_certified = true; // subset-only path is TVD=0 by construction (conservative ub)
    out.error = Error::Ok;
    return out;
}

// ---- Public API: PCA-16 greedy/top-k certification ---------------------------------

struct Pca16CertifyParams {
    const float* proj_x = nullptr;                // [16], P*x
    float x_perp_norm = 0.0f;                     // ||(I - P^T P)x||_2 >= 0
    std::span<const Pca16TailSketchRow> tail_sketch{};
    const uint32_t* tail_row_ids = nullptr;       // [tail_sketch.size()], or null => 0..N-1
    std::span<const uint32_t> hot_row_ids{};
    std::span<const float> hot_logits{};          // exact logits for hot rows
    uint32_t top_k = 1;
    uint32_t row_list_cap = kRowListCap;          // hard cap 16384
    bool verify_full = false;                     // audit-only (computes exact logits for all tail rows)
};

// Certify greedy/top-k over (hot_rows U certified_tail_rows) with TVD=0.
// exact_tail_logit(row_id) -> float is called ONLY for tail rows that survive the upper bound
// (and for all tail rows when verify_full=true, audit-only). It MUST NOT be called for pruned rows
// in the hot path.
// Fail-closed: invalid inputs, NaN/Inf, cap overflow, or any invariant violation => error.
template <typename ExactTailLogitFn>
inline CertifyResult certify_greedy_and_pruned_rows(const Pca16CertifyParams& p,
                                                    ExactTailLogitFn&& exact_tail_logit) {
    // Reject obvious null/shape issues early.
    CertifyResult bad;
    if (p.hot_row_ids.size() != p.hot_logits.size()) { bad.error = Error::InvalidInput; return bad; }
    return certify_greedy_and_pruned_rows_impl(
        p.proj_x,
        p.x_perp_norm,
        p.tail_sketch,
        p.tail_row_ids,
        p.hot_row_ids,
        p.hot_logits,
        p.top_k,
        p.row_list_cap,
        std::forward<ExactTailLogitFn>(exact_tail_logit),
        p.verify_full);
}

// Convenience overload: contiguous tail row ids [tail_row_base, tail_row_base + N).
template <typename ExactTailLogitFn>
inline CertifyResult certify_greedy_and_pruned_rows_contiguous(
        const float* proj_x,
        float x_perp_norm,
        std::span<const Pca16TailSketchRow> tail_sketch,
        uint32_t tail_row_base,
        std::span<const uint32_t> hot_row_ids,
        std::span<const float> hot_logits,
        uint32_t top_k,
        uint32_t row_list_cap,
        ExactTailLogitFn&& exact_tail_logit,
        bool verify_full = false) {
    // Build contiguous ids vector (small; tail can be large but we need ids for result).
    // Only used by the caller when they don't already have an ids array.
    std::vector<uint32_t> ids(tail_sketch.size());
    for (size_t i = 0; i < tail_sketch.size(); ++i) ids[i] = tail_row_base + static_cast<uint32_t>(i);
    Pca16CertifyParams p;
    p.proj_x = proj_x;
    p.x_perp_norm = x_perp_norm;
    p.tail_sketch = tail_sketch;
    p.tail_row_ids = ids.data();
    p.hot_row_ids = hot_row_ids;
    p.hot_logits = hot_logits;
    p.top_k = top_k;
    p.row_list_cap = row_list_cap;
    p.verify_full = verify_full;
    return certify_greedy_and_pruned_rows(p, std::forward<ExactTailLogitFn>(exact_tail_logit));
}

// ---- Nucleus certification (explicit sidecar only when top_p < 1) ------------------

struct NucleusResult {
    Error error = Error::Ok;
    std::vector<TopKRow> selected; // sorted by (logit desc, row_id asc), nucleus prefix
    double nucleus_mass = 0.0;
    bool used_sidecar = false;
    constexpr bool ok() const noexcept { return error == Error::Ok; }
};

struct NucleusParams {
    std::span<const uint32_t> hot_row_ids{};
    std::span<const float> hot_logits{};          // exact hot logits
    const uint32_t* tail_row_ids = nullptr;       // [sidecar_exact_z_tail.size()] when sidecar provided
    std::span<const float> sidecar_exact_z_tail{}; // EXPLICIT exact tail logits; required when top_p < 1
    float top_p = 1.0f;                            // nucleus threshold; < 1 => sidecar required
};

// Nucleus certification. Fail-closed:
//  - top_p < 1 without explicit sidecar_exact_z_tail => NucleusCertificationKilled
//  - invalid top_p / NaN / Inf / empty / shape mismatch => InvalidInput
inline NucleusResult certify_nucleus(const NucleusParams& p) {
    NucleusResult out;

    // Validate top_p.
    if (!std::isfinite(static_cast<double>(p.top_p)) || p.top_p <= 0.0f || p.top_p > 1.0f) {
        out.error = Error::InvalidInput;
        return out;
    }
    if (p.hot_row_ids.size() != p.hot_logits.size()) { out.error = Error::InvalidInput; return out; }
    const bool has_sidecar = (p.sidecar_exact_z_tail.data() != nullptr) && (!p.sidecar_exact_z_tail.empty());
    const bool sidecar_ptr_only = (p.sidecar_exact_z_tail.data() != nullptr) && (p.sidecar_exact_z_tail.empty());
    // Explicit sidecar means the caller provided the sidecar buffer (even if empty is suspicious).
    const bool sidecar_explicit = (p.sidecar_exact_z_tail.data() != nullptr);

    if (p.top_p < 1.0f) {
        // Nucleus without explicit sidecar_exact_z_tail is killed (contract).
        if (!sidecar_explicit) {
            out.error = Error::NucleusCertificationKilled;
            return out;
        }
        // Sidecar provided but tail_row_ids missing while sidecar non-empty => invalid.
        if (has_sidecar && p.tail_row_ids == nullptr) {
            out.error = Error::InvalidInput;
            return out;
        }
    }

    // Validate hot rows.
    std::vector<TopKRow> all;
    all.reserve(p.hot_row_ids.size() + p.sidecar_exact_z_tail.size());
    std::unordered_set<uint32_t> seen;
    seen.reserve((p.hot_row_ids.size() + p.sidecar_exact_z_tail.size()) * 2 + 1);
    for (size_t i = 0; i < p.hot_row_ids.size(); ++i) {
        const float v = p.hot_logits[i];
        if (!std::isfinite(static_cast<double>(v))) { out.error = Error::InvalidInput; return out; }
        const uint32_t rid = p.hot_row_ids[i];
        if (!seen.insert(rid).second) { out.error = Error::InvalidInput; return out; }
        all.push_back(TopKRow{rid, v});
    }
    // Validate/use sidecar if explicitly provided.
    if (sidecar_explicit) {
        out.used_sidecar = true;
        for (size_t i = 0; i < p.sidecar_exact_z_tail.size(); ++i) {
            const float v = p.sidecar_exact_z_tail[i];
            if (!std::isfinite(static_cast<double>(v))) { out.error = Error::InvalidInput; return out; }
            const uint32_t row_id = p.tail_row_ids ? p.tail_row_ids[i] : static_cast<uint32_t>(i);
            if (!seen.insert(row_id).second) { out.error = Error::InvalidInput; return out; }
            all.push_back(TopKRow{row_id, v});
        }
        (void)sidecar_ptr_only;
    }

    if (all.empty()) { out.error = Error::InvalidInput; return out; }

    // Stable original-index tie breaking before softmax/nucleus prefix.
    std::sort(all.begin(), all.end(), topk_better);

    // Softmax (stable, max-subtracted).
    double max_logit = -std::numeric_limits<double>::infinity();
    for (const auto& r : all) max_logit = std::max(max_logit, static_cast<double>(r.logit));
    if (!std::isfinite(max_logit)) { out.error = Error::InvalidInput; return out; }
    std::vector<double> probs(all.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < all.size(); ++i) {
        const double e = std::exp(static_cast<double>(all[i].logit) - max_logit);
        probs[i] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) { out.error = Error::InvalidInput; return out; }
    for (double& v : probs) v /= sum;

    // Nucleus prefix.
    const double target = static_cast<double>(p.top_p);
    double cum = 0.0;
    size_t cut = all.size();
    for (size_t i = 0; i < all.size(); ++i) {
        cum += probs[i];
        if (cum >= target) { cut = i + 1; break; }
    }
    if (cut == 0) cut = 1; // defensive
    out.selected.assign(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(cut));
    out.nucleus_mass = cum;
    out.error = Error::Ok;
    return out;
}

// ---- Self-Cost E_k Loop Controller (0 lm_head calls, 0 B extra VRAM) ---------------

struct SelfCostStepResult {
    Error error = Error::Ok;
    bool stop = false;
    bool early_exit = false;
    bool divergence = false;
    uint32_t k = 0;
    float e_k = 0.0f;
    float e_1 = 0.0f;
    float prev_e = 0.0f;
    bool has_e1 = false;
    bool has_prev = false;
    constexpr bool ok() const noexcept { return error == Error::Ok; }
};

struct SelfCostLoopController {
    // Contract constants.
    float tau_ratio = kSelfCostTauRatio;   // 0.5
    float diverge_ratio = 1.0f;             // divergence when E_k > diverge_ratio * E_prev
    uint32_t max_k = kSelfCostMaxK;         // hard 4

    // State.
    bool has_e1 = false;
    bool has_prev = false;
    bool stopped = false;
    uint32_t last_k = 0;
    float e1 = 0.0f;
    float prev_e = 0.0f;

    void reset() noexcept {
        has_e1 = false;
        has_prev = false;
        stopped = false;
        last_k = 0;
        e1 = 0.0f;
        prev_e = 0.0f;
    }

    // Step the controller with E_k = ||F(x_k)||_2.
    // Fail-closed:
    //  - frozen_trunk == true => FrozenTrunkLoopKilled
    //  - k == 0 or k > max_k or max_k > 4 => InvalidInput
    //  - nonconsecutive k (first must be 1, then +1) => InvalidInput
    //  - non-finite / negative E_k => InvalidInput
    //  - bad tau_ratio/diverge_ratio => InvalidInput
    SelfCostStepResult step(uint32_t k, float e_k, bool frozen_trunk) {
        SelfCostStepResult out;
        out.k = k;
        out.e_k = e_k;

        // Validate config.
        if (!(max_k >= 1 && max_k <= kSelfCostMaxK)) { out.error = Error::InvalidInput; return out; }
        if (!std::isfinite(static_cast<double>(tau_ratio)) || tau_ratio < 0.0f || tau_ratio > 1.0f) {
            out.error = Error::InvalidInput; return out;
        }
        if (!std::isfinite(static_cast<double>(diverge_ratio)) || diverge_ratio < 0.0f) {
            out.error = Error::InvalidInput; return out;
        }

        // Trained loop only.
        if (frozen_trunk) {
            out.error = Error::FrozenTrunkLoopKilled;
            return out;
        }

        // Validate k.
        if (k == 0 || k > max_k) { out.error = Error::InvalidInput; return out; }
        // Nonconsecutive / bad start.
        if (!has_prev && k != 1) { out.error = Error::InvalidInput; return out; }
        if (has_prev && k != last_k + 1) { out.error = Error::InvalidInput; return out; }

        // Validate E_k.
        if (!std::isfinite(static_cast<double>(e_k)) || e_k < 0.0f) {
            out.error = Error::InvalidInput; return out;
        }

        // Already stopped: sticky stop (fail-closed against accidental extra work).
        if (stopped) {
            out.stop = true;
            out.early_exit = false;
            out.divergence = false;
            out.has_e1 = has_e1;
            out.has_prev = has_prev;
            out.e_1 = e1;
            out.prev_e = prev_e;
            out.error = Error::Ok;
            return out;
        }

        if (k == 1) {
            e1 = e_k;
            has_e1 = true;
            out.e_1 = e1;
            out.has_e1 = true;
            out.early_exit = (e_k <= tau_ratio * e1); // true when e1 == 0
            out.divergence = false;
        } else {
            out.e_1 = e1;
            out.has_e1 = has_e1;
            out.prev_e = prev_e;
            out.has_prev = true;
            out.early_exit = (e_k <= tau_ratio * e1);
            out.divergence = (e_k > diverge_ratio * prev_e);
        }

        out.stop = out.early_exit || out.divergence;
        if (out.stop) stopped = true;

        prev_e = e_k;
        has_prev = true;
        last_k = k;
        out.error = Error::Ok;
        return out;
    }
};

// ---- LiveMem Real ZOH Integrator (Theorem-1 envelope) -----------------------------

struct ZohCoeffs {
    double q = 1.0;           // exp(-gamma*dt)
    double a = 0.0;           // ZOH input coefficient
    double one_minus_q = 0.0; // -expm1(-gamma*dt) = 1-q (stable)
};

struct ZohScalarResult {
    Error error = Error::Ok;
    ZohCoeffs coeffs{};
    double next_state = 0.0;
    constexpr bool ok() const noexcept { return error == Error::Ok; }
};

inline bool zoh_finite(double v) noexcept { return std::isfinite(v) != 0; }

// Exact ZOH coefficients.
// q = exp(-gamma*dt)
// a = (gamma > 1e-12) ? b0 * (-expm1(-gamma*dt)) / gamma : b0 * dt
// Fail-closed on dt <= 0, gamma < 0, or non-finite inputs.
inline Error zoh_coeffs(double dt, double gamma, double b0, ZohCoeffs* out) noexcept {
    if (!out) return Error::InvalidInput;
    *out = ZohCoeffs{};
    if (!zoh_finite(dt) || !zoh_finite(gamma) || !zoh_finite(b0)) return Error::InvalidInput;
    if (dt <= 0.0) return Error::InvalidInput;
    if (gamma < 0.0) return Error::InvalidInput;

    const double product = gamma * dt;
    if (!zoh_finite(product) || product < 0.0) return Error::InvalidInput;

    const double q = std::exp(-product);
    const double one_minus_q = -std::expm1(-product); // stable for small product
    const double a = (gamma > 1e-12) ? (b0 * one_minus_q / gamma) : (b0 * dt);

    if (!zoh_finite(q) || !zoh_finite(one_minus_q) || !zoh_finite(a)) return Error::InvalidInput;
    if (q < 0.0 || q > 1.0) return Error::InvalidInput;
    if (one_minus_q < 0.0 || one_minus_q > 1.0) return Error::InvalidInput;

    out->q = q;
    out->a = a;
    out->one_minus_q = one_minus_q;
    return Error::Ok;
}

// Scalar ZOH step: next = q*state + a*input.
inline ZohScalarResult zoh_step_scalar(double state, double input, double dt, double gamma, double b0) noexcept {
    ZohScalarResult r;
    if (!zoh_finite(state) || !zoh_finite(input)) { r.error = Error::InvalidInput; return r; }
    r.error = zoh_coeffs(dt, gamma, b0, &r.coeffs);
    if (r.error != Error::Ok) return r;
    const double next = r.coeffs.q * state + r.coeffs.a * input;
    if (!zoh_finite(next)) { r.error = Error::InvalidInput; return r; }
    r.next_state = next;
    return r;
}

// Vector ZOH step: out[i] = q*state[i] + a*input[i].
inline Error zoh_step(std::span<const double> state,
                      std::span<const double> input,
                      double dt,
                      double gamma,
                      double b0,
                      std::span<double> out,
                      ZohCoeffs* coeffs_out = nullptr) noexcept {
    if (state.size() != input.size() || state.size() != out.size()) return Error::InvalidInput;
    if (state.empty()) return Error::InvalidInput;
    for (double v : state) if (!zoh_finite(v)) return Error::InvalidInput;
    for (double v : input) if (!zoh_finite(v)) return Error::InvalidInput;
    ZohCoeffs c{};
    const Error e = zoh_coeffs(dt, gamma, b0, &c);
    if (e != Error::Ok) return e;
    for (size_t i = 0; i < state.size(); ++i) {
        const double next = c.q * state[i] + c.a * input[i];
        if (!zoh_finite(next)) return Error::InvalidInput;
        out[i] = next;
    }
    if (coeffs_out) *coeffs_out = c;
    return Error::Ok;
}

// L2 norm (double).
inline double l2_norm(std::span<const double> v) noexcept {
    double ss = 0.0;
    for (double x : v) ss += x * x;
    return std::sqrt(ss);
}

// ---- Theorem-1 uniform envelope check ---------------------------------------------

struct UniformBoundResult {
    Error error = Error::Ok;
    double required_bound = 0.0;
    double bound = 0.0;
    double state_norm = 0.0;
    double next_norm = 0.0;
    constexpr bool ok() const noexcept { return error == Error::Ok; }
};

// Check existing bound against a state norm only (no step).
inline UniformBoundResult assert_uniform_bound(std::span<const double> state,
                                               double bound,
                                               double tolerance = 1e-12) {
    UniformBoundResult r;
    r.bound = bound;
    if (!zoh_finite(bound) || bound < 0.0) { r.error = Error::InvalidInput; return r; }
    if (!zoh_finite(tolerance) || tolerance < 0.0) { r.error = Error::InvalidInput; return r; }
    if (state.empty()) { r.error = Error::InvalidInput; return r; }
    for (double v : state) if (!zoh_finite(v)) { r.error = Error::InvalidInput; return r; }
    const double sn = l2_norm(state);
    if (!zoh_finite(sn)) { r.error = Error::InvalidInput; return r; }
    r.state_norm = sn;
    r.next_norm = sn; // no step
    r.required_bound = sn;
    const double scale = std::max(1.0, bound);
    if (sn > bound + tolerance * scale) { r.error = Error::InvalidInput; return r; }
    r.error = Error::Ok;
    return r;
}

// Full Theorem-1 envelope check: computes required bound from (state,input,dt,gamma,b0),
// optionally validates/uses an explicit bound, then checks both current and next state.
inline UniformBoundResult assert_uniform_bound(std::span<const double> state,
                                               std::span<const double> input,
                                               double dt,
                                               double gamma,
                                               double b0,
                                               double bound = -1.0,
                                               double tolerance = 1e-12) {
    UniformBoundResult r;
    if (!zoh_finite(tolerance) || tolerance < 0.0) { r.error = Error::InvalidInput; return r; }
    if (state.size() != input.size() || state.empty()) { r.error = Error::InvalidInput; return r; }
    for (double v : state) if (!zoh_finite(v)) { r.error = Error::InvalidInput; return r; }
    for (double v : input) if (!zoh_finite(v)) { r.error = Error::InvalidInput; return r; }

    ZohCoeffs c{};
    const Error ce = zoh_coeffs(dt, gamma, b0, &c);
    if (ce != Error::Ok) { r.error = ce; return r; }

    // Compute next state.
    std::vector<double> next(state.size(), 0.0);
    for (size_t i = 0; i < state.size(); ++i) {
        next[i] = c.q * state[i] + c.a * input[i];
        if (!zoh_finite(next[i])) { r.error = Error::InvalidInput; return r; }
    }

    const double state_norm = l2_norm(state);
    const double input_norm = l2_norm(input);
    const double next_norm = l2_norm(next);
    if (!zoh_finite(state_norm) || !zoh_finite(input_norm) || !zoh_finite(next_norm)) {
        r.error = Error::InvalidInput; return r;
    }
    r.state_norm = state_norm;
    r.next_norm = next_norm;

    // Theorem-1 required uniform bound.
    double required = 0.0;
    if (c.one_minus_q > 0.0) {
        const double drive_bound = std::abs(c.a) * input_norm / c.one_minus_q;
        if (!zoh_finite(drive_bound)) { r.error = Error::InvalidInput; return r; }
        required = std::max(state_norm, drive_bound);
    } else {
        // q == 1: zero drive keeps bound; nonzero drive has no uniform bound.
        if (std::abs(c.a) * input_norm == 0.0) {
            required = state_norm;
        } else {
            r.error = Error::InvalidInput; // no uniform bound exists
            r.required_bound = std::numeric_limits<double>::infinity();
            return r;
        }
    }
    if (!zoh_finite(required) || required < 0.0) { r.error = Error::InvalidInput; return r; }
    r.required_bound = required;

    double use_bound = bound;
    if (bound < 0.0) {
        use_bound = required;
    } else {
        if (!zoh_finite(bound)) { r.error = Error::InvalidInput; return r; }
        if (bound + tolerance * std::max(1.0, bound) < required) {
            r.error = Error::InvalidInput; // bound too small for Theorem-1
            r.bound = bound;
            return r;
        }
        use_bound = bound;
    }
    r.bound = use_bound;

    const double scale = std::max(1.0, use_bound);
    if (state_norm > use_bound + tolerance * scale) { r.error = Error::InvalidInput; return r; }
    if (next_norm > use_bound + tolerance * scale) { r.error = Error::InvalidInput; return r; }

    r.error = Error::Ok;
    return r;
}

// Scalar convenience overload.
inline UniformBoundResult assert_uniform_bound(double state,
                                               double input,
                                               double dt,
                                               double gamma,
                                               double b0,
                                               double bound = -1.0,
                                               double tolerance = 1e-12) {
    const double s[1] = {state};
    const double u[1] = {input};
    return assert_uniform_bound(std::span<const double>(s, 1), std::span<const double>(u, 1),
                                dt, gamma, b0, bound, tolerance);
}

} // namespace hf::nemochonk::w133d
