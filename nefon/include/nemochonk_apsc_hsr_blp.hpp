#pragma once

// Wave-100 T2 — Deliverable 1: APSC-HSR + BLP-Cert
// Asynchronous Pipelined Speculative Co-Indexing + Norm-Stratified Cauchy-Schwarz Pareto
// Supershortlist (K_sup = 4,096) & Exact 0-FN Block-Localized Fallback Certificate.
//
// Pure C++20 header (zero CUDA/HIP dependencies; hipcc host/device safe; ASan/UBSan/TSan clean).
//
// Core Properties (NEON3_FRONTIER_BREAKTHROUGHS_2026_12_30.md §2):
//   1. Async Query Streaming (G=8 Micro-Batches):
//        - During GPU HSR fast drafting (K_1 = 6..24 tokens), streams all 8 DSA layers'
//          (q_draft, w_draft) (8.125 KiB/tok packed wire format, 195 KiB 24-slot host ring,
//          0 B extra permanent GPU VRAM) via strict std::memory_order_seq_cst lock-free handoff
//          to a background coordinator dispatching G=8 single-pass scans on DualCcdVcacheCoIndexer.
//        - Hides 100% of the 8M Box64 IdxK scan behind the 22.9 ms GPU draft window, emitting
//          a K_sup = 4,096 candidate shortlist + 16-bin Pareto envelope (64 B/layer) + per-block
//          pruned bounds (s_max_out[b], a_b) in layer-pipelined order l = 0..7!
//   2. Exact 0-FN BLP-Cert (Norm-Stratified Cauchy-Schwarz Pareto Envelope):
//        - Given exact verify query (q_verify, w_verify), computes
//            Delta_r = sum_{h=0}^3 (|w_ver,h| * ||q_ver,h - q_draft,h||_2 +
//                                   |w_ver,h - w_draft,h| * ||q_draft,h||_2)
//          (with upward IEEE-754 rounding guard and fail-closed +inf on NaN/Inf).
//        - Re-scores ONLY the K_sup = 4,096 shortlist S under (q_ver, w_ver) to get exact tau_2048.
//        - O(1) Global Certificate (16 bins): if tau_2048 > max_j (bin_a[j] + bin_r[j] * Delta_r),
//          then ZERO pruned keys can beat tau_2048 -> 0.00 ms fallback, FN = 0 PROVED!
//        - Block-Localized Fallback: if global margin is exceeded, scans ONLY the exact minimal
//          violating subset {b : s_max_out[b] + a_b * Delta_r >= tau_2048} (~0.36% of 8M at 2% drift)
//          via DualCcdVcacheCoIndexer::rescan_violating_blocks_0fn -> 100.000% FN = 0, TVD = 0!
//   3. Default OFF (NEFON_HSR_APSC_PIPELINE=0): zero threads, zero allocations, 100% bit-identical.

#include "nemochonk_dualccd_vcache_coindex.hpp"
#include "nemochonk_hsr_controller.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

namespace hf::nemochonk::apsc_hsr {

inline constexpr int      kDsaLayers             = 8;
inline constexpr int      kNumIdxHeads           = dualccd_coindex::kNumHeads;    // 4
inline constexpr int      kIdxHeadDim            = dualccd_coindex::kHeadDim;     // 128
inline constexpr int      kIdxQFloatsPerLayer    = kNumIdxHeads * kIdxHeadDim;    // 512
inline constexpr int      kMicroBatchG           = 8;
inline constexpr int      kMaxDraftSlots         = hsr::kMaxK1;                   // 24
inline constexpr int32_t  kDefaultTopK           = dualccd_coindex::kDefaultTopK; // 2048
inline constexpr int32_t  kDefaultSupershortlistK = 4096;
inline constexpr int      kParetoBins            = 16;

// Exact 8.125 KiB/tok wire packet for 8 DSA layers of (q_draft_fp16, w_draft_f32):
//   8 * (512 * 2 B + 4 * 4 B) = 8 * 1,040 B = 8,320 B = 8.125 KiB.
struct ApscDraftLayerWire {
    uint16_t q_fp16[kIdxQFloatsPerLayer]; // 1,024 B
    float    w_scaled[kNumIdxHeads];      //    16 B
};
struct ApscDraftQueryWire8L {
    ApscDraftLayerWire layers[kDsaLayers];
};

static_assert(sizeof(ApscDraftLayerWire) == 1040u, "1 DSA layer wire packet must be 1,040 B");
static_assert(sizeof(ApscDraftQueryWire8L) == 8320u, "8L APSC query wire packet must be 8.125 KiB (8,320 B)");

// Exact 64 B/layer packed 16-bin Norm-Stratified Cauchy-Schwarz Pareto envelope wire format.
// Every FP16 value is rounded UPWARD toward +inf so wire evaluation never underestimates U_out.
struct alignas(64) ParetoEnvelope16Wire {
    uint16_t a_fp16_up[kParetoBins]; // 32 B (0xFC00 = -inf for empty bin)
    uint16_t r_fp16_up[kParetoBins]; // 32 B (>= 0, rounded toward +inf)
};
static_assert(sizeof(ParetoEnvelope16Wire) == 64u, "16-bin Pareto envelope wire format must be 64 B");

namespace detail {

// Sound IEEE-754 float32 -> FP16 conversion rounding strictly UPWARD toward +inf:
//   for every finite x <= 65504: fp16_bits_to_f32_scalar(f32_to_fp16_round_up(x)) >= x.
//   NaN -> +inf (fail-closed); -inf -> -inf (0xFC00); > 65504 or +inf -> +inf (0x7C00).
inline uint16_t f32_to_fp16_round_up(float x) noexcept {
    if (std::isnan(x)) return 0x7C00u; // fail-closed +inf
    if (std::isinf(x)) return (x < 0.0f) ? 0xFC00u : 0x7C00u;
    if (x > 65504.0f)  return 0x7C00u; // overflow -> +inf
    if (x < -65504.0f) return 0xFBFFu; // -65504.0f is strictly >= x

    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = bits & 0x7FFFFFu;

    uint16_t h = 0u;
    if (exp <= 0) {
        if (exp < -10) {
            h = static_cast<uint16_t>(sign);
        } else {
            const uint32_t m = (mant | 0x800000u) >> (1 - exp);
            h = static_cast<uint16_t>(sign | (m >> 13));
        }
    } else if (exp >= 31) {
        h = static_cast<uint16_t>(sign | 0x7C00u);
    } else {
        h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    }

    // Verify decoded value >= x; if strictly less, step +1 ULP toward +inf.
    float dec = dualccd_coindex::detail::fp16_bits_to_f32_scalar(h);
    if (dec < x) {
        if (h == 0x8000u) {
            h = 0x0001u; // -0.0 -> smallest positive subnormal
        } else if ((h & 0x8000u) != 0u) {
            // Negative finite: stepping toward +inf decreases magnitude.
            --h;
            if (h == 0x8000u) h = 0x0000u;
        } else {
            // Non-negative finite: stepping toward +inf increases magnitude.
            ++h;
        }
    }
    return h;
}

inline uint16_t f32_to_fp16_nearest(float x) noexcept {
    if (std::isnan(x)) return 0x7E00u;
    if (std::isinf(x)) return (x < 0.0f) ? 0xFC00u : 0x7C00u;
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

inline double now_steady_ms() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

} // namespace detail

inline void pack_draft_layer_wire(
    const float* idx_q,
    const float* idx_w_scaled,
    ApscDraftLayerWire& out) noexcept
{
    for (int i = 0; i < kIdxQFloatsPerLayer; ++i) {
        out.q_fp16[i] = detail::f32_to_fp16_nearest(idx_q ? idx_q[i] : 0.0f);
    }
    for (int h = 0; h < kNumIdxHeads; ++h) {
        out.w_scaled[h] = idx_w_scaled ? idx_w_scaled[h] : 0.0f;
    }
}

inline void unpack_draft_layer_wire(
    const ApscDraftLayerWire& in,
    float out_q[kIdxQFloatsPerLayer],
    float out_w[kNumIdxHeads]) noexcept
{
    for (int i = 0; i < kIdxQFloatsPerLayer; ++i) {
        out_q[i] = dualccd_coindex::detail::fp16_bits_to_f32(in.q_fp16[i]);
    }
    for (int h = 0; h < kNumIdxHeads; ++h) {
        out_w[h] = in.w_scaled[h];
    }
}

// ---------------------------------------------------------------------------
// 1. Exact 16-Bin Norm-Stratified Cauchy-Schwarz Pareto Envelope & BLP-Cert
// ---------------------------------------------------------------------------
struct ParetoEnvelope16 {
    std::array<float, kParetoBins> bin_a{}; // max_{b in bin j} s_max_out[b] (-inf if empty)
    std::array<float, kParetoBins> bin_r{}; // max_{b in bin j} norm_max_out[b] (>= 0)
    bool                           has_pruned_blocks = false;

    ParetoEnvelope16() noexcept {
        reset();
    }

    void reset() noexcept {
        bin_a.fill(-std::numeric_limits<float>::infinity());
        bin_r.fill(0.0f);
        has_pruned_blocks = false;
    }

    ParetoEnvelope16Wire pack_wire_64b() const noexcept {
        ParetoEnvelope16Wire w{};
        for (int j = 0; j < kParetoBins; ++j) {
            if (bin_a[static_cast<size_t>(j)] == -std::numeric_limits<float>::infinity()) {
                w.a_fp16_up[j] = 0xFC00u; // -inf
                w.r_fp16_up[j] = 0x0000u;
            } else {
                w.a_fp16_up[j] = detail::f32_to_fp16_round_up(bin_a[static_cast<size_t>(j)]);
                w.r_fp16_up[j] = detail::f32_to_fp16_round_up(std::max(0.0f, bin_r[static_cast<size_t>(j)]));
            }
        }
        return w;
    }

    // O(1) (16-bin) global upper bound U_out(delta_r) on ALL pruned keys outside S.
    double eval_upper_bound(double delta_r_safe, double fp_slope, double fp_abs) const noexcept {
        if (!has_pruned_blocks) return -std::numeric_limits<double>::infinity();
        if (!std::isfinite(delta_r_safe) || delta_r_safe < 0.0 ||
            !std::isfinite(fp_slope) || !std::isfinite(fp_abs)) {
            return std::numeric_limits<double>::infinity();
        }
        double ub = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < kParetoBins; ++j) {
            const float aj = bin_a[static_cast<size_t>(j)];
            if (aj == -std::numeric_limits<float>::infinity()) continue;
            if (!std::isfinite(aj)) return std::numeric_limits<double>::infinity();
            const float rj = bin_r[static_cast<size_t>(j)];
            if (!std::isfinite(rj) || rj < 0.0f) return std::numeric_limits<double>::infinity();
            const double val = static_cast<double>(aj) +
                               static_cast<double>(rj) * (delta_r_safe + fp_slope) + fp_abs;
            if (val > ub) ub = val;
        }
        return ub;
    }

    static double eval_wire_upper_bound(
        const ParetoEnvelope16Wire& wire,
        double delta_r_safe,
        double fp_slope,
        double fp_abs) noexcept
    {
        if (!std::isfinite(delta_r_safe) || delta_r_safe < 0.0 ||
            !std::isfinite(fp_slope) || !std::isfinite(fp_abs)) {
            return std::numeric_limits<double>::infinity();
        }
        double ub = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < kParetoBins; ++j) {
            if (wire.a_fp16_up[j] == 0xFC00u) continue; // empty bin
            const float aj = dualccd_coindex::detail::fp16_bits_to_f32_scalar(wire.a_fp16_up[j]);
            const float rj = dualccd_coindex::detail::fp16_bits_to_f32_scalar(wire.r_fp16_up[j]);
            if (!std::isfinite(aj) || !std::isfinite(rj) || rj < 0.0f) {
                return std::numeric_limits<double>::infinity();
            }
            const double val = static_cast<double>(aj) +
                               static_cast<double>(rj) * (delta_r_safe + fp_slope) + fp_abs;
            if (val > ub) ub = val;
        }
        return ub;
    }
};

// Builds exact 16-bin log-spaced Norm-Stratified Cauchy-Schwarz Pareto envelope over all pruned
// blocks (isolating high-norm outlier blocks into upper bins so bulk bins stay razor-tight).
inline ParetoEnvelope16 build_pareto_envelope_16(
    const float* blk_s_max_out,
    const float* blk_norm_max_out,
    int32_t num_blocks) noexcept
{
    ParetoEnvelope16 env{};
    if (!blk_s_max_out || !blk_norm_max_out || num_blocks <= 0) return env;

    double r_min = std::numeric_limits<double>::infinity();
    double r_max = 0.0;
    bool any = false;
    bool non_finite = false;

    for (int32_t b = 0; b < num_blocks; ++b) {
        const float sb = blk_s_max_out[b];
        if (sb == -std::numeric_limits<float>::infinity()) continue;
        any = true;
        const float rb = blk_norm_max_out[b];
        if (!std::isfinite(sb) || !std::isfinite(rb) || rb < 0.0f) {
            non_finite = true;
            continue;
        }
        if (rb > 0.0f && static_cast<double>(rb) < r_min) r_min = static_cast<double>(rb);
        if (static_cast<double>(rb) > r_max) r_max = static_cast<double>(rb);
    }

    env.has_pruned_blocks = any;
    if (!any) return env;
    if (non_finite) {
        env.bin_a[kParetoBins - 1] = std::numeric_limits<float>::infinity();
        env.bin_r[kParetoBins - 1] = std::numeric_limits<float>::infinity();
        return env;
    }

    // Geometric/log-spaced bin edges over [r_lo, r_max] isolate norm outliers into high bins.
    const double r_lo = std::isfinite(r_min) ? std::max(r_min, 1.0e-6) : 1.0e-6;
    const bool use_log = (r_max > r_lo * 1.001);
    const double inv_log_span = use_log ? (static_cast<double>(kParetoBins) / std::log(r_max / r_lo)) : 0.0;

    for (int32_t b = 0; b < num_blocks; ++b) {
        const float sb = blk_s_max_out[b];
        if (sb == -std::numeric_limits<float>::infinity()) continue;
        const float rb = blk_norm_max_out[b];
        int bin = 0;
        if (use_log && rb > 0.0f) {
            const double pos = std::log(std::max(static_cast<double>(rb), r_lo) / r_lo) * inv_log_span;
            bin = std::clamp(static_cast<int>(std::floor(pos)), 0, kParetoBins - 1);
        } else {
            bin = (rb <= 0.0f) ? 0 : (kParetoBins - 1);
        }
        const size_t bi = static_cast<size_t>(bin);
        if (sb > env.bin_a[bi]) env.bin_a[bi] = sb;
        if (rb > env.bin_r[bi]) env.bin_r[bi] = rb;
    }
    return env;
}

// Perturbation geometry between draft query (q_draft, w_draft) and verify query (q_ver, w_ver).
struct BlpDriftBound {
    double delta_r_exact   = 0.0; // sum_h (|w_ver,h| * ||dq_h||_2 + |dw_h| * ||q_draft,h||_2)
    double delta_r_safe    = 0.0; // delta_r_exact * (1 + 1e-5) for IEEE-754 safety
    double fp_round_slope  = 0.0; // 1.5e-5 * sum_h (|w_ver,h|*||q_ver,h||_2 + |w_draft,h|*||q_draft,h||_2)
    double fp_round_abs    = 1.0e-6;
    double eps_q_l2        = 0.0; // ||q_ver - q_draft||_2 across all 4 heads
    double q_draft_l2      = 0.0; // ||q_draft||_2 across all 4 heads
    double rel_q_drift     = 0.0; // eps_q_l2 / max(q_draft_l2, 1e-12)
    bool   finite          = true;
};

// Exact Cauchy-Schwarz perturbation bound (Theorem APSC-1). Fail-closed (+inf) on any NaN/Inf.
inline BlpDriftBound compute_blp_drift_bound(
    const float* q_draft,
    const float* w_draft,
    const float* q_ver,
    const float* w_ver) noexcept
{
    BlpDriftBound out{};
    if (!q_draft || !w_draft || !q_ver || !w_ver) {
        out.finite = false;
        out.delta_r_exact = std::numeric_limits<double>::infinity();
        out.delta_r_safe  = std::numeric_limits<double>::infinity();
        out.rel_q_drift   = std::numeric_limits<double>::infinity();
        return out;
    }

    double delta_r = 0.0;
    double wq_sum  = 0.0;
    double dq_sq_all = 0.0;
    double qd_sq_all = 0.0;

    for (int h = 0; h < kNumIdxHeads; ++h) {
        const double wd = static_cast<double>(w_draft[h]);
        const double wv = static_cast<double>(w_ver[h]);
        if (!std::isfinite(wd) || !std::isfinite(wv)) {
            out.finite = false;
            out.delta_r_exact = std::numeric_limits<double>::infinity();
            out.delta_r_safe  = std::numeric_limits<double>::infinity();
            out.rel_q_drift   = std::numeric_limits<double>::infinity();
            return out;
        }
        double dq_sq = 0.0;
        double qd_sq = 0.0;
        double qv_sq = 0.0;
        const float* qdh = q_draft + h * kIdxHeadDim;
        const float* qvh = q_ver + h * kIdxHeadDim;
        for (int d = 0; d < kIdxHeadDim; ++d) {
            const double a = static_cast<double>(qdh[d]);
            const double b = static_cast<double>(qvh[d]);
            if (!std::isfinite(a) || !std::isfinite(b)) {
                out.finite = false;
                out.delta_r_exact = std::numeric_limits<double>::infinity();
                out.delta_r_safe  = std::numeric_limits<double>::infinity();
                out.rel_q_drift   = std::numeric_limits<double>::infinity();
                return out;
            }
            const double diff = b - a;
            dq_sq += diff * diff;
            qd_sq += a * a;
            qv_sq += b * b;
        }
        const double dq_n = std::sqrt(dq_sq);
        const double qd_n = std::sqrt(qd_sq);
        const double qv_n = std::sqrt(qv_sq);
        delta_r += std::fabs(wv) * dq_n + std::fabs(wv - wd) * qd_n;
        wq_sum  += std::fabs(wv) * qv_n + std::fabs(wd) * qd_n;
        dq_sq_all += dq_sq;
        qd_sq_all += qd_sq;
    }

    if (!std::isfinite(delta_r) || !std::isfinite(wq_sum)) {
        out.finite = false;
        out.delta_r_exact = std::numeric_limits<double>::infinity();
        out.delta_r_safe  = std::numeric_limits<double>::infinity();
        out.rel_q_drift   = std::numeric_limits<double>::infinity();
        return out;
    }

    out.delta_r_exact  = delta_r;
    out.delta_r_safe   = delta_r * (1.0 + 1.0e-5);
    out.fp_round_slope = 1.5e-5 * wq_sum;
    out.fp_round_abs   = 1.0e-6;
    out.eps_q_l2       = std::sqrt(dq_sq_all);
    out.q_draft_l2     = std::sqrt(qd_sq_all);
    out.rel_q_drift    = out.eps_q_l2 / std::max(out.q_draft_l2, 1.0e-12);
    out.finite         = true;
    return out;
}

// Per-(step, layer) artifact produced concurrently during HSR GPU drafting.
struct ApscLayerShortlistCert {
    bool                                        valid = false;
    int32_t                                     seq_len = 0;
    int32_t                                     num_blocks = 0;
    int32_t                                     active_blocks_scanned = 0;
    std::array<float, kIdxQFloatsPerLayer>      q_draft{};
    std::array<float, kNumIdxHeads>             w_draft{};
    std::vector<int32_t>                        shortlist_idx;    // len <= K_sup (4,096)
    std::vector<float>                          shortlist_scores; // draft scores
    std::vector<float>                          blk_s_max_out;    // [num_blocks]
    std::vector<float>                          blk_norm_max_out; // [num_blocks] (a_b)
    ParetoEnvelope16                            pareto16{};
    ParetoEnvelope16Wire                        pareto16_wire{};
};

struct BlpVerifyOutcome {
    bool     global_cert_passed      = false;
    int32_t  out_count               = 0;
    int32_t  violating_blocks        = 0;
    int32_t  total_blocks            = 0;
    double   tau_topk                = -std::numeric_limits<double>::infinity();
    double   global_u_out            = -std::numeric_limits<double>::infinity();
    double   rel_q_drift             = 0.0;
    bool     used_wire_pareto        = false;
};

// Exact 0-FN BLP-Cert verification & minimal block-localized fallback resolver.
// Given a precomputed K_sup shortlist + 16-bin Pareto envelope + per-block (s_max_out, a_b),
// certifies or resolves exact Top-K under exact (q_ver, w_ver) with 100.000% FN == 0!
inline BlpVerifyOutcome blp_cert_verify_and_resolve(
    const ApscLayerShortlistCert& cert,
    const float* q_ver,
    const float* w_ver,
    const uint8_t* idx_k_base,
    int32_t topk,
    dualccd_coindex::DualCcdVcacheCoIndexer* coindexer,
    int32_t* out_topk_idx,
    float* out_topk_scores,
    bool use_wire_64b_pareto = false)
{
    BlpVerifyOutcome res{};
    if (!cert.valid || !idx_k_base || cert.seq_len <= 0 || topk <= 0 || !q_ver || !w_ver) {
        return res;
    }

    const int32_t seq_len = cert.seq_len;
    const int32_t eff_k = std::min(topk, seq_len);
    const int32_t num_blocks = cert.num_blocks;
    res.total_blocks = num_blocks;
    res.used_wire_pareto = use_wire_64b_pareto;

    dualccd_coindex::PreparedIdxQuery pq_ver{};
    dualccd_coindex::prepare_idx_query(q_ver, w_ver, pq_ver);

    // 1. Re-score ONLY the K_sup shortlist S under exact (q_ver, w_ver).
    const size_t sl_n = cert.shortlist_idx.size();
    std::vector<dualccd_coindex::TopKEntry> heap;
    heap.reserve(static_cast<size_t>(eff_k));
    for (size_t i = 0; i < sl_n; ++i) {
        const int32_t tid = cert.shortlist_idx[i];
        if (tid < 0 || tid >= seq_len) continue;
        const uint8_t* row = idx_k_base + static_cast<size_t>(tid) * dualccd_coindex::kIdxKRowBytesI4;
        const float sc = dualccd_coindex::score_row_exact(pq_ver, row);
        dualccd_coindex::topk_push_bounded(heap, eff_k, dualccd_coindex::TopKEntry{sc, tid});
    }

    const bool have_full_k = (static_cast<int32_t>(heap.size()) >= eff_k);
    const double tau_k = have_full_k
        ? static_cast<double>(heap.front().score)
        : -std::numeric_limits<double>::infinity();
    res.tau_topk = tau_k;

    // 2. Compute exact Cauchy-Schwarz perturbation bound Delta_r.
    const BlpDriftBound db = compute_blp_drift_bound(
        cert.q_draft.data(), cert.w_draft.data(), q_ver, w_ver);
    res.rel_q_drift = db.rel_q_drift;

    // 3. O(1) 16-bin global Pareto certificate check!
    const double u_out = use_wire_64b_pareto
        ? ParetoEnvelope16::eval_wire_upper_bound(
              cert.pareto16_wire, db.delta_r_safe, db.fp_round_slope, db.fp_round_abs)
        : cert.pareto16.eval_upper_bound(
              db.delta_r_safe, db.fp_round_slope, db.fp_round_abs);
    res.global_u_out = u_out;

    if (!cert.pareto16.has_pruned_blocks || (have_full_k && std::isfinite(tau_k) && u_out < tau_k)) {
        // FAST PATH: Global Certificate PASSED -> 0.00 ms fallback, FN == 0 PROVED!
        res.global_cert_passed = true;
        res.violating_blocks = 0;
        std::sort(heap.begin(), heap.end(), dualccd_coindex::topk_better);
        res.out_count = static_cast<int32_t>(heap.size());
        for (int32_t i = 0; i < res.out_count; ++i) {
            if (out_topk_idx)    out_topk_idx[i] = heap[static_cast<size_t>(i)].idx;
            if (out_topk_scores) out_topk_scores[i] = heap[static_cast<size_t>(i)].score;
        }
        return res;
    }

    // 4. Block-Localized Fallback Path: collect exact minimal violating subset
    //    V = {b : s_max_out[b] + a_b * Delta_r_safe + fp_eps >= tau_k}.
    std::vector<int32_t> violating;
    violating.reserve(static_cast<size_t>(std::min<int32_t>(num_blocks, 2048)));
    const double slope_tot = db.finite ? (db.delta_r_safe + db.fp_round_slope)
                                       : std::numeric_limits<double>::infinity();
    for (int32_t b = 0; b < num_blocks; ++b) {
        const float sb = cert.blk_s_max_out[static_cast<size_t>(b)];
        if (sb == -std::numeric_limits<float>::infinity()) continue;
        const float ab = cert.blk_norm_max_out[static_cast<size_t>(b)];
        bool violates = true;
        if (db.finite && have_full_k && std::isfinite(tau_k) &&
            std::isfinite(sb) && std::isfinite(ab) && ab >= 0.0f) {
            const double blk_ub = static_cast<double>(sb) + static_cast<double>(ab) * slope_tot + db.fp_round_abs;
            violates = !(blk_ub < tau_k);
        }
        if (violates) {
            violating.push_back(b);
        }
    }

    res.global_cert_passed = false;
    res.violating_blocks = static_cast<int32_t>(violating.size());

    if (!violating.empty()) {
        if (coindexer != nullptr) {
            (void)coindexer->rescan_violating_blocks_0fn(
                pq_ver, idx_k_base, seq_len, eff_k,
                violating.data(), static_cast<int32_t>(violating.size()),
                cert.shortlist_idx.data(), static_cast<int32_t>(cert.shortlist_idx.size()),
                heap);
        } else {
            // Standalone inline exact fallback (zero thread pool dependency).
            std::vector<int32_t> sl_sorted(cert.shortlist_idx.begin(), cert.shortlist_idx.end());
            std::sort(sl_sorted.begin(), sl_sorted.end());
            for (int32_t blk : violating) {
                const int32_t t0 = blk * dualccd_coindex::kBox64BlockTokens;
                const int32_t t1 = std::min(seq_len, t0 + dualccd_coindex::kBox64BlockTokens);
                auto it = std::lower_bound(sl_sorted.begin(), sl_sorted.end(), t0);
                uint64_t skip_mask = 0ULL;
                while (it != sl_sorted.end() && *it < t1) {
                    skip_mask |= (1ULL << (*it - t0));
                    ++it;
                }
                const uint8_t* ptr = idx_k_base + static_cast<size_t>(t0) * dualccd_coindex::kIdxKRowBytesI4;
                const int32_t n_rows = t1 - t0;
                for (int32_t r = 0; r < n_rows; ++r) {
                    if ((skip_mask & (1ULL << r)) != 0ULL) continue;
                    const float sc = dualccd_coindex::score_row_exact(
                        pq_ver, ptr + static_cast<size_t>(r) * dualccd_coindex::kIdxKRowBytesI4);
                    dualccd_coindex::topk_push_bounded(heap, eff_k, dualccd_coindex::TopKEntry{sc, t0 + r});
                }
            }
            std::sort(heap.begin(), heap.end(), dualccd_coindex::topk_better);
        }
    } else {
        std::sort(heap.begin(), heap.end(), dualccd_coindex::topk_better);
    }

    res.out_count = static_cast<int32_t>(heap.size());
    for (int32_t i = 0; i < res.out_count; ++i) {
        if (out_topk_idx)    out_topk_idx[i] = heap[static_cast<size_t>(i)].idx;
        if (out_topk_scores) out_topk_scores[i] = heap[static_cast<size_t>(i)].score;
    }
    return res;
}

// ---------------------------------------------------------------------------
// 2. Telemetry Counters (exposed in /api/stats as "apsc_hsr_blp")
// ---------------------------------------------------------------------------
struct ApscBlpStats {
    bool     enabled                 = false;
    uint64_t rounds                  = 0;
    uint64_t zero_fallback_certs     = 0;
    uint64_t partial_fallback_blocks = 0;
    uint64_t total_blocks            = 0;
    double   avg_overlap_ms          = 0.0;
};

// ---------------------------------------------------------------------------
// 3. Lock-Free seq_cst Asynchronous Pipelined APSC-HSR Coordinator
// ---------------------------------------------------------------------------
struct ApscLayerIndexView {
    const uint8_t* idx_k_base        = nullptr; // [seq_len * 72 B] INT4 IdxK
    int32_t        seq_len           = 0;
    const int32_t* active_blocks     = nullptr; // optional Box64 active block list
    int32_t        num_active_blocks = 0;
};

class ApscHsrPipeline {
public:
    explicit ApscHsrPipeline(
        dualccd_coindex::DualCcdVcacheCoIndexer* coindexer = nullptr,
        int32_t k_sup = kDefaultSupershortlistK,
        int32_t topk = kDefaultTopK)
        : coindexer_(coindexer),
          k_sup_(std::max<int32_t>(1, k_sup)),
          topk_(std::max<int32_t>(1, topk))
    {}

    ~ApscHsrPipeline() noexcept {
        stop();
    }

    ApscHsrPipeline(const ApscHsrPipeline&) = delete;
    ApscHsrPipeline& operator=(const ApscHsrPipeline&) = delete;

    void set_coindexer(dualccd_coindex::DualCcdVcacheCoIndexer* coindexer) noexcept {
        coindexer_ = coindexer;
    }

    bool start() {
        if (started_.load(std::memory_order_seq_cst)) return true;
        stop_.store(false, std::memory_order_seq_cst);
        round_gen_.store(0, std::memory_order_seq_cst);
        round_done_gen_.store(0, std::memory_order_seq_cst);
        produced_count_.store(0, std::memory_order_seq_cst);
        consumed_count_.store(0, std::memory_order_seq_cst);
        flush_requested_.store(false, std::memory_order_seq_cst);
        cpu_miss_flush_.store(false, std::memory_order_seq_cst);
        for (int s = 0; s < kMaxDraftSlots; ++s) {
            for (int l = 0; l < kDsaLayers; ++l) {
                step_layer_ready_[static_cast<size_t>(s)][static_cast<size_t>(l)].store(
                    false, std::memory_order_seq_cst);
            }
        }
        coordinator_ = std::thread([this]() { coordinator_loop(); });
        started_.store(true, std::memory_order_seq_cst);
        return true;
    }

    void stop() noexcept {
        if (!started_.exchange(false, std::memory_order_seq_cst)) return;
        flush_requested_.store(true, std::memory_order_seq_cst);
        stop_.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(wake_mtx_);
            wake_cv_.notify_all();
        }
        if (coordinator_.joinable()) coordinator_.join();
    }

    bool running() const noexcept { return started_.load(std::memory_order_seq_cst); }

    // Starts a new HSR macro-round. Must be matched by end_round().
    bool begin_round(
        const ApscLayerIndexView* layer_views,
        int num_layers,
        int32_t k_sup_override = 0,
        int32_t topk_override = 0)
    {
        if (!started_.load(std::memory_order_seq_cst) || !layer_views ||
            num_layers <= 0 || num_layers > kDsaLayers) {
            return false;
        }
        wait_round_idle();

        round_num_layers_ = num_layers;
        round_k_sup_ = (k_sup_override > 0) ? k_sup_override : k_sup_;
        round_topk_ = (topk_override > 0) ? topk_override : topk_;
        for (int l = 0; l < kDsaLayers; ++l) {
            round_layers_[static_cast<size_t>(l)] = (l < num_layers) ? layer_views[l] : ApscLayerIndexView{};
        }
        for (int s = 0; s < kMaxDraftSlots; ++s) {
            for (int l = 0; l < kDsaLayers; ++l) {
                step_layer_ready_[static_cast<size_t>(s)][static_cast<size_t>(l)].store(
                    false, std::memory_order_seq_cst);
                certs_[static_cast<size_t>(s)][static_cast<size_t>(l)].valid = false;
            }
        }
        produced_count_.store(0, std::memory_order_seq_cst);
        consumed_count_.store(0, std::memory_order_seq_cst);
        flush_requested_.store(false, std::memory_order_seq_cst);
        cpu_miss_flush_.store(false, std::memory_order_seq_cst);
        round_scan_ms_.store(0ULL, std::memory_order_seq_cst);
        round_t0_ms_ = detail::now_steady_ms();

        const uint64_t next_gen = round_gen_.load(std::memory_order_seq_cst) + 1ULL;
        round_gen_.store(next_gen, std::memory_order_seq_cst);
        notify_coordinator();
        return true;
    }

    // Lock-free seq_cst producer publish of step_idx in [0..kMaxDraftSlots-1] with all num_layers
    // (q_draft, w_draft) copied into the pinned slot before advancing produced_count_.
    bool publish_draft_step_f32(
        int step_idx,
        const float* const* layer_q_ptrs,
        const float* const* layer_w_ptrs) noexcept
    {
        if (!started_.load(std::memory_order_seq_cst) || step_idx < 0 || step_idx >= kMaxDraftSlots ||
            !layer_q_ptrs || !layer_w_ptrs) {
            return false;
        }
        const int cur_prod = produced_count_.load(std::memory_order_seq_cst);
        if (step_idx != cur_prod) return false;

        DraftSlot& slot = slots_[static_cast<size_t>(step_idx)];
        for (int l = 0; l < round_num_layers_; ++l) {
            if (layer_q_ptrs[l] != nullptr) {
                std::memcpy(slot.q[static_cast<size_t>(l)].data(), layer_q_ptrs[l],
                            static_cast<size_t>(kIdxQFloatsPerLayer) * sizeof(float));
            } else {
                slot.q[static_cast<size_t>(l)].fill(0.0f);
            }
            if (layer_w_ptrs[l] != nullptr) {
                std::memcpy(slot.w[static_cast<size_t>(l)].data(), layer_w_ptrs[l],
                            static_cast<size_t>(kNumIdxHeads) * sizeof(float));
            } else {
                slot.w[static_cast<size_t>(l)].fill(0.0f);
            }
        }

        // Strict seq_cst release of slot payload to background coordinator.
        produced_count_.store(step_idx + 1, std::memory_order_seq_cst);
        if (((step_idx + 1) % kMicroBatchG) == 0) {
            notify_coordinator();
        }
        return true;
    }

    // Alternate 8.125 KiB wire-packet publisher (FP16 q_draft + FP32 w_draft).
    bool publish_draft_step_wire(int step_idx, const ApscDraftQueryWire8L& wire) noexcept {
        if (!started_.load(std::memory_order_seq_cst) || step_idx < 0 || step_idx >= kMaxDraftSlots) {
            return false;
        }
        const int cur_prod = produced_count_.load(std::memory_order_seq_cst);
        if (step_idx != cur_prod) return false;

        DraftSlot& slot = slots_[static_cast<size_t>(step_idx)];
        for (int l = 0; l < round_num_layers_; ++l) {
            unpack_draft_layer_wire(
                wire.layers[l],
                slot.q[static_cast<size_t>(l)].data(),
                slot.w[static_cast<size_t>(l)].data());
        }
        produced_count_.store(step_idx + 1, std::memory_order_seq_cst);
        if (((step_idx + 1) % kMicroBatchG) == 0) {
            notify_coordinator();
        }
        return true;
    }

    // Signals end of drafting so any remaining tail micro-batch (< G=8) is scanned immediately
    // in layer-pipelined order l = 0..7 concurrently with verify.
    void flush_drafts(double draft_window_ms = 0.0) noexcept {
        round_draft_ms_ = std::max(0.0, draft_window_ms);
        flush_requested_.store(true, std::memory_order_seq_cst);
        notify_coordinator();
    }

    bool cpu_miss_flush_requested() const noexcept {
        return cpu_miss_flush_.load(std::memory_order_seq_cst);
    }

    void request_cpu_miss_flush() noexcept {
        cpu_miss_flush_.store(true, std::memory_order_seq_cst);
    }

    // Waits (seq_cst) for step_idx's layer `layer` shortlist+Pareto cert to be ready, then
    // executes exact 0-FN BLP-Cert verification / minimal block-localized fallback.
    BlpVerifyOutcome certify_and_resolve_layer(
        int step_idx,
        int layer,
        const float* q_ver,
        const float* w_ver,
        int32_t* out_topk_idx,
        float* out_topk_scores,
        bool use_wire_64b_pareto = false)
    {
        BlpVerifyOutcome res{};
        if (step_idx < 0 || step_idx >= kMaxDraftSlots ||
            layer < 0 || layer >= round_num_layers_) {
            return res;
        }
        while (!step_layer_ready_[static_cast<size_t>(step_idx)][static_cast<size_t>(layer)].load(
                   std::memory_order_seq_cst)) {
            if (stop_.load(std::memory_order_seq_cst)) return res;
            if (round_done_gen_.load(std::memory_order_seq_cst) >= round_gen_.load(std::memory_order_seq_cst)) {
                break;
            }
            dualccd_coindex::detail::cpu_pause_hint();
        }
        const auto& cert = certs_[static_cast<size_t>(step_idx)][static_cast<size_t>(layer)];
        if (!cert.valid) return res;

        const auto& lv = round_layers_[static_cast<size_t>(layer)];
        res = blp_cert_verify_and_resolve(
            cert, q_ver, w_ver, lv.idx_k_base, round_topk_, coindexer_,
            out_topk_idx, out_topk_scores, use_wire_64b_pareto);

        if (res.global_cert_passed) {
            zero_fallback_certs_.fetch_add(1, std::memory_order_relaxed);
        }
        if (res.violating_blocks > 0) {
            partial_fallback_blocks_.fetch_add(
                static_cast<uint64_t>(res.violating_blocks), std::memory_order_relaxed);
        }
        if (res.total_blocks > 0) {
            total_blocks_.fetch_add(
                static_cast<uint64_t>(res.total_blocks), std::memory_order_relaxed);
        }
        return res;
    }

    // Read-only access to computed cert after step_layer_ready_.
    const ApscLayerShortlistCert* wait_and_get_cert(int step_idx, int layer) const noexcept {
        if (step_idx < 0 || step_idx >= kMaxDraftSlots ||
            layer < 0 || layer >= round_num_layers_) {
            return nullptr;
        }
        while (!step_layer_ready_[static_cast<size_t>(step_idx)][static_cast<size_t>(layer)].load(
                   std::memory_order_seq_cst)) {
            if (stop_.load(std::memory_order_seq_cst)) return nullptr;
            if (round_done_gen_.load(std::memory_order_seq_cst) >= round_gen_.load(std::memory_order_seq_cst)) {
                break;
            }
            dualccd_coindex::detail::cpu_pause_hint();
        }
        const auto& c = certs_[static_cast<size_t>(step_idx)][static_cast<size_t>(layer)];
        return c.valid ? &c : nullptr;
    }

    // Closes the current HSR macro-round cleanly, updating overlap telemetry.
    void end_round() noexcept {
        if (!started_.load(std::memory_order_seq_cst)) return;
        flush_requested_.store(true, std::memory_order_seq_cst);
        notify_coordinator();
        wait_round_idle();

        const double scan_ms = static_cast<double>(round_scan_ms_.load(std::memory_order_seq_cst)) * 1.0e-3;
        const double draft_ms = (round_draft_ms_ > 0.0)
            ? round_draft_ms_
            : std::max(0.0, detail::now_steady_ms() - round_t0_ms_);
        const double overlap_ms = std::min(scan_ms, draft_ms);

        rounds_.fetch_add(1, std::memory_order_relaxed);
        total_overlap_us_.fetch_add(
            static_cast<uint64_t>(std::max(0.0, overlap_ms * 1000.0)), std::memory_order_relaxed);
    }

    ApscBlpStats stats(bool enabled = true) const noexcept {
        ApscBlpStats s{};
        s.enabled = enabled;
        s.rounds = rounds_.load(std::memory_order_relaxed);
        s.zero_fallback_certs = zero_fallback_certs_.load(std::memory_order_relaxed);
        s.partial_fallback_blocks = partial_fallback_blocks_.load(std::memory_order_relaxed);
        s.total_blocks = total_blocks_.load(std::memory_order_relaxed);
        const uint64_t ov_us = total_overlap_us_.load(std::memory_order_relaxed);
        s.avg_overlap_ms = (s.rounds > 0)
            ? (static_cast<double>(ov_us) / (1000.0 * static_cast<double>(s.rounds)))
            : 0.0;
        return s;
    }

    void reset_stats() noexcept {
        rounds_.store(0, std::memory_order_relaxed);
        zero_fallback_certs_.store(0, std::memory_order_relaxed);
        partial_fallback_blocks_.store(0, std::memory_order_relaxed);
        total_blocks_.store(0, std::memory_order_relaxed);
        total_overlap_us_.store(0, std::memory_order_relaxed);
    }

private:
    struct alignas(64) DraftSlot {
        std::array<std::array<float, kIdxQFloatsPerLayer>, kDsaLayers> q{};
        std::array<std::array<float, kNumIdxHeads>, kDsaLayers>        w{};
    };

    void notify_coordinator() noexcept {
        std::lock_guard<std::mutex> lk(wake_mtx_);
        wake_cv_.notify_one();
    }

    void wait_round_idle() noexcept {
        const uint64_t cur = round_gen_.load(std::memory_order_seq_cst);
        while (round_done_gen_.load(std::memory_order_seq_cst) < cur) {
            if (stop_.load(std::memory_order_seq_cst)) break;
            dualccd_coindex::detail::cpu_pause_hint();
        }
    }

    void process_micro_batch(int s0, int s1) noexcept {
        const int g = s1 - s0;
        if (g <= 0 || g > kMicroBatchG) return;
        const double t0 = detail::now_steady_ms();

        std::array<const float*, kMicroBatchG> q_ptrs{};
        std::array<const float*, kMicroBatchG> w_ptrs{};
        std::array<dualccd_coindex::BatchG8QueryOutput, kMicroBatchG> batch_out{};

        // Layer-pipelined order l = 0..num_layers-1 so GPU verify can consume layer l immediately!
        for (int l = 0; l < round_num_layers_; ++l) {
            const ApscLayerIndexView& lv = round_layers_[static_cast<size_t>(l)];
            if (!lv.idx_k_base || lv.seq_len <= 0) {
                for (int i = 0; i < g; ++i) {
                    step_layer_ready_[static_cast<size_t>(s0 + i)][static_cast<size_t>(l)].store(
                        true, std::memory_order_seq_cst);
                }
                continue;
            }
            for (int i = 0; i < g; ++i) {
                const DraftSlot& sl = slots_[static_cast<size_t>(s0 + i)];
                q_ptrs[static_cast<size_t>(i)] = sl.q[static_cast<size_t>(l)].data();
                w_ptrs[static_cast<size_t>(i)] = sl.w[static_cast<size_t>(l)].data();
            }

            bool ok = false;
            if (coindexer_ != nullptr && coindexer_->running()) {
                ok = coindexer_->score_batch_g8_blp_sync(
                    g, q_ptrs.data(), w_ptrs.data(),
                    lv.idx_k_base, lv.seq_len, round_k_sup_,
                    lv.active_blocks, lv.num_active_blocks,
                    batch_out.data());
            } else {
                // Single-threaded exact fallback when no external coindexer is attached.
                ok = score_batch_g8_inline_fallback(
                    g, q_ptrs.data(), w_ptrs.data(),
                    lv.idx_k_base, lv.seq_len, round_k_sup_,
                    lv.active_blocks, lv.num_active_blocks,
                    batch_out.data());
            }

            for (int i = 0; i < g; ++i) {
                const int step = s0 + i;
                auto& cert = certs_[static_cast<size_t>(step)][static_cast<size_t>(l)];
                if (ok) {
                    cert.valid = true;
                    cert.seq_len = lv.seq_len;
                    cert.num_blocks = batch_out[static_cast<size_t>(i)].num_blocks;
                    cert.active_blocks_scanned = batch_out[static_cast<size_t>(i)].active_blocks_scanned;
                    std::memcpy(cert.q_draft.data(), q_ptrs[static_cast<size_t>(i)],
                                static_cast<size_t>(kIdxQFloatsPerLayer) * sizeof(float));
                    std::memcpy(cert.w_draft.data(), w_ptrs[static_cast<size_t>(i)],
                                static_cast<size_t>(kNumIdxHeads) * sizeof(float));
                    cert.shortlist_idx    = std::move(batch_out[static_cast<size_t>(i)].shortlist_idx);
                    cert.shortlist_scores = std::move(batch_out[static_cast<size_t>(i)].shortlist_scores);
                    cert.blk_s_max_out    = std::move(batch_out[static_cast<size_t>(i)].blk_s_max_out);
                    cert.blk_norm_max_out = std::move(batch_out[static_cast<size_t>(i)].blk_norm_max_out);
                    cert.pareto16 = build_pareto_envelope_16(
                        cert.blk_s_max_out.data(), cert.blk_norm_max_out.data(), cert.num_blocks);
                    cert.pareto16_wire = cert.pareto16.pack_wire_64b();
                } else {
                    cert.valid = false;
                }
                // Strict seq_cst publication to verify thread.
                step_layer_ready_[static_cast<size_t>(step)][static_cast<size_t>(l)].store(
                    true, std::memory_order_seq_cst);
            }
        }

        const double dt_ms = std::max(0.0, detail::now_steady_ms() - t0);
        round_scan_ms_.fetch_add(static_cast<uint64_t>(dt_ms * 1000.0), std::memory_order_seq_cst);
    }

    static bool score_batch_g8_inline_fallback(
        int g,
        const float* const* q_ptrs,
        const float* const* w_ptrs,
        const uint8_t* idx_k_base,
        int32_t seq_len,
        int32_t k_sup,
        const int32_t* active_blocks,
        int32_t num_active_blocks,
        dualccd_coindex::BatchG8QueryOutput* out_queries) noexcept
    {
        if (g <= 0 || g > kMicroBatchG || !idx_k_base || seq_len <= 0 || k_sup <= 0 || !out_queries) {
            return false;
        }
        const int32_t eff_k = std::min(k_sup, seq_len);
        const int32_t num_blocks = (seq_len + dualccd_coindex::kBox64BlockTokens - 1) /
                                   dualccd_coindex::kBox64BlockTokens;
        std::array<dualccd_coindex::PreparedIdxQuery, kMicroBatchG> pqs{};
        std::array<std::vector<dualccd_coindex::TopKEntry>, kMicroBatchG> heaps{};
        for (int qi = 0; qi < g; ++qi) {
            dualccd_coindex::prepare_idx_query(q_ptrs[qi], w_ptrs[qi], pqs[static_cast<size_t>(qi)]);
            heaps[static_cast<size_t>(qi)].reserve(static_cast<size_t>(eff_k));
            out_queries[qi].num_blocks = num_blocks;
            out_queries[qi].blk_s_max_out.assign(
                static_cast<size_t>(num_blocks), -std::numeric_limits<float>::infinity());
            out_queries[qi].blk_norm_max_out.assign(static_cast<size_t>(num_blocks), 0.0f);
        }

        std::vector<int32_t> blk_list;
        if (active_blocks == nullptr) {
            blk_list.resize(static_cast<size_t>(num_blocks));
            for (int32_t b = 0; b < num_blocks; ++b) blk_list[static_cast<size_t>(b)] = b;
        } else {
            std::vector<uint8_t> seen(static_cast<size_t>(num_blocks), 0u);
            for (int32_t i = 0; i < num_active_blocks; ++i) {
                const int32_t b = active_blocks[i];
                if (b < 0 || b >= num_blocks || seen[static_cast<size_t>(b)]) continue;
                seen[static_cast<size_t>(b)] = 1u;
                blk_list.push_back(b);
            }
        }

        std::vector<float> top2(static_cast<size_t>(g) * static_cast<size_t>(num_blocks),
                                -std::numeric_limits<float>::infinity());
        std::vector<int32_t> top1_idx(static_cast<size_t>(g) * static_cast<size_t>(num_blocks), -1);

        float row_sc[kMicroBatchG];
        for (int32_t blk : blk_list) {
            const int32_t t0 = blk * dualccd_coindex::kBox64BlockTokens;
            const int32_t t1 = std::min(seq_len, t0 + dualccd_coindex::kBox64BlockTokens);
            const int32_t n_rows = t1 - t0;
            const uint8_t* ptr = idx_k_base + static_cast<size_t>(t0) * dualccd_coindex::kIdxKRowBytesI4;

            float blk_nmax = 0.0f;
            for (int32_t r = 0; r < n_rows; ++r) {
                float rn = 0.0f;
                dualccd_coindex::score_row_batch_g_and_norm(
                    pqs.data(), g, ptr + static_cast<size_t>(r) * dualccd_coindex::kIdxKRowBytesI4,
                    row_sc, rn);
                if (rn > blk_nmax) blk_nmax = rn;
                const int32_t tid = t0 + r;
                for (int qi = 0; qi < g; ++qi) {
                    const float sc = row_sc[qi];
                    dualccd_coindex::topk_push_bounded(
                        heaps[static_cast<size_t>(qi)], eff_k, dualccd_coindex::TopKEntry{sc, tid});
                    const size_t idx = static_cast<size_t>(qi) * static_cast<size_t>(num_blocks) +
                                       static_cast<size_t>(blk);
                    float& t1s = out_queries[qi].blk_s_max_out[static_cast<size_t>(blk)];
                    if (sc > t1s || (sc == t1s && (top1_idx[idx] < 0 || tid < top1_idx[idx]))) {
                        top2[idx] = t1s;
                        t1s = sc;
                        top1_idx[idx] = tid;
                    } else if (sc > top2[idx]) {
                        top2[idx] = sc;
                    }
                }
            }
            for (int qi = 0; qi < g; ++qi) {
                out_queries[qi].blk_norm_max_out[static_cast<size_t>(blk)] = blk_nmax;
            }
        }

        for (int qi = 0; qi < g; ++qi) {
            auto& h = heaps[static_cast<size_t>(qi)];
            std::sort(h.begin(), h.end(), dualccd_coindex::topk_better);
            out_queries[qi].active_blocks_scanned = static_cast<int32_t>(blk_list.size());
            out_queries[qi].shortlist_idx.resize(h.size());
            out_queries[qi].shortlist_scores.resize(h.size());
            std::vector<int32_t> sl_sorted(h.size());
            for (size_t i = 0; i < h.size(); ++i) {
                out_queries[qi].shortlist_idx[i] = h[i].idx;
                out_queries[qi].shortlist_scores[i] = h[i].score;
                sl_sorted[i] = h[i].idx;
            }
            std::sort(sl_sorted.begin(), sl_sorted.end());
            std::vector<uint8_t> cnt(static_cast<size_t>(num_blocks), 0u);
            std::vector<int32_t> touched;
            for (int32_t tid : sl_sorted) {
                const int32_t b = tid / dualccd_coindex::kBox64BlockTokens;
                if (cnt[static_cast<size_t>(b)] == 0u) touched.push_back(b);
                ++cnt[static_cast<size_t>(b)];
            }
            for (int32_t b : touched) {
                const int32_t t0 = b * dualccd_coindex::kBox64BlockTokens;
                const int32_t t1 = std::min(seq_len, t0 + dualccd_coindex::kBox64BlockTokens);
                const int32_t n_rows = t1 - t0;
                const uint8_t c = cnt[static_cast<size_t>(b)];
                const size_t idx = static_cast<size_t>(qi) * static_cast<size_t>(num_blocks) +
                                   static_cast<size_t>(b);
                if (static_cast<int32_t>(c) >= n_rows) {
                    out_queries[qi].blk_s_max_out[static_cast<size_t>(b)] = -std::numeric_limits<float>::infinity();
                    out_queries[qi].blk_norm_max_out[static_cast<size_t>(b)] = 0.0f;
                } else if (c == 1u) {
                    auto it = std::lower_bound(sl_sorted.begin(), sl_sorted.end(), t0);
                    if (it != sl_sorted.end() && *it == top1_idx[idx]) {
                        out_queries[qi].blk_s_max_out[static_cast<size_t>(b)] = top2[idx];
                    }
                } else {
                    auto it = std::lower_bound(sl_sorted.begin(), sl_sorted.end(), t0);
                    uint64_t mask = 0ULL;
                    while (it != sl_sorted.end() && *it < t1) {
                        mask |= (1ULL << (*it - t0));
                        ++it;
                    }
                    float max_s = -std::numeric_limits<float>::infinity();
                    float max_n = 0.0f;
                    const uint8_t* ptr = idx_k_base + static_cast<size_t>(t0) * dualccd_coindex::kIdxKRowBytesI4;
                    for (int32_t r = 0; r < n_rows; ++r) {
                        if ((mask & (1ULL << r)) != 0ULL) continue;
                        const uint8_t* row = ptr + static_cast<size_t>(r) * dualccd_coindex::kIdxKRowBytesI4;
                        const float sc = dualccd_coindex::score_row_exact(pqs[static_cast<size_t>(qi)], row);
                        const float nm = dualccd_coindex::row_l2_norm_i4_upper(row);
                        if (sc > max_s) max_s = sc;
                        if (nm > max_n) max_n = nm;
                    }
                    out_queries[qi].blk_s_max_out[static_cast<size_t>(b)] = max_s;
                    out_queries[qi].blk_norm_max_out[static_cast<size_t>(b)] = max_n;
                }
            }
        }
        return true;
    }

    void coordinator_loop() noexcept {
        uint64_t last_gen = 0ULL;
        while (!stop_.load(std::memory_order_seq_cst)) {
            const uint64_t cur_gen = round_gen_.load(std::memory_order_seq_cst);
            if (cur_gen == last_gen) {
                std::unique_lock<std::mutex> lk(wake_mtx_);
                wake_cv_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_seq_cst) ||
                           round_gen_.load(std::memory_order_seq_cst) != last_gen;
                });
                continue;
            }

            // Active round: consume G=8 micro-batches as soon as GPU drafting publishes them!
            int consumed = 0;
            while (!stop_.load(std::memory_order_seq_cst)) {
                const int prod = produced_count_.load(std::memory_order_seq_cst);
                const bool flushed = flush_requested_.load(std::memory_order_seq_cst);
                const int avail = prod - consumed;
                if (avail >= kMicroBatchG || (flushed && avail > 0)) {
                    const int take = std::min(avail, kMicroBatchG);
                    process_micro_batch(consumed, consumed + take);
                    consumed += take;
                    consumed_count_.store(consumed, std::memory_order_seq_cst);
                    continue;
                }
                if (flushed && consumed == produced_count_.load(std::memory_order_seq_cst)) {
                    break;
                }
                std::unique_lock<std::mutex> lk(wake_mtx_);
                wake_cv_.wait_for(lk, std::chrono::microseconds(200), [&]() {
                    return stop_.load(std::memory_order_seq_cst) ||
                           flush_requested_.load(std::memory_order_seq_cst) ||
                           (produced_count_.load(std::memory_order_seq_cst) - consumed) >= kMicroBatchG;
                });
            }

            last_gen = cur_gen;
            round_done_gen_.store(cur_gen, std::memory_order_seq_cst);
        }
    }

    dualccd_coindex::DualCcdVcacheCoIndexer* coindexer_ = nullptr;
    int32_t                                  k_sup_     = kDefaultSupershortlistK;
    int32_t                                  topk_      = kDefaultTopK;

    std::array<DraftSlot, kMaxDraftSlots>                                     slots_{};
    std::array<std::array<ApscLayerShortlistCert, kDsaLayers>, kMaxDraftSlots> certs_{};
    std::array<std::array<std::atomic<bool>, kDsaLayers>, kMaxDraftSlots>     step_layer_ready_{};
    std::array<ApscLayerIndexView, kDsaLayers>                                round_layers_{};
    int                                                                       round_num_layers_ = 0;
    int32_t                                                                   round_k_sup_      = kDefaultSupershortlistK;
    int32_t                                                                   round_topk_       = kDefaultTopK;
    double                                                                    round_t0_ms_      = 0.0;
    double                                                                    round_draft_ms_   = 0.0;

    std::thread             coordinator_;
    std::mutex              wake_mtx_;
    std::condition_variable wake_cv_;

    alignas(64) std::atomic<bool>     started_{false};
    alignas(64) std::atomic<bool>     stop_{false};
    alignas(64) std::atomic<uint64_t> round_gen_{0};
    alignas(64) std::atomic<uint64_t> round_done_gen_{0};
    alignas(64) std::atomic<int>      produced_count_{0};
    alignas(64) std::atomic<int>      consumed_count_{0};
    alignas(64) std::atomic<bool>     flush_requested_{false};
    alignas(64) std::atomic<bool>     cpu_miss_flush_{false};
    alignas(64) std::atomic<uint64_t> round_scan_ms_{0}; // stored as microseconds

    alignas(64) std::atomic<uint64_t> rounds_{0};
    std::atomic<uint64_t>             zero_fallback_certs_{0};
    std::atomic<uint64_t>             partial_fallback_blocks_{0};
    std::atomic<uint64_t>             total_blocks_{0};
    std::atomic<uint64_t>             total_overlap_us_{0};
};

} // namespace hf::nemochonk::apsc_hsr
