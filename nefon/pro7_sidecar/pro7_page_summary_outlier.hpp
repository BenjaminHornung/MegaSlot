#pragma once

// ============================================================================
// WAVE-144-D: Pro-VII 4x1M Mean+Top1-Outlier Page-Summary Indexer,
//             Joint (H_q && delta_page >= tau_page) Retrieval Gate, and
//             K2V2 (group=64, 152 B payload / 160 B row stride) Cold Layout.
//
// Audited basis (0% GPU sims, [SIM] anchors):
//   - N92-H6A: Axis-aligned Box-Bound is KILL (9.27x Curse-of-Dim at d=128,
//     selects 87.9-100% of pages -> 106-110 tok/s). Mean-only is KILL (0%
//     needle recall on coherent & high-norm needles). Mean+k_out (64-tok pages,
//     d=128, k_out = argmax_{i in page} ||k_i - mean||_2) hits 100% recall on
//     coherent & high-norm needles at 155.9-156.8 tok/s (1.0x inflation).
//     Blindspot: unit-norm i.i.d. spherical needles (0-3.1% recall).
//   - N93-H15A: Joint gate fires c_hi=0.25 iff (H_q fires AND delta_page >=
//     tau_page=0.20). Kills 100% of isotropic/noise false fires (delta_page
//     ~0.018..0.026 < 0.20) while firing on coherent/high-norm needles
//     (delta_page ~0.669..1.133 >= 0.20).
//     Blindspot: CANNOT stop a coherent 1.25x decoy (delta_page p50=0.536 >=
//     0.20 -> decoyTop1=100%, decMaxW=0.6829, p50=70.0%).
//   - N91-Inv24C: K2V2 (D=256, group=64) packs 64 B K2 + 64 B V2 + 4x2 B Ks +
//     4x2 B Vs + 4x2 B Vzp = 152 B payload, aligned to 160 B row stride
//     (-37.5% vs K4V2 256 B; (160+72)/(256+72) = 0.7073 with 72 B indexer).
//
// ALL flags default OFF ("0"). Zero changes to pro7_ipc_protocol.hpp ABI.
// Zero <regex>. Compiles identically under GCC-15, Clang C++20, and gfx906 HIP.
// ============================================================================

#include "pro7_ipc_protocol.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(__HIP_DEVICE_COMPILE__)
#include <algorithm>
#include <limits>
#include <vector>
#endif

namespace hf {
namespace nemochonk {
namespace w144d {

// ---------------------------------------------------------------------------
// Pillar 1: N92-H6A Mean + Top-1 Outlier (k_out) 64-Token Page-Summary Indexer
// ---------------------------------------------------------------------------

inline constexpr uint32_t kPageTokens            = 64u;
inline constexpr uint32_t kIdxDim                = 128u;
inline constexpr uint32_t kPageSummaryBytes      = 272u; // 128 B mean_q + 128 B k_out_q + 16 B meta
inline constexpr uint8_t  kPageSummaryFlagValid  = 0x01u;
inline constexpr uint8_t  kPageSummaryFlagBad    = 0x02u; // non-finite / null / invalid input

static_assert(kPageTokens == hf::pro7_sidecar::kBoxBlockSize,
              "kPageTokens must match Pro-VII 64-token page/block size");
static_assert(kIdxDim == hf::pro7_sidecar::kIdxDim,
              "kIdxDim must match NoPE-DSA indexer dimension (128)");

// Compact INT8 descriptor: 256 B quantized vectors + 16 B metadata = 272 B/page/L.
// Per-token overhead: 272 / 64 = 4.25 B/tok/L (34.0 B/tok across 8 NoPE-DSA layers),
// strictly below FP16 Mean+k_out (512 B/page/L = 64.0 B/tok across 8 layers).
struct alignas(16) PageSummaryMeanOutlier {
    int8_t   mean_q[kIdxDim];          // 128 B: symmetric INT8 page mean
    int8_t   k_out_q[kIdxDim];         // 128 B: symmetric INT8 argmax_i ||k_i - mean||_2
    float    mean_scale;               //   4 B: max|mean| / 127 (0 if zero/invalid)
    float    k_out_scale;              //   4 B: max|k_out| / 127 (0 if zero/invalid)
    float    mean_norm;                //   4 B: ||mean||_2 (0 if zero/invalid)
    uint16_t outlier_offset_in_page;   //   2 B: token index in [0, valid_tokens)
    uint8_t  valid_tokens;             //   1 B: 1..64 (0 = invalid / fail-closed)
    uint8_t  flags;                    //   1 B: kPageSummaryFlag*
};

static_assert(sizeof(PageSummaryMeanOutlier) == kPageSummaryBytes,
              "PageSummaryMeanOutlier must be exactly 272 B");
static_assert(alignof(PageSummaryMeanOutlier) == 16u,
              "PageSummaryMeanOutlier must be 16 B aligned");
static_assert(sizeof(PageSummaryMeanOutlier) % kPageTokens != 0u ||
              (sizeof(PageSummaryMeanOutlier) / kPageTokens) < 8u,
              "INT8 PageSummaryMeanOutlier must stay below FP16 8 B/tok/L");
static_assert(sizeof(PageSummaryMeanOutlier) < 2u * kIdxDim * sizeof(uint16_t),
              "INT8 summary must be strictly smaller than FP16 Mean+k_out (512 B)");
static_assert((sizeof(PageSummaryMeanOutlier) * 8u) == (34u * kPageTokens),
              "8-layer byte-per-token budget must be exactly 34 B/tok (272*8/64)");

PRO7_HD float w144d_qnan() noexcept {
    return hf::pro7_sidecar::pro7_u32_to_f32(0x7FC00000u);
}

PRO7_HD int8_t w144d_quantize_sym_i8(float x, float inv_scale) noexcept {
    float v = x * inv_scale;
#if defined(__HIP_DEVICE_COMPILE__)
    v = rintf(v);
#else
    v = std::rintf(v);
#endif
    if (v > 127.0f) v = 127.0f;
    if (v < -127.0f) v = -127.0f;
    return static_cast<int8_t>(v);
}

PRO7_HD void zero_page_summary(PageSummaryMeanOutlier& s, uint8_t flags) noexcept {
    for (uint32_t d = 0; d < kIdxDim; ++d) {
        s.mean_q[d] = 0;
        s.k_out_q[d] = 0;
    }
    s.mean_scale = 0.0f;
    s.k_out_scale = 0.0f;
    s.mean_norm = 0.0f;
    s.outlier_offset_in_page = 0u;
    s.valid_tokens = 0u;
    s.flags = flags;
}

PRO7_HD bool is_valid_page_summary(const PageSummaryMeanOutlier& s) noexcept {
    return (s.flags & kPageSummaryFlagValid) != 0u &&
           (s.flags & kPageSummaryFlagBad) == 0u &&
           s.valid_tokens >= 1u &&
           s.valid_tokens <= kPageTokens &&
           s.outlier_offset_in_page < s.valid_tokens &&
           hf::pro7_sidecar::pro7_f32_isfinite(s.mean_scale) && s.mean_scale >= 0.0f &&
           hf::pro7_sidecar::pro7_f32_isfinite(s.k_out_scale) && s.k_out_scale >= 0.0f &&
           hf::pro7_sidecar::pro7_f32_isfinite(s.mean_norm) && s.mean_norm >= 0.0f;
}

// Score = max(dot(q, mean), dot(q, k_out)). Fails closed to NaN on invalid input.
PRO7_HD float score_page_summary(
    const float* q,
    const PageSummaryMeanOutlier& s) noexcept
{
    if (q == nullptr || !is_valid_page_summary(s)) {
        return w144d_qnan();
    }
    float dot_mean = 0.0f;
    float dot_out  = 0.0f;
    for (uint32_t d = 0; d < kIdxDim; ++d) {
        const float qv = q[d];
        if (!hf::pro7_sidecar::pro7_f32_isfinite(qv)) {
            return w144d_qnan();
        }
        dot_mean += qv * static_cast<float>(s.mean_q[d]);
        dot_out  += qv * static_cast<float>(s.k_out_q[d]);
    }
    const float sm = dot_mean * s.mean_scale;
    const float so = dot_out  * s.k_out_scale;
    if (!hf::pro7_sidecar::pro7_f32_isfinite(sm) ||
        !hf::pro7_sidecar::pro7_f32_isfinite(so)) {
        return w144d_qnan();
    }
    return (sm >= so) ? sm : so;
}

#if !defined(__HIP_DEVICE_COMPILE__)

// Host reference builder for partial or full pages (valid_tokens in [1, 64]).
// Fails closed (valid_tokens = 0, kPageSummaryFlagBad) on null, empty, oversized,
// or non-finite inputs.
inline PageSummaryMeanOutlier build_page_summary(
    const float* keys,
    uint32_t valid_tokens) noexcept
{
    PageSummaryMeanOutlier out{};
    if (keys == nullptr || valid_tokens == 0u || valid_tokens > kPageTokens) {
        zero_page_summary(out, kPageSummaryFlagBad);
        return out;
    }

    float mean[kIdxDim]{};
    const float inv_n = 1.0f / static_cast<float>(valid_tokens);
    for (uint32_t t = 0; t < valid_tokens; ++t) {
        const float* row = keys + static_cast<size_t>(t) * kIdxDim;
        for (uint32_t d = 0; d < kIdxDim; ++d) {
            const float v = row[d];
            if (!hf::pro7_sidecar::pro7_f32_isfinite(v)) {
                zero_page_summary(out, kPageSummaryFlagBad);
                return out;
            }
            mean[d] += v;
        }
    }

    float mean_absmax = 0.0f;
    float mean_norm2  = 0.0f;
    for (uint32_t d = 0; d < kIdxDim; ++d) {
        mean[d] *= inv_n;
        if (!hf::pro7_sidecar::pro7_f32_isfinite(mean[d])) {
            zero_page_summary(out, kPageSummaryFlagBad);
            return out;
        }
        const float a = std::fabs(mean[d]);
        if (a > mean_absmax) mean_absmax = a;
        mean_norm2 += mean[d] * mean[d];
    }

    uint32_t best_idx = 0u;
    float best_dist2  = -1.0f;
    for (uint32_t t = 0; t < valid_tokens; ++t) {
        const float* row = keys + static_cast<size_t>(t) * kIdxDim;
        float d2 = 0.0f;
        for (uint32_t d = 0; d < kIdxDim; ++d) {
            const float diff = row[d] - mean[d];
            d2 += diff * diff;
        }
        if (!hf::pro7_sidecar::pro7_f32_isfinite(d2)) {
            zero_page_summary(out, kPageSummaryFlagBad);
            return out;
        }
        if (d2 > best_dist2) {
            best_dist2 = d2;
            best_idx = t;
        }
    }

    const float* k_out = keys + static_cast<size_t>(best_idx) * kIdxDim;
    float out_absmax = 0.0f;
    for (uint32_t d = 0; d < kIdxDim; ++d) {
        const float a = std::fabs(k_out[d]);
        if (a > out_absmax) out_absmax = a;
    }

    const float m_scale = (mean_absmax > 0.0f) ? (mean_absmax / 127.0f) : 0.0f;
    const float m_inv   = (mean_absmax > 0.0f) ? (127.0f / mean_absmax) : 0.0f;
    const float o_scale = (out_absmax  > 0.0f) ? (out_absmax  / 127.0f) : 0.0f;
    const float o_inv   = (out_absmax  > 0.0f) ? (127.0f / out_absmax)  : 0.0f;

    for (uint32_t d = 0; d < kIdxDim; ++d) {
        out.mean_q[d]  = (m_inv > 0.0f) ? w144d_quantize_sym_i8(mean[d], m_inv) : static_cast<int8_t>(0);
        out.k_out_q[d] = (o_inv > 0.0f) ? w144d_quantize_sym_i8(k_out[d], o_inv) : static_cast<int8_t>(0);
    }
    out.mean_scale = m_scale;
    out.k_out_scale = o_scale;
    out.mean_norm = std::sqrt(mean_norm2);
    out.outlier_offset_in_page = static_cast<uint16_t>(best_idx);
    out.valid_tokens = static_cast<uint8_t>(valid_tokens);
    out.flags = kPageSummaryFlagValid;
    return out;
}

struct PageTopKResult {
    std::vector<uint32_t> indices;
    std::vector<float>    scores;
    float                 top1_score         = 0.0f;
    float                 kth_score          = 0.0f;
    float                 outside_top1_score = 0.0f;
    float                 median_score       = 0.0f;
    float                 delta_page         = 0.0f; // top1 - kth (or top1 - outside_top1 when top_k == 1)
    float                 delta_page_median  = 0.0f; // top1 - median
    float                 delta_page_outside = 0.0f; // top1 - top1_outside_topk
    uint32_t              valid_count        = 0u;
    uint32_t              rejected_count     = 0u;
    bool                  ok                 = false;
};

// Scores all summaries against q, selects top_k valid pages (descending score,
// deterministic lowest-index tie break), and computes exact margin delta_page.
inline PageTopKResult select_top_k_pages(
    const float* q,
    const PageSummaryMeanOutlier* summaries,
    uint32_t n_pages,
    uint32_t top_k)
{
    PageTopKResult res{};
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    res.top1_score = nan_v;
    res.kth_score = nan_v;
    res.outside_top1_score = nan_v;
    res.median_score = nan_v;
    res.delta_page = nan_v;
    res.delta_page_median = nan_v;
    res.delta_page_outside = nan_v;

    if (q == nullptr || summaries == nullptr || n_pages == 0u || top_k == 0u) {
        return res;
    }

    struct ScoredPage {
        float    score;
        uint32_t idx;
    };
    std::vector<ScoredPage> valid;
    valid.reserve(n_pages);

    for (uint32_t i = 0; i < n_pages; ++i) {
        const float sc = score_page_summary(q, summaries[i]);
        if (hf::pro7_sidecar::pro7_f32_isfinite(sc)) {
            valid.push_back({sc, i});
        } else {
            ++res.rejected_count;
        }
    }

    res.valid_count = static_cast<uint32_t>(valid.size());
    if (valid.empty()) {
        return res;
    }

    std::sort(valid.begin(), valid.end(), [](const ScoredPage& a, const ScoredPage& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.idx < b.idx;
    });

    const uint32_t keep = std::min<uint32_t>(top_k, res.valid_count);
    res.indices.reserve(keep);
    res.scores.reserve(keep);
    for (uint32_t i = 0; i < keep; ++i) {
        res.indices.push_back(valid[i].idx);
        res.scores.push_back(valid[i].score);
    }

    res.top1_score = valid[0].score;
    res.kth_score  = valid[keep - 1u].score;
    const size_t n = valid.size();
    if ((n & 1u) != 0u) {
        res.median_score = valid[n / 2u].score;
    } else {
        res.median_score = 0.5f * (valid[(n / 2u) - 1u].score + valid[n / 2u].score);
    }
    res.delta_page_median = res.top1_score - res.median_score;

    if (keep < res.valid_count) {
        res.outside_top1_score = valid[keep].score;
        res.delta_page_outside = res.top1_score - res.outside_top1_score;
    }

    if (keep == 1u && res.valid_count >= 2u) {
        res.delta_page = res.delta_page_outside;
    } else if (keep >= 2u) {
        res.delta_page = res.top1_score - res.kth_score;
    } else {
        // Single valid page: no comparison margin exists -> fail closed.
        res.delta_page = nan_v;
    }

    res.ok = true;
    return res;
}

#endif // !__HIP_DEVICE_COMPILE__

// ---------------------------------------------------------------------------
// Pillar 2: N93-H15A Joint Gate  fire c_hi=0.25 iff (H_q fires AND delta_page >= tau_page)
// ---------------------------------------------------------------------------
//
// WARNING (Audited N93-H15A blindspot):
//   delta_page >= tau_page eliminates 100% of isotropic/noise false fires
//   (delta_page ~0.018..0.026 < 0.20), but CANNOT suppress a coherent decoy
//   (e.g., 1.25x norm coherent distractor yields dRaw p50 = 0.536 >= 0.20 and
//   decMaxW = 0.6829, p50 = 70.0%). Any high-margin peak is sharpened by c_hi.

inline constexpr float    kJointGateDefaultTauPage = 0.20f;
inline constexpr float    kJointGateDefaultCHi     = 0.25f;
inline constexpr float    kJointGateDefaultCLo     = 0.0f;
inline constexpr uint32_t kJointGateMinRetLayers   = 1u;
inline constexpr uint32_t kJointGateMaxRetLayers   = 8u;
inline constexpr uint32_t kJointGateDefaultNRet    = 3u;

enum class JointGateReason : uint8_t {
    Disabled        = 0,
    FiredHigh       = 1,
    HqSilent        = 2,
    PageMarginBelow = 3,
    NonFiniteInput  = 4,
    InvalidConfig   = 5,
};

struct JointGateConfig {
    bool     enabled  = false;                    // Default OFF ("0")
    float    tau_page = kJointGateDefaultTauPage; // 0.20f
    float    c_hi     = kJointGateDefaultCHi;     // 0.25f
    float    c_lo     = kJointGateDefaultCLo;     // 0.0f
    float    tau_hq   = 0.0f;                     // Threshold when using score overload
    uint32_t n_ret    = kJointGateDefaultNRet;    // Retrieved NoPE-DSA layers in [1, 8]
};

struct JointGateDecision {
    float           c      = 0.0f;
    bool            fired  = false;
    JointGateReason reason = JointGateReason::Disabled;
};

PRO7_HD JointGateDecision evaluate_joint_retrieval_gate(
    bool hq_fired,
    float h_q,
    float delta_page,
    const JointGateConfig& cfg) noexcept
{
    JointGateDecision d{};
    if (!cfg.enabled) {
        d.c = 0.0f;
        d.fired = false;
        d.reason = JointGateReason::Disabled;
        return d;
    }

    if (cfg.n_ret < kJointGateMinRetLayers || cfg.n_ret > kJointGateMaxRetLayers ||
        !hf::pro7_sidecar::pro7_f32_isfinite(cfg.tau_page) || cfg.tau_page < 0.0f ||
        !hf::pro7_sidecar::pro7_f32_isfinite(cfg.c_hi) || cfg.c_hi < 0.0f ||
        !hf::pro7_sidecar::pro7_f32_isfinite(cfg.c_lo) || cfg.c_lo < 0.0f ||
        cfg.c_hi < cfg.c_lo ||
        !hf::pro7_sidecar::pro7_f32_isfinite(cfg.tau_hq)) {
        d.c = 0.0f;
        d.fired = false;
        d.reason = JointGateReason::InvalidConfig;
        return d;
    }

    if (!hf::pro7_sidecar::pro7_f32_isfinite(h_q) ||
        !hf::pro7_sidecar::pro7_f32_isfinite(delta_page)) {
        d.c = 0.0f;
        d.fired = false;
        d.reason = JointGateReason::NonFiniteInput;
        return d;
    }

    if (!hq_fired) {
        d.c = cfg.c_lo;
        d.fired = false;
        d.reason = JointGateReason::HqSilent;
        return d;
    }

    if (delta_page < cfg.tau_page) {
        d.c = cfg.c_lo;
        d.fired = false;
        d.reason = JointGateReason::PageMarginBelow;
        return d;
    }

    d.c = cfg.c_hi;
    d.fired = true;
    d.reason = JointGateReason::FiredHigh;
    return d;
}

PRO7_HD JointGateDecision evaluate_joint_retrieval_gate_score(
    float h_q,
    float delta_page,
    const JointGateConfig& cfg) noexcept
{
    const bool hq_fired = hf::pro7_sidecar::pro7_f32_isfinite(h_q) &&
                          hf::pro7_sidecar::pro7_f32_isfinite(cfg.tau_hq) &&
                          (h_q >= cfg.tau_hq);
    return evaluate_joint_retrieval_gate(hq_fired, h_q, delta_page, cfg);
}

// ---------------------------------------------------------------------------
// Pillar 3: N91-Inv24C K2V2 (D=256, group=64, 152 B payload / 160 B stride)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kK2V2HeadDim          = 256u;
inline constexpr uint32_t kK2V2GroupSize        = 64u;
inline constexpr uint32_t kK2V2NumGroups        = kK2V2HeadDim / kK2V2GroupSize; // 4
inline constexpr uint32_t kK2V2KBytes           = kK2V2HeadDim / 4u;             // 64
inline constexpr uint32_t kK2V2VBytes           = kK2V2HeadDim / 4u;             // 64
inline constexpr uint32_t kK2V2ScaleBytes       = 3u * kK2V2NumGroups * sizeof(uint16_t); // 24
inline constexpr uint32_t kK2V2PayloadBytes     = kK2V2KBytes + kK2V2VBytes + kK2V2ScaleBytes; // 152
inline constexpr uint32_t kK2V2RowBytes         = 160u;
inline constexpr uint32_t kK2V2PadBytes         = kK2V2RowBytes - kK2V2PayloadBytes; // 8
inline constexpr uint32_t kK4V2AlignedRowBytes  = 256u;
inline constexpr uint32_t kIdxI4RowBytesRef     = static_cast<uint32_t>(hf::pro7_sidecar::kIdxI4RowBytes); // 72

static_assert(kK2V2HeadDim == hf::pro7_sidecar::kHeadDim, "K2V2 head_dim must be 256");
static_assert(kK2V2PayloadBytes == 152u, "K2V2 group=64 payload must be 152 B");
static_assert(kK2V2RowBytes == 160u, "K2V2 aligned row stride must be 160 B");
static_assert(kK2V2RowBytes % 16u == 0u, "K2V2 row stride must be 16 B aligned");
static_assert(kK2V2RowBytes * 8u == kK4V2AlignedRowBytes * 5u,
              "160 B is exactly -37.5% vs K4V2 256 B (5/8 ratio)");
static_assert(kIdxI4RowBytesRef == 72u, "Pro-VII indexer row must remain 72 B");

// Returns aligned K2V2 byte stride for valid (head_dim, group_size), else 0 (fail-closed).
// Supports group=64 (D=256 -> 152 B payload, 160 B stride) and group=32 (D=256 -> 176 B).
PRO7_HD constexpr uint32_t k2v2_payload_bytes(uint32_t head_dim, uint32_t group_size) noexcept {
    if (head_dim == 0u || (group_size != 32u && group_size != 64u) ||
        (head_dim % group_size) != 0u) {
        return 0u;
    }
    const uint32_t n_groups = head_dim / group_size;
    const uint32_t k_bytes = (head_dim + 3u) / 4u;
    const uint32_t v_bytes = (head_dim + 3u) / 4u;
    const uint32_t meta_bytes = 3u * n_groups * static_cast<uint32_t>(sizeof(uint16_t));
    return k_bytes + v_bytes + meta_bytes;
}

PRO7_HD constexpr uint32_t k2v2_row_stride_bytes(uint32_t head_dim, uint32_t group_size) noexcept {
    const uint32_t raw = k2v2_payload_bytes(head_dim, group_size);
    if (raw == 0u) return 0u;
    return (raw + 15u) & ~15u;
}

static_assert(k2v2_payload_bytes(256u, 64u) == 152u, "group=64 payload 152 B");
static_assert(k2v2_row_stride_bytes(256u, 64u) == 160u, "group=64 stride 160 B");
static_assert(k2v2_payload_bytes(256u, 32u) == 176u, "group=32 payload 176 B");
static_assert(k2v2_row_stride_bytes(256u, 32u) == 176u, "group=32 stride 176 B");
static_assert(k2v2_row_stride_bytes(255u, 64u) == 0u, "odd D must fail closed");

PRO7_HD constexpr double k2v2_with_idx_ratio_vs_k4v2() noexcept {
    return static_cast<double>(kK2V2RowBytes + kIdxI4RowBytesRef) /
           static_cast<double>(kK4V2AlignedRowBytes + kIdxI4RowBytesRef);
}

PRO7_HD constexpr double k2v2_row_saving_fraction_vs_k4v2() noexcept {
    return static_cast<double>(kK4V2AlignedRowBytes - kK2V2RowBytes) /
           static_cast<double>(kK4V2AlignedRowBytes);
}

struct alignas(16) K2V2Row {
    uint8_t  k_q2[kK2V2KBytes];            //  64 B: 4 x 2-bit K per byte (LSB-first)
    uint8_t  v_q2[kK2V2VBytes];            //  64 B: 4 x 2-bit V per byte (LSB-first)
    uint16_t k_scale_fp16[kK2V2NumGroups]; //   8 B: 4 x FP16 symmetric K scale
    uint16_t v_scale_fp16[kK2V2NumGroups]; //   8 B: 4 x FP16 asymmetric V scale
    uint16_t v_zp_fp16[kK2V2NumGroups];    //   8 B: 4 x FP16 asymmetric V zero-point
    uint8_t  pad[kK2V2PadBytes];           //   8 B: zero padding to 160 B
};

static_assert(sizeof(K2V2Row) == kK2V2RowBytes, "K2V2Row must be exactly 160 B");
static_assert(alignof(K2V2Row) == 16u, "K2V2Row must be 16 B aligned");
static_assert(offsetof(K2V2Row, k_q2) == 0u, "K2 starts at 0");
static_assert(offsetof(K2V2Row, v_q2) == 64u, "V2 starts at 64");
static_assert(offsetof(K2V2Row, k_scale_fp16) == 128u, "Ks starts at 128");
static_assert(offsetof(K2V2Row, v_scale_fp16) == 136u, "Vs starts at 136");
static_assert(offsetof(K2V2Row, v_zp_fp16) == 144u, "Vzp starts at 144");
static_assert(offsetof(K2V2Row, pad) == 152u, "pad starts at 152");

#if !defined(__HIP_DEVICE_COMPILE__)

// Symmetric 2-bit K encoding: q in {0,1,2,3}, dequant = (q - 1.5f) * k_scale.
// Asymmetric 2-bit V encoding: q in {0,1,2,3}, dequant = v_zp + q * v_scale.
// Chooses the lower-MSE uniform grid candidate between RMS-optimal (0.9957 * sigma,
// achieves ~0.938 cosine on unit-norm Gaussian) and absmax range scaling.
// Fails closed (zeroes row, returns false) on null or non-finite inputs.
inline bool pack_k2v2_row(
    const float* k_in,
    const float* v_in,
    K2V2Row& out) noexcept
{
    std::memset(&out, 0, sizeof(out));
    if (k_in == nullptr || v_in == nullptr) {
        return false;
    }

    // Fail-closed finiteness check before any encoding.
    for (uint32_t i = 0; i < kK2V2HeadDim; ++i) {
        if (!hf::pro7_sidecar::pro7_f32_isfinite(k_in[i]) ||
            !hf::pro7_sidecar::pro7_f32_isfinite(v_in[i])) {
            return false;
        }
    }

    constexpr float kOpt2BitStepRatio = 0.9957f; // Optimal uniform 4-level step / sigma for N(0,1)

    auto clamp_q2 = [](float f) noexcept -> uint8_t {
        if (f <= 0.0f) return 0u;
        if (f >= 3.0f) return 3u;
        return static_cast<uint8_t>(f);
    };

    auto eval_k_mse = [&](const float* x, uint16_t scale_h) noexcept -> float {
        const float s = hf::pro7_sidecar::pro7_fp16_to_f32(scale_h);
        if (!hf::pro7_sidecar::pro7_f32_isfinite(s) || s < 0.0f) {
            return std::numeric_limits<float>::infinity();
        }
        float mse = 0.0f;
        for (uint32_t i = 0; i < kK2V2GroupSize; ++i) {
            const float xv = x[i];
            float xhat = 0.0f;
            if (s > 0.0f) {
                const uint8_t q = clamp_q2(std::floor((xv / s) + 2.0f));
                xhat = (static_cast<float>(q) - 1.5f) * s;
            }
            const float e = xv - xhat;
            mse += e * e;
        }
        return mse;
    };

    auto eval_v_mse = [&](const float* x, uint16_t scale_h, uint16_t zp_h) noexcept -> float {
        const float s = hf::pro7_sidecar::pro7_fp16_to_f32(scale_h);
        const float z = hf::pro7_sidecar::pro7_fp16_to_f32(zp_h);
        if (!hf::pro7_sidecar::pro7_f32_isfinite(s) || s < 0.0f ||
            !hf::pro7_sidecar::pro7_f32_isfinite(z)) {
            return std::numeric_limits<float>::infinity();
        }
        float mse = 0.0f;
        for (uint32_t i = 0; i < kK2V2GroupSize; ++i) {
            const float xv = x[i];
            float xhat = z;
            if (s > 0.0f) {
                const uint8_t q = clamp_q2(std::floor(((xv - z) / s) + 0.5f));
                xhat = z + static_cast<float>(q) * s;
            }
            const float e = xv - xhat;
            mse += e * e;
        }
        return mse;
    };

    for (uint32_t g = 0; g < kK2V2NumGroups; ++g) {
        const uint32_t base = g * kK2V2GroupSize;
        const float* kg = k_in + base;
        const float* vg = v_in + base;

        // ---- Symmetric 2-bit K ----
        float k_absmax = 0.0f;
        float k_sum2 = 0.0f;
        for (uint32_t i = 0; i < kK2V2GroupSize; ++i) {
            const float a = std::fabs(kg[i]);
            if (a > k_absmax) k_absmax = a;
            k_sum2 += kg[i] * kg[i];
        }
        if (k_absmax == 0.0f) {
            out.k_scale_fp16[g] = 0u;
        } else {
            const float k_rms = std::sqrt(k_sum2 / static_cast<float>(kK2V2GroupSize));
            const uint16_t s_rms_h = hf::pro7_sidecar::pro7_f32_to_fp16(kOpt2BitStepRatio * k_rms);
            const uint16_t s_max_h = hf::pro7_sidecar::pro7_f32_to_fp16(k_absmax / 1.5f);
            const float mse_rms = eval_k_mse(kg, s_rms_h);
            const float mse_max = eval_k_mse(kg, s_max_h);
            const uint16_t best_kh = (mse_rms <= mse_max) ? s_rms_h : s_max_h;
            const float best_ks = hf::pro7_sidecar::pro7_fp16_to_f32(best_kh);
            if (!hf::pro7_sidecar::pro7_f32_isfinite(best_ks) || best_ks <= 0.0f) {
                out.k_scale_fp16[g] = 0u;
            } else {
                out.k_scale_fp16[g] = best_kh;
                for (uint32_t i = 0; i < kK2V2GroupSize; ++i) {
                    const uint8_t q = clamp_q2(std::floor((kg[i] / best_ks) + 2.0f));
                    const uint32_t idx = base + i;
                    out.k_q2[idx >> 2] |= static_cast<uint8_t>(q << ((idx & 3u) * 2u));
                }
            }
        }

        // ---- Asymmetric 2-bit V ----
        float v_min = vg[0];
        float v_max = vg[0];
        float v_sum = 0.0f;
        for (uint32_t i = 0; i < kK2V2GroupSize; ++i) {
            if (vg[i] < v_min) v_min = vg[i];
            if (vg[i] > v_max) v_max = vg[i];
            v_sum += vg[i];
        }
        const float v_mean = v_sum / static_cast<float>(kK2V2GroupSize);
        if (v_max == v_min) {
            out.v_scale_fp16[g] = 0u;
            out.v_zp_fp16[g] = hf::pro7_sidecar::pro7_f32_to_fp16(v_min);
        } else {
            float v_var = 0.0f;
            for (uint32_t i = 0; i < kK2V2GroupSize; ++i) {
                const float d = vg[i] - v_mean;
                v_var += d * d;
            }
            const float v_std = std::sqrt(v_var / static_cast<float>(kK2V2GroupSize));
            const float s_rms_f = kOpt2BitStepRatio * v_std;
            const float z_rms_f = v_mean - 1.5f * s_rms_f;
            const float s_rng_f = (v_max - v_min) / 3.0f;
            const float z_rng_f = v_min;

            const uint16_t s_rms_h = hf::pro7_sidecar::pro7_f32_to_fp16(s_rms_f);
            const uint16_t z_rms_h = hf::pro7_sidecar::pro7_f32_to_fp16(z_rms_f);
            const uint16_t s_rng_h = hf::pro7_sidecar::pro7_f32_to_fp16(s_rng_f);
            const uint16_t z_rng_h = hf::pro7_sidecar::pro7_f32_to_fp16(z_rng_f);

            const float mse_rms = eval_v_mse(vg, s_rms_h, z_rms_h);
            const float mse_rng = eval_v_mse(vg, s_rng_h, z_rng_h);
            const uint16_t best_sh = (mse_rms <= mse_rng) ? s_rms_h : s_rng_h;
            const uint16_t best_zh = (mse_rms <= mse_rng) ? z_rms_h : z_rng_h;
            const float best_vs = hf::pro7_sidecar::pro7_fp16_to_f32(best_sh);
            const float best_vz = hf::pro7_sidecar::pro7_fp16_to_f32(best_zh);

            out.v_zp_fp16[g] = best_zh;
            if (!hf::pro7_sidecar::pro7_f32_isfinite(best_vs) || best_vs <= 0.0f ||
                !hf::pro7_sidecar::pro7_f32_isfinite(best_vz)) {
                out.v_scale_fp16[g] = 0u;
            } else {
                out.v_scale_fp16[g] = best_sh;
                for (uint32_t i = 0; i < kK2V2GroupSize; ++i) {
                    const uint8_t q = clamp_q2(std::floor(((vg[i] - best_vz) / best_vs) + 0.5f));
                    const uint32_t idx = base + i;
                    out.v_q2[idx >> 2] |= static_cast<uint8_t>(q << ((idx & 3u) * 2u));
                }
            }
        }
    }

    return true;
}

// Fail-closed unpack: returns false and zeroes outputs on null or non-finite/negative scales.
inline bool unpack_k2v2_row(
    const K2V2Row& row,
    float* k_out,
    float* v_out) noexcept
{
    if (k_out == nullptr || v_out == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < kK2V2HeadDim; ++i) {
        k_out[i] = 0.0f;
        v_out[i] = 0.0f;
    }

    for (uint32_t g = 0; g < kK2V2NumGroups; ++g) {
        const float ks = hf::pro7_sidecar::pro7_fp16_to_f32(row.k_scale_fp16[g]);
        const float vs = hf::pro7_sidecar::pro7_fp16_to_f32(row.v_scale_fp16[g]);
        const float vz = hf::pro7_sidecar::pro7_fp16_to_f32(row.v_zp_fp16[g]);
        if (!hf::pro7_sidecar::pro7_f32_isfinite(ks) || ks < 0.0f ||
            !hf::pro7_sidecar::pro7_f32_isfinite(vs) || vs < 0.0f ||
            !hf::pro7_sidecar::pro7_f32_isfinite(vz)) {
            // Re-zero everything so callers never observe partial garbage.
            for (uint32_t i = 0; i < kK2V2HeadDim; ++i) {
                k_out[i] = 0.0f;
                v_out[i] = 0.0f;
            }
            return false;
        }
    }

    for (uint32_t g = 0; g < kK2V2NumGroups; ++g) {
        const uint32_t base = g * kK2V2GroupSize;
        const float ks = hf::pro7_sidecar::pro7_fp16_to_f32(row.k_scale_fp16[g]);
        const float vs = hf::pro7_sidecar::pro7_fp16_to_f32(row.v_scale_fp16[g]);
        const float vz = hf::pro7_sidecar::pro7_fp16_to_f32(row.v_zp_fp16[g]);
        for (uint32_t i = 0; i < kK2V2GroupSize; ++i) {
            const uint32_t idx = base + i;
            const uint32_t shift = (idx & 3u) * 2u;
            const uint8_t kq = static_cast<uint8_t>((row.k_q2[idx >> 2] >> shift) & 0x3u);
            const uint8_t vq = static_cast<uint8_t>((row.v_q2[idx >> 2] >> shift) & 0x3u);
            k_out[idx] = (ks > 0.0f) ? ((static_cast<float>(kq) - 1.5f) * ks) : 0.0f;
            v_out[idx] = (vs > 0.0f) ? (vz + static_cast<float>(vq) * vs) : vz;
        }
    }
    return true;
}

#endif // !__HIP_DEVICE_COMPILE__

} // namespace w144d
} // namespace nemochonk
} // namespace hf
