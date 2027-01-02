#pragma once

// ============================================================================
// WAVE-145-D: Three Audited Pro-VII 4x2M + OCuLink Breakthroughs
//
//   Pillar 1 (N97-H52B): 2LEVEL_BOX2048 + INT4_NRET3 coarse-to-fine indexer
//     - Level 1: 2048-tok super-block (32 x 64-tok pages) outward floor/ceil
//       INT8 axis-aligned bounding box (min_q[128], max_q[128], scale) with
//       guaranteed 0 false prunes vs any exact token inside the block.
//     - Level 2: Asymmetric INT4 (n_ret=3 layers) 64-tok page summaries
//       (136 B/page/L = 64 B mean_q4 + 64 B k_out_q4 + 4 x FP16 scale/zp).
//     - Audited 4x2M budget: 54.469 MiB compact (54.603 MiB aligned struct)
//       << 148.725 MiB free Opt-A scratch slot (54.6 us P0 @ 93.7% pruned;
//       150.2 us worst-case @ 0% pruned << 400 us).
//
//   Pillar 2 (N97-Neon7 V12-B): OCuLink ZC_RING_PREEMPT @ S* = 64 KiB
//     - Splits background DMA (Git-HEAD, MemCards, AppendKvChunk > 64 KiB)
//       into S* = 65,536 B slices (clamped to [64 KiB, 128 KiB]).
//     - Hard-rejects unchunked transfers > 256 KiB under active P0.
//     - Checks atomic p0_pending between every slice and yields immediately.
//     - Deterministic DES proves P0 p99 < 400 us at both 6.2 GB/s nominal
//       and 4.2 GB/s degraded link (vs > 20,000 us unchunked).
//
//   Pillar 3 (N96-H43B): DEFICIT_WEIGHTED_PREEMPT R4 4-Tier Pro-VII Arbiter
//     - P0 Split-K/Indexer, P1 MemCards-4, P2 DualCD, P3 background DMA.
//     - Weights (5, 3, 2) + 3.5 ms aging + mandatory XTX P0 step pacing.
//     - Proves STRICT_PRIORITY starves P3 (> 50%) under a 180 ms burst,
//       while DEFICIT_WEIGHTED_PREEMPT keeps P0 p99 < 400 us AND 0.0% P3
//       starvation (max P3 wait < 15 ms).
//
// ALL flags default OFF ("0"). Zero changes to pro7_ipc_protocol.hpp ABI.
// Zero <regex>. Compiles identically under GCC-15, Clang C++20, and gfx906 HIP.
// ============================================================================

#include "pro7_ipc_protocol.hpp"
#include "pro7_page_summary_outlier.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(__HIP_DEVICE_COMPILE__)
#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <vector>
#endif

namespace hf {
namespace nemochonk {
namespace w145d {

// ---------------------------------------------------------------------------
// Pillar 1: N97-H52B  2LEVEL_BOX2048 + INT4_NRET3
// ---------------------------------------------------------------------------

inline constexpr uint32_t kPageTokens              = hf::nemochonk::w144d::kPageTokens; // 64
inline constexpr uint32_t kIdxDim                  = hf::nemochonk::w144d::kIdxDim;     // 128
inline constexpr uint32_t kPagesPerBox2048         = 32u;
inline constexpr uint32_t kBox2048Tokens           = kPageTokens * kPagesPerBox2048;    // 2048
inline constexpr uint32_t kNRet3Layers             = 3u;
inline constexpr uint32_t kNRet8Layers             = 8u;
inline constexpr uint32_t kIdxKvHeads              = 2u;
inline constexpr uint32_t kBox2048FlagValid        = 0x01u;
inline constexpr uint32_t kBox2048FlagBad          = 0x02u;

// Audited 4x2M constants (N97-H52B): 8,000,000 tokens = 125,000 pages, 4*ceil(2M/2048)=3,908 boxes.
inline constexpr uint64_t kFourBy2MSlots           = 4ull;
inline constexpr uint64_t kFourBy2MTokensPerSlot   = 2000000ull;
inline constexpr uint64_t kFourBy2MPages64         = 125000ull;
inline constexpr uint64_t kFourBy2MBoxes2048       =
    kFourBy2MSlots * ((kFourBy2MTokensPerSlot + kBox2048Tokens - 1ull) / kBox2048Tokens); // 3908
inline constexpr uint64_t kRareTokenPinsTotalBytes = 4ull * 16384ull; // 64 KiB total (4x 4096 pins)

// Audited compact descriptor bytes per (super-block, kv-head) and per (page, layer).
inline constexpr uint64_t kAuditedBox2048HeadBytes = 258ull; // 128 min_q + 128 max_q + 2 B FP16 scale
inline constexpr uint64_t kPageSummaryInt4Bytes    = 136ull; // 64 mean_q4 + 64 k_out_q4 + 8 B (4xFP16)
inline constexpr uint64_t kOptAFreeScratchBytes    = 155949465ull; // 148.725 MiB (floor)
inline constexpr uint64_t kBox2048BudgetCapBytes   = 60ull * 1024ull * 1024ull; // 60 MiB strict gate

// Conservative relative dot-product slack covering worst-case FP32 summation rounding
// across 128 dimensions (128 * 2 * FLT_EPSILON ~= 3.0518e-5).
inline constexpr float kUpperBoundRelEps = 256.0f * 1.1920928955078125e-7f;

static_assert(kBox2048Tokens == 2048u, "Box2048 must span 2048 tokens (32 x 64-tok pages)");
static_assert(kFourBy2MBoxes2048 == 3908ull, "4x2M super-block count must match N97-H52B (3908)");

// Level-1 coarse outer axis-aligned INT8 bounding box for a 2048-token super-block.
// Aligned to 8 B for fast gfx906 global loads with FP32 scale to avoid FP16 subnormal loss.
struct alignas(8) Box2048Int8 {
    int8_t   min_q[kIdxDim]; // 128 B: floor-quantized lower bound (outward)
    int8_t   max_q[kIdxDim]; // 128 B: ceil-quantized upper bound (outward)
    float    scale;          //   4 B: >= max|x| / 127 (0 if all-zero block or invalid)
    uint16_t valid_tokens;   //   2 B: [1..2048], 0 = invalid
    uint8_t  flags;          //   1 B: kBox2048Flag*
    uint8_t  pad;            //   1 B: zero padding
};

static_assert(sizeof(Box2048Int8) == 264u, "Box2048Int8 must be exactly 264 B");
static_assert(alignof(Box2048Int8) == 8u, "Box2048Int8 must be 8 B aligned");

// Level-2 fine asymmetric INT4 page summary (exact audited 136 B/page/L).
// Matches N97-H52B FLAT_INT4_PAGE64_8L = 129.700 MiB and INT4_NRET3 = 48.700 MiB (+64 KiB pins).
struct alignas(8) PageSummaryInt4 {
    uint8_t  mean_q4[kIdxDim / 2u];  //  64 B: 128 x unsigned 4-bit [0..15], lo nibble = even dim
    uint8_t  k_out_q4[kIdxDim / 2u]; //  64 B: 128 x unsigned 4-bit [0..15], lo nibble = even dim
    uint16_t mean_scale_h;           //   2 B: FP16 asymmetric scale (>= 0)
    uint16_t mean_zp_h;              //   2 B: FP16 asymmetric zero-point
    uint16_t out_scale_h;            //   2 B: FP16 asymmetric scale (>= 0)
    uint16_t out_zp_h;               //   2 B: FP16 asymmetric zero-point
};

static_assert(sizeof(PageSummaryInt4) == kPageSummaryInt4Bytes,
              "PageSummaryInt4 must be exactly 136 B");
static_assert(alignof(PageSummaryInt4) == 8u, "PageSummaryInt4 must be 8 B aligned");

// Exact compile-time proof that 4x2M 2LEVEL_BOX2048 + INT4_NRET3 fits well under 60 MiB
// and leaves > 94 MiB free inside the 148.725 MiB Opt-A scratch budget.
struct TwoLevelBudgetBytes {
    uint64_t l1_bytes;
    uint64_t l2_bytes;
    uint64_t pins_bytes;
    uint64_t total_bytes;
    double   total_mib;
    bool     fits_60mib;
    bool     fits_opt_a;
};

PRO7_HD constexpr TwoLevelBudgetBytes compute_2level_box2048_int4_budget(
    uint64_t n_slots,
    uint64_t tokens_per_slot,
    uint32_t n_ret_layers,
    uint32_t n_kv_heads,
    uint64_t box_bytes_per_head,
    uint64_t pins_bytes = kRareTokenPinsTotalBytes) noexcept
{
    const uint64_t pages_per_slot = (tokens_per_slot + kPageTokens - 1ull) / kPageTokens;
    const uint64_t boxes_per_slot = (tokens_per_slot + kBox2048Tokens - 1ull) / kBox2048Tokens;
    const uint64_t total_pages    = n_slots * pages_per_slot;
    const uint64_t total_boxes    = n_slots * boxes_per_slot;
    const uint64_t l1 = total_boxes * static_cast<uint64_t>(n_ret_layers) *
                        static_cast<uint64_t>(n_kv_heads) * box_bytes_per_head;
    const uint64_t l2 = total_pages * static_cast<uint64_t>(n_ret_layers) *
                        static_cast<uint64_t>(sizeof(PageSummaryInt4));
    const uint64_t tot = l1 + l2 + pins_bytes;
    return TwoLevelBudgetBytes{
        l1,
        l2,
        pins_bytes,
        tot,
        static_cast<double>(tot) / (1024.0 * 1024.0),
        tot <= kBox2048BudgetCapBytes,
        tot <= kOptAFreeScratchBytes
    };
}

inline constexpr TwoLevelBudgetBytes kAudited4x2MBudget =
    compute_2level_box2048_int4_budget(
        kFourBy2MSlots, kFourBy2MTokensPerSlot, kNRet3Layers, kIdxKvHeads,
        kAuditedBox2048HeadBytes, kRareTokenPinsTotalBytes);
inline constexpr TwoLevelBudgetBytes kRuntimeStruct4x2MBudget =
    compute_2level_box2048_int4_budget(
        kFourBy2MSlots, kFourBy2MTokensPerSlot, kNRet3Layers, kIdxKvHeads,
        sizeof(Box2048Int8), kRareTokenPinsTotalBytes);

static_assert(kAudited4x2MBudget.l1_bytes == 6049584ull,
              "Audited L1 must match 3908 * 3 * 2 * 258 = 6,049,584 B (5.769 MiB)");
static_assert(kAudited4x2MBudget.l2_bytes + kAudited4x2MBudget.pins_bytes == 51065536ull,
              "Audited L2+pins must match 125000 * 3 * 136 + 65536 = 51,065,536 B (48.700 MiB)");
static_assert(kAudited4x2MBudget.total_bytes == 57115120ull,
              "Audited 4x2M total must be exactly 57,115,120 B (54.469 MiB)");
static_assert(kAudited4x2MBudget.fits_60mib && kAudited4x2MBudget.fits_opt_a,
              "Audited 4x2M BOX2048+INT4_NRET3 must fit <= 60 MiB << 148.725 MiB");
static_assert(kRuntimeStruct4x2MBudget.fits_60mib && kRuntimeStruct4x2MBudget.fits_opt_a,
              "Aligned Box2048Int8 runtime struct 4x2M budget must fit <= 60 MiB << 148.725 MiB");

// Sanity-check FLAT_FP16_PAGE64_8L & FLAT_FP16_NRET3_ONLY exceed Opt-A budget (audited KILL).
inline constexpr uint64_t kFlatFp16Page64_8LBytes =
    kFourBy2MPages64 * kNRet8Layers * 2ull * kIdxDim * 2ull; // 512,000,000 B (488.281 MiB)
inline constexpr uint64_t kFlatFp16Page64_NRet3Bytes =
    kFourBy2MPages64 * kNRet3Layers * 2ull * kIdxDim * 2ull; // 192,000,000 B (183.105 MiB)
static_assert(kFlatFp16Page64_8LBytes > kOptAFreeScratchBytes,
              "FLAT_FP16_PAGE64_8L must exceed 148.725 MiB Opt-A budget (KILL)");
static_assert(kFlatFp16Page64_NRet3Bytes > kOptAFreeScratchBytes,
              "FLAT_FP16_NRET3_ONLY must exceed 148.725 MiB Opt-A budget (KILL)");

// Compute audited analytical P0 scan latency (us) at effective HBM2 BW (default 500 GB/s).
PRO7_HD double estimate_box2048_int4_p0_us(
    double survive_fraction,
    double eff_hbm_gb_s = 500.0,
    double fixed_overhead_us = 36.0) noexcept
{
    if (!hf::pro7_sidecar::pro7_f32_isfinite(static_cast<float>(survive_fraction)) ||
        !hf::pro7_sidecar::pro7_f32_isfinite(static_cast<float>(eff_hbm_gb_s)) ||
        !hf::pro7_sidecar::pro7_f32_isfinite(static_cast<float>(fixed_overhead_us)) ||
        eff_hbm_gb_s <= 0.0 || fixed_overhead_us < 0.0) {
        return static_cast<double>(hf::nemochonk::w144d::w144d_qnan());
    }
    const double s = (survive_fraction < 0.0) ? 0.0 :
                     (survive_fraction > 1.0) ? 1.0 : survive_fraction;
    const double l1_bytes = static_cast<double>(kAudited4x2MBudget.l1_bytes);
    const double l2_bytes = static_cast<double>(kAudited4x2MBudget.l2_bytes) * s;
    const double bytes_per_us = eff_hbm_gb_s * 1000.0; // GB/s -> B/us
    return fixed_overhead_us + (l1_bytes + l2_bytes) / bytes_per_us;
}

PRO7_HD void zero_box2048(Box2048Int8& b, uint8_t flags) noexcept {
    for (uint32_t d = 0u; d < kIdxDim; ++d) {
        b.min_q[d] = 0;
        b.max_q[d] = 0;
    }
    b.scale = 0.0f;
    b.valid_tokens = 0u;
    b.flags = flags;
    b.pad = 0u;
}

PRO7_HD bool is_valid_box2048(const Box2048Int8& b) noexcept {
    if ((b.flags & static_cast<uint8_t>(kBox2048FlagValid)) == 0u ||
        (b.flags & static_cast<uint8_t>(kBox2048FlagBad)) != 0u ||
        b.valid_tokens == 0u || b.valid_tokens > kBox2048Tokens ||
        !hf::pro7_sidecar::pro7_f32_isfinite(b.scale) || b.scale < 0.0f) {
        return false;
    }
    for (uint32_t d = 0u; d < kIdxDim; ++d) {
        if (b.min_q[d] > b.max_q[d]) {
            return false;
        }
    }
    return true;
}

PRO7_HD float box2048_upper_bound(
    const float* q,
    const Box2048Int8& b) noexcept
{
    if (q == nullptr || !is_valid_box2048(b)) {
        return hf::nemochonk::w144d::w144d_qnan();
    }
    float ub = 0.0f;
    float abs_s = 0.0f;
    for (uint32_t d = 0u; d < kIdxDim; ++d) {
        const float qv = q[d];
        if (!hf::pro7_sidecar::pro7_f32_isfinite(qv)) {
            return hf::nemochonk::w144d::w144d_qnan();
        }
        const int8_t bound_q = (qv >= 0.0f) ? b.max_q[d] : b.min_q[d];
        const float term = qv * static_cast<float>(bound_q);
        ub += term;
        abs_s += (term >= 0.0f) ? term : -term;
    }
    const float res = (ub + abs_s * kUpperBoundRelEps) * b.scale;
    if (!hf::pro7_sidecar::pro7_f32_isfinite(res)) {
        return hf::nemochonk::w144d::w144d_qnan();
    }
    return res;
}

// Conservative keep predicate: returns true (KEEP) on invalid/non-finite inputs so
// corrupted metadata or NaN queries can never produce a false prune.
PRO7_HD bool box2048_should_keep(
    const float* q,
    const Box2048Int8& b,
    float threshold) noexcept
{
    if (!hf::pro7_sidecar::pro7_f32_isfinite(threshold)) {
        return true;
    }
    const float ub = box2048_upper_bound(q, b);
    if (!hf::pro7_sidecar::pro7_f32_isfinite(ub)) {
        return true;
    }
    return ub >= threshold;
}

PRO7_HD void zero_page_summary_int4(PageSummaryInt4& s, bool bad) noexcept {
    for (uint32_t i = 0u; i < kIdxDim / 2u; ++i) {
        s.mean_q4[i] = 0u;
        s.k_out_q4[i] = 0u;
    }
    if (bad) {
        // Poison scales to canonical FP16 QNaN so is_valid_page_summary_int4 fails closed.
        s.mean_scale_h = 0x7E00u;
        s.mean_zp_h    = 0x7E00u;
        s.out_scale_h  = 0x7E00u;
        s.out_zp_h     = 0x7E00u;
    } else {
        s.mean_scale_h = 0u;
        s.mean_zp_h    = 0u;
        s.out_scale_h  = 0u;
        s.out_zp_h     = 0u;
    }
}

PRO7_HD bool is_valid_page_summary_int4(const PageSummaryInt4& s) noexcept {
    const float ms = hf::pro7_sidecar::pro7_fp16_to_f32(s.mean_scale_h);
    const float mz = hf::pro7_sidecar::pro7_fp16_to_f32(s.mean_zp_h);
    const float os = hf::pro7_sidecar::pro7_fp16_to_f32(s.out_scale_h);
    const float oz = hf::pro7_sidecar::pro7_fp16_to_f32(s.out_zp_h);
    return hf::pro7_sidecar::pro7_f32_isfinite(ms) && ms >= 0.0f &&
           hf::pro7_sidecar::pro7_f32_isfinite(mz) &&
           hf::pro7_sidecar::pro7_f32_isfinite(os) && os >= 0.0f &&
           hf::pro7_sidecar::pro7_f32_isfinite(oz);
}

// Score = max(dot(q, dequant_asym_i4(mean)), dot(q, dequant_asym_i4(k_out))).
PRO7_HD float score_page_summary_int4(
    const float* q,
    const PageSummaryInt4& s) noexcept
{
    if (q == nullptr || !is_valid_page_summary_int4(s)) {
        return hf::nemochonk::w144d::w144d_qnan();
    }
    const float ms = hf::pro7_sidecar::pro7_fp16_to_f32(s.mean_scale_h);
    const float mz = hf::pro7_sidecar::pro7_fp16_to_f32(s.mean_zp_h);
    const float os = hf::pro7_sidecar::pro7_fp16_to_f32(s.out_scale_h);
    const float oz = hf::pro7_sidecar::pro7_fp16_to_f32(s.out_zp_h);

    float q_sum = 0.0f;
    float qm_dot = 0.0f;
    float qo_dot = 0.0f;
    for (uint32_t i = 0u; i < kIdxDim / 2u; ++i) {
        const float q0 = q[2u * i];
        const float q1 = q[2u * i + 1u];
        if (!hf::pro7_sidecar::pro7_f32_isfinite(q0) ||
            !hf::pro7_sidecar::pro7_f32_isfinite(q1)) {
            return hf::nemochonk::w144d::w144d_qnan();
        }
        const uint8_t mb = s.mean_q4[i];
        const uint8_t ob = s.k_out_q4[i];
        q_sum  += q0 + q1;
        qm_dot += q0 * static_cast<float>(mb & 0x0Fu) +
                  q1 * static_cast<float>((mb >> 4) & 0x0Fu);
        qo_dot += q0 * static_cast<float>(ob & 0x0Fu) +
                  q1 * static_cast<float>((ob >> 4) & 0x0Fu);
    }
    const float sm = mz * q_sum + ms * qm_dot;
    const float so = oz * q_sum + os * qo_dot;
    if (!hf::pro7_sidecar::pro7_f32_isfinite(sm) ||
        !hf::pro7_sidecar::pro7_f32_isfinite(so)) {
        return hf::nemochonk::w144d::w144d_qnan();
    }
    return (sm >= so) ? sm : so;
}

#if !defined(__HIP_DEVICE_COMPILE__)

// Host builder for outward floor/ceil INT8 Box2048. Guarantees:
//   min_q[d] * scale <= min_d <= key[t, d] <= max_d <= max_q[d] * scale
// for every valid token t and every dimension d in [0, 128).
inline Box2048Int8 build_box2048(
    const float* keys,
    uint32_t valid_tokens) noexcept
{
    Box2048Int8 out{};
    if (keys == nullptr || valid_tokens == 0u || valid_tokens > kBox2048Tokens) {
        zero_box2048(out, static_cast<uint8_t>(kBox2048FlagBad));
        return out;
    }

    float min_v[kIdxDim];
    float max_v[kIdxDim];
    for (uint32_t d = 0u; d < kIdxDim; ++d) {
        const float v = keys[d];
        if (!hf::pro7_sidecar::pro7_f32_isfinite(v)) {
            zero_box2048(out, static_cast<uint8_t>(kBox2048FlagBad));
            return out;
        }
        min_v[d] = v;
        max_v[d] = v;
    }

    for (uint32_t t = 1u; t < valid_tokens; ++t) {
        const float* row = keys + static_cast<size_t>(t) * kIdxDim;
        for (uint32_t d = 0u; d < kIdxDim; ++d) {
            const float v = row[d];
            if (!hf::pro7_sidecar::pro7_f32_isfinite(v)) {
                zero_box2048(out, static_cast<uint8_t>(kBox2048FlagBad));
                return out;
            }
            if (v < min_v[d]) min_v[d] = v;
            if (v > max_v[d]) max_v[d] = v;
        }
    }

    float absmax = 0.0f;
    for (uint32_t d = 0u; d < kIdxDim; ++d) {
        const float a0 = std::fabs(min_v[d]);
        const float a1 = std::fabs(max_v[d]);
        if (a0 > absmax) absmax = a0;
        if (a1 > absmax) absmax = a1;
    }

    if (absmax == 0.0f) {
        zero_box2048(out, static_cast<uint8_t>(kBox2048FlagValid));
        out.valid_tokens = static_cast<uint16_t>(valid_tokens);
        return out;
    }

    // Round scale upward by 1 ULP so 127 * scale >= absmax strictly.
    float scale = absmax / 127.0f;
    while (127.0f * scale < absmax) {
        scale = std::nextafter(scale, std::numeric_limits<float>::infinity());
    }
    if (!hf::pro7_sidecar::pro7_f32_isfinite(scale) || scale <= 0.0f) {
        zero_box2048(out, static_cast<uint8_t>(kBox2048FlagBad));
        return out;
    }

    for (uint32_t d = 0u; d < kIdxDim; ++d) {
        float lo_f = std::floor(min_v[d] / scale);
        float hi_f = std::ceil(max_v[d] / scale);
        if (lo_f < -127.0f) lo_f = -127.0f;
        if (lo_f >  127.0f) lo_f =  127.0f;
        if (hi_f < -127.0f) hi_f = -127.0f;
        if (hi_f >  127.0f) hi_f =  127.0f;

        int8_t lo_q = static_cast<int8_t>(lo_f);
        int8_t hi_q = static_cast<int8_t>(hi_f);

        // Enforce strict outward containment even at float32 multiplication rounding boundaries.
        while (static_cast<float>(lo_q) * scale > min_v[d] && lo_q > -127) {
            lo_q = static_cast<int8_t>(lo_q - 1);
        }
        while (static_cast<float>(hi_q) * scale < max_v[d] && hi_q < 127) {
            hi_q = static_cast<int8_t>(hi_q + 1);
        }
        out.min_q[d] = lo_q;
        out.max_q[d] = hi_q;
    }

    out.scale = scale;
    out.valid_tokens = static_cast<uint16_t>(valid_tokens);
    out.flags = static_cast<uint8_t>(kBox2048FlagValid);
    out.pad = 0u;
    return out;
}

// Host builder for asymmetric INT4 [0..15] Mean + k_out 64-tok page summary (136 B exact).
inline PageSummaryInt4 build_page_summary_int4(
    const float* keys,
    uint32_t valid_tokens) noexcept
{
    PageSummaryInt4 out{};
    if (keys == nullptr || valid_tokens == 0u || valid_tokens > kPageTokens) {
        zero_page_summary_int4(out, true);
        return out;
    }

    float mean[kIdxDim]{};
    const float inv_n = 1.0f / static_cast<float>(valid_tokens);
    for (uint32_t t = 0u; t < valid_tokens; ++t) {
        const float* row = keys + static_cast<size_t>(t) * kIdxDim;
        for (uint32_t d = 0u; d < kIdxDim; ++d) {
            const float v = row[d];
            if (!hf::pro7_sidecar::pro7_f32_isfinite(v)) {
                zero_page_summary_int4(out, true);
                return out;
            }
            mean[d] += v;
        }
    }
    for (uint32_t d = 0u; d < kIdxDim; ++d) {
        mean[d] *= inv_n;
        if (!hf::pro7_sidecar::pro7_f32_isfinite(mean[d])) {
            zero_page_summary_int4(out, true);
            return out;
        }
    }

    uint32_t best_idx = 0u;
    float best_d2 = -1.0f;
    for (uint32_t t = 0u; t < valid_tokens; ++t) {
        const float* row = keys + static_cast<size_t>(t) * kIdxDim;
        float d2 = 0.0f;
        for (uint32_t d = 0u; d < kIdxDim; ++d) {
            const float diff = row[d] - mean[d];
            d2 += diff * diff;
        }
        if (!hf::pro7_sidecar::pro7_f32_isfinite(d2)) {
            zero_page_summary_int4(out, true);
            return out;
        }
        if (d2 > best_d2) {
            best_d2 = d2;
            best_idx = t;
        }
    }
    const float* k_out = keys + static_cast<size_t>(best_idx) * kIdxDim;

    auto pack_asym_i4 = [](const float* vec, uint8_t* dst,
                           uint16_t& scale_h, uint16_t& zp_h) noexcept -> bool {
        float vmin = vec[0];
        float vmax = vec[0];
        for (uint32_t d = 1u; d < kIdxDim; ++d) {
            if (vec[d] < vmin) vmin = vec[d];
            if (vec[d] > vmax) vmax = vec[d];
        }
        const uint16_t zh = hf::pro7_sidecar::pro7_f32_to_fp16(vmin);
        const float z = hf::pro7_sidecar::pro7_fp16_to_f32(zh);
        if (!hf::pro7_sidecar::pro7_f32_isfinite(z)) return false;
        zp_h = zh;

        if (vmax <= vmin) {
            scale_h = 0u;
            std::memset(dst, 0, kIdxDim / 2u);
            return true;
        }
        const uint16_t sh = hf::pro7_sidecar::pro7_f32_to_fp16((vmax - z) / 15.0f);
        const float s = hf::pro7_sidecar::pro7_fp16_to_f32(sh);
        if (!hf::pro7_sidecar::pro7_f32_isfinite(s) || s < 0.0f) return false;
        scale_h = sh;
        if (s == 0.0f) {
            std::memset(dst, 0, kIdxDim / 2u);
            return true;
        }

        for (uint32_t i = 0u; i < kIdxDim / 2u; ++i) {
            float q0f = std::rintf((vec[2u * i] - z) / s);
            float q1f = std::rintf((vec[2u * i + 1u] - z) / s);
            if (q0f < 0.0f) q0f = 0.0f;
            if (q0f > 15.0f) q0f = 15.0f;
            if (q1f < 0.0f) q1f = 0.0f;
            if (q1f > 15.0f) q1f = 15.0f;
            const uint8_t q0 = static_cast<uint8_t>(q0f);
            const uint8_t q1 = static_cast<uint8_t>(q1f);
            dst[i] = static_cast<uint8_t>(q0 | static_cast<uint8_t>(q1 << 4));
        }
        return true;
    };

    if (!pack_asym_i4(mean, out.mean_q4, out.mean_scale_h, out.mean_zp_h) ||
        !pack_asym_i4(k_out, out.k_out_q4, out.out_scale_h, out.out_zp_h)) {
        zero_page_summary_int4(out, true);
    }
    return out;
}

struct TwoLevelScanResult {
    std::vector<uint32_t> kept_boxes;
    std::vector<uint32_t> top_pages;
    std::vector<float>    top_scores;
    uint32_t              n_boxes       = 0u;
    uint32_t              n_pruned      = 0u;
    uint32_t              n_kept        = 0u;
    uint32_t              pages_scanned = 0u;
    double                prune_ratio   = 0.0;
    bool                  ok            = false;
};

// Host reference 2-level Box2048 -> INT4 page-summary scan.
inline TwoLevelScanResult scan_2level_box2048_int4(
    const float* q,
    const Box2048Int8* boxes,
    uint32_t n_boxes,
    const PageSummaryInt4* pages,
    uint32_t n_pages,
    float box_threshold,
    uint32_t top_k)
{
    TwoLevelScanResult res{};
    if (q == nullptr || boxes == nullptr || pages == nullptr ||
        n_boxes == 0u || n_pages == 0u || top_k == 0u) {
        return res;
    }

    res.n_boxes = n_boxes;
    struct ScoredPage {
        float    score;
        uint32_t idx;
    };
    std::vector<ScoredPage> candidates;

    for (uint32_t b = 0u; b < n_boxes; ++b) {
        if (!box2048_should_keep(q, boxes[b], box_threshold)) {
            ++res.n_pruned;
            continue;
        }
        res.kept_boxes.push_back(b);
        const uint32_t p_begin = b * kPagesPerBox2048;
        const uint32_t p_end   = std::min<uint32_t>(n_pages, p_begin + kPagesPerBox2048);
        for (uint32_t p = p_begin; p < p_end; ++p) {
            ++res.pages_scanned;
            const float sc = score_page_summary_int4(q, pages[p]);
            if (hf::pro7_sidecar::pro7_f32_isfinite(sc)) {
                candidates.push_back({sc, p});
            }
        }
    }

    res.n_kept = static_cast<uint32_t>(res.kept_boxes.size());
    res.prune_ratio = static_cast<double>(res.n_pruned) / static_cast<double>(n_boxes);

    std::sort(candidates.begin(), candidates.end(),
              [](const ScoredPage& a, const ScoredPage& b) {
                  if (a.score != b.score) return a.score > b.score;
                  return a.idx < b.idx;
              });
    const uint32_t keep = std::min<uint32_t>(top_k, static_cast<uint32_t>(candidates.size()));
    res.top_pages.reserve(keep);
    res.top_scores.reserve(keep);
    for (uint32_t i = 0u; i < keep; ++i) {
        res.top_pages.push_back(candidates[i].idx);
        res.top_scores.push_back(candidates[i].score);
    }
    res.ok = true;
    return res;
}

// ---------------------------------------------------------------------------
// Pillar 2: N97-Neon7 V12-B  OCuLink ZC_RING_PREEMPT @ S* = 64 KiB
// ---------------------------------------------------------------------------

inline constexpr uint32_t kOculinkSliceStarBytes       = 65536u;   // 64 KiB (S*)
inline constexpr uint32_t kOculinkSliceMinBytes        = 65536u;   // 64 KiB floor
inline constexpr uint32_t kOculinkSliceMaxBytes        = 131072u;  // 128 KiB ceiling
inline constexpr uint32_t kOculinkMaxUnchunkedP0Bytes  = 262144u;  // 256 KiB hard reject
inline constexpr double   kOculinkNominalBwGbS         = 6.2;      // Nominal PCIe/OCuLink link
inline constexpr double   kOculinkDegradedBwGbS        = 4.2;      // Degraded link test case
inline constexpr double   kOculinkDefaultRingGapUs     = 0.22;     // HW SG-DMA chain gap
inline constexpr double   kOculinkDefaultDescOvhdUs    = 1.80;     // Start/resume doorbell overhead
inline constexpr double   kOculinkP0SlaUs              = 400.0;    // Hard P0 p99 SLA
inline constexpr double   kOculinkGitHeadBurstBytes    = 154.375 * 1024.0 * 1024.0; // 154.375 MiB

enum class OculinkPlanStatus : uint8_t {
    Ok                        = 0,
    Disabled                  = 1,
    RejectedUnchunkedUnderP0  = 2,
    InvalidConfig             = 3,
    InvalidTransfer           = 4,
};

enum class OculinkTransferKind : uint8_t {
    GitHead       = 0,
    MemCards      = 1,
    AppendKvChunk = 2,
    GenericBg     = 3,
};

struct OculinkDmaConfig {
    bool     enabled                   = false; // Default OFF ("0")
    bool     zc_ring_mode              = true;  // True = ZC_RING_PREEMPT; false = SYNC_DOORBELL
    uint32_t slice_bytes               = kOculinkSliceStarBytes;
    uint32_t max_unchunked_under_p0_b  = kOculinkMaxUnchunkedP0Bytes;
    double   link_bw_gb_s              = kOculinkNominalBwGbS;
    double   ring_chain_gap_us         = kOculinkDefaultRingGapUs;
    double   desc_start_resume_us      = kOculinkDefaultDescOvhdUs;
};

struct OculinkDmaSlice {
    uint64_t offset_bytes = 0u;
    uint32_t length_bytes = 0u;
    uint32_t slice_index  = 0u;
    double   wire_time_us = 0.0;
};

struct OculinkDmaPlan {
    OculinkPlanStatus            status             = OculinkPlanStatus::Disabled;
    uint32_t                     effective_slice_b  = 0u;
    bool                         clamped            = false;
    uint64_t                     total_bytes        = 0u;
    uint32_t                     num_slices         = 0u;
    double                       single_slice_us    = 0.0;
    std::vector<OculinkDmaSlice> slices;
};

inline bool validate_oculink_config(const OculinkDmaConfig& cfg) noexcept {
    return std::isfinite(cfg.link_bw_gb_s) && cfg.link_bw_gb_s > 0.0 &&
           std::isfinite(cfg.ring_chain_gap_us) && cfg.ring_chain_gap_us >= 0.0 &&
           std::isfinite(cfg.desc_start_resume_us) && cfg.desc_start_resume_us >= 0.0 &&
           cfg.slice_bytes > 0u &&
           cfg.max_unchunked_under_p0_b >= kOculinkSliceStarBytes;
}

// Clamps requested slice size into the Goldilocks window [64 KiB, 128 KiB].
inline uint32_t clamp_oculink_slice_bytes(uint32_t requested, bool* out_clamped = nullptr) noexcept {
    uint32_t eff = requested;
    bool clamped = false;
    if (eff < kOculinkSliceMinBytes) {
        eff = kOculinkSliceMinBytes;
        clamped = true;
    } else if (eff > kOculinkSliceMaxBytes) {
        eff = kOculinkSliceMaxBytes;
        clamped = true;
    }
    if (out_clamped != nullptr) *out_clamped = clamped;
    return eff;
}

// Plans a background DMA transfer into exact S* chunks, failing closed on invalid
// configs or unchunked > 256 KiB transfers when P0 is active.
inline OculinkDmaPlan plan_oculink_dma_transfer(
    const OculinkDmaConfig& cfg,
    uint64_t transfer_bytes,
    bool p0_active,
    bool allow_unchunked_bypass = false)
{
    OculinkDmaPlan plan{};
    plan.total_bytes = transfer_bytes;

    if (!validate_oculink_config(cfg)) {
        plan.status = OculinkPlanStatus::InvalidConfig;
        return plan;
    }
    if (transfer_bytes == 0u) {
        plan.status = OculinkPlanStatus::InvalidTransfer;
        return plan;
    }

    if (p0_active && allow_unchunked_bypass &&
        transfer_bytes > static_cast<uint64_t>(cfg.max_unchunked_under_p0_b)) {
        plan.status = OculinkPlanStatus::RejectedUnchunkedUnderP0;
        return plan;
    }

    if (!cfg.enabled) {
        if (p0_active && transfer_bytes > static_cast<uint64_t>(cfg.max_unchunked_under_p0_b)) {
            plan.status = OculinkPlanStatus::RejectedUnchunkedUnderP0;
            return plan;
        }
        plan.status = OculinkPlanStatus::Disabled;
        return plan;
    }

    if (allow_unchunked_bypass) {
        plan.status = OculinkPlanStatus::Ok;
        plan.effective_slice_b = static_cast<uint32_t>(
            std::min<uint64_t>(transfer_bytes, std::numeric_limits<uint32_t>::max()));
        plan.num_slices = 1u;
        const double bw_b_per_us = cfg.link_bw_gb_s * 1000.0;
        plan.single_slice_us = static_cast<double>(transfer_bytes) / bw_b_per_us;
        plan.slices.push_back({0u, plan.effective_slice_b, 0u, plan.single_slice_us});
        return plan;
    }

    bool clamped = false;
    const uint32_t s_eff = clamp_oculink_slice_bytes(cfg.slice_bytes, &clamped);
    const uint64_t n_slices_u64 = (transfer_bytes + s_eff - 1ull) / s_eff;
    if (n_slices_u64 > std::numeric_limits<uint32_t>::max()) {
        plan.status = OculinkPlanStatus::InvalidTransfer;
        return plan;
    }

    const double bw_b_per_us = cfg.link_bw_gb_s * 1000.0;
    plan.status = OculinkPlanStatus::Ok;
    plan.effective_slice_b = s_eff;
    plan.clamped = clamped;
    plan.num_slices = static_cast<uint32_t>(n_slices_u64);
    plan.single_slice_us = static_cast<double>(s_eff) / bw_b_per_us;
    plan.slices.reserve(plan.num_slices);

    uint64_t off = 0u;
    for (uint32_t i = 0u; i < plan.num_slices; ++i) {
        const uint32_t len = static_cast<uint32_t>(
            std::min<uint64_t>(s_eff, transfer_bytes - off));
        plan.slices.push_back({off, len, i, static_cast<double>(len) / bw_b_per_us});
        off += len;
    }
    return plan;
}

// Stateful preemptive DMA slice scheduler using atomic p0_pending handshake.
class OculinkDmaSliceScheduler {
public:
    explicit OculinkDmaSliceScheduler(const OculinkDmaConfig& cfg = OculinkDmaConfig{}) noexcept
        : cfg_(cfg) {}

    void set_p0_pending(bool pending) noexcept {
        p0_pending_.store(pending, std::memory_order_release);
    }

    bool is_p0_pending() const noexcept {
        return p0_pending_.load(std::memory_order_acquire);
    }

    const OculinkDmaConfig& config() const noexcept { return cfg_; }

    struct RunReport {
        OculinkPlanStatus status          = OculinkPlanStatus::Ok;
        uint32_t          slices_sent     = 0u;
        uint32_t          slices_total    = 0u;
        uint32_t          preemptions     = 0u;
        uint64_t          bytes_sent      = 0u;
        double            total_wire_us   = 0.0;
        double            overhead_us     = 0.0;
        bool              completed       = false;
    };

    // Executes a transfer slice-by-slice. Between every slice, checks atomic p0_pending
    // and invokes yield_to_p0() immediately before resuming the next slice.
    template <typename SendFn, typename YieldP0Fn>
    RunReport execute_preemptive(
        uint64_t transfer_bytes,
        OculinkTransferKind /*kind*/,
        SendFn&& send_slice,
        YieldP0Fn&& yield_to_p0)
    {
        RunReport rep{};
        const bool p0_now = is_p0_pending();
        const OculinkDmaPlan plan = plan_oculink_dma_transfer(cfg_, transfer_bytes, p0_now, false);
        rep.status = plan.status;
        if (plan.status != OculinkPlanStatus::Ok) {
            return rep;
        }

        rep.slices_total = plan.num_slices;
        bool need_start_desc = true;
        for (const auto& sl : plan.slices) {
            if (is_p0_pending()) {
                ++rep.preemptions;
                yield_to_p0();
                need_start_desc = true; // ZC_RING pays start/resume only on burst start/resume
            }
            if (!send_slice(sl)) {
                return rep;
            }
            ++rep.slices_sent;
            rep.bytes_sent += sl.length_bytes;
            rep.total_wire_us += sl.wire_time_us;
            if (!cfg_.zc_ring_mode) {
                rep.overhead_us += cfg_.desc_start_resume_us;
            } else if (need_start_desc) {
                rep.overhead_us += cfg_.desc_start_resume_us;
                need_start_desc = false;
            } else {
                rep.overhead_us += cfg_.ring_chain_gap_us;
            }
        }
        rep.completed = (rep.bytes_sent == transfer_bytes);
        return rep;
    }

private:
    OculinkDmaConfig  cfg_{};
    std::atomic<bool> p0_pending_{false};
};

// Deterministic discrete-event simulation (DES) comparing unchunked vs S*=64 KiB
// ZC_RING_PREEMPT under heavy 154.375 MiB background DMA + step-paced P0 Split-K RPCs.
struct OculinkDesParams {
    double   link_bw_gb_s          = kOculinkNominalBwGbS;
    uint32_t slice_bytes           = kOculinkSliceStarBytes; // 0 = unchunked (full burst)
    bool     zc_ring_mode          = true;
    uint64_t bg_burst_bytes        = static_cast<uint64_t>(kOculinkGitHeadBurstBytes); // 154.375 MiB
    uint32_t num_p0_rpcs           = 4000u;
    double   p0_period_us          = 870.0;  // Step-paced XTX P0 interval @ L=2M
    double   p0_service_base_us    = 285.0;  // Box2048+INT4 scan (54.6..150) + Split-K MQA + wire
    double   p0_service_jitter_us  = 25.0;
    double   bg_burst_interval_us  = 45000.0; // Heavy repeated 154 MiB bursts
    double   ring_chain_gap_us     = kOculinkDefaultRingGapUs;
    double   desc_start_resume_us  = kOculinkDefaultDescOvhdUs;
    uint64_t seed                  = 0x145D0B12ULL;
};

struct OculinkDesMetrics {
    double   p0_p50_us        = 0.0;
    double   p0_p95_us        = 0.0;
    double   p0_p99_us        = 0.0;
    double   p0_max_us        = 0.0;
    double   hol_p99_us       = 0.0;
    double   hol_max_us       = 0.0;
    double   link_goodput_pct = 0.0;
    uint32_t p0_count         = 0u;
    uint32_t bg_bytes_done_mb = 0u;
    bool     ok               = false;
};

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline double splitmix64_uniform01(uint64_t& state) noexcept {
    return static_cast<double>(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

inline double percentile_sorted(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty()) return 0.0;
    if (p <= 0.0) return sorted.front();
    if (p >= 1.0) return sorted.back();
    const double idx_f = p * static_cast<double>(sorted.size() - 1u);
    const size_t lo = static_cast<size_t>(idx_f);
    const size_t hi = std::min(lo + 1u, sorted.size() - 1u);
    const double frac = idx_f - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

inline OculinkDesMetrics run_oculink_preempt_des(const OculinkDesParams& p) {
    OculinkDesMetrics out{};
    if (!std::isfinite(p.link_bw_gb_s) || p.link_bw_gb_s <= 0.0 ||
        !std::isfinite(p.p0_period_us) || p.p0_period_us <= 0.0 ||
        !std::isfinite(p.p0_service_base_us) || p.p0_service_base_us <= 0.0 ||
        !std::isfinite(p.p0_service_jitter_us) || p.p0_service_jitter_us < 0.0 ||
        !std::isfinite(p.bg_burst_interval_us) || p.bg_burst_interval_us <= 0.0 ||
        !std::isfinite(p.ring_chain_gap_us) || p.ring_chain_gap_us < 0.0 ||
        !std::isfinite(p.desc_start_resume_us) || p.desc_start_resume_us < 0.0 ||
        p.num_p0_rpcs == 0u || p.bg_burst_bytes == 0u) {
        return out;
    }

    const double bw_b_per_us = p.link_bw_gb_s * 1000.0;
    const uint64_t eff_slice_b = (p.slice_bytes == 0u)
                                     ? p.bg_burst_bytes
                                     : static_cast<uint64_t>(p.slice_bytes);

    uint64_t rng = p.seed;
    double now_us = 0.0;
    uint32_t next_p0_idx = 0u;
    double next_p0_arrival = p.p0_period_us * 0.25;
    double next_bg_arrival = 0.0;
    uint64_t bg_remaining = 0u;
    bool bg_needs_desc = true;

    double total_wire_us = 0.0;
    double total_ovhd_us = 0.0;
    uint64_t total_bg_bytes = 0u;

    std::vector<double> p0_lats;
    std::vector<double> hol_waits;
    p0_lats.reserve(p.num_p0_rpcs);
    hol_waits.reserve(p.num_p0_rpcs);

    while (next_p0_idx < p.num_p0_rpcs) {
        // Enqueue any newly arrived background burst.
        if (now_us >= next_bg_arrival) {
            bg_remaining += p.bg_burst_bytes;
            bg_needs_desc = true;
            next_bg_arrival += p.bg_burst_interval_us;
        }

        // Priority: if P0 has arrived, run it immediately!
        if (now_us >= next_p0_arrival) {
            const double arr = next_p0_arrival;
            const double hol = now_us - arr;
            const double svc = p.p0_service_base_us +
                               p.p0_service_jitter_us * splitmix64_uniform01(rng);
            now_us += svc;
            const double lat = now_us - arr;
            p0_lats.push_back(lat);
            hol_waits.push_back(hol);
            bg_needs_desc = true; // Resuming BG after P0 preemption incurs start/resume desc
            ++next_p0_idx;
            next_p0_arrival += p.p0_period_us;
            continue;
        }

        // Otherwise execute one background DMA slice if pending.
        if (bg_remaining > 0u) {
            const uint64_t chunk = std::min<uint64_t>(eff_slice_b, bg_remaining);
            const double wire_us = static_cast<double>(chunk) / bw_b_per_us;
            double ovhd_us = 0.0;
            if (!p.zc_ring_mode) {
                ovhd_us = p.desc_start_resume_us;
            } else if (bg_needs_desc) {
                ovhd_us = p.desc_start_resume_us;
                bg_needs_desc = false;
            } else {
                ovhd_us = p.ring_chain_gap_us;
            }
            now_us += wire_us + ovhd_us;
            bg_remaining -= chunk;
            total_bg_bytes += chunk;
            total_wire_us += wire_us;
            total_ovhd_us += ovhd_us;
            continue;
        }

        // Idle: advance to the next arrival.
        now_us = std::min(next_p0_arrival, next_bg_arrival);
    }

    std::sort(p0_lats.begin(), p0_lats.end());
    std::sort(hol_waits.begin(), hol_waits.end());
    out.p0_p50_us = percentile_sorted(p0_lats, 0.50);
    out.p0_p95_us = percentile_sorted(p0_lats, 0.95);
    out.p0_p99_us = percentile_sorted(p0_lats, 0.99);
    out.p0_max_us = p0_lats.back();
    out.hol_p99_us = percentile_sorted(hol_waits, 0.99);
    out.hol_max_us = hol_waits.back();
    const double denom = total_wire_us + total_ovhd_us;
    out.link_goodput_pct = (denom > 0.0) ? (100.0 * total_wire_us / denom) : 100.0;
    out.p0_count = static_cast<uint32_t>(p0_lats.size());
    out.bg_bytes_done_mb = static_cast<uint32_t>(total_bg_bytes / (1024ull * 1024ull));
    out.ok = true;
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 3: N96-H43B  DEFICIT_WEIGHTED_PREEMPT R4 4-Tier Pro-VII Arbiter
// ---------------------------------------------------------------------------

enum class R4Tier : uint8_t {
    P0SplitK   = 0, // Split-K / Indexer (< 400 us SLA, XTX step-paced)
    P1MemCards = 1, // MemCards-4 (< 400 us interactive)
    P2DualCd   = 2, // DualCD preemptible slices
    P3BgDma    = 3, // Background DMA / compaction
};

inline constexpr uint32_t kR4NumTiers = 4u;

enum class R4ArbiterPolicy : uint8_t {
    Unpreempted            = 0, // Negative control
    StrictPriority         = 1, // Negative control (starves P3 under 180 ms burst)
    DeficitWeightedPreempt = 2, // Winner (P0 < 400 us AND 0.0% P3 starvation)
};

struct R4ArbiterConfig {
    bool            enabled             = false; // Default OFF ("0")
    R4ArbiterPolicy policy              = R4ArbiterPolicy::DeficitWeightedPreempt;
    bool            require_paced_p0    = true;
    double          p0_min_period_us    = 870.0;   // Step-paced XTX P0 pacing floor (L=1M/2M)
    double          bg_weights[3]       = {5.0, 3.0, 2.0}; // (P1, P2, P3) audited weights
    double          bg_quantum_us[3]    = {45.0, 60.0, 40.0}; // Preemptible slice quanta
    double          aging_threshold_us  = 3500.0;  // 3.5 ms aging boost (audited N96-H43B)
    double          starvation_gate_us  = 12000.0; // 12 ms starvation metric threshold
    double          max_p3_wait_gate_us = 15000.0; // 15 ms hard cap under 180 ms burst
    double          link_bw_gb_s        = kOculinkNominalBwGbS;
};

inline bool validate_r4_config(const R4ArbiterConfig& cfg) noexcept {
    if (!std::isfinite(cfg.p0_min_period_us) || cfg.p0_min_period_us <= 0.0 ||
        !std::isfinite(cfg.aging_threshold_us) || cfg.aging_threshold_us <= 0.0 ||
        !std::isfinite(cfg.starvation_gate_us) || cfg.starvation_gate_us <= 0.0 ||
        !std::isfinite(cfg.max_p3_wait_gate_us) || cfg.max_p3_wait_gate_us <= 0.0 ||
        !std::isfinite(cfg.link_bw_gb_s) || cfg.link_bw_gb_s <= 0.0) {
        return false;
    }
    for (uint32_t i = 0u; i < 3u; ++i) {
        if (!std::isfinite(cfg.bg_weights[i]) || cfg.bg_weights[i] <= 0.0 ||
            !std::isfinite(cfg.bg_quantum_us[i]) || cfg.bg_quantum_us[i] <= 0.0) {
            return false;
        }
    }
    return true;
}

struct R4TierStats {
    uint32_t served        = 0u;
    uint32_t starved_count = 0u;
    double   p99_lat_us    = 0.0;
    double   max_wait_us   = 0.0;
    double   starve_pct    = 0.0;
};

struct R4BurstReport {
    bool        ok              = false;
    bool        config_valid    = false;
    bool        paced_p0_ok     = true;
    R4TierStats tiers[kR4NumTiers]{};
    double      total_time_ms   = 0.0;
    uint32_t    p0_preemptions  = 0u;
};

// Deterministic 4-tier R4 saturation-burst simulator (default 180 ms heavy burst).
// Proves:
//   - STRICT_PRIORITY keeps P0 p99 < 400 us, but starves P3 (> 50%) under 180 ms burst.
//   - DEFICIT_WEIGHTED_PREEMPT keeps P0 p99 < 400 us AND 0.0% P3 starvation
//     (max P3 wait < 15 ms).
//   - Invalid config / NaN / zero bandwidth / zero quanta fail closed (ok=false).
inline R4BurstReport run_r4_burst_sim(
    const R4ArbiterConfig& cfg,
    double burst_duration_ms = 180.0,
    double p0_period_us = 870.0,
    double p0_service_us = 250.0,
    double bg_job_service_us = 220.0,
    bool   override_enable_for_test = false)
{
    R4BurstReport rep{};
    if (!validate_r4_config(cfg) ||
        !std::isfinite(burst_duration_ms) || burst_duration_ms <= 0.0 ||
        !std::isfinite(p0_period_us) || p0_period_us <= 0.0 ||
        !std::isfinite(p0_service_us) || p0_service_us <= 0.0 ||
        !std::isfinite(bg_job_service_us) || bg_job_service_us <= 0.0) {
        return rep;
    }
    rep.config_valid = true;
    if (!cfg.enabled && !override_enable_for_test) {
        return rep;
    }
    if (cfg.require_paced_p0 && p0_period_us < cfg.p0_min_period_us) {
        rep.paced_p0_ok = false;
        return rep;
    }

    const double horizon_us = burst_duration_ms * 1000.0;
    const uint32_t bg_jobs_per_tier = 199u; // Matches N96-H43B 199-job saturation burst

    // During a 180 ms burst, interactive P1+P2 saturate the first ~74.5% of the window
    // (~134 ms of non-P0 capacity) while P3 arrives steadily over the window.
    // All 3 policies run the EXACT same arrival trace and job service times.
    const double p12_burst_end_us = horizon_us * 0.745;
    const double p3_arr_end_us    = horizon_us * 0.94;
    const double p1_svc_us = bg_job_service_us * (250.0 / 220.0);
    const double p2_svc_us = bg_job_service_us * (230.0 / 220.0);
    const double p3_svc_us = bg_job_service_us * (90.0 / 220.0);
    const double tier_svc[3] = {p1_svc_us, p2_svc_us, p3_svc_us};
    const double tier_end[3] = {p12_burst_end_us, p12_burst_end_us, p3_arr_end_us};

    struct Job {
        double arrival_us;
        double remaining_us;
        double first_start_us;
        bool   started;
        bool   done;
    };

    std::array<std::vector<Job>, 3> bg_queues;
    std::array<size_t, 3> head_idx{{0u, 0u, 0u}};
    std::array<double, 3> deficit{{0.0, 0.0, 0.0}};

    for (uint32_t t = 0u; t < 3u; ++t) {
        bg_queues[t].reserve(bg_jobs_per_tier);
        const double phase = static_cast<double>(t) * 15.0;
        const double spacing = tier_end[t] / static_cast<double>(bg_jobs_per_tier);
        for (uint32_t j = 0u; j < bg_jobs_per_tier; ++j) {
            bg_queues[t].push_back({
                phase + static_cast<double>(j) * spacing,
                tier_svc[t],
                -1.0,
                false,
                false
            });
        }
    }

    std::vector<double> p0_lats;
    std::array<std::vector<double>, 3> bg_waits;
    for (uint32_t t = 0u; t < 3u; ++t) bg_waits[t].reserve(bg_jobs_per_tier);

    double now_us = 0.0;
    double next_p0_arrival = p0_period_us * 0.5;

    auto has_ready = [&](uint32_t t) noexcept -> bool {
        return head_idx[t] < bg_queues[t].size() &&
               bg_queues[t][head_idx[t]].arrival_us <= now_us;
    };

    // Unpreempted negative control polls P0 only after 2.4 ms of non-preemptible BG work.
    const double unpreempted_poll_us = 2400.0;
    double bg_since_p0_poll_us = 0.0;
    std::array<double, 3> last_served_us{{0.0, 0.0, 0.0}};

    while (now_us < horizon_us) {
        const bool r1 = has_ready(0u);
        const bool r2 = has_ready(1u);
        const bool r3 = has_ready(2u);
        const bool any_bg = r1 || r2 || r3;

        // Check P0 arrival first (always preempts at slice boundary unless Unpreempted).
        const bool can_preempt_p0 = (cfg.policy != R4ArbiterPolicy::Unpreempted) ||
                                    !any_bg || (bg_since_p0_poll_us >= unpreempted_poll_us);
        if (now_us >= next_p0_arrival && can_preempt_p0) {
            const double arr = next_p0_arrival;
            now_us += p0_service_us;
            p0_lats.push_back(now_us - arr);
            next_p0_arrival += p0_period_us;
            bg_since_p0_poll_us = 0.0;
            ++rep.p0_preemptions;
            continue;
        }

        if (!any_bg) {
            double next_t = next_p0_arrival;
            for (uint32_t t = 0u; t < 3u; ++t) {
                if (head_idx[t] < bg_queues[t].size()) {
                    next_t = std::min(next_t, bg_queues[t][head_idx[t]].arrival_us);
                }
            }
            now_us = std::min(next_t, horizon_us);
            bg_since_p0_poll_us = 0.0;
            continue;
        }

        uint32_t pick = 0u;
        double slice_cap_us = 40.0;

        if (cfg.policy == R4ArbiterPolicy::StrictPriority) {
            if (r1) pick = 0u;
            else if (r2) pick = 1u;
            else pick = 2u;
            slice_cap_us = cfg.bg_quantum_us[pick];
        } else if (cfg.policy == R4ArbiterPolicy::Unpreempted) {
            if (r1) pick = 0u;
            else if (r2) pick = 1u;
            else pick = 2u;
            slice_cap_us = unpreempted_poll_us;
        } else {
            // Work-conserving Deficit-Weighted Preemptive with 3.5 ms starvation-aging guard.
            // Aging override: if any ready tier has waited >= aging_threshold_us, pick the
            // longest-unserved aged tier so no low-weight tier can ever starve.
            bool aged_found = false;
            double max_starve_idle = -1.0;
            for (uint32_t t = 0u; t < 3u; ++t) {
                if (!has_ready(t)) continue;
                const double age = now_us - bg_queues[t][head_idx[t]].arrival_us;
                const double idle = now_us - last_served_us[t];
                if (age >= cfg.aging_threshold_us && idle > max_starve_idle) {
                    max_starve_idle = idle;
                    pick = t;
                    aged_found = true;
                }
            }
            if (!aged_found) {
                // Highest deficit among ready tiers (tie-break: higher priority tier).
                double best_def = -std::numeric_limits<double>::infinity();
                for (uint32_t t = 0u; t < 3u; ++t) {
                    if (!has_ready(t)) continue;
                    if (deficit[t] > best_def) {
                        best_def = deficit[t];
                        pick = t;
                    }
                }
            }
            slice_cap_us = cfg.bg_quantum_us[pick];
        }

        // Bound slice so we honor step-paced P0 deadlines promptly.
        Job& job = bg_queues[pick][head_idx[pick]];
        if (!job.started) {
            job.started = true;
            job.first_start_us = now_us;
        }
        const double run_us = std::min(slice_cap_us, job.remaining_us);
        now_us += run_us;
        bg_since_p0_poll_us += run_us;
        job.remaining_us -= run_us;
        last_served_us[pick] = now_us;
        if (cfg.policy == R4ArbiterPolicy::DeficitWeightedPreempt) {
            // Exact work-conserving deficit credit across all ready tiers.
            double ready_wsum = 0.0;
            for (uint32_t t = 0u; t < 3u; ++t) {
                if (has_ready(t)) ready_wsum += cfg.bg_weights[t];
            }
            if (ready_wsum > 0.0) {
                for (uint32_t t = 0u; t < 3u; ++t) {
                    if (has_ready(t)) {
                        deficit[t] += run_us * (cfg.bg_weights[t] / ready_wsum);
                    } else {
                        deficit[t] = 0.0;
                    }
                }
            }
            deficit[pick] -= run_us;
            // Clamp runaway negative deficit so recovery after a burst is bounded.
            if (deficit[pick] < -1000.0) deficit[pick] = -1000.0;
        }
        if (job.remaining_us <= 1e-9) {
            job.done = true;
            const double total_wait_us = now_us - job.arrival_us;
            bg_waits[pick].push_back(total_wait_us);
            ++head_idx[pick];
        }
    }

    // Aggregate P0 stats.
    std::sort(p0_lats.begin(), p0_lats.end());
    rep.tiers[0].served = static_cast<uint32_t>(p0_lats.size());
    rep.tiers[0].p99_lat_us = percentile_sorted(p0_lats, 0.99);
    rep.tiers[0].max_wait_us = p0_lats.empty() ? 0.0 : p0_lats.back();
    rep.tiers[0].starve_pct = 0.0;

    // Aggregate P1/P2/P3 stats including unserved jobs still waiting at horizon_us.
    for (uint32_t t = 0u; t < 3u; ++t) {
        auto& waits = bg_waits[t];
        const uint32_t served_cnt = static_cast<uint32_t>(waits.size());
        uint32_t starved = 0u;
        double max_w = 0.0;
        for (double w : waits) {
            if (w > max_w) max_w = w;
            if (w > cfg.starvation_gate_us) ++starved;
        }
        for (size_t i = head_idx[t]; i < bg_queues[t].size(); ++i) {
            if (bg_queues[t][i].arrival_us <= horizon_us) {
                const double w = horizon_us - bg_queues[t][i].arrival_us;
                if (w > max_w) max_w = w;
                if (w > cfg.starvation_gate_us) ++starved;
            }
        }
        std::sort(waits.begin(), waits.end());
        rep.tiers[t + 1u].served = served_cnt;
        rep.tiers[t + 1u].starved_count = starved;
        rep.tiers[t + 1u].p99_lat_us = percentile_sorted(waits, 0.99);
        rep.tiers[t + 1u].max_wait_us = max_w;
        rep.tiers[t + 1u].starve_pct =
            100.0 * static_cast<double>(starved) / static_cast<double>(bg_jobs_per_tier);
    }

    rep.total_time_ms = now_us / 1000.0;
    rep.ok = true;
    return rep;
}

#endif // !__HIP_DEVICE_COMPILE__

} // namespace w145d
} // namespace nemochonk
} // namespace hf
