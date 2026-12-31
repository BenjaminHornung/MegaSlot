#pragma once

// ============================================================================
// Wave-85 Track 6: Long-Context (200K-1M+) Spilled Prefill Box64 Screener
//   - Binary-compatible 1:1 with Wave-83 Track 3 Box64Meta8 (8 B) + packed
//     outward-rounded uint8_t minmax[128] (128 B) = 136 B/64-tok block.
//   - Zero merge conflict with W83-T3 (separate namespace & translation unit).
//   - Certified 0-FN upper bounds for all 4 signed head weights & all 5
//     EvalFormats (ExactF32, WmmaFp16, Bf16Fused, OpusK2Q12, OpusK2Q8).
//   - Adaptive bypass when < 15% of blocks/slabs are skippable (0% regression
//     on high-entropy / unprunable prompts).
//   - Pure single-level pointer & scalar kernel signatures (0 Arg::Opaque,
//     0 __device__ globals, 0 Memset/Memcpy inside kernels).
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <vector>
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define W85_BOX64_HAS_HIP 1
#else
#define W85_BOX64_HAS_HIP 0
#endif

#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
#define W85_BOX64_HD __host__ __device__ __forceinline__
#else
#define W85_BOX64_HD inline
#endif

#if !defined(W85_BOX64_STANDALONE_CPU_TEST)
#include "nemochonk_kernels.cuh"
#include "nemochonk_gsk_slab_plan.hpp"
#else
namespace hf {
namespace nemochonk {
#ifndef NEFON_DSA_SID_PRUNE_VIEW_DEFINED
struct DsaSidPruneView {
    const int32_t* d_active_blocks   = nullptr;
    const int32_t* d_active_count    = nullptr;
    int            max_active_blocks = 0;
    int            row_stride        = 0;
    int            sid_block_size    = 128;
    const float*   d_warm_tau        = nullptr;
    const uint32_t* d_slab_orig_base = nullptr;
    int            num_compact_slabs = 0;
    int            compact_active_rows = 0;
    bool           force_v2_inline   = false;
};
#endif
} // namespace nemochonk
} // namespace hf
#endif

namespace hf {
namespace nemochonk {
namespace w85_prefill_box64 {

#if W85_BOX64_HAS_HIP
using StreamHandle = hipStream_t;
#else
using StreamHandle = void*;
#endif

// ============================================================================
// Constants (exact match to W80/W83 ABI & 136 B/block Box64 layout)
// ============================================================================

inline constexpr int      kBlockSize            = 64;
inline constexpr int      kHeadDim              = 128;
inline constexpr int      kHeads                = 4;
inline constexpr int      kRowBytesI4           = 72;    // 64 B INT4 nibbles + 8 B 4xFP16 group scales
inline constexpr int      kTileQueries          = 64;    // B_q = 64 queries/tile
inline constexpr int      kSubQueries           = 16;    // 4 sub-tiles x 16 queries
inline constexpr int      kSlabRows             = 4096;  // Wave-77B CompactActiveSlabPlan slab size
inline constexpr int      kSlabShift            = 12;
inline constexpr uint32_t kSlabMask             = 4095u;
inline constexpr int      kChildrenPerSuper     = 64;    // 64 * 64 = 4096
inline constexpr int      kDefaultEmitBlockSize = 128;   // Matches OpusK2 V2_INLINE kV2iStripKeys = 128
inline constexpr int      kChunkBlocks          = 16384; // 1M tokens per pass (2 KiB bitmask in LDS)
inline constexpr int      kChunkBitWords        = kChunkBlocks / 32; // 512 uint32_t

inline constexpr uint32_t kPigeonSinkKeys       = 128u;
inline constexpr uint32_t kPigeonLocalKeys      = 1536u;
inline constexpr uint32_t kPigeonFarKeys        = 1408u;
inline constexpr uint32_t kPigeonHeadSpan       = kPigeonSinkKeys + kPigeonLocalKeys; // 1664
inline constexpr uint32_t kPigeonSampleK        = kPigeonHeadSpan + kPigeonFarKeys;   // 3072
// W108-F: Tighter 0-FN Mode-A (HBM) pigeonhole sample (8,192 distinct keys: 128 sink + 2,048 local
// + 6,016 far). Raises tau_k from 33rd pct (2048/3072) to 75th pct (2048/8192) on HBM (~0.64 us).
inline constexpr uint32_t kPigeonLocalKeysModeA = 2048u;
inline constexpr uint32_t kPigeonHeadSpanModeA  = kPigeonSinkKeys + kPigeonLocalKeysModeA; // 2176
inline constexpr uint32_t kPigeonFarKeysModeA   = 6016u;
inline constexpr uint32_t kPigeonSampleKModeA   = kPigeonHeadSpanModeA + kPigeonFarKeysModeA; // 8192
inline constexpr uint32_t kPigeonModeAMinSpan   = 16384u;
inline constexpr int      kHistBins             = 2048;

inline constexpr int kEvalExactF32    = 0;
inline constexpr int kEvalWmmaFp16    = 1;
inline constexpr int kEvalBf16Fused   = 2;
inline constexpr int kEvalUnsupported = 3;
inline constexpr int kEvalOpusK2Q12   = 4;
inline constexpr int kEvalOpusK2Q8    = 5;

inline constexpr float kMinNormalF32     = 1.17549435e-38f;
inline constexpr float kUnitRoundoffF32  = 5.96046448e-8f;
inline constexpr float kUnitRoundoffRtz  = 1.19209290e-7f;
inline constexpr float kGamma128Rtz      = (128.0f * kUnitRoundoffRtz) / (1.0f - 128.0f * kUnitRoundoffRtz);
inline constexpr float kMaxSafeF32Dot    = 1.0e35f;
inline constexpr float kMaxSafeF32Score  = 3.0e38f;
inline constexpr float kMaxWmmaFp16KNorm = 55000.0f;
inline constexpr float kRelGuardF32      = 1.6e-5f;
inline constexpr int   kRcpUlpBracket    = 8;

// Exact flag bits matching Wave-83 Track 3 Box64Meta8 binary layout 1:1.
inline constexpr uint16_t kBoxFlagVaultedInf = 0x8000u; // g_scale_flags[0] bit 15
inline constexpr uint16_t kBoxFlagMutable    = 0x8000u; // g_scale_flags[1] bit 15
inline constexpr uint16_t kBoxFlagSinkPin    = 0x8000u; // g_scale_flags[2] bit 15
inline constexpr uint16_t kBoxFlagBuilt      = 0x8000u; // g_scale_flags[3] bit 15
inline constexpr uint16_t kBoxScaleMask      = 0x7FFFu;

// Wave-85 Track 6 adaptive fallback threshold: bypass Box64 pruning if < 15% skippable.
inline constexpr int kMinSkipPct = 15;

struct alignas(8) Box64Meta8 {
    uint16_t g_scale_flags[4]; // bits[14:0] = non-negative FP16 group max scale; bit[15] = flags
};
static_assert(sizeof(Box64Meta8) == 8 && alignof(Box64Meta8) == 8, "Box64Meta8 must be 8 B");
static_assert(kSlabRows == kChildrenPerSuper * kBlockSize, "4096 = 64 * 64");

// ============================================================================
// Adaptive <15% Bypass Policy (Exact Integer Arithmetic)
// ============================================================================

inline constexpr bool w85_box64_should_keep_active(
    int64_t active_units,
    int64_t total_units,
    int min_skip_pct = kMinSkipPct) noexcept
{
    if (total_units <= 0 || active_units < 0 || active_units >= total_units) return false;
    if (min_skip_pct <= 0) return true;
    const int64_t skipped = total_units - active_units;
    return (skipped * 100LL) >= (total_units * static_cast<int64_t>(min_skip_pct));
}

inline constexpr bool w85_box64_mode_b_should_compact(
    uint32_t active_slabs,
    int num_slabs,
    uint64_t active_rows,
    int total_pos,
    int min_skip_pct = kMinSkipPct) noexcept
{
    if (num_slabs <= 0 || total_pos <= 0 || active_slabs == 0u || active_rows == 0ULL) return false;
    if (!w85_box64_should_keep_active(static_cast<int64_t>(active_slabs),
                                      static_cast<int64_t>(num_slabs),
                                      min_skip_pct)) {
        return false;
    }
    return active_rows < static_cast<uint64_t>(total_pos);
}

inline constexpr int w85_box64_next_probe_pos(int current_total_pos) noexcept {
    if (current_total_pos <= 0) return 32768;
    return (current_total_pos > (std::numeric_limits<int32_t>::max() / 2))
        ? std::numeric_limits<int32_t>::max()
        : (current_total_pos * 2);
}

// W108-F: Adaptive backoff for zero-skip regimes (e.g. WHT-128 high-entropy keys where
// axis-aligned Box64 yields exact 0.00% skip -> 4x backoff 32K->128K->512K->2M instead of
// repeatedly probing at 2x while keeping 2x when partial skip (0%, 15%) is observed).
inline constexpr int w85_box64_next_probe_pos_adaptive(
    int current_total_pos,
    int64_t active_units,
    int64_t total_units) noexcept
{
    const int p2 = w85_box64_next_probe_pos(current_total_pos);
    if (total_units > 0 && active_units >= total_units) {
        return w85_box64_next_probe_pos(p2);
    }
    return p2;
}

// W108-F: Non-blocking async probe slot (eliminates per-layer cudaStreamSynchronize stalls
// across Mode-A, Mode-B, and Key-Outer slab-mask paths).
struct Box64AsyncProbeSlot {
    bool     inflight       = false;
    uint64_t gen            = 0ULL;
    int      probe_pos      = 0;
    int      num_units      = 0;
    int64_t  total_possible = 0;
    uint32_t vslab_rows     = 4096u;
    bool     is_slab_probe  = false;
    bool     slab_confirmed = false;
};

enum class Box64AsyncPollOutcome : uint8_t {
    kNone = 0,
    kPending,
    kStaleDiscarded,
    kKeepActive,
    kBypassArmed,
};

struct Box64AsyncPollResult {
    Box64AsyncPollOutcome outcome        = Box64AsyncPollOutcome::kNone;
    int                   next_probe_pos = 0;
    int64_t               active_units   = 0;
    int64_t               total_units    = 0;
    double                skip_pct       = 0.0;
};

// Pure state-machine completion handler invoked strictly AFTER non-blocking event completion
// (cudaEventQuery == cudaSuccess). Updates bypass/probe horizons and slab confirmation state
// with zero blocking stream sync.
inline Box64AsyncPollResult w85_box64_complete_async_probe(
    Box64AsyncProbeSlot& slot,
    uint64_t cur_state_gen,
    int64_t active_units,
    int64_t total_units,
    int32_t& bypass_until_pos,
    int32_t& probe_done_pos,
    int min_skip_pct = kMinSkipPct) noexcept
{
    Box64AsyncPollResult res{};
    if (!slot.inflight) return res;
    const uint64_t rec_gen = slot.gen;
    const int rec_pos = slot.probe_pos;
    const bool was_slab = slot.is_slab_probe;
    slot.inflight = false;
    if (rec_gen != cur_state_gen) {
        res.outcome = Box64AsyncPollOutcome::kStaleDiscarded;
        return res;
    }
    const int64_t clamped_active =
        (total_units > 0) ? std::clamp<int64_t>(active_units, 0, total_units) : 0;
    res.active_units = clamped_active;
    res.total_units  = total_units;
    res.skip_pct = (total_units > 0)
        ? (100.0 * static_cast<double>(total_units - clamped_active) / static_cast<double>(total_units))
        : 0.0;
    if (w85_box64_should_keep_active(clamped_active, total_units, min_skip_pct)) {
        const int next_p = w85_box64_next_probe_pos(rec_pos);
        if (next_p > probe_done_pos) probe_done_pos = next_p;
        if (was_slab) slot.slab_confirmed = true;
        res.outcome = Box64AsyncPollOutcome::kKeepActive;
        res.next_probe_pos = next_p;
    } else {
        const int next_p = w85_box64_next_probe_pos_adaptive(rec_pos, clamped_active, total_units);
        if (next_p > probe_done_pos) probe_done_pos = next_p;
        if (next_p > bypass_until_pos) bypass_until_pos = next_p;
        if (was_slab) slot.slab_confirmed = false;
        res.outcome = Box64AsyncPollOutcome::kBypassArmed;
        res.next_probe_pos = next_p;
    }
    return res;
}

// ============================================================================
// Portable FP16 / IEEE-754 / Sortable-Float / Pigeonhole Helpers
// ============================================================================

W85_BOX64_HD uint32_t b64_f32_to_u32(float f) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

W85_BOX64_HD float b64_u32_to_f32(uint32_t u) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

W85_BOX64_HD bool b64_isfinite(float f) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return isfinite(f);
#else
    return std::isfinite(f);
#endif
}

W85_BOX64_HD float b64_fp16_bits_to_f32(uint16_t h) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
#else
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return b64_u32_to_f32(out);
#endif
}

W85_BOX64_HD uint16_t b64_f32_to_fp16_bits(float f) noexcept {
    const uint32_t x = b64_f32_to_u32(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x7F800000u) {
        if (absx > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (absx > 0x477FE000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (absx < 0x33000000u) return static_cast<uint16_t>(sign);
    const int32_t exp = static_cast<int32_t>((absx >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = absx & 0x007FFFFFu;
    if (exp <= 0) {
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t half_lsb = 1u << (shift - 1);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        uint32_t hmant = mant >> shift;
        if (rem > half_lsb || (rem == half_lsb && (hmant & 1u))) ++hmant;
        return static_cast<uint16_t>(sign | hmant);
    }
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t hmant = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0u;
            const int32_t e2 = exp + 1;
            if (e2 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e2) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hmant);
}

W85_BOX64_HD uint16_t b64_f32_to_fp16_ceil_bits(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (isnan(x)) return 0x7C00u;
#else
    if (std::isnan(x)) return 0x7C00u;
#endif
    if (x == 0.0f) return 0x0000u;
    if (x > 65504.0f) return 0x7C00u;
    if (x < -65504.0f) return (x == -INFINITY) ? 0xFC00u : 0xFBFFu;
    uint16_t h = b64_f32_to_fp16_bits(x);
    const float f = b64_fp16_bits_to_f32(h);
    if (f < x) {
        if ((h & 0x8000u) == 0u) h = static_cast<uint16_t>(h + 1u);
        else h = (h == 0x8000u) ? 0x0000u : static_cast<uint16_t>(h - 1u);
    }
    if (h == 0x8000u) h = 0x0000u;
    return h;
}

W85_BOX64_HD uint32_t b64_f32_to_sortable_u32(float f) noexcept {
    uint32_t u = b64_f32_to_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

W85_BOX64_HD float b64_hist_bin_lower_bound_f32(int bin) noexcept {
    if (bin <= 3 || bin >= 2044) return -3.402823466e+38f;
    const uint32_t s = static_cast<uint32_t>(bin) << 21;
    const uint32_t u = (s & 0x80000000u) ? (s ^ 0x80000000u) : (~s);
    const float v = b64_u32_to_f32(u);
    return b64_isfinite(v) ? v : -3.402823466e+38f;
}

W85_BOX64_HD float b64_step_f32_ulps(float x, int steps) noexcept {
    if (!b64_isfinite(x) || steps == 0) return x;
    uint32_t u = b64_f32_to_u32(x);
    const bool neg = (u & 0x80000000u) != 0u;
    const int n = (steps >= 0) ? steps : -steps;
    const bool up = (steps > 0);
    for (int i = 0; i < n; ++i) {
        if ((u & 0x7FFFFFFFu) == 0u) {
            u = up ? 1u : 0x80000001u;
        } else if (up != neg) {
            ++u;
            if ((u & 0x7FFFFFFFu) == 0x7F800000u) break;
        } else {
            --u;
        }
    }
    return b64_u32_to_f32(u);
}

W85_BOX64_HD uint32_t b64_pigeonhole_offset(uint32_t i, uint32_t span, uint32_t s_cnt) noexcept {
    if (span <= s_cnt) return i;
    if (s_cnt != kPigeonSampleK) {
        return static_cast<uint32_t>(
            (static_cast<uint64_t>(i) * static_cast<uint64_t>(span)) / static_cast<uint64_t>(s_cnt));
    }
    if (i < kPigeonSinkKeys) return i;
    if (i < kPigeonHeadSpan) return span - kPigeonLocalKeys + (i - kPigeonSinkKeys);
    const uint32_t far_sz = span - kPigeonHeadSpan;
    const uint32_t j = i - kPigeonHeadSpan;
    return kPigeonSinkKeys + static_cast<uint32_t>(
        (static_cast<uint64_t>(j) * static_cast<uint64_t>(far_sz)) / static_cast<uint64_t>(kPigeonFarKeys));
}

W85_BOX64_HD uint32_t b64_pigeonhole_sample_count(uint32_t span, int seed_mode) noexcept {
    if (seed_mode == 0 && span >= kPigeonModeAMinSpan) {
        return (span <= kPigeonSampleKModeA) ? span : kPigeonSampleKModeA;
    }
    return (span <= kPigeonSampleK) ? span : kPigeonSampleK;
}

W85_BOX64_HD uint32_t b64_pigeonhole_offset_mode_a(uint32_t i, uint32_t span, uint32_t s_cnt) noexcept {
    if (span <= s_cnt) return i;
    if (s_cnt == kPigeonSampleKModeA && span > kPigeonHeadSpanModeA) {
        if (i < kPigeonSinkKeys) return i;
        if (i < kPigeonHeadSpanModeA) return span - kPigeonLocalKeysModeA + (i - kPigeonSinkKeys);
        const uint32_t far_sz = span - kPigeonHeadSpanModeA;
        const uint32_t j = i - kPigeonHeadSpanModeA;
        return kPigeonSinkKeys + static_cast<uint32_t>(
            (static_cast<uint64_t>(j) * static_cast<uint64_t>(far_sz)) /
            static_cast<uint64_t>(kPigeonFarKeysModeA));
    }
    return b64_pigeonhole_offset(i, span, s_cnt);
}

W85_BOX64_HD bool b64_is_valid_full(const Box64Meta8& m) noexcept {
    if ((m.g_scale_flags[3] & kBoxFlagBuilt) == 0u) return false;
    if ((m.g_scale_flags[0] & kBoxFlagVaultedInf) != 0u) return false;
    if ((m.g_scale_flags[1] & kBoxFlagMutable) != 0u) return false;
    return true;
}

W85_BOX64_HD bool b64_pack_outward_nibbles(
    float x_min, float x_max, float mg, uint8_t& out_packed) noexcept
{
    if (!b64_isfinite(x_min) || !b64_isfinite(x_max) || !b64_isfinite(mg) ||
        mg < 0.0f || x_min > x_max) {
        out_packed = 0xF0u;
        return false;
    }
    if (mg == 0.0f) {
        if (x_min != 0.0f || x_max != 0.0f) {
            out_packed = 0xF0u;
            return false;
        }
        out_packed = static_cast<uint8_t>(7u | (7u << 4));
        return true;
    }
    const float inv_mg = 1.0f / mg;
    if (!b64_isfinite(inv_mg)) {
        out_packed = 0xF0u;
        return false;
    }
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    int lo = static_cast<int>(floorf(x_min * inv_mg + 7.5f));
    int hi = static_cast<int>(ceilf(x_max * inv_mg + 7.5f));
#else
    int lo = static_cast<int>(std::floor(x_min * inv_mg + 7.5f));
    int hi = static_cast<int>(std::ceil(x_max * inv_mg + 7.5f));
#endif
    if (lo < 0) lo = 0;
    if (lo > 15) lo = 15;
    if (hi < 0) hi = 0;
    if (hi > 15) hi = 15;
    while (lo > 0 && (static_cast<float>(lo) - 7.5f) * mg > x_min) --lo;
    while (hi < 15 && (static_cast<float>(hi) - 7.5f) * mg < x_max) ++hi;
    if ((static_cast<float>(lo) - 7.5f) * mg > x_min ||
        (static_cast<float>(hi) - 7.5f) * mg < x_max || lo > hi) {
        out_packed = 0xF0u;
        return false;
    }
    out_packed = static_cast<uint8_t>((lo & 0xFu) | ((hi & 0xFu) << 4));
    return true;
}

// ============================================================================
// Eval Error Spec & Prepared Query (exact parity with W80/W83)
// ============================================================================

struct W85EvalErrorSpec {
    bool    supported   = false;
    bool    fp16_q      = false;
    int32_t k2_qmax     = 0;
    float   k_rel_err   = 0.0f;
    float   k_abs_err   = 0.0f;
    float   max_k_norm  = 3.402823466e+38f;
    float   out_rel_err = 0.0f;
    float   out_abs_err = 0.0f;
};

W85_BOX64_HD W85EvalErrorSpec w85_make_eval_error_spec(int eval_format) noexcept {
    W85EvalErrorSpec s;
    switch (eval_format) {
        case kEvalExactF32:
            s.supported = true;
            return s;
        case kEvalWmmaFp16:
            s.supported  = true;
            s.fp16_q     = true;
            s.k_rel_err  = 1.0f / 2048.0f;
            s.k_abs_err  = 1.0f / 8388608.0f;
            s.max_k_norm = kMaxWmmaFp16KNorm;
            return s;
        case kEvalBf16Fused:
            s.supported   = true;
            s.fp16_q      = true;
            s.k_rel_err   = 1.0f / 2048.0f;
            s.k_abs_err   = 1.0f / 8388608.0f;
            s.max_k_norm  = kMaxWmmaFp16KNorm;
            s.out_rel_err = 1.0f / 256.0f;
            s.out_abs_err = kMinNormalF32;
            return s;
        case kEvalOpusK2Q12:
            s.supported = true;
            s.k2_qmax   = 2047;
            return s;
        case kEvalOpusK2Q8:
            s.supported = true;
            s.k2_qmax   = 127;
            return s;
        default:
            return s;
    }
}

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)

struct W85PreparedQuery {
    float    q_eval[kHeads * kHeadDim]{};
    float    w_eval[kHeads]{};
    float    q_norm[kHeads]{};
    float    q_l1[kHeads]{};
    float    q_unc_l2[kHeads]{};
    float    q_unc_l1[kHeads]{};
    float    awqn_sum   = 0.0f;
    bool     all_finite = false;
};

inline void w85_box64_build_block_cpu(
    const uint8_t* idx_k_i4,
    int total_tokens,
    int blk_idx,
    uint8_t* out_minmax_128,
    Box64Meta8& out_meta) noexcept
{
    constexpr int B = kBlockSize;
    constexpr int D = kHeadDim;
    const int tok_lo = blk_idx * B;
    const int tok_hi = std::min(tok_lo + B, total_tokens);
    const int valid_cnt = (tok_hi > tok_lo) ? (tok_hi - tok_lo) : 0;
    const uint16_t sfl = (blk_idx == 0) ? kBoxFlagSinkPin : 0u;
    if (valid_cnt < B) {
        std::memset(out_minmax_128, 0xF0, D);
        out_meta = Box64Meta8{{0u, kBoxFlagMutable, sfl, 0u}};
        return;
    }

    float lo[D], hi[D];
    float gm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr float kFmax = std::numeric_limits<float>::max();
    for (int d = 0; d < D; ++d) { lo[d] = kFmax; hi[d] = -kFmax; }
    bool bad = false;

    for (int j = tok_lo; j < tok_hi; ++j) {
        const uint8_t* kr = idx_k_i4 + static_cast<size_t>(j) * static_cast<size_t>(kRowBytesI4);
        float g_sc[4];
        for (int g = 0; g < 4; ++g) {
            uint16_t hs = 0u;
            std::memcpy(&hs, kr + 64 + g * 2, sizeof(uint16_t));
            g_sc[g] = b64_fp16_bits_to_f32(hs);
            if (!std::isfinite(g_sc[g]) || g_sc[g] < 0.0f || g_sc[g] > 65504.0f) {
                bad = true;
            } else {
                gm[g] = std::max(gm[g], g_sc[g]);
            }
        }
        if (bad) break;
        for (int d = 0; d < D; ++d) {
            const uint8_t byte = kr[d >> 1];
            const uint32_t nib = (d & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
            const float kv = (static_cast<float>(nib) - 7.5f) * g_sc[d >> 5];
            lo[d] = std::min(lo[d], kv);
            hi[d] = std::max(hi[d], kv);
        }
    }

    uint16_t mg_bits[4] = {0u, 0u, 0u, 0u};
    float mg_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!bad) {
        for (int g = 0; g < 4; ++g) {
            const uint16_t hb = b64_f32_to_fp16_ceil_bits(gm[g]);
            const float mf = b64_fp16_bits_to_f32(hb);
            if (!std::isfinite(mf) || mf < 0.0f || (hb & 0x8000u) != 0u) {
                bad = true;
                break;
            }
            mg_bits[g] = hb;
            mg_f[g] = mf;
        }
    }

    if (!bad) {
        for (int d = 0; d < D; ++d) {
            uint8_t pk = 0xF0u;
            if (!b64_pack_outward_nibbles(lo[d], hi[d], mg_f[d >> 5], pk)) {
                bad = true;
            }
            out_minmax_128[d] = pk;
        }
    }
    if (bad) std::memset(out_minmax_128, 0xF0, D);
    out_meta = Box64Meta8{{
        static_cast<uint16_t>(mg_bits[0] | (bad ? kBoxFlagVaultedInf : 0u)),
        mg_bits[1],
        static_cast<uint16_t>(mg_bits[2] | sfl),
        static_cast<uint16_t>(mg_bits[3] | kBoxFlagBuilt)
    }};
}

inline void w85_prepare_query_cpu(
    const float* q_in,
    const float* w_in,
    int eval_format,
    W85PreparedQuery& out) noexcept
{
    const W85EvalErrorSpec spec = w85_make_eval_error_spec(eval_format);
    bool ok = spec.supported;
    out.awqn_sum = 0.0f;

    float q_unc[kHeads * kHeadDim]{};
    for (int h = 0; h < kHeads; ++h) {
        const float* qh = q_in + h * kHeadDim;
        const float wh = w_in[h];
        if (!std::isfinite(wh)) ok = false;

        if (spec.fp16_q) {
            float am = 0.0f;
            for (int d = 0; d < kHeadDim; ++d) {
                const float v = qh[d];
                if (!std::isfinite(v)) { ok = false; am = std::numeric_limits<float>::infinity(); break; }
                am = std::max(am, std::fabs(v));
            }
            const bool scaled = std::isfinite(am) && (am > 1e-6f);
            const float q_sc = scaled ? (am * (1.0f / 16.0f)) : 1.0f;
            const float inv_q = (q_sc > 0.0f && std::isfinite(q_sc)) ? (1.0f / q_sc) : 1.0f;
            out.w_eval[h] = wh * q_sc;
            if (!std::isfinite(inv_q) || !std::isfinite(out.w_eval[h])) ok = false;
            for (int d = 0; d < kHeadDim; ++d) {
                const float x_mid = qh[d] * inv_q;
                const float v16 = b64_fp16_bits_to_f32(b64_f32_to_fp16_bits(x_mid));
                out.q_eval[h * kHeadDim + d] = v16;
                if (!std::isfinite(x_mid) || !std::isfinite(v16)) { ok = false; continue; }
                if (scaled) {
                    const float v_lo = b64_fp16_bits_to_f32(b64_f32_to_fp16_bits(b64_step_f32_ulps(x_mid, -kRcpUlpBracket)));
                    const float v_hi = b64_fp16_bits_to_f32(b64_f32_to_fp16_bits(b64_step_f32_ulps(x_mid,  kRcpUlpBracket)));
                    if (!std::isfinite(v_lo) || !std::isfinite(v_hi)) ok = false;
                    else q_unc[h * kHeadDim + d] = std::max(std::fabs(v_hi - v16), std::fabs(v16 - v_lo));
                }
            }
        } else if (spec.k2_qmax > 0) {
            out.w_eval[h] = wh;
            const float qmax_f = static_cast<float>(spec.k2_qmax);
            const float inv_qmax = 1.0f / qmax_f;
            auto quant_k2 = [&](float s) noexcept -> int32_t {
                const float r = std::nearbyint(s);
                if (r >= qmax_f) return spec.k2_qmax;
                if (r <= -qmax_f) return -spec.k2_qmax;
                return static_cast<int32_t>(r);
            };
            for (int g = 0; g < 4; ++g) {
                const int base = g * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float v = qh[base + i];
                    if (!std::isfinite(v)) { ok = false; amax = std::numeric_limits<float>::infinity(); break; }
                    amax = std::max(amax, std::fabs(v));
                }
                const float q_sc = (std::isfinite(amax) && amax > 0.0f) ? (amax * inv_qmax) : 0.0f;
                const float inv_sc = (q_sc > 0.0f && std::isfinite(q_sc)) ? (1.0f / q_sc) : 0.0f;
                if (q_sc > 0.0f && !std::isfinite(inv_sc)) ok = false;
                for (int i = 0; i < 32; ++i) {
                    const int d = base + i;
                    if (inv_sc > 0.0f && std::isfinite(inv_sc)) {
                        const float xm = qh[d] * inv_sc;
                        const int32_t qi = quant_k2(xm);
                        const float qf = static_cast<float>(qi) * q_sc;
                        out.q_eval[h * kHeadDim + d] = qf;
                        if (!std::isfinite(xm) || !std::isfinite(qf)) { ok = false; continue; }
                        const int32_t qlo = quant_k2(b64_step_f32_ulps(xm, -kRcpUlpBracket));
                        const int32_t qhi = quant_k2(b64_step_f32_ulps(xm,  kRcpUlpBracket));
                        const float dlo = std::fabs(static_cast<float>(qlo - qi) * q_sc);
                        const float dhi = std::fabs(static_cast<float>(qhi - qi) * q_sc);
                        const float drep = std::fabs(qf) * 6.0e-8f;
                        q_unc[h * kHeadDim + d] = std::max({dlo, dhi, drep});
                    } else {
                        out.q_eval[h * kHeadDim + d] = 0.0f;
                    }
                }
            }
        } else {
            out.w_eval[h] = wh;
            for (int d = 0; d < kHeadDim; ++d) {
                const float v = qh[d];
                if (!std::isfinite(v)) ok = false;
                out.q_eval[h * kHeadDim + d] = v;
            }
        }

        double n2 = 0.0, l1 = 0.0, ul1 = 0.0, u2 = 0.0;
        for (int d = 0; d < kHeadDim; ++d) {
            const float qe = out.q_eval[h * kHeadDim + d];
            const float qu = q_unc[h * kHeadDim + d];
            n2 += static_cast<double>(qe) * static_cast<double>(qe);
            l1 += std::fabs(static_cast<double>(qe));
            ul1 += static_cast<double>(qu);
            u2 += static_cast<double>(qu) * static_cast<double>(qu);
        }
        out.q_norm[h]   = std::isfinite(n2) ? (static_cast<float>(std::sqrt(n2)) * (1.0f + kRelGuardF32)) : std::numeric_limits<float>::infinity();
        out.q_l1[h]     = static_cast<float>(l1) * (1.0f + kRelGuardF32);
        out.q_unc_l1[h] = static_cast<float>(ul1) * (1.0f + kRelGuardF32);
        out.q_unc_l2[h] = std::isfinite(u2) ? (static_cast<float>(std::sqrt(u2)) * (1.0f + kRelGuardF32)) : std::numeric_limits<float>::infinity();
        if (!std::isfinite(out.q_norm[h]) || !std::isfinite(out.q_l1[h]) ||
            !std::isfinite(out.q_unc_l1[h]) || !std::isfinite(out.q_unc_l2[h])) {
            ok = false;
        }
        out.awqn_sum += std::fabs(out.w_eval[h]) * out.q_norm[h];
    }
    out.all_finite = ok && std::isfinite(out.awqn_sum);
}

inline float w85_box64_compute_ub_0fn(
    const W85PreparedQuery& pq,
    const uint8_t* packed_minmax,
    const Box64Meta8& meta,
    int eval_format,
    bool allow_sink_flag) noexcept
{
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const W85EvalErrorSpec spec = w85_make_eval_error_spec(eval_format);
    if (!spec.supported || !pq.all_finite || !b64_is_valid_full(meta)) return kInf;
    if (!allow_sink_flag && (meta.g_scale_flags[2] & kBoxFlagSinkPin) != 0u) return kInf;

    float mg[4];
    for (int g = 0; g < 4; ++g) {
        mg[g] = b64_fp16_bits_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & kBoxScaleMask));
        if (!std::isfinite(mg[g]) || mg[g] < 0.0f) return kInf;
    }

    float k_lo[kHeadDim], k_hi[kHeadDim];
    float kn2 = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        const float sc = mg[d >> 5];
        const uint8_t p = packed_minmax[d];
        const uint32_t lo_n = p & 0xFu;
        const uint32_t hi_n = (p >> 4) & 0xFu;
        if (lo_n > hi_n) return kInf;
        k_lo[d] = (static_cast<float>(lo_n) - 7.5f) * sc;
        k_hi[d] = (static_cast<float>(hi_n) - 7.5f) * sc;
        const float m = std::max(std::fabs(k_lo[d]), std::fabs(k_hi[d]));
        kn2 += m * m;
    }
    if (!std::isfinite(kn2)) return kInf;
    const float k_norm = std::sqrt(kn2) * (1.0f + kRelGuardF32);
    if (k_norm > spec.max_k_norm) return kInf;
    const float k_ne = k_norm * (1.0f + 1.0e-5f);

    float ub = 0.0f;
    float sum_abs_w_bound = 0.0f;
    float extra_err = 0.0f;
    for (int h = 0; h < kHeads; ++h) {
        const float wh = pq.w_eval[h];
        if (wh == 0.0f) continue;
        const float aw = std::fabs(wh);
        const int base = h * kHeadDim;
        float dot_ub = 0.0f, dot_lb = 0.0f, sum_abs = 0.0f;
        for (int d = 0; d < kHeadDim; ++d) {
            const float qv = pq.q_eval[base + d];
            const float t0 = qv * k_lo[d];
            const float t1 = qv * k_hi[d];
            dot_ub += (t0 > t1) ? t0 : t1;
            dot_lb += (t0 < t1) ? t0 : t1;
            sum_abs += std::max(std::fabs(t0), std::fabs(t1));
        }
        const float s1 = pq.q_norm[h] * k_ne;
        const float qu_s1 = pq.q_unc_l2[h] * k_ne;
        const float s1_gpu = (s1 + qu_s1) * (1.0f + spec.k_rel_err) +
                             spec.k_abs_err * (pq.q_l1[h] + pq.q_unc_l1[h]);
        if (!std::isfinite(dot_ub) || !std::isfinite(dot_lb) || !std::isfinite(sum_abs) ||
            !std::isfinite(s1_gpu) || s1_gpu > kMaxSafeF32Dot || aw * s1_gpu > kMaxSafeF32Dot) {
            return kInf;
        }
        const float dot_e = kGamma128Rtz * sum_abs + 128.0f * kMinNormalF32;
        const float vh = (wh > 0.0f) ? std::max(0.0f, dot_ub + dot_e)
                                     : std::max(0.0f, dot_lb - dot_e);
        ub += wh * vh;
        sum_abs_w_bound += aw * vh;
        const float k_e  = spec.k_rel_err * s1 + spec.k_abs_err * pq.q_l1[h];
        const float qu_e = qu_s1 * (1.0f + spec.k_rel_err) + spec.k_abs_err * pq.q_unc_l1[h];
        const float a_e  = kGamma128Rtz * s1_gpu + 128.0f * kMinNormalF32;
        const float s_e  = 16.0f * kUnitRoundoffF32 * s1_gpu;
        extra_err += aw * (k_e + qu_e + a_e + s_e);
    }
    ub += kRelGuardF32 * (sum_abs_w_bound + pq.awqn_sum * k_norm) +
          extra_err * (1.0f + 1.0e-5f) + 16.0f * kMinNormalF32 + 1.0e-6f;
    if (spec.out_rel_err > 0.0f || spec.out_abs_err > 0.0f) {
        ub += std::fabs(ub) * spec.out_rel_err + spec.out_abs_err;
    }
    if (!std::isfinite(ub) || std::fabs(ub) > kMaxSafeF32Score) return kInf;
    return b64_step_f32_ulps(ub, 2);
}

inline float w85_score_i4_row_exact_cpu(
    const float* q4,
    const float* w4,
    const uint8_t* kr) noexcept
{
    float g_sc[4];
    for (int g = 0; g < 4; ++g) {
        uint16_t hs = 0u;
        std::memcpy(&hs, kr + 64 + g * 2, sizeof(uint16_t));
        g_sc[g] = b64_fp16_bits_to_f32(hs);
    }
    float k_f[kHeadDim];
    for (int d = 0; d < kHeadDim; ++d) {
        const uint8_t b = kr[d >> 1];
        const uint32_t nib = (d & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
        k_f[d] = (static_cast<float>(nib) - 7.5f) * g_sc[d >> 5];
    }
    float tot = 0.0f;
    for (int h = 0; h < kHeads; ++h) {
        const float* qh = q4 + h * kHeadDim;
        float dot = 0.0f;
        for (int d = 0; d < kHeadDim; ++d) dot += qh[d] * k_f[d];
        tot += w4[h] * ((dot > 0.0f) ? dot : 0.0f);
    }
    return tot;
}

struct Box64KeyOuterStats {
    int64_t blocks_total   = 0;
    int64_t blocks_skipped = 0;
    bool    bypassed       = false;
};

// Pure-CPU exact Key-Outer running-tau_k Box64 scanner (0-FN reference).
// Visits blocks in ascending order (just like Key-Outer), initializes tau_k from
// pigeonhole subset S_0 (if vis_q > topk), skips any block with UB(q, b) < tau_k
// strictly, and monotonically tightens tau_k from the running k-th largest exact
// score as blocks are evaluated. Guarantees mathematically 0 false negatives.
inline void w85_box64_key_outer_topk_cpu(
    const float* q4,
    const float* w4,
    const uint8_t* idx_k_i4,
    const uint8_t* box_minmax,
    const Box64Meta8* box_meta,
    int vis_q,
    int topk,
    int eval_format,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_scores,
    Box64KeyOuterStats* out_stats = nullptr,
    bool enable_min_skip_bypass = true) noexcept
{
    out_ids.clear();
    out_scores.clear();
    if (out_stats) *out_stats = {};
    if (vis_q <= 0 || topk <= 0) return;

    const int eff_k = std::min(topk, vis_q);
    struct Cand { float score; int32_t id; };
    auto worse = [](const Cand& a, const Cand& b) noexcept {
        return (a.score != b.score) ? (a.score > b.score) : (a.id < b.id);
    };
    std::vector<Cand> heap;
    heap.reserve(static_cast<size_t>(eff_k));

    auto push_cand = [&](float s, int32_t id) {
        const Cand c{s, id};
        if (static_cast<int>(heap.size()) < eff_k) {
            heap.push_back(c);
            std::push_heap(heap.begin(), heap.end(), worse);
        } else if (worse(c, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), worse);
            heap.back() = c;
            std::push_heap(heap.begin(), heap.end(), worse);
        }
    };

    const int num_blocks = (vis_q + kBlockSize - 1) / kBlockSize;
    const int full_blks = vis_q >> 6;
    if (out_stats) out_stats->blocks_total = num_blocks;

    W85PreparedQuery pq;
    w85_prepare_query_cpu(q4, w4, eval_format, pq);

    // Seed tau_k conservatively using max(tau_pigeonhole, tau_recent): both subsets
    // have |S| >= topk distinct visible keys in [0, vis_q), so max(tau0, tau1) <= s_(k)
    // is mathematically guaranteed 0-FN (covers both scattered needles & recent-dense spans!).
    float tau_k = -std::numeric_limits<float>::infinity();
    const bool can_prune = (vis_q > topk) && pq.all_finite && (box_minmax != nullptr) && (box_meta != nullptr);
    if (can_prune && static_cast<uint32_t>(vis_q) > kPigeonSampleK &&
        static_cast<uint32_t>(topk) < kPigeonSampleK) {
        std::vector<float> seed_scores;
        seed_scores.reserve(kPigeonSampleK);
        for (int mode = 0; mode < 2; ++mode) {
            seed_scores.clear();
            const uint32_t rec_base = static_cast<uint32_t>(vis_q) - kPigeonSampleK;
            for (uint32_t i = 0; i < kPigeonSampleK; ++i) {
                const uint32_t tok = (mode == 0)
                    ? b64_pigeonhole_offset(i, static_cast<uint32_t>(vis_q), kPigeonSampleK)
                    : (rec_base + i);
                const float s = w85_score_i4_row_exact_cpu(
                    pq.q_eval, pq.w_eval,
                    idx_k_i4 + static_cast<size_t>(tok) * static_cast<size_t>(kRowBytesI4));
                if (std::isfinite(s)) seed_scores.push_back(s);
            }
            if (static_cast<int>(seed_scores.size()) >= topk) {
                std::nth_element(seed_scores.begin(),
                                 seed_scores.begin() + (topk - 1),
                                 seed_scores.end(),
                                 std::greater<float>());
                const float raw_k = seed_scores[static_cast<size_t>(topk - 1)];
                const float cand_tau = raw_k - std::fabs(raw_k) * 1.0e-4f - 1.0e-5f;
                if (cand_tau > tau_k) tau_k = cand_tau;
            }
        }
    }

    int64_t skipped = 0;
    int64_t warm_seen = 0;
    int64_t warm_skipped = 0;
    float   probe_tau = 0.0f;
    bool    bypassed = false;
    for (int b = 0; b < num_blocks; ++b) {
        const int tok_lo = b * kBlockSize;
        const int tok_hi = std::min(vis_q, tok_lo + kBlockSize);
        bool did_skip = false;
        if (can_prune && !bypassed && b < full_blks && tau_k > -std::numeric_limits<float>::infinity()) {
            const float ub = w85_box64_compute_ub_0fn(
                pq,
                box_minmax + static_cast<size_t>(b) * kHeadDim,
                box_meta[b],
                eval_format,
                /*allow_sink_flag=*/false);
            if (std::isfinite(ub) && ub < tau_k) {
                ++skipped;
                did_skip = true;
            }
        }
        if (enable_min_skip_bypass && !bypassed && can_prune &&
            b >= 512 && static_cast<int>(heap.size()) == eff_k && tau_k > 0.0f) {
            if (warm_seen == 0) probe_tau = tau_k;
            ++warm_seen;
            if (did_skip) ++warm_skipped;
            if (warm_seen == 256 && num_blocks > b + 1) {
                if (!w85_box64_should_keep_active(warm_seen - warm_skipped, warm_seen, kMinSkipPct)) {
                    bypassed = true;
                }
            }
        }
        if (did_skip) continue;
        for (int t = tok_lo; t < tok_hi; ++t) {
            const float s = w85_score_i4_row_exact_cpu(
                pq.q_eval, pq.w_eval,
                idx_k_i4 + static_cast<size_t>(t) * static_cast<size_t>(kRowBytesI4));
            push_cand(s, t);
        }
        // Monotonically tighten running tau_k from the k-th largest exact score seen so far!
        if (can_prune && static_cast<int>(heap.size()) == eff_k) {
            const float h_raw = heap.front().score;
            if (std::isfinite(h_raw)) {
                const float h_guard = h_raw - std::fabs(h_raw) * 1.0e-4f - 1.0e-5f;
                if (h_guard > tau_k) {
                    tau_k = h_guard;
                    if (warm_seen > 0 && probe_tau > 0.0f && tau_k >= probe_tau * 2.0f) {
                        // Threshold jumped significantly: reset probe window & re-enable pruning.
                        bypassed = false;
                        warm_seen = 0;
                        warm_skipped = 0;
                    }
                }
            }
        }
    }

    if (out_stats) {
        out_stats->blocks_skipped = skipped;
        out_stats->bypassed = bypassed;
    }

    std::sort(heap.begin(), heap.end(), worse);
    out_ids.resize(heap.size());
    out_scores.resize(heap.size());
    for (size_t i = 0; i < heap.size(); ++i) {
        out_ids[i] = heap[i].id;
        out_scores[i] = heap[i].score;
    }
}

#endif // host-only CPU helpers

// ============================================================================
// HIP Kernel Launchers (0 Memset/Memcpy, 0 sync, 0 Arg::Opaque)
// ============================================================================

#if W85_BOX64_HAS_HIP
int launch_w85_box64_build_bulk(
    const uint8_t* d_idx_k_cold,
    const uint8_t* d_idx_k_hot,
    int hot_prefix_end,
    uint8_t* d_box_minmax,
    Box64Meta8* d_box_meta8,
    int first_block,
    int num_blocks,
    int total_tokens,
    StreamHandle stream);

int launch_w85_box64_pigeonhole_tau(
    const float* d_iq,
    const float* d_iw_scaled,
    const uint8_t* d_idx_k_cold,
    const uint8_t* d_idx_k_hot,
    int hot_prefix_end,
    int total_tokens,
    int past_len,
    const uint32_t* d_vis_limit,
    int M,
    int topk,
    int eval_format,
    int seed_mode,
    float* d_tau_out,
    StreamHandle stream);

int launch_w85_box64_prefill_tile_screen(
    const float* d_iq,
    const float* d_iw_scaled,
    const uint8_t* d_box_minmax,
    const Box64Meta8* d_box_meta8,
    const float* d_tau,
    const uint32_t* d_vis_limit,
    int M,
    int past_len,
    int topk,
    int built_blocks,
    int num_blocks,
    int eval_format,
    int emit_block_size,
    int32_t* d_active_blocks,
    int32_t* d_active_count,
    int32_t* d_overflow_flag,
    int max_active_blocks,
    int row_stride,
    DsaSidPruneView* out_view,
    StreamHandle stream);

int launch_w85_box64_prefill_slab_mask(
    const float* d_iq,
    const float* d_iw_scaled,
    const uint8_t* d_box_minmax,
    const Box64Meta8* d_box_meta8,
    const float* d_tau,
    const uint32_t* d_vis_limit,
    int M,
    int past_len,
    int topk,
    int built_blocks,
    int num_blocks,
    int num_slabs,
    int eval_format,
    uint8_t* d_active_slab_mask,
    StreamHandle stream);
#endif

} // namespace w85_prefill_box64
} // namespace nemochonk
} // namespace hf
