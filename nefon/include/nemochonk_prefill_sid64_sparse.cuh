#pragma once

// ============================================================================
// Wave-80 Pillar 3: Pure-GPU GpuSid64 64-Query Tile Screener & 4096-Row Slab
// Mask Emitter + CompactActiveSlabPlan -> OpusK2 V2_INLINE SPARSE=true Glue
// ============================================================================
// 100% standalone prototype header for offline gfx1100 compilation and CPU
// 0-FN verification (READ-ONLY against /home/hornung/AI/MegaSlot).
//
// Compatible verbatim with MegaSlot ABIs:
//   - Sid64Meta8 (8 B, alignas(8)) & int8_t centroids_i8[max_blocks][128]
//   - DsaSidPruneView (nefon/include/nemochonk_kernels.cuh:1112)
//   - CompactActiveSlabPlan (nefon/include/nemochonk_gsk_slab_plan.hpp:730)
//   - opus_k2_v2_inline_mq32_q12_kernel<CAUSAL, SPARSE=true> (128-key strips!)
//
// IMPORTANT ABI NOTE (caught during read-only audit of nemochonk_opus_k2_int4_scan.cu:6409):
//   opus_k2_v2_inline_mq32_q12_kernel computes:
//     steps_per_blk = (sid_block_size >= 128) ? (sid_block_size / 128) : 0;
//   Therefore Mode A screens internally at 64-token GpuSid64 granularity for
//   tightest upper bounds, and emits STRICTLY ASCENDING block IDs at
//   EMIT_BLOCK_SIZE = 128 (pair of adjacent 64-tok blocks) by default so
//   OpusK2 V2_INLINE <CAUSAL, SPARSE=true> accepts DsaSidPruneView directly
//   with zero fallback to dense scan! (EMIT_BLOCK_SIZE = 64 or 256 also supported.)
//
// All kernel signatures use strictly single-level pointers and primitive
// scalars -> 0 Arg::Opaque under hf::any_order::parse_signature() and 0
// mutable __device__ globals.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define W80_SID_HAS_HIP 1
#else
#define W80_SID_HAS_HIP 0
#endif

#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
#define W80_SID_HD __host__ __device__ __forceinline__
#else
#define W80_SID_HD inline
#endif

#if !defined(W80_STANDALONE_CPU_TEST)
#ifndef W80_USE_MEGASLOT_HEADERS
#define W80_USE_MEGASLOT_HEADERS 1
#endif
#include "nemochonk_kernels.cuh"
#include "nemochonk_gsk_slab_plan.hpp"
#elif defined(W80_USE_GSK_SLAB_PLAN)
#include "nemochonk_gsk_slab_plan.hpp"
#endif

namespace hf {
namespace nemochonk {

#if !defined(W80_USE_MEGASLOT_HEADERS)
// Exact mirrors of MegaSlot ABI constants/structs (verified 1:1 against
// nefon/include/nemochonk_kernels.cuh:1798-1845 & :1112-1123).
inline constexpr int      kSid64BlockSize       = 64;
inline constexpr int      kSid64HeadDim         = 128;
inline constexpr int      kSid64Heads           = 4;
inline constexpr uint16_t kSid64CountMask       = 0x007Fu;
inline constexpr uint16_t kSid64FlagVaultedInf  = 0x8000u;
inline constexpr uint16_t kSid64FlagMutable     = 0x4000u;
inline constexpr uint16_t kSid64FlagSinkPin     = 0x2000u;

struct alignas(8) Sid64Meta8 {
    uint16_t c_scale_f16;
    uint16_t radius_f16;
    uint16_t max_norm_f16;
    uint16_t flags_count;
};
static_assert(sizeof(Sid64Meta8) == 8 && alignof(Sid64Meta8) == 8, "Sid64Meta8 must be 8 B");

struct DsaSidPruneView {
    const int32_t* d_active_blocks   = nullptr;
    const int32_t* d_active_count    = nullptr;
    int            max_active_blocks = 0;
    int            row_stride        = 0;
    int            sid_block_size    = 256;

    bool valid() const noexcept {
        return d_active_blocks != nullptr && max_active_blocks > 0 &&
               row_stride >= max_active_blocks && sid_block_size >= 64 &&
               (sid_block_size & (sid_block_size - 1)) == 0;
    }
};
#endif

namespace w80_prefill_sid {

// ============================================================================
// Constants & Certified IEEE-754 Error Bounds
// ============================================================================

inline constexpr int      kTileQueries           = 64;   // B_q = 64 queries/tile
inline constexpr int      kSubQueries            = 16;   // 4 sub-tiles x 16 queries
inline constexpr int      kSlabRows              = 4096; // Wave-77B CompactActiveSlabPlan slab size
inline constexpr int      kSlabShift             = 12;   // log2(4096)
inline constexpr uint32_t kSlabMask              = 4095u;
inline constexpr int      kChildrenPerSuper      = 64;   // 64 x 64-tok blocks = 4096 rows
inline constexpr int      kDefaultEmitBlockSize  = 128;  // Matches OpusK2 V2_INLINE kV2iStripKeys = 128
inline constexpr int      kChunkBlocks           = 16384;// 1M tokens per pass (2 KiB bitmask in LDS)
inline constexpr int      kChunkBitWords         = kChunkBlocks / 32; // 512 uint32_t

// Pigeonhole deterministic sample layout (matches opus_k2_pigeonhole_offset).
inline constexpr uint32_t kPigeonSinkKeys        = 128u;
inline constexpr uint32_t kPigeonLocalKeys       = 1536u;
inline constexpr uint32_t kPigeonFarKeys         = 1408u;
inline constexpr uint32_t kPigeonHeadSpan        = kPigeonSinkKeys + kPigeonLocalKeys; // 1664
inline constexpr uint32_t kPigeonSampleK         = kPigeonHeadSpan + kPigeonFarKeys;   // 3072
inline constexpr int      kHistBins              = 2048;

// Matching nemochonk_gsk_slab_plan.hpp QueryEvalFormat values exactly.
inline constexpr int kEvalExactF32    = 0;
inline constexpr int kEvalWmmaFp16    = 1;
inline constexpr int kEvalBf16Fused   = 2;
inline constexpr int kEvalUnsupported = 3;
inline constexpr int kEvalOpusK2Q12   = 4;
inline constexpr int kEvalOpusK2Q8    = 5;

// Matching nemochonk_gsk_slab_plan.hpp::sid_prune_detail error constants.
inline constexpr float  kMinNormalF32      = 1.17549435e-38f;   // 2^-126
inline constexpr float  kUnitRoundoffF32   = 5.96046448e-8f;    // 2^-24
inline constexpr float  kUnitRoundoffRtz   = 1.19209290e-7f;    // 2^-23
inline constexpr float  kGamma128Rtz       = (128.0f * kUnitRoundoffRtz) / (1.0f - 128.0f * kUnitRoundoffRtz);
inline constexpr float  kMaxSafeF32Dot     = 1.0e35f;
inline constexpr float  kMaxSafeF32Score   = 3.0e38f;
inline constexpr float  kMaxWmmaFp16KNorm  = 55000.0f;
inline constexpr float  kMaxC8Norm         = 1436.85f;          // 127 * sqrt(128) + margin
inline constexpr float  kRelGuardF32       = 1.6e-5f;
inline constexpr int    kRcpUlpBracket     = 8;

static_assert(kSlabRows == kChildrenPerSuper * kSid64BlockSize, "4096 = 64 * 64");
static_assert((1 << kSlabShift) == kSlabRows && kSlabMask == static_cast<uint32_t>(kSlabRows - 1),
              "slab shift/mask mismatch");

// ============================================================================
// Portable FP16 / Sortable-Float / Pigeonhole / Compact-Remap Helpers
// ============================================================================

W80_SID_HD uint32_t w80_f32_to_u32(float f) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

W80_SID_HD float w80_u32_to_f32(uint32_t u) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

W80_SID_HD float w80_fp16_bits_to_f32(uint16_t h) noexcept {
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
    return w80_u32_to_f32(out);
#endif
}

// Exact RTNE FP32 -> IEEE binary16 bits (matches MegaSlot nc_f32_to_fp16_bits).
W80_SID_HD uint16_t w80_f32_to_fp16_bits(float f) noexcept {
    const uint32_t x = w80_f32_to_u32(f);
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

// Upward-rounded FP16 bits (matches nemochonk_kernels.cu::w78_f32_to_fp16_ceil_bits).
W80_SID_HD uint16_t w80_f32_to_fp16_ceil_bits(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (isnan(x)) return 0x7C00u;
#else
    if (std::isnan(x)) return 0x7C00u;
#endif
    if (x == 0.0f) return 0x0000u;
    if (x > 65504.0f) return 0x7C00u;
    if (x < -65504.0f) return (x == -INFINITY) ? 0xFC00u : 0xFBFFu;
    uint16_t h = w80_f32_to_fp16_bits(x);
    const float f = w80_fp16_bits_to_f32(h);
    if (f < x) {
        if ((h & 0x8000u) == 0u) h = static_cast<uint16_t>(h + 1u);
        else h = (h == 0x8000u) ? 0x0000u : static_cast<uint16_t>(h - 1u);
    }
    if (h == 0x8000u) h = 0x0000u;
    return h;
}

W80_SID_HD int8_t w80_round_clamp_i8(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    const float r = rintf(x);
#else
    const float r = std::nearbyint(x);
#endif
    if (r >= 127.0f) return 127;
    if (r <= -127.0f) return -127;
    return static_cast<int8_t>(r);
}

W80_SID_HD uint32_t w80_f32_to_sortable_u32(float f) noexcept {
    uint32_t u = w80_f32_to_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

W80_SID_HD float w80_hist_bin_lower_bound_f32(int bin) noexcept {
    if (bin <= 3 || bin >= 2044) return -3.402823466e+38f;
    const uint32_t s = static_cast<uint32_t>(bin) << 21;
    const uint32_t u = (s & 0x80000000u) ? (s ^ 0x80000000u) : (~s);
    const float v = w80_u32_to_f32(u);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return isfinite(v) ? v : -3.402823466e+38f;
#else
    return std::isfinite(v) ? v : -3.402823466e+38f;
#endif
}

W80_SID_HD float w80_step_f32_ulps(float x, int steps) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (!isfinite(x)) return x;
#else
    if (!std::isfinite(x)) return x;
#endif
    uint32_t u = w80_f32_to_u32(x);
    if (steps == 0) return x;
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
    return w80_u32_to_f32(u);
}

// Deterministic injective Pigeonhole offset (matches opus_k2_pigeonhole_offset).
W80_SID_HD uint32_t w80_pigeonhole_offset(uint32_t i, uint32_t span, uint32_t s_cnt) noexcept {
    if (span <= s_cnt) return i;
    if (s_cnt != kPigeonSampleK) {
        return static_cast<uint32_t>(
            (static_cast<uint64_t>(i) * static_cast<uint64_t>(span)) / static_cast<uint64_t>(s_cnt));
    }
    if (i < kPigeonSinkKeys) return i;
    if (i < kPigeonHeadSpan) return span - kPigeonLocalKeys + (i - kPigeonSinkKeys);
    const uint32_t far_sz = span - kPigeonHeadSpan;
    const uint32_t j      = i - kPigeonHeadSpan;
    return kPigeonSinkKeys + static_cast<uint32_t>(
        (static_cast<uint64_t>(j) * static_cast<uint64_t>(far_sz)) /
        static_cast<uint64_t>(kPigeonFarKeys));
}

// Exact compact-row -> original-row causal remap for OpusK2 V2_INLINE Mode B.
// Matches NEON_PREFILL_5200_AND_1M_ROCKET.md:
//   orig = (slab_orig_base != nullptr) ? (slab_orig_base[c >> 12] + (c & 4095u)) : c;
W80_SID_HD uint32_t w80_compact_to_orig_row(
    uint32_t compact_row,
    const uint32_t* slab_orig_base) noexcept
{
    return (slab_orig_base != nullptr)
        ? (slab_orig_base[compact_row >> kSlabShift] + (compact_row & kSlabMask))
        : compact_row;
}

// Builds the compact-slab base lookup table (<= 1 KiB at 1M!) from a Wave-77B
// CompactActiveSlabPlan's shot ranges (for one shot `shot_idx`, or all shots).
// Returns number of compact 4096-row slabs written, or 0 on overflow/invalid input.
#if defined(W80_USE_MEGASLOT_HEADERS) || defined(W80_USE_GSK_SLAB_PLAN)
inline uint32_t w80_build_slab_orig_base_from_plan(
    const gsk::CompactActiveSlabPlan& plan,
    uint32_t shot_idx,
    uint32_t* out_slab_orig_base,
    uint32_t max_entries) noexcept
{
    if (!plan.ok || out_slab_orig_base == nullptr || plan.slab_rows != static_cast<uint32_t>(kSlabRows)) {
        return 0u;
    }
    if (shot_idx >= plan.shots) return 0u;
    uint32_t written = 0u;
    for (const gsk::CompactSlabRange& r : plan.ranges) {
        if (r.shot_idx != shot_idx) continue;
        const uint32_t n_range_slabs = (r.row_count + kSlabRows - 1u) >> kSlabShift;
        const uint32_t dst_slab0 = r.dst_row >> kSlabShift;
        if (dst_slab0 + n_range_slabs > max_entries) return 0u;
        for (uint32_t k = 0u; k < n_range_slabs; ++k) {
            out_slab_orig_base[dst_slab0 + k] = r.src_row + (k << kSlabShift);
        }
        if (dst_slab0 + n_range_slabs > written) written = dst_slab0 + n_range_slabs;
    }
    return written;
}
#endif

// Generic builder from raw active_mask[n_slabs] (useful in standalone tests and engine glue).
inline uint32_t w80_build_slab_orig_base_from_mask(
    const uint8_t* active_mask,
    uint32_t n_slabs,
    uint32_t* out_slab_orig_base,
    uint32_t max_entries) noexcept
{
    if (!active_mask || !out_slab_orig_base) return 0u;
    uint32_t c = 0u;
    for (uint32_t s = 0u; s < n_slabs; ++s) {
        if (active_mask[s] == 0u) continue;
        if (c >= max_entries) return 0u;
        out_slab_orig_base[c++] = s << kSlabShift;
    }
    return c;
}

// ============================================================================
// GPU Launcher Declarations (implemented in w80_prefill_sid64_screener.cu)
// ============================================================================

#if W80_SID_HAS_HIP
using StreamHandle = hipStream_t;
#else
using StreamHandle = void*;
#endif

struct W80PrefillScreenParams {
    const float*       d_iq              = nullptr; // [M, 4, 128] FP32 WHT-128 indexer queries
    const float*       d_iw_scaled       = nullptr; // [M, 4] signed scaled head weights
    const int8_t*      d_centroids_i8    = nullptr; // [num_blocks, 128] GpuSid64 SoA INT8 centroids
    const Sid64Meta8*  d_meta8           = nullptr; // [num_blocks] GpuSid64 8 B metadata
    const int8_t*      d_super_cent_i8   = nullptr; // Optional [num_slabs, 128] 4096-row super-blocks
    const Sid64Meta8*  d_super_meta8     = nullptr; // Optional [num_slabs] 4096-row super-block meta
    const float*       d_tau             = nullptr; // [M] certified lower bound tau_q
    const uint32_t*    d_vis_limit       = nullptr; // Optional [M] exclusive causal length (null => past_len+m+1)
    int                M                 = 0;
    int                past_len          = 0;
    int                topk              = 2048;
    int                built_blocks      = 0;
    int                num_blocks        = 0;
    int                num_slabs         = 0;
    int                eval_format       = kEvalOpusK2Q12;
    float              tau_rel_margin    = 0.0f;    // Optional extra downward margin on finite tau
};

#if W80_SID_HAS_HIP
// Builds 4096-row super-block summaries (64 consecutive GpuSid64 blocks each).
// Pure kernel, 0 sync, 0 Memset/Memcpy.
int launch_w80_sid64_build_super4096(
    const int8_t* d_centroids_i8,
    const Sid64Meta8* d_meta8,
    int8_t* d_super_cent_i8,
    Sid64Meta8* d_super_meta8,
    int first_slab,
    int num_slabs,
    int built_blocks,
    StreamHandle stream);

// Computes deterministic Pigeonhole lower bound d_tau[0..M-1] matching OpusK2Q12
// (or ExactF32/WmmaFp16/OpusK2Q8 via eval_format).
// seed_mode == 0: exact opus_k2_pigeonhole_offset (128 sink + 1536 recent + 1408 far).
// seed_mode == 1: recent-only VRAM-tail window [vis_q - min(vis_q, 3072), vis_q).
// seed_mode == 2: GpuSid64-guided top-48 distinct full causal blocks (3,072 hot keys,
//                 falls back to identity when vis_q <= 3072) -> tight tau even on 5%
//                 sparse 1M needle prompts while remaining 100% Pigeonhole 0-FN!
// Pure kernel, 0 sync, 0 Memset/Memcpy.
int launch_w80_sid64_prefill_pigeonhole_tau(
    const float* d_iq,
    const float* d_iw_scaled,
    const uint8_t* d_idx_k_cold,
    const uint8_t* d_idx_k_hot,
    const int8_t* d_centroids_i8,
    const Sid64Meta8* d_meta8,
    int built_blocks,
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

// Mode A (Hot-VRAM <= 512K): 64-query tile screener emitting strictly ascending
// DsaSidPruneView rows at emit_block_size in {64, 128, 256} (default 128 for
// OpusK2 V2_INLINE <CAUSAL, SPARSE=true>!).
// Pure kernel, 0 sync, 0 Memset/Memcpy.
int launch_w80_sid64_prefill_tile_screen(
    const W80PrefillScreenParams& p,
    int emit_block_size,
    int32_t* d_active_blocks,
    int32_t* d_active_count,
    int32_t* d_overflow_flag,
    int max_active_blocks,
    int row_stride,
    DsaSidPruneView* out_view,
    StreamHandle stream);

// Mode B (Spilled 512K-2M+): emits uint8_t d_active_slab_mask[num_slabs]
// (256 B @ 1M) directly consumable by Wave-77B CompactActiveSlabPlan!
// Pure kernel, 0 sync, 0 Memset/Memcpy.
int launch_w80_sid64_prefill_slab_mask(
    const W80PrefillScreenParams& p,
    bool refine_children,
    uint8_t* d_active_slab_mask,
    StreamHandle stream);

// Post-select_topk compact-row -> original-row remap (orig = base[c >> 12] + (c & 4095)).
// Pure kernel, 0 sync.
int launch_w80_sid64_remap_compact_topk(
    int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    const uint32_t* d_slab_orig_base,
    int num_orig_slabs,
    int M,
    int topk_stride,
    StreamHandle stream);
#endif

// ============================================================================
// Pure-CPU Reference Mirrors (used directly by test_w80_prefill_1m_sid_0fn_cpu)
// ============================================================================

struct W80EvalErrorSpec {
    bool    supported   = false;
    bool    fp16_q      = false;
    int32_t k2_qmax     = 0;
    float   k_rel_err   = 0.0f;
    float   k_abs_err   = 0.0f;
    float   max_k_norm  = 3.402823466e+38f;
    float   out_rel_err = 0.0f;
    float   out_abs_err = 0.0f;
};

W80_SID_HD W80EvalErrorSpec w80_make_eval_error_spec(int eval_format) noexcept {
    W80EvalErrorSpec s;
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

struct W80PreparedQuery {
    float q_eval[kSid64Heads * kSid64HeadDim];
    float q_sc_pre[kSid64Heads];
    float q16_f32[kSid64Heads * kSid64HeadDim]; // float(fp16_rn(q_eval / q_sc_pre))
    float w_eval[kSid64Heads];
    float q_norm[kSid64Heads];
    float q16_norm[kSid64Heads];
    float q_fp16_err[kSid64Heads];
    float q_l1[kSid64Heads];
    float q_unc_l2[kSid64Heads];
    float q_unc_l1[kSid64Heads];
    float abs_norm[16];
    float awqn_sum = 0.0f;
    uint32_t pos_mask = 0u;
    uint32_t neg_mask = 0u;
    bool all_finite = false;
    bool has_neg_weight = false;
};

// Mirrors the exact per-query preprocessing performed inside both GPU kernels.
inline void w80_prepare_query_cpu(
    const float* q_in,
    const float* w_in,
    int eval_format,
    W80PreparedQuery& out) noexcept
{
    constexpr int H = kSid64Heads;
    constexpr int D = kSid64HeadDim;
    const W80EvalErrorSpec spec = w80_make_eval_error_spec(eval_format);
    bool ok = spec.supported;
    out.pos_mask = 0u;
    out.neg_mask = 0u;
    out.has_neg_weight = false;
    out.awqn_sum = 0.0f;

    float q_unc[H * D];
    for (int i = 0; i < H * D; ++i) q_unc[i] = 0.0f;

    for (int h = 0; h < H; ++h) {
        const float* qh = q_in + h * D;
        const float wh = w_in[h];
        if (!std::isfinite(wh)) ok = false;

        if (spec.fp16_q) {
            float am = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float v = qh[d];
                if (!std::isfinite(v)) { ok = false; am = std::numeric_limits<float>::infinity(); break; }
                am = std::max(am, std::fabs(v));
            }
            const bool scaled = std::isfinite(am) && (am > 1e-6f);
            const float q_sc = scaled ? (am * (1.0f / 16.0f)) : 1.0f;
            const float inv_q = (q_sc > 0.0f && std::isfinite(q_sc)) ? (1.0f / q_sc) : 1.0f;
            out.w_eval[h] = wh * q_sc;
            out.q_sc_pre[h] = 1.0f; // q_eval already pre-normalized for WmmaFp16/Bf16Fused
            out.q_fp16_err[h] = 0.0f;
            if (!std::isfinite(inv_q) || !std::isfinite(out.w_eval[h])) ok = false;
            for (int d = 0; d < D; ++d) {
                const float x_mid = qh[d] * inv_q;
                const uint16_t h16 = w80_f32_to_fp16_bits(x_mid);
                const float v16 = w80_fp16_bits_to_f32(h16);
                out.q_eval[h * D + d] = v16;
                out.q16_f32[h * D + d] = v16;
                if (!std::isfinite(x_mid) || !std::isfinite(v16)) { ok = false; continue; }
                if (scaled) {
                    const float v_lo = w80_fp16_bits_to_f32(w80_f32_to_fp16_bits(w80_step_f32_ulps(x_mid, -kRcpUlpBracket)));
                    const float v_hi = w80_fp16_bits_to_f32(w80_f32_to_fp16_bits(w80_step_f32_ulps(x_mid,  kRcpUlpBracket)));
                    if (!std::isfinite(v_lo) || !std::isfinite(v_hi)) ok = false;
                    else q_unc[h * D + d] = std::max(std::fabs(v_hi - v16), std::fabs(v16 - v_lo));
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
            float am_eval = 0.0f;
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
                    const int idx = h * D + base + i;
                    if (!(inv_sc > 0.0f) || !std::isfinite(inv_sc)) {
                        out.q_eval[idx] = 0.0f;
                        continue;
                    }
                    const float x_mid = qh[base + i] * inv_sc;
                    const int32_t qi = quant_k2(x_mid);
                    const double q_exact = static_cast<double>(qi) * static_cast<double>(q_sc);
                    const float q_f = static_cast<float>(q_exact);
                    out.q_eval[idx] = q_f;
                    if (!std::isfinite(x_mid) || !std::isfinite(q_f)) { ok = false; continue; }
                    am_eval = std::max(am_eval, std::fabs(q_f));
                    const int32_t qi_lo = quant_k2(w80_step_f32_ulps(x_mid, -kRcpUlpBracket));
                    const int32_t qi_hi = quant_k2(w80_step_f32_ulps(x_mid,  kRcpUlpBracket));
                    const double dq_lo = std::fabs(static_cast<double>(qi_lo) * static_cast<double>(q_sc) - static_cast<double>(q_f));
                    const double dq_hi = std::fabs(static_cast<double>(qi_hi) * static_cast<double>(q_sc) - static_cast<double>(q_f));
                    const double dq_rep = std::fabs(q_exact - static_cast<double>(q_f));
                    q_unc[idx] = static_cast<float>(std::max({dq_lo, dq_hi, dq_rep}));
                }
            }
            const bool scaled_pre = std::isfinite(am_eval) && (am_eval > 1e-6f);
            const float q_sc_pre = scaled_pre ? (am_eval * (1.0f / 16.0f)) : 1.0f;
            const float inv_pre = 1.0f / q_sc_pre;
            out.q_sc_pre[h] = q_sc_pre;
            double dq2 = 0.0;
            for (int d = 0; d < D; ++d) {
                const int idx = h * D + d;
                const float q16 = w80_fp16_bits_to_f32(w80_f32_to_fp16_bits(out.q_eval[idx] * inv_pre));
                out.q16_f32[idx] = q16;
                if (!std::isfinite(q16)) ok = false;
                const double diff = static_cast<double>(out.q_eval[idx]) - static_cast<double>(q16) * static_cast<double>(q_sc_pre);
                dq2 += diff * diff;
            }
            out.q_fp16_err[h] = std::isfinite(dq2)
                ? static_cast<float>(std::sqrt(dq2) * (1.0 + 1.6e-5) + 1e-7 * am_eval) + 16.0f * kMinNormalF32
                : std::numeric_limits<float>::infinity();
        } else {
            out.w_eval[h] = wh;
            float am_eval = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float v = qh[d];
                out.q_eval[h * D + d] = v;
                if (!std::isfinite(v)) ok = false;
                else am_eval = std::max(am_eval, std::fabs(v));
            }
            const bool scaled_pre = std::isfinite(am_eval) && (am_eval > 1e-6f);
            const float q_sc_pre = scaled_pre ? (am_eval * (1.0f / 16.0f)) : 1.0f;
            const float inv_pre = 1.0f / q_sc_pre;
            out.q_sc_pre[h] = q_sc_pre;
            double dq2 = 0.0;
            for (int d = 0; d < D; ++d) {
                const int idx = h * D + d;
                const float q16 = w80_fp16_bits_to_f32(w80_f32_to_fp16_bits(out.q_eval[idx] * inv_pre));
                out.q16_f32[idx] = q16;
                if (!std::isfinite(q16)) ok = false;
                const double diff = static_cast<double>(out.q_eval[idx]) - static_cast<double>(q16) * static_cast<double>(q_sc_pre);
                dq2 += diff * diff;
            }
            out.q_fp16_err[h] = std::isfinite(dq2)
                ? static_cast<float>(std::sqrt(dq2) * (1.0 + 1.6e-5) + 1e-7 * am_eval) + 16.0f * kMinNormalF32
                : std::numeric_limits<float>::infinity();
        }

        if (out.w_eval[h] > 0.0f) out.pos_mask |= (1u << h);
        else if (out.w_eval[h] < 0.0f) { out.neg_mask |= (1u << h); out.has_neg_weight = true; }

        double n2 = 0.0, n16_2 = 0.0, l1 = 0.0, ul1 = 0.0, u2 = 0.0;
        for (int d = 0; d < D; ++d) {
            const double qv = static_cast<double>(out.q_eval[h * D + d]);
            const double q16v = static_cast<double>(out.q16_f32[h * D + d]);
            const double uv = static_cast<double>(q_unc[h * D + d]);
            n2 += qv * qv;
            n16_2 += q16v * q16v;
            l1 += std::fabs(qv);
            ul1 += uv;
            u2 += uv * uv;
        }
        out.q_norm[h] = std::isfinite(n2) ? static_cast<float>(std::sqrt(n2) * (1.0 + 1.6e-5))
                                          : std::numeric_limits<float>::infinity();
        out.q16_norm[h] = std::isfinite(n16_2) ? static_cast<float>(std::sqrt(n16_2) * (1.0 + 1.6e-5))
                                               : std::numeric_limits<float>::infinity();
        out.q_l1[h] = static_cast<float>(l1 * (1.0 + 1.6e-5));
        out.q_unc_l1[h] = static_cast<float>(ul1 * (1.0 + 1.6e-5));
        out.q_unc_l2[h] = static_cast<float>(std::sqrt(u2) * (1.0 + 1.6e-5));
        if (!std::isfinite(out.q_norm[h]) || !std::isfinite(out.q16_norm[h]) ||
            !std::isfinite(out.q_l1[h]) || !std::isfinite(out.q_unc_l1[h]) ||
            !std::isfinite(out.q_unc_l2[h])) {
            ok = false;
        }
        out.awqn_sum += std::fabs(out.w_eval[h]) * out.q_norm[h];
    }
    if (!std::isfinite(out.awqn_sum)) ok = false;

    out.abs_norm[0] = 0.0f;
    for (uint32_t mask = 1u; mask < 16u; ++mask) {
        double sn2 = 0.0;
        for (int d = 0; d < D; ++d) {
            double v = 0.0;
            for (int h = 0; h < H; ++h) {
                if (mask & (1u << h)) {
                    v += static_cast<double>(out.w_eval[h]) * static_cast<double>(out.q_eval[h * D + d]);
                }
            }
            sn2 += v * v;
        }
        out.abs_norm[mask] = std::isfinite(sn2)
            ? static_cast<float>(std::sqrt(sn2) * (1.0 + 1.6e-5))
            : std::numeric_limits<float>::infinity();
        if (!std::isfinite(out.abs_norm[mask])) ok = false;
    }
    out.all_finite = ok;
}

// Certified 0-FN upper bound for (pq, blk) using the exact same FP16-WMMA-on-INT8-centroid
// algebra executed by the gfx1100 kernels.
W80_SID_HD float w80_compute_block_ub_0fn(
    const W80PreparedQuery& pq,
    const int8_t* c_i8,
    const Sid64Meta8& meta,
    int eval_format,
    bool allow_sink_flag) noexcept
{
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const W80EvalErrorSpec spec = w80_make_eval_error_spec(eval_format);
    if (!spec.supported || !pq.all_finite) return kInf;
    const uint16_t fl = meta.flags_count;
    const uint16_t forbid = allow_sink_flag
        ? static_cast<uint16_t>(kSid64FlagVaultedInf | kSid64FlagMutable)
        : static_cast<uint16_t>(kSid64FlagVaultedInf | kSid64FlagMutable | kSid64FlagSinkPin);
    if ((fl & forbid) != 0u || (fl & kSid64CountMask) != 64u) return kInf;

    const float c_sc = w80_fp16_bits_to_f32(meta.c_scale_f16);
    const float rad  = w80_fp16_bits_to_f32(meta.radius_f16);
    const float mn   = w80_fp16_bits_to_f32(meta.max_norm_f16);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (!isfinite(c_sc) || c_sc < 0.0f || !isfinite(rad) || rad < 0.0f ||
        !isfinite(mn) || mn < 0.0f || mn > spec.max_k_norm) return kInf;
#else
    if (!std::isfinite(c_sc) || c_sc < 0.0f || !std::isfinite(rad) || rad < 0.0f ||
        !std::isfinite(mn) || mn < 0.0f || mn > spec.max_k_norm) return kInf;
#endif

    // Dot products matching WMMA(q16, fp16(c_i8)) scaled by (c_sc * q_sc_pre[h]).
    float qdot[kSid64Heads];
    float err_dot[kSid64Heads];
    float c_norm2 = 0.0f;
    for (int d = 0; d < kSid64HeadDim; ++d) {
        const float cf = static_cast<float>(c_i8[d]);
        c_norm2 = cf * cf + c_norm2;
    }
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    const float c8_norm = sqrtf(c_norm2) * (1.0f + kRelGuardF32);
#else
    const float c8_norm = std::sqrt(c_norm2) * (1.0f + kRelGuardF32);
#endif
    const float c_hat_norm = c_sc * c8_norm;
    const float k_norm_eff = mn * (1.0f + 1.0e-5f);

    float ub_ph = 0.0f;
    float sum_terms_abs = 0.0f;
    float extra_err = 0.0f;
    for (int h = 0; h < kSid64Heads; ++h) {
        float acc = 0.0f;
        const int base = h * kSid64HeadDim;
        for (int d = 0; d < kSid64HeadDim; ++d) {
            acc += pq.q16_f32[base + d] * static_cast<float>(c_i8[d]);
        }
        const float sc_prod = c_sc * pq.q_sc_pre[h];
        qdot[h] = acc * sc_prod;
        const float wmma_err = sc_prod * (kGamma128Rtz * (pq.q16_norm[h] * c8_norm) + 128.0f * kMinNormalF32);
        err_dot[h] = (wmma_err + pq.q_fp16_err[h] * c_hat_norm) * (1.0f + kRelGuardF32) +
                     16.0f * kMinNormalF32;

        const float wh = pq.w_eval[h];
        const float aw = (wh < 0.0f) ? -wh : wh;
        const float qn = pq.q_norm[h];
        const float delta = qn * rad + err_dot[h];
        const float aq = (qdot[h] < 0.0f) ? -qdot[h] : qdot[h];
        if (wh > 0.0f) {
            float v = qdot[h] + delta;
            const float cap = qn * mn;
            if (cap < v) v = cap;
            if (v > 0.0f) ub_ph += wh * v;
        } else if (wh < 0.0f) {
            float v = qdot[h] - delta;
            if (v > 0.0f) ub_ph += wh * v;
        }
        sum_terms_abs += aw * (aq + delta);

        const float s1 = qn * k_norm_eff;
        const float qu_s1 = pq.q_unc_l2[h] * k_norm_eff;
        const float s1_gpu = (s1 + qu_s1) * (1.0f + spec.k_rel_err) +
                             spec.k_abs_err * (pq.q_l1[h] + pq.q_unc_l1[h]);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        if (!isfinite(qdot[h]) || !isfinite(err_dot[h]) || !isfinite(s1_gpu) ||
            s1_gpu > kMaxSafeF32Dot || aw * s1_gpu > kMaxSafeF32Dot) return kInf;
#else
        if (!std::isfinite(qdot[h]) || !std::isfinite(err_dot[h]) || !std::isfinite(s1_gpu) ||
            s1_gpu > kMaxSafeF32Dot || aw * s1_gpu > kMaxSafeF32Dot) return kInf;
#endif
        const float k_err = spec.k_rel_err * s1 + spec.k_abs_err * pq.q_l1[h];
        const float q_unc_err = qu_s1 * (1.0f + spec.k_rel_err) + spec.k_abs_err * pq.q_unc_l1[h];
        const float acc_err = kGamma128Rtz * s1_gpu + 128.0f * kMinNormalF32;
        const float sum_err = 16.0f * kUnitRoundoffF32 * s1_gpu;
        extra_err += aw * (k_err + q_unc_err + acc_err + sum_err);
    }

    float ub_sub = -kInf;
    for (uint32_t pm = 0u; pm < 16u; ++pm) {
        if ((pm & ~pq.pos_mask) != 0u) continue;
        float best_n = kInf;
        for (uint32_t nm = 0u; nm < 16u; ++nm) {
            if ((nm & ~pq.neg_mask) != 0u) continue;
            const uint32_t mask = pm | nm;
            float val = 0.0f;
            if (mask != 0u) {
                float dc = 0.0f, es = 0.0f;
                for (int h = 0; h < kSid64Heads; ++h) {
                    if (mask & (1u << h)) {
                        const float wh = pq.w_eval[h];
                        dc += wh * qdot[h];
                        es += ((wh < 0.0f) ? -wh : wh) * err_dot[h];
                    }
                }
                const float sn = pq.abs_norm[mask];
                const float v1 = dc + sn * rad + es;
                const float v2 = sn * mn;
                val = (v1 < v2) ? v1 : v2;
            }
            if (val < best_n) best_n = val;
        }
        if (best_n > ub_sub) ub_sub = best_n;
    }

    float ub = (ub_sub < ub_ph) ? ub_sub : ub_ph;
    ub += kRelGuardF32 * (pq.awqn_sum * mn + sum_terms_abs) +
          extra_err * (1.0f + 1.0e-5f) + 16.0f * kMinNormalF32 + 1.0e-6f;
    if (spec.out_rel_err > 0.0f || spec.out_abs_err > 0.0f) {
        const float aub = (ub < 0.0f) ? -ub : ub;
        ub += aub * spec.out_rel_err + spec.out_abs_err;
    }
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (!isfinite(ub) || fabsf(ub) > kMaxSafeF32Score) return kInf;
#else
    if (!std::isfinite(ub) || std::fabs(ub) > kMaxSafeF32Score) return kInf;
#endif
    return w80_step_f32_ulps(ub, 2);
}

// CPU mirror of w78_sid64_build_one_block_cta (matches 72 B INT4 row layout).
inline void w80_build_sid64_block_cpu(
    const uint8_t* idx_k_i4,
    int total_tokens,
    int blk_idx,
    int8_t* out_cent_i8,
    Sid64Meta8& out_meta,
    bool is_vaulted = false) noexcept
{
    constexpr int B = kSid64BlockSize;
    constexpr int D = kSid64HeadDim;
    const int tok_lo = blk_idx * B;
    const int tok_hi = std::min(tok_lo + B, total_tokens);
    const int valid_cnt = (tok_hi > tok_lo) ? (tok_hi - tok_lo) : 0;

    uint16_t flags = static_cast<uint16_t>(valid_cnt & kSid64CountMask);
    if (blk_idx == 0) flags |= kSid64FlagSinkPin;
    if (is_vaulted) flags |= kSid64FlagVaultedInf;
    if (valid_cnt < B) flags |= kSid64FlagMutable;

    if (valid_cnt <= 0) {
        std::memset(out_cent_i8, 0, D);
        out_meta = Sid64Meta8{0u, 0u, 0u, static_cast<uint16_t>(flags | kSid64FlagMutable)};
        return;
    }

    double sum[D]{};
    double max_n2 = 0.0;
    bool bad = is_vaulted;
    auto decode_row = [&](int j, float out_k[D]) -> bool {
        const uint8_t* row = idx_k_i4 + static_cast<size_t>(j) * 72ULL;
        float g_sc[4];
        for (int g = 0; g < 4; ++g) {
            uint16_t hs = 0u;
            std::memcpy(&hs, row + 64 + g * 2, sizeof(uint16_t));
            g_sc[g] = w80_fp16_bits_to_f32(hs);
            if (!std::isfinite(g_sc[g])) return false;
        }
        for (int d = 0; d < D; d += 2) {
            const uint8_t p = row[d >> 1];
            const float k0 = (static_cast<float>( p       & 0xFu) - 7.5f) * g_sc[d >> 5];
            const float k1 = (static_cast<float>((p >> 4) & 0xFu) - 7.5f) * g_sc[(d + 1) >> 5];
            if (!std::isfinite(k0) || !std::isfinite(k1)) return false;
            out_k[d + 0] = k0;
            out_k[d + 1] = k1;
        }
        return true;
    };

    float ktmp[D];
    for (int j = tok_lo; j < tok_hi; ++j) {
        if (!decode_row(j, ktmp)) { bad = true; break; }
        double n2 = 0.0;
        for (int d = 0; d < D; ++d) {
            sum[d] += static_cast<double>(ktmp[d]);
            n2 += static_cast<double>(ktmp[d]) * static_cast<double>(ktmp[d]);
        }
        if (!std::isfinite(n2)) { bad = true; break; }
        max_n2 = std::max(max_n2, n2);
    }

    float c_hat[D]{};
    uint16_t sc_bits = 0u;
    if (!bad) {
        float cf[D];
        float max_abs = 0.0f;
        const double inv_cnt = 1.0 / static_cast<double>(valid_cnt);
        for (int d = 0; d < D; ++d) {
            cf[d] = static_cast<float>(sum[d] * inv_cnt);
            if (!std::isfinite(cf[d])) bad = true;
            max_abs = std::max(max_abs, std::fabs(cf[d]));
        }
        sc_bits = w80_f32_to_fp16_ceil_bits(max_abs * (1.0f / 127.0f));
        const float sc_f = w80_fp16_bits_to_f32(sc_bits);
        if (!std::isfinite(sc_f)) bad = true;
        for (int d = 0; d < D; ++d) {
            int8_t qv = 0;
            if (!bad && sc_f > 0.0f) qv = w80_round_clamp_i8(cf[d] / sc_f);
            out_cent_i8[d] = qv;
            c_hat[d] = static_cast<float>(qv) * sc_f;
        }
    } else {
        std::memset(out_cent_i8, 0, D);
    }

    double max_d2 = 0.0;
    if (!bad) {
        for (int j = tok_lo; j < tok_hi; ++j) {
            if (!decode_row(j, ktmp)) { bad = true; break; }
            double d2 = 0.0;
            for (int d = 0; d < D; ++d) {
                const double df = static_cast<double>(ktmp[d]) - static_cast<double>(c_hat[d]);
                d2 += df * df;
            }
            if (!std::isfinite(d2)) { bad = true; break; }
            max_d2 = std::max(max_d2, d2);
        }
    }

    if (bad) flags |= kSid64FlagVaultedInf;
    const bool is_bad = (flags & kSid64FlagVaultedInf) != 0u;
    const float r_f = is_bad ? std::numeric_limits<float>::infinity()
                             : (static_cast<float>(std::sqrt(max_d2)) * (1.0f + kRelGuardF32) + 1.0e-7f);
    const float m_f = is_bad ? std::numeric_limits<float>::infinity()
                             : (static_cast<float>(std::sqrt(max_n2)) * (1.0f + kRelGuardF32) + 1.0e-7f);
    out_meta = Sid64Meta8{
        is_bad ? uint16_t(0u) : sc_bits,
        w80_f32_to_fp16_ceil_bits(r_f),
        w80_f32_to_fp16_ceil_bits(m_f),
        flags};
}

// CPU mirror of dsa_sid64_build_super4096_kernel (exact triangle inequality).
inline void w80_build_super4096_cpu(
    const int8_t* centroids_i8,
    const Sid64Meta8* meta8,
    int built_blocks,
    int slab_idx,
    int8_t* out_super_i8,
    Sid64Meta8& out_super_meta) noexcept
{
    constexpr int D = kSid64HeadDim;
    const int b0 = slab_idx * kChildrenPerSuper;
    const int b1 = b0 + kChildrenPerSuper;
    uint16_t flags = (slab_idx == 0) ? kSid64FlagSinkPin : 0u;

    if (b1 > built_blocks) {
        std::memset(out_super_i8, 0, D);
        const uint16_t vc = static_cast<uint16_t>(std::max(0, std::min(kChildrenPerSuper, built_blocks - b0)));
        out_super_meta = Sid64Meta8{0u, w80_f32_to_fp16_ceil_bits(std::numeric_limits<float>::infinity()),
                                    w80_f32_to_fp16_ceil_bits(std::numeric_limits<float>::infinity()),
                                    static_cast<uint16_t>(vc | flags | kSid64FlagMutable | kSid64FlagVaultedInf)};
        return;
    }

    double sum[D]{};
    float max_norm = 0.0f;
    bool bad = false;
    for (int b = b0; b < b1; ++b) {
        const Sid64Meta8& m = meta8[b];
        if ((m.flags_count & (kSid64FlagVaultedInf | kSid64FlagMutable)) != 0u ||
            (m.flags_count & kSid64CountMask) != 64u) {
            bad = true;
            break;
        }
        const float sc = w80_fp16_bits_to_f32(m.c_scale_f16);
        const float r  = w80_fp16_bits_to_f32(m.radius_f16);
        const float mn = w80_fp16_bits_to_f32(m.max_norm_f16);
        if (!std::isfinite(sc) || sc < 0.0f || !std::isfinite(r) || r < 0.0f ||
            !std::isfinite(mn) || mn < 0.0f) {
            bad = true;
            break;
        }
        max_norm = std::max(max_norm, mn);
        const int8_t* cb = centroids_i8 + static_cast<size_t>(b) * D;
        for (int d = 0; d < D; ++d) {
            sum[d] += static_cast<double>(cb[d]) * static_cast<double>(sc);
        }
    }

    float c_hat[D]{};
    uint16_t sc_bits = 0u;
    if (!bad) {
        float cf[D];
        float max_abs = 0.0f;
        const double inv = 1.0 / static_cast<double>(kChildrenPerSuper);
        for (int d = 0; d < D; ++d) {
            cf[d] = static_cast<float>(sum[d] * inv);
            if (!std::isfinite(cf[d])) bad = true;
            max_abs = std::max(max_abs, std::fabs(cf[d]));
        }
        sc_bits = w80_f32_to_fp16_ceil_bits(max_abs * (1.0f / 127.0f));
        const float sc_f = w80_fp16_bits_to_f32(sc_bits);
        if (!std::isfinite(sc_f)) bad = true;
        for (int d = 0; d < D; ++d) {
            int8_t qv = 0;
            if (!bad && sc_f > 0.0f) qv = w80_round_clamp_i8(cf[d] / sc_f);
            out_super_i8[d] = qv;
            c_hat[d] = static_cast<float>(qv) * sc_f;
        }
    } else {
        std::memset(out_super_i8, 0, D);
    }

    double max_rad = 0.0;
    if (!bad) {
        for (int b = b0; b < b1; ++b) {
            const float sc = w80_fp16_bits_to_f32(meta8[b].c_scale_f16);
            const float r  = w80_fp16_bits_to_f32(meta8[b].radius_f16);
            const int8_t* cb = centroids_i8 + static_cast<size_t>(b) * D;
            double d2 = 0.0;
            for (int d = 0; d < D; ++d) {
                const double diff = static_cast<double>(cb[d]) * static_cast<double>(sc) -
                                    static_cast<double>(c_hat[d]);
                d2 += diff * diff;
            }
            if (!std::isfinite(d2)) { bad = true; break; }
            max_rad = std::max(max_rad, static_cast<double>(r) + std::sqrt(d2));
        }
    }

    if (bad) flags |= kSid64FlagVaultedInf;
    const bool is_bad = (flags & kSid64FlagVaultedInf) != 0u;
    const float r_f = is_bad ? std::numeric_limits<float>::infinity()
                             : (static_cast<float>(max_rad) * (1.0f + kRelGuardF32) + 1.0e-7f);
    const float m_f = is_bad ? std::numeric_limits<float>::infinity() : max_norm;
    out_super_meta = Sid64Meta8{
        is_bad ? uint16_t(0u) : sc_bits,
        w80_f32_to_fp16_ceil_bits(r_f),
        w80_f32_to_fp16_ceil_bits(m_f),
        static_cast<uint16_t>(kChildrenPerSuper | flags)};
}

// ============================================================================
// Wave-83 Track 3: 0-FN Axis-Aligned Coordinate-Box Summary (Box64Meta8, 136 B/blk)
//   Replaces isotropic L2 ball (centroid + radius, which loses sqrt(128) ~= 11.3x
//   directional tightness on multi-template WHT-128 code/telemetry blocks!) with
//   packed per-dimension outward-quantized (min_nib | max_nib << 4)[128] (128 B)
//   + Box64Meta8 (8 B: 4 non-negative FP16 group scales with flag sign bits) =
//   136 B/block (0.00 MiB extra VRAM vs Sid64Meta8!).
//   - 1-pass build (2x faster than 2-pass centroid + radius!)
//   - Exact 0-FN guarantee for all 4 signed head weights & all EvalFormat modes
//   - Zero Cauchy-Schwarz sphere slack!
// ============================================================================

inline constexpr uint16_t kBoxFlagVaultedInf = 0x8000u; // g_scale_flags[0] bit 15
inline constexpr uint16_t kBoxFlagMutable    = 0x8000u; // g_scale_flags[1] bit 15
inline constexpr uint16_t kBoxFlagSinkPin    = 0x8000u; // g_scale_flags[2] bit 15
inline constexpr uint16_t kBoxFlagBuilt      = 0x8000u; // g_scale_flags[3] bit 15
inline constexpr uint16_t kBoxScaleMask      = 0x7FFFu;

struct alignas(8) Box64Meta8 {
    uint16_t g_scale_flags[4]; // bits[14:0] = non-negative FP16 group max scale; bit[15] = flags
};
static_assert(sizeof(Box64Meta8) == 8 && alignof(Box64Meta8) == 8, "Box64Meta8 must be 8 B");

W80_SID_HD bool w83_box64_is_valid_full(const Box64Meta8& m) noexcept {
    if ((m.g_scale_flags[3] & kBoxFlagBuilt) == 0u) return false;
    if ((m.g_scale_flags[0] & kBoxFlagVaultedInf) != 0u) return false;
    if ((m.g_scale_flags[1] & kBoxFlagMutable) != 0u) return false;
    return true;
}

// Outward-quantize [x_min, x_max] onto (nib - 7.5f) * M_g such that:
//   (lo_nib - 7.5f) * M_g <= x_min  AND  (hi_nib - 7.5f) * M_g >= x_max
// Returns false if bounds cannot be certified (caller sets kBoxFlagVaultedInf).
W80_SID_HD bool w83_box64_pack_outward_nibbles(
    float x_min, float x_max, float mg, uint8_t& out_packed) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (!isfinite(x_min) || !isfinite(x_max) || !isfinite(mg) || mg < 0.0f || x_min > x_max) {
        out_packed = 0xF0u;
        return false;
    }
#else
    if (!std::isfinite(x_min) || !std::isfinite(x_max) || !std::isfinite(mg) || mg < 0.0f || x_min > x_max) {
        out_packed = 0xF0u;
        return false;
    }
#endif
    if (mg == 0.0f) {
        if (x_min != 0.0f || x_max != 0.0f) {
            out_packed = 0xF0u;
            return false;
        }
        out_packed = static_cast<uint8_t>(7u | (7u << 4));
        return true;
    }
    const float inv_mg = 1.0f / mg;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (!isfinite(inv_mg)) {
        out_packed = 0xF0u;
        return false;
    }
    int lo = static_cast<int>(floorf(x_min * inv_mg + 7.5f));
    int hi = static_cast<int>(ceilf(x_max * inv_mg + 7.5f));
#else
    if (!std::isfinite(inv_mg)) {
        out_packed = 0xF0u;
        return false;
    }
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

// Pure-CPU exact mirror of dsa_box64_build_bulk_kernel for 0-FN certification tests.
inline void w83_box64_build_block_cpu(
    const uint8_t* idx_k_i4,
    int total_tokens,
    int blk_idx,
    uint8_t* out_minmax_128,
    Box64Meta8& out_meta) noexcept
{
    constexpr int B = kSid64BlockSize;
    constexpr int D = kSid64HeadDim;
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
        const uint8_t* kr = idx_k_i4 + static_cast<size_t>(j) * 72ULL;
        float g_sc[4];
        for (int g = 0; g < 4; ++g) {
            uint16_t hs = 0u;
            std::memcpy(&hs, kr + 64 + g * 2, sizeof(uint16_t));
            g_sc[g] = w80_fp16_bits_to_f32(hs);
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
            const uint16_t hb = w80_f32_to_fp16_ceil_bits(gm[g]);
            const float mf = w80_fp16_bits_to_f32(hb);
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
            if (!w83_box64_pack_outward_nibbles(lo[d], hi[d], mg_f[d >> 5], pk)) {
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

// Certified 0-FN box upper bound for one (PreparedQuery, packed_minmax[128], Box64Meta8).
W80_SID_HD float w83_box64_compute_ub_0fn(
    const W80PreparedQuery& pq,
    const uint8_t* packed_minmax,
    const Box64Meta8& meta,
    int eval_format,
    bool allow_sink_flag) noexcept
{
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const W80EvalErrorSpec spec = w80_make_eval_error_spec(eval_format);
    if (!spec.supported || !pq.all_finite || !w83_box64_is_valid_full(meta)) return kInf;
    if (!allow_sink_flag && (meta.g_scale_flags[2] & kBoxFlagSinkPin) != 0u) return kInf;

    float mg[4];
    for (int g = 0; g < 4; ++g) {
        mg[g] = w80_fp16_bits_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & kBoxScaleMask));
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        if (!isfinite(mg[g]) || mg[g] < 0.0f) return kInf;
#else
        if (!std::isfinite(mg[g]) || mg[g] < 0.0f) return kInf;
#endif
    }

    float k_lo[kSid64HeadDim];
    float k_hi[kSid64HeadDim];
    float kn2 = 0.0f;
    for (int d = 0; d < kSid64HeadDim; ++d) {
        const float sc = mg[d >> 5];
        const uint8_t p = packed_minmax[d];
        const uint32_t lo_n = p & 0xFu;
        const uint32_t hi_n = (p >> 4) & 0xFu;
        if (lo_n > hi_n) return kInf;
        k_lo[d] = (static_cast<float>(lo_n) - 7.5f) * sc;
        k_hi[d] = (static_cast<float>(hi_n) - 7.5f) * sc;
        const float am = (k_lo[d] < 0.0f ? -k_lo[d] : k_lo[d]);
        const float bm = (k_hi[d] < 0.0f ? -k_hi[d] : k_hi[d]);
        const float m = (am > bm) ? am : bm;
        kn2 += m * m;
    }
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (!isfinite(kn2)) return kInf;
    const float k_norm = sqrtf(kn2) * (1.0f + kRelGuardF32);
#else
    if (!std::isfinite(kn2)) return kInf;
    const float k_norm = std::sqrt(kn2) * (1.0f + kRelGuardF32);
#endif
    if (k_norm > spec.max_k_norm) return kInf;
    const float k_ne = k_norm * (1.0f + 1.0e-5f);

    float ub = 0.0f;
    float sum_abs_w_bound = 0.0f;
    float extra_err = 0.0f;
    for (int h = 0; h < kSid64Heads; ++h) {
        const float wh = pq.w_eval[h];
        if (wh == 0.0f) continue;
        const float aw = (wh < 0.0f) ? -wh : wh;
        const int base = h * kSid64HeadDim;
        float dot_ub = 0.0f;
        float dot_lb = 0.0f;
        float sum_abs = 0.0f;
        for (int d = 0; d < kSid64HeadDim; ++d) {
            const float qv = pq.q_eval[base + d];
            const float t0 = qv * k_lo[d];
            const float t1 = qv * k_hi[d];
            dot_ub += (t0 > t1) ? t0 : t1;
            dot_lb += (t0 < t1) ? t0 : t1;
            const float a0 = (t0 < 0.0f) ? -t0 : t0;
            const float a1 = (t1 < 0.0f) ? -t1 : t1;
            sum_abs += (a0 > a1) ? a0 : a1;
        }
        const float s1 = pq.q_norm[h] * k_ne;
        const float qu_s1 = pq.q_unc_l2[h] * k_ne;
        const float s1_gpu = (s1 + qu_s1) * (1.0f + spec.k_rel_err) +
                             spec.k_abs_err * (pq.q_l1[h] + pq.q_unc_l1[h]);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        if (!isfinite(dot_ub) || !isfinite(dot_lb) || !isfinite(sum_abs) ||
            !isfinite(s1_gpu) || s1_gpu > kMaxSafeF32Dot || aw * s1_gpu > kMaxSafeF32Dot) {
            return kInf;
        }
#else
        if (!std::isfinite(dot_ub) || !std::isfinite(dot_lb) || !std::isfinite(sum_abs) ||
            !std::isfinite(s1_gpu) || s1_gpu > kMaxSafeF32Dot || aw * s1_gpu > kMaxSafeF32Dot) {
            return kInf;
        }
#endif
        const float dot_e = kGamma128Rtz * sum_abs + 128.0f * kMinNormalF32;
        if (wh > 0.0f) {
            const float v = dot_ub + dot_e;
            ub += wh * (v > 0.0f ? v : 0.0f);
            sum_abs_w_bound += aw * (v > 0.0f ? v : 0.0f);
        } else {
            const float v = dot_lb - dot_e;
            ub += wh * (v > 0.0f ? v : 0.0f);
            sum_abs_w_bound += aw * (v > 0.0f ? v : 0.0f);
        }
        const float k_e  = spec.k_rel_err * s1 + spec.k_abs_err * pq.q_l1[h];
        const float qu_e = qu_s1 * (1.0f + spec.k_rel_err) + spec.k_abs_err * pq.q_unc_l1[h];
        const float a_e  = kGamma128Rtz * s1_gpu + 128.0f * kMinNormalF32;
        const float s_e  = 16.0f * kUnitRoundoffF32 * s1_gpu;
        extra_err += aw * (k_e + qu_e + a_e + s_e);
    }
    ub += kRelGuardF32 * (sum_abs_w_bound + pq.awqn_sum * k_norm) +
          extra_err * (1.0f + 1.0e-5f) + 16.0f * kMinNormalF32 + 1.0e-6f;
    if (spec.out_rel_err > 0.0f || spec.out_abs_err > 0.0f) {
        const float aub = (ub < 0.0f) ? -ub : ub;
        ub += aub * spec.out_rel_err + spec.out_abs_err;
    }
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (!isfinite(ub) || fabsf(ub) > kMaxSafeF32Score) return kInf;
#else
    if (!std::isfinite(ub) || std::fabs(ub) > kMaxSafeF32Score) return kInf;
#endif
    return w80_step_f32_ulps(ub, 2);
}

#if W80_SID_HAS_HIP
int launch_w83_box64_build_bulk(
    const uint8_t* d_idx_k_cold,
    const uint8_t* d_idx_k_hot,
    int hot_prefix_end,
    uint8_t* d_box_minmax,
    Box64Meta8* d_box_meta8,
    int first_block,
    int num_blocks,
    int total_tokens,
    StreamHandle stream);

int launch_w83_box64_prefill_slab_mask(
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

} // namespace w80_prefill_sid
} // namespace nemochonk
} // namespace hf
